# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause


"""
Wrapper module for the tracer advection granule: ``advection_init`` and ``advection_run``.

The two exported functions are called from ICON's Fortran (``mo_icon4py_interfaces``), together
with ``grid_init``, which must come first. This module also holds the checks and conversions that
turn ICON's per-tracer advection switches into the single :class:`AdvectionConfig` of icon4py.

The contract with the Fortran side:

* The tracer slots are ICON's ``iqv, iqc, iqi, iqr, iqs, iqg`` (1..6, ``iqg`` only with
  ``inwp_gscp=2``). ``advection_init`` gets ``ntracer`` of 5 or 6 and ``advection_run`` must be
  called with exactly the first ``ntracer`` tracers of qv, qc, qi, qr, qs, qg: a tracer ICON does
  not have is a NULL pointer in all five of its slots (now, new, grf_tend, hfl, vfl), and a
  difference between the two raises a ``ValueError``.
* ``vfl_*`` and ``mass_flx_ic`` have ``nlev + 1`` levels (half levels); every other field has the
  full levels of its dimension. Cell and edge fields may have more rows than the grid has cells
  or edges (``nproma`` padding), their extra rows are never read or written.
* ``even_timestep`` is ``MOD(jstep_adv%marchuk_order, 2) == 0``.
* ``advection_init`` keeps **references** to every array it gets except ``rbf_vec_coeff_e``
  (which is transposed into a new array). The Fortran arrays (including the reordered
  ``lsq_pseudoinv_1/2``) must stay allocated for the whole run, and must not be temporaries: a
  non-contiguous actual argument such as ``lsq_pseudoinv(:,1,:,1)`` is copied in by the compiler,
  and the granule would then point at the temporary.
"""

import dataclasses
import logging

import gt4py.next as gtx
import numpy as np

from icon4py.bindings import (
    common as wrapper_common,
    config as wrapper_config,
    grid_wrapper,
    icon4py_export,
)
from icon4py.model.atmosphere.tracer_advection import tracer_advection, tracer_advection_states
from icon4py.model.common import (
    dimension as dims,
    field,
    field_type_aliases as fa,
    model_backends,
    quantities as qty,
    states,
)
from icon4py.model.common.type_alias import wpfloat


logger = logging.getLogger(__name__)


@dataclasses.dataclass
class AdvectionGranule:
    advection: tracer_advection.Advection
    # the tracers of advection_init (the first ntracer of qv..qg): advection_run must get these
    tracers: states.TracerConfig


granule: AdvectionGranule | None = None


# The accepted ICON switch values of the ICON integration: the same for every tracer.
_ACCEPTED_SWITCHES: dict[str, int] = {
    "ihadv_tracer": 2,
    "itype_hlimit": 4,
    "ivadv_tracer": 3,
    "itype_vlimit": 1,
}

_ACCEPTED_NTRACER = (5, 6)


def _check_array_lengths(ntracer: int, switches: dict[str, np.ndarray]) -> None:
    for name, values in switches.items():
        if len(values) < ntracer:
            raise ValueError(
                f"Switch array '{name}' has {len(values)} entries, but ntracer={ntracer} "
                f"entries are needed."
            )


def check_accepted_advection_configuration(
    *,
    ntracer: int,
    ihadv_tracer: np.ndarray,
    itype_hlimit: np.ndarray,
    ivadv_tracer: np.ndarray,
    itype_vlimit: np.ndarray,
) -> None:
    """
    Refuse every ICON tracer advection configuration other than the accepted one.

    Accepted are ``ihadv_tracer=2``, ``itype_hlimit=4``, ``ivadv_tracer=3`` and
    ``itype_vlimit=1`` for every tracer, and ``ntracer`` of 5 (qv..qs) or 6 (qv..qg). This
    repeats what ICON's ``check_supported_advection_configuration`` refuses for these switches,
    so that a configuration is also refused if the Fortran check is bypassed.

    Raises:
        NotImplementedError: for the first offending ``ntracer`` or (switch, tracer), tracers
            being checked in order; the tracer index ``jt`` in the message is 1-based, as in
            Fortran.
        ValueError: if a switch array has fewer than ``ntracer`` entries.
    """
    switches = {
        "ihadv_tracer": ihadv_tracer,
        "itype_hlimit": itype_hlimit,
        "ivadv_tracer": ivadv_tracer,
        "itype_vlimit": itype_vlimit,
    }
    if ntracer not in _ACCEPTED_NTRACER:
        raise NotImplementedError(
            f"Option 'ntracer={ntracer}' is not supported by the ICON4Py tracer advection "
            f"integration (accepted: 5 or 6, the tracers qv..qs or qv..qg)."
        )
    _check_array_lengths(ntracer, switches)

    accepted = ", ".join(f"{name}={value}" for name, value in _ACCEPTED_SWITCHES.items())
    for jt in range(1, ntracer + 1):
        for name, values in switches.items():
            value = int(values[jt - 1])
            if value != _ACCEPTED_SWITCHES[name]:
                raise NotImplementedError(
                    f"Option '{name}={value}' for tracer {jt} is not supported by the ICON4Py "
                    f"tracer advection integration (accepted: {accepted})."
                )


def advection_config_from_icon_switches(
    *,
    ntracer: int,
    ihadv_tracer: np.ndarray,
    itype_hlimit: np.ndarray,
    ivadv_tracer: np.ndarray,
    itype_vlimit: np.ndarray,
) -> tracer_advection.AdvectionConfig:
    """
    Convert ICON's per-tracer switches to the one :class:`AdvectionConfig` of icon4py.

    icon4py has a single configuration for all tracers, so every tracer ``2..ntracer`` must
    have the same value of every switch as tracer 1 (a limitation of icon4py, on top of the
    accepted set of :func:`check_accepted_advection_configuration`). Values icon4py does not
    implement are refused by ``AdvectionConfig`` itself.

    Raises:
        NotImplementedError: if the tracers differ in a switch, naming switch and tracer
            (1-based), or if ``AdvectionConfig`` refuses a value.
        ValueError: if a switch array has fewer than ``ntracer`` entries, or if the value of
            tracer 1 is not a member of the corresponding icon4py enumeration (e.g. an
            ``ihadv_tracer`` that is not a ``HorizontalAdvectionType``).
    """
    switches = {
        "ihadv_tracer": ihadv_tracer,
        "itype_hlimit": itype_hlimit,
        "ivadv_tracer": ivadv_tracer,
        "itype_vlimit": itype_vlimit,
    }
    _check_array_lengths(ntracer, switches)
    for jt in range(2, ntracer + 1):
        for name, values in switches.items():
            if int(values[jt - 1]) != int(values[0]):
                raise NotImplementedError(
                    f"Option '{name}={int(values[jt - 1])}' for tracer {jt} differs from "
                    f"tracer 1 ('{name}={int(values[0])}'): the ICON4Py tracer advection "
                    f"integration uses one configuration for all tracers."
                )

    return tracer_advection.AdvectionConfig(
        horizontal_advection_type=tracer_advection.HorizontalAdvectionType(int(ihadv_tracer[0])),
        horizontal_advection_limiter=tracer_advection.HorizontalAdvectionLimiter(
            int(itype_hlimit[0])
        ),
        vertical_advection_type=tracer_advection.VerticalAdvectionType(int(ivadv_tracer[0])),
        vertical_advection_limiter=tracer_advection.VerticalAdvectionLimiter(int(itype_vlimit[0])),
    )


@icon4py_export.export
def advection_init(  # noqa: PLR0917 [too-many-positional-arguments]
    geofac_div: gtx.Field[gtx.Dims[dims.CellDim, dims.C2EDim], gtx.float64],
    rbf_vec_coeff_e: wrapper_common.Float64Array2D,
    pos_on_tplane_e_1: gtx.Field[gtx.Dims[dims.EdgeDim, dims.E2CDim], gtx.float64],
    pos_on_tplane_e_2: gtx.Field[gtx.Dims[dims.EdgeDim, dims.E2CDim], gtx.float64],
    lsq_pseudoinv_1: gtx.Field[gtx.Dims[dims.CellDim, dims.C2E2CDim], gtx.float64],
    lsq_pseudoinv_2: gtx.Field[gtx.Dims[dims.CellDim, dims.C2E2CDim], gtx.float64],
    ddqz_z_full: fa.CellKField[wpfloat],
    deepatmo_divh: fa.KField[wpfloat],
    deepatmo_divzl: fa.KField[wpfloat],
    deepatmo_divzu: fa.KField[wpfloat],
    ntracer: gtx.int32,
    ihadv_tracer: grid_wrapper.NumpyInt32Array1D,
    itype_hlimit: grid_wrapper.NumpyInt32Array1D,
    ivadv_tracer: grid_wrapper.NumpyInt32Array1D,
    itype_vlimit: grid_wrapper.NumpyInt32Array1D,
    backend: gtx.int32,
) -> None:
    if grid_wrapper.grid_state is None:
        raise RuntimeError(
            "Need to initialise grid using 'grid_init' before running 'advection_init'."
        )

    check_accepted_advection_configuration(
        ntracer=int(ntracer),
        ihadv_tracer=ihadv_tracer,
        itype_hlimit=itype_hlimit,
        ivadv_tracer=ivadv_tracer,
        itype_vlimit=itype_vlimit,
    )
    config = advection_config_from_icon_switches(
        ntracer=int(ntracer),
        ihadv_tracer=ihadv_tracer,
        itype_hlimit=itype_hlimit,
        ivadv_tracer=ivadv_tracer,
        itype_vlimit=itype_vlimit,
    )

    xp = geofac_div.array_ns  # type: ignore[attr-defined] # gtx.Field has no array_ns in its type
    on_gpu = xp != np  # TODO(havogt): expose `on_gpu` from py2fgen
    actual_backend = wrapper_common.select_backend(
        wrapper_common.BackendIntEnum(backend), on_gpu=on_gpu
    )
    backend_name = actual_backend.name if hasattr(actual_backend, "name") else actual_backend
    logger.info(f"Using Backend {backend_name} with on_gpu={on_gpu}")
    allocator = model_backends.get_allocator(actual_backend)

    # Swap indices in rbf_vec_coeff_e, as in dycore_wrapper.solve_nh_init.
    rbf_vec_coeff_e_transposed = gtx.as_field(
        [dims.EdgeDim, dims.E2C2EDim], xp.transpose(rbf_vec_coeff_e), allocator=allocator
    )
    interpolation_state = tracer_advection_states.AdvectionInterpolationState(
        geofac_div=geofac_div,  # type: ignore[arg-type]
        rbf_vec_coeff_e=rbf_vec_coeff_e_transposed,
        pos_on_tplane_e_1=pos_on_tplane_e_1[:, 0:2],  # type: ignore[arg-type]
        pos_on_tplane_e_2=pos_on_tplane_e_2[:, 0:2],  # type: ignore[arg-type]
    )
    least_squares_state = tracer_advection_states.AdvectionLeastSquaresState(
        lsq_pseudoinv_1=lsq_pseudoinv_1,  # type: ignore[arg-type]
        lsq_pseudoinv_2=lsq_pseudoinv_2,  # type: ignore[arg-type]
    )
    metric_state = tracer_advection_states.AdvectionMetricState(
        deepatmo_divh=deepatmo_divh,
        deepatmo_divzl=deepatmo_divzl,
        deepatmo_divzu=deepatmo_divzu,
        ddqz_z_full=ddqz_z_full,
    )

    global granule  # noqa: PLW0603 [global-statement]
    granule = AdvectionGranule(
        tracers=states.TracerConfig.from_ntracer(int(ntracer)),
        advection=tracer_advection.convert_config_to_advection(
            config=config,
            grid=grid_wrapper.grid_state.grid,
            interpolation_state=interpolation_state,
            least_squares_state=least_squares_state,
            metric_state=metric_state,
            edge_params=grid_wrapper.grid_state.edge_geometry,
            cell_params=grid_wrapper.grid_state.cell_geometry,
            backend=actual_backend,
            exchange=grid_wrapper.grid_state.exchange_runtime,
        ),
    )
    if wrapper_config.WAIT_FOR_COMPILATION:
        gtx.wait_for_compilation()


def _tagged(name_template: str, tracer: str, array: gtx.Field | None) -> field.Field | None:
    """Wrap an optional array as a field tagged with the quantity of the given tracer, or None."""
    if array is None:
        return None
    # the tags follow one naming scheme, e.g. QvOnCellK, GrfTendencyOfQvOnCellK
    return field.Field(getattr(qty, name_template.format(tracer.capitalize())), array)


@icon4py_export.export
def advection_run(  # noqa: PLR0917 [too-many-positional-arguments]
    qv_now: fa.CellKField[wpfloat] | None,
    qc_now: fa.CellKField[wpfloat] | None,
    qi_now: fa.CellKField[wpfloat] | None,
    qr_now: fa.CellKField[wpfloat] | None,
    qs_now: fa.CellKField[wpfloat] | None,
    qg_now: fa.CellKField[wpfloat] | None,
    qv_new: fa.CellKField[wpfloat] | None,
    qc_new: fa.CellKField[wpfloat] | None,
    qi_new: fa.CellKField[wpfloat] | None,
    qr_new: fa.CellKField[wpfloat] | None,
    qs_new: fa.CellKField[wpfloat] | None,
    qg_new: fa.CellKField[wpfloat] | None,
    grf_tend_qv: fa.CellKField[wpfloat] | None,
    grf_tend_qc: fa.CellKField[wpfloat] | None,
    grf_tend_qi: fa.CellKField[wpfloat] | None,
    grf_tend_qr: fa.CellKField[wpfloat] | None,
    grf_tend_qs: fa.CellKField[wpfloat] | None,
    grf_tend_qg: fa.CellKField[wpfloat] | None,
    hfl_qv: fa.EdgeKField[wpfloat] | None,
    hfl_qc: fa.EdgeKField[wpfloat] | None,
    hfl_qi: fa.EdgeKField[wpfloat] | None,
    hfl_qr: fa.EdgeKField[wpfloat] | None,
    hfl_qs: fa.EdgeKField[wpfloat] | None,
    hfl_qg: fa.EdgeKField[wpfloat] | None,
    vfl_qv: gtx.Field[gtx.Dims[dims.CellDim, dims.KHalfDim], gtx.float64] | None,
    vfl_qc: gtx.Field[gtx.Dims[dims.CellDim, dims.KHalfDim], gtx.float64] | None,
    vfl_qi: gtx.Field[gtx.Dims[dims.CellDim, dims.KHalfDim], gtx.float64] | None,
    vfl_qr: gtx.Field[gtx.Dims[dims.CellDim, dims.KHalfDim], gtx.float64] | None,
    vfl_qs: gtx.Field[gtx.Dims[dims.CellDim, dims.KHalfDim], gtx.float64] | None,
    vfl_qg: gtx.Field[gtx.Dims[dims.CellDim, dims.KHalfDim], gtx.float64] | None,
    ddt_qv_adv: fa.CellKField[wpfloat] | None,
    airmass_now: fa.CellKField[wpfloat],
    airmass_new: fa.CellKField[wpfloat],
    vn_traj: fa.EdgeKField[wpfloat],
    mass_flx_me: fa.EdgeKField[wpfloat],
    mass_flx_ic: gtx.Field[gtx.Dims[dims.CellDim, dims.KHalfDim], gtx.float64],
    dtime: gtx.float64,
    even_timestep: bool,
) -> None:
    if granule is None:
        raise RuntimeError("Tracer advection granule not initialized. Call 'advection_init' first.")

    # A tracer ICON does not advect (qg without graupel) arrives as None in all its slots. The
    # arrays are written in place by the component. Besides the granule check, the tracers given
    # must be those of advection_init (a wrong set from Fortran is refused, not silently skipped
    # or advected); the component refuses a tracer without its new time level, a missing
    # grf_tend on limited-area grids and ddt_qv_adv without qv.
    now = dict(qv=qv_now, qc=qc_now, qi=qi_now, qr=qr_now, qs=qs_now, qg=qg_now)
    for name in states.TRACERS:
        expected = getattr(granule.tracers, name)
        if (now[name] is not None) != expected:
            raise ValueError(
                f"Tracer '{name}' is {'given' if now[name] is not None else 'missing'} at the "
                f"current time level, but 'advection_init' was called with "
                f"'ntracer={granule.tracers.nactive}'."
            )
    new = dict(qv=qv_new, qc=qc_new, qi=qi_new, qr=qr_new, qs=qs_new, qg=qg_new)
    grf_tend = dict(
        qv=grf_tend_qv,
        qc=grf_tend_qc,
        qi=grf_tend_qi,
        qr=grf_tend_qr,
        qs=grf_tend_qs,
        qg=grf_tend_qg,
    )
    hfl = dict(qv=hfl_qv, qc=hfl_qc, qi=hfl_qi, qr=hfl_qr, qs=hfl_qs, qg=hfl_qg)
    vfl = dict(qv=vfl_qv, qc=vfl_qc, qi=vfl_qi, qr=vfl_qr, qs=vfl_qs, qg=vfl_qg)
    # the other slots of a tracer outside the set must be NULL too (ddt_qv_adv is fine: qv is
    # always in the set)
    for name in states.TRACERS:
        if not getattr(granule.tracers, name):
            for slot, array in (
                (f"{name}_new", new[name]),
                (f"grf_tend_{name}", grf_tend[name]),
                (f"hfl_{name}", hfl[name]),
                (f"vfl_{name}", vfl[name]),
            ):
                if array is not None:
                    raise ValueError(
                        f"Tracer '{name}' is not advected ('advection_init' was called with "
                        f"'ntracer={granule.tracers.nactive}') but its slot '{slot}' is given."
                    )

    advection_input = tracer_advection.Advection.Input(
        **{name: _tagged("{}OnCellK", name, now[name]) for name in states.TRACERS},
        **{
            f"grf_tend_{name}": _tagged("GrfTendencyOf{}OnCellK", name, grf_tend[name])
            for name in states.TRACERS
        },
        airmass_now=field.Field(qty.AirMassOnCellK, airmass_now),
        airmass_new=field.Field(qty.AirMassOnCellK, airmass_new),
        vn_traj=field.Field(qty.VnOnEdgeK, vn_traj),
        mass_flx_me=field.Field(qty.HorizontalMassFluxOnEdgeK, mass_flx_me),
        mass_flx_ic=field.Field(qty.VerticalMassFluxOnCellKHalf, mass_flx_ic),
        dtime=float(dtime),
        even_timestep=bool(even_timestep),
    )
    advection_output = tracer_advection.Advection.Output(
        **{name: _tagged("{}OnCellK", name, new[name]) for name in states.TRACERS},
        **{
            f"hfl_{name}": _tagged("HorizontalFluxOf{}OnEdgeK", name, hfl[name])
            for name in states.TRACERS
        },
        **{
            f"vfl_{name}": _tagged("VerticalFluxOf{}OnCellKHalf", name, vfl[name])
            for name in states.TRACERS
        },
        ddt_qv_adv=(
            None
            if ddt_qv_adv is None
            else field.Field(qty.TendencyOfQvDueToAdvectionOnCellK, ddt_qv_adv)
        ),
    )
    granule.advection.run(advection_input, advection_output)
