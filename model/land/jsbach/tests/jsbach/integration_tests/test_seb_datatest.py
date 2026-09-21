# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""The JSBACH surface energy balance, against ICON's savepoints.

SEB is SSE's neighbour: it consumes the ground heat flux SSE produced on the
previous step and produces the surface temperature SSE takes as its top boundary.
These tests drive the ported solve from ICON's own forcing, on the two land leaves
SEB and SSE share.

Reading the forcing is the subtle part, and it is not a detail of the test but of
the coupling. The savepoints bracket the whole JSBACH task queue -- RAD -> PHENO ->
SEB -> TURB -> SSE -> HYDRO -- so a field's valid savepoint depends on its
producer's position relative to SEB: what TURB, SSE and HYDRO write is consumed a
step late and must be read at *entry*, what RAD and the A2L copy-in write earlier
in the same step survives to *exit*. Reading one of them from the wrong savepoint
is a silent error of exactly one time step, which is why
`test_ground_heat_flux_reaches_seb_one_step_late` pins the lag first.
"""

from typing import Final, NamedTuple

import gt4py.next as gtx
import numpy as np
import pytest

from icon4py.model.common import (
    constants as phy_const,
    dimension as dims,
    model_backends,
    type_alias as ta,
)
from icon4py.model.land.jsbach import soil_energy
from icon4py.model.land.jsbach.stencils import surface_energy
from icon4py.model.testing import definitions as test_defs, test_utils

from ..fixtures import *  # noqa: F403  [pytest resolves fixtures from this namespace]
from .test_sse_datatest import SSE_DATES


#: Implicitness factor of the surface solve. There are two interfaces into JSBACH and
#: they disagree: `interface_full` passes `MERGE(1., cvdifts, standalone)`, i.e. 1.5
#: when coupled (mo_jsb_interface.f90:257), while `interface_tmx` passes a flat 1.0
#: (:506). tmx takes the second, so 1.0 -- and the difference is not subtle, 1.5 costs
#: two orders of magnitude of accuracy on the glacier tile.
ALPHA: Final = 1.0

#: Tetens coefficients per leaf. Glacier saturates over ice, everything else over
#: water under `use_tmx` (mo_seb_land.f90:409-413). This is a per-tile property,
#: `tile%is_glacier`, not a per-cell test.
TETENS: Final[dict[str, tuple[float, float]]] = {
    "glac": (phy_const.TETENS_A_ICE, phy_const.TETENS_B_ICE),
    "veg": (phy_const.TETENS_A_WATER, phy_const.TETENS_B_WATER),
}


class SebTolerances(NamedTuple):
    """How far a backend may stray from ICON on the surface energy balance."""

    #: Relative gate for t_unfilt and s_star, the solve's own outputs.
    rtol: float
    #: qsat_star gets its own, looser gate. It is not less well ported -- the
    #: saturation humidity itself reproduces ICON to 1e-15 (see
    #: test_saturation_humidity_matches_icon) -- but the value written out is carried
    #: to the new temperature with `dQdT`, a one-sided difference over 1 mK. Dividing
    #: by 1e-3 amplifies the last bits of two nearly equal humidities by a thousand,
    #: so ~1e-13 here is the derivative's conditioning, not a porting error.
    qsat_rtol: float
    #: le_phase_change is exactly zero on most columns and O(1e7 J/m^2) on the rest,
    #: so a relative gate means nothing where it is zero; it is gated absolutely.
    le_atol: float


#: Measured on all five backends -- see docs/backend_tolerances.md for the per-field
#: table. The worst figures over three dates and both leaves are 4.4e-16 relative on
#: t_unfilt and 3.7e-16 on s_star (identical on all five), 7.7e-14 on qsat_star, and
#: 3.3e-9 absolute on le_phase_change. That last one is gtfn_gpu, 14x the other four
#: (2.3e-10); the field is O(1e7 J/m^2), so even 3.3e-9 is 1e-16 in relative terms,
#: and the spread is where the melting clip lands rather than a worse solve.
#:
#: Headroom on the gates below is ~20x, ~13x and ~30x. Re-measure rather than relax:
#: a real porting error moves these by orders of magnitude, as both errors this test
#: caught did -- alpha=1.5 cost 1.3e-2 K, reading ch one step late 1.4e-1 K.
SEB_TOLERANCES: Final[dict[str, SebTolerances]] = {
    "embedded": SebTolerances(rtol=1.0e-14, qsat_rtol=1.0e-12, le_atol=1.0e-7),
    "gtfn_cpu": SebTolerances(rtol=1.0e-14, qsat_rtol=1.0e-12, le_atol=1.0e-7),
    "gtfn_gpu": SebTolerances(rtol=1.0e-14, qsat_rtol=1.0e-12, le_atol=1.0e-7),
    "dace_cpu": SebTolerances(rtol=1.0e-14, qsat_rtol=1.0e-12, le_atol=1.0e-7),
    "dace_gpu": SebTolerances(rtol=1.0e-14, qsat_rtol=1.0e-12, le_atol=1.0e-7),
}

#: For a `--backend=path.to.module:symbol` spec this table has never seen.
UNMEASURED_SEB_TOLERANCES: Final = SebTolerances(rtol=1.0e-12, qsat_rtol=1.0e-10, le_atol=1.0e-6)


@pytest.fixture
def seb_tolerances(request: pytest.FixtureRequest) -> SebTolerances:
    spec = request.config.getoption("backend", model_backends.DEFAULT_BACKEND)
    return SEB_TOLERANCES.get(spec, UNMEASURED_SEB_TOLERANCES)


def _covered(exit_, tile: str) -> np.ndarray:
    """Columns the leaf actually occupies.

    Everywhere else JSBACH substitutes placeholders (`tile_fract_zero` sets the
    surface to a flat 280 K, mo_seb_land.f90:1128-1135), so comparing there would
    measure the placeholder, not the solve.
    """
    return exit_.fract(tile=tile).asnumpy() > 0.0


def _phase_change_limits(weq_snow_soil: np.ndarray, tile: str) -> tuple[np.ndarray, np.ndarray]:
    """`get_phasechange_energy_limits` (mo_seb_land.f90:1211) at `l_freeze = .FALSE.`.

    Freezing is off in this experiment, so `le_freeze_pot` is zero everywhere and the
    only phase change left is snowmelt. Glaciers are treated as an unlimited ice
    supply, capped at 1 m water equivalent per step.
    """
    scale = phy_const.WATER_DENSITY * phy_const.LATENT_HEAT_FOR_FUSION
    le_freeze_pot = np.zeros_like(weq_snow_soil)
    le_melt_pot = np.full_like(weq_snow_soil, -scale) if tile == "glac" else -weq_snow_soil * scale
    return le_freeze_pot, le_melt_pot


@pytest.mark.datatest
@pytest.mark.parametrize("experiment_description", [test_defs.Experiments.EXCLAIM_PLANET_AES])
@pytest.mark.parametrize("date", SSE_DATES)
@pytest.mark.parametrize("tile", sorted(TETENS))
def test_ground_heat_flux_reaches_seb_one_step_late(
    date: str,
    tile: str,
    *,
    data_provider,
) -> None:
    """SEB reads the ground heat flux SSE left on the *previous* step.

    ICON says so in a comment (mo_seb_land.f90:417-425: "will be updated later in
    the SSE_ process") and the task queue implies it, but the dataset can settle it:
    SEB's own copies, taken when SEB ran, are serialized alongside SSE's. They must
    equal SSE's values at entry and not at exit.

    This matters beyond bookkeeping. A lagged coupling can be integrated by running
    the two processes in order; a simultaneous one would need an inner iteration. The
    whole shape of the eventual SSE+SEB step rests on this being a lag.
    """
    entry = data_provider.from_sse_solve_entry_savepoint(date=date)
    exit_ = data_provider.from_sse_solve_exit_savepoint(date=date)
    covered = _covered(exit_, tile)

    seb_saw_hflx = exit_.seb_forc_hflx(tile=tile).asnumpy()[covered]
    seb_saw_hcap = exit_.seb_heat_cap(tile=tile).asnumpy()[covered]

    np.testing.assert_array_equal(
        seb_saw_hflx,
        entry.grnd_hflx(tile=tile).asnumpy()[covered],
        err_msg="SEB's forc_hflx is not SSE's grnd_hflx from the previous step",
    )
    np.testing.assert_array_equal(
        seb_saw_hcap,
        entry.hcap_grnd(tile=tile).asnumpy()[covered],
        err_msg="SEB's heat_cap is not SSE's hcap_grnd from the previous step",
    )
    # The lag is only meaningful if the same-step value actually differs; otherwise
    # this test would pass on a dataset where the two are indistinguishable.
    same_step = exit_.grnd_hflx(tile=tile).asnumpy()[covered]
    assert np.max(np.abs(seb_saw_hflx - same_step)) > 0.0, (
        "grnd_hflx does not change across the step, so the lag is untestable here"
    )


@pytest.mark.datatest
@pytest.mark.parametrize("experiment_description", [test_defs.Experiments.EXCLAIM_PLANET_AES])
@pytest.mark.parametrize("date", SSE_DATES)
@pytest.mark.parametrize("tile", sorted(TETENS))
def test_surface_energy_balance_matches_icon(
    date: str,
    tile: str,
    *,
    data_provider,
    backend,
    seb_tolerances: SebTolerances,
) -> None:
    """The ported tmx solve, driven by ICON's forcing, on one leaf tile."""
    entry = data_provider.from_sse_solve_entry_savepoint(date=date)
    exit_ = data_provider.from_sse_solve_exit_savepoint(date=date)

    delta_time = entry.dtime()
    covered = _covered(exit_, tile)
    assert covered.any(), f"leaf {tile} covers no column"

    weq_snow_soil = entry.weq_snow_soil(tile=tile).asnumpy()
    le_freeze_pot, le_melt_pot = _phase_change_limits(weq_snow_soil, tile)
    allocator = backend
    as_field = lambda a: gtx.as_field((dims.CellDim,), a, allocator=allocator)  # noqa: E731

    num_cells = weq_snow_soil.shape[0]
    outputs = {
        name: gtx.zeros({dims.CellDim: num_cells}, dtype=ta.wpfloat, allocator=allocator)
        for name in ("s_star", "t_unfilt", "qsat_star", "le_phase_change")
    }
    tetens_a, tetens_b = TETENS[tile]

    surface_energy.surface_energy_balance.with_backend(backend)(
        t=entry.seb_t(tile=tile),
        press_srf=exit_.press_srf(),
        t_acoef=exit_.t_acoef(),
        t_bcoef=exit_.t_bcoef(),
        q_acoef=exit_.q_acoef(),
        q_bcoef=exit_.q_bcoef(),
        rad_srf_net=exit_.rad_srf_net(tile=tile),
        heat_trans_coef=exit_.heat_trans_coef(tile=tile),
        fact_q_air=entry.fact_q_air(tile=tile),
        fact_qsat_srf=entry.fact_qsat_srf(tile=tile),
        grnd_hflx=entry.grnd_hflx(tile=tile),
        hcap_grnd=entry.hcap_grnd(tile=tile),
        fract_snow=entry.fract_snow(tile=tile),
        le_freeze_pot=as_field(le_freeze_pot),
        le_melt_pot=as_field(le_melt_pot),
        alpha=ALPHA,
        delta_time=delta_time,
        tetens_a=tetens_a,
        tetens_b=tetens_b,
        horizontal_start=gtx.int32(0),
        horizontal_end=gtx.int32(num_cells),
        **outputs,
    )

    gates = {
        "s_star": dict(rtol=seb_tolerances.rtol),
        "t_unfilt": dict(rtol=seb_tolerances.rtol),
        "qsat_star": dict(rtol=seb_tolerances.qsat_rtol),
        "le_phase_change": dict(atol=seb_tolerances.le_atol),
    }
    for name, gate in gates.items():
        reference = getattr(exit_, name)(tile=tile).asnumpy()[covered]
        computed = outputs[name].asnumpy()[covered]
        test_utils.assert_dallclose(computed, reference, err_msg=f"{tile}/{name}", **gate)


@pytest.mark.datatest
@pytest.mark.parametrize("experiment_description", [test_defs.Experiments.EXCLAIM_PLANET_AES])
@pytest.mark.parametrize("date", SSE_DATES)
@pytest.mark.parametrize("tile", sorted(TETENS))
def test_saturation_humidity_matches_icon(
    date: str,
    tile: str,
    *,
    data_provider,
) -> None:
    """The Tetens saturation humidity, isolated from the solve that uses it.

    ICON serializes `qsat_star` only *after* it has been carried to the new
    temperature, so there is no direct reference for the value the solve starts
    from. But that update is invertible -- it is
    `qsat_out = qsat_in + dQdT * (t_unfilt - t)` (mo_seb_land.f90:1196) -- so ICON's
    own outputs give back the `qsat_in` it used, and that can be compared against the
    port.

    Worth having separately: when the assembled solve was wrong by 0.1 K, this said
    the thermodynamics were exact to 1e-15 and sent the search to the forcing
    instead, which is where the two bugs actually were.
    """
    entry = data_provider.from_sse_solve_entry_savepoint(date=date)
    exit_ = data_provider.from_sse_solve_exit_savepoint(date=date)
    covered = _covered(exit_, tile)
    tetens_a, tetens_b = TETENS[tile]

    t = entry.seb_t(tile=tile).asnumpy()[covered]
    press = exit_.press_srf().asnumpy()[covered]

    def qsat(temperature: np.ndarray) -> np.ndarray:
        vapour = phy_const.TETENS_P0 * np.exp(
            tetens_a * (temperature - phy_const.MELTING_TEMPERATURE) / (temperature - tetens_b)
        )
        return phy_const.RD_O_RV * vapour / (press - (1.0 - phy_const.RD_O_RV) * vapour)

    ported = qsat(t)
    dqsat_dt = (qsat(t + 1.0e-3) - ported) * 1.0e3
    icons = exit_.qsat_star(tile=tile).asnumpy()[covered] - dqsat_dt * (
        exit_.t_unfilt(tile=tile).asnumpy()[covered] - t
    )
    np.testing.assert_allclose(ported, icons, rtol=1.0e-12)


@pytest.mark.datatest
@pytest.mark.parametrize("experiment_description", [test_defs.Experiments.EXCLAIM_PLANET_AES])
@pytest.mark.parametrize("date", SSE_DATES[:1])
@pytest.mark.parametrize("tile", sorted(TETENS))
def test_dry_static_energy_conversion_is_a_constant(
    date: str,
    tile: str,
    *,
    data_provider,
) -> None:
    """`t2s_conv` is `cvd` exactly, not a field.

    The Fortran computes it as `s_old / t_old` (mo_seb_land.f90:432) where `s_old`
    comes from `surface_dry_static_energy`. Coupled and under tmx that function is
    just `t * cvd` with no humidity correction, so the ratio collapses to a constant
    -- which is why the port folds it in rather than carrying a field. If the
    standalone or non-tmx path were ever validated here, this would stop holding, and
    this test is what would say so.
    """
    exit_ = data_provider.from_sse_solve_exit_savepoint(date=date)
    covered = _covered(exit_, tile)
    ratio = (
        exit_.s_star(tile=tile).asnumpy()[covered] / exit_.t_unfilt(tile=tile).asnumpy()[covered]
    )
    np.testing.assert_allclose(ratio, phy_const.CVD, rtol=1.0e-15)
