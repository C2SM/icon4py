# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from unittest import mock

import cffi
import gt4py.next as gtx
import numpy as np
import pytest

from icon4py.bindings import advection_wrapper, common as wrapper_common, grid_wrapper
from icon4py.model.atmosphere.tracer_advection import tracer_advection, tracer_advection_states
from icon4py.model.common import dimension as dims, quantities as qty
from icon4py.model.common.grid import horizontal as h_grid
from icon4py.model.common.utils import data_allocation as data_alloc
from icon4py.model.testing import definitions as test_defs
from icon4py.tools.py2fgen import test_utils

from . import utils
from .test_grid_init import grid_init


ACCEPTED_SWITCHES = dict(ihadv_tracer=2, itype_hlimit=4, ivadv_tracer=3, itype_vlimit=1)


def _switch_arrays(ntracer, **overrides):
    values = {**ACCEPTED_SWITCHES, **overrides}
    return {
        name: test_utils.array_to_array_info(np.full(ntracer, value, dtype=np.int32))
        for name, value in values.items()
    }


def _init_kwargs(interpolation_savepoint, metrics_savepoint, icon_grid, ntracer, **overrides):
    # the raw Fortran layouts, as in test_dycore_wrapper: the wrapper applies the fixes
    pos_on_tplane_e_1 = interpolation_savepoint._get_field(
        "pos_on_tplane_e_x", dims.EdgeDim, dims.E2CDim
    )
    pos_on_tplane_e_2 = interpolation_savepoint._get_field(
        "pos_on_tplane_e_y", dims.EdgeDim, dims.E2CDim
    )
    rbf_vec_coeff_e = interpolation_savepoint._get_field(
        "rbf_vec_coeff_e", dims.E2C2EDim, dims.EdgeDim
    )
    ddqz_z_full = np.reciprocal(metrics_savepoint.inv_ddqz_z_full().asnumpy())
    ones = np.ones(icon_grid.num_levels)
    return dict(
        geofac_div=test_utils.array_to_array_info(interpolation_savepoint.geofac_div().ndarray),
        rbf_vec_coeff_e=test_utils.array_to_array_info(rbf_vec_coeff_e.ndarray),
        pos_on_tplane_e_1=test_utils.array_to_array_info(pos_on_tplane_e_1.ndarray),
        pos_on_tplane_e_2=test_utils.array_to_array_info(pos_on_tplane_e_2.ndarray),
        lsq_pseudoinv_1=test_utils.array_to_array_info(
            interpolation_savepoint.lsq_pseudoinv_1().ndarray
        ),
        lsq_pseudoinv_2=test_utils.array_to_array_info(
            interpolation_savepoint.lsq_pseudoinv_2().ndarray
        ),
        ddqz_z_full=test_utils.array_to_array_info(ddqz_z_full),
        deepatmo_divh=test_utils.array_to_array_info(ones),
        deepatmo_divzl=test_utils.array_to_array_info(ones),
        deepatmo_divzu=test_utils.array_to_array_info(ones),
        ntracer=ntracer,
        **{**_switch_arrays(ntracer), **overrides},
        backend=wrapper_common.BackendIntEnum.DEFAULT,
    )


@pytest.mark.datatest
@pytest.mark.parametrize("experiment_description", [test_defs.Experiments.MCH_CH_R04B09])
@pytest.mark.parametrize("backend", [None])
def test_advection_wrapper_granule_inputs(  # noqa: PLR0917 [too-many-positional-arguments]
    interpolation_savepoint,
    metrics_savepoint,
    grid_savepoint,
    grid_init,  # initializes the grid as side-effect
    icon_grid,
    experiment,
):
    kwargs = _init_kwargs(interpolation_savepoint, metrics_savepoint, icon_grid, ntracer=6)

    expected_config = tracer_advection.AdvectionConfig(
        horizontal_advection_type=tracer_advection.HorizontalAdvectionType(2),
        horizontal_advection_limiter=tracer_advection.HorizontalAdvectionLimiter(4),
        vertical_advection_type=tracer_advection.VerticalAdvectionType(3),
        vertical_advection_limiter=tracer_advection.VerticalAdvectionLimiter(1),
    )
    expected_interpolation_state = tracer_advection_states.AdvectionInterpolationState(
        geofac_div=interpolation_savepoint.geofac_div(),
        rbf_vec_coeff_e=interpolation_savepoint.rbf_vec_coeff_e(),
        pos_on_tplane_e_1=interpolation_savepoint.pos_on_tplane_e_x(),
        pos_on_tplane_e_2=interpolation_savepoint.pos_on_tplane_e_y(),
    )
    expected_least_squares_state = tracer_advection_states.AdvectionLeastSquaresState(
        lsq_pseudoinv_1=interpolation_savepoint.lsq_pseudoinv_1(),
        lsq_pseudoinv_2=interpolation_savepoint.lsq_pseudoinv_2(),
    )
    ones = data_alloc.constant_field(icon_grid, 1.0, dims.KDim)
    expected_metric_state = tracer_advection_states.AdvectionMetricState(
        deepatmo_divh=ones,
        deepatmo_divzl=ones,
        deepatmo_divzu=ones,
        ddqz_z_full=_reciprocal_field(metrics_savepoint.inv_ddqz_z_full()),
    )

    previous_granule = advection_wrapper.granule
    with mock.patch(
        "icon4py.model.atmosphere.tracer_advection.tracer_advection.convert_config_to_advection"
    ) as mock_convert:
        advection_wrapper.advection_init(ffi=cffi.FFI(), perf_counters=None, **kwargs)
    try:
        _, captured = mock_convert.call_args
        grid_state = grid_wrapper.grid_state

        # compare_objects cannot compare enum members, the config is compared by equality
        assert captured["config"] == expected_config
        for name, expected in {
            "interpolation_state": expected_interpolation_state,
            "least_squares_state": expected_least_squares_state,
            "metric_state": expected_metric_state,
            "edge_params": grid_state.edge_geometry,
            "cell_params": grid_state.cell_geometry,
        }.items():
            result, error_message = utils.compare_objects(captured[name], expected)
            assert result, f"{name} comparison failed: {error_message}"
        assert captured["grid"] is grid_state.grid
        assert captured["exchange"] is grid_state.exchange_runtime
        assert advection_wrapper.granule is not None
        assert advection_wrapper.granule.advection is mock_convert.return_value
    finally:
        advection_wrapper.granule = previous_granule


def _reciprocal_field(inv_field):
    return gtx.as_field(inv_field.domain, np.reciprocal(inv_field.asnumpy()))


@pytest.mark.datatest
@pytest.mark.parametrize("experiment_description", [test_defs.Experiments.MCH_CH_R04B09])
@pytest.mark.parametrize("backend", [None])
def test_advection_init_refuses_unaccepted_configuration(
    interpolation_savepoint, metrics_savepoint, grid_init, icon_grid, experiment
):
    kwargs = _init_kwargs(
        interpolation_savepoint,
        metrics_savepoint,
        icon_grid,
        ntracer=6,
        **_switch_arrays(6, ivadv_tracer=0, itype_vlimit=0),
    )
    previous_granule = advection_wrapper.granule
    with pytest.raises(NotImplementedError, match=r"Option 'ivadv_tracer=0' for tracer 1 "):
        advection_wrapper.advection_init(ffi=cffi.FFI(), perf_counters=None, **kwargs)
    assert advection_wrapper.granule is previous_granule


@pytest.mark.datatest
@pytest.mark.parametrize("experiment_description", [test_defs.Experiments.MCH_CH_R04B09])
@pytest.mark.parametrize("backend", [None])
def test_advection_init_without_grid_raises(
    interpolation_savepoint, metrics_savepoint, icon_grid, experiment, monkeypatch
):
    kwargs = _init_kwargs(interpolation_savepoint, metrics_savepoint, icon_grid, ntracer=6)
    monkeypatch.setattr(grid_wrapper, "grid_state", None)
    with pytest.raises(RuntimeError, match="grid_init"):
        advection_wrapper.advection_init(ffi=cffi.FFI(), perf_counters=None, **kwargs)


# The single-step cases of the integration test (model/atmosphere/tracer_advection/tests/
# tracer_advection/integration_tests/test_tracer_advection.py): date, even_timestep, the
# serialization's tracer case and the ICON switches ihadv/itype_hlimit/ivadv/itype_vlimit. Through
# the bindings the savepoint tracer always goes into the qv slot of a one-tracer configuration.
HORIZONTAL_ONLY = dict(ihadv_tracer=2, itype_hlimit=4, ivadv_tracer=0, itype_vlimit=0)
VERTICAL_ONLY = dict(ihadv_tracer=0, itype_hlimit=0, ivadv_tracer=3, itype_vlimit=1)
TRACERS = ("qv", "qc", "qi", "qr", "qs", "qg")


def _run_kwargs(
    advection_init_savepoint,
    icon_grid,
    savepoint_tracer,
    *,
    even_timestep,
    tracers=("qv",),
    with_new=None,
):
    """
    The arguments of advection_run: the savepoint tracer in every slot of `tracers`, None else.

    Returns the kwargs and the numpy arrays behind the outputs (written in place by the wrapper).
    """
    sp = advection_init_savepoint
    with_new = tracers if with_new is None else with_new
    tracer_now = sp.tracer(savepoint_tracer).ndarray
    grf_tend = sp.grf_tend_tracer(savepoint_tracer, qty.GrfTendencyOfQvOnCellK).ndarray
    shape_cells, shape_edges = grf_tend.shape, sp.vn_traj().ndarray.shape
    shape_half = (shape_cells[0], icon_grid.num_levels + 1)

    def _info(array):
        if array is None:  # an absent optional is a NULL pointer
            return test_utils.array_info(cffi.FFI().NULL, (0, 0), False, True)
        return test_utils.array_to_array_info(array)

    outputs: dict[str, np.ndarray] = {}
    kwargs: dict = {}
    for name in TRACERS:
        given = name in tracers
        kwargs[f"{name}_now"] = _info(tracer_now if given else None)
        if name in with_new:
            outputs[f"{name}_new"] = np.zeros(shape_cells, order="F")
            outputs[f"hfl_{name}"] = np.zeros(shape_edges, order="F")
            outputs[f"vfl_{name}"] = np.zeros(shape_half, order="F")
        kwargs[f"grf_tend_{name}"] = _info(grf_tend if given else None)
    for key in [f"{n}_new" for n in TRACERS] + [
        f"{p}_{n}" for p in ("hfl", "vfl") for n in TRACERS
    ]:
        kwargs[key] = _info(outputs.get(key))
    kwargs.update(
        ddt_qv_adv=_info(None),
        airmass_now=_info(sp.airmass_now().ndarray),
        airmass_new=_info(sp.airmass_new().ndarray),
        vn_traj=_info(sp.vn_traj().ndarray),
        mass_flx_me=_info(sp.mass_flx_me().ndarray),
        mass_flx_ic=_info(sp.mass_flx_ic().ndarray),
        dtime=sp.dtime(),
        even_timestep=even_timestep,
    )
    return kwargs, outputs


def _verify_single_step(icon_grid, outputs, exit_savepoint, savepoint_tracer, even_timestep):
    # Replicates verify_advection_fields of the advection package's tests (tests/tracer_advection/
    # utils.py), whose tests directory is not an installed package: index ranges and tolerances
    # (double precision) are the same.
    cell_domain, edge_domain = h_grid.domain(dims.CellDim), h_grid.domain(dims.EdgeDim)
    start_boundary = icon_grid.start_index(cell_domain(h_grid.Zone.LATERAL_BOUNDARY))
    start_boundary_2 = icon_grid.start_index(cell_domain(h_grid.Zone.LATERAL_BOUNDARY_LEVEL_2))
    start_nudging = icon_grid.start_index(cell_domain(h_grid.Zone.NUDGING))
    end_local = icon_grid.end_index(cell_domain(h_grid.Zone.LOCAL))
    end_end = icon_grid.end_index(cell_domain(h_grid.Zone.END))
    start_edge = icon_grid.start_index(edge_domain(h_grid.Zone.LATERAL_BOUNDARY_LEVEL_5))
    end_edge = icon_grid.end_index(edge_domain(h_grid.Zone.HALO))

    hfl_range = np.arange(start_edge, end_edge)
    vfl_range = (
        np.arange(start_boundary_2, end_end)
        if even_timestep
        else np.arange(start_nudging, end_local)
    )
    tracer_range = np.arange(start_boundary, end_local)

    hfl_ref = exit_savepoint.hfl_tracer(savepoint_tracer, qty.HorizontalFluxOfQvOnEdgeK)
    vfl_ref = exit_savepoint.vfl_tracer(savepoint_tracer, qty.VerticalFluxOfQvOnCellKHalf)
    tracer_ref = exit_savepoint.tracer(savepoint_tracer)
    # the comparison is not vacuous: the wrapper wrote into the output arrays
    assert np.any(outputs["qv_new"][tracer_range, :] != 0.0)
    np.testing.assert_allclose(
        outputs["hfl_qv"][hfl_range, :], hfl_ref.asnumpy()[hfl_range, :], rtol=1e-12, atol=1e-11
    )
    np.testing.assert_allclose(
        outputs["vfl_qv"][vfl_range, :], vfl_ref.asnumpy()[vfl_range, :], rtol=1e-12, atol=2e-14
    )
    np.testing.assert_allclose(
        outputs["qv_new"][tracer_range, :],
        tracer_ref.asnumpy()[tracer_range, :],
        rtol=1e-12,
        atol=1e-16,
    )


@pytest.mark.datatest
@pytest.mark.parametrize("experiment_description", [test_defs.Experiments.MCH_CH_R04B09])
@pytest.mark.parametrize("backend", [None])
@pytest.mark.parametrize(
    "date, even_timestep, savepoint_tracer, switches",
    [
        ("2021-06-20T12:00:10.000", False, 1, HORIZONTAL_ONLY),
        ("2021-06-20T12:00:20.000", True, 1, HORIZONTAL_ONLY),
        ("2021-06-20T12:00:10.000", False, 4, VERTICAL_ONLY),
        ("2021-06-20T12:00:20.000", True, 4, VERTICAL_ONLY),
    ],
)
def test_advection_wrapper_single_step(  # noqa: PLR0917 [too-many-positional-arguments]
    date,
    even_timestep,
    savepoint_tracer,
    switches,
    interpolation_savepoint,
    metrics_savepoint,
    grid_savepoint,
    grid_init,
    icon_grid,
    experiment,
    advection_init_savepoint,
    advection_exit_savepoint,
):
    init_kwargs = _init_kwargs(
        interpolation_savepoint,
        metrics_savepoint,
        icon_grid,
        ntracer=1,
        **_switch_arrays(1, **switches),
    )
    run_kwargs, outputs = _run_kwargs(
        advection_init_savepoint, icon_grid, savepoint_tracer, even_timestep=even_timestep
    )
    previous_granule = advection_wrapper.granule
    try:
        # the horizontal-only and vertical-only configurations are outside the accepted set (B3),
        # which is checked on its own in the init tests: bypass it to exercise the component
        with mock.patch(
            "icon4py.bindings.advection_wrapper.check_accepted_advection_configuration"
        ):
            advection_wrapper.advection_init(ffi=cffi.FFI(), perf_counters=None, **init_kwargs)
        advection_wrapper.advection_run(ffi=cffi.FFI(), perf_counters=None, **run_kwargs)
        _verify_single_step(
            icon_grid, outputs, advection_exit_savepoint, savepoint_tracer, even_timestep
        )
    finally:
        advection_wrapper.granule = previous_granule


@pytest.mark.datatest
@pytest.mark.parametrize("experiment_description", [test_defs.Experiments.MCH_CH_R04B09])
@pytest.mark.parametrize("backend", [None])
@pytest.mark.parametrize("date", ["2021-06-20T12:00:10.000"])
def test_advection_run_without_qg(  # noqa: PLR0917 [too-many-positional-arguments]
    interpolation_savepoint,
    metrics_savepoint,
    grid_init,
    icon_grid,
    experiment,
    advection_init_savepoint,
):
    # ICON passes qg as an unassociated pointer without graupel (inwp_gscp=1): ntracer=5
    init_kwargs = _init_kwargs(interpolation_savepoint, metrics_savepoint, icon_grid, ntracer=5)
    run_kwargs, outputs = _run_kwargs(
        advection_init_savepoint, icon_grid, 1, even_timestep=False, tracers=("qv", "qc")
    )
    assert run_kwargs["qg_now"][0] == cffi.FFI().NULL and run_kwargs["qg_new"][0] == cffi.FFI().NULL
    previous_granule = advection_wrapper.granule
    try:
        advection_wrapper.advection_init(ffi=cffi.FFI(), perf_counters=None, **init_kwargs)
        advection_wrapper.advection_run(ffi=cffi.FFI(), perf_counters=None, **run_kwargs)
    finally:
        advection_wrapper.granule = previous_granule
    for name in ("qv_new", "qc_new"):
        assert np.any(outputs[name] != 0.0), name


@pytest.mark.datatest
@pytest.mark.parametrize("experiment_description", [test_defs.Experiments.MCH_CH_R04B09])
@pytest.mark.parametrize("backend", [None])
@pytest.mark.parametrize("date", ["2021-06-20T12:00:10.000"])
def test_advection_run_tracer_without_new_raises(  # noqa: PLR0917 [too-many-positional-arguments]
    interpolation_savepoint,
    metrics_savepoint,
    grid_init,
    icon_grid,
    experiment,
    advection_init_savepoint,
):
    init_kwargs = _init_kwargs(interpolation_savepoint, metrics_savepoint, icon_grid, ntracer=5)
    run_kwargs, _ = _run_kwargs(
        advection_init_savepoint,
        icon_grid,
        1,
        even_timestep=False,
        tracers=("qv", "qc"),
        with_new=("qv",),
    )
    assert run_kwargs["qc_now"][0] != cffi.FFI().NULL and run_kwargs["qc_new"][0] == cffi.FFI().NULL
    previous_granule = advection_wrapper.granule
    try:
        advection_wrapper.advection_init(ffi=cffi.FFI(), perf_counters=None, **init_kwargs)
        with pytest.raises(ValueError, match="qc"):
            advection_wrapper.advection_run(ffi=cffi.FFI(), perf_counters=None, **run_kwargs)
    finally:
        advection_wrapper.granule = previous_granule


@pytest.mark.datatest
@pytest.mark.parametrize("experiment_description", [test_defs.Experiments.MCH_CH_R04B09])
@pytest.mark.parametrize("backend", [None])
@pytest.mark.parametrize("date", ["2021-06-20T12:00:10.000"])
def test_advection_run_without_init_raises(
    grid_init, icon_grid, experiment, advection_init_savepoint, monkeypatch
):
    run_kwargs, _ = _run_kwargs(advection_init_savepoint, icon_grid, 1, even_timestep=False)
    monkeypatch.setattr(advection_wrapper, "granule", None)
    with pytest.raises(RuntimeError, match="advection_init"):
        advection_wrapper.advection_run(ffi=cffi.FFI(), perf_counters=None, **run_kwargs)
