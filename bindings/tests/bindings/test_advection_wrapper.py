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
from icon4py.model.common import dimension as dims, model_backends, quantities as qty
from icon4py.model.common.grid import horizontal as h_grid
from icon4py.model.common.utils import data_allocation as data_alloc
from icon4py.model.testing import definitions as test_defs
from icon4py.tools.py2fgen import test_utils

from . import utils
from .test_grid_init import _grid_init_kwargs, grid_init


ACCEPTED_SWITCHES = dict(ihadv_tracer=2, itype_hlimit=4, ivadv_tracer=3, itype_vlimit=1)
TRACERS = ("qv", "qc", "qi", "qr", "qs", "qg")


def _switch_arrays(ntracer, **overrides):
    values = {**ACCEPTED_SWITCHES, **overrides}
    return {
        name: test_utils.array_to_array_info(np.full(ntracer, value, dtype=np.int32))
        for name, value in values.items()
    }


def _to_info(array, device=False):
    """The ArrayInfo of an array, moved to the device (Fortran order) if `device`."""
    if device:
        import cupy as cp  # noqa: PLC0415 [import-outside-top-level] only needed on the device

        array = cp.asfortranarray(cp.asarray(array))
    return test_utils.array_to_array_info(array)


def _distinct_deepatmo(num_levels):
    # three different profiles: a swap of divh, divzl and divzu in the wrapper changes the state
    return (
        np.linspace(1.0, 1.1, num_levels),
        np.linspace(2.0, 2.1, num_levels),
        np.linspace(3.0, 3.1, num_levels),
    )


def _init_kwargs(
    interpolation_savepoint,
    metrics_savepoint,
    icon_grid,
    ntracer,
    *,
    device=False,
    selector=wrapper_common.BackendIntEnum.DEFAULT,
    deepatmo=None,
    **overrides,
):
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
    if deepatmo is None:
        ones = np.ones(icon_grid.num_levels)
        deepatmo = (ones, ones, ones)
    divh, divzl, divzu = deepatmo
    return dict(
        geofac_div=_to_info(interpolation_savepoint.geofac_div().ndarray, device),
        rbf_vec_coeff_e=_to_info(rbf_vec_coeff_e.ndarray, device),
        pos_on_tplane_e_1=_to_info(pos_on_tplane_e_1.ndarray, device),
        pos_on_tplane_e_2=_to_info(pos_on_tplane_e_2.ndarray, device),
        lsq_pseudoinv_1=_to_info(interpolation_savepoint.lsq_pseudoinv_1().ndarray, device),
        lsq_pseudoinv_2=_to_info(interpolation_savepoint.lsq_pseudoinv_2().ndarray, device),
        ddqz_z_full=_to_info(ddqz_z_full, device),
        deepatmo_divh=_to_info(divh, device),
        deepatmo_divzl=_to_info(divzl, device),
        deepatmo_divzu=_to_info(divzu, device),
        ntracer=ntracer,
        **{**_switch_arrays(ntracer), **overrides},
        backend=selector,
    )


@pytest.mark.datatest
@pytest.mark.parametrize("experiment_description", [test_defs.Experiments.MCH_CH_R04B09])
@pytest.mark.parametrize("backend", [None])
def test_advection_wrapper_granule_inputs(
    interpolation_savepoint,
    metrics_savepoint,
    grid_init,  # initializes the grid as side-effect
    icon_grid,
    experiment,
):
    deepatmo = _distinct_deepatmo(icon_grid.num_levels)
    kwargs = _init_kwargs(
        interpolation_savepoint, metrics_savepoint, icon_grid, ntracer=6, deepatmo=deepatmo
    )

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
    expected_metric_state = tracer_advection_states.AdvectionMetricState(
        deepatmo_divh=gtx.as_field([dims.KDim], deepatmo[0]),
        deepatmo_divzl=gtx.as_field([dims.KDim], deepatmo[1]),
        deepatmo_divzu=gtx.as_field([dims.KDim], deepatmo[2]),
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
        # the backend selector DEFAULT on host arrays: a CPU descriptor without a factory
        assert captured["backend"] == {"device": model_backends.CPU}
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
        assert advection_wrapper.granule.tracers.active_names == TRACERS
    finally:
        advection_wrapper.granule = previous_granule


def _reciprocal_field(inv_field):
    return gtx.as_field(inv_field.domain, np.reciprocal(inv_field.asnumpy()))


@pytest.mark.datatest
@pytest.mark.parametrize("experiment_description", [test_defs.Experiments.MCH_CH_R04B09])
@pytest.mark.parametrize("backend", [None])
def test_advection_init_refuses_unaccepted_configuration(  # noqa: PLR0917 [too-many-positional-arguments]
    interpolation_savepoint, metrics_savepoint, grid_init, icon_grid, experiment, monkeypatch
):
    kwargs = _init_kwargs(
        interpolation_savepoint,
        metrics_savepoint,
        icon_grid,
        ntracer=6,
        **_switch_arrays(6, ivadv_tracer=0, itype_vlimit=0),
    )
    # a sentinel (not None) shows that the refusal leaves the previous granule in place
    sentinel = mock.sentinel.previous_granule
    monkeypatch.setattr(advection_wrapper, "granule", sentinel)
    with pytest.raises(NotImplementedError, match=r"Option 'ivadv_tracer=0' for tracer 1 "):
        advection_wrapper.advection_init(ffi=cffi.FFI(), perf_counters=None, **kwargs)
    assert advection_wrapper.granule is sentinel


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

_DEFAULT, _GTFN, _DACE = (
    wrapper_common.BackendIntEnum.DEFAULT,
    wrapper_common.BackendIntEnum.GTFN,
    wrapper_common.BackendIntEnum.DACE,
)
_HORIZONTAL_ODD = ("2021-06-20T12:00:10.000", False, 1, HORIZONTAL_ONLY)
_HORIZONTAL_EVEN = ("2021-06-20T12:00:20.000", True, 1, HORIZONTAL_ONLY)
_VERTICAL_ODD = ("2021-06-20T12:00:10.000", False, 4, VERTICAL_ONLY)
_VERTICAL_EVEN = ("2021-06-20T12:00:20.000", True, 4, VERTICAL_ONLY)


def _single_step_param(selector, case):
    _, even_timestep, _, switches = case
    kind = "horizontal" if switches is HORIZONTAL_ONLY else "vertical"
    return pytest.param(
        selector,
        *case,
        id=f"{selector.name}-{kind}-{'even' if even_timestep else 'odd'}",
    )


# All four cases for the default selector; the two cases that cover both fluxes and both time
# levels (10 s horizontal-only, 20 s vertical-only) for the others, to bound the compile time.
SINGLE_STEP_CASES = [
    _single_step_param(_DEFAULT, case)
    for case in (_HORIZONTAL_ODD, _HORIZONTAL_EVEN, _VERTICAL_ODD, _VERTICAL_EVEN)
] + [
    _single_step_param(selector, case)
    for selector in (_GTFN, _DACE)
    for case in (_HORIZONTAL_ODD, _VERTICAL_EVEN)
]
DEVICE_SINGLE_STEP_CASES = [
    _single_step_param(selector, case)
    for selector in (_DEFAULT, _GTFN)
    for case in (_HORIZONTAL_ODD, _VERTICAL_EVEN)
]


def _run_kwargs(
    advection_init_savepoint,
    icon_grid,
    savepoint_tracer,
    *,
    even_timestep,
    tracers=("qv",),
    with_new=None,
    with_ddt_qv_adv=False,
    device=False,
    padded=False,
):
    """
    The arguments of advection_run: the savepoint tracer in every slot of `tracers`, None else.

    With `padded` every array has ``icon_grid.num_edges`` rows, as with ICON's ``nproma``
    padding: the extra rows of the inputs are NaN, those of the outputs NaN too (the
    ``ddt_qv_adv`` fill value stays -999). With `device` the arrays are cupy arrays.

    Returns the kwargs and the arrays behind the outputs (written in place by the wrapper).
    """
    sp = advection_init_savepoint
    with_new = tracers if with_new is None else with_new
    tracer_now = sp.tracer(savepoint_tracer).ndarray
    grf_tend = sp.grf_tend_tracer(savepoint_tracer, qty.GrfTendencyOfQvOnCellK).ndarray
    shape_cells, shape_edges = grf_tend.shape, sp.vn_traj().ndarray.shape
    shape_half = (shape_cells[0], icon_grid.num_levels + 1)
    rows = icon_grid.num_edges

    def _padded(array, fill=np.nan, shape=None):
        if not padded:
            return array
        shape = array.shape if shape is None else shape
        result = np.full((rows, *shape[1:]), fill, order="F")
        result[: shape[0]] = array
        return result

    def _info(array):
        if array is None:  # an absent optional is a NULL pointer
            return test_utils.array_info(cffi.FFI().NULL, (0, 0), False, True)
        return _to_info(array, device)

    def _output(shape, fill=0.0):
        array = _padded(np.full(shape, fill, order="F"), fill=fill if fill != 0.0 else np.nan)
        if device:
            import cupy as cp  # noqa: PLC0415 [import-outside-top-level] only needed on the device

            array = cp.asfortranarray(cp.asarray(array))
        return array

    outputs: dict = {}
    kwargs: dict = {}
    for name in TRACERS:
        given = name in tracers
        kwargs[f"{name}_now"] = _info(_padded(tracer_now) if given else None)
        if name in with_new:
            outputs[f"{name}_new"] = _output(shape_cells)
            outputs[f"hfl_{name}"] = _output(shape_edges)
            outputs[f"vfl_{name}"] = _output(shape_half)
        kwargs[f"grf_tend_{name}"] = _info(_padded(grf_tend) if given else None)
    for key in [f"{n}_new" for n in TRACERS] + [
        f"{p}_{n}" for p in ("hfl", "vfl") for n in TRACERS
    ]:
        kwargs[key] = _info(outputs.get(key))
    if with_ddt_qv_adv:
        outputs["ddt_qv_adv"] = _output(shape_cells, fill=-999.0)
    kwargs.update(
        ddt_qv_adv=_info(outputs.get("ddt_qv_adv")),
        airmass_now=_info(_padded(sp.airmass_now().ndarray)),
        airmass_new=_info(_padded(sp.airmass_new().ndarray)),
        vn_traj=_info(_padded(sp.vn_traj().ndarray)),
        mass_flx_me=_info(_padded(sp.mass_flx_me().ndarray)),
        mass_flx_ic=_info(_padded(sp.mass_flx_ic().ndarray)),
        dtime=sp.dtime(),
        even_timestep=even_timestep,
    )
    return kwargs, outputs


def _to_host(array):
    return array.get() if hasattr(array, "get") else array


def _verify_single_step(  # noqa: PLR0917 [too-many-positional-arguments]
    icon_grid,
    outputs,
    exit_savepoint,
    init_savepoint,
    savepoint_tracer,
    even_timestep,
    active_flux,
):
    # Replicates verify_advection_fields of the advection package's tests (tests/tracer_advection/
    # utils.py), whose tests directory is not an installed package: index ranges and tolerances
    # (double precision) are the same.
    outputs = {key: _to_host(array) for key, array in outputs.items()}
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
    # the comparison is not vacuous: the wrapper wrote into the output arrays, and the flux
    # of the active direction is not zero (the other one is zero in the reference)
    assert np.any(outputs["qv_new"][tracer_range, :] != 0.0)
    active_range = hfl_range if active_flux == "hfl_qv" else vfl_range
    assert np.any(outputs[active_flux][active_range, :] != 0.0)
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

    # the optional tendency output: written on NUDGING..LOCAL only, -999 (also in the padding) else
    ddt = outputs["ddt_qv_adv"]
    num_cells = icon_grid.num_cells
    tracer_now = init_savepoint.tracer(savepoint_tracer).asnumpy()
    expected = (outputs["qv_new"][:num_cells] - tracer_now) / init_savepoint.dtime()
    assert end_local > start_nudging
    assert np.any(expected[start_nudging:end_local] != 0)
    np.testing.assert_allclose(
        ddt[start_nudging:end_local], expected[start_nudging:end_local], rtol=1e-12, atol=0.0
    )
    assert np.all(ddt[:start_nudging] == -999.0)
    assert np.all(ddt[end_local:] == -999.0)


def _single_step(  # noqa: PLR0917 [too-many-positional-arguments]
    selector,
    even_timestep,
    savepoint_tracer,
    switches,
    interpolation_savepoint,
    metrics_savepoint,
    icon_grid,
    advection_init_savepoint,
    advection_exit_savepoint,
    *,
    device=False,
    padded=False,
):
    init_kwargs = _init_kwargs(
        interpolation_savepoint,
        metrics_savepoint,
        icon_grid,
        ntracer=1,
        device=device,
        selector=selector,
        **_switch_arrays(1, **switches),
    )
    run_kwargs, outputs = _run_kwargs(
        advection_init_savepoint,
        icon_grid,
        savepoint_tracer,
        even_timestep=even_timestep,
        with_ddt_qv_adv=True,
        device=device,
        padded=padded,
    )
    previous_granule = advection_wrapper.granule
    try:
        # the horizontal-only and vertical-only configurations are outside the accepted set of the
        # ICON integration, which is checked on its own in the init tests: bypass it to exercise
        # the component
        with mock.patch(
            "icon4py.bindings.advection_wrapper.check_accepted_advection_configuration"
        ):
            advection_wrapper.advection_init(ffi=cffi.FFI(), perf_counters=None, **init_kwargs)
        advection_wrapper.advection_run(ffi=cffi.FFI(), perf_counters=None, **run_kwargs)
        _verify_single_step(
            icon_grid,
            outputs,
            advection_exit_savepoint,
            advection_init_savepoint,
            savepoint_tracer,
            even_timestep,
            "hfl_qv" if switches["ihadv_tracer"] else "vfl_qv",
        )
    finally:
        advection_wrapper.granule = previous_granule


@pytest.mark.datatest
@pytest.mark.parametrize("experiment_description", [test_defs.Experiments.MCH_CH_R04B09])
@pytest.mark.parametrize("backend", [None])
@pytest.mark.parametrize(
    "selector, date, even_timestep, savepoint_tracer, switches", SINGLE_STEP_CASES
)
def test_advection_wrapper_single_step(  # noqa: PLR0917 [too-many-positional-arguments]
    selector,
    date,
    even_timestep,
    savepoint_tracer,
    switches,
    interpolation_savepoint,
    metrics_savepoint,
    grid_init,
    icon_grid,
    experiment,
    advection_init_savepoint,
    advection_exit_savepoint,
):
    _single_step(
        selector,
        even_timestep,
        savepoint_tracer,
        switches,
        interpolation_savepoint,
        metrics_savepoint,
        icon_grid,
        advection_init_savepoint,
        advection_exit_savepoint,
    )


@pytest.mark.datatest
@pytest.mark.parametrize("experiment_description", [test_defs.Experiments.MCH_CH_R04B09])
@pytest.mark.parametrize("backend", [None])
@pytest.mark.parametrize(
    "date, even_timestep, savepoint_tracer, switches", [_HORIZONTAL_ODD, _VERTICAL_EVEN]
)
def test_advection_wrapper_single_step_nproma_padding(  # noqa: PLR0917 [too-many-positional-arguments]
    date,
    even_timestep,
    savepoint_tracer,
    switches,
    interpolation_savepoint,
    metrics_savepoint,
    grid_init,
    icon_grid,
    experiment,
    advection_init_savepoint,
    advection_exit_savepoint,
):
    # ICON passes every cell and edge field with nproma >= num_edges rows: the extra rows of the
    # inputs are NaN, so a read of the padding shows in the result
    _single_step(
        _DEFAULT,
        even_timestep,
        savepoint_tracer,
        switches,
        interpolation_savepoint,
        metrics_savepoint,
        icon_grid,
        advection_init_savepoint,
        advection_exit_savepoint,
        padded=True,
    )


def _require_gpu():
    pytest.importorskip("cupy")
    import cupy as cp  # noqa: PLC0415 [import-outside-top-level] after importorskip

    try:
        num_devices = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError:
        num_devices = 0
    if num_devices == 0:
        pytest.skip("no GPU device available")


@pytest.fixture
def grid_init_on_device(grid_savepoint, experiment):
    """``grid_init`` with cupy arrays for every array that py2fgen takes from the device."""
    _require_gpu()
    _dummy_int = np.array([], dtype=np.int32)
    _dummy_bool = np.array([], dtype=np.bool_)
    parallel_arrays = {
        "c_glb_index": test_utils.array_to_array_info(_dummy_int),
        "e_glb_index": test_utils.array_to_array_info(_dummy_int),
        "v_glb_index": test_utils.array_to_array_info(_dummy_int),
        "c_owner_mask": test_utils.array_to_array_info(_dummy_bool),
        "e_owner_mask": test_utils.array_to_array_info(_dummy_bool),
        "v_owner_mask": test_utils.array_to_array_info(_dummy_bool),
    }
    previous_grid_state = grid_wrapper.grid_state
    grid_wrapper.grid_init(
        cffi.FFI(),
        perf_counters=None,
        **_grid_init_kwargs(
            grid_savepoint, experiment, parallel_arrays=parallel_arrays, comm_id=None, device=True
        ),
    )
    yield
    grid_wrapper.grid_state = previous_grid_state


@pytest.mark.datatest
@pytest.mark.parametrize("experiment_description", [test_defs.Experiments.MCH_CH_R04B09])
@pytest.mark.parametrize("backend", [None])
@pytest.mark.parametrize(
    "selector, date, even_timestep, savepoint_tracer, switches", DEVICE_SINGLE_STEP_CASES
)
def test_advection_wrapper_single_step_on_device(  # noqa: PLR0917 [too-many-positional-arguments]
    selector,
    date,
    even_timestep,
    savepoint_tracer,
    switches,
    interpolation_savepoint,
    metrics_savepoint,
    grid_init_on_device,
    icon_grid,
    experiment,
    advection_init_savepoint,
    advection_exit_savepoint,
):
    # cupy arrays end to end (on_gpu=True in the wrapper), read back with .get() and compared
    # to the savepoints as on the host; skipped without cupy or a GPU
    _single_step(
        selector,
        even_timestep,
        savepoint_tracer,
        switches,
        interpolation_savepoint,
        metrics_savepoint,
        icon_grid,
        advection_init_savepoint,
        advection_exit_savepoint,
        device=True,
    )


def _init_and_run(
    interpolation_savepoint,
    metrics_savepoint,
    icon_grid,
    advection_init_savepoint,
    *,
    ntracer,
    tracers,
    with_new=None,
    stray_slots=(),
):
    """
    advection_init with ntracer, then advection_run with the given tracers; the outputs.

    `stray_slots` are run arguments (e.g. "qg_new") filled although their tracer is not given.
    """
    init_kwargs = _init_kwargs(interpolation_savepoint, metrics_savepoint, icon_grid, ntracer)
    run_kwargs, outputs = _run_kwargs(
        advection_init_savepoint,
        icon_grid,
        1,
        even_timestep=False,
        tracers=tracers,
        with_new=with_new,
    )
    if stray_slots:
        all_kwargs, all_outputs = _run_kwargs(
            advection_init_savepoint, icon_grid, 1, even_timestep=False, tracers=TRACERS
        )
        for slot in stray_slots:
            run_kwargs[slot] = all_kwargs[slot]
            outputs[slot] = all_outputs.get(slot)
    previous_granule = advection_wrapper.granule
    try:
        advection_wrapper.advection_init(ffi=cffi.FFI(), perf_counters=None, **init_kwargs)
        advection_wrapper.advection_run(ffi=cffi.FFI(), perf_counters=None, **run_kwargs)
    finally:
        advection_wrapper.granule = previous_granule
    return run_kwargs, outputs


@pytest.mark.datatest
@pytest.mark.parametrize("experiment_description", [test_defs.Experiments.MCH_CH_R04B09])
@pytest.mark.parametrize("backend", [None])
@pytest.mark.parametrize("date", ["2021-06-20T12:00:10.000"])
def test_advection_run_all_tracers(  # noqa: PLR0917 [too-many-positional-arguments]
    interpolation_savepoint,
    metrics_savepoint,
    grid_init,
    icon_grid,
    experiment,
    advection_init_savepoint,
):
    # ICON with graupel (inwp_gscp=2): ntracer=6, every slot given. The savepoint tracer is in
    # all six slots, so all outputs agree, and every tracer-quantity tag lookup is reached.
    _, outputs = _init_and_run(
        interpolation_savepoint,
        metrics_savepoint,
        icon_grid,
        advection_init_savepoint,
        ntracer=6,
        tracers=TRACERS,
    )
    for name in TRACERS:
        assert np.any(outputs[f"{name}_new"] != 0.0), name
        for prefix in ("hfl", "vfl"):
            assert np.any(outputs[f"{prefix}_{name}"] != 0.0), (prefix, name)
            np.testing.assert_allclose(
                outputs[f"{prefix}_{name}"], outputs[f"{prefix}_qv"], rtol=1e-12, atol=1e-14
            )
        np.testing.assert_allclose(outputs[f"{name}_new"], outputs["qv_new"], rtol=1e-12, atol=0.0)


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
    # ICON passes qg as an unassociated pointer without graupel (inwp_gscp=1): ntracer=5, qv..qs
    run_kwargs, outputs = _init_and_run(
        interpolation_savepoint,
        metrics_savepoint,
        icon_grid,
        advection_init_savepoint,
        ntracer=5,
        tracers=TRACERS[:5],
    )
    assert run_kwargs["qg_now"][0] == cffi.FFI().NULL and run_kwargs["qg_new"][0] == cffi.FFI().NULL
    for name in TRACERS[:5]:
        assert np.any(outputs[f"{name}_new"] != 0.0), name


@pytest.mark.datatest
@pytest.mark.parametrize("experiment_description", [test_defs.Experiments.MCH_CH_R04B09])
@pytest.mark.parametrize("backend", [None])
@pytest.mark.parametrize("date", ["2021-06-20T12:00:10.000"])
@pytest.mark.parametrize(
    "ntracer, tracers, message",
    [
        (6, TRACERS[:5], r"Tracer 'qg' is missing .* 'ntracer=6'"),
        (5, TRACERS, r"Tracer 'qg' is given .* 'ntracer=5'"),
        (5, ("qv", "qc", "qi", "qs"), r"Tracer 'qr' is missing .* 'ntracer=5'"),
    ],
    ids=["qg-missing-with-ntracer-6", "qg-given-with-ntracer-5", "qr-missing-with-ntracer-5"],
)
def test_advection_run_refuses_tracer_set_differing_from_init(  # noqa: PLR0917 [too-many-positional-arguments]
    interpolation_savepoint,
    metrics_savepoint,
    grid_init,
    icon_grid,
    experiment,
    advection_init_savepoint,
    ntracer,
    tracers,
    message,
):
    with pytest.raises(ValueError, match=message):
        _init_and_run(
            interpolation_savepoint,
            metrics_savepoint,
            icon_grid,
            advection_init_savepoint,
            ntracer=ntracer,
            tracers=tracers,
        )


@pytest.mark.datatest
@pytest.mark.parametrize("experiment_description", [test_defs.Experiments.MCH_CH_R04B09])
@pytest.mark.parametrize("backend", [None])
@pytest.mark.parametrize("date", ["2021-06-20T12:00:10.000"])
@pytest.mark.parametrize("slot", ["qg_new", "grf_tend_qg", "hfl_qg", "vfl_qg"])
def test_advection_run_refuses_stray_slot_of_tracer_outside_set(  # noqa: PLR0917 [too-many-positional-arguments]
    interpolation_savepoint,
    metrics_savepoint,
    grid_init,
    icon_grid,
    experiment,
    advection_init_savepoint,
    slot,
):
    # ntracer=5 (no qg): a qg slot other than qg_now is a Fortran-side error, refused with the
    # tracer and the slot named, not silently ignored
    with pytest.raises(ValueError, match=rf"Tracer 'qg' .* not advected .* '{slot}'"):
        _init_and_run(
            interpolation_savepoint,
            metrics_savepoint,
            icon_grid,
            advection_init_savepoint,
            ntracer=5,
            tracers=TRACERS[:5],
            stray_slots=(slot,),
        )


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
    # the component refuses a tracer without its new time level (qc here)
    with pytest.raises(ValueError, match="qc"):
        _init_and_run(
            interpolation_savepoint,
            metrics_savepoint,
            icon_grid,
            advection_init_savepoint,
            ntracer=5,
            tracers=TRACERS[:5],
            with_new=("qv", "qi", "qr", "qs"),
        )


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
