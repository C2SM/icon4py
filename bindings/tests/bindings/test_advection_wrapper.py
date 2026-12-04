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
from icon4py.model.common import dimension as dims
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
