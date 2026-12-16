# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import pytest

import icon4py.model.testing.test_utils as test_helpers
from icon4py.model.atmosphere.tracer_advection import (
    tracer_advection,
    tracer_advection_states,
    tracer_advection_type,
)
from icon4py.model.common import dimension as dims, model_backends
from icon4py.model.common.decomposition import definitions
from icon4py.model.common.grid import icon
from icon4py.model.common.utils import data_allocation as data_alloc
from icon4py.model.testing import (
    definitions as test_defs,
    grid_utils,
    parallel_helpers,
    serialbox as sb,
    test_utils,
)
from icon4py.model.testing.fixtures.datatest import (
    backend,
    backend_like,
    data_provider,
    download_ser_data,
    experiment,
    experiment_description,
    grid_savepoint,
    icon_grid,
    interpolation_savepoint,
    metrics_savepoint,
    process_props,
)

from ..fixtures import *  # noqa: F403
from ..utils import (
    advection_views,
    construct_diagnostic_exit_state_from_savepoint,
    construct_diagnostic_init_state_from_savepoint,
    construct_interpolation_state,
    construct_least_squares_state,
    construct_metric_state,
    construct_prep_adv_state_from_savepoint,
    log_serialized,
)


@pytest.mark.parametrize("process_props", [True], indirect=True)
@pytest.mark.datatest
@pytest.mark.parametrize("experiment_description", [test_defs.Experiments.MCH_CH_R04B09])
@pytest.mark.parametrize(
    "date, even_timestep, ntracer, horizontal_advection_type, horizontal_advection_limiter, vertical_advection_type, vertical_advection_limiter",
    [
        (
            "2021-06-20T12:00:10.000",
            False,
            1,
            tracer_advection_type.HorizontalAdvectionType.SECOND_ORDER_LINEAR_MIURA,
            tracer_advection_type.HorizontalAdvectionLimiter.POSITIVE_DEFINITE,
            tracer_advection_type.VerticalAdvectionType.NO_ADVECTION,
            tracer_advection_type.VerticalAdvectionLimiter.NO_LIMITER,
        ),
        (
            "2021-06-20T12:00:20.000",
            True,
            1,
            tracer_advection_type.HorizontalAdvectionType.SECOND_ORDER_LINEAR_MIURA,
            tracer_advection_type.HorizontalAdvectionLimiter.POSITIVE_DEFINITE,
            tracer_advection_type.VerticalAdvectionType.NO_ADVECTION,
            tracer_advection_type.VerticalAdvectionLimiter.NO_LIMITER,
        ),
        pytest.param(
            "2021-06-20T12:00:10.000",
            False,
            4,
            tracer_advection_type.HorizontalAdvectionType.NO_ADVECTION,
            tracer_advection_type.HorizontalAdvectionLimiter.NO_LIMITER,
            tracer_advection_type.VerticalAdvectionType.THIRD_ORDER_PPM,
            tracer_advection_type.VerticalAdvectionLimiter.SEMI_MONOTONIC,
            marks=pytest.mark.dace_too_slow,
        ),
        pytest.param(
            "2021-06-20T12:00:20.000",
            True,
            4,
            tracer_advection_type.HorizontalAdvectionType.NO_ADVECTION,
            tracer_advection_type.HorizontalAdvectionLimiter.NO_LIMITER,
            tracer_advection_type.VerticalAdvectionType.THIRD_ORDER_PPM,
            tracer_advection_type.VerticalAdvectionLimiter.SEMI_MONOTONIC,
            marks=pytest.mark.dace_too_slow,
        ),
    ],
)
@pytest.mark.mpi
def test_tracer_advection_run_single_step(  # noqa: PLR0917 [too-many-positional-arguments]
    date: str,
    even_timestep: bool,
    ntracer: int,
    horizontal_advection_type: tracer_advection.HorizontalAdvectionType,
    horizontal_advection_limiter: tracer_advection.HorizontalAdvectionLimiter,
    vertical_advection_type: tracer_advection.VerticalAdvectionType,
    vertical_advection_limiter: tracer_advection.VerticalAdvectionLimiter,
    *,
    grid_savepoint: sb.IconGridSavepoint,
    icon_grid: icon.IconGrid,
    interpolation_savepoint: sb.InterpolationSavepoint,
    metrics_savepoint: sb.MetricSavepoint,
    backend_like: model_backends.BackendLike,
    advection_init_savepoint: sb.AdvectionInitSavepoint,
    advection_exit_savepoint: sb.AdvectionExitSavepoint,
    process_props: definitions.ProcessProperties,
    decomposition_info: definitions.DecompositionInfo,
    construct_advection_lsq_state: tracer_advection_states.AdvectionLeastSquaresState,
) -> None:
    if test_utils.is_embedded(backend_like):
        # https://github.com/GridTools/gt4py/issues/1583
        pytest.xfail("ValueError: axes don't match array")
    parallel_helpers.check_comm_size(process_props)
    parallel_helpers.log_process_properties(process_props)
    parallel_helpers.log_local_field_size(decomposition_info)
    config = tracer_advection.AdvectionConfig(
        horizontal_advection_type=horizontal_advection_type,
        horizontal_advection_limiter=horizontal_advection_limiter,
        vertical_advection_type=vertical_advection_type,
        vertical_advection_limiter=vertical_advection_limiter,
    )

    allocator = model_backends.get_allocator(backend_like)
    interpolation_state = construct_interpolation_state(interpolation_savepoint)

    metric_state = construct_metric_state(icon_grid, metrics_savepoint, allocator)
    edge_geometry = grid_savepoint.construct_edge_geometry()
    cell_geometry = grid_savepoint.construct_cell_geometry()
    exchange_runtime = definitions.create_exchange(process_props, decomposition_info)

    advection_granule = tracer_advection.convert_config_to_advection(
        config=config,
        grid=icon_grid,
        interpolation_state=interpolation_state,
        least_squares_state=construct_advection_lsq_state,
        metric_state=metric_state,
        edge_params=edge_geometry,
        cell_params=cell_geometry,
        even_timestep=even_timestep,
        backend=backend_like,
        exchange=exchange_runtime,
    )

    diagnostic_state = construct_diagnostic_init_state_from_savepoint(
        icon_grid=icon_grid,
        savepoint=advection_init_savepoint,
        ntracer=ntracer,
        allocator=allocator,
    )
    prep_adv = construct_prep_adv_state_from_savepoint(
        advection_init_savepoint, icon_grid, allocator
    )
    p_tracer_now = advection_init_savepoint.tracer(ntracer)

    p_tracer_new = data_alloc.zero_field(icon_grid, dims.CellDim, dims.KDim, allocator=allocator)
    dtime = advection_init_savepoint.dtime()

    log_serialized(diagnostic_state, prep_adv, p_tracer_now, dtime)

    advection_granule.run(
        *advection_views(diagnostic_state, prep_adv, p_tracer_now, p_tracer_new, dtime)
    )

    diagnostic_state_ref = construct_diagnostic_exit_state_from_savepoint(
        icon_grid=icon_grid,
        savepoint=advection_exit_savepoint,
        ntracer=ntracer,
        allocator=allocator,
    )
    p_tracer_new_ref = advection_exit_savepoint.tracer(ntracer)

    test_helpers.assert_dallclose(
        diagnostic_state.hfl_tracer.asnumpy(),
        diagnostic_state_ref.hfl_tracer.asnumpy(),
        atol=1e-11,
    )

    test_utils.assert_dallclose(
        diagnostic_state.vfl_tracer.asnumpy(),
        diagnostic_state_ref.vfl_tracer.asnumpy(),
        rtol=1e-10,
    )

    test_helpers.assert_dallclose(
        p_tracer_new_ref.asnumpy(),
        p_tracer_new.asnumpy(),
        atol=1e-16,
    )
