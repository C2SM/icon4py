# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""Integration test of the tmx component.

Constructs the component from the serialized ICON state (exp.exclaim_ape_aesPhys) and verifies
one step from the tmx-entry and tmx-surface-fluxes savepoints against the tmx-exit savepoint;
nothing is taken from the savepoints between the stages.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from icon4py.model.atmosphere.subgrid_scale_physics.tmx import tmx, tmx_states
from icon4py.model.common import dimension as dims, model_backends, state
from icon4py.model.common.decomposition import definitions as decomposition
from icon4py.model.common.utils import data_allocation as data_alloc
from icon4py.model.testing import definitions
from icon4py.model.testing.fixtures import backend, backend_allocator

from ..fixtures import *  # noqa: F403
from .utils import (
    assert_tmx_exit_fields,
    construct_input_state,
    construct_interpolation_state,
    construct_metric_state,
    construct_surface_flux_state,
)


if TYPE_CHECKING:
    import gt4py.next.typing as gtx_typing

    from icon4py.model.common.grid import icon as icon_grid_
    from icon4py.model.testing import serialbox as sb


@pytest.mark.datatest
@pytest.mark.parametrize(
    "experiment_description, date",
    [
        (definitions.Experiments.EXCLAIM_APE_AES, date)
        for date in definitions.Experiments.EXCLAIM_APE_AES.dates[1:]
    ],
)
def test_tmx_run_single_step(
    *,
    data_provider: sb.IconSerialDataProvider,
    grid_savepoint: sb.IconGridSavepoint,
    metrics_savepoint: sb.MetricSavepoint,
    interpolation_savepoint: sb.InterpolationSavepoint,
    icon_grid: icon_grid_.IconGrid,
    decomposition_info: decomposition.DecompositionInfo,
    backend: model_backends.BackendLike,
    backend_allocator: gtx_typing.Allocator,
    date: str,
    experiment: definitions.Experiment,
) -> None:
    tmx_config = experiment.config.tmx
    assert tmx_config is not None

    component = tmx.Tmx(
        grid=icon_grid,
        config=tmx_config,
        metric_state=construct_metric_state(
            metrics_savepoint=metrics_savepoint,
            init_savepoint=data_provider.from_savepoint_tmx_init(),
            allocator=backend_allocator,
        ),
        interpolation_state=construct_interpolation_state(interpolation_savepoint),
        edge_params=grid_savepoint.construct_edge_geometry(),
        cell_params=grid_savepoint.construct_cell_geometry(),
        backend=backend,
        exchange=decomposition.SingleNodeExchange(),
    )
    diagnostic_state = state.allocate(tmx_states.TmxDiagnosticState, icon_grid, backend_allocator)
    tendency_state = state.allocate(tmx_states.TmxTendencyState, icon_grid, backend_allocator)
    tmx_entry_savepoint = data_provider.from_savepoint_tmx_entry(date=date)

    component.run(
        input_state=construct_input_state(tmx_entry_savepoint),
        surface_flux_state=construct_surface_flux_state(
            data_provider.from_savepoint_tmx_surface_fluxes(date=date),
            tmx_entry_savepoint,
            allocator=backend_allocator,
        ),
        diagnostic_state=diagnostic_state,
        tendency_state=tendency_state,
        new_state=state.allocate(tmx_states.TmxNewState, icon_grid, backend_allocator),
        dtime=experiment.config.driver.dtime.total_seconds(),
    )

    assert_tmx_exit_fields(
        tendency_state=tendency_state,
        diagnostic_state=diagnostic_state,
        exit_savepoint=data_provider.from_savepoint_tmx_exit(date=date),
        use_km_const=tmx_config.use_km_const,
        owner_mask=data_alloc.as_numpy(decomposition_info.owner_mask(dims.CellDim)),
    )
