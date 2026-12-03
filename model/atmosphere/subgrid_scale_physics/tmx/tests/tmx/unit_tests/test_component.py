# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause


"""Tests of the typed tmx component's contract: its input and output states."""

import datetime

import gt4py.next.typing as gtx_typing
import pytest

from icon4py.model.atmosphere.subgrid_scale_physics.tmx import (
    component as tmx_component,
    config as tmx_config,
    tmx_states,
)
from icon4py.model.common.decomposition import definitions as decomposition
from icon4py.model.common.grid import base as base_grid, states as grid_states
from icon4py.model.testing import component_tests
from icon4py.model.testing.fixtures import backend, backend_like, grid, grid_manager


class TestTmx(component_tests.ComponentTest):
    @pytest.fixture
    def component(
        self, grid: base_grid.Grid, backend: gtx_typing.Backend | None
    ) -> tmx_component.Tmx:
        return tmx_component.Tmx(
            grid=grid,
            config=tmx_config.TmxConfig(),
            metric_state=component_tests.random_dataclass(tmx_states.TmxMetricState, grid, backend),
            interpolation_state=component_tests.random_dataclass(
                tmx_states.TmxInterpolationState, grid, backend
            ),
            edge_params=component_tests.random_dataclass(grid_states.EdgeParams, grid, backend),
            cell_params=component_tests.random_dataclass(grid_states.CellParams, grid, backend),
            dtime=datetime.timedelta(seconds=10),
            backend=backend,
            exchange=decomposition.SingleNodeExchange(),
        )
