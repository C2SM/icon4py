# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import pytest

from icon4py.model.common import state, states
from icon4py.model.common.grid import base as base_grid
from icon4py.model.testing.fixtures import backend, backend_allocator, grid, grid_manager


def test_tracer_state_allocates_the_configured_tracers_only(grid: base_grid.Grid) -> None:
    config = states.TracerConfig.from_ntracer(2)
    tracers = state.allocate(states.TracerState, grid, allocator=None, only=config.active_names)
    assert list(state.fields(tracers)) == ["qv", "qc"]
    assert tracers.qi is None
