# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
from typing import Any

import numpy as np
import pytest

from icon4py.model.atmosphere.subgrid_scale_physics.jsbach.stencils.soil_properties_stencils import (
    broadcast_cell_field_to_levels,
)
from icon4py.model.common import dimension as dims, type_alias as ta
from icon4py.model.common.grid import base
from icon4py.model.testing import stencil_tests


@pytest.mark.single_precision_ready
class TestBroadcastCellFieldToLevels(stencil_tests.StencilTest):
    PROGRAM = broadcast_cell_field_to_levels
    OUTPUTS = ("field_on_levels",)
    ABSOLUTE_TOLERANCE = 0.0
    RELATIVE_TOLERANCE = 0.0

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        field: np.ndarray,
        field_on_levels: np.ndarray,
        horizontal_start: int,
        horizontal_end: int,
        vertical_start: int,
        vertical_end: int,
        **kwargs: Any,
    ) -> dict:
        out = field_on_levels.copy()
        for jk in range(vertical_start, vertical_end):
            out[horizontal_start:horizontal_end, jk] = field[horizontal_start:horizontal_end]
        return dict(field_on_levels=out)

    @stencil_tests.input_data_fixture
    def input_data(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid) -> dict:
        return dict(
            field=data_alloc.random_field(dims.CellDim, low=0.1, high=1.0, dtype=ta.wpfloat),
            field_on_levels=data_alloc.zero_field(dims.CellDim, dims.KDim),
            horizontal_start=1,
            horizontal_end=grid.num_cells - 1,
            vertical_start=0,
            vertical_end=grid.num_levels - 1,
        )
