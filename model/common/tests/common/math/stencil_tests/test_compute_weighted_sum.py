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

from icon4py.model.common import dimension as dims, type_alias as ta
from icon4py.model.common.grid import base
from icon4py.model.common.math.operators import _compute_weighted_sum_on_cell
from icon4py.model.testing import stencil_tests


@pytest.mark.single_precision_ready
class TestComputeWeightedSumOnCell(stencil_tests.StencilTest):
    PROGRAM = _compute_weighted_sum_on_cell
    OUTPUTS = ("out",)

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        field_a: np.ndarray,
        field_b: np.ndarray,
        weight_a: np.ndarray,
        weight_b: np.ndarray,
        **kwargs: Any,
    ) -> dict:
        return dict(out=weight_a * field_a + weight_b * field_b)

    @stencil_tests.input_data_fixture
    def input_data(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid) -> dict:
        return dict(
            field_a=data_alloc.random_field(dims.CellDim, dtype=ta.wpfloat),
            field_b=data_alloc.random_field(dims.CellDim, dtype=ta.wpfloat),
            weight_a=data_alloc.random_field(dims.CellDim, dtype=ta.wpfloat),
            weight_b=data_alloc.random_field(dims.CellDim, dtype=ta.wpfloat),
            domain={dims.CellDim: (0, grid.num_cells)},
            out=data_alloc.zero_field(dims.CellDim, dtype=ta.wpfloat),
        )
