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

from icon4py.model.atmosphere.subgrid_scale_physics.jsbach.stencils.phenology_stencils import (
    interpolate_between_months,
)
from icon4py.model.common import dimension as dims, type_alias as ta
from icon4py.model.common.grid import base
from icon4py.model.testing import stencil_tests


@pytest.mark.single_precision_ready
class TestInterpolateBetweenMonths(stencil_tests.StencilTest):
    PROGRAM = interpolate_between_months
    OUTPUTS = ("value",)

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        first_value: np.ndarray,
        second_value: np.ndarray,
        first_weight: float,
        second_weight: float,
        value: np.ndarray,
        horizontal_start: int,
        horizontal_end: int,
        **kwargs: Any,
    ) -> dict:
        lai = value.copy()
        for ic in range(horizontal_start, horizontal_end):
            lai[ic] = first_weight * first_value[ic] + second_weight * second_value[ic]
        return dict(value=lai)

    @stencil_tests.input_data_fixture
    def input_data(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid) -> dict:
        return dict(
            first_value=data_alloc.random_field(dims.CellDim, low=0.0, high=6.0, dtype=ta.wpfloat),
            second_value=data_alloc.random_field(dims.CellDim, low=0.0, high=6.0, dtype=ta.wpfloat),
            first_weight=ta.wpfloat(0.3),
            second_weight=ta.wpfloat(0.7),
            value=data_alloc.zero_field(dims.CellDim),
            horizontal_start=1,
            horizontal_end=grid.num_cells - 1,
        )
