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

from icon4py.model.atmosphere.subgrid_scale_physics.jsbach.stencils.tile_average_stencils import (
    average_over_tiles,
    average_roughness_length_over_tiles,
)
from icon4py.model.common import dimension as dims, type_alias as ta
from icon4py.model.common.grid import base
from icon4py.model.testing import stencil_tests


_BLENDING_HEIGHT = 100.0


def _average(values: list[float], fractions: list[float]) -> float:
    data_sum = sum(f * v for f, v in zip(fractions, values, strict=True) if f > 0.0)
    fract_sum = sum(fractions)
    return data_sum / fract_sum if fract_sum > 0.0 else 0.0


def _tiles(
    data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid, *, low: float, high: float
) -> dict:
    """Tiles with fraction 0 have NaN values. One cell in four has no land."""
    values = data_alloc.rng.uniform(low, high, (3, grid.num_cells))
    fractions = data_alloc.rng.uniform(0.0, 1.0, (3, grid.num_cells))
    fractions[0, 1::4] = 0.0
    fractions[1, 2::4] = 0.0
    fractions[:, 3::4] = 0.0
    values[fractions == 0.0] = np.nan
    names = ("lake", "glacier", "vegetation")
    fields = {f"{name}_value": values[i] for i, name in enumerate(names)}
    fields |= {f"{name}_fraction": fractions[i] for i, name in enumerate(names)}
    return {
        name: data_alloc.as_field(data.astype(ta.wpfloat), dims.CellDim)
        for name, data in fields.items()
    }


@pytest.mark.single_precision_ready
class TestAverageOverTiles(stencil_tests.StencilTest):
    PROGRAM = average_over_tiles
    OUTPUTS = ("average",)

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        lake_value: np.ndarray,
        glacier_value: np.ndarray,
        vegetation_value: np.ndarray,
        lake_fraction: np.ndarray,
        glacier_fraction: np.ndarray,
        vegetation_fraction: np.ndarray,
        horizontal_start: int,
        horizontal_end: int,
        **kwargs: Any,
    ) -> dict:
        average = np.zeros_like(lake_fraction)
        for j in range(horizontal_start, horizontal_end):
            average[j] = _average(
                [lake_value[j], glacier_value[j], vegetation_value[j]],
                [lake_fraction[j], glacier_fraction[j], vegetation_fraction[j]],
            )
        return dict(average=average)

    @stencil_tests.input_data_fixture
    def input_data(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid) -> dict:
        return dict(
            **_tiles(data_alloc, grid, low=230.0, high=320.0),
            average=data_alloc.zero_field(dims.CellDim),
            horizontal_start=1,
            horizontal_end=grid.num_cells - 1,
        )


@pytest.mark.single_precision_ready
class TestAverageRoughnessLengthOverTiles(stencil_tests.StencilTest):
    PROGRAM = average_roughness_length_over_tiles
    OUTPUTS = ("average",)

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        lake_value: np.ndarray,
        glacier_value: np.ndarray,
        vegetation_value: np.ndarray,
        lake_fraction: np.ndarray,
        glacier_fraction: np.ndarray,
        vegetation_fraction: np.ndarray,
        horizontal_start: int,
        horizontal_end: int,
        **kwargs: Any,
    ) -> dict:
        rough_m = np.zeros_like(lake_fraction)
        for j in range(horizontal_start, horizontal_end):
            rough_m_star = _average(
                [
                    1.0 / np.log(_BLENDING_HEIGHT / value[j]) ** 2
                    for value in (lake_value, glacier_value, vegetation_value)
                ],
                [lake_fraction[j], glacier_fraction[j], vegetation_fraction[j]],
            )
            if rough_m_star > 0.0:
                rough_m[j] = _BLENDING_HEIGHT * np.exp(-1.0 / np.sqrt(rough_m_star))
        return dict(average=rough_m)

    @stencil_tests.input_data_fixture
    def input_data(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid) -> dict:
        return dict(
            **_tiles(data_alloc, grid, low=2.0e-4, high=1.0),
            average=data_alloc.zero_field(dims.CellDim),
            blending_height=ta.wpfloat(_BLENDING_HEIGHT),
            horizontal_start=1,
            horizontal_end=grid.num_cells - 1,
        )
