# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from typing import Any

import gt4py.next as gtx
import numpy as np
import pytest

from icon4py.model.common import dimension as dims
from icon4py.model.common.grid import base as base_grid
from icon4py.model.common.utils.data_allocation import random_field, zero_field
from icon4py.model.land.jsbach.stencils.aggregation import (
    aggregate_weighted_by_fract,
    aggregate_weighted_by_fract_surface,
)
from icon4py.model.testing.fixtures.datatest import backend, backend_like
from icon4py.model.testing.fixtures.stencil_tests import grid, grid_manager
from icon4py.model.testing.stencil_tests import StencilTest


def _reference(
    child_first: np.ndarray,
    child_second: np.ndarray,
    fract_first: np.ndarray,
    fract_second: np.ndarray,
    parent: np.ndarray,
) -> np.ndarray:
    """Transcription of Aggregate_weighted_by_fract_3d, mo_jsb_tile_class.f90:1048.

    The fractions are per cell; for a layered variable they apply to every level,
    which is why they are broadcast rather than indexed by level.
    """
    if child_first.ndim == 2:
        fract_first = fract_first[:, np.newaxis]
        fract_second = fract_second[:, np.newaxis]
    fract_sum = fract_first + fract_second
    data_sum = fract_first * child_first + fract_second * child_second
    covered = np.broadcast_to(fract_sum > 0.0, child_first.shape)
    return np.where(covered, data_sum / np.where(fract_sum > 0.0, fract_sum, 1.0), parent)


def _tile_fractions(grid: base_grid.Grid) -> tuple[gtx.Field, gtx.Field]:
    """Two child fractions that between them leave some cells uncovered.

    Uncovered cells are the branch that matters: there the Fortran leaves the parent
    alone rather than writing a zero, and a stencil that writes unconditionally would
    pass every test built only on covered cells.
    """
    rng = np.random.default_rng(seed=20260921)
    num_cells = grid.num_cells
    first = rng.uniform(0.0, 1.0, num_cells)
    second = rng.uniform(0.0, 1.0, num_cells) * (1.0 - first)
    uncovered = rng.random(num_cells) < 0.25
    first[uncovered] = 0.0
    second[uncovered] = 0.0
    # and a few cells covered by exactly one child, as glacier-free or all-glacier
    # land columns are
    only_first = rng.random(num_cells) < 0.1
    second[only_first & ~uncovered] = 0.0
    return (
        gtx.as_field((dims.CellDim,), first),
        gtx.as_field((dims.CellDim,), second),
    )


class TestAggregateWeightedByFract(StencilTest):
    """Fraction-weighted mean of a layered variable over two child tiles.

    Fortran reference: Aggregate_weighted_by_fract_3d, mo_jsb_tile_class.f90:1048.
        fract_sum = sum_i fract_i
        data_sum  = sum_i fract_i * var_child_i
        var(j,k)  = data_sum / fract_sum        where fract_sum > 0
    """

    PROGRAM = aggregate_weighted_by_fract
    OUTPUTS = ("aggregated",)

    @staticmethod
    def reference(
        connectivities: dict[gtx.Dimension, np.ndarray],
        *,
        child_first: np.ndarray,
        child_second: np.ndarray,
        fract_first: np.ndarray,
        fract_second: np.ndarray,
        parent: np.ndarray,
        **kwargs: Any,
    ) -> dict[str, np.ndarray]:
        return dict(
            aggregated=_reference(child_first, child_second, fract_first, fract_second, parent)
        )

    @pytest.fixture
    def input_data(self, grid: base_grid.Grid) -> dict:
        fract_first, fract_second = _tile_fractions(grid)
        return dict(
            child_first=random_field(grid, dims.CellDim, dims.KDim, low=250.0, high=300.0),
            child_second=random_field(grid, dims.CellDim, dims.KDim, low=250.0, high=300.0),
            fract_first=fract_first,
            fract_second=fract_second,
            parent=random_field(grid, dims.CellDim, dims.KDim, low=250.0, high=300.0),
            aggregated=zero_field(grid, dims.CellDim, dims.KDim),
            horizontal_start=0,
            horizontal_end=grid.num_cells,
            vertical_start=0,
            vertical_end=grid.num_levels,
        )


class TestAggregateWeightedByFractSurface(StencilTest):
    """The same average for a surface variable.

    Fortran reference: Aggregate_weighted_by_fract_2d, mo_jsb_tile_class.f90:879.
    """

    PROGRAM = aggregate_weighted_by_fract_surface
    OUTPUTS = ("aggregated",)

    @staticmethod
    def reference(
        connectivities: dict[gtx.Dimension, np.ndarray],
        *,
        child_first: np.ndarray,
        child_second: np.ndarray,
        fract_first: np.ndarray,
        fract_second: np.ndarray,
        parent: np.ndarray,
        **kwargs: Any,
    ) -> dict[str, np.ndarray]:
        return dict(
            aggregated=_reference(child_first, child_second, fract_first, fract_second, parent)
        )

    @pytest.fixture
    def input_data(self, grid: base_grid.Grid) -> dict:
        fract_first, fract_second = _tile_fractions(grid)
        return dict(
            child_first=random_field(grid, dims.CellDim, low=-50.0, high=50.0),
            child_second=random_field(grid, dims.CellDim, low=-50.0, high=50.0),
            fract_first=fract_first,
            fract_second=fract_second,
            parent=random_field(grid, dims.CellDim, low=-50.0, high=50.0),
            aggregated=zero_field(grid, dims.CellDim),
            horizontal_start=0,
            horizontal_end=grid.num_cells,
        )


def test_uncovered_cells_keep_the_parent_value(backend, grid: base_grid.Grid) -> None:
    """A cell no child covers must come back untouched, not zeroed.

    Worth its own test rather than relying on the random fractions above: writing
    the weighted mean unconditionally is the obvious way to get this wrong, and on a
    grid where every cell happens to be covered it passes everything else.
    """
    num_cells = grid.num_cells
    zeros = gtx.as_field((dims.CellDim,), np.zeros(num_cells))
    parent = random_field(grid, dims.CellDim, low=250.0, high=300.0)
    expected = parent.asnumpy().copy()
    aggregated = zero_field(grid, dims.CellDim)

    aggregate_weighted_by_fract_surface.with_backend(backend)(
        child_first=random_field(grid, dims.CellDim),
        child_second=random_field(grid, dims.CellDim),
        fract_first=zeros,
        fract_second=zeros,
        parent=parent,
        aggregated=aggregated,
        horizontal_start=gtx.int32(0),
        horizontal_end=gtx.int32(num_cells),
        offset_provider={},
    )

    assert np.array_equal(aggregated.asnumpy(), expected)
