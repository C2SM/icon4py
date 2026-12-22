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

from icon4py.model.atmosphere.subgrid_scale_physics.tmx.stencils.vertical_diffusion_stencils import (
    _assemble_vertical_diffusion_matrix_on_cell_half_levels,
    _assemble_vertical_diffusion_matrix_on_cells,
    _assemble_vertical_diffusion_matrix_on_edges,
    _solve_implicit_vertical_diffusion_on_cell_half_levels,
    _solve_implicit_vertical_diffusion_on_cells,
    _solve_implicit_vertical_diffusion_on_edges,
)
from icon4py.model.common import dimension as dims
from icon4py.model.common.grid import base
from icon4py.model.common.type_alias import wpfloat
from icon4py.model.testing import stencil_tests, test_utils

from .utils import (
    diffusion_matrix_numpy,
    implicit_diffusion_tendency_numpy,
    matrix_diagonals_on_rows,
)


# Single precision: on a grid of the size of icon_regional a few of the ~1e6 values of an
# output are near zero, where the relative tolerance cannot hold. The classes concerned set an
# ABSOLUTE_TOLERANCE: the worst deviation beyond the relative tolerance (measured with gtfn_cpu
# and on the CSCS CI backends) times 2, rounded up to one digit.


def vertical_rows(domain: dict[gtx.Dimension, tuple[int, int]], dim: gtx.Dimension) -> slice:
    return slice(*domain[dim])


@pytest.mark.single_precision_ready
class TestAssembleVerticalDiffusionMatrixOnCells(stencil_tests.StencilTest):
    PROGRAM = _assemble_vertical_diffusion_matrix_on_cells
    OUTPUTS = ("out",)

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        diffusivity: np.ndarray,
        inv_dz: np.ndarray,
        inv_air_mass: np.ndarray,
        prefactor: float,
        domain: dict,
        **kwargs: Any,
    ) -> dict:
        rows = vertical_rows(domain, dims.KDim)
        interfaces = slice(rows.start + 1, rows.stop)
        matrix = diffusion_matrix_numpy(
            prefactor * diffusivity[:, interfaces] * inv_dz[:, interfaces],
            inv_air_mass[:, rows],
        )
        return dict(out=matrix_diagonals_on_rows(matrix, inv_air_mass.shape, rows))

    @stencil_tests.input_data_fixture
    def input_data(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid) -> dict:
        vertical_start, vertical_end = 1, grid.num_levels - 1
        return dict(
            diffusivity=data_alloc.random_field(dims.CellDim, dims.KHalfDim, low=0.0),
            inv_dz=data_alloc.random_field(dims.CellDim, dims.KHalfDim, low=0.1),
            inv_air_mass=data_alloc.random_field(dims.CellDim, dims.KDim, low=0.1),
            prefactor=wpfloat(2.0),
            minlvl=gtx.int32(vertical_start),
            maxlvl=gtx.int32(vertical_end - 1),
            out=tuple(data_alloc.zero_field(dims.CellDim, dims.KDim) for _ in range(3)),
            domain={
                dims.CellDim: (0, gtx.int32(grid.num_cells)),
                dims.KDim: (gtx.int32(vertical_start), gtx.int32(vertical_end)),
            },
        )


@pytest.mark.single_precision_ready
class TestAssembleVerticalDiffusionMatrixOnCellHalfLevels(stencil_tests.StencilTest):
    PROGRAM = _assemble_vertical_diffusion_matrix_on_cell_half_levels
    OUTPUTS = ("out",)

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        diffusivity: np.ndarray,
        inv_dz: np.ndarray,
        inv_air_mass: np.ndarray,
        prefactor: float,
        domain: dict,
        **kwargs: Any,
    ) -> dict:
        rows = vertical_rows(domain, dims.KHalfDim)
        interfaces = slice(rows.start, rows.stop - 1)
        matrix = diffusion_matrix_numpy(
            prefactor * diffusivity[:, interfaces] * inv_dz[:, interfaces],
            inv_air_mass[:, rows],
        )
        return dict(out=matrix_diagonals_on_rows(matrix, inv_air_mass.shape, rows))

    @stencil_tests.input_data_fixture
    def input_data(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid) -> dict:
        vertical_start, vertical_end = 1, grid.num_levels
        return dict(
            diffusivity=data_alloc.random_field(dims.CellDim, dims.KDim, low=0.0),
            inv_dz=data_alloc.random_field(dims.CellDim, dims.KDim, low=0.1),
            inv_air_mass=data_alloc.random_field(dims.CellDim, dims.KHalfDim, low=0.1),
            prefactor=wpfloat(2.0),
            minlvl=gtx.int32(vertical_start),
            maxlvl=gtx.int32(vertical_end - 1),
            out=tuple(data_alloc.zero_field(dims.CellDim, dims.KHalfDim) for _ in range(3)),
            domain={
                dims.CellDim: (0, gtx.int32(grid.num_cells)),
                dims.KHalfDim: (gtx.int32(vertical_start), gtx.int32(vertical_end)),
            },
        )


@pytest.mark.single_precision_ready
class TestAssembleVerticalDiffusionMatrixOnEdges(stencil_tests.StencilTest):
    PROGRAM = _assemble_vertical_diffusion_matrix_on_edges
    OUTPUTS = ("out",)

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        diffusivity: np.ndarray,
        inv_dz: np.ndarray,
        inv_air_mass: np.ndarray,
        prefactor: float,
        domain: dict,
        **kwargs: Any,
    ) -> dict:
        rows = vertical_rows(domain, dims.KDim)
        interfaces = slice(rows.start + 1, rows.stop)
        matrix = diffusion_matrix_numpy(
            prefactor * diffusivity[:, interfaces] * inv_dz[:, interfaces],
            inv_air_mass[:, rows],
        )
        return dict(out=matrix_diagonals_on_rows(matrix, inv_air_mass.shape, rows))

    @stencil_tests.input_data_fixture
    def input_data(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid) -> dict:
        vertical_start, vertical_end = 0, grid.num_levels
        return dict(
            diffusivity=data_alloc.random_field(dims.EdgeDim, dims.KHalfDim, low=0.0),
            inv_dz=data_alloc.random_field(dims.EdgeDim, dims.KHalfDim, low=0.1),
            inv_air_mass=data_alloc.random_field(dims.EdgeDim, dims.KDim, low=0.1),
            prefactor=wpfloat(1.0),
            minlvl=gtx.int32(vertical_start),
            maxlvl=gtx.int32(vertical_end - 1),
            out=tuple(data_alloc.zero_field(dims.EdgeDim, dims.KDim) for _ in range(3)),
            domain={
                dims.EdgeDim: (0, gtx.int32(grid.num_edges)),
                dims.KDim: (gtx.int32(vertical_start), gtx.int32(vertical_end)),
            },
        )


def solve_input_data(
    data_alloc: stencil_tests.DataAllocationWrapper,
    *,
    horizontal_dim: gtx.Dimension,
    horizontal_size: int,
    vertical_dim: gtx.Dimension,
    vertical_start: int,
    vertical_end: int,
) -> dict:
    return dict(
        var=data_alloc.random_field(horizontal_dim, vertical_dim),
        a=data_alloc.random_field(horizontal_dim, vertical_dim, low=-1.0, high=0.0),
        b=data_alloc.random_field(horizontal_dim, vertical_dim, low=2.0, high=3.0),
        c=data_alloc.random_field(horizontal_dim, vertical_dim, low=-1.0, high=0.0),
        rhs=data_alloc.random_field(horizontal_dim, vertical_dim),
        dtime=wpfloat(0.5),
        out=data_alloc.zero_field(horizontal_dim, vertical_dim),
        domain={
            horizontal_dim: (0, gtx.int32(horizontal_size)),
            vertical_dim: (gtx.int32(vertical_start), gtx.int32(vertical_end)),
        },
    )


@pytest.mark.single_precision_ready
class TestSolveImplicitVerticalDiffusionOnCells(stencil_tests.StencilTest):
    PROGRAM = _solve_implicit_vertical_diffusion_on_cells
    OUTPUTS = ("out",)
    ABSOLUTE_TOLERANCE = 0.0 if test_utils.wp_is_dp else 3e-7

    @stencil_tests.static_reference
    def reference(grid: base.Grid, *, domain: dict, out: np.ndarray, **kwargs: Any) -> dict:
        return dict(
            out=implicit_diffusion_tendency_numpy(**kwargs, rows=vertical_rows(domain, dims.KDim))
        )

    @stencil_tests.input_data_fixture
    def input_data(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid) -> dict:
        return solve_input_data(
            data_alloc,
            horizontal_dim=dims.CellDim,
            horizontal_size=grid.num_cells,
            vertical_dim=dims.KDim,
            vertical_start=1,
            vertical_end=grid.num_levels - 1,
        )


@pytest.mark.single_precision_ready
class TestSolveImplicitVerticalDiffusionOnCellHalfLevels(stencil_tests.StencilTest):
    PROGRAM = _solve_implicit_vertical_diffusion_on_cell_half_levels
    OUTPUTS = ("out",)
    ABSOLUTE_TOLERANCE = 0.0 if test_utils.wp_is_dp else 3e-7

    @stencil_tests.static_reference
    def reference(grid: base.Grid, *, domain: dict, out: np.ndarray, **kwargs: Any) -> dict:
        return dict(
            out=implicit_diffusion_tendency_numpy(
                **kwargs, rows=vertical_rows(domain, dims.KHalfDim)
            )
        )

    @stencil_tests.input_data_fixture
    def input_data(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid) -> dict:
        return solve_input_data(
            data_alloc,
            horizontal_dim=dims.CellDim,
            horizontal_size=grid.num_cells,
            vertical_dim=dims.KHalfDim,
            vertical_start=1,
            vertical_end=grid.num_levels,
        )


@pytest.mark.single_precision_ready
class TestSolveImplicitVerticalDiffusionOnEdges(stencil_tests.StencilTest):
    PROGRAM = _solve_implicit_vertical_diffusion_on_edges
    OUTPUTS = ("out",)
    ABSOLUTE_TOLERANCE = 0.0 if test_utils.wp_is_dp else 3e-7

    @stencil_tests.static_reference
    def reference(grid: base.Grid, *, domain: dict, out: np.ndarray, **kwargs: Any) -> dict:
        return dict(
            out=implicit_diffusion_tendency_numpy(**kwargs, rows=vertical_rows(domain, dims.KDim))
        )

    @stencil_tests.input_data_fixture
    def input_data(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid) -> dict:
        return solve_input_data(
            data_alloc,
            horizontal_dim=dims.EdgeDim,
            horizontal_size=grid.num_edges,
            vertical_dim=dims.KDim,
            vertical_start=0,
            vertical_end=grid.num_levels,
        )
