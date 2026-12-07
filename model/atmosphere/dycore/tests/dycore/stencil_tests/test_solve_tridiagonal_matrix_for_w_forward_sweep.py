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

from icon4py.model.atmosphere.dycore.stencils.solve_tridiagonal_matrix_for_w_forward_sweep import (
    solve_tridiagonal_matrix_for_w_forward_sweep,
)
from icon4py.model.common import dimension as dims, type_alias as ta
from icon4py.model.common.grid import base as base_grid
from icon4py.model.common.states import utils as state_utils
from icon4py.model.testing import stencil_tests


def solve_tridiagonal_matrix_for_w_forward_sweep_numpy(
    *,
    vwind_impl_wgt: np.ndarray,
    theta_v_ic: np.ndarray,
    ddqz_z_half: np.ndarray,
    z_alpha: np.ndarray,
    z_beta: np.ndarray,
    z_exner_expl: np.ndarray,
    z_w_expl: np.ndarray,
    z_q_ref: np.ndarray,
    w_ref: np.ndarray,
    dtime: float,
    isobaric_heat_capacity: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    z_q = np.copy(z_q_ref)
    w = np.copy(w_ref)
    vwind_impl_wgt = np.expand_dims(vwind_impl_wgt, axis=-1)

    z_gamma = dtime * isobaric_heat_capacity * vwind_impl_wgt * theta_v_ic / ddqz_z_half
    z_a = np.zeros_like(z_gamma)
    z_b = np.zeros_like(z_gamma)
    z_c = np.zeros_like(z_gamma)
    z_g = np.zeros_like(z_gamma)

    # z_beta/z_exner_expl live on model levels, so the sweep stops at the last model level
    nlev = z_beta.shape[1]
    for k in range(1, nlev):
        z_a[:, k] = -z_gamma[:, k] * z_beta[:, k - 1] * z_alpha[:, k - 1]
        z_c[:, k] = -z_gamma[:, k] * z_beta[:, k] * z_alpha[:, k + 1]
        z_b[:, k] = 1.0 + z_gamma[:, k] * z_alpha[:, k] * (z_beta[:, k - 1] + z_beta[:, k])
        z_g[:, k] = 1.0 / (z_b[:, k] + z_a[:, k] * z_q[:, k - 1])
        z_q[:, k] = -z_c[:, k] * z_g[:, k]

        w[:, k] = z_w_expl[:, k] - z_gamma[:, k] * (z_exner_expl[:, k - 1] - z_exner_expl[:, k])
        w[:, k] = (w[:, k] - z_a[:, k] * w[:, k - 1]) * z_g[:, k]
    return z_q, w


class TestSolveTridiagonalMatrixForWForwardSweep(stencil_tests.StencilTest):
    PROGRAM = solve_tridiagonal_matrix_for_w_forward_sweep
    OUTPUTS = ("w", "z_q")

    @stencil_tests.static_reference
    def reference(
        grid: base_grid.Grid,
        *,
        vwind_impl_wgt: np.ndarray,
        theta_v_ic: np.ndarray,
        ddqz_z_half: np.ndarray,
        z_alpha: np.ndarray,
        z_beta: np.ndarray,
        z_w_expl: np.ndarray,
        z_exner_expl: np.ndarray,
        z_q: np.ndarray,
        w: np.ndarray,
        dtime: float,
        isobaric_heat_capacity: np.ndarray,
        **kwargs: Any,
    ) -> dict:
        z_q_ref, w_ref = solve_tridiagonal_matrix_for_w_forward_sweep_numpy(
            vwind_impl_wgt=vwind_impl_wgt,
            theta_v_ic=theta_v_ic,
            ddqz_z_half=ddqz_z_half,
            z_alpha=z_alpha,
            z_beta=z_beta,
            z_exner_expl=z_exner_expl,
            z_w_expl=z_w_expl,
            z_q_ref=z_q,
            w_ref=w,
            dtime=dtime,
            isobaric_heat_capacity=isobaric_heat_capacity,
        )
        return dict(z_q=z_q_ref, w=w_ref)

    @stencil_tests.input_data_fixture
    def input_data(
        data_alloc: stencil_tests.DataAllocationWrapper, grid: base_grid.Grid
    ) -> dict[str, gtx.Field | state_utils.ScalarType]:
        vwind_impl_wgt = data_alloc.random_field(dims.CellDim, dtype=ta.wpfloat)
        theta_v_ic = data_alloc.random_field(dims.CellDim, dims.KHalfDim, dtype=ta.wpfloat)
        ddqz_z_half = data_alloc.random_field(dims.CellDim, dims.KHalfDim, dtype=ta.vpfloat)
        z_alpha = data_alloc.random_field(dims.CellDim, dims.KHalfDim, dtype=ta.vpfloat)
        z_beta = data_alloc.random_field(dims.CellDim, dims.KDim, dtype=ta.vpfloat)
        z_exner_expl = data_alloc.random_field(dims.CellDim, dims.KDim, dtype=ta.wpfloat)
        z_w_expl = data_alloc.random_field(dims.CellDim, dims.KHalfDim, dtype=ta.wpfloat)
        z_q = data_alloc.random_field(dims.CellDim, dims.KHalfDim, dtype=ta.vpfloat)
        # z_q first level should always be initialized to zero when solve_tridiagonal_matrix_for_w_forward_sweep is called
        z_q.ndarray[:, 0] = 0.0  # type: ignore[index]
        w = data_alloc.random_field(dims.CellDim, dims.KHalfDim, dtype=ta.wpfloat)
        # w first level should always be initialized to zero when solve_tridiagonal_matrix_for_w_forward_sweep is called
        w.ndarray[:, 0] = 0.0  # type: ignore[index]
        isobaric_heat_capacity = data_alloc.random_field(
            dims.CellDim, dims.KHalfDim, low=700.0, high=2000.0, dtype=ta.wpfloat
        )

        h_start = 0
        h_end = gtx.int32(grid.num_cells)
        v_start = 1
        v_end = gtx.int32(grid.num_levels)

        return dict(
            vwind_impl_wgt=vwind_impl_wgt,
            theta_v_ic=theta_v_ic,
            ddqz_z_half=ddqz_z_half,
            z_alpha=z_alpha,
            z_beta=z_beta,
            z_w_expl=z_w_expl,
            z_exner_expl=z_exner_expl,
            z_q=z_q,
            w=w,
            dtime=ta.wpfloat("8.0"),
            isobaric_heat_capacity=isobaric_heat_capacity,
            horizontal_start=h_start,
            horizontal_end=h_end,
            vertical_start=v_start,
            vertical_end=v_end,
        )
