# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
from typing import Any, Final

import gt4py.next as gtx
import numpy as np
import pytest

from icon4py.model.atmosphere.dycore.stencils.update_theta_and_exner_in_halo import (
    update_theta_and_exner_in_halo,
)
from icon4py.model.common import constants, dimension as dims
from icon4py.model.common.grid import base
from icon4py.model.common.states import utils as state_utils
from icon4py.model.common.type_alias import wpfloat
from icon4py.model.testing import stencil_tests


class TestUpdateThetaV(stencil_tests.StencilTest):
    PROGRAM = update_theta_and_exner_in_halo
    OUTPUTS = (
        "theta_v_new",
        "exner_new",
    )

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        mask_prog_halo_c: np.ndarray,
        rho_now: np.ndarray,
        rho_new: np.ndarray,
        theta_v_now: np.ndarray,
        theta_v_new: np.ndarray,
        exner_now: np.ndarray,
        exner_new: np.ndarray,
        isochoric_heat_capacity: np.ndarray,
        **kwargs: Any,
    ) -> dict:
        mask_prog_halo_c = np.expand_dims(mask_prog_halo_c, axis=-1)

        theta_v_new = np.where(mask_prog_halo_c != 1, exner_new, theta_v_new)
        exner_new = np.where(
            mask_prog_halo_c != 1,
            np.exp(
                constants.RD
                / isochoric_heat_capacity
                * np.log(constants.RD_O_P0REF * rho_new * exner_new)
            ),
            exner_new,
        )

        theta_v_new = np.where(
            mask_prog_halo_c,
            rho_now
            * theta_v_now
            * ((exner_new / exner_now - 1) * (isochoric_heat_capacity / constants.RD) + 1.0)
            / rho_new,
            theta_v_new,
        )
        return dict(theta_v_new=theta_v_new, exner_new=exner_new)

    @stencil_tests.input_data_fixture
    def input_data(
        data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid
    ) -> dict[str, gtx.Field | state_utils.ScalarType]:
        mask_prog_halo_c = data_alloc.random_mask(dims.CellDim)
        rho_now = data_alloc.random_field(dims.CellDim, dims.KDim, dtype=wpfloat)
        rho_new = data_alloc.random_field(dims.CellDim, dims.KDim, dtype=wpfloat)
        theta_v_now = data_alloc.random_field(dims.CellDim, dims.KDim, dtype=wpfloat)
        theta_v_new = data_alloc.random_field(dims.CellDim, dims.KDim, dtype=wpfloat)
        exner_now = data_alloc.random_field(dims.CellDim, dims.KDim, dtype=wpfloat)
        exner_new = data_alloc.random_field(dims.CellDim, dims.KDim, dtype=wpfloat)
        isochoric_heat_capacity = data_alloc.random_field(
            dims.CellDim, dims.KDim, low=700.0, high=2000.0, dtype=wpfloat
        )

        return dict(
            mask_prog_halo_c=mask_prog_halo_c,
            rho_now=rho_now,
            rho_new=rho_new,
            theta_v_now=theta_v_now,
            theta_v_new=theta_v_new,
            exner_now=exner_now,
            exner_new=exner_new,
            isochoric_heat_capacity=isochoric_heat_capacity,
            horizontal_start=0,
            horizontal_end=gtx.int32(grid.num_cells),
            vertical_start=0,
            vertical_end=gtx.int32(grid.num_levels),
        )
