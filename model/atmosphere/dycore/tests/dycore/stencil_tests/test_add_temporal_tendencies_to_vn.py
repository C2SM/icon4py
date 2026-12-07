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

from icon4py.model.atmosphere.dycore.stencils.add_temporal_tendencies_to_vn import (
    add_temporal_tendencies_to_vn,
)
from icon4py.model.common import dimension as dims
from icon4py.model.common.grid import base
from icon4py.model.common.states import utils as state_utils
from icon4py.model.common.type_alias import vpfloat, wpfloat
from icon4py.model.testing import stencil_tests


def add_temporal_tendencies_to_vn_numpy(
    *,
    vn_nnow: np.ndarray,
    ddt_vn_apc_ntl1: np.ndarray,
    ddt_vn_phy: np.ndarray,
    z_theta_v_e: np.ndarray,
    z_gradh_exner: np.ndarray,
    isobaric_heat_capacity: np.ndarray,
    dtime: float,
) -> np.ndarray:
    vn_nnew = vn_nnow + dtime * (
        ddt_vn_apc_ntl1 + ddt_vn_phy - isobaric_heat_capacity * z_theta_v_e * z_gradh_exner
    )
    return vn_nnew


class TestAddTemporalTendenciesToVn(stencil_tests.StencilTest):
    PROGRAM = add_temporal_tendencies_to_vn
    OUTPUTS = ("vn_nnew",)

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        vn_nnow: np.ndarray,
        ddt_vn_apc_ntl1: np.ndarray,
        ddt_vn_phy: np.ndarray,
        z_theta_v_e: np.ndarray,
        z_gradh_exner: np.ndarray,
        isobaric_heat_capacity: np.ndarray,
        dtime: float,
        **kwargs: Any,
    ) -> dict:
        vn_nnew = add_temporal_tendencies_to_vn_numpy(
            vn_nnow=vn_nnow,
            ddt_vn_apc_ntl1=ddt_vn_apc_ntl1,
            ddt_vn_phy=ddt_vn_phy,
            z_theta_v_e=z_theta_v_e,
            z_gradh_exner=z_gradh_exner,
            isobaric_heat_capacity=isobaric_heat_capacity,
            dtime=dtime,
        )
        return dict(vn_nnew=vn_nnew)

    @stencil_tests.input_data_fixture
    def input_data(
        data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid
    ) -> dict[str, gtx.Field | state_utils.ScalarType]:
        dtime = wpfloat("10.0")
        vn_nnow = data_alloc.random_field(dims.EdgeDim, dims.KDim, dtype=wpfloat)
        ddt_vn_apc_ntl1 = data_alloc.random_field(dims.EdgeDim, dims.KDim, dtype=vpfloat)
        ddt_vn_phy = data_alloc.random_field(dims.EdgeDim, dims.KDim, dtype=vpfloat)
        z_theta_v_e = data_alloc.random_field(dims.EdgeDim, dims.KDim, dtype=wpfloat)
        z_gradh_exner = data_alloc.random_field(dims.EdgeDim, dims.KDim, dtype=vpfloat)
        isobaric_heat_capacity = data_alloc.random_field(
            dims.EdgeDim, dims.KDim, low=700.0, high=2000.0, dtype=wpfloat
        )
        vn_nnew = data_alloc.zero_field(dims.EdgeDim, dims.KDim, dtype=wpfloat)

        return dict(
            vn_nnow=vn_nnow,
            ddt_vn_apc_ntl1=ddt_vn_apc_ntl1,
            ddt_vn_phy=ddt_vn_phy,
            z_theta_v_e=z_theta_v_e,
            z_gradh_exner=z_gradh_exner,
            isobaric_heat_capacity=isobaric_heat_capacity,
            vn_nnew=vn_nnew,
            dtime=dtime,
            horizontal_start=0,
            horizontal_end=gtx.int32(grid.num_edges),
            vertical_start=0,
            vertical_end=gtx.int32(grid.num_levels),
        )
