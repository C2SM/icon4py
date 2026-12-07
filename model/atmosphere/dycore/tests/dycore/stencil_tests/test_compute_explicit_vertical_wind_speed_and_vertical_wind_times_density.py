# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
from collections.abc import Mapping
from typing import Any

import gt4py.next as gtx
import numpy as np
import pytest

from icon4py.model.atmosphere.dycore.stencils.compute_explicit_vertical_wind_speed_and_vertical_wind_times_density import (
    compute_explicit_vertical_wind_speed_and_vertical_wind_times_density,
)
from icon4py.model.common import dimension as dims
from icon4py.model.common.grid import base
from icon4py.model.common.states import utils as state_utils
from icon4py.model.common.type_alias import vpfloat, wpfloat
from icon4py.model.testing import stencil_tests


def compute_explicit_vertical_wind_speed_and_vertical_wind_times_density_numpy(
    *,
    connectivities: Mapping[gtx.FieldOffset, np.ndarray],
    w_nnow: np.ndarray,
    ddt_w_adv_ntl1: np.ndarray,
    z_th_ddz_exner_c: np.ndarray,
    rho_ic: np.ndarray,
    w_concorr_c: np.ndarray,
    vwind_expl_wgt: np.ndarray,
    dtime: float,
    isobaric_heat_capacity: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    vwind_expl_wgt = np.expand_dims(vwind_expl_wgt, -1)
    z_w_expl = w_nnow + dtime * (ddt_w_adv_ntl1 - isobaric_heat_capacity * z_th_ddz_exner_c)
    z_contr_w_fl_l = rho_ic * (-w_concorr_c + vwind_expl_wgt * w_nnow)
    return (z_w_expl, z_contr_w_fl_l)


class TestComputeExplicitVerticalWindSpeedAndVerticalWindTimesDensity(stencil_tests.StencilTest):
    PROGRAM = compute_explicit_vertical_wind_speed_and_vertical_wind_times_density
    OUTPUTS = ("z_w_expl", "z_contr_w_fl_l")

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        w_nnow: np.ndarray,
        ddt_w_adv_ntl1: np.ndarray,
        z_th_ddz_exner_c: np.ndarray,
        rho_ic: np.ndarray,
        w_concorr_c: np.ndarray,
        vwind_expl_wgt: np.ndarray,
        dtime: float,
        isobaric_heat_capacity: np.ndarray,
        **kwargs: Any,
    ) -> dict:
        connectivities = stencil_tests.connectivities_asnumpy(grid)
        (
            z_w_expl,
            z_contr_w_fl_l,
        ) = compute_explicit_vertical_wind_speed_and_vertical_wind_times_density_numpy(
            connectivities=connectivities,
            w_nnow=w_nnow,
            ddt_w_adv_ntl1=ddt_w_adv_ntl1,
            z_th_ddz_exner_c=z_th_ddz_exner_c,
            rho_ic=rho_ic,
            w_concorr_c=w_concorr_c,
            vwind_expl_wgt=vwind_expl_wgt,
            dtime=dtime,
            isobaric_heat_capacity=isobaric_heat_capacity,
        )
        return dict(z_w_expl=z_w_expl, z_contr_w_fl_l=z_contr_w_fl_l)

    @stencil_tests.input_data_fixture
    def input_data(
        data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid
    ) -> dict[str, gtx.Field | state_utils.ScalarType]:
        w_nnow = data_alloc.random_field(dims.CellDim, dims.KHalfDim, dtype=wpfloat)
        ddt_w_adv_ntl1 = data_alloc.random_field(dims.CellDim, dims.KHalfDim, dtype=vpfloat)
        z_th_ddz_exner_c = data_alloc.random_field(dims.CellDim, dims.KHalfDim, dtype=vpfloat)
        z_w_expl = data_alloc.zero_field(dims.CellDim, dims.KHalfDim, dtype=wpfloat)
        rho_ic = data_alloc.random_field(dims.CellDim, dims.KHalfDim, dtype=wpfloat)
        w_concorr_c = data_alloc.random_field(dims.CellDim, dims.KHalfDim, dtype=vpfloat)
        vwind_expl_wgt = data_alloc.random_field(dims.CellDim, dtype=wpfloat)
        z_contr_w_fl_l = data_alloc.zero_field(dims.CellDim, dims.KHalfDim, dtype=wpfloat)
        dtime = wpfloat("5.0")
        isobaric_heat_capacity = data_alloc.random_field(
            dims.CellDim, dims.KHalfDim, low=700.0, high=2000.0, dtype=wpfloat
        )

        return dict(
            z_w_expl=z_w_expl,
            w_nnow=w_nnow,
            ddt_w_adv_ntl1=ddt_w_adv_ntl1,
            z_th_ddz_exner_c=z_th_ddz_exner_c,
            z_contr_w_fl_l=z_contr_w_fl_l,
            rho_ic=rho_ic,
            w_concorr_c=w_concorr_c,
            vwind_expl_wgt=vwind_expl_wgt,
            dtime=dtime,
            isobaric_heat_capacity=isobaric_heat_capacity,
            horizontal_start=0,
            horizontal_end=gtx.int32(grid.num_cells),
            vertical_start=0,
            vertical_end=gtx.int32(grid.num_levels + 1),
        )
