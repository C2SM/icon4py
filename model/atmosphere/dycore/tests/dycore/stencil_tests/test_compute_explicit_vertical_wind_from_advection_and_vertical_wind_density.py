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

from icon4py.model.atmosphere.dycore.stencils.compute_explicit_vertical_wind_from_advection_and_vertical_wind_density import (
    compute_explicit_vertical_wind_from_advection_and_vertical_wind_density,
)
from icon4py.model.common import dimension as dims, type_alias as ta
from icon4py.model.common.grid import base
from icon4py.model.common.states import utils as state_utils
from icon4py.model.testing import stencil_tests


def compute_explicit_vertical_wind_from_advection_and_vertical_wind_density_numpy(
    *,
    connectivities: Mapping[gtx.FieldOffset, np.ndarray],
    w_nnow: np.ndarray,
    ddt_w_adv_ntl1: np.ndarray,
    ddt_w_adv_ntl2: np.ndarray,
    z_th_ddz_exner_c: np.ndarray,
    rho_ic: np.ndarray,
    w_concorr_c: np.ndarray,
    vwind_expl_wgt: np.ndarray,
    dtime: float,
    wgt_nnow_vel: float,
    wgt_nnew_vel: float,
    isobaric_heat_capacity: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    z_w_expl = w_nnow + dtime * (
        wgt_nnow_vel * ddt_w_adv_ntl1
        + wgt_nnew_vel * ddt_w_adv_ntl2
        - isobaric_heat_capacity * z_th_ddz_exner_c
    )
    vwind_expl_wgt = np.expand_dims(vwind_expl_wgt, axis=-1)
    z_contr_w_fl_l = rho_ic * (-w_concorr_c + vwind_expl_wgt * w_nnow)
    return (z_w_expl, z_contr_w_fl_l)


class TestComputeExplicitVerticalWindFromAdvectionAndVerticalWindDensity(stencil_tests.StencilTest):
    PROGRAM = compute_explicit_vertical_wind_from_advection_and_vertical_wind_density
    OUTPUTS = ("z_w_expl", "z_contr_w_fl_l")

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        w_nnow: np.ndarray,
        ddt_w_adv_ntl1: np.ndarray,
        ddt_w_adv_ntl2: np.ndarray,
        z_th_ddz_exner_c: np.ndarray,
        rho_ic: np.ndarray,
        w_concorr_c: np.ndarray,
        vwind_expl_wgt: np.ndarray,
        dtime: float,
        wgt_nnow_vel: float,
        wgt_nnew_vel: float,
        isobaric_heat_capacity: np.ndarray,
        **kwargs: Any,
    ) -> dict:
        connectivities = stencil_tests.connectivities_asnumpy(grid)
        (
            z_w_expl,
            z_contr_w_fl_l,
        ) = compute_explicit_vertical_wind_from_advection_and_vertical_wind_density_numpy(
            connectivities=connectivities,
            w_nnow=w_nnow,
            ddt_w_adv_ntl1=ddt_w_adv_ntl1,
            ddt_w_adv_ntl2=ddt_w_adv_ntl2,
            z_th_ddz_exner_c=z_th_ddz_exner_c,
            rho_ic=rho_ic,
            w_concorr_c=w_concorr_c,
            vwind_expl_wgt=vwind_expl_wgt,
            dtime=dtime,
            wgt_nnow_vel=wgt_nnow_vel,
            wgt_nnew_vel=wgt_nnew_vel,
            isobaric_heat_capacity=isobaric_heat_capacity,
        )
        return dict(z_w_expl=z_w_expl, z_contr_w_fl_l=z_contr_w_fl_l)

    @stencil_tests.input_data_fixture
    def input_data(
        data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid
    ) -> dict[str, gtx.Field | state_utils.ScalarType]:
        w_nnow = data_alloc.random_field(dims.CellDim, dims.KHalfDim, dtype=ta.wpfloat)
        ddt_w_adv_ntl1 = data_alloc.random_field(dims.CellDim, dims.KHalfDim, dtype=ta.vpfloat)
        ddt_w_adv_ntl2 = data_alloc.random_field(dims.CellDim, dims.KHalfDim, dtype=ta.vpfloat)
        z_th_ddz_exner_c = data_alloc.random_field(dims.CellDim, dims.KHalfDim, dtype=ta.vpfloat)
        z_w_expl = data_alloc.zero_field(dims.CellDim, dims.KHalfDim, dtype=ta.wpfloat)
        rho_ic = data_alloc.random_field(dims.CellDim, dims.KHalfDim, dtype=ta.wpfloat)
        w_concorr_c = data_alloc.random_field(dims.CellDim, dims.KHalfDim, dtype=ta.vpfloat)
        vwind_expl_wgt = data_alloc.random_field(dims.CellDim, dtype=ta.wpfloat)
        z_contr_w_fl_l = data_alloc.zero_field(dims.CellDim, dims.KHalfDim, dtype=ta.wpfloat)
        dtime = ta.wpfloat("5.0")
        wgt_nnow_vel = ta.wpfloat("8.0")
        wgt_nnew_vel = ta.wpfloat("9.0")
        isobaric_heat_capacity = data_alloc.random_field(
            dims.CellDim, dims.KHalfDim, low=700.0, high=2000.0, dtype=ta.wpfloat
        )

        return dict(
            z_w_expl=z_w_expl,
            w_nnow=w_nnow,
            ddt_w_adv_ntl1=ddt_w_adv_ntl1,
            ddt_w_adv_ntl2=ddt_w_adv_ntl2,
            z_th_ddz_exner_c=z_th_ddz_exner_c,
            z_contr_w_fl_l=z_contr_w_fl_l,
            rho_ic=rho_ic,
            w_concorr_c=w_concorr_c,
            vwind_expl_wgt=vwind_expl_wgt,
            dtime=dtime,
            wgt_nnow_vel=wgt_nnow_vel,
            wgt_nnew_vel=wgt_nnew_vel,
            isobaric_heat_capacity=isobaric_heat_capacity,
            horizontal_start=0,
            horizontal_end=gtx.int32(grid.num_cells),
            vertical_start=0,
            vertical_end=gtx.int32(grid.num_levels + 1),
        )
