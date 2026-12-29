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

from icon4py.model.atmosphere.dycore.stencils.correct_exner_and_theta_v_for_moist_heat_capacities import (
    correct_exner_and_theta_v_for_moist_heat_capacities,
)
from icon4py.model.common import constants, dimension as dims, type_alias as ta
from icon4py.model.common.grid import base
from icon4py.model.common.old_states import utils as state_utils
from icon4py.model.testing import stencil_tests


def correct_exner_and_theta_v_for_moist_heat_capacities_numpy(
    *,
    c2e: np.ndarray,
    geofac_div: np.ndarray,
    ddqz_z_full_e: np.ndarray,
    vn_traj: np.ndarray,
    vol_flx_ic: np.ndarray,
    inv_ddqz_z_full: np.ndarray,
    qv: np.ndarray,
    qc: np.ndarray,
    qi: np.ndarray,
    qr: np.ndarray,
    qs: np.ndarray,
    qg: np.ndarray,
    exner: np.ndarray,
    theta_v: np.ndarray,
    corrected_exner: np.ndarray,
    corrected_theta_v: np.ndarray,
    dtime: float,
    kstart_moist: int,
    vertical_start: int,
    vertical_end: int,
) -> tuple[np.ndarray, np.ndarray]:
    num_levels = exner.shape[1]
    levels = np.arange(num_levels)
    is_moist_level = (levels >= kstart_moist)[np.newaxis, :]
    liquid = np.where(is_moist_level, qc + qr, 0.0)
    ice = np.where(is_moist_level, qi + qs + qg, 0.0)

    z_a = 1.0 - (qv + liquid + ice)
    z_b = constants.CPL * liquid + constants.SPECIFIC_HEAT_CAPACITY_ICE * ice
    chi_q = 1.0 - (
        (z_a + (z_b + constants.CPV * qv) / constants.CPD)
        / (z_a + (z_b + constants.CVV * qv) / constants.CVD)
    )

    edge_flux = ddqz_z_full_e * vn_traj
    v_flxdiv = np.sum(edge_flux[c2e] * geofac_div[:, :, np.newaxis], axis=1)

    beta_q = dtime * constants.RD * chi_q * exner * inv_ddqz_z_full / constants.CVD
    exner_new = exner + beta_q * (v_flxdiv + vol_flx_ic[:, :-1] - vol_flx_ic[:, 1:])
    theta_v_new = theta_v * ((exner_new / exner - 1.0) * constants.CVD_O_RD + 1.0)

    # levels outside [vertical_start, vertical_end) are not touched
    corrected = slice(vertical_start, vertical_end)
    exner_out = corrected_exner.copy()
    theta_v_out = corrected_theta_v.copy()
    exner_out[:, corrected] = exner_new[:, corrected]
    theta_v_out[:, corrected] = theta_v_new[:, corrected]
    return exner_out, theta_v_out


class TestCorrectExnerAndThetaVForMoistHeatCapacities(stencil_tests.StencilTest):
    PROGRAM = correct_exner_and_theta_v_for_moist_heat_capacities
    OUTPUTS = ("corrected_exner", "corrected_theta_v")

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        geofac_div: np.ndarray,
        ddqz_z_full_e: np.ndarray,
        vn_traj: np.ndarray,
        vol_flx_ic: np.ndarray,
        inv_ddqz_z_full: np.ndarray,
        qv: np.ndarray,
        qc: np.ndarray,
        qi: np.ndarray,
        qr: np.ndarray,
        qs: np.ndarray,
        qg: np.ndarray,
        exner: np.ndarray,
        theta_v: np.ndarray,
        corrected_exner: np.ndarray,
        corrected_theta_v: np.ndarray,
        dtime: float,
        kstart_moist: int,
        vertical_start: int,
        vertical_end: int,
        **kwargs: Any,
    ) -> dict:
        connectivities = stencil_tests.connectivities_asnumpy(grid)
        exner_out, theta_v_out = correct_exner_and_theta_v_for_moist_heat_capacities_numpy(
            c2e=connectivities[dims.C2E],
            geofac_div=geofac_div,
            ddqz_z_full_e=ddqz_z_full_e,
            vn_traj=vn_traj,
            vol_flx_ic=vol_flx_ic,
            inv_ddqz_z_full=inv_ddqz_z_full,
            qv=qv,
            qc=qc,
            qi=qi,
            qr=qr,
            qs=qs,
            qg=qg,
            exner=exner,
            theta_v=theta_v,
            corrected_exner=corrected_exner,
            corrected_theta_v=corrected_theta_v,
            dtime=dtime,
            kstart_moist=kstart_moist,
            vertical_start=vertical_start,
            vertical_end=vertical_end,
        )
        return dict(corrected_exner=exner_out, corrected_theta_v=theta_v_out)

    @stencil_tests.input_data_fixture
    def input_data(
        data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid
    ) -> dict[str, gtx.Field | state_utils.ScalarType]:
        def water_species() -> gtx.Field:
            return data_alloc.random_field(
                dims.CellDim, dims.KDim, low=0.0, high=0.02, dtype=ta.wpfloat
            )

        return dict(
            geofac_div=data_alloc.random_field(dims.CellDim, dims.C2EDim, dtype=ta.wpfloat),
            ddqz_z_full_e=data_alloc.random_field(
                dims.EdgeDim, dims.KDim, low=10.0, high=500.0, dtype=ta.vpfloat
            ),
            vn_traj=data_alloc.random_field(dims.EdgeDim, dims.KDim, dtype=ta.wpfloat),
            vol_flx_ic=data_alloc.random_field(dims.CellDim, dims.KHalfDim, dtype=ta.wpfloat),
            inv_ddqz_z_full=data_alloc.random_field(
                dims.CellDim, dims.KDim, low=0.002, high=0.1, dtype=ta.vpfloat
            ),
            qv=water_species(),
            qc=water_species(),
            qi=water_species(),
            qr=water_species(),
            qs=water_species(),
            qg=water_species(),
            exner=data_alloc.random_field(
                dims.CellDim, dims.KDim, low=0.5, high=1.0, dtype=ta.wpfloat
            ),
            theta_v=data_alloc.random_field(
                dims.CellDim, dims.KDim, low=250.0, high=400.0, dtype=ta.wpfloat
            ),
            corrected_exner=data_alloc.random_field(dims.CellDim, dims.KDim, dtype=ta.wpfloat),
            corrected_theta_v=data_alloc.random_field(dims.CellDim, dims.KDim, dtype=ta.wpfloat),
            dtime=ta.wpfloat("10.0"),
            kstart_moist=gtx.int32(grid.num_levels // 2),
            horizontal_start=0,
            horizontal_end=gtx.int32(grid.num_cells),
            # ICON leaves the top level untouched
            vertical_start=gtx.int32(1),
            vertical_end=gtx.int32(grid.num_levels),
        )
