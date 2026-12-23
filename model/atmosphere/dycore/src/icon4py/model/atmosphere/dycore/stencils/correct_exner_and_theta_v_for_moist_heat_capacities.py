# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
import gt4py.next as gtx
from gt4py.next import astype
from gt4py.next.experimental import concat_where

from icon4py.model.common import dimension as dims, field_type_aliases as fa
from icon4py.model.common.constants import PhysicsConstants
from icon4py.model.common.math.differential_operators import divergence
from icon4py.model.common.type_alias import vpfloat, wpfloat


@gtx.field_operator
def _compute_moist_heat_capacity_correction_factor(
    qv: fa.CellKField[wpfloat],
    qc: fa.CellKField[wpfloat],
    qi: fa.CellKField[wpfloat],
    qr: fa.CellKField[wpfloat],
    qs: fa.CellKField[wpfloat],
    qg: fa.CellKField[wpfloat],
    kstart_moist: gtx.int32,
) -> fa.CellKField[wpfloat]:
    """
    Compute chi = 1 - (cp/cpd) / (cv/cvd) of moist air.

    The condensates only count from level 'kstart_moist' down; above, only the water
    vapour does (as in ICON, where they are summed from kstart_moist only).
    """
    liquid = qc + qr
    ice = qi + qs + qg
    dry_fraction = wpfloat("1.0") - (qv + liquid + ice)
    condensate_heat_capacity = PhysicsConstants.cpl * liquid + PhysicsConstants.ci * ice
    chi_with_condensates = wpfloat("1.0") - (
        (
            dry_fraction
            + (condensate_heat_capacity + PhysicsConstants.cpv * qv) / PhysicsConstants.cpd
        )
        / (
            dry_fraction
            + (condensate_heat_capacity + PhysicsConstants.cvv * qv) / PhysicsConstants.cvd
        )
    )

    non_vapour_fraction = wpfloat("1.0") - qv
    chi_of_vapour = wpfloat("1.0") - (
        (non_vapour_fraction + PhysicsConstants.cpv * qv / PhysicsConstants.cpd)
        / (non_vapour_fraction + PhysicsConstants.cvv * qv / PhysicsConstants.cvd)
    )
    return concat_where(kstart_moist <= dims.KDim, chi_with_condensates, chi_of_vapour)


@gtx.field_operator
def _correct_exner_and_theta_v_for_moist_heat_capacities(
    geofac_div: gtx.Field[gtx.Dims[dims.CellDim, dims.C2EDim], wpfloat],
    ddqz_z_full_e: fa.EdgeKField[vpfloat],
    vn_traj: fa.EdgeKField[wpfloat],
    vol_flx_ic: fa.CellKHalfField[wpfloat],
    inv_ddqz_z_full: fa.CellKField[vpfloat],
    qv: fa.CellKField[wpfloat],
    qc: fa.CellKField[wpfloat],
    qi: fa.CellKField[wpfloat],
    qr: fa.CellKField[wpfloat],
    qs: fa.CellKField[wpfloat],
    qg: fa.CellKField[wpfloat],
    exner: fa.CellKField[wpfloat],
    theta_v: fa.CellKField[wpfloat],
    dtime: wpfloat,
    kstart_moist: gtx.int32,
) -> tuple[fa.CellKField[wpfloat], fa.CellKField[wpfloat]]:
    chi = _compute_moist_heat_capacity_correction_factor(qv, qc, qi, qr, qs, qg, kstart_moist)
    horizontal_volume_flux_divergence = divergence(
        astype(ddqz_z_full_e, wpfloat) * vn_traj, geofac_div
    )
    increment_factor = (
        dtime * PhysicsConstants.rd * chi * exner * astype(inv_ddqz_z_full, wpfloat)
    ) / PhysicsConstants.cvd
    exner_new = exner + increment_factor * (
        horizontal_volume_flux_divergence
        + vol_flx_ic(dims.KDim - 0.5)
        - vol_flx_ic(dims.KDim + 0.5)
    )
    theta_v_new = theta_v * (
        (exner_new / exner - wpfloat("1.0")) * PhysicsConstants.cvd_o_rd + wpfloat("1.0")
    )
    return exner_new, theta_v_new


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def correct_exner_and_theta_v_for_moist_heat_capacities(
    geofac_div: gtx.Field[gtx.Dims[dims.CellDim, dims.C2EDim], wpfloat],
    ddqz_z_full_e: fa.EdgeKField[vpfloat],
    vn_traj: fa.EdgeKField[wpfloat],
    vol_flx_ic: fa.CellKHalfField[wpfloat],
    inv_ddqz_z_full: fa.CellKField[vpfloat],
    qv: fa.CellKField[wpfloat],
    qc: fa.CellKField[wpfloat],
    qi: fa.CellKField[wpfloat],
    qr: fa.CellKField[wpfloat],
    qs: fa.CellKField[wpfloat],
    qg: fa.CellKField[wpfloat],
    exner: fa.CellKField[wpfloat],
    theta_v: fa.CellKField[wpfloat],
    corrected_exner: fa.CellKField[wpfloat],
    corrected_theta_v: fa.CellKField[wpfloat],
    dtime: wpfloat,
    kstart_moist: gtx.int32,
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
    vertical_start: gtx.int32,
    vertical_end: gtx.int32,
) -> None:
    _correct_exner_and_theta_v_for_moist_heat_capacities(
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
        dtime=dtime,
        kstart_moist=kstart_moist,
        out=(corrected_exner, corrected_theta_v),
        domain={
            dims.CellDim: (horizontal_start, horizontal_end),
            dims.KDim: (vertical_start, vertical_end),
        },
    )
