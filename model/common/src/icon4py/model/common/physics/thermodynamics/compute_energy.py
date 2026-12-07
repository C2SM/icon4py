# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
import gt4py.next as gtx

from icon4py.model.common import dimension as dims, field_type_aliases as fa, type_alias as ta
from icon4py.model.common.constants import PhysicsConstants
from icon4py.model.common.type_alias import wpfloat


@gtx.field_operator(grid_type=gtx.GridType.UNSTRUCTURED)
def compute_internal_energy_per_area(  # noqa: PLR0917 [too-many-positional-arguments]
    t: fa.CellKField[ta.wpfloat],
    qv: fa.CellKField[ta.wpfloat],
    qliq: fa.CellKField[ta.wpfloat],
    qice: fa.CellKField[ta.wpfloat],
    rho: fa.CellKField[ta.wpfloat],
    dz: fa.CellKField[ta.wpfloat],
) -> fa.CellKField[ta.wpfloat]:
    """
    Compute the internal energy per unit area from the temperature

    Args:
        t:                 Temperature
        qv:                Specific mass of vapor
        qliq:              Specific mass of liquid phases
        qice:              Specific mass of solid phases
        rho:               Ambient density
        dz:                Vertical extent of grid cell

    Result:                Internal energy per unit area
    """
    qtot = qliq + qice + qv
    cv = (
        PhysicsConstants.cvd * (wpfloat(1.0) - qtot)
        + PhysicsConstants.cvv * qv
        + PhysicsConstants.cpl * qliq
        + PhysicsConstants.ci_thermo * qice
    )

    return rho * dz * (cv * t - qliq * PhysicsConstants.lvc - qice * PhysicsConstants.lsc)


@gtx.field_operator
def compute_internal_energy_per_area_scalar(  # noqa: PLR0917 [too-many-positional-arguments]
    t: ta.wpfloat,
    qv: ta.wpfloat,
    qliq: ta.wpfloat,
    qice: ta.wpfloat,
    rho: ta.wpfloat,
    dz: ta.wpfloat,
) -> ta.wpfloat:
    """
    Compute the internal energy per unit area from the temperature

    Args:
        t:                 Temperature
        qv:                Specific mass of vapor
        qliq:              Specific mass of liquid phases
        qice:              Specific mass of solid phases
        rho:               Ambient density
        dz:                Vertical extent of grid cell

    Result:                Internal energy per unit area
    """
    qtot = qliq + qice + qv
    cv = (
        PhysicsConstants.cvd * (wpfloat(1.0) - qtot)
        + PhysicsConstants.cvv * qv
        + PhysicsConstants.cpl * qliq
        + PhysicsConstants.ci_thermo * qice
    )

    return rho * dz * (cv * t - qliq * PhysicsConstants.lvc - qice * PhysicsConstants.lsc)


@gtx.field_operator(grid_type=gtx.GridType.UNSTRUCTURED)
def _compute_dry_static_energy(
    temperature: fa.CellKField[wpfloat],
    height_above_ground: fa.CellKField[wpfloat],
    grav: wpfloat,
) -> fa.CellKField[wpfloat]:
    """
    Compute the dry static energy at full-level cell centers.

    Args:
        temperature: air temperature at full levels [K]
        height_above_ground: height of the full levels above the surface [m]
        grav: gravitational acceleration [m/s2]

    Returns:
        static energy at full levels [J/kg]
    """
    return PhysicsConstants.cpd * temperature + grav * height_above_ground


@gtx.field_operator
def _compute_moist_air_isochoric_heat_capacity_per_area(  # noqa: PLR0917 [too-many-positional-arguments]
    qv: fa.CellKField[ta.wpfloat],
    qc: fa.CellKField[ta.wpfloat],
    qi: fa.CellKField[ta.wpfloat],
    qr: fa.CellKField[ta.wpfloat],
    qs: fa.CellKField[ta.wpfloat],
    qg: fa.CellKField[ta.wpfloat],
    air_mass: fa.CellKField[ta.wpfloat],
) -> fa.CellKField[ta.wpfloat]:
    """
    Heat capacity at constant volume of the moist air per unit area [J/K/m2].

    get_cvair in mo_aes_phy_diag.f90, with the physical constant ci (2106), not the
    thermodynamics' 2108.
    """
    qliq = qc + qr
    qice = qi + qs + qg
    cv = (
        PhysicsConstants.cvd * (wpfloat(1.0) - (qv + qliq + qice))
        + PhysicsConstants.cvv * qv
        + PhysicsConstants.cpl * qliq
        + PhysicsConstants.ci * qice
    )
    return cv * air_mass


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def compute_moist_air_isochoric_heat_capacity_per_area(  # noqa: PLR0917 [too-many-positional-arguments]
    qv: fa.CellKField[ta.wpfloat],
    qc: fa.CellKField[ta.wpfloat],
    qi: fa.CellKField[ta.wpfloat],
    qr: fa.CellKField[ta.wpfloat],
    qs: fa.CellKField[ta.wpfloat],
    qg: fa.CellKField[ta.wpfloat],
    air_mass_per_area: fa.CellKField[ta.wpfloat],
    heat_capacity_per_area: fa.CellKField[ta.wpfloat],
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
    vertical_start: gtx.int32,
    vertical_end: gtx.int32,
) -> None:
    _compute_moist_air_isochoric_heat_capacity_per_area(
        qv=qv,
        qc=qc,
        qi=qi,
        qr=qr,
        qs=qs,
        qg=qg,
        air_mass=air_mass_per_area,
        out=heat_capacity_per_area,
        domain={
            dims.CellDim: (horizontal_start, horizontal_end),
            dims.KDim: (vertical_start, vertical_end),
        },
    )


@gtx.field_operator
def _compute_moist_air_specific_heat_capacities(  # noqa: PLR0917 [too-many-positional-arguments]
    qv: fa.CellKField[ta.wpfloat],
    qc: fa.CellKField[ta.wpfloat],
    qi: fa.CellKField[ta.wpfloat],
    qr: fa.CellKField[ta.wpfloat],
    qs: fa.CellKField[ta.wpfloat],
    qg: fa.CellKField[ta.wpfloat],
) -> tuple[fa.CellKField[ta.wpfloat], fa.CellKField[ta.wpfloat]]:
    """
    Specific heat capacities of moist air at constant volume and at constant pressure [J/K/kg].

    cv = cvd * (1 - qtot) + cvv * qv + cpl * qliq + ci * qice
    cp = cpd * (1 - qtot) + cpv * qv + cpl * qliq + ci * qice

    with qliq = qc + qr, qice = qi + qs + qg, qtot = qv + qliq + qice, and ci the ice heat
    capacity of the moist thermodynamics (ci_thermo, 2108), consistent with
    compute_internal_energy_per_area. Note that cp - cv is the moist gas constant
    rd * (1 - qtot) + rv * qv.
    """
    qliq = qc + qr
    qice = qi + qs + qg
    dry_air_fraction = wpfloat(1.0) - (qv + qliq + qice)
    condensate_heat_capacity = PhysicsConstants.cpl * qliq + PhysicsConstants.ci_thermo * qice
    cv = (
        PhysicsConstants.cvd * dry_air_fraction
        + PhysicsConstants.cvv * qv
        + condensate_heat_capacity
    )
    cp = (
        PhysicsConstants.cpd * dry_air_fraction
        + PhysicsConstants.cpv * qv
        + condensate_heat_capacity
    )
    return cv, cp


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def compute_moist_air_specific_heat_capacities(  # noqa: PLR0917 [too-many-positional-arguments]
    qv: fa.CellKField[ta.wpfloat],
    qc: fa.CellKField[ta.wpfloat],
    qi: fa.CellKField[ta.wpfloat],
    qr: fa.CellKField[ta.wpfloat],
    qs: fa.CellKField[ta.wpfloat],
    qg: fa.CellKField[ta.wpfloat],
    isochoric_heat_capacity: fa.CellKField[ta.wpfloat],
    isobaric_heat_capacity: fa.CellKField[ta.wpfloat],
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
    vertical_start: gtx.int32,
    vertical_end: gtx.int32,
) -> None:
    _compute_moist_air_specific_heat_capacities(
        qv=qv,
        qc=qc,
        qi=qi,
        qr=qr,
        qs=qs,
        qg=qg,
        out=(isochoric_heat_capacity, isobaric_heat_capacity),
        domain={
            dims.CellDim: (horizontal_start, horizontal_end),
            dims.KDim: (vertical_start, vertical_end),
        },
    )
