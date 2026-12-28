# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
import gt4py.next as gtx
from gt4py.next import broadcast, maximum, minimum, sqrt, tanh, where

from icon4py.model.common import field_type_aliases as fa
from icon4py.model.common.constants import PhysicsConstants
from icon4py.model.common.dimension import CellDim
from icon4py.model.common.physics.thermodynamics.compute_moisture import _specific_humidity_on_cells
from icon4py.model.common.physics.thermodynamics.compute_pressure import _sat_pres_water_on_cells
from icon4py.model.common.type_alias import wpfloat


@gtx.field_operator
def _compute_ground_snow_fraction(
    ground_snow: fa.CellField[wpfloat],
    orography_stddev: fa.CellField[wpfloat],
) -> fa.CellField[wpfloat]:
    """Port of `Get_snow_fract_noforest` (Roesch et al., 2001)."""
    snow_in_mm = ground_snow * wpfloat("1000.0")
    return (
        wpfloat("0.95")
        * tanh(ground_snow * wpfloat("100.0"))
        * sqrt(snow_in_mm / (snow_in_mm + wpfloat("1.0e-12") + wpfloat("0.15") * orography_stddev))
    )


@gtx.field_operator
def _compute_potential_evaporation(
    surface_temperature: fa.CellField[wpfloat],
    surface_pressure: fa.CellField[wpfloat],
    air_specific_humidity: fa.CellField[wpfloat],
    heat_conductance: fa.CellField[wpfloat],
) -> fa.CellField[wpfloat]:
    """Positive upwards, unlike the fluxes of the other sections."""
    saturation_humidity = _specific_humidity_on_cells(
        _sat_pres_water_on_cells(surface_temperature), surface_pressure
    )
    return -heat_conductance * (air_specific_humidity - saturation_humidity)


@gtx.field_operator
def _compute_vegetation_fractions(
    ground_snow: fa.CellField[wpfloat],
    canopy_snow: fa.CellField[wpfloat],
    skin_water: fa.CellField[wpfloat],
    leaf_area_index: fa.CellField[wpfloat],
    max_vegetation_fraction: fa.CellField[wpfloat],
    orography_stddev: fa.CellField[wpfloat],
    surface_temperature: fa.CellField[wpfloat],
    surface_pressure: fa.CellField[wpfloat],
    air_specific_humidity: fa.CellField[wpfloat],
    heat_conductance: fa.CellField[wpfloat],
    max_skin_water: wpfloat,
    dtime: wpfloat,
) -> tuple[
    fa.CellField[wpfloat],
    fa.CellField[wpfloat],
    fa.CellField[wpfloat],
    fa.CellField[wpfloat],
    fa.CellField[wpfloat],
]:
    """Limit the fractions so that the potential evaporation does not exceed the reservoirs."""
    skin_capacity = max_skin_water + max_skin_water * leaf_area_index * max_vegetation_fraction
    has_capacity = skin_capacity > PhysicsConstants.eps
    canopy_fraction = where(
        has_capacity, minimum(wpfloat("1.0"), canopy_snow / skin_capacity), wpfloat("0.0")
    )
    filled_skin_fraction = where(
        has_capacity, minimum(wpfloat("1.0"), skin_water / skin_capacity), wpfloat("0.0")
    )

    covered_ground_fraction = _compute_ground_snow_fraction(ground_snow, orography_stddev)
    covered_ground_fraction = where(
        (covered_ground_fraction < PhysicsConstants.eps) & (canopy_fraction > PhysicsConstants.eps),
        canopy_fraction,
        covered_ground_fraction,
    )

    potential_evaporation = _compute_potential_evaporation(
        surface_temperature, surface_pressure, air_specific_humidity, heat_conductance
    )
    ground_fraction = where(
        covered_ground_fraction > wpfloat("0.0"),
        covered_ground_fraction
        / maximum(
            wpfloat("1.0"),
            covered_ground_fraction
            * potential_evaporation
            * dtime
            / (PhysicsConstants.water_density * (ground_snow + canopy_snow)),
        ),
        covered_ground_fraction,
    )
    # Not scaled with the skin fraction itself, as in ICON
    skin_fraction = where(
        filled_skin_fraction > wpfloat("0.0"),
        filled_skin_fraction
        / maximum(
            wpfloat("1.0"),
            (wpfloat("1.0") - ground_fraction)
            * potential_evaporation
            * dtime
            / (PhysicsConstants.water_density * maximum(PhysicsConstants.eps, skin_water)),
        ),
        filled_skin_fraction,
    )
    return ground_fraction, ground_fraction, canopy_fraction, skin_fraction, skin_fraction


@gtx.field_operator
def _compute_lake_ice_snow_fraction(ice_snow: fa.CellField[wpfloat]) -> fa.CellField[wpfloat]:
    return tanh(ice_snow * wpfloat("100.0"))


@gtx.field_operator
def _set_constant_on_cells(value: wpfloat) -> fa.CellField[wpfloat]:
    return broadcast(value, (CellDim,))


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def compute_vegetation_fractions(
    ground_snow: fa.CellField[wpfloat],
    canopy_snow: fa.CellField[wpfloat],
    skin_water: fa.CellField[wpfloat],
    leaf_area_index: fa.CellField[wpfloat],
    max_vegetation_fraction: fa.CellField[wpfloat],
    orography_stddev: fa.CellField[wpfloat],
    surface_temperature: fa.CellField[wpfloat],
    surface_pressure: fa.CellField[wpfloat],
    air_specific_humidity: fa.CellField[wpfloat],
    heat_conductance: fa.CellField[wpfloat],
    max_skin_water: wpfloat,
    dtime: wpfloat,
    snow_fraction: fa.CellField[wpfloat],
    ground_snow_fraction: fa.CellField[wpfloat],
    canopy_snow_fraction: fa.CellField[wpfloat],
    skin_water_fraction: fa.CellField[wpfloat],
    wet_fraction: fa.CellField[wpfloat],
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
) -> None:
    _compute_vegetation_fractions(
        ground_snow=ground_snow,
        canopy_snow=canopy_snow,
        skin_water=skin_water,
        leaf_area_index=leaf_area_index,
        max_vegetation_fraction=max_vegetation_fraction,
        orography_stddev=orography_stddev,
        surface_temperature=surface_temperature,
        surface_pressure=surface_pressure,
        air_specific_humidity=air_specific_humidity,
        heat_conductance=heat_conductance,
        max_skin_water=max_skin_water,
        dtime=dtime,
        out=(
            snow_fraction,
            ground_snow_fraction,
            canopy_snow_fraction,
            skin_water_fraction,
            wet_fraction,
        ),
        domain={CellDim: (horizontal_start, horizontal_end)},
    )


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def compute_lake_ice_snow_fraction(
    ice_snow: fa.CellField[wpfloat],
    ice_snow_fraction: fa.CellField[wpfloat],
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
) -> None:
    _compute_lake_ice_snow_fraction(
        ice_snow=ice_snow,
        out=ice_snow_fraction,
        domain={CellDim: (horizontal_start, horizontal_end)},
    )


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def set_constant_on_cells(
    field: fa.CellField[wpfloat],
    value: wpfloat,
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
) -> None:
    _set_constant_on_cells(
        value=value, out=field, domain={CellDim: (horizontal_start, horizontal_end)}
    )
