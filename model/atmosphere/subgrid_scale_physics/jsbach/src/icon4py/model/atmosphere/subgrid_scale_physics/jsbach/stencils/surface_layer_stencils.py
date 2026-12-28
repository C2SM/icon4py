# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
import gt4py.next as gtx
from gt4py.next import exp, log, minimum, power, sqrt, where

from icon4py.model.common import field_type_aliases as fa
from icon4py.model.common.constants import PhysicsConstants
from icon4py.model.common.dimension import CellDim
from icon4py.model.common.physics.thermodynamics.compute_moisture import _specific_humidity_on_cells
from icon4py.model.common.physics.thermodynamics.compute_pressure import (
    _sat_pres_ice_on_cells,
    _sat_pres_water_on_cells,
)
from icon4py.model.common.type_alias import wpfloat


@gtx.field_operator
def _compute_land_roughness_lengths(
    snow_free_roughness_length: fa.CellField[wpfloat],
    ground_snow_fraction: fa.CellField[wpfloat],
    roughness_length_snow: wpfloat,
    blending_height: wpfloat,
    roughness_ratio_momentum_to_heat: wpfloat,
) -> tuple[fa.CellField[wpfloat], fa.CellField[wpfloat]]:
    """Only the length for heat depends on the snow."""
    drag = (wpfloat("1.0") - ground_snow_fraction) / log(
        blending_height / minimum(wpfloat("1.0"), snow_free_roughness_length)
    ) ** 2 + ground_snow_fraction / log(blending_height / roughness_length_snow) ** 2
    return (
        snow_free_roughness_length,
        blending_height * exp(-wpfloat("1.0") / sqrt(drag)) / roughness_ratio_momentum_to_heat,
    )


@gtx.field_operator
def _compute_lake_roughness_length(
    ice_fraction: fa.CellField[wpfloat],
    roughness_length_snow: wpfloat,
    roughness_length_water: wpfloat,
    blending_height: wpfloat,
) -> fa.CellField[wpfloat]:
    drag = (
        ice_fraction / log(blending_height / roughness_length_snow) ** 2
        + (wpfloat("1.0") - ice_fraction) / log(blending_height / roughness_length_water) ** 2
    )
    return blending_height * exp(-wpfloat("1.0") / sqrt(drag))


@gtx.field_operator
def _compute_potential_temperatures(
    air_temperature: fa.CellField[wpfloat],
    air_pressure: fa.CellField[wpfloat],
    surface_temperature: fa.CellField[wpfloat],
    surface_pressure: fa.CellField[wpfloat],
) -> tuple[fa.CellField[wpfloat], fa.CellField[wpfloat]]:
    return (
        air_temperature * power(PhysicsConstants.p0ref / air_pressure, PhysicsConstants.rd_o_cpd),
        surface_temperature
        * power(PhysicsConstants.p0ref / surface_pressure, PhysicsConstants.rd_o_cpd),
    )


@gtx.field_operator
def _compute_land_saturation_humidity(
    surface_temperature: fa.CellField[wpfloat],
    surface_pressure: fa.CellField[wpfloat],
) -> fa.CellField[wpfloat]:
    """Over water, also below freezing, as in ICON."""
    return _specific_humidity_on_cells(
        _sat_pres_water_on_cells(surface_temperature), surface_pressure
    )


@gtx.field_operator
def _compute_lake_saturation_humidity(
    surface_temperature: fa.CellField[wpfloat],
    surface_pressure: fa.CellField[wpfloat],
    ice_fraction: fa.CellField[wpfloat],
) -> fa.CellField[wpfloat]:
    over_water = _specific_humidity_on_cells(
        _sat_pres_water_on_cells(surface_temperature), surface_pressure
    )
    over_ice = _specific_humidity_on_cells(
        _sat_pres_ice_on_cells(surface_temperature), surface_pressure
    )
    return (wpfloat("1.0") - ice_fraction) * over_water + ice_fraction * over_ice


@gtx.field_operator
def _compute_exchange_on_tile(
    momentum_drag_coefficient: fa.CellField[wpfloat],
    heat_drag_coefficient: fa.CellField[wpfloat],
    wind_speed: fa.CellField[wpfloat],
    surface_air_density: fa.CellField[wpfloat],
    tile_fraction: fa.CellField[wpfloat],
) -> tuple[fa.CellField[wpfloat], fa.CellField[wpfloat], fa.CellField[wpfloat]]:
    """Set the coefficients to zero where the tile is empty and compute the conductance."""
    has_tile = tile_fraction > wpfloat("0.0")
    tile_heat_drag_coefficient = where(has_tile, heat_drag_coefficient, wpfloat("0.0"))
    return (
        where(has_tile, momentum_drag_coefficient, wpfloat("0.0")),
        tile_heat_drag_coefficient,
        wind_speed * surface_air_density * tile_heat_drag_coefficient,
    )


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def compute_land_roughness_lengths(
    snow_free_roughness_length: fa.CellField[wpfloat],
    ground_snow_fraction: fa.CellField[wpfloat],
    roughness_length_snow: wpfloat,
    blending_height: wpfloat,
    roughness_ratio_momentum_to_heat: wpfloat,
    momentum_roughness_length: fa.CellField[wpfloat],
    heat_roughness_length: fa.CellField[wpfloat],
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
) -> None:
    _compute_land_roughness_lengths(
        snow_free_roughness_length=snow_free_roughness_length,
        ground_snow_fraction=ground_snow_fraction,
        roughness_length_snow=roughness_length_snow,
        blending_height=blending_height,
        roughness_ratio_momentum_to_heat=roughness_ratio_momentum_to_heat,
        out=(momentum_roughness_length, heat_roughness_length),
        domain={CellDim: (horizontal_start, horizontal_end)},
    )


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def compute_lake_roughness_length(
    ice_fraction: fa.CellField[wpfloat],
    roughness_length_snow: wpfloat,
    roughness_length_water: wpfloat,
    blending_height: wpfloat,
    roughness_length: fa.CellField[wpfloat],
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
) -> None:
    _compute_lake_roughness_length(
        ice_fraction=ice_fraction,
        roughness_length_snow=roughness_length_snow,
        roughness_length_water=roughness_length_water,
        blending_height=blending_height,
        out=roughness_length,
        domain={CellDim: (horizontal_start, horizontal_end)},
    )


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def compute_potential_temperatures(
    air_temperature: fa.CellField[wpfloat],
    air_pressure: fa.CellField[wpfloat],
    surface_temperature: fa.CellField[wpfloat],
    surface_pressure: fa.CellField[wpfloat],
    air_potential_temperature: fa.CellField[wpfloat],
    surface_potential_temperature: fa.CellField[wpfloat],
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
) -> None:
    _compute_potential_temperatures(
        air_temperature=air_temperature,
        air_pressure=air_pressure,
        surface_temperature=surface_temperature,
        surface_pressure=surface_pressure,
        out=(air_potential_temperature, surface_potential_temperature),
        domain={CellDim: (horizontal_start, horizontal_end)},
    )


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def compute_land_saturation_humidity(
    surface_temperature: fa.CellField[wpfloat],
    surface_pressure: fa.CellField[wpfloat],
    saturation_humidity: fa.CellField[wpfloat],
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
) -> None:
    _compute_land_saturation_humidity(
        surface_temperature=surface_temperature,
        surface_pressure=surface_pressure,
        out=saturation_humidity,
        domain={CellDim: (horizontal_start, horizontal_end)},
    )


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def compute_lake_saturation_humidity(
    surface_temperature: fa.CellField[wpfloat],
    surface_pressure: fa.CellField[wpfloat],
    ice_fraction: fa.CellField[wpfloat],
    saturation_humidity: fa.CellField[wpfloat],
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
) -> None:
    _compute_lake_saturation_humidity(
        surface_temperature=surface_temperature,
        surface_pressure=surface_pressure,
        ice_fraction=ice_fraction,
        out=saturation_humidity,
        domain={CellDim: (horizontal_start, horizontal_end)},
    )


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def compute_exchange_on_tile(
    momentum_drag_coefficient: fa.CellField[wpfloat],
    heat_drag_coefficient: fa.CellField[wpfloat],
    wind_speed: fa.CellField[wpfloat],
    surface_air_density: fa.CellField[wpfloat],
    tile_fraction: fa.CellField[wpfloat],
    tile_momentum_drag_coefficient: fa.CellField[wpfloat],
    tile_heat_drag_coefficient: fa.CellField[wpfloat],
    heat_conductance: fa.CellField[wpfloat],
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
) -> None:
    _compute_exchange_on_tile(
        momentum_drag_coefficient=momentum_drag_coefficient,
        heat_drag_coefficient=heat_drag_coefficient,
        wind_speed=wind_speed,
        surface_air_density=surface_air_density,
        tile_fraction=tile_fraction,
        out=(tile_momentum_drag_coefficient, tile_heat_drag_coefficient, heat_conductance),
        domain={CellDim: (horizontal_start, horizontal_end)},
    )
