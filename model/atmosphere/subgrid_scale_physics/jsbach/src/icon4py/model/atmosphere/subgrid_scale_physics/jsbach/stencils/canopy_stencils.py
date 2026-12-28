# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
import gt4py.next as gtx
from gt4py.next import broadcast, cos, exp, log, maximum, minimum, where

from icon4py.model.common import field_type_aliases as fa
from icon4py.model.common.constants import PhysicsConstants
from icon4py.model.common.dimension import CellDim, KDim
from icon4py.model.common.math.vertical_operations import _accumulate_from_top
from icon4py.model.common.physics.thermodynamics.compute_moisture import _specific_humidity_on_cells
from icon4py.model.common.physics.thermodynamics.compute_pressure import _sat_pres_water_on_cells
from icon4py.model.common.type_alias import wpfloat


@gtx.scan_operator(  # type: ignore[call-overload]  # GT4Py misses type hint for tuples here
    axis=KDim, forward=True, init=(wpfloat("0.0"), wpfloat("0.0"), wpfloat("0.0"))
)
def _accumulate_in_root_zone(
    carry: tuple[wpfloat, wpfloat, wpfloat],
    available_water: wpfloat,
    max_available_water: wpfloat,
    soil_layer_thickness: wpfloat,
    root_depth: wpfloat,
) -> tuple[wpfloat, wpfloat, wpfloat]:
    """
    Accumulate the layer depth, and both water contents down to the root depth.

    Port of `get_amount_in_rootzone` in `mo_hydro_util.f90`.
    """
    layer_top, available_sum, max_available_sum = carry
    layer_bottom = layer_top + soil_layer_thickness
    if root_depth >= layer_bottom:
        available_sum = available_sum + available_water
        max_available_sum = max_available_sum + max_available_water
    elif root_depth > layer_top:
        available_sum = (
            available_sum + available_water * (root_depth - layer_top) / soil_layer_thickness
        )
        max_available_sum = (
            max_available_sum
            + max_available_water * (root_depth - layer_top) / soil_layer_thickness
        )
    return layer_bottom, available_sum, max_available_sum


@gtx.field_operator
def _compute_root_zone_water(
    soil_water: fa.CellKField[wpfloat],
    soil_ice: fa.CellKField[wpfloat],
    max_supercooled_water: fa.CellKField[wpfloat],
    field_capacity: fa.CellKField[wpfloat],
    soil_layer_thickness: fa.CellKField[wpfloat],
    root_depth: fa.CellField[wpfloat],
) -> tuple[fa.CellKField[wpfloat], fa.CellKField[wpfloat]]:
    """
    Accumulate the water that plants can use and its maximum, without ice and supercooled water.

    Both include the water below the wilting point.
    """
    available_water = maximum(
        soil_water - minimum(max_supercooled_water, soil_water), wpfloat("0.0")
    )
    max_available_water = maximum(
        field_capacity * soil_layer_thickness - (soil_ice + max_supercooled_water), wpfloat("0.0")
    )
    _, available_sum, max_available_sum = _accumulate_in_root_zone(
        available_water, max_available_water, soil_layer_thickness, root_depth
    )
    return available_sum, max_available_sum


@gtx.field_operator
def _compute_unstressed_canopy_conductance(
    leaf_area_index: fa.CellField[wpfloat],
    photosynthetically_active_down: fa.CellField[wpfloat],
) -> fa.CellField[wpfloat]:
    """Port of `get_canopy_cond_unstressed_simple` in `mo_hydro_process.f90`."""
    # Named as in ICON
    k = wpfloat("0.9")
    a = wpfloat("5000.0")  # [J/m^3]
    b = wpfloat("10.0")  # [W/m^2]
    c = wpfloat("100.0")  # [m/s]
    radiation = maximum(wpfloat("1.0e-10"), photosynthetically_active_down)
    d = (a + b * c) / (c * radiation)
    conductance = (
        log((d * exp(k * leaf_area_index) + wpfloat("1.0")) / (d + wpfloat("1.0")))
        * b
        / (d * radiation)
        - log((d + exp(-k * leaf_area_index)) / (d + wpfloat("1.0")))
    ) / (k * c)
    return where(leaf_area_index > PhysicsConstants.eps, conductance, PhysicsConstants.eps)


@gtx.field_operator
def _compute_water_stress_factor(
    available_water: fa.CellField[wpfloat],
    max_available_water: fa.CellField[wpfloat],
    critical_soil_water_fraction: wpfloat,
    wilting_soil_water_fraction: wpfloat,
) -> fa.CellField[wpfloat]:
    """Compute the factor, 0 at and below the wilting point and 1 without stress."""
    critical_water = max_available_water * critical_soil_water_fraction
    wilting_water = max_available_water * wilting_soil_water_fraction
    return where(
        critical_water - wilting_water > wpfloat("0.0"),
        maximum(
            wpfloat("0.0"),
            minimum(
                wpfloat("1.0"),
                (available_water - wilting_water) / (critical_water - wilting_water),
            ),
        ),
        wpfloat("0.0"),
    )


@gtx.field_operator
def _compute_canopy_conductance(
    leaf_area_index: fa.CellField[wpfloat],
    photosynthetically_active_down: fa.CellField[wpfloat],
    available_water: fa.CellField[wpfloat],
    max_available_water: fa.CellField[wpfloat],
    surface_temperature: fa.CellField[wpfloat],
    surface_pressure: fa.CellField[wpfloat],
    air_specific_humidity: fa.CellField[wpfloat],
    critical_soil_water_fraction: wpfloat,
    wilting_soil_water_fraction: wpfloat,
) -> fa.CellField[wpfloat]:
    saturation_humidity = _specific_humidity_on_cells(
        _sat_pres_water_on_cells(surface_temperature), surface_pressure
    )
    return where(
        air_specific_humidity > saturation_humidity,
        PhysicsConstants.eps,
        _compute_unstressed_canopy_conductance(leaf_area_index, photosynthetically_active_down)
        * _compute_water_stress_factor(
            available_water,
            max_available_water,
            critical_soil_water_fraction,
            wilting_soil_water_fraction,
        ),
    )


@gtx.field_operator
def _compute_soil_relative_humidity(
    soil_water: fa.CellField[wpfloat],
    residual_water: fa.CellField[wpfloat],
    porosity: fa.CellField[wpfloat],
    soil_layer_thickness: fa.CellField[wpfloat],
    pi: wpfloat,
) -> fa.CellField[wpfloat]:
    """Port of `relative_humidity_soil` in `mo_sse_process.f90`."""
    min_water = residual_water * soil_layer_thickness
    max_water = porosity * soil_layer_thickness
    moisture = minimum(soil_water, max_water)
    return where(
        moisture > wpfloat("0.0"),
        wpfloat("0.5")
        * (
            wpfloat("1.0")
            - cos(maximum(moisture - min_water, wpfloat("0.0")) / (max_water - min_water) * pi)
        ),
        wpfloat("0.0"),
    )


@gtx.field_operator
def _compute_vegetation_humidity_factors(
    snow_fraction: fa.CellField[wpfloat],
    wet_fraction: fa.CellField[wpfloat],
    available_water: fa.CellField[wpfloat],
    max_available_water: fa.CellField[wpfloat],
    canopy_conductance: fa.CellField[wpfloat],
    heat_drag_coefficient: fa.CellField[wpfloat],
    wind_speed: fa.CellField[wpfloat],
    wilting_soil_water_fraction: wpfloat,
) -> tuple[fa.CellField[wpfloat], fa.CellField[wpfloat]]:
    """Compute the factor of the surface, which is also that of the air, and its transpiration part."""
    transpires = available_water > wilting_soil_water_fraction * max_available_water
    resistance_ratio = wpfloat("1.0") + heat_drag_coefficient * maximum(
        wpfloat("1.0"), wind_speed
    ) / maximum(wpfloat("1.0e-20"), canopy_conductance)
    snow_free_fraction = wpfloat("1.0") - snow_fraction
    dry_fraction = wpfloat("1.0") - wet_fraction
    return (
        where(
            transpires,
            snow_fraction + snow_free_fraction * (wet_fraction + dry_fraction / resistance_ratio),
            snow_fraction + snow_free_fraction * wet_fraction,
        ),
        where(transpires, snow_free_fraction * dry_fraction / resistance_ratio, wpfloat("0.0")),
    )


@gtx.field_operator
def _compute_soil_humidity_factors(
    snow_fraction: fa.CellField[wpfloat],
    wet_fraction: fa.CellField[wpfloat],
    relative_humidity: fa.CellField[wpfloat],
    saturation_humidity: fa.CellField[wpfloat],
    air_specific_humidity: fa.CellField[wpfloat],
) -> tuple[fa.CellField[wpfloat], fa.CellField[wpfloat]]:
    """Compute the factors of the surface and of the air over bare soil."""
    evaporates = (saturation_humidity * relative_humidity > air_specific_humidity) & (
        relative_humidity > wpfloat("1.0e-10")
    )
    condenses = air_specific_humidity > saturation_humidity
    snow_free_fraction = wpfloat("1.0") - snow_fraction
    covered = snow_fraction + snow_free_fraction * wet_fraction
    evaporating = snow_fraction + snow_free_fraction * (
        wet_fraction + (wpfloat("1.0") - wet_fraction) * relative_humidity
    )
    return (
        where(condenses, wpfloat("1.0"), where(evaporates, evaporating, covered)),
        where(condenses | evaporates, wpfloat("1.0"), covered),
    )


@gtx.field_operator
def _compute_humidity_factors(
    vegetation_fraction: fa.CellField[wpfloat],
    snow_fraction: fa.CellField[wpfloat],
    wet_fraction: fa.CellField[wpfloat],
    available_water: fa.CellField[wpfloat],
    max_available_water: fa.CellField[wpfloat],
    canopy_conductance: fa.CellField[wpfloat],
    heat_drag_coefficient: fa.CellField[wpfloat],
    wind_speed: fa.CellField[wpfloat],
    top_soil_water: fa.CellField[wpfloat],
    top_residual_water: fa.CellField[wpfloat],
    top_porosity: fa.CellField[wpfloat],
    top_soil_layer_thickness: fa.CellField[wpfloat],
    saturation_humidity: fa.CellField[wpfloat],
    air_specific_humidity: fa.CellField[wpfloat],
    wilting_soil_water_fraction: wpfloat,
    pi: wpfloat,
) -> tuple[fa.CellField[wpfloat], fa.CellField[wpfloat], fa.CellField[wpfloat]]:
    vegetation_factor, transpiration_factor = _compute_vegetation_humidity_factors(
        snow_fraction,
        wet_fraction,
        available_water,
        max_available_water,
        canopy_conductance,
        heat_drag_coefficient,
        wind_speed,
        wilting_soil_water_fraction,
    )
    relative_humidity = _compute_soil_relative_humidity(
        top_soil_water, top_residual_water, top_porosity, top_soil_layer_thickness, pi
    )
    soil_surface_factor, soil_air_factor = _compute_soil_humidity_factors(
        snow_fraction, wet_fraction, relative_humidity, saturation_humidity, air_specific_humidity
    )
    bare_fraction = wpfloat("1.0") - vegetation_fraction
    return (
        vegetation_fraction * vegetation_factor + bare_fraction * soil_air_factor,
        vegetation_fraction * vegetation_factor + bare_fraction * soil_surface_factor,
        vegetation_fraction * transpiration_factor,
    )


@gtx.field_operator
def _set_glacier_humidity_factors() -> tuple[fa.CellField[wpfloat], fa.CellField[wpfloat]]:
    return broadcast(wpfloat("1.0"), (CellDim,)), broadcast(wpfloat("1.0"), (CellDim,))


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def compute_root_depth(
    root_layer_thickness: fa.CellKField[wpfloat],
    root_depth: fa.CellKField[wpfloat],
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
    vertical_start: gtx.int32,
    vertical_end: gtx.int32,
) -> None:
    """The last layer of the output has the depth, on the full column."""
    _accumulate_from_top(
        root_layer_thickness,
        out=root_depth,
        domain={
            CellDim: (horizontal_start, horizontal_end),
            KDim: (vertical_start, vertical_end),
        },
    )


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def compute_root_zone_water(
    soil_water: fa.CellKField[wpfloat],
    soil_ice: fa.CellKField[wpfloat],
    max_supercooled_water: fa.CellKField[wpfloat],
    field_capacity: fa.CellKField[wpfloat],
    soil_layer_thickness: fa.CellKField[wpfloat],
    root_depth: fa.CellField[wpfloat],
    available_water: fa.CellKField[wpfloat],
    max_available_water: fa.CellKField[wpfloat],
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
    vertical_start: gtx.int32,
    vertical_end: gtx.int32,
) -> None:
    """The last layer of the outputs has the content of the root zone, on the full column."""
    _compute_root_zone_water(
        soil_water=soil_water,
        soil_ice=soil_ice,
        max_supercooled_water=max_supercooled_water,
        field_capacity=field_capacity,
        soil_layer_thickness=soil_layer_thickness,
        root_depth=root_depth,
        out=(available_water, max_available_water),
        domain={
            CellDim: (horizontal_start, horizontal_end),
            KDim: (vertical_start, vertical_end),
        },
    )


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def compute_canopy_conductance(
    leaf_area_index: fa.CellField[wpfloat],
    photosynthetically_active_down: fa.CellField[wpfloat],
    available_water: fa.CellField[wpfloat],
    max_available_water: fa.CellField[wpfloat],
    surface_temperature: fa.CellField[wpfloat],
    surface_pressure: fa.CellField[wpfloat],
    air_specific_humidity: fa.CellField[wpfloat],
    critical_soil_water_fraction: wpfloat,
    wilting_soil_water_fraction: wpfloat,
    canopy_conductance: fa.CellField[wpfloat],
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
) -> None:
    _compute_canopy_conductance(
        leaf_area_index=leaf_area_index,
        photosynthetically_active_down=photosynthetically_active_down,
        available_water=available_water,
        max_available_water=max_available_water,
        surface_temperature=surface_temperature,
        surface_pressure=surface_pressure,
        air_specific_humidity=air_specific_humidity,
        critical_soil_water_fraction=critical_soil_water_fraction,
        wilting_soil_water_fraction=wilting_soil_water_fraction,
        out=canopy_conductance,
        domain={CellDim: (horizontal_start, horizontal_end)},
    )


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def compute_humidity_factors(
    vegetation_fraction: fa.CellField[wpfloat],
    snow_fraction: fa.CellField[wpfloat],
    wet_fraction: fa.CellField[wpfloat],
    available_water: fa.CellField[wpfloat],
    max_available_water: fa.CellField[wpfloat],
    canopy_conductance: fa.CellField[wpfloat],
    heat_drag_coefficient: fa.CellField[wpfloat],
    wind_speed: fa.CellField[wpfloat],
    top_soil_water: fa.CellField[wpfloat],
    top_residual_water: fa.CellField[wpfloat],
    top_porosity: fa.CellField[wpfloat],
    top_soil_layer_thickness: fa.CellField[wpfloat],
    saturation_humidity: fa.CellField[wpfloat],
    air_specific_humidity: fa.CellField[wpfloat],
    wilting_soil_water_fraction: wpfloat,
    pi: wpfloat,
    air_humidity_factor: fa.CellField[wpfloat],
    surface_humidity_factor: fa.CellField[wpfloat],
    transpiration_humidity_factor: fa.CellField[wpfloat],
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
) -> None:
    _compute_humidity_factors(
        vegetation_fraction=vegetation_fraction,
        snow_fraction=snow_fraction,
        wet_fraction=wet_fraction,
        available_water=available_water,
        max_available_water=max_available_water,
        canopy_conductance=canopy_conductance,
        heat_drag_coefficient=heat_drag_coefficient,
        wind_speed=wind_speed,
        top_soil_water=top_soil_water,
        top_residual_water=top_residual_water,
        top_porosity=top_porosity,
        top_soil_layer_thickness=top_soil_layer_thickness,
        saturation_humidity=saturation_humidity,
        air_specific_humidity=air_specific_humidity,
        wilting_soil_water_fraction=wilting_soil_water_fraction,
        pi=pi,
        out=(air_humidity_factor, surface_humidity_factor, transpiration_humidity_factor),
        domain={CellDim: (horizontal_start, horizontal_end)},
    )


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def set_glacier_humidity_factors(
    air_humidity_factor: fa.CellField[wpfloat],
    surface_humidity_factor: fa.CellField[wpfloat],
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
) -> None:
    _set_glacier_humidity_factors(
        out=(air_humidity_factor, surface_humidity_factor),
        domain={CellDim: (horizontal_start, horizontal_end)},
    )
