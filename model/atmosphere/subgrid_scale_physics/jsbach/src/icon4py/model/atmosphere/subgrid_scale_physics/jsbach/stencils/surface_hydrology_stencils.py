# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""
The water on the surface: snow, skin water, infiltration and runoff.

Port of `calc_surface_hydrology_land`, `calc_surface_hydrology_glacier` and `arno_scheme` in
`mo_hydro_process.f90`. Amounts of water and snow are in m of liquid water, fluxes in
kg/(m^2 s) and positive downwards.
"""

import enum

import gt4py.next as gtx
from gt4py.next import exp, maximum, minimum, where

from icon4py.model.common import field_type_aliases as fa, type_alias as ta
from icon4py.model.common.constants import PhysicsConstants
from icon4py.model.common.dimension import CellDim, KDim
from icon4py.model.common.math.vertical_operations import _accumulate_from_top
from icon4py.model.common.type_alias import wpfloat


class SurfaceHydrologyConstants(ta.wpfloat, enum.Enum):
    """Parameters of `mo_hydro_constants.f90` and of the routines there, not configurable."""

    #: Part of rain and snow that the leaves can catch
    interception_efficiency = ta.wpfloat(0.25)
    #: Snow starts to melt off the leaves above this air temperature [K]
    canopy_melt_temperature = PhysicsConstants.tmelt - ta.wpfloat(3.0)
    #: [K s]
    canopy_melt_scale = ta.wpfloat(1.87e5)
    #: [m]
    canopy_unloading_scale = ta.wpfloat(1.56e5)
    #: Thinner snow counts as fresh [m]
    min_snow_thickness = ta.wpfloat(0.02)
    #: Density of fresh snow [kg/m^3]
    min_snow_density = ta.wpfloat(50.0)
    #: [kg/m^3]
    max_snow_density = ta.wpfloat(400.0)
    #: Largest density of snow at `cold_snow_temperature` [kg/m^3]
    max_cold_snow_density = ta.wpfloat(200.0)
    #: [K]
    cold_snow_temperature = ta.wpfloat(258.15)
    #: [1/d]
    aging_rate_cold_snow = ta.wpfloat(0.125)
    #: [1/d]
    aging_rate_melting_snow = ta.wpfloat(0.4)
    #: Relative water content of the root zone below which there is no runoff
    min_saturation_for_runoff = ta.wpfloat(0.05)


@gtx.field_operator
def _convert_flux_to_amount(flux: fa.CellField[wpfloat], dtime: wpfloat) -> fa.CellField[wpfloat]:
    return flux * dtime / PhysicsConstants.water_density


@gtx.field_operator
def _convert_amount_to_flux(amount: fa.CellField[wpfloat], dtime: wpfloat) -> fa.CellField[wpfloat]:
    return amount * PhysicsConstants.water_density / dtime


@gtx.scan_operator(
    axis=KDim,
    forward=True,
    init=(  # type: ignore[call-overload] # GT4Py misses type hint for tuples here
        wpfloat("0.0"),
        wpfloat("0.0"),
        True,
    ),
)
def _scan_snow_layers(
    state: tuple[wpfloat, wpfloat, bool], temperature: wpfloat, layer_thickness: wpfloat
) -> tuple[wpfloat, wpfloat, bool]:
    """Carry the temperature of the uppermost layer and add up the weighted temperatures."""
    top_temperature, weighted_temperature, is_top = state
    return (
        temperature if is_top else top_temperature,
        weighted_temperature + temperature * layer_thickness
        if layer_thickness > PhysicsConstants.eps
        else weighted_temperature,
        False,
    )


@gtx.field_operator
def _compute_mean_snow_temperature(
    snow_temperature: fa.CellKField[wpfloat], snow_layer_thickness: fa.CellKField[wpfloat]
) -> fa.CellKField[wpfloat]:
    """Snow fills the layers from the lowest one. Without snow this is the surface temperature."""
    top_temperature, weighted_temperature, _ = _scan_snow_layers(
        snow_temperature, snow_layer_thickness
    )
    return where(
        snow_layer_thickness > PhysicsConstants.eps, wpfloat("0.0"), top_temperature
    ) + weighted_temperature / maximum(
        PhysicsConstants.eps, _accumulate_from_top(snow_layer_thickness)
    )


@gtx.field_operator
def _compute_root_zone_water(
    soil_water: fa.CellKField[wpfloat],
    soil_ice: fa.CellKField[wpfloat],
    porosity: fa.CellKField[wpfloat],
    soil_layer_thickness: fa.CellKField[wpfloat],
    root_layer_thickness: fa.CellKField[wpfloat],
) -> tuple[fa.CellKField[wpfloat], fa.CellKField[wpfloat]]:
    """Return the water and ice in the root zone, and the most that fits into it."""
    water_in_layer = where(
        porosity * soil_layer_thickness > wpfloat("0.0"),
        (soil_water + soil_ice) * (root_layer_thickness / soil_layer_thickness),
        wpfloat("0.0"),
    )
    return (
        _accumulate_from_top(water_in_layer),
        _accumulate_from_top(porosity * root_layer_thickness),
    )


@gtx.field_operator
def _compute_column_means_and_sums(
    snow_temperature: fa.CellKField[wpfloat],
    snow_layer_thickness: fa.CellKField[wpfloat],
    soil_water: fa.CellKField[wpfloat],
    soil_ice: fa.CellKField[wpfloat],
    porosity: fa.CellKField[wpfloat],
    soil_layer_thickness: fa.CellKField[wpfloat],
    root_layer_thickness: fa.CellKField[wpfloat],
) -> tuple[fa.CellKField[wpfloat], fa.CellKField[wpfloat], fa.CellKField[wpfloat]]:
    """Each level holds the values of the column down to it, the lowest those of the whole column."""
    root_zone_water, root_zone_capacity = _compute_root_zone_water(
        soil_water, soil_ice, porosity, soil_layer_thickness, root_layer_thickness
    )
    return (
        _compute_mean_snow_temperature(snow_temperature, snow_layer_thickness),
        root_zone_water,
        root_zone_capacity,
    )


@gtx.field_operator
def _compute_canopy_capacity(
    leaf_area_index: fa.CellField[wpfloat],
    max_vegetation_fraction: fa.CellField[wpfloat],
    max_skin_water: wpfloat,
) -> fa.CellField[wpfloat]:
    return max_skin_water * leaf_area_index * max_vegetation_fraction


@gtx.field_operator
def _compute_canopy_snow(
    canopy_snow: fa.CellField[wpfloat],
    snowfall: fa.CellField[wpfloat],
    snow_evaporation: fa.CellField[wpfloat],
    canopy_capacity: fa.CellField[wpfloat],
    air_temperature: fa.CellField[wpfloat],
    wind_speed_10m: fa.CellField[wpfloat],
    dtime: wpfloat,
) -> tuple[
    fa.CellField[wpfloat], fa.CellField[wpfloat], fa.CellField[wpfloat], fa.CellField[wpfloat]
]:
    """Return the new canopy snow, its melt, and the snowfall and evaporation of the ground."""
    intercepted = minimum(
        snowfall * SurfaceHydrologyConstants.interception_efficiency,
        maximum(canopy_capacity - canopy_snow, wpfloat("0.0")),
    )
    filled = minimum(
        maximum(wpfloat("0.0"), canopy_snow + intercepted + snow_evaporation), canopy_capacity
    )
    ground_evaporation = snow_evaporation - (filled - canopy_snow - intercepted)

    melt_exponent = (
        maximum(wpfloat("0.0"), air_temperature - SurfaceHydrologyConstants.canopy_melt_temperature)
        / SurfaceHydrologyConstants.canopy_melt_scale
        * dtime
    )
    melt = filled * (wpfloat("1.0") - exp(-melt_exponent))
    after_melt = filled - melt

    wind_exponent = wind_speed_10m / SurfaceHydrologyConstants.canopy_unloading_scale * dtime
    unloaded = after_melt * (wpfloat("1.0") - exp(-wind_exponent))
    return (after_melt - unloaded, melt, snowfall - intercepted + unloaded, ground_evaporation)


@gtx.field_operator
def _compute_snow(
    canopy_snow: fa.CellField[wpfloat],
    ground_snow: fa.CellField[wpfloat],
    snow: fa.CellField[wpfloat],
    snow_fraction: fa.CellField[wpfloat],
    potential_evaporation: fa.CellField[wpfloat],
    phase_change_heat: fa.CellField[wpfloat],
    leaf_area_index: fa.CellField[wpfloat],
    max_vegetation_fraction: fa.CellField[wpfloat],
    air_temperature: fa.CellField[wpfloat],
    wind_speed_10m: fa.CellField[wpfloat],
    max_skin_water: wpfloat,
    dtime: wpfloat,
) -> tuple[
    fa.CellField[wpfloat],
    fa.CellField[wpfloat],
    fa.CellField[wpfloat],
    fa.CellField[wpfloat],
    fa.CellField[wpfloat],
    fa.CellField[wpfloat],
    fa.CellField[wpfloat],
]:
    new_canopy_snow, canopy_melt, ground_snowfall, ground_evaporation = _compute_canopy_snow(
        canopy_snow=canopy_snow,
        snowfall=_convert_flux_to_amount(snow, dtime),
        snow_evaporation=_convert_flux_to_amount(snow_fraction * potential_evaporation, dtime),
        canopy_capacity=_compute_canopy_capacity(
            leaf_area_index, max_vegetation_fraction, max_skin_water
        ),
        air_temperature=air_temperature,
        wind_speed_10m=wind_speed_10m,
        dtime=dtime,
    )
    # The soil has to evaporate what is missing where this is negative
    unlimited_ground_snow = ground_snow + ground_snowfall + ground_evaporation
    before_melt = maximum(unlimited_ground_snow, wpfloat("0.0"))
    # `phase_change_heat` is negative for melting
    melt_heat_per_depth = PhysicsConstants.water_density * PhysicsConstants.lh_fusion
    ground_melt = maximum(
        minimum(-phase_change_heat / melt_heat_per_depth, before_melt), wpfloat("0.0")
    )
    return (
        new_canopy_snow,
        before_melt - ground_melt,
        canopy_melt,
        ground_melt,
        minimum(unlimited_ground_snow, wpfloat("0.0")),
        canopy_melt * PhysicsConstants.water_density * PhysicsConstants.lh_fusion / dtime,
        -phase_change_heat
        - ground_melt * PhysicsConstants.water_density * PhysicsConstants.lh_fusion,
    )


@gtx.field_operator
def _compute_skin_water(
    skin_water: fa.CellField[wpfloat],
    canopy_melt: fa.CellField[wpfloat],
    ground_melt: fa.CellField[wpfloat],
    snow_deficit: fa.CellField[wpfloat],
    rain: fa.CellField[wpfloat],
    snow_fraction: fa.CellField[wpfloat],
    skin_water_fraction: fa.CellField[wpfloat],
    evapotranspiration: fa.CellField[wpfloat],
    potential_evaporation: fa.CellField[wpfloat],
    transpiration: fa.CellField[wpfloat],
    leaf_area_index: fa.CellField[wpfloat],
    max_vegetation_fraction: fa.CellField[wpfloat],
    max_skin_water: wpfloat,
    dtime: wpfloat,
) -> tuple[
    fa.CellField[wpfloat], fa.CellField[wpfloat], fa.CellField[wpfloat], fa.CellField[wpfloat]
]:
    """Return the new skin water, the water for the soil, its evaporation and the deficit."""
    capacity = max_skin_water + _compute_canopy_capacity(
        leaf_area_index, max_vegetation_fraction, max_skin_water
    )
    with_melt = skin_water + canopy_melt
    after_melt = minimum(capacity, with_melt)

    rainfall = _convert_flux_to_amount(rain, dtime)
    intercepted = minimum(
        rainfall * SurfaceHydrologyConstants.interception_efficiency,
        maximum(capacity - after_melt, wpfloat("0.0")),
    )
    potential_skin_evaporation = _convert_flux_to_amount(
        (wpfloat("1.0") - snow_fraction) * skin_water_fraction * potential_evaporation, dtime
    )
    new_skin_water = minimum(
        capacity,
        maximum(wpfloat("0.0"), after_melt + intercepted + potential_skin_evaporation),
    )
    skin_evaporation = new_skin_water - (after_melt + intercepted)

    # Of the soil and through the leaves, with what snow and skin water could not cover
    soil_evapotranspiration = (
        _convert_flux_to_amount(evapotranspiration, dtime)
        - _convert_flux_to_amount(snow_fraction * potential_evaporation, dtime)
        + snow_deficit
        - skin_evaporation
    )
    transpired = _convert_flux_to_amount(transpiration, dtime)
    water_to_soil = (
        ground_melt
        + maximum(wpfloat("0.0"), with_melt - capacity)
        + maximum(rainfall - intercepted, wpfloat("0.0"))
        # Dew
        + maximum(soil_evapotranspiration - transpired, wpfloat("0.0"))
        + maximum(transpired, wpfloat("0.0"))
    )
    evaporation_deficit = snow_deficit + where(
        potential_skin_evaporation < wpfloat("0.0"),
        potential_skin_evaporation - skin_evaporation,
        wpfloat("0.0"),
    )
    return (
        new_skin_water,
        water_to_soil,
        _convert_amount_to_flux(soil_evapotranspiration, dtime),
        evaporation_deficit,
    )


@gtx.field_operator
def _compute_snow_density(
    snow_density: fa.CellField[wpfloat],
    ground_snow: fa.CellField[wpfloat],
    new_ground_snow: fa.CellField[wpfloat],
    mean_snow_temperature: fa.CellField[wpfloat],
    dtime: wpfloat,
) -> fa.CellField[wpfloat]:
    """Compaction of the old snow after Heise et al. (2006), mixed with the fresh snow."""
    # 0 at `cold_snow_temperature`, 1 at the melting point
    relative_temperature = (
        minimum(PhysicsConstants.tmelt, mean_snow_temperature)
        - SurfaceHydrologyConstants.cold_snow_temperature
    ) / (PhysicsConstants.tmelt - SurfaceHydrologyConstants.cold_snow_temperature)
    aging_rate = minimum(
        maximum(
            wpfloat("0.05"),
            SurfaceHydrologyConstants.aging_rate_cold_snow
            + (
                SurfaceHydrologyConstants.aging_rate_melting_snow
                - SurfaceHydrologyConstants.aging_rate_cold_snow
            )
            * relative_temperature,
        ),
        SurfaceHydrologyConstants.aging_rate_melting_snow,
    )
    final_density = SurfaceHydrologyConstants.max_cold_snow_density + maximum(
        wpfloat("-0.25"), relative_temperature
    ) * (
        SurfaceHydrologyConstants.max_snow_density - SurfaceHydrologyConstants.max_cold_snow_density
    )
    compacted_density = maximum(
        snow_density,
        final_density
        + (snow_density - final_density) * exp(-aging_rate * dtime / wpfloat("86400.0")),
    )
    old_snow_density = where(
        ground_snow * PhysicsConstants.water_density / snow_density
        > SurfaceHydrologyConstants.min_snow_thickness,
        compacted_density,
        SurfaceHydrologyConstants.min_snow_density,
    )
    return where(
        (new_ground_snow > ground_snow)
        & (old_snow_density > SurfaceHydrologyConstants.min_snow_density),
        (
            old_snow_density * ground_snow
            + SurfaceHydrologyConstants.min_snow_density * (new_ground_snow - ground_snow)
        )
        / new_ground_snow,
        old_snow_density,
    )


@gtx.field_operator
def _compute_runoff_and_infiltration(
    water_to_soil: fa.CellField[wpfloat],
    root_zone_water: fa.CellField[wpfloat],
    root_zone_capacity: fa.CellField[wpfloat],
    steepness: fa.CellField[wpfloat],
) -> tuple[fa.CellField[wpfloat], fa.CellField[wpfloat]]:
    """Port of `arno_scheme` (Todini, 1996)."""
    shape = wpfloat("1.0") + steepness
    saturation = minimum(wpfloat("1.0"), root_zone_water / root_zone_capacity)
    unsaturated = maximum(
        wpfloat("0.0"),
        (wpfloat("1.0") - saturation) ** (wpfloat("1.0") / shape)
        - water_to_soil / (root_zone_capacity * shape),
    )
    excess = (
        water_to_soil
        - (root_zone_capacity - root_zone_water)
        + root_zone_capacity * unsaturated**shape
    )
    runoff = where(
        (water_to_soil > wpfloat("0.0"))
        & (
            root_zone_water
            > SurfaceHydrologyConstants.min_saturation_for_runoff * root_zone_capacity
        ),
        maximum(minimum(excess, water_to_soil), wpfloat("0.0")),
        wpfloat("0.0"),
    )
    return runoff, water_to_soil - runoff


@gtx.field_operator
def _compute_surface_water(
    skin_water: fa.CellField[wpfloat],
    canopy_melt: fa.CellField[wpfloat],
    ground_melt: fa.CellField[wpfloat],
    snow_deficit: fa.CellField[wpfloat],
    rain: fa.CellField[wpfloat],
    snow_fraction: fa.CellField[wpfloat],
    skin_water_fraction: fa.CellField[wpfloat],
    evapotranspiration: fa.CellField[wpfloat],
    potential_evaporation: fa.CellField[wpfloat],
    transpiration: fa.CellField[wpfloat],
    leaf_area_index: fa.CellField[wpfloat],
    max_vegetation_fraction: fa.CellField[wpfloat],
    root_zone_water: fa.CellField[wpfloat],
    root_zone_capacity: fa.CellField[wpfloat],
    steepness: fa.CellField[wpfloat],
    max_skin_water: wpfloat,
    dtime: wpfloat,
) -> tuple[
    fa.CellField[wpfloat],
    fa.CellField[wpfloat],
    fa.CellField[wpfloat],
    fa.CellField[wpfloat],
    fa.CellField[wpfloat],
]:
    new_skin_water, water_to_soil, soil_evaporation, evaporation_deficit = _compute_skin_water(
        skin_water=skin_water,
        canopy_melt=canopy_melt,
        ground_melt=ground_melt,
        snow_deficit=snow_deficit,
        rain=rain,
        snow_fraction=snow_fraction,
        skin_water_fraction=skin_water_fraction,
        evapotranspiration=evapotranspiration,
        potential_evaporation=potential_evaporation,
        transpiration=transpiration,
        leaf_area_index=leaf_area_index,
        max_vegetation_fraction=max_vegetation_fraction,
        max_skin_water=max_skin_water,
        dtime=dtime,
    )
    runoff, infiltration = _compute_runoff_and_infiltration(
        water_to_soil, root_zone_water, root_zone_capacity, steepness
    )
    return new_skin_water, runoff, infiltration, soil_evaporation, evaporation_deficit


@gtx.field_operator
def _compute_runoff_without_soil(
    rain: fa.CellField[wpfloat],
    snow: fa.CellField[wpfloat],
    evapotranspiration: fa.CellField[wpfloat],
) -> fa.CellField[wpfloat]:
    return rain + snow + evapotranspiration


@gtx.field_operator
def _compute_glacier_water(
    glacier_water: fa.CellField[wpfloat],
    snow: fa.CellField[wpfloat],
    potential_evaporation: fa.CellField[wpfloat],
    phase_change_heat: fa.CellField[wpfloat],
    dtime: wpfloat,
) -> fa.CellField[wpfloat]:
    # `phase_change_heat` is negative for melting
    melt = maximum(
        -phase_change_heat / (PhysicsConstants.water_density * PhysicsConstants.lh_fusion),
        wpfloat("0.0"),
    )
    return (
        glacier_water
        + _convert_flux_to_amount(snow, dtime)
        + _convert_flux_to_amount(potential_evaporation, dtime)
        - melt
    )


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def compute_column_means_and_sums(
    snow_temperature: fa.CellKField[wpfloat],
    snow_layer_thickness: fa.CellKField[wpfloat],
    soil_water: fa.CellKField[wpfloat],
    soil_ice: fa.CellKField[wpfloat],
    porosity: fa.CellKField[wpfloat],
    soil_layer_thickness: fa.CellKField[wpfloat],
    root_layer_thickness: fa.CellKField[wpfloat],
    mean_snow_temperature: fa.CellKField[wpfloat],
    root_zone_water: fa.CellKField[wpfloat],
    root_zone_capacity: fa.CellKField[wpfloat],
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
    vertical_start: gtx.int32,
    vertical_end: gtx.int32,
) -> None:
    _compute_column_means_and_sums(
        snow_temperature=snow_temperature,
        snow_layer_thickness=snow_layer_thickness,
        soil_water=soil_water,
        soil_ice=soil_ice,
        porosity=porosity,
        soil_layer_thickness=soil_layer_thickness,
        root_layer_thickness=root_layer_thickness,
        out=(mean_snow_temperature, root_zone_water, root_zone_capacity),
        domain={
            CellDim: (horizontal_start, horizontal_end),
            KDim: (vertical_start, vertical_end),
        },
    )


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def compute_snow(
    canopy_snow: fa.CellField[wpfloat],
    ground_snow: fa.CellField[wpfloat],
    snow: fa.CellField[wpfloat],
    snow_fraction: fa.CellField[wpfloat],
    potential_evaporation: fa.CellField[wpfloat],
    phase_change_heat: fa.CellField[wpfloat],
    leaf_area_index: fa.CellField[wpfloat],
    max_vegetation_fraction: fa.CellField[wpfloat],
    air_temperature: fa.CellField[wpfloat],
    wind_speed_10m: fa.CellField[wpfloat],
    max_skin_water: wpfloat,
    dtime: wpfloat,
    new_canopy_snow: fa.CellField[wpfloat],
    new_ground_snow: fa.CellField[wpfloat],
    canopy_melt: fa.CellField[wpfloat],
    ground_melt: fa.CellField[wpfloat],
    snow_deficit: fa.CellField[wpfloat],
    canopy_snow_melt_heat: fa.CellField[wpfloat],
    residual_phase_change_heat: fa.CellField[wpfloat],
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
) -> None:
    _compute_snow(
        canopy_snow=canopy_snow,
        ground_snow=ground_snow,
        snow=snow,
        snow_fraction=snow_fraction,
        potential_evaporation=potential_evaporation,
        phase_change_heat=phase_change_heat,
        leaf_area_index=leaf_area_index,
        max_vegetation_fraction=max_vegetation_fraction,
        air_temperature=air_temperature,
        wind_speed_10m=wind_speed_10m,
        max_skin_water=max_skin_water,
        dtime=dtime,
        out=(
            new_canopy_snow,
            new_ground_snow,
            canopy_melt,
            ground_melt,
            snow_deficit,
            canopy_snow_melt_heat,
            residual_phase_change_heat,
        ),
        domain={CellDim: (horizontal_start, horizontal_end)},
    )


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def compute_snow_density(
    snow_density: fa.CellField[wpfloat],
    ground_snow: fa.CellField[wpfloat],
    new_ground_snow: fa.CellField[wpfloat],
    mean_snow_temperature: fa.CellField[wpfloat],
    dtime: wpfloat,
    new_snow_density: fa.CellField[wpfloat],
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
) -> None:
    _compute_snow_density(
        snow_density=snow_density,
        ground_snow=ground_snow,
        new_ground_snow=new_ground_snow,
        mean_snow_temperature=mean_snow_temperature,
        dtime=dtime,
        out=new_snow_density,
        domain={CellDim: (horizontal_start, horizontal_end)},
    )


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def compute_surface_water(
    skin_water: fa.CellField[wpfloat],
    canopy_melt: fa.CellField[wpfloat],
    ground_melt: fa.CellField[wpfloat],
    snow_deficit: fa.CellField[wpfloat],
    rain: fa.CellField[wpfloat],
    snow_fraction: fa.CellField[wpfloat],
    skin_water_fraction: fa.CellField[wpfloat],
    evapotranspiration: fa.CellField[wpfloat],
    potential_evaporation: fa.CellField[wpfloat],
    transpiration: fa.CellField[wpfloat],
    leaf_area_index: fa.CellField[wpfloat],
    max_vegetation_fraction: fa.CellField[wpfloat],
    root_zone_water: fa.CellField[wpfloat],
    root_zone_capacity: fa.CellField[wpfloat],
    steepness: fa.CellField[wpfloat],
    max_skin_water: wpfloat,
    dtime: wpfloat,
    new_skin_water: fa.CellField[wpfloat],
    surface_runoff: fa.CellField[wpfloat],
    infiltration: fa.CellField[wpfloat],
    soil_evaporation: fa.CellField[wpfloat],
    evaporation_deficit: fa.CellField[wpfloat],
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
) -> None:
    _compute_surface_water(
        skin_water=skin_water,
        canopy_melt=canopy_melt,
        ground_melt=ground_melt,
        snow_deficit=snow_deficit,
        rain=rain,
        snow_fraction=snow_fraction,
        skin_water_fraction=skin_water_fraction,
        evapotranspiration=evapotranspiration,
        potential_evaporation=potential_evaporation,
        transpiration=transpiration,
        leaf_area_index=leaf_area_index,
        max_vegetation_fraction=max_vegetation_fraction,
        root_zone_water=root_zone_water,
        root_zone_capacity=root_zone_capacity,
        steepness=steepness,
        max_skin_water=max_skin_water,
        dtime=dtime,
        out=(
            new_skin_water,
            surface_runoff,
            infiltration,
            soil_evaporation,
            evaporation_deficit,
        ),
        domain={CellDim: (horizontal_start, horizontal_end)},
    )


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def compute_runoff_without_soil(
    rain: fa.CellField[wpfloat],
    snow: fa.CellField[wpfloat],
    evapotranspiration: fa.CellField[wpfloat],
    runoff: fa.CellField[wpfloat],
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
) -> None:
    _compute_runoff_without_soil(
        rain=rain,
        snow=snow,
        evapotranspiration=evapotranspiration,
        out=runoff,
        domain={CellDim: (horizontal_start, horizontal_end)},
    )


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def compute_glacier_water(
    glacier_water: fa.CellField[wpfloat],
    snow: fa.CellField[wpfloat],
    potential_evaporation: fa.CellField[wpfloat],
    phase_change_heat: fa.CellField[wpfloat],
    dtime: wpfloat,
    new_glacier_water: fa.CellField[wpfloat],
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
) -> None:
    _compute_glacier_water(
        glacier_water=glacier_water,
        snow=snow,
        potential_evaporation=potential_evaporation,
        phase_change_heat=phase_change_heat,
        dtime=dtime,
        out=new_glacier_water,
        domain={CellDim: (horizontal_start, horizontal_end)},
    )
