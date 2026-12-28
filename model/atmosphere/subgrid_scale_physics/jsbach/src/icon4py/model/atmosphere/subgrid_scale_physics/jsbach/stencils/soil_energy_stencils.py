# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""
Heat conduction and phase changes in soil and snow.

The Richtmyer-Morton coefficients of a layer give the temperature of the layer below it,
`T[k + 1] = acoef[k] + bcoef[k] * T[k]`. They are computed at the end of a step and used in the next.

Snow layers count downwards like soil layers, but fill from the bottom: the last one lies on the soil
and is always the first to get snow, the layers above the snow have thickness 0.
"""

import enum

import gt4py.next as gtx
from gt4py.next import broadcast, log, maximum, minimum, power, where
from gt4py.next.experimental import concat_where

from icon4py.model.common import dimension as dims, field_type_aliases as fa, type_alias as ta
from icon4py.model.common.constants import PhysicsConstants
from icon4py.model.common.type_alias import wpfloat


# A `wpfloat`-based enum like `PhysicsConstants`
class SoilConstants(ta.wpfloat, enum.Enum):
    """Constants of `mo_sse_constants.f90` and `mo_jsb_physical_constants.f90`."""

    #: Density of the soil particles [kg/m^3]
    solid_density = 2700.0
    #: Volumetric heat capacity of bedrock [J/(m^3 K)]
    bedrock_heat_capacity = 2.0e6
    #: Volumetric heat capacity of the air in the pores [J/(m^3 K)]
    pore_air_heat_capacity = 1300.0
    #: Heat conductivity of bedrock [W/(m K)]
    bedrock_heat_conductivity = 2.0
    #: Heat conductivity of liquid water [W/(m K)]
    water_heat_conductivity = 0.57
    #: Density of fresh snow [kg/m^3]
    min_snow_density = 50.0
    #: Heat conductivity of fresh snow [W/(m K)]
    min_snow_heat_conductivity = 0.03
    #: Depth below which snow has no layer [m]
    min_snow_depth = 0.02


# Thermal properties


@gtx.field_operator
def _compute_soil_heat_capacity(
    soil_water: fa.CellKField[wpfloat],
    soil_ice: fa.CellKField[wpfloat],
    porosity: fa.CellKField[wpfloat],
    soil_thickness: fa.CellKField[wpfloat],
    layer_thickness: fa.KField[wpfloat],
    dry_soil_heat_capacity: fa.CellField[wpfloat],
) -> fa.CellKField[wpfloat]:
    water_fraction = soil_water / soil_thickness
    ice_fraction = soil_ice / soil_thickness
    above_bedrock = (
        (wpfloat("1.0") - porosity) * dry_soil_heat_capacity
        + water_fraction * (PhysicsConstants.cpl * PhysicsConstants.water_density)
        + ice_fraction * (PhysicsConstants.ci * PhysicsConstants.ice_density)
        + maximum(porosity - water_fraction - ice_fraction, wpfloat("0.0"))
        * SoilConstants.pore_air_heat_capacity
    )
    return where(
        soil_thickness > wpfloat("0.0"),
        (
            above_bedrock * soil_thickness
            + SoilConstants.bedrock_heat_capacity * (layer_thickness - soil_thickness)
        )
        / layer_thickness,
        SoilConstants.bedrock_heat_capacity,
    )


@gtx.field_operator
def _compute_soil_heat_conductivity(
    soil_water: fa.CellKField[wpfloat],
    soil_ice: fa.CellKField[wpfloat],
    porosity: fa.CellKField[wpfloat],
    soil_thickness: fa.CellKField[wpfloat],
    layer_thickness: fa.KField[wpfloat],
    dry_soil_heat_conductivity: fa.CellField[wpfloat],
) -> fa.CellKField[wpfloat]:
    """Compute the conductivity with the method of Johansen (1977)."""
    bulk_density = SoilConstants.solid_density * (wpfloat("1.0") - porosity)
    dry = (wpfloat("0.135") * bulk_density + wpfloat("64.7")) / (
        SoilConstants.solid_density - wpfloat("0.947") * bulk_density
    )
    saturation = (soil_water + soil_ice) / soil_thickness / porosity
    kersten_number = where(
        soil_ice > wpfloat("0.0"),
        saturation,
        where(
            saturation > wpfloat("0.1"),
            log(saturation) / log(wpfloat("10.0")) + wpfloat("1.0"),
            wpfloat("0.0"),
        ),
    )
    # The water and ice fractions if the same mixture filled all pores
    scaling = maximum(wpfloat("0.0"), porosity / ((soil_water + soil_ice) / soil_thickness))
    water_fraction = soil_water / soil_thickness * scaling
    ice_fraction = soil_ice / soil_thickness * scaling
    saturated = (
        power(dry_soil_heat_conductivity, wpfloat("1.0") - water_fraction - ice_fraction)
        * power(SoilConstants.water_heat_conductivity, water_fraction)
        * power(PhysicsConstants.heat_conductivity_ice, ice_fraction)
    )
    above_bedrock = (saturated - dry) * kersten_number + dry
    wet = maximum(
        (
            above_bedrock * soil_thickness
            + SoilConstants.bedrock_heat_conductivity * (layer_thickness - soil_thickness)
        )
        / layer_thickness,
        dry,
    )
    return where(
        soil_thickness > wpfloat("0.0"),
        where(soil_water + soil_ice <= PhysicsConstants.eps, dry, wet),
        SoilConstants.bedrock_heat_conductivity,
    )


@gtx.field_operator
def _compute_soil_thermal_properties(
    soil_water: fa.CellKField[wpfloat],
    soil_ice: fa.CellKField[wpfloat],
    porosity: fa.CellKField[wpfloat],
    soil_thickness: fa.CellKField[wpfloat],
    layer_thickness: fa.KField[wpfloat],
    dry_soil_heat_capacity: fa.CellField[wpfloat],
    dry_soil_heat_conductivity: fa.CellField[wpfloat],
) -> tuple[fa.CellKField[wpfloat], fa.CellKField[wpfloat]]:
    return (
        _compute_soil_heat_capacity(
            soil_water, soil_ice, porosity, soil_thickness, layer_thickness, dry_soil_heat_capacity
        ),
        _compute_soil_heat_conductivity(
            soil_water,
            soil_ice,
            porosity,
            soil_thickness,
            layer_thickness,
            dry_soil_heat_conductivity,
        ),
    )


@gtx.field_operator
def _compute_snow_thermal_properties(
    snow_density: fa.CellField[wpfloat],
) -> tuple[fa.CellField[wpfloat], fa.CellField[wpfloat]]:
    """Compute the volumetric heat capacity and the conductivity (Calonne et al. 2011)."""
    is_old = snow_density > SoilConstants.min_snow_density
    return (
        PhysicsConstants.ci * where(is_old, snow_density, SoilConstants.min_snow_density),
        where(
            is_old,
            wpfloat("2.5e-6") * snow_density**2
            - wpfloat("0.123e-3") * snow_density
            + wpfloat("0.024"),
            SoilConstants.min_snow_heat_conductivity,
        ),
    )


# Snow layers


@gtx.field_operator
def _compute_snow_depth(
    ground_snow: fa.CellField[wpfloat],
    snow_density: fa.CellField[wpfloat],
    ground_snow_fraction: fa.CellField[wpfloat],
) -> fa.CellField[wpfloat]:
    """Compute the depth of snow that is deep enough for a layer, 0 otherwise."""
    snow_depth = ground_snow * PhysicsConstants.water_density / snow_density
    return where(
        (snow_depth > SoilConstants.min_snow_depth) & (ground_snow_fraction > PhysicsConstants.eps),
        snow_depth,
        wpfloat("0.0"),
    )


@gtx.scan_operator(
    axis=dims.KDim,
    forward=False,
    init=(  # type: ignore[call-overload] # GT4Py misses type hint for tuples here
        wpfloat("0.0"),
        wpfloat("0.0"),
        False,
    ),
)
def _fill_snow_layers(
    state_kplus1: tuple[wpfloat, wpfloat, bool],
    snow_depth: wpfloat,
    full_layer_thickness: wpfloat,
) -> tuple[wpfloat, wpfloat, bool]:
    """Fill the layers from the bottom, the second value is the snow left for the layers above."""
    _, remaining_kplus1, is_started = state_kplus1
    available = remaining_kplus1 if is_started else snow_depth
    thickness = minimum(available, full_layer_thickness)
    return thickness, available - thickness, True


@gtx.field_operator
def _compute_snow_layer_thickness(
    ground_snow: fa.CellField[wpfloat],
    snow_density: fa.CellField[wpfloat],
    ground_snow_fraction: fa.CellField[wpfloat],
    full_layer_thickness: fa.KField[wpfloat],
    full_snow_depth: wpfloat,
    num_layers: gtx.int32,
) -> fa.CellKField[wpfloat]:
    """The bottom layer also takes the snow that does not fit into the layers."""
    snow_depth = _compute_snow_depth(ground_snow, snow_density, ground_snow_fraction)
    thickness, _, _ = _fill_snow_layers(snow_depth, full_layer_thickness)
    return concat_where(
        dims.KDim < num_layers - 1,
        thickness,
        thickness + maximum(snow_depth - full_snow_depth, wpfloat("0.0")),
    )


# Temperatures from the coefficients of the step before


@gtx.scan_operator(
    axis=dims.KDim,
    forward=True,
    init=(  # type: ignore[call-overload] # GT4Py misses type hint for tuples here
        wpfloat("0.0"),
        wpfloat("0.0"),
        wpfloat("0.0"),
        False,
    ),
)
def _substitute_downwards(
    state_kminus1: tuple[wpfloat, wpfloat, wpfloat, bool],
    acoef: wpfloat,
    bcoef: wpfloat,
    top_temperature: wpfloat,
) -> tuple[wpfloat, wpfloat, wpfloat, bool]:
    """Compute the temperature, the other values only pass the coefficients on."""
    temperature_kminus1, acoef_kminus1, bcoef_kminus1, is_below_top = state_kminus1
    temperature = (
        acoef_kminus1 + bcoef_kminus1 * temperature_kminus1 if is_below_top else top_temperature
    )
    return temperature, acoef, bcoef, True


@gtx.scan_operator(
    axis=dims.KDim,
    forward=False,
    init=(  # type: ignore[call-overload] # GT4Py misses type hint for tuples here
        wpfloat("0.0"),
        wpfloat("0.0"),
        False,
    ),
)
def _extend_coefficients_to_new_layers(
    state_kplus1: tuple[wpfloat, wpfloat, bool],
    acoef: wpfloat,
    bcoef: wpfloat,
    had_layer: bool,
    soil_acoef: wpfloat,
    soil_bcoef: wpfloat,
) -> tuple[wpfloat, wpfloat, bool]:
    """Repeat the coefficients of the old top snow layer, or of the soil without old snow."""
    acoef_kplus1, bcoef_kplus1, found_snow = state_kplus1
    return (
        acoef if had_layer else (acoef_kplus1 if found_snow else soil_acoef),
        bcoef if had_layer else (bcoef_kplus1 if found_snow else soil_bcoef),
        had_layer | found_snow,
    )


@gtx.field_operator
def _compute_snow_temperature(
    ground_temperature: fa.CellField[wpfloat],
    old_layer_thickness: fa.CellKField[wpfloat],
    layer_thickness: fa.CellKField[wpfloat],
    acoef: fa.CellKField[wpfloat],
    bcoef: fa.CellKField[wpfloat],
    soil_acoef: fa.CellField[wpfloat],
    soil_bcoef: fa.CellField[wpfloat],
    is_first_step: bool,
) -> tuple[fa.CellKField[wpfloat], fa.CellKField[wpfloat]]:
    """
    Compute the snow temperature and the temperature of the layer below each snow layer.

    The top snow layer and the layers without snow have the temperature of the surface.
    """
    if is_first_step:
        temperature = broadcast(ground_temperature, (dims.CellDim, dims.KDim))
        temperature_below = broadcast(ground_temperature, (dims.CellDim, dims.KDim))
    else:
        has_layer = layer_thickness > wpfloat("0.0")
        had_layer = old_layer_thickness > wpfloat("0.0")
        extended_acoef, extended_bcoef, _ = _extend_coefficients_to_new_layers(
            acoef, bcoef, had_layer, soil_acoef, soil_bcoef
        )
        temperature, _, _, _ = _substitute_downwards(
            where(has_layer, extended_acoef, ground_temperature),
            where(has_layer, extended_bcoef, wpfloat("0.0")),
            ground_temperature,
        )
        # The soil below new snow still has the temperature of the surface
        temperature_below = where(
            has_layer & had_layer,
            extended_acoef + extended_bcoef * temperature,
            ground_temperature,
        )
    return temperature, temperature_below


@gtx.field_operator
def _compute_soil_temperature(
    top_temperature: fa.CellField[wpfloat],
    acoef: fa.CellKField[wpfloat],
    bcoef: fa.CellKField[wpfloat],
    old_temperature: fa.CellKField[wpfloat],
    is_first_step: bool,
) -> fa.CellKField[wpfloat]:
    if is_first_step:
        temperature = old_temperature
    else:
        temperature, _, _, _ = _substitute_downwards(acoef, bcoef, top_temperature)
    return temperature


# Freezing and melting


@gtx.field_operator
def _compute_max_supercooled_water(
    temperature: fa.CellKField[wpfloat],
    porosity: fa.CellKField[wpfloat],
    soil_thickness: fa.CellKField[wpfloat],
    saturated_matric_potential: fa.CellKField[wpfloat],
    clapp_hornberger_exponent: fa.CellKField[wpfloat],
    grav: wpfloat,
) -> fa.CellKField[wpfloat]:
    """Compute the water that stays liquid below freezing (Niu and Yang 2006)."""
    supercooling = PhysicsConstants.tmelt - temperature
    # The lower limit only avoids powers of negative numbers above freezing
    relative_potential = (
        PhysicsConstants.lh_fusion
        * maximum(supercooling, wpfloat("1.0e-10"))
        / maximum(wpfloat("1.0e-10"), grav * temperature * (-saturated_matric_potential))
    )
    return where(
        temperature < PhysicsConstants.tmelt - wpfloat("1.0e-10"),
        soil_thickness
        * porosity
        * power(
            relative_potential, -wpfloat("1.0") / maximum(wpfloat("1.0"), clapp_hornberger_exponent)
        ),
        wpfloat("0.0"),
    )


@gtx.field_operator
def _compute_freezing_and_melting_mass(
    temperature: fa.CellKField[wpfloat],
    soil_water: fa.CellKField[wpfloat],
    soil_ice: fa.CellKField[wpfloat],
    max_supercooled_water: fa.CellKField[wpfloat],
    heat_capacity: fa.CellKField[wpfloat],
) -> tuple[fa.CellKField[wpfloat], fa.CellKField[wpfloat]]:
    """Compute what the difference to the melting temperature can freeze or melt [kg/m^2]."""
    freezing = where(
        (temperature < PhysicsConstants.tmelt) & (soil_water > max_supercooled_water),
        minimum(
            heat_capacity * (PhysicsConstants.tmelt - temperature) / PhysicsConstants.lh_fusion,
            (soil_water - max_supercooled_water) * PhysicsConstants.water_density,
        ),
        wpfloat("0.0"),
    )
    melting = where(
        (temperature > PhysicsConstants.tmelt) & (soil_ice > wpfloat("0.0")),
        minimum(
            heat_capacity * (temperature - PhysicsConstants.tmelt) / PhysicsConstants.lh_fusion,
            soil_ice * PhysicsConstants.ice_density,
        ),
        wpfloat("0.0"),
    )
    return freezing, melting


@gtx.field_operator
def _apply_phase_changes(
    temperature: fa.CellKField[wpfloat],
    soil_water: fa.CellKField[wpfloat],
    soil_ice: fa.CellKField[wpfloat],
    freezing: fa.CellKField[wpfloat],
    melting: fa.CellKField[wpfloat],
    heat_capacity: fa.CellKField[wpfloat],
) -> tuple[fa.CellKField[wpfloat], fa.CellKField[wpfloat], fa.CellKField[wpfloat]]:
    return (
        temperature + (freezing - melting) * PhysicsConstants.lh_fusion / heat_capacity,
        maximum(wpfloat("0.0"), soil_water + (melting - freezing) / PhysicsConstants.water_density),
        maximum(wpfloat("0.0"), soil_ice + (freezing - melting) / PhysicsConstants.ice_density),
    )


@gtx.field_operator
def _update_phases_below_surface(
    temperature: fa.CellKField[wpfloat],
    soil_water: fa.CellKField[wpfloat],
    soil_ice: fa.CellKField[wpfloat],
    max_supercooled_water: fa.CellKField[wpfloat],
    heat_capacity: fa.CellKField[wpfloat],
) -> tuple[fa.CellKField[wpfloat], fa.CellKField[wpfloat], fa.CellKField[wpfloat]]:
    freezing, melting = _compute_freezing_and_melting_mass(
        temperature, soil_water, soil_ice, max_supercooled_water, heat_capacity
    )
    return _apply_phase_changes(temperature, soil_water, soil_ice, freezing, melting, heat_capacity)


@gtx.field_operator
def _update_phases_at_surface(
    temperature: fa.CellKField[wpfloat],
    soil_water: fa.CellKField[wpfloat],
    soil_ice: fa.CellKField[wpfloat],
    max_supercooled_water: fa.CellKField[wpfloat],
    phase_change_heat: fa.CellField[wpfloat],
    heat_capacity: fa.CellKField[wpfloat],
) -> tuple[
    fa.CellKField[wpfloat],
    fa.CellKField[wpfloat],
    fa.CellKField[wpfloat],
    fa.CellKField[wpfloat],
]:
    """
    Freeze and melt with the heat that the surface energy balance has set aside.

    The last result is the heat that is left. It does not stay in the layer.
    """
    heated_temperature = temperature + phase_change_heat / heat_capacity
    freezing, melting = _compute_freezing_and_melting_mass(
        heated_temperature, soil_water, soil_ice, max_supercooled_water, heat_capacity
    )
    freezing = minimum(
        maximum(-phase_change_heat, wpfloat("0.0")) / PhysicsConstants.lh_fusion, freezing
    )
    melting = minimum(
        maximum(phase_change_heat, wpfloat("0.0")) / PhysicsConstants.lh_fusion, melting
    )
    new_temperature, new_soil_water, new_soil_ice = _apply_phase_changes(
        heated_temperature, soil_water, soil_ice, freezing, melting, heat_capacity
    )
    unused_heat = phase_change_heat + (freezing - melting) * PhysicsConstants.lh_fusion
    new_temperature = new_temperature - unused_heat / heat_capacity
    # A layer that still freezes or melts does not cross the melting temperature
    has_crossed = ((freezing > wpfloat("0.0")) & (new_temperature > PhysicsConstants.tmelt)) | (
        (melting > wpfloat("0.0")) & (new_temperature < PhysicsConstants.tmelt)
    )
    return (
        where(has_crossed, PhysicsConstants.tmelt, new_temperature),
        new_soil_water,
        new_soil_ice,
        where(
            has_crossed,
            unused_heat + (new_temperature - PhysicsConstants.tmelt) * heat_capacity,
            unused_heat,
        ),
    )


@gtx.field_operator
def _update_phases(
    temperature: fa.CellKField[wpfloat],
    soil_water: fa.CellKField[wpfloat],
    soil_ice: fa.CellKField[wpfloat],
    max_supercooled_water: fa.CellKField[wpfloat],
    phase_change_heat: fa.CellField[wpfloat],
    ground_snow: fa.CellField[wpfloat],
    heat_capacity: fa.CellKField[wpfloat],
) -> tuple[
    fa.CellKField[wpfloat],
    fa.CellKField[wpfloat],
    fa.CellKField[wpfloat],
    fa.CellKField[wpfloat],
]:
    is_snow_free = (
        ground_snow * PhysicsConstants.water_density / PhysicsConstants.snow_density
        <= SoilConstants.min_snow_depth
    )
    temperature_below, water_below, ice_below = _update_phases_below_surface(
        temperature, soil_water, soil_ice, max_supercooled_water, heat_capacity
    )
    surface_temperature, surface_water, surface_ice, unused_heat = _update_phases_at_surface(
        temperature, soil_water, soil_ice, max_supercooled_water, phase_change_heat, heat_capacity
    )
    return (
        concat_where(
            dims.KDim < 1,
            where(is_snow_free, surface_temperature, temperature_below),
            temperature_below,
        ),
        concat_where(dims.KDim < 1, where(is_snow_free, surface_water, water_below), water_below),
        concat_where(dims.KDim < 1, where(is_snow_free, surface_ice, ice_below), ice_below),
        where(is_snow_free, unused_heat, phase_change_heat),
    )


@gtx.field_operator
def _compute_phase_changes(
    temperature: fa.CellKField[wpfloat],
    soil_water: fa.CellKField[wpfloat],
    soil_ice: fa.CellKField[wpfloat],
    max_supercooled_water: fa.CellKField[wpfloat],
    phase_change_heat: fa.CellField[wpfloat],
    ground_snow: fa.CellField[wpfloat],
    volumetric_heat_capacity: fa.CellKField[wpfloat],
    layer_thickness: fa.KField[wpfloat],
    soil_thickness: fa.CellKField[wpfloat],
    porosity: fa.CellKField[wpfloat],
    saturated_matric_potential: fa.CellKField[wpfloat],
    clapp_hornberger_exponent: fa.CellKField[wpfloat],
    grav: wpfloat,
    is_first_step: bool,
) -> tuple[
    fa.CellKField[wpfloat],
    fa.CellKField[wpfloat],
    fa.CellKField[wpfloat],
    fa.CellKField[wpfloat],
    fa.CellKField[wpfloat],
]:
    if is_first_step:
        new_temperature = temperature
        new_soil_water = soil_water
        new_soil_ice = soil_ice
        new_max_supercooled_water = broadcast(wpfloat("0.0"), (dims.CellDim, dims.KDim))
        unused_heat = broadcast(phase_change_heat, (dims.CellDim, dims.KDim))
    else:
        new_temperature, new_soil_water, new_soil_ice, unused_heat = _update_phases(
            temperature,
            soil_water,
            soil_ice,
            max_supercooled_water,
            phase_change_heat,
            ground_snow,
            layer_thickness * volumetric_heat_capacity,
        )
        new_max_supercooled_water = _compute_max_supercooled_water(
            new_temperature,
            porosity,
            soil_thickness,
            saturated_matric_potential,
            clapp_hornberger_exponent,
            grav,
        )
    return (
        new_temperature,
        new_soil_water,
        new_soil_ice,
        new_max_supercooled_water,
        unused_heat,
    )


# Coefficients for the next step


@gtx.scan_operator(
    axis=dims.KDim,
    forward=False,
    init=(  # type: ignore[call-overload] # GT4Py misses type hint for tuples here
        wpfloat("0.0"),
        wpfloat("0.0"),
        wpfloat("0.0"),
        wpfloat("0.0"),
        wpfloat("0.0"),
        False,
    ),
)
def _eliminate_upwards(
    state_kplus1: tuple[wpfloat, wpfloat, wpfloat, wpfloat, wpfloat, bool],
    temperature: wpfloat,
    volumetric_heat_capacity: wpfloat,
    heat_conductivity: wpfloat,
    layer_thickness: wpfloat,
    bottom_thickness: wpfloat,
    bottom_heat_capacity_rate: wpfloat,
    bottom_heat_rate: wpfloat,
    dtime: wpfloat,
) -> tuple[wpfloat, wpfloat, wpfloat, wpfloat, wpfloat, bool]:
    """
    Compute the Richtmyer-Morton coefficients, 0 in layers without thickness.

    The three `bottom` arguments describe the layer below the last level of the scan. The state
    has the same quantities for the layer below, with the heat conduction further down.
    """
    _, _, thickness_kplus1, heat_capacity_rate_kplus1, heat_rate_kplus1, is_above = state_kplus1
    thickness_below = thickness_kplus1 if is_above else bottom_thickness
    heat_capacity_rate_below = heat_capacity_rate_kplus1 if is_above else bottom_heat_capacity_rate
    heat_rate_below = heat_rate_kplus1 if is_above else bottom_heat_rate

    has_layer = layer_thickness > wpfloat("0.0")
    conductance = (
        wpfloat("2.0") / (layer_thickness + thickness_below) * heat_conductivity
        if has_layer
        else wpfloat("0.0")
    )
    normalization = wpfloat("1.0") / (heat_capacity_rate_below + conductance)
    acoef = heat_rate_below * normalization if has_layer else wpfloat("0.0")
    bcoef = conductance * normalization
    heat_capacity_rate = volumetric_heat_capacity * layer_thickness / dtime
    return (
        acoef,
        bcoef,
        layer_thickness if has_layer else thickness_below,
        heat_capacity_rate + conductance * (wpfloat("1.0") - bcoef)
        if has_layer
        else heat_capacity_rate_below,
        temperature * heat_capacity_rate + conductance * acoef if has_layer else heat_rate_below,
        True,
    )


@gtx.field_operator
def _compute_soil_coefficients(
    temperature: fa.CellKField[wpfloat],
    volumetric_heat_capacity: fa.CellKField[wpfloat],
    heat_conductivity: fa.CellKField[wpfloat],
    layer_thickness: fa.KField[wpfloat],
    bottom_temperature: fa.CellField[wpfloat],
    bottom_heat_capacity: fa.CellField[wpfloat],
    bottom_thickness: wpfloat,
    dtime: wpfloat,
) -> tuple[fa.CellKField[wpfloat], fa.CellKField[wpfloat]]:
    """Compute the coefficients of all layers but the bottom one, which has no heat flux below."""
    bottom_heat_capacity_rate = bottom_heat_capacity * bottom_thickness / dtime
    acoef, bcoef, _, _, _, _ = _eliminate_upwards(
        temperature,
        volumetric_heat_capacity,
        heat_conductivity,
        layer_thickness,
        bottom_thickness,
        bottom_heat_capacity_rate,
        bottom_temperature * bottom_heat_capacity_rate,
        dtime,
    )
    return acoef, bcoef


@gtx.field_operator
def _compute_snow_coefficients(
    temperature: fa.CellKField[wpfloat],
    layer_thickness: fa.CellKField[wpfloat],
    snow_density: fa.CellField[wpfloat],
    soil_temperature: fa.CellField[wpfloat],
    soil_acoef: fa.CellField[wpfloat],
    soil_bcoef: fa.CellField[wpfloat],
    soil_heat_capacity: fa.CellField[wpfloat],
    soil_heat_conductivity: fa.CellField[wpfloat],
    top_soil_layer_thickness: wpfloat,
    second_soil_layer_thickness: wpfloat,
    dtime: wpfloat,
) -> tuple[fa.CellKField[wpfloat], fa.CellKField[wpfloat]]:
    """Compute the coefficients of the snow layers, with the top soil layer below them."""
    snow_heat_capacity, snow_heat_conductivity = _compute_snow_thermal_properties(snow_density)
    soil_heat_capacity_rate = soil_heat_capacity * top_soil_layer_thickness / dtime
    soil_conductance = (
        wpfloat("2.0")
        / (top_soil_layer_thickness + second_soil_layer_thickness)
        * soil_heat_conductivity
    )
    acoef, bcoef, _, _, _, _ = _eliminate_upwards(
        temperature,
        snow_heat_capacity,
        snow_heat_conductivity,
        layer_thickness,
        top_soil_layer_thickness,
        soil_heat_capacity_rate + soil_conductance * (wpfloat("1.0") - soil_bcoef),
        soil_temperature * soil_heat_capacity_rate + soil_conductance * soil_acoef,
        dtime,
    )
    return acoef, bcoef


# Ground heat flux


@gtx.field_operator
def _compute_heat_flux_and_capacity(
    temperature: fa.CellField[wpfloat],
    acoef: fa.CellField[wpfloat],
    bcoef: fa.CellField[wpfloat],
    volumetric_heat_capacity: fa.CellField[wpfloat],
    heat_conductivity: fa.CellField[wpfloat],
    layer_thickness: wpfloat,
    second_layer_thickness: wpfloat,
    dtime: wpfloat,
) -> tuple[fa.CellField[wpfloat], fa.CellField[wpfloat]]:
    """Compute the heat flux into the top layer from below and its effective heat capacity."""
    conductance = wpfloat("2.0") / (layer_thickness + second_layer_thickness) * heat_conductivity
    return (
        conductance * (acoef + (bcoef - wpfloat("1.0")) * temperature),
        volumetric_heat_capacity * layer_thickness + dtime * (wpfloat("1.0") - bcoef) * conductance,
    )


@gtx.field_operator
def _compute_heat_flux_and_capacity_with_snow(
    soil_temperature: fa.CellField[wpfloat],
    soil_acoef: fa.CellField[wpfloat],
    soil_bcoef: fa.CellField[wpfloat],
    soil_heat_capacity: fa.CellField[wpfloat],
    soil_heat_conductivity: fa.CellField[wpfloat],
    snow_temperature: fa.CellField[wpfloat],
    snow_acoef: fa.CellField[wpfloat],
    snow_bcoef: fa.CellField[wpfloat],
    ground_snow: fa.CellField[wpfloat],
    snow_density: fa.CellField[wpfloat],
    ground_snow_fraction: fa.CellField[wpfloat],
    top_soil_layer_thickness: wpfloat,
    second_soil_layer_thickness: wpfloat,
    top_snow_layer_thickness: wpfloat,
    second_snow_layer_thickness: wpfloat,
    full_snow_depth: wpfloat,
    dtime: wpfloat,
) -> tuple[fa.CellField[wpfloat], fa.CellField[wpfloat]]:
    """
    Compute the heat flux and capacity of the snow where it is deeper than its layers.

    ICON compares the snow left over after filling the layers with the minimum depth, so shallower
    snow has the flux and capacity of the soil. Where the snow is used all its layers are full.
    """
    soil_flux, soil_capacity = _compute_heat_flux_and_capacity(
        soil_temperature,
        soil_acoef,
        soil_bcoef,
        soil_heat_capacity,
        soil_heat_conductivity,
        top_soil_layer_thickness,
        second_soil_layer_thickness,
        dtime,
    )
    snow_heat_capacity, snow_heat_conductivity = _compute_snow_thermal_properties(snow_density)
    snow_flux, snow_capacity = _compute_heat_flux_and_capacity(
        snow_temperature,
        snow_acoef,
        snow_bcoef,
        snow_heat_capacity,
        snow_heat_conductivity,
        top_snow_layer_thickness,
        second_snow_layer_thickness,
        dtime,
    )
    remaining_snow_depth = (
        _compute_snow_depth(ground_snow, snow_density, ground_snow_fraction) - full_snow_depth
    )
    is_deep = remaining_snow_depth > SoilConstants.min_snow_depth
    return where(is_deep, snow_flux, soil_flux), where(is_deep, snow_capacity, soil_capacity)


# Programs


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def compute_soil_thermal_properties(
    soil_water: fa.CellKField[wpfloat],
    soil_ice: fa.CellKField[wpfloat],
    porosity: fa.CellKField[wpfloat],
    soil_thickness: fa.CellKField[wpfloat],
    layer_thickness: fa.KField[wpfloat],
    dry_soil_heat_capacity: fa.CellField[wpfloat],
    dry_soil_heat_conductivity: fa.CellField[wpfloat],
    volumetric_heat_capacity: fa.CellKField[wpfloat],
    heat_conductivity: fa.CellKField[wpfloat],
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
    vertical_start: gtx.int32,
    vertical_end: gtx.int32,
) -> None:
    _compute_soil_thermal_properties(
        soil_water=soil_water,
        soil_ice=soil_ice,
        porosity=porosity,
        soil_thickness=soil_thickness,
        layer_thickness=layer_thickness,
        dry_soil_heat_capacity=dry_soil_heat_capacity,
        dry_soil_heat_conductivity=dry_soil_heat_conductivity,
        out=(volumetric_heat_capacity, heat_conductivity),
        domain={
            dims.CellDim: (horizontal_start, horizontal_end),
            dims.KDim: (vertical_start, vertical_end),
        },
    )


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def compute_snow_layer_thickness(
    ground_snow: fa.CellField[wpfloat],
    snow_density: fa.CellField[wpfloat],
    ground_snow_fraction: fa.CellField[wpfloat],
    full_layer_thickness: fa.KField[wpfloat],
    full_snow_depth: wpfloat,
    num_layers: gtx.int32,
    layer_thickness: fa.CellKField[wpfloat],
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
    vertical_start: gtx.int32,
    vertical_end: gtx.int32,
) -> None:
    _compute_snow_layer_thickness(
        ground_snow=ground_snow,
        snow_density=snow_density,
        ground_snow_fraction=ground_snow_fraction,
        full_layer_thickness=full_layer_thickness,
        full_snow_depth=full_snow_depth,
        num_layers=num_layers,
        out=layer_thickness,
        domain={
            dims.CellDim: (horizontal_start, horizontal_end),
            dims.KDim: (vertical_start, vertical_end),
        },
    )


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def compute_snow_temperature(
    ground_temperature: fa.CellField[wpfloat],
    old_layer_thickness: fa.CellKField[wpfloat],
    layer_thickness: fa.CellKField[wpfloat],
    acoef: fa.CellKField[wpfloat],
    bcoef: fa.CellKField[wpfloat],
    soil_acoef: fa.CellField[wpfloat],
    soil_bcoef: fa.CellField[wpfloat],
    is_first_step: bool,
    temperature: fa.CellKField[wpfloat],
    temperature_below: fa.CellKField[wpfloat],
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
    vertical_start: gtx.int32,
    vertical_end: gtx.int32,
) -> None:
    _compute_snow_temperature(
        ground_temperature=ground_temperature,
        old_layer_thickness=old_layer_thickness,
        layer_thickness=layer_thickness,
        acoef=acoef,
        bcoef=bcoef,
        soil_acoef=soil_acoef,
        soil_bcoef=soil_bcoef,
        is_first_step=is_first_step,
        out=(temperature, temperature_below),
        domain={
            dims.CellDim: (horizontal_start, horizontal_end),
            dims.KDim: (vertical_start, vertical_end),
        },
    )


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def compute_soil_temperature(
    top_temperature: fa.CellField[wpfloat],
    acoef: fa.CellKField[wpfloat],
    bcoef: fa.CellKField[wpfloat],
    old_temperature: fa.CellKField[wpfloat],
    is_first_step: bool,
    temperature: fa.CellKField[wpfloat],
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
    vertical_start: gtx.int32,
    vertical_end: gtx.int32,
) -> None:
    _compute_soil_temperature(
        top_temperature=top_temperature,
        acoef=acoef,
        bcoef=bcoef,
        old_temperature=old_temperature,
        is_first_step=is_first_step,
        out=temperature,
        domain={
            dims.CellDim: (horizontal_start, horizontal_end),
            dims.KDim: (vertical_start, vertical_end),
        },
    )


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def compute_phase_changes(
    temperature: fa.CellKField[wpfloat],
    soil_water: fa.CellKField[wpfloat],
    soil_ice: fa.CellKField[wpfloat],
    max_supercooled_water: fa.CellKField[wpfloat],
    phase_change_heat: fa.CellField[wpfloat],
    ground_snow: fa.CellField[wpfloat],
    volumetric_heat_capacity: fa.CellKField[wpfloat],
    layer_thickness: fa.KField[wpfloat],
    soil_thickness: fa.CellKField[wpfloat],
    porosity: fa.CellKField[wpfloat],
    saturated_matric_potential: fa.CellKField[wpfloat],
    clapp_hornberger_exponent: fa.CellKField[wpfloat],
    grav: wpfloat,
    is_first_step: bool,
    new_temperature: fa.CellKField[wpfloat],
    new_soil_water: fa.CellKField[wpfloat],
    new_soil_ice: fa.CellKField[wpfloat],
    new_max_supercooled_water: fa.CellKField[wpfloat],
    unused_heat: fa.CellKField[wpfloat],
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
    vertical_start: gtx.int32,
    vertical_end: gtx.int32,
) -> None:
    """Update the soil after conduction, `unused_heat` is only meaningful on the top layer."""
    _compute_phase_changes(
        temperature=temperature,
        soil_water=soil_water,
        soil_ice=soil_ice,
        max_supercooled_water=max_supercooled_water,
        phase_change_heat=phase_change_heat,
        ground_snow=ground_snow,
        volumetric_heat_capacity=volumetric_heat_capacity,
        layer_thickness=layer_thickness,
        soil_thickness=soil_thickness,
        porosity=porosity,
        saturated_matric_potential=saturated_matric_potential,
        clapp_hornberger_exponent=clapp_hornberger_exponent,
        grav=grav,
        is_first_step=is_first_step,
        out=(new_temperature, new_soil_water, new_soil_ice, new_max_supercooled_water, unused_heat),
        domain={
            dims.CellDim: (horizontal_start, horizontal_end),
            dims.KDim: (vertical_start, vertical_end),
        },
    )


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def compute_soil_coefficients(
    temperature: fa.CellKField[wpfloat],
    volumetric_heat_capacity: fa.CellKField[wpfloat],
    heat_conductivity: fa.CellKField[wpfloat],
    layer_thickness: fa.KField[wpfloat],
    bottom_temperature: fa.CellField[wpfloat],
    bottom_heat_capacity: fa.CellField[wpfloat],
    bottom_thickness: wpfloat,
    dtime: wpfloat,
    acoef: fa.CellKField[wpfloat],
    bcoef: fa.CellKField[wpfloat],
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
    vertical_start: gtx.int32,
    vertical_end: gtx.int32,
) -> None:
    """`vertical_end` leaves out the bottom layer."""
    _compute_soil_coefficients(
        temperature=temperature,
        volumetric_heat_capacity=volumetric_heat_capacity,
        heat_conductivity=heat_conductivity,
        layer_thickness=layer_thickness,
        bottom_temperature=bottom_temperature,
        bottom_heat_capacity=bottom_heat_capacity,
        bottom_thickness=bottom_thickness,
        dtime=dtime,
        out=(acoef, bcoef),
        domain={
            dims.CellDim: (horizontal_start, horizontal_end),
            dims.KDim: (vertical_start, vertical_end),
        },
    )


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def compute_snow_coefficients(
    temperature: fa.CellKField[wpfloat],
    layer_thickness: fa.CellKField[wpfloat],
    snow_density: fa.CellField[wpfloat],
    soil_temperature: fa.CellField[wpfloat],
    soil_acoef: fa.CellField[wpfloat],
    soil_bcoef: fa.CellField[wpfloat],
    soil_heat_capacity: fa.CellField[wpfloat],
    soil_heat_conductivity: fa.CellField[wpfloat],
    top_soil_layer_thickness: wpfloat,
    second_soil_layer_thickness: wpfloat,
    dtime: wpfloat,
    acoef: fa.CellKField[wpfloat],
    bcoef: fa.CellKField[wpfloat],
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
    vertical_start: gtx.int32,
    vertical_end: gtx.int32,
) -> None:
    _compute_snow_coefficients(
        temperature=temperature,
        layer_thickness=layer_thickness,
        snow_density=snow_density,
        soil_temperature=soil_temperature,
        soil_acoef=soil_acoef,
        soil_bcoef=soil_bcoef,
        soil_heat_capacity=soil_heat_capacity,
        soil_heat_conductivity=soil_heat_conductivity,
        top_soil_layer_thickness=top_soil_layer_thickness,
        second_soil_layer_thickness=second_soil_layer_thickness,
        dtime=dtime,
        out=(acoef, bcoef),
        domain={
            dims.CellDim: (horizontal_start, horizontal_end),
            dims.KDim: (vertical_start, vertical_end),
        },
    )


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def compute_heat_flux_and_capacity(
    temperature: fa.CellField[wpfloat],
    acoef: fa.CellField[wpfloat],
    bcoef: fa.CellField[wpfloat],
    volumetric_heat_capacity: fa.CellField[wpfloat],
    heat_conductivity: fa.CellField[wpfloat],
    layer_thickness: wpfloat,
    second_layer_thickness: wpfloat,
    dtime: wpfloat,
    heat_flux: fa.CellField[wpfloat],
    heat_capacity: fa.CellField[wpfloat],
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
) -> None:
    _compute_heat_flux_and_capacity(
        temperature=temperature,
        acoef=acoef,
        bcoef=bcoef,
        volumetric_heat_capacity=volumetric_heat_capacity,
        heat_conductivity=heat_conductivity,
        layer_thickness=layer_thickness,
        second_layer_thickness=second_layer_thickness,
        dtime=dtime,
        out=(heat_flux, heat_capacity),
        domain={
            dims.CellDim: (horizontal_start, horizontal_end),
        },
    )


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def compute_heat_flux_and_capacity_with_snow(
    soil_temperature: fa.CellField[wpfloat],
    soil_acoef: fa.CellField[wpfloat],
    soil_bcoef: fa.CellField[wpfloat],
    soil_heat_capacity: fa.CellField[wpfloat],
    soil_heat_conductivity: fa.CellField[wpfloat],
    snow_temperature: fa.CellField[wpfloat],
    snow_acoef: fa.CellField[wpfloat],
    snow_bcoef: fa.CellField[wpfloat],
    ground_snow: fa.CellField[wpfloat],
    snow_density: fa.CellField[wpfloat],
    ground_snow_fraction: fa.CellField[wpfloat],
    top_soil_layer_thickness: wpfloat,
    second_soil_layer_thickness: wpfloat,
    top_snow_layer_thickness: wpfloat,
    second_snow_layer_thickness: wpfloat,
    full_snow_depth: wpfloat,
    dtime: wpfloat,
    heat_flux: fa.CellField[wpfloat],
    heat_capacity: fa.CellField[wpfloat],
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
) -> None:
    _compute_heat_flux_and_capacity_with_snow(
        soil_temperature=soil_temperature,
        soil_acoef=soil_acoef,
        soil_bcoef=soil_bcoef,
        soil_heat_capacity=soil_heat_capacity,
        soil_heat_conductivity=soil_heat_conductivity,
        snow_temperature=snow_temperature,
        snow_acoef=snow_acoef,
        snow_bcoef=snow_bcoef,
        ground_snow=ground_snow,
        snow_density=snow_density,
        ground_snow_fraction=ground_snow_fraction,
        top_soil_layer_thickness=top_soil_layer_thickness,
        second_soil_layer_thickness=second_soil_layer_thickness,
        top_snow_layer_thickness=top_snow_layer_thickness,
        second_snow_layer_thickness=second_snow_layer_thickness,
        full_snow_depth=full_snow_depth,
        dtime=dtime,
        out=(heat_flux, heat_capacity),
        domain={
            dims.CellDim: (horizontal_start, horizontal_end),
        },
    )


# TODO(jcanton): move to `model/common`, it has the copy on cells and levels only
@gtx.field_operator
def _copy_field_on_cells(field: fa.CellField[wpfloat]) -> fa.CellField[wpfloat]:
    return field


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def copy_field_on_cells(
    field: fa.CellField[wpfloat],
    output_field: fa.CellField[wpfloat],
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
) -> None:
    _copy_field_on_cells(
        field=field,
        out=output_field,
        domain={
            dims.CellDim: (horizontal_start, horizontal_end),
        },
    )
