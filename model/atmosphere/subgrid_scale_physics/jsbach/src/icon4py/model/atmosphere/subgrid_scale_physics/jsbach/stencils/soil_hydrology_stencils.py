# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""
The vertical transport of the soil water, runoff and drainage.

Amounts of water are in m per layer or column, and those of a process are per time step.
"""

import enum

import gt4py.next as gtx
from gt4py.next import maximum, minimum, power, sqrt, where
from gt4py.next.experimental import concat_where

from icon4py.model.common import field_type_aliases as fa, type_alias as ta
from icon4py.model.common.constants import PhysicsConstants
from icon4py.model.common.dimension import CellDim, KDim
from icon4py.model.common.math.tridiagonal import _solve_tridiagonal_matrix_on_cells
from icon4py.model.common.math.vertical_operations import _accumulate_from_top
from icon4py.model.common.type_alias import wpfloat


class DrainageConstants(ta.wpfloat, enum.Enum):
    """The drainage of the ARNO scheme, from `mo_hydro_constants.f90`."""

    #: Below field capacity [m/s]
    slow_drainage = 0.001 / (3600.0 * 1000.0)
    #: At saturation [m/s]
    max_drainage = 0.1 / (3600.0 * 1000.0)
    drainage_exponent = 1.5


@gtx.field_operator
def _compute_water_capacities(
    soil_layer_thickness: fa.CellKField[wpfloat],
    porosity: fa.CellKField[wpfloat],
    field_capacity: fa.CellKField[wpfloat],
    residual_water: fa.CellKField[wpfloat],
    soil_water: fa.CellKField[wpfloat],
    soil_ice: fa.CellKField[wpfloat],
    max_supercooled_water: fa.CellKField[wpfloat],
) -> tuple[fa.CellKField[wpfloat], fa.CellKField[wpfloat], fa.CellKField[wpfloat]]:
    """Compute the water at saturation and field capacity beside the ice, and the immobile water."""
    saturation = maximum(porosity * soil_layer_thickness - soil_ice, wpfloat("0.0"))
    has_pores = porosity > wpfloat("0.0")
    residual = where(has_pores, saturation * (residual_water / porosity), wpfloat("0.0"))
    return (
        saturation,
        where(has_pores, saturation * (field_capacity / porosity), wpfloat("0.0")),
        minimum(soil_water, maximum(max_supercooled_water, residual)),
    )


@gtx.field_operator
def _limit_evaporation_to_top_layer(
    soil_evapotranspiration: fa.CellField[wpfloat],
    transpiration: fa.CellField[wpfloat],
    top_layer_water: fa.CellField[wpfloat],
    dtime: wpfloat,
) -> tuple[fa.CellField[wpfloat], fa.CellField[wpfloat], fa.CellField[wpfloat]]:
    """
    Compute the evaporation, the part of it the top layer can't cover, and the transpiration.

    All are negative or zero. Dew is part of the infiltration.
    """
    evaporation = (
        minimum(soil_evapotranspiration - transpiration, wpfloat("0.0"))
        * dtime
        / PhysicsConstants.water_density
    )
    deficit = minimum(top_layer_water + evaporation, wpfloat("0.0"))
    return (
        evaporation - deficit,
        deficit,
        minimum(transpiration, wpfloat("0.0")) * dtime / PhysicsConstants.water_density,
    )


@gtx.field_operator
def _distribute_transpiration_over_roots(
    soil_water: fa.CellKField[wpfloat],
    layer_field_capacity: fa.CellKField[wpfloat],
    soil_layer_thickness: fa.CellKField[wpfloat],
    root_layer_thickness: fa.CellKField[wpfloat],
    root_depth: fa.CellField[wpfloat],
    evaporation: fa.CellField[wpfloat],
    evaporation_deficit: fa.CellField[wpfloat],
    transpiration: fa.CellField[wpfloat],
    wilting_soil_water_fraction: wpfloat,
) -> tuple[fa.CellKField[wpfloat], fa.CellKField[wpfloat], fa.CellKField[wpfloat]]:
    """Compute the transpiration, its deficit and the remaining water of each layer."""
    water = concat_where(
        KDim < 1,
        where(evaporation_deficit < wpfloat("0.0"), wpfloat("0.0"), soil_water + evaporation),
        soil_water,
    )
    transpires = (root_layer_thickness > wpfloat("0.0")) & (transpiration < wpfloat("0.0"))
    demand = where(transpires, transpiration * root_layer_thickness / root_depth, wpfloat("0.0"))
    root_fraction = where(transpires, root_layer_thickness / soil_layer_thickness, wpfloat("0.0"))
    unavailable = layer_field_capacity * wilting_soil_water_fraction * root_fraction
    root_water = water * root_fraction
    has_available_water = root_water >= unavailable
    remaining = root_water + demand
    deficit = where(has_available_water, minimum(remaining - unavailable, wpfloat("0.0")), demand)
    return (
        demand - deficit,
        deficit,
        where(
            transpires & has_available_water,
            maximum(remaining, unavailable) + water * (wpfloat("1.0") - root_fraction),
            water,
        ),
    )


@gtx.field_operator
def _accumulate_transpiration_deficit(
    layer_deficit: fa.CellKField[wpfloat],
    root_depth: fa.CellField[wpfloat],
    transpiration: fa.CellField[wpfloat],
) -> fa.CellKField[wpfloat]:
    return where(root_depth > wpfloat("0.0"), _accumulate_from_top(layer_deficit), transpiration)


@gtx.scan_operator(axis=KDim, forward=True, init=(wpfloat("0.0"), wpfloat("0.0"), True))  # type: ignore[call-overload]  # typed for a scalar `init` only
def _withdraw_deficit_from_layers(
    state_kminus1: tuple[wpfloat, wpfloat, bool],
    column_deficit: wpfloat,
    water: wpfloat,
    unavailable: wpfloat,
) -> tuple[wpfloat, wpfloat, bool]:
    """Return the deficit left for the layers below and the water withdrawn from the layer."""
    deficit = column_deficit if state_kminus1[2] else state_kminus1[0]
    withdrawn = (
        water - maximum(water + deficit, unavailable)
        if (deficit < wpfloat("0.0")) & (water > unavailable)
        else wpfloat("0.0")
    )
    return deficit + withdrawn, withdrawn, False


@gtx.field_operator
def _transpire_deficit_from_other_layers(
    layer_transpiration: fa.CellKField[wpfloat],
    transpiration_deficit: fa.CellField[wpfloat],
    remaining_water: fa.CellKField[wpfloat],
    layer_field_capacity: fa.CellKField[wpfloat],
    wilting_soil_water_fraction: wpfloat,
) -> tuple[fa.CellKField[wpfloat], fa.CellKField[wpfloat]]:
    """Return the deficit below each layer and the transpiration of the layer."""
    deficit, withdrawn, _ = _withdraw_deficit_from_layers(
        transpiration_deficit,
        remaining_water,
        layer_field_capacity * wilting_soil_water_fraction,
    )
    return deficit, layer_transpiration - withdrawn


@gtx.field_operator
def _compute_van_genuchten_properties(
    relative_water: fa.CellKField[wpfloat],
    van_genuchten_m: fa.CellKField[wpfloat],
) -> tuple[fa.CellKField[wpfloat], fa.CellKField[wpfloat]]:
    """Compute the relative conductivity and the slope of the relative matric potential."""
    scaled_water = power(relative_water, wpfloat("1.0") / van_genuchten_m)
    return (
        sqrt(relative_water)
        * (wpfloat("1.0") - power(wpfloat("1.0") - scaled_water, van_genuchten_m)) ** 2,
        power(relative_water, -wpfloat("1.0") / van_genuchten_m)
        * power(wpfloat("1.0") - scaled_water, -van_genuchten_m),
    )


@gtx.field_operator
def _compute_hydraulic_properties(
    soil_water: fa.CellKField[wpfloat],
    infiltration: fa.CellField[wpfloat],
    soil_ice: fa.CellKField[wpfloat],
    max_supercooled_water: fa.CellKField[wpfloat],
    soil_layer_thickness: fa.CellKField[wpfloat],
    porosity: fa.CellKField[wpfloat],
    residual_water: fa.CellKField[wpfloat],
    saturated_conductivity: fa.CellKField[wpfloat],
    saturated_matric_potential: fa.CellKField[wpfloat],
    clapp_hornberger_exponent: fa.CellKField[wpfloat],
    pore_size_index: fa.CellKField[wpfloat],
    dtime: wpfloat,
) -> tuple[fa.CellKField[wpfloat], fa.CellKField[wpfloat], fa.CellKField[wpfloat]]:
    """Compute the conductivity [m/s], the diffusivity [m^2/s] and the impedance of the ice."""
    is_active = soil_layer_thickness > wpfloat("0.0")
    water = concat_where(KDim < 1, soil_water + infiltration, soil_water)
    supercooled = minimum(max_supercooled_water, water)
    ice_impedance = where(
        is_active & (porosity > wpfloat("1.0e-10")),
        power(
            wpfloat("10.0"),
            wpfloat("-6.0")
            * minimum(wpfloat("1.0"), (soil_ice + supercooled) / (porosity * soil_layer_thickness)),
        ),
        wpfloat("1.0"),
    )

    mobile_range = porosity - residual_water
    mobile_water = water / soil_layer_thickness - maximum(
        supercooled / soil_layer_thickness, residual_water
    )
    # The diffusivity is infinite at saturation
    relative_water = where(
        is_active & (mobile_range > wpfloat("0.0")),
        minimum(wpfloat("0.9999"), maximum(wpfloat("0.0"), mobile_water / mobile_range)),
        wpfloat("0.0"),
    )
    van_genuchten_m = pore_size_index / (pore_size_index + wpfloat("1.0"))
    relative_conductivity, relative_slope = _compute_van_genuchten_properties(
        relative_water, van_genuchten_m
    )

    layer_conductivity = ice_impedance * where(
        van_genuchten_m > wpfloat("0.0"),
        saturated_conductivity * relative_conductivity,
        wpfloat("0.0"),
    )
    conductivity = concat_where(
        KDim < 1,
        minimum(
            layer_conductivity,
            maximum(wpfloat("0.0"), (water - residual_water * soil_layer_thickness) / dtime),
        ),
        layer_conductivity,
    )
    diffusivity = where(
        (van_genuchten_m > wpfloat("0.0")) & (relative_water > wpfloat("0.0")),
        -conductivity
        * saturated_matric_potential
        * clapp_hornberger_exponent
        / mobile_range
        * relative_slope
        * ice_impedance,
        wpfloat("0.0"),
    )
    return conductivity, diffusivity, ice_impedance


@gtx.field_operator
def _compute_layer_drainage(
    soil_water: fa.CellKField[wpfloat],
    immobile_water: fa.CellKField[wpfloat],
    ice_impedance: fa.CellKField[wpfloat],
    soil_layer_thickness: fa.CellKField[wpfloat],
    porosity: fa.CellKField[wpfloat],
    field_capacity: fa.CellKField[wpfloat],
    dtime: wpfloat,
) -> tuple[fa.CellKField[wpfloat], fa.CellKField[wpfloat]]:
    """Compute the drainage and the part of it from water above field capacity, without ice."""
    # Not reduced by the ice
    saturation = porosity * soil_layer_thickness
    capacity = field_capacity * soil_layer_thickness
    drains = (saturation > capacity) & (capacity > immobile_water)
    # As in ICON, the limit is 1 m of water and not a relative amount of 1
    slow = (
        DrainageConstants.slow_drainage
        * dtime
        * minimum(wpfloat("1.0"), maximum(wpfloat("0.0"), soil_water - immobile_water))
        / (capacity - immobile_water)
    )
    excess = maximum(wpfloat("0.0"), soil_water - capacity)
    fast = where(
        drains,
        minimum(
            (DrainageConstants.max_drainage - DrainageConstants.slow_drainage)
            * dtime
            * power(
                minimum(wpfloat("1.0"), excess) / (saturation - capacity),
                DrainageConstants.drainage_exponent,
            ),
            excess,
        ),
        wpfloat("0.0"),
    )
    return where(drains, ice_impedance * (slow + fast), wpfloat("0.0")), fast


@gtx.field_operator
def _compute_transport_coefficients_above(
    conductivity: fa.CellKField[wpfloat],
    diffusivity: fa.CellKField[wpfloat],
    soil_layer_thickness: fa.CellKField[wpfloat],
) -> tuple[fa.CellKField[wpfloat], fa.CellKField[wpfloat]]:
    """Compute the percolation and the diffusion velocity [m/s] at the top of each layer."""
    is_active = soil_layer_thickness > wpfloat("0.0")
    return (
        where(is_active, conductivity(KDim - 1), wpfloat("0.0")),
        where(
            is_active,
            maximum(diffusivity, diffusivity(KDim - 1))
            / (wpfloat("0.5") * (soil_layer_thickness(KDim - 1) + soil_layer_thickness)),
            wpfloat("0.0"),
        ),
    )


@gtx.field_operator
def _compute_vertical_transport(
    soil_water: fa.CellKField[wpfloat],
    immobile_water: fa.CellKField[wpfloat],
    conductivity: fa.CellKField[wpfloat],
    diffusivity: fa.CellKField[wpfloat],
    layer_transpiration: fa.CellKField[wpfloat],
    layer_drainage: fa.CellKField[wpfloat],
    infiltration: fa.CellField[wpfloat],
    evaporation: fa.CellField[wpfloat],
    soil_layer_thickness: fa.CellKField[wpfloat],
    dtime: wpfloat,
    vertical_end: gtx.int32,
) -> fa.CellKField[wpfloat]:
    # Embedded rejects a scalar branch on an unbounded region, so the zeros are a field
    zero = wpfloat("0.0") * soil_layer_thickness
    percolation, diffusion = _compute_transport_coefficients_above(
        conductivity, diffusivity, soil_layer_thickness
    )
    percolation_above = concat_where(KDim < 1, zero, percolation)
    diffusion_above = concat_where(KDim < 1, zero, diffusion)
    percolation_below = concat_where(KDim < vertical_end - 1, percolation(KDim + 1), zero)
    diffusion_below = concat_where(KDim < vertical_end - 1, diffusion(KDim + 1), zero)
    thickness_below = concat_where(KDim < vertical_end - 1, soil_layer_thickness(KDim + 1), zero)

    is_active = soil_layer_thickness > wpfloat("0.0")
    right_hand_side = (
        percolation_above
        - percolation_below
        + (layer_transpiration - layer_drainage) / dtime
        + (soil_water - immobile_water) / dtime
    )
    mobile_content = _solve_tridiagonal_matrix_on_cells(
        -diffusion_above,
        where(
            is_active,
            diffusion_above + diffusion_below + soil_layer_thickness / dtime,
            wpfloat("1.0"),
        ),
        -diffusion_below,
        concat_where(
            KDim < 1, right_hand_side + (infiltration + evaporation) / dtime, right_hand_side
        ),
    )
    water = where(is_active, mobile_content * soil_layer_thickness + immobile_water, soil_water)
    is_lowest = is_active & (thickness_below <= wpfloat("0.0"))
    return where(is_lowest, maximum(water, wpfloat("0.0")), water)


@gtx.field_operator
def _accumulate_transport_residual(
    soil_water: fa.CellKField[wpfloat],
    transported_water: fa.CellKField[wpfloat],
    layer_transpiration: fa.CellKField[wpfloat],
    layer_drainage: fa.CellKField[wpfloat],
    infiltration: fa.CellField[wpfloat],
    evaporation: fa.CellField[wpfloat],
) -> fa.CellKField[wpfloat]:
    """Compute the water the transport has lost. The lowest layer holds the sum over the column."""
    return (
        infiltration
        + evaporation
        + _accumulate_from_top(
            soil_water - transported_water + layer_transpiration - layer_drainage
        )
    )


@gtx.scan_operator(axis=KDim, forward=False, init=(wpfloat("0.0"), wpfloat("0.0"), True))  # type: ignore[call-overload]  # typed for a scalar `init` only
def _remove_water_from_bottom(
    state_kplus1: tuple[wpfloat, wpfloat, bool],
    column_removal: wpfloat,
    water: wpfloat,
) -> tuple[wpfloat, wpfloat, bool]:
    """Remove a negative amount, first from the lowest layer. Skip layers without water."""
    removal = column_removal if state_kplus1[2] else state_kplus1[0]
    has_water = water >= wpfloat("0.0")
    return (
        minimum(removal + water, wpfloat("0.0")) if has_water else removal,
        maximum(water + removal, wpfloat("0.0")) if has_water else water,
        False,
    )


@gtx.field_operator
def _correct_transported_water(
    transported_water: fa.CellKField[wpfloat],
    transport_residual: fa.CellField[wpfloat],
) -> fa.CellKField[wpfloat]:
    """Remove the water the transport has gained. Lost water goes to the drainage instead."""
    _, water, _ = _remove_water_from_bottom(
        minimum(transport_residual, wpfloat("0.0")), transported_water
    )
    return water


@gtx.field_operator
def _evaporate_deficit_from_top_layer(
    soil_water: fa.CellKField[wpfloat],
    evaporation_deficit: fa.CellField[wpfloat],
) -> fa.CellKField[wpfloat]:
    return concat_where(
        KDim < 1,
        where(
            evaporation_deficit < wpfloat("0.0"),
            maximum(soil_water + evaporation_deficit, wpfloat("0.0")),
            soil_water,
        ),
        soil_water,
    )


@gtx.field_operator
def _compute_remaining_deficit(
    top_layer_water: fa.CellField[wpfloat],
    evaporation_deficit: fa.CellField[wpfloat],
    transpiration_deficit: fa.CellField[wpfloat],
) -> fa.CellField[wpfloat]:
    remaining_evaporation_deficit = where(
        evaporation_deficit < wpfloat("0.0"),
        minimum(top_layer_water + evaporation_deficit, wpfloat("0.0")),
        wpfloat("0.0"),
    )
    return remaining_evaporation_deficit + transpiration_deficit


@gtx.field_operator
def _accumulate_water_equivalent(
    soil_water: fa.CellKField[wpfloat],
    soil_ice: fa.CellKField[wpfloat],
) -> fa.CellKField[wpfloat]:
    return _accumulate_from_top(
        soil_water + soil_ice * (PhysicsConstants.ice_density / PhysicsConstants.water_density)
    )


@gtx.field_operator
def _remove_deficit_from_all_layers(
    soil_water: fa.CellKField[wpfloat],
    soil_ice: fa.CellKField[wpfloat],
    evapotranspiration_deficit: fa.CellField[wpfloat],
    column_water: fa.CellField[wpfloat],
) -> tuple[fa.CellKField[wpfloat], fa.CellKField[wpfloat]]:
    """Reduce water and ice by the same fraction. The energy to melt the ice is ignored."""
    has_deficit = (evapotranspiration_deficit < wpfloat("0.0")) & (column_water > wpfloat("0.0"))
    fraction = evapotranspiration_deficit / column_water
    return (
        where(has_deficit, maximum(wpfloat("0.0"), soil_water + fraction * soil_water), soil_water),
        where(has_deficit, maximum(wpfloat("0.0"), soil_ice + fraction * soil_ice), soil_ice),
    )


@gtx.scan_operator(axis=KDim, forward=False, init=(wpfloat("0.0"), wpfloat("0.0"), wpfloat("0.0")))  # type: ignore[call-overload]  # typed for a scalar `init` only
def _drain_or_pile_up_excess_water(
    state_kplus1: tuple[wpfloat, wpfloat, wpfloat],
    soil_water: wpfloat,
    saturation: wpfloat,
    max_additional_drainage: wpfloat,
) -> tuple[wpfloat, wpfloat, wpfloat]:
    """Return the overflow out of the top of the layer, the water and the additional drainage."""
    water = soil_water + state_kplus1[0]
    is_oversaturated = water > saturation
    drained = (
        minimum(water - saturation, max_additional_drainage) if is_oversaturated else wpfloat("0.0")
    )
    remaining = water - drained
    still_oversaturated = remaining > saturation
    return (
        remaining - saturation if still_oversaturated else wpfloat("0.0"),
        saturation if still_oversaturated else remaining,
        drained,
    )


@gtx.field_operator
def _limit_water_to_saturation(
    soil_water: fa.CellKField[wpfloat],
    layer_saturation: fa.CellKField[wpfloat],
    layer_drainage: fa.CellKField[wpfloat],
    fast_drainage: fa.CellKField[wpfloat],
    ice_impedance: fa.CellKField[wpfloat],
    dtime: wpfloat,
) -> tuple[fa.CellKField[wpfloat], fa.CellKField[wpfloat], fa.CellKField[wpfloat]]:
    """Return the water, the overflow out of the top of each layer and the total layer drainage."""
    max_additional_drainage = concat_where(
        KDim < 1,
        wpfloat("0.0") * ice_impedance,
        maximum(
            wpfloat("0.0"),
            (
                (DrainageConstants.max_drainage - DrainageConstants.slow_drainage) * dtime
                - fast_drainage
            )
            * ice_impedance,
        ),
    )
    overflow, water, additional_drainage = _drain_or_pile_up_excess_water(
        soil_water, layer_saturation, max_additional_drainage
    )
    # As in ICON on GPUs. On CPUs it keeps values below round-off level
    return maximum(water, wpfloat("0.0")), overflow, layer_drainage + additional_drainage


@gtx.field_operator
def _compute_runoff_and_drainage(
    surface_runoff: fa.CellField[wpfloat],
    overflow: fa.CellField[wpfloat],
    column_drainage: fa.CellField[wpfloat],
    transport_residual: fa.CellField[wpfloat],
    dtime: wpfloat,
) -> tuple[fa.CellField[wpfloat], fa.CellField[wpfloat], fa.CellField[wpfloat]]:
    """Convert from m per time step to kg/(m^2 s). The residual stays in m."""
    return (
        (surface_runoff + overflow) * PhysicsConstants.water_density / dtime,
        (column_drainage + maximum(transport_residual, wpfloat("0.0")))
        * PhysicsConstants.water_density
        / dtime,
        transport_residual,
    )


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def compute_root_depth(
    root_layer_thickness: fa.CellKField[wpfloat],
    root_depth: fa.CellKField[wpfloat],
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
    vertical_start: gtx.int32,
    vertical_end: gtx.int32,
) -> None:
    """The result is on the lowest layer."""
    _accumulate_from_top(
        summand=root_layer_thickness,
        out=root_depth,
        domain={
            CellDim: (horizontal_start, horizontal_end),
            KDim: (vertical_start, vertical_end),
        },
    )


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def compute_water_capacities(
    soil_layer_thickness: fa.CellKField[wpfloat],
    porosity: fa.CellKField[wpfloat],
    field_capacity: fa.CellKField[wpfloat],
    residual_water: fa.CellKField[wpfloat],
    soil_water: fa.CellKField[wpfloat],
    soil_ice: fa.CellKField[wpfloat],
    max_supercooled_water: fa.CellKField[wpfloat],
    layer_saturation: fa.CellKField[wpfloat],
    layer_field_capacity: fa.CellKField[wpfloat],
    immobile_water: fa.CellKField[wpfloat],
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
    vertical_start: gtx.int32,
    vertical_end: gtx.int32,
) -> None:
    _compute_water_capacities(
        soil_layer_thickness=soil_layer_thickness,
        porosity=porosity,
        field_capacity=field_capacity,
        residual_water=residual_water,
        soil_water=soil_water,
        soil_ice=soil_ice,
        max_supercooled_water=max_supercooled_water,
        out=(layer_saturation, layer_field_capacity, immobile_water),
        domain={
            CellDim: (horizontal_start, horizontal_end),
            KDim: (vertical_start, vertical_end),
        },
    )


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def limit_evaporation_to_top_layer(
    soil_evapotranspiration: fa.CellField[wpfloat],
    transpiration: fa.CellField[wpfloat],
    top_layer_water: fa.CellField[wpfloat],
    dtime: wpfloat,
    evaporation: fa.CellField[wpfloat],
    evaporation_deficit: fa.CellField[wpfloat],
    transpiration_per_step: fa.CellField[wpfloat],
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
) -> None:
    _limit_evaporation_to_top_layer(
        soil_evapotranspiration=soil_evapotranspiration,
        transpiration=transpiration,
        top_layer_water=top_layer_water,
        dtime=dtime,
        out=(evaporation, evaporation_deficit, transpiration_per_step),
        domain={CellDim: (horizontal_start, horizontal_end)},
    )


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def distribute_transpiration_over_roots(
    soil_water: fa.CellKField[wpfloat],
    layer_field_capacity: fa.CellKField[wpfloat],
    soil_layer_thickness: fa.CellKField[wpfloat],
    root_layer_thickness: fa.CellKField[wpfloat],
    root_depth: fa.CellField[wpfloat],
    evaporation: fa.CellField[wpfloat],
    evaporation_deficit: fa.CellField[wpfloat],
    transpiration: fa.CellField[wpfloat],
    wilting_soil_water_fraction: wpfloat,
    layer_transpiration: fa.CellKField[wpfloat],
    layer_deficit: fa.CellKField[wpfloat],
    remaining_water: fa.CellKField[wpfloat],
    transpiration_deficit: fa.CellKField[wpfloat],
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
    vertical_start: gtx.int32,
    vertical_end: gtx.int32,
) -> None:
    """The deficit of the column is on the lowest layer."""
    _distribute_transpiration_over_roots(
        soil_water=soil_water,
        layer_field_capacity=layer_field_capacity,
        soil_layer_thickness=soil_layer_thickness,
        root_layer_thickness=root_layer_thickness,
        root_depth=root_depth,
        evaporation=evaporation,
        evaporation_deficit=evaporation_deficit,
        transpiration=transpiration,
        wilting_soil_water_fraction=wilting_soil_water_fraction,
        out=(layer_transpiration, layer_deficit, remaining_water),
        domain={
            CellDim: (horizontal_start, horizontal_end),
            KDim: (vertical_start, vertical_end),
        },
    )
    _accumulate_transpiration_deficit(
        layer_deficit=layer_deficit,
        root_depth=root_depth,
        transpiration=transpiration,
        out=transpiration_deficit,
        domain={
            CellDim: (horizontal_start, horizontal_end),
            KDim: (vertical_start, vertical_end),
        },
    )


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def transpire_deficit_from_other_layers(
    layer_transpiration: fa.CellKField[wpfloat],
    transpiration_deficit: fa.CellField[wpfloat],
    remaining_water: fa.CellKField[wpfloat],
    layer_field_capacity: fa.CellKField[wpfloat],
    wilting_soil_water_fraction: wpfloat,
    remaining_deficit: fa.CellKField[wpfloat],
    new_layer_transpiration: fa.CellKField[wpfloat],
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
    vertical_start: gtx.int32,
    vertical_end: gtx.int32,
) -> None:
    """The remaining deficit of the column is on the lowest layer."""
    _transpire_deficit_from_other_layers(
        layer_transpiration=layer_transpiration,
        transpiration_deficit=transpiration_deficit,
        remaining_water=remaining_water,
        layer_field_capacity=layer_field_capacity,
        wilting_soil_water_fraction=wilting_soil_water_fraction,
        out=(remaining_deficit, new_layer_transpiration),
        domain={
            CellDim: (horizontal_start, horizontal_end),
            KDim: (vertical_start, vertical_end),
        },
    )


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def compute_hydraulic_properties(
    soil_water: fa.CellKField[wpfloat],
    infiltration: fa.CellField[wpfloat],
    soil_ice: fa.CellKField[wpfloat],
    max_supercooled_water: fa.CellKField[wpfloat],
    soil_layer_thickness: fa.CellKField[wpfloat],
    porosity: fa.CellKField[wpfloat],
    residual_water: fa.CellKField[wpfloat],
    saturated_conductivity: fa.CellKField[wpfloat],
    saturated_matric_potential: fa.CellKField[wpfloat],
    clapp_hornberger_exponent: fa.CellKField[wpfloat],
    pore_size_index: fa.CellKField[wpfloat],
    dtime: wpfloat,
    conductivity: fa.CellKField[wpfloat],
    diffusivity: fa.CellKField[wpfloat],
    ice_impedance: fa.CellKField[wpfloat],
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
    vertical_start: gtx.int32,
    vertical_end: gtx.int32,
) -> None:
    _compute_hydraulic_properties(
        soil_water=soil_water,
        infiltration=infiltration,
        soil_ice=soil_ice,
        max_supercooled_water=max_supercooled_water,
        soil_layer_thickness=soil_layer_thickness,
        porosity=porosity,
        residual_water=residual_water,
        saturated_conductivity=saturated_conductivity,
        saturated_matric_potential=saturated_matric_potential,
        clapp_hornberger_exponent=clapp_hornberger_exponent,
        pore_size_index=pore_size_index,
        dtime=dtime,
        out=(conductivity, diffusivity, ice_impedance),
        domain={
            CellDim: (horizontal_start, horizontal_end),
            KDim: (vertical_start, vertical_end),
        },
    )


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def compute_layer_drainage(
    soil_water: fa.CellKField[wpfloat],
    immobile_water: fa.CellKField[wpfloat],
    ice_impedance: fa.CellKField[wpfloat],
    soil_layer_thickness: fa.CellKField[wpfloat],
    porosity: fa.CellKField[wpfloat],
    field_capacity: fa.CellKField[wpfloat],
    dtime: wpfloat,
    layer_drainage: fa.CellKField[wpfloat],
    fast_drainage: fa.CellKField[wpfloat],
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
    vertical_start: gtx.int32,
    vertical_end: gtx.int32,
) -> None:
    _compute_layer_drainage(
        soil_water=soil_water,
        immobile_water=immobile_water,
        ice_impedance=ice_impedance,
        soil_layer_thickness=soil_layer_thickness,
        porosity=porosity,
        field_capacity=field_capacity,
        dtime=dtime,
        out=(layer_drainage, fast_drainage),
        domain={
            CellDim: (horizontal_start, horizontal_end),
            KDim: (vertical_start, vertical_end),
        },
    )


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def compute_vertical_transport(
    soil_water: fa.CellKField[wpfloat],
    immobile_water: fa.CellKField[wpfloat],
    conductivity: fa.CellKField[wpfloat],
    diffusivity: fa.CellKField[wpfloat],
    layer_transpiration: fa.CellKField[wpfloat],
    layer_drainage: fa.CellKField[wpfloat],
    infiltration: fa.CellField[wpfloat],
    evaporation: fa.CellField[wpfloat],
    soil_layer_thickness: fa.CellKField[wpfloat],
    dtime: wpfloat,
    transported_water: fa.CellKField[wpfloat],
    transport_residual: fa.CellKField[wpfloat],
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
    vertical_start: gtx.int32,
    vertical_end: gtx.int32,
) -> None:
    """The residual of the column is on the lowest layer."""
    _compute_vertical_transport(
        soil_water=soil_water,
        immobile_water=immobile_water,
        conductivity=conductivity,
        diffusivity=diffusivity,
        layer_transpiration=layer_transpiration,
        layer_drainage=layer_drainage,
        infiltration=infiltration,
        evaporation=evaporation,
        soil_layer_thickness=soil_layer_thickness,
        dtime=dtime,
        vertical_end=vertical_end,
        out=transported_water,
        domain={
            CellDim: (horizontal_start, horizontal_end),
            KDim: (vertical_start, vertical_end),
        },
    )
    _accumulate_transport_residual(
        soil_water=soil_water,
        transported_water=transported_water,
        layer_transpiration=layer_transpiration,
        layer_drainage=layer_drainage,
        infiltration=infiltration,
        evaporation=evaporation,
        out=transport_residual,
        domain={
            CellDim: (horizontal_start, horizontal_end),
            KDim: (vertical_start, vertical_end),
        },
    )


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def correct_transported_water(
    transported_water: fa.CellKField[wpfloat],
    transport_residual: fa.CellField[wpfloat],
    corrected_water: fa.CellKField[wpfloat],
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
    vertical_start: gtx.int32,
    vertical_end: gtx.int32,
) -> None:
    _correct_transported_water(
        transported_water=transported_water,
        transport_residual=transport_residual,
        out=corrected_water,
        domain={
            CellDim: (horizontal_start, horizontal_end),
            KDim: (vertical_start, vertical_end),
        },
    )


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def evaporate_deficit_from_top_layer(
    soil_water: fa.CellKField[wpfloat],
    soil_ice: fa.CellKField[wpfloat],
    top_layer_water: fa.CellField[wpfloat],
    evaporation_deficit: fa.CellField[wpfloat],
    transpiration_deficit: fa.CellField[wpfloat],
    new_soil_water: fa.CellKField[wpfloat],
    column_water: fa.CellKField[wpfloat],
    evapotranspiration_deficit: fa.CellField[wpfloat],
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
    vertical_start: gtx.int32,
    vertical_end: gtx.int32,
) -> None:
    """The water of the column, with the ice, is on the lowest layer."""
    _evaporate_deficit_from_top_layer(
        soil_water=soil_water,
        evaporation_deficit=evaporation_deficit,
        out=new_soil_water,
        domain={
            CellDim: (horizontal_start, horizontal_end),
            KDim: (vertical_start, vertical_end),
        },
    )
    _accumulate_water_equivalent(
        soil_water=new_soil_water,
        soil_ice=soil_ice,
        out=column_water,
        domain={
            CellDim: (horizontal_start, horizontal_end),
            KDim: (vertical_start, vertical_end),
        },
    )
    _compute_remaining_deficit(
        top_layer_water=top_layer_water,
        evaporation_deficit=evaporation_deficit,
        transpiration_deficit=transpiration_deficit,
        out=evapotranspiration_deficit,
        domain={CellDim: (horizontal_start, horizontal_end)},
    )


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def remove_deficit_from_all_layers(
    soil_water: fa.CellKField[wpfloat],
    soil_ice: fa.CellKField[wpfloat],
    evapotranspiration_deficit: fa.CellField[wpfloat],
    column_water: fa.CellField[wpfloat],
    new_soil_water: fa.CellKField[wpfloat],
    new_soil_ice: fa.CellKField[wpfloat],
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
    vertical_start: gtx.int32,
    vertical_end: gtx.int32,
) -> None:
    _remove_deficit_from_all_layers(
        soil_water=soil_water,
        soil_ice=soil_ice,
        evapotranspiration_deficit=evapotranspiration_deficit,
        column_water=column_water,
        out=(new_soil_water, new_soil_ice),
        domain={
            CellDim: (horizontal_start, horizontal_end),
            KDim: (vertical_start, vertical_end),
        },
    )


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def limit_water_to_saturation(
    soil_water: fa.CellKField[wpfloat],
    layer_saturation: fa.CellKField[wpfloat],
    layer_drainage: fa.CellKField[wpfloat],
    fast_drainage: fa.CellKField[wpfloat],
    ice_impedance: fa.CellKField[wpfloat],
    dtime: wpfloat,
    new_soil_water: fa.CellKField[wpfloat],
    overflow: fa.CellKField[wpfloat],
    new_layer_drainage: fa.CellKField[wpfloat],
    column_drainage: fa.CellKField[wpfloat],
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
    vertical_start: gtx.int32,
    vertical_end: gtx.int32,
) -> None:
    """The overflow of the column is on the top layer, its drainage on the lowest layer."""
    _limit_water_to_saturation(
        soil_water=soil_water,
        layer_saturation=layer_saturation,
        layer_drainage=layer_drainage,
        fast_drainage=fast_drainage,
        ice_impedance=ice_impedance,
        dtime=dtime,
        out=(new_soil_water, overflow, new_layer_drainage),
        domain={
            CellDim: (horizontal_start, horizontal_end),
            KDim: (vertical_start, vertical_end),
        },
    )
    _accumulate_from_top(
        summand=new_layer_drainage,
        out=column_drainage,
        domain={
            CellDim: (horizontal_start, horizontal_end),
            KDim: (vertical_start, vertical_end),
        },
    )


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def compute_runoff_and_drainage(
    surface_runoff: fa.CellField[wpfloat],
    overflow: fa.CellField[wpfloat],
    column_drainage: fa.CellField[wpfloat],
    transport_residual: fa.CellField[wpfloat],
    dtime: wpfloat,
    runoff: fa.CellField[wpfloat],
    drainage: fa.CellField[wpfloat],
    new_transport_residual: fa.CellField[wpfloat],
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
) -> None:
    _compute_runoff_and_drainage(
        surface_runoff=surface_runoff,
        overflow=overflow,
        column_drainage=column_drainage,
        transport_residual=transport_residual,
        dtime=dtime,
        out=(runoff, drainage, new_transport_residual),
        domain={CellDim: (horizontal_start, horizontal_end)},
    )
