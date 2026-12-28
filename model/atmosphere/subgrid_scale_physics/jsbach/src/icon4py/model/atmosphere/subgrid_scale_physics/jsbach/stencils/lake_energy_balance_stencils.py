# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
import gt4py.next as gtx
from gt4py.next import maximum, minimum, where

from icon4py.model.common import field_type_aliases as fa
from icon4py.model.common.constants import PhysicsConstants
from icon4py.model.common.dimension import CellDim
from icon4py.model.common.math.operators import _compute_weighted_sum_on_cell
from icon4py.model.common.physics.thermodynamics.compute_moisture import _specific_humidity_on_cells
from icon4py.model.common.physics.thermodynamics.compute_pressure import (
    _sat_pres_ice_on_cells,
    _sat_pres_water_on_cells,
)
from icon4py.model.common.type_alias import wpfloat


@gtx.field_operator
def _compute_water_temperature(
    water_temperature: fa.CellField[wpfloat],
    ice_fraction: fa.CellField[wpfloat],
    ice_formation_heat_flux: fa.CellField[wpfloat],
    water_net_radiation: fa.CellField[wpfloat],
    water_latent_heat_flux: fa.CellField[wpfloat],
    water_sensible_heat_flux: fa.CellField[wpfloat],
    mixed_layer_depth: wpfloat,
    min_ice_thickness: wpfloat,
    dtime: wpfloat,
) -> tuple[fa.CellField[wpfloat], fa.CellField[wpfloat], fa.CellField[bool]]:
    """Return the temperature, the cooling below the freezing point and where it forms ice."""
    heat_capacity = PhysicsConstants.water_density * PhysicsConstants.cpl * mixed_layer_depth
    ice_formation_temperature = (
        PhysicsConstants.tmelt
        - min_ice_thickness
        * PhysicsConstants.ice_density
        * PhysicsConstants.lh_fusion
        / heat_capacity
    )
    is_open = ice_fraction <= wpfloat("0.5")
    preliminary_temperature = (
        water_temperature
        + dtime
        * (
            water_net_radiation
            + water_latent_heat_flux
            + water_sensible_heat_flux
            + ice_formation_heat_flux
        )
        / heat_capacity
    )
    return (
        where(is_open, maximum(preliminary_temperature, PhysicsConstants.tmelt), water_temperature),
        where(
            is_open,
            minimum(preliminary_temperature - PhysicsConstants.tmelt, wpfloat("0.0"))
            * heat_capacity
            / dtime,
            ice_formation_heat_flux,
        ),
        is_open & (preliminary_temperature <= ice_formation_temperature),
    )


@gtx.field_operator
def _compute_ice_thickness(
    ice_thickness: fa.CellField[wpfloat],
    ice_fraction: fa.CellField[wpfloat],
    forms_ice: fa.CellField[bool],
    formation_heat_flux: fa.CellField[wpfloat],
    ice_conductive_heat_flux: fa.CellField[wpfloat],
    ice_melt_heat_flux: fa.CellField[wpfloat],
    ice_latent_heat_flux: fa.CellField[wpfloat],
    ice_snow_fraction: fa.CellField[wpfloat],
    min_ice_thickness: wpfloat,
    dtime: wpfloat,
) -> tuple[
    fa.CellField[wpfloat], fa.CellField[wpfloat], fa.CellField[wpfloat], fa.CellField[wpfloat]
]:
    """
    Return thickness, fraction, cooling that has not formed ice and melting not done yet.

    The ice never gets thinner than the minimum. The missing melting is kept for the ice
    temperature. ICON drops the heat that is left when all ice has melted.
    """
    has_ice = ice_thickness >= min_ice_thickness
    changed_thickness = ice_thickness + dtime / PhysicsConstants.ice_density * (
        (ice_conductive_heat_flux - ice_melt_heat_flux) / PhysicsConstants.lh_fusion
        + (wpfloat("1.0") - ice_snow_fraction)
        * ice_latent_heat_flux
        / PhysicsConstants.lh_sublimate
    )
    is_gone = changed_thickness <= wpfloat("0.0")
    is_too_thin = (~is_gone) & (changed_thickness < min_ice_thickness)
    old_ice_thickness = where(
        is_gone, wpfloat("0.0"), maximum(changed_thickness, min_ice_thickness)
    )
    old_ice_fraction = where(is_gone, wpfloat("0.0"), wpfloat("1.0"))
    return (
        where(
            forms_ice,
            -formation_heat_flux
            * dtime
            / (PhysicsConstants.ice_density * PhysicsConstants.lh_fusion),
            where(has_ice, old_ice_thickness, ice_thickness),
        ),
        where(forms_ice, wpfloat("1.0"), where(has_ice, old_ice_fraction, ice_fraction)),
        where(forms_ice, wpfloat("0.0"), formation_heat_flux),
        where(
            (~forms_ice) & has_ice & is_too_thin,
            PhysicsConstants.ice_density
            * PhysicsConstants.lh_fusion
            * (min_ice_thickness - changed_thickness)
            / dtime,
            wpfloat("0.0"),
        ),
    )


@gtx.field_operator
def _compute_lake_water_and_ice_thickness(
    water_temperature: fa.CellField[wpfloat],
    ice_fraction: fa.CellField[wpfloat],
    ice_thickness: fa.CellField[wpfloat],
    ice_formation_heat_flux: fa.CellField[wpfloat],
    ice_conductive_heat_flux: fa.CellField[wpfloat],
    ice_melt_heat_flux: fa.CellField[wpfloat],
    water_net_radiation: fa.CellField[wpfloat],
    water_latent_heat_flux: fa.CellField[wpfloat],
    water_sensible_heat_flux: fa.CellField[wpfloat],
    ice_latent_heat_flux: fa.CellField[wpfloat],
    ice_snow_fraction: fa.CellField[wpfloat],
    mixed_layer_depth: wpfloat,
    min_ice_thickness: wpfloat,
    dtime: wpfloat,
) -> tuple[
    fa.CellField[wpfloat],
    fa.CellField[wpfloat],
    fa.CellField[wpfloat],
    fa.CellField[wpfloat],
    fa.CellField[wpfloat],
]:
    new_water_temperature, formation_heat_flux, forms_ice = _compute_water_temperature(
        water_temperature=water_temperature,
        ice_fraction=ice_fraction,
        ice_formation_heat_flux=ice_formation_heat_flux,
        water_net_radiation=water_net_radiation,
        water_latent_heat_flux=water_latent_heat_flux,
        water_sensible_heat_flux=water_sensible_heat_flux,
        mixed_layer_depth=mixed_layer_depth,
        min_ice_thickness=min_ice_thickness,
        dtime=dtime,
    )
    new_ice_thickness, new_ice_fraction, new_formation_heat_flux, unrealized_melt_heat_flux = (
        _compute_ice_thickness(
            ice_thickness=ice_thickness,
            ice_fraction=ice_fraction,
            forms_ice=forms_ice,
            formation_heat_flux=formation_heat_flux,
            ice_conductive_heat_flux=ice_conductive_heat_flux,
            ice_melt_heat_flux=ice_melt_heat_flux,
            ice_latent_heat_flux=ice_latent_heat_flux,
            ice_snow_fraction=ice_snow_fraction,
            min_ice_thickness=min_ice_thickness,
            dtime=dtime,
        )
    )
    return (
        new_water_temperature,
        new_ice_thickness,
        new_ice_fraction,
        new_formation_heat_flux,
        unrealized_melt_heat_flux,
    )


@gtx.field_operator
def _compute_ice_heat_response(
    ice_thickness: fa.CellField[wpfloat],
    ice_snow: fa.CellField[wpfloat],
    min_ice_thickness: wpfloat,
    dtime: wpfloat,
) -> tuple[fa.CellField[wpfloat], fa.CellField[wpfloat]]:
    """Return heat capacity per time step and conductance of the ice with its snow [W/(m^2 K)]."""
    heat_capacity = (
        PhysicsConstants.ice_density * PhysicsConstants.ci * min_ice_thickness
        + PhysicsConstants.water_density * PhysicsConstants.cs * ice_snow
    )
    effective_thickness = (
        ice_thickness
        + PhysicsConstants.heat_conductivity_ice
        / PhysicsConstants.heat_conductivity_snow
        * (PhysicsConstants.water_density / PhysicsConstants.snow_density)
        * ice_snow
    )
    return heat_capacity / dtime, PhysicsConstants.heat_conductivity_ice / effective_thickness


@gtx.field_operator
def _compute_lake_ice_temperature(
    ice_temperature: fa.CellField[wpfloat],
    ice_snow: fa.CellField[wpfloat],
    new_ice_thickness: fa.CellField[wpfloat],
    unrealized_melt_heat_flux: fa.CellField[wpfloat],
    ice_net_radiation: fa.CellField[wpfloat],
    ice_latent_heat_flux: fa.CellField[wpfloat],
    ice_sensible_heat_flux: fa.CellField[wpfloat],
    snowfall: fa.CellField[wpfloat],
    ice_snow_fraction: fa.CellField[wpfloat],
    min_ice_thickness: wpfloat,
    dtime: wpfloat,
) -> tuple[
    fa.CellField[wpfloat], fa.CellField[wpfloat], fa.CellField[wpfloat], fa.CellField[wpfloat]
]:
    """Return ice temperature, snow, conductive and melt heat flux. The snow melts first."""
    capacity, conductance = _compute_ice_heat_response(
        ice_thickness=new_ice_thickness,
        ice_snow=ice_snow,
        min_ice_thickness=min_ice_thickness,
        dtime=dtime,
    )
    preliminary_temperature = (
        ice_net_radiation
        + ice_latent_heat_flux
        + ice_sensible_heat_flux
        + unrealized_melt_heat_flux
        + capacity * ice_temperature
        + conductance * PhysicsConstants.tmelt
    ) / (capacity + conductance)
    preliminary_snow = maximum(
        ice_snow
        + dtime
        / PhysicsConstants.water_density
        * (snowfall + ice_snow_fraction * ice_latent_heat_flux / PhysicsConstants.lh_sublimate),
        wpfloat("0.0"),
    )

    excess_heat_flux = (capacity + conductance) * maximum(
        preliminary_temperature - PhysicsConstants.tmelt, wpfloat("0.0")
    )
    melted_snow = minimum(
        preliminary_snow,
        dtime * excess_heat_flux / PhysicsConstants.lh_fusion / PhysicsConstants.water_density,
    )
    remaining_snow = preliminary_snow - melted_snow
    temperature_after_snow_melt = preliminary_temperature - (
        melted_snow * PhysicsConstants.water_density * PhysicsConstants.lh_fusion / dtime
    ) / (capacity + conductance)

    # Without melting, ICON keeps the heat capacity and conductance of the old snow
    new_capacity, new_conductance = _compute_ice_heat_response(
        ice_thickness=new_ice_thickness,
        ice_snow=where(melted_snow > wpfloat("0.0"), remaining_snow, ice_snow),
        min_ice_thickness=min_ice_thickness,
        dtime=dtime,
    )
    new_ice_temperature = minimum(temperature_after_snow_melt, PhysicsConstants.tmelt)
    has_ice = new_ice_thickness >= min_ice_thickness
    return (
        where(has_ice, new_ice_temperature, PhysicsConstants.tmelt),
        where(has_ice, remaining_snow, wpfloat("0.0")),
        where(
            has_ice,
            new_conductance * (PhysicsConstants.tmelt - new_ice_temperature),
            wpfloat("0.0"),
        ),
        where(
            has_ice,
            (new_capacity + new_conductance) * (temperature_after_snow_melt - new_ice_temperature),
            wpfloat("0.0"),
        ),
    )


@gtx.field_operator
def _compute_lake_saturation_humidities(
    water_temperature: fa.CellField[wpfloat],
    ice_temperature: fa.CellField[wpfloat],
    ice_fraction: fa.CellField[wpfloat],
    surface_pressure: fa.CellField[wpfloat],
) -> tuple[fa.CellField[wpfloat], fa.CellField[wpfloat], fa.CellField[wpfloat]]:
    over_water = _specific_humidity_on_cells(
        _sat_pres_water_on_cells(water_temperature), surface_pressure
    )
    over_ice = _specific_humidity_on_cells(
        _sat_pres_ice_on_cells(ice_temperature), surface_pressure
    )
    return (
        over_water,
        over_ice,
        _compute_weighted_sum_on_cell(
            over_water, over_ice, wpfloat("1.0") - ice_fraction, ice_fraction
        ),
    )


@gtx.field_operator
def _compute_lake_surface_temperatures(
    water_temperature: fa.CellField[wpfloat],
    ice_temperature: fa.CellField[wpfloat],
    ice_fraction: fa.CellField[wpfloat],
    heat_interpolation_factor_2m: fa.CellField[wpfloat],
) -> tuple[
    fa.CellField[wpfloat],
    fa.CellField[wpfloat],
    fa.CellField[wpfloat],
    fa.CellField[wpfloat],
    fa.CellField[wpfloat],
    fa.CellField[wpfloat],
]:
    water_fraction = wpfloat("1.0") - ice_fraction
    surface_temperature = _compute_weighted_sum_on_cell(
        water_temperature, ice_temperature, water_fraction, ice_fraction
    )
    temperature_pow4 = _compute_weighted_sum_on_cell(
        water_temperature**4, ice_temperature**4, water_fraction, ice_fraction
    )
    return (
        surface_temperature,
        temperature_pow4,
        temperature_pow4,
        surface_temperature * heat_interpolation_factor_2m,
        PhysicsConstants.cvd * water_temperature,
        PhysicsConstants.cvd * ice_temperature,
    )


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def compute_lake_water_and_ice_thickness(
    water_temperature: fa.CellField[wpfloat],
    ice_fraction: fa.CellField[wpfloat],
    ice_thickness: fa.CellField[wpfloat],
    ice_formation_heat_flux: fa.CellField[wpfloat],
    ice_conductive_heat_flux: fa.CellField[wpfloat],
    ice_melt_heat_flux: fa.CellField[wpfloat],
    water_net_radiation: fa.CellField[wpfloat],
    water_latent_heat_flux: fa.CellField[wpfloat],
    water_sensible_heat_flux: fa.CellField[wpfloat],
    ice_latent_heat_flux: fa.CellField[wpfloat],
    ice_snow_fraction: fa.CellField[wpfloat],
    mixed_layer_depth: wpfloat,
    min_ice_thickness: wpfloat,
    dtime: wpfloat,
    new_water_temperature: fa.CellField[wpfloat],
    new_ice_thickness: fa.CellField[wpfloat],
    new_ice_fraction: fa.CellField[wpfloat],
    new_ice_formation_heat_flux: fa.CellField[wpfloat],
    unrealized_melt_heat_flux: fa.CellField[wpfloat],
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
) -> None:
    _compute_lake_water_and_ice_thickness(
        water_temperature=water_temperature,
        ice_fraction=ice_fraction,
        ice_thickness=ice_thickness,
        ice_formation_heat_flux=ice_formation_heat_flux,
        ice_conductive_heat_flux=ice_conductive_heat_flux,
        ice_melt_heat_flux=ice_melt_heat_flux,
        water_net_radiation=water_net_radiation,
        water_latent_heat_flux=water_latent_heat_flux,
        water_sensible_heat_flux=water_sensible_heat_flux,
        ice_latent_heat_flux=ice_latent_heat_flux,
        ice_snow_fraction=ice_snow_fraction,
        mixed_layer_depth=mixed_layer_depth,
        min_ice_thickness=min_ice_thickness,
        dtime=dtime,
        out=(
            new_water_temperature,
            new_ice_thickness,
            new_ice_fraction,
            new_ice_formation_heat_flux,
            unrealized_melt_heat_flux,
        ),
        domain={CellDim: (horizontal_start, horizontal_end)},
    )


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def compute_lake_ice_temperature(
    ice_temperature: fa.CellField[wpfloat],
    ice_snow: fa.CellField[wpfloat],
    new_ice_thickness: fa.CellField[wpfloat],
    unrealized_melt_heat_flux: fa.CellField[wpfloat],
    ice_net_radiation: fa.CellField[wpfloat],
    ice_latent_heat_flux: fa.CellField[wpfloat],
    ice_sensible_heat_flux: fa.CellField[wpfloat],
    snowfall: fa.CellField[wpfloat],
    ice_snow_fraction: fa.CellField[wpfloat],
    min_ice_thickness: wpfloat,
    dtime: wpfloat,
    new_ice_temperature: fa.CellField[wpfloat],
    new_ice_snow: fa.CellField[wpfloat],
    new_ice_conductive_heat_flux: fa.CellField[wpfloat],
    new_ice_melt_heat_flux: fa.CellField[wpfloat],
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
) -> None:
    _compute_lake_ice_temperature(
        ice_temperature=ice_temperature,
        ice_snow=ice_snow,
        new_ice_thickness=new_ice_thickness,
        unrealized_melt_heat_flux=unrealized_melt_heat_flux,
        ice_net_radiation=ice_net_radiation,
        ice_latent_heat_flux=ice_latent_heat_flux,
        ice_sensible_heat_flux=ice_sensible_heat_flux,
        snowfall=snowfall,
        ice_snow_fraction=ice_snow_fraction,
        min_ice_thickness=min_ice_thickness,
        dtime=dtime,
        out=(
            new_ice_temperature,
            new_ice_snow,
            new_ice_conductive_heat_flux,
            new_ice_melt_heat_flux,
        ),
        domain={CellDim: (horizontal_start, horizontal_end)},
    )


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def compute_lake_balance(
    water_temperature: fa.CellField[wpfloat],
    ice_temperature: fa.CellField[wpfloat],
    ice_fraction: fa.CellField[wpfloat],
    surface_pressure: fa.CellField[wpfloat],
    heat_interpolation_factor_2m: fa.CellField[wpfloat],
    water_saturation_humidity: fa.CellField[wpfloat],
    ice_saturation_humidity: fa.CellField[wpfloat],
    saturation_humidity: fa.CellField[wpfloat],
    surface_temperature: fa.CellField[wpfloat],
    radiative_temperature_pow4: fa.CellField[wpfloat],
    effective_temperature_pow4: fa.CellField[wpfloat],
    temperature_interpolation_term: fa.CellField[wpfloat],
    water_static_energy: fa.CellField[wpfloat],
    ice_static_energy: fa.CellField[wpfloat],
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
) -> None:
    _compute_lake_saturation_humidities(
        water_temperature=water_temperature,
        ice_temperature=ice_temperature,
        ice_fraction=ice_fraction,
        surface_pressure=surface_pressure,
        out=(water_saturation_humidity, ice_saturation_humidity, saturation_humidity),
        domain={CellDim: (horizontal_start, horizontal_end)},
    )
    _compute_lake_surface_temperatures(
        water_temperature=water_temperature,
        ice_temperature=ice_temperature,
        ice_fraction=ice_fraction,
        heat_interpolation_factor_2m=heat_interpolation_factor_2m,
        out=(
            surface_temperature,
            radiative_temperature_pow4,
            effective_temperature_pow4,
            temperature_interpolation_term,
            water_static_energy,
            ice_static_energy,
        ),
        domain={CellDim: (horizontal_start, horizontal_end)},
    )
