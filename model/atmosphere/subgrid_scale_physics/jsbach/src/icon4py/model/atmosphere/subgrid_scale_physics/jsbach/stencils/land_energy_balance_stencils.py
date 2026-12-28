# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
import gt4py.next as gtx
from gt4py.next import abs, broadcast, maximum, minimum, where  # noqa: A004

from icon4py.model.atmosphere.subgrid_scale_physics.jsbach.constants import SnowConstants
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
def _fill_empty_tile(
    surface_temperature: fa.CellField[wpfloat], tile_fraction: fa.CellField[wpfloat]
) -> fa.CellField[wpfloat]:
    """Keep the temperature finite where the tile is empty, for the average over the tiles."""
    return where(tile_fraction > wpfloat("0.0"), surface_temperature, wpfloat("280.0"))


@gtx.field_operator
def _compute_glacier_saturation(
    surface_temperature: fa.CellField[wpfloat],
    tile_fraction: fa.CellField[wpfloat],
    surface_pressure: fa.CellField[wpfloat],
) -> tuple[fa.CellField[wpfloat], fa.CellField[wpfloat], fa.CellField[wpfloat]]:
    old_temperature = _fill_empty_tile(surface_temperature, tile_fraction)
    saturation_humidity = _specific_humidity_on_cells(
        _sat_pres_ice_on_cells(old_temperature), surface_pressure
    )
    warmer_saturation_humidity = _specific_humidity_on_cells(
        _sat_pres_ice_on_cells(old_temperature + wpfloat("0.001")), surface_pressure
    )
    return (
        old_temperature,
        saturation_humidity,
        (warmer_saturation_humidity - saturation_humidity) * wpfloat("1000.0"),
    )


@gtx.field_operator
def _compute_vegetation_saturation(
    surface_temperature: fa.CellField[wpfloat],
    tile_fraction: fa.CellField[wpfloat],
    surface_pressure: fa.CellField[wpfloat],
) -> tuple[fa.CellField[wpfloat], fa.CellField[wpfloat], fa.CellField[wpfloat]]:
    """Over water, also below freezing, as in ICON."""
    old_temperature = _fill_empty_tile(surface_temperature, tile_fraction)
    saturation_humidity = _specific_humidity_on_cells(
        _sat_pres_water_on_cells(old_temperature), surface_pressure
    )
    warmer_saturation_humidity = _specific_humidity_on_cells(
        _sat_pres_water_on_cells(old_temperature + wpfloat("0.001")), surface_pressure
    )
    return (
        old_temperature,
        saturation_humidity,
        (warmer_saturation_humidity - saturation_humidity) * wpfloat("1000.0"),
    )


@gtx.field_operator
def _compute_phase_change_limits(
    ground_snow: fa.CellField[wpfloat],
    top_soil_water: fa.CellField[wpfloat],
    top_max_supercooled_water: fa.CellField[wpfloat],
    top_soil_ice: fa.CellField[wpfloat],
) -> tuple[fa.CellField[wpfloat], fa.CellField[wpfloat]]:
    """Only the snow can melt where there is enough of it, otherwise also the upper soil layer."""
    has_snow_layer = (
        ground_snow * PhysicsConstants.water_density / PhysicsConstants.snow_density
        > SnowConstants.min_depth
    )
    freezable_water = maximum(top_soil_water - top_max_supercooled_water, wpfloat("0.0"))
    ice_water_equivalent = top_soil_ice * (
        PhysicsConstants.ice_density / PhysicsConstants.water_density
    )
    heat_per_depth = PhysicsConstants.water_density * PhysicsConstants.lh_fusion
    return (
        where(has_snow_layer, wpfloat("0.0"), freezable_water * heat_per_depth),
        -where(has_snow_layer, ground_snow, ground_snow + ice_water_equivalent) * heat_per_depth,
    )


@gtx.field_operator
def _compute_ground_forcing(
    ground_heat_flux: fa.CellField[wpfloat],
    residual_phase_change_heat: fa.CellField[wpfloat],
    dtime: wpfloat,
) -> fa.CellField[wpfloat]:
    return ground_heat_flux + residual_phase_change_heat / dtime


@gtx.field_operator
def _solve_surface_energy_balance(
    old_temperature: fa.CellField[wpfloat],
    old_saturation_humidity: fa.CellField[wpfloat],
    saturation_humidity_slope: fa.CellField[wpfloat],
    air_temperature: fa.CellField[wpfloat],
    air_humidity: fa.CellField[wpfloat],
    heat_conductance: fa.CellField[wpfloat],
    net_radiation: fa.CellField[wpfloat],
    ground_forcing: fa.CellField[wpfloat],
    ground_heat_capacity: fa.CellField[wpfloat],
    air_humidity_factor: fa.CellField[wpfloat],
    surface_humidity_factor: fa.CellField[wpfloat],
    snow_fraction: fa.CellField[wpfloat],
    freezing_heat_limit: fa.CellField[wpfloat],
    melting_heat_limit: fa.CellField[wpfloat],
    tile_fraction: fa.CellField[wpfloat],
    dtime: wpfloat,
) -> tuple[fa.CellField[wpfloat], fa.CellField[wpfloat]]:
    """
    Solve for the new temperature, with the fluxes linearized around the old one.

    ICON solves for the dry static energy, which is `cvd` times the temperature.
    """
    surface_latent_heat = (
        PhysicsConstants.lh_sublimate * snow_fraction
        + PhysicsConstants.lh_vaporise * (surface_humidity_factor - snow_fraction)
    )
    air_latent_heat = (
        PhysicsConstants.lh_sublimate * snow_fraction
        + PhysicsConstants.lh_vaporise * (air_humidity_factor - snow_fraction)
    )
    # Changes of the heat with the surface temperature [J/(m^2 K)]
    radiative_latent_response = dtime * (
        wpfloat("4.0")
        * PhysicsConstants.default_surface_emissivity
        * PhysicsConstants.stefan_boltzmann
        * old_temperature**3
        + heat_conductance * surface_latent_heat * saturation_humidity_slope
    )
    sensible_response = dtime * heat_conductance * PhysicsConstants.cvd
    heat_input = dtime * (
        net_radiation
        + heat_conductance * PhysicsConstants.cvd * air_temperature
        + heat_conductance
        * (air_latent_heat * air_humidity - surface_latent_heat * old_saturation_humidity)
        + ground_forcing
    )
    linear_response = ground_heat_capacity + radiative_latent_response

    heat_to_melting_point = (
        linear_response * (PhysicsConstants.tmelt - old_temperature)
        + sensible_response * PhysicsConstants.tmelt
        - heat_input
    )
    phase_change_heat = where(
        heat_to_melting_point < wpfloat("0.0"),
        maximum(melting_heat_limit, heat_to_melting_point),
        minimum(freezing_heat_limit, heat_to_melting_point),
    )
    stays_at_melting_point = (phase_change_heat != wpfloat("0.0")) & (
        abs(phase_change_heat) >= abs(heat_to_melting_point)
    )
    new_temperature = where(
        stays_at_melting_point,
        PhysicsConstants.tmelt,
        (linear_response * old_temperature + heat_input + phase_change_heat)
        / (linear_response + sensible_response),
    )
    has_tile = tile_fraction > wpfloat("0.0")
    return (
        where(has_tile, new_temperature, old_temperature),
        where(has_tile, phase_change_heat, wpfloat("0.0")),
    )


@gtx.field_operator
def _keep_surface_temperature(
    old_temperature: fa.CellField[wpfloat],
) -> tuple[fa.CellField[wpfloat], fa.CellField[wpfloat]]:
    return old_temperature, broadcast(wpfloat("0.0"), (CellDim,))


@gtx.field_operator
def _compute_land_balance(
    surface_temperature: fa.CellField[wpfloat],
    old_temperature: fa.CellField[wpfloat],
    old_saturation_humidity: fa.CellField[wpfloat],
    saturation_humidity_slope: fa.CellField[wpfloat],
    heat_interpolation_factor_2m: fa.CellField[wpfloat],
) -> tuple[
    fa.CellField[wpfloat],
    fa.CellField[wpfloat],
    fa.CellField[wpfloat],
    fa.CellField[wpfloat],
    fa.CellField[wpfloat],
]:
    return (
        old_saturation_humidity
        + saturation_humidity_slope * (surface_temperature - old_temperature),
        old_temperature**3
        * (wpfloat("4.0") * surface_temperature - wpfloat("3.0") * old_temperature),
        surface_temperature * heat_interpolation_factor_2m,
        PhysicsConstants.cvd * surface_temperature,
        surface_temperature,
    )


@gtx.field_operator
def _compute_radiative_temperature_pow4(
    surface_temperature: fa.CellField[wpfloat],
) -> fa.CellField[wpfloat]:
    return surface_temperature**4


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def compute_glacier_saturation(
    surface_temperature: fa.CellField[wpfloat],
    tile_fraction: fa.CellField[wpfloat],
    surface_pressure: fa.CellField[wpfloat],
    old_temperature: fa.CellField[wpfloat],
    saturation_humidity: fa.CellField[wpfloat],
    saturation_humidity_slope: fa.CellField[wpfloat],
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
) -> None:
    _compute_glacier_saturation(
        surface_temperature=surface_temperature,
        tile_fraction=tile_fraction,
        surface_pressure=surface_pressure,
        out=(old_temperature, saturation_humidity, saturation_humidity_slope),
        domain={CellDim: (horizontal_start, horizontal_end)},
    )


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def compute_vegetation_saturation(
    surface_temperature: fa.CellField[wpfloat],
    tile_fraction: fa.CellField[wpfloat],
    surface_pressure: fa.CellField[wpfloat],
    old_temperature: fa.CellField[wpfloat],
    saturation_humidity: fa.CellField[wpfloat],
    saturation_humidity_slope: fa.CellField[wpfloat],
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
) -> None:
    _compute_vegetation_saturation(
        surface_temperature=surface_temperature,
        tile_fraction=tile_fraction,
        surface_pressure=surface_pressure,
        out=(old_temperature, saturation_humidity, saturation_humidity_slope),
        domain={CellDim: (horizontal_start, horizontal_end)},
    )


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def compute_vegetation_ground_terms(
    ground_snow: fa.CellField[wpfloat],
    top_soil_water: fa.CellField[wpfloat],
    top_max_supercooled_water: fa.CellField[wpfloat],
    top_soil_ice: fa.CellField[wpfloat],
    ground_heat_flux: fa.CellField[wpfloat],
    residual_phase_change_heat: fa.CellField[wpfloat],
    dtime: wpfloat,
    freezing_heat_limit: fa.CellField[wpfloat],
    melting_heat_limit: fa.CellField[wpfloat],
    ground_forcing: fa.CellField[wpfloat],
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
) -> None:
    _compute_phase_change_limits(
        ground_snow=ground_snow,
        top_soil_water=top_soil_water,
        top_max_supercooled_water=top_max_supercooled_water,
        top_soil_ice=top_soil_ice,
        out=(freezing_heat_limit, melting_heat_limit),
        domain={CellDim: (horizontal_start, horizontal_end)},
    )
    _compute_ground_forcing(
        ground_heat_flux=ground_heat_flux,
        residual_phase_change_heat=residual_phase_change_heat,
        dtime=dtime,
        out=ground_forcing,
        domain={CellDim: (horizontal_start, horizontal_end)},
    )


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def solve_surface_energy_balance(
    old_temperature: fa.CellField[wpfloat],
    old_saturation_humidity: fa.CellField[wpfloat],
    saturation_humidity_slope: fa.CellField[wpfloat],
    air_temperature: fa.CellField[wpfloat],
    air_humidity: fa.CellField[wpfloat],
    heat_conductance: fa.CellField[wpfloat],
    net_radiation: fa.CellField[wpfloat],
    ground_forcing: fa.CellField[wpfloat],
    ground_heat_capacity: fa.CellField[wpfloat],
    air_humidity_factor: fa.CellField[wpfloat],
    surface_humidity_factor: fa.CellField[wpfloat],
    snow_fraction: fa.CellField[wpfloat],
    freezing_heat_limit: fa.CellField[wpfloat],
    melting_heat_limit: fa.CellField[wpfloat],
    tile_fraction: fa.CellField[wpfloat],
    dtime: wpfloat,
    surface_temperature: fa.CellField[wpfloat],
    phase_change_heat: fa.CellField[wpfloat],
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
) -> None:
    _solve_surface_energy_balance(
        old_temperature=old_temperature,
        old_saturation_humidity=old_saturation_humidity,
        saturation_humidity_slope=saturation_humidity_slope,
        air_temperature=air_temperature,
        air_humidity=air_humidity,
        heat_conductance=heat_conductance,
        net_radiation=net_radiation,
        ground_forcing=ground_forcing,
        ground_heat_capacity=ground_heat_capacity,
        air_humidity_factor=air_humidity_factor,
        surface_humidity_factor=surface_humidity_factor,
        snow_fraction=snow_fraction,
        freezing_heat_limit=freezing_heat_limit,
        melting_heat_limit=melting_heat_limit,
        tile_fraction=tile_fraction,
        dtime=dtime,
        out=(surface_temperature, phase_change_heat),
        domain={CellDim: (horizontal_start, horizontal_end)},
    )


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def keep_surface_temperature(
    old_temperature: fa.CellField[wpfloat],
    surface_temperature: fa.CellField[wpfloat],
    phase_change_heat: fa.CellField[wpfloat],
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
) -> None:
    _keep_surface_temperature(
        old_temperature=old_temperature,
        out=(surface_temperature, phase_change_heat),
        domain={CellDim: (horizontal_start, horizontal_end)},
    )


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def compute_land_balance(
    surface_temperature: fa.CellField[wpfloat],
    old_temperature: fa.CellField[wpfloat],
    old_saturation_humidity: fa.CellField[wpfloat],
    saturation_humidity_slope: fa.CellField[wpfloat],
    heat_interpolation_factor_2m: fa.CellField[wpfloat],
    saturation_humidity: fa.CellField[wpfloat],
    effective_temperature_pow4: fa.CellField[wpfloat],
    temperature_interpolation_term: fa.CellField[wpfloat],
    static_energy: fa.CellField[wpfloat],
    ground_temperature: fa.CellField[wpfloat],
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
) -> None:
    _compute_land_balance(
        surface_temperature=surface_temperature,
        old_temperature=old_temperature,
        old_saturation_humidity=old_saturation_humidity,
        saturation_humidity_slope=saturation_humidity_slope,
        heat_interpolation_factor_2m=heat_interpolation_factor_2m,
        out=(
            saturation_humidity,
            effective_temperature_pow4,
            temperature_interpolation_term,
            static_energy,
            ground_temperature,
        ),
        domain={CellDim: (horizontal_start, horizontal_end)},
    )


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def compute_radiative_temperature_pow4(
    surface_temperature: fa.CellField[wpfloat],
    radiative_temperature_pow4: fa.CellField[wpfloat],
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
) -> None:
    _compute_radiative_temperature_pow4(
        surface_temperature=surface_temperature,
        out=radiative_temperature_pow4,
        domain={CellDim: (horizontal_start, horizontal_end)},
    )
