# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""The turbulent exchange coefficients of a surface from Monin-Obukhov similarity theory.

Port of `sfc_exchange_coefficients` in `mo_vdf_diag_smag.f90`.
"""

import gt4py.next as gtx
from gt4py.next import arctan, astype, exp, float64, log, maximum, minimum, sqrt, where

from icon4py.model.common import field_type_aliases as fa
from icon4py.model.common.constants import PhysicsConstants
from icon4py.model.common.dimension import CellDim
from icon4py.model.common.type_alias import wpfloat


@gtx.field_operator
def _compute_bulk_richardson_number(
    air_potential_temperature: fa.CellField[wpfloat],
    surface_potential_temperature: fa.CellField[wpfloat],
    wind_speed: fa.CellField[wpfloat],
    roughness_length: fa.CellField[wpfloat],
    reference_height: fa.CellField[wpfloat],
    grav: wpfloat,
) -> fa.CellField[wpfloat]:
    return (
        grav
        * (air_potential_temperature - surface_potential_temperature)
        * (reference_height - roughness_length)
        / (surface_potential_temperature * wind_speed**2)
    )


@gtx.field_operator
def _compute_neutral_drag_coefficient(
    roughness_length: fa.CellField[wpfloat],
    reference_height: fa.CellField[wpfloat],
) -> fa.CellField[wpfloat]:
    return (PhysicsConstants.von_karman / log(reference_height / roughness_length)) ** 2


@gtx.field_operator
def _compute_louis_stability_function(
    richardson_number: fa.CellField[wpfloat],
    height_ratio: fa.CellField[wpfloat],
    neutral_drag_coefficient: fa.CellField[wpfloat],
    unstable_factor: wpfloat,
) -> fa.CellField[wpfloat]:
    """Compute `stability_function_mom` (factor 10) or `stability_function_heat` (factor 15)."""
    stable = wpfloat("1.0") / (
        wpfloat("1.0")
        + wpfloat("10.0")
        * richardson_number
        * (wpfloat("1.0") + wpfloat("8.0") * richardson_number)
    )
    height_factor = (
        maximum(height_ratio, wpfloat("1.0")) ** (wpfloat("1.0") / wpfloat("3.0")) - wpfloat("1.0")
    ) ** wpfloat("1.5")
    instability = maximum(-richardson_number, wpfloat("0.0"))
    unstable = wpfloat("1.0") + unstable_factor * instability / (
        wpfloat("1.0")
        + wpfloat("75.0") * neutral_drag_coefficient * height_factor * sqrt(instability)
    )
    return where(richardson_number >= wpfloat("0.0"), stable, unstable)


@gtx.field_operator
def _compute_stable_businger_correction(
    stability: fa.CellField[wpfloat],
    roughness_stability: fa.CellField[wpfloat],
) -> fa.CellField[wpfloat]:
    """Compute the stable part of `businger_mom` and `businger_heat`, which is the same."""
    businger_stable = wpfloat("5.0")
    # Zeng et al. 1997
    very_stable = (
        -businger_stable
        + businger_stable * roughness_stability
        + (wpfloat("1.0") - businger_stable) * log(maximum(stability, wpfloat("1.0")))
        - stability
        + wpfloat("1.0")
    )
    return where(
        stability > wpfloat("1.0"),
        very_stable,
        businger_stable * roughness_stability - businger_stable * stability,
    )


@gtx.field_operator
def _compute_unstable_businger_momentum_profile(
    stability: fa.CellField[wpfloat],
) -> fa.CellField[wpfloat]:
    """Without the constant, which cancels between the two heights."""
    root = sqrt(sqrt(wpfloat("1.0") - wpfloat("16.0") * minimum(stability, wpfloat("0.0"))))
    return (
        wpfloat("2.0") * log(wpfloat("1.0") + root)
        + log(wpfloat("1.0") + root * root)
        - wpfloat("2.0") * arctan(root)
    )


@gtx.field_operator
def _compute_unstable_businger_heat_profile(
    stability: fa.CellField[wpfloat],
) -> fa.CellField[wpfloat]:
    """Without the constant, which cancels between the two heights."""
    root = sqrt(wpfloat("1.0") - wpfloat("16.0") * minimum(stability, wpfloat("0.0")))
    return wpfloat("2.0") * log(wpfloat("1.0") + root)


@gtx.field_operator
def _compute_first_guess_of_drag_coefficients(
    air_potential_temperature: fa.CellField[wpfloat],
    surface_potential_temperature: fa.CellField[wpfloat],
    wind_speed: fa.CellField[wpfloat],
    roughness_length: fa.CellField[wpfloat],
    reference_height: fa.CellField[wpfloat],
    grav: wpfloat,
) -> tuple[fa.CellField[wpfloat], fa.CellField[wpfloat]]:
    richardson_number = _compute_bulk_richardson_number(
        air_potential_temperature,
        surface_potential_temperature,
        wind_speed,
        roughness_length,
        reference_height,
        grav,
    )
    neutral_drag_coefficient = _compute_neutral_drag_coefficient(roughness_length, reference_height)
    height_ratio = reference_height / roughness_length
    momentum_drag_coefficient = neutral_drag_coefficient * _compute_louis_stability_function(
        richardson_number, height_ratio, neutral_drag_coefficient, wpfloat("10.0")
    )
    heat_drag_coefficient = neutral_drag_coefficient * _compute_louis_stability_function(
        richardson_number, height_ratio, neutral_drag_coefficient, wpfloat("15.0")
    )
    return momentum_drag_coefficient, heat_drag_coefficient


@gtx.field_operator
def _iterate_drag_coefficients(
    momentum_drag_coefficient: fa.CellField[wpfloat],
    heat_drag_coefficient: fa.CellField[wpfloat],
    air_potential_temperature: fa.CellField[wpfloat],
    surface_potential_temperature: fa.CellField[wpfloat],
    air_specific_humidity: fa.CellField[wpfloat],
    surface_specific_humidity: fa.CellField[wpfloat],
    wind_speed: fa.CellField[wpfloat],
    roughness_length: fa.CellField[wpfloat],
    reference_height: fa.CellField[wpfloat],
    grav: wpfloat,
) -> tuple[fa.CellField[wpfloat], fa.CellField[wpfloat]]:
    heat_flux = (
        heat_drag_coefficient
        * wind_speed
        * (surface_potential_temperature - air_potential_temperature)
    )
    moisture_flux = (
        heat_drag_coefficient * wind_speed * (surface_specific_humidity - air_specific_humidity)
    )
    buoyancy_flux = (
        heat_flux + PhysicsConstants.rv_o_rd_minus_1 * surface_potential_temperature * moisture_flux
    )
    friction_velocity = sqrt(momentum_drag_coefficient) * wind_speed
    obukhov_length = (
        -(friction_velocity**3)
        * surface_potential_temperature
        / (grav * PhysicsConstants.von_karman * buoyancy_flux)
    )

    stability = reference_height / obukhov_length
    roughness_stability = roughness_length / obukhov_length
    stable = _compute_stable_businger_correction(stability, roughness_stability)
    unstable_momentum = _compute_unstable_businger_momentum_profile(
        stability
    ) - _compute_unstable_businger_momentum_profile(roughness_stability)
    unstable_heat = _compute_unstable_businger_heat_profile(
        stability
    ) - _compute_unstable_businger_heat_profile(roughness_stability)
    neutral = wpfloat("0.0")
    momentum_correction = where(
        obukhov_length > wpfloat("0.0"),
        stable,
        where(obukhov_length < wpfloat("0.0"), unstable_momentum, neutral),
    )
    heat_correction = where(
        obukhov_length > wpfloat("0.0"),
        stable,
        where(obukhov_length < wpfloat("0.0"), unstable_heat, neutral),
    )

    log_height_ratio = log(reference_height / roughness_length)
    momentum_scale = PhysicsConstants.von_karman / (log_height_ratio - momentum_correction)
    heat_scale = PhysicsConstants.von_karman / (log_height_ratio - heat_correction)
    return momentum_scale * momentum_scale, momentum_scale * heat_scale


@gtx.field_operator
def _compute_interpolation_factor(
    inverse_neutral_scale: fa.CellField[float64],
    inverse_heat_scale: fa.CellField[float64],
    height_ratio: fa.CellField[float64],
    is_stable: fa.CellField[bool],
) -> fa.CellField[float64]:
    neutral = log(float64("1.0") + (exp(inverse_neutral_scale) - float64("1.0")) * height_ratio)
    difference = inverse_neutral_scale - inverse_heat_scale
    stability_correction = where(
        is_stable,
        -difference * height_ratio,
        -log(float64("1.0") + (exp(difference) - float64("1.0")) * height_ratio),
    )
    return (neutral + stability_correction) / inverse_heat_scale


@gtx.field_operator
def _compute_near_surface_interpolation_factors(
    momentum_drag_coefficient: fa.CellField[wpfloat],
    heat_drag_coefficient: fa.CellField[wpfloat],
    air_potential_temperature: fa.CellField[wpfloat],
    surface_potential_temperature: fa.CellField[wpfloat],
    wind_speed: fa.CellField[wpfloat],
    roughness_length: fa.CellField[wpfloat],
    reference_height: fa.CellField[wpfloat],
    grav: wpfloat,
) -> tuple[fa.CellField[wpfloat], fa.CellField[wpfloat]]:
    min_scale = wpfloat("0.028")
    is_stable = _compute_bulk_richardson_number(
        air_potential_temperature,
        surface_potential_temperature,
        wind_speed,
        roughness_length,
        reference_height,
        grav,
    ) > wpfloat("0.0")
    momentum_scale = maximum(
        min_scale, sqrt(momentum_drag_coefficient) / PhysicsConstants.von_karman
    )
    heat_scale = maximum(
        min_scale,
        heat_drag_coefficient
        / (momentum_scale * PhysicsConstants.von_karman * PhysicsConstants.von_karman),
    )
    neutral_scale = maximum(
        min_scale,
        sqrt(_compute_neutral_drag_coefficient(roughness_length, reference_height))
        / PhysicsConstants.von_karman,
    )
    # The logarithms can underflow in single precision
    inverse_heat_scale = float64("1.0") / astype(heat_scale, float64)
    inverse_neutral_scale = float64("1.0") / astype(neutral_scale, float64)
    factor_2m = _compute_interpolation_factor(
        inverse_neutral_scale,
        inverse_heat_scale,
        float64("2.0") / astype(reference_height, float64),
        is_stable,
    )
    factor_10m = _compute_interpolation_factor(
        inverse_neutral_scale,
        inverse_heat_scale,
        float64("10.0") / astype(reference_height, float64),
        is_stable,
    )
    return astype(factor_2m, wpfloat), astype(factor_10m, wpfloat)


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def compute_first_guess_of_drag_coefficients(
    air_potential_temperature: fa.CellField[wpfloat],
    surface_potential_temperature: fa.CellField[wpfloat],
    wind_speed: fa.CellField[wpfloat],
    roughness_length: fa.CellField[wpfloat],
    reference_height: fa.CellField[wpfloat],
    momentum_drag_coefficient: fa.CellField[wpfloat],
    heat_drag_coefficient: fa.CellField[wpfloat],
    grav: wpfloat,
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
) -> None:
    _compute_first_guess_of_drag_coefficients(
        air_potential_temperature=air_potential_temperature,
        surface_potential_temperature=surface_potential_temperature,
        wind_speed=wind_speed,
        roughness_length=roughness_length,
        reference_height=reference_height,
        grav=grav,
        out=(momentum_drag_coefficient, heat_drag_coefficient),
        domain={CellDim: (horizontal_start, horizontal_end)},
    )


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def iterate_drag_coefficients(
    momentum_drag_coefficient: fa.CellField[wpfloat],
    heat_drag_coefficient: fa.CellField[wpfloat],
    air_potential_temperature: fa.CellField[wpfloat],
    surface_potential_temperature: fa.CellField[wpfloat],
    air_specific_humidity: fa.CellField[wpfloat],
    surface_specific_humidity: fa.CellField[wpfloat],
    wind_speed: fa.CellField[wpfloat],
    roughness_length: fa.CellField[wpfloat],
    reference_height: fa.CellField[wpfloat],
    new_momentum_drag_coefficient: fa.CellField[wpfloat],
    new_heat_drag_coefficient: fa.CellField[wpfloat],
    grav: wpfloat,
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
) -> None:
    _iterate_drag_coefficients(
        momentum_drag_coefficient=momentum_drag_coefficient,
        heat_drag_coefficient=heat_drag_coefficient,
        air_potential_temperature=air_potential_temperature,
        surface_potential_temperature=surface_potential_temperature,
        air_specific_humidity=air_specific_humidity,
        surface_specific_humidity=surface_specific_humidity,
        wind_speed=wind_speed,
        roughness_length=roughness_length,
        reference_height=reference_height,
        grav=grav,
        out=(new_momentum_drag_coefficient, new_heat_drag_coefficient),
        domain={CellDim: (horizontal_start, horizontal_end)},
    )


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def compute_near_surface_interpolation_factors(
    momentum_drag_coefficient: fa.CellField[wpfloat],
    heat_drag_coefficient: fa.CellField[wpfloat],
    air_potential_temperature: fa.CellField[wpfloat],
    surface_potential_temperature: fa.CellField[wpfloat],
    wind_speed: fa.CellField[wpfloat],
    roughness_length: fa.CellField[wpfloat],
    reference_height: fa.CellField[wpfloat],
    heat_interpolation_factor_2m: fa.CellField[wpfloat],
    momentum_interpolation_factor_10m: fa.CellField[wpfloat],
    grav: wpfloat,
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
) -> None:
    _compute_near_surface_interpolation_factors(
        momentum_drag_coefficient=momentum_drag_coefficient,
        heat_drag_coefficient=heat_drag_coefficient,
        air_potential_temperature=air_potential_temperature,
        surface_potential_temperature=surface_potential_temperature,
        wind_speed=wind_speed,
        roughness_length=roughness_length,
        reference_height=reference_height,
        grav=grav,
        out=(heat_interpolation_factor_2m, momentum_interpolation_factor_10m),
        domain={CellDim: (horizontal_start, horizontal_end)},
    )
