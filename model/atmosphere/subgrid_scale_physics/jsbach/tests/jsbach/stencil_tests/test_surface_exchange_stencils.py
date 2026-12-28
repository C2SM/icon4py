# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
from typing import Any

import numpy as np
import pytest

from icon4py.model.atmosphere.subgrid_scale_physics.jsbach.stencils.surface_exchange_stencils import (
    compute_first_guess_of_drag_coefficients,
    compute_near_surface_interpolation_factors,
    iterate_drag_coefficients,
)
from icon4py.model.common import constants, dimension as dims, type_alias as ta
from icon4py.model.common.grid import base
from icon4py.model.testing import stencil_tests, test_utils


_KARMAN = constants.VON_KARMAN_CONSTANT


def _richardson_number(
    theta_air: float, theta_srf: float, wind: float, rough: float, z: float
) -> float:
    return constants.GRAV * (theta_air - theta_srf) * (z - rough) / (theta_srf * wind**2)


def _stability_function(rib: float, ratio: float, tcn: float, factor: float) -> float:
    if rib >= 0.0:
        return 1.0 / (1.0 + 10.0 * rib * (1.0 + 8.0 * rib))
    ratio_factor = (max(ratio, 1.0) ** (1.0 / 3.0) - 1.0) ** 1.5
    return 1.0 + factor * abs(rib) / (1.0 + 75.0 * tcn * ratio_factor * np.sqrt(abs(rib)))


def _businger(z0: float, z1: float, length: float, *, momentum: bool) -> float:
    """`businger_mom` and `businger_heat`, which differ in the unstable branch only."""
    zeta, zeta0 = z1 / length, z0 / length
    if length > 0.0:
        if zeta > 1.0:
            psi = -5.0 + 5.0 * zeta0 + (1.0 - 5.0) * np.log(zeta) - zeta + 1.0
            return (np.log(z1 / z0) - psi) / _KARMAN
        return (np.log(z1 / z0) + 5.0 * zeta - 5.0 * zeta0) / _KARMAN

    def profile(x: float) -> float:
        if momentum:
            y = np.sqrt(np.sqrt(1.0 - 16.0 * x))
            return (
                2.0 * np.log(1.0 + y)
                + np.log(1.0 + y * y)
                - 2.0 * np.arctan(y)
                + np.pi / 2.0
                - 3.0 * np.log(2.0)
            )
        return 2.0 * (np.log(1.0 + np.sqrt(1.0 - 16.0 * x)) - np.log(2.0))

    return (np.log(z1 / z0) - profile(zeta) + profile(zeta0)) / _KARMAN


def _atmosphere(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid) -> dict:
    """Temperature differences and wind speeds for all branches, including no difference."""
    rng = data_alloc.rng
    num_cells = grid.num_cells
    surface = rng.uniform(250.0, 310.0, num_cells)
    difference = rng.uniform(-10.0, 10.0, num_cells)
    difference[::5] = 0.0
    fields = dict(
        air_potential_temperature=surface + difference,
        surface_potential_temperature=surface,
        wind_speed=rng.uniform(1.0, 15.0, num_cells),
        roughness_length=10.0 ** rng.uniform(-4.0, 0.3, num_cells),
        reference_height=rng.uniform(10.0, 40.0, num_cells),
    )
    return {
        name: data_alloc.as_field(value.astype(ta.wpfloat), dims.CellDim)
        for name, value in fields.items()
    }


@pytest.mark.single_precision_ready
class TestComputeFirstGuessOfDragCoefficients(stencil_tests.StencilTest):
    PROGRAM = compute_first_guess_of_drag_coefficients
    OUTPUTS = ("momentum_drag_coefficient", "heat_drag_coefficient")
    ABSOLUTE_TOLERANCE = 0.0
    RELATIVE_TOLERANCE = 1.0e-13 if test_utils.wp_is_dp else 1.0e-4

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        air_potential_temperature: np.ndarray,
        surface_potential_temperature: np.ndarray,
        wind_speed: np.ndarray,
        roughness_length: np.ndarray,
        reference_height: np.ndarray,
        horizontal_start: int,
        horizontal_end: int,
        **kwargs: Any,
    ) -> dict:
        momentum = np.zeros_like(wind_speed)
        heat = np.zeros_like(wind_speed)
        for jc in range(horizontal_start, horizontal_end):
            z, rough = reference_height[jc], roughness_length[jc]
            rib = _richardson_number(
                air_potential_temperature[jc],
                surface_potential_temperature[jc],
                wind_speed[jc],
                rough,
                z,
            )
            tcn = (_KARMAN / np.log(z / rough)) ** 2
            momentum[jc] = tcn * _stability_function(rib, z / rough, tcn, 10.0)
            heat[jc] = tcn * _stability_function(rib, z / rough, tcn, 15.0)
        return dict(momentum_drag_coefficient=momentum, heat_drag_coefficient=heat)

    @stencil_tests.input_data_fixture
    def input_data(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid) -> dict:
        return dict(
            **_atmosphere(data_alloc, grid),
            grav=constants.GRAV,
            momentum_drag_coefficient=data_alloc.zero_field(dims.CellDim),
            heat_drag_coefficient=data_alloc.zero_field(dims.CellDim),
            horizontal_start=1,
            horizontal_end=grid.num_cells - 1,
        )


@pytest.mark.single_precision_ready
class TestIterateDragCoefficients(stencil_tests.StencilTest):
    PROGRAM = iterate_drag_coefficients
    OUTPUTS = ("new_momentum_drag_coefficient", "new_heat_drag_coefficient")
    ABSOLUTE_TOLERANCE = 0.0
    RELATIVE_TOLERANCE = 1.0e-11 if test_utils.wp_is_dp else 1.0e-3

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        momentum_drag_coefficient: np.ndarray,
        heat_drag_coefficient: np.ndarray,
        air_potential_temperature: np.ndarray,
        surface_potential_temperature: np.ndarray,
        air_specific_humidity: np.ndarray,
        surface_specific_humidity: np.ndarray,
        wind_speed: np.ndarray,
        roughness_length: np.ndarray,
        reference_height: np.ndarray,
        horizontal_start: int,
        horizontal_end: int,
        **kwargs: Any,
    ) -> dict:
        momentum = np.zeros_like(wind_speed)
        heat = np.zeros_like(wind_speed)
        for jc in range(horizontal_start, horizontal_end):
            z, rough = reference_height[jc], roughness_length[jc]
            theta_srf = surface_potential_temperature[jc]
            exchange = heat_drag_coefficient[jc] * wind_speed[jc]
            heat_flux = exchange * (theta_srf - air_potential_temperature[jc])
            moisture_flux = exchange * (surface_specific_humidity[jc] - air_specific_humidity[jc])
            buoyancy_flux = heat_flux + constants.RV_O_RD_MINUS_1 * theta_srf * moisture_flux
            if buoyancy_flux == 0.0:
                inverse_momentum = inverse_heat = _KARMAN / np.log(z / rough)
            else:
                ustar = np.sqrt(momentum_drag_coefficient[jc]) * wind_speed[jc]
                length = -(ustar**3) * theta_srf / (constants.GRAV * _KARMAN * buoyancy_flux)
                inverse_momentum = 1.0 / _businger(rough, z, length, momentum=True)
                inverse_heat = 1.0 / _businger(rough, z, length, momentum=False)
            momentum[jc] = inverse_momentum**2
            heat[jc] = inverse_momentum * inverse_heat
        return dict(new_momentum_drag_coefficient=momentum, new_heat_drag_coefficient=heat)

    @stencil_tests.input_data_fixture
    def input_data(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid) -> dict:
        def random(low: float, high: float) -> Any:
            return data_alloc.random_field(dims.CellDim, low=low, high=high, dtype=ta.wpfloat)

        atmosphere = _atmosphere(data_alloc, grid)
        surface_humidity = data_alloc.rng.uniform(1.0e-4, 2.0e-2, grid.num_cells)
        air_humidity = data_alloc.rng.uniform(1.0e-4, 1.0e-2, grid.num_cells)
        # The same humidity with the same temperature gives no buoyancy flux
        air_humidity[::5] = surface_humidity[::5]
        return dict(
            momentum_drag_coefficient=random(1.0e-3, 1.0e-2),
            heat_drag_coefficient=random(1.0e-3, 1.0e-2),
            **atmosphere,
            air_specific_humidity=data_alloc.as_field(
                air_humidity.astype(ta.wpfloat), dims.CellDim
            ),
            surface_specific_humidity=data_alloc.as_field(
                surface_humidity.astype(ta.wpfloat), dims.CellDim
            ),
            grav=constants.GRAV,
            new_momentum_drag_coefficient=data_alloc.zero_field(dims.CellDim),
            new_heat_drag_coefficient=data_alloc.zero_field(dims.CellDim),
            horizontal_start=1,
            horizontal_end=grid.num_cells - 1,
        )


@pytest.mark.single_precision_ready
class TestComputeNearSurfaceInterpolationFactors(stencil_tests.StencilTest):
    PROGRAM = compute_near_surface_interpolation_factors
    OUTPUTS = ("heat_interpolation_factor_2m", "momentum_interpolation_factor_10m")
    ABSOLUTE_TOLERANCE = 0.0
    RELATIVE_TOLERANCE = 1.0e-12 if test_utils.wp_is_dp else 1.0e-3

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        momentum_drag_coefficient: np.ndarray,
        heat_drag_coefficient: np.ndarray,
        air_potential_temperature: np.ndarray,
        surface_potential_temperature: np.ndarray,
        wind_speed: np.ndarray,
        roughness_length: np.ndarray,
        reference_height: np.ndarray,
        horizontal_start: int,
        horizontal_end: int,
        **kwargs: Any,
    ) -> dict:
        epsec = 0.028
        factors = {2.0: np.zeros_like(wind_speed), 10.0: np.zeros_like(wind_speed)}
        for jc in range(horizontal_start, horizontal_end):
            z, rough = float(reference_height[jc]), float(roughness_length[jc])
            zbm = 1.0 / max(epsec, np.sqrt(momentum_drag_coefficient[jc]) / _KARMAN)
            zbh = 1.0 / max(epsec, float(heat_drag_coefficient[jc] * zbm / _KARMAN**2))
            zbn = 1.0 / max(epsec, 1.0 / np.log(z / rough))
            rib = _richardson_number(
                air_potential_temperature[jc],
                surface_potential_temperature[jc],
                wind_speed[jc],
                rough,
                z,
            )
            for height, factor in factors.items():
                zrat = height / z
                zcbn = np.log(1.0 + (np.exp(zbn) - 1.0) * zrat)
                zcbs = -(zbn - zbh) * zrat
                zcbu = -np.log(1.0 + (np.exp(zbn - zbh) - 1.0) * zrat)
                factor[jc] = (zcbn + (zcbs if rib > 0.0 else zcbu)) / zbh
        return dict(
            heat_interpolation_factor_2m=factors[2.0],
            momentum_interpolation_factor_10m=factors[10.0],
        )

    @stencil_tests.input_data_fixture
    def input_data(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid) -> dict:
        momentum = data_alloc.rng.uniform(1.0e-3, 2.0e-2, grid.num_cells)
        heat = data_alloc.rng.uniform(1.0e-3, 2.0e-2, grid.num_cells)
        # Below the limits of the scales
        momentum[1::4] = 5.0e-5
        heat[2::4] = 1.0e-5
        return dict(
            momentum_drag_coefficient=data_alloc.as_field(
                momentum.astype(ta.wpfloat), dims.CellDim
            ),
            heat_drag_coefficient=data_alloc.as_field(heat.astype(ta.wpfloat), dims.CellDim),
            **_atmosphere(data_alloc, grid),
            grav=constants.GRAV,
            heat_interpolation_factor_2m=data_alloc.zero_field(dims.CellDim),
            momentum_interpolation_factor_10m=data_alloc.zero_field(dims.CellDim),
            horizontal_start=1,
            horizontal_end=grid.num_cells - 1,
        )
