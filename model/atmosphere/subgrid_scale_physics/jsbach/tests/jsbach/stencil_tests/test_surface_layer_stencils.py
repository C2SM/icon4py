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

from icon4py.model.atmosphere.subgrid_scale_physics.jsbach.stencils.surface_layer_stencils import (
    compute_exchange_on_tile,
    compute_lake_roughness_length,
    compute_lake_saturation_humidity,
    compute_land_roughness_lengths,
    compute_land_saturation_humidity,
    compute_potential_temperatures,
)
from icon4py.model.common import constants, dimension as dims, type_alias as ta
from icon4py.model.common.grid import base
from icon4py.model.testing import stencil_tests, test_utils


_BLENDING_HEIGHT = 100.0
_ROUGHNESS_SNOW = 0.001
_ROUGHNESS_WATER = 0.0002


def _on_domain(value: np.ndarray, start: int, end: int) -> np.ndarray:
    out = np.zeros_like(value)
    out[start:end] = value[start:end]
    return out


def _qsat(temperature: np.ndarray, pressure: np.ndarray, a: float, b: float) -> np.ndarray:
    """`specific_humidity` of `sat_pres_water` or `sat_pres_ice` in `mo_aes_thermo.f90`."""
    vapor_pressure = 610.78 * np.exp(a * (temperature - 273.15) / (temperature - b))
    return (
        constants.RD_O_RV * vapor_pressure / (pressure - (1.0 - constants.RD_O_RV) * vapor_pressure)
    )


def _fraction(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid) -> Any:
    """Random fractions with some cells at exactly 0 and 1."""
    fraction = data_alloc.rng.uniform(0.0, 1.0, grid.num_cells)
    fraction[::4] = 0.0
    fraction[1::4] = 1.0
    return data_alloc.as_field(fraction.astype(ta.wpfloat), dims.CellDim)


@pytest.mark.single_precision_ready
class TestComputeLandRoughnessLengths(stencil_tests.StencilTest):
    PROGRAM = compute_land_roughness_lengths
    OUTPUTS = ("momentum_roughness_length", "heat_roughness_length")
    ABSOLUTE_TOLERANCE = 0.0
    RELATIVE_TOLERANCE = 1.0e-13 if test_utils.wp_is_dp else 1.0e-5

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        snow_free_roughness_length: np.ndarray,
        ground_snow_fraction: np.ndarray,
        roughness_ratio_momentum_to_heat: float,
        horizontal_start: int,
        horizontal_end: int,
        **kwargs: Any,
    ) -> dict:
        rough_snow_star = 1.0 / np.log(_BLENDING_HEIGHT / _ROUGHNESS_SNOW) ** 2
        rough_h_star = (1.0 - ground_snow_fraction) * 1.0 / np.log(
            _BLENDING_HEIGHT / np.minimum(1.0, snow_free_roughness_length)
        ) ** 2 + ground_snow_fraction * rough_snow_star
        rough_h = (
            _BLENDING_HEIGHT
            * np.exp(-1.0 / np.sqrt(rough_h_star))
            / roughness_ratio_momentum_to_heat
        )
        return dict(
            momentum_roughness_length=_on_domain(
                snow_free_roughness_length, horizontal_start, horizontal_end
            ),
            heat_roughness_length=_on_domain(rough_h, horizontal_start, horizontal_end),
        )

    @stencil_tests.input_data_fixture
    def input_data(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid) -> dict:
        return dict(
            # On both sides of the 1 m limit
            snow_free_roughness_length=data_alloc.random_field(
                dims.CellDim, low=0.001, high=2.0, dtype=ta.wpfloat
            ),
            ground_snow_fraction=_fraction(data_alloc, grid),
            roughness_length_snow=ta.wpfloat(_ROUGHNESS_SNOW),
            blending_height=ta.wpfloat(_BLENDING_HEIGHT),
            roughness_ratio_momentum_to_heat=ta.wpfloat(10.0),
            momentum_roughness_length=data_alloc.zero_field(dims.CellDim),
            heat_roughness_length=data_alloc.zero_field(dims.CellDim),
            horizontal_start=1,
            horizontal_end=grid.num_cells - 1,
        )


@pytest.mark.single_precision_ready
class TestComputeLakeRoughnessLength(stencil_tests.StencilTest):
    PROGRAM = compute_lake_roughness_length
    OUTPUTS = ("roughness_length",)
    ABSOLUTE_TOLERANCE = 0.0
    RELATIVE_TOLERANCE = 1.0e-13 if test_utils.wp_is_dp else 1.0e-5

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        ice_fraction: np.ndarray,
        horizontal_start: int,
        horizontal_end: int,
        **kwargs: Any,
    ) -> dict:
        rough_m_star = ice_fraction / (np.log(_BLENDING_HEIGHT / _ROUGHNESS_SNOW) ** 2) + (
            1.0 - ice_fraction
        ) / (np.log(_BLENDING_HEIGHT / _ROUGHNESS_WATER) ** 2)
        rough_m = _BLENDING_HEIGHT * np.exp(-1.0 / np.sqrt(rough_m_star))
        return dict(roughness_length=_on_domain(rough_m, horizontal_start, horizontal_end))

    @stencil_tests.input_data_fixture
    def input_data(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid) -> dict:
        return dict(
            ice_fraction=_fraction(data_alloc, grid),
            roughness_length_snow=ta.wpfloat(_ROUGHNESS_SNOW),
            roughness_length_water=ta.wpfloat(_ROUGHNESS_WATER),
            blending_height=ta.wpfloat(_BLENDING_HEIGHT),
            roughness_length=data_alloc.zero_field(dims.CellDim),
            horizontal_start=1,
            horizontal_end=grid.num_cells - 1,
        )


@pytest.mark.single_precision_ready
class TestComputePotentialTemperatures(stencil_tests.StencilTest):
    PROGRAM = compute_potential_temperatures
    OUTPUTS = ("air_potential_temperature", "surface_potential_temperature")

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        air_temperature: np.ndarray,
        air_pressure: np.ndarray,
        surface_temperature: np.ndarray,
        surface_pressure: np.ndarray,
        horizontal_start: int,
        horizontal_end: int,
        **kwargs: Any,
    ) -> dict:
        def potential_temperature(temperature: np.ndarray, pressure: np.ndarray) -> np.ndarray:
            theta = temperature * np.exp(constants.RD_O_CPD * np.log(1.0e5 / pressure))
            return _on_domain(theta, horizontal_start, horizontal_end)

        return dict(
            air_potential_temperature=potential_temperature(air_temperature, air_pressure),
            surface_potential_temperature=potential_temperature(
                surface_temperature, surface_pressure
            ),
        )

    @stencil_tests.input_data_fixture
    def input_data(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid) -> dict:
        def random(low: float, high: float) -> Any:
            return data_alloc.random_field(dims.CellDim, low=low, high=high, dtype=ta.wpfloat)

        return dict(
            air_temperature=random(230.0, 310.0),
            air_pressure=random(5.0e4, 1.05e5),
            surface_temperature=random(230.0, 320.0),
            surface_pressure=random(5.0e4, 1.05e5),
            air_potential_temperature=data_alloc.zero_field(dims.CellDim),
            surface_potential_temperature=data_alloc.zero_field(dims.CellDim),
            horizontal_start=1,
            horizontal_end=grid.num_cells - 1,
        )


@pytest.mark.single_precision_ready
class TestComputeLandSaturationHumidity(stencil_tests.StencilTest):
    PROGRAM = compute_land_saturation_humidity
    OUTPUTS = ("saturation_humidity",)
    ABSOLUTE_TOLERANCE = 0.0
    RELATIVE_TOLERANCE = 1.0e-12 if test_utils.wp_is_dp else 1.0e-4

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        surface_temperature: np.ndarray,
        surface_pressure: np.ndarray,
        horizontal_start: int,
        horizontal_end: int,
        **kwargs: Any,
    ) -> dict:
        qsat = _qsat(surface_temperature, surface_pressure, 17.269, 35.86)
        return dict(saturation_humidity=_on_domain(qsat, horizontal_start, horizontal_end))

    @stencil_tests.input_data_fixture
    def input_data(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid) -> dict:
        return dict(
            surface_temperature=data_alloc.random_field(
                dims.CellDim, low=230.0, high=320.0, dtype=ta.wpfloat
            ),
            surface_pressure=data_alloc.random_field(
                dims.CellDim, low=5.0e4, high=1.05e5, dtype=ta.wpfloat
            ),
            saturation_humidity=data_alloc.zero_field(dims.CellDim),
            horizontal_start=1,
            horizontal_end=grid.num_cells - 1,
        )


@pytest.mark.single_precision_ready
class TestComputeLakeSaturationHumidity(stencil_tests.StencilTest):
    PROGRAM = compute_lake_saturation_humidity
    OUTPUTS = ("saturation_humidity",)
    ABSOLUTE_TOLERANCE = 0.0
    RELATIVE_TOLERANCE = 1.0e-12 if test_utils.wp_is_dp else 1.0e-4

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        surface_temperature: np.ndarray,
        surface_pressure: np.ndarray,
        ice_fraction: np.ndarray,
        horizontal_start: int,
        horizontal_end: int,
        **kwargs: Any,
    ) -> dict:
        qsat_water = _qsat(surface_temperature, surface_pressure, 17.269, 35.86)
        qsat_ice = _qsat(surface_temperature, surface_pressure, 21.875, 7.66)
        qsat = (1.0 - ice_fraction) * qsat_water + ice_fraction * qsat_ice
        return dict(saturation_humidity=_on_domain(qsat, horizontal_start, horizontal_end))

    @stencil_tests.input_data_fixture
    def input_data(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid) -> dict:
        return dict(
            surface_temperature=data_alloc.random_field(
                dims.CellDim, low=230.0, high=300.0, dtype=ta.wpfloat
            ),
            surface_pressure=data_alloc.random_field(
                dims.CellDim, low=5.0e4, high=1.05e5, dtype=ta.wpfloat
            ),
            ice_fraction=_fraction(data_alloc, grid),
            saturation_humidity=data_alloc.zero_field(dims.CellDim),
            horizontal_start=1,
            horizontal_end=grid.num_cells - 1,
        )


@pytest.mark.single_precision_ready
class TestComputeExchangeOnTile(stencil_tests.StencilTest):
    PROGRAM = compute_exchange_on_tile
    OUTPUTS = (
        "tile_momentum_drag_coefficient",
        "tile_heat_drag_coefficient",
        "heat_conductance",
    )

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        momentum_drag_coefficient: np.ndarray,
        heat_drag_coefficient: np.ndarray,
        wind_speed: np.ndarray,
        surface_air_density: np.ndarray,
        tile_fraction: np.ndarray,
        horizontal_start: int,
        horizontal_end: int,
        **kwargs: Any,
    ) -> dict:
        km, kh, ch = (np.zeros_like(wind_speed) for _ in range(3))
        for ic in range(horizontal_start, horizontal_end):
            if tile_fraction[ic] > 0.0:
                km[ic] = momentum_drag_coefficient[ic]
                kh[ic] = heat_drag_coefficient[ic]
            ch[ic] = wind_speed[ic] * surface_air_density[ic] * kh[ic]
        return dict(
            tile_momentum_drag_coefficient=km, tile_heat_drag_coefficient=kh, heat_conductance=ch
        )

    @stencil_tests.input_data_fixture
    def input_data(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid) -> dict:
        def random(low: float, high: float) -> Any:
            return data_alloc.random_field(dims.CellDim, low=low, high=high, dtype=ta.wpfloat)

        return dict(
            momentum_drag_coefficient=random(1.0e-3, 1.0e-2),
            heat_drag_coefficient=random(1.0e-3, 1.0e-2),
            wind_speed=random(1.0, 15.0),
            surface_air_density=random(0.7, 1.4),
            tile_fraction=_fraction(data_alloc, grid),
            tile_momentum_drag_coefficient=data_alloc.zero_field(dims.CellDim),
            tile_heat_drag_coefficient=data_alloc.zero_field(dims.CellDim),
            heat_conductance=data_alloc.zero_field(dims.CellDim),
            horizontal_start=1,
            horizontal_end=grid.num_cells - 1,
        )
