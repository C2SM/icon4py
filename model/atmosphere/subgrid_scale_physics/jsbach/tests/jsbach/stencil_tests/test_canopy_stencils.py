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

from icon4py.model.atmosphere.subgrid_scale_physics.jsbach.stencils.canopy_stencils import (
    compute_canopy_conductance,
    compute_humidity_factors,
    compute_root_depth,
    compute_root_zone_water,
    set_glacier_humidity_factors,
)
from icon4py.model.common import constants, dimension as dims, type_alias as ta
from icon4py.model.common.grid import base
from icon4py.model.testing import stencil_tests, test_utils


_CRITICAL_FRACTION = 0.75
_WILTING_FRACTION = 0.35


def _qsat_water(temperature: float, pressure: float) -> float:
    """`qsat_water` in `mo_phy_schemes.f90`."""
    vapor_pressure = 610.78 * np.exp(17.269 * (temperature - 273.15) / (temperature - 35.86))
    return (
        constants.RD_O_RV * vapor_pressure / (pressure - (1.0 - constants.RD_O_RV) * vapor_pressure)
    )


@pytest.mark.single_precision_ready
class TestComputeRootDepth(stencil_tests.StencilTest):
    PROGRAM = compute_root_depth
    OUTPUTS = ("root_depth",)

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        root_layer_thickness: np.ndarray,
        root_depth: np.ndarray,
        horizontal_start: int,
        horizontal_end: int,
        vertical_end: int,
        **kwargs: Any,
    ) -> dict:
        new_root_depth = root_depth.copy()
        for ic in range(horizontal_start, horizontal_end):
            depth = 0.0
            for layer in range(vertical_end):
                depth = depth + root_layer_thickness[ic, layer]
                new_root_depth[ic, layer] = depth
        return dict(root_depth=new_root_depth)

    @stencil_tests.input_data_fixture
    def input_data(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid) -> dict:
        return dict(
            root_layer_thickness=data_alloc.random_field(
                dims.CellDim, dims.KDim, low=0.0, high=2.0, dtype=ta.wpfloat
            ),
            root_depth=data_alloc.zero_field(dims.CellDim, dims.KDim),
            horizontal_start=1,
            horizontal_end=grid.num_cells - 1,
            vertical_start=0,
            vertical_end=grid.num_levels - 1,
        )


@pytest.mark.single_precision_ready
class TestComputeRootZoneWater(stencil_tests.StencilTest):
    PROGRAM = compute_root_zone_water
    OUTPUTS = ("available_water", "max_available_water")

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        soil_water: np.ndarray,
        soil_ice: np.ndarray,
        max_supercooled_water: np.ndarray,
        field_capacity: np.ndarray,
        soil_layer_thickness: np.ndarray,
        root_depth: np.ndarray,
        available_water: np.ndarray,
        horizontal_start: int,
        horizontal_end: int,
        vertical_end: int,
        **kwargs: Any,
    ) -> dict:
        wtr_rootzone_avail, wtr_rootzone_avail_max = (
            np.zeros_like(available_water) for _ in range(2)
        )
        for ic in range(horizontal_start, horizontal_end):
            bottom, bottom_m1, avail, avail_max = 0.0, 0.0, 0.0, 0.0
            for layer in range(vertical_end):
                dz = soil_layer_thickness[ic, layer]
                scool_min = min(max_supercooled_water[ic, layer], soil_water[ic, layer])
                avail_sl = max(soil_water[ic, layer] - scool_min, 0.0)
                inaccessible = soil_ice[ic, layer] + max_supercooled_water[ic, layer]
                avail_max_sl = max(field_capacity[ic, layer] * dz - inaccessible, 0.0)
                bottom = bottom + dz
                if root_depth[ic] >= bottom:
                    avail = avail + avail_sl
                    avail_max = avail_max + avail_max_sl
                elif root_depth[ic] > bottom_m1:
                    avail = avail + avail_sl * (root_depth[ic] - bottom_m1) / dz
                    avail_max = avail_max + avail_max_sl * (root_depth[ic] - bottom_m1) / dz
                bottom_m1 = bottom_m1 + dz
                wtr_rootzone_avail[ic, layer] = avail
                wtr_rootzone_avail_max[ic, layer] = avail_max
        return dict(available_water=wtr_rootzone_avail, max_available_water=wtr_rootzone_avail_max)

    @stencil_tests.input_data_fixture
    def input_data(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid) -> dict:
        shape = (grid.num_cells, grid.num_levels)

        def random(low: float, high: float) -> np.ndarray:
            return data_alloc.rng.uniform(low, high, shape).astype(ta.wpfloat)

        thickness = random(0.05, 2.0)
        # No soil below the bedrock
        thickness[::3, grid.num_levels // 2 :] = 0.0
        interface_depth = np.cumsum(thickness, axis=1)
        root_depth = interface_depth[:, -1] * data_alloc.rng.uniform(0.0, 1.0, grid.num_cells)
        root_depth[::5] = 0.0
        # Down to the bottom of a layer, and to the bedrock
        root_depth[1::5] = interface_depth[1::5, 1]
        root_depth[2::5] = interface_depth[2::5, -1]

        soil_water = random(0.0, 0.5) * thickness
        max_supercooled_water = random(0.0, 0.5) * thickness
        max_supercooled_water[1::4] = 0.0
        max_supercooled_water[2::4] = soil_water[2::4]
        # Some layers with more ice than the field capacity
        soil_ice = random(0.0, 0.5) * thickness
        soil_ice[1::2] = 0.0
        return dict(
            soil_water=data_alloc.as_field(soil_water, dims.CellDim, dims.KDim),
            soil_ice=data_alloc.as_field(soil_ice, dims.CellDim, dims.KDim),
            max_supercooled_water=data_alloc.as_field(
                max_supercooled_water, dims.CellDim, dims.KDim
            ),
            field_capacity=data_alloc.as_field(random(0.1, 0.5), dims.CellDim, dims.KDim),
            soil_layer_thickness=data_alloc.as_field(thickness, dims.CellDim, dims.KDim),
            root_depth=data_alloc.as_field(root_depth.astype(ta.wpfloat), dims.CellDim),
            available_water=data_alloc.zero_field(dims.CellDim, dims.KDim),
            max_available_water=data_alloc.zero_field(dims.CellDim, dims.KDim),
            horizontal_start=1,
            horizontal_end=grid.num_cells - 1,
            vertical_start=0,
            vertical_end=grid.num_levels - 1,
        )


@pytest.mark.single_precision_ready
class TestComputeCanopyConductance(stencil_tests.StencilTest):
    PROGRAM = compute_canopy_conductance
    OUTPUTS = ("canopy_conductance",)

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        leaf_area_index: np.ndarray,
        photosynthetically_active_down: np.ndarray,
        available_water: np.ndarray,
        max_available_water: np.ndarray,
        surface_temperature: np.ndarray,
        surface_pressure: np.ndarray,
        air_specific_humidity: np.ndarray,
        canopy_conductance: np.ndarray,
        horizontal_start: int,
        horizontal_end: int,
        **kwargs: Any,
    ) -> dict:
        k, a, b, c = 0.9, 5000.0, 10.0, 100.0
        epsilon = np.finfo(ta.wpfloat).eps
        canopy_cond_limited = np.zeros_like(canopy_conductance)
        for ic in range(horizontal_start, horizontal_end):
            lai = leaf_area_index[ic]
            zpar = max(1.0e-10, photosynthetically_active_down[ic])
            if lai > epsilon:
                d = (a + b * c) / (c * zpar)
                unlimited = (
                    np.log((d * np.exp(k * lai) + 1.0) / (d + 1.0)) * b / (d * zpar)
                    - np.log((d + np.exp(-k * lai)) / (d + 1.0))
                ) / (k * c)
            else:
                unlimited = epsilon

            w_crit = max_available_water[ic] * _CRITICAL_FRACTION
            w_wilt = max_available_water[ic] * _WILTING_FRACTION
            if w_crit - w_wilt > 0.0:
                water_stress = max(
                    0.0, min(1.0, (available_water[ic] - w_wilt) / (w_crit - w_wilt))
                )
            else:
                water_stress = 0.0

            if air_specific_humidity[ic] > _qsat_water(
                surface_temperature[ic], surface_pressure[ic]
            ):
                canopy_cond_limited[ic] = epsilon
            else:
                canopy_cond_limited[ic] = unlimited * water_stress
        return dict(canopy_conductance=canopy_cond_limited)

    @stencil_tests.input_data_fixture
    def input_data(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid) -> dict:
        def random(low: float, high: float) -> np.ndarray:
            return data_alloc.rng.uniform(low, high, grid.num_cells).astype(ta.wpfloat)

        leaf_area_index = random(0.0, 7.0)
        leaf_area_index[::7] = 0.0
        leaf_area_index[1::7] = np.finfo(ta.wpfloat).eps
        radiation = random(0.0, 500.0)
        radiation[::3] = 0.0
        max_available_water = random(0.05, 0.5)
        # From below the wilting point to above the critical one
        available_water = max_available_water * random(0.0, 1.2)
        max_available_water[::11] = 0.0
        # Saturated in part of the cells
        air_specific_humidity = random(0.0, 0.03)
        return dict(
            leaf_area_index=data_alloc.as_field(leaf_area_index, dims.CellDim),
            photosynthetically_active_down=data_alloc.as_field(radiation, dims.CellDim),
            available_water=data_alloc.as_field(available_water, dims.CellDim),
            max_available_water=data_alloc.as_field(max_available_water, dims.CellDim),
            surface_temperature=data_alloc.as_field(random(280.0, 310.0), dims.CellDim),
            surface_pressure=data_alloc.as_field(random(5.0e4, 1.05e5), dims.CellDim),
            air_specific_humidity=data_alloc.as_field(air_specific_humidity, dims.CellDim),
            critical_soil_water_fraction=ta.wpfloat(_CRITICAL_FRACTION),
            wilting_soil_water_fraction=ta.wpfloat(_WILTING_FRACTION),
            canopy_conductance=data_alloc.zero_field(dims.CellDim),
            horizontal_start=1,
            horizontal_end=grid.num_cells - 1,
        )


@pytest.mark.single_precision_ready
class TestComputeHumidityFactors(stencil_tests.StencilTest):
    PROGRAM = compute_humidity_factors
    OUTPUTS = ("air_humidity_factor", "surface_humidity_factor", "transpiration_humidity_factor")

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        vegetation_fraction: np.ndarray,
        snow_fraction: np.ndarray,
        wet_fraction: np.ndarray,
        available_water: np.ndarray,
        max_available_water: np.ndarray,
        canopy_conductance: np.ndarray,
        heat_drag_coefficient: np.ndarray,
        wind_speed: np.ndarray,
        top_soil_water: np.ndarray,
        top_residual_water: np.ndarray,
        top_porosity: np.ndarray,
        top_soil_layer_thickness: np.ndarray,
        saturation_humidity: np.ndarray,
        air_specific_humidity: np.ndarray,
        wilting_soil_water_fraction: ta.wpfloat,
        horizontal_start: int,
        horizontal_end: int,
        **kwargs: Any,
    ) -> dict:
        fact_q_air, fact_qsat_srf, fact_qsat_trans_srf = (
            np.zeros_like(wind_speed) for _ in range(3)
        )
        for ic in range(horizontal_start, horizontal_end):
            snow, wet = snow_fraction[ic], wet_fraction[ic]
            if available_water[ic] > wilting_soil_water_fraction * max_available_water[ic]:
                denominator = 1.0 + heat_drag_coefficient[ic] * max(1.0, wind_speed[ic]) / max(
                    1.0e-20, canopy_conductance[ic]
                )
                qsat_veg = snow + (1.0 - snow) * (wet + (1.0 - wet) / denominator)
                qsat_trans = (1.0 - snow) * (1.0 - wet) / denominator
            else:
                qsat_veg = snow + (1.0 - snow) * wet
                qsat_trans = 0.0

            ws_min = top_residual_water[ic] * top_soil_layer_thickness[ic]
            ws_max = top_porosity[ic] * top_soil_layer_thickness[ic]
            moisture = min(top_soil_water[ic], ws_max)
            if moisture > 0.0:
                rel_hum = 0.5 * (
                    1.0 - np.cos(max(moisture - ws_min, 0.0) / (ws_max - ws_min) * np.pi)
                )
            else:
                rel_hum = 0.0

            q_air, qsat_star = air_specific_humidity[ic], saturation_humidity[ic]
            if qsat_star * rel_hum > q_air and rel_hum > 1.0e-10:
                qsat_soil = snow + (1.0 - snow) * (wet + (1.0 - wet) * rel_hum)
                qair_soil = 1.0
            else:
                qsat_soil = snow + (1.0 - snow) * wet
                qair_soil = qsat_soil
            if q_air > qsat_star:
                qsat_soil = 1.0
                qair_soil = 1.0

            fpc = vegetation_fraction[ic]
            fact_qsat_srf[ic] = fpc * qsat_veg + (1.0 - fpc) * qsat_soil
            fact_q_air[ic] = fpc * qsat_veg + (1.0 - fpc) * qair_soil
            fact_qsat_trans_srf[ic] = fpc * qsat_trans
        return dict(
            air_humidity_factor=fact_q_air,
            surface_humidity_factor=fact_qsat_srf,
            transpiration_humidity_factor=fact_qsat_trans_srf,
        )

    @stencil_tests.input_data_fixture
    def input_data(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid) -> dict:
        def random(low: float, high: float) -> np.ndarray:
            return data_alloc.rng.uniform(low, high, grid.num_cells).astype(ta.wpfloat)

        def fraction() -> np.ndarray:
            values = random(0.0, 1.0)
            values[data_alloc.rng.integers(0, 4, grid.num_cells) == 0] = 0.0
            values[data_alloc.rng.integers(0, 8, grid.num_cells) == 0] = 1.0
            return values

        wilting_fraction = ta.wpfloat(_WILTING_FRACTION)
        max_available_water = random(0.05, 0.5)
        available_water = max_available_water * random(0.0, 1.0)
        available_water[::5] = wilting_fraction * max_available_water[::5]
        conductance = random(0.0, 0.05)
        conductance[::7] = 0.0
        wind_speed = random(0.5, 15.0)
        wind_speed[::9] = 1.0

        thickness = random(0.05, 0.1)
        porosity = random(0.35, 0.5)
        residual = random(0.01, 0.1)
        saturation_humidity = random(0.002, 0.02)
        air_specific_humidity = saturation_humidity * random(0.0, 1.3)
        # From below the residual water to above saturation
        soil_water = random(0.0, 0.6) * thickness
        soil_water[::6] = 0.0
        # Cells that reach the lower limit of the relative humidity: without air humidity only a
        # humidity between 0 and the limit does, with a negative one also dry soil
        soil_water[1::12] = ((residual + ta.wpfloat(1.4e-6) * (porosity - residual)) * thickness)[
            1::12
        ]
        air_specific_humidity[1::12] = 0.0
        air_specific_humidity[::12] = -1.0e-6
        air_specific_humidity[2::12] = saturation_humidity[2::12]

        fields = dict(
            vegetation_fraction=fraction(),
            snow_fraction=fraction(),
            wet_fraction=fraction(),
            available_water=available_water,
            max_available_water=max_available_water,
            canopy_conductance=conductance,
            heat_drag_coefficient=random(0.0, 0.05),
            wind_speed=wind_speed,
            top_soil_water=soil_water,
            top_residual_water=residual,
            top_porosity=porosity,
            top_soil_layer_thickness=thickness,
            saturation_humidity=saturation_humidity,
            air_specific_humidity=air_specific_humidity,
        )
        return dict(
            **{name: data_alloc.as_field(value, dims.CellDim) for name, value in fields.items()},
            wilting_soil_water_fraction=wilting_fraction,
            pi=ta.wpfloat(np.pi),
            air_humidity_factor=data_alloc.zero_field(dims.CellDim),
            surface_humidity_factor=data_alloc.zero_field(dims.CellDim),
            transpiration_humidity_factor=data_alloc.zero_field(dims.CellDim),
            horizontal_start=1,
            horizontal_end=grid.num_cells - 1,
        )


@pytest.mark.single_precision_ready
class TestSetGlacierHumidityFactors(stencil_tests.StencilTest):
    PROGRAM = set_glacier_humidity_factors
    OUTPUTS = ("air_humidity_factor", "surface_humidity_factor")

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        air_humidity_factor: np.ndarray,
        horizontal_start: int,
        horizontal_end: int,
        **kwargs: Any,
    ) -> dict:
        ones = np.zeros_like(air_humidity_factor)
        ones[horizontal_start:horizontal_end] = 1.0
        return dict(air_humidity_factor=ones, surface_humidity_factor=ones)

    @stencil_tests.input_data_fixture
    def input_data(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid) -> dict:
        return dict(
            air_humidity_factor=data_alloc.zero_field(dims.CellDim),
            surface_humidity_factor=data_alloc.zero_field(dims.CellDim),
            horizontal_start=1,
            horizontal_end=grid.num_cells - 1,
        )
