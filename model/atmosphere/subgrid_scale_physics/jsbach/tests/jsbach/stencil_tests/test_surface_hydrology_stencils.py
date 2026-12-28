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

from icon4py.model.atmosphere.subgrid_scale_physics.jsbach.stencils.surface_hydrology_stencils import (
    compute_column_means_and_sums,
    compute_glacier_water,
    compute_runoff_without_soil,
    compute_snow,
    compute_snow_density,
    compute_surface_water,
)
from icon4py.model.common import constants, dimension as dims, type_alias as ta
from icon4py.model.common.grid import base
from icon4py.model.testing import stencil_tests, test_utils

from . import utils


_RHOH2O = 1000.0
_ALF = constants.LATENT_HEAT_FOR_FUSION
_DTIME = 150.0
_MAX_SKIN_WATER = 2.0e-4
_TOLERANCE = 1.0e-13 if test_utils.wp_is_dp else 1.0e-4


def _arno_scheme(
    water_to_soil: float, wpi_rootzone: float, steepness: float, wpi_rootzone_max: float
) -> tuple[float, float]:
    zb1 = 1.0 + steepness
    zbm = 1.0 / zb1
    zconw1 = wpi_rootzone_max * zb1
    if water_to_soil > 0.0 and wpi_rootzone > 0.05 * wpi_rootzone_max:
        ws_rel = min(1.0, wpi_rootzone / wpi_rootzone_max)
        zvol = (1.0 - ws_rel) ** zbm - water_to_soil / zconw1
        runoff = water_to_soil - (wpi_rootzone_max - wpi_rootzone)
        if zvol > 0.0:
            runoff = runoff + wpi_rootzone_max * zvol**zb1
        runoff = max(min(runoff, water_to_soil), 0.0)
        return runoff, water_to_soil - runoff
    return 0.0, water_to_soil


@pytest.mark.single_precision_ready
class TestComputeSnow(stencil_tests.StencilTest):
    PROGRAM = compute_snow
    OUTPUTS = (
        "new_canopy_snow",
        "new_ground_snow",
        "canopy_melt",
        "ground_melt",
        "snow_deficit",
        "canopy_snow_melt_heat",
        "residual_phase_change_heat",
    )
    ABSOLUTE_TOLERANCE = 0.0
    RELATIVE_TOLERANCE = _TOLERANCE

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        canopy_snow: np.ndarray,
        ground_snow: np.ndarray,
        snow: np.ndarray,
        snow_fraction: np.ndarray,
        potential_evaporation: np.ndarray,
        phase_change_heat: np.ndarray,
        leaf_area_index: np.ndarray,
        max_vegetation_fraction: np.ndarray,
        air_temperature: np.ndarray,
        wind_speed_10m: np.ndarray,
        max_skin_water: float,
        dtime: float,
        horizontal_start: int,
        horizontal_end: int,
        **kwargs: Any,
    ) -> dict:
        can, soil, melt_can, melt_soil, deficit, q_snocpymlt, le_pc_remain = (
            np.zeros_like(ground_snow) for _ in range(7)
        )
        for ic in range(horizontal_start, horizontal_end):
            le = -1.0 * phase_change_heat[ic]
            skinres_canopy_max = max_skin_water * leaf_area_index[ic] * max_vegetation_fraction[ic]
            new_snow = snow[ic] * dtime / _RHOH2O
            evapo_snow_pot = snow_fraction[ic] * potential_evaporation[ic] * dtime / _RHOH2O

            new_snow_can = min(new_snow * 0.25, max(skinres_canopy_max - canopy_snow[ic], 0.0))
            new_snow_soil = new_snow - new_snow_can
            weq_can = min(
                max(0.0, canopy_snow[ic] + new_snow_can + evapo_snow_pot), skinres_canopy_max
            )
            evapo_snow = evapo_snow_pot - (weq_can - canopy_snow[ic] - new_snow_can)
            exp_t = max(0.0, air_temperature[ic] - (273.15 - 3.0)) / 1.87e5 * dtime
            melt_can[ic] = weq_can * (1.0 - np.exp(-exp_t))
            weq_can = weq_can - melt_can[ic]
            exp_w = wind_speed_10m[ic] / 1.56e5 * dtime
            snow_blown = weq_can * (1.0 - np.exp(-exp_w))
            can[ic] = weq_can - snow_blown
            new_snow_soil = new_snow_soil + snow_blown
            q_snocpymlt[ic] = melt_can[ic] * _RHOH2O * _ALF / dtime

            weq_soil = ground_snow[ic] + new_snow_soil + evapo_snow
            if weq_soil < 0.0:
                deficit[ic] = weq_soil
                weq_soil = 0.0
            if le > 0.0 and weq_soil > 0.0:
                melt_soil[ic] = min(le / (_RHOH2O * _ALF), weq_soil)
                le = le - melt_soil[ic] * _RHOH2O * _ALF
                weq_soil = weq_soil - melt_soil[ic]
            soil[ic] = weq_soil
            le_pc_remain[ic] = le
        return dict(
            new_canopy_snow=can,
            new_ground_snow=soil,
            canopy_melt=melt_can,
            ground_melt=melt_soil,
            snow_deficit=deficit,
            canopy_snow_melt_heat=q_snocpymlt,
            residual_phase_change_heat=le_pc_remain,
        )

    @stencil_tests.input_data_fixture
    def input_data(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid) -> dict:
        at_melt_limit = 270.15
        # The canopy holds up to 4e-4 m where it has leaves
        fields = utils.construct_cell_fields(
            data_alloc,
            grid,
            (
                "canopy_snow",
                "ground_snow",
                "snow",
                "snow_fraction",
                "potential_evaporation",
                "phase_change_heat",
                "leaf_area_index",
                "air_temperature",
                "wind_speed_10m",
            ),
            [
                # No snow at all, with heat left for melting
                (0.0, 0.0, 0.0, 0.0, -1.0e-3, -1.0e5, 2.5, 280.0, 5.0),
                (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.5, 280.0, 5.0),
                # Snowfall that the canopy catches, partly catches, and does not catch
                (1.0e-4, 0.01, 1.0e-3, 0.5, -1.0e-4, 0.0, 2.5, 260.0, 5.0),
                (3.9e-4, 0.01, 1.0e-2, 0.5, -1.0e-5, 0.0, 2.5, at_melt_limit, 0.0),
                (0.0, 0.0, 1.0e-3, 0.0, -1.0e-4, 0.0, 0.0, 260.0, 5.0),
                # More snow than the canopy can hold
                (8.0e-4, 0.01, 1.0e-3, 0.5, -1.0e-4, 0.0, 2.5, 275.0, 10.0),
                (8.0e-4, 0.01, 0.0, 0.5, 0.0, 0.0, 0.0, 275.0, 10.0),
                (3.9e-4, 0.001, 0.0, 0.9, 1.0e-3, 0.0, 2.5, 265.0, 5.0),
                # Evaporation takes snow from the ground, and more than there is
                (1.0e-5, 0.01, 0.0, 0.9, -1.0e-3, 0.0, 2.5, 275.0, 5.0),
                (1.0e-5, 1.0e-5, 0.0, 0.9, -1.0e-2, 0.0, 2.5, 275.0, 5.0),
                (1.0e-5, 1.0e-5, 0.0, 0.9, -1.0e-2, -1.0e5, 2.5, 275.0, 5.0),
                # The snow on the ground melts partly, by 2**-12 m to leave no heat, and completely
                (1.0e-4, 0.01, 1.0e-3, 0.5, -1.0e-4, -_RHOH2O * _ALF / 4096, 2.5, 280.0, 5.0),
                (0.0, 1.0e-4, 0.0, 0.5, 0.0, -1.0e6, 2.5, 280.0, 5.0),
                # Freezing
                (1.0e-4, 0.01, 0.0, 0.5, 0.0, 1.0e5, 2.5, 260.0, 20.0),
            ],
        )
        return dict(
            **fields,
            max_vegetation_fraction=data_alloc.constant_field(0.8, dims.CellDim),
            max_skin_water=ta.wpfloat(_MAX_SKIN_WATER),
            dtime=ta.wpfloat(_DTIME),
            new_canopy_snow=data_alloc.zero_field(dims.CellDim),
            new_ground_snow=data_alloc.zero_field(dims.CellDim),
            canopy_melt=data_alloc.zero_field(dims.CellDim),
            ground_melt=data_alloc.zero_field(dims.CellDim),
            snow_deficit=data_alloc.zero_field(dims.CellDim),
            canopy_snow_melt_heat=data_alloc.zero_field(dims.CellDim),
            residual_phase_change_heat=data_alloc.zero_field(dims.CellDim),
            horizontal_start=1,
            horizontal_end=grid.num_cells - 1,
        )


@pytest.mark.single_precision_ready
class TestComputeSurfaceWater(stencil_tests.StencilTest):
    PROGRAM = compute_surface_water
    OUTPUTS = (
        "new_skin_water",
        "surface_runoff",
        "infiltration",
        "soil_evaporation",
        "evaporation_deficit",
    )
    ABSOLUTE_TOLERANCE = 0.0
    RELATIVE_TOLERANCE = _TOLERANCE

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        skin_water: np.ndarray,
        canopy_melt: np.ndarray,
        ground_melt: np.ndarray,
        snow_deficit: np.ndarray,
        rain: np.ndarray,
        snow_fraction: np.ndarray,
        skin_water_fraction: np.ndarray,
        evapotranspiration: np.ndarray,
        potential_evaporation: np.ndarray,
        transpiration: np.ndarray,
        leaf_area_index: np.ndarray,
        max_vegetation_fraction: np.ndarray,
        root_zone_water: np.ndarray,
        root_zone_capacity: np.ndarray,
        steepness: np.ndarray,
        max_skin_water: float,
        dtime: float,
        horizontal_start: int,
        horizontal_end: int,
        **kwargs: Any,
    ) -> dict:
        """Without ponds."""
        wtr_skin, runoff, infilt, evapotrans_soil, deficit = (
            np.zeros_like(skin_water) for _ in range(5)
        )
        for ic in range(horizontal_start, horizontal_end):
            fract_snow, evapopot = snow_fraction[ic], potential_evaporation[ic]
            skinres_max = (
                max_skin_water + max_skin_water * leaf_area_index[ic] * max_vegetation_fraction[ic]
            )
            rain_in_m = rain[ic] * dtime / _RHOH2O
            transpiration_in_m = transpiration[ic] * dtime / _RHOH2O
            evapotrans_no_snow = (
                evapotranspiration[ic] * dtime / _RHOH2O
                - fract_snow * evapopot * dtime / _RHOH2O
                + snow_deficit[ic]
            )
            evapo_skin_pot = (
                (1.0 - fract_snow) * skin_water_fraction[ic] * evapopot * dtime / _RHOH2O
            )
            deficit[ic] = snow_deficit[ic]

            skin = skin_water[ic] + canopy_melt[ic]
            water_to_soil = ground_melt[ic] + max(0.0, skin - skinres_max)
            skin = min(skinres_max, skin)

            rain_to_skinres = min(rain_in_m * 0.25, max(skinres_max - skin, 0.0))
            water_to_soil = water_to_soil + max(rain_in_m - rain_to_skinres, 0.0)
            skin_pre_rain = skin
            skin = min(skinres_max, max(0.0, skin_pre_rain + rain_to_skinres + evapo_skin_pot))
            evapo_skin = skin - (skin_pre_rain + rain_to_skinres)
            evapotrans_soil_in_m = evapotrans_no_snow - evapo_skin
            evapo_soil = evapotrans_soil_in_m - transpiration_in_m
            if evapo_skin_pot < 0.0:
                deficit[ic] = deficit[ic] + evapo_skin_pot - evapo_skin
            if evapo_soil > 0.0:
                water_to_soil = water_to_soil + evapo_soil
            if transpiration_in_m > 0.0:
                water_to_soil = water_to_soil + transpiration_in_m

            wtr_skin[ic] = skin
            evapotrans_soil[ic] = evapotrans_soil_in_m * _RHOH2O / dtime
            runoff[ic], infilt[ic] = _arno_scheme(
                water_to_soil, root_zone_water[ic], steepness[ic], root_zone_capacity[ic]
            )
        return dict(
            new_skin_water=wtr_skin,
            surface_runoff=runoff,
            infiltration=infilt,
            soil_evaporation=evapotrans_soil,
            evaporation_deficit=deficit,
        )

    @stencil_tests.input_data_fixture
    def input_data(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid) -> dict:
        full = 4.0e-4
        fields = utils.construct_cell_fields(
            data_alloc,
            grid,
            (
                "skin_water",
                "canopy_melt",
                "ground_melt",
                "snow_deficit",
                "rain",
                "snow_fraction",
                "skin_water_fraction",
                "evapotranspiration",
                "potential_evaporation",
                "transpiration",
                "root_zone_water",
                "root_zone_capacity",
            ),
            [
                # No water, and the small negative rain that ICON has on some cells
                (0.0, 0.0, 0.0, 0.0, 0.0, 0.3, 0.0, -1.0e-4, -2.0e-4, -5.0e-5, 0.3, 0.5),
                (0.0, 0.0, 0.0, 0.0, -1.0e-8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.3, 0.5),
                # Rain on an empty, a partly filled and a full skin reservoir.
                # The last one with more water in the root zone than fits
                (0.0, 0.0, 0.0, 0.0, 1.0e-3, 0.0, 0.0, -1.0e-4, -2.0e-4, 0.0, 0.3, 0.5),
                (3.9e-4, 0.0, 0.0, 0.0, 1.0e-3, 0.0, 0.9, -1.0e-5, -2.0e-5, 0.0, 0.4, 0.5),
                (full, 0.0, 0.0, 0.0, 1.0e-3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.51, 0.5),
                # Meltwater overflows
                (1.0e-4, 5.0e-4, 1.0e-3, 0.0, 0.0, 0.5, 0.2, -1.0e-4, -2.0e-4, 0.0, 0.45, 0.5),
                # Evaporation beyond the skin water, and what the snow could not cover
                (1.0e-6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, -1.0e-3, -1.0e-3, -1.0e-4, 0.3, 0.5),
                (1.0e-4, 0.0, 0.0, -1.0e-4, 0.0, 0.5, 0.2, -1.0e-3, -1.0e-3, -1.0e-4, 0.3, 0.5),
                # Dew that overfills the skin reservoir, on the soil, and on the leaves
                (3.9e-4, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0e-3, 1.0e-3, 0.0, 0.3, 0.5),
                (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0e-4, 1.0e-4, 5.0e-5, 0.3, 0.5),
                (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0e-4, 1.0e-4, 5.0e-5, 0.3, 0.5),
                # Root zone full, at and below the limit for runoff, and without pore space
                (full, 0.0, 0.0, 0.0, 1.0e-3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.5),
                (full, 0.0, 0.0, 0.0, 1.0e-3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.025, 0.5),
                (full, 0.0, 0.0, 0.0, 1.0e-3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.02, 0.5),
                (full, 0.0, 0.0, 0.0, 1.0e-3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                # More water than fits into the root zone
                (full, 0.0, 0.3, 0.0, 1.0e-3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.45, 0.5),
            ],
        )
        return dict(
            **fields,
            # Exactly `full` with the capacity of the ground
            leaf_area_index=data_alloc.constant_field(2.0, dims.CellDim),
            max_vegetation_fraction=data_alloc.constant_field(0.5, dims.CellDim),
            steepness=data_alloc.random_field(dims.CellDim, low=0.01, high=0.5, dtype=ta.wpfloat),
            max_skin_water=ta.wpfloat(_MAX_SKIN_WATER),
            dtime=ta.wpfloat(_DTIME),
            new_skin_water=data_alloc.zero_field(dims.CellDim),
            surface_runoff=data_alloc.zero_field(dims.CellDim),
            infiltration=data_alloc.zero_field(dims.CellDim),
            soil_evaporation=data_alloc.zero_field(dims.CellDim),
            evaporation_deficit=data_alloc.zero_field(dims.CellDim),
            horizontal_start=1,
            horizontal_end=grid.num_cells - 1,
        )


@pytest.mark.single_precision_ready
class TestComputeSnowDensity(stencil_tests.StencilTest):
    PROGRAM = compute_snow_density
    OUTPUTS = ("new_snow_density",)
    ABSOLUTE_TOLERANCE = 0.0
    RELATIVE_TOLERANCE = _TOLERANCE

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        snow_density: np.ndarray,
        ground_snow: np.ndarray,
        new_ground_snow: np.ndarray,
        mean_snow_temperature: np.ndarray,
        dtime: float,
        horizontal_start: int,
        horizontal_end: int,
        **kwargs: Any,
    ) -> dict:
        tmelt, csnow_tmin, crhosmint, crhosmaxt, crhosmax_tmin = 273.15, 258.15, 0.125, 0.4, 200.0
        out = np.zeros_like(snow_density)
        for ic in range(horizontal_start, horizontal_end):
            dens, old, new = snow_density[ic], ground_snow[ic], new_ground_snow[ic]
            if old * _RHOH2O / dens > 0.02:
                t_snow_rel = (min(tmelt, mean_snow_temperature[ic]) - csnow_tmin) / (
                    tmelt - csnow_tmin
                )
                tau = min(max(0.05, crhosmint + (crhosmaxt - crhosmint) * t_snow_rel), crhosmaxt)
                rho_max = crhosmax_tmin + max(-0.25, t_snow_rel) * (400.0 - crhosmax_tmin)
                dens = max(dens, rho_max + (dens - rho_max) * np.exp(-tau * dtime / 86400.0))
            else:
                dens = 50.0
            if new > old and dens > 50.0:
                dens = (dens * old + 50.0 * (new - old)) / new
            out[ic] = dens
        return dict(new_snow_density=out)

    @stencil_tests.input_data_fixture
    def input_data(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid) -> dict:
        names = ("snow_density", "ground_snow", "new_ground_snow", "mean_snow_temperature")
        return dict(
            **utils.construct_cell_fields(
                data_alloc,
                grid,
                names,
                [
                    # No snow, new snow on bare ground, and thin old snow
                    (50.0, 0.0, 0.0, 273.15),
                    (50.0, 0.0, 0.01, 270.0),
                    (200.0, 0.002, 0.002, 270.0),
                    (200.0, 0.002, 0.01, 270.0),
                    # At the limit of thin snow
                    (200.0, 0.004, 0.004, 270.0),
                    # As much, more and less snow than before
                    (200.0, 0.1, 0.1, 268.0),
                    (200.0, 0.1, 0.11, 268.0),
                    (200.0, 0.1, 0.09, 268.0),
                    (50.0, 0.1, 0.12, 240.0),
                    # At and beyond the limits of the temperature
                    (300.0, 0.1, 0.1, 273.15),
                    (300.0, 0.1, 0.1, 280.0),
                    (100.0, 0.1, 0.1, 258.15),
                    (100.0, 0.1, 0.1, 255.0),
                    (100.0, 0.1, 0.1, 230.0),
                    # Denser than cold snow gets
                    (390.0, 0.1, 0.1, 250.0),
                    (400.0, 0.1, 0.1, 273.15),
                ],
            ),
            dtime=ta.wpfloat(_DTIME),
            new_snow_density=data_alloc.zero_field(dims.CellDim),
            horizontal_start=1,
            horizontal_end=grid.num_cells - 1,
        )


@pytest.mark.single_precision_ready
class TestComputeColumnMeansAndSums(stencil_tests.StencilTest):
    PROGRAM = compute_column_means_and_sums
    OUTPUTS = ("mean_snow_temperature", "root_zone_water", "root_zone_capacity")
    ABSOLUTE_TOLERANCE = 0.0
    RELATIVE_TOLERANCE = _TOLERANCE

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        snow_temperature: np.ndarray,
        snow_layer_thickness: np.ndarray,
        soil_water: np.ndarray,
        soil_ice: np.ndarray,
        porosity: np.ndarray,
        soil_layer_thickness: np.ndarray,
        root_layer_thickness: np.ndarray,
        horizontal_start: int,
        horizontal_end: int,
        vertical_end: int,
        **kwargs: Any,
    ) -> dict:
        def amount_in_rootzone(ws: np.ndarray, dz: np.ndarray, dz_root: np.ndarray) -> float:
            """`get_amount_in_rootzone`."""
            root_depth = sum(dz_root)
            bottom = bottom_m1 = ws_root = 0.0
            for jk in range(len(dz)):
                bottom = bottom + dz[jk]
                if root_depth >= bottom:
                    ws_root = ws_root + ws[jk]
                elif root_depth > bottom_m1:
                    ws_root = ws_root + ws[jk] * (root_depth - bottom_m1) / dz[jk]
                bottom_m1 = bottom_m1 + dz[jk]
            return ws_root

        def mean_temperature(t_snow: np.ndarray, dz: np.ndarray) -> float:
            total = sum(dz)
            last = len(dz) - 1
            t_snow_mean = t_snow[0]
            for jk in range(last, -1, -1):
                if dz[jk] > constants.WP_EPS:
                    weighted = t_snow[jk] * (dz[jk] / total)
                    t_snow_mean = weighted if jk == last else t_snow_mean + weighted
            return t_snow_mean

        t_mean, wpi, wpi_max = (np.zeros_like(snow_temperature) for _ in range(3))
        for ic in range(horizontal_start, horizontal_end):
            # Every level is the lowest one of a column that ends there
            for nlev in range(1, vertical_end + 1):
                column = (ic, slice(0, nlev))
                dz, dz_root = soil_layer_thickness[column], root_layer_thickness[column]
                wsat = porosity[column] * dz
                ws = np.where(wsat > 0.0, soil_water[column] + soil_ice[column], 0.0)
                t_mean[ic, nlev - 1] = mean_temperature(
                    snow_temperature[column], snow_layer_thickness[column]
                )
                wpi[ic, nlev - 1] = amount_in_rootzone(ws, dz, dz_root)
                wpi_max[ic, nlev - 1] = amount_in_rootzone(wsat, dz, dz_root)
        return dict(mean_snow_temperature=t_mean, root_zone_water=wpi, root_zone_capacity=wpi_max)

    @stencil_tests.input_data_fixture
    def input_data(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid) -> dict:
        num_cells, nlev = grid.num_cells, grid.num_levels
        rng = data_alloc.rng

        def layers(depth: np.ndarray, thickness: np.ndarray) -> np.ndarray:
            """Part of each layer above `depth`, as `soil_depth_to_layers_2d`."""
            top = np.cumsum(thickness) - thickness
            return np.clip(depth[:, np.newaxis] - top, 0.0, thickness)

        # Binary fractions, so that the depths are exactly at the interfaces
        nominal = 0.0625 * np.arange(1, nlev + 1)
        interfaces = np.cumsum(nominal)
        soil_depth = rng.uniform(0.1, interfaces[-1], num_cells)
        soil_depth[1:4] = interfaces[-1]
        root_depth = soil_depth * rng.uniform(0.0, 1.0, num_cells)
        root_depth[2] = interfaces[1]
        root_depth[3::4] = soil_depth[3::4]
        root_depth[4::4] = 0.0
        porosity = rng.uniform(0.3, 0.6, (num_cells, nlev))
        porosity[::3, 0] = 0.0

        # Snow fills the layers from below
        thickness = rng.uniform(0.05, 0.1, (num_cells, nlev))
        for ic in range(num_cells):
            thickness[ic, : nlev - ic % (nlev + 1)] = 0.0
        thickness[1, -1] = 0.5 * constants.WP_EPS
        thickness[2, -3:-1] = 0.5 * constants.WP_EPS
        thickness[3, -1] = 0.0

        def as_field(value: np.ndarray) -> Any:
            return data_alloc.as_field(value.astype(ta.wpfloat), dims.CellDim, dims.KDim)

        return dict(
            snow_temperature=as_field(rng.uniform(230.0, 273.15, (num_cells, nlev))),
            snow_layer_thickness=as_field(thickness),
            soil_water=as_field(rng.uniform(0.0, 0.1, (num_cells, nlev))),
            soil_ice=as_field(rng.uniform(0.0, 0.1, (num_cells, nlev))),
            porosity=as_field(porosity),
            soil_layer_thickness=as_field(layers(soil_depth, nominal)),
            root_layer_thickness=as_field(layers(root_depth, nominal)),
            mean_snow_temperature=data_alloc.zero_field(dims.CellDim, dims.KDim),
            root_zone_water=data_alloc.zero_field(dims.CellDim, dims.KDim),
            root_zone_capacity=data_alloc.zero_field(dims.CellDim, dims.KDim),
            horizontal_start=1,
            horizontal_end=num_cells - 1,
            vertical_start=0,
            vertical_end=nlev,
        )


@pytest.mark.single_precision_ready
class TestComputeRunoffWithoutSoil(stencil_tests.StencilTest):
    PROGRAM = compute_runoff_without_soil
    OUTPUTS = ("runoff",)
    ABSOLUTE_TOLERANCE = 0.0
    RELATIVE_TOLERANCE = _TOLERANCE

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        rain: np.ndarray,
        snow: np.ndarray,
        evapotranspiration: np.ndarray,
        horizontal_start: int,
        horizontal_end: int,
        **kwargs: Any,
    ) -> dict:
        runoff = np.zeros_like(rain)
        for ic in range(horizontal_start, horizontal_end):
            runoff[ic] = rain[ic] + snow[ic] + evapotranspiration[ic]
        return dict(runoff=runoff)

    @stencil_tests.input_data_fixture
    def input_data(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid) -> dict:
        return dict(
            **utils.construct_cell_fields(
                data_alloc,
                grid,
                ("rain", "snow", "evapotranspiration"),
                [(1.0e-3, 0.0, -1.0e-4), (0.0, 1.0e-3, 1.0e-5), (0.0, 0.0, -1.0e-4)],
            ),
            runoff=data_alloc.zero_field(dims.CellDim),
            horizontal_start=1,
            horizontal_end=grid.num_cells - 1,
        )


@pytest.mark.single_precision_ready
class TestComputeGlacierWater(stencil_tests.StencilTest):
    PROGRAM = compute_glacier_water
    OUTPUTS = ("new_glacier_water",)
    ABSOLUTE_TOLERANCE = 0.0
    RELATIVE_TOLERANCE = _TOLERANCE

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        glacier_water: np.ndarray,
        snow: np.ndarray,
        potential_evaporation: np.ndarray,
        phase_change_heat: np.ndarray,
        dtime: float,
        horizontal_start: int,
        horizontal_end: int,
        **kwargs: Any,
    ) -> dict:
        """With a snow fraction of 1."""
        weq_glac = np.zeros_like(glacier_water)
        for ic in range(horizontal_start, horizontal_end):
            le_pc_remain = -1.0 * phase_change_heat[ic]
            new_snow = snow[ic] * dtime / _RHOH2O
            evapo_snow_pot = 1.0 * potential_evaporation[ic] * dtime / _RHOH2O
            weq_glac[ic] = glacier_water[ic] + new_snow + evapo_snow_pot
            if le_pc_remain > 0.0:
                weq_glac[ic] = weq_glac[ic] - le_pc_remain / (_RHOH2O * _ALF)
        return dict(new_glacier_water=weq_glac)

    @stencil_tests.input_data_fixture
    def input_data(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid) -> dict:
        return dict(
            **utils.construct_cell_fields(
                data_alloc,
                grid,
                ("glacier_water", "snow", "potential_evaporation", "phase_change_heat"),
                [
                    (1.0, 1.0e-3, -1.0e-3, 0.0),
                    (1.0, 0.0, -1.0e-3, -1.0e6),
                    (1.0, 0.0, 1.0e-3, 1.0e6),
                    # The amount of ice is not limited
                    (0.0, 0.0, 0.0, -1.0e6),
                ],
            ),
            dtime=ta.wpfloat(_DTIME),
            new_glacier_water=data_alloc.zero_field(dims.CellDim),
            horizontal_start=1,
            horizontal_end=grid.num_cells - 1,
        )
