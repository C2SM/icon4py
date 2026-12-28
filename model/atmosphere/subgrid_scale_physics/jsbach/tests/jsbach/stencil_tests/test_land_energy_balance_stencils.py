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

from icon4py.model.atmosphere.subgrid_scale_physics.jsbach.stencils.land_energy_balance_stencils import (
    compute_glacier_saturation,
    compute_land_balance,
    compute_radiative_temperature_pow4,
    compute_vegetation_ground_terms,
    compute_vegetation_saturation,
    keep_surface_temperature,
    solve_surface_energy_balance,
)
from icon4py.model.common import constants, dimension as dims, type_alias as ta
from icon4py.model.common.grid import base
from icon4py.model.testing import stencil_tests, test_utils

from .utils import fraction_array, qsat_ice, qsat_water, random_array


def _saturation_reference(
    *,
    qsat: Any,
    surface_temperature: np.ndarray,
    tile_fraction: np.ndarray,
    surface_pressure: np.ndarray,
    cells: range,
) -> dict:
    t_old, qsat_star, dqdt = (np.zeros_like(surface_temperature) for _ in range(3))
    for ic in cells:
        t_old[ic] = 280.0 if tile_fraction[ic] <= 0.0 else surface_temperature[ic]
        qsat_star[ic] = qsat(t_old[ic], surface_pressure[ic])
        dqdt[ic] = (qsat(t_old[ic] + ta.wpfloat(0.001), surface_pressure[ic]) - qsat_star[ic]) * (
            1000.0
        )
    return dict(
        old_temperature=t_old, saturation_humidity=qsat_star, saturation_humidity_slope=dqdt
    )


@pytest.mark.single_precision_ready
class TestComputeGlacierSaturation(stencil_tests.StencilTest):
    PROGRAM = compute_glacier_saturation
    OUTPUTS = (
        "old_temperature",
        "saturation_humidity",
        "saturation_humidity_slope",
    )
    # The slope is a difference of nearly equal numbers
    ABSOLUTE_TOLERANCE = 0.0
    RELATIVE_TOLERANCE = 1.0e-10 if test_utils.wp_is_dp else 5.0e-2

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        surface_temperature: np.ndarray,
        tile_fraction: np.ndarray,
        surface_pressure: np.ndarray,
        horizontal_start: int,
        horizontal_end: int,
        **kwargs: Any,
    ) -> dict:
        return _saturation_reference(
            qsat=qsat_ice,
            surface_temperature=surface_temperature,
            tile_fraction=tile_fraction,
            surface_pressure=surface_pressure,
            cells=range(horizontal_start, horizontal_end),
        )

    @stencil_tests.input_data_fixture
    def input_data(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid) -> dict:
        def random(low: float, high: float) -> np.ndarray:
            return random_array(data_alloc, grid.num_cells, low, high)

        inputs = dict(
            surface_temperature=random(230.0, 320.0),
            tile_fraction=fraction_array(data_alloc, grid.num_cells),
            surface_pressure=random(5.0e4, 1.05e5),
        )
        return dict(
            **{name: data_alloc.as_field(value, dims.CellDim) for name, value in inputs.items()},
            **{
                name: data_alloc.zero_field(dims.CellDim)
                for name in TestComputeGlacierSaturation.OUTPUTS
            },
            horizontal_start=1,
            horizontal_end=grid.num_cells - 1,
        )


@pytest.mark.single_precision_ready
class TestComputeVegetationSaturation(stencil_tests.StencilTest):
    PROGRAM = compute_vegetation_saturation
    OUTPUTS = (
        "old_temperature",
        "saturation_humidity",
        "saturation_humidity_slope",
    )
    # The slope is a difference of nearly equal numbers
    ABSOLUTE_TOLERANCE = 0.0
    RELATIVE_TOLERANCE = 1.0e-10 if test_utils.wp_is_dp else 5.0e-2

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        surface_temperature: np.ndarray,
        tile_fraction: np.ndarray,
        surface_pressure: np.ndarray,
        horizontal_start: int,
        horizontal_end: int,
        **kwargs: Any,
    ) -> dict:
        return _saturation_reference(
            qsat=qsat_water,
            surface_temperature=surface_temperature,
            tile_fraction=tile_fraction,
            surface_pressure=surface_pressure,
            cells=range(horizontal_start, horizontal_end),
        )

    @stencil_tests.input_data_fixture
    def input_data(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid) -> dict:
        def random(low: float, high: float) -> np.ndarray:
            return random_array(data_alloc, grid.num_cells, low, high)

        inputs = dict(
            surface_temperature=random(230.0, 320.0),
            tile_fraction=fraction_array(data_alloc, grid.num_cells),
            surface_pressure=random(5.0e4, 1.05e5),
        )
        return dict(
            **{name: data_alloc.as_field(value, dims.CellDim) for name, value in inputs.items()},
            **{
                name: data_alloc.zero_field(dims.CellDim)
                for name in TestComputeVegetationSaturation.OUTPUTS
            },
            horizontal_start=1,
            horizontal_end=grid.num_cells - 1,
        )


@pytest.mark.single_precision_ready
class TestComputeVegetationGroundTerms(stencil_tests.StencilTest):
    PROGRAM = compute_vegetation_ground_terms
    OUTPUTS = (
        "freezing_heat_limit",
        "melting_heat_limit",
        "ground_forcing",
    )
    ABSOLUTE_TOLERANCE = 1.0e-9 if test_utils.wp_is_dp else 1.0e-2
    RELATIVE_TOLERANCE = 1.0e-13 if test_utils.wp_is_dp else 1.0e-5

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        ground_snow: np.ndarray,
        top_soil_water: np.ndarray,
        top_max_supercooled_water: np.ndarray,
        top_soil_ice: np.ndarray,
        ground_heat_flux: np.ndarray,
        residual_phase_change_heat: np.ndarray,
        min_snow_depth: float,
        dtime: float,
        horizontal_start: int,
        horizontal_end: int,
        **kwargs: Any,
    ) -> dict:
        le_freeze_pot, le_melt_pot, forc_hflx = (np.zeros_like(ground_snow) for _ in range(3))
        hlp3 = constants.WATER_DENSITY * constants.LATENT_HEAT_FOR_FUSION
        for ic in range(horizontal_start, horizontal_end):
            forc_hflx[ic] = ground_heat_flux[ic] + residual_phase_change_heat[ic] / dtime
            if ground_snow[ic] * constants.WATER_DENSITY / constants.SNOW_DENSITY > min_snow_depth:
                le_freeze_pot[ic] = 0.0
                le_melt_pot[ic] = -ground_snow[ic] * hlp3
            else:
                hlp1 = max(top_soil_water[ic] - top_max_supercooled_water[ic], 0.0)
                hlp2 = top_soil_ice[ic] * (constants.ICE_DENSITY / constants.WATER_DENSITY)
                le_freeze_pot[ic] = hlp1 * hlp3
                le_melt_pot[ic] = -(ground_snow[ic] + hlp2) * hlp3
        return dict(
            freezing_heat_limit=le_freeze_pot,
            melting_heat_limit=le_melt_pot,
            ground_forcing=forc_hflx,
        )

    @stencil_tests.input_data_fixture
    def input_data(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid) -> dict:
        def random(low: float, high: float) -> np.ndarray:
            return random_array(data_alloc, grid.num_cells, low, high)

        inputs = dict(
            ground_snow=random(0.0, 0.012),
            top_soil_water=random(0.0, 0.03),
            top_max_supercooled_water=random(0.0, 0.03),
            top_soil_ice=random(0.0, 0.03),
            ground_heat_flux=random(-100.0, 100.0),
            residual_phase_change_heat=random(-1.0e4, 1.0e4),
        )
        # Exactly the minimum depth
        inputs["ground_snow"][::4] = 0.006
        inputs["ground_snow"][1::4] = 0.0
        inputs["top_max_supercooled_water"][2::3] = inputs["top_soil_water"][2::3]

        return dict(
            **{name: data_alloc.as_field(value, dims.CellDim) for name, value in inputs.items()},
            min_snow_depth=ta.wpfloat(0.02),
            dtime=ta.wpfloat(150.0),
            **{
                name: data_alloc.zero_field(dims.CellDim)
                for name in TestComputeVegetationGroundTerms.OUTPUTS
            },
            horizontal_start=1,
            horizontal_end=grid.num_cells - 1,
        )


@pytest.mark.single_precision_ready
class TestSolveSurfaceEnergyBalance(stencil_tests.StencilTest):
    PROGRAM = solve_surface_energy_balance
    OUTPUTS = (
        "surface_temperature",
        "phase_change_heat",
    )
    ABSOLUTE_TOLERANCE = 1.0e-7 if test_utils.wp_is_dp else 2.0e1
    RELATIVE_TOLERANCE = 1.0e-12 if test_utils.wp_is_dp else 1.0e-5

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        old_temperature: np.ndarray,
        old_saturation_humidity: np.ndarray,
        saturation_humidity_slope: np.ndarray,
        air_temperature: np.ndarray,
        air_humidity: np.ndarray,
        heat_conductance: np.ndarray,
        net_radiation: np.ndarray,
        ground_forcing: np.ndarray,
        ground_heat_capacity: np.ndarray,
        air_humidity_factor: np.ndarray,
        surface_humidity_factor: np.ndarray,
        snow_fraction: np.ndarray,
        freezing_heat_limit: np.ndarray,
        melting_heat_limit: np.ndarray,
        tile_fraction: np.ndarray,
        dtime: float,
        horizontal_start: int,
        horizontal_end: int,
        **kwargs: Any,
    ) -> dict:
        alv = constants.LATENT_HEAT_FOR_VAPORISATION
        als = constants.LATENT_HEAT_FOR_SUBLIMATION
        emissivity = constants.DEFAULT_SURFACE_EMISSIVITY * constants.STEFAN_BOLTZMANN_CONSTANT
        t_unfilt, le_phase_change = (np.zeros_like(old_temperature) for _ in range(2))
        for ic in range(horizontal_start, horizontal_end):
            if tile_fraction[ic] <= 0.0:
                t_unfilt[ic] = old_temperature[ic]
                continue
            # `surface_temp_implicit` with `alpha = 1` and `t_acoef = q_acoef = 0`
            s_old = constants.CVD * old_temperature[ic]
            s_melt = constants.CVD * constants.MELTING_TEMPERATURE
            heat_trans_coef = heat_conductance[ic]
            cp_inv = 1.0 / constants.CVD
            ground_hcap_s = ground_heat_capacity[ic] * cp_inv
            latent_heat = als * snow_fraction[ic] + alv * (
                surface_humidity_factor[ic] - snow_fraction[ic]
            )
            latent_heat_air = als * snow_fraction[ic] + alv * (
                air_humidity_factor[ic] - snow_fraction[ic]
            )
            thermal_response_term = dtime * (
                cp_inv * 4.0 * emissivity * (cp_inv * s_old) ** 3
                + heat_trans_coef * latent_heat * cp_inv * saturation_humidity_slope[ic]
            )
            sensible_heat_term = dtime * heat_trans_coef
            energy_flux_term = dtime * (
                net_radiation[ic]
                + heat_trans_coef * constants.CVD * air_temperature[ic]
                + heat_trans_coef
                * (-latent_heat * old_saturation_humidity[ic] + latent_heat_air * air_humidity[ic])
                + ground_forcing[ic]
            )
            avail_phc_energy = ground_hcap_s * (s_melt - s_old) - (
                thermal_response_term * (s_old - s_melt)
                - sensible_heat_term * s_melt
                + energy_flux_term
            )
            if avail_phc_energy < 0.0:
                phase_change = max(melting_heat_limit[ic], avail_phc_energy)
            elif avail_phc_energy > 0.0:
                phase_change = min(freezing_heat_limit[ic], avail_phc_energy)
            else:
                phase_change = 0.0
            denominator = ground_hcap_s + thermal_response_term + sensible_heat_term
            numerator = (ground_hcap_s + thermal_response_term) * s_old + energy_flux_term
            if 0.0 < abs(phase_change) < abs(avail_phc_energy):
                s_new = (numerator + phase_change) / denominator
            elif abs(phase_change) > 0.0:
                s_new = s_melt
            else:
                s_new = numerator / denominator
            t_unfilt[ic] = s_new / constants.CVD
            le_phase_change[ic] = phase_change
        return dict(surface_temperature=t_unfilt, phase_change_heat=le_phase_change)

    @stencil_tests.input_data_fixture
    def input_data(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid) -> dict:
        def random(low: float, high: float) -> np.ndarray:
            return random_array(data_alloc, grid.num_cells, low, high)

        inputs = dict(
            old_temperature=random(240.0, 310.0),
            old_saturation_humidity=random(1.0e-3, 2.0e-2),
            saturation_humidity_slope=random(1.0e-4, 1.0e-3),
            air_temperature=random(240.0, 310.0),
            air_humidity=random(1.0e-3, 2.0e-2),
            heat_conductance=random(1.0e-3, 5.0e-2),
            net_radiation=random(-200.0, 800.0),
            ground_forcing=random(-100.0, 100.0),
            ground_heat_capacity=random(5.0e4, 2.0e5),
            air_humidity_factor=random(0.0, 1.0),
            surface_humidity_factor=random(0.0, 1.0),
            snow_fraction=fraction_array(data_alloc, grid.num_cells),
            freezing_heat_limit=random(0.0, 1.0e3),
            melting_heat_limit=random(-1.0e3, 0.0),
            tile_fraction=np.ones(grid.num_cells, dtype=ta.wpfloat),
        )
        # Warmer and colder than the melting point, with little and with enough ice and water
        inputs["old_temperature"][0::7] = 300.0
        inputs["old_temperature"][1::7] = 280.0
        inputs["melting_heat_limit"][1::7] = -1.0e12
        inputs["old_temperature"][2::7] = 250.0
        inputs["old_temperature"][3::7] = 265.0
        inputs["freezing_heat_limit"][3::7] = 1.0e12
        for name in ("air_temperature", "net_radiation"):
            inputs[name][0::7] = 300.0
            inputs[name][1::7] = 300.0
            inputs[name][2::7] = 250.0 if name == "air_temperature" else -100.0
            inputs[name][3::7] = 250.0 if name == "air_temperature" else -100.0
        # Exactly at the melting point without any heat flux
        inputs["old_temperature"][4::7] = constants.MELTING_TEMPERATURE
        for name in ("heat_conductance", "net_radiation", "ground_forcing"):
            inputs[name][4::7] = 0.0
        # No ice and no water
        inputs["freezing_heat_limit"][5::7] = 0.0
        inputs["melting_heat_limit"][5::7] = 0.0
        inputs["tile_fraction"][6::7] = 0.0

        return dict(
            **{name: data_alloc.as_field(value, dims.CellDim) for name, value in inputs.items()},
            dtime=ta.wpfloat(150.0),
            **{
                name: data_alloc.zero_field(dims.CellDim)
                for name in TestSolveSurfaceEnergyBalance.OUTPUTS
            },
            horizontal_start=1,
            horizontal_end=grid.num_cells - 1,
        )


@pytest.mark.single_precision_ready
class TestKeepSurfaceTemperature(stencil_tests.StencilTest):
    PROGRAM = keep_surface_temperature
    OUTPUTS = (
        "surface_temperature",
        "phase_change_heat",
    )
    ABSOLUTE_TOLERANCE = 0.0
    RELATIVE_TOLERANCE = 0.0

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        old_temperature: np.ndarray,
        horizontal_start: int,
        horizontal_end: int,
        **kwargs: Any,
    ) -> dict:
        t_unfilt = np.zeros_like(old_temperature)
        t_unfilt[horizontal_start:horizontal_end] = old_temperature[horizontal_start:horizontal_end]
        # Differs from the zeros of the reference where it is not set
        le_phase_change = np.ones_like(old_temperature)
        le_phase_change[horizontal_start:horizontal_end] = 0.0
        return dict(surface_temperature=t_unfilt, phase_change_heat=le_phase_change)

    @stencil_tests.input_data_fixture
    def input_data(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid) -> dict:
        return dict(
            old_temperature=data_alloc.random_field(
                dims.CellDim, low=240.0, high=310.0, dtype=ta.wpfloat
            ),
            surface_temperature=data_alloc.zero_field(dims.CellDim),
            phase_change_heat=data_alloc.constant_field(1.0, dims.CellDim, dtype=ta.wpfloat),
            horizontal_start=1,
            horizontal_end=grid.num_cells - 1,
        )


@pytest.mark.single_precision_ready
class TestComputeLandBalance(stencil_tests.StencilTest):
    PROGRAM = compute_land_balance
    OUTPUTS = (
        "saturation_humidity",
        "effective_temperature_pow4",
        "temperature_interpolation_term",
        "static_energy",
        "ground_temperature",
    )
    ABSOLUTE_TOLERANCE = 1.0e-16 if test_utils.wp_is_dp else 1.0e-7
    RELATIVE_TOLERANCE = 1.0e-14 if test_utils.wp_is_dp else 5.0e-6

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        surface_temperature: np.ndarray,
        old_temperature: np.ndarray,
        old_saturation_humidity: np.ndarray,
        saturation_humidity_slope: np.ndarray,
        heat_interpolation_factor_2m: np.ndarray,
        horizontal_start: int,
        horizontal_end: int,
        **kwargs: Any,
    ) -> dict:
        qsat_star, t_eff4, interp_fac_tsfc, s_star, t_srf = (
            np.zeros_like(surface_temperature) for _ in range(5)
        )
        for ic in range(horizontal_start, horizontal_end):
            t_star, t_radref = surface_temperature[ic], old_temperature[ic]
            qsat_star[ic] = old_saturation_humidity[ic] + saturation_humidity_slope[ic] * (
                t_star - t_radref
            )
            t_eff4[ic] = t_radref**3 * (4.0 * t_star - 3.0 * t_radref)
            interp_fac_tsfc[ic] = t_star * heat_interpolation_factor_2m[ic]
            s_star[ic] = t_star * constants.CVD
            t_srf[ic] = t_star
        return dict(
            saturation_humidity=qsat_star,
            effective_temperature_pow4=t_eff4,
            temperature_interpolation_term=interp_fac_tsfc,
            static_energy=s_star,
            ground_temperature=t_srf,
        )

    @stencil_tests.input_data_fixture
    def input_data(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid) -> dict:
        def random(low: float, high: float) -> np.ndarray:
            return random_array(data_alloc, grid.num_cells, low, high)

        inputs = dict(
            surface_temperature=random(240.0, 310.0),
            old_temperature=random(240.0, 310.0),
            old_saturation_humidity=random(1.0e-3, 2.0e-2),
            saturation_humidity_slope=random(1.0e-4, 1.0e-3),
            heat_interpolation_factor_2m=random(0.0, 1.0),
        )
        return dict(
            **{name: data_alloc.as_field(value, dims.CellDim) for name, value in inputs.items()},
            **{
                name: data_alloc.zero_field(dims.CellDim) for name in TestComputeLandBalance.OUTPUTS
            },
            horizontal_start=1,
            horizontal_end=grid.num_cells - 1,
        )


@pytest.mark.single_precision_ready
class TestComputeRadiativeTemperaturePow4(stencil_tests.StencilTest):
    PROGRAM = compute_radiative_temperature_pow4
    OUTPUTS = ("radiative_temperature_pow4",)
    ABSOLUTE_TOLERANCE = 0.0
    RELATIVE_TOLERANCE = 1.0e-14 if test_utils.wp_is_dp else 5.0e-6

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        surface_temperature: np.ndarray,
        horizontal_start: int,
        horizontal_end: int,
        **kwargs: Any,
    ) -> dict:
        t_rad4 = np.zeros_like(surface_temperature)
        for ic in range(horizontal_start, horizontal_end):
            t_rad4[ic] = surface_temperature[ic] ** 4
        return dict(radiative_temperature_pow4=t_rad4)

    @stencil_tests.input_data_fixture
    def input_data(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid) -> dict:
        def random(low: float, high: float) -> np.ndarray:
            return random_array(data_alloc, grid.num_cells, low, high)

        inputs = dict(surface_temperature=random(240.0, 310.0))
        return dict(
            **{name: data_alloc.as_field(value, dims.CellDim) for name, value in inputs.items()},
            **{
                name: data_alloc.zero_field(dims.CellDim)
                for name in TestComputeRadiativeTemperaturePow4.OUTPUTS
            },
            horizontal_start=1,
            horizontal_end=grid.num_cells - 1,
        )
