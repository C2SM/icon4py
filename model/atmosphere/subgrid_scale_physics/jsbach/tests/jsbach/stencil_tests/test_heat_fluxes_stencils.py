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

from icon4py.model.atmosphere.subgrid_scale_physics.jsbach.stencils.heat_fluxes_stencils import (
    compute_lake_heat_fluxes,
    compute_land_heat_fluxes,
)
from icon4py.model.common import constants, dimension as dims, type_alias as ta
from icon4py.model.common.grid import base
from icon4py.model.testing import stencil_tests, test_utils

from .utils import fraction_array, qsat_ice, qsat_water, random_array


@pytest.mark.single_precision_ready
class TestComputeLandHeatFluxes(stencil_tests.StencilTest):
    PROGRAM = compute_land_heat_fluxes
    OUTPUTS = (
        "latent_heat_flux",
        "sensible_heat_flux",
    )
    ABSOLUTE_TOLERANCE = 1.0e-10 if test_utils.wp_is_dp else 5.0e-2
    RELATIVE_TOLERANCE = 1.0e-13 if test_utils.wp_is_dp else 1.0e-5

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        air_temperature: np.ndarray,
        static_energy: np.ndarray,
        heat_conductance: np.ndarray,
        evapotranspiration: np.ndarray,
        potential_evaporation: np.ndarray,
        snow_fraction: np.ndarray,
        horizontal_start: int,
        horizontal_end: int,
        **kwargs: Any,
    ) -> dict:
        alv = constants.LATENT_HEAT_FOR_VAPORISATION
        als = constants.LATENT_HEAT_FOR_SUBLIMATION
        latent_hflx, sensible_hflx = (np.zeros_like(air_temperature) for _ in range(2))
        for ic in range(horizontal_start, horizontal_end):
            s_air = constants.CVD * air_temperature[ic]
            sensible_hflx[ic] = heat_conductance[ic] * (s_air - static_energy[ic])
            latent_hflx[ic] = (
                alv * evapotranspiration[ic]
                + (als - alv) * snow_fraction[ic] * potential_evaporation[ic]
            )
        return dict(latent_heat_flux=latent_hflx, sensible_heat_flux=sensible_hflx)

    @stencil_tests.input_data_fixture
    def input_data(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid) -> dict:
        def random(low: float, high: float) -> np.ndarray:
            return random_array(data_alloc, grid.num_cells, low, high)

        inputs = dict(
            air_temperature=random(240.0, 310.0),
            static_energy=random(1.7e5, 2.2e5),
            heat_conductance=random(1.0e-3, 5.0e-2),
            evapotranspiration=random(-3.0e-4, 1.0e-4),
            potential_evaporation=random(-1.0e-3, 1.0e-4),
            snow_fraction=fraction_array(data_alloc, grid.num_cells),
        )
        return dict(
            **{name: data_alloc.as_field(value, dims.CellDim) for name, value in inputs.items()},
            **{
                name: data_alloc.zero_field(dims.CellDim)
                for name in TestComputeLandHeatFluxes.OUTPUTS
            },
            horizontal_start=1,
            horizontal_end=grid.num_cells - 1,
        )


@pytest.mark.single_precision_ready
class TestComputeLakeHeatFluxes(stencil_tests.StencilTest):
    PROGRAM = compute_lake_heat_fluxes
    OUTPUTS = (
        "water_latent_heat_flux",
        "ice_latent_heat_flux",
        "latent_heat_flux",
        "water_sensible_heat_flux",
        "ice_sensible_heat_flux",
        "sensible_heat_flux",
    )
    ABSOLUTE_TOLERANCE = 1.0e-10 if test_utils.wp_is_dp else 5.0e-2
    RELATIVE_TOLERANCE = 1.0e-13 if test_utils.wp_is_dp else 1.0e-5

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        air_temperature: np.ndarray,
        water_static_energy: np.ndarray,
        ice_static_energy: np.ndarray,
        heat_conductance: np.ndarray,
        water_evaporation: np.ndarray,
        ice_evaporation: np.ndarray,
        ice_fraction: np.ndarray,
        horizontal_start: int,
        horizontal_end: int,
        **kwargs: Any,
    ) -> dict:
        out = {name: np.zeros_like(air_temperature) for name in TestComputeLakeHeatFluxes.OUTPUTS}
        for ic in range(horizontal_start, horizontal_end):
            fi = ice_fraction[ic]
            s_air = constants.CVD * air_temperature[ic]
            sensible_wtr = heat_conductance[ic] * (s_air - water_static_energy[ic])
            sensible_ice = heat_conductance[ic] * (s_air - ice_static_energy[ic])
            latent_wtr = constants.LATENT_HEAT_FOR_VAPORISATION * water_evaporation[ic]
            latent_ice = constants.LATENT_HEAT_FOR_SUBLIMATION * ice_evaporation[ic]
            out["water_latent_heat_flux"][ic] = latent_wtr
            out["ice_latent_heat_flux"][ic] = latent_ice
            out["latent_heat_flux"][ic] = (1.0 - fi) * latent_wtr + fi * latent_ice
            out["water_sensible_heat_flux"][ic] = sensible_wtr
            out["ice_sensible_heat_flux"][ic] = sensible_ice
            out["sensible_heat_flux"][ic] = (1.0 - fi) * sensible_wtr + fi * sensible_ice
        return out

    @stencil_tests.input_data_fixture
    def input_data(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid) -> dict:
        def random(low: float, high: float) -> np.ndarray:
            return random_array(data_alloc, grid.num_cells, low, high)

        inputs = dict(
            air_temperature=random(240.0, 310.0),
            water_static_energy=random(1.95e5, 2.2e5),
            ice_static_energy=random(1.7e5, 1.95e5),
            heat_conductance=random(1.0e-3, 5.0e-2),
            water_evaporation=random(-3.0e-4, 1.0e-4),
            ice_evaporation=random(-3.0e-4, 1.0e-4),
            ice_fraction=fraction_array(data_alloc, grid.num_cells),
        )
        return dict(
            **{name: data_alloc.as_field(value, dims.CellDim) for name, value in inputs.items()},
            **{
                name: data_alloc.zero_field(dims.CellDim)
                for name in TestComputeLakeHeatFluxes.OUTPUTS
            },
            horizontal_start=1,
            horizontal_end=grid.num_cells - 1,
        )
