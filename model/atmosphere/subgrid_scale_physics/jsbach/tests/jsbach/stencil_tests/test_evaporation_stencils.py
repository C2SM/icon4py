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

from icon4py.model.atmosphere.subgrid_scale_physics.jsbach.stencils.evaporation_stencils import (
    compute_lake_evaporation,
    compute_land_evaporation,
    compute_transpiration,
)
from icon4py.model.common import dimension as dims
from icon4py.model.common.grid import base
from icon4py.model.testing import stencil_tests, test_utils

from .utils import fraction_array, qsat_ice, qsat_water, random_array


@pytest.mark.single_precision_ready
class TestComputeLandEvaporation(stencil_tests.StencilTest):
    PROGRAM = compute_land_evaporation
    OUTPUTS = (
        "evapotranspiration",
        "potential_evaporation",
    )
    ABSOLUTE_TOLERANCE = 1.0e-17 if test_utils.wp_is_dp else 1.0e-8
    RELATIVE_TOLERANCE = 1.0e-13 if test_utils.wp_is_dp else 1.0e-5

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        air_humidity: np.ndarray,
        saturation_humidity: np.ndarray,
        heat_conductance: np.ndarray,
        air_humidity_factor: np.ndarray,
        surface_humidity_factor: np.ndarray,
        horizontal_start: int,
        horizontal_end: int,
        **kwargs: Any,
    ) -> dict:
        evapotrans, evapopot = (np.zeros_like(air_humidity) for _ in range(2))
        for ic in range(horizontal_start, horizontal_end):
            q_air = air_humidity[ic]
            qsat_srf_eff = (
                surface_humidity_factor[ic] * saturation_humidity[ic]
                + (1.0 - air_humidity_factor[ic]) * q_air
            )
            evapotrans[ic] = heat_conductance[ic] * (q_air - qsat_srf_eff)
            evapopot[ic] = heat_conductance[ic] * (q_air - saturation_humidity[ic])
        return dict(evapotranspiration=evapotrans, potential_evaporation=evapopot)

    @stencil_tests.input_data_fixture
    def input_data(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid) -> dict:
        def random(low: float, high: float) -> np.ndarray:
            return random_array(data_alloc, grid.num_cells, low, high)

        inputs = dict(
            air_humidity=random(1.0e-3, 2.0e-2),
            saturation_humidity=random(1.0e-3, 2.0e-2),
            heat_conductance=random(1.0e-3, 5.0e-2),
            air_humidity_factor=fraction_array(data_alloc, grid.num_cells),
            surface_humidity_factor=fraction_array(data_alloc, grid.num_cells),
        )
        return dict(
            **{name: data_alloc.as_field(value, dims.CellDim) for name, value in inputs.items()},
            **{
                name: data_alloc.zero_field(dims.CellDim)
                for name in TestComputeLandEvaporation.OUTPUTS
            },
            horizontal_start=1,
            horizontal_end=grid.num_cells - 1,
        )


@pytest.mark.single_precision_ready
class TestComputeTranspiration(stencil_tests.StencilTest):
    PROGRAM = compute_transpiration
    OUTPUTS = ("transpiration",)
    ABSOLUTE_TOLERANCE = 0.0
    RELATIVE_TOLERANCE = 1.0e-15 if test_utils.wp_is_dp else 1.0e-6

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        potential_evaporation: np.ndarray,
        transpiration_humidity_factor: np.ndarray,
        horizontal_start: int,
        horizontal_end: int,
        **kwargs: Any,
    ) -> dict:
        transpiration = np.zeros_like(potential_evaporation)
        for ic in range(horizontal_start, horizontal_end):
            transpiration[ic] = transpiration_humidity_factor[ic] * potential_evaporation[ic]
        return dict(transpiration=transpiration)

    @stencil_tests.input_data_fixture
    def input_data(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid) -> dict:
        def random(low: float, high: float) -> np.ndarray:
            return random_array(data_alloc, grid.num_cells, low, high)

        inputs = dict(
            potential_evaporation=random(-1.0e-3, 1.0e-4),
            transpiration_humidity_factor=fraction_array(data_alloc, grid.num_cells),
        )
        return dict(
            **{name: data_alloc.as_field(value, dims.CellDim) for name, value in inputs.items()},
            **{
                name: data_alloc.zero_field(dims.CellDim)
                for name in TestComputeTranspiration.OUTPUTS
            },
            horizontal_start=1,
            horizontal_end=grid.num_cells - 1,
        )


@pytest.mark.single_precision_ready
class TestComputeLakeEvaporation(stencil_tests.StencilTest):
    PROGRAM = compute_lake_evaporation
    OUTPUTS = (
        "water_evaporation",
        "ice_evaporation",
        "evapotranspiration",
        "potential_evaporation",
    )
    ABSOLUTE_TOLERANCE = 1.0e-17 if test_utils.wp_is_dp else 1.0e-8
    RELATIVE_TOLERANCE = 1.0e-13 if test_utils.wp_is_dp else 1.0e-5

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        air_humidity: np.ndarray,
        water_saturation_humidity: np.ndarray,
        ice_saturation_humidity: np.ndarray,
        heat_conductance: np.ndarray,
        ice_fraction: np.ndarray,
        horizontal_start: int,
        horizontal_end: int,
        **kwargs: Any,
    ) -> dict:
        evapo_wtr, evapo_ice, evapopot = (np.zeros_like(air_humidity) for _ in range(3))
        for ic in range(horizontal_start, horizontal_end):
            evapo_wtr[ic] = heat_conductance[ic] * (
                air_humidity[ic] - water_saturation_humidity[ic]
            )
            evapo_ice[ic] = heat_conductance[ic] * (air_humidity[ic] - ice_saturation_humidity[ic])
            evapopot[ic] = (1.0 - ice_fraction[ic]) * evapo_wtr[ic] + ice_fraction[ic] * evapo_ice[
                ic
            ]
        return dict(
            water_evaporation=evapo_wtr,
            ice_evaporation=evapo_ice,
            evapotranspiration=evapopot,
            potential_evaporation=evapopot,
        )

    @stencil_tests.input_data_fixture
    def input_data(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid) -> dict:
        def random(low: float, high: float) -> np.ndarray:
            return random_array(data_alloc, grid.num_cells, low, high)

        inputs = dict(
            air_humidity=random(1.0e-3, 2.0e-2),
            water_saturation_humidity=random(1.0e-3, 2.0e-2),
            ice_saturation_humidity=random(1.0e-3, 4.0e-3),
            heat_conductance=random(1.0e-3, 5.0e-2),
            ice_fraction=fraction_array(data_alloc, grid.num_cells),
        )
        return dict(
            **{name: data_alloc.as_field(value, dims.CellDim) for name, value in inputs.items()},
            **{
                name: data_alloc.zero_field(dims.CellDim)
                for name in TestComputeLakeEvaporation.OUTPUTS
            },
            horizontal_start=1,
            horizontal_end=grid.num_cells - 1,
        )
