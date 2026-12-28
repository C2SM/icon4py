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

from icon4py.model.atmosphere.subgrid_scale_physics.jsbach.stencils.wet_fractions_stencils import (
    compute_lake_ice_snow_fraction,
    compute_vegetation_fractions,
)
from icon4py.model.common import constants, dimension as dims, type_alias as ta
from icon4py.model.common.grid import base
from icon4py.model.testing import stencil_tests, test_utils

from . import utils


_TOLERANCE = 1.0e-13 if test_utils.wp_is_dp else 1.0e-4


@pytest.mark.single_precision_ready
class TestComputeVegetationFractions(stencil_tests.StencilTest):
    PROGRAM = compute_vegetation_fractions
    OUTPUTS = (
        "snow_fraction",
        "ground_snow_fraction",
        "canopy_snow_fraction",
        "skin_water_fraction",
        "wet_fraction",
    )
    ABSOLUTE_TOLERANCE = 0.0
    RELATIVE_TOLERANCE = _TOLERANCE

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        ground_snow: np.ndarray,
        canopy_snow: np.ndarray,
        skin_water: np.ndarray,
        leaf_area_index: np.ndarray,
        max_vegetation_fraction: np.ndarray,
        orography_stddev: np.ndarray,
        surface_temperature: np.ndarray,
        surface_pressure: np.ndarray,
        air_specific_humidity: np.ndarray,
        heat_conductance: np.ndarray,
        max_skin_water: float,
        dtime: float,
        horizontal_start: int,
        horizontal_end: int,
        **kwargs: Any,
    ) -> dict:
        """`calc_wet_fractions_veg` without ponds."""
        eps, rhoh2o = constants.WP_EPS, 1000.0
        soil, can, skin = (np.zeros(grid.num_cells) for _ in range(3))
        for ic in range(horizontal_start, horizontal_end):
            skinres_max = (
                max_skin_water + max_skin_water * leaf_area_index[ic] * max_vegetation_fraction[ic]
            )
            if skinres_max > eps:
                can[ic] = min(1.0, canopy_snow[ic] / skinres_max)
                skin[ic] = min(1.0, skin_water[ic] / skinres_max)
            snow = ground_snow[ic]
            soil[ic] = (
                0.95
                * np.tanh(snow * 100.0)
                * np.sqrt(snow * 1000.0 / (snow * 1000.0 + 1.0e-12 + 0.15 * orography_stddev[ic]))
            )
            if soil[ic] < eps and can[ic] > eps:
                soil[ic] = can[ic]
            t, p = surface_temperature[ic], surface_pressure[ic]
            vapor_pressure = 610.78 * np.exp(17.269 * (t - 273.15) / (t - 35.86))
            qsat = (
                constants.RD_O_RV
                * vapor_pressure
                / (p - (1.0 - constants.RD_O_RV) * vapor_pressure)
            )
            evapo_pot = -1.0 * heat_conductance[ic] * (air_specific_humidity[ic] - qsat)
            if soil[ic] > 0.0:
                loss = soil[ic] * evapo_pot * dtime / (rhoh2o * (snow + canopy_snow[ic]))
                soil[ic] = soil[ic] / max(1.0, loss)
            if skin[ic] > 0.0:
                loss = (1.0 - soil[ic]) * evapo_pot * dtime / (rhoh2o * max(eps, skin_water[ic]))
                skin[ic] = skin[ic] / max(1.0, loss)
        return dict(
            snow_fraction=soil,
            ground_snow_fraction=soil,
            canopy_snow_fraction=can,
            skin_water_fraction=skin,
            wet_fraction=skin,
        )

    # Without a reservoir the capacity is exactly 0
    @stencil_tests.input_data_fixture(params=[2.0e-4, 0.0], ids=lambda x: f"max_skin_water={x}")
    def input_data(
        data_alloc: stencil_tests.DataAllocationWrapper,
        grid: base.Grid,
        request: pytest.FixtureRequest,
    ) -> dict:
        def random(low: float, high: float) -> Any:
            return data_alloc.random_field(dims.CellDim, low=low, high=high, dtype=ta.wpfloat)

        dry, humid = 0.001, 0.03
        water = utils.construct_cell_fields(
            data_alloc,
            grid,
            (
                "ground_snow",
                "canopy_snow",
                "skin_water",
                "heat_conductance",
                "air_specific_humidity",
                "leaf_area_index",
            ),
            [
                # Nothing to evaporate
                (0.0, 0.0, 0.0, 0.01, dry, 2.5),
                (0.0, 0.0, 0.0, 0.01, humid, 2.5),
                # Enough water or snow for the time step
                (0.05, 0.0, 0.0, 0.01, dry, 2.5),
                (0.05, 1.0e-4, 1.0e-4, 0.001, dry, 2.5),
                (0.0, 1.0e-4, 0.0, 0.001, dry, 2.5),
                # Fractions reduced by the evaporation
                (1.0e-4, 0.0, 0.0, 0.5, dry, 2.5),
                (1.0e-5, 1.0e-6, 1.0e-6, 0.5, dry, 2.5),
                (0.0, 1.0e-5, 1.0e-6, 0.5, dry, 2.5),
                (0.0, 0.0, 1.0e-5, 0.5, dry, 2.5),
                (0.0, 0.0, 1.0e-20, 0.01, dry, 2.5),
                # Dew
                (1.0e-5, 1.0e-5, 1.0e-5, 0.5, humid, 2.5),
                # Full reservoirs
                (0.0, 0.01, 0.01, 0.001, dry, 2.5),
                # Too little snow on the ground to count
                (1.0e-20, 1.0e-4, 0.0, 0.01, humid, 2.5),
                (1.0e-20, 0.0, 0.0, 0.01, humid, 2.5),
                # Exactly at the capacity and at the smallest fraction that counts, without leaves
                (0.0, 2.0e-4, 2.0e-4, 0.001, dry, 0.0),
                (0.0, 2.0e-4 * constants.WP_EPS, 2.0e-4 * constants.WP_EPS, 0.001, humid, 0.0),
            ],
        )
        return dict(
            **water,
            max_vegetation_fraction=random(0.0, 1.0),
            orography_stddev=random(0.0, 500.0),
            surface_temperature=random(260.0, 295.0),
            surface_pressure=random(6.0e4, 1.05e5),
            max_skin_water=ta.wpfloat(request.param),
            dtime=ta.wpfloat(150.0),
            snow_fraction=data_alloc.zero_field(dims.CellDim),
            ground_snow_fraction=data_alloc.zero_field(dims.CellDim),
            canopy_snow_fraction=data_alloc.zero_field(dims.CellDim),
            skin_water_fraction=data_alloc.zero_field(dims.CellDim),
            wet_fraction=data_alloc.zero_field(dims.CellDim),
            horizontal_start=1,
            horizontal_end=grid.num_cells - 1,
        )


@pytest.mark.single_precision_ready
class TestComputeLakeIceSnowFraction(stencil_tests.StencilTest):
    PROGRAM = compute_lake_ice_snow_fraction
    OUTPUTS = ("ice_snow_fraction",)
    ABSOLUTE_TOLERANCE = 0.0
    RELATIVE_TOLERANCE = _TOLERANCE

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        ice_snow: np.ndarray,
        horizontal_start: int,
        horizontal_end: int,
        **kwargs: Any,
    ) -> dict:
        fract_snow_lice = np.zeros(grid.num_cells)
        for ic in range(horizontal_start, horizontal_end):
            fract_snow_lice[ic] = np.tanh(ice_snow[ic] * 100.0)
        return dict(ice_snow_fraction=fract_snow_lice)

    @stencil_tests.input_data_fixture
    def input_data(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid) -> dict:
        return dict(
            **utils.construct_cell_fields(
                data_alloc, grid, ("ice_snow",), [(0.0,), (1.0e-5,), (0.002,), (0.01,), (0.5,)]
            ),
            ice_snow_fraction=data_alloc.zero_field(dims.CellDim),
            horizontal_start=1,
            horizontal_end=grid.num_cells - 1,
        )
