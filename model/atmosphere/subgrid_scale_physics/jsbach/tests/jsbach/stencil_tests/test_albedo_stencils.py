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

from icon4py.model.atmosphere.subgrid_scale_physics.jsbach.stencils.albedo_stencils import (
    compute_glacier_albedo,
    compute_lake_albedo,
    compute_vegetation_albedo,
)
from icon4py.model.common import constants, dimension as dims, type_alias as ta
from icon4py.model.common.grid import base
from icon4py.model.testing import stencil_tests


_TMELT = constants.MELTING_TEMPERATURE
_MIN_RADIATION = 1.0e-9


def _albedo_in_temperature_range(
    temperature: float, alb_min: float, alb_max: float, temperature_range: float
) -> float:
    if temperature >= _TMELT:
        return alb_min
    if temperature < _TMELT - temperature_range:
        return alb_max
    return alb_min + (_TMELT - temperature) * (alb_max - alb_min) / temperature_range


def _random(data_alloc: stencil_tests.DataAllocationWrapper, low: float, high: float) -> Any:
    return data_alloc.random_field(dims.CellDim, low=low, high=high, dtype=ta.wpfloat)


def _random_with_values(
    data_alloc: stencil_tests.DataAllocationWrapper,
    grid: base.Grid,
    low: float,
    high: float,
    *values: float,
) -> Any:
    """Random values, every third cell with one of `values`, e.g. the thresholds."""
    data = data_alloc.rng.uniform(low, high, grid.num_cells)
    data[::3] = np.resize(values, data[::3].size)
    return data_alloc.as_field(data.astype(ta.wpfloat), dims.CellDim)


def _sunlight(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid) -> dict:
    visible = data_alloc.rng.uniform(0.0, 500.0, grid.num_cells)
    near_infrared = data_alloc.rng.uniform(0.0, 500.0, grid.num_cells)
    # Exactly at the threshold, which counts as dark
    visible[2::4] = _MIN_RADIATION
    near_infrared[2::4] = 0.0
    return dict(
        visible_down=data_alloc.as_field(visible.astype(ta.wpfloat), dims.CellDim),
        near_infrared_down=data_alloc.as_field(near_infrared.astype(ta.wpfloat), dims.CellDim),
    )


@pytest.mark.single_precision_ready
class TestComputeGlacierAlbedo(stencil_tests.StencilTest):
    PROGRAM = compute_glacier_albedo
    OUTPUTS = ("new_visible_albedo", "new_near_infrared_albedo")

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        surface_temperature: np.ndarray,
        visible_down: np.ndarray,
        near_infrared_down: np.ndarray,
        visible_albedo: np.ndarray,
        near_infrared_albedo: np.ndarray,
        is_albedo_step: bool,
        new_visible_albedo: np.ndarray,
        horizontal_start: int,
        horizontal_end: int,
        **kwargs: Any,
    ) -> dict:
        alb_vis, alb_nir = np.zeros_like(new_visible_albedo), np.zeros_like(new_visible_albedo)
        for ic in range(horizontal_start, horizontal_end):
            alb_vis[ic], alb_nir[ic] = visible_albedo[ic], near_infrared_albedo[ic]
            l_day = visible_down[ic] + near_infrared_down[ic] > _MIN_RADIATION
            if is_albedo_step and l_day:
                t = surface_temperature[ic]
                alb_vis[ic] = _albedo_in_temperature_range(t, 0.76, 0.89, 5.0)
                alb_nir[ic] = _albedo_in_temperature_range(t, 0.34, 0.72, 5.0)
        return dict(new_visible_albedo=alb_vis, new_near_infrared_albedo=alb_nir)

    @stencil_tests.input_data_fixture(params=[True, False])
    def input_data(
        data_alloc: stencil_tests.DataAllocationWrapper,
        grid: base.Grid,
        request: pytest.FixtureRequest,
    ) -> dict:
        return dict(
            surface_temperature=_random_with_values(
                data_alloc, grid, _TMELT - 8.0, _TMELT + 3.0, _TMELT, _TMELT - 5.0
            ),
            **_sunlight(data_alloc, grid),
            visible_albedo=_random(data_alloc, 0.1, 0.9),
            near_infrared_albedo=_random(data_alloc, 0.1, 0.9),
            is_albedo_step=request.param,
            new_visible_albedo=data_alloc.zero_field(dims.CellDim),
            new_near_infrared_albedo=data_alloc.zero_field(dims.CellDim),
            horizontal_start=1,
            horizontal_end=grid.num_cells - 1,
        )


@pytest.mark.single_precision_ready
class TestComputeVegetationAlbedo(stencil_tests.StencilTest):
    PROGRAM = compute_vegetation_albedo
    OUTPUTS = ("new_visible_albedo", "new_near_infrared_albedo")

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        surface_temperature: np.ndarray,
        background_albedo: np.ndarray,
        forest_fraction: np.ndarray,
        leaf_area_index: np.ndarray,
        ground_snow_fraction: np.ndarray,
        canopy_snow_fraction: np.ndarray,
        visible_albedo: np.ndarray,
        near_infrared_albedo: np.ndarray,
        is_albedo_step: bool,
        horizontal_start: int,
        horizontal_end: int,
        **kwargs: Any,
    ) -> dict:
        alb_vis, alb_nir = np.zeros_like(visible_albedo), np.zeros_like(visible_albedo)
        for ic in range(horizontal_start, horizontal_end):
            alb_vis[ic], alb_nir[ic] = visible_albedo[ic], near_infrared_albedo[ic]
            if not is_albedo_step:
                continue
            background = background_albedo[ic]
            snow_ground = _albedo_in_temperature_range(surface_temperature[ic], 0.4, 0.8, 5.0)
            f_ground, f_canopy = ground_snow_fraction[ic], canopy_snow_fraction[ic]
            ground = f_ground * snow_ground + (1.0 - f_ground) * background
            canopy = f_canopy * 0.2 + (1.0 - f_canopy) * background
            sky_view = np.exp(-1.0 * max(leaf_area_index[ic], 2.0))
            forest_view = forest_fraction[ic] * (1.0 - sky_view)
            albedo = max(background, (1.0 - forest_view) * ground + forest_view * canopy)
            alb_vis[ic] = alb_nir[ic] = albedo
        return dict(new_visible_albedo=alb_vis, new_near_infrared_albedo=alb_nir)

    @stencil_tests.input_data_fixture(params=[True, False])
    def input_data(
        data_alloc: stencil_tests.DataAllocationWrapper,
        grid: base.Grid,
        request: pytest.FixtureRequest,
    ) -> dict:
        return dict(
            surface_temperature=_random_with_values(
                data_alloc, grid, _TMELT - 8.0, _TMELT + 3.0, _TMELT, _TMELT - 5.0
            ),
            # On both sides of the canopy snow albedo
            background_albedo=_random(data_alloc, 0.1, 0.4),
            forest_fraction=_random_with_values(data_alloc, grid, 0.0, 1.0, 0.0, 1.0),
            leaf_area_index=_random_with_values(data_alloc, grid, 0.0, 6.0, 0.0, 2.0),
            ground_snow_fraction=_random_with_values(data_alloc, grid, 0.0, 1.0, 0.0, 1.0),
            canopy_snow_fraction=_random_with_values(data_alloc, grid, 0.0, 1.0, 1.0, 0.0),
            visible_albedo=_random(data_alloc, 0.1, 0.9),
            near_infrared_albedo=_random(data_alloc, 0.1, 0.9),
            is_albedo_step=request.param,
            new_visible_albedo=data_alloc.zero_field(dims.CellDim),
            new_near_infrared_albedo=data_alloc.zero_field(dims.CellDim),
            horizontal_start=1,
            horizontal_end=grid.num_cells - 1,
        )


@pytest.mark.single_precision_ready
class TestComputeLakeAlbedo(stencil_tests.StencilTest):
    PROGRAM = compute_lake_albedo
    OUTPUTS = ("new_ice_albedo", "new_albedo")

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        ice_temperature: np.ndarray,
        ice_snow: np.ndarray,
        ice_fraction: np.ndarray,
        visible_down: np.ndarray,
        near_infrared_down: np.ndarray,
        ice_albedo: np.ndarray,
        albedo: np.ndarray,
        water_albedo: float,
        is_albedo_step: bool,
        horizontal_start: int,
        horizontal_end: int,
        **kwargs: Any,
    ) -> dict:
        albedo_lice, alb_vis = np.zeros_like(albedo), np.zeros_like(albedo)
        for ic in range(horizontal_start, horizontal_end):
            albedo_lice[ic], alb_vis[ic] = ice_albedo[ic], albedo[ic]
            l_day = visible_down[ic] + near_infrared_down[ic] > _MIN_RADIATION
            if is_albedo_step and l_day:
                alb_min, alb_max = (0.65, 0.80) if ice_snow[ic] > ta.wpfloat(0.01) else (0.60, 0.75)
                albedo_lice[ic] = _albedo_in_temperature_range(
                    ice_temperature[ic], alb_min, alb_max, 1.0
                )
                f_ice = ice_fraction[ic]
                alb_vis[ic] = (1.0 - f_ice) * water_albedo + f_ice * albedo_lice[ic]
        return dict(new_ice_albedo=albedo_lice, new_albedo=alb_vis)

    @stencil_tests.input_data_fixture(params=[True, False])
    def input_data(
        data_alloc: stencil_tests.DataAllocationWrapper,
        grid: base.Grid,
        request: pytest.FixtureRequest,
    ) -> dict:
        return dict(
            ice_temperature=_random_with_values(
                data_alloc, grid, _TMELT - 2.0, _TMELT + 1.0, _TMELT, _TMELT - 1.0
            ),
            ice_snow=_random_with_values(data_alloc, grid, 0.0, 0.02, 0.0, 0.01),
            ice_fraction=_random_with_values(data_alloc, grid, 0.0, 1.0, 1.0, 0.0),
            **_sunlight(data_alloc, grid),
            ice_albedo=_random(data_alloc, 0.1, 0.9),
            albedo=_random(data_alloc, 0.1, 0.9),
            water_albedo=ta.wpfloat(0.07),
            is_albedo_step=request.param,
            new_ice_albedo=data_alloc.zero_field(dims.CellDim),
            new_albedo=data_alloc.zero_field(dims.CellDim),
            horizontal_start=1,
            horizontal_end=grid.num_cells - 1,
        )
