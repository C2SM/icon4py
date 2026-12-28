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

from icon4py.model.atmosphere.subgrid_scale_physics.jsbach.stencils.soil_hydrology_stencils import (
    compute_hydraulic_properties,
    compute_layer_drainage,
    compute_root_depth,
    compute_runoff_and_drainage,
    compute_vertical_transport,
    compute_water_capacities,
    correct_transported_water,
    distribute_transpiration_over_roots,
    evaporate_deficit_from_top_layer,
    limit_evaporation_to_top_layer,
    limit_water_to_saturation,
    remove_deficit_from_all_layers,
    transpire_deficit_from_other_layers,
)
from icon4py.model.common import dimension as dims, type_alias as ta
from icon4py.model.common.grid import base
from icon4py.model.testing import stencil_tests, test_utils


_RHOH2O = 1000.0
_RHOI = 917.0
_DRAIN_MIN = 0.001 / (3600.0 * 1000.0)
_DRAIN_MAX = 0.1 / (3600.0 * 1000.0)
_DRAIN_EXP = 1.5
_DTIME = 150.0
_WILTING = 0.35


def _soil(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid) -> dict:
    """Soils with bedrock at different layers and sealed cells, which have no roots."""
    rng = data_alloc.rng
    shape = (grid.num_cells, grid.num_levels)
    cells, layers = np.indices(shape)
    thickness = rng.uniform(0.05, 2.0, shape)
    thickness[layers >= 3 + cells % (grid.num_levels - 2)] = 0.0
    roots = thickness * rng.uniform(0.3, 1.0, shape)
    roots[:, 0] = thickness[:, 0]
    roots[layers >= 2 + cells % 2] = 0.0
    roots[4::5] = 0.0
    porosity = rng.uniform(0.35, 0.5, shape)
    return dict(
        soil_layer_thickness=thickness,
        root_layer_thickness=roots,
        porosity=porosity,
        field_capacity=porosity * rng.uniform(0.5, 0.9, shape),
        residual_water=porosity * rng.uniform(0.04, 0.2, shape),
    )


def _as_fields(data_alloc: stencil_tests.DataAllocationWrapper, **values: np.ndarray) -> dict:
    return {
        name: data_alloc.as_field(
            value.astype(ta.wpfloat),
            *((dims.CellDim,) if value.ndim == 1 else (dims.CellDim, dims.KDim)),
        )
        for name, value in values.items()
    }


def _column_outputs(data_alloc: stencil_tests.DataAllocationWrapper, *names: str) -> dict:
    return {name: data_alloc.zero_field(dims.CellDim, dims.KDim) for name in names}


def _cell_outputs(data_alloc: stencil_tests.DataAllocationWrapper, *names: str) -> dict:
    return {name: data_alloc.zero_field(dims.CellDim) for name in names}


def _horizontal_domain(grid: base.Grid) -> dict:
    return dict(horizontal_start=1, horizontal_end=grid.num_cells - 1)


def _domain(grid: base.Grid) -> dict:
    # The sums need the full column
    return dict(**_horizontal_domain(grid), vertical_start=0, vertical_end=grid.num_levels)


@pytest.mark.single_precision_ready
class TestComputeRootDepth(stencil_tests.StencilTest):
    PROGRAM = compute_root_depth
    OUTPUTS = ("root_depth",)
    ABSOLUTE_TOLERANCE = 0.0
    RELATIVE_TOLERANCE = 1.0e-14 if test_utils.wp_is_dp else 1.0e-6

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        root_layer_thickness: np.ndarray,
        horizontal_start: int,
        horizontal_end: int,
        **kwargs: Any,
    ) -> dict:
        root_depth = np.zeros_like(root_layer_thickness)
        for ic in range(horizontal_start, horizontal_end):
            root_depth[ic] = np.cumsum(root_layer_thickness[ic])
        return dict(root_depth=root_depth)

    @stencil_tests.input_data_fixture
    def input_data(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid) -> dict:
        return dict(
            **_as_fields(
                data_alloc, root_layer_thickness=_soil(data_alloc, grid)["root_layer_thickness"]
            ),
            **_column_outputs(data_alloc, "root_depth"),
            **_domain(grid),
        )


@pytest.mark.single_precision_ready
class TestComputeWaterCapacities(stencil_tests.StencilTest):
    PROGRAM = compute_water_capacities
    OUTPUTS = ("layer_saturation", "layer_field_capacity", "immobile_water")
    ABSOLUTE_TOLERANCE = 1.0e-15 if test_utils.wp_is_dp else 1.0e-6
    RELATIVE_TOLERANCE = 1.0e-14 if test_utils.wp_is_dp else 1.0e-5

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        soil_layer_thickness: np.ndarray,
        porosity: np.ndarray,
        field_capacity: np.ndarray,
        residual_water: np.ndarray,
        soil_water: np.ndarray,
        soil_ice: np.ndarray,
        max_supercooled_water: np.ndarray,
        horizontal_start: int,
        horizontal_end: int,
        **kwargs: Any,
    ) -> dict:
        wsat, fcap, immobile = (np.zeros_like(soil_water) for _ in range(3))
        for ic in range(horizontal_start, horizontal_end):
            for jk in range(grid.num_levels):
                wres = 0.0
                wsat[ic, jk] = max(
                    porosity[ic, jk] * soil_layer_thickness[ic, jk] - soil_ice[ic, jk], 0.0
                )
                if porosity[ic, jk] > 0.0:
                    fcap[ic, jk] = wsat[ic, jk] * (field_capacity[ic, jk] / porosity[ic, jk])
                    wres = wsat[ic, jk] * (residual_water[ic, jk] / porosity[ic, jk])
                immobile[ic, jk] = min(soil_water[ic, jk], max(max_supercooled_water[ic, jk], wres))
        return dict(layer_saturation=wsat, layer_field_capacity=fcap, immobile_water=immobile)

    @stencil_tests.input_data_fixture
    def input_data(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid) -> dict:
        rng = data_alloc.rng
        soil = _soil(data_alloc, grid)
        del soil["root_layer_thickness"]
        soil["porosity"][::3, 1] = 0.0
        pores = soil["porosity"] * soil["soil_layer_thickness"]
        # Up to more ice than pore space
        ice = pores * rng.uniform(-0.5, 1.2, pores.shape).clip(min=0.0)
        return dict(
            **_as_fields(
                data_alloc,
                **soil,
                soil_water=pores * rng.uniform(0.0, 0.5, pores.shape),
                soil_ice=ice,
                max_supercooled_water=pores * rng.uniform(-0.3, 0.3, pores.shape).clip(min=0.0),
            ),
            **_column_outputs(
                data_alloc, "layer_saturation", "layer_field_capacity", "immobile_water"
            ),
            **_domain(grid),
        )


@pytest.mark.single_precision_ready
class TestLimitEvaporationToTopLayer(stencil_tests.StencilTest):
    PROGRAM = limit_evaporation_to_top_layer
    OUTPUTS = ("evaporation", "evaporation_deficit", "transpiration_per_step")
    ABSOLUTE_TOLERANCE = 1.0e-18 if test_utils.wp_is_dp else 1.0e-9
    RELATIVE_TOLERANCE = 1.0e-14 if test_utils.wp_is_dp else 1.0e-5

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        soil_evapotranspiration: np.ndarray,
        transpiration: np.ndarray,
        top_layer_water: np.ndarray,
        dtime: float,
        horizontal_start: int,
        horizontal_end: int,
        **kwargs: Any,
    ) -> dict:
        evapo, deficit, transp = (np.zeros_like(transpiration) for _ in range(3))
        for ic in range(horizontal_start, horizontal_end):
            evapo_soil_in_m = (
                min(0.0, soil_evapotranspiration[ic] - transpiration[ic]) * dtime / _RHOH2O
            )
            transp[ic] = min(0.0, transpiration[ic]) * dtime / _RHOH2O
            if evapo_soil_in_m < 0.0:
                water = top_layer_water[ic] + evapo_soil_in_m
                if water < 0.0:
                    deficit[ic] = water
                evapo[ic] = evapo_soil_in_m - deficit[ic]
        return dict(evaporation=evapo, evaporation_deficit=deficit, transpiration_per_step=transp)

    @stencil_tests.input_data_fixture
    def input_data(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid) -> dict:
        rng = data_alloc.rng
        # Also dew and no flux at all
        transpiration = rng.uniform(-3.0e-4, 1.0e-4, grid.num_cells)
        transpiration[::4] = 0.0
        evaporation = rng.uniform(-3.0e-4, 1.0e-4, grid.num_cells)
        evaporation[::5] = 0.0
        water = rng.uniform(0.0, 5.0e-5, grid.num_cells)
        water[::3] = 0.0
        return dict(
            **_as_fields(
                data_alloc,
                soil_evapotranspiration=evaporation + transpiration,
                transpiration=transpiration,
                top_layer_water=water,
            ),
            dtime=ta.wpfloat(_DTIME),
            **_cell_outputs(
                data_alloc, "evaporation", "evaporation_deficit", "transpiration_per_step"
            ),
            **_horizontal_domain(grid),
        )


@pytest.mark.single_precision_ready
class TestDistributeTranspirationOverRoots(stencil_tests.StencilTest):
    PROGRAM = distribute_transpiration_over_roots
    OUTPUTS = (
        "layer_transpiration",
        "layer_deficit",
        "remaining_water",
        "transpiration_deficit",
    )
    ABSOLUTE_TOLERANCE = 1.0e-16 if test_utils.wp_is_dp else 1.0e-7
    RELATIVE_TOLERANCE = 1.0e-14 if test_utils.wp_is_dp else 1.0e-5

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        soil_water: np.ndarray,
        layer_field_capacity: np.ndarray,
        soil_layer_thickness: np.ndarray,
        root_layer_thickness: np.ndarray,
        root_depth: np.ndarray,
        evaporation: np.ndarray,
        evaporation_deficit: np.ndarray,
        transpiration: np.ndarray,
        wilting_soil_water_fraction: float,
        horizontal_start: int,
        horizontal_end: int,
        **kwargs: Any,
    ) -> dict:
        transp_sl, deficit_sl, water_sl, deficit_sum = (np.zeros_like(soil_water) for _ in range(4))
        for ic in range(horizontal_start, horizontal_end):
            deficit_trans = 0.0
            if root_depth[ic] <= 0.0 and transpiration[ic] < 0.0:
                deficit_trans = transpiration[ic]
            for jk in range(grid.num_levels):
                water = soil_water[ic, jk]
                if jk == 0:
                    water = 0.0 if evaporation_deficit[ic] < 0.0 else water + evaporation[ic]
                droot = root_layer_thickness[ic, jk]
                if root_depth[ic] > 0.0 and transpiration[ic] < 0.0:
                    transp = transpiration[ic] * droot / root_depth[ic]
                    if droot > 0.0:
                        rootfract = droot / soil_layer_thickness[ic, jk]
                        fixed = (
                            layer_field_capacity[ic, jk] * wilting_soil_water_fraction * rootfract
                        )
                        if water * rootfract >= fixed:
                            remaining = water * rootfract + transp
                            if remaining < fixed:
                                deficit = remaining - fixed
                                water = fixed + water * (1.0 - rootfract)
                            else:
                                deficit = 0.0
                                water = remaining + water * (1.0 - rootfract)
                        else:
                            deficit = transp
                        deficit_sl[ic, jk] = deficit
                        transp -= deficit
                        deficit_trans += deficit
                    transp_sl[ic, jk] = transp
                water_sl[ic, jk] = water
                deficit_sum[ic, jk] = deficit_trans
        return dict(
            layer_transpiration=transp_sl,
            layer_deficit=deficit_sl,
            remaining_water=water_sl,
            transpiration_deficit=deficit_sum,
        )

    @stencil_tests.input_data_fixture
    def input_data(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid) -> dict:
        rng = data_alloc.rng
        soil = _soil(data_alloc, grid)
        thickness, roots = soil["soil_layer_thickness"], soil["root_layer_thickness"]
        capacity = soil["field_capacity"] * thickness
        transpiration = rng.uniform(-2.0e-2, -1.0e-3, grid.num_cells)
        transpiration[3::7] = 0.0
        # From below the wilting point to more than the demand above it
        water = capacity * _WILTING + rng.uniform(-1.0e-2, 2.0e-2, thickness.shape)
        water = np.maximum(water, 0.0) * (thickness > 0.0)
        # Layers full of roots exactly at the wilting point, in both precisions
        capacity[::3, 1] = 0.0
        water[::3, 1] = 0.0
        evaporation = rng.uniform(-1.0e-3, 0.0, grid.num_cells)
        evaporation_deficit = np.where(np.arange(grid.num_cells) % 4 == 0, -1.0e-4, 0.0)
        evaporation[::4] = -water[::4, 0]
        return dict(
            **_as_fields(
                data_alloc,
                soil_water=water,
                layer_field_capacity=capacity,
                soil_layer_thickness=thickness,
                root_layer_thickness=roots,
                root_depth=roots.sum(axis=1),
                evaporation=evaporation,
                evaporation_deficit=evaporation_deficit,
                transpiration=transpiration,
            ),
            wilting_soil_water_fraction=ta.wpfloat(_WILTING),
            **_column_outputs(
                data_alloc,
                "layer_transpiration",
                "layer_deficit",
                "remaining_water",
                "transpiration_deficit",
            ),
            **_domain(grid),
        )


@pytest.mark.single_precision_ready
class TestTranspireDeficitFromOtherLayers(stencil_tests.StencilTest):
    PROGRAM = transpire_deficit_from_other_layers
    OUTPUTS = ("remaining_deficit", "new_layer_transpiration")
    ABSOLUTE_TOLERANCE = 1.0e-15 if test_utils.wp_is_dp else 1.0e-6
    RELATIVE_TOLERANCE = 1.0e-14 if test_utils.wp_is_dp else 1.0e-5

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        layer_transpiration: np.ndarray,
        transpiration_deficit: np.ndarray,
        remaining_water: np.ndarray,
        layer_field_capacity: np.ndarray,
        wilting_soil_water_fraction: float,
        horizontal_start: int,
        horizontal_end: int,
        **kwargs: Any,
    ) -> dict:
        deficit_sl, transp_sl = np.zeros_like(remaining_water), np.zeros_like(remaining_water)
        for ic in range(horizontal_start, horizontal_end):
            deficit_trans = transpiration_deficit[ic]
            for jk in range(grid.num_levels):
                transp_sl[ic, jk] = layer_transpiration[ic, jk]
                fixed = layer_field_capacity[ic, jk] * wilting_soil_water_fraction
                water = remaining_water[ic, jk]
                if deficit_trans < 0.0 and water > fixed:
                    remaining = water - max(water + deficit_trans, fixed)
                    deficit_trans += remaining
                    transp_sl[ic, jk] -= remaining
                deficit_sl[ic, jk] = deficit_trans
        return dict(remaining_deficit=deficit_sl, new_layer_transpiration=transp_sl)

    @stencil_tests.input_data_fixture
    def input_data(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid) -> dict:
        rng = data_alloc.rng
        shape = (grid.num_cells, grid.num_levels)
        capacity = rng.uniform(0.0, 0.5, shape)
        water = np.maximum(capacity * _WILTING + rng.uniform(-1.0e-2, 1.0e-2, shape), 0.0)
        capacity[::3, 0] = 0.0
        water[::3, 0] = 0.0
        # Columns without enough water
        water[4::5] = 0.0
        deficit = rng.uniform(-3.0e-2, 0.0, grid.num_cells)
        deficit[::4] = 0.0
        return dict(
            **_as_fields(
                data_alloc,
                layer_transpiration=rng.uniform(-1.0e-3, 0.0, shape),
                transpiration_deficit=deficit,
                remaining_water=water,
                layer_field_capacity=capacity,
            ),
            wilting_soil_water_fraction=ta.wpfloat(_WILTING),
            **_column_outputs(data_alloc, "remaining_deficit", "new_layer_transpiration"),
            **_domain(grid),
        )


@pytest.mark.single_precision_ready
class TestComputeHydraulicProperties(stencil_tests.StencilTest):
    PROGRAM = compute_hydraulic_properties
    OUTPUTS = ("conductivity", "diffusivity", "ice_impedance")
    ABSOLUTE_TOLERANCE = 0.0 if test_utils.wp_is_dp else 1.0e-10
    RELATIVE_TOLERANCE = 1.0e-10 if test_utils.wp_is_dp else 1.0e-2

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        soil_water: np.ndarray,
        infiltration: np.ndarray,
        soil_ice: np.ndarray,
        max_supercooled_water: np.ndarray,
        soil_layer_thickness: np.ndarray,
        porosity: np.ndarray,
        residual_water: np.ndarray,
        saturated_conductivity: np.ndarray,
        saturated_matric_potential: np.ndarray,
        clapp_hornberger_exponent: np.ndarray,
        pore_size_index: np.ndarray,
        dtime: float,
        horizontal_start: int,
        horizontal_end: int,
        **kwargs: Any,
    ) -> dict:
        conductivity, diffusivity, impedance = (np.zeros_like(soil_water) for _ in range(3))
        for ic in range(horizontal_start, horizontal_end):
            for jk in range(grid.num_levels):
                dsoil = soil_layer_thickness[ic, jk]
                wtr = soil_water[ic, jk] + (infiltration[ic] if jk == 0 else 0.0)
                wres = residual_water[ic, jk] * dsoil
                psi = pore_size_index[ic, jk]
                mvgn = psi / (psi + 1.0)
                wtr_vol = ice_vol = scool_vol = wsat_vol = wres_vol = 0.0
                if dsoil > 0.0:
                    wtr_vol = wtr / dsoil
                    ice_vol = soil_ice[ic, jk] / dsoil
                    scool_vol = min(max_supercooled_water[ic, jk], wtr) / dsoil
                    wsat_vol = porosity[ic, jk]
                    wres_vol = residual_water[ic, jk]
                ice_imp = 1.0
                if wsat_vol > 1.0e-10:
                    ice_imp = 10.0 ** (-6.0 * min(1.0, (ice_vol + scool_vol) / wsat_vol))
                ws_range = wsat_vol - wres_vol
                ws_rel = 0.0
                if ws_range > 0.0:
                    ws_rel = max(0.0, wtr_vol - max(scool_vol, wres_vol)) / ws_range
                ws_rel = min(0.9999, max(0.0, ws_rel))
                k_sl = 0.0
                if mvgn > 0.0:
                    k_sl = (
                        saturated_conductivity[ic, jk]
                        * ws_rel**0.5
                        * (1.0 - (1.0 - ws_rel ** (1.0 / mvgn)) ** mvgn) ** 2.0
                    )
                k_sl *= ice_imp
                if jk == 0:
                    k_sl = min(k_sl, max(0.0, (wtr - wres) / dtime))
                d_sl = 0.0
                # ICON gets NaN here for `mvgn` at or below 0
                if ws_range > 0.0 and ws_rel > 0.0 and mvgn > 0.0:
                    d_sl = (
                        -k_sl
                        * saturated_matric_potential[ic, jk]
                        * clapp_hornberger_exponent[ic, jk]
                        / ws_range
                        * ws_rel ** (-1.0 / mvgn)
                        * (1.0 - ws_rel ** (1.0 / mvgn)) ** (-mvgn)
                    )
                conductivity[ic, jk] = k_sl
                diffusivity[ic, jk] = d_sl * ice_imp
                impedance[ic, jk] = ice_imp
        return dict(conductivity=conductivity, diffusivity=diffusivity, ice_impedance=impedance)

    @stencil_tests.input_data_fixture
    def input_data(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid) -> dict:
        rng = data_alloc.rng
        soil = _soil(data_alloc, grid)
        del soil["root_layer_thickness"], soil["field_capacity"]
        shape = soil["porosity"].shape
        # No pores, and no space for mobile water
        soil["porosity"][::4, 2] = 0.0
        soil["porosity"][1::4, 2] = soil["residual_water"][1::4, 2]
        pores = soil["porosity"] * soil["soil_layer_thickness"]
        # From dry to more water than fits
        water = pores * rng.uniform(0.4, 1.1, shape)
        water[::3, 1] = 0.0
        supercooled = pores * rng.uniform(-0.5, 0.5, shape).clip(min=0.0)
        # Less than the residual water, so nothing percolates out of the top layer
        water[4::6, 0] = 0.0
        # All water is supercooled
        supercooled[2::5, 0] = 2.0 * water[2::5, 0]
        pore_size_index = rng.uniform(0.13, 0.35, shape)
        pore_size_index[::5, 1] = 0.0
        pore_size_index[1::5, 1] = -0.5
        infiltration = rng.uniform(-1.0e-2, 1.0e-2, grid.num_cells).clip(min=0.0)
        saturated_conductivity = 10.0 ** rng.uniform(-8.0, -4.0, shape)
        # The conductivity of the top layer is limited by its water
        saturated_conductivity[::2, 0] = 1.0
        return dict(
            **_as_fields(
                data_alloc,
                **soil,
                soil_water=water,
                infiltration=infiltration,
                soil_ice=pores * rng.uniform(-0.6, 0.6, shape).clip(min=0.0),
                max_supercooled_water=supercooled,
                saturated_conductivity=saturated_conductivity,
                saturated_matric_potential=rng.uniform(-0.6, -0.05, shape),
                clapp_hornberger_exponent=rng.uniform(3.4, 9.5, shape),
                pore_size_index=pore_size_index,
            ),
            dtime=ta.wpfloat(_DTIME),
            **_column_outputs(data_alloc, "conductivity", "diffusivity", "ice_impedance"),
            **_domain(grid),
        )


@pytest.mark.single_precision_ready
class TestComputeLayerDrainage(stencil_tests.StencilTest):
    PROGRAM = compute_layer_drainage
    OUTPUTS = ("layer_drainage", "fast_drainage")
    ABSOLUTE_TOLERANCE = 1.0e-20 if test_utils.wp_is_dp else 1.0e-11
    RELATIVE_TOLERANCE = 1.0e-12 if test_utils.wp_is_dp else 1.0e-3

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        soil_water: np.ndarray,
        immobile_water: np.ndarray,
        ice_impedance: np.ndarray,
        soil_layer_thickness: np.ndarray,
        porosity: np.ndarray,
        field_capacity: np.ndarray,
        dtime: float,
        horizontal_start: int,
        horizontal_end: int,
        **kwargs: Any,
    ) -> dict:
        drainage, drain_fast = np.zeros_like(soil_water), np.zeros_like(soil_water)
        for ic in range(horizontal_start, horizontal_end):
            for jk in range(grid.num_levels):
                wsat = porosity[ic, jk] * soil_layer_thickness[ic, jk]
                fcap = field_capacity[ic, jk] * soil_layer_thickness[ic, jk]
                water, immobile = soil_water[ic, jk], immobile_water[ic, jk]
                if wsat > fcap > immobile:
                    slow = (
                        (_DRAIN_MIN * dtime)
                        * min(1.0, max(0.0, water - immobile))
                        / (fcap - immobile)
                    )
                    fast = (
                        (_DRAIN_MAX - _DRAIN_MIN)
                        * dtime
                        * (min(1.0, max(0.0, water - fcap)) / (wsat - fcap)) ** _DRAIN_EXP
                    )
                    fast = max(0.0, min(fast, water - fcap))
                    drain_fast[ic, jk] = fast
                    drainage[ic, jk] = ice_impedance[ic, jk] * (slow + fast)
        return dict(layer_drainage=drainage, fast_drainage=drain_fast)

    @stencil_tests.input_data_fixture
    def input_data(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid) -> dict:
        rng = data_alloc.rng
        soil = _soil(data_alloc, grid)
        thickness, porosity = soil["soil_layer_thickness"], soil["porosity"]
        capacity = soil["field_capacity"]
        # Layers with more than 1 m of water above field capacity
        thickness[2::4, 1] = 8.0
        capacity[2::4, 1] = 0.5 * porosity[2::4, 1]
        capacity[::4, 0] = porosity[::4, 0]
        pores = porosity * thickness
        water = pores * rng.uniform(0.0, 1.0, pores.shape)
        water[2::4, 1] = pores[2::4, 1]
        # Thin layers, where the drainage is limited to the excess
        thickness[1::4, 0], porosity[1::4, 0], capacity[1::4, 0] = 2.0**-17, 0.5, 0.25
        water[1::4, 0] = 2.0**-18
        immobile = np.minimum(water, pores * rng.uniform(0.0, 0.3, pores.shape))
        immobile[1::4, 0] = 0.0
        # Supercooled water above field capacity, and exactly at it
        immobile[1::3, 2] = 1.1 * (capacity * thickness)[1::3, 2]
        thickness[2::3, 2], capacity[2::3, 2], immobile[2::3, 2] = 0.5, 0.25, 0.125
        return dict(
            **_as_fields(
                data_alloc,
                soil_water=water,
                immobile_water=immobile,
                ice_impedance=rng.uniform(0.0, 1.0, pores.shape),
                soil_layer_thickness=thickness,
                porosity=porosity,
                field_capacity=capacity,
            ),
            dtime=ta.wpfloat(_DTIME),
            **_column_outputs(data_alloc, "layer_drainage", "fast_drainage"),
            **_domain(grid),
        )


@pytest.mark.single_precision_ready
class TestComputeVerticalTransport(stencil_tests.StencilTest):
    PROGRAM = compute_vertical_transport
    OUTPUTS = ("transported_water", "transport_residual")
    ABSOLUTE_TOLERANCE = 1.0e-14 if test_utils.wp_is_dp else 2.0e-5
    RELATIVE_TOLERANCE = 1.0e-13 if test_utils.wp_is_dp else 1.0e-4

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        soil_water: np.ndarray,
        immobile_water: np.ndarray,
        conductivity: np.ndarray,
        diffusivity: np.ndarray,
        layer_transpiration: np.ndarray,
        layer_drainage: np.ndarray,
        infiltration: np.ndarray,
        evaporation: np.ndarray,
        soil_layer_thickness: np.ndarray,
        dtime: float,
        horizontal_start: int,
        horizontal_end: int,
        **kwargs: Any,
    ) -> dict:
        """Solve the matrix of `calc_vertical_transport` with a general solver."""
        water, residual = soil_water.astype(np.float64), np.zeros(soil_water.shape)
        water[:horizontal_start] = 0.0
        water[horizontal_end:] = 0.0
        for ic in range(horizontal_start, horizontal_end):
            dz = soil_layer_thickness[ic].astype(np.float64)
            last = np.flatnonzero(dz > 0.0)[-1]
            matrix = np.zeros((last + 1, last + 1))
            rhs = np.zeros(last + 1)
            for jk in range(last + 1):
                matrix[jk, jk] += dz[jk] / dtime
                rhs[jk] += (layer_transpiration[ic, jk] - layer_drainage[ic, jk]) / dtime
                rhs[jk] += (float(soil_water[ic, jk]) - immobile_water[ic, jk]) / dtime
                if jk > 0:
                    # Flux through the interface to the layer above, with upstream values
                    velocity = max(diffusivity[ic, jk], diffusivity[ic, jk - 1]) / (
                        (dz[jk - 1] + dz[jk]) / 2.0
                    )
                    matrix[jk, jk] += velocity
                    matrix[jk, jk - 1] -= velocity
                    matrix[jk - 1, jk - 1] += velocity
                    matrix[jk - 1, jk] -= velocity
                    rhs[jk] += conductivity[ic, jk - 1]
                    rhs[jk - 1] -= conductivity[ic, jk - 1]
            rhs[0] += (infiltration[ic] + evaporation[ic]) / dtime
            water[ic, : last + 1] = (
                np.linalg.solve(matrix, rhs) * dz[: last + 1] + immobile_water[ic, : last + 1]
            )
            water[ic, last] = max(water[ic, last], 0.0)
            residual[ic] = (
                infiltration[ic]
                + evaporation[ic]
                + np.cumsum(
                    soil_water[ic]
                    + layer_transpiration[ic]
                    - layer_drainage[ic].astype(np.float64)
                    - water[ic]
                )
            )
        return dict(transported_water=water, transport_residual=residual)

    @stencil_tests.input_data_fixture
    def input_data(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid) -> dict:
        rng = data_alloc.rng
        soil = _soil(data_alloc, grid)
        thickness = soil["soil_layer_thickness"]
        shape = thickness.shape
        active = thickness > 0.0
        water = soil["porosity"] * thickness * rng.uniform(0.1, 0.9, shape)
        drainage = active * rng.uniform(0.0, 4.0e-6, shape)
        conductivity = active * 10.0 ** rng.uniform(-12.0, -6.0, shape)
        # More drainage than water in the lowest layer
        last = active.sum(axis=1) - 1
        cells = np.arange(0, grid.num_cells, 3)
        water[cells, last[cells]] = 0.0
        drainage[cells, last[cells]] = 1.0e-3
        conductivity[cells, last[cells] - 1] = 0.0
        return dict(
            **_as_fields(
                data_alloc,
                soil_water=water,
                immobile_water=water * rng.uniform(0.0, 1.0, shape),
                conductivity=conductivity,
                diffusivity=active * 10.0 ** rng.uniform(-12.0, -5.0, shape),
                layer_transpiration=active * rng.uniform(-1.0e-4, 0.0, shape),
                layer_drainage=drainage,
                infiltration=rng.uniform(0.0, 1.0e-3, grid.num_cells),
                evaporation=rng.uniform(-1.0e-4, 0.0, grid.num_cells),
                soil_layer_thickness=thickness,
            ),
            dtime=ta.wpfloat(_DTIME),
            **_column_outputs(data_alloc, "transported_water", "transport_residual"),
            **_domain(grid),
        )


@pytest.mark.single_precision_ready
class TestCorrectTransportedWater(stencil_tests.StencilTest):
    PROGRAM = correct_transported_water
    OUTPUTS = ("corrected_water",)
    ABSOLUTE_TOLERANCE = 1.0e-15 if test_utils.wp_is_dp else 1.0e-6
    RELATIVE_TOLERANCE = 1.0e-14 if test_utils.wp_is_dp else 1.0e-5

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        transported_water: np.ndarray,
        transport_residual: np.ndarray,
        horizontal_start: int,
        horizontal_end: int,
        **kwargs: Any,
    ) -> dict:
        water = np.zeros_like(transported_water)
        for ic in range(horizontal_start, horizontal_end):
            water[ic] = transported_water[ic]
            # The positive part went to the bottom drainage
            residual = min(transport_residual[ic], 0.0)
            for jk in reversed(range(grid.num_levels)):
                if abs(residual) > 0.0 and (water[ic, jk] >= 0.0 or water[ic, jk] + residual > 0.0):
                    correction = min(residual + water[ic, jk], 0.0)
                    water[ic, jk] = max(water[ic, jk] + residual, 0.0)
                    residual = correction
        return dict(corrected_water=water)

    @stencil_tests.input_data_fixture
    def input_data(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid) -> dict:
        rng = data_alloc.rng
        water = rng.uniform(0.0, 0.1, (grid.num_cells, grid.num_levels))
        water[:, -2:] = 0.0
        water[::3, 2] = -1.0e-3
        # Up to more than the column holds
        residual = rng.uniform(-1.0, 0.0, grid.num_cells)
        residual[::4] = 0.0
        residual[1::4] = 0.1
        residual[2::4] = -5.0
        return dict(
            **_as_fields(data_alloc, transported_water=water, transport_residual=residual),
            **_column_outputs(data_alloc, "corrected_water"),
            **_domain(grid),
        )


@pytest.mark.single_precision_ready
class TestEvaporateDeficitFromTopLayer(stencil_tests.StencilTest):
    PROGRAM = evaporate_deficit_from_top_layer
    OUTPUTS = ("new_soil_water", "column_water", "evapotranspiration_deficit")
    ABSOLUTE_TOLERANCE = 1.0e-17 if test_utils.wp_is_dp else 1.0e-8
    RELATIVE_TOLERANCE = 1.0e-14 if test_utils.wp_is_dp else 1.0e-5

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        soil_water: np.ndarray,
        soil_ice: np.ndarray,
        evaporation_deficit: np.ndarray,
        transpiration_deficit: np.ndarray,
        horizontal_start: int,
        horizontal_end: int,
        **kwargs: Any,
    ) -> dict:
        water, column = np.zeros_like(soil_water), np.zeros_like(soil_water)
        deficit = np.zeros_like(evaporation_deficit)
        for ic in range(horizontal_start, horizontal_end):
            water[ic] = soil_water[ic]
            deficit_sevap = evaporation_deficit[ic]
            if deficit_sevap < 0.0:
                water[ic, 0] += deficit_sevap
                if water[ic, 0] < 0.0:
                    deficit_sevap = water[ic, 0]
                    water[ic, 0] = 0.0
                else:
                    deficit_sevap = 0.0
            deficit[ic] = deficit_sevap + transpiration_deficit[ic]
            column[ic] = np.cumsum(water[ic] + soil_ice[ic] * (_RHOI / _RHOH2O))
        return dict(new_soil_water=water, column_water=column, evapotranspiration_deficit=deficit)

    @stencil_tests.input_data_fixture
    def input_data(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid) -> dict:
        rng = data_alloc.rng
        shape = (grid.num_cells, grid.num_levels)
        water = rng.uniform(0.0, 0.2, shape)
        deficit = -rng.uniform(0.0, 2.0, grid.num_cells) * water[:, 0]
        # No deficit, exactly all of the water, and a negative layer that is kept
        deficit[::4] = 0.0
        deficit[1::4] = -water[1::4, 0]
        water[::8, 0] = -1.0e-4
        return dict(
            **_as_fields(
                data_alloc,
                soil_water=water,
                soil_ice=rng.uniform(-0.1, 0.1, shape).clip(min=0.0),
                top_layer_water=water[:, 0],
                evaporation_deficit=deficit,
                transpiration_deficit=rng.uniform(-1.0e-3, 1.0e-3, grid.num_cells).clip(max=0.0),
            ),
            **_column_outputs(data_alloc, "new_soil_water", "column_water"),
            **_cell_outputs(data_alloc, "evapotranspiration_deficit"),
            **_domain(grid),
        )


@pytest.mark.single_precision_ready
class TestRemoveDeficitFromAllLayers(stencil_tests.StencilTest):
    PROGRAM = remove_deficit_from_all_layers
    OUTPUTS = ("new_soil_water", "new_soil_ice")
    ABSOLUTE_TOLERANCE = 1.0e-16 if test_utils.wp_is_dp else 1.0e-7
    RELATIVE_TOLERANCE = 1.0e-14 if test_utils.wp_is_dp else 1.0e-5

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        soil_water: np.ndarray,
        soil_ice: np.ndarray,
        evapotranspiration_deficit: np.ndarray,
        column_water: np.ndarray,
        horizontal_start: int,
        horizontal_end: int,
        **kwargs: Any,
    ) -> dict:
        ice2weq, weq2ice = _RHOI / _RHOH2O, _RHOH2O / _RHOI
        water, ice = np.zeros_like(soil_water), np.zeros_like(soil_ice)
        for ic in range(horizontal_start, horizontal_end):
            deficit, total = evapotranspiration_deficit[ic], column_water[ic]
            for jk in range(grid.num_levels):
                water[ic, jk], ice[ic, jk] = soil_water[ic, jk], soil_ice[ic, jk]
                if deficit < 0.0 and total > 0.0:
                    water[ic, jk] = max(0.0, water[ic, jk] + deficit * water[ic, jk] / total)
                    ice[ic, jk] = max(
                        0.0,
                        ice[ic, jk] + (deficit * (ice[ic, jk] * ice2weq) / total) * weq2ice,
                    )
        return dict(new_soil_water=water, new_soil_ice=ice)

    @stencil_tests.input_data_fixture
    def input_data(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid) -> dict:
        rng = data_alloc.rng
        shape = (grid.num_cells, grid.num_levels)
        water = rng.uniform(0.0, 0.2, shape)
        ice = rng.uniform(-0.1, 0.1, shape).clip(min=0.0)
        water[::3], ice[::3] = 0.0, 0.0
        total = (water + ice * _RHOI / _RHOH2O).sum(axis=1)
        deficit = -rng.uniform(0.0, 0.5, grid.num_cells) * total
        # More than the column holds, none, and a deficit of an empty column
        deficit[1::4] = -2.0 * total[1::4]
        deficit[2::4] = 0.0
        deficit[::3] = -1.0e-3
        return dict(
            **_as_fields(
                data_alloc,
                soil_water=water,
                soil_ice=ice,
                evapotranspiration_deficit=deficit,
                column_water=total,
            ),
            **_column_outputs(data_alloc, "new_soil_water", "new_soil_ice"),
            **_domain(grid),
        )


@pytest.mark.single_precision_ready
class TestLimitWaterToSaturation(stencil_tests.StencilTest):
    PROGRAM = limit_water_to_saturation
    OUTPUTS = ("new_soil_water", "overflow", "new_layer_drainage", "column_drainage")
    ABSOLUTE_TOLERANCE = 1.0e-15 if test_utils.wp_is_dp else 1.0e-6
    RELATIVE_TOLERANCE = 1.0e-14 if test_utils.wp_is_dp else 1.0e-5

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        soil_water: np.ndarray,
        layer_saturation: np.ndarray,
        layer_drainage: np.ndarray,
        fast_drainage: np.ndarray,
        ice_impedance: np.ndarray,
        dtime: float,
        horizontal_start: int,
        horizontal_end: int,
        **kwargs: Any,
    ) -> dict:
        water, overflow, drainage, column = (np.zeros_like(soil_water) for _ in range(4))
        for ic in range(horizontal_start, horizontal_end):
            water[ic], drainage[ic] = soil_water[ic], layer_drainage[ic]
            for jk in range(grid.num_levels - 1, 0, -1):
                wsat = layer_saturation[ic, jk]
                if water[ic, jk] > wsat:
                    drain_excess = min(
                        water[ic, jk] - wsat,
                        max(
                            0.0,
                            ((_DRAIN_MAX - _DRAIN_MIN) * dtime - fast_drainage[ic, jk])
                            * ice_impedance[ic, jk],
                        ),
                    )
                    water[ic, jk] -= drain_excess
                    drainage[ic, jk] += drain_excess
                    if water[ic, jk] > wsat:
                        overflow[ic, jk] = water[ic, jk] - wsat
                        water[ic, jk - 1] += overflow[ic, jk]
                        water[ic, jk] = wsat
            if water[ic, 0] > layer_saturation[ic, 0]:
                overflow[ic, 0] = water[ic, 0] - layer_saturation[ic, 0]
                water[ic, 0] = layer_saturation[ic, 0]
            water[ic] = np.where(water[ic] < 0.0, 0.0, water[ic])
            column[ic] = np.cumsum(drainage[ic])
        return dict(
            new_soil_water=water,
            overflow=overflow,
            new_layer_drainage=drainage,
            column_drainage=column,
        )

    @stencil_tests.input_data_fixture
    def input_data(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid) -> dict:
        rng = data_alloc.rng
        shape = (grid.num_cells, grid.num_levels)
        max_fast_drainage = (_DRAIN_MAX - _DRAIN_MIN) * _DTIME
        saturation = rng.uniform(0.0, 0.3, shape)
        # Slightly above it, where the drainage is enough, and far above it
        water = saturation * rng.uniform(0.5, 1.1, shape)
        water[::3, 1:] = saturation[::3, 1:] + rng.uniform(
            0.0, max_fast_drainage, saturation[::3, 1:].shape
        )
        water[1::3, 3] = saturation[1::3, 3]
        water[2::3, 0] = 1.0
        water[1::5, 2] = -1.0e-3
        return dict(
            **_as_fields(
                data_alloc,
                soil_water=water,
                layer_saturation=saturation,
                layer_drainage=rng.uniform(0.0, max_fast_drainage, shape),
                # Also more than the maximum
                fast_drainage=rng.uniform(0.0, 1.2 * max_fast_drainage, shape),
                ice_impedance=rng.uniform(0.0, 1.0, shape),
            ),
            dtime=ta.wpfloat(_DTIME),
            **_column_outputs(
                data_alloc, "new_soil_water", "overflow", "new_layer_drainage", "column_drainage"
            ),
            **_domain(grid),
        )


@pytest.mark.single_precision_ready
class TestComputeRunoffAndDrainage(stencil_tests.StencilTest):
    PROGRAM = compute_runoff_and_drainage
    OUTPUTS = ("runoff", "drainage", "new_transport_residual")
    ABSOLUTE_TOLERANCE = 0.0
    RELATIVE_TOLERANCE = 1.0e-14 if test_utils.wp_is_dp else 1.0e-6

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        surface_runoff: np.ndarray,
        overflow: np.ndarray,
        column_drainage: np.ndarray,
        transport_residual: np.ndarray,
        dtime: float,
        horizontal_start: int,
        horizontal_end: int,
        **kwargs: Any,
    ) -> dict:
        runoff, drainage, residual = (np.zeros_like(overflow) for _ in range(3))
        for ic in range(horizontal_start, horizontal_end):
            residual[ic] = transport_residual[ic]
            drain_bot = 0.0
            if abs(transport_residual[ic]) > 0.0:
                drain_bot = max(drain_bot + transport_residual[ic], 0.0)
            runoff[ic] = (surface_runoff[ic] + overflow[ic]) * _RHOH2O / dtime
            drainage[ic] = (column_drainage[ic] + drain_bot) * _RHOH2O / dtime
        return dict(runoff=runoff, drainage=drainage, new_transport_residual=residual)

    @stencil_tests.input_data_fixture
    def input_data(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid) -> dict:
        rng = data_alloc.rng
        residual = rng.uniform(-1.0e-6, 1.0e-6, grid.num_cells)
        residual[::3] = 0.0
        return dict(
            **_as_fields(
                data_alloc,
                surface_runoff=rng.uniform(0.0, 1.0e-4, grid.num_cells),
                overflow=rng.uniform(0.0, 1.0e-4, grid.num_cells),
                column_drainage=rng.uniform(0.0, 1.0e-5, grid.num_cells),
                transport_residual=residual,
            ),
            dtime=ta.wpfloat(_DTIME),
            **_cell_outputs(data_alloc, "runoff", "drainage", "new_transport_residual"),
            **_horizontal_domain(grid),
        )
