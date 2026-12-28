# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""The references follow `mo_sse_process.f90` cell by cell, with its layer indices from 1."""

import math
from collections.abc import Sequence
from typing import Any

import gt4py.next as gtx
import numpy as np
import pytest

from icon4py.model.atmosphere.subgrid_scale_physics.jsbach.stencils.soil_energy_stencils import (
    compute_heat_flux_and_capacity,
    compute_heat_flux_and_capacity_with_snow,
    compute_phase_changes,
    compute_snow_coefficients,
    compute_snow_layer_thickness,
    compute_snow_temperature,
    compute_soil_coefficients,
    compute_soil_temperature,
    compute_soil_thermal_properties,
    copy_field_on_cells,
)
from icon4py.model.common import constants, dimension as dims, type_alias as ta
from icon4py.model.common.grid import base
from icon4py.model.testing import stencil_tests, test_utils


_NUM_LAYERS = 5
_SOIL_DZ = np.array([0.065, 0.254, 0.913, 2.902, 5.7], dtype=ta.wpfloat)
_SNOW_DZ = np.array([0.05, 0.05, 0.05, 0.05, 0.05], dtype=ta.wpfloat)
_DTIME = ta.wpfloat(150.0)
_EPS = constants.WP_EPS

_TMELT = constants.MELTING_TEMPERATURE
_ALF = constants.LATENT_HEAT_FOR_FUSION
_RHOH2O = constants.WATER_DENSITY
_RHOI = constants.ICE_DENSITY
_CI = constants.SPECIFIC_HEAT_CAPACITY_ICE
_SNOW_DEPTH_MIN = 0.02

# Numbers of snow layers before and after, first the pairs that take a branch of their own
_LAYER_CHANGES = [
    *[(0, 0), (0, 0), (0, 1), (0, 3), (0, 5), (1, 0), (1, 1), (1, 2), (2, 5), (3, 4), (3, 3)],
    *[(3, 1), (4, 5), (5, 0), (5, 3), (5, 5), (1, 5), (4, 4), (2, 0), (5, 1)],
]


def _allocate_outputs(data_alloc: stencil_tests.DataAllocationWrapper, *names: str) -> dict:
    return {
        name: _on_layers(data_alloc, np.zeros((data_alloc.grid.num_cells, _NUM_LAYERS)))
        for name in names
    }


def _on_layers(data_alloc: stencil_tests.DataAllocationWrapper, value: np.ndarray) -> gtx.Field:
    return data_alloc.as_field(value.astype(ta.wpfloat), dims.CellDim, dims.KDim)


def _on_cells(data_alloc: stencil_tests.DataAllocationWrapper, value: np.ndarray) -> gtx.Field:
    return data_alloc.as_field(value.astype(ta.wpfloat), dims.CellDim)


def _cycle(values: Sequence[Any], shape: int | tuple[int, int]) -> np.ndarray:
    return np.resize(np.array(values), shape)


def _domain(grid: base.Grid, *, vertical_end: int | None = _NUM_LAYERS) -> dict:
    """Narrower than the fields in the horizontal."""
    domain = dict(horizontal_start=1, horizontal_end=grid.num_cells - 1)
    return domain if vertical_end is None else domain | dict(vertical_start=0, vertical_end=5)


def _snow_layers(num_layers: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Thicknesses with a partly filled top layer, and some extra snow in a full bottom layer."""
    thickness = np.zeros((num_layers.size, _NUM_LAYERS))
    for ic, count in enumerate(num_layers):
        if count > 0:
            thickness[ic, _NUM_LAYERS - count :] = 0.05
            thickness[ic, _NUM_LAYERS - count] = rng.uniform(0.005, 0.05)
        if count == _NUM_LAYERS and ic % 2 == 0:
            thickness[ic, :] = 0.05
            thickness[ic, -1] += 1.0
    return thickness


def _top_layer(thickness: np.ndarray) -> int:
    """`itop`, one more than the number of layers without snow."""
    return _NUM_LAYERS + 1 - int((thickness > 0.0).sum())


def _snow_properties(density: float) -> tuple[float, float]:
    if density > 50.0:
        return _CI * density, 2.5e-6 * density**2.0 - 0.123e-3 * density + 0.024
    return _CI * ta.wpfloat(50.0), ta.wpfloat(0.03)


def _snow_depth(snow: float, density: float, fraction: float) -> float:
    depth = snow * _RHOH2O / density
    return depth if depth > _SNOW_DEPTH_MIN and fraction > _EPS else ta.wpfloat(0.0)


def _heat_capacity(
    *, dry: float, porosity: float, water: float, ice: float, dsoil: float, dz: float
) -> float:
    vol_hcap_bedrock = 2.0e6
    if not dsoil > 0.0:
        return vol_hcap_bedrock
    heat_cap = (
        (1.0 - porosity) * dry
        + water / dsoil * constants.CPL * _RHOH2O
        + ice / dsoil * _CI * _RHOI
        + max(porosity - water / dsoil - ice / dsoil, 0.0) * 1300.0
    )
    return (heat_cap * dsoil + vol_hcap_bedrock * (dz - dsoil)) / dz


def _heat_conductivity(
    *, mineral: float, porosity: float, water: float, ice: float, dsoil: float, dz: float
) -> float:
    hcond_bedrock = 2.0
    if not dsoil > 0.0:
        return hcond_bedrock
    dens_bulk = 2700.0 * (1.0 - porosity)
    dry = (0.135 * dens_bulk + 64.7) / (2700.0 - 0.947 * dens_bulk)
    if water + ice <= _EPS:
        return dry
    saturation = (water + ice) / dsoil / porosity
    if ice > 0.0:
        kersten = saturation
    elif saturation > 0.1:
        kersten = math.log10(saturation) + 1.0
    else:
        kersten = 0.0
    sat_fact = max(0.0, porosity / ((water + ice) / dsoil))
    fract_water = (water / dsoil) * sat_fact
    fract_ice = (ice / dsoil) * sat_fact
    saturated = (
        mineral ** (1.0 - fract_water - fract_ice)
        * 0.57**fract_water
        * constants.HEAT_CONDUCTIVITY_ICE**fract_ice
    )
    heat_cond = (saturated - dry) * kersten + dry
    heat_cond = (heat_cond * dsoil + hcond_bedrock * (dz - dsoil)) / dz
    return max(heat_cond, dry)


@pytest.mark.single_precision_ready
class TestComputeSoilThermalProperties(stencil_tests.StencilTest):
    PROGRAM = compute_soil_thermal_properties
    OUTPUTS = ("volumetric_heat_capacity", "heat_conductivity")
    RELATIVE_TOLERANCE = 1.0e-13 if test_utils.wp_is_dp else 1.0e-5

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        soil_water: np.ndarray,
        soil_ice: np.ndarray,
        porosity: np.ndarray,
        soil_thickness: np.ndarray,
        layer_thickness: np.ndarray,
        dry_soil_heat_capacity: np.ndarray,
        dry_soil_heat_conductivity: np.ndarray,
        horizontal_start: int,
        horizontal_end: int,
        **kwargs: Any,
    ) -> dict:
        heat_cap, heat_cond = np.zeros_like(soil_water), np.zeros_like(soil_water)
        for ic in range(horizontal_start, horizontal_end):
            for k in range(_NUM_LAYERS):
                layer = dict(
                    porosity=porosity[ic, k],
                    water=soil_water[ic, k],
                    ice=soil_ice[ic, k],
                    dsoil=soil_thickness[ic, k],
                    dz=layer_thickness[k],
                )
                heat_cap[ic, k] = _heat_capacity(dry=dry_soil_heat_capacity[ic], **layer)
                heat_cond[ic, k] = _heat_conductivity(
                    mineral=dry_soil_heat_conductivity[ic], **layer
                )
        return dict(volumetric_heat_capacity=heat_cap, heat_conductivity=heat_cond)

    @stencil_tests.input_data_fixture
    def input_data(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid) -> dict:
        rng = data_alloc.rng
        shape = (grid.num_cells, _NUM_LAYERS)
        porosity = rng.uniform(0.3, 0.6, shape)
        # In bedrock, partly and completely above it. The period differs from the number of layers.
        soil_thickness = _cycle([1.0, 0.6, 1.0, 0.1, 1.0, 1.0, 0.0], shape) * _SOIL_DZ
        pores = porosity * soil_thickness
        # Dry, below and above a saturation of 0.1, frozen, more than the pores can hold
        water = _cycle([0.05, 0.5, 0.9, 0.0, 0.0, 0.3, 0.0, 0.8, 0.02, 0.6, 1.0], shape) * pores
        ice = _cycle([0.0, 0.0, 0.0, 0.0, 0.7, 0.3, 0.0, 0.5, 0.01, 0.0, 0.0], shape) * pores
        # The largest amount of water that counts as dry
        water[2::5, 0], ice[2::5, 0], soil_thickness[2::5, 0] = _EPS, 0.0, _SOIL_DZ[0]
        return dict(
            soil_water=_on_layers(data_alloc, water),
            soil_ice=_on_layers(data_alloc, ice),
            porosity=_on_layers(data_alloc, porosity),
            soil_thickness=_on_layers(data_alloc, soil_thickness),
            layer_thickness=data_alloc.as_field(_SOIL_DZ, dims.KDim),
            dry_soil_heat_capacity=_on_cells(data_alloc, rng.uniform(1.9e6, 2.5e6, grid.num_cells)),
            dry_soil_heat_conductivity=_on_cells(data_alloc, rng.uniform(2.0, 8.0, grid.num_cells)),
            **_allocate_outputs(data_alloc, "volumetric_heat_capacity", "heat_conductivity"),
            **_domain(grid),
        )


@pytest.mark.single_precision_ready
class TestComputeSnowLayerThickness(stencil_tests.StencilTest):
    PROGRAM = compute_snow_layer_thickness
    OUTPUTS = ("layer_thickness",)
    ABSOLUTE_TOLERANCE = 1.0e-15 if test_utils.wp_is_dp else 1.0e-6

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        ground_snow: np.ndarray,
        snow_density: np.ndarray,
        ground_snow_fraction: np.ndarray,
        full_layer_thickness: np.ndarray,
        layer_thickness: np.ndarray,
        horizontal_start: int,
        horizontal_end: int,
        **kwargs: Any,
    ) -> dict:
        snow_depth_sl = np.zeros_like(layer_thickness)
        for ic in range(horizontal_start, horizontal_end):
            snow_depth = _snow_depth(ground_snow[ic], snow_density[ic], ground_snow_fraction[ic])
            for isnow in range(_NUM_LAYERS, 0, -1):
                if snow_depth > 0.0:
                    snow_depth_sl[ic, isnow - 1] = min(snow_depth, full_layer_thickness[isnow - 1])
                    snow_depth = snow_depth - snow_depth_sl[ic, isnow - 1]
            snow_depth_sl[ic, _NUM_LAYERS - 1] += snow_depth
        return dict(layer_thickness=snow_depth_sl)

    @stencil_tests.input_data_fixture
    def input_data(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid) -> dict:
        # The minimum depth, full layers and the depth of all layers, and values around them
        depth = _cycle(
            [
                *[0.0, 0.0, 0.01, 0.02, 0.021, 0.05, 0.07, 0.1, 0.15],
                *[0.17, 0.2, 0.23, 0.25, 0.26, 3.0, 0.3, 0.3, 0.3],
            ],
            grid.num_cells,
        )
        fraction = data_alloc.rng.uniform(0.1, 1.0, grid.num_cells)
        fraction[15::18] = 0.0
        fraction[16::18] = _EPS
        return dict(
            ground_snow=_on_cells(data_alloc, depth * 100.0 / _RHOH2O),
            snow_density=_on_cells(data_alloc, np.full(grid.num_cells, 100.0)),
            ground_snow_fraction=_on_cells(data_alloc, fraction),
            full_layer_thickness=data_alloc.as_field(_SNOW_DZ, dims.KDim),
            full_snow_depth=ta.wpfloat(_SNOW_DZ.sum()),
            num_layers=gtx.int32(_NUM_LAYERS),
            **_allocate_outputs(data_alloc, "layer_thickness"),
            **_domain(grid),
        )


@pytest.mark.single_precision_ready
class TestComputeSnowTemperature(stencil_tests.StencilTest):
    PROGRAM = compute_snow_temperature
    # Only the temperature below the last snow layer is used
    OUTPUTS = (
        "temperature",
        stencil_tests.Output(
            "temperature_below", refslice=(slice(None),), gtslice=(slice(None), _NUM_LAYERS - 1)
        ),
    )
    RELATIVE_TOLERANCE = 1.0e-13 if test_utils.wp_is_dp else 1.0e-5

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        ground_temperature: np.ndarray,
        old_layer_thickness: np.ndarray,
        layer_thickness: np.ndarray,
        acoef: np.ndarray,
        bcoef: np.ndarray,
        soil_acoef: np.ndarray,
        soil_bcoef: np.ndarray,
        is_first_step: bool,
        horizontal_start: int,
        horizontal_end: int,
        **kwargs: Any,
    ) -> dict:
        nsnow = _NUM_LAYERS
        t_snow, t_soil_top = np.zeros_like(acoef), np.zeros_like(ground_temperature)
        for ic in range(horizontal_start, horizontal_end):
            itop_old = _top_layer(old_layer_thickness[ic])
            itop = _top_layer(layer_thickness[ic])
            a, b = acoef[ic].copy(), bcoef[ic].copy()
            t_snow[ic, :] = ground_temperature[ic]
            t_soil_top[ic] = ground_temperature[ic]
            if is_first_step:
                continue
            for k in range(1, nsnow + 1):
                if itop <= k and itop_old > nsnow:
                    a[k - 1], b[k - 1] = soil_acoef[ic], soil_bcoef[ic]
                elif itop <= k <= itop_old:
                    a[k - 1], b[k - 1] = a[itop_old - 1], b[itop_old - 1]
            for k in range(2, nsnow + 1):
                if k > itop:
                    t_snow[ic, k - 1] = a[k - 2] + b[k - 2] * t_snow[ic, k - 2]
            if max(itop, itop_old) <= nsnow:
                t_soil_top[ic] = a[nsnow - 1] + b[nsnow - 1] * t_snow[ic, nsnow - 1]
        return dict(temperature=t_snow, temperature_below=t_soil_top)

    @stencil_tests.input_data_fixture(params=[False, True], ids=lambda p: f"first_step={p}")
    def input_data(
        data_alloc: stencil_tests.DataAllocationWrapper,
        grid: base.Grid,
        request: pytest.FixtureRequest,
    ) -> dict:
        rng = data_alloc.rng
        shape = (grid.num_cells, _NUM_LAYERS)
        layers = _cycle(_LAYER_CHANGES, (grid.num_cells, 2))
        bcoef = rng.uniform(0.1, 0.9, shape)
        soil_bcoef = rng.uniform(0.1, 0.9, grid.num_cells)
        return dict(
            ground_temperature=_on_cells(data_alloc, rng.uniform(230.0, 273.0, grid.num_cells)),
            old_layer_thickness=_on_layers(data_alloc, _snow_layers(layers[:, 0], rng)),
            layer_thickness=_on_layers(data_alloc, _snow_layers(layers[:, 1], rng)),
            acoef=_on_layers(data_alloc, (1.0 - bcoef) * rng.uniform(240.0, 273.0, shape)),
            bcoef=_on_layers(data_alloc, bcoef),
            soil_acoef=_on_cells(
                data_alloc, (1.0 - soil_bcoef) * rng.uniform(260.0, 280.0, grid.num_cells)
            ),
            soil_bcoef=_on_cells(data_alloc, soil_bcoef),
            is_first_step=request.param,
            **_allocate_outputs(data_alloc, "temperature", "temperature_below"),
            **_domain(grid),
        )


@pytest.mark.single_precision_ready
class TestComputeSoilTemperature(stencil_tests.StencilTest):
    PROGRAM = compute_soil_temperature
    OUTPUTS = ("temperature",)
    RELATIVE_TOLERANCE = 1.0e-13 if test_utils.wp_is_dp else 1.0e-5

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        top_temperature: np.ndarray,
        acoef: np.ndarray,
        bcoef: np.ndarray,
        old_temperature: np.ndarray,
        is_first_step: bool,
        horizontal_start: int,
        horizontal_end: int,
        **kwargs: Any,
    ) -> dict:
        t_soil_sl = np.zeros_like(old_temperature)
        cells = slice(horizontal_start, horizontal_end)
        t_soil_sl[cells] = old_temperature[cells]
        if not is_first_step:
            t_soil_sl[cells, 0] = top_temperature[cells]
            for k in range(_NUM_LAYERS - 1):
                t_soil_sl[cells, k + 1] = acoef[cells, k] + bcoef[cells, k] * t_soil_sl[cells, k]
        return dict(temperature=t_soil_sl)

    @stencil_tests.input_data_fixture(params=[False, True], ids=lambda p: f"first_step={p}")
    def input_data(
        data_alloc: stencil_tests.DataAllocationWrapper,
        grid: base.Grid,
        request: pytest.FixtureRequest,
    ) -> dict:
        rng = data_alloc.rng
        shape = (grid.num_cells, _NUM_LAYERS)
        bcoef = rng.uniform(0.1, 0.9, shape)
        return dict(
            top_temperature=_on_cells(data_alloc, rng.uniform(240.0, 310.0, grid.num_cells)),
            acoef=_on_layers(data_alloc, (1.0 - bcoef) * rng.uniform(260.0, 300.0, shape)),
            bcoef=_on_layers(data_alloc, bcoef),
            old_temperature=_on_layers(data_alloc, rng.uniform(260.0, 300.0, shape)),
            is_first_step=request.param,
            **_allocate_outputs(data_alloc, "temperature"),
            **_domain(grid),
        )


def _liquid_max(temp: float, w_max: float, matric_pot: float, bclapp: float) -> float:
    if temp < _TMELT - 1e-10:
        potential = max(1.0e-10, constants.GRAV * temp * (-matric_pot))
        return w_max * (_ALF * (_TMELT - temp) / potential) ** (-1.0 / max(1.0, bclapp))
    return 0.0


@pytest.mark.single_precision_ready
class TestComputePhaseChanges(stencil_tests.StencilTest):
    PROGRAM = compute_phase_changes
    OUTPUTS = (
        "new_temperature",
        "new_soil_water",
        "new_soil_ice",
        "new_max_supercooled_water",
    )
    RELATIVE_TOLERANCE = 1.0e-13 if test_utils.wp_is_dp else 1.0e-5
    # The water can run out
    ABSOLUTE_TOLERANCE = 1.0e-13 if test_utils.wp_is_dp else 1.0e-5

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        temperature: np.ndarray,
        soil_water: np.ndarray,
        soil_ice: np.ndarray,
        max_supercooled_water: np.ndarray,
        phase_change_heat: np.ndarray,
        ground_snow: np.ndarray,
        volumetric_heat_capacity: np.ndarray,
        layer_thickness: np.ndarray,
        soil_thickness: np.ndarray,
        porosity: np.ndarray,
        saturated_matric_potential: np.ndarray,
        clapp_hornberger_exponent: np.ndarray,
        is_first_step: bool,
        horizontal_start: int,
        horizontal_end: int,
        **kwargs: Any,
    ) -> dict:
        t_soil, wtr, ice, liquid_max = (np.zeros_like(temperature) for _ in range(4))
        le_pc_remain = np.zeros_like(phase_change_heat)
        for ic in range(horizontal_start, horizontal_end):
            t_soil[ic], wtr[ic], ice[ic] = temperature[ic], soil_water[ic], soil_ice[ic]
            le_pc_remain[ic] = phase_change_heat[ic]
            if is_first_step:
                continue
            heat_cap = layer_thickness * volumetric_heat_capacity[ic]
            liquid_max[ic] = max_supercooled_water[ic]
            is_snow_covered = ground_snow[ic] * _RHOH2O / constants.SNOW_DENSITY > _SNOW_DEPTH_MIN
            le_phase = 0.0 if is_snow_covered else phase_change_heat[ic]
            if not is_snow_covered:
                t_soil[ic, 0] = t_soil[ic, 0] + le_phase / heat_cap[0]
            freeze_mass, melt_mass = np.zeros(_NUM_LAYERS), np.zeros(_NUM_LAYERS)
            for k in range(_NUM_LAYERS):
                can_freeze = t_soil[ic, k] < _TMELT and wtr[ic, k] > liquid_max[ic, k]
                can_melt = t_soil[ic, k] > _TMELT and ice[ic, k] > 0.0
                freezable = min(
                    heat_cap[k] * (_TMELT - t_soil[ic, k]) / _ALF,
                    (wtr[ic, k] - liquid_max[ic, k]) * _RHOH2O,
                )
                meltable = min(heat_cap[k] * (t_soil[ic, k] - _TMELT) / _ALF, ice[ic, k] * _RHOI)
                if not is_snow_covered and k == 0:
                    if le_phase < 0.0 and can_freeze:
                        freeze_mass[k] = min(-le_phase / _ALF, freezable)
                    elif le_phase > 0.0 and can_melt:
                        melt_mass[k] = min(le_phase / _ALF, meltable)
                elif can_freeze:
                    freeze_mass[k] = freezable
                elif can_melt:
                    melt_mass[k] = meltable
            wtr[ic] += (melt_mass - freeze_mass) / _RHOH2O
            ice[ic] += (freeze_mass - melt_mass) / _RHOI
            t_soil[ic] += (freeze_mass - melt_mass) * _ALF / heat_cap
            if not is_snow_covered:
                le_phase = le_phase + (freeze_mass[0] - melt_mass[0]) * _ALF
                t_soil[ic, 0] = t_soil[ic, 0] - le_phase / heat_cap[0]
                if (freeze_mass[0] > 0.0 and t_soil[ic, 0] > _TMELT) or (
                    melt_mass[0] > 0.0 and t_soil[ic, 0] < _TMELT
                ):
                    le_phase = le_phase + (t_soil[ic, 0] - _TMELT) * heat_cap[0]
                    t_soil[ic, 0] = _TMELT
                le_pc_remain[ic] = le_phase
            wtr[ic] = np.maximum(0.0, wtr[ic])
            ice[ic] = np.maximum(0.0, ice[ic])
            for k in range(_NUM_LAYERS):
                liquid_max[ic, k] = _liquid_max(
                    t_soil[ic, k],
                    soil_thickness[ic, k] * porosity[ic, k],
                    saturated_matric_potential[ic, k],
                    clapp_hornberger_exponent[ic, k],
                )
        return dict(
            new_temperature=t_soil,
            new_soil_water=wtr,
            new_soil_ice=ice,
            new_max_supercooled_water=liquid_max,
            unused_heat=le_pc_remain,
        )

    @stencil_tests.input_data_fixture(params=[False, True], ids=lambda p: f"first_step={p}")
    def input_data(
        data_alloc: stencil_tests.DataAllocationWrapper,
        grid: base.Grid,
        request: pytest.FixtureRequest,
    ) -> dict:
        rng = data_alloc.rng
        shape = (grid.num_cells, _NUM_LAYERS)
        # At the melting temperature, little and much warmer or colder. A period that shares no
        # divisor with the others and the number of layers, so that the combinations differ.
        temperature = _TMELT + _cycle([0.0, -0.01, 0.01, -5.0, 5.0, -0.5, 0.5], shape)
        water = rng.uniform(0.005, 0.1, shape)
        # Less, more and exactly as much water as can stay liquid
        max_supercooled_water = water * _cycle([0.0, 0.5, 1.0, 1.5], shape)
        ice = rng.uniform(0.005, 0.1, shape) * _cycle([1.0, 0.0, 1.0e-3], shape)
        matric_potential = rng.uniform(-0.6, -0.05, shape)
        matric_potential[3::7] = 0.0

        # The top layer: temperature, heat, water above the supercooled water, ice, ground snow
        top_layer = np.resize(
            np.array(
                [
                    [0.0, 0.0, 0.01, 0.01, 0.0],
                    [-1.0, -5.0e4, 0.01, 0.0, 0.0],  # Freezes, limited by the heat
                    [-1.0, -5.0e6, 0.01, 0.0, 0.0],  # Freezes, limited by the water
                    [0.5, -5.0e6, 0.05, 0.0, 0.0],  # Freezes and would end above melting
                    [0.5, -1.0e4, 0.01, 0.0, 0.0],  # Too warm to freeze
                    [-1.0, -5.0e4, 0.0, 0.01, 0.0],  # All water is supercooled
                    [1.0, 5.0e4, 0.01, 0.01, 0.0],  # Melts, limited by the heat
                    [1.0, 5.0e6, 0.01, 0.001, 0.0],  # Melts, limited by the ice
                    [-0.5, 5.0e6, 0.01, 0.05, 0.0],  # Melts and would end below melting
                    [-0.5, 1.0e4, 0.01, 0.01, 0.0],  # Too cold to melt
                    [1.0, 5.0e4, 0.01, 0.0, 0.0],  # No ice
                    [-1.0, 0.0, 0.01, 0.01, 0.0],  # No heat
                    [1.0, 0.0, 0.01, 0.01, 0.0],  # No heat
                    [-1.0, 5.0e4, 0.01, 0.01, 0.006],  # Exactly at the snow limit
                    [-1.0, 5.0e4, 0.01, 0.01, 0.0061],  # Covered, freezes
                    [1.0, -5.0e4, 0.01, 0.01, 0.1],  # Covered, melts
                    [0.0, 5.0e4, 0.01, 0.01, 0.1],  # Covered, at the melting temperature
                ]
            ),
            (grid.num_cells - 1, 5),
        )
        # The first cell is outside of the domain
        top_layer = np.vstack([top_layer[:1], top_layer])
        temperature[:, 0] = _TMELT + top_layer[:, 0]
        max_supercooled_water[:, 0] = water[:, 0] = rng.uniform(0.002, 0.01, grid.num_cells)
        water[:, 0] = max_supercooled_water[:, 0] + top_layer[:, 2]
        ice[:, 0] = top_layer[:, 3]
        return dict(
            temperature=_on_layers(data_alloc, temperature),
            soil_water=_on_layers(data_alloc, water),
            soil_ice=_on_layers(data_alloc, ice),
            max_supercooled_water=_on_layers(data_alloc, max_supercooled_water),
            phase_change_heat=_on_cells(data_alloc, top_layer[:, 1]),
            ground_snow=_on_cells(data_alloc, top_layer[:, 4]),
            volumetric_heat_capacity=_on_layers(data_alloc, rng.uniform(1.5e6, 3.0e6, shape)),
            layer_thickness=data_alloc.as_field(_SOIL_DZ, dims.KDim),
            soil_thickness=_on_layers(
                data_alloc, _cycle([1.0, 0.6, 0.0, 1.0, 0.1, 1.0], shape) * _SOIL_DZ
            ),
            porosity=_on_layers(data_alloc, rng.uniform(0.3, 0.6, shape)),
            saturated_matric_potential=_on_layers(data_alloc, matric_potential),
            # On both sides of the lower limit of 1
            clapp_hornberger_exponent=_on_layers(
                data_alloc, _cycle([5.0, 0.5, 1.0, 11.0, 7.0, 3.0], shape)
            ),
            grav=constants.GRAV,
            is_first_step=request.param,
            **_allocate_outputs(
                data_alloc,
                "new_temperature",
                "new_soil_water",
                "new_soil_ice",
                "new_max_supercooled_water",
                "unused_heat",
            ),
            **_domain(grid),
        )


@pytest.mark.single_precision_ready
class TestComputePhaseChangesUnusedHeat(TestComputePhaseChanges):
    # Only the heat of the top layer is used
    OUTPUTS = (stencil_tests.Output("unused_heat", gtslice=(slice(None), 0)),)
    # Rounding of the heat content of the layer
    ABSOLUTE_TOLERANCE = 1.0e-7 if test_utils.wp_is_dp else 3.0e1


@pytest.mark.single_precision_ready
class TestComputeSoilCoefficients(stencil_tests.StencilTest):
    PROGRAM = compute_soil_coefficients
    OUTPUTS = ("acoef", "bcoef")
    RELATIVE_TOLERANCE = 1.0e-13 if test_utils.wp_is_dp else 1.0e-5

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        temperature: np.ndarray,
        volumetric_heat_capacity: np.ndarray,
        heat_conductivity: np.ndarray,
        layer_thickness: np.ndarray,
        dtime: float,
        horizontal_start: int,
        horizontal_end: int,
        **kwargs: Any,
    ) -> dict:
        nsoil = _NUM_LAYERS
        bots = np.cumsum(layer_thickness)
        mids = bots - layer_thickness / 2.0
        a, b = np.zeros_like(temperature), np.zeros_like(temperature)
        for ic in range(horizontal_start, horizontal_end):
            zdz2 = layer_thickness * volumetric_heat_capacity[ic] / dtime
            zdz1 = 1.0 / (mids[1:] - mids[:-1]) * heat_conductivity[ic, :-1]
            t = temperature[ic]
            z1 = zdz2[nsoil - 1] + zdz1[nsoil - 2]
            a[ic, nsoil - 2] = zdz2[nsoil - 1] * t[nsoil - 1] / z1
            b[ic, nsoil - 2] = zdz1[nsoil - 2] / z1
            for k in range(nsoil - 2, 0, -1):
                z1 = 1.0 / (zdz2[k] + zdz1[k - 1] + zdz1[k] * (1.0 - b[ic, k]))
                a[ic, k - 1] = (t[k] * zdz2[k] + zdz1[k] * a[ic, k]) * z1
                b[ic, k - 1] = zdz1[k - 1] * z1
        return dict(acoef=a, bcoef=b)

    @stencil_tests.input_data_fixture
    def input_data(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid) -> dict:
        rng = data_alloc.rng
        shape = (grid.num_cells, _NUM_LAYERS)
        temperature = rng.uniform(250.0, 310.0, shape)
        heat_capacity = rng.uniform(1.5e6, 3.0e6, shape)
        return dict(
            temperature=_on_layers(data_alloc, temperature),
            volumetric_heat_capacity=_on_layers(data_alloc, heat_capacity),
            heat_conductivity=_on_layers(data_alloc, rng.uniform(0.2, 3.0, shape)),
            layer_thickness=data_alloc.as_field(_SOIL_DZ, dims.KDim),
            bottom_temperature=_on_cells(data_alloc, temperature[:, -1]),
            bottom_heat_capacity=_on_cells(data_alloc, heat_capacity[:, -1]),
            bottom_thickness=_SOIL_DZ[-1],
            dtime=_DTIME,
            **_allocate_outputs(data_alloc, "acoef", "bcoef"),
            **(_domain(grid) | dict(vertical_end=_NUM_LAYERS - 1)),
        )


@pytest.mark.single_precision_ready
class TestComputeSnowCoefficients(stencil_tests.StencilTest):
    PROGRAM = compute_snow_coefficients
    OUTPUTS = ("acoef", "bcoef")
    RELATIVE_TOLERANCE = 1.0e-13 if test_utils.wp_is_dp else 1.0e-5

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        temperature: np.ndarray,
        layer_thickness: np.ndarray,
        snow_density: np.ndarray,
        soil_temperature: np.ndarray,
        soil_acoef: np.ndarray,
        soil_bcoef: np.ndarray,
        soil_heat_capacity: np.ndarray,
        soil_heat_conductivity: np.ndarray,
        dtime: float,
        horizontal_start: int,
        horizontal_end: int,
        **kwargs: Any,
    ) -> dict:
        nsnow = _NUM_LAYERS
        a, b = np.zeros_like(temperature), np.zeros_like(temperature)
        for ic in range(horizontal_start, horizontal_end):
            itop = _top_layer(layer_thickness[ic])
            if itop > nsnow:
                continue
            vol_heat_cap, heat_cond = _snow_properties(snow_density[ic])
            # The snow layers and the two upper soil layers
            dz = np.concatenate([layer_thickness[ic], _SOIL_DZ[:2]]).astype(np.float64)
            zmid = np.zeros(nsnow + 2)
            zmid[0] = dz[0] / 2.0
            for k in range(1, nsnow + 2):
                zmid[k] = zmid[k - 1] + 0.5 * (dz[k - 1] + dz[k])
            zdz1, zdz2 = np.zeros(nsnow + 1), np.zeros(nsnow + 1)
            for k in range(itop - 1, nsnow):
                zdz2[k] = vol_heat_cap * dz[k] / dtime
                zdz1[k] = 1.0 / (zmid[k + 1] - zmid[k]) * heat_cond
            zdz2[nsnow] = soil_heat_capacity[ic] * dz[nsnow] / dtime
            zdz1[nsnow] = 1.0 / (zmid[nsnow + 1] - zmid[nsnow]) * soil_heat_conductivity[ic]
            z1 = 1.0 / (zdz2[nsnow] + zdz1[nsnow - 1] + zdz1[nsnow] * (1.0 - soil_bcoef[ic]))
            a[ic, nsnow - 1] = (
                soil_temperature[ic] * zdz2[nsnow] + zdz1[nsnow] * soil_acoef[ic]
            ) * z1
            b[ic, nsnow - 1] = zdz1[nsnow - 1] * z1
            for k in range(nsnow, 1, -1):
                if k > itop:
                    z1 = 1.0 / (zdz2[k - 1] + zdz1[k - 2] + zdz1[k - 1] * (1.0 - b[ic, k - 1]))
                    a[ic, k - 2] = (
                        temperature[ic, k - 1] * zdz2[k - 1] + zdz1[k - 1] * a[ic, k - 1]
                    ) * z1
                    b[ic, k - 2] = zdz1[k - 2] * z1
        return dict(acoef=a, bcoef=b)

    @stencil_tests.input_data_fixture
    def input_data(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid) -> dict:
        rng = data_alloc.rng
        num_cells = grid.num_cells
        soil_bcoef = rng.uniform(0.1, 0.9, num_cells)
        num_snow_layers = _cycle([0, 1, 2, 3, 4, 5, 5], num_cells)
        return dict(
            temperature=_on_layers(data_alloc, rng.uniform(230.0, 273.0, (num_cells, 5))),
            layer_thickness=_on_layers(data_alloc, _snow_layers(num_snow_layers, rng)),
            # Fresh snow at and below the limit, older snow
            snow_density=_on_cells(data_alloc, _cycle([50.0, 100.0, 40.0, 400.0, 51.0], num_cells)),
            soil_temperature=_on_cells(data_alloc, rng.uniform(250.0, 280.0, num_cells)),
            soil_acoef=_on_cells(
                data_alloc, (1.0 - soil_bcoef) * rng.uniform(260.0, 280.0, num_cells)
            ),
            soil_bcoef=_on_cells(data_alloc, soil_bcoef),
            soil_heat_capacity=_on_cells(data_alloc, rng.uniform(1.5e6, 3.0e6, num_cells)),
            soil_heat_conductivity=_on_cells(data_alloc, rng.uniform(0.2, 3.0, num_cells)),
            top_soil_layer_thickness=_SOIL_DZ[0],
            second_soil_layer_thickness=_SOIL_DZ[1],
            dtime=_DTIME,
            **_allocate_outputs(data_alloc, "acoef", "bcoef"),
            **_domain(grid),
        )


def _flux_and_capacity(
    *, t: float, a: float, b: float, heat_cap: float, heat_cond: float, dz: np.ndarray
) -> tuple[float, float]:
    """`grnd_hflx` and `hcap_grnd` from the first of two layers with the thicknesses `dz`."""
    zdz1 = 1.0 / (dz[0] + dz[1] / 2.0 - dz[0] / 2.0) * heat_cond
    zdz2 = heat_cap * dz[0] / _DTIME
    return zdz1 * (a + (b - 1.0) * t), zdz2 * _DTIME + _DTIME * (1.0 - b) * zdz1


def _top_layer_fields(data_alloc: stencil_tests.DataAllocationWrapper, num_cells: int) -> list:
    """Temperature, the two coefficients, heat capacity and heat conductivity of the soil."""
    rng = data_alloc.rng
    bcoef = rng.uniform(0.1, 0.9, num_cells)
    return [
        _on_cells(data_alloc, value)
        for value in (
            rng.uniform(250.0, 280.0, num_cells),
            (1.0 - bcoef) * rng.uniform(260.0, 280.0, num_cells),
            bcoef,
            rng.uniform(1.5e6, 3.0e6, num_cells),
            rng.uniform(0.2, 3.0, num_cells),
        )
    ]


@pytest.mark.single_precision_ready
class TestComputeHeatFluxAndCapacity(stencil_tests.StencilTest):
    PROGRAM = compute_heat_flux_and_capacity
    OUTPUTS = ("heat_flux", "heat_capacity")
    RELATIVE_TOLERANCE = 1.0e-12 if test_utils.wp_is_dp else 1.0e-5
    # The temperatures can be nearly the same
    ABSOLUTE_TOLERANCE = 1.0e-11 if test_utils.wp_is_dp else 1.0e-2

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        temperature: np.ndarray,
        acoef: np.ndarray,
        bcoef: np.ndarray,
        volumetric_heat_capacity: np.ndarray,
        heat_conductivity: np.ndarray,
        horizontal_start: int,
        horizontal_end: int,
        **kwargs: Any,
    ) -> dict:
        flux, capacity = np.zeros_like(temperature), np.zeros_like(temperature)
        for ic in range(horizontal_start, horizontal_end):
            flux[ic], capacity[ic] = _flux_and_capacity(
                t=temperature[ic],
                a=acoef[ic],
                b=bcoef[ic],
                heat_cap=volumetric_heat_capacity[ic],
                heat_cond=heat_conductivity[ic],
                dz=_SOIL_DZ[:2],
            )
        return dict(heat_flux=flux, heat_capacity=capacity)

    @stencil_tests.input_data_fixture
    def input_data(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid) -> dict:
        temperature, acoef, bcoef, heat_capacity, heat_conductivity = _top_layer_fields(
            data_alloc, grid.num_cells
        )
        return dict(
            temperature=temperature,
            acoef=acoef,
            bcoef=bcoef,
            volumetric_heat_capacity=heat_capacity,
            heat_conductivity=heat_conductivity,
            layer_thickness=_SOIL_DZ[0],
            second_layer_thickness=_SOIL_DZ[1],
            dtime=_DTIME,
            heat_flux=data_alloc.zero_field(dims.CellDim),
            heat_capacity=data_alloc.zero_field(dims.CellDim),
            **_domain(grid, vertical_end=None),
        )


@pytest.mark.single_precision_ready
class TestComputeHeatFluxAndCapacityWithSnow(stencil_tests.StencilTest):
    PROGRAM = compute_heat_flux_and_capacity_with_snow
    OUTPUTS = ("heat_flux", "heat_capacity")
    RELATIVE_TOLERANCE = 1.0e-12 if test_utils.wp_is_dp else 1.0e-5
    # The temperatures can be nearly the same
    ABSOLUTE_TOLERANCE = 1.0e-11 if test_utils.wp_is_dp else 1.0e-2

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        soil_temperature: np.ndarray,
        soil_acoef: np.ndarray,
        soil_bcoef: np.ndarray,
        soil_heat_capacity: np.ndarray,
        soil_heat_conductivity: np.ndarray,
        snow_temperature: np.ndarray,
        snow_acoef: np.ndarray,
        snow_bcoef: np.ndarray,
        ground_snow: np.ndarray,
        snow_density: np.ndarray,
        ground_snow_fraction: np.ndarray,
        horizontal_start: int,
        horizontal_end: int,
        **kwargs: Any,
    ) -> dict:
        flux, capacity = np.zeros_like(soil_temperature), np.zeros_like(soil_temperature)
        for ic in range(horizontal_start, horizontal_end):
            snow_depth = _snow_depth(ground_snow[ic], snow_density[ic], ground_snow_fraction[ic])
            for isnow in range(_NUM_LAYERS, 0, -1):
                if snow_depth > 0.0:
                    snow_depth = snow_depth - min(snow_depth, _SNOW_DZ[isnow - 1])
            if snow_depth > _SNOW_DEPTH_MIN:
                heat_cap, heat_cond = _snow_properties(snow_density[ic])
                flux[ic], capacity[ic] = _flux_and_capacity(
                    t=snow_temperature[ic],
                    a=snow_acoef[ic],
                    b=snow_bcoef[ic],
                    heat_cap=heat_cap,
                    heat_cond=heat_cond,
                    dz=_SNOW_DZ[:2],
                )
            else:
                flux[ic], capacity[ic] = _flux_and_capacity(
                    t=soil_temperature[ic],
                    a=soil_acoef[ic],
                    b=soil_bcoef[ic],
                    heat_cap=soil_heat_capacity[ic],
                    heat_cond=soil_heat_conductivity[ic],
                    dz=_SOIL_DZ[:2],
                )
        return dict(heat_flux=flux, heat_capacity=capacity)

    @stencil_tests.input_data_fixture
    def input_data(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid) -> dict:
        num_cells = grid.num_cells
        soil = _top_layer_fields(data_alloc, num_cells)
        snow = _top_layer_fields(data_alloc, num_cells)
        # Without layers, within the layers, deeper than the layers by less and more than 2 cm
        depth = _cycle([0.0, 0.01, 0.1, 0.25, 0.26, 0.28, 5.0, 5.0, 5.0], num_cells)
        density = _cycle([50.0, 100.0, 40.0, 400.0], num_cells)
        fraction = _cycle([1.0, 0.5, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.3], num_cells)
        return dict(
            soil_temperature=soil[0],
            soil_acoef=soil[1],
            soil_bcoef=soil[2],
            soil_heat_capacity=soil[3],
            soil_heat_conductivity=soil[4],
            snow_temperature=snow[0],
            snow_acoef=snow[1],
            snow_bcoef=snow[2],
            ground_snow=_on_cells(data_alloc, depth * density / _RHOH2O),
            snow_density=_on_cells(data_alloc, density),
            ground_snow_fraction=_on_cells(data_alloc, fraction),
            top_soil_layer_thickness=_SOIL_DZ[0],
            second_soil_layer_thickness=_SOIL_DZ[1],
            top_snow_layer_thickness=_SNOW_DZ[0],
            second_snow_layer_thickness=_SNOW_DZ[1],
            full_snow_depth=ta.wpfloat(_SNOW_DZ.sum()),
            dtime=_DTIME,
            heat_flux=data_alloc.zero_field(dims.CellDim),
            heat_capacity=data_alloc.zero_field(dims.CellDim),
            **_domain(grid, vertical_end=None),
        )


@pytest.mark.single_precision_ready
class TestCopyFieldOnCells(stencil_tests.StencilTest):
    PROGRAM = copy_field_on_cells
    OUTPUTS = ("output_field",)

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        field: np.ndarray,
        horizontal_start: int,
        horizontal_end: int,
        **kwargs: Any,
    ) -> dict:
        output_field = np.zeros_like(field)
        output_field[horizontal_start:horizontal_end] = field[horizontal_start:horizontal_end]
        return dict(output_field=output_field)

    @stencil_tests.input_data_fixture
    def input_data(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid) -> dict:
        return dict(
            field=data_alloc.random_field(dims.CellDim, dtype=ta.wpfloat),
            output_field=data_alloc.zero_field(dims.CellDim),
            **_domain(grid, vertical_end=None),
        )
