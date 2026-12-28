# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
"""Parameters and initial state of the land from external parameters and the IFS analysis."""

from __future__ import annotations

import dataclasses
import math
from types import ModuleType
from typing import TYPE_CHECKING, Final

import gt4py.next as gtx

from icon4py.model.atmosphere.subgrid_scale_physics.jsbach import constants, jsbach_states
from icon4py.model.common import constants as phy_const, dimension as dims, type_alias as ta
from icon4py.model.common.utils import data_allocation as data_alloc


if TYPE_CHECKING:
    import gt4py.next.typing as gtx_typing

    from icon4py.model.atmosphere.subgrid_scale_physics.jsbach import config as jsbach_config


#: Lower boundaries of the soil layers in the IFS analysis [m]
_IFS_LAYER_BOTTOMS: Final = (0.07, 0.28, 1.0, 2.89)

#: Reduces the saturated conductivity to its mean over the profile
_CONDUCTIVITY_PROFILE_FACTOR: Final = 0.432332


@dataclasses.dataclass(frozen=True)
class _TextureParameter:
    """The value of a soil parameter for each soil type."""

    sand: float
    silt: float
    clay: float


_POROSITY: Final = _TextureParameter(sand=0.364, silt=0.455, clay=0.507)
_FIELD_CAPACITY: Final = _TextureParameter(sand=0.196, silt=0.340, clay=0.463)
_SATURATED_CONDUCTIVITY: Final = _TextureParameter(sand=4.79e-5, silt=5.31e-6, clay=8.50e-8)
_WILTING_POINT: Final = _TextureParameter(sand=0.042, silt=0.11, clay=0.257)
_RESIDUAL_WATER: Final = _TextureParameter(sand=0.020, silt=0.015, clay=0.090)
_PORE_SIZE_INDEX: Final = _TextureParameter(sand=0.35, silt=0.2, clay=0.13)
_CLAPP_HORNBERGER_EXPONENT: Final = _TextureParameter(sand=3.39, silt=4.98, clay=10.38)
_MATRIC_POTENTIAL: Final = _TextureParameter(sand=-0.04729, silt=-0.45425, clay=-0.633)
_HEAT_CAPACITY: Final = _TextureParameter(sand=1.93e6, silt=2.25e6, clay=2.48e6)
_HEAT_CONDUCTIVITY: Final = _TextureParameter(sand=1.6791, silt=1.665, clay=1.6616)


@dataclasses.dataclass(frozen=True)
class SoilTexture:
    """Fractions of the soil types in the upper and in the deep soil."""

    sand: data_alloc.NDArray
    silt: data_alloc.NDArray
    clay: data_alloc.NDArray
    deep_sand: data_alloc.NDArray
    deep_silt: data_alloc.NDArray
    deep_clay: data_alloc.NDArray


@dataclasses.dataclass(frozen=True)
class ExternalParameters:
    """
    What the land reads from the external parameter files, on cells.

    Missing values are already replaced. The monthly fields start with December of the year
    before and end with January of the year after.
    """

    texture: SoilTexture
    soil_depth: data_alloc.NDArray
    root_depth: data_alloc.NDArray
    orography_stddev: data_alloc.NDArray
    momentum_roughness_length: data_alloc.NDArray
    background_albedo: data_alloc.NDArray
    forest_fraction: data_alloc.NDArray
    max_vegetation_fraction: data_alloc.NDArray
    monthly_leaf_area_index: data_alloc.NDArray
    monthly_vegetation_fraction: data_alloc.NDArray


@dataclasses.dataclass(frozen=True)
class IfsLandAnalysis:
    """The land fields of the IFS analysis. The soil fields have the four IFS layers."""

    soil_temperature: data_alloc.NDArray
    soil_moisture_index: data_alloc.NDArray
    snow: data_alloc.NDArray
    """[m] water equivalent"""


def compute_tile_fractions(
    *,
    not_ocean_fraction: data_alloc.NDArray,
    land_fraction: data_alloc.NDArray,
    lake_fraction: data_alloc.NDArray,
    glacier_fraction: data_alloc.NDArray,
    vegetation_fraction: data_alloc.NDArray,
    allocator: gtx_typing.Allocator | None,
) -> jsbach_states.TileFractions:
    """
    Multiply the fractions of the file, which are relative to the parent tile.

    Port of `Init_fractions_on_tile` in `mo_jsb_tile.f90`.
    """
    xp = data_alloc.import_array_ns(allocator)

    def multiply(fraction: data_alloc.NDArray, parent: data_alloc.NDArray) -> data_alloc.NDArray:
        return xp.maximum(0.0, fraction * parent)

    land = multiply(land_fraction, not_ocean_fraction)
    return jsbach_states.TileFractions(
        lake=_as_cell_field(multiply(lake_fraction, not_ocean_fraction), allocator),
        glacier=_as_cell_field(multiply(glacier_fraction, land), allocator),
        vegetation=_as_cell_field(multiply(vegetation_fraction, land), allocator),
    )


def compute_vegetation_parameters(
    *,
    external_parameters: ExternalParameters,
    soil_layers: jsbach_states.SoilLayers,
    config: jsbach_config.JsbachConfig,
    characteristic_length: float,
    allocator: gtx_typing.Allocator | None,
) -> jsbach_states.VegetationParameters:
    """
    Compute the soil parameters from the soil texture, and the depths of soil and roots.

    Port of `hydro_init_bc` in `mo_hydro_init.f90`, `sse_init_bc` in `mo_sse_init.f90` and the limit
    of the roughness length in `turb_read_init_vars` in `mo_turb_init.f90`.
    """
    xp = data_alloc.import_array_ns(allocator)
    texture = external_parameters.texture
    soil_depth = external_parameters.soil_depth
    field_capacity = _compute_from_texture(texture, _FIELD_CAPACITY, xp)

    # The roots reach 0.2 m of water at field capacity, if the soil is deep enough
    has_capacity = field_capacity > 1.0e-10
    root_depth = xp.where(
        has_capacity,
        xp.maximum(
            external_parameters.root_depth, 0.2 / xp.where(has_capacity, field_capacity, 1.0)
        ),
        0.0,
    )
    root_depth = xp.minimum(root_depth, soil_depth)
    layer_thickness = soil_layers.soil_layer_thickness.ndarray

    roughness_length = external_parameters.momentum_roughness_length
    if config.max_initial_roughness_length > 0.0:
        roughness_length = xp.minimum(roughness_length, config.max_initial_roughness_length)

    cell_fields = {
        "soil_depth": soil_depth,
        "porosity": _compute_from_texture(texture, _POROSITY, xp),
        "field_capacity": field_capacity,
        "wilting_point": _compute_from_texture(texture, _WILTING_POINT, xp),
        "residual_water": _compute_from_texture(texture, _RESIDUAL_WATER, xp),
        "saturated_conductivity": _compute_from_texture(texture, _SATURATED_CONDUCTIVITY, xp)
        * _CONDUCTIVITY_PROFILE_FACTOR,
        "saturated_matric_potential": _compute_from_texture(texture, _MATRIC_POTENTIAL, xp),
        "clapp_hornberger_exponent": _compute_from_texture(texture, _CLAPP_HORNBERGER_EXPONENT, xp),
        "pore_size_index": _compute_from_texture(texture, _PORE_SIZE_INDEX, xp),
        "dry_soil_heat_capacity": _compute_from_texture(texture, _HEAT_CAPACITY, xp),
        "dry_soil_heat_conductivity": _compute_from_texture(texture, _HEAT_CONDUCTIVITY, xp),
        "orography_stddev": external_parameters.orography_stddev,
        "steepness": _compute_steepness(
            external_parameters.orography_stddev, characteristic_length=characteristic_length, xp=xp
        ),
        "momentum_roughness_length": roughness_length,
        "background_albedo": external_parameters.background_albedo,
        "forest_fraction": external_parameters.forest_fraction,
        "max_vegetation_fraction": external_parameters.max_vegetation_fraction,
    }
    return jsbach_states.VegetationParameters(
        soil_layer_thickness=_as_cell_k_field(
            _distribute_over_layers(soil_depth, layer_thickness, xp), allocator
        ),
        root_layer_thickness=_as_cell_k_field(
            _distribute_over_layers(root_depth, layer_thickness, xp), allocator
        ),
        monthly_leaf_area_index=_as_cell_k_field(
            external_parameters.monthly_leaf_area_index, allocator
        ),
        monthly_vegetation_fraction=_as_cell_k_field(
            external_parameters.monthly_vegetation_fraction, allocator
        ),
        **{name: _as_cell_field(values, allocator) for name, values in cell_fields.items()},
    )


def compute_initial_tile_states(
    *,
    analysis: IfsLandAnalysis,
    parameters: jsbach_states.VegetationParameters,
    soil_layers: jsbach_states.SoilLayers,
    allocator: gtx_typing.Allocator | None,
) -> jsbach_states.TileStates:
    """
    Compute the soil temperature, water and ice and the snow. Lakes start without ice.

    Port of `sse_init_ic` and `init_soil_properties` in `mo_sse_init.f90`, `hydro_init_ic` in
    `mo_hydro_init.f90` and `rad_init_ic` in `mo_rad_init.f90`. The other initial values are
    those of the `Add_var` calls in the `mo_<process>_memory_class.f90` modules.
    """
    xp = data_alloc.import_array_ns(allocator)
    layer_thickness = soil_layers.soil_layer_thickness.ndarray
    soil_temperature = _interpolate_to_soil_layers(analysis.soil_temperature, layer_thickness, xp)
    soil_water, soil_ice = _compute_soil_water_and_ice(
        soil_moisture_index=_interpolate_to_soil_layers(
            analysis.soil_moisture_index, layer_thickness, xp
        ),
        temperature=soil_temperature,
        parameters=parameters,
        layer_thickness=layer_thickness,
        xp=xp,
    )
    num_cells, num_layers = soil_temperature.shape

    def on_cells(value: float) -> gtx.Field:
        return _as_cell_field(xp.full(num_cells, value, dtype=ta.wpfloat), allocator)

    def on_layers(value: float) -> gtx.Field:
        return _as_cell_k_field(
            xp.full((num_cells, num_layers), value, dtype=ta.wpfloat), allocator
        )

    def land_fields() -> dict[str, gtx.Field]:
        return {
            "surface_temperature": _as_cell_field(soil_temperature[:, 0], allocator),
            "ground_snow_fraction": on_cells(0.0),
            "ground_heat_flux": on_cells(10.0),
            "ground_heat_capacity": on_cells(1.3e5),
            "air_humidity_factor": on_cells(0.5),
            "surface_humidity_factor": on_cells(0.5),
            "soil_temperature": _as_cell_k_field(soil_temperature, allocator),
            "soil_temperature_acoef": on_layers(0.0),
            "soil_temperature_bcoef": on_layers(0.0),
        }

    melting_temperature = phy_const.PhysicsConstants.tmelt.value
    return jsbach_states.TileStates(
        lake=jsbach_states.LakeState(
            surface_temperature=on_cells(280.0),
            water_temperature=on_cells(280.0),
            ice_temperature=on_cells(melting_temperature),
            ice_fraction=on_cells(0.0),
            ice_thickness=on_cells(0.0),
            ice_snow=on_cells(0.0),
            ice_conductive_heat_flux=on_cells(0.0),
            ice_formation_heat_flux=on_cells(0.0),
            ice_melt_heat_flux=on_cells(0.0),
            water_latent_heat_flux=on_cells(0.0),
            ice_latent_heat_flux=on_cells(0.0),
            water_sensible_heat_flux=on_cells(0.0),
            ice_sensible_heat_flux=on_cells(0.0),
            ice_albedo=on_cells(0.6),
            albedo=on_cells(constants.LAKE_WATER_ALBEDO),
        ),
        glacier=jsbach_states.GlacierState(
            **land_fields(),
            visible_albedo=on_cells(0.89),
            near_infrared_albedo=on_cells(0.72),
            glacier_water=on_cells(20.0),
        ),
        vegetation=jsbach_states.VegetationState(
            **land_fields(),
            visible_albedo=on_cells(0.1),
            near_infrared_albedo=on_cells(0.3),
            transpiration_humidity_factor=on_cells(0.0),
            residual_phase_change_heat=on_cells(0.0),
            skin_water=on_cells(0.0),
            canopy_snow=on_cells(0.0),
            ground_snow=_as_cell_field(analysis.snow, allocator),
            snow_density=on_cells(constants.SnowConstants.min_density.value),
            soil_water=_as_cell_k_field(soil_water, allocator),
            soil_ice=_as_cell_k_field(soil_ice, allocator),
            max_supercooled_water=on_layers(0.0),
            snow_layer_thickness=on_layers(0.0),
            snow_temperature=on_layers(melting_temperature),
            snow_temperature_acoef=on_layers(0.0),
            snow_temperature_bcoef=on_layers(0.0),
        ),
    )


def _as_cell_field(values: data_alloc.NDArray, allocator: gtx_typing.Allocator | None) -> gtx.Field:
    return gtx.as_field(
        (dims.CellDim,),
        values,  # type: ignore[arg-type]  # type "ndarray[Any, Any]" to "NDArrayObject"
        dtype=ta.wpfloat,
        allocator=allocator,
    )


def _as_cell_k_field(
    values: data_alloc.NDArray, allocator: gtx_typing.Allocator | None
) -> gtx.Field:
    return gtx.as_field(
        (dims.CellDim, dims.KDim),
        values,  # type: ignore[arg-type]  # type "ndarray[Any, Any]" to "NDArrayObject"
        dtype=ta.wpfloat,
        allocator=allocator,
    )


def _compute_from_texture(
    texture: SoilTexture, parameter: _TextureParameter, xp: ModuleType
) -> data_alloc.NDArray:
    """
    Average the values of the soil types over the upper and the deep soil.

    Port of `soil_init_from_texture` in `mo_util.f90`.
    """
    values = (
        (texture.sand + texture.deep_sand) * 0.5 * parameter.sand
        + (texture.silt + texture.deep_silt) * 0.5 * parameter.silt
        + (texture.clay + texture.deep_clay) * 0.5 * parameter.clay
    )
    # The fractions do not always add up to one
    return xp.clip(values, min(dataclasses.astuple(parameter)), max(dataclasses.astuple(parameter)))


def _compute_steepness(
    orography_stddev: data_alloc.NDArray, *, characteristic_length: float, xp: ModuleType
) -> data_alloc.NDArray:
    """
    Compute the parameter of the subgrid slope distribution.

    Port of `calc_orographic_features` in `mo_hydro_process.f90`.
    """
    # Truncated to an integer as in ICON
    num_latitudes = int(math.pi * phy_const.EARTH_RADIUS / characteristic_length)
    max_stddev = 1000.0 * 64.0 / num_latitudes
    return xp.clip(
        xp.maximum(0.0, orography_stddev - 100.0) / (orography_stddev + max_stddev), 0.01, 0.5
    )


def _distribute_over_layers(
    depth: data_alloc.NDArray, layer_thickness: data_alloc.NDArray, xp: ModuleType
) -> data_alloc.NDArray:
    """
    Compute the part of each layer that is above `depth`.

    Port of `soil_depth_to_layers_2d` in `mo_util.f90`.
    """
    bottom = xp.cumsum(layer_thickness)
    top = xp.concatenate((xp.zeros(1), bottom[:-1]))
    depth = depth[:, xp.newaxis]
    return xp.where(depth >= bottom, layer_thickness, xp.where(depth > top, depth - top, 0.0))


def _interpolate_to_soil_layers(
    ifs_values: data_alloc.NDArray, layer_thickness: data_alloc.NDArray, xp: ModuleType
) -> data_alloc.NDArray:
    """
    Average the IFS layers over each soil layer. The lowest IFS layer reaches to the bottom.

    Port of `ifs2soil` in `mo_util.f90`. An IFS layer that lies in a soil layer counts fully if
    their upper boundaries differ, and not with its thickness.
    """
    bottoms = [0.0, *data_alloc.as_numpy(xp.cumsum(layer_thickness)).tolist()]
    ifs_bottoms = [0.0, *_IFS_LAYER_BOTTOMS, bottoms[-1]]
    values = xp.zeros((ifs_values.shape[0], len(bottoms) - 1), dtype=ta.wpfloat)
    for layer in range(len(bottoms) - 1):
        top, bottom = bottoms[layer], bottoms[layer + 1]
        total_weight = 0.0
        for ifs_layer in range(len(ifs_bottoms) - 1):
            ifs_top, ifs_bottom = ifs_bottoms[ifs_layer], ifs_bottoms[ifs_layer + 1]
            if ifs_bottom <= top or ifs_top > bottom:
                continue
            if ifs_bottom > bottom:
                weight = (bottom - ifs_top) / (bottom - top)
            elif ifs_top > top:
                weight = 1.0
            else:
                weight = (ifs_bottom - top) / (bottom - top)
            total_weight += weight
            values[:, layer] += weight * ifs_values[:, min(ifs_layer, ifs_values.shape[1] - 1)]
        values[:, layer] /= total_weight
    return values


def _compute_soil_water_and_ice(
    *,
    soil_moisture_index: data_alloc.NDArray,
    temperature: data_alloc.NDArray,
    parameters: jsbach_states.VegetationParameters,
    layer_thickness: data_alloc.NDArray,
    xp: ModuleType,
) -> tuple[data_alloc.NDArray, data_alloc.NDArray]:
    """Convert the index, 0 at the wilting point and 1 at field capacity, and freeze the water."""
    constants_ = phy_const.PhysicsConstants
    melting_temperature = constants_.tmelt.value

    def on_layers(field: gtx.Field) -> data_alloc.NDArray:
        return field.ndarray[:, xp.newaxis]

    thickness = parameters.soil_layer_thickness.ndarray
    max_water = on_layers(parameters.porosity) * thickness
    water_at_field_capacity = on_layers(parameters.field_capacity) * thickness
    water_at_wilting_point = on_layers(parameters.wilting_point) * thickness
    water = xp.where(
        # Missing in the analysis
        soil_moisture_index < -999.0,
        0.5 * (water_at_wilting_point + water_at_field_capacity),
        xp.clip(
            soil_moisture_index * (water_at_field_capacity - water_at_wilting_point)
            + water_at_wilting_point,
            0.0,
            max_water,
        ),
    )

    supercooling: data_alloc.NDArray = melting_temperature - temperature
    is_supercooled = supercooling > 1.0e-10
    relative_potential = (
        constants_.lh_fusion.value
        * xp.where(is_supercooled, supercooling, 1.0)
        / xp.maximum(
            1.0e-10,
            phy_const.GRAV * temperature * -on_layers(parameters.saturated_matric_potential),
        )
    )
    max_supercooled_water = xp.where(
        is_supercooled,
        max_water
        * relative_potential
        ** (-1.0 / xp.maximum(1.0, on_layers(parameters.clapp_hornberger_exponent))),
        0.0,
    )
    max_ice_from_cooling = (
        layer_thickness
        * on_layers(parameters.dry_soil_heat_capacity)
        * supercooling
        / (constants_.lh_fusion.value * constants_.water_density.value)
    )
    ice = xp.where(
        (supercooling > 0.0) & (water > max_supercooled_water),
        xp.minimum(water - max_supercooled_water, max_ice_from_cooling),
        0.0,
    )
    return water - ice, ice
