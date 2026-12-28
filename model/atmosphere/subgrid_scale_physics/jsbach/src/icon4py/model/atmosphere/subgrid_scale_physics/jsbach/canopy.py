# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
from __future__ import annotations

import math
import typing

import gt4py.next as gtx

from icon4py.model.atmosphere.subgrid_scale_physics.jsbach import (
    config as jsbach_config,
    jsbach_states,
)
from icon4py.model.atmosphere.subgrid_scale_physics.jsbach.stencils import canopy_stencils
from icon4py.model.common import dimension as dims, model_backends, type_alias as ta
from icon4py.model.common.grid import horizontal as h_grid
from icon4py.model.common.model_options import setup_program
from icon4py.model.common.utils import data_allocation as data_alloc


if typing.TYPE_CHECKING:
    import gt4py.next.typing as gtx_typing

    from icon4py.model.common import field_type_aliases as fa
    from icon4py.model.common.grid import base as base_grid


class Canopy:
    """
    The factors that scale the humidity of the air and of the surface in the next step.

    Port of `update_canopy_cond_unstressed`, `update_water_stress` and
    `update_canopy_cond_stressed` in `mo_hydro_interface.f90` and of `update_humidity_scaling`
    in `mo_turb_interface.f90`.
    """

    def __init__(
        self,
        *,
        grid: base_grid.Grid,
        num_soil_layers: int,
        config: jsbach_config.JsbachConfig,
        backend: model_backends.BackendLike,
    ) -> None:
        self._allocate_local_fields(grid, num_soil_layers, model_backends.get_allocator(backend))

        cell_domain = h_grid.domain(dims.CellDim)
        horizontal_sizes = {
            "horizontal_start": grid.start_index(cell_domain(h_grid.Zone.NUDGING)),
            "horizontal_end": grid.end_index(cell_domain(h_grid.Zone.LOCAL)),
        }
        vertical_sizes = {
            "vertical_start": gtx.int32(0),
            "vertical_end": gtx.int32(num_soil_layers),
        }
        self._compute_root_depth = setup_program(
            backend=backend,
            program=canopy_stencils.compute_root_depth,
            horizontal_sizes=horizontal_sizes,
            vertical_sizes=vertical_sizes,
        )
        self._compute_root_zone_water = setup_program(
            backend=backend,
            program=canopy_stencils.compute_root_zone_water,
            horizontal_sizes=horizontal_sizes,
            vertical_sizes=vertical_sizes,
        )
        self._compute_canopy_conductance = setup_program(
            backend=backend,
            program=canopy_stencils.compute_canopy_conductance,
            constant_args={
                "critical_soil_water_fraction": config.critical_soil_water_fraction,
                "wilting_soil_water_fraction": config.wilting_soil_water_fraction,
            },
            horizontal_sizes=horizontal_sizes,
        )
        self._compute_humidity_factors = setup_program(
            backend=backend,
            program=canopy_stencils.compute_humidity_factors,
            constant_args={
                "wilting_soil_water_fraction": config.wilting_soil_water_fraction,
                "pi": ta.wpfloat(math.pi),
            },
            horizontal_sizes=horizontal_sizes,
        )
        self._set_glacier_humidity_factors = setup_program(
            backend=backend,
            program=canopy_stencils.set_glacier_humidity_factors,
            horizontal_sizes=horizontal_sizes,
        )

    def _allocate_local_fields(
        self,
        grid: base_grid.Grid,
        num_soil_layers: int,
        allocator: gtx_typing.Allocator | None,
    ) -> None:
        def allocate_column() -> fa.CellKField[ta.wpfloat]:
            return gtx.constructors.zeros(
                {dims.CellDim: (0, grid.num_cells), dims.KDim: (0, num_soil_layers)},
                dtype=ta.wpfloat,
                allocator=allocator,
            )

        self._accumulated_root_depth = allocate_column()
        self._accumulated_available_water = allocate_column()
        self._accumulated_max_available_water = allocate_column()
        self._canopy_conductance = data_alloc.zero_field(grid, dims.CellDim, allocator=allocator)

        last_layer = dims.KDim(num_soil_layers - 1)
        self._root_depth = self._accumulated_root_depth[last_layer]
        self._available_water = self._accumulated_available_water[last_layer]
        self._max_available_water = self._accumulated_max_available_water[last_layer]

    def run_glacier(self, *, new_state: jsbach_states.GlacierState) -> None:
        """Set the factors to one, since the surface is saturated."""
        self._set_glacier_humidity_factors(
            air_humidity_factor=new_state.air_humidity_factor,
            surface_humidity_factor=new_state.surface_humidity_factor,
        )

    def run_vegetation(
        self,
        *,
        forcing: jsbach_states.AtmosphericForcing,
        parameters: jsbach_states.VegetationParameters,
        state: jsbach_states.VegetationState,
        phenology: jsbach_states.Phenology,
        exchange: jsbach_states.SurfaceExchange,
        soil_properties: jsbach_states.SoilProperties,
        balance: jsbach_states.LandBalance,
        fractions: jsbach_states.VegetationFractions,
        new_state: jsbach_states.VegetationState,
    ) -> None:
        """
        Compute the factors from the new soil water and the old surface temperature.

        The fractions are those after the surface hydrology.
        """
        self._compute_root_depth(
            root_layer_thickness=parameters.root_layer_thickness,
            root_depth=self._accumulated_root_depth,
        )
        self._compute_root_zone_water(
            soil_water=new_state.soil_water,
            soil_ice=new_state.soil_ice,
            max_supercooled_water=new_state.max_supercooled_water,
            field_capacity=soil_properties.field_capacity,
            soil_layer_thickness=parameters.soil_layer_thickness,
            root_depth=self._root_depth,
            available_water=self._accumulated_available_water,
            max_available_water=self._accumulated_max_available_water,
        )
        self._compute_canopy_conductance(
            leaf_area_index=phenology.leaf_area_index,
            photosynthetically_active_down=forcing.photosynthetically_active_down,
            available_water=self._available_water,
            max_available_water=self._max_available_water,
            surface_temperature=state.surface_temperature,
            surface_pressure=forcing.surface_pressure,
            air_specific_humidity=forcing.specific_humidity,
            canopy_conductance=self._canopy_conductance,
        )
        top_layer = dims.KDim(0)
        self._compute_humidity_factors(
            vegetation_fraction=phenology.vegetation_fraction,
            snow_fraction=fractions.snow,
            wet_fraction=fractions.wet,
            available_water=self._available_water,
            max_available_water=self._max_available_water,
            canopy_conductance=self._canopy_conductance,
            heat_drag_coefficient=exchange.heat_drag_coefficient,
            wind_speed=forcing.wind_speed,
            top_soil_water=new_state.soil_water[top_layer],
            top_residual_water=soil_properties.residual_water[top_layer],
            top_porosity=soil_properties.porosity[top_layer],
            top_soil_layer_thickness=parameters.soil_layer_thickness[top_layer],
            saturation_humidity=balance.saturation_humidity,
            air_specific_humidity=forcing.specific_humidity,
            air_humidity_factor=new_state.air_humidity_factor,
            surface_humidity_factor=new_state.surface_humidity_factor,
            transpiration_humidity_factor=new_state.transpiration_humidity_factor,
        )
