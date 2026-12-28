# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
from __future__ import annotations

import typing

import gt4py.next as gtx

from icon4py.model.atmosphere.subgrid_scale_physics.jsbach import (
    config as jsbach_config,
    jsbach_states,
)
from icon4py.model.atmosphere.subgrid_scale_physics.jsbach.stencils import (
    surface_hydrology_stencils as hydrology_stencils,
)
from icon4py.model.common import dimension as dims, model_backends, type_alias as ta
from icon4py.model.common.grid import horizontal as h_grid
from icon4py.model.common.model_options import setup_program
from icon4py.model.common.utils import data_allocation as data_alloc


if typing.TYPE_CHECKING:
    import gt4py.next.typing as gtx_typing

    from icon4py.model.common import field_type_aliases as fa
    from icon4py.model.common.grid import base as base_grid


class SurfaceHydrology:
    """
    The snow and the water on the surface, the infiltration and the runoff.

    Port of `update_surface_hydrology` in `mo_hydro_interface.f90`.
    """

    def __init__(
        self,
        *,
        grid: base_grid.Grid,
        num_layers: int,
        config: jsbach_config.JsbachConfig,
        backend: model_backends.BackendLike,
    ) -> None:
        self._allocate_local_fields(
            grid=grid, num_layers=num_layers, allocator=model_backends.get_allocator(backend)
        )

        cell_domain = h_grid.domain(dims.CellDim)
        horizontal_sizes = {
            "horizontal_start": grid.start_index(cell_domain(h_grid.Zone.NUDGING)),
            "horizontal_end": grid.end_index(cell_domain(h_grid.Zone.LOCAL)),
        }
        self._compute_column_means_and_sums = setup_program(
            backend=backend,
            program=hydrology_stencils.compute_column_means_and_sums,
            horizontal_sizes=horizontal_sizes,
            vertical_sizes={
                "vertical_start": gtx.int32(0),
                "vertical_end": gtx.int32(num_layers),
            },
        )
        self._compute_snow = setup_program(
            backend=backend,
            program=hydrology_stencils.compute_snow,
            constant_args={"max_skin_water": config.max_skin_water},
            horizontal_sizes=horizontal_sizes,
        )
        self._compute_snow_density = setup_program(
            backend=backend,
            program=hydrology_stencils.compute_snow_density,
            horizontal_sizes=horizontal_sizes,
        )
        self._compute_surface_water = setup_program(
            backend=backend,
            program=hydrology_stencils.compute_surface_water,
            constant_args={"max_skin_water": config.max_skin_water},
            horizontal_sizes=horizontal_sizes,
        )
        self._compute_runoff_without_soil = setup_program(
            backend=backend,
            program=hydrology_stencils.compute_runoff_without_soil,
            horizontal_sizes=horizontal_sizes,
        )
        self._compute_glacier_water = setup_program(
            backend=backend,
            program=hydrology_stencils.compute_glacier_water,
            horizontal_sizes=horizontal_sizes,
        )

    def _allocate_local_fields(
        self, *, grid: base_grid.Grid, num_layers: int, allocator: gtx_typing.Allocator | None
    ) -> None:
        def allocate() -> fa.CellField[ta.wpfloat]:
            return data_alloc.zero_field(grid, dims.CellDim, allocator=allocator)

        def allocate_on_layers() -> fa.CellKField[ta.wpfloat]:
            return gtx.constructors.zeros(
                {
                    dims.CellDim: (0, grid.num_cells),
                    dims.KDim: (0, num_layers),
                },
                dtype=ta.wpfloat,
                allocator=allocator,
            )

        self._lowest_layer = dims.KDim(num_layers - 1)
        self._mean_snow_temperature = allocate_on_layers()
        self._root_zone_water = allocate_on_layers()
        self._root_zone_capacity = allocate_on_layers()
        self._canopy_melt = allocate()
        self._ground_melt = allocate()
        self._snow_deficit = allocate()

    def run_glacier(
        self,
        *,
        forcing: jsbach_states.AtmosphericForcing,
        fluxes: jsbach_states.SurfaceFluxes,
        balance: jsbach_states.LandBalance,
        state: jsbach_states.GlacierState,
        dtime: ta.wpfloat,
        new_state: jsbach_states.GlacierState,
        runoff: jsbach_states.SurfaceRunoff,
    ) -> None:
        """Compute the glacier water and the runoff, which does not have the melt, as in ICON."""
        self._compute_glacier_water(
            glacier_water=state.glacier_water,
            snow=forcing.snow,
            potential_evaporation=fluxes.potential_evaporation,
            phase_change_heat=balance.phase_change_heat,
            dtime=dtime,
            new_glacier_water=new_state.glacier_water,
        )
        self._run_without_soil(forcing=forcing, fluxes=fluxes, runoff=runoff)

    def run_lake(
        self,
        *,
        forcing: jsbach_states.AtmosphericForcing,
        fluxes: jsbach_states.LakeFluxes,
        runoff: jsbach_states.SurfaceRunoff,
    ) -> None:
        self._run_without_soil(forcing=forcing, fluxes=fluxes, runoff=runoff)

    def run_vegetation(
        self,
        *,
        forcing: jsbach_states.AtmosphericForcing,
        parameters: jsbach_states.VegetationParameters,
        phenology: jsbach_states.Phenology,
        soil_properties: jsbach_states.SoilProperties,
        fractions: jsbach_states.VegetationFractions,
        fluxes: jsbach_states.VegetationFluxes,
        balance: jsbach_states.LandBalance,
        state: jsbach_states.VegetationState,
        dtime: ta.wpfloat,
        new_state: jsbach_states.VegetationState,
        surface_water: jsbach_states.VegetationSurfaceWater,
    ) -> None:
        """Compute snow and skin water of the new state, and the water for the soil."""
        self._compute_column_means_and_sums(
            snow_temperature=state.snow_temperature,
            snow_layer_thickness=state.snow_layer_thickness,
            soil_water=state.soil_water,
            soil_ice=state.soil_ice,
            porosity=soil_properties.porosity,
            soil_layer_thickness=parameters.soil_layer_thickness,
            root_layer_thickness=parameters.root_layer_thickness,
            mean_snow_temperature=self._mean_snow_temperature,
            root_zone_water=self._root_zone_water,
            root_zone_capacity=self._root_zone_capacity,
        )
        self._compute_snow(
            canopy_snow=state.canopy_snow,
            ground_snow=state.ground_snow,
            snow=forcing.snow,
            snow_fraction=fractions.ground_snow,
            potential_evaporation=fluxes.potential_evaporation,
            phase_change_heat=balance.phase_change_heat,
            leaf_area_index=phenology.leaf_area_index,
            max_vegetation_fraction=parameters.max_vegetation_fraction,
            air_temperature=forcing.temperature,
            wind_speed_10m=forcing.wind_speed_10m,
            dtime=dtime,
            new_canopy_snow=new_state.canopy_snow,
            new_ground_snow=new_state.ground_snow,
            canopy_melt=self._canopy_melt,
            ground_melt=self._ground_melt,
            snow_deficit=self._snow_deficit,
            canopy_snow_melt_heat=surface_water.canopy_snow_melt_heat,
            residual_phase_change_heat=surface_water.residual_phase_change_heat,
        )
        self._compute_snow_density(
            snow_density=state.snow_density,
            ground_snow=state.ground_snow,
            new_ground_snow=new_state.ground_snow,
            mean_snow_temperature=self._mean_snow_temperature[self._lowest_layer],
            dtime=dtime,
            new_snow_density=new_state.snow_density,
        )
        self._compute_surface_water(
            skin_water=state.skin_water,
            canopy_melt=self._canopy_melt,
            ground_melt=self._ground_melt,
            snow_deficit=self._snow_deficit,
            rain=forcing.rain,
            snow_fraction=fractions.ground_snow,
            skin_water_fraction=fractions.skin_water,
            evapotranspiration=fluxes.evapotranspiration,
            potential_evaporation=fluxes.potential_evaporation,
            transpiration=fluxes.transpiration,
            leaf_area_index=phenology.leaf_area_index,
            max_vegetation_fraction=parameters.max_vegetation_fraction,
            root_zone_water=self._root_zone_water[self._lowest_layer],
            root_zone_capacity=self._root_zone_capacity[self._lowest_layer],
            steepness=parameters.steepness,
            dtime=dtime,
            new_skin_water=new_state.skin_water,
            surface_runoff=surface_water.surface_runoff,
            infiltration=surface_water.infiltration,
            soil_evaporation=surface_water.soil_evaporation,
            evaporation_deficit=surface_water.evaporation_deficit,
        )

    def _run_without_soil(
        self,
        *,
        forcing: jsbach_states.AtmosphericForcing,
        fluxes: jsbach_states.SurfaceFluxes,
        runoff: jsbach_states.SurfaceRunoff,
    ) -> None:
        self._compute_runoff_without_soil(
            rain=forcing.rain,
            snow=forcing.snow,
            evapotranspiration=fluxes.evapotranspiration,
            runoff=runoff.runoff,
        )
