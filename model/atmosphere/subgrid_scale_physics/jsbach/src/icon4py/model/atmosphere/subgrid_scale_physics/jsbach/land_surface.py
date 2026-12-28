# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

from icon4py.model.atmosphere.subgrid_scale_physics.jsbach import (
    albedo,
    canopy,
    evaporation,
    heat_fluxes,
    jsbach_states,
    lake_energy_balance,
    land_energy_balance,
    phenology,
    soil_energy,
    soil_hydrology,
    soil_properties,
    surface_hydrology,
    surface_layer,
    surface_radiation,
    tile_average,
    wet_fractions,
)
from icon4py.model.common import dimension as dims, model_backends
from icon4py.model.common.utils import data_allocation as data_alloc


if TYPE_CHECKING:
    from icon4py.model.atmosphere.subgrid_scale_physics.jsbach import config as jsbach_config
    from icon4py.model.common import field_type_aliases as fa, time, type_alias as ta
    from icon4py.model.common.grid import base as base_grid


class LandSurface:
    """
    One time step of the lake, glacier and vegetation tiles and their average.

    The sections run in the order of the tasks in `mo_jsb_model_init.f90`.
    """

    def __init__(
        self,
        *,
        grid: base_grid.Grid,
        config: jsbach_config.JsbachConfig,
        parameters: jsbach_states.VegetationParameters,
        soil_layers: jsbach_states.SoilLayers,
        tile_fractions: jsbach_states.TileFractions,
        backend: model_backends.BackendLike,
    ) -> None:
        self._parameters = parameters
        self._tile_fractions = tile_fractions
        num_layers = soil_layers.soil_layer_thickness.asnumpy().size

        self._surface_radiation = surface_radiation.SurfaceRadiation(grid=grid, backend=backend)
        self._phenology = phenology.Phenology(grid=grid, backend=backend)
        self._surface_layer = surface_layer.SurfaceLayer(grid=grid, config=config, backend=backend)
        self._wet_fractions = wet_fractions.WetFractions(grid=grid, config=config, backend=backend)
        self._soil_properties = soil_properties.SoilProperties(
            grid=grid, num_layers=num_layers, backend=backend
        )
        self._land_energy_balance = land_energy_balance.LandEnergyBalance(
            grid=grid, backend=backend
        )
        self._lake_energy_balance = lake_energy_balance.LakeEnergyBalance(
            grid=grid, config=config, backend=backend
        )
        self._evaporation = evaporation.Evaporation(grid=grid, backend=backend)
        self._heat_fluxes = heat_fluxes.HeatFluxes(grid=grid, backend=backend)
        self._surface_hydrology = surface_hydrology.SurfaceHydrology(
            grid=grid, num_layers=num_layers, config=config, backend=backend
        )
        self._soil_energy = soil_energy.SoilEnergy(
            grid=grid, soil_layers=soil_layers, backend=backend
        )
        self._soil_hydrology = soil_hydrology.SoilHydrology(
            grid=grid, config=config, num_layers=num_layers, backend=backend
        )
        self._canopy = canopy.Canopy(
            grid=grid, num_layers=num_layers, config=config, backend=backend
        )
        self._albedo = albedo.Albedo(grid=grid, backend=backend)
        self._tile_average = tile_average.TileAverage(
            grid=grid, config=config, tile_fractions=tile_fractions, backend=backend
        )
        self._allocate_local_fields(grid, num_layers, backend)

    def _allocate_local_fields(
        self, grid: base_grid.Grid, num_layers: int, backend: model_backends.BackendLike
    ) -> None:
        allocator = model_backends.get_allocator(backend)

        def allocate[S](cls: type[S]) -> S:
            return jsbach_states.allocate(
                cls, num_cells=grid.num_cells, num_layers=num_layers, allocator=allocator
            )

        self._no_canopy_snow_melt_heat = data_alloc.zero_field(
            grid, dims.CellDim, allocator=allocator
        )

        self._lake_radiation = allocate(jsbach_states.LakeRadiation)
        self._lake_exchange = allocate(jsbach_states.SurfaceExchange)
        self._lake_fractions = allocate(jsbach_states.LakeFractions)
        self._lake_balance = allocate(jsbach_states.LakeBalance)
        self._lake_fluxes = allocate(jsbach_states.LakeFluxes)

        self._glacier_radiation = allocate(jsbach_states.LandRadiation)
        self._glacier_exchange = allocate(jsbach_states.SurfaceExchange)
        self._glacier_balance = allocate(jsbach_states.LandBalance)
        self._glacier_fluxes = allocate(jsbach_states.SurfaceFluxes)

        self._vegetation_radiation = allocate(jsbach_states.LandRadiation)
        self._vegetation_phenology = allocate(jsbach_states.Phenology)
        self._vegetation_exchange = allocate(jsbach_states.SurfaceExchange)
        self._vegetation_fractions = allocate(jsbach_states.VegetationFractions)
        self._vegetation_soil_properties = allocate(jsbach_states.SoilProperties)
        self._vegetation_balance = allocate(jsbach_states.LandBalance)
        self._vegetation_fluxes = allocate(jsbach_states.VegetationFluxes)
        self._vegetation_surface_water = allocate(jsbach_states.VegetationSurfaceWater)
        self._vegetation_water_phases = allocate(jsbach_states.SoilWaterPhases)

    def run(
        self,
        *,
        forcing: jsbach_states.AtmosphericForcing,
        state: jsbach_states.TileStates,
        new_state: jsbach_states.TileStates,
        water_outflow: jsbach_states.WaterOutflow,
        average: jsbach_states.SurfaceFields,
        step_end: time.AbsoluteTime,
        dtime: ta.wpfloat,
        is_first_step: bool,
        is_albedo_step: bool,
    ) -> None:
        """Compute `new_state`, which must not share buffers with `state`, and the average."""
        self._tile_average.run(
            lake=self._run_lake(
                forcing=forcing,
                state=state.lake,
                new_state=new_state.lake,
                runoff=water_outflow.lake,
                dtime=dtime,
                is_albedo_step=is_albedo_step,
            ),
            glacier=self._run_glacier(
                forcing=forcing,
                state=state.glacier,
                new_state=new_state.glacier,
                runoff=water_outflow.glacier,
                dtime=dtime,
                is_first_step=is_first_step,
                is_albedo_step=is_albedo_step,
            ),
            vegetation=self._run_vegetation(
                forcing=forcing,
                state=state.vegetation,
                new_state=new_state.vegetation,
                drainage=water_outflow.vegetation,
                step_end=step_end,
                dtime=dtime,
                is_first_step=is_first_step,
                is_albedo_step=is_albedo_step,
            ),
            average=average,
        )

    def _run_lake(
        self,
        *,
        forcing: jsbach_states.AtmosphericForcing,
        state: jsbach_states.LakeState,
        new_state: jsbach_states.LakeState,
        runoff: jsbach_states.SurfaceRunoff,
        dtime: ta.wpfloat,
        is_albedo_step: bool,
    ) -> jsbach_states.SurfaceFields:
        exchange, balance, fluxes = self._lake_exchange, self._lake_balance, self._lake_fluxes
        self._surface_radiation.run_lake(
            forcing=forcing, state=state, radiation=self._lake_radiation
        )
        self._surface_layer.run_lake(
            forcing=forcing,
            state=state,
            tile_fraction=self._tile_fractions.lake,
            exchange=exchange,
        )
        self._wet_fractions.run_lake(state=state, fractions=self._lake_fractions)
        self._lake_energy_balance.run(
            forcing=forcing,
            state=state,
            radiation=self._lake_radiation,
            exchange=exchange,
            ice_snow_fraction=self._lake_fractions.ice_snow,
            new_state=new_state,
            balance=balance,
            dtime=dtime,
        )
        self._evaporation.run_lake(
            forcing=forcing, new_state=new_state, exchange=exchange, balance=balance, fluxes=fluxes
        )
        self._heat_fluxes.run_lake(
            forcing=forcing, exchange=exchange, balance=balance, new_state=new_state, fluxes=fluxes
        )
        self._surface_hydrology.run_lake(forcing=forcing, fluxes=fluxes, runoff=runoff)
        self._albedo.run_lake(
            forcing=forcing, state=state, new_state=new_state, is_albedo_step=is_albedo_step
        )
        return _collect_surface_fields(
            surface_temperature=new_state.surface_temperature,
            visible_albedo=new_state.albedo,
            near_infrared_albedo=new_state.albedo,
            exchange=exchange,
            balance=balance,
            fluxes=fluxes,
            canopy_snow_melt_heat=self._no_canopy_snow_melt_heat,
        )

    def _run_glacier(
        self,
        *,
        forcing: jsbach_states.AtmosphericForcing,
        state: jsbach_states.GlacierState,
        new_state: jsbach_states.GlacierState,
        runoff: jsbach_states.SurfaceRunoff,
        dtime: ta.wpfloat,
        is_first_step: bool,
        is_albedo_step: bool,
    ) -> jsbach_states.SurfaceFields:
        exchange, balance, fluxes = (
            self._glacier_exchange,
            self._glacier_balance,
            self._glacier_fluxes,
        )
        self._surface_radiation.run_land(
            forcing=forcing, state=state, radiation=self._glacier_radiation
        )
        self._surface_layer.run_glacier(
            forcing=forcing,
            state=state,
            tile_fraction=self._tile_fractions.glacier,
            exchange=exchange,
        )
        self._wet_fractions.run_glacier(new_state=new_state)
        self._land_energy_balance.run_glacier(
            forcing=forcing,
            state=state,
            radiation=self._glacier_radiation,
            exchange=exchange,
            tile_fraction=self._tile_fractions.glacier,
            new_state=new_state,
            balance=balance,
            dtime=dtime,
            is_first_step=is_first_step,
        )
        self._evaporation.run_glacier(
            forcing=forcing, state=state, exchange=exchange, balance=balance, fluxes=fluxes
        )
        self._heat_fluxes.run_glacier(
            forcing=forcing, exchange=exchange, balance=balance, fluxes=fluxes
        )
        self._surface_hydrology.run_glacier(
            forcing=forcing,
            fluxes=fluxes,
            balance=balance,
            state=state,
            dtime=dtime,
            new_state=new_state,
            runoff=runoff,
        )
        self._soil_energy.run_glacier(
            balance=balance,
            state=state,
            new_state=new_state,
            dtime=dtime,
            is_first_step=is_first_step,
        )
        self._canopy.run_glacier(new_state=new_state)
        self._albedo.run_glacier(
            forcing=forcing, state=state, new_state=new_state, is_albedo_step=is_albedo_step
        )
        self._land_energy_balance.run_surface_temperature(new_state=new_state, balance=balance)
        return _collect_surface_fields(
            surface_temperature=new_state.surface_temperature,
            visible_albedo=new_state.visible_albedo,
            near_infrared_albedo=new_state.near_infrared_albedo,
            exchange=exchange,
            balance=balance,
            fluxes=fluxes,
            canopy_snow_melt_heat=self._no_canopy_snow_melt_heat,
        )

    def _run_vegetation(
        self,
        *,
        forcing: jsbach_states.AtmosphericForcing,
        state: jsbach_states.VegetationState,
        new_state: jsbach_states.VegetationState,
        drainage: jsbach_states.VegetationDrainage,
        step_end: time.AbsoluteTime,
        dtime: ta.wpfloat,
        is_first_step: bool,
        is_albedo_step: bool,
    ) -> jsbach_states.SurfaceFields:
        parameters = self._parameters
        current_phenology = self._vegetation_phenology
        soil = self._vegetation_soil_properties
        exchange, balance, fluxes = (
            self._vegetation_exchange,
            self._vegetation_balance,
            self._vegetation_fluxes,
        )
        surface_water, water_phases = self._vegetation_surface_water, self._vegetation_water_phases
        fractions = self._vegetation_fractions
        new_fractions = dataclasses.replace(fractions, ground_snow=new_state.ground_snow_fraction)

        self._surface_radiation.run_land(
            forcing=forcing, state=state, radiation=self._vegetation_radiation
        )
        self._phenology.run(parameters=parameters, date=step_end, phenology=current_phenology)
        self._surface_layer.run_vegetation(
            forcing=forcing,
            parameters=parameters,
            state=state,
            tile_fraction=self._tile_fractions.vegetation,
            exchange=exchange,
        )
        self._wet_fractions.run_vegetation(
            forcing=forcing,
            parameters=parameters,
            phenology=current_phenology,
            exchange=exchange,
            state=state,
            water_state=state,
            dtime=dtime,
            fractions=fractions,
        )
        self._soil_properties.run(parameters=parameters, soil_properties=soil)
        self._land_energy_balance.run_vegetation(
            forcing=forcing,
            state=state,
            radiation=self._vegetation_radiation,
            exchange=exchange,
            fractions=fractions,
            tile_fraction=self._tile_fractions.vegetation,
            new_state=new_state,
            balance=balance,
            dtime=dtime,
            is_first_step=is_first_step,
        )
        self._evaporation.run_vegetation(
            forcing=forcing, state=state, exchange=exchange, balance=balance, fluxes=fluxes
        )
        self._heat_fluxes.run_vegetation(
            forcing=forcing, exchange=exchange, balance=balance, fractions=fractions, fluxes=fluxes
        )
        self._surface_hydrology.run_vegetation(
            forcing=forcing,
            parameters=parameters,
            phenology=current_phenology,
            soil_properties=soil,
            fractions=fractions,
            fluxes=fluxes,
            balance=balance,
            state=state,
            dtime=dtime,
            new_state=new_state,
            surface_water=surface_water,
        )
        self._wet_fractions.run_vegetation(
            forcing=forcing,
            parameters=parameters,
            phenology=current_phenology,
            exchange=exchange,
            state=state,
            water_state=new_state,
            dtime=dtime,
            fractions=new_fractions,
        )
        self._soil_energy.run_vegetation(
            parameters=parameters,
            soil_properties=soil,
            balance=balance,
            surface_water=surface_water,
            state=state,
            new_state=new_state,
            water_phases=water_phases,
            dtime=dtime,
            is_first_step=is_first_step,
        )
        self._soil_hydrology.run(
            parameters=parameters,
            soil_properties=soil,
            surface_water=surface_water,
            water_phases=water_phases,
            max_supercooled_water=new_state.max_supercooled_water,
            transpiration=fluxes.transpiration,
            dtime=dtime,
            new_state=new_state,
            drainage=drainage,
        )
        self._canopy.run_vegetation(
            forcing=forcing,
            parameters=parameters,
            state=state,
            phenology=current_phenology,
            exchange=exchange,
            soil_properties=soil,
            balance=balance,
            fractions=new_fractions,
            new_state=new_state,
        )
        self._albedo.run_vegetation(
            parameters=parameters,
            phenology=current_phenology,
            fractions=new_fractions,
            state=state,
            new_state=new_state,
            is_albedo_step=is_albedo_step,
        )
        self._land_energy_balance.run_surface_temperature(new_state=new_state, balance=balance)
        return _collect_surface_fields(
            surface_temperature=new_state.surface_temperature,
            visible_albedo=new_state.visible_albedo,
            near_infrared_albedo=new_state.near_infrared_albedo,
            exchange=exchange,
            balance=balance,
            fluxes=fluxes,
            canopy_snow_melt_heat=surface_water.canopy_snow_melt_heat,
        )


def _collect_surface_fields(
    *,
    surface_temperature: fa.CellField[ta.wpfloat],
    visible_albedo: fa.CellField[ta.wpfloat],
    near_infrared_albedo: fa.CellField[ta.wpfloat],
    exchange: jsbach_states.SurfaceExchange,
    balance: jsbach_states.SurfaceBalance,
    fluxes: jsbach_states.SurfaceFluxes,
    canopy_snow_melt_heat: fa.CellField[ta.wpfloat],
) -> jsbach_states.SurfaceFields:
    return jsbach_states.SurfaceFields(
        surface_temperature=surface_temperature,
        radiative_temperature_pow4=balance.radiative_temperature_pow4,
        effective_temperature_pow4=balance.effective_temperature_pow4,
        saturation_humidity=balance.saturation_humidity,
        visible_albedo=visible_albedo,
        near_infrared_albedo=near_infrared_albedo,
        momentum_roughness_length=exchange.momentum_roughness_length,
        momentum_drag_coefficient=exchange.momentum_drag_coefficient,
        heat_drag_coefficient=exchange.heat_drag_coefficient,
        heat_interpolation_factor_2m=exchange.heat_interpolation_factor_2m,
        temperature_interpolation_term=balance.temperature_interpolation_term,
        momentum_interpolation_factor_10m=exchange.momentum_interpolation_factor_10m,
        evapotranspiration=fluxes.evapotranspiration,
        latent_heat_flux=fluxes.latent_heat_flux,
        sensible_heat_flux=fluxes.sensible_heat_flux,
        canopy_snow_melt_heat=canopy_snow_melt_heat,
    )
