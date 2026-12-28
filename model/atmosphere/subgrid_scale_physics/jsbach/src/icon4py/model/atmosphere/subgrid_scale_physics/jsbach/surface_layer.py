# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
from __future__ import annotations

import typing

from icon4py.model.atmosphere.subgrid_scale_physics.jsbach import (
    config as jsbach_config,
    jsbach_states,
    surface_exchange,
)
from icon4py.model.atmosphere.subgrid_scale_physics.jsbach.stencils import (
    surface_layer_stencils as layer_stencils,
)
from icon4py.model.common import dimension as dims, model_backends
from icon4py.model.common.grid import horizontal as h_grid
from icon4py.model.common.model_options import setup_program
from icon4py.model.common.utils import data_allocation as data_alloc


if typing.TYPE_CHECKING:
    from icon4py.model.common import field_type_aliases as fa, type_alias as ta
    from icon4py.model.common.grid import base as base_grid


class SurfaceLayer:
    """
    The roughness of the surface and its exchange coefficients with the lowest level.

    Port of `update_roughness` and `update_exchange_coefficients` in `mo_turb_interface.f90`.
    """

    def __init__(
        self,
        *,
        grid: base_grid.Grid,
        config: jsbach_config.JsbachConfig,
        backend: model_backends.BackendLike,
    ) -> None:
        self._grid = grid
        self._allocator = model_backends.get_allocator(backend)
        self._allocate_local_fields(config)
        self._exchange_coefficients = surface_exchange.SurfaceExchangeCoefficients(
            grid=grid, backend=backend
        )

        cell_domain = h_grid.domain(dims.CellDim)
        horizontal_sizes = {
            "horizontal_start": grid.start_index(cell_domain(h_grid.Zone.NUDGING)),
            "horizontal_end": grid.end_index(cell_domain(h_grid.Zone.LOCAL)),
        }
        self._compute_land_roughness_lengths = setup_program(
            backend=backend,
            program=layer_stencils.compute_land_roughness_lengths,
            constant_args={
                "roughness_length_snow": config.roughness_length_snow,
                "blending_height": config.blending_height,
                "roughness_ratio_momentum_to_heat": config.roughness_ratio_momentum_to_heat,
            },
            horizontal_sizes=horizontal_sizes,
        )
        self._compute_lake_roughness_length = setup_program(
            backend=backend,
            program=layer_stencils.compute_lake_roughness_length,
            constant_args={
                "roughness_length_snow": config.roughness_length_snow,
                "roughness_length_water": config.roughness_length_water,
                "blending_height": config.blending_height,
            },
            horizontal_sizes=horizontal_sizes,
        )
        self._compute_potential_temperatures = setup_program(
            backend=backend,
            program=layer_stencils.compute_potential_temperatures,
            horizontal_sizes=horizontal_sizes,
        )
        self._compute_land_saturation_humidity = setup_program(
            backend=backend,
            program=layer_stencils.compute_land_saturation_humidity,
            horizontal_sizes=horizontal_sizes,
        )
        self._compute_lake_saturation_humidity = setup_program(
            backend=backend,
            program=layer_stencils.compute_lake_saturation_humidity,
            horizontal_sizes=horizontal_sizes,
        )
        self._compute_exchange_on_tile = setup_program(
            backend=backend,
            program=layer_stencils.compute_exchange_on_tile,
            horizontal_sizes=horizontal_sizes,
        )

    def _allocate_local_fields(self, config: jsbach_config.JsbachConfig) -> None:
        def allocate() -> fa.CellField[ta.wpfloat]:
            return data_alloc.zero_field(self._grid, dims.CellDim, allocator=self._allocator)

        self._glacier_roughness_length = data_alloc.constant_field(
            self._grid, config.roughness_length_bare_soil, dims.CellDim, allocator=self._allocator
        )
        self._air_potential_temperature = allocate()
        self._surface_potential_temperature = allocate()
        self._saturation_humidity = allocate()
        self._momentum_drag_coefficient = allocate()
        self._heat_drag_coefficient = allocate()

    def run_glacier(
        self,
        *,
        forcing: jsbach_states.AtmosphericForcing,
        state: jsbach_states.GlacierState,
        tile_fraction: fa.CellField[ta.wpfloat],
        exchange: jsbach_states.SurfaceExchange,
    ) -> None:
        self._run_land(
            forcing=forcing,
            state=state,
            snow_free_roughness_length=self._glacier_roughness_length,
            tile_fraction=tile_fraction,
            exchange=exchange,
        )

    def run_vegetation(
        self,
        *,
        forcing: jsbach_states.AtmosphericForcing,
        parameters: jsbach_states.VegetationParameters,
        state: jsbach_states.VegetationState,
        tile_fraction: fa.CellField[ta.wpfloat],
        exchange: jsbach_states.SurfaceExchange,
    ) -> None:
        self._run_land(
            forcing=forcing,
            state=state,
            snow_free_roughness_length=parameters.momentum_roughness_length,
            tile_fraction=tile_fraction,
            exchange=exchange,
        )

    def run_lake(
        self,
        *,
        forcing: jsbach_states.AtmosphericForcing,
        state: jsbach_states.LakeState,
        tile_fraction: fa.CellField[ta.wpfloat],
        exchange: jsbach_states.SurfaceExchange,
    ) -> None:
        for roughness_length in (
            exchange.momentum_roughness_length,
            exchange.heat_roughness_length,
        ):
            self._compute_lake_roughness_length(
                ice_fraction=state.ice_fraction, roughness_length=roughness_length
            )
        self._compute_lake_saturation_humidity(
            surface_temperature=state.surface_temperature,
            surface_pressure=forcing.surface_pressure,
            ice_fraction=state.ice_fraction,
            saturation_humidity=self._saturation_humidity,
        )
        self._compute_exchange(
            forcing=forcing,
            surface_temperature=state.surface_temperature,
            tile_fraction=tile_fraction,
            exchange=exchange,
        )

    def _run_land(
        self,
        *,
        forcing: jsbach_states.AtmosphericForcing,
        state: jsbach_states.LandState,
        snow_free_roughness_length: fa.CellField[ta.wpfloat],
        tile_fraction: fa.CellField[ta.wpfloat],
        exchange: jsbach_states.SurfaceExchange,
    ) -> None:
        self._compute_land_roughness_lengths(
            snow_free_roughness_length=snow_free_roughness_length,
            ground_snow_fraction=state.ground_snow_fraction,
            momentum_roughness_length=exchange.momentum_roughness_length,
            heat_roughness_length=exchange.heat_roughness_length,
        )
        self._compute_land_saturation_humidity(
            surface_temperature=state.surface_temperature,
            surface_pressure=forcing.surface_pressure,
            saturation_humidity=self._saturation_humidity,
        )
        self._compute_exchange(
            forcing=forcing,
            surface_temperature=state.surface_temperature,
            tile_fraction=tile_fraction,
            exchange=exchange,
        )

    def _compute_exchange(
        self,
        *,
        forcing: jsbach_states.AtmosphericForcing,
        surface_temperature: fa.CellField[ta.wpfloat],
        tile_fraction: fa.CellField[ta.wpfloat],
        exchange: jsbach_states.SurfaceExchange,
    ) -> None:
        self._compute_potential_temperatures(
            air_temperature=forcing.temperature,
            air_pressure=forcing.pressure,
            surface_temperature=surface_temperature,
            surface_pressure=forcing.surface_pressure,
            air_potential_temperature=self._air_potential_temperature,
            surface_potential_temperature=self._surface_potential_temperature,
        )
        self._exchange_coefficients.run(
            air_potential_temperature=self._air_potential_temperature,
            surface_potential_temperature=self._surface_potential_temperature,
            air_specific_humidity=forcing.specific_humidity,
            surface_specific_humidity=self._saturation_humidity,
            wind_speed=forcing.wind_speed,
            roughness_length=exchange.momentum_roughness_length,
            reference_height=forcing.lowest_level_height,
            momentum_drag_coefficient=self._momentum_drag_coefficient,
            heat_drag_coefficient=self._heat_drag_coefficient,
            heat_interpolation_factor_2m=exchange.heat_interpolation_factor_2m,
            momentum_interpolation_factor_10m=exchange.momentum_interpolation_factor_10m,
        )
        self._compute_exchange_on_tile(
            momentum_drag_coefficient=self._momentum_drag_coefficient,
            heat_drag_coefficient=self._heat_drag_coefficient,
            wind_speed=forcing.wind_speed,
            surface_air_density=forcing.surface_air_density,
            tile_fraction=tile_fraction,
            tile_momentum_drag_coefficient=exchange.momentum_drag_coefficient,
            tile_heat_drag_coefficient=exchange.heat_drag_coefficient,
            heat_conductance=exchange.heat_conductance,
        )
