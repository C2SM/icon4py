# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
from __future__ import annotations

import typing

from icon4py.model.atmosphere.subgrid_scale_physics.jsbach import jsbach_states
from icon4py.model.atmosphere.subgrid_scale_physics.jsbach.stencils import (
    land_energy_balance_stencils as balance_stencils,
)
from icon4py.model.common import constants, dimension as dims, model_backends, type_alias as ta
from icon4py.model.common.grid import horizontal as h_grid
from icon4py.model.common.model_options import setup_program
from icon4py.model.common.utils import data_allocation as data_alloc


if typing.TYPE_CHECKING:
    from icon4py.model.common import field_type_aliases as fa
    from icon4py.model.common.grid import base as base_grid


_MIN_SNOW_DEPTH: typing.Final[ta.wpfloat] = ta.wpfloat(0.02)
"""Below it the snow has no layers of its own [m]."""


class LandEnergyBalance:
    """
    The surface temperature of a glacier or vegetation tile from the surface energy balance.

    Port of `update_surface_energy_land`, `update_surface_temperature_tmx` and
    `update_asselin_land` in `mo_seb_land.f90`, and of `update_near_sfc_temp_interp` in
    `mo_turb_interface.f90`.
    """

    def __init__(self, *, grid: base_grid.Grid, backend: model_backends.BackendLike) -> None:
        self._grid = grid
        self._allocator = model_backends.get_allocator(backend)
        self._allocate_local_fields()

        cell_domain = h_grid.domain(dims.CellDim)
        horizontal_sizes = {
            "horizontal_start": grid.start_index(cell_domain(h_grid.Zone.NUDGING)),
            "horizontal_end": grid.end_index(cell_domain(h_grid.Zone.LOCAL)),
        }
        self._compute_glacier_saturation = setup_program(
            backend=backend,
            program=balance_stencils.compute_glacier_saturation,
            horizontal_sizes=horizontal_sizes,
        )
        self._compute_vegetation_saturation = setup_program(
            backend=backend,
            program=balance_stencils.compute_vegetation_saturation,
            horizontal_sizes=horizontal_sizes,
        )
        self._compute_vegetation_ground_terms = setup_program(
            backend=backend,
            program=balance_stencils.compute_vegetation_ground_terms,
            constant_args={"min_snow_depth": _MIN_SNOW_DEPTH},
            horizontal_sizes=horizontal_sizes,
        )
        self._solve_surface_energy_balance = setup_program(
            backend=backend,
            program=balance_stencils.solve_surface_energy_balance,
            horizontal_sizes=horizontal_sizes,
        )
        self._keep_surface_temperature = setup_program(
            backend=backend,
            program=balance_stencils.keep_surface_temperature,
            horizontal_sizes=horizontal_sizes,
        )
        self._compute_land_balance = setup_program(
            backend=backend,
            program=balance_stencils.compute_land_balance,
            horizontal_sizes=horizontal_sizes,
        )
        self._compute_radiative_temperature_pow4 = setup_program(
            backend=backend,
            program=balance_stencils.compute_radiative_temperature_pow4,
            horizontal_sizes=horizontal_sizes,
        )

    def _allocate_local_fields(self) -> None:
        def allocate(value: float = 0.0) -> fa.CellField[ta.wpfloat]:
            return data_alloc.constant_field(
                self._grid, value, dims.CellDim, allocator=self._allocator
            )

        self._glacier_snow_fraction = allocate(1.0)
        self._glacier_freezing_heat_limit = allocate()
        # Melts at most 1 m of water per step, as in ICON
        self._glacier_melting_heat_limit = allocate(
            -constants.WATER_DENSITY * constants.LATENT_HEAT_FOR_FUSION
        )
        self._old_temperature = allocate()
        self._saturation_humidity = allocate()
        self._saturation_humidity_slope = allocate()
        self._freezing_heat_limit = allocate()
        self._melting_heat_limit = allocate()
        self._ground_forcing = allocate()

    def run_glacier(
        self,
        *,
        forcing: jsbach_states.AtmosphericForcing,
        state: jsbach_states.GlacierState,
        radiation: jsbach_states.LandRadiation,
        exchange: jsbach_states.SurfaceExchange,
        tile_fraction: fa.CellField[ta.wpfloat],
        new_state: jsbach_states.GlacierState,
        balance: jsbach_states.LandBalance,
        dtime: ta.wpfloat,
        is_first_step: bool,
    ) -> None:
        """Compute the new surface temperature. The first step of a run keeps the old one."""
        self._compute_glacier_saturation(
            surface_temperature=state.surface_temperature,
            tile_fraction=tile_fraction,
            surface_pressure=forcing.surface_pressure,
            old_temperature=self._old_temperature,
            saturation_humidity=self._saturation_humidity,
            saturation_humidity_slope=self._saturation_humidity_slope,
        )
        self._run_land(
            forcing=forcing,
            state=state,
            radiation=radiation,
            exchange=exchange,
            snow_fraction=self._glacier_snow_fraction,
            ground_forcing=state.ground_heat_flux,
            freezing_heat_limit=self._glacier_freezing_heat_limit,
            melting_heat_limit=self._glacier_melting_heat_limit,
            tile_fraction=tile_fraction,
            new_state=new_state,
            balance=balance,
            dtime=dtime,
            is_first_step=is_first_step,
        )

    def run_vegetation(
        self,
        *,
        forcing: jsbach_states.AtmosphericForcing,
        state: jsbach_states.VegetationState,
        radiation: jsbach_states.LandRadiation,
        exchange: jsbach_states.SurfaceExchange,
        fractions: jsbach_states.VegetationFractions,
        tile_fraction: fa.CellField[ta.wpfloat],
        new_state: jsbach_states.VegetationState,
        balance: jsbach_states.LandBalance,
        dtime: ta.wpfloat,
        is_first_step: bool,
    ) -> None:
        """Compute the new surface temperature. The first step of a run keeps the old one."""
        self._compute_vegetation_saturation(
            surface_temperature=state.surface_temperature,
            tile_fraction=tile_fraction,
            surface_pressure=forcing.surface_pressure,
            old_temperature=self._old_temperature,
            saturation_humidity=self._saturation_humidity,
            saturation_humidity_slope=self._saturation_humidity_slope,
        )
        top_layer = dims.KDim(0)
        self._compute_vegetation_ground_terms(
            ground_snow=state.ground_snow,
            top_soil_water=state.soil_water[top_layer],
            top_max_supercooled_water=state.max_supercooled_water[top_layer],
            top_soil_ice=state.soil_ice[top_layer],
            ground_heat_flux=state.ground_heat_flux,
            residual_phase_change_heat=state.residual_phase_change_heat,
            dtime=dtime,
            freezing_heat_limit=self._freezing_heat_limit,
            melting_heat_limit=self._melting_heat_limit,
            ground_forcing=self._ground_forcing,
        )
        self._run_land(
            forcing=forcing,
            state=state,
            radiation=radiation,
            exchange=exchange,
            snow_fraction=fractions.snow,
            ground_forcing=self._ground_forcing,
            freezing_heat_limit=self._freezing_heat_limit,
            melting_heat_limit=self._melting_heat_limit,
            tile_fraction=tile_fraction,
            new_state=new_state,
            balance=balance,
            dtime=dtime,
            is_first_step=is_first_step,
        )

    def run_surface_temperature(
        self, *, new_state: jsbach_states.LandState, balance: jsbach_states.LandBalance
    ) -> None:
        """Compute the radiative temperature of a glacier or vegetation tile at the end of the step."""
        self._compute_radiative_temperature_pow4(
            surface_temperature=new_state.surface_temperature,
            radiative_temperature_pow4=balance.radiative_temperature_pow4,
        )

    def _run_land(
        self,
        *,
        forcing: jsbach_states.AtmosphericForcing,
        state: jsbach_states.LandState,
        radiation: jsbach_states.LandRadiation,
        exchange: jsbach_states.SurfaceExchange,
        snow_fraction: fa.CellField[ta.wpfloat],
        ground_forcing: fa.CellField[ta.wpfloat],
        freezing_heat_limit: fa.CellField[ta.wpfloat],
        melting_heat_limit: fa.CellField[ta.wpfloat],
        tile_fraction: fa.CellField[ta.wpfloat],
        new_state: jsbach_states.LandState,
        balance: jsbach_states.LandBalance,
        dtime: ta.wpfloat,
        is_first_step: bool,
    ) -> None:
        if is_first_step:
            self._keep_surface_temperature(
                old_temperature=self._old_temperature,
                surface_temperature=new_state.surface_temperature,
                phase_change_heat=balance.phase_change_heat,
            )
        else:
            self._solve_surface_energy_balance(
                old_temperature=self._old_temperature,
                old_saturation_humidity=self._saturation_humidity,
                saturation_humidity_slope=self._saturation_humidity_slope,
                air_temperature=forcing.temperature,
                air_humidity=forcing.specific_humidity,
                heat_conductance=exchange.heat_conductance,
                net_radiation=radiation.net_radiation,
                ground_forcing=ground_forcing,
                ground_heat_capacity=state.ground_heat_capacity,
                air_humidity_factor=state.air_humidity_factor,
                surface_humidity_factor=state.surface_humidity_factor,
                snow_fraction=snow_fraction,
                freezing_heat_limit=freezing_heat_limit,
                melting_heat_limit=melting_heat_limit,
                tile_fraction=tile_fraction,
                dtime=dtime,
                surface_temperature=new_state.surface_temperature,
                phase_change_heat=balance.phase_change_heat,
            )
        self._compute_land_balance(
            surface_temperature=new_state.surface_temperature,
            old_temperature=self._old_temperature,
            old_saturation_humidity=self._saturation_humidity,
            saturation_humidity_slope=self._saturation_humidity_slope,
            heat_interpolation_factor_2m=exchange.heat_interpolation_factor_2m,
            saturation_humidity=balance.saturation_humidity,
            effective_temperature_pow4=balance.effective_temperature_pow4,
            temperature_interpolation_term=balance.temperature_interpolation_term,
            static_energy=balance.static_energy,
            ground_temperature=balance.ground_temperature,
        )
