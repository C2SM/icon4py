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
    heat_fluxes_stencils as flux_stencils,
)
from icon4py.model.common import dimension as dims, model_backends
from icon4py.model.common.grid import horizontal as h_grid
from icon4py.model.common.model_options import setup_program
from icon4py.model.common.utils import data_allocation as data_alloc


if typing.TYPE_CHECKING:
    from icon4py.model.common import field_type_aliases as fa, type_alias as ta
    from icon4py.model.common.grid import base as base_grid


class HeatFluxes:
    """
    The latent and sensible heat fluxes of a tile.

    Port of `update_surface_fluxes_land` in `mo_seb_land.f90` and `update_surface_fluxes_lake` in
    `mo_seb_lake.f90`.
    """

    def __init__(self, *, grid: base_grid.Grid, backend: model_backends.BackendLike) -> None:
        self._glacier_snow_fraction = data_alloc.constant_field(
            grid, 1.0, dims.CellDim, allocator=model_backends.get_allocator(backend)
        )

        cell_domain = h_grid.domain(dims.CellDim)
        horizontal_sizes = {
            "horizontal_start": grid.start_index(cell_domain(h_grid.Zone.NUDGING)),
            "horizontal_end": grid.end_index(cell_domain(h_grid.Zone.LOCAL)),
        }
        self._compute_land_heat_fluxes = setup_program(
            backend=backend,
            program=flux_stencils.compute_land_heat_fluxes,
            horizontal_sizes=horizontal_sizes,
        )
        self._compute_lake_heat_fluxes = setup_program(
            backend=backend,
            program=flux_stencils.compute_lake_heat_fluxes,
            horizontal_sizes=horizontal_sizes,
        )

    def run_glacier(
        self,
        *,
        forcing: jsbach_states.AtmosphericForcing,
        exchange: jsbach_states.SurfaceExchange,
        balance: jsbach_states.LandBalance,
        fluxes: jsbach_states.SurfaceFluxes,
    ) -> None:
        self._run_land(
            forcing=forcing,
            exchange=exchange,
            balance=balance,
            snow_fraction=self._glacier_snow_fraction,
            fluxes=fluxes,
        )

    def run_vegetation(
        self,
        *,
        forcing: jsbach_states.AtmosphericForcing,
        exchange: jsbach_states.SurfaceExchange,
        balance: jsbach_states.LandBalance,
        fractions: jsbach_states.VegetationFractions,
        fluxes: jsbach_states.VegetationFluxes,
    ) -> None:
        self._run_land(
            forcing=forcing,
            exchange=exchange,
            balance=balance,
            snow_fraction=fractions.ground_snow,
            fluxes=fluxes,
        )

    def run_lake(
        self,
        *,
        forcing: jsbach_states.AtmosphericForcing,
        exchange: jsbach_states.SurfaceExchange,
        balance: jsbach_states.LakeBalance,
        new_state: jsbach_states.LakeState,
        fluxes: jsbach_states.LakeFluxes,
    ) -> None:
        """Compute the fluxes with the new ice fraction. The next step reads them for water and ice."""
        self._compute_lake_heat_fluxes(
            air_temperature=forcing.temperature,
            water_static_energy=balance.water_static_energy,
            ice_static_energy=balance.ice_static_energy,
            heat_conductance=exchange.heat_conductance,
            water_evaporation=fluxes.water_evaporation,
            ice_evaporation=fluxes.ice_evaporation,
            ice_fraction=new_state.ice_fraction,
            water_latent_heat_flux=new_state.water_latent_heat_flux,
            ice_latent_heat_flux=new_state.ice_latent_heat_flux,
            latent_heat_flux=fluxes.latent_heat_flux,
            water_sensible_heat_flux=new_state.water_sensible_heat_flux,
            ice_sensible_heat_flux=new_state.ice_sensible_heat_flux,
            sensible_heat_flux=fluxes.sensible_heat_flux,
        )

    def _run_land(
        self,
        *,
        forcing: jsbach_states.AtmosphericForcing,
        exchange: jsbach_states.SurfaceExchange,
        balance: jsbach_states.LandBalance,
        snow_fraction: fa.CellField[ta.wpfloat],
        fluxes: jsbach_states.SurfaceFluxes,
    ) -> None:
        self._compute_land_heat_fluxes(
            air_temperature=forcing.temperature,
            static_energy=balance.static_energy,
            heat_conductance=exchange.heat_conductance,
            evapotranspiration=fluxes.evapotranspiration,
            potential_evaporation=fluxes.potential_evaporation,
            snow_fraction=snow_fraction,
            latent_heat_flux=fluxes.latent_heat_flux,
            sensible_heat_flux=fluxes.sensible_heat_flux,
        )
