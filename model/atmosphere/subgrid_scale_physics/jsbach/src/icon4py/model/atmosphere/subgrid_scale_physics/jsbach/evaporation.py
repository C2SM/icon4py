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
from icon4py.model.atmosphere.subgrid_scale_physics.jsbach.stencils import evaporation_stencils
from icon4py.model.common import dimension as dims, model_backends
from icon4py.model.common.grid import horizontal as h_grid
from icon4py.model.common.model_options import setup_program


if typing.TYPE_CHECKING:
    from icon4py.model.common.grid import base as base_grid


class Evaporation:
    """
    The evaporation of a tile, limited by what the surface can supply.

    Port of `update_evaporation` in `mo_hydro_interface.f90`.
    """

    def __init__(self, *, grid: base_grid.Grid, backend: model_backends.BackendLike) -> None:
        cell_domain = h_grid.domain(dims.CellDim)
        horizontal_sizes = {
            "horizontal_start": grid.start_index(cell_domain(h_grid.Zone.NUDGING)),
            "horizontal_end": grid.end_index(cell_domain(h_grid.Zone.LOCAL)),
        }
        self._compute_land_evaporation = setup_program(
            backend=backend,
            program=evaporation_stencils.compute_land_evaporation,
            horizontal_sizes=horizontal_sizes,
        )
        self._compute_transpiration = setup_program(
            backend=backend,
            program=evaporation_stencils.compute_transpiration,
            horizontal_sizes=horizontal_sizes,
        )
        self._compute_lake_evaporation = setup_program(
            backend=backend,
            program=evaporation_stencils.compute_lake_evaporation,
            horizontal_sizes=horizontal_sizes,
        )

    def run_glacier(
        self,
        *,
        forcing: jsbach_states.AtmosphericForcing,
        state: jsbach_states.GlacierState,
        exchange: jsbach_states.SurfaceExchange,
        balance: jsbach_states.LandBalance,
        fluxes: jsbach_states.SurfaceFluxes,
    ) -> None:
        self._run_land(
            forcing=forcing, state=state, exchange=exchange, balance=balance, fluxes=fluxes
        )

    def run_vegetation(
        self,
        *,
        forcing: jsbach_states.AtmosphericForcing,
        state: jsbach_states.VegetationState,
        exchange: jsbach_states.SurfaceExchange,
        balance: jsbach_states.LandBalance,
        fluxes: jsbach_states.VegetationFluxes,
    ) -> None:
        self._run_land(
            forcing=forcing, state=state, exchange=exchange, balance=balance, fluxes=fluxes
        )
        self._compute_transpiration(
            potential_evaporation=fluxes.potential_evaporation,
            transpiration_humidity_factor=state.transpiration_humidity_factor,
            transpiration=fluxes.transpiration,
        )

    def run_lake(
        self,
        *,
        forcing: jsbach_states.AtmosphericForcing,
        new_state: jsbach_states.LakeState,
        exchange: jsbach_states.SurfaceExchange,
        balance: jsbach_states.LakeBalance,
        fluxes: jsbach_states.LakeFluxes,
    ) -> None:
        """Compute the evaporation with the new ice fraction."""
        self._compute_lake_evaporation(
            air_humidity=forcing.specific_humidity,
            water_saturation_humidity=balance.water_saturation_humidity,
            ice_saturation_humidity=balance.ice_saturation_humidity,
            heat_conductance=exchange.heat_conductance,
            ice_fraction=new_state.ice_fraction,
            water_evaporation=fluxes.water_evaporation,
            ice_evaporation=fluxes.ice_evaporation,
            evapotranspiration=fluxes.evapotranspiration,
            potential_evaporation=fluxes.potential_evaporation,
        )

    def _run_land(
        self,
        *,
        forcing: jsbach_states.AtmosphericForcing,
        state: jsbach_states.LandState,
        exchange: jsbach_states.SurfaceExchange,
        balance: jsbach_states.LandBalance,
        fluxes: jsbach_states.SurfaceFluxes,
    ) -> None:
        self._compute_land_evaporation(
            air_humidity=forcing.specific_humidity,
            saturation_humidity=balance.saturation_humidity,
            heat_conductance=exchange.heat_conductance,
            air_humidity_factor=state.air_humidity_factor,
            surface_humidity_factor=state.surface_humidity_factor,
            evapotranspiration=fluxes.evapotranspiration,
            potential_evaporation=fluxes.potential_evaporation,
        )
