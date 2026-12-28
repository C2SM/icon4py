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
)
from icon4py.model.atmosphere.subgrid_scale_physics.jsbach.stencils import (
    lake_energy_balance_stencils as balance_stencils,
)
from icon4py.model.common import dimension as dims, model_backends
from icon4py.model.common.grid import horizontal as h_grid
from icon4py.model.common.model_options import setup_program
from icon4py.model.common.utils import data_allocation as data_alloc


if typing.TYPE_CHECKING:
    from icon4py.model.common import field_type_aliases as fa, type_alias as ta
    from icon4py.model.common.grid import base as base_grid


class LakeEnergyBalance:
    """
    The temperature of lake water and lake ice, with freezing and melting.

    Port of `update_surface_energy_lake` in `mo_seb_lake.f90` and of
    `update_near_sfc_temp_interp` in `mo_turb_interface.f90`.
    """

    def __init__(
        self,
        *,
        grid: base_grid.Grid,
        config: jsbach_config.JsbachConfig,
        backend: model_backends.BackendLike,
    ) -> None:
        self._unrealized_melt_heat_flux = data_alloc.zero_field(
            grid, dims.CellDim, allocator=model_backends.get_allocator(backend)
        )

        cell_domain = h_grid.domain(dims.CellDim)
        horizontal_sizes = {
            "horizontal_start": grid.start_index(cell_domain(h_grid.Zone.NUDGING)),
            "horizontal_end": grid.end_index(cell_domain(h_grid.Zone.LOCAL)),
        }
        self._compute_lake_water_and_ice_thickness = setup_program(
            backend=backend,
            program=balance_stencils.compute_lake_water_and_ice_thickness,
            constant_args={
                "mixed_layer_depth": config.lake_mixed_layer_depth,
                "min_ice_thickness": config.min_lake_ice_thickness,
            },
            horizontal_sizes=horizontal_sizes,
        )
        self._compute_lake_ice_temperature = setup_program(
            backend=backend,
            program=balance_stencils.compute_lake_ice_temperature,
            constant_args={"min_ice_thickness": config.min_lake_ice_thickness},
            horizontal_sizes=horizontal_sizes,
        )
        self._compute_lake_balance = setup_program(
            backend=backend,
            program=balance_stencils.compute_lake_balance,
            horizontal_sizes=horizontal_sizes,
        )

    def run(
        self,
        *,
        forcing: jsbach_states.AtmosphericForcing,
        state: jsbach_states.LakeState,
        radiation: jsbach_states.LakeRadiation,
        exchange: jsbach_states.SurfaceExchange,
        ice_snow_fraction: fa.CellField[ta.wpfloat],
        new_state: jsbach_states.LakeState,
        balance: jsbach_states.LakeBalance,
        dtime: ta.wpfloat,
    ) -> None:
        """Compute the new water and ice. The turbulent fluxes are those of the step before."""
        self._compute_lake_water_and_ice_thickness(
            water_temperature=state.water_temperature,
            ice_fraction=state.ice_fraction,
            ice_thickness=state.ice_thickness,
            ice_formation_heat_flux=state.ice_formation_heat_flux,
            ice_conductive_heat_flux=state.ice_conductive_heat_flux,
            ice_melt_heat_flux=state.ice_melt_heat_flux,
            water_net_radiation=radiation.water_net_radiation,
            water_latent_heat_flux=state.water_latent_heat_flux,
            water_sensible_heat_flux=state.water_sensible_heat_flux,
            ice_latent_heat_flux=state.ice_latent_heat_flux,
            ice_snow_fraction=ice_snow_fraction,
            dtime=dtime,
            new_water_temperature=new_state.water_temperature,
            new_ice_thickness=new_state.ice_thickness,
            new_ice_fraction=new_state.ice_fraction,
            new_ice_formation_heat_flux=new_state.ice_formation_heat_flux,
            unrealized_melt_heat_flux=self._unrealized_melt_heat_flux,
        )
        self._compute_lake_ice_temperature(
            ice_temperature=state.ice_temperature,
            ice_snow=state.ice_snow,
            new_ice_thickness=new_state.ice_thickness,
            unrealized_melt_heat_flux=self._unrealized_melt_heat_flux,
            ice_net_radiation=radiation.ice_net_radiation,
            ice_latent_heat_flux=state.ice_latent_heat_flux,
            ice_sensible_heat_flux=state.ice_sensible_heat_flux,
            snowfall=forcing.snow,
            ice_snow_fraction=ice_snow_fraction,
            dtime=dtime,
            new_ice_temperature=new_state.ice_temperature,
            new_ice_snow=new_state.ice_snow,
            new_ice_conductive_heat_flux=new_state.ice_conductive_heat_flux,
            new_ice_melt_heat_flux=new_state.ice_melt_heat_flux,
        )
        self._compute_lake_balance(
            water_temperature=new_state.water_temperature,
            ice_temperature=new_state.ice_temperature,
            ice_fraction=new_state.ice_fraction,
            surface_pressure=forcing.surface_pressure,
            heat_interpolation_factor_2m=exchange.heat_interpolation_factor_2m,
            water_saturation_humidity=balance.water_saturation_humidity,
            ice_saturation_humidity=balance.ice_saturation_humidity,
            saturation_humidity=balance.saturation_humidity,
            surface_temperature=new_state.surface_temperature,
            radiative_temperature_pow4=balance.radiative_temperature_pow4,
            effective_temperature_pow4=balance.effective_temperature_pow4,
            temperature_interpolation_term=balance.temperature_interpolation_term,
            water_static_energy=balance.water_static_energy,
            ice_static_energy=balance.ice_static_energy,
        )
