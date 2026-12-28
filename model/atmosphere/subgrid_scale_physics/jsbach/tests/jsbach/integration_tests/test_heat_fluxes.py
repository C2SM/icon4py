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

import pytest

from icon4py.model.atmosphere.subgrid_scale_physics.jsbach import heat_fluxes, jsbach_states
from icon4py.model.common import dimension as dims, model_backends
from icon4py.model.testing.fixtures import backend, backend_allocator

from ..fixtures import *  # noqa: F403
from . import utils


if TYPE_CHECKING:
    import gt4py.next.typing as gtx_typing

    from icon4py.model.common.decomposition import definitions as decomposition
    from icon4py.model.common.grid import icon as icon_grid_
    from icon4py.model.testing import definitions, serialbox as sb


@pytest.mark.datatest
@pytest.mark.parametrize("experiment_description, date, initial_call", utils.STEPS)
@pytest.mark.parametrize("tile", ["glac", "veg"])
def test_heat_fluxes_on_land(
    *,
    data_provider: sb.IconSerialDataProvider,
    decomposition_info: decomposition.DecompositionInfo,
    icon_grid: icon_grid_.IconGrid,
    backend: model_backends.BackendLike,
    backend_allocator: gtx_typing.Allocator,
    date: str,
    initial_call: bool,
    tile: str,
) -> None:
    step = {"date": date, "tile": tile, "initial_call": initial_call}
    entry = data_provider.from_savepoint_jsbach_entry(**step)
    layer_exit = data_provider.from_savepoint_jsbach_surface_layer_exit(**step)
    balance_exit = data_provider.from_savepoint_jsbach_energy_balance_exit(**step)
    evaporation_exit = data_provider.from_savepoint_jsbach_evaporation_exit(**step)
    reference = data_provider.from_savepoint_jsbach_heat_fluxes_exit(**step)
    forcing = utils.construct_forcing(entry)
    exchange = dataclasses.replace(
        utils.allocate(jsbach_states.SurfaceExchange, icon_grid, backend_allocator),
        heat_conductance=layer_exit.turb_ch(),
    )
    balance = dataclasses.replace(
        utils.allocate(jsbach_states.LandBalance, icon_grid, backend_allocator),
        static_energy=balance_exit.seb_s_star(),
    )
    fluxes = dataclasses.replace(
        utils.allocate(jsbach_states.VegetationFluxes, icon_grid, backend_allocator),
        evapotranspiration=evaporation_exit.hydro_evapotrans(),
        potential_evaporation=evaporation_exit.hydro_evapopot(),
    )
    section = heat_fluxes.HeatFluxes(grid=icon_grid, backend=backend)

    match tile:
        case "glac":
            section.run_glacier(forcing=forcing, exchange=exchange, balance=balance, fluxes=fluxes)
        case "veg":
            fractions_exit = data_provider.from_savepoint_jsbach_wet_fractions_exit(
                pass_number=1, **step
            )
            section.run_vegetation(
                forcing=forcing,
                exchange=exchange,
                balance=balance,
                fractions=dataclasses.replace(
                    utils.allocate(jsbach_states.VegetationFractions, icon_grid, backend_allocator),
                    ground_snow=fractions_exit.hydro_fract_snow(),
                ),
                fluxes=fluxes,
            )

    # Worst difference times 1.1, rounded up to one digit. The sensible heat flux is exact on
    # embedded, `gtfn_cpu` rounds `cvd * T - s` only once (fused multiply-add).
    utils.assert_fields_on_tile(
        {
            # measured atol=1.8e-12, rtol=7.9e-16
            "latent_hflx": (fluxes.latent_heat_flux, reference.seb_latent_hflx(), 0.0, 9e-16),
            # measured atol=2.2e-11, rtol=1.3e-10
            "sensible_hflx": (fluxes.sensible_heat_flux, reference.seb_sensible_hflx(), 3e-11, 0.0),
        },
        tile_fraction=entry.tile_fract(),
        owner_mask=decomposition_info.owner_mask(dims.CellDim),
    )


@pytest.mark.datatest
@pytest.mark.parametrize("experiment_description, date, initial_call", utils.STEPS)
def test_heat_fluxes_on_lake(
    *,
    data_provider: sb.IconSerialDataProvider,
    decomposition_info: decomposition.DecompositionInfo,
    icon_grid: icon_grid_.IconGrid,
    backend: model_backends.BackendLike,
    backend_allocator: gtx_typing.Allocator,
    date: str,
    initial_call: bool,
) -> None:
    step = {"date": date, "tile": "lake", "initial_call": initial_call}
    entry = data_provider.from_savepoint_jsbach_entry(**step)
    layer_exit = data_provider.from_savepoint_jsbach_surface_layer_exit(**step)
    balance_exit = data_provider.from_savepoint_jsbach_energy_balance_exit(**step)
    evaporation_exit = data_provider.from_savepoint_jsbach_evaporation_exit(**step)
    reference = data_provider.from_savepoint_jsbach_heat_fluxes_exit(**step)
    new_state = dataclasses.replace(
        utils.allocate(jsbach_states.LakeState, icon_grid, backend_allocator),
        ice_fraction=balance_exit.seb_fract_lice(),
    )
    fluxes = dataclasses.replace(
        utils.allocate(jsbach_states.LakeFluxes, icon_grid, backend_allocator),
        water_evaporation=evaporation_exit.hydro_evapo_wtr(),
        ice_evaporation=evaporation_exit.hydro_evapo_ice(),
    )

    heat_fluxes.HeatFluxes(grid=icon_grid, backend=backend).run_lake(
        forcing=utils.construct_forcing(entry),
        exchange=dataclasses.replace(
            utils.allocate(jsbach_states.SurfaceExchange, icon_grid, backend_allocator),
            heat_conductance=layer_exit.turb_ch(),
        ),
        balance=dataclasses.replace(
            utils.allocate(jsbach_states.LakeBalance, icon_grid, backend_allocator),
            water_static_energy=balance_exit.seb_s_lwtr(),
            ice_static_energy=balance_exit.seb_s_lice(),
        ),
        new_state=new_state,
        fluxes=fluxes,
    )

    # Worst difference times 1.1, rounded up to one digit. The sensible heat flux is exact on
    # embedded, `gtfn_cpu` rounds `cvd * T - s` only once (fused multiply-add).
    utils.assert_fields_on_tile(
        {
            # measured atol=0.0e+00, rtol=0.0e+00
            "latent_hflx_wtr": (
                new_state.water_latent_heat_flux,
                reference.seb_latent_hflx_wtr(),
                0.0,
                0.0,
            ),
            # measured atol=0.0e+00, rtol=0.0e+00
            "latent_hflx_ice": (
                new_state.ice_latent_heat_flux,
                reference.seb_latent_hflx_ice(),
                0.0,
                0.0,
            ),
            # measured atol=0.0e+00, rtol=0.0e+00
            "latent_hflx": (fluxes.latent_heat_flux, reference.seb_latent_hflx(), 0.0, 0.0),
            # measured atol=5.7e-13, rtol=1.8e-11
            "sensible_hflx_wtr": (
                new_state.water_sensible_heat_flux,
                reference.seb_sensible_hflx_wtr(),
                7e-13,
                0.0,
            ),
            # measured atol=5.7e-13, rtol=2.3e-11
            "sensible_hflx_ice": (
                new_state.ice_sensible_heat_flux,
                reference.seb_sensible_hflx_ice(),
                7e-13,
                0.0,
            ),
            # measured atol=5.7e-13, rtol=1.8e-11
            "sensible_hflx": (fluxes.sensible_heat_flux, reference.seb_sensible_hflx(), 7e-13, 0.0),
        },
        tile_fraction=entry.tile_fract(),
        owner_mask=decomposition_info.owner_mask(dims.CellDim),
    )
