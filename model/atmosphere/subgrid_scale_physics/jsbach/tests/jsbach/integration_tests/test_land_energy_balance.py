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

from icon4py.model.atmosphere.subgrid_scale_physics.jsbach import jsbach_states, land_energy_balance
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
def test_land_energy_balance(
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
    radiation_exit = data_provider.from_savepoint_jsbach_surface_radiation_exit(**step)
    layer_exit = data_provider.from_savepoint_jsbach_surface_layer_exit(**step)
    reference = data_provider.from_savepoint_jsbach_energy_balance_exit(**step)
    end_reference = data_provider.from_savepoint_jsbach_temperature_exit(**step)
    tile_fraction = entry.tile_fract()
    balance = utils.allocate(jsbach_states.LandBalance, icon_grid, backend_allocator)
    inputs = {
        "forcing": utils.construct_forcing(entry),
        "radiation": jsbach_states.LandRadiation(net_radiation=radiation_exit.rad_rad_srf_net()),
        "exchange": dataclasses.replace(
            utils.allocate(jsbach_states.SurfaceExchange, icon_grid, backend_allocator),
            heat_conductance=layer_exit.turb_ch(),
            heat_interpolation_factor_2m=layer_exit.turb_interp_fac_2m(),
        ),
        "tile_fraction": tile_fraction,
        "balance": balance,
        "dtime": entry.dtime(),
        "is_first_step": entry.get_metadata("is_first_step")["is_first_step"],
    }
    section = land_energy_balance.LandEnergyBalance(grid=icon_grid, backend=backend)

    new_state: jsbach_states.LandState
    match tile:
        case "glac":
            new_state = utils.allocate(jsbach_states.GlacierState, icon_grid, backend_allocator)
            section.run_glacier(
                state=utils.construct_glacier_state(entry), new_state=new_state, **inputs
            )
        case "veg":
            fractions_exit = data_provider.from_savepoint_jsbach_wet_fractions_exit(
                pass_number=1, **step
            )
            new_state = utils.allocate(jsbach_states.VegetationState, icon_grid, backend_allocator)
            section.run_vegetation(
                state=utils.construct_vegetation_state(entry),
                fractions=dataclasses.replace(
                    utils.allocate(jsbach_states.VegetationFractions, icon_grid, backend_allocator),
                    ground_snow=fractions_exit.hydro_fract_snow(),
                ),
                new_state=new_state,
                **inputs,
            )
    section.run_surface_temperature(new_state=new_state, balance=balance)

    # Worst difference times 1.1, rounded up to one digit. The change of the saturation humidity
    # with temperature is a finite difference over 0.001 K, which amplifies rounding: one unit in the
    # last place of the humidity changes the temperature by up to 1.5e-11 K.
    utils.assert_fields_on_tile(
        {
            # measured atol=1.9e-11, rtol=7.2e-14
            "t_unfilt": (new_state.surface_temperature, reference.seb_t_unfilt(), 0.0, 8e-14),
            # measured atol=1.9e-11, rtol=7.2e-14
            "t": (new_state.surface_temperature, end_reference.seb_t(), 0.0, 8e-14),
            # measured atol=1.9e-11, rtol=7.2e-14
            "t_srf": (balance.ground_temperature, reference.seb_t_srf(), 0.0, 8e-14),
            # measured atol=1.4e-03, rtol=2.9e-13
            "t_rad4": (balance.radiative_temperature_pow4, end_reference.seb_t_rad4(), 0.0, 4e-13),
            # measured atol=1.5e-03, rtol=3.2e-13
            "t_eff4": (balance.effective_temperature_pow4, reference.seb_t_eff4(), 0.0, 4e-13),
            # measured atol=3.8e-14, rtol=7.5e-11
            "qsat_star": (balance.saturation_humidity, reference.seb_qsat_star(), 5e-14, 0.0),
            # measured atol=1.4e-08, rtol=7.2e-14
            "s_star": (balance.static_energy, reference.seb_s_star(), 0.0, 8e-14),
            # measured atol=6.9e-07, rtol=4.1e-11
            "le_phase_change": (
                balance.phase_change_heat,
                reference.seb_le_phase_change(),
                8e-07,
                0.0,
            ),
            # measured atol=1.4e-11, rtol=7.2e-14
            "interp_fac_tsfc": (
                balance.temperature_interpolation_term,
                reference.turb_interp_fac_tsfc(),
                0.0,
                8e-14,
            ),
        },
        tile_fraction=tile_fraction,
        owner_mask=decomposition_info.owner_mask(dims.CellDim),
    )
