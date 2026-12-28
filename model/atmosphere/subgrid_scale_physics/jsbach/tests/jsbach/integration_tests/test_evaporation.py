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

from icon4py.model.atmosphere.subgrid_scale_physics.jsbach import evaporation, jsbach_states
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
def test_evaporation_on_land(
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
    reference = data_provider.from_savepoint_jsbach_evaporation_exit(**step)
    forcing = utils.construct_forcing(entry)
    exchange = dataclasses.replace(
        utils.allocate(jsbach_states.SurfaceExchange, icon_grid, backend_allocator),
        heat_conductance=layer_exit.turb_ch(),
    )
    balance = dataclasses.replace(
        utils.allocate(jsbach_states.LandBalance, icon_grid, backend_allocator),
        saturation_humidity=balance_exit.seb_qsat_star(),
    )
    fluxes = utils.allocate(jsbach_states.VegetationFluxes, icon_grid, backend_allocator)
    section = evaporation.Evaporation(grid=icon_grid, backend=backend)

    match tile:
        case "glac":
            section.run_glacier(
                forcing=forcing,
                state=utils.construct_glacier_state(entry),
                exchange=exchange,
                balance=balance,
                fluxes=fluxes,
            )
        case "veg":
            section.run_vegetation(
                forcing=forcing,
                state=utils.construct_vegetation_state(entry),
                exchange=exchange,
                balance=balance,
                fluxes=fluxes,
            )

    # Worst difference times 1.1, rounded up to one digit
    fields = {
        # measured atol=1.1e-18, rtol=1.0e+00
        "evapotrans": (fluxes.evapotranspiration, reference.hydro_evapotrans(), 2e-18, 0.0),
        # measured atol=0.0e+00, rtol=0.0e+00
        "evapopot": (fluxes.potential_evaporation, reference.hydro_evapopot(), 0.0, 0.0),
    }
    if tile == "veg":
        # measured atol=0.0e+00, rtol=0.0e+00
        fields["transpiration"] = (fluxes.transpiration, reference.hydro_transpiration(), 0.0, 0.0)
    utils.assert_fields_on_tile(
        fields,
        tile_fraction=entry.tile_fract(),
        owner_mask=decomposition_info.owner_mask(dims.CellDim),
    )


@pytest.mark.datatest
@pytest.mark.parametrize("experiment_description, date, initial_call", utils.STEPS)
def test_evaporation_on_lake(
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
    reference = data_provider.from_savepoint_jsbach_evaporation_exit(**step)
    fluxes = utils.allocate(jsbach_states.LakeFluxes, icon_grid, backend_allocator)

    evaporation.Evaporation(grid=icon_grid, backend=backend).run_lake(
        forcing=utils.construct_forcing(entry),
        new_state=dataclasses.replace(
            utils.allocate(jsbach_states.LakeState, icon_grid, backend_allocator),
            ice_fraction=balance_exit.seb_fract_lice(),
        ),
        exchange=dataclasses.replace(
            utils.allocate(jsbach_states.SurfaceExchange, icon_grid, backend_allocator),
            heat_conductance=layer_exit.turb_ch(),
        ),
        balance=dataclasses.replace(
            utils.allocate(jsbach_states.LakeBalance, icon_grid, backend_allocator),
            water_saturation_humidity=balance_exit.seb_qsat_lwtr(),
            ice_saturation_humidity=balance_exit.seb_qsat_lice(),
        ),
        fluxes=fluxes,
    )

    # Worst difference times 1.1, rounded up to one digit
    utils.assert_fields_on_tile(
        {
            # measured atol=0.0e+00, rtol=0.0e+00
            "evapo_wtr": (fluxes.water_evaporation, reference.hydro_evapo_wtr(), 0.0, 0.0),
            # measured atol=0.0e+00, rtol=0.0e+00
            "evapo_ice": (fluxes.ice_evaporation, reference.hydro_evapo_ice(), 0.0, 0.0),
            # measured atol=0.0e+00, rtol=0.0e+00
            "evapotrans": (fluxes.evapotranspiration, reference.hydro_evapotrans(), 0.0, 0.0),
            # measured atol=0.0e+00, rtol=0.0e+00
            "evapopot": (fluxes.potential_evaporation, reference.hydro_evapopot(), 0.0, 0.0),
        },
        tile_fraction=entry.tile_fract(),
        owner_mask=decomposition_info.owner_mask(dims.CellDim),
    )
