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

from icon4py.model.atmosphere.subgrid_scale_physics.jsbach import albedo, jsbach_states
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
@pytest.mark.parametrize("tile", ["lake", "glac", "veg"])
def test_albedo(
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
    balance = data_provider.from_savepoint_jsbach_energy_balance_exit(**step)
    reference = data_provider.from_savepoint_jsbach_albedo_exit(**step)
    metadata = entry.get_metadata("is_first_step", "is_radiation_next")
    is_albedo_step = metadata["is_first_step"] or metadata["is_radiation_next"]
    section = albedo.Albedo(grid=icon_grid, backend=backend)

    # Worst difference times 1.1, rounded up to one digit
    match tile:
        case "lake":
            new_state = dataclasses.replace(
                utils.allocate(jsbach_states.LakeState, icon_grid, backend_allocator),
                ice_temperature=balance.seb_t_lice(),
                ice_snow=balance.hydro_weq_snow_lice(),
                ice_fraction=balance.seb_fract_lice(),
            )
            section.run_lake(
                forcing=utils.construct_forcing(entry),
                state=utils.construct_lake_state(entry),
                new_state=new_state,
                is_albedo_step=is_albedo_step,
            )
            computed = {
                # measured atol=0.0, rtol=0.0
                "albedo_lice": (new_state.ice_albedo, reference.rad_albedo_lice(), 0.0, 0.0),
                # measured atol=0.0, rtol=0.0
                "alb_vis": (new_state.albedo, reference.rad_alb_vis(), 0.0, 0.0),
            }
        case "glac":
            new_state = dataclasses.replace(
                utils.allocate(jsbach_states.GlacierState, icon_grid, backend_allocator),
                surface_temperature=balance.seb_t_unfilt(),
            )
            section.run_glacier(
                forcing=utils.construct_forcing(entry),
                state=utils.construct_glacier_state(entry),
                new_state=new_state,
                is_albedo_step=is_albedo_step,
            )
        case "veg":
            fractions = data_provider.from_savepoint_jsbach_wet_fractions_exit(
                **step, pass_number=2
            )
            phenology = data_provider.from_savepoint_jsbach_phenology_exit(**step)
            new_state = dataclasses.replace(
                utils.allocate(jsbach_states.VegetationState, icon_grid, backend_allocator),
                surface_temperature=balance.seb_t_unfilt(),
            )
            section.run_vegetation(
                parameters=utils.construct_vegetation_parameters(entry),
                phenology=utils.construct_phenology(phenology),
                fractions=utils.construct_vegetation_fractions(fractions),
                state=utils.construct_vegetation_state(entry),
                new_state=new_state,
                is_albedo_step=is_albedo_step,
            )
    if tile != "lake":
        computed = {
            # measured atol=1.7e-16, rtol=4.7e-16
            "alb_vis": (new_state.visible_albedo, reference.rad_alb_vis(), 0.0, 6e-16),
            # measured atol=1.7e-16, rtol=4.7e-16
            "alb_nir": (new_state.near_infrared_albedo, reference.rad_alb_nir(), 0.0, 6e-16),
        }

    utils.assert_fields_on_tile(
        computed,
        tile_fraction=entry.tile_fract(),
        owner_mask=decomposition_info.owner_mask(dims.CellDim),
    )
