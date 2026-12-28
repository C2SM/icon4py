# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from icon4py.model.atmosphere.subgrid_scale_physics.jsbach import jsbach_states, surface_radiation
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
def test_surface_radiation_run_land(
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
    reference = data_provider.from_savepoint_jsbach_surface_radiation_exit(**step)
    construct_state = {
        "glac": utils.construct_glacier_state,
        "veg": utils.construct_vegetation_state,
    }[tile]
    radiation = utils.allocate(jsbach_states.LandRadiation, icon_grid, backend_allocator)

    surface_radiation.SurfaceRadiation(grid=icon_grid, backend=backend).run_land(
        forcing=utils.construct_forcing(entry), state=construct_state(entry), radiation=radiation
    )

    # Worst difference times 1.1, rounded up to one digit
    utils.assert_fields_on_tile(
        {
            # measured atol=3.4e-13, rtol=7.5e-11
            "rad_srf_net": (radiation.net_radiation, reference.rad_rad_srf_net(), 4e-13, 0.0),
        },
        tile_fraction=entry.tile_fract(),
        owner_mask=decomposition_info.owner_mask(dims.CellDim),
    )


@pytest.mark.datatest
@pytest.mark.parametrize("experiment_description, date, initial_call", utils.STEPS)
def test_surface_radiation_run_lake(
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
    reference = data_provider.from_savepoint_jsbach_surface_radiation_exit(**step)
    radiation = utils.allocate(jsbach_states.LakeRadiation, icon_grid, backend_allocator)

    surface_radiation.SurfaceRadiation(grid=icon_grid, backend=backend).run_lake(
        forcing=utils.construct_forcing(entry),
        state=utils.construct_lake_state(entry),
        radiation=radiation,
    )

    # Worst difference times 1.1, rounded up to one digit
    utils.assert_fields_on_tile(
        {
            # measured atol=3.4e-13, rtol=4.4e-12
            "rad_net_lwtr": (
                radiation.water_net_radiation,
                reference.rad_rad_net_lwtr(),
                4e-13,
                0.0,
            ),
            # measured atol=1.1e-13, rtol=1.8e-12
            "rad_net_lice": (
                radiation.ice_net_radiation,
                reference.rad_rad_net_lice(),
                2e-13,
                0.0,
            ),
        },
        tile_fraction=entry.tile_fract(),
        owner_mask=decomposition_info.owner_mask(dims.CellDim),
    )
