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

from icon4py.model.atmosphere.subgrid_scale_physics.jsbach import jsbach_states, surface_layer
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
def test_surface_layer(
    *,
    data_provider: sb.IconSerialDataProvider,
    decomposition_info: decomposition.DecompositionInfo,
    icon_grid: icon_grid_.IconGrid,
    experiment: definitions.Experiment,
    backend: model_backends.BackendLike,
    backend_allocator: gtx_typing.Allocator,
    date: str,
    initial_call: bool,
    tile: str,
) -> None:
    step = {"date": date, "tile": tile, "initial_call": initial_call}
    entry = data_provider.from_savepoint_jsbach_entry(**step)
    reference = data_provider.from_savepoint_jsbach_surface_layer_exit(**step)
    forcing = utils.construct_forcing(entry)
    tile_fraction = entry.tile_fract()
    exchange = utils.allocate(jsbach_states.SurfaceExchange, icon_grid, backend_allocator)
    config = experiment.config.jsbach
    assert config is not None
    section = surface_layer.SurfaceLayer(grid=icon_grid, config=config, backend=backend)

    match tile:
        case "lake":
            section.run_lake(
                forcing=forcing,
                state=utils.construct_lake_state(entry),
                tile_fraction=tile_fraction,
                exchange=exchange,
            )
        case "glac":
            section.run_glacier(
                forcing=forcing,
                state=utils.construct_glacier_state(entry),
                tile_fraction=tile_fraction,
                exchange=exchange,
            )
        case "veg":
            section.run_vegetation(
                forcing=forcing,
                parameters=utils.construct_vegetation_parameters(entry),
                state=utils.construct_vegetation_state(entry),
                tile_fraction=tile_fraction,
                exchange=exchange,
            )

    # An input on the vegetation tile
    roughness_length = entry.turb_rough_m() if tile == "veg" else reference.turb_rough_m()
    # Worst difference times 1.1, rounded up to one digit. One unit in the last place of the
    # surface temperature changes `kh` by up to 7e-13 after the iterations.
    utils.assert_fields_on_tile(
        {
            # measured atol=4.3e-18, rtol=8.7e-16
            "rough_m": (exchange.momentum_roughness_length, roughness_length, 0.0, 1e-15),
            # measured atol=6.9e-17, rtol=2.1e-15
            "rough_h": (exchange.heat_roughness_length, reference.turb_rough_h(), 0.0, 3e-15),
            # measured atol=1.7e-14, rtol=2.0e-12
            "km": (exchange.momentum_drag_coefficient, reference.turb_km(), 0.0, 3e-12),
            # measured atol=1.7e-13, rtol=2.0e-12
            "kh": (exchange.heat_drag_coefficient, reference.turb_kh(), 0.0, 3e-12),
            # measured atol=6.6e-14, rtol=2.0e-12
            "ch": (exchange.heat_conductance, reference.turb_ch(), 0.0, 3e-12),
            # measured atol=1.5e-13, rtol=2.7e-13
            "interp_fac_2m": (
                exchange.heat_interpolation_factor_2m,
                reference.turb_interp_fac_2m(),
                0.0,
                3e-13,
            ),
            # measured atol=2.0e-13, rtol=1.8e-13
            "interp_fac_10m": (
                exchange.momentum_interpolation_factor_10m,
                reference.turb_interp_fac_10m(),
                0.0,
                2e-13,
            ),
        },
        tile_fraction=tile_fraction,
        owner_mask=decomposition_info.owner_mask(dims.CellDim),
    )
