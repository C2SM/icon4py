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

from icon4py.model.atmosphere.subgrid_scale_physics.jsbach import jsbach_states, soil_properties
from icon4py.model.common import dimension as dims, model_backends
from icon4py.model.testing.fixtures import backend, backend_allocator

from ..fixtures import *  # noqa: F403
from . import utils


if TYPE_CHECKING:
    import gt4py.next.typing as gtx_typing

    from icon4py.model.common.decomposition import definitions as decomposition
    from icon4py.model.common.grid import icon as icon_grid_
    from icon4py.model.testing import serialbox as sb


@pytest.mark.datatest
@pytest.mark.parametrize("experiment_description, date, initial_call", utils.STEPS)
def test_soil_properties(
    *,
    data_provider: sb.IconSerialDataProvider,
    decomposition_info: decomposition.DecompositionInfo,
    icon_grid: icon_grid_.IconGrid,
    backend: model_backends.BackendLike,
    backend_allocator: gtx_typing.Allocator,
    date: str,
    initial_call: bool,
) -> None:
    step = {"date": date, "tile": "veg", "initial_call": initial_call}
    entry = data_provider.from_savepoint_jsbach_entry(**step)
    reference = utils.construct_soil_properties(
        data_provider.from_savepoint_jsbach_soil_properties_exit(**step)
    )
    properties = utils.allocate(jsbach_states.SoilProperties, icon_grid, backend_allocator)

    soil_properties.SoilProperties(
        grid=icon_grid, num_layers=utils.NUM_LAYERS, backend=backend
    ).run(parameters=utils.construct_vegetation_parameters(entry), soil_properties=properties)

    # Copies, so they are exact
    utils.assert_fields_on_tile(
        {
            name: (computed, getattr(reference, name), 0.0, 0.0)
            for name, computed in vars(properties).items()
        },
        tile_fraction=entry.tile_fract(),
        owner_mask=decomposition_info.owner_mask(dims.CellDim),
    )
