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

from icon4py.model.atmosphere.subgrid_scale_physics.jsbach import jsbach_states, phenology
from icon4py.model.common import dimension as dims, model_backends, time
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
def test_phenology(
    *,
    data_provider: sb.IconSerialDataProvider,
    decomposition_info: decomposition.DecompositionInfo,
    icon_grid: icon_grid_.IconGrid,
    experiment: definitions.Experiment,
    backend: model_backends.BackendLike,
    backend_allocator: gtx_typing.Allocator,
    date: str,
    initial_call: bool,
) -> None:
    step = {"date": date, "tile": "veg", "initial_call": initial_call}
    entry = data_provider.from_savepoint_jsbach_entry(**step)
    reference = data_provider.from_savepoint_jsbach_phenology_exit(**step)
    computed = utils.allocate(jsbach_states.Phenology, icon_grid, backend_allocator)
    end_of_step = time.AbsoluteTime.fromisoformat(date) + experiment.config.driver.dtime

    phenology.Phenology(grid=icon_grid, backend=backend).run(
        parameters=utils.construct_vegetation_parameters(entry),
        date=end_of_step,
        phenology=computed,
    )

    # Worst difference times 1.1, rounded up to one digit
    utils.assert_fields_on_tile(
        {
            # measured atol=8.9e-16, rtol=2.2e-16
            "lai": (computed.leaf_area_index, reference.pheno_lai(), 0.0, 3e-16),
            # measured atol=1.1e-16, rtol=2.2e-16
            "fract_fpc": (computed.vegetation_fraction, reference.pheno_fract_fpc(), 0.0, 3e-16),
        },
        tile_fraction=entry.tile_fract(),
        owner_mask=decomposition_info.owner_mask(dims.CellDim),
    )
