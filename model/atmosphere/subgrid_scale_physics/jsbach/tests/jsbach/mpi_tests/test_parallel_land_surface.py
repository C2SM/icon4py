# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""Compare a step of the land on each rank's own cells with the archive of that rank."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from icon4py.model.common import model_backends
from icon4py.model.testing import parallel_helpers
from icon4py.model.testing.fixtures import backend, backend_allocator

from ..fixtures import *  # noqa: F403
from ..integration_tests import land_surface_utils, utils


if TYPE_CHECKING:
    import gt4py.next.typing as gtx_typing

    from icon4py.model.common.decomposition import definitions as decomposition
    from icon4py.model.common.grid import icon as icon_grid_
    from icon4py.model.testing import definitions, serialbox as sb


@pytest.mark.datatest
@pytest.mark.mpi
@pytest.mark.parametrize("experiment_description, date, initial_call", utils.STEPS)
@pytest.mark.parametrize("process_props", [True], indirect=True)
def test_parallel_land_surface(
    *,
    data_provider: sb.IconSerialDataProvider,
    process_props: decomposition.ProcessProperties,
    decomposition_info: decomposition.DecompositionInfo,
    icon_grid: icon_grid_.IconGrid,
    experiment: definitions.Experiment,
    backend: model_backends.BackendLike,
    backend_allocator: gtx_typing.Allocator,
    date: str,
    initial_call: bool,
) -> None:
    parallel_helpers.check_comm_size(process_props)
    parallel_helpers.log_process_properties(process_props)
    parallel_helpers.log_local_field_size(decomposition_info)
    land = land_surface_utils.construct_land_surface(
        land_surface_utils.get_entries(data_provider, date=date, initial_call=initial_call),
        icon_grid=icon_grid,
        experiment=experiment,
        backend=backend,
    )

    step = land_surface_utils.run_step(
        land,
        data_provider=data_provider,
        icon_grid=icon_grid,
        experiment=experiment,
        allocator=backend_allocator,
        date=date,
        initial_call=initial_call,
    )

    land_surface_utils.assert_step(
        step,
        data_provider=data_provider,
        decomposition_info=decomposition_info,
        date=date,
        initial_call=initial_call,
    )
