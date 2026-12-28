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

from icon4py.model.common import model_backends
from icon4py.model.testing import test_utils
from icon4py.model.testing.fixtures import backend, backend_allocator

from ..fixtures import *  # noqa: F403
from . import land_surface_utils, utils


if TYPE_CHECKING:
    import gt4py.next.typing as gtx_typing

    from icon4py.model.common.decomposition import definitions as decomposition
    from icon4py.model.common.grid import icon as icon_grid_
    from icon4py.model.testing import definitions, serialbox as sb


@pytest.mark.datatest
@pytest.mark.parametrize("experiment_description, date, initial_call", utils.STEPS)
def test_land_surface(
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


@pytest.mark.datatest
@pytest.mark.parametrize(
    "experiment_description, steps",
    [(utils.STEPS[0][0], utils.STEPS[:5]), (utils.STEPS[0][0], utils.STEPS[5:])],
    ids=["cold_start", "lake_ice"],
)
def test_land_surface_consecutive_steps(
    *,
    data_provider: sb.IconSerialDataProvider,
    decomposition_info: decomposition.DecompositionInfo,
    icon_grid: icon_grid_.IconGrid,
    experiment: definitions.Experiment,
    backend: model_backends.BackendLike,
    backend_allocator: gtx_typing.Allocator,
    steps: list[tuple[definitions.Experiment, str, bool]],
) -> None:
    """Every step starts from the result of the step before."""
    if test_utils.is_embedded(backend):
        pytest.skip("Five steps take more than 30 minutes, the single steps run on embedded")
    _, first_date, first_initial_call = steps[0]
    land = land_surface_utils.construct_land_surface(
        land_surface_utils.get_entries(
            data_provider, date=first_date, initial_call=first_initial_call
        ),
        icon_grid=icon_grid,
        experiment=experiment,
        backend=backend,
    )
    state = None
    for _, date, initial_call in steps:
        step = land_surface_utils.run_step(
            land,
            data_provider=data_provider,
            icon_grid=icon_grid,
            experiment=experiment,
            allocator=backend_allocator,
            date=date,
            initial_call=initial_call,
            state=state,
        )
        land_surface_utils.assert_step(
            step,
            data_provider=data_provider,
            decomposition_info=decomposition_info,
            date=date,
            initial_call=initial_call,
        )
        state = step.new_state
