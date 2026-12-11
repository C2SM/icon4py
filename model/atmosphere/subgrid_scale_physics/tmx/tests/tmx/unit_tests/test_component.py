# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause


"""Tests of the typed tmx component's contract: its input and output states."""

import dataclasses
import datetime

import gt4py.next.typing as gtx_typing
import pytest

from icon4py.model.atmosphere.subgrid_scale_physics.physics_driver import physics_state
from icon4py.model.atmosphere.subgrid_scale_physics.tmx import (
    component as tmx_component,
    config as tmx_config,
    tmx_states,
)
from icon4py.model.common import model_backends, state
from icon4py.model.common.decomposition import definitions as decomposition
from icon4py.model.common.grid import base as base_grid, simple, states as grid_states
from icon4py.model.testing import component_tests
from icon4py.model.testing.fixtures import backend, backend_like, grid, grid_manager


_FLUXES = tuple(field.name for field in dataclasses.fields(tmx_states.TmxSurfaceFluxState))


def _physics_state(**kwargs: object) -> physics_state.PhysicsState:
    return state.allocate(
        physics_state.PhysicsState,
        simple.simple_grid(),
        None,
        step_start=datetime.datetime(2008, 9, 1),
        **kwargs,
    )


class TestTmx(component_tests.ComponentTest, component_tests.CollectInputTest):
    collect_input = staticmethod(tmx_component.collect_input)

    @pytest.fixture
    def component(
        self, grid: base_grid.Grid, backend: model_backends.BackendLike
    ) -> tmx_component.Tmx:
        return tmx_component.Tmx(
            grid=grid,
            config=tmx_config.TmxConfig(),
            metric_state=component_tests.random_dataclass(
                tmx_states.TmxMetricState, grid, model_backends.get_allocator(backend)
            ),
            interpolation_state=component_tests.random_dataclass(
                tmx_states.TmxInterpolationState, grid, model_backends.get_allocator(backend)
            ),
            edge_params=component_tests.random_dataclass(
                grid_states.EdgeParams, grid, model_backends.get_allocator(backend)
            ),
            cell_params=component_tests.random_dataclass(
                grid_states.CellParams, grid, model_backends.get_allocator(backend)
            ),
            dtime=datetime.timedelta(seconds=10),
            backend=backend,
            exchange=decomposition.SingleNodeExchange(),
        )

    @pytest.fixture
    def pstate(self) -> physics_state.PhysicsState:
        return _physics_state()

    @pytest.mark.parametrize(
        "present, missing", [(_FLUXES, "air_mass"), (("air_mass",), "evapotranspiration")]
    )
    def test_collect_input_requires_the_air_mass_and_the_surface_fluxes(
        self, present: tuple[str, ...], missing: str
    ) -> None:
        with pytest.raises(ValueError, match=missing):
            tmx_component.collect_input(_physics_state(only=present))
