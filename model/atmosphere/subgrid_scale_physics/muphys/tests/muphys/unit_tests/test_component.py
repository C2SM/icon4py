# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""Tests of the muphys component around a stand-in for the granule."""

import dataclasses
import datetime
from typing import Any

import gt4py.next.typing as gtx_typing
import numpy as np
import pytest

from icon4py.model.atmosphere.subgrid_scale_physics.muphys import component as muphys_component
from icon4py.model.atmosphere.subgrid_scale_physics.muphys.core import definitions as muphys_defs
from icon4py.model.atmosphere.subgrid_scale_physics.physics_driver import physics_state
from icon4py.model.common import dimension as dims, field_type_aliases as fa, state
from icon4py.model.common.grid import base as base_grid
from icon4py.model.common.utils import data_allocation as data_alloc
from icon4py.model.testing import component_tests
from icon4py.model.testing.fixtures import backend, backend_like, grid, grid_manager


DTIME = datetime.timedelta(seconds=10)


@dataclasses.dataclass
class GranuleStandIn:
    """Writes what the granule writes: tend_t = 1, tend_qv = 2, pflx = 3."""

    calls: list[dict[str, Any]] = dataclasses.field(default_factory=list)

    def __call__(self, *, tend_t: Any, tend_q: Any, pflx: Any, **kwargs: Any) -> None:
        self.calls.append({"tend_t": tend_t, "tend_q": tend_q, "pflx": pflx, **kwargs})
        tend_t.ndarray[...] = 1.0
        tend_q.v.ndarray[...] = 2.0
        pflx.ndarray[...] = 3.0


class TestMuphys(component_tests.ComponentTest, component_tests.CollectInputTest):
    collect_input = staticmethod(muphys_component.collect_input)

    @pytest.fixture
    def compute(self) -> GranuleStandIn:
        return GranuleStandIn()

    @pytest.fixture
    def dz(self, grid: base_grid.Grid, backend: gtx_typing.Backend | None) -> fa.CellKField[float]:
        return data_alloc.constant_field(grid, 100.0, dims.CellDim, dims.KDim, allocator=backend)

    @pytest.fixture
    def component(
        self,
        grid: base_grid.Grid,
        backend: gtx_typing.Backend | None,
        compute: GranuleStandIn,
        dz: fa.CellKField[float],
    ) -> muphys_component.Muphys:
        return muphys_component.Muphys(
            grid=grid, dtime=DTIME, qnc=100.0, dz=dz, backend_like=backend, compute=compute
        )

    @pytest.fixture
    def pstate(
        self, grid: base_grid.Grid, backend: gtx_typing.Backend | None
    ) -> physics_state.PhysicsState:
        return state.allocate(
            physics_state.PhysicsState, grid, backend, step_start=datetime.datetime(2024, 1, 1)
        )

    def test_run_hands_the_granule_the_state_and_the_outputs(
        self,
        component: muphys_component.Muphys,
        compute: GranuleStandIn,
        dz: fa.CellKField[float],
        input: muphys_component.Muphys.Input,
        output: muphys_component.Muphys.Output,
    ) -> None:
        component.run(input, output)

        np.testing.assert_array_equal(output.tend_temperature.asnumpy(), 1.0)
        np.testing.assert_array_equal(output.tend_qv.asnumpy(), 2.0)
        np.testing.assert_array_equal(output.tend_qc.asnumpy(), 0.0)
        np.testing.assert_array_equal(output.pflx.asnumpy(), 3.0)
        (call,) = compute.calls
        assert call["dz"] is dz
        for name in ("te", "p", "rho"):
            assert call[name] is getattr(input, name), name
        for s in muphys_defs.SPECIES:
            assert getattr(call["q_in"], s) is getattr(input, f"q{s}"), s
            assert getattr(call["tend_q"], s) is getattr(output, f"tend_q{s}"), s
        assert call["tend_t"] is output.tend_temperature
        for name in muphys_defs.PRECIP_DIAGNOSTICS:
            assert call[name] is getattr(output, name), name
