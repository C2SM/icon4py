# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""The Marchuk order (which transport goes first) follows the parity given in the input."""

import pytest

from icon4py.model.atmosphere.tracer_advection import tracer_advection, tracer_advection_states
from icon4py.model.common import dimension as dims, field, quantities as qty
from icon4py.model.common.decomposition import definitions as decomposition
from icon4py.model.common.grid import simple
from icon4py.model.common.utils import data_allocation as data_alloc


class _Recorder:
    """Stands in for a horizontal or vertical advection: records that it ran."""

    def __init__(self, name: str, calls: list[str]) -> None:
        self._name = name
        self._calls = calls

    def run(self, **kwargs) -> None:
        self._calls.append(self._name)


def _input(grid, even_timestep: bool) -> tracer_advection.Advection.Input:
    def cell_k(quantity, extent=None):
        return field.zeros(quantity, grid, None)

    return tracer_advection.Advection.Input(
        qv=cell_k(qty.QvOnCellK),
        airmass_now=cell_k(qty.AirMassOnCellK),
        airmass_new=cell_k(qty.AirMassOnCellK),
        grf_tend_tracer=cell_k(qty.GrfTendencyOfTracerOnCellK),
        vn_traj=field.zeros(qty.VnOnEdgeK, grid, None),
        mass_flx_me=field.zeros(qty.HorizontalMassFluxOnEdgeK, grid, None),
        mass_flx_ic=cell_k(qty.VerticalMassFluxOnCellKHalf),
        dtime=1.0,
        even_timestep=even_timestep,
    )


def _output(grid) -> tracer_advection.Advection.Output:
    return tracer_advection.Advection.Output(
        qv=field.zeros(qty.QvOnCellK, grid, None),
        hfl_tracer=field.zeros(qty.HorizontalTracerFluxOnEdgeK, grid, None),
        vfl_tracer=field.zeros(qty.VerticalTracerFluxOnCellKHalf, grid, None),
    )


@pytest.mark.parametrize(
    "even_timestep, expected",
    [(True, ["v", "h", "v", "h"]), (False, ["h", "v", "h", "v"])],
)
def test_order_follows_input_parity(even_timestep: bool, expected: list[str]) -> None:
    grid = simple.simple_grid(allocator=None)
    ones = data_alloc.constant_field(grid, 1.0, dims.KDim, allocator=None)
    metric_state = tracer_advection_states.AdvectionMetricState(
        deepatmo_divh=ones,
        deepatmo_divzl=ones,
        deepatmo_divzu=ones,
        ddqz_z_full=data_alloc.constant_field(grid, 1.0, dims.CellDim, dims.KDim, allocator=None),
    )
    calls: list[str] = []
    advection = tracer_advection.GodunovSplittingAdvection(
        horizontal_advection=_Recorder("h", calls),
        vertical_advection=_Recorder("v", calls),
        grid=grid,
        metric_state=metric_state,
        backend=None,
        exchange=decomposition.SingleNodeExchange(),
    )

    output = _output(grid)
    for _ in range(2):
        advection.run(_input(grid, even_timestep), output)

    assert calls == expected
