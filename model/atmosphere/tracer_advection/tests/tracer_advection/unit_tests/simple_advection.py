# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""A Godunov splitting advection on the simple grid, with stub horizontal and vertical advections."""

from collections.abc import Collection
from typing import Any

from icon4py.model.atmosphere.tracer_advection import tracer_advection, tracer_advection_states
from icon4py.model.common import dimension as dims, field, quantities as qty
from icon4py.model.common.decomposition import definitions as decomposition
from icon4py.model.common.grid import simple
from icon4py.model.common.utils import data_allocation as data_alloc


class Recorder:
    """Stands in for a horizontal or vertical advection: records that it ran, and with what."""

    def __init__(self, name: str, calls: list[str]) -> None:
        self._name = name
        self._calls = calls
        self.kwargs: list[dict[str, Any]] = []

    def run(self, **kwargs: Any) -> None:
        self._calls.append(self._name)
        self.kwargs.append(kwargs)


def simple_godunov(
    horizontal: Recorder, vertical: Recorder
) -> tuple[Any, tracer_advection.GodunovSplittingAdvection]:
    grid = simple.simple_grid(allocator=None)
    ones = data_alloc.constant_field(grid, 1.0, dims.KDim, allocator=None)
    metric_state = tracer_advection_states.AdvectionMetricState(
        deepatmo_divh=ones,
        deepatmo_divzl=ones,
        deepatmo_divzu=ones,
        ddqz_z_full=data_alloc.constant_field(grid, 1.0, dims.CellDim, dims.KDim, allocator=None),
    )
    advection = tracer_advection.GodunovSplittingAdvection(
        horizontal_advection=horizontal,  # type: ignore[arg-type]  # stub
        vertical_advection=vertical,  # type: ignore[arg-type]  # stub
        grid=grid,
        metric_state=metric_state,
        backend=None,
        exchange=decomposition.SingleNodeExchange(),
    )
    return grid, advection


def _zeros(name_format: str, tracer: str, grid: Any) -> Any:
    return field.zeros(getattr(qty, name_format.format(tracer.capitalize())), grid, None)


def advection_input(
    grid: Any,
    *,
    even_timestep: bool,
    tracers: Collection[str] = ("qv",),
    grf_tend: Collection[str] | None = None,
) -> tracer_advection.Advection.Input:
    """The input with `tracers` at now; `grf_tend` (default: the tracers) have a boundary tendency."""
    grf_tend = tuple(tracers) if grf_tend is None else grf_tend
    leaves: dict[str, Any] = {
        **{name: _zeros("{}OnCellK", name, grid) for name in tracers},
        **{f"grf_tend_{name}": _zeros("GrfTendencyOf{}OnCellK", name, grid) for name in grf_tend},
    }
    return tracer_advection.Advection.Input(
        airmass_now=field.zeros(qty.AirMassOnCellK, grid, None),
        airmass_new=field.zeros(qty.AirMassOnCellK, grid, None),
        vn_traj=field.zeros(qty.VnOnEdgeK, grid, None),
        mass_flx_me=field.zeros(qty.HorizontalMassFluxOnEdgeK, grid, None),
        mass_flx_ic=field.zeros(qty.VerticalMassFluxOnCellKHalf, grid, None),
        dtime=1.0,
        even_timestep=even_timestep,
        **leaves,
    )


def advection_output(
    grid: Any,
    *,
    tracers: Collection[str] = ("qv",),
    fluxes: Collection[str] | None = None,
    ddt_qv_adv: bool = False,
) -> tracer_advection.Advection.Output:
    """The output with `tracers` at next; `fluxes` (default: the tracers) have flux leaves."""
    fluxes = tuple(tracers) if fluxes is None else fluxes
    leaves: dict[str, Any] = {
        **{name: _zeros("{}OnCellK", name, grid) for name in tracers},
        **{f"hfl_{name}": _zeros("HorizontalFluxOf{}OnEdgeK", name, grid) for name in fluxes},
        **{f"vfl_{name}": _zeros("VerticalFluxOf{}OnCellKHalf", name, grid) for name in fluxes},
    }
    if ddt_qv_adv:
        leaves["ddt_qv_adv"] = field.zeros(qty.TendencyOfQvDueToAdvectionOnCellK, grid, None)
    return tracer_advection.Advection.Output(**leaves)
