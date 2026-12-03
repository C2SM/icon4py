# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""A physics driver with stub processes, for the unit tests."""

from __future__ import annotations

import datetime
from collections.abc import Sequence

import gt4py.next as gtx
import gt4py.next.typing as gtx_typing
import numpy as np

from icon4py.model.atmosphere.subgrid_scale_physics.physics_driver import (
    physics_driver,
    physics_process,
    physics_state,
    process_time_control,
    static_fields,
)
from icon4py.model.common import (
    component,
    dimension as dims,
    field,
    quantities as qty,
    state,
    states,
)
from icon4py.model.common.decomposition import definitions as decomposition
from icon4py.model.common.grid import base as base_grid
from icon4py.model.common.utils import data_allocation as data_alloc


T0 = datetime.datetime(2024, 1, 1, 0, 0, 0)
DT = datetime.timedelta(seconds=300)


def time_control(
    process_dtime: datetime.timedelta = DT,
    start: datetime.datetime = T0,
    end: datetime.datetime = T0 + datetime.timedelta(days=1),
    driver_dtime: datetime.timedelta = DT,
    simulation_start: datetime.datetime = T0,
) -> process_time_control.ProcessTimeControl:
    return process_time_control.ProcessTimeControl(
        driver_dtime=driver_dtime,
        process_dtime=process_dtime,
        window_start=start,
        window_end=end,
        start_of_simulation=simulation_start,
    )


def driver(
    grid: base_grid.Grid,
    backend: gtx_typing.Backend | None,
    processes: Sequence[physics_process.PhysicsProcess] = (),
    exchange: decomposition.ExchangeRuntime | None = None,
) -> physics_driver.PhysicsDriver:
    # neutral geometry: primal_normal_cell_x = 1, primal_normal_cell_y = 0, c_lin_e = 0.5, so
    # the two-neighbour projection of a uniform u-tendency onto the edges is the identity
    return physics_driver.PhysicsDriver(
        processes,
        dtime=DT,
        grid=grid,
        static_state=static_fields.PhysicsDriverStaticState(
            ddqz_z_full=data_alloc.constant_field(
                grid, 100.0, dims.CellDim, dims.KDim, allocator=backend
            ),
            rbf_vec_coeff_c1=data_alloc.zero_field(
                grid, dims.CellDim, dims.C2E2C2EDim, allocator=backend
            ),
            rbf_vec_coeff_c2=data_alloc.zero_field(
                grid, dims.CellDim, dims.C2E2C2EDim, allocator=backend
            ),
            primal_normal_cell_x=data_alloc.constant_field(
                grid, 1.0, dims.EdgeDim, dims.E2CDim, allocator=backend
            ),
            primal_normal_cell_y=data_alloc.zero_field(
                grid, dims.EdgeDim, dims.E2CDim, allocator=backend
            ),
            c_lin_e=data_alloc.constant_field(
                grid, 0.5, dims.EdgeDim, dims.E2CDim, allocator=backend
            ),
        ),
        exchange=exchange if exchange is not None else decomposition.SingleNodeExchange(),
        backend=backend,
    )


def prognostics(
    grid: base_grid.Grid,
    backend: gtx_typing.Backend | None,
    *,
    rho: float = 1.2,
    exner: float = 0.95,
    theta_v: float = 300.0,
) -> states.PrognosticState:
    """Uniform prognostics, zero winds."""
    values = {"rho": rho, "exner": exner, "theta_v": theta_v}
    return state.allocate(
        states.PrognosticState, grid, backend, fill=lambda name, _: values.get(name, 0.0)
    )


def tracers(
    grid: base_grid.Grid, backend: gtx_typing.Backend | None, *, qv: float = 1e-3
) -> states.TracerState:
    """All six tracers, qv uniform, the others zero."""
    return state.allocate(
        states.TracerState, grid, backend, fill=lambda name, _: qv if name == "qv" else 0.0
    )


def make_input(
    prognostic: states.PrognosticState,
    tracer_state: states.TracerState,
    *,
    simulation_current_datetime: datetime.datetime = T0 + DT,
    air_mass: field.Field[qty.AirMassOnCellK] | None = None,
    perturbed_exner: field.Field[qty.PerturbedExnerOnCellK] | None = None,
) -> physics_driver.PhysicsDriver.Input:
    return physics_driver.PhysicsDriver.Input(
        vn=prognostic.vn,
        w=prognostic.w,
        exner=prognostic.exner,
        theta_v=prognostic.theta_v,
        rho=prognostic.rho,
        qv=tracer_state.qv,
        qc=tracer_state.qc,
        qi=tracer_state.qi,
        qr=tracer_state.qr,
        qs=tracer_state.qs,
        qg=tracer_state.qg,
        air_mass=air_mass,
        perturbed_exner=perturbed_exner,
        simulation_current_datetime=simulation_current_datetime,
    )


def make_output(
    grid: base_grid.Grid,
    backend: gtx_typing.Backend | None,
    prognostic: states.PrognosticState,
    tracer_state: states.TracerState,
    *,
    diagnostics: states.Diagnostics | None = None,
    perturbed_exner: field.Field[qty.PerturbedExnerOnCellK] | None = None,
) -> physics_driver.PhysicsDriver.Output:
    """The output continuing the given states, with new diagnostics on `grid` if none."""
    if diagnostics is None:
        diagnostics = state.allocate(states.Diagnostics, grid, backend)
    return physics_driver.PhysicsDriver.Output(
        vn=prognostic.vn,
        w=prognostic.w,
        exner=prognostic.exner,
        theta_v=prognostic.theta_v,
        qv=tracer_state.qv,
        qc=tracer_state.qc,
        qi=tracer_state.qi,
        qr=tracer_state.qr,
        qs=tracer_state.qs,
        qg=tracer_state.qg,
        temperature=diagnostics.temperature,
        virtual_temperature=diagnostics.virtual_temperature,
        pressure=diagnostics.pressure,
        pressure_ifc=diagnostics.pressure_ifc,
        u=diagnostics.u,
        v=diagnostics.v,
        perturbed_exner=perturbed_exner,
    )


def filled[S: state.State](
    cls: type[S], grid: base_grid.Grid, backend: gtx_typing.Backend | None, **values: float
) -> S:
    """A state of `cls` with the given uniform leaves, zero elsewhere."""
    return state.allocate(cls, grid, backend, fill=lambda name, _: values.get(name, 0.0))


def zero_physics_state(
    grid: base_grid.Grid, backend: gtx_typing.Backend | None, *, step_start: datetime.datetime
) -> physics_state.PhysicsState:
    """A physics state of zero fields with the given step start."""
    return state.allocate(physics_state.PhysicsState, grid, backend, step_start=step_start)


class RecorderInput(state.State):
    """The field leaves of the physics state and a surface flux, which a process may provide."""

    vn: field.Field[qty.VnOnEdgeK]
    w: field.Field[qty.WOnCellKHalf]
    exner: field.Field[qty.ExnerOnCellK]
    theta_v: field.Field[qty.ThetaVOnCellK]
    rho: field.Field[qty.RhoOnCellK]
    qv: field.Field[qty.QvOnCellK]
    qc: field.Field[qty.QcOnCellK]
    qi: field.Field[qty.QiOnCellK]
    qr: field.Field[qty.QrOnCellK]
    qs: field.Field[qty.QsOnCellK]
    qg: field.Field[qty.QgOnCellK]
    temperature: field.Field[qty.TemperatureOnCellK]
    virtual_temperature: field.Field[qty.VirtualTemperatureOnCellK]
    pressure: field.Field[qty.PressureOnCellK]
    pressure_ifc: field.Field[qty.PressureOnCellKHalf]
    u: field.Field[qty.UOnCellK]
    v: field.Field[qty.VOnCellK]
    air_mass: field.Field[qty.AirMassOnCellK] | None = None
    sensible_heat_flux: field.Field[qty.SensibleHeatFluxOnCell] | None = None


class Recorder(component.Component[RecorderInput, state.State]):
    """
    A component that writes fixed values into the leaves of its output and records the inputs
    it ran on, with a copy of the qv each one read.

    The driver allocates the process's output buffer from `Output`: the concrete state the
    recorder writes, so `recording` declares a subclass per output shape.

    """

    Input = RecorderInput
    Output = state.State

    def __init__(self, values: dict[str, float]) -> None:
        self.values = values
        self.states: list[RecorderInput] = []
        self.qv_read: list[np.ndarray] = []

    def run(self, input: RecorderInput, output: state.State) -> state.State:
        self.states.append(input)
        self.qv_read.append(input.qv.asnumpy().copy())
        for name, value in self.values.items():
            getattr(output, name).ndarray[...] = value
        return output


def recording(
    output: type[state.State],
    values: dict[str, float],
    time_control: process_time_control.ProcessTimeControl,
    grid: base_grid.Grid,
    backend: gtx_typing.Backend | None,
) -> tuple[physics_process.PhysicsProcess[RecorderInput, state.State], Recorder]:
    """
    A process running a `Recorder` that writes `values` into its `output`-shaped outputs. The
    process's cache is allocated on `grid` with `backend`.
    """

    class _Recorder(Recorder):
        """A `Recorder` whose outputs are `output`-shaped, so the driver can allocate them."""

        Output = output

    recorder = _Recorder(values)
    process = physics_process.PhysicsProcess(
        component=recorder,
        time_control=time_control,
        grid=grid,
        allocator=backend,
    )
    return process, recorder


class RecordingExchange(decomposition.SingleNodeExchange):
    """Records the halo exchanges as (dim, field identities), so their order and targets are assertable."""

    def __init__(self) -> None:
        self.events: list[tuple[gtx.Dimension, list[int]]] = []

    def start(
        self,
        dim: gtx.Dimension,
        *fields: gtx.Field | data_alloc.NDArray,
        stream: decomposition.StreamLike = decomposition.DEFAULT_STREAM,
    ) -> decomposition.ExchangeResult:
        self.events.append((dim, [id(f) for f in fields]))
        return super().start(dim, *fields, stream=stream)
