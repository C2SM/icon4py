# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import dataclasses
import enum
import functools
import logging
import statistics
from typing import TYPE_CHECKING, NamedTuple

import devtools

import icon4py.model.common.utils as common_utils
from icon4py.model.common import (
    dimension as dims,
    model_backends,
    model_options,
    state,
    states,
    time,
    type_alias as ta,
)
from icon4py.model.common.decomposition import definitions as decomposition_defs
from icon4py.model.common.grid import horizontal as h_grid, icon as icon_grid
from icon4py.model.common.interpolation import interpolation_attributes
from icon4py.model.common.interpolation.stencils import edge_2_cell_vector_rbf_interpolation
from icon4py.model.common.old_states import static_fields
from icon4py.model.driver import config as driver_config


if TYPE_CHECKING:
    from collections.abc import Sequence

    import gt4py.next.typing as gtx_typing


log = logging.getLogger(__name__)
#: Logger of the timer report. ``driver_utils.configure_logging`` keeps it at INFO
#: whatever the log level, so that the report is printed in every run.
timer_report_log = logging.getLogger(f"{__name__}.timer_report")


class DriverStates(NamedTuple):
    """
    Initialized states for the driver run.

    Attributes:
        prep_advection_prognostic: Fields collecting data for advection during the solve nonhydro timestep.
        dycore_forcing: The tendencies and increments the dycore reads.
        dycore_diagnostics: The diagnostics the dycore keeps between the substeps.
        diffusion_diagnostic: Initial state for diffusion diagnostic variables.
        tracer_advection_diagnostic: Initial state for tracer advection diagnostic variables.
        prognostics: Initial state for prognostic variables (double buffered, swapped
            once per dynamics substep).
        tracers: Initial tracer state (double buffered, swapped once per time step).
        diagnostic: Initial state for global diagnostic variables.
    """

    prep_advection_prognostic: states.PrepAdvection | None
    dycore_forcing: states.DycoreForcing | None
    dycore_diagnostics: states.DycoreDiagnostics | None
    diffusion_diagnostic: states.DiffusionDiagnostics | None
    tracer_advection_diagnostic: states.AdvectionDiagnostics | None
    prognostics: common_utils.TimeStepPair[states.PrognosticState]
    tracers: common_utils.TimeStepPair[states.TracerState]
    diagnostic: states.Diagnostics


class ModelTimeVariables:
    """
    Runtime time/date variables derived from config at initialisation.
    """

    simulation_current_datetime: time.AbsoluteTime
    simulation_start_datetime: time.AbsoluteTime
    simulation_end_datetime: time.AbsoluteTime
    n_time_steps: time.NumTimeSteps
    dtime: time.RelativeTime
    ndyn_substeps_var: int
    max_ndyn_substeps: int
    elapsed_time_in_seconds: ta.wpfloat
    is_first_step_in_simulation: bool
    cfl_watch_mode: bool

    def __init__(self, config: driver_config.DriverConfig) -> None:
        self._init_from_config(config)

    def _init_from_config(self, config: driver_config.DriverConfig) -> None:
        self.simulation_start_datetime = config.start_of_simulation
        # The time loop starts at the beginning of the simulation, unless restarting.
        self.simulation_current_datetime = config.start_of_timestepping
        match config.end_of_simulation:
            case time.NumTimeSteps() as n:
                self.n_time_steps = n
                requested_simulation_end_datetime = config.start_of_timestepping + n * config.dtime
            case time.RelativeTime() as relative:
                self.n_time_steps = int(relative / config.dtime)
                requested_simulation_end_datetime = config.start_of_timestepping + relative
            case time.AbsoluteTime() as absolute:
                self.n_time_steps = int((absolute - config.start_of_timestepping) / config.dtime)
                requested_simulation_end_datetime = absolute

        self.simulation_end_datetime = (
            config.start_of_timestepping + self.n_time_steps * config.dtime
        )

        if requested_simulation_end_datetime != self.simulation_end_datetime:
            raise ValueError(
                f"The requested end_of_simulation is not an integer number of time steps. Requested: {requested_simulation_end_datetime}, computed: {self.simulation_end_datetime}"
            )

        self.dtime = config.dtime
        # measured from the beginning of the simulation, also when restarting (just for consistency with fortran)
        self.elapsed_time_in_seconds = ta.wpfloat(
            (config.start_of_timestepping - config.start_of_simulation).total_seconds()
        )
        self.ndyn_substeps_var = config.ndyn_substeps
        self.max_ndyn_substeps = config.ndyn_substeps + 7
        self.is_first_step_in_simulation = (
            config.start_of_timestepping == config.start_of_simulation
        )
        self.cfl_watch_mode = False

        if self.n_time_steps <= 0:
            raise ValueError("n_time_steps must be positive.")

    @functools.cached_property
    def dtime_in_seconds(self) -> ta.wpfloat:
        return ta.wpfloat(self.dtime.total_seconds())

    @property
    def substep_timestep(self) -> ta.wpfloat:
        return ta.wpfloat(self.dtime_in_seconds / self.ndyn_substeps_var)

    @property
    def elapsed_time_at_step_midpoint_in_seconds(self) -> ta.wpfloat:
        """
        Elapsed time at the middle of the current time step.

        elapsed_time_global = (jstep - 0.5) * dtime in mo_nh_stepping.f90, with a
        one-based jstep. 'advance_simulation_datetime' is called before the step is
        integrated, so 'elapsed_time_in_seconds' is already at the end of it.
        """
        return ta.wpfloat(self.elapsed_time_in_seconds - 0.5 * self.dtime_in_seconds)

    def advance_simulation_datetime(self) -> None:
        self.simulation_current_datetime += self.dtime
        self.elapsed_time_in_seconds += self.dtime_in_seconds

    def update_ndyn_substeps(self, new_ndyn_substeps: int) -> None:
        self.ndyn_substeps_var = new_ndyn_substeps

    def update_cfl_watch_mode(self, mode: bool) -> None:
        self.cfl_watch_mode = mode

    def reset(self, config: driver_config.DriverConfig) -> None:
        """
        Re-initialize all time-integration-related runtime values from the given config.
        """
        self._init_from_config(config)

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"simulation_current_datetime={self.simulation_current_datetime!r}, "
            f"n_time_steps={self.n_time_steps}, "
            f"dtime={self.dtime}, "
            f"is_first_step={self.is_first_step_in_simulation})"
        )


class DriverTimers(enum.Enum):
    SOLVE_NH_FIRST_STEP = "solve_nh_first_step"
    SOLVE_NH = "solve_nh"
    DIFFUSION_FIRST_STEP = "diffusion_first_step"
    DIFFUSION = "diffusion"
    #: assembly of the output state at capture steps: diagnostics computation + host
    #: transfer (no sample at steps nobody captures)
    OUTPUT_ASSEMBLE = "output_assemble"
    #: handover to the IO monitor: gather/halo stripping + file writing (writes only at
    #: capture steps; a near-zero sample otherwise)
    OUTPUT_STORE = "output_store"


class _RankTimings(NamedTuple):
    """What one rank contributes to the timer report."""

    #: elapsed time of every call, in seconds, per timer
    samples: dict[str, list[float]]
    #: wall-clock duration of the whole simulation on the rank, in seconds
    wall_time: float


class _RankValue(NamedTuple):
    value: float
    rank: int


class _TimerRow(NamedTuple):
    name: str
    min_calls: _RankValue
    max_calls: _RankValue
    #: statistics over the ranks of the rank's cumulative time in the timer, in seconds
    min_total: _RankValue
    median_total: _RankValue
    max_total: _RankValue
    #: mean over the ranks of the cumulative time as a percentage of the rank's wall
    #: time; ``None`` if some rank has no positive wall time
    mean_share: float | None


class _TimerSummary(NamedTuple):
    rows: list[_TimerRow]
    max_wall_time: _RankValue
    #: mean over the ranks of the timed share of the rank's wall time, in percent;
    #: ``None`` if some rank has no positive wall time
    mean_timed_share: float | None


def _at_lowest_rank(value: float, values: Sequence[float]) -> _RankValue:
    """``value``, one of the per-rank ``values``, with the lowest rank that has it."""
    return _RankValue(value, values.index(value))


def _mean_percentage(parts: Sequence[float], wholes: Sequence[float]) -> float:
    return statistics.mean(100 * p / w for p, w in zip(parts, wholes, strict=True))


def _summarize_timers(per_rank: Sequence[_RankTimings]) -> _TimerSummary:
    """Aggregate the timings of all ranks, ``per_rank[i]`` being those of rank ``i``.

    A rank's figure for a timer is its cumulative time in it, zero if it never ran the
    timer. The median is ``statistics.median_low``, so that some rank has it.
    """
    wall_times = [t.wall_time for t in per_rank]
    has_wall_time = all(w > 0 for w in wall_times)
    rows = []
    for name in per_rank[0].samples:
        calls = [len(t.samples[name]) for t in per_rank]
        totals = [sum(t.samples[name]) for t in per_rank]
        rows.append(
            _TimerRow(
                name=name,
                min_calls=_at_lowest_rank(min(calls), calls),
                max_calls=_at_lowest_rank(max(calls), calls),
                min_total=_at_lowest_rank(min(totals), totals),
                median_total=_at_lowest_rank(statistics.median_low(totals), totals),
                max_total=_at_lowest_rank(max(totals), totals),
                mean_share=_mean_percentage(totals, wall_times) if has_wall_time else None,
            )
        )
    timed = [sum(sum(s) for s in t.samples.values()) for t in per_rank]
    return _TimerSummary(
        rows=rows,
        max_wall_time=_at_lowest_rank(max(wall_times), wall_times),
        mean_timed_share=_mean_percentage(timed, wall_times) if has_wall_time else None,
    )


def _format_at_rank(rank_value: _RankValue) -> str:
    return f"{rank_value.value:.8f} (r{rank_value.rank})"


@dataclasses.dataclass
class TimerCollection:
    timer_names: dataclasses.InitVar[list[str]]
    timers: dict[str, devtools.Timer] = dataclasses.field(init=False)

    def __post_init__(self, timer_names: str | list[str]) -> None:
        self.timers = {}
        self.add_timers(timer_names)

    def add_timers(self, timer_names: str | list[str]) -> None:
        for timer in timer_names:
            assert timer not in self.timers, f"Timer '{timer}' is already defined."
            self.timers[timer] = devtools.Timer(timer, dp=6, verbose=False)

    def show_timer_report(
        self,
        total_wall_time: float,
        process_props: decomposition_defs.ProcessProperties,
    ) -> None:
        """Log the per-timer statistics over the ranks.

        ``total_wall_time`` is the wall-clock duration of the whole simulation on this
        rank, in seconds. For each timer, the report shows the minimum, median and
        maximum over the ranks of the rank's cumulative time in it, each with the lowest
        rank that has it, and the mean over the ranks of that time as a percentage of
        the rank's wall time. The percentages need not sum to 100: the difference is
        time spent outside any timer.

        Collective on ``process_props.comm``: rank 0 gathers the timings and alone logs
        the report. A timer called a different number of times on different ranks is
        logged as an error.

        The report goes to ``timer_report_log``, which is printed at every log level.
        """
        samples = {}
        for timer_name, timer in self.timers.items():
            times = []
            for r in timer.results:
                if not r.finish:
                    r.capture()
                times.append(r.elapsed())
            samples[timer_name] = times
        timings = _RankTimings(samples=samples, wall_time=total_wall_time)
        if process_props.is_single_rank():
            per_rank = [timings]
        else:
            per_rank = process_props.comm.gather(timings, root=0)
            if process_props.rank != 0:
                return
        summary = _summarize_timers(per_rank)

        n_ranks = len(per_rank)
        timer_report_log.info(
            f"===== ICON4Py timer report ({n_ranks} rank{'s' if n_ranks > 1 else ''}) ====="
        )
        table_titles = (
            f"|{'timer name':^30}|"
            f"{'no. of times called':^23}|"
            f"{'min total (s) (rank)':^23}|"
            f"{'median total (s) (rank)':^23}|"
            f"{'max total (s) (rank)':^23}|"
            f"{'avg % of wall time':^23}|"
        )
        timer_report_log.info(table_titles)
        timer_report_log.info("-" * len(table_titles))
        for row in summary.rows:
            if row.max_calls.value == 0:
                timer_report_log.info(f"|{row.name:^30}|{'not started':^23}|" + f"{'':^23}|" * 4)
                continue
            calls = (
                f"{row.min_calls.value}"
                if row.min_calls.value == row.max_calls.value
                else f"{row.min_calls.value}-{row.max_calls.value}"
            )
            share = f"{row.mean_share:.2f}" if row.mean_share is not None else "n/a"
            timer_report_log.info(
                f"|{row.name:^30}|"
                f"{calls:^23}|"
                f"{_format_at_rank(row.min_total):^23}|"
                f"{_format_at_rank(row.median_total):^23}|"
                f"{_format_at_rank(row.max_total):^23}|"
                f"{share:^23}|"
            )
        if summary.mean_timed_share is not None:
            timer_report_log.info("-" * len(table_titles))
            timer_report_log.info(
                f"total wall-clock time of the simulation (slowest rank): "
                f"{summary.max_wall_time.value:.8f} s (r{summary.max_wall_time.rank})"
            )
            timer_report_log.info(
                f"timed regions: {summary.mean_timed_share:.2f}% of wall time on average over "
                f"the ranks; {100 - summary.mean_timed_share:.2f}% untimed"
            )
        for row in summary.rows:
            if row.min_calls.value != row.max_calls.value:
                timer_report_log.error(
                    f"timer '{row.name}': call counts differ across ranks: "
                    f"min {row.min_calls.value} (r{row.min_calls.rank}), "
                    f"max {row.max_calls.value} (r{row.max_calls.rank})"
                )


def assemble_driver_states(
    *,
    grid: icon_grid.IconGrid,
    allocator: gtx_typing.Allocator,
    backend: model_backends.BackendLike,
    exchange: decomposition_defs.ExchangeRuntime,
    static_fields: static_fields.StaticFieldFactories,
    prognostic_state_now: states.PrognosticState,
    tracer_state_now: states.TracerState,
    diagnostic_state: states.Diagnostics,
    experiment_config: driver_config.ExperimentConfig,
    dycore_forcing: states.DycoreForcing | None,
    dycore_diagnostics: states.DycoreDiagnostics | None,
    prep_adv: states.PrepAdvection | None,
) -> DriverStates:
    prognostic_state_next = state.allocate(states.PrognosticState, grid, allocator)
    state.copy(prognostic_state_now, prognostic_state_next)
    prognostic_states = common_utils.TimeStepPair(prognostic_state_now, prognostic_state_next)
    tracer_state_next = state.allocate(
        states.TracerState, grid, allocator, only=tuple(state.fields(tracer_state_now))
    )
    state.copy(tracer_state_now, tracer_state_next)
    tracer_states = common_utils.TimeStepPair(tracer_state_now, tracer_state_next)

    cell_domain = h_grid.domain(dims.CellDim)
    end_cell_lateral_boundary_level_2 = grid.end_index(
        cell_domain(h_grid.Zone.LATERAL_BOUNDARY_LEVEL_2)
    )
    end_cell_end = grid.end_index(cell_domain(h_grid.Zone.END))

    rbf_vec_coeff_c1 = static_fields.interpolation.get(interpolation_attributes.RBF_VEC_COEFF_C1)
    rbf_vec_coeff_c2 = static_fields.interpolation.get(interpolation_attributes.RBF_VEC_COEFF_C2)

    model_options.bind_backend(
        edge_2_cell_vector_rbf_interpolation.edge_2_cell_vector_rbf_interpolation, backend
    )(
        p_e_in=prognostic_states.current.vn,
        ptr_coeff_1=rbf_vec_coeff_c1,
        ptr_coeff_2=rbf_vec_coeff_c2,
        p_u_out=diagnostic_state.u,
        p_v_out=diagnostic_state.v,
        horizontal_start=end_cell_lateral_boundary_level_2,
        horizontal_end=end_cell_end,
        vertical_start=0,
        vertical_end=grid.num_levels,
        offset_provider=grid.connectivities,
    )
    exchange.exchange(dims.CellDim, diagnostic_state.u, diagnostic_state.v)

    diffusion_enabled = experiment_config.diffusion is not None
    tracer_advection_enabled = experiment_config.tracer_advection is not None

    diffusion_diagnostic_state = (
        state.allocate(states.DiffusionDiagnostics, grid, allocator) if diffusion_enabled else None
    )
    tracer_advection_diagnostic_state = (
        state.allocate(states.AdvectionDiagnostics, grid, allocator)
        if tracer_advection_enabled
        else None
    )

    return DriverStates(
        prep_advection_prognostic=prep_adv,
        dycore_forcing=dycore_forcing,
        dycore_diagnostics=dycore_diagnostics,
        tracer_advection_diagnostic=tracer_advection_diagnostic_state,
        diffusion_diagnostic=diffusion_diagnostic_state,
        prognostics=prognostic_states,
        tracers=tracer_states,
        diagnostic=diagnostic_state,
    )
