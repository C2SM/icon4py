# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for the timer report of ``driver.driver_states`` (data-free)."""

import dataclasses
import logging
from typing import Any

import devtools
import pytest
from devtools.timer import TimerResult

from icon4py.model.common.decomposition import definitions as decomposition_defs
from icon4py.model.driver import driver_states


def _timings(wall_time: float = 10.0, **samples: list[float]) -> driver_states._RankTimings:
    return driver_states._RankTimings(samples=samples, wall_time=wall_time)


def _only_row(per_rank: list[driver_states._RankTimings]) -> driver_states._TimerRow:
    (row,) = driver_states._summarize_timers(per_rank).rows
    return row


def test_summary_names_the_ranks_with_the_min_median_and_max() -> None:
    row = _only_row(
        [
            _timings(solve_nh=[1.0, 2.0]),
            _timings(solve_nh=[4.0, 4.0]),
            _timings(solve_nh=[2.0, 3.0]),
        ]
    )

    assert row.min_total == (3.0, 0)
    assert row.median_total == (5.0, 2)
    assert row.max_total == (8.0, 1)
    assert row.min_calls == row.max_calls == (2, 0)


def test_summary_median_of_an_even_rank_count_is_the_lower_middle() -> None:
    row = _only_row([_timings(solve_nh=[t]) for t in (1.0, 4.0, 2.0, 3.0)])

    assert row.median_total == (2.0, 2)


def test_summary_ties_go_to_the_lowest_rank() -> None:
    row = _only_row([_timings(solve_nh=[t]) for t in (5.0, 3.0, 3.0, 5.0)])

    assert row.min_total == (3.0, 1)
    assert row.median_total == (3.0, 1)
    assert row.max_total == (5.0, 0)


def test_summary_counts_a_rank_without_samples_as_zero() -> None:
    row = _only_row([_timings(diffusion=[1.0]), _timings(diffusion=[])])

    assert row.min_total == (0.0, 1)
    assert row.min_calls == (0, 1)
    assert row.max_calls == (1, 0)


def test_summary_averages_the_shares_of_the_wall_time_over_the_ranks() -> None:
    summary = driver_states._summarize_timers(
        [
            _timings(wall_time=10.0, solve_nh=[1.0], diffusion=[1.0]),
            _timings(wall_time=20.0, solve_nh=[1.0], diffusion=[3.0]),
        ]
    )

    solve_nh, diffusion = summary.rows
    assert solve_nh.mean_share == pytest.approx((10.0 + 5.0) / 2)
    assert diffusion.mean_share == pytest.approx((10.0 + 15.0) / 2)
    assert summary.mean_timed_share == pytest.approx(20.0)
    assert summary.max_wall_time == (20.0, 1)


def test_summary_has_no_shares_without_a_positive_wall_time() -> None:
    summary = driver_states._summarize_timers([_timings(wall_time=0.0, solve_nh=[1.0])])

    assert summary.rows[0].mean_share is None
    assert summary.mean_timed_share is None


class _FakeComm:
    """Stands in for a communicator on which the other ranks sent ``others``."""

    def __init__(self, others: list[driver_states._RankTimings]) -> None:
        self._others = others

    def gather(self, obj: Any, root: int) -> list[Any]:
        assert root == 0
        return [obj, *self._others]


@dataclasses.dataclass(frozen=True)
class _FakeProcessProperties(decomposition_defs.ProcessProperties):
    comm: Any
    comm_size: int
    rank: int = 0
    comm_name: str = "fake"


def _record(timer: devtools.Timer, seconds: float) -> None:
    result = TimerResult(verbose=False)
    result.start, result.finish = 0.0, seconds
    timer.results.append(result)


def _cells(messages: list[str], timer_name: str) -> list[str]:
    (line,) = (m for m in messages if m.startswith(f"|{timer_name:^30}|"))
    return [cell.strip() for cell in line.split("|")[1:-1]]


def test_report_of_a_single_rank(caplog: pytest.LogCaptureFixture) -> None:
    timers = driver_states.TimerCollection(["solve_nh", "diffusion"])
    _record(timers.timers["solve_nh"], 0.5)
    _record(timers.timers["solve_nh"], 1.5)

    with caplog.at_level(logging.INFO, logger=driver_states.__name__):
        timers.show_timer_report(
            total_wall_time=4.0,
            process_props=decomposition_defs.SingleNodeProcessProperties(),
        )

    assert "===== ICON4Py timer report (1 rank) =====" in caplog.messages
    assert _cells(caplog.messages, "solve_nh") == [
        "solve_nh",
        "2",
        "2.00000000 (r0)",
        "2.00000000 (r0)",
        "2.00000000 (r0)",
        "50.00",
    ]
    assert _cells(caplog.messages, "diffusion") == ["diffusion", "not started", "", "", "", ""]
    assert (
        "total wall-clock time of the simulation (slowest rank): 4.00000000 s (r0)"
        in caplog.messages
    )
    assert "timed regions: 50.00% of wall time on average over the ranks; 50.00% untimed" in (
        caplog.messages
    )


def test_report_gathers_the_ranks_on_the_root(caplog: pytest.LogCaptureFixture) -> None:
    timers = driver_states.TimerCollection(["solve_nh", "diffusion"])
    _record(timers.timers["solve_nh"], 0.5)
    _record(timers.timers["solve_nh"], 1.5)
    others = [
        _timings(wall_time=8.0, solve_nh=[3.0, 3.0], diffusion=[1.0]),
        _timings(wall_time=3.0, solve_nh=[1.0, 0.5], diffusion=[1.0]),
    ]

    with caplog.at_level(logging.INFO, logger=driver_states.__name__):
        timers.show_timer_report(
            total_wall_time=4.0,
            process_props=_FakeProcessProperties(comm=_FakeComm(others), comm_size=3),
        )

    assert "===== ICON4Py timer report (3 ranks) =====" in caplog.messages
    assert _cells(caplog.messages, "solve_nh") == [
        "solve_nh",
        "2",
        "1.50000000 (r2)",
        "2.00000000 (r0)",
        "6.00000000 (r1)",
        f"{(50.0 + 75.0 + 50.0) / 3:.2f}",
    ]
    assert _cells(caplog.messages, "diffusion")[1] == "0-1"
    assert (
        "total wall-clock time of the simulation (slowest rank): 8.00000000 s (r1)"
        in caplog.messages
    )
    errors = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
    assert errors == ["timer 'diffusion': call counts differ across ranks: min 0 (r0), max 1 (r1)"]


def test_report_is_logged_by_the_root_only(caplog: pytest.LogCaptureFixture) -> None:
    class _NonRootComm:
        def gather(self, obj: Any, root: int) -> None:
            return None

    timers = driver_states.TimerCollection(["solve_nh"])
    _record(timers.timers["solve_nh"], 1.0)

    with caplog.at_level(logging.DEBUG, logger=driver_states.__name__):
        timers.show_timer_report(
            total_wall_time=4.0,
            process_props=_FakeProcessProperties(comm=_NonRootComm(), comm_size=2, rank=1),
        )

    assert caplog.records == []
