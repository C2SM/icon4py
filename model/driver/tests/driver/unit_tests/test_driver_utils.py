# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for ``driver.driver_utils`` (data-free)."""

import itertools
import logging
from collections.abc import Iterator

import pytest

from icon4py.model.common.decomposition import definitions as decomposition_defs
from icon4py.model.driver import driver_states, driver_utils


# MCH_CH_R04B09 has divdamp_fac = 0.004, so the enhanced factor is 8 * 0.004 = 0.032.
# That is the value of divdamp_fac_o2 recorded in its solve-nonhydro savepoints.
@pytest.mark.parametrize(
    ("elapsed_time_in_seconds", "expected"),
    [
        (0.0, 0.032),
        (5.0, 0.032),
        (1800.0, 0.032),
        # linear decrease from 8 * divdamp_fac to zero between 1800 s and 7200 s
        (4500.0, 0.016),
        (7200.0, 0.0),
        (7201.0, 0.0),
    ],
)
def test_spinup_second_order_divdamp_factor(
    elapsed_time_in_seconds: float, expected: float
) -> None:
    factor = driver_utils.spinup_second_order_divdamp_factor(
        elapsed_time_in_seconds=elapsed_time_in_seconds,
        fourth_order_divdamp_factor=0.004,
    )
    assert factor == pytest.approx(expected)


def test_spinup_second_order_divdamp_factor_decreases_after_the_initial_period() -> None:
    factors = [
        driver_utils.spinup_second_order_divdamp_factor(
            elapsed_time_in_seconds=float(elapsed_time_in_seconds),
            fourth_order_divdamp_factor=0.004,
        )
        for elapsed_time_in_seconds in range(1800, 7201, 100)
    ]
    assert all(later < earlier for earlier, later in itertools.pairwise(factors)), factors


@pytest.fixture
def restore_logging() -> Iterator[None]:
    """Undo what ``configure_logging`` changes, so that other tests keep their logging."""
    names = [
        "icon4py.model",
        "icon4py.model.driver",
        driver_states.timer_report_log.name,
        "filelock",
        "factory.generate",
        "blib2to3",
    ]
    levels = {name: logging.getLogger(name).level for name in names}
    root = logging.getLogger()
    root_level, root_handlers = root.level, list(root.handlers)
    yield
    for name, level in levels.items():
        logging.getLogger(name).setLevel(level)
    root.setLevel(root_level)
    root.handlers[:] = root_handlers


def test_timer_report_is_printed_at_warning_level(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    restore_logging: None,
) -> None:
    monkeypatch.setattr(driver_utils, "DRIVER_LOGGING_LEVEL", "warning")
    driver_utils.configure_logging(logging_level="warning", print_distributed_debug_msg=False)
    timers = driver_states.TimerCollection(["step"])
    timers.timers["step"].start().capture()

    driver_states.log.info("an info line of the driver")
    timers.show_timer_report(
        total_wall_time=1.0, process_props=decomposition_defs.SingleNodeProcessProperties()
    )

    messages = [record.getMessage() for record in caplog.records]
    assert "an info line of the driver" not in messages
    assert any(
        message.startswith("total wall-clock time of the simulation") for message in messages
    ), messages
