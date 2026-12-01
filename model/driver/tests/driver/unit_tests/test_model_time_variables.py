# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for the step counter of ``driver_states.ModelTimeVariables`` (data-free)."""

import dataclasses
import datetime

from icon4py.model.driver import config as driver_config, driver_states


_DTIME = driver_config.relativetime_from_iso8601("PT120S")


def _driver_config(
    start_of_timestepping: datetime.datetime | None = None,
) -> driver_config.DriverConfig:
    start = datetime.datetime(2000, 1, 1, 0, 0, 0, tzinfo=datetime.UTC)
    end = datetime.datetime(2000, 1, 1, 1, 0, 0, tzinfo=datetime.UTC)
    config = driver_config.DriverConfig.make_initial(
        experiment_name="test",
        profiling_options=None,
        dtime=_DTIME,
        start_of_simulation=start,
        end_of_simulation=end,
    )
    if start_of_timestepping is None:
        return config
    return dataclasses.replace(config, start_of_timestepping=start_of_timestepping)


def test_time_step_number_fresh_run() -> None:
    model_time = driver_states.ModelTimeVariables(config=_driver_config())

    model_time.advance_simulation_datetime()
    assert model_time.time_step_number == 1
    model_time.advance_simulation_datetime()
    assert model_time.time_step_number == 2


def test_time_step_number_after_restart() -> None:
    # ICON restores marchuk_order from the restart attribute: the count is since the
    # simulation start, not since the restart
    start_of_timestepping = datetime.datetime(2000, 1, 1, 0, 0, 0, tzinfo=datetime.UTC) + 3 * _DTIME
    model_time = driver_states.ModelTimeVariables(config=_driver_config(start_of_timestepping))

    model_time.advance_simulation_datetime()
    assert model_time.time_step_number == 4
