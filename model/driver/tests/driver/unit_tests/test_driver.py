# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import logging
import pathlib
from unittest import mock

import gt4py.next.typing as gtx_typing
import pytest

from icon4py.model.atmosphere.dycore import solve_nonhydro as solve_nh
from icon4py.model.common import model_backends, state, states, time, utils as common_utils
from icon4py.model.common.decomposition import definitions as decomp_defs
from icon4py.model.common.grid import base
from icon4py.model.driver import config as driver_config, driver, driver_states, driver_utils
from icon4py.model.testing.fixtures import backend, backend_allocator, grid, grid_manager


_TEST_CONFIG_FILE = pathlib.Path(__file__).parent / "data" / "test_config.yml"


def test_time_integration_logs_statistics(
    grid: base.Grid,
    backend: model_backends.BackendLike,
    backend_allocator: gtx_typing.Allocator,
    caplog: pytest.LogCaptureFixture,
) -> None:
    config = driver_config.read_experiment_config_from_yaml(_TEST_CONFIG_FILE).with_overrides(
        driver={
            "end_of_simulation": time.NumTimeSteps(1),
            "ndyn_substeps": 1,
            "enable_statistics_logging": True,
            "apply_moist_thermodynamics_correction": False,
        },
        nonhydrostatic=solve_nh.NonHydrostaticConfig(),
    )
    icon4py_driver = driver.Icon4pyDriver(
        config=config,
        backend=backend,
        grid=grid,  # type: ignore[arg-type]  # the simple grid is not an IconGrid
        decomposition_info=decomp_defs.DecompositionInfo(),
        static_field_factories=mock.Mock(),
        granules=driver_utils.Granules(solve_nonhydro=mock.Mock()),
        model_time_variables=driver_states.ModelTimeVariables(config.driver),
        vertical_grid=driver_utils.create_vertical_grid(
            vertical_grid_config=config.vertical_grid, allocator=backend_allocator
        ),
        process_props=decomp_defs.SingleNodeProcessProperties(),
    )
    prognostics = state.allocate(states.PrognosticState, grid, backend_allocator)
    prognostics.rho.ndarray[1, 2] = 1.5  # type: ignore[index]  # NDArrayObject declares no __setitem__
    prognostics.vn.ndarray[3, 4] = -20.0  # type: ignore[index]  # NDArrayObject declares no __setitem__
    prognostics.w.ndarray[0, grid.num_levels] = -0.25  # type: ignore[index]  # NDArrayObject declares no __setitem__
    tracers = states.TracerState()

    with caplog.at_level(logging.INFO, logger=driver.__name__):
        icon4py_driver.time_integration(
            driver_states.DriverStates(
                prep_advection_prognostic=state.allocate(
                    states.PrepAdvection, grid, backend_allocator
                ),
                dycore_forcing=state.allocate(states.DycoreForcing, grid, backend_allocator),
                dycore_diagnostics=state.allocate(
                    states.DycoreDiagnostics, grid, backend_allocator
                ),
                diffusion_diagnostic=None,
                tracer_advection_diagnostic=None,
                prognostics=common_utils.TimeStepPair(prognostics, prognostics),
                tracers=common_utils.TimeStepPair(tracers, tracers),
                diagnostic=state.allocate(states.Diagnostics, grid, backend_allocator),
            )
        )

    assert (
        "MAX RHO:  1.50000e+00 at lvl    2, "
        "MAX VN: -2.00000e+01 at lvl    4, "
        f"MAX W: -2.50000e-01 at lvl {grid.num_levels:4d}"
    ) in caplog.text
