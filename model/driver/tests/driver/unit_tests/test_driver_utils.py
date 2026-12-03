# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for ``driver.driver_utils`` (data-free)."""

import datetime
import itertools

import pytest

from icon4py.model.atmosphere.subgrid_scale_physics.muphys import component as muphys_component
from icon4py.model.atmosphere.subgrid_scale_physics.physics_driver import physics_state
from icon4py.model.atmosphere.subgrid_scale_physics.surface import component as surface_component
from icon4py.model.atmosphere.subgrid_scale_physics.tmx import component as tmx_component
from icon4py.model.common import state
from icon4py.model.common.grid import simple
from icon4py.model.driver import driver_utils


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


def test_the_aes_processes_collect_their_inputs_from_the_state_and_the_surface() -> None:
    grid = simple.simple_grid()
    phy_state = state.allocate(
        physics_state.PhysicsState, grid, None, step_start=datetime.datetime(2008, 9, 1)
    )
    outputs = {
        c: state.allocate(c.Output, grid, None)
        for c in (muphys_component.Muphys, surface_component.Surface, tmx_component.Tmx)
    }
    # what each input may read: the physics state, then the surface fluxes
    expected = {f.quantity: f for f in state.fields(outputs[surface_component.Surface]).values()}
    expected |= {f.quantity: f for f in state.fields(phy_state).values()}

    for component_, output in outputs.items():
        others = [o for o in outputs.values() if o is not output]
        input = state.collect(component_.Input, phy_state, *others)
        for name, field_ in state.fields(input).items():
            assert field_ is expected[field_.quantity], f"{component_.__name__}.{name}"
