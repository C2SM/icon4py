# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""The Marchuk order (which transport goes first) follows the parity given in the input."""

import pytest

from . import simple_advection


@pytest.mark.parametrize(
    "even_timestep, expected",
    [(True, ["v", "h", "v", "h"]), (False, ["h", "v", "h", "v"])],
)
def test_order_follows_input_parity(even_timestep: bool, expected: list[str]) -> None:
    calls: list[str] = []
    grid, advection = simple_advection.simple_godunov(
        simple_advection.Recorder("h", calls), simple_advection.Recorder("v", calls)
    )

    output = simple_advection.advection_output(grid)
    for _ in range(2):
        advection.run(simple_advection.advection_input(grid, even_timestep=even_timestep), output)

    assert calls == expected
