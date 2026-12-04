# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import pytest

from icon4py.model.atmosphere.tracer_advection import tracer_advection_states
from icon4py.model.testing import serialbox
from icon4py.model.testing.fixtures.datatest import (
    advection_exit_savepoint,
    advection_init_savepoint,
    data_provider,
    date,
    decomposition_info,
)


@pytest.fixture
def construct_advection_lsq_state(
    interpolation_savepoint: serialbox.InterpolationSavepoint,
) -> tracer_advection_states.AdvectionLeastSquaresState:
    return tracer_advection_states.AdvectionLeastSquaresState(
        lsq_pseudoinv_1=interpolation_savepoint.lsq_pseudoinv_1(),
        lsq_pseudoinv_2=interpolation_savepoint.lsq_pseudoinv_2(),
    )
