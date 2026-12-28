# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
from typing import Any

import numpy as np
import pytest

from icon4py.model.atmosphere.subgrid_scale_physics.jsbach.stencils.surface_radiation_stencils import (
    compute_net_radiation,
)
from icon4py.model.common import constants, dimension as dims, type_alias as ta
from icon4py.model.common.grid import base
from icon4py.model.testing import stencil_tests, test_utils


@pytest.mark.single_precision_ready
class TestComputeNetRadiation(stencil_tests.StencilTest):
    PROGRAM = compute_net_radiation
    OUTPUTS = ("net_radiation",)
    # Incoming and emitted radiation can cancel
    ABSOLUTE_TOLERANCE = 1.0e-10 if test_utils.wp_is_dp else 1.0e-3

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        surface_temperature: np.ndarray,
        visible_albedo: np.ndarray,
        near_infrared_albedo: np.ndarray,
        visible_down: np.ndarray,
        near_infrared_down: np.ndarray,
        longwave_down: np.ndarray,
        net_radiation: np.ndarray,
        horizontal_start: int,
        horizontal_end: int,
        **kwargs: Any,
    ) -> dict:
        shortwave = visible_down * (1.0 - visible_albedo) + near_infrared_down * (
            1.0 - near_infrared_albedo
        )
        longwave = constants.DEFAULT_SURFACE_EMISSIVITY * (
            longwave_down - constants.STEFAN_BOLTZMANN_CONSTANT * surface_temperature**4
        )
        cells = slice(horizontal_start, horizontal_end)
        out = net_radiation.copy()
        out[cells] = (shortwave + longwave)[cells]
        return dict(net_radiation=out)

    @stencil_tests.input_data_fixture
    def input_data(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid) -> dict:
        return dict(
            surface_temperature=data_alloc.random_field(
                dims.CellDim, low=230.0, high=320.0, dtype=ta.wpfloat
            ),
            visible_albedo=data_alloc.random_field(
                dims.CellDim, low=0.05, high=0.9, dtype=ta.wpfloat
            ),
            near_infrared_albedo=data_alloc.random_field(
                dims.CellDim, low=0.05, high=0.9, dtype=ta.wpfloat
            ),
            visible_down=data_alloc.random_field(
                dims.CellDim, low=0.0, high=600.0, dtype=ta.wpfloat
            ),
            near_infrared_down=data_alloc.random_field(
                dims.CellDim, low=0.0, high=600.0, dtype=ta.wpfloat
            ),
            longwave_down=data_alloc.random_field(
                dims.CellDim, low=100.0, high=500.0, dtype=ta.wpfloat
            ),
            net_radiation=data_alloc.zero_field(dims.CellDim),
            # Narrower than the field
            horizontal_start=1,
            horizontal_end=grid.num_cells - 1,
        )
