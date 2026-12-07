# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
from typing import Any

import gt4py.next as gtx
import numpy as np
import pytest

from icon4py.model.atmosphere.dycore.stencils.compute_exner_from_rhotheta import (
    _compute_exner_from_rhotheta,
)
from icon4py.model.common import constants, dimension as dims
from icon4py.model.common.grid import base
from icon4py.model.common.type_alias import wpfloat
from icon4py.model.testing import stencil_tests


class TestComputeExnerFromRhotheta(stencil_tests.StencilTest):
    PROGRAM = _compute_exner_from_rhotheta
    OUTPUTS = ("out",)

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        rho: np.ndarray,
        exner: np.ndarray,
        isochoric_heat_capacity: np.ndarray,
        rd_o_p0ref: float,
        **kwargs: Any,
    ) -> dict:
        theta_v = np.copy(exner)
        exner = np.exp(constants.RD / isochoric_heat_capacity * np.log(rd_o_p0ref * rho * theta_v))
        return dict(out=(theta_v, exner))

    @stencil_tests.input_data_fixture
    def input_data(
        data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid
    ) -> dict[str, Any]:
        rd_o_p0ref = wpfloat("20.0")
        rho = data_alloc.random_field(dims.CellDim, dims.KDim, low=1, high=2, dtype=wpfloat)
        exner = data_alloc.random_field(dims.CellDim, dims.KDim, low=1, high=2, dtype=wpfloat)
        isochoric_heat_capacity = data_alloc.random_field(
            dims.CellDim, dims.KDim, low=700.0, high=2000.0, dtype=wpfloat
        )
        theta_v = data_alloc.zero_field(dims.CellDim, dims.KDim, dtype=wpfloat)
        # a buffer of its own: `out` must not alias the `exner` the program reads
        exner_out = data_alloc.zero_field(dims.CellDim, dims.KDim, dtype=wpfloat)

        return dict(
            rho=rho,
            exner=exner,
            isochoric_heat_capacity=isochoric_heat_capacity,
            rd_o_p0ref=rd_o_p0ref,
            domain={
                dims.CellDim: (0, gtx.int32(grid.num_cells)),
                dims.KDim: (0, gtx.int32(grid.num_levels)),
            },
            out=(theta_v, exner_out),
        )
