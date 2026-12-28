# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from icon4py.model.common import dimension as dims, type_alias as ta


if TYPE_CHECKING:
    import gt4py.next as gtx

    from icon4py.model.common.grid import base
    from icon4py.model.testing import stencil_tests


def construct_cell_fields(
    data_alloc: stencil_tests.DataAllocationWrapper,
    grid: base.Grid,
    names: tuple[str, ...],
    cases: list[tuple[float, ...]],
) -> dict[str, gtx.Field]:
    """Repeat the `cases`, one per cell, so that all of them are inside `1:num_cells - 1`."""
    assert len(cases) <= grid.num_cells - 2
    values = np.roll(np.resize(np.array(cases), (grid.num_cells, len(names))), 1, axis=0)
    return {
        name: data_alloc.as_field(values[:, i].astype(ta.wpfloat), dims.CellDim)
        for i, name in enumerate(names)
    }
