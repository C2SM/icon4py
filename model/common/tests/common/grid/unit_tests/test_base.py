# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import gt4py.next as gtx
import gt4py.next.typing as gtx_typing

from icon4py.model.common import dimension as dims, model_backends
from icon4py.model.common.grid import base, gridfile, simple
from icon4py.model.common.utils import data_allocation as data_alloc
from icon4py.model.testing.fixtures import backend


def test_replace_skip_values(backend: model_backends.BackendLike) -> None:
    grid = simple.simple_grid(allocator=model_backends.get_allocator(backend))
    domain = (dims.CellDim, dims.C2E2CDim)
    xp = data_alloc.import_array_ns(model_backends.get_allocator(backend))
    neighbor_table = data_alloc.random_field(
        grid,
        *domain,
        low=0,
        high=grid.num_cells,
        dtype=gtx.int32,
        allocator=model_backends.get_allocator(backend),
    ).ndarray
    neighbor_table[0, 1:] = gridfile.GridFile.INVALID_INDEX  # type: ignore[index] # NDArrayObject Protocol doesn't support this

    assert xp.any(neighbor_table == gridfile.GridFile.INVALID_INDEX)
    testee = base._replace_skip_values(domain, neighbor_table)
    assert not xp.any(testee == gridfile.GridFile.INVALID_INDEX)
