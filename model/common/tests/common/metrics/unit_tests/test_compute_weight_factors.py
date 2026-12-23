# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
from __future__ import annotations

from typing import TYPE_CHECKING

import gt4py.next as gtx
import pytest

from icon4py.model.common import dimension as dims, model_backends, model_options, type_alias as ta
from icon4py.model.common.decomposition import definitions as decomposition
from icon4py.model.common.metrics import compute_weight_factors as weight_factors
from icon4py.model.common.utils import data_allocation as data_alloc
from icon4py.model.testing import test_utils
from icon4py.model.testing.fixtures import (
    backend,
    backend_allocator,
    data_provider,
    download_ser_data,
    experiment,
    experiment_description,
    grid_savepoint,
    icon_grid,
    metrics_savepoint,
    process_props,
)


if TYPE_CHECKING:
    import gt4py.next.typing as gtx_typing

    from icon4py.model.common.grid import base as base_grid
    from icon4py.model.testing import serialbox as sb


@pytest.mark.embedded_remap_error
@pytest.mark.datatest
def test_compute_wgtfac_c(
    icon_grid: base_grid.Grid,
    metrics_savepoint: sb.MetricSavepoint,
    backend: model_backends.BackendLike,
    backend_allocator: gtx_typing.Allocator,
) -> None:
    wgtfac_c = data_alloc.zero_field(
        icon_grid,
        dims.CellDim,
        dims.KHalfDim,
        dtype=ta.wpfloat,
        allocator=backend_allocator,
    )
    wgtfac_c_ref = metrics_savepoint.wgtfac_c()
    z_ifc = metrics_savepoint.z_ifc()

    vertical_end = icon_grid.num_levels

    model_options.bind_backend(weight_factors.compute_wgtfac_c, backend)(
        wgtfac_c,
        z_ifc,
        nlev=vertical_end,
        horizontal_start=0,
        horizontal_end=icon_grid.num_cells,
        vertical_start=0,
        vertical_end=vertical_end + 1,
        offset_provider={},
    )

    assert test_utils.dallclose(wgtfac_c.asnumpy(), wgtfac_c_ref.asnumpy())


@pytest.mark.datatest
def test_compute_wgtfacq_c(
    icon_grid: base_grid.Grid,
    metrics_savepoint: sb.MetricSavepoint,
    backend: model_backends.BackendLike,
    backend_allocator: gtx_typing.Allocator,
) -> None:
    wgtfacq_c_ref = metrics_savepoint.wgtfacq_c()

    nlev = icon_grid.num_levels
    wgtfacq_c = gtx.constructors.zeros(
        gtx.domain({dims.CellDim: (0, icon_grid.num_cells), dims.KDim: (nlev - 3, nlev)}),
        allocator=backend_allocator,
    )
    model_options.bind_backend(weight_factors.compute_wgtfacq_c, backend)(
        z_ifc=metrics_savepoint.z_ifc(),
        wgtfacq_c=wgtfacq_c,
        nlev=nlev,
        horizontal_start=0,
        horizontal_end=icon_grid.num_cells,
        vertical_start=nlev - 3,
        vertical_end=nlev,
        offset_provider={},
    )
    assert test_utils.dallclose(wgtfacq_c.asnumpy(), wgtfacq_c_ref.asnumpy())
