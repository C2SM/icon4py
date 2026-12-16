# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from icon4py.model.common import model_backends, topography
from icon4py.model.common.decomposition import definitions as decomp_defs
from icon4py.model.common.topography.analytical import jablonowski_williamson as jw_topo
from icon4py.model.common.utils import data_allocation as data_alloc
from icon4py.model.testing import definitions as test_defs, grid_utils, test_utils
from icon4py.model.testing.fixtures import (
    backend,
    backend_allocator,
    data_provider,
    download_ser_data,
    experiment,
    experiment_description,
    process_props,
    topography_savepoint,
)


if TYPE_CHECKING:
    import gt4py.next.typing as gtx_typing

    import icon4py.model.testing.serialbox as sb


@pytest.mark.datatest
@pytest.mark.embedded_remap_error
@pytest.mark.parametrize("experiment_description", [test_defs.Experiments.JW])
def test_jablonowski_williamson_topography(
    experiment: test_defs.Experiment,
    backend: model_backends.BackendLike,
    backend_allocator: gtx_typing.Allocator,
    topography_savepoint: sb.TopographySavepoint,
) -> None:
    gm = grid_utils.get_grid_manager_from_experiment(
        experiment=experiment,
        keep_skip_values=True,
        allocator=backend_allocator,
    )
    topo_c = topography.create(
        config=jw_topo.JablonowskiWilliamsonConfig(),
        grid_manager=gm,
        backend=backend,
        exchange=decomp_defs.SingleNodeExchange(),
    )

    topo_c_ref = topography_savepoint.topo_c()

    test_utils.assert_dallclose(
        data_alloc.as_numpy(topo_c),
        data_alloc.as_numpy(topo_c_ref),
        err_msg="topo_c",
    )
