# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
from __future__ import annotations

import numpy as np

from icon4py.model.common.utils import data_allocation as data_alloc


def uniform_noise_by_global_index(
    *,
    global_index: data_alloc.NDArray,
    num_levels: int,
    amplitude: float,
    seed: int,
) -> data_alloc.NDArray:
    """
    Uniform noise in ``[-amplitude, amplitude)`` that depends only on the global index.

    An element gets the same values on every rank that holds it, as owned or as
    halo element, and for every domain decomposition. No halo exchange is needed.

    Args:
        global_index: global index of each local element
        num_levels: number of levels to generate noise for
        amplitude: maximum absolute value of the noise
        seed: seed of the generator; must be the same on all ranks

    Returns:
        Random noise of shape ``(len(global_index), num_levels)``
    """
    array_ns = data_alloc.array_namespace(global_index)
    index = data_alloc.as_numpy(global_index)
    # initial=-1: a rank without elements gives zero rows
    num_rows = int(index.max(initial=-1)) + 1
    noise = np.random.default_rng(seed).uniform(-amplitude, amplitude, size=(num_rows, num_levels))
    return array_ns.asarray(noise[index])
