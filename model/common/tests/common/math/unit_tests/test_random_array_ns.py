# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import numpy as np

from icon4py.model.common.math import random_array_ns
from icon4py.model.testing import test_utils


NUM_CELLS = 20000
NUM_LEVELS = 4
AMPLITUDE = 0.1
SEED = 0


def generate_noise(
    global_index: np.ndarray, *, amplitude: float = AMPLITUDE, seed: int = SEED
) -> np.ndarray:
    return random_array_ns.uniform_noise_by_global_index(
        global_index=global_index, num_levels=NUM_LEVELS, amplitude=amplitude, seed=seed
    )


def test_uniform_noise_independent_of_decomposition() -> None:
    reference = generate_noise(np.arange(NUM_CELLS))
    shuffled = np.random.default_rng(1).permutation(NUM_CELLS)
    for local_index in (shuffled[:12000], shuffled[8000:], np.array([7, 3, 5])):
        test_utils.assert_dallclose(generate_noise(local_index), reference[local_index])


def test_uniform_noise_distribution() -> None:
    noise = generate_noise(np.arange(NUM_CELLS))
    assert noise.shape == (NUM_CELLS, NUM_LEVELS)
    assert np.all(np.abs(noise) <= AMPLITUDE)
    test_utils.assert_dallclose(noise.mean(axis=0), 0.0, atol=0.03 * AMPLITUDE)
    test_utils.assert_dallclose(noise.std(axis=0), AMPLITUDE / np.sqrt(3.0), rtol=0.03)


def test_uniform_noise_is_uncorrelated() -> None:
    noise = generate_noise(np.arange(NUM_CELLS))
    levels = np.corrcoef(noise, rowvar=False)
    test_utils.assert_dallclose(levels, np.eye(NUM_LEVELS), atol=0.05)
    for k in range(NUM_LEVELS):
        assert abs(np.corrcoef(noise[:-1, k], noise[1:, k])[0, 1]) < 0.05


def test_uniform_noise_seed_difference() -> None:
    index = np.arange(NUM_CELLS)
    test_utils.assert_dallclose(generate_noise(index, seed=3), generate_noise(index, seed=3))


def test_uniform_noise_without_elements() -> None:
    assert generate_noise(np.arange(0)).shape == (0, NUM_LEVELS)
