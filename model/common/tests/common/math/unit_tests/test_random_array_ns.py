# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import numpy as np

from icon4py.model.common.math import random_array_ns


NUM_CELLS = 20000
NUM_LEVELS = 4


def _noise(global_index: np.ndarray, *, amplitude: float = 0.1, seed: int = 0) -> np.ndarray:
    return random_array_ns.uniform_noise_by_global_index(
        global_index=global_index, num_levels=NUM_LEVELS, amplitude=amplitude, seed=seed
    )


def test_uniform_noise_is_independent_of_the_decomposition() -> None:
    reference = _noise(np.arange(NUM_CELLS))
    # Unordered and overlapping, like owned cells followed by halo cells.
    shuffled = np.random.default_rng(1).permutation(NUM_CELLS)
    for local_index in (shuffled[:12000], shuffled[8000:], np.array([7, 3, 5])):
        np.testing.assert_array_equal(_noise(local_index), reference[local_index])


def test_uniform_noise_distribution() -> None:
    amplitude = 0.1
    noise = _noise(np.arange(NUM_CELLS), amplitude=amplitude)
    assert noise.shape == (NUM_CELLS, NUM_LEVELS)
    assert np.all(np.abs(noise) <= amplitude)
    np.testing.assert_allclose(noise.mean(axis=0), 0.0, atol=0.03 * amplitude)
    np.testing.assert_allclose(noise.std(axis=0), amplitude / np.sqrt(3.0), rtol=0.03)


def test_uniform_noise_is_uncorrelated() -> None:
    # ICON's reseeding in each column fails this: neighboring indices get nearly equal values.
    noise = _noise(np.arange(NUM_CELLS))
    levels = np.corrcoef(noise, rowvar=False)
    np.testing.assert_allclose(levels, np.eye(NUM_LEVELS), atol=0.05)
    for k in range(NUM_LEVELS):
        assert abs(np.corrcoef(noise[:-1, k], noise[1:, k])[0, 1]) < 0.05


def test_uniform_noise_seed() -> None:
    index = np.arange(10)
    np.testing.assert_array_equal(_noise(index, seed=3), _noise(index, seed=3))
    assert not np.any(_noise(index, seed=3) == _noise(index, seed=4))


def test_uniform_noise_without_elements() -> None:
    assert _noise(np.arange(0)).shape == (0, NUM_LEVELS)
