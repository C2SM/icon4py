# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
from typing import Any

import pytest

from icon4py.model.common import dimension, model_backends, model_options


@pytest.mark.parametrize(
    ("compute_capability", "block_size_2d", "blocking_size"),
    [
        ((9, 0), (128, 1, 1), 16),
        ((8, 0), (128, 1, 1), 16),
        ((7, 5), (32, 8, 1), 0),
        (None, (32, 8, 1), 0),
    ],
)
def test_cuda_options_select_defaults_for_compute_capability(
    monkeypatch: pytest.MonkeyPatch,
    compute_capability: tuple[int, int] | None,
    block_size_2d: tuple[int, int, int],
    blocking_size: int,
) -> None:
    monkeypatch.setattr(model_options, "_cuda_compute_capability", lambda: compute_capability)
    for name in (
        "ICON4PY_SWEEP_BLOCK_SIZE_2D",
        "ICON4PY_SWEEP_BLOCK_SIZE_1D",
        "ICON4PY_SWEEP_BLOCKING_SIZE",
    ):
        monkeypatch.delenv(name, raising=False)
    optimization_args: dict[str, Any] = {}

    model_options._set_device_specific_dace_options(
        model_backends.DeviceType.CUDA, backend_config=None, optimization_args=optimization_args
    )

    assert optimization_args["gpu_block_size_2d"] == block_size_2d
    assert optimization_args["gpu_block_size_1d"] == (256, 1, 1)
    if blocking_size:
        assert optimization_args["blocking_size"] == blocking_size
        assert optimization_args["blocking_dims"] == list(dimension.vertical_dims())
        assert optimization_args["blocking_only_if_independent_nodes"] is False
    else:
        assert "blocking_size" not in optimization_args
        assert "blocking_dims" not in optimization_args


def test_cuda_options_apply_sweep_environment_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(model_options, "_cuda_compute_capability", lambda: (7, 5))
    monkeypatch.setenv("ICON4PY_SWEEP_BLOCK_SIZE_2D", "64,4,1")
    monkeypatch.setenv("ICON4PY_SWEEP_BLOCK_SIZE_1D", "128,1,1")
    monkeypatch.setenv("ICON4PY_SWEEP_BLOCKING_SIZE", "8")
    optimization_args: dict[str, Any] = {}

    model_options._set_device_specific_dace_options(
        model_backends.DeviceType.CUDA, backend_config=None, optimization_args=optimization_args
    )

    assert optimization_args["gpu_block_size_2d"] == (64, 4, 1)
    assert optimization_args["gpu_block_size_1d"] == (128, 1, 1)
    assert optimization_args["blocking_size"] == 8
    assert optimization_args["blocking_dims"] == list(dimension.vertical_dims())
    assert optimization_args["blocking_only_if_independent_nodes"] is False
