# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""Tests of how 'initialize_driver' builds the backend of the driver."""

import pathlib
from unittest import mock

import pytest

from icon4py.model.common import backend_configuration as backend_cfg, model_backends
from icon4py.model.common.decomposition import definitions as decomposition_defs
from icon4py.model.driver import config as driver_config, driver


_TEST_CONFIG_FILE = pathlib.Path(__file__).parent / "data" / "test_config.yml"


class _Stop(Exception):
    """Stops 'initialize_driver' once it has built the backend, before any grid setup."""


def _driver_backend(
    config: driver_config.ExperimentConfig, backend: model_backends.BackendLike
) -> model_backends.BackendLike:
    """The backend 'initialize_driver' builds for its allocator and its programs."""
    with (
        mock.patch.object(model_backends, "get_allocator", side_effect=_Stop) as get_allocator,
        pytest.raises(_Stop),
    ):
        driver.initialize_driver(
            config=config,
            grid_manager=mock.MagicMock(),
            process_props=decomposition_defs.SingleNodeProcessProperties(),
            backend=backend,
        )
    return get_allocator.call_args.args[0]


def test_initialize_driver_applies_the_backend_config() -> None:
    """A programmatic caller gets the 'backend_config' of the experiment, as the CLI does."""
    config = driver_config.read_experiment_config_from_yaml(_TEST_CONFIG_FILE)
    config = config.with_overrides(
        driver={"backend_config": backend_cfg.BackendConfig(workspace_size=4096)}
    )

    backend = _driver_backend(config, {"device": model_backends.CPU})

    assert model_backends.is_backend_descriptor(backend)
    assert backend["backend_config"].workspace_size == 4096


def test_initialize_driver_keeps_the_descriptor_without_backend_config() -> None:
    config = driver_config.read_experiment_config_from_yaml(_TEST_CONFIG_FILE)
    config = config.with_overrides(driver={"backend_config": None})
    descriptor = {"device": model_backends.CPU}

    assert _driver_backend(config, descriptor) == descriptor
