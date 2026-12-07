# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
import functools
import typing

import gt4py.next as gtx
import pytest

from icon4py.model.common import (
    backend_configuration as backend_cfg,
    dimension,
    field_type_aliases as fa,
    model_backends,
    model_options,
)
from icon4py.model.common.model_options import customize_backend, setup_program


@pytest.fixture(autouse=True)
def clear_backend_workspace_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ICON4PY_BACKEND_WORKSPACE_SIZE", raising=False)


@gtx.field_operator  # type: ignore[call-overload]
def field_op_return_field(field: fa.CellKField[float], factor: float) -> fa.CellKField[float]:
    return field + factor


@gtx.program  # type: ignore[call-overload]
def program_return_field(field: fa.CellKField[float], factor: float):  # type: ignore[no-untyped-def]
    field_op_return_field(field, factor, out=field)


@pytest.mark.parametrize(
    "backend_factory, expected_backend",
    [
        (
            model_backends.make_custom_gtfn_backend,
            model_backends.make_custom_gtfn_backend(device=model_backends.CPU),
        ),
        (
            model_backends.make_custom_dace_backend,
            model_backends.make_custom_dace_backend(device=model_backends.CPU),
        ),
    ],
)
def test_custom_backend_options(backend_factory: typing.Callable, expected_backend: str) -> None:
    backend_options: dict = {
        "backend_factory": backend_factory,
        "device": model_backends.CPU,
    }
    backend = customize_backend(None, backend_options)
    # TODO(havogt): test should be improved to work without string comparison
    assert repr(expected_backend) == repr(backend)


def test_custom_backend_device() -> None:
    device = model_backends.CPU
    backend = customize_backend(None, device)
    default_backend = model_backends.make_custom_dace_backend(device=device)
    # TODO(havogt): test should be improved to work without string comparison
    assert repr(default_backend) == repr(backend)


def test_custom_backend_with_external_workspace_config_and_no_explicit_device() -> None:
    backend = customize_backend(
        None,
        {"backend_factory": model_backends.make_custom_dace_backend, "device": None},
        backend_config=backend_cfg.BackendConfig(workspace_size=4096),
    )
    assert backend is not None
    assert hasattr(backend, "external_workspace")
    assert backend.external_workspace[gtx.DeviceType.CPU].size == 4096


@pytest.mark.parametrize(
    "backend",
    [
        model_backends.make_custom_dace_backend(device=model_backends.CPU),  # conrete backend
        model_backends.CPU,
        {"backend_factory": model_backends.make_custom_dace_backend, "device": model_backends.CPU},
        {"backend_factory": model_backends.make_custom_dace_backend},
        {"device": model_backends.CPU},
    ],
)
def test_setup_program_defaults(
    backend: model_backends.BackendLike,
) -> None:
    testee = setup_program(backend=backend, program=program_return_field)
    expected_backend = model_backends.make_custom_dace_backend(device=model_backends.CPU)
    expected_program = functools.partial(
        program_return_field.with_backend(expected_backend)
        .with_compilation_options(enable_jit=False)
        .compile(
            offset_provider={},
        ),
        offset_provider={},
    )
    # TODO(havogt): test should be improved to work without string comparison
    assert repr(testee) == repr(expected_program)


@pytest.mark.parametrize(
    "backend_params, canonical_backend_params",
    [
        (model_backends.BACKENDS["embedded"], model_backends.BACKENDS["embedded"]),
        (
            {
                "backend_factory": model_backends.make_custom_dace_backend,
                "device": model_backends.GPU,
            },
            {
                "backend_factory": model_backends.make_custom_dace_backend,
                "device": model_backends.GPU,
            },
        ),
        (
            {"backend_factory": model_backends.make_custom_dace_backend},
            {
                "backend_factory": model_backends.make_custom_dace_backend,
                "device": model_backends.CPU,
            },
        ),
        (
            {"device": model_backends.GPU},
            {
                "backend_factory": model_backends.make_custom_dace_backend,
                "device": model_backends.GPU,
            },
        ),
    ],
)
def test_setup_program_specify_inputs(
    backend_params: model_backends.BackendLike,
    canonical_backend_params: model_backends.BackendDescriptor | None,
) -> None:
    testee = setup_program(backend=backend_params, program=program_return_field)
    # Built through `customize_backend` so that the expected backend carries the same
    # device-specific default options (e.g. GPU block sizes) as the one under test.
    expected_backend = customize_backend(None, canonical_backend_params)
    if expected_backend is None:
        expected_program = functools.partial(
            program_return_field.with_backend(expected_backend), offset_provider={}
        )
    else:
        expected_program = functools.partial(
            program_return_field.with_backend(expected_backend)
            .with_compilation_options(enable_jit=False)
            .compile(
                offset_provider={},
            ),
            offset_provider={},
        )
    # TODO(havogt): test should be improved to work without string comparison
    assert repr(testee) == repr(expected_program)


@pytest.mark.parametrize(
    "program, expected",
    [
        (
            "compute_rho_theta_pgrad_and_update_vn",
            {
                "vertical_split_allow_shared_output": True,
                "vertical_split_shared_output_dimension": dimension.KDim,
            },
        ),
        (
            "vertically_implicit_solver_at_predictor_step",
            {"fuse_scan_inputs": True, "scan_fusion_scope": "field_operator"},
        ),
        (
            "vertically_implicit_solver_at_corrector_step",
            {"fuse_scan_inputs": True, "scan_fusion_scope": "field_operator"},
        ),
        ("another_program", {}),
    ],
)
def test_selected_fusion_options(program: str, expected: dict) -> None:
    descriptor = {"optimization_args": {"optimization_hooks": {}}}
    options = model_options.get_dace_options(program, None, **descriptor)["optimization_args"]
    assert all(options[key] == value for key, value in expected.items())
    assert "vertical_split_shared_output_data" not in options
    assert options.get("fuse_scan_inputs", False) == expected.get("fuse_scan_inputs", False)
    assert options.get("vertical_split_allow_shared_output", False) == expected.get(
        "vertical_split_allow_shared_output", False
    )
    assert descriptor == {"optimization_args": {"optimization_hooks": {}}}


@pytest.mark.parametrize(
    "program, flag",
    [
        ("compute_rho_theta_pgrad_and_update_vn", "vertical_split_allow_shared_output"),
        ("vertically_implicit_solver_at_predictor_step", "fuse_scan_inputs"),
        ("vertically_implicit_solver_at_corrector_step", "fuse_scan_inputs"),
    ],
)
def test_fusion_can_be_disabled(program: str, flag: str) -> None:
    options = model_options.get_dace_options(program, None, optimization_args={flag: False})
    assert options["optimization_args"][flag] is False


@pytest.mark.parametrize(
    "compute_capability, expected_block_size_2d, expected_blocking_size",
    [
        (None, (32, 8, 1), 0),
        ((7, 5), (32, 8, 1), 0),
        ((8, 0), (128, 1, 1), 16),
        ((9, 0), (128, 1, 1), 16),
    ],
)
def test_cuda_device_specific_options(
    monkeypatch: pytest.MonkeyPatch,
    compute_capability: tuple[int, int] | None,
    expected_block_size_2d: tuple[int, int, int],
    expected_blocking_size: int,
) -> None:
    monkeypatch.delenv("ICON4PY_SWEEP_BLOCK_SIZE_2D", raising=False)
    monkeypatch.delenv("ICON4PY_SWEEP_BLOCK_SIZE_1D", raising=False)
    monkeypatch.delenv("ICON4PY_SWEEP_BLOCKING_SIZE", raising=False)
    monkeypatch.setattr(model_options, "_cuda_compute_capability", lambda: compute_capability)

    optimization_args: dict = {}
    model_options._set_device_specific_dace_options(
        model_backends.DeviceType.CUDA, None, optimization_args
    )

    assert optimization_args["gpu_block_size_2d"] == expected_block_size_2d
    assert optimization_args["gpu_block_size_1d"] == (256, 1, 1)
    if expected_blocking_size:
        assert optimization_args["blocking_size"] == expected_blocking_size
        assert optimization_args["blocking_dims"] == list(dimension.vertical_dims())
        assert optimization_args["blocking_only_if_independent_nodes"] is False
    else:
        assert "blocking_size" not in optimization_args


def test_cuda_sweep_options_override_compute_capability_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(model_options, "_cuda_compute_capability", lambda: (8, 0))
    monkeypatch.setenv("ICON4PY_SWEEP_BLOCK_SIZE_2D", "64,4,1")
    monkeypatch.setenv("ICON4PY_SWEEP_BLOCK_SIZE_1D", "128,1,1")
    monkeypatch.setenv("ICON4PY_SWEEP_BLOCKING_SIZE", "8")

    optimization_args: dict = {}
    model_options._set_device_specific_dace_options(
        model_backends.DeviceType.CUDA, None, optimization_args
    )

    assert optimization_args["gpu_block_size_2d"] == (64, 4, 1)
    assert optimization_args["gpu_block_size_1d"] == (128, 1, 1)
    assert optimization_args["blocking_size"] == 8
    assert optimization_args["blocking_dims"] == list(dimension.vertical_dims())
    assert optimization_args["blocking_only_if_independent_nodes"] is False
