# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
import functools
import types
import typing
import warnings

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


@pytest.mark.parametrize(
    "backend, expected_stream_ptr",
    [
        (None, 0),
        (model_backends.CPU, 0),
        ({"device": model_backends.CPU, "external_gpu_stream": 42}, 42),
        (
            {
                "backend_factory": model_backends.make_custom_dace_backend,
                "device": model_backends.CPU,
                "external_gpu_stream": 42,
            },
            42,
        ),
        (
            {
                "backend_factory": model_backends.make_custom_gtfn_backend,
                "device": model_backends.CPU,
                "external_gpu_stream": 42,
            },
            0,
        ),
        (
            customize_backend(
                None,
                {
                    "backend_factory": model_backends.make_custom_dace_backend,
                    "device": model_backends.CPU,
                    "external_gpu_stream": 42,
                },
            ),
            42,
        ),
    ],
)
def test_get_gpu_stream_ptr(backend: model_backends.BackendLike, expected_stream_ptr: int) -> None:
    assert model_backends.get_gpu_stream_ptr(backend) == expected_stream_ptr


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
        ((9, 0), (32, 8, 1), 0),
    ],
)
def test_cuda_device_specific_options(
    monkeypatch: pytest.MonkeyPatch,
    compute_capability: tuple[int, int] | None,
    expected_block_size_2d: tuple[int, int, int],
    expected_blocking_size: int,
) -> None:
    monkeypatch.setattr(model_options, "_cuda_compute_capability", lambda: compute_capability)

    descriptor = {"device": model_backends.DeviceType.CUDA}
    optimization_args = model_options.get_dace_options("any_program", None, **descriptor)[
        "optimization_args"
    ]

    assert optimization_args["gpu_block_size_2d"] == expected_block_size_2d
    assert optimization_args["gpu_block_size_1d"] == (256, 1, 1)
    if expected_blocking_size:
        assert optimization_args["blocking_size"] == expected_blocking_size
        assert optimization_args["blocking_dims"] == list(dimension.vertical_dims())
        assert optimization_args["blocking_only_if_independent_nodes"] is False
    else:
        assert "blocking_size" not in optimization_args


def _program_named(name: str) -> typing.Any:
    # 'customize_backend' only needs the program name to select its options.
    return types.SimpleNamespace(__name__=name)


@pytest.mark.parametrize(
    "program_name, expected",
    [
        (
            "compute_rho_theta_pgrad_and_update_vn",
            {"vertical_split_allow_shared_output": True},
        ),
        ("vertically_implicit_solver_at_predictor_step", {"fuse_scan_inputs": True}),
        ("graupel_run", {"fuse_tasklets": True}),
    ],
)
def test_program_specific_options_from_backend_descriptor(
    program_name: str, expected: dict
) -> None:
    # The `backend` fixture and the driver hand the components the descriptor,
    # which `setup_program` customizes per program.
    descriptor = model_backends.BACKENDS["dace_cpu"]
    backend = customize_backend(_program_named(program_name), descriptor)
    options = backend.executor.translation.step.auto_optimize_args
    assert all(options[key] == value for key, value in expected.items())
    assert descriptor == model_backends.BACKENDS["dace_cpu"]


def test_program_specific_options_dropped_on_generic_backend_warn() -> None:
    generic = customize_backend(None, model_backends.BACKENDS["dace_cpu"])
    with pytest.warns(UserWarning, match="compute_rho_theta_pgrad_and_update_vn"):
        backend = customize_backend(
            _program_named("compute_rho_theta_pgrad_and_update_vn"), generic
        )
    assert backend is generic


def test_generic_backend_without_program_specific_options_does_not_warn() -> None:
    generic = customize_backend(None, model_backends.BACKENDS["dace_cpu"])
    gtfn = customize_backend(None, model_backends.BACKENDS["gtfn_cpu"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        customize_backend(program_return_field, generic)
        customize_backend(_program_named("compute_rho_theta_pgrad_and_update_vn"), gtfn)
        customize_backend(_program_named("compute_rho_theta_pgrad_and_update_vn"), None)


def test_backend_config_carried_by_descriptor() -> None:
    descriptor = model_options.with_backend_config(
        model_backends.CPU, backend_cfg.BackendConfig(workspace_size=4096)
    )
    assert model_backends.is_backend_descriptor(descriptor)
    backend = customize_backend(_program_named("any_program"), descriptor)
    assert backend.external_workspace[gtx.DeviceType.CPU].size == 4096
    assert "backend_config" in descriptor


def test_with_backend_config_keeps_concrete_backend() -> None:
    generic = customize_backend(None, model_backends.BACKENDS["dace_cpu"])
    assert model_options.with_backend_config(generic, None) is generic
    assert model_options.with_backend_config(None, None) is None


def test_bind_backend() -> None:
    bound = model_options.bind_backend(program_return_field, model_backends.BACKENDS["dace_cpu"])
    assert bound.backend is not None
    assert bound.backend.name == customize_backend(None, model_backends.BACKENDS["dace_cpu"]).name
    assert model_options.bind_backend(program_return_field, None).backend is None


def test_with_backend_config_none_keeps_descriptor_config() -> None:
    config = backend_cfg.BackendConfig(workspace_size=4096)
    descriptor = model_options.with_backend_config(model_backends.CPU, config)
    # e.g. the driver merging a 'driver.backend_config' that is not set
    assert model_options.with_backend_config(descriptor, None) is descriptor
    assert model_options.with_backend_config(model_backends.CPU, None) is model_backends.CPU
