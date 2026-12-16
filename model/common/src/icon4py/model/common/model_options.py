# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
import functools
import logging
import sys
import warnings
from collections.abc import Callable
from typing import Any

import dace  # type: ignore[import-untyped]
import gt4py.next as gtx
import gt4py.next.typing as gtx_typing
from gt4py.next import backend as gtx_backend
from gt4py.next.program_processors.runners.dace import transformations as gtx_transformations

from icon4py.model.common import backend_configuration as backend_cfg, dimension, model_backends


log = logging.getLogger(__name__)

# Warnings that are logged once per process instead of once per compiled program.
_emitted_warnings: set[str] = set()

_WORKSPACE_SIZE_WARNING = (
    "ICON4PY_BACKEND_WORKSPACE_SIZE is not set: DaCe programs on AMD GPUs fall back to "
    "per-program persistent transients (no GPU memory pool), which increases memory usage "
    "and may be slower than a shared external workspace, since runtime allocations are "
    "expensive on AMD GPUs. Set ICON4PY_BACKEND_WORKSPACE_SIZE=<bytes> to enable it."
)


@functools.cache
def _cuda_compute_capability() -> tuple[int, int] | None:
    """Return the current CUDA device's (major, minor), or None if unknown.

    Cached because the query costs a CUDA call and the device does not change
    mid-process. cupy is imported lazily so non-CUDA builds never pull it in.
    """
    try:
        import cupy  # type: ignore[import-not-found]  # optional CUDA dependency, no stubs  # noqa: PLC0415 [import-outside-top-level]

        compute_capability = cupy.cuda.Device().compute_capability
    except Exception:  # cupy missing, no device visible, or driver error
        log.debug("Cannot query the CUDA compute capability", exc_info=True)
        return None

    if isinstance(compute_capability, tuple):
        return int(compute_capability[0]), int(compute_capability[1])
    return int(compute_capability[:-1]), int(compute_capability[-1])


@functools.cache
def _log_cuda_defaults(
    compute_capability: tuple[int, int] | None,
    block_2d: tuple[int, ...],
    block_1d: tuple[int, ...],
    blocking_size: int,
) -> None:
    """Log the chosen defaults once per process, on the primary rank only."""
    mpi = sys.modules.get("mpi4py.MPI")

    if mpi is None or not mpi.Is_initialized() or mpi.COMM_WORLD.Get_rank() == 0:
        log.info(
            "CUDA compute capability %s: default gpu_block_size_2d=%s, gpu_block_size_1d=%s, blocking_size=%s",
            compute_capability,
            block_2d,
            block_1d,
            blocking_size,
        )


def dict_values_to_list(d: dict[str, Any]) -> dict[str, list]:
    return {k: [v] for k, v in d.items()}


def _dace_remove_access_node_copies(sdfg: dace.SDFG) -> None:
    sdfg.apply_transformations_repeated(
        gtx_transformations.RemoveAccessNodeCopies(),
        validate=False,
        validate_all=False,
    )


def _program_specific_dace_options(
    program_name: str, device: model_backends.DeviceType | None
) -> model_backends.BackendDescriptor:
    """The DaCe options specific to 'program_name', as a (partial) backend descriptor."""
    descriptor: dict[str, Any] = {}
    optimization_args: dict[str, Any] = {}
    optimization_hooks: dict[Any, Any] = {}
    if program_name in (
        "vertically_implicit_solver_at_corrector_step",
        "vertically_implicit_solver_at_predictor_step",
    ):
        # Enable pass that removes access node (next_w) copies for vertically implicit solver programs
        optimization_hooks[gtx_transformations.GT4PyAutoOptHook.TopLevelDataFlowStep] = (
            _dace_remove_access_node_copies
        )
        optimization_args["scan_loop_unrolling"] = True
        optimization_args["scan_loop_unrolling_factor"] = 0
        optimization_args["fuse_scan_inputs"] = True
        optimization_args["scan_fusion_scope"] = "field_operator"
    # TODO(havogt): Eventually the option `use_zero_origin` should be removed and the default behavior should be `use_zero_origin=False`.
    # We keep it `True` for 'compute_rho_theta_pgrad_and_update_vn' as performance drops,
    # due to it falling into a less optimized code generation (on santis).
    if program_name == "compute_rho_theta_pgrad_and_update_vn":
        descriptor["use_zero_origin"] = True
        optimization_args["vertical_split_allow_shared_output"] = True
        optimization_args["vertical_split_shared_output_dimension"] = dimension.KDim
    # Splitting maps creates a deep copy of the nested SDFGs for every fragment,
    # which makes the optimization and compilation very slow. Both tracer programs
    # inline the vertical PPM flux kernel; on dace_cpu (MCH grid) this flag cuts their
    # compile time from ~1100s to ~200s each.
    if program_name in (
        "compute_tracer_advection_after_horizontal_limiter",
        "compute_vertical_tracer_flux",
    ):
        optimization_args["split_maps_with_nested_sdfg"] = False
    if program_name == "graupel_run":
        optimization_args["fuse_tasklets"] = True
        if device != model_backends.DeviceType.ROCM:
            optimization_args["gpu_maxnreg"] = 80
            optimization_args["gpu_block_size_2d"] = (64, 6)

    if optimization_hooks:
        optimization_args["optimization_hooks"] = optimization_hooks
    if optimization_args:
        descriptor["optimization_args"] = optimization_args
    return descriptor


def _has_program_specific_dace_options(program_name: str) -> bool:
    # `_program_specific_dace_options` returns an empty dict if the program has no specific options
    return bool(_program_specific_dace_options(program_name, None))


def _device_specific_dace_options(
    device: model_backends.DeviceType | None,
    backend_config: backend_cfg.BackendConfig | None,
) -> model_backends.BackendDescriptor:
    """The DaCe options specific to 'device', as a (partial) backend descriptor."""
    descriptor: dict[str, Any] = {}
    optimization_args: dict[str, Any] = {}
    optimization_hooks: dict[Any, Any] = {}
    if device == model_backends.DeviceType.ROCM:
        if not (backend_config is not None and backend_config.workspace_size > 0):
            # Only needed when no external workspace is configured (neither via
            # the driver's 'backend_config' nor ICON4PY_BACKEND_WORKSPACE_SIZE);
            # the external workspace already avoids the runtime allocation overhead.
            optimization_args["transient_memory_mode"] = (
                gtx_transformations.TransientMemoryMode.PERSISTENT
            )
            if _WORKSPACE_SIZE_WARNING not in _emitted_warnings:
                _emitted_warnings.add(_WORKSPACE_SIZE_WARNING)
                log.warning(_WORKSPACE_SIZE_WARNING)
        # AMD MI300A: (256,1,1) for 2D maps gives ~20% speedup on the solver.
        # All threads on Cell dimension maximizes coalescing on MI300A.
        optimization_args["gpu_block_size_2d"] = (256, 1, 1)
        # Setting a block size of (256,1,1) for 1D maps doesn't give a significant
        # speedup on MI300A but it doesn't hurt either
        optimization_args["gpu_block_size_1d"] = (256, 1, 1)
        # Vertical blocking with length 4 is adding ~12% speedup on MI300A for dycore
        optimization_args["blocking_dims"] = list(dimension.vertical_dims())
        optimization_args["blocking_size"] = 4
        optimization_args["blocking_only_if_independent_nodes"] = False
    elif device == model_backends.DeviceType.CUDA:
        # A100 (sm_80), dycore, 80 levels: (128,1,1) for 2D maps with vertical
        # blocking of 16 is 2.5% faster on icon_regional_large and 4.1% faster
        # on icon_global than (32,8,1) without blocking.
        # Other GPUs are not measured and keep the defaults tuned for GH200 (sm_90).
        # TODO(iomaganaris): Check if the same options are beneficial for
        # diffusion and muphys
        compute_capability = _cuda_compute_capability()
        if compute_capability == (8, 0):
            _block_2d, _block_1d, _blocking_size = (128, 1, 1), (256, 1, 1), 16
        else:
            _block_2d, _block_1d, _blocking_size = (32, 8, 1), (256, 1, 1), 0

        optimization_args["gpu_block_size_2d"] = _block_2d
        optimization_args["gpu_block_size_1d"] = _block_1d

        if _blocking_size > 0:
            optimization_args["blocking_dims"] = list(dimension.vertical_dims())
            optimization_args["blocking_size"] = _blocking_size
            optimization_args["blocking_only_if_independent_nodes"] = False

        _log_cuda_defaults(compute_capability, _block_2d, _block_1d, _blocking_size)

    if optimization_hooks:
        optimization_args["optimization_hooks"] = optimization_hooks
    if optimization_args:
        descriptor["optimization_args"] = optimization_args
    return descriptor


def get_dace_options(
    program_name: str,
    backend_config: backend_cfg.BackendConfig | None,
    **backend_descriptor: Any,
) -> model_backends.BackendDescriptor:
    device = backend_descriptor.get("device") or model_backends.CPU
    # A caller may reuse the descriptor for programs with different options.
    optimization_args = dict(backend_descriptor.get("optimization_args", {}))
    optimization_hooks = dict(optimization_args.get("optimization_hooks", {}))

    if backend_config is not None:
        # The workspace memory allows to avoid the overhead of runtime allocations,
        # which are expensive in the AMD runtime.
        backend_descriptor["external_workspace"] = backend_cfg.ICON_WORKSPACE_ALLOCATOR.allocate(
            device,
            size=backend_config.workspace_size,
        )
        optimization_args["transient_memory_mode"] = (
            gtx_transformations.TransientMemoryMode.EXTERNAL
        )

    # The program-specific and device-specific options are defaults: an option already
    # set by the caller wins. The specific-option functions return a new dictionary at
    # each call, so they can be consumed here.
    for specific_options in (
        _program_specific_dace_options(program_name, device),
        _device_specific_dace_options(device, backend_config),
    ):
        specific_args = specific_options.pop("optimization_args", {})
        specific_hooks = specific_args.pop("optimization_hooks", {})
        for key, value in specific_options.items():
            backend_descriptor.setdefault(key, value)
        for key, value in specific_args.items():
            optimization_args.setdefault(key, value)
        for key, value in specific_hooks.items():
            optimization_hooks.setdefault(key, value)

    if optimization_hooks:
        optimization_args["optimization_hooks"] = optimization_hooks
    if optimization_args:
        backend_descriptor["optimization_args"] = optimization_args
    return backend_descriptor


def get_gtfn_options(
    program_name: str, **backend_descriptor: Any
) -> model_backends.BackendDescriptor:
    return backend_descriptor


def get_options(
    program_name: str,
    *,
    backend_config: backend_cfg.BackendConfig | None,
    **backend_descriptor: Any,
) -> model_backends.BackendDescriptor:
    if "backend_factory" not in backend_descriptor:
        # here we could set a backend_factory per program
        backend_descriptor["backend_factory"] = model_backends.make_custom_dace_backend
    if backend_descriptor["backend_factory"] == model_backends.make_custom_dace_backend:
        backend_descriptor = get_dace_options(program_name, backend_config, **backend_descriptor)
    if backend_descriptor["backend_factory"] == model_backends.make_custom_gtfn_backend:
        backend_descriptor = get_gtfn_options(program_name, **backend_descriptor)

    return backend_descriptor


def customize_backend(
    program: gtx_typing.Program | gtx.typing.FieldOperator | None,
    backend: model_backends.BackendLike,
    backend_config: backend_cfg.BackendConfig | None = None,
) -> gtx_typing.Backend | None:
    """
    Customizes the backend according to the provided 'BackendLike' and program name.

    In case a certain option is already provided in the 'BackendDescriptor', the customization
    should not override it. Any option that doesn't apply to the backend factory should be ignored.

    Program-specific options can only be applied to a 'BackendDescriptor' (or a 'DeviceType'):
    a concrete backend is returned unchanged. Components should therefore receive the
    'BackendLike' as given by the user and pass it on to 'setup_program', instead of a generic
    concrete backend built up front by 'customize_backend(None, ...)'.

    The 'backend_config' is taken from the argument, then from the 'backend_config' key of the
    descriptor (see 'with_backend_config'), then from the environment.

    Note: The current customization mechanism is an adhoc solution that needs better design,
    e.g. program specific options should not be gathered in this general module.
    """

    program_name = program.__name__ if program is not None else ""
    if backend is None or isinstance(backend, gtx_backend.Backend):
        backend_name = backend.name if backend is not None else "embedded"
        if (
            backend is not None
            and "dace" in backend_name
            and _has_program_specific_dace_options(program_name)
        ):
            warnings.warn(
                f"Program '{program_name}' has program-specific DaCe options, which cannot be "
                f"applied to the concrete backend '{backend_name}': pass a backend descriptor "
                "instead.",
                stacklevel=2,
            )
        log.info(f"Using generic backend '{backend_name}' for '{program_name}'.")
        return backend

    backend_descriptor = dict(
        {"device": backend} if isinstance(backend, model_backends.DeviceType) else backend
    )
    descriptor_backend_config = backend_descriptor.pop("backend_config", None)
    backend_config = (
        backend_config or descriptor_backend_config or backend_cfg.backend_config_from_env()
    )
    backend_descriptor = get_options(
        program_name, backend_config=backend_config, **backend_descriptor
    )
    backend_descriptor["device"] = backend_descriptor.get(
        "device", model_backends.CPU
    )  # set default device
    backend_factory = backend_descriptor.pop(
        "backend_factory", model_backends.make_custom_dace_backend
    )
    custom_backend = backend_factory(**backend_descriptor)
    # Log the workspace size only: formatting the array itself would copy it to host.
    logged_options = backend_descriptor
    if (workspace := backend_descriptor.get("external_workspace")) is not None:
        logged_options = {
            **backend_descriptor,
            "external_workspace": {
                dev: f"{slab.nbytes / 2**30:.2f} GiB" for dev, slab in workspace.items()
            },
        }
    log.info(
        f"Using custom backend '{custom_backend.name}' for '{program_name}' with options: {logged_options}."
    )
    return custom_backend


def bind_backend[P: gtx_typing.Program | gtx_typing.FieldOperator](
    program: P,
    backend: model_backends.BackendLike,
    backend_config: backend_cfg.BackendConfig | None = None,
) -> P:
    """
    Return 'program' bound to the backend customized for it from 'backend'.

    Use it instead of 'program.with_backend(backend)' for a 'BackendLike', so that the
    program gets its program-specific options. Each call builds a new backend: bind the
    program once, not on every call. See 'customize_backend' for 'backend_config'.
    """
    return program.with_backend(  # type: ignore[return-value]  # gt4py with_backend does not preserve the Program type parameter under the plugin
        customize_backend(program, backend, backend_config=backend_config)
    )


def with_backend_config(
    backend: model_backends.BackendLike,
    backend_config: backend_cfg.BackendConfig | None,
) -> model_backends.BackendLike:
    """
    Return 'backend' carrying 'backend_config', so that every program customized from it
    shares the same backend configuration (e.g. the external DaCe workspace).

    A concrete backend or 'None' (embedded) is returned unchanged, since it cannot be
    customized anymore. If 'backend_config' is 'None', 'backend' is returned unchanged
    as well, so that a 'backend_config' already carried by the descriptor is kept.
    """
    if backend_config is None:
        return backend
    if isinstance(backend, model_backends.DeviceType):
        backend = {"device": backend}
    if model_backends.is_backend_descriptor(backend):
        return {**backend, "backend_config": backend_config}
    return backend


def setup_program(
    *,
    program: gtx_typing.Program,
    backend: model_backends.BackendLike,
    constant_args: dict[str, gtx.Field | gtx_typing.Scalar] | None = None,
    variants: dict[str, list[gtx_typing.Scalar]] | None = None,
    horizontal_sizes: dict[str, gtx.int32] | None = None,
    vertical_sizes: dict[str, gtx.int32] | None = None,
    offset_provider: gtx_typing.OffsetProvider | None = None,
    backend_config: backend_cfg.BackendConfig | None = None,
) -> Callable[..., None]:
    """
    This function processes arguments to the GT4Py program. It
    - binds arguments that don't change during model run ('constant_args', 'horizontal_sizes', 'vertical_sizes');
    - inlines scalar arguments into the GT4Py program at compile-time (via GT4Py's 'compile');
    - instantiates a concrete backend according to the provided 'BackendLike'.
    Args:
        - backend: GT4Py backend or a 'BackendLike' specification,
        - program: GT4Py program,
        - constant_args: constant fields and scalars,
        - variants: list of all scalars potential values from which one is selected at run time,
        - horizontal_sizes: horizontal domain bounds,
        - vertical_sizes: vertical domain bounds,
        - offset_provider: GT4Py offset_provider,
        - backend_config: external DaCe workspace sizing, or `None` to fall back
          to the 'ICON4PY_BACKEND_WORKSPACE_SIZE' environment variable.
    """
    constant_args = {} if constant_args is None else constant_args
    variants = {} if variants is None else variants
    horizontal_sizes = {} if horizontal_sizes is None else horizontal_sizes
    vertical_sizes = {} if vertical_sizes is None else vertical_sizes
    offset_provider = {} if offset_provider is None else offset_provider

    bound_static_args = {k: v for k, v in constant_args.items() if gtx.is_scalar_type(v)}
    static_args_program = bind_backend(program, backend, backend_config=backend_config)
    if static_args_program.backend is not None:
        static_args_program = static_args_program.with_compilation_options(enable_jit=False)
        static_args_program.compile(
            **dict_values_to_list(horizontal_sizes),
            **dict_values_to_list(vertical_sizes),
            **variants,  # type: ignore[arg-type]  # GT4Py compile uses dynamic **kwargs that mypy cannot verify
            **dict_values_to_list(bound_static_args),
            offset_provider=offset_provider,
        )

    return functools.partial(
        static_args_program,
        **constant_args,  # type: ignore[arg-type]  # GT4Py Program.__call__ uses dynamic **kwargs that mypy cannot verify
        **horizontal_sizes,  # type: ignore[arg-type]  # GT4Py Program.__call__ uses dynamic **kwargs that mypy cannot verify
        **vertical_sizes,  # type: ignore[arg-type]  # GT4Py Program.__call__ uses dynamic **kwargs that mypy cannot verify
        offset_provider=offset_provider,
    )
