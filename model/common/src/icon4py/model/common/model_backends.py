# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""
This module defines the available backends for ICON4Py and provides utilities to work with them.

A 'BackendLike' is one of the following:
- concrete GT4Py backends (instances of 'gtx_typing.Backend'),
- 'None', which indicates embedded execution,
- 'BackendDescriptor's, which are dictionaries containing the configuration parameters to construct a concrete backend,
- 'DeviceType's, which indicate the target device for which the default backend should be constructed.
See 'model_options.customize_backend()' for details.

Note: A concrete GT4Py backend (an instance of 'gtx_typing.Backend') is also a 'gtx_typing.Allocator' as it implements
the 'FieldBufferAllocatorFactoryProtocol', while other 'BackendLike's do not.
Use 'get_allocator' to get the allocator for any 'BackendLike'.
"""

from __future__ import annotations

from typing import Any, Final, TypeAlias, TypeGuard

import gt4py.next as gtx
import gt4py.next.custom_layout_allocators as gtx_allocators
import gt4py.next.typing as gtx_typing
from gt4py.next import backend as gtx_backend
from gt4py.next.program_processors.runners import dace as gtx_dace, gtfn
from gt4py.next.program_processors.runners.dace import transformations as gtx_transformations
from gt4py.next.program_processors.runners.dace.workflow import (
    backend as gtx_wfdbackend,
    common as gtx_wfdcommon,
)


# DeviceType should always be imported from here, as we might replace it by an ICON4Py internal implementation
DeviceType: TypeAlias = gtx.DeviceType  # noqa: UP040 used with isinstance()
CPU = DeviceType.CPU
GPU = gtx.CUPY_DEVICE_TYPE

type BackendDescriptor = dict[str, Any]
type BackendLike = DeviceType | gtx_typing.Backend | BackendDescriptor | None


DEFAULT_BACKEND: Final = "embedded"


def is_backend_descriptor(
    backend: BackendLike,
) -> TypeGuard[BackendDescriptor]:
    if isinstance(backend, dict):
        return all(isinstance(key, str) for key in backend)
    return False


def is_cpu_backend(
    backend: BackendLike,
) -> bool:
    if isinstance(backend, gtx_backend.Backend):
        return backend.allocator.device_type == CPU
    return get_allocator(backend).device_type == CPU


def is_gpu_backend(
    backend: BackendLike,
) -> bool:
    if isinstance(backend, gtx_backend.Backend):
        return backend.allocator.device_type == GPU
    return get_allocator(backend).device_type == GPU


def get_allocator(
    backend: BackendLike,
) -> gtx_typing.Allocator:
    """
    Return a GT4Py allocator for a 'BackendLike'.

    Needed for the 'BackendLike' cases that are not allocators themselves.
    """
    if isinstance(backend, gtx_backend.Backend):
        return backend
    if backend is None:
        # TODO(havogt): currently the testing infrastructure doesn't allow to specify
        # embedded backend aka `None` for cupy, as there is no separation
        # of allocator and backend.
        return gtx_allocators.device_allocators[CPU]

    if is_backend_descriptor(backend):
        backend = backend["device"]
    if isinstance(backend, gtx.DeviceType):
        return gtx_allocators.device_allocators[backend]
    raise ValueError(f"Cannot get allocator from {backend}")


def make_custom_gtfn_backend(device: DeviceType, **_) -> gtx_typing.Backend:
    on_gpu = device == GPU
    return gtfn.make_gtfn_toolchain(gtfn.GTFNConfig(gpu=on_gpu))


def make_custom_dace_backend(
    *,
    device: DeviceType,
    auto_optimize: bool = True,
    sync_sdfg_call: bool = False,
    optimization_args: dict[str, Any] | None = None,
    use_metrics: bool = True,
    use_zero_origin: bool = False,
    use_max_domain_range_on_unstructured_shift: bool | None = None,
    external_workspace: gtx_wfdcommon.ExternalWorkspace | None = None,
    external_gpu_stream: gtx_wfdcommon.GPUStreamHandle | None = None,
    **_,
) -> gtx_typing.Backend:
    """Customize the dace backend with the given configuration parameters.

    Args:
        device: The target device.
        auto_optimize: Enable the SDFG auto-optimize pipeline.
        sync_sdfg_call: Make a synchronous SDFG call on GPU to ensure that the GPU
            kernel execution is completed before the Python driver code continues.
        optimization_args: A `dict` containing configuration parameters for
            the SDFG auto-optimize pipeline.
        use_metrics: Add SDFG instrumentation to collect the metric for stencil
            compute time.
        use_max_domain_range_on_unstructured_shift: When True, compute `as_fieldop`
            expressions everywhere. Otherwise, when all connectivities are given
            at compile time, infer the minimal domain of all `as_fieldop` statically.
        external_workspace: The external workspace memory to use as storage for
            the transient arrays. If `None`, the transient arrays will be allocated
            inside the SDFG with scope lifetime.
        external_gpu_stream: The GPU stream on which the SDFG launches its kernels,
            either as the pointer value of the stream or as a stream object.
            If `None`, the default stream is used.

    Returns:
        A dace backend with custom configuration for the target device.
    """
    if external_workspace is not None:
        if optimization_args is None:
            optimization_args = {
                "transient_memory_mode": gtx_transformations.TransientMemoryMode.EXTERNAL,
            }
        elif transient_memory_mode := optimization_args.get("transient_memory_mode"):
            if transient_memory_mode != gtx_transformations.TransientMemoryMode.EXTERNAL:
                raise ValueError(
                    f"Cannot use external workspace with transient_memory_mode={transient_memory_mode}."
                )
        else:
            optimization_args["transient_memory_mode"] = (
                gtx_transformations.TransientMemoryMode.EXTERNAL
            )

    on_gpu = device == GPU
    return gtx_dace.make_dace_backend(
        gpu=on_gpu,
        auto_optimize=auto_optimize,
        sync_sdfg_call=sync_sdfg_call,
        external_workspace=external_workspace,
        external_gpu_stream=external_gpu_stream,
        optimization_args=optimization_args,
        unstructured_horizontal_has_unit_stride=True,
        use_metrics=use_metrics,
        use_zero_origin=use_zero_origin,
        use_max_domain_range_on_unstructured_shift=use_max_domain_range_on_unstructured_shift,
    )


def get_gpu_stream_ptr(backend: BackendLike) -> int:
    """Return the pointer value of the GPU stream on which `backend` launches its kernels.

    Only the dace backend supports an external GPU stream, all other backends
    use the default stream, i.e. `gtx_wfdcommon.DEFAULT_GPU_STREAM`.
    """
    stream: gtx_wfdcommon.GPUStreamHandle | None = None
    if isinstance(backend, gtx_wfdbackend.DaCeBackend):
        stream = backend.external_gpu_stream
    elif is_backend_descriptor(backend) and (
        # A backend descriptor without factory selects the dace backend, see `model_options`.
        backend.get("backend_factory", make_custom_dace_backend) is make_custom_dace_backend
    ):
        stream = backend.get("external_gpu_stream")
    return gtx_wfdcommon.get_gpu_stream_ptr(stream)


BACKENDS: dict[str, BackendLike] = {
    "embedded": None,
    "gtfn_cpu": {"backend_factory": make_custom_gtfn_backend, "device": CPU},
    "gtfn_gpu": {"backend_factory": make_custom_gtfn_backend, "device": GPU},
    "dace_cpu": {"backend_factory": make_custom_dace_backend, "device": CPU},
    "dace_gpu": {"backend_factory": make_custom_dace_backend, "device": GPU},
    "cpu": {"device": CPU},
    "gpu": {"device": GPU},
}
