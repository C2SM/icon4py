# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""
Profiler range markers, recorded through GT4Py's GPU profiler.

GT4Py records the ranges with CuPy, which emits NVTX ranges on NVIDIA GPUs and
ROCTx ranges on AMD GPUs, so they show up on the timeline of `nsys` or
`rocprofv3` without icon4py depending on either marker library.

`annotate` records every call of a function when used as a decorator, and the
enclosed block when used as a context manager::

    @profiling.annotate
    def run_driver(...): ...

    with profiling.annotate(name="time_loop"):
        ...

As a decorator, `annotate` goes above the other decorators, e.g.
`@functools.singledispatch`, so the range covers what they add. It goes below a
decorator that registers the function, e.g. `@app.command()` of Typer, which
has to register the annotated function, and below `@staticmethod` and
`@classmethod`. A function exported with `icon4py_export.export` needs no
`annotate`: `export` records its calls itself.

Markers are disabled by default and are enabled by setting the
`ICON4PY_PROFILE_MARKERS` environment variable to a true value (e.g. `1`). The
variable is read once, when this module is imported. A decorator checks it when
it is applied: with markers disabled it returns the function unchanged.

With markers enabled, the profiler ranges of the halo exchanges and global
reductions (`_mpi_profiling`) start with a device synchronization, so that the
GPU work submitted before them is not counted as communication, and a halo
exchange is completed in its `start()`, so that the compute launched before its
`finish()` does not overlap it. The
`ICON4PY_PROFILE_MARKERS_COMMUNICATION_SYNC_ON_START` environment variable, also
read at import and true unless set to a false value, turns that off: the halo
exchanges and reductions then run as they do without markers, and no
`device_sync` range is recorded.

With markers enabled, importing this module raises if CuPy can't record them,
i.e. has no NVTX or ROCTx support. Without CuPy, e.g. on a CPU, GT4Py warns
instead and nothing is recorded.

To record the markers, run under a profiler with marker tracing enabled::

    ICON4PY_PROFILE_MARKERS=1 nsys profile --trace=nvtx,cuda <command>
    ICON4PY_PROFILE_MARKERS=1 rocprofv3 --marker-trace -- <command>

Note:
    Ranges are pushed and popped on a per-thread stack, so they must nest.
    They are recorded on the host: around asynchronous GPU work they measure
    the submission, not the device-side execution.
"""

import contextlib
import functools
import types
from collections.abc import Callable
from typing import Any, cast, overload

from gt4py.next.instrumentation import gpu_profiler

from icon4py.model.common.utils import env


ENABLED: bool = env.flag_to_bool("ICON4PY_PROFILE_MARKERS", False)
"""Whether ranges are recorded."""

COMMUNICATION_SYNC_ON_START: bool = env.flag_to_bool(
    "ICON4PY_PROFILE_MARKERS_COMMUNICATION_SYNC_ON_START", True
)
"""
Whether the halo exchanges and global reductions synchronize the device before
them, and the halo exchanges complete in `start()`.
"""


def _check_marker_support() -> None:
    """Raise if CuPy is installed but can't record ranges."""
    try:
        # CuPy's `time_range` raises on construction without NVTX or ROCTx support.
        gpu_profiler.time_range("icon4py")
    except RuntimeError as error:
        raise RuntimeError(
            "Profiler markers are enabled by 'ICON4PY_PROFILE_MARKERS', but CuPy has no NVTX "
            "or ROCTx support to record them: unset it, or use a CuPy built with that support."
        ) from error


if ENABLED:
    _check_marker_support()


class _Range(contextlib.AbstractContextManager[None]):
    """A profiler range, usable as a context manager or a decorator."""

    def __init__(self, name: str | None) -> None:
        self._name = name
        # Without a GPU, GT4Py's fallback `time_range` warns on construction, so it is
        # only created when markers are requested.
        self._time_range: contextlib.AbstractContextManager[Any] | None = (
            gpu_profiler.time_range(name) if ENABLED and name is not None else None
        )

    def __enter__(self) -> None:
        if self._name is None:
            raise ValueError("A profiler range used as a context manager needs a name.")
        if self._time_range is not None:
            self._time_range.__enter__()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: types.TracebackType | None,
    ) -> None:
        if self._time_range is not None:
            self._time_range.__exit__(exc_type, exc_value, traceback)

    def __call__[F: Callable[..., Any]](self, func: F) -> F:
        # Checked with markers disabled too, so that a misplaced decorator fails in every
        # run. The wrapper is a plain function, which binds the instance where a
        # `staticmethod` binds nothing and a `classmethod` binds the class.
        if isinstance(func, (staticmethod, classmethod)):
            raise TypeError(
                f"The decorator 'profiling.annotate' goes below '@{type(func).__name__}', "
                f"got '{func!r}'."
            )
        # A name passed positionally would be taken for the function to decorate.
        if not callable(func):
            raise TypeError(
                f"The decorator 'profiling.annotate' takes the function to decorate, got "
                f"'{func!r}': pass the name of a range as 'profiling.annotate(name=...)'."
            )
        if not ENABLED:
            return func
        # A time range holds no per-call state, so one instance serves every call.
        time_range = (
            self._time_range
            if self._time_range is not None
            else gpu_profiler.time_range(func.__qualname__)
        )

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            with time_range:
                return func(*args, **kwargs)

        # `functools.wraps` also copies the attributes of `func`, e.g. `register` of a
        # `functools.singledispatch` function, so the wrapper keeps the type of `func`.
        return cast(F, wrapper)


@overload
def annotate[F: Callable[..., Any]](func: F, /, *, name: str | None = None) -> F: ...


@overload
def annotate(func: None = None, /, *, name: str | None = None) -> _Range: ...


def annotate(
    func: Callable[..., Any] | None = None, /, *, name: str | None = None
) -> Callable[..., Any] | _Range:
    """
    Record a profiler range called `name`.

    As a decorator, `@annotate` or `@annotate(name=...)`, the range covers
    every call of the function and `name` defaults to the function's
    `__qualname__`. As a context manager, `with annotate(name=...)`, the range
    covers the enclosed block and `name` is required.
    """
    profiler_range = _Range(name)
    return profiler_range if func is None else profiler_range(func)
