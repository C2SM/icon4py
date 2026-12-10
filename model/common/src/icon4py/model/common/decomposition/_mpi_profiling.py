# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""
Profiler ranges of the halo exchanges and global reductions of `mpi_decomposition`.

The ranges are named after their call site: the function that calls the exchange or
reduction and its arguments as written there, e.g. `halo.exchange[Edge](vn, w)
SolveNonhydro.run`. With markers disabled, the decorators return the functions unchanged.
"""

from __future__ import annotations

import ast
import contextlib
import dataclasses
import functools
import inspect
import linecache
from collections.abc import Callable
from types import CodeType
from typing import Any, cast

from gt4py import next as gtx

from icon4py.model.common.decomposition import definitions as decomp_defs
from icon4py.model.common.old_states import utils as state_utils
from icon4py.model.common.utils import data_allocation as data_alloc, device_utils, profiling


# Modules whose frames sit between a halo exchange or global reduction call and the code
# that records it.
_CALL_SITE_SKIPPED_MODULES = frozenset(
    {__name__, decomp_defs.__name__, "icon4py.model.common.decomposition.mpi_decomposition"}
)

# Profiler ranges of the halo exchanges and global reductions, per call site and key.
_call_site_ranges_cache: dict[
    tuple[CodeType | None, int, tuple[Any, ...]],
    tuple[contextlib.AbstractContextManager[None], ...],
] = {}


def _argument_name(arg: ast.expr) -> str:
    """
    The name of an argument as written in the call, an attribute shortened to its last part.

    `output.vn` gives `vn`. The wrappers of a 0-d buffer or of the array of a field are seen
    through: `xp.asarray(diagnostics.max_vertical_cfl.ndarray[()])` gives `max_vertical_cfl`.
    """
    match arg:
        case ast.Starred(value=value):
            return f"*{_argument_name(value)}"
        case ast.Call(
            func=ast.Attribute(attr="asarray") | ast.Name(id="asarray"), args=[value, *_]
        ):
            return _argument_name(value)
        case (
            ast.Attribute(value=value, attr="ndarray")
            | ast.Subscript(value=value, slice=ast.Tuple(elts=[]))
        ):
            return _argument_name(value)
        case ast.Attribute(attr=attr):
            return attr
        case ast.Name(id=name):
            return name
        case _:
            return ast.unparse(arg)


def _parsed_call(code: CodeType, instruction: int) -> ast.Call | None:
    """The call at `instruction` of `code`, parsed from its source, or `None` if the source can't be read."""
    try:
        lineno, end_lineno, col, end_col = list(code.co_positions())[instruction // 2]
    except IndexError:
        return None
    if lineno is None or end_lineno is None or col is None or end_col is None:
        return None
    lines = [
        line.encode() for line in linecache.getlines(code.co_filename)[lineno - 1 : end_lineno]
    ]
    if not lines:
        return None
    # The column offsets count UTF-8 bytes.
    lines[-1] = lines[-1][:end_col]
    lines[0] = lines[0][col:]
    try:
        call = ast.parse(b"".join(lines).decode(), mode="eval").body
    except (SyntaxError, ValueError):
        return None
    return call if isinstance(call, ast.Call) else None


def _call_site_ranges(
    key: tuple[Any, ...], names: Callable[[ast.Call | None, str], tuple[str, ...]]
) -> tuple[contextlib.AbstractContextManager[None], ...]:
    """
    The profiler ranges named after the call site of a halo exchange or global reduction.

    The call site is the first caller outside this module, `mpi_decomposition` and
    `definitions`. `names` gives the names of the ranges from the call, `None` if its source
    can't be read, and from the qualified name of the caller. The ranges are created once
    per call site and `key`.
    """
    frame = inspect.currentframe()
    while frame is not None and frame.f_globals.get("__name__") in _CALL_SITE_SKIPPED_MODULES:
        frame = frame.f_back
    code, instruction = (frame.f_code, frame.f_lasti) if frame is not None else (None, -1)
    cache_key = (code, instruction, key)
    if (ranges := _call_site_ranges_cache.get(cache_key)) is None:
        call = _parsed_call(code, instruction) if code is not None else None
        caller = code.co_qualname if code is not None else "<unknown>"
        ranges = tuple(profiling.annotate(name=name) for name in names(call, caller))
        _call_site_ranges_cache[cache_key] = ranges
    return ranges


def _halo_ranges(
    dim: gtx.Dimension, num_fields: int
) -> tuple[contextlib.AbstractContextManager[None], ...]:
    """The profiler ranges of the device sync, the start and the rest of a halo exchange, named after its call site."""

    def names(call: ast.Call | None, caller: str) -> tuple[str, ...]:
        if call is None:
            fields = f"{num_fields} field{'' if num_fields == 1 else 's'}"
        else:
            # `start()` and `exchange()` take the dimension first, the deprecated `__call__()`
            # takes it as the keyword `dim`.
            args = call.args if any(kw.arg == "dim" for kw in call.keywords) else call.args[1:]
            fields = ", ".join(_argument_name(arg) for arg in args)
        return tuple(
            f"halo.{step}[{dim.value}]({fields}) {caller}"
            for step in ("device_sync", "setup_exchange", "exchange")
        )

    return _call_site_ranges(("halo", dim, num_fields), names)


@dataclasses.dataclass
class _ProfiledExchangeResult(decomp_defs.ExchangeResult):
    """An exchange result whose `finish()` also closes the profiler range of the exchange."""

    result: decomp_defs.ExchangeResult
    exchange_range: contextlib.AbstractContextManager[None] | None

    def finish(
        self,
        stream: decomp_defs.StreamLike | decomp_defs.BlockType = decomp_defs.DEFAULT_STREAM,
    ) -> None:
        try:
            self.result.finish(stream=stream)
        finally:
            # Closed only once, finishing again must not close an unrelated range.
            if self.exchange_range is not None:
                self.exchange_range.__exit__(None, None, None)
                self.exchange_range = None

    def is_ready(self) -> bool:
        return self.result.is_ready()


def annotate_halo_start[F: Callable[..., decomp_defs.ExchangeResult]](start: F) -> F:
    """
    Record each halo exchange in three consecutive profiler ranges.

    `halo.device_sync` waits for all the work submitted to the GPU, if the first field
    lives on it. `halo.setup_exchange` covers `start`, which with the GPU idle packs and
    sends the fields. `halo.exchange` follows until `finish()` of the result returns.

    The device is only synchronized with markers enabled, to tell the time of the
    exchange apart from the compute before it. Without markers, the exchange waits for
    that compute inside GHEX, in `start`.

    The ranges are named after the dimension, the exchanged fields and the function
    that calls the exchange, e.g. `halo.exchange[Edge](vn, w) SolveNonhydro.run`. With
    markers disabled, `start` is returned unchanged.
    """
    if not profiling.ENABLED:
        return start

    @functools.wraps(start)
    def wrapper(
        self: Any, dim: gtx.Dimension, *fields: Any, **kwargs: Any
    ) -> decomp_defs.ExchangeResult:
        sync_range, setup_range, exchange_range = _halo_ranges(dim, len(fields))
        with sync_range:
            if fields:
                device_utils.sync_device_of(fields[0])
        with setup_range:
            result = start(self, dim, *fields, **kwargs)
        # Left open until `finish()` closes it. The profiler ranges form a stack, so the
        # exchange has to be finished before any range open at its start is closed.
        exchange_range.__enter__()
        return _ProfiledExchangeResult(result, exchange_range)

    return cast(F, wrapper)


def _reduction_ranges(operation: str) -> tuple[contextlib.AbstractContextManager[None], ...]:
    """The profiler ranges of the device sync and of the rest of a global reduction, named after its call site."""

    def names(call: ast.Call | None, caller: str) -> tuple[str, ...]:
        args = [*call.args, *(kw.value for kw in call.keywords)] if call is not None else []
        buffer = _argument_name(args[0]) if args else "buffer"
        return tuple(f"reduction.{step}({buffer}) {caller}" for step in ("device_sync", operation))

    return _call_site_ranges(("reduction", operation), names)


def annotate_reduction[F: Callable[..., state_utils.ScalarType]](reduction: F) -> F:
    """
    Record each global reduction in two consecutive profiler ranges.

    `reduction.device_sync` waits for all the work submitted to the GPU, if the buffer
    lives on it. `reduction.<op>` follows and covers the rest: the masking, the local
    reduction and the communication.

    The device is only synchronized with markers enabled, to tell the time of the
    reduction apart from the compute before it. Without markers, the reduction waits for
    that compute at its own first synchronization, depending on the buffer: the masking,
    which copies the number of owned entries to the host, or the device sync before its
    first `Allreduce`.

    The ranges are named after the reduction, its buffer and the function that calls it,
    e.g. `reduction.max(max_vertical_cfl) Icon4pyDriver._adjust_ndyn_substeps_var`. With
    markers disabled, `reduction` is returned unchanged.
    """
    if not profiling.ENABLED:
        return reduction
    operation = reduction.__name__

    @functools.wraps(reduction)
    def wrapper(self: Any, buffer: data_alloc.NDArray) -> state_utils.ScalarType:
        sync_range, reduction_range = _reduction_ranges(operation)
        with sync_range:
            device_utils.sync_device_of(buffer)
        with reduction_range:
            return reduction(self, buffer)

    return cast(F, wrapper)
