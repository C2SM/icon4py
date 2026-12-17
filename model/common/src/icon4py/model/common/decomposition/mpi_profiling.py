# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""
Profiler ranges of the halo exchanges and reductions of `mpi_decomposition`.

The ranges are named after their call site: the function that calls the
exchange or reduction and its arguments as written there, e.g.
`halo.exchange[Edge](vn, w) SolveNonhydro.run`. With markers disabled, the
decorators return the functions unchanged.

The call site is the first caller outside this module, `mpi_decomposition` and
`definitions`, so a wrapper of the exchanges or reductions defined elsewhere,
e.g. a subclass of `ExchangeRuntime`, is taken for it. Where the arguments of
the call don't match the fields exchanged, e.g. in a call through
`functools.partial`, the range names their number instead,
`halo.exchange[Edge](2 fields)`.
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
from icon4py.model.common.utils import data_allocation as data_alloc, profiling


# Modules whose frames sit between a halo exchange or global reduction call and the code
# that records it.
_CALL_SITE_SKIPPED_MODULES = frozenset(
    {__name__, decomp_defs.__name__, "icon4py.model.common.decomposition.mpi_decomposition"}
)

# Profiler ranges of the halo exchanges and global reductions, per call site and key.
# A call site is the file, qualified name, first line and instruction of the caller,
# rather than its code object, which the cache would keep alive.
_call_site_ranges_cache: dict[
    tuple[tuple[str, str, int, int] | None, tuple[Any, ...]],
    tuple[contextlib.AbstractContextManager[None], ...],
] = {}


def _argument_name(arg: ast.expr) -> str:
    """
    The name of an argument as written in the call, an attribute shortened to
    its last part.

    `output.vn` gives `vn`. The wrappers of a 0-d buffer or of the array of a
    field are seen through:
    `xp.asarray(diagnostics.max_vertical_cfl.ndarray[()])` gives
    `max_vertical_cfl`.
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
    """
    The call at `instruction` of `code`, parsed from its source, or `None` if
    the source can't be read.
    """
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
    The profiler ranges named after the call site of a halo exchange or global
    reduction.

    The call site is the first caller outside this module, `mpi_decomposition`
    and `definitions`. `names` gives the names of the ranges from the call,
    `None` if its source can't be read, and from the qualified name of the
    caller. The ranges are created once per call site and `key`.
    """
    frame = inspect.currentframe()
    while frame is not None and frame.f_globals.get("__name__") in _CALL_SITE_SKIPPED_MODULES:
        frame = frame.f_back
    code, instruction = (frame.f_code, frame.f_lasti) if frame is not None else (None, -1)
    call_site = (
        (code.co_filename, code.co_qualname, code.co_firstlineno, instruction)
        if code is not None
        else None
    )
    cache_key = (call_site, key)
    if (ranges := _call_site_ranges_cache.get(cache_key)) is None:
        call = _parsed_call(code, instruction) if code is not None else None
        caller = code.co_qualname if code is not None else "<unknown>"
        ranges = tuple(profiling.annotate(name=name) for name in names(call, caller))
        _call_site_ranges_cache[cache_key] = ranges
    return ranges


def _exchanged_fields(call: ast.Call | None, num_fields: int) -> str:
    """
    The fields of a halo exchange as written in its call, or their number.

    The number is given where the source can't be read or the arguments don't
    match the `num_fields` fields exchanged.
    """
    # Keywords unpacked from `**kwargs` may hold the dimension.
    if call is not None and all(kw.arg is not None for kw in call.keywords):
        # `start()` and `exchange()` take the dimension first, the deprecated
        # `__call__()` takes it as the keyword `dim`.
        args = call.args if any(kw.arg == "dim" for kw in call.keywords) else call.args[1:]
        num_starred = sum(isinstance(arg, ast.Starred) for arg in args)
        if len(args) == num_fields or (num_starred and len(args) - num_starred <= num_fields):
            return ", ".join(_argument_name(arg) for arg in args)
    return f"{num_fields} field{'' if num_fields == 1 else 's'}"


def _halo_ranges(
    dim: gtx.Dimension, num_fields: int, sync_on_start: bool
) -> tuple[contextlib.AbstractContextManager[None], ...]:
    """
    The profiler ranges of a halo exchange, named after its call site: of the
    device sync, the start and the rest of the exchange with `sync_on_start`,
    of the start and the rest of the exchange without.
    """

    def names(call: ast.Call | None, caller: str) -> tuple[str, ...]:
        fields = _exchanged_fields(call, num_fields)
        steps = (
            ("device_sync", "setup_exchange", "exchange")
            if sync_on_start
            else ("setup_exchange", "exchange")
        )
        return tuple(f"halo.{step}[{dim.value}]({fields}) {caller}" for step in steps)

    return _call_site_ranges(("halo", dim, num_fields, sync_on_start), names)


@dataclasses.dataclass
class _ProfiledExchangeResult(decomp_defs.ExchangeResult):
    """
    An exchange result whose `finish()` is recorded in a profiler range, for an
    exchange that `start` leaves to its caller to finish.
    """

    result: decomp_defs.ExchangeResult
    exchange_range: contextlib.AbstractContextManager[None]

    def finish(
        self,
        stream: decomp_defs.StreamLike | decomp_defs.BlockType = decomp_defs.DEFAULT_STREAM,
    ) -> None:
        with self.exchange_range:
            self.result.finish(stream=stream)

    def is_ready(self) -> bool:
        return self.result.is_ready()


def annotate_halo_start[F: Callable[..., decomp_defs.ExchangeResult]](start: F) -> F:
    """
    Record each halo exchange in profiler ranges.

    With `profiling.COMMUNICATION_SYNC_ON_START` enabled, the default, `start`
    completes the exchange in three consecutive ranges, to tell its time apart
    from the compute around it. `halo.device_sync` waits for all the work
    submitted to the GPU, if the first field lives on it. `halo.setup_exchange`
    covers `start`, which with the GPU idle packs and sends the fields.
    `halo.exchange` covers `finish()` on the stream passed to `start` and a
    second device sync, which waits until the halo data has been received and
    unpacked, with NCCL as with MPI. The result returned is already finished:
    its `finish()` does nothing and records nothing. The compute launched
    between `start` and `finish()` thus does not overlap the exchange, and is
    counted at the next device sync, e.g. the `halo.device_sync` of the next
    exchange.

    `ICON4PY_PROFILE_MARKERS_COMMUNICATION_SYNC_ON_START=0` leaves the exchange
    as it runs without markers: the device is not synchronized and no
    `halo.device_sync` range is recorded, `halo.setup_exchange` covers `start`
    and `halo.exchange` covers `finish()` of the result, so the compute
    launched between them can overlap the exchange.

    No range is open between `start` and `finish()`, so an exchange that is
    never finished leaves none open. The ranges are named after the
    dimension, the exchanged fields and the function that calls the exchange,
    e.g. `halo.exchange[Edge](vn, w) SolveNonhydro.run`. With markers
    disabled, `start` is returned unchanged.
    """
    if not profiling.ENABLED:
        return start

    @functools.wraps(start)
    def wrapper(
        self: Any,
        dim: gtx.Dimension,
        *fields: Any,
        stream: decomp_defs.StreamLike = decomp_defs.DEFAULT_STREAM,
    ) -> decomp_defs.ExchangeResult:
        if not profiling.COMMUNICATION_SYNC_ON_START:
            setup_range, exchange_range = _halo_ranges(dim, len(fields), sync_on_start=False)
            with setup_range:
                result = start(self, dim, *fields, stream=stream)
            return _ProfiledExchangeResult(result, exchange_range)

        sync_range, setup_range, exchange_range = _halo_ranges(dim, len(fields), sync_on_start=True)
        with sync_range:
            if fields:
                data_alloc.sync_device_of(fields[0])
        with setup_range:
            result = start(self, dim, *fields, stream=stream)
        with exchange_range:
            result.finish(stream=stream)
            if fields:
                data_alloc.sync_device_of(fields[0])
        # The exchange has completed, like one on a single node: there is nothing left to finish.
        return decomp_defs.SingleNodeResult()

    return cast(F, wrapper)


def _reduced_buffer(call: ast.Call | None) -> str:
    """
    The buffer of a global reduction as written in its call, or `buffer`.

    `buffer` is given where the source can't be read or the call doesn't pass a
    single argument, e.g. passes it through `*args`.
    """
    if call is not None:
        match call.args, call.keywords:
            case [arg], [] if not isinstance(arg, ast.Starred):
                return _argument_name(arg)
            case [], [ast.keyword(arg=str(), value=arg)]:
                return _argument_name(arg)
    return "buffer"


def _reduction_ranges(
    operation: str, sync_on_start: bool
) -> tuple[contextlib.AbstractContextManager[None], ...]:
    """
    The profiler ranges of a global reduction, named after its call site: of
    the device sync and the rest of the reduction with `sync_on_start`, of the
    whole reduction without.
    """

    def names(call: ast.Call | None, caller: str) -> tuple[str, ...]:
        buffer = _reduced_buffer(call)
        steps = ("device_sync", operation) if sync_on_start else (operation,)
        return tuple(f"reduction.{step}({buffer}) {caller}" for step in steps)

    return _call_site_ranges(("reduction", operation, sync_on_start), names)


def annotate_reduction[F: Callable[..., state_utils.ScalarType]](reduction: F) -> F:
    """
    Record each global reduction in profiler ranges.

    With `profiling.COMMUNICATION_SYNC_ON_START` enabled, the default, the
    reduction is recorded in two consecutive ranges, to tell its time apart
    from the compute before it. `reduction.device_sync` waits for all the work
    submitted to the GPU, if the buffer lives on it. `reduction.<op>` follows
    and covers the rest: the masking, the local reduction and the
    communication.

    `ICON4PY_PROFILE_MARKERS_COMMUNICATION_SYNC_ON_START=0` leaves the
    reduction as it runs without markers: the device is not synchronized, no
    `reduction.device_sync` range is recorded and the reduction waits for that
    compute at its own first synchronization, depending on the buffer: the
    masking, which copies the number of owned entries to the host, or the
    device sync before its first `Allreduce`, so `reduction.<op>` includes the
    wait for the GPU work submitted before it.

    The ranges are named after the reduction, its buffer and the function that
    calls it, e.g.
    `reduction.max(max_vertical_cfl) Icon4pyDriver._adjust_ndyn_substeps_var`.
    With markers disabled, `reduction` is returned unchanged.
    """
    if not profiling.ENABLED:
        return reduction
    operation = reduction.__name__

    @functools.wraps(reduction)
    def wrapper(self: Any, buffer: data_alloc.NDArray) -> state_utils.ScalarType:
        if profiling.COMMUNICATION_SYNC_ON_START:
            sync_range, reduction_range = _reduction_ranges(operation, sync_on_start=True)
            with sync_range:
                data_alloc.sync_device_of(buffer)
        else:
            (reduction_range,) = _reduction_ranges(operation, sync_on_start=False)
        with reduction_range:
            return reduction(self, buffer)

    return cast(F, wrapper)
