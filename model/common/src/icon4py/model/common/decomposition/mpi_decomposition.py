# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import ast
import contextlib
import dataclasses
import functools
import inspect
import linecache
import logging
import math
from collections.abc import Callable
from dataclasses import dataclass
from types import CodeType, ModuleType
from typing import Any, Union, cast

import numpy as np
from gt4py import next as gtx

from icon4py.model.common import dimension as dims
from icon4py.model.common.decomposition import definitions as decomp_defs
from icon4py.model.common.decomposition.definitions import (
    Reductions,
    SingleNodeExchange,
    SingleNodeReductions,
)
from icon4py.model.common.old_states import utils as state_utils
from icon4py.model.common.utils import data_allocation as data_alloc, profiling


try:
    import ghex  # type: ignore [import-not-found]
    import mpi4py
    from ghex.context import make_context  # type: ignore [import-not-found]
    from ghex.unstructured import (  # type: ignore [import-not-found]
        DomainDescriptor,
        HaloGenerator,
        make_communication_object,
        make_field_descriptor,
        make_pattern,
    )
    from ghex.util import Architecture  # type: ignore [import-not-found]

    mpi4py.rc.initialize = False
    mpi4py.rc.finalize = True

    import_error: ImportError | None = None

except ImportError as e:
    mpi4py = None  # type: ignore[assignment]
    ghex = None
    unstructured = None
    import_error = e

CommId = Union[int, "mpi4py.MPI.Comm", None]
log = logging.getLogger(__name__)


# Exchange and reduction objects are expensive to build (GHEX context, halo
# patterns), so they are cached per (process_props, decomposition_info) pair.
_exchange_cache: dict[tuple[int, int], decomp_defs.ExchangeRuntime] = {}
_reduction_cache: dict[tuple[int, int], Reductions] = {}


def clear_caches() -> None:
    """Clear the cached exchange and reduction objects (used by the test suite)."""
    _exchange_cache.clear()
    _reduction_cache.clear()


def init_mpi() -> None:
    from mpi4py import MPI  # noqa: PLC0415 [import-outside-top-level]

    if not MPI.Is_initialized():
        log.info("initializing MPI")
        MPI.Init()


def finalize_mpi() -> None:
    from mpi4py import MPI  # noqa: PLC0415 [import-outside-top-level]

    if not MPI.Is_finalized():
        log.info("finalizing MPI")
        MPI.Finalize()


def allgather_entry_counts(
    process_props: decomp_defs.ProcessProperties, count: int, *, array_ns: ModuleType
) -> data_alloc.NDArray:
    """Entry counts of all ranks (one entry per rank, in rank order).

    ``array_ns`` determines the namespace of the returned array (there is no input
    array to derive it from). Collective on the communicator; works on a single-rank
    communicator without an MPI installation.
    """
    if process_props.is_single_rank():
        return array_ns.asarray([count], dtype=array_ns.int64)
    return array_ns.asarray(process_props.comm.allgather(count), dtype=array_ns.int64)


def gather_entries(
    process_props: decomp_defs.ProcessProperties,
    local_entries: data_alloc.NDArray,
    *,
    entry_counts: data_alloc.NDArray,
) -> data_alloc.NDArray | None:
    """Concatenate the ranks' entries (leading-axis) on the root rank, in rank order.

    ``entry_counts`` holds the per-rank leading-axis sizes (see
    ``allgather_entry_counts``); trailing axes must agree between the ranks. The
    result is allocated in the namespace of ``local_entries``. Returns the
    concatenation on the root rank and None on all other ranks. Collective on the
    communicator; works on a single-rank communicator without an MPI installation.
    """
    if process_props.is_single_rank():
        return local_entries
    xp = data_alloc.array_namespace(local_entries)
    send = xp.ascontiguousarray(local_entries)
    entry_elements = int(np.prod(send.shape[1:], dtype=np.int64))
    # the per-rank receive counts are message metadata, not payload: they live on host
    host_counts = data_alloc.as_numpy(entry_counts)
    if process_props.rank == 0:
        gathered = xp.empty((int(host_counts.sum()), *send.shape[1:]), dtype=send.dtype)
        process_props.comm.Gatherv(send, [gathered, host_counts * entry_elements], root=0)
        return gathered
    process_props.comm.Gatherv(send, None, root=0)
    return None


def check_global_index_partition(
    process_props: decomp_defs.ProcessProperties,
    dim_name: str,
    gathered_index: data_alloc.NDArray | None,
    global_size: int,
) -> None:
    """Check that the ranks' gathered owned global indices partition the global grid.

    ``gathered_index`` is the rank-order concatenation of the owned global indices of
    all ranks (``gather_entries``; None on non-root ranks) and must be a permutation
    of ``0..global_size - 1`` -- overlapping or gappy owner masks would otherwise
    reassemble a plausible-looking but wrong global field. Collective: the root
    rank's verdict is broadcast so all ranks raise together instead of hanging in
    the next collective.

    Raises:
        ValueError: if the gathered global indices are not a permutation of
            ``0..global_size - 1``.
    """
    if gathered_index is None:
        is_partition = True
    else:
        xp = data_alloc.array_namespace(gathered_index)
        is_partition = bool(
            xp.array_equal(
                xp.sort(gathered_index), xp.arange(global_size, dtype=gathered_index.dtype)
            )
        )
    if not process_props.is_single_rank():
        is_partition = process_props.comm.bcast(is_partition, root=0)
    if not is_partition:
        raise ValueError(
            f"Owner masks of dimension '{dim_name}' do not partition the global grid: "
            f"the owned global indices of all ranks are not a permutation of "
            f"0..{global_size - 1}."
        )


def _get_process_properties(with_mpi: bool = False, comm_id: CommId = None) -> Any:
    def _get_current_comm_or_comm_world(comm_id: CommId) -> mpi4py.MPI.Comm:
        if isinstance(comm_id, int):
            comm = mpi4py.MPI.Comm.f2py(comm_id)
        elif isinstance(comm_id, mpi4py.MPI.Comm):
            comm = comm_id
        else:
            comm = mpi4py.MPI.COMM_WORLD
        return comm

    if with_mpi:
        init_mpi()
        current_comm = _get_current_comm_or_comm_world(comm_id)
        return MPICommProcessProperties(current_comm)


@decomp_defs.get_process_properties.register(decomp_defs.MultiNodeRun)
def get_multinode_properties(
    s: decomp_defs.MultiNodeRun, comm_id: CommId = None
) -> decomp_defs.ProcessProperties:
    return _get_process_properties(with_mpi=True, comm_id=comm_id)


@dataclass(frozen=True)
class MPICommProcessProperties(decomp_defs.ProcessProperties):
    comm: mpi4py.MPI.Comm

    @functools.cached_property
    def rank(self) -> int:  # type: ignore [override]
        return self.comm.Get_rank()

    @functools.cached_property
    def comm_name(self) -> str:  # type: ignore [override]
        return self.comm.Get_name()

    @functools.cached_property
    def comm_size(self) -> int:  # type: ignore [override]
        return self.comm.Get_size()


# Modules whose frames sit between a halo exchange or global reduction call and the code
# that records it.
_CALL_SITE_SKIPPED_MODULES = frozenset({__name__, decomp_defs.__name__})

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

    The call site is the first caller outside this module and `definitions`. `names` gives
    the names of the ranges from the call, `None` if its source can't be read, and from the
    qualified name of the caller. The ranges are created once per call site and `key`.
    """
    frame = inspect.currentframe()
    while frame is not None and frame.f_globals.get("__name__") in _CALL_SITE_SKIPPED_MODULES:
        frame = frame.f_back
    code, instruction = (frame.f_code, frame.f_lasti) if frame is not None else (None, -1)
    cache_key = (code, instruction, key)
    if (ranges := _call_site_ranges_cache.get(cache_key)) is None:
        call = _parsed_call(code, instruction) if code is not None else None
        caller = code.co_qualname if code is not None else "<unknown>"
        ranges = tuple(profiling.annotate(name) for name in names(call, caller))
        _call_site_ranges_cache[cache_key] = ranges
    return ranges


def _synchronize_device(array: gtx.Field | data_alloc.NDArray) -> None:
    """Wait for all the work submitted to the device, if `array` lives on one."""
    if isinstance(array, gtx.Field):
        array = array.ndarray
    array_ns = data_alloc.array_namespace(array)
    if hasattr(array_ns, "cuda"):
        array_ns.cuda.runtime.deviceSynchronize()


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


def _annotate_halo_start[F: Callable[..., MultiNodeResult]](start: F) -> F:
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
    def wrapper(self: Any, dim: gtx.Dimension, *fields: Any, **kwargs: Any) -> MultiNodeResult:
        sync_range, setup_range, exchange_range = _halo_ranges(dim, len(fields))
        with sync_range:
            if fields:
                _synchronize_device(fields[0])
        with setup_range:
            result = start(self, dim, *fields, **kwargs)
        # Left open until `finish()` closes it. The profiler ranges form a stack, so the
        # exchange has to be finished before any range open at its start is closed.
        exchange_range.__enter__()
        return _ProfiledMultiNodeResult(result.handle, result.pattern_refs, exchange_range)

    return cast(F, wrapper)


class GHexMultiNodeExchange(decomp_defs.ExchangeRuntime):
    def __init__(
        self,
        process_props: decomp_defs.ProcessProperties,
        domain_decomposition: decomp_defs.DecompositionInfo,
    ):
        self._context = make_context(process_props.comm, False)
        self._domain_id_gen = decomp_defs.DomainDescriptorIdGenerator(process_props)
        self._decomposition_info = domain_decomposition
        self._domain_descriptors = {
            dim: self._create_domain_descriptor(dim) for dim in dims.horizontal_dims()
        }
        self._field_size: dict[gtx.Dimension, int] = {
            dim: self._decomposition_info.global_index(dim).shape[0]
            for dim in dims.horizontal_dims()
        }
        log.info(f"domain descriptors for dimensions {self._domain_descriptors.keys()} initialized")
        self._patterns = {dim: self._create_pattern(dim) for dim in dims.horizontal_dims()}
        log.info(f"patterns for dimensions {self._patterns.keys()} initialized ")
        self._comm = make_communication_object(self._context)

        self._applied_patterns_cache: dict = {}

        log.info("communication object initialized")

    def _domain_descriptor_info(self, descr: DomainDescriptor) -> str:
        return f" domain_descriptor=[id='{descr.domain_id()}', size='{descr.size()}', inner_size='{descr.inner_size()}' (halo size='{descr.size() - descr.inner_size()}')"

    def get_size(self) -> int:
        return self._context.size()

    def my_rank(self) -> int:
        return self._context.rank()

    def _create_domain_descriptor(self, dim: gtx.Dimension) -> DomainDescriptor:
        all_global = self._decomposition_info.global_index(
            dim, decomp_defs.DecompositionInfo.EntryType.ALL
        )
        local_halo = self._decomposition_info.local_index(
            dim, decomp_defs.DecompositionInfo.EntryType.HALO
        )
        # first arg is the domain ID which builds up an MPI Tag.
        # if those ids are not different for all domain descriptors the system might deadlock
        # if two parallel exchanges with the same domain id are done
        domain_desc = DomainDescriptor(
            self._domain_id_gen(), data_alloc.as_numpy(all_global), data_alloc.as_numpy(local_halo)
        )
        log.debug(
            f"domain descriptor for dim='{dim.value}' with properties {self._domain_descriptor_info(domain_desc)} created"
        )
        return domain_desc

    def _create_pattern(self, horizontal_dim: gtx.Dimension) -> DomainDescriptor:
        assert horizontal_dim.kind == gtx.DimensionKind.HORIZONTAL

        global_halo_idx = self._decomposition_info.global_index(
            horizontal_dim, decomp_defs.DecompositionInfo.EntryType.HALO
        )
        halo_generator = HaloGenerator.from_gids(data_alloc.as_numpy(global_halo_idx))
        log.debug(f"halo generator for dim='{horizontal_dim.value}' created")
        pattern = make_pattern(
            self._context,
            halo_generator,
            [self._domain_descriptors[horizontal_dim]],
        )
        log.debug(
            f"pattern for dim='{horizontal_dim.value}' and {self._domain_descriptor_info(self._domain_descriptors[horizontal_dim])} created"
        )
        return pattern

    def _slice_field_based_on_dim(self, field: gtx.Field, dim: gtx.Dimension) -> data_alloc.NDArray:
        """
        Slices the field based on the dimension passed in.

        This operation is *necessary* for the use inside FORTRAN as there fields are larger than the grid (nproma size). where it does not do anything in a purely Python setup.
        the granule context where fields otherwise have length nproma.
        """
        if dim.kind == gtx.DimensionKind.HORIZONTAL:
            return field.ndarray[: self._field_size[dim]]
        else:
            raise ValueError(f"Unknown dimension {dim}")

    def _make_field_descriptor(self, dim: gtx.Dimension, array: data_alloc.NDArray) -> Any:
        return make_field_descriptor(
            self._domain_descriptors[dim],
            array,
            arch=Architecture.CPU if isinstance(array, np.ndarray) else Architecture.GPU,
        )

    def _get_applied_pattern(self, dim: gtx.Dimension, f: gtx.Field | data_alloc.NDArray) -> str:
        if isinstance(f, gtx.Field):
            assert hasattr(f, "__gt_buffer_info__")
            # dimension and buffer_info uniquely identifies the exchange pattern
            # TODO(havogt): the cache is never cleared, consider using functools.lru_cache in a bigger refactoring.
            key = (dim, f.__gt_buffer_info__.hash_key)
            try:
                return self._applied_patterns_cache[key]
            except KeyError:
                assert dim in f.domain.dims
                array = self._slice_field_based_on_dim(f, dim)
                self._applied_patterns_cache[key] = self._patterns[dim](
                    self._make_field_descriptor(dim, array)
                )
                return self._applied_patterns_cache[key]
        else:
            assert f.ndim in (1, 2), "Buffers must be 1d or 2d"
            return self._patterns[dim](self._make_field_descriptor(dim, f))

    @_annotate_halo_start
    def start(
        self,
        dim: gtx.Dimension,
        *fields: gtx.Field | data_alloc.NDArray,
        stream: decomp_defs.StreamLike = decomp_defs.DEFAULT_STREAM,
    ) -> MultiNodeResult:
        """Synchronize with `stream` and start the halo exchange of `*fields`."""
        assert dim in dims.horizontal_dims(), (
            f"first dimension must be one of ({list(dims.horizontal_dims())})"
        )

        applied_patterns = [self._get_applied_pattern(dim, f) for f in fields]
        if not ghex.__config__["gpu"]:
            # No GPU support fall back to the regular exchange function.
            handle = self._comm.exchange(applied_patterns)
        else:
            assert stream is not None
            handle = self._comm.schedule_exchange(
                patterns=applied_patterns,
                stream=stream,
            )
        log.debug(f"exchange for {len(fields)} fields of dimension ='{dim.value}' initiated.")
        return MultiNodeResult(handle, applied_patterns)

    def exchange(
        self,
        dim: gtx.Dimension,
        *fields: gtx.Field | data_alloc.NDArray,
        stream: decomp_defs.StreamLike | decomp_defs.BlockType = decomp_defs.DEFAULT_STREAM,
    ) -> None:
        # Fall back to the default implementation provided by the protocol.
        super().exchange(dim, *fields, stream=stream)
        log.debug(f"exchange for {len(fields)} fields of dimension ='{dim.value}' done.")


@dataclass
class HaloExchangeWait(decomp_defs.HaloExchangeWaitRuntime):
    exchange_object: GHexMultiNodeExchange

    def __call__(
        self,
        communication_handle: decomp_defs.ExchangeResult,
        stream: decomp_defs.StreamLike | decomp_defs.BlockType = decomp_defs.DEFAULT_STREAM,
    ) -> None:
        communication_handle.finish(stream=stream)


@decomp_defs.create_halo_exchange_wait.register(GHexMultiNodeExchange)
def create_multinode_halo_exchange_wait(runtime: GHexMultiNodeExchange) -> HaloExchangeWait:
    return HaloExchangeWait(runtime)


@dataclass
class MultiNodeResult(decomp_defs.ExchangeResult):
    handle: Any
    pattern_refs: Any

    def finish(
        self,
        stream: decomp_defs.StreamLike | decomp_defs.BlockType = decomp_defs.DEFAULT_STREAM,
    ) -> None:
        """Finish the initiated halo exchange and either block or schedule completion on `stream`."""
        if (not ghex.__config__["gpu"]) or stream is decomp_defs.BLOCK:
            # No GPU support or blocking wait requested -> use normal `wait()`.
            self.handle.wait()

        else:
            # Stream given, perform a scheduled wait.
            self.handle.schedule_wait(stream)

    def is_ready(self) -> bool:
        return self.handle.is_ready()


@dataclass
class _ProfiledMultiNodeResult(MultiNodeResult):
    """A `MultiNodeResult` whose `finish()` closes the profiler range of the exchange."""

    exchange_range: contextlib.AbstractContextManager[None] | None

    def finish(
        self,
        stream: decomp_defs.StreamLike | decomp_defs.BlockType = decomp_defs.DEFAULT_STREAM,
    ) -> None:
        try:
            super().finish(stream=stream)
        finally:
            # Closed only once, finishing again must not close an unrelated range.
            if self.exchange_range is not None:
                self.exchange_range.__exit__(None, None, None)
                self.exchange_range = None


@decomp_defs.create_exchange.register(MPICommProcessProperties)
def create_multinode_node_exchange(
    process_props: MPICommProcessProperties, decomp_info: decomp_defs.DecompositionInfo
) -> decomp_defs.ExchangeRuntime:
    if process_props.comm_size == 1:
        return SingleNodeExchange()
    key = (id(process_props), id(decomp_info))
    if (exchange := _exchange_cache.get(key)) is not None:
        return exchange
    exchange = GHexMultiNodeExchange(process_props, decomp_info)
    _exchange_cache[key] = exchange
    return exchange


def _reduction_ranges(operation: str) -> tuple[contextlib.AbstractContextManager[None], ...]:
    """The profiler ranges of the device sync and of the rest of a global reduction, named after its call site."""

    def names(call: ast.Call | None, caller: str) -> tuple[str, ...]:
        args = [*call.args, *(kw.value for kw in call.keywords)] if call is not None else []
        buffer = _argument_name(args[0]) if args else "buffer"
        return tuple(f"reduction.{step}({buffer}) {caller}" for step in ("device_sync", operation))

    return _call_site_ranges(("reduction", operation), names)


def _annotate_reduction[F: Callable[..., state_utils.ScalarType]](reduction: F) -> F:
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
            _synchronize_device(buffer)
        with reduction_range:
            return reduction(self, buffer)

    return cast(F, wrapper)


# one rank's contribution to a reduction: the result of a local reduction (a NumPy scalar or
# a 0-d array), a 0-d buffer or the 1-element identity of the reduction
type _LocalContribution = np.generic | data_alloc.NDArray


@dataclasses.dataclass
class GlobalReductions(Reductions):
    """
    MPI-aware global reductions.

    Owner masks from the decomposition info are stored internally, keyed by the
    horizontal dimension size (num_cells, num_edges, num_vertices). The correct
    mask is resolved from buffer.shape[0], ensuring only owned (non-halo)
    elements participate in the reduction. If two dimensions have the same local
    size on any rank, construction raises on all ranks.

    The global number of owned points of each horizontal dimension is summed over
    all ranks once, at construction, which is therefore collective. The global
    number of elements a reduction runs over then follows without communication
    from it and the trailing shape of the buffer. This assumes that all ranks have
    the same number of vertical levels, i.e. pass buffers of the same trailing
    shape to a reduction. A 0-d buffer contributes one element per rank. Unless
    Python runs optimized (``-O`` or ``PYTHONOPTIMIZE``), each reduction checks the
    assumption first, with one more collective, so that a mismatch raises on all
    ranks instead of giving rank-dependent results or leaving ranks waiting.
    """

    # TODO (jcanton,msimberg,nfarabullini): the reductions may be better if
    # receiving Fields as arguments instead of NDArray, such that they get
    # domain info that can be used for masks

    process_props: decomp_defs.ProcessProperties
    _owner_masks: dict[int, data_alloc.NDArray] = dataclasses.field(default_factory=dict)
    _global_owned_sizes: dict[int, int] = dataclasses.field(default_factory=dict)

    def __init__(
        self,
        process_props: decomp_defs.ProcessProperties,
        decomposition_info: decomp_defs.DecompositionInfo,
    ) -> None:
        self.process_props = process_props
        masks = {
            dim: decomposition_info.owner_mask(dim)
            for dim in (dims.CellDim, dims.EdgeDim, dims.VertexDim)
        }
        local_sizes = {dim.value: mask.shape[0] for dim, mask in masks.items()}
        is_ambiguous = len(set(local_sizes.values())) < len(local_sizes)
        # the ambiguity of this rank travels with its owned sizes, so that all ranks raise together
        local_counts = np.asarray(
            [*(int(mask.sum()) for mask in masks.values()), int(is_ambiguous)], dtype=np.int64
        )
        global_counts = np.empty_like(local_counts)
        self.process_props.comm.Allreduce(local_counts, global_counts, mpi4py.MPI.SUM)
        *global_owned_sizes, num_ambiguous_ranks = global_counts.tolist()
        if num_ambiguous_ranks > 0:
            raise ValueError(
                f"Ambiguous horizontal dimension sizes on {num_ambiguous_ranks} rank(s): multiple "
                f"dimensions have the same local size (on this rank: {local_sizes}). Cannot "
                f"auto-resolve owner mask."
            )
        self._owner_masks = {mask.shape[0]: mask for mask in masks.values()}
        self._global_owned_sizes = dict(zip(local_sizes.values(), global_owned_sizes, strict=True))

    def _prepare_buffer(self, buffer: data_alloc.NDArray) -> tuple[data_alloc.NDArray, int]:
        """Owned entries of `buffer` and their global number over all ranks.

        The global number needs no communication: it is the global number of owned
        points of the buffer's horizontal dimension, summed at construction, times the
        trailing shape of the buffer. A 0-d buffer is returned as is and counts one
        element per rank. Unless Python runs optimized, the ranks first check that they
        all passed buffers of the same trailing shape, which is collective.
        """
        if __debug__:
            # every rank gathers the shapes of all ranks, so that all of them raise together
            shapes = self.process_props.comm.allgather((buffer.ndim, buffer.shape[1:]))
            if len(set(shapes)) > 1:
                raise ValueError(
                    f"Global reductions need buffers of the same trailing shape on all ranks, "
                    f"got (ndim, trailing shape) by rank: {shapes}."
                )
        if buffer.ndim == 0:
            return buffer, self.process_props.comm_size
        owner_mask = self._resolve_owner_mask(buffer)
        global_size = self._global_owned_sizes[buffer.shape[0]] * math.prod(buffer.shape[1:])
        return buffer[owner_mask], global_size

    def _resolve_owner_mask(self, buffer: data_alloc.NDArray) -> data_alloc.NDArray:
        """Resolve the 1D owner mask for the buffer's first dimension.

        The returned mask is always 1D (num_horizontal,). When used for
        indexing, NumPy's boolean indexing with a 1D mask on a
        multi-dimensional array selects along the first axis, so
        ``buffer[mask]`` works correctly for both 1D buffers of shape
        ``(num_horizontal,)`` and 2D buffers of shape
        ``(num_horizontal, K)``.
        """
        first_dim_size = buffer.shape[0]
        if first_dim_size not in self._owner_masks:
            raise ValueError(
                f"Cannot resolve owner mask: buffer's first dimension size "
                f"({first_dim_size}) does not match any known horizontal "
                f"dimension (known sizes: {list(self._owner_masks.keys())})."
            )
        return self._owner_masks[first_dim_size]

    @staticmethod
    def _min_identity(dtype: np.dtype, array_ns: ModuleType = np) -> data_alloc.NDArray:
        if array_ns.issubdtype(dtype, array_ns.integer):
            return array_ns.asarray([dtype.type(array_ns.iinfo(dtype).max)])
        elif array_ns.issubdtype(dtype, array_ns.floating):
            return array_ns.asarray([dtype.type(array_ns.inf)])
        else:
            raise TypeError(f"Unsupported dtype for min identity: {dtype}")

    @staticmethod
    def _max_identity(dtype: np.dtype, array_ns: ModuleType = np) -> data_alloc.NDArray:
        if array_ns.issubdtype(dtype, array_ns.integer):
            return array_ns.asarray([dtype.type(array_ns.iinfo(dtype).min)])
        elif array_ns.issubdtype(dtype, array_ns.floating):
            return array_ns.asarray([dtype.type(-array_ns.inf)])
        else:
            raise TypeError(f"Unsupported dtype for max identity: {dtype}")

    @staticmethod
    def _sum_identity(dtype: np.dtype, array_ns: ModuleType = np) -> data_alloc.NDArray:
        return array_ns.asarray([dtype.type(0)])

    @staticmethod
    def _nan_as_inf(value: _LocalContribution, array_ns: ModuleType = np) -> _LocalContribution:
        """`value`, with a NaN replaced by +inf.

        ``MPI.MAX`` compares with ``>``, which is false for NaN, so a NaN would survive the
        reduction on some ranks only. +inf compares reliably, so every rank sees that the
        buffer is not finite and all of them raise together.
        """
        return array_ns.where(array_ns.isfinite(value), value, array_ns.inf).astype(value.dtype)

    @staticmethod
    def _local_contribution(
        buffer: data_alloc.NDArray,
        local_reduction: Callable[[data_alloc.NDArray], _LocalContribution],
        identity: Callable[[np.dtype, ModuleType], data_alloc.NDArray],
    ) -> _LocalContribution:
        """This rank's contribution to a reduction of the prepared `buffer`.

        A rank without owned entries contributes the `identity` of the reduction, and a 0-d
        buffer is its own local reduction, which skips the kernel launch.
        """
        if buffer.size == 0:
            return identity(buffer.dtype, data_alloc.array_namespace(buffer))
        if buffer.ndim == 0:
            return buffer
        return local_reduction(buffer)

    def _allreduce_value(
        self, local_contribution: _LocalContribution, global_reduction: mpi4py.MPI.Op
    ) -> state_utils.ScalarType:
        array_ns = data_alloc.array_namespace(local_contribution)
        recv_buffer = array_ns.empty(1, dtype=local_contribution.dtype)
        if hasattr(
            array_ns, "cuda"
        ):  # https://mpi4py.readthedocs.io/en/stable/tutorial.html#gpu-aware-mpi-python-gpu-arrays
            array_ns.cuda.runtime.deviceSynchronize()
        self.process_props.comm.Allreduce(local_contribution, recv_buffer, global_reduction)
        return recv_buffer.item()

    def _reduce(
        self,
        buffer: data_alloc.NDArray,
        local_reduction: Callable[[data_alloc.NDArray], _LocalContribution],
        global_reduction: mpi4py.MPI.Op,
        identity: Callable[[np.dtype, ModuleType], data_alloc.NDArray],
    ) -> state_utils.ScalarType:
        return self._allreduce_value(
            self._local_contribution(buffer, local_reduction, identity), global_reduction
        )

    @_annotate_reduction
    def min(self, buffer: data_alloc.NDArray) -> state_utils.ScalarType:
        buffer, global_size = self._prepare_buffer(buffer)
        if global_size == 0:
            raise ValueError("global_min requires a non-empty buffer")
        array_ns = data_alloc.array_namespace(buffer)
        return self._reduce(buffer, array_ns.min, mpi4py.MPI.MIN, self._min_identity)

    @_annotate_reduction
    def max(self, buffer: data_alloc.NDArray) -> state_utils.ScalarType:
        buffer, global_size = self._prepare_buffer(buffer)
        if global_size == 0:
            raise ValueError("global_max requires a non-empty buffer")
        array_ns = data_alloc.array_namespace(buffer)
        return self._reduce(buffer, array_ns.max, mpi4py.MPI.MAX, self._max_identity)

    @_annotate_reduction
    def sum(self, buffer: data_alloc.NDArray) -> state_utils.ScalarType:
        """Sum of the owned entries over all ranks.

        Floating-point buffers use ICON's order-insensitive sum, so the result does not depend
        on the decomposition. A NaN or infinite entry on any rank raises ``ValueError`` on
        every rank.
        """
        buffer, global_size = self._prepare_buffer(buffer)
        if global_size == 0:
            raise ValueError("global_sum requires a non-empty buffer")
        return self._sum(buffer)

    @_annotate_reduction
    def mean(self, buffer: data_alloc.NDArray) -> state_utils.ScalarType:
        buffer, global_size = self._prepare_buffer(buffer)
        if global_size == 0:
            raise ValueError("global_mean requires a non-empty buffer")
        return self._sum(buffer) / global_size

    def _sum(self, buffer: data_alloc.NDArray) -> state_utils.ScalarType:
        """Sum of a prepared buffer that is non-empty over all ranks."""
        array_ns = data_alloc.array_namespace(buffer)
        if not np.issubdtype(buffer.dtype, np.floating):
            return self._reduce(buffer, array_ns.sum, mpi4py.MPI.SUM, self._sum_identity)
        local_abs_max = self._local_contribution(
            array_ns.abs(buffer), array_ns.max, self._sum_identity
        )
        abs_max = self._allreduce_value(self._nan_as_inf(local_abs_max, array_ns), mpi4py.MPI.MAX)
        return decomp_defs.order_insensitive_sum(buffer, abs_max, allreduce=self._allreduce_exact)

    def _allreduce_exact(self, total: int) -> int:
        # ICON reduces its two int64 sums with an integer MPI sum; here they are combined into
        # one Python integer of up to 93 bits per rank, which the pickling ``allreduce`` adds
        # exactly
        return self.process_props.comm.allreduce(total, op=mpi4py.MPI.SUM)


@decomp_defs.create_reduction.register(MPICommProcessProperties)
def create_global_reduction(
    process_props: MPICommProcessProperties, decomposition_info: decomp_defs.DecompositionInfo
) -> Reductions:
    if process_props.comm_size == 1:
        return SingleNodeReductions()
    key = (id(process_props), id(decomposition_info))
    if (reduction := _reduction_cache.get(key)) is not None:
        return reduction
    reduction = GlobalReductions(process_props, decomposition_info)
    _reduction_cache[key] = reduction
    return reduction
