# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
import dataclasses
import functools
import itertools
import logging
import operator
from types import ModuleType
from typing import Any

import numpy as np
import pytest
from gt4py import next as gtx

from icon4py.model.common import dimension as dims
from icon4py.model.common.decomposition import definitions as decomp_defs
from icon4py.model.common.utils import data_allocation as data_alloc
from icon4py.model.testing import test_utils


_log = logging.getLogger(__file__)


def check_comm_size(
    process_props: decomp_defs.ProcessProperties, sizes: tuple[int, ...] = (1, 2, 4)
) -> None:
    if process_props.comm_size not in sizes:
        pytest.xfail(
            f"wrong comm size: {process_props.comm_size}: test only works for comm-sizes: {sizes}"
        )


def log_process_properties(process_props: decomp_defs.ProcessProperties) -> None:
    _log.info(f"rank={process_props.rank}/{process_props.comm_size}")


def log_local_field_size(decomposition_info: decomp_defs.DecompositionInfo) -> None:
    _log.info(
        f"local grid size: cells={decomposition_info.global_index(dims.CellDim).size}, "
        f"edges={decomposition_info.global_index(dims.EdgeDim).size}, "
        f"vertices={decomposition_info.global_index(dims.VertexDim).size}"
    )


@dataclasses.dataclass(frozen=True, init=False)
class DummyProps(decomp_defs.ProcessProperties):
    comm: Any
    comm_name: str
    comm_size: int
    rank: int

    def __init__(self, rank: int, comm_size: int) -> None:
        object.__setattr__(self, "rank", rank % comm_size)
        object.__setattr__(self, "comm", None)
        object.__setattr__(self, "comm_name", f"dummy on comm size {comm_size}")
        object.__setattr__(self, "comm_size", comm_size)


def dummy_four_ranks(rank: int) -> decomp_defs.ProcessProperties:
    return DummyProps(rank=rank, comm_size=4)


def gather_field(field: np.ndarray, process_props: decomp_defs.ProcessProperties) -> tuple:
    constant_dims = tuple(field.shape[1:])
    _log.info(
        f"gather_field on rank={process_props.rank} - gathering field of local shape {field.shape}"
    )
    # Because of sparse indexing the field may have a non-contigous layout,
    # which Gatherv doesn't support. Make sure the field is contiguous.
    field = np.ascontiguousarray(field)
    constant_length = functools.reduce(operator.mul, constant_dims, 1)
    local_sizes = np.array(process_props.comm.gather(field.size, root=0))
    if process_props.rank == 0:
        recv_buffer = np.empty(np.sum(local_sizes), dtype=field.dtype)
        _log.info(
            f"gather_field on rank = {process_props.rank} - setup receive buffer with size {sum(local_sizes)} on rank 0"
        )
    else:
        recv_buffer = None

    process_props.comm.Gatherv(sendbuf=field, recvbuf=(recv_buffer, local_sizes), root=0)
    if process_props.rank == 0:
        local_first_dim = tuple(sz // constant_length for sz in local_sizes)
        _log.info(
            f" gather_field on rank = 0: computed local dims {local_first_dim} - constant dims {constant_dims}"
        )
        gathered_field = recv_buffer.reshape((-1, *constant_dims))  # type: ignore [union-attr]
    else:
        gathered_field = None
        local_first_dim = field.shape
    return local_first_dim, gathered_field


def check_local_global_field(
    *,
    decomposition_info: decomp_defs.DecompositionInfo,
    process_props: decomp_defs.ProcessProperties,  # F811 # fixture
    dim: type[gtx.Dimension],
    global_reference_field: np.ndarray,
    local_field: np.ndarray,
    check_halos: bool,
    atol: float,
    rtol: float = 0.0,
) -> None:
    if dim.kind == gtx.DimensionKind.VERTICAL:
        test_utils.assert_dallclose(global_reference_field, local_field)
        return

    _log.info(
        f" rank= {process_props.rank}/{process_props.comm_size}----exchanging field of main dim {dim}"
    )
    assert (
        local_field.shape[0]
        == decomposition_info.global_index(dim, decomp_defs.DecompositionInfo.EntryType.ALL).shape[
            0
        ]
    )

    # Compare halo against global reference field
    if check_halos:
        halo_entry_types = [
            decomp_defs.DecompositionInfo.EntryType.HALO,
            decomp_defs.DecompositionInfo.EntryType.HALO_LEVEL_1,
            decomp_defs.DecompositionInfo.EntryType.HALO_LEVEL_2,
        ]
        for entry_type in halo_entry_types:
            desired = global_reference_field[
                data_alloc.as_numpy(decomposition_info.global_index(dim, entry_type))
            ]
            actual = local_field[
                data_alloc.as_numpy(decomposition_info.local_index(dim, entry_type))
            ]
            if actual.shape[0] > 0 and desired.shape[0] > 0:
                # abuse err_msg to print the domain region
                test_utils.assert_dallclose(
                    actual,
                    desired,
                    atol=atol,
                    rtol=rtol,
                    err_msg=entry_type.name,
                )

    # Compare owned local field, excluding halos, against global reference
    # field, by gathering owned entries to the first rank. This ensures that in
    # total we have the full global field distributed on all ranks.
    owned_entries = local_field[
        data_alloc.as_numpy(
            decomposition_info.local_index(dim, decomp_defs.DecompositionInfo.EntryType.OWNED)
        )
    ]
    gathered_sizes, gathered_field = gather_field(owned_entries, process_props)

    global_index_sizes, gathered_global_indices = gather_field(
        data_alloc.as_numpy(
            decomposition_info.global_index(dim, decomp_defs.DecompositionInfo.EntryType.OWNED)
        ),
        process_props,
    )

    if process_props.rank == 0:
        _log.info(f"rank = {process_props.rank}: asserting gathered fields: ")

        assert np.all(gathered_sizes == global_index_sizes), (
            f"gathered field sizes do not match:  {dim} {gathered_sizes} - {global_index_sizes}"
        )
        _log.info(
            f"rank = {process_props.rank}: Checking field size on dim ={dim}: --- gathered sizes {gathered_sizes} = {sum(gathered_sizes)}"
        )
        _log.info(
            f"rank = {process_props.rank}:                      --- gathered field has size {gathered_sizes}"
        )
        sorted_ = np.zeros(global_reference_field.shape, dtype=gtx.float64)
        sorted_[gathered_global_indices] = gathered_field
        _log.info(
            f" rank = {process_props.rank}: SHAPES: global reference field {global_reference_field.shape}, gathered = {gathered_field.shape}"
        )

        # abuse err_msg to print the domain region
        test_utils.assert_dallclose(
            sorted_,
            global_reference_field,
            atol=atol,
            rtol=rtol,
            err_msg="internal",
        )


#: Global sizes of the synthetic decomposition, one small grid per horizontal dimension.
SYNTHETIC_GLOBAL_SIZES = {dims.CellDim: 109, dims.EdgeDim: 75, dims.VertexDim: 41}
#: Fake halo entries per rank; distinct per dimension so that the local sizes differ, which
#: ``GlobalReductions`` relies on to resolve the owner mask of a buffer by its size.
_SYNTHETIC_NUM_HALOS = {dims.CellDim: 2, dims.EdgeDim: 3, dims.VertexDim: 4}


def synthetic_decomposition_info(
    process_props: decomp_defs.ProcessProperties,
    array_ns: ModuleType = np,
) -> decomp_defs.DecompositionInfo:
    """Uneven partition with shuffled local order and fake halos; the last rank owns nothing.

    The arrays are built with numpy and stored in `array_ns`.
    """
    empty_rank = process_props.comm_size - 1
    info = decomp_defs.DecompositionInfo()
    for dim, global_size in SYNTHETIC_GLOBAL_SIZES.items():
        # deterministic, rank-independent seed (hash() is per-process randomized)
        rng = np.random.default_rng(seed=sum(ord(c) for c in dim.__name__))
        permutation = rng.permutation(global_size)
        working_ranks = [r for r in range(process_props.comm_size) if r != empty_rank]
        bounds = np.linspace(0, global_size, len(working_ranks) + 1).astype(int)
        owned_by_rank = {
            rank: permutation[start:stop]
            for rank, (start, stop) in zip(working_ranks, itertools.pairwise(bounds), strict=False)
        }
        owned_by_rank[empty_rank] = np.asarray([], dtype=np.int64)
        owned = owned_by_rank[process_props.rank]
        # fake halos: entries owned by the next working rank, as a real decomposition
        # would have (at 2 ranks there is only one working rank, which then donates its
        # own entries -- still halos in the sense that the owner mask is False on them)
        halo_donor = working_ranks[0] if process_props.rank == empty_rank else None
        if halo_donor is None:
            next_index = (working_ranks.index(process_props.rank) + 1) % len(working_ranks)
            halo_donor = working_ranks[next_index]
        halos = owned_by_rank[halo_donor][: _SYNTHETIC_NUM_HALOS[dim]]
        local_global_index = np.concatenate([owned, halos]).astype(np.int64)
        owner_mask = np.zeros(local_global_index.shape[0], dtype=bool)
        owner_mask[: owned.shape[0]] = True
        local_shuffle = rng.permutation(local_global_index.shape[0])
        local_global_index = local_global_index[local_shuffle]
        owner_mask = owner_mask[local_shuffle]
        halo_levels = np.where(
            owner_mask,
            decomp_defs.DecompositionFlag.OWNED.value,
            decomp_defs.DecompositionFlag.FIRST_HALO_LEVEL.value,
        )
        info.set_dimension(
            dim,
            array_ns.asarray(local_global_index),
            array_ns.asarray(owner_mask),
            array_ns.asarray(halo_levels),
        )
    return info
