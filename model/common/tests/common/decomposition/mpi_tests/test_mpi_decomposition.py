# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
import copy
import functools
import logging
import math
from typing import Any

import gt4py.next as gtx
import gt4py.next.typing as gtx_typing
import numpy as np
import pytest

import icon4py.model.testing.test_utils as test_helpers
from icon4py.model.common import dimension as dims, model_backends
from icon4py.model.common.decomposition import definitions as decomp_defs, mpi_decomposition
from icon4py.model.common.grid import horizontal as h_grid, icon
from icon4py.model.common.interpolation import interpolation_fields
from icon4py.model.common.utils import data_allocation as data_alloc
from icon4py.model.testing import definitions as test_defs, parallel_helpers, serialbox

from ...fixtures import (
    backend,
    backend_allocator,
    data_provider,
    decomposition_info,
    download_ser_data,
    experiment,
    experiment_description,
    grid_savepoint,
    icon_grid,
    interpolation_savepoint,
    metrics_savepoint,
    process_props,
)


_log = logging.getLogger(__name__)


@pytest.mark.mpi(min_size=2)
@pytest.mark.parametrize("process_props", [True], indirect=True)
def test_props(process_props: decomp_defs.ProcessProperties) -> None:
    assert process_props.comm
    assert process_props.comm_size > 1
    assert 0 <= process_props.rank < process_props.comm_size


@pytest.mark.mpi(min_size=2)
@pytest.mark.parametrize(
    "experiment_description",
    [
        test_defs.Experiments.MCH_CH_R04B09,
    ],
)
@pytest.mark.parametrize("process_props", [True], indirect=True)
@pytest.mark.parametrize(
    ("dim, owned, total"),
    (
        (dims.CellDim, (10448, 10448), (10611, 10612)),
        (dims.EdgeDim, (15820, 15738), (16065, 16067)),
        (dims.VertexDim, (5373, 5290), (5455, 5456)),
    ),
)
@pytest.mark.datatest
def test_decomposition_info_masked(  # noqa: PLR0917 [too-many-positional-arguments]
    dim: gtx.Dimension,
    owned: int,
    total: int,
    caplog: Any,
    download_ser_data: Any,
    decomposition_info: decomp_defs.DecompositionInfo,
    process_props: decomp_defs.ProcessProperties,
    experiment: test_defs.Experiment,
) -> None:
    parallel_helpers.check_comm_size(process_props, sizes=(2,))
    my_rank = process_props.rank
    all_indices = decomposition_info.global_index(dim, decomp_defs.DecompositionInfo.EntryType.ALL)
    my_total = total[my_rank]
    my_owned = owned[my_rank]
    assert all_indices.shape[0] == my_total

    owned_indices = decomposition_info.global_index(
        dim, decomp_defs.DecompositionInfo.EntryType.OWNED
    )
    assert owned_indices.shape[0] == my_owned

    halo_indices = decomposition_info.global_index(
        dim, decomp_defs.DecompositionInfo.EntryType.HALO
    )
    assert halo_indices.shape[0] == my_total - my_owned
    _assert_index_partitioning(all_indices, halo_indices, owned_indices)


def _assert_index_partitioning(all_indices, halo_indices, owned_indices):
    owned_list = owned_indices.tolist()
    halos_list = halo_indices.tolist()
    all_list = all_indices.tolist()
    assert set(owned_list) & set(halos_list) == set()
    assert set(owned_list) & set(all_list) == set(owned_list)
    assert set(halos_list) & set(all_list) == set(halos_list)
    assert set(halos_list) | set(owned_list) == set(all_list)


@pytest.mark.parametrize("process_props", [True], indirect=True)
@pytest.mark.parametrize(
    "experiment_description",
    [
        test_defs.Experiments.MCH_CH_R04B09,
    ],
)
@pytest.mark.parametrize(
    ("dim, owned, total"),
    (
        (dims.CellDim, (10448, 10448), (10611, 10612)),
        (dims.EdgeDim, (15820, 15738), (16065, 16067)),
        (dims.VertexDim, (5373, 5290), (5455, 5456)),
    ),
)
@pytest.mark.datatest
@pytest.mark.mpi(min_size=2)
def test_decomposition_info_local_index(  # noqa: PLR0917 [too-many-positional-arguments]
    dim: gtx.Dimension,
    owned: int,
    total: int,
    caplog: Any,
    decomposition_info: decomp_defs.DecompositionInfo,
    process_props: decomp_defs.ProcessProperties,
    experiment: test_defs.Experiment,
):
    caplog.set_level(logging.INFO)
    parallel_helpers.check_comm_size(process_props, sizes=(2,))
    my_rank = process_props.rank
    all_indices = decomposition_info.local_index(dim, decomp_defs.DecompositionInfo.EntryType.ALL)
    my_total = total[my_rank]
    my_owned = owned[my_rank]

    assert all_indices.shape[0] == my_total
    assert np.array_equal(all_indices, np.arange(0, my_total))
    halo_indices = decomposition_info.local_index(dim, decomp_defs.DecompositionInfo.EntryType.HALO)
    assert halo_indices.shape[0] == my_total - my_owned
    assert halo_indices.shape[0] < all_indices.shape[0]
    assert np.all(halo_indices <= np.max(all_indices))

    owned_indices = decomposition_info.local_index(
        dim, decomp_defs.DecompositionInfo.EntryType.OWNED
    )
    assert owned_indices.shape[0] == my_owned
    assert owned_indices.shape[0] <= all_indices.shape[0]
    assert np.all(owned_indices <= np.max(all_indices))
    _assert_index_partitioning(all_indices, halo_indices, owned_indices)


@pytest.mark.datatest
@pytest.mark.mpi
@pytest.mark.parametrize("dim", dims.horizontal_dims())
def test_decomposition_info_halo_level_mask(
    dim: gtx.Dimension,
    experiment: test_defs.Experiment,
    decomposition_info: decomp_defs.DecompositionInfo,
) -> None:
    first_halo_level = decomposition_info.halo_level_mask(
        dim, decomp_defs.DecompositionFlag.FIRST_HALO_LEVEL
    )
    assert first_halo_level.ndim == 1
    assert np.count_nonzero(first_halo_level) == decomposition_info.get_halo_size(
        dim, decomp_defs.DecompositionFlag.FIRST_HALO_LEVEL
    )
    second_halo_level = decomposition_info.halo_level_mask(
        dim, decomp_defs.DecompositionFlag.SECOND_HALO_LEVEL
    )
    assert second_halo_level.ndim == 1
    assert np.count_nonzero(second_halo_level) == decomposition_info.get_halo_size(
        dim, decomp_defs.DecompositionFlag.SECOND_HALO_LEVEL
    )
    assert np.count_nonzero(first_halo_level) + np.count_nonzero(
        second_halo_level
    ) == np.count_nonzero(~decomposition_info.owner_mask(dim))


@pytest.mark.datatest
@pytest.mark.mpi
@pytest.mark.parametrize("dim", dims.horizontal_dims())
def test_decomposition_info_third_level_is_empty(
    dim: gtx.Dimension,
    experiment: test_defs.Experiment,
    decomposition_info: decomp_defs.DecompositionInfo,
) -> None:
    level = decomposition_info.halo_level_mask(dim, decomp_defs.DecompositionFlag.THIRD_HALO_LEVEL)
    assert np.count_nonzero(level) == 0


@pytest.mark.mpi
@pytest.mark.parametrize("process_props", [True], indirect=True)
@pytest.mark.parametrize("num", [1, 2, 3, 4, 5, 6, 7, 8])
def test_domain_descriptor_id_are_globally_unique(
    num: int,
    process_props: decomp_defs.ProcessProperties,
) -> None:
    size = process_props.comm_size
    id_gen = decomp_defs.DomainDescriptorIdGenerator(process_props=process_props)
    id1 = id_gen()
    assert id1 == process_props.comm_size * process_props.rank
    assert id1 < process_props.comm_size * (process_props.rank + 2)
    ids = []
    ids.append(id1)
    for _ in range(1, num * size):
        next_id = id_gen()
        assert next_id > id1
        ids.append(next_id)
    all_ids = process_props.comm.gather(ids, root=0)
    if process_props.rank == 0:
        all_ids = np.asarray(all_ids).flatten()
        assert len(all_ids) == size * size * num
        assert len(all_ids) == len(set(all_ids))


@pytest.mark.mpi
@pytest.mark.datatest
@pytest.mark.parametrize("process_props", [True], indirect=True)
def test_decomposition_info_matches_gridsize(
    caplog: Any,
    decomposition_info: decomp_defs.DecompositionInfo,
    icon_grid: icon.IconGrid,
    process_props: decomp_defs.ProcessProperties,
) -> None:
    parallel_helpers.check_comm_size(process_props)
    assert (
        decomposition_info.global_index(
            dim=dims.CellDim, entry_type=decomp_defs.DecompositionInfo.EntryType.ALL
        ).shape[0]
        == icon_grid.num_cells
    )
    assert (
        decomposition_info.global_index(
            dims.VertexDim, decomp_defs.DecompositionInfo.EntryType.ALL
        ).shape[0]
        == icon_grid.num_vertices
    )
    assert (
        decomposition_info.global_index(
            dims.EdgeDim, decomp_defs.DecompositionInfo.EntryType.ALL
        ).shape[0]
        == icon_grid.num_edges
    )


@pytest.mark.mpi
@pytest.mark.datatest
@pytest.mark.parametrize("process_props", [True], indirect=True)
def test_create_multi_rank_runtime_with_mpi(
    decomposition_info: decomp_defs.DecompositionInfo,
    process_props: decomp_defs.ProcessProperties,
) -> None:
    exchange = decomp_defs.create_exchange(process_props, decomposition_info)
    if process_props.comm_size > 1:
        assert isinstance(exchange, mpi_decomposition.GHexMultiNodeExchange)
    else:
        assert isinstance(exchange, decomp_defs.SingleNodeExchange)


@pytest.mark.mpi
@pytest.mark.parametrize("process_props", [True], indirect=True)
@pytest.mark.parametrize("dimension", dims.horizontal_dims())
def test_exchange_on_dummy_data(
    process_props: decomp_defs.ProcessProperties,
    decomposition_info: decomp_defs.DecompositionInfo,
    grid_savepoint: serialbox.IconGridSavepoint,
    dimension: gtx.Dimension,
    backend_allocator: gtx_typing.Allocator,
) -> None:
    exchange = decomp_defs.create_exchange(process_props, decomposition_info)
    grid = grid_savepoint.construct_icon_grid(allocator=backend_allocator)

    number = process_props.rank + 10
    input_field = data_alloc.constant_field(
        grid,
        number,
        dimension,
        dims.KDim,
        allocator=backend_allocator,
    )

    halo_points = data_alloc.as_numpy(
        decomposition_info.local_index(dimension, decomp_defs.DecompositionInfo.EntryType.HALO)
    )
    local_points = data_alloc.as_numpy(
        decomposition_info.local_index(dimension, decomp_defs.DecompositionInfo.EntryType.OWNED)
    )
    assert (input_field.ndarray == number).all()
    exchange.exchange(dimension, input_field, stream=decomp_defs.BLOCK)
    result = input_field.asnumpy()
    _log.info(f"rank={process_props.rank} - num of halo points ={halo_points.shape}")
    _log.info(
        f" rank={process_props.rank} - exchanged points: {np.sum(result != number) / grid.num_levels}"
    )
    _log.info(f"rank={process_props.rank} - halo points: {halo_points}")
    changed_points = np.argwhere(result[:, 2] != number)
    _log.info(f"rank={process_props.rank} - num changed points {changed_points.shape} ")

    assert (result[local_points, :] == number).all()
    assert (result[halo_points, :] != number).all()


@pytest.mark.mpi
@pytest.mark.parametrize("process_props", [True], indirect=True)
@pytest.mark.parametrize("dimension", dims.horizontal_dims())
def test_exchange_of_mixed_dtypes_on_dummy_data(
    process_props: decomp_defs.ProcessProperties,
    decomposition_info: decomp_defs.DecompositionInfo,
    grid_savepoint: serialbox.IconGridSavepoint,
    dimension: gtx.Dimension,
    backend_allocator: gtx_typing.Allocator,
) -> None:
    exchange = decomp_defs.create_exchange(process_props, decomposition_info)
    grid = grid_savepoint.construct_icon_grid(allocator=backend_allocator)

    number = process_props.rank + 10
    # float64, float32, float64: two dtype groups, and fields of one dtype are not adjacent
    input_fields = [
        data_alloc.constant_field(
            grid, number + offset, dimension, dims.KDim, dtype=dtype, allocator=backend_allocator
        )
        for offset, dtype in ((0, np.float64), (100, np.float32), (200, np.float64))
    ]

    halo_points = data_alloc.as_numpy(
        decomposition_info.local_index(dimension, decomp_defs.DecompositionInfo.EntryType.HALO)
    )
    local_points = data_alloc.as_numpy(
        decomposition_info.local_index(dimension, decomp_defs.DecompositionInfo.EntryType.OWNED)
    )
    exchange.exchange(dimension, *input_fields, stream=decomp_defs.BLOCK)

    for offset, field in zip((0, 100, 200), input_fields, strict=True):
        result = field.asnumpy()
        assert (result[local_points, :] == number + offset).all()
        assert (result[halo_points, :] != number + offset).all()
        # halo values come from the other ranks' field at the same position
        assert np.isin(
            result[halo_points, :] - offset, 10 + np.arange(process_props.comm_size)
        ).all()


@pytest.mark.mpi(min_size=2)
@pytest.mark.parametrize("process_props", [True], indirect=True)
def test_exchange_without_fields_raises(
    process_props: decomp_defs.ProcessProperties,
    decomposition_info: decomp_defs.DecompositionInfo,
) -> None:
    exchange = decomp_defs.create_exchange(process_props, decomposition_info)
    assert isinstance(exchange, mpi_decomposition.GHexMultiNodeExchange)
    with pytest.raises(ValueError, match="without fields"):
        exchange.start(dims.CellDim)


@pytest.mark.mpi
@pytest.mark.datatest
@pytest.mark.embedded_only
@pytest.mark.parametrize("process_props", [False], indirect=True)
def test_halo_exchange_for_sparse_field(  # noqa: PLR0917 [too-many-positional-arguments]
    interpolation_savepoint: serialbox.InterpolationSavepoint,
    experiment: test_defs.Experiment,
    process_props: decomp_defs.ProcessProperties,
    grid_savepoint: serialbox.IconGridSavepoint,
    icon_grid: icon.IconGrid,
    decomposition_info: decomp_defs.DecompositionInfo,
):
    edge_length = grid_savepoint.primal_edge_length()
    edge_orientation = grid_savepoint.edge_orientation()
    area = grid_savepoint.cell_areas()
    field_ref = interpolation_savepoint.geofac_div()
    _log.info(
        f"{process_props.rank}/{process_props.comm_size}: size of reference field {field_ref.asnumpy().shape}"
    )
    result = data_alloc.zero_field(
        icon_grid, dims.CellDim, dims.C2EDim, dtype=gtx.float64, allocator=None
    )
    exchange = decomp_defs.create_exchange(process_props, decomposition_info)

    # mandatory computation on embedded because the result is sparse
    interpolation_fields.compute_geofac_div.with_backend(None)(
        edge_length,
        edge_orientation,
        area,
        out=result,
        offset_provider={"C2E": icon_grid.get_connectivity("C2E")},
    )
    _log.info(
        f"{process_props.rank}/{process_props.comm_size}: size of computed field {result.asnumpy().shape}"
    )
    exchange.exchange(dims.CellDim, result, stream=decomp_defs.BLOCK)

    assert test_helpers.dallclose(result.asnumpy(), field_ref.asnumpy())


@pytest.mark.mpi(min_size=2)
@pytest.mark.level("unit")
@pytest.mark.parametrize("process_props", [True], indirect=True)
def test_exchange_and_reduction_cached(
    process_props: decomp_defs.ProcessProperties,
    decomposition_info: decomp_defs.DecompositionInfo,
) -> None:
    exchange1 = decomp_defs.create_exchange(process_props, decomposition_info)
    exchange2 = decomp_defs.create_exchange(process_props, decomposition_info)
    assert exchange1 is exchange2

    reductions1 = decomp_defs.create_reduction(process_props, decomposition_info)
    reductions2 = decomp_defs.create_reduction(process_props, decomposition_info)
    assert reductions1 is reductions2


@pytest.mark.mpi(min_size=2)
@pytest.mark.level("unit")
@pytest.mark.parametrize("process_props", [True], indirect=True)
@pytest.mark.parametrize("non_finite", [np.nan, np.inf, -np.inf])
def test_global_sum_raises_on_a_non_finite_value_held_by_one_rank(
    process_props: decomp_defs.ProcessProperties,
    non_finite: float,
) -> None:
    """Every rank raises, none is left waiting in a collective: the NaN is turned into +inf
    before the MAX reduction, which would not propagate it reliably."""
    decomposition_info = parallel_helpers.synthetic_decomposition_info(process_props)
    reductions = decomp_defs.create_reduction(process_props, decomposition_info)
    owner_mask = decomposition_info.owner_mask(dims.CellDim)
    values = np.ones(owner_mask.shape[0])
    if process_props.rank == 0:
        values[np.flatnonzero(owner_mask)[0]] = non_finite

    with pytest.raises(ValueError, match="requires finite contributions"):
        reductions.sum(values)


@pytest.mark.mpi(min_size=2)
@pytest.mark.level("unit")
@pytest.mark.parametrize("process_props", [True], indirect=True)
@pytest.mark.parametrize("non_finite", [np.nan, np.inf, -np.inf])
def test_global_sum_of_0d_arrays_raises_on_a_non_finite_value_held_by_one_rank(
    process_props: decomp_defs.ProcessProperties,
    non_finite: float,
) -> None:
    """A 0-d buffer skips the local reduction, but not the NaN to +inf replacement."""
    decomposition_info = parallel_helpers.synthetic_decomposition_info(process_props)
    reductions = decomp_defs.create_reduction(process_props, decomposition_info)
    holder = process_props.comm_size - 1
    value = np.asarray(non_finite if process_props.rank == holder else 1.0)

    with pytest.raises(ValueError, match="requires finite contributions"):
        reductions.sum(value)


_REDUCTIONS = ("min", "max", "sum", "mean")
_SYNTHETIC_NUM_LEVELS = 5


def _synthetic_values(
    dim: gtx.Dimension = dims.CellDim,
    trailing_shape: tuple[int, ...] = (_SYNTHETIC_NUM_LEVELS,),
) -> np.ndarray:
    """Values of both signs with magnitudes over many binades, the same on every rank.

    For cells with 5 levels (the default) and this seed, no summation order of plain double
    sums over the per-rank parts of the tests below reproduces the single-rank sum at 2 to 12
    ranks, so their bitwise checks fail without the order-insensitive sum.
    """
    shape = (parallel_helpers.SYNTHETIC_GLOBAL_SIZES[dim], *trailing_shape)
    rng = np.random.default_rng(15)
    return rng.lognormal(0.0, 4.0, shape) * rng.choice([-1.0, 1.0], shape)


def _exact_sum_and_truncation_bound(values: np.ndarray) -> tuple[float, float]:
    """Exact sum of ``values`` and the largest error of its order-insensitive sum.

    Every contribution is truncated below ``abs_max * 2**-59``, then the total is rounded once.
    """
    exact = math.fsum(values.ravel())
    return exact, values.size * np.max(np.abs(values)) * 2.0**-59 + abs(exact) * 2.0**-52


@pytest.mark.mpi(min_size=2)
@pytest.mark.level("unit")
@pytest.mark.parametrize("process_props", [True], indirect=True)
def test_order_insensitive_sum_of_synthetic_values_matches_single_rank_bitwise(
    process_props: decomp_defs.ProcessProperties,
) -> None:
    """``order_insensitive_sum`` over a real MPI allreduce, with nothing else in between.

    The rows are split unevenly over the ranks and the last rank holds none.
    """
    global_values = _synthetic_values()
    rows = [*np.array_split(global_values, process_props.comm_size - 1), global_values[:0]]
    local_values = rows[process_props.rank]
    abs_max = float(np.max(np.abs(global_values)))

    single_rank = decomp_defs.order_insensitive_sum(global_values, abs_max)
    # the pickling ``allreduce`` adds Python integers exactly; its default operation is the sum
    result = decomp_defs.order_insensitive_sum(
        local_values, abs_max, allreduce=process_props.comm.allreduce
    )

    assert result == single_rank, f"rank={process_props.rank}: {result} != {single_rank}"
    exact, bound = _exact_sum_and_truncation_bound(global_values)
    assert result == pytest.approx(exact, abs=bound)


@pytest.mark.mpi(min_size=2)
@pytest.mark.level("unit")
@pytest.mark.parametrize("process_props", [True], indirect=True)
@pytest.mark.parametrize("reduction", _REDUCTIONS)
@pytest.mark.parametrize(
    "dim", list(parallel_helpers.SYNTHETIC_GLOBAL_SIZES), ids=lambda dim: dim.value
)
@pytest.mark.parametrize(
    "trailing_shape",
    [(), (_SYNTHETIC_NUM_LEVELS,), (_SYNTHETIC_NUM_LEVELS + 1,)],
    ids=["horizontal", "full_levels", "half_levels"],
)
def test_global_reductions_of_synthetic_values_match_single_rank_bitwise(  # noqa: PLR0917 [too-many-positional-arguments]
    process_props: decomp_defs.ProcessProperties,
    backend: model_backends.BackendLike,
    trailing_shape: tuple[int, ...],
    dim: gtx.Dimension,
    reduction: str,
    backend_allocator: gtx_typing.Allocator,
) -> None:
    """Counterpart of ``test_global_reductions_single_vs_multi_rank`` without grid data.

    The synthetic decomposition has a shuffled local order, fake halos and a rank without
    owned entries. The halos hold NaN, which poisons any reduction that does not mask them.
    """
    xp = data_alloc.import_array_ns(backend_allocator)
    decomposition_info = parallel_helpers.synthetic_decomposition_info(process_props, xp)
    host_values = _synthetic_values(dim, trailing_shape)
    global_values = xp.asarray(host_values)
    local_values = global_values[decomposition_info.global_index(dim)]
    local_values[~decomposition_info.owner_mask(dim)] = xp.nan

    single_rank = getattr(decomp_defs.SingleNodeReductions(), reduction)(global_values)
    reductions = decomp_defs.create_reduction(process_props, decomposition_info)
    result = getattr(reductions, reduction)(local_values)

    assert result == single_rank, (
        f"rank={process_props.rank}: multi-rank {reduction} = {result}, single-rank = {single_rank}"
    )
    if reduction in ("sum", "mean"):
        # math.fsum, the exact reference, runs on the host
        exact, bound = _exact_sum_and_truncation_bound(host_values)
        if reduction == "mean":
            exact, bound = exact / host_values.size, bound / host_values.size
        assert result == pytest.approx(exact, abs=bound)


@pytest.mark.mpi(min_size=2)
@pytest.mark.level("unit")
@pytest.mark.parametrize("process_props", [True], indirect=True)
@pytest.mark.parametrize("reduction", _REDUCTIONS)
def test_global_reductions_of_0d_arrays_match_single_rank_bitwise(
    process_props: decomp_defs.ProcessProperties,
    backend: model_backends.BackendLike,
    reduction: str,
    backend_allocator: gtx_typing.Allocator,
) -> None:
    """A 0-d buffer is one owned value per rank."""
    xp = data_alloc.import_array_ns(backend_allocator)
    decomposition_info = parallel_helpers.synthetic_decomposition_info(process_props, xp)
    per_rank_values = [(-1.0) ** rank * (rank + 1.5) for rank in range(process_props.comm_size)]

    single_rank = getattr(decomp_defs.SingleNodeReductions(), reduction)(
        xp.asarray(per_rank_values)
    )
    reductions = decomp_defs.create_reduction(process_props, decomposition_info)
    result = getattr(reductions, reduction)(xp.asarray(per_rank_values[process_props.rank]))

    assert result == single_rank, (
        f"rank={process_props.rank}: multi-rank {reduction} = {result}, single-rank = {single_rank}"
    )


@pytest.mark.mpi(min_size=2)
@pytest.mark.level("unit")
@pytest.mark.parametrize("process_props", [True], indirect=True)
@pytest.mark.parametrize("reduction", _REDUCTIONS)
def test_global_reductions_of_empty_buffer_raise_on_all_ranks(
    process_props: decomp_defs.ProcessProperties,
    backend: model_backends.BackendLike,
    reduction: str,
    backend_allocator: gtx_typing.Allocator,
) -> None:
    """Every rank raises, none is left waiting in a collective: each rank finds the buffer
    empty over all ranks without communicating."""
    xp = data_alloc.import_array_ns(backend_allocator)
    decomposition_info = parallel_helpers.synthetic_decomposition_info(process_props, xp)
    reductions = decomp_defs.create_reduction(process_props, decomposition_info)
    num_cells = decomposition_info.owner_mask(dims.CellDim).shape[0]

    with pytest.raises(ValueError, match=f"global_{reduction} requires a non-empty buffer"):
        getattr(reductions, reduction)(xp.zeros((num_cells, 0)))


@pytest.mark.mpi(min_size=2)
@pytest.mark.level("unit")
@pytest.mark.parametrize("process_props", [True], indirect=True)
@pytest.mark.parametrize("reduction", _REDUCTIONS)
@pytest.mark.parametrize("rank0_num_levels", [0, 3])
@pytest.mark.skipif(not __debug__, reason="the trailing shape is only checked without -O")
def test_global_reductions_raise_on_all_ranks_if_one_rank_passes_another_trailing_shape(
    process_props: decomp_defs.ProcessProperties,
    reduction: str,
    rank0_num_levels: int,
) -> None:
    """Every rank raises, none returns a rank-dependent result or is left waiting in a
    collective: only rank 0 passes a buffer with another number of levels. With 0 levels,
    rank 0 alone would find the buffer empty."""
    decomposition_info = parallel_helpers.synthetic_decomposition_info(process_props)
    reductions = decomp_defs.create_reduction(process_props, decomposition_info)
    num_cells = decomposition_info.owner_mask(dims.CellDim).shape[0]
    num_levels = rank0_num_levels if process_props.rank == 0 else 2

    with pytest.raises(ValueError, match="same trailing shape on all ranks"):
        getattr(reductions, reduction)(np.ones((num_cells, num_levels)))


@pytest.mark.mpi(min_size=2)
@pytest.mark.level("unit")
@pytest.mark.parametrize("process_props", [True], indirect=True)
def test_global_reductions_raise_on_all_ranks_if_one_rank_has_ambiguous_sizes(
    process_props: decomp_defs.ProcessProperties,
) -> None:
    """Every rank raises, none is left waiting in the collective of its next reduction: only
    rank 0 has as many edges as cells, and its flag travels with the owned sizes."""
    num_edges = 4 if process_props.rank == 0 else 5
    decomposition_info = decomp_defs.DecompositionInfo()
    for dim, size in ((dims.CellDim, 4), (dims.EdgeDim, num_edges), (dims.VertexDim, 3)):
        decomposition_info.set_dimension(dim, np.arange(size), np.ones(size, dtype=bool), None)

    with pytest.raises(ValueError, match=r"Ambiguous horizontal dimension sizes on 1 rank\(s\)"):
        mpi_decomposition.GlobalReductions(process_props, decomposition_info)


@pytest.mark.mpi(min_size=2)
@pytest.mark.level("unit")
@pytest.mark.parametrize("process_props", [True], indirect=True)
def test_clear_caches_creates_new_exchange_and_reduction(
    process_props: decomp_defs.ProcessProperties,
    decomposition_info: decomp_defs.DecompositionInfo,
) -> None:
    exchange1 = decomp_defs.create_exchange(process_props, decomposition_info)
    reductions1 = decomp_defs.create_reduction(process_props, decomposition_info)

    mpi_decomposition.clear_caches()

    exchange2 = decomp_defs.create_exchange(process_props, decomposition_info)
    reductions2 = decomp_defs.create_reduction(process_props, decomposition_info)
    assert exchange1 is not exchange2
    assert reductions1 is not reductions2


@pytest.mark.mpi(min_size=2)
@pytest.mark.level("unit")
@pytest.mark.parametrize("process_props", [True], indirect=True)
def test_exchange_and_reduction_cache_isolated_by_decomp_info(
    process_props: decomp_defs.ProcessProperties,
    decomposition_info: decomp_defs.DecompositionInfo,
) -> None:
    other_decomposition_info = copy.copy(decomposition_info)
    assert other_decomposition_info is not decomposition_info

    exchange1 = decomp_defs.create_exchange(process_props, decomposition_info)
    exchange2 = decomp_defs.create_exchange(process_props, other_decomposition_info)
    assert exchange1 is not exchange2

    reductions1 = decomp_defs.create_reduction(process_props, decomposition_info)
    reductions2 = decomp_defs.create_reduction(process_props, other_decomposition_info)
    assert reductions1 is not reductions2


def _assert_same_absmax_with_klev(
    result: tuple[float, int], expected: tuple[float, int], rank: int
) -> None:
    (value, level), (expected_value, expected_level) = result, expected
    assert value == expected_value or (math.isnan(value) and math.isnan(expected_value)), (
        f"rank={rank}: absmax_with_klev = {result}, expected {expected}"
    )
    assert level == expected_level, (
        f"rank={rank}: level by absmax_with_klev = {level}, expected {expected_level}"
    )


def _local_values_with_nan_halos(
    global_values: np.ndarray,
    decomposition_info: decomp_defs.DecompositionInfo,
    dim: gtx.Dimension,
    xp: Any,
) -> data_alloc.NDArray:
    """
    This rank's part of `global_values`, with NaN on the halos to catch a missing mask.
    """
    local_values = xp.asarray(global_values)[decomposition_info.global_index(dim)]
    local_values[~decomposition_info.owner_mask(dim)] = xp.nan
    return local_values


@pytest.mark.mpi(min_size=2)
@pytest.mark.level("unit")
@pytest.mark.parametrize("process_props", [True], indirect=True)
@pytest.mark.parametrize(
    "dim", list(parallel_helpers.SYNTHETIC_GLOBAL_SIZES), ids=lambda dim: dim.value
)
@pytest.mark.parametrize(
    "trailing_shape",
    [(), (_SYNTHETIC_NUM_LEVELS,), (_SYNTHETIC_NUM_LEVELS + 1,)],
    ids=["horizontal", "full_levels", "half_levels"],
)
def test_absmax_with_klev_single_multi_rank_with_random_values(
    process_props: decomp_defs.ProcessProperties,
    backend: gtx_typing.Backend | None,
    trailing_shape: tuple[int, ...],
    dim: gtx.Dimension,
) -> None:
    xp = data_alloc.import_array_ns(model_backends.get_allocator(backend))
    decomposition_info = parallel_helpers.synthetic_decomposition_info(process_props, xp)
    global_values = _synthetic_values(dim, trailing_shape)
    local_values = _local_values_with_nan_halos(global_values, decomposition_info, dim, xp)
    reductions = decomp_defs.create_reduction(process_props, decomposition_info)

    result = reductions.absmax_with_klev(local_values)
    single_rank_result = decomp_defs.SingleNodeReductions().absmax_with_klev(
        xp.asarray(global_values)
    )

    _assert_same_absmax_with_klev(result, single_rank_result, process_props.rank)


def _two_global_cell_indices(
    process_props: decomp_defs.ProcessProperties,
    decomposition_info: decomp_defs.DecompositionInfo,
    placement: str,
) -> tuple[int, int]:
    """
    Global indices of two cells, the same on every rank.
    """
    owned_by_rank = process_props.comm.allgather(
        data_alloc.as_numpy(
            decomposition_info.global_index(
                dims.CellDim, decomp_defs.DecompositionInfo.EntryType.OWNED
            )
        )
    )
    owning_ranks = [owned for owned in owned_by_rank if owned.shape[0] >= 2]
    if placement == "same_rank":
        return int(owning_ranks[0][0]), int(owning_ranks[0][1])
    if len(owning_ranks) < 2:
        pytest.skip("Needs two ranks with owned cells.")
    return int(owning_ranks[0][0]), int(owning_ranks[1][0])


@pytest.mark.mpi(min_size=2)
@pytest.mark.level("unit")
@pytest.mark.parametrize("process_props", [True], indirect=True)
@pytest.mark.parametrize("placement", ["same_rank", "different_ranks"])
@pytest.mark.parametrize(
    "points, expected",
    [
        pytest.param({(0, 3): -2.0, (1, 1): 1.0}, (-2.0, 3), id="max"),
        pytest.param({(0, 1): -2.0, (1, 4): 2.0}, (-2.0, 1), id="max_on_lowest_level"),
        pytest.param({(0, 2): -math.inf, (1, 2): math.inf}, (math.inf, 2), id="infinities"),
        pytest.param({(0, 2): math.nan, (1, 4): 2.0}, (math.nan, 2), id="nan"),
        pytest.param(
            {(0, 4): math.nan, (1, 2): -math.nan}, (math.nan, 2), id="nan_on_lowest_level"
        ),
    ],
)
def test_absmax_with_klev_with_prescribed_values(
    process_props: decomp_defs.ProcessProperties,
    backend: gtx_typing.Backend | None,
    placement: str,
    points: dict[tuple[int, int], float],
    expected: tuple[float, int],
) -> None:
    xp = data_alloc.import_array_ns(model_backends.get_allocator(backend))
    decomposition_info = parallel_helpers.synthetic_decomposition_info(process_props, xp)
    two_cell_indices = _two_global_cell_indices(process_props, decomposition_info, placement)
    global_values = np.zeros((parallel_helpers.SYNTHETIC_GLOBAL_SIZES[dims.CellDim], 6))
    for (which, level), value in points.items():
        global_values[two_cell_indices[which], level] = value
    local_values = _local_values_with_nan_halos(global_values, decomposition_info, dims.CellDim, xp)
    reductions = decomp_defs.create_reduction(process_props, decomposition_info)

    result = reductions.absmax_with_klev(local_values)
    single_rank_result = decomp_defs.SingleNodeReductions().absmax_with_klev(
        xp.asarray(global_values)
    )

    _assert_same_absmax_with_klev(result, expected, process_props.rank)
    _assert_same_absmax_with_klev(single_rank_result, expected, process_props.rank)


@pytest.mark.mpi(min_size=2)
@pytest.mark.level("unit")
@pytest.mark.parametrize("process_props", [True], indirect=True)
def test_absmax_with_klev_of_0d_arrays(
    process_props: decomp_defs.ProcessProperties,
    backend: gtx_typing.Backend | None,
) -> None:
    xp = data_alloc.import_array_ns(model_backends.get_allocator(backend))
    decomposition_info = parallel_helpers.synthetic_decomposition_info(process_props, xp)
    per_rank_values = [(-1.0) ** rank * (rank + 1.5) for rank in range(process_props.comm_size)]
    reductions = decomp_defs.create_reduction(process_props, decomposition_info)

    result = reductions.absmax_with_klev(xp.asarray(per_rank_values[process_props.rank]))
    single_rank_result = decomp_defs.SingleNodeReductions().absmax_with_klev(
        xp.asarray(per_rank_values)
    )

    _assert_same_absmax_with_klev(result, single_rank_result, process_props.rank)


@pytest.mark.mpi(min_size=2)
@pytest.mark.level("unit")
@pytest.mark.parametrize("process_props", [True], indirect=True)
@pytest.mark.parametrize(
    "trailing_shape, match",
    [
        ((0,), "absmax_with_klev requires a non-empty buffer"),
        ((2, 3), "requires a 0-d, 1-D or 2-D buffer, got 3 dimensions"),
    ],
    ids=["empty", "3d"],
)
def test_absmax_with_klev_raises_on_all_ranks(
    process_props: decomp_defs.ProcessProperties,
    trailing_shape: tuple[int, ...],
    match: str,
) -> None:
    decomposition_info = parallel_helpers.synthetic_decomposition_info(process_props)
    num_cells = decomposition_info.owner_mask(dims.CellDim).shape[0]
    reductions = decomp_defs.create_reduction(process_props, decomposition_info)

    with pytest.raises(ValueError, match=match):
        reductions.absmax_with_klev(np.zeros((num_cells, *trailing_shape)))
