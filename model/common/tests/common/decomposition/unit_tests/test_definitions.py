# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import math

import gt4py.next as gtx
import numpy as np
import pytest
from gt4py.next import common as gtx_common

from icon4py.model.common import dimension as dims, model_backends
from icon4py.model.common.decomposition import definitions
from icon4py.model.common.grid import simple
from icon4py.model.common.utils import data_allocation as data_alloc
from icon4py.model.testing import definitions as test_defs
from icon4py.model.testing.fixtures import (  # import fixtures form test_utils
    backend,
    data_provider,
    download_ser_data,
    experiment,
    grid_savepoint,
    icon_grid,
    process_props,
)

from ...grid import utils as grid_utils


@pytest.mark.parametrize("process_props", [False], indirect=True)
def test_create_single_node_runtime_without_mpi(process_props):  # fixture
    decomposition_info = definitions.DecompositionInfo()
    exchange = definitions.create_exchange(process_props, decomposition_info)

    assert isinstance(exchange, definitions.SingleNodeExchange)


def get_neighbor_tables_for_simple_grid() -> dict[str, data_alloc.NDArray]:
    grid = simple.simple_grid()
    neighbor_tables = {
        k: v.ndarray for k, v in grid.connectivities.items() if gtx_common.is_neighbor_table(v)
    }
    return neighbor_tables


offsets = [dims.E2C, dims.E2V, dims.C2E, dims.C2E2C, dims.V2C, dims.V2E, dims.C2V, dims.E2C2V]


@pytest.mark.parametrize("dim", dims.horizontal_dims())
def test_decomposition_info_single_node_empty_halo(dim: gtx.Dimension) -> None:
    manager = grid_utils.run_grid_manager(
        test_defs.Grids.MCH_CH_R04B09_DSL,
        keep_skip_values=True,
        backend=None,
        backend_allocator=model_backends.get_allocator(None),
    )

    decomposition_info = manager.decomposition_info
    for level in (
        definitions.DecompositionFlag.FIRST_HALO_LEVEL,
        definitions.DecompositionFlag.SECOND_HALO_LEVEL,
        definitions.DecompositionFlag.THIRD_HALO_LEVEL,
    ):
        assert decomposition_info.get_halo_size(dim, level) == 0
        assert np.count_nonzero(decomposition_info.halo_level_mask(dim, level)) == 0
    assert (
        decomposition_info.get_halo_size(dim, definitions.DecompositionFlag.OWNED)
        == manager.grid.size[dim]
    )


@pytest.mark.parametrize(
    "flag, expected",
    [
        (definitions.DecompositionFlag.OWNED, False),
        (definitions.DecompositionFlag.SECOND_HALO_LEVEL, True),
        (definitions.DecompositionFlag.THIRD_HALO_LEVEL, True),
        (definitions.DecompositionFlag.FIRST_HALO_LEVEL, True),
    ],
)
def test_decomposition_info_is_distributed(flag, expected) -> None:
    mesh = simple.simple_grid(allocator=None, num_levels=10)
    decomp = definitions.DecompositionInfo()
    decomp.set_dimension(
        dims.CellDim,
        np.arange(mesh.num_cells),
        np.arange(mesh.num_cells),
        np.full((mesh.num_cells,), flag),
    )
    assert decomp.is_distributed() == expected


def test_decomposition_info_as_host_returns_self_for_host_buffers() -> None:
    decomp = definitions.DecompositionInfo()
    decomp.set_dimension(
        dims.CellDim,
        np.asarray([2, 0, 1], dtype=np.int64),
        np.asarray([True, True, False]),
        np.where(
            [True, True, False],
            definitions.DecompositionFlag.OWNED.value,
            definitions.DecompositionFlag.FIRST_HALO_LEVEL.value,
        ),
    )
    assert decomp.as_host() is decomp


def test_decomposition_info_as_host_copies_device_buffers() -> None:
    cp = pytest.importorskip("cupy")
    decomp = definitions.DecompositionInfo()
    decomp.set_dimension(
        dims.CellDim,
        cp.asarray([2, 0, 1]),
        cp.asarray([True, True, False]),
        cp.full((3,), definitions.DecompositionFlag.OWNED.value),
    )
    host = decomp.as_host()
    assert host is not decomp
    for array in (
        host.global_index(dims.CellDim),
        host.owner_mask(dims.CellDim),
        host.halo_levels(dims.CellDim),
    ):
        assert isinstance(array, np.ndarray)


def _sum_on_emulated_ranks(values: data_alloc.NDArray, num_ranks: int) -> float:
    """Sum ``values`` as ``GlobalReductions`` does: one exact fixed-point total per rank, allreduced.

    Only the allreduce is emulated: it adds the totals of the other ranks to the one of rank 0.
    The MPI path itself is checked by ``test_global_reductions_single_vs_multi_rank``.
    """
    array_ns = data_alloc.array_namespace(values)
    chunks = array_ns.array_split(values, num_ranks)
    abs_max = float(array_ns.max(array_ns.abs(values)))
    shift = definitions.fixed_point_shift(abs_max)
    other_totals = sum(definitions.fixed_point_total(chunk, shift) for chunk in chunks[1:])
    return definitions.order_insensitive_sum(
        chunks[0], abs_max, allreduce=lambda total: total + other_totals
    )


@pytest.mark.parametrize("num_ranks", [1, 2, 3, 7])
def test_order_insensitive_sum_does_not_depend_on_the_decomposition(num_ranks: int) -> None:
    rng = np.random.default_rng(42)
    size = 100_003
    # magnitudes spread over many binades, both signs
    values = rng.lognormal(mean=0.0, sigma=4.0, size=size) * rng.choice([-1.0, 1.0], size=size)

    single_rank = definitions.SingleNodeReductions().sum(values)

    assert _sum_on_emulated_ranks(values, num_ranks) == single_rank
    # the only error is the truncation of every contribution below abs_max * 2**-60
    array_ns = data_alloc.array_namespace(values)
    abs_max = float(array_ns.max(array_ns.abs(values)))
    assert single_rank == pytest.approx(math.fsum(values), abs=size * abs_max * 2.0**-59)


def test_single_node_sum_and_mean() -> None:
    reductions = definitions.SingleNodeReductions()
    rng = np.random.default_rng(7)
    values = rng.random((37, 5)) - 0.25

    assert reductions.sum(values) == pytest.approx(math.fsum(values.ravel()), rel=1e-15)
    assert reductions.mean(values) == reductions.sum(values) / values.size
    assert reductions.sum(np.array([-2.5, 1.25, 4.0])) == 2.75
    assert reductions.sum(np.zeros(5)) == 0.0
    assert reductions.sum(np.array([1, 2, 3])) == 6


@pytest.mark.parametrize("non_finite", [np.nan, np.inf, -np.inf])
def test_single_node_sum_refuses_a_non_finite_value(non_finite: float) -> None:
    with pytest.raises(ValueError, match="requires finite contributions"):
        definitions.SingleNodeReductions().sum(np.array([1.0, non_finite]))


@pytest.mark.parametrize("name", ["min", "max", "sum", "mean"])
def test_single_node_reductions_require_a_non_empty_buffer(name: str) -> None:
    reduce = getattr(definitions.SingleNodeReductions(), name)
    with pytest.raises(ValueError, match=f"global_{name} requires a non-empty buffer"):
        reduce(np.array([]))


@pytest.mark.parametrize(
    "points, expected",
    [
        pytest.param({}, (0.0, 0), id="constant"),
        pytest.param({(4, 3): -2.0, (8, 1): 1.0}, (-2.0, 3), id="max"),
        pytest.param({(4, 1): -2.0, (8, 4): 2.0}, (-2.0, 1), id="max_on_lowest_level"),
        pytest.param({(4, 2): -math.inf, (8, 2): math.inf}, (math.inf, 2), id="infinities"),
        pytest.param({(4, 2): math.nan, (8, 1): 2.0}, (math.nan, 2), id="nan"),
        pytest.param(
            {(4, 2): math.nan, (8, 1): -math.nan}, (math.nan, 1), id="nan_on_lowest_level"
        ),
    ],
)
def test_single_node_absmax_with_klev(
    points: dict[tuple[int, int], float], expected: tuple[float, int]
) -> None:
    values = np.zeros((10, 6))
    for index, value in points.items():
        values[index] = value

    value, level = definitions.SingleNodeReductions().absmax_with_klev(values)

    expected_value, expected_level = expected
    assert value == expected_value or (math.isnan(value) and math.isnan(expected_value))
    assert level == expected_level


@pytest.mark.parametrize(
    "values, expected",
    [
        pytest.param(np.array([0.5, -1.5, 1.0]), (-1.5, 0), id="1d_max"),
        pytest.param(np.asarray(-2.5), (-2.5, 0), id="0d"),
    ],
)
def test_single_node_absmax_with_klev_for_1d_array_and_scalar(
    values: np.ndarray, expected: tuple[float, int]
) -> None:
    assert definitions.SingleNodeReductions().absmax_with_klev(values) == expected


@pytest.mark.parametrize(
    "values, match",
    [
        (np.zeros((3, 0)), "absmax_with_klev requires a non-empty buffer"),
        (np.zeros((3, 2, 2)), "requires a 0-d, 1-D or 2-D buffer, got 3 dimensions"),
    ],
    ids=["empty", "3d"],
)
def test_single_node_absmax_with_klev_raises(values: np.ndarray, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        definitions.SingleNodeReductions().absmax_with_klev(values)


def test_order_insensitive_sum_of_a_rank_without_owned_entries() -> None:
    values = np.array([-2.5, 1.25, 4.0])
    abs_max = 4.0
    total = definitions.fixed_point_total(values, definitions.fixed_point_shift(abs_max))
    nothing = np.array([])
    # the rank contributes an exact zero to the allreduce
    assert (
        definitions.order_insensitive_sum(nothing, abs_max, allreduce=lambda t: t + total) == 2.75
    )


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_sum_that_exceeds_the_largest_double_raises(sign: float) -> None:
    with pytest.raises(OverflowError, match="exceeds the largest double"):
        definitions.SingleNodeReductions().sum(sign * np.array([1e308, 1e308]))


def test_fixed_point_sum_refuses_a_buffer_that_could_overflow_int64() -> None:
    # a stride-0 view reaches the size without allocating 64 GiB; the check fires first
    too_many = np.broadcast_to(np.float64(1.0), (definitions.MAX_FIXED_POINT_ELEMENTS,))
    with pytest.raises(ValueError, match="Too many elements for the fixed-point sum"):
        definitions.order_insensitive_sum(too_many, abs_max=1.0)
