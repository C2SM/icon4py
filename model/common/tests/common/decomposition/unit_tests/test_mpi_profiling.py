# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import inspect
import types

import numpy as np
import pytest

from icon4py.model.common import dimension as dims
from icon4py.model.common.decomposition import definitions, mpi_decomposition
from icon4py.model.common.utils import profiling


class FakeHandle:
    def wait(self) -> None:
        pass

    def is_ready(self) -> bool:
        return True


@pytest.fixture
def recorded_ranges(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    """The profiler ranges pushed and popped, as `("push", name)` and `("pop", name)`."""
    ranges: list[tuple[str, str]] = []

    class FakeTimeRange:
        def __init__(self, name: str) -> None:
            self.name = name

        def __enter__(self) -> None:
            ranges.append(("push", self.name))

        def __exit__(self, *exc_info: object) -> None:
            ranges.append(("pop", self.name))

    monkeypatch.setattr(profiling, "ENABLED", True)
    monkeypatch.setattr(profiling.gpu_profiler, "time_range", FakeTimeRange)
    monkeypatch.setattr(mpi_decomposition, "_call_site_ranges_cache", {})
    # Lets `MultiNodeResult.finish()` wait on the fake handle, with or without GHEX.
    monkeypatch.setattr(mpi_decomposition, "ghex", types.SimpleNamespace(__config__={"gpu": False}))
    return ranges


@pytest.fixture
def runtime(recorded_ranges: list[tuple[str, str]]) -> definitions.ExchangeRuntime:
    # Defined once markers are enabled, as the decorator checks them when it is applied.
    class FakeExchange(definitions.ExchangeRuntime):
        @mpi_decomposition._annotate_halo_start
        def start(
            self,
            dim: object,
            *fields: object,
            stream: object = definitions.DEFAULT_STREAM,
        ) -> mpi_decomposition.MultiNodeResult:
            return mpi_decomposition.MultiNodeResult(FakeHandle(), [])

        def get_size(self) -> int:
            return 2

        def my_rank(self) -> int:
            return 0

    return FakeExchange()


def fields(*names: str) -> types.SimpleNamespace:
    return types.SimpleNamespace(**{name: np.zeros(3) for name in names})


def pushed(ranges: list[tuple[str, str]]) -> list[str]:
    return [name for event, name in ranges if event == "push"]


class Component:
    def run(self, runtime, output, z_fields) -> None:
        runtime.exchange(
            dims.EdgeDim,
            output.vn,
            z_fields.rho_at_edges_on_model_levels,
            stream=definitions.DEFAULT_STREAM,
        )


def test_exchange_is_recorded_in_two_consecutive_ranges(runtime, recorded_ranges):
    Component().run(runtime, fields("vn"), fields("rho_at_edges_on_model_levels"))

    waiting = (
        "halo.waiting_for_exchange_start[Edge](vn, rho_at_edges_on_model_levels) Component.run"
    )
    exchange = "halo.exchange[Edge](vn, rho_at_edges_on_model_levels) Component.run"
    assert recorded_ranges == [
        ("push", waiting),
        ("pop", waiting),
        ("push", exchange),
        ("pop", exchange),
    ]


def test_deprecated_call_takes_dimension_as_keyword(runtime, recorded_ranges):
    u_vert, v_vert = np.zeros(3), np.zeros(3)
    runtime(u_vert, v_vert, dim=dims.VertexDim, full_exchange=True)

    caller = test_deprecated_call_takes_dimension_as_keyword.__qualname__
    assert pushed(recorded_ranges) == [
        f"halo.waiting_for_exchange_start[Vertex](u_vert, v_vert) {caller}",
        f"halo.exchange[Vertex](u_vert, v_vert) {caller}",
    ]


def test_exchange_range_stays_open_until_finish(runtime, recorded_ranges):
    state = fields("u", "v")
    result = runtime.start(dims.CellDim, state.u, state.v)

    caller = test_exchange_range_stays_open_until_finish.__qualname__
    waiting = f"halo.waiting_for_exchange_start[Cell](u, v) {caller}"
    exchange = f"halo.exchange[Cell](u, v) {caller}"
    assert recorded_ranges == [("push", waiting), ("pop", waiting), ("push", exchange)]

    definitions.create_halo_exchange_wait(definitions.SingleNodeExchange())(result)

    assert isinstance(result, mpi_decomposition.MultiNodeResult)
    assert recorded_ranges[3:] == [("pop", exchange)]


def test_finishing_twice_closes_exchange_range_once(runtime, recorded_ranges):
    state = fields("u")
    result = runtime.start(dims.CellDim, state.u)
    result.finish()
    result.finish()

    assert [event for event, _ in recorded_ranges] == ["push", "pop", "push", "pop"]


def test_starred_and_sliced_fields_are_named_as_written(runtime, recorded_ranges):
    written_cells = [np.zeros(3), np.zeros(3)]
    zdiff_gradp = np.zeros((3, 2, 4))
    runtime.exchange(dims.CellDim, *written_cells)
    runtime.exchange(dims.EdgeDim, zdiff_gradp[:, 0, :], stream=definitions.BLOCK)

    caller = test_starred_and_sliced_fields_are_named_as_written.__qualname__
    assert pushed(recorded_ranges)[1::2] == [
        f"halo.exchange[Cell](*written_cells) {caller}",
        f"halo.exchange[Edge](zdiff_gradp[:, 0, :]) {caller}",
    ]


def test_ranges_fall_back_to_field_count_without_source(runtime, recorded_ranges, monkeypatch):
    monkeypatch.setattr(
        mpi_decomposition, "linecache", types.SimpleNamespace(getlines=lambda filename: [])
    )
    state = fields("u", "v")
    runtime.exchange(dims.CellDim, state.u, state.v)

    caller = test_ranges_fall_back_to_field_count_without_source.__qualname__
    assert pushed(recorded_ranges) == [
        f"halo.waiting_for_exchange_start[Cell](2 fields) {caller}",
        f"halo.exchange[Cell](2 fields) {caller}",
    ]


def test_start_is_unchanged_when_disabled(monkeypatch):
    monkeypatch.setattr(profiling, "ENABLED", False)

    def start(self, dim, *fields, stream=definitions.DEFAULT_STREAM):
        return mpi_decomposition.MultiNodeResult(FakeHandle(), [])

    assert mpi_decomposition._annotate_halo_start(start) is start


class SingleRankComm:
    """A communicator of a single rank, on which every reduction gives the local value."""

    def Allreduce(self, sendbuf: np.ndarray, recvbuf: np.ndarray, op: object) -> None:
        recvbuf[...] = sendbuf

    def allreduce(self, sendobj: int, op: object) -> int:
        return sendobj


@pytest.fixture
def reductions(
    recorded_ranges: list[tuple[str, str]], monkeypatch: pytest.MonkeyPatch
) -> mpi_decomposition.GlobalReductions:
    """Global reductions on a single rank, over 4 owned cells, 5 owned edges and 3 vertices owned elsewhere."""
    # The reductions only pass the MPI operations on, with or without MPI.
    monkeypatch.setattr(
        mpi_decomposition,
        "mpi4py",
        types.SimpleNamespace(MPI=types.SimpleNamespace(MIN="min", MAX="max", SUM="sum")),
    )

    # Defined once markers are enabled, as the decorator checks them when it is applied.
    class ProfiledReductions(mpi_decomposition.GlobalReductions):
        min = mpi_decomposition._annotate_reduction(
            inspect.unwrap(mpi_decomposition.GlobalReductions.min)
        )
        max = mpi_decomposition._annotate_reduction(
            inspect.unwrap(mpi_decomposition.GlobalReductions.max)
        )
        sum = mpi_decomposition._annotate_reduction(
            inspect.unwrap(mpi_decomposition.GlobalReductions.sum)
        )
        mean = mpi_decomposition._annotate_reduction(
            inspect.unwrap(mpi_decomposition.GlobalReductions.mean)
        )

    decomposition_info = definitions.DecompositionInfo()
    for dim, size, owned in (
        (dims.CellDim, 4, True),
        (dims.EdgeDim, 5, True),
        (dims.VertexDim, 3, False),
    ):
        decomposition_info.set_dimension(dim, np.arange(size), np.full(size, owned), None)
    return ProfiledReductions(types.SimpleNamespace(comm=SingleRankComm()), decomposition_info)


@pytest.mark.parametrize(
    "operation, expected", [("min", 0.0), ("max", 3.0), ("sum", 6.0), ("mean", 1.5)]
)
def test_reduction_is_recorded_in_two_consecutive_ranges(
    reductions, recorded_ranges, operation, expected
):
    cell_values = np.arange(4.0)
    assert getattr(reductions, operation)(cell_values) == expected

    caller = test_reduction_is_recorded_in_two_consecutive_ranges.__qualname__
    waiting = f"reduction.waiting_for_{operation}_start(cell_values) {caller}"
    reduction = f"reduction.{operation}(cell_values) {caller}"
    assert recorded_ranges == [
        ("push", waiting),
        ("pop", waiting),
        ("push", reduction),
        ("pop", reduction),
    ]


def test_buffer_is_named_through_the_wrappers_of_a_0d_field(reductions, recorded_ranges):
    xp = np
    diagnostics = types.SimpleNamespace(
        max_vertical_cfl=types.SimpleNamespace(ndarray=np.asarray(0.5))
    )
    assert reductions.max(xp.asarray(diagnostics.max_vertical_cfl.ndarray[()], dtype=float)) == 0.5

    caller = test_buffer_is_named_through_the_wrappers_of_a_0d_field.__qualname__
    assert pushed(recorded_ranges) == [
        f"reduction.waiting_for_max_start(max_vertical_cfl) {caller}",
        f"reduction.max(max_vertical_cfl) {caller}",
    ]


def test_reduction_ranges_fall_back_to_buffer_without_source(
    reductions, recorded_ranges, monkeypatch
):
    monkeypatch.setattr(
        mpi_decomposition, "linecache", types.SimpleNamespace(getlines=lambda filename: [])
    )
    reductions.sum(np.arange(4.0))

    caller = test_reduction_ranges_fall_back_to_buffer_without_source.__qualname__
    assert pushed(recorded_ranges) == [
        f"reduction.waiting_for_sum_start(buffer) {caller}",
        f"reduction.sum(buffer) {caller}",
    ]


def test_waiting_range_synchronizes_the_device(reductions, recorded_ranges, monkeypatch):
    class NumPyWithDeviceSynchronize:
        """NumPy, recording the device synchronizations of CuPy among the ranges."""

        cuda = types.SimpleNamespace(
            runtime=types.SimpleNamespace(
                deviceSynchronize=lambda: recorded_ranges.append(("synchronize", "device"))
            )
        )

        def __getattr__(self, name: str) -> object:
            return getattr(np, name)

    monkeypatch.setattr(
        mpi_decomposition.data_alloc,
        "array_namespace",
        lambda array: NumPyWithDeviceSynchronize(),
    )
    cell_values = np.arange(4.0)
    reductions.max(cell_values)

    caller = test_waiting_range_synchronizes_the_device.__qualname__
    waiting = f"reduction.waiting_for_max_start(cell_values) {caller}"
    assert recorded_ranges[:4] == [
        ("push", waiting),
        ("synchronize", "device"),
        ("pop", waiting),
        ("push", f"reduction.max(cell_values) {caller}"),
    ]


def test_reduction_ranges_are_closed_when_it_raises(reductions, recorded_ranges):
    vertex_values = np.zeros(3)
    with pytest.raises(ValueError, match="requires a non-empty buffer"):
        reductions.max(vertex_values)

    assert [event for event, _ in recorded_ranges] == ["push", "pop", "push", "pop"]


def test_reduction_is_unchanged_when_disabled(monkeypatch):
    monkeypatch.setattr(profiling, "ENABLED", False)
    reduction = inspect.unwrap(mpi_decomposition.GlobalReductions.max)

    assert mpi_decomposition._annotate_reduction(reduction) is reduction
