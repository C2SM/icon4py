# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import dataclasses
import functools
import gc
import inspect
import types
import weakref
from collections.abc import Callable

import numpy as np
import pytest
from gt4py import next as gtx

from icon4py.model.common import dimension as dims
from icon4py.model.common.decomposition import _mpi_profiling, definitions, mpi_decomposition
from icon4py.model.common.utils import data_allocation as data_alloc, profiling
from icon4py.model.testing.fixtures import recorded_ranges


class FakeHandle:
    def wait(self) -> None:
        pass

    def is_ready(self) -> bool:
        return True


@pytest.fixture
def markers_enabled(
    recorded_ranges: list[tuple[str, str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Markers are enabled and recorded in `recorded_ranges`, with no call site
    cached yet.
    """
    monkeypatch.setattr(profiling, "ENABLED", True)
    monkeypatch.setattr(_mpi_profiling, "_call_site_ranges_cache", {})
    # Lets `MultiNodeResult.finish()` wait on the fake handle, with or without GHEX.
    monkeypatch.setattr(mpi_decomposition, "ghex", types.SimpleNamespace(__config__={"gpu": False}))


@pytest.fixture
def runtime(markers_enabled: None) -> definitions.ExchangeRuntime:
    # Defined once markers are enabled, as the decorator checks them when it is applied.
    class FakeExchange(definitions.ExchangeRuntime):
        @_mpi_profiling.annotate_halo_start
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


@pytest.fixture
def gpu_array(
    recorded_ranges: list[tuple[str, str]], monkeypatch: pytest.MonkeyPatch
) -> Callable[[np.ndarray], np.ndarray]:
    """
    Makes NumPy arrays pass for CuPy arrays, whose device synchronizations are
    recorded among the ranges.
    """

    class GpuArray(np.ndarray):
        @property
        def device(self) -> types.SimpleNamespace:
            return types.SimpleNamespace(
                synchronize=lambda: recorded_ranges.append(("synchronize", "device"))
            )

    monkeypatch.setattr(data_alloc, "xp", types.SimpleNamespace(ndarray=GpuArray))
    return lambda array: array.view(GpuArray)


class Component:
    def run(self, runtime, output, z_fields) -> None:
        runtime.exchange(
            dims.EdgeDim,
            output.vn,
            z_fields.rho_at_edges_on_model_levels,
            stream=definitions.DEFAULT_STREAM,
        )


def test_exchange_is_recorded_in_three_consecutive_ranges(runtime, recorded_ranges):
    Component().run(runtime, fields("vn"), fields("rho_at_edges_on_model_levels"))

    sync = "halo.device_sync[Edge](vn, rho_at_edges_on_model_levels) Component.run"
    setup = "halo.setup_exchange[Edge](vn, rho_at_edges_on_model_levels) Component.run"
    exchange = "halo.exchange[Edge](vn, rho_at_edges_on_model_levels) Component.run"
    assert recorded_ranges == [
        ("push", sync),
        ("pop", sync),
        ("push", setup),
        ("pop", setup),
        ("push", exchange),
        ("pop", exchange),
    ]


def test_device_is_synchronized_before_the_exchange_starts(runtime, recorded_ranges, gpu_array):
    # swapped in afterwards, as GT4Py stores a plain NumPy array
    u = dataclasses.replace(
        gtx.as_field((dims.CellDim,), np.zeros(3)), _ndarray=gpu_array(np.zeros(3))
    )
    state = types.SimpleNamespace(u=u)
    result = runtime.start(dims.CellDim, state.u)
    result.finish()

    caller = test_device_is_synchronized_before_the_exchange_starts.__qualname__
    sync = f"halo.device_sync[Cell](u) {caller}"
    assert recorded_ranges[:4] == [
        ("push", sync),
        ("synchronize", "device"),
        ("pop", sync),
        ("push", f"halo.setup_exchange[Cell](u) {caller}"),
    ]


def test_deprecated_call_takes_dimension_as_keyword(runtime, recorded_ranges):
    u_vert, v_vert = np.zeros(3), np.zeros(3)
    runtime(u_vert, v_vert, dim=dims.VertexDim, full_exchange=True)

    caller = test_deprecated_call_takes_dimension_as_keyword.__qualname__
    assert pushed(recorded_ranges) == [
        f"halo.device_sync[Vertex](u_vert, v_vert) {caller}",
        f"halo.setup_exchange[Vertex](u_vert, v_vert) {caller}",
        f"halo.exchange[Vertex](u_vert, v_vert) {caller}",
    ]


def test_exchange_range_covers_finish(runtime, recorded_ranges):
    state = fields("u", "v")
    result = runtime.start(dims.CellDim, state.u, state.v)

    caller = test_exchange_range_covers_finish.__qualname__
    sync = f"halo.device_sync[Cell](u, v) {caller}"
    setup = f"halo.setup_exchange[Cell](u, v) {caller}"
    exchange = f"halo.exchange[Cell](u, v) {caller}"
    assert recorded_ranges == [
        ("push", sync),
        ("pop", sync),
        ("push", setup),
        ("pop", setup),
    ]

    definitions.create_halo_exchange_wait(definitions.SingleNodeExchange())(result)

    assert recorded_ranges[4:] == [("push", exchange), ("pop", exchange)]


def test_exchange_never_finished_leaves_the_ranges_nested(runtime, recorded_ranges):
    state = fields("u")
    with pytest.raises(RuntimeError, match="before finish"), profiling.annotate(name="run"):
        runtime.start(dims.CellDim, state.u)
        raise RuntimeError("compute failed before finish")

    open_ranges = []
    for event, name in recorded_ranges:
        if event == "push":
            open_ranges.append(name)
        else:
            assert open_ranges.pop() == name
    assert open_ranges == []


def test_starred_and_sliced_fields_are_named_as_written(runtime, recorded_ranges):
    written_cells = [np.zeros(3), np.zeros(3)]
    zdiff_gradp = np.zeros((3, 2, 4))
    runtime.exchange(dims.CellDim, *written_cells)
    runtime.exchange(dims.EdgeDim, zdiff_gradp[:, 0, :], stream=definitions.BLOCK)

    caller = test_starred_and_sliced_fields_are_named_as_written.__qualname__
    assert pushed(recorded_ranges)[2::3] == [
        f"halo.exchange[Cell](*written_cells) {caller}",
        f"halo.exchange[Edge](zdiff_gradp[:, 0, :]) {caller}",
    ]


def test_ranges_fall_back_to_field_count_without_source(runtime, recorded_ranges, monkeypatch):
    monkeypatch.setattr(
        _mpi_profiling, "linecache", types.SimpleNamespace(getlines=lambda filename: [])
    )
    state = fields("u", "v")
    runtime.exchange(dims.CellDim, state.u, state.v)

    caller = test_ranges_fall_back_to_field_count_without_source.__qualname__
    assert pushed(recorded_ranges) == [
        f"halo.device_sync[Cell](2 fields) {caller}",
        f"halo.setup_exchange[Cell](2 fields) {caller}",
        f"halo.exchange[Cell](2 fields) {caller}",
    ]


def test_fields_passed_through_a_partial_are_counted(runtime, recorded_ranges):
    state = fields("u", "v")
    exchange_cells = functools.partial(runtime.exchange, dims.CellDim)
    exchange_cells(state.u, state.v)

    caller = test_fields_passed_through_a_partial_are_counted.__qualname__
    assert pushed(recorded_ranges)[2] == f"halo.exchange[Cell](2 fields) {caller}"


def test_fields_of_a_call_with_unpacked_keywords_are_counted(runtime, recorded_ranges):
    state = fields("u", "v")
    options = {"dim": dims.VertexDim, "full_exchange": True}
    runtime(state.u, state.v, **options)

    caller = test_fields_of_a_call_with_unpacked_keywords_are_counted.__qualname__
    assert pushed(recorded_ranges)[2] == f"halo.exchange[Vertex](2 fields) {caller}"


def test_cached_ranges_keep_no_caller_alive(runtime):
    namespace: dict = {"dims": dims}
    exec("def exchange_u(runtime, u):\n    runtime.exchange(dims.CellDim, u)\n", namespace)
    code = weakref.ref(namespace["exchange_u"].__code__)
    namespace["exchange_u"](runtime, np.zeros(3))
    namespace.clear()
    gc.collect()

    assert _mpi_profiling._call_site_ranges_cache
    assert code() is None


def test_start_is_unchanged_when_disabled(monkeypatch):
    monkeypatch.setattr(profiling, "ENABLED", False)

    def start(self, dim, *fields, stream=definitions.DEFAULT_STREAM):
        return mpi_decomposition.MultiNodeResult(FakeHandle(), [])

    assert _mpi_profiling.annotate_halo_start(start) is start


class SingleRankComm:
    """A one-rank communicator, on which a reduction gives the local value."""

    def Allreduce(self, sendbuf: np.ndarray, recvbuf: np.ndarray, op: object) -> None:
        recvbuf[...] = sendbuf

    def allreduce(self, sendobj: int, op: object) -> int:
        return sendobj

    def allgather(self, sendobj: object) -> list[object]:
        return [sendobj]


@pytest.fixture
def reductions(
    markers_enabled: None, monkeypatch: pytest.MonkeyPatch
) -> mpi_decomposition.GlobalReductions:
    """
    Global reductions on a single rank, over 4 owned cells, 5 owned edges and 3
    vertices owned elsewhere.
    """
    # The reductions only pass the MPI operations on, with or without MPI.
    monkeypatch.setattr(
        mpi_decomposition,
        "mpi4py",
        types.SimpleNamespace(MPI=types.SimpleNamespace(MIN="min", MAX="max", SUM="sum")),
    )

    # Defined once markers are enabled, as the decorator checks them when it is applied.
    class ProfiledReductions(mpi_decomposition.GlobalReductions):
        min = _mpi_profiling.annotate_reduction(
            inspect.unwrap(mpi_decomposition.GlobalReductions.min)
        )
        max = _mpi_profiling.annotate_reduction(
            inspect.unwrap(mpi_decomposition.GlobalReductions.max)
        )
        sum = _mpi_profiling.annotate_reduction(
            inspect.unwrap(mpi_decomposition.GlobalReductions.sum)
        )
        mean = _mpi_profiling.annotate_reduction(
            inspect.unwrap(mpi_decomposition.GlobalReductions.mean)
        )

    decomposition_info = definitions.DecompositionInfo()
    for dim, size, owned in (
        (dims.CellDim, 4, True),
        (dims.EdgeDim, 5, True),
        (dims.VertexDim, 3, False),
    ):
        decomposition_info.set_dimension(dim, np.arange(size), np.full(size, owned), None)
    return ProfiledReductions(
        types.SimpleNamespace(comm=SingleRankComm(), comm_size=1), decomposition_info
    )


@pytest.mark.parametrize(
    "operation, expected", [("min", 0.0), ("max", 3.0), ("sum", 6.0), ("mean", 1.5)]
)
def test_reduction_is_recorded_in_two_consecutive_ranges(
    reductions, recorded_ranges, operation, expected
):
    cell_values = np.arange(4.0)
    assert getattr(reductions, operation)(cell_values) == expected

    caller = test_reduction_is_recorded_in_two_consecutive_ranges.__qualname__
    sync = f"reduction.device_sync(cell_values) {caller}"
    reduction = f"reduction.{operation}(cell_values) {caller}"
    assert recorded_ranges == [
        ("push", sync),
        ("pop", sync),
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
        f"reduction.device_sync(max_vertical_cfl) {caller}",
        f"reduction.max(max_vertical_cfl) {caller}",
    ]


def test_reduction_ranges_fall_back_to_buffer_without_source(
    reductions, recorded_ranges, monkeypatch
):
    monkeypatch.setattr(
        _mpi_profiling, "linecache", types.SimpleNamespace(getlines=lambda filename: [])
    )
    reductions.sum(np.arange(4.0))

    caller = test_reduction_ranges_fall_back_to_buffer_without_source.__qualname__
    assert pushed(recorded_ranges) == [
        f"reduction.device_sync(buffer) {caller}",
        f"reduction.sum(buffer) {caller}",
    ]


def test_buffer_passed_as_keyword_is_named(reductions, recorded_ranges):
    cell_values = np.arange(4.0)
    reductions.min(buffer=cell_values)

    caller = test_buffer_passed_as_keyword_is_named.__qualname__
    assert pushed(recorded_ranges)[1] == f"reduction.min(cell_values) {caller}"


def test_buffer_passed_through_unpacked_arguments_is_not_named(reductions, recorded_ranges):
    arguments = (np.arange(4.0),)
    reductions.sum(*arguments)

    caller = test_buffer_passed_through_unpacked_arguments_is_not_named.__qualname__
    assert pushed(recorded_ranges)[1] == f"reduction.sum(buffer) {caller}"


def test_device_is_synchronized_before_the_reduction(reductions, recorded_ranges, gpu_array):
    cell_values = gpu_array(np.arange(4.0))
    reductions.max(cell_values)

    caller = test_device_is_synchronized_before_the_reduction.__qualname__
    sync = f"reduction.device_sync(cell_values) {caller}"
    assert recorded_ranges[:4] == [
        ("push", sync),
        ("synchronize", "device"),
        ("pop", sync),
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

    assert _mpi_profiling.annotate_reduction(reduction) is reduction
