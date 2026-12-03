# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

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
    monkeypatch.setattr(mpi_decomposition, "_halo_ranges_cache", {})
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
