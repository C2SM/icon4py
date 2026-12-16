# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import functools
import importlib
import inspect

import pytest

from icon4py.model.common.utils import profiling
from icon4py.model.testing.fixtures import recorded_ranges


def test_annotate_records_range_when_enabled(monkeypatch, recorded_ranges):
    monkeypatch.setattr(profiling, "ENABLED", True)

    with profiling.annotate(name="outer"), profiling.annotate(name="inner"):
        pass

    assert recorded_ranges == [
        ("push", "outer"),
        ("push", "inner"),
        ("pop", "inner"),
        ("pop", "outer"),
    ]


def test_annotate_is_no_op_when_disabled(monkeypatch, recorded_ranges):
    monkeypatch.setattr(profiling, "ENABLED", False)

    with profiling.annotate(name="ignored"):
        pass

    assert recorded_ranges == []


@pytest.mark.parametrize("enabled", [True, False])
def test_annotate_requires_name_as_context_manager(monkeypatch, recorded_ranges, enabled):
    monkeypatch.setattr(profiling, "ENABLED", enabled)

    with pytest.raises(ValueError, match="needs a name"), profiling.annotate():
        pass


@pytest.mark.parametrize("enabled", [True, False])
def test_name_passed_positionally_is_rejected(monkeypatch, enabled):
    monkeypatch.setattr(profiling, "ENABLED", enabled)

    with pytest.raises(TypeError, match=r"profiling\.annotate\(name=\.\.\.\)"):
        profiling.annotate("compute")  # type: ignore[call-overload]


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("descriptor", [staticmethod, classmethod])
def test_decorator_above_staticmethod_or_classmethod_is_rejected(monkeypatch, enabled, descriptor):
    monkeypatch.setattr(profiling, "ENABLED", enabled)

    with pytest.raises(TypeError, match=f"goes below '@{descriptor.__name__}'"):

        class Holder:
            @profiling.annotate
            @descriptor
            def compute(*args: object) -> None:
                pass


def test_decorator_below_staticmethod_and_classmethod(monkeypatch, recorded_ranges):
    monkeypatch.setattr(profiling, "ENABLED", True)

    class Holder:
        @staticmethod
        @profiling.annotate(name="static")
        def double(value: int) -> int:
            return 2 * value

        @classmethod
        @profiling.annotate(name="class")
        def name(cls) -> str:
            return cls.__name__

    assert Holder().double(2) == 4
    assert Holder().name() == "Holder"
    assert recorded_ranges == [
        ("push", "static"),
        ("pop", "static"),
        ("push", "class"),
        ("pop", "class"),
    ]


def test_decorator_names_range_after_qualname(monkeypatch, recorded_ranges):
    monkeypatch.setattr(profiling, "ENABLED", True)

    @profiling.annotate
    def compute() -> None:
        pass

    compute()
    compute()

    name = "test_decorator_names_range_after_qualname.<locals>.compute"
    assert recorded_ranges == [("push", name), ("pop", name)] * 2


def test_decorator_with_parentheses_names_range_after_qualname(monkeypatch, recorded_ranges):
    monkeypatch.setattr(profiling, "ENABLED", True)

    @profiling.annotate()
    def compute() -> None:
        pass

    compute()

    name = "test_decorator_with_parentheses_names_range_after_qualname.<locals>.compute"
    assert recorded_ranges == [("push", name), ("pop", name)]


def test_decorator_uses_explicit_name(monkeypatch, recorded_ranges):
    monkeypatch.setattr(profiling, "ENABLED", True)

    @profiling.annotate(name="custom")
    def compute() -> None:
        pass

    compute()

    assert recorded_ranges == [("push", "custom"), ("pop", "custom")]


def test_decorator_returns_function_unchanged_when_disabled(monkeypatch):
    monkeypatch.setattr(profiling, "ENABLED", False)

    def compute() -> None:
        pass

    assert profiling.annotate(compute) is compute
    assert profiling.annotate()(compute) is compute


def test_decorator_preserves_arguments_result_and_signature(monkeypatch, recorded_ranges):
    monkeypatch.setattr(profiling, "ENABLED", True)

    def scale(value: float, *, factor: float = 2.0) -> float:
        return value * factor

    annotated = profiling.annotate(scale)

    assert annotated is not scale
    assert annotated(3.0, factor=4.0) == 12.0
    assert inspect.signature(annotated) == inspect.signature(scale)


def test_decorator_keeps_singledispatch_register(monkeypatch, recorded_ranges):
    monkeypatch.setattr(profiling, "ENABLED", True)

    @profiling.annotate(name="describe")
    @functools.singledispatch
    def describe(value: object) -> str:
        return "object"

    @describe.register(int)
    def _(value: int) -> str:
        return "int"

    assert describe(1) == "int"
    assert describe("text") == "object"
    assert recorded_ranges == [("push", "describe"), ("pop", "describe")] * 2


def test_marker_support_check_raises_without_nvtx_or_roctx(monkeypatch):
    def time_range(name: str) -> None:
        raise RuntimeError("nvtx is not installed")

    monkeypatch.setattr(profiling.gpu_profiler, "time_range", time_range)

    with pytest.raises(RuntimeError, match="enabled by 'ICON4PY_PROFILE_MARKERS'"):
        profiling._check_marker_support()


def test_marker_support_check_passes_when_ranges_can_be_recorded(recorded_ranges):
    profiling._check_marker_support()

    assert recorded_ranges == []


def test_communication_sync_on_start_is_enabled_by_default():
    assert profiling.COMMUNICATION_SYNC_ON_START is True


def test_communication_sync_on_start_is_read_from_the_environment(monkeypatch):
    monkeypatch.setenv("ICON4PY_PROFILE_MARKERS", "0")
    monkeypatch.setenv("ICON4PY_PROFILE_MARKERS_COMMUNICATION_SYNC_ON_START", "0")
    try:
        assert importlib.reload(profiling).COMMUNICATION_SYNC_ON_START is False
    finally:
        monkeypatch.undo()
        importlib.reload(profiling)


def test_invalid_communication_sync_on_start_raises(monkeypatch):
    monkeypatch.setenv("ICON4PY_PROFILE_MARKERS", "0")
    monkeypatch.setenv("ICON4PY_PROFILE_MARKERS_COMMUNICATION_SYNC_ON_START", "maybe")
    try:
        with pytest.raises(ValueError, match="ICON4PY_PROFILE_MARKERS_COMMUNICATION_SYNC_ON_START"):
            importlib.reload(profiling)
    finally:
        monkeypatch.undo()
        importlib.reload(profiling)
