# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from typing import Annotated, Any

import numpy as np
import pytest

from icon4py.tools import py2fgen
from icon4py.tools.py2fgen import _export


def test_from_annotated():
    testee = Annotated[int, py2fgen.ScalarParamDescriptor(dtype=py2fgen.INT32)]

    result = _export._from_annotated(testee)

    assert isinstance(result, py2fgen.ScalarParamDescriptor)
    assert result.dtype == py2fgen.INT32


@pytest.mark.parametrize(
    "testee, expected",
    [
        (float, py2fgen.ScalarParamDescriptor(dtype=py2fgen.FLOAT32)),
        (np.float32, py2fgen.ScalarParamDescriptor(dtype=py2fgen.FLOAT32)),
        (int, ValueError),  # no descriptor deducible
        (
            Annotated[int, py2fgen.ScalarParamDescriptor(dtype=py2fgen.INT32)],
            py2fgen.ScalarParamDescriptor(dtype=py2fgen.INT32),
        ),
        (
            Annotated[int, py2fgen.ScalarParamDescriptor(dtype=py2fgen.INT32), str],
            py2fgen.ScalarParamDescriptor(dtype=py2fgen.INT32),
        ),
    ],
)
def test_get_param_descriptor_from_annotation(testee, expected):
    def float_param_descriptor_hook(annotation: Any):
        if annotation in (float, np.float32):
            return py2fgen.ScalarParamDescriptor(dtype=py2fgen.FLOAT32)
        return None

    if isinstance(expected, type) and issubclass(expected, Exception):
        with pytest.raises(expected):
            _export.param_descriptor_from_annotation(
                testee, annotation_descriptor_hook=float_param_descriptor_hook
            )
    else:
        result = _export.param_descriptor_from_annotation(
            testee, annotation_descriptor_hook=float_param_descriptor_hook
        )
        assert result == expected


_INT32_SCALAR = py2fgen.ScalarParamDescriptor(dtype=py2fgen.INT32)


class _RecordingMapping(py2fgen.WritebackMapping):
    """Doubles its input and records the mapping and the writeback."""

    def __init__(self, events: list) -> None:
        self.events = events

    def __call__(self, value: Any, *, ffi: Any) -> Any:
        self.events.append(("map", value))
        return 2 * value

    def writeback(self, value: Any, mapped: Any, *, ffi: Any) -> None:
        self.events.append(("writeback", value, mapped))


def _recording_mapping_hook(events: list):
    return lambda _, __: _RecordingMapping(events)


def test_a_plain_mapping_function_is_not_written_back():
    @py2fgen.export(
        param_descriptors={"a": _INT32_SCALAR},
        annotation_mapping_hook=lambda _, __: lambda value, *, ffi: value,
    )
    def fun(a: int):
        pass

    assert not fun._writeback


def test_writeback_runs_after_the_function_with_raw_and_mapped_values():
    events = []

    @py2fgen.export(
        param_descriptors={"a": _INT32_SCALAR},
        annotation_mapping_hook=_recording_mapping_hook(events),
    )
    def fun(a: int):
        events.append(("call", a))

    fun(ffi=None, perf_counters=None, a=3)

    assert events == [("map", 3), ("call", 6), ("writeback", 3, 6)]


def test_writeback_does_not_run_when_the_function_raises():
    events = []

    @py2fgen.export(
        param_descriptors={"a": _INT32_SCALAR},
        annotation_mapping_hook=_recording_mapping_hook(events),
    )
    def fun(a: int):
        raise RuntimeError("granule failed")

    with pytest.raises(RuntimeError, match="granule failed"):
        fun(ffi=None, perf_counters=None, a=3)

    assert [e[0] for e in events] == ["map"]


def _recording_call_hooks(events: list) -> py2fgen.CallHooks:
    return py2fgen.CallHooks(
        after_convert=lambda: events.append(("after_convert",)),
        before_writeback=lambda: events.append(("before_writeback",)),
        after_writeback=lambda: events.append(("after_writeback",)),
    )


def test_call_hooks_run_once_per_call_around_the_mappers():
    events = []

    @py2fgen.export(
        param_descriptors={"a": _INT32_SCALAR, "b": _INT32_SCALAR},
        annotation_mapping_hook=_recording_mapping_hook(events),
        call_hooks=_recording_call_hooks(events),
    )
    def fun(a: int, b: int):
        events.append(("call", a, b))

    fun(ffi=None, perf_counters=None, a=3, b=4)

    assert events == [
        ("map", 3),
        ("map", 4),
        ("after_convert",),
        ("call", 6, 8),
        ("before_writeback",),
        ("writeback", 3, 6),
        ("writeback", 4, 8),
        ("after_writeback",),
    ]


def test_writeback_hooks_do_not_run_when_the_function_raises():
    events = []

    @py2fgen.export(
        param_descriptors={"a": _INT32_SCALAR},
        annotation_mapping_hook=_recording_mapping_hook(events),
        call_hooks=_recording_call_hooks(events),
    )
    def fun(a: int):
        raise RuntimeError("granule failed")

    with pytest.raises(RuntimeError, match="granule failed"):
        fun(ffi=None, perf_counters=None, a=3)

    assert [e[0] for e in events] == ["map", "after_convert"]


def test_conversion_error_names_the_argument():
    def failing_hook(_: Any, __: py2fgen.ParamDescriptor):
        def mapper(value, *, ffi):
            raise ValueError("cannot convert")

        return mapper

    @py2fgen.export(param_descriptors={"a": _INT32_SCALAR}, annotation_mapping_hook=failing_hook)
    def fun(a: int):
        pass

    with pytest.raises(ValueError, match="cannot convert") as excinfo:
        fun(ffi=None, perf_counters=None, a=3)

    assert "while converting argument 'a' of 'fun'" in excinfo.value.__notes__


def test_writeback_error_names_the_argument():
    class FailingWriteback(_RecordingMapping):
        def writeback(self, value: Any, mapped: Any, *, ffi: Any) -> None:
            raise ValueError("cannot write back")

    @py2fgen.export(
        param_descriptors={"a": _INT32_SCALAR},
        annotation_mapping_hook=lambda _, __: FailingWriteback([]),
    )
    def fun(a: int):
        pass

    with pytest.raises(ValueError, match="cannot write back") as excinfo:
        fun(ffi=None, perf_counters=None, a=3)

    assert "while writing back argument 'a' of 'fun'" in excinfo.value.__notes__
