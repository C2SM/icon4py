# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import abc

import numpy as np
import pytest

from icon4py.model.common import component, field, state
from icon4py.model.common.utils import profiling
from icon4py.model.testing.fixtures import recorded_ranges

from tests.common.unit_tests.utils import Pressure, Salt


class Halve(component.Component["Halve.Input", "Halve.Output"]):
    class Input(state.State):
        pressure: field.Field[Pressure]

    class Output(state.State):
        pressure: field.Field[Pressure]

    def run(self, input: Input, output: Output) -> Output:
        np.asarray(output.pressure.ndarray)[...] = 0.5 * np.asarray(input.pressure.ndarray)
        return output


class Double:
    """A component in structure only: it does not inherit from `component.Component`."""

    Input = Halve.Input
    Output = Halve.Output

    def run(self, input: Halve.Input, output: Halve.Output) -> Halve.Output:
        np.asarray(output.pressure.ndarray)[...] = 2.0 * np.asarray(input.pressure.ndarray)
        return output


# What mypy checks: a quantity mismatch is a type error. Each ignore below is
# required (an unused one is reported), so type-checking this module is the test.
def static_checks(pressure: field.Field[Pressure], salt: field.Field[Salt]) -> None:
    wrong: field.Field[Pressure] = salt  # type: ignore[assignment]
    Halve.Input(pressure=salt)  # type: ignore[arg-type]
    Halve.Input(pressure=pressure)
    # a component that does not inherit from `component.Component` satisfies the protocol
    some_component: component.Component[Halve.Input, Halve.Output] = Double()
    del wrong, some_component


def test_run_of_a_subclass_is_recorded_in_a_range_named_after_it(
    monkeypatch: pytest.MonkeyPatch, recorded_ranges: list[tuple[str, str]]
) -> None:
    monkeypatch.setattr(profiling, "ENABLED", True)

    # Defined once markers are enabled, as the class records its `run` when it is created.
    class Copy(component.Component[state.Empty, state.Empty]):
        Input = state.Empty
        Output = state.Empty

        def run(self, input: state.Empty, output: state.Empty) -> state.Empty:
            recorded_ranges.append(("run", "Copy"))
            return output

    output = state.Empty()
    assert Copy().run(state.Empty(), output) is output
    assert recorded_ranges == [
        ("push", f"{Copy.__qualname__}.run"),
        ("run", "Copy"),
        ("pop", f"{Copy.__qualname__}.run"),
    ]


def test_run_is_unchanged_with_markers_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(profiling, "ENABLED", False)

    class Copy(component.Component[state.Empty, state.Empty]):
        Input = state.Empty
        Output = state.Empty

        def run(self, input: state.Empty, output: state.Empty) -> state.Empty:
            return output

    assert not hasattr(Copy.run, "__wrapped__")


def test_abstract_run_is_not_recorded_and_stays_abstract(
    monkeypatch: pytest.MonkeyPatch, recorded_ranges: list[tuple[str, str]]
) -> None:
    monkeypatch.setattr(profiling, "ENABLED", True)

    class Base(component.Component[state.Empty, state.Empty], abc.ABC):
        @abc.abstractmethod
        def run(self, input: state.Empty, output: state.Empty) -> state.Empty: ...

    assert not hasattr(Base.run, "__wrapped__")
    with pytest.raises(TypeError, match="abstract"):
        Base()  # type: ignore[abstract]
    assert recorded_ranges == []
