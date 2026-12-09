# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import Protocol

from icon4py.model.common import state
from icon4py.model.common.utils import profiling


class Component[I: state.State, O: state.State](Protocol):
    """
    `run(input, output) -> output`, the only method a component implements.

    A component declares its two states, as class attributes (`class Input(state.State)`) or as
    instance attributes assigned at construction; a component that writes nothing declares
    `Output = state.Empty`. The constructor is each component's own.

    `component.run(input, output)` writes where the caller says, numpy `out=` style, and
    returns `output`: the caller owns the buffers. Whether `output` may alias `input` is
    the component's business; nothing checks it here.

    With profiler markers enabled, the `run` a subclass defines is recorded in a profiler
    range named after it, e.g. `Diffusion.run`. A component that satisfies the protocol
    without inheriting from it gets no range.
    """

    Input: type[I]
    Output: type[O]

    def __init_subclass__(cls) -> None:
        # The signature of `object.__init_subclass__`, so that a class satisfying the
        # protocol without inheriting from it still satisfies it for mypy.
        super().__init_subclass__()
        run = cls.__dict__.get("run")
        if run is not None and not getattr(run, "__isabstractmethod__", False):
            cls.run = profiling.annotate()(run)  # type: ignore[method-assign]

    def run(self, input: I, output: O) -> O: ...


def copy_to_output(input: state.State, output: state.State) -> None:
    """
    Copy the leaves `input` and `output` share into `output`, unless they share a buffer.

    For components that update in place: when the caller passes distinct buffers, `run`
    starts from a copy of `input`.
    """
    sources = state.fields(input)
    for name, target in state.fields(output).items():
        source = sources.get(name)
        if source is not None and target.ndarray is not source.ndarray:
            target.ndarray[...] = source.ndarray  # type: ignore[index]  # NDArrayObject declares no __setitem__
