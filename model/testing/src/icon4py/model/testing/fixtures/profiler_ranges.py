# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import pytest

from icon4py.model.common.utils import profiling


# Without it, the star import of the fixtures would also export the `profiling` module.
__all__ = ["recorded_ranges"]


@pytest.fixture
def recorded_ranges(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    """
    The profiler ranges pushed and popped, as `("push", name)` and `("pop", name)`.

    Only the recording is faked: the test enables the markers itself, through
    `profiling.ENABLED`, before it creates the ranges or applies the decorators.
    """
    ranges: list[tuple[str, str]] = []

    class FakeTimeRange:
        # Reusable like CuPy's `time_range`: a decorator pushes the same instance on every call.
        # Takes its options too, e.g. the `color_id` of GT4Py's program ranges.
        def __init__(self, name: str, **options: object) -> None:
            self.name = name

        def __enter__(self) -> None:
            ranges.append(("push", self.name))

        def __exit__(self, *exc_info: object) -> None:
            ranges.append(("pop", self.name))

    monkeypatch.setattr(profiling.gpu_profiler, "time_range", FakeTimeRange)
    return ranges
