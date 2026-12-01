# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import pytest

from icon4py.model.common import quantities as qty, quantity

from tests.common.unit_tests.utils import Pressure, Salt, TendencyOfPressure, Vt


#: what a tag may carry: a name and a unit, nothing about the field that holds it
METADATA = {"standard_name", "units", "long_name"}


def _tags() -> list[type[quantity.Quantity]]:
    tags: list[type[quantity.Quantity]] = []
    pending = [quantity.Quantity]
    while pending:
        for tag in pending.pop().__subclasses__():
            if tag not in tags:
                tags.append(tag)
                pending.append(tag)
    return tags


def test_quantity_is_a_tag_with_metadata() -> None:
    assert Pressure.standard_name == "air_pressure"
    assert Pressure.units == "Pa"
    assert Pressure.long_name is None
    assert Salt.standard_name is None
    with pytest.raises(TypeError):
        Pressure()


@pytest.mark.parametrize("tag", _tags(), ids=lambda tag: tag.__name__)
def test_a_tag_carries_no_place_no_dtype_and_no_precision(tag: type[quantity.Quantity]) -> None:
    body = {name for name in vars(tag) if not (name.startswith("__") and name.endswith("__"))}
    assert body <= METADATA
