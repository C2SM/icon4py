# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import itertools

import pytest

from icon4py.model.common import dimension as dims, places


#: the horizontal entities a field can live on, by the dims they add
HORIZONTAL = {
    "none": (),
    "cell": (dims.CellDim,),
    "edge": (dims.EdgeDim,),
    "vertex": (dims.VertexDim,),
}

#: the vertical placements a field can have, by the dims they add
VERTICAL = {
    "none": (),
    "model_level": (dims.KDim,),
    "half_level": (dims.KHalfDim,),
}

#: each place with the horizontal and the vertical dims it is built from
PLACES = [
    (places.Scalar, "none", "none"),
    (places.Cell, "cell", "none"),
    (places.CellK, "cell", "model_level"),
    (places.CellKHalf, "cell", "half_level"),
    (places.EdgeK, "edge", "model_level"),
    (places.EdgeKHalf, "edge", "half_level"),
    (places.VertexK, "vertex", "model_level"),
    (places.VertexKHalf, "vertex", "half_level"),
]

#: the combinations of the two axes no quantity needs today
UNUSED = {
    ("edge", "none"),
    ("vertex", "none"),
    ("none", "model_level"),
    ("none", "half_level"),
}


def test_the_place_set_is_the_eight_flat_places() -> None:
    assert len(places.Place.__subclasses__()) == len(PLACES)


@pytest.mark.parametrize(
    "place, horizontal, vertical", PLACES, ids=[place.__name__ for place, _, _ in PLACES]
)
def test_a_places_dims_are_its_horizontal_and_vertical_dims(
    place: type[places.Place], horizontal: str, vertical: str
) -> None:
    assert place.dims == HORIZONTAL[horizontal] + VERTICAL[vertical]


def test_the_unused_combinations_of_the_two_axes_have_no_place() -> None:
    used = {(horizontal, vertical) for _, horizontal, vertical in PLACES}
    assert set(itertools.product(HORIZONTAL, VERTICAL)) - used == UNUSED
