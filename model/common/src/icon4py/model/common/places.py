# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""The places a field lives on the grid."""

from __future__ import annotations

from typing import ClassVar

from gt4py import next as gtx

from icon4py.model.common import dimension as dim


class Place:
    """A place on the grid: the dimensions of a field that lives there."""

    dims: ClassVar[tuple[gtx.Dimension, ...]]


class Scalar(Place):
    """No dimension at all: a 0-d field."""

    dims = ()


class Cell(Place):
    dims = (dim.CellDim,)


class CellK(Place):
    dims = (dim.CellDim, dim.KDim)


class CellKHalf(Place):
    dims = (dim.CellDim, dim.KHalfDim)


class EdgeK(Place):
    dims = (dim.EdgeDim, dim.KDim)


class EdgeKHalf(Place):
    dims = (dim.EdgeDim, dim.KHalfDim)


class VertexK(Place):
    dims = (dim.VertexDim, dim.KDim)


class VertexKHalf(Place):
    dims = (dim.VertexDim, dim.KHalfDim)
