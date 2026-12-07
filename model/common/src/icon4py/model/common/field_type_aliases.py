# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
from typing import TypeAlias, TypeVar

import gt4py.next as gtx
from gt4py.next import Dims, Field

from icon4py.model.common import dimension as dims


T = TypeVar("T", gtx.float32, gtx.float64, bool, gtx.int32, gtx.int64)

CellField: TypeAlias = Field[Dims[dims.Cell], T]  # noqa: UP040
EdgeField: TypeAlias = Field[Dims[dims.Edge], T]  # noqa: UP040
VertexField: TypeAlias = Field[Dims[dims.Vertex], T]  # noqa: UP040
KField: TypeAlias = Field[Dims[dims.K], T]  # noqa: UP040
KHalfField: TypeAlias = Field[Dims[dims.KHalf], T]  # noqa: UP040

CellKField: TypeAlias = Field[Dims[dims.Cell, dims.K], T]  # noqa: UP040
CellKHalfField: TypeAlias = Field[Dims[dims.Cell, dims.KHalf], T]  # noqa: UP040
EdgeKField: TypeAlias = Field[Dims[dims.Edge, dims.K], T]  # noqa: UP040
EdgeKHalfField: TypeAlias = Field[Dims[dims.Edge, dims.KHalf], T]  # noqa: UP040
VertexKField: TypeAlias = Field[Dims[dims.Vertex, dims.K], T]  # noqa: UP040
VertexKHalfField: TypeAlias = Field[Dims[dims.Vertex, dims.KHalf], T]  # noqa: UP040
