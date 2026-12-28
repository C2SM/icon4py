# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
import gt4py.next as gtx
from gt4py.next import exp, log, sqrt, where

from icon4py.model.common import field_type_aliases as fa
from icon4py.model.common.dimension import CellDim
from icon4py.model.common.type_alias import wpfloat


@gtx.field_operator
def _multiply_by_fraction(
    value: fa.CellField[wpfloat], fraction: fa.CellField[wpfloat]
) -> fa.CellField[wpfloat]:
    """Return zero for an empty tile, where the value can be invalid."""
    return where(fraction > wpfloat("0.0"), fraction * value, wpfloat("0.0"))


@gtx.field_operator
def _average_over_tiles(
    lake_value: fa.CellField[wpfloat],
    glacier_value: fa.CellField[wpfloat],
    vegetation_value: fa.CellField[wpfloat],
    lake_fraction: fa.CellField[wpfloat],
    glacier_fraction: fa.CellField[wpfloat],
    vegetation_fraction: fa.CellField[wpfloat],
) -> fa.CellField[wpfloat]:
    """Return zero for a cell without land."""
    total_fraction = lake_fraction + glacier_fraction + vegetation_fraction
    total = (
        _multiply_by_fraction(lake_value, lake_fraction)
        + _multiply_by_fraction(glacier_value, glacier_fraction)
        + _multiply_by_fraction(vegetation_value, vegetation_fraction)
    )
    return where(total_fraction > wpfloat("0.0"), total / total_fraction, wpfloat("0.0"))


@gtx.field_operator
def _average_roughness_length_over_tiles(
    lake_value: fa.CellField[wpfloat],
    glacier_value: fa.CellField[wpfloat],
    vegetation_value: fa.CellField[wpfloat],
    lake_fraction: fa.CellField[wpfloat],
    glacier_fraction: fa.CellField[wpfloat],
    vegetation_fraction: fa.CellField[wpfloat],
    blending_height: wpfloat,
) -> fa.CellField[wpfloat]:
    """Average the neutral drag at the blending height, not the lengths."""
    drag = _average_over_tiles(
        wpfloat("1.0") / log(blending_height / lake_value) ** 2,
        wpfloat("1.0") / log(blending_height / glacier_value) ** 2,
        wpfloat("1.0") / log(blending_height / vegetation_value) ** 2,
        lake_fraction,
        glacier_fraction,
        vegetation_fraction,
    )
    return where(
        drag > wpfloat("0.0"),
        blending_height * exp(-wpfloat("1.0") / sqrt(drag)),
        wpfloat("0.0"),
    )


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def average_over_tiles(
    lake_value: fa.CellField[wpfloat],
    glacier_value: fa.CellField[wpfloat],
    vegetation_value: fa.CellField[wpfloat],
    lake_fraction: fa.CellField[wpfloat],
    glacier_fraction: fa.CellField[wpfloat],
    vegetation_fraction: fa.CellField[wpfloat],
    average: fa.CellField[wpfloat],
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
) -> None:
    _average_over_tiles(
        lake_value=lake_value,
        glacier_value=glacier_value,
        vegetation_value=vegetation_value,
        lake_fraction=lake_fraction,
        glacier_fraction=glacier_fraction,
        vegetation_fraction=vegetation_fraction,
        out=average,
        domain={CellDim: (horizontal_start, horizontal_end)},
    )


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def average_roughness_length_over_tiles(
    lake_value: fa.CellField[wpfloat],
    glacier_value: fa.CellField[wpfloat],
    vegetation_value: fa.CellField[wpfloat],
    lake_fraction: fa.CellField[wpfloat],
    glacier_fraction: fa.CellField[wpfloat],
    vegetation_fraction: fa.CellField[wpfloat],
    average: fa.CellField[wpfloat],
    blending_height: wpfloat,
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
) -> None:
    _average_roughness_length_over_tiles(
        lake_value=lake_value,
        glacier_value=glacier_value,
        vegetation_value=vegetation_value,
        lake_fraction=lake_fraction,
        glacier_fraction=glacier_fraction,
        vegetation_fraction=vegetation_fraction,
        blending_height=blending_height,
        out=average,
        domain={CellDim: (horizontal_start, horizontal_end)},
    )
