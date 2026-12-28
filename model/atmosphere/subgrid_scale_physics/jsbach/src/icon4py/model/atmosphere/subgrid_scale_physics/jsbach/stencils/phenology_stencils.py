# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
import gt4py.next as gtx

from icon4py.model.common import field_type_aliases as fa
from icon4py.model.common.dimension import CellDim
from icon4py.model.common.type_alias import wpfloat


@gtx.field_operator
def _interpolate_between_months(
    first_value: fa.CellField[wpfloat],
    second_value: fa.CellField[wpfloat],
    first_weight: wpfloat,
    second_weight: wpfloat,
) -> fa.CellField[wpfloat]:
    return first_weight * first_value + second_weight * second_value


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def interpolate_between_months(
    first_value: fa.CellField[wpfloat],
    second_value: fa.CellField[wpfloat],
    first_weight: wpfloat,
    second_weight: wpfloat,
    value: fa.CellField[wpfloat],
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
) -> None:
    _interpolate_between_months(
        first_value=first_value,
        second_value=second_value,
        first_weight=first_weight,
        second_weight=second_weight,
        out=value,
        domain={CellDim: (horizontal_start, horizontal_end)},
    )
