# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import gt4py.next as gtx
from gt4py.next import where

from icon4py.model.common import field_type_aliases as fa
from icon4py.model.common.math.vertical_operations import _accumulate_from_top
from icon4py.model.common.type_alias import wpfloat


@gtx.field_operator
def _accumulate_over_root_zone(
    layer_content: fa.CellKField[wpfloat],
    root_layer_thickness: fa.CellKField[wpfloat],
    soil_layer_thickness: fa.CellKField[wpfloat],
) -> fa.CellKField[wpfloat]:
    """
    Add up the part of each layer that has roots. The lowest layer holds the sum of the column.

    Port of `get_amount_in_rootzone` in `mo_hydro_util.f90`.
    """
    return _accumulate_from_top(
        where(
            soil_layer_thickness > wpfloat("0.0"),
            layer_content * (root_layer_thickness / soil_layer_thickness),
            wpfloat("0.0"),
        )
    )
