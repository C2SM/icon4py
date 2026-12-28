# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
import gt4py.next as gtx

from icon4py.model.common import field_type_aliases as fa
from icon4py.model.common.constants import PhysicsConstants
from icon4py.model.common.dimension import CellDim
from icon4py.model.common.type_alias import wpfloat


@gtx.field_operator
def _compute_net_radiation(
    surface_temperature: fa.CellField[wpfloat],
    visible_albedo: fa.CellField[wpfloat],
    near_infrared_albedo: fa.CellField[wpfloat],
    visible_down: fa.CellField[wpfloat],
    near_infrared_down: fa.CellField[wpfloat],
    longwave_down: fa.CellField[wpfloat],
) -> fa.CellField[wpfloat]:
    net_shortwave = visible_down * (wpfloat("1.0") - visible_albedo) + near_infrared_down * (
        wpfloat("1.0") - near_infrared_albedo
    )
    net_longwave = PhysicsConstants.default_surface_emissivity * (
        longwave_down - PhysicsConstants.stefan_boltzmann * surface_temperature**4
    )
    return net_shortwave + net_longwave


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def compute_net_radiation(
    surface_temperature: fa.CellField[wpfloat],
    visible_albedo: fa.CellField[wpfloat],
    near_infrared_albedo: fa.CellField[wpfloat],
    visible_down: fa.CellField[wpfloat],
    near_infrared_down: fa.CellField[wpfloat],
    longwave_down: fa.CellField[wpfloat],
    net_radiation: fa.CellField[wpfloat],
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
) -> None:
    _compute_net_radiation(
        surface_temperature=surface_temperature,
        visible_albedo=visible_albedo,
        near_infrared_albedo=near_infrared_albedo,
        visible_down=visible_down,
        near_infrared_down=near_infrared_down,
        longwave_down=longwave_down,
        out=net_radiation,
        domain={CellDim: (horizontal_start, horizontal_end)},
    )
