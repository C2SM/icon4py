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
from icon4py.model.common.math.operators import _compute_weighted_sum_on_cell
from icon4py.model.common.type_alias import wpfloat


@gtx.field_operator
def _compute_land_evaporation(
    air_humidity: fa.CellField[wpfloat],
    saturation_humidity: fa.CellField[wpfloat],
    heat_conductance: fa.CellField[wpfloat],
    air_humidity_factor: fa.CellField[wpfloat],
    surface_humidity_factor: fa.CellField[wpfloat],
) -> tuple[fa.CellField[wpfloat], fa.CellField[wpfloat]]:
    surface_humidity = (
        surface_humidity_factor * saturation_humidity
        + (wpfloat("1.0") - air_humidity_factor) * air_humidity
    )
    return (
        heat_conductance * (air_humidity - surface_humidity),
        heat_conductance * (air_humidity - saturation_humidity),
    )


@gtx.field_operator
def _compute_transpiration(
    potential_evaporation: fa.CellField[wpfloat],
    transpiration_humidity_factor: fa.CellField[wpfloat],
) -> fa.CellField[wpfloat]:
    return transpiration_humidity_factor * potential_evaporation


@gtx.field_operator
def _compute_lake_evaporation(
    air_humidity: fa.CellField[wpfloat],
    water_saturation_humidity: fa.CellField[wpfloat],
    ice_saturation_humidity: fa.CellField[wpfloat],
    heat_conductance: fa.CellField[wpfloat],
    ice_fraction: fa.CellField[wpfloat],
) -> tuple[
    fa.CellField[wpfloat], fa.CellField[wpfloat], fa.CellField[wpfloat], fa.CellField[wpfloat]
]:
    """Water does not limit the evaporation of a lake, so it is the potential one."""
    water_evaporation = heat_conductance * (air_humidity - water_saturation_humidity)
    ice_evaporation = heat_conductance * (air_humidity - ice_saturation_humidity)
    evaporation = _compute_weighted_sum_on_cell(
        water_evaporation, ice_evaporation, wpfloat("1.0") - ice_fraction, ice_fraction
    )
    return water_evaporation, ice_evaporation, evaporation, evaporation


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def compute_land_evaporation(
    air_humidity: fa.CellField[wpfloat],
    saturation_humidity: fa.CellField[wpfloat],
    heat_conductance: fa.CellField[wpfloat],
    air_humidity_factor: fa.CellField[wpfloat],
    surface_humidity_factor: fa.CellField[wpfloat],
    evapotranspiration: fa.CellField[wpfloat],
    potential_evaporation: fa.CellField[wpfloat],
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
) -> None:
    _compute_land_evaporation(
        air_humidity=air_humidity,
        saturation_humidity=saturation_humidity,
        heat_conductance=heat_conductance,
        air_humidity_factor=air_humidity_factor,
        surface_humidity_factor=surface_humidity_factor,
        out=(evapotranspiration, potential_evaporation),
        domain={CellDim: (horizontal_start, horizontal_end)},
    )


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def compute_transpiration(
    potential_evaporation: fa.CellField[wpfloat],
    transpiration_humidity_factor: fa.CellField[wpfloat],
    transpiration: fa.CellField[wpfloat],
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
) -> None:
    _compute_transpiration(
        potential_evaporation=potential_evaporation,
        transpiration_humidity_factor=transpiration_humidity_factor,
        out=transpiration,
        domain={CellDim: (horizontal_start, horizontal_end)},
    )


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def compute_lake_evaporation(
    air_humidity: fa.CellField[wpfloat],
    water_saturation_humidity: fa.CellField[wpfloat],
    ice_saturation_humidity: fa.CellField[wpfloat],
    heat_conductance: fa.CellField[wpfloat],
    ice_fraction: fa.CellField[wpfloat],
    water_evaporation: fa.CellField[wpfloat],
    ice_evaporation: fa.CellField[wpfloat],
    evapotranspiration: fa.CellField[wpfloat],
    potential_evaporation: fa.CellField[wpfloat],
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
) -> None:
    _compute_lake_evaporation(
        air_humidity=air_humidity,
        water_saturation_humidity=water_saturation_humidity,
        ice_saturation_humidity=ice_saturation_humidity,
        heat_conductance=heat_conductance,
        ice_fraction=ice_fraction,
        out=(water_evaporation, ice_evaporation, evapotranspiration, potential_evaporation),
        domain={CellDim: (horizontal_start, horizontal_end)},
    )
