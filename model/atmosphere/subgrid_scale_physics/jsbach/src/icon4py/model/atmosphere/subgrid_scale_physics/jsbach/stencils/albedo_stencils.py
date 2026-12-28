# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
import gt4py.next as gtx
from gt4py.next import exp, maximum, minimum, where

from icon4py.model.common import field_type_aliases as fa
from icon4py.model.common.constants import PhysicsConstants
from icon4py.model.common.dimension import CellDim
from icon4py.model.common.type_alias import wpfloat


@gtx.field_operator
def _is_sunlit(
    visible_down: fa.CellField[wpfloat], near_infrared_down: fa.CellField[wpfloat]
) -> fa.CellField[bool]:
    return visible_down + near_infrared_down > wpfloat("1.0e-9")


@gtx.field_operator
def _compute_cold_fraction(
    temperature: fa.CellField[wpfloat], temperature_range: wpfloat
) -> fa.CellField[wpfloat]:
    """Increase linearly from 0 at the melting point to 1 at `temperature_range` below it."""
    undercooling = (PhysicsConstants.tmelt - temperature) / temperature_range
    return minimum(maximum(undercooling, wpfloat("0.0")), wpfloat("1.0"))


@gtx.field_operator
def _compute_glacier_albedo(
    surface_temperature: fa.CellField[wpfloat],
    visible_down: fa.CellField[wpfloat],
    near_infrared_down: fa.CellField[wpfloat],
    visible_albedo: fa.CellField[wpfloat],
    near_infrared_albedo: fa.CellField[wpfloat],
    is_albedo_step: bool,
) -> tuple[fa.CellField[wpfloat], fa.CellField[wpfloat]]:
    is_updated = is_albedo_step & _is_sunlit(visible_down, near_infrared_down)
    cold_fraction = _compute_cold_fraction(surface_temperature, wpfloat("5.0"))
    return (
        where(
            is_updated,
            wpfloat("0.76") + cold_fraction * (wpfloat("0.89") - wpfloat("0.76")),
            visible_albedo,
        ),
        where(
            is_updated,
            wpfloat("0.34") + cold_fraction * (wpfloat("0.72") - wpfloat("0.34")),
            near_infrared_albedo,
        ),
    )


@gtx.field_operator
def _compute_vegetation_albedo(
    surface_temperature: fa.CellField[wpfloat],
    background_albedo: fa.CellField[wpfloat],
    forest_fraction: fa.CellField[wpfloat],
    leaf_area_index: fa.CellField[wpfloat],
    ground_snow_fraction: fa.CellField[wpfloat],
    canopy_snow_fraction: fa.CellField[wpfloat],
    visible_albedo: fa.CellField[wpfloat],
    near_infrared_albedo: fa.CellField[wpfloat],
    is_albedo_step: bool,
) -> tuple[fa.CellField[wpfloat], fa.CellField[wpfloat]]:
    cold_fraction = _compute_cold_fraction(surface_temperature, wpfloat("5.0"))
    ground_snow_albedo = wpfloat("0.4") + cold_fraction * (wpfloat("0.8") - wpfloat("0.4"))
    ground_albedo = (
        ground_snow_fraction * ground_snow_albedo
        + (wpfloat("1.0") - ground_snow_fraction) * background_albedo
    )
    canopy_albedo = (
        canopy_snow_fraction * wpfloat("0.2")
        + (wpfloat("1.0") - canopy_snow_fraction) * background_albedo
    )
    # The stems of leafless forest count as a leaf area index of 2
    forest_view_fraction = forest_fraction * (
        wpfloat("1.0") - exp(-maximum(leaf_area_index, wpfloat("2.0")))
    )
    albedo = maximum(
        background_albedo,
        (wpfloat("1.0") - forest_view_fraction) * ground_albedo
        + forest_view_fraction * canopy_albedo,
    )
    return (
        albedo if is_albedo_step else visible_albedo,
        albedo if is_albedo_step else near_infrared_albedo,
    )


@gtx.field_operator
def _compute_lake_albedo(
    ice_temperature: fa.CellField[wpfloat],
    ice_snow: fa.CellField[wpfloat],
    ice_fraction: fa.CellField[wpfloat],
    visible_down: fa.CellField[wpfloat],
    near_infrared_down: fa.CellField[wpfloat],
    ice_albedo: fa.CellField[wpfloat],
    albedo: fa.CellField[wpfloat],
    water_albedo: wpfloat,
    is_albedo_step: bool,
) -> tuple[fa.CellField[wpfloat], fa.CellField[wpfloat]]:
    is_updated = is_albedo_step & _is_sunlit(visible_down, near_infrared_down)
    has_snow = ice_snow > wpfloat("0.01")
    melting_albedo = where(has_snow, wpfloat("0.65"), wpfloat("0.60"))
    frozen_albedo = where(has_snow, wpfloat("0.80"), wpfloat("0.75"))
    cold_fraction = _compute_cold_fraction(ice_temperature, wpfloat("1.0"))
    new_ice_albedo = where(
        is_updated, melting_albedo + cold_fraction * (frozen_albedo - melting_albedo), ice_albedo
    )
    new_albedo = where(
        is_updated,
        (wpfloat("1.0") - ice_fraction) * water_albedo + ice_fraction * new_ice_albedo,
        albedo,
    )
    return new_ice_albedo, new_albedo


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def compute_glacier_albedo(
    surface_temperature: fa.CellField[wpfloat],
    visible_down: fa.CellField[wpfloat],
    near_infrared_down: fa.CellField[wpfloat],
    visible_albedo: fa.CellField[wpfloat],
    near_infrared_albedo: fa.CellField[wpfloat],
    is_albedo_step: bool,
    new_visible_albedo: fa.CellField[wpfloat],
    new_near_infrared_albedo: fa.CellField[wpfloat],
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
) -> None:
    _compute_glacier_albedo(
        surface_temperature=surface_temperature,
        visible_down=visible_down,
        near_infrared_down=near_infrared_down,
        visible_albedo=visible_albedo,
        near_infrared_albedo=near_infrared_albedo,
        is_albedo_step=is_albedo_step,
        out=(new_visible_albedo, new_near_infrared_albedo),
        domain={CellDim: (horizontal_start, horizontal_end)},
    )


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def compute_vegetation_albedo(
    surface_temperature: fa.CellField[wpfloat],
    background_albedo: fa.CellField[wpfloat],
    forest_fraction: fa.CellField[wpfloat],
    leaf_area_index: fa.CellField[wpfloat],
    ground_snow_fraction: fa.CellField[wpfloat],
    canopy_snow_fraction: fa.CellField[wpfloat],
    visible_albedo: fa.CellField[wpfloat],
    near_infrared_albedo: fa.CellField[wpfloat],
    is_albedo_step: bool,
    new_visible_albedo: fa.CellField[wpfloat],
    new_near_infrared_albedo: fa.CellField[wpfloat],
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
) -> None:
    _compute_vegetation_albedo(
        surface_temperature=surface_temperature,
        background_albedo=background_albedo,
        forest_fraction=forest_fraction,
        leaf_area_index=leaf_area_index,
        ground_snow_fraction=ground_snow_fraction,
        canopy_snow_fraction=canopy_snow_fraction,
        visible_albedo=visible_albedo,
        near_infrared_albedo=near_infrared_albedo,
        is_albedo_step=is_albedo_step,
        out=(new_visible_albedo, new_near_infrared_albedo),
        domain={CellDim: (horizontal_start, horizontal_end)},
    )


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def compute_lake_albedo(
    ice_temperature: fa.CellField[wpfloat],
    ice_snow: fa.CellField[wpfloat],
    ice_fraction: fa.CellField[wpfloat],
    visible_down: fa.CellField[wpfloat],
    near_infrared_down: fa.CellField[wpfloat],
    ice_albedo: fa.CellField[wpfloat],
    albedo: fa.CellField[wpfloat],
    water_albedo: wpfloat,
    is_albedo_step: bool,
    new_ice_albedo: fa.CellField[wpfloat],
    new_albedo: fa.CellField[wpfloat],
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
) -> None:
    _compute_lake_albedo(
        ice_temperature=ice_temperature,
        ice_snow=ice_snow,
        ice_fraction=ice_fraction,
        visible_down=visible_down,
        near_infrared_down=near_infrared_down,
        ice_albedo=ice_albedo,
        albedo=albedo,
        water_albedo=water_albedo,
        is_albedo_step=is_albedo_step,
        out=(new_ice_albedo, new_albedo),
        domain={CellDim: (horizontal_start, horizontal_end)},
    )
