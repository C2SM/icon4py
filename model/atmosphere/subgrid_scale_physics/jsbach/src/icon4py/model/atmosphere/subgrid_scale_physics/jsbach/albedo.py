# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
from __future__ import annotations

import typing

from icon4py.model.atmosphere.subgrid_scale_physics.jsbach import constants, jsbach_states
from icon4py.model.atmosphere.subgrid_scale_physics.jsbach.stencils import albedo_stencils
from icon4py.model.common import dimension as dims, model_backends
from icon4py.model.common.grid import horizontal as h_grid
from icon4py.model.common.model_options import setup_program


if typing.TYPE_CHECKING:
    from icon4py.model.common.grid import base as base_grid


class Albedo:
    """
    The surface albedo that the next radiation step uses.

    Port of `update_albedo` in `mo_rad_interface.f90`. Between the steps with
    `is_albedo_step` the old albedo is kept.
    """

    def __init__(self, *, grid: base_grid.Grid, backend: model_backends.BackendLike) -> None:
        cell_domain = h_grid.domain(dims.CellDim)
        horizontal_sizes = {
            "horizontal_start": grid.start_index(cell_domain(h_grid.Zone.NUDGING)),
            "horizontal_end": grid.end_index(cell_domain(h_grid.Zone.LOCAL)),
        }
        self._compute_glacier_albedo = setup_program(
            backend=backend,
            program=albedo_stencils.compute_glacier_albedo,
            variants={"is_albedo_step": [False, True]},
            horizontal_sizes=horizontal_sizes,
        )
        self._compute_vegetation_albedo = setup_program(
            backend=backend,
            program=albedo_stencils.compute_vegetation_albedo,
            variants={"is_albedo_step": [False, True]},
            horizontal_sizes=horizontal_sizes,
        )
        self._compute_lake_albedo = setup_program(
            backend=backend,
            program=albedo_stencils.compute_lake_albedo,
            constant_args={"water_albedo": constants.LAKE_WATER_ALBEDO},
            variants={"is_albedo_step": [False, True]},
            horizontal_sizes=horizontal_sizes,
        )

    def run_glacier(
        self,
        *,
        forcing: jsbach_states.AtmosphericForcing,
        state: jsbach_states.GlacierState,
        new_state: jsbach_states.GlacierState,
        is_albedo_step: bool,
    ) -> None:
        self._compute_glacier_albedo(
            surface_temperature=new_state.surface_temperature,
            visible_down=forcing.visible_down,
            near_infrared_down=forcing.near_infrared_down,
            visible_albedo=state.visible_albedo,
            near_infrared_albedo=state.near_infrared_albedo,
            new_visible_albedo=new_state.visible_albedo,
            new_near_infrared_albedo=new_state.near_infrared_albedo,
            is_albedo_step=is_albedo_step,
        )

    def run_vegetation(
        self,
        *,
        parameters: jsbach_states.VegetationParameters,
        phenology: jsbach_states.Phenology,
        fractions: jsbach_states.VegetationFractions,
        state: jsbach_states.VegetationState,
        new_state: jsbach_states.VegetationState,
        is_albedo_step: bool,
    ) -> None:
        self._compute_vegetation_albedo(
            surface_temperature=new_state.surface_temperature,
            background_albedo=parameters.background_albedo,
            forest_fraction=parameters.forest_fraction,
            leaf_area_index=phenology.leaf_area_index,
            ground_snow_fraction=fractions.ground_snow,
            canopy_snow_fraction=fractions.canopy_snow,
            visible_albedo=state.visible_albedo,
            near_infrared_albedo=state.near_infrared_albedo,
            new_visible_albedo=new_state.visible_albedo,
            new_near_infrared_albedo=new_state.near_infrared_albedo,
            is_albedo_step=is_albedo_step,
        )

    def run_lake(
        self,
        *,
        forcing: jsbach_states.AtmosphericForcing,
        state: jsbach_states.LakeState,
        new_state: jsbach_states.LakeState,
        is_albedo_step: bool,
    ) -> None:
        self._compute_lake_albedo(
            ice_temperature=new_state.ice_temperature,
            ice_snow=new_state.ice_snow,
            ice_fraction=new_state.ice_fraction,
            visible_down=forcing.visible_down,
            near_infrared_down=forcing.near_infrared_down,
            ice_albedo=state.ice_albedo,
            albedo=state.albedo,
            new_ice_albedo=new_state.ice_albedo,
            new_albedo=new_state.albedo,
            is_albedo_step=is_albedo_step,
        )
