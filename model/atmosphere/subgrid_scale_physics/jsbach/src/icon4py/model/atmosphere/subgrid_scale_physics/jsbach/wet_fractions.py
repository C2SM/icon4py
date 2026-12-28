# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
from __future__ import annotations

import typing

from icon4py.model.atmosphere.subgrid_scale_physics.jsbach import (
    config as jsbach_config,
    jsbach_states,
)
from icon4py.model.atmosphere.subgrid_scale_physics.jsbach.stencils import (
    wet_fractions_stencils as fractions_stencils,
)
from icon4py.model.common import dimension as dims, model_backends, type_alias as ta
from icon4py.model.common.grid import horizontal as h_grid
from icon4py.model.common.model_options import setup_program


if typing.TYPE_CHECKING:
    from icon4py.model.common.grid import base as base_grid


class WetFractions:
    """
    The fractions of the surface with snow and with water.

    Port of `update_snow_and_wet_fraction` in `mo_hydro_interface.f90`.
    """

    def __init__(
        self,
        *,
        grid: base_grid.Grid,
        config: jsbach_config.JsbachConfig,
        backend: model_backends.BackendLike,
    ) -> None:
        cell_domain = h_grid.domain(dims.CellDim)
        horizontal_sizes = {
            "horizontal_start": grid.start_index(cell_domain(h_grid.Zone.NUDGING)),
            "horizontal_end": grid.end_index(cell_domain(h_grid.Zone.LOCAL)),
        }
        self._compute_vegetation_fractions = setup_program(
            backend=backend,
            program=fractions_stencils.compute_vegetation_fractions,
            constant_args={"max_skin_water": config.max_skin_water},
            horizontal_sizes=horizontal_sizes,
        )
        self._compute_lake_ice_snow_fraction = setup_program(
            backend=backend,
            program=fractions_stencils.compute_lake_ice_snow_fraction,
            horizontal_sizes=horizontal_sizes,
        )
        self._set_glacier_snow_fraction = setup_program(
            backend=backend,
            program=fractions_stencils.set_constant_on_cells,
            constant_args={"value": ta.wpfloat(1.0)},
            horizontal_sizes=horizontal_sizes,
        )

    def run_glacier(self, *, new_state: jsbach_states.GlacierState) -> None:
        """Cover the glacier with snow."""
        self._set_glacier_snow_fraction(field=new_state.ground_snow_fraction)

    def run_vegetation(
        self,
        *,
        forcing: jsbach_states.AtmosphericForcing,
        parameters: jsbach_states.VegetationParameters,
        phenology: jsbach_states.Phenology,
        exchange: jsbach_states.SurfaceExchange,
        state: jsbach_states.VegetationState,
        water_state: jsbach_states.VegetationState,
        dtime: ta.wpfloat,
        fractions: jsbach_states.VegetationFractions,
    ) -> None:
        """
        Compute the fractions from the snow and skin water of `water_state`.

        This is `state` before the energy balance and the new state after the surface hydrology.
        The surface temperature is that of `state` both times.
        """
        self._compute_vegetation_fractions(
            ground_snow=water_state.ground_snow,
            canopy_snow=water_state.canopy_snow,
            skin_water=water_state.skin_water,
            leaf_area_index=phenology.leaf_area_index,
            max_vegetation_fraction=parameters.max_vegetation_fraction,
            orography_stddev=parameters.orography_stddev,
            surface_temperature=state.surface_temperature,
            surface_pressure=forcing.surface_pressure,
            air_specific_humidity=forcing.specific_humidity,
            heat_conductance=exchange.heat_conductance,
            dtime=dtime,
            snow_fraction=fractions.snow,
            ground_snow_fraction=fractions.ground_snow,
            canopy_snow_fraction=fractions.canopy_snow,
            skin_water_fraction=fractions.skin_water,
            wet_fraction=fractions.wet,
        )

    def run_lake(
        self,
        *,
        state: jsbach_states.LakeState,
        fractions: jsbach_states.LakeFractions,
    ) -> None:
        """Compute the snow fraction on the ice, which only the energy balance reads."""
        self._compute_lake_ice_snow_fraction(
            ice_snow=state.ice_snow, ice_snow_fraction=fractions.ice_snow
        )
