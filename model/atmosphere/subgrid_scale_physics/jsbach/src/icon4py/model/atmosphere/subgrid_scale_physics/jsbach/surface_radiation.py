# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
from __future__ import annotations

import typing

from icon4py.model.atmosphere.subgrid_scale_physics.jsbach import jsbach_states
from icon4py.model.atmosphere.subgrid_scale_physics.jsbach.stencils import (
    surface_radiation_stencils as radiation_stencils,
)
from icon4py.model.common import dimension as dims, model_backends
from icon4py.model.common.grid import horizontal as h_grid
from icon4py.model.common.model_options import setup_program


if typing.TYPE_CHECKING:
    from icon4py.model.common import field_type_aliases as fa, type_alias as ta
    from icon4py.model.common.grid import base as base_grid


class SurfaceRadiation:
    """
    The net radiation at the surface.

    Port of `update_surface_radiation` in `mo_rad_interface.f90`.
    """

    def __init__(self, *, grid: base_grid.Grid, backend: model_backends.BackendLike) -> None:
        cell_domain = h_grid.domain(dims.CellDim)
        self._compute_net_radiation = setup_program(
            backend=backend,
            program=radiation_stencils.compute_net_radiation,
            horizontal_sizes={
                "horizontal_start": grid.start_index(cell_domain(h_grid.Zone.NUDGING)),
                "horizontal_end": grid.end_index(cell_domain(h_grid.Zone.LOCAL)),
            },
        )

    def run_land(
        self,
        *,
        forcing: jsbach_states.AtmosphericForcing,
        state: jsbach_states.LandState,
        radiation: jsbach_states.LandRadiation,
    ) -> None:
        """Compute the net radiation of a glacier or vegetation tile."""
        self._run(
            forcing=forcing,
            surface_temperature=state.surface_temperature,
            visible_albedo=state.visible_albedo,
            near_infrared_albedo=state.near_infrared_albedo,
            net_radiation=radiation.net_radiation,
        )

    def run_lake(
        self,
        *,
        forcing: jsbach_states.AtmosphericForcing,
        state: jsbach_states.LakeState,
        radiation: jsbach_states.LakeRadiation,
    ) -> None:
        """Compute the net radiation of the open water and of the ice of a lake tile."""
        self._run(
            forcing=forcing,
            surface_temperature=state.water_temperature,
            visible_albedo=state.water_albedo,
            near_infrared_albedo=state.water_albedo,
            net_radiation=radiation.water_net_radiation,
        )
        self._run(
            forcing=forcing,
            surface_temperature=state.ice_temperature,
            visible_albedo=state.ice_albedo,
            near_infrared_albedo=state.ice_albedo,
            net_radiation=radiation.ice_net_radiation,
        )

    def _run(
        self,
        *,
        forcing: jsbach_states.AtmosphericForcing,
        surface_temperature: fa.CellField[ta.wpfloat],
        visible_albedo: fa.CellField[ta.wpfloat],
        near_infrared_albedo: fa.CellField[ta.wpfloat],
        net_radiation: fa.CellField[ta.wpfloat],
    ) -> None:
        self._compute_net_radiation(
            surface_temperature=surface_temperature,
            visible_albedo=visible_albedo,
            near_infrared_albedo=near_infrared_albedo,
            visible_down=forcing.visible_down,
            near_infrared_down=forcing.near_infrared_down,
            longwave_down=forcing.longwave_down,
            net_radiation=net_radiation,
        )
