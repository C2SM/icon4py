# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
from __future__ import annotations

import typing

import gt4py.next as gtx

from icon4py.model.atmosphere.subgrid_scale_physics.jsbach.stencils import (
    soil_properties_stencils as properties_stencils,
)
from icon4py.model.common import dimension as dims
from icon4py.model.common.grid import horizontal as h_grid
from icon4py.model.common.model_options import setup_program


if typing.TYPE_CHECKING:
    from icon4py.model.atmosphere.subgrid_scale_physics.jsbach import jsbach_states
    from icon4py.model.common import model_backends
    from icon4py.model.common.grid import base as base_grid


class SoilProperties:
    """
    The hydraulic properties of the soil layers, the same in the whole column.

    Port of `update_soil_properties` in `mo_hydro_interface.f90`.
    """

    def __init__(
        self, *, grid: base_grid.Grid, num_layers: int, backend: model_backends.BackendLike
    ) -> None:
        cell_domain = h_grid.domain(dims.CellDim)
        self._broadcast_cell_field_to_levels = setup_program(
            backend=backend,
            program=properties_stencils.broadcast_cell_field_to_levels,
            horizontal_sizes={
                "horizontal_start": grid.start_index(cell_domain(h_grid.Zone.NUDGING)),
                "horizontal_end": grid.end_index(cell_domain(h_grid.Zone.LOCAL)),
            },
            vertical_sizes={
                "vertical_start": gtx.int32(0),
                "vertical_end": gtx.int32(num_layers),
            },
        )

    def run(
        self,
        *,
        parameters: jsbach_states.VegetationParameters,
        soil_properties: jsbach_states.SoilProperties,
    ) -> None:
        for field, field_on_levels in (
            (parameters.porosity, soil_properties.porosity),
            (parameters.field_capacity, soil_properties.field_capacity),
            (parameters.wilting_point, soil_properties.wilting_point),
            (parameters.residual_water, soil_properties.residual_water),
            (parameters.saturated_conductivity, soil_properties.saturated_conductivity),
            (parameters.saturated_matric_potential, soil_properties.saturated_matric_potential),
            (parameters.clapp_hornberger_exponent, soil_properties.clapp_hornberger_exponent),
            (parameters.pore_size_index, soil_properties.pore_size_index),
        ):
            self._broadcast_cell_field_to_levels(field=field, field_on_levels=field_on_levels)
