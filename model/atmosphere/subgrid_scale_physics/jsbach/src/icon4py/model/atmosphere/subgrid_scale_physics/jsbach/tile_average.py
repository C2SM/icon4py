# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
from __future__ import annotations

import dataclasses
import typing

from icon4py.model.atmosphere.subgrid_scale_physics.jsbach import (
    config as jsbach_config,
    jsbach_states,
)
from icon4py.model.atmosphere.subgrid_scale_physics.jsbach.stencils import tile_average_stencils
from icon4py.model.common import dimension as dims, model_backends
from icon4py.model.common.grid import horizontal as h_grid
from icon4py.model.common.model_options import setup_program


if typing.TYPE_CHECKING:
    from icon4py.model.common.grid import base as base_grid


class TileAverage:
    """
    The averages over the land tiles, weighted by the tile fractions.

    Port of `Aggregate_weighted_by_fract_2d` in `mo_jsb_tile_class.f90` and
    `aggregate_roughness` in `mo_turb_interface.f90`.
    """

    def __init__(
        self,
        *,
        grid: base_grid.Grid,
        config: jsbach_config.JsbachConfig,
        tile_fractions: jsbach_states.TileFractions,
        backend: model_backends.BackendLike,
    ) -> None:
        cell_domain = h_grid.domain(dims.CellDim)
        horizontal_sizes = {
            "horizontal_start": grid.start_index(cell_domain(h_grid.Zone.NUDGING)),
            "horizontal_end": grid.end_index(cell_domain(h_grid.Zone.LOCAL)),
        }
        fractions = {
            "lake_fraction": tile_fractions.lake,
            "glacier_fraction": tile_fractions.glacier,
            "vegetation_fraction": tile_fractions.vegetation,
        }
        self._average_over_tiles = setup_program(
            backend=backend,
            program=tile_average_stencils.average_over_tiles,
            constant_args={**fractions},
            horizontal_sizes=horizontal_sizes,
        )
        self._average_roughness_length_over_tiles = setup_program(
            backend=backend,
            program=tile_average_stencils.average_roughness_length_over_tiles,
            constant_args={**fractions, "blending_height": config.blending_height},
            horizontal_sizes=horizontal_sizes,
        )

    def run(
        self,
        *,
        lake: jsbach_states.SurfaceFields,
        glacier: jsbach_states.SurfaceFields,
        vegetation: jsbach_states.SurfaceFields,
        average: jsbach_states.SurfaceFields,
    ) -> None:
        for field in dataclasses.fields(jsbach_states.SurfaceFields):
            program = (
                self._average_roughness_length_over_tiles
                if field.name == "momentum_roughness_length"
                else self._average_over_tiles
            )
            program(
                lake_value=getattr(lake, field.name),
                glacier_value=getattr(glacier, field.name),
                vegetation_value=getattr(vegetation, field.name),
                average=getattr(average, field.name),
            )
