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
from icon4py.model.atmosphere.subgrid_scale_physics.jsbach.stencils import phenology_stencils
from icon4py.model.common import dimension as dims, model_backends, time
from icon4py.model.common.grid import horizontal as h_grid
from icon4py.model.common.model_options import setup_program
from icon4py.model.common.utils import time_utils


if typing.TYPE_CHECKING:
    from icon4py.model.common.grid import base as base_grid


class Phenology:
    """
    The leaf area index and vegetation fraction from their monthly climatology.

    Port of `update_phenology_climatology` and `update_fpc` in `mo_pheno_interface.f90`.
    """

    def __init__(self, *, grid: base_grid.Grid, backend: model_backends.BackendLike) -> None:
        cell_domain = h_grid.domain(dims.CellDim)
        self._interpolate_between_months = setup_program(
            backend=backend,
            program=phenology_stencils.interpolate_between_months,
            horizontal_sizes={
                "horizontal_start": grid.start_index(cell_domain(h_grid.Zone.NUDGING)),
                "horizontal_end": grid.end_index(cell_domain(h_grid.Zone.LOCAL)),
            },
        )

    def run(
        self,
        *,
        parameters: jsbach_states.VegetationParameters,
        date: time.AbsoluteTime,
        phenology: jsbach_states.Phenology,
    ) -> None:
        """Interpolate to `date`, the end of the time step in ICON."""
        months = time_utils.compute_monthly_interpolation(date)
        for monthly_values, value in (
            (parameters.monthly_leaf_area_index, phenology.leaf_area_index),
            (parameters.monthly_vegetation_fraction, phenology.vegetation_fraction),
        ):
            self._interpolate_between_months(
                first_value=monthly_values[dims.KDim(months.first_month)],
                second_value=monthly_values[dims.KDim(months.second_month)],
                first_weight=months.first_weight,
                second_weight=months.second_weight,
                value=value,
            )
