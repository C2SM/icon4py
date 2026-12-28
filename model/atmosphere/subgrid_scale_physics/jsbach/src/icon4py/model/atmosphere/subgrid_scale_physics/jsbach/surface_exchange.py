# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import typing

from icon4py.model.atmosphere.subgrid_scale_physics.jsbach.stencils import (
    surface_exchange_stencils as exchange_stencils,
)
from icon4py.model.common import constants, dimension as dims, model_backends
from icon4py.model.common.grid import horizontal as h_grid
from icon4py.model.common.model_options import setup_program
from icon4py.model.common.utils import data_allocation as data_alloc


if typing.TYPE_CHECKING:
    from icon4py.model.common import field_type_aliases as fa, type_alias as ta
    from icon4py.model.common.grid import base as base_grid

_NUM_ITERATIONS: typing.Final = 5


class SurfaceExchangeCoefficients:
    """
    The drag coefficients and near-surface interpolation factors of one surface tile.

    Port of `sfc_exchange_coefficients` in `mo_vdf_diag_smag.f90`.
    """

    def __init__(self, *, grid: base_grid.Grid, backend: model_backends.BackendLike) -> None:
        allocator = model_backends.get_allocator(backend)
        self._momentum_drag = data_alloc.zero_field(grid, dims.CellDim, allocator=allocator)
        self._heat_drag = data_alloc.zero_field(grid, dims.CellDim, allocator=allocator)

        cell_domain = h_grid.domain(dims.CellDim)
        horizontal_sizes = {
            "horizontal_start": grid.start_index(cell_domain(h_grid.Zone.NUDGING)),
            "horizontal_end": grid.end_index(cell_domain(h_grid.Zone.LOCAL)),
        }
        self._compute_first_guess_of_drag_coefficients = setup_program(
            backend=backend,
            program=exchange_stencils.compute_first_guess_of_drag_coefficients,
            constant_args={"grav": constants.GRAV},
            horizontal_sizes=horizontal_sizes,
        )
        self._iterate_drag_coefficients = setup_program(
            backend=backend,
            program=exchange_stencils.iterate_drag_coefficients,
            constant_args={"grav": constants.GRAV},
            horizontal_sizes=horizontal_sizes,
        )
        self._compute_near_surface_interpolation_factors = setup_program(
            backend=backend,
            program=exchange_stencils.compute_near_surface_interpolation_factors,
            constant_args={"grav": constants.GRAV},
            horizontal_sizes=horizontal_sizes,
        )

    def run(
        self,
        *,
        air_potential_temperature: fa.CellField[ta.wpfloat],
        surface_potential_temperature: fa.CellField[ta.wpfloat],
        air_specific_humidity: fa.CellField[ta.wpfloat],
        surface_specific_humidity: fa.CellField[ta.wpfloat],
        wind_speed: fa.CellField[ta.wpfloat],
        roughness_length: fa.CellField[ta.wpfloat],
        reference_height: fa.CellField[ta.wpfloat],
        momentum_drag_coefficient: fa.CellField[ta.wpfloat],
        heat_drag_coefficient: fa.CellField[ta.wpfloat],
        heat_interpolation_factor_2m: fa.CellField[ta.wpfloat],
        momentum_interpolation_factor_10m: fa.CellField[ta.wpfloat],
    ) -> None:
        """Compute the last four arguments from the others."""
        # With an odd number of iterations the last one writes to the output
        old, new = (
            (self._momentum_drag, self._heat_drag),
            (momentum_drag_coefficient, heat_drag_coefficient),
        )
        self._compute_first_guess_of_drag_coefficients(
            air_potential_temperature=air_potential_temperature,
            surface_potential_temperature=surface_potential_temperature,
            wind_speed=wind_speed,
            roughness_length=roughness_length,
            reference_height=reference_height,
            momentum_drag_coefficient=old[0],
            heat_drag_coefficient=old[1],
        )
        for _ in range(_NUM_ITERATIONS):
            self._iterate_drag_coefficients(
                momentum_drag_coefficient=old[0],
                heat_drag_coefficient=old[1],
                air_potential_temperature=air_potential_temperature,
                surface_potential_temperature=surface_potential_temperature,
                air_specific_humidity=air_specific_humidity,
                surface_specific_humidity=surface_specific_humidity,
                wind_speed=wind_speed,
                roughness_length=roughness_length,
                reference_height=reference_height,
                new_momentum_drag_coefficient=new[0],
                new_heat_drag_coefficient=new[1],
            )
            old, new = new, old
        self._compute_near_surface_interpolation_factors(
            momentum_drag_coefficient=momentum_drag_coefficient,
            heat_drag_coefficient=heat_drag_coefficient,
            air_potential_temperature=air_potential_temperature,
            surface_potential_temperature=surface_potential_temperature,
            wind_speed=wind_speed,
            roughness_length=roughness_length,
            reference_height=reference_height,
            heat_interpolation_factor_2m=heat_interpolation_factor_2m,
            momentum_interpolation_factor_10m=momentum_interpolation_factor_10m,
        )
