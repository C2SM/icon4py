# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
import gt4py.next as gtx

from icon4py.model.common import (
    component,
    dimension as dims,
    field,
    field_type_aliases as fa,
    model_backends,
    model_options,
    quantities as qty,
    state,
)
from icon4py.model.common.grid import base as base_grid
from icon4py.model.common.type_alias import wpfloat


@gtx.field_operator
def _compute_airmass_per_area(
    rho_in: fa.CellKField[wpfloat],
    ddqz_z_full_in: fa.CellKField[wpfloat],
    deepatmo_t1mc_in: fa.KField[wpfloat],
) -> fa.CellKField[wpfloat]:
    return rho_in * ddqz_z_full_in * deepatmo_t1mc_in


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def compute_airmass_per_area(  # noqa: PLR0917 [too-many-positional-arguments]
    rho_in: fa.CellKField[wpfloat],
    ddqz_z_full_in: fa.CellKField[wpfloat],
    deepatmo_t1mc_in: fa.KField[wpfloat],
    airmass_out: fa.CellKField[wpfloat],
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
    vertical_start: gtx.int32,
    vertical_end: gtx.int32,
) -> None:
    _compute_airmass_per_area(
        rho_in=rho_in,
        ddqz_z_full_in=ddqz_z_full_in,
        deepatmo_t1mc_in=deepatmo_t1mc_in,
        out=airmass_out,
        domain={
            dims.CellDim: (horizontal_start, horizontal_end),
            dims.KDim: (vertical_start, vertical_end),
        },
    )


class AirmassPerArea(component.Component["AirmassPerArea.Input", "AirmassPerArea.Output"]):
    """
    The mass of air in each layer per unit area, from the density and the layer thickness.

    compute_airmass in mo_nh_diagnose_pres_temp.f90.
    """

    class Input(state.State):
        rho: field.Field[qty.RhoOnCellK]

    class Output(state.State):
        airmass: field.Field[qty.AirMassOnCellK]

    def __init__(
        self,
        *,
        grid: base_grid.Grid,
        ddqz_z_full: fa.CellKField[wpfloat],
        deepatmo_t1mc: fa.KField[wpfloat],
        backend: model_backends.BackendLike = None,
    ) -> None:
        self._compute_airmass_per_area = model_options.setup_program(
            program=compute_airmass_per_area,
            backend=backend,
            constant_args={
                "ddqz_z_full_in": ddqz_z_full,
                "deepatmo_t1mc_in": deepatmo_t1mc,
            },
            horizontal_sizes={
                "horizontal_start": gtx.int32(0),
                "horizontal_end": gtx.int32(grid.num_cells),
            },
            vertical_sizes={
                "vertical_start": gtx.int32(0),
                "vertical_end": gtx.int32(grid.num_levels),
            },
            offset_provider={},
        )

    def run(self, input: Input, output: Output) -> Output:
        self._compute_airmass_per_area(rho_in=input.rho, airmass_out=output.airmass)
        return output
