# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import gt4py.next as gtx

from icon4py.model.atmosphere.subgrid_scale_physics.muphys.core.definitions import SPECIES, Q
from icon4py.model.atmosphere.subgrid_scale_physics.muphys.driver import utils
from icon4py.model.atmosphere.subgrid_scale_physics.muphys.implementations import muphys
from icon4py.model.common import (
    component,
    dimension as dims,
    field,
    field_type_aliases as fa,
    model_backends,
    model_options,
    quantities as qty,
    state,
    time,
    type_alias as ta,
)
from icon4py.model.common.grid import horizontal as h_grid


if TYPE_CHECKING:
    # a type-only import: muphys does not depend on the physics driver
    from icon4py.model.atmosphere.subgrid_scale_physics.physics_driver import physics_state
    from icon4py.model.common.grid import base as base_grid


class Muphys(component.Component["Muphys.Input", "Muphys.Output"]):
    """
    The Component interface to the muphys microphysics.
    """

    class Input(state.State):
        te: field.Field[qty.TemperatureOnCellK]
        p: field.Field[qty.PressureOnCellK]
        rho: field.Field[qty.RhoOnCellK]
        qv: field.Field[qty.QvOnCellK]
        qc: field.Field[qty.QcOnCellK]
        qi: field.Field[qty.QiOnCellK]
        qr: field.Field[qty.QrOnCellK]
        qs: field.Field[qty.QsOnCellK]
        qg: field.Field[qty.QgOnCellK]

    class Output(state.State):
        tend_temperature: field.Field[qty.TendencyOfTemperatureOnCellK]
        tend_qv: field.Field[qty.TendencyOfQvOnCellK]
        tend_qc: field.Field[qty.TendencyOfQcOnCellK]
        tend_qi: field.Field[qty.TendencyOfQiOnCellK]
        tend_qr: field.Field[qty.TendencyOfQrOnCellK]
        tend_qs: field.Field[qty.TendencyOfQsOnCellK]
        tend_qg: field.Field[qty.TendencyOfQgOnCellK]
        pflx: field.Field[qty.PrecipitationFluxOnCellK]
        pr: field.Field[qty.RainfallFluxOnCellK]
        ps: field.Field[qty.SnowfallFluxOnCellK]
        pi: field.Field[qty.IcefallFluxOnCellK]
        pg: field.Field[qty.GraupelfallFluxOnCellK]
        pre: field.Field[qty.PrecipitationEnergyFluxOnCellK]

    def __init__(
        self,
        *,
        grid: base_grid.Grid,
        dtime: time.RelativeTime,
        qnc: float,
        dz: fa.CellKField[ta.wpfloat],
        backend_like: model_backends.BackendLike = None,
        compute: Callable[..., Any] | None = None,
    ) -> None:
        self._dz = dz
        if compute is None:
            cell_domain = h_grid.domain(dims.CellDim)
            with utils.recursion_limit(10**5):
                compute = model_options.setup_program(
                    backend=backend_like,
                    program=muphys.muphys_tendency_run,
                    constant_args={
                        "dt": ta.wpfloat(dtime.total_seconds()),
                        "qnc": ta.wpfloat(qnc),
                    },
                    # the cells ICON runs the physics on
                    horizontal_sizes={
                        "horizontal_start": grid.start_index(cell_domain(h_grid.Zone.NUDGING)),
                        "horizontal_end": grid.end_index(cell_domain(h_grid.Zone.LOCAL)),
                    },
                    vertical_sizes={
                        "vertical_start": gtx.int32(0),
                        "vertical_end": gtx.int32(grid.num_levels),
                    },
                    offset_provider={},
                )
                gtx.wait_for_compilation()
        self._compute = compute

    def run(self, input: Input, output: Output) -> Output:
        self._compute(
            dz=self._dz,
            te=input.te,
            p=input.p,
            rho=input.rho,
            q_in=Q(**{s: getattr(input, f"q{s}") for s in SPECIES}),
            tend_t=output.tend_temperature,
            tend_q=Q(**{s: getattr(output, f"tend_q{s}") for s in SPECIES}),
            pflx=output.pflx,
            pr=output.pr,
            ps=output.ps,
            pi=output.pi,
            pg=output.pg,
            pre=output.pre,
        )
        return output


# NOTE: temporary, replaced in part 02 (collect): `fw.collect(Muphys.Input, ...)`,
# which picks the leaves by quantity.
def collect_input(state: physics_state.PhysicsState) -> Muphys.Input:
    """The muphys input from the physics physics state (no copies)."""
    return Muphys.Input(
        te=state.temperature,
        p=state.pressure,
        rho=state.rho,
        qv=state.qv,
        qc=state.qc,
        qi=state.qi,
        qr=state.qr,
        qs=state.qs,
        qg=state.qg,
    )
