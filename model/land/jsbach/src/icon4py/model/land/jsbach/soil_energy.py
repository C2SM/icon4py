# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""The JSBACH soil energy step, assembled over the tiles it runs on.

`calc_soil_temperature` (mo_sse_process.f90:353) is three kernels in a fixed order,
carrying three fields from one step to the next; JSBACH runs it on the leaves of the
`land` subtree and the parent holds the fraction-weighted average
(mo_jsb_model_usecases.f90:196). This module is that whole step: the per-tile solve,
the prognostic state it advances, and the aggregation onto the parent.

What stays outside is the forcing. `t_srf` belongs to SEB and the thermal properties
to the static FAO path (or, once `l_heat_cap_dyn` is on, to HYDRO), so a step takes
them as given rather than computing them. That seam is where the next processes
attach.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import gt4py.next as gtx

from icon4py.model.common import (
    dimension as dims,
    field_type_aliases as fa,
    model_backends,
    model_options,
    type_alias as ta,
)
from icon4py.model.land.jsbach.stencils import aggregation, soil_temperature


if TYPE_CHECKING:
    from collections.abc import Sequence

    import gt4py.next.typing as gtx_typing

    from icon4py.model.land.jsbach import soil_thermal_properties as thermal


#: The leaves of the `land` subtree, in tile-tree sibling order. The order is not
#: cosmetic: the aggregation sums over children in this order and floating-point
#: addition is not associative, so reversing it changes the last bit of every
#: aggregated field. `glac` is created before `veg` in init_usecase_lite_tmx
#: (mo_jsb_model_usecases.f90:211,216).
LAND_LEAVES: tuple[str, ...] = ("glac", "veg")


@dataclasses.dataclass
class SoilEnergyState:
    """What the soil energy solve carries from one step to the next, per tile.

    `t_soil_acoef`/`t_soil_bcoef` are as prognostic as the temperature: the back
    substitution of step n+1 consumes the coefficients step n left behind, which is
    why the solve is split across the step boundary at all.
    """

    t_soil_sl: fa.CellKField[ta.wpfloat]
    t_soil_acoef: fa.CellKField[ta.wpfloat]
    t_soil_bcoef: fa.CellKField[ta.wpfloat]
    #: Ground heat flux and heat capacity handed back to the surface energy balance.
    #: The kernel evaluates them per level; only k=0 is the surface value SEB reads.
    grnd_hflx: fa.CellKField[ta.wpfloat]
    hcap_grnd: fa.CellKField[ta.wpfloat]


@dataclasses.dataclass(frozen=True)
class SoilEnergyForcing:
    """What a tile's solve needs from outside SSE for one step."""

    #: Surface temperature, the soil column's Dirichlet top boundary [K]. From SEB.
    t_srf: fa.CellField[ta.wpfloat]
    #: Volumetric heat capacity per layer [J/m^3/K].
    vol_heat_cap_sl: fa.CellKField[ta.wpfloat]
    #: Thermal conductivity per layer [W/m/K].
    heat_cond_sl: fa.CellKField[ta.wpfloat]
    #: Grid-box fraction of the tile [-], the weight the aggregation sums over.
    fract: fa.CellField[ta.wpfloat]


class SoilEnergyComponent:
    """One soil energy step over the leaves of a tile subtree, plus the aggregation.

    Args:
        num_cells: horizontal size of the fields.
        vertical_grid: the `soil_depth_energy` geometry (dz, zd1).
        delta_time: the JSBACH time step [s].
        leaves: tiles to solve on, in tile-tree sibling order.
        backend: GT4Py backend, or None for embedded.
    """

    def __init__(
        self,
        *,
        num_cells: int,
        vertical_grid: thermal.SoilThermalGrid,
        delta_time: float,
        leaves: Sequence[str] = LAND_LEAVES,
        backend: gtx_typing.Backend | None = None,
    ) -> None:
        if len(leaves) != 2:
            raise ValueError(
                f"the aggregation is written for two children, got {len(leaves)}: {leaves}. "
                "Aggregate_weighted_by_fract is N-ary in the Fortran; widening it here means "
                "widening stencils.aggregation too."
            )
        self.leaves = tuple(leaves)
        self._num_cells = num_cells
        self._num_levels = vertical_grid.dz.asnumpy().size
        self._vertical_grid = vertical_grid
        self._delta_time = delta_time
        self._backend = backend

        horizontal_sizes = {
            "horizontal_start": gtx.int32(0),
            "horizontal_end": gtx.int32(num_cells),
        }
        vertical_sizes = {
            "vertical_start": gtx.int32(0),
            "vertical_end": gtx.int32(self._num_levels),
        }
        setup = dict(backend=backend, offset_provider={})
        self._back_substitution = model_options.setup_program(
            program=soil_temperature.soil_temperature_back_substitution,
            horizontal_sizes=horizontal_sizes,
            vertical_sizes=vertical_sizes,
            **setup,
        )
        self._coefficients = model_options.setup_program(
            program=soil_temperature.soil_temperature_coefficients,
            horizontal_sizes=horizontal_sizes,
            vertical_sizes=vertical_sizes,
            **setup,
        )
        self._ground_heat_flux = model_options.setup_program(
            program=soil_temperature.soil_ground_heat_flux,
            horizontal_sizes=horizontal_sizes,
            vertical_sizes=vertical_sizes,
            **setup,
        )
        self._aggregate = model_options.setup_program(
            program=aggregation.aggregate_weighted_by_fract,
            horizontal_sizes=horizontal_sizes,
            vertical_sizes=vertical_sizes,
            **setup,
        )

    def zero_state(self) -> SoilEnergyState:
        """A state with every field allocated and zeroed, on the backend's device."""
        allocator = model_backends.get_allocator(self._backend)
        domain = gtx.domain({dims.CellDim: self._num_cells, dims.KDim: self._num_levels})
        return SoilEnergyState(
            **{
                field.name: gtx.zeros(domain, dtype=ta.wpfloat, allocator=allocator)
                for field in dataclasses.fields(SoilEnergyState)
            }
        )

    def step_tile(self, state: SoilEnergyState, forcing: SoilEnergyForcing) -> None:
        """Advance one tile's soil energy state by one step, in place.

        The order is the Fortran's (calc_soil_temperature, mo_sse_process.f90:353):
        back-substitute with the coefficients the previous step left, then forward
        eliminate on the temperature just obtained, then evaluate what SEB reads.
        Steps 2 and 3 consume this step's own output, which is what makes the
        assembled step more than the three kernels tested separately.
        """
        self._back_substitution(
            t_soil_acoef=state.t_soil_acoef,
            t_soil_bcoef=state.t_soil_bcoef,
            t_soil_top=forcing.t_srf,
            t_soil_sl=state.t_soil_sl,
        )
        self._coefficients(
            t_soil_sl=state.t_soil_sl,
            vol_heat_cap=forcing.vol_heat_cap_sl,
            heat_cond=forcing.heat_cond_sl,
            dz=self._vertical_grid.dz,
            zd1=self._vertical_grid.zd1,
            delta_time=self._delta_time,
            t_soil_acoef=state.t_soil_acoef,
            t_soil_bcoef=state.t_soil_bcoef,
        )
        self._ground_heat_flux(
            t_soil_sl=state.t_soil_sl,
            t_soil_acoef=state.t_soil_acoef,
            t_soil_bcoef=state.t_soil_bcoef,
            vol_heat_cap=forcing.vol_heat_cap_sl,
            heat_cond=forcing.heat_cond_sl,
            dz=self._vertical_grid.dz,
            zd1=self._vertical_grid.zd1,
            delta_time=self._delta_time,
            grnd_hflx=state.grnd_hflx,
            hcap_grnd=state.hcap_grnd,
        )

    def aggregate(
        self,
        states: dict[str, SoilEnergyState],
        forcings: dict[str, SoilEnergyForcing],
        parent: SoilEnergyState,
    ) -> None:
        """Write the fraction-weighted average of the leaf states onto `parent`.

        Every field of the state is aggregated, matching the Fortran, which lists
        each one in the SSE interface's aggregation block
        (mo_sse_interface.f90:671-690). `parent` is read as well as written: cells no
        leaf covers keep their previous value.
        """
        first, second = self.leaves
        for field in dataclasses.fields(SoilEnergyState):
            self._aggregate(
                child_first=getattr(states[first], field.name),
                child_second=getattr(states[second], field.name),
                fract_first=forcings[first].fract,
                fract_second=forcings[second].fract,
                parent=getattr(parent, field.name),
                aggregated=getattr(parent, field.name),
            )

    def __call__(
        self,
        states: dict[str, SoilEnergyState],
        forcings: dict[str, SoilEnergyForcing],
        parent: SoilEnergyState,
    ) -> None:
        """One soil energy step: solve on every leaf, then aggregate onto the parent."""
        for tile in self.leaves:
            self.step_tile(states[tile], forcings[tile])
        self.aggregate(states, forcings, parent)
