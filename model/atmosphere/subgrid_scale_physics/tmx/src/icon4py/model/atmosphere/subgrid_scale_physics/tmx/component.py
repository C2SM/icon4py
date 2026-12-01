# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""The tmx turbulent mixing as a typed component."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

from icon4py.model.atmosphere.subgrid_scale_physics.tmx import tmx, tmx_states
from icon4py.model.common import (
    component,
    dtype,
    field,
    model_backends,
    places,
    quantities as qty,
    state,
    type_alias as ta,
)
from icon4py.model.common.dtype import Wp


if TYPE_CHECKING:
    # a type-only import: tmx does not depend on the physics driver
    from icon4py.model.atmosphere.subgrid_scale_physics.physics_driver import physics_state
    from icon4py.model.atmosphere.subgrid_scale_physics.tmx import config as tmx_config
    from icon4py.model.common import time
    from icon4py.model.common.decomposition import definitions as decomposition
    from icon4py.model.common.grid import base as base_grid, states as grid_states


class Tmx(component.Component["Tmx.Input", "Tmx.Output"]):
    """
    The tmx turbulent mixing: the tendencies of temperature, the three moist tracers it diffuses
    and the three wind components, and the turbulent viscosity and diffusivity `km` and `kh`.

    The new state tmx computes alongside the tendencies stays internal: the caller advances the
    model state from the tendencies.
    """

    # NOTE: on an in-window step on which tmx does not compute, `PhysicsProcess` hands out its
    # cached tendencies, as it does for every process and as ICON's vdf and microphysics
    # interfaces do. ICON's tmx interface instead contributes nothing on such a step; whether
    # that is intended needs investigation. No difference while tmx computes on every driver
    # step; once the tmx time step is read from the configuration, either drop this note or make
    # tmx contribute nothing on those steps.

    class Input(state.State):
        temperature: field.Field[qty.Temperature, places.CellK, dtype.Float[Wp]]
        virtual_temperature: field.Field[qty.VirtualTemperature, places.CellK, dtype.Float[Wp]]
        pressure: field.Field[qty.Pressure, places.CellK, dtype.Float[Wp]]
        u: field.Field[qty.U, places.CellK, dtype.Float[Wp]]
        v: field.Field[qty.V, places.CellK, dtype.Float[Wp]]
        w: field.Field[qty.W, places.CellKHalf, dtype.Float[Wp]]
        qv: field.Field[qty.Qv, places.CellK, dtype.Float[Wp]]
        qc: field.Field[qty.Qc, places.CellK, dtype.Float[Wp]]
        qi: field.Field[qty.Qi, places.CellK, dtype.Float[Wp]]
        qr: field.Field[qty.Qr, places.CellK, dtype.Float[Wp]]
        qs: field.Field[qty.Qs, places.CellK, dtype.Float[Wp]]
        qg: field.Field[qty.Qg, places.CellK, dtype.Float[Wp]]
        rho: field.Field[qty.Rho, places.CellK, dtype.Float[Wp]]
        air_mass: field.Field[qty.AirMass, places.CellK, dtype.Float[Wp]]
        evapotranspiration: field.Field[qty.Evapotranspiration, places.Cell, dtype.Float[Wp]]
        u_stress: field.Field[qty.UStress, places.Cell, dtype.Float[Wp]]
        v_stress: field.Field[qty.VStress, places.Cell, dtype.Float[Wp]]
        q_snocpymlt: field.Field[qty.SnowCanopyMeltHeat, places.Cell, dtype.Float[Wp]]
        thermal_energy_flux: field.Field[qty.ThermalEnergyFlux, places.Cell, dtype.Float[Wp]]
        vapor_energy_flux: field.Field[qty.VaporEnergyFlux, places.Cell, dtype.Float[Wp]]

    class Output(state.State):
        tend_temperature: field.Field[qty.TendencyOfTemperature, places.CellK, dtype.Float[Wp]]
        tend_qv: field.Field[qty.TendencyOfQv, places.CellK, dtype.Float[Wp]]
        tend_qc: field.Field[qty.TendencyOfQc, places.CellK, dtype.Float[Wp]]
        tend_qi: field.Field[qty.TendencyOfQi, places.CellK, dtype.Float[Wp]]
        tend_u: field.Field[qty.TendencyOfU, places.CellK, dtype.Float[Wp]]
        tend_v: field.Field[qty.TendencyOfV, places.CellK, dtype.Float[Wp]]
        tend_w: field.Field[qty.TendencyOfW, places.CellKHalf, dtype.Float[Wp]]
        km: field.Field[qty.ExchangeCoefficientForMomentum, places.CellK, dtype.Float[Wp]]
        kh: field.Field[qty.ExchangeCoefficientForHeat, places.CellK, dtype.Float[Wp]]

    def __init__(
        self,
        *,
        grid: base_grid.Grid,
        config: tmx_config.TmxConfig,
        metric_state: tmx_states.TmxMetricState,
        interpolation_state: tmx_states.TmxInterpolationState,
        edge_params: grid_states.EdgeParams,
        cell_params: grid_states.CellParams,
        dtime: time.RelativeTime,
        backend: model_backends.BackendLike = None,
        exchange: decomposition.ExchangeRuntime,
    ) -> None:
        self._dt_seconds = ta.wpfloat(dtime.total_seconds())
        self._tmx = tmx.Tmx(
            grid=grid,
            config=config,
            metric_state=metric_state,
            interpolation_state=interpolation_state,
            edge_params=edge_params,
            cell_params=cell_params,
            backend=backend,
            exchange=exchange,
        )
        allocator = model_backends.get_allocator(backend)
        self._diagnostic_state = state.allocate(tmx_states.TmxDiagnosticState, grid, allocator)
        self._new_state = state.allocate(tmx_states.TmxNewState, grid, allocator)

    def run(self, input: Input, output: Output) -> Output:

        self._tmx.run(
            input_state=tmx_states.TmxInputState(
                temperature=input.temperature,
                virtual_temperature=input.virtual_temperature,
                pressure=input.pressure,
                u=input.u,
                v=input.v,
                w=input.w,
                qv=input.qv,
                qc=input.qc,
                qi=input.qi,
                qr=input.qr,
                qs=input.qs,
                qg=input.qg,
                rho=input.rho,
                air_mass=input.air_mass,
            ),
            surface_flux_state=tmx_states.TmxSurfaceFluxState(
                evapotranspiration=input.evapotranspiration,
                u_stress=input.u_stress,
                v_stress=input.v_stress,
                q_snocpymlt=input.q_snocpymlt,
                thermal_energy_flux=input.thermal_energy_flux,
                vapor_energy_flux=input.vapor_energy_flux,
            ),
            diagnostic_state=dataclasses.replace(
                self._diagnostic_state, km=output.km, kh=output.kh
            ),
            tendency_state=tmx_states.TmxTendencyState(
                tend_temperature=output.tend_temperature,
                tend_qv=output.tend_qv,
                tend_qc=output.tend_qc,
                tend_qi=output.tend_qi,
                tend_u=output.tend_u,
                tend_v=output.tend_v,
                tend_w=output.tend_w,
            ),
            new_state=self._new_state,
            dtime=self._dt_seconds,
        )
        return output


# NOTE: temporary, replaced in part 02 (collect): `collect(Tmx.Input, ...)`,
# which picks the leaves by quantity.
def collect_input(state: physics_state.PhysicsState) -> Tmx.Input:
    """
    The tmx input from the physics state (no copies).

    The air mass is the one the driver hands to the physics, and the surface fluxes are the
    surface process's output: without either the physics state cannot feed tmx.
    """
    return Tmx.Input(
        temperature=state.temperature,
        virtual_temperature=state.virtual_temperature,
        pressure=state.pressure,
        u=state.u,
        v=state.v,
        w=state.w,
        qv=state.qv,
        qc=state.qc,
        qi=state.qi,
        qr=state.qr,
        qs=state.qs,
        qg=state.qg,
        rho=state.rho,
        air_mass=field.require(state.air_mass, "air_mass"),
        evapotranspiration=field.require(state.evapotranspiration, "evapotranspiration"),
        u_stress=field.require(state.u_stress, "u_stress"),
        v_stress=field.require(state.v_stress, "v_stress"),
        q_snocpymlt=field.require(state.q_snocpymlt, "q_snocpymlt"),
        thermal_energy_flux=field.require(state.thermal_energy_flux, "thermal_energy_flux"),
        vapor_energy_flux=field.require(state.vapor_energy_flux, "vapor_energy_flux"),
    )
