# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""The surface scheme as a typed component."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from icon4py.model.atmosphere.subgrid_scale_physics.surface import surface, surface_states
from icon4py.model.common import (
    component,
    dimension as dims,
    dtype,
    field,
    model_backends,
    places,
    quantities as qty,
    state,
)
from icon4py.model.common.dtype import Wp


if TYPE_CHECKING:
    # a type-only import: the surface scheme does not depend on the physics driver
    from icon4py.model.atmosphere.subgrid_scale_physics.physics_driver import physics_state
    from icon4py.model.atmosphere.subgrid_scale_physics.surface import config as surface_config
    from icon4py.model.common.grid import base as base_grid


class Surface(component.Component["Surface.Input", "Surface.Output"]):
    """
    The surface scheme: the surface fluxes and the surface temperature from the lowest level of
    the atmosphere. It produces no tendencies.
    """

    class Input(state.State):
        pressure_ifc: field.Field[qty.Pressure, places.CellKHalf, dtype.Float[Wp]]
        temperature: field.Field[qty.Temperature, places.CellK, dtype.Float[Wp]]

    class Output(state.State):
        evapotranspiration: field.Field[qty.Evapotranspiration, places.Cell, dtype.Float[Wp]]
        """Declared as evap in ICON."""
        sensible_heat_flux: field.Field[qty.SensibleHeatFlux, places.Cell, dtype.Float[Wp]]
        """Declared as shflx in ICON."""
        latent_heat_flux: field.Field[qty.LatentHeatFlux, places.Cell, dtype.Float[Wp]]
        """Declared as lhflx in ICON."""
        u_stress: field.Field[qty.UStress, places.Cell, dtype.Float[Wp]]
        v_stress: field.Field[qty.VStress, places.Cell, dtype.Float[Wp]]
        q_snocpymlt: field.Field[qty.SnowCanopyMeltHeat, places.Cell, dtype.Float[Wp]]
        thermal_energy_flux: field.Field[qty.ThermalEnergyFlux, places.Cell, dtype.Float[Wp]]
        """Declared as ufts in ICON."""
        vapor_energy_flux: field.Field[qty.VaporEnergyFlux, places.Cell, dtype.Float[Wp]]
        """Declared as ufvs in ICON."""
        surface_temperature: field.Field[qty.SurfaceTemperature, places.Cell, dtype.Float[Wp]]
        """Declared as ts in ICON."""

    def __init__(
        self,
        *,
        grid: base_grid.Grid,
        config: surface_config.SurfaceConfig,
        backend: model_backends.BackendLike = None,
        compute: Callable[..., None] | None = None,
    ) -> None:
        self._surface = surface.Surface(grid=grid, config=config, backend=backend)
        self._compute = self._surface.run if compute is None else compute
        self._lowest_level = dims.KDim(grid.num_levels - 1)
        self._surface_level = dims.KHalfDim(grid.num_levels)

    def run(self, input: Input, output: Output) -> Output:
        """One step of the surface scheme, from the surface pressure and the lowest-level air temperature."""
        self._compute(
            input_state=surface_states.SurfaceInputState(
                surface_pressure=input.pressure_ifc[self._surface_level],
                temperature=input.temperature[self._lowest_level],
            ),
            out=surface_states.SurfaceFluxState(
                evapotranspiration=output.evapotranspiration,
                sensible_heat_flux=output.sensible_heat_flux,
                latent_heat_flux=output.latent_heat_flux,
                u_stress=output.u_stress,
                v_stress=output.v_stress,
                q_snocpymlt=output.q_snocpymlt,
                thermal_energy_flux=output.thermal_energy_flux,
                vapor_energy_flux=output.vapor_energy_flux,
            ),
        )
        output.surface_temperature.ndarray[...] = self._surface.surface_temperature.ndarray  # type: ignore[index]  # NDArrayObject declares no __setitem__
        return output


# NOTE: temporary, replaced in part 02 (collect): `fw.collect(Surface.Input, ...)`,
# which picks the leaves by quantity.
def collect_input(state: physics_state.PhysicsState) -> Surface.Input:
    """The surface input from the physics state (no copies)."""
    return Surface.Input(pressure_ifc=state.pressure_ifc, temperature=state.temperature)
