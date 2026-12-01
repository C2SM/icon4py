# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""What the physics driver offers its processes each step."""

from typing import Final

from icon4py.model.common import dtype, field, places, quantities as qty, quantity, state, time
from icon4py.model.common.dtype import Wp


# NOTE: temporary, replaced in part 02 (collect): the processes collect from the physics
# driver's `Input`, its `Diagnostics` and the other processes' `Output` directly, and the
# physics state goes.
class PhysicsState(state.State):
    """
    The state the physics processes read and advance in one step (ICON's dyn2phy).

    Every field leaf is a view, no copies: onto the driver's input (the prognostics and the
    air mass), onto its output (w, the tracers and the diagnostics), or, for the surface
    fluxes, onto the output of the surface process. `step_start` is derived from the input instead: the end of
    the step being integrated less its length.

    The coupling is sequential, as in ICON AES: after each process the driver adds its
    tendencies to the temperature, u, v, w and the tracers in place, so the next process reads
    the advanced values. The virtual temperature and the pressure stay at step start. Each
    process picks its component's input from here by hand (its `collect_input`); its time
    control reads `step_start`.
    """

    vn: field.Field[qty.Vn, places.EdgeK, dtype.Float[Wp]]
    w: field.Field[qty.W, places.CellKHalf, dtype.Float[Wp]]
    exner: field.Field[qty.Exner, places.CellK, dtype.Float[Wp]]
    theta_v: field.Field[qty.ThetaV, places.CellK, dtype.Float[Wp]]
    rho: field.Field[qty.Rho, places.CellK, dtype.Float[Wp]]
    qv: field.Field[qty.Qv, places.CellK, dtype.Float[Wp]]
    qc: field.Field[qty.Qc, places.CellK, dtype.Float[Wp]]
    qi: field.Field[qty.Qi, places.CellK, dtype.Float[Wp]]
    qr: field.Field[qty.Qr, places.CellK, dtype.Float[Wp]]
    qs: field.Field[qty.Qs, places.CellK, dtype.Float[Wp]]
    qg: field.Field[qty.Qg, places.CellK, dtype.Float[Wp]]
    temperature: field.Field[qty.Temperature, places.CellK, dtype.Float[Wp]]
    virtual_temperature: field.Field[qty.VirtualTemperature, places.CellK, dtype.Float[Wp]]
    pressure: field.Field[qty.Pressure, places.CellK, dtype.Float[Wp]]
    pressure_ifc: field.Field[qty.Pressure, places.CellKHalf, dtype.Float[Wp]]
    u: field.Field[qty.U, places.CellK, dtype.Float[Wp]]
    v: field.Field[qty.V, places.CellK, dtype.Float[Wp]]
    air_mass: field.Field[qty.AirMass, places.CellK, dtype.Float[Wp]] | None = None
    evapotranspiration: field.Field[qty.Evapotranspiration, places.Cell, dtype.Float[Wp]] | None = (
        None
    )
    sensible_heat_flux: field.Field[qty.SensibleHeatFlux, places.Cell, dtype.Float[Wp]] | None = (
        None
    )
    latent_heat_flux: field.Field[qty.LatentHeatFlux, places.Cell, dtype.Float[Wp]] | None = None
    u_stress: field.Field[qty.UStress, places.Cell, dtype.Float[Wp]] | None = None
    v_stress: field.Field[qty.VStress, places.Cell, dtype.Float[Wp]] | None = None
    q_snocpymlt: field.Field[qty.SnowCanopyMeltHeat, places.Cell, dtype.Float[Wp]] | None = None
    thermal_energy_flux: field.Field[qty.ThermalEnergyFlux, places.Cell, dtype.Float[Wp]] | None = (
        None
    )
    vapor_energy_flux: field.Field[qty.VaporEnergyFlux, places.Cell, dtype.Float[Wp]] | None = None
    step_start: time.AbsoluteTime


# NOTE: temporary, replaced in part 02 (collect): goes with the physics state.
# Process outputs which are read by other processes through the physics state,
# e.g. surface outputs read by tmx
COMPUTED_BY_PROCESSES: Final[frozenset[type[quantity.Quantity]]] = frozenset(
    {
        qty.Evapotranspiration,
        qty.SensibleHeatFlux,
        qty.LatentHeatFlux,
        qty.UStress,
        qty.VStress,
        qty.SnowCanopyMeltHeat,
        qty.ThermalEnergyFlux,
        qty.VaporEnergyFlux,
    }
)
