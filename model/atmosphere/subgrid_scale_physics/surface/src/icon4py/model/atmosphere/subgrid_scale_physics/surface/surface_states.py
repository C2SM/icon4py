# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""States of the surface scheme."""

from __future__ import annotations

import dataclasses

from icon4py.model.common import (
    dtype,
    field,
    field_type_aliases as fa,
    places,
    quantities as qty,
    state,
    type_alias as ta,
)
from icon4py.model.common.dtype import Wp


@dataclasses.dataclass(frozen=True)
class SurfaceInputState:
    """Atmospheric input of the surface scheme: the lowest level of the atmosphere."""

    surface_pressure: fa.CellField[ta.wpfloat]
    """Pressure at the surface, the lowest half level (``psfc``) [Pa]."""
    temperature: fa.CellField[ta.wpfloat]
    """Air temperature at the lowest full level (``ta(nlev)``) [K]."""


class SurfaceFluxState(state.State):
    """The surface fluxes of the surface scheme: the bottom boundary of tmx's vertical diffusion."""

    evapotranspiration: field.Field[qty.Evapotranspiration, places.Cell, dtype.Float[Wp]]
    """Surface evapotranspiration flux (``evspsbl``) [kg/(m^2 s)]."""
    sensible_heat_flux: field.Field[qty.SensibleHeatFlux, places.Cell, dtype.Float[Wp]]
    """Surface sensible heat flux (``hfss``) [W/m^2]."""
    latent_heat_flux: field.Field[qty.LatentHeatFlux, places.Cell, dtype.Float[Wp]]
    """Surface latent heat flux (``hfls``) [W/m^2]."""
    u_stress: field.Field[qty.UStress, places.Cell, dtype.Float[Wp]]
    """Zonal surface wind stress (``tauu``) [N/m^2]."""
    v_stress: field.Field[qty.VStress, places.Cell, dtype.Float[Wp]]
    """Meridional surface wind stress (``tauv``) [N/m^2]."""
    q_snocpymlt: field.Field[qty.SnowCanopyMeltHeat, places.Cell, dtype.Float[Wp]]
    """Heat used to melt snow on the canopy (``q_snocpymlt``), zero off land [W/m^2]."""
    thermal_energy_flux: field.Field[qty.ThermalEnergyFlux, places.Cell, dtype.Float[Wp]]
    """Surface flux of internal energy from thermal exchange (``ufts``) [W/m^2]."""
    vapor_energy_flux: field.Field[qty.VaporEnergyFlux, places.Cell, dtype.Float[Wp]]
    """Surface flux of internal energy from vapor exchange (``ufvs``) [W/m^2]."""
