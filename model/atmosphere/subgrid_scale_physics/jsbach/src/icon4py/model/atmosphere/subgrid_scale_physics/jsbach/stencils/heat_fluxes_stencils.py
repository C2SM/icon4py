# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
import gt4py.next as gtx

from icon4py.model.common import field_type_aliases as fa
from icon4py.model.common.constants import PhysicsConstants
from icon4py.model.common.dimension import CellDim
from icon4py.model.common.math.operators import _compute_weighted_sum_on_cell
from icon4py.model.common.type_alias import wpfloat


@gtx.field_operator
def _compute_sensible_heat_flux(
    air_temperature: fa.CellField[wpfloat],
    static_energy: fa.CellField[wpfloat],
    heat_conductance: fa.CellField[wpfloat],
) -> fa.CellField[wpfloat]:
    return heat_conductance * (PhysicsConstants.cvd * air_temperature - static_energy)


@gtx.field_operator
def _compute_land_heat_fluxes(
    air_temperature: fa.CellField[wpfloat],
    static_energy: fa.CellField[wpfloat],
    heat_conductance: fa.CellField[wpfloat],
    evapotranspiration: fa.CellField[wpfloat],
    potential_evaporation: fa.CellField[wpfloat],
    snow_fraction: fa.CellField[wpfloat],
) -> tuple[fa.CellField[wpfloat], fa.CellField[wpfloat]]:
    return (
        PhysicsConstants.lh_vaporise * evapotranspiration
        + (PhysicsConstants.lh_sublimate - PhysicsConstants.lh_vaporise)
        * snow_fraction
        * potential_evaporation,
        _compute_sensible_heat_flux(air_temperature, static_energy, heat_conductance),
    )


@gtx.field_operator
def _compute_lake_heat_fluxes(
    air_temperature: fa.CellField[wpfloat],
    water_static_energy: fa.CellField[wpfloat],
    ice_static_energy: fa.CellField[wpfloat],
    heat_conductance: fa.CellField[wpfloat],
    water_evaporation: fa.CellField[wpfloat],
    ice_evaporation: fa.CellField[wpfloat],
    ice_fraction: fa.CellField[wpfloat],
) -> tuple[
    fa.CellField[wpfloat],
    fa.CellField[wpfloat],
    fa.CellField[wpfloat],
    fa.CellField[wpfloat],
    fa.CellField[wpfloat],
    fa.CellField[wpfloat],
]:
    water_latent = PhysicsConstants.lh_vaporise * water_evaporation
    ice_latent = PhysicsConstants.lh_sublimate * ice_evaporation
    water_sensible = _compute_sensible_heat_flux(
        air_temperature, water_static_energy, heat_conductance
    )
    ice_sensible = _compute_sensible_heat_flux(air_temperature, ice_static_energy, heat_conductance)
    water_fraction = wpfloat("1.0") - ice_fraction
    return (
        water_latent,
        ice_latent,
        _compute_weighted_sum_on_cell(water_latent, ice_latent, water_fraction, ice_fraction),
        water_sensible,
        ice_sensible,
        _compute_weighted_sum_on_cell(water_sensible, ice_sensible, water_fraction, ice_fraction),
    )


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def compute_land_heat_fluxes(
    air_temperature: fa.CellField[wpfloat],
    static_energy: fa.CellField[wpfloat],
    heat_conductance: fa.CellField[wpfloat],
    evapotranspiration: fa.CellField[wpfloat],
    potential_evaporation: fa.CellField[wpfloat],
    snow_fraction: fa.CellField[wpfloat],
    latent_heat_flux: fa.CellField[wpfloat],
    sensible_heat_flux: fa.CellField[wpfloat],
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
) -> None:
    _compute_land_heat_fluxes(
        air_temperature=air_temperature,
        static_energy=static_energy,
        heat_conductance=heat_conductance,
        evapotranspiration=evapotranspiration,
        potential_evaporation=potential_evaporation,
        snow_fraction=snow_fraction,
        out=(latent_heat_flux, sensible_heat_flux),
        domain={CellDim: (horizontal_start, horizontal_end)},
    )


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def compute_lake_heat_fluxes(
    air_temperature: fa.CellField[wpfloat],
    water_static_energy: fa.CellField[wpfloat],
    ice_static_energy: fa.CellField[wpfloat],
    heat_conductance: fa.CellField[wpfloat],
    water_evaporation: fa.CellField[wpfloat],
    ice_evaporation: fa.CellField[wpfloat],
    ice_fraction: fa.CellField[wpfloat],
    water_latent_heat_flux: fa.CellField[wpfloat],
    ice_latent_heat_flux: fa.CellField[wpfloat],
    latent_heat_flux: fa.CellField[wpfloat],
    water_sensible_heat_flux: fa.CellField[wpfloat],
    ice_sensible_heat_flux: fa.CellField[wpfloat],
    sensible_heat_flux: fa.CellField[wpfloat],
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
) -> None:
    _compute_lake_heat_fluxes(
        air_temperature=air_temperature,
        water_static_energy=water_static_energy,
        ice_static_energy=ice_static_energy,
        heat_conductance=heat_conductance,
        water_evaporation=water_evaporation,
        ice_evaporation=ice_evaporation,
        ice_fraction=ice_fraction,
        out=(
            water_latent_heat_flux,
            ice_latent_heat_flux,
            latent_heat_flux,
            water_sensible_heat_flux,
            ice_sensible_heat_flux,
            sensible_heat_flux,
        ),
        domain={CellDim: (horizontal_start, horizontal_end)},
    )
