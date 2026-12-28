# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""Constructors of the land states from the savepoints, and the comparison with them."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from icon4py.model.atmosphere.subgrid_scale_physics.jsbach import jsbach_states
from icon4py.model.testing import definitions, test_utils


if TYPE_CHECKING:
    from collections.abc import Mapping

    import gt4py.next as gtx
    import gt4py.next.typing as gtx_typing

    from icon4py.model.common.grid import icon as icon_grid_
    from icon4py.model.testing import serialbox as sb


NUM_LAYERS = 5
"""Number of soil layers and of snow layers in the archive."""

TILES = {"lake": "lake", "glacier": "glac", "vegetation": "veg"}
"""The names of the tiles in the archive."""

# The land is called twice on the first date: ICON first calls it with a time step of 1 s
STEPS = [
    (definitions.Experiments.EXCLAIM_UNCOUPLED_AES, date, initial_call)
    for date in definitions.Experiments.EXCLAIM_UNCOUPLED_AES.dates
    for initial_call in (
        (True, False)
        if date == definitions.Experiments.EXCLAIM_UNCOUPLED_AES.dates[0]
        else (False,)
    )
]


def allocate[S](
    cls: type[S], icon_grid: icon_grid_.IconGrid, allocator: gtx_typing.Allocator | None
) -> S:
    return jsbach_states.allocate(
        cls, num_cells=icon_grid.num_cells, num_layers=NUM_LAYERS, allocator=allocator
    )


def construct_forcing(entry: sb.JsbachEntrySavepoint) -> jsbach_states.AtmosphericForcing:
    return jsbach_states.AtmosphericForcing(
        temperature=entry.a2l_t_air(),
        specific_humidity=entry.a2l_q_air(),
        wind_speed=entry.a2l_wind_air(),
        wind_speed_10m=entry.a2l_wind_10m(),
        pressure=entry.a2l_press_air(),
        surface_pressure=entry.a2l_press_srf(),
        surface_air_density=entry.a2l_rho_srf(),
        lowest_level_height=entry.a2l_dz_srf(),
        rain=entry.a2l_rain(),
        snow=entry.a2l_snow(),
        longwave_down=entry.a2l_lw_srf_down(),
        visible_down=entry.a2l_swvis_srf_down(),
        near_infrared_down=entry.a2l_swnir_srf_down(),
        photosynthetically_active_down=entry.a2l_swpar_srf_down(),
    )


def construct_soil_layers(entry: sb.JsbachEntrySavepoint) -> jsbach_states.SoilLayers:
    return jsbach_states.SoilLayers(
        soil_layer_thickness=entry.soil_depth_energy_dz(),
        snow_layer_thickness=entry.snow_depth_energy_dz(),
    )


def construct_vegetation_parameters(
    entry: sb.JsbachEntrySavepoint,
) -> jsbach_states.VegetationParameters:
    return jsbach_states.VegetationParameters(
        soil_layer_thickness=entry.hydro_soil_depth_sl(),
        root_layer_thickness=entry.hydro_root_depth_sl(),
        soil_depth=entry.hydro_soil_depth(),
        porosity=entry.hydro_vol_porosity(),
        field_capacity=entry.hydro_vol_field_cap(),
        wilting_point=entry.hydro_vol_p_wilt(),
        residual_water=entry.hydro_vol_wres(),
        saturated_conductivity=entry.hydro_hyd_cond_sat(),
        saturated_matric_potential=entry.hydro_matric_pot(),
        clapp_hornberger_exponent=entry.hydro_bclapp(),
        pore_size_index=entry.hydro_pore_size_index(),
        dry_soil_heat_capacity=entry.sse_vol_heat_cap(),
        dry_soil_heat_conductivity=entry.sse_heat_cond(),
        orography_stddev=entry.hydro_oro_stddev(),
        steepness=entry.hydro_steepness(),
        momentum_roughness_length=entry.turb_rough_m(),
        background_albedo=entry.rad_alb_background(),
        forest_fraction=entry.pheno_fract_forest(),
        max_vegetation_fraction=entry.pheno_fract_fpc_max(),
        monthly_leaf_area_index=entry.pheno_lai_mon(),
        monthly_vegetation_fraction=entry.pheno_fract_fpc_mon(),
    )


def _land_fields(
    savepoint: sb.JsbachEntrySavepoint | sb.JsbachExitSavepoint,
) -> dict[str, gtx.Field]:
    return dict(
        surface_temperature=savepoint.seb_t(),
        ground_snow_fraction=savepoint.hydro_fract_snow_soil(),
        ground_heat_flux=savepoint.sse_grnd_hflx(),
        ground_heat_capacity=savepoint.sse_hcap_grnd(),
        air_humidity_factor=savepoint.turb_fact_q_air(),
        surface_humidity_factor=savepoint.turb_fact_qsat_srf(),
        visible_albedo=savepoint.rad_alb_vis(),
        near_infrared_albedo=savepoint.rad_alb_nir(),
        soil_temperature=savepoint.sse_t_soil_sl(),
        soil_temperature_acoef=savepoint.sse_t_soil_acoef(),
        soil_temperature_bcoef=savepoint.sse_t_soil_bcoef(),
    )


def construct_glacier_state(
    savepoint: sb.JsbachEntrySavepoint | sb.JsbachExitSavepoint,
) -> jsbach_states.GlacierState:
    return jsbach_states.GlacierState(
        **_land_fields(savepoint), glacier_water=savepoint.hydro_weq_glac()
    )


def construct_vegetation_state(
    savepoint: sb.JsbachEntrySavepoint | sb.JsbachExitSavepoint,
) -> jsbach_states.VegetationState:
    return jsbach_states.VegetationState(
        **_land_fields(savepoint),
        transpiration_humidity_factor=savepoint.turb_fact_qsat_trans_srf(),
        residual_phase_change_heat=savepoint.hydro_le_pc_remain(),
        skin_water=savepoint.hydro_wtr_skin(),
        canopy_snow=savepoint.hydro_weq_snow_can(),
        ground_snow=savepoint.hydro_weq_snow_soil(),
        snow_density=savepoint.hydro_snow_soil_dens(),
        soil_water=savepoint.hydro_wtr_soil_sl(),
        soil_ice=savepoint.hydro_ice_soil_sl(),
        max_supercooled_water=savepoint.hydro_wtr_soil_pot_scool_sl(),
        snow_layer_thickness=savepoint.sse_snow_depth_sl(),
        snow_temperature=savepoint.sse_t_snow(),
        snow_temperature_acoef=savepoint.sse_t_snow_acoef(),
        snow_temperature_bcoef=savepoint.sse_t_snow_bcoef(),
    )


def construct_lake_state(
    savepoint: sb.JsbachEntrySavepoint | sb.JsbachExitSavepoint,
) -> jsbach_states.LakeState:
    return jsbach_states.LakeState(
        surface_temperature=savepoint.seb_t_unfilt(),
        water_temperature=savepoint.seb_t_lwtr(),
        ice_temperature=savepoint.seb_t_lice(),
        ice_fraction=savepoint.seb_fract_lice(),
        ice_thickness=savepoint.seb_depth_lice(),
        ice_snow=savepoint.hydro_weq_snow_lice(),
        ice_conductive_heat_flux=savepoint.seb_hflx_cond_ice(),
        ice_formation_heat_flux=savepoint.seb_hflx_form_ice(),
        ice_melt_heat_flux=savepoint.seb_hflx_melt_lice(),
        water_latent_heat_flux=savepoint.seb_latent_hflx_wtr(),
        ice_latent_heat_flux=savepoint.seb_latent_hflx_ice(),
        water_sensible_heat_flux=savepoint.seb_sensible_hflx_wtr(),
        ice_sensible_heat_flux=savepoint.seb_sensible_hflx_ice(),
        ice_albedo=savepoint.rad_albedo_lice(),
        albedo=savepoint.rad_alb_vis(),
    )


def construct_tile_states(
    savepoints: Mapping[str, sb.JsbachEntrySavepoint | sb.JsbachExitSavepoint],
) -> jsbach_states.TileStates:
    return jsbach_states.TileStates(
        lake=construct_lake_state(savepoints["lake"]),
        glacier=construct_glacier_state(savepoints["glacier"]),
        vegetation=construct_vegetation_state(savepoints["vegetation"]),
    )


def construct_average_surface_fields(exit_: sb.JsbachExitSavepoint) -> jsbach_states.SurfaceFields:
    """Read the averages over the land tiles, which only the savepoint of the box tile has."""
    return jsbach_states.SurfaceFields(
        surface_temperature=exit_.seb_t(),
        radiative_temperature_pow4=exit_.seb_t_rad4(),
        effective_temperature_pow4=exit_.seb_t_eff4(),
        saturation_humidity=exit_.seb_qsat_star(),
        visible_albedo=exit_.rad_alb_vis(),
        near_infrared_albedo=exit_.rad_alb_nir(),
        momentum_roughness_length=exit_.turb_rough_m(),
        momentum_drag_coefficient=exit_.turb_km(),
        heat_drag_coefficient=exit_.turb_kh(),
        heat_interpolation_factor_2m=exit_.turb_interp_fac_2m(),
        temperature_interpolation_term=exit_.turb_interp_fac_tsfc(),
        momentum_interpolation_factor_10m=exit_.turb_interp_fac_10m(),
        evapotranspiration=exit_.hydro_evapotrans(),
        latent_heat_flux=exit_.seb_latent_hflx(),
        sensible_heat_flux=exit_.seb_sensible_hflx(),
        canopy_snow_melt_heat=exit_.hydro_q_snocpymlt(),
    )


def construct_phenology(exit_: sb.JsbachPhenologyExitSavepoint) -> jsbach_states.Phenology:
    return jsbach_states.Phenology(
        leaf_area_index=exit_.pheno_lai(), vegetation_fraction=exit_.pheno_fract_fpc()
    )


def construct_surface_exchange(
    exit_: sb.JsbachSurfaceLayerExitSavepoint,
    momentum_roughness_length: gtx.Field,
) -> jsbach_states.SurfaceExchange:
    """The roughness length for momentum is an input on the vegetation tile."""
    return jsbach_states.SurfaceExchange(
        momentum_drag_coefficient=exit_.turb_km(),
        heat_drag_coefficient=exit_.turb_kh(),
        heat_conductance=exit_.turb_ch(),
        heat_interpolation_factor_2m=exit_.turb_interp_fac_2m(),
        momentum_interpolation_factor_10m=exit_.turb_interp_fac_10m(),
        momentum_roughness_length=momentum_roughness_length,
        heat_roughness_length=exit_.turb_rough_h(),
    )


def construct_soil_properties(
    exit_: sb.JsbachSoilPropertiesExitSavepoint,
) -> jsbach_states.SoilProperties:
    return jsbach_states.SoilProperties(
        porosity=exit_.hydro_vol_porosity_sl(),
        field_capacity=exit_.hydro_vol_field_cap_sl(),
        wilting_point=exit_.hydro_vol_p_wilt_sl(),
        residual_water=exit_.hydro_vol_wres_sl(),
        saturated_conductivity=exit_.hydro_hyd_cond_sat_sl(),
        saturated_matric_potential=exit_.hydro_matric_pot_sl(),
        clapp_hornberger_exponent=exit_.hydro_bclapp_sl(),
        pore_size_index=exit_.hydro_pore_size_index_sl(),
    )


def construct_vegetation_fractions(
    exit_: sb.JsbachWetFractionsExitSavepoint,
) -> jsbach_states.VegetationFractions:
    return jsbach_states.VegetationFractions(
        ground_snow=exit_.hydro_fract_snow_soil(),
        canopy_snow=exit_.hydro_fract_snow_can(),
        skin_water=exit_.hydro_fract_skin(),
    )


def construct_land_balance(
    exit_: sb.JsbachEnergyBalanceExitSavepoint, temperature: sb.JsbachTemperatureExitSavepoint
) -> jsbach_states.LandBalance:
    """The radiative temperature is only written at the end of the step."""
    return jsbach_states.LandBalance(
        saturation_humidity=exit_.seb_qsat_star(),
        effective_temperature_pow4=exit_.seb_t_eff4(),
        radiative_temperature_pow4=temperature.seb_t_rad4(),
        temperature_interpolation_term=exit_.turb_interp_fac_tsfc(),
        static_energy=exit_.seb_s_star(),
        ground_temperature=exit_.seb_t_srf(),
        phase_change_heat=exit_.seb_le_phase_change(),
    )


def _surface_fluxes(
    evaporation: sb.JsbachEvaporationExitSavepoint, heat_fluxes: sb.JsbachHeatFluxesExitSavepoint
) -> dict[str, gtx.Field]:
    return dict(
        evapotranspiration=evaporation.hydro_evapotrans(),
        potential_evaporation=evaporation.hydro_evapopot(),
        latent_heat_flux=heat_fluxes.seb_latent_hflx(),
        sensible_heat_flux=heat_fluxes.seb_sensible_hflx(),
    )


def construct_surface_fluxes(
    evaporation: sb.JsbachEvaporationExitSavepoint, heat_fluxes: sb.JsbachHeatFluxesExitSavepoint
) -> jsbach_states.SurfaceFluxes:
    return jsbach_states.SurfaceFluxes(**_surface_fluxes(evaporation, heat_fluxes))


def construct_vegetation_fluxes(
    evaporation: sb.JsbachEvaporationExitSavepoint, heat_fluxes: sb.JsbachHeatFluxesExitSavepoint
) -> jsbach_states.VegetationFluxes:
    return jsbach_states.VegetationFluxes(
        **_surface_fluxes(evaporation, heat_fluxes),
        transpiration=evaporation.hydro_transpiration(),
    )


def construct_lake_fluxes(
    evaporation: sb.JsbachEvaporationExitSavepoint, heat_fluxes: sb.JsbachHeatFluxesExitSavepoint
) -> jsbach_states.LakeFluxes:
    return jsbach_states.LakeFluxes(
        **_surface_fluxes(evaporation, heat_fluxes),
        water_evaporation=evaporation.hydro_evapo_wtr(),
        ice_evaporation=evaporation.hydro_evapo_ice(),
    )


def construct_vegetation_surface_water(
    savepoint: sb.JsbachSurfaceHydrologyExitSavepoint,
) -> jsbach_states.VegetationSurfaceWater:
    return jsbach_states.VegetationSurfaceWater(
        canopy_snow_melt_heat=savepoint.hydro_q_snocpymlt(),
        surface_runoff=savepoint.hydro_runoff(),
        infiltration=savepoint.hydro_infilt(),
        soil_evaporation=savepoint.hydro_evapotrans_soil(),
        evaporation_deficit=savepoint.hydro_evapo_deficit(),
        residual_phase_change_heat=savepoint.hydro_le_pc_remain(),
    )


def construct_soil_water_phases(
    savepoint: sb.JsbachSoilEnergyExitSavepoint,
) -> jsbach_states.SoilWaterPhases:
    return jsbach_states.SoilWaterPhases(
        soil_water=savepoint.hydro_wtr_soil_sl(),
        soil_ice=savepoint.hydro_ice_soil_sl(),
    )


def assert_fields_on_tile(
    fields: dict[str, tuple[gtx.Field, gtx.Field, float, float]],
    *,
    tile_fraction: gtx.Field,
    owner_mask: np.ndarray,
) -> None:
    """
    Compare `(computed, reference, atol, rtol)` by name on the owned cells that have the tile.

    ICON does not compute the halo, and cells without the tile hold missing values.
    """
    compared = owner_mask & (tile_fraction.asnumpy() > 0.0)
    assert compared.any()
    for name, (computed, reference, atol, rtol) in fields.items():
        test_utils.assert_dallclose(
            computed.asnumpy()[compared],
            reference.asnumpy()[compared],
            atol=atol,
            rtol=rtol,
            err_msg=name,
        )
