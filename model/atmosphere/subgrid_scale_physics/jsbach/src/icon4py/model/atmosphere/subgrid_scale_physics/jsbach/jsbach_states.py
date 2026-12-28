# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""
States of the land scheme.

Every tile type has its own set of fields on all cells. The columns are 1D in the vertical:
soil and snow use `KDim`, counted downwards from the surface, with their own number of layers.
"""

from __future__ import annotations

import dataclasses
import typing

import gt4py.next as gtx

from icon4py.model.common import dimension as dims, field_type_aliases as fa, type_alias as ta


if typing.TYPE_CHECKING:
    import gt4py.next.typing as gtx_typing


@dataclasses.dataclass(frozen=True)
class AtmosphericForcing:
    """The lowest level of the atmosphere and the fluxes from above, the same for all tiles."""

    temperature: fa.CellField[ta.wpfloat]
    """Declared as `t_air` in ICON [K]."""
    specific_humidity: fa.CellField[ta.wpfloat]
    """Declared as `q_air` in ICON [kg/kg]."""
    wind_speed: fa.CellField[ta.wpfloat]
    """Relative to the surface, with a lower limit. Declared as `wind_air` in ICON [m/s]."""
    wind_speed_10m: fa.CellField[ta.wpfloat]
    """Of the step before. Declared as `wind_10m` in ICON [m/s]."""
    pressure: fa.CellField[ta.wpfloat]
    """Declared as `press_air` in ICON [Pa]."""
    surface_pressure: fa.CellField[ta.wpfloat]
    """Declared as `press_srf` in ICON [Pa]."""
    surface_air_density: fa.CellField[ta.wpfloat]
    """Declared as `rho_srf` in ICON [kg/m^3]."""
    lowest_level_height: fa.CellField[ta.wpfloat]
    """Of the lowest full level above the surface. Declared as `dz_srf` in ICON [m]."""
    rain: fa.CellField[ta.wpfloat]
    """Flux at the surface [kg/(m^2 s)]."""
    snow: fa.CellField[ta.wpfloat]
    """Flux at the surface [kg/(m^2 s)]."""
    longwave_down: fa.CellField[ta.wpfloat]
    """Declared as `lw_srf_down` in ICON [W/m^2]."""
    visible_down: fa.CellField[ta.wpfloat]
    """Declared as `swvis_srf_down` in ICON [W/m^2]."""
    near_infrared_down: fa.CellField[ta.wpfloat]
    """Declared as `swnir_srf_down` in ICON [W/m^2]."""
    photosynthetically_active_down: fa.CellField[ta.wpfloat]
    """Declared as `swpar_srf_down` in ICON [W/m^2]."""


@dataclasses.dataclass(frozen=True)
class SoilLayers:
    """The nominal soil and snow layers, the same in all columns."""

    soil_layer_thickness: fa.KField[ta.wpfloat]
    """Declared as `soil_depth_energy%dz` and `soil_depth_water%dz` in ICON [m]."""
    snow_layer_thickness: fa.KField[ta.wpfloat]
    """Thickness of a full layer. Declared as `snow_depth_energy%dz` in ICON [m]."""


@dataclasses.dataclass(frozen=True)
class VegetationParameters:
    """The parameters of soil and vegetation, constant in time."""

    # Soil layers
    soil_layer_thickness: fa.CellKField[ta.wpfloat]
    """Above the bedrock. Declared as `soil_depth_sl` in ICON [m]."""
    root_layer_thickness: fa.CellKField[ta.wpfloat]
    """Part of the soil layer with roots. Declared as `root_depth_sl` in ICON [m]."""
    # Columns
    soil_depth: fa.CellField[ta.wpfloat]
    """Down to the bedrock [m]."""
    porosity: fa.CellField[ta.wpfloat]
    """Declared as `vol_porosity` in ICON [m/m]."""
    field_capacity: fa.CellField[ta.wpfloat]
    """Declared as `vol_field_cap` in ICON [m/m]."""
    wilting_point: fa.CellField[ta.wpfloat]
    """Declared as `vol_p_wilt` in ICON [m/m]."""
    residual_water: fa.CellField[ta.wpfloat]
    """Declared as `vol_wres` in ICON [m/m]."""
    saturated_conductivity: fa.CellField[ta.wpfloat]
    """Declared as `hyd_cond_sat` in ICON [m/s]."""
    saturated_matric_potential: fa.CellField[ta.wpfloat]
    """Declared as `matric_pot` in ICON [m]."""
    clapp_hornberger_exponent: fa.CellField[ta.wpfloat]
    """Declared as `bclapp` in ICON."""
    pore_size_index: fa.CellField[ta.wpfloat]
    dry_soil_heat_capacity: fa.CellField[ta.wpfloat]
    """Of the solid soil. Declared as `vol_heat_cap` in ICON [J/(m^3 K)]."""
    dry_soil_heat_conductivity: fa.CellField[ta.wpfloat]
    """Of the solid soil. Declared as `heat_cond` in ICON [W/(m K)]."""
    orography_stddev: fa.CellField[ta.wpfloat]
    """Declared as `oro_stddev` in ICON [m]."""
    steepness: fa.CellField[ta.wpfloat]
    """Shape parameter of the distribution of the subgrid slopes."""
    momentum_roughness_length: fa.CellField[ta.wpfloat]
    """Declared as `rough_m` in ICON [m]."""
    background_albedo: fa.CellField[ta.wpfloat]
    """Without snow. Declared as `alb_background` in ICON."""
    forest_fraction: fa.CellField[ta.wpfloat]
    """Declared as `fract_forest` in ICON."""
    max_vegetation_fraction: fa.CellField[ta.wpfloat]
    """Declared as `fract_fpc_max` in ICON."""
    # Months on `KDim`: December before the year, the 12 months, January after it
    monthly_leaf_area_index: fa.CellKField[ta.wpfloat]
    """Declared as `lai_mon` in ICON."""
    monthly_vegetation_fraction: fa.CellKField[ta.wpfloat]
    """Declared as `fract_fpc_mon` in ICON."""


# Kept from one time step to the next


@dataclasses.dataclass(frozen=True)
class LandState:
    """The fields that a glacier tile and a vegetation tile keep from one step to the next."""

    surface_temperature: fa.CellField[ta.wpfloat]
    """Declared as `t` and `t_unfilt` in ICON, which are the same with tmx [K]."""
    ground_snow_fraction: fa.CellField[ta.wpfloat]
    """Declared as `fract_snow_soil` in ICON."""
    ground_heat_flux: fa.CellField[ta.wpfloat]
    """Upwards, into the top layer. Declared as `grnd_hflx` in ICON [W/m^2]."""
    ground_heat_capacity: fa.CellField[ta.wpfloat]
    """Declared as `hcap_grnd` in ICON [J/(m^2 K)]."""
    air_humidity_factor: fa.CellField[ta.wpfloat]
    """Scales the air humidity in the evapotranspiration. Declared as `fact_q_air` in ICON."""
    surface_humidity_factor: fa.CellField[ta.wpfloat]
    """Scales the saturation humidity of the surface. Declared as `fact_qsat_srf` in ICON."""
    visible_albedo: fa.CellField[ta.wpfloat]
    """Declared as `alb_vis` and `alb_vis_lnd` in ICON."""
    near_infrared_albedo: fa.CellField[ta.wpfloat]
    """Declared as `alb_nir` and `alb_nir_lnd` in ICON."""
    soil_temperature: fa.CellKField[ta.wpfloat]
    """Declared as `t_soil_sl` in ICON [K]."""
    soil_temperature_acoef: fa.CellKField[ta.wpfloat]
    """Richtmyer-Morton coefficient of the next step. Declared as `t_soil_acoef` in ICON [K]."""
    soil_temperature_bcoef: fa.CellKField[ta.wpfloat]
    """Richtmyer-Morton coefficient of the next step. Declared as `t_soil_bcoef` in ICON."""


@dataclasses.dataclass(frozen=True)
class GlacierState(LandState):
    """The fields that a glacier tile keeps from one step to the next."""

    glacier_water: fa.CellField[ta.wpfloat]
    """Water equivalent of ice and snow. Declared as `weq_glac` in ICON [m]."""


@dataclasses.dataclass(frozen=True)
class VegetationState(LandState):
    """The fields that a vegetation tile keeps from one step to the next."""

    transpiration_humidity_factor: fa.CellField[ta.wpfloat]
    """Transpiration part of the surface factor. Declared as `fact_qsat_trans_srf` in ICON."""
    residual_phase_change_heat: fa.CellField[ta.wpfloat]
    """Left over from freezing and melting. Declared as `le_pc_remain` in ICON [J/m^2]."""
    skin_water: fa.CellField[ta.wpfloat]
    """On soil and leaves. Declared as `wtr_skin` in ICON [m]."""
    canopy_snow: fa.CellField[ta.wpfloat]
    """Water equivalent. Declared as `weq_snow_can` in ICON [m]."""
    ground_snow: fa.CellField[ta.wpfloat]
    """Water equivalent. Declared as `weq_snow_soil` in ICON [m]."""
    snow_density: fa.CellField[ta.wpfloat]
    """Declared as `snow_soil_dens` in ICON [kg/m^3]."""
    soil_water: fa.CellKField[ta.wpfloat]
    """Liquid. Declared as `wtr_soil_sl` in ICON [m]."""
    soil_ice: fa.CellKField[ta.wpfloat]
    """Thickness of the ice, not water equivalent. Declared as `ice_soil_sl` in ICON [m]."""
    max_supercooled_water: fa.CellKField[ta.wpfloat]
    """Declared as `wtr_soil_pot_scool_sl` in ICON [m]."""
    snow_layer_thickness: fa.CellKField[ta.wpfloat]
    """Declared as `snow_depth_sl` in ICON [m]."""
    snow_temperature: fa.CellKField[ta.wpfloat]
    """Declared as `t_snow` in ICON [K]."""
    snow_temperature_acoef: fa.CellKField[ta.wpfloat]
    """Richtmyer-Morton coefficient of the next step. Declared as `t_snow_acoef` in ICON [K]."""
    snow_temperature_bcoef: fa.CellKField[ta.wpfloat]
    """Richtmyer-Morton coefficient of the next step. Declared as `t_snow_bcoef` in ICON."""


@dataclasses.dataclass(frozen=True)
class LakeState:
    """The fields that a lake tile keeps from one step to the next."""

    surface_temperature: fa.CellField[ta.wpfloat]
    """Average of water and ice. Declared as `t` and `t_unfilt` in ICON [K]."""
    water_temperature: fa.CellField[ta.wpfloat]
    """Declared as `t_lwtr` in ICON [K]."""
    ice_temperature: fa.CellField[ta.wpfloat]
    """Declared as `t_lice` in ICON [K]."""
    ice_fraction: fa.CellField[ta.wpfloat]
    """Declared as `fract_lice` in ICON."""
    ice_thickness: fa.CellField[ta.wpfloat]
    """Declared as `depth_lice` in ICON [m]."""
    ice_snow: fa.CellField[ta.wpfloat]
    """Water equivalent. Declared as `weq_snow_lice` in ICON [m]."""
    ice_conductive_heat_flux: fa.CellField[ta.wpfloat]
    """Through ice and snow, positive upwards. Declared as `hflx_cond_ice` in ICON [W/m^2]."""
    ice_formation_heat_flux: fa.CellField[ta.wpfloat]
    """
    Cooling below freezing that has not formed ice yet, never positive.

    Declared as `hflx_form_ice` in ICON [W/m^2].
    """
    ice_melt_heat_flux: fa.CellField[ta.wpfloat]
    """Melts ice in the next step, never negative. Declared as `hflx_melt_lice` in ICON [W/m^2]."""
    water_latent_heat_flux: fa.CellField[ta.wpfloat]
    """Positive downwards. Declared as `latent_hflx_wtr` in ICON [W/m^2]."""
    ice_latent_heat_flux: fa.CellField[ta.wpfloat]
    """Positive downwards. Declared as `latent_hflx_ice` in ICON [W/m^2]."""
    water_sensible_heat_flux: fa.CellField[ta.wpfloat]
    """Positive downwards. Declared as `sensible_hflx_wtr` in ICON [W/m^2]."""
    ice_sensible_heat_flux: fa.CellField[ta.wpfloat]
    """Positive downwards. Declared as `sensible_hflx_ice` in ICON [W/m^2]."""
    ice_albedo: fa.CellField[ta.wpfloat]
    """Declared as `albedo_lice` in ICON."""
    albedo: fa.CellField[ta.wpfloat]
    """Average of water and ice. Declared as `alb_vis` and `alb_nir` in ICON."""


# Outputs of the sections, in the order they run


@dataclasses.dataclass(frozen=True)
class LandRadiation:
    net_radiation: fa.CellField[ta.wpfloat]
    """Declared as `rad_srf_net` in ICON [W/m^2]."""


@dataclasses.dataclass(frozen=True)
class LakeRadiation:
    water_net_radiation: fa.CellField[ta.wpfloat]
    """Declared as `rad_net_lwtr` in ICON [W/m^2]."""
    ice_net_radiation: fa.CellField[ta.wpfloat]
    """Declared as `rad_net_lice` in ICON [W/m^2]."""


@dataclasses.dataclass(frozen=True)
class Phenology:
    leaf_area_index: fa.CellField[ta.wpfloat]
    """Declared as `lai` in ICON."""
    vegetation_fraction: fa.CellField[ta.wpfloat]
    """Declared as `fract_fpc` in ICON."""


@dataclasses.dataclass(frozen=True)
class SurfaceExchange:
    """The exchange between the surface and the lowest level, for every tile type."""

    momentum_drag_coefficient: fa.CellField[ta.wpfloat]
    """Declared as `km` in ICON."""
    heat_drag_coefficient: fa.CellField[ta.wpfloat]
    """Declared as `kh` in ICON."""
    heat_conductance: fa.CellField[ta.wpfloat]
    """Drag coefficient times wind speed and air density. Declared as `ch` in ICON [kg/(m^2 s)]."""
    heat_interpolation_factor_2m: fa.CellField[ta.wpfloat]
    """Declared as `interp_fac_2m` in ICON."""
    momentum_interpolation_factor_10m: fa.CellField[ta.wpfloat]
    """Declared as `interp_fac_10m` in ICON."""
    momentum_roughness_length: fa.CellField[ta.wpfloat]
    """Declared as `rough_m` in ICON [m]."""
    heat_roughness_length: fa.CellField[ta.wpfloat]
    """Declared as `rough_h` in ICON [m]."""


@dataclasses.dataclass(frozen=True)
class VegetationFractions:
    """
    The covered fractions of a vegetation tile. Computed twice per step.

    `ground_snow` of the second time is `ground_snow_fraction` of the new state.
    """

    ground_snow: fa.CellField[ta.wpfloat]
    """
    That of the canopy where the ground has no snow.

    Declared as `fract_snow` and `fract_snow_soil` in ICON, which are the same.
    """
    canopy_snow: fa.CellField[ta.wpfloat]
    """Declared as `fract_snow_can` in ICON."""
    skin_water: fa.CellField[ta.wpfloat]
    """Declared as `fract_skin` and `fract_wet` in ICON, which are the same without ponds."""


@dataclasses.dataclass(frozen=True)
class LakeFractions:
    ice_snow: fa.CellField[ta.wpfloat]
    """Part of the ice with snow. Declared as `fract_snow_lice` in ICON."""


@dataclasses.dataclass(frozen=True)
class SoilProperties:
    """The hydraulic properties of the soil layers."""

    porosity: fa.CellKField[ta.wpfloat]
    """Declared as `vol_porosity_sl` in ICON [m/m]."""
    field_capacity: fa.CellKField[ta.wpfloat]
    """Declared as `vol_field_cap_sl` in ICON [m/m]."""
    wilting_point: fa.CellKField[ta.wpfloat]
    """Declared as `vol_p_wilt_sl` in ICON [m/m]."""
    residual_water: fa.CellKField[ta.wpfloat]
    """Declared as `vol_wres_sl` in ICON [m/m]."""
    saturated_conductivity: fa.CellKField[ta.wpfloat]
    """Declared as `hyd_cond_sat_sl` in ICON [m/s]."""
    saturated_matric_potential: fa.CellKField[ta.wpfloat]
    """Declared as `matric_pot_sl` in ICON [m]."""
    clapp_hornberger_exponent: fa.CellKField[ta.wpfloat]
    """Declared as `bclapp_sl` in ICON."""
    pore_size_index: fa.CellKField[ta.wpfloat]
    """Declared as `pore_size_index_sl` in ICON."""


@dataclasses.dataclass(frozen=True)
class SurfaceBalance:
    """The solution of the surface energy balance that every tile type has."""

    saturation_humidity: fa.CellField[ta.wpfloat]
    """At the surface temperature. Declared as `qsat_star` in ICON [kg/kg]."""
    effective_temperature_pow4: fa.CellField[ta.wpfloat]
    """Of the emitted longwave radiation. Declared as `t_eff4` in ICON [K^4]."""
    radiative_temperature_pow4: fa.CellField[ta.wpfloat]
    """New surface temperature, averaged over water and ice. Declared as `t_rad4` in ICON [K^4]."""
    temperature_interpolation_term: fa.CellField[ta.wpfloat]
    """Factor to 2 m times the surface temperature. Declared as `interp_fac_tsfc` in ICON [K]."""


@dataclasses.dataclass(frozen=True)
class LandBalance(SurfaceBalance):
    static_energy: fa.CellField[ta.wpfloat]
    """At the surface. Declared as `s_star` in ICON [J/kg]."""
    ground_temperature: fa.CellField[ta.wpfloat]
    """Surface of soil or snow. Declared as `t_srf` in ICON [K]."""
    phase_change_heat: fa.CellField[ta.wpfloat]
    """Positive for freezing, negative for melting. Declared as `le_phase_change` in ICON [J/m^2]."""


@dataclasses.dataclass(frozen=True)
class LakeBalance(SurfaceBalance):
    water_saturation_humidity: fa.CellField[ta.wpfloat]
    """Declared as `qsat_lwtr` in ICON [kg/kg]."""
    ice_saturation_humidity: fa.CellField[ta.wpfloat]
    """Declared as `qsat_lice` in ICON [kg/kg]."""
    water_static_energy: fa.CellField[ta.wpfloat]
    """Declared as `s_lwtr` in ICON [J/kg]."""
    ice_static_energy: fa.CellField[ta.wpfloat]
    """Declared as `s_lice` in ICON [J/kg]."""


@dataclasses.dataclass(frozen=True)
class SurfaceFluxes:
    """The fluxes that every tile type has, positive downwards, so evaporation is negative."""

    evapotranspiration: fa.CellField[ta.wpfloat]
    """Declared as `evapotrans` in ICON [kg/(m^2 s)]."""
    potential_evaporation: fa.CellField[ta.wpfloat]
    """Declared as `evapopot` in ICON [kg/(m^2 s)]."""
    latent_heat_flux: fa.CellField[ta.wpfloat]
    """Declared as `latent_hflx` in ICON [W/m^2]."""
    sensible_heat_flux: fa.CellField[ta.wpfloat]
    """Declared as `sensible_hflx` in ICON [W/m^2]."""


@dataclasses.dataclass(frozen=True)
class VegetationFluxes(SurfaceFluxes):
    transpiration: fa.CellField[ta.wpfloat]
    """Part of the evapotranspiration, positive downwards [kg/(m^2 s)]."""


@dataclasses.dataclass(frozen=True)
class LakeFluxes(SurfaceFluxes):
    water_evaporation: fa.CellField[ta.wpfloat]
    """Declared as `evapo_wtr` in ICON [kg/(m^2 s)]."""
    ice_evaporation: fa.CellField[ta.wpfloat]
    """Declared as `evapo_ice` in ICON [kg/(m^2 s)]."""


@dataclasses.dataclass(frozen=True)
class SurfaceRunoff:
    """The runoff of a tile without soil."""

    runoff: fa.CellField[ta.wpfloat]
    """Precipitation minus evaporation, also where it is negative [kg/(m^2 s)]."""


@dataclasses.dataclass(frozen=True)
class VegetationSurfaceWater:
    """What the surface hydrology hands to the soil."""

    canopy_snow_melt_heat: fa.CellField[ta.wpfloat]
    """Declared as `q_snocpymlt` in ICON [W/m^2]."""
    surface_runoff: fa.CellField[ta.wpfloat]
    """In the time step, before the soil hydrology. Declared as `runoff` in ICON [m]."""
    infiltration: fa.CellField[ta.wpfloat]
    """In the time step. Declared as `infilt` in ICON [m]."""
    soil_evaporation: fa.CellField[ta.wpfloat]
    """
    Evapotranspiration without snow and skin water, positive downwards. The dew in it is already
    in infiltration and runoff. Declared as `evapotrans_soil` in ICON [kg/(m^2 s)].
    """
    evaporation_deficit: fa.CellField[ta.wpfloat]
    """
    Evaporation that snow and skin water could not cover, negative. It is part of
    `soil_evaporation`. Declared as `evapo_deficit` in ICON [m].
    """
    residual_phase_change_heat: fa.CellField[ta.wpfloat]
    """For the soil, positive for melting. Declared as `le_pc_remain` in ICON [J/m^2]."""


@dataclasses.dataclass(frozen=True)
class SoilWaterPhases:
    """The soil water after freezing and melting, before the vertical transport."""

    soil_water: fa.CellKField[ta.wpfloat]
    """Declared as `wtr_soil_sl` in ICON [m]."""
    soil_ice: fa.CellKField[ta.wpfloat]
    """Thickness of the ice, not water equivalent. Declared as `ice_soil_sl` in ICON [m]."""


@dataclasses.dataclass(frozen=True)
class VegetationDrainage:
    runoff: fa.CellField[ta.wpfloat]
    """From the surface and from saturated soil [kg/(m^2 s)]."""
    drainage: fa.CellField[ta.wpfloat]
    """[kg/(m^2 s)]."""
    transport_residual: fa.CellField[ta.wpfloat]
    """
    Rounding error of the vertical transport, already corrected in `drainage` and the soil water.
    Declared as `wtr_soilhyd_res` in ICON, there times the tile area [m].
    """


def allocate[S](
    cls: type[S], *, num_cells: int, num_layers: int, allocator: gtx_typing.Allocator | None
) -> S:
    """Return a state with zeros in every field."""
    sizes = {dims.CellDim: num_cells, dims.KDim: num_layers}
    return cls(
        **{
            name: gtx.constructors.zeros(
                {dim: (0, sizes[dim]) for dim in typing.get_args(typing.get_args(hint)[0])},
                dtype=ta.wpfloat,
                allocator=allocator,
            )
            for name, hint in typing.get_type_hints(cls).items()
        }
    )


@dataclasses.dataclass(frozen=True)
class TileFractions:
    """The fraction of the cell that each tile covers."""

    lake: fa.CellField[ta.wpfloat]
    glacier: fa.CellField[ta.wpfloat]
    vegetation: fa.CellField[ta.wpfloat]


@dataclasses.dataclass(frozen=True)
class SurfaceFields:
    """What the atmosphere reads from the land, on one tile or averaged over the tiles."""

    surface_temperature: fa.CellField[ta.wpfloat]
    """Declared as `t` in ICON [K]."""
    radiative_temperature_pow4: fa.CellField[ta.wpfloat]
    """Declared as `t_rad4` in ICON [K^4]."""
    effective_temperature_pow4: fa.CellField[ta.wpfloat]
    """Of the emitted longwave radiation. Declared as `t_eff4` in ICON [K^4]."""
    saturation_humidity: fa.CellField[ta.wpfloat]
    """Declared as `qsat_star` in ICON [kg/kg]."""
    visible_albedo: fa.CellField[ta.wpfloat]
    """Declared as `alb_vis` in ICON."""
    near_infrared_albedo: fa.CellField[ta.wpfloat]
    """Declared as `alb_nir` in ICON."""
    momentum_roughness_length: fa.CellField[ta.wpfloat]
    """Declared as `rough_m` in ICON [m]."""
    momentum_drag_coefficient: fa.CellField[ta.wpfloat]
    """Declared as `km` in ICON."""
    heat_drag_coefficient: fa.CellField[ta.wpfloat]
    """Declared as `kh` in ICON."""
    heat_interpolation_factor_2m: fa.CellField[ta.wpfloat]
    """Declared as `interp_fac_2m` in ICON."""
    temperature_interpolation_term: fa.CellField[ta.wpfloat]
    """Factor to 2 m times the surface temperature. Declared as `interp_fac_tsfc` in ICON [K]."""
    momentum_interpolation_factor_10m: fa.CellField[ta.wpfloat]
    """Declared as `interp_fac_10m` in ICON."""
    evapotranspiration: fa.CellField[ta.wpfloat]
    """Declared as `evapotrans` in ICON [kg/(m^2 s)]."""
    latent_heat_flux: fa.CellField[ta.wpfloat]
    """Declared as `latent_hflx` in ICON [W/m^2]."""
    sensible_heat_flux: fa.CellField[ta.wpfloat]
    """Declared as `sensible_hflx` in ICON [W/m^2]."""
    canopy_snow_melt_heat: fa.CellField[ta.wpfloat]
    """Declared as `q_snocpymlt` in ICON [W/m^2]."""


@dataclasses.dataclass(frozen=True)
class TileStates:
    """Everything the land keeps from one time step to the next."""

    lake: LakeState
    glacier: GlacierState
    vegetation: VegetationState


@dataclasses.dataclass(frozen=True)
class WaterOutflow:
    """The water that leaves each tile, only for diagnostics without river routing."""

    lake: SurfaceRunoff
    glacier: SurfaceRunoff
    vegetation: VegetationDrainage
