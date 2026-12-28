# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import enum
from typing import Final

from gt4py.next import float64
from numpy import finfo as float_info

from icon4py.model.common import type_alias as ta
from icon4py.model.common.config import config_io


#: Gas constant for dry air [J/K/kg], called 'rd' in ICON (mo_physical_constants.f90),
#: see https://glossary.ametsoc.org/wiki/Gas_constant.
GAS_CONSTANT_DRY_AIR: Final[ta.wpfloat] = ta.wpfloat(287.04)
RD: Final[ta.wpfloat] = GAS_CONSTANT_DRY_AIR

#: Specific heat capacity of dry air at constant pressure [J/K/kg]
SPECIFIC_HEAT_CAPACITY_PRESSURE_DRY_AIR: Final[ta.wpfloat] = ta.wpfloat(1004.64)
CPD = SPECIFIC_HEAT_CAPACITY_PRESSURE_DRY_AIR

#: [J/K/kg] specific heat capacity at constant volume
SPECIFIC_HEAT_CAPACITY_VOLUME_DRY_AIR: Final[ta.wpfloat] = CPD - RD
CVD: Final[ta.wpfloat] = SPECIFIC_HEAT_CAPACITY_VOLUME_DRY_AIR
CVD_O_RD: Final[ta.wpfloat] = CVD / RD
RD_O_CPD: Final[ta.wpfloat] = RD / CPD
CPD_O_RD: Final[ta.wpfloat] = CPD / RD
RD_O_CVD: Final[ta.wpfloat] = RD / CVD

#: Gas constant for water vapor [J/K/kg], rv in ICON.
GAS_CONSTANT_WATER_VAPOR: Final[ta.wpfloat] = ta.wpfloat(461.51)
RV: Final[ta.wpfloat] = GAS_CONSTANT_WATER_VAPOR
#: RD/RV, rdv in ICON.
RD_O_RV: Final[ta.wpfloat] = GAS_CONSTANT_DRY_AIR / GAS_CONSTANT_WATER_VAPOR

#: Specific heat capacity of water vapor at constant pressure [J/K/kg]
SPECIFIC_HEAT_CAPACITY_PRESSURE_WATER_VAPOR: Final[ta.wpfloat] = ta.wpfloat(1869.46)
CPV = SPECIFIC_HEAT_CAPACITY_PRESSURE_WATER_VAPOR

#: Specific heat capacity of water vapor at constant volume [J/K/kg]
SPECIFIC_HEAT_CAPACITY_VOLUME_WATER_VAPOR: Final[ta.wpfloat] = CPV - RV
CVV = SPECIFIC_HEAT_CAPACITY_VOLUME_WATER_VAPOR

#: cp_dry_air / cp_liquid_water - 1
_RCPL: Final[ta.wpfloat] = ta.wpfloat(3.1733)

#: Specific heat capacity of liquid water [J/K/kg]. Originally expressed as clw in ICON.
SPECIFIC_HEAT_CAPACITY_LIQUID_WATER: Final[ta.wpfloat] = (_RCPL + ta.wpfloat(1.0)) * CPD
CPL = SPECIFIC_HEAT_CAPACITY_LIQUID_WATER

#: density of liquid water. Originally expressed as rhow in ICON. [kg/m3]
WATER_DENSITY: Final[ta.wpfloat] = ta.wpfloat(1.000e3)

#: specific heat capacity of ice [J/K/kg], the physical constant ci of mo_physical_constants.f90
#: (get_cvair in mo_aes_phy_diag.f90, the tmx surface scheme, sea ice).
SPECIFIC_HEAT_CAPACITY_ICE: Final[ta.wpfloat] = ta.wpfloat(2106.0)

#: specific heat capacity of ice [J/K/kg] of the moist thermodynamics (internal energy, lsc,
#: graupel): the module-local ci of mo_aes_thermo.f90 and mo_aes_graupel.f90, which overrides
#: the physical constant SPECIFIC_HEAT_CAPACITY_ICE.
SPECIFIC_HEAT_CAPACITY_ICE_THERMO: Final[ta.wpfloat] = ta.wpfloat(2108.0)

#: specific heat capacity of snow [J/K/kg]. Originally expressed as cs in ICON.
SPECIFIC_HEAT_CAPACITY_SNOW: Final[ta.wpfloat] = ta.wpfloat(2090.0)

#: density of soil, lake and sea ice [kg/m3]. Originally expressed as rhoi in ICON, not to be
#: confused with rhoice (916.7), the density of pure ice.
ICE_DENSITY: Final[ta.wpfloat] = ta.wpfloat(917.0)

#: density of snow [kg/m3]. Originally expressed as rhos in ICON.
SNOW_DENSITY: Final[ta.wpfloat] = ta.wpfloat(300.0)

#: heat conductivity of ice [W/K/m]. Originally expressed as ki in ICON.
HEAT_CONDUCTIVITY_ICE: Final[ta.wpfloat] = ta.wpfloat(2.1656)

#: heat conductivity of snow [W/K/m]. Originally expressed as ks in ICON.
HEAT_CONDUCTIVITY_SNOW: Final[ta.wpfloat] = ta.wpfloat(0.31)

#: Melting temperature of ice/snow [K]. Originally expressed as tmelt in ICON.
MELTING_TEMPERATURE: Final[ta.wpfloat] = ta.wpfloat(273.15)

#: Latent heat of vaporisation for water [J/kg]. Originally expressed as alv in ICON.
LATENT_HEAT_FOR_VAPORISATION: Final[ta.wpfloat] = ta.wpfloat(2.5008e6)

#: Latent heat of sublimation for water [J/kg]. Originally expressed as als in ICON.
LATENT_HEAT_FOR_SUBLIMATION: Final[ta.wpfloat] = ta.wpfloat(2.8345e6)

#: Latent heat of fusion for water [J/kg]. Originally expressed as alf in ICON.
LATENT_HEAT_FOR_FUSION: Final[ta.wpfloat] = (
    LATENT_HEAT_FOR_SUBLIMATION - LATENT_HEAT_FOR_VAPORISATION
)

#: Triple point of water at 611hPa [K]
WATER_TRIPLE_POINT_TEMPERATURE: Final[ta.wpfloat] = ta.wpfloat(273.16)

# Tetens formula constants for the saturation vapour pressure, called c1es, c3les,
# c4les, c3ies and c4ies in ICON (mo_lookup_tables_constants.f90).
# e_sat = TETENS_P0 * exp(A * (T - tmelt) / (T - B)), with the *_WATER coefficients
# over liquid water and the *_ICE coefficients over ice.
TETENS_P0: Final[ta.wpfloat] = ta.wpfloat(610.78)
TETENS_A_WATER: Final[ta.wpfloat] = ta.wpfloat(17.269)
TETENS_B_WATER: Final[ta.wpfloat] = ta.wpfloat(35.86)
TETENS_A_ICE: Final[ta.wpfloat] = ta.wpfloat(21.875)
TETENS_B_ICE: Final[ta.wpfloat] = ta.wpfloat(7.66)

# Minimum temperature for saturation-over-ice calculations [K]. Used to clamp T
# in the Tetens ice branch (mo_thdyn_functions.f90).
MINIMUM_TEMPERATURE_ICE_SATURATION: Final[ta.wpfloat] = ta.wpfloat(180.0)

# Reference pressure for the APE/JW relative-humidity profile [Pa].
RELATIVE_HUMIDITY_REFERENCE_PRESSURE: Final[ta.wpfloat] = ta.wpfloat(200000.0)

# Pressure threshold below which the stratospheric specific-humidity cap applies [Pa].
STRATOSPHERE_PRESSURE_THRESHOLD: Final[ta.wpfloat] = ta.wpfloat(10000.0)

# Stratospheric specific-humidity cap [kg/kg].
STRATOSPHERIC_QV_CAP: Final[ta.wpfloat] = ta.wpfloat(5.0e-6)

# Invariant part of the vaporization enthalpy [J/kg], 'lvc' in mo_aes_thermo.f90:
# alv - (cpv - clw) * tmelt.
LATENT_HEAT_FOR_VAPORISATION_INVARIANT: Final[ta.wpfloat] = (
    LATENT_HEAT_FOR_VAPORISATION - (CPV - CPL) * MELTING_TEMPERATURE
)

# Invariant part of the sublimation enthalpy [J/kg], 'lsc' in mo_aes_thermo.f90:
# als - (cpv - ci) * tmelt.
LATENT_HEAT_FOR_SUBLIMATION_INVARIANT: Final[ta.wpfloat] = (
    LATENT_HEAT_FOR_SUBLIMATION - (CPV - SPECIFIC_HEAT_CAPACITY_ICE_THERMO) * MELTING_TEMPERATURE
)

#: von Karman constant, ckap in ICON.
VON_KARMAN_CONSTANT: Final[ta.wpfloat] = 0.4
CKAP: Final[ta.wpfloat] = VON_KARMAN_CONSTANT

#: RV/RD - 1, tvmpc1 in ICON.
RV_O_RD_MINUS_1: Final[ta.wpfloat] = GAS_CONSTANT_WATER_VAPOR / GAS_CONSTANT_DRY_AIR - ta.wpfloat(
    1.0
)
TVMPC1: Final[ta.wpfloat] = RV_O_RD_MINUS_1

#: Stefan-Boltzmann constant [W/m^2/K^4]. Originally expressed as stbo in ICON.
STEFAN_BOLTZMANN_CONSTANT: Final[ta.wpfloat] = ta.wpfloat(5.6704e-8)

#: Default longwave emissivity of the surface. Originally expressed as zemiss_def in ICON.
DEFAULT_SURFACE_EMISSIVITY: Final[ta.wpfloat] = ta.wpfloat(0.996)

#: Av. gravitational acceleration [m/s^2]
GRAVITATIONAL_ACCELERATION: Final[ta.wpfloat] = ta.wpfloat(9.80665)
GRAV: Final[ta.wpfloat] = GRAVITATIONAL_ACCELERATION
GRAV_O_RD: Final[ta.wpfloat] = GRAV / RD
GRAV_O_CPD: Final[ta.wpfloat] = GRAV / CPD

#: reference pressure for Exner function [Pa]
REFERENCE_PRESSURE: Final[ta.wpfloat] = ta.wpfloat(100000.0)
P0REF: Final[ta.wpfloat] = REFERENCE_PRESSURE
RD_O_P0REF: Final[ta.wpfloat] = RD / P0REF

#: sea level pressure [Pa]
SEA_LEVEL_PRESSURE: Final[ta.wpfloat] = ta.wpfloat(101325.0)
P0SL_BG: Final[ta.wpfloat] = SEA_LEVEL_PRESSURE

# average earth radius in [m]
EARTH_RADIUS: Final[ta.wpfloat] = ta.wpfloat(6.371229e6)

#: Earth angular velocity [rad/s]
EARTH_ANGULAR_VELOCITY: Final[ta.wpfloat] = ta.wpfloat(7.29212e-5)

#: sea level temperature for reference atmosphere [K]
SEA_LEVEL_TEMPERATURE: Final[ta.wpfloat] = ta.wpfloat(288.15)
T0SL_BG: Final[ta.wpfloat] = SEA_LEVEL_TEMPERATURE

#: difference between sea level temperature and asymptotic stratospheric temperature
DELTA_TEMPERATURE: Final[ta.wpfloat] = ta.wpfloat(75.0)
DEL_T_BG: Final[ta.wpfloat] = DELTA_TEMPERATURE

#: height scale for reference atmosphere [m], defined  in mo_vertical_grid
#: scale height [m]
HEIGHT_SCALE_FOR_REFERENCE_ATMOSPHERE = ta.wpfloat(10000.0)
_H_SCAL_BG: Final[ta.wpfloat] = HEIGHT_SCALE_FOR_REFERENCE_ATMOSPHERE

# Math constants
WP_EPS = float_info(ta.wpfloat).eps  # EPSILON(1._wp)
VP_EPS = float_info(ta.vpfloat).eps
VP_NEG_HUGE = -float_info(ta.vpfloat).max  # -HUGE(0._vp)
DP_EPS = float_info(float64).eps

# Implementation constants
#: default dynamics to physics time step ratio
DEFAULT_DYNAMICS_TO_PHYSICS_TIMESTEP_RATIO: Final[ta.wpfloat] = ta.wpfloat(5.0)


# a wpfloat-based Enum: what gtfn needs for constants referenced inside field operators
class PhysicsConstants(ta.wpfloat, enum.Enum):
    """
    Constants used in gt4py stencils.
    """

    rd = GAS_CONSTANT_DRY_AIR
    rv = GAS_CONSTANT_WATER_VAPOR
    rv_o_rd_minus_1 = RV_O_RD_MINUS_1
    rd_o_rv = RD_O_RV
    cvd = SPECIFIC_HEAT_CAPACITY_VOLUME_DRY_AIR
    cpd = SPECIFIC_HEAT_CAPACITY_PRESSURE_DRY_AIR
    cpv = SPECIFIC_HEAT_CAPACITY_PRESSURE_WATER_VAPOR
    cvv = SPECIFIC_HEAT_CAPACITY_VOLUME_WATER_VAPOR
    cpl = SPECIFIC_HEAT_CAPACITY_LIQUID_WATER
    ci = SPECIFIC_HEAT_CAPACITY_ICE
    ci_thermo = SPECIFIC_HEAT_CAPACITY_ICE_THERMO
    cs = SPECIFIC_HEAT_CAPACITY_SNOW
    water_density = WATER_DENSITY
    ice_density = ICE_DENSITY
    snow_density = SNOW_DENSITY
    heat_conductivity_ice = HEAT_CONDUCTIVITY_ICE
    heat_conductivity_snow = HEAT_CONDUCTIVITY_SNOW
    tmelt = MELTING_TEMPERATURE
    tetens_p0 = TETENS_P0
    tetens_a_water = TETENS_A_WATER
    tetens_b_water = TETENS_B_WATER
    tetens_a_ice = TETENS_A_ICE
    tetens_b_ice = TETENS_B_ICE
    water_triple_point_temperature = WATER_TRIPLE_POINT_TEMPERATURE
    lh_vaporise = LATENT_HEAT_FOR_VAPORISATION
    lh_sublimate = LATENT_HEAT_FOR_SUBLIMATION
    lh_fusion = LATENT_HEAT_FOR_FUSION
    rd_o_cpd = RD_O_CPD
    rd_o_cvd = RD_O_CVD
    cpd_o_rd = CPD_O_RD
    cvd_o_rd = CVD_O_RD
    rd_o_p0ref = RD_O_P0REF
    grav_o_cpd = GRAV_O_CPD
    grav_o_rd = GRAV_O_RD
    p0ref = REFERENCE_PRESSURE
    lvc = LATENT_HEAT_FOR_VAPORISATION_INVARIANT
    lsc = LATENT_HEAT_FOR_SUBLIMATION_INVARIANT
    von_karman = VON_KARMAN_CONSTANT
    stefan_boltzmann = STEFAN_BOLTZMANN_CONSTANT
    default_surface_emissivity = DEFAULT_SURFACE_EMISSIVITY
    eps = WP_EPS


@config_io.register_enum
class RayleighType(int, enum.Enum):
    #: classical Rayleigh damping, which makes use of a reference state.
    CLASSIC = 1
    #: Klemp (2008) type Rayleigh damping
    KLEMP = 2
