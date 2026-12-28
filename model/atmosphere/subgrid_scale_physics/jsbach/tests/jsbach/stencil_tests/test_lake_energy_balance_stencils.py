# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
from typing import Any

import numpy as np
import pytest

from icon4py.model.atmosphere.subgrid_scale_physics.jsbach.stencils.lake_energy_balance_stencils import (
    compute_lake_balance,
    compute_lake_ice_temperature,
    compute_lake_water_and_ice_thickness,
)
from icon4py.model.common import constants, dimension as dims, type_alias as ta
from icon4py.model.common.grid import base
from icon4py.model.testing import stencil_tests, test_utils

from .utils import fraction_array, qsat_ice, qsat_water, random_array


_MIXED_LAYER_DEPTH = 10.0
_MIN_ICE_THICKNESS = ta.wpfloat(0.05)
_DTIME = 150.0

_TMELT = constants.MELTING_TEMPERATURE
_RHOH2O = constants.WATER_DENSITY
_RHOI = constants.ICE_DENSITY
_ALF = constants.LATENT_HEAT_FOR_FUSION
_ALS = constants.LATENT_HEAT_FOR_SUBLIMATION


class _LakeColumn:
    """The variables that the routines of `mo_seb_lake.f90` change in place."""

    def __init__(self, **values: Any) -> None:
        self.l_ice_formation = False
        self.l_ice_melting = False
        self.hcap_wtr = 0.0
        for name, value in values.items():
            setattr(self, name, value)

    def calc_lake_wtr_temp(self, *, hflx: float, resid: str, l_ice: bool) -> None:
        if l_ice:
            return
        hflx_resid = getattr(self, resid)
        if self.l_ice_melting:
            self.t_lwtr = self.t_lwtr + _DTIME * hflx_resid / self.hcap_wtr
            hflx_resid = 0.0
            self.l_ice_melting = False
        else:
            self.hcap_wtr = _RHOH2O * constants.CPL * _MIXED_LAYER_DEPTH
            t_freeze = _TMELT - _MIN_ICE_THICKNESS * _RHOI * _ALF / self.hcap_wtr
            t_star = self.t_lwtr + _DTIME * (hflx + hflx_resid) / self.hcap_wtr
            if t_star >= _TMELT:
                self.t_lwtr = t_star
                hflx_resid = 0.0
                self.l_ice_formation = False
            else:
                self.t_lwtr = _TMELT
                hflx_resid = (t_star - _TMELT) * self.hcap_wtr / _DTIME
                self.l_ice_formation = t_star <= t_freeze
        setattr(self, resid, hflx_resid)

    def calc_lice_thickness(self, *, lhflx: float, hflx_cond_ice: float, fs: float) -> None:
        if self.l_ice_formation:
            self.hi = -self.hflx_form_ice * _DTIME / (_RHOI * _ALF)
            self.fi = 1.0
            self.hflx_form_ice = 0.0
        elif self.hi >= _MIN_ICE_THICKNESS:
            self.hi = self.hi + (_DTIME / _RHOI) * (
                (hflx_cond_ice - self.hflx_melt_lice) / _ALF + (1.0 - fs) * lhflx / _ALS
            )
            if self.hi >= _MIN_ICE_THICKNESS:
                self.hflx_melt_lice = 0.0
                self.fi = 1.0
                self.l_ice_melting = False
            elif self.hi <= 0.0:
                self.hflx_melt_lice = -_RHOI * _ALF * self.hi / _DTIME
                self.hi = 0.0
                self.fi = 0.0
                self.l_ice_melting = True
            else:
                self.hflx_melt_lice = _RHOI * _ALF * (_MIN_ICE_THICKNESS - self.hi) / _DTIME
                self.hi = _MIN_ICE_THICKNESS
                self.fi = 1.0
                self.l_ice_melting = False


@pytest.mark.single_precision_ready
class TestComputeLakeWaterAndIceThickness(stencil_tests.StencilTest):
    PROGRAM = compute_lake_water_and_ice_thickness
    OUTPUTS = (
        "new_water_temperature",
        "new_ice_thickness",
        "new_ice_fraction",
        "new_ice_formation_heat_flux",
        "unrealized_melt_heat_flux",
    )
    # The residual heat fluxes are differences of temperatures or thicknesses
    ABSOLUTE_TOLERANCE = 1.0e-6 if test_utils.wp_is_dp else 3.0e1
    RELATIVE_TOLERANCE = 1.0e-13 if test_utils.wp_is_dp else 1.0e-5

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        water_temperature: np.ndarray,
        ice_fraction: np.ndarray,
        ice_thickness: np.ndarray,
        ice_formation_heat_flux: np.ndarray,
        ice_conductive_heat_flux: np.ndarray,
        ice_melt_heat_flux: np.ndarray,
        water_net_radiation: np.ndarray,
        water_latent_heat_flux: np.ndarray,
        water_sensible_heat_flux: np.ndarray,
        ice_latent_heat_flux: np.ndarray,
        ice_snow_fraction: np.ndarray,
        horizontal_start: int,
        horizontal_end: int,
        **kwargs: Any,
    ) -> dict:
        t_lwtr, hi, fi, hflx_form_ice, hflx_melt_lice = (
            np.zeros_like(water_temperature) for _ in range(5)
        )
        for ic in range(horizontal_start, horizontal_end):
            column = _LakeColumn(
                t_lwtr=water_temperature[ic],
                hi=ice_thickness[ic],
                fi=ice_fraction[ic],
                hflx_form_ice=ice_formation_heat_flux[ic],
                hflx_melt_lice=ice_melt_heat_flux[ic],
            )
            l_ice = bool(ice_fraction[ic] > 0.5)
            column.calc_lake_wtr_temp(
                hflx=water_net_radiation[ic]
                + water_latent_heat_flux[ic]
                + water_sensible_heat_flux[ic],
                resid="hflx_form_ice",
                l_ice=l_ice,
            )
            column.calc_lice_thickness(
                lhflx=ice_latent_heat_flux[ic],
                hflx_cond_ice=ice_conductive_heat_flux[ic],
                fs=ice_snow_fraction[ic],
            )
            column.calc_lake_wtr_temp(hflx=0.0, resid="hflx_melt_lice", l_ice=l_ice)
            t_lwtr[ic] = column.t_lwtr
            hi[ic] = column.hi
            fi[ic] = column.fi
            hflx_form_ice[ic] = column.hflx_form_ice
            # `calc_lake_ice_temp` sets the heat flux to zero where the ice is gone
            hflx_melt_lice[ic] = column.hflx_melt_lice if column.hi >= _MIN_ICE_THICKNESS else 0.0
        return dict(
            new_water_temperature=t_lwtr,
            new_ice_thickness=hi,
            new_ice_fraction=fi,
            new_ice_formation_heat_flux=hflx_form_ice,
            unrealized_melt_heat_flux=hflx_melt_lice,
        )

    @stencil_tests.input_data_fixture
    def input_data(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid) -> dict:
        def random(low: float, high: float) -> np.ndarray:
            return random_array(data_alloc, grid.num_cells, low, high)

        inputs = dict(
            water_temperature=random(274.0, 295.0),
            ice_fraction=random(0.0, 0.0),
            ice_thickness=random(0.0, 0.0),
            ice_formation_heat_flux=random(0.0, 0.0),
            ice_conductive_heat_flux=random(0.0, 0.0),
            ice_melt_heat_flux=random(0.0, 0.0),
            water_net_radiation=random(-200.0, 600.0),
            water_latent_heat_flux=random(-200.0, 0.0),
            water_sensible_heat_flux=random(-100.0, 50.0),
            ice_latent_heat_flux=random(-100.0, 20.0),
            ice_snow_fraction=fraction_array(data_alloc, grid.num_cells),
        )

        def set_cells(first: int, **values: float) -> None:
            for name, value in values.items():
                inputs[name][first::10] = value

        no_water_fluxes = dict(
            water_net_radiation=0.0, water_latent_heat_flux=0.0, water_sensible_heat_flux=0.0
        )
        # Open water: exactly at the melting point, slightly below it, cold enough for ice
        set_cells(1, water_temperature=_TMELT, **no_water_fluxes)
        set_cells(2, water_temperature=_TMELT, water_net_radiation=-300.0)
        set_cells(3, water_temperature=_TMELT, ice_formation_heat_flux=-1.2e5)
        # The fraction that still counts as open water
        set_cells(4, ice_fraction=0.5)
        # Ice: growing, unchanged at the minimum, too thin, gone, shrinking, growing at the minimum
        for first in (5, 6, 7, 8, 9, 0):
            set_cells(first, water_temperature=_TMELT, ice_fraction=1.0, ice_thickness=0.3)
        set_cells(5, ice_conductive_heat_flux=50.0)
        set_cells(6, ice_thickness=_MIN_ICE_THICKNESS, ice_latent_heat_flux=0.0)
        set_cells(7, ice_thickness=_MIN_ICE_THICKNESS, ice_melt_heat_flux=300.0)
        set_cells(8, ice_thickness=_MIN_ICE_THICKNESS, ice_melt_heat_flux=2.0e5)
        set_cells(9, ice_melt_heat_flux=100.0)
        set_cells(0, ice_thickness=_MIN_ICE_THICKNESS, ice_conductive_heat_flux=100.0)

        return dict(
            **{name: data_alloc.as_field(value, dims.CellDim) for name, value in inputs.items()},
            mixed_layer_depth=ta.wpfloat(_MIXED_LAYER_DEPTH),
            min_ice_thickness=_MIN_ICE_THICKNESS,
            dtime=ta.wpfloat(_DTIME),
            **{
                name: data_alloc.zero_field(dims.CellDim)
                for name in TestComputeLakeWaterAndIceThickness.OUTPUTS
            },
            horizontal_start=1,
            horizontal_end=grid.num_cells - 1,
        )


@pytest.mark.single_precision_ready
class TestComputeLakeIceTemperature(stencil_tests.StencilTest):
    PROGRAM = compute_lake_ice_temperature
    OUTPUTS = (
        "new_ice_temperature",
        "new_ice_snow",
        "new_ice_conductive_heat_flux",
        "new_ice_melt_heat_flux",
    )
    # The heat fluxes are differences to the melting point
    ABSOLUTE_TOLERANCE = 1.0e-9 if test_utils.wp_is_dp else 1.0e0
    RELATIVE_TOLERANCE = 1.0e-13 if test_utils.wp_is_dp else 1.0e-5

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        ice_temperature: np.ndarray,
        ice_snow: np.ndarray,
        new_ice_thickness: np.ndarray,
        unrealized_melt_heat_flux: np.ndarray,
        ice_net_radiation: np.ndarray,
        ice_latent_heat_flux: np.ndarray,
        ice_sensible_heat_flux: np.ndarray,
        snowfall: np.ndarray,
        ice_snow_fraction: np.ndarray,
        horizontal_start: int,
        horizontal_end: int,
        **kwargs: Any,
    ) -> dict:
        ki, ks = constants.HEAT_CONDUCTIVITY_ICE, constants.HEAT_CONDUCTIVITY_SNOW
        ci, cs = constants.SPECIFIC_HEAT_CAPACITY_ICE, constants.SPECIFIC_HEAT_CAPACITY_SNOW
        rhos = constants.SNOW_DENSITY
        hi_min = _MIN_ICE_THICKNESS
        t_lice, weq_snow, hflx_cond_ice, hflx_melt_lice = (
            np.zeros_like(ice_temperature) for _ in range(4)
        )
        for ic in range(horizontal_start, horizontal_end):
            hi, hs, t = new_ice_thickness[ic], ice_snow[ic], ice_temperature[ic]
            if hi < hi_min:
                t_lice[ic] = _TMELT
                continue
            hcap_ice = _RHOI * ci * hi_min + _RHOH2O * cs * hs
            hi_eff = hi + (ki / ks) * (_RHOH2O / rhos) * hs
            hs = hs + (_DTIME / _RHOH2O) * (
                snowfall[ic] + ice_snow_fraction[ic] * ice_latent_heat_flux[ic] / _ALS
            )
            hs = max(hs, 0.0)
            hflx = ice_net_radiation[ic] + ice_latent_heat_flux[ic] + ice_sensible_heat_flux[ic]
            t = (
                hflx + unrealized_melt_heat_flux[ic] + hcap_ice * t / _DTIME + ki * _TMELT / hi_eff
            ) / (hcap_ice / _DTIME + ki / hi_eff)
            if t > _TMELT and hs > 0.0:
                hflx_melt = (hcap_ice / _DTIME + ki / hi_eff) * (t - _TMELT)
                delta_hs = min(hs, _DTIME * hflx_melt / _ALF / _RHOH2O)
                hflx_melt_snow = delta_hs * _RHOH2O * _ALF / _DTIME
                t = t - hflx_melt_snow / (hcap_ice / _DTIME + ki / hi_eff)
                hs = hs - delta_hs
                hi_eff = hi + (ki / ks) * (_RHOH2O / rhos) * hs
                hcap_ice = _RHOI * ci * hi_min + _RHOH2O * cs * hs
            if t > _TMELT:
                hflx_melt_lice[ic] = (hcap_ice / _DTIME + ki / hi_eff) * (t - _TMELT)
                t = _TMELT
            t_lice[ic] = t
            weq_snow[ic] = hs
            hflx_cond_ice[ic] = -ki * (t - _TMELT) / hi_eff
        return dict(
            new_ice_temperature=t_lice,
            new_ice_snow=weq_snow,
            new_ice_conductive_heat_flux=hflx_cond_ice,
            new_ice_melt_heat_flux=hflx_melt_lice,
        )

    @stencil_tests.input_data_fixture
    def input_data(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid) -> dict:
        def random(low: float, high: float) -> np.ndarray:
            return random_array(data_alloc, grid.num_cells, low, high)

        inputs = dict(
            ice_temperature=random(250.0, 270.0),
            ice_snow=random(0.0, 0.05),
            new_ice_thickness=random(0.1, 1.0),
            unrealized_melt_heat_flux=random(0.0, 100.0),
            ice_net_radiation=random(-200.0, 100.0),
            ice_latent_heat_flux=random(-50.0, 10.0),
            ice_sensible_heat_flux=random(-50.0, 50.0),
            snowfall=random(0.0, 1.0e-4),
            ice_snow_fraction=random(0.0, 1.0),
        )

        def set_cells(first: int, **values: float) -> None:
            for name, value in values.items():
                inputs[name][first::8] = value

        # Cold ice without snow, then melting: a part of the snow, all snow and ice, ice without snow
        set_cells(1, ice_snow=0.0, snowfall=0.0, ice_snow_fraction=0.0)
        set_cells(2, ice_temperature=273.0, ice_snow=0.1, ice_net_radiation=700.0)
        set_cells(3, ice_temperature=273.0, ice_snow=1.0e-5, ice_net_radiation=800.0)
        set_cells(
            4,
            ice_temperature=273.0,
            ice_snow=0.0,
            snowfall=0.0,
            ice_snow_fraction=0.0,
            ice_net_radiation=700.0,
        )
        # No ice, and exactly the minimum
        set_cells(5, new_ice_thickness=0.0)
        set_cells(6, new_ice_thickness=_MIN_ICE_THICKNESS)
        # The last snow sublimates while the ice melts
        set_cells(
            7,
            ice_temperature=273.0,
            ice_snow=1.0e-6,
            snowfall=0.0,
            ice_snow_fraction=1.0,
            ice_latent_heat_flux=-600.0,
            ice_net_radiation=1500.0,
        )

        return dict(
            **{name: data_alloc.as_field(value, dims.CellDim) for name, value in inputs.items()},
            min_ice_thickness=_MIN_ICE_THICKNESS,
            dtime=ta.wpfloat(_DTIME),
            **{
                name: data_alloc.zero_field(dims.CellDim)
                for name in TestComputeLakeIceTemperature.OUTPUTS
            },
            horizontal_start=1,
            horizontal_end=grid.num_cells - 1,
        )


@pytest.mark.single_precision_ready
class TestComputeLakeBalance(stencil_tests.StencilTest):
    PROGRAM = compute_lake_balance
    OUTPUTS = (
        "water_saturation_humidity",
        "ice_saturation_humidity",
        "saturation_humidity",
        "surface_temperature",
        "radiative_temperature_pow4",
        "effective_temperature_pow4",
        "temperature_interpolation_term",
        "water_static_energy",
        "ice_static_energy",
    )
    ABSOLUTE_TOLERANCE = 0.0
    RELATIVE_TOLERANCE = 1.0e-12 if test_utils.wp_is_dp else 1.0e-5

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        water_temperature: np.ndarray,
        ice_temperature: np.ndarray,
        ice_fraction: np.ndarray,
        surface_pressure: np.ndarray,
        heat_interpolation_factor_2m: np.ndarray,
        horizontal_start: int,
        horizontal_end: int,
        **kwargs: Any,
    ) -> dict:
        names = TestComputeLakeBalance.OUTPUTS
        out = {name: np.zeros_like(water_temperature) for name in names}
        for ic in range(horizontal_start, horizontal_end):
            fi, t_lwtr, t_lice = ice_fraction[ic], water_temperature[ic], ice_temperature[ic]
            qsat_lwtr = qsat_water(t_lwtr, surface_pressure[ic])
            qsat_lice = qsat_ice(t_lice, surface_pressure[ic])
            t = (1.0 - fi) * t_lwtr + fi * t_lice
            t_rad4 = (1.0 - fi) * t_lwtr**4 + fi * t_lice**4
            out["water_saturation_humidity"][ic] = qsat_lwtr
            out["ice_saturation_humidity"][ic] = qsat_lice
            out["saturation_humidity"][ic] = (1.0 - fi) * qsat_lwtr + fi * qsat_lice
            out["surface_temperature"][ic] = t
            out["radiative_temperature_pow4"][ic] = t_rad4
            out["effective_temperature_pow4"][ic] = t_rad4
            out["temperature_interpolation_term"][ic] = t * heat_interpolation_factor_2m[ic]
            out["water_static_energy"][ic] = t_lwtr * constants.CVD
            out["ice_static_energy"][ic] = t_lice * constants.CVD
        return out

    @stencil_tests.input_data_fixture
    def input_data(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid) -> dict:
        def random(low: float, high: float) -> np.ndarray:
            return random_array(data_alloc, grid.num_cells, low, high)

        inputs = dict(
            water_temperature=random(273.15, 300.0),
            ice_temperature=random(240.0, 273.15),
            ice_fraction=fraction_array(data_alloc, grid.num_cells),
            surface_pressure=random(5.0e4, 1.05e5),
            heat_interpolation_factor_2m=random(0.0, 1.0),
        )
        return dict(
            **{name: data_alloc.as_field(value, dims.CellDim) for name, value in inputs.items()},
            **{
                name: data_alloc.zero_field(dims.CellDim) for name in TestComputeLakeBalance.OUTPUTS
            },
            horizontal_start=1,
            horizontal_end=grid.num_cells - 1,
        )
