# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import datetime
import pathlib
from typing import Final

import gt4py.next.typing as gtx_typing
import numpy as np
import pytest
import xarray as xr
from scipy import interpolate, signal

from icon4py.model.common import model_backends, quantities, time, constants as phy_const
from icon4py.model.common.metrics import metrics_attributes
from icon4py.model.common.decomposition import definitions as decomp_defs
from icon4py.model.common.io import io as common_io
from icon4py.model.driver import (
    config as driver_config,
    driver,
    driver_output_sources as output_sources,
    driver_utils,
)
from icon4py.model.testing import definitions as test_defs, grid_utils

from ..fixtures import *  # noqa: F403


AIR_DENSITY: Final = output_sources.standard_name(quantities.RhoOnCellK)
U: Final = output_sources.standard_name(quantities.UOnCellK)
V: Final = output_sources.standard_name(quantities.VOnCellK)
W: Final = output_sources.standard_name(quantities.WOnCellKHalf)
TEMPERATURE: Final = output_sources.standard_name(quantities.TemperatureOnCellK)
WATER_VAPOR: Final = output_sources.standard_name(quantities.QvOnCellK)
WATER_SPECIES: Final = tuple(
    output_sources.standard_name(qty)
    for qty in (
        quantities.QvOnCellK,
        quantities.QcOnCellK,
        quantities.QiOnCellK,
        quantities.QrOnCellK,
        quantities.QsOnCellK,
        quantities.QgOnCellK,
    )
)
LIQUID_WATER_SPECIES: Final = tuple(
    output_sources.standard_name(qty)
    for qty in (
        quantities.QcOnCellK,
        quantities.QrOnCellK,
    )
)
ICE_WATER_SPECIES: Final = tuple(
    output_sources.standard_name(qty)
    for qty in (
        quantities.QiOnCellK,
        quantities.QsOnCellK,
        quantities.QgOnCellK,
    )
)
CONDENSATES: Final = tuple(
    name for name in WATER_SPECIES if name != output_sources.standard_name(quantities.QvOnCellK)
)
SURFACE_WATER_FLUXES: Final = tuple(
    output_sources.standard_name(qty)
    for qty in (
        quantities.RainfallFluxOnCellK,
        quantities.SnowfallFluxOnCellK,
        quantities.GraupelfallFluxOnCellK,
        quantities.IcefallFluxOnCellK,
    )
)
SURFACE_ENERGY_FLUX: Final = output_sources.standard_name(quantities.PrecipitationEnergyFluxOnCellK)


ATMOSPHERIC_STATE_GROUP: Final = "atmospheric_state"
PRECIPITATION_GROUP: Final = "precipitation"
ATMOSPHERIC_STATE_OUTPUT_INTERVAL: Final = datetime.timedelta(minutes=2)
PRECIPITATION_OUTPUT_INTERVAL: Final = time.NumTimeSteps(1)

MASS_RTOL: Final = 1e-12
WATER_RTOL: Final = 1e-12
ENERGY_GAIN_RTOL: Final = 1e-10
ENERGY_RTOL: Final = 3e-5

SPLIT_TIME: Final = datetime.timedelta(minutes=100)
MIN_PROMINENCE: Final = 0.2


def _io_config(output_path: pathlib.Path) -> common_io.IOConfig:
    """Just the fields the checks need: the density and the tracers on a coarse
    schedule, and the surface precipitation every step so its time integral is exact."""
    return common_io.IOConfig(
        output_path=output_path,
        field_groups=[
            common_io.FieldGroupIOConfig(
                basename=ATMOSPHERIC_STATE_GROUP,
                variables=[AIR_DENSITY, *WATER_SPECIES, U, V, W, TEMPERATURE],
                output_interval=ATMOSPHERIC_STATE_OUTPUT_INTERVAL,
                timesteps_per_file=0,
                backend=common_io.OutputBackend.NETCDF,
                mode=common_io.OutputMode.GATHER,
            ),
            common_io.FieldGroupIOConfig(
                basename=PRECIPITATION_GROUP,
                variables=[*SURFACE_WATER_FLUXES, SURFACE_ENERGY_FLUX],
                output_interval=PRECIPITATION_OUTPUT_INTERVAL,
                timesteps_per_file=0,
                backend=common_io.OutputBackend.NETCDF,
                mode=common_io.OutputMode.GATHER,
            ),
        ],
    )


def _open_group(output_path: pathlib.Path, basename: str) -> xr.Dataset:
    files = sorted(output_path.rglob(f"{basename}_*.nc"))
    assert len(files) == 1, f"expected one '{basename}' output file, found {files}"
    return xr.open_dataset(files[0], decode_times=False)


def _open_grid(output_path: pathlib.Path) -> xr.Dataset:
    files = sorted(output_path.rglob("*_ugrid.nc"))
    assert len(files) == 1, f"expected one UGRID file, found {files}"
    return xr.open_dataset(files[0])


def _surface_flux(flux: xr.DataArray) -> xr.DataArray:
    return flux.isel(level=-1) if "level" in flux.dims else flux


def _cumulative_surface_flux(
    surface_flux: np.ndarray,
    flux_times: np.ndarray,
    times: np.ndarray,
    dtime: float,
    weights: np.ndarray,
) -> np.ndarray:
    """Time integral of the horizontal mean of a surface flux (time, cell), at 'times'."""
    np.testing.assert_allclose(
        np.diff(flux_times), dtime, err_msg="precipitation is not output at every time step"
    )
    mean_flux_time_series = np.sum(surface_flux * weights[None, :], axis=-1)
    cumulative = np.concatenate(([0.0], np.cumsum(mean_flux_time_series[1:] * dtime)))
    return np.interp(times, flux_times, cumulative)


def _cumulative_surface_precipitation(
    precipitation: xr.Dataset, times: np.ndarray, dtime: float, weights: np.ndarray
) -> np.ndarray:
    water_flux = sum(_surface_flux(precipitation[name]).values for name in SURFACE_WATER_FLUXES)
    return _cumulative_surface_flux(water_flux, precipitation["time"].values, times, dtime, weights)


def _cumulative_surface_energy_flux(
    precipitation: xr.Dataset, times: np.ndarray, dtime: float, weights: np.ndarray
) -> np.ndarray:
    energy_flux = _surface_flux(precipitation[SURFACE_ENERGY_FLUX]).values
    return _cumulative_surface_flux(
        energy_flux, precipitation["time"].values, times, dtime, weights
    )


def _y_rows(y: np.ndarray, domain_height: float) -> tuple[np.ndarray, np.ndarray]:
    """sorted the y-center of the cells, rounded to 3 decimal places."""
    y_center, y_index = np.unique(np.round(y, 3), return_inverse=True)
    assert y_center[-1] - y_center[0] < domain_height
    return y_center, y_index


def _x_mean(data: np.ndarray, y_index: np.ndarray, area: np.ndarray, nrows: int) -> np.ndarray:
    """Area weighted mean of data over every row of the data (i.e. over x)."""
    return np.bincount(y_index, weights=area * data, minlength=nrows) / np.bincount(
        y_index, weights=area, minlength=nrows
    )


def _profile_maxima(
    y_center: np.ndarray, data: np.ndarray, domain_height: float, min_prominence: float
) -> np.ndarray[tuple[int]]:
    """find the y-coordinate of maxima of a data, using cubic spline interpolation to get a smooth profile."""
    top = float(data.max())
    if top <= 0.0:
        return np.empty(0)
    nfine = y_center.size * 3  # 2048
    spline = interpolate.CubicSpline(
        np.append(y_center, y_center[0] + domain_height),
        np.append(data, data[0]),
        bc_type="periodic",
    )
    y_fine = y_center[0] + np.arange(nfine) * (domain_height / nfine)
    value_fine = spline(y_fine)
    peaks, _ = signal.find_peaks(np.tile(value_fine, 3), prominence=min_prominence * top)
    central_peaks = peaks[(peaks >= nfine) & (peaks < 2 * nfine)] - nfine
    return y_fine[central_peaks]


def _check_mass_conservation(
    atmospheric_state: xr.Dataset,
    precipitation: xr.Dataset,
    weights: np.ndarray,
    dz: np.ndarray,
    dtime: float,
) -> None:
    layer_mass = atmospheric_state[AIR_DENSITY].values * dz[None, :, None]
    q_total = sum(atmospheric_state[name].values for name in WATER_SPECIES)
    air_mass = np.sum(np.sum(layer_mass, axis=1) * weights[None, :], axis=-1)
    water_mass = np.sum(np.sum(q_total * layer_mass, axis=1) * weights[None, :], axis=-1)
    times = atmospheric_state["time"].values
    precipitated_mass = _cumulative_surface_precipitation(precipitation, times, dtime, weights)
    assert precipitated_mass[-1] > 0.0, "no precipitation reached the ground, the budget is trivial"

    np.testing.assert_allclose(
        air_mass,
        air_mass[0],
        rtol=MASS_RTOL,
        atol=0.0,
        err_msg="total air mass is not conserved",
    )
    np.testing.assert_allclose(
        water_mass + precipitated_mass,
        water_mass[0],
        rtol=WATER_RTOL,
        atol=0.0,
        err_msg="total water mass plus the surface precipitation is not conserved",
    )


def _check_energy_conservation(
    atmospheric_state: xr.Dataset,
    precipitation: xr.Dataset,
    weights: np.ndarray,
    dz: np.ndarray,
    dtime: float,
) -> None:
    layer_mass = atmospheric_state[AIR_DENSITY].values * dz[None, :, None]
    q_total = sum(atmospheric_state[name].values for name in WATER_SPECIES)
    qv = atmospheric_state[WATER_VAPOR].values
    qliq = sum(atmospheric_state[name].values for name in LIQUID_WATER_SPECIES)
    qice = sum(atmospheric_state[name].values for name in ICE_WATER_SPECIES)
    u = atmospheric_state[U].values
    v = atmospheric_state[V].values
    w_khalf = atmospheric_state[W].values
    w = 0.5 * (w_khalf[:, :-1, :] + w_khalf[:, 1:, :])
    t = atmospheric_state[TEMPERATURE].values
    half_level_height = atmospheric_state["height"].values
    full_level_height = 0.5 * (half_level_height[:-1] + half_level_height[1:])

    cv_air = phy_const.CVD * (1.0 - q_total) + phy_const.CVV * qv + phy_const.CPL * qliq + phy_const.SPECIFIC_HEAT_CAPACITY_ICE_THERMO * qice
    e_int = (cv_air * t - qliq * phy_const.LATENT_HEAT_FOR_VAPORISATION_INVARIANT - qice * phy_const.LATENT_HEAT_FOR_SUBLIMATION_INVARIANT) * layer_mass
    e_pot = phy_const.GRAV * full_level_height[None, :, None] * layer_mass
    e_kin = 0.5 * (u**2 + v**2 + w**2) * layer_mass
    e_int_total = np.sum(np.sum(e_int, axis=1) * weights[None, :], axis=-1)
    e_pot_total = np.sum(np.sum(e_pot, axis=1) * weights[None, :], axis=-1)
    e_kin_total = np.sum(np.sum(e_kin, axis=1) * weights[None, :], axis=-1)

    times = atmospheric_state["time"].values
    cumulative_energy_flux = _cumulative_surface_energy_flux(precipitation, times, dtime, weights)
    total_energy_time_series = e_int_total + e_pot_total + e_kin_total + cumulative_energy_flux

    # total energy change must be smaller than zero at all times
    assert np.all(total_energy_time_series <= total_energy_time_series[0] * (1.0 + ENERGY_GAIN_RTOL)), (
        "total energy is not conserved, it increased at some time steps"
    )

    np.testing.assert_allclose(
        total_energy_time_series,
        total_energy_time_series[0],
        rtol=ENERGY_RTOL,
        atol=0.0,
        err_msg="total energy loss is too large",
    )


def _check_storm_split(
    atmospheric_state: xr.Dataset, grid: xr.Dataset, area: np.ndarray, dz: np.ndarray
) -> None:
    condensate = sum(atmospheric_state[name].values for name in CONDENSATES)
    water_path = np.sum(
        atmospheric_state[AIR_DENSITY].values * condensate * dz[None, :, None], axis=1
    )

    domain_height = float(grid.attrs["domain_height"])
    y_center, y_index = _y_rows(grid["cell_circumcenter_cartesian_y"].values, domain_height)
    times = atmospheric_state["time"].values
    elapsed = times - times[0]
    tested = np.flatnonzero(elapsed >= SPLIT_TIME.total_seconds() - 1e-6)
    assert tested.size > 0, f"the run ends before {SPLIT_TIME}, no time to test the split at"

    maxima = {
        float(elapsed[it] / 60.0): _profile_maxima(
            y_center=y_center,
            data=_x_mean(data=water_path[it], y_index=y_index, area=area, nrows=y_center.size),
            domain_height=domain_height,
            min_prominence=MIN_PROMINENCE,
        )
        for it in tested
    }
    not_split = {
        t: [round(float(y) * 1e-3, 1) for y in ys] for t, ys in maxima.items() if ys.size != 2
    }
    assert not not_split, (
        f"the x-mean condensed water path does not have two maxima in y at every time after "
        f"{SPLIT_TIME}; maxima (km) at the failing times (min): {not_split}"
    )


@pytest.mark.level("validation")
@pytest.mark.embedded_remap_error
@pytest.mark.parametrize("experiment_case", ["warm_bubble"])
def test_warm_bubble(
    *,
    experiment_case: str,
    experiment_config: driver_config.ExperimentConfig,
    tmp_path: pathlib.Path,
    process_props: decomp_defs.ProcessProperties,
    backend: gtx_typing.Backend,
) -> None:
    output_path = tmp_path / "output"
    config = experiment_config.with_overrides(io=_io_config(output_path))
    grid_manager = driver_utils.create_grid_manager(
        grid_file_path=grid_utils._download_grid_file(test_defs.Grids.TORUS_20X24_5000M),
        vertical_grid_config=config.vertical_grid,
        allocator=model_backends.get_allocator(backend),
        process_props=process_props,
    )
    driver.run_driver(
        config=config,
        grid_manager=grid_manager,
        process_props=process_props,
        backend=backend,
    )
    if process_props.rank != 0:
        return

    atmospheric_state_data = _open_group(output_path, ATMOSPHERIC_STATE_GROUP)
    precipitation_data = _open_group(output_path, PRECIPITATION_GROUP)
    grid_data = _open_grid(output_path)
    for name in (AIR_DENSITY, *WATER_SPECIES, U, V, W, TEMPERATURE):
        assert np.isfinite(atmospheric_state_data[name].values).all(), (
            f"model crashed, {name} is not finite"
        )
    area = grid_data["cell_area"].values
    height = atmospheric_state_data["height"].values
    dz = height[:-1] - height[1:]
    weights = area / area.sum()
    _check_mass_conservation(
        atmospheric_state_data, precipitation_data, weights, dz, config.driver.dtime.total_seconds()
    )
    _check_energy_conservation(
        atmospheric_state_data, precipitation_data, weights, dz, config.driver.dtime.total_seconds()
    )
    _check_storm_split(atmospheric_state_data, grid_data, area, dz)
