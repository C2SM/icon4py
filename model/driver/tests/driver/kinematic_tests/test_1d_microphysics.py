# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
from __future__ import annotations

import datetime
from types import ModuleType
from typing import TYPE_CHECKING

import pytest

import math

from icon4py.model.atmosphere.subgrid_scale_physics.microphysics import (
    microphysics_options as mphys_options,
    saturation_adjustment as satad,
    single_moment_six_class_gscp_graupel as graupel,
)
from icon4py.model.atmosphere.subgrid_scale_physics.muphys import component as muphys_component
from icon4py.model.atmosphere.tracer_advection import tracer_advection, tracer_advection_states
import icon4py.model.common.utils as common_utils
from icon4py.model.common import dimension as dims, field_type_aliases as fa, type_alias as ta, model_backends, state, states, constants as phy_const
from icon4py.model.common.grid import (
    geometry_attributes as geometry_meta,
    geometry_config,
    states as grid_states,
    vertical as v_grid,
    geometry as grid_geometry,
)
from icon4py.model.common.interpolation import interpolation_attributes, interpolation_factory
from icon4py.model.common.metrics import metrics_attributes, metrics_factory
from icon4py.model.common.decomposition import definitions as decomposition_defs
from icon4py.model.common.utils import data_allocation as data_alloc
from icon4py.model.driver import driver_utils
from icon4py.model.testing import definitions, grid_utils

from ..fixtures import *  # noqa: F403

import matplotlib.pyplot as plt
import numpy as np
# from matplotlib import colormaps as cmaps
import colormaps as cmaps
import matplotlib.ticker as mticker


if TYPE_CHECKING:
    import gt4py.next.typing as gtx_typing

    from icon4py.model.common.grid import icon as icon_grid


def setup_plot_style():
    """论文级绘图风格"""
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update({
        "font.size": 14,
        "font.family": "DejaVu Sans",
        "axes.labelsize": 15,
        "axes.titlesize": 16,
        "axes.linewidth": 1.2,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "lines.linewidth": 2,
        "lines.markersize": 6,
        "legend.frameon": True,
    })


def setup_contour_style():
    """论文级绘图风格"""
    plt.rcParams.update({
        "font.size": 9,
        "font.family": "DejaVu Sans",
        "axes.labelsize": 9,
        "axes.titlesize": 10,
        "axes.linewidth": 0.8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "lines.linewidth": 1.4,
        "legend.fontsize": 9,
        "legend.frameon": False,
        "pdf.fonttype": 42,  # embed editable TrueType fonts
    })


PLOT_TOP_HEIGHT = 4000.0 # m
PLOT_END_TIME = 30.0 # min
# time (min), color and line style of the vertical profiles, from light (early) to dark (late)
PROFILE_STYLES = (
    (5.0, "#84b9f3", "-"),
    (10.0, "#338ced", "--"),
    (15.0, "#1b64be", "-."),
    (20.0, "#0e3d7e", ":"),
    (30.0, "#0b0b0b", "-"),
)


def plot_scheme_comparison(
    time: np.ndarray,
    z: np.ndarray,
    nwp_data: np.ndarray,
    aes_data: np.ndarray,
    symbol: str,
    filename: str,
) -> None:
    """
    Plot the NWP and the AES result and their difference side by side.

    Every time-height contour plot has the vertical profiles at the times of
    PROFILE_STYLES next to it. The figure is written as png and as pdf.

    Args:
        time: time of the data [min]
        z: height of the full levels [m]
        nwp_data: NWP mixing ratio (level, time) [g kg-1]
        aes_data: AES mixing ratio (level, time) [g kg-1]
        symbol: symbol of the mixing ratio in the axis labels
        filename: name of the figure without extension
    """
    shown = z <= PLOT_TOP_HEIGHT
    data_min = max(0.0, min(nwp_data[shown].min(), aes_data[shown].min()))
    data_max = max(nwp_data[shown].max(), aes_data[shown].max())
    if data_max <= 0.0:
        print(f"Skip '{filename}': there is no {symbol} in either scheme.")
        return
    difference = aes_data - nwp_data
    difference_max = np.abs(difference[shown]).max() or data_max

    def scale_and_unit(maximum: float) -> tuple[float, str]:
        """Move the power of ten of very small or large values into the unit."""
        exponent = math.floor(math.log10(maximum))
        if -2 <= exponent <= 2:
            return 1.0, "g kg$^{-1}$"
        return 10.0**-exponent, f"10$^{{{exponent}}}$ g kg$^{{-1}}$"

    data_scale, data_unit = scale_and_unit(data_max)
    difference_scale, difference_unit = scale_and_unit(difference_max)

    # the color scales end on round numbers, the one of the difference is symmetric around zero
    data_ticks = mticker.MaxNLocator(5).tick_values(
        data_min * data_scale, data_max * data_scale
    )
    difference_ticks = mticker.MaxNLocator(4, symmetric=True).tick_values(
        -difference_max * difference_scale, difference_max * difference_scale
    )
    data_style = (cmaps.batloww.reversed(), data_ticks, f"{symbol} ({data_unit})")
    difference_style = (cmaps.vik, difference_ticks, f"\u0394{symbol} ({difference_unit})")

    fig, axes = plt.subplots(
        1, 6, figsize=(11.0, 3.9), sharey=True, width_ratios=[1.0, 0.55] * 3, layout="constrained"
    )
    contours = []
    for i, (title, data, (cmap, ticks, label)) in enumerate((
        ("NWP", nwp_data * data_scale, data_style),
        ("AES", aes_data * data_scale, data_style),
        ("AES \u2212 NWP", difference * difference_scale, difference_style),
    )):
        contour_ax, profile_ax = axes[2 * i], axes[2 * i + 1]

        # an odd number of color bins, so that zero is in the middle of the neutral one
        contour = contour_ax.contourf(
            time, z, data, levels=np.linspace(ticks[0], ticks[-1], 102), cmap=cmap, zorder=-1
        )
        # only the contours are an image in the pdf: small file, no seams between the levels
        contour_ax.set_rasterization_zorder(0)
        contours.append(contour)
        contour_ax.set_xlim(0.0, PLOT_END_TIME)
        contour_ax.set_xticks([0, 10, 20, 30])
        contour_ax.set_xlabel("Time (min)")

        for profile_time, color, linestyle in PROFILE_STYLES:
            time_index = np.argmin(np.abs(time - profile_time))
            profile_ax.plot(
                data[:, time_index],
                z,
                color=color,
                linestyle=linestyle,
                label=f"{profile_time:.0f} min",
            )
            if profile_time < PLOT_END_TIME:
                contour_ax.axvline(profile_time, color="0.45", linewidth=0.6, linestyle="--")
        profile_ax.set_xlim(ticks[0], ticks[-1])
        profile_ax.xaxis.set_major_locator(mticker.MaxNLocator(2, symmetric=ticks[0] < 0.0))
        profile_ax.set_xlabel(label)
        profile_ax.grid(color="0.9", linewidth=0.5)
        if ticks[0] < 0.0:
            profile_ax.axvline(0.0, color="0.45", linewidth=0.6)

        for letter, ax in zip("abcdef"[2 * i : 2 * i + 2], (contour_ax, profile_ax)):
            ax.set_title(f"({letter})", loc="left", fontweight="bold")
        contour_ax.set_title(title)

    axes[0].set_ylim(0.0, PLOT_TOP_HEIGHT)
    axes[0].set_yticks([0, 500, 1000, 1500, 2000])
    axes[0].set_ylabel("z (m)")

    for contour, contour_axes, (_, ticks, label), aspect in (
        (contours[0], axes[:4], data_style, 40),
        (contours[2], axes[4:], difference_style, 20),
    ):
        colorbar = fig.colorbar(
            contour, ax=contour_axes, location="bottom", ticks=ticks, shrink=0.8, aspect=aspect
        )
        colorbar.set_label(label)

    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=len(PROFILE_STYLES))

    fig.savefig(f"{filename}.png", dpi=600)
    fig.savefig(f"{filename}.pdf", dpi=600)
    plt.close(fig)


ADVECTED_TRACERS = ("qv", "qc", "qr", "qi", "qs", "qg")
VERTICAL_WIND_PERIOD = ta.wpfloat("900.0") # s
VERTICAL_WIND_SPEED = ta.wpfloat("3.0")


def set_warm1_condition(
    metrics_field_source: metrics_factory.MetricsFieldsFactory,
    num_levels: int,
    prognostic_state: states.PrognosticState,
    diagnostic_state: states.Diagnostics,
    tracer_states: common_utils.TimeStepPair[states.TracerState],
    advection_diagnostic_state: states.AdvectionDiagnostics,
    rho_ifc: data_alloc.NDArray,
    xp: ModuleType,
) -> None:
    ddqz_z_full_ndarray = metrics_field_source.get(metrics_attributes.DDQZ_Z_FULL).ndarray
    full_level_height = metrics_field_source.get(metrics_attributes.Z_MC).ndarray[0, :]
    half_level_height = metrics_field_source.get(metrics_attributes.CELL_HEIGHT_ON_HALF_LEVEL).ndarray[0, :]
    rho_ndarray = prognostic_state.rho.ndarray
    exner_ndarray = prognostic_state.exner.ndarray
    temperature_ndarray = diagnostic_state.temperature.ndarray
    virtual_temperature_ndarray = diagnostic_state.virtual_temperature.ndarray
    potential_temperature_ndarray = xp.zeros((temperature_ndarray.shape[0], num_levels), dtype=ta.wpfloat)
    pressure_ndarray = diagnostic_state.pressure.ndarray
    airmass_now_ndarray = advection_diagnostic_state.airmass_now.ndarray
    qv_ndarray = tracer_states.current.qv.ndarray
    qc_ndarray = tracer_states.current.qc.ndarray
    qr_ndarray = tracer_states.current.qr.ndarray
    qi_ndarray = tracer_states.current.qi.ndarray
    qs_ndarray = tracer_states.current.qs.ndarray
    qg_ndarray = tracer_states.current.qg.ndarray
    qv_next_ndarray = tracer_states.next.qv.ndarray
    qc_next_ndarray = tracer_states.next.qc.ndarray
    qr_next_ndarray = tracer_states.next.qr.ndarray
    qi_next_ndarray = tracer_states.next.qi.ndarray
    qs_next_ndarray = tracer_states.next.qs.ndarray
    qg_next_ndarray = tracer_states.next.qg.ndarray

    potential_temperature_ifc_ndarray = xp.zeros((temperature_ndarray.shape[0], num_levels + 1), dtype=ta.wpfloat)
    potential_temperature_ifc_ndarray[:, -1] = ta.wpfloat("297.9")
    for k in range(num_levels - 1, -1, -1):
        if full_level_height[k] <= 740.0:
            potential_temperature_ndarray[:, k] = ta.wpfloat("297.9")
            qv_ndarray[:, k] = ( 0.015 * (740.0 - full_level_height[k]) + 0.0138 * full_level_height[k] ) / 740.0
        else:
            potential_temperature_ndarray[:, k] = ( 297.9 * (3260.0 - full_level_height[k]) + 312.66 * (full_level_height[k] - 740.0) ) / (3260.0 - 740.0)
            qv_ndarray[:, k] = ( 0.0138 * (3260.0 - full_level_height[k]) + 0.0024 * (full_level_height[k] - 740.0) ) / (3260.0 - 740.0)
        if half_level_height[k] <= 740.0:
            potential_temperature_ifc_ndarray[:, k] = ta.wpfloat("297.9")
        else:
            potential_temperature_ifc_ndarray[:, k] = ( 297.9 * (3260.0 - half_level_height[k]) + 312.66 * (half_level_height[k] - 740.0) ) / (3260.0 - 740.0)

    # rho(1)=p_surf/(Ru*theta_ref(1))
    # exner(1,:)=(p_surf/p0)**r_on_cp-g*z(1)/(cp*theta_ref(1))
    # do k=1,nz-1
    #     exner(k+1,:)=exner(k,:)- &
    #         g*(z(k+1)-z(k))/(cp*.5*(theta_ref(k)+theta_ref(k+1)))
    #     rho(k+1)=p0*exner(k+1,1)**(1./r_on_cp-1)/(Ru*theta_ref(k+1))
    # end do
    bottom_level_pressure = ta.wpfloat("101325.0") # Pa
    exner_ndarray[:, -1] = (
        bottom_level_pressure / phy_const.P0REF
    )**phy_const.RD_O_CPD - phy_const.GRAV * full_level_height[None, -1] / (
        phy_const.CPD * potential_temperature_ndarray[:, -1]
    )
    for k in range(num_levels - 2, -1, -1):
        exner_ndarray[:, k] = exner_ndarray[:, k + 1] - phy_const.GRAV * (
            full_level_height[k] - full_level_height[k + 1]
        ) / (phy_const.CPD * potential_temperature_ifc_ndarray[:, k + 1])
    rho_ndarray[:, :] = (
        exner_ndarray[:, :] ** phy_const.CVD_O_RD * phy_const.P0REF / (phy_const.RD * potential_temperature_ndarray[:, :])
    )
    temperature_ndarray[:, :] = potential_temperature_ndarray[:, :] * exner_ndarray[:, :]
    pressure_ndarray[:, :] = phy_const.P0REF * exner_ndarray[:, :] ** phy_const.CPD_O_RD
    virtual_temperature_ndarray[:, :] = temperature_ndarray[:, :] * (
        ta.wpfloat("1.0") + phy_const.RV_O_RD_MINUS_1 * qv_ndarray[:, :] # - qsum = 0
    )
    # temperature_ndarray[:,:] = potential_temperature_ndarray[:,:] * (pressure_ndarray[:,:] / phy_const.P0REF) ** phy_const.RD_O_CPD

    # the density is constant in time; on the half levels above the surface it is interpolated
    # from the full levels (constant layer thickness)
    airmass_now_ndarray[:,:] = rho_ndarray * ddqz_z_full_ndarray

    rho_ifc[:,1:] = 0.5 * (rho_ndarray[:,:-1] + rho_ndarray[:,1:])
    
    qv_next_ndarray[:,:] = qv_ndarray[:,:]
    qc_ndarray[:,:] = ta.wpfloat("0.0")
    qc_next_ndarray[:,:] = ta.wpfloat("0.0")
    qr_ndarray[:,:] = ta.wpfloat("0.0")
    qr_next_ndarray[:,:] = ta.wpfloat("0.0")
    qi_ndarray[:,:] = ta.wpfloat("0.0")
    qi_next_ndarray[:,:] = ta.wpfloat("0.0")
    qs_ndarray[:,:] = ta.wpfloat("0.0")
    qs_next_ndarray[:,:] = ta.wpfloat("0.0")
    qg_ndarray[:,:] = ta.wpfloat("0.0")
    qg_next_ndarray[:,:] = ta.wpfloat("0.0")


def initialize_nwp_graupel(
    metrics_field_source: metrics_factory.MetricsFieldsFactory,
    grid: icon_grid.IconGrid,
    vertical_params: v_grid.VerticalGrid,
    backend: gtx_typing.Backend,
) -> tuple[
    satad.SaturationAdjustment,
    graupel.SingleMomentSixClassIconGraupel,
]:
    config = satad.SaturationAdjustmentConfig(
        tolerance=1e-3,
        max_iter=10,
    )

    satad_metric_state = satad.MetricStateSaturationAdjustment(
        ddqz_z_full=metrics_field_source.get(metrics_attributes.DDQZ_Z_FULL),
    )
    saturation_adjustment = satad.SaturationAdjustment(
        config=config,
        grid=grid,
        metric_state=satad_metric_state,
        vertical_params=vertical_params,
        backend=backend,
    )
    
    graupel_config = graupel.SingleMomentSixClassIconGraupelConfig(
        liquid_autoconversion_option=mphys_options.LiquidAutoConversionType.SEIFERT_BEHENG,
        # rain_mu=ta.wpfloat("0.0"),
        # rain_n0=ta.wpfloat("1.0"),
    )

    graupel_metric_state = graupel.MetricStateIconGraupel(
        ddqz_z_full=metrics_field_source.get(metrics_attributes.DDQZ_Z_FULL),
    )
    
    graupel_microphysics = graupel.SingleMomentSixClassIconGraupel(
        graupel_config=graupel_config,
        grid=grid,
        metric_state=graupel_metric_state,
        vertical_params=vertical_params,
        backend=backend,
    )

    return saturation_adjustment, graupel_microphysics


def initialize_aes_graupel(
    metrics_field_source: metrics_factory.MetricsFieldsFactory,
    grid: icon_grid.IconGrid,
    dtime: ta.wpfloat,
    qnc: ta.wpfloat,
    backend,
) -> muphys_component.Muphys:
    muphys = muphys_component.Muphys(
        grid=grid,
        dtime=datetime.timedelta(seconds=float(dtime)),
        qnc=qnc,
        dz=metrics_field_source.get(metrics_attributes.DDQZ_Z_FULL),
        backend=backend,
    )
    return muphys


def initialize_tracer_advection(
    metrics_field_source: metrics_factory.MetricsFieldsFactory,
    interpolation_field_source: interpolation_factory.InterpolationFieldsFactory,
    geometry_field_source: grid_geometry.GridGeometry,
    grid: icon_grid.IconGrid,
    allocator: gtx_typing.Allocator,
    backend: gtx_typing.Backend,
    exchange: decomposition_defs.ExchangeRuntime,
) -> tracer_advection.Advection:
    advection_config = tracer_advection.AdvectionConfig(
        horizontal_advection_type=tracer_advection.HorizontalAdvectionType.NO_ADVECTION,
        horizontal_advection_limiter=tracer_advection.HorizontalAdvectionLimiter.NO_LIMITER,
        vertical_advection_type=tracer_advection.VerticalAdvectionType.THIRD_ORDER_PPM,
        vertical_advection_limiter=tracer_advection.VerticalAdvectionLimiter.SEMI_MONOTONIC,
    )

    # as in 'driver_utils.initialize_granules'
    cell_geometry = grid_states.CellParams(
        cell_center_lat=geometry_field_source.get(geometry_meta.CELL_LAT),
        cell_center_lon=geometry_field_source.get(geometry_meta.CELL_LON),
        area=geometry_field_source.get(geometry_meta.CELL_AREA),
        mean_cell_area=geometry_field_source.get_scalar(geometry_meta.MEAN_CELL_AREA),
    )
    edge_geometry = grid_states.EdgeParams(
        tangent_orientation=geometry_field_source.get(geometry_meta.TANGENT_ORIENTATION),
        inverse_primal_edge_lengths=geometry_field_source.get(
            f"inverse_of_{geometry_meta.EDGE_LENGTH}"
        ),
        inverse_dual_edge_lengths=geometry_field_source.get(
            f"inverse_of_{geometry_meta.DUAL_EDGE_LENGTH}"
        ),
        inverse_vertex_vertex_lengths=geometry_field_source.get(
            f"inverse_of_{geometry_meta.VERTEX_VERTEX_LENGTH}"
        ),
        primal_normal_vert=(
            geometry_field_source.get(geometry_meta.EDGE_NORMAL_VERTEX_U),
            geometry_field_source.get(geometry_meta.EDGE_NORMAL_VERTEX_V),
        ),
        dual_normal_vert=(
            geometry_field_source.get(geometry_meta.EDGE_TANGENT_VERTEX_U),
            geometry_field_source.get(geometry_meta.EDGE_TANGENT_VERTEX_V),
        ),
        primal_normal_cell=(
            geometry_field_source.get(geometry_meta.EDGE_NORMAL_CELL_U),
            geometry_field_source.get(geometry_meta.EDGE_NORMAL_CELL_V),
        ),
        dual_normal_cell=(
            geometry_field_source.get(geometry_meta.EDGE_TANGENT_CELL_U),
            geometry_field_source.get(geometry_meta.EDGE_TANGENT_CELL_V),
        ),
        edge_areas=geometry_field_source.get(geometry_meta.EDGE_AREA),
        coriolis_frequency=geometry_field_source.get(geometry_meta.CORIOLIS_PARAMETER),
        edge_center=(
            geometry_field_source.get(geometry_meta.EDGE_LAT),
            geometry_field_source.get(geometry_meta.EDGE_LON),
        ),
        primal_normal=(
            geometry_field_source.get(geometry_meta.EDGE_NORMAL_U),
            geometry_field_source.get(geometry_meta.EDGE_NORMAL_V),
        ),
        edge_cell_distances=geometry_field_source.get(geometry_meta.EDGE_CELL_DISTANCE),
    )

    lsq_pseudoinv = interpolation_field_source.get(interpolation_attributes.LSQ_PSEUDOINV)
    deepatmo_shallow_factor = data_alloc.constant_field(
        grid, 1.0, dims.KDim, allocator=allocator
    )
    advection_granule = tracer_advection.convert_config_to_advection(
        grid=grid,
        backend=backend,
        config=advection_config,
        interpolation_state=tracer_advection_states.AdvectionInterpolationState(
            geofac_div=interpolation_field_source.get(interpolation_attributes.GEOFAC_DIV),
            rbf_vec_coeff_e=interpolation_field_source.get(
                interpolation_attributes.RBF_VEC_COEFF_E
            ),
            pos_on_tplane_e_1=interpolation_field_source.get(
                interpolation_attributes.POS_ON_TPLANE_E_X
            ),
            pos_on_tplane_e_2=interpolation_field_source.get(
                interpolation_attributes.POS_ON_TPLANE_E_Y
            ),
        ),
        least_squares_state=tracer_advection_states.AdvectionLeastSquaresState(
            lsq_pseudoinv_1=lsq_pseudoinv[:, 0, :],
            lsq_pseudoinv_2=lsq_pseudoinv[:, 1, :],
        ),
        metric_state=tracer_advection_states.AdvectionMetricState(
            # Shallow atmosphere: the deep-atmosphere modification factors are 1, as
            # in ICON with 'ldeepatmo = .FALSE.' (mo_nonhydro_state.f90 initialises
            # them to 1 and only mo_vertical_grid.f90 overwrites them, guarded by
            # 'ldeepatmo'). Using the factory's deep-atmosphere values here would be
            # inconsistent with the dycore, which has no deep-atmosphere mode, and
            # with the airmass (rho * ddqz_z_full * deepatmo_vol) that tracer
            # advection divides by.
            deepatmo_divh=deepatmo_shallow_factor,
            deepatmo_divzl=deepatmo_shallow_factor,
            deepatmo_divzu=deepatmo_shallow_factor,
            ddqz_z_full=metrics_field_source.get(metrics_attributes.DDQZ_Z_FULL),
        ),
        edge_params=edge_geometry,
        cell_params=cell_geometry,
        exchange=exchange,
    )

    return advection_granule


def initialize_tendency_fields(
    grid: icon_grid.IconGrid,
    allocator: gtx_typing.Allocator,
) -> tuple[
    data_alloc.NDArray,
    data_alloc.NDArray,
    data_alloc.NDArray,
    data_alloc.NDArray,
    data_alloc.NDArray,
    data_alloc.NDArray,
    data_alloc.NDArray,
]:
    temperature_tendency = data_alloc.zero_field(
        grid, dims.CellDim, dims.KDim, dtype=ta.wpfloat, allocator=allocator
    )
    qv_tendency = data_alloc.zero_field(
        grid, dims.CellDim, dims.KDim, dtype=ta.wpfloat, allocator=allocator
    )
    qc_tendency = data_alloc.zero_field(
        grid, dims.CellDim, dims.KDim, dtype=ta.wpfloat, allocator=allocator
    )
    qr_tendency = data_alloc.zero_field(
        grid, dims.CellDim, dims.KDim, dtype=ta.wpfloat, allocator=allocator
    )
    qi_tendency = data_alloc.zero_field(
        grid, dims.CellDim, dims.KDim, dtype=ta.wpfloat, allocator=allocator
    )
    qs_tendency = data_alloc.zero_field(
        grid, dims.CellDim, dims.KDim, dtype=ta.wpfloat, allocator=allocator
    )
    qg_tendency = data_alloc.zero_field(
        grid, dims.CellDim, dims.KDim, dtype=ta.wpfloat, allocator=allocator
    )
    
    return (
        temperature_tendency,
        qv_tendency,
        qc_tendency,
        qr_tendency,
        qi_tendency,
        qs_tendency,
        qg_tendency,
    )


def set_vertical_wind(
    dtime: ta.wpfloat,
    w: float,
    rho_ifc: data_alloc.NDArray,
    mass_flx_ic: data_alloc.NDArray,
    airmass_now: data_alloc.NDArray,
    airmass_new: data_alloc.NDArray,
) -> None:
    mass_flx_ic[:,:-1] = rho_ifc * w
    airmass_new[:,:] = airmass_now + dtime * (mass_flx_ic[:,1:] - mass_flx_ic[:,:-1])


def perform_nwp_timeloop(
    dtime: ta.wpfloat,
    timesteps: int,
    num_levels: int,
    prognostic_state: states.PrognosticState,
    diagnostic_state: states.Diagnostics,
    tracer_states: common_utils.TimeStepPair[states.TracerState],
    advection_diagnostic_state: states.AdvectionDiagnostics,
    prep_adv: states.PrepAdvection,
    qnc: fa.CellField[ta.wpfloat],
    rho_ifc: data_alloc.NDArray,
    z_mc: data_alloc.NDArray,
    nwp_graupel: graupel.SingleMomentSixClassIconGraupel,
    nwp_satad: satad.SaturationAdjustment,
    advection: tracer_advection.Advection,
    grid: icon_grid.IconGrid,
    allocator: gtx_typing.Allocator,
    xp: ModuleType,
) -> tuple[
    data_alloc.NDArray,
    data_alloc.NDArray,
    data_alloc.NDArray,
    data_alloc.NDArray,
    data_alloc.NDArray,
    data_alloc.NDArray,
    data_alloc.NDArray,
    data_alloc.NDArray,
]:
    (
        temperature_tendency,
        qv_tendency,
        qc_tendency,
        qr_tendency,
        qi_tendency,
        qs_tendency,
        qg_tendency,
    ) = initialize_tendency_fields(grid=grid, allocator=allocator)
    temperature_tendency_ndarray = temperature_tendency.ndarray
    qv_tendency_ndarray = qv_tendency.ndarray
    qc_tendency_ndarray = qc_tendency.ndarray
    qr_tendency_ndarray = qr_tendency.ndarray
    qi_tendency_ndarray = qi_tendency.ndarray
    qs_tendency_ndarray = qs_tendency.ndarray
    qg_tendency_ndarray = qg_tendency.ndarray

    rho_ndarray = prognostic_state.rho.ndarray
    temperature_ndarray = diagnostic_state.temperature.ndarray
    pressure_ndarray = diagnostic_state.pressure.ndarray

    nwp_data_qv = xp.zeros((num_levels,timesteps), dtype=ta.wpfloat)
    nwp_data_qc = xp.zeros((num_levels,timesteps), dtype=ta.wpfloat)
    nwp_data_qr = xp.zeros((num_levels,timesteps), dtype=ta.wpfloat)
    nwp_data_qi = xp.zeros((num_levels,timesteps), dtype=ta.wpfloat)
    nwp_data_qs = xp.zeros((num_levels,timesteps), dtype=ta.wpfloat)
    nwp_data_qg = xp.zeros((num_levels,timesteps), dtype=ta.wpfloat)
    nwp_data_time = xp.zeros(timesteps, dtype=ta.wpfloat)
    nwp_data_z = xp.array(z_mc, copy=True)
    
    for i in range(timesteps):
        qv_ndarray = tracer_states.current.qv.ndarray
        qc_ndarray = tracer_states.current.qc.ndarray
        qi_ndarray = tracer_states.current.qi.ndarray
        qr_ndarray = tracer_states.current.qr.ndarray
        qs_ndarray = tracer_states.current.qs.ndarray
        qg_ndarray = tracer_states.current.qg.ndarray
        
        nwp_data_qv[:,i] = xp.mean(qv_ndarray, axis=0)
        nwp_data_qc[:,i] = xp.mean(qc_ndarray, axis=0)
        nwp_data_qr[:,i] = xp.mean(qr_ndarray, axis=0)
        nwp_data_qi[:,i] = xp.mean(qi_ndarray, axis=0)
        nwp_data_qs[:,i] = xp.mean(qs_ndarray, axis=0)
        nwp_data_qg[:,i] = xp.mean(qg_ndarray, axis=0)
        nwp_data_time[i] = i * dtime / 60.0
        
        temperature_tendency_ndarray[:,:] = ta.wpfloat("0.0")
        qv_tendency_ndarray[:,:] = ta.wpfloat("0.0")
        qc_tendency_ndarray[:,:] = ta.wpfloat("0.0")
        nwp_satad.run(
            dtime=dtime,
            rho=prognostic_state.rho,
            temperature=diagnostic_state.temperature,
            qv=tracer_states.current.qv,
            qc=tracer_states.current.qc,
            temperature_tendency=temperature_tendency,
            qv_tendency=qv_tendency,
            qc_tendency=qc_tendency,
        )
        temperature_ndarray += temperature_tendency_ndarray * dtime
        qv_ndarray += qv_tendency_ndarray * dtime
        qc_ndarray += qc_tendency_ndarray * dtime

        temperature_tendency_ndarray[:,:] = ta.wpfloat("0.0")
        qv_tendency_ndarray[:,:] = ta.wpfloat("0.0")
        qc_tendency_ndarray[:,:] = ta.wpfloat("0.0")
        qr_tendency_ndarray[:,:] = ta.wpfloat("0.0")
        qi_tendency_ndarray[:,:] = ta.wpfloat("0.0")
        qs_tendency_ndarray[:,:] = ta.wpfloat("0.0")
        qg_tendency_ndarray[:,:] = ta.wpfloat("0.0")
        nwp_graupel.run(
            dtime=dtime,
            rho=prognostic_state.rho,
            temperature=diagnostic_state.temperature,
            pressure=diagnostic_state.pressure,
            qv=tracer_states.current.qv,
            qc=tracer_states.current.qc,
            qr=tracer_states.current.qr,
            qi=tracer_states.current.qi,
            qs=tracer_states.current.qs,
            qg=tracer_states.current.qg,
            qnc=qnc,
            temperature_tendency=temperature_tendency,
            qv_tendency=qv_tendency,
            qc_tendency=qc_tendency,
            qr_tendency=qr_tendency,
            qi_tendency=qi_tendency,
            qs_tendency=qs_tendency,
            qg_tendency=qg_tendency,
        )
        temperature_ndarray += temperature_tendency_ndarray * dtime
        qv_ndarray += qv_tendency_ndarray * dtime
        qc_ndarray += qc_tendency_ndarray * dtime
        qr_ndarray += qr_tendency_ndarray * dtime
        qi_ndarray += qi_tendency_ndarray * dtime
        qs_ndarray += qs_tendency_ndarray * dtime
        qg_ndarray += qg_tendency_ndarray * dtime

        temperature_tendency_ndarray[:,:] = ta.wpfloat("0.0")
        qv_tendency_ndarray[:,:] = ta.wpfloat("0.0")
        qc_tendency_ndarray[:,:] = ta.wpfloat("0.0")
        nwp_satad.run(
            dtime=dtime,
            rho=prognostic_state.rho,
            temperature=diagnostic_state.temperature,
            qv=tracer_states.current.qv,
            qc=tracer_states.current.qc,
            temperature_tendency=temperature_tendency,
            qv_tendency=qv_tendency,
            qc_tendency=qc_tendency,
        )
        temperature_ndarray += temperature_tendency_ndarray * dtime
        qv_ndarray += qv_tendency_ndarray * dtime
        qc_ndarray += qc_tendency_ndarray * dtime

        # one call for all tracers: the order of the splitting alternates with every call
        advection.run(
            tracer_advection.Advection.Input(
                **{name: getattr(tracer_states.current, name) for name in ADVECTED_TRACERS},
                airmass_now=advection_diagnostic_state.airmass_now,
                airmass_new=advection_diagnostic_state.airmass_new,
                grf_tend_tracer=advection_diagnostic_state.grf_tend_tracer,
                vn_traj=prep_adv.vn_traj,
                mass_flx_me=prep_adv.mass_flx_me,
                mass_flx_ic=prep_adv.dynamical_vertical_mass_flux_at_cells_on_half_levels,
                dtime=dtime,
            ),
            tracer_advection.Advection.Output(
                **{name: getattr(tracer_states.next, name) for name in ADVECTED_TRACERS},
                hfl_tracer=advection_diagnostic_state.hfl_tracer,
                vfl_tracer=advection_diagnostic_state.vfl_tracer,
            ),
        )
        tracer_states.swap()

        # force upper boundary condition:
        qv_ndarray = tracer_states.current.qv.ndarray
        qc_ndarray = tracer_states.current.qc.ndarray
        qv_ndarray[:,0] = qv_ndarray[:,1]
        if (i + 1.0) * dtime < VERTICAL_WIND_PERIOD:
            vertical_wind = VERTICAL_WIND_SPEED * math.sin( math.pi * (i + ta.wpfloat("1.0")) * dtime / VERTICAL_WIND_PERIOD )
        else:
            vertical_wind = ta.wpfloat("0.0")
        set_vertical_wind(
            dtime=dtime,
            w=vertical_wind,
            rho_ifc=rho_ifc,
            mass_flx_ic=prep_adv.dynamical_vertical_mass_flux_at_cells_on_half_levels.ndarray,
            airmass_now=advection_diagnostic_state.airmass_now.ndarray,
            airmass_new=advection_diagnostic_state.airmass_new.ndarray,
        )

        print("===== NWP =====")
        if i % 60 == 0:
            # print("time step", i)
            # for k in range(num_levels):
            #     print(k, xp.mean(qv_ndarray[:,k]), xp.mean(mass_flx_ic_ndarray[:,k]))
            # print("===end===")  
            print("time step", i)
            print("max t, qv, qc tendencies:", xp.max(xp.abs(temperature_tendency.ndarray)), xp.max(xp.abs(qv_tendency.ndarray)), xp.max(xp.abs(qc_tendency.ndarray)))
            print("max qr, qi, qs, qg tendencies:", xp.max(xp.abs(qr_tendency.ndarray)), xp.max(xp.abs(qi_tendency.ndarray)), xp.max(xp.abs(qs_tendency.ndarray)), xp.max(xp.abs(qg_tendency.ndarray)))
            print("precipitation flux: ", xp.mean(nwp_graupel.rain_precipitation_flux.ndarray[:, -1]*3600.0)) # / 1000 * 3600 * 1000, convert from kg m-2 s-1 to mm h-1, kg -> m, s-1 to h-1, mm -> m
            print("max t rho pres qv qc: ", xp.max(temperature_ndarray), xp.max(rho_ndarray), xp.max(pressure_ndarray), xp.max(qv_ndarray), xp.max(qc_ndarray))
            print("min t rho pres qv qc: ", xp.min(temperature_ndarray), xp.min(rho_ndarray), xp.min(pressure_ndarray), xp.min(qv_ndarray), xp.min(qc_ndarray))
            print("===end===")

    return (
        nwp_data_time,
        nwp_data_z,
        nwp_data_qv,
        nwp_data_qc,
        nwp_data_qr,
        nwp_data_qi,
        nwp_data_qs,
        nwp_data_qg,
    )


def perform_aes_timeloop(
    dtime: ta.wpfloat,
    timesteps: int,
    num_levels: int,
    prognostic_state: states.PrognosticState,
    diagnostic_state: states.Diagnostics,
    tracer_states: common_utils.TimeStepPair[states.TracerState],
    advection_diagnostic_state: states.AdvectionDiagnostics,
    prep_adv: states.PrepAdvection,
    rho_ifc: data_alloc.NDArray,
    z_mc: data_alloc.NDArray,
    aes_graupel: muphys_component.Muphys,
    advection: tracer_advection.Advection,
    grid: icon_grid.IconGrid,
    allocator: gtx_typing.Allocator,
    xp: ModuleType,
) -> tuple[
    data_alloc.NDArray,
    data_alloc.NDArray,
    data_alloc.NDArray,
    data_alloc.NDArray,
    data_alloc.NDArray,
    data_alloc.NDArray,
    data_alloc.NDArray,
    data_alloc.NDArray,
]:
    # muphys overwrites its outputs in every step, so they are allocated only once
    aes_output = state.allocate(muphys_component.Muphys.Output, grid, allocator)
    temperature_tendency_ndarray = aes_output.tend_temperature.ndarray
    qv_tendency_ndarray = aes_output.tend_qv.ndarray
    qc_tendency_ndarray = aes_output.tend_qc.ndarray
    qr_tendency_ndarray = aes_output.tend_qr.ndarray
    qi_tendency_ndarray = aes_output.tend_qi.ndarray
    qs_tendency_ndarray = aes_output.tend_qs.ndarray
    qg_tendency_ndarray = aes_output.tend_qg.ndarray

    rho_ndarray = prognostic_state.rho.ndarray
    temperature_ndarray = diagnostic_state.temperature.ndarray
    pressure_ndarray = diagnostic_state.pressure.ndarray

    aes_data_qv = xp.zeros((num_levels,timesteps), dtype=ta.wpfloat)
    aes_data_qc = xp.zeros((num_levels,timesteps), dtype=ta.wpfloat)
    aes_data_qr = xp.zeros((num_levels,timesteps), dtype=ta.wpfloat)
    aes_data_qi = xp.zeros((num_levels,timesteps), dtype=ta.wpfloat)
    aes_data_qs = xp.zeros((num_levels,timesteps), dtype=ta.wpfloat)
    aes_data_qg = xp.zeros((num_levels,timesteps), dtype=ta.wpfloat)
    aes_data_time = xp.zeros(timesteps, dtype=ta.wpfloat)
    aes_data_z = xp.array(z_mc, copy=True)
    
    for i in range(timesteps):
        qv_ndarray = tracer_states.current.qv.ndarray
        qc_ndarray = tracer_states.current.qc.ndarray
        qi_ndarray = tracer_states.current.qi.ndarray
        qr_ndarray = tracer_states.current.qr.ndarray
        qs_ndarray = tracer_states.current.qs.ndarray
        qg_ndarray = tracer_states.current.qg.ndarray
        
        aes_data_qv[:,i] = xp.mean(qv_ndarray, axis=0)
        aes_data_qc[:,i] = xp.mean(qc_ndarray, axis=0)
        aes_data_qr[:,i] = xp.mean(qr_ndarray, axis=0)
        aes_data_qi[:,i] = xp.mean(qi_ndarray, axis=0)
        aes_data_qs[:,i] = xp.mean(qs_ndarray, axis=0)
        aes_data_qg[:,i] = xp.mean(qg_ndarray, axis=0)
        aes_data_time[i] = i * dtime / 60.0
        
        # muphys includes the saturation adjustment before and after the graupel scheme
        aes_graupel.run(
            muphys_component.Muphys.Input(
                te=diagnostic_state.temperature,
                p=diagnostic_state.pressure,
                rho=prognostic_state.rho,
                qv=tracer_states.current.qv,
                qc=tracer_states.current.qc,
                qi=tracer_states.current.qi,
                qr=tracer_states.current.qr,
                qs=tracer_states.current.qs,
                qg=tracer_states.current.qg,
            ),
            aes_output,
        )
        temperature_ndarray += temperature_tendency_ndarray * dtime
        qv_ndarray += qv_tendency_ndarray * dtime
        qc_ndarray += qc_tendency_ndarray * dtime
        qr_ndarray += qr_tendency_ndarray * dtime
        qi_ndarray += qi_tendency_ndarray * dtime
        qs_ndarray += qs_tendency_ndarray * dtime
        qg_ndarray += qg_tendency_ndarray * dtime

        # one call for all tracers: the order of the splitting alternates with every call
        advection.run(
            tracer_advection.Advection.Input(
                **{name: getattr(tracer_states.current, name) for name in ADVECTED_TRACERS},
                airmass_now=advection_diagnostic_state.airmass_now,
                airmass_new=advection_diagnostic_state.airmass_new,
                grf_tend_tracer=advection_diagnostic_state.grf_tend_tracer,
                vn_traj=prep_adv.vn_traj,
                mass_flx_me=prep_adv.mass_flx_me,
                mass_flx_ic=prep_adv.dynamical_vertical_mass_flux_at_cells_on_half_levels,
                dtime=dtime,
            ),
            tracer_advection.Advection.Output(
                **{name: getattr(tracer_states.next, name) for name in ADVECTED_TRACERS},
                hfl_tracer=advection_diagnostic_state.hfl_tracer,
                vfl_tracer=advection_diagnostic_state.vfl_tracer,
            ),
        )
        tracer_states.swap()

        # force upper boundary condition:
        qv_ndarray = tracer_states.current.qv.ndarray
        qc_ndarray = tracer_states.current.qc.ndarray
        qv_ndarray[:,0] = qv_ndarray[:,1]
        if (i + 1.0) * dtime < VERTICAL_WIND_PERIOD:
            vertical_wind = VERTICAL_WIND_SPEED * math.sin( math.pi * (i + ta.wpfloat("1.0")) * dtime / VERTICAL_WIND_PERIOD )
        else:
            vertical_wind = ta.wpfloat("0.0")
        set_vertical_wind(
            dtime=dtime,
            w=vertical_wind,
            rho_ifc=rho_ifc,
            mass_flx_ic=prep_adv.dynamical_vertical_mass_flux_at_cells_on_half_levels.ndarray,
            airmass_now=advection_diagnostic_state.airmass_now.ndarray,
            airmass_new=advection_diagnostic_state.airmass_new.ndarray,
        )

        print("===== AES =====")
        if i % 60 == 0:
            # print("time step", i)
            # for k in range(num_levels):
            #     print(k, xp.mean(qv_ndarray[:,k]), xp.mean(mass_flx_ic_ndarray[:,k]))
            # print("===end===")  
            print("time step", i)
            print("max t, qv, qc tendencies:", xp.max(xp.abs(temperature_tendency_ndarray)), xp.max(xp.abs(qv_tendency_ndarray)), xp.max(xp.abs(qc_tendency_ndarray)))
            print("max qr, qi, qs, qg tendencies:", xp.max(xp.abs(qr_tendency_ndarray)), xp.max(xp.abs(qi_tendency_ndarray)), xp.max(xp.abs(qs_tendency_ndarray)), xp.max(xp.abs(qg_tendency_ndarray)))
            print("precipitation flux: ", xp.mean(aes_output.pr.ndarray[:, -1]*3600.0)) # / 1000 * 3600 * 1000, convert from kg m-2 s-1 to mm h-1, kg -> m, s-1 to h-1, mm -> m
            print("max t rho pres qv qc: ", xp.max(temperature_ndarray), xp.max(rho_ndarray), xp.max(pressure_ndarray), xp.max(qv_ndarray), xp.max(qc_ndarray))
            print("min t rho pres qv qc: ", xp.min(temperature_ndarray), xp.min(rho_ndarray), xp.min(pressure_ndarray), xp.min(qv_ndarray), xp.min(qc_ndarray))
            print("===end===")

    return (
        aes_data_time,
        aes_data_z,
        aes_data_qv,
        aes_data_qc,
        aes_data_qr,
        aes_data_qi,
        aes_data_qs,
        aes_data_qg,
    )


@pytest.mark.parametrize(
    "num_levels, qnc_value", [(163, 50.0e6)]
)
def test_shipway_hall(
    num_levels: int,
    qnc_value: ta.wpfloat,
    process_props: decomposition_defs.ProcessProperties,
    backend: gtx_typing.Backend,
):
    allocator = model_backends.get_allocator(backend)
    xp = data_alloc.import_array_ns(allocator)
    top_height = ta.wpfloat("3260.0")
    dtime = ta.wpfloat("1.0")
    timesteps = 60 * 30 + 1
    
    vertical_config = v_grid.VerticalGridConfig(
        num_levels,
        lowest_layer_thickness=0.0,
        model_top_height=top_height,
    )

    vct_a, vct_b = v_grid.get_vct_a_and_vct_b(vertical_config, allocator)
    vertical_params = v_grid.VerticalGrid(
        config=vertical_config,
        vct_a=vct_a,
        vct_b=vct_b,
    )

    grid_manager = driver_utils.create_grid_manager(
        grid_file_path=grid_utils._download_grid_file(definitions.Grids.TORUS_1000X1000_250M),
        vertical_grid_config=vertical_config,
        allocator=allocator,
        process_props=process_props,
    )
    grid = grid_manager.grid

    decomposition_info = grid_manager.decomposition_info
    exchange = decomposition_defs.create_exchange(process_props, decomposition_info)
    static_field_factories = driver_utils.create_static_field_factories(
        grid_manager=grid_manager,
        decomposition_info=decomposition_info,
        vertical_grid=vertical_params,
        cell_topography=data_alloc.zero_field(grid, dims.CellDim, allocator=allocator),
        backend=backend,
        process_props=process_props,
        geometry_config=geometry_config.GeometryConfig(),
        interpolation_config=interpolation_factory.InterpolationConfig(),
        metrics_config=metrics_factory.MetricsConfig(),
    )
    geometry_field_source = static_field_factories.geometry
    interpolation_field_source = static_field_factories.interpolation
    metrics_field_source = static_field_factories.metrics

    tracer_state_now = state.allocate(
        states.TracerState,
        grid,
        allocator,
    )
    tracer_state_next = state.allocate(
        states.TracerState, grid, allocator, only=tuple(state.fields(tracer_state_now))
    )
    state.copy(tracer_state_now, tracer_state_next)
    tracer_states = common_utils.TimeStepPair(tracer_state_now, tracer_state_next)
    prognostic_state = state.allocate(states.PrognosticState, grid, allocator)
    diagnostic_state = state.allocate(
        states.Diagnostics,
        grid,
        allocator,
    ) # only=["temperature", "virtual_temperature", "pressure", "pressure_ifc"]

    advection_diagnostic_state = state.allocate(states.AdvectionDiagnostics, grid, allocator)
    
    prep_adv = state.allocate(states.PrepAdvection, grid, allocator)
    
    qnc = data_alloc.zero_field(
        grid, dims.CellDim, dtype=ta.wpfloat, allocator=allocator
    )

    qnc_ndarray = qnc.ndarray
    qnc_ndarray[:] = qnc_value

    rho_ndarray = prognostic_state.rho.ndarray
    rho_ifc_ndarray = rho_ndarray.copy()
    z_mc_ndarray = metrics_field_source.get(metrics_attributes.Z_MC).ndarray

    # print()
    # for k in range(num_levels):
    #     print("initial profile: ", k, z_mc_ndarray[k], xp.mean(ddqz_z_full_ndarray[:,k]), xp.mean(temperature_ndarray[:, k]), xp.mean(rho_ndarray[:, k]), xp.mean(qv_ndarray[:, k]), xp.mean(qc_ndarray[:, k]))

    nwp_satad, nwp_graupel = initialize_nwp_graupel(
        metrics_field_source=metrics_field_source,
        grid=grid,
        vertical_params=vertical_params,
        backend=backend,
    )
    
    aes_graupel = initialize_aes_graupel(
        metrics_field_source=metrics_field_source,
        grid=grid,
        dtime=dtime,
        qnc=qnc_value,
        backend=backend,
    )

    advection = initialize_tracer_advection(
        metrics_field_source=metrics_field_source,
        interpolation_field_source=interpolation_field_source,
        geometry_field_source=geometry_field_source,
        grid=grid,
        allocator=allocator,
        backend=backend,
        exchange=exchange,
    )

    set_warm1_condition(
        metrics_field_source=metrics_field_source,
        num_levels=num_levels,
        prognostic_state=prognostic_state,
        diagnostic_state=diagnostic_state,
        tracer_states=tracer_states,
        advection_diagnostic_state=advection_diagnostic_state,
        rho_ifc=rho_ifc_ndarray,
        xp=xp,
    )
    set_vertical_wind(
        dtime=dtime,
        w=ta.wpfloat("0.0"),
        rho_ifc=rho_ifc_ndarray,
        mass_flx_ic=prep_adv.dynamical_vertical_mass_flux_at_cells_on_half_levels.ndarray,
        airmass_now=advection_diagnostic_state.airmass_now.ndarray,
        airmass_new=advection_diagnostic_state.airmass_new.ndarray,
        )
    
    (
        nwp_data_time,
        nwp_data_z,
        nwp_data_qv,
        nwp_data_qc,
        nwp_data_qr,
        nwp_data_qi,
        nwp_data_qs,
        nwp_data_qg,
    ) = perform_nwp_timeloop(
        dtime=dtime,
        timesteps=timesteps,
        num_levels=num_levels,
        prognostic_state=prognostic_state,
        diagnostic_state=diagnostic_state,
        tracer_states=tracer_states,
        advection_diagnostic_state=advection_diagnostic_state,
        prep_adv=prep_adv,
        qnc=qnc,
        rho_ifc=rho_ifc_ndarray,
        z_mc=z_mc_ndarray,
        nwp_graupel=nwp_graupel,
        nwp_satad=nwp_satad,
        advection=advection,
        grid=grid,
        allocator=allocator,
        xp=xp,
    )

    set_warm1_condition(
        metrics_field_source=metrics_field_source,
        num_levels=num_levels,
        prognostic_state=prognostic_state,
        diagnostic_state=diagnostic_state,
        tracer_states=tracer_states,
        advection_diagnostic_state=advection_diagnostic_state,
        rho_ifc=rho_ifc_ndarray,
        xp=xp,
    )
    set_vertical_wind(
        dtime=dtime,
        w=ta.wpfloat("0.0"),
        rho_ifc=rho_ifc_ndarray,
        mass_flx_ic=prep_adv.dynamical_vertical_mass_flux_at_cells_on_half_levels.ndarray,
        airmass_now=advection_diagnostic_state.airmass_now.ndarray,
        airmass_new=advection_diagnostic_state.airmass_new.ndarray,
        )

    (
        aes_data_time,
        aes_data_z,
        aes_data_qv,
        aes_data_qc,
        aes_data_qr,
        aes_data_qi,
        aes_data_qs,
        aes_data_qg,
    ) = perform_aes_timeloop(
        dtime=dtime,
        timesteps=timesteps,
        num_levels=num_levels,
        prognostic_state=prognostic_state,
        diagnostic_state=diagnostic_state,
        tracer_states=tracer_states,
        advection_diagnostic_state=advection_diagnostic_state,
        prep_adv=prep_adv,
        rho_ifc=rho_ifc_ndarray,
        z_mc=z_mc_ndarray,
        aes_graupel=aes_graupel,
        advection=advection,
        grid=grid,
        allocator=allocator,
        xp=xp,
    )

    setup_contour_style()

    # all columns have the same height levels, because the topography is flat
    plot_z = data_alloc.as_numpy(z_mc_ndarray)[0]
    plot_time = data_alloc.as_numpy(nwp_data_time)
    for name, nwp_data, aes_data in (
        ("qv", nwp_data_qv, aes_data_qv),
        ("qc", nwp_data_qc, aes_data_qc),
        ("qr", nwp_data_qr, aes_data_qr),
        ("qi", nwp_data_qi, aes_data_qi),
        ("qs", nwp_data_qs, aes_data_qs),
        ("qg", nwp_data_qg, aes_data_qg),
    ):
        plot_scheme_comparison(
            time=plot_time,
            z=plot_z,
            nwp_data=data_alloc.as_numpy(nwp_data) * 1000.0,
            aes_data=data_alloc.as_numpy(aes_data) * 1000.0,
            symbol=f"$q_{name[1]}$",
            filename=f"kid_{name}",
        )
