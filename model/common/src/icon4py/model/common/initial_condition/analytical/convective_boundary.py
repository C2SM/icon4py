# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import dataclasses
import logging
import typing
from typing import TYPE_CHECKING

from icon4py.model.common import constants as phy_const, dimension as dims, states
from icon4py.model.common.config import options as common_conf_opt
from icon4py.model.common.grid import (
    geometry_attributes as geometry_meta,
    icon as icon_grid,
    vertical as v_grid,
)
from icon4py.model.common.initial_condition.analytical import utils as testcases_utils
from icon4py.model.common.math import random_array_ns
from icon4py.model.common.metrics import metrics_attributes
from icon4py.model.common.physics.thermodynamics import compute_moisture, compute_pressure
from icon4py.model.common.utils import data_allocation as data_alloc


if TYPE_CHECKING:
    import gt4py.next.typing as gtx_typing

    from icon4py.model.common.decomposition import definitions as decomposition_defs
    from icon4py.model.common.initial_condition.config import ConfigContext
    from icon4py.model.common.old_states import static_fields

log = logging.getLogger(__name__)


@dataclasses.dataclass
class ConvectiveBoundaryConfig:
    p_sfc: typing.Annotated[
        float, common_conf_opt.ConfigOption(description="Surface pressure [Pa].")
    ] = 102000.0
    rh_sfc: typing.Annotated[
        float, common_conf_opt.ConfigOption(description="Surface relative humidity.")
    ] = 0.8
    zh0: typing.Annotated[
        float,
        common_conf_opt.ConfigOption(description="Height above which temperature increases [m]."),
    ] = 0.0
    moist_scaled_height: typing.Annotated[
        float,
        common_conf_opt.ConfigOption(description="Moisture scale height [m]."),
    ] = 1500.0
    gamma_stratophere: typing.Annotated[
        float,
        common_conf_opt.ConfigOption(description="Theta lapse rate in stratosphere [K m-1]."),
    ] = 0.04
    tropopause_height: typing.Annotated[
        float,
        common_conf_opt.ConfigOption(description="Height of tropospause [m]."),
    ] = 11000.0
    u_sfc: typing.Annotated[
        float, common_conf_opt.ConfigOption(description="Surface zonal wind [m s-1].")
    ] = 0.0
    v_sfc: typing.Annotated[
        float, common_conf_opt.ConfigOption(description="Surface meridional wind [m s-1].")
    ] = 0.0
    theta_sfc: typing.Annotated[
        float,
        common_conf_opt.ConfigOption(description="Surface potential temperature [K]."),
    ] = 290.0
    u_gradient: typing.Annotated[
        float, common_conf_opt.ConfigOption(description="Zonal wind gradient [s-1].")
    ] = 0.0
    v_gradient: typing.Annotated[
        float, common_conf_opt.ConfigOption(description="Meridonal wind gradient [s-1].")
    ] = 0.0
    theta_gradient: typing.Annotated[
        float,
        common_conf_opt.ConfigOption(description="Potential temperature gradient [K m-1]."),
    ] = 0.006
    w_perturbation_amplitude: typing.Annotated[
        float,
        common_conf_opt.ConfigOption(
            description="Amplitude of vertical velocity perturbation [m s-1]."
        ),
    ] = 0.01
    theta_perturbation_amplitude: typing.Annotated[
        float,
        common_conf_opt.ConfigOption(
            description="Amplitude of potential temperature perturbation [K]."
        ),
    ] = 0.1
    num_perturbation_levels: typing.Annotated[
        int,
        common_conf_opt.ConfigOption(description="Number of lowest levels to perturb."),
    ] = 4
    random_seed: typing.Annotated[
        int, common_conf_opt.ConfigOption(description="Random seed for perturbation generation.")
    ] = 10


def convective_boundary(
    *,
    config: ConfigContext,
    grid: icon_grid.IconGrid,
    static_fields: static_fields.StaticFieldFactories,
    prognostic_state_now: states.PrognosticState,
    tracer_state_now: states.TracerState,
    allocator: gtx_typing.Allocator,
    exchange: decomposition_defs.ExchangeRuntime,
    decomposition_info: decomposition_defs.DecompositionInfo,
) -> None:
    """
    Initial condition for the Convective boundary layer test case.

    """
    ic_config = config.initial_condition
    assert isinstance(ic_config, ConvectiveBoundaryConfig)
    if tracer_state_now.qv is None and ic_config.rh_sfc > 0.0:
        raise ValueError(
            f"The convective boundary initial condition requires the 'qv' tracer to be active when surface RH {ic_config.rh_sfc} is non-zero."
        )
    if tracer_state_now.qv is not None:
        if tracer_state_now.qc is None:
            raise ValueError(
                "The convective boundary initial condition requires the 'qc' tracer to be active when 'qv' is active."
            )

    array_ns = data_alloc.import_array_ns(allocator)

    geometry = static_fields.geometry
    metrics = static_fields.metrics
    inv_dual_edge_length = geometry.get_full_precision(
        f"inverse_of_{geometry_meta.DUAL_EDGE_LENGTH}"
    ).ndarray
    edge_cell_distance = geometry.get_full_precision(geometry_meta.EDGE_CELL_DISTANCE).ndarray
    primal_edge_length = geometry.get_full_precision(geometry_meta.EDGE_LENGTH).ndarray
    cell_area = geometry.get_full_precision(geometry_meta.CELL_AREA).ndarray
    z_mc = metrics.get_full_precision(metrics_attributes.Z_MC).ndarray
    z_ifc = metrics.get_full_precision(metrics_attributes.CELL_HEIGHT_ON_HALF_LEVEL).ndarray
    ddqz_z_full = metrics.get_full_precision(metrics_attributes.DDQZ_Z_FULL).ndarray
    primal_normal_x = geometry.get_full_precision(geometry_meta.EDGE_NORMAL_U).ndarray
    primal_normal_y = geometry.get_full_precision(geometry_meta.EDGE_NORMAL_V).ndarray

    if not array_ns.allclose(z_ifc[:, -1], z_ifc[0, -1]):
        raise ValueError("The convective boundary initial condition requires flat topography.")

    num_levels = grid.num_levels

    vn_ndarray = prognostic_state_now.vn.ndarray
    w_ndarray = prognostic_state_now.w.ndarray
    exner_ndarray = prognostic_state_now.exner.ndarray
    rho_ndarray = prognostic_state_now.rho.ndarray
    theta_v_ndarray = prognostic_state_now.theta_v.ndarray

    # With flat topography (wk82) the height of the model levels is horizontally
    # homogeneous, so the base-state profiles depend on the vertical level only.
    height = z_mc[0, :]

    theta = ic_config.theta_sfc + array_ns.maximum(
        0.0, ic_config.theta_gradient * (height - ic_config.zh0)
    )
    above_tropopause = height > ic_config.tropopause_height
    if above_tropopause.any():
        k_ref = int(above_tropopause.sum()) - 1  # lowest level above z_tropo
        theta = array_ns.where(
            above_tropopause,
            theta[k_ref] + ic_config.gamma_stratophere * (height - height[k_ref]),
            theta,
        )
    theta_v_ndarray[:, :] = theta[None, :]

    if tracer_state_now.qv is not None:
        qv_ndarray = tracer_state_now.qv.ndarray
        qc_ndarray = tracer_state_now.qc.ndarray
        spec_humi = compute_moisture.specific_humidity(
            compute_pressure.sat_pres_water(array_ns.asarray(ic_config.theta_sfc)), ic_config.p_sfc
        )
        qv_ndarray[:, :] = (
            ic_config.rh_sfc
            * spec_humi
            * array_ns.exp(-height[None, :] / ic_config.moist_scaled_height)
        )
        theta_v_ndarray[:, :] = theta_v_ndarray[:, :] * (1.0 + 0.61 * qv_ndarray - qc_ndarray)

    exner_below = (ic_config.p_sfc / phy_const.P0REF) ** phy_const.RD_O_CPD

    for k in range(num_levels - 1, -1, -1):
        exner_above = (
            exner_below - phy_const.GRAV / phy_const.CPD * ddqz_z_full[:, k] / theta_v_ndarray[:, k]
        )
        exner_ndarray[:, k] = 0.5 * (exner_above + exner_below)
        exner_below = exner_above

    rho_ndarray[:, :] = (
        exner_ndarray**phy_const.CVD_O_RD * phy_const.P0REF / phy_const.RD / theta_v_ndarray
    )

    zonal_wind = ic_config.u_sfc + ic_config.u_gradient * height
    meridional_wind = ic_config.v_sfc + ic_config.v_gradient * height
    vn_ndarray[:, :] = (
        zonal_wind[None, :] * primal_normal_x[:, None]
        + meridional_wind[None, :] * primal_normal_y[:, None]
    )

    _, vct_b = v_grid.get_vct_a_and_vct_b(config.vertical_grid, allocator)

    w_ndarray[:, :] = testcases_utils.init_w(
        grid=grid,
        z_ifc=z_ifc,
        inv_dual_edge_length=inv_dual_edge_length,
        edge_cell_distance=edge_cell_distance,
        primal_edge_length=primal_edge_length,
        cell_area=cell_area,
        vn=prognostic_state_now.vn.ndarray,
        vct_b=vct_b.ndarray,
        nlev=num_levels,
    )
    exchange.exchange(dims.CellDim, prognostic_state_now.w)

    assert ic_config.num_perturbation_levels <= num_levels, (
        f"Number of perturbation levels {ic_config.num_perturbation_levels} exceeds number of model levels {num_levels}."
    )
    first_perturbed_level = num_levels - ic_config.num_perturbation_levels
    theta_perturbation = random_array_ns.uniform_noise_by_global_index(
        global_index=decomposition_info.global_index(dims.CellDim),
        num_levels=ic_config.num_perturbation_levels,
        amplitude=ic_config.theta_perturbation_amplitude,
        seed=ic_config.random_seed,
    )
    theta_v_ndarray[:, first_perturbed_level:] += theta_perturbation

    w_perturbation = random_array_ns.uniform_noise_by_global_index(
        global_index=decomposition_info.global_index(dims.CellDim),
        num_levels=ic_config.num_perturbation_levels,
        amplitude=ic_config.w_perturbation_amplitude,
        seed=ic_config.random_seed,
    )
    w_ndarray[:, first_perturbed_level:num_levels] += w_perturbation
