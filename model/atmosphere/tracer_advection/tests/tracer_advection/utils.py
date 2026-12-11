# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import logging

import gt4py.next as gtx
import numpy as np

from icon4py.model.atmosphere.tracer_advection import tracer_advection, tracer_advection_states
from icon4py.model.common import (
    dimension as dims,
    field,
    field_type_aliases as fa,
    model_backends,
    quantities as qty,
    states,
    type_alias as ta,
)
from icon4py.model.common.grid import horizontal as h_grid, icon as icon_grid
from icon4py.model.common.utils import data_allocation as data_alloc
from icon4py.model.testing import serialbox as sb, test_utils


log = logging.getLogger(__name__)


def construct_interpolation_state(
    savepoint: sb.InterpolationSavepoint, backend: model_backends.BackendLike
) -> tracer_advection_states.AdvectionInterpolationState:
    return tracer_advection_states.AdvectionInterpolationState(
        geofac_div=savepoint.geofac_div(),
        rbf_vec_coeff_e=savepoint.rbf_vec_coeff_e(),
        pos_on_tplane_e_1=savepoint.pos_on_tplane_e_x(),
        pos_on_tplane_e_2=savepoint.pos_on_tplane_e_y(),
    )


def construct_least_squares_state(
    least_squares_coeffs: data_alloc.NDArray, backend: model_backends.BackendLike
) -> tracer_advection_states.AdvectionLeastSquaresState:
    return tracer_advection_states.AdvectionLeastSquaresState(
        lsq_pseudoinv_1=gtx.as_field(
            (dims.CellDim, dims.C2E2CDim),
            least_squares_coeffs[:, 0, :],
            allocator=model_backends.get_allocator(backend),
        ),
        lsq_pseudoinv_2=gtx.as_field(
            (dims.CellDim, dims.C2E2CDim),
            least_squares_coeffs[:, 1, :],
            allocator=model_backends.get_allocator(backend),
        ),
    )


def construct_metric_state(
    icon_grid, savepoint: sb.MetricSavepoint, backend: model_backends.BackendLike
) -> tracer_advection_states.AdvectionMetricState:
    constant_f = data_alloc.constant_field(
        icon_grid, 1.0, dims.KDim, allocator=model_backends.get_allocator(backend)
    )
    ddqz_z_full_np = np.reciprocal(savepoint.inv_ddqz_z_full().asnumpy())
    return tracer_advection_states.AdvectionMetricState(
        deepatmo_divh=constant_f,
        deepatmo_divzl=constant_f,
        deepatmo_divzu=constant_f,
        ddqz_z_full=gtx.as_field(
            (dims.CellDim, dims.KDim),
            ddqz_z_full_np,
            allocator=model_backends.get_allocator(backend),
        ),
    )


def construct_diagnostic_init_state_from_savepoint(
    icon_grid,
    savepoint: sb.AdvectionInitSavepoint,
    ntracer: int,
    backend: model_backends.BackendLike,
) -> states.AdvectionDiagnostics:
    return states.AdvectionDiagnostics(
        airmass_now=savepoint.airmass_now(),
        airmass_new=savepoint.airmass_new(),
        grf_tend_tracer=savepoint.grf_tend_tracer(ntracer),
        hfl_tracer=field.zeros(
            qty.HorizontalTracerFluxOnEdgeK, icon_grid, model_backends.get_allocator(backend)
        ),
        vfl_tracer=field.zeros(
            qty.VerticalTracerFluxOnCellKHalf, icon_grid, model_backends.get_allocator(backend)
        ),
    )


def construct_diagnostic_exit_state_from_savepoint(
    icon_grid,
    savepoint: sb.AdvectionExitSavepoint,
    ntracer: int,
    backend: model_backends.BackendLike,
) -> states.AdvectionDiagnostics:
    return states.AdvectionDiagnostics(
        airmass_now=field.zeros(
            qty.AirMassOnCellK, icon_grid, model_backends.get_allocator(backend)
        ),
        airmass_new=field.zeros(
            qty.AirMassOnCellK, icon_grid, model_backends.get_allocator(backend)
        ),
        grf_tend_tracer=field.zeros(
            qty.GrfTendencyOfTracerOnCellK, icon_grid, model_backends.get_allocator(backend)
        ),
        hfl_tracer=savepoint.hfl_tracer(ntracer),
        vfl_tracer=savepoint.vfl_tracer(ntracer),
    )


def construct_prep_adv_state_from_savepoint(
    savepoint: sb.AdvectionInitSavepoint,
    icon_grid,
    backend: model_backends.BackendLike,
) -> states.PrepAdvection:
    return states.PrepAdvection(
        vn_traj=savepoint.vn_traj(),
        mass_flx_me=savepoint.mass_flx_me(),
        dynamical_vertical_mass_flux_at_cells_on_half_levels=savepoint.mass_flx_ic(),
        dynamical_vertical_volumetric_flux_at_cells_on_half_levels=field.zeros(
            qty.VerticalVolumetricFluxOnCellKHalf, icon_grid, model_backends.get_allocator(backend)
        ),
    )


# NOTE: temporary, replaced in part 02 (collect): the views are collected by quantity
# (`fw.collect`) instead of spelled out by keyword.
def advection_views(
    diagnostic_state: states.AdvectionDiagnostics,
    prep_adv: states.PrepAdvection,
    p_tracer_now: fa.CellKField[ta.wpfloat],
    p_tracer_new: fa.CellKField[ta.wpfloat],
    dtime: ta.wpfloat,
) -> tuple[tracer_advection.Advection.Input, tracer_advection.Advection.Output]:
    """The advection's views over one tracer (in the qv slot), the diagnostics and the fluxes."""
    input = tracer_advection.Advection.Input(
        qv=field.Field(qty.QvOnCellK, p_tracer_now),
        airmass_now=diagnostic_state.airmass_now,
        airmass_new=diagnostic_state.airmass_new,
        grf_tend_tracer=diagnostic_state.grf_tend_tracer,
        vn_traj=prep_adv.vn_traj,
        mass_flx_me=prep_adv.mass_flx_me,
        mass_flx_ic=prep_adv.dynamical_vertical_mass_flux_at_cells_on_half_levels,
        dtime=dtime,
    )
    output = tracer_advection.Advection.Output(
        qv=field.Field(qty.QvOnCellK, p_tracer_new),
        hfl_tracer=diagnostic_state.hfl_tracer,
        vfl_tracer=diagnostic_state.vfl_tracer,
    )
    return input, output


def log_dbg(field, name=""):
    log.debug(f"{name}: min={field.min()}, max={field.max()}, mean={field.mean()}")


def log_serialized(
    diagnostic_state: states.AdvectionDiagnostics,
    prep_adv: states.PrepAdvection,
    p_tracer_now: fa.CellKField[ta.wpfloat],
    dtime: ta.wpfloat,
):
    log_dbg(diagnostic_state.airmass_now.asnumpy(), "airmass_now")
    log_dbg(diagnostic_state.airmass_new.asnumpy(), "airmass_new")
    log_dbg(diagnostic_state.grf_tend_tracer.asnumpy(), "grf_tend_tracer")
    log_dbg(prep_adv.vn_traj.asnumpy(), "vn_traj")
    log_dbg(prep_adv.mass_flx_me.asnumpy(), "mass_flx_me")
    log_dbg(prep_adv.dynamical_vertical_mass_flux_at_cells_on_half_levels.asnumpy(), "mass_flx_ic")
    log_dbg(p_tracer_now.asnumpy(), "p_tracer_now")
    log.debug(f"dtime: {dtime}")


def verify_advection_fields(
    *,
    grid: icon_grid.IconGrid,
    diagnostic_state: states.AdvectionDiagnostics,
    diagnostic_state_ref: states.AdvectionDiagnostics,
    p_tracer_new: fa.CellKField[ta.wpfloat],
    p_tracer_new_ref: fa.CellKField[ta.wpfloat],
    even_timestep: bool,
):
    # cell indices
    cell_domain = h_grid.domain(dims.CellDim)
    start_cell_lateral_boundary = grid.start_index(cell_domain(h_grid.Zone.LATERAL_BOUNDARY))
    start_cell_lateral_boundary_level_2 = grid.start_index(
        cell_domain(h_grid.Zone.LATERAL_BOUNDARY_LEVEL_2)
    )
    start_cell_nudging = grid.start_index(cell_domain(h_grid.Zone.NUDGING))
    end_cell_local = grid.end_index(cell_domain(h_grid.Zone.LOCAL))
    end_cell_end = grid.end_index(cell_domain(h_grid.Zone.END))

    # edge indices
    edge_domain = h_grid.domain(dims.EdgeDim)
    start_edge_lateral_boundary_level_5 = grid.start_index(
        edge_domain(h_grid.Zone.LATERAL_BOUNDARY_LEVEL_5)
    )
    end_edge_halo = grid.end_index(edge_domain(h_grid.Zone.HALO))

    hfl_tracer_range = np.arange(start_edge_lateral_boundary_level_5, end_edge_halo)
    vfl_tracer_range = (
        np.arange(start_cell_lateral_boundary_level_2, end_cell_end)
        if even_timestep
        else np.arange(start_cell_nudging, end_cell_local)
    )
    p_tracer_new_range = np.arange(start_cell_lateral_boundary, end_cell_local)

    # log tracer_advection output fields
    log_dbg(diagnostic_state.hfl_tracer.asnumpy()[hfl_tracer_range, :], "hfl_tracer")
    log_dbg(diagnostic_state_ref.hfl_tracer.asnumpy()[hfl_tracer_range, :], "hfl_tracer_ref")
    log_dbg(diagnostic_state.vfl_tracer.asnumpy()[vfl_tracer_range, :], "vfl_tracer")
    log_dbg(diagnostic_state_ref.vfl_tracer.asnumpy()[vfl_tracer_range, :], "vfl_tracer_ref")
    log_dbg(p_tracer_new.asnumpy()[p_tracer_new_range, :], "p_tracer_new")
    log_dbg(p_tracer_new_ref.asnumpy()[p_tracer_new_range, :], "p_tracer_new_ref")

    # verify tracer_advection output fields
    test_utils.assert_dallclose(
        diagnostic_state.hfl_tracer.asnumpy()[hfl_tracer_range, :],
        diagnostic_state_ref.hfl_tracer.asnumpy()[hfl_tracer_range, :],
        atol=1e-11 if test_utils.wp_is_dp else 2e-5,
    )
    test_utils.assert_dallclose(
        diagnostic_state.vfl_tracer.asnumpy()[vfl_tracer_range, :],
        diagnostic_state_ref.vfl_tracer.asnumpy()[vfl_tracer_range, :],
        atol=2e-14,
    )
    test_utils.assert_dallclose(
        p_tracer_new.asnumpy()[p_tracer_new_range, :],
        p_tracer_new_ref.asnumpy()[p_tracer_new_range, :],
        atol=1e-16 if test_utils.wp_is_dp else 1e-8,
    )
