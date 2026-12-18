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
from typing import Final

import gt4py.next as gtx
import gt4py.next.typing as gtx_typing
from gt4py.next import common as gtx_common

import icon4py.model.atmosphere.dycore.solve_nonhydro_stencils as nhsolve_stencils
import icon4py.model.common.grid.states as grid_states
from icon4py.model.atmosphere.dycore import dycore_states, dycore_utils
from icon4py.model.atmosphere.dycore.stencils import (
    compute_cell_diagnostics_for_dycore,
    compute_edge_diagnostics_for_dycore_and_update_vn,
    vertically_implicit_dycore_solver,
)
from icon4py.model.atmosphere.dycore.stencils.compute_dwdz_for_divergence_damping import (
    compute_dwdz_for_divergence_damping,
)
from icon4py.model.atmosphere.dycore.stencils.compute_exner_from_rhotheta import (
    compute_exner_from_rhotheta,
)
from icon4py.model.atmosphere.dycore.stencils.compute_horizontal_velocity_quantities import (
    compute_averaged_vn_and_fluxes,
    compute_horizontal_velocity_quantities_and_fluxes,
)
from icon4py.model.atmosphere.dycore.stencils.compute_hydrostatic_correction_term import (
    compute_hydrostatic_correction_term,
)
from icon4py.model.atmosphere.dycore.stencils.correct_exner_and_theta_v_for_moist_heat_capacities import (
    correct_exner_and_theta_v_for_moist_heat_capacities,
)
from icon4py.model.atmosphere.dycore.stencils.update_mass_flux_weighted import (
    update_mass_flux_weighted,
)
from icon4py.model.atmosphere.dycore.stencils.update_theta_and_exner_in_halo import (
    update_theta_and_exner_in_halo,
)
from icon4py.model.atmosphere.dycore.stencils.velocity_advection_corrector import (
    compute_velocity_advection_in_corrector_step,
)
from icon4py.model.atmosphere.dycore.stencils.velocity_advection_predictor import (
    compute_velocity_advection_in_predictor_step,
)
from icon4py.model.common import (
    component,
    constants,
    dimension as dims,
    field,
    field_type_aliases as fa,
    model_backends,
    quantities as qty,
    state,
    type_alias as ta,
)
from icon4py.model.common.config import options as common_conf_opt
from icon4py.model.common.decomposition import definitions as decomposition
from icon4py.model.common.grid import horizontal as h_grid, icon as icon_grid, vertical as v_grid
from icon4py.model.common.math import smagorinsky, vertical_operations
from icon4py.model.common.math.stencils import generic_math_operations
from icon4py.model.common.model_options import setup_program
from icon4py.model.common.old_states import utils as state_utils
from icon4py.model.common.utils import data_allocation as data_alloc


log = logging.getLogger(__name__)


class IntermediateFields(state.State):
    """
    Encapsulate internal fields of SolveNonHydro that contain shared state over predictor and corrector step.

    Encapsulates internal fields used in SolveNonHydro. Fields (and the class!)
    follow the naming convention of ICON to prepend local fields of a module with z_. Contrary to
    other such z_ fields inside SolveNonHydro the fields in this dataclass
    contain state that is built up over the predictor and corrector part in a timestep.
    """

    horizontal_pressure_gradient: field.Field[qty.HorizontalGradientOfExnerOnEdgeK]
    """
    Declared as z_gradh_exner in ICON.
    """
    rho_at_edges_on_model_levels: field.Field[qty.RhoOnEdgeK]
    """
    Declared as z_rho_e in ICON.
    """
    theta_v_at_edges_on_model_levels: field.Field[qty.ThetaVOnEdgeK]
    """
    Declared as z_theta_v_e in ICON.
    """
    horizontal_kinetic_energy_at_edges_on_model_levels: field.Field[
        qty.HorizontalKineticEnergyOnEdgeK
    ]
    """
    Declared as z_kin_hor_e in ICON.
    """
    tangential_wind_on_half_levels: field.Field[qty.TangentialWindOnEdgeKHalf]
    """
    Declared as z_vt_ie in ICON. Tangential wind at edge on k-half levels. The bottom half level is never computed: it is only used for the horizontal advection of w, and w[nlevp1-1] is diagnostic.
    """
    horizontal_gradient_of_normal_wind_divergence: field.Field[
        qty.HorizontalGradientOfDivergenceOnEdgeK
    ]
    """
    Declared as z_graddiv_vn in ICON.
    """
    dwdz_at_cells_on_model_levels: field.Field[qty.VerticalGradientOfWOnCellK]
    """
    Declared as z_dwdz_dd in ICON.
    """


@dataclasses.dataclass(frozen=True, kw_only=True)
class NonHydrostaticConfig:
    """
    Contains necessary parameter to configure a nonhydro run.

    Encapsulates namelist parameters and derived parameters.
    TODO: (magdalena) values should be read from a configuration file.
    Default values are taken from the defaults in the corresponding ICON Fortran namelist files.
    """

    itime_scheme: typing.Annotated[
        dycore_states.TimeSteppingScheme,
        common_conf_opt.ConfigOption(
            description="Options for predictor-corrector time-stepping scheme.",
        ),
    ] = dycore_states.TimeSteppingScheme.MOST_EFFICIENT

    iadv_rhotheta: typing.Annotated[
        dycore_states.RhoThetaAdvectionType,
        common_conf_opt.ConfigOption(
            description="Advection method for rho and theta.",
        ),
    ] = dycore_states.RhoThetaAdvectionType.MIURA

    igradp_method: typing.Annotated[
        dycore_states.HorizontalPressureDiscretizationType,
        common_conf_opt.ConfigOption(
            description=("Discretization of horizontal pressure gradient."),
        ),
    ] = dycore_states.HorizontalPressureDiscretizationType.TAYLOR_HYDRO

    rayleigh_type: typing.Annotated[
        constants.RayleighType,
        common_conf_opt.ConfigOption(
            description="Type of Rayleigh damping.",
        ),
    ] = constants.RayleighType.KLEMP

    divdamp_order: typing.Annotated[
        dycore_states.DivergenceDampingOrder,
        common_conf_opt.ConfigOption(
            description="Order of divergence damping.",
        ),
    ] = dycore_states.DivergenceDampingOrder.COMBINED  # the ICON default is 4,

    divdamp_type: typing.Annotated[
        dycore_states.DivergenceDampingType,
        common_conf_opt.ConfigOption(
            description="Type of divergence damping.",
        ),
    ] = dycore_states.DivergenceDampingType.THREE_DIMENSIONAL

    l_vert_nested: typing.Annotated[
        bool,
        common_conf_opt.ConfigOption(
            description="Whether to use vertical nesting (variable number of vertical levels).",
        ),
    ] = False

    deepatmos_mode: typing.Annotated[
        bool,
        common_conf_opt.ConfigOption(
            description="Deep atmosphere mode.",
        ),
    ] = False

    iau_init: typing.Annotated[
        bool,
        common_conf_opt.ConfigOption(
            description="Start from DWD analysis with incremental analysis update.",
        ),
    ] = False

    extra_diffu: typing.Annotated[
        bool,
        common_conf_opt.ConfigOption(
            description=(
                "Apply additional momentum diffusion at grid points close to the stability "
                "limit for vertical advection."
            ),
        ),
    ] = True

    rhotheta_offctr: typing.Annotated[
        ta.wpfloat,
        common_conf_opt.ConfigOption(
            description=(
                "Off-centering of density and potential temperature at interface level."
                "Specifying a negative value here reduces the amount of vertical "
                "wind off-centering needed for stability of sound waves."
            ),
        ),
    ] = -0.1

    veladv_offctr: typing.Annotated[
        ta.wpfloat,
        common_conf_opt.ConfigOption(
            description="Off-centering of velocity advection in corrector step.",
        ),
    ] = 0.25

    # TODO(muellch): The four divdamp factors and heights should be in one or two dataclasses.
    fourth_order_divdamp_factor: typing.Annotated[
        ta.wpfloat,
        common_conf_opt.ConfigOption(
            description="Scaling factor for divergence damping at height 'fourth_order_divdamp_z' and below.",
        ),
    ] = 0.0025

    fourth_order_divdamp_factor2: typing.Annotated[
        ta.wpfloat,
        common_conf_opt.ConfigOption(
            description="Scaling factor for divergence damping at height 'fourth_order_divdamp_z2'.",
        ),
    ] = 0.004

    fourth_order_divdamp_factor3: typing.Annotated[
        ta.wpfloat,
        common_conf_opt.ConfigOption(
            description="Scaling factor for divergence damping at height 'fourth_order_divdamp_z3'.",
        ),
    ] = 0.004

    fourth_order_divdamp_factor4: typing.Annotated[
        ta.wpfloat,
        common_conf_opt.ConfigOption(
            description="Scaling factor for divergence damping at height 'fourth_order_divdamp_z4 and higher'.",
        ),
    ] = 0.004

    fourth_order_divdamp_z: typing.Annotated[
        ta.wpfloat,
        common_conf_opt.ConfigOption(
            description=(
                "Height up to which divdamp_fac is used, and where the linear profile "
                "up to height 'fourth_order_divdamp_z2' starts"
            ),
        ),
    ] = 32500.0

    fourth_order_divdamp_z2: typing.Annotated[
        ta.wpfloat,
        common_conf_opt.ConfigOption(
            description=(
                "Height with scaling factor 'fourth_order_divdamp_factor2' where the linear profile starting at "
                "'fourth_order_divdamp_z' ends, and where the quadratic profile up to 'fourth_order_divdamp_z4' starts."
            ),
        ),
    ] = 40000.0

    fourth_order_divdamp_z3: typing.Annotated[
        ta.wpfloat,
        common_conf_opt.ConfigOption(
            description=(
                "Height with scaling factor 'fourth_order_divdamp_factor3'. Needed to determine the quadratic function "
                " between 'fourth_order_divdamp_z2' and 'fourth_order_divdamp_z4'."
            ),
        ),
    ] = 60000.0

    fourth_order_divdamp_z4: typing.Annotated[
        ta.wpfloat,
        common_conf_opt.ConfigOption(
            description="Height from which scaling factor 'fourth_order_divdamp_factor4' is used.",
        ),
    ] = 80000.0

    apply_moist_thermodynamics_correction: typing.Annotated[
        bool,
        common_conf_opt.ConfigOption(
            description=(
                "Set up the stencil for correcting exner and theta_v for the moisture dependence "
                "of the heat capacities once per full time step, after the dynamics and diffusion."
            ),
        ),
    ] = False

    def __post_init__(self) -> None:
        ta.dataclass_float_to_wp(self)
        self._validate()

    def _validate(self) -> None:
        """Apply consistency checks and validation on configuration parameters."""

        if self.l_vert_nested:
            raise NotImplementedError("Vertical nesting support not implemented")

        if self.deepatmos_mode:
            raise NotImplementedError("Deep atmosphere mode not implemented")

        if self.igradp_method != dycore_states.HorizontalPressureDiscretizationType.TAYLOR_HYDRO:
            raise NotImplementedError("igradp_method can only be 3")

        if self.itime_scheme != dycore_states.TimeSteppingScheme.MOST_EFFICIENT:
            raise NotImplementedError("itime_scheme can only be 4")

        if self.iadv_rhotheta != dycore_states.RhoThetaAdvectionType.MIURA:
            raise NotImplementedError("iadv_rhotheta can only be 2 (Miura scheme)")

        if self.divdamp_type == dycore_states.DivergenceDampingType.TWO_DIMENSIONAL:
            raise NotImplementedError(
                "`DivergenceDampingType.TWO_DIMENSIONAL` (2) is not yet implemented"
            )

        if self.rayleigh_type != constants.RayleighType.KLEMP:
            raise NotImplementedError(
                "Only Klemp type of the Rayleigh damping (nudging vertical wind towards zero) is implemented."
            )

        if not self.extra_diffu:
            raise NotImplementedError(
                "extra_diffu=False is not supported; only True is implemented"
            )


class NonHydrostaticParams:
    """Calculates derived quantities depending on the NonHydrostaticConfig."""

    def __init__(self, config: NonHydrostaticConfig):
        #: Weighting coefficients for velocity advection if tendency averaging is used
        #: The off-centering specified here turned out to be beneficial to numerical
        #: stability in extreme situations
        self.advection_explicit_weight_parameter: Final[ta.wpfloat] = (
            ta.wpfloat(0.5) - config.veladv_offctr
        )
        """
        Declared as wgt_nnow_vel in ICON.
        """
        self.advection_implicit_weight_parameter: Final[ta.wpfloat] = (
            ta.wpfloat(0.5) + config.veladv_offctr
        )
        """
        Declared as wgt_nnew_vel in ICON.
        """

        #: Weighting coefficients for rho and theta at interface levels in the corrector step
        #: This empirically determined weighting minimizes the vertical wind off-centering
        #: needed for numerical stability of vertical sound wave propagation
        self.rhotheta_implicit_weight_parameter: Final[ta.wpfloat] = (
            ta.wpfloat(0.5) + config.rhotheta_offctr
        )
        """
        Declared as wgt_nnew_rth in ICON.
        """
        self.rhotheta_explicit_weight_parameter: Final[ta.wpfloat] = (
            ta.wpfloat(1.0) - self.rhotheta_implicit_weight_parameter
        )
        """
        Declared as wgt_nnow_rth in ICON.
        """


def _update_max_vertical_cfl(
    max_vertical_cfl: data_alloc.ScalarLikeArray[ta.wpfloat],  # type: ignore[type-var]
    vertical_cfl: fa.CellKHalfField[ta.anyfloat],
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
) -> None:
    """Raise `max_vertical_cfl`, a 0-d array, to the vertical CFL number over the cells, in place."""
    # Reductions should be performed on flat, contiguous arrays for best cupy performance
    # as otherwise cupy won't use cub optimized kernels.
    local_max = vertical_cfl.array_ns.max(  # type: ignore[attr-defined]
        vertical_cfl.array_ns.abs(  # type: ignore[attr-defined]
            vertical_cfl.ndarray[horizontal_start:horizontal_end, :].ravel(order="K")  # type: ignore[attr-defined]
        )
    )
    max_vertical_cfl[...] = vertical_cfl.array_ns.maximum(local_max, max_vertical_cfl)  # type: ignore[attr-defined]


class SolveNonhydro(component.Component):
    class Input(state.State):
        rho: field.Field[qty.RhoOnCellK]
        w: field.Field[qty.WOnCellKHalf]
        vn: field.Field[qty.VnOnEdgeK]
        exner: field.Field[qty.ExnerOnCellK]
        theta_v: field.Field[qty.ThetaVOnCellK]
        exner_tendency_due_to_slow_physics: field.Field[qty.ExnerTendencyDueToSlowPhysicsOnCellK]
        normal_wind_tendency_due_to_slow_physics_process: field.Field[
            qty.NormalWindTendencyDueToSlowPhysicsOnEdgeK
        ]
        grf_tend_rho: field.Field[qty.GrfTendencyOfRhoOnCellK]
        grf_tend_thv: field.Field[qty.GrfTendencyOfThetaVOnCellK]
        grf_tend_w: field.Field[qty.GrfTendencyOfWOnCellKHalf]
        grf_tend_vn: field.Field[qty.GrfTendencyOfVnOnEdgeK]
        rho_iau_increment: field.Field[qty.RhoIauIncrementOnCellK]
        normal_wind_iau_increment: field.Field[qty.NormalWindIauIncrementOnEdgeK]
        exner_iau_increment: field.Field[qty.ExnerIauIncrementOnCellK]
        perturbed_exner_at_cells_on_model_levels: field.Field[qty.PerturbedExnerOnCellK]
        max_vertical_cfl: field.Field[qty.MaxVerticalCflNumber]
        second_order_divdamp_factor: float
        dtime: float
        ndyn_substeps_var: int
        at_initial_timestep: bool
        prepare_fluxes_for_advection: bool
        at_first_substep: bool
        at_last_substep: bool
        is_iau_active: bool = False
        iau_wgt_dyn: float = 0.0

    class Output(state.State):
        rho: field.Field[qty.RhoOnCellK]
        w: field.Field[qty.WOnCellKHalf]
        vn: field.Field[qty.VnOnEdgeK]
        exner: field.Field[qty.ExnerOnCellK]
        theta_v: field.Field[qty.ThetaVOnCellK]
        vn_traj: field.Field[qty.VnOnEdgeK]
        mass_flx_me: field.Field[qty.HorizontalMassFluxOnEdgeK]
        dynamical_vertical_mass_flux_at_cells_on_half_levels: field.Field[
            qty.VerticalMassFluxOnCellKHalf
        ]
        dynamical_vertical_volumetric_flux_at_cells_on_half_levels: field.Field[
            qty.VerticalVolumetricFluxOnCellKHalf
        ]
        perturbed_exner_at_cells_on_model_levels: field.Field[qty.PerturbedExnerOnCellK]
        exner_dynamical_increment: field.Field[qty.ExnerDynamicalIncrementOnCellK]
        normal_wind_advective_tendency_predictor: field.Field[
            qty.NormalWindAdvectiveTendencyOnEdgeK
        ]
        normal_wind_advective_tendency_corrector: field.Field[
            qty.NormalWindAdvectiveTendencyOnEdgeK
        ]
        vertical_wind_advective_tendency_predictor: field.Field[
            qty.VerticalWindAdvectiveTendencyOnCellKHalf
        ]
        vertical_wind_advective_tendency_corrector: field.Field[
            qty.VerticalWindAdvectiveTendencyOnCellKHalf
        ]
        max_vertical_cfl: field.Field[qty.MaxVerticalCflNumber]
        tangential_wind: field.Field[qty.TangentialWindOnEdgeK]
        vn_on_half_levels: field.Field[qty.VnOnEdgeKHalf]
        contravariant_correction_at_cells_on_half_levels: field.Field[
            qty.ContravariantCorrectionOnCellKHalf
        ]
        theta_v_at_cells_on_half_levels: field.Field[qty.ThetaVOnCellKHalf]
        rho_at_cells_on_half_levels: field.Field[qty.RhoOnCellKHalf]
        mass_flux_at_edges_on_model_levels: field.Field[qty.HorizontalMassFluxOnEdgeK]

    def __init__(
        self,
        *,
        grid: icon_grid.IconGrid,
        config: NonHydrostaticConfig,
        params: NonHydrostaticParams,
        metric_state_nonhydro: dycore_states.MetricStateNonHydro,
        interpolation_state: dycore_states.InterpolationState,
        vertical_params: v_grid.VerticalGrid,
        edge_geometry: grid_states.EdgeParams,
        cell_geometry: grid_states.CellParams,
        owner_mask: fa.CellField[bool],
        backend: model_backends.BackendLike,
        exchange: decomposition.ExchangeRuntime,
        max_nudging_coefficient: state_utils.FloatType,
    ):
        self._exchange = exchange

        self._grid = grid
        self._config = config
        self._params = params
        self._metric_state_nonhydro = metric_state_nonhydro
        self._interpolation_state = interpolation_state
        self._vertical_params = vertical_params
        self._edge_geometry = edge_geometry
        self._cell_params = cell_geometry
        self._determine_local_domains()

        self.moist_correction: MoistCorrection | None = (
            MoistCorrection(
                grid=grid,
                geofac_div=interpolation_state.geofac_div,
                ddqz_z_full_e=metric_state_nonhydro.ddqz_z_full_e,
                inv_ddqz_z_full=metric_state_nonhydro.inv_ddqz_z_full,
                vertical_params=vertical_params,
                backend=backend,
                exchange=exchange,
            )
            if config.apply_moist_thermodynamics_correction
            else None
        )

        self._compute_exner_from_rhotheta_in_lateral_boundary = setup_program(
            backend=backend,
            program=compute_exner_from_rhotheta,
            constant_args={
                "rd_o_cvd": constants.RD_O_CVD,
                "rd_o_p0ref": constants.RD_O_P0REF,
            },
            horizontal_sizes={
                "horizontal_start": self._start_cell_lateral_boundary,
                "horizontal_end": self._end_cell_lateral_boundary_level_4,
            },
            vertical_sizes={
                "vertical_start": gtx.int32(0),
                "vertical_end": gtx.int32(self._grid.num_levels),
            },
        )

        self._update_theta_and_exner_in_halo = setup_program(
            backend=backend,
            program=update_theta_and_exner_in_halo,
            constant_args={
                "mask_prog_halo_c": self._metric_state_nonhydro.mask_prog_halo_c,
            },
            horizontal_sizes={
                "horizontal_start": self._start_cell_halo,
                "horizontal_end": self._end_cell_end,
            },
            vertical_sizes={
                "vertical_start": gtx.int32(0),
                "vertical_end": gtx.int32(self._grid.num_levels),
            },
        )

        self._compute_hydrostatic_correction_term = setup_program(
            backend=backend,
            program=compute_hydrostatic_correction_term,
            constant_args={
                "ikoffset": self._metric_state_nonhydro.vertoffset_gradp,
                "zdiff_gradp": self._metric_state_nonhydro.zdiff_gradp,
                "inv_ddqz_z_full": self._metric_state_nonhydro.inv_ddqz_z_full,
                "inv_dual_edge_length": self._edge_geometry.inverse_dual_edge_lengths,
                "grav_o_cpd": constants.GRAV_O_CPD,
            },
            horizontal_sizes={
                "horizontal_start": self._start_edge_nudging_level_2,
                "horizontal_end": self._end_edge_local,
            },
            vertical_sizes={
                "vertical_start": gtx.int32(self._grid.num_levels - 1),
                "vertical_end": gtx.int32(self._grid.num_levels),
            },
            offset_provider=self._grid.connectivities,
        )

        self._compute_rho_theta_pgrad_and_update_vn = setup_program(
            backend=backend,
            program=compute_edge_diagnostics_for_dycore_and_update_vn.compute_rho_theta_pgrad_and_update_vn,
            constant_args={
                "reference_rho_at_edges_on_model_levels": self._metric_state_nonhydro.reference_rho_at_edges_on_model_levels,
                "reference_theta_at_edges_on_model_levels": self._metric_state_nonhydro.reference_theta_at_edges_on_model_levels,
                "geofac_grg_x": self._interpolation_state.geofac_grg_x,
                "geofac_grg_y": self._interpolation_state.geofac_grg_y,
                "pos_on_tplane_e_x": self._interpolation_state.pos_on_tplane_e_1,
                "pos_on_tplane_e_y": self._interpolation_state.pos_on_tplane_e_2,
                "primal_normal_cell_x": self._edge_geometry.primal_normal_cell[0],
                "dual_normal_cell_x": self._edge_geometry.dual_normal_cell[0],
                "primal_normal_cell_y": self._edge_geometry.primal_normal_cell[1],
                "dual_normal_cell_y": self._edge_geometry.dual_normal_cell[1],
                "ddxn_z_full": self._metric_state_nonhydro.ddxn_z_full,
                "c_lin_e": self._interpolation_state.c_lin_e,
                "ikoffset": self._metric_state_nonhydro.vertoffset_gradp,
                "zdiff_gradp": self._metric_state_nonhydro.zdiff_gradp,
                "pg_exdist": self._metric_state_nonhydro.pg_exdist,
                "inv_dual_edge_length": self._edge_geometry.inverse_dual_edge_lengths,
                "limited_area": self._grid.limited_area,
            },
            variants={"is_iau_active": [False, True] if self._config.iau_init else [False]},
            horizontal_sizes={
                "start_edge_lateral_boundary": self._start_edge_lateral_boundary,
                "start_edge_lateral_boundary_level_7": self._start_edge_lateral_boundary_level_7,
                "start_edge_nudging_level_2": self._start_edge_nudging_level_2,
                "end_edge_nudging": self._end_edge_nudging,
                "end_edge_local": self._end_edge_local,
                "end_edge_halo": self._end_edge_halo,
                "horizontal_start": gtx.int32(0),
                "horizontal_end": self._end_edge_halo_level_2,
            },
            vertical_sizes={
                "nflatlev": self._vertical_params.nflatlev,
                "nflat_gradp": self._metric_state_nonhydro.nflat_gradp,
                "vertical_start": gtx.int32(0),
                "vertical_end": gtx.int32(self._grid.num_levels),
            },
            offset_provider=self._grid.connectivities,
        )

        assert self._cell_params.mean_cell_area is not None

        self._apply_divergence_damping_and_update_vn = setup_program(
            backend=backend,
            program=compute_edge_diagnostics_for_dycore_and_update_vn.apply_divergence_damping_and_update_vn,
            constant_args={
                "horizontal_mask_for_3d_divdamp": self._metric_state_nonhydro.horizontal_mask_for_3d_divdamp,
                "scaling_factor_for_3d_divdamp": self._metric_state_nonhydro.scaling_factor_for_3d_divdamp,
                "inv_dual_edge_length": self._edge_geometry.inverse_dual_edge_lengths,
                "nudgecoeff_e": self._interpolation_state.nudgecoeff_e,
                "geofac_grdiv": self._interpolation_state.geofac_grdiv,
                "advection_explicit_weight_parameter": self._params.advection_explicit_weight_parameter,
                "advection_implicit_weight_parameter": self._params.advection_implicit_weight_parameter,
                "limited_area": self._grid.limited_area,
                "divdamp_order": gtx.int32(self._config.divdamp_order),
                "mean_cell_area": ta.wpfloat(self._cell_params.mean_cell_area),
                "max_nudging_coefficient": ta.wpfloat(max_nudging_coefficient),
                "wp_eps": constants.WP_EPS,
            },
            variants={
                "apply_2nd_order_divergence_damping": [False, True],
                "apply_4th_order_divergence_damping": [False, True],
                "is_iau_active": [False, True] if self._config.iau_init else [False],
            },
            horizontal_sizes={
                "horizontal_start": gtx.int32(self._start_edge_nudging_level_2),
                "horizontal_end": self._end_edge_local,
            },
            vertical_sizes={
                "vertical_start": gtx.int32(0),
                "vertical_end": gtx.int32(self._grid.num_levels),
            },
            offset_provider=self._grid.connectivities,
        )

        self._compute_horizontal_velocity_quantities_and_fluxes = setup_program(
            backend=backend,
            program=compute_horizontal_velocity_quantities_and_fluxes,
            constant_args={
                "ddqz_z_full_e": self._metric_state_nonhydro.ddqz_z_full_e,
                "ddxn_z_full": self._metric_state_nonhydro.ddxn_z_full,
                "ddxt_z_full": self._metric_state_nonhydro.ddxt_z_full,
                "wgtfac_e": self._metric_state_nonhydro.wgtfac_e,
                "wgtfacq_e": self._metric_state_nonhydro.wgtfacq_e,
                "e_flx_avg": self._interpolation_state.e_flx_avg,
                "geofac_grdiv": self._interpolation_state.geofac_grdiv,
                "rbf_vec_coeff_e": self._interpolation_state.rbf_vec_coeff_e,
            },
            horizontal_sizes={
                "horizontal_start": gtx.int32(self._start_edge_lateral_boundary_level_5),
                "horizontal_end": self._end_edge_halo_level_2,
            },
            vertical_sizes={
                "nflatlev": self._vertical_params.nflatlev,
                "vertical_start": gtx.int32(0),
                "vertical_end": gtx.int32(self._grid.num_levels + 1),
            },
            offset_provider=self._grid.connectivities,
        )

        self._compute_averaged_vn_and_fluxes = setup_program(
            backend=backend,
            program=compute_averaged_vn_and_fluxes,
            constant_args={
                "e_flx_avg": self._interpolation_state.e_flx_avg,
                "ddqz_z_full_e": self._metric_state_nonhydro.ddqz_z_full_e,
            },
            variants={
                "at_first_substep": [False, True],
                "prepare_fluxes_for_advection": [False, True],
            },
            horizontal_sizes={
                "horizontal_start": gtx.int32(self._start_edge_lateral_boundary_level_5),
                "horizontal_end": self._end_edge_halo_level_2,
            },
            vertical_sizes={
                "vertical_start": gtx.int32(0),
                "vertical_end": gtx.int32(self._grid.num_levels),
            },
            offset_provider=self._grid.connectivities,
        )

        self._vertically_implicit_solver_at_predictor_step = setup_program(
            backend=backend,
            program=vertically_implicit_dycore_solver.vertically_implicit_solver_at_predictor_step,
            constant_args={
                "geofac_div": self._interpolation_state.geofac_div,
                "exner_w_explicit_weight_parameter": self._metric_state_nonhydro.exner_w_explicit_weight_parameter,
                "inv_ddqz_z_full": self._metric_state_nonhydro.inv_ddqz_z_full,
                "exner_w_implicit_weight_parameter": self._metric_state_nonhydro.exner_w_implicit_weight_parameter,
                "ddqz_z_half": self._metric_state_nonhydro.ddqz_z_half,
                "reference_exner_at_cells_on_model_levels": self._metric_state_nonhydro.reference_exner_at_cells_on_model_levels,
                "e_bln_c_s": self._interpolation_state.e_bln_c_s,
                "wgtfac_c": self._metric_state_nonhydro.wgtfac_c,
                "wgtfacq_c": self._metric_state_nonhydro.wgtfacq_c,
                "rayleigh_type": self._config.rayleigh_type,
                "divdamp_type": self._config.divdamp_type,
            },
            variants={
                "at_first_substep": [False, True],
                "is_iau_active": [False, True] if self._config.iau_init else [False],
            },
            horizontal_sizes={
                "start_cell_index_nudging": self._start_cell_nudging,
                "end_cell_index_local": self._end_cell_local,
                "start_cell_index_lateral_lvl3": self._start_cell_lateral_boundary_level_3,
                "end_cell_index_halo_lvl1": self._end_cell_halo,
            },
            vertical_sizes={
                "end_index_of_damping_layer": self._vertical_params.end_index_of_damping_layer,
                "kstart_moist": self._vertical_params.kstart_moist,
                "flat_level_index_plus1": gtx.int32(self._vertical_params.nflatlev + 1),
                "vertical_start_index_model_top": gtx.int32(0),
                "vertical_end_index_model_surface": gtx.int32(self._grid.num_levels + 1),
            },
            offset_provider=self._grid.connectivities,
        )

        self._vertically_implicit_solver_at_corrector_step = setup_program(
            backend=backend,
            program=vertically_implicit_dycore_solver.vertically_implicit_solver_at_corrector_step,
            constant_args={
                "exner_w_explicit_weight_parameter": self._metric_state_nonhydro.exner_w_explicit_weight_parameter,
                "inv_ddqz_z_full": self._metric_state_nonhydro.inv_ddqz_z_full,
                "exner_w_implicit_weight_parameter": self._metric_state_nonhydro.exner_w_implicit_weight_parameter,
                "ddqz_z_half": self._metric_state_nonhydro.ddqz_z_half,
                "reference_exner_at_cells_on_model_levels": self._metric_state_nonhydro.reference_exner_at_cells_on_model_levels,
                "advection_explicit_weight_parameter": self._params.advection_explicit_weight_parameter,
                "advection_implicit_weight_parameter": self._params.advection_implicit_weight_parameter,
                "rayleigh_type": self._config.rayleigh_type,
            },
            variants={
                "at_first_substep": [False, True],
                "at_last_substep": [False, True],
                "prepare_fluxes_for_advection": [False, True],
                "is_iau_active": [False, True] if self._config.iau_init else [False],
            },
            horizontal_sizes={
                "start_cell_index_nudging": self._start_cell_nudging,
                "end_cell_index_local": self._end_cell_local,
            },
            vertical_sizes={
                "end_index_of_damping_layer": self._vertical_params.end_index_of_damping_layer,
                "kstart_moist": self._vertical_params.kstart_moist,
                "vertical_start_index_model_top": gtx.int32(0),
                "vertical_end_index_model_surface": gtx.int32(self._grid.num_levels + 1),
            },
            offset_provider=self._grid.connectivities,
        )

        self._compute_dwdz_for_divergence_damping = setup_program(
            backend=backend,
            program=compute_dwdz_for_divergence_damping,
            constant_args={"inv_ddqz_z_full": self._metric_state_nonhydro.inv_ddqz_z_full},
            horizontal_sizes={
                "horizontal_start": self._start_cell_lateral_boundary,
                "horizontal_end": self._end_cell_lateral_boundary_level_4,
            },
            vertical_sizes={
                "vertical_start": gtx.int32(0),
                "vertical_end": gtx.int32(self._grid.num_levels),
            },
            offset_provider=self._grid.connectivities,
        )

        self._set_constant_on_half_levels_on_cells = setup_program(
            backend=backend,
            program=vertical_operations.set_constant_on_half_levels_on_cells,
            horizontal_sizes={
                "horizontal_start": self._start_cell_lateral_boundary,
                "horizontal_end": self._end_cell_lateral_boundary_level_4,
            },
            vertical_sizes={
                "vertical_start": gtx.int32(0),
                "vertical_end": gtx.int32(self._grid.num_levels + 1),
            },
        )
        self._update_mass_flux_weighted = setup_program(
            backend=backend,
            program=update_mass_flux_weighted,
            constant_args={
                "vwind_expl_wgt": self._metric_state_nonhydro.exner_w_explicit_weight_parameter,
                "vwind_impl_wgt": self._metric_state_nonhydro.exner_w_implicit_weight_parameter,
            },
            horizontal_sizes={
                "horizontal_start": self._start_cell_lateral_boundary,
                "horizontal_end": self._end_cell_lateral_boundary_level_4,
            },
            vertical_sizes={
                "vertical_start": gtx.int32(1),
                "vertical_end": gtx.int32(self._grid.num_levels),
            },
        )
        self._compute_rayleigh_damping_factor = setup_program(
            backend=backend,
            program=dycore_utils.compute_rayleigh_damping_factor,
            constant_args={"rayleigh_w": self._metric_state_nonhydro.rayleigh_w},
        )

        self._compute_perturbed_quantities_and_interpolation = setup_program(
            backend=backend,
            program=compute_cell_diagnostics_for_dycore.compute_perturbed_quantities_and_interpolation,
            constant_args={
                "reference_rho_at_cells_on_model_levels": self._metric_state_nonhydro.reference_rho_at_cells_on_model_levels,
                "reference_theta_at_cells_on_model_levels": self._metric_state_nonhydro.reference_theta_at_cells_on_model_levels,
                "reference_theta_at_cells_on_half_levels": self._metric_state_nonhydro.reference_theta_at_cells_on_half_levels,
                "wgtfacq_c": self._metric_state_nonhydro.wgtfacq_c,
                "wgtfac_c": self._metric_state_nonhydro.wgtfac_c,
                "exner_w_explicit_weight_parameter": self._metric_state_nonhydro.exner_w_explicit_weight_parameter,
                "ddz_of_reference_exner_at_cells_on_half_levels": self._metric_state_nonhydro.ddz_of_reference_exner_at_cells_on_half_levels,
                "ddqz_z_half": self._metric_state_nonhydro.ddqz_z_half,
                "time_extrapolation_parameter_for_exner": self._metric_state_nonhydro.time_extrapolation_parameter_for_exner,
                "reference_exner_at_cells_on_model_levels": self._metric_state_nonhydro.reference_exner_at_cells_on_model_levels,
                "inv_ddqz_z_full": self._metric_state_nonhydro.inv_ddqz_z_full,
                "d2dexdz2_fac1_mc": self._metric_state_nonhydro.d2dexdz2_fac1_mc,
                "d2dexdz2_fac2_mc": self._metric_state_nonhydro.d2dexdz2_fac2_mc,
                "igradp_method": self._config.igradp_method,
            },
            horizontal_sizes={
                "start_cell_lateral_boundary_level_3": self._start_cell_lateral_boundary_level_3,
                "end_cell_local": self._end_cell_local,
                "end_cell_halo": self._end_cell_halo,
                "end_cell_halo_level_2": self._end_cell_halo_level_2,
            },
            vertical_sizes={
                "nflatlev": self._vertical_params.nflatlev,
                "nflat_gradp": self._metric_state_nonhydro.nflat_gradp,
                "model_top": gtx.int32(0),
                "surface_level": gtx.int32(self._grid.num_levels + 1),
            },
            offset_provider=self._grid.connectivities,
        )

        self._compute_interpolation_and_nonhydro_buoy = setup_program(
            backend=backend,
            program=compute_cell_diagnostics_for_dycore.compute_interpolation_and_nonhydro_buoy,
            constant_args={
                "reference_theta_at_cells_on_model_levels": self._metric_state_nonhydro.reference_theta_at_cells_on_model_levels,
                "ddz_of_reference_exner_at_cells_on_half_levels": self._metric_state_nonhydro.ddz_of_reference_exner_at_cells_on_half_levels,
                "ddqz_z_half": self._metric_state_nonhydro.ddqz_z_half,
                "wgtfac_c": self._metric_state_nonhydro.wgtfac_c,
                "exner_w_explicit_weight_parameter": self._metric_state_nonhydro.exner_w_explicit_weight_parameter,
                "rhotheta_explicit_weight_parameter": self._params.rhotheta_explicit_weight_parameter,
                "rhotheta_implicit_weight_parameter": self._params.rhotheta_implicit_weight_parameter,
            },
            horizontal_sizes={
                "horizontal_start": self._start_cell_lateral_boundary_level_3,
                "horizontal_end": self._end_cell_local,
            },
            vertical_sizes={
                "vertical_start": gtx.int32(1),
                "vertical_end": gtx.int32(self._grid.num_levels),
            },
            offset_provider=self._grid.connectivities,
        )
        self._stencils_61_62 = setup_program(
            backend=backend,
            program=nhsolve_stencils.stencils_61_62,
            horizontal_sizes={
                "horizontal_start": self._start_cell_lateral_boundary,
                "horizontal_end": self._end_cell_lateral_boundary_level_4,
            },
            vertical_sizes={
                "vertical_start": gtx.int32(0),
                "vertical_end": gtx.int32(self._grid.num_levels + 1),
            },
        )
        self._en_smag_fac_for_zero_nshift = setup_program(
            backend=backend,
            program=smagorinsky.en_smag_fac_for_zero_nshift,
            constant_args={
                "vect_a": self._vertical_params.interface_physical_height,
                "hdiff_smag_fac": self._config.fourth_order_divdamp_factor,
                "hdiff_smag_fac2": self._config.fourth_order_divdamp_factor2,
                "hdiff_smag_fac3": self._config.fourth_order_divdamp_factor3,
                "hdiff_smag_fac4": self._config.fourth_order_divdamp_factor4,
                "hdiff_smag_z": self._config.fourth_order_divdamp_z,
                "hdiff_smag_z2": self._config.fourth_order_divdamp_z2,
                "hdiff_smag_z3": self._config.fourth_order_divdamp_z3,
                "hdiff_smag_z4": self._config.fourth_order_divdamp_z4,
            },
            offset_provider={},
        )
        self._init_test_fields = setup_program(
            backend=backend,
            program=nhsolve_stencils.init_test_fields,
            horizontal_sizes={
                "edges_start": self._start_edge_lateral_boundary,
                "edges_end": self._end_edge_local,
                "cells_start": self._start_cell_lateral_boundary,
                "cells_end": self._end_cell_end,
            },
            vertical_sizes={
                "vertical_start": gtx.int32(0),
                "vertical_end": self._grid.num_levels,
            },
        )

        cell_horizontal_sizes = {
            "start_cell_lateral_boundary_level_4": self._start_cell_lateral_boundary_level_4,
            "end_cell_halo": self._end_cell_halo,
            "start_edge_nudging_level_2": self._start_edge_nudging_level_2,
            "end_edge_local": self._end_edge_local,
        }
        shared_constant_args: dict[str, gtx.Field | gtx_typing.Scalar] = {
            "coeff1_dwdz": self._metric_state_nonhydro.coeff1_dwdz,
            "coeff2_dwdz": self._metric_state_nonhydro.coeff2_dwdz,
            "c_intp": self._interpolation_state.c_intp,
            "inv_dual_edge_length": self._edge_geometry.inverse_dual_edge_lengths,
            "inv_primal_edge_length": self._edge_geometry.inverse_primal_edge_lengths,
            "tangent_orientation": self._edge_geometry.tangent_orientation,
            "e_bln_c_s": self._interpolation_state.e_bln_c_s,
            "ddqz_z_half": self._metric_state_nonhydro.ddqz_z_half,
            "geofac_n2s": self._interpolation_state.geofac_n2s,
            "owner_mask": owner_mask,
            "coriolis_frequency": self._edge_geometry.coriolis_frequency,
            "geofac_rot": self._interpolation_state.geofac_rot,
            "coeff_gradekin": self._metric_state_nonhydro.coeff_gradekin,
            "c_lin_e": self._interpolation_state.c_lin_e,
            "ddqz_z_full_e": self._metric_state_nonhydro.ddqz_z_full_e,
            "area_edge": self._edge_geometry.edge_areas,
            "area": self._cell_params.area,
            "geofac_grdiv": self._interpolation_state.geofac_grdiv,
        }

        self._compute_velocity_advection_in_predictor_step = setup_program(
            backend=backend,
            program=compute_velocity_advection_in_predictor_step,
            constant_args={
                "rbf_vec_coeff_e": self._interpolation_state.rbf_vec_coeff_e,
                "wgtfac_e": self._metric_state_nonhydro.wgtfac_e,
                "wgtfacq_e": self._metric_state_nonhydro.wgtfacq_e,
                "ddxn_z_full": self._metric_state_nonhydro.ddxn_z_full,
                "ddxt_z_full": self._metric_state_nonhydro.ddxt_z_full,
                "wgtfac_c": self._metric_state_nonhydro.wgtfac_c,
                **shared_constant_args,
            },
            variants={
                "skip_compute_predictor_vertical_advection": [True, False],
                # Only True: deriving `apply_extra_diffusion_on_vn` from `max_vertical_cfl` would need a
                # device synchronization, so the call site fixes it to True (see the TODO there).
                "apply_extra_diffusion_on_vn": [True],
            },
            horizontal_sizes={
                "start_edge_lateral_boundary_level_5": self._start_edge_lateral_boundary_level_5,
                "end_edge_halo_level_2": self._end_edge_halo_level_2,
                **cell_horizontal_sizes,
            },
            vertical_sizes={
                "nflatlev": self._vertical_params.nflatlev,
                "end_index_of_damping_layer": self._vertical_params.end_index_of_damping_layer,
                "vertical_start": gtx.int32(0),
                "vertical_end": self._grid.num_levels,
            },
            offset_provider=self._grid.connectivities,
        )

        self._compute_velocity_advection_in_corrector_step = setup_program(
            backend=backend,
            program=compute_velocity_advection_in_corrector_step,
            constant_args=shared_constant_args,
            variants={
                # Only True, as for the predictor step above.
                "apply_extra_diffusion_on_vn": [True],
            },
            horizontal_sizes=cell_horizontal_sizes,
            vertical_sizes={
                "end_index_of_damping_layer": self._vertical_params.end_index_of_damping_layer,
                "vertical_start": gtx.int32(0),
                "vertical_end": self._grid.num_levels,
            },
            offset_provider=self._grid.connectivities,
        )

        self._allocate_local_fields(model_backends.get_allocator(backend))

        self._en_smag_fac_for_zero_nshift(
            enh_smag_fac=self.interpolated_fourth_order_divdamp_factor,
        )

        self.p_test_run = False

        self._dtime_previous_substep: ta.wpfloat = ta.wpfloat(0.0)
        """
        Dynamic substep length of previous substep in order to track if rayleigh damping coefficients need to be
        recomputed or not. The substep length should only change in case of high CFL condition.
        """

    def _allocate_local_fields(self, allocator: gtx_typing.Allocator | None) -> None:
        self.temporal_extrapolation_of_perturbed_exner = data_alloc.zero_field(
            self._grid,
            dims.CellDim,
            dims.KDim,
            dtype=ta.vpfloat,
            extend={dims.KDim: 1},
            allocator=allocator,
        )
        """
        Declared as z_exner_ex_pr in ICON.
        """
        self.ddz_of_temporal_extrapolation_of_perturbed_exner_on_model_levels = (
            data_alloc.zero_field(
                self._grid, dims.CellDim, dims.KDim, dtype=ta.vpfloat, allocator=allocator
            )
        )
        """
        Declared as z_dexner_dz_c_1 in ICON.
        """
        self.nonhydro_buoy_at_cells_on_half_levels = data_alloc.zero_field(
            self._grid, dims.CellDim, dims.KHalfDim, dtype=ta.vpfloat, allocator=allocator
        )
        """
        Declared as z_th_ddz_exner_c in ICON. theta' dpi0/dz + theta (1 - eta_impl) dpi'/dz.
        It represents the vertical pressure gradient and buoyancy acceleration.
        Note that it only has nlev because it is only used in computation of the explicit
        term for updating w, and w at model top/bottom is diagnosed.
        """
        self.perturbed_rho_at_cells_on_model_levels = data_alloc.zero_field(
            self._grid, dims.CellDim, dims.KDim, dtype=ta.vpfloat, allocator=allocator
        )
        """
        Declared as z_rth_pr_1 in ICON.
        """
        self.perturbed_theta_v_at_cells_on_model_levels = data_alloc.zero_field(
            self._grid, dims.CellDim, dims.KDim, dtype=ta.vpfloat, allocator=allocator
        )
        """
        Declared as z_rth_pr_2 in ICON.
        """
        self.d2dz2_of_temporal_extrapolation_of_perturbed_exner_on_model_levels = (
            data_alloc.zero_field(
                self._grid, dims.CellDim, dims.KDim, dtype=ta.vpfloat, allocator=allocator
            )
        )
        """
        Declared as z_dexner_dz_c_2 in ICON.
        """
        self.z_vn_avg = data_alloc.zero_field(
            self._grid, dims.EdgeDim, dims.KDim, dtype=ta.wpfloat, allocator=allocator
        )
        self.theta_v_flux_at_edges_on_model_levels = data_alloc.zero_field(
            self._grid, dims.EdgeDim, dims.KDim, dtype=ta.wpfloat, allocator=allocator
        )
        """
        Declared as z_theta_v_fl_e in ICON.
        """
        self.z_rho_v = data_alloc.zero_field(
            self._grid, dims.VertexDim, dims.KDim, dtype=ta.wpfloat, allocator=allocator
        )
        self.z_theta_v_v = data_alloc.zero_field(
            self._grid, dims.VertexDim, dims.KDim, dtype=ta.wpfloat, allocator=allocator
        )
        self._contravariant_correction_at_edges_on_model_levels = data_alloc.zero_field(
            self._grid, dims.EdgeDim, dims.KDim, dtype=ta.vpfloat, allocator=allocator
        )
        """
        Declared as z_w_concorr_me in ICON. vn dz/dn + vt dz/dt, z is topography height
        """
        self.hydrostatic_correction_on_lowest_level = gtx.constructors.zeros(
            domain={
                dims.EdgeDim: (0, self._grid.num_edges),
                dims.KDim: (self._grid.num_levels - 1, self._grid.num_levels),
            },
            allocator=allocator,
            dtype=ta.vpfloat,
        )
        # using GT4Py internal API to create a 1D field view from the (num_edges, 1)-sized field
        self.hydrostatic_correction_on_lowest_level_1d_view = gtx_common._field(
            self.hydrostatic_correction_on_lowest_level.ndarray[:, 0],
            domain={dims.EdgeDim: (0, self._grid.num_edges)},
        )
        """
        Declared as z_hydro_corr in ICON. Used for computation of horizontal pressure gradient over steep slope.
        """
        self.rayleigh_damping_factor = data_alloc.zero_field(
            self._grid, dims.KHalfDim, dtype=ta.wpfloat, allocator=allocator
        )
        """
        Declared as z_raylfac in ICON.
        """
        self.interpolated_fourth_order_divdamp_factor = data_alloc.zero_field(
            self._grid, dims.KDim, dtype=ta.wpfloat, allocator=allocator
        )
        """
        Declared as enh_divdamp_fac in ICON.
        """
        self.intermediate_fields = state.allocate(IntermediateFields, self._grid, allocator)
        self._vertical_cfl = data_alloc.zero_field(
            self._grid, dims.CellDim, dims.KHalfDim, allocator=allocator, dtype=ta.vpfloat
        )

    def _determine_local_domains(self) -> None:
        vertex_domain = h_grid.domain(dims.VertexDim)
        cell_domain = h_grid.domain(dims.CellDim)
        edge_domain = h_grid.domain(dims.EdgeDim)
        edge_halo_level_2 = edge_domain(h_grid.Zone.HALO_LEVEL_2)

        self._start_cell_lateral_boundary = self._grid.start_index(
            cell_domain(h_grid.Zone.LATERAL_BOUNDARY)
        )
        self._start_cell_lateral_boundary_level_3 = self._grid.start_index(
            cell_domain(h_grid.Zone.LATERAL_BOUNDARY_LEVEL_3)
        )
        self._start_cell_lateral_boundary_level_4 = self._grid.start_index(
            cell_domain(h_grid.Zone.LATERAL_BOUNDARY_LEVEL_4)
        )
        self._start_cell_nudging = self._grid.start_index(cell_domain(h_grid.Zone.NUDGING))
        self._start_cell_local = self._grid.start_index(cell_domain(h_grid.Zone.LOCAL))
        self._start_cell_halo = self._grid.start_index(cell_domain(h_grid.Zone.HALO))

        self._end_cell_lateral_boundary_level_4 = self._grid.end_index(
            cell_domain(h_grid.Zone.LATERAL_BOUNDARY_LEVEL_4)
        )
        self._end_cell_local = self._grid.end_index(cell_domain(h_grid.Zone.LOCAL))
        self._end_cell_halo = self._grid.end_index(cell_domain(h_grid.Zone.HALO))
        self._end_cell_halo_level_2 = self._grid.end_index(cell_domain(h_grid.Zone.HALO_LEVEL_2))
        self._end_cell_end = self._grid.end_index(cell_domain(h_grid.Zone.END))

        self._start_edge_lateral_boundary = self._grid.start_index(
            edge_domain(h_grid.Zone.LATERAL_BOUNDARY)
        )
        self._start_edge_lateral_boundary_level_5 = self._grid.start_index(
            edge_domain(h_grid.Zone.LATERAL_BOUNDARY_LEVEL_5)
        )
        self._start_edge_lateral_boundary_level_7 = self._grid.start_index(
            edge_domain(h_grid.Zone.LATERAL_BOUNDARY_LEVEL_7)
        )
        self._start_edge_nudging_level_2 = self._grid.start_index(
            edge_domain(h_grid.Zone.NUDGING_LEVEL_2)
        )

        self._start_edge_halo_level_2 = self._grid.start_index(edge_halo_level_2)

        self._end_edge_nudging = self._grid.end_index(edge_domain(h_grid.Zone.NUDGING))
        self._end_edge_local = self._grid.end_index(edge_domain(h_grid.Zone.LOCAL))
        self._end_edge_halo = self._grid.end_index(edge_domain(h_grid.Zone.HALO))
        self._end_edge_halo_level_2 = self._grid.end_index(edge_halo_level_2)
        self._end_edge_end = self._grid.end_index(edge_domain(h_grid.Zone.END))

        self._start_vertex_lateral_boundary_level_2 = self._grid.start_index(
            vertex_domain(h_grid.Zone.LATERAL_BOUNDARY_LEVEL_2)
        )
        self._end_vertex_halo = self._grid.end_index(vertex_domain(h_grid.Zone.HALO))

    def _get_rayleigh_damping_factor(self, dtime: float) -> fa.KField[float]:
        if dtime != self._dtime_previous_substep:
            #  Precompute Rayleigh damping factor if substep magnitude changes
            self._compute_rayleigh_damping_factor(
                rayleigh_damping_factor=self.rayleigh_damping_factor,
                dtime=dtime,
            )
            self._dtime_previous_substep = dtime
        return self.rayleigh_damping_factor

    def run(self, input: Input, output: Output) -> Output:
        """
        Update the prognostic variables (`output`) after the dynamical process over one substep.
        """
        dtime = ta.wpfloat(input.dtime)
        at_initial_timestep = input.at_initial_timestep
        at_first_substep = input.at_first_substep
        at_last_substep = input.at_last_substep
        prepare_fluxes_for_advection = input.prepare_fluxes_for_advection
        log.info(
            f"running timestep: dtime = {dtime}, initial_timestep = {at_initial_timestep}, first_substep = {at_first_substep}, last_substep = {at_last_substep}, prep_adv = {prepare_fluxes_for_advection}"
        )
        # Updated in place: when the caller passes distinct buffers, start from
        # the input's.
        # Here we cannot use copy_to_output because it would also copy from
        # now.* into next.*
        for source, target in (
            (
                input.perturbed_exner_at_cells_on_model_levels,
                output.perturbed_exner_at_cells_on_model_levels,
            ),
            (input.max_vertical_cfl, output.max_vertical_cfl),
        ):
            if target.ndarray is not source.ndarray:
                target.ndarray[...] = source.ndarray  # type: ignore[index]  # NDArrayObject declares no __setitem__

        if self.p_test_run:
            self._init_test_fields(
                self.intermediate_fields.rho_at_edges_on_model_levels,
                self.intermediate_fields.theta_v_at_edges_on_model_levels,
                self.intermediate_fields.dwdz_at_cells_on_model_levels,
                self.intermediate_fields.horizontal_gradient_of_normal_wind_divergence,
            )

        self.run_predictor_step(input, output, z_fields=self.intermediate_fields)
        self.run_corrector_step(input, output, z_fields=self.intermediate_fields)
        if self._grid.limited_area:
            self._compute_exner_from_rhotheta_in_lateral_boundary(
                rho=output.rho,
                theta_v=output.theta_v,
                exner=output.exner,
            )
        self._update_theta_and_exner_in_halo(
            rho_now=input.rho,
            rho_new=output.rho,
            theta_v_now=input.theta_v,
            theta_v_new=output.theta_v,
            exner_now=input.exner,
            exner_new=output.exner,
        )
        return output

    def run_predictor_step(
        self, input: Input, output: Output, *, z_fields: IntermediateFields
    ) -> None:
        """
        Runs the predictor step of the non-hydrostatic solver.
        """
        dtime = ta.wpfloat(input.dtime)
        at_initial_timestep = input.at_initial_timestep
        at_first_substep = input.at_first_substep
        is_iau_active = input.is_iau_active
        iau_wgt_dyn = ta.wpfloat(input.iau_wgt_dyn)

        log.info(
            f"running predictor step: dtime = {dtime}, initial_timestep = {at_initial_timestep} at_first_substep = {at_first_substep}"
        )

        if at_first_substep:
            # Recompute only vn tendency
            skip_compute_predictor_vertical_advection: bool = (
                self._config.itime_scheme == dycore_states.TimeSteppingScheme.MOST_EFFICIENT
                and not (at_initial_timestep and at_first_substep)
            )

            # Note, if we compute `apply_extra_diffusion_on_vn = max_vertical_cfl > VerticalCflConstants.W_LIMIT`
            # from the reduction below, we would have to synchronize with the device before this call.
            # TODO (Chia Rui): to decide whether make apply_extra_diffusion_on_vn a config parameter or remove it or always turn on extra diffusion
            apply_extra_diffusion_on_vn = True

            # TODO(havogt): however, our test data is probably not able to catch cfl_clipping conditions
            self._compute_velocity_advection_in_predictor_step(
                tangential_wind=output.tangential_wind,
                tangential_wind_on_half_levels=z_fields.tangential_wind_on_half_levels,
                vn_on_half_levels=output.vn_on_half_levels,
                horizontal_kinetic_energy_at_edges_on_model_levels=z_fields.horizontal_kinetic_energy_at_edges_on_model_levels,
                contravariant_correction_at_edges_on_model_levels=self._contravariant_correction_at_edges_on_model_levels,
                contravariant_correction_at_cells_on_half_levels=output.contravariant_correction_at_cells_on_half_levels,
                vertical_wind_advective_tendency=output.vertical_wind_advective_tendency_predictor,
                vertical_cfl=self._vertical_cfl,
                normal_wind_advective_tendency=output.normal_wind_advective_tendency_predictor,
                vn=input.vn,
                w=input.w,
                dtime=dtime,
                skip_compute_predictor_vertical_advection=skip_compute_predictor_vertical_advection,
                apply_extra_diffusion_on_vn=apply_extra_diffusion_on_vn,
            )

            _update_max_vertical_cfl(
                output.max_vertical_cfl.ndarray,
                self._vertical_cfl,
                self._start_cell_lateral_boundary_level_4,
                self._end_cell_halo,
            )

        self._compute_perturbed_quantities_and_interpolation(
            temporal_extrapolation_of_perturbed_exner=self.temporal_extrapolation_of_perturbed_exner,
            ddz_of_temporal_extrapolation_of_perturbed_exner_on_model_levels=self.ddz_of_temporal_extrapolation_of_perturbed_exner_on_model_levels,
            d2dz2_of_temporal_extrapolation_of_perturbed_exner_on_model_levels=self.d2dz2_of_temporal_extrapolation_of_perturbed_exner_on_model_levels,
            perturbed_exner_at_cells_on_model_levels=output.perturbed_exner_at_cells_on_model_levels,
            perturbed_rho_at_cells_on_model_levels=self.perturbed_rho_at_cells_on_model_levels,
            perturbed_theta_v_at_cells_on_model_levels=self.perturbed_theta_v_at_cells_on_model_levels,
            rho_at_cells_on_half_levels=output.rho_at_cells_on_half_levels,
            theta_v_at_cells_on_half_levels=output.theta_v_at_cells_on_half_levels,
            current_rho=input.rho,
            current_theta_v=input.theta_v,
            nonhydro_buoy_at_cells_on_half_levels=self.nonhydro_buoy_at_cells_on_half_levels,
            current_exner=input.exner,
        )

        log.debug("predictor: start stencil compute_rho_theta_pgrad_and_update_vn")
        self._compute_hydrostatic_correction_term(
            theta_v=input.theta_v,
            theta_v_ic=output.theta_v_at_cells_on_half_levels,
            z_hydro_corr=self.hydrostatic_correction_on_lowest_level,
        )

        self._compute_rho_theta_pgrad_and_update_vn(
            rho_at_edges_on_model_levels=z_fields.rho_at_edges_on_model_levels,
            theta_v_at_edges_on_model_levels=z_fields.theta_v_at_edges_on_model_levels,
            horizontal_pressure_gradient=z_fields.horizontal_pressure_gradient,
            next_vn=output.vn,
            current_vn=input.vn,
            tangential_wind=output.tangential_wind,
            perturbed_rho_at_cells_on_model_levels=self.perturbed_rho_at_cells_on_model_levels,
            perturbed_theta_v_at_cells_on_model_levels=self.perturbed_theta_v_at_cells_on_model_levels,
            temporal_extrapolation_of_perturbed_exner=self.temporal_extrapolation_of_perturbed_exner,
            ddz_of_temporal_extrapolation_of_perturbed_exner_on_model_levels=self.ddz_of_temporal_extrapolation_of_perturbed_exner_on_model_levels,
            d2dz2_of_temporal_extrapolation_of_perturbed_exner_on_model_levels=self.d2dz2_of_temporal_extrapolation_of_perturbed_exner_on_model_levels,
            hydrostatic_correction_on_lowest_level=self.hydrostatic_correction_on_lowest_level_1d_view,
            predictor_normal_wind_advective_tendency=output.normal_wind_advective_tendency_predictor,
            normal_wind_tendency_due_to_slow_physics_process=input.normal_wind_tendency_due_to_slow_physics_process,
            normal_wind_iau_increment=input.normal_wind_iau_increment,
            grf_tend_vn=input.grf_tend_vn,
            is_iau_active=is_iau_active,
            iau_wgt_dyn=iau_wgt_dyn,
            dtime=dtime,
        )

        log.debug("exchanging prognostic field 'vn' and local field 'rho_at_edges_on_model_levels'")
        self._exchange.exchange(
            dims.EdgeDim,
            output.vn,
            z_fields.rho_at_edges_on_model_levels,
            stream=decomposition.DEFAULT_STREAM,
        )

        self._compute_horizontal_velocity_quantities_and_fluxes(
            spatially_averaged_vn=self.z_vn_avg,
            horizontal_gradient_of_normal_wind_divergence=z_fields.horizontal_gradient_of_normal_wind_divergence,
            tangential_wind=output.tangential_wind,
            mass_flux_at_edges_on_model_levels=output.mass_flux_at_edges_on_model_levels,
            theta_v_flux_at_edges_on_model_levels=self.theta_v_flux_at_edges_on_model_levels,
            tangential_wind_on_half_levels=z_fields.tangential_wind_on_half_levels,
            vn_on_half_levels=output.vn_on_half_levels,
            horizontal_kinetic_energy_at_edges_on_model_levels=z_fields.horizontal_kinetic_energy_at_edges_on_model_levels,
            contravariant_correction_at_edges_on_model_levels=self._contravariant_correction_at_edges_on_model_levels,
            vn=output.vn,
            rho_at_edges_on_model_levels=z_fields.rho_at_edges_on_model_levels,
            theta_v_at_edges_on_model_levels=z_fields.theta_v_at_edges_on_model_levels,
        )

        self._vertically_implicit_solver_at_predictor_step(
            contravariant_correction_at_cells_on_half_levels=output.contravariant_correction_at_cells_on_half_levels,
            next_w=output.w,
            next_rho=output.rho,
            next_exner=output.exner,
            next_theta_v=output.theta_v,
            dwdz_at_cells_on_model_levels=z_fields.dwdz_at_cells_on_model_levels,
            exner_dynamical_increment=output.exner_dynamical_increment,
            mass_flux_at_edges_on_model_levels=output.mass_flux_at_edges_on_model_levels,
            theta_v_flux_at_edges_on_model_levels=self.theta_v_flux_at_edges_on_model_levels,
            predictor_vertical_wind_advective_tendency=output.vertical_wind_advective_tendency_predictor,
            nonhydro_buoy_at_cells_on_half_levels=self.nonhydro_buoy_at_cells_on_half_levels,
            rho_at_cells_on_half_levels=output.rho_at_cells_on_half_levels,
            contravariant_correction_at_edges_on_model_levels=self._contravariant_correction_at_edges_on_model_levels,
            current_exner=input.exner,
            current_rho=input.rho,
            current_theta_v=input.theta_v,
            current_w=input.w,
            theta_v_at_cells_on_half_levels=output.theta_v_at_cells_on_half_levels,
            perturbed_exner_at_cells_on_model_levels=output.perturbed_exner_at_cells_on_model_levels,
            exner_tendency_due_to_slow_physics=input.exner_tendency_due_to_slow_physics,
            rho_iau_increment=input.rho_iau_increment,
            exner_iau_increment=input.exner_iau_increment,
            rayleigh_damping_factor=self._get_rayleigh_damping_factor(dtime),
            dtime=dtime,
            at_first_substep=at_first_substep,
            is_iau_active=is_iau_active,
            iau_wgt_dyn=iau_wgt_dyn,
        )

        if self._grid.limited_area:
            self._stencils_61_62(
                rho_now=input.rho,
                grf_tend_rho=input.grf_tend_rho,
                theta_v_now=input.theta_v,
                grf_tend_thv=input.grf_tend_thv,
                w_now=input.w,
                grf_tend_w=input.grf_tend_w,
                rho_new=output.rho,
                exner_new=output.exner,
                w_new=output.w,
                dtime=dtime,
            )

        if self._grid.limited_area and self._config.divdamp_type >= 3:
            self._compute_dwdz_for_divergence_damping(
                w=output.w,
                w_concorr_c=output.contravariant_correction_at_cells_on_half_levels,
                z_dwdz_dd=z_fields.dwdz_at_cells_on_model_levels,
            )

        if self._config.divdamp_type >= 3:
            log.debug(
                "exchanging prognostic field 'w' and local field 'dwdz_at_cells_on_model_levels'"
            )
            self._exchange.exchange(
                dims.CellDim,
                output.w,
                z_fields.dwdz_at_cells_on_model_levels,
                stream=decomposition.DEFAULT_STREAM,
            )
        else:
            log.debug("exchanging prognostic field 'w'")
            self._exchange.exchange(
                dims.CellDim,
                output.w,
                stream=decomposition.DEFAULT_STREAM,
            )

    def run_corrector_step(
        self, input: Input, output: Output, *, z_fields: IntermediateFields
    ) -> None:
        second_order_divdamp_factor = input.second_order_divdamp_factor
        dtime = ta.wpfloat(input.dtime)
        ndyn_substeps_var = input.ndyn_substeps_var
        prepare_fluxes_for_advection = input.prepare_fluxes_for_advection
        at_first_substep = input.at_first_substep
        at_last_substep = input.at_last_substep
        is_iau_active = input.is_iau_active
        iau_wgt_dyn = ta.wpfloat(input.iau_wgt_dyn)
        log.info(
            f"running corrector step: dtime = {dtime}, prep_adv = {prepare_fluxes_for_advection},  "
            f"second_order_divdamp_factor = {second_order_divdamp_factor}, at_first_substep = {at_first_substep}, at_last_substep = {at_last_substep}  "
        )

        ndyn_substeps_var_wp = ta.wpfloat(ndyn_substeps_var)
        # Inverse value of ndyn_substeps for tracer advection precomputations
        r_nsubsteps = ta.wpfloat(1.0) / ndyn_substeps_var_wp

        second_order_divdamp_factor_wp = ta.wpfloat(second_order_divdamp_factor)

        # scaling factor for second-order divergence damping: second_order_divdamp_factor_from_sfc_to_divdamp_z*delta_x**2
        # delta_x**2 is approximated by the mean cell area
        # Coefficient for reduced fourth-order divergence d
        assert self._cell_params.mean_cell_area is not None
        second_order_divdamp_scaling_coeff = second_order_divdamp_factor_wp * ta.wpfloat(
            self._cell_params.mean_cell_area
        )

        log.debug("corrector run velocity advection")
        # Note, if we compute `apply_extra_diffusion_on_vn = max_vertical_cfl > VerticalCflConstants.W_LIMIT`
        # from the reduction below, we would have to synchronize with the device before this call.
        # TODO (Chia Rui): to decide whether make apply_extra_diffusion_on_vn a config parameter or remove it or always turn on extra diffusion
        apply_extra_diffusion_on_vn = True

        self._compute_velocity_advection_in_corrector_step(
            vertical_wind_advective_tendency=output.vertical_wind_advective_tendency_corrector,
            vertical_cfl=self._vertical_cfl,
            normal_wind_advective_tendency=output.normal_wind_advective_tendency_corrector,
            vn=output.vn,
            w=output.w,
            tangential_wind=output.tangential_wind,
            tangential_wind_on_half_levels=z_fields.tangential_wind_on_half_levels,
            vn_on_half_levels=output.vn_on_half_levels,
            horizontal_kinetic_energy_at_edges_on_model_levels=z_fields.horizontal_kinetic_energy_at_edges_on_model_levels,
            contravariant_correction_at_cells_on_half_levels=output.contravariant_correction_at_cells_on_half_levels,
            dtime=dtime,
            apply_extra_diffusion_on_vn=apply_extra_diffusion_on_vn,
        )

        _update_max_vertical_cfl(
            output.max_vertical_cfl.ndarray,
            self._vertical_cfl,
            self._start_cell_lateral_boundary_level_4,
            self._end_cell_halo,
        )

        self._compute_interpolation_and_nonhydro_buoy(
            rho_at_cells_on_half_levels=output.rho_at_cells_on_half_levels,
            theta_v_at_cells_on_half_levels=output.theta_v_at_cells_on_half_levels,
            nonhydro_buoy_at_cells_on_half_levels=self.nonhydro_buoy_at_cells_on_half_levels,
            w=output.w,
            contravariant_correction_at_cells_on_half_levels=output.contravariant_correction_at_cells_on_half_levels,
            current_rho=input.rho,
            next_rho=output.rho,
            current_theta_v=input.theta_v,
            next_theta_v=output.theta_v,
            perturbed_exner_at_cells_on_model_levels=output.perturbed_exner_at_cells_on_model_levels,
            dtime=dtime,
        )

        log.debug("corrector: start stencil apply_divergence_damping_and_update_vn")
        apply_2nd_order_divergence_damping = (
            self._config.divdamp_order == dycore_states.DivergenceDampingOrder.SECOND_ORDER
            or (
                self._config.divdamp_order == dycore_states.DivergenceDampingOrder.COMBINED
                and second_order_divdamp_scaling_coeff > ta.wpfloat(1.0e-6)
            )
        )
        apply_4th_order_divergence_damping = (
            self._config.divdamp_order == dycore_states.DivergenceDampingOrder.FOURTH_ORDER
            or (
                self._config.divdamp_order == dycore_states.DivergenceDampingOrder.COMBINED
                and second_order_divdamp_factor_wp
                <= (ta.wpfloat(4.0) * self._config.fourth_order_divdamp_factor)
            )
        )

        self._apply_divergence_damping_and_update_vn(
            horizontal_gradient_of_normal_wind_divergence=z_fields.horizontal_gradient_of_normal_wind_divergence,
            next_vn=output.vn,
            current_vn=input.vn,
            dwdz_at_cells_on_model_levels=z_fields.dwdz_at_cells_on_model_levels,
            predictor_normal_wind_advective_tendency=output.normal_wind_advective_tendency_predictor,
            corrector_normal_wind_advective_tendency=output.normal_wind_advective_tendency_corrector,
            normal_wind_tendency_due_to_slow_physics_process=input.normal_wind_tendency_due_to_slow_physics_process,
            normal_wind_iau_increment=input.normal_wind_iau_increment,
            theta_v_at_edges_on_model_levels=z_fields.theta_v_at_edges_on_model_levels,
            horizontal_pressure_gradient=z_fields.horizontal_pressure_gradient,
            interpolated_fourth_order_divdamp_factor=self.interpolated_fourth_order_divdamp_factor,
            second_order_divdamp_factor=second_order_divdamp_factor_wp,
            second_order_divdamp_scaling_coeff=second_order_divdamp_scaling_coeff,
            dtime=dtime,
            apply_2nd_order_divergence_damping=apply_2nd_order_divergence_damping,
            apply_4th_order_divergence_damping=apply_4th_order_divergence_damping,
            is_iau_active=is_iau_active,
            iau_wgt_dyn=iau_wgt_dyn,
        )

        log.debug("exchanging prognostic field 'vn'")
        self._exchange.exchange(
            dims.EdgeDim,
            output.vn,
            stream=decomposition.DEFAULT_STREAM,
        )

        self._compute_averaged_vn_and_fluxes(
            spatially_averaged_vn=self.z_vn_avg,
            mass_flux_at_edges_on_model_levels=output.mass_flux_at_edges_on_model_levels,
            theta_v_flux_at_edges_on_model_levels=self.theta_v_flux_at_edges_on_model_levels,
            substep_and_spatially_averaged_vn=output.vn_traj,
            substep_averaged_mass_flux=output.mass_flx_me,
            vn=output.vn,
            rho_at_edges_on_model_levels=z_fields.rho_at_edges_on_model_levels,
            theta_v_at_edges_on_model_levels=z_fields.theta_v_at_edges_on_model_levels,
            prepare_fluxes_for_advection=prepare_fluxes_for_advection,
            at_first_substep=at_first_substep,
            r_nsubsteps=r_nsubsteps,
        )

        self._vertically_implicit_solver_at_corrector_step(
            next_w=output.w,
            next_rho=output.rho,
            next_exner=output.exner,
            next_theta_v=output.theta_v,
            dynamical_vertical_mass_flux_at_cells_on_half_levels=output.dynamical_vertical_mass_flux_at_cells_on_half_levels,
            dynamical_vertical_volumetric_flux_at_cells_on_half_levels=output.dynamical_vertical_volumetric_flux_at_cells_on_half_levels,
            exner_dynamical_increment=output.exner_dynamical_increment,
            geofac_div=self._interpolation_state.geofac_div,
            mass_flux_at_edges_on_model_levels=output.mass_flux_at_edges_on_model_levels,
            theta_v_flux_at_edges_on_model_levels=self.theta_v_flux_at_edges_on_model_levels,
            predictor_vertical_wind_advective_tendency=output.vertical_wind_advective_tendency_predictor,
            corrector_vertical_wind_advective_tendency=output.vertical_wind_advective_tendency_corrector,
            nonhydro_buoy_at_cells_on_half_levels=self.nonhydro_buoy_at_cells_on_half_levels,
            rho_at_cells_on_half_levels=output.rho_at_cells_on_half_levels,
            contravariant_correction_at_cells_on_half_levels=output.contravariant_correction_at_cells_on_half_levels,
            current_exner=input.exner,
            current_rho=input.rho,
            current_theta_v=input.theta_v,
            current_w=input.w,
            theta_v_at_cells_on_half_levels=output.theta_v_at_cells_on_half_levels,
            perturbed_exner_at_cells_on_model_levels=output.perturbed_exner_at_cells_on_model_levels,
            exner_tendency_due_to_slow_physics=input.exner_tendency_due_to_slow_physics,
            rho_iau_increment=input.rho_iau_increment,
            exner_iau_increment=input.exner_iau_increment,
            is_iau_active=is_iau_active,
            iau_wgt_dyn=iau_wgt_dyn,
            rayleigh_damping_factor=self._get_rayleigh_damping_factor(dtime),
            prepare_fluxes_for_advection=prepare_fluxes_for_advection,
            r_nsubsteps=r_nsubsteps,
            ndyn_substeps_var=ndyn_substeps_var_wp,
            dtime=dtime,
            at_first_substep=at_first_substep,
            at_last_substep=at_last_substep,
        )

        # prepare flux field for tracer advection on lateral boundary, if exists
        if self._grid.limited_area:
            if prepare_fluxes_for_advection:
                if at_first_substep:
                    log.debug(
                        "corrector step sets output.dynamical_vertical_mass_flux_at_cells_on_half_levels to zero"
                    )
                    self._set_constant_on_half_levels_on_cells(
                        field=output.dynamical_vertical_mass_flux_at_cells_on_half_levels,
                        value=ta.wpfloat(0.0),
                    )
                self._update_mass_flux_weighted(
                    rho_ic=output.rho_at_cells_on_half_levels,
                    w_now=input.w,
                    w_new=output.w,
                    w_concorr_c=output.contravariant_correction_at_cells_on_half_levels,
                    mass_flx_ic=output.dynamical_vertical_mass_flux_at_cells_on_half_levels,
                    r_nsubsteps=r_nsubsteps,
                )

        log.debug("exchange prognostic fields 'rho' , 'exner', 'w'")
        self._exchange.exchange(
            dims.CellDim,
            output.rho,
            output.exner,
            output.w,
            stream=decomposition.DEFAULT_STREAM,
        )


class MoistCorrection(component.Component):
    """
    Correct exner and theta_v for the moisture dependence of the heat capacities.

    The dynamical core is dry; ICON applies this correction (thermo_src_term, switched on by
    lmoist_thdyn) once per time step, after the dynamics and diffusion. It needs the fluxes
    averaged over the substeps, that is `prepare_fluxes_for_advection` of `SolveNonhydro`.
    """

    class Input(state.State):
        vn_traj: field.Field[qty.VnOnEdgeK]
        dynamical_vertical_volumetric_flux_at_cells_on_half_levels: field.Field[
            qty.VerticalVolumetricFluxOnCellKHalf
        ]
        qv: field.Field[qty.QvOnCellK] | None
        qc: field.Field[qty.QcOnCellK] | None
        qi: field.Field[qty.QiOnCellK] | None
        qr: field.Field[qty.QrOnCellK] | None
        qs: field.Field[qty.QsOnCellK] | None
        qg: field.Field[qty.QgOnCellK] | None
        exner: field.Field[qty.ExnerOnCellK]
        theta_v: field.Field[qty.ThetaVOnCellK]
        dtime: float

    class Output(state.State):
        exner: field.Field[qty.ExnerOnCellK]
        theta_v: field.Field[qty.ThetaVOnCellK]

    def __init__(
        self,
        *,
        grid: icon_grid.IconGrid,
        geofac_div: gtx.Field[gtx.Dims[dims.CellDim, dims.C2EDim], ta.wpfloat],
        ddqz_z_full_e: fa.EdgeKField[ta.wpfloat],
        inv_ddqz_z_full: fa.CellKField[ta.wpfloat],
        vertical_params: v_grid.VerticalGrid,
        backend: model_backends.BackendLike,
        exchange: decomposition.ExchangeRuntime,
    ) -> None:
        self._grid = grid
        self._vertical_params = vertical_params
        self._exchange = exchange
        self._zero_water_species = data_alloc.zero_field(
            self._grid, dims.CellDim, dims.KDim, allocator=model_backends.get_allocator(backend)
        )
        self._exner_tmp = data_alloc.zero_field(
            self._grid, dims.CellDim, dims.KDim, allocator=model_backends.get_allocator(backend)
        )
        self._theta_v_tmp = data_alloc.zero_field(
            self._grid, dims.CellDim, dims.KDim, allocator=model_backends.get_allocator(backend)
        )
        cell_domain = h_grid.domain(dims.CellDim)
        horizontal_sizes = {
            "horizontal_start": self._grid.start_index(cell_domain(h_grid.Zone.NUDGING)),
            "horizontal_end": self._grid.end_index(cell_domain(h_grid.Zone.LOCAL)),
        }
        vertical_sizes = {
            "vertical_start": gtx.int32(1),
            "vertical_end": gtx.int32(self._grid.num_levels),
        }
        self._copy_field_on_cell_k = setup_program(
            backend=backend,
            program=generic_math_operations.copy_field_on_cell_k,
            horizontal_sizes=horizontal_sizes,
            vertical_sizes=vertical_sizes,
            offset_provider={},
        )
        self._correct_exner_and_theta_v_for_moist_heat_capacities = setup_program(
            backend=backend,
            program=correct_exner_and_theta_v_for_moist_heat_capacities,
            constant_args={
                "geofac_div": geofac_div,
                "ddqz_z_full_e": ddqz_z_full_e,
                "inv_ddqz_z_full": inv_ddqz_z_full,
                "kstart_moist": self._vertical_params.kstart_moist,
            },
            horizontal_sizes=horizontal_sizes,
            vertical_sizes=vertical_sizes,
            offset_provider=self._grid.connectivities,
        )

    def _water_species(
        self, species: fa.CellKField[ta.wpfloat] | None
    ) -> fa.CellKField[ta.wpfloat]:
        return self._zero_water_species if species is None else species

    def run(self, input: Input, output: Output) -> Output:
        # the top level and the lateral boundary are not corrected
        component.copy_to_output(input, output)
        # `output` may share its buffers with `input`, but the program must not read what it
        # writes: theta_v depends on the uncorrected exner, and a backend that does not know of
        # the aliasing may read exner after having corrected it (DaCe does).
        self._copy_field_on_cell_k(field=input.exner, output_field=self._exner_tmp)
        self._copy_field_on_cell_k(field=input.theta_v, output_field=self._theta_v_tmp)
        self._correct_exner_and_theta_v_for_moist_heat_capacities(
            vn_traj=input.vn_traj,
            vol_flx_ic=input.dynamical_vertical_volumetric_flux_at_cells_on_half_levels,
            qv=self._water_species(input.qv),
            qc=self._water_species(input.qc),
            qi=self._water_species(input.qi),
            qr=self._water_species(input.qr),
            qs=self._water_species(input.qs),
            qg=self._water_species(input.qg),
            exner=self._exner_tmp,
            theta_v=self._theta_v_tmp,
            corrected_exner=output.exner,
            corrected_theta_v=output.theta_v,
            dtime=ta.wpfloat(input.dtime),
        )
        # ICON does not do a halo exchange here (possibly assuming that physics is always on if the
        # moisture correction is on), but ICON4Py does for the time being, to remove the need for a
        # switch that depends on other components.
        log.debug("exchanging prognostic fields 'exner' and 'theta_v'")
        self._exchange.exchange(
            dims.CellDim,
            output.exner,
            output.theta_v,
            stream=decomposition.DEFAULT_STREAM,
        )
        return output
