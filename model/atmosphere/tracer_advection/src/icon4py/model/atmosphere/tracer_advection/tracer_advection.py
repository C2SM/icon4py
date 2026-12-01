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
from abc import ABC, abstractmethod
from enum import Enum
from typing import NamedTuple

import gt4py.next as gtx
import gt4py.next.typing as gtx_typing

import icon4py.model.common.grid.states as grid_states
from icon4py.model.atmosphere.tracer_advection import (
    tracer_advection_horizontal,
    tracer_advection_states,
    tracer_advection_vertical,
)
from icon4py.model.atmosphere.tracer_advection.stencils.apply_density_increment import (
    apply_density_increment,
)
from icon4py.model.atmosphere.tracer_advection.stencils.apply_interpolated_tracer_time_tendency import (
    apply_interpolated_tracer_time_tendency,
)
from icon4py.model.atmosphere.tracer_advection.stencils.compute_tendency import compute_tendency
from icon4py.model.common import (
    component,
    dimension as dims,
    field,
    field_type_aliases as fa,
    model_backends,
    quantities as qty,
    state,
    states,
    type_alias as ta,
)
from icon4py.model.common.config import config_io
from icon4py.model.common.decomposition import definitions as decomposition
from icon4py.model.common.grid import horizontal as h_grid, icon as icon_grid
from icon4py.model.common.math.stencils import generic_math_operations
from icon4py.model.common.model_options import setup_program
from icon4py.model.common.utils import data_allocation as data_alloc


"""
Advection module ported from ICON mo_advection_stepping.f90.
"""

log = logging.getLogger(__name__)


@config_io.register_enum
class HorizontalAdvectionType(Enum):
    """
    Horizontal operator scheme for tracer advection (originally ihadv_tracer).
    """

    #: no horizontal tracer advection
    NO_ADVECTION = 0
    #: 1st order upwind
    FIRST_ORDER_UPWIND = 1
    #: 2nd order MIURA with linear reconstruction
    SECOND_ORDER_LINEAR_MIURA = 2
    #: 3rd order MIURA with quadratic/cubic reconstruction
    THIRD_ORDER_MIURA = 3
    #: flux form semi-Lagrangian (FFSL)
    FLUX_FORM_SEMI_LAGRANGIAN = 4
    #: hybrid FFSL and 3rd order MIURA
    HYBRID_FFSL_THIRD_ORDER_MIURA = 5
    #: 2nd order MIURA with subcycling (miura_cycl) on all levels
    SECOND_ORDER_MIURA_SUBCYCLING = 20
    #: 2nd order MIURA, with subcycling (miura_cycl) above hbot_qvsubstep
    SECOND_ORDER_MIURA_WITH_SUBCYCLING_ABOVE = 22
    #: 3rd order MIURA, with 2nd order MIURA with subcycling (miura_cycl) above hbot_qvsubstep
    THIRD_ORDER_MIURA_WITH_SUBCYCLING_ABOVE = 32
    #: FFSL, with 2nd order MIURA with subcycling (miura_cycl) above hbot_qvsubstep
    FFSL_WITH_SUBCYCLING_ABOVE = 42
    #: hybrid FFSL and 3rd order MIURA, with 2nd order MIURA with subcycling (miura_cycl) above
    #: hbot_qvsubstep
    HYBRID_FFSL_WITH_SUBCYCLING_ABOVE = 52


@config_io.register_enum
class HorizontalAdvectionLimiter(Enum):
    """
    Limiter for horizontal tracer advection operator (originally itype_hlimit).
    """

    #: no horizontal limiter
    NO_LIMITER = 0
    #: monotonic flux limiter (FCT)
    MONOTONIC = 3
    #: positive definite horizontal limiter
    POSITIVE_DEFINITE = 4


@config_io.register_enum
class VerticalAdvectionType(Enum):
    """
    Vertical operator scheme for tracer advection (originally ivadv_tracer).
    """

    #: no vertical tracer advection
    NO_ADVECTION = 0
    #: 1st order upwind
    FIRST_ORDER_UPWIND = 1
    #: 3rd order PSM (parabolic spline method) for CFL>1
    THIRD_ORDER_PSM = 2
    #: 3rd order PPM
    THIRD_ORDER_PPM = 3


@config_io.register_enum
class VerticalAdvectionLimiter(Enum):
    """
    Limiter for vertical tracer advection operator (originally itype_vlimit).
    """

    #: no vertical limiter
    NO_LIMITER = 0
    #: semi-monotonic vertical limiter
    SEMI_MONOTONIC = 1
    #: monotonic vertical limiter
    MONOTONIC = 2
    #: positive definite vertical limiter
    POSITIVE_DEFINITE = 3


@dataclasses.dataclass(frozen=True)
class AdvectionConfig:
    """
    Contains necessary parameters to configure an tracer advection run.
    """

    horizontal_advection_type: HorizontalAdvectionType
    horizontal_advection_limiter: HorizontalAdvectionLimiter
    vertical_advection_type: VerticalAdvectionType
    vertical_advection_limiter: VerticalAdvectionLimiter

    def __post_init__(self) -> None:
        self._validate()

    def _validate(self) -> None:
        """Refuse the ICON scheme numbers that icon4py does not implement."""
        implemented = (
            (
                "ihadv_tracer",
                self.horizontal_advection_type,
                (
                    HorizontalAdvectionType.NO_ADVECTION,
                    HorizontalAdvectionType.FIRST_ORDER_UPWIND,
                    HorizontalAdvectionType.SECOND_ORDER_LINEAR_MIURA,
                ),
            ),
            (
                "itype_hlimit",
                self.horizontal_advection_limiter,
                (
                    HorizontalAdvectionLimiter.NO_LIMITER,
                    HorizontalAdvectionLimiter.POSITIVE_DEFINITE,
                ),
            ),
            (
                "ivadv_tracer",
                self.vertical_advection_type,
                (
                    VerticalAdvectionType.NO_ADVECTION,
                    VerticalAdvectionType.FIRST_ORDER_UPWIND,
                    VerticalAdvectionType.THIRD_ORDER_PPM,
                ),
            ),
            (
                "itype_vlimit",
                self.vertical_advection_limiter,
                (
                    VerticalAdvectionLimiter.NO_LIMITER,
                    VerticalAdvectionLimiter.SEMI_MONOTONIC,
                ),
            ),
        )
        for switch, member, supported in implemented:
            if member not in supported:
                raise NotImplementedError(
                    f"Option '{switch}={member.value}' ({member.name}) is not implemented in icon4py."
                )


class _TracerFields(NamedTuple):
    name: str
    now: fa.CellKField[ta.wpfloat]
    new: fa.CellKField[ta.wpfloat]
    grf_tend: fa.CellKField[ta.wpfloat] | None
    hfl: fa.EdgeKField[ta.wpfloat] | None
    vfl: fa.CellKHalfField[ta.wpfloat] | None


class Advection(component.Component, ABC):
    """
    Runs one three-dimensional tracer advection step for every active tracer.

    The tracers are optional leaves: a tracer is advected when it is given at the current
    time level (input) and the next one (output). The Marchuk order of the horizontal and
    vertical transport follows the parity of the step given in the input (`even_timestep`,
    from jstep_adv%marchuk_order in ICON), for all tracers.

    On a limited-area grid the boundary tendency `grf_tend_<q>` is required (input) for every
    active tracer, also for `NoAdvection`, which ignores it (ICON always provides it); `run`
    raises a ValueError otherwise.

    The optional output `ddt_qv_adv` is the tendency of qv due to advection,
    (qv_new - qv_now) / dtime (ICON opt_ddt_tracer_adv), written on the cells from NUDGING to
    LOCAL and left untouched elsewhere; it needs qv to be advected.

    The flux leaves `hfl_<q>` and `vfl_<q>` (output) are optional: without them a tracer's fluxes
    go to an internal buffer and are discarded. Leaves of tracers that are not advected are
    ignored. Every check runs before anything is computed.

    Missing tracer advection-specific features:
        -maximum tracer advection height: tracer-specific control over which levels are used for tracer_advection
    """

    _grid: icon_grid.IconGrid
    _exchange: decomposition.ExchangeRuntime
    _backend: gtx_typing.Backend | None

    class Input(state.State):
        qv: field.Field[qty.QvOnCellK] | None = None
        qc: field.Field[qty.QcOnCellK] | None = None
        qi: field.Field[qty.QiOnCellK] | None = None
        qr: field.Field[qty.QrOnCellK] | None = None
        qs: field.Field[qty.QsOnCellK] | None = None
        qg: field.Field[qty.QgOnCellK] | None = None
        airmass_now: field.Field[qty.AirMassOnCellK]
        airmass_new: field.Field[qty.AirMassOnCellK]
        grf_tend_qv: field.Field[qty.GrfTendencyOfQvOnCellK] | None = None
        grf_tend_qc: field.Field[qty.GrfTendencyOfQcOnCellK] | None = None
        grf_tend_qi: field.Field[qty.GrfTendencyOfQiOnCellK] | None = None
        grf_tend_qr: field.Field[qty.GrfTendencyOfQrOnCellK] | None = None
        grf_tend_qs: field.Field[qty.GrfTendencyOfQsOnCellK] | None = None
        grf_tend_qg: field.Field[qty.GrfTendencyOfQgOnCellK] | None = None
        vn_traj: field.Field[qty.VnOnEdgeK]
        mass_flx_me: field.Field[qty.HorizontalMassFluxOnEdgeK]
        mass_flx_ic: field.Field[qty.VerticalMassFluxOnCellKHalf]
        dtime: float
        #: parity of the step, True means vertical transport first, then horizontal (ICON
        #: lstep_even: MOD(jstep_adv%marchuk_order, 2) == 0); the caller counts the steps
        even_timestep: bool

    class Output(state.State):
        qv: field.Field[qty.QvOnCellK] | None = None
        qc: field.Field[qty.QcOnCellK] | None = None
        qi: field.Field[qty.QiOnCellK] | None = None
        qr: field.Field[qty.QrOnCellK] | None = None
        qs: field.Field[qty.QsOnCellK] | None = None
        qg: field.Field[qty.QgOnCellK] | None = None
        hfl_qv: field.Field[qty.HorizontalFluxOfQvOnEdgeK] | None = None
        hfl_qc: field.Field[qty.HorizontalFluxOfQcOnEdgeK] | None = None
        hfl_qi: field.Field[qty.HorizontalFluxOfQiOnEdgeK] | None = None
        hfl_qr: field.Field[qty.HorizontalFluxOfQrOnEdgeK] | None = None
        hfl_qs: field.Field[qty.HorizontalFluxOfQsOnEdgeK] | None = None
        hfl_qg: field.Field[qty.HorizontalFluxOfQgOnEdgeK] | None = None
        vfl_qv: field.Field[qty.VerticalFluxOfQvOnCellKHalf] | None = None
        vfl_qc: field.Field[qty.VerticalFluxOfQcOnCellKHalf] | None = None
        vfl_qi: field.Field[qty.VerticalFluxOfQiOnCellKHalf] | None = None
        vfl_qr: field.Field[qty.VerticalFluxOfQrOnCellKHalf] | None = None
        vfl_qs: field.Field[qty.VerticalFluxOfQsOnCellKHalf] | None = None
        vfl_qg: field.Field[qty.VerticalFluxOfQgOnCellKHalf] | None = None
        ddt_qv_adv: field.Field[qty.TendencyOfQvDueToAdvectionOnCellK] | None = None

    def run(self, input: Input, output: Output) -> Output:
        # every tracer is checked before anything runs
        tracers: list[_TracerFields] = []
        for name in states.TRACERS:
            tracer_now = getattr(input, name)
            if tracer_now is None:
                continue
            tracer_new = getattr(output, name)
            if tracer_new is None:
                raise ValueError(
                    f"Tracer '{name}' is given at the current time level but not at the next one."
                )
            grf_tend = getattr(input, f"grf_tend_{name}")
            if grf_tend is None and self._grid.limited_area:
                raise ValueError(
                    f"Tracer '{name}' needs its boundary tendency 'grf_tend_{name}' on a limited-area grid."
                )
            tracers.append(
                _TracerFields(
                    name=name,
                    now=tracer_now,
                    new=tracer_new,
                    grf_tend=grf_tend,
                    hfl=getattr(output, f"hfl_{name}"),
                    vfl=getattr(output, f"vfl_{name}"),
                )
            )
        if output.ddt_qv_adv is not None and input.qv is None:
            raise ValueError("The tendency 'ddt_qv_adv' needs the tracer 'qv' to be advected.")

        self._prepare(input)
        for tracer in tracers:
            self._advect(
                input,
                p_tracer_now=tracer.now,
                p_tracer_new=tracer.new,
                p_grf_tend_tracer=tracer.grf_tend,
                p_mflx_tracer_h=tracer.hfl,
                p_mflx_tracer_v=tracer.vfl,
            )
            if tracer.name == "qv" and output.ddt_qv_adv is not None:
                log.debug("running stencil compute_tendency - start")
                self._compute_tendency(
                    p_tracer_now=tracer.now,
                    p_tracer_new=tracer.new,
                    opt_ddt_tracer_adv=output.ddt_qv_adv,
                    p_dtime=ta.wpfloat(input.dtime),
                )
                log.debug("running stencil compute_tendency - end")
        self._finalize()
        return output

    def _prepare(self, input: Input) -> None:
        """Before the tracers: the halo exchange of the vertical mass flux."""
        log.debug("communication of prep_adv cell field: mass_flx_ic - start")
        self._exchange.exchange(
            dims.CellDim, input.mass_flx_ic, stream=decomposition.DEFAULT_STREAM
        )
        log.debug("communication of prep_adv cell field: mass_flx_ic - end")

    @abstractmethod
    def _advect(
        self,
        input: Input,
        *,
        p_tracer_now: fa.CellKField[ta.wpfloat],
        p_tracer_new: fa.CellKField[ta.wpfloat],
        p_grf_tend_tracer: fa.CellKField[ta.wpfloat] | None,
        p_mflx_tracer_h: fa.EdgeKField[ta.wpfloat] | None,
        p_mflx_tracer_v: fa.CellKHalfField[ta.wpfloat] | None,
    ) -> None:
        """
        Advect one tracer from `p_tracer_now` to `p_tracer_new`.

        The boundary tendency is given on limited-area grids, the fluxes are optional.
        """
        ...

    def _setup_compute_tendency(
        self, start_cell_nudging: gtx.int32, end_cell_local: gtx.int32
    ) -> None:
        self._compute_tendency = setup_program(
            backend=self._backend,
            program=compute_tendency,
            horizontal_sizes={
                "horizontal_start": start_cell_nudging,
                "horizontal_end": end_cell_local,
            },
            # all levels: ICON loops from iadv_slev(iqv), which is always 1
            vertical_sizes={
                "vertical_start": gtx.int32(0),
                "vertical_end": self._grid.num_levels,
            },
        )

    def _finalize(self) -> None:
        """After the tracers."""


class NoAdvection(Advection):
    """Disable three-dimensional tracer advection."""

    def __init__(
        self,
        grid: icon_grid.IconGrid,
        backend: gtx_typing.Backend | None,
        exchange: decomposition.ExchangeRuntime,
    ):
        log.debug("tracer_advection class init - start")

        # input arguments
        self._grid = grid
        self._backend = backend
        self._exchange = exchange

        # cell indices
        cell_domain = h_grid.domain(dims.CellDim)
        self._start_cell_nudging = self._grid.start_index(cell_domain(h_grid.Zone.NUDGING))
        self._end_cell_local = self._grid.end_index(cell_domain(h_grid.Zone.LOCAL))

        # stencils
        self._copy_field_on_cell_k = setup_program(
            backend=self._backend,
            program=generic_math_operations.copy_field_on_cell_k,
            horizontal_sizes={
                "horizontal_start": self._start_cell_nudging,
                "horizontal_end": self._end_cell_local,
            },
            vertical_sizes={
                "vertical_start": gtx.int32(0),
                "vertical_end": self._grid.num_levels,
            },
            offset_provider=self._grid.connectivities,
        )
        self._setup_compute_tendency(self._start_cell_nudging, self._end_cell_local)

    def _advect(
        self,
        input: Advection.Input,
        *,
        p_tracer_now: fa.CellKField[ta.wpfloat],
        p_tracer_new: fa.CellKField[ta.wpfloat],
        p_grf_tend_tracer: fa.CellKField[ta.wpfloat] | None,
        p_mflx_tracer_h: fa.EdgeKField[ta.wpfloat] | None,
        p_mflx_tracer_v: fa.CellKHalfField[ta.wpfloat] | None,
    ) -> None:
        log.debug("tracer_advection run - start")
        log.debug("running stencil copy_field_on_cell_k - start")
        self._copy_field_on_cell_k(
            field=p_tracer_now,
            output_field=p_tracer_new,
        )
        log.debug("running stencil copy_field_on_cell_k - end")

        log.debug("tracer_advection run - end")


class GodunovSplittingAdvection(Advection):
    """Implements three-dimensional tracer advection based on Godunov splitting."""

    def __init__(
        self,
        *,
        horizontal_advection: tracer_advection_horizontal.HorizontalAdvection,
        vertical_advection: tracer_advection_vertical.VerticalAdvection,
        grid: icon_grid.IconGrid,
        metric_state: tracer_advection_states.AdvectionMetricState,
        backend: gtx_typing.Backend | None,
        exchange: decomposition.ExchangeRuntime,
    ):
        log.debug("tracer_advection class init - start")

        # input arguments
        self._horizontal_advection = horizontal_advection
        self._vertical_advection = vertical_advection
        self._grid = grid
        self._metric_state = metric_state
        self._backend = backend
        self._exchange = exchange

        # density fields
        #: intermediate density times cell thickness, includes either the horizontal or vertical advective density increment [kg/m^2]
        self._rhodz_ast2 = data_alloc.zero_field(
            self._grid,
            dims.CellDim,
            dims.KDim,
            allocator=model_backends.get_allocator(self._backend),
        )
        #: flux buffers for the tracers without flux leaves in the output
        self._scratch_hfl = data_alloc.zero_field(
            self._grid,
            dims.EdgeDim,
            dims.KDim,
            allocator=model_backends.get_allocator(self._backend),
        )
        self._scratch_vfl = data_alloc.zero_field(
            self._grid,
            dims.CellDim,
            dims.KHalfDim,
            allocator=model_backends.get_allocator(self._backend),
        )
        self._determine_local_domains()
        # stencils
        self._apply_density_increment = setup_program(
            backend=self._backend,
            program=apply_density_increment,
            constant_args={
                "deepatmo_divzl": self._metric_state.deepatmo_divzl,
                "deepatmo_divzu": self._metric_state.deepatmo_divzu,
            },
            horizontal_sizes={
                "horizontal_end": self._end_cell_end,
            },
            vertical_sizes={
                "vertical_start": gtx.int32(0),
                "vertical_end": gtx.int32(self._grid.num_levels),
            },
            offset_provider=self._grid.connectivities,
        )
        self._apply_interpolated_tracer_time_tendency = setup_program(
            backend=self._backend,
            program=apply_interpolated_tracer_time_tendency,
            horizontal_sizes={
                "horizontal_start": self._start_cell_lateral_boundary,
                "horizontal_end": self._end_cell_lateral_boundary_level_4,
            },
            vertical_sizes={
                "vertical_start": gtx.int32(0),
                "vertical_end": gtx.int32(self._grid.num_levels),
            },
        )
        self._setup_compute_tendency(self._start_cell_nudging, self._end_cell_local)

        log.debug("tracer_advection class init - end")

    def _determine_local_domains(self) -> None:
        # cell indices
        cell_domain = h_grid.domain(dims.CellDim)
        self._start_cell_lateral_boundary = self._grid.start_index(
            cell_domain(h_grid.Zone.LATERAL_BOUNDARY)
        )
        self._start_cell_lateral_boundary_level_2 = self._grid.start_index(
            cell_domain(h_grid.Zone.LATERAL_BOUNDARY_LEVEL_2)
        )
        self._start_cell_lateral_boundary_level_3 = self._grid.start_index(
            cell_domain(h_grid.Zone.LATERAL_BOUNDARY_LEVEL_3)
        )
        self._end_cell_lateral_boundary_level_4 = self._grid.end_index(
            cell_domain(h_grid.Zone.LATERAL_BOUNDARY_LEVEL_4)
        )
        self._end_cell_end = self._grid.end_index(cell_domain(h_grid.Zone.END))
        self._start_cell_nudging = self._grid.start_index(cell_domain(h_grid.Zone.NUDGING))
        self._end_cell_local = self._grid.end_index(cell_domain(h_grid.Zone.LOCAL))

    def _advect(
        self,
        input: Advection.Input,
        *,
        p_tracer_now: fa.CellKField[ta.wpfloat],
        p_tracer_new: fa.CellKField[ta.wpfloat],
        p_grf_tend_tracer: fa.CellKField[ta.wpfloat] | None,
        p_mflx_tracer_h: fa.EdgeKField[ta.wpfloat] | None,
        p_mflx_tracer_v: fa.CellKHalfField[ta.wpfloat] | None,
    ) -> None:
        log.debug("tracer_advection run - start")
        if p_mflx_tracer_h is None:
            p_mflx_tracer_h = self._scratch_hfl
        if p_mflx_tracer_v is None:
            p_mflx_tracer_v = self._scratch_vfl
        dtime = ta.wpfloat(input.dtime)
        even_timestep = input.even_timestep

        # reintegrate density for conservation of mass
        rhodz_in, horizontal_start = (
            (input.airmass_now, self._start_cell_lateral_boundary_level_2)
            if even_timestep
            else (input.airmass_new, self._start_cell_lateral_boundary_level_3)
        )

        log.debug("running stencil apply_density_increment - start")
        self._apply_density_increment(
            rhodz_in=rhodz_in,
            p_mflx_contra_v=input.mass_flx_ic,
            rhodz_out=self._rhodz_ast2,
            p_dtime=dtime,
            even_timestep=even_timestep,
            horizontal_start=horizontal_start,
        )
        log.debug("running stencil apply_density_increment - end")

        # Godunov splitting
        if even_timestep:
            # vertical transport
            self._vertical_advection.run(
                mass_flx_ic=input.mass_flx_ic,
                p_tracer_now=p_tracer_now,
                p_tracer_new=p_tracer_new,
                rhodz_now=input.airmass_now,
                rhodz_new=self._rhodz_ast2,
                p_mflx_tracer_v=p_mflx_tracer_v,
                dtime=dtime,
                even_timestep=even_timestep,
            )

            # horizontal transport
            self._horizontal_advection.run(
                vn_traj=input.vn_traj,
                mass_flx_me=input.mass_flx_me,
                p_tracer_now=p_tracer_new,
                p_tracer_new=p_tracer_new,
                rhodz_now=self._rhodz_ast2,
                rhodz_new=input.airmass_new,
                p_mflx_tracer_h=p_mflx_tracer_h,
                dtime=dtime,
            )

        else:
            # horizontal transport
            self._horizontal_advection.run(
                vn_traj=input.vn_traj,
                mass_flx_me=input.mass_flx_me,
                p_tracer_now=p_tracer_now,
                p_tracer_new=p_tracer_new,
                rhodz_now=input.airmass_now,
                rhodz_new=self._rhodz_ast2,
                p_mflx_tracer_h=p_mflx_tracer_h,
                dtime=dtime,
            )

            # vertical transport
            self._vertical_advection.run(
                mass_flx_ic=input.mass_flx_ic,
                p_tracer_now=p_tracer_new,
                p_tracer_new=p_tracer_new,
                rhodz_now=self._rhodz_ast2,
                rhodz_new=input.airmass_new,
                p_mflx_tracer_v=p_mflx_tracer_v,
                dtime=dtime,
                even_timestep=even_timestep,
            )

        # update lateral boundaries with interpolated time tendencies
        if self._grid.limited_area:
            assert p_grf_tend_tracer is not None  # checked in run
            log.debug("running stencil apply_interpolated_tracer_time_tendency - start")
            self._apply_interpolated_tracer_time_tendency(
                p_tracer_now=p_tracer_now,
                p_grf_tend_tracer=p_grf_tend_tracer,
                p_tracer_new=p_tracer_new,
                p_dtime=dtime,
            )
            log.debug("running stencil apply_interpolated_tracer_time_tendency - end")

        # exchange updated tracer values, originally happens only if iforcing /= inwp
        log.debug("communication of tracer tracer_advection field: p_tracer_new - start")
        self._exchange.exchange(
            dims.CellDim,
            p_tracer_new,
            stream=decomposition.DEFAULT_STREAM,
        )
        log.debug("communication of tracer tracer_advection field: p_tracer_new - end")

        log.debug("tracer_advection run - end")


def convert_config_to_horizontal_vertical_advection(  # noqa: PLR0912 [too-many-branches]
    *,
    config: AdvectionConfig,
    grid: icon_grid.IconGrid,
    interpolation_state: tracer_advection_states.AdvectionInterpolationState,
    least_squares_state: tracer_advection_states.AdvectionLeastSquaresState,
    metric_state: tracer_advection_states.AdvectionMetricState,
    edge_params: grid_states.EdgeParams,
    cell_params: grid_states.CellParams,
    backend: gtx_typing.Backend | None,
    exchange: decomposition.ExchangeRuntime,
) -> tuple[
    tracer_advection_horizontal.HorizontalAdvection, tracer_advection_vertical.VerticalAdvection
]:
    assert exchange is not None, "Exchange runtime must not be None."
    horizontal_limiter: tracer_advection_horizontal.HorizontalFluxLimiter | None
    match config.horizontal_advection_limiter:
        case HorizontalAdvectionLimiter.NO_LIMITER:
            horizontal_limiter = tracer_advection_horizontal.NoLimiter()
        case HorizontalAdvectionLimiter.POSITIVE_DEFINITE:
            horizontal_limiter = tracer_advection_horizontal.PositiveDefinite(
                grid=grid,
                interpolation_state=interpolation_state,
                backend=backend,
                exchange=exchange,
            )
        case _:
            raise NotImplementedError("Unknown horizontal tracer advection limiter.")

    horizontal_advection: tracer_advection_horizontal.HorizontalAdvection
    match config.horizontal_advection_type:
        case HorizontalAdvectionType.NO_ADVECTION:
            horizontal_advection = tracer_advection_horizontal.NoAdvection(
                grid=grid, backend=backend
            )
        case HorizontalAdvectionType.FIRST_ORDER_UPWIND:
            horizontal_advection = tracer_advection_horizontal.FirstOrderUpwind(
                grid=grid,
                interpolation_state=interpolation_state,
                metric_state=metric_state,
                backend=backend,
            )
        case HorizontalAdvectionType.SECOND_ORDER_LINEAR_MIURA:
            tracer_flux = tracer_advection_horizontal.SecondOrderMiura(
                grid=grid,
                least_squares_state=least_squares_state,
                horizontal_limiter=horizontal_limiter,
                backend=backend,
            )
            horizontal_advection = tracer_advection_horizontal.SemiLagrangian(
                tracer_flux=tracer_flux,
                grid=grid,
                interpolation_state=interpolation_state,
                metric_state=metric_state,
                edge_params=edge_params,
                cell_params=cell_params,
                backend=backend,
            )
        case _:
            raise NotImplementedError("Unknown horizontal tracer_advection type.")

    vertical_limiter: tracer_advection_vertical.VerticalLimiter
    match config.vertical_advection_limiter:
        case VerticalAdvectionLimiter.NO_LIMITER:
            vertical_limiter = tracer_advection_vertical.NoLimiter(grid=grid, backend=backend)
        case VerticalAdvectionLimiter.SEMI_MONOTONIC:
            vertical_limiter = tracer_advection_vertical.SemiMonotonicLimiter(
                grid=grid, backend=backend
            )
        case _:
            raise NotImplementedError("Unknown vertical tracer_advection limiter.")

    vertical_advection: tracer_advection_vertical.VerticalAdvection
    match config.vertical_advection_type:
        case VerticalAdvectionType.NO_ADVECTION:
            vertical_advection = tracer_advection_vertical.NoAdvection(grid=grid, backend=backend)
        case VerticalAdvectionType.FIRST_ORDER_UPWIND:
            boundary_conditions = tracer_advection_vertical.NoFluxCondition(
                grid=grid, backend=backend
            )
            vertical_advection = tracer_advection_vertical.FirstOrderUpwind(
                boundary_conditions=boundary_conditions,
                grid=grid,
                metric_state=metric_state,
                backend=backend,
            )
        case VerticalAdvectionType.THIRD_ORDER_PPM:
            boundary_conditions = tracer_advection_vertical.NoFluxCondition(
                grid=grid, backend=backend
            )
            vertical_advection = tracer_advection_vertical.PiecewiseParabolicMethod(
                boundary_conditions=boundary_conditions,
                vertical_limiter=vertical_limiter,
                grid=grid,
                metric_state=metric_state,
                backend=backend,
            )
        case _:
            raise NotImplementedError("Unknown vertical tracer advection type.")

    return horizontal_advection, vertical_advection


def convert_config_to_advection(
    *,
    config: AdvectionConfig,
    grid: icon_grid.IconGrid,
    interpolation_state: tracer_advection_states.AdvectionInterpolationState,
    least_squares_state: tracer_advection_states.AdvectionLeastSquaresState,
    metric_state: tracer_advection_states.AdvectionMetricState,
    edge_params: grid_states.EdgeParams,
    cell_params: grid_states.CellParams,
    backend: gtx_typing.Backend | None,
    exchange: decomposition.ExchangeRuntime,
) -> Advection:
    if (
        config.horizontal_advection_type == HorizontalAdvectionType.NO_ADVECTION
        and config.vertical_advection_type == VerticalAdvectionType.NO_ADVECTION
    ):
        # tracer advection is disabled for all tracers
        return NoAdvection(grid=grid, backend=backend, exchange=exchange)

    horizontal_advection, vertical_advection = convert_config_to_horizontal_vertical_advection(
        config=config,
        grid=grid,
        interpolation_state=interpolation_state,
        least_squares_state=least_squares_state,
        metric_state=metric_state,
        edge_params=edge_params,
        cell_params=cell_params,
        backend=backend,
        exchange=exchange,
    )

    advection = GodunovSplittingAdvection(
        horizontal_advection=horizontal_advection,
        vertical_advection=vertical_advection,
        grid=grid,
        metric_state=metric_state,
        backend=backend,
        exchange=exchange,
    )

    return advection
