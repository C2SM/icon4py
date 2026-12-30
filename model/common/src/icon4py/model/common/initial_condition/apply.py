# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import TYPE_CHECKING

from icon4py.model.common import model_backends, model_options, states
from icon4py.model.common.initial_condition import from_file as from_file_ic
from icon4py.model.common.initial_condition.analytical import (
    convective_boundary as cb_ic,
    gauss3d as gauss_ic,
    jablonowski_williamson as jw_ic,
    linear_horizontal_tracer_advection as lin_hor_adv_ic,
    linear_vertical_tracer_advection as lin_ver_adv_ic,
    weisman_klemp as wk_ic,
)
from icon4py.model.common.initial_condition.config import ConfigContext
from icon4py.model.common.math.stencils import generic_math_operations as gt4py_math_op
from icon4py.model.common.metrics import metrics_attributes


if TYPE_CHECKING:
    from icon4py.model.common.decomposition import definitions as decomposition_defs
    from icon4py.model.common.grid import icon as icon_grid
    from icon4py.model.common.old_states import static_fields


def apply(  # noqa: PLR0912 [too-many-branches]
    *,
    config: ConfigContext,
    grid: icon_grid.IconGrid,
    static_fields: static_fields.StaticFieldFactories,
    prognostic_state_now: states.PrognosticState,
    tracer_state_now: states.TracerState,
    dycore_diagnostics: states.DycoreDiagnostics | None,
    tracer_prep_adv_state: states.PrepAdvection | None,
    backend: model_backends.BackendLike,
    exchange: decomposition_defs.ExchangeRuntime,
    global_reductions: decomposition_defs.Reductions,
    decomposition_info: decomposition_defs.DecompositionInfo,
) -> None:
    """
    Fill the prognostic and tracer states by dispatching on the type of ``config``.

    The perturbed exner function of the dycore is initialized too, when its diagnostic
    state is given: diagnosed from the initial state, or, when restarting, read from the
    serialized data together with the advective tendencies of the previous time step.
    """
    allocator = model_backends.get_allocator(backend)

    match config.initial_condition:
        case jw_ic.JablonowskiWilliamsonConfig():
            jw_ic.jablonowski_williamson(
                config=config,
                grid=grid,
                static_fields=static_fields,
                prognostic_state_now=prognostic_state_now,
                tracer_state_now=tracer_state_now,
                backend=backend,
                exchange=exchange,
                global_reductions=global_reductions,
            )
        case gauss_ic.Gauss3DConfig():
            gauss_ic.gauss3d(
                config=config,
                grid=grid,
                static_fields=static_fields,
                prognostic_state_now=prognostic_state_now,
                allocator=allocator,
                exchange=exchange,
            )
        case wk_ic.WeismanKlempConfig():
            wk_ic.weisman_klemp(
                config=config,
                grid=grid,
                static_fields=static_fields,
                prognostic_state_now=prognostic_state_now,
                tracer_state_now=tracer_state_now,
                allocator=allocator,
                exchange=exchange,
            )
        case cb_ic.ConvectiveBoundaryConfig():
            cb_ic.convective_boundary(
                config=config,
                grid=grid,
                static_fields=static_fields,
                prognostic_state_now=prognostic_state_now,
                tracer_state_now=tracer_state_now,
                allocator=allocator,
                exchange=exchange,
                decomposition_info=decomposition_info,
            )
        case lin_hor_adv_ic.LinearHorizontalAdvectionConfig():
            if tracer_prep_adv_state is None:
                raise ValueError(
                    "'tracer_prep_adv_state' must not be None for 'linear_horizontal_advection' initial conditions."
                )
            lin_hor_adv_ic.linear_horizontal_advection(
                config=config,
                grid=grid,
                static_fields=static_fields,
                prognostic_state_now=prognostic_state_now,
                tracer_state_now=tracer_state_now,
                tracer_prep_adv_state=tracer_prep_adv_state,
            )
        case lin_ver_adv_ic.LinearVerticalAdvectionConfig():
            if tracer_prep_adv_state is None:
                raise ValueError(
                    "'tracer_prep_adv_state' must not be None for 'linear_vertical_advection' initial conditions."
                )
            lin_ver_adv_ic.linear_vertical_advection(
                config=config,
                metrics=static_fields.metrics,
                prognostic_state_now=prognostic_state_now,
                tracer_state_now=tracer_state_now,
                tracer_prep_adv_state=tracer_prep_adv_state,
            )
        case from_file_ic.FromFileConfig():
            if config.is_restart:
                if dycore_diagnostics is None:
                    raise ValueError(
                        "restarting needs the diagnostic state of the dycore to initialize."
                    )
                from_file_ic.read_restart_from_file(
                    config=config,
                    grid=grid,
                    prognostic_state_now=prognostic_state_now,
                    dycore_diagnostics=dycore_diagnostics,
                    allocator=allocator,
                    exchange=exchange,
                    decomposition_info=decomposition_info,
                )
                return
            from_file_ic.read_initial_condition_from_file(
                config=config,
                grid=grid,
                prognostic_state_now=prognostic_state_now,
                tracer_state_now=tracer_state_now,
                allocator=allocator,
                exchange=exchange,
                decomposition_info=decomposition_info,
            )
        case _:
            raise TypeError(
                f"Unknown initial conditions config type: {type(config.initial_condition)!r}"
            )

    if dycore_diagnostics is not None:
        # exner_pr, diagnosed from the initial state (compute_exner_pert in mo_nh_stepping.f90)
        model_options.bind_backend(gt4py_math_op.compute_difference_on_cell_k, backend)(
            field_a=prognostic_state_now.exner,
            field_b=static_fields.metrics.get(metrics_attributes.EXNER_REF_MC),
            output_field=dycore_diagnostics.perturbed_exner_at_cells_on_model_levels,
            horizontal_start=0,
            horizontal_end=grid.num_cells,
            vertical_start=0,
            vertical_end=grid.num_levels,
            offset_provider={},
        )
