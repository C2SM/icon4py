# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""Integration test of the tmx wind diffusion component.

Constructs the component from the serialized ICON state (exp.exclaim_ape_aesPhys), with the
diagnostics taken from the tmx-diagnostics-exit savepoint, and verifies one call of `run`
against the tmx-hor-wind-exit, tmx-vert-wind-exit and tmx-exit savepoints.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import pytest

from icon4py.model.atmosphere.subgrid_scale_physics.tmx import tmx_states, wind_diffusion
from icon4py.model.common import model_backends, state, type_alias as ta
from icon4py.model.common.decomposition import definitions as decomposition
from icon4py.model.testing import definitions

from ..fixtures import *  # noqa: F403
from .utils import (
    assert_field_close,
    construct_input_state,
    construct_interpolation_state,
    construct_metric_state,
    construct_surface_flux_state,
)


if TYPE_CHECKING:
    import gt4py.next.typing as gtx_typing

    from icon4py.model.common.grid import icon as icon_grid_
    from icon4py.model.testing import serialbox as sb


@pytest.mark.datatest
@pytest.mark.single_precision_ready
@pytest.mark.parametrize(
    "experiment_description, date",
    [
        (definitions.Experiments.EXCLAIM_APE_AES, date)
        for date in definitions.Experiments.EXCLAIM_APE_AES.dates[1:]
    ],
)
def test_tmx_run_wind_diffusion_single_step(
    *,
    data_provider: sb.IconSerialDataProvider,
    grid_savepoint: sb.IconGridSavepoint,
    metrics_savepoint: sb.MetricSavepoint,
    interpolation_savepoint: sb.InterpolationSavepoint,
    icon_grid: icon_grid_.IconGrid,
    backend: gtx_typing.Backend | None,
    date: str,
    experiment: definitions.Experiment,
) -> None:
    allocator = model_backends.get_allocator(backend)
    diagnostics_savepoint = data_provider.from_savepoint_tmx_diagnostics_exit(date=date)
    hor_wind_savepoint = data_provider.from_savepoint_tmx_hor_wind_exit(date=date)
    vert_wind_savepoint = data_provider.from_savepoint_tmx_vert_wind_exit(date=date)

    component = wind_diffusion.WindDiffusion(
        grid=icon_grid,
        metric_state=construct_metric_state(
            metrics_savepoint=metrics_savepoint,
            init_savepoint=data_provider.from_savepoint_tmx_init(),
            allocator=allocator,
        ),
        interpolation_state=construct_interpolation_state(interpolation_savepoint),
        edge_params=grid_savepoint.construct_edge_geometry(),
        backend=backend,
        exchange=decomposition.SingleNodeExchange(),
    )
    diagnostic_state = dataclasses.replace(
        state.allocate(tmx_states.TmxDiagnosticState, icon_grid, allocator),
        **{
            name: getattr(diagnostics_savepoint, name)()
            for name in (
                "vn",
                "u_vert",
                "v_vert",
                "w_vert",
                "w_ie",
                "rho_ic",
                "div_c",
                "km_c",
                "km_ic",
                "km_iv",
                "km_ie",
            )
        },
    )
    tendency_state = state.allocate(tmx_states.TmxTendencyState, icon_grid, allocator)
    new_state = state.allocate(tmx_states.TmxNewState, icon_grid, allocator)
    tmx_entry_savepoint = data_provider.from_savepoint_tmx_entry(date=date)

    component.run(
        input_state=construct_input_state(tmx_entry_savepoint),
        surface_flux_state=construct_surface_flux_state(
            data_provider.from_savepoint_tmx_surface_fluxes(date=date),
            tmx_entry_savepoint,
            allocator=allocator,
        ),
        diagnostic_state=diagnostic_state,
        tendency_state=tendency_state,
        new_state=new_state,
        # ICON runs tmx with the model time step (`init_tmx`), `dt_vdf` only sets how
        # often tmx is computed
        dtime=ta.wpfloat(experiment.config.driver.dtime.total_seconds()),
    )

    # (computed, reference, atol, rtol), chosen as described in `assert_tmx_exit_fields`
    fields = {
        # measured atol=3.1e-17, rtol=3.9e-4
        "tend_ua": (tendency_state.tend_u, hor_wind_savepoint.tend_ua(), 4.0e-17, 0.0),
        # measured atol=2.6e-17, rtol=1.5
        "tend_va": (tendency_state.tend_v, hor_wind_savepoint.tend_va(), 3.0e-17, 0.0),
        # measured atol=1.4e-14, rtol=6.2e-16
        "ua_new": (new_state.u, hor_wind_savepoint.ua_new(), 0.0, 7.0e-16),
        # measured atol=7.7e-15, rtol=3.1e-9
        "va_new": (new_state.v, hor_wind_savepoint.va_new(), 9.0e-15, 0.0),
        # measured atol=7.4e-19, rtol=4.3e-5
        "tend_wa": (tendency_state.tend_w, vert_wind_savepoint.tend_wa(), 9.0e-19, 0.0),
        # measured atol=2.2e-16, rtol=1.1e-11
        "wa_new": (new_state.w, vert_wind_savepoint.wa_new(), 0.0, 2.0e-11),
    }
    # single precision, chosen as described in `assert_field_close`
    single_precision_atol = {
        "tend_ua": 5.0e-8,
        "tend_va": 3.0e-8,
        "va_new": 8.0e-6,
        "tend_wa": 2.0e-9,
        "wa_new": 4.0e-7,
    }
    for name, (computed, reference, atol, rtol) in fields.items():
        assert_field_close(
            computed.asnumpy(),
            reference.asnumpy(),
            name=name,
            atol=atol,
            rtol=rtol,
            single_precision_atol=single_precision_atol.get(name, 0.0),
        )
