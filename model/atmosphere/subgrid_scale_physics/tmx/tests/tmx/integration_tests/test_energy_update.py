# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""Integration test of the tmx energy update component.

Constructs the component from the serialized ICON state (exp.exclaim_ape_aesPhys), with the
diagnostics taken from the tmx-diagnostics-exit savepoint and the diffused state from the
tmx-hydro-exit, tmx-temperature-exit and tmx-hor-wind-exit savepoints, and verifies one call
of `run` against the tmx-exit savepoint.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import numpy as np
import pytest

from icon4py.model.atmosphere.subgrid_scale_physics.tmx import energy_update, tmx_states
from icon4py.model.common import model_backends, state, type_alias as ta
from icon4py.model.common.decomposition import definitions as decomposition
from icon4py.model.testing import definitions

from ..fixtures import *  # noqa: F403
from .utils import (
    assert_field_close,
    construct_input_state,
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
def test_tmx_run_energy_update_single_step(
    *,
    data_provider: sb.IconSerialDataProvider,
    metrics_savepoint: sb.MetricSavepoint,
    icon_grid: icon_grid_.IconGrid,
    backend: gtx_typing.Backend | None,
    date: str,
    experiment: definitions.Experiment,
) -> None:
    tmx_config = experiment.config.tmx
    assert tmx_config is not None
    allocator = model_backends.get_allocator(backend)
    diagnostics_savepoint = data_provider.from_savepoint_tmx_diagnostics_exit(date=date)
    hydro_savepoint = data_provider.from_savepoint_tmx_hydro_exit(date=date)
    temperature_savepoint = data_provider.from_savepoint_tmx_temperature_exit(date=date)
    hor_wind_savepoint = data_provider.from_savepoint_tmx_hor_wind_exit(date=date)
    exit_savepoint = data_provider.from_savepoint_tmx_exit(date=date)
    tmx_entry_savepoint = data_provider.from_savepoint_tmx_entry(date=date)

    component = energy_update.EnergyUpdate(
        grid=icon_grid,
        metric_state=construct_metric_state(
            metrics_savepoint=metrics_savepoint,
            init_savepoint=data_provider.from_savepoint_tmx_init(),
            allocator=allocator,
        ),
        backend=backend,
        exchange=decomposition.SingleNodeExchange(),
        dissipation_factor=tmx_config.dissipation_factor,
        turb_prandtl=tmx_config.turb_prandtl,
        use_km_const=tmx_config.use_km_const,
        km_const=tmx_config.km_const,
    )
    diagnostic_state = dataclasses.replace(
        state.allocate(tmx_states.TmxDiagnosticState, icon_grid, allocator),
        cv_air=tmx_entry_savepoint.cvair(),
        km_ic=diagnostics_savepoint.km_ic(),
        kh_ic=diagnostics_savepoint.kh_ic(),
    )
    tendency_state = state.allocate(tmx_states.TmxTendencyState, icon_grid, allocator)
    new_state = dataclasses.replace(
        state.allocate(tmx_states.TmxNewState, icon_grid, allocator),
        qv=hydro_savepoint.qv_new(),
        qc=hydro_savepoint.qc_new(),
        qi=hydro_savepoint.qi_new(),
        u=hor_wind_savepoint.ua_new(),
        v=hor_wind_savepoint.va_new(),
    )

    component.run(
        input_state=construct_input_state(tmx_entry_savepoint),
        surface_flux_state=construct_surface_flux_state(
            data_provider.from_savepoint_tmx_surface_fluxes(date=date),
            tmx_entry_savepoint,
            allocator=allocator,
        ),
        heat_diffusion_tendency=temperature_savepoint.tend_ta(),
        diagnostic_state=diagnostic_state,
        tendency_state=tendency_state,
        new_state=new_state,
        # ICON runs tmx with the model time step (`init_tmx`), `dt_vdf` only sets how
        # often tmx is called
        dtime=ta.wpfloat(experiment.config.driver.dtime.total_seconds()),
    )

    # the lowest level of km and kh is the surface exchange coefficient, which tmx only writes
    # with `use_km_const`; see the TODO in `assert_tmx_exit_fields`
    exchange_coefficient_levels = slice(
        None, None if tmx_config.use_km_const else icon_grid.num_levels - 1
    )
    # (computed, reference, atol, rtol), chosen as described in `assert_tmx_exit_fields`
    fields = {
        # measured atol=5.2e-19, rtol=2.6e-5
        "tend_ta": (tendency_state.tend_temperature, exit_savepoint.tend_ta(), 6.0e-19, 0.0),
        # measured atol=1.5e-13, rtol=3.0e-4
        "heating": (diagnostic_state.heating, exit_savepoint.heating(), 2.0e-13, 0.0),
        # measured atol=1.5e-13, rtol=3.0e-4
        "dissip_ke": (diagnostic_state.dissip_ke, exit_savepoint.dissip_ke(), 2.0e-13, 0.0),
        # measured atol=1.4e-6, rtol=5.0e-16
        "cptgzvi": (diagnostic_state.cptgz_vi, exit_savepoint.cptgzvi(), 0.0, 6.0e-16),
        # measured atol=7.5e-13, rtol=3.4e-9
        "dissip_ke_vi": (
            diagnostic_state.dissip_ke_vi,
            exit_savepoint.dissip_ke_vi(),
            9.0e-13,
            0.0,
        ),
        # measured atol=1.2e-6, rtol=6.4e-16
        "int_energy_vi": (
            diagnostic_state.int_energy_vi,
            exit_savepoint.int_energy_vi(),
            0.0,
            8.0e-16,
        ),
        # measured atol=4.8e-9, rtol=5.7e-11
        "tend_int_energy_vi": (
            diagnostic_state.tend_int_energy_vi,
            exit_savepoint.tend_int_energy_vi(),
            0.0,
            7.0e-11,
        ),
    }
    # single precision, chosen as described in `assert_field_close`;
    # `tend_int_energy_vi` is the difference of two column sums of about 1e9 J/m^2
    single_precision_atol = {
        "tend_ta": 2.0e-9,
        "heating": 5.0e-4,
        "dissip_ke": 5.0e-4,
        "dissip_ke_vi": 2.0e-3,
        "tend_int_energy_vi": 5.0,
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
    # copies of the serialized km_ic and kh_ic: exact on every backend
    for name, computed, reference in (
        ("km", diagnostic_state.km, exit_savepoint.km()),
        ("kh", diagnostic_state.kh, exit_savepoint.kh()),
    ):
        np.testing.assert_array_equal(
            computed.asnumpy()[:, exchange_coefficient_levels],
            reference.asnumpy()[:, exchange_coefficient_levels],
            err_msg=name,
        )
