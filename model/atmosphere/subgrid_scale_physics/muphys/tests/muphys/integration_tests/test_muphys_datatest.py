# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
from __future__ import annotations

import datetime
from typing import TYPE_CHECKING

import numpy as np
import pytest

from icon4py.model.atmosphere.subgrid_scale_physics.muphys import (
    component as muphys_component,
    config as muphys_config,
)
from icon4py.model.common import dimension as dims, model_backends, quantities as qty, state
from icon4py.model.common.grid import horizontal as h_grid
from icon4py.model.common.old_states.data import QC, QG, QI, QR, QS, QV
from icon4py.model.testing import definitions, test_utils

from ..fixtures import *  # noqa: F403


if TYPE_CHECKING:
    import gt4py.next.typing as gtx_typing

    from icon4py.model.common.grid import icon as icon_grid_types
    from icon4py.model.testing import serialbox as sb


# Validation of the muphys granule against Fortran ICON: the aes-graupel-init/exit
# savepoints are written around the mig block in aes_phy_main (cloud_mig =
# satad + graupel + satad), which is exactly the composition Muphys runs.
# Inputs are captured after ICON's dyn2phy negative-tracer clipping, so the
# granule sees identical state.
#
# ICON only computes the scheme on levels jks_cloudy..nlev (zmaxcloudy cutoff)
# while the granule runs the full column, hence the comparisons are restricted
# to the cloudy levels and the levels above are separately checked to produce
# (near-)zero tendencies.
#
# The granule runs with the AES graupel scheme, the port of the ICON
# formulation (mo_aes_graupel.f90) that generates the reference data, so
# near-roundoff agreement is expected. Remaining known deviations:
#   - Fortran clamps tendencies to full depletion (MAX(-q/dt), mo_cloud_mig.f90)
#     while the granule reports raw (new-old)/dt; differs only where the scheme
#     drives a species below zero.
#   - Fortran cvd is computed as cpd - rd (1 ULP off the icon4py literal 717.60);
#     likewise tfrz_hom/tfrz_het2 are computed as tmelt-37/tmelt-25 (1 ULP below
#     the icon4py literals 236.15/248.15) — both only matter at exact thresholds.
#   - Fortran ice_sticking carries a cia tuning factor (cloud_mig_nml, default
#     1.0 and not set in the experiment, hence a no-op here).
@pytest.mark.uses_concat_where
@pytest.mark.datatest
@pytest.mark.single_precision_ready
@pytest.mark.level("integration")
@pytest.mark.parametrize(
    "experiment_description",
    [definitions.Experiments.EXCLAIM_APE_AES],
    ids=lambda experiment: experiment.name,
)
@pytest.mark.parametrize("date", definitions.Experiments.EXCLAIM_APE_AES.dates)
def test_muphys_granule(
    date: str,
    *,
    experiment: definitions.Experiment,
    data_provider: sb.IconSerialDataProvider,
    icon_grid: icon_grid_types.IconGrid,
    backend: gtx_typing.Backend,
) -> None:
    init_savepoint = data_provider.from_savepoint_muphys_init(date=date)
    exit_savepoint = data_provider.from_savepoint_muphys_exit(date=date)

    dtime = experiment.config.driver.dtime.total_seconds()
    # numpy index of the first level ICON computes the scheme on (Fortran jks_cloudy is 1-based)
    jks = init_savepoint.jks_cloudy() - 1
    # Measured max deviations against ICON (gtfn_cpu): tracers 1.9e-16, temperature
    # 2.8e-13. The tolerances leave ~500x / ~350x headroom for other backends.
    tracer_atol = 1e-13 if test_utils.wp_is_dp else 8e-7
    temperature_atol = 1e-10 if test_utils.wp_is_dp else 0.004

    # tendencies are (state difference)/dt, so their tolerances scale with 1/dt
    tracer_tend_atol = tracer_atol / dtime
    temperature_tend_atol = temperature_atol / dtime if test_utils.wp_is_dp else 1e-7

    muphys_configuration = muphys_config.MuphysConfig()
    allocator = model_backends.get_allocator(backend)
    dz = init_savepoint.dz()
    input = muphys_component.Muphys.Input(
        te=init_savepoint.temperature(),
        p=init_savepoint.pressure(),
        rho=init_savepoint.rho(),
        qv=init_savepoint.qv(),
        qc=init_savepoint.qc(),
        qi=init_savepoint.qi(),
        qr=init_savepoint.qr(),
        qs=init_savepoint.qs(),
        qg=init_savepoint.qg(),
    )
    input_before = state.copy(
        input, state.allocate(muphys_component.Muphys.Input, icon_grid, allocator)
    )
    component = muphys_component.Muphys(
        grid=icon_grid,
        dtime=datetime.timedelta(seconds=dtime),
        qnc=muphys_configuration.qnc,
        dz=dz,
        backend_like=backend,
    )
    output = component.run(
        input, state.allocate(muphys_component.Muphys.Output, icon_grid, allocator)
    )
    # run reads its input only
    for name, field in state.fields(input).items():
        np.testing.assert_array_equal(
            field.asnumpy(), getattr(input_before, name).asnumpy(), err_msg=name
        )

    cell_domain = h_grid.domain(dims.CellDim)
    cells = slice(
        icon_grid.start_index(cell_domain(h_grid.Zone.NUDGING)),
        icon_grid.end_index(cell_domain(h_grid.Zone.LOCAL)),
    )

    for name, tracer_index in (
        ("tend_qv", QV),
        ("tend_qc", QC),
        ("tend_qr", QR),
        ("tend_qs", QS),
        ("tend_qi", QI),
        ("tend_qg", QG),
    ):
        actual = getattr(output, name).asnumpy()
        old = getattr(input, name.removeprefix("tend_")).asnumpy()
        test_utils.assert_dallclose(
            (old + actual * dtime)[cells, jks:],
            exit_savepoint.tracer(tracer_index).asnumpy()[cells, jks:],
            atol=tracer_atol,
            err_msg=f"{name.removeprefix('tend_')} in cloud",
        )
        # above the cloudy region ICON does not run the scheme; the full-column
        # granule must produce (near-)zero tendencies there
        test_utils.assert_dallclose(
            actual[cells, :jks], 0.0, atol=tracer_tend_atol, err_msg=f"{name} above cloud"
        )

    tend_ta_actual = output.tend_temperature.asnumpy()
    test_utils.assert_dallclose(
        (input.te.asnumpy() + tend_ta_actual * dtime)[cells, jks:],
        exit_savepoint.temperature().asnumpy()[cells, jks:],
        atol=temperature_atol,
        err_msg="temperature in cloud",
    )
    test_utils.assert_dallclose(
        tend_ta_actual[cells, :jks],
        0.0,
        atol=temperature_tend_atol,
        err_msg="tend_temperature above cloud",
    )

    # surface precip: the granule keeps the surface value in the last level; ICON
    # only stores the aggregated prm_field diagnostics (rsfl = rain,
    # ssfl = ice + snow + graupel, pr = total, ufcs = energy flux)
    rain = output.pr.asnumpy()[cells, -1]
    ice = output.pi.asnumpy()[cells, -1]
    snow = output.ps.asnumpy()[cells, -1]
    graupel = output.pg.asnumpy()[cells, -1]
    energy_flux = output.pre.asnumpy()[cells, -1]

    test_utils.assert_dallclose(
        rain,
        exit_savepoint.rsfl().asnumpy()[cells],
        atol=1e-10 if test_utils.wp_is_dp else 9e-8,
        err_msg="rsfl (rain)",
    )
    test_utils.assert_dallclose(
        ice + snow + graupel,
        exit_savepoint.ssfl().asnumpy()[cells],
        atol=1e-10,
        err_msg="ssfl (ice + snow + graupel)",
    )
    test_utils.assert_dallclose(
        rain + ice + snow + graupel,
        exit_savepoint.pr().asnumpy()[cells],
        atol=1e-10 if test_utils.wp_is_dp else 9e-8,
        err_msg="pr (total precipitation)",
    )
    # ufcs is a large-magnitude flux whose error scales with it: check relative error only
    test_utils.assert_dallclose(
        energy_flux,
        exit_savepoint.ufcs().asnumpy()[cells],
        rtol=1e-12 if test_utils.wp_is_dp else 5e-4,
        err_msg="ufcs (energy flux)",
    )
