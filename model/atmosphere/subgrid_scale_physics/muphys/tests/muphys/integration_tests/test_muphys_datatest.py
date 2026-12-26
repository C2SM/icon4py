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
from gt4py import next as gtx

from icon4py.model.atmosphere.subgrid_scale_physics.muphys import (
    component as muphys_component,
    config as muphys_config,
)
from icon4py.model.atmosphere.subgrid_scale_physics.muphys.core import definitions as muphys_defs
from icon4py.model.atmosphere.subgrid_scale_physics.muphys.driver import run_full_muphys, utils
from icon4py.model.atmosphere.subgrid_scale_physics.muphys.implementations import muphys
from icon4py.model.common import (
    dimension as dims,
    field as fd,
    model_backends,
    quantities as qty,
    state,
    type_alias as ta,
)
from icon4py.model.common.grid import horizontal as h_grid
from icon4py.model.common.old_states.data import QC, QG, QI, QR, QS, QV
from icon4py.model.testing import definitions, test_utils
from icon4py.model.testing.fixtures import backend, backend_allocator

from ..fixtures import *  # noqa: F403


if TYPE_CHECKING:
    import gt4py.next.typing as gtx_typing

    from icon4py.model.common.grid import icon as icon_grid_types
    from icon4py.model.testing import serialbox as sb


# Validation of the muphys granule against Fortran ICON: the aes-graupel-init/exit
# savepoints are written around the mig block in aes_phy_main (cloud_mig =
# satad + graupel + satad), which is exactly the composition Muphys runs
# in both setup_muphys execution modes. Inputs are captured after ICON's
# dyn2phy negative-tracer clipping, so the granule sees identical state.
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
@pytest.mark.parametrize(
    ("date", "single_program"),
    [
        *(
            pytest.param(d, False, id=f"{d[:19]}-separate")
            for d in definitions.Experiments.EXCLAIM_APE_AES.dates
        ),
        pytest.param(
            definitions.Experiments.EXCLAIM_APE_AES.dates[0],
            True,
            id=f"{definitions.Experiments.EXCLAIM_APE_AES.dates[0][:19]}-single",
        ),
    ],
)
def test_muphys_granule(
    date: str,
    single_program: bool,
    *,
    experiment: definitions.Experiment,
    data_provider: sb.IconSerialDataProvider,
    icon_grid: icon_grid_types.IconGrid,
    backend: model_backends.BackendLike,
    backend_allocator: gtx_typing.Allocator,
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
        input, state.allocate(muphys_component.Muphys.Input, icon_grid, backend_allocator)
    )
    muphys_program = run_full_muphys.setup_muphys(
        ncells=icon_grid.num_cells,
        nlev=icon_grid.num_levels,
        dt=dtime,
        qnc=muphys_configuration.qnc,
        backend=backend,
        single_program=single_program,
    )
    component = muphys_component.Muphys(
        grid=icon_grid,
        dtime=datetime.timedelta(seconds=dtime),
        qnc=muphys_configuration.qnc,
        dz=dz,
        backend=backend,
        # The default Component setup is the separate-program mode.
        compute=muphys_program if single_program else None,
    )
    output = component.run(
        input, state.allocate(muphys_component.Muphys.Output, icon_grid, backend_allocator)
    )
    # run reads its input only
    for name, field in state.fields(input).items():
        np.testing.assert_array_equal(
            field.asnumpy(), getattr(input_before, name).asnumpy(), err_msg=name
        )

    # the direct run advances its own copy of the input in place
    direct = state.copy(
        input, state.allocate(muphys_component.Muphys.Input, icon_grid, backend_allocator)
    )
    direct_q = muphys_defs.Q(**{s: getattr(direct, f"q{s}") for s in muphys_defs.SPECIES})
    direct_precip = {
        port: gtx.zeros(input.te.domain, dtype=ta.wpfloat, allocator=backend_allocator)
        for port in muphys_defs.PRECIP_DIAGNOSTICS
    }
    muphys_program(
        dz=dz,
        te=direct.te,
        p=direct.p,
        rho=direct.rho,
        q_in=direct_q,
        t_out=direct.te,
        q_out=direct_q,
        **direct_precip,
    )

    cell_domain = h_grid.domain(dims.CellDim)
    cell_start = icon_grid.start_index(cell_domain(h_grid.Zone.NUDGING))
    cell_end = icon_grid.end_index(cell_domain(h_grid.Zone.LOCAL))
    cells = slice(cell_start, cell_end)
    # Check all seven tendency conversions, including zero boundary/halo rows.
    for name, tracer in (
        ("temperature", "te"),
        *((f"q{species}", f"q{species}") for species in muphys_defs.SPECIES),
    ):
        old = getattr(input, tracer).asnumpy()
        expected = np.zeros_like(old)
        expected[cells, :] = (getattr(direct, tracer).asnumpy()[cells, :] - old[cells, :]) / dtime
        np.testing.assert_array_equal(
            getattr(output, f"tend_{name}").asnumpy(), expected, err_msg=name
        )

    # ICON saves only aggregate surface diagnostics. Verify the full pflx
    # profile and each surface diagnostic against the direct muphys call.
    np.testing.assert_array_equal(output.pflx.asnumpy(), direct_precip["pflx"].asnumpy())
    for name in ("pr", "ps", "pi", "pg", "pre"):
        np.testing.assert_array_equal(
            getattr(output, name).asnumpy()[:, -1],
            direct_precip[name].asnumpy()[:, -1],
        )

    for name, tracer_index in (
        ("tend_qv", QV),
        ("tend_qc", QC),
        ("tend_qr", QR),
        ("tend_qs", QS),
        ("tend_qi", QI),
        ("tend_qg", QG),
    ):
        test_utils.assert_dallclose(
            getattr(direct_q, name.removeprefix("tend_q")).asnumpy()[cells, jks:],
            exit_savepoint.tracer(tracer_index).asnumpy()[cells, jks:],
            atol=tracer_atol,
            err_msg=f"{name.removeprefix('tend_')} in cloud",
        )
        actual = getattr(output, name).asnumpy()
        # above the cloudy region ICON does not run the scheme; the full-column
        # granule must produce (near-)zero tendencies there
        test_utils.assert_dallclose(
            actual[cells, :jks], 0.0, atol=tracer_tend_atol, err_msg=f"{name} above cloud"
        )

    test_utils.assert_dallclose(
        direct.te.asnumpy()[cells, jks:],
        exit_savepoint.temperature().asnumpy()[cells, jks:],
        atol=temperature_atol,
        err_msg="temperature in cloud",
    )
    tend_ta_actual = output.tend_temperature.asnumpy()
    test_utils.assert_dallclose(
        tend_ta_actual[cells, :jks],
        0.0,
        atol=temperature_tend_atol,
        err_msg="tend_temperature above cloud",
    )

    # surface precip: the granule keeps the surface value in the last level; ICON
    # only stores the aggregated prm_field diagnostics (rsfl = rain,
    # ssfl = ice + snow + graupel, pr = total, ufcs = energy flux)
    rain = output.pr.asnumpy()[:, -1]
    ice = output.pi.asnumpy()[:, -1]
    snow = output.ps.asnumpy()[:, -1]
    graupel = output.pg.asnumpy()[:, -1]
    energy_flux = output.pre.asnumpy()[:, -1]

    test_utils.assert_dallclose(
        rain,
        exit_savepoint.rsfl().asnumpy(),
        atol=1e-10 if test_utils.wp_is_dp else 9e-8,
        err_msg="rsfl (rain)",
    )
    test_utils.assert_dallclose(
        ice + snow + graupel,
        exit_savepoint.ssfl().asnumpy(),
        atol=1e-10,
        err_msg="ssfl (ice + snow + graupel)",
    )
    test_utils.assert_dallclose(
        rain + ice + snow + graupel,
        exit_savepoint.pr().asnumpy(),
        atol=1e-10 if test_utils.wp_is_dp else 9e-8,
        err_msg="pr (total precipitation)",
    )
    # ufcs is a large-magnitude flux whose error scales with it: check relative error only
    test_utils.assert_dallclose(
        energy_flux,
        exit_savepoint.ufcs().asnumpy(),
        rtol=1e-12 if test_utils.wp_is_dp else 5e-4,
        err_msg="ufcs (energy flux)",
    )


@pytest.mark.uses_concat_where
@pytest.mark.datatest
@pytest.mark.single_precision_ready
@pytest.mark.level("integration")
@pytest.mark.parametrize(
    "experiment_description",
    [definitions.Experiments.EXCLAIM_APE_AES],
    ids=lambda experiment: experiment.name,
)
@pytest.mark.parametrize("date", definitions.Experiments.EXCLAIM_APE_AES.dates[:1])
def test_muphys_tendency_run(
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
    jks = init_savepoint.jks_cloudy() - 1
    tracer_atol = 1e-13 if test_utils.wp_is_dp else 8e-7
    temperature_atol = 1e-10 if test_utils.wp_is_dp else 0.004
    qnc = muphys_config.MuphysConfig().qnc
    allocator = model_backends.get_allocator(backend)
    domain = init_savepoint.temperature().domain

    def zeros() -> fd.Field:
        return gtx.zeros(domain, dtype=ta.wpfloat, allocator=allocator)

    dz = init_savepoint.dz()
    te = init_savepoint.temperature()
    p = init_savepoint.pressure()
    rho = init_savepoint.rho()
    q_in = muphys_defs.Q(**{s: getattr(init_savepoint, f"q{s}")() for s in muphys_defs.SPECIES})
    q_before = {s: getattr(q_in, s).asnumpy().copy() for s in muphys_defs.SPECIES}
    te_before = te.asnumpy().copy()

    sizes = {
        "horizontal_start": gtx.int32(0),
        "horizontal_end": gtx.int32(icon_grid.num_cells),
        "vertical_start": gtx.int32(0),
        "vertical_end": gtx.int32(icon_grid.num_levels),
    }
    tend_t = zeros()
    tend_q = muphys_defs.Q(*(zeros() for _ in muphys_defs.SPECIES))
    precip = {port: zeros() for port in muphys_defs.PRECIP_DIAGNOSTICS}
    with utils.recursion_limit(10**5):
        muphys.muphys_tendency_run.with_backend(backend)(
            dz=dz,
            te=te,
            p=p,
            rho=rho,
            q_in=q_in,
            dt=ta.wpfloat(dtime),
            qnc=ta.wpfloat(qnc),
            tend_t=tend_t,
            tend_q=tend_q,
            **precip,
            **sizes,
            offset_provider={},
        )

    np.testing.assert_array_equal(te.asnumpy(), te_before)
    for s in muphys_defs.SPECIES:
        np.testing.assert_array_equal(getattr(q_in, s).asnumpy(), q_before[s], err_msg=s)

    t_new = zeros()
    q_new = muphys_defs.Q(*(zeros() for _ in muphys_defs.SPECIES))
    precip_ref = {port: zeros() for port in muphys_defs.PRECIP_DIAGNOSTICS}
    with utils.recursion_limit(10**5):
        muphys.muphys_run.with_backend(backend)(
            dz=dz,
            te=te,
            p=p,
            rho=rho,
            q_in=q_in,
            dt=ta.wpfloat(dtime),
            qnc=ta.wpfloat(qnc),
            q_out=q_new,
            t_out=t_new,
            **precip_ref,
            **sizes,
            offset_provider={},
        )

    rtol = 1e-14 if test_utils.wp_is_dp else 1e-6
    np.testing.assert_allclose(
        tend_t.asnumpy(),
        (t_new.asnumpy() - te_before) / dtime,
        rtol=rtol,
        atol=temperature_atol / dtime,
        err_msg="t",
    )
    for s in muphys_defs.SPECIES:
        expected = (getattr(q_new, s).asnumpy() - q_before[s]) / dtime
        np.testing.assert_allclose(
            getattr(tend_q, s).asnumpy(),
            expected,
            rtol=rtol,
            atol=tracer_atol / dtime,
            err_msg=f"q{s}",
        )
    np.testing.assert_array_equal(precip["pflx"].asnumpy(), precip_ref["pflx"].asnumpy())
    for port in ("pr", "ps", "pi", "pg", "pre"):
        np.testing.assert_array_equal(
            precip[port].asnumpy()[:, -1], precip_ref[port].asnumpy()[:, -1], err_msg=port
        )

    cell_domain = h_grid.domain(dims.CellDim)
    cells = slice(
        icon_grid.start_index(cell_domain(h_grid.Zone.NUDGING)),
        icon_grid.end_index(cell_domain(h_grid.Zone.LOCAL)),
    )
    for s, tracer_index in zip(muphys_defs.SPECIES, (QV, QC, QR, QS, QI, QG), strict=True):
        test_utils.assert_dallclose(
            (q_before[s] + getattr(tend_q, s).asnumpy() * dtime)[cells, jks:],
            exit_savepoint.tracer(tracer_index).asnumpy()[cells, jks:],
            atol=tracer_atol,
            err_msg=f"q{s}",
        )
    test_utils.assert_dallclose(
        (te_before + tend_t.asnumpy() * dtime)[cells, jks:],
        exit_savepoint.temperature().asnumpy()[cells, jks:],
        atol=temperature_atol,
        err_msg="temperature",
    )
