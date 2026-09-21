# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""Validate the ported soil-energy kernels against ICON's own savepoints.

ICON writes `sse-solve-entry` / `sse-solve-exit` around JSBACH's soil temperature
solve (mo_icon4py_verification.f90:1765-1860, called from tmx/mo_tmx_surface.f90).
This test replays one such step with the ported GT4Py kernels, in the Fortran's
order -- back substitution with the OLD coefficients, forward elimination on the
new temperatures, then the ground heat flux -- and compares against the exit state.

The savepoints are taken from the `land` tile. JSBACH's tile tree is
box -> {lake, land -> {glac, veg}} and SSE runs on the leaves under `land`, so the
box aggregate that `jsbach_get_var` returns when no `tile=` is given would blend the
lake tile into fields that describe soil.

Preconditions baked into the experiment (see the runscript's header): l_freeze is
off, so no freeze/melt mutates the soil temperature between the two halves of the
solve, and the comparison is restricted to snow-free columns, where the surface
quantities handed back to the surface energy balance are pure soil.
"""

from typing import Final, NamedTuple

import gt4py.next as gtx
import numpy as np
import pytest

from icon4py.model.common import dimension as dims, model_backends
from icon4py.model.land.jsbach import soil_thermal_properties as thermal
from icon4py.model.land.jsbach.stencils import soil_temperature as soil
from icon4py.model.testing import definitions as test_defs, test_utils

from ..fixtures import *  # noqa: F403  [pytest resolves fixtures from this namespace]


#: The steps ICON serialized. The experiment runs six hours before serializing anything,
#: so all three are ordinary mid-run solves -- unlike earlier versions, whose first
#: savepoint was the lstart step, where JSBACH skips the two-time-level back
#: substitution because the soil state has no previous coefficients yet.
SSE_DATES = [
    "1979-01-01T05:58:00.000",
    "1979-01-01T05:58:40.000",
    "1979-01-01T05:59:20.000",
]


class Tolerances(NamedTuple):
    """How far a backend may stray from ICON on this dataset."""

    #: Relative gate for t_soil_sl, t_soil_acoef, t_soil_bcoef and hcap_grnd.
    rtol: float
    #: grnd_hflx is a difference of two O(300 K) terms scaled to O(1 W/m^2), so the
    #: cancellation inflates a last-bit difference into a large *relative* one -- on
    #: dace_gpu up to 1.3e-10, 90x the gtfn figure, on an *absolute* deviation identical
    #: to gtfn's. Gating it absolutely is what keeps one honest number for all five
    #: backends; on an O(1) field 1e-11 is still tight.
    grnd_hflx_atol: float


#: Measured on all five backends, not assumed -- see docs/backend_tolerances.md for the
#: per-field table and how to retake it. The five agree far more closely than expected:
#: over the three dates the worst relative deviation from ICON on any rtol-gated field
#: is 6.06e-16 (~3 ulp, t_soil_acoef) and it is the *same* on every backend, and the
#: worst absolute grnd_hflx deviation spans only 1.21e-12 to 1.42e-12. So one pair of
#: numbers gates all five, with ~16x headroom on rtol and ~7x on the atol.
#:
#: The entries are kept per backend anyway: the dict records which backends the numbers
#: were actually taken on (anything else falls back to UNMEASURED_TOLERANCES below), and
#: it is where a genuinely divergent backend would be recorded instead of loosening the
#: gate for everyone. Re-measure rather than relax if a new platform trips one of these;
#: a real port error moves these fields by orders of magnitude more.
TOLERANCES: Final[dict[str, Tolerances]] = {
    "embedded": Tolerances(rtol=1.0e-14, grnd_hflx_atol=1.0e-11),
    "gtfn_cpu": Tolerances(rtol=1.0e-14, grnd_hflx_atol=1.0e-11),
    "gtfn_gpu": Tolerances(rtol=1.0e-14, grnd_hflx_atol=1.0e-11),
    "dace_cpu": Tolerances(rtol=1.0e-14, grnd_hflx_atol=1.0e-11),
    "dace_gpu": Tolerances(rtol=1.0e-14, grnd_hflx_atol=1.0e-11),
}

#: For a `--backend=path.to.module:symbol` spec, which names a backend this table has
#: never seen. Loose enough not to fail spuriously, tight enough to catch a real error.
UNMEASURED_TOLERANCES: Final = Tolerances(rtol=1.0e-12, grnd_hflx_atol=1.0e-9)


@pytest.fixture
def tolerances(request: pytest.FixtureRequest) -> Tolerances:
    """The measured tolerances for the backend under test."""
    spec = request.config.getoption("backend", model_backends.DEFAULT_BACKEND)
    return TOLERANCES.get(spec, UNMEASURED_TOLERANCES)


def _zeros(num_cells: int, num_levels: int, backend) -> gtx.Field:
    return gtx.zeros(
        {dims.CellDim: num_cells, dims.KDim: num_levels}, dtype=float, allocator=backend
    )


@pytest.mark.datatest
@pytest.mark.parametrize("experiment_description", [test_defs.Experiments.EXCLAIM_PLANET_AES])
@pytest.mark.parametrize("date", SSE_DATES)
def test_soil_temperature_solve_matches_icon(
    date: str,
    *,
    data_provider,
    backend,
    tolerances: Tolerances,
) -> None:
    geometry = data_provider.from_sse_geometry_savepoint()
    entry = data_provider.from_sse_solve_entry_savepoint(date=date)
    exit_ = data_provider.from_sse_solve_exit_savepoint(date=date)

    vertical_grid = thermal.soil_thermal_grid(geometry.soil_bots().asnumpy(), backend)
    num_levels = geometry.nsoil()
    delta_time = entry.dtime()

    acoef_old, bcoef_old = entry.t_soil_acoef(tile="land"), entry.t_soil_bcoef(tile="land")
    t_soil_new = exit_.t_soil_sl(tile="land")
    vol_heat_cap, heat_cond = exit_.vol_heat_cap_sl(tile="land"), exit_.heat_cond_sl(tile="land")
    num_cells = t_soil_new.shape[0]

    # The kernels are the pure-soil, snow-free slice of the solve: on snow-covered
    # columns the top boundary and the returned surface quantities are blends of snow
    # and soil, and match no single kernel.
    snow_free = entry.snow_depth_sl(tile="land").asnumpy().max(axis=1) == 0.0

    # JSBACH runs on land columns only, but the savepoints span the whole grid, so the
    # rest must be excluded or we would be comparing against fields ICON never wrote.
    land = geometry.fract_land().asnumpy() > 0.0
    comparable = land & snow_free
    assert comparable.any(), "no land snow-free columns to compare"
    domain = dict(
        horizontal_start=gtx.int32(0),
        horizontal_end=gtx.int32(num_cells),
        vertical_start=gtx.int32(0),
        vertical_end=gtx.int32(num_levels),
    )

    # 1. back substitution, driven by the previous step's coefficients and the surface
    #    temperature (which is the soil column's top boundary where there is no snow).
    #    Zero-initialised: the scan writes every level, as the Fortran's unconditional
    #    `DO is = 1, nsoil-1` does, so nothing of the initial contents survives.
    t_soil = _zeros(num_cells, num_levels, backend)
    soil.soil_temperature_back_substitution.with_backend(backend)(
        t_soil_acoef=acoef_old,
        t_soil_bcoef=bcoef_old,
        t_soil_top=exit_.t_srf(tile="land"),
        t_soil_sl=t_soil,
        offset_provider={},
        **domain,
    )
    test_utils.assert_dallclose(
        t_soil.asnumpy()[comparable],
        t_soil_new.asnumpy()[comparable],
        rtol=tolerances.rtol,
        err_msg="t_soil_sl",
    )

    # 2. forward elimination: the coefficients carried into the next step
    acoef, bcoef = _zeros(num_cells, num_levels, backend), _zeros(num_cells, num_levels, backend)
    soil.soil_temperature_coefficients.with_backend(backend)(
        t_soil_sl=t_soil_new,
        vol_heat_cap=vol_heat_cap,
        heat_cond=heat_cond,
        dz=vertical_grid.dz,
        zd1=vertical_grid.zd1,
        delta_time=delta_time,
        t_soil_acoef=acoef,
        t_soil_bcoef=bcoef,
        offset_provider={},
        **domain,
    )
    test_utils.assert_dallclose(
        acoef.asnumpy()[comparable],
        exit_.t_soil_acoef(tile="land").asnumpy()[comparable],
        rtol=tolerances.rtol,
        err_msg="t_soil_acoef",
    )
    test_utils.assert_dallclose(
        bcoef.asnumpy()[comparable],
        exit_.t_soil_bcoef(tile="land").asnumpy()[comparable],
        rtol=tolerances.rtol,
        err_msg="t_soil_bcoef",
    )

    # 3. the surface quantities handed back to the surface energy balance, at the
    #    ground level (the kernel evaluates them per level; only k=0 is the surface)
    grnd_hflx = _zeros(num_cells, num_levels, backend)
    hcap_grnd = _zeros(num_cells, num_levels, backend)
    soil.soil_ground_heat_flux.with_backend(backend)(
        t_soil_sl=t_soil_new,
        t_soil_acoef=acoef,
        t_soil_bcoef=bcoef,
        vol_heat_cap=vol_heat_cap,
        heat_cond=heat_cond,
        dz=vertical_grid.dz,
        zd1=vertical_grid.zd1,
        delta_time=delta_time,
        grnd_hflx=grnd_hflx,
        hcap_grnd=hcap_grnd,
        offset_provider={},
        **domain,
    )
    test_utils.assert_dallclose(
        grnd_hflx.asnumpy()[comparable, 0],
        exit_.grnd_hflx(tile="land").asnumpy()[comparable],
        rtol=tolerances.rtol,
        atol=tolerances.grnd_hflx_atol,
        err_msg="grnd_hflx",
    )
    test_utils.assert_dallclose(
        hcap_grnd.asnumpy()[comparable, 0],
        exit_.hcap_grnd(tile="land").asnumpy()[comparable],
        rtol=tolerances.rtol,
        err_msg="hcap_grnd",
    )


@pytest.mark.datatest
@pytest.mark.parametrize("experiment_description", [test_defs.Experiments.EXCLAIM_PLANET_AES])
def test_soil_thermal_grid_matches_icon(*, data_provider) -> None:
    """The host-side vertical geometry must reproduce ICON's soil_depth_energy grid."""
    geometry = data_provider.from_sse_geometry_savepoint()
    vertical_grid = thermal.soil_thermal_grid(geometry.soil_bots().asnumpy())

    test_utils.assert_dallclose(
        vertical_grid.dz.asnumpy(), geometry.soil_dz().asnumpy(), err_msg="soil_dz"
    )
    test_utils.assert_dallclose(
        vertical_grid.mids.asnumpy(), geometry.soil_mids().asnumpy(), err_msg="soil_mids"
    )
    test_utils.assert_dallclose(
        vertical_grid.bots.asnumpy(), geometry.soil_bots().asnumpy(), err_msg="soil_bots"
    )
    # zd1 is not serialized: it is the inverse spacing between mid-depths, with the
    # bottom entry unused (mo_sse_process.f90:437).
    mids = geometry.soil_mids().asnumpy()
    test_utils.assert_dallclose(
        vertical_grid.zd1.asnumpy()[:-1], 1.0 / np.diff(mids), err_msg="soil_zd1"
    )
