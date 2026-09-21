# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""The assembled soil energy step, against ICON's savepoints.

`test_sse_datatest.py` drives each kernel from ICON's own inputs, so a kernel that
is right in isolation passes there even if the step around it is wrong. These tests
close that gap from two sides:

* the tile aggregation, on its own, against the leaf values ICON solved with;
* the whole step, chained over consecutive savepoints, carrying its own prognostic
  state instead of re-reading ICON's at every step -- which is the only way an error
  in the composition, or one that compounds, shows up at all.

Both run on the leaf tiles SSE actually solves on (`glac`, `veg`), not on the `land`
tile, whose fields are the weighted average of those two.
"""

import gt4py.next as gtx
import numpy as np
import pytest

from icon4py.model.common import dimension as dims, type_alias as ta
from icon4py.model.land.jsbach import soil_energy, soil_thermal_properties as thermal
from icon4py.model.land.jsbach.stencils import aggregation
from icon4py.model.testing import definitions as test_defs, test_utils

from ..fixtures import *  # noqa: F403  [pytest resolves fixtures from this namespace]
from .test_sse_datatest import SSE_DATES, Tolerances, tolerances


def _zeros(num_cells: int, num_levels: int, backend) -> gtx.Field:
    return gtx.zeros(
        {dims.CellDim: num_cells, dims.KDim: num_levels}, dtype=ta.wpfloat, allocator=backend
    )


@pytest.mark.datatest
@pytest.mark.parametrize("experiment_description", [test_defs.Experiments.EXCLAIM_PLANET_AES])
@pytest.mark.parametrize("date", SSE_DATES)
def test_tile_aggregation_matches_icon(
    date: str,
    *,
    data_provider,
    backend,
    tolerances: Tolerances,
) -> None:
    """The `land` fields must be the weighted average of the two leaves' fields.

    Driven by ICON's own leaf values, so this measures the aggregation and nothing
    else. Unlike the solve, it is not restricted to snow-free columns: the average is
    the same arithmetic whatever the column holds.
    """
    exit_ = data_provider.from_sse_solve_exit_savepoint(date=date)
    first, second = soil_energy.LAND_LEAVES
    fract_first, fract_second = exit_.fract(tile=first), exit_.fract(tile=second)

    covered = (fract_first.asnumpy() + fract_second.asnumpy()) > 0.0
    assert covered.any(), "no column is covered by either leaf"
    # Measured on v2: of 6387 land columns, 730 are glacier and 5657 vegetation, and
    # *none* is both -- glac and veg partition the land tile here rather than sharing
    # a column. So this test never exercises a genuine two-tile blend; what it does
    # exercise is the multiply-then-divide round trip, which is not a no-op
    # (f*v/f != v in floating point, and ICON takes that path whenever the variable
    # exists on both children, regardless of their fractions). The blend itself is
    # covered by the unit tests, whose fractions are constructed to include it. See
    # the oracle gaps in model/land/jsbach/docs/STATUS.md.

    num_cells = fract_first.shape[0]
    for name in ("t_soil_sl", "t_soil_acoef", "t_soil_bcoef"):
        num_levels = getattr(exit_, name)(tile=first).shape[1]
        aggregated = _zeros(num_cells, num_levels, backend)
        aggregation.aggregate_weighted_by_fract.with_backend(backend)(
            child_first=getattr(exit_, name)(tile=first),
            child_second=getattr(exit_, name)(tile=second),
            fract_first=fract_first,
            fract_second=fract_second,
            parent=aggregated,
            aggregated=aggregated,
            horizontal_start=gtx.int32(0),
            horizontal_end=gtx.int32(num_cells),
            vertical_start=gtx.int32(0),
            vertical_end=gtx.int32(num_levels),
            offset_provider={},
        )
        test_utils.assert_dallclose(
            aggregated.asnumpy()[covered],
            getattr(exit_, name)(tile="land").asnumpy()[covered],
            rtol=tolerances.rtol,
            err_msg=f"aggregated_{name}",
        )

    for name in ("grnd_hflx", "hcap_grnd"):
        aggregated = gtx.zeros({dims.CellDim: num_cells}, dtype=ta.wpfloat, allocator=backend)
        aggregation.aggregate_weighted_by_fract_surface.with_backend(backend)(
            child_first=getattr(exit_, name)(tile=first),
            child_second=getattr(exit_, name)(tile=second),
            fract_first=fract_first,
            fract_second=fract_second,
            parent=aggregated,
            aggregated=aggregated,
            horizontal_start=gtx.int32(0),
            horizontal_end=gtx.int32(num_cells),
            offset_provider={},
        )
        test_utils.assert_dallclose(
            aggregated.asnumpy()[covered],
            getattr(exit_, name)(tile="land").asnumpy()[covered],
            rtol=tolerances.rtol,
            atol=tolerances.grnd_hflx_atol if name == "grnd_hflx" else 0.0,
            err_msg=f"aggregated_{name}",
        )


@pytest.mark.datatest
@pytest.mark.parametrize("experiment_description", [test_defs.Experiments.EXCLAIM_PLANET_AES])
def test_soil_energy_component_matches_icon(
    *,
    data_provider,
    backend,
    tolerances: Tolerances,
) -> None:
    """Run the assembled step across consecutive savepoints on its own state.

    The state is seeded once, from the first savepoint, and from then on each step
    consumes the coefficients the previous step produced. Only the forcing -- the
    surface temperature and the thermal properties, neither of which SSE computes --
    is re-read. So a discrepancy has nowhere to be reset to ICON's answer between
    steps, which is the point: this is the test that sees error growth.
    """
    geometry = data_provider.from_sse_geometry_savepoint()
    vertical_grid = thermal.soil_thermal_grid(geometry.soil_bots().asnumpy(), backend)
    seed = data_provider.from_sse_solve_exit_savepoint(date=SSE_DATES[0])
    num_cells = seed.t_soil_sl(tile="land").shape[0]
    num_levels = geometry.nsoil()
    # dtime is written at entry only, not at exit.
    delta_time = data_provider.from_sse_solve_entry_savepoint(date=SSE_DATES[0]).dtime()

    component = soil_energy.SoilEnergyComponent(
        num_cells=num_cells,
        vertical_grid=vertical_grid,
        delta_time=delta_time,
        backend=backend,
    )
    states = {
        tile: soil_energy.SoilEnergyState(
            # The reader hands back a fresh field per call, so the step may advance
            # these in place.
            t_soil_sl=seed.t_soil_sl(tile=tile),
            t_soil_acoef=seed.t_soil_acoef(tile=tile),
            t_soil_bcoef=seed.t_soil_bcoef(tile=tile),
            grnd_hflx=_zeros(num_cells, num_levels, backend),
            hcap_grnd=_zeros(num_cells, num_levels, backend),
        )
        for tile in component.leaves
    }
    parent = component.zero_state()

    # Restricted as the single-step test is: snow-covered columns blend snow and soil
    # at the top boundary and match no single kernel, and off-tile columns hold
    # whatever ICON left there. A column must qualify at every step, since the state
    # it carries is only meaningful if the solve applied throughout.
    comparable = {tile: np.ones(num_cells, dtype=bool) for tile in component.leaves}

    for date in SSE_DATES:
        exit_ = data_provider.from_sse_solve_exit_savepoint(date=date)
        for tile in component.leaves:
            comparable[tile] &= exit_.fract(tile=tile).asnumpy() > 0.0
            comparable[tile] &= exit_.snow_depth_sl(tile=tile).asnumpy().max(axis=1) == 0.0

    for step, date in enumerate(SSE_DATES[1:], start=1):
        exit_ = data_provider.from_sse_solve_exit_savepoint(date=date)
        forcings = {
            tile: soil_energy.SoilEnergyForcing(
                t_srf=exit_.t_srf(tile=tile),
                vol_heat_cap_sl=exit_.vol_heat_cap_sl(tile=tile),
                heat_cond_sl=exit_.heat_cond_sl(tile=tile),
                fract=exit_.fract(tile=tile),
            )
            for tile in component.leaves
        }
        component(states, forcings, parent)

        for tile in component.leaves:
            mask = comparable[tile]
            assert mask.any(), f"no comparable column on tile {tile!r}"
            for name in ("t_soil_sl", "t_soil_acoef", "t_soil_bcoef"):
                test_utils.assert_dallclose(
                    getattr(states[tile], name).asnumpy()[mask],
                    getattr(exit_, name)(tile=tile).asnumpy()[mask],
                    rtol=tolerances.rtol,
                    err_msg=f"step{step}_{tile}_{name}",
                )
            test_utils.assert_dallclose(
                states[tile].grnd_hflx.asnumpy()[mask, 0],
                exit_.grnd_hflx(tile=tile).asnumpy()[mask],
                rtol=tolerances.rtol,
                atol=tolerances.grnd_hflx_atol,
                err_msg=f"step{step}_{tile}_grnd_hflx",
            )
            test_utils.assert_dallclose(
                states[tile].hcap_grnd.asnumpy()[mask, 0],
                exit_.hcap_grnd(tile=tile).asnumpy()[mask],
                rtol=tolerances.rtol,
                err_msg=f"step{step}_{tile}_hcap_grnd",
            )

        # and the aggregate the component leaves on the parent tile
        aggregate_mask = comparable[component.leaves[0]] | comparable[component.leaves[1]]
        test_utils.assert_dallclose(
            parent.t_soil_sl.asnumpy()[aggregate_mask],
            exit_.t_soil_sl(tile="land").asnumpy()[aggregate_mask],
            rtol=tolerances.rtol,
            err_msg=f"step{step}_land_t_soil_sl",
        )
