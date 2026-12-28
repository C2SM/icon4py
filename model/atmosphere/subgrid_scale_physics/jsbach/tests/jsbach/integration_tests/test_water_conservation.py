# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""The water that a vegetation tile gains or loses is what crosses its boundaries."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from icon4py.model.common import constants as phy_const, dimension as dims, model_backends
from icon4py.model.testing.fixtures import backend, backend_allocator

from ..fixtures import *  # noqa: F403
from . import land_surface_utils, utils


if TYPE_CHECKING:
    import gt4py.next.typing as gtx_typing

    from icon4py.model.atmosphere.subgrid_scale_physics.jsbach import jsbach_states
    from icon4py.model.common.decomposition import definitions as decomposition
    from icon4py.model.common.grid import icon as icon_grid_
    from icon4py.model.testing import definitions, serialbox as sb


# measured atol=1.6e-15 with up to 8.3 m of water in a column
_TOLERANCE = 2.0e-15

# The rain that reaches the ground is limited to positive values, after the leaves caught a quarter
_DROPPED_PART_OF_NEGATIVE_RAIN = 0.75


def _compute_storage(state: jsbach_states.VegetationState) -> np.ndarray:
    """Compute the water in the column [m]."""
    ice_to_water = phy_const.PhysicsConstants.ice_density / phy_const.PhysicsConstants.water_density
    return (
        state.canopy_snow.asnumpy()
        + state.ground_snow.asnumpy()
        + state.skin_water.asnumpy()
        + state.soil_water.asnumpy().sum(axis=1)
        + ice_to_water * state.soil_ice.asnumpy().sum(axis=1)
    )


@pytest.mark.datatest
@pytest.mark.parametrize("experiment_description, date, initial_call", utils.STEPS)
def test_water_conservation(
    *,
    data_provider: sb.IconSerialDataProvider,
    decomposition_info: decomposition.DecompositionInfo,
    icon_grid: icon_grid_.IconGrid,
    experiment: definitions.Experiment,
    backend: model_backends.BackendLike,
    backend_allocator: gtx_typing.Allocator,
    date: str,
    initial_call: bool,
) -> None:
    land = land_surface_utils.construct_land_surface(
        land_surface_utils.get_entries(data_provider, date=date, initial_call=initial_call),
        icon_grid=icon_grid,
        experiment=experiment,
        backend=backend,
    )

    step = land_surface_utils.run_step(
        land,
        data_provider=data_provider,
        icon_grid=icon_grid,
        experiment=experiment,
        allocator=backend_allocator,
        date=date,
        initial_call=initial_call,
    )

    fractions = step.tile_fractions
    # Without other tiles the average evapotranspiration is that of the vegetation
    cells = (
        decomposition_info.owner_mask(dims.CellDim)
        & (fractions.vegetation.asnumpy() > 0.0)
        & (fractions.lake.asnumpy() == 0.0)
        & (fractions.glacier.asnumpy() == 0.0)
    )
    assert cells.any()
    rain = step.forcing.rain.asnumpy()
    outflow = step.water_outflow.vegetation
    # Fluxes are in kg/(m^2 s)
    net_inflow = (
        rain
        - _DROPPED_PART_OF_NEGATIVE_RAIN * np.minimum(rain, 0.0)
        + step.forcing.snow.asnumpy()
        + step.average.evapotranspiration.asnumpy()
        - outflow.runoff.asnumpy()
        - outflow.drainage.asnumpy()
    ) * (step.dtime / phy_const.WATER_DENSITY)
    new_state = step.new_state.vegetation
    created = _compute_storage(new_state) - _compute_storage(step.state.vegetation) - net_inflow

    # A dry soil can't supply the evapotranspiration of the energy balance
    is_dry = new_state.soil_water.asnumpy().sum(axis=1) == 0.0
    np.testing.assert_allclose(created[cells & ~is_dry], 0.0, atol=_TOLERANCE)
    assert (created[cells & is_dry] >= -_TOLERANCE).all()
