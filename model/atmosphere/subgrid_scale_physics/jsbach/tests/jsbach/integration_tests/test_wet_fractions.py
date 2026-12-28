# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import numpy as np
import pytest

from icon4py.model.atmosphere.subgrid_scale_physics.jsbach import jsbach_states, wet_fractions
from icon4py.model.common import dimension as dims, model_backends, type_alias as ta
from icon4py.model.testing.fixtures import backend, backend_allocator

from ..fixtures import *  # noqa: F403
from . import utils


if TYPE_CHECKING:
    import gt4py.next.typing as gtx_typing

    from icon4py.model.common.decomposition import definitions as decomposition
    from icon4py.model.common.grid import icon as icon_grid_
    from icon4py.model.testing import definitions, serialbox as sb


@pytest.mark.datatest
@pytest.mark.parametrize("experiment_description, date, initial_call", utils.STEPS)
@pytest.mark.parametrize("pass_number", [1, 2])
def test_wet_fractions_run_vegetation(
    *,
    data_provider: sb.IconSerialDataProvider,
    decomposition_info: decomposition.DecompositionInfo,
    icon_grid: icon_grid_.IconGrid,
    experiment: definitions.Experiment,
    backend: model_backends.BackendLike,
    backend_allocator: gtx_typing.Allocator,
    date: str,
    initial_call: bool,
    pass_number: int,
) -> None:
    step = {"date": date, "tile": "veg", "initial_call": initial_call}
    entry = data_provider.from_savepoint_jsbach_entry(**step)
    reference = data_provider.from_savepoint_jsbach_wet_fractions_exit(
        **step, pass_number=pass_number
    )
    state = utils.construct_vegetation_state(entry)
    water_state = state
    if pass_number == 2:
        hydrology = data_provider.from_savepoint_jsbach_surface_hydrology_exit(**step)
        water_state = dataclasses.replace(
            state,
            skin_water=hydrology.hydro_wtr_skin(),
            canopy_snow=hydrology.hydro_weq_snow_can(),
            ground_snow=hydrology.hydro_weq_snow_soil(),
        )
    fractions = utils.allocate(jsbach_states.VegetationFractions, icon_grid, backend_allocator)
    config = experiment.config.jsbach
    assert config is not None

    wet_fractions.WetFractions(grid=icon_grid, config=config, backend=backend).run_vegetation(
        forcing=utils.construct_forcing(entry),
        parameters=utils.construct_vegetation_parameters(entry),
        phenology=utils.construct_phenology(
            data_provider.from_savepoint_jsbach_phenology_exit(**step)
        ),
        exchange=utils.construct_surface_exchange(
            data_provider.from_savepoint_jsbach_surface_layer_exit(**step), entry.turb_rough_m()
        ),
        state=state,
        water_state=water_state,
        dtime=ta.wpfloat(entry.get_metadata("dtime")["dtime"]),
        fractions=fractions,
    )

    # Worst difference times 1.1, rounded up to one digit
    utils.assert_fields_on_tile(
        {
            # measured atol=2.2e-16, rtol=6.1e-16
            "fract_snow": (fractions.ground_snow, reference.hydro_fract_snow(), 0.0, 7e-16),
            # measured atol=2.2e-16, rtol=6.1e-16
            "fract_snow_soil": (
                fractions.ground_snow,
                reference.hydro_fract_snow_soil(),
                0.0,
                7e-16,
            ),
            # measured atol=1.1e-16, rtol=4.0e-16
            "fract_snow_can": (fractions.canopy_snow, reference.hydro_fract_snow_can(), 0.0, 5e-16),
            # measured atol=2.2e-16, rtol=9.8e-14
            "fract_skin": (fractions.skin_water, reference.hydro_fract_skin(), 0.0, 2e-13),
            # measured atol=2.2e-16, rtol=9.8e-14
            "fract_wet": (fractions.skin_water, reference.hydro_fract_wet(), 0.0, 2e-13),
        },
        tile_fraction=entry.tile_fract(),
        owner_mask=decomposition_info.owner_mask(dims.CellDim),
    )


@pytest.mark.datatest
@pytest.mark.parametrize("experiment_description, date, initial_call", utils.STEPS)
def test_wet_fractions_run_glacier(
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
    step = {"date": date, "tile": "glac", "initial_call": initial_call}
    reference = data_provider.from_savepoint_jsbach_wet_fractions_exit(**step, pass_number=2)
    new_state = utils.allocate(jsbach_states.GlacierState, icon_grid, backend_allocator)
    config = experiment.config.jsbach
    assert config is not None

    wet_fractions.WetFractions(grid=icon_grid, config=config, backend=backend).run_glacier(
        new_state=new_state
    )

    on_tile = decomposition_info.owner_mask(dims.CellDim) & (
        data_provider.from_savepoint_jsbach_entry(**step).tile_fract().asnumpy() > 0.0
    )
    np.testing.assert_array_equal(
        new_state.ground_snow_fraction.asnumpy()[on_tile],
        reference.hydro_fract_snow_soil().asnumpy()[on_tile],
    )


@pytest.mark.datatest
@pytest.mark.parametrize("experiment_description, date, initial_call", utils.STEPS)
def test_wet_fractions_run_lake(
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
    step = {"date": date, "tile": "lake", "initial_call": initial_call}
    entry = data_provider.from_savepoint_jsbach_entry(**step)
    reference = data_provider.from_savepoint_jsbach_wet_fractions_exit(**step, pass_number=1)
    fractions = utils.allocate(jsbach_states.LakeFractions, icon_grid, backend_allocator)
    config = experiment.config.jsbach
    assert config is not None

    wet_fractions.WetFractions(grid=icon_grid, config=config, backend=backend).run_lake(
        state=utils.construct_lake_state(entry), fractions=fractions
    )

    # Worst difference times 1.1, rounded up to one digit
    utils.assert_fields_on_tile(
        {
            # measured atol=8.1e-28, rtol=1.3e-16
            "fract_snow_lice": (
                fractions.ice_snow,
                reference.hydro_fract_snow_lice(),
                0.0,
                2e-16,
            ),
        },
        tile_fraction=entry.tile_fract(),
        owner_mask=decomposition_info.owner_mask(dims.CellDim),
    )
