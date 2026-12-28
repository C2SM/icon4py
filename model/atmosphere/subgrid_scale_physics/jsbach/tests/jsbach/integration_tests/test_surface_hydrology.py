# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from icon4py.model.atmosphere.subgrid_scale_physics.jsbach import jsbach_states, surface_hydrology
from icon4py.model.common import dimension as dims, model_backends, type_alias as ta
from icon4py.model.testing.fixtures import backend, backend_allocator

from ..fixtures import *  # noqa: F403
from . import utils


if TYPE_CHECKING:
    import gt4py.next.typing as gtx_typing

    from icon4py.model.common.decomposition import definitions as decomposition
    from icon4py.model.common.grid import icon as icon_grid_
    from icon4py.model.testing import definitions, serialbox as sb


def _construct_section(
    *,
    icon_grid: icon_grid_.IconGrid,
    experiment: definitions.Experiment,
    backend: model_backends.BackendLike,
) -> surface_hydrology.SurfaceHydrology:
    config = experiment.config.jsbach
    assert config is not None
    return surface_hydrology.SurfaceHydrology(
        grid=icon_grid, num_layers=utils.NUM_LAYERS, config=config, backend=backend
    )


@pytest.mark.datatest
@pytest.mark.parametrize("experiment_description, date, initial_call", utils.STEPS)
def test_surface_hydrology_run_vegetation(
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
    step = {"date": date, "tile": "veg", "initial_call": initial_call}
    entry = data_provider.from_savepoint_jsbach_entry(**step)
    reference = data_provider.from_savepoint_jsbach_surface_hydrology_exit(**step)
    new_state = utils.allocate(jsbach_states.VegetationState, icon_grid, backend_allocator)
    surface_water = utils.allocate(
        jsbach_states.VegetationSurfaceWater, icon_grid, backend_allocator
    )

    _construct_section(icon_grid=icon_grid, experiment=experiment, backend=backend).run_vegetation(
        forcing=utils.construct_forcing(entry),
        parameters=utils.construct_vegetation_parameters(entry),
        phenology=utils.construct_phenology(
            data_provider.from_savepoint_jsbach_phenology_exit(**step)
        ),
        soil_properties=utils.construct_soil_properties(
            data_provider.from_savepoint_jsbach_soil_properties_exit(**step)
        ),
        fractions=utils.construct_vegetation_fractions(
            data_provider.from_savepoint_jsbach_wet_fractions_exit(**step, pass_number=1)
        ),
        fluxes=utils.construct_vegetation_fluxes(
            data_provider.from_savepoint_jsbach_evaporation_exit(**step),
            data_provider.from_savepoint_jsbach_heat_fluxes_exit(**step),
        ),
        balance=utils.construct_land_balance(
            data_provider.from_savepoint_jsbach_energy_balance_exit(**step),
            data_provider.from_savepoint_jsbach_temperature_exit(**step),
        ),
        state=utils.construct_vegetation_state(entry),
        dtime=ta.wpfloat(entry.get_metadata("dtime")["dtime"]),
        new_state=new_state,
        surface_water=surface_water,
    )

    # Worst difference times 1.1, rounded up to one digit
    utils.assert_fields_on_tile(
        {
            # measured atol=1.4e-20, rtol=2.2e-16
            "weq_snow_can": (new_state.canopy_snow, reference.hydro_weq_snow_can(), 0.0, 3e-16),
            # measured atol=1.4e-20, rtol=3.8e-14
            "weq_snow_soil": (new_state.ground_snow, reference.hydro_weq_snow_soil(), 0.0, 5e-14),
            # measured atol=1.1e-13, rtol=1.8e-15
            "snow_soil_dens": (
                new_state.snow_density,
                reference.hydro_snow_soil_dens(),
                0.0,
                3e-15,
            ),
            # measured atol=2.2e-19, rtol=2.1e-14
            "wtr_skin": (new_state.skin_water, reference.hydro_wtr_skin(), 0.0, 3e-14),
            # measured atol=2.9e-14, rtol=4.2e-14
            "q_snocpymlt": (
                surface_water.canopy_snow_melt_heat,
                reference.hydro_q_snocpymlt(),
                0.0,
                5e-14,
            ),
            # Differences of terms as large as the root zone capacity
            # measured atol=1.6e-16, rtol=5.9e+02
            "runoff": (surface_water.surface_runoff, reference.hydro_runoff(), 2e-16, 0.0),
            # measured atol=1.6e-16, rtol=6.5e+02
            "infilt": (surface_water.infiltration, reference.hydro_infilt(), 2e-16, 0.0),
            # measured atol=0.0, rtol=0.0
            "evapotrans_soil": (
                surface_water.soil_evaporation,
                reference.hydro_evapotrans_soil(),
                0.0,
                0.0,
            ),
            # measured atol=2.5e-37, rtol=3.2e-14
            "evapo_deficit": (
                surface_water.evaporation_deficit,
                reference.hydro_evapo_deficit(),
                0.0,
                4e-14,
            ),
            # Zero up to rounding where all the heat melts snow
            # measured atol=1.1e-10, rtol=1.0
            "le_pc_remain": (
                surface_water.residual_phase_change_heat,
                reference.hydro_le_pc_remain(),
                2e-10,
                0.0,
            ),
        },
        tile_fraction=entry.tile_fract(),
        owner_mask=decomposition_info.owner_mask(dims.CellDim),
    )


@pytest.mark.datatest
@pytest.mark.parametrize("experiment_description, date, initial_call", utils.STEPS)
def test_surface_hydrology_run_glacier(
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
    entry = data_provider.from_savepoint_jsbach_entry(**step)
    reference = data_provider.from_savepoint_jsbach_surface_hydrology_exit(**step)
    new_state = utils.allocate(jsbach_states.GlacierState, icon_grid, backend_allocator)
    runoff = utils.allocate(jsbach_states.SurfaceRunoff, icon_grid, backend_allocator)

    _construct_section(icon_grid=icon_grid, experiment=experiment, backend=backend).run_glacier(
        forcing=utils.construct_forcing(entry),
        fluxes=utils.construct_surface_fluxes(
            data_provider.from_savepoint_jsbach_evaporation_exit(**step),
            data_provider.from_savepoint_jsbach_heat_fluxes_exit(**step),
        ),
        balance=utils.construct_land_balance(
            data_provider.from_savepoint_jsbach_energy_balance_exit(**step),
            data_provider.from_savepoint_jsbach_temperature_exit(**step),
        ),
        state=utils.construct_glacier_state(entry),
        dtime=ta.wpfloat(entry.get_metadata("dtime")["dtime"]),
        new_state=new_state,
        runoff=runoff,
    )

    # Worst difference times 1.1, rounded up to one digit
    utils.assert_fields_on_tile(
        {
            # measured atol=0.0, rtol=0.0
            "weq_glac": (new_state.glacier_water, reference.hydro_weq_glac(), 0.0, 0.0),
            # measured atol=5.4e-20, rtol=9.3e-15
            "runoff": (runoff.runoff, reference.hydro_runoff(), 0.0, 2e-14),
        },
        tile_fraction=entry.tile_fract(),
        owner_mask=decomposition_info.owner_mask(dims.CellDim),
    )


@pytest.mark.datatest
@pytest.mark.parametrize("experiment_description, date, initial_call", utils.STEPS)
def test_surface_hydrology_run_lake(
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
    reference = data_provider.from_savepoint_jsbach_surface_hydrology_exit(**step)
    runoff = utils.allocate(jsbach_states.SurfaceRunoff, icon_grid, backend_allocator)

    _construct_section(icon_grid=icon_grid, experiment=experiment, backend=backend).run_lake(
        forcing=utils.construct_forcing(entry),
        fluxes=utils.construct_lake_fluxes(
            data_provider.from_savepoint_jsbach_evaporation_exit(**step),
            data_provider.from_savepoint_jsbach_heat_fluxes_exit(**step),
        ),
        runoff=runoff,
    )

    # Worst difference times 1.1, rounded up to one digit
    utils.assert_fields_on_tile(
        {
            # measured atol=0.0, rtol=0.0
            "runoff": (runoff.runoff, reference.hydro_runoff(), 0.0, 0.0)
        },
        tile_fraction=entry.tile_fract(),
        owner_mask=decomposition_info.owner_mask(dims.CellDim),
    )
