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

import pytest

from icon4py.model.atmosphere.subgrid_scale_physics.jsbach import jsbach_states, soil_energy
from icon4py.model.common import dimension as dims, model_backends, type_alias as ta
from icon4py.model.testing.fixtures import backend, backend_allocator

from ..fixtures import *  # noqa: F403
from . import utils


if TYPE_CHECKING:
    import gt4py.next as gtx
    import gt4py.next.typing as gtx_typing

    from icon4py.model.common.decomposition import definitions as decomposition
    from icon4py.model.common.grid import icon as icon_grid_
    from icon4py.model.testing import serialbox as sb


def _land_fields(
    new_state: jsbach_states.LandState, reference: sb.JsbachSoilEnergyExitSavepoint
) -> dict[str, tuple[gtx.Field, gtx.Field, float, float]]:
    # Worst difference of both tiles times 1.1, rounded up to one digit
    return {
        # measured atol=5.7e-14, rtol=2.2e-16
        "t_soil_sl": (new_state.soil_temperature, reference.sse_t_soil_sl(), 0.0, 3e-16),
        # measured atol=1.7e-13, rtol=5.9e-16
        "t_soil_acoef": (
            new_state.soil_temperature_acoef,
            reference.sse_t_soil_acoef(),
            0.0,
            7e-16,
        ),
        # measured atol=2.2e-18, rtol=1.5e-15
        "t_soil_bcoef": (
            new_state.soil_temperature_bcoef,
            reference.sse_t_soil_bcoef(),
            0.0,
            2e-15,
        ),
        # A small difference of two temperatures
        # measured atol=1.3e-12, rtol=1.6e+02
        "grnd_hflx": (new_state.ground_heat_flux, reference.sse_grnd_hflx(), 2e-12, 0.0),
        # measured atol=8.7e-11, rtol=6.3e-16
        "hcap_grnd": (new_state.ground_heat_capacity, reference.sse_hcap_grnd(), 0.0, 7e-16),
    }


@pytest.mark.datatest
@pytest.mark.parametrize("experiment_description, date, initial_call", utils.STEPS)
def test_soil_energy_run_glacier(
    *,
    data_provider: sb.IconSerialDataProvider,
    decomposition_info: decomposition.DecompositionInfo,
    icon_grid: icon_grid_.IconGrid,
    backend: model_backends.BackendLike,
    backend_allocator: gtx_typing.Allocator,
    date: str,
    initial_call: bool,
) -> None:
    step = {"date": date, "tile": "glac", "initial_call": initial_call}
    entry = data_provider.from_savepoint_jsbach_entry(**step)
    reference = data_provider.from_savepoint_jsbach_soil_energy_exit(**step)
    new_state = utils.allocate(jsbach_states.GlacierState, icon_grid, backend_allocator)
    metadata = entry.get_metadata("dtime", "is_first_step")

    soil_energy.SoilEnergy(
        grid=icon_grid, soil_layers=utils.construct_soil_layers(entry), backend=backend
    ).run_glacier(
        balance=utils.construct_land_balance(
            data_provider.from_savepoint_jsbach_energy_balance_exit(**step),
            data_provider.from_savepoint_jsbach_temperature_exit(**step),
        ),
        state=utils.construct_glacier_state(entry),
        new_state=new_state,
        dtime=ta.wpfloat(metadata["dtime"]),
        is_first_step=metadata["is_first_step"],
    )

    utils.assert_fields_on_tile(
        _land_fields(new_state, reference),
        tile_fraction=entry.tile_fract(),
        owner_mask=decomposition_info.owner_mask(dims.CellDim),
    )


@pytest.mark.datatest
@pytest.mark.parametrize("experiment_description, date, initial_call", utils.STEPS)
def test_soil_energy_run_vegetation(
    *,
    data_provider: sb.IconSerialDataProvider,
    decomposition_info: decomposition.DecompositionInfo,
    icon_grid: icon_grid_.IconGrid,
    backend: model_backends.BackendLike,
    backend_allocator: gtx_typing.Allocator,
    date: str,
    initial_call: bool,
) -> None:
    step = {"date": date, "tile": "veg", "initial_call": initial_call}
    entry = data_provider.from_savepoint_jsbach_entry(**step)
    hydrology = data_provider.from_savepoint_jsbach_surface_hydrology_exit(**step)
    fractions = data_provider.from_savepoint_jsbach_wet_fractions_exit(**step, pass_number=2)
    reference = data_provider.from_savepoint_jsbach_soil_energy_exit(**step)
    new_state = dataclasses.replace(
        utils.allocate(jsbach_states.VegetationState, icon_grid, backend_allocator),
        ground_snow=hydrology.hydro_weq_snow_soil(),
        snow_density=hydrology.hydro_snow_soil_dens(),
        ground_snow_fraction=fractions.hydro_fract_snow_soil(),
    )
    water_phases = utils.allocate(jsbach_states.SoilWaterPhases, icon_grid, backend_allocator)
    metadata = entry.get_metadata("dtime", "is_first_step")

    soil_energy.SoilEnergy(
        grid=icon_grid, soil_layers=utils.construct_soil_layers(entry), backend=backend
    ).run_vegetation(
        parameters=utils.construct_vegetation_parameters(entry),
        soil_properties=utils.construct_soil_properties(
            data_provider.from_savepoint_jsbach_soil_properties_exit(**step)
        ),
        balance=utils.construct_land_balance(
            data_provider.from_savepoint_jsbach_energy_balance_exit(**step),
            data_provider.from_savepoint_jsbach_temperature_exit(**step),
        ),
        surface_water=utils.construct_vegetation_surface_water(hydrology),
        state=utils.construct_vegetation_state(entry),
        new_state=new_state,
        water_phases=water_phases,
        dtime=ta.wpfloat(metadata["dtime"]),
        is_first_step=metadata["is_first_step"],
    )

    utils.assert_fields_on_tile(
        _land_fields(new_state, reference)
        | {
            # measured atol=5.7e-14, rtol=4.4e-16
            "snow_depth_sl": (
                new_state.snow_layer_thickness,
                reference.sse_snow_depth_sl(),
                0.0,
                5e-16,
            ),
            # measured atol=5.7e-14, rtol=2.2e-16
            "t_snow": (new_state.snow_temperature, reference.sse_t_snow(), 0.0, 3e-16),
            # measured atol=1.7e-13, rtol=6.6e-16
            "t_snow_acoef": (
                new_state.snow_temperature_acoef,
                reference.sse_t_snow_acoef(),
                0.0,
                8e-16,
            ),
            # measured atol=1.4e-17, rtol=1.5e-15
            "t_snow_bcoef": (
                new_state.snow_temperature_bcoef,
                reference.sse_t_snow_bcoef(),
                0.0,
                2e-15,
            ),
            # measured atol=3.6e-16, rtol=1.5e-13
            "wtr_soil_sl": (water_phases.soil_water, reference.hydro_wtr_soil_sl(), 4e-16, 0.0),
            # measured atol=3.8e-16, rtol=5.0e-14
            "ice_soil_sl": (water_phases.soil_ice, reference.hydro_ice_soil_sl(), 5e-16, 0.0),
            # measured atol=2.7e-16, rtol=1.6e-14
            "wtr_soil_pot_scool_sl": (
                new_state.max_supercooled_water,
                reference.hydro_wtr_soil_pot_scool_sl(),
                4e-16,
                0.0,
            ),
            # One unit in the last place of the soil temperature changes this heat by 5e-9
            # measured atol=3.6e-09, rtol=5.4e+02
            "le_pc_remain": (
                new_state.residual_phase_change_heat,
                reference.hydro_le_pc_remain(),
                4e-9,
                0.0,
            ),
        },
        tile_fraction=entry.tile_fract(),
        owner_mask=decomposition_info.owner_mask(dims.CellDim),
    )
