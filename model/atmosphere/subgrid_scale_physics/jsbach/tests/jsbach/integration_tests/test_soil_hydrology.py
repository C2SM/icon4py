# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
from __future__ import annotations

from typing import TYPE_CHECKING

import gt4py.next as gtx
import numpy as np
import pytest

from icon4py.model.atmosphere.subgrid_scale_physics.jsbach import jsbach_states, soil_hydrology
from icon4py.model.common import constants, dimension as dims, model_backends, type_alias as ta
from icon4py.model.testing import test_utils
from icon4py.model.testing.fixtures import backend, backend_allocator

from ..fixtures import *  # noqa: F403
from . import utils


if TYPE_CHECKING:
    import gt4py.next.typing as gtx_typing

    from icon4py.model.common.decomposition import definitions as decomposition
    from icon4py.model.common.grid import icon as icon_grid_
    from icon4py.model.testing import definitions, serialbox as sb


def _compute_column_water(soil_water: gtx.Field, soil_ice: gtx.Field) -> np.ndarray:
    ice_to_water = constants.ICE_DENSITY / constants.WATER_DENSITY
    return (soil_water.asnumpy() + soil_ice.asnumpy() * ice_to_water).sum(axis=1)


@pytest.mark.datatest
@pytest.mark.parametrize("experiment_description, date, initial_call", utils.STEPS)
def test_soil_hydrology(
    *,
    data_provider: sb.IconSerialDataProvider,
    grid_savepoint: sb.IconGridSavepoint,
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
    soil_energy_exit = data_provider.from_savepoint_jsbach_soil_energy_exit(**step)
    reference = data_provider.from_savepoint_jsbach_soil_hydrology_exit(**step)
    surface_water = utils.construct_vegetation_surface_water(
        data_provider.from_savepoint_jsbach_surface_hydrology_exit(**step)
    )
    water_phases = utils.construct_soil_water_phases(soil_energy_exit)
    transpiration = data_provider.from_savepoint_jsbach_evaporation_exit(
        **step
    ).hydro_transpiration()
    dtime = ta.wpfloat(entry.get_metadata("dtime")["dtime"])
    new_state = utils.allocate(jsbach_states.VegetationState, icon_grid, backend_allocator)
    drainage = utils.allocate(jsbach_states.VegetationDrainage, icon_grid, backend_allocator)
    config = experiment.config.jsbach
    assert config is not None

    soil_hydrology.SoilHydrology(
        grid=icon_grid, config=config, num_layers=utils.NUM_LAYERS, backend=backend
    ).run(
        parameters=utils.construct_vegetation_parameters(entry),
        soil_properties=utils.construct_soil_properties(
            data_provider.from_savepoint_jsbach_soil_properties_exit(**step)
        ),
        surface_water=surface_water,
        water_phases=water_phases,
        max_supercooled_water=soil_energy_exit.hydro_wtr_soil_pot_scool_sl(),
        transpiration=transpiration,
        dtime=dtime,
        new_state=new_state,
        drainage=drainage,
    )

    # ICON has multiplied it by the area of the tile
    tile_area = entry.tile_fract().asnumpy() * grid_savepoint.cell_areas().asnumpy()
    transport_residual = gtx.as_field(
        (dims.CellDim,),
        reference.hydro_wtr_soilhyd_res().asnumpy() / np.where(tile_area > 0.0, tile_area, 1.0),
        allocator=backend_allocator,
    )
    # Worst difference times 1.1, rounded up to one digit. The drainage takes up the rounding error
    # of the transport, about 1e-15 m, which is 1e-12 kg/(m^2 s) with `dtime` of 1 s.
    utils.assert_fields_on_tile(
        {
            # measured atol=1.1e-15, rtol=1.6e+00
            "wtr_soil_sl": (new_state.soil_water, reference.hydro_wtr_soil_sl(), 2e-15, 0.0),
            # measured atol=0.0e+00, rtol=0.0e+00
            "ice_soil_sl": (new_state.soil_ice, reference.hydro_ice_soil_sl(), 0.0, 0.0),
            # measured atol=6.9e-17, rtol=2.0e-11
            "runoff": (drainage.runoff, reference.hydro_runoff(), 8e-17, 0.0),
            # measured atol=8.9e-13, rtol=1.0e+00
            "drainage": (drainage.drainage, reference.hydro_drainage(), 1e-12, 0.0),
            # measured atol=1.4e-15, rtol=1.6e+08
            "wtr_soilhyd_res": (drainage.transport_residual, transport_residual, 2e-15, 0.0),
        },
        tile_fraction=entry.tile_fract(),
        owner_mask=decomposition_info.owner_mask(dims.CellDim),
    )

    # Water in the column in kg/m^2, all outputs together have to balance the inputs
    evapotranspiration = surface_water.soil_evaporation.asnumpy()
    transpiration_flux = transpiration.asnumpy()
    demand = np.minimum(evapotranspiration - transpiration_flux, 0.0) + np.minimum(
        transpiration_flux, 0.0
    )
    inflow = constants.WATER_DENSITY * (
        surface_water.infiltration.asnumpy() + surface_water.surface_runoff.asnumpy()
    )
    outflow = drainage.runoff.asnumpy() + drainage.drainage.asnumpy() - demand
    compared = decomposition_info.owner_mask(dims.CellDim) & (entry.tile_fract().asnumpy() > 0.0)
    column_water = constants.WATER_DENSITY * _compute_column_water(
        new_state.soil_water, new_state.soil_ice
    )
    # An empty column cannot meet the demand, and ICON drops the rest
    expected_column_water = np.maximum(
        constants.WATER_DENSITY
        * _compute_column_water(water_phases.soil_water, water_phases.soil_ice)
        + inflow
        - outflow * dtime,
        0.0,
    )
    # measured rtol=5.6e-16
    test_utils.assert_dallclose(
        column_water[compared],
        expected_column_water[compared],
        atol=0.0,
        rtol=7e-16,
        err_msg="water balance",
    )
