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

from icon4py.model.atmosphere.subgrid_scale_physics.jsbach import canopy, jsbach_states
from icon4py.model.common import dimension as dims, model_backends
from icon4py.model.testing.fixtures import backend, backend_allocator

from ..fixtures import *  # noqa: F403
from . import utils


if TYPE_CHECKING:
    import gt4py.next as gtx
    import gt4py.next.typing as gtx_typing

    from icon4py.model.common.decomposition import definitions as decomposition
    from icon4py.model.common.grid import icon as icon_grid_
    from icon4py.model.testing import definitions, serialbox as sb


@pytest.mark.datatest
@pytest.mark.parametrize("experiment_description, date, initial_call", utils.STEPS)
@pytest.mark.parametrize("tile", ["glac", "veg"])
def test_canopy(
    *,
    data_provider: sb.IconSerialDataProvider,
    decomposition_info: decomposition.DecompositionInfo,
    icon_grid: icon_grid_.IconGrid,
    experiment: definitions.Experiment,
    backend: model_backends.BackendLike,
    backend_allocator: gtx_typing.Allocator,
    date: str,
    initial_call: bool,
    tile: str,
) -> None:
    step = {"date": date, "tile": tile, "initial_call": initial_call}
    entry = data_provider.from_savepoint_jsbach_entry(**step)
    reference = data_provider.from_savepoint_jsbach_canopy_exit(**step)
    config = experiment.config.jsbach
    assert config is not None
    section = canopy.Canopy(
        grid=icon_grid, num_layers=utils.NUM_LAYERS, config=config, backend=backend
    )

    new_state: jsbach_states.LandState
    if tile == "glac":
        new_state = utils.allocate(jsbach_states.GlacierState, icon_grid, backend_allocator)
        section.run_glacier(new_state=new_state)
    else:
        soil_energy = data_provider.from_savepoint_jsbach_soil_energy_exit(**step)
        soil_hydrology = data_provider.from_savepoint_jsbach_soil_hydrology_exit(**step)
        soil_properties = data_provider.from_savepoint_jsbach_soil_properties_exit(**step)
        fractions = data_provider.from_savepoint_jsbach_wet_fractions_exit(**step, pass_number=2)
        phenology = data_provider.from_savepoint_jsbach_phenology_exit(**step)

        # Only the fields the section reads are not zero
        def construct[S](cls: type[S], **fields: gtx.Field) -> S:
            return dataclasses.replace(
                utils.allocate(cls, icon_grid, backend_allocator),
                **fields,
            )

        new_state = construct(
            jsbach_states.VegetationState,
            soil_water=soil_hydrology.hydro_wtr_soil_sl(),
            soil_ice=soil_hydrology.hydro_ice_soil_sl(),
            max_supercooled_water=soil_energy.hydro_wtr_soil_pot_scool_sl(),
        )
        section.run_vegetation(
            forcing=utils.construct_forcing(entry),
            parameters=utils.construct_vegetation_parameters(entry),
            state=utils.construct_vegetation_state(entry),
            phenology=jsbach_states.Phenology(
                leaf_area_index=phenology.pheno_lai(),
                vegetation_fraction=phenology.pheno_fract_fpc(),
            ),
            exchange=construct(
                jsbach_states.SurfaceExchange,
                heat_drag_coefficient=data_provider.from_savepoint_jsbach_surface_layer_exit(
                    **step
                ).turb_kh(),
            ),
            soil_properties=construct(
                jsbach_states.SoilProperties,
                porosity=soil_properties.hydro_vol_porosity_sl(),
                field_capacity=soil_properties.hydro_vol_field_cap_sl(),
                residual_water=soil_properties.hydro_vol_wres_sl(),
            ),
            balance=construct(
                jsbach_states.LandBalance,
                saturation_humidity=data_provider.from_savepoint_jsbach_energy_balance_exit(
                    **step
                ).seb_qsat_star(),
            ),
            fractions=construct(
                jsbach_states.VegetationFractions,
                ground_snow=fractions.hydro_fract_snow(),
                skin_water=fractions.hydro_fract_wet(),
            ),
            new_state=new_state,
        )

    # Worst difference times 1.1, rounded up to one digit. The canopy conductance is the logarithm
    # of a value near 1 where the leaf area is small, which has a relative error of up to 3e-13.
    fields = {
        # measured atol=3.3e-16, rtol=2.6e-13
        "fact_q_air": (new_state.air_humidity_factor, reference.turb_fact_q_air(), 4e-16, 0.0),
        # measured atol=3.3e-16, rtol=2.6e-13
        "fact_qsat_srf": (
            new_state.surface_humidity_factor,
            reference.turb_fact_qsat_srf(),
            4e-16,
            0.0,
        ),
    }
    if isinstance(new_state, jsbach_states.VegetationState):
        # measured atol=2.2e-16, rtol=2.6e-13
        fields["fact_qsat_trans_srf"] = (
            new_state.transpiration_humidity_factor,
            reference.turb_fact_qsat_trans_srf(),
            3e-16,
            0.0,
        )
    utils.assert_fields_on_tile(
        fields,
        tile_fraction=entry.tile_fract(),
        owner_mask=decomposition_info.owner_mask(dims.CellDim),
    )
