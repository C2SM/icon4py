# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Final

import numpy as np
import pytest

from icon4py.model.atmosphere.subgrid_scale_physics.jsbach import initial_state, jsbach_states
from icon4py.model.common import dimension as dims
from icon4py.model.testing import definitions
from icon4py.model.testing.fixtures import backend, backend_allocator

from ..fixtures import *  # noqa: F403
from . import utils


if TYPE_CHECKING:
    import gt4py.next as gtx
    import gt4py.next.typing as gtx_typing

    from icon4py.model.common.decomposition import definitions as decomposition
    from icon4py.model.testing import serialbox as sb


# Worst difference times 1.1, rounded up to one digit. The other fields are equal
_TOLERANCES: Final = {
    # measured atol=2.2e-16, rtol=6.2e-16
    "root_layer_thickness": (0.0, 7e-16),
    # measured atol=1.1e-16, rtol=2.7e-16
    "porosity": (0.0, 4e-16),
    # measured atol=5.6e-17, rtol=2.2e-16
    "field_capacity": (0.0, 3e-16),
    # measured atol=2.8e-17, rtol=2.3e-16
    "wilting_point": (0.0, 3e-16),
    # measured atol=1.4e-17, rtol=2.5e-16
    "residual_water": (0.0, 3e-16),
    # measured atol=3.4e-21, rtol=2.5e-16
    "saturated_conductivity": (0.0, 3e-16),
    # measured atol=1.1e-16, rtol=2.2e-16
    "saturated_matric_potential": (0.0, 3e-16),
    # measured atol=1.8e-15, rtol=2.2e-16
    "clapp_hornberger_exponent": (0.0, 3e-16),
    # measured atol=5.6e-17, rtol=2.8e-16
    "pore_size_index": (0.0, 4e-16),
    # measured atol=4.4e-16, rtol=2.7e-16
    "dry_soil_heat_conductivity": (0.0, 3e-16),
    # measured atol=5.7e-14, rtol=2.5e-16
    "soil_temperature": (0.0, 3e-16),
    # measured atol=1.0e-15, rtol=1.3e-13
    "soil_water": (2e-15, 0.0),
    # measured atol=1.0e-15, rtol=1.6e-12
    "soil_ice": (2e-15, 0.0),
}


def _assert_equal_on_tile(
    computed: object, reference: object, *, tile_fraction: gtx.Field, owner_mask: np.ndarray
) -> None:
    utils.assert_fields_on_tile(
        {
            field.name: (
                getattr(computed, field.name),
                getattr(reference, field.name),
                *_TOLERANCES.get(field.name, (0.0, 0.0)),
            )
            for field in dataclasses.fields(computed)
        },
        tile_fraction=tile_fraction,
        owner_mask=owner_mask,
    )


@pytest.mark.datatest
@pytest.mark.parametrize("experiment_description", [definitions.Experiments.EXCLAIM_UNCOUPLED_AES])
def test_tile_fractions(
    *,
    data_provider: sb.IconSerialDataProvider,
    decomposition_info: decomposition.DecompositionInfo,
    backend_allocator: gtx_typing.Allocator,
) -> None:
    entry = data_provider.from_savepoint_jsbach_init_entry()

    computed = initial_state.compute_tile_fractions(
        not_ocean_fraction=entry.file_notsea().ndarray,
        land_fraction=entry.file_fract_land().ndarray,
        lake_fraction=entry.file_fract_lake().ndarray,
        glacier_fraction=entry.file_fract_glac().ndarray,
        vegetation_fraction=entry.file_fract_veg().ndarray,
        allocator=backend_allocator,
    )

    owned = decomposition_info.owner_mask(dims.CellDim)
    for tile, name in utils.TILES.items():
        reference = data_provider.from_savepoint_jsbach_init_exit(tile=name).tile_fract()
        np.testing.assert_array_equal(
            getattr(computed, tile).asnumpy()[owned], reference.asnumpy()[owned], err_msg=tile
        )


@pytest.mark.datatest
@pytest.mark.parametrize("experiment_description", [definitions.Experiments.EXCLAIM_UNCOUPLED_AES])
def test_vegetation_parameters_and_initial_tile_states(
    *,
    data_provider: sb.IconSerialDataProvider,
    grid_savepoint: sb.IconGridSavepoint,
    decomposition_info: decomposition.DecompositionInfo,
    experiment: definitions.Experiment,
    backend_allocator: gtx_typing.Allocator,
) -> None:
    config = experiment.config.jsbach
    assert config is not None
    entry = data_provider.from_savepoint_jsbach_init_entry()
    exits = {
        tile: data_provider.from_savepoint_jsbach_init_exit(tile=name)
        for tile, name in utils.TILES.items()
    }
    soil_layers = utils.construct_soil_layers(exits["vegetation"])
    owner_mask = decomposition_info.owner_mask(dims.CellDim)

    parameters = initial_state.compute_vegetation_parameters(
        external_parameters=initial_state.ExternalParameters(
            texture=initial_state.SoilTexture(
                sand=entry.hydro_fr_sand().ndarray,
                silt=entry.hydro_fr_silt().ndarray,
                clay=entry.hydro_fr_clay().ndarray,
                deep_sand=entry.hydro_fr_sand_deep().ndarray,
                deep_silt=entry.hydro_fr_silt_deep().ndarray,
                deep_clay=entry.hydro_fr_clay_deep().ndarray,
            ),
            soil_depth=entry.hydro_soil_depth().ndarray,
            root_depth=entry.hydro_root_depth().ndarray,
            orography_stddev=entry.hydro_oro_stddev().ndarray,
            momentum_roughness_length=entry.turb_rough_m().ndarray,
            background_albedo=entry.rad_alb_background().ndarray,
            forest_fraction=entry.pheno_fract_forest().ndarray,
            max_vegetation_fraction=entry.pheno_fract_fpc_max().ndarray,
            monthly_leaf_area_index=entry.pheno_lai_mon().ndarray,
            monthly_vegetation_fraction=entry.pheno_fract_fpc_mon().ndarray,
        ),
        soil_layers=soil_layers,
        config=config,
        characteristic_length=float(grid_savepoint.mean_cell_area()) ** 0.5,
        allocator=backend_allocator,
    )
    _assert_equal_on_tile(
        parameters,
        utils.construct_vegetation_parameters(exits["vegetation"]),
        tile_fraction=exits["vegetation"].tile_fract(),
        owner_mask=owner_mask,
    )

    states = initial_state.compute_initial_tile_states(
        analysis=initial_state.IfsLandAnalysis(
            soil_temperature=entry.sse_ifs_tsoil().ndarray,
            soil_moisture_index=entry.hydro_ifs_smi_sl().ndarray,
            snow=entry.hydro_ifs_weq_snow().ndarray,
        ),
        parameters=parameters,
        soil_layers=soil_layers,
        allocator=backend_allocator,
    )
    reference = utils.construct_tile_states(exits)
    for tile, exit_ in exits.items():
        _assert_equal_on_tile(
            getattr(states, tile),
            getattr(reference, tile),
            tile_fraction=exit_.tile_fract(),
            owner_mask=owner_mask,
        )
