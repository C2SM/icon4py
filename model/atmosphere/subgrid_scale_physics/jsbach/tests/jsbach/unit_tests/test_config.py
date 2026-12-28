# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import pytest

from icon4py.model.atmosphere.subgrid_scale_physics.jsbach import config as jsbach_config
from icon4py.model.common.config import config_io


def _config(**overrides: object) -> jsbach_config.JsbachConfig:
    kwargs: dict[str, object] = dict(
        phenology_scheme="climatology",
        use_soil_texture=True,
        use_organic_soil=False,
        use_simple_vegetation_albedo=True,
    )
    return jsbach_config.JsbachConfig(**(kwargs | overrides))  # type: ignore[arg-type]


def test_config_coerces_enums() -> None:
    config = _config(soil_hydraulic_model=1)
    assert config.phenology_scheme is jsbach_config.PhenologyScheme.CLIMATOLOGY
    assert config.soil_hydraulic_model is jsbach_config.SoilHydraulicModel.VAN_GENUCHTEN


@pytest.mark.parametrize(
    "name, value",
    [
        ("soil_hydraulic_model", 2),
        ("soil_interface_mean", 2),
        ("hydrological_scale", 2),
        ("phenology_scheme", "logrop"),
        ("use_lakes", False),
        ("use_skin_temperature", True),
        ("use_organic_soil", True),
        ("use_ponds", True),
        ("use_soil_freezing", False),
        ("use_simple_vegetation_albedo", False),
        ("wilting_soil_water_fraction", 0.8),
    ],
)
def test_config_rejects_what_is_not_ported(name: str, value: object) -> None:
    with pytest.raises(ValueError, match=name):
        _config(**{name: value})


def test_config_round_trips_through_config_io() -> None:
    config = _config(lake_mixed_layer_depth=5.0)
    unstructured = config_io.CONV.unstructure(config)
    assert config_io.CONV.structure(unstructured, jsbach_config.JsbachConfig) == config
