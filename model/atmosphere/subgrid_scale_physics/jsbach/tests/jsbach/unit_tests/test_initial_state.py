# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""Branches of the initialization that the data does not reach, with values from the Fortran."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from icon4py.model.atmosphere.subgrid_scale_physics.jsbach import initial_state
from icon4py.model.common import constants as phy_const


def _construct_texture(*, sand: float, silt: float, clay: float) -> initial_state.SoilTexture:
    sand_, silt_, clay_ = (np.array([value]) for value in (sand, silt, clay))
    return initial_state.SoilTexture(
        sand=sand_, silt=silt_, clay=clay_, deep_sand=sand_, deep_silt=silt_, deep_clay=clay_
    )


@pytest.mark.parametrize(
    "sand, silt, clay, expected",
    [
        (1.0, 0.0, 0.0, 0.364),
        (0.5, 0.0, 0.5, 0.4355),
        (0.0, 0.0, 0.0, 0.364),
        (1.0, 1.0, 1.0, 0.507),
    ],
    ids=["sand", "mixture", "below_minimum", "above_maximum"],
)
def test_compute_from_texture(sand: float, silt: float, clay: float, expected: float) -> None:
    porosity = initial_state._compute_from_texture(
        _construct_texture(sand=sand, silt=silt, clay=clay), initial_state._POROSITY, np
    )

    np.testing.assert_allclose(porosity, expected, rtol=1e-15)


def test_compute_steepness() -> None:
    # 64 latitudes, which makes the largest deviation 1000 m
    characteristic_length = math.pi * phy_const.EARTH_RADIUS / 64.5

    steepness = initial_state._compute_steepness(
        np.array([0.0, 100.0, 600.0, 1.0e4]), characteristic_length=characteristic_length, xp=np
    )

    np.testing.assert_allclose(steepness, [0.01, 0.01, 500.0 / 1600.0, 0.5], rtol=1e-15)


def test_distribute_over_layers() -> None:
    layers = initial_state._distribute_over_layers(
        np.array([0.0, 0.5, 1.0, 2.5, 9.0]), np.array([1.0, 2.0]), np
    )

    np.testing.assert_array_equal(
        layers, [[0.0, 0.0], [0.5, 0.0], [1.0, 0.0], [1.0, 1.5], [1.0, 2.0]]
    )


def test_interpolate_to_soil_layers() -> None:
    ifs_values = np.array([[1.0, 2.0, 3.0, 4.0]])

    values = initial_state._interpolate_to_soil_layers(ifs_values, np.array([0.07, 0.93, 4.0]), np)

    # The second IFS layer starts with the soil layer, the third one lies in it
    weight = (0.28 - 0.07) / 0.93
    np.testing.assert_allclose(
        values, [[1.0, (weight * 2.0 + 3.0) / (weight + 1.0), 4.0]], rtol=1e-14
    )


def _compute_soil_water_and_ice(
    *, soil_moisture_index: float, temperature: float, matric_potential: float
) -> tuple[float, float]:
    parameters = {
        "soil_layer_thickness": np.array([[0.5]]),
        "porosity": np.array([0.4]),
        "field_capacity": np.array([0.3]),
        "wilting_point": np.array([0.1]),
        "saturated_matric_potential": np.array([matric_potential]),
        "clapp_hornberger_exponent": np.array([4.0]),
        "dry_soil_heat_capacity": np.array([2.0e6]),
    }
    water, ice = initial_state._compute_soil_water_and_ice(
        soil_moisture_index=np.array([[soil_moisture_index]]),
        temperature=np.array([[temperature]]),
        parameters=SimpleNamespace(
            **{name: SimpleNamespace(ndarray=values) for name, values in parameters.items()}
        ),
        layer_thickness=np.array([0.5]),
        xp=np,
    )
    return water.item(), ice.item()


@pytest.mark.parametrize(
    "soil_moisture_index, expected",
    [(0.0, 0.05), (1.0, 0.15), (-9999.0, 0.1), (-999.0, 0.0), (5.0, 0.2)],
    ids=["wilting_point", "field_capacity", "missing", "no_water", "saturated"],
)
def test_soil_water_without_frost(soil_moisture_index: float, expected: float) -> None:
    water, ice = _compute_soil_water_and_ice(
        soil_moisture_index=soil_moisture_index,
        temperature=phy_const.MELTING_TEMPERATURE,
        matric_potential=-0.2,
    )

    assert water == pytest.approx(expected, rel=1e-14)
    assert ice == 0.0


def test_soil_ice_limited_by_cooling() -> None:
    water, ice = _compute_soil_water_and_ice(
        soil_moisture_index=1.0,
        temperature=phy_const.MELTING_TEMPERATURE - 5.0,
        matric_potential=-1.0e-6,
    )

    expected = 0.5 * 2.0e6 * 5.0 / (phy_const.LATENT_HEAT_FOR_FUSION * phy_const.WATER_DENSITY)
    assert ice == pytest.approx(expected, rel=1e-12)
    assert water == pytest.approx(0.15 - expected, rel=1e-12)


def test_soil_ice_limited_by_supercooled_water() -> None:
    temperature = phy_const.MELTING_TEMPERATURE - 20.0

    # Little water, so that the cooling could freeze more than there is
    water, ice = _compute_soil_water_and_ice(
        soil_moisture_index=0.0, temperature=temperature, matric_potential=-0.2
    )

    relative_potential = (
        phy_const.LATENT_HEAT_FOR_FUSION * 20.0 / (phy_const.GRAV * temperature * 0.2)
    )
    expected = 0.2 * relative_potential ** (-1.0 / 4.0)
    assert water == pytest.approx(expected, rel=1e-12)
    assert ice == pytest.approx(0.05 - expected, rel=1e-12)
