# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
"""Helpers for the references of the stencil tests."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from icon4py.model.common import constants, dimension as dims, type_alias as ta


if TYPE_CHECKING:
    import gt4py.next as gtx

    from icon4py.model.common.grid import base
    from icon4py.model.testing import stencil_tests


def construct_cell_fields(
    data_alloc: stencil_tests.DataAllocationWrapper,
    grid: base.Grid,
    names: tuple[str, ...],
    cases: list[tuple[float, ...]],
) -> dict[str, gtx.Field]:
    """Repeat the `cases`, one per cell, so that all of them are inside `1:num_cells - 1`."""
    assert len(cases) <= grid.num_cells - 2
    values = np.roll(np.resize(np.array(cases), (grid.num_cells, len(names))), 1, axis=0)
    return {
        name: data_alloc.as_field(values[:, i].astype(ta.wpfloat), dims.CellDim)
        for i, name in enumerate(names)
    }


def qsat_water(temperature: np.ndarray, pressure: np.ndarray) -> np.ndarray:
    """Port of `qsat_water` in `mo_phy_schemes.f90`."""
    return _specific_humidity(_sat_pres(temperature, 17.269, 35.86), pressure)


def qsat_ice(temperature: np.ndarray, pressure: np.ndarray) -> np.ndarray:
    """Port of `qsat_ice` in `mo_phy_schemes.f90`."""
    return _specific_humidity(_sat_pres(temperature, 21.875, 7.66), pressure)


def _sat_pres(temperature: np.ndarray, a: float, b: float) -> np.ndarray:
    return 610.78 * np.exp(a * (temperature - 273.15) / (temperature - b))


def _specific_humidity(vapor_pressure: np.ndarray, pressure: np.ndarray) -> np.ndarray:
    return (
        constants.RD_O_RV * vapor_pressure / (pressure - (1.0 - constants.RD_O_RV) * vapor_pressure)
    )


def random_array(
    data_alloc: stencil_tests.DataAllocationWrapper, size: int, low: float, high: float
) -> np.ndarray:
    return data_alloc.rng.uniform(low, high, size).astype(ta.wpfloat)


def fraction_array(data_alloc: stencil_tests.DataAllocationWrapper, size: int) -> np.ndarray:
    """Return random fractions with some cells at exactly 0 and 1."""
    fraction = random_array(data_alloc, size, 0.0, 1.0)
    fraction[::4] = 0.0
    fraction[1::4] = 1.0
    return fraction
