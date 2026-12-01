# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""
What the checker rejects in a declaration, and what it accepts.

The module is not named `test_*`, so pytest never runs it; mypy reads it because the
`unit_tests` directory is in `[tool.mypy] files`. Every ignore below is required, and
`warn_unused_ignores` turns an ignore that stops matching into an error, so the check runs
in both directions.
"""

from icon4py.model.common import dtype, field, places
from icon4py.model.common.dtype import Vp, Wp

from tests.common.unit_tests.utils import Pressure, Salt, Vt


def takes_cell_k_wp(field_: field.Field[Pressure, places.CellK, dtype.Float[Wp]]) -> None: ...


def takes_edge_k_half_wp(
    field_: field.Field[Pressure, places.EdgeKHalf, dtype.Float[Wp]],
) -> None: ...


def takes_cell_k_vp(field_: field.Field[Pressure, places.CellK, dtype.Float[Vp]]) -> None: ...


def accepted(
    pressure: field.Field[Pressure, places.CellK, dtype.Float[Wp]],
    edge_k_half: field.Field[Pressure, places.EdgeKHalf, dtype.Float[Wp]],
    variable_precision: field.Field[Pressure, places.CellK, dtype.Float[Vp]],
) -> None:
    takes_cell_k_wp(pressure)
    takes_edge_k_half_wp(edge_k_half)
    takes_cell_k_vp(variable_precision)


def quantity_swap(salt: field.Field[Salt, places.CellK, dtype.Float[Wp]]) -> None:
    takes_cell_k_wp(salt)  # type: ignore[arg-type]  # a `Salt`, not a `Pressure`


def place_swap(
    edge_k_half: field.Field[Pressure, places.EdgeKHalf, dtype.Float[Wp]],
) -> None:
    takes_cell_k_wp(edge_k_half)  # type: ignore[arg-type]


def precision_swap(
    variable_precision: field.Field[Pressure, places.CellK, dtype.Float[Vp]],
) -> None:
    takes_cell_k_wp(variable_precision)  # type: ignore[arg-type]


def nested_token(
    field_: field.Field[Vt, places.CellK, dtype.Float[dtype.Float[Wp]]],  # type: ignore[type-var]
) -> None: ...


def too_few_arguments(
    field_: field.Field[Vt, places.CellK],  # type: ignore[type-arg]
) -> None: ...


def too_many_arguments(
    field_: field.Field[Vt, places.CellK, dtype.Float[Wp], Vp],  # type: ignore[type-arg]
) -> None: ...


def bare_token(
    field_: field.Field[Vt, places.CellK, dtype.Float],  # type: ignore[type-arg]
) -> None: ...
