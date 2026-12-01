# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import gt4py.next as gtx
import numpy as np
import pytest

from icon4py.model.common import (
    dtype,
    field,
    places,
    quantities as qty,
    quantity,
    state,
    states,
    type_alias as ta,
    utils as common_utils,
)
from icon4py.model.common.dtype import I32, Wp
from icon4py.model.common.grid import base as base_grid

from tests.common.fixtures import grid
from tests.common.unit_tests.utils import Pressure, Salt, TendencyOfPressure, Vt


class Count(quantity.Quantity, units="1"): ...


class Flag(quantity.Quantity, units="1"): ...


class Column(state.State):
    pressure: field.Field[Pressure, places.CellK, dtype.Float[Wp]]
    salt: field.Field[Salt, places.Cell, dtype.Float[Wp]]
    dtime: float


class Tracers(state.State):
    pressure: field.Field[Pressure, places.CellK, dtype.Float[Wp]]
    salt: field.Field[Salt, places.Cell, dtype.Float[Wp]] | None = None
    vt: field.Field[Vt, places.EdgeK, dtype.Float[Wp]] | None = None


class Budget(state.State):
    pressure: field.Field[Pressure, places.CellK, dtype.Float[Wp]]
    tend_pressure: field.Field[TendencyOfPressure, places.CellK, dtype.Float[Wp]]
    salt: field.Field[Salt, places.Cell, dtype.Float[Wp]] | None = None


class Indexed(state.State):
    pressure: field.Field[Pressure, places.CellK, dtype.Float[Wp]]
    count: field.Field[Count, places.CellK, dtype.Int[I32]]
    flag: field.Field[Flag, places.Cell, dtype.Bool]


def test_allocate_takes_the_plain_leaves_by_keyword(grid: base_grid.Grid) -> None:
    column = state.allocate(Column, grid, None, dtime=60.0)
    assert column.dtime == 60.0
    assert list(state.fields(column)) == ["pressure", "salt"]
    # a plain leaf without a default must be given
    with pytest.raises(TypeError, match="dtime"):
        state.allocate(Column, grid, None)


def test_fields_of_a_kind_and_without_one(grid: base_grid.Grid) -> None:
    budget = state.allocate(Budget, grid, None)
    assert list(state.fields(budget, kind=quantity.Tendency)) == ["tend_pressure"]
    assert list(state.fields(budget, kind=Pressure)) == ["pressure"]
    assert list(state.fields(budget, exclude=quantity.Tendency)) == ["pressure", "salt"]


def test_copy_writes_the_destination_in_place(grid: base_grid.Grid) -> None:
    src = state.allocate(Tracers, grid, None, only=("vt",), fill=lambda name, _: 2.0)
    dst = state.allocate(Tracers, grid, None, only=("vt",))

    assert state.copy(src, dst) is dst

    assert dst.salt is None and dst.vt is not src.vt
    np.testing.assert_array_equal(dst.vt.asnumpy(), 2.0)  # type: ignore[union-attr]
    # a leaf present on one side only is a mismatch
    with pytest.raises(ValueError, match="present leaves must match"):
        state.copy(src, state.allocate(Tracers, grid, None))


def test_copy_of_a_kind_writes_and_compares_only_those_leaves(grid: base_grid.Grid) -> None:
    src = state.allocate(Budget, grid, None, fill=lambda name, _: 1.0)
    # `salt` is present on one side only, and not a tendency: it is not compared
    dst = state.allocate(Budget, grid, None, only=("pressure", "tend_pressure"))

    state.copy(src, dst, kind=quantity.Tendency)

    np.testing.assert_array_equal(dst.tend_pressure.asnumpy(), 1.0)
    np.testing.assert_array_equal(dst.pressure.asnumpy(), 0.0)


def test_optional_leaves_left_none_are_not_fields(grid: base_grid.Grid) -> None:
    tracers = state.allocate(Tracers, grid, allocator=None, only=("vt",))
    assert tracers.salt is None
    assert list(state.fields(tracers)) == ["pressure", "vt"]
    assert state.fields(tracers)["vt"] is tracers.vt
    assert list(state.fields(state.allocate(Tracers, grid, allocator=None))) == [
        "pressure",
        "salt",
        "vt",
    ]


def test_allocate_follows_the_declared_dims(grid: base_grid.Grid) -> None:
    class Fields(state.State):
        pressure: field.Field[Pressure, places.CellK, dtype.Float[Wp]]
        salt: field.Field[Salt, places.Cell, dtype.Float[Wp]]
        salt_pc: common_utils.PredictorCorrectorPair[
            field.Field[Salt, places.Cell, dtype.Float[Wp]]
        ]

    fields = state.allocate(Fields, grid, allocator=None, fill=lambda name, shape: float(len(name)))
    assert fields.pressure.ndarray.shape == (grid.num_cells, grid.num_levels)
    assert fields.salt.ndarray.shape == (grid.num_cells,)
    assert np.all(np.asarray(fields.salt.ndarray) == 4.0)
    # a pair gets one field per member, which `fields` skips
    assert fields.salt_pc.predictor is not fields.salt_pc.corrector
    assert np.all(np.asarray(fields.salt_pc.corrector.ndarray) == 7.0)
    assert list(state.fields(fields)) == ["pressure", "salt"]


def test_allocate_resolves_the_dtype_of_an_integer_and_a_mask_leaf(
    grid: base_grid.Grid,
) -> None:
    indexed = state.allocate(Indexed, grid, allocator=None)
    assert indexed.pressure.ndarray.dtype == np.float64
    assert indexed.count.ndarray.dtype == gtx.int32
    assert indexed.flag.ndarray.dtype == gtx.bool


def test_allocate_resolves_the_dtype_of_a_variable_precision_leaf(
    grid: base_grid.Grid, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ta, "vpfloat", gtx.float32)
    diagnostics = state.allocate(states.DycoreDiagnostics, grid, allocator=None)
    assert diagnostics.vn_on_half_levels.ndarray.dtype == np.float32
    assert diagnostics.tangential_wind.ndarray.dtype == np.float32
    assert diagnostics.perturbed_exner_at_cells_on_model_levels.ndarray.dtype == np.float64


def test_zeros_like_reads_the_declaration_of_the_leaf(
    grid: base_grid.Grid, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ta, "vpfloat", gtx.float32)
    diagnostics = state.allocate(states.DycoreDiagnostics, grid, allocator=None)
    half_levels = state.zeros_like(diagnostics, "vn_on_half_levels", grid, allocator=None)
    cfl = state.zeros_like(diagnostics, "max_vertical_cfl", grid, allocator=None)
    assert half_levels.quantity is qty.Vn
    assert half_levels.domain.dims == places.EdgeKHalf.dims
    assert half_levels.ndarray.dtype == np.float32
    assert cfl.ndarray.dtype == np.float64
