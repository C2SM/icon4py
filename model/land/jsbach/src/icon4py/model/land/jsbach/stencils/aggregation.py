# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""Tile aggregation: the weighted-by-fraction average a parent tile carries.

JSBACH runs a process on the leaves of a tile subtree and the parent holds the
fraction-weighted mean of its children (`Aggregate_weighted_by_fract_2d/3d`,
mo_jsb_tile_class.f90:879-1215). That average is not layout bookkeeping -- it is
what makes the grid-box value conserve, so it ports as a first-class operator
rather than being folded into a test helper.

For SSE under `jsbach_lite` + tmx the subtree is

    land ─┬─ glac
          └─ veg

with SSE registered `ON_LEAFS_` on `land` (mo_jsb_model_usecases.f90:196), so the
aggregation has exactly two children and the operators here take two. The Fortran
is written for N; what N > 2 would change is the length of the sum, not its shape.
"""

import gt4py.next as gtx
from gt4py.next.ffront.fbuiltins import broadcast, where

from icon4py.model.common import dimension as dims, field_type_aliases as fa, type_alias as ta
from icon4py.model.common.type_alias import wpfloat


@gtx.field_operator
def _aggregate_weighted_by_fract(
    child_first: fa.CellKField[ta.wpfloat],
    child_second: fa.CellKField[ta.wpfloat],
    fract_first: fa.CellField[ta.wpfloat],
    fract_second: fa.CellField[ta.wpfloat],
    parent: fa.CellKField[ta.wpfloat],
) -> fa.CellKField[ta.wpfloat]:
    fract_first_k = broadcast(fract_first, (dims.CellDim, dims.KDim))
    fract_second_k = broadcast(fract_second, (dims.CellDim, dims.KDim))
    # Summed in the Fortran's order, which is the tile tree's sibling order, because
    # the order decides the last bit: `data_sum` accumulates over children in the
    # `DO i = 1, no_children` of Aggregate_weighted_by_fract_3d.
    fract_sum = fract_first_k + fract_second_k
    data_sum = fract_first_k * child_first + fract_second_k * child_second
    # Where no child covers the cell the Fortran leaves the parent untouched (the
    # `IF (fract_sum > 0)` guard), so the old value passes through rather than a zero
    # or a NaN. Dividing by a substituted 1.0 there keeps the discarded branch from
    # manufacturing an Inf; the value is thrown away either way.
    covered = fract_sum > wpfloat("0.0")
    return where(covered, data_sum / where(covered, fract_sum, wpfloat("1.0")), parent)


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def aggregate_weighted_by_fract(
    child_first: fa.CellKField[ta.wpfloat],
    child_second: fa.CellKField[ta.wpfloat],
    fract_first: fa.CellField[ta.wpfloat],
    fract_second: fa.CellField[ta.wpfloat],
    parent: fa.CellKField[ta.wpfloat],
    aggregated: fa.CellKField[ta.wpfloat],
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
    vertical_start: gtx.int32,
    vertical_end: gtx.int32,
):
    """Fraction-weighted mean of a layered variable over two child tiles.

        aggregated(j,k) = (f1(j)*v1(j,k) + f2(j)*v2(j,k)) / (f1(j) + f2(j))

    where f1 + f2 > 0, and `parent(j,k)` unchanged where it is not.

    The fractions are relative to the grid box, not to the parent
    (mo_jsb_tile_class.f90:104), which is what the aggregator sums over its
    children -- so the denominator is the parent's own covered fraction, not 1.

    Args:
        child_first:  variable on the first child tile in sibling order (`glac`)
        child_second: variable on the second child tile (`veg`)
        fract_first:  grid-box fraction of the first child [-]
        fract_second: grid-box fraction of the second child [-]
        parent:       the parent's current value, kept where no child covers the cell
        aggregated:   output; may alias `parent`
    """
    _aggregate_weighted_by_fract(
        child_first,
        child_second,
        fract_first,
        fract_second,
        parent,
        out=aggregated,
        domain={
            dims.CellDim: (horizontal_start, horizontal_end),
            dims.KDim: (vertical_start, vertical_end),
        },
    )


@gtx.field_operator
def _aggregate_weighted_by_fract_surface(
    child_first: fa.CellField[ta.wpfloat],
    child_second: fa.CellField[ta.wpfloat],
    fract_first: fa.CellField[ta.wpfloat],
    fract_second: fa.CellField[ta.wpfloat],
    parent: fa.CellField[ta.wpfloat],
) -> fa.CellField[ta.wpfloat]:
    fract_sum = fract_first + fract_second
    data_sum = fract_first * child_first + fract_second * child_second
    covered = fract_sum > wpfloat("0.0")
    return where(covered, data_sum / where(covered, fract_sum, wpfloat("1.0")), parent)


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def aggregate_weighted_by_fract_surface(
    child_first: fa.CellField[ta.wpfloat],
    child_second: fa.CellField[ta.wpfloat],
    fract_first: fa.CellField[ta.wpfloat],
    fract_second: fa.CellField[ta.wpfloat],
    parent: fa.CellField[ta.wpfloat],
    aggregated: fa.CellField[ta.wpfloat],
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
):
    """`aggregate_weighted_by_fract` for a surface (non-layered) variable.

    Aggregate_weighted_by_fract_2d (mo_jsb_tile_class.f90:879) is the same average
    without the level loop; it is a separate routine in the Fortran and a separate
    program here because the field types differ, not because the arithmetic does.
    """
    _aggregate_weighted_by_fract_surface(
        child_first,
        child_second,
        fract_first,
        fract_second,
        parent,
        out=aggregated,
        domain={dims.CellDim: (horizontal_start, horizontal_end)},
    )
