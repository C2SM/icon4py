# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import dataclasses
import functools
import types
import typing
from collections.abc import Callable, Collection, Sequence
from typing import Any, dataclass_transform

import gt4py.next as gtx

from icon4py.model.common import field, places, quantity, utils as common_utils


if typing.TYPE_CHECKING:
    import gt4py.next.typing as gtx_typing

    from icon4py.model.common.grid import base as base_grid


@dataclass_transform(frozen_default=True, kw_only_default=True, eq_default=False)
class State:
    """
    A frozen, keyword-only dataclass of typed leaves.

    `Field` leaves are read back from the annotations; plain leaves (floats, ints,
    datetimes) are ordinary fields and are not listed. A leaf annotated `Field[Q, P, D] | None`
    is optional: `allocate` may leave it None; `fields()` skips it.

    A state is not a `Mapping`: the present leaves of an instance are read back as a
    mapping by the `fields()` free function, next to `allocate` and `copy`. States are
    identity-equal and hashable, the `eq=False` dataclass choice.
    """

    def __init_subclass__(cls) -> None:
        super().__init_subclass__()
        dataclasses.dataclass(frozen=True, eq=False, kw_only=True)(cls)


class Empty(State):
    pass


@dataclasses.dataclass(frozen=True)
class Decl:
    """One `Field` leaf of a `state.State` class: its name and its three type arguments."""

    name: str
    quantity: type[quantity.Quantity]
    place: type[places.Place]
    dtype: Any  # dtype.Float[Pr] | dtype.Int[W] | dtype.Bool, a token of the dtype module
    optional: bool


#: The identity of a field: its quantity and the dims of the place it lives at.
type LeafKey = tuple[type[quantity.Quantity], tuple[gtx.Dimension, ...]]


def leaf_key(field_: field.Field) -> LeafKey:
    """The key of a field in the dicts that cannot key on the quantity alone."""
    return (field_.quantity, field_.domain.dims)


# TODO(msimberg): The exclude argument should be removed and filtering should be
# done by the caller, e.g. with `filter`.
def fields(
    state: State,
    kind: type[quantity.Quantity] = quantity.Quantity,
    exclude: type[quantity.Quantity] | None = None,
) -> dict[str, field.Field]:
    """
    The present leaves of a state whose quantity is a `kind` and not an `exclude`, by name, in
    declaration order.

    One level of `Field` leaves, the optional ones skipped while None. `copy`, the
    physics driver and the IO walk a state through it.
    """
    return {
        decl.name: field_
        for decl in _declarations(type(state))  # type: ignore[arg-type]
        if issubclass(decl.quantity, kind)
        and not (exclude is not None and issubclass(decl.quantity, exclude))
        and (field_ := getattr(state, decl.name)) is not None
    }


def allocate[S: State](
    cls: type[S],
    grid: base_grid.Grid,
    allocator: gtx_typing.Allocator | None,
    *,
    fill: Callable[[str, tuple[gtx.Dimension, ...]], Any] | None = None,
    only: Collection[str] | None = None,
    **plain: Any,
) -> S:
    """
    A state with a zero field per declaration.

    `fill(name, dims)` gives the value of a leaf instead of zeros. `only` names the optional
    leaves to allocate; the other optional leaves are None. Without it every leaf is allocated.
    A `Pair` of fields gets one field per member, which `fields` and `copy` skip.
    The plain leaves (times, flags) are given by keyword in `plain`.
    """

    def leaf(decl: Decl) -> field.Field:
        field_ = field.zeros(decl.quantity, decl.place, decl.dtype, grid, allocator)
        if fill is not None:
            field_.ndarray[...] = fill(decl.name, decl.place.dims)  # type: ignore[index]  # NDArrayObject declares no __setitem__
        return field_

    values: dict[str, Any] = {}
    # type objects are hashable, but typeshed's cache wrapper cannot say so
    for decl in _declarations(cls):  # type: ignore[arg-type]
        if decl.optional and only is not None and decl.name not in only:
            values[decl.name] = None
            continue
        values[decl.name] = leaf(decl)
    for name, pair, decl in _pairs(cls):  # type: ignore[arg-type]
        values[name] = pair(leaf(decl), leaf(decl))
    return cls(**values, **plain)


def copy[S1: State, S2: State](
    src: S1, dst: S2, kind: type[quantity.Quantity] = quantity.Quantity
) -> S2:
    """
    The present leaves of `src` whose quantity is a `kind` written into `dst`, in place.

    NumPy `out=` style: `dst`'s buffers are written and returned; the caller owns them. The
    present `kind` leaves of the two states must match exactly, in both directions: a leaf
    present on either side without a counterpart on the other raises, naming the leaves. The
    other leaves are neither compared nor written.
    """
    src_fields, dst_fields = fields(src, kind), fields(dst, kind)
    missing = sorted(src_fields.keys() - dst_fields.keys())
    unexpected = sorted(dst_fields.keys() - src_fields.keys())
    if missing or unexpected:
        raise ValueError(
            "The states' present leaves must match on both sides; "
            f"missing in the destination: {missing}; unexpected in it: {unexpected}."
        )
    for name, field_ in src_fields.items():
        dst_fields[name].ndarray[...] = field_.ndarray  # type: ignore[index]  # NDArrayObject declares no __setitem__
    return dst


def leaf_declarations(cls: type[State]) -> dict[str, Decl]:
    """The declaration of each `Field` leaf of a `state.State` class, by name, in declaration order."""
    return {decl.name: decl for decl in _declarations(cls)}  # type: ignore[arg-type]


def zeros_like(
    source: State, name: str, grid: base_grid.Grid, allocator: gtx_typing.Allocator | None
) -> field.Field:
    """A zero field with the quantity, place and dtype of `source`'s leaf `name`."""
    decl = next(d for d in _declarations(type(source)) if d.name == name)  # type: ignore[arg-type]
    return field.zeros(decl.quantity, decl.place, decl.dtype, grid, allocator)


@functools.cache
def _declarations(cls: type[State]) -> Sequence[Decl]:
    """
    The declarations of a `state.State` class's `Field` leaves, in declaration order. Cached
    because `typing.get_type_hints` evaluates the annotations, which are strings here, and
    `fields()` runs per step in the driver.

    Behind `allocate`, `fields` and `leaf_declarations`. Code that handles any state walks it
    instead of a per-state list of fields: `copy` (through `fields`), the physics driver and
    the IO.
    """
    hints = typing.get_type_hints(cls)
    return tuple(
        declaration
        for field_ in dataclasses.fields(cls)  # type: ignore[arg-type]
        if (declaration := _declaration(field_.name, hints[field_.name])) is not None
    )


def _declaration(name: str, hint: Any) -> Decl | None:
    """
    The declaration of one state annotation, or None when the annotation is not a `Field`
    leaf. `X | None` makes the leaf optional.
    """
    if typing.get_origin(hint) in (types.UnionType, typing.Union):
        others = [arg for arg in typing.get_args(hint) if arg is not type(None)]
        if len(others) == 1:
            hint, optional = others[0], True
        else:
            optional = False
    else:
        optional = False
    if typing.get_origin(hint) is not field.Field:
        return None
    quantity_, place, dtype_ = typing.get_args(hint)
    return Decl(name, quantity_, place, dtype_, optional)


@functools.cache
def _pairs(cls: type[State]) -> Sequence[tuple[str, type[common_utils.Pair], Decl]]:
    """The `(name, pair type, declaration)` triples of a `state.State` class's `Pair[Field]` leaves."""
    hints = typing.get_type_hints(cls)
    pairs = []
    for field_ in dataclasses.fields(cls):  # type: ignore[arg-type]
        pair = typing.get_origin(hints[field_.name])
        if isinstance(pair, type) and issubclass(pair, common_utils.Pair):
            (member,) = typing.get_args(hints[field_.name])
            if (declaration := _declaration(field_.name, member)) is not None:
                pairs.append((field_.name, pair, declaration))
    return tuple(pairs)
