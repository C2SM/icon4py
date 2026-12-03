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

from icon4py.model.common import field, quantity, utils as common_utils


if typing.TYPE_CHECKING:
    import gt4py.next.typing as gtx_typing

    from icon4py.model.common.grid import base as base_grid


@dataclass_transform(frozen_default=True, kw_only_default=True, eq_default=False)
class State:
    """
    A frozen, keyword-only dataclass of typed leaves.

    `Field` leaves are read back from the annotations; plain leaves (floats, ints,
    datetimes) are ordinary fields and are not listed. A leaf annotated `Field[Q] | None`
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
        name: field_
        for name, quantity_, _ in _declarations(type(state))  # type: ignore[arg-type]
        if issubclass(quantity_, kind)
        and not (exclude is not None and issubclass(quantity_, exclude))
        and (field_ := getattr(state, name)) is not None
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

    def leaf(name: str, quantity_: type[quantity.Quantity]) -> field.Field:
        field_ = field.zeros(quantity_, grid, allocator)
        if fill is not None:
            field_.ndarray[...] = fill(name, quantity_.dims)  # type: ignore[index]  # NDArrayObject declares no __setitem__
        return field_

    values: dict[str, Any] = {}
    # type objects are hashable, but typeshed's cache wrapper cannot say so
    for name, quantity_, optional in _declarations(cls):  # type: ignore[arg-type]
        if optional and only is not None and name not in only:
            values[name] = None
            continue
        values[name] = leaf(name, quantity_)
    for name, pair, quantity_ in _pairs(cls):  # type: ignore[arg-type]
        values[name] = pair(leaf(name, quantity_), leaf(name, quantity_))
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


def leaf_quantities(cls: type[State]) -> dict[str, type[quantity.Quantity]]:
    """The quantity of each `Field` leaf of a `state.State` class, by name, in declaration order."""
    return {name: quantity_ for name, quantity_, _ in _declarations(cls)}  # type: ignore[arg-type]


def pairs(state: State) -> dict[str, common_utils.Pair]:
    """The `Pair` leaves of a state by name, in declaration order."""
    return {name: getattr(state, name) for name, _, _ in _pairs(type(state))}  # type: ignore[arg-type]


class MissingInput(KeyError):
    __str__ = Exception.__str__  # KeyError quotes its message


class AmbiguousSource(ValueError):
    pass


class Pool:
    """
    The `Field` and `Pair` leaves of some states, to be picked by quantity.

    A None leaf is not a source, and the members of a pair are not fields of the pool. The
    same buffer in two states is one source. A quantity with more than one buffer is
    `AmbiguousSource` only when asked for.
    """

    def __init__(self, *states: State) -> None:
        self._fields: dict[type[quantity.Quantity], list[field.Field]] = {}
        self._pairs: dict[
            tuple[type[common_utils.Pair], type[quantity.Quantity]], list[common_utils.Pair]
        ] = {}
        for some_state in states:
            for field_ in fields(some_state).values():
                buffers = self._fields.setdefault(field_.quantity, [])
                if all(field_.ndarray is not other.ndarray for other in buffers):
                    buffers.append(field_)
            for name, pair_type, quantity_ in _pairs(type(some_state)):  # type: ignore[arg-type]
                pair = getattr(some_state, name)
                if pair is None:
                    continue
                found = self._pairs.setdefault((pair_type, quantity_), [])
                if all(not _same_buffers(pair, other) for other in found):
                    found.append(pair)

    def field_of[Q: quantity.Quantity](self, quantity_: type[Q]) -> field.Field[Q] | None:
        return _one(self._fields.get(quantity_, []), quantity_.__name__)

    def pair_of(
        self, pair_type: type[common_utils.Pair], quantity_: type[quantity.Quantity]
    ) -> common_utils.Pair | None:
        return _one(
            self._pairs.get((pair_type, quantity_), []),
            f"{pair_type.__name__}[{quantity_.__name__}]",
        )


def collect[S: State](cls: type[S], *states: State, **plain: Any) -> S:
    """
    A `cls` whose `Field` and `Pair` leaves are picked from `states` by quantity, never computed.

    A leaf given by keyword wins over the pool, the plain leaves are given by keyword. A
    required leaf without a source is `MissingInput`, an optional one is None. A leaf whose
    quantity has more than one buffer in the pool is `AmbiguousSource`.
    """
    pool = Pool(*states)
    values: dict[str, Any] = dict(plain)
    for name, quantity_, optional in _declarations(cls):  # type: ignore[arg-type]
        if name not in plain:
            what = quantity_.__name__
            values[name] = _leaf(cls, name, optional, what, pool.field_of, quantity_)
    for name, pair_type, quantity_ in _pairs(cls):  # type: ignore[arg-type]
        if name not in plain:
            what = f"{pair_type.__name__}[{quantity_.__name__}]"
            values[name] = _leaf(cls, name, False, what, pool.pair_of, pair_type, quantity_)
    return cls(**values)


def _leaf(
    cls: type[State], name: str, optional: bool, what: str, pick: Callable[..., Any], *args: Any
) -> Any:
    try:
        value = pick(*args)
    except AmbiguousSource as error:
        raise AmbiguousSource(f"{cls.__qualname__}.{name}: {error}") from None
    if value is None and not optional:
        raise MissingInput(f"{cls.__qualname__}.{name}: no source of {what}.")
    return value


def _one[T](found: Sequence[T], what: str) -> T | None:
    if len(found) > 1:
        raise AmbiguousSource(f"more than one {what} in the pool.")
    return found[0] if found else None


def _same_buffers(pair: common_utils.Pair, other: common_utils.Pair) -> bool:
    return all(a.ndarray is b.ndarray for a, b in zip(pair, other, strict=True))


@functools.cache
def _declarations(cls: type[State]) -> Sequence[tuple[str, type[quantity.Quantity], bool]]:
    """
    The `(name, quantity, optional)` triples of a `state.State` class's `Field` leaves, in
    declaration order. Cached because `typing.get_type_hints` evaluates the annotations,
    which are strings here, and `fields()` runs per step in the driver.

    Behind `allocate`, `fields`, `leaf_quantities`, `Pool` and `collect`. Code that handles any state walks it instead of a
    per-state list of fields: `copy` (through `fields`), the physics driver and the IO.
    """
    hints = typing.get_type_hints(cls)
    return tuple(
        declaration
        for field_ in dataclasses.fields(cls)  # type: ignore[arg-type]
        if (declaration := _declaration(field_.name, hints[field_.name])) is not None
    )


def _declaration(name: str, hint: Any) -> tuple[str, type[quantity.Quantity], bool] | None:
    """
    The `(name, quantity, optional)` triple for one state annotation, or None when the
    annotation is not a `Field` leaf. `X | None` makes the leaf optional.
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
    (quantity_,) = typing.get_args(hint)
    return (name, quantity_, optional)


@functools.cache
def _pairs(
    cls: type[State],
) -> Sequence[tuple[str, type[common_utils.Pair], type[quantity.Quantity]]]:
    """
    The `(name, pair type, quantity)` triples of a `state.State` class's `Pair[Field[Q]]` leaves.
    An optional pair leaf is refused: nothing allocates or collects one yet.
    """
    hints = typing.get_type_hints(cls)
    pairs = []
    for field_ in dataclasses.fields(cls):  # type: ignore[arg-type]
        hint = hints[field_.name]
        if typing.get_origin(hint) in (types.UnionType, typing.Union) and any(
            _is_pair(typing.get_origin(arg)) for arg in typing.get_args(hint)
        ):
            raise TypeError(
                f"{cls.__qualname__}.{field_.name}: optional pair leaves are not supported."
            )
        pair = typing.get_origin(hint)
        if _is_pair(pair):
            (member,) = typing.get_args(hint)
            (quantity_,) = typing.get_args(member)
            pairs.append((field_.name, pair, quantity_))
    return tuple(pairs)


def _is_pair(origin: Any) -> bool:
    return isinstance(origin, type) and issubclass(origin, common_utils.Pair)
