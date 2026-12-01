# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""
The dtype of a field: its storage type and, for a float, its precision.

A field's dtype argument is one token of this closed vocabulary, e.g. `Float[Vp]` or
`Int[I32]`, so a declaration states the storage type and the precision in one slot.
"""

from __future__ import annotations

import typing

import numpy.typing as npt
from gt4py import next as gtx

from icon4py.model.common import type_alias as ta


class Precision: ...


class Wp(Precision):
    """Working precision, `ta.wpfloat`."""


class Vp(Precision):
    """Variable precision, `ta.vpfloat`."""


class Width: ...


class I32(Width):
    """`gtx.int32`."""


class I64(Width):
    """`gtx.int64`."""


class DType: ...


class Float[P: Precision](DType):
    """A floating-point field of one precision."""


class Int[W: Width](DType):
    """An integer field of one width."""


class Bool(DType):
    """A mask field."""


def resolve(dtype_: type[DType]) -> npt.DTypeLike:
    """
    The gt4py dtype of a field's dtype argument, read at allocation time.

    The precisions are read here and not at import, so `type_alias.set_precision` and a
    patched `ta.vpfloat` keep working.
    """
    if dtype_ is Bool:  # a class, not a subscription: test it before unpacking its arguments
        return gtx.bool
    (arg,) = typing.get_args(dtype_)
    if typing.get_origin(dtype_) is Float:
        return ta.vpfloat if arg is Vp else ta.wpfloat
    return gtx.int64 if arg is I64 else gtx.int32
