# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import Any, ClassVar


class Quantity:
    """
    A type-level tag: a name and a unit, never instantiated.

    The metadata sits on the class; a keyword not given is inherited from the base (a marker
    base like `Tendency` gives none). Where a field of the quantity lives on the grid and what
    its dtype is belongs to the field type, not to the tag.
    """

    standard_name: ClassVar[str | None] = None
    units: ClassVar[str] = "1"
    long_name: ClassVar[str | None] = None

    def __init_subclass__(
        cls,
        *,
        standard_name: str | None = None,
        units: str | None = None,
        long_name: str | None = None,
    ) -> None:
        super().__init_subclass__()
        given = {
            "standard_name": standard_name,
            "units": units,
            "long_name": long_name,
        }
        for name, value in given.items():
            if value is not None:
                setattr(cls, name, value)

    def __new__(cls, *args: Any, **kwargs: Any) -> Any:
        raise TypeError(f"Invalid use: '{cls.__name__}' is a type-level tag, not a value.")


# NOTE: temporary, replaced in part 07 (tendencies): `TendencyOf[Q]`, derived from its parent
# quantity, replaces the marker base and the hand-declared tendency tags.
class Tendency(Quantity):
    """Marker base of the tendencies."""
