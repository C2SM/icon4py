# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
import enum
from typing import Final

from icon4py.model.common import type_alias as ta


#: Declared as `AlbedoLakeWater` in ICON.
LAKE_WATER_ALBEDO: Final[ta.wpfloat] = ta.wpfloat(0.07)


# A `wpfloat`-based enum like `PhysicsConstants`
class SnowConstants(ta.wpfloat, enum.Enum):
    """Limits that several sections use for the snow on the ground."""

    #: Density of fresh snow [kg/m^3]
    min_density = 50.0
    #: Thinner snow has no layer and counts as fresh. Declared as `snow_depth_min` in ICON [m]
    min_depth = 0.02
