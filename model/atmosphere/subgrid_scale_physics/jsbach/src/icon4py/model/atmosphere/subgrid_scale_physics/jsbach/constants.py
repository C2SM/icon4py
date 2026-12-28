# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
from typing import Final

from icon4py.model.common import type_alias as ta


#: Declared as `AlbedoLakeWater` in ICON.
LAKE_WATER_ALBEDO: Final[ta.wpfloat] = ta.wpfloat(0.07)
