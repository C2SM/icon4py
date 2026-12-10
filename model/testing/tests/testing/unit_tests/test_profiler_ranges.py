# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from icon4py.model.common.utils import profiling
from icon4py.model.testing.fixtures import *  # noqa: F403 [undefined-local-with-import-star]


def test_star_import_of_the_fixtures_keeps_the_profiling_module():
    # The star import exports the submodules of the fixtures, so none may be named
    # after a module the tests import.
    assert profiling.__name__ == "icon4py.model.common.utils.profiling"
