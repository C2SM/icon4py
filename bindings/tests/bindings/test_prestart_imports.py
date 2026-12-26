# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import importlib.util
import subprocess
import sys

from icon4py.bindings import all_bindings


def test_prestart_imports_do_not_load_mpi():
    # The prestart thread runs concurrently with the host model's main thread, which
    # initialized MPI with MPI_THREAD_FUNNELED: no MPI call may happen on it.
    available = [
        m for m in all_bindings.PRESTART_IMPORTS if importlib.util.find_spec(m.split(".")[0])
    ]
    script = (
        "import importlib, sys\n"
        f"for m in {available!r}:\n"
        "    importlib.import_module(m)\n"
        "maps = open('/proc/self/maps').read()\n"
        "print('mpi4py.MPI' in sys.modules, 'ghex' in sys.modules, 'libmpi' in maps)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True
    )
    assert result.stdout.split() == ["False", "False", "False"], result.stdout + result.stderr
