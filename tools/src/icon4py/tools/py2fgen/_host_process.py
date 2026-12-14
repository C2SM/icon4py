# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause


"""Adjustments to the host process that embeds the Python interpreter."""

import logging
import signal


log = logging.getLogger(__name__)


def unblock_sigchld() -> None:
    """Unblock SIGCHLD in the calling thread if the host process blocked it.

    Child processes inherit the signal mask. With SIGCHLD blocked, programs that learn
    about the exit of their own children through SIGCHLD (e.g. cmake via libuv, run by
    GT4Py to compile programs) wait forever. The host program may itself have been
    started with SIGCHLD blocked: tasks launched by Slurm's srun on CSCS Alps are.
    """
    if signal.SIGCHLD in signal.pthread_sigmask(signal.SIG_UNBLOCK, [signal.SIGCHLD]):
        log.warning("SIGCHLD was blocked in the host process; unblocked it.")
