# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause


import logging
import signal

import pytest

from icon4py.tools.py2fgen import _host_process


@pytest.fixture
def restore_signal_mask():
    mask = signal.pthread_sigmask(signal.SIG_BLOCK, [])
    yield
    signal.pthread_sigmask(signal.SIG_SETMASK, mask)


def test_unblock_sigchld_unblocks_a_blocked_sigchld(restore_signal_mask, caplog):
    signal.pthread_sigmask(signal.SIG_BLOCK, [signal.SIGCHLD])

    with caplog.at_level(logging.WARNING):
        _host_process.unblock_sigchld()

    assert signal.SIGCHLD not in signal.pthread_sigmask(signal.SIG_BLOCK, [])
    assert "SIGCHLD was blocked" in caplog.text


def test_unblock_sigchld_is_silent_if_not_blocked(restore_signal_mask, caplog):
    signal.pthread_sigmask(signal.SIG_UNBLOCK, [signal.SIGCHLD])

    with caplog.at_level(logging.WARNING):
        _host_process.unblock_sigchld()

    assert signal.SIGCHLD not in signal.pthread_sigmask(signal.SIG_BLOCK, [])
    assert caplog.text == ""
