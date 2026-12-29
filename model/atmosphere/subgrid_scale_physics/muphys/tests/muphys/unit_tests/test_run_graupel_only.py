# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from typing import Any

import pytest
from gt4py.next.program_processors.runners.dace import transformations as gtx_transformations

from icon4py.model.atmosphere.subgrid_scale_physics.muphys.driver import run_graupel_only
from icon4py.model.atmosphere.subgrid_scale_physics.muphys.implementations import graupel_dace_hooks
from icon4py.model.common import model_backends, model_options


def test_setup_graupel_registers_in_place_hook_for_backend_descriptor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    setup_program_kwargs: dict[str, Any] = {}

    def fake_setup_program(**kwargs: Any) -> None:
        setup_program_kwargs.update(kwargs)

    monkeypatch.setattr(model_options, "setup_program", fake_setup_program)
    monkeypatch.setattr(run_graupel_only.gtx, "wait_for_compilation", lambda: None)

    run_graupel_only.setup_graupel(
        dt=1.0,
        qnc=1.0,
        backend={"device": model_backends.CPU},
        horizontal_start=0,
        horizontal_end=1,
        vertical_start=0,
        vertical_end=1,
    )

    optimization_hooks = setup_program_kwargs["backend"]["optimization_args"]["optimization_hooks"]
    assert optimization_hooks == {
        gtx_transformations.GT4PyAutoOptHook.TopLevelDataFlowPost: graupel_dace_hooks.update_fields_in_place
    }
