# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import copy

from gt4py import next as gtx
from gt4py.next.program_processors.runners.dace import transformations as gtx_transformations

from icon4py.model.atmosphere.subgrid_scale_physics.muphys.driver import utils
from icon4py.model.atmosphere.subgrid_scale_physics.muphys.implementations import (
    graupel,
    graupel_dace_hooks,
)
from icon4py.model.common import model_backends, model_options, type_alias as ta


def setup_graupel(
    *,
    dt: float,
    qnc: float,
    backend: model_backends.BackendLike,
    horizontal_start: int,
    horizontal_end: int,
    vertical_start: int,
    vertical_end: int,
    enable_masking: bool = True,
    enable_dace_hooks: bool = True,
):
    """Compile 'graupel_run'.

    With 'enable_dace_hooks', a DaCe backend compiles a program that updates 'te' and
    'q_in' in place: the program must then be called with the same buffers for 'te' and
    't_out', and for 'q_in' and 'q_out' (see 'graupel_dace_hooks').
    """
    if isinstance(backend, model_backends.DeviceType):
        backend = {"device": backend}
    if enable_dace_hooks and model_backends.is_backend_descriptor(backend):
        # The hook can only be injected into the backend *descriptor* (a dict), before
        # it is turned into a concrete backend. A concrete backend (e.g. a gtfn backend)
        # is passed through unmodified: gtfn does not use the hook, and
        # 'customize_backend' warns if it is a dace backend.
        backend = copy.deepcopy(backend)
        optimization_args = backend.setdefault("optimization_args", {})
        optimization_hooks = optimization_args.setdefault("optimization_hooks", {})
        optimization_hooks.setdefault(
            gtx_transformations.GT4PyAutoOptHook.TopLevelDataFlowPost,
            graupel_dace_hooks.update_fields_in_place,
        )
    with utils.recursion_limit(10**4):  # TODO(havogt): make an option in gt4py?
        graupel_run_program = model_options.setup_program(
            backend=backend,
            program=graupel.graupel_run,
            constant_args={
                "dt": ta.wpfloat(dt),
                "qnc": ta.wpfloat(qnc),
                "enable_masking": enable_masking,
            },
            horizontal_sizes={
                "horizontal_start": horizontal_start,
                "horizontal_end": horizontal_end,
            },
            vertical_sizes={
                "vertical_start": vertical_start,
                "vertical_end": vertical_end,
            },
            offset_provider={},
        )
        gtx.wait_for_compilation()
        return graupel_run_program
