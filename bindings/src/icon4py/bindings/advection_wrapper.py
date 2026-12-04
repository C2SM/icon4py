# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause


"""
Wrapper module for the tracer advection granule.

This module holds the checks and conversions that turn ICON's per-tracer advection switches into
the single :class:`AdvectionConfig` of icon4py. The advection_init and advection_run functions
that follow the architecture of the Fortran granule interfaces are added on top of these.
"""

import numpy as np

from icon4py.model.atmosphere.tracer_advection import tracer_advection


# The accepted ICON switch values (B3): the same for every tracer.
_ACCEPTED_SWITCHES: dict[str, int] = {
    "ihadv_tracer": 2,
    "itype_hlimit": 4,
    "ivadv_tracer": 3,
    "itype_vlimit": 1,
}

_ACCEPTED_NTRACER = (5, 6)


def _check_array_lengths(ntracer: int, switches: dict[str, np.ndarray]) -> None:
    for name, values in switches.items():
        if len(values) < ntracer:
            raise ValueError(
                f"Switch array '{name}' has {len(values)} entries, but ntracer={ntracer} "
                f"entries are needed."
            )


def check_accepted_advection_configuration(
    *,
    ntracer: int,
    ihadv_tracer: np.ndarray,
    itype_hlimit: np.ndarray,
    ivadv_tracer: np.ndarray,
    itype_vlimit: np.ndarray,
) -> None:
    """
    Refuse every ICON tracer advection configuration other than the accepted one (B3).

    Accepted are ``ihadv_tracer=2``, ``itype_hlimit=4``, ``ivadv_tracer=3`` and
    ``itype_vlimit=1`` for every tracer, and ``ntracer`` of 5 (qv..qs) or 6 (qv..qg). This
    repeats what ICON's ``check_supported_advection_configuration`` refuses for these switches,
    so that a configuration is also refused if the Fortran check is bypassed.

    Raises:
        NotImplementedError: for the first offending ``ntracer`` or (switch, tracer), tracers
            being checked in order; the tracer index ``jt`` in the message is 1-based, as in
            Fortran.
        ValueError: if a switch array has fewer than ``ntracer`` entries.
    """
    switches = {
        "ihadv_tracer": ihadv_tracer,
        "itype_hlimit": itype_hlimit,
        "ivadv_tracer": ivadv_tracer,
        "itype_vlimit": itype_vlimit,
    }
    if ntracer not in _ACCEPTED_NTRACER:
        raise NotImplementedError(
            f"Option 'ntracer={ntracer}' is not supported by the ICON4Py tracer advection "
            f"integration (accepted: 5 or 6, the tracers qv..qs or qv..qg)."
        )
    _check_array_lengths(ntracer, switches)

    accepted = ", ".join(f"{name}={value}" for name, value in _ACCEPTED_SWITCHES.items())
    for jt in range(1, ntracer + 1):
        for name, values in switches.items():
            value = int(values[jt - 1])
            if value != _ACCEPTED_SWITCHES[name]:
                raise NotImplementedError(
                    f"Option '{name}={value}' for tracer {jt} is not supported by the ICON4Py "
                    f"tracer advection integration (accepted: {accepted})."
                )


def advection_config_from_icon_switches(
    *,
    ntracer: int,
    ihadv_tracer: np.ndarray,
    itype_hlimit: np.ndarray,
    ivadv_tracer: np.ndarray,
    itype_vlimit: np.ndarray,
) -> tracer_advection.AdvectionConfig:
    """
    Convert ICON's per-tracer switches to the one :class:`AdvectionConfig` of icon4py.

    icon4py has a single configuration for all tracers, so every tracer ``2..ntracer`` must
    have the same value of every switch as tracer 1 (a limitation of icon4py, on top of the
    accepted set of :func:`check_accepted_advection_configuration`). Values icon4py does not
    implement are refused by ``AdvectionConfig`` itself.

    Raises:
        NotImplementedError: if the tracers differ in a switch, naming switch and tracer
            (1-based), or if ``AdvectionConfig`` refuses a value.
        ValueError: if a switch array has fewer than ``ntracer`` entries.
    """
    switches = {
        "ihadv_tracer": ihadv_tracer,
        "itype_hlimit": itype_hlimit,
        "ivadv_tracer": ivadv_tracer,
        "itype_vlimit": itype_vlimit,
    }
    _check_array_lengths(ntracer, switches)
    for jt in range(2, ntracer + 1):
        for name, values in switches.items():
            if int(values[jt - 1]) != int(values[0]):
                raise NotImplementedError(
                    f"Option '{name}={int(values[jt - 1])}' for tracer {jt} differs from "
                    f"tracer 1 ('{name}={int(values[0])}'): the ICON4Py tracer advection "
                    f"integration uses one configuration for all tracers."
                )

    return tracer_advection.AdvectionConfig(
        horizontal_advection_type=tracer_advection.HorizontalAdvectionType(int(ihadv_tracer[0])),
        horizontal_advection_limiter=tracer_advection.HorizontalAdvectionLimiter(
            int(itype_hlimit[0])
        ),
        vertical_advection_type=tracer_advection.VerticalAdvectionType(int(ivadv_tracer[0])),
        vertical_advection_limiter=tracer_advection.VerticalAdvectionLimiter(int(itype_vlimit[0])),
    )
