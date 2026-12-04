# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import numpy as np
import pytest

from icon4py.bindings import advection_wrapper
from icon4py.model.atmosphere.tracer_advection import tracer_advection


ACCEPTED = dict(ihadv_tracer=2, itype_hlimit=4, ivadv_tracer=3, itype_vlimit=1)


def switches(ntracer, overrides=None):
    """Per-tracer switch arrays of length ``ntracer`` filled with the accepted values.

    ``overrides`` maps ``(switch, jt)`` (``jt`` 1-based) to a value.
    """
    arrays = {name: np.full(ntracer, value, dtype=np.int32) for name, value in ACCEPTED.items()}
    for (switch, jt), value in (overrides or {}).items():
        arrays[switch][jt - 1] = value
    return arrays


@pytest.mark.parametrize("ntracer", [5, 6])
def test_accepted_set_passes(ntracer):
    advection_wrapper.check_accepted_advection_configuration(ntracer=ntracer, **switches(ntracer))


@pytest.mark.parametrize(
    "switch, value",
    [
        ("ihadv_tracer", 0),
        ("ihadv_tracer", 52),
        ("itype_hlimit", 3),
        ("itype_hlimit", 0),
        ("ivadv_tracer", 0),
        ("ivadv_tracer", 1),
        ("itype_vlimit", 0),
        ("itype_vlimit", 2),
    ],
)
def test_refused_value_names_switch_and_tracer(switch, value):
    with pytest.raises(NotImplementedError, match=rf"Option '{switch}={value}' for tracer 3 "):
        advection_wrapper.check_accepted_advection_configuration(
            ntracer=6, **switches(6, {(switch, 3): value})
        )


def test_refused_message_is_exact():
    with pytest.raises(NotImplementedError) as exc_info:
        advection_wrapper.check_accepted_advection_configuration(
            ntracer=5, **switches(5, {("itype_hlimit", 2): 3})
        )
    assert str(exc_info.value) == (
        "Option 'itype_hlimit=3' for tracer 2 is not supported by the ICON4Py tracer advection "
        "integration (accepted: ihadv_tracer=2, itype_hlimit=4, ivadv_tracer=3, itype_vlimit=1)."
    )


@pytest.mark.parametrize("ntracer", [1, 4, 7])
def test_refused_ntracer(ntracer):
    with pytest.raises(NotImplementedError, match=r"Option 'ntracer="):
        advection_wrapper.check_accepted_advection_configuration(
            ntracer=ntracer, **switches(max(ntracer, 7))
        )


def test_short_arrays_raise():
    with pytest.raises(ValueError, match="ihadv_tracer"):
        advection_wrapper.check_accepted_advection_configuration(
            ntracer=6, **{**switches(6), "ihadv_tracer": np.full(5, 2, dtype=np.int32)}
        )


def test_config_from_switches_uniform():
    config = advection_wrapper.advection_config_from_icon_switches(ntracer=6, **switches(6))
    assert config == tracer_advection.AdvectionConfig(
        horizontal_advection_type=tracer_advection.HorizontalAdvectionType.SECOND_ORDER_LINEAR_MIURA,
        horizontal_advection_limiter=tracer_advection.HorizontalAdvectionLimiter.POSITIVE_DEFINITE,
        vertical_advection_type=tracer_advection.VerticalAdvectionType.THIRD_ORDER_PPM,
        vertical_advection_limiter=tracer_advection.VerticalAdvectionLimiter.SEMI_MONOTONIC,
    )


@pytest.mark.parametrize(
    "switch, value",
    [("ihadv_tracer", 1), ("itype_hlimit", 0), ("ivadv_tracer", 1), ("itype_vlimit", 0)],
)
def test_config_from_switches_differing_tracers_raise(switch, value):
    with pytest.raises(NotImplementedError, match=rf"{switch}.*tracer 4"):
        advection_wrapper.advection_config_from_icon_switches(
            ntracer=6, **switches(6, {(switch, 4): value})
        )


def test_config_from_switches_half_configuration():
    config = advection_wrapper.advection_config_from_icon_switches(
        ntracer=1,
        ihadv_tracer=np.array([2], dtype=np.int32),
        itype_hlimit=np.array([4], dtype=np.int32),
        ivadv_tracer=np.array([0], dtype=np.int32),
        itype_vlimit=np.array([0], dtype=np.int32),
    )
    assert config.vertical_advection_type is tracer_advection.VerticalAdvectionType.NO_ADVECTION
    assert config.vertical_advection_limiter is tracer_advection.VerticalAdvectionLimiter.NO_LIMITER
    assert (
        config.horizontal_advection_type
        is tracer_advection.HorizontalAdvectionType.SECOND_ORDER_LINEAR_MIURA
    )
