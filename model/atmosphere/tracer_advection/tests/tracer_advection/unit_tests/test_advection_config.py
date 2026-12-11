# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import itertools

import cattrs
import pytest

from icon4py.model.atmosphere.tracer_advection import tracer_advection
from icon4py.model.common.config import config_io


ENUM_OF = {
    "horizontal_advection_type": tracer_advection.HorizontalAdvectionType,
    "horizontal_advection_limiter": tracer_advection.HorizontalAdvectionLimiter,
    "vertical_advection_type": tracer_advection.VerticalAdvectionType,
    "vertical_advection_limiter": tracer_advection.VerticalAdvectionLimiter,
}

# ihadv_tracer=2, itype_hlimit=4, ivadv_tracer=3, itype_vlimit=1
IMPLEMENTED_DEFAULT = {
    "horizontal_advection_type": ENUM_OF["horizontal_advection_type"](2),
    "horizontal_advection_limiter": ENUM_OF["horizontal_advection_limiter"](4),
    "vertical_advection_type": ENUM_OF["vertical_advection_type"](3),
    "vertical_advection_limiter": ENUM_OF["vertical_advection_limiter"](1),
}

UNIMPLEMENTED = [
    ("horizontal_advection_type", "ihadv_tracer", v) for v in (3, 4, 5, 20, 22, 32, 42, 52)
] + [
    ("horizontal_advection_limiter", "itype_hlimit", 3),
    ("vertical_advection_type", "ivadv_tracer", 2),
    ("vertical_advection_limiter", "itype_vlimit", 2),
    ("vertical_advection_limiter", "itype_vlimit", 3),
]


@pytest.mark.parametrize("field_name, switch, value", UNIMPLEMENTED)
def test_unimplemented_value_raises(field_name, switch, value):
    kwargs = IMPLEMENTED_DEFAULT | {field_name: ENUM_OF[field_name](value)}
    with pytest.raises(NotImplementedError, match=rf"'{switch}={value}' \("):
        tracer_advection.AdvectionConfig(**kwargs)


@pytest.mark.parametrize("h, hl, v, vl", itertools.product((0, 1, 2), (0, 4), (0, 1, 3), (0, 1)))
def test_implemented_values_construct(h, hl, v, vl):
    config = tracer_advection.AdvectionConfig(
        horizontal_advection_type=ENUM_OF["horizontal_advection_type"](h),
        horizontal_advection_limiter=ENUM_OF["horizontal_advection_limiter"](hl),
        vertical_advection_type=ENUM_OF["vertical_advection_type"](v),
        vertical_advection_limiter=ENUM_OF["vertical_advection_limiter"](vl),
    )
    assert config.horizontal_advection_type.value == h


def test_yaml_config_with_unimplemented_value_raises():
    yaml_text = (
        "horizontal_advection_type: hybrid_ffsl_with_subcycling_above\n"
        "horizontal_advection_limiter: positive_definite\n"
        "vertical_advection_type: third_order_ppm\n"
        "vertical_advection_limiter: semi_monotonic\n"
    )
    # cattrs wraps errors raised while structuring a class into a ClassValidationError (an
    # exception group); the NotImplementedError of AdvectionConfig is its only member.
    with pytest.raises(cattrs.ClassValidationError) as err:
        config_io.read_yaml_str(yaml_text, tracer_advection.AdvectionConfig)
    (cause,) = err.value.exceptions
    assert isinstance(cause, NotImplementedError)
    assert "'ihadv_tracer=52' (" in str(cause)
