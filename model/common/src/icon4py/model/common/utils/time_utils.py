# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""Parsing of the ICON time formats, and interpolation in time."""

from __future__ import annotations

import calendar
import dataclasses
import re

from icon4py.model.common import time, type_alias as ta


# ISO 8601 duration, restricted to the fixed-length components (weeks, days,
# hours, minutes, seconds). Years and months are intentionally not matched since
# their length is not fixed.
_ISO8601_DURATION = re.compile(
    r"P(?:(?P<weeks>\d+)W)?(?:(?P<days>\d+)D)?"
    r"(?:T(?=\d)(?:(?P<hours>\d+)H)?(?:(?P<minutes>\d+)M)?(?:(?P<seconds>\d+(?:\.\d+)?)S)?)?"
)


def relativetime_from_iso8601(duration: str) -> time.RelativeTime:
    """
    Parse an ISO 8601 duration such as 'PT300S' into a 'time.RelativeTime'.

    Only the components convertible to a fixed duration are supported (weeks,
    days, hours, minutes, seconds).
    """
    match = _ISO8601_DURATION.fullmatch(duration)
    if match is None or not any(match.groups()):
        raise ValueError(f"Invalid ISO 8601 duration: '{duration}'.")
    components = {name: float(value) for name, value in match.groupdict().items() if value}
    return time.RelativeTime(**components)


@dataclasses.dataclass(frozen=True, kw_only=True)
class MonthlyInterpolation:
    """
    The two months a date lies between, and their weights.

    Monthly fields hold for the middle of their month. Month 0 is December of the previous year
    and month 13 is January of the next year.
    """

    first_month: int
    second_month: int
    first_weight: ta.wpfloat
    second_weight: ta.wpfloat


def compute_monthly_interpolation(date: time.AbsoluteTime) -> MonthlyInterpolation:
    """
    Compute the months and weights to interpolate monthly fields linearly to a date.

    Port of `calculate_time_interpolation_weights` in `mo_bcs_time_interpolation.f90`.
    """
    start_of_month = date.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    elapsed = date - start_of_month
    half_month = _half_month(date)

    if elapsed <= half_month:
        half_previous_month = _half_month(start_of_month - time.RelativeTime(days=1))
        first_weight = (half_month - elapsed) / (half_month + half_previous_month)
        second_weight = 1.0 - first_weight
        first_month = date.month - 1
    else:
        half_next_month = _half_month(start_of_month + 2 * half_month)
        second_weight = (elapsed - half_month) / (half_month + half_next_month)
        first_weight = 1.0 - second_weight
        first_month = date.month

    return MonthlyInterpolation(
        first_month=first_month,
        second_month=first_month + 1,
        first_weight=ta.wpfloat(first_weight),
        second_weight=ta.wpfloat(second_weight),
    )


def _half_month(date: time.AbsoluteTime) -> time.RelativeTime:
    _, days_in_month = calendar.monthrange(date.year, date.month)
    return time.RelativeTime(days=days_in_month) / 2
