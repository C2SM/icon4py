# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
from __future__ import annotations

import datetime

import pytest

from icon4py.model.common import constants
from icon4py.model.common.utils import time_utils


@pytest.mark.parametrize(
    ("duration", "expected_seconds"),
    [
        ("PT300S", 300.0),
        ("PT1H", 3600.0),
        ("PT10M", 600.0),
        ("PT1H30M", 5400.0),
        ("P1DT6H", 108000.0),
        ("PT0.5S", 0.5),
    ],
)
def test_relativetime_from_iso8601_valid(duration: str, expected_seconds: float) -> None:
    assert time_utils.relativetime_from_iso8601(duration) == datetime.timedelta(
        seconds=expected_seconds
    )


@pytest.mark.parametrize("duration", ["", "P", "PT", "P1Y", "P1M", "300", "PT300", "P1DT", "P1WT"])
def test_relativetime_from_iso8601_invalid(duration: str) -> None:
    with pytest.raises(ValueError, match="Invalid ISO 8601 duration"):
        time_utils.relativetime_from_iso8601(duration)


# Worked out from `mo_bcs_time_interpolation.f90`: seconds from or to the middle of the current
# month, over the seconds between the middles of the two months.
@pytest.mark.single_precision_ready
@pytest.mark.parametrize(
    ("date", "expected_months", "expected_first_weight"),
    [
        # New year, continuous across the change
        ("2019-12-31T23:59:59", (12, 13), 1 - 1339199 / 2678400),
        ("2020-01-01T00:00:00", (0, 1), 1339200 / 2678400),
        ("2020-01-01T00:02:30", (0, 1), 1339050 / 2678400),
        # The middle of the month belongs to its first half
        ("2021-01-16T12:00:00", (0, 1), 0.0),
        ("2021-01-16T12:00:01", (1, 2), 1 - 1 / 2548800),
        # February and its neighbours in a leap year and in another year
        ("2020-01-20T00:00:00", (1, 2), 1 - 302400 / 2592000),
        ("2021-01-20T00:00:00", (1, 2), 1 - 302400 / 2548800),
        ("2020-02-10T00:00:00", (1, 2), 475200 / 2592000),
        ("2021-02-10T00:00:00", (1, 2), 432000 / 2548800),
        ("2020-02-29T00:00:00", (2, 3), 1 - 1166400 / 2592000),
        ("2021-02-20T00:00:00", (2, 3), 1 - 432000 / 2548800),
        ("2020-03-05T00:00:00", (2, 3), 993600 / 2592000),
        ("2021-03-05T00:00:00", (2, 3), 993600 / 2548800),
        # Months of 30 and 31 days
        ("2020-04-20T06:00:00", (4, 5), 1 - 367200 / 2635200),
    ],
)
def test_compute_monthly_interpolation(
    date: str, expected_months: tuple[int, int], expected_first_weight: float
) -> None:
    interpolation = time_utils.compute_monthly_interpolation(datetime.datetime.fromisoformat(date))

    assert (interpolation.first_month, interpolation.second_month) == expected_months
    tolerance = 2 * constants.WP_EPS
    assert interpolation.first_weight == pytest.approx(expected_first_weight, rel=0, abs=tolerance)
    assert interpolation.second_weight == pytest.approx(
        1 - expected_first_weight, rel=0, abs=tolerance
    )
