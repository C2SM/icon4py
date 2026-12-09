# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the weekly review helper script."""

from __future__ import annotations

import io
import urllib.error
from unittest import mock

import pytest
import weekly_review


def _response():
    response = mock.MagicMock()
    response.__enter__.return_value.read.return_value = b'{"ok": true}'
    return response


def _http_error(status: int, headers=None):
    return urllib.error.HTTPError(
        "https://api.github.com/repos/example/project/issues",
        status,
        "request failed",
        headers or {},
        io.BytesIO(b'{"message": "temporary failure"}'),
    )


def _mock_sleep_and_urlopen(responses):
    return (
        mock.patch.object(weekly_review.urllib.request, "urlopen", side_effect=responses),
        mock.patch.object(weekly_review.time, "sleep"),
    )


@pytest.mark.parametrize("method", ["GET", "PATCH"])
@pytest.mark.parametrize("status", [429, 500, 502, 503, 504])
def test_request_retries_transient_http_failures_for_safe_methods(method, status):
    github = weekly_review.GitHub(token=None, repo="example/project")
    urlopen, sleep = _mock_sleep_and_urlopen([_http_error(status), _response()])

    with urlopen as request_urlopen, sleep as request_sleep:
        result = github.request(method, "/issues")

    assert result == {"ok": True}
    assert request_urlopen.call_count == 2
    request_sleep.assert_called_once_with(1)


def test_request_obeys_retry_after():
    github = weekly_review.GitHub(token=None, repo="example/project")
    error = _http_error(403, {"Retry-After": "12"})
    urlopen, sleep = _mock_sleep_and_urlopen([error, _response()])

    with urlopen, sleep as request_sleep:
        github.request("GET", "/issues")

    request_sleep.assert_called_once_with(12)


@pytest.mark.parametrize("error", [urllib.error.URLError("connection reset"), TimeoutError()])
def test_request_retries_connection_failures(error):
    github = weekly_review.GitHub(token=None, repo="example/project")
    urlopen, sleep = _mock_sleep_and_urlopen([error, _response()])

    with urlopen as request_urlopen, sleep as request_sleep:
        result = github.request("GET", "/issues")

    assert result == {"ok": True}
    assert request_urlopen.call_count == 2
    request_sleep.assert_called_once_with(1)


def test_request_has_bounded_retries():
    github = weekly_review.GitHub(token=None, repo="example/project")
    urlopen, sleep = _mock_sleep_and_urlopen(
        [_http_error(503) for _ in range(weekly_review.GITHUB_MAX_ATTEMPTS)]
    )

    with (
        urlopen as request_urlopen,
        sleep as request_sleep,
        pytest.raises(weekly_review.ReviewError, match="HTTP 503"),
    ):
        github.request("GET", "/issues")

    assert request_urlopen.call_count == weekly_review.GITHUB_MAX_ATTEMPTS
    assert request_sleep.call_args_list == [mock.call(1), mock.call(2), mock.call(4)]


@pytest.mark.parametrize("status", [400, 401, 403, 404, 422])
def test_request_does_not_retry_permanent_http_failures(status):
    github = weekly_review.GitHub(token=None, repo="example/project")
    urlopen, sleep = _mock_sleep_and_urlopen([_http_error(status)])

    with (
        urlopen as request_urlopen,
        sleep as request_sleep,
        pytest.raises(weekly_review.ReviewError, match=f"HTTP {status}"),
    ):
        github.request("GET", "/issues")

    request_urlopen.assert_called_once()
    request_sleep.assert_not_called()


def test_request_does_not_retry_resource_creation():
    github = weekly_review.GitHub(token=None, repo="example/project")
    urlopen, sleep = _mock_sleep_and_urlopen([_http_error(503)])

    with (
        urlopen as request_urlopen,
        sleep as request_sleep,
        pytest.raises(weekly_review.ReviewError, match="HTTP 503"),
    ):
        github.request("POST", "/issues", body={"title": "Finding"})

    request_urlopen.assert_called_once()
    request_sleep.assert_not_called()
