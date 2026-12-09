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
import json
import os
import subprocess
import sys
import urllib.error
from pathlib import Path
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


@pytest.mark.parametrize("context_window", [None, 262144])
def test_model_configuration_makes_context_window_optional(tmp_path, context_window):
    config_dir = tmp_path / "pi-config"
    config_dir.mkdir()
    config = {
        "pi_config_dir": str(config_dir),
        "model_id": "example/model",
        "checkout": str(tmp_path),
        "panel_size": 3,
        "findings_dir": str(tmp_path / "findings"),
        "reports_dir": str(tmp_path / "reports"),
        "reviewers": [],
        "packages": [],
    }
    if context_window is not None:
        config["model_context_window"] = context_window
    config_path = tmp_path / "review.json"
    config_path.write_text(json.dumps(config))

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    pi = bin_dir / "pi"
    pi.write_text("#!/bin/sh\nexit 0\n")
    pi.chmod(0o755)
    env = os.environ.copy()
    env["PATH"] = f"{bin_dir}{os.pathsep}{env['PATH']}"
    env["AWF_API_PROXY_OPENAI_URL"] = "http://awf-internal"
    entry = Path(__file__).resolve().parents[2] / "data" / "weekly-review" / "agent_entry.py"

    subprocess.run([sys.executable, str(entry), str(config_path)], env=env, check=True)

    models = json.loads((config_dir / "models.json").read_text())
    model = models["providers"]["local-openai-proxy"]["models"][0]
    if context_window is None:
        assert "contextWindow" not in model
        assert "maxTokens" not in model
    else:
        assert model["contextWindow"] == context_window


def test_issue_metadata_preserves_all_finding_text():
    text = (
        "# Python comment\n\n"
        "## Suggested fix inside finding text\n\n"
        "```bash\n# shell comment\n```\n\n"
        "<!-- weekly-review:metadata\n-->\n\n100% exact"
    )
    finding = {
        "title": "Example issue",
        "description": text,
        "evidence": text,
        "suggested_fix": text,
        "file": "model/example.py",
        "lines": [40, 42],
        "reviewer": "correctness-reviewer",
        "tags": ["correctness"],
    }
    body = weekly_review.render_issue_body(
        finding,
        repo="example/project",
        commit="c" * 40,
        date="2026-12-09",
        run_id="100",
        panel_size=3,
    )

    entry = weekly_review.parse_issue({"number": 42, "title": finding["title"], "body": body})

    assert entry["description"] == text
    assert entry["evidence"] == text
    assert entry["suggested_fix"] == text
    assert entry["file"] == finding["file"]
    assert entry["lines"] == finding["lines"]
    metadata_end = body.index(weekly_review.METADATA_END)
    metadata_block = body[len(weekly_review.METADATA_BEGIN) : metadata_end]
    assert "<!--" not in metadata_block
    assert "-->" not in metadata_block

    updated = weekly_review.update_last_seen(entry, "2026-12-10", "101")
    updated_metadata = weekly_review._issue_metadata(updated)
    assert updated_metadata["last_seen"] == "2026-12-10"
    assert updated_metadata["run_id"] == "101"
    visible_start = body.index(weekly_review.METADATA_END)
    assert updated[updated.index(weekly_review.METADATA_END) :] == body[visible_start:]
    assert updated != body
    assert (
        weekly_review.parse_issue({"number": 42, "title": finding["title"], "body": updated})[
            "description"
        ]
        == text
    )


def test_parse_issue_rejects_invalid_metadata_text():
    body = f"{weekly_review.METADATA_BEGIN}\n%FF\n{weekly_review.METADATA_END}"

    with pytest.raises(weekly_review.ReviewError, match=r"metadata.*JSON object"):
        weekly_review.parse_issue({"number": 42, "title": "Invalid issue", "body": body})


def test_parse_issue_requires_metadata():
    with pytest.raises(weekly_review.ReviewError, match="metadata comment"):
        weekly_review.parse_issue(
            {"number": 42, "title": "Old issue", "body": "## Summary\n\nNo metadata."}
        )


def test_issue_metadata_requires_line_range():
    metadata = {
        "file": "model/example.py",
        "lines": [10, 12],
        "commit": "c" * 40,
        "first_seen": "2026-12-09",
        "last_seen": "2026-12-09",
        "run_id": "100",
        "description": "description",
        "evidence": "evidence",
        "suggested_fix": "fix",
    }
    del metadata["lines"]
    body = "\n".join(
        (
            weekly_review.METADATA_BEGIN,
            weekly_review._encode_issue_metadata(metadata),
            weekly_review.METADATA_END,
        )
    )

    with pytest.raises(weekly_review.ReviewError, match="metadata lines"):
        weekly_review.parse_issue({"number": 42, "title": "Invalid issue", "body": body})
