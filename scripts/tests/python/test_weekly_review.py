# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the weekly review helper script."""

from __future__ import annotations

import http.client
import io
import json
import os
import subprocess
import sys
import urllib.error
from pathlib import Path
from typing import Any
from unittest import mock

import pytest
import weekly_review
import yaml


def _response() -> mock.MagicMock:
    response = mock.MagicMock()
    response.__enter__.return_value.read.return_value = b'{"ok": true}'
    return response


def _http_error(status: int, headers: dict[str, str] | None = None) -> urllib.error.HTTPError:
    hdrs = http.client.HTTPMessage()
    for name, value in (headers or {}).items():
        hdrs[name] = value
    return urllib.error.HTTPError(
        "https://api.github.com/repos/example/project/issues",
        status,
        "request failed",
        hdrs,
        io.BytesIO(b'{"message": "temporary failure"}'),
    )


def _mock_sleep_and_urlopen(responses: list[object]) -> tuple[Any, Any]:
    return (
        mock.patch.object(weekly_review.urllib.request, "urlopen", side_effect=responses),
        mock.patch.object(weekly_review.time, "sleep"),
    )


@pytest.mark.parametrize("method", ["GET", "PATCH"])
@pytest.mark.parametrize("status", [429, 500, 502, 503, 504])
def test_request_retries_transient_http_failures_for_safe_methods(method: str, status: int) -> None:
    github = weekly_review.GitHub(token=None, repo="example/project")
    urlopen, sleep = _mock_sleep_and_urlopen([_http_error(status), _response()])

    with urlopen as request_urlopen, sleep as request_sleep:
        result = github.request(method, "/issues")

    assert result == {"ok": True}
    assert request_urlopen.call_count == 2
    request_sleep.assert_called_once_with(1)


@pytest.mark.parametrize("retry_after", ["12", "120"])
def test_request_obeys_retry_after(retry_after: str) -> None:
    github = weekly_review.GitHub(token=None, repo="example/project")
    error = _http_error(403, {"Retry-After": retry_after})
    urlopen, sleep = _mock_sleep_and_urlopen([error, _response()])

    with urlopen, sleep as request_sleep:
        github.request("GET", "/issues")

    request_sleep.assert_called_once_with(int(retry_after))


@pytest.mark.parametrize("error", [urllib.error.URLError("connection reset"), TimeoutError()])
def test_request_retries_connection_failures(error: Exception) -> None:
    github = weekly_review.GitHub(token=None, repo="example/project")
    urlopen, sleep = _mock_sleep_and_urlopen([error, _response()])

    with urlopen as request_urlopen, sleep as request_sleep:
        result = github.request("GET", "/issues")

    assert result == {"ok": True}
    assert request_urlopen.call_count == 2
    request_sleep.assert_called_once_with(1)


def test_request_has_bounded_retries() -> None:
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
def test_request_does_not_retry_permanent_http_failures(status: int) -> None:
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


def test_request_does_not_retry_resource_creation() -> None:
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
def test_model_configuration_makes_context_window_optional(
    tmp_path: Path, context_window: int | None
) -> None:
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


def test_issue_metadata_preserves_all_finding_text() -> None:
    description = (
        "# Python comment in the description\n\n"
        "## Suggested fix inside the description\n\n"
        "```bash\n# shell comment\n```\n\n"
        "<!-- weekly-review:metadata\n-->\n\n100% exact"
    )
    evidence = "EVEDENCE: `model/example.py:40` shows the fault."
    suggested_fix = "FIXME: guard the empty case in the stencil loop."
    finding = {
        "title": "Example issue",
        "description": description,
        "evidence": evidence,
        "suggested_fix": suggested_fix,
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

    assert entry["description"] == description
    assert entry["evidence"] == evidence
    assert entry["suggested_fix"] == suggested_fix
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
    parsed = weekly_review.parse_issue({"number": 42, "title": finding["title"], "body": updated})
    assert parsed["description"] == description
    assert parsed["evidence"] == evidence
    assert parsed["suggested_fix"] == suggested_fix


def test_parse_issue_rejects_invalid_metadata_text() -> None:
    body = f"{weekly_review.METADATA_BEGIN}\n%FF\n{weekly_review.METADATA_END}"

    with pytest.raises(weekly_review.ReviewError, match=r"metadata.*JSON object"):
        weekly_review.parse_issue({"number": 42, "title": "Invalid issue", "body": body})


def test_parse_issue_requires_metadata() -> None:
    with pytest.raises(weekly_review.ReviewError, match="metadata comment"):
        weekly_review.parse_issue(
            {"number": 42, "title": "Old issue", "body": "## Summary\n\nNo metadata."}
        )


def test_issue_metadata_requires_line_range() -> None:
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


def _workspace(parent: Path) -> weekly_review.Workspace:
    return weekly_review.new_workspace(parent / "artifacts", parent / "checkout")


def test_panel_directory_rejects_escaping_parent_symlink(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    panel = outside / "1"
    panel.mkdir(parents=True)
    (panel / "1.json").write_text("{}")
    workspace = _workspace(tmp_path)
    (workspace.findings / "votes").symlink_to(outside, target_is_directory=True)

    with pytest.raises(weekly_review.PanelEvidenceError, match="escapes the workspace"):
        weekly_review._panel_directory(workspace.findings / "votes" / "1", workspace, panel_size=1)

    assert (panel / "1.json").read_text() == "{}"


def test_panel_reader_accepts_contained_files(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    panel = workspace.findings / "votes" / "1"
    panel.mkdir(parents=True)
    for index in (1, 2):
        vote = {"voter": "finding-skeptic", "verdict": "PASS", "reasoning": "Valid."}
        (panel / f"{index}.json").write_text(json.dumps(vote))

    assert (
        len(
            weekly_review.read_panel_votes(
                panel,
                workspace=workspace,
                panel_size=2,
                expected_voter="finding-skeptic",
                allowed_verdicts={"PASS"},
            )
        )
        == 2
    )


def test_transcript_readers_reject_linked_sessions_directory(tmp_path: Path) -> None:
    outside = tmp_path / "sessions"
    outside.mkdir()
    (outside / "secret.jsonl").write_text('{"type": "message"}\n')
    workspace = _workspace(tmp_path)
    sessions = workspace.pi_config / "sessions"
    sessions.symlink_to(outside, target_is_directory=True)

    with pytest.raises(weekly_review.ReviewError, match="escapes the workspace"):
        weekly_review.subagent_roles(sessions, workspace)
    with pytest.raises(weekly_review.ReviewError, match="escapes the workspace"):
        weekly_review.TranscriptWatcher(workspace).start()


def test_overview_path_rejects_linked_reports_directory(tmp_path: Path) -> None:
    outside = tmp_path / "outside-reports"
    outside.mkdir()
    (outside / "report.md").write_text("original")
    workspace = _workspace(tmp_path)
    workspace.reports.rmdir()
    workspace.reports.symlink_to(outside, target_is_directory=True)

    with pytest.raises(weekly_review.ReviewError, match="escapes the workspace"):
        weekly_review.overview_path(workspace)

    assert (outside / "report.md").read_text() == "original"


def test_workspace_json_rejects_linked_artifact(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    outside = tmp_path / "outside.json"
    outside.write_text('{"secret": "outside content"}')
    artifact = workspace.findings / "accepted.json"
    artifact.symlink_to(outside)

    with pytest.raises(weekly_review.ReviewError, match="escapes the workspace"):
        weekly_review.read_workspace_json(artifact, workspace)


def test_driver_validation_controls_artifact_upload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = _workspace(tmp_path)
    output = tmp_path / "github-output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    outside = tmp_path / "outside.txt"
    outside.write_text("secret")
    artifact = workspace.root / "artifact.txt"
    artifact.symlink_to(outside)

    with pytest.raises(weekly_review.ReviewError, match="escapes the workspace"):
        weekly_review.validate_workspace_artifacts(workspace)
    assert not output.exists()
    assert outside.read_text() == "secret"

    artifact.unlink()
    artifact.write_text("safe")
    weekly_review.validate_workspace_artifacts(workspace)
    assert output.read_text() == "artifacts_safe=true\n"

    workflow = yaml.safe_load(
        (
            Path(__file__).resolve().parents[3] / ".github" / "workflows" / "weekly-review.yml"
        ).read_text()
    )
    upload = next(
        step
        for step in workflow["jobs"]["review"]["steps"]
        if step.get("uses") == "actions/upload-artifact@v4"
    )
    assert upload["if"] == "always() && steps.review.outputs.artifacts_safe == 'true'"
    assert upload["with"]["name"] == "weekly-review-${{ github.run_id }}-${{ github.run_attempt }}"


@pytest.mark.parametrize("tag", [None, "", "latest", "LATEST", " latest "])
def test_awf_image_tag_rejects_unset_and_floating_tags(
    monkeypatch: pytest.MonkeyPatch, tag: str | None
) -> None:
    if tag is None:
        monkeypatch.delenv("AWF_IMAGE_TAG", raising=False)
    else:
        monkeypatch.setenv("AWF_IMAGE_TAG", tag)

    with pytest.raises(weekly_review.ReviewError):
        weekly_review.require_awf_image_tag()


@pytest.mark.parametrize("tag", ["v0.29.22", "v0.29.22@sha256:abc123"])
def test_awf_image_tag_accepts_released_tags(monkeypatch: pytest.MonkeyPatch, tag: str) -> None:
    monkeypatch.setenv("AWF_IMAGE_TAG", tag)

    assert weekly_review.require_awf_image_tag() == tag


def test_workflow_filename_comes_from_the_runner_reference(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(
        "GITHUB_WORKFLOW_REF",
        "example/project/.github/workflows/weekly-review.yml@refs/heads/main",
    )

    assert weekly_review.workflow_filename() == "weekly-review.yml"


def test_workflow_filename_is_required_only_in_ci(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GITHUB_WORKFLOW_REF", raising=False)
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    assert weekly_review.workflow_filename() is None

    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    with pytest.raises(weekly_review.ReviewError, match="Cannot identify"):
        weekly_review.workflow_filename()


@pytest.mark.parametrize("verdict", [[], {}, None, True, "unsupported"])
def test_fixedness_entry_rejects_invalid_verdict(verdict: object) -> None:
    with pytest.raises(weekly_review.ReviewError, match="Invalid fixedness entry"):
        weekly_review._fixedness_entry({"number": 123, "verdict": verdict})


def test_fixedness_entry_accepts_valid_verdict() -> None:
    assert weekly_review._fixedness_entry({"number": 123, "verdict": "fixed"}) == (123, "fixed")


def link_checkout(tmp_path: Path) -> tuple[Path, str]:
    root = tmp_path / "checkout"
    files = (
        "model/atmosphere/dycore/solve_nonhydro.py",
        "model/common/grid/geometry.py",
        "model/a/helpers.py",
        "model/b/helpers.py",
        "model/a/run.py",
        "model/a/diffusion.py",
        "model/b/diffusion.py",
    )
    for relative in files:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# fixture\n")
    for arguments in (
        ("init", "-q"),
        ("add", "-A"),
        (
            "-c",
            "user.email=review@example.test",
            "-c",
            "user.name=Review",
            "commit",
            "-qm",
            "fixture",
        ),
    ):
        subprocess.run(
            ["git", "-C", str(root), *arguments], check=True, capture_output=True, text=True
        )
    commit = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    return root, commit


def link(text: str, root: Path, commit: str, primary_file: str | None = None) -> str:
    return weekly_review.link_code_references(text, root, "example/project", commit, primary_file)


def test_link_code_references_resolves_repository_path_with_range(tmp_path: Path) -> None:
    root, commit = link_checkout(tmp_path)

    assert link("See model/atmosphere/dycore/solve_nonhydro.py:120-140.", root, commit) == (
        "See [model/atmosphere/dycore/solve_nonhydro.py:120-140]"
        f"(https://github.com/example/project/blob/{commit}"
        "/model/atmosphere/dycore/solve_nonhydro.py#L120-L140)."
    )


def test_link_code_references_links_single_line_code_span(tmp_path: Path) -> None:
    root, commit = link_checkout(tmp_path)

    assert link("`model/common/grid/geometry.py:42`", root, commit) == (
        "[`model/common/grid/geometry.py:42`]"
        f"(https://github.com/example/project/blob/{commit}"
        "/model/common/grid/geometry.py#L42)"
    )


def test_link_code_references_leaves_ambiguous_basename_plain(tmp_path: Path) -> None:
    root, commit = link_checkout(tmp_path)

    assert link("Review diffusion.py again.", root, commit) == "Review diffusion.py again."


def test_link_code_references_resolves_unique_basename(tmp_path: Path) -> None:
    root, commit = link_checkout(tmp_path)

    assert "blob/" in link("Check solve_nonhydro.py.", root, commit)
    assert "model/atmosphere/dycore/solve_nonhydro.py" in link(
        "Check solve_nonhydro.py.", root, commit
    )


def test_link_code_references_prefers_file_relative_to_primary(tmp_path: Path) -> None:
    root, commit = link_checkout(tmp_path)

    resolved = link("Check helpers.py:7.", root, commit, "model/a/run.py")

    assert "model/a/helpers.py#L7" in resolved


def test_link_code_references_keeps_fences_comments_links_and_urls(tmp_path: Path) -> None:
    root, commit = link_checkout(tmp_path)
    text = (
        "```\nmodel/common/grid/geometry.py:1\n```\n"
        "<!-- model/common/grid/geometry.py:2 -->\n"
        "[source](https://example.com/model/common/grid/geometry.py)\n"
        "https://example.com/model/common/grid/geometry.py\n"
    )

    assert link(text, root, commit) == text


def test_link_code_references_ignores_invalid_ranges_and_decimals(tmp_path: Path) -> None:
    root, commit = link_checkout(tmp_path)
    text = "Path model/common/grid/geometry.py:40-20 and value 1.5 stay plain."

    assert link(text, root, commit) == text


def test_link_code_references_is_disabled_without_checkout(tmp_path: Path) -> None:
    assert (
        weekly_review.link_code_references(
            "model/common/grid/geometry.py", None, "example/project", "c" * 40
        )
        == "model/common/grid/geometry.py"
    )


def test_json_requests_carry_a_json_content_type(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[Any] = []

    class Response:
        def __enter__(self) -> Response:
            return self

        def __exit__(self, *args: object) -> None:
            return

        def read(self) -> bytes:
            return b"{}"

    def fake_urlopen(request: urllib.request.Request, timeout: float | None = None) -> Response:
        captured.append(request.headers)
        return Response()

    monkeypatch.setattr(weekly_review.urllib.request, "urlopen", fake_urlopen)
    github = weekly_review.GitHub(None, "example/project")

    github.request("POST", "/issues", body={"title": "Example"})
    github.request("GET", "/issues")

    assert captured[0]["Content-type"] == "application/json"
    assert "Content-type" not in captured[1]


@pytest.mark.parametrize("status,creates_label", [(500, False), (404, True)])
def test_label_lookup_uses_the_status_code(
    monkeypatch: pytest.MonkeyPatch, status: int, creates_label: bool
) -> None:
    github = weekly_review.GitHub(None, "example/project")
    calls: list[str] = []

    def fake_request(method: str, path: str, *, body: dict | None = None) -> dict:
        calls.append(method)
        if method == "GET":
            raise weekly_review.GitHubHTTPError(
                "GitHub request failed with HTTP 500: the body mentions HTTP 404.", status
            )
        return {}

    monkeypatch.setattr(github, "request", fake_request)

    if creates_label:
        github.ensure_labels()
    else:
        with pytest.raises(weekly_review.GitHubHTTPError):
            github.ensure_labels()
        assert "POST" not in calls


def test_review_step_disables_workflow_commands_around_the_driver() -> None:
    workflow = yaml.safe_load(
        (
            Path(__file__).resolve().parents[3] / ".github" / "workflows" / "weekly-review.yml"
        ).read_text()
    )
    step = next(item for item in workflow["jobs"]["review"]["steps"] if item.get("id") == "review")
    script = step["run"]

    # The token must be unique per run, as the runner documentation requires.
    assert "openssl rand" in script
    stop = script.index("::stop-commands::")
    driver = script.index("./scripts/run weekly-review run")
    assert stop < driver
    # The token must never be emitted as a resume command.
    assert "::${end_token}::" not in script
