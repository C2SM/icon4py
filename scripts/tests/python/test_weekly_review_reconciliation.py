# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""Behavioral tests for weekly-review publication decisions."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
import typer
import weekly_review


COMMIT = "c" * 40
DATE = "2026-12-10"
RUN_ID = "100"
REPO = "example/project"


class RecordingGitHub:
    def __init__(self, issues: list[dict] | None = None) -> None:
        self.issues = list(issues or [])
        self.calls: list[dict] = []

    def check_publication_ready(self) -> None:
        return None

    def tracked_issues(self) -> list[dict]:
        return list(self.issues)

    def create_issue(self, title: str, body: str) -> int:
        self.calls.append({"action": "create", "title": title, "body": body})
        return 42

    def comment(self, number: int, body: str) -> None:
        self.calls.append({"action": "comment", "number": number, "body": body})

    def update(self, number: int, **fields: object) -> None:
        self.calls.append({"action": "update", "number": number, "fields": fields})

    def action_names(self) -> list[str]:
        return [call["action"] for call in self.calls]


def new_case(tmp_path: Path) -> tuple[weekly_review.RunConfig, weekly_review.RunContext]:
    workspace = weekly_review.new_workspace(tmp_path / "artifacts", tmp_path / "checkout")
    context = weekly_review.RunContext(
        workspace=workspace,
        commit=COMMIT,
        tracked=[],
        review_date=DATE,
        run_id=RUN_ID,
        run_url=f"https://github.com/{REPO}/actions/runs/{RUN_ID}",
    )
    reviewers_dir = tmp_path / "reviewers"
    reviewers_dir.mkdir(exist_ok=True)
    (reviewers_dir / "correctness.md").write_text("Check correctness.")
    config = weekly_review.RunConfig(
        checkout=tmp_path / "checkout",
        repo=REPO,
        panel_size=3,
        reviewers=("correctness",),
        reviewers_dir=reviewers_dir,
        model_id="example/model",
        model_base_url="https://example.test/v1",
    )
    return config, context


def finding() -> dict:
    return {
        "title": "Example finding",
        "description": "A description.",
        "evidence": "Evidence for the finding.",
        "file": "model/example.py",
        "lines": [10, 20],
        "suggested_fix": "A suggested fix.",
        "reviewer": "correctness-reviewer",
        "tags": ["correctness", "validation", "layering"],
    }


def write_result_files(
    context: weekly_review.RunContext,
    accepted: Sequence[object] = (),
    duplicates: Sequence[object] = (),
    fixedness: Sequence[object] = (),
) -> None:
    for filename, value in (
        ("accepted.json", accepted),
        ("duplicates.json", duplicates),
        ("fixedness.json", fixedness),
    ):
        (context.workspace.findings / filename).write_text(json.dumps(list(value)))


def write_panel(
    workspace: weekly_review.Workspace,
    directory: str,
    number: int,
    verdicts: list[str],
    voter: str,
    *,
    duplicate_targets: int | list[int] | None = None,
) -> None:
    panel = workspace.findings / directory / str(number)
    panel.mkdir(parents=True, exist_ok=True)
    for index, verdict in enumerate(verdicts, start=1):
        vote: dict[str, object] = {
            "voter": voter,
            "verdict": verdict,
            "reasoning": "Reason for this decision.",
        }
        if duplicate_targets is not None:
            target = (
                duplicate_targets[index - 1]
                if isinstance(duplicate_targets, list)
                else duplicate_targets
            )
            vote["duplicate_of"] = target
        (panel / f"{index}.json").write_text(json.dumps(vote))


def tracked_issue(state: str = "open", number: int = 1) -> dict:
    body = weekly_review.render_issue_body(
        finding(),
        repo=REPO,
        commit=COMMIT,
        date="2026-12-01",
        run_id="previous-run",
        panel_size=3,
    )
    labels = [{"name": "ai-review"}]
    if state == "invalid":
        labels.append({"name": "ai-review:invalid"})
    return {
        "number": number,
        "title": "Example finding",
        "state": "open" if state == "invalid" else state,
        "labels": labels,
        "body": body,
    }


def collect_results(
    config: weekly_review.RunConfig,
    context: weekly_review.RunContext,
    github: Any,
    notes: list[str],
) -> tuple[list[dict], list[dict], dict[int, str], list[dict]]:
    if not context.tracked and github.issues:
        context = dataclasses.replace(context, tracked=weekly_review.collect_tracked_issues(github))
    return weekly_review._collect_results(config, github, context, notes)


def apply_results(
    config: weekly_review.RunConfig,
    context: weekly_review.RunContext,
    github: Any,
    results: tuple[list[dict], list[dict], dict[int, str], list[dict]],
    publish: bool = True,
) -> list[dict]:
    return weekly_review.reconcile(
        github,
        accepted=results[0],
        duplicates=results[1],
        fixedness=results[2],
        tracked=results[3],
        repo=config.repo,
        commit=context.commit,
        date=context.review_date,
        run_id=context.run_id,
        panel_size=config.panel_size,
        publish=publish,
        actions=[],
        run_url=context.run_url,
    )


def test_only_full_pass_panel_creates_issue(tmp_path: Path) -> None:
    config, context = new_case(tmp_path)
    github = RecordingGitHub()
    write_result_files(context, accepted=[dict(finding(), candidate_index=1)])
    write_panel(context.workspace, "votes", 1, ["PASS", "REJECT", "PASS"], "finding-skeptic")

    accepted, _, _, _ = collect_results(config, context, github, [])
    assert accepted == []
    apply_results(config, context, github, ([], [], {}, []))
    assert github.calls == []

    write_panel(context.workspace, "votes", 1, ["PASS", "PASS", "PASS"], "finding-skeptic")
    accepted, _, _, _ = collect_results(config, context, github, [])
    assert len(accepted) == 1
    apply_results(config, context, github, (accepted, [], {}, []))
    assert github.action_names() == ["create"]
    assert github.calls[0]["title"] == "Example finding"


def test_duplicate_panel_changes_existing_issue_once(tmp_path: Path) -> None:
    config, context = new_case(tmp_path)
    github = RecordingGitHub([tracked_issue()])
    duplicate = {
        "finding": finding(),
        "candidate_index": 1,
        "duplicate_of": 1,
        "reasoning": "Same root cause.",
    }
    write_result_files(context, duplicates=[duplicate])
    write_panel(
        context.workspace, "votes", 1, ["DUPLICATE"] * 3, "finding-skeptic", duplicate_targets=1
    )

    results = collect_results(config, context, github, [])
    apply_results(config, context, github, results)

    assert github.action_names() == ["update", "comment"]
    assert github.calls[0]["number"] == 1
    assert "3 of 3 votes matched issue #1" in github.calls[1]["body"]


def test_conflicting_duplicate_targets_do_not_publish(tmp_path: Path) -> None:
    config, context = new_case(tmp_path)
    github = RecordingGitHub([tracked_issue()])
    duplicate = {
        "finding": finding(),
        "candidate_index": 1,
        "duplicate_of": 1,
        "reasoning": "Same root cause.",
    }
    write_result_files(context, duplicates=[duplicate])
    write_panel(
        context.workspace,
        "votes",
        1,
        ["DUPLICATE"] * 3,
        "finding-skeptic",
        duplicate_targets=[1, 2, 1],
    )

    _, duplicates, _, _ = collect_results(config, context, github, [])
    assert duplicates == []
    apply_results(
        config, context, github, ([], duplicates, {}, [weekly_review.parse_issue(github.issues[0])])
    )
    assert github.calls == []


def test_newly_invalid_duplicate_target_is_not_modified(tmp_path: Path) -> None:
    config, context = new_case(tmp_path)
    issue = tracked_issue()
    github = RecordingGitHub([issue])
    context = dataclasses.replace(context, tracked=weekly_review.collect_tracked_issues(github))
    github.issues = [tracked_issue(state="invalid")]
    duplicate = {
        "finding": finding(),
        "candidate_index": 1,
        "duplicate_of": 1,
        "reasoning": "Same root cause.",
    }
    write_result_files(context, duplicates=[duplicate])
    write_panel(
        context.workspace, "votes", 1, ["DUPLICATE"] * 3, "finding-skeptic", duplicate_targets=1
    )

    apply_results(config, context, github, collect_results(config, context, github, []))

    assert github.calls == []


def test_unanimous_fixed_panel_closes_issue(tmp_path: Path) -> None:
    config, context = new_case(tmp_path)
    github = RecordingGitHub([tracked_issue()])
    write_result_files(context, fixedness=[{"number": 1, "verdict": "fixed"}])
    write_panel(context.workspace, "fixedness", 1, ["fixed"] * 3, "fixedness-checker")

    apply_results(config, context, github, collect_results(config, context, github, []))

    assert github.action_names() == ["comment", "update"]
    assert github.calls[-1]["fields"] == {"state": "closed", "state_reason": "completed"}


def test_persists_majority_only_adds_comment(tmp_path: Path) -> None:
    config, context = new_case(tmp_path)
    github = RecordingGitHub([tracked_issue()])
    write_result_files(context, fixedness=[{"number": 1, "verdict": "persists"}])
    write_panel(
        context.workspace, "fixedness", 1, ["persists", "persists", "unknown"], "fixedness-checker"
    )

    apply_results(config, context, github, collect_results(config, context, github, []))

    assert github.action_names() == ["comment"]


def test_malformed_fixedness_panel_cannot_close_issue(tmp_path: Path) -> None:
    config, context = new_case(tmp_path)
    github = RecordingGitHub([tracked_issue()])
    write_result_files(context, fixedness=[{"number": 1, "verdict": "fixed"}])
    write_panel(
        context.workspace, "fixedness", 1, ["fixed", "bad-verdict", "fixed"], "fixedness-checker"
    )
    notes: list[str] = []

    _, _, fixedness, _ = collect_results(config, context, github, notes)
    assert fixedness == {1: "unknown"}
    apply_results(config, context, github, ([], [], fixedness, []))
    assert github.calls == []
    assert notes and "changed to 'unknown'" in notes[0]


def test_eligible_issue_requires_final_verdict(tmp_path: Path) -> None:
    config, context = new_case(tmp_path)
    github = RecordingGitHub([tracked_issue()])

    write_result_files(context)
    with pytest.raises(weekly_review.ReviewError, match="Missing fixedness verdicts"):
        collect_results(config, context, github, [])

    assert github.calls == []


def test_issue_closed_during_review_does_not_require_verdict(tmp_path: Path) -> None:
    config, context = new_case(tmp_path)
    github = RecordingGitHub([tracked_issue()])
    write_result_files(context)
    context = dataclasses.replace(context, tracked=weekly_review.collect_tracked_issues(github))
    github.issues = []

    results = collect_results(config, context, github, [])

    assert results[2] == {}
    assert github.calls == []


def test_dry_run_records_plan_without_mutating_issues(tmp_path: Path) -> None:
    config, context = new_case(tmp_path)
    github = RecordingGitHub()
    write_result_files(context, accepted=[dict(finding(), candidate_index=1)])
    write_panel(context.workspace, "votes", 1, ["PASS"] * 3, "finding-skeptic")

    results = collect_results(config, context, github, [])
    actions = apply_results(config, context, github, results, publish=False)

    assert github.calls == []
    assert [action["action"] for action in actions] == ["new"]


def test_complete_review_checks_findings(tmp_path: Path) -> None:
    config, context = new_case(tmp_path)
    (context.workspace.reports / "report.md").write_text("# Review report\n")
    reviewer_file = context.workspace.findings / "correctness.json"
    reviewer_file.write_text(json.dumps({"reviewer": "correctness-reviewer", "findings": []}))
    weekly_review.require_complete_review(config, context.workspace)

    for malformed in (None, [None], ["not-an-object"]):
        reviewer_file.write_text(
            json.dumps({"reviewer": "correctness-reviewer", "findings": malformed})
        )
        with pytest.raises(weekly_review.ReviewError, match="Incomplete review"):
            weekly_review.require_complete_review(config, context.workspace)


def test_statistics_warns_and_continues_after_malformed_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, context = new_case(tmp_path)
    sessions = context.workspace.pi_config / "sessions"
    sessions.mkdir()
    transcript = sessions / "orchestrator.jsonl"
    events = [
        [],
        {"type": "custom", "customType": "subagents:record", "data": []},
        {"type": "message", "message": [], "timestamp": "bad"},
        {"type": "message", "message": {"usage": "bad"}},
        {
            "type": "message",
            "timestamp": "not-a-time",
            "message": {"role": "assistant", "usage": {"input": 12}},
        },
        {
            "type": "message",
            "message": {
                "role": "assistant",
                "content": [{"type": "text", "text": None}],
            },
        },
    ]
    transcript.write_text("\n".join(json.dumps(event) for event in events) + "\n")

    warnings: list[str] = []
    monkeypatch.setattr(weekly_review, "warn", warnings.append)
    roles = weekly_review.subagent_roles(sessions, context.workspace)
    watcher = weekly_review.TranscriptWatcher(context.workspace)
    for event in events:
        watcher._print_line(transcript, json.dumps(event))
    statistics = weekly_review.session_statistics(transcript, "unknown", roles)

    assert statistics["elapsed_seconds"] is None
    assert statistics["tokens"]["input"] == 12
    assert statistics["role"] == "unknown"
    assert warnings
    assert all(transcript.name in warning for warning in warnings)
    assert any("malformed transcript records" in warning for warning in warnings)
    assert any("malformed timestamps" in warning for warning in warnings)
    assert any("malformed transcript data" in warning for warning in warnings)


@pytest.mark.parametrize("bad_output", ["report.md", "statistics.json"])
def test_invalid_output_types_stop_before_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_output: str
) -> None:
    config, context = new_case(tmp_path)
    github = RecordingGitHub()
    monkeypatch.setenv("GITHUB_TOKEN", "offline-test-token")
    monkeypatch.setenv("AWF_IMAGE_TAG", "v0.29.22")
    monkeypatch.setattr(weekly_review, "GitHub", lambda token, repo: github)
    monkeypatch.setattr(
        weekly_review, "_prepare_run", lambda config, github, started, notes=None: context
    )
    monkeypatch.setattr(weekly_review, "prepare_pi_packages", lambda workspace, reviewers_dir: None)
    if bad_output == "statistics.json":
        (context.workspace.reports / "report.md").write_text("# Review\n")
    monkeypatch.setattr(
        weekly_review,
        "launch_awf",
        lambda config, workspace: (
            (
                workspace.reports / bad_output
                if bad_output == "report.md"
                else workspace.root / bad_output
            ).mkdir()
            or 0
        ),
    )
    monkeypatch.setattr(
        weekly_review,
        "collect_statistics",
        lambda workspace, elapsed: {
            "tokens": {},
            "orchestrator_sessions": [],
            "subagent_sessions": [],
        },
    )
    monkeypatch.setattr(weekly_review, "append_report", lambda *args, **kwargs: None)

    def results_must_not_start(
        config: weekly_review.RunConfig,
        github: Any,
        context: weekly_review.RunContext,
        notes: list[str],
    ) -> None:
        raise AssertionError("Invalid output was accepted for reconciliation")

    monkeypatch.setattr(weekly_review, "_collect_results", results_must_not_start)
    with pytest.raises(weekly_review.ReviewError, match="regular file"):
        weekly_review.run_pipeline(config, publish=True)

    assert github.calls == []


def offline_pipeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, github: Any = None
) -> tuple[weekly_review.RunConfig, weekly_review.RunContext, Any]:
    config, context = new_case(tmp_path)
    github = github or RecordingGitHub()
    monkeypatch.setenv("GITHUB_TOKEN", "offline-test-token")
    monkeypatch.setenv("AWF_IMAGE_TAG", "v0.29.22")
    monkeypatch.setattr(weekly_review, "GitHub", lambda token, repo: github)
    monkeypatch.setattr(
        weekly_review, "_prepare_run", lambda config, github, started, notes=None: context
    )
    monkeypatch.setattr(weekly_review, "prepare_pi_packages", lambda workspace, reviewers_dir: None)
    return config, context, github


def test_finalization_failure_does_not_replace_primary_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config, _, _ = offline_pipeline(tmp_path, monkeypatch)

    def failed_review(config: weekly_review.RunConfig, workspace: weekly_review.Workspace) -> int:
        raise weekly_review.ReviewError("Review step failed.")

    monkeypatch.setattr(weekly_review, "launch_awf", failed_review)

    def failed_statistics(
        workspace: weekly_review.Workspace, elapsed: float | None
    ) -> dict[str, object]:
        raise RuntimeError("Statistics collection failed.")

    monkeypatch.setattr(weekly_review, "collect_statistics", failed_statistics)

    with pytest.raises(weekly_review.ReviewError, match="Review step failed") as captured:
        weekly_review.run_pipeline(config, publish=True)

    assert any("Finalization also failed" in note for note in captured.value.__notes__)


def test_finalization_failure_without_primary_error_is_loud(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config, context, _ = offline_pipeline(tmp_path, monkeypatch)
    (context.workspace.reports / "report.md").write_text("# Review report\n")
    (context.workspace.findings / "correctness.json").write_text(
        json.dumps({"reviewer": "correctness-reviewer", "findings": []})
    )
    write_result_files(context)
    monkeypatch.setattr(weekly_review, "launch_awf", lambda config, workspace: 0)

    def failed_statistics(
        workspace: weekly_review.Workspace, elapsed: float | None
    ) -> dict[str, object]:
        raise RuntimeError("Statistics collection failed.")

    monkeypatch.setattr(weekly_review, "collect_statistics", failed_statistics)

    with pytest.raises(RuntimeError, match="Statistics collection failed"):
        weekly_review.run_pipeline(config, publish=True)


def test_report_gets_exactly_one_host_run_header(tmp_path: Path) -> None:
    _, context = new_case(tmp_path)
    report = context.workspace.reports / "report.md"
    narrative = "# Weekly review\n\nThe narrative stays.\n"
    report.write_text(narrative)
    stats: dict[str, object] = {
        "elapsed_seconds": None,
        "tokens": {"totalTokens": 0},
        "orchestrator_sessions": [],
        "subagent_sessions": [],
    }

    weekly_review.append_report(
        context.workspace,
        actions=[],
        publish=False,
        stats=stats,
        run_id=RUN_ID,
        run_url=f"https://github.com/{REPO}/actions/runs/{RUN_ID}",
        review_date=DATE,
        repo=REPO,
        commit=COMMIT,
    )

    text = report.read_text()
    assert text.count("- **Run:**") == 1
    assert text.count("- **Date:**") == 1
    assert text.count("- **icon4py commit:**") == 1
    assert f"- **Date:** {DATE}" in text
    assert f"actions/runs/{RUN_ID}" in text
    assert COMMIT in text
    assert narrative in text


def test_list_valued_accepted_text_is_skipped(tmp_path: Path) -> None:
    config, context = new_case(tmp_path)
    github = RecordingGitHub()
    candidate = dict(finding(), candidate_index=1)
    candidate["description"] = ["First point.", "Second point."]
    write_result_files(context, accepted=[candidate])
    write_panel(context.workspace, "votes", 1, ["PASS"] * 3, "finding-skeptic")

    notes: list[str] = []
    accepted, _, _, _ = collect_results(config, context, github, notes)
    apply_results(config, context, github, ([], [], {}, []))

    assert accepted == []
    assert notes and "Example finding" in notes[0]
    assert github.calls == []


def test_reviewer_file_rejects_list_valued_text(tmp_path: Path) -> None:
    config, context = new_case(tmp_path)
    (context.workspace.reports / "report.md").write_text("# Review\n")
    reviewer_file = context.workspace.findings / "correctness.json"
    bad = dict(finding(), description=["First point.", "Second point."])
    reviewer_file.write_text(json.dumps({"reviewer": "correctness-reviewer", "findings": [bad]}))

    with pytest.raises(weekly_review.ReviewError, match="must be a non-empty string"):
        weekly_review.require_complete_review(config, context.workspace)


def issue_created_by_actions_run() -> str:
    return weekly_review.render_issue_body(
        finding(),
        repo=REPO,
        commit=COMMIT,
        date="2026-12-01",
        run_id="46712540234",
        panel_size=3,
        run_url=f"https://github.com/{REPO}/actions/runs/46712540234",
    )


def test_local_run_update_removes_stale_run_url() -> None:
    body = issue_created_by_actions_run()
    entry = weekly_review.parse_issue({"number": 1, "title": "Example", "body": body})
    visible = body[body.index(weekly_review.METADATA_END) :]

    updated = weekly_review.update_last_seen(entry, DATE, "local-20261210-143000")
    metadata = weekly_review._issue_metadata(updated)

    assert metadata["run_id"] == "local-20261210-143000"
    assert "run_url" not in metadata
    assert updated[updated.index(weekly_review.METADATA_END) :] == visible


def test_actions_run_update_replaces_run_url() -> None:
    body = issue_created_by_actions_run()
    entry = weekly_review.parse_issue({"number": 1, "title": "Example", "body": body})

    updated = weekly_review.update_last_seen(
        entry, DATE, "46712599999", f"https://github.com/{REPO}/actions/runs/46712599999"
    )
    metadata = weekly_review._issue_metadata(updated)

    assert metadata["run_url"] == f"https://github.com/{REPO}/actions/runs/46712599999"


def test_tracked_issue_without_metadata_is_skipped() -> None:
    hand_written = {
        "number": 7,
        "title": "Hand-written issue",
        "state": "open",
        "labels": [{"name": "ai-review"}],
        "body": "No hidden metadata here.",
    }
    github = RecordingGitHub([hand_written])
    notes: list[str] = []

    assert weekly_review.collect_tracked_issues(github, notes) == []
    assert len(notes) == 1
    assert "#7" in notes[0]
    assert "Hand-written issue" in notes[0]


def test_watcher_start_failure_keeps_the_containment_error(tmp_path: Path) -> None:
    _, context = new_case(tmp_path)
    outside = tmp_path / "outside-sessions"
    outside.mkdir()
    sessions = context.workspace.pi_config / "sessions"
    sessions.symlink_to(outside, target_is_directory=True)
    watcher = weekly_review.TranscriptWatcher(context.workspace)

    with pytest.raises(weekly_review.ReviewError, match="escapes the workspace"):
        watcher.start()

    watcher.stop()


def test_list_valued_duplicate_text_is_skipped(tmp_path: Path) -> None:
    config, context = new_case(tmp_path)
    github = RecordingGitHub([tracked_issue()])
    duplicate = {
        "finding": dict(finding(), description=["First point.", "Second point."]),
        "candidate_index": 1,
        "duplicate_of": 1,
        "reasoning": "Same root cause.",
    }
    write_result_files(context, duplicates=[duplicate])
    write_panel(
        context.workspace, "votes", 1, ["DUPLICATE"] * 3, "finding-skeptic", duplicate_targets=1
    )
    notes: list[str] = []

    _, duplicates, _, _ = collect_results(config, context, github, notes)
    apply_results(
        config, context, github, ([], duplicates, {}, [weekly_review.parse_issue(github.issues[0])])
    )

    assert duplicates == []
    assert notes and "duplicate" in notes[0].lower()
    assert github.calls == []


def test_cli_reports_a_missing_reviewers_directory(tmp_path: Path) -> None:
    with pytest.raises(typer.Exit) as captured:
        weekly_review.run(
            checkout=tmp_path,
            repo="example/project",
            panel_size=3,
            model_id="example/model",
            model_base_url="https://example.test/v1",
            reviewers_dir=tmp_path / "missing",
        )

    assert captured.value.exit_code == 1
