#!/usr/bin/env -S uv run -q --frozen --isolated --python 3.12 --only-group scripts python3
#
# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""Weekly icon4py review published as GitHub issues.

The host collects tracked issues, prepares pi packages, and reconciles findings.
AWF isolates the agent. Its API proxy holds the upstream inference credential.

Use ``scripts/run weekly-review run --help`` for the required run configuration.
Local invocations are dry runs unless ``--publish`` is explicit.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any, Protocol
from zoneinfo import ZoneInfo

import typer


cli = typer.Typer(name="weekly-review", no_args_is_help=True, help=__doc__)

logging.basicConfig(
    stream=sys.stdout,
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
LOGGER = logging.getLogger("weekly-review")
TZ = ZoneInfo("Europe/Zurich")
DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "weekly-review"
GITHUB_TIMEOUT = 60
GITHUB_MAX_ATTEMPTS = 4
GITHUB_TRANSIENT_STATUSES = {429, 500, 502, 503, 504}

MARKER_LABEL = "ai-review"
NEEDS_TRIAGE_LABEL = "ai-review:needs-triage"
CONFIRMED_LABEL = "ai-review:confirmed"
INVALID_LABEL = "ai-review:invalid"
LABELS = {
    MARKER_LABEL: {"color": "1d76db", "description": "Filed by the weekly review"},
    NEEDS_TRIAGE_LABEL: {"color": "fbca04", "description": "Finding not checked by a human"},
    CONFIRMED_LABEL: {"color": "0e8a16", "description": "Human-confirmed review finding"},
    INVALID_LABEL: {"color": "e99695", "description": "Human-rejected review finding"},
}
FIXEDNESS_VALUES = {"fixed", "persists", "unknown", "not-detected"}
METADATA_BEGIN = "<!-- weekly-review:metadata"
METADATA_END = "-->"
TEXT_FINDING_FIELDS = (
    "title",
    "description",
    "evidence",
    "file",
    "suggested_fix",
    "reviewer",
)


class ReviewError(RuntimeError):
    """An explicitly surfaced pipeline failure."""


class GitHubHTTPError(ReviewError):
    """A non-retryable GitHub response, with its HTTP status."""

    def __init__(self, message: str, status: int) -> None:
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class RunConfig:
    checkout: Path
    repo: str
    panel_size: int
    reviewers: tuple[str, ...]
    reviewers_dir: Path
    model_id: str
    model_base_url: str
    model_context_window: int | None = None
    artifacts_dir: Path | None = None


@dataclass(frozen=True)
class Workspace:
    root: Path
    pi_config: Path
    findings: Path
    reports: Path
    review_config: Path
    awf_config: Path


def log(message: str) -> None:
    LOGGER.info(message)


def warn(message: str) -> None:
    LOGGER.warning(message)


def now() -> datetime:
    return datetime.now(TZ)


def find_or_raise(name: str) -> str:
    path = shutil.which(name)
    if not path:
        raise ReviewError(f"Required executable '{name}' not found.")
    return path


def require_repo(repo: str) -> None:
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo):
        raise ReviewError(f"Invalid GitHub repository '{repo}'.")


def require_endpoint(endpoint: str) -> None:
    if not endpoint.strip():
        raise ReviewError("Model base URL must be set.")
    parsed = urllib.parse.urlparse(endpoint)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ReviewError(f"Invalid model endpoint '{endpoint}'.")


def require_awf_image_tag() -> str:
    image_tag = (os.environ.get("AWF_IMAGE_TAG") or "").strip()
    if not image_tag:
        raise ReviewError(
            "AWF_IMAGE_TAG must be set to the runtime image tag of the installed AWF release; "
            "the setup action exports it as its image-tag output."
        )
    if image_tag.split(",", 1)[0].strip().lower() in {"", "latest"}:
        raise ReviewError(
            "AWF_IMAGE_TAG must name a released AWF version; the floating 'latest' tag is not allowed."
        )
    return image_tag


def require_checkout(checkout: Path) -> str:
    result = subprocess.run(
        ["git", "-C", str(checkout), "rev-parse", "--verify", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode or not result.stdout.strip():
        raise ReviewError(
            f"Cannot resolve the icon4py checkout HEAD: '{checkout}'.\n{result.stderr.strip()}"
        )
    return result.stdout.strip()


def new_workspace(base: Path | None, checkout: Path) -> Workspace:
    if base is None:
        local_base = checkout / "_local"
        local_base.mkdir(exist_ok=True)
        base = Path(tempfile.mkdtemp(prefix="weekly-review-", dir=local_base))
    else:
        base.mkdir(parents=True, exist_ok=True)
    root = base / now().strftime("%Y%m%d-%H%M%S")
    try:
        root.mkdir()
    except FileExistsError as exc:
        raise ReviewError(f"Run workspace '{root}' already exists.") from exc
    workspace = Workspace(
        root=root,
        pi_config=root / "pi-config",
        findings=root / "findings",
        reports=root / "reports",
        review_config=root / "review.json",
        awf_config=root / "awf.json",
    )
    for path in (workspace.pi_config, workspace.findings, workspace.reports):
        path.mkdir()
    log(f"Run workspace: {root}")
    return workspace


def _github_retry_delay(
    method: str, error: urllib.error.URLError | TimeoutError, attempt: int
) -> int | None:
    if method not in {"GET", "PATCH"} or attempt + 1 >= GITHUB_MAX_ATTEMPTS:
        return None
    if not isinstance(error, urllib.error.HTTPError):
        return 2**attempt
    retry_after = error.headers.get("Retry-After")
    if error.code not in GITHUB_TRANSIENT_STATUSES and not (
        error.code == 403 and retry_after is not None
    ):
        return None
    if retry_after is not None:
        try:
            return max(0, int(retry_after))
        except ValueError:
            pass
    return 2**attempt


class GitHub:
    def __init__(self, token: str | None, repo: str):
        self.token = token
        self.repo = repo
        self.base = f"https://api.github.com/repos/{repo}"

    @property
    def authenticated(self) -> bool:
        return self.token is not None

    def request(self, method: str, path: str, *, body: dict | None = None) -> dict | list | None:
        url = path if path.startswith("https://") else self.base + path
        headers = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
        if body is not None:
            headers["Content-Type"] = "application/json"
        if self.token:
            headers["Authorization"] = "Bearer " + self.token
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode() if body is not None else None,
            headers=headers,
            method=method,
        )
        for attempt in range(GITHUB_MAX_ATTEMPTS):
            try:
                with urllib.request.urlopen(req, timeout=GITHUB_TIMEOUT) as response:
                    text = response.read().decode()
                    return json.loads(text) if text else None
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode(errors="replace")[:500]
                delay = _github_retry_delay(method, exc, attempt)
                if delay is None:
                    raise GitHubHTTPError(
                        f"GitHub request '{method} {url}' failed with HTTP {exc.code}: {detail}.",
                        exc.code,
                    ) from exc
            except (urllib.error.URLError, TimeoutError) as exc:
                detail = str(exc)
                delay = _github_retry_delay(method, exc, attempt)
                if delay is None:
                    raise ReviewError(f"GitHub request '{method} {url}' failed: {detail}.") from exc
            warn(
                f"GitHub request '{method} {url}' failed temporarily: {detail}. "
                f"Retrying in {delay}s (attempt {attempt + 2}/{GITHUB_MAX_ATTEMPTS})."
            )
            time.sleep(delay)
        raise AssertionError("The retry loop must return a response or raise an error.")

    def paginate(self, path: str, params: dict) -> list:
        output: list = []
        for page in range(1, 1000):
            query = urllib.parse.urlencode(dict(params, per_page=100, page=page))
            batch = self.request("GET", f"{path}?{query}")
            if not batch:
                break
            output.extend(batch)
            if len(batch) < 100:
                break
        return output

    def check_publication_ready(self) -> None:
        metadata = self.request("GET", f"https://api.github.com/repos/{self.repo}")
        if not isinstance(metadata, dict) or metadata.get("has_issues") is not True:
            raise ReviewError(
                f"Issues are disabled on '{self.repo}'; enable them before publishing."
            )
        self.ensure_labels()

    def ensure_labels(self) -> None:
        for name, spec in LABELS.items():
            try:
                self.request("GET", f"/labels/{urllib.parse.quote(name)}")
            except GitHubHTTPError as exc:
                if exc.status != 404:
                    raise
                self.request("POST", "/labels", body={"name": name, **spec})
                log(f"Created label {name}")

    def tracked_issues(self) -> list[dict]:
        return self.paginate("/issues", {"state": "all", "labels": MARKER_LABEL, "sort": "created"})

    def create_issue(self, title: str, body: str) -> int:
        issue = self.request(
            "POST",
            "/issues",
            body={"title": title, "body": body, "labels": [MARKER_LABEL, NEEDS_TRIAGE_LABEL]},
        )
        assert isinstance(issue, dict)
        return issue["number"]

    def comment(self, number: int, body: str) -> None:
        self.request("POST", f"/issues/{number}/comments", body={"body": body})

    def update(self, number: int, **fields: object) -> None:
        self.request("PATCH", f"/issues/{number}", body=fields)


def _encode_issue_metadata(metadata: dict) -> str:
    return urllib.parse.quote(json.dumps(metadata), safe="")


def _issue_metadata(body: str) -> dict:
    start = body.find(METADATA_BEGIN)
    end = body.find(METADATA_END, start)
    if start < 0 or end < start:
        raise ReviewError("Issue body must contain a metadata comment.")
    metadata_text = body[start + len(METADATA_BEGIN) : end].strip()
    try:
        metadata = json.loads(
            urllib.parse.unquote(metadata_text, encoding="utf-8", errors="strict")
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ReviewError("Issue metadata must contain a percent-encoded JSON object.") from exc
    if not isinstance(metadata, dict):
        raise ReviewError("Issue metadata must contain a percent-encoded JSON object.")
    text_fields = (
        "file",
        "commit",
        "first_seen",
        "last_seen",
        "run_id",
        "description",
        "evidence",
        "suggested_fix",
    )
    allowed_fields = {"lines", "run_url", *text_fields}
    unknown_fields = set(metadata) - allowed_fields
    if unknown_fields:
        raise ReviewError(
            f"Issue metadata contains unknown fields: {', '.join(sorted(unknown_fields))}."
        )
    for key in text_fields:
        if not isinstance(metadata.get(key), str) or not metadata[key].strip():
            raise ReviewError(f"Issue metadata field '{key}' must be a non-empty string.")
    if "run_url" in metadata and not isinstance(metadata["run_url"], str):
        raise ReviewError("Issue metadata field 'run_url' must be a string.")
    error = _line_range_error(metadata)
    if error:
        raise ReviewError(f"Issue metadata {error}.")
    return metadata


def parse_issue(issue: dict) -> dict:
    body = issue.get("body") or ""
    metadata = _issue_metadata(body)
    return {
        **metadata,
        "number": issue["number"],
        "title": issue["title"],
        "source_body": body,
    }


class IssueSource(Protocol):
    """Reads the issues tracked by the review; only what collection needs."""

    def tracked_issues(self) -> list[dict]: ...


def collect_tracked_issues(
    github: IssueSource, validation_notes: list[str] | None = None
) -> list[dict]:
    entries = []
    for issue in github.tracked_issues():
        if "pull_request" in issue:
            continue
        labels = {label["name"] for label in issue.get("labels", [])}
        if INVALID_LABEL in labels:
            state = "invalid"
        elif issue.get("state") == "open":
            state = "open"
        else:
            # Closed issues are never reopened. A recurrence is a new finding,
            # not a reopening against an old issue.
            continue
        try:
            parsed = parse_issue(issue)
        except ReviewError as exc:
            record_validation_issue(
                validation_notes,
                f"Issue #{issue.get('number')} '{issue.get('title')}' was skipped: {exc}",
            )
            continue
        entries.append({"state": state, **parsed})
    return entries


def public_issue_entry(entry: dict) -> dict:
    return {key: value for key, value in entry.items() if key != "source_body"}


def file_link(repo: str, commit: str, file: str, lines: list[int] | None = None) -> str:
    url = f"https://github.com/{repo}/blob/{commit}/{file}"
    if not lines:
        return url
    if len(lines) == 2 and lines[1] > lines[0]:
        return f"{url}#L{lines[0]}-L{lines[1]}"
    return f"{url}#L{lines[0]}"


def workflow_run_metadata(started: datetime, repo: str) -> tuple[str, str | None]:
    if os.environ.get("GITHUB_ACTIONS") != "true":
        return f"local-{started.strftime('%Y%m%d-%H%M%S')}", None
    run_id = os.environ.get("GITHUB_RUN_ID", "")
    if not run_id.isascii() or not run_id.isdigit() or int(run_id) < 1:
        raise ReviewError("Invalid GitHub run id.")
    attempt = os.environ.get("GITHUB_RUN_ATTEMPT", "1")
    if not attempt.isascii() or not attempt.isdigit() or int(attempt) < 1:
        raise ReviewError("Invalid GitHub run attempt.")
    server = (os.environ.get("GITHUB_SERVER_URL") or "https://github.com").rstrip("/")
    url = f"{server}/{repo}/actions/runs/{run_id}"
    if int(attempt) > 1:
        url += f"/attempts/{attempt}"
    return run_id, url


def run_reference(run_id: str | None, run_url: str | None) -> str:
    if run_url:
        return f"[GitHub Actions run]({run_url})"
    return f"`{run_id}`"


@lru_cache(maxsize=4)
def tracked_source_files(checkout: str, commit: str) -> tuple[str, ...]:
    result = subprocess.run(
        ["git", "-C", checkout, "ls-tree", "-r", "--name-only", "-z", commit],
        check=False,
        capture_output=True,
        text=True,
        errors="replace",
        timeout=120,
    )
    if result.returncode:
        raise ReviewError(
            f"Cannot load source files at commit '{commit}': {result.stderr.strip()}."
        )
    return tuple(path for path in result.stdout.split(chr(0)) if path)


def source_path_for_reference(
    reference: str,
    checkout: Path,
    commit: str,
    primary_file: str | None = None,
) -> str | None:
    root = checkout.resolve()
    candidate = Path(reference)
    if candidate.is_absolute():
        try:
            relative = candidate.resolve().relative_to(root).as_posix()
        except ValueError:
            return None
    else:
        relative = reference
        while relative.startswith("./"):
            relative = relative[2:]
    if not relative or ".." in Path(relative).parts:
        return None

    files = set(tracked_source_files(str(root), commit))
    if primary_file and "/" not in relative:
        primary = Path(primary_file)
        if relative == primary.name and primary_file in files:
            return primary_file
        local = (primary.parent / relative).as_posix()
        if local in files:
            return local
    if relative in files:
        return relative
    matches = [path for path in files if path.endswith("/" + relative)]
    return matches[0] if len(matches) == 1 else None


CODE_REFERENCE_RE = re.compile(
    r"(?<![\w/.\-])"
    r"(?P<code>`)?"
    r"(?P<path>/?(?:[\w.-]+/)*[\w.-]+\.[A-Za-z0-9_]+)"
    r"(?::(?P<start>\d+)(?:[-\u2013](?P<end>\d+))?)?"
    r"(?(code)`)"
    r"(?!\d)"
)

MARKDOWN_LINK_RE = re.compile(r"(\[[^\]\n]+\]\([^)\n]+\))")


def link_code_references(
    text: str,
    checkout: Path | None,
    repo: str | None,
    commit: str | None,
    primary_file: str | None = None,
) -> str:
    if not text or checkout is None or repo is None or commit is None:
        return text
    root = checkout.resolve()

    def expand_fragment(fragment: str) -> str:
        def replace(match: re.Match) -> str:
            prefix = fragment.rfind("://", 0, match.start())
            if prefix >= 0:
                space = fragment.find(" ", prefix, match.start())
                if space < 0 or match.start() < space:
                    return match.group(0)
            following = match.string[match.end() :]
            if len(following) > 1 and following[0] == "." and following[1].isdigit():
                return match.group(0)
            start_text = match.group("start")
            end_text = match.group("end")
            if start_text is None:
                lines = []
            else:
                start = int(start_text)
                end = int(end_text) if end_text else start
                if start < 1 or end < start:
                    return match.group(0)
                lines = [start, end]
            resolved = source_path_for_reference(match.group("path"), root, commit, primary_file)
            if resolved is None:
                return match.group(0)
            return f"[{match.group(0)}]({file_link(repo, commit, resolved, lines)})"

        parts = MARKDOWN_LINK_RE.split(fragment)
        return "".join(
            part if MARKDOWN_LINK_RE.fullmatch(part) else CODE_REFERENCE_RE.sub(replace, part)
            for part in parts
        )

    output: list[str] = []
    ordinary: list[str] = []
    in_fence = False
    in_comment = False

    def flush() -> None:
        if ordinary:
            output.append(expand_fragment("".join(ordinary)))
            ordinary.clear()

    for line in text.splitlines(keepends=True):
        stripped = line.lstrip()
        if in_comment:
            output.append(line)
            if "-->" in stripped:
                in_comment = False
            continue
        if in_fence:
            output.append(line)
            if stripped.startswith(("```", "~~~")):
                in_fence = False
            continue
        if stripped.startswith("<!--"):
            flush()
            output.append(line)
            comment_tail = stripped[4:]
            if "-->" not in comment_tail:
                in_comment = True
            continue
        if stripped.startswith(("```", "~~~")):
            flush()
            output.append(line)
            in_fence = True
        else:
            ordinary.append(line)
    flush()
    return "".join(output)


def format_duration(seconds: float | None) -> str:
    if seconds is None:
        return "unknown"
    whole_seconds = max(0, round(seconds))
    hours, remainder = divmod(whole_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes}:{seconds:02d}"


def render_issue_body(
    finding: dict,
    *,
    repo: str,
    commit: str,
    date: str,
    run_id: str,
    panel_size: int,
    run_url: str | None = None,
    checkout: Path | None = None,
) -> str:
    metadata = {
        "file": finding["file"],
        "lines": finding["lines"],
        "first_seen": date,
        "last_seen": date,
        "commit": commit,
        "run_id": run_id,
        "description": finding["description"],
        "evidence": finding["evidence"],
        "suggested_fix": finding["suggested_fix"],
    }
    if run_url:
        metadata["run_url"] = run_url
    lines = [METADATA_BEGIN, _encode_issue_metadata(metadata)]
    description = link_code_references(
        finding["description"], checkout, repo, commit, finding["file"]
    )
    evidence = link_code_references(finding["evidence"], checkout, repo, commit, finding["file"])
    suggested_fix = link_code_references(
        finding["suggested_fix"], checkout, repo, commit, finding["file"]
    )
    lines.extend(
        [
            METADATA_END,
            "## Summary",
            "",
            description,
            "",
            "## Evidence",
            "",
            evidence,
            "",
            "## Suggested fix",
            "",
            suggested_fix,
            "",
            "## Details",
            "",
            f"- Found by: `{finding['reviewer']}` (skeptic panel: {panel_size}/{panel_size} PASS)",
            f"- Location at detection: [{finding['file']} @ `{commit[:9]}`]({file_link(repo, commit, finding['file'], finding['lines'])})",
            f"- Tags: {', '.join(finding['tags'])}",
            f"- Run: {run_reference(run_id, run_url)}",
            "",
            "<sub>Automatic weekly review. Add `ai-review:confirmed` to confirm the finding."
            f" Add `{INVALID_LABEL}` to reject it and suppress equivalent future findings."
            " Ordinary closure keeps this issue closed but does not suppress new findings.</sub>",
            "",
        ]
    )
    return "\n".join(lines)


def update_last_seen(entry: dict, date: str, run_id: str, run_url: str | None = None) -> str:
    body = entry["source_body"]
    metadata = _issue_metadata(body)
    metadata["last_seen"] = date
    metadata["run_id"] = run_id
    if run_url:
        metadata["run_url"] = run_url
    else:
        metadata.pop("run_url", None)
    start = body.find(METADATA_BEGIN)
    end = body.find(METADATA_END, start)
    assert start >= 0 and end >= start
    return body[:start] + METADATA_BEGIN + "\n" + _encode_issue_metadata(metadata) + body[end:]


class PanelEvidenceError(ReviewError):
    """A missing or malformed vote prevents a positive panel decision."""


def record_validation_issue(notes: list[str] | None, message: str) -> None:
    warn(message)
    if notes is not None:
        notes.append(message)


def claim_candidate_index(record: dict, claimed: set[int]) -> int:
    candidate_index = record.get("candidate_index") if isinstance(record, dict) else None
    if (
        isinstance(candidate_index, bool)
        or not isinstance(candidate_index, int)
        or candidate_index < 1
    ):
        raise PanelEvidenceError("Finding field 'candidate_index' must be a positive integer.")
    if candidate_index in claimed:
        raise PanelEvidenceError(
            f"Candidate index {candidate_index} is used by more than one finding."
        )
    claimed.add(candidate_index)
    return candidate_index


def declared_candidate_indices(records: object) -> set[int]:
    if not isinstance(records, list):
        return set()
    indices = set()
    for record in records:
        if not isinstance(record, dict):
            continue
        index = record.get("candidate_index")
        if not isinstance(index, int) or isinstance(index, bool) or index < 1:
            continue
        indices.add(index)
    return indices


def _panel_directory(directory: Path, workspace: Workspace, panel_size: int) -> Path:
    """Resolve a panel directory and check that it holds exactly the expected votes."""
    expected_names = {f"{index}.json" for index in range(1, panel_size + 1)}
    try:
        directory = require_workspace_path(directory, workspace)
        entries = list(directory.iterdir())
    except ReviewError as exc:
        raise PanelEvidenceError(str(exc)) from exc
    except OSError as exc:
        raise PanelEvidenceError(f"Cannot read panel directory '{directory}': {exc}.") from exc

    actual_names = set()
    for entry in entries:
        if entry.suffix != ".json":
            continue
        if entry.is_symlink():
            raise PanelEvidenceError(f"Panel file must not be a symlink: '{entry}'.")
        resolved = entry.resolve()
        if resolved.parent != directory or resolved.name != entry.name or not resolved.is_file():
            raise PanelEvidenceError(f"Unexpected panel file '{entry.name}'.")
        actual_names.add(entry.name)
    if actual_names != expected_names:
        raise PanelEvidenceError(
            f"Panel '{directory}': expected {sorted(expected_names)}, found {sorted(actual_names)}."
        )
    return directory


def _validate_vote(
    vote: object,
    filename: Path,
    expected_voter: str,
    allowed_verdicts: set[str],
    fixedness_issue: int | None,
) -> dict:
    name = filename.name
    if not isinstance(vote, dict):
        raise PanelEvidenceError(f"Vote '{name}' must contain a JSON object.")
    if vote.get("voter") != expected_voter:
        raise PanelEvidenceError(f"Vote '{name}' has an invalid voter.")
    verdict = vote.get("verdict")
    if not isinstance(verdict, str) or verdict not in allowed_verdicts:
        raise PanelEvidenceError(f"Vote '{name}' has an invalid verdict: {verdict!r}.")
    if not isinstance(vote.get("reasoning"), str) or not vote["reasoning"].strip():
        raise PanelEvidenceError(f"Vote '{name}' requires reasoning.")
    duplicate_of = vote.get("duplicate_of")
    if verdict == "DUPLICATE":
        if isinstance(duplicate_of, bool) or not isinstance(duplicate_of, int) or duplicate_of < 1:
            raise PanelEvidenceError(f"Vote '{name}' has an invalid duplicate target.")
    elif duplicate_of is not None:
        raise PanelEvidenceError(f"Vote '{name}' has an unexpected duplicate target.")
    if fixedness_issue is not None and "number" in vote:
        number = vote["number"]
        if isinstance(number, bool) or not isinstance(number, int) or number != fixedness_issue:
            raise PanelEvidenceError(f"Vote '{name}' references the wrong issue.")
    return vote


def read_panel_votes(
    directory: Path,
    *,
    workspace: Workspace,
    panel_size: int,
    expected_voter: str,
    allowed_verdicts: set[str],
    fixedness_issue: int | None = None,
) -> list[dict]:
    directory = _panel_directory(directory, workspace, panel_size)
    votes = []
    for index in range(1, panel_size + 1):
        filename = directory / f"{index}.json"
        try:
            vote = read_workspace_json(filename, workspace)
        except ReviewError as exc:
            raise PanelEvidenceError(f"Cannot read vote '{filename.name}': {exc}.") from exc
        votes.append(
            _validate_vote(vote, filename, expected_voter, allowed_verdicts, fixedness_issue)
        )
    return votes


def read_skeptic_panel(
    record: dict, workspace: Workspace, panel_size: int, claimed: set[int]
) -> list[dict]:
    candidate_index = claim_candidate_index(record, claimed)
    return read_panel_votes(
        workspace.findings / "votes" / str(candidate_index),
        workspace=workspace,
        panel_size=panel_size,
        expected_voter="finding-skeptic",
        allowed_verdicts={"PASS", "REJECT", "DUPLICATE", "UNCERTAIN"},
    )


def read_fixedness_panel(number: int, workspace: Workspace, panel_size: int) -> list[dict]:
    return read_panel_votes(
        workspace.findings / "fixedness" / str(number),
        workspace=workspace,
        panel_size=panel_size,
        expected_voter="fixedness-checker",
        allowed_verdicts={"fixed", "persists", "unknown"},
        fixedness_issue=number,
    )


def finding_label(finding: object) -> str:
    if isinstance(finding, dict):
        title = finding.get("title")
        if isinstance(title, str) and title.strip():
            return f"'{title}'"
    return "without a title"


def valid_finding(finding: object) -> dict | None:
    if not isinstance(finding, dict):
        return None
    valid, _ = validate_finding(finding)
    return dict(finding) if valid else None


def _text_fields_error(finding: dict) -> str | None:
    for key in TEXT_FINDING_FIELDS:
        if not isinstance(finding.get(key), str) or not finding[key].strip():
            return f"{key} must be a non-empty string"
    return None


def _line_range_error(finding: dict) -> str | None:
    lines = finding.get("lines")
    if (
        not isinstance(lines, list)
        or len(lines) != 2
        or any(
            isinstance(value, bool) or not isinstance(value, int) or value < 1 for value in lines
        )
    ):
        return "lines must contain two positive integers"
    if lines[0] > lines[1]:
        return "line range is reversed"
    return None


def _source_path_error(finding: dict) -> str | None:
    source_path = Path(finding["file"])
    if source_path.is_absolute() or ".." in source_path.parts:
        return "file must be a path within the checkout"
    return None


def _tags_error(finding: dict) -> str | None:
    # Tags are descriptive metadata for readers, not a publication requirement.
    # An empty list is valid, and kebab-case is not enforced; only the list shape
    # and non-empty string entries are checked.
    if not isinstance(finding.get("tags"), list) or not all(
        isinstance(tag, str) and tag.strip() for tag in finding["tags"]
    ):
        return "tags must be a list of non-empty strings"
    return None


def validate_finding(finding: object) -> tuple[bool, str | None]:
    if not isinstance(finding, dict):
        return False, "not an object"
    for check in (_text_fields_error, _line_range_error, _source_path_error, _tags_error):
        error = check(finding)
        if error is not None:
            return False, error
    return True, None


def validate_accepted(
    findings: object,
    workspace: Workspace,
    panel_size: int,
    claimed_indices: set[int] | None = None,
    validation_notes: list[str] | None = None,
) -> list[dict]:
    if not isinstance(findings, list):
        raise ReviewError("File 'accepted.json' must contain a JSON list.")
    claimed = claimed_indices if claimed_indices is not None else set()
    accepted = []
    for finding in findings:
        valid, error = validate_finding(finding)
        if not valid:
            record_validation_issue(
                validation_notes,
                f"Malformed accepted finding {finding_label(finding)} was skipped: {error}.",
            )
            continue
        normalized = dict(finding)
        try:
            votes = read_skeptic_panel(normalized, workspace, panel_size, claimed)
            if any(vote["verdict"] != "PASS" for vote in votes):
                raise PanelEvidenceError("A new issue requires only 'PASS' votes.")
        except PanelEvidenceError as exc:
            record_validation_issue(
                validation_notes, f"New finding '{normalized['title']}' was not published: {exc}."
            )
            continue
        accepted.append(normalized)
    return accepted


def _fixedness_entry(verdict: object) -> tuple[int, str]:
    if (
        not isinstance(verdict, dict)
        or isinstance(verdict.get("number"), bool)
        or not isinstance(verdict.get("number"), int)
        or not isinstance(verdict.get("verdict"), str)
        or verdict["verdict"] not in FIXEDNESS_VALUES
    ):
        raise ReviewError(f"Invalid fixedness entry: {verdict!r}.")
    return verdict["number"], verdict["verdict"]


def _not_detected_verdict(
    number: int,
    initial: list[dict],
    icon4py_commit: str | None,
    validation_notes: list[str] | None,
) -> str:
    entry_commit = next(
        (entry.get("commit", "") for entry in initial if entry["number"] == number), None
    )
    if entry_commit == icon4py_commit:
        return "not-detected"
    record_validation_issue(
        validation_notes,
        f"Issue {number}: 'not-detected' changed to 'unknown' because the issue commit differs from '{icon4py_commit}'.",
    )
    return "unknown"


def _panel_verdict(
    claimed: str,
    number: int,
    workspace: Workspace,
    panel_size: int,
    validation_notes: list[str] | None,
) -> str:
    resolved = "unknown"
    failure = None
    try:
        votes = read_fixedness_panel(number, workspace, panel_size)
        if claimed == "fixed":
            resolved = "fixed" if all(vote["verdict"] == "fixed" for vote in votes) else "unknown"
        else:
            support = sum(vote["verdict"] == "persists" for vote in votes)
            resolved = "persists" if 2 * support > panel_size else "unknown"
    except PanelEvidenceError as exc:
        failure = str(exc)
    if resolved != claimed:
        suffix = f" ({failure})" if failure else ""
        record_validation_issue(
            validation_notes, f"Issue {number}: '{claimed}' changed to 'unknown'{suffix}."
        )
    return resolved


def canonical_fixedness(
    verdicts: object,
    *,
    workspace: Workspace,
    panel_size: int,
    tracked: list[dict],
    duplicate_ids: set[int] | None = None,
    initial: list[dict],
    icon4py_commit: str | None = None,
    validation_notes: list[str] | None = None,
) -> dict[int, str]:
    if not isinstance(verdicts, list):
        raise ReviewError("File 'fixedness.json' must contain a JSON list.")
    # These targets were named as duplicates before vote validation. Their
    # corresponding fixedness panels were deliberately skipped.
    duplicate_ids = duplicate_ids or set()
    by_number = {entry["number"]: entry["state"] for entry in tracked}
    eligible = {entry["number"] for entry in initial if entry["state"] == "open"} - duplicate_ids
    merged: dict[int, str] = {}
    for verdict in verdicts:
        number, claimed_verdict = _fixedness_entry(verdict)
        if number in duplicate_ids:
            continue
        if number in merged:
            raise ReviewError(f"Duplicate final fixedness verdict for issue {number}.")
        if number not in by_number:
            record_validation_issue(
                validation_notes,
                f"Issue {number} is no longer tracked in the current snapshot. Ignoring.",
            )
            continue
        if by_number[number] != "open":
            record_validation_issue(
                validation_notes,
                f"Issue {number} is no longer open in the current snapshot. Ignoring: '{by_number[number]}'.",
            )
            continue
        if claimed_verdict == "unknown":
            merged[number] = "unknown"
        elif claimed_verdict == "not-detected":
            merged[number] = _not_detected_verdict(
                number, initial, icon4py_commit, validation_notes
            )
        else:
            merged[number] = _panel_verdict(
                claimed_verdict, number, workspace, panel_size, validation_notes
            )

    unexpected = merged.keys() - eligible
    if unexpected:
        raise ReviewError(f"Fixedness verdicts for ineligible issues: {sorted(unexpected)}.")
    open_now = {number for number in eligible if by_number.get(number) == "open"}
    missing = open_now - merged.keys()
    if missing:
        raise ReviewError(
            f"Missing fixedness verdicts for eligible open issues: {sorted(missing)}."
        )
    return merged


def _duplicate_problem(raw: object) -> tuple[int, dict] | str:
    """Return (issue number, normalized duplicate) or a skip reason."""
    if not isinstance(raw, dict):
        return f"invalid issue number: {raw!r}"
    number = raw.get("duplicate_of")
    if isinstance(number, bool) or not isinstance(number, int) or number < 1:
        return f"invalid issue number: {raw!r}"
    normalized = valid_finding(raw.get("finding"))
    if normalized is None:
        return "malformed finding"
    duplicate = dict(raw, finding=normalized)
    if not isinstance(duplicate.get("reasoning"), str) or not duplicate["reasoning"].strip():
        return "reasoning is required"
    return number, duplicate


def _duplicate_votes(
    duplicate: dict,
    number: int,
    workspace: Workspace,
    panel_size: int,
    claimed: set[int],
) -> list[dict]:
    votes = read_skeptic_panel(duplicate, workspace, panel_size, claimed)
    if any(vote["verdict"] not in {"PASS", "DUPLICATE"} for vote in votes):
        raise PanelEvidenceError("A duplicate requires only 'PASS' or 'DUPLICATE' votes.")
    targets = {vote["duplicate_of"] for vote in votes if vote["verdict"] == "DUPLICATE"}
    if not targets:
        raise PanelEvidenceError("No 'DUPLICATE' vote supports this duplicate.")
    if targets != {number}:
        raise PanelEvidenceError(
            f"Duplicate targets {sorted(targets)} do not match issue #{number}."
        )
    return votes


def canonical_duplicates(
    duplicates: object,
    workspace: Workspace,
    panel_size: int,
    claimed_indices: set[int] | None = None,
    validation_notes: list[str] | None = None,
) -> list[dict]:
    if not isinstance(duplicates, list):
        raise ReviewError("File 'duplicates.json' must contain a JSON list.")
    claimed = claimed_indices if claimed_indices is not None else set()
    valid = []
    for raw in duplicates:
        problem = _duplicate_problem(raw)
        if isinstance(problem, str):
            record_validation_issue(validation_notes, f"Skipped duplicate: {problem}.")
            continue
        number, duplicate = problem
        try:
            votes = _duplicate_votes(duplicate, number, workspace, panel_size, claimed)
        except PanelEvidenceError as exc:
            record_validation_issue(
                validation_notes, f"Duplicate for issue {number} was not applied: {exc}."
            )
            continue
        duplicate["panel_support"] = {
            "duplicate": sum(vote["verdict"] == "DUPLICATE" for vote in votes),
            "panel_size": panel_size,
        }
        valid.append(duplicate)
    return valid


class RecordAction(Protocol):
    """Records one reconciliation action; ``url`` is optional."""

    def __call__(
        self, action: str, number: int | None, note: str, url: str | None = None
    ) -> None: ...


def _reconcile_duplicates(
    github: GitHub,
    duplicates: list[dict],
    by_number: dict[int, dict],
    *,
    publish: bool,
    repo: str,
    commit: str,
    date: str,
    run_id: str,
    run_url: str | None,
    run_ref: str,
    record: RecordAction,
) -> None:
    for duplicate in duplicates:
        target = duplicate["duplicate_of"]
        entry = by_number.get(target)
        if entry is None:
            warn(f"Duplicate target missing from the current tracker: {target}. Skipping.")
            continue
        if entry["state"] == "invalid":
            record("ignored", target, "matching finding is human-rejected")
            continue
        if publish:
            github.update(target, body=update_last_seen(entry, date, run_id, run_url))
            github.comment(
                target,
                f"Re-detected in {run_ref} at commit "
                f"[`{commit[:9]}`](https://github.com/{repo}/commit/{commit}).\n\n"
                f"**Finding:** {duplicate['finding']['title']}\n\n"
                f"Panel: {duplicate['panel_support']['duplicate']} of "
                f"{duplicate['panel_support']['panel_size']} votes matched issue #{target}.",
            )
        record("commented", target, f"duplicate: {duplicate['finding']['title']}")


def _reconcile_accepted(
    github: GitHub,
    accepted: list[dict],
    *,
    publish: bool,
    repo: str,
    commit: str,
    date: str,
    run_id: str,
    panel_size: int,
    run_url: str | None,
    checkout: Path | None,
    record: RecordAction,
) -> None:
    for finding in accepted:
        if not publish:
            record("new", None, finding["title"])
            continue
        number = github.create_issue(
            finding["title"],
            render_issue_body(
                finding,
                repo=repo,
                commit=commit,
                date=date,
                run_id=run_id,
                panel_size=panel_size,
                run_url=run_url,
                checkout=checkout,
            ),
        )
        record("created", number, finding["title"], f"https://github.com/{repo}/issues/{number}")


def _reconcile_fixedness(
    github: GitHub,
    fixedness: dict[int, str],
    *,
    publish: bool,
    repo: str,
    commit: str,
    run_ref: str,
    record: RecordAction,
) -> None:
    for number, verdict in fixedness.items():
        if not publish:
            record("fixedness", number, verdict)
            continue
        if verdict == "fixed":
            github.comment(
                number,
                f"The fixedness panel resolved this issue in {run_ref} at commit "
                f"[`{commit[:9]}`](https://github.com/{repo}/commit/{commit}). Closing as completed.",
            )
            github.update(number, state="closed", state_reason="completed")
            record("closed", number, "fixed by panel; recurrence creates a new issue")
        elif verdict == "persists":
            github.comment(
                number,
                f"The fixedness panel finds this still present in {run_ref} at commit `{commit[:9]}`.",
            )
            record("commented", number, "fixedness: persists")
        else:
            record("no-op", number, f"fixedness: {verdict}")


def reconcile(
    github: GitHub,
    *,
    accepted: list[dict],
    duplicates: list[dict],
    fixedness: dict[int, str],
    tracked: list[dict],
    repo: str,
    commit: str,
    date: str,
    run_id: str,
    panel_size: int,
    publish: bool,
    actions: list[dict] | None = None,
    checkout: Path | None = None,
    run_url: str | None = None,
) -> list[dict]:
    actions = [] if actions is None else actions
    by_number = {entry["number"]: entry for entry in tracked}
    run_ref = run_reference(run_id, run_url)

    def record(action: str, number: int | None, note: str, url: str | None = None) -> None:
        actions.append({"action": action, "number": number, "note": note, "url": url})
        log(f"  {action}" + (f" #{number}" if number else "") + f": {note}")

    _reconcile_duplicates(
        github,
        duplicates,
        by_number,
        publish=publish,
        repo=repo,
        commit=commit,
        date=date,
        run_id=run_id,
        run_url=run_url,
        run_ref=run_ref,
        record=record,
    )
    _reconcile_accepted(
        github,
        accepted,
        publish=publish,
        repo=repo,
        commit=commit,
        date=date,
        run_id=run_id,
        panel_size=panel_size,
        run_url=run_url,
        checkout=checkout,
        record=record,
    )
    _reconcile_fixedness(
        github,
        fixedness,
        publish=publish,
        repo=repo,
        commit=commit,
        run_ref=run_ref,
        record=record,
    )
    if not publish:
        log("Dry run: no GitHub changes were applied.")
    return actions


def read_json(path: Path) -> object:
    try:
        with path.open(encoding="utf-8") as handle:
            return json.load(handle)
    except FileNotFoundError as exc:
        raise ReviewError(f"Missing required output '{path}'.") from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise ReviewError(f"Cannot parse required output '{path}': {exc}.") from exc


def require_workspace_path(path: Path, workspace: Workspace) -> Path:
    """Resolve an artifact path and require it to stay inside the run workspace."""
    resolved = path.resolve()
    if not resolved.is_relative_to(workspace.root.resolve()):
        raise ReviewError(f"Artifact path escapes the workspace: '{path}'.")
    return resolved


def read_workspace_json(path: Path, workspace: Workspace) -> object:
    return read_json(require_workspace_path(path, workspace))


def validate_workspace_artifacts(workspace: Workspace) -> None:
    for directory, child_directories, files in os.walk(workspace.root, followlinks=False):
        for name in child_directories + files:
            require_workspace_path(Path(directory) / name, workspace)
    output = os.environ.get("GITHUB_OUTPUT")
    if output:
        with Path(output).open("a", encoding="utf-8") as handle:
            handle.write("artifacts_safe=true\n")


def overview_path(workspace: Workspace) -> Path:
    reports_dir = require_workspace_path(workspace.reports, workspace)
    reports = sorted(reports_dir.glob("*.md"))
    if len(reports) != 1:
        raise ReviewError(
            f"Expected exactly one overview report in '{reports_dir}'; found {len(reports)}."
        )
    report = require_workspace_path(reports[0], workspace)
    if not report.is_file():
        raise ReviewError(f"Overview report must be a regular file: '{report}'.")
    return report


def statistics_output_path(workspace: Workspace) -> Path:
    path = require_workspace_path(workspace.root / "statistics.json", workspace)
    if path.exists() and not path.is_file():
        raise ReviewError(f"Statistics output must be a regular file: '{path}'.")
    return path


REVIEW_FINDING_FIELDS = (
    "title",
    "description",
    "evidence",
    "file",
    "suggested_fix",
)


def _reviewer_finding_error(finding: object) -> str | None:
    if not isinstance(finding, dict):
        return "finding must be a JSON object"
    for key in REVIEW_FINDING_FIELDS:
        if not isinstance(finding.get(key), str) or not finding[key].strip():
            return f"'{key}' must be a non-empty string"
    return _line_range_error(finding) or _source_path_error(finding)


def require_complete_review(config: RunConfig, workspace: Workspace) -> None:
    specs = configured_reviewers(config.reviewers_dir)
    for reviewer in config.reviewers:
        agent_name, filename = specs[reviewer]
        payload = read_workspace_json(workspace.findings / filename, workspace)
        if not isinstance(payload, dict) or not isinstance(payload.get("findings"), list):
            raise ReviewError(f"Incomplete review for '{reviewer}': malformed '{filename}'.")
        if payload.get("reviewer") != agent_name:
            raise ReviewError(
                f"File '{filename}' must declare reviewer '{agent_name}', "
                f"found '{payload.get('reviewer')}'."
            )
        for finding in payload["findings"]:
            error = _reviewer_finding_error(finding)
            if error:
                raise ReviewError(f"Incomplete review for '{reviewer}': {error}.")
    overview_path(workspace)


def configured_reviewers(reviewers_dir: Path) -> dict[str, tuple[str, str]]:
    """Reviewer types the repository provides.

    The reviewed repository declares its reviewers as focus files in the given
    directory. Each file holds only what is unique to that reviewer; the generic
    scaffolding comes from the pipeline's template. The file names are the
    reviewer list.
    """
    if not reviewers_dir.is_dir():
        raise ReviewError(
            f"Reviewer directory '{reviewers_dir}' is missing; the repository must declare its reviewers."
        )
    specs = {}
    for path in sorted(reviewers_dir.glob("*.md")):
        name = path.stem
        specs[name] = (f"{name}-reviewer", f"{name}.json")
    if not specs:
        raise ReviewError(f"Reviewer directory '{reviewers_dir}' holds no reviewer focus files.")
    return specs


def configured_packages() -> list[str]:
    with (DATA_DIR / "settings.json").open(encoding="utf-8") as handle:
        settings = json.load(handle)
    packages = settings.get("packages")
    if not isinstance(packages, list) or not all(
        isinstance(package, str) and package for package in packages
    ):
        raise ReviewError(
            "File 'settings.json' must declare packages as a list of non-empty strings."
        )
    return packages


def compose_reviewer_agents(workspace: Workspace, reviewers_dir: Path) -> None:
    """Combine the pipeline template with each focus file into the sandbox agents."""
    template = (DATA_DIR / "reviewer-template.md").read_text(encoding="utf-8")
    agents = workspace.pi_config / "agents"
    agents.mkdir(parents=True, exist_ok=True)
    for path in sorted(reviewers_dir.glob("*.md")):
        focus = path.read_text(encoding="utf-8")
        composed = template.replace("@@FOCUS@@", focus).replace("@@NAME@@", path.stem)
        (agents / f"{path.stem}-reviewer.md").write_text(composed, encoding="utf-8")


def prepare_pi_packages(workspace: Workspace, reviewers_dir: Path) -> None:
    shutil.copytree(DATA_DIR, workspace.pi_config, dirs_exist_ok=True)
    (workspace.pi_config / "sessions").mkdir()
    compose_reviewer_agents(workspace, reviewers_dir)
    # Keep credentials out of the environment the package installer inherits.
    env = {
        key: value for key, value in os.environ.items() if not key.endswith(("_API_KEY", "_TOKEN"))
    }
    env["PI_CODING_AGENT_DIR"] = str(workspace.pi_config)
    env["PI_TELEMETRY"] = "0"
    pi = find_or_raise("pi")
    log("Installing configured pi packages outside AWF...")
    for package in configured_packages():
        subprocess.run(
            [pi, "install", package], env=env, stdin=subprocess.DEVNULL, check=True, timeout=600
        )


def review_configuration(config: RunConfig, workspace: Workspace) -> dict:
    review_config = {
        "checkout": str(config.checkout),
        "panel_size": config.panel_size,
        "model_id": config.model_id,
        "pi_config_dir": str(workspace.pi_config),
        "findings_dir": str(workspace.findings),
        "reports_dir": str(workspace.reports),
        "reviewers": [
            {
                "name": configured_reviewers(config.reviewers_dir)[name][0],
                "output_path": f"{workspace.findings}/{configured_reviewers(config.reviewers_dir)[name][1]}",
            }
            for name in config.reviewers
        ],
        "packages": configured_packages(),
    }
    if config.model_context_window is not None:
        review_config["model_context_window"] = config.model_context_window
    return review_config


def short_value(value: object, limit: int = 240) -> str:
    text = json.dumps(value, ensure_ascii=True, separators=(",", ":"))
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def tool_call(name: str, arguments: object, *, prefix: str) -> str:
    args = arguments if isinstance(arguments, dict) else {}
    return f"{prefix}-> {name} {short_value(args)}"


def result_text(result: object) -> str:
    if isinstance(result, str):
        return result
    if isinstance(result, dict):
        if "text" in result:
            return result_text(result["text"])
        if "content" in result:
            return result_text(result["content"])
        return json.dumps(result, ensure_ascii=True, separators=(",", ":"))
    if isinstance(result, list):
        for item in result:
            text = result_text(item)
            if text:
                return text
    return ""


def tool_result_line(name: str, arguments: object, *, prefix: str) -> str:
    result = arguments if isinstance(arguments, dict) else {}
    duration = result.get("durationMs")
    duration_text = (
        f" ({duration} ms)"
        if isinstance(duration, (int, float)) and not isinstance(duration, bool)
        else ""
    )
    outcome = "failed" if result.get("isError") else "done"
    detail = ""
    if result.get("isError"):
        detail = short_value(
            result_text(result["result"] if "result" in result else result.get("content"))
        )
        detail = f": {detail}" if detail else ""
    return f"{prefix}-> {name}: {outcome}{duration_text}{detail}"


def log_assistant_text(prefix: str, text: object) -> None:
    for line in str(text).splitlines():
        if line.strip():
            log(prefix + line)


def print_json_event(event: dict, prefix: str = "orchestrator: ") -> None:
    event_type = event.get("type")
    if event_type == "tool_execution_start":
        log(tool_call(event.get("toolName", "unknown"), event.get("args"), prefix=prefix))
    elif event_type == "tool_execution_end":
        log(tool_result_line(event.get("toolName", "unknown"), event, prefix=prefix))
    elif event_type == "message_end":
        message = event.get("message") or {}
        if message.get("role") != "assistant":
            return
        for content in message.get("content") or []:
            if content.get("type") == "text" and content.get("text", "").strip():
                log_assistant_text(prefix, content["text"])
        if message.get("stopReason") == "error":
            log_assistant_text(
                prefix + "model error: ", message.get("errorMessage", "unknown error")
            )


def transcript_files(sessions_dir: Path, subagents: bool, workspace: Workspace) -> list[Path]:
    sessions_dir = require_workspace_path(sessions_dir, workspace)
    files = []
    for directory, _, filenames in os.walk(sessions_dir):
        for filename in filenames:
            if filename.endswith(".jsonl"):
                is_task = Path(directory).name == "tasks"
                if is_task == subagents:
                    files.append(require_workspace_path(Path(directory) / filename, workspace))
    return sorted(files)


class TranscriptWatcher:
    def __init__(self, workspace: Workspace):
        self.sessions_dir = workspace.pi_config / "sessions"
        self.workspace = workspace
        self.stop_event = threading.Event()
        self.offsets: dict[Path, int] = {}
        self.partial: dict[Path, str] = {}
        self._warned_transcript_paths: set[Path] = set()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self.offsets = {
            path: path.stat().st_size
            for path in transcript_files(
                self.sessions_dir, subagents=True, workspace=self.workspace
            )
        }
        self.thread.start()

    def stop(self) -> None:
        if not self.thread.is_alive():
            return
        self.stop_event.set()
        self.thread.join()
        self._read_new_lines()

    def _run(self) -> None:
        while not self.stop_event.is_set():
            self._read_new_lines()
            self.stop_event.wait(1)

    def _read_new_lines(self) -> None:
        for path in transcript_files(self.sessions_dir, subagents=True, workspace=self.workspace):
            if path.parent.name != "tasks" or not path.is_file():
                continue
            try:
                size = path.stat().st_size
            except FileNotFoundError:
                continue
            offset = self.offsets.get(path, 0)
            if size <= offset:
                continue
            with path.open(encoding="utf-8") as handle:
                handle.seek(offset)
                chunk = self.partial.get(path, "") + handle.read()
                self.offsets[path] = handle.tell()
            lines = chunk.split("\n")
            self.partial[path] = lines.pop()
            for line in lines:
                self._print_line(path, line)

    def _warn_malformed_transcript(self, path: Path) -> None:
        if path not in self._warned_transcript_paths:
            self._warned_transcript_paths.add(path)
            warn(f"Ignored malformed transcript data in '{path.name}'.")

    def _print_assistant(self, message: dict, prefix: str, path: Path) -> None:
        if message.get("role") == "assistant":
            content_items = message.get("content") or []
            if not isinstance(content_items, list):
                self._warn_malformed_transcript(path)
                return
            for content in content_items:
                if not isinstance(content, dict):
                    self._warn_malformed_transcript(path)
                    continue
                if content.get("type") == "text":
                    text = content.get("text")
                    if isinstance(text, str) and text.strip():
                        log_assistant_text(prefix, text)
                    elif not isinstance(text, str):
                        self._warn_malformed_transcript(path)
                elif content.get("type") == "toolCall":
                    log(
                        tool_call(
                            content.get("name", "unknown"), content.get("arguments"), prefix=prefix
                        )
                    )

    def _print_line(self, path: Path, line: str) -> None:
        event = _decode_transcript_line(line)
        if not isinstance(event, dict):
            self._warn_malformed_transcript(path)
            return
        if event.get("type") != "message":
            return
        message = event.get("message")
        if not isinstance(message, dict):
            self._warn_malformed_transcript(path)
            return
        identifier = path.stem.rsplit("_", 1)[-1]
        prefix = f"subagent {identifier}: "
        if message.get("role") == "assistant":
            self._print_assistant(message, prefix, path)
        elif message.get("role") == "toolResult":
            log(tool_result_line(message.get("toolName", "unknown"), message, prefix=prefix))


def process_events(process: subprocess.Popen, workspace: Workspace) -> int:
    watcher = TranscriptWatcher(workspace)
    try:
        watcher.start()
        assert process.stdout is not None
        for raw_line in process.stdout:
            line = raw_line.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                log(line)
                continue
            if isinstance(event, dict):
                print_json_event(event)
        return process.wait()
    finally:
        watcher.stop()
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def prepare_awf_mountpoints(tmp_dir: Path) -> None:
    # AWF uses these paths as bounded tmpfs overlays. With filesystem.allowWrite
    # making /tmp read-only, Docker cannot create missing mount-point parents.
    for path in (
        "gh-aw/mcp-logs",
        "gh-aw/sandbox/firewall/logs",
        "gh-aw/sandbox/firewall/audit",
    ):
        (tmp_dir / path).mkdir(parents=True, exist_ok=True)


def launch_awf(config: RunConfig, workspace: Workspace) -> int:
    # Pi uses these host-installed binaries from inside the AWF chroot.
    for tool in ("rg", "fd"):
        find_or_raise(tool)
    awf = shutil.which("awf") or os.environ.get("AWF_BIN")
    if not awf:
        raise ReviewError("Executable 'awf' not found; set up AWF before running the review.")
    awf_config: dict[str, dict[str, Any]] = {
        "network": {"allowDomains": []},
        "apiProxy": {
            "targets": {"openai": {"baseUrlEnv": "WEEKLY_REVIEW_OPENAI_BASE_URL"}},
            "allowedModels": [f"openai/{config.model_id}"],
            "modelCatalogue": {"enabled": False},
            "maxPermissionDenied": 5,
        },
        "rateLimiting": {"enabled": False},
        "container": {"agentTimeout": 220},
        "filesystem": {"allowWrite": [str(workspace.root)]},
    }
    # Pin the runtime images to the installed AWF release so the binary and its
    # containers cannot drift apart. The tag is mandatory and never 'latest'.
    awf_config["container"]["imageTag"] = require_awf_image_tag()
    workspace.awf_config.write_text(json.dumps(awf_config, indent=2), encoding="utf-8")
    for path in (workspace.root / "audit", workspace.root / "proxy-logs"):
        path.mkdir(exist_ok=True)
    prepare_awf_mountpoints(Path("/tmp"))
    env = dict(os.environ)
    env["WEEKLY_REVIEW_OPENAI_BASE_URL"] = config.model_base_url
    log(f"Launching the review with AWF for model {config.model_id}")
    process = subprocess.Popen(
        [
            awf,
            "--config",
            str(workspace.awf_config),
            "--audit-dir",
            str(workspace.root / "audit"),
            "--proxy-logs-dir",
            str(workspace.root / "proxy-logs"),
            "--container-workdir",
            str(workspace.root),
            "--",
            "/usr/bin/python3",
            str(workspace.pi_config / "agent_entry.py"),
            str(workspace.review_config),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        env=env,
        bufsize=1,
    )
    return process_events(process, workspace)


def _decode_transcript_line(line: str) -> object:
    try:
        return json.loads(line)
    except json.JSONDecodeError:
        return None


def _message_usage(event: dict) -> dict | None:
    if event.get("type") != "message":
        return {}
    message = event.get("message")
    if not isinstance(message, dict):
        return None
    usage = message.get("usage")
    if usage is not None and not isinstance(usage, dict):
        return None
    return usage or {}


def subagent_roles(sessions_dir: Path, workspace: Workspace) -> dict[str, str]:
    """Map subagent transcript filenames to the agent type from pi-subagents' own records.

    The orchestrator transcript carries `subagents:record` custom events, each with a
    full session-file path in `outputFile` and the agent type in `type`. Use basenames
    so relocated or copied workspaces still match.
    """
    roles = {}
    for path in transcript_files(sessions_dir, subagents=False, workspace=workspace):
        malformed_count = 0
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                event = _decode_transcript_line(line)
                if not isinstance(event, dict):
                    malformed_count += 1
                    continue
                if event.get("type") != "custom" or event.get("customType") != "subagents:record":
                    continue
                data = event.get("data") or {}
                if not isinstance(data, dict):
                    malformed_count += 1
                    continue
                output_file = data.get("outputFile")
                agent_type = data.get("type")
                if isinstance(output_file, str) and isinstance(agent_type, str):
                    roles[Path(output_file).name] = agent_type
        if malformed_count:
            warn(f"Skipped {malformed_count} malformed transcript records in '{path.name}'.")
    return roles


def session_statistics(path: Path, role: str, roles: dict[str, str] | None = None) -> dict:
    usage: dict[str, float] = {
        key: 0 for key in ("input", "output", "cacheRead", "cacheWrite", "reasoning", "totalTokens")
    }
    timestamps: list[datetime] = []
    skipped_records = 0
    invalid_timestamp = False
    if role == "unknown" and roles:
        role = roles.get(path.name, "unknown")
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            event = _decode_transcript_line(line)
            if not isinstance(event, dict):
                skipped_records += 1
                continue
            if isinstance(event.get("timestamp"), str):
                try:
                    timestamps.append(
                        datetime.fromisoformat(event["timestamp"].replace("Z", "+00:00"))
                    )
                except ValueError:
                    invalid_timestamp = True
            event_usage = _message_usage(event)
            if event_usage is None:
                skipped_records += 1
                continue
            for key, value in event_usage.items():
                if key in usage and isinstance(value, (int, float)) and not isinstance(value, bool):
                    usage[key] += value
    if skipped_records:
        warn(f"Skipped {skipped_records} malformed transcript records in '{path.name}'.")
    if invalid_timestamp:
        warn(f"Ignored malformed timestamps in '{path.name}'.")
    elapsed = None
    if len(timestamps) >= 2:
        elapsed = (max(timestamps) - min(timestamps)).total_seconds()
    return {"file": path.name, "role": role, "elapsed_seconds": elapsed, "tokens": usage}


def collect_statistics(workspace: Workspace, elapsed_seconds: float) -> dict:
    sessions = workspace.pi_config / "sessions"
    main = [
        session_statistics(require_workspace_path(path, workspace), "orchestrator")
        for path in transcript_files(sessions, subagents=False, workspace=workspace)
    ]
    roles = subagent_roles(sessions, workspace)
    subagents = [
        session_statistics(require_workspace_path(path, workspace), "unknown", roles)
        for path in transcript_files(sessions, subagents=True, workspace=workspace)
    ]
    totals = {
        field: sum(session["tokens"][field] for session in main + subagents)
        for field in ("input", "output", "cacheRead", "cacheWrite", "reasoning", "totalTokens")
    }
    return {
        "elapsed_seconds": elapsed_seconds,
        "tokens": totals,
        "orchestrator_sessions": main,
        "subagent_sessions": subagents,
    }


def run_identity_header(
    *,
    run_id: str | None,
    run_url: str | None,
    review_date: str | None,
    commit: str | None,
) -> list[str]:
    lines = []
    if run_id is not None or run_url:
        lines.append(f"- **Run:** {run_reference(run_id, run_url)}")
    if review_date:
        lines.append(f"- **Date:** {review_date}")
    if commit:
        lines.append(f"- **icon4py commit:** `{commit}`")
    return lines


def _reconciliation_table(actions: list[dict], failure: str | None, publish: bool) -> list[str]:
    lines = ["", "## GitHub reconciliation", ""]
    if failure:
        lines.extend([f"**Run failed:** {failure}", ""])
    if not publish:
        lines.extend(["Dry run: planned actions only.", ""])
    lines.extend(["| Action | Issue | Note |", "| --- | --- | --- |"])
    for action in actions:
        number = action["number"]
        if number and action["url"]:
            issue_cell = f"[#{number}]({action['url']})"
        elif number:
            issue_cell = f"#{number}"
        else:
            issue_cell = "-"
        lines.append(f"| {action['action']} | {issue_cell} | {action['note']} |")
    return lines


def _session_statistics_table(stats: dict) -> list[str]:
    lines = [
        "",
        "## Session statistics",
        "",
        f"- Elapsed: **{format_duration(stats['elapsed_seconds'])}**",
        f"- Main sessions: **{len(stats['orchestrator_sessions'])}**",
        f"- Subagent sessions: **{len(stats['subagent_sessions'])}**",
        f"- Tokens across all model turns: **{stats['tokens']['totalTokens']:,}**",
        "",
        "Total tokens include repeated input and cache reads, not unique context tokens.",
        "",
        "| Session | Elapsed | Input | Cached read | Output | Reasoning | Total tokens |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in stats["orchestrator_sessions"] + stats["subagent_sessions"]:
        identifier = item["file"].rsplit("_", 1)[-1].removesuffix(".jsonl")
        usage = item["tokens"]
        lines.append(
            f"| {item['role']} ({identifier}) | {format_duration(item['elapsed_seconds'])} | "
            f"{usage['input']:,} | {usage['cacheRead']:,} | {usage['output']:,} | "
            f"{usage['reasoning']:,} | {usage['totalTokens']:,} |"
        )
    return lines


def append_report(
    workspace: Workspace,
    *,
    actions: list[dict],
    publish: bool,
    stats: dict,
    failure: str | None = None,
    validation_notes: list[str] | None = None,
    run_id: str | None = None,
    run_url: str | None = None,
    review_date: str | None = None,
    repo: str | None = None,
    commit: str | None = None,
    checkout: Path | None = None,
) -> None:
    report_path = overview_path(workspace)
    report_text = report_path.read_text(encoding="utf-8")
    if validation_notes:
        prefix = ["**Host panel validation (overrides conflicting model panel claims):**", ""]
        prefix.extend(f"- {message}" for message in validation_notes)
        prefix.append("")
        report_text = "\n".join(prefix) + "\n" + report_text
    header = run_identity_header(
        run_id=run_id, run_url=run_url, review_date=review_date, commit=commit
    )
    if header:
        report_text = "\n".join(header) + "\n\n" + report_text
    report_text = link_code_references(report_text, checkout, repo, commit)
    lines = _reconciliation_table(actions, failure, publish)
    lines.extend(_session_statistics_table(stats))
    report_path.write_text(report_text + "\n".join(lines) + "\n", encoding="utf-8")


def workflow_filename() -> str | None:
    """File name of the running workflow, from the runner's workflow reference.

    The runner exports 'GITHUB_WORKFLOW_REF' as
    '<owner>/<repo>/.github/workflows/<file>@<ref>'. Local runs carry no
    workflow context and get no diff baseline.
    """
    reference = os.environ.get("GITHUB_WORKFLOW_REF", "")
    filename = reference.split("@", 1)[0].rsplit("/", 1)[-1]
    if filename.endswith((".yml", ".yaml")):
        return filename
    if os.environ.get("GITHUB_ACTIONS") == "true":
        raise ReviewError(f"Cannot identify the running workflow from '{reference}'.")
    return None


def previous_run_commit(github: GitHub, branch: str | None) -> str | None:
    if not branch:
        warn("No branch identified; no diff baseline")
        return None
    filename = workflow_filename()
    if not filename:
        warn("No workflow identified; no diff baseline.")
        return None
    runs = github.request(
        "GET",
        f"https://api.github.com/repos/{github.repo}/actions/workflows/{filename}/runs"
        f"?status=success&branch={urllib.parse.quote(branch, safe='')}&per_page=10",
    )
    for run in runs.get("workflow_runs", []) if isinstance(runs, dict) else []:
        if str(run.get("id")) == os.environ.get("GITHUB_RUN_ID"):
            continue
        if run.get("head_branch") == branch:
            return run.get("head_sha")
    return None


def write_diff(checkout: Path, baseline: str | None, commit: str, destination: Path) -> None:
    if not baseline or baseline == commit:
        log("No previous baseline to diff against.")
        return
    probe = subprocess.run(
        ["git", "-C", str(checkout), "cat-file", "-e", f"{baseline}^{{commit}}"],
        check=False,
        capture_output=True,
        text=True,
    )
    if probe.returncode:
        warn(f"Baseline commit '{baseline[:9]}' is unavailable. Using a full-checkout review.")
        return
    diff = subprocess.run(
        ["git", "-C", str(checkout), "diff", f"{baseline}..{commit}"],
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    if diff.returncode:
        raise ReviewError(f"Cannot compute review diff: {diff.stderr.strip()}.")
    destination.write_text(diff.stdout, encoding="utf-8")


def branch_name(checkout: Path) -> str | None:
    if os.environ.get("GITHUB_REF_NAME"):
        return os.environ["GITHUB_REF_NAME"]
    result = subprocess.run(
        ["git", "-C", str(checkout), "branch", "--show-current"],
        check=False,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip() or None


@dataclass(frozen=True)
class RunContext:
    workspace: Workspace
    commit: str
    tracked: list[dict]
    review_date: str
    run_id: str
    run_url: str | None


def _validate_config(config: RunConfig) -> None:
    require_repo(config.repo)
    require_endpoint(config.model_base_url)
    require_awf_image_tag()
    if config.panel_size < 1:
        raise ReviewError("Panel size must be a positive integer.")
    if not config.reviewers:
        raise ReviewError("At least one reviewer is required.")
    if not config.model_id.strip():
        raise ReviewError("Model id must not be empty.")


def _prepare_run(
    config: RunConfig,
    github: GitHub,
    started: datetime,
    validation_notes: list[str] | None = None,
) -> RunContext:
    commit = require_checkout(config.checkout)
    workspace = new_workspace(config.artifacts_dir, config.checkout)
    log(f"Review commit {commit} on {config.repo}")
    tracked = collect_tracked_issues(github, validation_notes)
    for entry in tracked:
        log(f"  #{entry['number']} [{entry['state']}] {entry['title']}")
    published_entries = [public_issue_entry(entry) for entry in tracked]
    for entry in published_entries:
        if entry.get("state") == "open" and entry.get("commit") == commit:
            entry["fixedness"] = "not-detected"
    (workspace.findings / "open-issues.json").write_text(
        json.dumps(published_entries, indent=2), encoding="utf-8"
    )
    baseline = previous_run_commit(github, branch_name(config.checkout))
    write_diff(config.checkout, baseline, commit, workspace.findings / "changes.diff")
    review_date = started.strftime("%Y-%m-%d")
    run_id, run_url = workflow_run_metadata(started, config.repo)
    workspace.review_config.write_text(
        json.dumps(review_configuration(config, workspace), indent=2), encoding="utf-8"
    )
    return RunContext(
        workspace=workspace,
        commit=commit,
        tracked=tracked,
        review_date=review_date,
        run_id=run_id,
        run_url=run_url,
    )


def _collect_results(
    config: RunConfig,
    github: GitHub,
    context: RunContext,
    validation_notes: list[str],
) -> tuple[list[dict], list[dict], dict[int, str], list[dict]]:
    findings_dir = context.workspace.findings
    raw_accepted = read_workspace_json(findings_dir / "accepted.json", context.workspace)
    raw_duplicates = read_workspace_json(findings_dir / "duplicates.json", context.workspace)
    assert isinstance(raw_duplicates, list)  # canonical_duplicates below enforces the same shape
    conflicting_indices = declared_candidate_indices(raw_accepted) & declared_candidate_indices(
        raw_duplicates
    )
    if conflicting_indices:
        raise ReviewError(f"Candidates are both new and duplicate: {sorted(conflicting_indices)}.")
    claimed_indices: set[int] = set()
    accepted = validate_accepted(
        raw_accepted,
        context.workspace,
        config.panel_size,
        claimed_indices=claimed_indices,
        validation_notes=validation_notes,
    )
    duplicates = canonical_duplicates(
        raw_duplicates,
        context.workspace,
        config.panel_size,
        claimed_indices=claimed_indices,
        validation_notes=validation_notes,
    )
    claimed_duplicate_targets = {
        entry["duplicate_of"]
        for entry in raw_duplicates
        if isinstance(entry, dict)
        and isinstance(entry.get("duplicate_of"), int)
        and not isinstance(entry["duplicate_of"], bool)
        and entry["duplicate_of"] > 0
    }
    # Re-evaluate the tracker immediately before applying results, while making
    # no claims of atomicity with the panel's reasoning.
    latest = collect_tracked_issues(github, validation_notes)
    fixedness = canonical_fixedness(
        read_workspace_json(findings_dir / "fixedness.json", context.workspace),
        workspace=context.workspace,
        panel_size=config.panel_size,
        tracked=latest,
        duplicate_ids=claimed_duplicate_targets,
        initial=context.tracked,
        icon4py_commit=context.commit,
        validation_notes=validation_notes,
    )
    return accepted, duplicates, fixedness, latest


def run_pipeline(config: RunConfig, publish: bool) -> None:
    started = now()
    _validate_config(config)
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if publish and not token:
        raise ReviewError("Publishing requires 'GITHUB_TOKEN' or 'GH_TOKEN'.")
    github = GitHub(token, config.repo)
    if publish:
        github.check_publication_ready()
    else:
        log("Dry run: reading the tracker but not publishing issues")

    validation_notes: list[str] = []
    context = _prepare_run(config, github, started, validation_notes)
    workspace = context.workspace
    failure = None
    primary_error: Exception | None = None
    actions: list[dict] = []

    def finalize() -> None:
        stats = collect_statistics(workspace, (now() - started).total_seconds())
        reports_dir = require_workspace_path(workspace.reports, workspace)
        if len(list(reports_dir.glob("*.md"))) == 1:
            append_report(
                workspace,
                actions=actions,
                publish=publish,
                stats=stats,
                failure=failure,
                validation_notes=validation_notes,
                run_id=context.run_id,
                run_url=context.run_url,
                review_date=context.review_date,
                repo=config.repo,
                commit=context.commit,
                checkout=config.checkout,
            )
        statistics_path = statistics_output_path(workspace)
        statistics_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    try:
        prepare_pi_packages(workspace, config.reviewers_dir)
        return_code = launch_awf(config, workspace)
        validate_workspace_artifacts(workspace)
        if return_code:
            raise ReviewError(f"The AWF review failed with exit code {return_code}.")
        overview_path(workspace)
        statistics_output_path(workspace)
        require_complete_review(config, workspace)
        accepted, duplicates, fixedness, latest = _collect_results(
            config, github, context, validation_notes
        )
        log("Reconciling with the issue tracker...")
        actions = reconcile(
            github,
            accepted=accepted,
            duplicates=duplicates,
            fixedness=fixedness,
            tracked=latest,
            repo=config.repo,
            commit=context.commit,
            date=context.review_date,
            run_id=context.run_id,
            panel_size=config.panel_size,
            publish=publish,
            actions=actions,
            checkout=config.checkout,
            run_url=context.run_url,
        )
    except Exception as exc:
        primary_error = exc
        failure = str(exc)
        raise
    finally:
        try:
            finalize()
        except Exception as exc:
            if primary_error is None:
                raise
            primary_error.add_note(f"Finalization also failed: {exc}")
            warn(f"Finalization failed after the review error: {exc}")

    log(f"Review finished. Report: {overview_path(workspace)}")


@cli.command(name="labels")
def labels(
    repo: Annotated[str, typer.Option(help="Repository as owner/name")],
) -> None:
    """Create missing ai-review labels."""
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if not token:
        LOGGER.error("Publishing requires 'GITHUB_TOKEN' or 'GH_TOKEN'.")
        raise typer.Exit(code=1)
    GitHub(token, repo).ensure_labels()


@cli.command(name="run")
def run(
    checkout: Annotated[Path, typer.Option(help="icon4py checkout to review")],
    repo: Annotated[str, typer.Option(help="Repository as owner/name")],
    panel_size: Annotated[int, typer.Option(help="Number of votes per finding")],
    model_id: Annotated[str, typer.Option(help="Model id, for example vendor/model-name")],
    model_base_url: Annotated[str, typer.Option(help="Upstream OpenAI-compatible API base URL")],
    *,
    reviewers_dir: Annotated[
        Path | None,
        typer.Option(
            help="Directory holding the reviewer focus files; defaults to <checkout>/.github/workflows/weekly-review/reviewers"
        ),
    ] = None,
    reviewer: Annotated[
        list[str] | None,
        typer.Option(
            "--reviewer",
            help="Reviewer to enable from the reviewers directory. Repeat the option; omit to run every reviewer the directory holds.",
        ),
    ] = None,
    model_context_window: Annotated[
        int | None,
        typer.Option(min=1, help="Model context window in tokens; pi uses its default if omitted"),
    ] = None,
    artifacts_dir: Annotated[
        Path | None, typer.Option(help="Parent for a fresh artifact workspace")
    ] = None,
    publish: Annotated[
        bool, typer.Option("--publish", help="Create and update GitHub issues")
    ] = False,
) -> None:
    """Run a review with explicit configuration."""
    reviewers_dir = reviewers_dir or (
        checkout.resolve() / ".github" / "workflows" / "weekly-review" / "reviewers"
    )
    reviewer = reviewer or []
    try:
        unknown = set(reviewer) - configured_reviewers(reviewers_dir).keys()
        if unknown:
            raise typer.BadParameter(f"Unknown reviewers requested: {', '.join(sorted(unknown))}.")
        selected = tuple(dict.fromkeys(reviewer)) or tuple(configured_reviewers(reviewers_dir))
        config = RunConfig(
            checkout=checkout.resolve(),
            repo=repo,
            panel_size=panel_size,
            reviewers=selected,
            reviewers_dir=reviewers_dir,
            model_id=model_id,
            model_base_url=model_base_url,
            model_context_window=model_context_window,
            artifacts_dir=artifacts_dir.resolve() if artifacts_dir else None,
        )
        run_pipeline(config, publish)
    except ReviewError as exc:
        LOGGER.error(str(exc))
        raise typer.Exit(code=1) from exc


if __name__ == "__main__":
    sys.exit(cli())
