# Weekly icon4py review

This pipeline reviews icon4py and publishes accepted findings as GitHub issues.
The enabled areas are architecture, correctness, and performance. Findings must
fall inside the reviewer's stated scope and pass the configured skeptic panel.

## Stages

The host driver is `scripts/python/weekly_review.py`:

1. Collect issues labeled `ai-review` and compute a diff baseline for the
   selected branch.
2. Create a fresh run workspace and install pi's packages on the host.
3. Run AWF with the selected model and reviewers.
4. Validate the findings, then create or update GitHub issues from the host.
5. Upload the report, findings, statistics, and session transcripts.

The `SKILL.md` file defines the reviewer instructions. Reviewers emit JSON with
finding text, a relative source path, line numbers, and a suggested fix. Finding
text is a string in every file that carries it; a candidate that does not match
the schema is logged and skipped without stopping the run.

The orchestrator writes exactly one merged fixedness verdict per eligible open
issue. `fixed` closes it only when every checker votes `fixed`. `persists`
requires a strict majority of the configured panel and adds a comment. Other
verdicts leave the issue open. No fixedness panel runs for closed or
human-rejected issues.

## Isolation and credentials

AWF runs the agent, not the host driver. It provides filesystem isolation and
an API proxy approved for the configured model.

- The host prepares pi packages before entering AWF. Network-isolated runs do
  not download packages.
- The upstream `OPENAI_API_KEY` is given to AWF's proxy on the host.
- The agent receives only the local proxy endpoint and the fixed placeholder
  `awf-placeholder`. The upstream key is never part of worker configuration.
- AWF rate limiting is disabled. Upstream request limits apply. Pi retries
  retryable model requests with backoff.
- The agent has no GitHub network path and receives no GitHub token. The host
  performs all issue reads and writes.

Checkout uses `persist-credentials: false`. Only the fresh workspace is
writable by the agent; the rest of the checkout is read-only. Using
`persist-credentials: false` does not store an automatic token in the checkout.

AWF supplies the endpoint `AWF_API_PROXY_OPENAI_URL`. The local worker
`agent_entry.py` turns it into a provider-neutral OpenAI-compatible endpoint.
The worker needs no knowledge of the CSCS endpoint or its API key.

## CLI

Required options on `run`:

- `--checkout`: checkout to review
- `--repo`: issue repository as `owner/name`
- `--panel-size`: positive vote count
- `--reviewer`: reviewer to enable; repeat for each enabled reviewer. Omit to run
  every reviewer the reviewers directory holds. Reviewer names are the file
  names in that directory.
- `--model-id`: exact model id
- `--model-base-url`: upstream OpenAI-compatible base URL

The optional `--model-context-window` sets the model context window in tokens.
Without it, pi uses its default of 128,000 tokens. Set the model's actual limit
so pi can compact its session correctly, especially for a smaller window.

`--reviewers-dir` points at the reviewer focus files. It defaults to
`<checkout>/.github/workflows/weekly-review/reviewers`.

`--artifacts-dir` selects the parent for the fresh workspace. If omitted, the
driver creates one under `_local/` in the checkout. Each workspace gets a
unique timestamped directory, so results and statistics cannot mix across runs.
Without `--publish`, the driver reads the tracker and prints planned actions
but does not change issues. Publishing needs `GITHUB_TOKEN` or `GH_TOKEN` and a
repository with Issues enabled. A publication check fails before the model run
if Issues are disabled.

Example, with all three reviewers enabled:

```bash
./scripts/run weekly-review run \
  --checkout /absolute/path/to/icon4py \
  --repo C2SM/icon4py \
  --panel-size 3 \
  --reviewer architecture \
  --reviewer correctness \
  --reviewer performance \
  --model-id zai-org/GLM-5.3-Flash \
  --model-base-url https://api.inference.cscs.ch/v1 \
  --artifacts-dir /tmp/weekly-review-runs
```

Add `--publish` to apply reconciled changes. Create labels separately if needed:

```bash
GITHUB_TOKEN=... ./scripts/run weekly-review labels --repo C2SM/icon4py
```

`awf`, `pi`, `rg`, and `fd` must also be on `PATH` (or use `AWF_BIN`). In CI,
the setup action installs AWF at a pinned revision before the run. It also
installs `ripgrep` and `fd-find` and creates the `fd` command link. The action
exports a digest-pinned runtime image tag; the driver passes it to AWF as
`container.imageTag` from `AWF_IMAGE_TAG`, so the binary and its containers come
from the same release. `AWF_IMAGE_TAG` is required: the driver stops when it is
unset, so a run can never fall back to the floating `:latest` images. It holds
the base tag followed by per-image digests, for example
`0.29.22,agent=sha256:…,squid=sha256:…,api-proxy=sha256:…`, which is what the
setup action exports and what the release publishes in `containers.txt`.

AWF refuses to start its agent when host .NET (CoreCLR) debug or diagnostic IPC
endpoints are visible. The GitHub runner creates those endpoints under its temp
directories. The CI workflow therefore removes `dotnet-diagnostic-*` and
`clr-debug-pipe-*` from `/tmp`, `TMPDIR`, `HOME`, and `RUNNER_TEMP` in a step
before the review, and logs each removed endpoint. AWF inspects those four
locations once, immediately before the agent command starts.

## Issue lifecycle

- The issue tracker is the ledger. Later reviews receive existing issues and
  newly rejected findings as context.
- Invalid and open issues have a `number`, title, description, source location,
  suggested fix; invalid entries only prevent future equivalent findings.
- A duplicate against an open issue adds a comment and updates `last_seen` in
  the metadata without rewriting human text.
- Closed issues are never reopened, whatever the closure history. An
  independently accepted finding about a closed issue creates a new issue.
- A human close leaves the original issue closed. It is not a request to
  suppress equivalent findings in the future; use `ai-review:invalid` for that.

Labels are created automatically:

| Label                    | Meaning                                        |
| ------------------------ | ---------------------------------------------- |
| `ai-review`              | Managed by the review pipeline                 |
| `ai-review:needs-triage` | No human has checked the finding               |
| `ai-review:confirmed`    | A human confirmed it                           |
| `ai-review:invalid`      | A human rejected it; suppress later duplicates |

`needs-triage` is the initial state for human review. `confirmed` records a
human's review and acceptance of a finding. These labels do not change the
voting, duplicate, or fixedness rules.

Before publication, the host validates the complete vote directory for each
positive decision. It reads `votes/<candidate_index>/` for new and duplicate
findings, and `fixedness/<issue-number>/` for fixedness. A candidate index is a
per-run locator for evidence, not a fingerprint or an identity across runs.
The issue number remains the ledger identity. Invalid or missing votes suppress
only the affected positive action and are recorded in the report. Fixedness
falls back to `unknown` when valid evidence does not support the claimed verdict.

## Issue format and report

An accepted finding has text fields, a source path, line range, reviewer, tags.
The host builds Summary, Evidence, Suggested fix, and Details sections. A hidden
`weekly-review:metadata` block stores source fields used by later reviews.
Location links pin to the detected commit:

```text
https://github.com/<owner>/<repo>/blob/<commit>/<path>#L<start>-L<end>
```

The host expands file references in narrative text, including `path.py:10`,
`path.py:10-20`, and bare filenames when they resolve unambiguously. The targets
are files tracked at the detection commit. Ambiguous basenames stay unchanged.
Hidden metadata, existing links, HTML comments, and fenced code examples remain
unchanged.

The `Run` entry links to the actual GitHub Actions invocation, including its
attempt number for retries. Local runs use an informative timestamp identifier
instead of an ISO-week label.

Later runs recover the metadata, Summary, Suggested fix, issue number, title,
state, and labels. This is intentionally not a full reconstruction of the raw
finding JSON. The issue number is identity; there is no fingerprint.

The host reads the current tracker again before applying results. That uses
newer labels and states without claiming atomicity with the panel's reasoning.

Each report contains the orchestrator's outcome, publication actions, elapsed
time, and per-session token usage. Reports and result JSONs are kept directly
in the run workspace so failures retain diagnostics. `statistics.json` is the
machine-readable statistics file.

GitHub updates are rejected when any assigned reviewer output is missing or
malformed, or when the reports directory does not hold exactly one report. A
failed run is never used as a later diff baseline.

## Diff baseline

The baseline is the head commit of the previous successful run on the same
The baseline is the head commit of the previous successful run on the same
branch. The driver learns the workflow from the runner's `GITHUB_WORKFLOW_REF`,
so it holds no workflow file name itself; local runs carry no workflow context
and get no baseline. A missing branch or no suitable previous run also means no
baseline. If no such commit is available locally, the driver uses a
full-checkout review.
Repository or checkout errors are failures. Failure to run `git diff` is not
treated as an empty diff.

## CI setup

The workflow runs on a schedule and on manual dispatch. Before enabling it in a
repository, a maintainer must:

- Create the `weekly-review` environment and add the inference API key to it as
  a secret, then map that secret to `OPENAI_API_KEY` in the job. The secret name
  is the workflow's choice.
  It reaches AWF's proxy as `OPENAI_API_KEY` and never reaches the agent.
- Confirm that Issues are enabled for the repository. The built-in
  `GITHUB_TOKEN` needs `contents: read`, `issues: write`, and `actions: read`,
  which the workflow declares.
- Set the review endpoint and model. The workflow passes
  `REVIEW_BASE_URL` and `REVIEW_MODEL_ID` from its own environment block; the
  driver has no built-in endpoint or model.
- Keep the reviewer focus files in
  `.github/workflows/weekly-review/reviewers/`. Each file there defines one
  reviewer.

## Files

```
.github/workflows/
  weekly-review.yml           # CI workflow
scripts/python/
  weekly_review.py            # Host driver and required CLI
scripts/data/weekly-review/
  agent_entry.py              # Sandbox-side worker
  SKILL.md                    # Orchestrator workflow
  agents/                     # Reviewer, skeptic, and fixedness agents
  settings.json               # Pi package declarations
  README.md                   # This document
```
