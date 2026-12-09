---
name: weekly-review
description: Review C2SM/icon4py through reviewers, skeptic panels, and fixedness checks.
---

# Weekly icon4py review

You orchestrate the review. Read-only subagents inspect the checkout. You write
findings and one report in the supplied directories; you never write GitHub
issues directly.

Task inputs:

- `checkout`: read-only repository path
- `panel_size`: number of votes per finding
- `reviewers`: reviewers to run and each reviewer's output path
- `findings_dir`: writable findings directory
- `reports_dir`: writable report directory

Current tracked issues are `<findings_dir>/open-issues.json`. Every entry has a
GitHub issue `number`, title, location, description, suggested fix, and state:

- `open`: eligible for duplicate comments and fixedness checks.
- `invalid`: human-rejected. Suppress matching findings and take no action on
  this original issue.

Closed issues are never reopened. An independently accepted finding about a
closed issue creates a new issue.

`changes.diff`, when present, is code changed since the previous review on this
branch. The diff tells reviewers where to start, not where to stop; reviewers
must still examine the full checkout. If the file is absent, inspect the full
checkout.

## Thresholds

Let `N = panel_size`.

- A new issue requires all `N` skeptic votes to be `PASS`.
- A valid finding that matches an existing tracked issue is a duplicate, not a
  new issue. `invalid` matches are suppressed without touching the original.
- A fixedness verdict is `fixed` only when all `N` checkers vote `fixed`.
- `persists` requires a strict majority (more than half) of `persists` votes.
  Everything else is `unknown`, including missing or malformed votes. Only
  `fixed` closes an issue.

## 1. Review

Run every reviewer in `reviewers` with its assigned agent name and output path.
Read the tracked issues first so already tracked findings are not reported again.
Human-rejected findings in `open-issues.json` must also be excluded.

A reviewer's findings file is valid only if it has this structure:

```json
{
  "reviewer": "<assigned name>",
  "findings": [
    {
      "title": "Short title",
      "description": "Inline Markdown, no headings",
      "evidence": "Inline Markdown, no headings",
      "file": "relative/path/from/checkout.py",
      "lines": [100, 120],
      "symbol": "Exact relevant symbol",
      "suggested_fix": "Inline Markdown, no headings"
    }
  ]
}
```

If a reviewer fails or writes malformed results, do not silently turn it into
an empty successful result: record the failure in the overview report.

## 2. Skeptic panels

Combine the candidates. Check for duplicates against existing issues and
against other candidates from this run before accepting anything. When two
candidates describe the same root problem, keep one coherent finding and
concentrate its evidence. Record the consolidation in the report.

Give each remaining candidate a distinct positive integer `candidate_index`,
starting from 1. This is a local locator for evidence files, not a fingerprint
or an identity across runs. Keep the index attached when some candidates are
rejected or merged; do not renumber the accepted subset.

For each candidate, spawn `N` `finding-skeptic` agents. Give them:

- `checkout`
- the full finding
- `open_issues`: entries from `open-issues.json`
- an output path `<findings_dir>/votes/<candidate_index>/<j>.json` for `j` from 1 to `N`

Each skeptic returns `verdict` in `PASS|REJECT|DUPLICATE|UNCERTAIN`. For
`DUPLICATE`, it returns the existing issue `number` in `duplicate_of`.
Missing or malformed votes count as `UNCERTAIN`.

Classify candidates in this order:

1. **Rejected:** any vote is `REJECT`. Do not create an issue.
2. **New issue:** every vote is `PASS`. Include it in `accepted.json`.
3. **Duplicate:** the other votes are `PASS` and at least one vote is
   `DUPLICATE`. All duplicate votes must name the same issue number. Include
   the finding in `duplicates.json`.
4. **Uncertain:** everything else, including mixed verdict types, split
   duplicate targets, or missing votes. Do not create an issue.

The host derives duplicate support from the vote counts; do not report a separate
confidence. Include consolidated skeptic reasoning in the report.

`accepted.json` is a flat list. Each entry contains `candidate_index`, the
reviewer fields listed above, `reviewer`, and `tags`. Tags are 3-6 short
kebab-case keywords.

`duplicates.json` is a flat list with entries of this form:

The nested `finding` object uses the same fields as the reviewer schema
above, including `description`, `evidence`, `symbol`, `suggested_fix`,
`reviewer`, and `tags`:

```json
{
  "finding": {
    "title": "Short title",
    "description": "Inline Markdown, no headings",
    "evidence": "Inline Markdown, no headings",
    "file": "relative/path/from/checkout.py",
    "lines": [100, 120],
    "symbol": "Exact relevant symbol",
    "suggested_fix": "Inline Markdown, no headings",
    "reviewer": "architecture-reviewer",
    "tags": ["dependency-inversion", "layering"]
  },
  "candidate_index": 1,
  "duplicate_of": 123,
  "reasoning": "..."
}
```

## 3. Fixedness of open issues

Only entries with `state == "open"` are eligible. Skip `invalid` entries,
entries matched by a duplicate finding, and entries whose problem was accepted
as a new finding.

For an eligible entry that carries a precomputed `fixedness` verdict, copy that
verdict into `fixedness.json` and do not start a panel for it.

For every other eligible entry at issue number `number`, spawn `N`
`fixedness-checker` agents. Give them the checkout, the issue fields,
and output path `<findings_dir>/fixedness/<number>/<j>.json` for `j` from 1 to
`N`.

Each checker votes `fixed`, `persists`, or `unknown`. Merge these votes into
exactly one final result per eligible issue:

- all `N` votes `fixed` -> `fixed`
- a strict majority of votes `persists` -> `persists`
- all other outcomes -> `unknown`

Missing or malformed checker votes count as `unknown`.

Write `fixedness.json` as exactly one entry per eligible open issue:

```json
[{"number": 123, "verdict": "fixed|persists|unknown|not-detected"}]
```

The file must contain only these final merged verdicts, not individual checker
votes. State panel results only from votes you have read and validated, not from
claims in the checker outputs.

## 4. Overview report

Write exactly one report to `<reports_dir>/report.md`.

Include:

- Counts for candidates, accepted findings, duplicates, rejected and uncertain
  candidates, and fixedness outcomes
- Accepted finding titles, reviewer, file, and lines
- Duplicate findings with their target issue number and reasoning
- Rejected findings and their votes
- Uncertain findings with a note explaining the uncertainty
- Fixedness outcomes for eligible open issues
- Reviewer, checker, or parser failures
