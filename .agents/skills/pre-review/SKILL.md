---
name: pre-review
description: Use before asking for review of an ICON4Py PR, including the overview PR and the slices of a port, to check the diff against the team's review rules.
---

# Pre-review

A separate skill, also useful for PRs that are not ports. Runs on the overview
PR before S4 and on each slice before S5.

Read-only agents in parallel. Each reads the whole
[CODING_GUIDELINES.md](../../../CODING_GUIDELINES.md), is given the diff, and
checks it against its own part:

- One agent per rule group in
  [review rules](../../../CODING_GUIDELINES.md#review-rules), as many as the
  section has when the pre-review runs.
- One agent for the rest of the guidelines, outside the review rules.
- One agent for claims ([porting](../porting/SKILL.md)): every claim in the
  diff, the commit messages and the PR body, checked against code or a run.

The agent for names and shared code (N) also reads N2 to N9 in the
[naming conventions](../../../docs/naming_conventions.md#rules-from-reviews). It
searches `model/common`, dycore, diffusion and the other components for anything
the diff re-derives, and proposes the move or makes it (S3 still applies). A
similar but not identical formula is a review comment, never a silent merge.

Each finding: `file:line`, the rule, the evidence, the change. The orchestrator
applies them, one commit per finding group. A finding that is posted instead of
applied is written as a review comment following
[house-writing-style](../house-writing-style/SKILL.md).
