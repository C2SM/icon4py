---
name: pre-review
description: Use before asking for review of an ICON4Py PR, including the overview PR and the slices of a port, to check the diff against the team's review rules.
---

# Pre-review

A separate skill, also useful for PRs that are not ports. Runs on the overview
PR before S4 and on each slice before S5.

One read-only agent per lens, in parallel, each given the diff and its rule
group from [review rules](../../../CODING_GUIDELINES.md#review-rules):

1. Comments and docstrings (C).
2. Names and shared code (N). Searches `model/common`, dycore, diffusion and the
   other components for anything the diff re-derives, and proposes the move or
   makes it (S3 still applies). A similar but not identical formula is a review
   comment, never a silent merge.
3. GT4Py idioms (G).
4. Tests and tolerances (T).
5. Claims ([porting](../porting/SKILL.md)): every claim in the diff, the commit
   messages and the PR body, checked against code or a run.

Each finding: `file:line`, the rule, the evidence, the change. The orchestrator
applies them, one commit per finding group. A finding that is posted instead of
applied is written as a review comment following
[house-writing-style](../house-writing-style/SKILL.md).
