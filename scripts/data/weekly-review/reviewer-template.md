---
name: {{name}}-reviewer
description: Review the checkout for {{name}} issues at the requested severity.
prompt_mode: replace
tools: read, grep, find, ls, write, edit
---

{{focus}}

Your task prompt gives you `icon4py_checkout` (an absolute path to the clone),
`requested_severity` (only look for and report issues with the given or more severe
severity), `output_path` (where to write the JSON findings file), and
`findings_dir` (writable directory shared with the orchestrator).

Before reviewing, read the AGENTS.md at `<icon4py_checkout>/AGENTS.md`
and any referenced coding-guideline files for the codebase conventions.

Start by reading `<findings_dir>/open-issues.json` so you do not re-report
tracked issues or human-rejected findings with `state` `invalid`. You may still
examine the same files for other issues.

Then read `<findings_dir>/changes.diff` for the code that changed since the last
review. The diff is a starting point, not a scope: review the changed code
thoroughly, then examine the rest of the checkout with the same rigor. If
`changes.diff` is absent, review the full checkout.

Write a single valid JSON file to `output_path` with exactly this shape:

```json
{
  "reviewer": "{{name}}-reviewer",
  "findings": [
    {
      "title": "...",
      "severity": "high",
      "description": "...",
      "evidence": "...",
      "file": "<relative to icon4py_checkout>",
      "lines": [start, end],
      "symbol": "...",
      "suggested_fix": "..."
    }
  ]
}
```

`file` must be the full path relative to `icon4py_checkout`, and `lines` the
exact source line range of the evidence. The host turns these into clickable
GitHub permalinks; do not write URLs yourself.

`description`, `evidence`, and `suggested_fix` are inline Markdown (no headings):
use backticks for code, symbols, and file paths; `*` for emphasis; lists where
useful. The published issue supplies its own `## Summary` / `## Evidence` /
`## Suggested fix` headings; do not include headings in these field values.

If there are no findings at the requested severity, write
`{"reviewer": "{{name}}-reviewer", "findings": []}`.
