---
name: address-review
description: Use when addressing review comments on an ICON4Py PR.
---

# Addressing review

A separate skill. Commit messages and replies follow
[house-writing-style](../house-writing-style/SKILL.md).

- Verify each comment before acting on it. Answer the point made, on its own
  thread.
- One commit per point, body one or two sentences of why, citing the precedent
  it follows.
- Remove everything the change makes obsolete (old programs, helpers, tests,
  comments).
- Reply in the thread "Done in `<sha>`" plus one line if the change differs from
  the request. A deferral gets a `TODO(owner)` with the condition and a reply
  naming where it will be done.
- Ask the user whether the agent commits and pushes, or leaves edits for them to
  commit.
