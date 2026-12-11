# Slicing into PRs

Build the whole port first on the integration branch, as a series of commits in
the order the slices will be merged. Seeing the whole port at once shows
problems a split from the start would hide. Open it as a draft PR, the overview
PR. It is never merged: it gives reviewers the whole picture, every slice links
to it, and it is closed when the last slice merges.

Don't ask for line-level review of the overview PR. On a PR that size the
comments don't converge, and the slices get the same comments again.

S4: after the pre-review agents ([pre-review](../../pre-review/SKILL.md)), one
human reviewer reads the overview PR for cross-cutting decisions only:

- what goes into `model/common`, and whether that kind of code belongs there at
  all;
- component boundaries;
- configuration;
- how the port is sliced;
- any change to a shared API.

Such a decision is easy to miss inside thousands of lines of other changes, and
expensive to undo once the slices are open.

Slice order:

1. Shared code: each new or moved operator, solver, factory entry or config
   machinery change, tested in common. Side changes (CI, unrelated experiments,
   bindings) get their own PRs as well.
2. Package skeleton, configuration, static states.
3. One PR per section, each with its datatest.
4. The component, driver wiring and MPI test.

Code that no datatest of the slice runs goes to the slice that wires it in. Each
slice targets the previous slice's branch and is retargeted to main when that
merges. Trigger narrow CSCS runs (`MODEL_SUBPACKAGES=common:<name>`). PR bodies
follow [house-writing-style](../../house-writing-style/SKILL.md) and link the
overview PR and the previous slice.
