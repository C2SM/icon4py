---
name: porting
description: Use when asked to port an ICON Fortran scheme or component to ICON4Py ("port rte_rrtmgp", "port the AES cover scheme"), or to continue, slice or validate such a port.
---

# Porting an ICON component to ICON4Py

The port has to come out the way ICON4Py is written and how its reviewers want
it, not the way the Fortran is written.

Read the code the ICON entry routine reaches first. If the user has not named
the routine and the reference (question 1), ask for those alone. Then ask the
rest in rounds:

- A round has every question that can be asked now, each with a recommended
  answer. A question that depends on an open one waits for the next round:
  question 3 needs the experiment from question 2.
- Look up facts in the code, the namelist or the ICON log, don't ask for them.
  Decisions are the user's.
- An answer can raise new questions, and so can scoping. Keep asking until
  nothing is left assumed. S1 is not approved before that.

The questions:

1. The ICON entry routine, and which ICON repository, branch and commit is the
   reference.
2. Which run the port is for, and the validation experiment. For physics, that
   is the shared AES experiment (`exclaim_ape_aesPhys_sb`, icon-nwp!2200 at the
   time of writing), changed so that the scheme runs in it. `test_driver` and
   `test_parallel_driver` run it with every component ported so far, and the new
   one is added to them. A separate experiment gives savepoints that only one
   component can use, and one more archive to maintain.
   - The change can be large. Take the grid, initial state, input data and
     namelists from another experiment where that helps, and propose a new name
     if the old one no longer fits.
   - Keep to options ICON4Py supports, for the components already ported too.
     List each option you replace, and with what.
   - List the existing tests and tolerances that depend on the current data, and
     what the driver needs to run the new setup.

   For anything else, use an existing experiment in
   `model/testing/.../definitions.py`, or a new one. Check the changed
   experiment, or a candidate, against the source before proposing it:
   - The scheme runs in it. Follow the conditions from the initialization and
     the time loop to the entry routine, including values the testcase hardcodes
     (surface types, masks).
   - Every input file and variable the scheme reads exists for its grid.
   - The processes that feed the scheme are on. One that is off can leave an
     input at zero, and the branches that depend on it unchecked.

   Show the result of each check. If one fails, say whether the fix is in the
   namelist, the input data or ICON's Fortran. Look for an experiment that
   passes and take the setup from it. Prefer that over changing Fortran or
   making up input data.
3. Where the port stops. The scope is what the run from question 2 needs, the
   validation experiment decides what the data can check, and the difference
   goes to Coverage ([scoping](references/scoping.md)). List what the entry
   routine reaches: code paths, namelist branches, configuration options, and
   the other components and models it calls or reads from (the surface, land,
   the ocean). Propose what is in, with the reason for each. Nothing goes in or
   out without the user's answer. What is out is rejected at configuration time.
4. Which existing package to copy the layout from. Propose the candidates that
   follow the current ADR 0004. The user may give the design up front. The agent
   departs from it only with a stated reason. This is the example package the
   other files refer to. For what it has no example of, use these as backup:
   - package layout, sections, configuration and tests:
     `model/atmosphere/subgrid_scale_physics/tmx/`;
   - benchmark test: `test_benchmark_diffusion.py` in
     `model/atmosphere/diffusion/`;
   - physics test: `test_tracer_advection_convergence.py` in
     `model/driver/tests/driver/validation_tests/`.
5. Whether the agent builds and runs the instrumented ICON itself, or hands over
   a checklist.
6. Whether ICON will call the result (default no, the
   [icon-integration](../icon-integration/SKILL.md) skill).
7. Whether to add physics tests that touch no savepoint (default no,
   [physics tests](references/physics-tests.md)).

Then run the phases. At each stop, show the user what the row says and wait for
approval:

| phase                                                           | stop                                                                    |
| --------------------------------------------------------------- | ----------------------------------------------------------------------- |
| [scoping](references/scoping.md)                                | S1: section table, inputs and outputs, external inputs, branches, reuse |
| [serialization](references/serialization.md)                    | S2: the ICON run, if the user runs it                                   |
| shared code first ([writing](references/writing.md))            | S3: every addition to or move into `model/common`                       |
| port the sections ([writing](references/writing.md), parallel)  |                                                                         |
| [component and driver](references/component.md)                 |                                                                         |
| [tests and tolerances](references/testing.md)                   |                                                                         |
| [physics tests](references/physics-tests.md), if asked          |                                                                         |
| [pre-review](../pre-review/SKILL.md) of overview PR             |                                                                         |
| review of overview PR ([slicing](references/slicing.md))        | S4: one reviewer, cross-cutting decisions only                          |
| [slicing](references/slicing.md)                                | S5: before opening each PR                                              |
| [addressing review](../address-review/SKILL.md)                 | ask whether the agent commits and pushes, or leaves edits for the user  |
| [profiling](../profiling/SKILL.md), once before the port merges |                                                                         |
| [icon-integration](../icon-integration/SKILL.md), if asked      |                                                                         |

Plan file. Write what was decided to `PLAN.md` in the root of the integration
branch, so there is a record and a new session can continue from it:

- the answers to the questions above, with the reasons;
- what the user approved at S1: the section table, inputs and outputs, branches,
  the source of each external input;
- every later decision, and which phases and sections are done.

Update it at each stop and whenever a section is merged, in a commit of its own.
It is never part of a slice, and the description of the overview PR has a
reminder to delete it before anything that contains it is merged into main. A
session that continues a port reads it first, and checks it against the branch.

Agents:

- One orchestrator owns the integration branch, every git operation on it,
  pytest, and every stop.
- One porting agent per section, each in its own worktree, branching off the
  integration branch. It commits as it goes, so a session that dies loses
  nothing, and hands back a branch. The orchestrator merges the branches in
  section order, so the integration branch stays a commit series in slice order
  ([slicing](references/slicing.md)).
- One pytest at a time on the machine. The orchestrator hands out the slot.
  Concurrent runs give wrong numbers, not crashes, even with separate build
  caches.
- One `GT4PY_BUILD_CACHE_DIR` per worktree and backend. A shared cache breaks
  across worktrees with different Pythons.
- Pre-review agents are read-only and report. The orchestrator applies their
  findings.
- Run only as many agents at once as the orchestrator and the user can review.

Tooling. Change nothing in the repository's tooling beyond registering the new
package: no new linters or type checkers (ICON4Py uses mypy only), pre-commit
hooks, dependencies or CI jobs. If the port needs one, ask the user. It then
goes in its own PR ([slicing](references/slicing.md), side changes).

Claims. Every technical claim the agents write (code comment, docstring, commit
message, PR body, review reply) cites a `file:<method-name>`, a run (command and
result) or a doc. Otherwise mark it unverified or delete it. This cuts both
ways: an invented cause is wrong, and so is a verified cause softened to "cause
unknown". Mark an inference as an inference, and record what could not be
established. When two sources disagree, say so. When a measurement contradicts
an expectation, check the arithmetic before proposing a mechanism.

Debugging. When a test fails or a result looks wrong, find the cause before
changing any code, with the `systematic-debugging` skill from
[superpowers](https://github.com/obra/superpowers). Without it: reproduce the
problem, test one hypothesis at a time, and fix the cause, not the symptom.

Other skills. No other skill collection is required. Where an installed one
disagrees with this skill, this skill wins (superpowers, for example, never runs
implementation agents in parallel).

Keeping the skills current. When the port's last slice merges, and whenever
ICON4Py moves to a GT4Py version with the fix for a pitfall, the agent proposes
edits to these skills for:

- a reviewer comment that no review rule covers (a new rule, linked to the
  comment),
- a pitfall that no longer reproduces with ICON4Py's GT4Py version,
- a statement about a tool that has changed (an ICON switch, a CI option),
- a rule the port had to break, with the reason.

Each edit goes in its own PR, reviewed by a human before it merges, never into
the port's branches.
