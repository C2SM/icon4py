# Rules

From the review comments on #1359 to #1503, each with one example. Only rules
the comments support. The pre-review lenses use the groups.

C, comments and docstrings

- C1. No comment or docstring that restates the computation
  ([#1475](https://github.com/C2SM/icon4py/pull/1475#discussion_r4025594050)).
- C2. One-line docstrings by default
  ([#1457](https://github.com/C2SM/icon4py/pull/1457#discussion_r3940134102)).
  Units and domain contracts ("on the full column") where the code cannot show
  them
  ([#1502](https://github.com/C2SM/icon4py/pull/1502#discussion_r4166095737)).
- C3. No Fortran call sites, line ranges, `sync_patch_array` or refin-ctrl
  markers, routine maps, "Fuses ..."
  ([#1475](https://github.com/C2SM/icon4py/pull/1475#discussion_r4025212522),
  [#1457](https://github.com/C2SM/icon4py/pull/1457#discussion_r3989234645)). No
  porting notes in the package
  ([#1359](https://github.com/C2SM/icon4py/pull/1359#discussion_r3879450343)).
- C4. No narrative about scheduling, overlap or debugging
  ([#1475](https://github.com/C2SM/icon4py/pull/1475#discussion_r4079516142)).
- C5. A clear name instead of an explaining comment
  ([#1491](https://github.com/C2SM/icon4py/pull/1491#discussion_r4145931023)).
- C6. Plain `#` comments and plain-text docstrings. Markup (Sphinx roles, reST,
  `#:`) is an exception that needs a reason, not the default
  ([#1490](https://github.com/C2SM/icon4py/pull/1490#discussion_r4120051444)).
- C7. No vague words ("often it fires")
  ([#1491](https://github.com/C2SM/icon4py/pull/1491#discussion_r4153475817)).
- C8. No statements that go stale ("measured on v08")
  ([#1503](https://github.com/C2SM/icon4py/pull/1503#discussion_r4180168953)). A
  TODO names its owner and its removal condition
  ([#1503](https://github.com/C2SM/icon4py/pull/1503#discussion_r4180284398)).
- C9. A marker's reason goes on the marker line
  ([#1457](https://github.com/C2SM/icon4py/pull/1457#discussion_r3931301731)).
- C10. Every technical claim is verified: no invented cause
  ([#1502](https://github.com/C2SM/icon4py/pull/1502#discussion_r4166785441)),
  no verified cause softened to "cause unknown"
  ([#1491](https://github.com/C2SM/icon4py/pull/1491#discussion_r4153518061)).

N, names and shared code

- N1. Search common before writing
  ([#1490](https://github.com/C2SM/icon4py/pull/1490#discussion_r4092716747),
  [#1359](https://github.com/C2SM/icon4py/pull/1359#discussion_r3796611843)
  redefined constants). Concrete physical processes stay in the component unless
  another component uses the same formula, and a move to common is its own PR
  ([#1359](https://github.com/C2SM/icon4py/pull/1359#discussion_r3892492777)).
  Similar formulas are never merged silently.
- N2. Verb first, named after the operation:
  `compute_saturation_vapour_pressure_over_water`, not `sat_pres_water_on_cells`
  ([#1503](https://github.com/C2SM/icon4py/pull/1503#discussion_r4166441727)).
  Don't invent names for things that already have one
  ([#1359](https://github.com/C2SM/icon4py/pull/1359#discussion_r3879508354)).
- N3. Interpolated field first, weights after
  ([#1475](https://github.com/C2SM/icon4py/pull/1475#discussion_r4025607007)).
- N4. Tendencies are `tend_<x>`
  ([#1502](https://github.com/C2SM/icon4py/pull/1502#discussion_r4166270052)).
  Parallel paths have parallel names
  ([#1491](https://github.com/C2SM/icon4py/pull/1491#discussion_r4122646400)).
  Names match sibling programs
  ([#1503](https://github.com/C2SM/icon4py/pull/1503#discussion_r4164161331)).
- N5. Physics names for intermediates, not `flux_up_c`
  ([#1491](https://github.com/C2SM/icon4py/pull/1491#discussion_r4130366333)).
- N6. No component prefix on types, the module alias gives it:
  `tmx_config.SolverType`
  ([#1457](https://github.com/C2SM/icon4py/pull/1457#discussion_r4003113889)).
- N7. The entry point is `run`
  ([#1475](https://github.com/C2SM/icon4py/pull/1475#discussion_r4024654873)).
  It is a component, not a granule
  ([#1475](https://github.com/C2SM/icon4py/pull/1475#discussion_r4036227251)).
- N8. Stencil modules are `<name>_stencils.py`, never the name of a component
  module
  ([#1491](https://github.com/C2SM/icon4py/pull/1491#discussion_r4130302626)).
- N9. Use the name ICON4Py already has for a quantity, not the Fortran one:
  `edge_cell_distance` from the grid geometry, not `edge_cell_length`
  ([#1457](https://github.com/C2SM/icon4py/pull/1457#discussion_r3940196871)).
  Follow `docs/variable_naming_convention.md`, and where it is silent match the
  argument names of the existing stencils
  ([#1475](https://github.com/C2SM/icon4py/pull/1475#discussion_r4036402356)).
- N10. A field that depends only on the horizontal mesh (edge lengths,
  distances, areas) belongs in the grid geometry, not in a component's metric
  state. Metric fields depend on the vertical grid and the run's configuration
  ([#1457](https://github.com/C2SM/icon4py/pull/1457#discussion_r3940196871)).
  If the geometry lacks the field, add it there in its own PR, as #1462 did.
- N11. A test helper that is not specific to the component (loading the
  experiment's namelists, finding the serialized data) goes to `model/testing`,
  so the next component finds it
  ([#1457](https://github.com/C2SM/icon4py/pull/1457#discussion_r3993026158)).

G, GT4Py

- G1. GT4Py, not numpy, for anything computed on fields
  ([#1457](https://github.com/C2SM/icon4py/pull/1457#discussion_r3931282471)).
- G2. No program that only a test calls, inline a field operator with one caller
  ([#1475](https://github.com/C2SM/icon4py/pull/1475#discussion_r4025336535),
  [#1475](https://github.com/C2SM/icon4py/pull/1475#discussion_r4025340649)).
- G3. One program per halo-exchange interval, not one file per field operator
  ([#1475](https://github.com/C2SM/icon4py/pull/1475#discussion_r4036623358),
  [#1359](https://github.com/C2SM/icon4py/pull/1359#discussion_r3864569404)).
  Don't defer fusion on guessed performance
  ([#1359](https://github.com/C2SM/icon4py/pull/1359#discussion_r3892542891)).
- G4. One source of vertical bounds per stencil, no `minlvl`/`maxlvl`, no `nlev`
  next to `vertical_end`
  ([#1491](https://github.com/C2SM/icon4py/pull/1491#discussion_r4146014957)).
  Every `KHalf`/`K` domain has a lower bound
  ([#1491](https://github.com/C2SM/icon4py/pull/1491#discussion_r4090886077)).
  Assembly bounds equal solve bounds
  ([#1488](https://github.com/C2SM/icon4py/pull/1488#discussion_r4083861353)).
- G5. Write the arithmetic the formula needs and nothing else.
  - No operation with a literal 0 or 1 that changes nothing: `-x`, not
    `wpfloat("0.0") - x`
    ([#1490](https://github.com/C2SM/icon4py/pull/1490#discussion_r4092709824)).
  - No argument that every caller fills with zeros: drop the argument and the
    term it feeds, rather than passing `0.0 * vn`
    ([#1491](https://github.com/C2SM/icon4py/pull/1491#discussion_r4145470908)).
  - Build a field from a literal (`0.0 * field`, `field * 0.0 + value`) only
    where GT4Py needs it, with a `TODO(owner)` and the GT4Py issue.
- G6. One field operator does one thing
  ([#1502](https://github.com/C2SM/icon4py/pull/1502#discussion_r4165874347)). A
  solver returns only its own term, and the caller operates on it
  ([#1491](https://github.com/C2SM/icon4py/pull/1491#discussion_r4130140021)).
  No duplicated computation
  ([#1502](https://github.com/C2SM/icon4py/pull/1502#discussion_r4166239886)).
  Name repeated terms
  ([#1490](https://github.com/C2SM/icon4py/pull/1490#discussion_r4090875534)).
- G7. No call reads and writes the same field, add a `new_*` output
  ([#1502](https://github.com/C2SM/icon4py/pull/1502#discussion_r4166351017)).
- G8. No allocation in the time step, no mutable fields in `constant_args`
  ([#1359](https://github.com/C2SM/icon4py/pull/1359#discussion_r3880454343),
  [#1359](https://github.com/C2SM/icon4py/pull/1359#discussion_r3880383676)).
  The component owns its intermediate buffers
  ([#1503](https://github.com/C2SM/icon4py/pull/1503), `a0d48f332`). Keyword
  arguments in every program call.
- G9. Don't introduce a new pattern for a one-off
  ([#1359](https://github.com/C2SM/icon4py/pull/1359#discussion_r3880546252)).

K, configuration

- K1. No defaults for runtime objects, "especially not this kind which silently
  makes you run single rank"
  ([#1359](https://github.com/C2SM/icon4py/pull/1359#discussion_r3864200413)).
- K2. No option or code without a use case
  ([#1359](https://github.com/C2SM/icon4py/pull/1359#discussion_r3880622582)).
  Unported namelist branches are rejected, and added back when needed
  ([#1490](https://github.com/C2SM/icon4py/pull/1490#discussion_r4095899788)).
- K3. Validation in `__post_init__`
  ([#1457](https://github.com/C2SM/icon4py/pull/1457#discussion_r3931326861)).
  Overrides merged into the parsed values, not passed alongside
  ([#1457](https://github.com/C2SM/icon4py/pull/1457#discussion_r3989511849)).
- K4. A sub-component takes the values it needs, not the whole config
  ([#1475](https://github.com/C2SM/icon4py/pull/1475#discussion_r4079576290)).
- K5. The timestep is configuration, not a test fixture
  ([#1490](https://github.com/C2SM/icon4py/pull/1490#discussion_r4122518899)).

T, tests

- T1. Every `StencilTest` has a numpy reference
  ([#1490](https://github.com/C2SM/icon4py/pull/1490#discussion_r4092773425)).
  No stencil tests of trivial operations
  ([#1475](https://github.com/C2SM/icon4py/pull/1475#discussion_r4025569760)).
- T2. No test that cannot fail
  ([#1457](https://github.com/C2SM/icon4py/pull/1457#discussion_r3933856619)).
  No smoke test the datatests cover
  ([#1503](https://github.com/C2SM/icon4py/pull/1503#discussion_r4180394822)).
  No duplicate tests across folders
  ([#1475](https://github.com/C2SM/icon4py/pull/1475#discussion_r4079489609)).
- T3. Don't change the setup to dodge a failure
  ([#1457](https://github.com/C2SM/icon4py/pull/1457#discussion_r3931309730)).
  `uses_concat_where` only where embedded fails
  ([#1457](https://github.com/C2SM/icon4py/pull/1457#discussion_r4003131655)).
- T4. Static fields are tested where they are defined
  ([#1457](https://github.com/C2SM/icon4py/pull/1457#discussion_r3933826457)).
- T5. Shared numpy helpers in `stencil_tests/utils.py` once a second module
  needs them. References used across packages in `testing/reference_funcs`.
- T6. Per-field measured tolerances ([testing](testing.md)), the rule written
  above the table
  ([#1503](https://github.com/C2SM/icon4py/pull/1503#discussion_r4231677959)),
  no shared module-wide rtol
  ([#1490](https://github.com/C2SM/icon4py/pull/1490#discussion_r4122466191)).
  No default arguments passed explicitly
  ([#1503](https://github.com/C2SM/icon4py/pull/1503#discussion_r4231066608)).
  Asserting helpers are named `assert_*`
  ([#1503](https://github.com/C2SM/icon4py/pull/1503#discussion_r4164142434)).
- T7. One test file per implementation file, with matching names
  ([#1359](https://github.com/C2SM/icon4py/pull/1359#discussion_r3880564431),
  [#1490](https://github.com/C2SM/icon4py/pull/1490#discussion_r4122480155)).
  Datatests are parametrized over the serialized dates
  ([#1490](https://github.com/C2SM/icon4py/pull/1490#discussion_r4122435213)).
  One savepoint class per ICON savepoint
  ([#1491](https://github.com/C2SM/icon4py/pull/1491#discussion_r4143744438)).
  The MPI test compares on the owner mask
  ([#1503](https://github.com/C2SM/icon4py/pull/1503#discussion_r4180358727)).
- T8. Check what a serialized field holds
  ([#1457](https://github.com/C2SM/icon4py/pull/1457#discussion_r3940347969)),
  using `scripts/python/inspect_savepoints.py` when useful.
