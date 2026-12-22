# Serialization

Serialize per section, not per stencil, at the points the user confirmed in the
section table ([scoping](scoping.md)). If one of them turns out wrong while
instrumenting ICON, ask the user before moving it. Build ICON with its
production flags.

- Savepoints at the entry and exit of every section, plus the component entry
  and exit. One savepoint class in `model/testing/.../serialbox.py` per ICON
  savepoint.
- Serialize state, not configuration. The configuration comes from ICON's echoed
  namelists through `scripts/python/fortran_config_converter.py`.
- Skip the init-step call. Datatests are parametrized over the serialized dates,
  taken from `Experiment.dates`.
- Choose the dates by what their data can check. The dates have to be:
  - after the first step, unless the scheme does something different there;
  - late enough that every field the scheme reads has been computed, not only
    initialized (a field from the previous step, or one updated every few
    steps);
  - in a run that stays finite. Before S1, run ICON with its production flags
    and without savepoints past the last date, and follow the minimum and
    maximum of the scheme's fields, to see that they don't run away; if they
    do, report to the user.

  Start later in the run only if the early dates miss one of these, or a branch
  that a later one reaches. The user approves the dates at S1.
- Before measuring anything, check every reference field with
  `scripts/python/inspect_savepoints.py`: it is finite, it is non-degenerate
  (not all zero, not constant), and its minimum and maximum are not those of a
  run that is blowing up (a wind of 1e5 m/s). The script marks `NON-FINITE`,
  `ALL ZEROS` and `UNIFORM` fields, but the minimum and maximum have to be read.
  ICON exiting with code 0 shows none of this. A tolerance of 0.0 against an
  all-zero field proves nothing.
- Check which branches on the model state the serialized dates reach: evaluate
  each condition on the savepoint's fields and count the cells. Tell the user
  which ones no date reaches, and which ones cannot be checked because the
  condition uses a local variable. Both get `StencilTest` inputs
  ([testing](testing.md)).
- Check what each field holds. A name can mislead: ICON's `ta_phy` is a
  temperature, not a tendency.
- GPU ICON can serialize stale data: `!$ser accdata` is a bare
  `!$acc update host` with no wait on the async queue. Compare such a field at a
  savepoint where it is fresh, and document the verified cause, not "cause
  unknown".
- Multi-rank archives (2 and 4 ranks) for the MPI test.
- An input the archive lacks is added to the serialization, and the data is
  generated again. It is never synthesized in a test.
- Never read a namelist in a test. Get the configuration options from the
  Config.

If the user runs ICON (question 5 in [SKILL.md](../SKILL.md)), hand over a
checklist: ICON branch and commit, build flags, experiment and namelist, output
path, archive name and version as in `docs/testdata_generation.md`. The coverage
run before S1 ([scoping](scoping.md)) gets its own. Otherwise run it. The
instrumentation is in ICON's `src/serialization/mo_icon4py_verification.f90`.
Push a tag for the ICON commit the data comes from.

Placing the data:

- Put the archive where `ICON4PY_TEST_DATA_PATH` expects it and touch
  `.extraction_complete` before any datatest, or the framework deletes the
  directory and tries to download.
- Run datatests with `ICON4PY_ENABLE_TESTDATA_DOWNLOAD=false` until the archive
  is uploaded.
- A new archive version in `definitions.py` blocks merging until the archive is
  uploaded. Never re-upload an existing version: new data gets a new version.
