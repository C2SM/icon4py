# Tests and tolerances

Agreement with ICON proves that the port reproduces the Fortran at the states
the serialized data visited, on the backend, precision and rank count that ran,
and nothing else. Two levels check it:

- L1: each stencil against a numpy reference (`StencilTest`), for the
  translation of one block.
- L2: each section, then the component, from entry to exit savepoint, for the
  composition and the state plumbing.

[Physics tests](physics-tests.md) go further, if the user asked for them. Layout
as in `CODING_GUIDELINES.md` and the example package.

- One test file per implementation file, with matching names:
  `stencils/<stage>_stencils.py` has `stencil_tests/test_<stage>_stencils.py`,
  `<stage>.py` has `integration_tests/test_<stage>.py`.
- A datatest per section (entry to exit savepoint), one for the component, one
  MPI test. All parametrized over the serialized dates.
- If the component gets wired into the driver, update the existing driver tests
  as well.
- A `StencilTest` reference is written from the Fortran, not from the GT4Py
  code. Its domain is narrower than the field, so a write outside the domain
  shows.
- The inputs of a `StencilTest` reach every branch of its block, first of all
  those the serialized data never takes ([scoping](scoping.md), Coverage).
- Where the code compares an input with a threshold (`t < tmelt`), set some
  points exactly to the threshold and some to each side of it. Random values
  almost never hit it, so a `<` ported as `<=` passes. Do this only for an input
  that is compared directly: for a computed value, round-off decides the side.
- Test inputs are built in `wpfloat`. A test is marked
  `@pytest.mark.single_precision_ready` once it passes in single precision. A
  single-precision run collects only marked tests, so an unmarked test is
  skipped, not passed.
- The component unit test uses `testing/component_tests.py`.
- A component benchmark test marked `continuous_benchmarking`, as in the example
  package. Profile it once with the [profiling](../../profiling/SKILL.md) skill
  before the port merges. Compare timings over equal repeats and rank counts,
  with the first step excluded.
- The single-rank component datatest and the MPI test share one `assert_*`
  helper and one tolerance table. It takes
  `owner_mask=decomposition_info.owner_mask(dims.CellDim)`, which is all true on
  a single rank. Fields ICON halo-exchanges after computing them are compared on
  all cells, halo included. Every other field is compared on owned cells only.
  The helper's docstring says which fields are which.

Tolerances. The gate is per-field tolerances measured with production flags:

- Measure on CSCS on all backends and both precisions:
  `cscs-ci run default;SESSIONS=model:model_mpi;BACKENDS=all;FLOAT_PRECISIONS=single:double;MODEL_SUBPACKAGES=<name>;MODEL_MPI_SUBPACKAGES=<name>;ICON4PY_DALLCLOSE_PRINT_INSTEAD_OF_FAIL=true;NUM_PROCESSES=0`.
  To measure the driver tests too, set both package lists to `<name>:driver` and
  add `LEVELS=unit:integration`: most of them are marked `integration`, and the
  default level is `unit`.
- Once the tolerances are in, run the same command without
  `ICON4PY_DALLCLOSE_PRINT_INSTEAD_OF_FAIL`. With it set no tolerance is
  checked, so a green run proves nothing.
- Install the
  [CI skill](https://github.com/eth-cscs/agent-skills/tree/main/skills/cscs-ci)
  if you don't have it already.
- Above each row, the raw worst values: `# measured atol=A, rtol=R`.
- Margin: worst times 1.1, rounded up to one significant digit.
- Enforce only the bound that fits: rtol where the relative deviation is at
  round-off level, atol otherwise, the other 0.0. Exact everywhere:
  `np.testing.assert_array_equal`.
- A relative deviation well above round-off needs a named cause before the field
  gets any tolerance, an atol included. Otherwise the atol can hide a small port
  defect, and nothing flags it later.
- The rule is written right above the table. No shared module-wide rtol: one
  sized for the worst backend hides regressions on the others.
- A round-off failure that only happens on a laptop is not a reason to loosen.
  CSCS is the reference.
- Single precision has its own values: write `x if test_utils.wp_is_dp else y`.
- Stencil tests use random inputs. An output that is a difference of two sums
  can land near zero: give it an atol.
- A thresholded or 0/1 output has no small deviation: round-off in its input
  flips a cell by a whole unit. Compare it exactly, allow a mismatch only where
  the input lies within a measured band around the threshold, and report how
  many cells flipped.
- A failing tolerance is a finding. Name the cause before changing the number
  (ICON behaviour not ported, a different level range, an input the test
  prescribes, a port defect), and say which are not ruled out. When only some
  cells fail, diff the routine across ICON versions before debugging the port.
- Locally, run one compiled backend. On CI every backend runs and must pass. Run
  another backend locally only to debug a failure CI found on it.

CI:

- `--datatest-skip` skips every test marked `datatest`. Run `--datatest-only` as
  well.
- `cscs-ci run default` runs double precision and only the MPI datatests. The
  merge queue runs both precisions and every MPI test, so run
  `FLOAT_PRECISIONS=single` and `MODEL_MPI_SUBSETS=basic` before merging.
- Read the job trace for `FAILED`, `TASK FAILURE` and `TIME LIMIT`, not only the
  job status.
- When the driver's single-rank against multi-rank test fails after the
  component is wired in, switch the new process off with config overrides first.
- No test compares a long ICON4Py run with ICON. Say so when reporting the port
  as validated.
