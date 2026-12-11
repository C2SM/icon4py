# Tests and tolerances

Agreement with ICON proves that the port reproduces the Fortran at the states
the serialized data visited, and nothing else. Two levels check it:

- L1: each stencil against a numpy reference (`StencilTest`), for the
  translation of one block.
- L2: each section, then the component, from entry to exit savepoint, for the
  composition and the state plumbing.

[Physics tests](physics-tests.md) go further, if the user asked for them.
Layout as in `CODING_GUIDELINES.md` and the example package.

- One test file per implementation file, with matching names:
  `stencils/<stage>_stencils.py` has `stencil_tests/test_<stage>_stencils.py`,
  `<stage>.py` has `integration_tests/test_<stage>.py`.
- A datatest per section (entry to exit savepoint), one for the component, one
  MPI test. All parametrized over the serialized dates.
- If the component gets wired into the driver, update the existing driver tests
  as well.
- The component unit test uses `testing/component_tests.py`.
- A component benchmark test marked `continuous_benchmarking`, as
  `test_benchmark_diffusion.py` in diffusion. Profile it once with the
  [profiling](../../profiling/SKILL.md) skill before the port merges. Compare
  timings over equal repeats and rank counts, with the first step excluded.
- The single-rank component datatest and the MPI test share one `assert_*`
  helper and one tolerance table. It takes
  `owner_mask=decomposition_info.owner_mask(dims.CellDim)`, which is all true on
  a single rank. Fields ICON halo-exchanges after computing them are compared on
  all cells, halo included. Every other field is compared on owned cells only.
  The helper's docstring says which fields are which.

Tolerances. Bitwise agreement with FMA off is a tool for finding a mismatch, set
by hand (`CXXFLAGS=-ffp-contract=off`, `NVCC_APPEND_FLAGS=--fmad=false`, and an
ICON reference built without FMA), never in a package `conftest.py`. It is not
the gate. It becomes the gate only when the port is integrated back into ICON
(question 6 in [SKILL.md](../SKILL.md)), which the
[icon-integration](../../icon-integration/SKILL.md) skill details. Here the gate
is per-field tolerances measured with production flags:

- Measure on CSCS on all backends: `cscs-ci run default;...;ICON4PY_DALLCLOSE_PRINT_INSTEAD_OF_FAIL=true;NUM_PROCESSES=0`.
- Install the [CI
  skill](https://github.com/eth-cscs/agent-skills/tree/main/skills/cscs-ci) if
  you don't have it already.
- Above each row, the raw worst values: `# measured atol=A, rtol=R`.
- Margin: worst times 1.1, rounded up to one significant digit.
- Enforce only the bound that fits: rtol where the relative deviation is at
  round-off level, atol otherwise, the other 0.0. Exact everywhere:
  `np.testing.assert_array_equal`.
- The rule is written right above the table. No shared module-wide rtol: one
  sized for the worst backend hides regressions on the others.
- A round-off failure that only happens on a laptop is not a reason to loosen.
  CSCS is the reference.
- Locally, run one compiled backend. On CI every backend runs and must pass.
  Run another backend locally only to debug a failure CI found on it.
