# Physics tests (optional)

Only when the user asks for them (question 7 in [SKILL.md](../SKILL.md)). For
an example, see
`model/driver/tests/driver/validation_tests/test_tracer_advection_convergence.py`.

Every datatest compares against ICON, so none can find ICON disagreeing with the
scheme as published: the expected values come from ICON's own code and
constants. Tests that touch no savepoint can, using the scheme's documentation
and papers:

- Algebraic invariants of the operator: conservation, partition of unity, a
  neutral limit that returns the published constants. They need no paper and are
  the cheapest.
- Exact discrete identities. Where discrete modes are eigenvectors of the
  operator, the amplification per step is exact and depends on the configuration
  (an implicitness weight of 1.0 or 0.5 changes it), so the test checks the
  discretisation, not only the arithmetic.
- A published intercomparison, run forward in time. It is the only kind that
  tests a trajectory, so the only one that finds a defect that grows over many
  steps. Its tolerance is the published spread between models. A bound of your
  own is labelled as such in the code.
- A convergence study: run from analytic initial conditions on a series of
  resolutions and check the order of convergence the scheme claims.
- The paper's equations: write the closure from the paper's symbols and assert
  the code against it over a range of inputs. Sign conventions often differ, and
  a constant written as a product in a comment may round a closed form.

Mark the ones that run the model forward (an intercomparison, a convergence
study) `@pytest.mark.level("validation")`, so a default run skips them. They run
only in `cscs-ci run all`, or when asked for with `LEVELS=validation` on CI or
`--level validation` locally. The cheap ones (invariants, discrete identities)
stay at unit level, so the merge queue runs them.

Each test comes with a mutation that breaks it, calling the same assertion
function inside `pytest.raises`. Whether the mutation tests are committed or
only run while writing the test is to be decided with the reviewers.

A physics test that fails for a real reason is a result. Do not loosen its
tolerance. Name the candidate causes (a property of the scheme that would bias
the Fortran the same way, an input the test prescribes, a port defect) and say
which are not ruled out.
