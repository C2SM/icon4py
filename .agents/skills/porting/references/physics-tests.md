# Physics tests (optional)

Only when the user asks for them (question 7 in [SKILL.md](../SKILL.md)).

A datatest compares the port with ICON, so it cannot show that ICON itself
disagrees with the scheme as published. A physics test can: its expected values
come from the scheme's documentation and papers, never from a savepoint or from
ICON's code.

Read the documentation and the papers, then propose to the user which of these
tests fit the scheme, cheapest first:

1. Invariant: a property that holds for any input. The operator conserves the
   total, the weights of an interpolation sum to one, a limiting case returns
   the published constants.
2. Published formula: write the paper's formula in the test, in the paper's
   symbols, and compare the code with it over a range of inputs. Check the sign
   conventions first, they often differ. Check the constants too: the one in the
   code can be a rounded value of the one in the paper.
3. Exact amplification, for a linear operator such as diffusion: start from a
   single wave on the grid. One step multiplies it by a factor that follows
   from the discretised equations. Compute the factor for the configuration the
   test uses (the implicitness weight changes it) and compare.
4. Convergence study: start from analytic initial conditions, run on a series of
   resolutions, and check that the error decreases with the order the scheme
   claims.
5. Published intercomparison: run the case forward in time and compare with the
   published results. The tolerance is the spread between the published models.
   A bound of your own is labelled as such in the code. Only this kind checks a
   long run against published results, so it can find a defect that grows over
   many steps.

Where they go:

- 1 to 3 do not run the model. They go into the component's `unit_tests/`, at
  unit level, so the merge queue runs them.
- 4 and 5 run the model forward. They go into
  `model/driver/tests/driver/validation_tests/`, marked
  `@pytest.mark.level("validation")`, so a default run skips them. They run only
  in `cscs-ci run all`, or when asked for with `LEVELS=validation` on CI or
  `--level validation` locally.

Check that each test can fail: break the code or the input on purpose (a
mutation) and call the same assertion function inside `pytest.raises`. Whether
the mutation tests are committed or only run while writing the test is to be
decided with the reviewers.

A physics test that fails for a real reason is a result. Do not loosen its
tolerance. Report to the user the candidate causes (a property of the scheme
that would bias the Fortran the same way, an input the test prescribes, a port
defect) and say which are not ruled out.
