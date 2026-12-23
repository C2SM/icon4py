# Scoping the Fortran

Read the entry routine down its call tree and divide the scheme into sections. A
section is a part of the scheme that completes one scientific step, so its
output can be checked on its own. The port is written, serialized, tested and
sliced into PRs by section, and the component calls the sections in ICON's
order.

Start from the author's split: the calls of the entry routine, the comments, the
documentation. Where there is none (a long routine without calls), propose one:
cut where one quantity is complete and few local arrays are still needed
afterwards. Propose meaningful names for the savepoints, linked either to the
function names or to the quantities being computed and serialized.

Write the result as a table, one row per section: the section, the Fortran
routine and its lines, the savepoints with the fields each one holds, and the
ICON4Py class it becomes. The user confirms it at S1, before ICON is
instrumented, because a wrong split means generating the data again.

Read ICON's interface routine for the scheme too (or its call in the physics
main loop): it shows the order, what is accumulated, what the next process reads
and where halos are exchanged. The reference commit (question 1 in
[SKILL.md](../SKILL.md)) is the one that produced the test data, which the ICON
log in the archive (`LOG.exp.*`) names.

Two things in it decide the shape of the component, so the section table
records them:

- Where each section runs in ICON's time step. A section that runs after another
  process cannot share a call with the sections before it.
- Each field kept from one time step to the next, and what the first step does
  differently.

[component](component.md) says what to do with both.

Faithful means numerically faithful, nothing else.

- Reproduce what changes the numbers: operation order (`* rdtime` where ICON
  multiplies by the inverse, not `/ dtime`), precision (float64 where ICON
  computes in double), the order of accumulations.
- Use the value ICON actually feeds in, not the textbook formula for the same
  quantity. Where ICON takes a value from another model (a land model's
  saturation humidity, say), so does the port.
- Beyond the section table, never reproduce Fortran's structure. Names (variables
  and options), loop order and module split follow ICON4Py, never the Fortran.

Namelist branches. Port the ones the run the port is for needs, as the user
picked them (question 3 in [SKILL.md](../SKILL.md)). The validation experiment
decides only what the data can check, and the difference goes to Coverage
below. Every other value is rejected in the config's
`__post_init__` with an error that names the option and the value. The enum
docstring lists the ICON values not ported. A branch can be added later when a
use case needs it.

Coverage. A ported branch that the validation experiment never takes is not
checked by any datatest. Find these before S1, while the experiment and the
serialized dates can still change:

- Run the reference ICON on the experiment, up to the last date to be
  serialized, in a separate gfortran CPU build with `-O0 --coverage`. It needs
  no savepoints, and its output is not used as reference data.
- First check that the entry routine ran on a non-empty domain, and that the
  scheme's fields are finite at the last date. If not, go back to question 2 in
  [SKILL.md](../SKILL.md).
- Run `gcov -b -c` on the scheme's files. `taken 0` marks a branch never taken,
  `#####` a line never run. Skip the branches the compiler adds, such as those
  on a `SUBROUTINE` line.
- Compare the routines that ran with the list the user agreed to (question 3).
  One that ran and is not on the list is missing from the scope.
- The counts cover the whole run, not only the serialized dates, so a branch
  that was taken can still be missing from the data
  ([serialization](serialization.md) checks that).

Such a branch is still ported. For each one, the user chooses at S1: other
dates, a longer run or another experiment that reaches it, or only `StencilTest`
inputs that do ([testing](testing.md)).

Readers and writers. For every field the sections share, list which routine
writes it and which read it. The savepoints, the section inputs and the outputs
that can be left out all follow from this list:

- Follow the calls down. A routine often fetches a field itself instead of
  getting it from its caller.
- Leave no routine out because of its name. One that looks like it only averages
  or copies can compute a result from the fields it reads.
- A field reaches a routine in several ways: an argument, a pointer, a macro, a
  module variable, a getter of another model. Find out which ones the scheme
  uses before searching for any.
- A field that is updated is also read. Decide from the code, not from an
  `INTENT` or a comment.
- If a script builds the list, say so, and check it by hand on one field for
  each of those ways, and on one that is updated.
- "Nobody reads it" needs proof. Search for the bare name in the scheme and in
  ICON, follow it through calls that rename it, and show the user the hits. A
  flux or a state variable without a reader is most likely a gap in the search.

Readers and writers. For every field the sections share, list which routine
writes it and which read it. The savepoints, the section inputs and the outputs
that can be left out all follow from this list:

- Follow the calls down. A routine can fetch a field itself instead of getting it
  from its caller.
- A field reaches a routine in several ways: an argument, a pointer, a macro, a
  module variable, a getter of another model. Find out which ones the scheme
  uses before searching for any.
- A field that is updated is also read. Decide from the code, not from an
  `INTENT` or a comment.
- If a script builds the list, say so, and check it by hand on one field for
  each of those ways, and on one that is updated.
- "Nobody reads it" needs proof. Search for the bare name in the scheme and in
  ICON, follow it through calls that rename it, and show the user the hits.

External inputs. List every input the component reads that is produced by a
component not being ported (surface fluxes, radiative heating, land values). For
each, the user chooses at S1 how it is provided:

- prescribed: serialized from ICON and read as an input field. Enough to
  validate, but the component cannot run past the serialized dates;
- port the producer as well (a larger scope);
- taken from an ICON4Py component that already produces it;
- an approximation, only if the user asks for it, and then named as such in the
  config and the docstring.

Never approximate without the user's choice.

Outputs without a consumer. List every output that only a component not being
ported reads (the albedo a surface scheme computes for radiation). For each, the
user chooses at S1: port it now, with the inputs it needs prescribed, or leave
it out and say so in the class docstring.

Reuse. For each section, list what ICON4Py already has: operators, constants,
metric and interpolation fields, solvers, zones (grep `model/common` and every
component). Search the open PRs and the remote branches for the Fortran routine
names too: part of the scheme may be ported already. Missing infrastructure (a
zone such as `min_rledge_int-3`, a constant) gets added, not worked around.

Stop S1. Before writing code, show the user and wait for approval:

- the section table, with where the savepoints go and what they hold;
- the component's inputs and outputs, for each external input the user's
  choice of source, and for each output without a consumer whether it is
  ported;
- the namelist branches to port, and the ported branches the experiment never
  takes, with the user's choice for each;
- what each section reuses from ICON4Py;
- the optional parts the user chose (questions 6 and 7 in
  [SKILL.md](../SKILL.md)).
