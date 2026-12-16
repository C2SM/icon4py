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

Faithful means numerically faithful, nothing else.

- Reproduce what changes the numbers: operation order (`* rdtime` where ICON
  multiplies by the inverse, not `/ dtime`), precision (float64 where ICON
  computes in double), the order of accumulations.
- Use the value ICON actually feeds in, not the textbook formula for the same
  quantity. Where ICON takes a value from another model (a land model's
  saturation humidity, say), so does the port.
- Beyond the section table, never reproduce Fortran's structure. Names (variables
  and options), loop order and module split follow ICON4Py, never the Fortran.

Namelist branches. Port the ones the user picked (question 3 in
[SKILL.md](../SKILL.md)). Every other value is rejected in the config's
`__post_init__` with an error that names the option and the value. The enum
docstring lists the ICON values not ported. A branch can be added later when a
use case needs it.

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

Reuse. For each section, list what ICON4Py already has: operators, constants,
metric and interpolation fields, solvers, zones (grep `model/common`, dycore,
diffusion). Missing infrastructure (a zone such as `min_rledge_int-3`, a
constant) gets added, not worked around.

Stop S1. Before writing code, show the user and wait for approval:

- the section table, with where the savepoints go and what they hold;
- the component's inputs and outputs, and for each external input the user's
  choice of source;
- the namelist branches to port;
- what each section reuses from ICON4Py;
- the optional parts the user chose (questions 6 and 7 in
  [SKILL.md](../SKILL.md)).
