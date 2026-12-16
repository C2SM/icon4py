---
name: icon-integration
description: Use when a component ported to ICON4Py is to be called from ICON Fortran, or when checking such a component inside ICON runs.
---

# Calling a ported component from ICON

Optional, and not part of a port (question 6 of the
[porting](../porting/SKILL.md) skill). The component stays as it was ported.
This skill adds the call from ICON, and two checks inside ICON runs.

ICON built with `--enable-icon4py` has three modes, set by `icon4py_mode` in
`run_nml`:

- 0, OFF: ICON runs the Fortran.
- 1, SUBSTITUTE: ICON runs the ICON4Py component in place of the Fortran.
- 2, VERIFY: ICON runs both on the same inputs, prints a comparison to the log,
  and continues with the Fortran result.

The checks continue the two levels of datatests in
[testing](../porting/references/testing.md) (L1, stencils, and L2, sections and
component):

- L3: an ICON run in VERIFY mode. Every call starts from the Fortran state, so
  errors cannot compound.
- L4: an ICON run in SUBSTITUTE mode, checked with `probtest`. Errors compound,
  so it shows whether they grow.

## The interface

- One entry point per ICON call it replaces. The whole configuration is passed
  at construction, so GT4Py compiles against known values. A size set by a
  namelist switch (the number of tracers) is fixed for a run: pass it at
  construction too.
- ICON passes `nproma` blocks whose computed range is `ivstart:ivend`. Bind the
  programs to that range, not to the whole allocation, or they write into the
  padding and no unit test notices.

## The Fortran side

In the shape an upstream merge accepts:

- Put most of the code in a new module and keep the change to the caller to the
  swap:

  ```fortran
  #ifndef __USE_ICON4PY
        CALL the_fortran_scheme( ... )
  #else
        CALL icon4py_the_scheme( ... )
  #endif
  ```

- The new module selects the mode and has one routine each for SUBSTITUTE and
  VERIFY. The caller never learns that modes exist.

- No circular `USE`: the new module cannot call back into its caller. It uses
  the scheme modules directly, so it can run the Fortran itself in OFF and
  VERIFY modes.

- Add a namelist logical that switches this component alone. `icon4py_mode` is
  global, and L4 needs the component off while the others stay on.

- Timers at the call site, outside the preprocessor block. A timer inside the
  scheme never fires when the scheme is substituted. Move it and document that
  its meaning changed, rather than adding a parallel `icon4py_*` timer.

- If ICON's kernels around the call are asynchronous, synchronise right before
  and after the call.

Calling the component is not enough, its fields have to be verified as well.
Without this, VERIFY mode prints nothing about the component. In the VERIFY
routine, as `icon4py_diffusion_verify` in `mo_icon4py_interfaces.f90` does:

1. Copy every field the component writes, before anything runs.
2. Run the Fortran on ICON's fields and the component on the copies.
3. Call `print_verify_header('domain')`, then `verify_field_wp`
   (`mo_nh_verify_utils.f90`) once for every field the component writes, over
   the computed range, then `print_verify_footer()`.
4. Do the same with `print_verify_header('padding')`, from the end of the
   computed range plus one to `nproma`.

Use the default tolerances of `verify_field_wp`, and leave the calls of the
other components as they are.

## L3: VERIFY mode

1. Compile ICON and run it in VERIFY mode, on the experiment that was used for
   serialization. Extend the run to at least 100 steps, and until the scheme is
   active (clouds have formed for microphysics, for example).
2. Read the verification tables that `verify_field_wp` prints to the log file.
   Check that the component's tables are there, with every field it writes.
3. Search the whole log for `No` in the `is_close` column. The run does not stop
   on one. In the `padding` table, it suggests a write outside the computed
   range.
4. Report the field, the first step, `percent` and `max_rel_err`, and find the
   cause.

## L4: SUBSTITUTE mode and `probtest`

Some growth is expected, since round-off alone grows. `probtest` tells it from a
defect: it compares the run with the spread of an ensemble of perturbed runs.
Use one binary and one experiment, and change only the component's switch. The
other ICON4Py components stay as they are, so a drift comes from this one.

1. Component off: one reference run, plus an ensemble with perturbed initial
   conditions (start with 10 members). `probtest` turns their spread into a
   tolerance per variable and time. The experiment needs `pinit_seed` and
   `pinit_amplitude` in `initicon_nml` for this.
2. Component on: one run, checked by `probtest` against that reference.

If a variable leaves its tolerance, stop and tell the user which one and from
which time. Never raise the tolerance factor to pass.

## Measuring with ICON's timers

Set up the runs:

- Compare one binary with several namelists, with OFF mode as the control, not
  two builds.
- Read the generated namelist in the job's directory before trusting a run. A
  submission path that drops environment variables gives a run without your
  settings, and it looks fine.
- On GPU, set `timers_device_sync = .TRUE.` in `run_nml`
  ([icon/icon#9567](https://gitlab.dkrz.de/icon/icon/-/work_items/9567)), or the
  component's timer is not reported: only the timers that always wait for the
  device are (`total`, `integrate_nh` and its direct parts). It costs about 1%.
  ICON versions before that switch need `timers_level = 11` or more.

Read the timers:

- `# calls` in ICON's timer table is summed over ranks. Divide by the number of
  ranks, or use `total avg / t_avg`.
- Compare equal repeats and equal rank counts. Exclude the first time step and
  report it separately (compilation, lazy initialisation).
- Before optimising, find what bounds the time: kernels, launch gaps or the
  host, and whether the kernels are near the memory bandwidth.
