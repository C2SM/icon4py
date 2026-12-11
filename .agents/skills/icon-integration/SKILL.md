---
name: icon-integration
description: Use when a component ported to ICON4Py is to be called from ICON Fortran, or when checking such a component inside ICON runs.
---

# Calling a ported component from ICON

Optional, and not part of a port (question 6 of the
[porting](../porting/SKILL.md) skill). The port is the same. What changes is the
agreement the datatests ask for, the interface, and two more levels of checks
inside ICON.

Bit-exact gate. Here the datatests agree bit for bit with ICON, with FMA
contraction off on both sides:

- ICON: build the component's Fortran files with `-Kieee -Mnofma -gpu=nofma`. If
  the build passes `ICON_FCFLAGS` to every compile, delete those objects and
  rebuild with the variable set. `make` goes by timestamps: setting the variable
  alone rebuilds nothing, and a later `make` without it recompiles them with FMA
  again.
- ICON4Py: `CXXFLAGS=-ffp-contract=off` and `NVCC_APPEND_FLAGS=--fmad=false`, as
  `.cscs-ci/base.yml` sets them for the MPI bitwise tests.
- These flags are for testing only. Production builds contract, so ICON with the
  component does not agree bit for bit with ICON without it. Decide per
  component what agreement level 4 asks for.

The interface:

- One entry point per ICON call it replaces. The whole configuration is passed
  at construction, so GT4Py compiles against known values. A size set by a
  namelist switch (the number of tracers) is fixed for a run: pass it at
  construction too.
- ICON passes `nproma` blocks whose computed range is `ivstart:ivend`. Bind the
  programs to that range, not to the whole allocation, or the padding differs
  and no unit test notices.

The Fortran side, in the shape an upstream merge accepts:

- Put most of the code in a new module and keep the change to the caller to the
  swap:

  ```fortran
  #ifndef __USE_ICON4PY
        CALL the_fortran_scheme( ... )
  #else
        CALL icon4py_the_scheme( ... )
  #endif
  ```

- The new module holds the OFF, SUBSTITUTE and VERIFY dispatch, the snapshots
  taken before the call, the Fortran fallback and the comparison. The caller
  never learns that modes exist.

- No circular `USE`: the new module cannot call back into its caller. It uses
  the scheme modules directly, so it can run the Fortran itself in OFF and
  VERIFY modes.

- One global mode (`icon4py_mode`: off, substitute, verify) and one logical per
  component, so a drift at level 4 can be attributed to one component.

- Timers at the call site, outside the preprocessor block. A timer inside the
  scheme never fires when the scheme is substituted. Move it and document that
  its meaning changed, rather than adding a parallel `icon4py_*` timer.

- If ICON's kernels around the call are asynchronous, synchronise right before
  and after the call.

Levels 3 and 4, after the datatests:

- Level 3, VERIFY mode: ICON runs both implementations every step, compares them
  and continues with the Fortran. Each step is checked on its own, so errors
  cannot compound, and nothing that appears only after many steps shows.
- Level 4, SUBSTITUTE mode and `probtest`: ICON runs with the component in place
  of the Fortran. Errors compound, and the question is whether they grow. Its
  criterion is not the datatest gate, since the production build contracts.

Measuring with ICON's timers:

- GPU timers wait for the device only with `timers_device_sync = .TRUE.` in
  `run_nml` ([icon/icon#9567](https://gitlab.dkrz.de/icon/icon/-/work_items/9567)).
  Without it, a GPU run reports only the timers that always wait (`total`,
  `integrate_nh` and its direct parts), not the component's. ICON versions
  before that switch need `timers_level = 11` or more. The synchronisation
  costs about 1%.
- `# calls` in ICON's timer table is summed over ranks. Divide by the number of
  ranks, or use `total avg / t_avg`.
- Read the generated namelist in the job's directory before trusting a run. A
  submission path that drops environment variables gives a run without your
  settings, and it looks fine.
- Compare one binary with several namelists, the OFF mode as the control, not
  two builds.
- Compare equal repeats and equal rank counts. Exclude the first time step and
  report it separately (compilation, lazy initialisation).
- Before optimising, find what bounds the time: kernels, launch gaps or the
  host, and whether the kernels are near the memory bandwidth.
