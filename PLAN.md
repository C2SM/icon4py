# JSBACH port

Record of what was decided for the port of the JSBACH land scheme to ICON4Py,
following the `porting` skill. Delete before anything that contains it is merged
into `main`.

## Rules for every session and agent

- Off limits: the branches `port_jsbach` and `serialize_jsbach_sse`, the folder
  `icon-exclaim.porting2`, the `icon4py-knowledge` repository, transcripts of
  earlier Claude sessions and the comments on PR 1588. The port starts from
  scratch and is used to evaluate the porting skill.
- Own branches can be pulled and pushed in icon-nwp and ICON4Py. Never push to
  other branches, and ask before opening a PR or merge request. Show the diff
  and the text first.

## Answers

1. Entry routine and reference. `interface_tmx` in
   `externals/jsbach/src/interfaces/mo_jsb_interface.f90`. ICON is icon-nwp at
   `25c0829e8` (branch `serialize_jsbach`, off `add_exp_ape_aes`), JSBACH is at
   `c7057d60`.
2. Purpose and experiment. The port is for a prescribed SST, uncoupled setup in
   ICON4Py that starts from a realistic initial state, with dycore, turbulence,
   radiation, microphysics and real land. `jsbach_lite` is enough for it. The
   shared experiment `exclaim_ape_aesPhys_sb` is extended and renamed to
   `exclaim_uncoupled_aesPhys_sb` (`EXCLAIM_UNCOUPLED_AES` in ICON4Py). There is
   no separate AMIP experiment, and only options that ICON4Py supports are used.
   - Initial state and land: IFS state of 2020-01-01, topography, grid 0049 (a
     second R02B04 grid in ICON4Py) and land set `r0101`. The land files of grid
     0013 lack `residual_water`.
   - Surface: `isrfc_type = 0` for all tiles, no Fortran change. SST and the sea
     ice fraction stay at their initial values (`lamip = .FALSE.`).
   - Radiation: on for the surface fluxes, every second step, with `fc_rht = 0`
     so that it does not heat the air until radiation is ported.
   - No clipping of negative tracers and no cloud top limit, ICON4Py has
     neither.
   - Kept: 35 levels. The time step is 150 s, because with 300 s rain got
     trapped. Radiation runs every 300 s, so that steps with and without an
     albedo update are covered.
   - Dates: the first three steps (2020-01-01T00:00:00, 00:02:30 and 00:05:00)
     and the step that starts at 2020-01-07T14:55:00, which has lake ice.
3. Scope, see below.
4. Layout. Copy `tmx`. New package `jsbach` next to `surface` in
   `model/atmosphere/subgrid_scale_physics/`.
5. ICON runs. The agent builds and runs ICON on Santis, account `cwd01`.
6. ICON does not call the port.
7. Physics tests: water conservation, yes. Energy conservation only if the test
   counts the heat stored in soil, snow and lakes.

## Scope

In:

- The tasks of radiation, phenology, turbulence, hydrology, surface energy
  balance and soil and snow energy that the run calls, except the two
  conditional items below.
- The tiles box, lake, land, glacier and vegetation, with the aggregation.
- Lake ice, dynamic snow layers, freezing and supercooled water, dynamic heat
  capacity and conductivity, soil texture.
- Van Genuchten soil hydraulics, upstream means, the ARNO scheme
  (`semi_distributed`), climatological phenology, simple vegetation albedo.
- The extra land call with a time step of 1 s that tmx makes on a cold start.
- Initialization from the land and IFS files, as the last slice. The sections
  are validated from savepoints before that.
- The land part of the tmx surface: what turns the outputs of JSBACH into the
  surface fluxes the ICON4Py tmx needs.

Out, rejected at configuration time:

- PFTs, carbon, assimilation, land cover change, disturbance, QUINCY.
- River routing (HD). Runoff and drainage stay outputs.
- Ponds, organic soil, skin temperature, `niter_tmx > 0`, the other soil
  hydrology schemes.
- Standalone JSBACH, the interface without tmx, JSBACH restart.
- The ocean and sea ice part of the tmx surface. It is a separate port that
  starts from PR 1525. Until it exists, `test_driver` reads the ocean and sea
  ice tile fluxes from the archive, which limits runs to the dates of the
  archive.

Out on condition that nothing else reads their results (to be proven before S1):

- The water and energy balance tasks, the temperature range check and the global
  means.
- The previous-day and pseudo-soil temperatures.

## Tests and savepoints

- The land is added to `test_driver` and `test_parallel_driver`. The 7-day case
  of `test_parallel_driver` needs the ocean and sea ice part first.
- The savepoints hold the fluxes and exchange coefficients per tile, the tile
  fractions and the aggregated values, so that one dataset serves both ports.
- `test_driver` also reads the surface radiation and the sun angle from the
  archive.
- Branches that no date reaches get their inputs from StencilTests.
- ICON gets a list of serialization dates in `icon4py_verification_nml` that
  replaces the start and end window when it is set. It has its own branch,
  `icon4py_serialization_dates`, off `add_exp_ape_aes`, and is merged into
  `serialize_jsbach`.
- ICON writes the dycore, diffusion and advection savepoints with the date at
  the end of the step, and the AES physics with the date at its start. A
  complete step needs both dates in the list.

## Exchange coefficients

Taken from PR 1525, without merging its branch (it may be closed and
superseded). Only the code the land needs, in one commit of its own, in one
module with a narrow interface that nothing else reaches into, so that the final
version can replace it. A review found that the Louis program of PR 1525 does
not compile with gtfn in an hour, probably because five iterations are inlined
in one operator. Test early whether splitting it into smaller programs helps.

## Status

- S1 shown, not approved. The sections are accepted, corrections to the
  savepoints are requested.
