# JSBACH port

Record of what was decided for the port of the JSBACH land scheme to ICON4Py,
following the `porting` skill. Delete before anything that contains it is merged
into `main`.

## Rules for every session and agent

- Off limits: the branches `port_jsbach` and `serialize_jsbach_sse`, the folder
  `icon-exclaim.porting2`, the `icon4py-knowledge` repository, transcripts of
  earlier Claude sessions and the comments on PR 1588. The port starts from
  scratch and is used to evaluate the porting skill.
- Nothing is pushed for now.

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
   - Kept: 35 levels, 300 s, 3 steps.
3. Scope, see below.
4. Layout. Copy `tmx`. New package `jsbach` next to `surface` in
   `model/atmosphere/subgrid_scale_physics/`.
5. ICON runs. The agent builds and runs ICON on Santis, account `cwd01`.
6. ICON does not call the port.
7. No physics tests for now. Ask again at S1.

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

## Status

- Scoping, in progress. S1 not approved.
