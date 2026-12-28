# JSBACH port

Record of what was decided for the port of the JSBACH land scheme to ICON4Py,
following the `porting` skill. Delete before anything that contains it is merged
into `main`.

## Rules for every session and agent

- Off limits: the branches `port_jsbach` and `serialize_jsbach_sse`, the folder
  `icon-exclaim.porting2`, the `icon4py-knowledge` repository, transcripts of
  earlier Claude sessions and the comments on PR 1588. The port starts from
  scratch and is used to evaluate the porting skill.
- Allowed to read, but not to merge: `serialize_tmx_sfc` in icon-nwp and
  `tmx-surface` in ICON4Py, both from July.
- Own branches can be pulled and pushed in icon-nwp and ICON4Py, and
  `serialize_jsbach` in the jsbach repository. Never push to other branches, and
  ask before opening a PR or merge request. Show the diff and the text first.
  The draft PR of the shared code in `model/common` is approved.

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
   - Dates: 2020-01-01T00:00:00, 00:02:30, 00:05:00 and 00:07:30 for the first
     three steps, 2020-01-07T14:52:30, 14:55:00 and 14:57:30 for lake ice. The
     albedo is computed in the step at 14:52:30, not in the one at 14:55:00.
   - Input files: on scratch in `jsbach_port_v2/input`, with the script that
     makes them. They are not copied to `cws01` for now.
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
  surface fluxes the ICON4Py tmx needs. `LandSurfaceCoupling` is a thin module
  outside the JSBACH classes and comes as the last slice. Ask before starting
  it, the design of the tmx surface may exist by then.

Out, rejected at configuration time:

- PFTs, carbon, assimilation, land cover change, disturbance, QUINCY.
- River routing (HD). Runoff and drainage stay outputs.
- Ponds, organic soil, skin temperature, `niter_tmx > 0`, the other soil
  hydrology schemes.
- Standalone JSBACH, the interface without tmx, JSBACH restart.
- The ocean and sea ice part and the tile averages of the tmx surface. Their
  port is designed separately, later. The land goes on without waiting for it,
  but must be easy to fit to it. Until it exists, `test_driver` reads the ocean
  and sea ice tile fluxes from the archive, which limits runs to the dates of
  the archive.
- The residual lateral flow `wtr_latflow_res_srf`, the thaw depth fields and the
  pond fields. They are serialized, but have no effect in this configuration.
- Diagnostics that only their own section, averages, output or balance checks
  read. They are serialized for the tests, but are not outputs.

Out, S1 showed that nothing in the scope reads their results:

- The water and energy balance tasks, the temperature range check and the global
  means.
- The previous-day and pseudo-soil temperatures.

## Tests and savepoints

- The land is added to `test_driver` and `test_parallel_driver`. The 7-day case
  of `test_parallel_driver` needs the ocean and sea ice part first.
- The savepoints hold the fluxes and exchange coefficients per tile, the tile
  fractions and the aggregated values, so that one dataset serves both ports.
- `test_driver` also reads the surface radiation from the archive. The sun angle
  is not an input.
- The sections, fields and savepoints are in `S1.md`
  (`/capstor/scratch/cscs/jcanton/jsbach_port_v2`).
- The four `tmx-surface-*` savepoints cover all tiles and will belong to the tmx
  surface port. They are alone on the icon-nwp branch `serialize_tmx_surface`,
  off `icon4py_serialization_dates`, which is merged into `serialize_jsbach`.
- The hook between the JSBACH tasks is on the branch `serialize_jsbach` of the
  jsbach repository, the `jsbach-*` savepoints are on `serialize_jsbach` of
  icon-nwp.
- Branches that no date reaches get their inputs from StencilTests.
- ICON gets a list of serialization dates in `icon4py_verification_nml` that
  replaces the start and end window when it is set. It has its own branch,
  `icon4py_serialization_dates`, off `add_exp_ape_aes`, and is merged into
  `serialize_jsbach`. Merge request 2457 brings it into `add_exp_ape_aes`.
- ICON writes the dycore, diffusion and advection savepoints with the date at
  the end of the step, and the AES physics with the date at its start. A
  complete step needs both dates in the list.

## Exchange coefficients

One isolated module with a narrow interface that nothing else reaches into, in
one commit of its own, so that the final version can replace it.

- The solver is split as on the ICON4Py branch `tmx-surface`
  (`tmx/surface/stencils/compute_surface_exchange_coefficients.py`): a first
  guess and one iteration step that is called five times, to keep the gtfn
  compile small. Nothing else is taken from that branch. PR 1525 has the five
  iterations in one operator, which did not compile with gtfn in an hour.
- The interpolation factors for 2 m and 10 m are ported from
  `sfc_exchange_coefficients` in `mo_vdf_diag_smag.f90`. Neither the branch nor
  PR 1525 has them.
- The formulas are checked against the Fortran, and compared with PR 1525 where
  useful.

## Data

- Archives for 1, 2 and 4 ranks, about 40 GB each, in
  `/capstor/scratch/cscs/jcanton/jsbach_port_v2/archives`, which is the value
  for `ICON4PY_TEST_DATA_PATH`. They come from `55745a5f8` of icon-nwp
  (`serialize_jsbach`) and `83142a6` of jsbach. No tag yet.
- `gen_archives.py` in the same scratch folder makes them with
  `run_serialization.py`. It leaves the surface configuration empty, because
  `fortran_config_converter.py` only accepted tmx with a constant SST then.
- Checks: `check_ser.py`, `consist.py`, `ranks.py` and `branches_ser.py`, also
  there.
- Compare land fields only on owned cells with a tile fraction above 0. JSBACH
  does not compute the halo, and empty tiles hold missing values or old memory.
- On the first date the ocean fluxes and the 10 m wind of ocean and ice in
  `tmx-surface-entry` are missing values. ICON has not computed them yet.
- The first step has sensible heat fluxes down to -45000 W/m2 over land, because
  the soil of the initial state is up to 36 K warmer than the air. They are
  below 1000 W/m2 on January 7.
- No date adds a snow layer on top of old snow. This case gets a StencilTest,
  like the branches listed in `S1.md`.

## Shared code (S3, approved)

Added to `model/common`, in its own draft PR off `main`, before the component:

- `constants.py`: Stefan-Boltzmann constant, density of ice (917) and snow
  (300), heat conductivity of ice and snow, heat capacity of snow, default
  surface emissivity. `muphys` has its own ice density (916.7), which stays.
- `physics/thermodynamics/compute_pressure.py`: `_sat_pres_ice_on_cells`, the
  field operator for the existing `sat_pres_ice`.
- `utils/time_utils.py`: months and weights to interpolate monthly fields in
  time, a port of `calculate_time_interpolation_weights` in
  `mo_bcs_time_interpolation.f90`. All 7 dates are in the first half of January,
  so the unit test covers the second half of a month, the change of the year and
  February of a leap year, with values worked out from the Fortran formula.
- `math/operators.py`: weighted sum of two cell fields, for the tile averages.
- `quantities.py`: the land fields below.

Reused as they are: the tridiagonal solver (same algorithm as
`tdma_solver_vec`), `_accumulate_from_top`, `_sat_pres_water_on_cells`,
`_specific_humidity_on_cells`.

Soil and snow levels (5 each) use `KDim` with their own vertical size, no new
dimension. A new one would need copies of the solver and the vertical operators.

Outside `model/common`: `fortran_config_converter.py` returns no surface
configuration when `ltestcase` is off. With that the driver still refuses to run
tmx (`driver_utils.py`, "tmx needs the surface fluxes"), and that is right. The
experiment can't run in the driver tests until the surface is connected.

### Land fields in `quantities.py`

Only the averages over the land tiles that another component reads. The reader
is the ICON routine. In ICON4Py all of them go through `LandSurfaceCoupling`.

New:

| Tag                                         | JSBACH            | Unit | Read by                                                                                                                                                         |
| ------------------------------------------- | ----------------- | ---- | --------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `RadiativeSurfaceTemperatureOnCell`         | `t_rad4**0.25`    | K    | tmx surface: 4th power in the average over the surface types, which is the surface temperature of the radiation (`mo_interface_aes_rad.f90`)                    |
| `EffectiveSurfaceTemperatureOnCell`         | `t_eff4**0.25`    | K    | tmx surface: net and upward longwave radiation (`compute_lw_rad_net`)                                                                                           |
| `SurfaceSaturationSpecificHumidityOnCell`   | `qsat_star`       | 1    | tmx surface: air density at the surface and surface virtual potential temperature of the next step (`compute_sfc_density`, `compute_sfc_potential_temperature`) |
| `VisibleSurfaceAlbedoOnCell`                | `alb_vis`         | 1    | tmx surface: net shortwave radiation. Radiation: direct and diffuse albedo                                                                                      |
| `NearInfraredSurfaceAlbedoOnCell`           | `alb_nir`         | 1    | As the visible albedo                                                                                                                                           |
| `SurfaceDragCoefficientForMomentumOnCell`   | `km`              | 1    | tmx surface: wind stress (`compute_sfc_fluxes`). tmx: lowest level of its `km`                                                                                  |
| `SurfaceDragCoefficientForHeatOnCell`       | `kh`              | 1    | tmx: lowest level of its `kh` (`Update_diagnostics` in `mo_vdf.f90`)                                                                                            |
| `HeatInterpolationFactorTo2mOnCell`         | `interp_fac_2m`   | 1    | tmx surface: 2 m temperature                                                                                                                                    |
| `SurfaceTemperatureInterpolationTermOnCell` | `interp_fac_tsfc` | K    | tmx surface: 2 m temperature. It is the average of the factor times the surface temperature over the tiles, so it can't be computed from the two averages       |
| `MomentumInterpolationFactorTo10mOnCell`    | `interp_fac_10m`  | 1    | tmx surface: 10 m wind, which the land reads in the next step                                                                                                   |
| `SurfaceRoughnessLengthForMomentumOnCell`   | `rough_m`         | m    | tmx surface: first 10 m wind of a cold start (`compute_sfc_exchange_coefficients`)                                                                              |

Already there: `SurfaceTemperatureOnCell` (`t`), `EvapotranspirationOnCell`
(`evapotrans`), `LatentHeatFluxOnCell` (`latent_hflx`), `SensibleHeatFluxOnCell`
(`sensible_hflx`) and `SnowCanopyMeltHeatOnCell` (`q_snocpymlt`).

Not added:

- `rough_h`. ICON only averages it over the surface types for output.
- Runoff and drainage. Only the river routing reads them, which is out.
- The fields JSBACH keeps from step to step. Only JSBACH reads them.

## Design of the sections

- One class per section with an entry `run`, or `run_lake`, `run_glacier` and
  `run_vegetation` where the tiles differ. The three tiles are separate states,
  a section never loops over tiles. The vegetation tile holds everything ICON
  has on `veg`, the box tile is only the average.
- A section reads the kept `state` and writes a separate `new_state`, or an
  output class of its own (`jsbach_states.py`). No input is overwritten.
- Each kept state field has one meaning over the whole step. Soil and snow
  levels use `KDim` with 5 layers, the monthly climatology 14 months.
- Fields that the archive shows to be constant or duplicates are not in the
  states (all 8 steps, all cells with the tile):
  - The Richtmyer-Morton coefficients of the lowest level. With tmx `t_acoef`
    and `q_acoef` are 0, `q_bcoef` is `q_air` and `t_bcoef` is `cvd * t_air`.
  - `t_unfilt`, which is `t` at the start of the step.
  - The `_lnd` albedos of land tiles, and the second band on lakes.
  - On glaciers the snow fractions, heat capacity, heat conductivity and
    `le_pc_remain`. `fact_q_air`, `fact_qsat_srf` and `fract_snow_soil` have
    other values at the start of the cold start step, so they are kept.
  - On lakes `forc_hflx`, `hflx_melt*`, `infilt`, `drainage` and `q_snocpymlt`.
  - On vegetation `runoff_horton`, `wtr_latflow` and the ponds, all 0.
- `JsbachConfig` rejects every option that is not ported. The options whose ICON
  default is not ported have no default. The converter also rejects the options
  ICON4Py does not have, with their only ported value in a table.
- JSBACH does not write its complete namelists, so the converter reads the
  experiment's `_lnd` namelist and has the missing ICON defaults in a table.

## Sections

All sections are ported and merged. Every difference comes from rounding.

| Section                                 | Largest difference to ICON              |
| --------------------------------------- | --------------------------------------- |
| Surface radiation                       | 3.4e-13 W/m^2                           |
| Exchange coefficients and surface layer | 2e-12 relative                          |
| Phenology, albedo and tile average      | Rounding                                |
| Wet fractions and surface hydrology     | Rounding                                |
| Land and lake energy balance            | 1.9e-11 K, 6.9e-7 J/m^2 of melting heat |
| Evaporation and heat fluxes             | 2.2e-11 W/m^2                           |
| Canopy                                  | 3.3e-16 in the humidity factors         |
| Soil energy                             | Rounding                                |
| Soil properties and soil hydrology      | 1.1e-15 m of water                      |

One agent ports one large section or a group of small ones, which differs from
the skill's one agent per section. The first two sections were ported by the
orchestrator, as an example for the others.

## Status

- S1 approved, with additions that are in `S1.md` and here.
- S2 done: ICON is instrumented, the data is generated and checked.
- S3 approved, with the test of the month weights and the list of land fields as
  additions. The agent opens the `model/common` PR itself, as a draft.
- Open: pushing `83142a6` to the jsbach repository was refused, the account has
  no push rights there. A patch is in `jsbach_patch` in the scratch folder. The
  tag of the data waits for it.
- The experiment cannot run in the driver until the surface is connected.
- `LandSurface` runs the sections of the three tiles in the order of ICON's
  tasks and averages them. The caller holds the kept fields. The test runs
  single steps, and all steps of each group of dates in a row from our own
  results.
- `initial_state.py` computes the parameters and the initial state from the
  external parameters and the IFS analysis. It works on arrays, like the other
  initial fields. Reading the files is not part of it.
- The steps in a row are skipped on embedded, where five steps take more than 30
  minutes. The single steps run on both backends, and on 2 and 4 ranks with gtfn.
- An independent review of the six sections that the orchestrator ported found
  no wrong formula. It found that `max_ini_rough_m` was dropped without an error
  (now an option), and that the tests of the exchange coefficients never had a
  moisture flux or reached the limits of the scales (now they do).
- Water conservation of the vegetation tile is a test. It counts what ICON drops
  or creates: 75 % of slightly negative rain, and the evapotranspiration that a
  dry soil column can't supply. The transport residual is not counted, it is
  already in the drainage or in the soil water. Glaciers are left out, because
  the melt of the glacier ice is not in `runoff`.
- Next: the typed component. Its input needs the density of the air at the
  surface, the wind relative to the surface, the 10 m wind of the step before,
  rain and snow, and the surface radiation. The first three come from the tmx
  surface, so the component is designed together with `LandSurfaceCoupling`.
- Rain and snow need PR 1560, which is open.
- Next stop: `LandSurfaceCoupling`, or the review of the overview PR (S4).
