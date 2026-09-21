# JSBACH port — status & handoff

Branch `port_jsbach` (off `origin/main`). First vertical slice: soil-snow energy
(SSE). See `sse_port_spec.md` for the verified Fortran requirements and the
icon4py-knowledge design doc (`personal/jcanton/jsbach-port`) for the overall plan.

> **The oracle loop is closed for slice 1.** ICON has been built and run on Santis and
> the three soil kernels reproduce its savepoints to within 6.06e-16 relative on all
> five backends (bit-exact on none of them — measured, see *Validated against ICON*). Before starting slice 2, read *Oracle gaps*: the dataset is
> single-rank, excludes snow columns, and runs `jsbach_lite`, which constructs only
> about a third of JSBACH's processes.
>
> `SANTIS_BUILD_NOTES.md` in the icon-exclaim.porting working tree records how the
> build, the run and the synthetic land input were done. The dataset is produced by
> `scripts/python/run_serialization.py` (the standard campaign, not a bespoke script)
> from `exp.exclaim_planet_aesPhys_sb` on the ICON branch `serialize_jsbach_sse`.

## Done

Package `icon4py.model.land.jsbach` under a new `model/land/` tree (mirrors the
microphysics package; registered in tach + root workspace/pyproject).

Ported kernels (all GT4Py, TDD'd against numpy transcriptions of the Fortran
recurrences, passing on `embedded`, `gtfn_cpu`, `gtfn_gpu`, `dace_cpu` and `dace_gpu`):

| kernel                               | Fortran (`mo_sse_process.f90`) | notes                                                                                     |
| ------------------------------------ | ------------------------------ | ----------------------------------------------------------------------------------------- |
| `soil_temperature_back_substitution` | calc_soil_temperature :487-504 | forward KDim scan                                                                         |
| `soil_temperature_coefficients`      | calc_soil_temperature :704-743 | reverse scan; bottom division vs interior reciprocal forms kept distinct for bit-fidelity |
| `soil_ground_heat_flux`              | calc_soil_temperature :748-751 | per-level; caller restricts to ground level                                               |
| `snow_temperature_back_substitution` | calc_snow_temperature :796-838 | `itop` mask via per-column index compare in the scan                                      |

Together the three soil kernels are the complete **non-freezing** soil temperature
solve.

Tile aggregation (`stencils/aggregation.py`), the operator a parent tile's value
comes from -- `Aggregate_weighted_by_fract_2d/3d`, mo_jsb_tile_class.f90:879-1215:

    parent(j,k) = sum_i fract_i(j) * child_i(j,k) / sum_i fract_i(j)   where the sum > 0

with the parent left untouched where it is not. Written for two children, which is
what SSE's subtree has. The fractions are relative to the *grid box*, not to the
parent, so the denominator is the parent's own covered fraction rather than 1.

The assembled step (`soil_energy.py`): `SoilEnergyComponent` runs the three kernels
in the Fortran's order on each leaf tile and aggregates onto the parent, carrying
`t_soil_sl`, `t_soil_acoef` and `t_soil_bcoef` from step to step. The coefficients
are as prognostic as the temperature -- the back substitution of step n+1 consumes
what step n left -- which is the whole reason the solve is split across the step
boundary. Forcing (`t_srf` from SEB, the thermal properties from the static FAO
path) is taken as given; that seam is where the next processes attach.

Setup / wiring (host-side, `soil_thermal_properties.py`, plain-pytest unit tests):

- `soil_thermal_grid`: soil_depth_energy vertical geometry (dz, mids, bots, zd1)
  from the layer bottom depths (`soillev`), per mo_sse_config_class.f90:238-256.
- `fao_soil_thermal_properties`: per-cell vol_heat_cap / heat_cond from the FAO
  soil-type index (static FAO path, the bubble-validation config), broadcast to
  layers. The FAO lookup is a host-side gather (gather policy). The dynamic
  moisture path (calc_vol_heat_capacity / calc_thermal_conductivity) is the config
  default but is NOT used by the bubble validation, so it is not ported.

Convention: field/argument names follow the JSBACH source (e.g. `t_soil_sl`,
`t_soil_acoef`, `t_srf`), matching the dycore/muphys convention for
Fortran-validated ports; function names are descriptive; docstrings cross-reference
the Fortran `file:line`.

## Validated against ICON

`model/land/jsbach/tests/jsbach/integration_tests/test_sse_datatest.py` replays one
soil-energy step from ICON's savepoints — back substitution with the OLD coefficients,
forward elimination on the new temperatures, then the ground heat flux — and compares
against the exit state, on all five backends (`embedded`, `gtfn_cpu`, `gtfn_gpu`,
`dace_cpu`, `dace_gpu`).

**Scope of the claim — the comparison is restricted to land, snow-free columns.** The
land set comes from `sse_fract_land`, the land tile's grid-box fraction, serialized with
the geometry savepoint (6387 of 20480 columns); off-land cells hold whatever ICON left
in memory rather than a solve. Of those, 4083 are snow-free at 00:05 and 4189 at 00:10,
and every one matches.

On snow-covered columns the top boundary condition and the returned surface quantities are
snow/soil blends the ported kernels do not form, so the test masks them out
(`snow_depth_sl.max(axis=1) == 0`). `snow_temperature_back_substitution` therefore has
**no savepoint evidence behind it** — it is TDD'd against a numpy transcription only.
Likewise only the static FAO thermal-property path is validated; see *Oracle gaps*.

The dataset is `Experiments.EXCLAIM_PLANET_AES` at **version 1**, grid
`Grids.R02B04_GLOBAL_MPIM` (`icon_grid_0049_R02B04_G`), from `exp.exclaim_planet_aesPhys_sb`
on the ICON branch `serialize_jsbach_sse`. The experiment starts from a **real initial
condition** (`ltestcase = .FALSE.`, `initicon_nml` `init_mode = 2`, the IFS analysis
`ifs2icon_1979010100_0049_R02B04_G.nc`), which is why the dates are 1979-01-01 rather
than the 2008-09-01 of earlier versions.

### Why it is a separate experiment

`EXCLAIM_PLANET_AES` is deliberately *not* a new version of `EXCLAIM_APE_AES`. The
aqua-planet experiment is shared: the muphys datatest and the standalone-driver tests
read it. Growing it into a land experiment broke both -- the driver end-to-end test had
to be marked `xfail` when land arrived at v10, and the muphys datatest lost its
savepoints entirely when v11 moved the calendar to 1979. A shared reference should not
move under its other consumers. `EXCLAIM_APE_AES` is therefore back at **v7**, its last
land-free version, and the real-planet work lives here.

### Why it is no longer an idealized testcase

v10 used `nh_test_name = 'exclaim_aesPhys'` -- an aqua-planet initial condition with a
land fraction read from `bc_land_frac.nc` -- on synthetic land input. That combination
is not stable once the land input is real, and the reason is structural rather than a
bug: an aqua-planet has an analytic, topography-free atmosphere, while real land data
carries Earth's surface (roughness to 9.8 m against the synthetic 1.5, surface
temperatures 210-313 K against 241-302, lakes or glaciers on 4499 cells). Flat
atmosphere over mountainous surface produces an inconsistent momentum flux from the
first physics call: `vn` at the bottom model level went 35 -> 70 -> 2.7e3 -> 4.5e5 m/s
within one step, and halving the timestep only slowed the divergence (surface `vn`
climbing steadily through 87 m/s) rather than curing it -- which is worse, because the
campaign then "succeeds" and yields a blown-up reference.

The synthetic land worked only because it was bland by construction. That was luck, not
design.

With a real IC the run is clean: three steps, zero CFL warnings, `MAXABS vn = 94 m/s at
level 12` -- the January jet, at jet altitude, not at the surface.

`ltestcase = .FALSE.` also means `init_aes_phy_external` now runs, which is the code
path that properly reads `lsmask`, `glac` and `lake`. The hand-written `CASE` block in
`mo_aes_phy_init.f90` and the `mo_nh_testcases.f90` entries are no longer exercised by
this experiment; they are retained but are dead for it.

### Input data, and a trap worth remembering

Land input is the MPI-M published data, `0049/land/r0103` -- not synthetic, and not the
older revisions:

- **grid 0013 cannot be used.** Its last land revision (r0003, 2019) predates fields the
  current JSBACH requires: the run aborts on `residual_water not found`. Grid 0049 is the
  R02B04 that carries a current (r01xx) revision.
- **r0103 over r0101** because r0101 lacks `skin_conductivity`, which SEB reads behind a
  `Has_var` guard -- absent, it silently takes a fallback instead of the production path,
  and a silently-wrong oracle is worse than a crash. r0103 also derives soil depth from
  the extpar root depth rather than deprecated tuning, which sets the SSE vertical grid.
- **SST/sea-ice is required** whenever tmx or radiation is on
  (`mo_aes_phy_init.f90:719`, `dt_rad > 0 .OR. dt_vdf > 0`), with no `ltestcase` escape.
  Taken from `sst_and_seaice/r0100` -- **not** the `r0001` the AMIP reference experiments
  link, which is on a different mesh.

**Always check `uuidOfHGrid` on every input file against the grid before submitting.**
Two separate mistakes in this series -- 0013 land data, and the r0001 SST -- were files
of the right name and right cell count on the wrong mesh. The check takes seconds; each
miss cost a campaign.

Archive size was held down by gating the 11 per-substep dycore savepoints behind a new
`dycore_internals` namelist switch (default `.TRUE.`, off in this experiment) plus a
shorter serialization window: 362 -> 66 savepoints per rank. Reducing `ndyn_substeps`
was considered and rejected -- it rescales the diffusion coefficients and the divergence
damping, i.e. it changes the reference solution.

**The gate is not bit-exactness, and that is a finding rather than a compromise.**
Measured on the v1 dataset across all five backends, the worst relative deviation from
ICON is 6.06e-16 (~3 ulp) for `t_soil_acoef`, and it is *identical* on every one of
them; none is bit-exact (`gtfn_cpu` differs from ICON in 694 of 66830 `t_soil_sl`
values, `embedded` in 703). The one field where the backends part is `grnd_hflx` —
1.51e-12 on the three gtfn/dace CPU-and-gtfn-GPU backends, 3.34e-11 on `embedded`,
1.34e-10 on `dace_gpu` — because it cancels two O(300 K) terms down to O(1 W/m²), so a
single unfused `a + b*c` is amplified. In absolute terms all five agree (1.21e-12, and
1.42e-12 on `embedded`), which is why it is gated absolutely at 1e-11 while everything
else uses `rtol = 1e-14`. Those two numbers gate all five backends; the per-backend
`TOLERANCES` dict in the test records which ones were measured, and an unlisted
`--backend` spec falls back to a looser default. Full table and recipe:
`backend_tolerances.md`. See also `fma_contraction.md`, written up for @muellc; note its
correction of 2026-09-19, which withdraws the earlier claim that `gtfn_cpu` reproduces
ICON bit-for-bit.

## Snow coefficient build — resolved approach (no new GT4Py capability needed)

`calc_snow_abcoeff` (:866-1035) and the newly-formed-layer coefficient re-seeding
(:809-822) contain the only two **data-dependent gathers** in the snow path:

1. re-seed `t_snow_acoef/bcoef(ic, itop_old(ic))` (:817-818) — read a coefficient at
   a per-cell layer index;
2. `grnd_hflx(ic)` / `hcap_grnd(ic)` evaluated at `is = itop(ic)` (:1026-1028).

GT4Py has **no absolute field indexing** — only relative K-offsets (`field(Koff[1])`)
— so neither is expressible as a stencil access. (The `is>itop` / `is>=itop` masks are
NOT gathers, just per-level comparisons, and are already handled, e.g. in
`snow_temperature_back_substitution`.)

**Project decision (policy): handle every such per-cell gather host-side (option b),
always.** The granule/orchestration layer gathers with `array_ns` (backend-agnostic:
numpy on CPU, cupy on GPU — no host round-trip), producing a plain `CellField` the
stencils consume; stencils stay index-free. This is the port's anticorruption layer
against JSBACH's per-cell index idioms, has direct icon4py precedent
(`compute_diffusion_metrics.py:186` uses `array_ns.take_along_axis`), and generalises
to the many gathers still to come (HYDRO etc.). All physics *arithmetic* stays in
GT4Py; only data movement/selection is host-side, so bit-reproducibility is unaffected.

Applied to the two snow gathers:

- **(1) re-seed** `seed[ic] = t_snow_acoef[ic, itop_old[ic]]` via `array_ns.take_along_axis`
  → `CellField`, then a masked stencil fills layers `k in [itop, itop_old)`.
- **(2) grnd_hflx/hcap_grnd @itop**: a stencil computes the flux per level as a
  `CellKField`; the host selects the `itop` level with `array_ns.take_along_axis`.

Future migration: if/when GT4Py grows a native gather, replace these host ops with it
so the DSL is not left and re-entered — the seam is small and localised by design.

Geometry note: snow couples to the two uppermost soil layers over `nsnow+2` levels
(host-side `zmid`/`zd1` prep, as for soil). The v10 dataset does contain snow-covered
columns, but the datatest excludes them (see *Validated against ICON*), so the snow
path remains unvalidated against ICON.

⚠️ Verify once empirically before relying on this in a GPU hot path: that interleaving
a per-timestep `array_ns` gather with GT4Py programs does not force a stream sync /
block whole-granule graph capture. (icon4py's existing `array_ns` gathers are all
one-time setup, not per-step.)

## Not yet done (next steps)

1. ~~**SSE orchestration (granule)**~~ — **DONE.** `soil_energy.SoilEnergyComponent`
   assembles back-sub → coefficients → ground flux in the calc_soil_temperature
   order, carries the prognostic state across steps, and aggregates the leaves onto
   the parent. Validated end-to-end over consecutive savepoints on all five backends.
2. **Freeze/melt + thaw depth** (:507-687) — the bubble config sets `l_freeze=.TRUE.`
   but on warm desert it is likely a no-op (soil > tmelt); confirm against the oracle,
   then port if it fires. `l_supercool=.FALSE.`.
3. **Dynamic thermal properties** — `calc_vol_heat_capacity` /
   `calc_thermal_conductivity` (the `l_heat_cap_dyn`/`l_heat_cond_dyn` default path,
   moisture-coupled to HYDRO). Needed for non-bubble experiments; not on the bubble
   validation path.
4. ~~**Oracle (M1, long pole)**~~ — **DONE for slice 1**, see *Validated against ICON*
   and *Oracle gaps* below. It is deliberately built to grow: one experiment, one
   dataset version, savepoints added per slice.
   Historical note: instrumentation on the icon-nwp branch
   `serialize_jsbach_sse` (off `serialize_tmx_sfc`): `serialize_sse_entry/exit/geometry`
   in `mo_icon4py_verification.f90`, call sites in `update_land`, and the experiment
   `exp.aes_bubble_land_tmx_sse_ser` (`l_freeze=.FALSE.`, serialization on). See that
   branch's `JSBACH_SSE_VALIDATION.md`. Remaining: build + run ICON with the land pool
   data to emit the savepoints (Serialbox2 builds and ICON configures on this mac, but
   the run needs the land input files, so generation is on the ICON machine), then
   register the dataset in icon4py `definitions.py` and add the datatest that drives
   the three kernels against `sse-solve-exit`. Grid decision still open (below).
5. ~~**SEB**~~ — **the solve is done and validated** (v3 dataset, 2026-09-21).
   `stencils/surface_energy.py` ports the tmx path of `update_surface_temperature_tmx`
   / `surface_temp_implicit`, matching ICON to ~2 ulp on all five backends -- the
   closest agreement in this port so far, because SEB is pointwise where SSE
   accumulates down a column. The one-step SSE→SEB lag is now a *test*, not an
   inference from a comment (`test_ground_heat_flux_reaches_seb_one_step_late`).

   Still open on SEB, in rough order of size:

   - **The Asselin filter** (`update_asselin_land`, mo_seb_land.f90:1618). The port
     produces `t_unfilt`; `t_srf` is what the filter leaves, and SSE's boundary is
     `t_srf`. Small and self-contained, but it is the piece that closes SSE↔SEB.
   - **`update_surface_fluxes_land`** (:1693) -- `latent_hflx`/`sensible_hflx`, two
     of the seven seam fields. Serialized in v3 already, so it needs no dataset work.
   - **The lake tile.** SEB runs on `lake` too (`seb_lake.f90`), which SSE does not.
     Needed for the box-level aggregation, not for the land leaves.
   - **`niter_tmx > 0` and `l_skin_temp`.** Both off in this experiment; the ported
     solve is the single-pass, no-skin-layer path, and the module says so.

### The tile trap — read this before serializing any JSBACH variable

`jsbach_get_var(var, model_id, tile=...)` takes `tile` as an **optional** argument and
falls back to the **box tile** when it is omitted ("box tile if not given",
`mo_jsb_interface.f90`). The tile tree under `use_lakes = .TRUE.` is

```
box ─┬─ lake
     └─ land ─┬─ glac
              └─ veg      ← SSE runs ON_LEAFS_ here
```

so a box-tile read of a soil variable silently returns an aggregate that includes the
**lake** tile. All 19 SSE reads originally omitted `tile=`. The result looked like a
kernel bug: of the 4083 solved snow-free columns, the 1985 that disagreed were *exactly*
those with `fract_lake > 0`, none of the 2098 that agreed had lake, and the 724
glaciated columns agreed bit-for-bit. The deviation peaked at the top soil level (15 K,
a lake surface temperature) and decayed downward through the back substitution — a wrong
upper boundary, not a wrong recurrence. Adding `tile='land'` made all 4083 match.

This was invisible for as long as the dataset came from synthetic land, which had no
lakes. ICON's own code always passes the argument (`mo_aes_phy_init.f90` uses
`tile='land'` for `seb_t`, `tile='veg'` for roughness and albedo). **Pass `tile=`
explicitly on every `jsbach_get_var` call**; the default is never what a per-process
port wants.

## Oracle gaps (read before starting slice 2)

The oracle is one experiment (`exclaim_planet_aesPhys`) carrying one dataset version, and it is
meant to grow: each new slice adds savepoints to `mo_icon4py_verification.f90`, bumps
the version, and reuses the grid, the real MPI-M land input and the campaign unchanged.
What is *not* yet general:

| gap | effect | cost to close |
| --- | --- | --- |
| tests read `comm_size = 1` | no MPI/distributed tests | archives for 2 and 4 are generated; the tests do not read them yet |
| snow columns excluded | snow path unvalidated | needs the snow/soil blend ported, not new data |
| `l_freeze = .FALSE.` | freeze/melt + thaw depth unvalidated | namelist flip + new savepoints |
| `l_heat_cap/cond_dyn = .FALSE.` | moisture-coupled thermal properties unvalidated | coupled to HYDRO; flip once HYDRO is ported |
| `usecase = 'jsbach_lite'` | only ~8 of 25 processes ever run | see below — the structural one |
| `glac` and `veg` never share a column | the tile aggregation's *weighting* is never exercised against ICON | needs a dataset with mixed columns; the unit tests cover the blend meanwhile |

**The structural gap is the usecase.** `jsbach_lite` + tmx instantiates only
`A2L_, L2A_, SEB_, RAD_, HYDRO_, TURB_, SSE_, PHENO_` (+ `HD_` if active) —
`mo_jsb_model_usecases.f90:init_usecase_lite_tmx`. The other sixteen process
directories (carbon, assimilation, disturbance, natural/anthropogenic LCC, forest age,
the `q_*` QUINCY set) are never constructed, so no namelist or input file will make
them emit savepoints. Reaching them means `jsbach_pfts` or `quincy_13_pfts`, which
bring a different tile structure (PFTs below the vegetation tile), an `lctlib` table,
and substantially more boundary data than the 26 synthetic variables now generated.

That is a decision to take deliberately rather than by drift: growing the *same*
experiment through `lite → pfts → quincy` keeps one oracle, but each step changes the
tile tree and therefore the land input generator.

### What the leaf tiles turned out to look like

v2 serializes the SSE state and forcing on `glac` and `veg` as well as on `land`, so
the aggregation finally has an oracle. Measured on it, at 1979-01-01T05:58:00:

| | columns |
| --- | --- |
| `fract_land > 0` | 6387 |
| `fract_glac > 0` | 730 |
| `fract_veg > 0` | 5657 |
| **both > 0** | **0** |

`fract_glac + fract_veg == fract_land` exactly, and 730 + 5657 = 6387: the two
leaves *partition* the land tile in this dataset rather than sharing any column. Two
consequences worth having in writing.

**The aggregation's weighting is not validated against ICON.** With one leaf per
column the weighted mean has nothing to weigh. The datatest still earns its place --
it catches the multiply-then-divide round trip, which is not a no-op, and the
`fract_sum > 0` guard -- but the blend itself rests on the unit tests, whose
fractions are built to include mixed cells. Listed in *Oracle gaps* above.

**It also explains why validating on the `land` tile worked at all.** The single-step
datatest drives the kernels with land-tile fields and matches ICON to ~2 ulp, which
should be surprising: the back substitution is bilinear in the state, so the average
of the solves is not the solve of the averages. It works because on a partitioned
tile the land value *is* one leaf's value -- up to the one rounding that
`(f*v)/f != v` costs. Had a single column been mixed, that test would have been
comparing against a quantity the kernels cannot produce. The component test drives
the leaves directly and does not depend on this.

## Slice sizing (`jsbach_lite`, the reachable set)

Fortran line counts, whole process directory / `*_process.f90` core:

| process | dir | core | notes |
| --- | --- | --- | --- |
| SSE | 3 875 | 1 069 | slice 1 — partially done |
| TURB | 1 837 | — | small; feeds the tmx seam |
| PHENO | 3 158 | 999 | |
| SEB | 4 494 | — | surface energy balance |
| RAD | 5 286 | 1 761 | |
| HYDRO | 11 833 | 3 526 | largest; SSE's dynamic properties depend on it |
| A2L/L2A | 2 505 | — | coupling layer, not physics |
| HD | 2 229 | — | only if `active` |

## Running the tests

```bash
uv run --group test --frozen pytest model/land/jsbach/tests/ --backend embedded
uv run --group test --frozen pytest model/land/jsbach/tests/ --backend gtfn_cpu
uv run --group test --frozen pytest model/land/jsbach/tests/ --backend dace_cpu
# the GPU backends need a GPU node, e.g. under sbatch --gres=gpu:4:
uv run --group test --frozen pytest model/land/jsbach/tests/ --backend gtfn_gpu
uv run --group test --frozen pytest model/land/jsbach/tests/ --backend dace_gpu
```
