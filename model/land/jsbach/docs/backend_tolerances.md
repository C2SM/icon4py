# SSE datatest: measured deviation from ICON, per backend

`test_sse_datatest.py` gates the ported soil-energy kernels against ICON's savepoints.
The tolerances it uses are measured, not guessed; this is the measurement they come from
and the recipe for retaking it.

## What was measured

Dataset `exclaim_planet_aesPhys` v1, ICON `icon-2026.04-dwd-1.0-34-ga8eb30287f`, the
three savepoints at 1979-01-01T05:58:00 / 05:58:40 / 05:59:20, on the land snow-free
columns the test compares. Taken 2026-09-19 on Santis (GH200 nodes for the GPU
backends). Each cell is the worst value over all three dates. Re-taken unchanged on
v2; the section below adds the component and aggregation tests.

Relative deviation, `|ported - ICON| / |ICON|`:

| field          | embedded | gtfn_cpu | gtfn_gpu | dace_cpu | dace_gpu |
| -------------- | -------- | -------- | -------- | -------- | -------- |
| `t_soil_sl`    | 4.08e-16 | 4.08e-16 | 4.08e-16 | 4.08e-16 | 4.08e-16 |
| `t_soil_acoef` | 6.06e-16 | 6.06e-16 | 6.06e-16 | 6.06e-16 | 6.06e-16 |
| `t_soil_bcoef` | 3.66e-16 | 3.66e-16 | 3.66e-16 | 3.66e-16 | 3.66e-16 |
| `hcap_grnd`    | 2.31e-16 | 1.98e-16 | 2.31e-16 | 1.98e-16 | 1.98e-16 |
| `grnd_hflx`    | 3.34e-11 | 1.51e-12 | 1.51e-12 | 1.51e-12 | 1.34e-10 |

Absolute deviation:

| field          | embedded | gtfn_cpu | gtfn_gpu | dace_cpu | dace_gpu |
| -------------- | -------- | -------- | -------- | -------- | -------- |
| `t_soil_sl`    | 1.14e-13 | 1.14e-13 | 1.14e-13 | 1.14e-13 | 1.14e-13 |
| `t_soil_acoef` | 1.71e-13 | 1.71e-13 | 1.71e-13 | 1.71e-13 | 1.71e-13 |
| `t_soil_bcoef` | 2.17e-19 | 2.17e-19 | 2.17e-19 | 2.17e-19 | 2.17e-19 |
| `hcap_grnd`    | 2.91e-11 | 2.91e-11 | 2.91e-11 | 2.91e-11 | 2.91e-11 |
| `grnd_hflx`    | 1.42e-12 | 1.21e-12 | 1.21e-12 | 1.21e-12 | 1.21e-12 |

The vertical geometry (`soil_dz`, `soil_mids`, `soil_bots`, `soil_zd1`) is bit-exact on
every backend: it is built on the host from the same `soillev` array ICON used.

## The assembled step and the aggregation (M3, added 2026-09-21)

Re-measured on v2, which carries the state and forcing on the two leaf tiles, over
`test_sse_component_datatest.py` as well.

**The tile aggregation is bit-exact against ICON on all five backends** -- max
absolute deviation exactly 0.0 for every aggregated field. It is the first thing in
this port that is. It is also not an accident of the operator being trivial: with one
leaf per column (see *What the leaf tiles turned out to look like* in STATUS.md) the
Fortran still takes its multiply-then-divide path, and `(f*v)/f != v` in general, so
reproducing it exactly means reproducing that rounding too.

**The multi-step component is bit-exact on `gtfn_cpu` and `dace_cpu`**, and within
1 ulp elsewhere, across two chained steps on the leaf tiles:

| | embedded | gtfn_cpu | gtfn_gpu | dace_cpu | dace_gpu |
| --- | --- | --- | --- | --- | --- |
| max abs, all component fields | 1.46e-11 | **0.0** | 1.46e-11 | **0.0** | 1.80e-12 |
| max rel, excluding `grnd_hflx` | 3.76e-16 | **0.0** | 0.0 | **0.0** | 6.08e-16 |

The contrast with the single-step land-tile numbers above is the point: driving the
leaves directly removes the extra rounding the land tile's aggregation introduces, so
three of the five backends reproduce ICON's soil energy step exactly, twice in a row.

Error growth over the two steps is linear, not compounding -- on `embedded`,
`t_soil_sl` goes 1.90e-16 at step 1 to 3.76e-16 at step 2. Two steps is not many, but
it is enough to rule out the failure mode the test was built for.

**The gates did not move.** The worst relative deviation on an rtol-gated field is
still 6.08e-16 and `rtol=1e-14` still has ~16x headroom. The worst absolute
`grnd_hflx` deviation rose from 1.42e-12 to 1.80e-12 (`dace_gpu`), so `atol=1e-11`
now has ~5.6x headroom rather than ~7x. Still a tight gate; worth re-checking rather
than relaxing if it tightens further.

## What the numbers say

**No backend is bit-exact against ICON**, and the differences between the backends are
smaller than the difference between any of them and ICON. On four of the five fields the
relative deviation is identical to the last digit across all five backends -- the
deviation is the Fortran-vs-GT4Py expression ordering, not the code generator. A blanket
`rtol=1e-14` therefore gates all five with ~16x headroom.

`grnd_hflx` is the exception, and only in *relative* terms: it is a difference of two
O(300 K) terms scaled to O(1 W/m^2), and the cancellation lifts a last-bit difference
into a relative one up to 1.34e-10 on dace_gpu -- 90x the gtfn figure. But the
*absolute* deviation is 1.21e-12 on four backends and 1.42e-12 on the fifth. That spread
is nothing; the relative spread is an artefact of dividing by values near zero. Gating
this one field absolutely at 1e-11 is what lets a single honest number cover all five,
and on an O(1) field it is still a tight gate.

So `TOLERANCES` in the test has the same pair of numbers for every backend. It is a dict
rather than two constants because it records *which* backends the numbers were taken on:
a `--backend` spec that is not in it gets the deliberately looser
`UNMEASURED_TOLERANCES`, and a backend that ever does diverge gets its own row instead of
everyone else's gate being loosened.

## Retaking the measurement

`ICON4PY_DALLCLOSE_PRINT_INSTEAD_OF_FAIL=true` turns every `assert_dallclose` into a
print of the max abs/rel difference, so one run reports every field at every date instead
of stopping at the first that would fail. Run sequentially (`-n0 -s`): the prints carry
their test id but are otherwise unordered.

```bash
ICON4PY_DALLCLOSE_PRINT_INSTEAD_OF_FAIL=true \
uv run --group test --frozen pytest -n0 -s --datatest-only --backend=<backend> \
  model/land/jsbach/tests/jsbach/integration_tests/test_sse_datatest.py
```

The GPU backends need a GPU node (`sbatch --gres=gpu:...`), and GT4Py shells out to
`ninja`, which on this machine only exists inside the venv -- run through `uv run` or an
activated venv, not `.venv/bin/pytest`, or the gtfn_gpu compile fails at cmake configure.

## The surface energy balance (M4, added 2026-09-21)

SEB's tmx solve ported to within ~2 ulp of ICON on every backend, which is by some
way the closest agreement in this port so far. The measurement, over three dates and
both leaf tiles, worst case per field:

| field | embedded | gtfn_cpu | dace_cpu | gtfn_gpu | dace_gpu | gate |
|---|---|---|---|---|---|---|
| `t_unfilt` (rel) | 4.44e-16 | 4.36e-16 | 4.40e-16 | 4.44e-16 | 4.40e-16 | `rtol=1e-14` |
| `s_star` (rel) | 3.66e-16 | 3.35e-16 | 3.32e-16 | 3.66e-16 | 3.32e-16 | `rtol=1e-14` |
| `qsat_star` (rel) | 7.68e-14 | 7.22e-14 | 7.22e-14 | 1.20e-14 | 1.21e-14 | `rtol=1e-12` |
| `le_phase_change` (abs) | 2.33e-10 | 2.04e-10 | 2.33e-10 | **3.31e-09** | 2.33e-10 | `atol=1e-7` |

`t_unfilt` and `s_star` come out *identical* across all five to the digit shown --
the same arithmetic in the same order, with no reduction for the backends to
reassociate. `le_phase_change` is the one outlier: gtfn_gpu is 14x the other four.
The field is O(1e7 J/m^2), so 3.3e-9 is still 1e-16 relatively; what differs is
which side of the melting clip a handful of cells land on, not the quality of the
solve. Gated at 1e-7, which is ~30x the worst measurement and still 1e-14 relative.

`qsat_star` is gated two orders looser than the rest, and not because it is less well
ported: the saturation humidity itself reproduces ICON to 1e-15
(`test_saturation_humidity_matches_icon`). What is serialized is the value after it
has been carried to the new temperature with `dQdT`, which ICON forms as a one-sided
difference over 1 mK and then multiplies by 1e3. That divides the last bits of two
nearly equal humidities by 1e-3, so ~1e-13 is the derivative's conditioning rather
than error. Tightening this gate would be measuring ICON's choice of differencing,
not the port.

### Why this one came out so much tighter than SSE

SSE's kernels sit at 6e-16 relative and its `grnd_hflx` needs an absolute gate,
because the tridiagonal solve accumulates over levels and the ground flux is a
difference of two O(300 K) terms. SEB is pointwise: one cell, one pass, no reduction
and no cancellation of that kind. There is simply less arithmetic between the inputs
and the answer.

### Two errors this measurement caught

Both would have passed a loose gate and neither is visible in the source without
checking the data:

1. **`alpha = 1.5`.** There are two entry points into JSBACH and they pass different
   implicitness factors -- `interface_full` passes `cvdifts` (1.5) when coupled,
   `interface_tmx` passes a flat 1.0. Reading the first, which is the one a search
   for `alpha=` finds, costs 1.3e-2 K on the glacier tile.
2. **Reading `ch` one step late.** Cost 1.4e-1 K on veg. See below; this is the more
   interesting of the two.

### The task queue is not the registration order

The natural place to look for JSBACH's execution order is
`mo_jsb_process_factory_core.f90`, where the processes register their tasks (RAD,
PHENO, SEB, TURB, SSE, HYDRO). That order is *not* what runs. The queue is built
explicitly, task by task, in `mo_jsb_model_init.f90:293-360`, and under `use_tmx` it
interleaves the processes:

```
RAD surface_radiation → PHENO → TURB surface_roughness →
TURB exchange_coefficients → HYDRO snow_and_wet_fraction → HYDRO soil_properties →
SEB surface_energy → TURB prepare_near_sfc_temp_interp → HYDRO evaporation →
SEB surface_fluxes → HYDRO surface_hydrology → HYDRO snow_and_wet_fraction →
SSE properties → SSE temperature → … → TURB humidity_scaling → SEB asselin_filter
```

Since the savepoints bracket the whole queue, this decides which savepoint holds the
value SEB actually read, per field:

| field | producer runs | read at |
|---|---|---|
| `ch` | `exchange_coefficients`, before SEB | **exit** |
| `rad_srf_net` | `surface_radiation`, before SEB | **exit** |
| `fact_q_air`, `fact_qsat_srf` | `humidity_scaling`, after SEB | **entry** |
| `grnd_hflx`, `hcap_grnd` | SSE, after SEB | **entry** |
| `weq_snow_soil` | `surface_hydrology`, after SEB | **entry** |
| `fract_snow` | `snow_and_wet_fraction`, **both sides** | **entry** (see below) |

`fract_snow` is the awkward one. SEB sees the first of the two calls, which is
mid-step and not serialized at all. It happens to equal the previous step's second
call -- nothing between them changes it -- so entry is right, but only as a measured
fact: reading it at exit instead costs 1.2e-5 K on veg.

The dataset does not encode any of this. Every ambiguous field is serialized at
*both* savepoints, and the tests establish which side reproduces ICON. That is the
policy worth keeping: where a reading of the Fortran could be wrong, make the data
able to settle it rather than committing the reading to a comment. The first version
of this serialization did commit it to a comment, and the comment was wrong.
