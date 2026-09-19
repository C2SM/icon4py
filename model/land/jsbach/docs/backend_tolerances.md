# SSE datatest: measured deviation from ICON, per backend

`test_sse_datatest.py` gates the ported soil-energy kernels against ICON's savepoints.
The tolerances it uses are measured, not guessed; this is the measurement they come from
and the recipe for retaking it.

## What was measured

Dataset `exclaim_planet_aesPhys` v1, ICON `icon-2026.04-dwd-1.0-34-ga8eb30287f`, the
three savepoints at 1979-01-01T05:58:00 / 05:58:40 / 05:59:20, on the land snow-free
columns the test compares. Taken 2026-09-19 on Santis (GH200 nodes for the GPU
backends). Each cell is the worst value over all three dates.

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
