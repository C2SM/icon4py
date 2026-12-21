# GT4Py pitfalls

When a test fails on one backend only, or GT4Py rejects a construct, search the
open issues and PRs of [GridTools/gt4py](https://github.com/GridTools/gt4py)
before working around it. A workaround is a `TODO(owner)` at the site with the
issue link.

A search starts from a failure. The items below are the cases where nothing
fails: a backend gives wrong numbers silently, or the code works but is written
the wrong way. Delete an item when ICON4Py's GT4Py version includes the fix, or
when it no longer reproduces.

- Write a vertical split in `concat_where` as a chain of `KDim < k` conditions,
  never as a condition on a single level.
  - Backends: `dace_gpu`, and `gtfn` with a scan in the branch.
  - Symptom: the complement of one level is not an interval, so the other
    branch's domain becomes the whole column. `dace_gpu` evaluates it one level
    outside the field at each end and discards the values, so every backend
    agrees until a change in the allocator turns the read into a fault. On
    `gtfn`, a scan whose result is read through a shift in the branch starts one
    level outside its input and is silently wrong.
  - Issue: [GridTools/gt4py#3054](https://github.com/GridTools/gt4py/issues/3054)
    for `gtfn`.
- For a column sum that ends in a 2D diagnostic, compute the running sum as a 3D
  field and use a view of its last level, `running_sum[dims.KDim(nlev - 1)]`.
  GT4Py cannot write one level of a 3D field into a 2D field. Examples: the
  surface component passes `input.temperature[self._lowest_level]` to a program,
  and `driver_diagnostics.py` returns `pressure_ifc[self._surface_level]` as a
  2D output.

Compiled backends:

- A configuration boolean passed as a static argument compiles only the chosen
  variant. A stencil test lists the variants it covers.
- The first compilation of a large program can take more than an hour, and a CI
  job can reach its time limit on it. That is compilation, not a hang, and not a
  reason to run fewer tests. Keep the build cache between runs
  (`GT4PY_BUILD_CACHE_LIFETIME=persistent` and a `GT4PY_BUILD_CACHE_DIR`).
