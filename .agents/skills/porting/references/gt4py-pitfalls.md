# GT4Py pitfalls

Rules that come from bugs found while porting. Several give wrong numbers on
DaCe or on GPU while `embedded` and `gtfn_cpu` pass, which is one reason every
backend has to pass on CI. Each item says what to do, which backends it
concerns, what goes wrong otherwise, and the GT4Py issue if there is one. Delete
an item when ICON4Py's GT4Py version includes the fix, or when it no longer
reproduces.

- Write a vertical split in `concat_where` as a chain of `KDim < k` conditions,
  never as a condition on a single level.
  - Backends: `dace_gpu`, and `gtfn` with a scan in the branch.
  - Symptom: the complement of one level is not an interval, so the other
    branch's domain becomes the whole column. `dace_gpu` evaluates it one level
    outside the field at each end and discards the values, so every backend
    agrees until a change in the allocator turns the read into a fault. `gtfn`
    is silently wrong.
  - Issue: [GridTools/gt4py#3054](https://github.com/GridTools/gt4py/issues/3054)
    for `gtfn`.
- Keep a `concat_where` split point a runtime argument when one branch has a
  lower rank than the result (a surface field without `KDim`). This is the only
  exception to G10 in the
  [review rules](../../../../CODING_GUIDELINES.md#review-rules).
  - Backends: `dace_cpu` and `dace_gpu`.
  - Symptom: compilation fails when the split point and the domain bounds are
    compile-time values.
  - Issue: [GridTools/gt4py#3043](https://github.com/GridTools/gt4py/pull/3043).
- Never write a field that the same statement reads through a shift (G7 in the
  [review rules](../../../../CODING_GUIDELINES.md#review-rules)).
  - Backends: `dace_cpu` and `dace_gpu`.
  - Symptom: wrong numbers when the statement is a pure copy, because DaCe drops
    it. `embedded` and `gtfn` are right.
  - Issue: either of
    [GridTools/gt4py#3045](https://github.com/GridTools/gt4py/pull/3045) and
    [GridTools/gt4py#2182](https://github.com/GridTools/gt4py/pull/2182) fixes
    it.
- Use an empty vertical domain to skip work (a Fortran `IF` on a level range)
  only for pointwise statements.
  - Backends: `embedded`.
  - Symptom: a shifted statement over an empty domain raises `IndexOutOfBounds`.
- Write integer powers as `x**2`, not `x * x`, and expect the difference in the
  GPU tolerances.
  - Backends: GPU.
  - Symptom: GT4Py lowers `**` to `pow`, which differs from the product by up to
    2 ulp.
  - Issue: [GridTools/gt4py#3112](https://github.com/GridTools/gt4py/issues/3112)
    (unroll integer powers).
- In a `concat_where`, make a constant branch a field
  (`wpfloat("0.0") * some_field`), with a `TODO(owner)` and the GT4Py issue
  (G5).
  - Backends: `embedded`.
  - Symptom: it cannot infer the domain of a bare scalar branch.
- For a column sum that ends in a 2D diagnostic, compute the running sum as a 3D
  field and copy its last level on the array side.
  - Backends: all.
  - Symptom: GT4Py cannot write one level of a 3D field into a 2D field.
- Compile `gtfn` programs with GCC 14 or nvcc, not with nvc++. ICON CPU builds
  set `CXX=nvc++`.
  - Backends: `gtfn`.
  - Symptom: nvc++, up to the newest NVHPC, rejects a non-ASCII character
    (U+141E) that `gtfn` can emit in C++ identifiers.
  - Issue: [GridTools/gt4py#3044](https://github.com/GridTools/gt4py/pull/3044).

Compiled backends:

- Run one before opening a PR. Programs compile at construction there, so a
  wrong `offset_provider` or a scalar of the wrong type passes on `embedded` and
  fails only there.
- A configuration boolean passed as a static argument compiles only the chosen
  variant. A stencil test lists the variants it covers.
- The first compilation of a large program can take more than an hour, and a CI
  job can reach its time limit on it. That is compilation, not a hang, and not a
  reason to run fewer tests. Keep the build cache between runs
  (`GT4PY_BUILD_CACHE_LIFETIME=persistent` and a `GT4PY_BUILD_CACHE_DIR`).

Debugging a wrong number that appears only on DaCe: run the test under
`compute-sanitizer --tool memcheck` with the CuPy memory pool disabled
(`cupy.cuda.set_allocator(None)`), or an overrun stays inside the pool and
memcheck sees nothing. Fill the build cache in a separate run first, and select
one test.
