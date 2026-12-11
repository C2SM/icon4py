# GT4Py pitfalls

Rules that come from bugs found while porting. Several give wrong numbers on
DaCe or on GPU while `embedded` and `gtfn_cpu` pass, which is one reason every
backend has to pass on CI.

- Write a vertical split in `concat_where` as a chain of `KDim < k` conditions,
  never as a condition on a single level. The complement of one level is not an
  interval, so the other branch's domain becomes the whole column, and
  `dace_gpu` evaluates it one level outside the field at each end. The values
  are discarded, so every backend agrees until a change in the allocator turns
  the read into a fault. With a scan in the branch, `gtfn` is silently wrong as
  well ([GridTools/gt4py#3054](https://github.com/GridTools/gt4py/issues/3054)).
- Keep a `concat_where` split point a runtime argument. A static split point
  together with static domain bounds fails to compile on `dace_cpu` when the
  boundary branch has a lower rank than the node.
- Never write a field that the same statement reads through a shift (G7 in the
  [review rules](../../../../CODING_GUIDELINES.md#review-rules)). When the
  statement is a pure copy, DaCe drops it: `dace_cpu` and `dace_gpu` give wrong
  numbers while `embedded` and `gtfn` are right. Delete this item when
  [GridTools/gt4py#3045](https://github.com/GridTools/gt4py/pull/3045) or
  [GridTools/gt4py#2182](https://github.com/GridTools/gt4py/pull/2182) merges.
- Use an empty vertical domain to skip work (a Fortran `IF` on a level range)
  only for pointwise statements. On `embedded`, a shifted statement over an
  empty domain raises `IndexOutOfBounds`.
- Write integer powers as `x**2`, not `x * x`. GT4Py lowers `**` to `pow`, which
  on GPU differs from the product by up to 2 ulp until
  [GridTools/gt4py#3112](https://github.com/GridTools/gt4py/issues/3112) unrolls
  integer powers. Expect it in the GPU tolerances until then.
- In a `concat_where`, `embedded` cannot infer the domain of a bare scalar
  branch. Make the constant a field (`wpfloat("0.0") * some_field`), with a
  `TODO(owner)` and the GT4Py issue (G5).
- GT4Py cannot write one level of a 3D field into a 2D field. For a column sum
  that ends in a 2D diagnostic, compute the running sum as a 3D field and copy
  its last level on the array side.
- `gtfn` can emit a non-ASCII character (U+141E) in C++ identifiers. nvc++
  rejects it, up to the newest NVHPC, and ICON CPU builds set `CXX=nvc++`.
  GCC 14 and nvcc accept it
  ([GridTools/gt4py#3044](https://github.com/GridTools/gt4py/pull/3044)).
- Programs compile at construction on a compiled backend, so a wrong
  `offset_provider` or a scalar of the wrong type passes on `embedded` and
  fails only there. Run a compiled backend before opening a PR.
- A configuration boolean passed as a static argument compiles only the chosen
  variant. A stencil test lists the variants it covers.

Debugging:

- The first compilation of a large program can take more than an hour, and a CI
  job can reach its time limit on it. That is compilation, not a hang, and not a
  reason to run fewer tests. Keep the build cache between runs
  (`GT4PY_BUILD_CACHE_LIFETIME=persistent` and a `GT4PY_BUILD_CACHE_DIR`).
- When a wrong number appears only on DaCe, run the test under
  `compute-sanitizer --tool memcheck` with the CuPy memory pool disabled
  (`cupy.cuda.set_allocator(None)`), or an overrun stays inside the pool and
  memcheck sees nothing. Fill the build cache in a separate run first, and
  select one test.
