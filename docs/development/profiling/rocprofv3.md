# rocprofv3 on AMD GPUs

Checked with rocprofv3 7.2.3 (uenv `prgenv-gnu/7.2.3:v2`) on beverin MI300A, 8 ranks on 2 nodes.

## Capture

Keep the `srun` line of the unprofiled run (see the [example job script](../alps.md#example-job-script) and the changes for Beverin below it) and put `rocprofv3` in front of the command, so every rank writes its own trace. With `--hip-runtime-trace`, also preload `keep_kname` (see the next section).

```bash
export ICON4PY_PROFILE_MARKERS=1
export TRACE_DIR=$(pwd)/traces/${SLURM_JOB_ID} TRACE_NAME=rocprofv3_<name>
export KEEP_KNAME_LIB=$(pwd)/lib/libkeep_kname.so
mkdir -p ${TRACE_DIR}
srun -u --cpus-per-task=$SLURM_CPUS_PER_TASK --cpu-bind=cores --kill-on-bad-exit=1 \
    bash -c 'export CUPY_CACHE_DIR=$(pwd)/cupy_rocm_cache/rank_$SLURM_PROCID; export HIP_VISIBLE_DEVICES=${SLURM_LOCALID}; \
    export LD_PRELOAD=${KEEP_KNAME_LIB}${LD_PRELOAD:+:${LD_PRELOAD}} KEEP_KNAME_VERBOSE=1; \
    rocprofv3 --kernel-trace --marker-trace --hip-runtime-trace --memory-copy-trace --memory-allocation-trace \
        --output-format rocpd pftrace -d ${TRACE_DIR} -o ${TRACE_NAME}_rank${SLURM_PROCID} \
        --perfetto-buffer-size 2097152 --perfetto-shmem-size-hint 16384 --perfetto-buffer-fill-policy discard -- \
    icon4py-driver \
    --config-file-path ${CONFIG} \
    --grid-file-path $(realpath ${ICON_GRID}) \
    --icon4py-backend dace_gpu \
    --log-level ${ICON4PY_DRIVER_LOGGING_LEVEL}'
```

- What each tracing flag records:
  - `--marker-trace`: the icon4py and GT4Py ranges.
  - `--kernel-trace`: the kernels, with their GPU time.
  - `--hip-runtime-trace`: the host side of every HIP call. It is what links each kernel to the call that launched it, and so to the range it ran in, which the analysis below needs. It also shows launch overhead, `hipDeviceSynchronize` waits, and `hipMalloc`/`hipFree`.
  - `--memory-copy-trace` and `--memory-allocation-trace`: copies and allocations.
  - `--rccl-trace` would record nothing: GHEX communicates through Cray MPICH, not RCCL. MPI time shows up as the `halo.*` and `reduction.*` ranges.
- `--output-format rocpd pftrace` writes `${TRACE_DIR}/${TRACE_NAME}_rank<N>_results.db` (SQLite, for the analysis) and `_results.pftrace` (for Perfetto). The variables are expanded by each rank's `bash -c`, so they have to be exported.
- The pftrace is collected in a Perfetto buffer of `--perfetto-buffer-size` KB per rank (2 GiB here). `--perfetto-shmem-size-hint` (KB) is the shared memory between the process and the buffer. With `--perfetto-buffer-fill-policy discard`, once the buffer is full the events that follow are dropped, so a run that outgrows it loses its end: check that the last time step is in the trace. Otherwise raise the buffer size or profile fewer steps.
- Size and time: in a 53 s simulation each rank recorded about 156k kernels, 794k HIP calls and 71k ranges, which gave a 380 MB `.db` and a 190 MB `.pftrace`. rocprofv3 writes them when the process exits, which took about 85 s per rank on top of the run.
- The simulation time under rocprofv3 differed from the unprofiled baseline by less than the baseline varies between jobs (52.8 s profiled vs 61.2 s baseline in one job, 55.4 s vs 53.8 s in another). One profiled/baseline pair is therefore not enough to measure the profiler's overhead.
- While it runs, rocprofv3 buffers the trace in `.rocprofv3/` under the working directory. A run that dies leaves those buffers there; delete them.
- Each rank prints `MARKER (ROCTx) version ... initialized` once CuPy has loaded ROCTx. A rank without that line records kernels but no icon4py ranges. Check that the `rocprofiler-dev` library of the uenv is on `LD_LIBRARY_PATH`, as the [Beverin environment](../alps.md#beverin-mi300a) sets it.

## Two jobs on MI300A

Split the work over two jobs: the first job fills the GT4Py build cache and ends, the second job runs the baseline and the rocprofv3 run on the complete cache. In a job that ran the compile run, the baseline and the profiled run in a row, rocprofv3 crashed (see [If a profiled run fails](#if-a-profiled-run-fails)).

- Job 1: the compile run of the [workflow](README.md#workflow). End the script right after `touch ${WARMUP_DONE}` (e.g. `exit 0` there).
- Job 2: the same script without that `exit`. With `${WARMUP_DONE}` present it skips the compile run and goes straight to the runs after it: the unprofiled baseline, if the script has one, and the profiled run. Submit it once job 1 has finished, or right away with `sbatch --dependency=afterok:<job 1 id>`.

## keep_kname: required with `--hip-runtime-trace`

rocprofv3 7.2.3 keeps only the pointer of a `const char*` HIP argument, and reads the string when it writes its output at exit. CuPy frees the kernel name it passes to `hipModuleGetFunction` right after the call. So at exit rocprofv3 reads freed memory: either the names come out as garbage, or a rank dies with SIGSEGV in `strlen` under `write_rocpd`. `--kill-on-bad-exit` then kills the other ranks while they are still writing. No rocprofv3 option turns off argument capture.

Whether a rank crashes is luck. In the run where one rank crashed, none of the other ranks' databases had more than 10 of its 277 kernel names intact; the rest were garbage or NULL. So a run that did not crash is no evidence that the names are intact.

[`keep_kname/keep_kname.c`](keep_kname/keep_kname.c) is a preload library. It wraps `hipModuleGetFunction`, `hipModuleGetGlobal` and `hipModuleLoad`, and gives HIP a copy of the string that is never freed. Build it once per uenv with the uenv's compiler, into the directory that `KEEP_KNAME_LIB` points to:

```bash
KEEP_KNAME_DIR=docs/development/profiling/keep_kname
mkdir -p lib
/user-environment/env/default/bin/gcc -O2 -Wall -fPIC -shared -pthread -I/user-environment/env/default/include \
    -Wl,--version-script=${KEEP_KNAME_DIR}/keep_kname.map \
    -o lib/libkeep_kname.so ${KEEP_KNAME_DIR}/keep_kname.c -ldl
```

The version script exports the wrappers as `hip_4.2`, the symbol version that CuPy binds to in `libamdhip64.so.7`. With `KEEP_KNAME_VERBOSE=1`, every rank prints `keep_kname: <N> string arguments kept alive (<M> distinct)` at exit; the icon4py driver gives 277 (125 distinct). A rank that does not print it ran without the shim.

On a newer rocprofv3, check whether the names are readable without the shim (the next section shows how). If they are, drop it.

## Check the output

- Every rank wrote a `_results.db` and a `_results.pftrace`, and there is no `_results.db-journal` left. A leftover journal means the rank was killed while writing.

- Every kernel name in the database is readable. The count below has to be 0:

  ```python
  db = sqlite3.connect(f"file:{path}?mode=ro&immutable=1", uri=True)
  db.text_factory = bytes  # a garbage name is not valid UTF-8
  bad = db.execute("""select count(*) from regions r join region_args a on a.id = r.id
      where r.name = 'hipModuleGetFunction' and a.name = 'kname'
      and (a.value is null or a.value = '' or a.value glob '*[^ -~]*')""").fetchone()[0]
  ```

## Analyse

Open the `.pftrace` files in [Perfetto](https://ui.perfetto.dev). The ranges sit on the thread that recorded them, the kernels on the GPU queues. Selecting an area shows the slices inside it, summed by name.

For numbers, query each rank's `.db` with SQL. All timestamps are in ns. These views hold what the analysis needs:

| View                                  | Rows                                                                                                                                                                                                                                           |
| ------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `regions`                             | `category = 'MARKER_CORE_RANGE_API'`: the ranges. `name` is `roctxThreadRangeA`; the label is `message` in the JSON column `extdata`. `category = 'HIP_RUNTIME_API_EXT'`: the HIP calls, with their arguments in `region_args` (join on `id`). |
| `kernels`                             | one row per kernel: `name`, GPU `start`/`end`, grid and workgroup sizes, registers, and `region`                                                                                                                                               |
| `memory_copies`, `memory_allocations` | copies and allocations, with `size`                                                                                                                                                                                                            |

- `kernels.region` is the innermost range that was open on the launching thread when the kernel was launched. Inside a GT4Py program, that range is often a DaCe state range (`state_stmt_0`, ...) rather than `sdfg_<program>`; outside every inner range, it is `run_driver`.
- For the GPU time per program or per component (`<Component>.run`), go through the launch instead. A kernel's `stack_id` equals the `stack_id` of the HIP call that launched it (in `regions`). Then place that call's host `start` in the ranges of the same `tid`.
- Some kernels are copy and fill kernels launched by `hipMemcpyAsync` and `hipMemsetAsync`, not GT4Py code.

## If a profiled run fails

- A crash at exit, in `write_rocpd` or `stringize`: `keep_kname` is missing from `LD_PRELOAD`.
- A SIGSEGV during the run, in `hsaKmtSetEventCtx` under `rocr::HSA::hsa_signal_store_screlease` and `rocprofiler::hsa::async_copy::(anonymous namespace)::async_copy_handler` (the handler behind `--memory-copy-trace`): seen in a job that ran the compile run, the baseline and the profiled run in a row. Run the compile run in its own job, as in [Two jobs on MI300A](#two-jobs-on-mi300a). The crashed rank leaves a core file of several GB and the `.rocprofv3/` buffers in the working directory: delete both.
- A hang where every rank spins in `MPI_Testsome` under `ghex::communication_object::wait` (a GHEX halo exchange): this is not rocprofv3. Both hangs seen on beverin (2 of 6 runs) were baseline runs without the profiler, and the cause is some node related issue. Try with rerunning the same on different nodes.
