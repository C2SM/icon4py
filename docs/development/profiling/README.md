# Profiling ICON4Py on GPUs

How to profile the ICON4Py driver, or a single GT4Py program or component through its pytest benchmark, on GPUs: with Nsight Systems ([`nsys`](nsys.md)) on NVIDIA GPUs and [`rocprofv3`](rocprofv3.md) on AMD GPUs. The traces hold the GPU kernels, the ICON4Py and GT4Py ranges, the halo exchanges and global reductions, and the CUDA or HIP API calls: enough to tell whether the time goes to the GT4Py programs, to the MPI communication or to overheads such as allocations, copies and launches.

For the job scripts on the CSCS Alps vClusters, see [Running ICON4Py on Alps](../alps.md).

## Ranges

Two settings put named ranges on the timeline:

- `GT4PY_ADD_GPU_TRACE_MARKERS=1` adds an NVTX or ROCTX range `sdfg_<program>` around each GT4Py program compiled with DaCe. It is compiled into the programs, so it has to be set when the build cache is filled. Give a cache filled with it a name that says so (e.g. `..._gpumarkers`), so it does not get mixed up with a cache filled without it.
- `ICON4PY_PROFILE_MARKERS=1` records the ICON4Py ranges of `profiling.annotate` (`icon4py.model.common.utils.profiling`): the driver phases, `<Component>.run`, the halo exchanges and the global reductions. It is read at import time.

The ranges of the halo exchanges and global reductions are named after their call site, e.g. `halo.exchange[Edge](vn, w) SolveNonhydro.run` or `reduction.max(max_vertical_cfl) Icon4pyDriver._adjust_ndyn_substeps_var`. With `ICON4PY_PROFILE_MARKERS=1`, each of them starts with a device synchronization, so that the GPU work submitted before it is not counted as communication. A halo exchange is also completed in `start()`: `halo.exchange` covers `finish()` and a second device synchronization, which waits until the halo data has been received and unpacked, with NCCL as with MPI. The compute launched between `start()` and `finish()` then no longer overlaps the exchange, and is counted at the next synchronization, in a computation range:

| Range                                                         | Counts as                                |
| ------------------------------------------------------------- | ---------------------------------------- |
| `sdfg_<program>`, `halo.device_sync`, `reduction.device_sync` | computation & waits for earlier GPU work |
| `halo.setup_exchange`, `halo.exchange`, `reduction.<op>`      | communication                            |

These synchronizations are not there without markers, so a profiled run can be slightly slower than an unprofiled one, more so where compute overlapped a halo exchange. To profile without them, e.g. because the extra waits change what you are measuring, set `ICON4PY_PROFILE_MARKERS_COMMUNICATION_SYNC_ON_START=0` (also read at import time): the halo exchanges and reductions then run as they do without markers, and the `halo.device_sync` and `reduction.device_sync` ranges are not recorded. `halo.setup_exchange` and `reduction.<op>` may then include the wait for the GPU work submitted before them, the compute launched between `start()` and `finish()` can overlap the exchange, and `halo.exchange` only covers `finish()`, which with NCCL schedules the wait on a stream and returns at once, so the communication shows up in whichever range waits for the GPU next.

## Workflow

1. **Compile run.** Fill the GT4Py build cache in an unprofiled run with the same config and grid as the profiled run, and with `GT4PY_ADD_GPU_TRACE_MARKERS=1`. Compilation then stays out of the profile.
2. **Baseline run** (optional). The same run without the profiler, to compare its total wall-clock time with the profiled run.
3. **Profiled run.** Set `ICON4PY_PROFILE_MARKERS=1` and put the profiler in front of the command, in the same `srun` line: see [nsys](nsys.md) or [rocprofv3](rocprofv3.md). On MI300A, run the compile run in a job of its own (see [Two jobs on MI300A](rocprofv3.md#two-jobs-on-mi300a)).

On Alps, start from the [example job script](../alps.md#example-job-script) and replace its `srun` line with:

```bash
export GT4PY_ADD_GPU_TRACE_MARKERS="1"

# Compile into the build cache without the profiler, so compilation is not part of the profile.
# The cache is complete only once the marker exists: a cancelled or failed compile run leaves a
# partial cache, and checking only that the directory exists would push the rest of the
# compilation into the profiled run.
WARMUP_DONE=${GT4PY_BUILD_CACHE_DIR}/.icon4py_warmup_done
if [[ ! -f ${WARMUP_DONE} ]]; then
    srun <as in the example job script>
    rc=$?
    [[ ${rc} -ne 0 ]] && { echo "compile run failed (rc=${rc}), stopping"; exit ${rc}; }
    touch ${WARMUP_DONE}
fi
# Every run after this one only loads the cache, which is faster with threads than with processes
export GT4PY_BUILD_JOBS_MODE="thread"

# Optional baseline: the same srun line again

# Record the ICON4Py ranges
export ICON4PY_PROFILE_MARKERS=1
srun <as in the example job script, with the profiler in front of icon4py-driver>
```

## Settings for timing and profiling runs

### Logging and statistics

- Set `enable_statistics_logging: false` in the `driver` section of the experiment config. When it is on, every substep does reductions with device-to-host syncs and every step does an MPI Allreduce, at any log level. These show up in the trace (for example as `reduction.sum` ranges) and change what the profile measures.
- Run timing and profiling runs with `--log-level warning` and `ICON4PY_DRIVER_LOGGING_LEVEL=warning`: the first sets the level of ICON4Py, the second that of the driver, which is `debug` by default. At `info` or `debug` the driver prints a line every step and substep, which adds overhead. When statistics are on, those lines are where the reduction results get printed.
- For the time spent in the simulation, read `total wall-clock time of the simulation:` from the timer report at the end of the log, which is printed at every log level. It excludes driver initialization but includes the first time steps, which are slower than the following ones.

### Other settings

- `ICON4PY_BACKEND_WORKSPACE_SIZE` (in bytes) gives each GPU one allocation for the temporaries of the DaCe programs. Without it, the programs allocate and free their temporaries in every call, which is much more expensive on AMD GPUs than on NVIDIA GPUs.
- `GT4PY_COLLECT_METRICS_LEVEL=10` and `GT4PY_DUMP_METRICS_AT_EXIT=1` make GT4Py measure the runtime of each program, without a profiler. The `profiling_options` in the `driver` section of the experiment config set the metrics level from the config file instead, and write the metrics to a JSON file.
- `GT4PY_KEEP_DACE_BUILD_FILES=1` keeps the generated sources of the DaCe programs, e.g. to find out why a program allocates its temporaries itself.

## Commands

### ICON4Py driver

```bash
icon4py-driver \
  --config-file-path ${CONFIG} \
  --grid-file-path $(realpath ${ICON_GRID}) \
  --icon4py-backend dace_gpu \
  --log-level ${ICON4PY_DRIVER_LOGGING_LEVEL}
```

- `--config-file-path`: the experiment config (`*.yaml`): the experiment setup, its start and end time, etc.
- `--grid-file-path`: the grid file of the experiment.
- `--icon4py-backend dace_gpu`: the GPU backend, the one to profile for GPU performance.
- `--log-level`: `warning`, see [Logging and statistics](#logging-and-statistics).

`icon4py-driver --help` lists the current options.

### pytest benchmarks

A component, e.g. the dycore, through its benchmark:

```bash
python3 -m pytest -sv \
  -m continuous_benchmarking \
  -p no:tach \
  --benchmark-only \
  --benchmark-warmup=on \
  --benchmark-warmup-iterations=${ICON4PY_STENCIL_TEST_ITERATIONS} \
  --backend=dace_gpu \
  --grid=${ICON_GRID} \
  --benchmark-time-unit=ms \
  --benchmark-min-rounds ${ICON4PY_STENCIL_TEST_BENCHMARK_ROUNDS} \
  model/atmosphere/dycore/tests/dycore/integration_tests/test_benchmark_solve_nonhydro.py::test_benchmark_solve_nonhydro[False-False]
```

Keep the warmup on and run enough rounds for stable times. The GT4Py programs that have a `StencilTest` can be benchmarked the same way.

## Reading the reports

- The kernels run asynchronously: relate a kernel's GPU time to the range that was open on the host when it was launched, not to the range open while it ran. The [nsys](nsys.md#analyse) and [rocprofv3](rocprofv3.md#analyse) pages show how.
- Compare the ranks. The slowest rank sets the pace; the others show the difference as longer `halo.exchange` or `reduction.<op>` ranges, where they wait for it.
- Check that:
  - there are few device allocations and frees (`cudaMalloc`/`cudaFree`, `hipMalloc`/`hipFree`); see `ICON4PY_BACKEND_WORKSPACE_SIZE` above;
  - the CuPy code in the driver initialization and in the components is vectorized, and launches neither many small kernels nor many host-to-device or device-to-host copies;
  - there are no unnecessary host-to-device or device-to-host copies;
  - the GPU has no large idle gaps, and if it has, what the host does meanwhile;
  - the synchronization points match the data dependencies between the kernels.
- In a warm cache run there is still time spent in the first timestep of the simulation to load the kernels from the gt4py cache. When you try to find out what takes time in the computation and why the GPU is idle skip this part and focus on stable iterations in terms of runtime.
