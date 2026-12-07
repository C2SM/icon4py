# rocprofv3 on AMD GPUs

## Capture

Keep the `srun` line of the unprofiled run and put `rocprofv3` in front of the command, so every rank writes its own trace.

```bash
export ICON4PY_PROFILE_MARKERS=1
export ROCPROF_OUTPUT_FILENAME="rocprofv3_<name>"
srun -u --cpus-per-task=$SLURM_CPUS_PER_TASK --cpu-bind=cores \
    bash -c 'export CUPY_CACHE_DIR=$(pwd)/cupy_rocm_cache/rank_$SLURM_PROCID; export HIP_VISIBLE_DEVICES=${SLURM_LOCALID}; echo "SLURM_LOCALID: ${SLURM_LOCALID}: GPU ${HIP_VISIBLE_DEVICES}"; \
    rocprofv3 --kernel-trace on --marker-trace on --rccl-trace on \
        --output-format pftrace -o ${ROCPROF_OUTPUT_FILENAME}_rank${SLURM_PROCID} \
        --perfetto-buffer-size 2097152 --perfetto-shmem-size-hint 16384 --perfetto-buffer-fill-policy discard -- \
    icon4py-driver \
    --config-file-path ${CONFIG} \
    --grid-file-path $(realpath ${ICON_GRID}) \
    --icon4py-backend dace_gpu \
    --log-level ${ICON4PY_DRIVER_LOGGING_LEVEL}'
```

- `--marker-trace` records the ranges, `--kernel-trace` the kernels, `--rccl-trace` the RCCL calls.
- `ROCPROF_OUTPUT_FILENAME` is expanded by the `bash -c` of each rank, so it has to be exported. Each rank writes `${ROCPROF_OUTPUT_FILENAME}_rank<N>_results.pftrace`.
- The trace is collected in a Perfetto buffer of `--perfetto-buffer-size` KB per rank (2 GiB here); `--perfetto-shmem-size-hint` (KB) is the shared memory between the process and the buffer. With `--perfetto-buffer-fill-policy discard`, a full buffer drops the events that follow, so a run that outgrows it loses its end: check that the last time step is in the trace, and otherwise raise the buffer size or profile fewer steps.
- While it runs, rocprofv3 buffers the trace in `.rocprofv3/` under the working directory, several GB per rank. A run that dies leaves them there; delete them.
- A trace with kernels but no icon4py ranges usually means CuPy did not find the ROCTx library: check that the `rocprofiler-dev` library of the uenv is on `LD_LIBRARY_PATH`, as the AMD environment in `SKILL.md` sets it.

## Analyse

Open the `.pftrace` files in [Perfetto](https://ui.perfetto.dev). The ranges sit on the thread that recorded them, the kernels on the GPU queues. Selecting an area shows the slices inside it, summed by name, so a selection over the time steps gives the time per range and per kernel. Use [Perfetto's trace processor](https://perfetto.dev/docs/analysis/trace-processor-python) (Python package `perfetto`) to run the same summary as SQL over its `slice` table for every rank.

- **Per kernel**: with `GT4PY_ADD_GPU_TRACE_MARKERS`, the kernels of a GT4Py program run inside its `sdfg_<program>` range.
- **GPU time per range**: rocprofv3 has no projection like `nvtx_gpu_proj_sum`, and this trace does not link a kernel to the range that launched it. For that, add `--hip-trace on` and `csv` to `--output-format`: a kernel's `Correlation_Id` in `*_kernel_trace.csv` matches the HIP call in `*_hip_api_trace.csv` that launched it, whose host timestamp places it in a range of `*_marker_api_trace.csv`. Read the header of each file first: the column names change between ROCm versions.

Compare the ranks as with nsys: the slowest rank sets the pace, and the others wait for it in `halo.exchange` or `reduction.<op>`.
