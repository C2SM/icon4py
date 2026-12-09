# nsys on NVIDIA GPUs

## Capture

Keep the `srun` line of the unprofiled run (see the [example job script](../alps.md#example-job-script)) and put `nsys profile` in front of the command, so every rank writes its own report. On Santis (GH200) `nsys` comes with the icon uenv.

```bash
export ICON4PY_PROFILE_MARKERS=1
export NSYS_REPORT_DIR=$(pwd)/nsys_reports
export NSYS_REPORT_NAME=<NSYS_REPORT_NAME> # after the experiment: config, grid, number of nodes, job id, ...
mkdir -p ${NSYS_REPORT_DIR}
srun -u --cpus-per-task=$SLURM_CPUS_PER_TASK --cpu-bind=cores --gres-flags=allow-task-sharing \
    bash -c 'export CUPY_CACHE_DIR=$(pwd)/cupy_cache/rank_$SLURM_PROCID; export CUDA_VISIBLE_DEVICES=${SLURM_LOCALID}; \
    nsys profile --trace=nvtx,cuda,mpi --mpi-impl=mpich --sample=none --force-overwrite=true \
        -o ${NSYS_REPORT_DIR}/${NSYS_REPORT_NAME}_rank%q{SLURM_PROCID} \
    icon4py-driver \
    --config-file-path ${CONFIG} \
    --grid-file-path $(realpath ${ICON_GRID}) \
    --icon4py-backend dace_gpu \
    --log-level ${ICON4PY_DRIVER_LOGGING_LEVEL}'
```

- `--trace=nvtx` records the ranges, `cuda` the kernels and copies, `mpi` the MPI calls; Cray MPICH needs `--mpi-impl=mpich`.
- `--sample=none` turns off CPU sampling, which the range analysis does not use.
- `%q{SLURM_PROCID}` puts the rank in the file name, so the ranks do not overwrite each other.

## Analyse

Summarise every rank into CSV files next to its report:

```bash
for report in ${NSYS_REPORT_DIR}/${NSYS_REPORT_NAME}_rank*.nsys-rep; do
    nsys stats --report nvtx_sum,nvtx_gpu_proj_sum,nvtx_kern_sum,mpi_event_sum \
        --format csv --output "${report%.nsys-rep}" "$report"
done
```

Each report gives one `<name>_rank<N>_<report>.csv`. The first `nsys stats` on a report also exports it to a `.sqlite` beside it, which later calls reuse.

| Report              | Answers                                                               |
| ------------------- | --------------------------------------------------------------------- |
| `nvtx_sum`          | host time per range name: count, total, median, min, max              |
| `nvtx_gpu_proj_sum` | GPU time per range: the range projected onto the GPU work it launched |
| `nvtx_kern_sum`     | the kernels launched inside each range                                |
| `mpi_event_sum`     | time in each MPI call                                                 |

nsys prefixes every range with its domain, which is empty here: the ranges read `:run_driver`, `:SolveNonhydro.run` or `:sdfg_<program>`. Range names contain commas, e.g. `:halo.exchange[Cell](rho, exner, w) SolveNonhydro.run_corrector_step`, so read the files with a CSV parser.

For the timeline, open the reports in the Nsight Systems GUI (`nsys-ui`); several ranks open together as one multi-report view. It is usually faster to download the `*.nsys-rep` files and open them on a local computer.
