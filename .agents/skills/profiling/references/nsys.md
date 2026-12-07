# nsys on NVIDIA GPUs

## Capture

Keep the `srun` line of the unprofiled run and put `nsys profile` in front of the command, so every rank writes its own report. On Santis (GH200) `nsys` comes with the icon uenv.

```bash
export ICON4PY_PROFILE_MARKERS=1
mkdir -p nsys_reports
srun -u --cpus-per-task=$SLURM_CPUS_PER_TASK --cpu-bind=cores --gres-flags=allow-task-sharing \
    bash -c 'export CUDA_VISIBLE_DEVICES=$SLURM_LOCALID CUPY_CACHE_DIR=$PWD/cupy_cache/rank_$SLURM_PROCID; \
    nsys profile --trace=nvtx,cuda,mpi --mpi-impl=mpich --sample=none --force-overwrite=true \
        -o nsys_reports/<name>_rank%q{SLURM_PROCID} \
        icon4py-driver --config-file-path <config> --grid-file-path <grid> --icon4py-backend dace_gpu'
```

- `--trace=nvtx` records the ranges, `cuda` the kernels and copies, `mpi` the MPI calls; Cray MPICH needs `--mpi-impl=mpich`.
- `--sample=none` turns off CPU sampling, which the range analysis does not use.
- `%q{SLURM_PROCID}` puts the rank in the file name, so the ranks do not overwrite each other.

## Analyse

Summarise every rank into CSV files next to its report:

```bash
for report in nsys_reports/<name>_rank*.nsys-rep; do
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

Compare the ranks: the slowest rank sets the pace, and the others show the difference as a longer `halo.exchange` or `reduction.<op>`, where they wait for it.

For the timeline, open the reports in the Nsight Systems GUI (`nsys-ui`); several ranks open together as one multi-report view.
It's usually better to download the `*.nsys-rep` files to a local computer and visualize them using the `NSight Systems` client.
