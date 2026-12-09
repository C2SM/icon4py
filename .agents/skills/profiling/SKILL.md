---
name: profiling
description: Profile icon4py on GPUs with nsys (NVIDIA) or rocprofv3 (AMD), for the driver or a pytest benchmark, and analyse the reports. Use to find GPU performance bottlenecks.
---

# Profiling icon4py

The how-to is in the developer docs. Read them before writing a job script:

- [`docs/development/profiling/README.md`](../../../docs/development/profiling/README.md): the installation commands for each system, the ranges, the workflow, the settings, the commands and what to look for.
- The page of the profiler: [`nsys.md`](../../../docs/development/profiling/nsys.md) on NVIDIA GPUs, [`rocprofv3.md`](../../../docs/development/profiling/rocprofv3.md) on AMD GPUs.
- On Alps, the `alps` skill for the job script.

## Steps

1. Run `icon4py-driver --help`, or read the benchmark test, for the current command line.
2. Make sure you find the correct GHEX installation instructions for the system that we want to profile. Make sure `GHEX_USE_GPU=ON`, `GHEX_GPU_TYPE=<NVIDIA/AMD>`, `GHEX_GPU_ARCH=<arch>` and `GHEX_TRANSPORT_BACKEND=<MPI/NCCL/RCCL>` is set. At the moment MPI is the best transport backend.
3. Write the job script with the compile run, the optional baseline and the profiled run of the workflow. Take the account, uenv, partition and reservation from the user, and ask for any that are missing.
4. Ask the user before submitting the job. If the user is running the agent under a sandbox make sure that the sandboxed harness has access to SLURM and the requested account, partition and potentlly reservation. If the sandboxed harness does not have access, provide the user with the exact command they have to copy paste to run the job script themselves outside the sandbox.
5. Analyse the reports of every rank as the profiler's page describes.
6. Report:
   - where the wall time goes: the time before `main`, the driver initialization, the first time steps and the steady-state time steps;
   - the bottlenecks, largest first, each with its numbers and the ranges or calls that show it;
   - suggested next experiments;
   - the files written, with their sizes;
   - that the numbers come from a single run.
7. After a failed run, list what it left behind (`.rocprofv3/` buffers, core files) and the SQLite exports that can be regenerated, and leave deleting them to the user.
