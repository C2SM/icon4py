---
name: profiling
description: Profile icon4py on GPUs with nsys (NVIDIA) or rocprofv3 (AMD) and analyse the reports. The instructions below can be used to profile the driver or a specific pytest benchmark. Useful for finding performance bottlenecks on GPUs.
---

# icon4py driver and tests profiling

The following instructions can be used to profile the icon4py driver or a specific GT4Py program or granule using the built-in pytest benchmarks.
NSight Systems (nsys) for NVIDIA GPUs and rocprofv3 for AMD GPUs are used to profile the code and generate reports. The reports include traces with kernel execution times, anotation ranges and MPI communication times.
They are used to find performance bottlenecks, either on the GPU execution of the GT4Py programs, the MPI communication for halo exchanges and global reductions and CUDA or HIP API calls that can add overheads to the overall execution time of the icon4py programs/granules. 

# Profiling script

Below there are instructions on how to write a script to generate a meaningful profiling report for either the icon4py driver or a specific pytest benchmark.
There is a breakdown of specific parts of the script that give insight on how to do the profiling.

## SLURM Sbatch script header

```
#!/bin/bash
#SBATCH --job-name=icon4py_profiling # or other related name for the job. Make sure it's concise to be distinguishable in the queue.
#SBATCH --nodes=1 # Number of nodes to use for the profiling job. Pytest benchmarks of GT4Py programs can be run on a single node, while the icon4py driver can be run on multiple nodes. The number of nodes should be set accordingly.
#SBATCH --ntasks-per-node=4 # ALPS nodes for the moment have 4 GPUs per node, so the number of (MPI) tasks per node should be set to 4 (1 rank per GPU)
#SBATCH --cpus-per-task=16 # Set this to >1 to allow for parallel compilation of GT4Py programs
#SBATCH --time=02:00:00 # 2 hours should be enough to compile all the GT4Py programs of icon4py for the whole driver in the most complex experiments for now
#SBATCH --gres=gpu:4 # Request 4 GPUs per node
#SBATCH --uenv=<UENV_NAME> # Make sure the correct UENV image is loaded for the corresponding ALPS vCluster the job is executed on
#SBATCH --view=default # Same for the view
#SBATCH -A <ALPS_ACCOUNT>
#SBATCH --partition=normal # Since the profiling job runs for more than half an hour it should run on the normal partition. For the AMD vCluster setting the partition to mi300 is necessary to use MI300A GPUs.
```

On the AMD MI300A vCluster (beverin), this header worked for both jobs of the two-job workflow (see "Two jobs on AMD MI300A" below):

```
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=16
#SBATCH --time=04:00:00 # sized for the compile job; the baseline + profiled job took 13 min for 50 steps on 2 nodes
#SBATCH --partition=mi300
#SBATCH --uenv=prgenv-gnu/7.2.3:v2
#SBATCH --view=default
#SBATCH -A <ALPS_ACCOUNT>
# no --gres: without it, drop --gres-flags=allow-task-sharing from the srun lines as well
# add the --reservation and --exclude node list in use on the vCluster at the time
```

`--uenv` and `--view` have to be in the script. The venv's python and the ROCm toolchain come from the uenv, so without it the job fails with `bad interpreter`, and `rocprofv3` resolves to the system one, which has no `rocpd` output. Stop the job early if the uenv is missing:

```
if [[ ! -x /user-environment/env/default/bin/python3 || ! -x /user-environment/env/default/bin/hipcc ]]; then
    echo "ERROR: uenv not mounted: add #SBATCH --uenv=<UENV_NAME> and #SBATCH --view=default" >&2
    exit 1
fi
```

## NVDIA GH200 specific flags for ALPS

The following flags should be set to configure MPI on GH200 ALPS vClusters in a reasonable way:

```
export MPICH_GPU_SUPPORT_ENABLED=1
export CUDA_BUFFER_PAGE_IN_THRESHOLD_MS=0.001
export FI_CXI_SAFE_DEVMEM_COPY_THRESHOLD=0
export FI_CXI_RX_MATCH_MODE=software
export FI_MR_CACHE_MONITOR=disabled
```

The above env variables are taked from a production run environment.
Those are mainly related to MPI. When NCCL is selected as GHEX communication backend, check the CSCS Documentation for GH200 ALPS vCluster for the recommended NCCL env variables.

Some CUDA related env variables as well:

```
# Avoid caching CUDA kernels to avoid inode limit
export CUDA_CACHE_DISABLE=1
...
srun ... bash -c 'export CUPY_CACHE_DIR=$(pwd)/cupy_cache/rank_$SLURM_PROCID; ...'
```

Check the CSCS Documentation for GH200 ALPS vCluster for more information on other recommended env variables.

## AMD MI300A specific flags for ALPS

For MPI on AMD MI300A ALPS vClusters the following env variables should be set IN ADDITION TO THE ONES ABOVE FOR GH200.

```
export CC="$(which gcc)"
export MPICH_CC="$(which gcc)"
export CXX="$(which g++)"
export MPICH_CXX="$(which g++)"
export HUGETLB_ELFMAP="no"
export HUGETLB_MORECORE="no"
export PYTHONOPTIMIZE="2"
export HCC_AMDGPU_TARGET="gfx942"
export ROCM_HOME="/user-environment/env/default"
export HIPCC="$(which hipcc)"
export CUPY_ACCELERATORS=cub # necessary to get fast cupy kernels for AMD MI300A GPUs

# Auto-detect ROCm version from hipcc instead of hardcoding.
# hipcc --version prints e.g. "HIP version: 7.2.26103-9999" → "7.2.26103".
# Falls back to "unknown" if hipcc isn't on PATH (uenv not started).
if command -v hipcc >/dev/null 2>&1; then
    ROCM_VERSION=$(hipcc --version 2>/dev/null | awk -F'[ -]' '/^HIP version:/ {print $3; exit}')
    export ROCM_VERSION="${ROCM_VERSION:-unknown}"
else
    export ROCM_VERSION="unknown"
fi

# Auto-detect rocprofiler-dev lib path. Versioned spack hash differs per uenv,
# so glob to whatever exists under /user-environment/linux-zen3/.
ROCPROF_DEV_LIB=$(ls -d /user-environment/linux-zen3/rocprofiler-dev-*/lib 2>/dev/null | head -1)
if [ -n "$ROCPROF_DEV_LIB" ]; then
    export LD_LIBRARY_PATH="${ROCPROF_DEV_LIB}:${LD_LIBRARY_PATH:-}"
fi

# HIPRTC/comgr's device-JIT compiler (used by cupy for on-the-fly kernel
# compilation, e.g. the first array reduction in grid setup) does not
# reliably auto-detect this uenv's GCC toolchain. It ends up including
# GCC 13's <initializer_list>/<cstddef> without finding the matching
# target-specific bits/c++config.h, so _GLIBCXX_VISIBILITY etc. are left
# undefined and the JIT compile fails with "expected '{'" / "no template
# named 'initializer_list'" errors for gfx942. Pin both the header search
# (CPLUS_INCLUDE_PATH) and comgr's own gcc-toolchain flag so it resolves
# to the exact same GCC install regardless of which internal codepath
# HIPRTC uses.
if command -v g++ >/dev/null 2>&1; then
    GXX_CXX_INCLUDE_DIRS=$(g++ -x c++ -E -v /dev/null 2>&1 \
        | sed -n '/#include <\.\.\.> search starts here:/,/End of search list/p' \
        | grep '/c++/' | sed 's/^ *//' | paste -sd: -)
    if [ -n "$GXX_CXX_INCLUDE_DIRS" ]; then
        export CPLUS_INCLUDE_PATH="${GXX_CXX_INCLUDE_DIRS}${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"
    fi
    GCC_INSTALL_DIR=$(dirname "$(g++ -print-libgcc-file-name)")
    export HIPCC_COMPILE_FLAGS_APPEND="--gcc-install-dir=${GCC_INSTALL_DIR}${HIPCC_COMPILE_FLAGS_APPEND:+ $HIPCC_COMPILE_FLAGS_APPEND}"
fi
export LD_PRELOAD=/user-environment/env/default/lib/libomp.so:${LD_PRELOAD:-}

# ROCm + cray-mpich related options
export MPICH_GPU_SUPPORT_ENABLED=1
export HSA_ENABLE_IPC_MODE_LEGACY=1
# Avoid caching CUDA/COMGR kernels to avoid inode limit
export CUDA_CACHE_DISABLE=1
export AMD_COMGR_CACHE=0
```
Those are related to ROCm >=7 and cray-mpich >=9

Check the CSCS Documentation for MI300A ALPS vCluster for more information on other recommended env variables.

## GT4Py compilation and performance specific environment variables

```
# Below values necessary to get meaningful runtime per gt4py program
# export GT4PY_COLLECT_METRICS_LEVEL=10
# export GT4PY_DUMP_METRICS_AT_EXIT=1
# Add NVTX/ROCTX markers to each GT4Py program compiled with DaCe (named sdfg_*)
export GT4PY_ADD_GPU_TRACE_MARKERS="1"

# GT4Py compilation options
# Number of parallel compile jobs
export GT4PY_BUILD_JOBS=${SLURM_CPUS_PER_TASK:-8}
export GT4PY_BUILD_CACHE_LIFETIME=persistent
export GT4PY_UNSTRUCTURED_HORIZONTAL_HAS_UNIT_STRIDE="1"
# Keep DaCe src files
# export GT4PY_KEEP_DACE_BUILD_FILES=1
# Skip verbose DaCe warnings during compilation
export GT4PY_SKIP_DACE_WARNINGS=1
export GT4PY_BUILD_CACHE_DIR=<PATH_TO_CACHE_DIR> # Set a meaningful name for the gt4py build cache directory that holds all the compiled gt4py programs. Change the name in case there are changed in the GT4Py env variables or the icon4py programs that require recompilation to keep track of the different versions and be able to reproduce results.

# Setting the C and C++ compilers is necessary for GT4Py/DaCe compilation
export CC=$(which gcc)
export CXX=$(which g++)
```

## ICON4PY performance and profiling specific environment variables

```
# ICON4Py performance related options
# Python optimization level
export PYTHONOPTIMIZE=2
# External workspace storage per device (one large hip/cuMalloc allocation for temp variables in DaCe - necessary for MI300A perf)
GIBS_EXTERNAL=10
export ICON4PY_BACKEND_WORKSPACE_SIZE=$((${GIBS_EXTERNAL}*1073741824))
# Set the logging level for ICON4Py driver to warning to avoid printing overhead when measuring. Requires the changes in `show_timer_report`
export ICON4PY_DRIVER_LOGGING_LEVEL="warning"
```

## icon4py driver execution command

```
icon4py-driver \
  --config-file-path ${CONFIG} \
  --grid-file-path $(realpath ${ICON_GRID}) \
  --icon4py-backend dace_gpu \
  --log-level ${ICON4PY_DRIVER_LOGGING_LEVEL}
```

You always have to find out what is the current way to launch the icon4py-driver executable. It's important in any case to provide the following options:
- `--config-file-path` to point to the icon4py driver configuration file that states the experiment setup, startup and end time, etc.
- `--grid-file-path` to point to the icon4py grid file that states the grid setup for the experiment.
- `--icon4py-backend dace_gpu` to use the GPU backend for the icon4py driver. We mostly care only about this backend for performance on GPUs.
- `--log-level` to set the logging level for the icon4py driver. The logging level should be set to `warning` to avoid printing overhead when measuring performance. Make sure that the `show_timer_report` function in the icon4py driver is changed to print the timer report even when the logging level is set to `warning`.

## icon4py pytest benchmark execution command

The following command can be used to benchmark the dycore granuler of icon4py

```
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

Make sure that warmup is enabled and sufficient number of repetitions is set to get meaningful results.
In a similar way, GT4Py programs that have `StencilTest`s classes can be benchmarked with the pytest framework.

## Launching each rank

Start each rank with an inline `bash -c` that first sets the per-rank variables and then runs the command, as in the example script below:

```
srun -u --cpus-per-task=$SLURM_CPUS_PER_TASK --cpu-bind=cores \
    bash -c 'export CUPY_CACHE_DIR=$(pwd)/cupy_rocm_cache/rank_$SLURM_PROCID; export HIP_VISIBLE_DEVICES=${SLURM_LOCALID}; echo "SLURM_LOCALID: ${SLURM_LOCALID}: GPU ${HIP_VISIBLE_DEVICES}"; \
    icon4py-driver ...'
```

- One GPU per rank: `CUDA_VISIBLE_DEVICES=${SLURM_LOCALID}` on GH200, `HIP_VISIBLE_DEVICES=${SLURM_LOCALID}` on MI300A.
- **Do not move the per-rank setup into a wrapper script that ends in `exec "$@"`. Do not give `bash -c` the command alone either.** Both start the command through `exec`, which keeps the signal mask the rank was started with. On beverin (MI300A), the compile run launched this way hung in DaCe's CMake configure. That is what happens when SIGCHLD is blocked: CMake never reaps its `uname` child and waits forever. When `bash -c` has setup commands before the command, bash starts the command as a child with no signals blocked, and the compile ran through on the same node. See "If the compile run hangs" below.
- `export` the variables the `bash -c` string uses (`CONFIG`, `ICON_GRID`, `ICON4PY_DRIVER_LOGGING_LEVEL`, ...): the single quotes defer their expansion to each rank's shell.

## Whole example script to profile icon4py on GPUs with nsys (NVIDIA) or rocprofv3 (AMD)

The workflow of the script is as follows:

- Set the necessary SBATCH header
- Set the necessary env variables for MPI, CUDA or ROCm, GT4Py and icon4py
- Execute the icon4py driver once to populate the GT4Py build cache using the same config and grid file we want to benchmark. `GT4PY_ADD_GPU_TRACE_MARKERS` needs to be already set to 1 to add the SDFG related markers to the GT4Py programs. This is necessary to get meaningful profiling reports.
- Enable the ICON4PY_PROFILE_MARKERS env variable
- Run the icon4py driver or pytest with the config and grid file we want to benchmark under the profiler (nsys or rocprofv3) to generate the profiling report

### Two jobs on AMD MI300A

On AMD MI300A, split the work over two jobs: the first job fills the GT4Py cache and ends, the second job runs the baseline and the rocprofv3 run on the complete cache.

- Job 1: the compile run. End the script right after `touch ${WARMUP_DONE}` (e.g. `exit 0` there).
- Job 2: the same script without that `exit`. With `${WARMUP_DONE}` present it skips the compile run and goes straight to the runs after it: the unprofiled baseline, if the script has one, and the profiled run. Submit it once job 1 has finished, or right away with `sbatch --dependency=afterok:<job 1 id>`.

A full slurm sbatch script for executing the icon4py driver on NVIDIA GH200 ALPS vCluster is shown below. The script can be modified to run on AMD MI300A ALPS vCluster by changing the necessary env variables and the profiler command:

```
#!/bin/bash
#SBATCH --job-name=<JOB_NAME>
#SBATCH --nodes=<NUMBER_OF_NODES>
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=16
#SBATCH --time=02:00:00
#SBATCH --gres=gpu:4
#SBATCH --uenv=<UENV_NAME>
#SBATCH --view=default
#SBATCH -A <ALPS_ACCOUNT>
#SBATCH --partition=<PARTITION_NAME>

ICON4PY_GIT_ROOT=$(git rev-parse --show-toplevel)
cd $ICON4PY_GIT_ROOT

source .venv/bin/activate

# MPI options from ICON
export MPICH_GPU_SUPPORT_ENABLED=1
export CUDA_BUFFER_PAGE_IN_THRESHOLD_MS=0.001
export FI_CXI_SAFE_DEVMEM_COPY_THRESHOLD=0
export FI_CXI_RX_MATCH_MODE=software
export FI_MR_CACHE_MONITOR=disabled

# Avoid caching CUDA kernels to avoid inode limit
export CUDA_CACHE_DISABLE=1

# ICON4Py performance related options
# Python optimization level
export PYTHONOPTIMIZE=2
# External workspace storage per device (one large hip/cuMalloc allocation for temp variables in DaCe - necessary for MI300A perf)
GIBS_EXTERNAL=10
export ICON4PY_BACKEND_WORKSPACE_SIZE=$((${GIBS_EXTERNAL}*1073741824))
# Set the logging level for ICON4Py driver to warning to avoid printing overhead when measuring. Requires the changes in `show_timer_report`
export ICON4PY_DRIVER_LOGGING_LEVEL="warning"

# Below values necessary to get meaningful runtime per gt4py program
# export GT4PY_COLLECT_METRICS_LEVEL=10
# export GT4PY_DUMP_METRICS_AT_EXIT=1
# Add NVTX/ROCTX markers to each GT4Py program compiled with DaCe
export GT4PY_ADD_GPU_TRACE_MARKERS="1"

# GT4Py compilation options
# Number of parallel compile jobs
export GT4PY_BUILD_JOBS=${SLURM_CPUS_PER_TASK:-8}
export GT4PY_BUILD_CACHE_LIFETIME=persistent
export GT4PY_UNSTRUCTURED_HORIZONTAL_HAS_UNIT_STRIDE="1"
# Keep DaCe src files
# export GT4PY_KEEP_DACE_BUILD_FILES=1
# Skip verbose DaCe warnings during compilation
export GT4PY_SKIP_DACE_WARNINGS=1

# UENV specific settings
export LD_LIBRARY_PATH=/user-environment/linux-neoverse_v2/nvhpc-26.1-eyhld4lfk55ld66egsyukpzmvejqlqa2/Linux_aarch64/26.1/compilers/lib:$LD_LIBRARY_PATH
export CC=$(which gcc)
export CXX=$(which g++)
export MPICH_CC=$(which gcc)
export MPICH_CXX=$(which g++)

export ICON_GRID=<PATH_TO_ICON_GRID_FILE>

echo "Executing JW4Py on ${SLURM_NNODES} GH200 nodes to check the WALL CLOCK timer reported at the end of the run (MPI)"

export GT4PY_BUILD_CACHE_DIR=<PATH_TO_CACHE_DIR>
export CONFIG=<PATH_TO_ICON4PY_DRIVER_CONFIG_FILE> # some *.yaml file

echo "Variables used for this run:"
printenv | grep -E '^(SLURM_|ICON4PY_|GT4PY_|GHEX_|NCCL_|CUDA_|CUPY_|FI_)' | sort

# Compile into the build cache without the profiler, so compilation is not part of the profile.
# The cache is complete only once the marker exists: a cancelled or failed compile run leaves a
# partial cache, and checking only that the directory exists would push the rest of the
# compilation into the profiled run.
WARMUP_DONE=${GT4PY_BUILD_CACHE_DIR}/.icon4py_warmup_done
if [[ ! -f ${WARMUP_DONE} ]]; then
    srun -u --cpus-per-task=$SLURM_CPUS_PER_TASK --cpu-bind=cores --gres-flags=allow-task-sharing \
        bash -c 'export CUPY_CACHE_DIR=$(pwd)/cupy_cache/rank_$SLURM_PROCID; export CUDA_VISIBLE_DEVICES=${SLURM_LOCALID}; echo "SLURM_LOCALID: ${SLURM_LOCALID}: GPU ${CUDA_VISIBLE_DEVICES}"; \
        icon4py-driver \
        --config-file-path ${CONFIG} \
        --grid-file-path $(realpath ${ICON_GRID}) \
        --icon4py-backend dace_gpu \
        --log-level ${ICON4PY_DRIVER_LOGGING_LEVEL}'
    rc=$?
    [[ ${rc} -ne 0 ]] && { echo "compile run failed (rc=${rc}), stopping"; exit ${rc}; }
    touch ${WARMUP_DONE}
fi
# Every run after this one only loads the cache, which is faster with threads than with processes
export GT4PY_BUILD_JOBS_MODE="thread"

export NSYS_REPORT_DIR=$(pwd)/nsys_reports
export NSYS_REPORT_NAME=<NSYS_REPORT_NAME> # meaningful name based on the experiment setup, config and grid file used, number of nodes, job id, etc.
# Record the icon4py profiler ranges (`profiling.annotate`)
export ICON4PY_PROFILE_MARKERS=1

mkdir -p ${NSYS_REPORT_DIR}
srun -u --cpus-per-task=$SLURM_CPUS_PER_TASK --cpu-bind=cores --gres-flags=allow-task-sharing \
    bash -c 'export CUPY_CACHE_DIR=$(pwd)/cupy_cache/rank_$SLURM_PROCID; export CUDA_VISIBLE_DEVICES=${SLURM_LOCALID}; echo "SLURM_LOCALID: ${SLURM_LOCALID}: GPU ${CUDA_VISIBLE_DEVICES}"; nsys profile \
    --trace=nvtx,cuda,mpi \
    --mpi-impl=mpich \
    --sample=none \
    --force-overwrite=true \
    -o ${NSYS_REPORT_DIR}/${NSYS_REPORT_NAME}_rank%q{SLURM_PROCID} \
    icon4py-driver \
    --config-file-path ${CONFIG} \
    --grid-file-path $(realpath ${ICON_GRID}) \
    --icon4py-backend dace_gpu \
    --log-level ${ICON4PY_DRIVER_LOGGING_LEVEL}'

```

For more details about the nsys and rocprofv3 profiler options, refer to `.agents/skills/profiling/references/nsys.md` and `.agents/skills/profiling/references/rocprofv3.md`.

# If the compile run hangs

Symptom: the GT4Py cache stops growing, and the job's process tree (`ps -u $USER -o pid,ppid,stat,wchan:28,args --forest`, run on the node from the job script in the background) shows a `cmake -G Ninja` under a `multiprocessing.spawn` worker, waiting in `do_epoll_wait`, with a `[uname] <defunct>` child.

Check: `grep SigBlk /proc/<pid>/status` for the `icon4py-driver` and `cmake` processes. SIGCHLD is bit `0x10000`; if it is set, CMake cannot see its children exit.

Fix: launch each rank as in "Launching each rank" above, with setup commands before the command inside `bash -c`, not through a wrapper that `exec`s it. Cancel the job and resubmit it. A compile run that never finished leaves no `.icon4py_warmup_done` marker, so the new job runs the compile run again; it reuses the programs already in the cache and compiles the rest.

# Things to consider based on the profiling reports generated

- `ICON4PY_PROFILE_MARKERS` adds explicit device synchronization calls in the icon4py driver to distinghuish between computation and communication time whenever necessary so it should be taken into account when analysing the reports. Based on the NVTX/ROCTX marker's ranges you can find out how much time is spent in each icon4py granule and the initialization of the driver
- When analysing the reports, among others, check the following:
  - Make sure that there are not a lot of HIP related API calls to allocate and free memory on the device. Make sure that `ICON4PY_BACKEND_WORKSPACE_SIZE` is set to a reasonable value to avoid multiple allocations and deallocation on AMD GPUs that take more time that the equivalent CUDA calls on NVIDIA GPUs
  - Make sure that any calls to cupy from the python code in the initialization of the driver and the granules themselves is well writted, vectorized on the CPU and written in a good way that they don't launch a lot of small kernels on the GPU or create lots of D2H or H2D transfers
  - Make sure that there are no unecessary H2D and D2H copies
  - Check if there are any big gaps in GPU activity and if there are, figure out why
  - Make sure you relate the GPU kernel time to the corresponding NVTX/ROCTX marker range on the CPU because the kernels are launched asynchronously
  - Make sure the the kernels' synchronization points make sense based on the data dependencies
  - Add the device synchronization marker ranges to the total computation runtime
  - `setup_exchange` and `exchange` anotations should both be attributed to the communication time
