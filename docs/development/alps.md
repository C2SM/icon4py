# Running icon4py on Alps

How to run icon4py jobs on the CSCS Alps vClusters: the SLURM job header, the uenv, the environment for each GPU type and how to start the ranks, followed by a complete job script for the icon4py driver. To profile such a run, see [Profiling icon4py on GPUs](profiling/README.md).

| vCluster | GPUs per node  | Partition                       |
| -------- | -------------- | ------------------------------- |
| Santis   | 4 NVIDIA GH200 | `normal` for jobs over 30 min   |
| Beverin  | 4 AMD MI300A   | `mi300` (needed for the MI300A) |

The [CSCS documentation](https://docs.cscs.ch) of each vCluster lists the environment variables it currently recommends.

## Job header

```bash
#!/bin/bash
#SBATCH --job-name=<JOB_NAME>      # short, to tell it apart in the queue
#SBATCH --nodes=<NUMBER_OF_NODES>  # 1 for a pytest benchmark; the driver can run on several
#SBATCH --ntasks-per-node=4        # one rank per GPU
#SBATCH --cpus-per-task=16         # more than 1 lets GT4Py compile programs in parallel
#SBATCH --time=02:00:00            # enough to compile every GT4Py program of the driver
#SBATCH --gres=gpu:4
#SBATCH --uenv=<UENV_NAME>
#SBATCH --view=default
#SBATCH -A <ALPS_ACCOUNT>
#SBATCH --partition=<PARTITION>
```

On Beverin this header worked, for a compile job and for a job with a baseline and a profiled run:

```bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=16
#SBATCH --time=04:00:00 # sized for the compile job; the baseline + profiled job took 13 min for 50 steps on 2 nodes
#SBATCH --partition=mi300
#SBATCH --uenv=prgenv-gnu/7.2.3:v2
#SBATCH --view=default
#SBATCH -A <ALPS_ACCOUNT>
# no --gres, and no --gres-flags=allow-task-sharing in the srun lines: that flag is only necessary on Santis
# add the --reservation and --exclude node list in use on the vCluster at the time
```

`--uenv` and `--view` have to be in the script: the venv's Python, the compilers, MPI and the CUDA or ROCm tools all come from the uenv. Without it the job fails with `bad interpreter`, and tools such as `rocprofv3` resolve to the system ones. Stop the job early if the uenv is missing (on Santis, drop the `hipcc` check):

```bash
if [[ ! -x /user-environment/env/default/bin/python3 || ! -x /user-environment/env/default/bin/hipcc ]]; then
    echo "ERROR: uenv not mounted: add #SBATCH --uenv=<UENV_NAME> and #SBATCH --view=default" >&2
    exit 1
fi
```

## Environment

### Santis (GH200)

MPI (Cray MPICH), as in a production ICON setup:

```bash
export MPICH_GPU_SUPPORT_ENABLED=1
export CUDA_BUFFER_PAGE_IN_THRESHOLD_MS=0.001
export FI_CXI_SAFE_DEVMEM_COPY_THRESHOLD=0
export FI_CXI_RX_MATCH_MODE=software
export FI_MR_CACHE_MONITOR=disabled
```

When NCCL is the GHEX communication backend, the CSCS documentation of the vCluster lists the NCCL variables to set as well.

Compilers and libraries:

```bash
# Avoid caching CUDA kernels, to stay under the inode limit
export CUDA_CACHE_DISABLE=1
# GT4Py and DaCe compile with the uenv's GCC
export CC=$(which gcc)
export CXX=$(which g++)
export MPICH_CC=$(which gcc)
export MPICH_CXX=$(which g++)
# The NVHPC compiler libraries of the uenv. The spack hash in the path changes with every
# uenv build, so look the directory up. Taken from a working setup; which library the run
# needs from there is not verified.
NVHPC_LIB=$(ls -d /user-environment/linux-neoverse_v2/nvhpc-*/Linux_aarch64/*/compilers/lib 2>/dev/null | head -1)
if [ -n "$NVHPC_LIB" ]; then
    export LD_LIBRARY_PATH="${NVHPC_LIB}:${LD_LIBRARY_PATH:-}"
fi
```

### Beverin (MI300A)

Set the MPI variables of Santis, then the following. They are for ROCm 7 and Cray MPICH 9 or later.

```bash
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

# The rocprofiler-dev library of the uenv, needed for the ROCTx ranges.
# Its versioned spack hash differs per uenv, so glob to whatever exists under /user-environment/linux-zen3/.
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

## Starting the ranks

Start each rank with an inline `bash -c` that first sets the per-rank variables and then runs the command:

```bash
srun -u --cpus-per-task=$SLURM_CPUS_PER_TASK --cpu-bind=cores --gres-flags=allow-task-sharing \
    bash -c 'export CUPY_CACHE_DIR=$(pwd)/cupy_cache/rank_$SLURM_PROCID; export CUDA_VISIBLE_DEVICES=${SLURM_LOCALID}; echo "SLURM_LOCALID: ${SLURM_LOCALID}: GPU ${CUDA_VISIBLE_DEVICES}"; \
    icon4py-driver ...'
```

- One GPU per rank: `CUDA_VISIBLE_DEVICES=${SLURM_LOCALID}` on Santis, `HIP_VISIBLE_DEVICES=${SLURM_LOCALID}` on Beverin.
- `--gres-flags=allow-task-sharing` is only necessary on Santis: it enables the GPU-to-GPU communication between the ranks. Leave it out on Beverin.
- The single quotes defer the expansion to each rank's shell, so each rank gets its own `SLURM_PROCID` and `SLURM_LOCALID`. `export` the job script's variables that the `bash -c` string uses (`CONFIG`, `ICON_GRID`, `ICON4PY_DRIVER_LOGGING_LEVEL`, ...).
- Keep the setup commands in the `bash -c` string, before the command. Bash then starts the command as a child with no signals blocked. A wrapper script that ends in `exec "$@"`, or a `bash -c` holding the command alone, starts the command through `exec` instead, which keeps the signal mask the rank was started with. On Beverin, a compile run launched that way hung in DaCe's CMake configure: with SIGCHLD blocked, CMake never reaps its `uname` child and waits forever.

### If the compile run hangs

Symptom: the GT4Py build cache stops growing, and the job's process tree (`ps -u $USER -o pid,ppid,stat,wchan:28,args --forest`, run on the node from the job script in the background) shows a `cmake -G Ninja` under a `multiprocessing.spawn` worker, waiting in `do_epoll_wait`, with a `[uname] <defunct>` child.

Check: `grep SigBlk /proc/<pid>/status` for the `icon4py-driver` and `cmake` processes. SIGCHLD is bit `0x10000`; if it is set, CMake cannot see its children exit.

Fix: start the ranks as above, with setup commands before the command inside `bash -c`. Cancel the job and resubmit it. GT4Py reuses the programs already in the build cache and compiles the rest.

## Example job script

A complete job script for the icon4py driver on Santis. Submit it from inside the icon4py repository, with the venv in `.venv`. [Profiling icon4py on GPUs](profiling/README.md) describes what to add to it for a profiled run.

```bash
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
#SBATCH --partition=<PARTITION>

if [[ ! -x /user-environment/env/default/bin/python3 ]]; then
    echo "ERROR: uenv not mounted: add #SBATCH --uenv=<UENV_NAME> and #SBATCH --view=default" >&2
    exit 1
fi

cd $(git rev-parse --show-toplevel)
source .venv/bin/activate

# MPI (Cray MPICH)
export MPICH_GPU_SUPPORT_ENABLED=1
export CUDA_BUFFER_PAGE_IN_THRESHOLD_MS=0.001
export FI_CXI_SAFE_DEVMEM_COPY_THRESHOLD=0
export FI_CXI_RX_MATCH_MODE=software
export FI_MR_CACHE_MONITOR=disabled

# Compilers and libraries of the uenv
export CUDA_CACHE_DISABLE=1
export CC=$(which gcc)
export CXX=$(which g++)
export MPICH_CC=$(which gcc)
export MPICH_CXX=$(which g++)
NVHPC_LIB=$(ls -d /user-environment/linux-neoverse_v2/nvhpc-*/Linux_aarch64/*/compilers/lib 2>/dev/null | head -1)
if [ -n "$NVHPC_LIB" ]; then
    export LD_LIBRARY_PATH="${NVHPC_LIB}:${LD_LIBRARY_PATH:-}"
fi

# icon4py
export PYTHONOPTIMIZE=2
# One device allocation per GPU for the temporaries of the DaCe programs, instead of
# allocating and freeing them in every call (expensive on MI300A)
GIBS_EXTERNAL=10
export ICON4PY_BACKEND_WORKSPACE_SIZE=$((${GIBS_EXTERNAL}*1073741824))
# `warning` for timing runs: see "Logging and statistics" in docs/development/profiling/README.md
export ICON4PY_DRIVER_LOGGING_LEVEL="warning"

# GT4Py
# One build cache per set of GT4Py settings and icon4py version, so that results can be reproduced
export GT4PY_BUILD_CACHE_DIR=<PATH_TO_CACHE_DIR>
export GT4PY_BUILD_CACHE_LIFETIME=persistent
export GT4PY_BUILD_JOBS=${SLURM_CPUS_PER_TASK:-8}
export GT4PY_UNSTRUCTURED_HORIZONTAL_HAS_UNIT_STRIDE="1"
export GT4PY_SKIP_DACE_WARNINGS=1

# Experiment
export CONFIG=<PATH_TO_ICON4PY_DRIVER_CONFIG_FILE> # some *.yaml file
export ICON_GRID=<PATH_TO_ICON_GRID_FILE>

echo "Variables used for this run:"
printenv | grep -E '^(SLURM_|ICON4PY_|GT4PY_|GHEX_|NCCL_|CUDA_|CUPY_|FI_)' | sort

srun -u --cpus-per-task=$SLURM_CPUS_PER_TASK --cpu-bind=cores --gres-flags=allow-task-sharing \
    bash -c 'export CUPY_CACHE_DIR=$(pwd)/cupy_cache/rank_$SLURM_PROCID; export CUDA_VISIBLE_DEVICES=${SLURM_LOCALID}; echo "SLURM_LOCALID: ${SLURM_LOCALID}: GPU ${CUDA_VISIBLE_DEVICES}"; \
    icon4py-driver \
    --config-file-path ${CONFIG} \
    --grid-file-path $(realpath ${ICON_GRID}) \
    --icon4py-backend dace_gpu \
    --log-level ${ICON4PY_DRIVER_LOGGING_LEVEL}'
```

On Beverin, change:

- The header to the Beverin header above, and add the `hipcc` check to the uenv check.
- The environment: keep the MPI block, replace the block of compilers and libraries with the [Beverin environment](#beverin-mi300a).
- In `srun`: `HIP_VISIBLE_DEVICES` instead of `CUDA_VISIBLE_DEVICES`, a separate CuPy cache (e.g. `cupy_rocm_cache`), and no `--gres-flags=allow-task-sharing` (see [Starting the ranks](#starting-the-ranks)).
