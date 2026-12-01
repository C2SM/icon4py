# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""
Module containing the IO functionality for ICON4Py.

### General concept

The module provides an `IOMonitor` that captures fields from the model state and writes them to a file
if called at the configured output time of the field. Upon each call the monitor decides on its own
what fields it needs to write.

The Datafiles produced are NETCDF4 files or zarr stores (per field group, see `backend`
below) and conform to
[CF conventions](https://cfconventions.org/cf-conventions/cf-conventions.html).
In addition, upon start-up the monitor writes a copy of the original ICON grid file enhanced with a
[UGRID](https://ugrid-conventions.github.io/ugrid-conventions/) conforming mesh, which is referenced
in the datafiles. This grid file has the same name as the original grid file with the suffix `_ugrid.nc`.

The model state is a dictionary of `xarray.DataArrays` containing the ICON4Py fields as data buffers and
CF conventional metadata, taken from the quantity of each field.

#### Adding fields

When adding new fields to the state the `short_name` should be taken from the
[CF standard name table](https://cfconventions.org/Data/cf-standard-names/current/build/cf-standard-name-table.html)
or, if not available there, built up according to [guidelines of CF standard names](http://cfconventions.org/Data/cf-standard-names/docs/guidelines.html).

### Usage

#### Configuration

The IO module is configured with an `IOConfig` holding

- `output_path` (optional, default is `./output`): the output directory, the root of all field groups; relative to the working directory.
- `field_groups`: list of field group configurations (see below); at least one, with unique `basename`s.
- `time_units` (optional, default is "seconds since 1970-01-01 00:00:00"): unit of the time coordinate in the data files.
- `calendar` (optional, default is "proleptic_gregorian"): calendar of the time coordinate in the data files.
- `io_ranks` (optional, default is none): the MPI ranks dedicated to output, see "Dedicated IO ranks" below. Either `IORanksPerNode` (`type: per_node` in YAML) with the `count` of IO ranks on every node, or `IORanksInTotal` (`type: total`) with their total `count`, for fewer IO ranks than nodes. The program running the model splits the communicator accordingly (the driver's `main` does); the module itself only carries the value.

A field group is a set of variables written on the same schedule into the same file series; it is configured with

- `output_interval`: the output schedule, given as either a positive integer N (write every N model steps, i.e. every N calls to `store`) or a `datetime.timedelta` (a simulation-time delta, e.g. `timedelta(hours=2)`, must be a multiple of the model time step). A time delta is normalized to a number of steps using the model time step, so the schedule is always evaluated in steps. Defaults to every step. In YAML: `{type: numsteps, value: 10}` or `{type: relative, value: 30 minutes}`.
- `basename`: Base name of the datafiles, without an extension (the backend's extension and a roll-over counter are appended, see `timesteps_per_file`); it may contain a _relative_ path which is appended to the output directory.
- `timesteps_per_file` (default=10): Number of captured time steps recorded in one file before the next one is started; a value `<= 0` writes all captures of the run into the same file.
- `variables`: List of variables names to be output. Variable names are the keys of the fields handed to `store`, typed fields whose quantity gives the CF attributes; the driver names a variable by the standard name of its quantity (e.g. `dimensionless_exner_function`, `air_temperature`, or `specific_humidity` for a tracer).
- `backend` (default="zarr"): File format of the group, `"netcdf"` or `"zarr"`.
- `mode` (default="distributed"): Write strategy of distributed (MPI) runs; single-rank runs write the full state either way:
    - `"gather"`: the owned entries of all ranks are collected on the root rank, which writes them in global order.
    - `"distributed"`: every rank writes its owned entries into a rank-contiguous block of a shared store (see `io.distributed`). The horizontal axes of such a store are rank-ordered and padded, so its data variables carry the marker attribute `icon4py_layout = "rank_block"` instead of a UGRID mesh association: a consumer must reorder them by the store's `global_index_<dim>` coordinates before the UGRID mesh applies. With the `"netcdf"` backend, multi-rank runs need an MPI-parallel netCDF4 installation (checked when the writer is created, see "Parallel netCDF" below).
- `horizontal_chunk_size` (optional): Entries per chunk along the horizontal (cell/edge/vertex) axes. Default: one chunk per rank block in `"distributed"` mode; otherwise the whole axis (zarr) or the library default (netcdf). In `"distributed"` mode the rank-block size is rounded up to a multiple of this value so chunks never cross rank-block boundaries.
- `horizontal_shard_size` (optional, `"zarr"` backend only): Entries per shard along the horizontal axes; must be a multiple of `horizontal_chunk_size`. A shard groups whole chunks into a single storage file, so this controls the number of files written per time slice -- the critical tuning knob on parallel file systems. Default: no sharding (one file per chunk). In `"distributed"` mode the rank-block size is rounded up to the shard size instead.
- `nc_title` (optional): Title attribute of the generated files (netcdf and zarr).
- `nc_comment` (optional): Comment attribute of the generated files (netcdf and zarr).

The configuration is instantiated as Python dataclasses (keyword arguments only, validated
on construction); `backend` and `mode` take enum members, their value strings are only
converted at the config-file boundary (`common.config.config_io`, where the IO enums and the
tagged interval are registered). A valid configuration could look like this:

```python
import datetime
import pathlib

prognostic_group = FieldGroupIOConfig(
    output_interval=datetime.timedelta(hours=2),
    basename="icon4py_prognostics",
    timesteps_per_file=12,
    variables=["air_density", "dimensionless_exner_function", "upward_air_velocity"],
    nc_title="prognostics from my experiment",
    nc_comment="Writing prognostic fields data from icon4py ",
)

wind_group = FieldGroupIOConfig(
    output_interval=1,
    basename="icon4py_diagnostics",
    timesteps_per_file=24,
    variables=["eastward_wind", "northward_wind"],
    nc_comment="Writing additional wind fields data from icon4py",
)

io_config = IOConfig(
    output_path=pathlib.Path("simulation1/output"),
    field_groups=[prognostic_group, wind_group],
)
```

The same configuration in YAML, as the `io` section of the driver's experiment configuration:

```yaml
io:
  output_path: simulation1/output
  field_groups:
    - basename: icon4py_prognostics
      variables: [air_density, dimensionless_exner_function, upward_air_velocity]
      output_interval:
        type: relative
        value: 2 hours
      timesteps_per_file: 12
      nc_title: prognostics from my experiment
      nc_comment: Writing prognostic fields data from icon4py
    - basename: icon4py_diagnostics
      variables: [eastward_wind, northward_wind]
      output_interval:
        type: numsteps
        value: 1
      timesteps_per_file: 24
      nc_comment: Writing additional wind fields data from icon4py
```

This configuration must then be passed to an instance of the `IOMonitor`, together with the
grid information. The monitor decides upon each call to
`IOMonitor.store` what fields of the model state need to be written at that time;
`IOMonitor.variables_at_capture_time` tells the caller beforehand which variables the
capturing groups need, so it assembles only those (and nothing at steps nobody captures):

```
io_monitor = IOMonitor(config=io_config, ...)
(...)
fields = assemble(io_monitor.variables_at_capture_time())  # {name: field.Field}
io_monitor.store(fields, time)
```

### Parallel netCDF

`mode="distributed"` with the `"netcdf"` backend means every rank writes its block of one
shared netCDF file, which the installed `netCDF4` package must support:

- **The PyPI wheels are serial builds.** `pip install netcdf4` (and therefore the icon4py
  dependencies) ships `netCDF4` compiled against serial netCDF-C/HDF5 libraries --
  MPI-parallel HDF5 cannot be distributed as a portable wheel. On such an installation
  `netCDF4.__has_parallel4_support__` is `0` and distributed netCDF output is rejected
  in multi-rank runs, when the writer is created (single-rank runs write through a
  serial file handle and never need parallel support).
- **Steps to enable the path**:
  1. Provide MPI-enabled netCDF-C and HDF5 libraries: HPC environment modules or spack
     (e.g. `spack install netcdf-c+mpi ^hdf5+mpi`), or on conda the
     `conda-forge::netcdf4=*=mpi_*` builds (which replace steps 2-3).
  2. In the icon4py environment, install `mpi4py` and the build requirements
     (`Cython`, `numpy`, `setuptools`, `setuptools_scm`), then build the Python
     package against the parallel libraries:
     `HDF5_DIR=<hdf5-prefix> NETCDF4_DIR=<netcdf-c-prefix>
     pip install --no-binary netcdf4 --no-build-isolation --force-reinstall netcdf4`.
     `mpi4py` must be importable while the package builds -- with pip's default build
     isolation the build runs in an environment without it and aborts, hence
     `--no-build-isolation`.
  3. Verify: `python -c "import netCDF4; print(netCDF4.__has_parallel4_support__)"`
     must print `1`.
- **Runtime checks**: the installation is verified when a parallel writer is
  constructed and again when the shared file is opened
  (`netcdf_writers.missing_parallel_support`); every parallel open logs the netCDF4,
  netCDF-C and HDF5 versions in use. A wrong installation therefore fails loudly with
  the steps above -- never by writing corrupt files.
- **Without a parallel installation**: use the `"zarr"` backend (parallel with any
  installation) or `mode="gather"`.
- **Implementation notes**: a parallel `netCDF4` imports `mpi4py`, which would initialize
  MPI on import; `icon4py.model.common` turns that off (`mpi4py.rc.initialize = False`) so
  that `mpi_decomposition.init_mpi` initializes MPI in any import order, also in GT4Py's
  compile workers. The writer leaves define mode collectively before any rank writes data,
  because ending it creates the HDF5 datasets, a collective operation that a single rank's
  write would otherwise trigger alone (deadlock or "NetCDF: HDF error"). Rank-block
  variables are created with `fill_value=False` (NC_NOFILL): every entry is written anyway,
  and parallel HDF5 would otherwise write every chunk twice.

### Dedicated IO ranks

Instead of writing themselves, the ranks running the model can ship their output to
dedicated IO ranks (`io_servers`): the run's communicator is split
(`io_ranks.split_io_ranks`) into compute ranks and IO ranks, and the two roles talk
through an inter-communicator. A program gets the roles of its ranks from
`io_ranks.create_rank_roles`, whether or not the run dedicates ranks to output
(`io_ranks.RankRoles`: this rank's role, the communicator the role works on, and what
to do when the rank fails). The launcher provides the tasks of both roles; the
`IOConfig` says which of them write (`io_ranks.assign_io_ranks`):

- `IORanksPerNode(count=k)`: on every node the last `k` ranks. The nodes
  are found through MPI's shared-memory split, so the choice does not depend on how the
  launcher places the ranks: a compute rank always ships to an IO rank on its own node,
  and the node's compute ranks are shared evenly among its IO ranks. With the launcher's
  usual block placement and one task per node more than compute ranks (e.g. five tasks
  on a node with four GPUs and one IO rank per node), the IO rank is the node's last
  task and every compute rank keeps a GPU of its own.
- `IORanksInTotal(count=n)`: `n` ranks in total, for fewer IO ranks than nodes. They
  are the last ranks of the nodes holding the most ranks, spread evenly over equally
  full nodes. Launched with `n` tasks more than compute ranks, the surplus tasks on
  nodes that also hold compute ranks, a run turns exactly the surplus tasks into IO
  ranks and every node keeps its compute ranks (e.g. 18 tasks on four nodes with four
  GPUs each and two IO ranks in total: two nodes get a fifth task, which writes).
  Surplus tasks on nodes of their own are not recognized: the IO ranks are taken from
  the fullest nodes, whatever their tasks were meant for (a single surplus task on a
  node of its own computes, and the IO rank is taken from another node). A compute
  rank still ships to an IO rank on its own node if there is one; the compute ranks
  of the other nodes ship across nodes, in contiguous blocks that level the number of
  compute ranks per IO rank.

The IO ranks are taken from the tasks the launcher provides, whatever their number, so a
launch that does not match the configuration still runs: one IO rank more than surplus
tasks takes a compute rank from some node, whose accelerator then idles. The layout is
therefore reported (`RankRoles.report_layout`, called by the driver at startup): the
compute and IO ranks of every node, e.g. `4+1 (x2), 4+0 (x8)`, and a warning when the
nodes hold unequal numbers of compute ranks. A launch short of the same number of tasks
on every node (e.g. four tasks per node where five were meant gives `3+1` everywhere)
is not warned about: only the layout shows it.

- The compute ranks use an `IOClient` as their output monitor; it offers the interface
  of the `IOMonitor` (`store`, `variables_at_capture_time`, `close`, see
  `OutputMonitor`). At a capture step it strips the halos of the capturing groups'
  fields into host buffers, posts nonblocking sends to its IO rank and returns: the
  transfer overlaps the following model steps. The sends are synchronous, so a transfer
  completes once the IO rank has received it. At most
  `io_servers.MAX_IN_FLIGHT_CAPTURES` capture steps are in flight per compute rank;
  at that bound `store` blocks until the IO rank has received the oldest one (timed as
  the phase `"send_wait"`, the signal that the IO ranks do not keep up).
- Every IO rank holds the concatenation of the owned entries of the compute ranks it
  serves as its local state -- a decomposition without halos. It writes
  through the ordinary stack on the IO ranks' communicator (an `IOServer` feeding an
  `IOMonitor`): `mode`, `backend` and the chunking options apply unchanged, the rank
  blocks of a `"distributed"` store being those of the IO ranks. A single IO rank thus
  writes a one-block rank-block store, or -- in `"gather"` mode -- a plain serial file
  in global order (a single IO rank serving a single compute rank holds the
  undecomposed grid and writes it as a serial run does, whatever the mode).
  Distributed netCDF still needs the parallel installation, on the IO ranks, once
  there is more than one. The output code starts no threads on an IO rank: one core
  is all it uses, except that the zarr library compresses and writes the chunks of a
  capture on a thread pool of its own, so zarr output in many chunks gains from a few
  cores (measurements in the driver README).
- The compute ranks define the output: their configuration is shipped to the IO ranks
  at setup, so the two sides cannot diverge. Of their own, the IO ranks need only the
  vertical grid, the model time step and the grid file (for the UGRID topology).
- Failure envelope: neither role can observe the other's failure (an IO rank waits for
  its compute ranks, compute ranks wait at the in-flight bound for their IO rank), so a
  program using dedicated IO ranks must abort the run when any rank fails:
  `RankRoles.abort_on_failure` does, and the driver's `main` runs inside it. A failing
  IO rank leaves its files open, since closing a parallel netCDF file is collective
  and would wait for the other IO ranks in place of aborting.

### Restrictions

- We support NETCDF4 files and zarr stores (zarr format 3).
- No transformation are applied to any output data: Fields are written with the same unstructured grid resolutions as they are computed.
- Fields need a horizontal dimension (`cell`, `edge` or `vertex`); a vertical dimension (model or half levels) is optional, so a purely horizontal (surface) field is written as `(time, cell)`.
- Horizontal coordinates the latitude and longitude in radians as provided by the ICON grid file.
- Vertical coordinates are the model levels, there is no transformation to pressure levels.
- Writing is synchronous: `store` returns once the data is written. With dedicated IO ranks the compute ranks' `store` returns once the transfer to the IO rank is posted, after waiting at the in-flight bound if the IO rank is behind (see "Dedicated IO ranks" above); the IO ranks then write synchronously.
- Distributed (MPI) runs write either gathered on the root rank (any backend) or with every rank writing its own block of a shared store (zarr with any installation; netCDF with an MPI-parallel netCDF4 installation, see "Parallel netCDF" above).
- Global attributes of the datafiles and field metadata is only scarcely available and needs to be augmented.

"""

import importlib.util


if not importlib.util.find_spec("xarray"):
    raise RuntimeError("Optional icon4py-common[io] dependencies are missing!")
