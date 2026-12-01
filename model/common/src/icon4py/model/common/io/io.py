# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import dataclasses
import datetime as dt
import enum
import logging
import pathlib
import posixpath
import statistics
import timeit
import uuid
from collections.abc import Iterator, Mapping, Sequence
from typing import Annotated, Final, Protocol, Self, TypeAlias

import xarray as xr

from icon4py.model.common import exceptions, field, time
from icon4py.model.common.config import config_io, options as common_conf_opt
from icon4py.model.common.decomposition import definitions as decomposition
from icon4py.model.common.grid import base, vertical as v_grid
from icon4py.model.common.grid.vertical import VerticalGrid
from icon4py.model.common.io import (
    cf_utils,
    distributed,
    netcdf_writers,
    ugrid,
    utils as io_utils,
    writers,
    zarr_writers,
)
from icon4py.model.common.io.writers import GlobalFileAttributes


log = logging.getLogger(__name__)


#: Output schedule given as either a number of model steps or a simulation-time delta.
#: A time delta is normalized to a number of steps internally (using the model time step),
#: so the schedule is always evaluated in steps.
OutputInterval: TypeAlias = time.RelativeTime | time.NumTimeSteps  # noqa: UP040
# YAML: ``{type: numsteps, value: 10}`` or ``{type: relative, value: 30 minutes}``.
config_io.register_time_union(
    OutputInterval, {"relative": time.RelativeTime, "numsteps": time.NumTimeSteps}
)


@config_io.register_enum
class OutputBackend(enum.StrEnum):
    """File format an output field group is written in."""

    NETCDF = "netcdf"
    ZARR = "zarr"


@config_io.register_enum
class OutputMode(enum.StrEnum):
    """How the ranks of a distributed run write an output field group.

    GATHER: owned entries of all ranks are collected and written by the root rank.
    DISTRIBUTED: every rank writes its owned entries itself, into a rank-contiguous
    block of a shared store. Single-rank runs write the full state either way.
    """

    GATHER = "gather"
    DISTRIBUTED = "distributed"


#: File suffix per output backend (zarr "files" are directories).
FILE_SUFFIXES: Final[dict[OutputBackend, str]] = {
    OutputBackend.NETCDF: ".nc",
    OutputBackend.ZARR: ".zarr",
}

#: Default output directory of an ``IOConfig``.
DEFAULT_OUTPUT_PATH: Final[pathlib.Path] = pathlib.Path("./output")

#: Timed phases of a capture step: "distribute" (collective gather / halo stripping)
#: and "write" (file/store output). The compute ranks of a run with dedicated IO ranks
#: (``io_servers.IOClient``) have "send" instead of "write" (posting the transfers to
#: the IO rank), with "send_wait" as the part of it spent blocked on the in-flight
#: bound -- the signal that the IO ranks do not keep up. The wait of ``close`` for
#: the last captures is in neither.
PHASE_DISTRIBUTE: Final[str] = "distribute"
PHASE_WRITE: Final[str] = "write"
PHASE_SEND: Final[str] = "send"
PHASE_SEND_WAIT: Final[str] = "send_wait"


def normalized_basename(basename: str) -> str:
    """The basename as a normalized relative path (``./sub/../winds`` becomes ``winds``)."""
    return posixpath.normpath(basename)


def _interval_in_steps(output_interval: OutputInterval, dtime: time.RelativeTime) -> int:
    """Normalize an output interval to a number of model steps."""
    if isinstance(output_interval, time.RelativeTime):
        if output_interval < dtime:
            raise exceptions.InvalidConfigError(
                f"Output interval {output_interval} is shorter than the model time step {dtime}."
            )
        if output_interval % dtime:
            raise exceptions.InvalidConfigError(
                f"Output interval {output_interval} is not a multiple of the model "
                f"time step {dtime}."
            )
        return int(output_interval // dtime)
    return output_interval


class OutputSchedule:
    """Capture schedule of a field group, evaluated in model steps.

    The monitors advance the schedule by one step at every ``store`` call; the current
    step is a capture step if the number of steps counted so far is a multiple of the
    output interval (a time delta is normalized to steps with the model time step, see
    ``_interval_in_steps``), so the very first step -- the initial state -- is always
    captured. ``at_capture_time`` is a pure predicate and ``advance`` the only mutation.
    The schedule holds nothing but the step counter. In a run with dedicated IO ranks
    (``io_servers``) the compute ranks evaluate it; the IO ranks write the capture steps
    they receive.
    """

    def __init__(self, output_interval: OutputInterval, dtime: time.RelativeTime):
        self._interval_steps = _interval_in_steps(output_interval, dtime)
        self._step_counter = 0

    def at_capture_time(self) -> bool:
        """Whether the current step is a capture step (pure)."""
        return self._step_counter % self._interval_steps == 0

    def advance(self) -> None:
        """Count the current step as done."""
        self._step_counter += 1


def log_phase_timings(label: str, phase_seconds: Mapping[str, Sequence[float]], rank: int) -> None:
    """Log the accumulated per-phase output overhead of one rank (see ``PHASE_*``).

    Communication-free on purpose (see ``IOMonitor.report_timings``); phases without
    samples are left out.
    """
    for phase, seconds in phase_seconds.items():
        if not seconds:
            continue
        log.info(
            f"output timings of {label}, phase '{phase}' on rank {rank}: total "
            f"{sum(seconds):.6f} s, mean {statistics.mean(seconds):.6f} s over "
            f"{len(seconds)} capture(s)"
        )


@dataclasses.dataclass(frozen=True, kw_only=True)
class FieldGroupIOConfig:
    """
    Configuration of one output field group.

    A field group is a set of variables written on the same schedule into the same file
    series; the variables may live on any horizontal dimension and vertical level set.
    Validated on construction; ``backend`` and ``mode`` take enum members (their value
    strings are converted at the config-file boundary only, ``common.config.config_io``).
    """

    basename: Annotated[
        str,
        common_conf_opt.ConfigOption(
            description=(
                "Base name of the group's files, without an extension; may carry a relative "
                "subdirectory prefix below the output directory. The rollover counter and the "
                "backend's extension are appended ('<basename>_0001.zarr' or '.nc'), so the "
                "name is independent of the configured backend."
            ),
        ),
    ]
    variables: Annotated[
        list[str],
        common_conf_opt.ConfigOption(
            description=(
                "Names of the variables written by this group (the keys of the model state "
                "handed to the monitor); callers validate them at setup against the "
                "variables the run provides."
            ),
        ),
    ]
    output_interval: Annotated[
        OutputInterval,
        common_conf_opt.ConfigOption(
            description=(
                "Output schedule, tagged: '{type: numsteps, value: N}' writes every N model "
                "steps, '{type: relative, value: 30 minutes}' every simulation-time delta "
                "(a multiple of the model time step). Default: every step."
            ),
        ),
    ] = time.NumTimeSteps(1)
    timesteps_per_file: Annotated[
        int,
        common_conf_opt.ConfigOption(
            description=(
                "Number of captured time steps per file; a new file is started when it is "
                "reached. A value <= 0 writes all captures of the run into one file."
            ),
        ),
    ] = 10
    backend: Annotated[
        OutputBackend,
        common_conf_opt.ConfigOption(
            description="File format of the group's files ('netcdf' or 'zarr').",
        ),
    ] = OutputBackend.ZARR
    mode: Annotated[
        OutputMode,
        common_conf_opt.ConfigOption(
            description=(
                "Write strategy of distributed runs ('gather' or 'distributed', see "
                "'OutputMode'); 'distributed' netCDF needs an MPI-parallel netCDF4 "
                "installation in multi-rank runs (checked when the writer is created)."
            ),
        ),
    ] = OutputMode.DISTRIBUTED
    horizontal_chunk_size: Annotated[
        int | None,
        common_conf_opt.ConfigOption(
            description=(
                "Entries per chunk along the horizontal (cell/edge/vertex) axes. Default "
                "(None): one chunk per rank block in distributed mode; otherwise the whole "
                "axis (zarr) or the library default (netCDF)."
            ),
        ),
    ] = None
    horizontal_shard_size: Annotated[
        int | None,
        common_conf_opt.ConfigOption(
            description=(
                "Zarr only: entries per shard along the horizontal axes, grouping whole "
                "chunks into one storage file each; must be a multiple of "
                "'horizontal_chunk_size'. Default (None): no sharding, one file per chunk."
            ),
        ),
    ] = None
    nc_title: Annotated[
        str,
        common_conf_opt.ConfigOption(description="Title attribute of the group's files."),
    ] = "ICON4Py Simulation"
    nc_comment: Annotated[
        str,
        common_conf_opt.ConfigOption(description="Comment attribute of the group's files."),
    ] = "ICON inspired code in Python and GT4Py"

    def __post_init__(self) -> None:
        if not isinstance(self.backend, OutputBackend):
            raise exceptions.InvalidConfigError(
                f"Invalid output 'backend': {self.backend!r}; must be an "
                f"'OutputBackend' member (strings are converted at the config-file "
                f"boundary only, see 'common.config.config_io')."
            )
        if not isinstance(self.mode, OutputMode):
            raise exceptions.InvalidConfigError(
                f"Invalid output 'mode': {self.mode!r}; must be an 'OutputMode' "
                f"member (strings are converted at the config-file boundary only, "
                f"see 'common.config.config_io')."
            )
        self._validate()

    @classmethod
    def __examples__(cls) -> Iterator[tuple[Self, type[Self]]]:
        """A valid field group for the configuration documentation (``config.config_doc``)."""
        yield (
            cls(
                basename="winds",
                variables=["eastward_wind", "northward_wind"],
                output_interval=time.NumTimeSteps(10),
            ),
            cls,
        )

    @property
    def block_alignment(self) -> int:
        """Granularity the distributed-mode rank-block size must be a multiple of.

        The shard (or chunk) size of the group's store layout; 1 when neither is
        configured (any block size aligns).
        """
        return self.horizontal_shard_size or self.horizontal_chunk_size or 1

    def _validate_horizontal_chunking(self) -> None:
        for name in ("horizontal_chunk_size", "horizontal_shard_size"):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 1
            ):
                raise exceptions.InvalidConfigError(
                    f"Invalid '{name}': must be a positive integer, got {value!r}."
                )
        if self.horizontal_shard_size is None:
            return
        if self.backend != OutputBackend.ZARR:
            raise exceptions.InvalidConfigError(
                "Invalid 'horizontal_shard_size': sharding is only supported by the 'zarr' backend."
            )
        if self.horizontal_chunk_size is None:
            raise exceptions.InvalidConfigError(
                "Invalid 'horizontal_shard_size': requires 'horizontal_chunk_size' "
                "(a shard groups whole chunks)."
            )
        if self.horizontal_shard_size % self.horizontal_chunk_size != 0:
            raise exceptions.InvalidConfigError(
                f"Invalid 'horizontal_shard_size': {self.horizontal_shard_size} is not "
                f"a multiple of 'horizontal_chunk_size' ({self.horizontal_chunk_size})."
            )

    def _validate_basename(self) -> None:
        if not self.basename:
            raise exceptions.InvalidConfigError("Output basename is missing.")
        if self.basename.startswith("/"):
            raise exceptions.InvalidConfigError(
                f"Basename may not be an absolute path: {self.basename}."
            )
        normalized = normalized_basename(self.basename)
        if normalized in {".", ".."} or normalized.startswith("../"):
            raise exceptions.InvalidConfigError(
                f"Invalid output 'basename': '{self.basename}' does not name a file below "
                f"the output directory."
            )
        # the file extension is derived from the backend (``generate_name``), so a
        # configured extension would silently end up inside the stem
        # (``a.nc_0001.zarr``); reject it to keep the basename backend-independent
        if any(self.basename.endswith(suffix) for suffix in FILE_SUFFIXES.values()):
            raise exceptions.InvalidConfigError(
                f"Invalid output 'basename': '{self.basename}' carries a file "
                f"extension; the extension is appended from the backend (files are "
                f"named '<basename>_0001{FILE_SUFFIXES[self.backend]}')."
            )

    def _validate(self) -> None:
        # bool is a subclass of int, but is not a valid interval
        if isinstance(self.output_interval, bool) or not isinstance(
            self.output_interval, OutputInterval
        ):
            raise exceptions.InvalidConfigError(
                f"Output interval must be of type {OutputInterval}: {self.output_interval!r}."
            )
        positive = (
            self.output_interval > time.RelativeTime(0)
            if isinstance(self.output_interval, time.RelativeTime)
            else self.output_interval > 0
        )
        if not positive:
            raise exceptions.InvalidConfigError(
                f"Output interval must be positive: {self.output_interval!r}."
            )
        if isinstance(self.timesteps_per_file, bool) or not isinstance(
            self.timesteps_per_file, int
        ):
            raise exceptions.InvalidConfigError(
                f"Invalid 'timesteps_per_file': must be an integer, got "
                f"{self.timesteps_per_file!r}."
            )
        if not self.variables:
            raise exceptions.InvalidConfigError("No variables provided for output.")
        if duplicates := {name for name in self.variables if self.variables.count(name) > 1}:
            raise exceptions.InvalidConfigError(
                f"Invalid 'variables': duplicated names: {', '.join(sorted(duplicates))}."
            )
        self._validate_horizontal_chunking()
        self._validate_basename()


def _validate_io_rank_count(count: int) -> None:
    # bool is a subclass of int, but is not a rank count
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise exceptions.InvalidConfigError(
            f"Invalid 'count' of dedicated IO ranks: must be a positive integer, got {count!r}."
        )


@dataclasses.dataclass(frozen=True, kw_only=True)
class IORanksPerNode:
    """
    Dedicated IO ranks on every node: the last ranks of each node write for the
    compute ranks of that node, so no output crosses nodes.

    Validated on construction.
    """

    count: Annotated[
        int,
        common_conf_opt.ConfigOption(
            description=(
                "Number of MPI ranks per node dedicated to output. Needs an MPI run with at "
                "least twice as many ranks on every node."
            ),
        ),
    ] = 1

    def __post_init__(self) -> None:
        _validate_io_rank_count(self.count)

    @classmethod
    def __examples__(cls) -> Iterator[tuple[Self, type[Self]]]:
        """One IO rank per node, for the configuration documentation."""
        yield cls(count=1), cls


@dataclasses.dataclass(frozen=True, kw_only=True)
class IORanksInTotal:
    """
    A total number of dedicated IO ranks, for fewer IO ranks than nodes: the last
    ranks of the nodes holding the most ranks write, so with as many tasks more than
    compute ranks, on nodes that also hold compute ranks, the surplus tasks do. A
    compute rank ships to an IO rank on its own node if there is one, otherwise to
    one on another node.

    Validated on construction.
    """

    count: Annotated[
        int,
        common_conf_opt.ConfigOption(
            description="Total number of MPI ranks dedicated to output.",
        ),
    ]

    def __post_init__(self) -> None:
        _validate_io_rank_count(self.count)

    @classmethod
    def __examples__(cls) -> Iterator[tuple[Self, type[Self]]]:
        """Two IO ranks in total, for the configuration documentation."""
        yield cls(count=2), cls


#: Which ranks of an MPI run are dedicated to output (see ``io_ranks.assign_io_ranks``).
#: A plain union, like ``OutputInterval``: ``IORanks | None`` is then itself a union,
#: which the configuration reader and the documentation generator handle.
IORanks: TypeAlias = IORanksPerNode | IORanksInTotal  # noqa: UP040

config_io.register_config_union(IORanks, {"per_node": IORanksPerNode, "total": IORanksInTotal})


@dataclasses.dataclass(frozen=True, kw_only=True)
class IOConfig:
    """
    Configuration of the output: the output directory, the field groups, the time
    coordinate of their files and the ranks dedicated to writing them.

    Validated on construction.
    """

    output_path: Annotated[
        pathlib.Path,
        common_conf_opt.ConfigOption(
            description=(
                "Output directory, the root of all field groups; relative to the working directory."
            ),
        ),
    ] = DEFAULT_OUTPUT_PATH
    field_groups: Annotated[
        list[FieldGroupIOConfig],
        common_conf_opt.ConfigOption(
            description=(
                "Output field groups; each group is written on its own schedule into its own "
                "file series, so the basenames must be unique."
            ),
        ),
    ]
    time_units: Annotated[
        str,
        common_conf_opt.ConfigOption(
            description=(
                "Unit of the time coordinate in the data files (the CF 'units' attribute of "
                "the time variable)."
            ),
        ),
    ] = cf_utils.DEFAULT_TIME_UNIT
    calendar: Annotated[
        str,
        common_conf_opt.ConfigOption(
            description="Calendar of the time coordinate in the data files.",
        ),
    ] = cf_utils.DEFAULT_CALENDAR
    io_ranks: Annotated[
        IORanks | None,
        common_conf_opt.ConfigOption(
            description=(
                "MPI ranks dedicated to output: 'type: per_node' for IO ranks on every node, "
                "'type: total' for a total number of them. The compute ranks ship their "
                "output fields to the IO ranks and continue while those write (see 'Dedicated "
                "IO ranks' in 'icon4py.model.common.io'). Left empty, the ranks running the "
                "model write themselves."
            ),
        ),
    ] = None

    def __post_init__(self) -> None:
        if not self.field_groups:
            raise exceptions.InvalidConfigError(
                "Invalid 'field_groups': at least one output field group is required."
            )
        # compared as paths: './winds' and 'winds' name the same file series
        basenames = [normalized_basename(group.basename) for group in self.field_groups]
        if duplicates := {name for name in basenames if basenames.count(name) > 1}:
            raise exceptions.InvalidConfigError(
                f"Invalid 'field_groups': basenames must be unique, duplicated: "
                f"{', '.join(sorted(duplicates))}."
            )

    @classmethod
    def __examples__(cls) -> Iterator[tuple[Self, type[Self]]]:
        """A valid output configuration for the configuration documentation."""
        yield (
            cls(
                output_path=pathlib.Path("output"),
                field_groups=[group for group, _ in FieldGroupIOConfig.__examples__()],
            ),
            cls,
        )


class OutputMonitor(Protocol):
    """The output monitor of a model run, whatever the ranks writing the files.

    Implemented by ``IOMonitor`` (the calling ranks write themselves) and by
    ``io_servers.IOClient`` (the compute ranks of a run with dedicated IO ranks ship
    their fields to those). Both must be called at every model step on every rank of
    the calling communicator (``store``) and closed once at the end.
    """

    config: IOConfig

    def store(self, fields: Mapping[str, field.Field], model_time: dt.datetime) -> None: ...

    def close(self) -> None: ...

    def variables_at_capture_time(self) -> set[str]: ...

    def report_timings(self) -> None: ...


# NOTE: temporary, replaced in parts 02 (collect) and 06 (io-config): a sink
# `component.Component`, with Input built from the config.
class IOMonitor:
    """
    Composite Monitor for all IO groups.

    Every field group writes its file series below the output directory of ``config``.
    In a distributed run (multi-rank ``process_props``) the decomposition info
    is required: each field group writes through the output distribution of its
    configured ``mode`` (see ``OutputMode``). ``store`` is then collective on the
    communicator in ``process_props``. A single-rank communicator writes the full state
    as is, unless the decomposition info says the local entries are not the
    undecomposed grid (``DecompositionInfo.is_identity``) -- a dedicated IO rank serving
    several compute ranks (``io_servers.IOServer``) then writes through the ``mode``'s
    distribution too.
    """

    def __init__(
        self,
        *,
        config: IOConfig,
        vertical_size: v_grid.VerticalGrid,
        horizontal_size: base.HorizontalGridSize,
        grid_file_name: pathlib.Path,
        grid_id: uuid.UUID,
        dtime: time.RelativeTime,
        process_props: decomposition.ProcessProperties,
        decomposition_info: decomposition.DecompositionInfo | None,
    ):
        self.config = config
        # ``grid_file_name`` is the source grid NetCDF, used solely to regenerate the UGRID
        # topology file (`_write_ugrid`); the grid identity comes from ``grid_id`` (the
        # ``Grid`` object), not from the file.
        # TODO(kotsaloscv): build the UGRID topology from ``Grid``/``GridGeometry`` so the
        # monitor no longer needs the source file path at all.
        self._grid_file = grid_file_name
        self._process_props = process_props
        self._decomposition_info = decomposition_info
        self._horizontal_size = horizontal_size
        self._output_path = config.output_path
        # Whether this (single) rank's state is the undecomposed grid, written as is. Not
        # so for a single dedicated IO rank serving several compute ranks
        # (``io_servers.IOServer``): its state is the whole grid in a permuted order,
        # written through the ``mode``'s distribution. Decided once: ``is_identity``
        # compares the whole global index.
        self._writes_undecomposed_state = process_props.is_single_rank() and (
            decomposition_info is None or decomposition_info.is_identity()
        )
        self._distributions: dict[tuple[OutputMode, int], distributed.OutputDistribution] = {}
        self._timings_logged = False
        self._initialize_output()
        self._group_monitors = [
            FieldGroupMonitor(
                config=conf,
                vertical=vertical_size,
                distribution=self._get_distribution(conf.mode, conf.block_alignment),
                process_props=self._process_props,
                grid_id=grid_id,
                output_path=self._output_path,
                dtime=dtime,
                time_units=config.time_units,
                calendar=config.calendar,
            )
            for conf in config.field_groups
        ]

    def _get_distribution(
        self, mode: OutputMode, block_alignment: int
    ) -> distributed.OutputDistribution:
        """Build (or reuse) the output distribution of a mode; shared between groups.

        Only the rank-block distribution depends on ``block_alignment`` (see
        ``RankBlockDistribution``); for other modes it is normalized to 1 so groups
        share one instance.
        """
        if self._writes_undecomposed_state or mode == OutputMode.GATHER:
            block_alignment = 1
        key = (mode, block_alignment)
        if key not in self._distributions:
            if self._writes_undecomposed_state:
                distribution: distributed.OutputDistribution = distributed.SingleNodeDistribution(
                    self._horizontal_size
                )
            elif self._decomposition_info is None:
                raise exceptions.InvalidConfigError(
                    "Output in a distributed run requires 'decomposition_info'."
                )
            elif mode == OutputMode.GATHER:
                distribution = distributed.GatherDistribution(
                    self._process_props, self._decomposition_info
                )
            else:
                distribution = distributed.RankBlockDistribution(
                    self._process_props, self._decomposition_info, block_alignment=block_alignment
                )
            self._distributions[key] = distribution
        return self._distributions[key]

    def _initialize_output(self) -> None:
        self._create_output_dir()
        self._write_ugrid()

    def _create_output_dir(self) -> None:
        # The directory may already exist: in the driver it is created upfront by
        # ``prepare_output_directory`` (which timestamps it if it already existed). Existing
        # *files* are kept safe though -- ``FieldGroupMonitor._init_dataset`` refuses to
        # overwrite an existing data file, so a rerun into a populated dir fails loudly.
        self._output_path.mkdir(parents=True, exist_ok=True)

    def _write_ugrid(self) -> None:
        # the UGRID file is derived from the (global) grid file, identical on all ranks:
        # written once by the root rank; the verdict is broadcast so all ranks raise
        # together instead of hanging in the next collective. The uxarray validation of
        # the patched mesh is not requested: it only checks the patching (covered by the
        # unit tests) and takes minutes on large grids while every other rank waits.
        failure: Exception | None = None
        if self._process_props.rank == 0:
            try:
                ugrid.IconUGridWriter(self._grid_file, self._output_path)()
            except Exception as err:
                failure = err
        message = str(failure) if failure is not None else None
        if not self._process_props.is_single_rank():
            message = self._process_props.comm.bcast(message, root=0)
        if message is not None:
            raise RuntimeError(
                f"Writing the UGRID topology file for '{self._grid_file}' failed: {message}"
            ) from failure

    @property
    def path(self) -> pathlib.Path:
        return self._output_path

    def store(self, fields: Mapping[str, field.Field], model_time: dt.datetime) -> None:
        for m in self._group_monitors:
            m.store(fields, model_time)

    def capture(
        self, state: Mapping[str, xr.DataArray], model_time: dt.datetime, groups: Sequence[int]
    ) -> None:
        """Write a capture step of the given field groups, their schedules aside.

        ``state`` holds the data arrays of the groups' fields (``io.utils.to_data_array``)
        and ``groups`` indexes ``config.field_groups``. The entry point of a dedicated IO
        rank (``io_servers.IOServer``): the compute ranks evaluate the schedules and
        ship exactly the capture steps, so every call is a capture. Not to be mixed
        with ``store`` on the same monitor.
        """
        for index in groups:
            self._group_monitors[index].capture(state, model_time)

    def close(self) -> None:
        """Close all field-group writers.

        No communication of its own, with one exception: closing a parallel netCDF file
        is collective. It is therefore safe after the IO-layer errors that raise on all
        ranks together (see e.g. ``FieldGroupMonitor._refuse_to_overwrite``), where the
        ranks still close in lockstep, but not after a failure of this rank alone: the
        other ranks are not at the close, and the rank has to abort the run instead (as
        a dedicated IO rank does, ``io_servers.IOServer.serve``).
        """
        for m in self._group_monitors:
            m.close()

    def variables_at_capture_time(self) -> set[str]:
        """The variables some field group captures at the current ``store`` call.

        Empty when no group captures. Pure (no counter changes) and identical on all
        ranks: callers may assemble exactly these variables, and nothing for steps
        nobody captures. ``store`` must still be called every step, since it advances
        the schedule counters.
        """
        return {
            name for m in self._group_monitors if m.at_capture_time() for name in m.config.variables
        }

    def report_timings(self) -> None:
        """Log the accumulated output overhead of this rank, per field group and phase.

        Deliberately communication-free: a reduction over the ranks would leave the
        surviving ranks blocked in a collective when one rank failed earlier, and
        timing output is not worth a hang. Every rank logs its own totals; whether
        the non-root lines appear is up to the logging configuration (the driver's
        ``ParallelLogger`` filter passes INFO records on the root rank only, so a
        default driver run reports the root's timings whatever the rank count).
        """
        if self._timings_logged:
            return
        self._timings_logged = True
        for m in self._group_monitors:
            log_phase_timings(
                f"group '{m.config.basename}'", m.phase_seconds, self._process_props.rank
            )


def generate_name(basename: str, counter: int, suffix: str) -> str:
    """File name numbered by the rollover counter, e.g. ``output_0001.zarr``."""
    return f"{basename}_{counter:0>4}{suffix}"


class FieldGroupMonitor:
    """
    Monitor for a group of fields.

    This monitor is responsible for storing a group of fields that are output at the same time intervals.

    With a multi-rank ``process_props``, construction is collective on its communicator
    (the file attributes are broadcast so all ranks carry identical values), just like
    ``store`` is.
    """

    def __init__(
        self,
        *,
        config: FieldGroupIOConfig,
        vertical: VerticalGrid,
        distribution: distributed.OutputDistribution,
        grid_id: uuid.UUID,
        dtime: time.RelativeTime,
        process_props: decomposition.ProcessProperties,
        output_path: pathlib.Path,
        time_units: str = cf_utils.DEFAULT_TIME_UNIT,
        calendar: str = cf_utils.DEFAULT_CALENDAR,
    ):
        self.config = config
        self._time_properties = writers.TimeProperties(time_units, calendar)
        self._vertical_size = vertical
        self._distribution = distribution
        self._process_props = process_props
        # TODO(halungge): 'history' is actually the path to the binary in ICON, not the
        #   output path
        history = output_path.absolute().as_posix() + " " + dt.datetime.now().isoformat()
        if not self._process_props.is_single_rank():
            # rank-local timestamps diverge; in parallel netCDF mode every rank writes
            # the global attributes (collective metadata operations), which requires
            # identical values on all ranks
            history = self._process_props.comm.bcast(history, root=0)
        self._global_attrs: GlobalFileAttributes = {
            "Conventions": "CF-1.7",  # TODO(halungge): check changelog? latest version is 1.11
            "title": config.nc_title,
            "comment": config.nc_comment,
            "institution": "ETH Zurich and MeteoSwiss",
            "source": "https://icon4py.github.io",
            "history": history,
            "references": "https://icon4py.github.io",
            "uuidOfHGrid": grid_id,
        }
        self._field_names = config.variables
        self._handle_output_path(output_path, config.basename)
        self._schedule = OutputSchedule(config.output_interval, dtime)
        self._file_counter = 0
        self._current_timesteps_in_file = 0
        self._dataset: writers.FieldWriter | None = None
        self._phase_seconds: dict[str, list[float]] = {PHASE_DISTRIBUTE: [], PHASE_WRITE: []}

    @property
    def output_path(self) -> pathlib.Path:
        return self._output_path

    def _handle_output_path(self, output_path: pathlib.Path, basename: str) -> None:
        file = output_path.joinpath(basename).absolute()
        path = file.parent
        path.mkdir(parents=True, exist_ok=True)
        self._output_path = path
        self._file_basename = file.name

    def _next_file_path(self) -> pathlib.Path:
        """Path of the file numbered by the current file counter."""
        filename = generate_name(
            self._file_basename, self._file_counter, FILE_SUFFIXES[self.config.backend]
        )
        return self._output_path.joinpath(filename)

    def _refuse_to_overwrite(self, filename_path: pathlib.Path) -> None:
        """Fail loudly, on every rank, if the next output file already exists.

        The per-run file counter restarts at 0, so file names (``..._0001.nc``) would
        collide with -- and silently overwrite -- output from a previous run sharing this
        directory. Refuse to overwrite so prior results are never lost. The check is
        collective: only the root rank looks at the filesystem and its verdict is
        broadcast, so all ranks raise together -- a root-only raise would leave the
        other ranks blocked in the next collective.
        TODO (jcanton): take care of this when implementing restart
        """
        file_exists = self._process_props.rank == 0 and filename_path.exists()
        if not self._process_props.is_single_rank():
            file_exists = self._process_props.comm.bcast(file_exists, root=0)
        if file_exists:
            raise exceptions.InvalidConfigError(
                f"Output file '{filename_path}' already exists; refusing to overwrite output "
                f"from a previous run. Use a fresh output directory."
            )

    def _init_dataset(self, vertical_params: v_grid.VerticalGrid) -> None:
        """Initialise the dataset with global attributes and dimensions.

        TODO(halungge): as long as we have no terrain it is probably ok to take vct_a as vertical
                          coordinate once there is terrain k-heights become [horizontal, vertical ] field

        """
        if self._dataset is not None:
            self._dataset.close()
        filename_path = self._next_file_path()
        df: writers.FieldWriter
        if self.config.backend == OutputBackend.NETCDF:
            df = netcdf_writers.NETCDFWriter(
                file_name=filename_path,
                vertical=vertical_params,
                horizontal=self._distribution.output_horizontal_size,
                time_properties=self._time_properties,
                global_attrs=self._global_attrs,
                rank_blocks=self._distribution.rank_blocks,
                process_props=self._process_props,
                horizontal_chunk_size=self.config.horizontal_chunk_size,
            )
        else:
            df = zarr_writers.ZarrWriter(
                file_name=filename_path,
                vertical=vertical_params,
                horizontal=self._distribution.output_horizontal_size,
                time_properties=self._time_properties,
                global_attrs=self._global_attrs,
                rank_blocks=self._distribution.rank_blocks,
                process_props=self._process_props,
                horizontal_chunk_size=self.config.horizontal_chunk_size,
                horizontal_shard_size=self.config.horizontal_shard_size,
            )
        df.initialize_dataset()
        self._dataset = df

    def store(self, fields: Mapping[str, field.Field], model_time: dt.datetime) -> None:
        """Pick the fields of this group to be written to disk.

        In a distributed run this is collective: every rank must call it at every step
        (the distribution communicates at capture steps). File and step counters advance
        identically on all ranks, including ranks that do not write.

        Args:
            fields: the model's fields, by variable name
            model_time: the current time step of the simulation
        """
        capture = self._schedule.at_capture_time()
        self._schedule.advance()
        if not capture:
            return
        # a field missing here is missing in the state: ``capture`` raises for it
        self.capture(
            {
                name: io_utils.to_data_array(fields[name], to_host=True)
                for name in self._field_names
                if name in fields
            },
            model_time,
        )

    def capture(self, state: Mapping[str, xr.DataArray], model_time: dt.datetime) -> None:
        """Write the group's fields of ``state`` as one time slice, the schedule aside.

        The capture-step part of ``store``, on the data arrays of the fields
        (``io.utils.to_data_array``); called directly by a dedicated IO rank, which
        receives exactly the capture steps as host buffers with their attributes (see
        ``IOMonitor.capture``). Same collectivity as ``store``.
        """
        # TODO(halungge): this should do a deep copy of the data once IO becomes
        #   asynchronous (the gather/halo-strip paths already copy, the single-node
        #   path writes synchronously before the state is mutated)
        try:
            state_to_store = {name: state[name] for name in self._field_names}
        except KeyError as e:
            log.error(f"Field '{e.args[0]}' is missing in state.")
            self.close()
            raise exceptions.IncompleteStateError(e.args[0]) from e

        log.info(f"Storing fields {state_to_store.keys()} at {model_time}")

        start = timeit.default_timer()
        prepared_state = self._distribution.prepare(state_to_store)
        self._phase_seconds[PHASE_DISTRIBUTE].append(timeit.default_timer() - start)

        new_file = self._do_initialize_new_file()
        if new_file:
            self._file_counter += 1
            self._refuse_to_overwrite(self._next_file_path())

        if self._distribution.writes_output:
            assert prepared_state is not None
            start = timeit.default_timer()
            if new_file:
                self._init_dataset(self._vertical_size)
            self._append_data(prepared_state, model_time)
            self._phase_seconds[PHASE_WRITE].append(timeit.default_timer() - start)

        self._update_current_file_count()
        if self._is_file_limit_reached():
            self.close()

    def _update_current_file_count(self) -> None:
        self._current_timesteps_in_file = self._current_timesteps_in_file + 1

    def _do_initialize_new_file(self) -> bool:
        return self._current_timesteps_in_file == 0

    def _is_file_limit_reached(self) -> bool:
        return 0 < self.config.timesteps_per_file == self._current_timesteps_in_file

    def _append_data(self, state_to_store: dict, model_time: dt.datetime) -> None:
        assert self._dataset is not None
        self._dataset.append(state_to_store, model_time)

    def at_capture_time(self) -> bool:
        """Whether the current ``store`` call is a capture step (pure, see ``OutputSchedule``)."""
        return self._schedule.at_capture_time()

    @property
    def phase_seconds(self) -> dict[str, list[float]]:
        """Per-phase wall-clock seconds of every capture step (output overhead)."""
        return self._phase_seconds

    def close(self) -> None:
        if self._dataset is not None:
            self._dataset.close()
        # reset unconditionally: gather-mode ranks without a writer must keep the same
        # counter values as the writing rank
        self._current_timesteps_in_file = 0
