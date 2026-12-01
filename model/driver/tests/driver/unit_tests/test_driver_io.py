# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for the driver-side IO bridge (``driver_io``), data-free on the simple grid."""

import dataclasses
import datetime
import pathlib
import uuid
from collections.abc import Mapping

import gt4py.next as gtx
import numpy as np
import pytest

import icon4py.model.common.exceptions as errors
from icon4py.model.common import dimension as dims, field, quantities as qty, states
from icon4py.model.common.decomposition import definitions as decomposition_defs
from icon4py.model.common.grid import base, vertical as v_grid
from icon4py.model.common.io import io as common_io, io_ranks as common_io_ranks, io_servers
from icon4py.model.common.utils import data_allocation as data_alloc
from icon4py.model.driver import config as driver_config, driver_diagnostics, driver_io
from icon4py.model.testing.fixtures import backend, backend_like, grid, grid_manager

from ..fixtures import ALL_OUTPUT_VARIABLES
from .test_driver_diagnostics import (
    StubStaticFields,
    make_diagnostic_state,
    uniform_prognostic_state,
)


def rainfall_fields(grid: base.Grid, backend: gtx.typing.Backend | None) -> dict[str, field.Field]:
    """The physics diagnostics of a run with a rainfall flux, as the physics driver offers them."""
    return {"rainfall_flux": field.Field(qty.RainfallFluxOnCellK, _zero_cell_k(grid, backend))}


def _zero_cell_k(grid: base.Grid, backend: gtx.typing.Backend | None) -> gtx.Field:
    return data_alloc.zero_field(grid, dims.CellDim, dims.KDim, allocator=backend)


def test_create_io_monitor_passes_the_io_config(
    grid: base.Grid, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``IOMonitor`` is replaced by a recorder so the test needs no real grid file."""
    recorded: dict[str, object] = {}

    class _RecordingMonitor:
        def __init__(
            self,
            *,
            config: common_io.IOConfig,
            vertical_size: v_grid.VerticalGrid,
            horizontal_size: base.HorizontalGridSize,
            grid_file_name: pathlib.Path,
            grid_id: uuid.UUID,
            dtime: datetime.timedelta,
            process_props: decomposition_defs.ProcessProperties,
            decomposition_info: decomposition_defs.DecompositionInfo | None,
        ) -> None:
            recorded["config"] = config
            recorded["grid_file_name"] = grid_file_name
            recorded["grid_id"] = grid_id

    monkeypatch.setattr(common_io, "IOMonitor", _RecordingMonitor)
    io_config = common_io.IOConfig(
        output_path=tmp_path,
        field_groups=[common_io.FieldGroupIOConfig(basename="a", variables=["air_density"])],
    )

    driver_io.create_io_monitor(
        io_config=io_config,
        grid_file_path=tmp_path / "grid.nc",
        grid=grid,
        vertical_grid=None,  # type: ignore[arg-type] # not used by the recorder
        dtime=datetime.timedelta(seconds=1),
        decomposition_info=None,
        rank_roles=common_io_ranks.NoIORanks(decomposition_defs.SingleNodeProcessProperties()),
    )

    # the configuration carries the output directory
    assert recorded["config"] is io_config
    assert recorded["grid_file_name"] == tmp_path / "grid.nc"
    # the string grid id is converted to a UUID at the IO boundary
    assert recorded["grid_id"] == uuid.UUID(grid.id)


def test_create_io_monitor_builds_a_client_with_io_ranks(
    grid: base.Grid, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With dedicated IO ranks the compute side gets an ``IOClient`` on the intercomm.

    ``IOClient`` is replaced by a recorder (its construction sends the setup); the
    configuration handed to it is the one ``IOMonitor`` would get.
    """
    recorded: dict[str, object] = {}

    class _RecordingClient:
        def __init__(
            self,
            *,
            config: common_io.IOConfig,
            dtime: datetime.timedelta,
            grid_id: uuid.UUID,
            horizontal_size: base.HorizontalGridSize,
            decomposition_info: decomposition_defs.DecompositionInfo,
            intercomm: object,
            io_rank: int,
        ) -> None:
            recorded["config"] = config
            recorded["grid_id"] = grid_id
            recorded["horizontal_size"] = horizontal_size
            recorded["intercomm"] = intercomm
            recorded["decomposition_info"] = decomposition_info
            recorded["io_rank"] = io_rank

    monkeypatch.setattr(io_servers, "IOClient", _RecordingClient)
    intercomm = object()
    io_ranks = common_io_ranks.IORankSplit(
        run_props=decomposition_defs.SingleNodeProcessProperties(),
        assignment=common_io_ranks.assign_io_ranks_per_node([0, 0], 1),
        is_io_rank=False,
        process_props=decomposition_defs.SingleNodeProcessProperties(),  # type: ignore[arg-type]  # stand-in for the compute communicator
        intercomm=intercomm,  # type: ignore[arg-type]  # not used by the recorder
        io_rank=3,
        served_compute_ranks=(),
    )
    # a decomposed rank: two halo entries past the owned ones on every dimension
    owned_counts = {dims.CellDim: 5, dims.EdgeDim: 7, dims.VertexDim: 3}
    decomposition_info = decomposition_defs.DecompositionInfo()
    for dim, owned in owned_counts.items():
        owner_mask = np.asarray([True] * owned + [False, False])
        decomposition_info.set_dimension(
            dim,
            np.arange(owned + 2, dtype=np.int64),
            owner_mask,
            np.where(
                owner_mask,
                decomposition_defs.DecompositionFlag.OWNED.value,
                decomposition_defs.DecompositionFlag.FIRST_HALO_LEVEL.value,
            ),
        )
    io_config = common_io.IOConfig(
        output_path=tmp_path,
        field_groups=[common_io.FieldGroupIOConfig(basename="a", variables=["air_density"])],
        io_ranks=common_io.IORanksPerNode(count=1),
    )

    io_monitor = driver_io.create_io_monitor(
        io_config=io_config,
        grid_file_path=tmp_path / "grid.nc",
        grid=grid,
        vertical_grid=None,  # type: ignore[arg-type] # not used by the recorder
        dtime=datetime.timedelta(seconds=1),
        decomposition_info=decomposition_info,
        rank_roles=io_ranks,
    )
    assert isinstance(io_monitor, _RecordingClient)
    assert recorded["config"] is io_config
    assert recorded["grid_id"] == uuid.UUID(grid.id)
    # the IO rank gets the undecomposed sizes (the owned entries over the compute
    # ranks), not this rank's halo-including grid sizes, which differ between ranks
    assert recorded["horizontal_size"] == base.HorizontalGridSize(
        num_cells=5, num_edges=7, num_vertices=3
    )
    assert recorded["horizontal_size"] != grid.config.horizontal_config
    assert recorded["intercomm"] is intercomm
    assert recorded["decomposition_info"] is decomposition_info
    # the client ships to the IO rank the split assigned to this compute rank
    assert recorded["io_rank"] == 3

    with pytest.raises(ValueError, match="requires 'decomposition_info'"):
        driver_io.create_io_monitor(
            io_config=io_config,
            grid_file_path=tmp_path / "grid.nc",
            grid=grid,
            vertical_grid=None,  # type: ignore[arg-type] # not used by the recorder
            dtime=datetime.timedelta(seconds=1),
            decomposition_info=None,
            rank_roles=io_ranks,
        )
    # the monitor is the compute ranks' side: an IO rank has no IO rank to ship to
    with pytest.raises(ValueError, match="this rank is an IO rank"):
        driver_io.create_io_monitor(
            io_config=io_config,
            grid_file_path=tmp_path / "grid.nc",
            grid=grid,
            vertical_grid=None,  # type: ignore[arg-type] # not used by the recorder
            dtime=datetime.timedelta(seconds=1),
            decomposition_info=decomposition_info,
            rank_roles=dataclasses.replace(io_ranks, is_io_rank=True, io_rank=None),
        )


@pytest.mark.parametrize(
    "rank_roles",
    [
        common_io_ranks.NoIORanks(decomposition_defs.SingleNodeProcessProperties()),
        common_io_ranks.IORankSplit(
            run_props=decomposition_defs.SingleNodeProcessProperties(),
            assignment=common_io_ranks.assign_io_ranks_per_node([0, 0], 1),
            is_io_rank=False,
            process_props=decomposition_defs.SingleNodeProcessProperties(),  # type: ignore[arg-type]  # stand-in for the compute communicator
            intercomm=object(),  # type: ignore[arg-type]  # not used
            io_rank=0,
            served_compute_ranks=(),
        ),
    ],
    ids=["no-io-ranks", "compute-rank"],
)
def test_run_io_server_runs_on_io_ranks_only(
    rank_roles: common_io_ranks.RankRoles, tmp_path: pathlib.Path
) -> None:
    config = driver_config.read_experiment_config_from_yaml(
        pathlib.Path(__file__).parent / "data" / "test_config.yml"
    )
    with pytest.raises(ValueError, match="runs on dedicated IO ranks"):
        driver_io.run_io_server(
            config=config, grid_file_path=tmp_path / "grid.nc", rank_roles=rank_roles
        )


def _io_config(*groups: tuple[str, list[str]]) -> common_io.IOConfig:
    return common_io.IOConfig(
        field_groups=[
            common_io.FieldGroupIOConfig(basename=basename, variables=variables)
            for basename, variables in groups
        ]
    )


def _assembler(
    grid: base.Grid,
    backend: gtx.typing.Backend | None,
    io_config: common_io.IOConfig,
    *,
    tracer_config: states.TracerConfig | None = None,
    physics_fields: Mapping[str, field.Field] | None = None,
) -> driver_io.OutputStateAssembler:
    return driver_io.OutputStateAssembler(
        io_config=io_config,
        grid=grid,
        backend=backend,
        static_field_factories=StubStaticFields(grid, backend),  # type: ignore[arg-type]  # stand-in serving the static fields
        tracer_config=tracer_config,
        physics_fields=physics_fields,
    )


def test_available_variables_are_the_prognostics_and_diagnostics(
    grid: base.Grid, backend: gtx.typing.Backend | None
) -> None:
    assembler = _assembler(grid, backend, _io_config(("prognostics", ["air_density"])))
    assert assembler.available_variables == set(ALL_OUTPUT_VARIABLES)


def test_available_variables_include_the_active_tracers(
    grid: base.Grid, backend: gtx.typing.Backend | None
) -> None:
    assembler = _assembler(
        grid,
        backend,
        _io_config(("moisture", ["specific_humidity"])),
        tracer_config=states.TracerConfig(qv=True, qc=True),
    )
    assert assembler.available_variables == {
        *ALL_OUTPUT_VARIABLES,
        "specific_humidity",
        "specific_cloud_content",
    }


def test_available_variables_include_the_physics_diagnostic_outputs(
    grid: base.Grid, backend: gtx.typing.Backend | None
) -> None:
    assembler = _assembler(
        grid,
        backend,
        _io_config(("precipitation", ["rainfall_flux"])),
        physics_fields=rainfall_fields(grid, backend),
    )
    assert assembler.available_variables == {*ALL_OUTPUT_VARIABLES, "rainfall_flux"}


def test_validate_output_variables_rejects_unknown_names() -> None:
    io_config = _io_config(("winds", ["eastward_wind", "foo", "bar"]))
    sources = driver_io.output_variable_sources(tracer_config=None, physics_fields={})
    with pytest.raises(errors.InvalidConfigError, match="field group 'winds': bar, foo") as err:
        driver_io.validate_output_variables(io_config, sources)
    # the message tells the user what is available
    assert "air_density" in str(err.value)


def test_validate_output_variables_rejects_ambiguous_names_only_when_requested(
    grid: base.Grid,
    backend: gtx.typing.Backend | None,
) -> None:
    # a physics output whose standard name is a prognostic variable name
    clashing = {"air_density": field.Field(qty.RhoOnCellK, _zero_cell_k(grid, backend))}
    sources = driver_io.output_variable_sources(tracer_config=None, physics_fields=clashing)
    assert sources["air_density"] == ["prognostic", "physics"]

    driver_io.validate_output_variables(
        _io_config(("exner", ["dimensionless_exner_function"])), sources
    )
    with pytest.raises(errors.InvalidConfigError, match="ambiguous: provided by the prognostic"):
        driver_io.validate_output_variables(_io_config(("rho", ["air_density"])), sources)


def test_assembler_rejects_unknown_variables_at_setup(
    grid: base.Grid, backend: gtx.typing.Backend | None
) -> None:
    # no tracer is active, so the specific humidity is not an output variable of this run
    with pytest.raises(
        errors.InvalidConfigError, match="field group 'moisture': specific_humidity"
    ):
        _assembler(grid, backend, _io_config(("moisture", ["specific_humidity"])))


def test_assembler_assembles_only_the_requested_variables(
    grid: base.Grid, backend: gtx.typing.Backend | None
) -> None:
    prognostic_state = uniform_prognostic_state(grid, backend)
    tracer_state = states.TracerState(
        qv=field.Field(
            qty.QvOnCellK,
            data_alloc.constant_field(grid, 0.01, dims.CellDim, dims.KDim, allocator=backend),
        )
    )
    requested = {
        "air_density",
        "specific_humidity",
        "rainfall_flux",
        "air_pressure_at_ground_level",
    }
    assembler = _assembler(
        grid,
        backend,
        _io_config(
            ("prognostics", ["air_density", "eastward_wind", "air_pressure_at_ground_level"]),
            ("moisture", ["specific_humidity", "rainfall_flux"]),
        ),
        tracer_config=states.TracerConfig(qv=True),
        physics_fields=rainfall_fields(grid, backend),
    )

    diagnostic_state = make_diagnostic_state(grid, backend)
    state = assembler.assemble(requested, prognostic_state, tracer_state, diagnostic_state)
    assert set(state) == requested
    for name, field_ in state.items():
        assert field_.quantity.standard_name == name
    assert state["specific_humidity"] is tracer_state.qv

    winds = assembler.assemble({"eastward_wind"}, prognostic_state, tracer_state, diagnostic_state)
    assert set(winds) == {"eastward_wind"}
    # the diagnostics are computed into the driver's diagnostic state
    assert winds["eastward_wind"] is diagnostic_state.u


def test_assembler_builds_no_diagnostics_computer_without_diagnostics(
    grid: base.Grid, backend: gtx.typing.Backend | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _Unexpected:
        def __init__(self, **kwargs: object) -> None:
            raise AssertionError("no diagnostic is requested: the computer must not be built")

    monkeypatch.setattr(driver_diagnostics, "DiagnosticsComputer", _Unexpected)
    _assembler(grid, backend, _io_config(("prognostics", ["air_density", "normal_velocity"])))
