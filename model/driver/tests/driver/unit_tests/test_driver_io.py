# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for the driver-side IO bridge (``driver_io``), data-free on the simple grid."""

import datetime
import pathlib
import uuid

import gt4py.next as gtx
import pytest

import icon4py.model.common.exceptions as errors
from icon4py.model.common import (
    dimension as dims,
    field,
    quantities as qty,
    quantity,
    state,
    states,
)
from icon4py.model.common.decomposition import definitions as decomposition_defs
from icon4py.model.common.grid import base, vertical as v_grid
from icon4py.model.common.io import io as common_io
from icon4py.model.common.utils import data_allocation as data_alloc
from icon4py.model.driver import driver_diagnostics, driver_io
from icon4py.model.testing.fixtures import backend, backend_like, grid, grid_manager

from ..fixtures import ALL_OUTPUT_QUANTITIES
from .test_driver_diagnostics import (
    StubStaticFields,
    make_diagnostic_state,
    uniform_prognostic_state,
)


class RainfallOutput(state.State):
    """A physics process output: a diagnostic, and a tendency, which is not an output variable."""

    rainfall_flux: field.Field[qty.RainfallFluxOnCellK]
    tend_qv: field.Field[qty.TendencyOfQvOnCellK]


class RhoOutput(state.State):
    rho: field.Field[qty.RhoOnCellK]


class TwiceRainfallOutput(state.State):
    rainfall_flux: field.Field[qty.RainfallFluxOnCellK]
    rainfall_flux_again: field.Field[qty.RainfallFluxOnCellK]


class AirDensityAtCells(
    quantity.Quantity,
    standard_name="air_density",
    units="kg m-3",
    dims=(dims.CellDim, dims.KDim),
): ...


class OtherRhoOutput(state.State):
    rho: field.Field[AirDensityAtCells]


def rainfall_output(grid: base.Grid, backend: gtx.typing.Backend | None) -> RainfallOutput:
    return state.allocate(RainfallOutput, grid, backend)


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
        process_props=decomposition_defs.SingleNodeProcessProperties(),
        decomposition_info=None,
    )

    # the configuration carries the output directory
    assert recorded["config"] is io_config
    assert recorded["grid_file_name"] == tmp_path / "grid.nc"
    # the string grid id is converted to a UUID at the IO boundary
    assert recorded["grid_id"] == uuid.UUID(grid.id)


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
    physics_outputs: tuple[state.State, ...] = (),
) -> driver_io.OutputStateAssembler:
    return driver_io.OutputStateAssembler(
        io_config=io_config,
        grid=grid,
        backend=backend,
        static_field_factories=StubStaticFields(grid, backend),  # type: ignore[arg-type]  # stand-in serving the static fields
        tracer_config=tracer_config,
        physics_outputs=physics_outputs,
    )


def test_available_variables_are_the_prognostics_and_diagnostics(
    grid: base.Grid, backend: gtx.typing.Backend | None
) -> None:
    assembler = _assembler(grid, backend, _io_config(("prognostics", ["air_density"])))
    assert assembler.available_variables == set(ALL_OUTPUT_QUANTITIES)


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
        *ALL_OUTPUT_QUANTITIES,
        qty.QvOnCellK,
        qty.QcOnCellK,
    }


def test_available_variables_include_the_physics_diagnostic_outputs(
    grid: base.Grid, backend: gtx.typing.Backend | None
) -> None:
    assembler = _assembler(
        grid,
        backend,
        _io_config(("precipitation", ["rainfall_flux"])),
        physics_outputs=(rainfall_output(grid, backend),),
    )
    assert assembler.available_variables == {*ALL_OUTPUT_QUANTITIES, qty.RainfallFluxOnCellK}


def test_resolve_output_variables_rejects_unknown_names() -> None:
    io_config = _io_config(("winds", ["eastward_wind", "foo", "bar"]))
    sources = driver_io.output_variable_sources(tracer_config=None, physics_output_classes=())
    with pytest.raises(errors.InvalidConfigError, match="field group 'winds': bar, foo") as err:
        driver_io.resolve_output_variables(io_config, sources)
    # the message tells the user what is available
    assert "air_density" in str(err.value)


def test_resolve_output_variables_rejects_ambiguous_names_only_when_requested() -> None:
    # a physics output of a prognostic quantity
    sources = driver_io.output_variable_sources(
        tracer_config=None, physics_output_classes=(RhoOutput,)
    )
    assert sources[qty.RhoOnCellK] == ["prognostic", "RhoOutput"]

    assert driver_io.resolve_output_variables(
        _io_config(("exner", ["dimensionless_exner_function"])), sources
    ) == {"dimensionless_exner_function": qty.ExnerOnCellK}
    with pytest.raises(errors.InvalidConfigError, match="ambiguous: provided by the prognostic"):
        driver_io.resolve_output_variables(_io_config(("rho", ["air_density"])), sources)


def test_resolve_output_variables_rejects_a_name_two_quantities_share() -> None:
    sources = driver_io.output_variable_sources(
        tracer_config=None, physics_output_classes=(OtherRhoOutput,)
    )
    with pytest.raises(errors.InvalidConfigError, match="ambiguous: provided by the prognostic"):
        driver_io.resolve_output_variables(_io_config(("rho", ["air_density"])), sources)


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
    rainfall = rainfall_output(grid, backend)
    assembler = _assembler(
        grid,
        backend,
        _io_config(
            ("prognostics", ["air_density", "eastward_wind", "air_pressure_at_ground_level"]),
            ("moisture", ["specific_humidity", "rainfall_flux"]),
        ),
        tracer_config=states.TracerConfig(qv=True),
        physics_outputs=(rainfall,),
    )

    diagnostic_state = make_diagnostic_state(grid, backend)
    state = assembler.assemble(requested, prognostic_state, tracer_state, diagnostic_state)
    assert set(state) == requested
    for name, field_ in state.items():
        assert field_.quantity.standard_name == name
    assert state["specific_humidity"] is tracer_state.qv
    assert state["rainfall_flux"] is rainfall.rainfall_flux

    winds = assembler.assemble({"eastward_wind"}, prognostic_state, tracer_state, diagnostic_state)
    assert set(winds) == {"eastward_wind"}
    # the diagnostics are computed into the driver's diagnostic state
    assert winds["eastward_wind"] is diagnostic_state.u


def test_variable_of_two_physics_outputs_is_rejected_at_init(
    grid: base.Grid, backend: gtx.typing.Backend | None
) -> None:
    with pytest.raises(errors.InvalidConfigError, match=r"'rainfall_flux' .* ambiguous"):
        _assembler(
            grid,
            backend,
            _io_config(("rain", ["rainfall_flux"])),
            physics_outputs=(rainfall_output(grid, backend), rainfall_output(grid, backend)),
        )


def test_variable_twice_in_one_physics_output_is_rejected_at_init(
    grid: base.Grid, backend: gtx.typing.Backend | None
) -> None:
    with pytest.raises(errors.InvalidConfigError, match=r"'rainfall_flux' .* ambiguous"):
        _assembler(
            grid,
            backend,
            _io_config(("rain", ["rainfall_flux"])),
            physics_outputs=(state.allocate(TwiceRainfallOutput, grid, backend),),
        )


def test_assembler_rejects_a_requested_variable_without_a_field(
    grid: base.Grid, backend: gtx.typing.Backend | None
) -> None:
    assembler = _assembler(
        grid,
        backend,
        _io_config(("moisture", ["specific_humidity"])),
        tracer_config=states.TracerConfig(qv=True),
    )

    with pytest.raises(state.MissingInput, match="specific_humidity"):
        assembler.assemble(
            {"specific_humidity"},
            uniform_prognostic_state(grid, backend),
            states.TracerState(),
            make_diagnostic_state(grid, backend),
        )


def test_assembler_builds_no_diagnostics_computer_without_diagnostics(
    grid: base.Grid, backend: gtx.typing.Backend | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _Unexpected:
        def __init__(self, **kwargs: object) -> None:
            raise AssertionError("no diagnostic is requested: the computer must not be built")

    monkeypatch.setattr(driver_diagnostics, "DiagnosticsComputer", _Unexpected)
    _assembler(grid, backend, _io_config(("prognostics", ["air_density", "normal_velocity"])))
