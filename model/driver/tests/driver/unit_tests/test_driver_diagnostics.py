# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause


"""Unit tests for the output diagnostics (``driver_diagnostics``), data-free on the simple grid."""

from collections.abc import Mapping

import gt4py.next as gtx
import gt4py.next.typing as gtx_typing
import numpy as np
import pytest
import xarray as xr

from icon4py.model.common import (
    dimension as dims,
    field,
    model_backends,
    quantities as qty,
    state,
    states,
)
from icon4py.model.common.grid import base
from icon4py.model.common.interpolation import interpolation_attributes as intp_attr
from icon4py.model.common.io import utils as io_utils
from icon4py.model.common.metrics import metrics_attributes as metrics_attr
from icon4py.model.common.utils import data_allocation as data_alloc
from icon4py.model.driver import driver_diagnostics, driver_output_sources as output_sources
from icon4py.model.testing import test_utils
from icon4py.model.testing.fixtures import backend, backend_allocator, grid, grid_manager


def _dataarrays(fields: Mapping[str, field.Field]) -> dict[str, xr.DataArray]:
    """The fields as IO writes them."""
    return {name: io_utils.to_data_array(field_, to_host=True) for name, field_ in fields.items()}


#: Uniform wind-program inputs: with constant ``vn`` and RBF coefficients the reconstructed
#: cell winds are the coefficient times ``vn``, summed over the C2E2C2E neighbors.
VN = 10.0
RBF_COEFF_C1 = 0.1
RBF_COEFF_C2 = 0.2


class _StubFieldSource:
    """Minimal FieldSource stand-in: serves pre-built fields by name."""

    def __init__(self, fields: dict[str, gtx.Field]) -> None:
        self._fields = fields

    def get(self, name: str) -> gtx.Field:
        return self._fields[name]


class StubStaticFields:
    """The two field sources the diagnostics computer reads its static inputs from."""

    def __init__(self, grid: base.Grid, backend_allocator: gtx_typing.Allocator) -> None:
        self.metrics = _StubFieldSource(
            {
                metrics_attr.DDQZ_Z_FULL: data_alloc.constant_field(
                    grid,
                    100.0,
                    dims.CellDim,
                    dims.KDim,
                    allocator=backend_allocator,
                ),
            }
        )
        self.interpolation = _StubFieldSource(
            {
                intp_attr.RBF_VEC_COEFF_C1: data_alloc.constant_field(
                    grid,
                    RBF_COEFF_C1,
                    dims.CellDim,
                    dims.C2E2C2EDim,
                    allocator=backend_allocator,
                ),
                intp_attr.RBF_VEC_COEFF_C2: data_alloc.constant_field(
                    grid,
                    RBF_COEFF_C2,
                    dims.CellDim,
                    dims.C2E2C2EDim,
                    allocator=backend_allocator,
                ),
            }
        )


def _diagnostics_computer(
    grid: base.Grid,
    backend: model_backends.BackendLike,
    backend_allocator: gtx_typing.Allocator,
    variables: list[str],
) -> driver_diagnostics.DiagnosticsComputer:
    static = StubStaticFields(grid, backend_allocator)
    return driver_diagnostics.DiagnosticsComputer(
        grid=grid,
        backend=backend,
        variables=variables,
        metrics=static.metrics,  # type: ignore[arg-type]  # stand-in serving the static fields
        interpolation=static.interpolation,  # type: ignore[arg-type]  # stand-in serving the static fields
    )


def make_diagnostic_state(
    grid: base.Grid, backend_allocator: gtx_typing.Allocator
) -> states.Diagnostics:
    """The driver's diagnostic state the output diagnostics are computed into."""
    return state.allocate(states.Diagnostics, grid, backend_allocator)


def uniform_prognostic_state(
    grid: base.Grid, backend_allocator: gtx_typing.Allocator
) -> states.PrognosticState:
    """A thermodynamically plausible uniform state (the zero state gives no pressure)."""
    values = {"rho": 1.2, "w": 0.5, "vn": VN, "exner": 0.95, "theta_v": 300.0}
    return state.allocate(
        states.PrognosticState,
        grid,
        backend_allocator,
        fill=lambda name, _: values[name],
    )


def test_diagnostic_data_is_host_numpy(
    grid: base.Grid,
    backend: model_backends.BackendLike,
    backend_allocator: gtx_typing.Allocator,
) -> None:
    """
    The diagnostic fields come from the (device-resident, on GPU backends) buffers of the
    driver's diagnostics; assembling them must land host numpy arrays.
    """
    diagnostic_state = state.allocate(states.Diagnostics, grid, backend_allocator)
    some_state = _dataarrays(output_sources.by_standard_name(diagnostic_state))
    assert some_state
    for da in some_state.values():
        assert isinstance(da.data, np.ndarray)


def test_diagnostics_computer_returns_only_the_requested_variables(
    grid: base.Grid,
    backend: model_backends.BackendLike,
    backend_allocator: gtx_typing.Allocator,
) -> None:
    computer = _diagnostics_computer(
        grid,
        backend,
        backend_allocator,
        [driver_diagnostics.PRESSURE, driver_diagnostics.EASTWARD_WIND],
    )
    prognostic_state = uniform_prognostic_state(grid, backend_allocator)
    diagnostic_state = make_diagnostic_state(grid, backend_allocator)

    fields = computer.compute(
        prognostic_state, states.TracerState(), diagnostic_state, [driver_diagnostics.PRESSURE]
    )
    assert set(fields) == {driver_diagnostics.PRESSURE}
    assert fields[driver_diagnostics.PRESSURE] is diagnostic_state.pressure
    assert (fields[driver_diagnostics.PRESSURE].asnumpy() > 0.0).all()
    # the wind program did not run: the diagnostic state's winds are untouched
    assert not diagnostic_state.u.asnumpy().any()

    with pytest.raises(
        ValueError, match=f"not configured for this computer: {driver_diagnostics.TEMPERATURE}"
    ):
        computer.compute(
            prognostic_state,
            states.TracerState(),
            diagnostic_state,
            [driver_diagnostics.TEMPERATURE],
        )


def test_diagnostics_computer_winds(
    grid: base.Grid,
    backend: model_backends.BackendLike,
    backend_allocator: gtx_typing.Allocator,
) -> None:
    """Constant ``vn`` and coefficients: each wind is their product summed over the neighbors."""
    requested = [driver_diagnostics.EASTWARD_WIND, driver_diagnostics.NORTHWARD_WIND]
    fields = _diagnostics_computer(grid, backend, backend_allocator, requested).compute(
        uniform_prognostic_state(grid, backend_allocator),
        states.TracerState(),
        make_diagnostic_state(grid, backend_allocator),
        requested,
    )
    neighbors = grid.get_connectivity(dims.C2E2C2E).asnumpy().shape[1]
    test_utils.assert_dallclose(
        fields[driver_diagnostics.EASTWARD_WIND].asnumpy(), neighbors * RBF_COEFF_C1 * VN
    )
    test_utils.assert_dallclose(
        fields[driver_diagnostics.NORTHWARD_WIND].asnumpy(), neighbors * RBF_COEFF_C2 * VN
    )


def test_diagnostics_computer_rejects_unknown_variables(
    grid: base.Grid,
    backend: model_backends.BackendLike,
    backend_allocator: gtx_typing.Allocator,
) -> None:
    with pytest.raises(ValueError, match="Unknown diagnostic output variables: foo"):
        _diagnostics_computer(grid, backend, backend_allocator, ["foo"])


def test_diagnostics_computer_surface_pressure(
    grid: base.Grid,
    backend: model_backends.BackendLike,
    backend_allocator: gtx_typing.Allocator,
) -> None:
    """The surface pressure is a cell field: the bottom half-level row of the pressure program."""
    requested = [driver_diagnostics.PRESSURE, driver_diagnostics.SURFACE_PRESSURE]
    computer = _diagnostics_computer(grid, backend, backend_allocator, requested)
    diagnostic_state = make_diagnostic_state(grid, backend_allocator)

    fields = computer.compute(
        uniform_prognostic_state(grid, backend_allocator),
        states.TracerState(),
        diagnostic_state,
        requested,
    )

    surface_pressure = fields[driver_diagnostics.SURFACE_PRESSURE]
    assert surface_pressure.quantity is qty.SurfacePressureOnCell
    assert surface_pressure.domain.dims == (dims.CellDim,)
    assert surface_pressure.asnumpy().shape == (grid.num_cells,)
    test_utils.assert_dallclose(
        surface_pressure.asnumpy(), diagnostic_state.pressure_ifc.asnumpy()[:, -1]
    )
    # hydrostatic: the surface pressure exceeds the pressure of the lowest model level
    assert (surface_pressure.asnumpy() > fields[driver_diagnostics.PRESSURE].asnumpy()[:, -1]).all()
    # the surface pressure alone also runs the temperature and pressure programs
    alone = _diagnostics_computer(
        grid, backend, backend_allocator, [driver_diagnostics.SURFACE_PRESSURE]
    ).compute(
        uniform_prognostic_state(grid, backend_allocator),
        states.TracerState(),
        make_diagnostic_state(grid, backend_allocator),
        [driver_diagnostics.SURFACE_PRESSURE],
    )
    assert set(alone) == {driver_diagnostics.SURFACE_PRESSURE}
    test_utils.assert_dallclose(
        alone[driver_diagnostics.SURFACE_PRESSURE].asnumpy(), surface_pressure.asnumpy()
    )
    # a view of the bottom row of the half-level pressure, not a copy: a write to it shows
    diagnostic_state.pressure_ifc.ndarray[:, -1] = 1.0  # type: ignore[index]  # NDArrayObject declares no __setitem__
    np.testing.assert_array_equal(surface_pressure.asnumpy(), 1.0)


def test_diagnostics_computer_runs_only_the_programs_of_the_requested_variables(
    grid: base.Grid,
    backend: model_backends.BackendLike,
    backend_allocator: gtx_typing.Allocator,
) -> None:
    """A call for the winds does not run the pressure program."""
    computer = _diagnostics_computer(
        grid,
        backend,
        backend_allocator,
        [driver_diagnostics.EASTWARD_WIND, driver_diagnostics.SURFACE_PRESSURE],
    )
    diagnostic_state = make_diagnostic_state(grid, backend_allocator)

    fields = computer.compute(
        uniform_prognostic_state(grid, backend_allocator),
        states.TracerState(),
        diagnostic_state,
        [driver_diagnostics.EASTWARD_WIND],
    )

    assert set(fields) == {driver_diagnostics.EASTWARD_WIND}
    assert not diagnostic_state.pressure_ifc.asnumpy().any()


def test_diagnostics_computer_uses_the_active_tracers(
    grid: base.Grid,
    backend: model_backends.BackendLike,
    backend_allocator: gtx_typing.Allocator,
) -> None:
    """Moist air: the temperature falls below the virtual temperature; dry air: they agree."""
    requested = [driver_diagnostics.TEMPERATURE, driver_diagnostics.VIRTUAL_TEMPERATURE]
    computer = _diagnostics_computer(grid, backend, backend_allocator, requested)
    prognostic_state = uniform_prognostic_state(grid, backend_allocator)
    diagnostic_state = make_diagnostic_state(grid, backend_allocator)

    dry = computer.compute(prognostic_state, states.TracerState(), diagnostic_state, requested)
    test_utils.assert_dallclose(
        dry[driver_diagnostics.TEMPERATURE].asnumpy(),
        dry[driver_diagnostics.VIRTUAL_TEMPERATURE].asnumpy(),
    )
    dry_temperature = dry[driver_diagnostics.TEMPERATURE].asnumpy().copy()

    moist_tracers = states.TracerState(
        qv=field.Field(
            qty.QvOnCellK,
            data_alloc.constant_field(
                grid, 0.01, dims.CellDim, dims.KDim, allocator=backend_allocator
            ),
        )
    )
    moist = computer.compute(prognostic_state, moist_tracers, diagnostic_state, requested)
    test_utils.assert_dallclose(
        moist[driver_diagnostics.VIRTUAL_TEMPERATURE].asnumpy(), dry_temperature
    )
    assert (
        moist[driver_diagnostics.TEMPERATURE].asnumpy()
        < moist[driver_diagnostics.VIRTUAL_TEMPERATURE].asnumpy()
    ).all()


def test_diagnostic_dataarrays_carry_dims_and_attributes(
    grid: base.Grid,
    backend: model_backends.BackendLike,
    backend_allocator: gtx_typing.Allocator,
) -> None:
    """The diagnostics' DataArrays: correct dims and CF attributes, from their quantities."""
    variables = list(driver_diagnostics.DIAGNOSTIC_VARIABLES)
    fields = _diagnostics_computer(grid, backend, backend_allocator, variables).compute(
        uniform_prognostic_state(grid, backend_allocator),
        states.TracerState(),
        make_diagnostic_state(grid, backend_allocator),
        variables,
    )

    state = _dataarrays(fields)

    assert set(state) == set(variables)
    for name, da in state.items():
        if name == driver_diagnostics.SURFACE_PRESSURE:
            assert da.dims == ("cell",)
            assert da.shape == (grid.num_cells,)
        else:
            assert da.dims == ("cell", "level")
            assert da.shape == (grid.num_cells, grid.num_levels)
        assert isinstance(da.data, np.ndarray)
        assert da.attrs["standard_name"] == name
        assert "icon_var_name" not in da.attrs
    assert state[driver_diagnostics.PRESSURE].attrs["units"] == "Pa"
    assert state[driver_diagnostics.EASTWARD_WIND].attrs["location"] == "face"
