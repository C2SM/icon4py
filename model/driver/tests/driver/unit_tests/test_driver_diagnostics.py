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
import numpy as np
import pytest
import xarray as xr

from icon4py.model.common import (
    dimension as dims,
    field,
    quantities as qty,
    quantity,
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
from icon4py.model.testing.fixtures import backend, backend_like, grid, grid_manager


def _dataarrays(
    fields: Mapping[type[quantity.Quantity], field.Field],
) -> dict[str, xr.DataArray]:
    """The fields as IO writes them, by standard name."""
    return {
        output_sources.standard_name(quantity_): io_utils.to_data_array(field_, to_host=True)
        for quantity_, field_ in fields.items()
    }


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

    def __init__(self, grid: base.Grid, backend: gtx.typing.Backend | None) -> None:
        self.metrics = _StubFieldSource(
            {
                metrics_attr.DDQZ_Z_FULL: data_alloc.constant_field(
                    grid, 100.0, dims.CellDim, dims.KDim, allocator=backend
                ),
            }
        )
        self.interpolation = _StubFieldSource(
            {
                intp_attr.RBF_VEC_COEFF_C1: data_alloc.constant_field(
                    grid, RBF_COEFF_C1, dims.CellDim, dims.C2E2C2EDim, allocator=backend
                ),
                intp_attr.RBF_VEC_COEFF_C2: data_alloc.constant_field(
                    grid, RBF_COEFF_C2, dims.CellDim, dims.C2E2C2EDim, allocator=backend
                ),
            }
        )


def _diagnostics_computer(
    grid: base.Grid, backend: gtx.typing.Backend | None, variables: list[type[quantity.Quantity]]
) -> driver_diagnostics.DiagnosticsComputer:
    static = StubStaticFields(grid, backend)
    return driver_diagnostics.DiagnosticsComputer(
        grid=grid,
        backend=backend,
        variables=variables,
        metrics=static.metrics,  # type: ignore[arg-type]  # stand-in serving the static fields
        interpolation=static.interpolation,  # type: ignore[arg-type]  # stand-in serving the static fields
    )


def make_diagnostic_state(
    grid: base.Grid, backend: gtx.typing.Backend | None
) -> states.Diagnostics:
    """The driver's diagnostic state the output diagnostics are computed into."""
    return state.allocate(states.Diagnostics, grid, backend)


def uniform_prognostic_state(
    grid: base.Grid, backend: gtx.typing.Backend | None
) -> states.PrognosticState:
    """A thermodynamically plausible uniform state (the zero state gives no pressure)."""
    values = {"rho": 1.2, "w": 0.5, "vn": VN, "exner": 0.95, "theta_v": 300.0}
    return state.allocate(states.PrognosticState, grid, backend, fill=lambda name, _: values[name])


def test_diagnostic_data_is_host_numpy(
    grid: base.Grid,
    backend: gtx.typing.Backend | None,
) -> None:
    """
    The diagnostic fields come from the (device-resident, on GPU backends) buffers of the
    driver's diagnostics; assembling them must land host numpy arrays.
    """
    diagnostic_state = state.allocate(states.Diagnostics, grid, backend)
    some_state = _dataarrays(output_sources.by_quantity(diagnostic_state))
    assert some_state
    for da in some_state.values():
        assert isinstance(da.data, np.ndarray)


def test_diagnostics_computer_returns_only_the_requested_variables(
    grid: base.Grid, backend: gtx.typing.Backend | None
) -> None:
    computer = _diagnostics_computer(grid, backend, [qty.PressureOnCellK, qty.UOnCellK])
    prognostic_state = uniform_prognostic_state(grid, backend)
    diagnostic_state = make_diagnostic_state(grid, backend)

    fields = computer.compute(
        prognostic_state, states.TracerState(), diagnostic_state, [qty.PressureOnCellK]
    )
    assert set(fields) == {qty.PressureOnCellK}
    assert fields[qty.PressureOnCellK] is diagnostic_state.pressure
    assert (fields[qty.PressureOnCellK].asnumpy() > 0.0).all()
    # the wind program did not run: the diagnostic state's winds are untouched
    assert not diagnostic_state.u.asnumpy().any()

    with pytest.raises(ValueError, match="not configured for this computer: TemperatureOnCellK"):
        computer.compute(
            prognostic_state,
            states.TracerState(),
            diagnostic_state,
            [qty.TemperatureOnCellK],
        )


def test_diagnostics_computer_winds(grid: base.Grid, backend: gtx.typing.Backend | None) -> None:
    """Constant ``vn`` and coefficients: each wind is their product summed over the neighbors."""
    requested = [qty.UOnCellK, qty.VOnCellK]
    fields = _diagnostics_computer(grid, backend, requested).compute(
        uniform_prognostic_state(grid, backend),
        states.TracerState(),
        make_diagnostic_state(grid, backend),
        requested,
    )
    neighbors = grid.get_connectivity(dims.C2E2C2E).asnumpy().shape[1]
    test_utils.assert_dallclose(fields[qty.UOnCellK].asnumpy(), neighbors * RBF_COEFF_C1 * VN)
    test_utils.assert_dallclose(fields[qty.VOnCellK].asnumpy(), neighbors * RBF_COEFF_C2 * VN)


def test_diagnostics_computer_rejects_unknown_variables(
    grid: base.Grid, backend: gtx.typing.Backend | None
) -> None:
    with pytest.raises(ValueError, match="Unknown diagnostic output variables: RhoOnCellK"):
        _diagnostics_computer(grid, backend, [qty.RhoOnCellK])


def test_diagnostics_computer_surface_pressure(
    grid: base.Grid, backend: gtx.typing.Backend | None
) -> None:
    """The surface pressure is a cell field: the bottom half-level row of the pressure program."""
    requested = [qty.PressureOnCellK, qty.SurfacePressureOnCell]
    computer = _diagnostics_computer(grid, backend, requested)
    diagnostic_state = make_diagnostic_state(grid, backend)

    fields = computer.compute(
        uniform_prognostic_state(grid, backend), states.TracerState(), diagnostic_state, requested
    )

    surface_pressure = fields[qty.SurfacePressureOnCell]
    assert surface_pressure.quantity is qty.SurfacePressureOnCell
    assert surface_pressure.domain.dims == (dims.CellDim,)
    assert surface_pressure.asnumpy().shape == (grid.num_cells,)
    test_utils.assert_dallclose(
        surface_pressure.asnumpy(), diagnostic_state.pressure_ifc.asnumpy()[:, -1]
    )
    # hydrostatic: the surface pressure exceeds the pressure of the lowest model level
    assert (surface_pressure.asnumpy() > fields[qty.PressureOnCellK].asnumpy()[:, -1]).all()
    # the surface pressure alone also runs the temperature and pressure programs
    alone = _diagnostics_computer(grid, backend, [qty.SurfacePressureOnCell]).compute(
        uniform_prognostic_state(grid, backend),
        states.TracerState(),
        make_diagnostic_state(grid, backend),
        [qty.SurfacePressureOnCell],
    )
    assert set(alone) == {qty.SurfacePressureOnCell}
    test_utils.assert_dallclose(
        alone[qty.SurfacePressureOnCell].asnumpy(), surface_pressure.asnumpy()
    )
    # a view of the bottom row of the half-level pressure, not a copy: a write to it shows
    diagnostic_state.pressure_ifc.ndarray[:, -1] = 1.0  # type: ignore[index]  # NDArrayObject declares no __setitem__
    np.testing.assert_array_equal(surface_pressure.asnumpy(), 1.0)


def test_diagnostics_computer_runs_only_the_programs_of_the_requested_variables(
    grid: base.Grid,
    backend: gtx.typing.Backend | None,
) -> None:
    """A call for the winds does not run the pressure program."""
    computer = _diagnostics_computer(grid, backend, [qty.UOnCellK, qty.SurfacePressureOnCell])
    diagnostic_state = make_diagnostic_state(grid, backend)

    fields = computer.compute(
        uniform_prognostic_state(grid, backend),
        states.TracerState(),
        diagnostic_state,
        [qty.UOnCellK],
    )

    assert set(fields) == {qty.UOnCellK}
    assert not diagnostic_state.pressure_ifc.asnumpy().any()


def test_diagnostics_computer_uses_the_active_tracers(
    grid: base.Grid, backend: gtx.typing.Backend | None
) -> None:
    """Moist air: the temperature falls below the virtual temperature; dry air: they agree."""
    requested = [qty.TemperatureOnCellK, qty.VirtualTemperatureOnCellK]
    computer = _diagnostics_computer(grid, backend, requested)
    prognostic_state = uniform_prognostic_state(grid, backend)
    diagnostic_state = make_diagnostic_state(grid, backend)

    dry = computer.compute(prognostic_state, states.TracerState(), diagnostic_state, requested)
    test_utils.assert_dallclose(
        dry[qty.TemperatureOnCellK].asnumpy(),
        dry[qty.VirtualTemperatureOnCellK].asnumpy(),
    )
    dry_temperature = dry[qty.TemperatureOnCellK].asnumpy().copy()

    moist_tracers = states.TracerState(
        qv=field.Field(
            qty.QvOnCellK,
            data_alloc.constant_field(grid, 0.01, dims.CellDim, dims.KDim, allocator=backend),
        )
    )
    moist = computer.compute(prognostic_state, moist_tracers, diagnostic_state, requested)
    test_utils.assert_dallclose(moist[qty.VirtualTemperatureOnCellK].asnumpy(), dry_temperature)
    assert (
        moist[qty.TemperatureOnCellK].asnumpy() < moist[qty.VirtualTemperatureOnCellK].asnumpy()
    ).all()


def test_diagnostic_dataarrays_carry_dims_and_attributes(
    grid: base.Grid, backend: gtx.typing.Backend | None
) -> None:
    """The diagnostics' DataArrays: correct dims and CF attributes, from their quantities."""
    variables = list(driver_diagnostics.DIAGNOSTIC_VARIABLES)
    fields = _diagnostics_computer(grid, backend, variables).compute(
        uniform_prognostic_state(grid, backend),
        states.TracerState(),
        make_diagnostic_state(grid, backend),
        variables,
    )

    assert set(fields) == set(variables)
    state = _dataarrays(fields)
    for quantity_, da in zip(fields, state.values(), strict=True):
        if quantity_ is qty.SurfacePressureOnCell:
            assert da.dims == ("cell",)
            assert da.shape == (grid.num_cells,)
        else:
            assert da.dims == ("cell", "level")
            assert da.shape == (grid.num_cells, grid.num_levels)
        assert isinstance(da.data, np.ndarray)
        assert da.attrs["standard_name"] == quantity_.standard_name
        assert "icon_var_name" not in da.attrs
    assert state["air_pressure"].attrs["units"] == "Pa"
    assert state["eastward_wind"].attrs["location"] == "face"
