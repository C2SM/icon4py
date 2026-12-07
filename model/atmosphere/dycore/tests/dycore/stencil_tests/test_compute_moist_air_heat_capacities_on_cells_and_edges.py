from collections.abc import Mapping
from typing import Any

import gt4py.next as gtx
import numpy as np
import pytest

from icon4py.model.atmosphere.dycore.stencils.compute_moist_air_heat_capacities_on_cells_and_edges import (
    compute_moist_air_heat_capacities_on_cells_and_edges,
)
from icon4py.model.common import constants, dimension as dims
from icon4py.model.common.grid import base
from icon4py.model.common.states import utils as state_utils
from icon4py.model.common.type_alias import vpfloat, wpfloat
from icon4py.model.testing import stencil_tests


def compute_moist_air_heat_capacities_numpy(  # noqa: PLR0917 [too-many-positional-arguments]
    qv: np.ndarray,
    qc: np.ndarray,
    qi: np.ndarray,
    qr: np.ndarray,
    qs: np.ndarray,
    qg: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    q_liq = qc + qr
    q_ice = qi + qs + qg
    q_tot = qv + q_liq + q_ice
    condensate = constants.CPL * q_liq + constants.SPECIFIC_HEAT_CAPACITY_ICE_THERMO * q_ice
    c_v = constants.CVD * (1.0 - q_tot) + constants.CVV * qv + condensate
    c_p = constants.CPD * (1.0 - q_tot) + constants.CPV * qv + condensate
    return c_v, c_p


def interpolate_to_half_levels_with_constant_extrapolation_numpy(
    field: np.ndarray, wgtfac_c: np.ndarray
) -> np.ndarray:
    nlev = field.shape[1]
    field_ic = np.zeros((field.shape[0], nlev + 1), dtype=field.dtype)
    field_ic[:, 0] = field[:, 0]
    field_ic[:, 1:nlev] = (
        wgtfac_c[:, 1:nlev] * field[:, 1:nlev]
        + (1.0 - wgtfac_c[:, 1:nlev]) * field[:, 0 : nlev - 1]
    )
    field_ic[:, nlev] = field[:, nlev - 1]
    return field_ic


def interpolate_cells_to_edges_numpy(
    connectivities: Mapping[gtx.FieldOffset, np.ndarray],
    field: np.ndarray,
    c_lin_e: np.ndarray,
) -> np.ndarray:
    e2c = connectivities[dims.E2C]
    return np.sum(field[e2c] * np.expand_dims(c_lin_e, axis=-1), axis=1)


@pytest.mark.skip_value_error
class TestComputeMoistAirHeatCapacitiesOnCellsAndEdges(stencil_tests.StencilTest):
    PROGRAM = compute_moist_air_heat_capacities_on_cells_and_edges
    OUTPUTS = (
        "isochoric_heat_capacity_at_cells_on_model_levels",
        "isobaric_heat_capacity_at_cells_on_model_levels",
        "isobaric_heat_capacity_at_cells_on_half_levels",
        "isobaric_heat_capacity_at_edges_on_model_levels",
    )

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        qv: np.ndarray,
        qc: np.ndarray,
        qi: np.ndarray,
        qr: np.ndarray,
        qs: np.ndarray,
        qg: np.ndarray,
        wgtfac_c: np.ndarray,
        c_lin_e: np.ndarray,
        **kwargs: Any,
    ) -> dict:
        connectivities = stencil_tests.connectivities_asnumpy(grid)
        c_v, c_p = compute_moist_air_heat_capacities_numpy(qv, qc, qi, qr, qs, qg)
        c_p_ic = interpolate_to_half_levels_with_constant_extrapolation_numpy(c_p, wgtfac_c)
        c_p_e = interpolate_cells_to_edges_numpy(connectivities, c_p, c_lin_e)
        return dict(
            isochoric_heat_capacity_at_cells_on_model_levels=c_v,
            isobaric_heat_capacity_at_cells_on_model_levels=c_p,
            isobaric_heat_capacity_at_cells_on_half_levels=c_p_ic,
            isobaric_heat_capacity_at_edges_on_model_levels=c_p_e,
        )

    @stencil_tests.input_data_fixture
    def input_data(
        data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid
    ) -> dict[str, gtx.Field | state_utils.ScalarType]:
        qv, qc, qi, qr, qs, qg = (
            data_alloc.random_field(dims.CellDim, dims.KDim, low=0.0, high=0.01, dtype=wpfloat)
            for _ in range(6)
        )
        wgtfac_c = data_alloc.random_field(
            dims.CellDim, dims.KHalfDim, low=0.0, high=1.0, dtype=vpfloat
        )
        c_lin_e = data_alloc.random_field(
            dims.EdgeDim, dims.E2CDim, low=0.0, high=1.0, dtype=wpfloat
        )
        isochoric_heat_capacity_at_cells_on_model_levels = data_alloc.zero_field(
            dims.CellDim, dims.KDim, dtype=wpfloat
        )
        isobaric_heat_capacity_at_cells_on_model_levels = data_alloc.zero_field(
            dims.CellDim, dims.KDim, dtype=wpfloat
        )
        isobaric_heat_capacity_at_cells_on_half_levels = data_alloc.zero_field(
            dims.CellDim, dims.KHalfDim, dtype=wpfloat
        )
        isobaric_heat_capacity_at_edges_on_model_levels = data_alloc.zero_field(
            dims.EdgeDim, dims.KDim, dtype=wpfloat
        )

        return dict(
            qv=qv,
            qc=qc,
            qi=qi,
            qr=qr,
            qs=qs,
            qg=qg,
            wgtfac_c=wgtfac_c,
            c_lin_e=c_lin_e,
            isochoric_heat_capacity_at_cells_on_model_levels=isochoric_heat_capacity_at_cells_on_model_levels,
            isobaric_heat_capacity_at_cells_on_model_levels=isobaric_heat_capacity_at_cells_on_model_levels,
            isobaric_heat_capacity_at_cells_on_half_levels=isobaric_heat_capacity_at_cells_on_half_levels,
            isobaric_heat_capacity_at_edges_on_model_levels=isobaric_heat_capacity_at_edges_on_model_levels,
            start_cell=0,
            end_cell=gtx.int32(grid.num_cells),
            start_edge=0,
            end_edge=gtx.int32(grid.num_edges),
            vertical_start=0,
            vertical_end=gtx.int32(grid.num_levels),
        )
