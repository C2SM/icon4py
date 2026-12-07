from typing import Any

import gt4py.next as gtx
import numpy as np

from icon4py.model.common import dimension as dims
from icon4py.model.common.grid import base
from icon4py.model.common.interpolation.stencils.interpolate_cell_field_to_half_levels import (
    _interpolate_cell_field_to_half_levels_with_constant_extrapolation_wp,
)
from icon4py.model.common.type_alias import wpfloat
from icon4py.model.testing import stencil_tests


def interpolate_cell_field_to_half_levels_with_constant_extrapolation_numpy(
    interpolant: np.ndarray, wgtfac_c: np.ndarray
) -> np.ndarray:
    nlev = interpolant.shape[1]
    out = np.zeros((interpolant.shape[0], nlev + 1), dtype=interpolant.dtype)
    w = wgtfac_c[:, 1:nlev]
    out[:, 1:nlev] = w * interpolant[:, 1:nlev] + (1.0 - w) * interpolant[:, 0 : nlev - 1]
    out[:, 0] = interpolant[:, 0]
    out[:, nlev] = interpolant[:, nlev - 1]
    return out


class TestInterpolateCellFieldToHalfLevelsWithConstantExtrapolation(stencil_tests.StencilTest):
    PROGRAM = _interpolate_cell_field_to_half_levels_with_constant_extrapolation_wp
    OUTPUTS = ("out",)

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        interpolant: np.ndarray,
        wgtfac_c: np.ndarray,
        **kwargs: Any,
    ) -> dict:
        return dict(
            out=interpolate_cell_field_to_half_levels_with_constant_extrapolation_numpy(
                interpolant=interpolant, wgtfac_c=wgtfac_c
            )
        )

    @stencil_tests.input_data_fixture
    def input_data(
        data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid
    ) -> dict[str, Any]:
        # e.g. a heat capacity [J/K/kg] interpolated to half levels
        interpolant = data_alloc.random_field(
            dims.CellDim, dims.KDim, low=700.0, high=2000.0, dtype=wpfloat
        )
        wgtfac_c = data_alloc.random_field(
            dims.CellDim, dims.KHalfDim, low=0.0, high=1.0, dtype=wpfloat
        )
        return dict(
            interpolant=interpolant,
            wgtfac_c=wgtfac_c,
            nlev=gtx.int32(grid.num_levels),
            out=data_alloc.zero_field(dims.CellDim, dims.KHalfDim, dtype=wpfloat),
            domain={
                dims.CellDim: (0, gtx.int32(grid.num_cells)),
                dims.KHalfDim: (0, gtx.int32(grid.num_levels + 1)),
            },
        )
