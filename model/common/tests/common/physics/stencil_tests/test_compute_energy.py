# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import gt4py.next as gtx
import numpy as np
import pytest

from icon4py.model.common import constants, dimension as dims
from icon4py.model.common.grid import base
from icon4py.model.common.physics.thermodynamics.compute_energy import (
    _compute_dry_static_energy,
    compute_internal_energy_per_area,
    compute_moist_air_isochoric_heat_capacity_per_area,
    compute_moist_air_specific_heat_capacities,
)
from icon4py.model.common.states import utils as state_utils
from icon4py.model.common.type_alias import wpfloat
from icon4py.model.testing import reference_funcs, stencil_tests


class TestComputeInternalEnergyPerArea(stencil_tests.StencilTest):
    PROGRAM = compute_internal_energy_per_area
    OUTPUTS = ("out",)

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        t: np.ndarray,
        qv: np.ndarray,
        qliq: np.ndarray,
        qice: np.ndarray,
        rho: np.ndarray,
        dz: np.ndarray,
        **kwargs,
    ) -> dict:
        return dict(out=np.full(t.shape, 38265357.270336017))

    @stencil_tests.input_data_fixture
    def input_data(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid):
        return dict(
            t=data_alloc.constant_field(255.756, dims.CellDim, dims.KDim, dtype=wpfloat),
            qv=data_alloc.constant_field(0.00122576, dims.CellDim, dims.KDim, dtype=wpfloat),
            qliq=data_alloc.constant_field(1.63837e-20, dims.CellDim, dims.KDim, dtype=wpfloat),
            qice=data_alloc.constant_field(1.09462e-08, dims.CellDim, dims.KDim, dtype=wpfloat),
            rho=data_alloc.constant_field(0.83444, dims.CellDim, dims.KDim, dtype=wpfloat),
            dz=data_alloc.constant_field(249.569, dims.CellDim, dims.KDim, dtype=wpfloat),
            domain={
                dims.CellDim: (0, gtx.int32(grid.num_cells)),
                dims.KDim: (0, gtx.int32(grid.num_levels)),
            },
            out=data_alloc.zero_field(dims.CellDim, dims.KDim, dtype=wpfloat),
        )


class TestComputeDryStaticEnergy(stencil_tests.StencilTest):
    PROGRAM = _compute_dry_static_energy
    OUTPUTS = ("out",)

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        temperature: np.ndarray,
        height_above_ground: np.ndarray,
        grav: float,
        **kwargs,
    ) -> dict:
        dry_static_energy = reference_funcs.compute_dry_static_energy_numpy(
            temperature,
            height_above_ground,
            grav=grav,
        )
        return dict(out=dry_static_energy)

    @stencil_tests.input_data_fixture
    def input_data(
        data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid
    ) -> dict[str, gtx.Field | state_utils.ScalarType]:
        temperature = data_alloc.random_field(
            dims.CellDim, dims.KDim, low=180.0, high=320.0, dtype=wpfloat
        )
        height_above_ground = data_alloc.random_field(
            dims.CellDim, dims.KDim, low=0.0, high=3.0e4, dtype=wpfloat
        )
        return dict(
            temperature=temperature,
            height_above_ground=height_above_ground,
            grav=constants.GRAV,
            domain={
                dims.CellDim: (0, gtx.int32(grid.num_cells)),
                dims.KDim: (0, gtx.int32(grid.num_levels)),
            },
            out=data_alloc.zero_field(dims.CellDim, dims.KDim, dtype=wpfloat),
        )


class TestComputeMoistAirHeatCapacityPerArea(stencil_tests.StencilTest):
    PROGRAM = compute_moist_air_isochoric_heat_capacity_per_area
    OUTPUTS = ("heat_capacity_per_area",)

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
        air_mass_per_area: np.ndarray,
        **kwargs,
    ) -> dict:
        # get_cvair, mo_aes_phy_diag.f90: the physical constant ci (2106), not the thermodynamics' 2108
        qliq = qc + qr
        qice = qi + qs + qg
        cv = (
            constants.CVD * (1.0 - (qv + qliq + qice))
            + constants.CVV * qv
            + constants.CPL * qliq
            + constants.SPECIFIC_HEAT_CAPACITY_ICE * qice
        )
        return dict(heat_capacity_per_area=cv * air_mass_per_area)

    @stencil_tests.input_data_fixture
    def input_data(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid):
        return dict(
            qv=data_alloc.random_field(
                dims.CellDim, dims.KDim, low=0.0, high=2.0e-2, dtype=wpfloat
            ),
            qc=data_alloc.random_field(
                dims.CellDim, dims.KDim, low=0.0, high=1.0e-3, dtype=wpfloat
            ),
            qi=data_alloc.random_field(
                dims.CellDim, dims.KDim, low=0.0, high=1.0e-3, dtype=wpfloat
            ),
            qr=data_alloc.random_field(
                dims.CellDim, dims.KDim, low=0.0, high=1.0e-3, dtype=wpfloat
            ),
            qs=data_alloc.random_field(
                dims.CellDim, dims.KDim, low=0.0, high=1.0e-3, dtype=wpfloat
            ),
            qg=data_alloc.random_field(
                dims.CellDim, dims.KDim, low=0.0, high=1.0e-3, dtype=wpfloat
            ),
            air_mass_per_area=data_alloc.random_field(
                dims.CellDim, dims.KDim, low=1.0, high=1.0e3, dtype=wpfloat
            ),
            heat_capacity_per_area=data_alloc.zero_field(dims.CellDim, dims.KDim, dtype=wpfloat),
            horizontal_start=0,
            horizontal_end=gtx.int32(grid.num_cells),
            vertical_start=0,
            vertical_end=gtx.int32(grid.num_levels),
        )


def compute_moist_air_specific_heat_capacities_numpy(
    *,
    qv: np.ndarray,
    qc: np.ndarray,
    qi: np.ndarray,
    qr: np.ndarray,
    qs: np.ndarray,
    qg: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    # moist thermodynamics: ice heat capacity ci_thermo (2108), as in compute_internal_energy_per_area
    qliq = qc + qr
    qice = qi + qs + qg
    dry_air_fraction = 1.0 - (qv + qliq + qice)
    condensate_heat_capacity = (
        constants.CPL * qliq + constants.SPECIFIC_HEAT_CAPACITY_ICE_THERMO * qice
    )
    cv = constants.CVD * dry_air_fraction + constants.CVV * qv + condensate_heat_capacity
    cp = constants.CPD * dry_air_fraction + constants.CPV * qv + condensate_heat_capacity
    return cv, cp


class TestComputeMoistAirSpecificHeatCapacities(stencil_tests.StencilTest):
    PROGRAM = compute_moist_air_specific_heat_capacities
    OUTPUTS = ("isochoric_heat_capacity", "isobaric_heat_capacity")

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
        **kwargs,
    ) -> dict:
        cv, cp = compute_moist_air_specific_heat_capacities_numpy(
            qv=qv, qc=qc, qi=qi, qr=qr, qs=qs, qg=qg
        )
        return dict(isochoric_heat_capacity=cv, isobaric_heat_capacity=cp)

    @stencil_tests.input_data_fixture
    def input_data(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid):
        return dict(
            qv=data_alloc.random_field(
                dims.CellDim, dims.KDim, low=0.0, high=2.0e-2, dtype=wpfloat
            ),
            qc=data_alloc.random_field(
                dims.CellDim, dims.KDim, low=0.0, high=1.0e-3, dtype=wpfloat
            ),
            qi=data_alloc.random_field(
                dims.CellDim, dims.KDim, low=0.0, high=1.0e-3, dtype=wpfloat
            ),
            qr=data_alloc.random_field(
                dims.CellDim, dims.KDim, low=0.0, high=1.0e-3, dtype=wpfloat
            ),
            qs=data_alloc.random_field(
                dims.CellDim, dims.KDim, low=0.0, high=1.0e-3, dtype=wpfloat
            ),
            qg=data_alloc.random_field(
                dims.CellDim, dims.KDim, low=0.0, high=1.0e-3, dtype=wpfloat
            ),
            isochoric_heat_capacity=data_alloc.zero_field(dims.CellDim, dims.KDim, dtype=wpfloat),
            isobaric_heat_capacity=data_alloc.zero_field(dims.CellDim, dims.KDim, dtype=wpfloat),
            horizontal_start=0,
            horizontal_end=gtx.int32(grid.num_cells),
            vertical_start=0,
            vertical_end=gtx.int32(grid.num_levels),
        )

    def test_difference_is_moist_gas_constant(
        self,
        grid: base.Grid,
        input_data: dict,
        configured_program,
    ) -> None:
        """cp - cv must equal the moist gas constant rd * (1 - qtot) + rv * qv."""
        configured_program(**input_data, offset_provider=grid.connectivities)
        qv = input_data["qv"].asnumpy()
        qtot = qv + sum(input_data[name].asnumpy() for name in ("qc", "qi", "qr", "qs", "qg"))
        cv = input_data["isochoric_heat_capacity"].asnumpy()
        cp = input_data["isobaric_heat_capacity"].asnumpy()
        assert np.all(cv < cp)
        np.testing.assert_allclose(
            cp - cv, constants.RD * (1.0 - qtot) + constants.RV * qv, rtol=1e-10
        )
