# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""Shared helpers of the tmx integration datatests: state constructors from
the serialized ICON data (exp.exclaim_ape_aesPhys savepoints)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import gt4py.next as gtx

from icon4py.model.atmosphere.subgrid_scale_physics.tmx import tmx_states
from icon4py.model.common import constants, dimension as dims
from icon4py.model.common.metrics import metric_fields
from icon4py.model.testing import test_utils


if TYPE_CHECKING:
    import gt4py.next.typing as gtx_typing
    import numpy as np

    from icon4py.model.testing import serialbox as sb


def construct_metric_state(
    *,
    metrics_savepoint: sb.MetricSavepoint,
    init_savepoint: sb.TmxInitSavepoint,
    allocator: gtx_typing.Allocator | None,
) -> tmx_states.TmxMetricState:
    inv_ddqz_z_full = metrics_savepoint.inv_ddqz_z_full()
    ddqz_z_full = metrics_savepoint.ddqz_z_full()
    if ddqz_z_full is None:  # optionally registered in the savepoint
        ddqz_z_full = gtx.as_field(
            (dims.CellDim, dims.KDim), 1.0 / inv_ddqz_z_full.asnumpy(), allocator=allocator
        )
    z_mc = metrics_savepoint.z_mc()
    z_ifc = metrics_savepoint.z_ifc()
    return tmx_states.TmxMetricState(
        ddqz_z_full=ddqz_z_full,
        inv_ddqz_z_full=inv_ddqz_z_full,
        ddqz_z_half=metrics_savepoint.ddqz_z_half(),
        inv_ddqz_z_half=init_savepoint.inv_ddqz_z_half(),
        inv_ddqz_z_full_e=init_savepoint.inv_ddqz_z_full_e(),
        inv_ddqz_z_half_e=init_savepoint.inv_ddqz_z_half_e(),
        inv_ddqz_z_half_v=init_savepoint.inv_ddqz_z_half_v(),
        wgtfac_c=metrics_savepoint.wgtfac_c(),
        wgtfac_e=metrics_savepoint.wgtfac_e(),
        wgtfacq_c=metrics_savepoint.wgtfacq_c(),
        wgtfacq1_c=init_savepoint.wgtfacq1_c(),
        wgtfacq_e=metrics_savepoint.wgtfacq_e(),
        wgtfacq1_e=init_savepoint.wgtfacq1_e(),
        geopot_agl_ifc=init_savepoint.geopot_agl_ifc(),
        height_above_ground=gtx.as_field(
            (dims.CellDim, dims.KDim),
            metric_fields.compute_height_above_surface(z=z_mc.asnumpy(), z_ifc=z_ifc.asnumpy()),
            allocator=allocator,
        ),
    )


def construct_interpolation_state(
    interpolation_savepoint: sb.InterpolationSavepoint,
) -> tmx_states.TmxInterpolationState:
    return tmx_states.TmxInterpolationState(
        c_lin_e=interpolation_savepoint.c_lin_e(),
        e_bln_c_s=interpolation_savepoint.e_bln_c_s(),
        geofac_div=interpolation_savepoint.geofac_div(),
        # `c_intp` is `p_int_state%cells_aw_verts` in the serialization
        cells_aw_verts=interpolation_savepoint.c_intp(),
        rbf_coeff_v1=interpolation_savepoint.rbf_vec_coeff_v1(),
        rbf_coeff_v2=interpolation_savepoint.rbf_vec_coeff_v2(),
        rbf_coeff_e=interpolation_savepoint.rbf_vec_coeff_e(),
        rbf_coeff_c1=interpolation_savepoint.rbf_vec_coeff_c1(),
        rbf_coeff_c2=interpolation_savepoint.rbf_vec_coeff_c2(),
    )


def construct_input_state(entry_savepoint: sb.TmxEntrySavepoint) -> tmx_states.TmxInputState:
    return tmx_states.TmxInputState(
        temperature=entry_savepoint.ta(),
        virtual_temperature=entry_savepoint.tempv(),
        pressure=entry_savepoint.pres(),
        u=entry_savepoint.ua(),
        v=entry_savepoint.va(),
        w=entry_savepoint.wa(),
        qv=entry_savepoint.qv(),
        qc=entry_savepoint.qc(),
        qi=entry_savepoint.qi(),
        qr=entry_savepoint.qr(),
        qs=entry_savepoint.qs(),
        qg=entry_savepoint.qg(),
        air_mass=entry_savepoint.mair(),
        rho=entry_savepoint.rho(),
    )


def construct_surface_flux_state(
    surface_fluxes_savepoint: sb.TmxSurfaceFluxesSavepoint,
    entry_savepoint: sb.TmxEntrySavepoint,
    allocator: gtx_typing.Allocator | None = None,
) -> tmx_states.TmxSurfaceFluxState:
    """
    The surface fluxes of the savepoint, plus the surface fluxes of internal energy that ICON
    does not serialize, as `compute_energy_fluxes` (mo_tmx_surface.f90) forms them:
    `ufts = hfss` and `ufvs = ta * evspsbl * (cvv - cvd)` with the lowest-level temperature.
    """
    evapotranspiration = surface_fluxes_savepoint.evspsbl()
    vapor_energy_flux = (
        entry_savepoint.ta().asnumpy()[:, -1]
        * evapotranspiration.asnumpy()
        * (constants.CVV - constants.CVD)
    )
    return tmx_states.TmxSurfaceFluxState(
        evapotranspiration=evapotranspiration,
        u_stress=surface_fluxes_savepoint.tauu(),
        v_stress=surface_fluxes_savepoint.tauv(),
        q_snocpymlt=surface_fluxes_savepoint.q_snocpymlt(),
        thermal_energy_flux=surface_fluxes_savepoint.hfss(),
        vapor_energy_flux=gtx.as_field((dims.CellDim,), vapor_energy_flux, allocator=allocator),
    )


def assert_field_close(
    computed: np.ndarray,
    reference: np.ndarray,
    *,
    name: str,
    atol: float,
    rtol: float,
    single_precision_atol: float = 0.0,
) -> None:
    """
    Assert that a field matches its serialized ICON reference, in either precision.

    Double precision enforces `atol` and `rtol`, the bounds measured for the field. Single
    precision (#970) enforces `single_precision_atol` and the scaled shared rtol instead. That
    rtol alone covers a field at roundoff level; any other field needs its own atol: the worst
    deviation measured on the embedded backend (v15 archive) times 2, rounded up to one digit.
    """
    test_utils.assert_dallclose(
        computed,
        reference,
        atol=atol if test_utils.wp_is_dp else single_precision_atol,
        rtol=rtol if test_utils.wp_is_dp else test_utils.scale_tol(3.0e-12),
        err_msg=name,
    )


def assert_tmx_exit_fields(
    *,
    tendency_state: tmx_states.TmxTendencyState,
    diagnostic_state: tmx_states.TmxDiagnosticState,
    exit_savepoint: sb.TmxExitSavepoint,
    use_km_const: bool,
    owner_mask: np.ndarray,
) -> None:
    """
    Assert that the outputs of a tmx step match the tmx-exit savepoint.

    The tendencies ICON exchanges (temperature, u, v) are compared on all cells, including
    the halo; every other output only on the owned cells, because ICON leaves its halo
    unsynced.
    """
    num_levels = diagnostic_state.km.ndarray.shape[1]
    # the lowest level of km and kh is the surface exchange coefficient (km_sfc, kh_sfc of
    # ICON's surface Compute_diagnostics), which tmx only writes with `use_km_const`
    # TODO(yilu): drop this slicing once the surface component computes the exchange
    # coefficients (follow-up of #1516) and tmx writes them into the lowest level, as
    # Update_diagnostics in mo_vdf.f90 does.
    exchange_coefficient_levels = slice(None, None if use_km_const else num_levels - 1)
    synced_fields = {"tend_ta", "tend_ua", "tend_va"}
    # Tolerances of the tmx datatests, per field. The comment above each field gives the worst
    # deviations from the serialized ICON fields measured on the five backends (CSCS, v13
    # archive); `rtol=inf` means the reference is zero where the result is not. Only the bound
    # that fits the field is enforced, as its measured value times 1.1 rounded up to one digit:
    # rtol where the relative deviation is at roundoff level (at most 1e-9), atol otherwise.
    # The other bound is 0.0.
    fields = {
        # measured atol=9.5e-16, rtol=7.3
        "tend_ta": (tendency_state.tend_temperature, exit_savepoint.tend_ta(), 2.0e-15, 0.0),
        # measured atol=1.9e-18, rtol=inf
        "tend_qv": (tendency_state.tend_qv, exit_savepoint.tend_qv(), 3.0e-18, 0.0),
        # measured atol=5.0e-19, rtol=3.2e-5
        "tend_qc": (tendency_state.tend_qc, exit_savepoint.tend_qc(), 6.0e-19, 0.0),
        # measured atol=5.9e-22, rtol=9.9e-8
        "tend_qi": (tendency_state.tend_qi, exit_savepoint.tend_qi(), 7.0e-22, 0.0),
        # measured atol=9.6e-17, rtol=5.1e-4
        "tend_ua": (tendency_state.tend_u, exit_savepoint.tend_ua(), 2.0e-16, 0.0),
        # measured atol=3.2e-17, rtol=1.7
        "tend_va": (tendency_state.tend_v, exit_savepoint.tend_va(), 4.0e-17, 0.0),
        # measured atol=1.1e-17, rtol=4.3e-5
        "tend_wa": (tendency_state.tend_w, exit_savepoint.tend_wa(), 2.0e-17, 0.0),
        # measured atol=7.0e-13, rtol=1.1e-3
        "heating": (diagnostic_state.heating, exit_savepoint.heating(), 8.0e-13, 0.0),
        # measured atol=7.0e-13, rtol=1.1e-3
        "dissip_ke": (diagnostic_state.dissip_ke, exit_savepoint.dissip_ke(), 8.0e-13, 0.0),
        # measured atol=1.9e-6, rtol=6.8e-16
        "cptgzvi": (diagnostic_state.cptgz_vi, exit_savepoint.cptgzvi(), 0.0, 8.0e-16),
        # measured atol=2.0e-12, rtol=1.2e-8
        "dissip_ke_vi": (
            diagnostic_state.dissip_ke_vi,
            exit_savepoint.dissip_ke_vi(),
            3.0e-12,
            0.0,
        ),
        # measured atol=1.2e-6, rtol=6.5e-16
        "int_energy_vi": (
            diagnostic_state.int_energy_vi,
            exit_savepoint.int_energy_vi(),
            0.0,
            8.0e-16,
        ),
        # measured atol=4.8e-9, rtol=5.7e-11
        "tend_int_energy_vi": (
            diagnostic_state.tend_int_energy_vi,
            exit_savepoint.tend_int_energy_vi(),
            0.0,
            7.0e-11,
        ),
    }
    # single precision, chosen as described in `assert_field_close`. The eddy viscosity
    # carries a few percent of error in single precision (see `km_ic` and `kh_ic` in
    # test_diagnostics.py), which every tendency of the full step inherits; `tend_int_energy_vi`
    # is the difference of two column sums of about 1e9 J/m^2.
    single_precision_atol = {
        "tend_ta": 2.0e-6,
        "tend_qv": 3.0e-9,
        "tend_qc": 7.0e-10,
        "tend_qi": 6.0e-13,
        "tend_ua": 2.0e-7,
        "tend_va": 9.0e-8,
        "tend_wa": 3.0e-8,
        "heating": 7.0e-4,
        "dissip_ke": 7.0e-4,
        "dissip_ke_vi": 2.0e-3,
        "tend_int_energy_vi": 5.0,
        "km": 0.1,
        "kh": 0.3,
    }
    for name, (computed, reference, atol, rtol) in fields.items():
        compared = slice(None) if name in synced_fields else owner_mask
        assert_field_close(
            computed.asnumpy()[compared],
            reference.asnumpy()[compared],
            name=name,
            atol=atol,
            rtol=rtol,
            single_precision_atol=single_precision_atol.get(name, 0.0),
        )
    for name, computed, reference, atol, rtol in (
        # measured atol=7.7e-11, rtol=3.9e-11
        ("km", diagnostic_state.km, exit_savepoint.km(), 0.0, 5.0e-11),
        # measured atol=2.3e-10, rtol=3.9e-11
        ("kh", diagnostic_state.kh, exit_savepoint.kh(), 0.0, 5.0e-11),
    ):
        assert_field_close(
            computed.asnumpy()[owner_mask, exchange_coefficient_levels],
            reference.asnumpy()[owner_mask, exchange_coefficient_levels],
            name=name,
            atol=atol,
            rtol=rtol,
            single_precision_atol=single_precision_atol.get(name, 0.0),
        )
