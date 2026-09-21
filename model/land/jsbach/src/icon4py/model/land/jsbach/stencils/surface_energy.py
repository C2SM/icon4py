# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""The JSBACH surface energy balance (SEB), on the tmx path.

SEB solves the land surface for the temperature that closes

    C ds/dt = R_net + H + LE + G

by linearising the fluxes about the previous state and solving the result
implicitly (`surface_temp_implicit`, mo_seb_land.f90:1283, after Schulz et al.
2001). It is SSE's counterpart: SSE diffuses heat down the soil column given a
surface temperature, SEB produces that temperature given the atmosphere above and
the ground heat flux below.

Scope. This is the `use_tmx` path (`update_surface_temperature_tmx`,
mo_seb_land.f90:1012) under the settings the validation experiment runs:

* `niter_tmx = 0` (the default, and unset in the experiment). The Fortran loops
  `DO iter = 1, niter + 1` and calls `update_exchange_coefficients` only when
  `iter < niter + 1`, so at the default the loop body runs once and TURB is never
  re-entered. The solve is a single pass, not a fixed-point iteration.
* `l_skin_temp = .FALSE.` (the default), so `surface_temp_implicit` is taken and
  `skin_temp_implicit` is not.
* `l_freeze = .FALSE.`, set explicitly by the experiment. Freezing is off, but
  *snowmelt is not*: `le_melt_pot` stays `-weq_snow_soil * rhoh2o * alf`
  (get_phasechange_energy_limits, mo_seb_land.f90:1251-1256), so the phase-change
  branch is live wherever there is snow.

Two constants fall out of the coupled tmx configuration and are folded in here
rather than carried as fields. `cpd_or_cvd` is `cvd` under `use_tmx`
(mo_seb_land.f90:187-191), and with `jsb_standalone = .FALSE.` the dry static
energy is `surface_dry_static_energy = t * cpd_or_cvd` with no humidity
correction -- so `t2s_conv = s_old / t_old` is exactly `cvd`, a number, not a
field. The datatest checks that against the serialized `s_star`/`t_unfilt`.
"""

import gt4py.next as gtx
from gt4py.next import (
    abs,  # noqa: A004 [gt4py's abs, not the builtin: field operators need the fbuiltin]
)
from gt4py.next.ffront.fbuiltins import broadcast, exp, maximum, minimum, where

from icon4py.model.common import dimension as dims, field_type_aliases as fa, type_alias as ta
from icon4py.model.common.constants import PhysicsConstants as const
from icon4py.model.common.type_alias import wpfloat


@gtx.field_operator
def _saturation_specific_humidity(
    vapour_pressure: fa.CellField[ta.wpfloat],
    pressure: fa.CellField[ta.wpfloat],
) -> fa.CellField[ta.wpfloat]:
    """`specific_humidity` (mo_aes_thermo.f90:275): rdv*e / (p - (1 - rdv)*e)."""
    return (
        const.rd_o_rv
        * vapour_pressure
        / (pressure - (wpfloat("1.0") - const.rd_o_rv) * vapour_pressure)
    )


@gtx.field_operator
def _qsat_tetens(
    temperature: fa.CellField[ta.wpfloat],
    pressure: fa.CellField[ta.wpfloat],
    tetens_a: ta.wpfloat,
    tetens_b: ta.wpfloat,
) -> fa.CellField[ta.wpfloat]:
    """`qsat_water`/`qsat_ice` (mo_phy_schemes.f90:128,142).

    The two differ only in the Tetens pair, so they are one operator taking the
    coefficients. Which pair applies is a property of the *tile* -- `tile%is_glacier`
    in the Fortran, glacier taking ice and everything else taking water under
    `use_tmx` (mo_seb_land.f90:409-413) -- so the choice is made once by the caller,
    not per cell.
    """
    vapour_pressure = const.tetens_p0 * exp(
        tetens_a * (temperature - const.tmelt) / (temperature - tetens_b)
    )
    return _saturation_specific_humidity(vapour_pressure, pressure)


@gtx.field_operator
def _qsat_and_derivative(
    temperature: fa.CellField[ta.wpfloat],
    pressure: fa.CellField[ta.wpfloat],
    tetens_a: ta.wpfloat,
    tetens_b: ta.wpfloat,
) -> tuple[fa.CellField[ta.wpfloat], fa.CellField[ta.wpfloat]]:
    """Saturation humidity and its temperature derivative, as the Fortran takes it.

    `dQdT` is a one-sided difference over 1 mK rather than the analytic derivative
    (mo_seb_land.f90:1147-1152); reproducing ICON means reproducing that choice.
    """
    # The offset and its reciprocal are literals rather than named constants because
    # gt4py resolves only enum members and locals inside a field operator, not module
    # globals. They are a pair: 0.001 K and 1/0.001, exactly as the Fortran writes them.
    qsat = _qsat_tetens(temperature, pressure, tetens_a, tetens_b)
    qsat_shifted = _qsat_tetens(temperature + wpfloat("0.001"), pressure, tetens_a, tetens_b)
    return qsat, (qsat_shifted - qsat) * wpfloat("1000.0")


@gtx.field_operator
def _surface_temp_implicit(
    t_acoef: fa.CellField[ta.wpfloat],
    t_bcoef: fa.CellField[ta.wpfloat],
    q_acoef: fa.CellField[ta.wpfloat],
    q_bcoef: fa.CellField[ta.wpfloat],
    s_old: fa.CellField[ta.wpfloat],
    s_melt: fa.CellField[ta.wpfloat],
    qsat_old: fa.CellField[ta.wpfloat],
    dqsat_dt: fa.CellField[ta.wpfloat],
    net_radiation: fa.CellField[ta.wpfloat],
    ground_heat_flux: fa.CellField[ta.wpfloat],
    heat_trans_coef: fa.CellField[ta.wpfloat],
    fact_q_air: fa.CellField[ta.wpfloat],
    fact_qsat_srf: fa.CellField[ta.wpfloat],
    snow_fraction: fa.CellField[ta.wpfloat],
    ground_heat_capacity: fa.CellField[ta.wpfloat],
    le_freeze_pot: fa.CellField[ta.wpfloat],
    le_melt_pot: fa.CellField[ta.wpfloat],
    alpha: ta.wpfloat,
    delta_time: ta.wpfloat,
) -> tuple[fa.CellField[ta.wpfloat], fa.CellField[ta.wpfloat]]:
    """`surface_temp_implicit` (mo_seb_land.f90:1283), term for term.

    The two humidity weights arrive under the Fortran's *parameter* names `q_air`
    and `q_sat`, but the caller passes `fact_q_air` and `fact_qsat_srf`
    (mo_seb_land.f90:1181) -- weighting factors for a partially wet surface, not
    humidities. They keep their caller-side names here.
    """
    dt = alpha * delta_time
    cp_inv = wpfloat("1.0") / const.cvd
    ground_hcap_s = ground_heat_capacity * cp_inv
    s_melt_star = alpha * s_melt + (wpfloat("1.0") - alpha) * s_old

    latent_heat = const.lh_sublimate * snow_fraction + (
        const.lh_vaporise * (fact_qsat_srf - snow_fraction)
    )
    latent_heat_air = const.lh_sublimate * snow_fraction + (
        const.lh_vaporise * (fact_q_air - snow_fraction)
    )

    # (cp_inv * s_old) is the temperature again, but only to rounding: s_old is
    # t * cvd and cp_inv is 1/cvd, and the round trip is not the identity. The
    # Fortran's expression is kept verbatim for that reason.
    t_from_s = cp_inv * s_old
    thermal_response_term = dt * (
        cp_inv
        * wpfloat("4.0")
        * const.default_surface_emissivity
        * const.stefan_boltzmann
        * (t_from_s * t_from_s * t_from_s)
        - heat_trans_coef * (latent_heat_air * q_acoef - latent_heat) * cp_inv * dqsat_dt
    )
    sensible_heat_term = -dt * heat_trans_coef * (t_acoef - wpfloat("1.0"))
    energy_flux_term = dt * (
        net_radiation
        + heat_trans_coef * t_bcoef
        + heat_trans_coef
        * ((latent_heat_air * q_acoef - latent_heat) * qsat_old + latent_heat_air * q_bcoef)
        + ground_heat_flux
    )

    avail_phc_energy = (
        ground_hcap_s * (s_melt_star - s_old)
        - (
            thermal_response_term * (s_old - s_melt_star)
            - sensible_heat_term * s_melt_star
            + energy_flux_term
        )
        / alpha
    )

    # MAX on the melting side, MIN on the freezing side: both clip the phase change
    # to the energy the column actually has, with the sign convention that melting
    # is negative.
    le_phase_change = where(
        avail_phc_energy < wpfloat("0.0"),
        maximum(le_melt_pot, avail_phc_energy),
        where(
            avail_phc_energy > wpfloat("0.0"),
            minimum(le_freeze_pot, avail_phc_energy),
            wpfloat("0.0"),
        ),
    )

    denominator = ground_hcap_s + thermal_response_term + sensible_heat_term
    s_balance = ((ground_hcap_s + thermal_response_term) * s_old + energy_flux_term) / denominator
    s_with_phase_change = (
        (ground_hcap_s + thermal_response_term) * s_old + energy_flux_term + alpha * le_phase_change
    ) / denominator

    # Three-way branch of the Fortran: no phase change; phase change that the
    # available energy can pay for; and phase change clipped by the potential, where
    # the surface simply sits at the melting point.
    changing = abs(le_phase_change) > wpfloat("0.0")
    partial = changing & (abs(le_phase_change) < abs(avail_phc_energy))
    s_new = where(partial, s_with_phase_change, where(changing, s_melt_star, s_balance))
    return s_new, le_phase_change


@gtx.field_operator
def _surface_energy_balance(
    t: fa.CellField[ta.wpfloat],
    press_srf: fa.CellField[ta.wpfloat],
    t_acoef: fa.CellField[ta.wpfloat],
    t_bcoef: fa.CellField[ta.wpfloat],
    q_acoef: fa.CellField[ta.wpfloat],
    q_bcoef: fa.CellField[ta.wpfloat],
    rad_srf_net: fa.CellField[ta.wpfloat],
    heat_trans_coef: fa.CellField[ta.wpfloat],
    fact_q_air: fa.CellField[ta.wpfloat],
    fact_qsat_srf: fa.CellField[ta.wpfloat],
    grnd_hflx: fa.CellField[ta.wpfloat],
    hcap_grnd: fa.CellField[ta.wpfloat],
    fract_snow: fa.CellField[ta.wpfloat],
    le_freeze_pot: fa.CellField[ta.wpfloat],
    le_melt_pot: fa.CellField[ta.wpfloat],
    alpha: ta.wpfloat,
    delta_time: ta.wpfloat,
    tetens_a: ta.wpfloat,
    tetens_b: ta.wpfloat,
) -> tuple[
    fa.CellField[ta.wpfloat],
    fa.CellField[ta.wpfloat],
    fa.CellField[ta.wpfloat],
    fa.CellField[ta.wpfloat],
]:
    """One tmx SEB pass: the solve plus the algebra around it.

    `rad_net_star` is `rad_srf_net + stbo*zemiss_def*(t**4 - t_star**4)`
    (mo_seb_land.f90:1143). On the single pass this configuration takes,
    `t_star` is still `t`, so the correction is identically zero and the net
    radiation enters unmodified. It is written out rather than folded away so that
    turning `niter_tmx` up later is a change of loop bound, not of algebra.
    """
    qsat_star, dqsat_dt = _qsat_and_derivative(t, press_srf, tetens_a, tetens_b)

    # t2s_conv is cvd exactly (see the module docstring), so s_old and s_melt are
    # temperatures scaled by a constant.
    s_old = t * const.cvd
    # Constant, but broadcast rather than folded away: `surface_temp_implicit` takes
    # s_melt per cell in the Fortran, and it is only constant here because the coupled
    # tmx path drops the humidity correction from surface_dry_static_energy.
    s_melt = broadcast(const.tmelt * const.cvd, (dims.CellDim,))
    rad_net_star = rad_srf_net

    s_star, le_phase_change = _surface_temp_implicit(
        t_acoef=t_acoef,
        t_bcoef=t_bcoef,
        q_acoef=q_acoef,
        q_bcoef=q_bcoef,
        s_old=s_old,
        s_melt=s_melt,
        qsat_old=qsat_star,
        dqsat_dt=dqsat_dt,
        net_radiation=rad_net_star,
        ground_heat_flux=grnd_hflx,
        heat_trans_coef=heat_trans_coef,
        fact_q_air=fact_q_air,
        fact_qsat_srf=fact_qsat_srf,
        snow_fraction=fract_snow,
        ground_heat_capacity=hcap_grnd,
        le_freeze_pot=le_freeze_pot,
        le_melt_pot=le_melt_pot,
        alpha=alpha,
        delta_time=delta_time,
    )

    t_unfilt = s_star / const.cvd
    # qsat_star is carried forward to the new temperature by the same one-sided
    # derivative used to build it (mo_seb_land.f90:1196).
    qsat_new = qsat_star + dqsat_dt * (t_unfilt - t)
    return s_star, t_unfilt, qsat_new, le_phase_change


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def surface_energy_balance(
    t: fa.CellField[ta.wpfloat],
    press_srf: fa.CellField[ta.wpfloat],
    t_acoef: fa.CellField[ta.wpfloat],
    t_bcoef: fa.CellField[ta.wpfloat],
    q_acoef: fa.CellField[ta.wpfloat],
    q_bcoef: fa.CellField[ta.wpfloat],
    rad_srf_net: fa.CellField[ta.wpfloat],
    heat_trans_coef: fa.CellField[ta.wpfloat],
    fact_q_air: fa.CellField[ta.wpfloat],
    fact_qsat_srf: fa.CellField[ta.wpfloat],
    grnd_hflx: fa.CellField[ta.wpfloat],
    hcap_grnd: fa.CellField[ta.wpfloat],
    fract_snow: fa.CellField[ta.wpfloat],
    le_freeze_pot: fa.CellField[ta.wpfloat],
    le_melt_pot: fa.CellField[ta.wpfloat],
    alpha: ta.wpfloat,
    delta_time: ta.wpfloat,
    tetens_a: ta.wpfloat,
    tetens_b: ta.wpfloat,
    s_star: fa.CellField[ta.wpfloat],
    t_unfilt: fa.CellField[ta.wpfloat],
    qsat_star: fa.CellField[ta.wpfloat],
    le_phase_change: fa.CellField[ta.wpfloat],
    horizontal_start: gtx.int32,
    horizontal_end: gtx.int32,
):
    _surface_energy_balance(
        t,
        press_srf,
        t_acoef,
        t_bcoef,
        q_acoef,
        q_bcoef,
        rad_srf_net,
        heat_trans_coef,
        fact_q_air,
        fact_qsat_srf,
        grnd_hflx,
        hcap_grnd,
        fract_snow,
        le_freeze_pot,
        le_melt_pot,
        alpha,
        delta_time,
        tetens_a,
        tetens_b,
        out=(s_star, t_unfilt, qsat_star, le_phase_change),
        domain={dims.CellDim: (horizontal_start, horizontal_end)},
    )
