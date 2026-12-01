# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""The states the driver passes between the components."""

from __future__ import annotations

import dataclasses
import datetime
from collections.abc import Iterator
from typing import Final

from icon4py.model.common import (
    dtype,
    field,
    places,
    quantities as qty,
    state,
    utils as common_utils,
)
from icon4py.model.common.dtype import Vp, Wp


class PrognosticState(state.State):
    """ICON's t_nh_prog without the tracers: advanced once per dynamics substep."""

    rho: field.Field[qty.Rho, places.CellK, dtype.Float[Wp]]
    w: field.Field[qty.W, places.CellKHalf, dtype.Float[Wp]]
    vn: field.Field[qty.Vn, places.EdgeK, dtype.Float[Wp]]
    exner: field.Field[qty.Exner, places.CellK, dtype.Float[Wp]]
    theta_v: field.Field[qty.ThetaV, places.CellK, dtype.Float[Wp]]


class TracerState(state.State):
    """
    The tracers of ICON's t_nh_prog, advanced once per model time step.

    The leaves are optional: `TracerConfig` says which tracers are active, the others are None.
    """

    qv: field.Field[qty.Qv, places.CellK, dtype.Float[Wp]] | None = None
    qc: field.Field[qty.Qc, places.CellK, dtype.Float[Wp]] | None = None
    qi: field.Field[qty.Qi, places.CellK, dtype.Float[Wp]] | None = None
    qr: field.Field[qty.Qr, places.CellK, dtype.Float[Wp]] | None = None
    qs: field.Field[qty.Qs, places.CellK, dtype.Float[Wp]] | None = None
    qg: field.Field[qty.Qg, places.CellK, dtype.Float[Wp]] | None = None


#: the tracer names, in ICON's order (QV=0, QC=1, QI=2, QR=3, QS=4, QG=5)
TRACERS: Final[tuple[str, ...]] = ("qv", "qc", "qi", "qr", "qs", "qg")


@dataclasses.dataclass(frozen=True)
class TracerConfig:
    """
    Which tracers are active in the model configuration.

    Each boolean field indicates whether the corresponding tracer is active.
    Used instead of a raw ``ntracer: int`` to provide type-safe tracer selection.
    """

    qv: bool = False
    qc: bool = False
    qi: bool = False
    qr: bool = False
    qs: bool = False
    qg: bool = False

    @classmethod
    def all(cls) -> TracerConfig:
        return cls(qv=True, qc=True, qi=True, qr=True, qs=True, qg=True)

    @classmethod
    def none(cls) -> TracerConfig:
        return cls()

    @classmethod
    def from_ntracer(cls, ntracer: int) -> TracerConfig:
        """
        Build a ``TracerConfig`` from a Fortran ``ntracer`` count.

        Fortran ICON uses a fixed tracer ordering defined above in TRACERS.
        The first *ntracer* entries in this order are considered active.

        Raises:
            ValueError: if ntracer is outside the valid range.
        """
        n = len(TRACERS)
        if not 0 <= ntracer <= n:
            raise ValueError(f"Invalid 'ntracer': must be between 0 and {n}, got {ntracer}.")
        return cls(**{name: i < ntracer for i, name in enumerate(TRACERS)})

    @property
    def nactive(self) -> int:
        return sum(dataclasses.asdict(self).values())

    @property
    def active_names(self) -> tuple[str, ...]:
        return tuple(name for name in TRACERS if getattr(self, name))

    def __iter__(self) -> Iterator[str]:
        return iter(self.active_names)

    def __len__(self) -> int:
        return self.nactive

    def __contains__(self, name: str) -> bool:
        return name in TRACERS and getattr(self, name)

    def __str__(self) -> str:
        names = ", ".join(self.active_names)
        return names if names else "none"


class PrepAdvection(state.State):
    """The fluxes the dycore accumulates over the substeps for the tracer advection."""

    # TODO(jcanton, msimberg): part 02 fix this. `(quantity, dims)` does not identify a leaf in
    # this tree: six states declare two leaves with one identity, `vn_traj`/`vn` among them, and
    # `Advection.Input.airmass_now`/`.airmass_new` are two leaves of one component `Input`.
    # `collect` therefore either raises AmbiguousSource or quietly picks the wrong buffer.
    # Discuss whether a second leaf of one identity needs a quantity of its own.
    vn_traj: field.Field[qty.Vn, places.EdgeK, dtype.Float[Wp]]
    mass_flx_me: field.Field[qty.HorizontalMassFlux, places.EdgeK, dtype.Float[Wp]]
    dynamical_vertical_mass_flux_at_cells_on_half_levels: field.Field[
        qty.VerticalMassFlux, places.CellKHalf, dtype.Float[Wp]
    ]
    """Declared as mass_flx_ic in ICON."""
    dynamical_vertical_volumetric_flux_at_cells_on_half_levels: field.Field[
        qty.VerticalVolumetricFlux, places.CellKHalf, dtype.Float[Wp]
    ]
    """Declared as vol_flx_ic in ICON."""


class DycoreForcing(state.State):
    """
    The tendencies and increments the dycore reads but does not produce.

    The lateral boundary tendencies (grf_tend_*), the slow physics tendencies (ddt_*_phy) and
    the increments of the incremental analysis update (*_incr), filled by the prescribed
    tendencies, the physics or the initial condition.
    """

    exner_tendency_due_to_slow_physics: field.Field[
        qty.ExnerTendencyDueToSlowPhysics, places.CellK, dtype.Float[Vp]
    ]
    """Declared as ddt_exner_phy in ICON."""
    normal_wind_tendency_due_to_slow_physics_process: field.Field[
        qty.NormalWindTendencyDueToSlowPhysics, places.EdgeK, dtype.Float[Vp]
    ]
    """Declared as ddt_vn_phy in ICON."""
    grf_tend_rho: field.Field[qty.GrfTendencyOfRho, places.CellK, dtype.Float[Wp]]
    grf_tend_thv: field.Field[qty.GrfTendencyOfThetaV, places.CellK, dtype.Float[Wp]]
    grf_tend_w: field.Field[qty.GrfTendencyOfW, places.CellKHalf, dtype.Float[Wp]]
    grf_tend_vn: field.Field[qty.GrfTendencyOfVn, places.EdgeK, dtype.Float[Wp]]
    rho_iau_increment: field.Field[qty.RhoIauIncrement, places.CellK, dtype.Float[Vp]]
    """Declared as rho_incr in ICON."""
    normal_wind_iau_increment: field.Field[
        qty.NormalWindIauIncrement, places.EdgeK, dtype.Float[Vp]
    ]
    """Declared as vn_incr in ICON."""
    exner_iau_increment: field.Field[qty.ExnerIauIncrement, places.CellK, dtype.Float[Vp]]
    """Declared as exner_incr in ICON."""


class DycoreDiagnostics(state.State):
    """
    The diagnostics the dycore keeps from one substep to the next, owned by the driver.

    The advective tendencies are predictor/corrector pairs the driver swaps between the
    substeps (`_update_time_levels_for_velocity_tendencies`); the initial condition fills the
    perturbed exner function and, on a restart, the pairs. The dycore raises `max_vertical_cfl`
    over the substeps; the driver reads and resets it. The interpolated winds, densities and
    fluxes are ICON's `t_nh_diag` fields: the next substep reads some of them (`vt`, `w_concorr_c`,
    `rho_ic`), ICON outside the dycore the others.
    """

    perturbed_exner_at_cells_on_model_levels: field.Field[
        qty.PerturbedExner, places.CellK, dtype.Float[Wp]
    ]
    """Declared as exner_pr in ICON."""
    exner_dynamical_increment: field.Field[
        qty.ExnerDynamicalIncrement, places.CellK, dtype.Float[Vp]
    ]
    """Declared as exner_dyn_incr in ICON."""
    normal_wind_advective_tendency: common_utils.PredictorCorrectorPair[
        field.Field[qty.NormalWindAdvectiveTendency, places.EdgeK, dtype.Float[Vp]]
    ]
    """Declared as ddt_vn_apc_pc in ICON."""
    vertical_wind_advective_tendency: common_utils.PredictorCorrectorPair[
        field.Field[qty.VerticalWindAdvectiveTendency, places.CellKHalf, dtype.Float[Vp]]
    ]
    """Declared as ddt_w_adv_pc in ICON."""
    max_vertical_cfl: field.Field[qty.MaxVerticalCflNumber, places.Scalar, dtype.Float[Wp]]
    """Declared as max_vcfl_dyn in ICON. Kept on the device as a 0-d field
    rather than a float so that updating it needs no host synchronization. """
    tangential_wind: field.Field[qty.TangentialWind, places.EdgeK, dtype.Float[Vp]]
    """Declared as vt in ICON."""
    vn_on_half_levels: field.Field[qty.Vn, places.EdgeKHalf, dtype.Float[Vp]]
    """Declared as vn_ie in ICON."""
    contravariant_correction_at_cells_on_half_levels: field.Field[
        qty.ContravariantCorrection, places.CellKHalf, dtype.Float[Vp]
    ]
    """Declared as w_concorr_c in ICON."""
    theta_v_at_cells_on_half_levels: field.Field[qty.ThetaV, places.CellKHalf, dtype.Float[Wp]]
    """Declared as theta_v_ic in ICON."""
    rho_at_cells_on_half_levels: field.Field[qty.Rho, places.CellKHalf, dtype.Float[Wp]]
    """Declared as rho_ic in ICON."""
    mass_flux_at_edges_on_model_levels: field.Field[
        qty.HorizontalMassFlux, places.EdgeK, dtype.Float[Wp]
    ]
    """Declared as mass_fl_e in ICON."""


class DiffusionDiagnostics(state.State):
    """The diagnostics of the diffusion (turbulence fields of ICON's t_nh_diag), owned by the driver."""

    hdef_ic: field.Field[qty.HorizontalWindDeformation, places.CellKHalf, dtype.Float[Vp]]
    div_ic: field.Field[qty.Divergence, places.CellKHalf, dtype.Float[Vp]]
    dwdx: field.Field[qty.ZonalGradientOfW, places.CellKHalf, dtype.Float[Vp]]
    dwdy: field.Field[qty.MeridionalGradientOfW, places.CellKHalf, dtype.Float[Vp]]


class AdvectionDiagnostics(state.State):
    """The diagnostics of the tracer advection, owned by the driver."""

    airmass_now: field.Field[qty.AirMass, places.CellK, dtype.Float[Wp]]
    airmass_new: field.Field[qty.AirMass, places.CellK, dtype.Float[Wp]]
    grf_tend_tracer: field.Field[qty.GrfTendencyOfTracer, places.CellK, dtype.Float[Wp]]
    hfl_tracer: field.Field[qty.HorizontalTracerFlux, places.EdgeK, dtype.Float[Wp]]
    vfl_tracer: field.Field[qty.VerticalTracerFlux, places.CellKHalf, dtype.Float[Wp]]


class Diagnostics(state.State):
    """ICON's t_nh_diag fields the physics reads and the output writes."""

    pressure: field.Field[qty.Pressure, places.CellK, dtype.Float[Wp]]
    pressure_ifc: field.Field[qty.Pressure, places.CellKHalf, dtype.Float[Wp]]
    temperature: field.Field[qty.Temperature, places.CellK, dtype.Float[Wp]]
    virtual_temperature: field.Field[qty.VirtualTemperature, places.CellK, dtype.Float[Wp]]
    u: field.Field[qty.U, places.CellK, dtype.Float[Wp]]
    v: field.Field[qty.V, places.CellK, dtype.Float[Wp]]


@dataclasses.dataclass(frozen=True, kw_only=True)
class StepInfo:
    """The driver's time variables of one step; plain values, not quantities."""

    dtime: float
    substep_dtime: float
    ndyn_substeps: int
    step_index: int
    simulation_time: datetime.datetime
