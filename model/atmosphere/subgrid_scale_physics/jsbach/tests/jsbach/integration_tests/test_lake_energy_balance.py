# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import pytest

from icon4py.model.atmosphere.subgrid_scale_physics.jsbach import jsbach_states, lake_energy_balance
from icon4py.model.common import dimension as dims, model_backends
from icon4py.model.testing.fixtures import backend, backend_allocator

from ..fixtures import *  # noqa: F403
from . import utils


if TYPE_CHECKING:
    import gt4py.next.typing as gtx_typing

    from icon4py.model.common.decomposition import definitions as decomposition
    from icon4py.model.common.grid import icon as icon_grid_
    from icon4py.model.testing import definitions, serialbox as sb


@pytest.mark.datatest
@pytest.mark.parametrize("experiment_description, date, initial_call", utils.STEPS)
def test_lake_energy_balance(
    *,
    data_provider: sb.IconSerialDataProvider,
    decomposition_info: decomposition.DecompositionInfo,
    icon_grid: icon_grid_.IconGrid,
    experiment: definitions.Experiment,
    backend: model_backends.BackendLike,
    backend_allocator: gtx_typing.Allocator,
    date: str,
    initial_call: bool,
) -> None:
    step = {"date": date, "tile": "lake", "initial_call": initial_call}
    entry = data_provider.from_savepoint_jsbach_entry(**step)
    radiation_exit = data_provider.from_savepoint_jsbach_surface_radiation_exit(**step)
    layer_exit = data_provider.from_savepoint_jsbach_surface_layer_exit(**step)
    fractions_exit = data_provider.from_savepoint_jsbach_wet_fractions_exit(pass_number=1, **step)
    reference = data_provider.from_savepoint_jsbach_energy_balance_exit(**step)
    new_state = utils.allocate(jsbach_states.LakeState, icon_grid, backend_allocator)
    balance = utils.allocate(jsbach_states.LakeBalance, icon_grid, backend_allocator)
    config = experiment.config.jsbach
    assert config is not None

    lake_energy_balance.LakeEnergyBalance(grid=icon_grid, config=config, backend=backend).run(
        forcing=utils.construct_forcing(entry),
        state=utils.construct_lake_state(entry),
        radiation=jsbach_states.LakeRadiation(
            water_net_radiation=radiation_exit.rad_rad_net_lwtr(),
            ice_net_radiation=radiation_exit.rad_rad_net_lice(),
        ),
        exchange=dataclasses.replace(
            utils.allocate(jsbach_states.SurfaceExchange, icon_grid, backend_allocator),
            heat_interpolation_factor_2m=layer_exit.turb_interp_fac_2m(),
        ),
        ice_snow_fraction=fractions_exit.hydro_fract_snow_lice(),
        new_state=new_state,
        balance=balance,
        dtime=entry.dtime(),
    )

    # Worst difference times 1.1, rounded up to one digit
    utils.assert_fields_on_tile(
        {
            # measured atol=1.1e-13, rtol=4.2e-16
            "t": (new_state.surface_temperature, reference.seb_t(), 0.0, 5e-16),
            # measured atol=0.0e+00, rtol=0.0e+00
            "t_lwtr": (new_state.water_temperature, reference.seb_t_lwtr(), 0.0, 0.0),
            # measured atol=1.1e-13, rtol=4.2e-16
            "t_lice": (new_state.ice_temperature, reference.seb_t_lice(), 0.0, 5e-16),
            # measured atol=0.0e+00, rtol=0.0e+00
            "fract_lice": (new_state.ice_fraction, reference.seb_fract_lice(), 0.0, 0.0),
            # measured atol=0.0e+00, rtol=0.0e+00
            "depth_lice": (new_state.ice_thickness, reference.seb_depth_lice(), 0.0, 0.0),
            # measured atol=0.0e+00, rtol=0.0e+00
            "weq_snow_lice": (new_state.ice_snow, reference.hydro_weq_snow_lice(), 0.0, 0.0),
            # measured atol=0.0e+00, rtol=0.0e+00
            "hflx_form_ice": (
                new_state.ice_formation_heat_flux,
                reference.seb_hflx_form_ice(),
                0.0,
                0.0,
            ),
            # measured atol=4.9e-12, rtol=1.1e-13
            "hflx_cond_ice": (
                new_state.ice_conductive_heat_flux,
                reference.seb_hflx_cond_ice(),
                0.0,
                2e-13,
            ),
            # measured atol=0.0e+00, rtol=0.0e+00
            "hflx_melt_lice": (
                new_state.ice_melt_heat_flux,
                reference.seb_hflx_melt_lice(),
                0.0,
                0.0,
            ),
            # measured atol=8.6e-06, rtol=1.6e-15
            "t_rad4": (balance.radiative_temperature_pow4, reference.seb_t_rad4(), 0.0, 2e-15),
            # measured atol=8.6e-06, rtol=1.6e-15
            "t_eff4": (balance.effective_temperature_pow4, reference.seb_t_eff4(), 0.0, 2e-15),
            # measured atol=3.5e-17, rtol=9.5e-15
            "qsat_star": (balance.saturation_humidity, reference.seb_qsat_star(), 0.0, 2e-14),
            # measured atol=3.5e-18, rtol=6.1e-16
            "qsat_lwtr": (balance.water_saturation_humidity, reference.seb_qsat_lwtr(), 0.0, 7e-16),
            # measured atol=3.5e-17, rtol=9.5e-15
            "qsat_lice": (balance.ice_saturation_humidity, reference.seb_qsat_lice(), 0.0, 2e-14),
            # measured atol=0.0e+00, rtol=0.0e+00
            "s_lwtr": (balance.water_static_energy, reference.seb_s_lwtr(), 0.0, 0.0),
            # measured atol=8.7e-11, rtol=4.5e-16
            "s_lice": (balance.ice_static_energy, reference.seb_s_lice(), 0.0, 5e-16),
            # measured atol=1.1e-13, rtol=4.6e-16
            "interp_fac_tsfc": (
                balance.temperature_interpolation_term,
                reference.turb_interp_fac_tsfc(),
                0.0,
                6e-16,
            ),
        },
        tile_fraction=entry.tile_fract(),
        owner_mask=decomposition_info.owner_mask(dims.CellDim),
    )
