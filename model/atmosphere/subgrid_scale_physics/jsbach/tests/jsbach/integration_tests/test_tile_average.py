# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
from __future__ import annotations

from typing import TYPE_CHECKING

import gt4py.next as gtx
import pytest

from icon4py.model.atmosphere.subgrid_scale_physics.jsbach import jsbach_states, tile_average
from icon4py.model.common import dimension as dims, model_backends
from icon4py.model.testing.fixtures import backend, backend_allocator

from ..fixtures import *  # noqa: F403
from . import utils


if TYPE_CHECKING:
    import gt4py.next.typing as gtx_typing

    from icon4py.model.common.decomposition import definitions as decomposition
    from icon4py.model.common.grid import icon as icon_grid_
    from icon4py.model.testing import definitions, serialbox as sb


def _construct_surface_fields(
    data_provider: sb.IconSerialDataProvider, *, date: str, tile: str, initial_call: bool
) -> jsbach_states.SurfaceFields:
    step = {"date": date, "tile": tile, "initial_call": initial_call}
    entry = data_provider.from_savepoint_jsbach_entry(**step)
    surface_layer = data_provider.from_savepoint_jsbach_surface_layer_exit(**step)
    balance = data_provider.from_savepoint_jsbach_energy_balance_exit(**step)
    evaporation = data_provider.from_savepoint_jsbach_evaporation_exit(**step)
    heat_fluxes = data_provider.from_savepoint_jsbach_heat_fluxes_exit(**step)
    hydrology = data_provider.from_savepoint_jsbach_surface_hydrology_exit(**step)
    albedo = data_provider.from_savepoint_jsbach_albedo_exit(**step)
    temperature = (
        balance if tile == "lake" else data_provider.from_savepoint_jsbach_temperature_exit(**step)
    )
    return jsbach_states.SurfaceFields(
        surface_temperature=temperature.seb_t(),
        radiative_temperature_pow4=temperature.seb_t_rad4(),
        effective_temperature_pow4=balance.seb_t_eff4(),
        saturation_humidity=balance.seb_qsat_star(),
        visible_albedo=albedo.rad_alb_vis(),
        near_infrared_albedo=albedo.rad_alb_nir(),
        momentum_roughness_length=(
            entry.turb_rough_m() if tile == "veg" else surface_layer.turb_rough_m()
        ),
        momentum_drag_coefficient=surface_layer.turb_km(),
        heat_drag_coefficient=surface_layer.turb_kh(),
        heat_interpolation_factor_2m=surface_layer.turb_interp_fac_2m(),
        temperature_interpolation_term=balance.turb_interp_fac_tsfc(),
        momentum_interpolation_factor_10m=surface_layer.turb_interp_fac_10m(),
        evapotranspiration=evaporation.hydro_evapotrans(),
        latent_heat_flux=heat_fluxes.seb_latent_hflx(),
        sensible_heat_flux=heat_fluxes.seb_sensible_hflx(),
        canopy_snow_melt_heat=hydrology.hydro_q_snocpymlt(),
    )


@pytest.mark.datatest
@pytest.mark.parametrize("experiment_description, date, initial_call", utils.STEPS)
def test_tile_average(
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
    config = experiment.config.jsbach
    assert config is not None
    lake, glacier, vegetation = (
        _construct_surface_fields(data_provider, date=date, tile=tile, initial_call=initial_call)
        for tile in ("lake", "glac", "veg")
    )
    tile_fractions = jsbach_states.TileFractions(
        *(
            data_provider.from_savepoint_jsbach_entry(
                date=date, tile=tile, initial_call=initial_call
            ).tile_fract()
            for tile in ("lake", "glac", "veg")
        )
    )
    average = utils.allocate(jsbach_states.SurfaceFields, icon_grid, backend_allocator)
    reference = data_provider.from_savepoint_jsbach_exit(
        date=date, tile="box", initial_call=initial_call
    )

    tile_average.TileAverage(
        grid=icon_grid, config=config, tile_fractions=tile_fractions, backend=backend
    ).run(lake=lake, glacier=glacier, vegetation=vegetation, average=average)

    land_fraction = (
        tile_fractions.lake.asnumpy()
        + tile_fractions.glacier.asnumpy()
        + tile_fractions.vegetation.asnumpy()
    )
    # Worst difference times 1.1, rounded up to one digit
    utils.assert_fields_on_tile(
        {
            # measured atol=5.7e-14, rtol=2.2e-16
            "t": (average.surface_temperature, reference.seb_t(), 0.0, 3e-16),
            # measured atol=1.9e-6, rtol=2.2e-16
            "t_rad4": (average.radiative_temperature_pow4, reference.seb_t_rad4(), 0.0, 3e-16),
            # measured atol=1.9e-6, rtol=2.2e-16
            "t_eff4": (average.effective_temperature_pow4, reference.seb_t_eff4(), 0.0, 3e-16),
            # measured atol=1.4e-17, rtol=2.2e-16
            "qsat_star": (average.saturation_humidity, reference.seb_qsat_star(), 0.0, 3e-16),
            # measured atol=1.1e-16, rtol=2.2e-16
            "alb_vis": (average.visible_albedo, reference.rad_alb_vis(), 0.0, 3e-16),
            # measured atol=1.1e-16, rtol=2.2e-16
            "alb_nir": (average.near_infrared_albedo, reference.rad_alb_nir(), 0.0, 3e-16),
            # measured atol=2.7e-15, rtol=2.8e-15
            "rough_m": (average.momentum_roughness_length, reference.turb_rough_m(), 0.0, 4e-15),
            # measured atol=1.1e-16, rtol=2.2e-16
            "km": (average.momentum_drag_coefficient, reference.turb_km(), 0.0, 3e-16),
            # measured atol=8.9e-16, rtol=2.2e-16
            "kh": (average.heat_drag_coefficient, reference.turb_kh(), 0.0, 3e-16),
            # measured atol=8.9e-16, rtol=2.2e-16
            "interp_fac_2m": (
                average.heat_interpolation_factor_2m,
                reference.turb_interp_fac_2m(),
                0.0,
                3e-16,
            ),
            # measured atol=2.3e-13, rtol=2.2e-16
            "interp_fac_tsfc": (
                average.temperature_interpolation_term,
                reference.turb_interp_fac_tsfc(),
                0.0,
                3e-16,
            ),
            # measured atol=8.9e-16, rtol=2.2e-16
            "interp_fac_10m": (
                average.momentum_interpolation_factor_10m,
                reference.turb_interp_fac_10m(),
                0.0,
                3e-16,
            ),
            # measured atol=8.7e-19, rtol=2.6e-14
            "evapotrans": (average.evapotranspiration, reference.hydro_evapotrans(), 1e-18, 0.0),
            # measured atol=1.8e-12, rtol=1.2e-14
            "latent_hflx": (average.latent_heat_flux, reference.seb_latent_hflx(), 3e-12, 0.0),
            # measured atol=7.3e-12, rtol=1.7e-13
            "sensible_hflx": (
                average.sensible_heat_flux,
                reference.seb_sensible_hflx(),
                9e-12,
                0.0,
            ),
            # measured atol=0.0, rtol=0.0
            "q_snocpymlt": (average.canopy_snow_melt_heat, reference.hydro_q_snocpymlt(), 0.0, 0.0),
        },
        tile_fraction=gtx.as_field((dims.CellDim,), land_fraction),
        owner_mask=decomposition_info.owner_mask(dims.CellDim),
    )
