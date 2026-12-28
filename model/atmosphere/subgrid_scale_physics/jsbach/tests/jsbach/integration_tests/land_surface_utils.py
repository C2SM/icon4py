# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""One step of the whole land scheme from the savepoints, shared by the serial and MPI tests."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Final

from icon4py.model.atmosphere.subgrid_scale_physics.jsbach import jsbach_states, land_surface
from icon4py.model.common import dimension as dims, model_backends, time, type_alias as ta

from . import utils


if TYPE_CHECKING:
    import gt4py.next.typing as gtx_typing

    from icon4py.model.common.decomposition import definitions as decomposition
    from icon4py.model.common.grid import icon as icon_grid_
    from icon4py.model.testing import definitions, serialbox as sb


# Worst difference of all tiles and of both tests times 1.1, rounded up to one digit. The other
# fields are equal
_TOLERANCES: Final = {
    # measured atol=2.4e-11, rtol=9.7e-14
    "surface_temperature": (0.0, 2e-13),
    # measured atol=1.1e-13, rtol=4.2e-16
    "ice_temperature": (0.0, 5e-16),
    # measured atol=4.9e-12, rtol=1.1e-13
    "ice_conductive_heat_flux": (0.0, 2e-13),
    # measured atol=2.5e-12, rtol=9.9e-13
    "water_latent_heat_flux": (0.0, 2e-12),
    # measured atol=2.0e-12, rtol=9.9e-13
    "ice_latent_heat_flux": (0.0, 2e-12),
    # measured atol=8.1e-13, rtol=1.8e-11
    "water_sensible_heat_flux": (9e-13, 0.0),
    # measured atol=2.1e-12, rtol=2.3e-11
    "ice_sensible_heat_flux": (3e-12, 0.0),
    # measured atol=4.8e-14, rtol=1.2e-10
    "ground_snow_fraction": (6e-14, 0.0),
    # measured atol=1.1e-11, rtol=7.0e+02
    "ground_heat_flux": (2e-11, 0.0),
    # measured atol=5.4e-09, rtol=3.9e-14
    "ground_heat_capacity": (0.0, 5e-14),
    # measured atol=1.1e-12, rtol=4.4e-12
    "air_humidity_factor": (2e-12, 0.0),
    # measured atol=1.1e-12, rtol=4.4e-12
    "surface_humidity_factor": (2e-12, 0.0),
    # measured atol=1.7e-13, rtol=4.1e-13
    "visible_albedo": (0.0, 5e-13),
    # measured atol=1.7e-13, rtol=4.1e-13
    "near_infrared_albedo": (0.0, 5e-13),
    # measured atol=1.5e-12, rtol=5.4e-15
    "soil_temperature": (0.0, 6e-15),
    # measured atol=4.0e-13, rtol=1.3e-15
    "soil_temperature_acoef": (0.0, 2e-15),
    # measured atol=7.5e-17, rtol=5.5e-14
    "soil_temperature_bcoef": (0.0, 7e-14),
    # measured atol=1.1e-12, rtol=1.2e-11
    "transpiration_humidity_factor": (2e-12, 0.0),
    # measured atol=1.0e-08, rtol=3.9e+20
    "residual_phase_change_heat": (2e-8, 0.0),
    # measured atol=1.3e-17, rtol=1.0e-10
    "skin_water": (2e-17, 0.0),
    # measured atol=2.3e-16, rtol=3.9e-10
    "canopy_snow": (3e-16, 0.0),
    # measured atol=2.0e-15, rtol=8.1e-11
    "ground_snow": (3e-15, 0.0),
    # measured atol=1.7e-13, rtol=2.4e-15
    "snow_density": (0.0, 3e-15),
    # measured atol=3.3e-15, rtol=5.7e+29
    "soil_water": (4e-15, 0.0),
    # measured atol=3.6e-15, rtol=1.6e+00
    "soil_ice": (4e-15, 0.0),
    # measured atol=5.7e-13, rtol=7.5e-12
    "max_supercooled_water": (7e-13, 0.0),
    # measured atol=8.5e-14, rtol=4.9e-11
    "snow_layer_thickness": (1e-13, 0.0),
    # measured atol=2.4e-11, rtol=9.7e-14
    "snow_temperature": (0.0, 2e-13),
    # measured atol=2.9e-12, rtol=1.1e-14
    "snow_temperature_acoef": (0.0, 2e-14),
    # measured atol=1.0e-14, rtol=4.6e-13
    "snow_temperature_bcoef": (0.0, 6e-13),
    # measured atol=1.4e-03, rtol=3.8e-13
    "radiative_temperature_pow4": (0.0, 5e-13),
    # measured atol=1.6e-03, rtol=4.5e-13
    "effective_temperature_pow4": (0.0, 5e-13),
    # measured atol=3.7e-14, rtol=8.9e-11
    "saturation_humidity": (5e-14, 0.0),
    # measured atol=2.7e-15, rtol=2.8e-15
    "momentum_roughness_length": (0.0, 4e-15),
    # measured atol=1.5e-13, rtol=2.4e-11
    "momentum_drag_coefficient": (2e-13, 0.0),
    # measured atol=2.9e-13, rtol=2.4e-11
    "heat_drag_coefficient": (4e-13, 0.0),
    # measured atol=1.5e-12, rtol=5.2e-12
    "heat_interpolation_factor_2m": (2e-12, 0.0),
    # measured atol=3.8e-10, rtol=5.2e-12
    "temperature_interpolation_term": (5e-10, 0.0),
    # measured atol=1.9e-12, rtol=2.8e-12
    "momentum_interpolation_factor_10m": (3e-12, 0.0),
    # measured atol=3.5e-15, rtol=3.3e-01
    "evapotranspiration": (4e-15, 0.0),
    # measured atol=9.7e-09, rtol=2.2e+01
    "latent_heat_flux": (2e-8, 0.0),
    # measured atol=8.8e-09, rtol=5.8e-10
    "sensible_heat_flux": (1e-8, 0.0),
    # measured atol=5.8e-12, rtol=1.0e-10
    "canopy_snow_melt_heat": (7e-12, 0.0),
}


@dataclasses.dataclass(frozen=True)
class LandSurfaceStep:
    """The inputs and results of a step."""

    dtime: ta.wpfloat
    tile_fractions: jsbach_states.TileFractions
    forcing: jsbach_states.AtmosphericForcing
    state: jsbach_states.TileStates
    new_state: jsbach_states.TileStates
    water_outflow: jsbach_states.WaterOutflow
    average: jsbach_states.SurfaceFields


def get_entries(
    data_provider: sb.IconSerialDataProvider, *, date: str, initial_call: bool
) -> dict[str, sb.JsbachEntrySavepoint]:
    return {
        tile: data_provider.from_savepoint_jsbach_entry(
            date=date, tile=name, initial_call=initial_call
        )
        for tile, name in utils.TILES.items()
    }


def construct_land_surface(
    entries: dict[str, sb.JsbachEntrySavepoint],
    *,
    icon_grid: icon_grid_.IconGrid,
    experiment: definitions.Experiment,
    backend: model_backends.BackendLike,
) -> land_surface.LandSurface:
    config = experiment.config.jsbach
    assert config is not None
    return land_surface.LandSurface(
        grid=icon_grid,
        config=config,
        parameters=utils.construct_vegetation_parameters(entries["vegetation"]),
        soil_layers=utils.construct_soil_layers(entries["vegetation"]),
        tile_fractions=_construct_tile_fractions(entries),
        backend=backend,
    )


def run_step(
    land: land_surface.LandSurface,
    *,
    data_provider: sb.IconSerialDataProvider,
    icon_grid: icon_grid_.IconGrid,
    experiment: definitions.Experiment,
    allocator: gtx_typing.Allocator,
    date: str,
    initial_call: bool,
    state: jsbach_states.TileStates | None = None,
) -> LandSurfaceStep:
    """Run a step from `state`, or from the state in the archive."""
    entries = get_entries(data_provider, date=date, initial_call=initial_call)
    metadata = entries["lake"].get_metadata("dtime", "is_first_step", "is_radiation_next")
    step = LandSurfaceStep(
        dtime=ta.wpfloat(metadata["dtime"]),
        tile_fractions=_construct_tile_fractions(entries),
        forcing=utils.construct_forcing(entries["lake"]),
        state=utils.construct_tile_states(entries) if state is None else state,
        new_state=jsbach_states.TileStates(
            lake=utils.allocate(jsbach_states.LakeState, icon_grid, allocator),
            glacier=utils.allocate(jsbach_states.GlacierState, icon_grid, allocator),
            vegetation=utils.allocate(jsbach_states.VegetationState, icon_grid, allocator),
        ),
        water_outflow=jsbach_states.WaterOutflow(
            lake=utils.allocate(jsbach_states.SurfaceRunoff, icon_grid, allocator),
            glacier=utils.allocate(jsbach_states.SurfaceRunoff, icon_grid, allocator),
            vegetation=utils.allocate(jsbach_states.VegetationDrainage, icon_grid, allocator),
        ),
        average=utils.allocate(jsbach_states.SurfaceFields, icon_grid, allocator),
    )
    land.run(
        forcing=step.forcing,
        state=step.state,
        new_state=step.new_state,
        water_outflow=step.water_outflow,
        average=step.average,
        step_end=time.AbsoluteTime.fromisoformat(date) + experiment.config.driver.dtime,
        dtime=step.dtime,
        is_first_step=metadata["is_first_step"],
        is_albedo_step=metadata["is_first_step"] or metadata["is_radiation_next"],
    )
    return step


def assert_step(
    step: LandSurfaceStep,
    *,
    data_provider: sb.IconSerialDataProvider,
    decomposition_info: decomposition.DecompositionInfo,
    date: str,
    initial_call: bool,
) -> None:
    """Compare the new state of every tile and the averages with ICON."""
    exits = {
        name: data_provider.from_savepoint_jsbach_exit(
            date=date, tile=name, initial_call=initial_call
        )
        for name in (*utils.TILES.values(), "box")
    }
    reference = utils.construct_tile_states(
        {tile: exits[name] for tile, name in utils.TILES.items()}
    )
    fractions = step.tile_fractions
    for name, computed, expected, fraction in (
        ("lake", step.new_state.lake, reference.lake, fractions.lake),
        ("glacier", step.new_state.glacier, reference.glacier, fractions.glacier),
        ("vegetation", step.new_state.vegetation, reference.vegetation, fractions.vegetation),
        (
            "average",
            step.average,
            utils.construct_average_surface_fields(exits["box"]),
            fractions.lake + fractions.glacier + fractions.vegetation,
        ),
    ):
        utils.assert_fields_on_tile(
            {
                f"{name}.{field.name}": (
                    getattr(computed, field.name),
                    getattr(expected, field.name),
                    *_TOLERANCES.get(field.name, (0.0, 0.0)),
                )
                for field in dataclasses.fields(computed)  # type: ignore[arg-type]  # all are dataclasses
            },
            tile_fraction=fraction,
            owner_mask=decomposition_info.owner_mask(dims.CellDim),
        )


def _construct_tile_fractions(
    entries: dict[str, sb.JsbachEntrySavepoint],
) -> jsbach_states.TileFractions:
    return jsbach_states.TileFractions(
        **{tile: entry.tile_fract() for tile, entry in entries.items()}
    )
