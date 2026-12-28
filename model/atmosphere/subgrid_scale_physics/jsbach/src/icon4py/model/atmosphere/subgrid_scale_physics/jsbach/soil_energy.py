# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
from __future__ import annotations

import typing

import gt4py.next as gtx

from icon4py.model.atmosphere.subgrid_scale_physics.jsbach import jsbach_states
from icon4py.model.atmosphere.subgrid_scale_physics.jsbach.stencils import (
    soil_energy_stencils as energy_stencils,
)
from icon4py.model.common import constants, dimension as dims, model_backends, type_alias as ta
from icon4py.model.common.grid import horizontal as h_grid
from icon4py.model.common.model_options import setup_program


if typing.TYPE_CHECKING:
    import gt4py.next.typing as gtx_typing

    from icon4py.model.common import field_type_aliases as fa
    from icon4py.model.common.grid import base as base_grid


_TOP_LAYER: typing.Final = dims.KDim(0)


class SoilEnergy:
    """
    The temperature of soil and snow, and the freezing and melting of soil water.

    Port of `update_soil_and_snow_properties` and `update_soil_and_snow_temperature` in
    `mo_sse_interface.f90`.
    """

    def __init__(
        self,
        *,
        grid: base_grid.Grid,
        soil_layers: jsbach_states.SoilLayers,
        backend: model_backends.BackendLike,
    ) -> None:
        self._grid = grid
        self._allocator = model_backends.get_allocator(backend)
        soil_layer_thickness = soil_layers.soil_layer_thickness.asnumpy()
        snow_layer_thickness = soil_layers.snow_layer_thickness.asnumpy()
        num_soil_layers, num_snow_layers = soil_layer_thickness.size, snow_layer_thickness.size
        self._allocate_local_fields(num_soil_layers, num_snow_layers)
        self._bottom_soil_layer = dims.KDim(num_soil_layers - 1)
        self._bottom_snow_layer = dims.KDim(num_snow_layers - 1)

        cell_domain = h_grid.domain(dims.CellDim)
        horizontal_sizes = {
            "horizontal_start": grid.start_index(cell_domain(h_grid.Zone.NUDGING)),
            "horizontal_end": grid.end_index(cell_domain(h_grid.Zone.LOCAL)),
        }
        soil_sizes = {"vertical_start": gtx.int32(0), "vertical_end": gtx.int32(num_soil_layers)}
        snow_sizes = {"vertical_start": gtx.int32(0), "vertical_end": gtx.int32(num_snow_layers)}
        full_snow_depth = ta.wpfloat(snow_layer_thickness.sum())
        top_soil_layers: dict[str, gtx.Field | gtx_typing.Scalar] = {
            "top_soil_layer_thickness": ta.wpfloat(soil_layer_thickness[0]),
            "second_soil_layer_thickness": ta.wpfloat(soil_layer_thickness[1]),
        }

        self._compute_soil_thermal_properties = setup_program(
            backend=backend,
            program=energy_stencils.compute_soil_thermal_properties,
            constant_args={"layer_thickness": soil_layers.soil_layer_thickness},
            horizontal_sizes=horizontal_sizes,
            vertical_sizes=soil_sizes,
        )
        self._compute_snow_layer_thickness = setup_program(
            backend=backend,
            program=energy_stencils.compute_snow_layer_thickness,
            constant_args={
                "full_layer_thickness": soil_layers.snow_layer_thickness,
                "full_snow_depth": full_snow_depth,
                "num_layers": gtx.int32(num_snow_layers),
            },
            horizontal_sizes=horizontal_sizes,
            vertical_sizes=snow_sizes,
        )
        self._compute_snow_temperature = setup_program(
            backend=backend,
            program=energy_stencils.compute_snow_temperature,
            variants={"is_first_step": [False, True]},
            horizontal_sizes=horizontal_sizes,
            vertical_sizes=snow_sizes,
        )
        self._compute_soil_temperature = setup_program(
            backend=backend,
            program=energy_stencils.compute_soil_temperature,
            variants={"is_first_step": [False, True]},
            horizontal_sizes=horizontal_sizes,
            vertical_sizes=soil_sizes,
        )
        self._compute_phase_changes = setup_program(
            backend=backend,
            program=energy_stencils.compute_phase_changes,
            constant_args={
                "layer_thickness": soil_layers.soil_layer_thickness,
                "grav": constants.GRAV,
            },
            variants={"is_first_step": [False, True]},
            horizontal_sizes=horizontal_sizes,
            vertical_sizes=soil_sizes,
        )
        self._compute_soil_coefficients = setup_program(
            backend=backend,
            program=energy_stencils.compute_soil_coefficients,
            constant_args={
                "layer_thickness": soil_layers.soil_layer_thickness,
                "bottom_thickness": ta.wpfloat(soil_layer_thickness[-1]),
            },
            horizontal_sizes=horizontal_sizes,
            vertical_sizes=soil_sizes | {"vertical_end": gtx.int32(num_soil_layers - 1)},
        )
        self._compute_snow_coefficients = setup_program(
            backend=backend,
            program=energy_stencils.compute_snow_coefficients,
            constant_args=top_soil_layers,
            horizontal_sizes=horizontal_sizes,
            vertical_sizes=snow_sizes,
        )
        self._compute_heat_flux_and_capacity = setup_program(
            backend=backend,
            program=energy_stencils.compute_heat_flux_and_capacity,
            constant_args={
                "layer_thickness": top_soil_layers["top_soil_layer_thickness"],
                "second_layer_thickness": top_soil_layers["second_soil_layer_thickness"],
            },
            horizontal_sizes=horizontal_sizes,
        )
        self._compute_heat_flux_and_capacity_with_snow = setup_program(
            backend=backend,
            program=energy_stencils.compute_heat_flux_and_capacity_with_snow,
            constant_args=top_soil_layers
            | {
                "top_snow_layer_thickness": ta.wpfloat(snow_layer_thickness[0]),
                "second_snow_layer_thickness": ta.wpfloat(snow_layer_thickness[1]),
                "full_snow_depth": full_snow_depth,
            },
            horizontal_sizes=horizontal_sizes,
        )
        self._copy_field_on_cells = setup_program(
            backend=backend,
            program=energy_stencils.copy_field_on_cells,
            horizontal_sizes=horizontal_sizes,
        )

    def _allocate_local_fields(self, num_soil_layers: int, num_snow_layers: int) -> None:
        def allocate(num_layers: int, value: float = 0.0) -> fa.CellKField[ta.wpfloat]:
            return gtx.constructors.full(
                {dims.CellDim: (0, self._grid.num_cells), dims.KDim: (0, num_layers)},
                value,
                dtype=ta.wpfloat,
                allocator=self._allocator,
            )

        self._ice_heat_capacity = allocate(
            num_soil_layers, constants.SPECIFIC_HEAT_CAPACITY_ICE * constants.ICE_DENSITY
        )
        self._ice_heat_conductivity = allocate(num_soil_layers, constants.HEAT_CONDUCTIVITY_ICE)
        self._soil_heat_capacity = allocate(num_soil_layers)
        self._soil_heat_conductivity = allocate(num_soil_layers)
        self._conducted_soil_temperature = allocate(num_soil_layers)
        self._unused_heat = allocate(num_soil_layers)
        self._temperature_below_snow = allocate(num_snow_layers)

    def run_glacier(
        self,
        *,
        balance: jsbach_states.LandBalance,
        state: jsbach_states.GlacierState,
        new_state: jsbach_states.GlacierState,
        dtime: ta.wpfloat,
        is_first_step: bool,
    ) -> None:
        """Compute the temperatures of a glacier tile, which is solid ice without snow layers."""
        self._compute_soil_temperature(
            top_temperature=balance.ground_temperature,
            acoef=state.soil_temperature_acoef,
            bcoef=state.soil_temperature_bcoef,
            old_temperature=state.soil_temperature,
            is_first_step=is_first_step,
            temperature=new_state.soil_temperature,
        )
        self._compute_soil_coefficients(
            temperature=new_state.soil_temperature,
            volumetric_heat_capacity=self._ice_heat_capacity,
            heat_conductivity=self._ice_heat_conductivity,
            bottom_temperature=new_state.soil_temperature[self._bottom_soil_layer],
            bottom_heat_capacity=self._ice_heat_capacity[self._bottom_soil_layer],
            dtime=dtime,
            acoef=new_state.soil_temperature_acoef,
            bcoef=new_state.soil_temperature_bcoef,
        )
        self._compute_heat_flux_and_capacity(
            temperature=new_state.soil_temperature[_TOP_LAYER],
            acoef=new_state.soil_temperature_acoef[_TOP_LAYER],
            bcoef=new_state.soil_temperature_bcoef[_TOP_LAYER],
            volumetric_heat_capacity=self._ice_heat_capacity[_TOP_LAYER],
            heat_conductivity=self._ice_heat_conductivity[_TOP_LAYER],
            dtime=dtime,
            heat_flux=new_state.ground_heat_flux,
            heat_capacity=new_state.ground_heat_capacity,
        )

    def run_vegetation(
        self,
        *,
        parameters: jsbach_states.VegetationParameters,
        soil_properties: jsbach_states.SoilProperties,
        balance: jsbach_states.LandBalance,
        surface_water: jsbach_states.VegetationSurfaceWater,
        state: jsbach_states.VegetationState,
        new_state: jsbach_states.VegetationState,
        water_phases: jsbach_states.SoilWaterPhases,
        dtime: ta.wpfloat,
        is_first_step: bool,
    ) -> None:
        """
        Compute the temperatures and phase changes of a vegetation tile.

        The snow on the ground, its density and its fraction are read from `new_state`.
        """
        self._compute_soil_thermal_properties(
            soil_water=state.soil_water,
            soil_ice=state.soil_ice,
            porosity=soil_properties.porosity,
            soil_thickness=parameters.soil_layer_thickness,
            dry_soil_heat_capacity=parameters.dry_soil_heat_capacity,
            dry_soil_heat_conductivity=parameters.dry_soil_heat_conductivity,
            volumetric_heat_capacity=self._soil_heat_capacity,
            heat_conductivity=self._soil_heat_conductivity,
        )
        self._compute_snow_layer_thickness(
            ground_snow=new_state.ground_snow,
            snow_density=new_state.snow_density,
            ground_snow_fraction=new_state.ground_snow_fraction,
            layer_thickness=new_state.snow_layer_thickness,
        )
        self._compute_snow_temperature(
            ground_temperature=balance.ground_temperature,
            old_layer_thickness=state.snow_layer_thickness,
            layer_thickness=new_state.snow_layer_thickness,
            acoef=state.snow_temperature_acoef,
            bcoef=state.snow_temperature_bcoef,
            soil_acoef=state.soil_temperature_acoef[_TOP_LAYER],
            soil_bcoef=state.soil_temperature_bcoef[_TOP_LAYER],
            is_first_step=is_first_step,
            temperature=new_state.snow_temperature,
            temperature_below=self._temperature_below_snow,
        )
        self._compute_soil_temperature(
            top_temperature=self._temperature_below_snow[self._bottom_snow_layer],
            acoef=state.soil_temperature_acoef,
            bcoef=state.soil_temperature_bcoef,
            old_temperature=state.soil_temperature,
            is_first_step=is_first_step,
            temperature=self._conducted_soil_temperature,
        )
        self._compute_phase_changes(
            temperature=self._conducted_soil_temperature,
            soil_water=state.soil_water,
            soil_ice=state.soil_ice,
            max_supercooled_water=state.max_supercooled_water,
            phase_change_heat=surface_water.residual_phase_change_heat,
            ground_snow=new_state.ground_snow,
            volumetric_heat_capacity=self._soil_heat_capacity,
            soil_thickness=parameters.soil_layer_thickness,
            porosity=soil_properties.porosity,
            saturated_matric_potential=soil_properties.saturated_matric_potential,
            clapp_hornberger_exponent=soil_properties.clapp_hornberger_exponent,
            is_first_step=is_first_step,
            new_temperature=new_state.soil_temperature,
            new_soil_water=water_phases.soil_water,
            new_soil_ice=water_phases.soil_ice,
            new_max_supercooled_water=new_state.max_supercooled_water,
            unused_heat=self._unused_heat,
        )
        self._copy_field_on_cells(
            field=self._unused_heat[_TOP_LAYER],
            output_field=new_state.residual_phase_change_heat,
        )
        self._compute_coefficients_of_vegetation(new_state=new_state, dtime=dtime)

    def _compute_coefficients_of_vegetation(
        self, *, new_state: jsbach_states.VegetationState, dtime: ta.wpfloat
    ) -> None:
        """Prepare the energy balance and the temperatures of the next step."""
        self._compute_soil_coefficients(
            temperature=new_state.soil_temperature,
            volumetric_heat_capacity=self._soil_heat_capacity,
            heat_conductivity=self._soil_heat_conductivity,
            bottom_temperature=new_state.soil_temperature[self._bottom_soil_layer],
            bottom_heat_capacity=self._soil_heat_capacity[self._bottom_soil_layer],
            dtime=dtime,
            acoef=new_state.soil_temperature_acoef,
            bcoef=new_state.soil_temperature_bcoef,
        )
        top_soil_layer = {
            "soil_temperature": new_state.soil_temperature[_TOP_LAYER],
            "soil_acoef": new_state.soil_temperature_acoef[_TOP_LAYER],
            "soil_bcoef": new_state.soil_temperature_bcoef[_TOP_LAYER],
            "soil_heat_capacity": self._soil_heat_capacity[_TOP_LAYER],
            "soil_heat_conductivity": self._soil_heat_conductivity[_TOP_LAYER],
        }
        self._compute_snow_coefficients(
            temperature=new_state.snow_temperature,
            layer_thickness=new_state.snow_layer_thickness,
            snow_density=new_state.snow_density,
            **top_soil_layer,
            dtime=dtime,
            acoef=new_state.snow_temperature_acoef,
            bcoef=new_state.snow_temperature_bcoef,
        )
        self._compute_heat_flux_and_capacity_with_snow(
            **top_soil_layer,
            snow_temperature=new_state.snow_temperature[_TOP_LAYER],
            snow_acoef=new_state.snow_temperature_acoef[_TOP_LAYER],
            snow_bcoef=new_state.snow_temperature_bcoef[_TOP_LAYER],
            ground_snow=new_state.ground_snow,
            snow_density=new_state.snow_density,
            ground_snow_fraction=new_state.ground_snow_fraction,
            dtime=dtime,
            heat_flux=new_state.ground_heat_flux,
            heat_capacity=new_state.ground_heat_capacity,
        )
