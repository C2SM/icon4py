# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
from __future__ import annotations

import dataclasses
import typing

import gt4py.next as gtx

from icon4py.model.atmosphere.subgrid_scale_physics.jsbach import (
    config as jsbach_config,
    jsbach_states,
)
from icon4py.model.atmosphere.subgrid_scale_physics.jsbach.stencils import (
    soil_hydrology_stencils as hydrology_stencils,
)
from icon4py.model.common import (
    dimension as dims,
    field_type_aliases as fa,
    model_backends,
    type_alias as ta,
)
from icon4py.model.common.grid import horizontal as h_grid
from icon4py.model.common.model_options import setup_program


if typing.TYPE_CHECKING:
    from icon4py.model.common.grid import base as base_grid


@dataclasses.dataclass(frozen=True)
class _LocalFields:
    """In m per time step, except the coefficients of the transport."""

    layer_saturation: fa.CellKField[ta.wpfloat]
    layer_field_capacity: fa.CellKField[ta.wpfloat]
    immobile_water: fa.CellKField[ta.wpfloat]
    evaporation: fa.CellField[ta.wpfloat]
    evaporation_deficit: fa.CellField[ta.wpfloat]
    transpiration: fa.CellField[ta.wpfloat]
    distributed_transpiration: fa.CellKField[ta.wpfloat]
    layer_deficit: fa.CellKField[ta.wpfloat]
    remaining_water: fa.CellKField[ta.wpfloat]
    layer_transpiration: fa.CellKField[ta.wpfloat]
    conductivity: fa.CellKField[ta.wpfloat]
    diffusivity: fa.CellKField[ta.wpfloat]
    ice_impedance: fa.CellKField[ta.wpfloat]
    layer_drainage: fa.CellKField[ta.wpfloat]
    fast_drainage: fa.CellKField[ta.wpfloat]
    new_layer_drainage: fa.CellKField[ta.wpfloat]
    evapotranspiration_deficit: fa.CellField[ta.wpfloat]
    # The soil water after each step
    transported_water: fa.CellKField[ta.wpfloat]
    corrected_water: fa.CellKField[ta.wpfloat]
    evaporated_water: fa.CellKField[ta.wpfloat]
    transpired_water: fa.CellKField[ta.wpfloat]
    # Running sums, only one layer is read
    root_depth: fa.CellKField[ta.wpfloat]
    transpiration_deficit: fa.CellKField[ta.wpfloat]
    remaining_deficit: fa.CellKField[ta.wpfloat]
    transport_residual: fa.CellKField[ta.wpfloat]
    column_water: fa.CellKField[ta.wpfloat]
    column_drainage: fa.CellKField[ta.wpfloat]
    overflow: fa.CellKField[ta.wpfloat]


class SoilHydrology:
    """
    The vertical transport of the soil water, the runoff of saturated soil and the drainage.

    Port of `calc_soil_hydrology` in `mo_hydro_process.f90`.
    """

    def __init__(
        self,
        *,
        grid: base_grid.Grid,
        config: jsbach_config.JsbachConfig,
        num_layers: int,
        backend: model_backends.BackendLike,
    ) -> None:
        self._top = dims.KDim(0)
        self._bottom = dims.KDim(num_layers - 1)
        self._local = jsbach_states.allocate(
            _LocalFields,
            num_cells=grid.num_cells,
            num_layers=num_layers,
            allocator=model_backends.get_allocator(backend),
        )

        cell_domain = h_grid.domain(dims.CellDim)
        horizontal_sizes = {
            "horizontal_start": grid.start_index(cell_domain(h_grid.Zone.NUDGING)),
            "horizontal_end": grid.end_index(cell_domain(h_grid.Zone.LOCAL)),
        }
        vertical_sizes = {
            "vertical_start": gtx.int32(0),
            "vertical_end": gtx.int32(num_layers),
        }

        self._compute_water_capacities = setup_program(
            backend=backend,
            program=hydrology_stencils.compute_water_capacities,
            horizontal_sizes=horizontal_sizes,
            vertical_sizes=vertical_sizes,
        )
        self._limit_evaporation_to_top_layer = setup_program(
            backend=backend,
            program=hydrology_stencils.limit_evaporation_to_top_layer,
            horizontal_sizes=horizontal_sizes,
        )
        self._compute_root_depth = setup_program(
            backend=backend,
            program=hydrology_stencils.compute_root_depth,
            horizontal_sizes=horizontal_sizes,
            vertical_sizes=vertical_sizes,
        )
        self._distribute_transpiration_over_roots = setup_program(
            backend=backend,
            program=hydrology_stencils.distribute_transpiration_over_roots,
            constant_args={
                "wilting_soil_water_fraction": config.wilting_soil_water_fraction,
            },
            horizontal_sizes=horizontal_sizes,
            vertical_sizes=vertical_sizes,
        )
        self._transpire_deficit_from_other_layers = setup_program(
            backend=backend,
            program=hydrology_stencils.transpire_deficit_from_other_layers,
            constant_args={
                "wilting_soil_water_fraction": config.wilting_soil_water_fraction,
            },
            horizontal_sizes=horizontal_sizes,
            vertical_sizes=vertical_sizes,
        )
        self._compute_hydraulic_properties = setup_program(
            backend=backend,
            program=hydrology_stencils.compute_hydraulic_properties,
            horizontal_sizes=horizontal_sizes,
            vertical_sizes=vertical_sizes,
        )
        self._compute_layer_drainage = setup_program(
            backend=backend,
            program=hydrology_stencils.compute_layer_drainage,
            horizontal_sizes=horizontal_sizes,
            vertical_sizes=vertical_sizes,
        )
        self._compute_vertical_transport = setup_program(
            backend=backend,
            program=hydrology_stencils.compute_vertical_transport,
            horizontal_sizes=horizontal_sizes,
            vertical_sizes=vertical_sizes,
        )
        self._correct_transported_water = setup_program(
            backend=backend,
            program=hydrology_stencils.correct_transported_water,
            horizontal_sizes=horizontal_sizes,
            vertical_sizes=vertical_sizes,
        )
        self._evaporate_deficit_from_top_layer = setup_program(
            backend=backend,
            program=hydrology_stencils.evaporate_deficit_from_top_layer,
            horizontal_sizes=horizontal_sizes,
            vertical_sizes=vertical_sizes,
        )
        self._remove_deficit_from_all_layers = setup_program(
            backend=backend,
            program=hydrology_stencils.remove_deficit_from_all_layers,
            horizontal_sizes=horizontal_sizes,
            vertical_sizes=vertical_sizes,
        )
        self._limit_water_to_saturation = setup_program(
            backend=backend,
            program=hydrology_stencils.limit_water_to_saturation,
            horizontal_sizes=horizontal_sizes,
            vertical_sizes=vertical_sizes,
        )
        self._compute_runoff_and_drainage = setup_program(
            backend=backend,
            program=hydrology_stencils.compute_runoff_and_drainage,
            horizontal_sizes=horizontal_sizes,
        )

    def run(
        self,
        *,
        parameters: jsbach_states.VegetationParameters,
        soil_properties: jsbach_states.SoilProperties,
        surface_water: jsbach_states.VegetationSurfaceWater,
        water_phases: jsbach_states.SoilWaterPhases,
        max_supercooled_water: fa.CellKField[ta.wpfloat],
        transpiration: fa.CellField[ta.wpfloat],
        dtime: ta.wpfloat,
        new_state: jsbach_states.VegetationState,
        drainage: jsbach_states.VegetationDrainage,
    ) -> None:
        """Compute the soil water and ice of `new_state`, the runoff and the drainage."""
        local = self._local
        self._compute_water_capacities(
            soil_layer_thickness=parameters.soil_layer_thickness,
            porosity=soil_properties.porosity,
            field_capacity=soil_properties.field_capacity,
            residual_water=soil_properties.residual_water,
            soil_water=water_phases.soil_water,
            soil_ice=water_phases.soil_ice,
            max_supercooled_water=max_supercooled_water,
            layer_saturation=local.layer_saturation,
            layer_field_capacity=local.layer_field_capacity,
            immobile_water=local.immobile_water,
        )
        self._compute_layer_transpiration(
            parameters=parameters,
            surface_water=surface_water,
            soil_water=water_phases.soil_water,
            transpiration=transpiration,
            dtime=dtime,
        )
        self._transport_water(
            parameters=parameters,
            soil_properties=soil_properties,
            infiltration=surface_water.infiltration,
            water_phases=water_phases,
            max_supercooled_water=max_supercooled_water,
            dtime=dtime,
        )
        self._remove_evapotranspiration_deficit(
            soil_ice=water_phases.soil_ice, new_soil_ice=new_state.soil_ice
        )
        self._limit_water_to_saturation(
            soil_water=local.transpired_water,
            layer_saturation=local.layer_saturation,
            layer_drainage=local.layer_drainage,
            fast_drainage=local.fast_drainage,
            ice_impedance=local.ice_impedance,
            dtime=dtime,
            new_soil_water=new_state.soil_water,
            overflow=local.overflow,
            new_layer_drainage=local.new_layer_drainage,
            column_drainage=local.column_drainage,
        )
        self._compute_runoff_and_drainage(
            surface_runoff=surface_water.surface_runoff,
            overflow=local.overflow[self._top],
            column_drainage=local.column_drainage[self._bottom],
            transport_residual=local.transport_residual[self._bottom],
            dtime=dtime,
            runoff=drainage.runoff,
            drainage=drainage.drainage,
            new_transport_residual=drainage.transport_residual,
        )

    def _compute_layer_transpiration(
        self,
        *,
        parameters: jsbach_states.VegetationParameters,
        surface_water: jsbach_states.VegetationSurfaceWater,
        soil_water: fa.CellKField[ta.wpfloat],
        transpiration: fa.CellField[ta.wpfloat],
        dtime: ta.wpfloat,
    ) -> None:
        """Port of `diagnose_evapotrans`."""
        local = self._local
        self._limit_evaporation_to_top_layer(
            soil_evapotranspiration=surface_water.soil_evaporation,
            transpiration=transpiration,
            top_layer_water=soil_water[self._top],
            dtime=dtime,
            evaporation=local.evaporation,
            evaporation_deficit=local.evaporation_deficit,
            transpiration_per_step=local.transpiration,
        )
        self._compute_root_depth(
            root_layer_thickness=parameters.root_layer_thickness, root_depth=local.root_depth
        )
        self._distribute_transpiration_over_roots(
            soil_water=soil_water,
            layer_field_capacity=local.layer_field_capacity,
            soil_layer_thickness=parameters.soil_layer_thickness,
            root_layer_thickness=parameters.root_layer_thickness,
            root_depth=local.root_depth[self._bottom],
            evaporation=local.evaporation,
            evaporation_deficit=local.evaporation_deficit,
            transpiration=local.transpiration,
            layer_transpiration=local.distributed_transpiration,
            layer_deficit=local.layer_deficit,
            remaining_water=local.remaining_water,
            transpiration_deficit=local.transpiration_deficit,
        )
        self._transpire_deficit_from_other_layers(
            layer_transpiration=local.distributed_transpiration,
            transpiration_deficit=local.transpiration_deficit[self._bottom],
            remaining_water=local.remaining_water,
            layer_field_capacity=local.layer_field_capacity,
            remaining_deficit=local.remaining_deficit,
            new_layer_transpiration=local.layer_transpiration,
        )

    def _transport_water(
        self,
        *,
        parameters: jsbach_states.VegetationParameters,
        soil_properties: jsbach_states.SoilProperties,
        infiltration: fa.CellField[ta.wpfloat],
        water_phases: jsbach_states.SoilWaterPhases,
        max_supercooled_water: fa.CellKField[ta.wpfloat],
        dtime: ta.wpfloat,
    ) -> None:
        """Port of `get_soilhyd_properties`, `calc_vertical_transport` and the drainage."""
        local = self._local
        self._compute_hydraulic_properties(
            soil_water=water_phases.soil_water,
            infiltration=infiltration,
            soil_ice=water_phases.soil_ice,
            max_supercooled_water=max_supercooled_water,
            soil_layer_thickness=parameters.soil_layer_thickness,
            porosity=soil_properties.porosity,
            residual_water=soil_properties.residual_water,
            saturated_conductivity=soil_properties.saturated_conductivity,
            saturated_matric_potential=soil_properties.saturated_matric_potential,
            clapp_hornberger_exponent=soil_properties.clapp_hornberger_exponent,
            pore_size_index=soil_properties.pore_size_index,
            dtime=dtime,
            conductivity=local.conductivity,
            diffusivity=local.diffusivity,
            ice_impedance=local.ice_impedance,
        )
        self._compute_layer_drainage(
            soil_water=water_phases.soil_water,
            immobile_water=local.immobile_water,
            ice_impedance=local.ice_impedance,
            soil_layer_thickness=parameters.soil_layer_thickness,
            porosity=soil_properties.porosity,
            field_capacity=soil_properties.field_capacity,
            dtime=dtime,
            layer_drainage=local.layer_drainage,
            fast_drainage=local.fast_drainage,
        )
        self._compute_vertical_transport(
            soil_water=water_phases.soil_water,
            immobile_water=local.immobile_water,
            conductivity=local.conductivity,
            diffusivity=local.diffusivity,
            layer_transpiration=local.layer_transpiration,
            layer_drainage=local.layer_drainage,
            infiltration=infiltration,
            evaporation=local.evaporation,
            soil_layer_thickness=parameters.soil_layer_thickness,
            dtime=dtime,
            transported_water=local.transported_water,
            transport_residual=local.transport_residual,
        )
        self._correct_transported_water(
            transported_water=local.transported_water,
            transport_residual=local.transport_residual[self._bottom],
            corrected_water=local.corrected_water,
        )

    def _remove_evapotranspiration_deficit(
        self,
        *,
        soil_ice: fa.CellKField[ta.wpfloat],
        new_soil_ice: fa.CellKField[ta.wpfloat],
    ) -> None:
        local = self._local
        self._evaporate_deficit_from_top_layer(
            soil_water=local.corrected_water,
            soil_ice=soil_ice,
            top_layer_water=local.corrected_water[self._top],
            evaporation_deficit=local.evaporation_deficit,
            transpiration_deficit=local.remaining_deficit[self._bottom],
            new_soil_water=local.evaporated_water,
            column_water=local.column_water,
            evapotranspiration_deficit=local.evapotranspiration_deficit,
        )
        self._remove_deficit_from_all_layers(
            soil_water=local.evaporated_water,
            soil_ice=soil_ice,
            evapotranspiration_deficit=local.evapotranspiration_deficit,
            column_water=local.column_water[self._bottom],
            new_soil_water=local.transpired_water,
            new_soil_ice=new_soil_ice,
        )
