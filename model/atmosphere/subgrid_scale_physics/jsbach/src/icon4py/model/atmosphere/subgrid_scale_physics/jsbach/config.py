# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration of the land scheme."""

from __future__ import annotations

import dataclasses
import enum
import typing

from icon4py.model.common import type_alias as ta
from icon4py.model.common.config import config_io, options as common_conf_opt


@config_io.register_enum
class SoilHydraulicModel(int, enum.Enum):
    """Soil water retention and conductivity. ICON's Brooks-Corey (2) and Campbell (3) are not ported."""

    VAN_GENUCHTEN = 1


@config_io.register_enum
class SoilInterfaceMean(int, enum.Enum):
    """Conductivity and diffusivity between soil layers. ICON's arithmetic mean (2) is not ported."""

    UPSTREAM = 1


@config_io.register_enum
class HydrologicalScale(int, enum.Enum):
    """Distribution of the soil moisture in a cell. ICON's uniform one (2) is not ported."""

    SEMI_DISTRIBUTED = 1


@config_io.register_enum
class PhenologyScheme(enum.StrEnum):
    """Source of the leaf area index. ICON's LoGro-P is not ported."""

    CLIMATOLOGY = "climatology"


# The only ported value of each switch
_PORTED_SWITCHES: typing.Final[dict[str, bool]] = {
    "use_lakes": True,
    "use_glaciers": True,
    "use_lake_ice": True,
    "use_skin_temperature": False,
    "use_soil_texture": True,
    "use_organic_soil": False,
    "use_ponds": False,
    "use_dynamic_snow_properties": True,
    "use_dynamic_soil_heat_capacity": True,
    "use_dynamic_soil_heat_conductivity": True,
    "use_soil_freezing": True,
    "use_supercooled_water": True,
    "use_infiltration_below_freezing": True,
    "use_simple_vegetation_albedo": True,
}


@dataclasses.dataclass(kw_only=True)
class JsbachConfig:
    """
    Default values are taken from the `Init_<process>_config` routines in the corresponding
    ICON Fortran modules `mo_<process>_config_class.f90` (namelists `jsb_<process>_nml`).

    An option without a default is one where ICON's default is not ported.
    """

    soil_hydraulic_model: typing.Annotated[
        SoilHydraulicModel,
        common_conf_opt.ConfigOption(
            description="Model of the soil hydraulic properties (only van Genuchten is implemented).",
        ),
    ] = SoilHydraulicModel.VAN_GENUCHTEN

    soil_interface_mean: typing.Annotated[
        SoilInterfaceMean,
        common_conf_opt.ConfigOption(
            description="Hydraulic conductivity and diffusivity at the interfaces of the soil layers "
            "(only upstream values are implemented).",
        ),
    ] = SoilInterfaceMean.UPSTREAM

    hydrological_scale: typing.Annotated[
        HydrologicalScale,
        common_conf_opt.ConfigOption(
            description="Distribution of the soil moisture in a cell (only the semi-distributed "
            "ARNO scheme is implemented).",
        ),
    ] = HydrologicalScale.SEMI_DISTRIBUTED

    phenology_scheme: typing.Annotated[
        PhenologyScheme,
        common_conf_opt.ConfigOption(
            description="Source of the leaf area index (only the climatology is implemented).",
        ),
    ]

    use_lakes: typing.Annotated[
        bool,
        common_conf_opt.ConfigOption(description="Lake tiles (only True is implemented)."),
    ] = True

    use_glaciers: typing.Annotated[
        bool,
        common_conf_opt.ConfigOption(description="Glacier tiles (only True is implemented)."),
    ] = True

    use_lake_ice: typing.Annotated[
        bool,
        common_conf_opt.ConfigOption(description="Ice on lakes (only True is implemented)."),
    ] = True

    use_skin_temperature: typing.Annotated[
        bool,
        common_conf_opt.ConfigOption(
            description="Skin temperature in the energy balance (only False is implemented)."
        ),
    ] = False

    use_soil_texture: typing.Annotated[
        bool,
        common_conf_opt.ConfigOption(
            description="Soil parameters from the soil texture (only True is implemented)."
        ),
    ]

    use_organic_soil: typing.Annotated[
        bool,
        common_conf_opt.ConfigOption(
            description="Organic fraction of the soil (only False is implemented)."
        ),
    ]

    use_ponds: typing.Annotated[
        bool,
        common_conf_opt.ConfigOption(
            description="Surface water in depressions (only False is implemented)."
        ),
    ] = False

    use_dynamic_snow_properties: typing.Annotated[
        bool,
        common_conf_opt.ConfigOption(
            description="Snow heat capacity and conductivity from the snow density "
            "(only True is implemented)."
        ),
    ] = True

    use_dynamic_soil_heat_capacity: typing.Annotated[
        bool,
        common_conf_opt.ConfigOption(
            description="Soil heat capacity from the soil water and ice (only True is implemented)."
        ),
    ] = True

    use_dynamic_soil_heat_conductivity: typing.Annotated[
        bool,
        common_conf_opt.ConfigOption(
            description="Soil heat conductivity from the soil water and ice "
            "(only True is implemented)."
        ),
    ] = True

    use_soil_freezing: typing.Annotated[
        bool,
        common_conf_opt.ConfigOption(
            description="Freezing and melting of soil water (only True is implemented)."
        ),
    ] = True

    use_supercooled_water: typing.Annotated[
        bool,
        common_conf_opt.ConfigOption(
            description="Liquid soil water below freezing (only True is implemented)."
        ),
    ] = True

    use_infiltration_below_freezing: typing.Annotated[
        bool,
        common_conf_opt.ConfigOption(
            description="Infiltration into a frozen upper soil layer (only True is implemented)."
        ),
    ] = True

    use_simple_vegetation_albedo: typing.Annotated[
        bool,
        common_conf_opt.ConfigOption(
            description="Vegetation albedo without radiation bands (only True is implemented)."
        ),
    ]

    max_skin_water: typing.Annotated[
        ta.wpfloat,
        common_conf_opt.ConfigOption(
            description="Capacity of the skin reservoirs of soil and canopy, per leaf area [m]."
        ),
    ] = 2.0e-4

    critical_soil_water_fraction: typing.Annotated[
        ta.wpfloat,
        common_conf_opt.ConfigOption(
            description="Relative soil moisture below which plants have water stress."
        ),
    ] = 0.75

    wilting_soil_water_fraction: typing.Annotated[
        ta.wpfloat,
        common_conf_opt.ConfigOption(
            description="Relative soil moisture below which plants do not transpire."
        ),
    ] = 0.35

    lake_mixed_layer_depth: typing.Annotated[
        ta.wpfloat,
        common_conf_opt.ConfigOption(description="Depth of the lake mixed layer [m]."),
    ] = 10.0

    min_lake_ice_thickness: typing.Annotated[
        ta.wpfloat,
        common_conf_opt.ConfigOption(description="Thickness at which lake ice forms [m]."),
    ] = 0.05

    blending_height: typing.Annotated[
        ta.wpfloat,
        common_conf_opt.ConfigOption(
            description="Height at which the roughness lengths are averaged [m]."
        ),
    ] = 100.0

    roughness_length_snow: typing.Annotated[
        ta.wpfloat,
        common_conf_opt.ConfigOption(description="Roughness length of snow [m]."),
    ] = 0.001

    roughness_length_bare_soil: typing.Annotated[
        ta.wpfloat,
        common_conf_opt.ConfigOption(description="Roughness length of bare land [m]."),
    ] = 0.005

    roughness_length_water: typing.Annotated[
        ta.wpfloat,
        common_conf_opt.ConfigOption(description="Roughness length of open lake water [m]."),
    ] = 0.0002

    roughness_ratio_momentum_to_heat: typing.Annotated[
        ta.wpfloat,
        common_conf_opt.ConfigOption(
            description="Ratio of the roughness lengths for momentum and heat."
        ),
    ] = 10.0

    max_initial_roughness_length: typing.Annotated[
        ta.wpfloat,
        common_conf_opt.ConfigOption(
            description="Upper limit of the roughness length from the external parameters [m]. "
            "Zero or less means no limit."
        ),
    ] = -1.0

    @classmethod
    def __examples__(cls) -> typing.Iterator[tuple[typing.Self, type[typing.Self]]]:
        """Yield a valid configuration for the documentation of the options."""
        yield (
            cls(
                phenology_scheme=PhenologyScheme.CLIMATOLOGY,
                use_soil_texture=True,
                use_organic_soil=False,
                use_simple_vegetation_albedo=True,
            ),
            cls,
        )

    def __post_init__(self) -> None:
        for name, enum_type in (
            ("soil_hydraulic_model", SoilHydraulicModel),
            ("soil_interface_mean", SoilInterfaceMean),
            ("hydrological_scale", HydrologicalScale),
            ("phenology_scheme", PhenologyScheme),
        ):
            value = getattr(self, name)
            try:
                setattr(self, name, enum_type(value))
            except ValueError:
                raise ValueError(
                    f"Invalid argument '{name}': only "
                    f"{', '.join(repr(member.value) for member in enum_type)} is implemented, "
                    f"got {value!r}."
                ) from None
        for name, ported in _PORTED_SWITCHES.items():
            if getattr(self, name) is not ported:
                raise ValueError(f"Invalid argument '{name}': only {ported} is implemented.")
        if not 0.0 <= self.wilting_soil_water_fraction < self.critical_soil_water_fraction:
            raise ValueError(
                "Invalid argument 'wilting_soil_water_fraction': should be non-negative and below "
                f"'critical_soil_water_fraction', got {self.wilting_soil_water_fraction}."
            )
        # The vegetation has this limit in ICON, the port has it on glaciers too
        if self.roughness_length_bare_soil > 1.0:
            raise ValueError(
                "Invalid argument 'roughness_length_bare_soil': should not be above 1 m, got "
                f"{self.roughness_length_bare_soil}."
            )
        ta.dataclass_float_to_wp(self)
