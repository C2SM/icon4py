# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause


"""
The output variables of the model state and of the physics, as typed fields by quantity.

Three of the four sources of output variables: the prognostic state, the active tracers
and the diagnostic outputs of the physics processes, such as the precipitation fluxes.
The fourth, the standard diagnostics, is ``driver_diagnostics``; ``driver_io`` assembles
the variables of all four at a capture step.

A variable is the quantity of a leaf. IO names it by the standard name of the quantity and
reads its CF attributes from it, so a leaf whose quantity has no standard name is not offered,
nor is a tendency.
"""

from typing import Final

from icon4py.model.common import field, quantity, state, states


# NOTE: temporary, replaced in part 06 (io-config): `lookup` and the IOMonitor's Input name
# the variables.
def standard_name(quantity_: type[quantity.Quantity]) -> str:
    """The name of an output variable in the IO config and in the output files."""
    if quantity_.standard_name is None:
        raise ValueError(
            f"Invalid output quantity: '{quantity_.__name__}' has no standard name, "
            f"so it cannot be output."
        )
    return quantity_.standard_name


def output_quantities(cls: type[state.State]) -> dict[str, type[quantity.Quantity]]:
    """The quantity of each leaf of a `State` class that is an output variable, by leaf name."""
    return {
        name: quantity_
        for name, quantity_ in state.leaf_quantities(cls).items()
        if not issubclass(quantity_, quantity.Tendency) and quantity_.standard_name is not None
    }


def by_quantity(some_state: state.State) -> dict[type[quantity.Quantity], field.Field]:
    """The present leaves of a state that are output variables, by their declared quantity."""
    return {
        quantity_: field_
        for name, quantity_ in output_quantities(type(some_state)).items()
        if (field_ := getattr(some_state, name)) is not None
    }


#: The prognostic output variables.
PROGNOSTIC_VARIABLES: Final[tuple[type[quantity.Quantity], ...]] = tuple(
    output_quantities(states.PrognosticState).values()
)


def tracer_variables(
    tracer_config: states.TracerConfig | None,
) -> tuple[type[quantity.Quantity], ...]:
    """The output variables of the active tracers."""
    if tracer_config is None:
        return ()
    quantities = output_quantities(states.TracerState)
    return tuple(quantities[name] for name in tracer_config.active_names)
