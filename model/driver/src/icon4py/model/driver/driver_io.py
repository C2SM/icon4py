# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""
Driver-side glue between the model state and the ``icon4py.model.common.io`` module.

:class:`OutputStateAssembler` assembles, at a capture step, exactly the variables the
capturing field groups request from their sources (``driver_output_sources`` and
``driver_diagnostics``), after :func:`resolve_output_variables` checked the groups of
the ``IOConfig`` against them at setup; :func:`create_io_monitor` builds the
``IOMonitor`` that writes one file series per field group. A variable is a quantity, which
the config and the output files name by its standard name.
"""

import pathlib
import uuid
from collections.abc import Collection, Mapping, Sequence

import gt4py.next as gtx

from icon4py.model.common import exceptions, field, quantity, state, states, time
from icon4py.model.common.decomposition import definitions as decomposition_defs
from icon4py.model.common.grid import base as grid_base, vertical as v_grid
from icon4py.model.common.io import io as common_io
from icon4py.model.common.old_states import static_fields
from icon4py.model.driver import driver_diagnostics, driver_output_sources as output_sources


def output_variable_sources(
    *,
    tracer_config: states.TracerConfig | None,
    physics_output_classes: Collection[type[state.State]],
) -> dict[type[quantity.Quantity], list[str]]:
    """Every variable the run can write, with the names of the sources providing it.

    A variable is normally provided by exactly one source; one provided by several, or by two
    leaves of one source, is ambiguous and rejected by :func:`resolve_output_variables` if a
    field group requests it. A physics output is a source of its own, named after its class.
    """
    sources: list[tuple[str, Collection[type[quantity.Quantity]]]] = [
        ("prognostic", output_sources.PROGNOSTIC_VARIABLES),
        ("diagnostic", driver_diagnostics.DIAGNOSTIC_VARIABLES),
        ("tracer", output_sources.tracer_variables(tracer_config)),
        *(
            (cls.__qualname__, output_sources.output_quantities(cls).values())
            for cls in physics_output_classes
        ),
    ]
    providers: dict[type[quantity.Quantity], list[str]] = {}
    for source, quantities in sources:
        for quantity_ in quantities:
            providers.setdefault(quantity_, []).append(source)
    return providers


# NOTE: temporary, replaced in part 06 (io-config): `lookup` raises `UnknownQuantity` at init.
def resolve_output_variables(
    io_config: common_io.IOConfig, sources: Mapping[type[quantity.Quantity], Collection[str]]
) -> dict[str, type[quantity.Quantity]]:
    """
    The quantity of each variable the field groups request, by its name in the config.

    ``sources`` maps every available variable to the sources providing it (see
    :func:`output_variable_sources`). A requested variable the run does not provide, or that
    several sources provide, fails here, at setup.
    """
    available: dict[str, list[type[quantity.Quantity]]] = {}
    for quantity_ in sources:
        available.setdefault(output_sources.standard_name(quantity_), []).append(quantity_)
    for group in io_config.field_groups:
        if unknown := sorted(set(group.variables) - available.keys()):
            raise exceptions.InvalidConfigError(
                f"Unknown output variables in field group '{group.basename}': "
                f"{', '.join(unknown)}. Available output variables are: "
                f"{', '.join(sorted(available))}."
            )
        for name in group.variables:
            providers = [source for q in available[name] for source in sources[q]]
            if len(providers) > 1:
                raise exceptions.InvalidConfigError(
                    f"Output variable '{name}' of field group '{group.basename}' is "
                    f"ambiguous: provided by the {' and the '.join(providers)} fields."
                )
    return {
        name: available[name][0] for group in io_config.field_groups for name in group.variables
    }


# NOTE: temporary, replaced in parts 05 (derived inputs) and 06 (io-config): goes, its work
# split among `derived_by` and the IOMonitor's Input.
class OutputStateAssembler:
    """Assembles the output state the capturing field groups request from its sources.

    The available variables are the prognostics, the standard diagnostics, the active
    tracers and the diagnostics of the physics process outputs; the field groups are
    validated against them on construction, so an unknown or ambiguous variable fails before
    the first time step. The diagnostics computer is only built if some group requests a
    diagnostic.
    """

    def __init__(
        self,
        *,
        io_config: common_io.IOConfig,
        grid: grid_base.Grid,
        backend: gtx.typing.Backend | None,
        static_field_factories: static_fields.StaticFieldFactories,
        tracer_config: states.TracerConfig | None,
        physics_outputs: Sequence[state.State] = (),
    ) -> None:
        self._physics_outputs = tuple(physics_outputs)
        sources = output_variable_sources(
            tracer_config=tracer_config,
            physics_output_classes=[type(output) for output in self._physics_outputs],
        )
        self._requested = resolve_output_variables(io_config, sources)
        self._available = frozenset(sources)

        requested = set(self._requested.values())
        requested_diagnostics = [
            q for q in driver_diagnostics.DIAGNOSTIC_VARIABLES if q in requested
        ]
        self._diagnostics_computer: driver_diagnostics.DiagnosticsComputer | None = (
            driver_diagnostics.DiagnosticsComputer(
                grid=grid,
                backend=backend,
                variables=requested_diagnostics,
                metrics=static_field_factories.metrics,
                interpolation=static_field_factories.interpolation,
            )
            if requested_diagnostics
            else None
        )

    @property
    def available_variables(self) -> frozenset[type[quantity.Quantity]]:
        """The variables this run can write."""
        return self._available

    def assemble(
        self,
        variables: Collection[str],
        prognostic_state: states.PrognosticState,
        tracer_state: states.TracerState,
        diagnostic_state: states.Diagnostics,
    ) -> dict[str, field.Field]:
        """
        The fields of exactly the requested variables, by their name in the config.

        The requested standard diagnostics are computed into ``diagnostic_state`` first.
        The fields are the live state: they must be written before the next step mutates it.
        """
        requested = {self._requested[name]: name for name in variables}
        fields = {
            quantity_: field_
            for source in (prognostic_state, tracer_state, *self._physics_outputs)
            for quantity_, field_ in output_sources.by_quantity(source).items()
            if quantity_ in requested
        }
        # NOTE: temporary, replaced in part 05 (derived inputs): `derived_by` on the IOMonitor's Input
        if diagnostics := [q for q in driver_diagnostics.DIAGNOSTIC_VARIABLES if q in requested]:
            assert self._diagnostics_computer is not None
            fields.update(
                self._diagnostics_computer.compute(
                    prognostic_state, tracer_state, diagnostic_state, diagnostics
                )
            )
        if missing := requested.keys() - fields.keys():
            raise state.MissingInput(
                f"Output variables without a field: {sorted(requested[q] for q in missing)}."
            )
        return {name: fields[quantity_] for quantity_, name in requested.items()}


def create_io_monitor(
    *,
    io_config: common_io.IOConfig,
    grid_file_path: pathlib.Path,
    grid: grid_base.Grid,
    vertical_grid: v_grid.VerticalGrid,
    dtime: time.RelativeTime,
    process_props: decomposition_defs.ProcessProperties,
    decomposition_info: decomposition_defs.DecompositionInfo | None,
) -> common_io.IOMonitor:
    """Build the ``IOMonitor`` writing the field groups of ``io_config`` below its
    ``output_path``.

    In a distributed run (multi-rank ``process_props``) ``decomposition_info`` is
    required; each group's ``mode`` selects how the ranks write (see
    ``common_io.OutputMode``).
    """
    return common_io.IOMonitor(
        config=io_config,
        vertical_size=vertical_grid,
        horizontal_size=grid.config.horizontal_config,
        grid_file_name=grid_file_path,
        # Grid.id holds the file's `uuidOfHGrid` as a string; the IO layer wants a UUID.
        grid_id=uuid.UUID(grid.id),
        dtime=dtime,
        process_props=process_props,
        decomposition_info=decomposition_info,
    )
