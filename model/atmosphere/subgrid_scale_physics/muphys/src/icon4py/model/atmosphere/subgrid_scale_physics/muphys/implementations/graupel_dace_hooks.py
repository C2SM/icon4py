# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""DaCe auto-optimize hook that makes 'graupel_run' update its fields in place.

After the top-level dataflow optimization, the 'graupel_run' SDFG consists of two maps:
a point-wise map that computes, among others, the masked update of the temperature and
of the precipitating species (e.g. 'where(mask, f(q_in_2), q_in_2)') into full-size
transient fields, and the map of the vertical scan, which reads these transients and
writes the output fields.

The callers of 'graupel_run' pass the same buffer for 'te'/'t_out' and for
'q_in'/'q_out'. Under this assumption, the hook removes the transients: the point-wise
map writes its result into the input field, the scan reads and writes the input field,
and the output fields are renamed to the input fields. The hook is only valid if the
input and output buffers are the same.
"""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Sequence
from typing import Any

import dace
from dace import nodes as dace_nodes, symbolic as dace_sym
from dace.sdfg import dealias
from gt4py.next import config as gtx_config
from gt4py.next.program_processors.runners.dace import transformations as gtx_transformations


log = logging.getLogger(__name__)

#: Input field -> (output field, connector of the scan that reads the input column).
_IN_PLACE_FIELDS: dict[str, tuple[str, str]] = {
    "te": ("t_out", "t_"),
    "q_in_2": ("q_out_2", "__ct_flat_el_2_q__"),
    "q_in_3": ("q_out_3", "__ct_flat_el_3_q__"),
    "q_in_4": ("q_out_4", "__ct_flat_el_4_q__"),
    "q_in_5": ("q_out_5", "__ct_flat_el_5_q__"),
}


@dataclasses.dataclass(frozen=True)
class _InPlaceField:
    input_data: str
    output_data: str
    # The full-size transient between the point-wise map and the scan map.
    intermediate_node: dace_nodes.AccessNode
    # Offset of the transient's origin in the input field.
    input_offsets: Sequence[dace_sym.SymbolicType]
    # Connectors of the scan through which the transient, and later the input, is read.
    scan_input_connectors: frozenset[str]
    # Connector of the scan through which the output is written.
    scan_output_connector: str


def _find_scan(state: dace.SDFGState) -> tuple[dace_nodes.NestedSDFG, dace_nodes.MapEntry] | None:
    scans = [
        node
        for node in state.nodes()
        if isinstance(node, dace_nodes.NestedSDFG) and node.label.startswith("scan_")
    ]
    if len(scans) != 1:
        return None
    scan = scans[0]
    scan_map_entry = state.entry_node(scan)
    if not isinstance(scan_map_entry, dace_nodes.MapEntry) or state.entry_node(scan_map_entry):
        return None
    loop = next(
        (node for node in scan.sdfg.nodes() if isinstance(node, dace.sdfg.state.LoopRegion)), None
    )
    # The scan reads the temperature at the next level, which is only safe in place if
    # the scan goes upwards in the index space (that level is not written yet).
    if loop is None or loop.update_statement.as_string.replace(" ", "") != (
        f"{loop.loop_variable}=({loop.loop_variable}+1)"
    ):
        return None
    return scan, scan_map_entry


def _find_in_place_field(  # noqa: PLR0911 [too-many-return-statements]
    *,
    sdfg: dace.SDFG,
    state: dace.SDFGState,
    scan: dace_nodes.NestedSDFG,
    scan_map_entry: dace_nodes.MapEntry,
    input_data: str,
    output_data: str,
    scan_connector: str,
) -> _InPlaceField | str:
    """Collect what is needed to update the field in place, or return why it is not possible."""
    scan_map_exit = state.exit_node(scan_map_entry)

    # The transient that the scan reads through 'scan_connector'.
    scan_edges = list(state.in_edges_by_connector(scan, scan_connector))
    if len(scan_edges) != 1 or scan_edges[0].src is not scan_map_entry:
        return f"'{scan_connector}' is not read from outside the scan map"
    map_edges = list(
        state.in_edges_by_connector(scan_map_entry, "IN_" + scan_edges[0].src_conn[4:])
    )
    if len(map_edges) != 1 or not isinstance(map_edges[0].src, dace_nodes.AccessNode):
        return f"'{scan_connector}' is not read from an access node"
    intermediate_node: dace_nodes.AccessNode = map_edges[0].src
    intermediate_desc = intermediate_node.desc(sdfg)
    if not (intermediate_desc.transient and isinstance(intermediate_desc, dace.data.Array)):
        return f"'{intermediate_node.data}' is not a transient array"
    if [node for node in state.data_nodes() if node.data == intermediate_node.data] != [
        intermediate_node
    ]:
        return f"'{intermediate_node.data}' has more than one access node"
    if state.in_degree(intermediate_node) != 1 or not isinstance(
        state.in_edges(intermediate_node)[0].src, dace_nodes.MapExit
    ):
        return f"'{intermediate_node.data}' is not written by exactly one map"
    if any(edge.dst is not scan_map_entry for edge in state.out_edges(intermediate_node)):
        return f"'{intermediate_node.data}' is read outside the scan map"
    producer_map_exit: dace_nodes.MapExit = state.in_edges(intermediate_node)[0].src
    producer_map_entry = state.entry_node(producer_map_exit)
    if producer_map_entry is scan_map_entry:
        return f"'{intermediate_node.data}' is written by the scan map"

    # The input is only read, by the map that computes the transient, and point-wise.
    input_nodes = [node for node in state.data_nodes() if node.data == input_data]
    input_edges = [edge for node in input_nodes for edge in state.out_edges(node)]
    if (
        not input_edges
        or any(state.in_degree(node) != 0 for node in input_nodes)
        or any(edge.dst is not producer_map_entry for edge in input_edges)
    ):
        return f"'{input_data}' is not only read by the map that writes '{intermediate_node.data}'"
    inner_subsets = {
        str(inner_edge.data.src_subset or inner_edge.data.subset)
        for edge in input_edges
        for inner_edge in state.out_edges_by_connector(
            producer_map_entry, "OUT_" + edge.dst_conn[3:]
        )
    }
    if len(inner_subsets) != 1:
        return f"'{input_data}' is not read point-wise: {inner_subsets}"
    input_offsets = input_edges[0].data.get_src_subset(input_edges[0], state).min_element()

    # The output is only written, by the scan map.
    output_nodes = [node for node in state.data_nodes() if node.data == output_data]
    output_edges = [edge for node in output_nodes for edge in state.in_edges(node)]
    if (
        len(output_edges) != 1
        or any(state.out_degree(node) != 0 for node in output_nodes)
        or output_edges[0].src is not scan_map_exit
    ):
        return f"'{output_data}' is not only written by the scan map"
    scan_output_edges = list(
        state.in_edges_by_connector(scan_map_exit, "IN_" + output_edges[0].src_conn[4:])
    )
    if len(scan_output_edges) != 1 or scan_output_edges[0].src is not scan:
        return f"'{output_data}' is not written by the scan"

    scan_input_connectors = frozenset(
        inner_edge.dst_conn
        for edge in state.out_edges(intermediate_node)
        for inner_edge in state.out_edges_by_connector(scan_map_entry, "OUT_" + edge.dst_conn[3:])
    )
    if any(
        inner_edge.dst is not scan
        for edge in state.out_edges(intermediate_node)
        for inner_edge in state.out_edges_by_connector(scan_map_entry, "OUT_" + edge.dst_conn[3:])
    ):
        return f"'{intermediate_node.data}' is read by other nodes than the scan"

    return _InPlaceField(
        input_data=input_data,
        output_data=output_data,
        intermediate_node=intermediate_node,
        input_offsets=input_offsets,
        scan_input_connectors=scan_input_connectors,
        scan_output_connector=scan_output_edges[0].src_conn,
    )


def _replace_scan_input(
    sdfg: dace.SDFG,
    state: dace.SDFGState,
    old_node: dace_nodes.AccessNode,
    new_node: dace_nodes.AccessNode,
    new_node_offsets: Sequence[dace_sym.SymbolicType],
) -> None:
    reconfigured_neighbour: set[tuple[dace_nodes.Node, str | None]] = set()

    for producer_edge in list(state.in_edges(old_node)):
        producer: dace_nodes.Node = producer_edge.src
        producer_conn = producer_edge.src_conn
        new_producer_edge = gtx_transformations.utils.reroute_edge(
            is_producer_edge=True,
            current_edge=producer_edge,
            ss_offset=new_node_offsets,
            state=state,
            sdfg=sdfg,
            old_node=old_node,
            new_node=new_node,
        )
        if (producer, producer_conn) not in reconfigured_neighbour:
            gtx_transformations.utils.reconfigure_dataflow_after_rerouting(
                is_producer_edge=True,
                new_edge=new_producer_edge,
                sdfg=sdfg,
                state=state,
                ss_offset=new_node_offsets,
                old_node=old_node,
                new_node=new_node,
            )
            reconfigured_neighbour.add((producer, producer_conn))

    for consumer_edge in list(state.out_edges(old_node)):
        consumer: dace_nodes.Node = consumer_edge.dst
        consumer_conn = consumer_edge.dst_conn
        new_consumer_edge = gtx_transformations.utils.reroute_edge(
            is_producer_edge=False,
            current_edge=consumer_edge,
            ss_offset=new_node_offsets,
            state=state,
            sdfg=sdfg,
            old_node=old_node,
            new_node=new_node,
        )
        if (consumer, consumer_conn) not in reconfigured_neighbour:
            gtx_transformations.utils.reconfigure_dataflow_after_rerouting(
                is_producer_edge=False,
                new_edge=new_consumer_edge,
                sdfg=sdfg,
                state=state,
                ss_offset=new_node_offsets,
                old_node=old_node,
                new_node=new_node,
            )
            reconfigured_neighbour.add((consumer, consumer_conn))

    state.remove_node(old_node)
    sdfg.remove_data(old_node.data, validate=gtx_config.DEBUG)

    gtx_transformations.gt_propagate_strides_from_access_node(
        sdfg=sdfg,
        state=state,
        outer_node=new_node,
    )


def _update_repl_impl(
    repl: dict[str, str],
    old_name: str,
    old_symbols: Sequence[Any],
    new_name: str,
    new_symbols: Sequence[Any],
) -> None:
    for old_sym, new_sym in zip(old_symbols, new_symbols):
        if old_sym == new_sym:
            continue
        old_ssym = str(old_sym)
        new_ssym = str(new_sym)
        if (old_ssym in repl) and (repl[old_ssym] != new_ssym):
            raise NotImplementedError("Found symbol conflict.")
        elif (old_ssym.isdigit() and (not new_ssym.isdigit())) or new_ssym in repl:
            raise NotImplementedError()

        if old_sym.is_symbol:
            # The entry is a simple symbol, i.e. `stride_0_of_array_a`.
            repl[old_ssym] = new_ssym
        else:
            # The entry is a composed symbol, i.e. `range_end - range_start`.
            #  This mostly happens for the shapes, we require that also the
            #  new symbol is a composed symbol and we perform "fancy" renaming.
            old_sfsyms = [str(fs) for fs in old_sym.free_symbols]
            new_sfsyms = {str(fs) for fs in new_sym.free_symbols}
            if len(old_sfsyms) != len(new_sfsyms):
                raise NotImplementedError()
            for old_sfsym in old_sfsyms:
                if old_name not in old_sfsym:
                    raise NotImplementedError()
                assert new_name not in old_sfsym
                new_sfsym = old_sfsym.replace(old_name, new_name)
                if new_sfsym not in new_sfsyms:
                    raise NotImplementedError()
                if (old_sfsym in repl) and (repl[old_sfsym] != new_sfsym):
                    raise NotImplementedError()
                repl[old_sfsym] = new_sfsym
                new_sfsyms.discard(new_sfsym)


def _rename_data(sdfg: dace.SDFG, state: dace.SDFGState, renaming: dict[str, str]) -> None:
    """Rename the data in 'state', including the symbols of its shape and strides."""
    repl: dict[str, str] = {}
    for old_name, new_name in renaming.items():
        old_desc = sdfg.arrays[old_name]
        new_desc = sdfg.arrays[new_name]
        for what in ["shape", "strides"]:
            _update_repl_impl(
                repl,
                old_name=old_name,
                old_symbols=getattr(old_desc, what),
                new_name=new_name,
                new_symbols=getattr(new_desc, what),
            )

    for dnode in state.data_nodes():
        if dnode.data in renaming:
            dnode.data = renaming[dnode.data]
    for edge in state.edges():
        if edge.data.data in renaming:
            edge.data.data = renaming[edge.data.data]

    if repl:
        # Use the destination descriptors' symbols as replacement values. Recreating
        # them from their names would drop assumptions such as non-negative strides,
        # making mapped nested-SDFG connector descriptors compare unequal.
        renamed_symbols = {
            str(symbol): symbol
            for new_name in renaming.values()
            for attribute in ("shape", "strides")
            for expression in getattr(sdfg.arrays[new_name], attribute)
            for symbol in getattr(expression, "free_symbols", ())
        }
        symbolic_repl = {
            dace_sym.pystr_to_symbolic(old_name): renamed_symbols[new_name]
            for old_name, new_name in repl.items()
        }
        sdfg.replace_dict(
            repldict=repl,
            symrepl=symbolic_repl,
            replace_keys=False,  # This will keep the old descriptor in the graph.
            replace_in_graph=True,
        )


def _write_masked_updates_to_fields(
    sdfg: dace.SDFG,
    state: dace.SDFGState,
    fields: Sequence[tuple[str, str, dace_nodes.AccessNode]],
) -> None:
    """Replace masked self-copies with direct conditional writes to the fields.

    A masked update is 'where(mask, value, input)'. Once the input and output
    buffers are the same, the else branch is a no-op. Connect the if output
    directly to the output field through the map exit, then remove that branch.
    The field is therefore only written when the mask is true.
    """
    for input_data, output_data, intermediate_node in fields:
        producer_map_exit = state.in_edges(intermediate_node)[0].src
        producer_map_entry = state.entry_node(producer_map_exit)
        consumers = [
            edge.dst
            for edge in state.out_edges_by_connector(producer_map_entry, f"OUT_{input_data}")
            if isinstance(edge.dst, dace_nodes.NestedSDFG) and edge.data.data == input_data
        ]
        if len(consumers) != 1:
            raise NotImplementedError(
                f"Expected one masked update for '{input_data}', got {len(consumers)}."
            )
        if_node = consumers[0]
        input_edge = next(
            edge
            for edge in state.out_edges_by_connector(producer_map_entry, f"OUT_{input_data}")
            if edge.dst is if_node
        )
        input_connector = input_edge.dst_conn

        else_branches = [
            (region, condition, branch)
            for region in if_node.sdfg.nodes()
            if isinstance(region, dace.sdfg.state.ConditionalBlock)
            for condition, branch in region.branches
            if condition is None
        ]
        if len(else_branches) != 1:
            raise NotImplementedError(
                f"Expected one else branch in '{if_node.label}', got {len(else_branches)}."
            )
        region, _, else_branch = else_branches[0]
        else_states = list(else_branch.states())
        if len(else_states) != 1:
            raise NotImplementedError(
                f"Expected one state in the else branch of '{if_node.label}'."
            )
        else_state = else_states[0]
        copy_edges = [
            edge
            for edge in else_state.edges()
            if isinstance(edge.src, dace_nodes.AccessNode) and edge.src.data == input_connector
        ]
        if len(else_state.data_nodes()) != 3 or len(else_state.edges()) != 2:
            raise NotImplementedError(
                f"The else branch of '{if_node.label}' is not the expected self-copy."
            )
        if len(copy_edges) != 1:
            raise NotImplementedError(
                f"The else branch of '{if_node.label}' is not the expected self-copy."
            )
        scalar_node = copy_edges[0].dst
        if (
            else_state.out_degree(scalar_node) != 1
            or next(iter(else_state.out_edges(scalar_node))).dst.data != "__output"
        ):
            raise NotImplementedError(
                f"The else branch of '{if_node.label}' is not the expected self-copy."
            )
        else_scalar_name = scalar_node.data
        region.remove_branch(else_branch)
        if_node.sdfg.remove_data(else_scalar_name, validate=gtx_config.DEBUG)

        if not any(
            isinstance(node, dace_nodes.AccessNode) and node.data == input_connector
            for node in if_node.sdfg.data_nodes()
        ):
            state.remove_edge(input_edge)
            if_node.in_connectors.pop(input_connector)
            if_node.sdfg.remove_data(input_connector, validate=gtx_config.DEBUG)

        if_output_edges = [
            edge for edge in state.out_edges(if_node) if isinstance(edge.dst, dace_nodes.AccessNode)
        ]
        if len(if_output_edges) != 1:
            raise NotImplementedError(
                f"Expected one output for '{if_node.label}', got {len(if_output_edges)}."
            )
        if_output_edge = if_output_edges[0]
        scalar_output = if_output_edge.dst
        map_exit_edges = list(state.out_edges(scalar_output))
        if len(map_exit_edges) != 1 or map_exit_edges[0].dst is not producer_map_exit:
            raise NotImplementedError(
                f"The output of '{if_node.label}' is not written through the point-wise map."
            )
        map_exit_edge = map_exit_edges[0]
        state.add_edge(
            if_node,
            if_output_edge.src_conn,
            producer_map_exit,
            map_exit_edge.dst_conn,
            dace.Memlet(
                data=output_data,
                subset=map_exit_edge.data.subset,
                dynamic=if_output_edge.data.dynamic,
            ),
        )
        state.remove_edge(map_exit_edge)
        state.remove_edge(if_output_edge)
        state.remove_node(scalar_output)
        sdfg.remove_data(scalar_output.data, validate=gtx_config.DEBUG)

        # The nested if previously produced a scalar, but now produces the output
        # array. Integrate its descriptors with the parent SDFG to match the new
        # direct output connection.
        dealias.integrate_nested_sdfg(if_node.sdfg)
        log.info(
            "graupel in-place hook: write '%s' conditionally in '%s'.",
            input_data,
            if_node.label,
        )


def _read_before_write_inside_scan(
    scan: dace_nodes.NestedSDFG, read_connectors: frozenset[str], write_connector: str
) -> None:
    """Order the reads of 'read_connectors' before the writes of 'write_connector'.

    After the transformation, both connectors refer to the same field, and the scan reads
    and writes the same element in the same iteration. The writes of the scan output
    are not ordered after the reads of the input in the same state, so we add empty
    memlets from the consumers of the read data to the written access node.
    """
    for state in scan.sdfg.states():
        writes = [
            node
            for node in state.data_nodes()
            if node.data == write_connector and state.in_degree(node) > 0
        ]
        if not writes:
            continue
        consumers = {
            edge.dst
            for node in state.data_nodes()
            if node.data in read_connectors
            for edge in state.out_edges(node)
        }
        for write_node in writes:
            after_write = set(state.bfs_nodes(write_node))
            for consumer in consumers:
                if consumer in after_write:
                    raise NotImplementedError(
                        f"Write of '{write_connector}' occurs before '{consumer}' reads it."
                    )
                if write_node not in set(state.bfs_nodes(consumer)):
                    state.add_nedge(consumer, write_node, dace.Memlet())


def update_fields_in_place(sdfg: dace.SDFG) -> None:
    """Update the temperature and the precipitating species of 'graupel_run' in place.

    To be used as 'GT4PyAutoOptHook.TopLevelDataFlowPost' hook. See the module docstring.
    If the SDFG does not have the expected structure, it is not modified.
    """
    states = list(sdfg.states())
    if len(states) != 1:
        log.warning("graupel in-place hook skipped: expected one state, got %d.", len(states))
        return
    state = states[0]
    scan_and_map = _find_scan(state)
    if scan_and_map is None:
        log.warning("graupel in-place hook skipped: no forward scan at the top level.")
        return
    scan, scan_map_entry = scan_and_map

    fields: list[_InPlaceField] = []
    for input_data, (output_data, scan_connector) in _IN_PLACE_FIELDS.items():
        field = _find_in_place_field(
            sdfg=sdfg,
            state=state,
            scan=scan,
            scan_map_entry=scan_map_entry,
            input_data=input_data,
            output_data=output_data,
            scan_connector=scan_connector,
        )
        if isinstance(field, str):
            log.warning("graupel in-place hook skipped: %s.", field)
            return
        fields.append(field)

    masked_updates = [
        *[(field.input_data, field.output_data, field.intermediate_node) for field in fields],
        ("q_in_0", "q_out_0", next(node for node in state.data_nodes() if node.data == "q_out_0")),
        ("q_in_1", "q_out_1", next(node for node in state.data_nodes() if node.data == "q_out_1")),
    ]
    _write_masked_updates_to_fields(sdfg=sdfg, state=state, fields=masked_updates)

    for field in fields:
        # The point-wise map writes into the input field, and the scan reads from it.
        _replace_scan_input(
            sdfg=sdfg,
            state=state,
            old_node=field.intermediate_node,
            new_node=state.add_access(field.input_data),
            new_node_offsets=field.input_offsets,
        )
        _read_before_write_inside_scan(
            scan, field.scan_input_connectors, field.scan_output_connector
        )
        log.info(
            "graupel in-place hook: replaced '%s' by '%s', and '%s' by '%s'.",
            field.intermediate_node.data,
            field.input_data,
            field.output_data,
            field.input_data,
        )
    # The scan writes into the input field.
    _rename_data(sdfg, state, {field.output_data: field.input_data for field in fields})

    sdfg.validate()
