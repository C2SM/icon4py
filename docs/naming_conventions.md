# Naming conventions in ICON4Py

## Stencils

This naming convention should help to have a common style for stencil names.
It should help to read and understand stencil code.

### Multiple-word identifier format

The stencils must follow snake case.

### Length of name

The program name of the stencil needs to have less then 70 characters.

### Structure of name

The `field_operator` name should start with an underscore character.
The `program` name should be the same as for the field_operator without the underscore.
The `program` name should start with a verb.
Commonly used verbs are accumulate, add, apply, compute, copy, correct, extrapolate, interpolate, return, set, and
solve.
Prefer the most specific verb that describes the operation; `compute` is the catch-all for operations that have no more specific verb.
The verb can be followed by more describing words.

The describing words must state what the stencil computes and on which grid entities, and must not repeat the names of the variables in the signature.
In particular, a stencil name must not contain:

- the caller's argument or output variable names, for example `calculate_nabla2_for_z`, named after the Fortran temporary `z_nabla2_e`; unless the mathematics genuinely depends on the quantity itself (then the swap test below does not pass);
- Fortran temporary prefixes (`z_`, `p_`, `opt_`) or Fortran module names, for example `mo_intp_rbf_rbf_vec_interpol_cell`;
- the physical meaning of an operand that the mathematics does not depend on.

The floating point precision (`_wp`, `_vp`) is an exception to the list above: GT4Py does not yet have dtype generics, so the same operator may exist in both precisions, for example `interpolate_edge_field_to_half_levels_vp` and `interpolate_edge_field_to_half_levels_wp`. The suffix is then required and stays in the name; drop it once the precision is part of the operator's type.

To check a name, replace an input with an unrelated field of the same type: if the stencil still works but the name no longer reads correctly, the name is too specific. If the computation genuinely depends on the quantity, naming after it is fine: the swap test will not pass.

Generic does not mean meaningless: name the operation, not placeholders. `add_fields` is a generic name, `compute_a_plus_b` is not.

These naming rules apply to every stencil, wherever it lives. Whether a stencil belongs in `model/common` is a separate question, answered by the section on shared code and generic naming in [CODING_GUIDELINES.md](../CODING_GUIDELINES.md).

### Example

A good example for a stencil name is for the `field_operator name`:

```
_interpolate_to_cell_center
```

and for the program

```
interpolate_to_cell_center
```

## Variables

This naming convention should help to have a common style for variable names to improve the understandability of variables.

### Structure of name

In a discretized domain, it is important to know where a variable is located.
ICON uses unstructured grid with the computational domain splitted into a finite number of triangular prisms. In the horizontal coordinates, all quantities in ICON sit either at cell centers, edges, or vertices.
Currently, it is recommendded that we add a suffix, `_at_cells`, `_at_edges`, or `_at_vertices`, to a variable to let users understand the location at which the variable is defined.

The vertical coordinate is divided into a discrete number of levels and a variable can either sit on the so-called full levels (model levels) or k-half levels (interface of two stacking neighboring triangular prisms). We further add another suffix `_on_model_levels` or `_on_half_levels`to show that a variable is defined on model or k-half levels.

We do not add any suffix to all fundamental variables, for instance the prognostic variables updated by the model via solving some the Navier-Stokes equations, to indicate their location. The diagnostic quantities derived from those fundamental variables, for instance via interpolation, should be added with the suffixes as stated above to indicate where they are defined.

However, when there is no ambiguity, the suffix indicating its horizontal or vertical location can be omitted for a derived variable . For instance, we do not need to add `_at_cells`, `_at_edges`, or `_at_vertices` to `vn_on_half_levels` in icon4py because `vn` is only defined at edges.

### Example

The vertical wind speed on k-half levels with the contravariant correction due to the terrain-following coordinates is

```
contravariant_corrected_w_at_cells_on_half_levels
```

## Rules from reviews

Part of the [review rules](../CODING_GUIDELINES.md#review-rules), numbered as there.

- N2. Verb first, named after the operation: `compute_saturation_vapour_pressure_over_water`, not `sat_pres_water_on_cells` ([#1503](https://github.com/C2SM/icon4py/pull/1503#discussion_r4166441727)), as the [naming conventions for stencils](#stencils) ask. Don't invent names for things that already have one ([#1359](https://github.com/C2SM/icon4py/pull/1359#discussion_r3879508354)).
- N3. Interpolated field first, weights after ([#1475](https://github.com/C2SM/icon4py/pull/1475#discussion_r4025607007)).
- N4. Tendencies are `tend_<x>` ([#1502](https://github.com/C2SM/icon4py/pull/1502#discussion_r4166270052)). Parallel paths have parallel names ([#1491](https://github.com/C2SM/icon4py/pull/1491#discussion_r4122646400)). Names match sibling programs ([#1503](https://github.com/C2SM/icon4py/pull/1503#discussion_r4164161331)).
- N5. Physics names for intermediates, not `flux_up_c` ([#1491](https://github.com/C2SM/icon4py/pull/1491#discussion_r4130366333)).
- N6. No component prefix on types, the module alias gives it: `tmx_config.SolverType` ([#1457](https://github.com/C2SM/icon4py/pull/1457#discussion_r4003113889)).
- N7. The entry point is `run` ([#1475](https://github.com/C2SM/icon4py/pull/1475#discussion_r4024654873)). It is a component, not a granule ([#1475](https://github.com/C2SM/icon4py/pull/1475#discussion_r4036227251)).
- N8. Stencil modules are `<name>_stencils.py`, never the name of a component module ([#1491](https://github.com/C2SM/icon4py/pull/1491#discussion_r4130302626)).
- N9. Use the name ICON4Py already has for a quantity, not the Fortran one: `edge_cell_distance` from the grid geometry, not `edge_cell_length` ([#1457](https://github.com/C2SM/icon4py/pull/1457#discussion_r3940196871)). Follow [Variables](#variables), and where it is silent match the argument names of the existing stencils ([#1475](https://github.com/C2SM/icon4py/pull/1475#discussion_r4036402356)).
