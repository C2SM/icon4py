# Writing the port

Christoph's accept-but-ignore audit (Phase 1) and hazard catalogue apply. Every
rule in [review rules](../../../../CODING_GUIDELINES.md#review-rules) applies. This file is what is specific to porting.

Shared code first. Before writing a stencil, look for it in `model/common`,
dycore and diffusion: operator, constant, solver, metric field. Reuse it. When
it is missing and passes the generic test (`CODING_GUIDELINES.md`, "Shared code
and generic naming"), write it in `model/common`, named after the operation,
tested in common, in its own PR, before the component (S3). Examples in main:
`common/math/tridiagonal.py`, the `wgtfacq1_c` and `wgtfacq1_e` entries of the
metrics factory, `interpolation/stencils/interpolate_cell_field_to_edge.py`.

Small physics stencils (pressure from exner, saturation vapour pressure) stay in
the component, unless:

- the same formula already exists in `model/common/physics` or another
  component. Then reuse it, or move it to `model/common/physics` (S3).
- a similar one exists (same quantity, a different formula or constants). Never
  merge them silently, since that changes the numbers. While porting, ask the
  user at S3. In pre-review, post it as a review comment on the line.

Granularity. Group the field operators of a section into one module, and into
one program per halo-exchange interval, not one file per field operator. A
program exists only if the component calls it, otherwise inline the field
operator.

Static fields (time-independent functions of the grid: metric fields,
interpolation coefficients) are not computed in the component. Register them in
the metrics or interpolation factory, with their test in common, so other
components get them too. Compute them in GT4Py. Use numpy only where GT4Py
cannot express the computation (an absolute level index such as the surface
row), and say so on the entry. A field that needs a halo exchange gets
`do_exchange=True` on its entry, not an exchange in the component.

Names. ICON4Py names, never the Fortran ones. Where they differ, the state leaf
or config option docstring says "Declared as `X` in ICON." and nowhere else.
Naming rules are in [review rules](../../../../CODING_GUIDELINES.md#review-rules) and `docs/stencil_naming_convention.md`,
`docs/variable_naming_convention.md`.

Provenance. One line per module or class: "Port of `<routine>` in
`<mo_file.f90>`." No line numbers (they drift with every ICON commit), no call
sites, no `sync_patch_array` or refin-ctrl markers, no "Fuses ...", no
porting-order labels such as "Stage A".

Porting notes do not go into the package (they go stale within weeks). A GT4Py
workaround is a `TODO(owner)` at the site with the GT4Py issue link. A general
finding goes to the hazard catalogue.

Configuration.

- The `<Name>Config` dataclass follows the example package (question 4 in
  [SKILL.md](../SKILL.md)) and ADR 0002.
- Namelist values reach it through a mapping in
  `scripts/python/fortran_config_converter.py`. A positional Fortran derived
  type is read with `unnamed_index`, and the converter checks the pinned
  positions.
- The timestep is configuration, not a test fixture.
