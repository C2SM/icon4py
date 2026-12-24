# Writing the port

Every rule in the
[implementation guidelines](../../../../CODING_GUIDELINES.md#implementation-guidelines)
and in [GT4Py pitfalls](gt4py-pitfalls.md) applies. This file is what is
specific to porting.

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

Variable names. ICON4Py names, never the Fortran ones. Where they differ, the
state leaf or config option docstring says "Declared as `X` in ICON." and
nowhere else. Naming rules are in the
[implementation guidelines](../../../../CODING_GUIDELINES.md#implementation-guidelines)
and
`docs/stencil_naming_convention.md`, `docs/variable_naming_convention.md`.

Provenance. One line per module or class: "Port of `<routine>` in
`<mo_file.f90>`." No line numbers (they drift with every ICON commit), no call
sites, no `sync_patch_array` or refin-ctrl markers, no "Fuses ...", no
porting-order labels such as "Stage A". A comment marks where the port
deliberately changes ICON's numbers, and says what ICON does.

Porting notes do not go into the package (they go stale within weeks). A GT4Py
workaround is a `TODO(owner)` at the site with the GT4Py issue link. A general
finding that no test would catch goes to [GT4Py pitfalls](gt4py-pitfalls.md),
as a rule with its reason.

Unused options and fields. Every config option and every input field is read
on a path of a ported branch, whether the validation experiment takes it or not
([scoping](scoping.md), Coverage). One that is never read, or read only in a
branch the config rejects, is removed or rejected in `__post_init__`, so a run
that sets it fails instead of computing something else. Where a branch is dead
only because of what the caller passes, say so at the branch, naming the call
site and the value: it becomes live when that call site changes.

Configuration.

- `config.py` holds one `@dataclasses.dataclass(kw_only=True)` `<Name>Config`,
  as in the example package (question 4 in [SKILL.md](../SKILL.md)), and
  imports no stencils.
- Each option is `typing.Annotated[<type>, ConfigOption(description=...)]`
  (ADR 0002), without `IconOption`.
- Defaults are ICON's, as the exact Fortran literals (`0.33333333333`, not
  `1/3`). The class docstring names the Fortran module and namelist.
- Enums are decorated with `@config_io.register_enum` and hold only the ported
  values.
- Namelist values reach it through a mapping in
  `scripts/python/fortran_config_converter.py`. A positional Fortran derived
  type is read with `unnamed_index`, and the converter checks the pinned
  positions.
- The timestep is configuration, not a test fixture.

Single precision, from the first commit. Every float that reaches a GT4Py
program is `ta.wpfloat`. A plain Python float passes in double precision and
fails only in single precision.

- The config's `__post_init__` ends with `ta.dataclass_float_to_wp(self)`.
- Scalars made in Python are wrapped: `ta.wpfloat(dtime.total_seconds())`,
  `ta.wpfloat(1.0 / prandtl)`, and the literals in `constant_args`.
- Float literals in field operators are `wpfloat("...")`.
