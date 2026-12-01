---
tags: [components, model state, typing]
---

# Split place and dtype out of Quantity

- **Status**: valid
- **Authors**: Mikael Simberg (@msimberg)
- **Created**: 2026-12-01
- **Updated**: 2026-12-01

## Context

[ADR 0004](0004_typed_states_and_components.md) part01 put the grid place and
the precision on the `Quantity` tag: one tag per quantity *at one place*, with
`dims` and `precision` as class attributes. That made the tag carry three
unrelated facts, and three problems followed.

One tag per place: 105 tags over 90 quantities, 15 of them place duplicates
(`ThetaVOnCellK` and `ThetaVOnCellKHalf` were unrelated types). The same
quantity's metadata was written per place, so a CF name could drift between a
quantity's full-level and half-level tags.

Precision did not belong to the quantity at all. It varies within a quantity
(`Vn` is working precision on full levels, variable precision on half levels)
and within a place (`EdgeKHalf` holds both). It could not be a quantity
property without lying about one of the two.

Non-float fields had no home. Masks and level-index fields have no unit, so
they could not be `Quantity` tags, and they stayed untyped `gtx.Field`s in
string-keyed metadata tables.

## Decision

A field is a quantity, a place and a storage dtype. `Quantity` keeps only what
identifies the quantity: `units`, the CF `standard_name` and `long_name`. The
place and the dtype move onto the field type:

```python
class Pressure(Quantity, standard_name="air_pressure", units="Pa"): ...


class PhysicsState(State):
    pressure: field.Field[qty.Pressure, places.CellK, dtype.Float[Wp]]
    pressure_ifc: field.Field[qty.Pressure, places.CellKHalf, dtype.Float[Wp]]
    e_lev: field.Field[qty.ELev, places.CellK, dtype.Int[I32]]
    c_owner_mask: field.Field[qty.CellOwnerMask, places.Cell, dtype.Bool]
```

The last two leaves are illustrative: no such tag (`ELev`, `CellOwnerMask`) exists
today.

- `places.py` holds the closed set of 8 flat places (`Scalar`, `Cell`,
  `CellK`, `CellKHalf`, `EdgeK`, `EdgeKHalf`, `VertexK`, `VertexKHalf`), each
  with its gt4py dims written literally. No horizontal/vertical composition:
  with 8 values it bought a structure the names already carry.
- `dtype.py` holds the dtype tokens: `Float[Wp]`, `Float[Vp]`, `Int[I32]`,
  `Int[I64]`, `Bool`. Tokens are classes, not dtype values, because mypy
  separates type arguments but erases values. `resolve(token)` maps a token to
  the gt4py dtype at allocation time, so `ICON4PY_FLOAT_PRECISION` and
  `set_precision` keep working.
- The kind split (float versus int versus bool) lives in the token, not in a
  `Quantity` subclass. Kind subtyping (`Real(Quantity)` and friends) and
  per-kind field aliases (`RealField[Q, P, Wp]`) were considered and dropped:
  today they add no information, because every tag is a float quantity. They
  can be added later without changing `Field`.
- Every declaration spells all three arguments. No alias is defined in a
  quantity class body.
- Identity has two levels. Within one state, the leaf name is unique: two
  leaves of a state may share `(quantity, dims)`, deliberately, for ICON's
  now/next pairs (`airmass_now`/`airmass_new` and five more). Across states,
  `(quantity, dims)` is the key a mechanism path uses to find a leaf, and a
  path that holds one value per key must fail loudly on a second leaf of one
  key. Part02's `collect` decides its own pool rule; see the follow-up below.
- The 20 variable-precision facts of the old tags are written as `Vp` at their
  declaration sites, pinned by a test.

Breaking change, one migration, no shims (ICON4Py 0.5.0).

## Consequences

Positive:

- One tag per quantity. CF metadata is written once.
- mypy rejects a swapped quantity, a swapped place and a swapped dtype token;
  the old dims-based aliases (`fa.CellKField`) separated none of these.
- Masks, index fields and other unitless fields are expressible as `Quantity`
  tags, so static field factories can become components that return states.
- The dtype is resolved late, so single-precision CI is unaffected.

Negative:

- Nothing couples a quantity to its dtype token:
  `Field[ThetaV, places.CellK, dtype.Bool]` is a well-formed type. Review, the
  declaration tests and the migration fixture keep the pairs sensible. The
  deferred fix is the per-kind alias layer with bounded type variables, which
  brings the coupling back without touching `Field`.
- A declaration is longer than under 0004 part01 (60 characters against 36 for
  the annotation), because the place and the token are spelled out.
- The precision of a float leaf is written by hand at each declaration. A
  single-valued `(quantity, place)` mapping is asserted by test; a wrong token
  is a review problem, not a checker problem.

## Follow-ups

- Part02 (collect) must decide its pool rule: a pool can hold two buffers of
  one `(quantity, dims)` key (the now/next pairs), and one component view can
  declare both leaves. The leaf name is the per-state identity; the pool rule
  for cross-state picks is part02's decision.
- The static field factories (geometry, metrics, interpolation) still use
  `FieldMetaData` and untagged fields; tagging them is the next consumer of the
  `Int`/`Bool` tokens (part01b of the components plan).
- If mixed precision (`ICON4PY_FLOAT_PRECISION=mixed`) is revived, the
  `Float[Wp]`/`Float[Vp]` tokens are already where a static check can be added.

## References

- [ADR 0004](0004_typed_states_and_components.md): the typed states and
  components this change reshapes.
- C2SM/icon4py-knowledge `mwe/components/DESIGN.md`, section "03 Dims": the
  proposal this decision departs from (nested per-quantity place aliases and a
  runtime `InvalidDims` refusal, both dropped).
