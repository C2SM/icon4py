# The tmx land seam, and what SSE can reach from it

*Established 2026-09-21, while scoping M4 ("wire SSE into the tmx seam").*

M4 was planned as an integration slice: take the SSE component built in M3 and
attach it to the tmx surface scheme, replacing the prescribed `land_*` inputs.
That turns out not to be possible, for a structural reason worth writing down:
**SSE supplies none of the fields the seam prescribes.** This note records the
contract, the evidence, and what the seam actually needs.

## The seam

`tmx`'s surface scheme takes the land surface as given. On branch
`origin/tmx-surface`, `SurfaceInputState`
(`.../subgrid_scale_physics/tmx/src/.../surface/surface_states.py`) marks the cut
explicitly — *"prescribed land fluxes (JSBACH cut line: taken as inputs, not
modelled)"* — with seven fields. Each is owned by exactly one JSBACH process:

| seam field | JSBACH variable | owning process | declared at |
|---|---|---|---|
| `land_tskin` | `t_srf` | **SEB** | `mo_seb_memory_class.f90:312` |
| `land_qsat_star` | `qsat_star` | **SEB** | `mo_seb_memory_class.f90:287` |
| `land_latent_hflx` | `latent_hflx` | **SEB** | `mo_seb_memory_class.f90:218` |
| `land_sensible_hflx` | `sensible_hflx` | **SEB** | `mo_seb_memory_class.f90:227` |
| `land_evapotrans` | `evapotrans` | **HYDRO** | `mo_hydro_memory_class.f90:388` |
| `land_q_snocpymlt` | `q_snocpymlt` | **HYDRO** | `mo_hydro_memory_class.f90:557,616` |
| `land_rough_m` | `rough_m` | **TURB** | `mo_turb_memory_class.f90:156` |

SEB owns four, HYDRO two, TURB one. SSE owns zero.

SSE's two outward-facing fields, `grnd_hflx` and `hcap_grnd`, do appear in the
JSBACH → atmosphere argument list (`mo_jsb_interface.f90:104-105`), but the tmx
surface scheme does not consume them: they are not in `SurfaceInputState`. Within
`jsbach_lite`+tmx they are internal, and their only consumer is SEB.

## Why SSE cannot be attached first

The SSE↔SEB relationship is a **loop**, not a link in a chain:

- SEB reads `grnd_hflx` and `hcap_grnd` from SSE (`mo_seb_land.f90:288-289`, both `IN`).
- SSE reads `t_srf` from SEB — it is the Dirichlet top boundary of the soil column.

So SSE sits *behind* SEB relative to the atmosphere. There is no edge from SSE to
tmx to wire; every path from SSE to the seam passes through SEB.

### The loop is lagged, which is the good news

ICON closes the loop explicitly, not iteratively. `mo_seb_land.f90:417-425`:

```fortran
! This is the heat capacity from the previous time step used in the surface energy
! balance; hcap_grnd will be updated later in the SSE_ process.
heat_cap(ic) = hcap_grnd(ic)
...
forc_hflx(ic) = grnd_hflx(ic)
```

Within a step SEB runs **first**, consuming SSE's *previous-step* output; SSE then
runs and overwrites it. Coupling the two therefore needs only correct ordering —
no inner iteration, no simultaneous solve. That makes SEB a tractable next
increment rather than an open-ended one.

## The tiles line up

In `init_usecase_lite_tmx` (`mo_jsb_model_usecases.f90:178-179`) SEB is registered
on the **box** tile with action `ON_LEAFS_`, alongside RAD, HYDRO and TURB. The
leaves of the box tree are `lake`, `glac`, `veg`. SSE is registered on `land` with
`ON_LEAFS_` (`:197,203`), so it runs on `glac` and `veg`.

SEB and SSE therefore run on **the same two land leaves**, and the SSE→SEB
exchange is per leaf with no aggregation in between. The aggregation only serves
the box-level fields that face the atmosphere. This means the two-child
`weighted_by_fract` operator already ported in M3 is the right and sufficient
machinery for SEB as well — the tree aggregates pairwise twice (`glac`+`veg`→`land`,
then `lake`+`land`→`box`).

## The oracle premise improved

The plan specified `exp.aes_bubble_land_tmx` as M4's tier-2 oracle. That is no
longer needed: `exp.exclaim_planet_aesPhys_sb` — the experiment M1 already adopted,
and the source of the v2 archives — **runs tmx itself** (`aes_vdf_nml`
`use_tmx=.TRUE.`, line 218; and `use_tmx=.TRUE.` in the jsbach namelist, line 262).
The seam is live in the same run that produced the SSE savepoints, so a seam test
needs no second experiment, no second grid and no second archive family.

What it does need is serialization: of SEB only `t_srf` is captured today
(`mo_icon4py_verification.f90:1847,1909,1921`). Porting SEB means a dataset bump
to v3 for its inputs (`fact_q_air`, `fact_qsat_srf` from TURB; `rad_srf_net` from
RAD; `weq_snow_soil`, `fract_snow` from HYDRO; the A2L atmospheric block) and its
outputs.

## Consequence for sequencing

The plan's M5 order is "TURB → SEB → RAD → HYDRO". The seam contract argues for
**SEB first**: it is SSE's only neighbour, it owns the majority of the seam, it
runs on the same leaves with the same aggregation, and its coupling to the work
already done is explicit rather than implicit. Its non-SSE inputs can be forced
from savepoints exactly as `t_srf` is forced today, so it can be validated in
isolation before TURB/RAD/HYDRO exist.

Note this also supersedes the earlier suggestion that HYDRO come next. HYDRO's
attraction was unlocking `l_heat_cap_dyn`/`l_heat_cond_dyn` for SSE; that remains
true, but it is a refinement of SSE's forcing, not a step toward the seam.
