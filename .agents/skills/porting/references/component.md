# Component and driver

Read ADR 0004 (`docs/development/ADRs/0004_typed_states_and_components.md`) and
whatever [#1572](https://github.com/C2SM/icon4py/pull/1572) and
[#1570](https://github.com/C2SM/icon4py/pull/1570) changed in it, or any follow
up ADRs, and follow
(critically) the example package the user picked. This file states only what
does not depend on the current API.

- New quantity tags go into `model/common/.../quantities.py`: CF `standard_name`
  where the table has one, otherwise a `long_name` without ICON names. Search
  the open PRs for the same quantity first, and agree the tag with their author.
- Static fields (metrics, interpolation, geometry) are constructor arguments.
  Everything per step is in the typed input and output states.
- The component allocates its intermediate buffers in its constructor.
- The driver calls the processes in ICON's order. ICON AES couples physics
  sequentially (`mo_aes_phy_config.f90`). NWP splits fast and slow physics
  (`mo_nh_interface_nwp.f90`).
- A scheme with sections before and after another process is one component per
  contiguous part, each at ICON's position in the order.
- A field kept from one time step to the next is an output of one step and an
  input of the next, held by the driver, as the dycore and diffusion diagnostic
  states are. A restart and the datatest both have to set it, so it is not
  hidden inside the component.
- Take from the driver what it already has (e.g. the air mass). Do not recompute
  it in the component.
- Before a section reads a neighbour, check which fields ICON and ICON4Py have
  exchanged at that point. Exchanges go at ICON's sync points. Where the port
  exchanges more or less than ICON, a comment says so.
- Register the package everywhere the example package is registered. `git grep`
  its name in `pyproject.toml`, `tach.toml`, `noxfile.py`,
  `scripts/python/generate_ci_pipeline.py`,
  `.github/workflows/icon4py-test-model.yml` and `model/driver/pyproject.toml`.
  Nothing else in the tooling changes ([SKILL.md](../SKILL.md)).
- When the component's config is added to `ExperimentConfig`, regenerate
  `model/driver/.../config_doc_cache.yaml` and commit it. No test checks it.
  Opening `icon4py-configdoc` rewrites it once the new data has loaded.
