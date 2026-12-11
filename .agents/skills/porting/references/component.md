# Component and driver

Read ADR 0004 (`docs/development/ADRs/0004_typed_states_and_components.md`) and
whatever part 02 and part 03 changed in it, and copy the example package the
user picked. This file states only what does not depend on the current API.

- New quantity tags go into `model/common/.../quantities.py`: CF `standard_name`
  where the table has one, otherwise a `long_name` without ICON names.
- Static fields (metrics, interpolation, geometry) are constructor arguments.
  Everything per step is in the typed input and output states.
- The component owns its intermediate buffers. The caller owns input and output.
- The driver calls the processes in ICON's order. ICON AES couples physics
  sequentially (`mo_aes_phy_config.f90`).
- Register the package everywhere the example package is registered: root
  `pyproject.toml` (workspace, mypy files), `tach.toml`, `noxfile.py`, CI.
  Change nothing else in the repository's tooling: no new linters or type
  checkers (ICON4Py uses mypy only), pre-commit hooks, dependencies or CI jobs.
  If the port needs one, ask the user. It then goes in its own PR
  ([slicing](slicing.md), side changes).
