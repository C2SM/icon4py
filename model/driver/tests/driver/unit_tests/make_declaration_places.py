# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""
Regenerate `declaration_places.json`, the dims of every declared leaf before the split.

The fixture pins the place of each leaf at `cc84fcc51b`, where the tag still carried its
dims, so the migration is checked leaf by leaf. It cannot be regenerated from the migrated
tree, which has no dims on the tag: this script unpacks the recorded commit into a temporary
directory and imports the states from there.

    uv run --frozen python model/driver/tests/driver/unit_tests/make_declaration_places.py
"""

from __future__ import annotations

import importlib
import io
import json
import pathlib
import subprocess
import sys
import tarfile
import tempfile
import typing


#: the commit the fixture is generated from, the tree before place and dtype left the tag
COMMIT = "cc84fcc51b"

#: the `src` modules that declare a `state.State`, by module name
STATE_MODULES = (
    "icon4py.model.common.states",
    "icon4py.model.atmosphere.diffusion.diffusion",
    "icon4py.model.atmosphere.dycore.solve_nonhydro",
    "icon4py.model.atmosphere.subgrid_scale_physics.muphys.component",
    "icon4py.model.atmosphere.subgrid_scale_physics.physics_driver.physics_driver",
    "icon4py.model.atmosphere.subgrid_scale_physics.physics_driver.physics_state",
    "icon4py.model.atmosphere.subgrid_scale_physics.surface.component",
    "icon4py.model.atmosphere.subgrid_scale_physics.surface.surface_states",
    "icon4py.model.atmosphere.subgrid_scale_physics.tmx.component",
    "icon4py.model.atmosphere.subgrid_scale_physics.tmx.tmx_states",
    "icon4py.model.atmosphere.tracer_advection.tracer_advection",
)

#: the module the state mechanism lives in, by module name
STATE_MODULE = "icon4py.model.common.state"

FIXTURE = pathlib.Path(__file__).with_name("declaration_places.json")


def state_classes() -> list[type]:
    """Every `state.State` subclass the modules of `STATE_MODULES` define, transitively."""
    state = importlib.import_module(STATE_MODULE)
    classes: list[type] = []
    seen: set[type] = set()
    pending = [state.State]
    while pending:
        for cls in pending.pop().__subclasses__():
            if cls in seen:
                continue
            seen.add(cls)
            pending.append(cls)
            if cls.__module__ in STATE_MODULES:
                classes.append(cls)
    return classes


def _import_commit(tree: pathlib.Path) -> None:
    """Make the unpacked tree win over the editable install of the repository."""
    repo = pathlib.Path(__file__).resolve().parents[5]
    sys.path[:] = [path for path in sys.path if str(repo) not in path or "/model/" not in path]
    sys.meta_path[:] = [
        finder
        for finder in sys.meta_path
        if not typing.cast(type, finder).__module__.startswith("__editable__")
    ]
    sys.path[:0] = [str(path) for path in sorted(tree.glob("model/**/src"))]


def _dims_of_the_old_leaves() -> dict[str, list[str]]:
    """The dims of each leaf, read from the `dims` of its quantity tag."""
    state = importlib.import_module(STATE_MODULE)
    for module in STATE_MODULES:
        importlib.import_module(module)

    places: dict[str, list[str]] = {}
    for cls in state_classes():
        for name, tag, _optional in state._declarations(cls):
            places[f"{cls.__qualname__}.{name}"] = [dim.value for dim in tag.dims]
        for name, _pair, tag in state._pairs(cls):
            places[f"{cls.__qualname__}.{name}"] = [dim.value for dim in tag.dims]
    return places


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tree = pathlib.Path(tmp)
        archive = subprocess.run(
            ["git", "archive", COMMIT, "model"], check=True, capture_output=True
        )
        with tarfile.open(fileobj=io.BytesIO(archive.stdout)) as tarball:
            tarball.extractall(tree, filter="data")
        _import_commit(tree)
        places = _dims_of_the_old_leaves()
    FIXTURE.write_text(json.dumps(places, indent=2, sort_keys=True) + "\n")
    print(f"{len(places)} leaves written to {FIXTURE}.")


if __name__ == "__main__":
    main()
