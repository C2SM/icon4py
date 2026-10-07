# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import difflib
import os
import pathlib
import re
import subprocess
import sys

import pytest

from icon4py.bindings import all_bindings
from icon4py.tools.py2fgen import _utils

from .test_boundary_kinds import ICON_VP_ARGUMENTS


logger = _utils.setup_logger(__name__)

# The .c source is not snapshotted: it is bulky CFFI-generated code that
# varies between cffi versions.
_SNAPSHOT_SUFFIXES = (".py", ".f90", ".h")


_ICON_PRECISIONS = ("double", "mixed", "single")

# Only the double snapshot is stored. Mixed and single differ from it only in the C type of the
# float arguments ICON passes in single precision, which `_derive` substitutes.
_VP_NAMES = set().union(*ICON_VP_ARGUMENTS.values())


def _reference(suffix: str) -> pathlib.Path:
    base = pathlib.Path(__file__).parent.resolve() / "references"
    return base / f"{all_bindings.LIBRARY_NAME}{suffix}"


def _actual(suffix: str, icon_precision: str) -> pathlib.Path:
    base = pathlib.Path(__file__).parent.resolve() / "references_new" / icon_precision
    return base / f"{all_bindings.LIBRARY_NAME}{suffix}"


def _derive(text: str, suffix: str, icon_precision: str) -> str:
    """The double snapshot as ICON in `icon_precision` sees it."""

    def is_single(name: str) -> bool:
        return icon_precision == "single" or (icon_precision == "mixed" and name in _VP_NAMES)

    if suffix == ".f90":
        return re.sub(
            r"real\(c_double\)(.*::\s*(\w+))$",
            lambda m: f"real(c_float){m[1]}" if is_single(m[2]) else m[0],
            text,
            flags=re.MULTILINE,
        )
    if suffix == ".h":
        return re.sub(
            r"\bdouble (\*?\w+)",
            lambda m: f"float {m[1]}" if is_single(m[1].lstrip("*")) else m[0],
            text,
        )
    return text


def diff(reference: str, actual: str, *, ignore_whitespace: bool = False) -> bool:
    if ignore_whitespace:  # clang-format wraps the shorter `float` lines differently
        reference, actual = " ".join(reference.split()), " ".join(actual.split())
    clean = True
    for line in difflib.context_diff(
        reference.splitlines(keepends=True), actual.splitlines(keepends=True)
    ):
        logger.info(f"result line: {line}")
        clean = False
    return clean


@pytest.mark.parametrize("icon_precision", _ICON_PRECISIONS)
def test_references(icon_precision):
    cli_args = []
    for suffix in _SNAPSHOT_SUFFIXES:
        actual = _actual(suffix, icon_precision)
        actual.parent.mkdir(parents=True, exist_ok=True)
        cli_args += [f"--output-{suffix[1:]}", str(actual)]
    # a fresh interpreter, since the bindings read the precision at import
    result = subprocess.run(
        [sys.executable, "-m", "icon4py.bindings.all_bindings", *cli_args],
        env={**os.environ, "ICON4PY_BINDINGS_ICON_PRECISION": icon_precision},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr

    for suffix in _SNAPSHOT_SUFFIXES:
        reference = _derive(_reference(suffix).read_text(), suffix, icon_precision)
        actual = _actual(suffix, icon_precision).read_text()
        ignore_whitespace = suffix == ".h" and icon_precision != "double"
        assert diff(reference, actual, ignore_whitespace=ignore_whitespace), suffix
