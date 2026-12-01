# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""
The dtype token of every declaration, read from the source.

The declarations are parsed, not imported, so a wrapped line cannot disturb the check and a
declaration in a test file is read like any other. Two properties are asserted: the third
argument is always a token of the dtype vocabulary, never a bare `dtype.Float`, and the token
of a `(stem, place)` pair is the one the tree carried before place and dtype left the tag.
"""

import ast
import pathlib


ROOT = next(
    parent for parent in pathlib.Path(__file__).resolve().parents if (parent / "tach.toml").exists()
)

#: the `(stem, place)` pairs whose field has variable precision today; from the tree before
#: the split, where the tag carried `precision="vp"`
VARIABLE_PRECISION = {
    ("ContravariantCorrection", "CellKHalf"),
    ("Divergence", "CellKHalf"),
    ("ExnerDynamicalIncrement", "CellK"),
    ("ExnerIauIncrement", "CellK"),
    ("ExnerTendencyDueToSlowPhysics", "CellK"),
    ("HorizontalGradientOfDivergence", "EdgeK"),
    ("HorizontalGradientOfExner", "EdgeK"),
    ("HorizontalKineticEnergy", "EdgeK"),
    ("HorizontalWindDeformation", "CellKHalf"),
    ("MeridionalGradientOfW", "CellKHalf"),
    ("NormalWindAdvectiveTendency", "EdgeK"),
    ("NormalWindIauIncrement", "EdgeK"),
    ("NormalWindTendencyDueToSlowPhysics", "EdgeK"),
    ("RhoIauIncrement", "CellK"),
    ("TangentialWind", "EdgeK"),
    ("TangentialWind", "EdgeKHalf"),
    ("VerticalGradientOfW", "CellK"),
    ("VerticalWindAdvectiveTendency", "CellKHalf"),
    ("Vn", "EdgeKHalf"),
    ("ZonalGradientOfW", "CellKHalf"),
}


def _is_field(node: ast.expr) -> bool:
    return (
        isinstance(node, ast.Attribute)
        and node.attr == "Field"
        and isinstance(node.value, ast.Name)
        and node.value.id == "field"
    )


def _name(node: ast.expr, module: str) -> str:
    """`qty.Vn` and `places.EdgeK` as `Vn` and `EdgeK`; a test-local tag as it is written."""
    text = ast.unparse(node)
    return text.removeprefix(f"{module}.")


def _declarations() -> list[tuple[pathlib.Path, int, ast.Subscript]]:
    """Every `field.Field[...]` of a leaf declaration in the repository, with its file and line."""
    declarations: list[tuple[pathlib.Path, int, ast.Subscript]] = []
    for package in ("model", "bindings", "tools"):
        for path in sorted(ROOT.glob(f"{package}/**/*.py")):
            tree = ast.parse(path.read_text(), filename=str(path))
            for node in ast.walk(tree):
                if not isinstance(node, ast.AnnAssign):
                    continue
                declarations.extend(
                    (path, node.lineno, subscript)
                    for subscript in ast.walk(node.annotation)
                    if isinstance(subscript, ast.Subscript) and _is_field(subscript.value)
                )
    return declarations


def _tokens() -> dict[tuple[str, str], set[str]]:
    """The tokens of each `(stem, place)` pair, from the third argument of its declarations."""
    tokens: dict[tuple[str, str], set[str]] = {}
    for path, line, subscript in _declarations():
        arguments = subscript.slice.elts if isinstance(subscript.slice, ast.Tuple) else []
        assert len(arguments) == 3, f"{path}:{line} does not name quantity, place and dtype."
        key = (_name(arguments[0], "qty"), _name(arguments[1], "places"))
        tokens.setdefault(key, set()).add(_name(arguments[2], "dtype"))
    return tokens


def test_no_declaration_writes_a_bare_token() -> None:
    bare = {
        f"{path}:{line}": ast.unparse(subscript.slice.elts[2])
        for path, line, subscript in _declarations()
        if isinstance(subscript.slice, ast.Tuple)
        and not ast.unparse(subscript.slice.elts[2]).endswith("]")
        and ast.unparse(subscript.slice.elts[2]) != "dtype.Bool"
    }
    assert bare == {}


def test_the_token_of_a_pair_is_the_one_the_tag_carried() -> None:
    tokens = _tokens()
    assert [pair for pair, pair_tokens in tokens.items() if len(pair_tokens) > 1] == []

    float_pairs = {
        pair: pair_tokens
        for pair, pair_tokens in tokens.items()
        if any(token.startswith("Float[") for token in pair_tokens)
    }
    assert {pair for pair, pair_tokens in float_pairs.items() if "Float[Vp]" in pair_tokens} == (
        VARIABLE_PRECISION
    )
    assert {pair for pair, pair_tokens in float_pairs.items() if "Float[Wp]" in pair_tokens} == (
        set(float_pairs) - VARIABLE_PRECISION
    )


def test_the_two_axes_of_the_token_cross_where_the_tree_says_they_do() -> None:
    tokens = _tokens()
    assert tokens[("Vn", "EdgeK")] == {"Float[Wp]"}  # a stem at two places with two precisions
    assert tokens[("Vn", "EdgeKHalf")] == {"Float[Vp]"}
    assert tokens[("Divergence", "CellK")] == {"Float[Wp]"}
    assert tokens[("Divergence", "CellKHalf")] == {"Float[Vp]"}
    assert tokens[("W", "EdgeKHalf")] == {"Float[Wp]"}  # two precisions at one place
    assert tokens[("TangentialWind", "EdgeKHalf")] == {"Float[Vp]"}
    assert tokens[("TangentialWind", "EdgeK")] == {"Float[Vp]"}  # one precision at two places
