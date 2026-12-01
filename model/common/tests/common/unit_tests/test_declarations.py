# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""
The dtype token of every declaration and of every typed signature, read from the source.

The declarations are parsed, not imported, so a wrapped line cannot disturb the check and a
declaration in a test file is read like any other. Two properties are asserted: the third
argument is always a token of the dtype vocabulary, never a bare `dtype.Float`, and the token
of a `(stem, place)` pair is the one the tree carried before place and dtype left the tag.
Two kinds of annotation are skipped: the ones in `type_checks.py`, whose malformed shapes are
what the typing tests assert against the checker, and the ones of a signature parametrized over
its own type variables, which writes a type variable where a declaration writes its token.
"""

import ast
import pathlib


ROOT = next(
    parent for parent in pathlib.Path(__file__).resolve().parents if (parent / "tach.toml").exists()
)

#: the module whose malformed annotations the typing tests assert against the checker
VIOLATIONS = "type_checks.py"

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


def _annotations(node: ast.AST) -> tuple[list[ast.expr], frozenset[str]]:
    """The annotations a node writes, and the type variables its signature binds for them."""
    if isinstance(node, ast.AnnAssign):
        return [node.annotation], frozenset()
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        arguments = [
            *node.args.posonlyargs,
            *node.args.args,
            *node.args.kwonlyargs,
            node.args.vararg,
            node.args.kwarg,
        ]
        annotations = [
            argument.annotation
            for argument in arguments
            if argument is not None and argument.annotation is not None
        ]
        if node.returns is not None:
            annotations.append(node.returns)
        return annotations, frozenset(parameter.name for parameter in node.type_params)
    return [], frozenset()


def _names_a_type_variable(subscript: ast.Subscript, type_variables: frozenset[str]) -> bool:
    """A signature parametrized over its own type variables declares no leaf."""
    return any(
        isinstance(node, ast.Name) and node.id in type_variables for node in ast.walk(subscript)
    )


def _declarations() -> list[tuple[pathlib.Path, int, ast.Subscript]]:
    """Every `field.Field[...]` a declaration or a typed signature writes, with its file and line."""
    declarations: list[tuple[pathlib.Path, int, ast.Subscript]] = []
    for package in ("model", "bindings", "tools"):
        for path in sorted(ROOT.glob(f"{package}/**/*.py")):
            if path.name == VIOLATIONS:
                continue
            tree = ast.parse(path.read_text(), filename=str(path))
            for node in ast.walk(tree):
                annotations, type_variables = _annotations(node)
                declarations.extend(
                    (path, subscript.lineno, subscript)
                    for annotation in annotations
                    for subscript in ast.walk(annotation)
                    if isinstance(subscript, ast.Subscript)
                    and _is_field(subscript.value)
                    and not _names_a_type_variable(subscript, type_variables)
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
