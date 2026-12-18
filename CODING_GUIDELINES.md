# Coding Guidelines

## Software design

Designing a clean architecture for a software product is a difficult task and developers can easily overlook it under pressure or when they are eager to deliver exciting new features. However, choosing the quick solution instead of a clean one will likely lead to a large amount of additional work in the future (_technical debt_).

To keep technical debt at acceptable levels, design and implementation of new features should follow best practices:

1. Make sure your code is always covered by automatic testing to ensure its correctness. Where unit tests are impractical, use integration tests.
2. Adhere to the [SOLID](https://en.wikipedia.org/wiki/SOLID) principles of software design.
3. Do not reinvent the wheel: if someone solved your problem within the project or in a third party library, consider using their solution or extending it before writing a new component for the same purpose.
4. _You ain't gonna need it_ ([YAGNI](https://en.wikipedia.org/wiki/You_aren%27t_gonna_need_it)): do not design solutions for problems that might come up in the future, as chances are that you will never need that code. Focus on current problems and prepare for future requirements by writing clean code.
5. _Do not repeat yourself_ ([DRY](https://en.wikipedia.org/wiki/Don%27t_repeat_yourself)): if you are writing the same code snippet in several places, extract it into a function.
6. Use meaningful names: the purpose of an object should be clear from its name. Usually, class names are nouns and function names are verbs.

### Backends

Components, factories and the driver take a `model_backends.BackendLike` and pass it on unchanged. Each program customizes its own backend from it (`model_options.setup_program`, or `model_options.bind_backend` for a single program), which applies its program-specific options. Do not resolve the `BackendLike` to a concrete backend early, for example with `model_options.customize_backend(None, ...)`: a concrete backend cannot be customized anymore, so the program-specific options are dropped. To allocate fields, use `model_backends.get_allocator(backend)`.

<!--
TODO: we should add a doc folder (separate for `tools` and `model`? separate for each package?)


Remember that important design decisions should be properly documented for future reference and to share the knowledge with other developers. We decided to use lightweight _Architecture Decision Records_ (ADRs) for this purpose. The full list of ADRs and documentation for writing new ones can be found in [docs/functional/architecture/Index.md](docs/functional/architecture/Index.md).
-->

## Shared code and generic naming

Code that is not specific to a single model component belongs in `model/common`, and code that lives there must be named after the operation it performs, not after the caller that happens to use it. When a generic operation carries a caller-specific name, the next component does not find it and ports the same Fortran expression again: `dycore/compute_tangential_wind` and `tracer_advection/compute_edge_tangential` are the same `neighbor_sum` over `E2C2E`, written twice.

### Does it belong in `model/common`?

Describe in one sentence what the code does. If the sentence only needs

- grid entities (cell, edge, vertex, level) and dimensions, and
- mathematical operations (gradient, divergence, curl, interpolation, average, copy, tendency),

then the code is generic and belongs in `model/common`. If the sentence needs a named prognostic or diagnostic field (`vn`, `theta_v`, `exner`, a tracer) or a numerical scheme (Smagorinsky, PPM, FFSL, divergence damping), it is component-specific and stays in the component.

For example `tracer_advection/compute_tendency` computes `(new - old) / dtime`. Nothing in that sentence is a tracer, so the stencil belongs in `model/common`.

A physics formula on named fields (pressure from exner, saturation vapour pressure) stays in the component, unless another component uses the same formula. Then it moves to `model/common/physics`, in its own PR. Two similar formulas (the same quantity, with a different formula or constants) are never merged silently, since that changes the numbers.

This does not contradict the YAGNI item above: do not _generalise_ code speculatively so that it might be shared one day. But code that is _already_ generic should be placed and named generically from the start, because moving it later also means moving its tests and coordinating stencil renames.

### Naming

Stencil names must follow the [naming conventions for stencils](docs/stencil_naming_convention.md).

The same applies outside stencils: shared enums, options and dictionaries are named after what they configure, not after the component that introduced them.

## Code Style

We follow the [Google Python Style Guide][google-style-guide] with a few minor changes (mentioned below). Since the best way to remember something is to understand the reasons behind it, make sure you go through the style guide at least once, paying special attention to the discussions in the _Pros_, _Cons_, and _Decision_ subsections.

We deviate from the [Google Python Style Guide][google-style-guide] only in the following points:

- We use [`ruff-linter`][ruff-linter] instead of [`pylint`][pylint].
- We use [`ruff-formatter`][ruff-formatter] for source code and imports formatting, which may work differently than indicated by the guidelines in section [_3. Python Style Rules_](https://google.github.io/styleguide/pyguide.html#3-python-style-rules). For example, maximum line length is set to 100 instead of 79 (although docstring lines should still be limited to 79).
- According to subsection [_2.19 Power Features_](https://google.github.io/styleguide/pyguide.html#219-power-features), direct use of _power features_ (e.g. custom metaclasses, import hacks, reflection) should be avoided, but standard library classes that internally use these power features are accepted. Following the same spirit, we allow the use of power features in infrastructure code with similar functionality and scope as the Python standard library.
- According to subsection [_3.19.12 Imports For Typing_](https://google.github.io/styleguide/pyguide.html#31912-imports-for-typing), symbols from `typing` and `collections.abc` modules used in type annotations _"can be imported directly to keep common annotations concise and match standard typing practices"_. Following the same spirit, we allow symbols to be imported directly from third-party or internal modules when they only contain a collection of frequently used typying definitions.

Further guidance and repository- or package specific guidelines can be found in the respective `docs` folders and `README.md` files.
In particular

- [naming conventions for stencils](docs/stencil_naming_convention.md)
- [liskov integration style guide ](tools/docs/ICON_Liskov_integration_style_guide.md)

### Common questions

- `pass` vs `...` (`Ellipsis`)

  `pass` is the _no-op_ statement in Python and `...` is a literal value (called _Ellipsis_) introduced for slicing collections of unknown number of dimensions. Although they are very different in nature, both of them are used in places where a statement is required purely for syntactic reasons, and there is not yet a clear standard practice in the community about when to use one or the other. We decided to align with the common pattern of using `...` in the body of empty function definitions working as placeholders for actual implementations defined somewhere else (e.g. type stubs, abstract methods and methods appearing in `Protocol` classes) and `pass` in any other place where its usage is mixed with actual statements.

  ```python
  # Correct use of `...` as the empty body of an abstract method
  class AbstractFoo:
      @abstractmethod
      def bar(self) -> Bar: ...


  # Correct use of `pass` when mixed with other statements
  try:
      resource.load(id=42)
  except ResourceException:
      pass
  ```

### Error messages

Error messages should be written as sentences, starting with a capital letter and ending with a period (avoid exclamation marks). Try to be informative without being verbose.
The message should be kept to one sentence if reasonably possible.
Code objects such as 'ClassNames' and 'function_names' should be enclosed in single quotes, and so should string values used for message interpolation.

Examples:

```python
raise ValueError(
    f"Invalid argument 'dimension': should be of type 'Dimension', got '{dimension.type}'."
)
```

Interpolated integer values do not need double quotes, if they are indicating an amount. Example:

```python
raise ValueError(f"Invalid number of arguments: expected 3 arguments, got {len(args)}.")
```

The double quotes can also be dropped when presenting a sequence of values. In this case the message should be rephrased so the sequence is separated from the text by a colon ':'.

```python
raise ValueError(f"unexpected keyword arguments: {', '.join(set(kwarg_names} - set(expected_kwarg_names)))}.")
```

### Docstrings

We encourage to add doc strings for functions, classes and modules if they help the reader understand the code and contain information that is not obvious from the code itself. While we do not yet generate API documentation from doc strings we might do so in the future using [Sphinx] and some extensions such as [Sphinx-autodoc] and [Sphinx-napoleon]. These follow the Google Python Style Guide docstring conventions to automatically format the generated documentation. A complete overview can be found here: [Example Google Style Python Docstrings](https://sphinxcontrib-napoleon.readthedocs.io/en/latest/example_google.html#example-google).

Sphinx supports the [reStructuredText][sphinx-rest] (reST) markup language for defining additional formatting options in the generated documentation, however section [_3.8 Comments and Docstrings_](https://google.github.io/styleguide/pyguide.html#38-comments-and-docstrings) of the Google Python Style Guide does not specify how to use markups in docstrings. As a result, we decided to forbid reST markup in docstrings, except for the following cases:

- Cross-referencing other objects using Sphinx text roles for the [Python domain](https://www.sphinx-doc.org/en/master/usage/restructuredtext/domains.html#the-python-domain) (as explained [here](https://www.sphinx-doc.org/en/master/usage/restructuredtext/domains.html#python-roles)).
- Very basic formatting markup to improve _readability_ of the generated documentation without obscuring the source docstring (e.g. ``` ``literal`` ``` strings, bulleted lists).

We highly encourage the [doctest] format for code examples in docstrings. In fact, doctest runs code examples and makes sure they are in sync with the codebase.

### Module structure

In general, you should structure new Python modules in the following way:

1. _shebang_ line: `#! /usr/bin/env python3` (only for **executable scripts**!).
2. License header (see `.license_header.txt`, it is added automatically by `pre-commit` hook)
3. Module docstring.
4. Imports, alphabetically ordered within each block (fixed automatically by `ruff-formatter`):
   1. Block of imports from the standard library.
   2. Block of imports from general third party libraries using standard shortcuts when customary (e.g. `numpy as np`).
   3. Block of imports from specific modules of the project.
5. Definition of exported symbols (optional, mainly for re-exporting symbols from other modules):

```python
__all__ = ["func_a", "CONST_B"]
```

6. Public constants and typing definitions.
7. Module contents organized in a convenient way for understanding how the pieces of code fit together, usually defining functions before classes.

Try to keep sections and items logically ordered, add section separator comments to make section boundaries explicit when needed. If there is not a single evident logical order, pick the order you consider best or use alphabetical order.

Consider configuration files as another type of source code and apply the same criteria, using comments when possible for better readability.

### Ignoring QA errors

You may occasionally need to disable checks from _quality assurance_ (QA) tools (e.g. linters, type checkers, etc.) on specific lines as some tool might not be able to fully understand why a certain piece of code is needed. This is usually done with special comments, e.g. `# noqa: F401`, `# type: ignore`. However, you should **only** ignore QA errors when you fully understand their source and rewriting your code to pass QA checks would make it less readable. Additionally, you should add a short descriptive code if possible (check [ruff rules][ruff-rules] and [mypy error codes][mypy-error-codes] for reference; use `ruff rule <CODE>` to look up the name for a specific code):

```python
f = lambda: "empty"  # noqa: E731 [lambda-assignment]
```

and, if needed, a brief comment for future reference:

```python
...
return undeclared_symbol  # noqa: F821 [undefined-name] on purpose to trigger black-magic
```

The same holds for every marker (`# type: ignore`, `# noqa`, `pytest.mark.skip`, `pytest.mark.xfail`): its reason goes on the marker line.

## Testing

Testing components is a critical part of a software development project. We follow standard software engineering practices and write unit, integration, and regression tests. [Doctests][doctest] are great for documentation purposes, but they lack features and are difficult to debug, therefore they should not be used as replacement for proper unit tests except in trivial cases.

### Test suite folder structure

Each software component project in the repository should place tests inside a folder named `tests`, which should be a proper Python package structured with the following content:

- a `__init__.py` file at root level adding subfolders as members of a virtual `tests.` package
- a `<component>` folder with a **unique name** in this repository for the package being tested (e.g. `atmosphere_tracer_advection` for the `icon4py.model.atmosphere.tracer_advection` component).

The `<component>` folder should be a Python package and contain subfolders for every kind of test (e.g. `unit_tests`, `integration_tests`, ...). If needed, it may contain at any level of the file tree a `conftests.py` module for changing the pytest configuration, a `fixtures.py` module with shared fixture definitions and a `utils.py`python modules testing utilities used in the tests.

Example:

```text
/model/system/subsystem/component/
   src/
      ...
   tests/
      __init__.py          # REQUIRED to make this folder a Python package
            # Content of 'tests/__init__.py'
            # This code adds subfolders as subpackages of the `tests.` namespace package 
            __path__ = __import__("pkgutil").extend_path(__path__, __name__)

      system_subsystem_component/
         __init__.py       # REQUIRED to make this folder a Python package
         conftest.py       # pytest settings only
         fixtures.py       # fixture definitions (it might be also a package)
         utils.py          # other shared testing utilities (it might be also a package)
         stencil_tests/
            conftest.py    # specific pytest settings for this folder 
            test_foo.py
            ...
         unit_test/
            test_bar.py
            ...
```

Each implementation file has one test file with the matching name: `stencils/<stage>_stencils.py` is tested in `stencil_tests/test_<stage>_stencils.py`, `<stage>.py` in `integration_tests/test_<stage>.py`.

The `scripts-cli` tool contains commands to check some of these points.

For further explanations about the trade-offs of using Python packages for tests organization, the [`pytest` import mechanisms](https://docs.pytest.org/en/stable/explanation/pythonpath.html#import-modes) documentation is a helpful reference. For further explanations about the parametrization of fixtures and tests, the [basics](https://docs.pytest.org/en/stable/how-to/parametrize.html#parametrize-basics) and [advanced](https://docs.pytest.org/en/stable/example/parametrize.html#parametrization-with-multiple-fixtures) `parametrize` examples in the pytest documentation are also very helpful.

### Stencil tests

Test suites inside a `stencil_tests` folder are generally run in integration mode with [icon-exclaim](https://github.com/C2SM/icon-exclaim) and should only contain tests for the GT4Py stencils that might be integrated into ICON.

## Review rules

Rules taken from the review comments on the tmx port (#1359 to #1503), each linked to a comment that asked for it. The agent pre-review (`.agents/skills/pre-review`) checks a diff against them one group at a time and cites them by number.

### Comments and docstrings (C)

- C1. No comment or docstring that restates the computation (see [Docstrings](#docstrings)) ([#1475](https://github.com/C2SM/icon4py/pull/1475#discussion_r4025594050)).
- C2. One-line docstrings by default ([#1457](https://github.com/C2SM/icon4py/pull/1457#discussion_r3940134102)). Units and domain contracts ("on the full column") where the code cannot show them ([#1502](https://github.com/C2SM/icon4py/pull/1502#discussion_r4166095737)).
- C3. No Fortran call sites, line ranges, `sync_patch_array` or refin-ctrl markers, routine maps, "Fuses ..." ([#1475](https://github.com/C2SM/icon4py/pull/1475#discussion_r4025212522), [#1457](https://github.com/C2SM/icon4py/pull/1457#discussion_r3989234645)). No porting notes in the package ([#1359](https://github.com/C2SM/icon4py/pull/1359#discussion_r3879450343)).
- C4. No narrative about scheduling, overlap or debugging ([#1475](https://github.com/C2SM/icon4py/pull/1475#discussion_r4079516142)).
- C5. A clear name instead of an explaining comment (see [Software design](#software-design), item 6) ([#1491](https://github.com/C2SM/icon4py/pull/1491#discussion_r4145931023)).
- C6. Plain `#` comments and plain-text docstrings. Markup (Sphinx roles, reST, `#:`) is an exception that needs a reason, not the default ([#1490](https://github.com/C2SM/icon4py/pull/1490#discussion_r4120051444)).
- C7. No vague words ("often it fires") ([#1491](https://github.com/C2SM/icon4py/pull/1491#discussion_r4153475817)).
- C8. No statements that go stale ("measured on v08") ([#1503](https://github.com/C2SM/icon4py/pull/1503#discussion_r4180168953)). A TODO names its owner and its removal condition ([#1503](https://github.com/C2SM/icon4py/pull/1503#discussion_r4180284398)).
- C9. A marker's reason goes on the marker line ([#1457](https://github.com/C2SM/icon4py/pull/1457#discussion_r3931301731)).
- C10. Every technical claim is verified: no invented cause ([#1502](https://github.com/C2SM/icon4py/pull/1502#discussion_r4166785441)), no verified cause softened to "cause unknown" ([#1491](https://github.com/C2SM/icon4py/pull/1491#discussion_r4153518061)).

### Names and shared code (N)

- N1. Search common before writing ([#1490](https://github.com/C2SM/icon4py/pull/1490#discussion_r4092716747), [#1359](https://github.com/C2SM/icon4py/pull/1359#discussion_r3796611843) redefined constants). Concrete physical processes stay in the component unless another component uses the same formula, and a move to common is its own PR ([#1359](https://github.com/C2SM/icon4py/pull/1359#discussion_r3892492777)). Similar formulas are never merged silently.
- N2. Verb first, named after the operation: `compute_saturation_vapour_pressure_over_water`, not `sat_pres_water_on_cells` ([#1503](https://github.com/C2SM/icon4py/pull/1503#discussion_r4166441727)), as the [naming conventions for stencils](docs/stencil_naming_convention.md) ask. Don't invent names for things that already have one ([#1359](https://github.com/C2SM/icon4py/pull/1359#discussion_r3879508354)).
- N3. Interpolated field first, weights after ([#1475](https://github.com/C2SM/icon4py/pull/1475#discussion_r4025607007)).
- N4. Tendencies are `tend_<x>` ([#1502](https://github.com/C2SM/icon4py/pull/1502#discussion_r4166270052)). Parallel paths have parallel names ([#1491](https://github.com/C2SM/icon4py/pull/1491#discussion_r4122646400)). Names match sibling programs ([#1503](https://github.com/C2SM/icon4py/pull/1503#discussion_r4164161331)).
- N5. Physics names for intermediates, not `flux_up_c` ([#1491](https://github.com/C2SM/icon4py/pull/1491#discussion_r4130366333)).
- N6. No component prefix on types, the module alias gives it: `tmx_config.SolverType` ([#1457](https://github.com/C2SM/icon4py/pull/1457#discussion_r4003113889)).
- N7. The entry point is `run` ([#1475](https://github.com/C2SM/icon4py/pull/1475#discussion_r4024654873)). It is a component, not a granule ([#1475](https://github.com/C2SM/icon4py/pull/1475#discussion_r4036227251)).
- N8. Stencil modules are `<name>_stencils.py`, never the name of a component module ([#1491](https://github.com/C2SM/icon4py/pull/1491#discussion_r4130302626)).
- N9. Use the name ICON4Py already has for a quantity, not the Fortran one: `edge_cell_distance` from the grid geometry, not `edge_cell_length` ([#1457](https://github.com/C2SM/icon4py/pull/1457#discussion_r3940196871)). Follow `docs/variable_naming_convention.md`, and where it is silent match the argument names of the existing stencils ([#1475](https://github.com/C2SM/icon4py/pull/1475#discussion_r4036402356)).
- N10. A field that depends only on the horizontal mesh (edge lengths, distances, areas) belongs in the grid geometry, not in a component's metric state. Metric fields depend on the vertical grid and the run's configuration ([#1457](https://github.com/C2SM/icon4py/pull/1457#discussion_r3940196871)). If the geometry lacks the field, add it there in its own PR, as #1462 did.
- N11. A test helper that is not specific to the component (loading the experiment's namelists, finding the serialized data) goes to `model/testing`, so the next component finds it ([#1457](https://github.com/C2SM/icon4py/pull/1457#discussion_r3993026158)).

### GT4Py (G)

- G1. GT4Py, not numpy, for anything computed on fields ([#1457](https://github.com/C2SM/icon4py/pull/1457#discussion_r3931282471)).
- G2. No program that only a test calls, inline a field operator with one caller ([#1475](https://github.com/C2SM/icon4py/pull/1475#discussion_r4025336535), [#1475](https://github.com/C2SM/icon4py/pull/1475#discussion_r4025340649)).
- G3. One program per halo-exchange interval, not one file per field operator ([#1475](https://github.com/C2SM/icon4py/pull/1475#discussion_r4036623358), [#1359](https://github.com/C2SM/icon4py/pull/1359#discussion_r3864569404)). Don't defer fusion on guessed performance ([#1359](https://github.com/C2SM/icon4py/pull/1359#discussion_r3892542891)).
- G4. One source of vertical bounds per stencil, no `minlvl`/`maxlvl`, no `nlev` next to `vertical_end` ([#1491](https://github.com/C2SM/icon4py/pull/1491#discussion_r4146014957)). Every `KHalf`/`K` domain has a lower bound ([#1491](https://github.com/C2SM/icon4py/pull/1491#discussion_r4090886077)). Assembly bounds equal solve bounds ([#1488](https://github.com/C2SM/icon4py/pull/1488#discussion_r4083861353)).
- G5. Write the arithmetic the formula needs and nothing else.
  - No operation with a literal 0 or 1 that changes nothing: `-x`, not `wpfloat("0.0") - x` ([#1490](https://github.com/C2SM/icon4py/pull/1490#discussion_r4092709824)).
  - No argument that every caller fills with zeros: drop the argument and the term it feeds, rather than passing `0.0 * vn` ([#1491](https://github.com/C2SM/icon4py/pull/1491#discussion_r4145470908)).
  - Build a field from a literal (`0.0 * field`, `field * 0.0 + value`) only where GT4Py needs it, with a `TODO(owner)` and the GT4Py issue.
- G6. One field operator does one thing ([#1502](https://github.com/C2SM/icon4py/pull/1502#discussion_r4165874347)). A solver returns only its own term, and the caller operates on it ([#1491](https://github.com/C2SM/icon4py/pull/1491#discussion_r4130140021)). No duplicated computation (DRY, [#1502](https://github.com/C2SM/icon4py/pull/1502#discussion_r4166239886)). Name repeated terms ([#1490](https://github.com/C2SM/icon4py/pull/1490#discussion_r4090875534)).
- G7. No call reads and writes the same field, add a `new_*` output ([#1502](https://github.com/C2SM/icon4py/pull/1502#discussion_r4166351017)).
- G8. No allocation in the time step, no mutable fields in `constant_args` ([#1359](https://github.com/C2SM/icon4py/pull/1359#discussion_r3880454343), [#1359](https://github.com/C2SM/icon4py/pull/1359#discussion_r3880383676)). The component owns its intermediate buffers ([#1503](https://github.com/C2SM/icon4py/pull/1503), `a0d48f332`). Keyword arguments in every program call.
- G9. Don't introduce a new pattern for a one-off ([#1359](https://github.com/C2SM/icon4py/pull/1359#discussion_r3880546252)).
- G10. Domain bounds and `concat_where` split points are compile-time values, passed through `setup_program` (`horizontal_sizes`, `vertical_sizes`, `constant_args`) ([#1588](https://github.com/C2SM/icon4py/pull/1588#discussion_r4914614304)).

### Configuration (K)

- K1. No defaults for runtime objects, "especially not this kind which silently makes you run single rank" ([#1359](https://github.com/C2SM/icon4py/pull/1359#discussion_r3864200413)).
- K2. No option or code without a use case (YAGNI, see [Software design](#software-design)) ([#1359](https://github.com/C2SM/icon4py/pull/1359#discussion_r3880622582)). Unported namelist branches are rejected, and added back when needed ([#1490](https://github.com/C2SM/icon4py/pull/1490#discussion_r4095899788)).
- K3. Validation in `__post_init__` ([#1457](https://github.com/C2SM/icon4py/pull/1457#discussion_r3931326861)). Overrides merged into the parsed values, not passed alongside ([#1457](https://github.com/C2SM/icon4py/pull/1457#discussion_r3989511849)).
- K4. A sub-component takes the values it needs, not the whole config ([#1475](https://github.com/C2SM/icon4py/pull/1475#discussion_r4079576290)).
- K5. The timestep is configuration, not a test fixture ([#1490](https://github.com/C2SM/icon4py/pull/1490#discussion_r4122518899)).

### Tests (T)

- T1. Every `StencilTest` has a numpy reference ([#1490](https://github.com/C2SM/icon4py/pull/1490#discussion_r4092773425)). No stencil tests of trivial operations ([#1475](https://github.com/C2SM/icon4py/pull/1475#discussion_r4025569760)).
- T2. No test that cannot fail ([#1457](https://github.com/C2SM/icon4py/pull/1457#discussion_r3933856619)). No smoke test the datatests cover ([#1503](https://github.com/C2SM/icon4py/pull/1503#discussion_r4180394822)). No duplicate tests across folders ([#1475](https://github.com/C2SM/icon4py/pull/1475#discussion_r4079489609)).
- T3. Don't change the setup to dodge a failure ([#1457](https://github.com/C2SM/icon4py/pull/1457#discussion_r3931309730)). `uses_concat_where` only where embedded fails ([#1457](https://github.com/C2SM/icon4py/pull/1457#discussion_r4003131655)).
- T4. Static fields are tested where they are defined ([#1457](https://github.com/C2SM/icon4py/pull/1457#discussion_r3933826457)).
- T5. Shared numpy helpers in `stencil_tests/utils.py` once a second module needs them. References used across packages in `testing/reference_funcs`.
- T6. Per-field measured tolerances ([`porting/references/testing.md`](.agents/skills/porting/references/testing.md)), the rule written above the table ([#1503](https://github.com/C2SM/icon4py/pull/1503#discussion_r4231677959)), no shared module-wide rtol ([#1490](https://github.com/C2SM/icon4py/pull/1490#discussion_r4122466191)). No default arguments passed explicitly ([#1503](https://github.com/C2SM/icon4py/pull/1503#discussion_r4231066608)). Asserting helpers are named `assert_*` ([#1503](https://github.com/C2SM/icon4py/pull/1503#discussion_r4164142434)).
- T7. One test file per implementation file, with matching names ([#1359](https://github.com/C2SM/icon4py/pull/1359#discussion_r3880564431), [#1490](https://github.com/C2SM/icon4py/pull/1490#discussion_r4122480155)). Datatests are parametrized over the serialized dates ([#1490](https://github.com/C2SM/icon4py/pull/1490#discussion_r4122435213)). One savepoint class per ICON savepoint ([#1491](https://github.com/C2SM/icon4py/pull/1491#discussion_r4143744438)). The MPI test compares on the owner mask ([#1503](https://github.com/C2SM/icon4py/pull/1503#discussion_r4180358727)).
- T8. Check what a serialized field holds ([#1457](https://github.com/C2SM/icon4py/pull/1457#discussion_r3940347969)), using `scripts/python/inspect_savepoints.py` when useful.

<!--

## Further 

TODO: add test conventions:
TODO:    - to name test functions
TODO:    - to use pytest features (fixtures, markers, etc.)
TODO:    - to generate mock objects and data for tests (e.g. pytest-factoryboy, pytest-cases)
TODO:    - to use pytest plugins

-->

<!-- Reference links -->

[doctest]: https://docs.python.org/3/library/doctest.html
[google-style-guide]: https://google.github.io/styleguide/pyguide.html
[mypy-error-codes]: https://mypy.readthedocs.io/en/stable/error_code_list.html
[pylint]: https://pylint.pycqa.org/
[ruff-formatter]: https://docs.astral.sh/ruff/formatter/
[ruff-linter]: https://docs.astral.sh/ruff/linter/
[ruff-rules]: https://docs.astral.sh/ruff/rules/
[sphinx]: https://www.sphinx-doc.org
[sphinx-autodoc]: https://www.sphinx-doc.org/en/master/usage/extensions/autodoc.html
[sphinx-napoleon]: https://sphinxcontrib-napoleon.readthedocs.io/en/latest/index.html#
[sphinx-rest]: https://www.sphinx-doc.org/en/master/usage/restructuredtext/basics.html
