# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import hashlib
import os
import sys
from collections.abc import Buffer
from typing import Any, NewType

import gt4py.next.typing as gtx_typing
import numpy as np
import numpy.testing as np_testing
import numpy.typing as npt
import pytest
from gt4py.next import backend as gtx_backend
from typing_extensions import TypeIs

from icon4py.model.common import model_backends, model_options
from icon4py.model.common.constants import DP_EPS, VP_EPS
from icon4py.model.common.type_alias import anyfloat, precision, vpfloat
from icon4py.model.testing import config


_EmbeddedBackend = NewType("_EmbeddedBackend", gtx_backend.Backend[Any])

wp_is_dp = precision == "double"

if wp_is_dp:

    def scale_tol(x: anyfloat) -> anyfloat:
        """identity for double-precision"""
        return x
else:
    _scale_const = np.log2(VP_EPS) / np.log2(DP_EPS)

    def scale_tol(x: anyfloat) -> anyfloat:
        """scale relative factors according to the reduced range

        Maps 1->1, \\epsilon_d->\\epsilon_s"""
        return np.exp(_scale_const * np.log(x))


# standard tolerance for dallclose
STD_RTOL = scale_tol(5e3) * VP_EPS  # for double ≈ 1.11e-12


def _max_diffs(actual: np.ndarray, desired: np.ndarray) -> tuple[float, float]:
    """
    Max absolute and max relative difference, for choosing 'atol' and 'rtol'.

    The relative difference is 'abs(actual - desired) / abs(desired)', matching
    the 'rtol' term of 'numpy.allclose'. It is 'inf' where 'desired' is zero and
    'actual' is not, since no 'rtol' can cover that case, only 'atol'.
    """
    if actual.size == 0 or desired.size == 0:
        return 0.0, 0.0
    abs_diff = np.abs(actual.astype(np.float64) - desired.astype(np.float64))
    denominator = np.abs(desired.astype(np.float64))
    rel_diff = np.divide(
        abs_diff,
        denominator,
        out=np.full(abs_diff.shape, np.inf),
        where=denominator != 0.0,
    )
    rel_diff[abs_diff == 0.0] = 0.0
    return float(np.max(abs_diff)), float(np.max(rel_diff))


def get_mpi_comparison_tolerance(
    backend: model_backends.BackendLike,
    *,
    atol: float,
    rtol: float,
) -> tuple[float, float]:
    """Return (atol, rtol) for single-rank vs multi-rank field comparisons.

    When ``ICON4PY_TEST_EXPECT_MPI_REPRODUCIBLE`` is set and the backend is a
    reproducible ``gtfn`` or ``dace`` backend (CPU or GPU), tolerances are
    overridden to zero for bitwise-exact comparison. Otherwise the
    caller-supplied tolerances are returned unchanged.
    """
    if os.environ.get("ICON4PY_TEST_EXPECT_MPI_REPRODUCIBLE") == "1" and (
        is_gtfn_backend(backend) or is_dace(backend)
    ):
        return 0.0, 0.0
    return atol, rtol


def dallclose(
    a: npt.ArrayLike,
    b: npt.ArrayLike,
    *,
    rtol: vpfloat = STD_RTOL,  # for double ≈ 1.11e-12
    atol: vpfloat = 0.0,
    equal_nan: bool = False,
) -> bool:
    """
    'numpy.allclose', but with double precision default tolerances.
    """
    return np.allclose(a, b, rtol=rtol, atol=atol, equal_nan=equal_nan)


def assert_dallclose(
    actual: npt.ArrayLike,
    desired: npt.ArrayLike,
    *,
    rtol: vpfloat = STD_RTOL,  # for double ≈ 1.11e-12
    atol: vpfloat = 0.0,
    equal_nan: bool = False,
    err_msg: str = "",
    verbose: bool = True,
) -> None:
    """
    'numpy.testing.assert_allclose', but with double precision default tolerances.
    """
    actual_arr = np.asarray(actual)
    desired_arr = np.asarray(desired)
    if config.DALLCLOSE_PRINT_INSTEAD_OF_FAIL:
        # Non-blocking version: prints max diffs instead of raising errors.
        # Prints red if delta > 0, green otherwise.
        # Goes to stderr: pytest-xdist discards worker stdout when capturing is
        # off ('-s'), which is how the nox sessions run pytest.
        max_abs_diff, max_rel_diff = _max_diffs(actual_arr, desired_arr)
        color = "\033[1;31m" if max_abs_diff > 0 else "\033[32m"
        # Prefix with the test id: under pytest-xdist these prints interleave
        # with the terminal reporter, so they cannot be attributed to a test
        # from their position in the output alone.
        test_id = os.environ.get("PYTEST_CURRENT_TEST", "").partition(" (")[0]
        print(
            f"{color}{test_id} {err_msg} max abs diff {max_abs_diff} max rel diff {max_rel_diff}\033[0m",
            file=sys.stderr,
        )
    else:
        np_testing.assert_allclose(
            actual_arr,
            desired_arr,
            rtol=rtol,
            atol=atol,
            equal_nan=equal_nan,
            err_msg=err_msg,
            verbose=verbose,
        )


def is_sorted(array: np.ndarray) -> bool:
    return bool((array[:-1] <= array[1:]).all())


def fingerprint_buffer(buffer: Buffer, *, digest_length: int = 8) -> str:
    return hashlib.md5(np.asarray(buffer, order="C")).hexdigest()[-digest_length:]


def get_fixture_value(name: str, item: pytest.Item) -> Any:
    if name in item.fixturenames:  # type: ignore[attr-defined]
        # Get the fixture value using the item's fixture manager
        return item._request.getfixturevalue(name)  # type: ignore[attr-defined]

    return None


def get_backend_fixture_value(item: pytest.Item) -> gtx_typing.Backend | None:
    """The generic backend of the item's `backend` (or `backend_like`) fixture."""
    backend = get_fixture_value("backend", item)
    if backend is None:
        backend = get_fixture_value("backend_like", item)
    return _as_backend(backend)


def _as_backend(backend: model_backends.BackendLike) -> gtx_typing.Backend | None:
    """The generic concrete backend of a 'BackendLike', to check its kind by name."""
    if backend is None or isinstance(backend, gtx_backend.Backend):
        return backend
    return model_options.customize_backend(None, backend)


def is_embedded(backend: model_backends.BackendLike) -> TypeIs[_EmbeddedBackend | None]:
    return backend is None or (
        isinstance(backend, gtx_backend.Backend) and backend.executor is None
    )


def is_roundtrip(backend: model_backends.BackendLike) -> bool:
    concrete = _as_backend(backend)
    return concrete.name == "roundtrip" if concrete else False


def is_python(backend: model_backends.BackendLike) -> bool:
    # want to exclude python backends:
    #   - cannot run on embedded: because of slicing
    #   - roundtrip is very slow on large grid
    return is_embedded(backend) or is_roundtrip(backend)


def is_dace(backend: model_backends.BackendLike) -> bool:
    concrete = _as_backend(backend)
    return concrete.name.startswith("run_dace_") if concrete else False


def is_gtfn_backend(backend: model_backends.BackendLike) -> bool:
    concrete = _as_backend(backend)
    return "gtfn" in concrete.name if concrete else False


def backend_name(backend: model_backends.BackendLike) -> str:
    """The name of the generic backend of a 'BackendLike', or 'embedded'."""
    concrete = _as_backend(backend)
    return "embedded" if is_embedded(concrete) else concrete.name
