# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""Every tracer has its own boundary tendency and flux leaves."""

import types

import pytest

from icon4py.model.atmosphere.tracer_advection import tracer_advection
from icon4py.model.common.decomposition import definitions as decomposition

from . import simple_advection


@pytest.mark.parametrize("even_timestep", [True, False])
def test_fluxes_go_to_own_leaves(even_timestep: bool) -> None:
    calls: list[str] = []
    horizontal = simple_advection.Recorder("h", calls)
    vertical = simple_advection.Recorder("v", calls)
    grid, advection = simple_advection.simple_godunov(horizontal, vertical)
    tracers = ("qv", "qc")
    # qc has no flux leaves: it gets an internal buffer
    output = simple_advection.advection_output(grid, tracers=tracers, fluxes=("qv",))
    advection.run(
        simple_advection.advection_input(grid, even_timestep=even_timestep, tracers=tracers),
        output,
    )

    assert len(horizontal.kwargs) == len(vertical.kwargs) == 2
    qv_h, qc_h = (kwargs["p_mflx_tracer_h"] for kwargs in horizontal.kwargs)
    qv_v, qc_v = (kwargs["p_mflx_tracer_v"] for kwargs in vertical.kwargs)
    assert qv_h is output.hfl_qv
    assert qv_v is output.vfl_qv
    assert qc_h is not None and qc_h is not output.hfl_qv
    assert qc_v is not None and qc_v is not output.vfl_qv
    assert output.hfl_qc is None
    assert output.vfl_qc is None


def test_flux_leaves_of_every_tracer() -> None:
    calls: list[str] = []
    horizontal = simple_advection.Recorder("h", calls)
    vertical = simple_advection.Recorder("v", calls)
    grid, advection = simple_advection.simple_godunov(horizontal, vertical)
    tracers = ("qv", "qc")
    output = simple_advection.advection_output(grid, tracers=tracers)
    advection.run(
        simple_advection.advection_input(grid, even_timestep=True, tracers=tracers), output
    )

    assert [kwargs["p_mflx_tracer_h"] for kwargs in horizontal.kwargs] == [
        output.hfl_qv,
        output.hfl_qc,
    ]
    assert [kwargs["p_mflx_tracer_v"] for kwargs in vertical.kwargs] == [
        output.vfl_qv,
        output.vfl_qc,
    ]


class _RecordingAdvection(tracer_advection.Advection):
    def __init__(self, *, limited_area: bool) -> None:
        self._grid = types.SimpleNamespace(limited_area=limited_area)  # type: ignore[assignment]  # stub
        self._exchange = decomposition.SingleNodeExchange()
        self.advected: list[dict] = []
        self.tendencies: list[dict] = []
        self._compute_tendency = lambda **kwargs: self.tendencies.append(kwargs)

    def _advect(
        self,
        input,
        *,
        p_tracer_now,
        p_tracer_new,
        p_grf_tend_tracer,
        p_mflx_tracer_h,
        p_mflx_tracer_v,
    ):  # type: ignore[no-untyped-def]
        self.advected.append({"grf": p_grf_tend_tracer, "now": p_tracer_now, "new": p_tracer_new})


def test_missing_grf_tend_on_limited_area_raises() -> None:
    grid, _ = simple_advection.simple_godunov(
        simple_advection.Recorder("h", []), simple_advection.Recorder("v", [])
    )
    tracers = ("qv", "qc")
    advection = _RecordingAdvection(limited_area=True)
    input = simple_advection.advection_input(
        grid, even_timestep=True, tracers=tracers, grf_tend=("qv",)
    )
    output = simple_advection.advection_output(grid, tracers=tracers)

    with pytest.raises(ValueError, match="grf_tend_qc"):
        advection.run(input, output)
    assert advection.advected == []


def test_each_tracer_uses_its_own_grf_tend() -> None:
    grid, _ = simple_advection.simple_godunov(
        simple_advection.Recorder("h", []), simple_advection.Recorder("v", [])
    )
    advection = _RecordingAdvection(limited_area=True)
    input = simple_advection.advection_input(grid, even_timestep=True, tracers=("qv", "qc"))
    advection.run(input, simple_advection.advection_output(grid, tracers=("qv", "qc")))

    assert input.grf_tend_qv is not input.grf_tend_qc
    qv_grf, qc_grf = (call["grf"] for call in advection.advected)
    assert qv_grf is input.grf_tend_qv
    assert qc_grf is input.grf_tend_qc


def test_grf_tend_is_optional_without_limited_area() -> None:
    grid, _ = simple_advection.simple_godunov(
        simple_advection.Recorder("h", []), simple_advection.Recorder("v", [])
    )
    advection = _RecordingAdvection(limited_area=False)
    advection.run(
        simple_advection.advection_input(grid, even_timestep=True, grf_tend=()),
        simple_advection.advection_output(grid),
    )
    assert [call["grf"] for call in advection.advected] == [None]


def test_ddt_without_qv_raises() -> None:
    grid, _ = simple_advection.simple_godunov(
        simple_advection.Recorder("h", []), simple_advection.Recorder("v", [])
    )
    advection = _RecordingAdvection(limited_area=False)
    input = simple_advection.advection_input(grid, even_timestep=True, tracers=("qc",))
    output = simple_advection.advection_output(grid, tracers=("qc",), ddt_qv_adv=True)

    with pytest.raises(ValueError, match="ddt_qv_adv"):
        advection.run(input, output)
    assert advection.advected == []


def test_ddt_qv_adv_is_computed_from_qv_only() -> None:
    grid, _ = simple_advection.simple_godunov(
        simple_advection.Recorder("h", []), simple_advection.Recorder("v", [])
    )
    tracers = ("qv", "qc")
    input = simple_advection.advection_input(grid, even_timestep=True, tracers=tracers)

    # not requested: no tendency
    advection = _RecordingAdvection(limited_area=False)
    advection.run(input, simple_advection.advection_output(grid, tracers=tracers))
    assert advection.tendencies == []

    # requested: one call, with qv's fields
    advection = _RecordingAdvection(limited_area=False)
    output = simple_advection.advection_output(grid, tracers=tracers, ddt_qv_adv=True)
    advection.run(input, output)
    (call,) = advection.tendencies
    assert call["p_tracer_now"] is input.qv
    assert call["p_tracer_new"] is output.qv
    assert call["opt_ddt_tracer_adv"] is output.ddt_qv_adv
