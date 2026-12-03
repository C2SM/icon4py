# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""What the physics driver offers its processes each step."""

from icon4py.model.common import field, quantities as qty, state, time


class PhysicsState(state.State):
    """
    The state the physics processes read and advance in one step (ICON's dyn2phy).

    Every field leaf is a view onto the physics driver's output, no copies, except `rho` and
    `air_mass`, which only its input has. `step_start` is derived from the input: the end of
    the step being integrated less its length.

    The coupling is sequential, as in ICON AES: after each process the driver adds its
    tendencies to the temperature, u, v, w and the tracers in place, so the next process reads
    the advanced values. The virtual temperature and the pressure stay at step start. Each
    process collects its component's input from here and from the other processes' outputs;
    its time control reads `step_start`.
    """

    vn: field.Field[qty.VnOnEdgeK]
    w: field.Field[qty.WOnCellKHalf]
    exner: field.Field[qty.ExnerOnCellK]
    theta_v: field.Field[qty.ThetaVOnCellK]
    rho: field.Field[qty.RhoOnCellK]
    qv: field.Field[qty.QvOnCellK]
    qc: field.Field[qty.QcOnCellK]
    qi: field.Field[qty.QiOnCellK]
    qr: field.Field[qty.QrOnCellK]
    qs: field.Field[qty.QsOnCellK]
    qg: field.Field[qty.QgOnCellK]
    temperature: field.Field[qty.TemperatureOnCellK]
    virtual_temperature: field.Field[qty.VirtualTemperatureOnCellK]
    pressure: field.Field[qty.PressureOnCellK]
    pressure_ifc: field.Field[qty.PressureOnCellKHalf]
    u: field.Field[qty.UOnCellK]
    v: field.Field[qty.VOnCellK]
    air_mass: field.Field[qty.AirMassOnCellK] | None = None
    step_start: time.AbsoluteTime
