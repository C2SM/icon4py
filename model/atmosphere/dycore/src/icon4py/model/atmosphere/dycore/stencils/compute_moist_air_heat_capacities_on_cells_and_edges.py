import gt4py.next as gtx
from gt4py.next import astype

from icon4py.model.common import dimension as dims, field_type_aliases as fa
from icon4py.model.common.interpolation.stencils.interpolate_cell_field_to_edge import (
    _interpolate_cell_field_to_edge,
)
from icon4py.model.common.interpolation.stencils.interpolate_cell_field_to_half_levels import (
    _interpolate_cell_field_to_half_levels_with_constant_extrapolation_wp,
)
from icon4py.model.common.physics.thermodynamics.compute_energy import (
    _compute_moist_air_specific_heat_capacities,
)
from icon4py.model.common.type_alias import vpfloat, wpfloat


@gtx.field_operator
def _interpolate_heat_capacity_to_half_levels(
    heat_capacity: fa.CellKField[wpfloat],
    wgtfac_c: fa.CellKHalfField[vpfloat],
    nlev: gtx.int32,
) -> fa.CellKHalfField[wpfloat]:
    return _interpolate_cell_field_to_half_levels_with_constant_extrapolation_wp(
        interpolant=heat_capacity, wgtfac_c=astype(wgtfac_c, wpfloat), nlev=nlev
    )


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def compute_moist_air_heat_capacities_on_cells_and_edges(
    qv: fa.CellKField[wpfloat],
    qc: fa.CellKField[wpfloat],
    qi: fa.CellKField[wpfloat],
    qr: fa.CellKField[wpfloat],
    qs: fa.CellKField[wpfloat],
    qg: fa.CellKField[wpfloat],
    wgtfac_c: fa.CellKHalfField[vpfloat],
    c_lin_e: gtx.Field[gtx.Dims[dims.EdgeDim, dims.E2CDim], wpfloat],
    isochoric_heat_capacity_at_cells_on_model_levels: fa.CellKField[wpfloat],
    isobaric_heat_capacity_at_cells_on_model_levels: fa.CellKField[wpfloat],
    isobaric_heat_capacity_at_cells_on_half_levels: fa.CellKHalfField[wpfloat],
    isobaric_heat_capacity_at_edges_on_model_levels: fa.EdgeKField[wpfloat],
    start_cell: gtx.int32,
    end_cell: gtx.int32,
    start_edge: gtx.int32,
    end_edge: gtx.int32,
    vertical_start: gtx.int32,
    vertical_end: gtx.int32,
) -> None:
    """
    Compute the moist-air specific heat capacities used by the dynamical core.

    The heat capacities at constant volume (cv) and constant pressure (cp) are computed from
    the water species at cells on model levels. cp is then interpolated linearly to half
    levels (constant extrapolation at model top and surface) and, with c_lin_e, to edges.

    Args:
        - qv, qc, qi, qr, qs, qg: specific mass of water vapor, cloud water, cloud ice, rain,
          snow and graupel at cells on model levels [kg kg-1]
        - wgtfac_c: weighting factor for interpolation from full to half levels
        - c_lin_e: interpolation coefficients from cells to edges
        - isochoric_heat_capacity_at_cells_on_model_levels: cv at cells [J kg-1 K-1]
        - isobaric_heat_capacity_at_cells_on_model_levels: cp at cells [J kg-1 K-1]
        - isobaric_heat_capacity_at_cells_on_half_levels: cp at cells on half levels [J kg-1 K-1]
        - isobaric_heat_capacity_at_edges_on_model_levels: cp at edges [J kg-1 K-1]
        - vertical_start, vertical_end: full-level range; the half-level range is
          vertical_start..vertical_end + 1
    """
    _compute_moist_air_specific_heat_capacities(
        qv=qv,
        qc=qc,
        qi=qi,
        qr=qr,
        qs=qs,
        qg=qg,
        out=(
            isochoric_heat_capacity_at_cells_on_model_levels,
            isobaric_heat_capacity_at_cells_on_model_levels,
        ),
        domain={
            dims.CellDim: (start_cell, end_cell),
            dims.KDim: (vertical_start, vertical_end),
        },
    )
    _interpolate_heat_capacity_to_half_levels(
        heat_capacity=isobaric_heat_capacity_at_cells_on_model_levels,
        wgtfac_c=wgtfac_c,
        nlev=vertical_end,
        out=isobaric_heat_capacity_at_cells_on_half_levels,
        domain={
            dims.CellDim: (start_cell, end_cell),
            dims.KHalfDim: (vertical_start, vertical_end + 1),
        },
    )
    _interpolate_cell_field_to_edge(
        in_field=isobaric_heat_capacity_at_cells_on_model_levels,
        coeff=c_lin_e,
        out=isobaric_heat_capacity_at_edges_on_model_levels,
        domain={
            dims.EdgeDim: (start_edge, end_edge),
            dims.KDim: (vertical_start, vertical_end),
        },
    )
