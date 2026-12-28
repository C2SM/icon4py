# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
import functools
import logging
from collections.abc import Sequence
from typing import Any, Literal

import gt4py.next as gtx
import gt4py.next.typing as gtx_typing
import serialbox

import icon4py.model.common.decomposition.definitions as decomposition
import icon4py.model.common.field_type_aliases as fa
import icon4py.model.common.grid.states as grid_states
from icon4py.model.common import dimension as dims, field, quantities as qty, quantity, states
from icon4py.model.common.grid import base, horizontal as h_grid, icon, utils as grid_utils
from icon4py.model.common.old_states.data import QC, QG, QI, QR, QS, QV
from icon4py.model.common.type_alias import vpfloat, wpfloat
from icon4py.model.common.utils import data_allocation as data_alloc, field_utils


log = logging.getLogger(__name__)

type TimeIndex = Literal[0, 1]
type FourIndex = Literal[0, 1, 2, 3]
type TwoIndex = Literal[0, 1]


type TracerIndex = Literal[QV, QC, QI, QR, QS, QG]


class IconSavepoint:
    def __init__(
        self,
        sp: serialbox.Savepoint,
        ser: serialbox.Serializer,
        size: dict,
        allocator: gtx_typing.Allocator | None,
    ):
        self.savepoint = sp
        self.serializer = ser
        self.sizes = size
        self.log = logging.getLogger(__name__)
        self.allocator = allocator
        self.xp = data_alloc.import_array_ns(self.allocator)

    def optionally_registered(
        *dims, dtype=wpfloat, quantity: type[quantity.Quantity] | None = None
    ):
        if quantity is not None:
            dims = quantity.dims

        def decorator(func):
            @functools.wraps(func)
            def wrapper(self, *args, **kwargs):
                try:
                    name = func.__name__
                    return func(self, *args, **kwargs)
                except serialbox.SerialboxError:
                    log.warning(
                        f"{name}: field not registered in savepoint {self.savepoint.metainfo}"
                    )
                    if dims:
                        # We allocate a dummy field with size 1 in each dimension
                        # as a workaround for the lack of support for optional fields in gt4py.
                        shp = (1,) * len(dims)
                        dummy = gtx.as_field(
                            dims, self.xp.zeros(shp, dtype=dtype), allocator=self.allocator
                        )
                        return dummy if quantity is None else field.Field(quantity, dummy)
                    else:
                        return None

            return wrapper

        return decorator

    def log_meta_info(self):
        self.log.info(self.savepoint.metainfo)

    def _get_field(
        self,
        name,
        *dimensions,
        dtype=wpfloat,
        slice_: int | slice | tuple[int | slice, ...] | None = None,
        transpose: None | Sequence[int] = None,
    ):
        # Note: slice is applied before transpose!
        buffer = self.xp.squeeze(self.serializer.read(name, self.savepoint).astype(dtype))
        if slice_ is not None:
            buffer = buffer[slice_]
        if transpose is not None:
            buffer = self.xp.transpose(buffer, axes=transpose)
        buffer = self._reduce_to_dim_size(buffer, dimensions)

        self.log.debug(f"{name} {buffer.shape}")
        return gtx.as_field(dimensions, buffer, allocator=self.allocator)

    def _get_field_component(
        self, name: str, level: int, dims: tuple[gtx.Dimension, gtx], dtype=wpfloat
    ):
        buffer = self.serializer.read(name, self.savepoint).astype(dtype)
        buffer = self.xp.squeeze(buffer)[:, :, level]
        buffer = self._reduce_to_dim_size(buffer, dims)
        self.log.debug(f"{name} {buffer.shape}")
        return gtx.as_field(dims, buffer, allocator=self.allocator)

    def _get_typed_field[Q: quantity.Quantity](
        self, name: str, quantity: type[Q], **kwargs: Any
    ) -> field.Field[Q]:
        return field.Field(quantity, self._get_field(name, *quantity.dims, **kwargs))

    def _get_typed_field_component[Q: quantity.Quantity](
        self, name: str, level: int, quantity: type[Q], dtype=wpfloat
    ) -> field.Field[Q]:
        return field.Field(
            quantity, self._get_field_component(name, level, quantity.dims, dtype=dtype)
        )

    def _reduce_to_dim_size(self, buffer, dimensions):
        buffer_size = (
            self.sizes[d] if d.kind is gtx.DimensionKind.HORIZONTAL else s
            for s, d in zip(buffer.shape, dimensions, strict=False)
        )
        return buffer[tuple(map(slice, buffer_size))]

    def _get_field_from_ndarray(self, ar, *dimensions, dtype=wpfloat):
        ar = self._reduce_to_dim_size(ar, dimensions)
        return gtx.as_field(dimensions, ar, allocator=self.allocator, dtype=dtype)

    def get_metadata(self, *names):
        metadata = self.savepoint.metainfo.to_dict()
        return {n: metadata[n] for n in names if n in metadata}

    def dtime(self, dtype=wpfloat):
        metadata = self.savepoint.metainfo.to_dict()
        try:
            return dtype(metadata["dtime"])
        except KeyError as e:
            raise RuntimeError(
                "Invalid call to dtime() for a static savepoint. No time information in metadata."
            ) from e

    def _read_int32_shift1(self, name: str):
        """
        Read a start indices field.

        use for start indices: the shift accounts for the zero based python
        values are converted to gtx.int32
        """
        return self._read_int32(name, offset=1)

    def _read_int32(self, name: str, offset=0):
        """
        Read an end indices field.

        use this for end indices: because FORTRAN slices  are inclusive [from:to] _and_ one based
        this accounts for being exclusive python exclusive bounds: [from:to)
        field values are convert to gtx.int32
        """
        return self._read(name, offset, dtype=gtx.int32)

    def _read_bool(self, name: str):
        return self._read(name, offset=0, dtype=bool)

    def _read(self, name: str, offset=0, dtype=int):
        return self.xp.asarray(
            self.xp.squeeze(self.serializer.read(name, self.savepoint) - offset).astype(dtype)
        )


class IconGridSavepoint(IconSavepoint):
    def __init__(
        self,
        *,
        sp: serialbox.Savepoint,
        ser: serialbox.Serializer,
        grid_id: str,
        size: dict,
        grid_params: icon.GridParams,
        allocator: gtx_typing.Allocator | None,
    ):
        super().__init__(sp, ser, size, allocator)
        self._grid_id = grid_id
        self.grid_params = grid_params

    def verts_vertex_lat(self):
        """vertex latituted"""
        return self._get_field("verts_vertex_lat", dims.VertexDim)

    def verts_vertex_lon(self):
        """vertex longitude"""
        return self._get_field("verts_vertex_lon", dims.VertexDim)

    def verts_vertex_cart_x(self):
        """vertex cartesian x coordinate"""
        return self._get_field("verts_vertex_cart_x", dims.VertexDim)

    def verts_vertex_cart_y(self):
        """vertex cartesian y coordinate"""
        return self._get_field("verts_vertex_cart_y", dims.VertexDim)

    def verts_vertex_cart_z(self):
        """vertex cartesian z coordinate"""
        return self._get_field("verts_vertex_cart_z", dims.VertexDim)

    def primal_normal_v1(self):
        return self._get_field("primal_normal_v1", dims.EdgeDim)

    def primal_normal_v2(self):
        return self._get_field("primal_normal_v2", dims.EdgeDim)

    def dual_normal_v1(self):
        return self._get_field("dual_normal_v1", dims.EdgeDim)

    def dual_normal_v2(self):
        return self._get_field("dual_normal_v2", dims.EdgeDim)

    def edges_center_lat(self):
        """edge center latitude"""
        return self._get_field("edges_center_lat", dims.EdgeDim)

    def edges_center_lon(self):
        """edge center longitude"""
        return self._get_field("edges_center_lon", dims.EdgeDim)

    def edges_center_cart_x(self):
        """edge center cartesian x coordinate"""
        return self._get_field("edges_center_cart_x", dims.EdgeDim)

    def edges_center_cart_y(self):
        """edge center cartesian y coordinate"""
        return self._get_field("edges_center_cart_y", dims.EdgeDim)

    def edges_center_cart_z(self):
        """edge center cartesian z coordinate"""
        return self._get_field("edges_center_cart_z", dims.EdgeDim)

    def edge_vert_length(self):
        """length of edge midpoint to vertex"""
        return self._get_field("edge_vert_length", dims.EdgeDim, dims.E2VDim)

    def vct_a(self):
        return self._get_field("vct_a", dims.KHalfDim, dtype=gtx.float64)

    def vct_b(self):
        return self._get_field("vct_b", dims.KHalfDim, dtype=gtx.float64)

    def tangent_orientation(self):
        return self._get_field("tangent_orientation", dims.EdgeDim)

    def edge_orientation(self):
        return self._get_field("cells_edge_orientation", dims.CellDim, dims.C2EDim)

    def vertex_edge_orientation(self):
        return self._get_field("v_edge_orientation", dims.VertexDim, dims.V2EDim)

    def vertex_dual_area(self):
        return self._get_field("v_dual_area", dims.VertexDim)

    def inverse_primal_edge_lengths(self):
        return self._get_field("inv_primal_edge_length", dims.EdgeDim)

    def primal_edge_length(self):
        return self._get_field("primal_edge_length", dims.EdgeDim)

    def primal_cart_normal_x(self):
        return self._get_field("primal_cart_normal_x", dims.EdgeDim)

    def primal_cart_normal_y(self):
        return self._get_field("primal_cart_normal_y", dims.EdgeDim)

    def primal_cart_normal_z(self):
        return self._get_field("primal_cart_normal_z", dims.EdgeDim)

    def dual_cart_normal_x(self):
        return self._get_field("dual_cart_normal_x", dims.EdgeDim)

    def dual_cart_normal_y(self):
        return self._get_field("dual_cart_normal_y", dims.EdgeDim)

    def dual_cart_normal_z(self):
        return self._get_field("dual_cart_normal_z", dims.EdgeDim)

    def inv_vert_vert_length(self):
        return self._get_field("inv_vert_vert_length", dims.EdgeDim)

    def primal_normal_vert_x(self):
        return self._get_field("primal_normal_vert_x", dims.EdgeDim, dims.E2C2VDim)

    def primal_normal_vert_y(self):
        return self._get_field("primal_normal_vert_y", dims.EdgeDim, dims.E2C2VDim)

    def dual_normal_vert_y(self):
        return self._get_field("dual_normal_vert_y", dims.EdgeDim, dims.E2C2VDim)

    def dual_normal_vert_x(self):
        return self._get_field("dual_normal_vert_x", dims.EdgeDim, dims.E2C2VDim)

    def primal_normal_cell_x(self):
        return self._get_field("primal_normal_cell_x", dims.EdgeDim, dims.E2CDim)

    def primal_normal_cell_y(self):
        return self._get_field("primal_normal_cell_y", dims.EdgeDim, dims.E2CDim)

    def dual_normal_cell_x(self):
        return self._get_field("dual_normal_cell_x", dims.EdgeDim, dims.E2CDim)

    def dual_normal_cell_y(self):
        return self._get_field("dual_normal_cell_y", dims.EdgeDim, dims.E2CDim)

    def cell_areas(self):
        return self._get_field("cell_areas", dims.CellDim)

    def lat(self, dim: gtx.Dimension):
        match dim:
            case dims.CellDim:
                return self.cell_center_lat()
            case dims.EdgeDim:
                return self.edges_center_lat()
            case dims.VertexDim:
                return self.verts_vertex_lat()
            case _:
                raise ValueError

    def lon(self, dim: gtx.Dimension):
        match dim:
            case dims.CellDim:
                return self.cell_center_lon()
            case dims.EdgeDim:
                return self.edges_center_lon()
            case dims.VertexDim:
                return self.verts_vertex_lon()
            case _:
                raise ValueError

    def coordinates(self):
        coords = {
            dims.CellDim: {"lat": self.cell_center_lat(), "lon": self.cell_center_lon()},
            dims.EdgeDim: {"lat": self.edges_center_lat(), "lon": self.edges_center_lon()},
            dims.VertexDim: {"lat": self.verts_vertex_lat(), "lon": self.verts_vertex_lon()},
        }

        if self.grid_params.geometry_type == icon.GeometryType.TORUS:
            coords[dims.CellDim]["x"] = self.cell_center_cart_x()
            coords[dims.CellDim]["y"] = self.cell_center_cart_y()
            coords[dims.CellDim]["z"] = self.cell_center_cart_z()
            coords[dims.EdgeDim]["x"] = self.edges_center_cart_x()
            coords[dims.EdgeDim]["y"] = self.edges_center_cart_y()
            coords[dims.EdgeDim]["z"] = self.edges_center_cart_z()
            coords[dims.VertexDim]["x"] = self.verts_vertex_cart_x()
            coords[dims.VertexDim]["y"] = self.verts_vertex_cart_y()
            coords[dims.VertexDim]["z"] = self.verts_vertex_cart_z()

        return coords

    def cell_center_lat(self):
        return self._get_field("cell_center_lat", dims.CellDim)

    def cell_center_lon(self):
        return self._get_field("cell_center_lon", dims.CellDim)

    def cell_center_cart_x(self):
        """cell center cartesian x coordinate"""
        return self._get_field("cell_center_cart_x", dims.CellDim)

    def cell_center_cart_y(self):
        """cell center cartesian y coordinate"""
        return self._get_field("cell_center_cart_y", dims.CellDim)

    def cell_center_cart_z(self):
        """cell center cartesian z coordinate"""
        return self._get_field("cell_center_cart_z", dims.CellDim)

    def edge_center_lat(self):
        return self._get_field("edges_center_lat", dims.EdgeDim)

    def edge_center_lon(self):
        return self._get_field("edges_center_lon", dims.EdgeDim)

    def mean_cell_area(self):
        return self.serializer.read("mean_cell_area", self.savepoint).astype(wpfloat)[0]

    def edge_areas(self):
        return self._get_field("edge_areas", dims.EdgeDim)

    def inv_dual_edge_length(self):
        return self._get_field("inv_dual_edge_length", dims.EdgeDim)

    def dual_edge_length(self):
        return self._get_field("dual_edge_length", dims.EdgeDim)

    def edge_cell_length(self):
        """length of edge midpoint to cell center"""
        return self._get_field("edge_cell_length", dims.EdgeDim, dims.E2CDim)

    def cells_start_index(self):
        start_idx = self._read_int32("c_start_index")
        return self.xp.where(start_idx == 0, start_idx, start_idx - 1)

    def cells_end_index(self):
        return self._read_int32("c_end_index")

    def vertex_start_index(self):
        start_idx = self._read_int32("v_start_index")
        return self.xp.where(start_idx == 0, start_idx, start_idx - 1)

    def vertex_end_index(self):
        return self._read_int32("v_end_index")

    def edge_start_index(self):
        start_idx = self._read_int32("e_start_index")
        return self.xp.where(start_idx == 0, start_idx, start_idx - 1)

    def edge_end_index(self):
        # don't need to subtract 1, because FORTRAN slices  are inclusive [from:to] so the being
        # one off accounts for being exclusive [from:to)
        return self._read_int32("e_end_index")

    def start_index(self) -> dict[gtx.Dimension, data_alloc.NDArray]:
        return {
            dims.CellDim: self.cells_start_index(),
            dims.EdgeDim: self.edge_start_index(),
            dims.VertexDim: self.vertex_start_index(),
        }

    def end_index(self) -> dict[gtx.Dimension, data_alloc.NDArray]:
        return {
            dims.CellDim: self.cells_end_index(),
            dims.EdgeDim: self.edge_end_index(),
            dims.VertexDim: self.vertex_end_index(),
        }

    def nflatlev(self):
        return self._read_int32_shift1("nflatlev").item()

    def nflat_gradp(self):
        return self._read_int32_shift1("nflat_gradp").item()

    def v_owner_mask(self):
        return self._get_field("v_owner_mask", dims.VertexDim, dtype=bool)

    def c_owner_mask(self):
        return self._get_field("c_owner_mask", dims.CellDim, dtype=bool)

    def e_owner_mask(self):
        return self._get_field("e_owner_mask", dims.EdgeDim, dtype=bool)

    def f_e(self):
        return self._get_field("f_e", dims.EdgeDim)

    def print_connectivity_info(self, name: str, ar: data_alloc.NDArray):
        self.log.debug(f" connectivity {name} {ar.shape}")

    def c2e(self):
        return self._get_connectivity_array("c2e", dims.CellDim)

    def _get_connectivity_array(self, name: str, target_dim: gtx.Dimension, reverse: bool = False):
        if reverse:
            connectivity = self.xp.transpose(self._read_int32(name, offset=1))[
                : self.sizes[target_dim], :
            ]
        else:
            connectivity = self._read_int32(name, offset=1)[: self.sizes[target_dim], :]
        self.log.debug(f" connectivity {name} : {connectivity.shape}")
        return connectivity

    def c2e2c(self):
        return self._get_connectivity_array("c2e2c", dims.CellDim)

    def e2c2e(self):
        return self._get_connectivity_array("e2c2e", dims.EdgeDim)

    def c2e2c2e(self):
        if self._c2e2c2e() is None:
            return self.xp.zeros((self.sizes[dims.CellDim], 9), dtype=gtx.int32)
        else:
            return self._c2e2c2e()

    @IconSavepoint.optionally_registered()
    def _c2e2c2e(self):
        return self._get_connectivity_array("c2e2c2e", dims.CellDim, reverse=True)

    def e2c(self):
        return self._get_connectivity_array("e2c", dims.EdgeDim)

    def e2v(self):
        # array "e2v" is actually e2c2v
        v_ = self._get_connectivity_array("e2v", dims.EdgeDim)[:, 0:2]
        self.log.debug(f"real e2v {v_.shape}")
        return v_

    def e2c2v(self):
        # array "e2v" is actually e2c2v, that is hexagon or pentagon
        return self._get_connectivity_array("e2v", dims.EdgeDim)

    def v2e(self):
        return self._get_connectivity_array("v2e", dims.VertexDim)

    def v2c(self):
        return self._get_connectivity_array("v2c", dims.VertexDim)

    def c2v(self):
        return self._get_connectivity_array("c2v", dims.CellDim)

    def nrdmax(self):
        return gtx.int32(self._read_int32_shift1("nrdmax").item())

    def refin_ctrl(self, dim: gtx.Dimension):
        field_name = "refin_ctl"
        return gtx.as_field(
            (dim,),
            self._read_field_for_dim(field_name, self._read_int32, dim)[: self.num(dim)],
            allocator=self.allocator,
        )

    def num(self, dim: gtx.Dimension):
        return self.sizes[dim]

    @staticmethod
    def _read_field_for_dim(field_name, read_func, dim: gtx.Dimension):
        match dim:
            case dims.CellDim:
                return read_func(f"c_{field_name}")
            case dims.EdgeDim:
                return read_func(f"e_{field_name}")
            case dims.VertexDim:
                return read_func(f"v_{field_name}")
            case _:
                raise NotImplementedError(
                    f"only {dims.CellDim, dims.EdgeDim, dims.VertexDim} are handled"
                )

    def owner_mask(self, dim: gtx.Dimension):
        return self.xp.squeeze(self._read_field_for_dim("owner_mask", self._read_bool, dim))

    def global_index(self, dim: gtx.Dimension):
        return self._read_field_for_dim("glb_index", self._read_int32_shift1, dim)

    def decomp_domain(self, dim):
        return self._read_field_for_dim("decomp_domain", self._read_int32, dim)

    def construct_decomposition_info(self) -> decomposition.DecompositionInfo:
        return (
            decomposition.DecompositionInfo()
            .set_dimension(*self._get_decomposition_fields(dims.CellDim))
            .set_dimension(*self._get_decomposition_fields(dims.EdgeDim))
            .set_dimension(*self._get_decomposition_fields(dims.VertexDim))
        )

    def _get_decomposition_fields(self, dim: gtx.Dimension):
        global_index = self.global_index(dim)
        mask = self.owner_mask(dim)[0 : self.num(dim)]
        halo_levels = self.decomp_domain(dim)[0 : self.num(dim)]
        return dim, global_index, mask, halo_levels

    def construct_icon_grid(
        self,
        allocator: gtx_typing.Allocator | None = None,
        keep_skip_values: bool = True,
        with_repeated_index: bool = True,
    ) -> icon.IconGrid:
        config = base.GridConfig(
            horizontal_config=base.HorizontalGridSize(
                num_vertices=self.num(dims.VertexDim),
                num_cells=self.num(dims.CellDim),
                num_edges=self.num(dims.EdgeDim),
            ),
            vertical_size=self.num(dims.KDim),
            limited_area=self.get_metadata("limited_area").get("limited_area"),
            distributed=self.construct_decomposition_info().is_distributed(),
            keep_skip_values=keep_skip_values,
        )

        if with_repeated_index:

            def potentially_revert_icon_index_transformation(ar):
                return ar
        else:
            potentially_revert_icon_index_transformation = (
                grid_utils.revert_repeated_index_to_invalid
            )

        c2e2c = self.c2e2c()
        e2c2e = potentially_revert_icon_index_transformation(self.e2c2e())
        c2e2c0 = self.xp.column_stack((self.xp.asarray(range(c2e2c.shape[0])), c2e2c))
        e2c2e0 = self.xp.column_stack((self.xp.asarray(range(e2c2e.shape[0])), e2c2e))

        constructor = functools.partial(
            h_grid.get_start_end_idx_from_icon_arrays,
            start_indices=self.start_index(),
            end_indices=self.end_index(),
        )
        c2e2c2e = potentially_revert_icon_index_transformation(self.c2e2c2e())
        v2e = potentially_revert_icon_index_transformation(self.v2e())

        start_index, end_index = icon.get_start_and_end_index(constructor)
        neighbor_tables = {
            dims.C2E: self.c2e(),
            dims.E2C: self.e2c(),
            dims.C2E2C: c2e2c,
            dims.C2E2CO: c2e2c0,
            dims.C2E2C2E: c2e2c2e,
            dims.E2C2E: e2c2e,
            dims.E2C2EO: e2c2e0,
            dims.E2V: self.e2v(),
            dims.V2E: v2e,
            dims.V2C: self.v2c(),
            dims.E2C2V: self.e2c2v(),
            dims.C2V: self.c2v(),
        }

        return icon.icon_grid(
            id_=self._grid_id,
            allocator=allocator,
            config=config,
            neighbor_tables=neighbor_tables,
            grid_params=self.grid_params,
            start_index=start_index,
            end_index=end_index,
            refinement_control={
                dims.CellDim: self.refin_ctrl(dims.CellDim),
                dims.EdgeDim: self.refin_ctrl(dims.EdgeDim),
                dims.VertexDim: self.refin_ctrl(dims.VertexDim),
            },
        )

    def construct_edge_geometry(self) -> grid_states.EdgeParams:
        return grid_states.EdgeParams(
            tangent_orientation=self.tangent_orientation(),
            inverse_primal_edge_lengths=self.inverse_primal_edge_lengths(),
            inverse_dual_edge_lengths=self.inv_dual_edge_length(),
            inverse_vertex_vertex_lengths=self.inv_vert_vert_length(),
            primal_normal_vert=(
                self.primal_normal_vert_x(),
                self.primal_normal_vert_y(),
            ),
            dual_normal_vert=(
                self.dual_normal_vert_x(),
                self.dual_normal_vert_y(),
            ),
            primal_normal_cell=(
                self.primal_normal_cell_x(),
                self.primal_normal_cell_y(),
            ),
            dual_normal_cell=(
                self.dual_normal_cell_x(),
                self.dual_normal_cell_y(),
            ),
            edge_areas=self.edge_areas(),
            coriolis_frequency=self.f_e(),
            edge_center=(
                self.edge_center_lat(),
                self.edge_center_lon(),
            ),
            primal_normal=(
                self.primal_normal_v1(),
                self.primal_normal_v2(),
            ),
            edge_cell_distances=self.edge_cell_length(),
        )

    def construct_cell_geometry(self) -> grid_states.CellParams:
        return grid_states.CellParams(
            cell_center_lat=self.cell_center_lat(),
            cell_center_lon=self.cell_center_lon(),
            area=self.cell_areas(),
            mean_cell_area=self.mean_cell_area(),
        )


class InterpolationSavepoint(IconSavepoint):
    def c_bln_avg(self):
        return self._get_field("c_bln_avg", dims.CellDim, dims.C2E2CODim)

    def c_intp(self):
        return self._get_field("c_intp", dims.VertexDim, dims.V2CDim)

    def c_lin_e(self):
        return self._get_field("c_lin_e", dims.EdgeDim, dims.E2CDim)

    def e_bln_c_s(self):
        return self._get_field("e_bln_c_s", dims.CellDim, dims.C2EDim)

    def e_flx_avg(self):
        return self._get_field("e_flx_avg", dims.EdgeDim, dims.E2C2EODim)

    def geofac_div(self):
        return self._get_field("geofac_div", dims.CellDim, dims.C2EDim)

    def geofac_grdiv(self):
        return self._get_field("geofac_grdiv", dims.EdgeDim, dims.E2C2EODim)

    def geofac_grg(self):
        grg = self.xp.squeeze(self.serializer.read("geofac_grg", self.savepoint).astype(wpfloat))
        num_cells = self.sizes[dims.CellDim]
        return gtx.as_field(
            (dims.CellDim, dims.C2E2CODim), grg[:num_cells, :, 0], allocator=self.allocator
        ), gtx.as_field(
            (dims.CellDim, dims.C2E2CODim), grg[:num_cells, :, 1], allocator=self.allocator
        )

    def geofac_n2s(self):
        return self._get_field("geofac_n2s", dims.CellDim, dims.C2E2CODim)

    def geofac_rot(self):
        return self._get_field("geofac_rot", dims.VertexDim, dims.V2EDim)

    def nudgecoeff_e(self):
        return self._get_field("nudgecoeff_e", dims.EdgeDim)

    def pos_on_tplane_e_x(self):
        return self._get_field(
            "pos_on_tplane_e_x", dims.EdgeDim, dims.E2CDim, slice_=(slice(None), slice(0, 2))
        )

    def pos_on_tplane_e_y(self):
        return self._get_field(
            "pos_on_tplane_e_y", dims.EdgeDim, dims.E2CDim, slice_=(slice(None), slice(0, 2))
        )

    def rbf_vec_coeff_e(self):
        return self._get_field("rbf_vec_coeff_e", dims.EdgeDim, dims.E2C2EDim, transpose=(1, 0))

    @IconSavepoint.optionally_registered()
    def rbf_vec_coeff_c1(self):
        return self._get_field("rbf_vec_coeff_c1", dims.CellDim, dims.C2E2C2EDim, transpose=(1, 0))

    @IconSavepoint.optionally_registered()
    def rbf_vec_coeff_c2(self):
        return self._get_field("rbf_vec_coeff_c2", dims.CellDim, dims.C2E2C2EDim, transpose=(1, 0))

    def rbf_vec_coeff_v1(self):
        return self._get_field(
            "rbf_vec_coeff_v",
            dims.VertexDim,
            dims.V2EDim,
            slice_=(slice(None), 0, slice(None)),
            transpose=(1, 0),
        )

    def rbf_vec_coeff_v2(self):
        return self._get_field(
            "rbf_vec_coeff_v",
            dims.VertexDim,
            dims.V2EDim,
            slice_=(slice(None), 1, slice(None)),
            transpose=(1, 0),
        )

    def rbf_vec_idx_v(self):
        return self._get_field("rbf_vec_idx_v", dims.VertexDim, dims.V2EDim)

    def lsq_pseudoinv_1(self):
        return self._get_field("lsq_pseudoinv_1", dims.CellDim, dims.C2E2CDim)

    def lsq_pseudoinv_2(self):
        return self._get_field("lsq_pseudoinv_2", dims.CellDim, dims.C2E2CDim)


class MetricSavepoint(IconSavepoint):
    def d2dexdz2_fac1_mc(self):
        return self._get_field("d2dexdz2_fac1_mc", dims.CellDim, dims.KDim, dtype=vpfloat)

    def d2dexdz2_fac2_mc(self):
        return self._get_field("d2dexdz2_fac2_mc", dims.CellDim, dims.KDim, dtype=vpfloat)

    def d_exner_dz_ref_ic(self):
        return self._get_field("d_exner_dz_ref_ic", dims.CellDim, dims.KHalfDim, dtype=vpfloat)

    def exner_exfac(self):
        return self._get_field("exner_exfac", dims.CellDim, dims.KDim, dtype=vpfloat)

    def exner_ref_mc(self):
        return self._get_field("exner_ref_mc", dims.CellDim, dims.KDim, dtype=vpfloat)

    def hmask_dd3d(self):
        return self._get_field("hmask_dd3d", dims.EdgeDim)

    def inv_ddqz_z_full(self):
        return self._get_field("inv_ddqz_z_full", dims.CellDim, dims.KDim, dtype=vpfloat)

    @IconSavepoint.optionally_registered(dims.CellDim, dims.KDim)
    def ddqz_z_full(self):
        return self._get_field("ddqz_z_full", dims.CellDim, dims.KDim)

    def mask_prog_halo_c(self):
        return self._get_field("mask_prog_halo_c", dims.CellDim, dtype=bool)

    @IconSavepoint.optionally_registered()
    def pg_edgeidx(self):
        return self.xp.squeeze(self.serializer.read("pg_edgeidx", self.savepoint))

    @IconSavepoint.optionally_registered()
    def pg_vertidx(self):
        return self.xp.squeeze(self.serializer.read("pg_vertidx", self.savepoint))

    @IconSavepoint.optionally_registered()
    def pg_exdist(self):
        return self.xp.squeeze(self.serializer.read("pg_exdist", self.savepoint).astype(vpfloat))

    def pg_exdist_dsl(self):
        pg_edgeidx = self.pg_edgeidx()
        pg_vertidx = self.pg_vertidx()
        pg_exdist = self.pg_exdist()
        domain = self.rho_ref_me().domain
        default_value = vpfloat(0.0)
        if (pg_edgeidx is None) or (pg_vertidx is None) or (pg_exdist is None):
            # if any of the fields is missing, return a zero field with the correct shape
            return gtx.as_field(
                domain,
                self.xp.full(domain.shape, fill_value=default_value, dtype=vpfloat),
                allocator=self.allocator,
            )
        else:
            return data_alloc.scattered_field(
                domain=domain,
                values=pg_exdist,
                indices=(
                    data_alloc.adjust_fortran_indices(pg_edgeidx),
                    data_alloc.adjust_fortran_indices(pg_vertidx),
                ),
                default_value=default_value,
                allocator=self.allocator,
            )

    def rayleigh_w(self):
        return self._get_field("rayleigh_w", dims.KHalfDim)

    def rho_ref_mc(self):
        return self._get_field("rho_ref_mc", dims.CellDim, dims.KDim, dtype=vpfloat)

    def rho_ref_me(self):
        return self._get_field("rho_ref_me", dims.EdgeDim, dims.KDim, dtype=vpfloat)

    def scalfac_dd3d(self):
        return self._get_field("scalfac_dd3d", dims.KDim)

    def theta_ref_ic(self):
        return self._get_field("theta_ref_ic", dims.CellDim, dims.KHalfDim, dtype=vpfloat)

    def z_ifc(self):
        return self._get_field("z_ifc", dims.CellDim, dims.KHalfDim)

    def z_mc(self):
        return self._get_field("z_mc", dims.CellDim, dims.KDim)

    def theta_ref_me(self):
        return self._get_field("theta_ref_me", dims.EdgeDim, dims.KDim, dtype=vpfloat)

    def vwind_expl_wgt(self):
        return self._get_field("vwind_expl_wgt", dims.CellDim)

    def vwind_impl_wgt(self):
        return self._get_field("vwind_impl_wgt", dims.CellDim)

    def wgtfacq_c(self):
        # The Fortran array stores the surface levels in reversed order.
        wgtfacq_c_fortran = self._get_field("wgtfacq_c", dims.CellDim, dims.KDim, dtype=vpfloat)
        assert len(wgtfacq_c_fortran.domain[dims.KDim].value) == 3
        nlev = self.sizes[dims.KDim]
        return field_utils.flip(
            wgtfacq_c_fortran(dims.KDim - (nlev - 3)),  # GT4Py embedded shift
            dims.KDim,
            allocator=self.allocator,
        )

    def zdiff_gradp(self):
        return self._get_field("zdiff_gradp", dims.EdgeDim, dims.E2CDim, dims.KDim, dtype=vpfloat)

    def vertoffset_gradp(self):
        # In Fortran `vertidx_gradp` contains `0`s in areas where the array is not used.
        # When we translate to offsets we just subtract the current index, therefore these values will be negative.
        # Since in Fortran accessing index `0` would be out-of-bounds, we should be safe.
        vertidx_gradp = data_alloc.adjust_fortran_indices(
            self._get_field("vertidx_gradp", dims.EdgeDim, dims.E2CDim, dims.KDim, dtype=gtx.int32)
        )
        return field_utils.index2offset(vertidx_gradp, dims.KDim, self.allocator)

    def coeff1_dwdz(self):
        return self._get_field("coeff1_dwdz", dims.CellDim, dims.KDim, dtype=vpfloat)

    def coeff2_dwdz(self):
        return self._get_field("coeff2_dwdz", dims.CellDim, dims.KDim, dtype=vpfloat)

    def coeff_gradekin(self):
        return self._get_field("coeff_gradekin", dims.EdgeDim, dims.E2CDim, dtype=vpfloat)

    def ddqz_z_full_e(self):
        return self._get_field("ddqz_z_full_e", dims.EdgeDim, dims.KDim, dtype=vpfloat)

    def ddqz_z_half(self):
        return self._get_field("ddqz_z_half", dims.CellDim, dims.KHalfDim, dtype=vpfloat)

    def ddxn_z_full(self):
        return self._get_field("ddxn_z_full", dims.EdgeDim, dims.KDim, dtype=vpfloat)

    def ddxt_z_full(self):
        return self._get_field("ddxt_z_full", dims.EdgeDim, dims.KDim)

    def theta_ref_mc(self):
        return self._get_field("theta_ref_mc", dims.CellDim, dims.KDim, dtype=vpfloat)

    def wgtfac_c(self):
        return self._get_field("wgtfac_c", dims.CellDim, dims.KHalfDim, dtype=vpfloat)

    def wgtfac_e(self):
        return self._get_field("wgtfac_e", dims.EdgeDim, dims.KHalfDim, dtype=vpfloat)

    def wgtfacq_e(self):
        # The Fortran array stores the surface levels in reversed order.
        wgtfacq_e_fortran = self._get_field("wgtfacq_e", dims.EdgeDim, dims.KDim, dtype=vpfloat)
        assert len(wgtfacq_e_fortran.domain[dims.KDim].value) == 3
        nlev = self.sizes[dims.KDim]
        return field_utils.flip(
            wgtfacq_e_fortran(dims.KDim - (nlev - 3)),  # GT4Py embedded shift
            dims.KDim,
            allocator=self.allocator,
        )

    def geopot(self):
        return self._get_field("geopot", dims.CellDim, dims.KDim)

    @IconSavepoint.optionally_registered()
    def zd_cellidx(self):
        return self.xp.squeeze(self.serializer.read("zd_cellidx", self.savepoint))

    @IconSavepoint.optionally_registered()
    def zd_vertidx(self):
        # this is the k list (with fortran 1-based indexing) for the central point of the C2E2C stencil
        return self.xp.squeeze(self.serializer.read("zd_vertidx", self.savepoint))[0, :]

    @IconSavepoint.optionally_registered(dims.CellDim, dims.C2E2CDim, dims.KDim, dtype=gtx.int32)
    def zd_vertoffset(self):
        zd_cellidx = self.zd_cellidx()
        zd_vertidx = self.zd_vertidx()
        # these are the three k offsets for the C2E2C neighbors
        zd_vertoffset = (
            self.xp.squeeze(self.serializer.read("zd_vertidx", self.savepoint))[1:, :] - zd_vertidx
        )
        cell_c2e2c_k_domain = gtx.domain(
            {
                dims.CellDim: self.theta_ref_mc().domain[dims.CellDim].value,
                dims.C2E2CDim: 3,
                dims.KDim: self.theta_ref_mc().domain[dims.KDim].value,
            }
        )
        return data_alloc.scattered_field(
            domain=cell_c2e2c_k_domain,
            values=zd_vertoffset.T,
            indices=(
                data_alloc.adjust_fortran_indices(zd_cellidx),
                slice(None),
                data_alloc.adjust_fortran_indices(zd_vertidx),
            ),
            default_value=gtx.int32(0),
            allocator=self.allocator,
        )

    @IconSavepoint.optionally_registered(dims.CellDim, dims.C2E2CDim, dims.KDim)
    def zd_intcoef(self):
        zd_cellidx = self.zd_cellidx()
        zd_vertidx = self.zd_vertidx()
        zd_intcoef = self.xp.squeeze(self.serializer.read("zd_intcoef", self.savepoint))
        cell_c2e2c_k_domain = gtx.domain(
            {
                dims.CellDim: self.theta_ref_mc().domain[dims.CellDim].value,
                dims.C2E2CDim: 3,
                dims.KDim: self.theta_ref_mc().domain[dims.KDim].value,
            }
        )
        return data_alloc.scattered_field(
            domain=cell_c2e2c_k_domain,
            values=zd_intcoef.T,
            indices=(
                data_alloc.adjust_fortran_indices(zd_cellidx),
                slice(None),
                data_alloc.adjust_fortran_indices(zd_vertidx),
            ),
            default_value=wpfloat(0.0),
            allocator=self.allocator,
        )

    @IconSavepoint.optionally_registered(dims.CellDim, dims.KDim)
    def zd_diffcoef(self):
        zd_cellidx = self.zd_cellidx()
        zd_vertidx = self.zd_vertidx()
        zd_diffcoef = self.xp.squeeze(self.serializer.read("zd_diffcoef", self.savepoint))
        return data_alloc.scattered_field(
            domain=self.geopot().domain,
            values=zd_diffcoef,
            indices=(
                data_alloc.adjust_fortran_indices(zd_cellidx),
                data_alloc.adjust_fortran_indices(zd_vertidx),
            ),
            default_value=wpfloat(0.0),
            allocator=self.allocator,
        )


class AdvectionInitSavepoint(IconSavepoint):
    def airmass_now(self) -> field.Field[qty.AirMassOnCellK]:
        return self._get_typed_field("airmass_now", qty.AirMassOnCellK)

    def airmass_new(self) -> field.Field[qty.AirMassOnCellK]:
        return self._get_typed_field("airmass_new", qty.AirMassOnCellK)

    def vn_traj(self) -> field.Field[qty.VnOnEdgeK]:
        return self._get_typed_field("vn_traj", qty.VnOnEdgeK)

    def mass_flx_me(self) -> field.Field[qty.HorizontalMassFluxOnEdgeK]:
        return self._get_typed_field("mass_flx_me", qty.HorizontalMassFluxOnEdgeK)

    def mass_flx_ic(self) -> field.Field[qty.VerticalMassFluxOnCellKHalf]:
        return self._get_typed_field("mass_flx_ic", qty.VerticalMassFluxOnCellKHalf)

    def grf_tend_tracer(self, ntracer: int) -> field.Field[qty.GrfTendencyOfTracerOnCellK]:
        return self._get_typed_field_component(
            "grf_tend_tracers", ntracer, qty.GrfTendencyOfTracerOnCellK
        )

    def tracer(self, ntracer: int):
        return self._get_field_component("tracers_now", ntracer, (dims.CellDim, dims.KDim))


class AdvectionExitSavepoint(IconSavepoint):
    def hfl_tracer(self, ntracer: int) -> field.Field[qty.HorizontalTracerFluxOnEdgeK]:
        return self._get_typed_field_component(
            "hfl_tracers", ntracer, qty.HorizontalTracerFluxOnEdgeK
        )

    def vfl_tracer(self, ntracer: int) -> field.Field[qty.VerticalTracerFluxOnCellKHalf]:
        return self._get_typed_field_component(
            "vfl_tracers", ntracer, qty.VerticalTracerFluxOnCellKHalf
        )

    def tracer(self, ntracer: int):
        return self._get_field_component("tracers", ntracer, (dims.CellDim, dims.KDim))


class IconDiffusionInitSavepoint(IconSavepoint):
    @IconSavepoint.optionally_registered(
        quantity=qty.HorizontalWindDeformationOnCellKHalf, dtype=vpfloat
    )
    def hdef_ic(self) -> field.Field[qty.HorizontalWindDeformationOnCellKHalf]:
        return self._get_typed_field(
            "hdef_ic", qty.HorizontalWindDeformationOnCellKHalf, dtype=vpfloat
        )

    @IconSavepoint.optionally_registered(quantity=qty.DivergenceOnCellKHalf, dtype=vpfloat)
    def div_ic(self) -> field.Field[qty.DivergenceOnCellKHalf]:
        return self._get_typed_field("div_ic", qty.DivergenceOnCellKHalf, dtype=vpfloat)

    @IconSavepoint.optionally_registered(quantity=qty.ZonalGradientOfWOnCellKHalf, dtype=vpfloat)
    def dwdx(self) -> field.Field[qty.ZonalGradientOfWOnCellKHalf]:
        return self._get_typed_field("dwdx", qty.ZonalGradientOfWOnCellKHalf, dtype=vpfloat)

    @IconSavepoint.optionally_registered(
        quantity=qty.MeridionalGradientOfWOnCellKHalf, dtype=vpfloat
    )
    def dwdy(self) -> field.Field[qty.MeridionalGradientOfWOnCellKHalf]:
        return self._get_typed_field("dwdy", qty.MeridionalGradientOfWOnCellKHalf, dtype=vpfloat)

    def vn(self) -> field.Field[qty.VnOnEdgeK]:
        return self._get_typed_field("vn", qty.VnOnEdgeK)

    def theta_v(self) -> field.Field[qty.ThetaVOnCellK]:
        return self._get_typed_field("theta_v", qty.ThetaVOnCellK)

    def w(self) -> field.Field[qty.WOnCellKHalf]:
        return self._get_typed_field("w", qty.WOnCellKHalf)

    def exner(self) -> field.Field[qty.ExnerOnCellK]:
        return self._get_typed_field("exner", qty.ExnerOnCellK)

    def diff_multfac_smag(self):
        return self.xp.squeeze(
            self.serializer.read("diff_multfac_smag", self.savepoint).astype(vpfloat)
        )

    def enh_smag_fac(self):
        return self.xp.squeeze(self.serializer.read("enh_smag_fac", self.savepoint).astype(vpfloat))

    def smag_limit(self):
        return self.xp.squeeze(self.serializer.read("smag_limit", self.savepoint).astype(vpfloat))

    def diff_multfac_n2w(self):
        return self.xp.squeeze(
            self.serializer.read("diff_multfac_n2w", self.savepoint).astype(wpfloat)
        )

    def nudgezone_diff(self):
        return self.serializer.read("nudgezone_diff", self.savepoint).astype(vpfloat)[0]

    def bdy_diff(self):
        return self.serializer.read("bdy_diff", self.savepoint).astype(vpfloat)[0]

    def fac_bdydiff_v(self):
        return self.serializer.read("fac_bdydiff_v", self.savepoint).astype(wpfloat)[0]

    def smag_offset(self):
        return self.serializer.read("smag_offset", self.savepoint).astype(vpfloat)[0]

    def diff_multfac_w(self):
        return self.serializer.read("diff_multfac_w", self.savepoint).astype(wpfloat)[0]

    def diff_multfac_vn(self):
        return self.serializer.read("diff_multfac_vn", self.savepoint).astype(wpfloat)

    def rho(self) -> field.Field[qty.RhoOnCellK]:
        return self._get_typed_field("rho", qty.RhoOnCellK)

    def construct_prognostics(self) -> states.PrognosticState:
        return states.PrognosticState(
            w=self.w(),
            vn=self.vn(),
            exner=self.exner(),
            theta_v=self.theta_v(),
            rho=self.rho(),
        )


class IconDiffusionExitSavepoint(IconSavepoint):
    def vn(self):
        return self._get_field("vn", dims.EdgeDim, dims.KDim)

    def theta_v(self):
        return self._get_field("theta_v", dims.CellDim, dims.KDim)

    def w(self):
        return self._get_field("w", dims.CellDim, dims.KHalfDim)

    def dwdx(self):
        return self._get_field("dwdx", dims.CellDim, dims.KHalfDim, dtype=vpfloat)

    def dwdy(self):
        return self._get_field("dwdy", dims.CellDim, dims.KHalfDim, dtype=vpfloat)

    def exner(self):
        return self._get_field("exner", dims.CellDim, dims.KDim)

    def div_ic(self):
        return self._get_field("div_ic", dims.CellDim, dims.KHalfDim, dtype=vpfloat)

    def hdef_ic(self):
        return self._get_field("hdef_ic", dims.CellDim, dims.KHalfDim, dtype=vpfloat)


class IconNonHydroInitSavepoint(IconSavepoint):
    def z_vt_ie(self) -> field.Field[qty.TangentialWindOnEdgeKHalf]:
        return self._get_typed_field("z_vt_ie", qty.TangentialWindOnEdgeKHalf, dtype=vpfloat)

    def z_kin_hor_e(self) -> field.Field[qty.HorizontalKineticEnergyOnEdgeK]:
        return self._get_typed_field(
            "z_kin_hor_e", qty.HorizontalKineticEnergyOnEdgeK, dtype=vpfloat
        )

    def vn_ie(self) -> field.Field[qty.VnOnEdgeKHalf]:
        return self._get_typed_field("vn_ie", qty.VnOnEdgeKHalf, dtype=vpfloat)

    def vt(self) -> field.Field[qty.TangentialWindOnEdgeK]:
        return self._get_typed_field("vt", qty.TangentialWindOnEdgeK, dtype=vpfloat)

    def bdy_divdamp(self):
        return self._get_field("bdy_divdamp", dims.KDim)

    def divdamp_fac_o2(self):
        return self.serializer.read("divdamp_fac_o2", self.savepoint).astype(wpfloat)[0]

    def ddt_exner_phy(self) -> field.Field[qty.ExnerTendencyDueToSlowPhysicsOnCellK]:
        return self._get_typed_field(
            "ddt_exner_phy", qty.ExnerTendencyDueToSlowPhysicsOnCellK, dtype=vpfloat
        )

    def ddt_vn_phy(self) -> field.Field[qty.NormalWindTendencyDueToSlowPhysicsOnEdgeK]:
        return self._get_typed_field(
            "ddt_vn_phy", qty.NormalWindTendencyDueToSlowPhysicsOnEdgeK, dtype=vpfloat
        )

    def exner_now(self) -> field.Field[qty.ExnerOnCellK]:
        return self._get_typed_field("exner_now", qty.ExnerOnCellK)

    def exner_new(self) -> field.Field[qty.ExnerOnCellK]:
        return self._get_typed_field("exner_new", qty.ExnerOnCellK)

    def theta_v_now(self) -> field.Field[qty.ThetaVOnCellK]:
        return self._get_typed_field("theta_v_now", qty.ThetaVOnCellK)

    def theta_v_new(self) -> field.Field[qty.ThetaVOnCellK]:
        return self._get_typed_field("theta_v_new", qty.ThetaVOnCellK)

    def rho_now(self) -> field.Field[qty.RhoOnCellK]:
        return self._get_typed_field("rho_now", qty.RhoOnCellK)

    def rho_new(self) -> field.Field[qty.RhoOnCellK]:
        return self._get_typed_field("rho_new", qty.RhoOnCellK)

    def exner_pr(self) -> field.Field[qty.PerturbedExnerOnCellK]:
        return self._get_typed_field("exner_pr", qty.PerturbedExnerOnCellK)

    def grf_tend_rho(self) -> field.Field[qty.GrfTendencyOfRhoOnCellK]:
        return self._get_typed_field("grf_tend_rho", qty.GrfTendencyOfRhoOnCellK)

    def grf_tend_thv(self) -> field.Field[qty.GrfTendencyOfThetaVOnCellK]:
        return self._get_typed_field("grf_tend_thv", qty.GrfTendencyOfThetaVOnCellK)

    def grf_tend_vn(self) -> field.Field[qty.GrfTendencyOfVnOnEdgeK]:
        return self._get_typed_field("grf_tend_vn", qty.GrfTendencyOfVnOnEdgeK)

    def w_concorr_c(self) -> field.Field[qty.ContravariantCorrectionOnCellKHalf]:
        return self._get_typed_field(
            "w_concorr_c", qty.ContravariantCorrectionOnCellKHalf, dtype=vpfloat
        )

    def ddt_vn_apc_pc(self, ntnd) -> field.Field[qty.NormalWindAdvectiveTendencyOnEdgeK]:
        return self._get_typed_field_component(
            "ddt_vn_apc_pc", ntnd, qty.NormalWindAdvectiveTendencyOnEdgeK
        )

    def ddt_w_adv_pc(self, ntnd) -> field.Field[qty.VerticalWindAdvectiveTendencyOnCellKHalf]:
        return self._get_typed_field_component(
            "ddt_w_adv_pc", ntnd, qty.VerticalWindAdvectiveTendencyOnCellKHalf
        )

    def grf_tend_w(self) -> field.Field[qty.GrfTendencyOfWOnCellKHalf]:
        return self._get_typed_field("grf_tend_w", qty.GrfTendencyOfWOnCellKHalf)

    def mass_fl_e(self) -> field.Field[qty.HorizontalMassFluxOnEdgeK]:
        return self._get_typed_field("mass_fl_e", qty.HorizontalMassFluxOnEdgeK)

    def mass_flx_me(self) -> field.Field[qty.HorizontalMassFluxOnEdgeK]:
        return self._get_typed_field("mass_flx_me", qty.HorizontalMassFluxOnEdgeK)

    def mass_flx_ic(self) -> field.Field[qty.VerticalMassFluxOnCellKHalf]:
        return self._get_typed_field("mass_flx_ic", qty.VerticalMassFluxOnCellKHalf)

    def rho_ic(self) -> field.Field[qty.RhoOnCellKHalf]:
        return self._get_typed_field("rho_ic", qty.RhoOnCellKHalf)

    @IconSavepoint.optionally_registered(dtype=vpfloat)
    def rho_incr(self):
        return self._get_field("rho_incr", dims.CellDim, dims.KDim, dtype=vpfloat)

    @IconSavepoint.optionally_registered(dtype=vpfloat)
    def exner_incr(self):
        return self._get_field("exner_incr", dims.CellDim, dims.KDim, dtype=vpfloat)

    @IconSavepoint.optionally_registered(dtype=vpfloat)
    def vn_incr(self):
        return self._get_field("vn_incr", dims.EdgeDim, dims.KDim, dtype=vpfloat)

    @IconSavepoint.optionally_registered(dtype=vpfloat)
    def exner_dyn_incr(self) -> field.Field[qty.ExnerDynamicalIncrementOnCellK]:
        return self._get_typed_field(
            "exner_dyn_incr", qty.ExnerDynamicalIncrementOnCellK, dtype=vpfloat
        )

    def scal_divdamp_o2(self) -> wpfloat:
        return self.serializer.read("scal_divdamp_o2", self.savepoint).astype(wpfloat)[0]

    def scal_divdamp(self) -> fa.KField[wpfloat]:
        return self._get_field("scal_divdamp", dims.KDim)

    def theta_v_ic(self) -> field.Field[qty.ThetaVOnCellKHalf]:
        return self._get_typed_field("theta_v_ic", qty.ThetaVOnCellKHalf)

    def vn_traj(self) -> field.Field[qty.VnOnEdgeK]:
        return self._get_typed_field("vn_traj", qty.VnOnEdgeK)

    def z_dwdz_dd(self) -> field.Field[qty.VerticalGradientOfWOnCellK]:
        return self._get_typed_field("z_dwdz_dd", qty.VerticalGradientOfWOnCellK, dtype=vpfloat)

    def z_graddiv_vn(self) -> field.Field[qty.HorizontalGradientOfDivergenceOnEdgeK]:
        return self._get_typed_field(
            "z_graddiv_vn", qty.HorizontalGradientOfDivergenceOnEdgeK, dtype=vpfloat
        )

    def z_theta_v_e(self) -> field.Field[qty.ThetaVOnEdgeK]:
        return self._get_typed_field("z_theta_v_e", qty.ThetaVOnEdgeK)

    def z_rho_e(self) -> field.Field[qty.RhoOnEdgeK]:
        return self._get_typed_field("z_rho_e", qty.RhoOnEdgeK)

    def z_gradh_exner(self) -> field.Field[qty.HorizontalGradientOfExnerOnEdgeK]:
        return self._get_typed_field(
            "z_gradh_exner", qty.HorizontalGradientOfExnerOnEdgeK, dtype=vpfloat
        )

    def z_w_expl(self):
        return self._get_field("z_w_expl", dims.CellDim, dims.KHalfDim)

    def z_rho_expl(self):
        return self._get_field("z_rho_expl", dims.CellDim, dims.KDim)

    def z_exner_expl(self):
        return self._get_field("z_exner_expl", dims.CellDim, dims.KDim)

    def z_alpha(self):
        return self._get_field("z_alpha", dims.CellDim, dims.KHalfDim)

    def z_beta(self):
        return self._get_field("z_beta", dims.CellDim, dims.KDim)

    def z_contr_w_fl_l(self):
        return self._get_field("z_contr_w_fl_l", dims.CellDim, dims.KHalfDim)

    def z_q(self):
        return self._get_field("z_q", dims.CellDim, dims.KHalfDim)

    def wgt_nnow_rth(self) -> wpfloat:
        return self.serializer.read("wgt_nnow_rth", self.savepoint).astype(wpfloat)[0]

    def wgt_nnew_rth(self) -> wpfloat:
        return self.serializer.read("wgt_nnew_rth", self.savepoint).astype(wpfloat)[0]

    def wgt_nnow_vel(self) -> wpfloat:
        return self.serializer.read("wgt_nnow_vel", self.savepoint).astype(wpfloat)[0]

    def wgt_nnew_vel(self) -> wpfloat:
        return self.serializer.read("wgt_nnew_vel", self.savepoint).astype(wpfloat)[0]

    def w_now(self) -> field.Field[qty.WOnCellKHalf]:
        return self._get_typed_field("w_now", qty.WOnCellKHalf)

    def w_new(self) -> field.Field[qty.WOnCellKHalf]:
        return self._get_typed_field("w_new", qty.WOnCellKHalf)

    def vn_now(self) -> field.Field[qty.VnOnEdgeK]:
        return self._get_typed_field("vn_now", qty.VnOnEdgeK)

    def vn_new(self) -> field.Field[qty.VnOnEdgeK]:
        return self._get_typed_field("vn_new", qty.VnOnEdgeK)


class NonHydroInitEdgeDiagnosticsUpdateVnSavepoint(IconSavepoint):
    def rho_ic(self):
        return self._get_field("rho_ic", dims.CellDim, dims.KHalfDim)

    def vn(self):
        return self._get_field("vn_now", dims.EdgeDim, dims.KDim)

    def vt(self):
        return self._get_field("vt", dims.EdgeDim, dims.KDim, dtype=vpfloat)

    def z_rth_pr(self, ind: TwoIndex):
        return self._get_field_component("z_rth_pr", ind, (dims.CellDim, dims.KDim))

    def z_exner_ex_pr(self):
        return self._get_field("z_exner_ex_pr", dims.CellDim, dims.KDim)

    def z_dexner_dz_c(self, ntnd: TimeIndex):
        return self._get_field_component("z_dexner_dz_c", ntnd, (dims.CellDim, dims.KDim))

    def theta_v(self):
        return self._get_field("theta_v_now", dims.CellDim, dims.KDim)

    def theta_v_ic(self):
        return self._get_field("theta_v_ic", dims.CellDim, dims.KHalfDim)

    def z_dwdz_dd(self):
        return self._get_field("z_dwdz_dd", dims.CellDim, dims.KDim)

    def ddt_vn_apc_ntl(self, ntnd):
        return self._get_field_component("ddt_vn_apc_pc", ntnd, (dims.EdgeDim, dims.KDim))

    def ddt_vn_phy(self):
        return self._get_field("ddt_vn_phy", dims.EdgeDim, dims.KDim, dtype=vpfloat)

    def vn_incr(self):
        return self._get_field("vn_now", dims.EdgeDim, dims.KDim, dtype=vpfloat)

    def bdy_divdamp(self):
        return self._get_field("bdy_divdamp", dims.KDim)

    def z_hydro_corr(self):
        return self._get_field("z_hydro_corr", dims.EdgeDim)

    def z_graddiv2_vn(self):
        return self._get_field("z_graddiv2_vn", dims.EdgeDim, dims.KDim)

    def scal_divdamp(self):
        return self._get_field("scal_divdamp", dims.KDim)

    def z_rho_e(self):
        return self._get_field("z_rho_e", dims.EdgeDim, dims.KDim)

    def z_theta_v_e(self):
        return self._get_field("z_theta_v_e", dims.EdgeDim, dims.KDim)

    def z_gradh_exner(self):
        return self._get_field("z_gradh_exner", dims.EdgeDim, dims.KDim)

    def z_graddiv_vn(self):
        return self._get_field("z_graddiv_vn", dims.EdgeDim, dims.KDim)


class NonHydroInitVerticallyImplicitSolverSavepoint(IconSavepoint):
    def mass_fl_e(self):
        return self._get_field("mass_fl_e", dims.EdgeDim, dims.KDim)

    def z_theta_v_fl_e(self):
        return self._get_field("z_theta_v_fl_e", dims.EdgeDim, dims.KDim)

    def z_flxdiv_mass(self):
        return self._get_field("z_flxdiv_mass", dims.CellDim, dims.KDim)

    def z_flxdiv_theta(self):
        return self._get_field("z_flxdiv_theta", dims.CellDim, dims.KDim)

    def z_w_expl(self):
        return self._get_field("z_w_expl", dims.CellDim, dims.KHalfDim)

    def ddt_w_adv_pc(self, ntnd: TimeIndex):
        return self._get_field_component("ddt_w_adv_pc", ntnd, (dims.CellDim, dims.KHalfDim))

    def z_th_ddz_exner_c(self):
        return self._get_field("z_th_ddz_exner_c", dims.CellDim, dims.KHalfDim)

    def z_contr_w_fl_l(self):
        return self._get_field("z_contr_w_fl_l", dims.CellDim, dims.KHalfDim)

    def rho_ic(self):
        return self._get_field("rho_ic", dims.CellDim, dims.KHalfDim)

    def w_concorr_c(self):
        return self._get_field("w_concorr_c", dims.CellDim, dims.KHalfDim, dtype=vpfloat)

    def exner_nnow(self):
        return self._get_field("exner_now", dims.CellDim, dims.KDim)

    def rho_nnow(self):
        return self._get_field("rho_now", dims.CellDim, dims.KDim)

    def theta_v_nnow(self):
        return self._get_field("theta_v_now", dims.CellDim, dims.KDim)

    def z_alpha(self):
        return self._get_field("z_alpha", dims.CellDim, dims.KHalfDim)

    def z_beta(self):
        return self._get_field("z_beta", dims.CellDim, dims.KDim)

    def theta_v_ic(self):
        return self._get_field("theta_v_ic", dims.CellDim, dims.KHalfDim)

    def z_q(self):
        return self._get_field("z_q", dims.CellDim, dims.KHalfDim)

    def w(self):
        return self._get_field("w_now", dims.CellDim, dims.KHalfDim)

    def z_rho_expl(self):
        return self._get_field("z_rho_expl", dims.CellDim, dims.KDim)

    def z_exner_expl(self):
        return self._get_field("z_exner_expl", dims.CellDim, dims.KDim)

    def exner_pr(self):
        return self._get_field("exner_pr", dims.CellDim, dims.KDim)

    def ddt_exner_phy(self):
        return self._get_field("ddt_exner_phy", dims.CellDim, dims.KDim, dtype=vpfloat)

    @IconSavepoint.optionally_registered()
    def rho_incr(self):
        return self._get_field("rho_now", dims.CellDim, dims.KDim, dtype=vpfloat)

    @IconSavepoint.optionally_registered(dtype=vpfloat)
    def exner_incr(self):
        return self._get_field("exner_now", dims.CellDim, dims.KDim, dtype=vpfloat)

    def z_raylfac(self):
        return self._get_field("z_raylfac", dims.KHalfDim)

    def rho(self):
        return self._get_field("rho_now", dims.CellDim, dims.KDim)

    def exner(self):
        return self._get_field("exner_now", dims.CellDim, dims.KDim)

    def theta_v(self):
        return self._get_field("theta_v_now", dims.CellDim, dims.KDim)

    def z_dwdz_dd(self):
        return self._get_field("z_dwdz_dd", dims.CellDim, dims.KDim)

    @IconSavepoint.optionally_registered(dtype=vpfloat)
    def exner_dyn_incr(self):
        return self._get_field("exner_dyn_incr", dims.CellDim, dims.KDim, dtype=vpfloat)

    def mass_flx_ic(self):
        return self._get_field("mass_flx_ic", dims.CellDim, dims.KHalfDim)

    def vol_flx_ic(self):
        return self._get_field("vol_flx_ic", dims.CellDim, dims.KHalfDim)


class IconDycoreInit30To38Savepoint(IconSavepoint):
    def z_vn_avg(self):
        return self._get_field("z_vn_avg", dims.EdgeDim, dims.KDim)

    def z_graddiv_vn(self):
        return self._get_field("z_graddiv_vn", dims.EdgeDim, dims.KDim)

    def vn(self):
        return self._get_field("vn", dims.EdgeDim, dims.KDim)

    def vt(self):
        return self._get_field("vt", dims.EdgeDim, dims.KDim, dtype=vpfloat)

    def z_rho_e(self):
        return self._get_field("z_rho_e", dims.EdgeDim, dims.KDim)

    def z_theta_v_e(self):
        return self._get_field("z_theta_v_e", dims.EdgeDim, dims.KDim)

    def z_vt_ie(self):
        return self._get_field("z_vt_ie", dims.EdgeDim, dims.KHalfDim)

    def vn_ie(self):
        return self._get_field("vn_ie", dims.EdgeDim, dims.KHalfDim, dtype=vpfloat)

    def mass_fl_e(self):
        return self._get_field("mass_fl_e", dims.EdgeDim, dims.KDim)

    def z_theta_v_fl_e(self):
        return self._get_field("z_theta_v_fl_e", dims.EdgeDim, dims.KDim)

    def z_kin_hor_e(self):
        return self._get_field("z_kin_hor_e", dims.EdgeDim, dims.KDim)

    def z_w_concorr_me(self):
        return self._get_field("z_w_concorr_me", dims.EdgeDim, dims.KDim)


class IconDycoreExit30To38Savepoint(IconSavepoint):
    def z_vn_avg(self):
        return self._get_field("z_vn_avg", dims.EdgeDim, dims.KDim)

    def z_graddiv_vn(self):
        return self._get_field("z_graddiv_vn", dims.EdgeDim, dims.KDim)

    def vt(self):
        return self._get_field("vt", dims.EdgeDim, dims.KDim, dtype=vpfloat)

    def mass_fl_e(self):
        return self._get_field("mass_fl_e", dims.EdgeDim, dims.KDim)

    def z_theta_v_fl_e(self):
        return self._get_field("z_theta_v_fl_e", dims.EdgeDim, dims.KDim)

    def vn_ie(self):
        return self._get_field("vn_ie", dims.EdgeDim, dims.KHalfDim, dtype=vpfloat)

    def z_vt_ie(self):
        return self._get_field("z_vt_ie", dims.EdgeDim, dims.KHalfDim)

    def z_kin_hor_e(self):
        return self._get_field("z_kin_hor_e", dims.EdgeDim, dims.KDim)

    def z_w_concorr_me(self):
        return self._get_field("z_w_concorr_me", dims.EdgeDim, dims.KDim)

    def vn_traj(self):
        return self._get_field("vn_traj", dims.EdgeDim, dims.KDim)

    def mass_flx_me(self):
        return self._get_field("mass_flx_me", dims.EdgeDim, dims.KDim)


class IconNonHydroExitSavepoint(IconSavepoint):
    def z_exner_ex_pr(self):
        return self._get_field("z_exner_ex_pr", dims.CellDim, dims.KDim)

    def rho_ic(self):
        return self._get_field("rho_ic", dims.CellDim, dims.KHalfDim)

    def z_rho_e(self):
        return self._get_field("z_rho_e", dims.EdgeDim, dims.KDim)

    def z_exner_expl(self):
        return self._get_field("z_exner_expl", dims.CellDim, dims.KDim)

    def z_rho_expl(self):
        return self._get_field("z_rho_expl", dims.CellDim, dims.KDim)

    def z_theta_v_e(self):
        return self._get_field("z_theta_v_e", dims.EdgeDim, dims.KDim)

    def theta_v_ic(self):
        return self._get_field("theta_v_ic", dims.CellDim, dims.KHalfDim)

    def z_q(self):
        return self._get_field("z_q", dims.CellDim, dims.KHalfDim)

    def z_graddiv_vn(self):
        return self._get_field("z_graddiv_vn", dims.EdgeDim, dims.KDim)

    def exner_pr(self):
        return self._get_field("exner_pr", dims.CellDim, dims.KDim)

    def z_kin_hor_e(self):
        return self._get_field("z_kin_hor_e", dims.EdgeDim, dims.KDim)

    def z_alpha(self):
        return self._get_field("z_alpha", dims.CellDim, dims.KHalfDim)

    def z_beta(self):
        return self._get_field("z_beta", dims.CellDim, dims.KDim)

    def vn_new(self):
        return self._get_field("vn_new", dims.EdgeDim, dims.KDim)

    def theta_v_new(self):
        return self._get_field("theta_v_new", dims.CellDim, dims.KDim)

    def rho_new(self):
        return self._get_field("rho_new", dims.CellDim, dims.KDim)

    def exner_new(self):
        return self._get_field("exner_new", dims.CellDim, dims.KDim)

    def w_new(self):
        return self._get_field("w_new", dims.CellDim, dims.KHalfDim)

    def z_vn_avg(self):
        return self._get_field("z_vn_avg", dims.EdgeDim, dims.KDim)

    def mass_fl_e(self):
        return self._get_field("mass_fl_e", dims.EdgeDim, dims.KDim)

    def mass_flx_ic(self):
        return self._get_field("mass_flx_ic", dims.CellDim, dims.KHalfDim)

    def vol_flx_ic(self):
        return self._get_field("vol_flx_ic", dims.CellDim, dims.KHalfDim)

    def mass_flx_me(self):
        return self._get_field("mass_flx_me", dims.EdgeDim, dims.KDim)

    def vn_traj(self):
        return self._get_field("vn_traj", dims.EdgeDim, dims.KDim)

    def exner_dyn_incr(self):
        return self._get_field("exner_dyn_incr", dims.CellDim, dims.KDim, dtype=vpfloat)

    def z_exner_ic(self):
        return self._get_field("z_exner_ic", dims.CellDim, dims.KHalfDim)

    def z_dexner_dz_c(self, ntnd: TimeIndex):
        return self._get_field_component("z_dexner_dz_c", ntnd, (dims.CellDim, dims.KDim))

    def z_rth_pr(self, ind: TwoIndex):
        return self._get_field_component("z_rth_pr", ind, (dims.CellDim, dims.KDim))

    def z_grad_rth(self, ind: FourIndex):
        return self._get_field_component("z_grad_rth", ind, (dims.CellDim, dims.KDim))

    def z_th_ddz_exner_c(self):
        return self._get_field("z_th_ddz_exner_c", dims.CellDim, dims.KHalfDim)

    def z_gradh_exner(self):
        return self._get_field("z_gradh_exner", dims.EdgeDim, dims.KDim)

    def z_hydro_corr(self):
        return self._get_field("z_hydro_corr", dims.EdgeDim, dims.KDim)

    def z_theta_v_pr_ic(self):
        return self._get_field("z_theta_v_pr_ic", dims.CellDim, dims.KHalfDim)

    def vt(self):
        return self._get_field("vt", dims.EdgeDim, dims.KDim, dtype=vpfloat)

    def z_flxdiv_mass(self):
        return self._get_field("z_flxdiv_mass", dims.CellDim, dims.KDim)

    def z_w_expl(self):
        return self._get_field("z_w_expl", dims.CellDim, dims.KHalfDim)

    def z_flxdiv_theta(self):
        return self._get_field("z_flxdiv_theta", dims.CellDim, dims.KDim)

    def z_contr_w_fl_l(self):
        return self._get_field("z_contr_w_fl_l", dims.CellDim, dims.KHalfDim)

    def vn_ie(self):
        return self._get_field("vn_ie", dims.EdgeDim, dims.KHalfDim, dtype=vpfloat)

    def z_vt_ie(self):
        return self._get_field("z_vt_ie", dims.EdgeDim, dims.KHalfDim)

    def z_w_concorr_me(self):
        return self._get_field("z_w_concorr_me", dims.EdgeDim, dims.KDim)

    def w_concorr_c(self):
        return self._get_field("w_concorr_c", dims.CellDim, dims.KHalfDim, dtype=vpfloat)

    def z_theta_v_fl_e(self):
        return self._get_field("z_theta_v_fl_e", dims.EdgeDim, dims.KDim)

    def z_dwdz_dd(self):
        return self._get_field("z_dwdz_dd", dims.CellDim, dims.KDim)


class NonHydroExitEdgeDiagnosticsUpdateVnSavepoint(IconSavepoint):
    def z_rho_e(self):
        return self._get_field("z_rho_e", dims.EdgeDim, dims.KDim)

    def z_theta_v_e(self):
        return self._get_field("z_theta_v_e", dims.EdgeDim, dims.KDim)

    def z_gradh_exner(self):
        return self._get_field("z_gradd_exner", dims.EdgeDim, dims.KDim)

    def vn(self):
        return self._get_field("vn_new", dims.EdgeDim, dims.KDim)

    def z_graddiv_vn(self):
        return self._get_field("z_graddiv_vn", dims.EdgeDim, dims.KDim)

    def z_graddiv2_vn(self):
        return self._get_field("z_graddiv2_vn", dims.EdgeDim, dims.KDim)


# TODO(halungge): rename?
class IconNonHydroFinalSavepoint(IconSavepoint):
    def theta_v_new(self):
        return self._get_field("theta_v", dims.CellDim, dims.KDim)

    def exner_new(self):
        return self._get_field("exner", dims.CellDim, dims.KDim)


class IconVelocityInitSavepoint(IconSavepoint):
    def cfl_w_limit(self) -> vpfloat:
        return self.serializer.read("cfl_w_limit", self.savepoint).astype(vpfloat)[0]

    def vn_only(self) -> bool:
        return bool(self.serializer.read("vn_only", self.savepoint)[0])

    def max_vcfl_dyn(self):
        return self.serializer.read("max_vcfl_dyn", self.savepoint).astype(vpfloat)[0]

    def scalfac_exdiff(self) -> wpfloat:
        return self.serializer.read("scalfac_exdiff", self.savepoint).astype(wpfloat)[0]

    def ddt_vn_apc_pc(self, ntnd: TimeIndex):
        return self._get_field_component("ddt_vn_apc_pc", ntnd, (dims.EdgeDim, dims.KDim))

    def ddt_w_adv_pc(self, ntnd: TimeIndex):
        return self._get_field_component("ddt_w_adv_pc", ntnd, (dims.CellDim, dims.KHalfDim))

    def vn(self):
        return self._get_field("vn", dims.EdgeDim, dims.KDim)

    def vn_ie(self):
        return self._get_field("vn_ie", dims.EdgeDim, dims.KHalfDim, dtype=vpfloat)

    def vt(self):
        return self._get_field("vt", dims.EdgeDim, dims.KDim, dtype=vpfloat)

    def w(self):
        return self._get_field("w", dims.CellDim, dims.KHalfDim)

    def z_vt_ie(self):
        return self._get_field("z_vt_ie", dims.EdgeDim, dims.KHalfDim)

    def z_kin_hor_e(self):
        return self._get_field("z_kin_hor_e", dims.EdgeDim, dims.KDim)

    def z_w_concorr_me(self):
        return self._get_field("z_w_concorr_me", dims.EdgeDim, dims.KDim)

    def w_concorr_c(self):
        return self._get_field("w_concorr_c", dims.CellDim, dims.KHalfDim, dtype=vpfloat)

    def lvn_only(self) -> bool:
        return bool(self.serializer.read("vn_only", self.savepoint)[0])

    def z_w_con_c_full(self):
        return self._get_field("z_w_con_c_full", dims.CellDim, dims.KDim)


class IconVelocityExitSavepoint(IconSavepoint):
    def max_vcfl_dyn(self):
        return self.serializer.read("max_vcfl_dyn", self.savepoint).astype(vpfloat)[0]

    def ddt_vn_apc_pc(self, ntnd: TimeIndex):
        return self._get_field_component("ddt_vn_apc_pc", ntnd, (dims.EdgeDim, dims.KDim))

    def ddt_w_adv_pc(self, ntnd: TimeIndex):
        return self._get_field_component("ddt_w_adv_pc", ntnd, (dims.CellDim, dims.KHalfDim))

    def vn(self):
        return self._get_field("vn", dims.EdgeDim, dims.KDim)

    def w(self):
        return self._get_field("w", dims.CellDim, dims.KHalfDim)

    def vt(self):
        return self._get_field("vt", dims.EdgeDim, dims.KDim, dtype=vpfloat)

    def vn_ie(self):
        return self._get_field("vn_ie", dims.EdgeDim, dims.KHalfDim, dtype=vpfloat)

    def w_concorr_c(self):
        return self._get_field("w_concorr_c", dims.CellDim, dims.KHalfDim, dtype=vpfloat)

    def z_vt_ie(self):
        return self._get_field("z_vt_ie", dims.EdgeDim, dims.KHalfDim)

    def z_w_concorr_me(self):
        return self._get_field("z_w_concorr_me", dims.EdgeDim, dims.KDim)

    def z_w_concorr_mc(self):
        return self._get_field("z_w_concorr_mc", dims.CellDim, dims.KDim)

    def z_v_grad_w(self):
        return self._get_field("z_v_grad_w", dims.EdgeDim, dims.KHalfDim)

    def z_w_con_c(self):
        return self._get_field("z_w_con_c", dims.CellDim, dims.KHalfDim)  # KhalfDim

    def z_w_con_c_full(self):
        return self._get_field("z_w_con_c_full", dims.CellDim, dims.KDim)

    def z_ekinh(self):
        return self._get_field("z_ekinh", dims.CellDim, dims.KDim)

    def cfl_clipping(self):
        return self._get_field("cfl_clipping", dims.CellDim, dims.KDim, dtype=bool)

    def vcfl_dsl(self):
        return self._get_field("vcfl_dsl", dims.CellDim, dims.KDim)

    def z_kin_hor_e(self):
        return self._get_field("z_kin_hor_e", dims.EdgeDim, dims.KDim)


class IconJabwExitSavepoint(IconSavepoint):
    def exner(self):
        return self._get_field("exner", dims.CellDim, dims.KDim)

    def rho(self):
        return self._get_field("rho", dims.CellDim, dims.KDim)

    def vn(self):
        return self._get_field("vn", dims.EdgeDim, dims.KDim)

    def w(self):
        return self._get_field("w", dims.CellDim, dims.KHalfDim)

    def theta_v(self):
        return self._get_field("theta_v", dims.CellDim, dims.KDim)

    def pressure(self):
        return self._get_field("pressure", dims.CellDim, dims.KDim)

    def temperature(self):
        return self._get_field("temperature", dims.CellDim, dims.KDim)

    # TODO(): change field name
    def pressure_sfc(self):
        return self._get_field("surface_pressure", dims.CellDim)


class IconDiagnosticsInitSavepoint(IconSavepoint):
    def pressure(self):
        return self._get_field("pressure", dims.CellDim, dims.KDim)

    def temperature(self):
        return self._get_field("temperature", dims.CellDim, dims.KDim)

    def exner_pr(self):
        return self._get_field("exner_pr", dims.CellDim, dims.KDim)

    def pressure_ifc(self):
        return self._get_field("pressure_ifc", dims.CellDim, dims.KHalfDim)

    def pressure_sfc(self):
        return self._get_field("pressure_sfc", dims.CellDim)

    def virtual_temperature(self):
        return self._get_field("virtual_temperature", dims.CellDim, dims.KDim)

    def zonal_wind(self):
        return self._get_field("u", dims.CellDim, dims.KDim)

    def meridional_wind(self):
        return self._get_field("v", dims.CellDim, dims.KDim)


class IconPrognosticsInitSavepoint(IconSavepoint):
    def exner_now(self):
        return self._get_field("exner_now", dims.CellDim, dims.KDim)

    def rho_now(self):
        return self._get_field("rho_now", dims.CellDim, dims.KDim)

    def vn_now(self):
        return self._get_field("vn_now", dims.EdgeDim, dims.KDim)

    def w_now(self):
        return self._get_field("w_now", dims.CellDim, dims.KHalfDim)

    def theta_v_now(self):
        return self._get_field("theta_v_now", dims.CellDim, dims.KDim)

    def tracer_now(self, ntracer: TracerIndex):
        return self._get_field_component("tracers_now", ntracer, (dims.CellDim, dims.KDim))


class IconGraupelSavepoint(IconSavepoint):
    def temperature(self):
        return self._get_field("temperature", dims.CellDim, dims.KDim)

    def pressure(self):
        return self._get_field("pressure", dims.CellDim, dims.KDim)

    def rho(self):
        return self._get_field("rho", dims.CellDim, dims.KDim)

    def tracer(self, ntracer: TracerIndex):
        return self._get_field_component("tracers", ntracer, (dims.CellDim, dims.KDim))

    def ddt_tend_t(self):
        return self._get_field("ddt_tend_t", dims.CellDim, dims.KDim)

    def ddt_tend_qv(self):
        return self._get_field("ddt_tend_qv", dims.CellDim, dims.KDim)

    def ddt_tend_qc(self):
        return self._get_field("ddt_tend_qc", dims.CellDim, dims.KDim)

    def ddt_tend_qi(self):
        return self._get_field("ddt_tend_qi", dims.CellDim, dims.KDim)

    def ddt_tend_qr(self):
        return self._get_field("ddt_tend_qr", dims.CellDim, dims.KDim)

    def ddt_tend_qs(self):
        return self._get_field("ddt_tend_qs", dims.CellDim, dims.KDim)

    def rain_flux(self):
        return self._get_field("rain_gsp_rate", dims.CellDim)

    def snow_flux(self):
        return self._get_field("snow_gsp_rate", dims.CellDim)

    def graupel_flux(self):
        return self._get_field("graupel_gsp_rate", dims.CellDim)

    def ice_flux(self):
        return self._get_field("ice_gsp_rate", dims.CellDim)

    def qv(self):
        return self.tracer(QV)

    def qc(self):
        return self.tracer(QC)

    def qi(self):
        return self.tracer(QI)

    def qr(self):
        return self.tracer(QR)

    def qs(self):
        return self.tracer(QS)

    def qg(self):
        return self.tracer(QG)

    def qnc(self):
        return self._get_field("qnc", dims.CellDim)

    def dtime(self):
        return self.serializer.read("dtime", self.savepoint).astype(wpfloat)[0]


class IconSatadExitSavepoint(IconSavepoint):
    def temperature(self) -> field.Field[qty.TemperatureOnCellK]:
        return self._get_typed_field("temperature", qty.TemperatureOnCellK)

    def tracer(self, ntracer: TracerIndex):
        return self._get_field_component("tracers", ntracer, (dims.CellDim, dims.KDim))

    def qv(self) -> field.Field[qty.QvOnCellK]:
        return self._get_typed_field_component("tracers", QV, qty.QvOnCellK)

    def qc(self) -> field.Field[qty.QcOnCellK]:
        return self._get_typed_field_component("tracers", QC, qty.QcOnCellK)

    def qi(self) -> field.Field[qty.QiOnCellK]:
        return self._get_typed_field_component("tracers", QI, qty.QiOnCellK)

    def qr(self) -> field.Field[qty.QrOnCellK]:
        return self._get_typed_field_component("tracers", QR, qty.QrOnCellK)

    def qs(self) -> field.Field[qty.QsOnCellK]:
        return self._get_typed_field_component("tracers", QS, qty.QsOnCellK)

    def qg(self) -> field.Field[qty.QgOnCellK]:
        return self._get_typed_field_component("tracers", QG, qty.QgOnCellK)

    def exner(self):
        return self._get_field("exner", dims.CellDim, dims.KDim)

    def virtual_temperature(self) -> field.Field[qty.VirtualTemperatureOnCellK]:
        return self._get_typed_field("virtual_temperature", qty.VirtualTemperatureOnCellK)

    def pressure(self) -> field.Field[qty.PressureOnCellK]:
        return self._get_typed_field("pressure", qty.PressureOnCellK)

    def pressure_ifc(self) -> field.Field[qty.PressureOnCellKHalf]:
        return self._get_typed_field("pressure_ifc", qty.PressureOnCellKHalf)

    def pressure_sfc(self):
        return self._get_field("pressure_sfc", dims.CellDim)


class IconSatadInitSavepoint(IconSatadExitSavepoint):
    def rho(self):
        return self._get_field("rho", dims.CellDim, dims.KDim)


class TopographySavepoint(IconSavepoint):
    def topo_c(self):
        return self._get_field("topography", dims.CellDim)

    def topo_smt_c(self):
        return self._get_field("smooth_topography", dims.CellDim)


class TmxInitSavepoint(IconSavepoint):
    """
    Static savepoint of the TMX (AES turbulent mixing) scheme.

    Written once at the initial time step of vdf Compute_diagnostics in mo_vdf_atmo.f90,
    after Smagorinsky_init has filled mix_len_sq and the Louis scaling factor.
    """

    def inv_ddqz_z_half(self):
        return self._get_field("inv_ddqz_z_half", dims.CellDim, dims.KHalfDim)

    def inv_ddqz_z_half_e(self):
        return self._get_field("inv_ddqz_z_half_e", dims.EdgeDim, dims.KHalfDim)

    def inv_ddqz_z_half_v(self):
        return self._get_field("inv_ddqz_z_half_v", dims.VertexDim, dims.KHalfDim)

    def inv_ddqz_z_full_e(self):
        return self._get_field("inv_ddqz_z_full_e", dims.EdgeDim, dims.KDim)

    def wgtfacq1_c(self):
        return self._get_field("wgtfacq1_c", dims.CellDim, dims.KDim)

    def wgtfacq1_e(self):
        return self._get_field("wgtfacq1_e", dims.EdgeDim, dims.KDim)

    def geopot_agl_ifc(self):
        return self._get_field("geopot_agl_ifc", dims.CellDim, dims.KHalfDim)

    def mix_len_sq(self):
        return self._get_field("mix_len_sq", dims.CellDim, dims.KHalfDim)

    def scaling_factor_louis(self):
        return self._get_field("scaling_factor_louis", dims.CellDim)


class TmxEntrySavepoint(IconSavepoint):
    """Savepoint at entry of vdf Compute in mo_vdf.f90 (inputs of the TMX scheme)."""

    def ta(self):
        return self._get_field("ta", dims.CellDim, dims.KDim)

    def ua(self):
        return self._get_field("ua", dims.CellDim, dims.KDim)

    def va(self):
        return self._get_field("va", dims.CellDim, dims.KDim)

    def wa(self):
        return self._get_field("wa", dims.CellDim, dims.KHalfDim)

    def qv(self):
        return self._get_field("qv", dims.CellDim, dims.KDim)

    def qc(self):
        return self._get_field("qc", dims.CellDim, dims.KDim)

    def qi(self):
        return self._get_field("qi", dims.CellDim, dims.KDim)

    def qr(self):
        return self._get_field("qr", dims.CellDim, dims.KDim)

    def qs(self):
        return self._get_field("qs", dims.CellDim, dims.KDim)

    def qg(self):
        return self._get_field("qg", dims.CellDim, dims.KDim)

    def rho(self):
        return self._get_field("rho", dims.CellDim, dims.KDim)

    def mair(self):
        return self._get_field("mair", dims.CellDim, dims.KDim)

    def tempv(self):
        return self._get_field("tempv", dims.CellDim, dims.KDim)

    def pres(self):
        return self._get_field("pres", dims.CellDim, dims.KDim)

    def cvair(self):
        return self._get_field("cvair", dims.CellDim, dims.KDim)

    def pres_ifc(self):
        return self._get_field("pres_ifc", dims.CellDim, dims.KHalfDim)


class TmxSurfaceFluxesSavepoint(IconSavepoint):
    """Savepoint after the surface model call in vdf Compute in mo_vdf.f90."""

    def evspsbl(self):
        return self._get_field("evspsbl", dims.CellDim)

    def hfss(self):
        return self._get_field("hfss", dims.CellDim)

    def tauu(self):
        return self._get_field("tauu", dims.CellDim)

    def tauv(self):
        return self._get_field("tauv", dims.CellDim)

    def q_snocpymlt(self):
        return self._get_field("q_snocpymlt", dims.CellDim)


class TmxDiagnosticsExitSavepoint(IconSavepoint):
    """Savepoint at exit of vdf Compute_diagnostics in mo_vdf_atmo.f90."""

    def theta_v(self):
        return self._get_field("theta_v", dims.CellDim, dims.KDim)

    def cptgz(self):
        return self._get_field("cptgz", dims.CellDim, dims.KDim)

    def ghf(self):
        return self._get_field("ghf", dims.CellDim, dims.KDim)

    def bruvais(self):
        return self._get_field("bruvais", dims.CellDim, dims.KHalfDim)

    def rho_ic(self):
        return self._get_field("rho_ic", dims.CellDim, dims.KHalfDim)

    def vn(self):
        return self._get_field("vn", dims.EdgeDim, dims.KDim)

    def u_vert(self):
        return self._get_field("u_vert", dims.VertexDim, dims.KDim)

    def v_vert(self):
        return self._get_field("v_vert", dims.VertexDim, dims.KDim)

    def w_vert(self):
        return self._get_field("w_vert", dims.VertexDim, dims.KHalfDim)

    def vn_ie(self):
        return self._get_field("vn_ie", dims.EdgeDim, dims.KHalfDim)

    def vt_ie(self):
        return self._get_field("vt_ie", dims.EdgeDim, dims.KHalfDim)

    def w_ie(self):
        return self._get_field("w_ie", dims.EdgeDim, dims.KHalfDim)

    def shear(self):
        return self._get_field("shear", dims.EdgeDim, dims.KDim)

    def div_of_stress(self):
        return self._get_field("div_of_stress", dims.EdgeDim, dims.KDim)

    def div_c(self):
        return self._get_field("div_c", dims.CellDim, dims.KDim)

    def mech_prod(self):
        return self._get_field("mech_prod", dims.CellDim, dims.KHalfDim)

    def km_ic(self):
        return self._get_field("km_ic", dims.CellDim, dims.KHalfDim)

    def kh_ic(self):
        return self._get_field("kh_ic", dims.CellDim, dims.KHalfDim)

    def km_c(self):
        return self._get_field("km_c", dims.CellDim, dims.KDim)

    def km_iv(self):
        return self._get_field("km_iv", dims.VertexDim, dims.KHalfDim)

    def km_ie(self):
        return self._get_field("km_ie", dims.EdgeDim, dims.KHalfDim)


class TmxHydroExitSavepoint(IconSavepoint):
    """Savepoint after Compute_diffusion_hydrometeors in mo_vdf.f90."""

    def tend_qv(self):
        return self._get_field("tend_qv", dims.CellDim, dims.KDim)

    def tend_qc(self):
        return self._get_field("tend_qc", dims.CellDim, dims.KDim)

    def tend_qi(self):
        return self._get_field("tend_qi", dims.CellDim, dims.KDim)

    def qv_new(self):
        return self._get_field("qv_new", dims.CellDim, dims.KDim)

    def qc_new(self):
        return self._get_field("qc_new", dims.CellDim, dims.KDim)

    def qi_new(self):
        return self._get_field("qi_new", dims.CellDim, dims.KDim)


class TmxTemperatureExitSavepoint(IconSavepoint):
    """Savepoint at exit of Compute_diffusion_temperature in mo_vdf.f90."""

    def energy(self):
        return self._get_field("energy", dims.CellDim, dims.KDim)

    def tend_ta(self):
        return self._get_field("tend_ta", dims.CellDim, dims.KDim)

    def ta_new(self):
        return self._get_field("ta_new", dims.CellDim, dims.KDim)


class TmxHorWindExitSavepoint(IconSavepoint):
    """Savepoint at exit of Compute_diffusion_hor_wind in mo_vdf.f90."""

    def tend_ua(self):
        return self._get_field("tend_ua", dims.CellDim, dims.KDim)

    def tend_va(self):
        return self._get_field("tend_va", dims.CellDim, dims.KDim)

    def ua_new(self):
        return self._get_field("ua_new", dims.CellDim, dims.KDim)

    def va_new(self):
        return self._get_field("va_new", dims.CellDim, dims.KDim)


class TmxVertWindExitSavepoint(IconSavepoint):
    """Savepoint at exit of Compute_diffusion_vert_wind in mo_vdf.f90."""

    def tend_wa(self):
        return self._get_field("tend_wa", dims.CellDim, dims.KHalfDim)

    def wa_new(self):
        return self._get_field("wa_new", dims.CellDim, dims.KHalfDim)


class TmxExitSavepoint(IconSavepoint):
    """Savepoint at exit of vdf Compute in mo_vdf.f90."""

    def tend_wa(self):
        return self._get_field("tend_wa", dims.CellDim, dims.KHalfDim)

    def tend_ta(self):
        return self._get_field("tend_ta", dims.CellDim, dims.KDim)

    def heating(self):
        return self._get_field("heating", dims.CellDim, dims.KDim)

    def dissip_ke(self):
        return self._get_field("dissip_ke", dims.CellDim, dims.KDim)

    def cptgzvi(self):
        return self._get_field("cptgzvi", dims.CellDim)

    def dissip_ke_vi(self):
        return self._get_field("dissip_ke_vi", dims.CellDim)

    def int_energy_vi(self):
        return self._get_field("int_energy_vi", dims.CellDim)

    def tend_int_energy_vi(self):
        return self._get_field("tend_int_energy_vi", dims.CellDim)

    def km(self):
        return self._get_field("km", dims.CellDim, dims.KDim)

    def kh(self):
        return self._get_field("kh", dims.CellDim, dims.KDim)

    def tend_qv(self):
        return self._get_field("tend_qv", dims.CellDim, dims.KDim)

    def tend_qc(self):
        return self._get_field("tend_qc", dims.CellDim, dims.KDim)

    def tend_qi(self):
        return self._get_field("tend_qi", dims.CellDim, dims.KDim)

    def tend_ua(self):
        return self._get_field("tend_ua", dims.CellDim, dims.KDim)

    def tend_va(self):
        return self._get_field("tend_va", dims.CellDim, dims.KDim)


class JsbachEntrySavepoint(IconSavepoint):
    """
    Savepoint before the first land task of a tile.

    It has the atmosphere, the parameters and the fields kept from the step before.
    """

    def a2l_dz_srf(self):
        return self._get_field("a2l_dz_srf", dims.CellDim)

    def a2l_lw_srf_down(self):
        return self._get_field("a2l_lw_srf_down", dims.CellDim)

    def a2l_press_air(self):
        return self._get_field("a2l_press_air", dims.CellDim)

    def a2l_press_srf(self):
        return self._get_field("a2l_press_srf", dims.CellDim)

    def a2l_q_air(self):
        return self._get_field("a2l_q_air", dims.CellDim)

    def a2l_rain(self):
        return self._get_field("a2l_rain", dims.CellDim)

    def a2l_rho_srf(self):
        return self._get_field("a2l_rho_srf", dims.CellDim)

    def a2l_snow(self):
        return self._get_field("a2l_snow", dims.CellDim)

    def a2l_swnir_srf_down(self):
        return self._get_field("a2l_swnir_srf_down", dims.CellDim)

    def a2l_swpar_srf_down(self):
        return self._get_field("a2l_swpar_srf_down", dims.CellDim)

    def a2l_swvis_srf_down(self):
        return self._get_field("a2l_swvis_srf_down", dims.CellDim)

    def a2l_t_air(self):
        return self._get_field("a2l_t_air", dims.CellDim)

    def a2l_wind_10m(self):
        return self._get_field("a2l_wind_10m", dims.CellDim)

    def a2l_wind_air(self):
        return self._get_field("a2l_wind_air", dims.CellDim)

    def hydro_bclapp(self):
        return self._get_field("hydro_bclapp", dims.CellDim)

    def hydro_fract_snow_soil(self):
        return self._get_field("hydro_fract_snow_soil", dims.CellDim)

    def hydro_hyd_cond_sat(self):
        return self._get_field("hydro_hyd_cond_sat", dims.CellDim)

    def hydro_ice_soil_sl(self):
        return self._get_field("hydro_ice_soil_sl", dims.CellDim, dims.KDim)

    def hydro_le_pc_remain(self):
        return self._get_field("hydro_le_pc_remain", dims.CellDim)

    def hydro_matric_pot(self):
        return self._get_field("hydro_matric_pot", dims.CellDim)

    def hydro_oro_stddev(self):
        return self._get_field("hydro_oro_stddev", dims.CellDim)

    def hydro_pore_size_index(self):
        return self._get_field("hydro_pore_size_index", dims.CellDim)

    def hydro_root_depth_sl(self):
        return self._get_field("hydro_root_depth_sl", dims.CellDim, dims.KDim)

    def hydro_snow_soil_dens(self):
        return self._get_field("hydro_snow_soil_dens", dims.CellDim)

    def hydro_soil_depth(self):
        return self._get_field("hydro_soil_depth", dims.CellDim)

    def hydro_soil_depth_sl(self):
        return self._get_field("hydro_soil_depth_sl", dims.CellDim, dims.KDim)

    def hydro_steepness(self):
        return self._get_field("hydro_steepness", dims.CellDim)

    def hydro_vol_field_cap(self):
        return self._get_field("hydro_vol_field_cap", dims.CellDim)

    def hydro_vol_p_wilt(self):
        return self._get_field("hydro_vol_p_wilt", dims.CellDim)

    def hydro_vol_porosity(self):
        return self._get_field("hydro_vol_porosity", dims.CellDim)

    def hydro_vol_wres(self):
        return self._get_field("hydro_vol_wres", dims.CellDim)

    def hydro_weq_glac(self):
        return self._get_field("hydro_weq_glac", dims.CellDim)

    def hydro_weq_snow_can(self):
        return self._get_field("hydro_weq_snow_can", dims.CellDim)

    def hydro_weq_snow_lice(self):
        return self._get_field("hydro_weq_snow_lice", dims.CellDim)

    def hydro_weq_snow_soil(self):
        return self._get_field("hydro_weq_snow_soil", dims.CellDim)

    def hydro_wtr_skin(self):
        return self._get_field("hydro_wtr_skin", dims.CellDim)

    def hydro_wtr_soil_pot_scool_sl(self):
        return self._get_field("hydro_wtr_soil_pot_scool_sl", dims.CellDim, dims.KDim)

    def hydro_wtr_soil_sl(self):
        return self._get_field("hydro_wtr_soil_sl", dims.CellDim, dims.KDim)

    def pheno_fract_forest(self):
        return self._get_field("pheno_fract_forest", dims.CellDim)

    def pheno_fract_fpc_max(self):
        return self._get_field("pheno_fract_fpc_max", dims.CellDim)

    def pheno_fract_fpc_mon(self):
        return self._get_field("pheno_fract_fpc_mon", dims.CellDim, dims.KDim)

    def pheno_lai_mon(self):
        return self._get_field("pheno_lai_mon", dims.CellDim, dims.KDim)

    def rad_alb_background(self):
        return self._get_field("rad_alb_background", dims.CellDim)

    def rad_alb_nir(self):
        return self._get_field("rad_alb_nir", dims.CellDim)

    def rad_alb_vis(self):
        return self._get_field("rad_alb_vis", dims.CellDim)

    def rad_albedo_lice(self):
        return self._get_field("rad_albedo_lice", dims.CellDim)

    def rad_albedo_lwtr(self):
        return self._get_field("rad_albedo_lwtr", dims.CellDim)

    def seb_depth_lice(self):
        return self._get_field("seb_depth_lice", dims.CellDim)

    def seb_fract_lice(self):
        return self._get_field("seb_fract_lice", dims.CellDim)

    def seb_hflx_cond_ice(self):
        return self._get_field("seb_hflx_cond_ice", dims.CellDim)

    def seb_hflx_form_ice(self):
        return self._get_field("seb_hflx_form_ice", dims.CellDim)

    def seb_hflx_melt_lice(self):
        return self._get_field("seb_hflx_melt_lice", dims.CellDim)

    def seb_latent_hflx_ice(self):
        return self._get_field("seb_latent_hflx_ice", dims.CellDim)

    def seb_latent_hflx_wtr(self):
        return self._get_field("seb_latent_hflx_wtr", dims.CellDim)

    def seb_sensible_hflx_ice(self):
        return self._get_field("seb_sensible_hflx_ice", dims.CellDim)

    def seb_sensible_hflx_wtr(self):
        return self._get_field("seb_sensible_hflx_wtr", dims.CellDim)

    def seb_t(self):
        return self._get_field("seb_t", dims.CellDim)

    def seb_t_lice(self):
        return self._get_field("seb_t_lice", dims.CellDim)

    def seb_t_lwtr(self):
        return self._get_field("seb_t_lwtr", dims.CellDim)

    def seb_t_unfilt(self):
        return self._get_field("seb_t_unfilt", dims.CellDim)

    def snow_depth_energy_dz(self):
        return self._get_field("snow_depth_energy_dz", dims.KDim)

    def soil_depth_energy_dz(self):
        return self._get_field("soil_depth_energy_dz", dims.KDim)

    def soil_depth_water_dz(self):
        return self._get_field("soil_depth_water_dz", dims.KDim)

    def sse_grnd_hflx(self):
        return self._get_field("sse_grnd_hflx", dims.CellDim)

    def sse_hcap_grnd(self):
        return self._get_field("sse_hcap_grnd", dims.CellDim)

    def sse_heat_cond(self):
        return self._get_field("sse_heat_cond", dims.CellDim)

    def sse_snow_depth_sl(self):
        return self._get_field("sse_snow_depth_sl", dims.CellDim, dims.KDim)

    def sse_t_snow(self):
        return self._get_field("sse_t_snow", dims.CellDim, dims.KDim)

    def sse_t_snow_acoef(self):
        return self._get_field("sse_t_snow_acoef", dims.CellDim, dims.KDim)

    def sse_t_snow_bcoef(self):
        return self._get_field("sse_t_snow_bcoef", dims.CellDim, dims.KDim)

    def sse_t_soil_acoef(self):
        return self._get_field("sse_t_soil_acoef", dims.CellDim, dims.KDim)

    def sse_t_soil_bcoef(self):
        return self._get_field("sse_t_soil_bcoef", dims.CellDim, dims.KDim)

    def sse_t_soil_sl(self):
        return self._get_field("sse_t_soil_sl", dims.CellDim, dims.KDim)

    def sse_vol_heat_cap(self):
        return self._get_field("sse_vol_heat_cap", dims.CellDim)

    def tile_fract(self):
        return self._get_field("tile_fract", dims.CellDim)

    def turb_fact_q_air(self):
        return self._get_field("turb_fact_q_air", dims.CellDim)

    def turb_fact_qsat_srf(self):
        return self._get_field("turb_fact_qsat_srf", dims.CellDim)

    def turb_fact_qsat_trans_srf(self):
        return self._get_field("turb_fact_qsat_trans_srf", dims.CellDim)

    def turb_rough_m(self):
        return self._get_field("turb_rough_m", dims.CellDim)


class JsbachInitEntrySavepoint(IconSavepoint):
    """Savepoint of the fields that the land reads from files."""

    def file_notsea(self):
        return self._get_field("file_notsea", dims.CellDim)

    def file_fract_land(self):
        return self._get_field("file_fract_land", dims.CellDim)

    def file_fract_lake(self):
        return self._get_field("file_fract_lake", dims.CellDim)

    def file_fract_glac(self):
        return self._get_field("file_fract_glac", dims.CellDim)

    def file_fract_veg(self):
        return self._get_field("file_fract_veg", dims.CellDim)

    def hydro_fr_sand(self):
        return self._get_field("hydro_fr_sand", dims.CellDim)

    def hydro_fr_silt(self):
        return self._get_field("hydro_fr_silt", dims.CellDim)

    def hydro_fr_clay(self):
        return self._get_field("hydro_fr_clay", dims.CellDim)

    def hydro_fr_sand_deep(self):
        return self._get_field("hydro_fr_sand_deep", dims.CellDim)

    def hydro_fr_silt_deep(self):
        return self._get_field("hydro_fr_silt_deep", dims.CellDim)

    def hydro_fr_clay_deep(self):
        return self._get_field("hydro_fr_clay_deep", dims.CellDim)

    def hydro_ifs_smi_sl(self):
        return self._get_field("hydro_ifs_smi_sl", dims.CellDim, dims.KDim)

    def hydro_ifs_weq_snow(self):
        return self._get_field("hydro_ifs_weq_snow", dims.CellDim)

    def hydro_oro_stddev(self):
        return self._get_field("hydro_oro_stddev", dims.CellDim)

    def hydro_root_depth(self):
        return self._get_field("hydro_root_depth", dims.CellDim)

    def hydro_soil_depth(self):
        return self._get_field("hydro_soil_depth", dims.CellDim)

    def pheno_fract_forest(self):
        return self._get_field("pheno_fract_forest", dims.CellDim)

    def pheno_fract_fpc_max(self):
        return self._get_field("pheno_fract_fpc_max", dims.CellDim)

    def pheno_fract_fpc_mon(self):
        return self._get_field("pheno_fract_fpc_mon", dims.CellDim, dims.KDim)

    def pheno_lai_mon(self):
        return self._get_field("pheno_lai_mon", dims.CellDim, dims.KDim)

    def rad_alb_background(self):
        return self._get_field("rad_alb_background", dims.CellDim)

    def sse_ifs_tsoil(self):
        return self._get_field("sse_ifs_tsoil", dims.CellDim, dims.KDim)

    def turb_rough_m(self):
        return self._get_field("turb_rough_m", dims.CellDim)


class JsbachInitExitSavepoint(JsbachEntrySavepoint):
    """Savepoint after the initialization. It has the fields of the entry except the atmosphere."""


class JsbachSurfaceRadiationExitSavepoint(IconSavepoint):
    """Savepoint after the surface radiation task of a tile."""

    def rad_rad_net_lice(self):
        return self._get_field("rad_rad_net_lice", dims.CellDim)

    def rad_rad_net_lwtr(self):
        return self._get_field("rad_rad_net_lwtr", dims.CellDim)

    def rad_rad_srf_net(self):
        return self._get_field("rad_rad_srf_net", dims.CellDim)


class JsbachPhenologyExitSavepoint(IconSavepoint):
    """Savepoint after the phenology task of a tile."""

    def pheno_fract_fpc(self):
        return self._get_field("pheno_fract_fpc", dims.CellDim)

    def pheno_lai(self):
        return self._get_field("pheno_lai", dims.CellDim)


class JsbachSurfaceLayerExitSavepoint(IconSavepoint):
    """Savepoint after the surface layer task of a tile."""

    def turb_ch(self):
        return self._get_field("turb_ch", dims.CellDim)

    def turb_interp_fac_10m(self):
        return self._get_field("turb_interp_fac_10m", dims.CellDim)

    def turb_interp_fac_2m(self):
        return self._get_field("turb_interp_fac_2m", dims.CellDim)

    def turb_kh(self):
        return self._get_field("turb_kh", dims.CellDim)

    def turb_km(self):
        return self._get_field("turb_km", dims.CellDim)

    def turb_rough_h(self):
        return self._get_field("turb_rough_h", dims.CellDim)

    def turb_rough_h_star(self):
        return self._get_field("turb_rough_h_star", dims.CellDim)

    def turb_rough_m(self):
        return self._get_field("turb_rough_m", dims.CellDim)

    def turb_rough_m_star(self):
        return self._get_field("turb_rough_m_star", dims.CellDim)


class JsbachWetFractionsExitSavepoint(IconSavepoint):
    """Savepoint after the wet fractions task of a tile."""

    def hydro_fract_skin(self):
        return self._get_field("hydro_fract_skin", dims.CellDim)

    def hydro_fract_snow(self):
        return self._get_field("hydro_fract_snow", dims.CellDim)

    def hydro_fract_snow_can(self):
        return self._get_field("hydro_fract_snow_can", dims.CellDim)

    def hydro_fract_snow_lice(self):
        return self._get_field("hydro_fract_snow_lice", dims.CellDim)

    def hydro_fract_snow_soil(self):
        return self._get_field("hydro_fract_snow_soil", dims.CellDim)

    def hydro_fract_wet(self):
        return self._get_field("hydro_fract_wet", dims.CellDim)


class JsbachSoilPropertiesExitSavepoint(IconSavepoint):
    """Savepoint after the soil properties task of a tile."""

    def hydro_bclapp_sl(self):
        return self._get_field("hydro_bclapp_sl", dims.CellDim, dims.KDim)

    def hydro_hyd_cond_sat_sl(self):
        return self._get_field("hydro_hyd_cond_sat_sl", dims.CellDim, dims.KDim)

    def hydro_matric_pot_sl(self):
        return self._get_field("hydro_matric_pot_sl", dims.CellDim, dims.KDim)

    def hydro_pore_size_index_sl(self):
        return self._get_field("hydro_pore_size_index_sl", dims.CellDim, dims.KDim)

    def hydro_vol_field_cap_sl(self):
        return self._get_field("hydro_vol_field_cap_sl", dims.CellDim, dims.KDim)

    def hydro_vol_p_wilt_sl(self):
        return self._get_field("hydro_vol_p_wilt_sl", dims.CellDim, dims.KDim)

    def hydro_vol_porosity_sl(self):
        return self._get_field("hydro_vol_porosity_sl", dims.CellDim, dims.KDim)

    def hydro_vol_wres_sl(self):
        return self._get_field("hydro_vol_wres_sl", dims.CellDim, dims.KDim)


class JsbachEnergyBalanceExitSavepoint(IconSavepoint):
    """Savepoint after the energy balance task of a tile."""

    def hydro_weq_snow_lice(self):
        return self._get_field("hydro_weq_snow_lice", dims.CellDim)

    def seb_depth_lice(self):
        return self._get_field("seb_depth_lice", dims.CellDim)

    def seb_fract_lice(self):
        return self._get_field("seb_fract_lice", dims.CellDim)

    def seb_hflx_cond_ice(self):
        return self._get_field("seb_hflx_cond_ice", dims.CellDim)

    def seb_hflx_form_ice(self):
        return self._get_field("seb_hflx_form_ice", dims.CellDim)

    def seb_hflx_melt_lice(self):
        return self._get_field("seb_hflx_melt_lice", dims.CellDim)

    def seb_le_phase_change(self):
        return self._get_field("seb_le_phase_change", dims.CellDim)

    def seb_qsat_lice(self):
        return self._get_field("seb_qsat_lice", dims.CellDim)

    def seb_qsat_lwtr(self):
        return self._get_field("seb_qsat_lwtr", dims.CellDim)

    def seb_qsat_star(self):
        return self._get_field("seb_qsat_star", dims.CellDim)

    def seb_s_lice(self):
        return self._get_field("seb_s_lice", dims.CellDim)

    def seb_s_lwtr(self):
        return self._get_field("seb_s_lwtr", dims.CellDim)

    def seb_s_star(self):
        return self._get_field("seb_s_star", dims.CellDim)

    def seb_t(self):
        return self._get_field("seb_t", dims.CellDim)

    def seb_t_eff4(self):
        return self._get_field("seb_t_eff4", dims.CellDim)

    def seb_t_lice(self):
        return self._get_field("seb_t_lice", dims.CellDim)

    def seb_t_lwtr(self):
        return self._get_field("seb_t_lwtr", dims.CellDim)

    def seb_t_rad4(self):
        return self._get_field("seb_t_rad4", dims.CellDim)

    def seb_t_srf(self):
        return self._get_field("seb_t_srf", dims.CellDim)

    def seb_t_unfilt(self):
        return self._get_field("seb_t_unfilt", dims.CellDim)

    def turb_interp_fac_tsfc(self):
        return self._get_field("turb_interp_fac_tsfc", dims.CellDim)


class JsbachEvaporationExitSavepoint(IconSavepoint):
    """Savepoint after the evaporation task of a tile."""

    def hydro_evapo_ice(self):
        return self._get_field("hydro_evapo_ice", dims.CellDim)

    def hydro_evapo_wtr(self):
        return self._get_field("hydro_evapo_wtr", dims.CellDim)

    def hydro_evapopot(self):
        return self._get_field("hydro_evapopot", dims.CellDim)

    def hydro_evapotrans(self):
        return self._get_field("hydro_evapotrans", dims.CellDim)

    def hydro_transpiration(self):
        return self._get_field("hydro_transpiration", dims.CellDim)


class JsbachHeatFluxesExitSavepoint(IconSavepoint):
    """Savepoint after the heat fluxes task of a tile."""

    def seb_latent_hflx(self):
        return self._get_field("seb_latent_hflx", dims.CellDim)

    def seb_latent_hflx_ice(self):
        return self._get_field("seb_latent_hflx_ice", dims.CellDim)

    def seb_latent_hflx_wtr(self):
        return self._get_field("seb_latent_hflx_wtr", dims.CellDim)

    def seb_sensible_hflx(self):
        return self._get_field("seb_sensible_hflx", dims.CellDim)

    def seb_sensible_hflx_ice(self):
        return self._get_field("seb_sensible_hflx_ice", dims.CellDim)

    def seb_sensible_hflx_wtr(self):
        return self._get_field("seb_sensible_hflx_wtr", dims.CellDim)


class JsbachSurfaceHydrologyExitSavepoint(IconSavepoint):
    """Savepoint after the surface hydrology task of a tile."""

    def hydro_drainage(self):
        return self._get_field("hydro_drainage", dims.CellDim)

    def hydro_evapo_deficit(self):
        return self._get_field("hydro_evapo_deficit", dims.CellDim)

    def hydro_evapotrans_soil(self):
        return self._get_field("hydro_evapotrans_soil", dims.CellDim)

    def hydro_infilt(self):
        return self._get_field("hydro_infilt", dims.CellDim)

    def hydro_le_pc_remain(self):
        return self._get_field("hydro_le_pc_remain", dims.CellDim)

    def hydro_q_snocpymlt(self):
        return self._get_field("hydro_q_snocpymlt", dims.CellDim)

    def hydro_runoff(self):
        return self._get_field("hydro_runoff", dims.CellDim)

    def hydro_snow_soil_dens(self):
        return self._get_field("hydro_snow_soil_dens", dims.CellDim)

    def hydro_weq_glac(self):
        return self._get_field("hydro_weq_glac", dims.CellDim)

    def hydro_weq_snow_can(self):
        return self._get_field("hydro_weq_snow_can", dims.CellDim)

    def hydro_weq_snow_soil(self):
        return self._get_field("hydro_weq_snow_soil", dims.CellDim)

    def hydro_wtr_skin(self):
        return self._get_field("hydro_wtr_skin", dims.CellDim)


class JsbachSoilEnergyExitSavepoint(IconSavepoint):
    """Savepoint after the soil energy task of a tile."""

    def hydro_ice_soil_sl(self):
        return self._get_field("hydro_ice_soil_sl", dims.CellDim, dims.KDim)

    def hydro_le_pc_remain(self):
        return self._get_field("hydro_le_pc_remain", dims.CellDim)

    def hydro_wtr_soil_pot_scool_sl(self):
        return self._get_field("hydro_wtr_soil_pot_scool_sl", dims.CellDim, dims.KDim)

    def hydro_wtr_soil_sl(self):
        return self._get_field("hydro_wtr_soil_sl", dims.CellDim, dims.KDim)

    def sse_grnd_hflx(self):
        return self._get_field("sse_grnd_hflx", dims.CellDim)

    def sse_hcap_grnd(self):
        return self._get_field("sse_hcap_grnd", dims.CellDim)

    def sse_heat_cond_sl(self):
        return self._get_field("sse_heat_cond_sl", dims.CellDim, dims.KDim)

    def sse_heat_cond_snow(self):
        return self._get_field("sse_heat_cond_snow", dims.CellDim)

    def sse_snow_depth_sl(self):
        return self._get_field("sse_snow_depth_sl", dims.CellDim, dims.KDim)

    def sse_t_snow(self):
        return self._get_field("sse_t_snow", dims.CellDim, dims.KDim)

    def sse_t_snow_acoef(self):
        return self._get_field("sse_t_snow_acoef", dims.CellDim, dims.KDim)

    def sse_t_snow_bcoef(self):
        return self._get_field("sse_t_snow_bcoef", dims.CellDim, dims.KDim)

    def sse_t_soil_acoef(self):
        return self._get_field("sse_t_soil_acoef", dims.CellDim, dims.KDim)

    def sse_t_soil_bcoef(self):
        return self._get_field("sse_t_soil_bcoef", dims.CellDim, dims.KDim)

    def sse_t_soil_sl(self):
        return self._get_field("sse_t_soil_sl", dims.CellDim, dims.KDim)

    def sse_vol_heat_cap_sl(self):
        return self._get_field("sse_vol_heat_cap_sl", dims.CellDim, dims.KDim)

    def sse_vol_heat_cap_snow(self):
        return self._get_field("sse_vol_heat_cap_snow", dims.CellDim)


class JsbachSoilHydrologyExitSavepoint(IconSavepoint):
    """Savepoint after the soil hydrology task of a tile."""

    def hydro_drainage(self):
        return self._get_field("hydro_drainage", dims.CellDim)

    def hydro_evapo_deficit(self):
        return self._get_field("hydro_evapo_deficit", dims.CellDim)

    def hydro_ice_soil_sl(self):
        return self._get_field("hydro_ice_soil_sl", dims.CellDim, dims.KDim)

    def hydro_infilt(self):
        return self._get_field("hydro_infilt", dims.CellDim)

    def hydro_runoff(self):
        return self._get_field("hydro_runoff", dims.CellDim)

    def hydro_wtr_soil_sl(self):
        return self._get_field("hydro_wtr_soil_sl", dims.CellDim, dims.KDim)

    def hydro_wtr_soilhyd_res(self):
        return self._get_field("hydro_wtr_soilhyd_res", dims.CellDim)


class JsbachCanopyExitSavepoint(IconSavepoint):
    """Savepoint after the canopy task of a tile."""

    def hydro_canopy_cond_limited(self):
        return self._get_field("hydro_canopy_cond_limited", dims.CellDim)

    def hydro_canopy_cond_unlimited(self):
        return self._get_field("hydro_canopy_cond_unlimited", dims.CellDim)

    def hydro_water_stress(self):
        return self._get_field("hydro_water_stress", dims.CellDim)

    def hydro_wtr_rootzone_avail(self):
        return self._get_field("hydro_wtr_rootzone_avail", dims.CellDim)

    def hydro_wtr_rootzone_avail_max(self):
        return self._get_field("hydro_wtr_rootzone_avail_max", dims.CellDim)

    def turb_fact_q_air(self):
        return self._get_field("turb_fact_q_air", dims.CellDim)

    def turb_fact_qsat_srf(self):
        return self._get_field("turb_fact_qsat_srf", dims.CellDim)

    def turb_fact_qsat_trans_srf(self):
        return self._get_field("turb_fact_qsat_trans_srf", dims.CellDim)


class JsbachAlbedoExitSavepoint(IconSavepoint):
    """Savepoint after the albedo task of a tile."""

    def rad_alb_nir(self):
        return self._get_field("rad_alb_nir", dims.CellDim)

    def rad_alb_vis(self):
        return self._get_field("rad_alb_vis", dims.CellDim)

    def rad_albedo_lice(self):
        return self._get_field("rad_albedo_lice", dims.CellDim)

    def rad_albedo_lwtr(self):
        return self._get_field("rad_albedo_lwtr", dims.CellDim)


class JsbachTemperatureExitSavepoint(IconSavepoint):
    """Savepoint after the temperature task of a tile."""

    def seb_t(self):
        return self._get_field("seb_t", dims.CellDim)

    def seb_t_rad4(self):
        return self._get_field("seb_t_rad4", dims.CellDim)


class JsbachExitSavepoint(IconSavepoint):
    """
    Savepoint after the last land task.

    The leaf tiles have the kept fields, the box tile the averages over the leaf tiles.
    """

    def hydro_drainage(self):
        return self._get_field("hydro_drainage", dims.CellDim)

    def hydro_evapotrans(self):
        return self._get_field("hydro_evapotrans", dims.CellDim)

    def hydro_fract_snow_soil(self):
        return self._get_field("hydro_fract_snow_soil", dims.CellDim)

    def hydro_ice_soil_sl(self):
        return self._get_field("hydro_ice_soil_sl", dims.CellDim, dims.KDim)

    def hydro_le_pc_remain(self):
        return self._get_field("hydro_le_pc_remain", dims.CellDim)

    def hydro_q_snocpymlt(self):
        return self._get_field("hydro_q_snocpymlt", dims.CellDim)

    def hydro_runoff(self):
        return self._get_field("hydro_runoff", dims.CellDim)

    def hydro_snow_soil_dens(self):
        return self._get_field("hydro_snow_soil_dens", dims.CellDim)

    def hydro_weq_glac(self):
        return self._get_field("hydro_weq_glac", dims.CellDim)

    def hydro_weq_snow_can(self):
        return self._get_field("hydro_weq_snow_can", dims.CellDim)

    def hydro_weq_snow_lice(self):
        return self._get_field("hydro_weq_snow_lice", dims.CellDim)

    def hydro_weq_snow_soil(self):
        return self._get_field("hydro_weq_snow_soil", dims.CellDim)

    def hydro_wtr_skin(self):
        return self._get_field("hydro_wtr_skin", dims.CellDim)

    def hydro_wtr_soil_pot_scool_sl(self):
        return self._get_field("hydro_wtr_soil_pot_scool_sl", dims.CellDim, dims.KDim)

    def hydro_wtr_soil_sl(self):
        return self._get_field("hydro_wtr_soil_sl", dims.CellDim, dims.KDim)

    def rad_alb_nir(self):
        return self._get_field("rad_alb_nir", dims.CellDim)

    def rad_alb_vis(self):
        return self._get_field("rad_alb_vis", dims.CellDim)

    def rad_albedo_lice(self):
        return self._get_field("rad_albedo_lice", dims.CellDim)

    def rad_albedo_lwtr(self):
        return self._get_field("rad_albedo_lwtr", dims.CellDim)

    def seb_depth_lice(self):
        return self._get_field("seb_depth_lice", dims.CellDim)

    def seb_fract_lice(self):
        return self._get_field("seb_fract_lice", dims.CellDim)

    def seb_hflx_cond_ice(self):
        return self._get_field("seb_hflx_cond_ice", dims.CellDim)

    def seb_hflx_form_ice(self):
        return self._get_field("seb_hflx_form_ice", dims.CellDim)

    def seb_hflx_melt_lice(self):
        return self._get_field("seb_hflx_melt_lice", dims.CellDim)

    def seb_latent_hflx(self):
        return self._get_field("seb_latent_hflx", dims.CellDim)

    def seb_latent_hflx_ice(self):
        return self._get_field("seb_latent_hflx_ice", dims.CellDim)

    def seb_latent_hflx_wtr(self):
        return self._get_field("seb_latent_hflx_wtr", dims.CellDim)

    def seb_qsat_star(self):
        return self._get_field("seb_qsat_star", dims.CellDim)

    def seb_sensible_hflx(self):
        return self._get_field("seb_sensible_hflx", dims.CellDim)

    def seb_sensible_hflx_ice(self):
        return self._get_field("seb_sensible_hflx_ice", dims.CellDim)

    def seb_sensible_hflx_wtr(self):
        return self._get_field("seb_sensible_hflx_wtr", dims.CellDim)

    def seb_t(self):
        return self._get_field("seb_t", dims.CellDim)

    def seb_t_eff4(self):
        return self._get_field("seb_t_eff4", dims.CellDim)

    def seb_t_lice(self):
        return self._get_field("seb_t_lice", dims.CellDim)

    def seb_t_lwtr(self):
        return self._get_field("seb_t_lwtr", dims.CellDim)

    def seb_t_rad4(self):
        return self._get_field("seb_t_rad4", dims.CellDim)

    def seb_t_unfilt(self):
        return self._get_field("seb_t_unfilt", dims.CellDim)

    def sse_grnd_hflx(self):
        return self._get_field("sse_grnd_hflx", dims.CellDim)

    def sse_hcap_grnd(self):
        return self._get_field("sse_hcap_grnd", dims.CellDim)

    def sse_snow_depth_sl(self):
        return self._get_field("sse_snow_depth_sl", dims.CellDim, dims.KDim)

    def sse_t_snow(self):
        return self._get_field("sse_t_snow", dims.CellDim, dims.KDim)

    def sse_t_snow_acoef(self):
        return self._get_field("sse_t_snow_acoef", dims.CellDim, dims.KDim)

    def sse_t_snow_bcoef(self):
        return self._get_field("sse_t_snow_bcoef", dims.CellDim, dims.KDim)

    def sse_t_soil_acoef(self):
        return self._get_field("sse_t_soil_acoef", dims.CellDim, dims.KDim)

    def sse_t_soil_bcoef(self):
        return self._get_field("sse_t_soil_bcoef", dims.CellDim, dims.KDim)

    def sse_t_soil_sl(self):
        return self._get_field("sse_t_soil_sl", dims.CellDim, dims.KDim)

    def turb_fact_q_air(self):
        return self._get_field("turb_fact_q_air", dims.CellDim)

    def turb_fact_qsat_srf(self):
        return self._get_field("turb_fact_qsat_srf", dims.CellDim)

    def turb_fact_qsat_trans_srf(self):
        return self._get_field("turb_fact_qsat_trans_srf", dims.CellDim)

    def turb_interp_fac_10m(self):
        return self._get_field("turb_interp_fac_10m", dims.CellDim)

    def turb_interp_fac_2m(self):
        return self._get_field("turb_interp_fac_2m", dims.CellDim)

    def turb_interp_fac_tsfc(self):
        return self._get_field("turb_interp_fac_tsfc", dims.CellDim)

    def turb_kh(self):
        return self._get_field("turb_kh", dims.CellDim)

    def turb_km(self):
        return self._get_field("turb_km", dims.CellDim)

    def turb_rough_h(self):
        return self._get_field("turb_rough_h", dims.CellDim)

    def turb_rough_m(self):
        return self._get_field("turb_rough_m", dims.CellDim)


class IconTimeStepExitSavepoint(IconSavepoint):
    """End-of-timestep prognostic state, written in perform_nh_timeloop right after
    integrate_nh returns: all physics tendencies applied, time levels swapped."""

    def vn(self):
        return self._get_field("vn", dims.EdgeDim, dims.KDim)

    def w(self):
        return self._get_field("w", dims.CellDim, dims.KHalfDim)

    def rho(self):
        return self._get_field("rho", dims.CellDim, dims.KDim)

    def exner(self):
        return self._get_field("exner", dims.CellDim, dims.KDim)

    def theta_v(self):
        return self._get_field("theta_v", dims.CellDim, dims.KDim)

    def tracer(self, ntracer: TracerIndex):
        return self._get_field_component("tracers", ntracer, (dims.CellDim, dims.KDim))

    def qv(self):
        return self.tracer(QV)

    def qc(self):
        return self.tracer(QC)

    def qi(self):
        return self.tracer(QI)

    def qr(self):
        return self.tracer(QR)

    def qs(self):
        return self.tracer(QS)

    def qg(self):
        return self.tracer(QG)


class IconMuphysSavepoint(IconSavepoint):
    """Common fields of the aes-graupel-init/exit savepoints written around the mig
    block (cloud_mig = satad + graupel + satad) in aes_phy_main. tend_ta/tend_tracers
    are the prm_tend accumulators: exit minus init isolates the mig contribution."""

    def temperature(self) -> field.Field[qty.TemperatureOnCellK]:
        return self._get_typed_field("temperature", qty.TemperatureOnCellK)

    def tracer(self, ntracer: TracerIndex):
        return self._get_field_component("tracers", ntracer, (dims.CellDim, dims.KDim))

    def tend_ta(self):
        return self._get_field("tend_ta", dims.CellDim, dims.KDim)

    def tend_tracer(self, ntracer: TracerIndex):
        return self._get_field_component("tend_tracers", ntracer, (dims.CellDim, dims.KDim))

    def qv(self) -> field.Field[qty.QvOnCellK]:
        return self._get_typed_field_component("tracers", QV, qty.QvOnCellK)

    def qc(self) -> field.Field[qty.QcOnCellK]:
        return self._get_typed_field_component("tracers", QC, qty.QcOnCellK)

    def qi(self) -> field.Field[qty.QiOnCellK]:
        return self._get_typed_field_component("tracers", QI, qty.QiOnCellK)

    def qr(self) -> field.Field[qty.QrOnCellK]:
        return self._get_typed_field_component("tracers", QR, qty.QrOnCellK)

    def qs(self) -> field.Field[qty.QsOnCellK]:
        return self._get_typed_field_component("tracers", QS, qty.QsOnCellK)

    def qg(self) -> field.Field[qty.QgOnCellK]:
        return self._get_typed_field_component("tracers", QG, qty.QgOnCellK)


class IconMuphysInitSavepoint(IconMuphysSavepoint):
    def dz(self):
        return self._get_field("dz", dims.CellDim, dims.KDim)

    def rho(self) -> field.Field[qty.RhoOnCellK]:
        return self._get_typed_field("rho", qty.RhoOnCellK)

    def pressure(self) -> field.Field[qty.PressureOnCellK]:
        return self._get_typed_field("pressure", qty.PressureOnCellK)

    def dtime(self):
        return self.serializer.read("dtime", self.savepoint)[0]

    def jks_cloudy(self):
        return int(self.serializer.read("jks_cloudy", self.savepoint)[0])


class IconMuphysExitSavepoint(IconMuphysSavepoint):
    def rsfl(self):
        # surface rain rate
        return self._get_field("rsfl", dims.CellDim)

    def ssfl(self):
        # surface frozen precip rate: ice + snow + graupel
        return self._get_field("ssfl", dims.CellDim)

    def pr(self):
        # total surface precip rate
        return self._get_field("pr", dims.CellDim)

    def ufcs(self):
        # surface precip energy flux
        return self._get_field("ufcs", dims.CellDim)


class IconSerialDataProvider:
    def __init__(
        self,
        *,
        allocator: gtx_typing.Allocator | None,
        fname_prefix,
        path=".",
        do_print=False,
        mpi_rank=0,
    ):
        self.rank = mpi_rank
        self.serializer: serialbox.Serializer = None
        self.file_path: str = path
        self.fname = f"{fname_prefix}_rank{self.rank!s}"
        self.log = logging.getLogger(__name__)
        self._init_serializer(do_print)
        self.allocator = allocator

    def _init_serializer(self, do_print: bool):
        if not self.fname:
            self.log.warning(" WARNING: no filename! closing serializer")
        self.serializer = serialbox.Serializer(
            serialbox.OpenModeKind.Read, self.file_path, self.fname
        )
        if do_print:
            self.print_info()

    def print_info(self):
        self.log.info(f"SAVEPOINTS: {self.serializer.savepoint_list()}")
        self.log.info(f"FIELDNAMES: {self.serializer.fieldnames()}")

    @functools.cached_property
    def grid_size(self):
        sp = self._get_icon_grid_savepoint()
        grid_sizes = {
            dims.CellDim: self.serializer.read("num_cells", savepoint=sp).astype(gtx.int32)[0],
            dims.EdgeDim: self.serializer.read("num_edges", savepoint=sp).astype(gtx.int32)[0],
            dims.VertexDim: self.serializer.read("num_vert", savepoint=sp).astype(gtx.int32)[0],
            dims.KDim: sp.metainfo.to_dict()["nlev"],
        }
        return grid_sizes

    def from_savepoint_grid(self, grid_id: str, grid_params: icon.GridParams) -> IconGridSavepoint:
        savepoint = self._get_icon_grid_savepoint()
        return IconGridSavepoint(
            sp=savepoint,
            ser=self.serializer,
            grid_id=grid_id,
            size=self.grid_size,
            grid_params=grid_params,
            allocator=self.allocator,
        )

    def _get_icon_grid_savepoint(self):
        savepoint = self.serializer.savepoint["icon-grid"].id[1].as_savepoint()
        return savepoint

    def from_savepoint_diffusion_init(
        self,
        linit: bool,
        date: str,
    ) -> IconDiffusionInitSavepoint:
        savepoint = (
            self.serializer.savepoint["diffusion-init"].linit[linit].date[date].as_savepoint()
        )
        return IconDiffusionInitSavepoint(
            savepoint, self.serializer, size=self.grid_size, allocator=self.allocator
        )

    def from_savepoint_velocity_init(
        self, istep: int, date: str, substep: int
    ) -> IconVelocityInitSavepoint:
        savepoint = (
            self.serializer.savepoint["velocity-tendencies-init"]
            .istep[istep]
            .date[date]
            .dyn_timestep[substep]
            .as_savepoint()
        )
        return IconVelocityInitSavepoint(
            savepoint, self.serializer, size=self.grid_size, allocator=self.allocator
        )

    def from_savepoint_nonhydro_init(
        self, istep: int, date: str, substep: int
    ) -> IconNonHydroInitSavepoint:
        savepoint = (
            self.serializer.savepoint["solve-nonhydro-init"]
            .istep[istep]
            .date[date]
            .dyn_timestep[substep]
            .as_savepoint()
        )
        return IconNonHydroInitSavepoint(
            savepoint, self.serializer, size=self.grid_size, allocator=self.allocator
        )

    def from_savepoint_compute_edge_diagnostics_for_dycore_and_update_vn_init(
        self, istep: int, date: str, substep: int
    ) -> NonHydroInitEdgeDiagnosticsUpdateVnSavepoint:
        savepoint = (
            self.serializer.savepoint["solve-nonhydro-14to28-init_1to13-exit"]
            .istep[istep]
            .date[date]
            .dyn_timestep[substep]
            .as_savepoint()
        )
        return NonHydroInitEdgeDiagnosticsUpdateVnSavepoint(
            savepoint, self.serializer, size=self.grid_size, allocator=self.allocator
        )

    def from_savepoint_vertically_implicit_dycore_solver_init(
        self, istep: int, date: str, substep: int
    ) -> NonHydroInitVerticallyImplicitSolverSavepoint:
        savepoint = (
            self.serializer.savepoint["solve-nonhydro-41to60-init"]
            .istep[istep]
            .date[date]
            .dyn_timestep[substep]
            .as_savepoint()
        )
        return NonHydroInitVerticallyImplicitSolverSavepoint(
            savepoint, self.serializer, size=self.grid_size, allocator=self.allocator
        )

    def from_savepoint_30_to_38_init(
        self, istep: int, date: str, substep: int
    ) -> IconDycoreInit30To38Savepoint:
        savepoint = (
            self.serializer.savepoint["solve-nonhydro-30to38-init"]
            .istep[istep]
            .date[date]
            .dyn_timestep[substep]
            .as_savepoint()
        )
        return IconDycoreInit30To38Savepoint(
            savepoint, self.serializer, size=self.grid_size, allocator=self.allocator
        )

    def from_interpolation_savepoint(self) -> InterpolationSavepoint:
        savepoint = self.serializer.savepoint["interpolation-state"].as_savepoint()
        return InterpolationSavepoint(
            savepoint, self.serializer, size=self.grid_size, allocator=self.allocator
        )

    def from_metrics_savepoint(self) -> MetricSavepoint:
        savepoint = self.serializer.savepoint["metric-state"].as_savepoint()
        return MetricSavepoint(
            savepoint, self.serializer, size=self.grid_size, allocator=self.allocator
        )

    def from_topography_savepoint(self) -> TopographySavepoint:
        savepoint = self.serializer.savepoint["smooth-topo-savepoint"].as_savepoint()
        return TopographySavepoint(
            savepoint, self.serializer, size=self.grid_size, allocator=self.allocator
        )

    def from_advection_init_savepoint(self, size: dict, date: str) -> AdvectionInitSavepoint:
        savepoint = self.serializer.savepoint["advection-init"].id[1].date[date].as_savepoint()
        return AdvectionInitSavepoint(
            savepoint, self.serializer, size=size, allocator=self.allocator
        )

    def from_advection_exit_savepoint(self, size: dict, date: str) -> AdvectionExitSavepoint:
        savepoint = self.serializer.savepoint["advection-exit"].id[1].date[date].as_savepoint()
        return AdvectionExitSavepoint(
            savepoint, self.serializer, size=size, allocator=self.allocator
        )

    def from_savepoint_diffusion_exit(self, linit: bool, date: str) -> IconDiffusionExitSavepoint:
        savepoint = (
            self.serializer.savepoint["diffusion-exit"].linit[linit].date[date].as_savepoint()
        )
        return IconDiffusionExitSavepoint(
            savepoint, self.serializer, size=self.grid_size, allocator=self.allocator
        )

    def from_savepoint_velocity_exit(
        self, istep: int, date: str, substep: int
    ) -> IconVelocityExitSavepoint:
        savepoint = (
            self.serializer.savepoint["velocity-tendencies-exit"]
            .istep[istep]
            .date[date]
            .dyn_timestep[substep]
            .as_savepoint()
        )
        return IconVelocityExitSavepoint(
            savepoint, self.serializer, size=self.grid_size, allocator=self.allocator
        )

    def from_savepoint_30_to_38_exit(
        self, istep: int, date: str, substep: int
    ) -> IconDycoreExit30To38Savepoint:
        savepoint = (
            self.serializer.savepoint["solve-nonhydro-30to38-exit"]
            .istep[istep]
            .date[date]
            .dyn_timestep[substep]
            .as_savepoint()
        )
        return IconDycoreExit30To38Savepoint(
            savepoint, self.serializer, size=self.grid_size, allocator=self.allocator
        )

    def from_savepoint_nonhydro_exit(
        self, istep: int, date: str, substep: int
    ) -> IconNonHydroExitSavepoint:
        savepoint = (
            self.serializer.savepoint["solve-nonhydro-exit"]
            .istep[istep]
            .date[date]
            .dyn_timestep[substep]
            .as_savepoint()
        )
        return IconNonHydroExitSavepoint(
            savepoint, self.serializer, size=self.grid_size, allocator=self.allocator
        )

    def from_savepoint_compute_edge_diagnostics_for_dycore_and_update_vn_exit(
        self, istep: int, date: str, substep: int
    ) -> NonHydroExitEdgeDiagnosticsUpdateVnSavepoint:
        savepoint = (
            self.serializer.savepoint["solve-nonhydro-14to28-exit"]
            .istep[istep]
            .date[date]
            .dyn_timestep[substep]
            .as_savepoint()
        )
        return NonHydroExitEdgeDiagnosticsUpdateVnSavepoint(
            savepoint, self.serializer, size=self.grid_size, allocator=self.allocator
        )

    def from_savepoint_nonhydro_step_final(
        self, date: str, substep: int
    ) -> IconNonHydroFinalSavepoint:
        savepoint = (
            self.serializer.savepoint["solve-nonhydro-final"]
            .date[date]
            .dyn_timestep[substep]
            .as_savepoint()
        )
        return IconNonHydroFinalSavepoint(
            savepoint, self.serializer, size=self.grid_size, allocator=self.allocator
        )

    def from_savepoint_jabw_exit(self) -> IconJabwExitSavepoint:
        savepoint = self.serializer.savepoint["jabw-initial-state-exit"].id[1].as_savepoint()
        return IconJabwExitSavepoint(
            savepoint, self.serializer, size=self.grid_size, allocator=self.allocator
        )

    def from_savepoint_prognostics_initial(self) -> IconPrognosticsInitSavepoint:
        savepoint = (
            self.serializer.savepoint["prognostics"].id[1].location["initial-state"].as_savepoint()
        )
        return IconPrognosticsInitSavepoint(
            savepoint, self.serializer, size=self.grid_size, allocator=self.allocator
        )

    def from_savepoint_diagnostics_initial(self) -> IconDiagnosticsInitSavepoint:
        savepoint = (
            self.serializer.savepoint["diagnostics"].id[1].location["initial-state"].as_savepoint()
        )
        return IconDiagnosticsInitSavepoint(
            savepoint, self.serializer, size=self.grid_size, allocator=self.allocator
        )

    def from_savepoint_weisman_klemp_graupel_entry(self, date: str) -> IconGraupelSavepoint:
        savepoint = self.serializer.savepoint["microphysics-init"].date[date].as_savepoint()
        return IconGraupelSavepoint(
            savepoint, self.serializer, size=self.grid_size, allocator=self.allocator
        )

    def from_savepoint_weisman_klemp_graupel_exit(self, date: str) -> IconGraupelSavepoint:
        savepoint = self.serializer.savepoint["microphysics-exit"].date[date].as_savepoint()
        return IconGraupelSavepoint(
            savepoint, self.serializer, size=self.grid_size, allocator=self.allocator
        )

    def from_savepoint_satad_init(self, location: str, date: str) -> IconSatadInitSavepoint:
        savepoint = (
            self.serializer.savepoint["satad-init"].location[location].date[date].as_savepoint()
        )
        return IconSatadInitSavepoint(
            savepoint, self.serializer, size=self.grid_size, allocator=self.allocator
        )

    def from_savepoint_satad_exit(self, location: str, date: str) -> IconSatadExitSavepoint:
        savepoint = (
            self.serializer.savepoint["satad-exit"].date[date].location[location].as_savepoint()
        )
        return IconSatadExitSavepoint(
            savepoint, self.serializer, size=self.grid_size, allocator=self.allocator
        )

    def from_savepoint_time_step_exit(self, date: str) -> IconTimeStepExitSavepoint:
        savepoint = self.serializer.savepoint["time-step-exit"].id[1].date[date].as_savepoint()
        return IconTimeStepExitSavepoint(
            savepoint, self.serializer, size=self.grid_size, allocator=self.allocator
        )

    def from_savepoint_muphys_init(self, date: str) -> IconMuphysInitSavepoint:
        savepoint = self.serializer.savepoint["aes-graupel-init"].id[1].date[date].as_savepoint()
        return IconMuphysInitSavepoint(
            savepoint, self.serializer, size=self.grid_size, allocator=self.allocator
        )

    def from_savepoint_muphys_exit(self, date: str) -> IconMuphysExitSavepoint:
        savepoint = self.serializer.savepoint["aes-graupel-exit"].id[1].date[date].as_savepoint()
        return IconMuphysExitSavepoint(
            savepoint, self.serializer, size=self.grid_size, allocator=self.allocator
        )

    def from_savepoint_tmx_init(self) -> TmxInitSavepoint:
        savepoint = self.serializer.savepoint["tmx-init"].id[1].as_savepoint()
        return TmxInitSavepoint(
            savepoint, self.serializer, size=self.grid_size, allocator=self.allocator
        )

    def from_savepoint_tmx_entry(self, date: str) -> TmxEntrySavepoint:
        savepoint = self.serializer.savepoint["tmx-entry"].id[1].date[date].as_savepoint()
        return TmxEntrySavepoint(
            savepoint, self.serializer, size=self.grid_size, allocator=self.allocator
        )

    def from_savepoint_tmx_surface_fluxes(self, date: str) -> TmxSurfaceFluxesSavepoint:
        savepoint = self.serializer.savepoint["tmx-surface-fluxes"].id[1].date[date].as_savepoint()
        return TmxSurfaceFluxesSavepoint(
            savepoint, self.serializer, size=self.grid_size, allocator=self.allocator
        )

    def from_savepoint_tmx_diagnostics_exit(self, date: str) -> TmxDiagnosticsExitSavepoint:
        savepoint = (
            self.serializer.savepoint["tmx-diagnostics-exit"].id[1].date[date].as_savepoint()
        )
        return TmxDiagnosticsExitSavepoint(
            savepoint, self.serializer, size=self.grid_size, allocator=self.allocator
        )

    def from_savepoint_tmx_hydro_exit(self, date: str) -> TmxHydroExitSavepoint:
        savepoint = self.serializer.savepoint["tmx-hydro-exit"].id[1].date[date].as_savepoint()
        return TmxHydroExitSavepoint(
            savepoint, self.serializer, size=self.grid_size, allocator=self.allocator
        )

    def from_savepoint_tmx_temperature_exit(self, date: str) -> TmxTemperatureExitSavepoint:
        savepoint = (
            self.serializer.savepoint["tmx-temperature-exit"].id[1].date[date].as_savepoint()
        )
        return TmxTemperatureExitSavepoint(
            savepoint, self.serializer, size=self.grid_size, allocator=self.allocator
        )

    def from_savepoint_tmx_hor_wind_exit(self, date: str) -> TmxHorWindExitSavepoint:
        savepoint = self.serializer.savepoint["tmx-hor-wind-exit"].id[1].date[date].as_savepoint()
        return TmxHorWindExitSavepoint(
            savepoint, self.serializer, size=self.grid_size, allocator=self.allocator
        )

    def from_savepoint_tmx_vert_wind_exit(self, date: str) -> TmxVertWindExitSavepoint:
        savepoint = self.serializer.savepoint["tmx-vert-wind-exit"].id[1].date[date].as_savepoint()
        return TmxVertWindExitSavepoint(
            savepoint, self.serializer, size=self.grid_size, allocator=self.allocator
        )

    def from_savepoint_tmx_exit(self, date: str) -> TmxExitSavepoint:
        savepoint = self.serializer.savepoint["tmx-exit"].id[1].date[date].as_savepoint()
        return TmxExitSavepoint(
            savepoint, self.serializer, size=self.grid_size, allocator=self.allocator
        )

    def _jsbach_savepoint[S: IconSavepoint](
        self, savepoint_class: type[S], name: str, **metadata: Any
    ) -> S:
        savepoint = self.serializer.savepoint[name].id[1]
        for key, value in metadata.items():
            savepoint = getattr(savepoint, key)[value]
        return savepoint_class(
            savepoint.as_savepoint(),
            self.serializer,
            size=self.grid_size,
            allocator=self.allocator,
        )

    def from_savepoint_jsbach_init_entry(self) -> JsbachInitEntrySavepoint:
        return self._jsbach_savepoint(JsbachInitEntrySavepoint, "jsbach-init-entry")

    def from_savepoint_jsbach_init_exit(self, *, tile: str) -> JsbachInitExitSavepoint:
        return self._jsbach_savepoint(JsbachInitExitSavepoint, "jsbach-init-exit", tile=tile)

    def from_savepoint_jsbach_entry(
        self, *, date: str, tile: str, initial_call: bool = False
    ) -> JsbachEntrySavepoint:
        return self._jsbach_savepoint(
            JsbachEntrySavepoint, "jsbach-entry", date=date, tile=tile, initial_call=initial_call
        )

    def from_savepoint_jsbach_surface_radiation_exit(
        self, *, date: str, tile: str, initial_call: bool = False
    ) -> JsbachSurfaceRadiationExitSavepoint:
        return self._jsbach_savepoint(
            JsbachSurfaceRadiationExitSavepoint,
            "jsbach-surface-radiation-exit",
            date=date,
            tile=tile,
            initial_call=initial_call,
        )

    def from_savepoint_jsbach_phenology_exit(
        self, *, date: str, tile: str, initial_call: bool = False
    ) -> JsbachPhenologyExitSavepoint:
        return self._jsbach_savepoint(
            JsbachPhenologyExitSavepoint,
            "jsbach-phenology-exit",
            date=date,
            tile=tile,
            initial_call=initial_call,
        )

    def from_savepoint_jsbach_surface_layer_exit(
        self, *, date: str, tile: str, initial_call: bool = False
    ) -> JsbachSurfaceLayerExitSavepoint:
        return self._jsbach_savepoint(
            JsbachSurfaceLayerExitSavepoint,
            "jsbach-surface-layer-exit",
            date=date,
            tile=tile,
            initial_call=initial_call,
        )

    def from_savepoint_jsbach_wet_fractions_exit(
        self, *, date: str, tile: str, pass_number: int, initial_call: bool = False
    ) -> JsbachWetFractionsExitSavepoint:
        # `pass` is a keyword, hence the dictionary
        return self._jsbach_savepoint(
            JsbachWetFractionsExitSavepoint,
            "jsbach-wet-fractions-exit",
            date=date,
            tile=tile,
            initial_call=initial_call,
            **{"pass": pass_number},
        )

    def from_savepoint_jsbach_soil_properties_exit(
        self, *, date: str, tile: str, initial_call: bool = False
    ) -> JsbachSoilPropertiesExitSavepoint:
        return self._jsbach_savepoint(
            JsbachSoilPropertiesExitSavepoint,
            "jsbach-soil-properties-exit",
            date=date,
            tile=tile,
            initial_call=initial_call,
        )

    def from_savepoint_jsbach_energy_balance_exit(
        self, *, date: str, tile: str, initial_call: bool = False
    ) -> JsbachEnergyBalanceExitSavepoint:
        return self._jsbach_savepoint(
            JsbachEnergyBalanceExitSavepoint,
            "jsbach-energy-balance-exit",
            date=date,
            tile=tile,
            initial_call=initial_call,
        )

    def from_savepoint_jsbach_evaporation_exit(
        self, *, date: str, tile: str, initial_call: bool = False
    ) -> JsbachEvaporationExitSavepoint:
        return self._jsbach_savepoint(
            JsbachEvaporationExitSavepoint,
            "jsbach-evaporation-exit",
            date=date,
            tile=tile,
            initial_call=initial_call,
        )

    def from_savepoint_jsbach_heat_fluxes_exit(
        self, *, date: str, tile: str, initial_call: bool = False
    ) -> JsbachHeatFluxesExitSavepoint:
        return self._jsbach_savepoint(
            JsbachHeatFluxesExitSavepoint,
            "jsbach-heat-fluxes-exit",
            date=date,
            tile=tile,
            initial_call=initial_call,
        )

    def from_savepoint_jsbach_surface_hydrology_exit(
        self, *, date: str, tile: str, initial_call: bool = False
    ) -> JsbachSurfaceHydrologyExitSavepoint:
        return self._jsbach_savepoint(
            JsbachSurfaceHydrologyExitSavepoint,
            "jsbach-surface-hydrology-exit",
            date=date,
            tile=tile,
            initial_call=initial_call,
        )

    def from_savepoint_jsbach_soil_energy_exit(
        self, *, date: str, tile: str, initial_call: bool = False
    ) -> JsbachSoilEnergyExitSavepoint:
        return self._jsbach_savepoint(
            JsbachSoilEnergyExitSavepoint,
            "jsbach-soil-energy-exit",
            date=date,
            tile=tile,
            initial_call=initial_call,
        )

    def from_savepoint_jsbach_soil_hydrology_exit(
        self, *, date: str, tile: str, initial_call: bool = False
    ) -> JsbachSoilHydrologyExitSavepoint:
        return self._jsbach_savepoint(
            JsbachSoilHydrologyExitSavepoint,
            "jsbach-soil-hydrology-exit",
            date=date,
            tile=tile,
            initial_call=initial_call,
        )

    def from_savepoint_jsbach_canopy_exit(
        self, *, date: str, tile: str, initial_call: bool = False
    ) -> JsbachCanopyExitSavepoint:
        return self._jsbach_savepoint(
            JsbachCanopyExitSavepoint,
            "jsbach-canopy-exit",
            date=date,
            tile=tile,
            initial_call=initial_call,
        )

    def from_savepoint_jsbach_albedo_exit(
        self, *, date: str, tile: str, initial_call: bool = False
    ) -> JsbachAlbedoExitSavepoint:
        return self._jsbach_savepoint(
            JsbachAlbedoExitSavepoint,
            "jsbach-albedo-exit",
            date=date,
            tile=tile,
            initial_call=initial_call,
        )

    def from_savepoint_jsbach_temperature_exit(
        self, *, date: str, tile: str, initial_call: bool = False
    ) -> JsbachTemperatureExitSavepoint:
        return self._jsbach_savepoint(
            JsbachTemperatureExitSavepoint,
            "jsbach-temperature-exit",
            date=date,
            tile=tile,
            initial_call=initial_call,
        )

    def from_savepoint_jsbach_exit(
        self, *, date: str, tile: str, initial_call: bool = False
    ) -> JsbachExitSavepoint:
        return self._jsbach_savepoint(
            JsbachExitSavepoint, "jsbach-exit", date=date, tile=tile, initial_call=initial_call
        )
