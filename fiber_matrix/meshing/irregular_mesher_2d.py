"""Conforming 2D OpenCASCADE/Gmsh meshers for irregular solid particles and voids.

Provides:
- :class:`IrregularMesh2DResult` — mesh quality, phase area, interface conformance,
  and periodicity summary.
- :class:`IrregularMesher2D` — conforming 2D mesher for :class:`IrregularParticle2D`
  (and :class:`ShapedFiber2D` / :class:`Fiber`) with optional subtracted
  :class:`IrregularVoid2D` / :class:`Pore2D` cavities.
- :class:`VoidMesher2D` — conforming 2D mesher for porous pure-matrix RVEs.

Key geometric & numerical invariants:
- Smooth periodic cubic B-spline contours are built in OpenCASCADE with rolled
  control points ``np.roll(ctrl, 1, axis=0)`` and explicit uniform knots
  ``linspace(0, 1, n + 1)`` with multiplicities ``[1] * (n + 1)`` so the CAD curve
  matches ``CrossSection2D.evaluate(t)`` pointwise to machine precision (``< 1e-15``).
- Element Jacobians and phase areas are integrated with 4th-order Gauss quadrature
  using the **signed 2D in-plane determinant** ``J_00 * J_11 - J_01 * J_10`` rather
  than Gmsh's unsigned 2D surface Jacobian scalar.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.spatial import KDTree

try:
    import gmsh

    _gmsh_import_error: Optional[BaseException] = None
except (ImportError, OSError) as exc:  # pragma: no cover - environment dependent
    gmsh = None
    _gmsh_import_error = exc

from fiber_matrix.generation.irregular_packing_2d import (
    _get_shape_section,
    _is_circle_shape,
    _shape_bounding_radius,
    expand_symmetric_mirror_voids_2d,
)
from fiber_matrix.generation.shaped_packing_2d import (
    _boundary_polygon_vertices,
    _compute_required_max_ring,
    _compute_rve_area,
    _extract_periodic_shifts,
    _wrap_point_in_boundaries,
)
from fiber_matrix.models.boundary import BoundaryType, LinearBoundary
from fiber_matrix.models.cross_section import CrossSection2D


@dataclass(frozen=True)
class IrregularMesh2DResult:
    """Summary returned by :class:`IrregularMesher2D` and :class:`VoidMesher2D`."""

    msh_path: str
    vtk_path: str
    inclusion_group_name: str
    num_nodes: int
    num_elements: int
    element_order: int
    element_types: Tuple[int, ...]
    matrix_area: float
    inclusion_area: float
    void_area: float
    total_area: float
    rve_area: float
    inclusion_area_fraction: float
    void_area_fraction: float
    min_element_area: float
    min_jacobian: float
    inverted_element_count: int
    conformal_interface: bool
    physical_groups: Tuple[Tuple[int, str], ...]
    periodicity_checked: bool
    periodicity_passed: bool
    periodic_max_discrepancies: Dict[str, float]

    @property
    def fiber_area(self) -> float:
        """Compatibility alias for ``inclusion_area``."""
        return self.inclusion_area

    @property
    def area_fraction(self) -> float:
        """Compatibility alias for ``inclusion_area_fraction``."""
        return self.inclusion_area_fraction

    @property
    def void_vf(self) -> float:
        """Compatibility alias for ``void_area_fraction``."""
        return self.void_area_fraction


def _check_gmsh() -> None:
    if gmsh is None:
        detail = f" ({_gmsh_import_error})" if _gmsh_import_error is not None else ""
        raise ImportError(
            f"GMSH python library is not available{detail}. Please install gmsh."
        ) from _gmsh_import_error


# Primary corner counts and edge node patterns per 2D Gmsh element type
# Element types:
#   2: tri3 (corners 0,1,2)
#   3: quad4 (corners 0,1,2,3)
#   9: tri6 (corners 0,1,2; mid-edges 3:(0,1), 4:(1,2), 5:(2,0))
#  10: quad9 (corners 0,1,2,3; mid-edges 4:(0,1), 5:(1,2), 6:(2,3), 7:(3,0); center 8)
#  16: quad8 (corners 0,1,2,3; mid-edges 4:(0,1), 5:(1,2), 6:(2,3), 7:(3,0))
_ELEM_2D_EDGE_PATTERNS: Dict[int, Tuple[Tuple[int, ...], ...]] = {
    2: ((0, 1), (1, 2), (2, 0)),
    3: ((0, 1), (1, 2), (2, 3), (3, 0)),
    9: ((0, 3, 1), (1, 4, 2), (2, 5, 0)),
    10: ((0, 4, 1), (1, 5, 2), (2, 6, 3), (3, 7, 0)),
    16: ((0, 4, 1), (1, 5, 2), (2, 6, 3), (3, 7, 0)),
}


def _canonical_edge_key(edge_nodes: Sequence[int]) -> Tuple[int, ...]:
    """Canonical undirected key for a linear ``(n0, n1)`` or quadratic ``(n0, nm, n1)`` edge."""
    if edge_nodes[0] <= edge_nodes[-1]:
        return tuple(int(v) for v in edge_nodes)
    return tuple(int(v) for v in reversed(edge_nodes))


class IrregularMesher2D:
    """Conforming 2D OpenCASCADE/Gmsh mesher for irregular particles and/or voids."""

    def __init__(self, mesh_name: str = "IrregularParticleRVE2D") -> None:
        if not isinstance(mesh_name, str) or not mesh_name.strip():
            raise ValueError("mesh_name must be a non-empty string.")
        self.mesh_name: str = mesh_name
        _check_gmsh()

    @staticmethod
    def _build_closed_wire_2d(
        points_scaled: np.ndarray, *, sharp_polygon: bool
    ) -> Tuple[int, List[int], List[int]]:
        """Build a closed 2D OCC wire (sharp line loop or uniform periodic cubic B-spline)."""
        pts = np.asarray(points_scaled, dtype=np.float64)
        n = pts.shape[0]
        curve_tags: List[int] = []
        if sharp_polygon:
            pt_tags = [
                int(gmsh.model.occ.addPoint(float(p[0]), float(p[1]), 0.0))
                for p in pts
            ]
            for i in range(n):
                curve_tags.append(
                    int(gmsh.model.occ.addLine(pt_tags[i], pt_tags[(i + 1) % n]))
                )
        else:
            # Roll control points by +1 and pass explicit uniform knots [0..1] with
            # multiplicities [1]*(n+1) so OCC's periodic cubic B-spline matches
            # CrossSection2D.evaluate(t) pointwise to < 1e-15.
            c_occ = np.roll(pts, 1, axis=0)
            pt_tags = [
                int(gmsh.model.occ.addPoint(float(p[0]), float(p[1]), 0.0))
                for p in c_occ
            ]
            knots = list(np.linspace(0.0, 1.0, n + 1, dtype=np.float64))
            mults = [1] * (n + 1)
            c_tag = int(
                gmsh.model.occ.addBSpline(
                    pt_tags + [pt_tags[0]],
                    degree=3,
                    knots=knots,
                    multiplicities=mults,
                )
            )
            curve_tags.append(c_tag)

        wire_tag = int(gmsh.model.occ.addWire(curve_tags))
        return wire_tag, curve_tags, pt_tags

    @staticmethod
    def _transform_points_2d(
        pts: np.ndarray,
        center: np.ndarray,
        angle: float,
        shift: np.ndarray,
        scale_factor: float,
    ) -> np.ndarray:
        c = math.cos(angle)
        s = math.sin(angle)
        rot = np.array([[c, -s], [s, c]], dtype=np.float64)
        world = pts @ rot.T + (center + shift)[np.newaxis, :]
        return world * scale_factor

    def _build_shape_faces_2d(
        self,
        shape: Any,
        base_center: np.ndarray,
        shifts: Sequence[np.ndarray],
        coords_min: np.ndarray,
        coords_max: np.ndarray,
        scale_factor: float,
    ) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        """Return ``(solid_faces, inner_lumen_void_faces)`` for ``shape`` across ``shifts``."""
        faces: List[Tuple[int, int]] = []
        lumen_faces: List[Tuple[int, int]] = []

        if _is_circle_shape(shape):
            r = float(shape.radius)
            tol_bbox = r * 1.08
            for sh in shifts:
                c_img = base_center + sh
                if (
                    c_img[0] < coords_min[0] - tol_bbox
                    or c_img[0] > coords_max[0] + tol_bbox
                    or c_img[1] < coords_min[1] - tol_bbox
                    or c_img[1] > coords_max[1] + tol_bbox
                ):
                    continue
                dtag = int(
                    gmsh.model.occ.addDisk(
                        float(c_img[0] * scale_factor),
                        float(c_img[1] * scale_factor),
                        0.0,
                        float(r * scale_factor),
                        float(r * scale_factor),
                    )
                )
                faces.append((2, dtag))
            return faces, lumen_faces

        sec: CrossSection2D = _get_shape_section(shape)
        ang = float(shape.angle)
        br = float(sec.bounding_radius)
        tol_bbox = br * 1.08

        outer_is_sharp = bool(sec.is_polygonal and sec.outer_vertices is not None)
        outer_local = (
            sec.outer_vertices if outer_is_sharp else sec.outer_control_points
        )
        assert outer_local is not None

        inner_local: Optional[np.ndarray] = None
        inner_is_sharp = False
        if sec.is_hollow:
            inner_is_sharp = bool(sec.is_polygonal and sec.inner_vertices is not None)
            inner_local = (
                sec.inner_vertices if inner_is_sharp else sec.inner_control_points
            )

        for sh in shifts:
            c_img = base_center + sh
            if (
                c_img[0] < coords_min[0] - tol_bbox
                or c_img[0] > coords_max[0] + tol_bbox
                or c_img[1] < coords_min[1] - tol_bbox
                or c_img[1] > coords_max[1] + tol_bbox
            ):
                continue

            outer_scaled = self._transform_points_2d(
                outer_local, base_center, ang, sh, scale_factor
            )
            outer_wire, _, _ = self._build_closed_wire_2d(
                outer_scaled, sharp_polygon=outer_is_sharp
            )

            if sec.is_hollow and inner_local is not None:
                inner_scaled = self._transform_points_2d(
                    inner_local, base_center, ang, sh, scale_factor
                )
                inner_wire, _, _ = self._build_closed_wire_2d(
                    inner_scaled, sharp_polygon=inner_is_sharp
                )
                ring_face = int(gmsh.model.occ.addPlaneSurface([outer_wire, inner_wire]))
                faces.append((2, ring_face))

                inner_wire_cut, _, _ = self._build_closed_wire_2d(
                    inner_scaled, sharp_polygon=inner_is_sharp
                )
                lum_face = int(gmsh.model.occ.addPlaneSurface([inner_wire_cut]))
                lumen_faces.append((2, lum_face))
            else:
                f_face = int(gmsh.model.occ.addPlaneSurface([outer_wire]))
                faces.append((2, f_face))

        return faces, lumen_faces

    @staticmethod
    def _curve_lies_on_boundary(
        curve_tag: int, boundary: LinearBoundary, tol: float
    ) -> bool:
        """Return True iff the entire 1D OCC curve ``curve_tag`` lies along ``boundary``."""
        com = gmsh.model.occ.getCenterOfMass(1, int(curve_tag))
        com_2d = np.array([com[0], com[1]], dtype=np.float64)
        if float(boundary.get_distance_to_fiber(com_2d)) >= tol:
            return False

        # Also verify endpoints of the curve lie on boundary (prevents internal curves
        # whose midpoint happens to graze a boundary from being misclassified).
        end_dts = gmsh.model.getBoundary(
            [(1, int(curve_tag))], combined=False, oriented=False, recursive=False
        )
        for d_pt, p_tag in end_dts:
            if d_pt != 0:
                continue
            xyz = gmsh.model.getValue(0, abs(int(p_tag)), [])
            pt_2d = np.array([xyz[0], xyz[1]], dtype=np.float64)
            if float(boundary.get_distance_to_fiber(pt_2d)) >= 5.0 * tol:
                return False

        # Check bounding box width perpendicular to boundary normal
        inward_n = np.asarray(boundary.get_move_vector(), dtype=np.float64)
        p0 = np.asarray(boundary.points[0], dtype=np.float64)
        xmin, ymin, _, xmax, ymax, _ = gmsh.model.getBoundingBox(1, int(curve_tag))
        corners = np.array(
            [[xmin, ymin], [xmax, ymin], [xmax, ymax], [xmin, ymax]],
            dtype=np.float64,
        )
        perp_dists = np.abs((corners - p0[np.newaxis, :]) @ inward_n)
        return bool(np.max(perp_dists) < 10.0 * tol)

    @staticmethod
    def _match_periodic_curves(
        secondary_tags: Sequence[int],
        primary_tags: Sequence[int],
        trans_2d: np.ndarray,
        rve_extent: float,
    ) -> Tuple[List[int], List[int]]:
        """1-to-1 periodic boundary curve matching using shifted CoM and curve length."""
        matched_s: List[int] = []
        matched_p: List[int] = []
        remaining = list(primary_tags)
        tol = max(rve_extent * 1e-4, 1e-30)
        trans_3d = np.array([trans_2d[0], trans_2d[1], 0.0], dtype=np.float64)

        for s_tag in secondary_tags:
            s_com = np.asarray(
                gmsh.model.occ.getCenterOfMass(1, int(s_tag)), dtype=np.float64
            )
            s_len = abs(float(gmsh.model.occ.getMass(1, int(s_tag))))
            exp_p = s_com - trans_3d
            best_idx = -1
            best_dist = tol
            for idx, p_tag in enumerate(remaining):
                p_com = np.asarray(
                    gmsh.model.occ.getCenterOfMass(1, int(p_tag)), dtype=np.float64
                )
                p_len = abs(float(gmsh.model.occ.getMass(1, int(p_tag))))
                if abs(s_len - p_len) > max(2e-3 * max(s_len, p_len), tol):
                    continue
                dist = float(np.linalg.norm(p_com - exp_p))
                if dist < best_dist:
                    best_dist = dist
                    best_idx = idx
            if best_idx != -1:
                matched_s.append(int(s_tag))
                matched_p.append(int(remaining.pop(best_idx)))
        return matched_s, matched_p

    @staticmethod
    def _collect_curve_nodes_2d(curve_tags: Sequence[int]) -> np.ndarray:
        nodes: Dict[int, np.ndarray] = {}
        for ctag in curve_tags:
            ntags, coords, _ = gmsh.model.mesh.getNodes(
                1, int(ctag), includeBoundary=True
            )
            if len(ntags) == 0:
                continue
            pts = np.asarray(coords, dtype=np.float64).reshape(-1, 3)[:, :2]
            for idx, nt in enumerate(ntags):
                nodes[int(nt)] = pts[idx]
        if not nodes:
            return np.empty((0, 2), dtype=np.float64)
        return np.asarray(list(nodes.values()), dtype=np.float64)

    @staticmethod
    def _apply_fallback_mesh_controls_2d(
        controls: Any, target_h: float, periodic_pairs: Sequence[Any]
    ) -> None:
        """Standalone fallback if ``fiber_matrix.meshing.mesh_controls`` is not yet present."""
        h_use = (
            float(controls.mesh_size)
            if getattr(controls, "mesh_size", None) is not None
            else target_h
        )
        elem_type = str(getattr(controls, "element_type", "auto")).lower()
        recombine = bool(getattr(controls, "recombine", False))
        want_quad = elem_type == "quad" or (elem_type == "auto" and recombine)
        want_quad_dom = elem_type == "quad_dominant"
        comp_sub = bool(getattr(controls, "compensate_subdivision_size", True))
        recomb_alg = str(
            getattr(controls, "recombination_algorithm", "blossom_full_quad")
        ).lower()

        if want_quad and recomb_alg == "subdivide" and comp_sub:
            h_gen = 1.8 * h_use
        else:
            h_gen = h_use

        h_min = (
            float(controls.min_mesh_size)
            if getattr(controls, "min_mesh_size", None) is not None
            else 0.1 * h_gen
        )
        h_max = (
            float(controls.max_mesh_size)
            if getattr(controls, "max_mesh_size", None) is not None
            else h_gen
        )
        gmsh.option.setNumber("Mesh.MeshSizeMin", h_min)
        gmsh.option.setNumber("Mesh.MeshSizeMax", h_max)
        if bool(getattr(controls, "curvature_sizing", False)):
            gmsh.option.setNumber(
                "Mesh.MeshSizeFromCurvature",
                float(getattr(controls, "elements_per_2pi", 24.0)),
            )
        else:
            gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 20)
        gmsh.model.mesh.setSize(gmsh.model.getEntities(0), h_gen)

        gmsh.option.setNumber("Mesh.SubdivisionAlgorithm", 0)
        if want_quad_dom:
            gmsh.option.setNumber("Mesh.RecombineAll", 1)
            gmsh.option.setNumber("Mesh.RecombinationAlgorithm", 1)
            gmsh.model.mesh.generate(2)
        elif want_quad:
            need_subdiv = recomb_alg == "subdivide"
            if not need_subdiv:
                gmsh.option.setNumber("Mesh.RecombineAll", 1)
                gmsh.option.setNumber("Mesh.RecombinationAlgorithm", 2)
                gmsh.model.mesh.generate(2)
                etypes_all, _, _ = gmsh.model.mesh.getElements(2)
                if any(int(et) == 2 for et in etypes_all):
                    need_subdiv = True
            if need_subdiv:
                gmsh.model.mesh.clear()
                h_sub = (1.8 * h_use) if comp_sub else h_use
                gmsh.option.setNumber("Mesh.MeshSizeMax", h_sub)
                gmsh.model.mesh.setSize(gmsh.model.getEntities(0), h_sub)
                gmsh.option.setNumber("Mesh.RecombineAll", 0)
                gmsh.option.setNumber("Mesh.SubdivisionAlgorithm", 0)
                gmsh.model.mesh.generate(2)
                gmsh.option.setNumber("Mesh.SubdivisionAlgorithm", 1)
                gmsh.model.mesh.refine()
                gmsh.option.setNumber("Mesh.SubdivisionAlgorithm", 0)
        else:
            gmsh.option.setNumber("Mesh.RecombineAll", 0)
            gmsh.model.mesh.generate(2)

        order = int(getattr(controls, "element_order", 1))
        if order == 2:
            gmsh.option.setNumber(
                "Mesh.SecondOrderIncomplete",
                1 if bool(getattr(controls, "serendipity", False)) else 0,
            )
            gmsh.option.setNumber("Mesh.HighOrderPeriodic", 1)
            gmsh.model.mesh.setOrder(2)
            # Check signed 2D Jacobian and curve-optimize if needed
            min_det = math.inf
            for _, stag in gmsh.model.getEntities(2):
                ets, _, _ = gmsh.model.mesh.getElements(2, int(stag))
                for et in ets:
                    lc, _ = gmsh.model.mesh.getIntegrationPoints(int(et), "Gauss4")
                    jf, _, _ = gmsh.model.mesh.getJacobians(int(et), lc, tag=int(stag))
                    if len(jf) > 0:
                        jm = np.asarray(jf, dtype=np.float64).reshape(-1, 3, 3)
                        d2 = jm[:, 0, 0] * jm[:, 1, 1] - jm[:, 0, 1] * jm[:, 1, 0]
                        min_det = min(min_det, float(np.min(d2)))
            if min_det <= 0.0 and bool(getattr(controls, "high_order_optimize", True)):
                gmsh.model.mesh.optimize("HighOrderFastCurving")
            # Synchronize periodic slave nodes
            for dim_p in (0, 1):
                for _, s_ent in gmsh.model.getEntities(dim_p):
                    res_p = gmsh.model.mesh.getPeriodicNodes(dim_p, int(s_ent))
                    if len(res_p) >= 4 and len(res_p[1]) > 0:
                        s_nodes = res_p[1]
                        m_nodes = res_p[2]
                        aff = np.asarray(res_p[3], dtype=np.float64).reshape(4, 4)
                        for sn, mn in zip(s_nodes, m_nodes):
                            mc, _, _, _ = gmsh.model.mesh.getNode(int(mn))
                            sc_ex = aff[:3, :3] @ np.asarray(mc, dtype=np.float64) + aff[:3, 3]
                            gmsh.model.mesh.setNode(int(sn), sc_ex.tolist(), [])
            _ = periodic_pairs

    def create_mesh(
        self,
        particles: Sequence[Any] = (),
        boundaries: Sequence[LinearBoundary] = (),
        *,
        voids: Optional[Sequence[Any]] = None,
        mesh_size_factor: Optional[float] = None,
        mesh_controls: Optional[Any] = None,
        check_periodicity: bool = True,
        inclusion_group_name: str = "Particles",
        interface_group: bool = False,
        void_boundary_group: bool = True,
        mirror_across_symmetric: bool = False,
        visualize_gui: bool = False,
        verbose: bool = False,
    ) -> IrregularMesh2DResult:
        """Generate a conforming 2D mesh for irregular particles and/or subtracted voids."""
        _check_gmsh()
        boundary_list = list(boundaries)
        if not boundary_list:
            raise ValueError("boundaries must be non-empty.")
        if not isinstance(inclusion_group_name, str) or not inclusion_group_name.strip():
            raise ValueError("inclusion_group_name must be a non-empty string.")

        if mesh_size_factor is not None:
            if (
                isinstance(mesh_size_factor, (bool, np.bool_))
                or not math.isfinite(float(mesh_size_factor))
                or float(mesh_size_factor) <= 0.0
            ):
                raise ValueError(
                    f"mesh_size_factor must be positive and finite, got {mesh_size_factor!r}."
                )
            msf: Optional[float] = float(mesh_size_factor)
        else:
            msf = None

        particle_list = list(particles)
        raw_void_list = list(voids) if voids is not None else []
        primary_void_ids = {id(v) for v in raw_void_list}
        active_void_list = expand_symmetric_mirror_voids_2d(
            raw_void_list,
            boundary_list,
            mirror_across_symmetric=mirror_across_symmetric,
        )

        rve_verts = _boundary_polygon_vertices(boundary_list)
        rve_area = _compute_rve_area(boundary_list)
        coords_min = rve_verts.min(axis=0)
        coords_max = rve_verts.max(axis=0)
        rve_extent = float(np.linalg.norm(coords_max - coords_min))
        if rve_extent <= 0.0:
            raise ValueError("RVE boundary extent must be positive.")
        scale_factor = 1.0 / rve_extent

        all_radii = [_shape_bounding_radius(p) for p in particle_list] + [
            _shape_bounding_radius(v) for v in active_void_list
        ]
        max_r = max(all_radii, default=0.0)
        max_ring = _compute_required_max_ring(boundary_list, max_r, 0.0)
        shifts = _extract_periodic_shifts(boundary_list, max_ring=max_ring)

        gmsh.initialize()
        try:
            gmsh.option.setNumber("General.Terminal", 1 if verbose else 0)
            gmsh.model.add(self.mesh_name)

            # 1. Build normalized RVE face in [0, 1] scale
            rve_pts_scaled = rve_verts * scale_factor
            rve_pt_tags = [
                int(gmsh.model.occ.addPoint(float(p[0]), float(p[1]), 0.0))
                for p in rve_pts_scaled
            ]
            rve_line_tags = [
                int(
                    gmsh.model.occ.addLine(
                        rve_pt_tags[i], rve_pt_tags[(i + 1) % len(rve_pt_tags)]
                    )
                )
                for i in range(len(rve_pt_tags))
            ]
            rve_wire = int(gmsh.model.occ.addWire(rve_line_tags))
            rve_face = int(gmsh.model.occ.addPlaneSurface([rve_wire]))
            rve_dimtag = (2, rve_face)

            # 2. Build normalized solid inclusion faces & void faces across periodic shifts
            inclusion_dimtags: List[Tuple[int, int]] = []
            void_dimtags: List[Tuple[int, int]] = []

            for p in particle_list:
                wc = _wrap_point_in_boundaries(
                    np.asarray(p.center, dtype=np.float64), boundary_list
                )
                p_faces, p_lumens = self._build_shape_faces_2d(
                    p, wc, shifts, coords_min, coords_max, scale_factor
                )
                inclusion_dimtags.extend(p_faces)
                void_dimtags.extend(p_lumens)

            for v in active_void_list:
                base_c = (
                    _wrap_point_in_boundaries(
                        np.asarray(v.center, dtype=np.float64), boundary_list
                    )
                    if id(v) in primary_void_ids
                    else np.asarray(v.center, dtype=np.float64).copy()
                )
                v_faces, _ = self._build_shape_faces_2d(
                    v, base_c, shifts, coords_min, coords_max, scale_factor
                )
                void_dimtags.extend(v_faces)

            gmsh.model.occ.synchronize()

            # 3. Clip inclusions and voids to RVE face & filter grazing slivers
            scaled_rve_area = rve_area * (scale_factor**2)
            sliver_tol = 1e-11 * scaled_rve_area

            def _clip_to_rve(
                face_dts: List[Tuple[int, int]],
            ) -> List[Tuple[int, int]]:
                if not face_dts:
                    return []
                clipped, _ = gmsh.model.occ.intersect(
                    face_dts, [rve_dimtag], removeObject=True, removeTool=False
                )
                gmsh.model.occ.synchronize()
                kept: List[Tuple[int, int]] = []
                stray: List[Tuple[int, int]] = []
                for dt in clipped:
                    if dt[0] != 2:
                        stray.append(dt)
                        continue
                    if abs(float(gmsh.model.occ.getMass(2, dt[1]))) <= sliver_tol:
                        stray.append(dt)
                    else:
                        kept.append((2, int(dt[1])))
                if stray:
                    gmsh.model.occ.remove(stray, recursive=True)
                    gmsh.model.occ.synchronize()
                return kept

            clipped_inclusions = _clip_to_rve(inclusion_dimtags)
            clipped_voids = _clip_to_rve(void_dimtags)

            # Subtract solid inclusions from voids so voids carve Matrix only
            if clipped_voids and clipped_inclusions:
                cut_v, _ = gmsh.model.occ.cut(
                    list(clipped_voids),
                    list(clipped_inclusions),
                    removeObject=True,
                    removeTool=False,
                )
                gmsh.model.occ.synchronize()
                trimmed_v: List[Tuple[int, int]] = []
                stray_v: List[Tuple[int, int]] = []
                for dt in cut_v:
                    if dt[0] != 2:
                        stray_v.append(dt)
                        continue
                    if abs(float(gmsh.model.occ.getMass(2, dt[1]))) <= sliver_tol:
                        stray_v.append(dt)
                    else:
                        trimmed_v.append((2, int(dt[1])))
                if stray_v:
                    gmsh.model.occ.remove(stray_v, recursive=True)
                    gmsh.model.occ.synchronize()
                clipped_voids = trimmed_v

            # 4. Unified single-pass OCC fragmentation
            tools = list(clipped_inclusions) + list(clipped_voids)
            if tools:
                _, out_map = gmsh.model.occ.fragment([rve_dimtag], tools)
                if not out_map:
                    raise RuntimeError("Gmsh OCC fragment returned an empty entity map.")
                gmsh.model.occ.synchronize()

                n_inc = len(clipped_inclusions)
                rve_2d_tags: Set[int] = {
                    int(dt[1]) for dt in out_map[0] if dt[0] == 2
                }
                raw_inc_tags: Set[int] = {
                    int(dt[1])
                    for mapped in out_map[1 : 1 + n_inc]
                    for dt in mapped
                    if dt[0] == 2
                }
                raw_void_tags: Set[int] = {
                    int(dt[1])
                    for mapped in out_map[1 + n_inc :]
                    for dt in mapped
                    if dt[0] == 2
                }

                # Priority: Inclusions > Voids (removed from Matrix only) > Matrix
                void_face_tags: Set[int] = raw_void_tags - raw_inc_tags
                surviving_tags: Set[int] = rve_2d_tags - void_face_tags
                remove_2d: Set[int] = set(void_face_tags)

                # Filter boolean grazing artifacts (<= 1e-11 * scaled_rve_area)
                for stag in list(surviving_tags):
                    if abs(float(gmsh.model.occ.getMass(2, stag))) <= sliver_tol:
                        surviving_tags.discard(stag)
                        remove_2d.add(stag)

                # When coalescing voids pinch off tiny interior matrix specks (<= 1e-6 * A_rve)
                # that do NOT touch any exterior/periodic RVE boundary, prune them cleanly.
                if clipped_voids and len(surviving_tags) > 1:
                    scaled_bnd_tol = 1e-5
                    scaled_bounds = [
                        LinearBoundary(
                            [b.points[0] * scale_factor, b.points[1] * scale_factor],
                            b.point_indices,
                            b.type,
                        )
                        for b in boundary_list
                    ]
                    island_tol = 1e-6 * scaled_rve_area
                    for stag in list(surviving_tags - raw_inc_tags):
                        mass_s = abs(float(gmsh.model.occ.getMass(2, stag)))
                        if mass_s > island_tol:
                            continue
                        b_curves = [
                            abs(int(t))
                            for d, t in gmsh.model.getBoundary(
                                [(2, stag)],
                                combined=False,
                                oriented=False,
                                recursive=False,
                            )
                            if d == 1
                        ]
                        touches_ext = False
                        for ct in b_curves:
                            c_com = gmsh.model.occ.getCenterOfMass(1, ct)
                            c2 = np.array([c_com[0], c_com[1]], dtype=np.float64)
                            if any(
                                sb.get_distance_to_fiber(c2) < scaled_bnd_tol
                                for sb in scaled_bounds
                            ):
                                touches_ext = True
                                break
                        if not touches_ext:
                            surviving_tags.discard(stag)
                            remove_2d.add(stag)

                if remove_2d:
                    gmsh.model.occ.remove(
                        [(2, t) for t in sorted(remove_2d)], recursive=False
                    )
                    gmsh.model.occ.synchronize()

                final_inclusion_tags = sorted(raw_inc_tags & surviving_tags)
                final_matrix_tags = sorted(surviving_tags - set(final_inclusion_tags))
            else:
                final_inclusion_tags = []
                final_matrix_tags = [rve_face]

            surviving_2d_set = set(final_inclusion_tags) | set(final_matrix_tags)
            if not surviving_2d_set:
                raise RuntimeError("No 2D solid or matrix surfaces survived void subtraction.")

            # Clean orphan 1D curves and 0D points left after void removal
            orphan_1d = [
                (1, int(tag))
                for _, tag in gmsh.model.getEntities(1)
                if not (
                    set(int(s) for s in gmsh.model.getAdjacencies(1, int(tag))[0])
                    & surviving_2d_set
                )
            ]
            if orphan_1d:
                gmsh.model.occ.remove(orphan_1d, recursive=True)
                gmsh.model.occ.synchronize()

            used_0d: Set[int] = set()
            for _, ctag in gmsh.model.getEntities(1):
                for d_p, ptag in gmsh.model.getBoundary(
                    [(1, int(ctag))], combined=False, oriented=False, recursive=False
                ):
                    if d_p == 0:
                        used_0d.add(abs(int(ptag)))
            orphan_0d = [
                (0, int(ptag))
                for _, ptag in gmsh.model.getEntities(0)
                if int(ptag) not in used_0d
            ]
            if orphan_0d:
                gmsh.model.occ.remove(orphan_0d, recursive=False)
                gmsh.model.occ.synchronize()

            # Dilate surviving 2D faces back to physical coordinates
            inv_scale = 1.0 / scale_factor
            if rve_extent < 1e-3:
                gmsh.option.setNumber(
                    "Geometry.Tolerance", min(1e-8, max(1e-8 * rve_extent, 1e-22))
                )
            surviving_2d_dts = [(2, t) for t in sorted(surviving_2d_set)]
            gmsh.model.occ.dilate(
                surviving_2d_dts, 0.0, 0.0, 0.0, inv_scale, inv_scale, inv_scale
            )
            gmsh.model.occ.synchronize()

            # Re-verify surviving 2D tags after dilate
            current_2d = {int(t) for _, t in gmsh.model.getEntities(2)}
            final_inclusion_tags = [t for t in final_inclusion_tags if t in current_2d]
            final_matrix_tags = [t for t in final_matrix_tags if t in current_2d]
            surviving_2d_dts = [
                (2, t) for t in sorted(set(final_inclusion_tags) | set(final_matrix_tags))
            ]

            # 5. Classify 1D curves in physical coordinates & register 1D periodicity
            bnd_tol = max(rve_extent * 1e-6, 1e-30)
            boundary_line_map: Dict[LinearBoundary, List[int]] = {
                b: [] for b in boundary_list
            }
            exterior_curves: Set[int] = set()
            for _, ctag in gmsh.model.getEntities(1):
                for b in boundary_list:
                    if self._curve_lies_on_boundary(int(ctag), b, bnd_tol):
                        boundary_line_map[b].append(int(ctag))
                        exterior_curves.add(int(ctag))
                        break

            # Topological classification of internal interface & void wall curves
            inc_bdy_curves: Set[int] = set()
            if final_inclusion_tags:
                inc_bdy_curves = {
                    abs(int(t))
                    for d, t in gmsh.model.getBoundary(
                        [(2, tag) for tag in final_inclusion_tags],
                        combined=False,
                        oriented=False,
                        recursive=False,
                    )
                    if d == 1
                }
            mat_bdy_curves: Set[int] = set()
            if final_matrix_tags:
                mat_bdy_curves = {
                    abs(int(t))
                    for d, t in gmsh.model.getBoundary(
                        [(2, tag) for tag in final_matrix_tags],
                        combined=False,
                        oriented=False,
                        recursive=False,
                    )
                    if d == 1
                }
            interface_curves = sorted(inc_bdy_curves & mat_bdy_curves)

            # Curves bounding only 1 surviving 2D face are exterior RVE edges U void cavity walls
            free_bdy_curves = {
                abs(int(t))
                for d, t in gmsh.model.getBoundary(
                    surviving_2d_dts,
                    combined=True,
                    oriented=False,
                    recursive=False,
                )
                if d == 1
            }
            void_wall_curves = sorted(free_bdy_curves - exterior_curves)

            periodic_pairs: List[Tuple[str, List[int], List[int], np.ndarray, bool]] = []
            for b in boundary_list:
                if b.type == BoundaryType.PERIODIC and b.pair is not None:
                    if b.index < b.pair.index:
                        label = f"b{b.index}_b{b.pair.index}"
                        sec_tags = boundary_line_map[b]
                        pri_tags = boundary_line_map[b.pair]
                        mid_s = 0.5 * (b.points[0] + b.points[1])
                        mid_p = 0.5 * (b.pair.points[0] + b.pair.points[1])
                        trans = mid_s - mid_p
                        translation = [
                            1.0, 0.0, 0.0, float(trans[0]),
                            0.0, 1.0, 0.0, float(trans[1]),
                            0.0, 0.0, 1.0, 0.0,
                            0.0, 0.0, 0.0, 1.0,
                        ]
                        if not sec_tags and not pri_tags:
                            matched_s, matched_p = [], []
                            fully_matched = True
                        else:
                            matched_s, matched_p = (
                                self._match_periodic_curves(
                                    sec_tags, pri_tags, trans, rve_extent
                                )
                                if (sec_tags and pri_tags)
                                else ([], [])
                            )
                            fully_matched = (
                                len(sec_tags) > 0
                                and len(matched_s) == len(sec_tags)
                                and len(matched_p) == len(pri_tags)
                            )

                        if not fully_matched and check_periodicity:
                            raise RuntimeError(
                                f"2D periodic curve matching incomplete on pair {label}: "
                                f"matched {len(matched_s)} of {len(sec_tags)} secondary and "
                                f"{len(pri_tags)} primary boundary curves."
                            )

                        for ms, mp in zip(matched_s, matched_p):
                            try:
                                gmsh.model.mesh.setPeriodic(
                                    1, [ms], [mp], translation
                                )
                            except Exception as err:
                                if "No corresponding point" not in str(err):
                                    raise
                                old_tol = gmsh.option.getNumber("Geometry.Tolerance")
                                try:
                                    gmsh.option.setNumber(
                                        "Geometry.Tolerance",
                                        max(old_tol, 1e-6 * rve_extent),
                                    )
                                    gmsh.model.mesh.setPeriodic(
                                        1, [ms], [mp], translation
                                    )
                                finally:
                                    gmsh.option.setNumber("Geometry.Tolerance", old_tol)

                        periodic_pairs.append(
                            (label, list(sec_tags), list(pri_tags), trans, fully_matched)
                        )

            # 6. Physical groups
            if final_matrix_tags:
                pg_m = gmsh.model.addPhysicalGroup(2, final_matrix_tags)
                gmsh.model.setPhysicalName(2, pg_m, "Matrix")
            if final_inclusion_tags:
                pg_i = gmsh.model.addPhysicalGroup(2, final_inclusion_tags)
                gmsh.model.setPhysicalName(2, pg_i, inclusion_group_name)
            if interface_group and interface_curves:
                pg_if = gmsh.model.addPhysicalGroup(1, interface_curves)
                gmsh.model.setPhysicalName(1, pg_if, "Interface")
            if void_boundary_group and void_wall_curves:
                pg_vb = gmsh.model.addPhysicalGroup(1, void_wall_curves)
                gmsh.model.setPhysicalName(1, pg_vb, "VoidBoundary")

            # 7. Sizing & mesh generation (with lazy MeshControls integration)
            if msf is None:
                feat_radii: List[float] = []
                for s in particle_list + active_void_list:
                    if _is_circle_shape(s):
                        feat_radii.append(float(s.radius))
                    else:
                        feat_radii.append(float(_get_shape_section(s).inscribed_radius))
                if feat_radii:
                    min_feat = min(feat_radii)
                    target_h = float(
                        np.clip(0.26 * min_feat, rve_extent / 120.0, rve_extent / 14.0)
                    )
                else:
                    target_h = rve_extent / 16.0
            else:
                target_h = msf

            if mesh_controls is not None:
                try:
                    from fiber_matrix.meshing.mesh_controls import (
                        apply_mesh_controls_elements_2d,
                        apply_mesh_controls_sizing_2d,
                    )

                    apply_mesh_controls_sizing_2d(
                        mesh_controls,
                        base_size=target_h,
                        base_h=target_h,
                        target_h=target_h,
                        rve_extent=rve_extent,
                        boundaries=boundary_list,
                        periodic_shifts=shifts,
                        interface_curves=interface_curves,
                        void_curves=void_wall_curves,
                        exterior_curves=sorted(exterior_curves),
                    )
                    apply_mesh_controls_elements_2d(
                        mesh_controls,
                        rve_extent=rve_extent,
                        boundaries=boundary_list,
                        boundary_line_map=boundary_line_map,
                        periodic_pairs=periodic_pairs,
                    )
                except ImportError:
                    self._apply_fallback_mesh_controls_2d(
                        mesh_controls, target_h, periodic_pairs
                    )
            else:
                gmsh.option.setNumber("Mesh.RecombineAll", 0)
                gmsh.option.setNumber("Mesh.SubdivisionAlgorithm", 0)
                gmsh.option.setNumber("Mesh.ElementOrder", 1)
                gmsh.option.setNumber("Mesh.MeshSizeMin", 0.1 * target_h)
                gmsh.option.setNumber("Mesh.MeshSizeMax", target_h)
                gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 20)
                gmsh.model.mesh.setSize(gmsh.model.getEntities(0), target_h)
                gmsh.model.mesh.generate(2)

            if visualize_gui:  # pragma: no cover - interactive GUI
                gmsh.fltk.run()

            # 8. Periodicity verification across ALL nodes (including quadratic mid-edge nodes)
            periodicity_passed = True
            periodic_discs: Dict[str, float] = {}
            if periodic_pairs:
                per_tol = max(rve_extent * 1e-5, 1e-30)
                for label, s_tags, p_tags, trans, fully_matched in periodic_pairs:
                    if not s_tags and not p_tags:
                        periodic_discs[label] = 0.0
                        continue
                    if not fully_matched:
                        periodicity_passed = False
                    s_pts = self._collect_curve_nodes_2d(s_tags)
                    p_pts = self._collect_curve_nodes_2d(p_tags)
                    if len(s_pts) == 0 or len(p_pts) == 0:
                        periodic_discs[label] = math.inf
                        periodicity_passed = False
                        if check_periodicity:
                            raise RuntimeError(
                                f"2D periodic mesh verification failed on pair {label}: "
                                f"empty boundary node set (primary={len(p_pts)}, secondary={len(s_pts)})."
                            )
                        continue
                    d_fwd, _ = KDTree(s_pts).query(p_pts + trans[np.newaxis, :], k=1)
                    d_bwd, _ = KDTree(p_pts).query(s_pts - trans[np.newaxis, :], k=1)
                    disc = max(float(np.max(d_fwd)), float(np.max(d_bwd)))
                    periodic_discs[label] = disc
                    if not fully_matched or len(s_pts) != len(p_pts) or disc > per_tol:
                        periodicity_passed = False
                        if check_periodicity:
                            raise RuntimeError(
                                f"2D periodic mesh verification failed on pair {label}: "
                                f"fully_matched={fully_matched}, primary={len(p_pts)}, "
                                f"secondary={len(s_pts)}, max_discrepancy={disc:.3e} > tol={per_tol:.3e}."
                            )

            # 9. Signed 2D Gauss-quadrature Jacobians, exact areas, and conformal interface check
            node_tags, _, _ = gmsh.model.mesh.getNodes()
            element_types_seen: Set[int] = set()
            max_order = 1
            num_elements = 0
            min_elem_area = math.inf
            min_jacobian = math.inf
            inverted_count = 0

            def _integrate_surfaces(
                surf_tags: Sequence[int],
            ) -> Tuple[float, Set[Tuple[int, ...]], Dict[Tuple[int, ...], int]]:
                nonlocal max_order, num_elements, min_elem_area, min_jacobian, inverted_count
                phase_area = 0.0
                phase_edges: Set[Tuple[int, ...]] = set()
                edge_incidence: Dict[Tuple[int, ...], int] = {}

                for stag in surf_tags:
                    etypes, etags, enodes = gmsh.model.mesh.getElements(2, int(stag))
                    for et, etag_list, enode_list in zip(etypes, etags, enodes):
                        et_int = int(et)
                        n_el = len(etag_list)
                        if n_el == 0:
                            continue
                        element_types_seen.add(et_int)
                        props = gmsh.model.mesh.getElementProperties(et_int)
                        el_order = int(props[2])
                        n_per_el = int(props[3])
                        if el_order > max_order:
                            max_order = el_order
                        num_elements += n_el

                        local_coord, weights = gmsh.model.mesh.getIntegrationPoints(
                            et_int, "Gauss4"
                        )
                        w_arr = np.asarray(weights, dtype=np.float64)
                        n_q = len(w_arr)
                        jacs_flat, _, _ = gmsh.model.mesh.getJacobians(
                            et_int, local_coord, tag=int(stag)
                        )
                        jacs = np.asarray(jacs_flat, dtype=np.float64).reshape(-1, 3, 3)
                        # Signed 2D in-plane determinant (J_00*J_11 - J_01*J_10)
                        det_2d = (
                            jacs[:, 0, 0] * jacs[:, 1, 1]
                            - jacs[:, 0, 1] * jacs[:, 1, 0]
                        )
                        det_by_el = det_2d.reshape(n_el, n_q)
                        el_areas = det_by_el @ w_arr

                        min_jacobian = min(min_jacobian, float(np.min(det_2d)))
                        min_elem_area = min(min_elem_area, float(np.min(el_areas)))
                        inverted_count += int(np.sum(np.any(det_by_el <= 0.0, axis=1)))
                        phase_area += float(np.sum(el_areas))

                        patterns = _ELEM_2D_EDGE_PATTERNS.get(et_int)
                        if patterns is not None:
                            conn = np.asarray(enode_list, dtype=np.int64).reshape(
                                n_el, n_per_el
                            )
                            for row in conn:
                                for pat in patterns:
                                    ek = _canonical_edge_key([int(row[k]) for k in pat])
                                    phase_edges.add(ek)
                                    edge_incidence[ek] = edge_incidence.get(ek, 0) + 1

                return phase_area, phase_edges, edge_incidence

            matrix_area, mat_edges, mat_inc = _integrate_surfaces(final_matrix_tags)
            inclusion_area, inc_edges, inc_inc = _integrate_surfaces(final_inclusion_tags)

            if num_elements == 0:
                min_elem_area = 0.0
                min_jacobian = 0.0

            # Verify conformal 2D mesh topology:
            # 1) Total edge incidence across (Matrix U Inclusions) is 2 for every interior
            #    edge and 1 for every boundary / void-wall edge (zero T-junctions / hanging nodes).
            # 2) Every 1D mesh edge generated on interface_curves appears identically in BOTH
            #    mat_edges and inc_edges (including quadratic mid-edge nodes).
            total_edge_inc: Dict[Tuple[int, ...], int] = dict(mat_inc)
            for ek, cnt in inc_inc.items():
                total_edge_inc[ek] = total_edge_inc.get(ek, 0) + cnt

            bdy_1d_edges: Set[Tuple[int, ...]] = set()
            for ctag in exterior_curves | set(void_wall_curves):
                ets_1d, _, ens_1d = gmsh.model.mesh.getElements(1, int(ctag))
                for et1, en1 in zip(ets_1d, ens_1d):
                    if len(en1) == 0:
                        continue
                    n_per_1d = int(gmsh.model.mesh.getElementProperties(int(et1))[3])
                    arr1 = np.asarray(en1, dtype=np.int64).reshape(-1, n_per_1d)
                    for r1 in arr1:
                        if n_per_1d == 2:
                            bdy_1d_edges.add(_canonical_edge_key([int(r1[0]), int(r1[1])]))
                        elif n_per_1d == 3:
                            # Gmsh 3-node line (etype 8) ordering is [end0, end1, mid]
                            bdy_1d_edges.add(
                                _canonical_edge_key([int(r1[0]), int(r1[2]), int(r1[1])])
                            )

            conformal = True
            for ek, cnt in total_edge_inc.items():
                if ek in bdy_1d_edges:
                    if cnt != 1:
                        conformal = False
                        break
                else:
                    if cnt != 2:
                        conformal = False
                        break

            if conformal and interface_curves and final_inclusion_tags and final_matrix_tags:
                shared_phase_edges = mat_edges & inc_edges
                for ctag in interface_curves:
                    ets_if, _, ens_if = gmsh.model.mesh.getElements(1, int(ctag))
                    for et1, en1 in zip(ets_if, ens_if):
                        if len(en1) == 0:
                            continue
                        n_per_1d = int(gmsh.model.mesh.getElementProperties(int(et1))[3])
                        arr1 = np.asarray(en1, dtype=np.int64).reshape(-1, n_per_1d)
                        for r1 in arr1:
                            if n_per_1d == 2:
                                ik = _canonical_edge_key([int(r1[0]), int(r1[1])])
                            else:
                                ik = _canonical_edge_key(
                                    [int(r1[0]), int(r1[2]), int(r1[1])]
                                )
                            if ik not in shared_phase_edges:
                                conformal = False
                                break

            total_area = matrix_area + inclusion_area
            void_area = max(0.0, rve_area - total_area)
            inc_vf = inclusion_area / rve_area if rve_area > 0.0 else 0.0
            void_vf = void_area / rve_area if rve_area > 0.0 else 0.0

            physical_groups = tuple(
                (int(dim), gmsh.model.getPhysicalName(dim, tag))
                for dim, tag in gmsh.model.getPhysicalGroups()
            )

            # 10. Write .msh and .vtk
            msh_path = f"{self.mesh_name}.msh"
            vtk_path = f"{self.mesh_name}.vtk"
            parent_dir = Path(msh_path).parent
            if str(parent_dir) not in ("", "."):
                parent_dir.mkdir(parents=True, exist_ok=True)
            gmsh.option.setNumber("Mesh.Binary", 0)
            gmsh.write(msh_path)
            gmsh.write(vtk_path)

            return IrregularMesh2DResult(
                msh_path=msh_path,
                vtk_path=vtk_path,
                inclusion_group_name=inclusion_group_name,
                num_nodes=int(len(node_tags)),
                num_elements=int(num_elements),
                element_order=int(max_order),
                element_types=tuple(sorted(element_types_seen)),
                matrix_area=float(matrix_area),
                inclusion_area=float(inclusion_area),
                void_area=float(void_area),
                total_area=float(total_area),
                rve_area=float(rve_area),
                inclusion_area_fraction=float(inc_vf),
                void_area_fraction=float(void_vf),
                min_element_area=float(min_elem_area),
                min_jacobian=float(min_jacobian),
                inverted_element_count=int(inverted_count),
                conformal_interface=bool(conformal),
                physical_groups=physical_groups,
                periodicity_checked=bool(check_periodicity and periodic_pairs),
                periodicity_passed=bool(periodicity_passed),
                periodic_max_discrepancies=periodic_discs,
            )
        finally:
            if gmsh.isInitialized():
                gmsh.finalize()


class VoidMesher2D:
    """Conforming 2D OpenCASCADE/Gmsh mesher for porous pure-matrix 2D RVEs."""

    def __init__(self, mesh_name: str = "VoidPackingRVE2D") -> None:
        if not isinstance(mesh_name, str) or not mesh_name.strip():
            raise ValueError("mesh_name must be a non-empty string.")
        self.mesh_name: str = mesh_name
        _check_gmsh()

    def create_mesh(
        self,
        voids: Sequence[Any],
        boundaries: Sequence[LinearBoundary],
        *,
        mesh_size_factor: Optional[float] = None,
        mesh_controls: Optional[Any] = None,
        check_periodicity: bool = True,
        void_boundary_group: bool = True,
        mirror_across_symmetric: bool = False,
        visualize_gui: bool = False,
        verbose: bool = False,
    ) -> IrregularMesh2DResult:
        """Generate a conforming porous 2D mesh with ``voids`` subtracted from ``Matrix``."""
        return IrregularMesher2D(mesh_name=self.mesh_name).create_mesh(
            particles=(),
            boundaries=boundaries,
            voids=voids,
            mesh_size_factor=mesh_size_factor,
            mesh_controls=mesh_controls,
            check_periodicity=check_periodicity,
            inclusion_group_name="Particles",
            interface_group=False,
            void_boundary_group=void_boundary_group,
            mirror_across_symmetric=mirror_across_symmetric,
            visualize_gui=visualize_gui,
            verbose=verbose,
        )
