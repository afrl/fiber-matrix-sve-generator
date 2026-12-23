"""Conforming periodic 2D triangular meshing for non-circular shaped fibers.

Builds OpenCASCADE 2D geometry for all five shaped cross-section families
(elliptical, kidney/bean, trilobal/multilobal, polygonal/rectangular, hollow
tubular) plus general Fourier/NURBS contours via closed periodic cubic
B-splines (smooth families) or sharp line wires (sharp polygonal sections),
with exact clipping, fragmentation, periodic 1D boundary matching, and
hollow-lumen ``"void"`` or ``"matrix"`` support.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.spatial import KDTree

try:
    import gmsh

    _gmsh_import_error: Optional[BaseException] = None
except (ImportError, OSError) as exc:  # pragma: no cover - environment dependent
    gmsh = None
    _gmsh_import_error = exc

from fiber_matrix.generation.shaped_packing_2d import (
    ShapedFiber2D,
    _boundary_polygon_vertices,
    _compute_rve_area,
    _extract_periodic_shifts,
    _wrap_point_in_boundaries,
)
from fiber_matrix.meshing.mesh_controls import (
    MeshControls,
    apply_mesh_controls_elements_2d,
    compute_gmsh_2d_surface_metrics,
    configure_gmsh_sizing_2d,
)
from fiber_matrix.models.boundary import BoundaryType, LinearBoundary


@dataclass(frozen=True)
class ShapedMesh2DResult:
    """Summary returned after generating a 2D mesh for shaped non-circular fibers."""

    msh_path: str
    vtk_path: str
    num_nodes: int
    num_elements: int
    fiber_area: float
    matrix_area: float
    total_area: float
    rve_area: float
    area_fraction: float
    min_element_area: float
    inverted_element_count: int
    physical_groups: Tuple[Tuple[int, str], ...]
    periodicity_checked: bool
    periodicity_passed: bool
    periodic_max_discrepancies: Dict[str, float]
    element_order: int = 1
    element_types: Tuple[int, ...] = (2,)
    element_type_counts: Dict[str, int] = field(default_factory=dict)
    min_jacobian: float = 0.0
    max_jacobian: float = 0.0


def _check_gmsh() -> None:
    if gmsh is None:
        detail = f" ({_gmsh_import_error})" if _gmsh_import_error is not None else ""
        raise ImportError(
            f"GMSH python library is not available{detail}. Please install gmsh."
        ) from _gmsh_import_error


def _signed_tri_areas_2d(coords: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Compute signed 2D triangle areas ``0.5 * ((x1-x0)(y2-y0) - (y1-y0)(x2-x0))``."""
    if tris.size == 0:
        return np.empty((0,), dtype=np.float64)
    p0 = coords[tris[:, 0]]
    p1 = coords[tris[:, 1]]
    p2 = coords[tris[:, 2]]
    return 0.5 * ((p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0]))


class ShapedFiberMesher2D:
    """Conforming 2D OpenCASCADE/Gmsh mesher for :class:`ShapedFiber2D` packings."""

    def __init__(self, mesh_name: str = "ShapedFiberRVE2D") -> None:
        if not isinstance(mesh_name, str) or not mesh_name.strip():
            raise ValueError("mesh_name must be a non-empty string.")
        self.mesh_name: str = mesh_name
        _check_gmsh()

    @staticmethod
    def _build_closed_wire_2d(
        points_scaled: np.ndarray, *, sharp_polygon: bool
    ) -> Tuple[int, List[int], List[int]]:
        """Create a closed 2D OCC wire from scaled 2D points (either line loop or uniform periodic cubic B-spline)."""
        curve_tags: List[int] = []
        if sharp_polygon:
            pt_tags = [
                gmsh.model.occ.addPoint(float(p[0]), float(p[1]), 0.0)
                for p in points_scaled
            ]
            n = len(pt_tags)
            for i in range(n):
                curve_tags.append(
                    int(gmsh.model.occ.addLine(pt_tags[i], pt_tags[(i + 1) % n]))
                )
        else:
            c_occ = np.roll(points_scaled, 1, axis=0)
            pt_tags = [
                gmsh.model.occ.addPoint(float(p[0]), float(p[1]), 0.0)
                for p in c_occ
            ]
            n = len(pt_tags)
            c_tag = int(
                gmsh.model.occ.addBSpline(
                    pt_tags + [pt_tags[0]],
                    degree=3,
                    knots=list(np.linspace(0.0, 1.0, n + 1)),
                    multiplicities=[1] * (n + 1),
                )
            )
            curve_tags.append(c_tag)
        wire_tag = int(gmsh.model.occ.addWire(curve_tags))
        return wire_tag, curve_tags, pt_tags

    @staticmethod
    def _transform_points_2d(
        pts: np.ndarray, center: np.ndarray, angle: float, shift: np.ndarray, scale_factor: float
    ) -> np.ndarray:
        c = math.cos(angle)
        s = math.sin(angle)
        rot = np.array([[c, -s], [s, c]], dtype=np.float64)
        world = pts @ rot.T + (center + shift)[np.newaxis, :]
        return world * scale_factor

    def create_mesh(
        self,
        fibers: Sequence[ShapedFiber2D],
        boundaries: Sequence[LinearBoundary],
        *,
        mesh_size_factor: Optional[float] = None,
        mesh_controls: Optional[MeshControls] = None,
        check_periodicity: bool = True,
        hollow_lumen_mode: str = "void",
        visualize_gui: bool = False,
        verbose: bool = False,
    ) -> ShapedMesh2DResult:
        """Generate a conforming periodic 2D mesh for shaped non-circular fibers.

        Parameters
        ----------
        fibers : Sequence[ShapedFiber2D]
            Packed 2D shaped fibers.
        boundaries : Sequence[LinearBoundary]
            Closed chain of 2D RVE boundaries.
        mesh_size_factor : float, optional
            Target element size. If ``None``, auto-computed from feature size.
        check_periodicity : bool, optional
            If True, verify bidirectional KDTree node matching on all periodic pairs.
        hollow_lumen_mode : ``{"void", "matrix"}``, optional
            Handling of internal holes in hollow tubular fibers. Default ``"void"``
            removes inner lumens so meshed total area equals ``A_RVE - sum(A_inner)``;
            ``"matrix"`` keeps matrix material inside the lumen.
        """
        _check_gmsh()
        if not boundaries:
            raise ValueError("No boundaries provided.")
        if hollow_lumen_mode not in ("void", "matrix"):
            raise ValueError(
                f"hollow_lumen_mode must be 'void' or 'matrix', got {hollow_lumen_mode!r}."
            )
        if mesh_size_factor is not None:
            msf = float(mesh_size_factor)
            if not math.isfinite(msf) or msf <= 0.0:
                raise ValueError(
                    f"mesh_size_factor must be positive and finite, got {mesh_size_factor!r}."
                )
        else:
            msf = None
        if mesh_controls is not None and not isinstance(mesh_controls, MeshControls):
            raise ValueError(
                f"mesh_controls must be a MeshControls instance or None, got {type(mesh_controls).__name__}."
            )

        fiber_list = list(fibers)
        rve_verts = _boundary_polygon_vertices(boundaries)
        rve_area = _compute_rve_area(boundaries)
        coords_min = rve_verts.min(axis=0)
        coords_max = rve_verts.max(axis=0)
        rve_extent = float(np.linalg.norm(coords_max - coords_min))
        if rve_extent <= 0.0:
            raise ValueError("RVE boundary extent must be positive.")
        scale_factor = 1.0 / rve_extent

        gmsh.initialize()
        try:
            gmsh.option.setNumber("General.Terminal", 1 if verbose else 0)
            gmsh.model.add(self.mesh_name)

            # 1. Build scaled RVE face from ordered boundary vertices
            rve_pts_scaled = rve_verts * scale_factor
            rve_pt_tags = [
                gmsh.model.occ.addPoint(float(p[0]), float(p[1]), 0.0)
                for p in rve_pts_scaled
            ]
            rve_line_tags = [
                gmsh.model.occ.addLine(
                    rve_pt_tags[i], rve_pt_tags[(i + 1) % len(rve_pt_tags)]
                )
                for i in range(len(rve_pt_tags))
            ]
            rve_wire = gmsh.model.occ.addWire(rve_line_tags)
            rve_face = gmsh.model.occ.addPlaneSurface([rve_wire])
            rve_dimtag = (2, int(rve_face))

            # 2. Build scaled OCC faces for all fibers and overlapping periodic images
            shifts = _extract_periodic_shifts(boundaries, max_ring=1)
            fiber_dimtags: List[Tuple[int, int]] = []
            lumen_dimtags: List[Tuple[int, int]] = []

            for f in fiber_list:
                wrapped_center = _wrap_point_in_boundaries(f.center, boundaries)
                sec = f.section
                br = sec.bounding_radius
                tol_bbox = br * 1.08

                outer_local = (
                    sec.outer_vertices
                    if (sec.is_polygonal and sec.outer_vertices is not None)
                    else sec.outer_control_points
                )
                inner_local: Optional[np.ndarray] = None
                inner_is_sharp = False
                if sec.is_hollow:
                    inner_is_sharp = bool(sec.is_polygonal and sec.inner_vertices is not None)
                    inner_local = (
                        sec.inner_vertices
                        if inner_is_sharp
                        else sec.inner_control_points
                    )

                for sh in shifts:
                    c_img = wrapped_center + sh
                    if (
                        c_img[0] < coords_min[0] - tol_bbox
                        or c_img[0] > coords_max[0] + tol_bbox
                        or c_img[1] < coords_min[1] - tol_bbox
                        or c_img[1] > coords_max[1] + tol_bbox
                    ):
                        continue

                    outer_scaled = self._transform_points_2d(
                        outer_local, wrapped_center, f.angle, sh, scale_factor
                    )
                    outer_wire, _, _ = self._build_closed_wire_2d(
                        outer_scaled, sharp_polygon=sec.is_polygonal
                    )

                    if sec.is_hollow and inner_local is not None:
                        inner_scaled = self._transform_points_2d(
                            inner_local, wrapped_center, f.angle, sh, scale_factor
                        )
                        inner_wire, _, _ = self._build_closed_wire_2d(
                            inner_scaled, sharp_polygon=inner_is_sharp
                        )
                        ring_face = gmsh.model.occ.addPlaneSurface([outer_wire, inner_wire])
                        fiber_dimtags.append((2, int(ring_face)))
                        if hollow_lumen_mode == "void":
                            # Separate inner disk wire/face to subtract lumen from RVE
                            inner_wire_cut, _, _ = self._build_closed_wire_2d(
                                inner_scaled, sharp_polygon=inner_is_sharp
                            )
                            lumen_face = gmsh.model.occ.addPlaneSurface([inner_wire_cut])
                            lumen_dimtags.append((2, int(lumen_face)))
                    else:
                        f_face = gmsh.model.occ.addPlaneSurface([outer_wire])
                        fiber_dimtags.append((2, int(f_face)))

            gmsh.model.occ.synchronize()

            # 3. Clip fiber and lumen faces to RVE domain and filter tiny grazing slivers
            scaled_rve_area = rve_area * (scale_factor**2)
            sliver_tol = 1e-11 * scaled_rve_area

            def _clip_faces(faces: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
                if not faces:
                    return []
                clipped, _ = gmsh.model.occ.intersect(
                    faces, [rve_dimtag], removeObject=True, removeTool=False
                )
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
                return kept

            clipped_fibers = _clip_faces(fiber_dimtags)
            clipped_lumens = _clip_faces(lumen_dimtags)
            gmsh.model.occ.synchronize()

            # 4. Unified OCC fragmentation and material classification
            tools = clipped_fibers + clipped_lumens
            if tools:
                out_dt, out_map = gmsh.model.occ.fragment([rve_dimtag], tools)
                if not out_map:
                    raise RuntimeError("GMSH OCC fragment returned an empty entity map.")
                n_fib = len(clipped_fibers)
                rve_tags = {int(dt[1]) for dt in out_map[0] if dt[0] == 2}
                fib_tags = {
                    int(dt[1])
                    for mapped in out_map[1 : 1 + n_fib]
                    for dt in mapped
                    if dt[0] == 2
                }
                lumen_tags = {
                    int(dt[1])
                    for mapped in out_map[1 + n_fib :]
                    for dt in mapped
                    if dt[0] == 2
                }
                if lumen_tags:
                    gmsh.model.occ.remove(
                        [(2, t) for t in sorted(lumen_tags)], recursive=True
                    )
                final_fiber_tags = sorted(fib_tags - lumen_tags)
                final_matrix_tags = sorted(rve_tags - fib_tags - lumen_tags)
                surviving_2d = [(2, t) for t in final_fiber_tags + final_matrix_tags]
            else:
                surviving_2d = [rve_dimtag]
                final_fiber_tags = []
                final_matrix_tags = [rve_dimtag[1]]

            # Scale surviving geometry back to physical coordinates
            inv_scale = 1.0 / scale_factor
            gmsh.model.occ.dilate(
                surviving_2d, 0.0, 0.0, 0.0, inv_scale, inv_scale, inv_scale
            )
            gmsh.model.occ.synchronize()

            # Clean any orphan 1D/0D entities left after lumen removal
            if lumen_dimtags:
                solid_2d = set(final_fiber_tags) | set(final_matrix_tags)
                orphan_1d = [
                    (1, int(tag))
                    for _, tag in gmsh.model.getEntities(1)
                    if not (
                        set(int(s) for s in gmsh.model.getAdjacencies(1, tag)[0]) & solid_2d
                    )
                ]
                if orphan_1d:
                    gmsh.model.occ.remove(orphan_1d, recursive=True)
                    gmsh.model.occ.synchronize()

            # 5. Periodic 1D boundary curve matching
            lines = gmsh.model.getEntities(1)
            boundary_line_map: Dict[LinearBoundary, List[int]] = {b: [] for b in boundaries}
            bnd_tol = max(rve_extent * 1e-6, 1e-14)
            for _, tag in lines:
                com = gmsh.model.occ.getCenterOfMass(1, int(tag))
                com_2d = np.array([com[0], com[1]], dtype=np.float64)
                for b in boundaries:
                    if b.get_distance_to_fiber(com_2d) < bnd_tol:
                        boundary_line_map[b].append(int(tag))

            periodic_pairs: List[Tuple[str, List[int], List[int], np.ndarray, bool]] = []
            for b in boundaries:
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
                        matched_s, matched_p = (
                            self._match_periodic_curves(sec_tags, pri_tags, trans, rve_extent)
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
                        if matched_s:
                            try:
                                gmsh.model.mesh.setPeriodic(
                                    1, matched_s, matched_p, translation
                                )
                            except Exception as err:
                                if "No corresponding point" not in str(err):
                                    raise
                                old_tol = gmsh.option.getNumber("Geometry.Tolerance")
                                try:
                                    gmsh.option.setNumber(
                                        "Geometry.Tolerance", max(old_tol, 1e-6 * rve_extent)
                                    )
                                    gmsh.model.mesh.setPeriodic(
                                        1, matched_s, matched_p, translation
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
            if final_fiber_tags:
                pg_f = gmsh.model.addPhysicalGroup(2, final_fiber_tags)
                gmsh.model.setPhysicalName(2, pg_f, "Fibers")

            # 7. Mesh sizing & element generation
            if msf is None:
                if fiber_list:
                    min_feat = min(f.section.inscribed_radius for f in fiber_list)
                    target_h = float(np.clip(0.28 * min_feat, rve_extent / 120.0, rve_extent / 12.0))
                else:
                    target_h = rve_extent / 16.0
            else:
                target_h = msf

            if mesh_controls is not None:
                ext_curves = sorted(
                    {t for tlist in boundary_line_map.values() for t in tlist}
                )
                configure_gmsh_sizing_2d(
                    mesh_controls,
                    base_size=target_h,
                    rve_extent=rve_extent,
                    boundaries=boundaries,
                    periodic_shifts=shifts,
                    exterior_curves=ext_curves,
                )
                apply_mesh_controls_elements_2d(
                    mesh_controls,
                    rve_extent=rve_extent,
                    boundaries=boundaries,
                    boundary_line_map=boundary_line_map,
                    periodic_pairs=periodic_pairs,
                )
            else:
                gmsh.option.setNumber("Mesh.MeshSizeMin", 0.1 * target_h)
                gmsh.option.setNumber("Mesh.MeshSizeMax", target_h)
                gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 18)
                gmsh.model.mesh.setSize(gmsh.model.getEntities(0), target_h)
                gmsh.model.mesh.generate(2)

            if visualize_gui:  # pragma: no cover - interactive GUI
                gmsh.fltk.run()

            # 8. Periodicity verification across ALL boundary curves of every periodic pair
            periodicity_passed = True
            periodic_discs: Dict[str, float] = {}
            if periodic_pairs:
                per_tol = max(rve_extent * 1e-5, 1e-12)
                for label, s_tags, p_tags, trans, fully_matched in periodic_pairs:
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

            # 9. Compute exact signed 2D Gauss-quadrature mesh areas and element quality
            metrics = compute_gmsh_2d_surface_metrics(
                {
                    "Matrix": final_matrix_tags,
                    "Fibers": final_fiber_tags,
                }
            )
            p_areas = metrics["phase_areas"]
            fiber_area = float(p_areas.get("Fibers", 0.0))
            matrix_area = float(p_areas.get("Matrix", 0.0))
            total_area = fiber_area + matrix_area
            area_fraction = fiber_area / rve_area if rve_area > 0.0 else 0.0
            min_area = float(metrics["min_element_area"])
            inverted = int(metrics["inverted_element_count"])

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

            return ShapedMesh2DResult(
                msh_path=msh_path,
                vtk_path=vtk_path,
                num_nodes=int(metrics["num_nodes"]),
                num_elements=int(metrics["num_elements"]),
                fiber_area=fiber_area,
                matrix_area=matrix_area,
                total_area=total_area,
                rve_area=rve_area,
                area_fraction=area_fraction,
                min_element_area=min_area,
                inverted_element_count=inverted,
                physical_groups=physical_groups,
                periodicity_checked=bool(check_periodicity and periodic_pairs),
                periodicity_passed=periodicity_passed,
                periodic_max_discrepancies=periodic_discs,
                element_order=int(metrics["element_order"]),
                element_types=tuple(metrics["element_types"]),
                element_type_counts=dict(metrics["element_type_counts"]),
                min_jacobian=float(metrics["min_jacobian"]),
                max_jacobian=float(metrics["max_jacobian"]),
            )
        finally:
            if gmsh.isInitialized():
                gmsh.finalize()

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
        tol = max(rve_extent * 1e-4, 1e-12)
        trans_3d = np.array([trans_2d[0], trans_2d[1], 0.0], dtype=np.float64)

        for s_tag in secondary_tags:
            s_com = np.asarray(gmsh.model.occ.getCenterOfMass(1, s_tag), dtype=np.float64)
            s_len = abs(float(gmsh.model.occ.getMass(1, s_tag)))
            exp_p = s_com - trans_3d
            best_idx = -1
            best_dist = tol
            for idx, p_tag in enumerate(remaining):
                p_com = np.asarray(gmsh.model.occ.getCenterOfMass(1, p_tag), dtype=np.float64)
                p_len = abs(float(gmsh.model.occ.getMass(1, p_tag)))
                if abs(s_len - p_len) > max(1e-3 * max(s_len, p_len), tol):
                    continue
                dist = float(np.linalg.norm(p_com - exp_p))
                if dist < best_dist:
                    best_dist = dist
                    best_idx = idx
            if best_idx != -1:
                matched_s.append(s_tag)
                matched_p.append(remaining.pop(best_idx))
        return matched_s, matched_p

    @staticmethod
    def _collect_curve_nodes_2d(curve_tags: Sequence[int]) -> np.ndarray:
        nodes: Dict[int, np.ndarray] = {}
        for ctag in curve_tags:
            ntags, coords, _ = gmsh.model.mesh.getNodes(1, int(ctag), includeBoundary=True)
            if len(ntags) == 0:
                continue
            pts = np.asarray(coords, dtype=np.float64).reshape(-1, 3)[:, :2]
            for idx, nt in enumerate(ntags):
                nodes[int(nt)] = pts[idx]
        if not nodes:
            return np.empty((0, 2), dtype=np.float64)
        return np.asarray(list(nodes.values()), dtype=np.float64)
