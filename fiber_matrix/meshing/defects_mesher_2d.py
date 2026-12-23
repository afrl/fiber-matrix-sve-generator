"""Conforming 2D OpenCASCADE/Gmsh mesher with full 2D defects parity.

Supports:
1. Irregular 2D pores (:class:`Pore2D`): subtracted cleanly from the 2D RVE
   (with periodic ghost handling and optional ``"VoidBoundary"`` 1D group).
2. Prescribed interfacial debond arcs (:class:`DebondArc2D`): explicitly splits
   the target fiber's circular OCC boundary at exact endpoints ``theta0`` and
   ``theta0 + delta_theta`` (including periodic ghost copies inside the RVE) so
   2D mesh edges conform strictly to the arc endpoints, then splits strictly the
   target arc edges via :func:`split_mesh_interfaces` (tagging ``"Debond_Fiber"``
   and ``"Debond_Matrix"`` when ``emit_cohesive=False``, or emitting zero-thickness
   ``quad4`` cohesive elements when ``emit_cohesive=True``).
3. Pre-existing matrix microcracks (:class:`MatrixMicrocrack2D`): embeds 1D crack
   polylines conformally into the 2D matrix face via ``occ.fragment`` and splits
   interior crack nodes via :func:`split_mesh_interfaces` embedded-crack mode
   (tagging ``"Microcrack_Pos"`` / ``"Microcrack_Neg"`` while keeping crack-tip
   endpoints tied with ``m == 1``).
4. Optional fiber coatings (:class:`CoatingSpec`) and post-meshing cohesive zone
   insertion in a single consistent topological pass.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.spatial import KDTree

try:
    import gmsh

    _gmsh_import_error: Optional[BaseException] = None
except (ImportError, OSError) as exc:  # pragma: no cover - environment dependent
    gmsh = None
    _gmsh_import_error = exc

from fiber_matrix.generation.shaped_packing_2d import (
    _boundary_polygon_vertices,
    _compute_rve_area,
    _extract_periodic_shifts,
    _wrap_point_in_boundaries,
)
from fiber_matrix.meshing.cohesive import split_mesh_interfaces
from fiber_matrix.meshing.mesh_controls import (
    GMSH_2D_ELEMENT_NAMES,
    MeshControls,
    apply_mesh_controls_elements_2d,
    compute_gmsh_2d_surface_metrics,
    configure_gmsh_sizing_2d,
)
from fiber_matrix.models.boundary import BoundaryType, LinearBoundary
from fiber_matrix.models.coating import CoatingSpec
from fiber_matrix.models.cross_section import _point_in_polygon_batch
from fiber_matrix.models.defects_2d import (
    DebondArc2D,
    MatrixMicrocrack2D,
    Pore2D,
)
from fiber_matrix.models.fiber import Fiber, PeriodicPrimaryFiber


@dataclass(frozen=True)
class DefectsMesh2DResult:
    """Summary returned by :class:`DefectsMesher2D.create_mesh`."""

    msh_path: str
    vtk_path: str
    num_nodes: int
    num_elements: int
    matrix_area: float
    fiber_area: float
    interphase_area: float
    void_area: float
    rve_area: float
    fiber_vf: float
    void_vf: float
    min_element_area: float
    inverted_element_count: int
    physical_groups: Tuple[Tuple[int, str], ...]
    num_debond_edges: int
    num_microcrack_edges: int
    num_cohesive_elements: int
    periodicity_checked: bool
    periodicity_passed: bool
    element_order: int = 1
    element_types: Tuple[int, ...] = (2,)
    element_type_counts: Dict[str, int] = field(default_factory=dict)
    min_jacobian: float = 0.0
    max_jacobian: float = 0.0
    periodic_max_discrepancies: Dict[str, float] = field(default_factory=dict)


def _check_gmsh() -> None:
    if gmsh is None:
        detail = f" ({_gmsh_import_error})" if _gmsh_import_error is not None else ""
        raise ImportError(
            f"GMSH python library is not available{detail}. Please install gmsh."
        ) from _gmsh_import_error


def _build_split_circle_disk(
    cx: float,
    cy: float,
    radius: float,
    split_angles: Sequence[float],
) -> Tuple[int, List[int]]:
    """Build a 2D circular OCC face split explicitly at ``split_angles`` (radians).

    Inserts intermediate vertices whenever an angular gap is ``>= 0.9 * pi``
    because OpenCASCADE ``addCircleArc`` requires spans strictly less than ``pi``.
    Returns ``(surface_tag, boundary_vertex_tags_at_split_angles)``.
    """
    two_pi = 2.0 * math.pi
    raw = sorted(float(a % two_pi) for a in split_angles)
    dedup: List[float] = []
    for a in raw:
        if not dedup or (a - dedup[-1]) > 1e-7:
            dedup.append(a)
    if len(dedup) >= 2 and (two_pi - dedup[-1] + dedup[0]) <= 1e-7:
        dedup.pop()

    if not dedup:
        dedup = [0.0, 2.0 * math.pi / 3.0, 4.0 * math.pi / 3.0]

    # Subdivide any gap >= 0.9 * pi so every OCC circle arc is strictly < pi
    angles_full: List[float] = []
    n_base = len(dedup)
    for i in range(n_base):
        a0 = dedup[i]
        a1 = dedup[(i + 1) % n_base]
        span = (a1 - a0) % two_pi
        if span <= 1e-12:
            span = two_pi
        n_sub = max(1, int(math.ceil(span / (0.85 * math.pi))))
        for k in range(n_sub):
            angles_full.append((a0 + (k / float(n_sub)) * span) % two_pi)

    center_pt = gmsh.model.occ.addPoint(cx, cy, 0.0)
    ring_pts = [
        gmsh.model.occ.addPoint(
            cx + radius * math.cos(a),
            cy + radius * math.sin(a),
            0.0,
        )
        for a in angles_full
    ]

    arc_tags: List[int] = []
    n_pts = len(ring_pts)
    for i in range(n_pts):
        arc_tags.append(
            int(
                gmsh.model.occ.addCircleArc(
                    ring_pts[i], center_pt, ring_pts[(i + 1) % n_pts]
                )
            )
        )

    wire_tag = int(gmsh.model.occ.addWire(arc_tags))
    surf_tag = int(gmsh.model.occ.addPlaneSurface([wire_tag]))
    gmsh.model.occ.remove([(0, center_pt)], recursive=False)
    return surf_tag, ring_pts


def _build_closed_pore_face(
    points_scaled: np.ndarray, *, sharp_polygon: bool
) -> int:
    """Create a closed 2D OCC plane surface from scaled pore boundary points."""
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
        curve_tags.append(
            int(
                gmsh.model.occ.addBSpline(
                    pt_tags + [pt_tags[0]],
                    degree=3,
                    knots=list(np.linspace(0.0, 1.0, n + 1)),
                    multiplicities=[1] * (n + 1),
                )
            )
        )
    wire_tag = int(gmsh.model.occ.addWire(curve_tags))
    return int(gmsh.model.occ.addPlaneSurface([wire_tag]))


def _point_to_polyline_dist(pt: np.ndarray, poly: np.ndarray) -> float:
    """Minimum distance from 2D point ``pt`` to open polyline ``poly``."""
    a = poly[:-1]
    b = poly[1:]
    ab = b - a
    ab2 = np.sum(ab * ab, axis=1)
    ap = pt[np.newaxis, :] - a
    t = np.where(ab2 > 1e-30, np.sum(ap * ab, axis=1) / np.maximum(ab2, 1e-30), 0.0)
    t = np.clip(t, 0.0, 1.0)
    proj = a + t[:, np.newaxis] * ab
    return float(np.min(np.linalg.norm(pt[np.newaxis, :] - proj, axis=1)))


class DefectsMesher2D:
    """2D OpenCASCADE/Gmsh mesher supporting irregular pores, debond arcs, and microcracks."""

    def __init__(self, mesh_name: str = "FiberMatrixDefects2D") -> None:
        if not isinstance(mesh_name, str) or not mesh_name.strip():
            raise ValueError("mesh_name must be a non-empty string.")
        self.mesh_name: str = mesh_name
        _check_gmsh()

    def create_mesh(
        self,
        fibers: Sequence[PeriodicPrimaryFiber],
        boundaries: Sequence[LinearBoundary],
        *,
        pores: Optional[Sequence[Pore2D]] = None,
        debond_arcs: Optional[Sequence[DebondArc2D]] = None,
        matrix_microcracks: Optional[Sequence[MatrixMicrocrack2D]] = None,
        coating: Optional[CoatingSpec] = None,
        cohesive_interfaces: Optional[Sequence[Tuple[str, str]]] = None,
        cohesive_group_names: Optional[Mapping[Tuple[str, str], str]] = None,
        mesh_size_factor: float = 1.0,
        mesh_controls: Optional[MeshControls] = None,
        void_boundary_group: bool = True,
        check_periodicity: bool = False,
        visualize_gui: bool = False,
        verbose: bool = False,
    ) -> DefectsMesh2DResult:
        """Generate a conforming 2D mesh containing optional pores, debond arcs, and microcracks.

        Parameters
        ----------
        fibers : Sequence[PeriodicPrimaryFiber]
            Primary fibers in the 2D RVE.
        boundaries : Sequence[LinearBoundary]
            Closed chain of 2D RVE boundaries.
        pores : Optional[Sequence[Pore2D]], optional
            Irregular 2D pores to subtract from the RVE.
        debond_arcs : Optional[Sequence[DebondArc2D]], optional
            Prescribed interfacial debond arcs on selected fibers.
        matrix_microcracks : Optional[Sequence[MatrixMicrocrack2D]], optional
            Pre-existing 1D crack polylines embedded inside the 2D matrix.
        coating : Optional[CoatingSpec], optional
            Optional single- or multi-layer fiber coating specification.
        cohesive_interfaces : Optional[Sequence[Tuple[str, str]]], optional
            Optional additional bulk interface pairs for zero-thickness ``quad4``
            cohesive zone insertion.
        cohesive_group_names : Optional[Mapping[Tuple[str, str], str]], optional
            Optional custom cohesive physical group names.
        mesh_size_factor : float, optional
            Global target mesh element size. Default ``1.0``.
        void_boundary_group : bool, optional
            If ``True`` (default) and pores are present, tags internal pore
            cavity boundary curves in the 1D physical group ``"VoidBoundary"``.
        check_periodicity : bool, optional
            If ``True``, verifies bidirectional periodic node pairing.
        visualize_gui : bool, optional
            If ``True``, opens Gmsh GUI.
        verbose : bool, optional
            If ``True``, prints Gmsh terminal output.

        Returns
        -------
        DefectsMesh2DResult
        """
        _check_gmsh()
        if not boundaries:
            raise ValueError("No boundaries provided.")
        if coating is not None and not isinstance(coating, CoatingSpec):
            raise ValueError(
                f"coating must be a CoatingSpec instance or None, got {type(coating).__name__}."
            )
        msf = float(mesh_size_factor)
        if not math.isfinite(msf) or msf <= 0.0:
            raise ValueError(
                f"mesh_size_factor must be positive and finite, got {mesh_size_factor!r}."
            )

        fiber_list = list(fibers)
        boundary_list = list(boundaries)
        pore_list = list(pores) if pores is not None else []
        arc_list = list(debond_arcs) if debond_arcs is not None else []
        crack_list = list(matrix_microcracks) if matrix_microcracks is not None else []
        coh_ifaces = list(cohesive_interfaces) if cohesive_interfaces is not None else []

        if mesh_controls is not None and not isinstance(mesh_controls, MeshControls):
            raise ValueError(
                f"mesh_controls must be a MeshControls instance or None, got {type(mesh_controls).__name__}."
            )
        if mesh_controls is not None and (arc_list or crack_list or coh_ifaces):
            mesh_controls.validate_cohesive_compatibility(
                has_cohesive_or_cracks=True, dim=2
            )

        # Map primary fiber index -> list of DebondArc2D and validate indices
        fiber_idx_map: Dict[int, PeriodicPrimaryFiber] = {}
        for pos, f in enumerate(fiber_list):
            f_idx = int(getattr(f, "index", pos))
            fiber_idx_map[f_idx] = f
        for arc in arc_list:
            if arc.fiber_index not in fiber_idx_map:
                raise ValueError(
                    f"DebondArc2D references fiber_index={arc.fiber_index}, "
                    f"which is not present in fibers (valid indices: {sorted(fiber_idx_map.keys())})."
                )

        arcs_by_fiber: Dict[int, List[DebondArc2D]] = {}
        for arc in arc_list:
            arcs_by_fiber.setdefault(arc.fiber_index, []).append(arc)

        rve_poly = _boundary_polygon_vertices(boundary_list)
        rve_area = _compute_rve_area(boundary_list)
        coords_min = rve_poly.min(axis=0)
        coords_max = rve_poly.max(axis=0)
        rve_extent = float(np.linalg.norm(coords_max - coords_min))
        if rve_extent <= 0.0:
            raise ValueError("RVE boundary extent must be positive.")
        scale_factor = 1.0 / rve_extent

        msh_path = self.mesh_name + ".msh"
        vtk_path = self.mesh_name + ".vtk"

        # Record all active fiber copies (primary + periodic ghosts overlapping RVE bbox)
        # so the post-meshing spatial_filter resolves exact nearest fiber copy cleanly.
        active_fiber_copies: List[Tuple[int, np.ndarray, float]] = []
        crack_group_names: List[str] = []
        crack_ref_normals: Dict[str, np.ndarray] = {}
        periodicity_checked = False
        periodicity_passed = True

        gmsh.initialize()
        try:
            gmsh.option.setNumber("General.Terminal", 1 if verbose else 0)
            gmsh.model.add(self.mesh_name)

            # 1. Build scaled RVE face from ordered boundary chain
            rve_pts_scaled = rve_poly * scale_factor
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

            # 2. Build fibers (+ periodic ghosts), splitting circles explicitly at debond endpoints
            cum_thicknesses = coating.cumulative_thicknesses if coating is not None else ()
            cum_offsets = coating.cumulative_offsets if coating is not None else ()
            extra_extent = coating.max_outer_extent_increase if coating is not None else 0.0
            max_r = max((f.radius for f in fiber_list), default=0.0) + extra_extent

            fiber_disks: List[int] = []
            coating_layer_disks: List[List[int]] = (
                [[] for _ in range(coating.num_layers)] if coating is not None else []
            )
            debond_endpoint_pts: List[Tuple[int, int]] = []

            def _overlaps_bbox(center: np.ndarray, rad: float) -> bool:
                tol = (rad + extra_extent) * 1.08
                return not (
                    center[0] < coords_min[0] - tol
                    or center[0] > coords_max[0] + tol
                    or center[1] < coords_min[1] - tol
                    or center[1] > coords_max[1] + tol
                )

            def _add_coating_for_copy(center: np.ndarray, rad: float) -> None:
                for k, (ct, coff) in enumerate(zip(cum_thicknesses, cum_offsets)):
                    r_k = rad + ct
                    cx_k = center[0] + coff[0]
                    cy_k = center[1] + coff[1]
                    coating_layer_disks[k].append(
                        int(
                            gmsh.model.occ.addDisk(
                                cx_k * scale_factor,
                                cy_k * scale_factor,
                                0.0,
                                r_k * scale_factor,
                                r_k * scale_factor,
                            )
                        )
                    )

            def _add_fiber_copy(f_idx: int, center: np.ndarray, rad: float) -> None:
                active_fiber_copies.append((f_idx, center.copy(), rad))
                f_arcs = arcs_by_fiber.get(f_idx)
                if f_arcs:
                    split_angles: List[float] = []
                    for arc in f_arcs:
                        a0, a1 = arc.split_angles_mod_2pi
                        split_angles.extend([a0, a1])
                    surf_tag, _ = _build_split_circle_disk(
                        center[0] * scale_factor,
                        center[1] * scale_factor,
                        rad * scale_factor,
                        split_angles,
                    )
                    fiber_disks.append(surf_tag)
                    # Also add explicit 0D fragment points for arc endpoints strictly inside RVE
                    for ang in split_angles:
                        ep = center + rad * np.array(
                            [math.cos(ang), math.sin(ang)], dtype=np.float64
                        )
                        if bool(_point_in_polygon_batch(ep[np.newaxis, :], rve_poly)[0]):
                            # Skip endpoints sitting right on an RVE boundary edge
                            min_bdist = min(
                                float(b.get_distance_to_fiber(ep)) for b in boundary_list
                            )
                            if min_bdist > max(1e-6 * rve_extent, 1e-12):
                                ptag = int(
                                    gmsh.model.occ.addPoint(
                                        ep[0] * scale_factor,
                                        ep[1] * scale_factor,
                                        0.0,
                                    )
                                )
                                debond_endpoint_pts.append((0, ptag))
                else:
                    fiber_disks.append(
                        int(
                            gmsh.model.occ.addDisk(
                                center[0] * scale_factor,
                                center[1] * scale_factor,
                                0.0,
                                rad * scale_factor,
                                rad * scale_factor,
                            )
                        )
                    )
                if coating is not None:
                    _add_coating_for_copy(center, rad)

            for pos, f in enumerate(fiber_list):
                f_idx = int(getattr(f, "index", pos))
                if hasattr(f, "calc_ghost_fibers"):
                    f.calc_ghost_fibers(boundary_list, max_fiber_radius=max_r)
                c_prim = np.asarray(f.center, dtype=np.float64)
                if _overlaps_bbox(c_prim, float(f.radius)):
                    _add_fiber_copy(f_idx, c_prim, float(f.radius))
                for g in getattr(f, "ghost_fibers", []):
                    c_g = np.asarray(g.center, dtype=np.float64)
                    if _overlaps_bbox(c_g, float(g.radius)):
                        _add_fiber_copy(f_idx, c_g, float(g.radius))

            # 3. Build irregular 2D pores (+ periodic images overlapping RVE bbox)
            shifts = _extract_periodic_shifts(boundary_list, max_ring=1)
            pore_faces: List[int] = []
            for pore in pore_list:
                wc = _wrap_point_in_boundaries(pore.center, boundary_list)
                br = pore.bounding_radius
                tol_p = br * 1.08
                base_shift = wc - pore.center
                for sh in shifts:
                    c_img = wc + sh
                    if (
                        c_img[0] < coords_min[0] - tol_p
                        or c_img[0] > coords_max[0] + tol_p
                        or c_img[1] < coords_min[1] - tol_p
                        or c_img[1] > coords_max[1] + tol_p
                    ):
                        continue
                    pts_world = pore.world_control_points(shift=base_shift + sh)
                    pore_faces.append(
                        _build_closed_pore_face(
                            pts_world * scale_factor,
                            sharp_polygon=pore.contour.is_polygonal,
                        )
                    )

            # 4. Build embedded 1D matrix microcrack polylines
            crack_tool_dimtags_per_crack: List[List[Tuple[int, int]]] = []
            for c_idx, crack in enumerate(crack_list):
                pts_sc = crack.points * scale_factor
                pt_tags = [
                    int(gmsh.model.occ.addPoint(float(p[0]), float(p[1]), 0.0))
                    for p in pts_sc
                ]
                seg_dts: List[Tuple[int, int]] = []
                for k in range(len(pt_tags) - 1):
                    l_tag = int(gmsh.model.occ.addLine(pt_tags[k], pt_tags[k + 1]))
                    seg_dts.append((1, l_tag))
                crack_tool_dimtags_per_crack.append(seg_dts)
                cname = f"MatrixMicrocrack_Internal_{c_idx}"
                crack_group_names.append(cname)
                crack_ref_normals[cname] = crack.reference_normal()

            gmsh.model.occ.synchronize()

            # 5. Clip 2D faces (fibers, coating layers, pores) to RVE
            scaled_rve_area = rve_area * (scale_factor**2)
            sliver_tol = 1e-11 * scaled_rve_area

            def _clip_faces(face_tags: Sequence[int]) -> List[Tuple[int, int]]:
                if not face_tags:
                    return []
                clipped, _ = gmsh.model.occ.intersect(
                    [(2, t) for t in face_tags],
                    [rve_dimtag],
                    removeObject=True,
                    removeTool=False,
                )
                gmsh.model.occ.synchronize()
                kept: List[Tuple[int, int]] = []
                drop: List[Tuple[int, int]] = []
                for dt in clipped:
                    if dt[0] != 2:
                        continue
                    mass = float(gmsh.model.occ.getMass(2, dt[1]))
                    if mass > sliver_tol:
                        kept.append(dt)
                    else:
                        drop.append(dt)
                if drop:
                    gmsh.model.occ.remove(drop, recursive=True)
                    gmsh.model.occ.synchronize()
                return kept

            clipped_fibers = _clip_faces(fiber_disks)
            clipped_layers = [_clip_faces(lt) for lt in coating_layer_disks]
            clipped_pores = _clip_faces(pore_faces)
            solid_2d_tools = list(clipped_fibers)
            for cl in clipped_layers:
                solid_2d_tools.extend(cl)
            if clipped_pores and solid_2d_tools:
                cut_p, _ = gmsh.model.occ.cut(
                    list(clipped_pores),
                    solid_2d_tools,
                    removeObject=True,
                    removeTool=False,
                )
                area_sliver_tol = 1e-12
                trimmed_pores: List[Tuple[int, int]] = []
                for dt in cut_p:
                    if dt[0] != 2:
                        continue
                    if abs(float(gmsh.model.occ.getMass(2, dt[1]))) <= area_sliver_tol:
                        gmsh.model.occ.remove([dt], recursive=True)
                    else:
                        trimmed_pores.append((2, int(dt[1])))
                clipped_pores = trimmed_pores

            # 6. Unified OCC fragmentation of RVE + fibers + coatings + pores + microcracks + debond vertices
            all_tools: List[Tuple[int, int]] = list(clipped_fibers)
            for cl in clipped_layers:
                all_tools.extend(cl)
            all_tools.extend(clipped_pores)
            for seg_dts in crack_tool_dimtags_per_crack:
                all_tools.extend(seg_dts)
            all_tools.extend(debond_endpoint_pts)

            if all_tools:
                out_dimtags, out_dimtags_map = gmsh.model.occ.fragment(
                    [rve_dimtag], all_tools
                )
                if not out_dimtags_map:
                    raise RuntimeError("GMSH fragment returned empty map.")
            else:
                out_dimtags = [rve_dimtag]
                out_dimtags_map = [[rve_dimtag]]

            # Dilate only unique top-level 2D faces back to physical coordinates so
            # OCC transforms embedded 1D crack curves and 0D debond vertices atomically
            # with their parent faces without duplicating/changing sub-shape counts.
            dilate_targets = sorted({dt for dt in out_dimtags if dt[0] == 2})
            gmsh.model.occ.dilate(
                dilate_targets,
                0.0,
                0.0,
                0.0,
                1.0 / scale_factor,
                1.0 / scale_factor,
                1.0 / scale_factor,
            )
            gmsh.model.occ.synchronize()

            # 7. Classify 2D surfaces & embedded 1D crack curves using strict priority
            rve_2d_tags: Set[int] = {
                int(dt[1]) for dt in out_dimtags_map[0] if dt[0] == 2
            }

            cursor = 1
            raw_fiber_tags: Set[int] = set()
            for i in range(len(clipped_fibers)):
                for dt in out_dimtags_map[cursor + i]:
                    if dt[0] == 2:
                        raw_fiber_tags.add(int(dt[1]))
            cursor += len(clipped_fibers)

            raw_layer_tags: List[Set[int]] = []
            for cl in clipped_layers:
                s_k: Set[int] = set()
                for i in range(len(cl)):
                    for dt in out_dimtags_map[cursor + i]:
                        if dt[0] == 2:
                            s_k.add(int(dt[1]))
                cursor += len(cl)
                raw_layer_tags.append(s_k)

            raw_pore_tags: Set[int] = set()
            for i in range(len(clipped_pores)):
                for dt in out_dimtags_map[cursor + i]:
                    if dt[0] == 2:
                        raw_pore_tags.add(int(dt[1]))
            cursor += len(clipped_pores)

            # Pores subtract ONLY from the Matrix — fibers and interphases stay intact.
            all_raw_layer_tags: Set[int] = set()
            for s_k in raw_layer_tags:
                all_raw_layer_tags.update(s_k)
            pore_surface_tags: Set[int] = raw_pore_tags - raw_fiber_tags - all_raw_layer_tags

            # Remove matrix-only pore cavity faces; identify internal pore wall curves for "VoidBoundary"
            surviving_rve_tags = rve_2d_tags - pore_surface_tags
            void_wall_curves: List[int] = []
            if pore_surface_tags:
                pore_bdy_curves = {
                    abs(int(t))
                    for d, t in gmsh.model.getBoundary(
                        [(2, tag) for tag in sorted(pore_surface_tags)],
                        combined=False,
                        oriented=False,
                        recursive=False,
                    )
                    if d == 1
                }
                surviving_bdy_curves = {
                    abs(int(t))
                    for d, t in gmsh.model.getBoundary(
                        [(2, tag) for tag in sorted(surviving_rve_tags)],
                        combined=False,
                        oriented=False,
                        recursive=False,
                    )
                    if d == 1
                }
                void_wall_curves = sorted(pore_bdy_curves & surviving_bdy_curves)
                gmsh.model.occ.remove(
                    [(2, tag) for tag in sorted(pore_surface_tags)],
                    recursive=False,
                )
                gmsh.model.occ.synchronize()

            # Priority: Fibers > Interphase layers (1..K) > Pores (removed from Matrix only) > Matrix
            final_fiber_tags = sorted((raw_fiber_tags & surviving_rve_tags))
            claimed_tags: Set[int] = set(final_fiber_tags)
            interphase_group_tags: Dict[str, List[int]] = {}
            if coating is not None:
                layer_names = coating.layer_group_names()
                for k, raw_k in enumerate(raw_layer_tags):
                    excl_k = sorted((raw_k & surviving_rve_tags) - claimed_tags)
                    claimed_tags.update(excl_k)
                    interphase_group_tags.setdefault(layer_names[k], []).extend(excl_k)
            final_matrix_tags = sorted(surviving_rve_tags - claimed_tags)
            all_interphase_tags = sorted(claimed_tags - set(final_fiber_tags))

            # Resolve post-dilate 1D microcrack curve tags (occ.dilate may re-tag 1D sub-entities)
            crack_curve_groups: Dict[str, List[int]] = {
                cname: [] for cname in crack_group_names
            }
            if crack_list and final_matrix_tags:
                cand_crack_1d: Set[int] = set()
                for mtag in final_matrix_tags:
                    for d_e, t_e in gmsh.model.mesh.getEmbedded(2, mtag):
                        if d_e == 1:
                            cand_crack_1d.add(int(t_e))
                # Also include any interior curve shared by two matrix faces (e.g. bisecting crack)
                mat_bdy_count: Dict[int, int] = {}
                for mtag in final_matrix_tags:
                    for d_b, t_b in gmsh.model.getBoundary(
                        [(2, mtag)], combined=False, oriented=False, recursive=False
                    ):
                        if d_b == 1:
                            ct = abs(int(t_b))
                            mat_bdy_count[ct] = mat_bdy_count.get(ct, 0) + 1
                for ct, cnt in mat_bdy_count.items():
                    if cnt >= 2:
                        cand_crack_1d.add(ct)

                crack_match_tol = max(1e-5 * rve_extent, 1e-12)
                for ctag in sorted(cand_crack_1d):
                    com = np.array(
                        gmsh.model.occ.getCenterOfMass(1, ctag)[:2], dtype=np.float64
                    )
                    best_ci = -1
                    best_d = crack_match_tol
                    for c_idx, crack in enumerate(crack_list):
                        d_c = _point_to_polyline_dist(com, crack.points)
                        if d_c < best_d:
                            best_d = d_c
                            best_ci = c_idx
                    if best_ci >= 0:
                        crack_curve_groups[crack_group_names[best_ci]].append(ctag)

            # 8. Apply Periodic 1D Boundary Matching
            lines = gmsh.model.getEntities(1)
            boundary_line_map: Dict[LinearBoundary, List[int]] = {
                b: [] for b in boundary_list
            }
            boundary_dist_tol = max(rve_extent * 1e-7, 1e-15)
            for _, tag in lines:
                com = gmsh.model.occ.getCenterOfMass(1, tag)
                p2 = np.array(com[:2], dtype=np.float64)
                for b in boundary_list:
                    if b.get_distance_to_fiber(p2) < boundary_dist_tol:
                        boundary_line_map[b].append(int(tag))

            for b in boundary_list:
                if b.type == BoundaryType.PERIODIC and b.pair is not None:
                    if hasattr(b, "index") and b.index < b.pair.index:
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
                        if sec_tags and pri_tags:
                            m_sec, m_pri = self._match_periodic_curves(
                                sec_tags, pri_tags, trans, rve_extent
                            )
                            if m_sec:
                                gmsh.model.mesh.setPeriodic(
                                    1, m_sec, m_pri, translation
                                )

            # 9. Physical Groups
            if final_matrix_tags:
                pg = gmsh.model.addPhysicalGroup(2, final_matrix_tags)
                gmsh.model.setPhysicalName(2, pg, "Matrix")
            if final_fiber_tags:
                pg = gmsh.model.addPhysicalGroup(2, final_fiber_tags)
                gmsh.model.setPhysicalName(2, pg, "Fibers")
            for gname, gtags in interphase_group_tags.items():
                uniq = sorted(set(gtags))
                if uniq:
                    pg = gmsh.model.addPhysicalGroup(2, uniq)
                    gmsh.model.setPhysicalName(2, pg, gname)
            if void_boundary_group and void_wall_curves:
                pg = gmsh.model.addPhysicalGroup(1, void_wall_curves)
                gmsh.model.setPhysicalName(1, pg, "VoidBoundary")
            for cname, ctags in crack_curve_groups.items():
                if ctags:
                    pg = gmsh.model.addPhysicalGroup(1, ctags)
                    gmsh.model.setPhysicalName(1, pg, cname)

            # 10. Mesh sizing (respecting thin coatings + guaranteeing interior crack nodes)
            if mesh_controls is not None:
                coat_curves: Optional[List[int]] = None
                coat_h: Optional[float] = None
                coat_dmin = 0.0
                coat_dmax: Optional[float] = None
                if coating is not None and all_interphase_tags:
                    coat_curves = sorted(
                        {
                            abs(int(t))
                            for d, t in gmsh.model.getBoundary(
                                [(2, tag) for tag in all_interphase_tags],
                                combined=False,
                                oriented=False,
                                recursive=False,
                            )
                            if d == 1
                        }
                    )
                    min_t = coating.min_layer_thickness
                    total_t = coating.total_thickness
                    avg_r = (
                        float(np.mean([f.radius for f in fiber_list]))
                        if fiber_list
                        else min_t
                    )
                    coat_h = min_t / float(max(coating.radial_elements, 1))
                    coat_dmin = 0.5 * min_t
                    coat_dmax = max(4.0 * total_t, 0.5 * avg_r)

                ext_curves = sorted(
                    {t for tlist in boundary_line_map.values() for t in tlist}
                )
                eff_h = configure_gmsh_sizing_2d(
                    mesh_controls,
                    base_size=msf,
                    rve_extent=rve_extent,
                    boundaries=boundary_list,
                    periodic_shifts=shifts,
                    void_curves=void_wall_curves,
                    exterior_curves=ext_curves,
                    coating_curves=coat_curves,
                    coating_size=coat_h,
                    coating_dist_min=coat_dmin,
                    coating_dist_max=coat_dmax,
                )
                for ctags in crack_curve_groups.values():
                    for ctag in ctags:
                        clen = float(gmsh.model.occ.getMass(1, ctag))
                        if clen > 0.0:
                            n_segs = max(3, int(math.ceil(clen / eff_h)))
                            gmsh.model.mesh.setTransfiniteCurve(ctag, n_segs + 1)

                apply_mesh_controls_elements_2d(
                    mesh_controls,
                    rve_extent=rve_extent,
                    boundaries=boundary_list,
                    boundary_line_map=boundary_line_map,
                )
            else:
                if coating is not None and all_interphase_tags:
                    interphase_curves = sorted(
                        {
                            abs(int(t))
                            for d, t in gmsh.model.getBoundary(
                                [(2, tag) for tag in all_interphase_tags],
                                combined=False,
                                oriented=False,
                                recursive=False,
                            )
                            if d == 1
                        }
                    )
                    min_t = coating.min_layer_thickness
                    total_t = coating.total_thickness
                    avg_r = (
                        float(np.mean([f.radius for f in fiber_list]))
                        if fiber_list
                        else min_t
                    )
                    h_coat = min(msf, min_t / float(max(coating.radial_elements, 1)))
                    if interphase_curves:
                        f_dist = gmsh.model.mesh.field.add("Distance")
                        gmsh.model.mesh.field.setNumbers(
                            f_dist, "CurvesList", interphase_curves
                        )
                        gmsh.model.mesh.field.setNumber(f_dist, "Sampling", 100)

                        f_thresh = gmsh.model.mesh.field.add("Threshold")
                        gmsh.model.mesh.field.setNumber(f_thresh, "InField", f_dist)
                        gmsh.model.mesh.field.setNumber(f_thresh, "SizeMin", h_coat)
                        gmsh.model.mesh.field.setNumber(f_thresh, "SizeMax", msf)
                        gmsh.model.mesh.field.setNumber(f_thresh, "DistMin", 0.5 * min_t)
                        gmsh.model.mesh.field.setNumber(
                            f_thresh, "DistMax", max(4.0 * total_t, 0.5 * avg_r)
                        )
                        gmsh.model.mesh.field.setAsBackgroundMesh(f_thresh)
                        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
                        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
                        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
                        gmsh.option.setNumber("Mesh.MeshSizeMin", 0.25 * h_coat)
                        gmsh.option.setNumber("Mesh.MeshSizeMax", msf)
                    else:
                        gmsh.model.mesh.setSize(gmsh.model.getEntities(0), msf)
                else:
                    gmsh.model.mesh.setSize(gmsh.model.getEntities(0), msf)

                # Guarantee every embedded microcrack curve has >= 3 edges (>= 2 interior nodes)
                for ctags in crack_curve_groups.values():
                    for ctag in ctags:
                        clen = float(gmsh.model.occ.getMass(1, ctag))
                        if clen > 0.0:
                            n_segs = max(3, int(math.ceil(clen / msf)))
                            gmsh.model.mesh.setTransfiniteCurve(ctag, n_segs + 1)

                gmsh.model.mesh.generate(2)

            if visualize_gui:
                gmsh.fltk.run()

            parent_dir = Path(msh_path).parent
            if str(parent_dir) not in ("", "."):
                parent_dir.mkdir(parents=True, exist_ok=True)
            gmsh.option.setNumber("Mesh.Binary", 0)
            gmsh.write(msh_path)
            gmsh.write(vtk_path)

            if check_periodicity:
                periodicity_checked = True
                per_tol = (
                    max(rve_extent * 1e-5, 1e-12)
                    if mesh_controls is not None
                    else max(rve_extent * 1e-6, 1e-15)
                )
                self._check_periodicity_2d(boundary_list, boundary_line_map, per_tol)
        finally:
            if gmsh.isInitialized():
                gmsh.finalize()

        # 11. Single-pass post-meshing topological splitting for debond arcs,
        #     matrix microcracks, and optional cohesive_interfaces.
        need_split = bool(arc_list or crack_list or coh_ifaces)
        if need_split:
            self._apply_post_mesh_splits(
                msh_path=msh_path,
                vtk_path=vtk_path,
                boundaries=boundary_list,
                active_fiber_copies=active_fiber_copies,
                arcs_by_fiber=arcs_by_fiber,
                crack_list=crack_list,
                crack_group_names=crack_group_names,
                crack_ref_normals=crack_ref_normals,
                coating=coating,
                cohesive_interfaces=coh_ifaces,
                cohesive_group_names=cohesive_group_names,
            )

        # 12. Reload final mesh and compute exact quality/area/defect summary
        return self._summarize_final_mesh(
            msh_path=msh_path,
            vtk_path=vtk_path,
            rve_area=rve_area,
            periodicity_checked=periodicity_checked,
            periodicity_passed=periodicity_passed,
        )

    def _apply_post_mesh_splits(
        self,
        *,
        msh_path: str,
        vtk_path: str,
        boundaries: Sequence[LinearBoundary],
        active_fiber_copies: Sequence[Tuple[int, np.ndarray, float]],
        arcs_by_fiber: Mapping[int, Sequence[DebondArc2D]],
        crack_list: Sequence[MatrixMicrocrack2D],
        crack_group_names: Sequence[str],
        crack_ref_normals: Mapping[str, np.ndarray],
        coating: Optional[CoatingSpec],
        cohesive_interfaces: Sequence[Tuple[str, str]],
        cohesive_group_names: Optional[Mapping[Tuple[str, str], str]],
    ) -> None:
        """Execute a single topological split handling debond arcs, microcracks, and cohesive zones."""
        # Determine the bulk interface pair for debond arcs
        debond_partner = (
            coating.layer_group_names()[0] if coating is not None else "Matrix"
        )
        debond_pair = ("Fibers", debond_partner)

        # Canonicalize user cohesive interfaces so we know which pairs are globally cohesive
        def _canon(name: str) -> str:
            s = name.strip()
            if s == "Fiber":
                return "Fibers"
            if s == "Particle":
                return "Particles"
            return s

        all_interfaces: List[Tuple[str, str]] = []
        user_coh_pairs: Set[Tuple[str, str]] = set()
        for a, b in cohesive_interfaces:
            ca, cb = _canon(a), _canon(b)
            user_coh_pairs.add((ca, cb))
            user_coh_pairs.add((cb, ca))
            # If this pair matches debond_pair in reversed order, normalize it to
            # (Fibers, debond_partner) so side_a is always Fibers and side_b is debond_partner.
            if arcs_by_fiber and (ca, cb) == (debond_pair[1], debond_pair[0]):
                all_interfaces.append(debond_pair)
            else:
                all_interfaces.append((a, b))

        if arcs_by_fiber:
            if (debond_pair[0], debond_pair[1]) not in user_coh_pairs:
                all_interfaces.append(debond_pair)

        def _match_debond_arc(pt2: np.ndarray) -> Optional[DebondArc2D]:
            if not active_fiber_copies or not arcs_by_fiber:
                return None
            # Find nearest fiber copy by radial surface distance | ||p - c|| - r |
            best_fidx = -1
            best_center: Optional[np.ndarray] = None
            best_rad = 0.0
            best_surf_dist = math.inf
            for f_idx, c, r in active_fiber_copies:
                d_surf = abs(float(np.linalg.norm(pt2 - c)) - r)
                if d_surf < best_surf_dist:
                    best_surf_dist = d_surf
                    best_fidx = f_idx
                    best_center = c
                    best_rad = r
            if best_center is None or best_surf_dist > 0.18 * best_rad:
                return None
            f_arcs = arcs_by_fiber.get(best_fidx)
            if not f_arcs:
                return None
            theta = math.atan2(
                float(pt2[1] - best_center[1]), float(pt2[0] - best_center[0])
            )
            for arc in f_arcs:
                if arc.contains_angle(theta, tol=0.0):
                    return arc
            return None

        def _match_crack(pt2: np.ndarray) -> Optional[MatrixMicrocrack2D]:
            if not crack_list:
                return None
            best_crack: Optional[MatrixMicrocrack2D] = None
            best_d = math.inf
            for cr in crack_list:
                d = _point_to_polyline_dist(pt2, cr.points)
                if d < best_d:
                    best_d = d
                    best_crack = cr
            return best_crack

        def _is_user_cohesive_pair(g_a: str, g_b: str) -> bool:
            if (g_a, g_b) in user_coh_pairs:
                return True
            # Handle "Interphase" wildcard in cohesive_interfaces
            ga_norm = "Interphase" if g_a.startswith("Interphase_") else g_a
            gb_norm = "Interphase" if g_b.startswith("Interphase_") else g_b
            return (ga_norm, gb_norm) in user_coh_pairs

        def _spatial_filter(centroid_3d: np.ndarray, g_a: str, g_b: str) -> bool:
            if g_a == g_b:
                # Embedded microcrack inside single bulk material (e.g., Matrix-Matrix)
                return True
            if _is_user_cohesive_pair(g_a, g_b):
                return True
            if {g_a, g_b} == set(debond_pair):
                return _match_debond_arc(centroid_3d[:2]) is not None
            return False

        any_emit_cohesive = bool(
            cohesive_interfaces
            or any(arc.emit_cohesive for arcs in arcs_by_fiber.values() for arc in arcs)
            or any(cr.emit_cohesive for cr in crack_list)
        )

        def _cohesive_filter(centroid_3d: np.ndarray, g_a: str, g_b: str) -> bool:
            if g_a == g_b:
                cr = _match_crack(centroid_3d[:2])
                return bool(cr is not None and cr.emit_cohesive)
            if {g_a, g_b} == set(debond_pair):
                arc = _match_debond_arc(centroid_3d[:2])
                if arc is not None:
                    return bool(arc.emit_cohesive)
            return _is_user_cohesive_pair(g_a, g_b)

        has_unconnected_debond = any(
            not arc.emit_cohesive for arcs in arcs_by_fiber.values() for arc in arcs
        )
        split_side_names: Dict[Tuple[str, str], Tuple[str, str]] = {}
        if has_unconnected_debond:
            # In split_mesh_interfaces, side_a_group/side_b_group are emitted ONLY for
            # facets where rec.emit_cohesive is False. Because _cohesive_filter returns
            # False strictly on unconnected debond-arc facets and True on all remaining
            # user cohesive facets, only target debond-arc facets receive Debond_Fiber /
            # Debond_Matrix tags even when combined with global cohesive_interfaces.
            split_side_names[debond_pair] = ("Debond_Fiber", "Debond_Matrix")

        emb_side_names: Dict[str, Tuple[str, str]] = {
            cname: ("Microcrack_Pos", "Microcrack_Neg")
            for cname in crack_group_names
        }
        emb_coh_names: Dict[str, str] = {
            cname: "Cohesive_Microcrack" for cname in crack_group_names
        }

        split_mesh_interfaces(
            msh_path=msh_path,
            interfaces=all_interfaces,
            output_msh_path=msh_path,
            output_vtk_path=vtk_path,
            cohesive_group_names=cohesive_group_names,
            spatial_filter=_spatial_filter,
            emit_cohesive_elements=any_emit_cohesive,
            cohesive_filter=_cohesive_filter if any_emit_cohesive else None,
            split_side_group_names=split_side_names if split_side_names else None,
            embedded_crack_groups=list(crack_group_names) if crack_group_names else None,
            embedded_side_group_names=emb_side_names if emb_side_names else None,
            embedded_reference_normals=dict(crack_ref_normals) if crack_ref_normals else None,
            embedded_cohesive_group_names=emb_coh_names if emb_coh_names else None,
            domain=boundaries,
        )

    @staticmethod
    def _match_periodic_curves(
        secondary_tags: Sequence[int],
        primary_tags: Sequence[int],
        trans_vec_2d: np.ndarray,
        rve_extent: float,
    ) -> Tuple[List[int], List[int]]:
        matched_sec: List[int] = []
        matched_pri: List[int] = []
        remaining = list(primary_tags)
        trans3 = np.array([trans_vec_2d[0], trans_vec_2d[1], 0.0], dtype=np.float64)
        tol = max(rve_extent * 1e-5, 1e-15)

        for s_tag in secondary_tags:
            s_com = np.array(gmsh.model.occ.getCenterOfMass(1, s_tag), dtype=np.float64)
            expected = s_com - trans3
            best_i = -1
            best_d = tol
            for idx, p_tag in enumerate(remaining):
                p_com = np.array(
                    gmsh.model.occ.getCenterOfMass(1, p_tag), dtype=np.float64
                )
                d = float(np.linalg.norm(p_com - expected))
                if d < best_d:
                    best_d = d
                    best_i = idx
            if best_i != -1:
                matched_sec.append(int(s_tag))
                matched_pri.append(int(remaining.pop(best_i)))
        return matched_sec, matched_pri

    @staticmethod
    def _check_periodicity_2d(
        boundaries: Sequence[LinearBoundary],
        boundary_line_map: Mapping[LinearBoundary, Sequence[int]],
        tolerance: float,
    ) -> None:
        for b in boundaries:
            if b.type == BoundaryType.PERIODIC and b.pair is not None:
                if hasattr(b, "index") and b.index < b.pair.index:
                    sec_tags = boundary_line_map[b]
                    pri_tags = boundary_line_map[b.pair]
                    if not sec_tags or not pri_tags:
                        continue
                    trans = 0.5 * (b.points[0] + b.points[1]) - 0.5 * (
                        b.pair.points[0] + b.pair.points[1]
                    )
                    sec_pts: List[np.ndarray] = []
                    for t in sec_tags:
                        _, coords, _ = gmsh.model.mesh.getNodes(
                            1, t, includeBoundary=True
                        )
                        if len(coords) > 0:
                            sec_pts.append(
                                np.asarray(coords, dtype=np.float64).reshape(-1, 3)
                            )
                    pri_pts: List[np.ndarray] = []
                    for t in pri_tags:
                        _, coords, _ = gmsh.model.mesh.getNodes(
                            1, t, includeBoundary=True
                        )
                        if len(coords) > 0:
                            arr = np.asarray(coords, dtype=np.float64).reshape(-1, 3)
                            arr[:, 0] += trans[0]
                            arr[:, 1] += trans[1]
                            pri_pts.append(arr)
                    if not sec_pts or not pri_pts:
                        continue
                    s_arr = np.vstack(sec_pts)
                    p_arr = np.vstack(pri_pts)
                    d1, _ = KDTree(s_arr).query(p_arr, k=1)
                    d2, _ = KDTree(p_arr).query(s_arr, k=1)
                    max_err = max(float(np.max(d1)), float(np.max(d2)))
                    if max_err > tolerance:
                        raise RuntimeError(
                            f"2D periodic mesh verification failed for boundary "
                            f"{b.index} <-> {b.pair.index} (max error {max_err:.3e} > {tolerance:.3e})."
                        )

    @staticmethod
    def _summarize_final_mesh(
        *,
        msh_path: str,
        vtk_path: str,
        rve_area: float,
        periodicity_checked: bool,
        periodicity_passed: bool,
    ) -> DefectsMesh2DResult:
        gmsh.initialize()
        try:
            gmsh.option.setNumber("General.Terminal", 0)
            gmsh.open(msh_path)
            ntags, _, _ = gmsh.model.mesh.getNodes()
            num_nodes_total = int(len(ntags))

            num_cohesive = 0
            num_debond_edges = 0
            num_microcrack_edges = 0
            phys_groups: List[Tuple[int, str]] = []
            phase_surface_tags: Dict[str, List[int]] = {}

            for dim, tag in gmsh.model.getPhysicalGroups():
                name = gmsh.model.getPhysicalName(dim, tag)
                phys_groups.append((int(dim), str(name)))

                if dim == 1:
                    count_1d = 0
                    for ent in gmsh.model.getEntitiesForPhysicalGroup(1, tag):
                        etypes, etags_list, _ = gmsh.model.mesh.getElements(1, ent)
                        for etype, etags in zip(etypes, etags_list):
                            if int(etype) in (1, 8):
                                count_1d += len(etags)
                    if name == "Debond_Fiber":
                        num_debond_edges += count_1d
                    elif name == "Microcrack_Pos":
                        num_microcrack_edges += count_1d
                elif dim == 2:
                    is_coh = name.startswith("Cohesive_")
                    ents_2d = [
                        int(ent) for ent in gmsh.model.getEntitiesForPhysicalGroup(2, tag)
                    ]
                    if is_coh:
                        for ent in ents_2d:
                            _, etags_list, _ = gmsh.model.mesh.getElements(2, ent)
                            for etags in etags_list:
                                num_cohesive += len(etags)
                    else:
                        phase_surface_tags.setdefault(str(name), []).extend(ents_2d)

            metrics = compute_gmsh_2d_surface_metrics(phase_surface_tags)
            p_areas = metrics["phase_areas"]
            matrix_area = float(p_areas.get("Matrix", 0.0))
            fiber_area = float(p_areas.get("Fibers", 0.0))
            interphase_area = float(
                sum(
                    v
                    for k, v in p_areas.items()
                    if k == "Interphase" or k.startswith("Interphase_")
                )
            )
            solid_area = matrix_area + fiber_area + interphase_area
            void_area = max(0.0, float(rve_area) - solid_area)
            fiber_vf = fiber_area / float(rve_area) if rve_area > 0.0 else 0.0
            void_vf = void_area / float(rve_area) if rve_area > 0.0 else 0.0

            return DefectsMesh2DResult(
                msh_path=str(Path(msh_path)),
                vtk_path=str(Path(vtk_path)),
                num_nodes=num_nodes_total,
                num_elements=int(metrics["num_elements"]),
                matrix_area=matrix_area,
                fiber_area=fiber_area,
                interphase_area=interphase_area,
                void_area=float(void_area),
                rve_area=float(rve_area),
                fiber_vf=float(fiber_vf),
                void_vf=float(void_vf),
                min_element_area=float(metrics["min_element_area"]),
                inverted_element_count=int(metrics["inverted_element_count"]),
                physical_groups=tuple(sorted(phys_groups)),
                num_debond_edges=int(num_debond_edges),
                num_microcrack_edges=int(num_microcrack_edges),
                num_cohesive_elements=int(num_cohesive),
                periodicity_checked=bool(periodicity_checked),
                periodicity_passed=bool(periodicity_passed),
                element_order=int(metrics["element_order"]),
                element_types=tuple(metrics["element_types"]),
                element_type_counts=dict(metrics["element_type_counts"]),
                min_jacobian=float(metrics["min_jacobian"]),
                max_jacobian=float(metrics["max_jacobian"]),
            )
        finally:
            if gmsh.isInitialized():
                gmsh.finalize()
