"""3D closed-NURBS void placement, optional void-void relaxation, coalescence, and porosity calibration.

Supports:
- Host-independent void insertion into :class:`BoxDomain3D` and :class:`PrismDomain3D`
  (voids may overlap fibers and particle inclusions during placement, subtracting
  only from the matrix at mesh time while keeping fibers/particles intact).
- Configurable void-to-void interaction:
  - ``allow_void_overlap=False`` (default): resolves void-void, self-periodic, and
    configured boundary contacts via :class:`RigidNURBSPackingSolver3D`.
  - ``allow_void_overlap=True``: allows voids to intersect and boolean-coalesce into
    connected irregular pores.
- Boundary-consistent handling across ``PERIODIC``, ``FINITE`` (open-clipping when
  ``wall_clearance=None`` or strictly interior when ``wall_clearance >= 0``), and
  ``SYMMETRIC`` (inward clearance or exact mirror-image union via ``mirror_across_symmetric``).
- Target porosity ``void_vf`` calibration with respect to total domain volume using
  exact analytical periodic conservation when disjoint/interior and deterministic
  Halton QMC + generalized winding-number bracketed secant calibration when voids
  coalesce or clip at domain boundaries.
- Standalone :class:`VoidPackingRVE3D` facade for porous pure-matrix RVEs.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import numpy as np

from fiber_matrix.generation.nurbs_collision import (
    SurfaceCollisionMesh,
    generalized_winding_number,
    verify_nurbs_packing_independent,
)
from fiber_matrix.generation.nurbs_packing_3d import RigidNURBSPackingSolver3D
from fiber_matrix.models.boundary import BoundaryType
from fiber_matrix.models.boundary_3d import BoxDomain3D, PlanarBoundary3D
from fiber_matrix.models.nurbs import ClosedNURBSShape
from fiber_matrix.models.nurbs_generator import ParticleShapeDescriptor
from fiber_matrix.models.rigid_particle_3d import (
    quat_normalize,
    random_unit_quaternion,
)
from fiber_matrix.models.void_3d import (
    Domain3DLike,
    PrismDomain3D,
    RigidNURBSVoid3D,
    VoidShapeDescriptor,
    generate_nurbs_void,
    sample_domain_qmc_points,
)


@dataclass
class VoidInsertionResult:
    """Summary and final state of a 3D closed-NURBS void insertion run."""

    converged: bool
    iterations: int
    allow_void_overlap: bool
    mirror_across_symmetric: bool
    target_void_vf: Optional[float]
    nominal_sum_void_vf: float
    estimated_void_vf: float
    scale_factor_applied: float
    max_void_penetration: float
    max_boundary_violation: float
    voids: List[RigidNURBSVoid3D]


@dataclass(frozen=True)
class VoidVerificationReport:
    """Independent geometric verification report for a 3D void configuration."""

    passed: bool
    allow_void_overlap: bool
    intersecting_void_pairs: List[Tuple[int, int]]
    min_void_clearance: float
    max_void_penetration: float
    max_boundary_violation: float
    estimated_void_vf: float
    rigidity_preserved: bool


def expand_symmetric_mirror_voids(
    voids: Sequence[RigidNURBSVoid3D],
    domain: Domain3DLike,
    *,
    mirror_across_symmetric: bool = False,
) -> List[RigidNURBSVoid3D]:
    """Return ``voids`` augmented with reflected mirror copies across ``SYMMETRIC`` faces.

    When ``mirror_across_symmetric=True``, any void whose world AABB crosses or
    touches a ``SYMMETRIC`` boundary plane is reflected across that plane (cascading
    cleanly across multiple orthogonal symmetry planes for corner/edge voids) so
    boolean subtraction yields an exact reflection-symmetric cavity.
    """
    expanded: List[RigidNURBSVoid3D] = list(voids)
    if not mirror_across_symmetric or not expanded:
        return expanded

    sym_faces: List[PlanarBoundary3D] = [
        f for f in domain.boundaries if f.type is BoundaryType.SYMMETRIC
    ]
    if not sym_faces:
        return expanded

    dedup_tol = 1e-9 * float(np.linalg.norm(domain.dims))
    for face in sym_faces:
        current_snapshot = list(expanded)
        for v in current_snapshot:
            amin, amax = v.get_world_aabb()
            # Check all 8 corners of AABB against signed distance to symmetry plane
            corners = np.array(
                [
                    [amin[0], amin[1], amin[2]],
                    [amax[0], amin[1], amin[2]],
                    [amin[0], amax[1], amin[2]],
                    [amax[0], amax[1], amin[2]],
                    [amin[0], amin[1], amax[2]],
                    [amax[0], amin[1], amax[2]],
                    [amin[0], amax[1], amax[2]],
                    [amax[0], amax[1], amax[2]],
                ],
                dtype=np.float64,
            )
            min_sd = float(np.min(face.get_signed_distance(corners)))
            if min_sd <= dedup_tol:
                mirrored = v.reflected_across_plane(face)
                # Avoid duplicate if void is already symmetric and centered at exact same pose
                if not any(
                    m.index == mirrored.index
                    and float(np.linalg.norm(m.position - mirrored.position)) <= dedup_tol
                    and abs(float(np.dot(m.quaternion, mirrored.quaternion))) >= 1.0 - 1e-9
                    for m in expanded
                ):
                    expanded.append(mirrored)
    return expanded


def build_solid_occupancy_fn(
    domain: Domain3DLike,
    *,
    cylinders: Optional[Sequence[Any]] = None,
    particles: Optional[Sequence[Any]] = None,
    fibers_2d: Optional[Sequence[Any]] = None,
    coating: Optional[Any] = None,
) -> Optional[Callable[[np.ndarray], np.ndarray]]:
    """Build a vectorized predicate ``mask = fn(q_pts)`` identifying solid inclusion/coating points.

    Voids subtract only from the matrix, so QMC porosity estimation and calibration
    exclude points lying inside intact fibers, rigid particles, or their interphases.
    """
    cyl_list = list(cylinders) if cylinders else []
    part_list = list(particles) if particles else []
    fib2_list = list(fibers_2d) if fibers_2d else []
    if not cyl_list and not part_list and not fib2_list:
        return None

    coat_t = float(coating.total_thickness) if coating is not None else 0.0

    # Precompute 3D cylinder polyline segments across periodic shifts
    cyl_entries: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]] = []
    for cyl in cyl_list:
        r_eff = float(cyl.radius) + coat_t
        wmid = domain.wrap_point(cyl.midpoint)
        bshift = wmid - cyl.midpoint
        if getattr(cyl, "continuous", False):
            z_per = bool(domain.periodic_axes[2])
            pad_s = min(0.45 * float(cyl.length), 1.5 * r_eff)
            pts_ext, _ = cyl.get_extended_centerline_points_and_tangents(
                pad_s, 25, z_periodic=z_per
            )
            pts_w = pts_ext + bshift[np.newaxis, :]
            amin = pts_w.min(axis=0) - r_eff
            amax = pts_w.max(axis=0) + r_eff
            raw_sh = domain.get_relevant_periodic_shifts(
                amin, amax, margin=0.1 * r_eff, include_zero=True
            )
            z_eps = 1e-12 * float(domain.dims[2])
            shifts = [sh for sh in raw_sh if abs(float(sh[2])) <= z_eps]
        else:
            s_vals = np.linspace(0.0, float(cyl.length), 21, dtype=np.float64)
            pts_w = cyl.get_centerline_points(s_vals) + bshift[np.newaxis, :]
            amin, amax = cyl.get_aabb(shift=bshift)
            amin = amin - coat_t
            amax = amax + coat_t
            shifts = domain.get_relevant_periodic_shifts(
                amin, amax, margin=0.1 * r_eff, include_zero=True
            )
        for sh in shifts:
            p_sh = pts_w + sh[np.newaxis, :]
            seg_a = p_sh[:-1]
            seg_ab = p_sh[1:] - seg_a
            bmin = p_sh.min(axis=0) - r_eff
            bmax = p_sh.max(axis=0) + r_eff
            cyl_entries.append((seg_a, seg_ab, bmin, bmax, r_eff * r_eff))

    # Precompute 3D rigid NURBS particles across periodic shifts
    part_entries: List[
        Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]
    ] = []
    for p in part_list:
        shape = p.shape
        if coat_t > 0.0:
            from fiber_matrix.models.coating import offset_nurbs_shape_by_thickness

            shape = offset_nurbs_shape_by_thickness(shape, coat_t)
        lverts, ltris, _ = shape.tessellate(num_u=18, num_v=26)
        lmin = np.min(lverts, axis=0)
        lmax = np.max(lverts, axis=0)
        metrics = shape.compute_shape_metrics()
        r_in_sq = (0.72 * float(metrics.radius_min)) ** 2
        r_out_sq = float(shape.control_bounding_radius) ** 2
        wpos = domain.wrap_point(p.position)
        bshift = wpos - p.position
        amin, amax = p.get_world_aabb(shift=bshift)
        if coat_t > 0.0:
            amin = amin - coat_t
            amax = amax + coat_t
        shifts = domain.get_relevant_periodic_shifts(
            amin, amax, margin=0.1 * float(shape.control_bounding_radius), include_zero=True
        )
        R = p.rotation_matrix()
        for sh in shifts:
            part_entries.append(
                (wpos + sh, R, lverts, ltris, lmin, lmax, r_in_sq, r_out_sq)
            )

    # Precompute 2D extruded circular fibers across 2D periodic shifts
    fib2_centers: List[Tuple[float, float, float]] = []
    if fib2_list:
        z_mid = 0.5 * (float(domain.origin[2]) + float(domain.max_corner[2]))
        for f in fib2_list:
            r_eff = float(f.radius) + coat_t
            c3 = np.array([float(f.center[0]), float(f.center[1]), z_mid], dtype=np.float64)
            amin = c3 - np.array([r_eff, r_eff, 0.1], dtype=np.float64)
            amax = c3 + np.array([r_eff, r_eff, 0.1], dtype=np.float64)
            raw_sh = domain.get_relevant_periodic_shifts(
                amin, amax, margin=0.1 * r_eff, include_zero=True
            )
            z_eps = 1e-12 * max(float(domain.dims[2]), 1.0)
            seen_xy: Set[Tuple[float, float]] = set()
            for sh in raw_sh:
                if abs(float(sh[2])) > z_eps:
                    continue
                cx = float(f.center[0] + sh[0])
                cy = float(f.center[1] + sh[1])
                key = (round(cx, 9), round(cy, 9))
                if key not in seen_xy:
                    seen_xy.add(key)
                    fib2_centers.append((cx, cy, r_eff * r_eff))

    def _occupancy(q_pts: np.ndarray) -> np.ndarray:
        q = np.asarray(q_pts, dtype=np.float64)
        n = q.shape[0]
        occ = np.zeros(n, dtype=bool)
        if n == 0:
            return occ

        if fib2_centers:
            qx = q[:, 0]
            qy = q[:, 1]
            for cx, cy, r2 in fib2_centers:
                rem = ~occ
                if not np.any(rem):
                    break
                dx = qx[rem] - cx
                dy = qy[rem] - cy
                hit = (dx * dx + dy * dy) <= r2
                if np.any(hit):
                    occ[np.flatnonzero(rem)[hit]] = True

        for seg_a, seg_ab, bmin, bmax, r2 in cyl_entries:
            rem_idx = np.flatnonzero(~occ)
            if len(rem_idx) == 0:
                break
            q_rem = q[rem_idx]
            in_box = np.all((q_rem >= bmin) & (q_rem <= bmax), axis=1)
            if not np.any(in_box):
                continue
            sub_idx = rem_idx[in_box]
            qp = q_rem[in_box]  # (M, 3)
            # Vectorized point-to-polyline squared distance
            ab_len2 = np.maximum(np.einsum("ij,ij->i", seg_ab, seg_ab), 1e-30)  # (S,)
            diff = qp[:, np.newaxis, :] - seg_a[np.newaxis, :, :]  # (M, S, 3)
            t = np.einsum("msj,sj->ms", diff, seg_ab) / ab_len2[np.newaxis, :]
            t = np.clip(t, 0.0, 1.0)
            proj = seg_a[np.newaxis, :, :] + t[:, :, np.newaxis] * seg_ab[np.newaxis, :, :]
            d2 = np.min(np.sum((qp[:, np.newaxis, :] - proj) ** 2, axis=2), axis=1)
            hit = d2 <= r2
            if np.any(hit):
                occ[sub_idx[hit]] = True

        for center_w, R, lverts, ltris, lmin, lmax, r_in_sq, r_out_sq in part_entries:
            rem_idx = np.flatnonzero(~occ)
            if len(rem_idx) == 0:
                break
            q_rem = q[rem_idx]
            diff = q_rem - center_w[np.newaxis, :]
            d2 = np.einsum("ij,ij->i", diff, diff)
            sph_mask = d2 <= r_out_sq
            if not np.any(sph_mask):
                continue
            sub_idx = rem_idx[sph_mask]
            diff_sub = diff[sph_mask]
            d2_sub = d2[sph_mask]
            fast_in = d2_sub <= r_in_sq
            if np.any(fast_in):
                occ[sub_idx[fast_in]] = True
            need_exact = ~fast_in
            if not np.any(need_exact):
                continue
            exact_idx = sub_idx[need_exact]
            y_loc = diff_sub[need_exact] @ R
            in_lbox = np.all((y_loc >= lmin) & (y_loc <= lmax), axis=1)
            if not np.any(in_lbox):
                continue
            box_idx = exact_idx[in_lbox]
            wn = generalized_winding_number(y_loc[in_lbox], lverts, ltris)
            occ[box_idx[wn > 0.5]] = True

        return occ

    return _occupancy


class _VoidUnionEvaluator:
    """Fast vectorized evaluator of clipped void-union porosity ``phi(alpha)`` inside ``domain``."""

    def __init__(
        self,
        voids: Sequence[RigidNURBSVoid3D],
        domain: Domain3DLike,
        *,
        mirror_across_symmetric: bool = False,
        num_qmc_points: int = 8192,
        tess_grid: Tuple[int, int] = (20, 30),
        solid_occupancy_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    ) -> None:
        self.domain = domain
        self.q_pts = sample_domain_qmc_points(domain, int(num_qmc_points))
        self.n_q = len(self.q_pts)
        self.solid_mask = (
            np.asarray(solid_occupancy_fn(self.q_pts), dtype=bool)
            if (solid_occupancy_fn is not None and self.n_q > 0)
            else np.zeros(self.n_q, dtype=bool)
        )

        active_voids = expand_symmetric_mirror_voids(
            voids, domain, mirror_across_symmetric=mirror_across_symmetric
        )
        # Precompute unique shape tessellations and inscribed/circumscribed bounds
        shape_cache: Dict[
            int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]
        ] = {}
        instances: List[
            Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]
        ] = []

        # Allow generous margin in shift lookup so scaling alpha up to ~2.5 still includes relevant periodic images
        for v in active_voids:
            sid = id(v.shape)
            cached = shape_cache.get(sid)
            if cached is None:
                lverts, ltris, _ = v.shape.tessellate(
                    num_u=int(tess_grid[0]), num_v=int(tess_grid[1])
                )
                lmin = np.min(lverts, axis=0)
                lmax = np.max(lverts, axis=0)
                metrics = v.shape.compute_shape_metrics()
                # Safe inscribed sphere radius around local origin (conservative 0.72 * r_min)
                r_in_safe = 0.72 * float(metrics.radius_min)
                r_out = float(v.shape.control_bounding_radius)
                cached = (lverts, ltris, lmin, lmax, r_in_safe, r_out)
                shape_cache[sid] = cached

            lverts, ltris, lmin, lmax, r_in_safe, r_out = cached
            wrapped_pos = domain.wrap_point(v.position)
            # Only wrap base position if v is a primary void; reflected mirror voids keep exact reflected position
            base_pos = wrapped_pos if v in voids else v.position
            base_shift = base_pos - v.position
            amin, amax = v.get_world_aabb(shift=base_shift)
            shifts = domain.get_relevant_periodic_shifts(
                amin, amax, margin=1.6 * r_out, include_zero=True
            )
            R = v.rotation_matrix()
            for sh in shifts:
                center_w = base_pos + sh
                instances.append(
                    (center_w, R, lverts, ltris, lmin, lmax, r_in_safe, r_out)
                )

        self._instances = instances

    def evaluate(self, alpha: float) -> float:
        """Return estimated matrix-only clipped union volume fraction for uniform linear scale ``alpha``."""
        if self.n_q == 0 or not self._instances or alpha <= 0.0:
            return 0.0

        s = float(alpha)
        inside = np.zeros(self.n_q, dtype=bool)
        # Points inside intact solid inclusions/coatings cannot become void
        blocked = self.solid_mask
        q = self.q_pts

        for center_w, R, lverts, ltris, lmin, lmax, r_in_safe, r_out in self._instances:
            rem_idx = np.flatnonzero((~inside) & (~blocked))
            if len(rem_idx) == 0:
                break

            q_rem = q[rem_idx]
            diff = q_rem - center_w[np.newaxis, :]
            r_max_sq = (s * r_out) ** 2
            d2 = np.einsum("ij,ij->i", diff, diff)
            sph_mask = d2 <= r_max_sq
            if not np.any(sph_mask):
                continue

            sub_idx = rem_idx[sph_mask]
            diff_sub = diff[sph_mask]
            d2_sub = d2[sph_mask]

            # Fast inscribed-sphere accept
            r_in_sq = (s * r_in_safe) ** 2
            fast_in = d2_sub <= r_in_sq
            if np.any(fast_in):
                inside[sub_idx[fast_in]] = True

            need_exact = ~fast_in
            if not np.any(need_exact):
                continue

            exact_idx = sub_idx[need_exact]
            # Transform into unscaled local coordinates y = (R^T @ (q - center)) / s
            y_loc = (diff_sub[need_exact] @ R) * (1.0 / s)
            in_lbox = np.all((y_loc >= lmin) & (y_loc <= lmax), axis=1)
            if not np.any(in_lbox):
                continue

            box_idx = exact_idx[in_lbox]
            wn = generalized_winding_number(y_loc[in_lbox], lverts, ltris)
            inside[box_idx[wn > 0.5]] = True

        return float(np.mean(inside))


def estimate_void_volume_fraction(
    voids: Sequence[RigidNURBSVoid3D],
    domain: Domain3DLike,
    *,
    mirror_across_symmetric: bool = False,
    num_qmc_points: int = 8192,
    solid_occupancy_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
) -> float:
    """Estimate the clipped boolean-union matrix-only void volume fraction inside ``domain``."""
    if not voids:
        return 0.0
    evaluator = _VoidUnionEvaluator(
        voids,
        domain,
        mirror_across_symmetric=mirror_across_symmetric,
        num_qmc_points=num_qmc_points,
        solid_occupancy_fn=solid_occupancy_fn,
    )
    return evaluator.evaluate(1.0)


def _voids_strictly_interior_on_non_periodic(
    voids: Sequence[RigidNURBSVoid3D], domain: Domain3DLike
) -> bool:
    """Return True iff no void's world AABB crosses any FINITE or SYMMETRIC face."""
    non_per = [f for f in domain.boundaries if f.type is not BoundaryType.PERIODIC]
    if not non_per:
        return True
    for v in voids:
        wpos = domain.wrap_point(v.position)
        amin, amax = v.get_world_aabb(shift=wpos - v.position)
        corners = np.array(
            [
                [amin[0], amin[1], amin[2]],
                [amax[0], amin[1], amin[2]],
                [amin[0], amax[1], amin[2]],
                [amax[0], amax[1], amin[2]],
                [amin[0], amin[1], amax[2]],
                [amax[0], amin[1], amax[2]],
                [amin[0], amax[1], amax[2]],
                [amax[0], amax[1], amax[2]],
            ],
            dtype=np.float64,
        )
        for face in non_per:
            if float(np.min(face.get_signed_distance(corners))) < 0.0:
                return False
    return True


def _project_centers_inside_walls(
    voids: Sequence[RigidNURBSVoid3D],
    domain: Domain3DLike,
    *,
    wall_clearance: Optional[float],
    enforce_symmetric_clearance: bool,
    min_gap: float,
) -> None:
    """Enforce single-body wall constraints when ``allow_void_overlap=True``."""
    for v in voids:
        v.position = domain.wrap_point(v.position)
        verts, _, _ = v.shape.tessellate(num_u=16, num_v=24)
        pad = v.shape.chordal_error_bound
        for _ in range(8):
            moved = False
            w_verts = v.transform_points(verts)
            for face in domain.boundaries:
                if face.type is BoundaryType.PERIODIC:
                    continue
                if face.type is BoundaryType.FINITE:
                    if wall_clearance is None:
                        sd_c = float(face.get_signed_distance(v.position))
                        if sd_c < 0.0:
                            v.translate((-sd_c) * face.inward_normal)
                            moved = True
                        continue
                    target = float(wall_clearance) + pad
                    min_d = float(np.min(face.get_signed_distance(w_verts)))
                    if min_d < target:
                        v.translate((target - min_d) * face.inward_normal)
                        moved = True
                elif face.type is BoundaryType.SYMMETRIC:
                    if not enforce_symmetric_clearance:
                        sd_c = float(face.get_signed_distance(v.position))
                        if sd_c < 0.0:
                            v.translate((-sd_c) * face.inward_normal)
                            moved = True
                        continue
                    target = 0.5 * float(min_gap) + pad
                    min_d = float(np.min(face.get_signed_distance(w_verts)))
                    if min_d < target:
                        v.translate((target - min_d) * face.inward_normal)
                        moved = True
            v.position = domain.wrap_point(v.position)
            if not moved:
                break


def insert_voids_in_domain(
    domain: Domain3DLike,
    num_voids: int,
    void_vf: Optional[float] = 0.05,
    *,
    equivalent_radius: Optional[float] = None,
    aspect_ratios: Sequence[float] = (1.20, 1.0, 0.85),
    roughness: float = 0.18,
    angularity: float = 0.30,
    shape_descriptors: Optional[Sequence[Union[VoidShapeDescriptor, ParticleShapeDescriptor]]] = None,
    shapes: Optional[Sequence[ClosedNURBSShape]] = None,
    initial_positions: Optional[Sequence[Union[Sequence[float], np.ndarray]]] = None,
    initial_quaternions: Optional[Sequence[Union[Sequence[float], np.ndarray]]] = None,
    allow_void_overlap: bool = False,
    wall_clearance: Optional[float] = None,
    mirror_across_symmetric: Optional[bool] = None,
    calibrate_porosity: bool = True,
    num_qmc_points: int = 8192,
    min_spacing_ratio: float = 0.04,
    iterations_max: int = 500,
    eta_trans: float = 0.78,
    eta_rot: float = 0.40,
    theta_max: float = 0.15,
    solver_grid: Tuple[int, int] = ClosedNURBSShape.DEFAULT_SOLVER_GRID,
    tol: Optional[float] = None,
    seed: Optional[int] = None,
    iteration_callback: Optional[Callable[[int, float, float], None]] = None,
    solid_occupancy_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
) -> VoidInsertionResult:
    """Generate, place, optionally relax, and porosity-calibrate 3D closed-NURBS voids.

    Parameters
    ----------
    domain : BoxDomain3D or PrismDomain3D
        Target 3D RVE/SVE domain (fibers/inclusions are ignored so voids overlap freely).
    num_voids : int
        Number of primary voids (``>= 0``; ``0`` returns an empty converged result).
    void_vf : Optional[float], optional
        Target void volume fraction in ``(0, 1)`` relative to ``domain.volume``.
        If ``None``, raw ``shapes`` / ``shape_descriptors`` / ``equivalent_radius``
        sizes are kept without volume rescaling.
    allow_void_overlap : bool, optional
        If ``False`` (default), relaxes void-void overlaps via ``SO(3)`` + translation.
        If ``True``, allows voids to overlap and coalesce into connected pores.
    wall_clearance : Optional[float], optional
        If ``None`` (default), voids may cross and open onto ``FINITE`` exterior faces.
        If ``>= 0.0``, voids are kept at least ``wall_clearance`` inside ``FINITE`` walls.
    mirror_across_symmetric : Optional[bool], optional
        If ``True``, voids crossing ``SYMMETRIC`` planes are mirror-duplicated across
        them. Defaults to ``bool(allow_void_overlap)``.
    calibrate_porosity : bool, optional
        When ``void_vf`` is provided and coalescence or wall-clipping reduces net union
        volume, uniformly rescales void shapes so clipped union porosity matches ``void_vf``.
    """
    if not isinstance(domain, (BoxDomain3D, PrismDomain3D)):
        raise ValueError(
            f"domain must be a BoxDomain3D or PrismDomain3D, got {type(domain).__name__}."
        )
    if isinstance(num_voids, bool) or int(num_voids) < 0:
        raise ValueError(f"num_voids must be an integer >= 0, got {num_voids}.")
    n_v = int(num_voids)

    if void_vf is not None:
        if isinstance(void_vf, bool) or not math.isfinite(float(void_vf)) or not (0.0 < float(void_vf) < 1.0):
            raise ValueError(f"void_vf must be in (0, 1) or None, got {void_vf}.")
    if wall_clearance is not None:
        if isinstance(wall_clearance, bool) or not math.isfinite(float(wall_clearance)) or float(wall_clearance) < 0.0:
            raise ValueError(f"wall_clearance must be >= 0 or None, got {wall_clearance}.")

    eff_mirror = (
        bool(allow_void_overlap)
        if mirror_across_symmetric is None
        else bool(mirror_across_symmetric)
    )

    if n_v == 0:
        return VoidInsertionResult(
            converged=True,
            iterations=0,
            allow_void_overlap=bool(allow_void_overlap),
            mirror_across_symmetric=eff_mirror,
            target_void_vf=None if void_vf is None else float(void_vf),
            nominal_sum_void_vf=0.0,
            estimated_void_vf=0.0,
            scale_factor_applied=1.0,
            max_void_penetration=0.0,
            max_boundary_violation=0.0,
            voids=[],
        )

    rng = (
        np.random.default_rng(int(seed))
        if seed is not None
        else np.random.default_rng(int(np.random.randint(0, 2**31 - 1)))
    )

    # 1. Construct or validate unscaled void shapes
    base_eq_r = (
        float(equivalent_radius)
        if equivalent_radius is not None
        else (
            ((3.0 * (float(void_vf) if void_vf is not None else 0.05) * domain.volume) / (4.0 * math.pi * n_v))
            ** (1.0 / 3.0)
        )
    )
    if base_eq_r <= 0.0 or not math.isfinite(base_eq_r):
        raise ValueError(f"equivalent_radius must be finite and > 0, got {equivalent_radius}.")

    void_shapes: List[ClosedNURBSShape] = []
    if shapes is not None:
        if len(shapes) != n_v:
            raise ValueError(
                f"shapes length ({len(shapes)}) must equal num_voids ({n_v})."
            )
        void_shapes = list(shapes)
    elif shape_descriptors is not None:
        if len(shape_descriptors) != n_v:
            raise ValueError(
                f"shape_descriptors length ({len(shape_descriptors)}) must equal num_voids ({n_v})."
            )
        void_shapes = [generate_nurbs_void(desc) for desc in shape_descriptors]
    else:
        ar_tuple = (
            float(aspect_ratios[0]),
            float(aspect_ratios[1]),
            float(aspect_ratios[2]),
        )
        for i in range(n_v):
            sub_seed = int(rng.integers(0, 2**24)) * 1024 + i + 17
            desc = VoidShapeDescriptor(
                equivalent_radius=base_eq_r,
                aspect_ratios=ar_tuple,
                roughness=float(roughness),
                angularity=float(angularity),
                seed=sub_seed,
            )
            void_shapes.append(generate_nurbs_void(desc))

    # Calibrate initial sum of volumes to void_vf * domain.volume when void_vf is given
    raw_vols = [s.compute_shape_metrics().volume for s in void_shapes]
    raw_sum_vol = float(sum(raw_vols))
    if void_vf is not None:
        init_target_vol = float(void_vf) * domain.volume
        init_scale = (init_target_vol / raw_sum_vol) ** (1.0 / 3.0)
        if abs(init_scale - 1.0) > 1e-12:
            from fiber_matrix.models.void_3d import scale_closed_nurbs_shape

            void_shapes = [scale_closed_nurbs_shape(s, init_scale) for s in void_shapes]

    metrics_list = [s.compute_shape_metrics() for s in void_shapes]
    avg_r_eq = float(np.mean([m.equivalent_radius for m in metrics_list]))

    # 2. Sample or validate initial poses
    enforce_finite = wall_clearance is not None
    enforce_sym = not eff_mirror

    if initial_positions is not None:
        if len(initial_positions) != n_v:
            raise ValueError(
                f"initial_positions length ({len(initial_positions)}) must equal num_voids ({n_v})."
            )
        positions = [
            domain.wrap_point(np.asarray(p, dtype=np.float64)) for p in initial_positions
        ]
    elif isinstance(domain, PrismDomain3D):
        pad_val = (0.85 * avg_r_eq) if (enforce_finite or enforce_sym) else 0.0
        pts_arr = domain.sample_random_points(n_v, rng, pad=pad_val)
        positions = [domain.wrap_point(pts_arr[i]) for i in range(n_v)]
    else:
        positions = []
        for m in metrics_list:
            pos = np.empty(3, dtype=np.float64)
            for axis in range(3):
                lo = float(domain.origin[axis])
                hi = float(domain.max_corner[axis])
                if not domain.periodic_axes[axis]:
                    f_min = domain.boundaries[2 * axis]
                    f_max = domain.boundaries[2 * axis + 1]
                    pad = min(0.85 * m.equivalent_radius, 0.35 * (hi - lo))
                    if (f_min.type is BoundaryType.FINITE and enforce_finite) or (
                        f_min.type is BoundaryType.SYMMETRIC and enforce_sym
                    ):
                        lo += pad
                    if (f_max.type is BoundaryType.FINITE and enforce_finite) or (
                        f_max.type is BoundaryType.SYMMETRIC and enforce_sym
                    ):
                        hi -= pad
                pos[axis] = float(rng.uniform(lo, hi))
            positions.append(domain.wrap_point(pos))

    if initial_quaternions is not None:
        if len(initial_quaternions) != n_v:
            raise ValueError(
                f"initial_quaternions length ({len(initial_quaternions)}) must equal num_voids ({n_v})."
            )
        quaternions = [quat_normalize(q) for q in initial_quaternions]
    else:
        quaternions = [random_unit_quaternion(rng) for _ in range(n_v)]

    voids: List[RigidNURBSVoid3D] = [
        RigidNURBSVoid3D(
            index=i,
            shape=void_shapes[i],
            position=positions[i],
            quaternion=quaternions[i],
        )
        for i in range(n_v)
    ]

    # 3. Resolve void-void contacts or project single-body walls
    gap = 2.0 * avg_r_eq * float(min_spacing_ratio)
    if not allow_void_overlap:
        solver = RigidNURBSPackingSolver3D(
            min_spacing_ratio=min_spacing_ratio,
            iterations_max=iterations_max,
            wall_clearance=0.0 if wall_clearance is None else float(wall_clearance),
            eta_trans=eta_trans,
            eta_rot=eta_rot,
            theta_max=theta_max,
            solver_grid=solver_grid,
            tol=tol,
            enforce_finite_walls=enforce_finite,
            enforce_symmetric_walls=enforce_sym,
        )
        pack_res = solver.solve(
            voids,  # type: ignore[arg-type]
            domain,  # type: ignore[arg-type]
            iteration_callback=iteration_callback,
        )
        converged = pack_res.converged
        iterations = pack_res.iterations
        max_pen = pack_res.max_penetration
        max_bviol = pack_res.max_boundary_violation
    else:
        _project_centers_inside_walls(
            voids,
            domain,
            wall_clearance=wall_clearance,
            enforce_symmetric_clearance=enforce_sym,
            min_gap=gap,
        )
        converged = True
        iterations = 0
        max_pen = 0.0
        max_bviol = 0.0

    # 4. Calibrate clipped boolean-union porosity against target void_vf when requested
    scale_applied = 1.0
    strictly_disjoint_interior = (
        solid_occupancy_fn is None
        and (not allow_void_overlap)
        and converged
        and (not eff_mirror)
        and _voids_strictly_interior_on_non_periodic(voids, domain)
    )

    if strictly_disjoint_interior:
        est_vf = float(sum(v.shape.compute_shape_metrics().volume for v in voids)) / domain.volume
    elif void_vf is not None and calibrate_porosity:
        target = float(void_vf)
        evaluator = _VoidUnionEvaluator(
            voids,
            domain,
            mirror_across_symmetric=eff_mirror,
            num_qmc_points=num_qmc_points,
            solid_occupancy_fn=solid_occupancy_fn,
        )
        phi_1 = evaluator.evaluate(1.0)
        if phi_1 > 1e-6 and abs(phi_1 - target) > max(2.5e-3, 0.02 * target):
            # Bracketed monotone root search on alpha in [alpha_lo, alpha_hi]
            alpha_guess = (target / phi_1) ** (1.0 / 3.0)
            alpha_guess = float(np.clip(alpha_guess, 0.35, 2.40))
            if phi_1 < target:
                a_lo, f_lo = 1.0, phi_1
                a_hi = max(1.08, alpha_guess * 1.15)
                f_hi = evaluator.evaluate(a_hi)
                for _ in range(4):
                    if f_hi >= target or a_hi >= 2.8:
                        break
                    a_lo, f_lo = a_hi, f_hi
                    a_hi = min(3.0, a_hi * 1.35)
                    f_hi = evaluator.evaluate(a_hi)
            else:
                a_hi, f_hi = 1.0, phi_1
                a_lo = min(0.92, alpha_guess * 0.85)
                f_lo = evaluator.evaluate(a_lo)
                for _ in range(4):
                    if f_lo <= target or a_lo <= 0.2:
                        break
                    a_hi, f_hi = a_lo, f_lo
                    a_lo = max(0.15, a_lo * 0.72)
                    f_lo = evaluator.evaluate(a_lo)

            best_a = 1.0
            best_err = abs(phi_1 - target)
            for cand_a, cand_f in ((a_lo, f_lo), (a_hi, f_hi)):
                if abs(cand_f - target) < best_err:
                    best_a, best_err = cand_a, abs(cand_f - target)

            if f_lo <= target <= f_hi and a_hi > a_lo:
                for _ in range(7):
                    if abs(f_hi - f_lo) > 1e-9:
                        a_sec = a_lo + (target - f_lo) * (a_hi - a_lo) / (f_hi - f_lo)
                        # Safeguard within central 80% of bracket
                        margin = 0.1 * (a_hi - a_lo)
                        a_mid = float(np.clip(a_sec, a_lo + margin, a_hi - margin))
                    else:
                        a_mid = 0.5 * (a_lo + a_hi)
                    f_mid = evaluator.evaluate(a_mid)
                    err = abs(f_mid - target)
                    if err < best_err:
                        best_a, best_err = a_mid, err
                    if err <= max(1.5e-3, 0.01 * target):
                        break
                    if f_mid < target:
                        a_lo, f_lo = a_mid, f_mid
                    else:
                        a_hi, f_hi = a_mid, f_mid

            scale_applied = best_a
            if abs(scale_applied - 1.0) > 1e-6:
                voids = [v.scaled_copy(scale_applied) for v in voids]
                if not allow_void_overlap and scale_applied > 1.0:
                    # Warm-started polish pass so enlarged open-boundary voids stay mutually separated
                    polish = RigidNURBSPackingSolver3D(
                        min_spacing_ratio=min_spacing_ratio,
                        iterations_max=max(120, iterations_max // 3),
                        wall_clearance=0.0 if wall_clearance is None else float(wall_clearance),
                        eta_trans=eta_trans,
                        eta_rot=eta_rot,
                        theta_max=theta_max,
                        solver_grid=solver_grid,
                        tol=tol,
                        enforce_finite_walls=enforce_finite,
                        enforce_symmetric_walls=enforce_sym,
                    )
                    polish_res = polish.solve(
                        voids,  # type: ignore[arg-type]
                        domain,  # type: ignore[arg-type]
                    )
                    converged = polish_res.converged
                    iterations += polish_res.iterations
                    max_pen = polish_res.max_penetration
                    max_bviol = polish_res.max_boundary_violation
                elif allow_void_overlap and (enforce_finite or enforce_sym):
                    _project_centers_inside_walls(
                        voids,
                        domain,
                        wall_clearance=wall_clearance,
                        enforce_symmetric_clearance=enforce_sym,
                        min_gap=gap * scale_applied,
                    )

        est_vf = estimate_void_volume_fraction(
            voids,
            domain,
            mirror_across_symmetric=eff_mirror,
            num_qmc_points=num_qmc_points,
            solid_occupancy_fn=solid_occupancy_fn,
        )
    else:
        est_vf = estimate_void_volume_fraction(
            voids,
            domain,
            mirror_across_symmetric=eff_mirror,
            num_qmc_points=num_qmc_points,
            solid_occupancy_fn=solid_occupancy_fn,
        )

    nom_sum_vf = float(sum(v.shape.compute_shape_metrics().volume for v in voids)) / domain.volume
    return VoidInsertionResult(
        converged=bool(converged),
        iterations=int(iterations),
        allow_void_overlap=bool(allow_void_overlap),
        mirror_across_symmetric=eff_mirror,
        target_void_vf=None if void_vf is None else float(void_vf),
        nominal_sum_void_vf=float(nom_sum_vf),
        estimated_void_vf=float(est_vf),
        scale_factor_applied=float(scale_applied),
        max_void_penetration=float(max_pen),
        max_boundary_violation=float(max_bviol),
        voids=list(voids),
    )


def verify_void_configuration(
    voids: Sequence[RigidNURBSVoid3D],
    domain: Domain3DLike,
    *,
    allow_void_overlap: bool = False,
    min_gap: float = 0.0,
    wall_clearance: Optional[float] = None,
    mirror_across_symmetric: bool = False,
    initial_signatures: Optional[Sequence[str]] = None,
    target_void_vf: Optional[float] = None,
    vf_tol: float = 0.02,
    num_u: int = 24,
    num_v: int = 36,
    tol: Optional[float] = None,
    solid_occupancy_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
) -> VoidVerificationReport:
    """Independently verify a 3D closed-NURBS void configuration."""
    v_list = list(voids)
    n_v = len(v_list)
    if n_v == 0:
        vf_ok = True if target_void_vf is None else (abs(float(target_void_vf)) <= vf_tol)
        return VoidVerificationReport(
            passed=vf_ok,
            allow_void_overlap=bool(allow_void_overlap),
            intersecting_void_pairs=[],
            min_void_clearance=float("inf"),
            max_void_penetration=0.0,
            max_boundary_violation=0.0,
            estimated_void_vf=0.0,
            rigidity_preserved=True,
        )

    avg_r_eq = float(
        np.mean([v.shape.compute_shape_metrics().equivalent_radius for v in v_list])
    )
    tol_val = (1e-3 * avg_r_eq) if tol is None else float(tol)

    # Rigidity & SO(3) check
    rigidity_ok = True
    if initial_signatures is not None:
        if len(initial_signatures) != n_v:
            rigidity_ok = False
        else:
            for v, sig in zip(v_list, initial_signatures):
                if v.shape.rigidity_signature() != sig:
                    rigidity_ok = False
    for v in v_list:
        R = v.rotation_matrix()
        if (
            float(np.max(np.abs(R.T @ R - np.eye(3)))) > 1e-11
            or abs(float(np.linalg.det(R)) - 1.0) > 1e-11
        ):
            rigidity_ok = False

    # Independent boundary check honoring open-FINITE and mirror_across_symmetric semantics
    max_bviol = 0.0
    for v in v_list:
        lverts, _, _ = v.shape.tessellate(num_u=num_u, num_v=num_v)
        wverts = v.transform_points(lverts)
        for face in domain.boundaries:
            if face.type is BoundaryType.PERIODIC:
                continue
            if face.type is BoundaryType.FINITE:
                if wall_clearance is None:
                    # Only require void center not outside FINITE wall
                    sd_c = float(face.get_signed_distance(v.position))
                    max_bviol = max(max_bviol, max(0.0, -sd_c))
                else:
                    min_d = float(np.min(face.get_signed_distance(wverts)))
                    max_bviol = max(max_bviol, max(0.0, float(wall_clearance) - min_d))
            elif face.type is BoundaryType.SYMMETRIC:
                if mirror_across_symmetric:
                    sd_c = float(face.get_signed_distance(v.position))
                    max_bviol = max(max_bviol, max(0.0, -sd_c))
                else:
                    min_d = float(np.min(face.get_signed_distance(wverts)))
                    max_bviol = max(max_bviol, max(0.0, 0.5 * float(min_gap) - min_d))

    # Pairwise void-void check
    if not allow_void_overlap:
        # Build a temporary domain copy where FINITE/SYMMETRIC faces match active clearance checks
        base_rep = verify_nurbs_packing_independent(
            v_list,  # type: ignore[arg-type]
            domain,  # type: ignore[arg-type]
            min_gap=min_gap,
            wall_clearance=0.0 if wall_clearance is None else float(wall_clearance),
            initial_signatures=initial_signatures,
            num_u=num_u,
            num_v=num_v,
            tol=tol_val,
        )
        intersecting_pairs = list(base_rep.intersecting_pairs)
        min_clear = float(base_rep.min_clearance)
        max_pen = float(base_rep.max_penetration)
        pairwise_ok = (
            len(intersecting_pairs) == 0
            and base_rep.penetrating_point_count == 0
            and min_clear >= float(min_gap) - tol_val
        )
    else:
        intersecting_pairs = []
        min_clear = 0.0
        max_pen = 0.0
        pairwise_ok = True

    est_vf = estimate_void_volume_fraction(
        v_list,
        domain,
        mirror_across_symmetric=mirror_across_symmetric,
        num_qmc_points=8192,
        solid_occupancy_fn=solid_occupancy_fn,
    )
    vf_ok = (
        True
        if target_void_vf is None
        else (abs(est_vf - float(target_void_vf)) <= float(vf_tol))
    )

    passed = bool(
        pairwise_ok
        and max_bviol <= tol_val
        and rigidity_ok
        and vf_ok
    )
    return VoidVerificationReport(
        passed=passed,
        allow_void_overlap=bool(allow_void_overlap),
        intersecting_void_pairs=intersecting_pairs,
        min_void_clearance=min_clear,
        max_void_penetration=max_pen,
        max_boundary_violation=float(max_bviol),
        estimated_void_vf=float(est_vf),
        rigidity_preserved=bool(rigidity_ok),
    )


class VoidPackingRVE3D:
    """High-level 3D RVE facade for generating porous pure-matrix RVEs with closed-NURBS voids."""

    def __init__(self) -> None:
        self.domain: Optional[BoxDomain3D] = None
        self.voids: List[RigidNURBSVoid3D] = []
        self._init_kwargs: Dict[str, Any] = {}
        self.last_result: Optional[VoidInsertionResult] = None

    def initialize_box_rve(
        self,
        num_voids: int,
        void_vf: float = 0.10,
        equivalent_radius: float = 1.0,
        box_dims: Optional[Sequence[float]] = None,
        aspect_ratios: Sequence[float] = (1.0, 1.0, 1.0),
        boundary_type: Union[
            BoundaryType,
            Sequence[BoundaryType],
            Mapping[str, BoundaryType],
        ] = BoundaryType.PERIODIC,
        shape_descriptors: Optional[Sequence[Union[VoidShapeDescriptor, ParticleShapeDescriptor]]] = None,
        shapes: Optional[Sequence[ClosedNURBSShape]] = None,
        void_aspect_ratios: Sequence[float] = (1.20, 1.0, 0.85),
        roughness: float = 0.18,
        angularity: float = 0.30,
        initial_positions: Optional[Sequence[Union[Sequence[float], np.ndarray]]] = None,
        initial_quaternions: Optional[Sequence[Union[Sequence[float], np.ndarray]]] = None,
        allow_void_overlap: bool = False,
        wall_clearance: Optional[float] = None,
        mirror_across_symmetric: Optional[bool] = None,
        seed: Optional[int] = None,
    ) -> None:
        """Initialize a 3D box RVE containing irregular closed-NURBS void cavities."""
        if isinstance(num_voids, bool) or num_voids < 1:
            raise ValueError(f"num_voids must be >= 1, got {num_voids}.")
        if not math.isfinite(void_vf) or void_vf <= 0.0 or void_vf >= 1.0:
            raise ValueError(f"void_vf must be in (0, 1), got {void_vf}.")

        rng = (
            np.random.default_rng(int(seed))
            if seed is not None
            else np.random.default_rng(int(np.random.randint(0, 2**31 - 1)))
        )

        # Build shapes first to size box_dims if omitted
        void_shapes: List[ClosedNURBSShape] = []
        if shapes is not None:
            if len(shapes) != num_voids:
                raise ValueError(
                    f"shapes length ({len(shapes)}) must equal num_voids ({num_voids})."
                )
            void_shapes = list(shapes)
        elif shape_descriptors is not None:
            if len(shape_descriptors) != num_voids:
                raise ValueError(
                    f"shape_descriptors length ({len(shape_descriptors)}) must equal num_voids ({num_voids})."
                )
            void_shapes = [generate_nurbs_void(d) for d in shape_descriptors]
        else:
            ar_v = (
                float(void_aspect_ratios[0]),
                float(void_aspect_ratios[1]),
                float(void_aspect_ratios[2]),
            )
            for i in range(num_voids):
                sub_seed = int(rng.integers(0, 2**24)) * 1024 + i + 17
                desc = VoidShapeDescriptor(
                    equivalent_radius=float(equivalent_radius),
                    aspect_ratios=ar_v,
                    roughness=float(roughness),
                    angularity=float(angularity),
                    seed=sub_seed,
                )
                void_shapes.append(generate_nurbs_void(desc))

        total_void_vol = float(sum(s.compute_shape_metrics().volume for s in void_shapes))
        if box_dims is None:
            ar = np.asarray(aspect_ratios, dtype=np.float64)
            if ar.shape != (3,) or not np.all(np.isfinite(ar)) or not np.all(ar > 0.0):
                raise ValueError(
                    f"aspect_ratios must be 3 strictly positive finite numbers, got {aspect_ratios}."
                )
            target_box_vol = total_void_vol / float(void_vf)
            scale = (target_box_vol / float(np.prod(ar))) ** (1.0 / 3.0)
            dims = ar * scale
        else:
            dims = np.asarray(box_dims, dtype=np.float64)

        self.domain = BoxDomain3D(dims=dims, boundary_type=boundary_type)
        eff_mirror = (
            bool(allow_void_overlap)
            if mirror_across_symmetric is None
            else bool(mirror_across_symmetric)
        )
        enforce_finite = wall_clearance is not None
        enforce_sym = not eff_mirror

        if initial_positions is not None:
            if len(initial_positions) != num_voids:
                raise ValueError(
                    f"initial_positions length ({len(initial_positions)}) must equal num_voids ({num_voids})."
                )
            positions = [
                self.domain.wrap_point(np.asarray(p, dtype=np.float64))
                for p in initial_positions
            ]
        else:
            positions = []
            for s in void_shapes:
                eq_r = s.compute_shape_metrics().equivalent_radius
                pos = np.empty(3, dtype=np.float64)
                for axis in range(3):
                    lo = float(self.domain.origin[axis])
                    hi = float(self.domain.max_corner[axis])
                    if not self.domain.periodic_axes[axis]:
                        f_min = self.domain.boundaries[2 * axis]
                        f_max = self.domain.boundaries[2 * axis + 1]
                        pad = min(0.85 * eq_r, 0.35 * (hi - lo))
                        if (f_min.type is BoundaryType.FINITE and enforce_finite) or (
                            f_min.type is BoundaryType.SYMMETRIC and enforce_sym
                        ):
                            lo += pad
                        if (f_max.type is BoundaryType.FINITE and enforce_finite) or (
                            f_max.type is BoundaryType.SYMMETRIC and enforce_sym
                        ):
                            hi -= pad
                    pos[axis] = float(rng.uniform(lo, hi))
                positions.append(self.domain.wrap_point(pos))

        if initial_quaternions is not None:
            if len(initial_quaternions) != num_voids:
                raise ValueError(
                    f"initial_quaternions length ({len(initial_quaternions)}) must equal num_voids ({num_voids})."
                )
            quaternions = [quat_normalize(q) for q in initial_quaternions]
        else:
            quaternions = [random_unit_quaternion(rng) for _ in range(num_voids)]

        self.voids = [
            RigidNURBSVoid3D(
                index=i,
                shape=void_shapes[i],
                position=positions[i],
                quaternion=quaternions[i],
            )
            for i in range(num_voids)
        ]
        self._init_kwargs = {
            "void_vf": float(void_vf),
            "allow_void_overlap": bool(allow_void_overlap),
            "wall_clearance": wall_clearance,
            "mirror_across_symmetric": eff_mirror,
        }
        self.last_result = None

    def solve(
        self,
        min_spacing_ratio: float = 0.04,
        iterations_max: int = 500,
        wall_clearance: Optional[float] = None,
        allow_void_overlap: Optional[bool] = None,
        mirror_across_symmetric: Optional[bool] = None,
        calibrate_porosity: bool = True,
        num_qmc_points: int = 8192,
        eta_trans: float = 0.78,
        eta_rot: float = 0.40,
        theta_max: float = 0.15,
        solver_grid: Tuple[int, int] = ClosedNURBSShape.DEFAULT_SOLVER_GRID,
        tol: Optional[float] = None,
        iteration_callback: Optional[Callable[[int, float, float], None]] = None,
    ) -> VoidInsertionResult:
        """Relax (or coalesce) and porosity-calibrate the initialized voids."""
        if self.domain is None or not self.voids:
            raise ValueError("Call initialize_box_rve() before solve().")

        eff_overlap = (
            self._init_kwargs["allow_void_overlap"]
            if allow_void_overlap is None
            else bool(allow_void_overlap)
        )
        eff_wc = (
            self._init_kwargs["wall_clearance"]
            if wall_clearance is None
            else wall_clearance
        )
        eff_mirror = (
            self._init_kwargs["mirror_across_symmetric"]
            if mirror_across_symmetric is None
            else bool(mirror_across_symmetric)
        )

        res = insert_voids_in_domain(
            domain=self.domain,
            num_voids=len(self.voids),
            void_vf=self._init_kwargs["void_vf"] if calibrate_porosity else None,
            shapes=[v.shape for v in self.voids],
            initial_positions=[v.position.copy() for v in self.voids],
            initial_quaternions=[v.quaternion.copy() for v in self.voids],
            allow_void_overlap=eff_overlap,
            wall_clearance=eff_wc,
            mirror_across_symmetric=eff_mirror,
            calibrate_porosity=calibrate_porosity,
            num_qmc_points=num_qmc_points,
            min_spacing_ratio=min_spacing_ratio,
            iterations_max=iterations_max,
            eta_trans=eta_trans,
            eta_rot=eta_rot,
            theta_max=theta_max,
            solver_grid=solver_grid,
            tol=tol,
            iteration_callback=iteration_callback,
        )
        self.voids = list(res.voids)
        self.last_result = res
        return res

    def create_mesh(
        self,
        mesh_name: str = "VoidPackingRVE3D",
        **kwargs: Any,
    ) -> "Mesh3DResult":
        """Generate a conforming porous 3D tetrahedral mesh with voids subtracted."""
        if self.domain is None:
            raise ValueError("Call initialize_box_rve() before create_mesh().")
        from fiber_matrix.meshing.gmsh_mesher_3d_packing import VoidMesher3D

        if "mirror_across_symmetric" not in kwargs:
            kwargs["mirror_across_symmetric"] = self._init_kwargs.get(
                "mirror_across_symmetric", False
            )
        return VoidMesher3D(mesh_name).create_mesh(
            self.voids, self.domain, **kwargs
        )

    def draw(self, **kwargs: Any) -> Tuple[Any, Any]:
        """Draw the 3D void microstructure."""
        if self.domain is None:
            raise ValueError("Call initialize_box_rve() before draw().")
        from fiber_matrix.visualization.plotting_3d import draw_voids_3d

        return draw_voids_3d(self.voids, self.domain, **kwargs)

    def animate(
        self,
        output_path: Union[str, Path],
        *,
        solve_kwargs: Optional[Dict[str, Any]] = None,
        **gif_kwargs: Any,
    ) -> Tuple[VoidInsertionResult, Path]:
        """Solve the void RVE while recording and exporting a 3D relaxation GIF."""
        if self.domain is None:
            raise ValueError("Call initialize_box_rve() before animate().")
        from fiber_matrix.visualization.animation_3d import animate_void_packing_3d

        return animate_void_packing_3d(
            self, output_path, solve_kwargs=solve_kwargs, **gif_kwargs
        )

    def create_viewer(
        self,
        *,
        show: bool = False,
        block: bool = True,
        **kwargs: Any,
    ) -> "InteractiveViewer3D":
        """Create an interactive 3D viewer for the porous void RVE."""
        if self.domain is None:
            raise ValueError("Call initialize_box_rve() before create_viewer().")
        from fiber_matrix.visualization.viewer_3d import create_void_viewer_3d

        return create_void_viewer_3d(
            self.voids, self.domain, show=show, block=block, **kwargs
        )
