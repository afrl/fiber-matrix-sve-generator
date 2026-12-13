"""2D non-circular fiber packing with exact non-convex contact and SO(2) relaxation.

Implements:
- :class:`ShapedFiber2D` — 2D fiber with pose ``(center, angle)`` and :class:`CrossSection2D`.
- :class:`ShapedFiberPackingSolver2D` — iterative ``(x, y, theta)`` overlap and clearance
  relaxation with vectorized exact non-convex contour contact detection, periodic lattice
  image handling (rectangular and hexagonal domains), and scalar ``SO(2)`` torque updates.
- :func:`verify_shaped_packing_2d` — independent dense-contour verification across all
  periodic images and boundaries.
- :class:`ShapedFiberRVE2D` — high-level facade for rectangular/hexagonal shaped-fiber RVEs.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np

from fiber_matrix.models.boundary import BoundaryType, LinearBoundary
from fiber_matrix.models.cross_section import (
    CrossSection2D,
    _point_in_polygon_batch,
    _polygon_signed_area_and_centroid,
)


class ShapedFiber2D:
    """A 2D non-circular fiber with position ``center``, orientation ``angle``, and ``section``."""

    def __init__(
        self,
        index: int,
        center: Union[Sequence[float], np.ndarray],
        angle: float,
        section: CrossSection2D,
    ) -> None:
        if not isinstance(section, CrossSection2D):
            raise ValueError(f"section must be a CrossSection2D, got {type(section).__name__}.")
        c = np.asarray(center, dtype=np.float64).copy()
        if c.shape != (2,) or not np.all(np.isfinite(c)):
            raise ValueError("center must be a finite 2D coordinate of shape (2,).")
        ang = float(angle)
        if not math.isfinite(ang):
            raise ValueError(f"angle must be finite, got {angle!r}.")

        self.index: int = int(index)
        self.center: np.ndarray = c
        self.angle: float = ang
        self.section: CrossSection2D = section
        self._local_poly_cache: dict[int, np.ndarray] = {}

    @property
    def bounding_radius(self) -> float:
        return self.section.bounding_radius

    def _get_local_outer(self, n_pts: int) -> np.ndarray:
        poly = self._local_poly_cache.get(n_pts)
        if poly is None:
            poly = self.section.sample_polygon(n_pts)
            self._local_poly_cache[n_pts] = poly
        return poly

    def _transform(
        self, local_pts: np.ndarray, shift: Optional[Union[Sequence[float], np.ndarray]] = None
    ) -> np.ndarray:
        c = math.cos(self.angle)
        s = math.sin(self.angle)
        rot = np.array([[c, -s], [s, c]], dtype=np.float64)
        world = local_pts @ rot.T + self.center[np.newaxis, :]
        if shift is not None:
            world = world + np.asarray(shift, dtype=np.float64)[np.newaxis, :]
        return world

    def world_outer_polygon(
        self,
        n_pts: int = 48,
        shift: Optional[Union[Sequence[float], np.ndarray]] = None,
    ) -> np.ndarray:
        """Return CCW world-space ``(K, 2)`` outer contour polygon."""
        return self._transform(self._get_local_outer(n_pts), shift=shift)

    def world_inner_polygon(
        self,
        n_pts: int = 36,
        shift: Optional[Union[Sequence[float], np.ndarray]] = None,
    ) -> Optional[np.ndarray]:
        """Return CCW world-space inner contour polygon, or None if solid."""
        local_in = self.section.sample_inner_polygon(n_pts)
        if local_in is None:
            return None
        return self._transform(local_in, shift=shift)

    def world_aabb(
        self,
        shift: Optional[Union[Sequence[float], np.ndarray]] = None,
        n_pts: int = 48,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return world-space 2D AABB ``(aabb_min, aabb_max)``."""
        poly = self.world_outer_polygon(n_pts=n_pts, shift=shift)
        return poly.min(axis=0), poly.max(axis=0)

    def translate(self, dx: Union[Sequence[float], np.ndarray]) -> None:
        """Translate fiber center by 2D vector ``dx``."""
        d = np.asarray(dx, dtype=np.float64)
        if d.shape != (2,):
            raise ValueError("dx must have shape (2,).")
        self.center = self.center + d

    def rotate(self, dtheta: float) -> None:
        """Rotate fiber orientation in ``SO(2)`` by ``dtheta`` radians."""
        self.angle = (self.angle + float(dtheta)) % (2.0 * math.pi)


@dataclass(frozen=True)
class ShapedPackingResult2D:
    """Summary returned by :class:`ShapedFiberPackingSolver2D`."""

    converged: bool
    iterations: int
    max_penetration: float
    max_boundary_violation: float
    area_fraction: float
    min_clearance: float
    overlapping_pairs: int
    passed: bool


@dataclass(frozen=True)
class ShapedVerificationReport2D:
    """Independent dense-contour verification report for a 2D shaped-fiber packing."""

    passed: bool
    num_fibers: int
    area_fraction: float
    min_clearance: float
    max_penetration: float
    max_boundary_violation: float
    overlapping_pairs: int
    edge_crossing_pairs: int


# ----------------------------------------------------------------------
# 2D Domain Geometry & Periodic Lattice Utilities
# ----------------------------------------------------------------------


def _boundary_polygon_vertices(boundaries: Sequence[LinearBoundary]) -> np.ndarray:
    """Extract ordered 2D RVE boundary polygon vertices from a closed ``LinearBoundary`` chain."""
    if not boundaries:
        raise ValueError("boundaries cannot be empty.")
    rem = list(boundaries)
    chain = [rem.pop(0)]
    verts = [np.asarray(chain[0].points[0], dtype=np.float64)]
    curr_end = np.asarray(chain[0].points[1], dtype=np.float64)
    while rem:
        best_idx = -1
        best_dist = math.inf
        best_flip = False
        for idx, b in enumerate(rem):
            p0 = np.asarray(b.points[0], dtype=np.float64)
            p1 = np.asarray(b.points[1], dtype=np.float64)
            d0 = float(np.linalg.norm(p0 - curr_end))
            d1 = float(np.linalg.norm(p1 - curr_end))
            if d0 < best_dist:
                best_dist = d0
                best_idx = idx
                best_flip = False
            if d1 < best_dist:
                best_dist = d1
                best_idx = idx
                best_flip = True
        b = rem.pop(best_idx)
        verts.append(curr_end.copy())
        curr_end = np.asarray(b.points[0] if best_flip else b.points[1], dtype=np.float64)
    arr = np.asarray(verts, dtype=np.float64)
    area, _ = _polygon_signed_area_and_centroid(arr)
    if area < 0.0:
        arr = arr[::-1].copy()
    return arr


def _compute_rve_area(boundaries: Sequence[LinearBoundary]) -> float:
    verts = _boundary_polygon_vertices(boundaries)
    area, _ = _polygon_signed_area_and_centroid(verts)
    return abs(area)


def _extract_periodic_shifts(
    boundaries: Sequence[LinearBoundary], *, max_ring: int = 1
) -> List[np.ndarray]:
    """Compute unique 2D periodic lattice shifts ``(0, 0)`` plus neighbor cell translations."""
    raw_vecs: List[np.ndarray] = []
    for b in boundaries:
        if b.type == BoundaryType.PERIODIC and b.pair is not None:
            vec = b.get_periodic_vector()
            if vec is not None:
                v = np.asarray(vec, dtype=np.float64)
                if float(np.linalg.norm(v)) > 1e-12:
                    raw_vecs.append(v)

    zero = np.zeros(2, dtype=np.float64)
    if not raw_vecs:
        return [zero]

    # Pick shortest basis vector b1, then shortest non-collinear b2 (if 2D periodic)
    raw_vecs.sort(key=lambda v: float(np.linalg.norm(v)))
    b1 = raw_vecs[0]
    b1_len = float(np.linalg.norm(b1))
    b2: Optional[np.ndarray] = None
    for v in raw_vecs[1:]:
        cross = abs(float(b1[0] * v[1] - b1[1] * v[0]))
        if cross > 1e-6 * b1_len * float(np.linalg.norm(v)):
            b2 = v
            break

    candidates: List[np.ndarray] = [zero]
    if b2 is None:
        for m in range(-max_ring, max_ring + 1):
            candidates.append(float(m) * b1)
    else:
        for m in range(-max_ring, max_ring + 1):
            for n in range(-max_ring, max_ring + 1):
                candidates.append(float(m) * b1 + float(n) * b2)
        # Also guarantee all direct boundary pair vectors are present (e.g. hexagonal 6-neighbors)
        for v in raw_vecs:
            candidates.append(v)

    tol = 1e-7 * b1_len
    unique: List[np.ndarray] = []
    for cand in candidates:
        if not any(float(np.linalg.norm(cand - u)) <= tol for u in unique):
            unique.append(cand)
    return unique


def _wrap_point_in_boundaries(
    point: np.ndarray, boundaries: Sequence[LinearBoundary]
) -> np.ndarray:
    """Wrap a 2D point back inside a convex RVE across ``PERIODIC`` boundaries."""
    p = np.asarray(point, dtype=np.float64).copy()
    periodic_b = [b for b in boundaries if b.type == BoundaryType.PERIODIC and b.pair is not None]
    if not periodic_b:
        return p

    for _ in range(12):
        moved = False
        for b in periodic_b:
            sd = b.get_signed_distance(p)
            if sd < -1e-12:
                vec = b.get_periodic_vector()
                if vec is not None:
                    p = p + np.asarray(vec, dtype=np.float64)
                    moved = True
                    break
        if not moved:
            break
    return p


# ----------------------------------------------------------------------
# Exact Vectorized Non-Convex 2D Polygon Contact Geometry
# ----------------------------------------------------------------------


def _closest_points_to_polygon_edges(
    query_pts: np.ndarray, polygon: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each query point ``(N, 2)``, find closest point on closed CCW ``polygon`` ``(M, 2)``.

    Returns
    -------
    dists : np.ndarray, shape ``(N,)``
        Minimum Euclidean distance from each query point to ``polygon``.
    closest_pts : np.ndarray, shape ``(N, 2)``
        Closest point on ``polygon`` boundary for each query point.
    outward_normals : np.ndarray, shape ``(N, 2)``
        Unit outward edge normal of the closest edge on ``polygon`` (right-hand normal of CCW edge).
    """
    a = polygon  # (M, 2)
    b = np.roll(polygon, -1, axis=0)  # (M, 2)
    ab = b - a  # (M, 2)
    ab_len2 = np.sum(ab * ab, axis=1)  # (M,)
    ab_len = np.sqrt(np.maximum(ab_len2, 1e-30))
    # For CCW polygon, outward unit normal is (dy, -dx) / len
    edge_normals = np.column_stack((ab[:, 1] / ab_len, -ab[:, 0] / ab_len))

    # Broadcast: (N, M, 2)
    ap = query_pts[:, np.newaxis, :] - a[np.newaxis, :, :]
    t = np.sum(ap * ab[np.newaxis, :, :], axis=2) / np.maximum(ab_len2[np.newaxis, :], 1e-30)
    t = np.clip(t, 0.0, 1.0)
    proj = a[np.newaxis, :, :] + t[:, :, np.newaxis] * ab[np.newaxis, :, :]
    diff = query_pts[:, np.newaxis, :] - proj
    d2 = np.sum(diff * diff, axis=2)

    best_e = np.argmin(d2, axis=1)
    n_idx = np.arange(query_pts.shape[0])
    dists = np.sqrt(np.maximum(d2[n_idx, best_e], 0.0))
    closest_pts = proj[n_idx, best_e]
    outward_normals = edge_normals[best_e]
    return dists, closest_pts, outward_normals


def _detect_edge_crossings(
    poly_a: np.ndarray, poly_b: np.ndarray, tol: float = 1e-12
) -> Tuple[bool, Optional[np.ndarray]]:
    """Vectorized segment-segment intersection test between closed polygons ``poly_a`` and ``poly_b``.

    Returns ``(has_crossing, mean_intersection_point)``.
    """
    a1 = poly_a  # (N, 2)
    a2 = np.roll(poly_a, -1, axis=0)
    b1 = poly_b  # (M, 2)
    b2 = np.roll(poly_b, -1, axis=0)

    r = a2 - a1  # (N, 2)
    s = b2 - b1  # (M, 2)

    # denom[i, j] = r[i] x s[j]
    denom = r[:, 0:1] * s[np.newaxis, :, 1] - r[:, 1:2] * s[np.newaxis, :, 0]
    qp_x = b1[np.newaxis, :, 0] - a1[:, 0:1]
    qp_y = b1[np.newaxis, :, 1] - a1[:, 1:2]

    non_parallel = np.abs(denom) > tol
    safe_denom = np.where(non_parallel, denom, 1.0)
    t = (qp_x * s[np.newaxis, :, 1] - qp_y * s[np.newaxis, :, 0]) / safe_denom
    u = (qp_x * r[:, 1:2] - qp_y * r[:, 0:1]) / safe_denom

    hit = non_parallel & (t >= -tol) & (t <= 1.0 + tol) & (u >= -tol) & (u <= 1.0 + tol)
    if not np.any(hit):
        return False, None

    ii, jj = np.nonzero(hit)
    t_hit = np.clip(t[ii, jj], 0.0, 1.0)
    pts = a1[ii] + t_hit[:, np.newaxis] * r[ii]
    return True, np.mean(pts, axis=0)


def _compute_polygon_pair_contact(
    poly_a: np.ndarray,
    center_a: np.ndarray,
    poly_b: np.ndarray,
    center_b: np.ndarray,
    min_gap: float,
) -> Tuple[bool, float, float, List[Tuple[np.ndarray, np.ndarray, float]]]:
    """Exact non-convex 2D contact analysis between ``poly_a`` and ``poly_b``.

    Returns
    -------
    has_violation : bool
        True if contours overlap, cross, or have clearance ``< min_gap``.
    max_penetration : float
        Maximum penetration / gap deficit ``>= 0`` (0 if separated by ``>= min_gap``).
    signed_clearance : float
        Minimum signed surface-to-surface clearance (negative when penetrating).
    contacts : list of ``(p_c, n_push_a, delta)``
        Active contact points, unit separation normals pushing A away from B, and depths.
    """
    in_b = _point_in_polygon_batch(poly_a, poly_b)
    in_a = _point_in_polygon_batch(poly_b, poly_a)

    d_a, q_a, norm_b_out = _closest_points_to_polygon_edges(poly_a, poly_b)
    d_b, q_b, norm_a_out = _closest_points_to_polygon_edges(poly_b, poly_a)

    # Signed distances: negative inside, positive outside
    sd_a = np.where(in_b, -d_a, d_a)
    sd_b = np.where(in_a, -d_b, d_b)
    min_sd = min(float(np.min(sd_a)), float(np.min(sd_b)))

    contacts: List[Tuple[np.ndarray, np.ndarray, float]] = []
    c_diff = center_a - center_b
    c_dist = float(np.linalg.norm(c_diff))
    fallback_n = (
        c_diff / c_dist if c_dist > 1e-15 else np.array([1.0, 0.0], dtype=np.float64)
    )

    # Active vertices of A penetrating or within min_gap of B
    act_a = np.nonzero(sd_a < min_gap)[0]
    for idx in act_a:
        p = poly_a[idx]
        q = q_a[idx]
        depth = float(min_gap - sd_a[idx])
        if in_b[idx]:
            vec = q - p  # push A vertex out toward nearest boundary of B
            vlen = float(np.linalg.norm(vec))
            n_vec = vec / vlen if vlen > 1e-14 else norm_b_out[idx]
        else:
            vec = p - q  # push A vertex away from B
            vlen = float(np.linalg.norm(vec))
            n_vec = vec / vlen if vlen > 1e-14 else norm_b_out[idx]
        contacts.append((p, n_vec, depth))

    # Active vertices of B penetrating or within min_gap of A
    act_b = np.nonzero(sd_b < min_gap)[0]
    for idx in act_b:
        p = poly_b[idx]
        q = q_b[idx]
        depth = float(min_gap - sd_b[idx])
        if in_a[idx]:
            # Vector pushing B out of A is (q - p), so normal pushing A away from B is (p - q)
            vec = p - q
            vlen = float(np.linalg.norm(vec))
            n_vec = vec / vlen if vlen > 1e-14 else -norm_a_out[idx]
        else:
            # Vector pushing B away from A is (p - q), so normal pushing A away from B is (q - p)
            vec = q - p
            vlen = float(np.linalg.norm(vec))
            n_vec = vec / vlen if vlen > 1e-14 else -norm_a_out[idx]
        contacts.append((q, n_vec, depth))

    # Check edge-edge crossings (catches thin crossing corners with no interior vertices)
    if not np.any(in_b) and not np.any(in_a):
        has_cross, x_pt = _detect_edge_crossings(poly_a, poly_b)
        if has_cross:
            # Estimate penetration from edge proximity + min_gap
            est_depth = max(min_gap, 0.05 * max(float(np.min(d_a)), float(np.min(d_b)), 1e-4))
            min_sd = min(min_sd, -est_depth)
            assert x_pt is not None
            contacts.append((x_pt, fallback_n, est_depth + min_gap))

    if not contacts:
        return False, 0.0, min_sd, contacts

    max_pen = max(c[2] for c in contacts)
    return True, max_pen, min_sd, contacts


# ----------------------------------------------------------------------
# Packing Solver & Independent Verification
# ----------------------------------------------------------------------


class ShapedFiberPackingSolver2D:
    """Iterative ``(x, y, theta)`` packing relaxation solver with ``SO(2)`` torque response."""

    def __init__(
        self,
        *,
        eta_trans: float = 0.65,
        eta_rot: float = 0.45,
        theta_max: float = 0.25,
        n_contour_pts: int = 48,
    ) -> None:
        self.eta_trans: float = float(eta_trans)
        self.eta_rot: float = float(eta_rot)
        self.theta_max: float = float(theta_max)
        self.n_contour_pts: int = int(n_contour_pts)

    def solve(
        self,
        fibers: Sequence[ShapedFiber2D],
        boundaries: Sequence[LinearBoundary],
        *,
        min_gap: float = 0.0,
        max_iterations: int = 1200,
        tol: Optional[float] = None,
        seed: Optional[int] = None,
    ) -> ShapedPackingResult2D:
        """Relax ``(x, y, theta)`` poses until all overlaps and boundary violations are resolved."""
        fiber_list = list(fibers)
        n = len(fiber_list)
        rve_area = _compute_rve_area(boundaries)
        total_fiber_area = sum(f.section.area for f in fiber_list)
        area_fraction = total_fiber_area / rve_area if rve_area > 0.0 else 0.0

        if n == 0:
            return ShapedPackingResult2D(
                converged=True,
                iterations=0,
                max_penetration=0.0,
                max_boundary_violation=0.0,
                area_fraction=0.0,
                min_clearance=math.inf,
                overlapping_pairs=0,
                passed=True,
            )

        gap = float(min_gap)
        if not math.isfinite(gap) or gap < 0.0:
            raise ValueError(f"min_gap must be finite and >= 0, got {min_gap!r}.")

        avg_r = float(np.mean([f.bounding_radius for f in fiber_list]))
        pen_tol = float(tol) if tol is not None else max(1e-6 * avg_r, 1e-12)
        shifts = _extract_periodic_shifts(boundaries, max_ring=1)
        rng = np.random.default_rng(seed)

        # Compute exact chordal sagitta padding per fiber so enforcing eff_gap on the
        # solver's n_contour_pts polyline guarantees clearance >= min_gap on the true smooth curve.
        sagittas = np.zeros(n, dtype=np.float64)
        for i, f in enumerate(fiber_list):
            if not f.section.is_polygonal:
                t_v = np.linspace(0.0, 1.0, self.n_contour_pts, endpoint=False, dtype=np.float64)
                t_m = t_v + 0.5 / float(self.n_contour_pts)
                p_v = f.section.evaluate(t_v)
                p_m_exact = f.section.evaluate(t_m)
                p_m_chord = 0.5 * (p_v + np.roll(p_v, -1, axis=0))
                sagittas[i] = float(np.max(np.linalg.norm(p_m_exact - p_m_chord, axis=1)))

        # Ensure initial centers lie inside periodic domain
        for f in fiber_list:
            f.center = _wrap_point_in_boundaries(f.center, boundaries)

        clean_passes = 0
        max_pen = 0.0
        max_bnd = 0.0
        min_clear = math.inf
        overlap_pairs = 0
        stagnant_iters = 0
        prev_err = math.inf

        for it in range(1, int(max_iterations) + 1):
            dx_acc = np.zeros((n, 2), dtype=np.float64)
            dth_acc = np.zeros(n, dtype=np.float64)
            contact_counts = np.zeros(n, dtype=np.int64)

            # Precompute current base world polygons and AABBs
            polys = [f.world_outer_polygon(self.n_contour_pts) for f in fiber_list]
            aabb_mins = [p.min(axis=0) for p in polys]
            aabb_maxs = [p.max(axis=0) for p in polys]
            b_radii = [f.bounding_radius for f in fiber_list]
            in_radii = [f.section.inscribed_radius for f in fiber_list]
            areas = [f.section.area for f in fiber_list]
            j_vals = [f.section.polar_moment for f in fiber_list]

            iter_max_pen = 0.0
            iter_max_bnd = 0.0
            iter_min_clear = math.inf
            iter_overlaps = 0

            # 1. Pairwise fiber-fiber contacts (including periodic images & self-periodic images)
            for i in range(n):
                fi = fiber_list[i]
                pi = polys[i]
                amin_i = aabb_mins[i]
                amax_i = aabb_maxs[i]
                ri = b_radii[i]
                ci = fi.center

                for j in range(i, n):
                    fj = fiber_list[j]
                    pj_base = polys[j]
                    amin_j_base = aabb_mins[j]
                    amax_j_base = aabb_maxs[j]
                    rj = b_radii[j]
                    eff_gap = gap + float(sagittas[i] + sagittas[j])
                    r_sum = ri + rj + eff_gap

                    for sh in shifts:
                        is_zero_shift = float(np.linalg.norm(sh)) <= 1e-15
                        if i == j and is_zero_shift:
                            continue
                        # Avoid double-counting symmetric self-shifts (+sh and -sh)
                        if i == j and (sh[0] < -1e-15 or (abs(sh[0]) <= 1e-15 and sh[1] < -1e-15)):
                            continue

                        cj = fj.center + sh
                        c_diff = ci - cj
                        c_dist = float(np.linalg.norm(c_diff))
                        if c_dist > r_sum:
                            continue

                        amin_j = amin_j_base + sh
                        amax_j = amax_j_base + sh
                        if (
                            amax_i[0] + eff_gap < amin_j[0]
                            or amax_j[0] + eff_gap < amin_i[0]
                            or amax_i[1] + eff_gap < amin_j[1]
                            or amax_j[1] + eff_gap < amin_i[1]
                        ):
                            continue

                        pj = pj_base if is_zero_shift else (pj_base + sh[np.newaxis, :])
                        violated, pair_pen, pair_sd, contacts = _compute_polygon_pair_contact(
                            pi, ci, pj, cj, eff_gap
                        )
                        if pair_sd < iter_min_clear:
                            iter_min_clear = pair_sd

                        if not violated or pair_pen <= pen_tol:
                            continue

                        iter_overlaps += 1
                        if pair_pen > iter_max_pen:
                            iter_max_pen = pair_pen

                        # Weighted contact resolution with exact SO(2) torque
                        weights = np.array([c[2] for c in contacts], dtype=np.float64)
                        w_sum = float(np.sum(weights))
                        if w_sum <= 1e-30:
                            continue
                        weights /= w_sum

                        # Effective displacement and torque per unit area
                        n_eff = np.zeros(2, dtype=np.float64)
                        tau_i = 0.0
                        tau_j = 0.0
                        for (pc, n_vec, _), wk in zip(contacts, weights):
                            imp = pair_pen * n_vec
                            n_eff += wk * imp
                            ri_vec = pc - ci
                            rj_vec = pc - cj
                            tau_i += wk * float(ri_vec[0] * imp[1] - ri_vec[1] * imp[0])
                            tau_j += wk * float(rj_vec[0] * (-imp[1]) - rj_vec[1] * (-imp[0]))

                        # Deep/concentric overlap guard: when inscribed circles overlap and
                        # far-side exit normals point backward or cancel out, push apart along
                        # the center-to-center line until outside the deep-overlap regime.
                        if i != j:
                            if c_dist > 1e-12:
                                sep_dir = c_diff / c_dist
                            else:
                                ang_sep = float(rng.uniform(0.0, 2.0 * math.pi))
                                sep_dir = np.array(
                                    [math.cos(ang_sep), math.sin(ang_sep)], dtype=np.float64
                                )
                            in_sum = in_radii[i] + in_radii[j]
                            if c_dist < in_sum and float(np.dot(n_eff, sep_dir)) < 0.25 * pair_pen:
                                deep_push = max(pair_pen, (in_sum + eff_gap) - c_dist)
                                n_eff = deep_push * sep_dir
                            elif float(np.linalg.norm(n_eff)) < 0.2 * pair_pen:
                                n_eff = pair_pen * sep_dir

                        if i == j:
                            # Self-periodic overlap: rotate fiber out of alignment
                            dth_i = float(
                                np.clip(
                                    self.eta_rot * (areas[i] * tau_i) / max(j_vals[i], 1e-30),
                                    -self.theta_max,
                                    self.theta_max,
                                )
                            )
                            if abs(dth_i) < 1e-6:
                                dth_i = 0.1 * self.theta_max
                            dth_acc[i] += dth_i
                            contact_counts[i] += 1
                        else:
                            # Inverse-area splitting weights
                            w_i = areas[j] / (areas[i] + areas[j])
                            w_j = areas[i] / (areas[i] + areas[j])
                            dx_acc[i] += self.eta_trans * w_i * n_eff
                            dx_acc[j] -= self.eta_trans * w_j * n_eff
                            dth_acc[i] += float(
                                np.clip(
                                    self.eta_rot * (areas[i] * tau_i) / max(j_vals[i], 1e-30),
                                    -self.theta_max,
                                    self.theta_max,
                                )
                            )
                            dth_acc[j] += float(
                                np.clip(
                                    self.eta_rot * (areas[j] * tau_j) / max(j_vals[j], 1e-30),
                                    -self.theta_max,
                                    self.theta_max,
                                )
                            )
                            contact_counts[i] += 1
                            contact_counts[j] += 1

            # 2. Non-periodic boundary enforcement (FINITE & SYMMETRIC)
            for b in boundaries:
                if b.type == BoundaryType.PERIODIC:
                    continue
                inward_n = np.asarray(b.get_move_vector(), dtype=np.float64)
                p0_b = np.asarray(b.points[0], dtype=np.float64)
                for i in range(n):
                    wall_gap = 0.5 * gap + float(sagittas[i])
                    pi = polys[i]
                    ci = fiber_list[i].center
                    sds = (pi - p0_b[np.newaxis, :]) @ inward_n
                    min_sd_b = float(np.min(sds))
                    if min_sd_b < wall_gap - pen_tol:
                        viol = wall_gap - min_sd_b
                        if viol > iter_max_bnd:
                            iter_max_bnd = viol
                        bad = np.nonzero(sds < wall_gap)[0]
                        depths = wall_gap - sds[bad]
                        w_b = depths / max(float(np.sum(depths)), 1e-30)
                        dx_acc[i] += self.eta_trans * viol * inward_n
                        tau_b = 0.0
                        for idx_v, wk in zip(bad, w_b):
                            rv = pi[idx_v] - ci
                            imp = viol * inward_n
                            tau_b += wk * float(rv[0] * imp[1] - rv[1] * imp[0])
                        dth_acc[i] += float(
                            np.clip(
                                self.eta_rot * (areas[i] * tau_b) / max(j_vals[i], 1e-30),
                                -self.theta_max,
                                self.theta_max,
                            )
                        )
                        contact_counts[i] += 1

            max_pen = iter_max_pen
            max_bnd = iter_max_bnd
            min_clear = iter_min_clear
            overlap_pairs = iter_overlaps

            if iter_overlaps == 0 and iter_max_bnd <= pen_tol:
                clean_passes += 1
                if clean_passes >= 2:
                    return ShapedPackingResult2D(
                        converged=True,
                        iterations=it,
                        max_penetration=max_pen,
                        max_boundary_violation=max_bnd,
                        area_fraction=area_fraction,
                        min_clearance=min_clear,
                        overlapping_pairs=0,
                        passed=True,
                    )
                continue

            clean_passes = 0

            # Anti-jamming kick if error stagnates
            curr_err = max(iter_max_pen, iter_max_bnd)
            if curr_err > 0.995 * prev_err:
                stagnant_iters += 1
            else:
                stagnant_iters = 0
            prev_err = curr_err

            do_kick = stagnant_iters >= 25
            if do_kick:
                stagnant_iters = 0

            # Apply normalized damped pose updates
            for i in range(n):
                cnt = int(contact_counts[i])
                if cnt > 0:
                    scale = 1.0 / math.sqrt(float(cnt))
                    step_x = scale * dx_acc[i]
                    max_step = 0.35 * b_radii[i]
                    step_norm = float(np.linalg.norm(step_x))
                    if step_norm > max_step:
                        step_x = step_x * (max_step / step_norm)
                    step_th = float(
                        np.clip(scale * dth_acc[i], -self.theta_max, self.theta_max)
                    )
                    if do_kick:
                        step_x = step_x + rng.normal(0.0, 0.08 * b_radii[i], size=2)
                        step_th += float(rng.uniform(-0.25, 0.25))
                    fiber_list[i].translate(step_x)
                    fiber_list[i].rotate(step_th)
                    fiber_list[i].center = _wrap_point_in_boundaries(
                        fiber_list[i].center, boundaries
                    )

        return ShapedPackingResult2D(
            converged=False,
            iterations=int(max_iterations),
            max_penetration=max_pen,
            max_boundary_violation=max_bnd,
            area_fraction=area_fraction,
            min_clearance=min_clear,
            overlapping_pairs=overlap_pairs,
            passed=False,
        )


def verify_shaped_packing_2d(
    fibers: Sequence[ShapedFiber2D],
    boundaries: Sequence[LinearBoundary],
    *,
    min_gap: float = 0.0,
    n_pts: int = 96,
    tol: Optional[float] = None,
) -> ShapedVerificationReport2D:
    """Independently verify zero contour overlap, zero edge crossings, and clearance across periodic images."""
    fiber_list = list(fibers)
    n = len(fiber_list)
    rve_area = _compute_rve_area(boundaries)
    area_fraction = sum(f.section.area for f in fiber_list) / rve_area if rve_area > 0.0 else 0.0

    if n == 0:
        return ShapedVerificationReport2D(
            passed=True,
            num_fibers=0,
            area_fraction=0.0,
            min_clearance=math.inf,
            max_penetration=0.0,
            max_boundary_violation=0.0,
            overlapping_pairs=0,
            edge_crossing_pairs=0,
        )

    avg_r = float(np.mean([f.bounding_radius for f in fiber_list]))
    check_tol = float(tol) if tol is not None else max(1e-5 * avg_r, 1e-11)
    shifts = _extract_periodic_shifts(boundaries, max_ring=1)

    polys = [f.world_outer_polygon(n_pts) for f in fiber_list]
    aabb_mins = [p.min(axis=0) for p in polys]
    aabb_maxs = [p.max(axis=0) for p in polys]

    min_clear = math.inf
    max_pen = 0.0
    max_bnd = 0.0
    overlap_pairs = 0
    crossing_pairs = 0
    gap = float(min_gap)

    for i in range(n):
        pi = polys[i]
        ci = fiber_list[i].center
        ri = fiber_list[i].bounding_radius
        for j in range(i, n):
            pj_base = polys[j]
            rj = fiber_list[j].bounding_radius
            for sh in shifts:
                is_zero = float(np.linalg.norm(sh)) <= 1e-15
                if i == j and is_zero:
                    continue
                if i == j and (sh[0] < -1e-15 or (abs(sh[0]) <= 1e-15 and sh[1] < -1e-15)):
                    continue

                cj = fiber_list[j].center + sh
                c_dist = float(np.linalg.norm(ci - cj))
                # Quick bound for clearance
                lower_clear = c_dist - ri - rj
                if lower_clear > max(gap + check_tol, min_clear):
                    continue

                pj = pj_base if is_zero else (pj_base + sh[np.newaxis, :])
                in_b = _point_in_polygon_batch(pi, pj)
                in_a = _point_in_polygon_batch(pj, pi)
                d_a, _, _ = _closest_points_to_polygon_edges(pi, pj)
                d_b, _, _ = _closest_points_to_polygon_edges(pj, pi)
                sd_a = np.where(in_b, -d_a, d_a)
                sd_b = np.where(in_a, -d_b, d_b)
                pair_sd = min(float(np.min(sd_a)), float(np.min(sd_b)))

                has_cross, _ = _detect_edge_crossings(pi, pj, tol=1e-11)
                if has_cross:
                    crossing_pairs += 1
                    pair_sd = min(pair_sd, -1e-9 * avg_r)

                if pair_sd < min_clear:
                    min_clear = pair_sd

                pen = gap - pair_sd
                if pen > check_tol or np.any(in_b) or np.any(in_a) or has_cross:
                    overlap_pairs += 1
                    if pen > max_pen:
                        max_pen = max(pen, 0.0)

    # Check non-periodic boundaries
    wall_gap = 0.5 * gap
    for b in boundaries:
        if b.type == BoundaryType.PERIODIC:
            continue
        inward_n = np.asarray(b.get_move_vector(), dtype=np.float64)
        p0_b = np.asarray(b.points[0], dtype=np.float64)
        for i in range(n):
            sds = (polys[i] - p0_b[np.newaxis, :]) @ inward_n
            min_sd_b = float(np.min(sds))
            if min_sd_b < wall_gap - check_tol:
                max_bnd = max(max_bnd, wall_gap - min_sd_b)

    passed = (
        overlap_pairs == 0
        and crossing_pairs == 0
        and max_pen <= check_tol
        and max_bnd <= check_tol
        and min_clear >= gap - check_tol
    )
    return ShapedVerificationReport2D(
        passed=passed,
        num_fibers=n,
        area_fraction=area_fraction,
        min_clearance=min_clear,
        max_penetration=max_pen,
        max_boundary_violation=max_bnd,
        overlapping_pairs=overlap_pairs,
        edge_crossing_pairs=crossing_pairs,
    )


# ----------------------------------------------------------------------
# High-Level Facade: ShapedFiberRVE2D
# ----------------------------------------------------------------------


class ShapedFiberRVE2D:
    """High-level 2D RVE facade for non-circular shaped fibers."""

    def __init__(self) -> None:
        self.fibers: List[ShapedFiber2D] = []
        self.boundaries: List[LinearBoundary] = []
        self.rve_dims: List[float] = []
        self.area_fraction: float = 0.0
        self.packing_result: Optional[ShapedPackingResult2D] = None

    @staticmethod
    def _resolve_boundary_types(
        boundary_type: Union[BoundaryType, Sequence[BoundaryType]], num_edges: int
    ) -> List[BoundaryType]:
        if isinstance(boundary_type, BoundaryType):
            return [boundary_type for _ in range(num_edges)]
        btypes = list(boundary_type)
        if len(btypes) != num_edges:
            raise ValueError(f"Expected {num_edges} boundary types, got {len(btypes)}.")
        return btypes

    def _build_boundaries(
        self, points: Sequence[np.ndarray], boundary_types: Sequence[BoundaryType]
    ) -> None:
        n = len(points)
        boundaries: List[LinearBoundary] = []
        for i in range(n):
            p0 = np.asarray(points[i], dtype=np.float64)
            p1 = np.asarray(points[(i + 1) % n], dtype=np.float64)
            b = LinearBoundary([p0, p1], [i, (i + 1) % n], boundary_types[i])
            b.index = i
            boundaries.append(b)
        for i in range(n):
            if boundaries[i].type != BoundaryType.PERIODIC:
                continue
            for j in range(i + 1, n):
                if boundaries[j].type == BoundaryType.PERIODIC and boundaries[i].is_pair(
                    boundaries[j]
                ):
                    boundaries[i].pair = boundaries[j]
                    boundaries[j].pair = boundaries[i]
        self.boundaries = boundaries

    @staticmethod
    def _resolve_sections(
        num_fibers: Optional[int],
        section: Optional[CrossSection2D],
        sections: Optional[Sequence[CrossSection2D]],
    ) -> List[CrossSection2D]:
        if sections is not None:
            sec_list = list(sections)
            if not sec_list:
                raise ValueError("sections cannot be empty.")
            if not all(isinstance(s, CrossSection2D) for s in sec_list):
                raise ValueError("All elements of sections must be CrossSection2D instances.")
            return sec_list
        if section is None or num_fibers is None:
            raise ValueError("Provide either (num_fibers, section) or sections.")
        if not isinstance(section, CrossSection2D):
            raise ValueError("section must be a CrossSection2D instance.")
        if int(num_fibers) < 1:
            raise ValueError("num_fibers must be >= 1.")
        return [section for _ in range(int(num_fibers))]

    def _sample_initial_poses(
        self,
        sec_list: Sequence[CrossSection2D],
        *,
        seed: Optional[int] = None,
    ) -> List[ShapedFiber2D]:
        rng = np.random.default_rng(seed)
        verts = _boundary_polygon_vertices(self.boundaries)
        lo = verts.min(axis=0)
        hi = verts.max(axis=0)

        fibers: List[ShapedFiber2D] = []
        n = len(sec_list)
        # Stratified jittered grid inside bounding box filtered by RVE polygon for good initial spread
        grid_side = max(1, int(math.ceil(math.sqrt(n * 1.4))))
        candidates: List[np.ndarray] = []
        xs = np.linspace(lo[0], hi[0], grid_side + 2)[1:-1]
        ys = np.linspace(lo[1], hi[1], grid_side + 2)[1:-1]
        dx_cell = (hi[0] - lo[0]) / float(grid_side + 1)
        dy_cell = (hi[1] - lo[1]) / float(grid_side + 1)
        for gx in xs:
            for gy in ys:
                pt = np.array(
                    [
                        gx + rng.uniform(-0.35 * dx_cell, 0.35 * dx_cell),
                        gy + rng.uniform(-0.35 * dy_cell, 0.35 * dy_cell),
                    ],
                    dtype=np.float64,
                )
                if bool(_point_in_polygon_batch(pt[np.newaxis, :], verts)[0]):
                    candidates.append(pt)
        rng.shuffle(candidates)

        for idx, sec in enumerate(sec_list):
            if idx < len(candidates):
                pos = candidates[idx]
            else:
                pos = np.mean(verts, axis=0)
                for _ in range(200):
                    cand = rng.uniform(lo, hi)
                    if bool(_point_in_polygon_batch(cand[np.newaxis, :], verts)[0]):
                        pos = cand
                        break
            angle = float(rng.uniform(0.0, 2.0 * math.pi))
            fibers.append(ShapedFiber2D(index=idx, center=pos, angle=angle, section=sec))
        return fibers

    def initialize_rectangle_rve(
        self,
        num_fibers: Optional[int] = None,
        section: Optional[CrossSection2D] = None,
        *,
        sections: Optional[Sequence[CrossSection2D]] = None,
        vf: float = 0.45,
        rve_aspect_ratio: float = 1.0,
        fixed_height: Optional[float] = None,
        boundary_type: Union[BoundaryType, Sequence[BoundaryType]] = BoundaryType.PERIODIC,
        seed: Optional[int] = None,
    ) -> List[float]:
        """Initialize a rectangular 2D RVE sized to achieve target solid fiber area fraction ``vf``."""
        if not (0.0 < float(vf) < 1.0):
            raise ValueError(f"vf must lie strictly in (0, 1), got {vf!r}.")
        sec_list = self._resolve_sections(num_fibers, section, sections)
        total_area = sum(s.area for s in sec_list)
        rve_area = total_area / float(vf)

        if fixed_height is None:
            if float(rve_aspect_ratio) <= 0.0:
                raise ValueError("rve_aspect_ratio must be > 0.")
            h = math.sqrt(rve_area / float(rve_aspect_ratio))
        else:
            if float(fixed_height) <= 0.0:
                raise ValueError("fixed_height must be > 0.")
            h = float(fixed_height)
        w = rve_area / h
        self.rve_dims = [w, h]

        pts = [
            np.array([0.0, 0.0]),
            np.array([w, 0.0]),
            np.array([w, h]),
            np.array([0.0, h]),
        ]
        btypes = self._resolve_boundary_types(boundary_type, 4)
        self._build_boundaries(pts, btypes)
        self.fibers = self._sample_initial_poses(sec_list, seed=seed)
        self.area_fraction = total_area / (w * h)
        self.packing_result = None
        return self.rve_dims

    def initialize_hexagonal_rve(
        self,
        num_fibers: Optional[int] = None,
        section: Optional[CrossSection2D] = None,
        *,
        sections: Optional[Sequence[CrossSection2D]] = None,
        vf: float = 0.45,
        boundary_type: Union[BoundaryType, Sequence[BoundaryType]] = BoundaryType.PERIODIC,
        seed: Optional[int] = None,
    ) -> List[float]:
        """Initialize a regular hexagonal 2D RVE sized for target solid fiber area fraction ``vf``."""
        if not (0.0 < float(vf) < 1.0):
            raise ValueError(f"vf must lie strictly in (0, 1), got {vf!r}.")
        sec_list = self._resolve_sections(num_fibers, section, sections)
        total_area = sum(s.area for s in sec_list)
        rve_area = total_area / float(vf)

        s = math.sqrt(2.0 * rve_area / (3.0 * math.sqrt(3.0)))
        self.rve_dims = [s]
        h_val = s * math.sqrt(3.0) / 2.0
        pts = [
            np.array([s, 0.0]),
            np.array([0.5 * s, h_val]),
            np.array([-0.5 * s, h_val]),
            np.array([-s, 0.0]),
            np.array([-0.5 * s, -h_val]),
            np.array([0.5 * s, -h_val]),
        ]
        btypes = self._resolve_boundary_types(boundary_type, 6)
        self._build_boundaries(pts, btypes)
        self.fibers = self._sample_initial_poses(sec_list, seed=seed)
        self.area_fraction = total_area / rve_area
        self.packing_result = None
        return self.rve_dims

    def solve(
        self,
        *,
        min_gap: float = 0.0,
        max_iterations: int = 1200,
        n_contour_pts: int = 48,
        eta_trans: float = 0.65,
        eta_rot: float = 0.45,
        theta_max: float = 0.25,
        seed: Optional[int] = None,
    ) -> ShapedPackingResult2D:
        """Run ``(x, y, theta)`` relaxation with ``SO(2)`` torque response."""
        solver = ShapedFiberPackingSolver2D(
            eta_trans=eta_trans,
            eta_rot=eta_rot,
            theta_max=theta_max,
            n_contour_pts=n_contour_pts,
        )
        res = solver.solve(
            self.fibers,
            self.boundaries,
            min_gap=min_gap,
            max_iterations=max_iterations,
            seed=seed,
        )
        self.packing_result = res
        self.area_fraction = res.area_fraction
        return res

    def verify(
        self,
        *,
        min_gap: float = 0.0,
        n_pts: int = 96,
        tol: Optional[float] = None,
    ) -> ShapedVerificationReport2D:
        """Independently verify packing non-overlap and boundary compliance."""
        return verify_shaped_packing_2d(
            self.fibers,
            self.boundaries,
            min_gap=min_gap,
            n_pts=n_pts,
            tol=tol,
        )

    def create_mesh(
        self,
        mesh_name: str = "ShapedFiberRVE2D",
        *,
        mesh_size_factor: Optional[float] = None,
        check_periodicity: bool = True,
        hollow_lumen_mode: str = "void",
        visualize_gui: bool = False,
        verbose: bool = False,
    ):
        """Generate a conforming periodic 2D triangular mesh via :class:`ShapedFiberMesher2D`."""
        from fiber_matrix.meshing.shaped_mesher_2d import ShapedFiberMesher2D

        mesher = ShapedFiberMesher2D(mesh_name=mesh_name)
        return mesher.create_mesh(
            self.fibers,
            self.boundaries,
            mesh_size_factor=mesh_size_factor,
            check_periodicity=check_periodicity,
            hollow_lumen_mode=hollow_lumen_mode,
            visualize_gui=visualize_gui,
            verbose=verbose,
        )
