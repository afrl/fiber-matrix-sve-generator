"""Generation and periodic placement of 2D microstructural defects.

Implements:
- :func:`insert_pores_2d`: generates irregular closed 2D Fourier/NURBS pores
  (:class:`Pore2D`) calibrated to a target ``void_vf``, resolving periodic
  pore–fiber, optional pore–pore, and ``FINITE``/``SYMMETRIC`` wall collisions.
- :func:`generate_matrix_microcracks_2d`: generates pre-existing open 1D matrix
  microcracks (:class:`MatrixMicrocrack2D`) strictly inside the matrix phase
  clearing fibers, pores, RVE boundaries, and other cracks.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

from fiber_matrix.generation.shaped_packing_2d import (
    _boundary_polygon_vertices,
    _closest_points_to_polygon_edges,
    _closest_points_to_segment,
    _compute_polygon_pair_contact,
    _compute_required_max_ring,
    _compute_rve_area,
    _extract_periodic_shifts,
    _is_convex_ccw_polygon,
    _resolve_min_gap_and_distance,
    _segment_crosses_or_inside_polygon,
    _triangulate_ccw_polygon_2d,
    _wrap_point_in_boundaries,
)
from fiber_matrix.models.boundary import BoundaryType, LinearBoundary
from fiber_matrix.models.coating import CoatingSpec
from fiber_matrix.models.cross_section import (
    CrossSection2D,
    _min_distance_point_to_polygon,
    _point_in_polygon_batch,
    _segments_properly_intersect,
)
from fiber_matrix.models.defects_2d import MatrixMicrocrack2D, Pore2D
from fiber_matrix.models.fiber import Fiber


@dataclass(frozen=True)
class Pore2DInsertionResult:
    """Summary returned by :func:`insert_pores_2d`."""

    pores: Tuple[Pore2D, ...]
    target_void_vf: float
    realized_void_vf: float
    total_pore_area: float
    rve_area: float
    iterations: int
    converged: bool
    max_fiber_overlap: float
    max_pore_overlap: float
    max_boundary_violation: float


# ---------------------------------------------------------------------------
# Internal 2D Geometric Helpers
# ---------------------------------------------------------------------------


def _sample_points_in_polygon(
    poly: np.ndarray, n_samples: int, rng: np.random.Generator
) -> np.ndarray:
    """Exact uniform sampling of ``n_samples`` 2D points inside simple polygon ``poly``."""
    n = int(n_samples)
    if n <= 0:
        return np.empty((0, 2), dtype=np.float64)
    tris, areas = _triangulate_ccw_polygon_2d(poly)
    total = float(np.sum(areas))
    if total <= 1e-30 or len(tris) == 0:
        return np.tile(np.mean(poly, axis=0), (n, 1))
    probs = areas / total
    choices = rng.choice(len(tris), size=n, p=probs)
    tv = poly[tris[choices]]
    sr1 = np.sqrt(rng.random(n))
    r2 = rng.random(n)
    return (
        (1.0 - sr1)[:, np.newaxis] * tv[:, 0, :]
        + (sr1 * (1.0 - r2))[:, np.newaxis] * tv[:, 1, :]
        + (sr1 * r2)[:, np.newaxis] * tv[:, 2, :]
    )


def _closest_point_on_polygon_boundary(
    point: np.ndarray, polygon: np.ndarray
) -> Tuple[float, np.ndarray]:
    """Return ``(min_dist, closest_point)`` from 2D ``point`` to closed ``polygon`` edges."""
    a = polygon
    b = np.roll(polygon, -1, axis=0)
    ab = b - a
    ab2 = np.sum(ab * ab, axis=1)
    ap = point[np.newaxis, :] - a
    t = np.where(ab2 > 1e-30, np.sum(ap * ab, axis=1) / np.maximum(ab2, 1e-30), 0.0)
    t = np.clip(t, 0.0, 1.0)
    proj = a + t[:, np.newaxis] * ab
    diff = point[np.newaxis, :] - proj
    dists = np.linalg.norm(diff, axis=1)
    idx = int(np.argmin(dists))
    return float(dists[idx]), proj[idx]


def _detect_pore_circle_contact(
    pore_poly: np.ndarray,
    pore_center: np.ndarray,
    circle_center: np.ndarray,
    circle_radius: float,
    min_gap: float,
) -> Tuple[bool, float, np.ndarray, np.ndarray]:
    """Exact contact between a (possibly non-convex) closed polygon and a circle.

    Returns ``(in_contact, penetration, contact_point, normal_from_circle_to_pore)``.
    """
    eff_r = circle_radius + min_gap

    # 1. Check if circle center is inside the pore polygon
    c_in_pore = bool(_point_in_polygon_batch(circle_center[np.newaxis, :], pore_poly)[0])
    dist_c_to_edge, closest_on_poly = _closest_point_on_polygon_boundary(
        circle_center, pore_poly
    )

    if c_in_pore:
        pen = dist_c_to_edge + eff_r
        sep = pore_center - circle_center
        sn = float(np.linalg.norm(sep))
        if sn > 1e-12:
            normal = sep / sn
        else:
            v = closest_on_poly - circle_center
            vn = float(np.linalg.norm(v))
            normal = v / vn if vn > 1e-12 else np.array([1.0, 0.0], dtype=np.float64)
        return True, float(pen), closest_on_poly, normal

    # 2. Check vertices of pore inside circle or closest edge point within eff_r
    vert_diffs = pore_poly - circle_center[np.newaxis, :]
    vert_dists = np.linalg.norm(vert_diffs, axis=1)
    min_v_idx = int(np.argmin(vert_dists))
    min_v_dist = float(vert_dists[min_v_idx])

    if dist_c_to_edge <= min_v_dist:
        d_min = dist_c_to_edge
        p_contact = closest_on_poly
    else:
        d_min = min_v_dist
        p_contact = pore_poly[min_v_idx]

    if d_min < eff_r:
        pen = eff_r - d_min
        vec = p_contact - circle_center
        vn = float(np.linalg.norm(vec))
        if vn > 1e-12:
            normal = vec / vn
        else:
            sep = pore_center - circle_center
            sn = float(np.linalg.norm(sep))
            normal = sep / sn if sn > 1e-12 else np.array([1.0, 0.0], dtype=np.float64)
        return True, float(pen), p_contact, normal

    return False, 0.0, np.zeros(2, dtype=np.float64), np.zeros(2, dtype=np.float64)


def _detect_polygon_pair_contact(
    poly_a: np.ndarray,
    center_a: np.ndarray,
    poly_b: np.ndarray,
    center_b: np.ndarray,
    min_gap: float,
) -> Tuple[bool, float, np.ndarray, np.ndarray]:
    """Exact contact between two (possibly non-convex) closed 2D polygons.

    Returns ``(in_contact, penetration, contact_point, normal_from_b_to_a)``.
    """
    sep = center_a - center_b
    sep_norm = float(np.linalg.norm(sep))
    fallback_n = (
        sep / sep_norm if sep_norm > 1e-12 else np.array([1.0, 0.0], dtype=np.float64)
    )

    # 1. Vertices of A inside B or B inside A
    a_in_b = _point_in_polygon_batch(poly_a, poly_b)
    b_in_a = _point_in_polygon_batch(poly_b, poly_a)

    best_pen = 0.0
    best_pt = 0.5 * (center_a + center_b)
    best_n = fallback_n
    found = False

    if np.any(a_in_b):
        for p in poly_a[a_in_b]:
            d_edge, q = _closest_point_on_polygon_boundary(p, poly_b)
            pen = d_edge + min_gap
            if pen > best_pen:
                best_pen = pen
                best_pt = p
                v = q - p
                vn = float(np.linalg.norm(v))
                n_cand = v / vn if vn > 1e-12 else fallback_n
                if float(np.dot(n_cand, fallback_n)) < 0.0:
                    n_cand = -n_cand
                best_n = n_cand
                found = True

    if np.any(b_in_a):
        for p in poly_b[b_in_a]:
            d_edge, q = _closest_point_on_polygon_boundary(p, poly_a)
            pen = d_edge + min_gap
            if pen > best_pen:
                best_pen = pen
                best_pt = p
                v = p - q
                vn = float(np.linalg.norm(v))
                n_cand = v / vn if vn > 1e-12 else fallback_n
                if float(np.dot(n_cand, fallback_n)) < 0.0:
                    n_cand = -n_cand
                best_n = n_cand
                found = True

    if found:
        return True, float(best_pen), best_pt, best_n

    # 2. Check edge crossings or proximity gap < min_gap
    min_d = math.inf
    closest_a = poly_a[0]
    closest_b = poly_b[0]

    for p in poly_a:
        d, q = _closest_point_on_polygon_boundary(p, poly_b)
        if d < min_d:
            min_d = d
            closest_a = p
            closest_b = q

    for p in poly_b:
        d, q = _closest_point_on_polygon_boundary(p, poly_a)
        if d < min_d:
            min_d = d
            closest_a = q
            closest_b = p

    if min_d < min_gap:
        pen = min_gap - min_d
        v = closest_a - closest_b
        vn = float(np.linalg.norm(v))
        n_cand = v / vn if vn > 1e-12 else fallback_n
        return True, float(pen), 0.5 * (closest_a + closest_b), n_cand

    return False, 0.0, np.zeros(2, dtype=np.float64), np.zeros(2, dtype=np.float64)


def _point_to_segment_distance_2d(
    p: np.ndarray, a: np.ndarray, b: np.ndarray
) -> float:
    ab = b - a
    ab2 = float(np.dot(ab, ab))
    if ab2 <= 1e-30:
        return float(np.linalg.norm(p - a))
    t = float(np.clip(np.dot(p - a, ab) / ab2, 0.0, 1.0))
    proj = a + t * ab
    return float(np.linalg.norm(p - proj))


def _segment_to_segment_distance_2d(
    a1: np.ndarray, b1: np.ndarray, a2: np.ndarray, b2: np.ndarray
) -> float:
    r = b1 - a1
    s = b2 - a2
    area_sc = float(np.linalg.norm(r)) * float(np.linalg.norm(s))
    if area_sc > 0.0:
        denom = float(r[0] * s[1] - r[1] * s[0])
        if abs(denom) > 1e-12 * area_sc:
            qp = a2 - a1
            t = float(qp[0] * s[1] - qp[1] * s[0]) / denom
            u = float(qp[0] * r[1] - qp[1] * r[0]) / denom
            if (-1e-12 <= t <= 1.0 + 1e-12) and (-1e-12 <= u <= 1.0 + 1e-12):
                return 0.0
    return min(
        _point_to_segment_distance_2d(a1, a2, b2),
        _point_to_segment_distance_2d(b1, a2, b2),
        _point_to_segment_distance_2d(a2, a1, b1),
        _point_to_segment_distance_2d(b2, a1, b1),
    )


def _segment_to_polygon_distance_2d(
    a: np.ndarray, b: np.ndarray, polygon: np.ndarray
) -> float:
    """Return 0.0 if segment ``[a, b]`` intersects or lies inside ``polygon``, else min edge distance."""
    # Check endpoint or midpoint containment
    mid = 0.5 * (a + b)
    if np.any(_point_in_polygon_batch(np.vstack([a, b, mid]), polygon)):
        return 0.0
    n = polygon.shape[0]
    min_d = math.inf
    for i in range(n):
        p0 = polygon[i]
        p1 = polygon[(i + 1) % n]
        d = _segment_to_segment_distance_2d(a, b, p0, p1)
        if d < min_d:
            min_d = d
            if min_d <= 0.0:
                return 0.0
    return float(min_d)


def _generate_irregular_pore_contour(
    target_area: float,
    roughness: float,
    aspect_ratio: float,
    rng: np.random.Generator,
    n_ctrl: int = 32,
) -> CrossSection2D:
    """Build a smooth, non-self-intersecting irregular Fourier/NURBS pore of exact ``target_area``."""
    ar = max(1.0, float(aspect_ratio))
    # Cap elongation so Fourier representation stays smoothly star-shaped
    elong_amp = min(0.32, (ar - 1.0) / (ar + 1.0))
    rough = float(np.clip(roughness, 0.0, 0.45))

    a0 = 1.0
    # Harmonics k = 1..5 (k=1 kept 0 so centroid stays near origin)
    cos_c = np.zeros(5, dtype=np.float64)
    sin_c = np.zeros(5, dtype=np.float64)

    # k = 2 controls primary aspect ratio (aligned along local x before random pore rotation)
    cos_c[1] = elong_amp * float(rng.uniform(0.75, 1.15))
    sin_c[1] = elong_amp * float(rng.uniform(-0.20, 0.20))

    # k = 3, 4, 5 add smooth organic irregularity controlled by roughness
    if rough > 0.0:
        for k_idx, decay in ((2, 0.60), (3, 0.32), (4, 0.16)):
            amp = rough * decay * float(rng.uniform(0.4, 1.0))
            phase = float(rng.uniform(0.0, 2.0 * math.pi))
            cos_c[k_idx] = amp * math.cos(phase)
            sin_c[k_idx] = amp * math.sin(phase)

    # Ensure strictly positive minimum radius >= 0.35 * a0 everywhere
    phi = np.linspace(0.0, 2.0 * math.pi, 360, endpoint=False)
    ks = np.arange(1, 6, dtype=np.float64)
    ang = phi[:, np.newaxis] * ks[np.newaxis, :]
    perturb = np.cos(ang) @ cos_c + np.sin(ang) @ sin_c
    min_r = float(np.min(a0 + perturb))
    if min_r < 0.35 * a0:
        shrink = (0.65 * a0) / max(a0 - min_r, 1e-12)
        cos_c *= shrink
        sin_c *= shrink

    sec = CrossSection2D.from_fourier(
        a0=a0,
        cos_coeffs=cos_c.tolist(),
        sin_coeffs=sin_c.tolist(),
        n_ctrl=n_ctrl,
    )
    scale = math.sqrt(float(target_area) / sec.area)
    return sec.scaled(scale)


def _estimate_union_pore_vf_2d(
    pores: Sequence[Pore2D],
    boundaries: Sequence[LinearBoundary],
    rve_poly: np.ndarray,
    shifts: Sequence[np.ndarray],
    n_grid: int = 120,
) -> float:
    """Estimate periodic union area fraction of possibly overlapping 2D pores on a uniform grid."""
    if not pores:
        return 0.0
    pmin = rve_poly.min(axis=0)
    pmax = rve_poly.max(axis=0)
    xs = np.linspace(pmin[0], pmax[0], n_grid, endpoint=False) + 0.5 * (pmax[0] - pmin[0]) / n_grid
    ys = np.linspace(pmin[1], pmax[1], n_grid, endpoint=False) + 0.5 * (pmax[1] - pmin[1]) / n_grid
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    pts = np.column_stack((gx.ravel(), gy.ravel()))
    in_rve = _point_in_polygon_batch(pts, rve_poly)
    rve_pts = pts[in_rve]
    if len(rve_pts) == 0:
        return 0.0

    hit = np.zeros(len(rve_pts), dtype=bool)
    for pore in pores:
        wc = _wrap_point_in_boundaries(pore.center, boundaries)
        br = pore.bounding_radius * 1.05
        for sh in shifts:
            c_img = wc + sh
            if (
                c_img[0] < pmin[0] - br
                or c_img[0] > pmax[0] + br
                or c_img[1] < pmin[1] - br
                or c_img[1] > pmax[1] + br
            ):
                continue
            cand_mask = (~hit) & (
                np.sum((rve_pts - c_img[np.newaxis, :]) ** 2, axis=1) <= br * br
            )
            if not np.any(cand_mask):
                continue
            poly = pore.world_polygon(n_pts=48, shift=(wc - pore.center) + sh)
            hit[cand_mask] |= _point_in_polygon_batch(rve_pts[cand_mask], poly)
    return float(np.mean(hit))


# ---------------------------------------------------------------------------
# Public Defect Generators
# ---------------------------------------------------------------------------


def insert_pores_2d(
    boundaries: Sequence[LinearBoundary],
    fibers: Sequence[Any] = (),
    num_pores: int = 1,
    void_vf: float = 0.05,
    *,
    roughness: float = 0.22,
    aspect_ratio: float = 1.3,
    shape_descriptors: Optional[Sequence[Any]] = None,
    allow_pore_overlap: bool = False,
    avoid_fibers: bool = True,
    min_spacing: float = 0.0,
    min_distance: Optional[float] = None,
    wall_clearance: Optional[float] = None,
    coating: Optional[CoatingSpec] = None,
    iterations_max: int = 500,
    seed: Optional[int] = None,
) -> Pore2DInsertionResult:
    """Insert irregular 2D pores inside an RVE calibrated to ``void_vf``.

    Parameters
    ----------
    boundaries : Sequence[LinearBoundary]
        Closed chain of 2D RVE boundaries.
    fibers : Sequence[Any], optional
        Existing 2D inclusions inside the RVE (supports circular :class:`Fiber`
        as well as :class:`ShapedFiber2D` / :class:`IrregularParticle2D`).
    num_pores : int
        Number of irregular pores to insert (``>= 1``).
    void_vf : float, optional
        Target 2D pore area fraction in ``(0, 1)``. Default ``0.05``.
    roughness : float, optional
        Contour irregularity parameter in ``[0, 0.45]``. Default ``0.22``.
    aspect_ratio : float, optional
        Approximate major/minor axis aspect ratio (``> 0``). Default ``1.3``.
    shape_descriptors : Optional[Sequence[VoidShapeDescriptor2D]], optional
        Optional per-pore 2D shape descriptors; when provided, generates contours
        via :func:`generate_irregular_void_2d` scaled to achieve ``void_vf``.
    allow_pore_overlap : bool, optional
        If ``False`` (default), resolves pore–pore collisions across periodic
        images so pores stay disjoint.
    avoid_fibers : bool, optional
        If ``True`` (default), resolves pore–inclusion collisions across periodic
        images so pores sit strictly inside the matrix.
    min_spacing : float, optional
        Minimum clearance gap enforced around pores. Default ``0.0``.
    min_distance : Optional[float], optional
        Optional override/alias for ``min_spacing`` (``>= 0.0``).
    wall_clearance : Optional[float], optional
        Optional explicit non-periodic wall clearance (``>= 0.0``).
    coating : Optional[CoatingSpec], optional
        Optional fiber coating specification; when provided with
        ``avoid_fibers=True``, pores clear the outer coating envelope.
    iterations_max : int, optional
        Maximum relaxation iterations. Default ``500``.
    seed : Optional[int], optional
        Random seed for reproducibility.

    Returns
    -------
    Pore2DInsertionResult
    """
    if not boundaries:
        raise ValueError("boundaries must be non-empty.")
    if (
        isinstance(num_pores, bool)
        or not isinstance(num_pores, (int, np.integer))
        or int(num_pores) < 1
    ):
        raise ValueError(f"num_pores must be an integer >= 1, got {num_pores!r}.")
    n_pores = int(num_pores)
    vf_target = float(void_vf)
    if isinstance(void_vf, bool) or not math.isfinite(vf_target) or not (0.0 < vf_target < 1.0):
        raise ValueError(f"void_vf must be finite in (0, 1), got {void_vf!r}.")
    if shape_descriptors is None:
        if isinstance(roughness, bool) or not math.isfinite(float(roughness)) or float(roughness) < 0.0:
            raise ValueError(f"roughness must be finite and >= 0, got {roughness!r}.")
        if isinstance(aspect_ratio, bool) or not math.isfinite(float(aspect_ratio)) or float(aspect_ratio) <= 0.0:
            raise ValueError(f"aspect_ratio must be finite and > 0, got {aspect_ratio!r}.")
    gap = _resolve_min_gap_and_distance(min_gap=min_spacing, min_distance=min_distance)
    if wall_clearance is not None:
        if (
            isinstance(wall_clearance, (bool, np.bool_))
            or not math.isfinite(float(wall_clearance))
            or float(wall_clearance) < 0.0
        ):
            raise ValueError(
                f"wall_clearance must be finite and >= 0, got {wall_clearance!r}."
            )
    if coating is not None and not isinstance(coating, CoatingSpec):
        raise ValueError(
            f"coating must be a CoatingSpec or None, got {type(coating).__name__}."
        )

    from fiber_matrix.models.irregular_2d import (
        IrregularVoid2D,
        ParticleShapeDescriptor2D,
        generate_irregular_void_2d,
    )

    rng = np.random.default_rng(seed)
    rve_poly = _boundary_polygon_vertices(boundaries)
    rve_is_convex = _is_convex_ccw_polygon(rve_poly)
    has_periodic = any(
        b.type == BoundaryType.PERIODIC and b.pair is not None for b in boundaries
    )
    rve_area = _compute_rve_area(boundaries)
    n_poly_pts = 56

    extra_fiber_r = coating.max_outer_extent_increase if coating is not None else 0.0

    # Partition inclusions into exact circles and shaped/irregular polygons
    circ_centers: List[np.ndarray] = []
    circ_radii: List[float] = []
    # (wrapped_center, base_world_poly, bounding_r, sagitta)
    shaped_inclusions: List[Tuple[np.ndarray, np.ndarray, float, float]] = []

    for f in fibers:
        wc = _wrap_point_in_boundaries(np.asarray(f.center, dtype=np.float64), boundaries)
        if hasattr(f, "world_outer_polygon") and hasattr(f, "section"):
            bshift = wc - np.asarray(f.center, dtype=np.float64)
            f_poly = f.world_outer_polygon(n_pts=n_poly_pts, shift=bshift)
            f_br = float(f.bounding_radius) + extra_fiber_r
            f_sag = 0.0
            if not f.section.is_polygonal:
                tv = np.linspace(0.0, 1.0, n_poly_pts, endpoint=False, dtype=np.float64)
                tm = tv + 0.5 / float(n_poly_pts)
                pv = f.section.evaluate(tv)
                pm_ex = f.section.evaluate(tm)
                pm_ch = 0.5 * (pv + np.roll(pv, -1, axis=0))
                f_sag = float(np.max(np.linalg.norm(pm_ex - pm_ch, axis=1)))
            shaped_inclusions.append((wc, f_poly, f_br, f_sag + extra_fiber_r))
        elif hasattr(f, "radius"):
            circ_centers.append(wc)
            circ_radii.append(float(f.radius) + extra_fiber_r)
        else:
            raise ValueError(
                f"Unsupported inclusion type {type(f).__name__} in insert_pores_2d; "
                "expected Fiber or ShapedFiber2D / IrregularParticle2D."
            )

    # Construct pore contours calibrated to vf_target * rve_area
    total_target_area = vf_target * rve_area
    desc_list: Optional[List[ParticleShapeDescriptor2D]] = None
    if shape_descriptors is not None:
        desc_seq = list(shape_descriptors)
        if len(desc_seq) != n_pores:
            raise ValueError(
                f"shape_descriptors length ({len(desc_seq)}) must equal num_pores ({n_pores})."
            )
        resolved_descs: List[ParticleShapeDescriptor2D] = []
        for idx, d in enumerate(desc_seq):
            if not isinstance(d, ParticleShapeDescriptor2D):
                raise ValueError(
                    "All shape_descriptors must be VoidShapeDescriptor2D or "
                    f"ParticleShapeDescriptor2D instances, got {type(d).__name__}."
                )
            if d.seed is None:
                sub_seed = int(rng.integers(0, 2**24)) * 1024 + idx + 17
                resolved_descs.append(replace(d, seed=sub_seed))
            else:
                resolved_descs.append(d)
        desc_list = resolved_descs
        raw_contours = [generate_irregular_void_2d(d) for d in desc_list]
        raw_sum_area = float(sum(c.area for c in raw_contours))
        area_scale = math.sqrt(total_target_area / max(raw_sum_area, 1e-60))
        contours = [c.scaled(area_scale) for c in raw_contours]
    else:
        if n_pores == 1:
            area_weights = np.array([1.0], dtype=np.float64)
        else:
            raw_w = rng.uniform(0.75, 1.25, size=n_pores)
            area_weights = raw_w / float(np.sum(raw_w))
        pore_areas = total_target_area * area_weights
        eff_ar = float(aspect_ratio) if float(aspect_ratio) >= 1.0 else (1.0 / float(aspect_ratio))
        contours = [
            _generate_irregular_pore_contour(
                target_area=float(pore_areas[i]),
                roughness=roughness,
                aspect_ratio=eff_ar,
                rng=rng,
            )
            for i in range(n_pores)
        ]

    pore_sagittas = np.zeros(n_pores, dtype=np.float64)
    for i, sec in enumerate(contours):
        if not sec.is_polygonal:
            tv = np.linspace(0.0, 1.0, n_poly_pts, endpoint=False, dtype=np.float64)
            tm = tv + 0.5 / float(n_poly_pts)
            pv = sec.evaluate(tv)
            pm_ex = sec.evaluate(tm)
            pm_ch = 0.5 * (pv + np.roll(pv, -1, axis=0))
            pore_sagittas[i] = float(np.max(np.linalg.norm(pm_ex - pm_ch, axis=1)))

    avg_r = float(np.mean([c.bounding_radius for c in contours]))
    max_all_r = max(
        [c.bounding_radius for c in contours]
        + circ_radii
        + [item[2] for item in shaped_inclusions]
    )
    safety_pad = max(2e-4 * avg_r, 2e-3 * gap)
    max_ring = _compute_required_max_ring(boundaries, max_all_r, gap + safety_pad)
    shifts = _extract_periodic_shifts(boundaries, max_ring=max_ring)
    shift_norms = np.array([float(np.linalg.norm(s)) for s in shifts], dtype=np.float64)

    # Greedy clearance-maximizing initial seeding inside RVE polygon (largest pores first)
    expanded_f_centers: List[np.ndarray] = []
    expanded_f_radii: List[float] = []
    if avoid_fibers:
        for fc, fr in zip(circ_centers, circ_radii):
            for sh in shifts:
                expanded_f_centers.append(fc + sh)
                expanded_f_radii.append(fr)
        for sc, _, sbr, _ in shaped_inclusions:
            for sh in shifts:
                expanded_f_centers.append(sc + sh)
                expanded_f_radii.append(sbr)
    exp_f_arr = (
        np.asarray(expanded_f_centers, dtype=np.float64)
        if expanded_f_centers
        else np.empty((0, 2), dtype=np.float64)
    )
    exp_r_arr = np.asarray(expanded_f_radii, dtype=np.float64)

    finite_bounds = [
        b for b in boundaries if b.type in (BoundaryType.FINITE, BoundaryType.SYMMETRIC)
    ]

    pores_by_idx: List[Optional[Pore2D]] = [None] * n_pores
    placed_pores: List[Pore2D] = []
    seed_order = sorted(range(n_pores), key=lambda idx: -contours[idx].area)

    for i in seed_order:
        br = contours[i].bounding_radius
        cands = _sample_points_in_polygon(rve_poly, 128, rng)
        best_pt = cands[0]
        best_score = -math.inf

        for pt in cands:
            score = math.inf
            if avoid_fibers and len(exp_f_arr) > 0:
                dists = np.linalg.norm(exp_f_arr - pt[np.newaxis, :], axis=1) - (
                    exp_r_arr + br + gap
                )
                score = min(score, float(np.min(dists)))
            if not allow_pore_overlap and placed_pores:
                for p_prev in placed_pores:
                    for sh in shifts:
                        d_p = float(np.linalg.norm(pt - (p_prev.center + sh))) - (
                            p_prev.bounding_radius + br + gap
                        )
                        if d_p < score:
                            score = d_p
            if finite_bounds:
                if rve_is_convex:
                    for b in finite_bounds:
                        sd = float(b.get_signed_distance(pt)) - (br + 0.5 * gap)
                        if sd < score:
                            score = sd
                else:
                    for b in finite_bounds:
                        d_b = float(b.get_distance_to_fiber(pt)) - (br + 0.5 * gap)
                        if d_b < score:
                            score = d_b
            if score > best_score:
                best_score = score
                best_pt = pt

        ang0 = float(rng.uniform(0.0, 2.0 * math.pi))
        if desc_list is not None:
            pore_obj: Pore2D = IrregularVoid2D(
                index=i,
                center=_wrap_point_in_boundaries(best_pt, boundaries),
                angle=ang0,
                contour=contours[i],
                descriptor=desc_list[i],
            )
        else:
            pore_obj = IrregularVoid2D(
                index=i,
                center=_wrap_point_in_boundaries(best_pt, boundaries),
                angle=ang0,
                contour=contours[i],
                descriptor=None,
            )
        pores_by_idx[i] = pore_obj
        placed_pores.append(pore_obj)

    pores: List[Pore2D] = [p for p in pores_by_idx if p is not None]

    # Iterative contact relaxation (pore-inclusion, pore-pore, and FINITE/SYMMETRIC walls)
    tol = max(1e-5 * avg_r, 1e-30)
    eta_trans = 0.80
    eta_rot = 0.40
    theta_max = 0.22

    clean_streak = 0
    iters_done = 0
    max_f_ov = 0.0
    max_p_ov = 0.0
    max_b_viol = 0.0
    stagnant = 0
    prev_worst = math.inf

    inertias = []
    for p in pores:
        i1, i2, _ = p.contour.principal_moments()
        inertias.append(max(i1 + i2, 1e-60))

    for it in range(1, max(int(iterations_max), 1) + 1):
        iters_done = it
        max_f_ov = 0.0
        max_p_ov = 0.0
        max_b_viol = 0.0

        dx_acc = np.zeros((n_pores, 2), dtype=np.float64)
        dth_acc = np.zeros(n_pores, dtype=np.float64)
        contact_counts = np.zeros(n_pores, dtype=np.int64)
        polys = [p.world_polygon(n_pts=n_poly_pts) for p in pores]

        # 1a. Pore - circular fiber contacts across periodic shifts
        if avoid_fibers and circ_centers:
            for i in range(n_pores):
                pi = pores[i]
                poly_i = polys[i]
                br_i = pi.bounding_radius
                eff_gap_i = gap + float(pore_sagittas[i]) + safety_pad
                for fc, fr in zip(circ_centers, circ_radii):
                    r_broad = br_i + fr + eff_gap_i + tol
                    for sh in shifts:
                        fc_s = fc + sh
                        if float(np.linalg.norm(pi.center - fc_s)) > r_broad:
                            continue
                        hit, pen, p_c, normal = _detect_pore_circle_contact(
                            poly_i, pi.center, fc_s, fr, eff_gap_i
                        )
                        if hit and pen > tol:
                            if pen > max_f_ov:
                                max_f_ov = pen
                            step = eta_trans * (
                                pen + 0.01 * avg_r * min(1.0, pen / max(avg_r, 1e-12))
                            )
                            dx_acc[i] += step * normal
                            r_arm = p_c - pi.center
                            tau = float(
                                r_arm[0] * (pen * normal[1]) - r_arm[1] * (pen * normal[0])
                            )
                            dth_acc[i] += float(
                                np.clip(
                                    eta_rot * (pi.area * tau) / inertias[i],
                                    -theta_max,
                                    theta_max,
                                )
                            )
                            contact_counts[i] += 1

        # 1b. Pore - shaped/irregular inclusion contacts across periodic shifts
        if avoid_fibers and shaped_inclusions:
            for i in range(n_pores):
                pi = pores[i]
                poly_i = polys[i]
                br_i = pi.bounding_radius
                in_r_i = pi.contour.inscribed_radius
                for sc, s_poly, s_br, s_sag in shaped_inclusions:
                    eff_gap_is = gap + float(pore_sagittas[i]) + s_sag + safety_pad
                    r_broad = br_i + s_br + eff_gap_is + tol
                    for sh in shifts:
                        sc_s = sc + sh
                        c_diff = pi.center - sc_s
                        c_dist = float(np.linalg.norm(c_diff))
                        if c_dist > r_broad:
                            continue
                        s_poly_s = s_poly + sh[np.newaxis, :]
                        violated, pair_pen, _, contacts = _compute_polygon_pair_contact(
                            poly_i, pi.center, s_poly_s, sc_s, eff_gap_is
                        )
                        if not violated or pair_pen <= tol:
                            continue
                        if pair_pen > max_f_ov:
                            max_f_ov = pair_pen
                        weights = np.array([c[2] for c in contacts], dtype=np.float64)
                        w_sum = float(np.sum(weights))
                        if w_sum <= 1e-30:
                            continue
                        weights /= w_sum
                        n_eff = np.zeros(2, dtype=np.float64)
                        tau_i = 0.0
                        for (pc, n_vec, _), wk in zip(contacts, weights):
                            imp = pair_pen * n_vec
                            n_eff += wk * imp
                            rv = pc - pi.center
                            tau_i += wk * float(rv[0] * imp[1] - rv[1] * imp[0])
                        sep_dir = (
                            c_diff / c_dist
                            if c_dist > 1e-12
                            else np.array([1.0, 0.0], dtype=np.float64)
                        )
                        if (
                            bool(_point_in_polygon_batch(pi.center[np.newaxis, :], s_poly_s)[0])
                            or float(np.linalg.norm(n_eff)) < 0.25 * pair_pen
                        ):
                            n_eff = max(pair_pen, in_r_i + eff_gap_is) * sep_dir
                        dx_acc[i] += eta_trans * n_eff
                        dth_acc[i] += float(
                            np.clip(
                                eta_rot * (pi.area * tau_i) / inertias[i],
                                -theta_max,
                                theta_max,
                            )
                        )
                        contact_counts[i] += 1

        # 2. Pore-pore contacts across periodic shifts
        if not allow_pore_overlap:
            for i in range(n_pores):
                pi = pores[i]
                poly_i = polys[i]
                br_i = pi.bounding_radius
                for j in range(i, n_pores):
                    pj = pores[j]
                    br_j = pj.bounding_radius
                    eff_gap_ij = (
                        gap + float(pore_sagittas[i] + pore_sagittas[j]) + safety_pad
                    )
                    r_broad = br_i + br_j + eff_gap_ij + tol
                    for s_idx, sh in enumerate(shifts):
                        if i == j and shift_norms[s_idx] <= 1e-12:
                            continue
                        if i == j and (
                            sh[0] < -1e-15 or (abs(sh[0]) <= 1e-15 and sh[1] < -1e-15)
                        ):
                            continue
                        cj_s = pj.center + sh
                        c_diff = pi.center - cj_s
                        c_dist = float(np.linalg.norm(c_diff))
                        if c_dist > r_broad:
                            continue
                        poly_j_s = polys[j] + sh[np.newaxis, :]
                        violated, pair_pen, _, contacts = _compute_polygon_pair_contact(
                            poly_i, pi.center, poly_j_s, cj_s, eff_gap_ij
                        )
                        if not violated or pair_pen <= tol:
                            continue
                        if pair_pen > max_p_ov:
                            max_p_ov = pair_pen
                        weights = np.array([c[2] for c in contacts], dtype=np.float64)
                        w_sum = float(np.sum(weights))
                        if w_sum <= 1e-30:
                            continue
                        weights /= w_sum
                        n_eff = np.zeros(2, dtype=np.float64)
                        tau_i = 0.0
                        tau_j = 0.0
                        for (pc, n_vec, _), wk in zip(contacts, weights):
                            imp = pair_pen * n_vec
                            n_eff += wk * imp
                            ri_v = pc - pi.center
                            rj_v = pc - cj_s
                            tau_i += wk * float(ri_v[0] * imp[1] - ri_v[1] * imp[0])
                            tau_j += wk * float(rj_v[0] * (-imp[1]) - rj_v[1] * (-imp[0]))
                        if i == j:
                            dth_val = float(
                                np.clip(
                                    eta_rot * (pi.area * tau_i) / inertias[i],
                                    -theta_max,
                                    theta_max,
                                )
                            )
                            if abs(dth_val) < 1e-6:
                                dth_val = 0.15 * theta_max
                            dth_acc[i] += dth_val
                            contact_counts[i] += 1
                        else:
                            sep_dir = (
                                c_diff / c_dist
                                if c_dist > 1e-12
                                else np.array([1.0, 0.0], dtype=np.float64)
                            )
                            in_sum = pi.contour.inscribed_radius + pj.contour.inscribed_radius
                            if c_dist < in_sum and float(np.dot(n_eff, sep_dir)) < 0.25 * pair_pen:
                                n_eff = max(pair_pen, (in_sum + eff_gap_ij) - c_dist) * sep_dir
                            elif float(np.linalg.norm(n_eff)) < 0.2 * pair_pen:
                                n_eff = pair_pen * sep_dir
                            w_i = pj.area / (pi.area + pj.area)
                            w_j = pi.area / (pi.area + pj.area)
                            dx_acc[i] += eta_trans * w_i * n_eff
                            dx_acc[j] -= eta_trans * w_j * n_eff
                            dth_acc[i] += float(
                                np.clip(
                                    eta_rot * (pi.area * tau_i) / inertias[i],
                                    -theta_max,
                                    theta_max,
                                )
                            )
                            dth_acc[j] += float(
                                np.clip(
                                    eta_rot * (pj.area * tau_j) / inertias[j],
                                    -theta_max,
                                    theta_max,
                                )
                            )
                            contact_counts[i] += 1
                            contact_counts[j] += 1

        # 3. FINITE and SYMMETRIC wall enforcement (convex & non-convex RVE polygons)
        if finite_bounds:
            base_wgap = (
                float(wall_clearance)
                if wall_clearance is not None
                else max(0.5 * gap, 0.008 * avg_r)
            )
            if rve_is_convex:
                for i in range(n_pores):
                    poly_i = polys[i]
                    ci = pores[i].center
                    for b in finite_bounds:
                        b_req = (
                            max(base_wgap, 0.5 * gap)
                            if b.type == BoundaryType.SYMMETRIC
                            else base_wgap
                        ) + float(pore_sagittas[i]) + 0.5 * safety_pad
                        inward = np.asarray(b.get_move_vector(), dtype=np.float64)
                        p0_b = np.asarray(b.points[0], dtype=np.float64)
                        sd_verts = (poly_i - p0_b[np.newaxis, :]) @ inward
                        min_sd = float(np.min(sd_verts))
                        if min_sd < b_req - tol:
                            viol = b_req - min_sd
                            if viol > max_b_viol:
                                max_b_viol = viol
                            dx_acc[i] += eta_trans * viol * inward
                            bad = np.nonzero(sd_verts < b_req)[0]
                            depths = b_req - sd_verts[bad]
                            wb = depths / max(float(np.sum(depths)), 1e-30)
                            tau_b = 0.0
                            for idx_v, wk in zip(bad, wb):
                                rv = poly_i[idx_v] - ci
                                imp = viol * inward
                                tau_b += wk * float(rv[0] * imp[1] - rv[1] * imp[0])
                            dth_acc[i] += float(
                                np.clip(
                                    eta_rot * (pores[i].area * tau_b) / inertias[i],
                                    -theta_max,
                                    theta_max,
                                )
                            )
                            contact_counts[i] += 1
            else:
                for i in range(n_pores):
                    poly_i = polys[i]
                    ci = pores[i].center
                    req_i = base_wgap + float(pore_sagittas[i]) + 0.5 * safety_pad
                    if not has_periodic:
                        in_rve = _point_in_polygon_batch(poly_i, rve_poly)
                        if not np.all(in_rve):
                            d_out, q_out, n_out = _closest_points_to_polygon_edges(
                                poly_i[~in_rve], rve_poly
                            )
                            for p_v, d_v, q_v, n_o in zip(
                                poly_i[~in_rve], d_out, q_out, n_out
                            ):
                                viol = req_i + float(d_v)
                                if viol > max_b_viol:
                                    max_b_viol = viol
                                vec = q_v - p_v
                                vlen = float(np.linalg.norm(vec))
                                push_n = vec / vlen if vlen > 1e-14 else -n_o
                                dx_acc[i] += eta_trans * viol * push_n
                                contact_counts[i] += 1
                    for b in finite_bounds:
                        b_req = (
                            max(req_i, 0.5 * gap + float(pore_sagittas[i]) + 0.5 * safety_pad)
                            if b.type == BoundaryType.SYMMETRIC
                            else req_i
                        )
                        p0_b = np.asarray(b.points[0], dtype=np.float64)
                        p1_b = np.asarray(b.points[1], dtype=np.float64)
                        inward = np.asarray(b.get_move_vector(), dtype=np.float64)
                        d_seg, q_seg = _closest_points_to_segment(poly_i, p0_b, p1_b)
                        d_ep, q_ep, _ = _closest_points_to_polygon_edges(
                            np.vstack((p0_b, p1_b)), poly_i
                        )
                        crossed = _segment_crosses_or_inside_polygon(p0_b, p1_b, poly_i)
                        min_d = min(float(np.min(d_seg)), float(np.min(d_ep)))
                        if crossed:
                            min_d = -max(min_d, 1e-3 * avg_r)
                        if min_d < b_req - tol:
                            viol = b_req - min_d
                            if viol > max_b_viol:
                                max_b_viol = viol
                            if crossed:
                                push_n = inward
                            elif float(np.min(d_ep)) < float(np.min(d_seg)):
                                k_ep = int(np.argmin(d_ep))
                                ep_pt = p0_b if k_ep == 0 else p1_b
                                vec = q_ep[k_ep] - ep_pt
                                vlen = float(np.linalg.norm(vec))
                                push_n = vec / vlen if vlen > 1e-14 else inward
                            else:
                                k_v = int(np.argmin(d_seg))
                                vec = poly_i[k_v] - q_seg[k_v]
                                vlen = float(np.linalg.norm(vec))
                                push_n = vec / vlen if vlen > 1e-14 else inward
                            dx_acc[i] += eta_trans * viol * push_n
                            contact_counts[i] += 1

        if max_f_ov <= tol and max_p_ov <= tol and max_b_viol <= tol:
            clean_streak += 1
            if clean_streak >= 2:
                break
            continue

        clean_streak = 0
        curr_worst = max(max_f_ov, max_p_ov, max_b_viol)
        if curr_worst > 0.995 * prev_worst:
            stagnant += 1
        else:
            stagnant = 0
        prev_worst = curr_worst
        do_kick = stagnant >= 30
        if do_kick:
            stagnant = 0

        # Apply normalized updates & wrap into periodic domain
        max_step = 0.42 * avg_r
        for i in range(n_pores):
            cnt = int(contact_counts[i])
            if cnt > 0:
                scale_c = 1.0 / math.sqrt(float(cnt))
                step_x = scale_c * dx_acc[i]
                step_norm = float(np.linalg.norm(step_x))
                if step_norm > max_step:
                    step_x = step_x * (max_step / step_norm)
                step_th = float(
                    np.clip(scale_c * dth_acc[i], -theta_max, theta_max)
                )
                if do_kick:
                    step_x = step_x + rng.normal(0.0, 0.08 * pores[i].bounding_radius, size=2)
                    step_th += float(rng.uniform(-0.25, 0.25))
                pores[i].translate(step_x)
                pores[i].rotate(step_th)
                pores[i].center = _wrap_point_in_boundaries(pores[i].center, boundaries)

    converged = bool(max_f_ov <= tol and max_p_ov <= tol and max_b_viol <= tol)
    total_pore_area = float(sum(p.area for p in pores))
    if allow_pore_overlap and n_pores > 1:
        realized_vf = _estimate_union_pore_vf_2d(pores, boundaries, rve_poly, shifts)
    else:
        realized_vf = total_pore_area / rve_area

    return Pore2DInsertionResult(
        pores=tuple(pores),
        target_void_vf=vf_target,
        realized_void_vf=float(realized_vf),
        total_pore_area=total_pore_area,
        rve_area=float(rve_area),
        iterations=iters_done,
        converged=converged,
        max_fiber_overlap=float(max_f_ov),
        max_pore_overlap=float(max_p_ov),
        max_boundary_violation=float(max_b_viol),
    )


def generate_matrix_microcracks_2d(
    boundaries: Sequence[LinearBoundary],
    fibers: Sequence[Fiber],
    num_cracks: int,
    crack_length: float,
    *,
    pores: Optional[Sequence[Pore2D]] = None,
    min_fiber_clearance: float = 0.0,
    min_boundary_clearance: Optional[float] = None,
    min_crack_clearance: Optional[float] = None,
    coating: Optional[CoatingSpec] = None,
    emit_cohesive: bool = False,
    max_attempts: int = 8000,
    seed: Optional[int] = None,
) -> List[MatrixMicrocrack2D]:
    """Generate straight pre-existing matrix microcracks strictly inside the 2D matrix.

    Every generated microcrack segment is guaranteed to lie strictly inside the
    RVE boundary polygon while clearing all fibers (plus optional coating),
    optional 2D pores, RVE edges, and previously placed microcracks.

    Parameters
    ----------
    boundaries : Sequence[LinearBoundary]
        Closed chain of 2D RVE boundaries.
    fibers : Sequence[Fiber]
        Existing 2D fibers in the RVE.
    num_cracks : int
        Number of microcracks to generate (``>= 1``).
    crack_length : float
        Exact segment length of each generated microcrack (``> 0``).
    pores : Optional[Sequence[Pore2D]], optional
        Optional existing 2D pores to avoid.
    min_fiber_clearance : float, optional
        Minimum distance from any crack segment to fiber (and pore) surfaces.
        Default ``0.0`` (an internal safety epsilon is added so cracks never
        touch fiber contours).
    min_boundary_clearance : Optional[float], optional
        Minimum distance from any crack segment to every RVE boundary edge.
        Defaults to ``max(min_fiber_clearance, 0.15 * crack_length)``.
    min_crack_clearance : Optional[float], optional
        Minimum distance between distinct microcracks. Defaults to
        ``max(min_fiber_clearance, 0.15 * crack_length)``.
    coating : Optional[CoatingSpec], optional
        Optional fiber coating specification whose outer envelope is cleared.
    emit_cohesive : bool, optional
        Value assigned to ``MatrixMicrocrack2D.emit_cohesive``. Default ``False``.
    max_attempts : int, optional
        Maximum random sampling attempts before raising ``RuntimeError``.
    seed : Optional[int], optional
        Random seed for reproducibility.

    Returns
    -------
    List[MatrixMicrocrack2D]
    """
    if not boundaries:
        raise ValueError("boundaries must be non-empty.")
    if (
        isinstance(num_cracks, bool)
        or not isinstance(num_cracks, (int, np.integer))
        or int(num_cracks) < 1
    ):
        raise ValueError(f"num_cracks must be an integer >= 1, got {num_cracks!r}.")
    n_cracks = int(num_cracks)
    L_c = float(crack_length)
    if not math.isfinite(L_c) or L_c <= 0.0:
        raise ValueError(f"crack_length must be finite and > 0, got {crack_length!r}.")
    f_clear = float(min_fiber_clearance)
    if not math.isfinite(f_clear) or f_clear < 0.0:
        raise ValueError(
            f"min_fiber_clearance must be finite and >= 0, got {min_fiber_clearance!r}."
        )

    rng = np.random.default_rng(seed)
    rve_poly = _boundary_polygon_vertices(boundaries)
    shifts = _extract_periodic_shifts(boundaries, max_ring=1)
    pmin = rve_poly.min(axis=0)
    pmax = rve_poly.max(axis=0)
    rve_extent = float(np.linalg.norm(pmax - pmin))

    eps_safe = max(1e-3 * L_c, 1e-6 * rve_extent)
    eff_f_clear = f_clear + eps_safe
    eff_b_clear = (
        float(min_boundary_clearance)
        if min_boundary_clearance is not None
        else max(eff_f_clear, 0.15 * L_c)
    )
    eff_c_clear = (
        float(min_crack_clearance)
        if min_crack_clearance is not None
        else max(eff_f_clear, 0.15 * L_c)
    )

    extra_r = coating.max_outer_extent_increase if coating is not None else 0.0

    # Pre-expand periodic fiber disks overlapping the RVE bbox
    exp_fibers: List[Tuple[np.ndarray, float]] = []
    for f in fibers:
        wc = _wrap_point_in_boundaries(np.asarray(f.center, dtype=np.float64), boundaries)
        rf = float(f.radius) + extra_r
        pad = rf + eff_f_clear + L_c
        for sh in shifts:
            c_img = wc + sh
            if (
                pmin[0] - pad <= c_img[0] <= pmax[0] + pad
                and pmin[1] - pad <= c_img[1] <= pmax[1] + pad
            ):
                exp_fibers.append((c_img, rf))

    # Pre-expand periodic pore polygons overlapping the RVE bbox
    exp_pores: List[Tuple[np.ndarray, float, np.ndarray]] = []
    for pore in pores or ():
        wc = _wrap_point_in_boundaries(pore.center, boundaries)
        br = pore.bounding_radius
        pad = br + eff_f_clear + L_c
        for sh in shifts:
            c_img = wc + sh
            if (
                pmin[0] - pad <= c_img[0] <= pmax[0] + pad
                and pmin[1] - pad <= c_img[1] <= pmax[1] + pad
            ):
                poly = pore.world_polygon(n_pts=48, shift=(wc - pore.center) + sh)
                exp_pores.append((c_img, br, poly))

    placed: List[MatrixMicrocrack2D] = []
    attempts = 0
    while len(placed) < n_cracks and attempts < max_attempts:
        attempts += 1
        c = rng.uniform(pmin, pmax)
        if not bool(_point_in_polygon_batch(c[np.newaxis, :], rve_poly)[0]):
            continue
        ang = float(rng.uniform(0.0, math.pi))
        half = 0.5 * L_c * np.array([math.cos(ang), math.sin(ang)], dtype=np.float64)
        p0 = c - half
        p1 = c + half

        # Both endpoints must be strictly inside RVE polygon
        if not np.all(_point_in_polygon_batch(np.vstack([p0, p1]), rve_poly)):
            continue

        # Clear all RVE boundary edges (keeps microcrack strictly interior)
        too_close_wall = False
        for b in boundaries:
            if (
                _segment_to_segment_distance_2d(p0, p1, b.points[0], b.points[1])
                < eff_b_clear
            ):
                too_close_wall = True
                break
        if too_close_wall:
            continue

        # Clear all fibers (and periodic images)
        too_close_fiber = False
        for fc, fr in exp_fibers:
            if _point_to_segment_distance_2d(fc, p0, p1) < fr + eff_f_clear:
                too_close_fiber = True
                break
        if too_close_fiber:
            continue

        # Clear all pores (and periodic images)
        too_close_pore = False
        for pc, br, poly in exp_pores:
            if _point_to_segment_distance_2d(pc, p0, p1) > br + eff_f_clear:
                continue
            if _segment_to_polygon_distance_2d(p0, p1, poly) < eff_f_clear:
                too_close_pore = True
                break
        if too_close_pore:
            continue

        # Clear previously placed microcracks
        too_close_crack = False
        for prev in placed:
            s_arr, e_arr = prev.segments()
            for sa, sb in zip(s_arr, e_arr):
                if _segment_to_segment_distance_2d(p0, p1, sa, sb) < eff_c_clear:
                    too_close_crack = True
                    break
            if too_close_crack:
                break
        if too_close_crack:
            continue

        placed.append(
            MatrixMicrocrack2D(
                index=len(placed),
                points=np.vstack([p0, p1]),
                emit_cohesive=emit_cohesive,
            )
        )

    if len(placed) < n_cracks:
        raise RuntimeError(
            f"Could only place {len(placed)}/{n_cracks} matrix microcracks of length "
            f"{L_c:.6g} after {max_attempts} attempts; try reducing crack_length, "
            "min_fiber_clearance, or fiber/pore volume fraction."
        )

    return placed
