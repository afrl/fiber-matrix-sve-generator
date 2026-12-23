"""Exact 2D boundary clearance evaluation and high-level 2D irregular RVE packers.

Provides:
- :func:`compute_2d_pair_boundary_distance` — exact signed Euclidean boundary-to-boundary
  distance across circles (:class:`Fiber`), smooth periodic cubic B-spline contours
  (with top-``K`` local-minimum continuous curve refinement), and sharp polygons.
- :class:`ClearanceReport2D` & :func:`compute_2d_packing_clearance` — independent
  periodic & finite/symmetric 2D clearance verification on convex and non-convex polygons.
- :class:`IrregularParticleRVE2D` — high-level 2D irregular solid inclusion RVE facade
  with optional secondary pore insertion and conforming meshing.
- :class:`VoidPackingRVE2D` — high-level 2D porous matrix RVE facade supporting disjoint
  and coalescing irregular voids, open-wall clipping, symmetric mirroring, and deterministic
  2D Halton QMC porosity calibration.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Any, List, Optional, Sequence, Set, Tuple, Union

import numpy as np
from scipy.optimize import minimize, minimize_scalar

from fiber_matrix.generation.defects_2d import (
    Pore2DInsertionResult,
    _closest_point_on_polygon_boundary,
    _segment_to_polygon_distance_2d,
    insert_pores_2d,
)
from fiber_matrix.generation.shaped_packing_2d import (
    ShapedFiber2D,
    ShapedFiberPackingSolver2D,
    ShapedPackingResult2D,
    _boundary_polygon_vertices,
    _closest_points_to_polygon_edges,
    _closest_points_to_segment,
    _compute_polygon_pair_contact,
    _compute_required_max_ring,
    _compute_rve_area,
    _crossing_penetration_depth_2d,
    _detect_edge_crossings,
    _extract_periodic_shifts,
    _is_convex_ccw_polygon,
    _segment_crosses_or_inside_polygon,
    _triangulate_ccw_polygon_2d,
    _wrap_point_in_boundaries,
)
from fiber_matrix.models.boundary import BoundaryType, LinearBoundary
from fiber_matrix.models.cross_section import (
    CrossSection2D,
    _eval_periodic_cubic_bspline,
    _is_simple_polygon,
    _point_in_polygon_batch,
    _polygon_signed_area_and_centroid,
)
from fiber_matrix.models.irregular_2d import (
    IrregularParticle2D,
    IrregularVoid2D,
    ParticleShapeDescriptor2D,
    VoidShapeDescriptor2D,
    generate_irregular_particle_2d,
    generate_irregular_void_2d,
)

if TYPE_CHECKING:
    from fiber_matrix.meshing.irregular_mesher_2d import IrregularMesh2DResult


# ---------------------------------------------------------------------------
# Internal Shape Introspection & Continuous B-Spline Evaluation Helpers
# ---------------------------------------------------------------------------


def _is_circle_shape(shape: Any) -> bool:
    return (
        hasattr(shape, "radius")
        and not hasattr(shape, "section")
        and not hasattr(shape, "contour")
    )


def _get_shape_section(shape: Any) -> CrossSection2D:
    if hasattr(shape, "section") and isinstance(shape.section, CrossSection2D):
        return shape.section
    if hasattr(shape, "contour") and isinstance(shape.contour, CrossSection2D):
        return shape.contour
    raise ValueError(
        f"Unsupported 2D shape type {type(shape).__name__}; expected Fiber, "
        "ShapedFiber2D, IrregularParticle2D, Pore2D, or IrregularVoid2D."
    )


def _shape_area(shape: Any) -> float:
    if _is_circle_shape(shape):
        return math.pi * (float(shape.radius) ** 2)
    return float(_get_shape_section(shape).area)


def _shape_bounding_radius(shape: Any) -> float:
    if _is_circle_shape(shape):
        return float(shape.radius)
    return float(_get_shape_section(shape).bounding_radius)


def _compute_curve_sagitta(sec: CrossSection2D, n_pts: int) -> float:
    if sec.is_polygonal:
        return 0.0
    tv = np.linspace(0.0, 1.0, n_pts, endpoint=False, dtype=np.float64)
    tm = tv + 0.5 / float(n_pts)
    pv = sec.evaluate(tv)
    pm_ex = sec.evaluate(tm)
    pm_ch = 0.5 * (pv + np.roll(pv, -1, axis=0))
    return float(np.max(np.linalg.norm(pm_ex - pm_ch, axis=1)))


def _eval_world_curve_and_deriv(
    sec: CrossSection2D,
    rot: np.ndarray,
    center: np.ndarray,
    t_val: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate world point ``p(t)`` and 1st derivative ``dp/dt`` at scalar ``t``."""
    t_arr = np.array([float(t_val)], dtype=np.float64)
    p_loc = sec.evaluate(t_arr)[0]
    p_w = p_loc @ rot.T + center
    if sec._exact_outer_eval is None and not sec.is_polygonal:
        dp_loc = _eval_periodic_cubic_bspline(
            sec.outer_control_points, t_arr, deriv=1
        )[0]
    else:
        eps = 1e-7
        p_plus = sec.evaluate(np.array([float(t_val) + eps], dtype=np.float64))[0]
        p_minus = sec.evaluate(np.array([float(t_val) - eps], dtype=np.float64))[0]
        dp_loc = (p_plus - p_minus) / (2.0 * eps)
    dp_w = dp_loc @ rot.T
    return p_w, dp_w


def _top_k_1d_periodic_minima(
    vals: np.ndarray, threshold: float, k_max: int = 8
) -> List[int]:
    """Return up to ``k_max`` distinct 1D periodic local-minimum indices ``<= threshold``."""
    n = len(vals)
    if n == 0:
        return []
    prev_v = np.roll(vals, 1)
    next_v = np.roll(vals, -1)
    is_loc = (vals <= prev_v) & (vals <= next_v) & (vals <= threshold)
    cand_idx = np.flatnonzero(is_loc).tolist()
    g_min = int(np.argmin(vals))
    if g_min not in cand_idx:
        cand_idx.append(g_min)
    cand_idx.sort(key=lambda idx: float(vals[idx]))
    selected: List[int] = []
    for idx in cand_idx:
        if all(min((idx - s) % n, (s - idx) % n) > 2 for s in selected):
            selected.append(idx)
            if len(selected) >= k_max:
                break
    return selected


def _top_k_2d_torus_minima(
    d2: np.ndarray, d2_threshold: float, k_max: int = 8
) -> List[Tuple[int, int]]:
    """Return up to ``k_max`` distinct 2D periodic local-minimum ``(i, j)`` pairs."""
    na, nb = d2.shape
    is_min = d2 <= d2_threshold
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            if di == 0 and dj == 0:
                continue
            shifted = np.roll(np.roll(d2, di, axis=0), dj, axis=1)
            is_min &= d2 <= shifted

    ii, jj = np.nonzero(is_min)
    cands = [(int(i), int(j)) for i, j in zip(ii, jj)]
    flat_min = int(np.argmin(d2))
    gi, gj = divmod(flat_min, nb)
    if (gi, gj) not in cands:
        cands.append((gi, gj))
    cands.sort(key=lambda ij: float(d2[ij[0], ij[1]]))

    selected: List[Tuple[int, int]] = []
    for i, j in cands:
        distinct = True
        for si, sj in selected:
            da = min((i - si) % na, (si - i) % na)
            db = min((j - sj) % nb, (sj - j) % nb)
            if max(da, db) <= 2:
                distinct = False
                break
        if distinct:
            selected.append((i, j))
            if len(selected) >= k_max:
                break
    return selected


def _build_locally_refined_polyline_2d(
    sec: CrossSection2D,
    rot: np.ndarray,
    center: np.ndarray,
    t_star: float,
    *,
    n_base: int = 256,
    n_local: int = 512,
    half_spans: float = 4.0,
) -> np.ndarray:
    """Build a CCW world polyline with ultra-fine local sampling around ``t_star``."""
    w = min(0.25, float(half_spans) / float(max(n_base, 16)))
    t_base = np.linspace(0.0, 1.0, n_base, endpoint=False, dtype=np.float64)
    tc = float(t_star) % 1.0
    cyc_dist = np.minimum((t_base - tc) % 1.0, (tc - t_base) % 1.0)
    keep_base = t_base[cyc_dist >= w]
    t_loc = np.mod(np.linspace(tc - w, tc + w, n_local, dtype=np.float64), 1.0)
    t_all = np.sort(np.concatenate((keep_base, t_loc)))
    if len(t_all) > 1:
        keep_mask = np.concatenate(([True], np.diff(t_all) > 1e-13))
        t_all = t_all[keep_mask]
    return sec.evaluate(t_all) @ rot.T + center[np.newaxis, :]


# ---------------------------------------------------------------------------
# Public Exact 2D Pairwise & Packing Clearance Engine
# ---------------------------------------------------------------------------


def compute_2d_pair_boundary_distance(
    shape_a: Any,
    shape_b: Any,
    *,
    shift_b: Optional[Sequence[float]] = None,
    n_curve_pts: int = 256,
) -> float:
    """Compute exact signed Euclidean boundary-to-boundary distance between two 2D shapes.

    Supports any combination of circular :class:`~fiber_matrix.models.fiber.Fiber`,
    :class:`~fiber_matrix.generation.shaped_packing_2d.ShapedFiber2D` /
    :class:`~fiber_matrix.models.irregular_2d.IrregularParticle2D`, and
    :class:`~fiber_matrix.models.defects_2d.Pore2D` /
    :class:`~fiber_matrix.models.irregular_2d.IrregularVoid2D`.

    Returns strictly ``< 0`` when overlapping (or one encloses the other), ``0.0``
    when externally tangent, and ``> 0`` equal to ``min_{x in dA, y in dB} ||x - y||``
    when disjoint (refined to ``< 1e-11`` on smooth cubic B-spline contours via top-8
    local-minimum continuous optimization).
    """
    n_pts = int(n_curve_pts)
    if n_pts < 16:
        raise ValueError(f"n_curve_pts must be >= 16, got {n_curve_pts!r}.")

    sh_b = (
        np.zeros(2, dtype=np.float64)
        if shift_b is None
        else np.asarray(shift_b, dtype=np.float64)
    )
    if sh_b.shape != (2,) or not np.all(np.isfinite(sh_b)):
        raise ValueError("shift_b must be a finite 2D vector of shape (2,).")

    a_is_circ = _is_circle_shape(shape_a)
    b_is_circ = _is_circle_shape(shape_b)

    # 1. Exact circle - circle
    if a_is_circ and b_is_circ:
        ca = np.asarray(shape_a.center, dtype=np.float64)
        cb = np.asarray(shape_b.center, dtype=np.float64) + sh_b
        ra = float(shape_a.radius)
        rb = float(shape_b.radius)
        return float(np.linalg.norm(ca - cb)) - (ra + rb)

    # 2. Exact circle - contour (symmetric in A and B)
    if a_is_circ or b_is_circ:
        if a_is_circ:
            c_circ = np.asarray(shape_a.center, dtype=np.float64)
            r_circ = float(shape_a.radius)
            cont_obj = shape_b
            c_cont = np.asarray(shape_b.center, dtype=np.float64) + sh_b
        else:
            c_circ = np.asarray(shape_b.center, dtype=np.float64) + sh_b
            r_circ = float(shape_b.radius)
            cont_obj = shape_a
            c_cont = np.asarray(shape_a.center, dtype=np.float64)

        sec = _get_shape_section(cont_obj)
        ang = float(cont_obj.angle)
        ca, sa = math.cos(ang), math.sin(ang)
        rot = np.array([[ca, -sa], [sa, ca]], dtype=np.float64)

        if sec.is_polygonal and sec.outer_vertices is not None:
            poly = sec.outer_vertices @ rot.T + c_cont[np.newaxis, :]
            c_in_poly = bool(
                _point_in_polygon_batch(c_circ[np.newaxis, :], poly)[0]
            )
            d_edge, _ = _closest_point_on_polygon_boundary(c_circ, poly)
            if c_in_poly:
                return -(r_circ + d_edge)
            return float(d_edge - r_circ)

        r_char = max(r_circ, float(sec.bounding_radius), 1e-30)
        inv_r2 = 1.0 / (r_char * r_char)
        t_grid = np.linspace(0.0, 1.0, n_pts, endpoint=False, dtype=np.float64)
        poly = sec.evaluate(t_grid) @ rot.T + c_cont[np.newaxis, :]
        sag = _compute_curve_sagitta(sec, n_pts)
        d_poly, _ = _closest_point_on_polygon_boundary(c_circ, poly)
        v_dists = np.linalg.norm(poly - c_circ[np.newaxis, :], axis=1)
        cand_indices = _top_k_1d_periodic_minima(
            v_dists, d_poly + 2.0 * sag + 1e-9 * r_char, k_max=8
        )

        best_norm_d2 = math.inf
        best_t = float(t_grid[cand_indices[0]]) if cand_indices else 0.0
        win = 2.0 / float(n_pts)

        def _f_circ(t_scalar: float) -> float:
            pt_loc = sec.evaluate(np.array([t_scalar], dtype=np.float64))[0]
            pt_w = pt_loc @ rot.T + c_cont
            diff = pt_w - c_circ
            return float(diff[0] * diff[0] + diff[1] * diff[1]) * inv_r2

        for idx in cand_indices:
            t0 = float(t_grid[idx])
            res = minimize_scalar(
                _f_circ,
                bounds=(t0 - win, t0 + win),
                method="bounded",
                options={"xatol": 1e-13},
            )
            if float(res.fun) < best_norm_d2:
                best_norm_d2 = float(res.fun)
                best_t = float(res.x)

        d_exact = r_char * math.sqrt(max(best_norm_d2, 0.0))
        if d_exact <= 1e-11 * r_char:
            return -r_circ

        # Exact continuous outward-normal orientation at stationary closest point p_star
        p_star, dp_star = _eval_world_curve_and_deriv(sec, rot, c_cont, best_t)
        dp_norm = float(np.linalg.norm(dp_star))
        if dp_norm > 1e-30:
            n_out = np.array([dp_star[1] / dp_norm, -dp_star[0] / dp_norm], dtype=np.float64)
            if float(np.dot(c_circ - p_star, n_out)) > 0.0:
                return float(d_exact - r_circ)
            return -(r_circ + d_exact)

        ref_poly = _build_locally_refined_polyline_2d(
            sec, rot, c_cont, best_t, n_base=n_pts
        )
        if bool(_point_in_polygon_batch(c_circ[np.newaxis, :], ref_poly)[0]):
            return -(r_circ + d_exact)
        return float(d_exact - r_circ)

    # 3. Contour A - Contour B
    sec_a = _get_shape_section(shape_a)
    sec_b = _get_shape_section(shape_b)
    ca_pt = np.asarray(shape_a.center, dtype=np.float64)
    cb_pt = np.asarray(shape_b.center, dtype=np.float64) + sh_b
    ang_a = float(shape_a.angle)
    ang_b = float(shape_b.angle)
    rot_a = np.array(
        [[math.cos(ang_a), -math.sin(ang_a)], [math.sin(ang_a), math.cos(ang_a)]],
        dtype=np.float64,
    )
    rot_b = np.array(
        [[math.cos(ang_b), -math.sin(ang_b)], [math.sin(ang_b), math.cos(ang_b)]],
        dtype=np.float64,
    )

    r_char = max(float(sec_a.bounding_radius), float(sec_b.bounding_radius), 1e-30)
    inv_r = 1.0 / r_char
    inv_r2 = inv_r * inv_r

    is_poly_a = bool(sec_a.is_polygonal and sec_a.outer_vertices is not None)
    is_poly_b = bool(sec_b.is_polygonal and sec_b.outer_vertices is not None)

    if is_poly_a:
        assert sec_a.outer_vertices is not None
        poly_a = sec_a.outer_vertices @ rot_a.T + ca_pt[np.newaxis, :]
        sag_a = 0.0
    else:
        t_grid_a = np.linspace(0.0, 1.0, n_pts, endpoint=False, dtype=np.float64)
        poly_a = sec_a.evaluate(t_grid_a) @ rot_a.T + ca_pt[np.newaxis, :]
        sag_a = _compute_curve_sagitta(sec_a, n_pts)

    if is_poly_b:
        assert sec_b.outer_vertices is not None
        poly_b = sec_b.outer_vertices @ rot_b.T + cb_pt[np.newaxis, :]
        sag_b = 0.0
    else:
        t_grid_b = np.linspace(0.0, 1.0, n_pts, endpoint=False, dtype=np.float64)
        poly_b = sec_b.evaluate(t_grid_b) @ rot_b.T + cb_pt[np.newaxis, :]
        sag_b = _compute_curve_sagitta(sec_b, n_pts)

    in_b = _point_in_polygon_batch(poly_a, poly_b)
    in_a = _point_in_polygon_batch(poly_b, poly_a)
    d_a, _, _ = _closest_points_to_polygon_edges(poly_a, poly_b)
    d_b, _, _ = _closest_points_to_polygon_edges(poly_b, poly_a)
    has_cross, cross_pen, _ = _crossing_penetration_depth_2d(poly_a, poly_b, tol=1e-12)

    d_poly_min = min(float(np.min(d_a)), float(np.min(d_b)))
    sag_sum = sag_a + sag_b

    # 3a. Both sharp polygons -> exact polyline distance + exact sub-segment crossing depth
    if is_poly_a and is_poly_b:
        if np.any(in_b) or np.any(in_a) or has_cross:
            pen = max(
                float(np.max(d_a[in_b])) if np.any(in_b) else 0.0,
                float(np.max(d_b[in_a])) if np.any(in_a) else 0.0,
                cross_pen,
            )
            return -max(pen, 1e-12 * r_char)
        return float(d_poly_min)

    # Clear deep overlap outside chord sagitta uncertainty -> negative signed penetration
    if np.any(in_b) or np.any(in_a) or has_cross:
        raw_pen = max(
            float(np.max(d_a[in_b])) if np.any(in_b) else 0.0,
            float(np.max(d_b[in_a])) if np.any(in_a) else 0.0,
            cross_pen,
        )
        if raw_pen > 3.0 * sag_sum + 1e-9 * r_char:
            return -raw_pen

    # 3b. Both smooth periodic cubic B-splines -> dimensionless top-8 continuous (t_a, t_b) refinement
    if not is_poly_a and not is_poly_b:
        diff_ab = poly_a[:, np.newaxis, :] - poly_b[np.newaxis, :, :]
        d2_mat = np.sum(diff_ab * diff_ab, axis=2)
        thresh_d = d_poly_min + 2.0 * sag_sum + 2.0 * max(
            float(np.max(np.linalg.norm(np.diff(poly_a, axis=0, append=poly_a[:1]), axis=1))),
            float(np.max(np.linalg.norm(np.diff(poly_b, axis=0, append=poly_b[:1]), axis=1))),
        )
        cand_pairs = _top_k_2d_torus_minima(d2_mat, thresh_d * thresh_d, k_max=8)
        win = 2.0 / float(n_pts)

        best_norm_d2 = math.inf
        best_ta = 0.0
        best_tb = 0.0

        def _obj_and_grad(x: np.ndarray) -> Tuple[float, np.ndarray]:
            pa, dpa = _eval_world_curve_and_deriv(sec_a, rot_a, ca_pt, float(x[0]))
            pb, dpb = _eval_world_curve_and_deriv(sec_b, rot_b, cb_pt, float(x[1]))
            diff = pa - pb
            val = float(diff[0] * diff[0] + diff[1] * diff[1]) * inv_r2
            grad = np.array(
                [
                    2.0 * float(diff[0] * dpa[0] + diff[1] * dpa[1]) * inv_r2,
                    -2.0 * float(diff[0] * dpb[0] + diff[1] * dpb[1]) * inv_r2,
                ],
                dtype=np.float64,
            )
            return val, grad

        for ia, ib in cand_pairs:
            ta0 = float(ia) / float(n_pts)
            tb0 = float(ib) / float(n_pts)
            res = minimize(
                _obj_and_grad,
                x0=np.array([ta0, tb0], dtype=np.float64),
                method="L-BFGS-B",
                jac=True,
                bounds=[(ta0 - win, ta0 + win), (tb0 - win, tb0 + win)],
                options={"ftol": 1e-15, "gtol": 1e-14, "maxiter": 60},
            )
            if float(res.fun) < best_norm_d2:
                best_norm_d2 = float(res.fun)
                best_ta = float(res.x[0])
                best_tb = float(res.x[1])

        d_cont = r_char * math.sqrt(max(best_norm_d2, 0.0))

        # Near-contact or crossing check using locally refined curve spans + exact outward normals
        if np.any(in_b) or np.any(in_a) or has_cross or d_cont <= 2.0 * sag_sum + 1e-9 * r_char:
            ref_a = _build_locally_refined_polyline_2d(
                sec_a, rot_a, ca_pt, best_ta, n_base=n_pts
            )
            ref_b = _build_locally_refined_polyline_2d(
                sec_b, rot_b, cb_pt, best_tb, n_base=n_pts
            )
            rcross, rcross_pen, _ = _crossing_penetration_depth_2d(ref_a, ref_b, tol=1e-12)

            if d_cont > 1e-11 * r_char and not rcross:
                # Non-intersecting smooth C^2 boundaries: exact sign from outward normals at (best_ta, best_tb)
                pa_star, dpa_star = _eval_world_curve_and_deriv(sec_a, rot_a, ca_pt, best_ta)
                pb_star, dpb_star = _eval_world_curve_and_deriv(sec_b, rot_b, cb_pt, best_tb)
                na_len = max(float(np.linalg.norm(dpa_star)), 1e-30)
                nb_len = max(float(np.linalg.norm(dpb_star)), 1e-30)
                n_out_a = np.array([dpa_star[1] / na_len, -dpa_star[0] / na_len], dtype=np.float64)
                n_out_b = np.array([dpb_star[1] / nb_len, -dpb_star[0] / nb_len], dtype=np.float64)
                vec_ba = pa_star - pb_star
                if (
                    float(np.dot(vec_ba, n_out_b)) > 0.0
                    and float(np.dot(-vec_ba, n_out_a)) > 0.0
                ):
                    return float(d_cont)
                return -float(d_cont)

            rin_b = _point_in_polygon_batch(ref_a, ref_b)
            rin_a = _point_in_polygon_batch(ref_b, ref_a)
            rda, _, _ = _closest_points_to_polygon_edges(ref_a, ref_b)
            rdb, _, _ = _closest_points_to_polygon_edges(ref_b, ref_a)
            pen = max(
                float(np.max(rda[rin_b])) if np.any(rin_b) else 0.0,
                float(np.max(rdb[rin_a])) if np.any(rin_a) else 0.0,
                rcross_pen,
            )
            if not rcross and pen <= 1e-11 * r_char:
                return 0.0
            return -max(pen, 1e-11 * r_char)

        return float(d_cont)

    # 3c. Mixed smooth curve + sharp polygon -> refine curve parameter against polygon edges
    if is_poly_a:
        smooth_sec, smooth_rot, smooth_c = sec_b, rot_b, cb_pt
        smooth_poly, sharp_poly, sag_s = poly_b, poly_a, sag_b
        d_s_to_sharp = d_b
    else:
        smooth_sec, smooth_rot, smooth_c = sec_a, rot_a, ca_pt
        smooth_poly, sharp_poly, sag_s = poly_a, poly_b, sag_a
        d_s_to_sharp = d_a

    cand_s = _top_k_1d_periodic_minima(
        d_s_to_sharp, d_poly_min + 2.0 * sag_s + 1e-9 * r_char, k_max=8
    )
    win = 2.0 / float(n_pts)
    best_d = d_poly_min
    best_ts = float(cand_s[0]) / float(n_pts) if cand_s else 0.0

    def _dist_smooth_to_sharp_norm(t_scalar: float) -> float:
        pt_loc = smooth_sec.evaluate(np.array([t_scalar], dtype=np.float64))[0]
        pt_w = pt_loc @ smooth_rot.T + smooth_c
        d_val, _ = _closest_point_on_polygon_boundary(pt_w, sharp_poly)
        return d_val * inv_r

    for idx in cand_s:
        t0 = float(idx) / float(n_pts)
        res = minimize_scalar(
            _dist_smooth_to_sharp_norm,
            bounds=(t0 - win, t0 + win),
            method="bounded",
            options={"xatol": 1e-13},
        )
        d_cand = float(res.fun) * r_char
        if d_cand < best_d:
            best_d = d_cand
            best_ts = float(res.x)

    # Also refine around sharp polygon vertices projected onto smooth_poly
    for v_sharp in sharp_poly:
        v_dists = np.linalg.norm(smooth_poly - v_sharp[np.newaxis, :], axis=1)
        idx_v = int(np.argmin(v_dists))
        if float(v_dists[idx_v]) <= best_d + 2.0 * sag_s + 1e-6 * r_char:
            t0 = float(idx_v) / float(n_pts)

            def _dv_norm(t_scalar: float, vs: np.ndarray = v_sharp) -> float:
                pt_loc = smooth_sec.evaluate(np.array([t_scalar], dtype=np.float64))[0]
                pt_w = pt_loc @ smooth_rot.T + smooth_c
                return float(np.linalg.norm(pt_w - vs)) * inv_r

            res_v = minimize_scalar(
                _dv_norm,
                bounds=(t0 - win, t0 + win),
                method="bounded",
                options={"xatol": 1e-13},
            )
            d_cand_v = float(res_v.fun) * r_char
            if d_cand_v < best_d:
                best_d = d_cand_v
                best_ts = float(res_v.x)

    if np.any(in_b) or np.any(in_a) or has_cross or best_d <= 2.0 * sag_s + 1e-9 * r_char:
        ref_s = _build_locally_refined_polyline_2d(
            smooth_sec, smooth_rot, smooth_c, best_ts, n_base=n_pts
        )
        rcross, rcross_pen, _ = _crossing_penetration_depth_2d(ref_s, sharp_poly, tol=1e-12)

        if best_d > 1e-11 * r_char and not rcross:
            ps_star, dps_star = _eval_world_curve_and_deriv(
                smooth_sec, smooth_rot, smooth_c, best_ts
            )
            _, qp_star = _closest_point_on_polygon_boundary(ps_star, sharp_poly)
            ps_in_sharp = bool(
                _point_in_polygon_batch(ps_star[np.newaxis, :], sharp_poly)[0]
            )
            ns_len = max(float(np.linalg.norm(dps_star)), 1e-30)
            n_out_s = np.array(
                [dps_star[1] / ns_len, -dps_star[0] / ns_len], dtype=np.float64
            )
            sharp_outside_smooth = float(np.dot(qp_star - ps_star, n_out_s)) > 0.0
            if (not ps_in_sharp) and sharp_outside_smooth:
                return float(best_d)
            return -float(best_d)

        rin_1 = _point_in_polygon_batch(ref_s, sharp_poly)
        rin_2 = _point_in_polygon_batch(sharp_poly, ref_s)
        rd1, _, _ = _closest_points_to_polygon_edges(ref_s, sharp_poly)
        rd2, _, _ = _closest_points_to_polygon_edges(sharp_poly, ref_s)
        pen = max(
            float(np.max(rd1[rin_1])) if np.any(rin_1) else 0.0,
            float(np.max(rd2[rin_2])) if np.any(rin_2) else 0.0,
            rcross_pen,
        )
        if not rcross and pen <= 1e-11 * r_char:
            return 0.0
        return -max(pen, 1e-11 * r_char)

    return float(best_d)


@dataclass(frozen=True)
class ClearanceReport2D:
    """Comprehensive 2D inter-shape and boundary clearance verification report."""

    passed: bool
    num_shapes: int
    min_distance_target: float
    min_pairwise_distance: float
    min_boundary_distance: float
    max_overlap: float
    max_boundary_violation: float
    violating_pairs: Tuple[Tuple[int, int], ...]
    area_fraction: float


def _signed_distance_shape_to_boundary_2d(
    shape: Any,
    wrapped_center: np.ndarray,
    boundary: LinearBoundary,
    rve_poly: np.ndarray,
    rve_is_convex: bool,
    has_periodic: bool,
) -> float:
    """Exact signed boundary distance from ``shape`` (at ``wrapped_center``) to ``boundary``."""
    p0 = np.asarray(boundary.points[0], dtype=np.float64)
    p1 = np.asarray(boundary.points[1], dtype=np.float64)
    inward_n = np.asarray(boundary.get_move_vector(), dtype=np.float64)

    if _is_circle_shape(shape):
        r = float(shape.radius)
        if rve_is_convex:
            return float(np.dot(wrapped_center - p0, inward_n)) - r
        d_seg = float(boundary.get_distance_to_fiber(wrapped_center))
        if not has_periodic and not bool(
            _point_in_polygon_batch(wrapped_center[np.newaxis, :], rve_poly)[0]
        ):
            return -(d_seg + r)
        return d_seg - r

    sec = _get_shape_section(shape)
    ang = float(shape.angle)
    ca, sa = math.cos(ang), math.sin(ang)
    rot = np.array([[ca, -sa], [sa, ca]], dtype=np.float64)

    if sec.is_polygonal and sec.outer_vertices is not None:
        poly = sec.outer_vertices @ rot.T + wrapped_center[np.newaxis, :]
    else:
        poly = (
            sec.evaluate(np.linspace(0.0, 1.0, 256, endpoint=False)) @ rot.T
            + wrapped_center[np.newaxis, :]
        )

    if rve_is_convex:
        sds = (poly - p0[np.newaxis, :]) @ inward_n
        min_idx = int(np.argmin(sds))
        min_sd = float(sds[min_idx])
        if not sec.is_polygonal:
            t0 = float(min_idx) / 256.0
            win = 2.0 / 256.0

            def _sd_fn(t_val: float) -> float:
                pt_loc = sec.evaluate(np.array([t_val], dtype=np.float64))[0]
                pt_w = pt_loc @ rot.T + wrapped_center
                return float(np.dot(pt_w - p0, inward_n))

            res = minimize_scalar(
                _sd_fn,
                bounds=(t0 - win, t0 + win),
                method="bounded",
                options={"xatol": 1e-13},
            )
            min_sd = min(min_sd, float(res.fun))
        return min_sd

    # Non-convex simple polygon RVE
    if not has_periodic:
        in_rve = _point_in_polygon_batch(poly, rve_poly)
        if not np.all(in_rve):
            d_out, _, _ = _closest_points_to_polygon_edges(poly[~in_rve], rve_poly)
            return -max(float(np.max(d_out)), 1e-13)

    if _segment_crosses_or_inside_polygon(p0, p1, poly):
        d_in, _, _ = _closest_points_to_polygon_edges(np.vstack((p0, p1)), poly)
        return -max(float(np.min(d_in)), 1e-13)

    d_seg_poly = _segment_to_polygon_distance_2d(p0, p1, poly)
    if not sec.is_polygonal:
        d_verts, _ = _closest_points_to_segment(poly, p0, p1)
        idx0 = int(np.argmin(d_verts))
        t0 = float(idx0) / 256.0
        win = 2.0 / 256.0

        def _dseg_fn(t_val: float) -> float:
            pt_loc = sec.evaluate(np.array([t_val], dtype=np.float64))[0]
            pt_w = pt_loc @ rot.T + wrapped_center
            dv, _ = _closest_points_to_segment(pt_w[np.newaxis, :], p0, p1)
            return float(dv[0])

        res = minimize_scalar(
            _dseg_fn,
            bounds=(t0 - win, t0 + win),
            method="bounded",
            options={"xatol": 1e-13},
        )
        d_seg_poly = min(d_seg_poly, float(res.fun))
    return float(d_seg_poly)


def expand_symmetric_mirror_voids_2d(
    voids: Sequence[Any],
    boundaries: Sequence[LinearBoundary],
    *,
    mirror_across_symmetric: bool = False,
) -> List[Any]:
    """Return ``voids`` augmented with reflected mirror copies across ``SYMMETRIC`` edges."""
    expanded: List[Any] = list(voids)
    if not mirror_across_symmetric or not expanded:
        return expanded

    sym_bounds = [b for b in boundaries if b.type == BoundaryType.SYMMETRIC]
    if not sym_bounds:
        return expanded

    rve_verts = _boundary_polygon_vertices(boundaries)
    extent = float(np.linalg.norm(rve_verts.max(axis=0) - rve_verts.min(axis=0)))
    dedup_tol = max(1e-9 * extent, 1e-14)

    for b in sym_bounds:
        snapshot = list(expanded)
        p0 = np.asarray(b.points[0], dtype=np.float64)
        inward_n = np.asarray(b.get_move_vector(), dtype=np.float64)
        for v in snapshot:
            if not hasattr(v, "reflected_across_boundary"):
                continue
            poly = (
                v.world_outer_polygon(64)
                if hasattr(v, "world_outer_polygon")
                else v.world_polygon(64)
            )
            min_sd = float(np.min((poly - p0[np.newaxis, :]) @ inward_n))
            if min_sd <= dedup_tol:
                mirrored = v.reflected_across_boundary(b)
                if not any(
                    getattr(m, "index", -1) == getattr(mirrored, "index", -2)
                    and float(np.linalg.norm(m.center - mirrored.center)) <= dedup_tol
                    and abs(
                        ((float(m.angle) - float(mirrored.angle) + math.pi) % (2.0 * math.pi))
                        - math.pi
                    )
                    <= 1e-7
                    for m in expanded
                ):
                    expanded.append(mirrored)
    return expanded


def _halton_sequence_2d(num_points: int, dims: int = 3, skip: int = 19) -> np.ndarray:
    primes = (2, 3, 5, 7)
    n = int(num_points)
    if n <= 0:
        return np.empty((0, dims), dtype=np.float64)
    indices = np.arange(skip, skip + n, dtype=np.int64)
    out = np.zeros((n, dims), dtype=np.float64)
    for d in range(dims):
        base = primes[d]
        rem = indices.copy()
        f = 1.0 / float(base)
        col = np.zeros(n, dtype=np.float64)
        while np.any(rem > 0):
            col += (rem % base) * f
            rem //= base
            f /= float(base)
        out[:, d] = col
    return out


class _VoidUnionEvaluator2D:
    """Deterministic 2D Halton QMC evaluator of clipped/union void porosity ``phi(alpha)``."""

    def __init__(
        self,
        voids: Sequence[Any],
        boundaries: Sequence[LinearBoundary],
        *,
        mirror_across_symmetric: bool = False,
        num_qmc_points: int = 16384,
    ) -> None:
        rve_poly = _boundary_polygon_vertices(boundaries)
        tris, areas = _triangulate_ccw_polygon_2d(rve_poly)
        u = _halton_sequence_2d(int(num_qmc_points), dims=3)
        cum_p = np.cumsum(areas) / max(float(np.sum(areas)), 1e-30)
        cum_p[-1] = 1.0
        tri_idx = np.clip(
            np.searchsorted(cum_p, u[:, 0], side="right"), 0, len(tris) - 1
        )
        sr1 = np.sqrt(u[:, 1])
        r2 = u[:, 2]
        tv = rve_poly[tris[tri_idx]]
        self.q_pts: np.ndarray = (
            (1.0 - sr1)[:, np.newaxis] * tv[:, 0, :]
            + (sr1 * (1.0 - r2))[:, np.newaxis] * tv[:, 1, :]
            + (sr1 * r2)[:, np.newaxis] * tv[:, 2, :]
        )
        self.n_q = len(self.q_pts)

        pmin = rve_poly.min(axis=0)
        pmax = rve_poly.max(axis=0)

        primary_set = {id(v) for v in voids}
        active_voids = expand_symmetric_mirror_voids_2d(
            voids, boundaries, mirror_across_symmetric=mirror_across_symmetric
        )
        max_r = max((_shape_bounding_radius(v) for v in active_voids), default=0.0)
        max_ring = _compute_required_max_ring(boundaries, 2.8 * max_r, 0.0)
        shifts = _extract_periodic_shifts(boundaries, max_ring=max_ring)

        # (center_w, rot, local_poly, lmin, lmax, r_in_safe, r_out)
        instances: List[
            Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]
        ] = []
        for v in active_voids:
            sec = _get_shape_section(v)
            lpoly = (
                sec.outer_vertices
                if (sec.is_polygonal and sec.outer_vertices is not None)
                else sec.sample_polygon(128)
            )
            lmin = lpoly.min(axis=0)
            lmax = lpoly.max(axis=0)
            r_in_safe = 0.92 * float(sec.inscribed_radius)
            r_out = 1.03 * float(sec.bounding_radius)
            ang = float(v.angle)
            ca, sa = math.cos(ang), math.sin(ang)
            rot = np.array([[ca, -sa], [sa, ca]], dtype=np.float64)

            base_pos = (
                _wrap_point_in_boundaries(v.center, boundaries)
                if id(v) in primary_set
                else np.asarray(v.center, dtype=np.float64).copy()
            )
            margin = 2.8 * r_out
            for sh in shifts:
                cw = base_pos + sh
                if (
                    cw[0] < pmin[0] - margin
                    or cw[0] > pmax[0] + margin
                    or cw[1] < pmin[1] - margin
                    or cw[1] > pmax[1] + margin
                ):
                    continue
                instances.append((cw, rot, lpoly, lmin, lmax, r_in_safe, r_out))
        self._instances = instances

    def evaluate(self, alpha: float) -> float:
        if self.n_q == 0 or not self._instances or alpha <= 0.0:
            return 0.0
        s = float(alpha)
        inside = np.zeros(self.n_q, dtype=bool)
        q = self.q_pts

        for cw, rot, lpoly, lmin, lmax, r_in_safe, r_out in self._instances:
            rem_idx = np.flatnonzero(~inside)
            if len(rem_idx) == 0:
                break
            q_rem = q[rem_idx]
            diff = q_rem - cw[np.newaxis, :]
            d2 = diff[:, 0] * diff[:, 0] + diff[:, 1] * diff[:, 1]
            sph_mask = d2 <= (s * r_out) ** 2
            if not np.any(sph_mask):
                continue
            sub_idx = rem_idx[sph_mask]
            diff_sub = diff[sph_mask]
            d2_sub = d2[sph_mask]

            fast_in = d2_sub <= (s * r_in_safe) ** 2
            if np.any(fast_in):
                inside[sub_idx[fast_in]] = True
            need_ex = ~fast_in
            if not np.any(need_ex):
                continue

            ex_idx = sub_idx[need_ex]
            # Inverse transform to unscaled local coords: R^T @ (q - cw) / s == (q - cw) @ R / s
            y_loc = (diff_sub[need_ex] @ rot) * (1.0 / s)
            in_box = (
                (y_loc[:, 0] >= lmin[0])
                & (y_loc[:, 0] <= lmax[0])
                & (y_loc[:, 1] >= lmin[1])
                & (y_loc[:, 1] <= lmax[1])
            )
            if not np.any(in_box):
                continue
            box_idx = ex_idx[in_box]
            hit = _point_in_polygon_batch(y_loc[in_box], lpoly)
            inside[box_idx[hit]] = True

        return float(np.mean(inside))


def compute_2d_packing_clearance(
    shapes: Sequence[Any],
    boundaries: Sequence[LinearBoundary],
    *,
    min_distance: float = 0.0,
    check_wall_containment: bool = True,
    wall_clearance: Optional[float] = None,
    allow_wall_clipping: bool = False,
    mirror_across_symmetric: bool = False,
    allow_void_overlap: bool = False,
    tol: Optional[float] = None,
) -> ClearanceReport2D:
    """Compute exact 2D pairwise and boundary clearance report across periodic and finite/symmetric walls."""
    if not boundaries:
        raise ValueError("boundaries cannot be empty.")
    if (
        isinstance(min_distance, (bool, np.bool_))
        or not math.isfinite(float(min_distance))
        or float(min_distance) < 0.0
    ):
        raise ValueError(
            f"min_distance must be finite and >= 0, got {min_distance!r}."
        )
    if wall_clearance is not None:
        if (
            isinstance(wall_clearance, (bool, np.bool_))
            or not math.isfinite(float(wall_clearance))
            or float(wall_clearance) < 0.0
        ):
            raise ValueError(
                f"wall_clearance must be finite and >= 0, got {wall_clearance!r}."
            )

    d_target = float(min_distance)
    shape_list = list(shapes)
    n = len(shape_list)
    rve_poly = _boundary_polygon_vertices(boundaries)
    rve_area = abs(_polygon_signed_area_and_centroid(rve_poly)[0])

    if n == 0:
        return ClearanceReport2D(
            passed=True,
            num_shapes=0,
            min_distance_target=d_target,
            min_pairwise_distance=math.inf,
            min_boundary_distance=math.inf,
            max_overlap=0.0,
            max_boundary_violation=0.0,
            violating_pairs=(),
            area_fraction=0.0,
        )

    radii = [_shape_bounding_radius(s) for s in shape_list]
    avg_r = float(np.mean(radii))
    max_r = float(max(radii))
    check_tol = float(tol) if tol is not None else max(1e-6 * avg_r, 1e-30)

    max_ring = _compute_required_max_ring(boundaries, max_r, d_target)
    shifts = _extract_periodic_shifts(boundaries, max_ring=max_ring)
    has_periodic = len(shifts) > 1
    rve_is_convex = _is_convex_ccw_polygon(rve_poly)

    wrapped_centers = [
        _wrap_point_in_boundaries(np.asarray(s.center, dtype=np.float64), boundaries)
        for s in shape_list
    ]
    base_shifts = [
        wrapped_centers[i] - np.asarray(shape_list[i].center, dtype=np.float64)
        for i in range(n)
    ]

    min_pair_dist = math.inf
    max_ov = 0.0
    violating_set: Set[Tuple[int, int]] = set()

    # 1. Pairwise distances across all unique pairs (i, j) and periodic lattice shifts
    for i in range(n):
        si = shape_list[i]
        wci = wrapped_centers[i]
        bri = radii[i]
        bsi = base_shifts[i]
        id_i = int(getattr(si, "index", i))

        for j in range(i, n):
            sj = shape_list[j]
            wcj = wrapped_centers[j]
            brj = radii[j]
            bsj = base_shifts[j]
            id_j = int(getattr(sj, "index", j))

            for sh in shifts:
                is_zero = float(np.linalg.norm(sh)) <= 1e-30
                if i == j and is_zero:
                    continue
                if i == j and (
                    sh[0] < -1e-30 or (abs(sh[0]) <= 1e-30 and sh[1] < -1e-30)
                ):
                    continue

                cj_img = wcj + sh
                lower_d = float(np.linalg.norm(wci - cj_img)) - bri - brj
                if lower_d > max(d_target + check_tol, min_pair_dist):
                    continue

                rel_sh = (bsj + sh) - bsi
                d_val = compute_2d_pair_boundary_distance(
                    si, sj, shift_b=rel_sh, n_curve_pts=256
                )
                if d_val < min_pair_dist:
                    min_pair_dist = d_val
                if d_val < 0.0 and (-d_val) > max_ov:
                    max_ov = -d_val
                if not allow_void_overlap and (
                    d_val < d_target - check_tol or d_val < -check_tol
                ):
                    violating_set.add((min(id_i, id_j), max(id_i, id_j)))

    # Non-self clearance against SYMMETRIC reflected copies when mirror_across_symmetric=True
    if mirror_across_symmetric and not allow_void_overlap:
        sym_bounds = [b for b in boundaries if b.type == BoundaryType.SYMMETRIC]
        for b in sym_bounds:
            for j in range(n):
                sj = shape_list[j]
                if not hasattr(sj, "reflected_across_boundary"):
                    continue
                sj_ref = sj.reflected_across_boundary(b)
                id_j = int(getattr(sj, "index", j))
                for i in range(n):
                    if i == j:
                        continue
                    si = shape_list[i]
                    id_i = int(getattr(si, "index", i))
                    for sh in shifts:
                        rel_sh = sh - base_shifts[i]
                        lower_d = (
                            float(np.linalg.norm(wrapped_centers[i] - (sj_ref.center + sh)))
                            - radii[i]
                            - radii[j]
                        )
                        if lower_d > max(d_target + check_tol, min_pair_dist):
                            continue
                        d_val = compute_2d_pair_boundary_distance(
                            si, sj_ref, shift_b=rel_sh, n_curve_pts=256
                        )
                        if d_val < min_pair_dist:
                            min_pair_dist = d_val
                        if d_val < 0.0 and (-d_val) > max_ov:
                            max_ov = -d_val
                        if d_val < d_target - check_tol:
                            violating_set.add((min(id_i, id_j), max(id_i, id_j)))

    # 2. Boundary clearance & violations across FINITE and SYMMETRIC boundaries
    eff_wall_clear = (
        float(wall_clearance) if wall_clearance is not None else 0.5 * d_target
    )
    min_bnd_dist = math.inf
    max_bnd_viol = 0.0

    non_periodic_bounds = [
        b for b in boundaries if b.type in (BoundaryType.FINITE, BoundaryType.SYMMETRIC)
    ]
    for i in range(n):
        si = shape_list[i]
        wci = wrapped_centers[i]
        for b in non_periodic_bounds:
            sd_b = _signed_distance_shape_to_boundary_2d(
                si, wci, b, rve_poly, rve_is_convex, has_periodic
            )
            if sd_b < min_bnd_dist:
                min_bnd_dist = sd_b

            if b.type == BoundaryType.FINITE:
                if (not check_wall_containment) or allow_wall_clipping:
                    continue
                if sd_b < eff_wall_clear - check_tol:
                    max_bnd_viol = max(max_bnd_viol, eff_wall_clear - sd_b)
            elif b.type == BoundaryType.SYMMETRIC:
                if mirror_across_symmetric:
                    continue
                if _is_circle_shape(si):
                    center_sd = float(b.get_signed_distance(wci))
                    if abs(center_sd) <= max(check_tol, 1e-9 * avg_r):
                        continue
                req_sym = max(eff_wall_clear, 0.5 * d_target)
                if sd_b < req_sym - check_tol:
                    max_bnd_viol = max(max_bnd_viol, req_sym - sd_b)

    # 3. Area fraction
    if (
        (allow_void_overlap or allow_wall_clipping or mirror_across_symmetric)
        and all(not _is_circle_shape(s) for s in shape_list)
    ):
        area_frac = _VoidUnionEvaluator2D(
            shape_list,
            boundaries,
            mirror_across_symmetric=mirror_across_symmetric,
            num_qmc_points=8192,
        ).evaluate(1.0)
    else:
        area_frac = (
            float(sum(_shape_area(s) for s in shape_list)) / rve_area
            if rve_area > 0.0
            else 0.0
        )

    violating_tuple = tuple(sorted(violating_set))
    if allow_void_overlap:
        pairwise_ok = True
    else:
        pairwise_ok = (
            violating_tuple == ()
            and max_ov <= check_tol
            and (
                min_pair_dist >= d_target - check_tol
                if (n >= 2 or has_periodic)
                else True
            )
        )

    passed = bool(pairwise_ok and max_bnd_viol <= check_tol)
    return ClearanceReport2D(
        passed=passed,
        num_shapes=n,
        min_distance_target=d_target,
        min_pairwise_distance=min_pair_dist,
        min_boundary_distance=min_bnd_dist,
        max_overlap=max_ov,
        max_boundary_violation=max_bnd_viol,
        violating_pairs=violating_tuple,
        area_fraction=area_frac,
    )


# ---------------------------------------------------------------------------
# Shared Domain & RSA Placement Utilities
# ---------------------------------------------------------------------------


def _resolve_boundary_types_2d(
    boundary_type: Union[BoundaryType, Sequence[BoundaryType]], num_edges: int
) -> List[BoundaryType]:
    if isinstance(boundary_type, BoundaryType):
        return [boundary_type for _ in range(num_edges)]
    btypes = list(boundary_type)
    if len(btypes) != num_edges:
        raise ValueError(f"Expected {num_edges} boundary types, got {len(btypes)}.")
    if not all(isinstance(bt, BoundaryType) for bt in btypes):
        raise ValueError("All boundary_type entries must be BoundaryType instances.")
    return btypes


def _build_boundary_chain_2d(
    points: Sequence[np.ndarray], boundary_types: Sequence[BoundaryType]
) -> List[LinearBoundary]:
    n = len(points)
    boundaries: List[LinearBoundary] = []
    for i in range(n):
        p0 = np.asarray(points[i], dtype=np.float64)
        p1 = np.asarray(points[(i + 1) % n], dtype=np.float64)
        b = LinearBoundary([p0, p1], [i, (i + 1) % n], boundary_types[i])
        b.index = i
        boundaries.append(b)
    for i in range(n):
        for j in range(i + 1, n):
            if boundaries[i].is_pair(boundaries[j]):
                boundaries[i].pair = boundaries[j]
                boundaries[j].pair = boundaries[i]
                if (
                    boundaries[i].type == BoundaryType.PERIODIC
                    or boundaries[j].type == BoundaryType.PERIODIC
                ) and boundaries[i].type != boundaries[j].type:
                    raise ValueError(
                        "One boundary of a pair was periodic but the other was not."
                    )
    return boundaries


def _rsa_seed_poses_2d(
    sections: Sequence[CrossSection2D],
    boundaries: Sequence[LinearBoundary],
    rng: np.random.Generator,
    *,
    enforce_finite_walls: bool = True,
    enforce_symmetric_walls: bool = True,
    n_candidates: int = 160,
) -> List[Tuple[np.ndarray, float]]:
    """Largest-first clearance-maximizing RSA pose seeding inside any simple 2D polygon."""
    n = len(sections)
    if n == 0:
        return []

    rve_verts = _boundary_polygon_vertices(boundaries)
    rve_is_convex = _is_convex_ccw_polygon(rve_verts)
    tris, areas = _triangulate_ccw_polygon_2d(rve_verts)
    probs = areas / max(float(np.sum(areas)), 1e-30)
    shifts = _extract_periodic_shifts(boundaries, max_ring=1)

    active_walls = []
    for b in boundaries:
        if b.type == BoundaryType.FINITE and enforce_finite_walls:
            active_walls.append(b)
        elif b.type == BoundaryType.SYMMETRIC and enforce_symmetric_walls:
            active_walls.append(b)

    poses: List[Optional[Tuple[np.ndarray, float]]] = [None] * n
    placed: List[Tuple[np.ndarray, float]] = []  # (center, bounding_r)
    order = sorted(range(n), key=lambda idx: -sections[idx].area)

    for idx in order:
        br = sections[idx].bounding_radius
        tri_choices = rng.choice(len(tris), size=n_candidates, p=probs)
        sr1 = np.sqrt(rng.random(n_candidates))
        r2 = rng.random(n_candidates)
        tv = rve_verts[tris[tri_choices]]
        cand_pts = (
            (1.0 - sr1)[:, np.newaxis] * tv[:, 0, :]
            + (sr1 * (1.0 - r2))[:, np.newaxis] * tv[:, 1, :]
            + (sr1 * r2)[:, np.newaxis] * tv[:, 2, :]
        )

        best_pt = cand_pts[0]
        best_score = -math.inf
        for pt in cand_pts:
            score = math.inf
            for p_prev, r_prev in placed:
                for sh in shifts:
                    d_c = float(np.linalg.norm(pt - (p_prev + sh))) - (r_prev + br)
                    if d_c < score:
                        score = d_c
            if active_walls:
                if rve_is_convex:
                    for b in active_walls:
                        sd = float(b.get_signed_distance(pt)) - br
                        if sd < score:
                            score = sd
                else:
                    for b in active_walls:
                        db = float(b.get_distance_to_fiber(pt)) - br
                        if db < score:
                            score = db
            if score > best_score:
                best_score = score
                best_pt = pt

        w_pt = _wrap_point_in_boundaries(best_pt, boundaries)
        ang = float(rng.uniform(0.0, 2.0 * math.pi))
        poses[idx] = (w_pt, ang)
        placed.append((w_pt, br))

    return [p for p in poses if p is not None]


# ---------------------------------------------------------------------------
# High-Level Facade: IrregularParticleRVE2D
# ---------------------------------------------------------------------------


class IrregularParticleRVE2D:
    """High-level 2D RVE facade for irregular solid particles and optional matrix pores."""

    def __init__(self) -> None:
        self.particles: List[IrregularParticle2D] = []
        self.pores: List[IrregularVoid2D] = []
        self.boundaries: List[LinearBoundary] = []
        self.rve_dims: List[float] = []
        self.area_fraction: float = 0.0
        self.void_area_fraction: float = 0.0
        self.packing_result: Optional[ShapedPackingResult2D] = None
        self._allow_pore_overlap: bool = False
        self._avoid_particles: bool = True

    @property
    def fibers(self) -> List[IrregularParticle2D]:
        """Read-only alias returning ``self.particles`` for ``fiber_matrix.analysis`` compatibility."""
        return self.particles

    @staticmethod
    def _build_particle_sections(
        num_particles: Optional[int],
        *,
        equivalent_radius: float,
        shape_descriptors: Optional[Sequence[ParticleShapeDescriptor2D]],
        sections: Optional[Sequence[CrossSection2D]],
        aspect_ratio: float,
        roughness: float,
        lobe_modes: int,
        angularity: float,
        is_polygonal: bool,
        corner_radius: float,
        n_ctrl: int,
        rng: np.random.Generator,
    ) -> Tuple[List[CrossSection2D], List[Optional[ParticleShapeDescriptor2D]]]:
        if sections is not None:
            sec_list = list(sections)
            if not sec_list:
                raise ValueError("sections cannot be empty.")
            if not all(isinstance(s, CrossSection2D) for s in sec_list):
                raise ValueError("All elements of sections must be CrossSection2D instances.")
            if num_particles is not None and int(num_particles) != len(sec_list):
                raise ValueError(
                    f"num_particles ({num_particles}) does not match len(sections) ({len(sec_list)})."
                )
            return sec_list, [None] * len(sec_list)

        if shape_descriptors is not None:
            desc_raw = list(shape_descriptors)
            if not desc_raw:
                raise ValueError("shape_descriptors cannot be empty.")
            if num_particles is not None and int(num_particles) != len(desc_raw):
                raise ValueError(
                    f"num_particles ({num_particles}) does not match "
                    f"len(shape_descriptors) ({len(desc_raw)})."
                )
            resolved_descs: List[Optional[ParticleShapeDescriptor2D]] = []
            built_secs: List[CrossSection2D] = []
            for idx, d in enumerate(desc_raw):
                if not isinstance(d, ParticleShapeDescriptor2D):
                    raise ValueError(
                        "All shape_descriptors must be ParticleShapeDescriptor2D instances, "
                        f"got {type(d).__name__}."
                    )
                if d.seed is None:
                    sub_seed = int(rng.integers(0, 2**24)) * 1024 + idx + 17
                    d_use = ParticleShapeDescriptor2D(
                        equivalent_radius=d.equivalent_radius,
                        aspect_ratio=d.aspect_ratio,
                        roughness=d.roughness,
                        lobe_modes=d.lobe_modes,
                        lobe_amplitudes=d.lobe_amplitudes,
                        angularity=d.angularity,
                        n_ctrl=d.n_ctrl,
                        is_polygonal=d.is_polygonal,
                        corner_radius=d.corner_radius,
                        seed=sub_seed,
                    )
                else:
                    d_use = d
                resolved_descs.append(d_use)
                built_secs.append(generate_irregular_particle_2d(d_use))
            return built_secs, resolved_descs

        if (
            num_particles is None
            or isinstance(num_particles, (bool, np.bool_))
            or int(num_particles) < 1
        ):
            raise ValueError(
                f"num_particles must be an integer >= 1, got {num_particles!r}."
            )
        n = int(num_particles)
        eff_n_ctrl = (
            max(3, int(n_ctrl))
            if is_polygonal
            else max(int(n_ctrl), 8, 2 * int(lobe_modes))
        )
        descs: List[Optional[ParticleShapeDescriptor2D]] = []
        secs: List[CrossSection2D] = []
        for idx in range(n):
            sub_seed = int(rng.integers(0, 2**24)) * 1024 + idx + 17
            d = ParticleShapeDescriptor2D(
                equivalent_radius=equivalent_radius,
                aspect_ratio=aspect_ratio,
                roughness=roughness,
                lobe_modes=lobe_modes,
                angularity=angularity,
                n_ctrl=eff_n_ctrl,
                is_polygonal=is_polygonal,
                corner_radius=corner_radius,
                seed=sub_seed,
            )
            descs.append(d)
            secs.append(generate_irregular_particle_2d(d))
        return secs, descs

    def initialize_rectangle_rve(
        self,
        num_particles: Optional[int] = None,
        vf: float = 0.40,
        equivalent_radius: float = 1.0,
        *,
        rve_aspect_ratio: float = 1.0,
        fixed_height: Optional[float] = None,
        box_dims: Optional[Sequence[float]] = None,
        boundary_type: Union[BoundaryType, Sequence[BoundaryType]] = BoundaryType.PERIODIC,
        shape_descriptors: Optional[Sequence[ParticleShapeDescriptor2D]] = None,
        sections: Optional[Sequence[CrossSection2D]] = None,
        aspect_ratio: float = 1.30,
        roughness: float = 0.22,
        lobe_modes: int = 5,
        angularity: float = 0.25,
        is_polygonal: bool = False,
        corner_radius: float = 0.0,
        n_ctrl: int = 32,
        seed: Optional[int] = None,
    ) -> List[float]:
        """Initialize a rectangular 2D RVE populated with irregular solid particles."""
        rng = (
            np.random.default_rng(int(seed))
            if seed is not None
            else np.random.default_rng(int(np.random.randint(0, 2**31 - 1)))
        )
        sec_list, desc_list = self._build_particle_sections(
            num_particles,
            equivalent_radius=equivalent_radius,
            shape_descriptors=shape_descriptors,
            sections=sections,
            aspect_ratio=aspect_ratio,
            roughness=roughness,
            lobe_modes=lobe_modes,
            angularity=angularity,
            is_polygonal=is_polygonal,
            corner_radius=corner_radius,
            n_ctrl=n_ctrl,
            rng=rng,
        )
        total_area = float(sum(s.area for s in sec_list))

        if box_dims is not None:
            dims_arr = np.asarray(box_dims, dtype=np.float64)
            if dims_arr.shape != (2,) or not np.all(np.isfinite(dims_arr)) or np.any(dims_arr <= 0.0):
                raise ValueError(
                    f"box_dims must be 2 strictly positive finite values, got {box_dims!r}."
                )
            w, h = float(dims_arr[0]), float(dims_arr[1])
            if total_area >= w * h:
                raise ValueError(
                    f"Total particle area ({total_area:.6g}) must be strictly less than "
                    f"box_dims area ({w * h:.6g})."
                )
        else:
            if isinstance(vf, (bool, np.bool_)) or not math.isfinite(float(vf)) or not (0.0 < float(vf) < 1.0):
                raise ValueError(f"vf must lie strictly in (0, 1), got {vf!r}.")
            rve_area = total_area / float(vf)
            if fixed_height is None:
                if float(rve_aspect_ratio) <= 0.0 or not math.isfinite(float(rve_aspect_ratio)):
                    raise ValueError("rve_aspect_ratio must be finite and > 0.")
                h = math.sqrt(rve_area / float(rve_aspect_ratio))
            else:
                if float(fixed_height) <= 0.0 or not math.isfinite(float(fixed_height)):
                    raise ValueError("fixed_height must be finite and > 0.")
                h = float(fixed_height)
            w = rve_area / h

        self.rve_dims = [w, h]
        pts = [
            np.array([0.0, 0.0]),
            np.array([w, 0.0]),
            np.array([w, h]),
            np.array([0.0, h]),
        ]
        btypes = _resolve_boundary_types_2d(boundary_type, 4)
        self.boundaries = _build_boundary_chain_2d(pts, btypes)
        poses = _rsa_seed_poses_2d(sec_list, self.boundaries, rng)
        self.particles = [
            IrregularParticle2D(
                index=i,
                center=poses[i][0],
                angle=poses[i][1],
                section=sec_list[i],
                descriptor=desc_list[i],
            )
            for i in range(len(sec_list))
        ]
        self.pores = []
        self.area_fraction = total_area / (w * h)
        self.void_area_fraction = 0.0
        self.packing_result = None
        return self.rve_dims

    def initialize_hexagonal_rve(
        self,
        num_particles: Optional[int] = None,
        vf: float = 0.40,
        equivalent_radius: float = 1.0,
        *,
        side_length: Optional[float] = None,
        boundary_type: Union[BoundaryType, Sequence[BoundaryType]] = BoundaryType.PERIODIC,
        shape_descriptors: Optional[Sequence[ParticleShapeDescriptor2D]] = None,
        sections: Optional[Sequence[CrossSection2D]] = None,
        aspect_ratio: float = 1.30,
        roughness: float = 0.22,
        lobe_modes: int = 5,
        angularity: float = 0.25,
        is_polygonal: bool = False,
        corner_radius: float = 0.0,
        n_ctrl: int = 32,
        seed: Optional[int] = None,
    ) -> List[float]:
        """Initialize a regular hexagonal 2D RVE populated with irregular solid particles."""
        rng = (
            np.random.default_rng(int(seed))
            if seed is not None
            else np.random.default_rng(int(np.random.randint(0, 2**31 - 1)))
        )
        sec_list, desc_list = self._build_particle_sections(
            num_particles,
            equivalent_radius=equivalent_radius,
            shape_descriptors=shape_descriptors,
            sections=sections,
            aspect_ratio=aspect_ratio,
            roughness=roughness,
            lobe_modes=lobe_modes,
            angularity=angularity,
            is_polygonal=is_polygonal,
            corner_radius=corner_radius,
            n_ctrl=n_ctrl,
            rng=rng,
        )
        total_area = float(sum(s.area for s in sec_list))

        if side_length is not None:
            s = float(side_length)
            if isinstance(side_length, (bool, np.bool_)) or not math.isfinite(s) or s <= 0.0:
                raise ValueError(f"side_length must be finite and > 0, got {side_length!r}.")
            rve_area = 1.5 * math.sqrt(3.0) * s * s
            if total_area >= rve_area:
                raise ValueError("Total particle area exceeds hexagonal RVE area.")
        else:
            if isinstance(vf, (bool, np.bool_)) or not math.isfinite(float(vf)) or not (0.0 < float(vf) < 1.0):
                raise ValueError(f"vf must lie strictly in (0, 1), got {vf!r}.")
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
        btypes = _resolve_boundary_types_2d(boundary_type, 6)
        self.boundaries = _build_boundary_chain_2d(pts, btypes)
        poses = _rsa_seed_poses_2d(sec_list, self.boundaries, rng)
        self.particles = [
            IrregularParticle2D(
                index=i,
                center=poses[i][0],
                angle=poses[i][1],
                section=sec_list[i],
                descriptor=desc_list[i],
            )
            for i in range(len(sec_list))
        ]
        self.pores = []
        self.area_fraction = total_area / rve_area
        self.void_area_fraction = 0.0
        self.packing_result = None
        return self.rve_dims

    def initialize_polygon_rve(
        self,
        vertices: Sequence[Sequence[float]],
        num_particles: Optional[int] = 1,
        vf: Optional[float] = 0.35,
        equivalent_radius: float = 1.0,
        *,
        boundary_type: Union[BoundaryType, Sequence[BoundaryType]] = BoundaryType.FINITE,
        shape_descriptors: Optional[Sequence[ParticleShapeDescriptor2D]] = None,
        sections: Optional[Sequence[CrossSection2D]] = None,
        aspect_ratio: float = 1.30,
        roughness: float = 0.22,
        lobe_modes: int = 5,
        angularity: float = 0.25,
        is_polygonal: bool = False,
        corner_radius: float = 0.0,
        n_ctrl: int = 32,
        seed: Optional[int] = None,
    ) -> List[float]:
        """Initialize a general (convex or non-convex) simple polygon 2D RVE."""
        pts = [np.asarray(v, dtype=np.float64).copy() for v in vertices]
        if len(pts) < 3:
            raise ValueError("Polygon RVE requires at least 3 vertices.")
        if any(p.shape != (2,) or not np.all(np.isfinite(p)) for p in pts):
            raise ValueError("Each polygon vertex must be a finite 2D coordinate [x, y].")

        n_pts = len(pts)
        btypes = _resolve_boundary_types_2d(boundary_type, n_pts)
        arr_raw = np.asarray(pts, dtype=np.float64)
        signed_area, centroid = _polygon_signed_area_and_centroid(arr_raw)
        if abs(signed_area) <= 1e-18:
            raise ValueError("Polygon vertices enclose zero area.")
        if signed_area < 0.0:
            pts = [pts[0]] + list(reversed(pts[1:]))
            btypes = list(reversed(btypes))
            signed_area = -signed_area
            arr_raw = np.asarray(pts, dtype=np.float64)
            _, centroid = _polygon_signed_area_and_centroid(arr_raw)
        if not _is_simple_polygon(arr_raw):
            raise ValueError("Polygon RVE vertices must form a simple non-self-intersecting polygon.")

        rng = (
            np.random.default_rng(int(seed))
            if seed is not None
            else np.random.default_rng(int(np.random.randint(0, 2**31 - 1)))
        )
        eff_num = (
            None
            if (shape_descriptors is not None or sections is not None)
            and num_particles == 1
            and (
                (shape_descriptors is not None and len(shape_descriptors) != 1)
                or (sections is not None and len(sections) != 1)
            )
            else num_particles
        )
        sec_list, desc_list = self._build_particle_sections(
            eff_num,
            equivalent_radius=equivalent_radius,
            shape_descriptors=shape_descriptors,
            sections=sections,
            aspect_ratio=aspect_ratio,
            roughness=roughness,
            lobe_modes=lobe_modes,
            angularity=angularity,
            is_polygonal=is_polygonal,
            corner_radius=corner_radius,
            n_ctrl=n_ctrl,
            rng=rng,
        )
        total_area = float(sum(s.area for s in sec_list))

        if vf is not None:
            if isinstance(vf, (bool, np.bool_)) or not math.isfinite(float(vf)) or not (0.0 < float(vf) < 1.0):
                raise ValueError(f"vf must lie strictly in (0, 1), got {vf!r}.")
            rve_area = total_area / float(vf)
            scale = math.sqrt(rve_area / signed_area)
            pts = [centroid + scale * (p - centroid) for p in pts]
        else:
            rve_area = signed_area

        arr_pts = np.asarray(pts, dtype=np.float64)
        extents = arr_pts.max(axis=0) - arr_pts.min(axis=0)
        self.rve_dims = [float(extents[0]), float(extents[1])]
        self.boundaries = _build_boundary_chain_2d(pts, btypes)
        poses = _rsa_seed_poses_2d(sec_list, self.boundaries, rng)
        self.particles = [
            IrregularParticle2D(
                index=i,
                center=poses[i][0],
                angle=poses[i][1],
                section=sec_list[i],
                descriptor=desc_list[i],
            )
            for i in range(len(sec_list))
        ]
        self.pores = []
        self.area_fraction = total_area / rve_area if rve_area > 0.0 else 0.0
        self.void_area_fraction = 0.0
        self.packing_result = None
        return self.rve_dims

    def solve(
        self,
        *,
        min_distance: Optional[float] = None,
        min_spacing_ratio: float = 0.0,
        wall_clearance: Optional[float] = None,
        max_iterations: int = 1500,
        n_contour_pts: int = 56,
        seed: Optional[int] = None,
    ) -> ShapedPackingResult2D:
        """Relax ``(x, y, theta)`` poses of irregular particles to enforce ``min_distance``."""
        if not self.boundaries:
            raise ValueError("Initialize RVE domain before calling solve().")
        if (
            isinstance(min_spacing_ratio, (bool, np.bool_))
            or not math.isfinite(float(min_spacing_ratio))
            or float(min_spacing_ratio) < 0.0
        ):
            raise ValueError(
                f"min_spacing_ratio must be finite and >= 0, got {min_spacing_ratio!r}."
            )
        if min_distance is not None:
            if (
                isinstance(min_distance, (bool, np.bool_))
                or not math.isfinite(float(min_distance))
                or float(min_distance) < 0.0
            ):
                raise ValueError(
                    f"min_distance must be finite and >= 0, got {min_distance!r}."
                )

        if not self.particles:
            res = ShapedPackingResult2D(
                converged=True,
                iterations=0,
                max_penetration=0.0,
                max_boundary_violation=0.0,
                area_fraction=0.0,
                min_clearance=math.inf,
                overlapping_pairs=0,
                passed=True,
            )
            self.packing_result = res
            return res

        mean_eq_r = float(np.mean([p.equivalent_radius for p in self.particles]))
        eff_gap = (
            max(float(min_distance), float(min_spacing_ratio) * 2.0 * mean_eq_r)
            if min_distance is not None
            else float(min_spacing_ratio) * 2.0 * mean_eq_r
        )

        rng = (
            np.random.default_rng(int(seed))
            if seed is not None
            else np.random.default_rng(int(np.random.randint(0, 2**31 - 1)))
        )

        solver = ShapedFiberPackingSolver2D(n_contour_pts=int(n_contour_pts))
        best_poses = [(p.center.copy(), p.angle) for p in self.particles]
        best_res: Optional[ShapedPackingResult2D] = None
        best_score = math.inf
        total_iters = 0

        for attempt in range(3):
            if attempt > 0:
                new_poses = _rsa_seed_poses_2d(
                    [p.section for p in self.particles],
                    self.boundaries,
                    rng,
                )
                for p, (c_new, a_new) in zip(self.particles, new_poses):
                    p.center = c_new
                    p.angle = a_new

            sub_seed = int(rng.integers(0, 2**31 - 1))
            res = solver.solve(
                self.particles,
                self.boundaries,
                min_distance=eff_gap,
                wall_clearance=wall_clearance,
                max_iterations=int(max_iterations),
                seed=sub_seed,
            )
            total_iters += res.iterations
            score = max(res.max_penetration, res.max_boundary_violation)
            if res.converged:
                best_poses = [(p.center.copy(), p.angle) for p in self.particles]
                best_res = res
                break
            if score < best_score:
                best_score = score
                best_poses = [(p.center.copy(), p.angle) for p in self.particles]
                best_res = res

        for p, (c_best, a_best) in zip(self.particles, best_poses):
            p.center = c_best
            p.angle = a_best

        assert best_res is not None
        # Verify exact continuous clearance; if a sharp secondary lobe needs polish, run dense polish
        if best_res.converged:
            rep = compute_2d_packing_clearance(
                self.particles,
                self.boundaries,
                min_distance=eff_gap,
                wall_clearance=wall_clearance,
            )
            if not rep.passed:
                polish_solver = ShapedFiberPackingSolver2D(
                    n_contour_pts=max(96, int(n_contour_pts))
                )
                polish_res = polish_solver.solve(
                    self.particles,
                    self.boundaries,
                    min_distance=eff_gap + max(5e-4 * mean_eq_r, 3e-3 * eff_gap),
                    wall_clearance=(
                        None
                        if wall_clearance is None
                        else float(wall_clearance) + 2e-4 * mean_eq_r
                    ),
                    max_iterations=350,
                    seed=int(rng.integers(0, 2**31 - 1)),
                )
                total_iters += polish_res.iterations
                rep2 = compute_2d_packing_clearance(
                    self.particles,
                    self.boundaries,
                    min_distance=eff_gap,
                    wall_clearance=wall_clearance,
                )
                best_res = ShapedPackingResult2D(
                    converged=rep2.passed,
                    iterations=total_iters,
                    max_penetration=rep2.max_overlap,
                    max_boundary_violation=rep2.max_boundary_violation,
                    area_fraction=best_res.area_fraction,
                    min_clearance=rep2.min_pairwise_distance,
                    overlapping_pairs=len(rep2.violating_pairs),
                    passed=rep2.passed,
                )

        self.packing_result = best_res
        self.area_fraction = best_res.area_fraction
        return best_res

    def insert_pores(
        self,
        num_pores: int,
        void_vf: float = 0.05,
        *,
        min_distance: float = 0.0,
        shape_descriptors: Optional[Sequence[VoidShapeDescriptor2D]] = None,
        roughness: float = 0.18,
        aspect_ratio: float = 1.25,
        allow_pore_overlap: bool = False,
        avoid_particles: bool = True,
        wall_clearance: Optional[float] = None,
        iterations_max: int = 600,
        seed: Optional[int] = None,
    ) -> Pore2DInsertionResult:
        """Insert irregular 2D pores into the matrix around packed solid particles."""
        if not self.boundaries:
            raise ValueError("Initialize RVE domain before calling insert_pores().")

        rng = (
            np.random.default_rng(int(seed))
            if seed is not None
            else np.random.default_rng(int(np.random.randint(0, 2**31 - 1)))
        )
        if shape_descriptors is None:
            n_p = int(num_pores)
            if isinstance(num_pores, (bool, np.bool_)) or n_p < 1:
                raise ValueError(f"num_pores must be >= 1, got {num_pores!r}.")
            descs: Optional[Sequence[VoidShapeDescriptor2D]] = [
                VoidShapeDescriptor2D(
                    equivalent_radius=1.0,
                    aspect_ratio=aspect_ratio,
                    roughness=roughness,
                    seed=int(rng.integers(0, 2**24)) * 1024 + i + 31,
                )
                for i in range(n_p)
            ]
        else:
            descs = shape_descriptors

        res = insert_pores_2d(
            boundaries=self.boundaries,
            fibers=self.particles if avoid_particles else (),
            num_pores=num_pores,
            void_vf=void_vf,
            shape_descriptors=descs,
            roughness=roughness,
            aspect_ratio=aspect_ratio,
            allow_pore_overlap=allow_pore_overlap,
            avoid_fibers=avoid_particles,
            min_distance=min_distance,
            wall_clearance=wall_clearance,
            iterations_max=iterations_max,
            seed=int(rng.integers(0, 2**31 - 1)),
        )
        self.pores = [
            p
            if isinstance(p, IrregularVoid2D)
            else IrregularVoid2D(p.index, p.center, p.angle, p.contour)
            for p in res.pores
        ]
        self.void_area_fraction = float(res.realized_void_vf)
        self._allow_pore_overlap = bool(allow_pore_overlap)
        self._avoid_particles = bool(avoid_particles)
        return res

    def verify(
        self,
        *,
        min_distance: float = 0.0,
        wall_clearance: Optional[float] = None,
        tol: Optional[float] = None,
    ) -> ClearanceReport2D:
        """Independently verify exact inter-particle (and matrix pore) boundary clearances."""
        if self.pores and self._avoid_particles and not self._allow_pore_overlap:
            combined: List[Any] = []
            for idx, item in enumerate(list(self.particles) + list(self.pores)):
                combined.append(item)
            return compute_2d_packing_clearance(
                combined,
                self.boundaries,
                min_distance=min_distance,
                wall_clearance=wall_clearance,
                tol=tol,
            )
        return compute_2d_packing_clearance(
            self.particles,
            self.boundaries,
            min_distance=min_distance,
            wall_clearance=wall_clearance,
            tol=tol,
        )

    def create_mesh(
        self,
        mesh_name: str = "IrregularParticleRVE2D",
        *,
        mesh_size_factor: Optional[float] = None,
        mesh_controls: Optional[Any] = None,
        check_periodicity: bool = True,
        inclusion_group_name: str = "Particles",
        interface_group: bool = False,
        void_boundary_group: bool = True,
        visualize_gui: bool = False,
        verbose: bool = False,
    ) -> "IrregularMesh2DResult":
        """Generate a conforming 2D finite element mesh via :class:`IrregularMesher2D`."""
        if not self.boundaries:
            raise ValueError("Initialize RVE domain before calling create_mesh().")
        from fiber_matrix.meshing.irregular_mesher_2d import IrregularMesher2D

        return IrregularMesher2D(mesh_name=mesh_name).create_mesh(
            particles=self.particles,
            boundaries=self.boundaries,
            voids=self.pores,
            mesh_size_factor=mesh_size_factor,
            mesh_controls=mesh_controls,
            check_periodicity=check_periodicity,
            inclusion_group_name=inclusion_group_name,
            interface_group=interface_group,
            void_boundary_group=void_boundary_group,
            visualize_gui=visualize_gui,
            verbose=verbose,
        )


# ---------------------------------------------------------------------------
# High-Level Facade: VoidPackingRVE2D
# ---------------------------------------------------------------------------


class VoidPackingRVE2D:
    """High-level 2D RVE facade for porous matrix RVEs with irregular 2D void cavities."""

    def __init__(self) -> None:
        self.voids: List[IrregularVoid2D] = []
        self.boundaries: List[LinearBoundary] = []
        self.rve_dims: List[float] = []
        self.target_void_vf: float = 0.0
        self.estimated_void_vf: float = 0.0
        self.allow_void_overlap: bool = False
        self.wall_clearance: Optional[float] = 0.0
        self.mirror_across_symmetric: bool = False
        self.last_result: Optional[Pore2DInsertionResult] = None

    @property
    def pores(self) -> List[IrregularVoid2D]:
        """Alias returning ``self.voids``."""
        return self.voids

    @staticmethod
    def _validate_void_options(
        void_vf: Optional[float],
        wall_clearance: Optional[float],
    ) -> None:
        if void_vf is not None:
            if (
                isinstance(void_vf, (bool, np.bool_))
                or not math.isfinite(float(void_vf))
                or not (0.0 < float(void_vf) < 1.0)
            ):
                raise ValueError(
                    f"void_vf must lie strictly in (0, 1), got {void_vf!r}."
                )
        if wall_clearance is not None:
            if (
                isinstance(wall_clearance, (bool, np.bool_))
                or not math.isfinite(float(wall_clearance))
                or float(wall_clearance) < 0.0
            ):
                raise ValueError(
                    f"wall_clearance must be finite >= 0 or None, got {wall_clearance!r}."
                )

    @staticmethod
    def _build_void_contours(
        num_voids: Optional[int],
        *,
        equivalent_radius: float,
        shape_descriptors: Optional[Sequence[ParticleShapeDescriptor2D]],
        contours: Optional[Sequence[CrossSection2D]],
        aspect_ratio: float,
        roughness: float,
        lobe_modes: int,
        angularity: float,
        is_polygonal: bool,
        corner_radius: float,
        n_ctrl: int,
        rng: np.random.Generator,
    ) -> Tuple[List[CrossSection2D], List[Optional[ParticleShapeDescriptor2D]]]:
        if contours is not None:
            c_list = list(contours)
            if not c_list:
                raise ValueError("contours cannot be empty.")
            if not all(isinstance(c, CrossSection2D) for c in c_list):
                raise ValueError("All elements of contours must be CrossSection2D instances.")
            if num_voids is not None and int(num_voids) != len(c_list):
                raise ValueError(
                    f"num_voids ({num_voids}) does not match len(contours) ({len(c_list)})."
                )
            return c_list, [None] * len(c_list)

        if shape_descriptors is not None:
            d_raw = list(shape_descriptors)
            if not d_raw:
                raise ValueError("shape_descriptors cannot be empty.")
            if num_voids is not None and int(num_voids) != len(d_raw):
                raise ValueError(
                    f"num_voids ({num_voids}) does not match "
                    f"len(shape_descriptors) ({len(d_raw)})."
                )
            res_d: List[Optional[ParticleShapeDescriptor2D]] = []
            res_c: List[CrossSection2D] = []
            for idx, d in enumerate(d_raw):
                if not isinstance(d, ParticleShapeDescriptor2D):
                    raise ValueError(
                        "All shape_descriptors must be VoidShapeDescriptor2D or "
                        f"ParticleShapeDescriptor2D, got {type(d).__name__}."
                    )
                if d.seed is None:
                    sub_seed = int(rng.integers(0, 2**24)) * 1024 + idx + 17
                    d_use: ParticleShapeDescriptor2D = VoidShapeDescriptor2D(
                        equivalent_radius=d.equivalent_radius,
                        aspect_ratio=d.aspect_ratio,
                        roughness=d.roughness,
                        lobe_modes=d.lobe_modes,
                        lobe_amplitudes=d.lobe_amplitudes,
                        angularity=d.angularity,
                        n_ctrl=d.n_ctrl,
                        is_polygonal=d.is_polygonal,
                        corner_radius=d.corner_radius,
                        seed=sub_seed,
                    )
                else:
                    d_use = d
                res_d.append(d_use)
                res_c.append(generate_irregular_void_2d(d_use))
            return res_c, res_d

        if (
            num_voids is None
            or isinstance(num_voids, (bool, np.bool_))
            or int(num_voids) < 1
        ):
            raise ValueError(f"num_voids must be an integer >= 1, got {num_voids!r}.")
        n = int(num_voids)
        eff_n_ctrl = (
            max(3, int(n_ctrl))
            if is_polygonal
            else max(int(n_ctrl), 8, 2 * int(lobe_modes))
        )
        descs: List[Optional[ParticleShapeDescriptor2D]] = []
        secs: List[CrossSection2D] = []
        for idx in range(n):
            sub_seed = int(rng.integers(0, 2**24)) * 1024 + idx + 17
            d = VoidShapeDescriptor2D(
                equivalent_radius=equivalent_radius,
                aspect_ratio=aspect_ratio,
                roughness=roughness,
                lobe_modes=lobe_modes,
                angularity=angularity,
                n_ctrl=eff_n_ctrl,
                is_polygonal=is_polygonal,
                corner_radius=corner_radius,
                seed=sub_seed,
            )
            descs.append(d)
            secs.append(generate_irregular_void_2d(d))
        return secs, descs

    def initialize_rectangle_rve(
        self,
        num_voids: Optional[int] = None,
        void_vf: float = 0.10,
        equivalent_radius: float = 1.0,
        *,
        rve_aspect_ratio: float = 1.0,
        fixed_height: Optional[float] = None,
        box_dims: Optional[Sequence[float]] = None,
        boundary_type: Union[BoundaryType, Sequence[BoundaryType]] = BoundaryType.PERIODIC,
        shape_descriptors: Optional[Sequence[ParticleShapeDescriptor2D]] = None,
        contours: Optional[Sequence[CrossSection2D]] = None,
        aspect_ratio: float = 1.25,
        roughness: float = 0.18,
        lobe_modes: int = 5,
        angularity: float = 0.20,
        is_polygonal: bool = False,
        corner_radius: float = 0.0,
        n_ctrl: int = 32,
        allow_void_overlap: bool = False,
        wall_clearance: Optional[float] = 0.0,
        mirror_across_symmetric: bool = False,
        seed: Optional[int] = None,
    ) -> List[float]:
        """Initialize a rectangular porous 2D RVE with irregular void cavities."""
        self._validate_void_options(void_vf, wall_clearance)
        rng = (
            np.random.default_rng(int(seed))
            if seed is not None
            else np.random.default_rng(int(np.random.randint(0, 2**31 - 1)))
        )
        sec_list, desc_list = self._build_void_contours(
            num_voids,
            equivalent_radius=equivalent_radius,
            shape_descriptors=shape_descriptors,
            contours=contours,
            aspect_ratio=aspect_ratio,
            roughness=roughness,
            lobe_modes=lobe_modes,
            angularity=angularity,
            is_polygonal=is_polygonal,
            corner_radius=corner_radius,
            n_ctrl=n_ctrl,
            rng=rng,
        )
        raw_area = float(sum(s.area for s in sec_list))

        if box_dims is not None:
            dims_arr = np.asarray(box_dims, dtype=np.float64)
            if dims_arr.shape != (2,) or not np.all(np.isfinite(dims_arr)) or np.any(dims_arr <= 0.0):
                raise ValueError(
                    f"box_dims must be 2 strictly positive finite values, got {box_dims!r}."
                )
            w, h = float(dims_arr[0]), float(dims_arr[1])
            rve_area = w * h
            scale_c = math.sqrt((float(void_vf) * rve_area) / max(raw_area, 1e-30))
            sec_list = [s.scaled(scale_c) for s in sec_list]
        else:
            rve_area = raw_area / float(void_vf)
            if fixed_height is None:
                if float(rve_aspect_ratio) <= 0.0 or not math.isfinite(float(rve_aspect_ratio)):
                    raise ValueError("rve_aspect_ratio must be finite and > 0.")
                h = math.sqrt(rve_area / float(rve_aspect_ratio))
            else:
                if float(fixed_height) <= 0.0 or not math.isfinite(float(fixed_height)):
                    raise ValueError("fixed_height must be finite and > 0.")
                h = float(fixed_height)
            w = rve_area / h

        self.rve_dims = [w, h]
        pts = [
            np.array([0.0, 0.0]),
            np.array([w, 0.0]),
            np.array([w, h]),
            np.array([0.0, h]),
        ]
        btypes = _resolve_boundary_types_2d(boundary_type, 4)
        self.boundaries = _build_boundary_chain_2d(pts, btypes)
        poses = _rsa_seed_poses_2d(
            sec_list,
            self.boundaries,
            rng,
            enforce_finite_walls=(wall_clearance is not None),
            enforce_symmetric_walls=(not mirror_across_symmetric),
        )
        self.voids = [
            IrregularVoid2D(
                index=i,
                center=poses[i][0],
                angle=poses[i][1],
                contour=sec_list[i],
                descriptor=desc_list[i],
            )
            for i in range(len(sec_list))
        ]
        self.target_void_vf = float(void_vf)
        self.estimated_void_vf = float(sum(v.area for v in self.voids)) / (w * h)
        self.allow_void_overlap = bool(allow_void_overlap)
        self.wall_clearance = None if wall_clearance is None else float(wall_clearance)
        self.mirror_across_symmetric = bool(mirror_across_symmetric)
        self.last_result = None
        return self.rve_dims

    def initialize_hexagonal_rve(
        self,
        num_voids: Optional[int] = None,
        void_vf: float = 0.10,
        equivalent_radius: float = 1.0,
        *,
        side_length: Optional[float] = None,
        boundary_type: Union[BoundaryType, Sequence[BoundaryType]] = BoundaryType.PERIODIC,
        shape_descriptors: Optional[Sequence[ParticleShapeDescriptor2D]] = None,
        contours: Optional[Sequence[CrossSection2D]] = None,
        aspect_ratio: float = 1.25,
        roughness: float = 0.18,
        lobe_modes: int = 5,
        angularity: float = 0.20,
        is_polygonal: bool = False,
        corner_radius: float = 0.0,
        n_ctrl: int = 32,
        allow_void_overlap: bool = False,
        wall_clearance: Optional[float] = 0.0,
        mirror_across_symmetric: bool = False,
        seed: Optional[int] = None,
    ) -> List[float]:
        """Initialize a regular hexagonal porous 2D RVE with irregular void cavities."""
        self._validate_void_options(void_vf, wall_clearance)
        rng = (
            np.random.default_rng(int(seed))
            if seed is not None
            else np.random.default_rng(int(np.random.randint(0, 2**31 - 1)))
        )
        sec_list, desc_list = self._build_void_contours(
            num_voids,
            equivalent_radius=equivalent_radius,
            shape_descriptors=shape_descriptors,
            contours=contours,
            aspect_ratio=aspect_ratio,
            roughness=roughness,
            lobe_modes=lobe_modes,
            angularity=angularity,
            is_polygonal=is_polygonal,
            corner_radius=corner_radius,
            n_ctrl=n_ctrl,
            rng=rng,
        )
        raw_area = float(sum(s.area for s in sec_list))

        if side_length is not None:
            s = float(side_length)
            if isinstance(side_length, (bool, np.bool_)) or not math.isfinite(s) or s <= 0.0:
                raise ValueError(f"side_length must be finite and > 0, got {side_length!r}.")
            rve_area = 1.5 * math.sqrt(3.0) * s * s
            scale_c = math.sqrt((float(void_vf) * rve_area) / max(raw_area, 1e-30))
            sec_list = [sec.scaled(scale_c) for sec in sec_list]
        else:
            rve_area = raw_area / float(void_vf)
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
        btypes = _resolve_boundary_types_2d(boundary_type, 6)
        self.boundaries = _build_boundary_chain_2d(pts, btypes)
        poses = _rsa_seed_poses_2d(
            sec_list,
            self.boundaries,
            rng,
            enforce_finite_walls=(wall_clearance is not None),
            enforce_symmetric_walls=(not mirror_across_symmetric),
        )
        self.voids = [
            IrregularVoid2D(
                index=i,
                center=poses[i][0],
                angle=poses[i][1],
                contour=sec_list[i],
                descriptor=desc_list[i],
            )
            for i in range(len(sec_list))
        ]
        self.target_void_vf = float(void_vf)
        self.estimated_void_vf = float(sum(v.area for v in self.voids)) / rve_area
        self.allow_void_overlap = bool(allow_void_overlap)
        self.wall_clearance = None if wall_clearance is None else float(wall_clearance)
        self.mirror_across_symmetric = bool(mirror_across_symmetric)
        self.last_result = None
        return self.rve_dims

    def initialize_polygon_rve(
        self,
        vertices: Sequence[Sequence[float]],
        num_voids: Optional[int] = 1,
        void_vf: Optional[float] = 0.10,
        equivalent_radius: float = 1.0,
        *,
        boundary_type: Union[BoundaryType, Sequence[BoundaryType]] = BoundaryType.FINITE,
        shape_descriptors: Optional[Sequence[ParticleShapeDescriptor2D]] = None,
        contours: Optional[Sequence[CrossSection2D]] = None,
        aspect_ratio: float = 1.25,
        roughness: float = 0.18,
        lobe_modes: int = 5,
        angularity: float = 0.20,
        is_polygonal: bool = False,
        corner_radius: float = 0.0,
        n_ctrl: int = 32,
        allow_void_overlap: bool = False,
        wall_clearance: Optional[float] = 0.0,
        mirror_across_symmetric: bool = False,
        seed: Optional[int] = None,
    ) -> List[float]:
        """Initialize a general (convex or non-convex) simple polygon porous 2D RVE."""
        self._validate_void_options(void_vf, wall_clearance)
        pts = [np.asarray(v, dtype=np.float64).copy() for v in vertices]
        if len(pts) < 3:
            raise ValueError("Polygon RVE requires at least 3 vertices.")
        if any(p.shape != (2,) or not np.all(np.isfinite(p)) for p in pts):
            raise ValueError("Each polygon vertex must be a finite 2D coordinate [x, y].")

        n_pts = len(pts)
        btypes = _resolve_boundary_types_2d(boundary_type, n_pts)
        arr_raw = np.asarray(pts, dtype=np.float64)
        signed_area, centroid = _polygon_signed_area_and_centroid(arr_raw)
        if abs(signed_area) <= 1e-18:
            raise ValueError("Polygon vertices enclose zero area.")
        if signed_area < 0.0:
            pts = [pts[0]] + list(reversed(pts[1:]))
            btypes = list(reversed(btypes))
            signed_area = -signed_area
            arr_raw = np.asarray(pts, dtype=np.float64)
            _, centroid = _polygon_signed_area_and_centroid(arr_raw)
        if not _is_simple_polygon(arr_raw):
            raise ValueError("Polygon RVE vertices must form a simple non-self-intersecting polygon.")

        rng = (
            np.random.default_rng(int(seed))
            if seed is not None
            else np.random.default_rng(int(np.random.randint(0, 2**31 - 1)))
        )
        eff_num = (
            None
            if (shape_descriptors is not None or contours is not None)
            and num_voids == 1
            and (
                (shape_descriptors is not None and len(shape_descriptors) != 1)
                or (contours is not None and len(contours) != 1)
            )
            else num_voids
        )
        sec_list, desc_list = self._build_void_contours(
            eff_num,
            equivalent_radius=equivalent_radius,
            shape_descriptors=shape_descriptors,
            contours=contours,
            aspect_ratio=aspect_ratio,
            roughness=roughness,
            lobe_modes=lobe_modes,
            angularity=angularity,
            is_polygonal=is_polygonal,
            corner_radius=corner_radius,
            n_ctrl=n_ctrl,
            rng=rng,
        )
        raw_area = float(sum(s.area for s in sec_list))

        if void_vf is not None:
            rve_area = raw_area / float(void_vf)
            scale = math.sqrt(rve_area / signed_area)
            pts = [centroid + scale * (p - centroid) for p in pts]
            target_vf_val = float(void_vf)
        else:
            rve_area = signed_area
            target_vf_val = raw_area / rve_area

        arr_pts = np.asarray(pts, dtype=np.float64)
        extents = arr_pts.max(axis=0) - arr_pts.min(axis=0)
        self.rve_dims = [float(extents[0]), float(extents[1])]
        self.boundaries = _build_boundary_chain_2d(pts, btypes)
        poses = _rsa_seed_poses_2d(
            sec_list,
            self.boundaries,
            rng,
            enforce_finite_walls=(wall_clearance is not None),
            enforce_symmetric_walls=(not mirror_across_symmetric),
        )
        self.voids = [
            IrregularVoid2D(
                index=i,
                center=poses[i][0],
                angle=poses[i][1],
                contour=sec_list[i],
                descriptor=desc_list[i],
            )
            for i in range(len(sec_list))
        ]
        self.target_void_vf = target_vf_val
        self.estimated_void_vf = raw_area / rve_area
        self.allow_void_overlap = bool(allow_void_overlap)
        self.wall_clearance = None if wall_clearance is None else float(wall_clearance)
        self.mirror_across_symmetric = bool(mirror_across_symmetric)
        self.last_result = None
        return self.rve_dims

    def _relax_voids_disjoint(
        self,
        eff_gap: float,
        max_iterations: int,
        rng: np.random.Generator,
        n_contour_pts: int = 56,
    ) -> Tuple[bool, int, float, float]:
        """Relax disjoint voids honoring open-wall ``FINITE`` and mirrored ``SYMMETRIC`` rules."""
        n = len(self.voids)
        if n == 0:
            return True, 0, 0.0, 0.0

        rve_verts = _boundary_polygon_vertices(self.boundaries)
        rve_is_convex = _is_convex_ccw_polygon(rve_verts)
        has_periodic = any(
            b.type == BoundaryType.PERIODIC and b.pair is not None
            for b in self.boundaries
        )
        avg_r = float(np.mean([v.bounding_radius for v in self.voids]))
        max_r = float(max(v.bounding_radius for v in self.voids))
        tol = max(1e-6 * avg_r, 1e-30)
        safety_pad = max(2e-4 * avg_r, 2e-3 * eff_gap)
        max_ring = _compute_required_max_ring(self.boundaries, max_r, eff_gap + safety_pad)
        shifts = _extract_periodic_shifts(self.boundaries, max_ring=max_ring)

        sagittas = np.array(
            [_compute_curve_sagitta(v.contour, n_contour_pts) for v in self.voids],
            dtype=np.float64,
        )
        eta_trans = 0.68
        eta_rot = 0.45
        theta_max = 0.25

        sym_bounds = [
            b for b in self.boundaries if b.type == BoundaryType.SYMMETRIC
        ]
        clean_passes = 0
        stagnant = 0
        prev_err = math.inf
        max_p_ov = 0.0
        max_b_viol = 0.0
        iters_used = 0

        for it in range(1, max(int(max_iterations), 1) + 1):
            iters_used = it
            dx_acc = np.zeros((n, 2), dtype=np.float64)
            dth_acc = np.zeros(n, dtype=np.float64)
            counts = np.zeros(n, dtype=np.int64)

            polys = [v.world_outer_polygon(n_contour_pts) for v in self.voids]
            b_radii = [v.bounding_radius for v in self.voids]
            in_radii = [v.contour.inscribed_radius for v in self.voids]
            areas = [v.area for v in self.voids]
            j_vals = [max(v.contour.polar_moment, 1e-60) for v in self.voids]

            iter_p_ov = 0.0
            iter_b_viol = 0.0
            iter_hits = 0

            # 1. Void-void & periodic shifts
            for i in range(n):
                vi = self.voids[i]
                pi = polys[i]
                ci = vi.center
                ri = b_radii[i]
                for j in range(i, n):
                    vj = self.voids[j]
                    pj_base = polys[j]
                    rj = b_radii[j]
                    req = eff_gap + float(sagittas[i] + sagittas[j]) + safety_pad
                    for sh in shifts:
                        is_z = float(np.linalg.norm(sh)) <= 1e-15
                        if i == j and is_z:
                            continue
                        if i == j and (
                            sh[0] < -1e-15 or (abs(sh[0]) <= 1e-15 and sh[1] < -1e-15)
                        ):
                            continue
                        cj = vj.center + sh
                        c_diff = ci - cj
                        c_dist = float(np.linalg.norm(c_diff))
                        if c_dist > ri + rj + req:
                            continue
                        pj = pj_base if is_z else (pj_base + sh[np.newaxis, :])
                        viol, pen, _, contacts = _compute_polygon_pair_contact(
                            pi, ci, pj, cj, req
                        )
                        if not viol or pen <= tol:
                            continue
                        iter_hits += 1
                        if pen > iter_p_ov:
                            iter_p_ov = pen
                        w_arr = np.array([c[2] for c in contacts], dtype=np.float64)
                        w_arr /= max(float(np.sum(w_arr)), 1e-30)
                        n_eff = np.zeros(2, dtype=np.float64)
                        tau_i = 0.0
                        tau_j = 0.0
                        for (pc, nv, _), wk in zip(contacts, w_arr):
                            imp = pen * nv
                            n_eff += wk * imp
                            ri_v = pc - ci
                            rj_v = pc - cj
                            tau_i += wk * float(ri_v[0] * imp[1] - ri_v[1] * imp[0])
                            tau_j += wk * float(rj_v[0] * (-imp[1]) - rj_v[1] * (-imp[0]))
                        if i == j:
                            dth_v = float(
                                np.clip(
                                    eta_rot * (areas[i] * tau_i) / j_vals[i],
                                    -theta_max,
                                    theta_max,
                                )
                            )
                            if abs(dth_v) < 1e-6:
                                dth_v = 0.12 * theta_max
                            dth_acc[i] += dth_v
                            counts[i] += 1
                        else:
                            sep_dir = (
                                c_diff / c_dist
                                if c_dist > 1e-12
                                else np.array([1.0, 0.0], dtype=np.float64)
                            )
                            in_sum = in_radii[i] + in_radii[j]
                            if c_dist < in_sum and float(np.dot(n_eff, sep_dir)) < 0.25 * pen:
                                n_eff = max(pen, (in_sum + req) - c_dist) * sep_dir
                            elif float(np.linalg.norm(n_eff)) < 0.2 * pen:
                                n_eff = pen * sep_dir
                            wi = areas[j] / (areas[i] + areas[j])
                            wj = areas[i] / (areas[i] + areas[j])
                            dx_acc[i] += eta_trans * wi * n_eff
                            dx_acc[j] -= eta_trans * wj * n_eff
                            dth_acc[i] += float(
                                np.clip(
                                    eta_rot * (areas[i] * tau_i) / j_vals[i],
                                    -theta_max,
                                    theta_max,
                                )
                            )
                            dth_acc[j] += float(
                                np.clip(
                                    eta_rot * (areas[j] * tau_j) / j_vals[j],
                                    -theta_max,
                                    theta_max,
                                )
                            )
                            counts[i] += 1
                            counts[j] += 1

            # Non-self clearance against SYMMETRIC reflected copies when mirror_across_symmetric
            if self.mirror_across_symmetric and sym_bounds:
                for b in sym_bounds:
                    for j in range(n):
                        vj_ref = self.voids[j].reflected_across_boundary(b)
                        pj_ref_base = vj_ref.world_outer_polygon(n_contour_pts)
                        for i in range(n):
                            if i == j:
                                continue
                            req = eff_gap + float(sagittas[i] + sagittas[j]) + safety_pad
                            for sh in shifts:
                                cj = vj_ref.center + sh
                                c_diff = self.voids[i].center - cj
                                c_dist = float(np.linalg.norm(c_diff))
                                if c_dist > b_radii[i] + b_radii[j] + req:
                                    continue
                                pj_r = pj_ref_base + sh[np.newaxis, :]
                                viol, pen, _, contacts = _compute_polygon_pair_contact(
                                    polys[i], self.voids[i].center, pj_r, cj, req
                                )
                                if not viol or pen <= tol:
                                    continue
                                iter_hits += 1
                                if pen > iter_p_ov:
                                    iter_p_ov = pen
                                w_arr = np.array([c[2] for c in contacts], dtype=np.float64)
                                w_arr /= max(float(np.sum(w_arr)), 1e-30)
                                n_eff = np.zeros(2, dtype=np.float64)
                                for (_, nv, _), wk in zip(contacts, w_arr):
                                    n_eff += wk * pen * nv
                                dx_acc[i] += eta_trans * 0.65 * n_eff
                                counts[i] += 1

            # 2. Boundary handling
            for b in self.boundaries:
                if b.type == BoundaryType.PERIODIC:
                    continue
                inward_n = np.asarray(b.get_move_vector(), dtype=np.float64)
                p0_b = np.asarray(b.points[0], dtype=np.float64)
                p1_b = np.asarray(b.points[1], dtype=np.float64)

                # Open-wall FINITE or mirrored SYMMETRIC: keep centers inside domain
                if (b.type == BoundaryType.FINITE and self.wall_clearance is None) or (
                    b.type == BoundaryType.SYMMETRIC and self.mirror_across_symmetric
                ):
                    if rve_is_convex:
                        for i in range(n):
                            sd_c = float(b.get_signed_distance(self.voids[i].center))
                            if sd_c < 0.0:
                                dx_acc[i] += (-sd_c + 1e-3 * avg_r) * inward_n
                                counts[i] += 1
                    elif not has_periodic:
                        for i in range(n):
                            ci = self.voids[i].center
                            if not bool(_point_in_polygon_batch(ci[np.newaxis, :], rve_verts)[0]):
                                d_o, q_o, n_o = _closest_points_to_polygon_edges(
                                    ci[np.newaxis, :], rve_verts
                                )
                                vec = q_o[0] - ci
                                vl = float(np.linalg.norm(vec))
                                pn = vec / vl if vl > 1e-14 else -n_o[0]
                                dx_acc[i] += (float(d_o[0]) + 1e-2 * avg_r) * pn
                                counts[i] += 1
                    continue

                # Strictly interior wall constraint
                base_wgap = (
                    float(self.wall_clearance)
                    if self.wall_clearance is not None
                    else 0.5 * eff_gap
                )
                if b.type == BoundaryType.SYMMETRIC:
                    base_wgap = max(base_wgap, 0.5 * eff_gap)

                for i in range(n):
                    wgap = base_wgap + float(sagittas[i]) + 0.5 * safety_pad
                    pi = polys[i]
                    ci = self.voids[i].center
                    if rve_is_convex:
                        sds = (pi - p0_b[np.newaxis, :]) @ inward_n
                        min_sd = float(np.min(sds))
                        if min_sd < wgap - tol:
                            viol = wgap - min_sd
                            if viol > iter_b_viol:
                                iter_b_viol = viol
                            dx_acc[i] += eta_trans * viol * inward_n
                            bad = np.nonzero(sds < wgap)[0]
                            depths = wgap - sds[bad]
                            wb = depths / max(float(np.sum(depths)), 1e-30)
                            tau_b = 0.0
                            for idx_v, wk in zip(bad, wb):
                                rv = pi[idx_v] - ci
                                imp = viol * inward_n
                                tau_b += wk * float(rv[0] * imp[1] - rv[1] * imp[0])
                            dth_acc[i] += float(
                                np.clip(
                                    eta_rot * (areas[i] * tau_b) / j_vals[i],
                                    -theta_max,
                                    theta_max,
                                )
                            )
                            counts[i] += 1
                    else:
                        if not has_periodic:
                            in_rve = _point_in_polygon_batch(pi, rve_verts)
                            if not np.all(in_rve):
                                d_o, q_o, n_o = _closest_points_to_polygon_edges(
                                    pi[~in_rve], rve_verts
                                )
                                for pv, dv, qv, no in zip(
                                    pi[~in_rve], d_o, q_o, n_o
                                ):
                                    viol = wgap + float(dv)
                                    if viol > iter_b_viol:
                                        iter_b_viol = viol
                                    vec = qv - pv
                                    vl = float(np.linalg.norm(vec))
                                    pn = vec / vl if vl > 1e-14 else -no
                                    dx_acc[i] += eta_trans * viol * pn
                                    counts[i] += 1
                        d_seg, q_seg = _closest_points_to_segment(pi, p0_b, p1_b)
                        d_ep, q_ep, _ = _closest_points_to_polygon_edges(
                            np.vstack((p0_b, p1_b)), pi
                        )
                        crossed = _segment_crosses_or_inside_polygon(p0_b, p1_b, pi)
                        min_d = min(float(np.min(d_seg)), float(np.min(d_ep)))
                        if crossed:
                            min_d = -max(min_d, 1e-3 * avg_r)
                        if min_d < wgap - tol:
                            viol = wgap - min_d
                            if viol > iter_b_viol:
                                iter_b_viol = viol
                            if crossed:
                                pn = inward_n
                            elif float(np.min(d_ep)) < float(np.min(d_seg)):
                                ke = int(np.argmin(d_ep))
                                ep = p0_b if ke == 0 else p1_b
                                vec = q_ep[ke] - ep
                                vl = float(np.linalg.norm(vec))
                                pn = vec / vl if vl > 1e-14 else inward_n
                            else:
                                kv = int(np.argmin(d_seg))
                                vec = pi[kv] - q_seg[kv]
                                vl = float(np.linalg.norm(vec))
                                pn = vec / vl if vl > 1e-14 else inward_n
                            dx_acc[i] += eta_trans * viol * pn
                            counts[i] += 1

            max_p_ov = iter_p_ov
            max_b_viol = iter_b_viol
            if iter_hits == 0 and iter_b_viol <= tol and not np.any(counts > 0):
                clean_passes += 1
                if clean_passes >= 2:
                    return True, iters_used, max_p_ov, max_b_viol
                continue

            clean_passes = 0
            curr_err = max(iter_p_ov, iter_b_viol)
            if curr_err > 0.995 * prev_err:
                stagnant += 1
            else:
                stagnant = 0
            prev_err = curr_err
            do_kick = stagnant >= 28
            if do_kick:
                stagnant = 0

            for i in range(n):
                cnt = int(counts[i])
                if cnt > 0:
                    sc = 1.0 / math.sqrt(float(cnt))
                    sx = sc * dx_acc[i]
                    max_s = 0.35 * b_radii[i]
                    sn = float(np.linalg.norm(sx))
                    if sn > max_s:
                        sx = sx * (max_s / sn)
                    sth = float(np.clip(sc * dth_acc[i], -theta_max, theta_max))
                    if do_kick:
                        sx = sx + rng.normal(0.0, 0.08 * b_radii[i], size=2)
                        sth += float(rng.uniform(-0.25, 0.25))
                    self.voids[i].translate(sx)
                    self.voids[i].rotate(sth)
                    self.voids[i].center = _wrap_point_in_boundaries(
                        self.voids[i].center, self.boundaries
                    )

        return False, iters_used, max_p_ov, max_b_viol

    def _project_overlapping_voids_inside_walls(self, eff_gap: float) -> float:
        """Project single-void poses inside active walls when ``allow_void_overlap=True``."""
        rve_verts = _boundary_polygon_vertices(self.boundaries)
        rve_is_convex = _is_convex_ccw_polygon(rve_verts)
        has_periodic = any(
            b.type == BoundaryType.PERIODIC and b.pair is not None
            for b in self.boundaries
        )
        max_bviol = 0.0

        for v in self.voids:
            v.center = _wrap_point_in_boundaries(v.center, self.boundaries)
            sag = _compute_curve_sagitta(v.contour, 64)
            pad = max(2e-4 * v.bounding_radius, 2e-3 * eff_gap) + sag
            for _ in range(10):
                moved = False
                poly = v.world_outer_polygon(64)
                for b in self.boundaries:
                    if b.type == BoundaryType.PERIODIC:
                        continue
                    inward_n = np.asarray(b.get_move_vector(), dtype=np.float64)
                    p0_b = np.asarray(b.points[0], dtype=np.float64)
                    p1_b = np.asarray(b.points[1], dtype=np.float64)
                    if (
                        b.type == BoundaryType.FINITE and self.wall_clearance is None
                    ) or (
                        b.type == BoundaryType.SYMMETRIC
                        and self.mirror_across_symmetric
                    ):
                        if rve_is_convex:
                            sd_c = float(b.get_signed_distance(v.center))
                            if sd_c < 0.0:
                                v.translate((-sd_c) * inward_n)
                                moved = True
                        continue

                    wgap = (
                        float(self.wall_clearance)
                        if self.wall_clearance is not None
                        else 0.5 * eff_gap
                    )
                    if b.type == BoundaryType.SYMMETRIC:
                        wgap = max(wgap, 0.5 * eff_gap)
                    req = wgap + pad
                    if rve_is_convex:
                        min_sd = float(np.min((poly - p0_b[np.newaxis, :]) @ inward_n))
                        if min_sd < req:
                            v.translate((req - min_sd) * inward_n)
                            moved = True
                    else:
                        if not has_periodic:
                            in_rve = _point_in_polygon_batch(poly, rve_verts)
                            if not np.all(in_rve):
                                d_o, q_o, n_o = _closest_points_to_polygon_edges(
                                    poly[~in_rve], rve_verts
                                )
                                k_max = int(np.argmax(d_o))
                                pv = poly[~in_rve][k_max]
                                vec = q_o[k_max] - pv
                                vl = float(np.linalg.norm(vec))
                                pn = vec / vl if vl > 1e-14 else -n_o[k_max]
                                v.translate((req + float(d_o[k_max])) * pn)
                                moved = True
                                poly = v.world_outer_polygon(64)
                        d_seg, q_seg = _closest_points_to_segment(poly, p0_b, p1_b)
                        kv = int(np.argmin(d_seg))
                        if float(d_seg[kv]) < req:
                            vec = poly[kv] - q_seg[kv]
                            vl = float(np.linalg.norm(vec))
                            pn = vec / vl if vl > 1e-14 else inward_n
                            v.translate((req - float(d_seg[kv])) * pn)
                            moved = True
                v.center = _wrap_point_in_boundaries(v.center, self.boundaries)
                if not moved:
                    break

        rep = compute_2d_packing_clearance(
            self.voids,
            self.boundaries,
            min_distance=eff_gap,
            check_wall_containment=(self.wall_clearance is not None),
            wall_clearance=self.wall_clearance,
            allow_wall_clipping=(self.wall_clearance is None),
            mirror_across_symmetric=self.mirror_across_symmetric,
            allow_void_overlap=True,
        )
        max_bviol = rep.max_boundary_violation
        return max_bviol

    def _calibrate_porosity_qmc(
        self,
        target: float,
        eff_gap: float,
        max_iterations: int,
        rng: np.random.Generator,
    ) -> Tuple[bool, int, float, float]:
        """Calibrate uniform void scale via 2D Halton QMC + bracketed secant root-finding."""
        converged = True
        extra_iters = 0
        max_p_ov = 0.0
        max_b_viol = 0.0

        for outer_pass in range(2):
            evaluator = _VoidUnionEvaluator2D(
                self.voids,
                self.boundaries,
                mirror_across_symmetric=self.mirror_across_symmetric,
                num_qmc_points=16384,
            )
            phi_1 = evaluator.evaluate(1.0)
            if phi_1 <= 1e-8 or abs(phi_1 - target) <= max(1.2e-3, 0.008 * target):
                break

            alpha_guess = float(np.clip(math.sqrt(target / phi_1), 0.35, 2.50))
            if phi_1 < target:
                a_lo, f_lo = 1.0, phi_1
                a_hi = max(1.06, alpha_guess * 1.15)
                f_hi = evaluator.evaluate(a_hi)
                for _ in range(4):
                    if f_hi >= target or a_hi >= 2.8:
                        break
                    a_lo, f_lo = a_hi, f_hi
                    a_hi = min(3.0, a_hi * 1.32)
                    f_hi = evaluator.evaluate(a_hi)
            else:
                a_hi, f_hi = 1.0, phi_1
                a_lo = min(0.94, alpha_guess * 0.85)
                f_lo = evaluator.evaluate(a_lo)
                for _ in range(4):
                    if f_lo <= target or a_lo <= 0.2:
                        break
                    a_hi, f_hi = a_lo, f_lo
                    a_lo = max(0.15, a_lo * 0.72)
                    f_lo = evaluator.evaluate(a_lo)

            best_a = 1.0
            best_err = abs(phi_1 - target)
            for ca, cf in ((a_lo, f_lo), (a_hi, f_hi)):
                if abs(cf - target) < best_err:
                    best_a, best_err = ca, abs(cf - target)

            if f_lo <= target <= f_hi and a_hi > a_lo:
                for _ in range(8):
                    if abs(f_hi - f_lo) > 1e-10:
                        a_sec = a_lo + (target - f_lo) * (a_hi - a_lo) / (f_hi - f_lo)
                        margin = 0.1 * (a_hi - a_lo)
                        a_mid = float(np.clip(a_sec, a_lo + margin, a_hi - margin))
                    else:
                        a_mid = 0.5 * (a_lo + a_hi)
                    f_mid = evaluator.evaluate(a_mid)
                    err = abs(f_mid - target)
                    if err < best_err:
                        best_a, best_err = a_mid, err
                    if err <= max(8e-4, 0.005 * target):
                        break
                    if f_mid < target:
                        a_lo, f_lo = a_mid, f_mid
                    else:
                        a_hi, f_hi = a_mid, f_mid

            if abs(best_a - 1.0) <= 1e-6:
                break

            self.voids = [v.scaled(best_a) for v in self.voids]
            if not self.allow_void_overlap and best_a > 1.0:
                conv_p, it_p, pov_p, bviol_p = self._relax_voids_disjoint(
                    eff_gap=eff_gap,
                    max_iterations=max(200, max_iterations // 2),
                    rng=rng,
                )
                converged = conv_p
                extra_iters += it_p
                max_p_ov = pov_p
                max_b_viol = bviol_p
            elif self.allow_void_overlap:
                max_b_viol = self._project_overlapping_voids_inside_walls(eff_gap)
                if outer_pass == 0:
                    continue
                break

        return converged, extra_iters, max_p_ov, max_b_viol

    def _voids_strictly_interior_on_nonperiodic(self) -> bool:
        non_per = [
            b for b in self.boundaries if b.type in (BoundaryType.FINITE, BoundaryType.SYMMETRIC)
        ]
        if not non_per:
            return True
        rve_poly = _boundary_polygon_vertices(self.boundaries)
        rve_is_convex = _is_convex_ccw_polygon(rve_poly)
        has_per = any(
            b.type == BoundaryType.PERIODIC and b.pair is not None
            for b in self.boundaries
        )
        for v in self.voids:
            wc = _wrap_point_in_boundaries(v.center, self.boundaries)
            for b in non_per:
                if (
                    _signed_distance_shape_to_boundary_2d(
                        v, wc, b, rve_poly, rve_is_convex, has_per
                    )
                    < 0.0
                ):
                    return False
        return True

    def solve(
        self,
        *,
        min_distance: Optional[float] = None,
        min_spacing_ratio: float = 0.0,
        max_iterations: int = 1200,
        calibrate_porosity: bool = True,
        seed: Optional[int] = None,
    ) -> Pore2DInsertionResult:
        """Solve void placement (disjoint relaxation or coalescing union) and calibrate porosity."""
        if not self.boundaries:
            raise ValueError("Initialize RVE domain before calling solve().")
        if (
            isinstance(min_spacing_ratio, (bool, np.bool_))
            or not math.isfinite(float(min_spacing_ratio))
            or float(min_spacing_ratio) < 0.0
        ):
            raise ValueError(
                f"min_spacing_ratio must be finite and >= 0, got {min_spacing_ratio!r}."
            )
        if min_distance is not None:
            if (
                isinstance(min_distance, (bool, np.bool_))
                or not math.isfinite(float(min_distance))
                or float(min_distance) < 0.0
            ):
                raise ValueError(
                    f"min_distance must be finite and >= 0, got {min_distance!r}."
                )

        rve_area = _compute_rve_area(self.boundaries)
        if not self.voids:
            res_empty = Pore2DInsertionResult(
                pores=(),
                target_void_vf=self.target_void_vf,
                realized_void_vf=0.0,
                total_pore_area=0.0,
                rve_area=rve_area,
                iterations=0,
                converged=True,
                max_fiber_overlap=0.0,
                max_pore_overlap=0.0,
                max_boundary_violation=0.0,
            )
            self.last_result = res_empty
            return res_empty

        mean_eq_r = float(np.mean([v.equivalent_radius for v in self.voids]))
        eff_gap = (
            max(float(min_distance), float(min_spacing_ratio) * 2.0 * mean_eq_r)
            if min_distance is not None
            else float(min_spacing_ratio) * 2.0 * mean_eq_r
        )
        rng = (
            np.random.default_rng(int(seed))
            if seed is not None
            else np.random.default_rng(int(np.random.randint(0, 2**31 - 1)))
        )

        total_iters = 0
        if not self.allow_void_overlap:
            best_poses = [(v.center.copy(), v.angle) for v in self.voids]
            converged = False
            max_p_ov = 0.0
            max_b_viol = 0.0
            best_err = math.inf
            for attempt in range(3):
                if attempt > 0:
                    new_poses = _rsa_seed_poses_2d(
                        [v.contour for v in self.voids],
                        self.boundaries,
                        rng,
                        enforce_finite_walls=(self.wall_clearance is not None),
                        enforce_symmetric_walls=(not self.mirror_across_symmetric),
                    )
                    for v, (cn, an) in zip(self.voids, new_poses):
                        v.center = cn
                        v.angle = an
                conv, it_done, pov, bviol = self._relax_voids_disjoint(
                    eff_gap=eff_gap,
                    max_iterations=int(max_iterations),
                    rng=rng,
                )
                total_iters += it_done
                err = max(pov, bviol)
                if conv:
                    converged = True
                    max_p_ov = pov
                    max_b_viol = bviol
                    best_poses = [(v.center.copy(), v.angle) for v in self.voids]
                    break
                if err < best_err:
                    best_err = err
                    max_p_ov = pov
                    max_b_viol = bviol
                    best_poses = [(v.center.copy(), v.angle) for v in self.voids]
            for v, (cb, ab) in zip(self.voids, best_poses):
                v.center = cb
                v.angle = ab
        else:
            max_b_viol = self._project_overlapping_voids_inside_walls(eff_gap)
            converged = True
            max_p_ov = 0.0

        strictly_interior_disjoint = (
            (not self.allow_void_overlap)
            and converged
            and (not self.mirror_across_symmetric)
            and self._voids_strictly_interior_on_nonperiodic()
        )

        if strictly_interior_disjoint:
            # Ensure exact nominal sum matches target_void_vf when calibrate_porosity=True
            raw_sum = float(sum(v.area for v in self.voids))
            if calibrate_porosity and self.target_void_vf > 0.0:
                target_sum = self.target_void_vf * rve_area
                if abs(raw_sum - target_sum) > 1e-12 * target_sum:
                    sc = math.sqrt(target_sum / raw_sum)
                    self.voids = [v.scaled(sc) for v in self.voids]
                    if sc > 1.0 + 1e-6:
                        conv2, it2, pov2, bviol2 = self._relax_voids_disjoint(
                            eff_gap=eff_gap,
                            max_iterations=max(200, int(max_iterations) // 3),
                            rng=rng,
                        )
                        converged = conv2
                        total_iters += it2
                        max_p_ov = pov2
                        max_b_viol = bviol2
            self.estimated_void_vf = float(sum(v.area for v in self.voids)) / rve_area
        else:
            if calibrate_porosity and self.target_void_vf > 0.0:
                conv_c, it_c, pov_c, bviol_c = self._calibrate_porosity_qmc(
                    target=self.target_void_vf,
                    eff_gap=eff_gap,
                    max_iterations=int(max_iterations),
                    rng=rng,
                )
                converged = converged and conv_c
                total_iters += it_c
                max_p_ov = max(max_p_ov, pov_c)
                max_b_viol = max(max_b_viol, bviol_c)

            self.estimated_void_vf = _VoidUnionEvaluator2D(
                self.voids,
                self.boundaries,
                mirror_across_symmetric=self.mirror_across_symmetric,
                num_qmc_points=16384,
            ).evaluate(1.0)

        # Final continuous clearance polish if disjoint and any secondary cusp falls slightly shy
        if not self.allow_void_overlap and converged:
            ver = self.verify(min_distance=eff_gap)
            if not ver.passed:
                conv_p, it_p, pov_p, bviol_p = self._relax_voids_disjoint(
                    eff_gap=eff_gap + max(5e-4 * mean_eq_r, 3e-3 * eff_gap),
                    max_iterations=300,
                    rng=rng,
                    n_contour_pts=96,
                )
                total_iters += it_p
                converged = self.verify(min_distance=eff_gap).passed
                max_p_ov = pov_p
                max_b_viol = bviol_p

        total_area = float(sum(v.area for v in self.voids))
        res = Pore2DInsertionResult(
            pores=tuple(self.voids),
            target_void_vf=self.target_void_vf,
            realized_void_vf=float(self.estimated_void_vf),
            total_pore_area=total_area,
            rve_area=float(rve_area),
            iterations=total_iters,
            converged=bool(converged),
            max_fiber_overlap=0.0,
            max_pore_overlap=float(max_p_ov),
            max_boundary_violation=float(max_b_viol),
        )
        self.last_result = res
        return res

    def verify(
        self,
        *,
        min_distance: float = 0.0,
        tol: Optional[float] = None,
    ) -> ClearanceReport2D:
        """Independently verify void clearances and boundary compliance."""
        return compute_2d_packing_clearance(
            self.voids,
            self.boundaries,
            min_distance=min_distance,
            check_wall_containment=(self.wall_clearance is not None),
            wall_clearance=self.wall_clearance,
            allow_wall_clipping=(self.wall_clearance is None),
            mirror_across_symmetric=self.mirror_across_symmetric,
            allow_void_overlap=self.allow_void_overlap,
            tol=tol,
        )

    def create_mesh(
        self,
        mesh_name: str = "VoidPackingRVE2D",
        *,
        mesh_size_factor: Optional[float] = None,
        mesh_controls: Optional[Any] = None,
        check_periodicity: bool = True,
        void_boundary_group: bool = True,
        visualize_gui: bool = False,
        verbose: bool = False,
    ) -> "IrregularMesh2DResult":
        """Generate a conforming porous 2D finite element mesh via :class:`VoidMesher2D`."""
        if not self.boundaries:
            raise ValueError("Initialize RVE domain before calling create_mesh().")
        from fiber_matrix.meshing.irregular_mesher_2d import VoidMesher2D

        return VoidMesher2D(mesh_name=mesh_name).create_mesh(
            voids=self.voids,
            boundaries=self.boundaries,
            mesh_size_factor=mesh_size_factor,
            mesh_controls=mesh_controls,
            check_periodicity=check_periodicity,
            void_boundary_group=void_boundary_group,
            mirror_across_symmetric=self.mirror_across_symmetric,
            visualize_gui=visualize_gui,
            verbose=verbose,
        )
