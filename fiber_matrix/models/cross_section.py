"""Parametric 2D non-circular fiber cross-section models.

Supports closed, counter-clockwise, centroid-centered 2D contours backed by
periodic cubic B-spline control points and optional exact Fourier/polygonal
parameterizations across all five shaped fiber families:

- Elliptical (``CrossSection2D.elliptical``)
- Kidney / bean-shaped (``CrossSection2D.kidney`` / ``CrossSection2D.bean``)
- Trilobal / multilobal (``CrossSection2D.multilobal`` / ``CrossSection2D.trilobal``)
- Polygonal / rectangular (``CrossSection2D.rectangular``, ``polygonal``, ``regular_polygon``)
- Hollow tubular (``CrossSection2D.hollow_tubular``)
- General radial Fourier series (``CrossSection2D.from_fourier``)

All area, centroid, and second-moment calculations use exact Green's theorem
integration in pure NumPy/SciPy.
"""

from __future__ import annotations

import math
from typing import Callable, Optional, Sequence, Tuple, Union

import numpy as np


# 6-point Gauss-Legendre nodes and weights on [0, 1] (exact for degree <= 11).
_GL6_X, _GL6_W = np.polynomial.legendre.leggauss(6)
_GL6_S = 0.5 * (_GL6_X + 1.0)
_GL6_WEIGHTS = 0.5 * _GL6_W


def _solve_periodic_cubic_bspline_ctrl(points: np.ndarray) -> np.ndarray:
    """Solve for closed periodic uniform cubic B-spline control points interpolating ``points``.

    Solves ``(1/6) c_{j-1} + (4/6) c_j + (1/6) c_{j+1} = q_j`` with cyclic indexing.
    """
    pts = np.asarray(points, dtype=np.float64)
    n = pts.shape[0]
    if n < 4:
        raise ValueError(f"Periodic cubic B-spline requires at least 4 points, got {n}.")
    mat = np.zeros((n, n), dtype=np.float64)
    idx = np.arange(n)
    mat[idx, idx] = 4.0 / 6.0
    mat[idx, (idx - 1) % n] = 1.0 / 6.0
    mat[idx, (idx + 1) % n] = 1.0 / 6.0
    return np.linalg.solve(mat, pts)


def _eval_periodic_cubic_bspline(
    ctrl: np.ndarray, t: np.ndarray, *, deriv: int = 0
) -> np.ndarray:
    """Evaluate closed periodic uniform cubic B-spline (or 1st derivative wrt t) at ``t in [0, 1)``."""
    n = ctrl.shape[0]
    t_mod = np.mod(np.asarray(t, dtype=np.float64), 1.0)
    u = t_mod * float(n)
    idx = np.floor(u).astype(np.intp) % n
    s = u - np.floor(u)
    s2 = s * s
    s3 = s2 * s

    if deriv == 0:
        b0 = ((1.0 - s) ** 3) / 6.0
        b1 = (3.0 * s3 - 6.0 * s2 + 4.0) / 6.0
        b2 = (-3.0 * s3 + 3.0 * s2 + 3.0 * s + 1.0) / 6.0
        b3 = s3 / 6.0
    elif deriv == 1:
        scale = float(n)
        b0 = -0.5 * ((1.0 - s) ** 2) * scale
        b1 = (1.5 * s2 - 2.0 * s) * scale
        b2 = (-1.5 * s2 + s + 0.5) * scale
        b3 = 0.5 * s2 * scale
    else:
        raise ValueError(f"Unsupported derivative order: {deriv}.")

    c0 = ctrl[(idx - 1) % n]
    c1 = ctrl[idx]
    c2 = ctrl[(idx + 1) % n]
    c3 = ctrl[(idx + 2) % n]
    return (
        b0[:, np.newaxis] * c0
        + b1[:, np.newaxis] * c1
        + b2[:, np.newaxis] * c2
        + b3[:, np.newaxis] * c3
    )


def _polygon_signed_area_and_centroid(verts: np.ndarray) -> Tuple[float, np.ndarray]:
    """Exact Green's theorem signed area and centroid of a closed 2D polygon."""
    x = verts[:, 0]
    y = verts[:, 1]
    xn = np.roll(x, -1)
    yn = np.roll(y, -1)
    cross = x * yn - xn * y
    signed_area = 0.5 * float(np.sum(cross))
    if abs(signed_area) <= 1e-30:
        return 0.0, np.mean(verts, axis=0)
    cx = float(np.sum((x + xn) * cross)) / (6.0 * signed_area)
    cy = float(np.sum((y + yn) * cross)) / (6.0 * signed_area)
    return signed_area, np.array([cx, cy], dtype=np.float64)


def _polygon_second_moments(verts: np.ndarray) -> Tuple[float, float, float]:
    """Exact Green's theorem second moments ``(Ixx, Iyy, Ixy)`` for a CCW polygon.

    Uses standard structural mechanics definitions:
    - ``Ixx = int y^2 dA``
    - ``Iyy = int x^2 dA``
    - ``Ixy = int x y dA``
    """
    x = verts[:, 0]
    y = verts[:, 1]
    xn = np.roll(x, -1)
    yn = np.roll(y, -1)
    cross = x * yn - xn * y
    ixx = float(np.sum((y * y + y * yn + yn * yn) * cross)) / 12.0
    iyy = float(np.sum((x * x + x * xn + xn * xn) * cross)) / 12.0
    ixy = float(
        np.sum((x * yn + 2.0 * x * y + 2.0 * xn * yn + xn * y) * cross)
    ) / 24.0
    return ixx, iyy, ixy


def _bspline_greens_integrals(
    ctrl: np.ndarray,
) -> Tuple[float, np.ndarray, Tuple[float, float, float]]:
    """Exact Green's theorem area, centroid, and second moments for a closed cubic B-spline.

    Uses 6-point Gauss-Legendre quadrature per span, which is exact for all
    polynomial integrands up to degree 11 (exact for cubic B-spline area,
    centroid, and second moments).
    """
    n = ctrl.shape[0]
    dt = 1.0 / float(n)
    span_starts = np.arange(n, dtype=np.float64) * dt
    t_quad = (span_starts[:, np.newaxis] + _GL6_S[np.newaxis, :] * dt).ravel()
    w_quad = np.tile(_GL6_WEIGHTS * dt, n)

    pts = _eval_periodic_cubic_bspline(ctrl, t_quad, deriv=0)
    dpts = _eval_periodic_cubic_bspline(ctrl, t_quad, deriv=1)
    x = pts[:, 0]
    y = pts[:, 1]
    dx = dpts[:, 0]
    dy = dpts[:, 1]

    area = 0.5 * float(np.sum(w_quad * (x * dy - y * dx)))
    if abs(area) <= 1e-30:
        return 0.0, np.zeros(2, dtype=np.float64), (0.0, 0.0, 0.0)

    # Centroid via Green's theorem:
    # int x dA = (1/2) oint x^2 dy, int y dA = -(1/2) oint y^2 dx
    cx = 0.5 * float(np.sum(w_quad * (x * x * dy))) / area
    cy = -0.5 * float(np.sum(w_quad * (y * y * dx))) / area

    # Second moments about origin:
    # Ixx = int y^2 dA = -(1/3) oint y^3 dx
    # Iyy = int x^2 dA = (1/3) oint x^3 dy
    # Ixy = int x y dA = (1/2) oint x^2 y dy
    ixx = -float(np.sum(w_quad * (y * y * y * dx))) / 3.0
    iyy = float(np.sum(w_quad * (x * x * x * dy))) / 3.0
    ixy = 0.5 * float(np.sum(w_quad * (x * x * y * dy)))
    return area, np.array([cx, cy], dtype=np.float64), (ixx, iyy, ixy)


def _segments_properly_intersect(
    p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, p4: np.ndarray, tol: float = 1e-12
) -> bool:
    """Return True if closed 2D segments ``[p1, p2]`` and ``[p3, p4]`` intersect."""
    r = p2 - p1
    s = p4 - p3
    denom = float(r[0] * s[1] - r[1] * s[0])
    qp = p3 - p1
    if abs(denom) <= tol:
        # Parallel or collinear: check overlap only if collinear
        if abs(float(qp[0] * r[1] - qp[1] * r[0])) > tol * max(
            1.0, float(np.linalg.norm(r))
        ):
            return False
        rr = float(np.dot(r, r))
        if rr <= tol * tol:
            return False
        t0 = float(np.dot(p3 - p1, r)) / rr
        t1 = float(np.dot(p4 - p1, r)) / rr
        lo, hi = (t0, t1) if t0 <= t1 else (t1, t0)
        return hi >= -tol and lo <= 1.0 + tol

    t = float(qp[0] * s[1] - qp[1] * s[0]) / denom
    u = float(qp[0] * r[1] - qp[1] * r[0]) / denom
    return (-tol <= t <= 1.0 + tol) and (-tol <= u <= 1.0 + tol)


def _is_simple_polygon(verts: np.ndarray) -> bool:
    """Check that a closed polygon has no non-adjacent self-intersections."""
    n = verts.shape[0]
    if n < 3:
        return False
    for i in range(n):
        p1 = verts[i]
        p2 = verts[(i + 1) % n]
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            p3 = verts[j]
            p4 = verts[(j + 1) % n]
            if _segments_properly_intersect(p1, p2, p3, p4, tol=1e-11):
                return False
    return True


def _point_in_polygon_batch(points: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    """Vectorized ray-casting point-in-polygon test for ``(M, 2)`` points."""
    pts = np.atleast_2d(np.asarray(points, dtype=np.float64))
    px = pts[:, 0][:, np.newaxis]
    py = pts[:, 1][:, np.newaxis]

    x1 = polygon[:, 0][np.newaxis, :]
    y1 = polygon[:, 1][np.newaxis, :]
    x2 = np.roll(polygon[:, 0], -1)[np.newaxis, :]
    y2 = np.roll(polygon[:, 1], -1)[np.newaxis, :]

    cond_y = (y1 > py) != (y2 > py)
    dy = np.where(np.abs(y2 - y1) > 1e-30, y2 - y1, 1e-30)
    x_int = x1 + (py - y1) * (x2 - x1) / dy
    crossings = np.sum(cond_y & (px < x_int), axis=1)
    return (crossings % 2) == 1


def _min_distance_point_to_polygon(point: np.ndarray, polygon: np.ndarray) -> float:
    """Exact minimum Euclidean distance from a 2D point to a closed polygon boundary."""
    p = np.asarray(point, dtype=np.float64)
    a = polygon
    b = np.roll(polygon, -1, axis=0)
    ab = b - a
    ab_len2 = np.sum(ab * ab, axis=1)
    ap = p[np.newaxis, :] - a
    t = np.where(ab_len2 > 1e-30, np.sum(ap * ab, axis=1) / np.maximum(ab_len2, 1e-30), 0.0)
    t = np.clip(t, 0.0, 1.0)
    proj = a + t[:, np.newaxis] * ab
    dists = np.linalg.norm(p[np.newaxis, :] - proj, axis=1)
    return float(np.min(dists))


def _eval_piecewise_polygon(verts: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Evaluate closed polygon piecewise-linearly by normalized arc-length ``t in [0, 1)``."""
    v_next = np.roll(verts, -1, axis=0)
    seg_lens = np.linalg.norm(v_next - verts, axis=1)
    perim = float(np.sum(seg_lens))
    if perim <= 0.0:
        raise ValueError("Polygon perimeter must be strictly positive.")
    cum = np.concatenate(([0.0], np.cumsum(seg_lens))) / perim

    t_mod = np.mod(np.asarray(t, dtype=np.float64), 1.0)
    idx = np.searchsorted(cum, t_mod, side="right") - 1
    idx = np.clip(idx, 0, len(verts) - 1)
    seg_frac_len = np.maximum(cum[idx + 1] - cum[idx], 1e-30)
    local_s = np.clip((t_mod - cum[idx]) / seg_frac_len, 0.0, 1.0)
    return (1.0 - local_s[:, np.newaxis]) * verts[idx] + local_s[:, np.newaxis] * v_next[idx]


def _sample_polygon_preserving_corners(verts: np.ndarray, n_pts: int) -> np.ndarray:
    """Sample a closed sharp polygon with at least ``len(verts)`` points, keeping all corners."""
    m = verts.shape[0]
    if n_pts <= m:
        return verts.copy()
    v_next = np.roll(verts, -1, axis=0)
    seg_lens = np.linalg.norm(v_next - verts, axis=1)
    perim = float(np.sum(seg_lens))
    extra = n_pts - m
    raw_alloc = extra * (seg_lens / perim)
    sub = np.floor(raw_alloc).astype(int)
    rem = extra - int(np.sum(sub))
    if rem > 0:
        order = np.argsort(-(raw_alloc - sub))
        sub[order[:rem]] += 1
    out = []
    for i in range(m):
        k = int(sub[i]) + 1
        p0 = verts[i]
        p1 = v_next[i]
        for j in range(k):
            alpha = j / float(k)
            out.append((1.0 - alpha) * p0 + alpha * p1)
    return np.asarray(out, dtype=np.float64)


def _build_rounded_polygon_samples(
    verts: np.ndarray, corner_radius: float, pts_per_arc: int = 8
) -> np.ndarray:
    """Build smooth CCW sample points for a convex polygon with circular corner fillets."""
    r = float(corner_radius)
    n = verts.shape[0]
    pts: list[np.ndarray] = []

    for i in range(n):
        p_prev = verts[(i - 1) % n]
        p_curr = verts[i]
        p_next = verts[(i + 1) % n]
        e_in = p_prev - p_curr
        e_out = p_next - p_curr
        l_in = float(np.linalg.norm(e_in))
        l_out = float(np.linalg.norm(e_out))
        if l_in <= 1e-15 or l_out <= 1e-15:
            raise ValueError("Degenerate zero-length polygon edge.")
        u_in = e_in / l_in
        u_out = e_out / l_out

        # For a CCW polygon, cross(u_out, u_in) > 0 indicates a convex corner
        cross_val = float(u_out[0] * u_in[1] - u_out[1] * u_in[0])
        dot_val = float(np.clip(np.dot(u_in, u_out), -1.0, 1.0))
        interior_angle = math.acos(dot_val)
        if cross_val <= 1e-12 or interior_angle >= math.pi - 1e-9:
            pts.append(p_curr.copy())
            continue

        half_ang = 0.5 * interior_angle
        tan_half = math.tan(half_ang)
        if tan_half <= 1e-12:
            raise ValueError("Polygon corner angle is too sharp for rounding.")
        d_trim = r / tan_half
        if d_trim >= 0.495 * min(l_in, l_out):
            raise ValueError(
                f"corner_radius={r} is too large for polygon edges of length "
                f"{min(l_in, l_out):.6g} at vertex {i}."
            )

        t_in = p_curr + d_trim * u_in
        t_out = p_curr + d_trim * u_out
        bisector = u_in + u_out
        bisector /= float(np.linalg.norm(bisector))
        center = p_curr + (r / math.sin(half_ang)) * bisector

        ang_start = math.atan2(float(t_in[1] - center[1]), float(t_in[0] - center[0]))
        ang_end = math.atan2(float(t_out[1] - center[1]), float(t_out[0] - center[0]))
        # CCW sweep from ang_start to ang_end
        d_ang = (ang_end - ang_start) % (2.0 * math.pi)
        if d_ang > math.pi:
            d_ang -= 2.0 * math.pi

        angles = np.linspace(ang_start, ang_start + d_ang, pts_per_arc + 1)
        for ang in angles:
            pts.append(center + r * np.array([math.cos(ang), math.sin(ang)], dtype=np.float64))

        # Add midpoint(s) on straight segment to next corner to help B-spline stay flat
        next_prev = verts[i]
        next_curr = verts[(i + 1) % n]
        next_next = verts[(i + 2) % n]
        ne_in = next_prev - next_curr
        ne_out = next_next - next_curr
        nl_in = float(np.linalg.norm(ne_in))
        nl_out = float(np.linalg.norm(ne_out))
        nu_in = ne_in / nl_in
        nu_out = ne_out / nl_out
        ncross = float(nu_out[0] * nu_in[1] - nu_out[1] * nu_in[0])
        ndot = float(np.clip(np.dot(nu_in, nu_out), -1.0, 1.0))
        if ncross > 1e-12:
            nd_trim = r / math.tan(0.5 * math.acos(ndot))
            next_t_in = next_curr + nd_trim * nu_in
        else:
            next_t_in = next_curr

        seg_vec = next_t_in - t_out
        seg_len = float(np.linalg.norm(seg_vec))
        if seg_len > 1e-12:
            n_mid = max(2, int(round(seg_len / max(r, 1e-6))))
            n_mid = min(n_mid, 12)
            for k in range(1, n_mid):
                pts.append(t_out + (k / float(n_mid)) * seg_vec)

    # Deduplicate near-identical consecutive points
    cleaned: list[np.ndarray] = []
    for p in pts:
        if not cleaned or float(np.linalg.norm(p - cleaned[-1])) > 1e-11:
            cleaned.append(p)
    if len(cleaned) > 1 and float(np.linalg.norm(cleaned[0] - cleaned[-1])) <= 1e-11:
        cleaned.pop()
    return np.asarray(cleaned, dtype=np.float64)


class CrossSection2D:
    """Closed, counter-clockwise, centroid-centered 2D fiber cross-section.

    Parameters
    ----------
    family : str
        Cross-section family identifier (``"elliptical"``, ``"kidney"``,
        ``"multilobal"``, ``"polygonal"``, ``"hollow_tubular"``, ``"fourier"``,
        or ``"nurbs"``).
    outer_control_points : np.ndarray
        Closed periodic cubic B-spline control points of shape ``(N, 2)``.
    inner_control_points : np.ndarray, optional
        Optional inner hole periodic cubic B-spline control points of shape ``(M, 2)``.
    is_polygonal : bool, optional
        True when the outer contour is a sharp straight-edged polygon.
    outer_vertices : np.ndarray, optional
        Exact CCW vertices ``(K, 2)`` for sharp polygonal sections.
    inner_vertices : np.ndarray, optional
        Optional exact CCW vertices for a sharp polygonal inner hole.
    corner_radius : float, optional
        Fillet radius for rounded polygonal sections.
    fourier_coeffs : tuple, optional
        Optional ``(a0, cos_coeffs, sin_coeffs)`` radial Fourier coefficients.
    rotational_symmetry_order : int, optional
        Discrete rotational symmetry order ``m >= 1`` (``0`` denotes continuous
        circular ``SO(2)`` symmetry).
    """

    def __init__(
        self,
        *,
        family: str,
        outer_control_points: np.ndarray,
        inner_control_points: Optional[np.ndarray] = None,
        is_polygonal: bool = False,
        outer_vertices: Optional[np.ndarray] = None,
        inner_vertices: Optional[np.ndarray] = None,
        corner_radius: float = 0.0,
        fourier_coeffs: Optional[Tuple[float, Tuple[float, ...], Tuple[float, ...]]] = None,
        rotational_symmetry_order: int = 1,
        _exact_outer_eval: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        _exact_inner_eval: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        _exact_outer_area: Optional[float] = None,
        _exact_inner_area: Optional[float] = None,
        _exact_moments: Optional[Tuple[float, float, float]] = None,
        _validate: bool = True,
    ) -> None:
        self.family: str = str(family)
        self.is_polygonal: bool = bool(is_polygonal)
        self.corner_radius: float = float(corner_radius)
        self.fourier_coeffs = fourier_coeffs
        self.rotational_symmetry_order: int = int(rotational_symmetry_order)

        outer_ctrl = np.asarray(outer_control_points, dtype=np.float64).copy()
        if outer_ctrl.ndim != 2 or outer_ctrl.shape[1] != 2 or outer_ctrl.shape[0] < 3:
            raise ValueError("outer_control_points must have shape (N, 2) with N >= 3.")
        if not np.all(np.isfinite(outer_ctrl)):
            raise ValueError("outer_control_points must contain finite values.")

        outer_verts: Optional[np.ndarray] = None
        if outer_vertices is not None:
            outer_verts = np.asarray(outer_vertices, dtype=np.float64).copy()
            if outer_verts.ndim != 2 or outer_verts.shape[1] != 2 or outer_verts.shape[0] < 3:
                raise ValueError("outer_vertices must have shape (K, 2) with K >= 3.")

        inner_ctrl: Optional[np.ndarray] = None
        if inner_control_points is not None:
            inner_ctrl = np.asarray(inner_control_points, dtype=np.float64).copy()
            if inner_ctrl.ndim != 2 or inner_ctrl.shape[1] != 2 or inner_ctrl.shape[0] < 3:
                raise ValueError("inner_control_points must have shape (M, 2) with M >= 3.")
            if not np.all(np.isfinite(inner_ctrl)):
                raise ValueError("inner_control_points must contain finite values.")

        inner_verts: Optional[np.ndarray] = None
        if inner_vertices is not None:
            inner_verts = np.asarray(inner_vertices, dtype=np.float64).copy()

        # Ensure CCW orientation and exact centroid-centering at (0, 0)
        if self.is_polygonal and outer_verts is not None:
            o_area, o_cent = _polygon_signed_area_and_centroid(outer_verts)
            if o_area < 0.0:
                outer_verts = outer_verts[::-1].copy()
                outer_ctrl = outer_ctrl[::-1].copy()
                o_area = -o_area
            o_ixx, o_iyy, o_ixy = _polygon_second_moments(outer_verts - o_cent)
        else:
            o_area, o_cent, (raw_ixx, raw_iyy, raw_ixy) = _bspline_greens_integrals(outer_ctrl)
            if o_area < 0.0:
                outer_ctrl = outer_ctrl[::-1].copy()
                o_area, o_cent, (raw_ixx, raw_iyy, raw_ixy) = _bspline_greens_integrals(outer_ctrl)
            # Parallel-axis shift to outer centroid
            o_ixx = raw_ixx - o_area * float(o_cent[1] ** 2)
            o_iyy = raw_iyy - o_area * float(o_cent[0] ** 2)
            o_ixy = raw_ixy - o_area * float(o_cent[0] * o_cent[1])

        if o_area <= 0.0:
            raise ValueError("Outer cross-section contour must enclose strictly positive area.")

        i_area = 0.0
        i_cent = np.zeros(2, dtype=np.float64)
        if inner_ctrl is not None:
            if inner_verts is not None and self.is_polygonal:
                ia, ic = _polygon_signed_area_and_centroid(inner_verts)
                if ia < 0.0:
                    inner_verts = inner_verts[::-1].copy()
                    inner_ctrl = inner_ctrl[::-1].copy()
                    ia = -ia
                i_area, i_cent = ia, ic
            else:
                ia, ic, _ = _bspline_greens_integrals(inner_ctrl)
                if ia < 0.0:
                    inner_ctrl = inner_ctrl[::-1].copy()
                    ia, ic, _ = _bspline_greens_integrals(inner_ctrl)
                i_area, i_cent = ia, ic
            if i_area <= 0.0 or i_area >= o_area:
                raise ValueError(
                    f"Inner contour area ({i_area:.6g}) must lie strictly in (0, outer_area={o_area:.6g})."
                )

        # Compute composite centroid of solid region (outer minus inner)
        net_area = o_area - i_area
        centroid = (o_area * o_cent - i_area * i_cent) / net_area

        # Shift control points and vertices so solid centroid is strictly (0, 0)
        if float(np.linalg.norm(centroid)) > 1e-14:
            outer_ctrl = outer_ctrl - centroid[np.newaxis, :]
            if outer_verts is not None:
                outer_verts = outer_verts - centroid[np.newaxis, :]
            if inner_ctrl is not None:
                inner_ctrl = inner_ctrl - centroid[np.newaxis, :]
            if inner_verts is not None:
                inner_verts = inner_verts - centroid[np.newaxis, :]
            if _exact_outer_eval is not None:
                orig_outer = _exact_outer_eval
                shift_c = centroid.copy()
                _exact_outer_eval = lambda t, fn=orig_outer, sc=shift_c: fn(t) - sc[np.newaxis, :]
            if _exact_inner_eval is not None:
                orig_inner = _exact_inner_eval
                shift_c = centroid.copy()
                _exact_inner_eval = lambda t, fn=orig_inner, sc=shift_c: fn(t) - sc[np.newaxis, :]

        self.outer_control_points: np.ndarray = outer_ctrl
        self.inner_control_points: Optional[np.ndarray] = inner_ctrl
        self.outer_vertices: Optional[np.ndarray] = outer_verts
        self.inner_vertices: Optional[np.ndarray] = inner_verts
        self._exact_outer_eval = _exact_outer_eval
        self._exact_inner_eval = _exact_inner_eval

        # Recompute exact areas and second moments about the composite centroid (0, 0)
        if self.is_polygonal and self.outer_vertices is not None:
            o_area, _ = _polygon_signed_area_and_centroid(self.outer_vertices)
            o_ixx, o_iyy, o_ixy = _polygon_second_moments(self.outer_vertices)
        else:
            o_area, _, (o_ixx, o_iyy, o_ixy) = _bspline_greens_integrals(self.outer_control_points)

        if self.inner_control_points is not None:
            if self.inner_vertices is not None and self.is_polygonal:
                i_area, _ = _polygon_signed_area_and_centroid(self.inner_vertices)
                i_ixx, i_iyy, i_ixy = _polygon_second_moments(self.inner_vertices)
            else:
                i_area, _, (i_ixx, i_iyy, i_ixy) = _bspline_greens_integrals(self.inner_control_points)
        else:
            i_area = 0.0
            i_ixx = i_iyy = i_ixy = 0.0

        self.outer_area: float = float(_exact_outer_area) if _exact_outer_area is not None else float(o_area)
        self.inner_area: float = float(_exact_inner_area) if _exact_inner_area is not None else float(i_area)
        self.area: float = self.outer_area - self.inner_area

        if _exact_moments is not None:
            self._ixx, self._iyy, self._ixy = (
                float(_exact_moments[0]),
                float(_exact_moments[1]),
                float(_exact_moments[2]),
            )
        else:
            self._ixx = float(o_ixx - i_ixx)
            self._iyy = float(o_iyy - i_iyy)
            self._ixy = float(o_ixy - i_ixy)

        # Compute bounding and inscribed radii from dense boundary sampling
        dense_outer = self.sample_polygon(128)
        if _validate:
            check_poly = self.outer_vertices if (self.is_polygonal and self.outer_vertices is not None) else self.sample_polygon(72)
            if not _is_simple_polygon(check_poly):
                raise ValueError(
                    f"Cross-section contour for family '{self.family}' is self-intersecting."
                )
            if self.is_hollow:
                dense_inner = self.sample_inner_polygon(64)
                assert dense_inner is not None
                if not _is_simple_polygon(dense_inner):
                    raise ValueError("Inner hollow contour is self-intersecting.")
                inside = _point_in_polygon_batch(dense_inner, dense_outer)
                if not np.all(inside):
                    raise ValueError(
                        "Inner hollow contour must lie strictly inside the outer contour."
                    )
                min_wall = min(
                    _min_distance_point_to_polygon(pt, dense_outer) for pt in dense_inner
                )
                if min_wall <= 1e-12:
                    raise ValueError(
                        "Inner hollow contour touches or overlaps the outer contour."
                    )

        self.bounding_radius: float = float(np.max(np.linalg.norm(dense_outer, axis=1)))
        self.inscribed_radius: float = _min_distance_point_to_polygon(
            np.zeros(2, dtype=np.float64), dense_outer
        )

    @property
    def is_hollow(self) -> bool:
        """Whether the cross-section contains an internal lumen/hole."""
        return self.inner_control_points is not None

    @property
    def polar_moment(self) -> float:
        """Polar second moment of area ``J = I1 + I2 = Ixx + Iyy``."""
        return self._ixx + self._iyy

    def evaluate(self, t: Union[float, Sequence[float], np.ndarray]) -> np.ndarray:
        """Evaluate outer contour points of shape ``(M, 2)`` at ``t in [0, 1)``."""
        t_arr = np.atleast_1d(np.asarray(t, dtype=np.float64))
        if self._exact_outer_eval is not None:
            return self._exact_outer_eval(t_arr)
        if self.is_polygonal and self.outer_vertices is not None:
            return _eval_piecewise_polygon(self.outer_vertices, t_arr)
        return _eval_periodic_cubic_bspline(self.outer_control_points, t_arr, deriv=0)

    def evaluate_inner(
        self, t: Union[float, Sequence[float], np.ndarray]
    ) -> Optional[np.ndarray]:
        """Evaluate inner hole contour points of shape ``(M, 2)`` at ``t in [0, 1)``."""
        if not self.is_hollow or self.inner_control_points is None:
            return None
        t_arr = np.atleast_1d(np.asarray(t, dtype=np.float64))
        if self._exact_inner_eval is not None:
            return self._exact_inner_eval(t_arr)
        if self.is_polygonal and self.inner_vertices is not None:
            return _eval_piecewise_polygon(self.inner_vertices, t_arr)
        return _eval_periodic_cubic_bspline(self.inner_control_points, t_arr, deriv=0)

    def sample_polygon(self, n_pts: int = 64) -> np.ndarray:
        """Return a CCW ``(n_pts, 2)`` polyline approximation of the outer contour."""
        n_int = int(n_pts)
        if n_int < 3:
            raise ValueError(f"n_pts must be >= 3, got {n_pts}.")
        if self.is_polygonal and self.outer_vertices is not None:
            return _sample_polygon_preserving_corners(self.outer_vertices, n_int)
        t_vals = np.linspace(0.0, 1.0, n_int, endpoint=False, dtype=np.float64)
        return self.evaluate(t_vals)

    def sample_inner_polygon(self, n_pts: int = 48) -> Optional[np.ndarray]:
        """Return a CCW ``(n_pts, 2)`` polyline approximation of the inner hole contour."""
        if not self.is_hollow:
            return None
        n_int = int(n_pts)
        if n_int < 3:
            raise ValueError(f"n_pts must be >= 3, got {n_pts}.")
        if self.is_polygonal and self.inner_vertices is not None:
            return _sample_polygon_preserving_corners(self.inner_vertices, n_int)
        t_vals = np.linspace(0.0, 1.0, n_int, endpoint=False, dtype=np.float64)
        return self.evaluate_inner(t_vals)

    def second_moments(self) -> Tuple[float, float, float]:
        """Return exact centroidal second moments ``(Ixx, Iyy, Ixy)``.

        - ``Ixx = int y^2 dA``
        - ``Iyy = int x^2 dA``
        - ``Ixy = int x y dA``
        """
        return (self._ixx, self._iyy, self._ixy)

    def principal_moments(self) -> Tuple[float, float, float]:
        """Return principal bending inertias ``(I1, I2, alpha_rad)`` with ``I1 >= I2 > 0``.

        Uses the beam-axis convention where ``I1 = int x_1^2 dA`` is the larger
        second moment resisting bending displacement along the major principal axis
        at angle ``alpha_rad`` from ``+x``, and ``I2 = int x_2^2 dA`` resists bending
        along the minor principal axis at ``alpha_rad + pi/2``. Polar inertia is
        ``J = I1 + I2``.
        """
        # Bending inertia tensor M = [[int x^2 dA, int xy dA], [int xy dA, int y^2 dA]]
        #                          = [[Iyy, Ixy], [Ixy, Ixx]]
        mean = 0.5 * (self._iyy + self._ixx)
        diff = 0.5 * (self._iyy - self._ixx)
        rad = math.hypot(diff, self._ixy)
        i1 = mean + rad
        i2 = mean - rad
        if rad <= 1e-14 * max(abs(mean), 1.0):
            alpha = 0.0
        else:
            alpha = 0.5 * math.atan2(self._ixy, diff)
        return (float(i1), float(i2), float(alpha))

    def scaled(self, scale: float) -> "CrossSection2D":
        """Return a uniformly scaled copy of this cross-section."""
        s = float(scale)
        if not math.isfinite(s) or s <= 0.0:
            raise ValueError(f"scale must be finite and > 0, got {scale!r}.")

        outer_eval = None
        if self._exact_outer_eval is not None:
            orig_o = self._exact_outer_eval
            outer_eval = lambda t, fn=orig_o, sc=s: sc * fn(t)
        inner_eval = None
        if self._exact_inner_eval is not None:
            orig_i = self._exact_inner_eval
            inner_eval = lambda t, fn=orig_i, sc=s: sc * fn(t)

        f_coeffs = None
        if self.fourier_coeffs is not None:
            a0, cs, ss = self.fourier_coeffs
            f_coeffs = (
                s * a0,
                tuple(s * c for c in cs),
                tuple(s * c for c in ss),
            )

        s2 = s * s
        s4 = s2 * s2
        return CrossSection2D(
            family=self.family,
            outer_control_points=s * self.outer_control_points,
            inner_control_points=(
                None if self.inner_control_points is None else s * self.inner_control_points
            ),
            is_polygonal=self.is_polygonal,
            outer_vertices=(
                None if self.outer_vertices is None else s * self.outer_vertices
            ),
            inner_vertices=(
                None if self.inner_vertices is None else s * self.inner_vertices
            ),
            corner_radius=s * self.corner_radius,
            fourier_coeffs=f_coeffs,
            rotational_symmetry_order=self.rotational_symmetry_order,
            _exact_outer_eval=outer_eval,
            _exact_inner_eval=inner_eval,
            _exact_outer_area=s2 * self.outer_area,
            _exact_inner_area=s2 * self.inner_area,
            _exact_moments=(s4 * self._ixx, s4 * self._iyy, s4 * self._ixy),
            _validate=False,
        )

    # ------------------------------------------------------------------
    # Factory methods (All 5 required families + Fourier + NURBS)
    # ------------------------------------------------------------------

    @classmethod
    def elliptical(cls, a: float, b: float, n_ctrl: int = 24) -> "CrossSection2D":
        """Create an elliptical cross-section with semi-axes ``(a, b)`` and exact area ``pi*a*b``."""
        af = float(a)
        bf = float(b)
        if not (math.isfinite(af) and af > 0.0 and math.isfinite(bf) and bf > 0.0):
            raise ValueError(f"Semi-axes a and b must be finite and > 0, got ({a!r}, {b!r}).")
        n = int(n_ctrl)
        if n < 8:
            raise ValueError(f"n_ctrl must be >= 8, got {n_ctrl}.")

        def _eval(t_arr: np.ndarray) -> np.ndarray:
            phi = 2.0 * math.pi * t_arr
            return np.column_stack((af * np.cos(phi), bf * np.sin(phi)))

        t_grid = np.linspace(0.0, 1.0, n, endpoint=False, dtype=np.float64)
        ctrl = _solve_periodic_cubic_bspline_ctrl(_eval(t_grid))
        sym_order = 0 if math.isclose(af, bf, rel_tol=1e-12) else 2
        area = math.pi * af * bf
        ixx = 0.25 * math.pi * af * (bf**3)
        iyy = 0.25 * math.pi * (af**3) * bf
        return cls(
            family="elliptical",
            outer_control_points=ctrl,
            rotational_symmetry_order=sym_order,
            _exact_outer_eval=_eval,
            _exact_outer_area=area,
            _exact_moments=(ixx, iyy, 0.0),
        )

    @classmethod
    def kidney(
        cls,
        scale: float = 1.0,
        indentation: float = 0.35,
        elongation: float = 1.4,
        n_ctrl: int = 32,
    ) -> "CrossSection2D":
        """Create a smooth non-convex kidney/bean-shaped cross-section centered at ``(0, 0)``.

        Parameterized as a bent smooth oval
        ``x(phi) = a cos(phi), y(phi) = b sin(phi) + kappa cos(2 phi) - y_c``,
        which is provably simple and non-self-intersecting for all ``a, b > 0`` and
        finite ``kappa``, with exact enclosed area ``pi * a * b``.
        """
        sc = float(scale)
        ind = float(indentation)
        elong = float(elongation)
        if not math.isfinite(sc) or sc <= 0.0:
            raise ValueError(f"scale must be finite and > 0, got {scale!r}.")
        if not math.isfinite(ind) or not (0.0 <= ind < 0.95):
            raise ValueError(f"indentation must lie in [0, 0.95), got {indentation!r}.")
        if not math.isfinite(elong) or elong <= 0.0:
            raise ValueError(f"elongation must be finite and > 0, got {elongation!r}.")
        n = int(n_ctrl)
        if n < 12:
            raise ValueError(f"n_ctrl must be >= 12, got {n_ctrl}.")

        a = sc * math.sqrt(elong)
        b = sc / math.sqrt(elong)
        kappa = 2.0 * ind * b  # concave notch on upper side whenever ind > 0.125
        y_cent = -0.5 * kappa  # exact Green's theorem centroid offset

        def _eval(t_arr: np.ndarray) -> np.ndarray:
            phi = 2.0 * math.pi * t_arr
            x = a * np.cos(phi)
            y = b * np.sin(phi) + kappa * np.cos(2.0 * phi) - y_cent
            return np.column_stack((x, y))

        t_grid = np.linspace(0.0, 1.0, n, endpoint=False, dtype=np.float64)
        ctrl = _solve_periodic_cubic_bspline_ctrl(_eval(t_grid))
        # Exact analytical area and second moments for x=a cos(phi), y=b sin(phi) + kappa cos(2phi) + kappa/2
        # Area = pi * a * b
        # Iyy = int x^2 dA = pi * a^3 * b / 4
        # Ixx = int y^2 dA = pi * a * b * (b^2 / 4 + kappa^2 / 4) (verified by Green's theorem)
        area = math.pi * a * b
        iyy = 0.25 * math.pi * (a**3) * b
        ixx = 0.25 * math.pi * a * b * (b * b + kappa * kappa)
        return cls(
            family="kidney",
            outer_control_points=ctrl,
            rotational_symmetry_order=1,
            _exact_outer_eval=_eval,
            _exact_outer_area=area,
            _exact_moments=(ixx, iyy, 0.0),
        )

    @classmethod
    def bean(
        cls,
        scale: float = 1.0,
        indentation: float = 0.35,
        elongation: float = 1.4,
        n_ctrl: int = 32,
    ) -> "CrossSection2D":
        """Alias for :meth:`kidney`."""
        return cls.kidney(
            scale=scale,
            indentation=indentation,
            elongation=elongation,
            n_ctrl=n_ctrl,
        )

    @classmethod
    def multilobal(
        cls,
        base_radius: float,
        num_lobes: int = 3,
        lobe_amplitude: float = 0.25,
        n_ctrl: int = 36,
    ) -> "CrossSection2D":
        """Create a smooth multilobal cross-section ``r(phi) = r0 * (1 + alpha * cos(m * phi))``."""
        r0 = float(base_radius)
        if not math.isfinite(r0) or r0 <= 0.0:
            raise ValueError(f"base_radius must be finite and > 0, got {base_radius!r}.")
        if isinstance(num_lobes, bool) or not isinstance(num_lobes, (int, np.integer)):
            raise ValueError("num_lobes must be an integer >= 2.")
        m = int(num_lobes)
        if m < 2:
            raise ValueError(f"num_lobes must be >= 2, got {m}.")
        alpha = float(lobe_amplitude)
        if not math.isfinite(alpha) or not (0.0 < alpha < 0.65):
            raise ValueError(
                f"lobe_amplitude must lie strictly in (0, 0.65), got {lobe_amplitude!r}."
            )
        n = max(int(n_ctrl), 6 * m)

        cos_coeffs = tuple(r0 * alpha if k == m else 0.0 for k in range(1, m + 1))
        sin_coeffs = tuple(0.0 for _ in range(1, m + 1))

        def _eval(t_arr: np.ndarray) -> np.ndarray:
            phi = 2.0 * math.pi * t_arr
            r = r0 * (1.0 + alpha * np.cos(m * phi))
            return np.column_stack((r * np.cos(phi), r * np.sin(phi)))

        t_grid = np.linspace(0.0, 1.0, n, endpoint=False, dtype=np.float64)
        ctrl = _solve_periodic_cubic_bspline_ctrl(_eval(t_grid))
        # Exact analytical area: (1/2) int_0^{2pi} r(phi)^2 dphi = pi * r0^2 * (1 + alpha^2 / 2)
        area = math.pi * (r0**2) * (1.0 + 0.5 * alpha * alpha)
        # Exact polar integral (1/4) int_0^{2pi} r(phi)^4 dphi
        # = (pi/2) r0^4 (1 + 3 alpha^2 + 3/8 alpha^4)
        # For m >= 3: Ixx = Iyy = J / 2, Ixy = 0 by m-fold symmetry.
        # For m == 2: int r^4 cos(2phi) dphi != 0 -> compute exact formula!
        j_exact = 0.5 * math.pi * (r0**4) * (1.0 + 3.0 * alpha**2 + 0.375 * alpha**4)
        if m == 2:
            # cos^2(phi) - sin^2(phi) = cos(2phi):
            # Iyy - Ixx = (1/4) int_0^{2pi} r^4 cos(2phi) dphi
            #           = (pi/4) r0^4 * (4 alpha + 3 alpha^3)
            diff_iyy_ixx = 0.25 * math.pi * (r0**4) * (4.0 * alpha + 3.0 * alpha**3)
            iyy = 0.5 * (j_exact + diff_iyy_ixx)
            ixx = 0.5 * (j_exact - diff_iyy_ixx)
        else:
            ixx = 0.5 * j_exact
            iyy = 0.5 * j_exact

        return cls(
            family="multilobal",
            outer_control_points=ctrl,
            fourier_coeffs=(r0, cos_coeffs, sin_coeffs),
            rotational_symmetry_order=m,
            _exact_outer_eval=_eval,
            _exact_outer_area=area,
            _exact_moments=(ixx, iyy, 0.0),
        )

    @classmethod
    def trilobal(
        cls,
        base_radius: float,
        lobe_amplitude: float = 0.25,
        n_ctrl: int = 36,
    ) -> "CrossSection2D":
        """Convenience constructor for a 3-lobe trilobal cross-section."""
        return cls.multilobal(
            base_radius=base_radius,
            num_lobes=3,
            lobe_amplitude=lobe_amplitude,
            n_ctrl=n_ctrl,
        )

    @classmethod
    def polygonal(
        cls,
        vertices: Sequence[Sequence[float]],
        corner_radius: float = 0.0,
    ) -> "CrossSection2D":
        """Create a polygonal cross-section with optional circular corner fillets."""
        verts = np.asarray(vertices, dtype=np.float64)
        if verts.ndim != 2 or verts.shape[1] != 2 or verts.shape[0] < 3:
            raise ValueError("vertices must be a sequence of at least 3 2D points.")
        if not np.all(np.isfinite(verts)):
            raise ValueError("vertices must be finite.")
        cr = float(corner_radius)
        if not math.isfinite(cr) or cr < 0.0:
            raise ValueError(f"corner_radius must be finite and >= 0, got {corner_radius!r}.")

        area, cent = _polygon_signed_area_and_centroid(verts)
        if abs(area) <= 1e-30:
            raise ValueError("Polygon vertices enclose zero area.")
        if area < 0.0:
            verts = verts[::-1].copy()
            area = -area
        verts = verts - cent[np.newaxis, :]

        if not _is_simple_polygon(verts):
            raise ValueError("Polygon vertices form a self-intersecting contour.")

        if cr == 0.0:
            # Build dense B-spline control points for compatibility, while keeping exact sharp vertices
            dense = _sample_polygon_preserving_corners(verts, max(24, 4 * len(verts)))
            ctrl = _solve_periodic_cubic_bspline_ctrl(dense)
            return cls(
                family="polygonal",
                outer_control_points=ctrl,
                is_polygonal=True,
                outer_vertices=verts,
                corner_radius=0.0,
                rotational_symmetry_order=1,
            )

        rounded_pts = _build_rounded_polygon_samples(verts, cr, pts_per_arc=8)
        ctrl = _solve_periodic_cubic_bspline_ctrl(rounded_pts)
        return cls(
            family="polygonal",
            outer_control_points=ctrl,
            is_polygonal=False,
            corner_radius=cr,
            rotational_symmetry_order=1,
        )

    @classmethod
    def rectangular(
        cls,
        width: float,
        height: float,
        corner_radius: float = 0.0,
    ) -> "CrossSection2D":
        """Create a rectangular cross-section centered at ``(0, 0)`` with optional rounded corners."""
        w = float(width)
        h = float(height)
        cr = float(corner_radius)
        if not (math.isfinite(w) and w > 0.0 and math.isfinite(h) and h > 0.0):
            raise ValueError(f"width and height must be finite and > 0, got ({width!r}, {height!r}).")
        if not math.isfinite(cr) or cr < 0.0:
            raise ValueError(f"corner_radius must be finite and >= 0, got {corner_radius!r}.")
        if cr > 0.0 and cr >= 0.495 * min(w, h):
            raise ValueError(
                f"corner_radius={cr} must be < 0.495 * min(width, height)={0.495 * min(w, h):.6g}."
            )

        hw = 0.5 * w
        hh = 0.5 * h
        verts = np.array(
            [[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]],
            dtype=np.float64,
        )
        sec = cls.polygonal(verts, corner_radius=cr)
        sec.rotational_symmetry_order = 4 if math.isclose(w, h, rel_tol=1e-12) else 2
        return sec

    @classmethod
    def regular_polygon(
        cls,
        num_sides: int,
        circumradius: float,
        corner_radius: float = 0.0,
    ) -> "CrossSection2D":
        """Create a regular ``num_sides``-gon with given circumradius and optional corner rounding."""
        if isinstance(num_sides, bool) or not isinstance(num_sides, (int, np.integer)):
            raise ValueError("num_sides must be an integer >= 3.")
        n = int(num_sides)
        if n < 3:
            raise ValueError(f"num_sides must be >= 3, got {n}.")
        r = float(circumradius)
        if not math.isfinite(r) or r <= 0.0:
            raise ValueError(f"circumradius must be finite and > 0, got {circumradius!r}.")
        angles = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False, dtype=np.float64)
        verts = np.column_stack((r * np.cos(angles), r * np.sin(angles)))
        sec = cls.polygonal(verts, corner_radius=corner_radius)
        sec.rotational_symmetry_order = n
        return sec

    @classmethod
    def hollow_tubular(
        cls,
        outer_radius: float,
        inner_radius: Optional[float] = None,
        *,
        outer_section: Optional["CrossSection2D"] = None,
        wall_thickness: Optional[float] = None,
        n_ctrl: int = 32,
    ) -> "CrossSection2D":
        """Create a hollow tubular (annular) cross-section.

        Supports either a circular annulus ``(outer_radius, inner_radius)`` (or
        ``wall_thickness``), or a hollow non-circular section built from an
        existing ``outer_section``.
        """
        n = int(n_ctrl)
        if n < 12:
            raise ValueError(f"n_ctrl must be >= 12, got {n_ctrl}.")

        if outer_section is None:
            ro = float(outer_radius)
            if not math.isfinite(ro) or ro <= 0.0:
                raise ValueError(f"outer_radius must be finite and > 0, got {outer_radius!r}.")
            if wall_thickness is not None:
                wt = float(wall_thickness)
                if not math.isfinite(wt) or not (0.0 < wt < ro):
                    raise ValueError(
                        f"wall_thickness must lie strictly in (0, outer_radius={ro}), got {wall_thickness!r}."
                    )
                ri_calc = ro - wt
                if inner_radius is not None and not math.isclose(
                    float(inner_radius), ri_calc, rel_tol=1e-9, abs_tol=1e-12
                ):
                    raise ValueError("Conflicting inner_radius and wall_thickness provided.")
                ri = ri_calc
            else:
                if inner_radius is None:
                    raise ValueError(
                        "Either inner_radius or wall_thickness must be provided for hollow_tubular."
                    )
                ri = float(inner_radius)
                if not math.isfinite(ri) or not (0.0 < ri < ro):
                    raise ValueError(
                        f"inner_radius must lie strictly in (0, outer_radius={ro}), got {inner_radius!r}."
                    )

            def _eval_outer(t_arr: np.ndarray) -> np.ndarray:
                phi = 2.0 * math.pi * t_arr
                return np.column_stack((ro * np.cos(phi), ro * np.sin(phi)))

            def _eval_inner(t_arr: np.ndarray) -> np.ndarray:
                phi = 2.0 * math.pi * t_arr
                return np.column_stack((ri * np.cos(phi), ri * np.sin(phi)))

            t_grid = np.linspace(0.0, 1.0, n, endpoint=False, dtype=np.float64)
            outer_ctrl = _solve_periodic_cubic_bspline_ctrl(_eval_outer(t_grid))
            inner_ctrl = _solve_periodic_cubic_bspline_ctrl(_eval_inner(t_grid))
            outer_area = math.pi * ro * ro
            inner_area = math.pi * ri * ri
            i_ann = 0.25 * math.pi * (ro**4 - ri**4)
            return cls(
                family="hollow_tubular",
                outer_control_points=outer_ctrl,
                inner_control_points=inner_ctrl,
                rotational_symmetry_order=0,
                _exact_outer_eval=_eval_outer,
                _exact_inner_eval=_eval_inner,
                _exact_outer_area=outer_area,
                _exact_inner_area=inner_area,
                _exact_moments=(i_ann, i_ann, 0.0),
            )

        # Custom outer_section with hollow lumen
        if not isinstance(outer_section, CrossSection2D):
            raise ValueError("outer_section must be a CrossSection2D instance.")
        if outer_section.is_hollow:
            raise ValueError("outer_section cannot already be hollow.")

        if wall_thickness is not None:
            wt = float(wall_thickness)
            if not math.isfinite(wt) or wt <= 0.0 or wt >= outer_section.inscribed_radius:
                raise ValueError(
                    f"wall_thickness must lie strictly in (0, inscribed_radius={outer_section.inscribed_radius:.6g})."
                )
            scale_in = (outer_section.inscribed_radius - wt) / outer_section.inscribed_radius
            inner_sec = outer_section.scaled(scale_in)
            return cls(
                family="hollow_tubular",
                outer_control_points=outer_section.outer_control_points.copy(),
                inner_control_points=inner_sec.outer_control_points.copy(),
                is_polygonal=outer_section.is_polygonal,
                outer_vertices=(
                    None
                    if outer_section.outer_vertices is None
                    else outer_section.outer_vertices.copy()
                ),
                inner_vertices=(
                    None
                    if inner_sec.outer_vertices is None
                    else inner_sec.outer_vertices.copy()
                ),
                corner_radius=outer_section.corner_radius,
                rotational_symmetry_order=outer_section.rotational_symmetry_order,
                _exact_outer_eval=outer_section._exact_outer_eval,
                _exact_inner_eval=inner_sec._exact_outer_eval,
            )

        if inner_radius is None:
            raise ValueError(
                "Provide inner_radius or wall_thickness when using outer_section."
            )
        ri = float(inner_radius)
        if not math.isfinite(ri) or ri <= 0.0 or ri >= outer_section.inscribed_radius:
            raise ValueError(
                f"inner_radius must lie strictly in (0, inscribed_radius={outer_section.inscribed_radius:.6g})."
            )

        def _eval_inner_circ(t_arr: np.ndarray) -> np.ndarray:
            phi = 2.0 * math.pi * t_arr
            return np.column_stack((ri * np.cos(phi), ri * np.sin(phi)))

        t_grid = np.linspace(0.0, 1.0, n, endpoint=False, dtype=np.float64)
        inner_ctrl = _solve_periodic_cubic_bspline_ctrl(_eval_inner_circ(t_grid))
        return cls(
            family="hollow_tubular",
            outer_control_points=outer_section.outer_control_points.copy(),
            inner_control_points=inner_ctrl,
            is_polygonal=outer_section.is_polygonal,
            outer_vertices=(
                None
                if outer_section.outer_vertices is None
                else outer_section.outer_vertices.copy()
            ),
            corner_radius=outer_section.corner_radius,
            rotational_symmetry_order=outer_section.rotational_symmetry_order,
            _exact_outer_eval=outer_section._exact_outer_eval,
            _exact_inner_eval=_eval_inner_circ,
        )

    @classmethod
    def from_fourier(
        cls,
        a0: float,
        cos_coeffs: Sequence[float] = (),
        sin_coeffs: Sequence[float] = (),
        n_ctrl: int = 40,
    ) -> "CrossSection2D":
        """Create a closed star-shaped cross-section from radial Fourier series:

        ``r(phi) = a0 + sum_{k >= 1} (a_k cos(k phi) + b_k sin(k phi))``.
        """
        a0_f = float(a0)
        if not math.isfinite(a0_f) or a0_f <= 0.0:
            raise ValueError(f"a0 must be finite and > 0, got {a0!r}.")
        a_list = [float(c) for c in cos_coeffs]
        b_list = [float(s) for s in sin_coeffs]
        if not all(math.isfinite(v) for v in a_list + b_list):
            raise ValueError("Fourier coefficients must be finite.")
        max_k = max(len(a_list), len(b_list))
        a_pad = np.zeros(max_k, dtype=np.float64)
        b_pad = np.zeros(max_k, dtype=np.float64)
        if a_list:
            a_pad[: len(a_list)] = a_list
        if b_list:
            b_pad[: len(b_list)] = b_list
        ks = np.arange(1, max_k + 1, dtype=np.float64)

        def _r_of_phi(phi: np.ndarray) -> np.ndarray:
            r = np.full_like(phi, a0_f, dtype=np.float64)
            if max_k > 0:
                ang = phi[:, np.newaxis] * ks[np.newaxis, :]
                r = r + np.cos(ang) @ a_pad + np.sin(ang) @ b_pad
            return r

        # Validate strictly positive radius everywhere on dense circle
        phi_check = np.linspace(0.0, 2.0 * math.pi, max(360, 16 * max(max_k, 1)), endpoint=False)
        r_check = _r_of_phi(phi_check)
        if float(np.min(r_check)) <= 1e-6 * a0_f:
            raise ValueError(
                f"Fourier radial function becomes non-positive (min r = {float(np.min(r_check)):.6g})."
            )

        def _eval(t_arr: np.ndarray) -> np.ndarray:
            phi = 2.0 * math.pi * t_arr
            r = _r_of_phi(phi)
            return np.column_stack((r * np.cos(phi), r * np.sin(phi)))

        n = max(int(n_ctrl), 8 * max(max_k, 1), 16)
        t_grid = np.linspace(0.0, 1.0, n, endpoint=False, dtype=np.float64)
        ctrl = _solve_periodic_cubic_bspline_ctrl(_eval(t_grid))

        # Detect exact rotational symmetry order from non-zero harmonics
        active_k = [
            k + 1
            for k in range(max_k)
            if abs(float(a_pad[k])) > 1e-12 * a0_f or abs(float(b_pad[k])) > 1e-12 * a0_f
        ]
        if not active_k:
            sym_order = 0
        else:
            sym_order = active_k[0]
            for kv in active_k[1:]:
                sym_order = math.gcd(sym_order, kv)

        # Exact area by Parseval's identity: pi * (a0^2 + 0.5 * sum(a_k^2 + b_k^2))
        exact_area = math.pi * (a0_f**2 + 0.5 * float(np.sum(a_pad**2 + b_pad**2)))

        return cls(
            family="fourier",
            outer_control_points=ctrl,
            fourier_coeffs=(a0_f, tuple(a_list), tuple(b_list)),
            rotational_symmetry_order=sym_order,
            _exact_outer_eval=_eval,
            _exact_outer_area=exact_area,
        )

    @classmethod
    def from_nurbs_control_points(
        cls,
        control_points: Sequence[Sequence[float]],
        *,
        inner_control_points: Optional[Sequence[Sequence[float]]] = None,
        family: str = "nurbs",
    ) -> "CrossSection2D":
        """Construct a smooth closed cross-section directly from periodic cubic B-spline control points."""
        ctrl = np.asarray(control_points, dtype=np.float64)
        inner_ctrl = (
            None
            if inner_control_points is None
            else np.asarray(inner_control_points, dtype=np.float64)
        )
        return cls(
            family=family,
            outer_control_points=ctrl,
            inner_control_points=inner_ctrl,
            rotational_symmetry_order=1,
        )
