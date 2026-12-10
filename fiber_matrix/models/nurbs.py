"""From-scratch B-spline and closed NURBS surface engine.

Implements Cox-de Boor knot span search, B-spline basis functions and analytical
derivatives, exact rational NURBS surface evaluation and derivatives, and
watertight genus-0 closed NURBS shapes using pure Python and NumPy.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Dict, Optional, Tuple

import numpy as np


def make_clamped_uniform_knots(num_ctrl: int, degree: int) -> np.ndarray:
    """Create a clamped uniform knot vector over ``[0.0, 1.0]``.

    Parameters
    ----------
    num_ctrl : int
        Number of control points (must satisfy ``num_ctrl > degree``).
    degree : int
        Polynomial degree (must satisfy ``degree >= 1``).

    Returns
    -------
    np.ndarray
        Float64 knot vector of length ``num_ctrl + degree + 1``.
    """
    if isinstance(degree, bool) or degree < 1:
        raise ValueError(f"degree must be an integer >= 1, got {degree!r}.")
    if isinstance(num_ctrl, bool) or num_ctrl <= degree:
        raise ValueError(
            f"num_ctrl ({num_ctrl}) must be strictly greater than degree ({degree})."
        )

    num_intervals = num_ctrl - degree
    interior = np.linspace(0.0, 1.0, num_intervals + 1, dtype=np.float64)[1:-1]
    return np.concatenate(
        (
            np.zeros(degree + 1, dtype=np.float64),
            interior,
            np.ones(degree + 1, dtype=np.float64),
        )
    )


def make_periodic_uniform_knots(num_unique_ctrl: int, degree: int) -> np.ndarray:
    """Create an unclamped uniform periodic knot vector with active domain ``[0, 1]``.

    With ``num_unique_ctrl`` unique control points wrapped by ``degree`` extra
    repeated control points (total ``num_unique_ctrl + degree`` control points),
    the active parameter domain is ``[knots[degree], knots[num_unique_ctrl + degree]] = [0.0, 1.0]``.

    Parameters
    ----------
    num_unique_ctrl : int
        Number of unique control points around the closed loop (``> degree``).
    degree : int
        Polynomial degree (``>= 1``).

    Returns
    -------
    np.ndarray
        Float64 knot vector of length ``num_unique_ctrl + 2 * degree + 1``.
    """
    if isinstance(degree, bool) or degree < 1:
        raise ValueError(f"degree must be an integer >= 1, got {degree!r}.")
    if isinstance(num_unique_ctrl, bool) or num_unique_ctrl <= degree:
        raise ValueError(
            f"num_unique_ctrl ({num_unique_ctrl}) must be > degree ({degree})."
        )

    total_knots = num_unique_ctrl + 2 * degree + 1
    step = 1.0 / float(num_unique_ctrl)
    return (np.arange(total_knots, dtype=np.float64) - float(degree)) * step


def find_knot_span(n: int, degree: int, u: float, knots: np.ndarray) -> int:
    """Locate the knot span index ``i`` in ``[degree, n]`` containing ``u``.

    Works identically for clamped and unclamped periodic knot vectors over the
    active domain ``[knots[degree], knots[n + 1]]``. Returns ``degree`` for
    ``u <= knots[degree]`` and ``n`` for ``u >= knots[n + 1]`` (left limit).

    Parameters
    ----------
    n : int
        Highest control-point index (``num_ctrl - 1``).
    degree : int
        B-spline degree ``p``.
    u : float
        Evaluation parameter.
    knots : np.ndarray
        Non-decreasing knot vector of length at least ``n + degree + 2``.

    Returns
    -------
    int
        Knot span index ``span`` in ``[degree, n]``.
    """
    kv = np.asarray(knots, dtype=np.float64)
    if degree < 0 or n < degree:
        raise ValueError(f"Invalid (n={n}, degree={degree}) for knot span search.")
    if kv.ndim != 1 or len(kv) < n + degree + 2:
        raise ValueError(
            f"Knot vector length {len(kv)} too small for n={n}, degree={degree}."
        )

    u_val = float(u)
    u_min = float(kv[degree])
    u_max = float(kv[n + 1])

    if u_val <= u_min:
        return int(degree)
    if u_val >= u_max:
        return int(n)

    # Rightmost index in [degree, n] with knots[span] <= u < knots[span + 1]
    active = kv[degree : n + 2]
    idx = int(np.searchsorted(active, u_val, side="right")) - 1
    span = degree + idx
    if span < degree:
        return int(degree)
    if span > n:
        return int(n)
    return int(span)


def bspline_basis(span: int, u: float, degree: int, knots: np.ndarray) -> np.ndarray:
    """Evaluate the ``degree + 1`` non-zero B-spline basis functions at ``u``.

    Uses the Cox-de Boor recurrence relation. Returned values are non-negative
    and sum to 1 (partition of unity).
    """
    kv = np.asarray(knots, dtype=np.float64)
    u_val = float(u)
    N = np.zeros(degree + 1, dtype=np.float64)
    left = np.zeros(degree + 1, dtype=np.float64)
    right = np.zeros(degree + 1, dtype=np.float64)

    N[0] = 1.0
    for j in range(1, degree + 1):
        left[j] = u_val - kv[span + 1 - j]
        right[j] = kv[span + j] - u_val
        saved = 0.0
        for r in range(j):
            denom = right[r + 1] + left[j - r]
            temp = N[r] / denom if denom != 0.0 else 0.0
            N[r] = saved + right[r + 1] * temp
            saved = left[j - r] * temp
        N[j] = saved
    return N


def bspline_basis_ders(
    span: int, u: float, degree: int, knots: np.ndarray, n_ders: int = 1
) -> np.ndarray:
    """Evaluate B-spline basis functions and analytical derivatives up to ``n_ders``.

    Returns an array ``ders`` of shape ``(n_ders + 1, degree + 1)`` where
    ``ders[k, j]`` is the ``k``-th derivative of ``N_{span - degree + j, degree}(u)``.
    """
    if n_ders < 0:
        raise ValueError(f"n_ders must be >= 0, got {n_ders}.")
    kv = np.asarray(knots, dtype=np.float64)
    u_val = float(u)
    p = int(degree)
    k_max = min(int(n_ders), p)

    ders = np.zeros((n_ders + 1, p + 1), dtype=np.float64)
    ndu = np.zeros((p + 1, p + 1), dtype=np.float64)
    left = np.zeros(p + 1, dtype=np.float64)
    right = np.zeros(p + 1, dtype=np.float64)

    ndu[0, 0] = 1.0
    for j in range(1, p + 1):
        left[j] = u_val - kv[span + 1 - j]
        right[j] = kv[span + j] - u_val
        saved = 0.0
        for r in range(j):
            # Lower triangle stores knot differences
            ndu[j, r] = right[r + 1] + left[j - r]
            denom = ndu[j, r]
            temp = ndu[r, j - 1] / denom if denom != 0.0 else 0.0
            # Upper triangle stores basis function values
            ndu[r, j] = saved + right[r + 1] * temp
            saved = left[j - r] * temp
        ndu[j, j] = saved

    # Zeroth derivatives are the last column of ndu
    for j in range(p + 1):
        ders[0, j] = ndu[j, p]

    if k_max == 0:
        return ders

    # Compute k-th derivatives via recurrence on the triangular coefficient table
    a = np.zeros((2, p + 1), dtype=np.float64)
    for r in range(p + 1):
        s1 = 0
        s2 = 1
        a[0, 0] = 1.0
        for k in range(1, k_max + 1):
            d = 0.0
            rk = r - k
            pk = p - k
            if r >= k:
                denom = ndu[pk + 1, rk]
                a[s2, 0] = a[s1, 0] / denom if denom != 0.0 else 0.0
                d = a[s2, 0] * ndu[rk, pk]
            j1 = 1 if rk >= -1 else -rk
            j2 = (k - 1) if (r - 1 <= pk) else (p - r)
            for j in range(j1, j2 + 1):
                denom = ndu[pk + 1, rk + j]
                a[s2, j] = (a[s1, j] - a[s1, j - 1]) / denom if denom != 0.0 else 0.0
                d += a[s2, j] * ndu[rk + j, pk]
            if r <= pk:
                denom = ndu[pk + 1, r]
                a[s2, k] = -a[s1, k - 1] / denom if denom != 0.0 else 0.0
                d += a[s2, k] * ndu[r, pk]
            ders[k, r] = d
            s1, s2 = s2, s1

    # Multiply by factorial prefactors p * (p - 1) * ... * (p - k + 1)
    factor = float(p)
    for k in range(1, k_max + 1):
        ders[k, :] *= factor
        factor *= float(p - k)

    return ders


def _build_basis_matrices(
    params: np.ndarray,
    num_ctrl: int,
    degree: int,
    knots: np.ndarray,
    include_first_deriv: bool = False,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Build dense ``(M, num_ctrl)`` B-spline basis (and optional 1st derivative) matrices."""
    t_vals = np.asarray(params, dtype=np.float64).ravel()
    m = len(t_vals)
    n = num_ctrl - 1
    B = np.zeros((m, num_ctrl), dtype=np.float64)
    dB = np.zeros((m, num_ctrl), dtype=np.float64) if include_first_deriv else None

    for idx, t in enumerate(t_vals):
        span = find_knot_span(n, degree, float(t), knots)
        start = span - degree
        if include_first_deriv:
            ders = bspline_basis_ders(span, float(t), degree, knots, n_ders=1)
            B[idx, start : start + degree + 1] = ders[0]
            assert dB is not None
            dB[idx, start : start + degree + 1] = ders[1]
        else:
            B[idx, start : start + degree + 1] = bspline_basis(span, float(t), degree, knots)
    return B, dB


def _make_readonly_array(arr: np.ndarray, name: str) -> np.ndarray:
    """Copy an array to contiguous float64, verify finiteness, and lock it read-only."""
    out = np.array(arr, dtype=np.float64, copy=True, order="C")
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} must contain only finite values.")
    out.setflags(write=False)
    return out


class NURBSSurface:
    """Immutable rational B-spline (NURBS) tensor-product surface ``S(u, v)``.

    All defining arrays (``control_points``, ``weights``, ``knots_u``,
    ``knots_v``) are stored as read-only float64 NumPy arrays to guarantee
    strict geometric immutability.
    """

    def __init__(
        self,
        control_points: np.ndarray,
        weights: np.ndarray,
        knots_u: np.ndarray,
        knots_v: np.ndarray,
        degree_u: int,
        degree_v: int,
    ) -> None:
        ctrl = _make_readonly_array(control_points, "control_points")
        if ctrl.ndim != 3 or ctrl.shape[2] != 3:
            raise ValueError(
                f"control_points must have shape (Nu, Nv, 3), got {ctrl.shape}."
            )
        nu, nv, _ = ctrl.shape

        w = _make_readonly_array(weights, "weights")
        if w.shape != (nu, nv):
            raise ValueError(
                f"weights must have shape {(nu, nv)}, got {w.shape}."
            )
        if not np.all(w > 0.0):
            raise ValueError("All NURBS weights must be strictly positive.")

        if isinstance(degree_u, bool) or degree_u < 1 or degree_u >= nu:
            raise ValueError(
                f"degree_u ({degree_u}) must satisfy 1 <= degree_u < Nu ({nu})."
            )
        if isinstance(degree_v, bool) or degree_v < 1 or degree_v >= nv:
            raise ValueError(
                f"degree_v ({degree_v}) must satisfy 1 <= degree_v < Nv ({nv})."
            )

        ku = _make_readonly_array(knots_u, "knots_u")
        kv = _make_readonly_array(knots_v, "knots_v")
        if ku.ndim != 1 or len(ku) != nu + degree_u + 1:
            raise ValueError(
                f"knots_u length must be Nu + degree_u + 1 = {nu + degree_u + 1}, got {len(ku)}."
            )
        if kv.ndim != 1 or len(kv) != nv + degree_v + 1:
            raise ValueError(
                f"knots_v length must be Nv + degree_v + 1 = {nv + degree_v + 1}, got {len(kv)}."
            )
        if np.any(np.diff(ku) < -1e-15) or np.any(np.diff(kv) < -1e-15):
            raise ValueError("Knot vectors must be non-decreasing.")

        self.control_points: np.ndarray = ctrl
        self.weights: np.ndarray = w
        self.knots_u: np.ndarray = ku
        self.knots_v: np.ndarray = kv
        self.degree_u: int = int(degree_u)
        self.degree_v: int = int(degree_v)

        # Precompute homogeneous weighted control points P_w = (w * P, w) for fast evaluation
        pw = np.empty((nu, nv, 4), dtype=np.float64)
        pw[:, :, :3] = ctrl * w[:, :, np.newaxis]
        pw[:, :, 3] = w
        pw.setflags(write=False)
        self._pw: np.ndarray = pw

    @property
    def num_u_ctrl(self) -> int:
        return int(self.control_points.shape[0])

    @property
    def num_v_ctrl(self) -> int:
        return int(self.control_points.shape[1])

    def evaluate(self, u_vals: np.ndarray, v_vals: np.ndarray) -> np.ndarray:
        """Evaluate exact rational surface points on the tensor grid ``u_vals x v_vals``.

        Returns an array of shape ``(len(u_vals), len(v_vals), 3)``.
        """
        u_arr = np.atleast_1d(np.asarray(u_vals, dtype=np.float64))
        v_arr = np.atleast_1d(np.asarray(v_vals, dtype=np.float64))

        Bu, _ = _build_basis_matrices(u_arr, self.num_u_ctrl, self.degree_u, self.knots_u)
        Bv, _ = _build_basis_matrices(v_arr, self.num_v_ctrl, self.degree_v, self.knots_v)

        # Tensor contraction: (Mu, Nu) x (Nu, Nv, 4) x (Mv, Nv) -> (Mu, Mv, 4)
        hom = np.einsum("iu,uvd,jv->ijd", Bu, self._pw, Bv, optimize=True)
        return hom[:, :, :3] / hom[:, :, 3:4]

    def evaluate_point_and_derivatives(
        self, u: float, v: float
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate exact surface point ``S`` and first derivatives ``(S_u, S_v)`` at ``(u, v)``.

        Applies the exact rational quotient rule:
            ``S = A / W``, ``S_u = (A_u - W_u * S) / W``, ``S_v = (A_v - W_v * S) / W``.
        """
        nu = self.num_u_ctrl
        nv = self.num_v_ctrl
        pu = self.degree_u
        pv = self.degree_v

        span_u = find_knot_span(nu - 1, pu, float(u), self.knots_u)
        span_v = find_knot_span(nv - 1, pv, float(v), self.knots_v)

        ders_u = bspline_basis_ders(span_u, float(u), pu, self.knots_u, n_ders=1)
        ders_v = bspline_basis_ders(span_v, float(v), pv, self.knots_v, n_ders=1)

        pw_local = self._pw[
            span_u - pu : span_u + 1,
            span_v - pv : span_v + 1,
            :,
        ]

        # Contractions along u and v
        tmp_0 = np.tensordot(ders_u[0], pw_local, axes=(0, 0))  # (pv+1, 4)
        tmp_u = np.tensordot(ders_u[1], pw_local, axes=(0, 0))  # (pv+1, 4)

        H = ders_v[0] @ tmp_0
        H_u = ders_v[0] @ tmp_u
        H_v = ders_v[1] @ tmp_0

        W = float(H[3])
        S = H[:3] / W
        S_u = (H_u[:3] - float(H_u[3]) * S) / W
        S_v = (H_v[:3] - float(H_v[3]) * S) / W
        return S, S_u, S_v

    def evaluate_grid_with_normals(
        self, num_u: int, num_v: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Evaluate surface points and outward unit normals on a ``(num_u, num_v)`` grid.

        North and south pole normals (``u = 0`` and ``u = 1``) are computed via
        the area-weighted average of incident polar-cap triangle normals so they
        remain smooth and free of NaNs even at collapsed poles or polar dimples.
        """
        if num_u < 3 or num_v < 3:
            raise ValueError(f"num_u and num_v must be >= 3, got ({num_u}, {num_v}).")

        u_vals = np.linspace(0.0, 1.0, num_u, dtype=np.float64)
        v_vals = np.linspace(0.0, 1.0, num_v, endpoint=False, dtype=np.float64)

        Bu, dBu = _build_basis_matrices(
            u_vals, self.num_u_ctrl, self.degree_u, self.knots_u, include_first_deriv=True
        )
        Bv, dBv = _build_basis_matrices(
            v_vals, self.num_v_ctrl, self.degree_v, self.knots_v, include_first_deriv=True
        )
        assert dBu is not None and dBv is not None

        H = np.einsum("iu,uvd,jv->ijd", Bu, self._pw, Bv, optimize=True)
        H_u = np.einsum("iu,uvd,jv->ijd", dBu, self._pw, Bv, optimize=True)
        H_v = np.einsum("iu,uvd,jv->ijd", Bu, self._pw, dBv, optimize=True)

        W = H[:, :, 3:4]
        pts = H[:, :, :3] / W
        S_u = (H_u[:, :, :3] - H_u[:, :, 3:4] * pts) / W
        S_v = (H_v[:, :, :3] - H_v[:, :, 3:4] * pts) / W

        raw_normals = np.cross(S_u, S_v)
        norms = np.linalg.norm(raw_normals, axis=-1)

        unit_normals = np.zeros_like(pts)
        valid = norms > 1e-14
        unit_normals[valid] = raw_normals[valid] / norms[valid, np.newaxis]

        # North pole (row 0): area-weighted sum of incident polar-cap triangle normals
        p_north = pts[0, 0]
        ring1 = pts[1]
        ring1_next = np.roll(ring1, -1, axis=0)
        cap_n = np.sum(np.cross(ring1 - p_north, ring1_next - p_north), axis=0)
        cap_n_len = float(np.linalg.norm(cap_n))
        if cap_n_len > 1e-18:
            north_unit = cap_n / cap_n_len
        else:
            north_unit = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        unit_normals[0, :] = north_unit

        # South pole (row -1): area-weighted sum of incident polar-cap triangle normals
        p_south = pts[-1, 0]
        ring_last = pts[-2]
        ring_last_next = np.roll(ring_last, -1, axis=0)
        cap_s = np.sum(np.cross(ring_last_next - p_south, ring_last - p_south), axis=0)
        cap_s_len = float(np.linalg.norm(cap_s))
        if cap_s_len > 1e-18:
            south_unit = cap_s / cap_s_len
        else:
            south_unit = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        unit_normals[-1, :] = south_unit

        # Fallback for any degenerate interior points (if any) using adjacent quad normals
        bad_interior = ~valid[1:-1]
        if np.any(bad_interior):
            bad_rows, bad_cols = np.where(bad_interior)
            for r_off, c in zip(bad_rows, bad_cols):
                r = int(r_off) + 1
                c_next = (int(c) + 1) % num_v
                c_prev = (int(c) - 1) % num_v
                p_c = pts[r, c]
                n_acc = (
                    np.cross(pts[r + 1, c] - p_c, pts[r, c_next] - p_c)
                    + np.cross(pts[r, c_next] - p_c, pts[r - 1, c] - p_c)
                    + np.cross(pts[r - 1, c] - p_c, pts[r, c_prev] - p_c)
                    + np.cross(pts[r, c_prev] - p_c, pts[r + 1, c] - p_c)
                )
                n_len = float(np.linalg.norm(n_acc))
                if n_len > 1e-18:
                    unit_normals[r, c] = n_acc / n_len
                else:
                    radial = p_c - 0.5 * (p_north + p_south)
                    r_len = float(np.linalg.norm(radial))
                    unit_normals[r, c] = radial / r_len if r_len > 1e-18 else north_unit

        return pts, unit_normals


@dataclass(frozen=True)
class WatertightnessReport:
    """Diagnostic report verifying closed genus-0 manifold watertightness."""

    pole_north_error: float
    pole_south_error: float
    seam_position_error: float
    seam_tangent_error: float
    euler_characteristic: int
    boundary_edge_count: int
    non_manifold_edge_count: int
    volume: float
    is_watertight: bool


@dataclass(frozen=True)
class ShapeMetrics:
    """Geometric and irregularity metrics for a closed 3D NURBS particle."""

    volume: float
    surface_area: float
    equivalent_radius: float
    sphericity: float
    radial_cv: float
    radius_min: float
    radius_max: float
    aspect_ratio_max_min: float
    weight_ratio_max_min: float
    centroid: np.ndarray


def _build_manifold_topology(
    num_u: int, num_v: int
) -> Tuple[np.ndarray, int]:
    """Construct closed genus-0 triangle connectivity for a ``(num_u, num_v)`` pole-collapsed grid.

    Vertex indexing:
      - ``0``: north pole (``u = 0``)
      - ``1 + (i - 1) * num_v + j``: interior ring ``i in 1..num_u-2``, ``j in 0..num_v-1``
      - ``1 + (num_u - 2) * num_v``: south pole (``u = 1``)
    """
    n_rings = num_u - 2
    south_idx = 1 + n_rings * num_v

    j = np.arange(num_v, dtype=np.int64)
    j_next = (j + 1) % num_v

    # North pole fan: (0, ring0[j], ring0[j_next])
    north_tris = np.column_stack(
        (np.zeros(num_v, dtype=np.int64), 1 + j, 1 + j_next)
    )

    # Interior quad strips split consistently
    strip_list = [north_tris]
    for r in range(n_rings - 1):
        base0 = 1 + r * num_v
        base1 = 1 + (r + 1) * num_v
        t1 = np.column_stack((base0 + j, base1 + j, base1 + j_next))
        t2 = np.column_stack((base0 + j, base1 + j_next, base0 + j_next))
        strip_list.append(t1)
        strip_list.append(t2)

    # South pole fan: (south_idx, last_ring[j_next], last_ring[j])
    last_base = 1 + (n_rings - 1) * num_v
    south_tris = np.column_stack(
        (np.full(num_v, south_idx, dtype=np.int64), last_base + j_next, last_base + j)
    )
    strip_list.append(south_tris)

    triangles = np.vstack(strip_list)
    return triangles, south_idx + 1


def _mesh_signed_volume(verts: np.ndarray, tris: np.ndarray) -> float:
    """Compute signed enclosed volume of a closed triangle mesh."""
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    return float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)


def _compute_mesh_vertex_normals(
    verts: np.ndarray, tris: np.ndarray
) -> np.ndarray:
    """Compute area-weighted unit vertex normals for a triangle mesh."""
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    face_normals = np.cross(v1 - v0, v2 - v0)

    vnormals = np.zeros_like(verts)
    np.add.at(vnormals, tris[:, 0], face_normals)
    np.add.at(vnormals, tris[:, 1], face_normals)
    np.add.at(vnormals, tris[:, 2], face_normals)

    lens = np.linalg.norm(vnormals, axis=1)
    good = lens > 1e-18
    vnormals[good] /= lens[good, np.newaxis]
    if not np.all(good):
        center = np.mean(verts, axis=0)
        fallback = verts[~good] - center
        flens = np.linalg.norm(fallback, axis=1, keepdims=True)
        fallback = np.where(flens > 1e-18, fallback / np.maximum(flens, 1e-18), np.array([0.0, 0.0, 1.0]))
        vnormals[~good] = fallback
    return vnormals


def _check_manifold_topology(
    num_verts: int, tris: np.ndarray
) -> Tuple[int, int, int]:
    """Return ``(euler_characteristic, boundary_edge_count, non_manifold_edge_count)``."""
    e0 = tris[:, [0, 1]]
    e1 = tris[:, [1, 2]]
    e2 = tris[:, [2, 0]]
    directed = np.vstack((e0, e1, e2))

    # Undirected edge keys
    u_min = np.minimum(directed[:, 0], directed[:, 1])
    u_max = np.maximum(directed[:, 0], directed[:, 1])
    is_forward = directed[:, 0] < directed[:, 1]

    # Encode (u_min, u_max) into unique int64 keys
    stride = int(num_verts) + 1
    keys = u_min * stride + u_max
    unique_keys, counts = np.unique(keys, return_counts=True)

    # Also verify opposite orientations on every edge shared by 2 faces
    # Count forward occurrences per unique key
    order = np.argsort(keys)
    sorted_keys = keys[order]
    sorted_fwd = is_forward[order].astype(np.int64)
    split_idx = np.flatnonzero(np.diff(sorted_keys)) + 1
    starts = np.concatenate(([0], split_idx))
    fwd_counts = np.add.reduceat(sorted_fwd, starts)

    boundary_edges = int(np.sum(counts == 1))
    bad_orientation = int(np.sum((counts == 2) & (fwd_counts != 1)))
    non_manifold_edges = int(np.sum(counts > 2)) + bad_orientation

    num_edges = len(unique_keys)
    num_faces = len(tris)
    euler = int(num_verts - num_edges + num_faces)
    return euler, boundary_edges, non_manifold_edges


def _is_periodic_knot_vector(knots: np.ndarray, degree: int) -> bool:
    """Detect whether a knot vector is unclamped periodic (not clamped at endpoints)."""
    return bool(
        abs(float(knots[0] - knots[degree])) > 1e-12
        and abs(float(knots[-1] - knots[-(degree + 1)])) > 1e-12
    )


class ClosedNURBSShape:
    """Immutable watertight closed genus-0 3D NURBS particle shape.

    Enforces north/south pole closure, azimuthal seam closure (and C1 tangent
    continuity for periodic v-knots), manifold genus-0 topology, and positive
    outward volume at construction time.
    """

    DEFAULT_SOLVER_GRID: Tuple[int, int] = (16, 24)
    DEFAULT_METRICS_GRID: Tuple[int, int] = (24, 36)

    def __init__(
        self,
        surface: NURBSSurface,
        validate: bool = True,
        solver_grid: Tuple[int, int] = DEFAULT_SOLVER_GRID,
    ) -> None:
        if not isinstance(surface, NURBSSurface):
            raise ValueError(f"surface must be a NURBSSurface, got {type(surface).__name__}.")
        self.surface: NURBSSurface = surface
        self._solver_grid: Tuple[int, int] = (int(solver_grid[0]), int(solver_grid[1]))
        self._tess_cache: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._metrics_cache: Optional[ShapeMetrics] = None
        self._signature_cache: Optional[str] = None
        self._invert_orientation: bool = False

        # Characteristic radius scale from control net for scale-invariant tolerances
        ctrl = surface.control_points
        ctrl_center = np.mean(ctrl, axis=(0, 1))
        ctrl_radii = np.linalg.norm(ctrl - ctrl_center, axis=-1)
        self._scale_radius: float = float(np.max(ctrl_radii))
        if self._scale_radius <= 0.0:
            raise ValueError("Degenerate NURBS control net with zero spatial extent.")

        # Control bounding radius around local origin (exact upper bound via convex hull)
        self.control_bounding_radius: float = float(
            np.max(np.linalg.norm(ctrl, axis=-1))
        )

        # Determine outward orientation from initial tessellation
        test_verts, test_tris = self._raw_tessellate(16, 24)
        vol = _mesh_signed_volume(test_verts, test_tris)
        if abs(vol) <= 1e-18 * (self._scale_radius**3):
            raise ValueError("ClosedNURBSShape has degenerate (near-zero) enclosed volume.")
        if vol < 0.0:
            self._invert_orientation = True

        if validate:
            report = self.check_watertightness(num_u=16, num_v=24)
            if not report.is_watertight:
                raise ValueError(
                    "NURBSSurface violates closed watertightness invariants: "
                    f"pole_north={report.pole_north_error:.3e}, "
                    f"pole_south={report.pole_south_error:.3e}, "
                    f"seam_pos={report.seam_position_error:.3e}, "
                    f"seam_tan={report.seam_tangent_error:.3e}, "
                    f"euler={report.euler_characteristic}, "
                    f"boundary_edges={report.boundary_edge_count}, "
                    f"non_manifold={report.non_manifold_edge_count}, "
                    f"volume={report.volume:.3e}."
                )

        # Precompute chordal error bound for the solver tessellation grid
        self.chordal_error_bound: float = self._compute_chordal_error_bound(
            self._solver_grid[0], self._solver_grid[1]
        )

    @classmethod
    def from_control_net(
        cls,
        control_points: np.ndarray,
        weights: np.ndarray,
        knots_u: np.ndarray,
        knots_v: np.ndarray,
        degree_u: int,
        degree_v: int,
    ) -> "ClosedNURBSShape":
        """Construct a validated ``ClosedNURBSShape`` directly from a control net.

        Serves as the direct entry point for scan-statistics surrogate models
        that predict NURBS control nets and weights.
        """
        surf = NURBSSurface(
            control_points=control_points,
            weights=weights,
            knots_u=knots_u,
            knots_v=knots_v,
            degree_u=degree_u,
            degree_v=degree_v,
        )
        return cls(surface=surf, validate=True)

    def _raw_tessellate(self, num_u: int, num_v: int) -> Tuple[np.ndarray, np.ndarray]:
        """Evaluate raw merged vertices and manifold triangles without orientation flip."""
        if num_u < 3 or num_v < 3:
            raise ValueError(f"num_u and num_v must be >= 3, got ({num_u}, {num_v}).")

        u_vals = np.linspace(0.0, 1.0, num_u, dtype=np.float64)
        v_vals = np.linspace(0.0, 1.0, num_v, endpoint=False, dtype=np.float64)
        grid = self.surface.evaluate(u_vals, v_vals)  # (num_u, num_v, 3)

        p_north = np.mean(grid[0], axis=0, keepdims=True)
        p_south = np.mean(grid[-1], axis=0, keepdims=True)
        interior = grid[1:-1].reshape(-1, 3)

        verts = np.vstack((p_north, interior, p_south))
        tris, _ = _build_manifold_topology(num_u, num_v)
        return verts, tris

    def tessellate(
        self, num_u: int = 16, num_v: int = 24
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return watertight outward-oriented ``(vertices, triangles, vertex_normals)``.

        Merges the north pole, south pole, and azimuthal ``v``-seam so that the
        resulting mesh has Euler characteristic ``2``, zero boundary edges, zero
        non-manifold edges, and strictly positive enclosed volume.
        """
        key = (int(num_u), int(num_v))
        cached = self._tess_cache.get(key)
        if cached is not None:
            return cached[0].copy(), cached[1].copy(), cached[2].copy()

        verts, tris = self._raw_tessellate(key[0], key[1])
        if self._invert_orientation:
            tris = tris[:, [0, 2, 1]].copy()

        vnormals = _compute_mesh_vertex_normals(verts, tris)

        verts.setflags(write=False)
        tris.setflags(write=False)
        vnormals.setflags(write=False)
        self._tess_cache[key] = (verts, tris, vnormals)
        return verts.copy(), tris.copy(), vnormals.copy()

    def _compute_chordal_error_bound(self, num_u: int, num_v: int) -> float:
        """Compute upper bound on chordal deviation between exact NURBS and tessellation.

        Evaluates exact NURBS points at mid-edges and mid-patches of the
        ``(num_u, num_v)`` parameter grid and measures their deviation from the
        linear tessellation triangles.
        """
        u_coarse = np.linspace(0.0, 1.0, num_u, dtype=np.float64)
        v_coarse = np.linspace(0.0, 1.0, num_v, endpoint=False, dtype=np.float64)
        u_mid = 0.5 * (u_coarse[:-1] + u_coarse[1:])
        dv = 1.0 / float(num_v)
        v_mid = v_coarse + 0.5 * dv

        # Evaluate exact surface at coarse grid and mid-patch centers
        grid_c = self.surface.evaluate(u_coarse, v_coarse)
        grid_mid = self.surface.evaluate(u_mid, v_mid)

        # Compare each exact mid-patch point against the bilinear diagonal midpoint
        p00 = grid_c[:-1, :, :]
        p10 = grid_c[1:, :, :]
        p01 = np.roll(p00, -1, axis=1)
        p11 = np.roll(p10, -1, axis=1)

        # In our triangulation, each quad (p00, p10, p11, p01) is split along diagonal (p00, p11).
        # The diagonal midpoint lies directly on the piecewise linear mesh!
        diag_mid = 0.5 * (p00 + p11)
        dev_center = float(np.max(np.linalg.norm(grid_mid - diag_mid, axis=-1)))

        # Also check u-edge midpoints and v-edge midpoints
        grid_u_edge = self.surface.evaluate(u_mid, v_coarse)
        dev_u = float(np.max(np.linalg.norm(grid_u_edge - 0.5 * (p00 + p10), axis=-1)))

        grid_v_edge = self.surface.evaluate(u_coarse[1:-1], v_mid)
        ring_p = grid_c[1:-1]
        ring_p_next = np.roll(ring_p, -1, axis=1)
        dev_v = float(
            np.max(np.linalg.norm(grid_v_edge - 0.5 * (ring_p + ring_p_next), axis=-1))
        )

        # Conservative factor 1.25 covers off-center curvature peaks within a patch
        return 1.25 * max(dev_center, dev_u, dev_v)

    def check_watertightness(
        self, num_u: int = 24, num_v: int = 36
    ) -> WatertightnessReport:
        """Verify analytical pole/seam closure and manifold mesh topology."""
        surf = self.surface
        scale = self._scale_radius

        v_samples = np.linspace(0.0, 1.0, max(num_v, 24), dtype=np.float64)
        u_samples = np.linspace(0.0, 1.0, max(num_u, 20), dtype=np.float64)

        # 1. North and south pole closure
        pole_grid = surf.evaluate(np.array([0.0, 1.0]), v_samples)
        north_pts = pole_grid[0]
        south_pts = pole_grid[1]
        north_ref = np.mean(north_pts, axis=0)
        south_ref = np.mean(south_pts, axis=0)
        pole_north_err = float(np.max(np.linalg.norm(north_pts - north_ref, axis=-1)))
        pole_south_err = float(np.max(np.linalg.norm(south_pts - south_ref, axis=-1)))

        # 2. Azimuthal seam position closure
        seam_grid = surf.evaluate(u_samples, np.array([0.0, 1.0]))
        seam_pos_err = float(
            np.max(np.linalg.norm(seam_grid[:, 0, :] - seam_grid[:, 1, :], axis=-1))
        )

        # 3. Azimuthal seam C1 tangent continuity
        is_periodic_v = _is_periodic_knot_vector(surf.knots_v, surf.degree_v)
        seam_tan_err = 0.0
        for u_val in u_samples[1:-1]:
            _, _, sv0 = surf.evaluate_point_and_derivatives(float(u_val), 0.0)
            _, _, sv1 = surf.evaluate_point_and_derivatives(float(u_val), 1.0)
            err = float(np.linalg.norm(sv0 - sv1))
            if err > seam_tan_err:
                seam_tan_err = err

        # 4. Manifold tessellation invariants
        verts, tris, _ = self.tessellate(num_u=num_u, num_v=num_v)
        euler, boundary_edges, non_manifold_edges = _check_manifold_topology(
            len(verts), tris
        )
        volume = _mesh_signed_volume(verts, tris)

        pos_tol = 1e-11 * scale
        tan_tol = 1e-9 * scale
        tan_ok = (seam_tan_err <= tan_tol) if is_periodic_v else True

        is_wt = bool(
            pole_north_err <= pos_tol
            and pole_south_err <= pos_tol
            and seam_pos_err <= pos_tol
            and tan_ok
            and euler == 2
            and boundary_edges == 0
            and non_manifold_edges == 0
            and volume > 0.0
        )

        return WatertightnessReport(
            pole_north_error=pole_north_err,
            pole_south_error=pole_south_err,
            seam_position_error=seam_pos_err,
            seam_tangent_error=seam_tan_err,
            euler_characteristic=euler,
            boundary_edge_count=boundary_edges,
            non_manifold_edge_count=non_manifold_edges,
            volume=volume,
            is_watertight=is_wt,
        )

    def compute_shape_metrics(
        self, num_u: int = 24, num_v: int = 36
    ) -> ShapeMetrics:
        """Compute exact volume, surface area, sphericity, radial statistics, and centroid."""
        use_default = (num_u, num_v) == self.DEFAULT_METRICS_GRID
        if use_default and self._metrics_cache is not None:
            return self._metrics_cache

        verts, tris, _ = self.tessellate(num_u=num_u, num_v=num_v)
        v0 = verts[tris[:, 0]]
        v1 = verts[tris[:, 1]]
        v2 = verts[tris[:, 2]]

        cross = np.cross(v1 - v0, v2 - v0)
        tri_areas = 0.5 * np.linalg.norm(cross, axis=1)
        surface_area = float(np.sum(tri_areas))

        # Signed tetrahedral volumes relative to origin
        tet_vols = np.einsum("ij,ij->i", v0, np.cross(v1, v2)) / 6.0
        volume = float(np.sum(tet_vols))
        if volume <= 0.0:
            raise ValueError(f"Non-positive enclosed volume: {volume}")

        # Exact volumetric centroid = sum(V_k * (v0 + v1 + v2) / 4) / V
        centroid = np.sum(
            tet_vols[:, np.newaxis] * (v0 + v1 + v2) * 0.25, axis=0
        ) / volume

        eq_radius = float((3.0 * volume / (4.0 * math.pi)) ** (1.0 / 3.0))
        sphericity = float(
            (math.pi ** (1.0 / 3.0)) * ((6.0 * volume) ** (2.0 / 3.0)) / surface_area
        )

        # Area-weighted radial statistics from centroid across triangle centroids
        tri_centers = (v0 + v1 + v2) / 3.0
        radii_verts = np.linalg.norm(verts - centroid, axis=1)
        radii_faces = np.linalg.norm(tri_centers - centroid, axis=1)

        r_mean = float(np.sum(tri_areas * radii_faces) / surface_area)
        r_var = float(np.sum(tri_areas * (radii_faces - r_mean) ** 2) / surface_area)
        radial_cv = float(math.sqrt(max(r_var, 0.0)) / r_mean) if r_mean > 0.0 else 0.0

        r_min = float(np.min(radii_verts))
        r_max = float(np.max(radii_verts))
        aspect_ratio = float(r_max / r_min) if r_min > 0.0 else float("inf")

        w = self.surface.weights
        w_ratio = float(np.max(w) / np.min(w))

        metrics = ShapeMetrics(
            volume=volume,
            surface_area=surface_area,
            equivalent_radius=eq_radius,
            sphericity=sphericity,
            radial_cv=radial_cv,
            radius_min=r_min,
            radius_max=r_max,
            aspect_ratio_max_min=aspect_ratio,
            weight_ratio_max_min=w_ratio,
            centroid=centroid,
        )
        if use_default:
            self._metrics_cache = metrics
        return metrics

    def rigidity_signature(self) -> str:
        """Return deterministic SHA-256 hex digest of the immutable NURBS geometry."""
        if self._signature_cache is not None:
            return self._signature_cache

        h = hashlib.sha256()
        surf = self.surface
        h.update(f"du={surf.degree_u};dv={surf.degree_v};".encode("ascii"))
        for arr in (
            surf.control_points,
            surf.weights,
            surf.knots_u,
            surf.knots_v,
        ):
            h.update(str(arr.shape).encode("ascii"))
            h.update(np.ascontiguousarray(arr, dtype="<f8").tobytes())
        self._signature_cache = h.hexdigest()
        return self._signature_cache
