"""From-scratch 3D NURBS collision detection and independent geometric verifier.

Implements:
  - Exact vectorized Ericson Voronoi-region point-to-triangle closest points,
  - Exact vectorized Van Oosterom & Strackee generalized winding number,
  - Exact vectorized Moller triangle-triangle intersection test,
  - Recursive median-split binary AABB BVH (``SurfaceCollisionMesh``),
  - Pairwise NURBS contact manifold detection & 3D box boundary contact detection,
  - Completely independent finer-grid NURBS packing verifier
    (``verify_nurbs_packing_independent``).

Pure Python + standard NumPy only.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import List, Optional, Tuple

import numpy as np

from fiber_matrix.models.boundary import BoundaryType
from fiber_matrix.models.boundary_3d import BoxDomain3D
from fiber_matrix.models.nurbs import ClosedNURBSShape
from fiber_matrix.models.rigid_particle_3d import RigidNURBSParticle3D


# ---------------------------------------------------------------------------
# Core from-scratch geometric primitives (pure NumPy)
# ---------------------------------------------------------------------------


def closest_points_paired(
    points: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact vectorized Ericson Voronoi-region closest point on triangles ``(a, b, c)``.

    Parameters
    ----------
    points, a, b, c : np.ndarray
        Arrays of shape ``(K, 3)`` representing paired query points and triangles.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        ``(closest, dist_sq)`` with shapes ``(K, 3)`` and ``(K,)``.
    """
    k = len(points)
    if k == 0:
        return np.empty((0, 3), dtype=np.float64), np.empty((0,), dtype=np.float64)

    ab = b - a
    ac = c - a
    ap = points - a

    ab_sq = ab[:, 0] * ab[:, 0] + ab[:, 1] * ab[:, 1] + ab[:, 2] * ab[:, 2]
    ac_sq = ac[:, 0] * ac[:, 0] + ac[:, 1] * ac[:, 1] + ac[:, 2] * ac[:, 2]
    edge_sq = np.maximum(ab_sq, ac_sq)
    eps_l2 = np.maximum(1e-24 * edge_sq, 1e-300)
    eps_l4 = np.maximum(1e-24 * edge_sq * edge_sq, 1e-300)

    d1 = ab[:, 0] * ap[:, 0] + ab[:, 1] * ap[:, 1] + ab[:, 2] * ap[:, 2]
    d2 = ac[:, 0] * ap[:, 0] + ac[:, 1] * ap[:, 1] + ac[:, 2] * ap[:, 2]

    closest = np.empty_like(points)
    done = np.zeros(k, dtype=bool)

    # Vertex region A
    m_a = (d1 <= 0.0) & (d2 <= 0.0)
    if np.any(m_a):
        closest[m_a] = a[m_a]
        done |= m_a

    # Vertex region B
    bp = points - b
    d3 = ab[:, 0] * bp[:, 0] + ab[:, 1] * bp[:, 1] + ab[:, 2] * bp[:, 2]
    d4 = ac[:, 0] * bp[:, 0] + ac[:, 1] * bp[:, 1] + ac[:, 2] * bp[:, 2]
    m_b = (~done) & (d3 >= 0.0) & (d4 <= d3)
    if np.any(m_b):
        closest[m_b] = b[m_b]
        done |= m_b

    # Edge region AB
    vc = d1 * d4 - d3 * d2
    m_ab = (~done) & (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    if np.any(m_ab):
        denom = d1[m_ab] - d3[m_ab]
        valid = np.abs(denom) > eps_l2[m_ab]
        v = np.where(valid, d1[m_ab] / np.where(valid, denom, 1.0), 0.0)
        closest[m_ab] = a[m_ab] + v[:, np.newaxis] * ab[m_ab]
        done |= m_ab

    # Vertex region C
    cp = points - c
    d5 = ab[:, 0] * cp[:, 0] + ab[:, 1] * cp[:, 1] + ab[:, 2] * cp[:, 2]
    d6 = ac[:, 0] * cp[:, 0] + ac[:, 1] * cp[:, 1] + ac[:, 2] * cp[:, 2]
    m_c = (~done) & (d6 >= 0.0) & (d5 <= d6)
    if np.any(m_c):
        closest[m_c] = c[m_c]
        done |= m_c

    # Edge region AC
    vb = d5 * d2 - d1 * d6
    m_ac = (~done) & (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    if np.any(m_ac):
        denom = d2[m_ac] - d6[m_ac]
        valid = np.abs(denom) > eps_l2[m_ac]
        w = np.where(valid, d2[m_ac] / np.where(valid, denom, 1.0), 0.0)
        closest[m_ac] = a[m_ac] + w[:, np.newaxis] * ac[m_ac]
        done |= m_ac

    # Edge region BC
    va = d3 * d6 - d5 * d4
    d43 = d4 - d3
    d56 = d5 - d6
    m_bc = (~done) & (va <= 0.0) & (d43 >= 0.0) & (d56 >= 0.0)
    if np.any(m_bc):
        denom = d43[m_bc] + d56[m_bc]
        valid = np.abs(denom) > eps_l2[m_bc]
        w = np.where(valid, d43[m_bc] / np.where(valid, denom, 1.0), 0.0)
        closest[m_bc] = b[m_bc] + w[:, np.newaxis] * (c[m_bc] - b[m_bc])
        done |= m_bc

    # Interior face region ABC
    m_face = ~done
    if np.any(m_face):
        denom = va[m_face] + vb[m_face] + vc[m_face]
        valid = np.abs(denom) > eps_l4[m_face]
        safe = np.where(valid, denom, 1.0)
        v = np.where(valid, vb[m_face] / safe, 0.0)
        w = np.where(valid, vc[m_face] / safe, 0.0)
        closest[m_face] = (
            a[m_face]
            + v[:, np.newaxis] * ab[m_face]
            + w[:, np.newaxis] * ac[m_face]
        )

    diff = points - closest
    dist_sq = diff[:, 0] * diff[:, 0] + diff[:, 1] * diff[:, 1] + diff[:, 2] * diff[:, 2]
    return closest, dist_sq


def generalized_winding_number(
    points: np.ndarray,
    vertices: np.ndarray,
    triangles: np.ndarray,
    chunk_size: int = 64,
) -> np.ndarray:
    """Compute exact Van Oosterom & Strackee generalized winding number ``W(q)``.

    For a closed outward-oriented triangle mesh, ``W(q) = 1`` strictly inside
    and ``W(q) = 0`` strictly outside (using ``W > 0.5`` as the inside predicate).

    Parameters
    ----------
    points : np.ndarray
        Query point(s) of shape ``(3,)`` or ``(M, 3)``.
    vertices : np.ndarray
        Mesh vertices of shape ``(V, 3)``.
    triangles : np.ndarray
        Mesh triangle indices of shape ``(T, 3)``.
    chunk_size : int, optional
        Number of query points processed per vectorized batch.

    Returns
    -------
    np.ndarray
        1D float64 array of winding numbers of shape ``(M,)``.
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts[np.newaxis, :]
    m = len(pts)
    if m == 0:
        return np.empty((0,), dtype=np.float64)

    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(triangles, dtype=np.int64)
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]

    v0x, v0y, v0z = v0[:, 0][np.newaxis, :], v0[:, 1][np.newaxis, :], v0[:, 2][np.newaxis, :]
    v1x, v1y, v1z = v1[:, 0][np.newaxis, :], v1[:, 1][np.newaxis, :], v1[:, 2][np.newaxis, :]
    v2x, v2y, v2z = v2[:, 0][np.newaxis, :], v2[:, 1][np.newaxis, :], v2[:, 2][np.newaxis, :]

    out = np.empty(m, dtype=np.float64)
    inv_2pi = 1.0 / (2.0 * math.pi)

    for start in range(0, m, chunk_size):
        end = min(start + chunk_size, m)
        q = pts[start:end]
        qx, qy, qz = q[:, 0:1], q[:, 1:2], q[:, 2:3]

        ax = v0x - qx
        ay = v0y - qy
        az = v0z - qz
        bx = v1x - qx
        by = v1y - qy
        bz = v1z - qz
        cx = v2x - qx
        cy = v2y - qy
        cz = v2z - qz

        la = np.sqrt(ax * ax + ay * ay + az * az)
        lb = np.sqrt(bx * bx + by * by + bz * bz)
        lc = np.sqrt(cx * cx + cy * cy + cz * cz)

        # Scalar triple product det([a, b, c]) = a . (b x c)
        num = (
            ax * (by * cz - bz * cy)
            + ay * (bz * cx - bx * cz)
            + az * (bx * cy - by * cx)
        )
        ab = ax * bx + ay * by + az * bz
        bc = bx * cx + by * cy + bz * cz
        ca = cx * ax + cy * ay + cz * az

        den = la * lb * lc + ab * lc + bc * la + ca * lb
        out[start:end] = np.sum(np.arctan2(num, den), axis=1) * inv_2pi

    return out


def _point_in_triangle_2d(
    p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray, eps: float = 1e-12
) -> bool:
    """2D barycentric containment test."""
    v0 = c - a
    v1 = b - a
    v2 = p - a
    dot00 = float(np.dot(v0, v0))
    dot01 = float(np.dot(v0, v1))
    dot02 = float(np.dot(v0, v2))
    dot11 = float(np.dot(v1, v1))
    dot12 = float(np.dot(v1, v2))
    denom = dot00 * dot11 - dot01 * dot01
    if abs(denom) <= max(1e-24 * dot00 * dot11, 1e-300):
        return False
    inv = 1.0 / denom
    u = (dot11 * dot02 - dot01 * dot12) * inv
    v = (dot00 * dot12 - dot01 * dot02) * inv
    return (u >= -eps) and (v >= -eps) and (u + v <= 1.0 + eps)


def _segments_intersect_2d(
    p1: np.ndarray,
    p2: np.ndarray,
    q1: np.ndarray,
    q2: np.ndarray,
    eps: float = 1e-12,
) -> Optional[np.ndarray]:
    """2D segment-segment intersection returning intersection point if hit."""
    r = p2 - p1
    s = q2 - q1
    denom = float(r[0] * s[1] - r[1] * s[0])
    qp = q1 - p1
    r2 = float(np.dot(r, r))
    s2 = float(np.dot(s, s))
    if abs(denom) <= max(1e-12 * math.sqrt(r2 * s2), 1e-300):
        return None
    t = float(qp[0] * s[1] - qp[1] * s[0]) / denom
    u = float(qp[0] * r[1] - qp[1] * r[0]) / denom
    if -eps <= t <= 1.0 + eps and -eps <= u <= 1.0 + eps:
        return p1 + np.clip(t, 0.0, 1.0) * r
    return None


def _coplanar_tri_tri_test(
    a0: np.ndarray,
    a1: np.ndarray,
    a2: np.ndarray,
    b0: np.ndarray,
    b1: np.ndarray,
    b2: np.ndarray,
    normal: np.ndarray,
) -> Tuple[bool, np.ndarray]:
    """Exact 2D-projected intersection test for a coplanar triangle pair."""
    drop = int(np.argmax(np.abs(normal)))
    axes = [ax for ax in range(3) if ax != drop]

    A = (a0, a1, a2)
    B = (b0, b1, b2)
    A2 = [p[axes] for p in A]
    B2 = [p[axes] for p in B]

    # Check edge-edge intersections
    for i in range(3):
        inext = (i + 1) % 3
        for j in range(3):
            jnext = (j + 1) % 3
            hit2d = _segments_intersect_2d(A2[i], A2[inext], B2[j], B2[jnext])
            if hit2d is not None:
                # Reconstruct 3D point along edge A[i] -> A[inext]
                seg2 = A2[inext] - A2[i]
                seg_len2 = float(np.dot(seg2, seg2))
                t = float(np.dot(hit2d - A2[i], seg2) / seg_len2) if seg_len2 > 1e-300 else 0.5
                t = max(0.0, min(1.0, t))
                return True, A[i] + t * (A[inext] - A[i])

    # Check vertex containment in either direction
    for idx in range(3):
        if _point_in_triangle_2d(A2[idx], B2[0], B2[1], B2[2]):
            return True, A[idx].copy()
        if _point_in_triangle_2d(B2[idx], A2[0], A2[1], A2[2]):
            return True, B[idx].copy()

    return False, np.zeros(3, dtype=np.float64)


def _triangle_plane_interval(
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    d0: np.ndarray,
    d1: np.ndarray,
    d2: np.ndarray,
    line_dir: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute 1D projection interval ``[t_min, t_max]`` of triangle-plane intersection along ``line_dir``.

    Returns ``(t_min, t_max, p_ref)`` where ``p_ref`` is the 3D point achieving ``t_min``.
    """
    m = len(v0)
    cand_pts = np.empty((m, 6, 3), dtype=np.float64)
    valid = np.zeros((m, 6), dtype=bool)

    # Vertices directly on plane
    cand_pts[:, 0, :] = v0
    cand_pts[:, 1, :] = v1
    cand_pts[:, 2, :] = v2
    valid[:, 0] = d0 == 0.0
    valid[:, 1] = d1 == 0.0
    valid[:, 2] = d2 == 0.0

    # Edges strictly straddling plane
    for slot, (va, vb, da, db) in enumerate(
        ((v0, v1, d0, d1), (v1, v2, d1, d2), (v2, v0, d2, d0)), start=3
    ):
        cross_mask = (da * db) < 0.0
        valid[:, slot] = cross_mask
        denom = da - db
        safe_denom = np.where(cross_mask, denom, 1.0)
        alpha = np.where(cross_mask, da / safe_denom, 0.0)
        cand_pts[:, slot, :] = va + alpha[:, np.newaxis] * (vb - va)

    proj = np.einsum("mki,mi->mk", cand_pts, line_dir)
    proj_for_min = np.where(valid, proj, np.inf)
    proj_for_max = np.where(valid, proj, -np.inf)

    min_idx = np.argmin(proj_for_min, axis=1)
    t_min = proj_for_min[np.arange(m), min_idx]
    t_max = np.max(proj_for_max, axis=1)
    p_ref = cand_pts[np.arange(m), min_idx, :]
    return t_min, t_max, p_ref


def moller_triangle_triangle_intersect(
    a0: np.ndarray,
    a1: np.ndarray,
    a2: np.ndarray,
    b0: np.ndarray,
    b1: np.ndarray,
    b2: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact vectorized Moller triangle-triangle intersection test.

    Parameters
    ----------
    a0, a1, a2, b0, b1, b2 : np.ndarray
        Arrays of shape ``(K, 3)`` defining ``K`` candidate triangle pairs.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        ``(hit_mask, midpoints)`` where ``hit_mask`` has shape ``(K,)`` (bool)
        and ``midpoints[hit_mask]`` holds 3D intersection segment midpoints.
    """
    k = len(a0)
    hits = np.zeros(k, dtype=bool)
    midpoints = np.zeros((k, 3), dtype=np.float64)
    if k == 0:
        return hits, midpoints

    # Scale-invariant tolerance based on triangle edge lengths
    e_scale = np.maximum.reduce(
        [
            np.linalg.norm(a1 - a0, axis=1),
            np.linalg.norm(a2 - a0, axis=1),
            np.linalg.norm(b1 - b0, axis=1),
            np.linalg.norm(b2 - b0, axis=1),
            np.full(k, 1e-300, dtype=np.float64),
        ]
    )
    eps = 1e-12 * e_scale

    # Plane of triangle B
    n2 = np.cross(b1 - b0, b2 - b0)
    n2_len = np.linalg.norm(n2, axis=1)
    valid_n2 = n2_len > 1e-24 * (e_scale**2)
    if not np.any(valid_n2):
        return hits, midpoints

    n2_unit = np.zeros_like(n2)
    n2_unit[valid_n2] = n2[valid_n2] / n2_len[valid_n2, np.newaxis]

    da0 = np.einsum("ij,ij->i", n2_unit, a0 - b0)
    da1 = np.einsum("ij,ij->i", n2_unit, a1 - b0)
    da2 = np.einsum("ij,ij->i", n2_unit, a2 - b0)
    da0 = np.where(np.abs(da0) <= eps, 0.0, da0)
    da1 = np.where(np.abs(da1) <= eps, 0.0, da1)
    da2 = np.where(np.abs(da2) <= eps, 0.0, da2)

    # Reject pairs where triangle A lies strictly on one side of plane B
    same_side_a = ((da0 > 0.0) & (da1 > 0.0) & (da2 > 0.0)) | (
        (da0 < 0.0) & (da1 < 0.0) & (da2 < 0.0)
    )
    active = valid_n2 & (~same_side_a)
    if not np.any(active):
        return hits, midpoints

    # Plane of triangle A for surviving pairs
    idx_act = np.flatnonzero(active)
    a0_s, a1_s, a2_s = a0[idx_act], a1[idx_act], a2[idx_act]
    b0_s, b1_s, b2_s = b0[idx_act], b1[idx_act], b2[idx_act]
    n2_s = n2_unit[idx_act]
    eps_s = eps[idx_act]
    e_scale_s = e_scale[idx_act]
    da0_s, da1_s, da2_s = da0[idx_act], da1[idx_act], da2[idx_act]

    n1 = np.cross(a1_s - a0_s, a2_s - a0_s)
    n1_len = np.linalg.norm(n1, axis=1)
    valid_n1 = n1_len > 1e-24 * (e_scale_s**2)
    if not np.any(valid_n1):
        return hits, midpoints

    n1_unit = np.zeros_like(n1)
    n1_unit[valid_n1] = n1[valid_n1] / n1_len[valid_n1, np.newaxis]

    db0 = np.einsum("ij,ij->i", n1_unit, b0_s - a0_s)
    db1 = np.einsum("ij,ij->i", n1_unit, b1_s - a0_s)
    db2 = np.einsum("ij,ij->i", n1_unit, b2_s - a0_s)
    db0 = np.where(np.abs(db0) <= eps_s, 0.0, db0)
    db1 = np.where(np.abs(db1) <= eps_s, 0.0, db1)
    db2 = np.where(np.abs(db2) <= eps_s, 0.0, db2)

    same_side_b = ((db0 > 0.0) & (db1 > 0.0) & (db2 > 0.0)) | (
        (db0 < 0.0) & (db1 < 0.0) & (db2 < 0.0)
    )
    surv = valid_n1 & (~same_side_b)
    if not np.any(surv):
        return hits, midpoints

    sub_idx = np.flatnonzero(surv)
    orig_idx = idx_act[sub_idx]

    a0_f, a1_f, a2_f = a0_s[sub_idx], a1_s[sub_idx], a2_s[sub_idx]
    b0_f, b1_f, b2_f = b0_s[sub_idx], b1_s[sub_idx], b2_s[sub_idx]
    n1_f, n2_f = n1_unit[sub_idx], n2_s[sub_idx]
    da0_f, da1_f, da2_f = da0_s[sub_idx], da1_s[sub_idx], da2_s[sub_idx]
    db0_f, db1_f, db2_f = db0[sub_idx], db1[sub_idx], db2[sub_idx]
    eps_f = eps_s[sub_idx]

    line_dir = np.cross(n1_f, n2_f)
    line_len = np.linalg.norm(line_dir, axis=1)
    coplanar = (
        (line_len <= 1e-12)
        | ((da0_f == 0.0) & (da1_f == 0.0) & (da2_f == 0.0))
        | ((db0_f == 0.0) & (db1_f == 0.0) & (db2_f == 0.0))
    )

    # 1. Non-coplanar vectorized 1D interval overlap on the intersection line
    non_cop = ~coplanar
    if np.any(non_cop):
        nc_idx = np.flatnonzero(non_cop)
        d_unit = line_dir[nc_idx] / line_len[nc_idx, np.newaxis]

        ta_min, ta_max, pa_ref = _triangle_plane_interval(
            a0_f[nc_idx], a1_f[nc_idx], a2_f[nc_idx],
            da0_f[nc_idx], da1_f[nc_idx], da2_f[nc_idx],
            d_unit,
        )
        tb_min, tb_max, _ = _triangle_plane_interval(
            b0_f[nc_idx], b1_f[nc_idx], b2_f[nc_idx],
            db0_f[nc_idx], db1_f[nc_idx], db2_f[nc_idx],
            d_unit,
        )

        t_lo = np.maximum(ta_min, tb_min)
        t_hi = np.minimum(ta_max, tb_max)
        ov = (t_lo <= t_hi + eps_f[nc_idx]) & np.isfinite(t_lo) & np.isfinite(t_hi)
        if np.any(ov):
            ov_local = np.flatnonzero(ov)
            target_orig = orig_idx[nc_idx[ov_local]]
            hits[target_orig] = True
            t_mid = 0.5 * (t_lo[ov_local] + t_hi[ov_local])
            midpoints[target_orig] = (
                pa_ref[ov_local]
                + (t_mid - ta_min[ov_local])[:, np.newaxis] * d_unit[ov_local]
            )

    # 2. Coplanar triangle pairs (rare)
    if np.any(coplanar):
        for ci in np.flatnonzero(coplanar):
            hit, mp = _coplanar_tri_tri_test(
                a0_f[ci], a1_f[ci], a2_f[ci], b0_f[ci], b1_f[ci], b2_f[ci], n1_f[ci]
            )
            if hit:
                oi = orig_idx[ci]
                hits[oi] = True
                midpoints[oi] = mp

    return hits, midpoints


# ---------------------------------------------------------------------------
# From-scratch binary AABB BVH collision mesh (solver narrow phase)
# ---------------------------------------------------------------------------


class SurfaceCollisionMesh:
    """Local-space binary AABB BVH built once per ``ClosedNURBSShape``.

    Partitions triangles via recursive longest-axis median splitting down to
    ``max_leaf_tris`` (<= 16), storing both the binary BVH hierarchy and flat
    leaf-AABB arrays for fast vectorized NumPy culling.
    """

    def __init__(
        self,
        shape: ClosedNURBSShape,
        num_u: int = ClosedNURBSShape.DEFAULT_SOLVER_GRID[0],
        num_v: int = ClosedNURBSShape.DEFAULT_SOLVER_GRID[1],
        max_leaf_tris: int = 16,
    ) -> None:
        self.shape: ClosedNURBSShape = shape
        self.num_u: int = int(num_u)
        self.num_v: int = int(num_v)
        self.max_leaf_tris: int = int(max_leaf_tris)

        verts, tris, vnormals = shape.tessellate(num_u=self.num_u, num_v=self.num_v)
        metrics = shape.compute_shape_metrics()

        self.vertices: np.ndarray = verts
        self.vertex_normals: np.ndarray = vnormals
        self.equivalent_radius: float = float(metrics.equivalent_radius)
        self.radius_min: float = float(metrics.radius_min)
        self.radius_max: float = float(metrics.radius_max)
        self.control_bounding_radius: float = float(shape.control_bounding_radius)
        self.volume: float = float(metrics.volume)
        self.chordal_error_bound: float = float(shape.chordal_error_bound)
        self.local_aabb_min: np.ndarray = np.min(verts, axis=0)
        self.local_aabb_max: np.ndarray = np.max(verts, axis=0)
        self.centroid: np.ndarray = metrics.centroid.copy()
        self._circumscribed_radius_sq: float = float(
            np.max(np.sum((verts - self.centroid[np.newaxis, :]) ** 2, axis=1))
        )

        # Compute per-triangle AABBs and centroids for recursive median-split BVH
        raw_v0 = verts[tris[:, 0]]
        raw_v1 = verts[tris[:, 1]]
        raw_v2 = verts[tris[:, 2]]
        raw_tri_min = np.minimum(np.minimum(raw_v0, raw_v1), raw_v2)
        raw_tri_max = np.maximum(np.maximum(raw_v0, raw_v1), raw_v2)
        raw_centroids = (raw_v0 + raw_v1 + raw_v2) / 3.0

        # Build recursive binary AABB BVH and collect contiguous leaf ordering
        ordered_tri_indices: List[int] = []
        leaf_min_list: List[np.ndarray] = []
        leaf_max_list: List[np.ndarray] = []
        leaf_starts_list: List[int] = []
        leaf_ends_list: List[int] = []

        # Tree nodes: (aabb_min, aabb_max, left_child, right_child, leaf_idx)
        node_min_list: List[np.ndarray] = []
        node_max_list: List[np.ndarray] = []
        node_left_list: List[int] = []
        node_right_list: List[int] = []
        node_leaf_list: List[int] = []

        def _build_node(tri_idx: np.ndarray) -> int:
            node_id = len(node_min_list)
            bmin = np.min(raw_tri_min[tri_idx], axis=0)
            bmax = np.max(raw_tri_max[tri_idx], axis=0)
            node_min_list.append(bmin)
            node_max_list.append(bmax)
            node_left_list.append(-1)
            node_right_list.append(-1)
            node_leaf_list.append(-1)

            if len(tri_idx) <= self.max_leaf_tris:
                leaf_id = len(leaf_min_list)
                start = len(ordered_tri_indices)
                ordered_tri_indices.extend(tri_idx.tolist())
                end = len(ordered_tri_indices)
                leaf_min_list.append(bmin)
                leaf_max_list.append(bmax)
                leaf_starts_list.append(start)
                leaf_ends_list.append(end)
                node_leaf_list[node_id] = leaf_id
                return node_id

            extents = bmax - bmin
            axis = int(np.argmax(extents))
            order = np.argsort(raw_centroids[tri_idx, axis])
            mid = len(order) // 2
            left_idx = tri_idx[order[:mid]]
            right_idx = tri_idx[order[mid:]]

            left_child = _build_node(left_idx)
            right_child = _build_node(right_idx)
            node_left_list[node_id] = left_child
            node_right_list[node_id] = right_child
            return node_id

        _build_node(np.arange(len(tris), dtype=np.int64))

        perm = np.asarray(ordered_tri_indices, dtype=np.int64)
        self.triangles: np.ndarray = tris[perm]
        self.tri_v0: np.ndarray = verts[self.triangles[:, 0]]
        self.tri_v1: np.ndarray = verts[self.triangles[:, 1]]
        self.tri_v2: np.ndarray = verts[self.triangles[:, 2]]
        self.tri_aabb_min: np.ndarray = raw_tri_min[perm]
        self.tri_aabb_max: np.ndarray = raw_tri_max[perm]

        raw_fn = np.cross(self.tri_v1 - self.tri_v0, self.tri_v2 - self.tri_v0)
        fn_len = np.linalg.norm(raw_fn, axis=1)
        fn_floor = max(1e-24 * (self.equivalent_radius**2), 1e-300)
        self.tri_normals: np.ndarray = np.where(
            fn_len[:, np.newaxis] > fn_floor,
            raw_fn / np.maximum(fn_len[:, np.newaxis], fn_floor),
            np.array([0.0, 0.0, 1.0], dtype=np.float64),
        )

        self.leaf_min: np.ndarray = np.asarray(leaf_min_list, dtype=np.float64)
        self.leaf_max: np.ndarray = np.asarray(leaf_max_list, dtype=np.float64)
        self.leaf_starts: np.ndarray = np.asarray(leaf_starts_list, dtype=np.int64)
        self.leaf_ends: np.ndarray = np.asarray(leaf_ends_list, dtype=np.int64)

        self.node_min: np.ndarray = np.asarray(node_min_list, dtype=np.float64)
        self.node_max: np.ndarray = np.asarray(node_max_list, dtype=np.float64)
        self.node_left: np.ndarray = np.asarray(node_left_list, dtype=np.int64)
        self.node_right: np.ndarray = np.asarray(node_right_list, dtype=np.int64)
        self.node_leaf: np.ndarray = np.asarray(node_leaf_list, dtype=np.int64)

        # Exact inscribed ball radius around centroid (guaranteed W=1 inside if centroid is inside)
        w_cent = float(generalized_winding_number(self.centroid, verts, self.triangles)[0])
        if w_cent > 0.5:
            _, c_dsq = closest_points_paired(
                np.broadcast_to(self.centroid, (len(self.tri_v0), 3)),
                self.tri_v0,
                self.tri_v1,
                self.tri_v2,
            )
            self._inscribed_radius_sq: float = max(0.0, 0.98 * float(np.min(c_dsq)))
        else:
            self._inscribed_radius_sq = 0.0

    def query_signed_distance(
        self, local_points: np.ndarray, margin: float
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute signed distance, closest surface point, and outward normal in local space.

        Only points strictly inside (``W > 0.5``) or within ``margin`` of the
        surface are evaluated to exact closest points; points strictly outside
        beyond ``margin`` return ``active = False`` for fast culling.

        Returns
        -------
        Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
            ``(active_mask, signed_dist, closest_pts, outward_normals)``.
        """
        pts = np.atleast_2d(np.asarray(local_points, dtype=np.float64))
        m = len(pts)
        active = np.zeros(m, dtype=bool)
        signed_dist = np.full(m, np.inf, dtype=np.float64)
        closest_pts = np.zeros((m, 3), dtype=np.float64)
        outward_normals = np.zeros((m, 3), dtype=np.float64)
        if m == 0:
            return active, signed_dist, closest_pts, outward_normals

        # Exact geometric pre-classification before Van Oosterom-Strackee winding number:
        # 1. Outside local AABB or outside circumscribed sphere -> guaranteed outside (W = 0)
        # 2. Strictly inside inscribed sphere -> guaranteed inside (W = 1)
        # 3. Only points in the shell [r_inscribed, r_circumscribed] inside AABB need winding eval
        in_aabb = (
            (pts[:, 0] >= self.local_aabb_min[0]) & (pts[:, 0] <= self.local_aabb_max[0])
            & (pts[:, 1] >= self.local_aabb_min[1]) & (pts[:, 1] <= self.local_aabb_max[1])
            & (pts[:, 2] >= self.local_aabb_min[2]) & (pts[:, 2] <= self.local_aabb_max[2])
        )
        is_inside = np.zeros(m, dtype=bool)
        if np.any(in_aabb):
            d_cent = pts[in_aabb] - self.centroid[np.newaxis, :]
            r2 = d_cent[:, 0] * d_cent[:, 0] + d_cent[:, 1] * d_cent[:, 1] + d_cent[:, 2] * d_cent[:, 2]
            in_aabb_idx = np.flatnonzero(in_aabb)

            definitely_in = r2 < self._inscribed_radius_sq
            if np.any(definitely_in):
                is_inside[in_aabb_idx[definitely_in]] = True

            need_winding_local = (~definitely_in) & (
                r2 <= self._circumscribed_radius_sq * (1.0 + 1e-12) + 1e-300
            )
            if np.any(need_winding_local):
                w_idx = in_aabb_idx[need_winding_local]
                winding = generalized_winding_number(pts[w_idx], self.vertices, self.triangles)
                is_inside[w_idx] = winding > 0.5

        # Distance from each query point to every leaf AABB: (M, L)
        diff_lo = np.maximum(self.leaf_min[np.newaxis, :, :] - pts[:, np.newaxis, :], 0.0)
        diff_hi = np.maximum(pts[:, np.newaxis, :] - self.leaf_max[np.newaxis, :, :], 0.0)
        d_box = diff_lo + diff_hi
        leaf_dist_sq = (
            d_box[:, :, 0] * d_box[:, :, 0]
            + d_box[:, :, 1] * d_box[:, :, 1]
            + d_box[:, :, 2] * d_box[:, :, 2]
        )

        margin_sq = float(margin) * float(margin)
        # Outside points only need leaves within margin; inside points need true nearest surface
        cand_leaf_mask = leaf_dist_sq <= margin_sq

        if np.any(is_inside):
            # Upper bound on distance to surface from each inside point via furthest corner of closest leaf
            in_idx = np.flatnonzero(is_inside)
            nearest_leaf = np.argmin(leaf_dist_sq[in_idx], axis=1)
            # Distance to farthest point of nearest leaf's AABB is guaranteed >= distance to nearest triangle
            q_in = pts[in_idx]
            lmin = self.leaf_min[nearest_leaf]
            lmax = self.leaf_max[nearest_leaf]
            far_dx = np.maximum(np.abs(q_in - lmin), np.abs(q_in - lmax))
            upper_sq = np.einsum("ij,ij->i", far_dx, far_dx)
            cand_leaf_mask[in_idx] |= leaf_dist_sq[in_idx] <= (
                upper_sq[:, np.newaxis] * (1.0 + 1e-12) + 1e-300
            )

        pt_leaf_rows, pt_leaf_cols = np.where(cand_leaf_mask)
        if len(pt_leaf_rows) == 0:
            return active, signed_dist, closest_pts, outward_normals

        # Expand (point_idx, leaf_idx) into (point_idx, tri_idx) pairs
        counts = self.leaf_ends[pt_leaf_cols] - self.leaf_starts[pt_leaf_cols]
        total_pairs = int(np.sum(counts))
        if total_pairs == 0:
            return active, signed_dist, closest_pts, outward_normals

        pair_pt = np.repeat(pt_leaf_rows, counts)
        # Vectorized segment expansion for triangle indices
        starts_rep = np.repeat(self.leaf_starts[pt_leaf_cols], counts)
        group_offsets = np.repeat(
            np.cumsum(counts) - counts, counts
        )
        pair_tri = starts_rep + (np.arange(total_pairs, dtype=np.int64) - group_offsets)

        cp, dsq = closest_points_paired(
            pts[pair_pt],
            self.tri_v0[pair_tri],
            self.tri_v1[pair_tri],
            self.tri_v2[pair_tri],
        )

        # Reduce per query point to minimum squared distance
        best_dsq = np.full(m, np.inf, dtype=np.float64)
        best_pair = np.full(m, -1, dtype=np.int64)

        # Group-wise argmin over sorted pair_pt (pair_pt is already non-decreasing!)
        unique_pts, first_pos = np.unique(pair_pt, return_index=True)
        last_pos = np.append(first_pos[1:], total_pairs)
        for u_pt, p_start, p_end in zip(unique_pts, first_pos, last_pos):
            local_min = int(np.argmin(dsq[p_start:p_end]))
            g_idx = int(p_start) + local_min
            best_dsq[u_pt] = dsq[g_idx]
            best_pair[u_pt] = g_idx

        found = best_pair >= 0
        dist = np.sqrt(np.maximum(best_dsq, 0.0))
        sd = np.where(is_inside, -dist, dist)

        # Active iff inside OR within margin
        active = found & (is_inside | (dist <= margin))
        if not np.any(active):
            return active, signed_dist, closest_pts, outward_normals

        act_idx = np.flatnonzero(active)
        chosen_pairs = best_pair[act_idx]
        chosen_cp = cp[chosen_pairs]
        chosen_tri = pair_tri[chosen_pairs]
        tri_n = self.tri_normals[chosen_tri]

        signed_dist[act_idx] = sd[act_idx]
        closest_pts[act_idx] = chosen_cp

        # Outward unit normal with exact zero-distance fallback to outward triangle normal
        vec = np.where(
            is_inside[act_idx, np.newaxis],
            chosen_cp - pts[act_idx],
            pts[act_idx] - chosen_cp,
        )
        vec_len = np.linalg.norm(vec, axis=1)
        zero_tol = 1e-12 * max(self.equivalent_radius, 1e-300)
        use_vec = vec_len > zero_tol
        normals = np.where(
            use_vec[:, np.newaxis],
            vec / np.maximum(vec_len[:, np.newaxis], 1e-300),
            tri_n,
        )
        outward_normals[act_idx] = normals
        return active, signed_dist, closest_pts, outward_normals


# ---------------------------------------------------------------------------
# Contact dataclasses & pairwise / boundary contact detectors
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ContactPoint:
    """Single contact point acting on particle A (or a single particle against a wall)."""

    world_point: np.ndarray
    normal_on_a: np.ndarray  # Unit separation normal pushing A away from B / wall
    penetration: float


@dataclass(frozen=True)
class ContactManifold:
    """Contact manifold between two particles (or a particle and its periodic image)."""

    has_contact: bool
    max_penetration: float
    contact_points: List[ContactPoint]


@dataclass(frozen=True)
class NURBSVerificationReport:
    """Result returned by the independent finer-grid NURBS packing verifier."""

    passed: bool
    intersecting_pairs: List[Tuple[int, int]]
    penetrating_point_count: int
    min_clearance: float
    max_penetration: float
    max_boundary_violation: float
    rigidity_preserved: bool


def _transform_aabbs_arvo(
    bmin: np.ndarray, bmax: np.ndarray, M: np.ndarray, t: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact Arvo transform of ``(L, 3)`` AABBs under ``x' = x @ M.T + t``."""
    centers = 0.5 * (bmin + bmax)
    extents = 0.5 * (bmax - bmin)
    new_centers = centers @ M.T + t[np.newaxis, :]
    new_extents = extents @ np.abs(M).T
    return new_centers - new_extents, new_centers + new_extents


def detect_particle_contact(
    particle_a: RigidNURBSParticle3D,
    mesh_a: SurfaceCollisionMesh,
    particle_b: RigidNURBSParticle3D,
    mesh_b: SurfaceCollisionMesh,
    min_gap: float = 0.0,
    shift_b: Optional[np.ndarray] = None,
    R_a: Optional[np.ndarray] = None,
    R_b: Optional[np.ndarray] = None,
) -> ContactManifold:
    """Detect exact surface-surface contact between rigid NURBS particles A and B.

    Combines:
      1. Broad-phase bounding sphere and world AABB culling,
      2. Symmetric vertex-vs-surface BVH signed-distance + winding-number checks,
      3. Unconditional BVH leaf-vs-leaf Moller triangle-triangle intersection checks
         (never gated on vertex penetration, catching edge-piercing contacts),
      4. Deep-overlap / coincident-center separation-normal bias preventing deadlocks.
    """
    pos_a = particle_a.position
    pos_b = particle_b.position if shift_b is None else (particle_b.position + shift_b)

    target_clearance = (
        float(min_gap) + mesh_a.chordal_error_bound + mesh_b.chordal_error_bound
    )

    # 1. Exact conservative broad-phase bounding-sphere check (NURBS convex-hull bound from local origin)
    dx = float(pos_a[0] - pos_b[0])
    dy = float(pos_a[1] - pos_b[1])
    dz = float(pos_a[2] - pos_b[2])
    pos_dist_sq = dx * dx + dy * dy + dz * dz
    max_reach = (
        mesh_a.control_bounding_radius
        + mesh_b.control_bounding_radius
        + target_clearance
    )
    if pos_dist_sq > max_reach * max_reach:
        return ContactManifold(False, 0.0, [])

    if R_a is None:
        R_a = particle_a.rotation_matrix()
    if R_b is None:
        R_b = particle_b.rotation_matrix()

    # Transform A's local AABB and B's local AABB to world for tighter AABB check
    a_wmin, a_wmax = _transform_aabbs_arvo(
        mesh_a.local_aabb_min[np.newaxis, :],
        mesh_a.local_aabb_max[np.newaxis, :],
        R_a,
        pos_a,
    )
    b_wmin, b_wmax = _transform_aabbs_arvo(
        mesh_b.local_aabb_min[np.newaxis, :],
        mesh_b.local_aabb_max[np.newaxis, :],
        R_b,
        pos_b,
    )
    aw0, aw1 = a_wmin[0], a_wmax[0]
    bw0, bw1 = b_wmin[0], b_wmax[0]
    if (
        aw1[0] + target_clearance < bw0[0] or bw1[0] + target_clearance < aw0[0]
        or aw1[1] + target_clearance < bw0[1] or bw1[1] + target_clearance < aw0[1]
        or aw1[2] + target_clearance < bw0[2] or bw1[2] + target_clearance < aw0[2]
    ):
        return ContactManifold(False, 0.0, [])

    # World-space volumetric centroids for deep-overlap detection and escape direction
    centroid_a = pos_a + R_a @ mesh_a.centroid
    centroid_b = pos_b + R_b @ mesh_b.centroid
    center_vec = centroid_a - centroid_b
    center_dist = float(np.linalg.norm(center_vec))

    # Deep-overlap escape direction when centroids are closer than 0.5*(r_min_a + r_min_b)
    r_eq_scale = max(mesh_a.equivalent_radius, mesh_b.equivalent_radius, 1e-300)
    deep_overlap = center_dist < 0.5 * (mesh_a.radius_min + mesh_b.radius_min)
    if center_dist > 1e-12 * r_eq_scale:
        escape_dir = center_vec / center_dist
    else:
        # Deterministic unit tie-breaker from particle indices
        axis = (particle_a.index + 3 * particle_b.index) % 3
        escape_dir = np.zeros(3, dtype=np.float64)
        escape_dir[axis] = 1.0

    contacts: List[ContactPoint] = []
    max_pen = 0.0

    # Relative transforms:
    # A local -> B local: x_B = (x_A @ R_a.T + pos_a - pos_b) @ R_b = x_A @ M_ab.T + t_ab
    M_ab = R_b.T @ R_a
    t_ab = R_b.T @ (pos_a - pos_b)

    M_ba = M_ab.T
    t_ba = R_a.T @ (pos_b - pos_a)

    # 2a. Vertices of A queried against B's BVH
    verts_a_in_b = mesh_a.vertices @ M_ab.T + t_ab[np.newaxis, :]
    b_lo = mesh_b.local_aabb_min - target_clearance
    b_hi = mesh_b.local_aabb_max + target_clearance
    in_b_box = (
        (verts_a_in_b[:, 0] >= b_lo[0]) & (verts_a_in_b[:, 0] <= b_hi[0])
        & (verts_a_in_b[:, 1] >= b_lo[1]) & (verts_a_in_b[:, 1] <= b_hi[1])
        & (verts_a_in_b[:, 2] >= b_lo[2]) & (verts_a_in_b[:, 2] <= b_hi[2])
    )
    if np.any(in_b_box):
        cand_a = verts_a_in_b[in_b_box]
        act_a, sd_a, _, n_local_b = mesh_b.query_signed_distance(cand_a, target_clearance)
        if np.any(act_a):
            pen_a = target_clearance - sd_a[act_a]
            pos_mask = pen_a > 0.0
            if np.any(pos_mask):
                hit_pts_b = cand_a[act_a][pos_mask]
                hit_n_b = n_local_b[act_a][pos_mask]
                hit_pen = pen_a[pos_mask]
                world_pts = hit_pts_b @ R_b.T + pos_b[np.newaxis, :]
                world_ns = hit_n_b @ R_b.T
                for wp, wn, pen in zip(world_pts, world_ns, hit_pen):
                    if deep_overlap:
                        wn = wn + 1.5 * escape_dir
                        wn_len = float(np.linalg.norm(wn))
                        wn = wn / wn_len if wn_len > 1e-12 else escape_dir
                    p_val = float(pen)
                    if p_val > max_pen:
                        max_pen = p_val
                    contacts.append(ContactPoint(wp, wn, p_val))

    # 2b. Vertices of B queried against A's BVH (negate normal so it pushes A away from B)
    verts_b_in_a = mesh_b.vertices @ M_ba.T + t_ba[np.newaxis, :]
    a_lo = mesh_a.local_aabb_min - target_clearance
    a_hi = mesh_a.local_aabb_max + target_clearance
    in_a_box = (
        (verts_b_in_a[:, 0] >= a_lo[0]) & (verts_b_in_a[:, 0] <= a_hi[0])
        & (verts_b_in_a[:, 1] >= a_lo[1]) & (verts_b_in_a[:, 1] <= a_hi[1])
        & (verts_b_in_a[:, 2] >= a_lo[2]) & (verts_b_in_a[:, 2] <= a_hi[2])
    )
    if np.any(in_a_box):
        cand_b = verts_b_in_a[in_a_box]
        act_b, sd_b, _, n_local_a = mesh_a.query_signed_distance(cand_b, target_clearance)
        if np.any(act_b):
            pen_b = target_clearance - sd_b[act_b]
            pos_mask = pen_b > 0.0
            if np.any(pos_mask):
                hit_pts_a = cand_b[act_b][pos_mask]
                hit_n_a = -n_local_a[act_b][pos_mask]  # Pushes A away from B
                hit_pen = pen_b[pos_mask]
                world_pts = hit_pts_a @ R_a.T + pos_a[np.newaxis, :]
                world_ns = hit_n_a @ R_a.T
                for wp, wn, pen in zip(world_pts, world_ns, hit_pen):
                    if deep_overlap:
                        wn = wn + 1.5 * escape_dir
                        wn_len = float(np.linalg.norm(wn))
                        wn = wn / wn_len if wn_len > 1e-12 else escape_dir
                    p_val = float(pen)
                    if p_val > max_pen:
                        max_pen = p_val
                    contacts.append(ContactPoint(wp, wn, p_val))

    # 3. Unconditional BVH leaf-vs-leaf Moller triangle-triangle intersection check
    # Only needed when unexpanded particle AABBs actually overlap (else triangles cannot intersect)
    aabb_overlap_zero = (
        a_wmax[0, 0] >= b_wmin[0, 0] and b_wmax[0, 0] >= a_wmin[0, 0]
        and a_wmax[0, 1] >= b_wmin[0, 1] and b_wmax[0, 1] >= a_wmin[0, 1]
        and a_wmax[0, 2] >= b_wmin[0, 2] and b_wmax[0, 2] >= a_wmin[0, 2]
    )
    if aabb_overlap_zero:
        # Transform B's leaf AABBs into A's local space using Arvo's exact formula
        b_lmin_in_a, b_lmax_in_a = _transform_aabbs_arvo(
            mesh_b.leaf_min, mesh_b.leaf_max, M_ba, t_ba
        )
        leaf_ov = np.all(
            (mesh_a.leaf_max[:, np.newaxis, :] >= b_lmin_in_a[np.newaxis, :, :])
            & (b_lmax_in_a[np.newaxis, :, :] >= mesh_a.leaf_min[:, np.newaxis, :]),
            axis=-1,
        )
    else:
        leaf_ov = np.zeros((0, 0), dtype=bool)
    if np.any(leaf_ov):
        la_ids, lb_ids = np.where(leaf_ov)
        # Transform only B triangles belonging to overlapping leaves into A's local space
        unique_lb = np.unique(lb_ids)
        b_tri_a0 = {}
        b_tri_a1 = {}
        b_tri_a2 = {}
        b_tri_min = {}
        b_tri_max = {}
        b_tri_n = {}
        for lb in unique_lb:
            s_b = int(mesh_b.leaf_starts[lb])
            e_b = int(mesh_b.leaf_ends[lb])
            v0_b = mesh_b.tri_v0[s_b:e_b] @ M_ba.T + t_ba[np.newaxis, :]
            v1_b = mesh_b.tri_v1[s_b:e_b] @ M_ba.T + t_ba[np.newaxis, :]
            v2_b = mesh_b.tri_v2[s_b:e_b] @ M_ba.T + t_ba[np.newaxis, :]
            b_tri_a0[lb] = v0_b
            b_tri_a1[lb] = v1_b
            b_tri_a2[lb] = v2_b
            b_tri_min[lb] = np.minimum(np.minimum(v0_b, v1_b), v2_b)
            b_tri_max[lb] = np.maximum(np.maximum(v0_b, v1_b), v2_b)
            b_tri_n[lb] = mesh_b.tri_normals[s_b:e_b] @ M_ba.T

        pair_a0_list = []
        pair_a1_list = []
        pair_a2_list = []
        pair_b0_list = []
        pair_b1_list = []
        pair_b2_list = []
        pair_na_list = []
        pair_nb_list = []

        for la, lb in zip(la_ids.tolist(), lb_ids.tolist()):
            s_a = int(mesh_a.leaf_starts[la])
            e_a = int(mesh_a.leaf_ends[la])
            tmin_a = mesh_a.tri_aabb_min[s_a:e_a]
            tmax_a = mesh_a.tri_aabb_max[s_a:e_a]
            tmin_b = b_tri_min[lb]
            tmax_b = b_tri_max[lb]

            tri_ov = np.all(
                (tmax_a[:, np.newaxis, :] >= tmin_b[np.newaxis, :, :])
                & (tmax_b[np.newaxis, :, :] >= tmin_a[:, np.newaxis, :]),
                axis=-1,
            )
            if not np.any(tri_ov):
                continue
            ia, ib = np.where(tri_ov)
            pair_a0_list.append(mesh_a.tri_v0[s_a + ia])
            pair_a1_list.append(mesh_a.tri_v1[s_a + ia])
            pair_a2_list.append(mesh_a.tri_v2[s_a + ia])
            pair_b0_list.append(b_tri_a0[lb][ib])
            pair_b1_list.append(b_tri_a1[lb][ib])
            pair_b2_list.append(b_tri_a2[lb][ib])
            pair_na_list.append(mesh_a.tri_normals[s_a + ia])
            pair_nb_list.append(b_tri_n[lb][ib])

        if pair_a0_list:
            pa0 = np.vstack(pair_a0_list)
            pa1 = np.vstack(pair_a1_list)
            pa2 = np.vstack(pair_a2_list)
            pb0 = np.vstack(pair_b0_list)
            pb1 = np.vstack(pair_b1_list)
            pb2 = np.vstack(pair_b2_list)
            pna = np.vstack(pair_na_list)
            pnb = np.vstack(pair_nb_list)

            tri_hits, tri_mids_in_a = moller_triangle_triangle_intersect(
                pa0, pa1, pa2, pb0, pb1, pb2
            )
            if np.any(tri_hits):
                hit_ids = np.flatnonzero(tri_hits)
                mids_world = tri_mids_in_a[hit_ids] @ R_a.T + pos_a[np.newaxis, :]
                # Separation normal pushing A away from B: average (n_B - n_A) in world frame
                n_sep_local = pnb[hit_ids] - pna[hit_ids]
                n_sep_world = n_sep_local @ R_a.T
                pen_floor = max(target_clearance, 0.02 * r_eq_scale)
                for wp, wn in zip(mids_world, n_sep_world):
                    if deep_overlap:
                        wn = wn + 1.5 * escape_dir
                    wn_len = float(np.linalg.norm(wn))
                    if wn_len > 1e-12:
                        wn_unit = wn / wn_len
                    else:
                        wn_unit = escape_dir
                    # Ensure separation normal has positive component along escape_dir when deeply overlapped
                    if deep_overlap and float(np.dot(wn_unit, escape_dir)) < 0.0:
                        wn_unit = escape_dir
                    if pen_floor > max_pen:
                        max_pen = pen_floor
                    contacts.append(ContactPoint(wp, wn_unit, pen_floor))

    if not contacts:
        return ContactManifold(False, 0.0, [])
    return ContactManifold(True, max_pen, contacts)


def detect_boundary_contacts(
    particle: RigidNURBSParticle3D,
    mesh: SurfaceCollisionMesh,
    domain: BoxDomain3D,
    min_gap: float = 0.0,
    wall_clearance: float = 0.0,
    *,
    enforce_finite_walls: bool = True,
    enforce_symmetric_walls: bool = True,
) -> List[ContactPoint]:
    """Detect contacts between a particle's surface and all FINITE / SYMMETRIC box faces.

    - ``FINITE`` face target signed distance: ``wall_clearance + chordal_error_bound``
      (skipped when ``enforce_finite_walls=False``).
    - ``SYMMETRIC`` face target signed distance: ``0.5 * min_gap + chordal_error_bound``
      (ensuring zero overlap and full ``min_gap`` clearance against its mirror image;
      skipped when ``enforce_symmetric_walls=False``).
    """
    world_verts = particle.transform_points(mesh.vertices)
    pad = mesh.chordal_error_bound
    contacts: List[ContactPoint] = []

    for face in domain.boundaries:
        if face.type is BoundaryType.PERIODIC:
            continue
        if face.type is BoundaryType.FINITE:
            if not enforce_finite_walls:
                continue
            target = float(wall_clearance) + pad
        elif face.type is BoundaryType.SYMMETRIC:
            if not enforce_symmetric_walls:
                continue
            target = 0.5 * float(min_gap) + pad
        else:
            continue

        dists = face.get_signed_distance(world_verts)
        pens = target - dists
        viol_idx = np.flatnonzero(pens > 0.0)
        if len(viol_idx) == 0:
            continue

        # Select representative deepest violating vertices (up to 6) for smooth torque + translation
        if len(viol_idx) > 6:
            order = np.argsort(pens[viol_idx])[::-1][:6]
            viol_idx = viol_idx[order]

        inward = face.inward_normal.copy()
        for vid in viol_idx:
            contacts.append(
                ContactPoint(
                    world_point=world_verts[vid].copy(),
                    normal_on_a=inward,
                    penetration=float(pens[vid]),
                )
            )
    return contacts


# ---------------------------------------------------------------------------
# Completely independent finer-grid geometric/surface verifier
# ---------------------------------------------------------------------------


def _evaluate_independent_mesh(
    particle: RigidNURBSParticle3D,
    num_u: int,
    num_v: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Independently re-evaluate exact NURBS surface ``S(u, v)`` without using ``SurfaceCollisionMesh``."""
    surf = particle.shape.surface
    u_vals = np.linspace(0.0, 1.0, num_u, dtype=np.float64)
    v_vals = np.linspace(0.0, 1.0, num_v, endpoint=False, dtype=np.float64)

    grid = surf.evaluate(u_vals, v_vals)
    p_north = np.mean(grid[0], axis=0, keepdims=True)
    p_south = np.mean(grid[-1], axis=0, keepdims=True)
    interior = grid[1:-1].reshape(-1, 3)
    local_verts = np.vstack((p_north, interior, p_south))

    # Build closed genus-0 topology independently
    n_rings = num_u - 2
    south_idx = 1 + n_rings * num_v
    j = np.arange(num_v, dtype=np.int64)
    j_next = (j + 1) % num_v

    tri_blocks = [
        np.column_stack((np.zeros(num_v, dtype=np.int64), 1 + j, 1 + j_next))
    ]
    for r in range(n_rings - 1):
        b0 = 1 + r * num_v
        b1 = 1 + (r + 1) * num_v
        tri_blocks.append(np.column_stack((b0 + j, b1 + j, b1 + j_next)))
        tri_blocks.append(np.column_stack((b0 + j, b1 + j_next, b0 + j_next)))
    last_b = 1 + (n_rings - 1) * num_v
    tri_blocks.append(
        np.column_stack((np.full(num_v, south_idx, dtype=np.int64), last_b + j_next, last_b + j))
    )
    tris = np.vstack(tri_blocks)

    # Ensure strictly positive outward orientation from signed volume
    v0 = local_verts[tris[:, 0]]
    v1 = local_verts[tris[:, 1]]
    v2 = local_verts[tris[:, 2]]
    vol = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)
    if vol < 0.0:
        tris = tris[:, [0, 2, 1]].copy()

    R = particle.rotation_matrix()
    world_verts = local_verts @ R.T + particle.position[np.newaxis, :]
    return local_verts, world_verts, tris, R


def _aabb_gap(
    min_a: np.ndarray, max_a: np.ndarray, min_b: np.ndarray, max_b: np.ndarray
) -> float:
    """Euclidean distance between two axis-aligned bounding boxes (0 if overlapping)."""
    sep = np.maximum(0.0, np.maximum(min_a - max_b, min_b - max_a))
    return float(np.linalg.norm(sep))


def _independent_min_surface_distance(
    verts_a: np.ndarray,
    tris_a: np.ndarray,
    verts_b: np.ndarray,
    tris_b: np.ndarray,
    aabb_a_min: np.ndarray,
    aabb_a_max: np.ndarray,
    aabb_b_min: np.ndarray,
    aabb_b_max: np.ndarray,
    cutoff: float,
) -> float:
    """Compute exact minimum vertex-to-triangle surface distance between meshes A and B.

    Uses standalone AABB pruning to keep runtime fast while remaining exact.
    """
    # Compute tight upper bound from nearest candidate vertices of A and B
    def _box_point_dists(pts: np.ndarray, bmin: np.ndarray, bmax: np.ndarray) -> np.ndarray:
        d = np.maximum(0.0, np.maximum(bmin[np.newaxis, :] - pts, pts - bmax[np.newaxis, :]))
        return np.linalg.norm(d, axis=1)

    da_box = _box_point_dists(verts_a, aabb_b_min, aabb_b_max)
    db_box = _box_point_dists(verts_b, aabb_a_min, aabb_a_max)

    ka = min(len(verts_a), 48)
    kb = min(len(verts_b), 48)
    sub_a = verts_a[np.argpartition(da_box, ka - 1)[:ka]]
    sub_b = verts_b[np.argpartition(db_box, kb - 1)[:kb]]
    diff_vv = sub_a[:, np.newaxis, :] - sub_b[np.newaxis, :, :]
    d_upper = float(np.sqrt(np.min(np.einsum("ijk,ijk->ij", diff_vv, diff_vv))))
    search_rad = min(d_upper, cutoff)
    best_d = d_upper

    # Direction A vertices -> B triangles, then B vertices -> A triangles
    for src_verts, dst_verts, dst_tris, src_box_d, dst_min, dst_max in (
        (verts_a, verts_b, tris_b, da_box, aabb_b_min, aabb_b_max),
        (verts_b, verts_a, tris_a, db_box, aabb_a_min, aabb_a_max),
    ):
        pad = max(1e-12 * max(search_rad, d_upper, 1e-300), 1e-300)
        cand_v_idx = np.flatnonzero(src_box_d <= search_rad + pad)
        if len(cand_v_idx) == 0:
            continue
        q_pts = src_verts[cand_v_idx]

        dv0 = dst_verts[dst_tris[:, 0]]
        dv1 = dst_verts[dst_tris[:, 1]]
        dv2 = dst_verts[dst_tris[:, 2]]
        tmin = np.minimum(np.minimum(dv0, dv1), dv2)
        tmax = np.maximum(np.maximum(dv0, dv1), dv2)

        q_min = np.min(q_pts, axis=0) - (search_rad + pad)
        q_max = np.max(q_pts, axis=0) + (search_rad + pad)
        cand_t_idx = np.flatnonzero(np.all((tmax >= q_min) & (tmin <= q_max), axis=1))
        if len(cand_t_idx) == 0:
            continue

        # Pairwise point-to-triangle AABB cull
        ct_min = tmin[cand_t_idx]
        ct_max = tmax[cand_t_idx]
        d_pt_tbox = np.maximum(
            0.0,
            np.maximum(
                ct_min[np.newaxis, :, :] - q_pts[:, np.newaxis, :],
                q_pts[:, np.newaxis, :] - ct_max[np.newaxis, :, :],
            ),
        )
        d2_pt_tbox = np.einsum("pti,pti->pt", d_pt_tbox, d_pt_tbox)
        p_rows, t_cols = np.where(d2_pt_tbox <= (search_rad + pad) ** 2)
        if len(p_rows) == 0:
            continue

        real_t = cand_t_idx[t_cols]
        _, dsq = closest_points_paired(
            q_pts[p_rows],
            dv0[real_t],
            dv1[real_t],
            dv2[real_t],
        )
        d_min = float(np.sqrt(max(0.0, float(np.min(dsq)))))
        if d_min < best_d:
            best_d = d_min
            search_rad = min(search_rad, best_d)

    return best_d


def _verify_mesh_pair_independent(
    verts_a: np.ndarray,
    tris_a: np.ndarray,
    a_min: np.ndarray,
    a_max: np.ndarray,
    verts_b: np.ndarray,
    tris_b: np.ndarray,
    b_min: np.ndarray,
    b_max: np.ndarray,
    min_gap: float,
    tol: float,
    current_min_clearance: float,
) -> Tuple[bool, int, float, float]:
    """Independently check one pair of meshes for intersection, containment, and clearance.

    Returns ``(intersects, penetrating_points, pair_clearance, pair_penetration)``.
    """
    box_gap = _aabb_gap(a_min, a_max, b_min, b_max)
    check_thresh = float(min_gap) + float(tol)

    if box_gap > check_thresh:
        # Guaranteed zero intersections and zero penetrating points.
        # Compute exact surface distance only if it could tighten min_clearance.
        if box_gap < current_min_clearance:
            d = _independent_min_surface_distance(
                verts_a, tris_a, verts_b, tris_b,
                a_min, a_max, b_min, b_max,
                cutoff=current_min_clearance,
            )
            return False, 0, d, 0.0
        return False, 0, box_gap, 0.0

    intersects = False
    pen_count = 0
    max_pen = 0.0

    # (a) Standalone AABB-culled Moller triangle-triangle intersection test
    if box_gap <= tol:
        va0, va1, va2 = verts_a[tris_a[:, 0]], verts_a[tris_a[:, 1]], verts_a[tris_a[:, 2]]
        vb0, vb1, vb2 = verts_b[tris_b[:, 0]], verts_b[tris_b[:, 1]], verts_b[tris_b[:, 2]]
        ta_min = np.minimum(np.minimum(va0, va1), va2)
        ta_max = np.maximum(np.maximum(va0, va1), va2)
        tb_min = np.minimum(np.minimum(vb0, vb1), vb2)
        tb_max = np.maximum(np.maximum(vb0, vb1), vb2)

        ia_cand = np.flatnonzero(np.all((ta_max >= b_min) & (ta_min <= b_max), axis=1))
        ib_cand = np.flatnonzero(np.all((tb_max >= a_min) & (tb_min <= a_max), axis=1))
        if len(ia_cand) > 0 and len(ib_cand) > 0:
            ov = np.all(
                (ta_max[ia_cand, np.newaxis, :] >= tb_min[np.newaxis, ib_cand, :])
                & (tb_max[np.newaxis, ib_cand, :] >= ta_min[ia_cand, np.newaxis, :]),
                axis=-1,
            )
            if np.any(ov):
                r_a, r_b = np.where(ov)
                fa = ia_cand[r_a]
                fb = ib_cand[r_b]
                hits, _ = moller_triangle_triangle_intersect(
                    va0[fa], va1[fa], va2[fa], vb0[fb], vb1[fb], vb2[fb]
                )
                if np.any(hits):
                    intersects = True

        # (b) Standalone Van Oosterom-Strackee winding number containment test
        va_in_b = np.flatnonzero(np.all((verts_a >= b_min) & (verts_a <= b_max), axis=1))
        if len(va_in_b) > 0:
            w_a = generalized_winding_number(verts_a[va_in_b], verts_b, tris_b)
            in_a = va_in_b[w_a > 0.5]
            if len(in_a) > 0:
                pen_count += len(in_a)
                # Compute penetration depth of deepest penetrating vertex to B's surface
                pts_in = verts_a[in_a]
                # Evaluate exact distance to B's surface
                vb0_all = verts_b[tris_b[:, 0]]
                vb1_all = verts_b[tris_b[:, 1]]
                vb2_all = verts_b[tris_b[:, 2]]
                for p in pts_in[:16]:
                    _, dsq = closest_points_paired(
                        np.broadcast_to(p, (len(tris_b), 3)), vb0_all, vb1_all, vb2_all
                    )
                    depth = float(np.sqrt(max(0.0, float(np.min(dsq)))))
                    if depth > max_pen:
                        max_pen = depth

        vb_in_a = np.flatnonzero(np.all((verts_b >= a_min) & (verts_b <= a_max), axis=1))
        if len(vb_in_a) > 0:
            w_b = generalized_winding_number(verts_b[vb_in_a], verts_a, tris_a)
            in_b = vb_in_a[w_b > 0.5]
            if len(in_b) > 0:
                pen_count += len(in_b)
                pts_in = verts_b[in_b]
                va0_all = verts_a[tris_a[:, 0]]
                va1_all = verts_a[tris_a[:, 1]]
                va2_all = verts_a[tris_a[:, 2]]
                for p in pts_in[:16]:
                    _, dsq = closest_points_paired(
                        np.broadcast_to(p, (len(tris_a), 3)), va0_all, va1_all, va2_all
                    )
                    depth = float(np.sqrt(max(0.0, float(np.min(dsq)))))
                    if depth > max_pen:
                        max_pen = depth

    if intersects or pen_count > 0:
        return intersects, pen_count, -max_pen, max(max_pen, 1e-12 if intersects else 0.0)

    # (c) Minimum pairwise surface clearance
    d_clear = _independent_min_surface_distance(
        verts_a, tris_a, verts_b, tris_b,
        a_min, a_max, b_min, b_max,
        cutoff=max(check_thresh, current_min_clearance),
    )
    gap_deficit = max(0.0, float(min_gap) - d_clear)
    return False, 0, d_clear, gap_deficit


def verify_nurbs_packing_independent(
    particles: Sequence[RigidNURBSParticle3D],
    domain: BoxDomain3D,
    min_gap: float = 0.0,
    wall_clearance: float = 0.0,
    initial_signatures: Optional[Sequence[str]] = None,
    num_u: int = 24,
    num_v: int = 36,
    tol: Optional[float] = None,
) -> NURBSVerificationReport:
    """Independently verify a 3D rigid NURBS particle packing configuration.

    Does NOT share ``SurfaceCollisionMesh``, BVHs, or solver tessellation caches:
      1. Re-evaluates every particle's exact ``NURBSSurface`` on ``(num_u, num_v)``
         (default ``24 x 36``).
      2. Checks all distinct pairs ``(i < j)`` across all periodic shifts,
         all self-periodic pairs ``(i == j, shift != 0)``, and all mirror pairs
         (both ``i < j`` and self-mirror ``i == j``) across ``SYMMETRIC`` faces.
      3. Runs standalone AABB culling + Moller triangle-triangle intersection +
         Van Oosterom-Strackee winding number + exact surface clearance.
      4. Checks all ``FINITE`` and ``SYMMETRIC`` boundaries.
      5. Verifies strict rigidity (SHA-256 signatures, SO(3) orthogonality, and
         landmark pairwise distance preservation).

    When ``tol`` is ``None``, defaults to a scale-invariant ``1e-3 * avg_r_eq``
    (or ``1e-3`` if ``particles`` is empty).
    """
    n_p = len(particles)
    if tol is None:
        if n_p > 0:
            avg_r_eq = float(
                np.mean(
                    [p.shape.compute_shape_metrics().equivalent_radius for p in particles]
                )
            )
            tol_val = 1e-3 * avg_r_eq
        else:
            tol_val = 1e-3
    else:
        tol_val = float(tol)

    rigidity_ok = True

    if initial_signatures is not None:
        if len(initial_signatures) != n_p:
            rigidity_ok = False
        else:
            for p, sig in zip(particles, initial_signatures):
                if p.shape.rigidity_signature() != sig:
                    rigidity_ok = False

    world_verts_list: List[np.ndarray] = []
    tris_list: List[np.ndarray] = []
    aabb_min_list: List[np.ndarray] = []
    aabb_max_list: List[np.ndarray] = []

    for p in particles:
        local_v, world_v, tris, R = _evaluate_independent_mesh(p, num_u=num_u, num_v=num_v)
        # Verify proper SO(3) matrix and landmark pairwise Euclidean distance preservation
        if (
            float(np.max(np.abs(R.T @ R - np.eye(3)))) > 1e-11
            or abs(float(np.linalg.det(R)) - 1.0) > 1e-11
        ):
            rigidity_ok = False

        lm_idx = np.linspace(0, len(local_v) - 1, min(25, len(local_v)), dtype=np.int64)
        lm_loc = local_v[lm_idx]
        lm_wld = world_v[lm_idx]
        d_loc = np.linalg.norm(lm_loc[:, np.newaxis, :] - lm_loc[np.newaxis, :, :], axis=-1)
        d_wld = np.linalg.norm(lm_wld[:, np.newaxis, :] - lm_wld[np.newaxis, :, :], axis=-1)
        r_scale = max(float(np.max(d_loc)), 1e-300)
        if float(np.max(np.abs(d_wld - d_loc))) > 1e-11 * r_scale:
            rigidity_ok = False

        world_verts_list.append(world_v)
        tris_list.append(tris)
        aabb_min_list.append(np.min(world_v, axis=0))
        aabb_max_list.append(np.max(world_v, axis=0))

    # 1. Boundary checks on FINITE and SYMMETRIC faces
    max_boundary_violation = 0.0
    for world_v in world_verts_list:
        for face in domain.boundaries:
            if face.type is BoundaryType.PERIODIC:
                continue
            target = (
                float(wall_clearance)
                if face.type is BoundaryType.FINITE
                else 0.5 * float(min_gap)
            )
            min_d = float(np.min(face.get_signed_distance(world_v)))
            viol = max(0.0, target - min_d)
            if viol > max_boundary_violation:
                max_boundary_violation = viol

    # 2. Pairwise + self-periodic + mirror checks
    intersecting_pairs_set = set()
    total_pen_points = 0
    min_clearance = float("inf")
    max_penetration = 0.0

    shifts_all = domain.get_periodic_shifts(include_zero=True)
    shifts_nonzero = domain.get_periodic_shifts(include_zero=False)

    # 2a. Distinct pairs (i < j) across all periodic shifts (including zero)
    for i in range(n_p):
        va, ta, amin, amax = (
            world_verts_list[i],
            tris_list[i],
            aabb_min_list[i],
            aabb_max_list[i],
        )
        for j in range(i + 1, n_p):
            vb_base, tb, bmin_base, bmax_base = (
                world_verts_list[j],
                tris_list[j],
                aabb_min_list[j],
                aabb_max_list[j],
            )
            for shift in shifts_all:
                bmin = bmin_base + shift
                bmax = bmax_base + shift
                box_gap = _aabb_gap(amin, amax, bmin, bmax)
                if box_gap > float(min_gap) + tol_val and box_gap >= min_clearance:
                    continue
                vb = vb_base if not np.any(shift) else (vb_base + shift[np.newaxis, :])
                hit, pcnt, clear, pen = _verify_mesh_pair_independent(
                    va, ta, amin, amax, vb, tb, bmin, bmax, min_gap, tol_val, min_clearance
                )
                if hit:
                    intersecting_pairs_set.add((particles[i].index, particles[j].index))
                total_pen_points += pcnt
                if clear < min_clearance:
                    min_clearance = clear
                if pen > max_penetration:
                    max_penetration = pen

    # 2b. Self-periodic pairs (i == j) across all non-zero periodic shifts
    if shifts_nonzero:
        for i in range(n_p):
            va, ta, amin, amax = (
                world_verts_list[i],
                tris_list[i],
                aabb_min_list[i],
                aabb_max_list[i],
            )
            for shift in shifts_nonzero:
                bmin = amin + shift
                bmax = amax + shift
                box_gap = _aabb_gap(amin, amax, bmin, bmax)
                if box_gap > float(min_gap) + tol_val and box_gap >= min_clearance:
                    continue
                vb = va + shift[np.newaxis, :]
                hit, pcnt, clear, pen = _verify_mesh_pair_independent(
                    va, ta, amin, amax, vb, ta, bmin, bmax, min_gap, tol_val, min_clearance
                )
                if hit:
                    intersecting_pairs_set.add((particles[i].index, particles[i].index))
                total_pen_points += pcnt
                if clear < min_clearance:
                    min_clearance = clear
                if pen > max_penetration:
                    max_penetration = pen

    # 2c. Mirror pairs (self-mirror i == j and cross-mirror i < j) across every SYMMETRIC face
    sym_faces = [f for f in domain.boundaries if f.type is BoundaryType.SYMMETRIC]
    for face in sym_faces:
        mirror_verts = [face.reflect_point(v) for v in world_verts_list]
        # Reflection reverses triangle orientation -> flip winding to preserve outward normals!
        mirror_tris = [t[:, [0, 2, 1]] for t in tris_list]
        mirror_min = [np.min(v, axis=0) for v in mirror_verts]
        mirror_max = [np.max(v, axis=0) for v in mirror_verts]

        for i in range(n_p):
            va, ta, amin, amax = (
                world_verts_list[i],
                tris_list[i],
                aabb_min_list[i],
                aabb_max_list[i],
            )
            for j in range(i, n_p):
                vb, tb, bmin, bmax = (
                    mirror_verts[j],
                    mirror_tris[j],
                    mirror_min[j],
                    mirror_max[j],
                )
                box_gap = _aabb_gap(amin, amax, bmin, bmax)
                if box_gap > float(min_gap) + tol_val and box_gap >= min_clearance:
                    continue
                hit, pcnt, clear, pen = _verify_mesh_pair_independent(
                    va, ta, amin, amax, vb, tb, bmin, bmax, min_gap, tol_val, min_clearance
                )
                if hit:
                    intersecting_pairs_set.add((particles[i].index, particles[j].index))
                total_pen_points += pcnt
                if clear < min_clearance:
                    min_clearance = clear
                if pen > max_penetration:
                    max_penetration = pen

    intersecting_pairs = sorted(intersecting_pairs_set)
    clearance_ok = (min_clearance >= float(min_gap) - tol_val) if n_p > 0 else True
    passed = bool(
        len(intersecting_pairs) == 0
        and total_pen_points == 0
        and clearance_ok
        and max_boundary_violation <= tol_val
        and rigidity_ok
    )

    return NURBSVerificationReport(
        passed=passed,
        intersecting_pairs=intersecting_pairs,
        penetrating_point_count=int(total_pen_points),
        min_clearance=float(min_clearance),
        max_penetration=float(max_penetration),
        max_boundary_violation=float(max_boundary_violation),
        rigidity_preserved=bool(rigidity_ok),
    )
