"""3D deformable cylinder packing using coupled Uzawa contact-force & Euler-Bernoulli relaxation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np

from fiber_matrix.models.beam import BeamEndCondition
from fiber_matrix.models.boundary import BoundaryType
from fiber_matrix.models.boundary_3d import BoxDomain3D, PlanarBoundary3D
from fiber_matrix.models.coating import CoatingSpec
from fiber_matrix.models.cylinder_3d import DeformableCylinder3D


def closest_points_between_segments(
    p0: Union[Sequence[float], np.ndarray],
    p1: Union[Sequence[float], np.ndarray],
    q0: Union[Sequence[float], np.ndarray],
    q1: Union[Sequence[float], np.ndarray],
) -> Tuple[float, float, float, np.ndarray, np.ndarray]:
    """Compute exact closest points and distance between two 3D line segments.

    Handles skew, intersecting, parallel (overlapping and disjoint), collinear,
    endpoint-clamped, and degenerate zero-length segments cleanly without NaN.

    Returns
    -------
    Tuple[float, float, float, np.ndarray, np.ndarray]
        ``(dist, u, v, cp_p, cp_q)`` with ``u, v in [0, 1]``.
    """
    a0 = np.asarray(p0, dtype=np.float64)
    a1 = np.asarray(p1, dtype=np.float64)
    b0 = np.asarray(q0, dtype=np.float64)
    b1 = np.asarray(q1, dtype=np.float64)

    d1 = a1 - a0
    d2 = b1 - b0
    r = a0 - b0

    a = float(np.dot(d1, d1))
    e = float(np.dot(d2, d2))
    f = float(np.dot(d2, r))

    eps_deg = max(1e-300, 1e-28 * max(a, e))
    if a <= eps_deg and e <= eps_deg:
        u = 0.0
        v = 0.0
    elif a <= eps_deg:
        u = 0.0
        v = min(1.0, max(0.0, f / e))
    elif e <= eps_deg:
        v = 0.0
        c = float(np.dot(d1, r))
        u = min(1.0, max(0.0, -c / a))
    else:
        c = float(np.dot(d1, r))
        b = float(np.dot(d1, d2))
        denom = a * e - b * b

        if denom <= 1e-14 * a * e:
            # Parallel or collinear segments: pick midpoint of overlap interval if any.
            u_q0 = -c / a
            u_q1 = (-c + b) / a
            u_lo = min(u_q0, u_q1)
            u_hi = max(u_q0, u_q1)
            ov_lo = max(0.0, u_lo)
            ov_hi = min(1.0, u_hi)
            if ov_lo <= ov_hi:
                u = 0.5 * (ov_lo + ov_hi)
            elif u_hi < 0.0:
                u = 0.0
            else:
                u = 1.0
            v = min(1.0, max(0.0, (b * u + f) / e))
        else:
            u = min(1.0, max(0.0, (b * f - c * e) / denom))
            t_nom = b * u + f
            if t_nom < 0.0:
                v = 0.0
                u = min(1.0, max(0.0, -c / a))
            elif t_nom > e:
                v = 1.0
                u = min(1.0, max(0.0, (b - c) / a))
            else:
                v = t_nom / e

    cp_p = a0 + u * d1
    cp_q = b0 + v * d2
    dist = float(np.linalg.norm(cp_p - cp_q))
    return dist, u, v, cp_p, cp_q


def _closest_points_polylines_matrix(
    pts_a: np.ndarray, pts_b: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized exact segment-to-segment distances between two 3D polylines.

    Parameters
    ----------
    pts_a : np.ndarray
        Shape ``(Ma, 3)`` polyline vertices (``Na = Ma - 1`` segments).
    pts_b : np.ndarray
        Shape ``(Mb, 3)`` polyline vertices (``Nb = Mb - 1`` segments).

    Returns
    -------
    Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ``(dist, u, v, diff)`` where ``dist, u, v`` have shape ``(Na, Nb)``
        and ``diff = cp_a - cp_b`` has shape ``(Na, Nb, 3)``.
    """
    p0 = pts_a[:-1, np.newaxis, :]
    d1 = (pts_a[1:] - pts_a[:-1])[:, np.newaxis, :]
    q0 = pts_b[:-1][np.newaxis, :, :]
    d2 = (pts_b[1:] - pts_b[:-1])[np.newaxis, :, :]

    r = p0 - q0
    a = np.sum(d1 * d1, axis=2)  # (Na, 1)
    e = np.sum(d2 * d2, axis=2)  # (1, Nb)
    b = np.sum(d1 * d2, axis=2)  # (Na, Nb)
    c = np.sum(d1 * r, axis=2)   # (Na, Nb)
    f = np.sum(d2 * r, axis=2)   # (Na, Nb)
    denom = a * e - b * b

    eps_deg = np.maximum(1e-300, 1e-28 * np.maximum(a, e))
    deg_a = a <= eps_deg
    deg_e = e <= eps_deg
    safe_a = np.where(deg_a, 1.0, a)
    safe_e = np.where(deg_e, 1.0, e)

    par_mask = denom <= 1e-14 * a * e
    safe_denom = np.where(par_mask, 1.0, denom)

    # General non-parallel branch
    u_np = np.clip((b * f - c * e) / safe_denom, 0.0, 1.0)
    t_nom = b * u_np + f
    v_np = np.clip(t_nom / safe_e, 0.0, 1.0)
    u_np = np.where(
        t_nom < 0.0,
        np.clip(-c / safe_a, 0.0, 1.0),
        np.where(t_nom > e, np.clip((b - c) / safe_a, 0.0, 1.0), u_np),
    )

    # Parallel / collinear branch
    u_q0 = -c / safe_a
    u_q1 = (-c + b) / safe_a
    u_lo = np.minimum(u_q0, u_q1)
    u_hi = np.maximum(u_q0, u_q1)
    ov_lo = np.maximum(0.0, u_lo)
    ov_hi = np.minimum(1.0, u_hi)
    u_par = np.where(
        ov_lo <= ov_hi,
        0.5 * (ov_lo + ov_hi),
        np.where(u_hi < 0.0, 0.0, 1.0),
    )
    v_par = np.clip((b * u_par + f) / safe_e, 0.0, 1.0)

    u = np.where(par_mask, u_par, u_np)
    v = np.where(par_mask, v_par, v_np)

    # Degenerate guards
    if np.any(deg_a) or np.any(deg_e):
        u = np.where(deg_a, 0.0, np.where(deg_e, np.clip(-c / safe_a, 0.0, 1.0), u))
        v = np.where(deg_e, 0.0, np.where(deg_a, np.clip(f / safe_e, 0.0, 1.0), v))

    diff = r + u[:, :, np.newaxis] * d1 - v[:, :, np.newaxis] * d2
    dist = np.linalg.norm(diff, axis=2)
    return dist, u, v, diff


def _fallback_unit_normal(dir_a: np.ndarray, idx_a: int, idx_b: int) -> np.ndarray:
    """Deterministic unit separation normal perpendicular to ``dir_a`` for coincident centers."""
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(dir_a[0]) < 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    n = ref - float(np.dot(ref, dir_a)) * dir_a
    norm = float(np.linalg.norm(n))
    if norm <= 1e-12:
        n = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    else:
        n /= norm
    # Deterministic angular twist by pair indices to avoid symmetric deadlocks.
    angle = 0.61803398875 * math.pi * (idx_a * 7 + idx_b * 13 + 1)
    perp = np.cross(dir_a, n)
    p_norm = float(np.linalg.norm(perp))
    if p_norm > 1e-12:
        perp /= p_norm
        n = math.cos(angle) * n + math.sin(angle) * perp
        n /= float(np.linalg.norm(n))
    return n


def _project_out_normals(vec: np.ndarray, normals: List[np.ndarray]) -> np.ndarray:
    """Remove components of ``vec`` along each unit normal in ``normals``."""
    out = vec.copy()
    for n in normals:
        out -= float(np.dot(out, n)) * n
    return out


def _compute_cylinder_periodic_shifts(
    cyl_list: Sequence[DeformableCylinder3D],
    domain: BoxDomain3D,
) -> List[np.ndarray]:
    """Compute periodic shift lattice covering all cylinders (including multi-cell continuous wraps)."""
    has_cont = any(c.continuous for c in cyl_list)
    if not has_cont:
        return domain.get_periodic_shifts(include_zero=True)

    max_img = [1, 1, 1]
    for a in range(3):
        if not domain.periodic_axes[a]:
            max_img[a] = 0
        elif a in (0, 1):
            max_span = 0.0
            for c in cyl_list:
                a_min, a_max = c.get_aabb()
                span = float(a_max[a] - a_min[a])
                if span > max_span:
                    max_span = span
            need = max(1, int(math.ceil(max_span / float(domain.dims[a]))) + 1)
            max_img[a] = min(need, 6)
        else:
            max_img[a] = 1
    return domain.get_periodic_shifts(include_zero=True, max_image=tuple(max_img))


def _self_excluded_shift_mask(
    cyl: DeformableCylinder3D,
    shifts_arr: np.ndarray,
    shift_is_zero: np.ndarray,
    domain: BoxDomain3D,
) -> np.ndarray:
    """Boolean mask of shifts that represent ``cyl`` itself or its own z-continuation."""
    excl = shift_is_zero.copy()
    if not (cyl.continuous and domain.periodic_axes[2]):
        return excl
    lz = float(domain.dims[2])
    if lz <= 0.0:
        return excl
    cont_vec = cyl.continuation_vector()
    tol = 1e-4 * max(float(np.min(domain.dims)), cyl.radius)
    kz = np.rint(shifts_arr[:, 2] / lz)
    nonzero_z = np.abs(kz) >= 0.5
    if np.any(nonzero_z):
        expected = kz[:, np.newaxis] * cont_vec[np.newaxis, :]
        dist = np.linalg.norm(shifts_arr - expected, axis=1)
        excl = excl | (nonzero_z & (dist <= tol))
    return excl


@dataclass
class CylinderPackingResult:
    """Summary and outputs of a 3D deformable cylinder packing solve."""

    converged: bool
    iterations: int
    max_overlap: float
    max_boundary_violation: float
    mean_max_deflection: float
    max_deflection: float
    total_bending_energy: float
    mean_max_curvature: float
    mean_misalignment_deg: float
    mean_rms_tangent_misalignment_deg: float
    mean_max_bending_angle_deg: float
    volume_fraction: float
    cylinders: List[DeformableCylinder3D]


@dataclass
class CylinderVerificationReport:
    """Independent dense verification report for 3D deformable cylinder packing."""

    passed: bool
    max_overlap: float
    max_boundary_violation: float
    max_equilibrium_residual: float
    min_clearance: float
    overlapping_pairs: List[Tuple[int, int]] = field(default_factory=list)
    boundary_violations: List[Tuple[int, str]] = field(default_factory=list)


class DeformableCylinderPackingSolver3D:
    """Coupled compliance-normalized Uzawa contact-force & Euler-Bernoulli solver."""

    def __init__(
        self,
        min_spacing_ratio: float = 0.05,
        iterations_max: int = 800,
        bending_relaxation: float = 0.25,
        rigid_mobility: float = 0.35,
        samples_per_element: int = 2,
        tol: Optional[float] = None,
        iteration_callback: Optional[Callable[[int, float, float], None]] = None,
    ) -> None:
        if not math.isfinite(min_spacing_ratio) or min_spacing_ratio < 0.0:
            raise ValueError("min_spacing_ratio must be finite and >= 0.")
        if iterations_max < 1:
            raise ValueError("iterations_max must be >= 1.")
        if not (0.0 < bending_relaxation <= 0.5):
            raise ValueError("bending_relaxation must be in (0, 0.5].")
        if not (0.0 <= rigid_mobility <= 1.0):
            raise ValueError("rigid_mobility must be in [0, 1].")
        if samples_per_element < 1:
            raise ValueError("samples_per_element must be >= 1.")
        if tol is not None and (not math.isfinite(tol) or tol <= 0.0):
            raise ValueError("tol must be None or a positive finite float.")

        self.min_spacing_ratio: float = float(min_spacing_ratio)
        self.iterations_max: int = int(iterations_max)
        self.bending_relaxation: float = float(bending_relaxation)
        self.rigid_mobility: float = float(rigid_mobility)
        self.samples_per_element: int = int(samples_per_element)
        self.tol: Optional[float] = None if tol is None else float(tol)
        self.iteration_callback = iteration_callback

    def solve(
        self,
        cylinders: Sequence[DeformableCylinder3D],
        domain: BoxDomain3D,
    ) -> CylinderPackingResult:
        """Iteratively resolve overlaps and boundary violations via coupled bending & translation."""
        cyl_list = list(cylinders)
        n_cyl = len(cyl_list)
        if n_cyl == 0:
            return CylinderPackingResult(
                converged=True,
                iterations=0,
                max_overlap=0.0,
                max_boundary_violation=0.0,
                mean_max_deflection=0.0,
                max_deflection=0.0,
                total_bending_energy=0.0,
                mean_max_curvature=0.0,
                mean_misalignment_deg=0.0,
                mean_rms_tangent_misalignment_deg=0.0,
                mean_max_bending_angle_deg=0.0,
                volume_fraction=0.0,
                cylinders=[],
            )

        avg_radius = float(np.mean([c.radius for c in cyl_list]))
        min_gap = 2.0 * avg_radius * self.min_spacing_ratio
        eff_tol = self.tol if self.tol is not None else 1e-6 * avg_radius
        dist_eps = 1e-12 * avg_radius

        # Precompute polyline sample grids per cylinder.
        s_grids: List[np.ndarray] = []
        s_mids_grids: List[np.ndarray] = []
        for c in cyl_list:
            n_seg = c.beam.num_elements * self.samples_per_element
            s_arr = np.linspace(0.0, c.length, n_seg + 1)
            s_grids.append(s_arr)
            s_mids_grids.append(0.5 * (s_arr[:-1] + s_arr[1:]))

        # Detect SYMMETRIC-snapped aligned cylinders once at start.
        sym_boundaries: List[PlanarBoundary3D] = [
            b for b in domain.boundaries if b.type is BoundaryType.SYMMETRIC
        ]
        fin_boundaries: List[PlanarBoundary3D] = [
            b for b in domain.boundaries if b.type is BoundaryType.FINITE
        ]
        non_periodic_boundaries: List[PlanarBoundary3D] = fin_boundaries + sym_boundaries

        snapped_faces: List[set] = [set() for _ in range(n_cyl)]
        snapped_normals: List[List[np.ndarray]] = [[] for _ in range(n_cyl)]
        for i, c in enumerate(cyl_list):
            for b in sym_boundaries:
                sd_mid = abs(float(b.get_signed_distance(c.midpoint)))
                tn = abs(float(np.dot(c.direction, b.inward_normal)))
                if sd_mid <= 1e-6 * c.radius and tn <= 1e-6:
                    snapped_faces[i].add(b.name)
                    snapped_normals[i].append(b.inward_normal.copy())
                    # Snap midpoint exactly onto plane.
                    c.midpoint = c.midpoint - float(b.get_signed_distance(c.midpoint)) * b.inward_normal

        # Ensure initial beam solutions are consistent with current loads and midpoints wrapped.
        for c in cyl_list:
            if c.continuous:
                c.midpoint[2] = float(domain.center[2])
            c.midpoint = domain.wrap_point(c.midpoint)
            c.solve_beam()

        periodic_shifts = _compute_cylinder_periodic_shifts(cyl_list, domain)
        shifts_arr = np.asarray(periodic_shifts, dtype=np.float64)
        shift_eps = 1e-12 * float(np.min(domain.dims))
        shift_is_zero = np.linalg.norm(shifts_arr, axis=1) < shift_eps

        omega_bend = self.bending_relaxation
        omega_rigid = 0.95
        mu_rigid = self.rigid_mobility
        rigid_momentum = 0.80
        rigid_vel = np.zeros((n_cyl, 3), dtype=np.float64)

        clean_passes = 0
        converged = False
        iterations_done = 0
        last_max_overlap = 0.0
        last_max_bviol = 0.0

        for it in range(1, self.iterations_max + 1):
            iterations_done = it

            # 1. Evaluate deformed polylines, exact mid-segment Hermite sagitta pads, and AABBs.
            polylines: List[np.ndarray] = []
            sagitta_pads: List[float] = []
            aabbs_min: List[np.ndarray] = []
            aabbs_max: List[np.ndarray] = []
            for i, c in enumerate(cyl_list):
                pts = c.get_centerline_points(s_grids[i])
                pts_mid_exact = c.get_centerline_points(s_mids_grids[i])
                pts_mid_chord = 0.5 * (pts[:-1] + pts[1:])
                sag = float(np.max(np.linalg.norm(pts_mid_exact - pts_mid_chord, axis=1)))
                polylines.append(pts)
                sagitta_pads.append(sag)
                pad = c.radius + sag
                aabbs_min.append(pts.min(axis=0) - pad)
                aabbs_max.append(pts.max(axis=0) + pad)

            # Track per-element minimum surplus clearance for stale load unloading.
            elem_min_surplus: List[np.ndarray] = [
                np.full(c.beam.num_elements, np.inf, dtype=np.float64) for c in cyl_list
            ]

            # Collect active contacts grouped by obstacle (pair or wall) so every active
            # neighbor/wall gets balanced weight 1 / obstacle_counts[i] rather than diluting
            # localized contacts by multi-segment contacts from other neighbors.
            # Pair contact tuple: (i, j, s_i, s_j, normal_j_to_i, delta, unif_i, unif_j, m_pair, is_self)
            pair_contacts: List[
                Tuple[int, int, float, float, np.ndarray, float, float, float, int, bool]
            ] = []
            # Wall contact tuple: (i, s_i, inward_normal, delta, unif_i, m_wall)
            wall_contacts: List[Tuple[int, float, np.ndarray, float, float, int]] = []
            obstacle_counts = np.zeros(n_cyl, dtype=np.int64)

            max_overlap = 0.0
            max_bviol = 0.0

            # 2. Pairwise cylinder-cylinder checks across all periodic shifts (including self-periodic).
            for i in range(n_cyl):
                ci = cyl_list[i]
                pts_i = polylines[i]
                min_i = aabbs_min[i]
                max_i = aabbs_max[i]
                r_i = ci.radius
                sag_i = sagitta_pads[i]
                spe = self.samples_per_element
                seg_len_i = ci.length / float(len(pts_i) - 1)

                for j in range(i, n_cyl):
                    cj = cyl_list[j]
                    pts_j_base = polylines[j]
                    min_j_base = aabbs_min[j]
                    max_j_base = aabbs_max[j]
                    r_j = cj.radius
                    sag_j = sagitta_pads[j]
                    seg_len_j = cj.length / float(len(pts_j_base) - 1)

                    base_clear = r_i + r_j + min_gap
                    thresh = base_clear + sag_i + sag_j + 0.5 * eff_tol
                    broad_margin = min_gap + 0.1 * max(r_i, r_j) + 0.5 * eff_tol
                    is_self = i == j

                    # Vectorized AABB broad-phase across all periodic shifts.
                    shifted_min_j = min_j_base[np.newaxis, :] + shifts_arr
                    shifted_max_j = max_j_base[np.newaxis, :] + shifts_arr
                    cand_mask = np.all(
                        (max_i[np.newaxis, :] + broad_margin) >= shifted_min_j, axis=1
                    ) & np.all(
                        (shifted_max_j + broad_margin) >= min_i[np.newaxis, :], axis=1
                    )
                    if is_self:
                        self_excl = _self_excluded_shift_mask(
                            ci, shifts_arr, shift_is_zero, domain
                        )
                        cand_mask = cand_mask & (~self_excl)
                    cand_indices = np.nonzero(cand_mask)[0]

                    for s_idx in cand_indices:
                        shift = shifts_arr[s_idx]
                        pts_j = pts_j_base if shift_is_zero[s_idx] else (pts_j_base + shift)
                        dist_mat, u_mat, v_mat, diff_mat = _closest_points_polylines_matrix(
                            pts_i, pts_j
                        )

                        # Update element surplus clearance for unloading.
                        surplus_mat = dist_mat - thresh
                        min_per_seg_i = np.min(surplus_mat, axis=1)
                        # Reshape (num_elements, spe) -> min over samples_per_element
                        min_per_elem_i = np.min(
                            min_per_seg_i.reshape(ci.beam.num_elements, spe), axis=1
                        )
                        np.minimum(elem_min_surplus[i], min_per_elem_i, out=elem_min_surplus[i])
                        if not is_self:
                            min_per_seg_j = np.min(surplus_mat, axis=0)
                            min_per_elem_j = np.min(
                                min_per_seg_j.reshape(cj.beam.num_elements, spe), axis=1
                            )
                            np.minimum(elem_min_surplus[j], min_per_elem_j, out=elem_min_surplus[j])

                        # Report physical overlap (including sagitta padding for exact Hermite safety)
                        min_dist_val = float(np.min(dist_mat))
                        phys_ov = (base_clear + sag_i + sag_j) - min_dist_val
                        if phys_ov > max_overlap:
                            max_overlap = phys_ov

                        if min_dist_val >= thresh:
                            continue

                        # Uniform-span overlap component (pure rigid-body mode when entire span overlaps).
                        unif_i = (
                            max(0.0, float(np.min(thresh - np.min(dist_mat, axis=1))))
                            if (mu_rigid > 0.0 and not is_self)
                            else 0.0
                        )
                        unif_j = (
                            max(0.0, float(np.min(thresh - np.min(dist_mat, axis=0))))
                            if (mu_rigid > 0.0 and not is_self)
                            else 0.0
                        )

                        # Collect worst contact per segment of i and per segment of j (deduplicated)
                        # to avoid O(N_seg^2) duplicate contact multiplication on parallel segments.
                        selected_pairs = set()
                        best_j_for_i = np.argmin(dist_mat, axis=1)
                        for ei in range(dist_mat.shape[0]):
                            ej = int(best_j_for_i[ei])
                            if dist_mat[ei, ej] < thresh:
                                selected_pairs.add((ei, ej))
                        if not is_self:
                            best_i_for_j = np.argmin(dist_mat, axis=0)
                            for ej in range(dist_mat.shape[1]):
                                ei = int(best_i_for_j[ej])
                                if dist_mat[ei, ej] < thresh:
                                    selected_pairs.add((ei, ej))

                        pair_entries = []
                        for ei, ej in selected_pairs:
                            d_val = float(dist_mat[ei, ej])
                            delta = thresh - d_val
                            if delta <= 0.0:
                                continue
                            if d_val > dist_eps:
                                normal = diff_mat[ei, ej] / d_val
                            else:
                                normal = _fallback_unit_normal(ci.direction, i, j)
                            s_i = (ei + float(u_mat[ei, ej])) * seg_len_i
                            s_j = (ej + float(v_mat[ei, ej])) * seg_len_j
                            pair_entries.append((s_i, s_j, normal, delta))

                        m_pair = len(pair_entries)
                        if m_pair > 0:
                            obstacle_counts[i] += 1
                            if is_self:
                                obstacle_counts[i] += 1
                            else:
                                obstacle_counts[j] += 1
                            for s_i, s_j, normal, delta in pair_entries:
                                pair_contacts.append(
                                    (
                                        i,
                                        j,
                                        s_i,
                                        s_j,
                                        normal,
                                        delta,
                                        unif_i,
                                        unif_j,
                                        m_pair,
                                        is_self,
                                    )
                                )

            # 3. FINITE and SYMMETRIC boundary checks.
            for i, c in enumerate(cyl_list):
                if not non_periodic_boundaries:
                    break
                pts = polylines[i]
                tans = c.get_centerline_tangents(s_grids[i])
                sag_i = sagitta_pads[i]
                spe = self.samples_per_element

                for b in non_periodic_boundaries:
                    if b.name in snapped_faces[i]:
                        continue
                    # Continuous (infinite-length) cylinders pass through bottom/top faces.
                    if c.continuous and b.axis == 2:
                        continue
                    sd = b.get_signed_distance(pts)
                    tn = tans @ b.inward_normal
                    r_eff = c.radius * np.sqrt(np.maximum(0.0, 1.0 - tn * tn))
                    gap_offset = 0.5 * min_gap if b.type is BoundaryType.SYMMETRIC else 0.0
                    phys_target = r_eff + gap_offset + sag_i
                    solver_target = phys_target + 0.5 * eff_tol

                    phys_viol = float(np.max(phys_target - sd))
                    if phys_viol > max_bviol:
                        max_bviol = phys_viol

                    # Update element surplus clearance from walls.
                    pt_surplus = sd - solver_target
                    seg_surplus = np.minimum(pt_surplus[:-1], pt_surplus[1:])
                    elem_surplus = np.min(seg_surplus.reshape(c.beam.num_elements, spe), axis=1)
                    np.minimum(elem_min_surplus[i], elem_surplus, out=elem_min_surplus[i])

                    viols = solver_target - sd
                    hit_indices = np.nonzero(viols > 0.0)[0]
                    m_wall = int(hit_indices.size)
                    if m_wall > 0:
                        unif_wall = max(0.0, float(np.min(viols))) if mu_rigid > 0.0 else 0.0
                        obstacle_counts[i] += 1
                        for idx_pt in hit_indices:
                            wall_contacts.append(
                                (
                                    i,
                                    float(s_grids[i][idx_pt]),
                                    b.inward_normal,
                                    float(viols[idx_pt]),
                                    unif_wall,
                                    m_wall,
                                )
                            )

            last_max_overlap = max_overlap
            last_max_bviol = max_bviol

            if self.iteration_callback is not None:
                self.iteration_callback(it, max_overlap, max_bviol)

            is_clean = max_overlap <= eff_tol and max_bviol <= eff_tol

            if is_clean:
                clean_passes += 1
                if clean_passes >= 2:
                    converged = True
                    break
                continue

            clean_passes = 0

            # 4. Accumulate compliance-normalized bending loads and rigid-body shifts.
            rigid_shifts = np.zeros((n_cyl, 3), dtype=np.float64)

            for i, j, s_i, s_j, normal, delta, unif_i, unif_j, m_pair, is_self in pair_contacts:
                ci = cyl_list[i]
                cj = cyl_list[j]
                if is_self:
                    # Rigid shift cannot separate a cylinder from its own periodic image;
                    # apply opposing transverse bending loads at s_i and s_j.
                    eff_mi = max(int(obstacle_counts[i]) * m_pair, 1)
                    self._apply_contact_step(
                        ci,
                        s_i,
                        normal,
                        0.5 * delta,
                        0.0,
                        eff_mi,
                        omega_bend,
                        0.0,
                        0.0,
                        rigid_shifts[i],
                        snapped_normals[i],
                    )
                    self._apply_contact_step(
                        ci,
                        s_j,
                        -normal,
                        0.5 * delta,
                        0.0,
                        eff_mi,
                        omega_bend,
                        0.0,
                        0.0,
                        rigid_shifts[i],
                        snapped_normals[i],
                    )
                else:
                    w_i = cj.radius / (ci.radius + cj.radius)
                    w_j = ci.radius / (ci.radius + cj.radius)
                    # If one cylinder is snapped perpendicular to the contact normal, shift weight to the other.
                    n_i = _project_out_normals(normal, snapped_normals[i]) if snapped_normals[i] else normal
                    n_j = _project_out_normals(-normal, snapped_normals[j]) if snapped_normals[j] else -normal
                    norm_ni = float(np.linalg.norm(n_i))
                    norm_nj = float(np.linalg.norm(n_j))
                    if norm_ni < 1e-10 and norm_nj >= 1e-10:
                        w_i, w_j = 0.0, 1.0
                    elif norm_nj < 1e-10 and norm_ni >= 1e-10:
                        w_i, w_j = 1.0, 0.0

                    if w_i > 0.0:
                        self._apply_contact_step(
                            ci,
                            s_i,
                            normal,
                            w_i * delta,
                            w_i * min(unif_i, delta),
                            max(int(obstacle_counts[i]) * m_pair, 1),
                            omega_bend,
                            omega_rigid,
                            mu_rigid,
                            rigid_shifts[i],
                            snapped_normals[i],
                        )
                    if w_j > 0.0:
                        self._apply_contact_step(
                            cj,
                            s_j,
                            -normal,
                            w_j * delta,
                            w_j * min(unif_j, delta),
                            max(int(obstacle_counts[j]) * m_pair, 1),
                            omega_bend,
                            omega_rigid,
                            mu_rigid,
                            rigid_shifts[j],
                            snapped_normals[j],
                        )

            for i, s_i, inward_n, delta, unif_wall, m_wall in wall_contacts:
                ci = cyl_list[i]
                self._apply_contact_step(
                    ci,
                    s_i,
                    inward_n,
                    delta,
                    min(unif_wall, delta),
                    max(int(obstacle_counts[i]) * m_wall, 1),
                    omega_bend,
                    omega_rigid,
                    mu_rigid,
                    rigid_shifts[i],
                    snapped_normals[i],
                )

            # 5. Decay stale bending loads on well-separated nodes.
            self._unload_stale_loads(cyl_list, elem_min_surplus)

            # 6. Apply rigid translations (with adaptive-restart momentum to accelerate
            # ill-conditioned sliding modes such as axial staggering), wrap periodic midpoints,
            # enforce snapped symmetry planes, and solve beams.
            for i, c in enumerate(cyl_list):
                if snapped_normals[i]:
                    shift_i = _project_out_normals(rigid_shifts[i], snapped_normals[i])
                    self._enforce_snapped_plane_loads(c, snapped_normals[i])
                else:
                    shift_i = rigid_shifts[i]

                if c.continuous and abs(float(shift_i[2])) > 0.0:
                    # Keep continuous cylinder midpoints pinned at z = domain.center[2]
                    # while preserving full transverse separation perpendicular to direction.
                    shift_i = shift_i - (float(shift_i[2]) / float(c.direction[2])) * c.direction
                    shift_i[2] = 0.0
                    if snapped_normals[i]:
                        shift_i = _project_out_normals(shift_i, snapped_normals[i])
                        shift_i[2] = 0.0

                if np.any(shift_i != 0.0):
                    # Per-cylinder adaptive-restart momentum: accelerate consistent descent
                    # directions and reset immediately on reversal to prevent oscillation.
                    if float(np.dot(rigid_vel[i], shift_i)) > 0.0:
                        step_i = shift_i + rigid_momentum * rigid_vel[i]
                        # Cap single-step displacement to prevent tunneling past neighbors.
                        step_norm = float(np.linalg.norm(step_i))
                        max_step = 0.5 * c.radius
                        if step_norm > max_step:
                            step_i = step_i * (max_step / step_norm)
                        rigid_vel[i] = step_i
                    else:
                        step_i = shift_i
                        rigid_vel[i] = shift_i.copy()
                    c.translate(step_i)
                else:
                    rigid_vel[i].fill(0.0)
                # Keep snapped midpoints strictly on their symmetry planes.
                for b in sym_boundaries:
                    if b.name in snapped_faces[i]:
                        sd_m = float(b.get_signed_distance(c.midpoint))
                        if sd_m != 0.0:
                            c.midpoint = c.midpoint - sd_m * b.inward_normal
                c.midpoint = domain.wrap_point(c.midpoint)
                c.solve_beam()

        return self._build_result(
            cyl_list, domain, converged, iterations_done, last_max_overlap, last_max_bviol
        )

    @staticmethod
    def _apply_contact_step(
        cyl: DeformableCylinder3D,
        s: float,
        normal: np.ndarray,
        target_disp: float,
        uniform_disp: float,
        contact_count: int,
        omega_bend: float,
        omega_rigid: float,
        mu_rigid: float,
        rigid_shift_accum: np.ndarray,
        snapped_normals: List[np.ndarray],
    ) -> None:
        """Apply compliance-normalized bending load and rigid-body shift for one contact."""
        eff_n = _project_out_normals(normal, snapped_normals) if snapped_normals else normal
        eff_norm = float(np.linalg.norm(eff_n))
        if eff_norm < 1e-12:
            return
        n_unit = eff_n / eff_norm
        c_max = cyl.beam.max_compliance
        c_loc = cyl.beam.local_compliance(s)
        c_peak = cyl.beam.peak_compliance(s)
        c_floor = 1e-6 * c_max

        # Transverse fraction of contact normal (beam bending cannot resolve axial overlap).
        n_e1 = float(np.dot(n_unit, cyl.beam.e1))
        n_e2 = float(np.dot(n_unit, cyl.beam.e2))
        n_perp_sq = n_e1 * n_e1 + n_e2 * n_e2

        # Decompose target_disp into uniform-span rigid component and non-uniform differential component.
        diff_disp = max(0.0, target_disp - uniform_disp)

        if mu_rigid > 0.0:
            # Smoothly route near-support contacts (where c_loc << c_max and bending
            # would amplify midspan deflection via lever-arm ratio c_peak / c_loc)
            # and predominantly axial contacts to rigid-body translation.
            support_factor = min(1.0, max(0.0, c_loc / c_max)) if c_max > 0.0 else 0.0
            bend_authority = support_factor * n_perp_sq
            alpha_bend = bend_authority * (1.0 - mu_rigid)
            alpha_rigid = 1.0 - alpha_bend
            rigid_disp = uniform_disp + alpha_rigid * diff_disp
            bend_disp = alpha_bend * diff_disp
        else:
            rigid_disp = 0.0
            bend_disp = target_disp if (c_loc > 1e-12 * c_max and n_perp_sq > 1e-10) else 0.0

        inv_m = 1.0 / float(contact_count)
        if bend_disp > 0.0 and c_max > 0.0:
            # Normalize by max(c_peak, c_loc, c_floor) so single-step deflection
            # everywhere along the entire beam (including midspan) stays <= omega_bend * bend_disp.
            denom = max(c_peak, c_loc, c_floor)
            delta_f = (omega_bend * bend_disp * inv_m) / denom
            cyl.apply_point_load(s, delta_f * n_unit)

        if rigid_disp > 0.0:
            rigid_shift_accum += (omega_rigid * rigid_disp * inv_m) * n_unit

    @staticmethod
    def _enforce_snapped_plane_loads(
        cyl: DeformableCylinder3D, snapped_normals: List[np.ndarray]
    ) -> None:
        """Zero out nodal loads along any snapped symmetry plane normal."""
        for n in snapped_normals:
            n1 = float(np.dot(cyl.beam.e1, n))
            n2 = float(np.dot(cyl.beam.e2, n))
            n_sq = n1 * n1 + n2 * n2
            if n_sq > 1e-12:
                proj = (n1 * cyl.nodal_loads_1 + n2 * cyl.nodal_loads_2) / n_sq
                cyl.nodal_loads_1 -= n1 * proj
                cyl.nodal_loads_2 -= n2 * proj

    @staticmethod
    def _unload_stale_loads(
        cyl_list: List[DeformableCylinder3D],
        elem_min_surplus: List[np.ndarray],
    ) -> bool:
        """Safely decay stale nodal contact loads on well-separated nodes without overshooting."""
        any_changed = False
        for i, c in enumerate(cyl_list):
            c_max = c.beam.max_compliance
            f_scale = c.radius / max(c_max, 1e-300) if c_max > 0.0 else 1.0
            h_elem = c.beam.beam_1d.h
            f_zero = 1e-14 * f_scale
            m_zero = 1e-14 * f_scale * h_elem

            if (
                float(np.max(np.abs(c.nodal_loads_1[0::2]))) < f_zero
                and float(np.max(np.abs(c.nodal_loads_2[0::2]))) < f_zero
                and float(np.max(np.abs(c.nodal_loads_1[1::2]))) < m_zero
                and float(np.max(np.abs(c.nodal_loads_2[1::2]))) < m_zero
            ):
                continue
            surplus_e = elem_min_surplus[i]
            n_nodes = c.beam.num_nodes
            n_elems = c.beam.num_elements
            thresh = 0.05 * c.radius
            w_eps = 1e-12 * c.radius

            for k in range(n_nodes):
                if k == 0:
                    node_surp = float(surplus_e[0])
                elif k == n_elems:
                    node_surp = float(surplus_e[n_elems - 1])
                else:
                    node_surp = float(min(surplus_e[k - 1], surplus_e[k]))

                if node_surp <= thresh:
                    continue

                idx0 = 2 * k
                idx1 = idx0 + 2
                l1 = c.nodal_loads_1[idx0:idx1]
                l2 = c.nodal_loads_2[idx0:idx1]
                f_mag = max(abs(float(l1[0])), abs(float(l2[0])))
                m_mag = max(abs(float(l1[1])), abs(float(l2[1])))
                if f_mag <= 0.0 and m_mag <= 0.0:
                    continue

                # Cap decay step so deflection reduction stays strictly inside node_surp.
                w_k = math.hypot(float(c.dofs_1[idx0]), float(c.dofs_2[idx0]))
                if math.isfinite(node_surp) and w_k > w_eps:
                    max_frac = 0.35 * node_surp / w_k
                    factor = max(0.85, 1.0 - min(0.15, max_frac))
                else:
                    factor = 0.85

                l1 *= factor
                l2 *= factor
                if abs(float(l1[0])) < f_zero and abs(float(l1[1])) < m_zero:
                    l1.fill(0.0)
                if abs(float(l2[0])) < f_zero and abs(float(l2[1])) < m_zero:
                    l2.fill(0.0)
                if f_mag > 1e-12 * f_scale or m_mag > 1e-12 * f_scale * h_elem:
                    any_changed = True
        return any_changed

    @staticmethod
    def _build_result(
        cyl_list: List[DeformableCylinder3D],
        domain: BoxDomain3D,
        converged: bool,
        iterations: int,
        max_overlap: float,
        max_bviol: float,
    ) -> CylinderPackingResult:
        max_defs = [c.max_deflection() for c in cyl_list]
        energies = [c.bending_energy() for c in cyl_list]
        curvatures = [c.max_curvature() for c in cyl_list]
        misaligns = [c.effective_misalignment_angle() for c in cyl_list]
        rms_tans = [c.rms_tangent_misalignment_deg() for c in cyl_list]
        bend_angs = [c.max_bending_angle_deg() for c in cyl_list]
        total_fiber_vol = sum(
            math.pi * (c.radius**2) * c.reference_arc_length() for c in cyl_list
        )

        return CylinderPackingResult(
            converged=converged,
            iterations=iterations,
            max_overlap=max(0.0, float(max_overlap)),
            max_boundary_violation=max(0.0, float(max_bviol)),
            mean_max_deflection=float(np.mean(max_defs)),
            max_deflection=float(np.max(max_defs)),
            total_bending_energy=float(np.sum(energies)),
            mean_max_curvature=float(np.mean(curvatures)),
            mean_misalignment_deg=float(np.mean(misaligns)),
            mean_rms_tangent_misalignment_deg=float(np.mean(rms_tans)),
            mean_max_bending_angle_deg=float(np.mean(bend_angs)),
            volume_fraction=float(total_fiber_vol / domain.volume),
            cylinders=cyl_list,
        )


class DeformableCylinderRVE3D:
    """High-level facade for generating and packing 3D deformable cylinder RVEs."""

    def __init__(self) -> None:
        self.domain: Optional[BoxDomain3D] = None
        self.cylinders: List[DeformableCylinder3D] = []
        self.voids: List[Any] = []
        self.coating: Optional[CoatingSpec] = None
        self.last_result: Optional[CylinderPackingResult] = None
        self.last_orientation_result: Optional[Any] = None

    def set_coating(self, coating: Optional[CoatingSpec]) -> None:
        """Attach or clear a :class:`CoatingSpec` on this 3D cylinder RVE."""
        if coating is not None and not isinstance(coating, CoatingSpec):
            raise ValueError(
                f"coating must be a CoatingSpec instance or None, got {type(coating).__name__}."
            )
        self.coating = coating

    def initialize_box_rve(
        self,
        num_fibers: int,
        vf: float,
        avg_diam: float,
        box_dims: Optional[Sequence[float]] = None,
        aspect_ratios: Sequence[float] = (1.0, 1.0, 1.5),
        fiber_length: Optional[float] = None,
        fiber_length_ratio: float = 0.65,
        diam_std_dev: float = 0.0,
        boundary_type: Union[
            BoundaryType,
            Sequence[BoundaryType],
            Mapping[str, BoundaryType],
        ] = BoundaryType.PERIODIC,
        misalignment_std_deg: float = 0.0,
        max_misalignment_deg: float = 30.0,
        youngs_modulus: float = 1.0,
        end_condition: Optional[BeamEndCondition] = None,
        num_elements: int = 10,
        foundation_stiffness: float = 0.0,
        radii: Optional[Sequence[float]] = None,
        initial_midpoints: Optional[Sequence[Sequence[float]]] = None,
        initial_orientations: Optional[Sequence[Sequence[float]]] = None,
        seed: Optional[int] = None,
        continuous: bool = False,
        waviness_harmonics: int = 1,
        *,
        target_orientation_tensor: Optional[np.ndarray] = None,
        target_orientation_tensor_4: Optional[np.ndarray] = None,
        orientation_method: str = "bingham",
        orientation_refine: bool = True,
        coating: Optional[CoatingSpec] = None,
    ) -> "DeformableCylinderRVE3D":
        """Initialize a 3D box RVE of finite (chopped) or infinite-length (continuous) deformable cylinders."""
        if isinstance(num_fibers, bool) or not isinstance(num_fibers, (int, np.integer)) or num_fibers < 1:
            raise ValueError(f"num_fibers must be an integer >= 1, got {num_fibers!r}.")
        n_fib = int(num_fibers)

        vf_val = float(vf)
        if not math.isfinite(vf_val) or not (0.0 < vf_val < 1.0):
            raise ValueError(f"vf must be finite in (0, 1), got {vf!r}.")

        avg_d = float(avg_diam)
        if not math.isfinite(avg_d) or avg_d <= 0.0:
            raise ValueError(f"avg_diam must be finite and > 0, got {avg_diam!r}.")

        d_std = float(diam_std_dev)
        if not math.isfinite(d_std) or d_std < 0.0:
            raise ValueError(f"diam_std_dev must be finite and >= 0, got {diam_std_dev!r}.")

        if isinstance(waviness_harmonics, bool) or not isinstance(waviness_harmonics, (int, np.integer)) or int(waviness_harmonics) < 1:
            raise ValueError(f"waviness_harmonics must be an integer >= 1, got {waviness_harmonics!r}.")
        wave_harm = int(waviness_harmonics)

        is_continuous = bool(continuous)
        if fiber_length is not None:
            fl_raw = float(fiber_length)
            if math.isinf(fl_raw) and fl_raw > 0.0:
                is_continuous = True
                fl_val: Optional[float] = None
            elif is_continuous:
                raise ValueError(
                    "Cannot specify a finite fiber_length when continuous=True; "
                    "pass fiber_length=None or math.inf."
                )
            elif not math.isfinite(fl_raw) or fl_raw <= 0.0:
                raise ValueError(f"fiber_length must be finite and > 0 (or math.inf), got {fiber_length!r}.")
            else:
                fl_val = fl_raw
        else:
            fl_val = None

        rho = float(fiber_length_ratio)
        if not is_continuous and (not math.isfinite(rho) or not (0.0 < rho < 1.0)):
            raise ValueError(f"fiber_length_ratio must be finite in (0, 1), got {fiber_length_ratio!r}.")

        ar = np.asarray(aspect_ratios, dtype=np.float64)
        if ar.shape != (3,) or not np.all(np.isfinite(ar)) or not np.all(ar > 0.0):
            raise ValueError("aspect_ratios must contain 3 strictly positive finite numbers.")

        mis_std = float(misalignment_std_deg)
        max_mis = float(max_misalignment_deg)
        if not math.isfinite(mis_std) or mis_std < 0.0:
            raise ValueError("misalignment_std_deg must be finite and >= 0.")
        if not math.isfinite(max_mis) or not (0.0 <= max_mis < 90.0):
            raise ValueError("max_misalignment_deg must be finite in [0, 90).")
        if coating is not None and not isinstance(coating, CoatingSpec):
            raise ValueError(
                f"coating must be a CoatingSpec instance or None, got {type(coating).__name__}."
            )
        if target_orientation_tensor_4 is not None and target_orientation_tensor is None:
            raise ValueError(
                "target_orientation_tensor_4 requires target_orientation_tensor to be specified."
            )
        if target_orientation_tensor is not None:
            if initial_orientations is not None:
                raise ValueError(
                    "Cannot specify both initial_orientations and target_orientation_tensor."
                )
            if is_continuous:
                raise ValueError(
                    "target_orientation_tensor is supported only for finite/chopped fibers (continuous=False)."
                )

        face_btypes = BoxDomain3D._resolve_boundary_types(boundary_type)
        z_periodic = face_btypes[4] is BoundaryType.PERIODIC
        resolved_end_condition = (
            (BeamEndCondition.PERIODIC if (is_continuous and z_periodic) else BeamEndCondition.SIMPLY_SUPPORTED)
            if end_condition is None
            else end_condition
        )

        rng = np.random.default_rng(seed)

        # 1. Radii
        if radii is not None:
            radii_arr = np.asarray(radii, dtype=np.float64)
            if radii_arr.shape != (n_fib,) or not np.all(np.isfinite(radii_arr)) or not np.all(radii_arr > 0.0):
                raise ValueError("radii must be a 1D sequence of positive finite values of length num_fibers.")
        elif d_std == 0.0:
            radii_arr = np.full(n_fib, 0.5 * avg_d, dtype=np.float64)
        else:
            diams = np.empty(n_fib, dtype=np.float64)
            min_d = 0.2 * avg_d
            for k in range(n_fib):
                d_val = float(rng.normal(avg_d, d_std))
                while d_val < min_d:
                    d_val = float(rng.normal(avg_d, d_std))
                diams[k] = d_val
            radii_arr = 0.5 * diams

        # 2. Orientations (and periodic waviness for z-periodic continuous fibers)
        directions = np.empty((n_fib, 3), dtype=np.float64)
        wave_slopes = np.zeros(n_fib, dtype=np.float64)
        wave_phis = np.zeros(n_fib, dtype=np.float64)
        wave_phases = np.zeros(n_fib, dtype=np.float64)
        orient_sample_result: Optional[Any] = None
        use_periodic_waviness = (
            is_continuous
            and z_periodic
            and initial_orientations is None
            and target_orientation_tensor is None
            and mis_std > 0.0
        )

        if target_orientation_tensor is not None:
            from fiber_matrix.generation.orientation_sampling import (
                sample_orientations_bingham,
                sample_orientations_folgar_tucker,
            )

            method_norm = str(orientation_method).strip().lower().replace("-", "_")
            orient_seed = int(rng.integers(0, 2**31 - 1))
            if method_norm == "bingham":
                orient_sample_result = sample_orientations_bingham(
                    n_fib,
                    target_orientation_tensor,
                    target_a4=target_orientation_tensor_4,
                    refine=bool(orientation_refine),
                    seed=orient_seed,
                )
            elif method_norm == "folgar_tucker":
                orient_sample_result = sample_orientations_folgar_tucker(
                    n_fib,
                    target_a2=target_orientation_tensor,
                    target_a4=target_orientation_tensor_4,
                    refine=bool(orientation_refine),
                    seed=orient_seed,
                )
            else:
                raise ValueError(
                    f"Unsupported orientation_method {orientation_method!r}; "
                    "expected 'bingham' or 'folgar_tucker'."
                )
            directions = orient_sample_result.orientations.copy()
        elif initial_orientations is not None:
            if len(initial_orientations) != n_fib:
                raise ValueError("initial_orientations must have length num_fibers.")
            for k, orient in enumerate(initial_orientations):
                arr_o = np.asarray(orient, dtype=np.float64)
                if arr_o.shape == (2,):
                    th, ph = float(arr_o[0]), float(arr_o[1])
                    vec_o = np.array(
                        [
                            math.sin(th) * math.cos(ph),
                            math.sin(th) * math.sin(ph),
                            math.cos(th),
                        ],
                        dtype=np.float64,
                    )
                elif arr_o.shape == (3,):
                    nrm = float(np.linalg.norm(arr_o))
                    if nrm <= 0.0 or not np.all(np.isfinite(arr_o)):
                        raise ValueError("Orientation direction vectors must be finite and non-zero.")
                    vec_o = arr_o / nrm
                else:
                    raise ValueError("Each orientation must be (theta, phi) or a 3D vector.")
                if is_continuous:
                    if abs(float(vec_o[2])) <= 1e-6:
                        raise ValueError(
                            "Continuous cylinders must have a non-zero z direction component."
                        )
                    if vec_o[2] < 0.0:
                        vec_o = -vec_o
                directions[k] = vec_o
        elif use_periodic_waviness:
            directions[:, 0] = 0.0
            directions[:, 1] = 0.0
            directions[:, 2] = 1.0
            cap_deg = min(max_mis, 45.0)
            for k in range(n_fib):
                if cap_deg == 0.0:
                    th_rms_deg = 0.0
                else:
                    th_rms_deg = abs(float(rng.normal(0.0, mis_std)))
                    while th_rms_deg > cap_deg:
                        th_rms_deg = abs(float(rng.normal(0.0, mis_std)))
                th_peak_rad = math.radians(min(th_rms_deg * math.sqrt(2.0), 50.0))
                wave_slopes[k] = math.tan(th_peak_rad)
                wave_phis[k] = float(rng.uniform(0.0, 2.0 * math.pi))
                wave_phases[k] = float(rng.uniform(0.0, 2.0 * math.pi))
        elif mis_std == 0.0:
            directions[:, 0] = 0.0
            directions[:, 1] = 0.0
            directions[:, 2] = 1.0
        else:
            for k in range(n_fib):
                if max_mis == 0.0:
                    th_deg = 0.0
                else:
                    th_deg = abs(float(rng.normal(0.0, mis_std)))
                    while th_deg > max_mis:
                        th_deg = abs(float(rng.normal(0.0, mis_std)))
                th = math.radians(th_deg)
                ph = float(rng.uniform(0.0, 2.0 * math.pi))
                directions[k] = [
                    math.sin(th) * math.cos(ph),
                    math.sin(th) * math.sin(ph),
                    math.cos(th),
                ]

        # 3. Resolve box_dims and per-fiber lengths using exact volume-fraction formulas.
        ax, ay, az = float(ar[0]), float(ar[1]), float(ar[2])
        if is_continuous:
            if use_periodic_waviness:
                u_quad = np.linspace(0.0, 2.0 * math.pi, 65, dtype=np.float64)
                length_factors = np.array(
                    [
                        float(
                            np.trapezoid(
                                np.sqrt(1.0 + (wave_slopes[k] * np.cos(u_quad)) ** 2),
                                u_quad,
                            )
                            / (2.0 * math.pi)
                        )
                        for k in range(n_fib)
                    ],
                    dtype=np.float64,
                )
            else:
                length_factors = 1.0 / np.abs(directions[:, 2])

            effective_area = float(np.sum(np.pi * (radii_arr**2) * length_factors))
            if box_dims is None:
                scale = math.sqrt(effective_area / (vf_val * ax * ay))
                resolved_dims = (scale * ax, scale * ay, scale * az)
            else:
                resolved_dims_arr = np.asarray(box_dims, dtype=np.float64)
                if (
                    resolved_dims_arr.shape != (3,)
                    or not np.all(np.isfinite(resolved_dims_arr))
                    or not np.all(resolved_dims_arr > 0.0)
                ):
                    raise ValueError("box_dims must contain 3 strictly positive finite values.")
                resolved_dims = (
                    float(resolved_dims_arr[0]),
                    float(resolved_dims_arr[1]),
                    float(resolved_dims_arr[2]),
                )
            domain = BoxDomain3D(resolved_dims, boundary_type=boundary_type)
            lz = float(domain.dims[2])
            fiber_lengths = lz / np.abs(directions[:, 2])

            # Validate z-periodicity commensurability for explicit tilted continuous fibers
            if z_periodic and initial_orientations is not None:
                lx, ly = float(domain.dims[0]), float(domain.dims[1])
                comm_tol = 1e-6 * max(lx, ly, lz)
                for k in range(n_fib):
                    dx = lz * float(directions[k, 0] / directions[k, 2])
                    dy = lz * float(directions[k, 1] / directions[k, 2])
                    err_x = (
                        abs(dx - lx * round(dx / lx))
                        if domain.periodic_axes[0]
                        else abs(dx)
                    )
                    err_y = (
                        abs(dy - ly * round(dy / ly))
                        if domain.periodic_axes[1]
                        else abs(dy)
                    )
                    if err_x > comm_tol or err_y > comm_tol:
                        raise ValueError(
                            "Straight tilted continuous cylinders with non-commensurate "
                            "orientations cannot be periodic along z; set bottom/top "
                            "boundaries to BoundaryType.FINITE or use misalignment_std_deg "
                            "with PERIODIC z-boundaries for periodic wavy continuous fibers."
                        )

            # Resolve physical waviness amplitudes (clamped to keep tube curvature safe)
            wave_amp1 = np.zeros(n_fib, dtype=np.float64)
            wave_amp2 = np.zeros(n_fib, dtype=np.float64)
            if use_periodic_waviness:
                omega = 2.0 * math.pi * float(wave_harm) / lz
                for k in range(n_fib):
                    amp_k = wave_slopes[k] / omega
                    max_safe_amp = 0.40 / (omega * omega * float(radii_arr[k]))
                    amp_k = min(amp_k, max_safe_amp)
                    wave_amp1[k] = amp_k * math.cos(wave_phis[k])
                    wave_amp2[k] = amp_k * math.sin(wave_phis[k])
        else:
            sum_area = float(np.sum(np.pi * (radii_arr**2)))
            if box_dims is None:
                if fl_val is None:
                    scale = math.sqrt((rho * sum_area) / (vf_val * ax * ay))
                    resolved_dims = (scale * ax, scale * ay, scale * az)
                    resolved_length = rho * resolved_dims[2]
                else:
                    v_box = (sum_area * fl_val) / vf_val
                    scale = (v_box / (ax * ay * az)) ** (1.0 / 3.0)
                    resolved_dims = (scale * ax, scale * ay, scale * az)
                    resolved_length = fl_val
            else:
                resolved_dims_arr = np.asarray(box_dims, dtype=np.float64)
                if (
                    resolved_dims_arr.shape != (3,)
                    or not np.all(np.isfinite(resolved_dims_arr))
                    or not np.all(resolved_dims_arr > 0.0)
                ):
                    raise ValueError("box_dims must contain 3 strictly positive finite values.")
                resolved_dims = (
                    float(resolved_dims_arr[0]),
                    float(resolved_dims_arr[1]),
                    float(resolved_dims_arr[2]),
                )
                resolved_length = fl_val if fl_val is not None else (rho * resolved_dims[2])

            domain = BoxDomain3D(resolved_dims, boundary_type=boundary_type)
            fiber_lengths = np.full(n_fib, resolved_length, dtype=np.float64)
            wave_amp1 = np.zeros(n_fib, dtype=np.float64)
            wave_amp2 = np.zeros(n_fib, dtype=np.float64)

            # 4. Validate geometric fit along all 3 axes for finite/chopped cylinders.
            coat_extra = (
                coating.total_thickness
                if (coating is not None and not coating.allow_coating_merge)
                else 0.0
            )
            axis_names = ("x", "y", "z")
            for k in range(n_fib):
                r_fit = float(radii_arr[k]) + coat_extra
                for axis in range(3):
                    l_ax = float(domain.dims[axis])
                    d_ax = abs(float(directions[k, axis]))
                    sin_ax = math.sqrt(max(0.0, 1.0 - d_ax * d_ax))
                    b_lo = domain.boundaries[2 * axis].type
                    b_hi = domain.boundaries[2 * axis + 1].type
                    if b_lo is BoundaryType.PERIODIC:
                        if resolved_length * d_ax + 2.0 * r_fit >= l_ax:
                            raise ValueError(
                                f"Fiber {k} (length {resolved_length:.6g}, effective radius {r_fit:.6g}, "
                                f"|d_{axis_names[axis]}|={d_ax:.4g}) cannot clear its self-periodic image "
                                f"in periodic L{axis_names[axis]}={l_ax:.6g}."
                            )
                    else:
                        if resolved_length * d_ax + 2.0 * r_fit * sin_ax >= l_ax:
                            raise ValueError(
                                f"Fiber {k} (length {resolved_length:.6g}, effective radius {r_fit:.6g}, "
                                f"|d_{axis_names[axis]}|={d_ax:.4g}) does not fit inside non-periodic "
                                f"L{axis_names[axis]}={l_ax:.6g} ({b_lo.name}/{b_hi.name})."
                            )

        # 5. Initial midpoints.
        if initial_midpoints is not None:
            mids = np.asarray(initial_midpoints, dtype=np.float64).copy()
            if mids.shape != (n_fib, 3) or not np.all(np.isfinite(mids)):
                raise ValueError("initial_midpoints must have shape (num_fibers, 3) with finite values.")
            if is_continuous:
                z_mid = float(domain.center[2])
                for k in range(n_fib):
                    dz = z_mid - float(mids[k, 2])
                    if dz != 0.0:
                        mids[k] = mids[k] + (dz / float(directions[k, 2])) * directions[k]
                        mids[k, 2] = z_mid
        else:
            mids = np.empty((n_fib, 3), dtype=np.float64)
            aligned_mode = (
                mis_std == 0.0
                and initial_orientations is None
                and target_orientation_tensor is None
            )
            coat_extra_mid = (
                coating.total_thickness
                if (coating is not None and not coating.allow_coating_merge)
                else 0.0
            )
            for k in range(n_fib):
                r_k = float(radii_arr[k]) + coat_extra_mid
                d_k = directions[k]
                len_k = float(fiber_lengths[k])
                wave_r_k = math.hypot(float(wave_amp1[k]), float(wave_amp2[k]))
                for axis in range(3):
                    if is_continuous and axis == 2:
                        mids[k, axis] = float(domain.center[2])
                    elif domain.periodic_axes[axis]:
                        if axis == 2 and aligned_mode:
                            mids[k, axis] = float(domain.center[axis])
                        else:
                            mids[k, axis] = float(
                                rng.uniform(domain.origin[axis], domain.max_corner[axis])
                            )
                    else:
                        if axis == 2 and aligned_mode:
                            mids[k, axis] = float(domain.center[axis])
                        else:
                            comp = abs(float(d_k[axis]))
                            sin_a = math.sqrt(max(0.0, 1.0 - comp * comp))
                            half_span = 0.5 * len_k * comp + r_k * sin_a + wave_r_k
                            b_min = domain.boundaries[2 * axis]
                            b_max = domain.boundaries[2 * axis + 1]
                            pad_lo = 0.05 * r_k if b_min.type is BoundaryType.SYMMETRIC else 0.0
                            pad_hi = 0.05 * r_k if b_max.type is BoundaryType.SYMMETRIC else 0.0
                            lo = float(domain.origin[axis]) + half_span + pad_lo
                            hi = float(domain.max_corner[axis]) - half_span - pad_hi
                            if lo < hi:
                                mids[k, axis] = float(rng.uniform(lo, hi))
                            else:
                                mids[k, axis] = float(domain.center[axis])

        cylinders = [
            DeformableCylinder3D(
                index=k,
                midpoint=mids[k],
                direction=directions[k],
                length=float(fiber_lengths[k]),
                radius=float(radii_arr[k]),
                youngs_modulus=youngs_modulus,
                end_condition=resolved_end_condition,
                num_elements=num_elements,
                foundation_stiffness=foundation_stiffness,
                continuous=is_continuous,
                waviness_amplitude_1=float(wave_amp1[k]),
                waviness_amplitude_2=float(wave_amp2[k]),
                waviness_phase_1=float(wave_phases[k]),
                waviness_phase_2=float(wave_phases[k]),
                waviness_harmonics=wave_harm,
            )
            for k in range(n_fib)
        ]

        self.domain = domain
        self.cylinders = cylinders
        self.voids = []
        self.coating = coating
        self.last_result = None
        self.last_orientation_result = orient_sample_result
        return self

    def solve(
        self,
        min_spacing_ratio: float = 0.05,
        iterations_max: int = 800,
        bending_relaxation: float = 0.25,
        rigid_mobility: float = 0.35,
        samples_per_element: int = 2,
        tol: Optional[float] = None,
        iteration_callback: Optional[Callable[[int, float, float], None]] = None,
        *,
        coating: Optional[CoatingSpec] = None,
    ) -> CylinderPackingResult:
        """Run the coupled deformable cylinder packing solver on the initialized RVE."""
        if self.domain is None:
            raise ValueError("Call initialize_box_rve() before solve().")
        if coating is not None and not isinstance(coating, CoatingSpec):
            raise ValueError(
                f"coating must be a CoatingSpec instance or None, got {type(coating).__name__}."
            )
        eff_coating = self.coating if coating is None else coating

        if (
            eff_coating is not None
            and not eff_coating.allow_coating_merge
            and len(self.cylinders) > 0
        ):
            total_t = eff_coating.total_thickness
            avg_core_r = float(np.mean([c.radius for c in self.cylinders]))
            avg_outer_r = float(np.mean([c.radius + total_t for c in self.cylinders]))
            eff_spacing_ratio = (
                float(min_spacing_ratio) * (avg_core_r / avg_outer_r)
                if avg_outer_r > 0.0
                else float(min_spacing_ratio)
            )
            coated_cyls: List[DeformableCylinder3D] = []
            for c in self.cylinders:
                r_out = c.radius + total_t
                # Scale E by (r_core / r_out)^4 so EI and K_full match the core beam identically
                e_equiv = c.youngs_modulus * ((c.radius / r_out) ** 4)
                proxy = DeformableCylinder3D(
                    index=c.index,
                    midpoint=c.midpoint.copy(),
                    direction=c.direction.copy(),
                    length=c.length,
                    radius=r_out,
                    youngs_modulus=e_equiv,
                    end_condition=c.beam.end_condition,
                    num_elements=c.beam.num_elements,
                    foundation_stiffness=c.beam.foundation_stiffness,
                    max_deflection_ratio=c.max_deflection_ratio,
                    continuous=c.continuous,
                    waviness_amplitude_1=c.waviness_amplitude_1,
                    waviness_amplitude_2=c.waviness_amplitude_2,
                    waviness_phase_1=c.waviness_phase_1,
                    waviness_phase_2=c.waviness_phase_2,
                    waviness_harmonics=c.waviness_harmonics,
                )
                proxy.nodal_loads_1 = c.nodal_loads_1.copy()
                proxy.nodal_loads_2 = c.nodal_loads_2.copy()
                proxy.dofs_1 = c.dofs_1.copy()
                proxy.dofs_2 = c.dofs_2.copy()
                coated_cyls.append(proxy)

            solver = DeformableCylinderPackingSolver3D(
                min_spacing_ratio=eff_spacing_ratio,
                iterations_max=iterations_max,
                bending_relaxation=bending_relaxation,
                rigid_mobility=rigid_mobility,
                samples_per_element=samples_per_element,
                tol=tol,
                iteration_callback=iteration_callback,
            )
            coated_res = solver.solve(coated_cyls, self.domain)

            for c_core, c_coat in zip(self.cylinders, coated_cyls):
                c_core.midpoint = c_coat.midpoint.copy()
                c_core.nodal_loads_1 = c_coat.nodal_loads_1.copy()
                c_core.nodal_loads_2 = c_coat.nodal_loads_2.copy()
                c_core.dofs_1 = c_coat.dofs_1.copy()
                c_core.dofs_2 = c_coat.dofs_2.copy()

            core_vol = sum(
                math.pi * (c.radius**2) * c.arc_length() for c in self.cylinders
            )
            result = CylinderPackingResult(
                converged=coated_res.converged,
                iterations=coated_res.iterations,
                max_overlap=coated_res.max_overlap,
                max_boundary_violation=coated_res.max_boundary_violation,
                mean_max_deflection=coated_res.mean_max_deflection,
                max_deflection=coated_res.max_deflection,
                total_bending_energy=sum(c.bending_energy() for c in self.cylinders),
                mean_max_curvature=coated_res.mean_max_curvature,
                mean_misalignment_deg=coated_res.mean_misalignment_deg,
                mean_rms_tangent_misalignment_deg=coated_res.mean_rms_tangent_misalignment_deg,
                mean_max_bending_angle_deg=coated_res.mean_max_bending_angle_deg,
                volume_fraction=float(core_vol / self.domain.volume),
                cylinders=list(self.cylinders),
            )
            self.last_result = result
            return result

        solver = DeformableCylinderPackingSolver3D(
            min_spacing_ratio=min_spacing_ratio,
            iterations_max=iterations_max,
            bending_relaxation=bending_relaxation,
            rigid_mobility=rigid_mobility,
            samples_per_element=samples_per_element,
            tol=tol,
            iteration_callback=iteration_callback,
        )
        result = solver.solve(self.cylinders, self.domain)
        self.last_result = result
        return result

    def solid_occupancy_fn(self) -> Any:
        """Return a vectorized predicate for points inside this RVE's fibers (and coatings)."""
        if self.domain is None:
            raise ValueError("Call initialize_box_rve() before solid_occupancy_fn().")
        from fiber_matrix.generation.void_insertion_3d import build_solid_occupancy_fn

        return build_solid_occupancy_fn(
            self.domain, cylinders=self.cylinders, coating=self.coating
        )

    def insert_voids(
        self,
        num_voids: int,
        void_vf: Optional[float] = 0.05,
        **kwargs: Any,
    ) -> Any:
        """Insert 3D closed-NURBS voids into the initialized RVE (subtracting from Matrix only)."""
        if self.domain is None:
            raise ValueError("Call initialize_box_rve() before insert_voids().")
        from fiber_matrix.generation.void_insertion_3d import insert_voids_in_domain

        if "solid_occupancy_fn" not in kwargs and self.cylinders:
            kwargs["solid_occupancy_fn"] = self.solid_occupancy_fn()

        result = insert_voids_in_domain(
            domain=self.domain,
            num_voids=num_voids,
            void_vf=void_vf,
            **kwargs,
        )
        self.voids = list(result.voids)
        return result

    def create_mesh(
        self,
        mesh_name: str = "DeformableCylinderRVE3D",
        **kwargs: Any,
    ) -> "Mesh3DResult":
        """Generate a conforming 3D volume mesh for the initialized cylinder RVE."""
        if self.domain is None:
            raise ValueError("Call initialize_box_rve() before create_mesh().")
        from fiber_matrix.meshing.gmsh_mesher_3d_packing import (
            DeformableCylinderMesher3D,
        )

        if "voids" not in kwargs and self.voids:
            kwargs["voids"] = self.voids
        if "coating" not in kwargs and self.coating is not None:
            kwargs["coating"] = self.coating
        return DeformableCylinderMesher3D(mesh_name).create_mesh(
            self.cylinders, self.domain, **kwargs
        )

    def draw(self, **kwargs: Any) -> Tuple[Any, Any]:
        """Draw the 3D deformable cylinder microstructure."""
        if self.domain is None:
            raise ValueError("Call initialize_box_rve() before draw().")
        from fiber_matrix.visualization.plotting_3d import draw_cylinders_3d

        if "voids" not in kwargs and self.voids:
            kwargs["voids"] = self.voids
        return draw_cylinders_3d(self.cylinders, self.domain, **kwargs)

    def animate(
        self,
        output_path: Union[str, Path],
        *,
        solve_kwargs: Optional[Dict[str, Any]] = None,
        **gif_kwargs: Any,
    ) -> Tuple[CylinderPackingResult, Path]:
        """Solve the RVE while recording and exporting a 3D relaxation GIF."""
        if self.domain is None:
            raise ValueError("Call initialize_box_rve() before animate().")
        from fiber_matrix.visualization.animation_3d import (
            animate_cylinder_packing_3d,
        )

        return animate_cylinder_packing_3d(
            self, output_path, solve_kwargs=solve_kwargs, **gif_kwargs
        )

    def create_viewer(
        self,
        *,
        show: bool = False,
        block: bool = True,
        **kwargs: Any,
    ) -> "InteractiveViewer3D":
        """Create an interactive 3D viewer for the initialized cylinder RVE."""
        if self.domain is None:
            raise ValueError("Call initialize_box_rve() before create_viewer().")
        from fiber_matrix.visualization.viewer_3d import create_cylinder_viewer_3d

        if "voids" not in kwargs and self.voids:
            kwargs["voids"] = self.voids
        return create_cylinder_viewer_3d(
            self.cylinders, self.domain, show=show, block=block, **kwargs
        )


def _sample_cylinder_surface_rings(
    pts: np.ndarray, tans: np.ndarray, radius: float, ring_points: int = 16
) -> np.ndarray:
    """Sample circumferential surface rings around a deformed cylinder centerline."""
    m = pts.shape[0]
    angles = np.linspace(0.0, 2.0 * math.pi, ring_points, endpoint=False)
    cos_a = np.cos(angles)[np.newaxis, :, np.newaxis]
    sin_a = np.sin(angles)[np.newaxis, :, np.newaxis]

    # Build orthonormal cross-section frame (u, v) at each centerline sample.
    use_x = np.abs(tans[:, 0]) < 0.9
    ref = np.where(
        use_x[:, np.newaxis],
        np.array([1.0, 0.0, 0.0], dtype=np.float64),
        np.array([0.0, 1.0, 0.0], dtype=np.float64),
    )
    proj = np.sum(ref * tans, axis=1, keepdims=True)
    u = ref - proj * tans
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    v = np.cross(tans, u)
    v /= np.linalg.norm(v, axis=1, keepdims=True)

    rings = (
        pts[:, np.newaxis, :]
        + radius * (cos_a * u[:, np.newaxis, :] + sin_a * v[:, np.newaxis, :])
    )
    return rings.reshape(m * ring_points, 3)


def verify_cylinder_packing(
    cylinders: Sequence[DeformableCylinder3D],
    domain: BoxDomain3D,
    min_gap: float = 0.0,
    surface_samples_per_cylinder: int = 64,
    tol: Optional[float] = None,
) -> CylinderVerificationReport:
    """Independently verify pairwise clearance, boundaries, mirrors, and beam equilibrium."""
    if tol is not None and (not math.isfinite(tol) or tol <= 0.0):
        raise ValueError("tol must be None or a positive finite float.")
    cyl_list = list(cylinders)
    n_cyl = len(cyl_list)
    if n_cyl == 0:
        return CylinderVerificationReport(
            passed=True,
            max_overlap=0.0,
            max_boundary_violation=0.0,
            max_equilibrium_residual=0.0,
            min_clearance=float("inf"),
        )

    avg_radius = float(np.mean([c.radius for c in cyl_list]))
    eff_tol = float(tol) if tol is not None else 1e-4 * avg_radius

    n_samples = max(int(surface_samples_per_cylinder), 32)
    pts_list: List[np.ndarray] = []
    tans_list: List[np.ndarray] = []
    surf_list: List[np.ndarray] = []
    aabbs_min: List[np.ndarray] = []
    aabbs_max: List[np.ndarray] = []

    max_eq_res = 0.0
    for c in cyl_list:
        eq_res = c.verify_beam_equilibrium()
        if eq_res > max_eq_res:
            max_eq_res = eq_res

        s_vals = np.linspace(0.0, c.length, n_samples)
        pts = c.get_centerline_points(s_vals)
        tans = c.get_centerline_tangents(s_vals)
        surf = _sample_cylinder_surface_rings(pts, tans, c.radius, ring_points=16)

        pts_list.append(pts)
        tans_list.append(tans)
        surf_list.append(surf)
        aabbs_min.append(pts.min(axis=0) - c.radius)
        aabbs_max.append(pts.max(axis=0) + c.radius)

    max_bviol = 0.0
    boundary_violations: List[Tuple[int, str]] = []
    snapped_map: Dict[Tuple[int, str], bool] = {}
    sym_min_margin: Dict[Tuple[int, str], float] = {}

    # 1. Check FINITE and SYMMETRIC boundary compliance on centerline + circumferential rings.
    for i, c in enumerate(cyl_list):
        pts = pts_list[i]
        tans = tans_list[i]
        surf = surf_list[i]
        for b in domain.boundaries:
            if b.type is BoundaryType.PERIODIC:
                continue
            if c.continuous and b.axis == 2:
                # Continuous cylinders pass through bottom/top faces rather than bouncing off them.
                snapped_map[(i, b.name)] = False
                sym_min_margin[(i, b.name)] = 0.0
                z_lo = float(np.min(pts[:, 2]))
                z_hi = float(np.max(pts[:, 2]))
                if b.name == "bottom":
                    viol = max(0.0, z_lo - float(domain.origin[2]))
                else:
                    viol = max(0.0, float(domain.max_corner[2]) - z_hi)
                if viol > max_bviol:
                    max_bviol = viol
                if viol > eff_tol:
                    boundary_violations.append((c.index, b.name))
                continue
            sd_cl = b.get_signed_distance(pts)
            tn = tans @ b.inward_normal
            r_eff = c.radius * np.sqrt(np.maximum(0.0, 1.0 - tn * tn))
            sd_surf = b.get_signed_distance(surf)

            if b.type is BoundaryType.FINITE:
                viol_cl = float(np.max(r_eff - sd_cl))
                viol_surf = float(np.max(-sd_surf))
                viol = max(0.0, viol_cl, viol_surf)
                if viol > max_bviol:
                    max_bviol = viol
                if viol > eff_tol:
                    boundary_violations.append((c.index, b.name))
            elif b.type is BoundaryType.SYMMETRIC:
                ang_tol = min(1e-4, max(1e-6, eff_tol / max(c.radius, 1e-300)))
                is_snapped = (
                    float(np.max(np.abs(sd_cl))) <= eff_tol
                    and float(np.max(np.abs(tn))) <= ang_tol
                )
                snapped_map[(i, b.name)] = is_snapped
                # Minimum inward surface distance from plane b.
                min_margin = min(float(np.min(sd_cl - r_eff)), float(np.min(sd_surf)))
                sym_min_margin[(i, b.name)] = min_margin
                if not is_snapped:
                    viol = max(0.0, 0.5 * min_gap - min_margin)
                    if viol > max_bviol:
                        max_bviol = viol
                    if viol > eff_tol:
                        boundary_violations.append((c.index, b.name))

    # 2. Check pairwise clearance across all periodic shifts (including self-periodic i == j, shift != 0).
    periodic_shifts = _compute_cylinder_periodic_shifts(cyl_list, domain)
    shifts_arr = np.asarray(periodic_shifts, dtype=np.float64)
    shift_eps = 1e-12 * float(np.min(domain.dims))
    shift_is_zero = np.linalg.norm(shifts_arr, axis=1) < shift_eps

    max_overlap = 0.0
    min_clearance = float("inf")
    overlapping_pairs_set = set()

    for i in range(n_cyl):
        ci = cyl_list[i]
        pts_i = pts_list[i]
        min_i = aabbs_min[i]
        max_i = aabbs_max[i]

        for j in range(i, n_cyl):
            cj = cyl_list[j]
            pts_j_base = pts_list[j]
            min_j_base = aabbs_min[j]
            max_j_base = aabbs_max[j]
            r_sum = ci.radius + cj.radius
            is_self = i == j

            shifted_min_j = min_j_base[np.newaxis, :] + shifts_arr
            shifted_max_j = max_j_base[np.newaxis, :] + shifts_arr
            gap_vec = np.maximum(
                0.0,
                np.maximum(min_i[np.newaxis, :] - shifted_max_j, shifted_min_j - max_i[np.newaxis, :]),
            )
            aabb_dists = np.linalg.norm(gap_vec, axis=1)
            cand_mask = (aabb_dists <= min_gap + eff_tol) | (aabb_dists < min_clearance)
            if is_self:
                self_excl = _self_excluded_shift_mask(
                    ci, shifts_arr, shift_is_zero, domain
                )
                cand_mask = cand_mask & (~self_excl)

            for s_idx in np.nonzero(cand_mask)[0]:
                if aabb_dists[s_idx] > min_gap + eff_tol and aabb_dists[s_idx] >= min_clearance:
                    continue
                pts_j = pts_j_base if shift_is_zero[s_idx] else (pts_j_base + shifts_arr[s_idx])
                dist_mat, _, _, _ = _closest_points_polylines_matrix(pts_i, pts_j)
                min_dist = float(np.min(dist_mat))
                clearance = min_dist - r_sum
                if clearance < min_clearance:
                    min_clearance = clearance
                overlap = (r_sum + min_gap) - min_dist
                if overlap > max_overlap:
                    max_overlap = overlap
                if overlap > eff_tol:
                    overlapping_pairs_set.add((ci.index, cj.index))

    # 3. Check SYMMETRIC mirror images (both distinct pairs and self-mirror for non-snapped cylinders).
    sym_boundaries = [b for b in domain.boundaries if b.type is BoundaryType.SYMMETRIC]
    for b in sym_boundaries:
        ref_pts_list = [b.reflect_point(pts) for pts in pts_list]
        ref_aabbs_min = [rp.min(axis=0) - cyl_list[k].radius for k, rp in enumerate(ref_pts_list)]
        ref_aabbs_max = [rp.max(axis=0) + cyl_list[k].radius for k, rp in enumerate(ref_pts_list)]

        for i in range(n_cyl):
            ci = cyl_list[i]
            if ci.continuous and b.axis == 2:
                continue
            pts_i = pts_list[i]
            min_i = aabbs_min[i]
            max_i = aabbs_max[i]
            m_i = sym_min_margin[(i, b.name)]

            for j in range(i, n_cyl):
                if i == j and snapped_map[(i, b.name)]:
                    continue
                cj = cyl_list[j]
                if cj.continuous and b.axis == 2:
                    continue
                m_j = sym_min_margin[(j, b.name)]
                r_sum = ci.radius + cj.radius
                pts_j_ref_base = ref_pts_list[j]
                min_j_ref_base = ref_aabbs_min[j]
                max_j_ref_base = ref_aabbs_max[j]

                # Plane b separates i and mirror_b(j) by at least (m_i + m_j) whenever both lie inward.
                plane_sep_lb = (m_i + m_j) if (m_i >= 0.0 and m_j >= 0.0) else -float("inf")

                shifted_min_j = min_j_ref_base[np.newaxis, :] + shifts_arr
                shifted_max_j = max_j_ref_base[np.newaxis, :] + shifts_arr
                gap_vec = np.maximum(
                    0.0,
                    np.maximum(min_i[np.newaxis, :] - shifted_max_j, shifted_min_j - max_i[np.newaxis, :]),
                )
                aabb_dists = np.linalg.norm(gap_vec, axis=1)
                cand_mask = (aabb_dists <= min_gap + eff_tol) | (aabb_dists < min_clearance)

                for s_idx in np.nonzero(cand_mask)[0]:
                    if aabb_dists[s_idx] > min_gap + eff_tol and aabb_dists[s_idx] >= min_clearance:
                        continue
                    pts_j_ref = (
                        pts_j_ref_base
                        if shift_is_zero[s_idx]
                        else (pts_j_ref_base + shifts_arr[s_idx])
                    )
                    dist_mat, _, _, _ = _closest_points_polylines_matrix(pts_i, pts_j_ref)
                    min_dist = float(np.min(dist_mat))
                    capsule_clearance = min_dist - r_sum
                    # Flat-ended cylinder clearance cannot be smaller than separating-plane margin.
                    eff_clearance = max(capsule_clearance, plane_sep_lb)
                    if eff_clearance < min_clearance:
                        min_clearance = eff_clearance
                    overlap = min_gap - eff_clearance
                    if overlap > max_overlap:
                        max_overlap = overlap
                    if overlap > eff_tol:
                        overlapping_pairs_set.add((ci.index, cj.index))

    eq_tol = 1e-7
    passed = (
        max_overlap <= eff_tol
        and max_bviol <= eff_tol
        and max_eq_res <= eq_tol
        and len(overlapping_pairs_set) == 0
        and len(boundary_violations) == 0
    )

    return CylinderVerificationReport(
        passed=passed,
        max_overlap=max(0.0, float(max_overlap)),
        max_boundary_violation=max(0.0, float(max_bviol)),
        max_equilibrium_residual=float(max_eq_res),
        min_clearance=float(min_clearance),
        overlapping_pairs=sorted(overlapping_pairs_set),
        boundary_violations=boundary_violations,
    )
