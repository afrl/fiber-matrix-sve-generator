"""Multi-phase hybrid 3D RVE packing solver, verifier, and facade.

Jointly packs continuous or chopped :class:`DeformableCylinder3D` fibers and
irregular :class:`RigidNURBSParticle3D` secondary particles (plus optional
:class:`RigidNURBSVoid3D` voids) inside a unified :class:`BoxDomain3D` with
zero overlaps across periodic images and ``FINITE``/``SYMMETRIC`` boundaries.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from fiber_matrix.generation.cylinder_packing_3d import (
    DeformableCylinderPackingSolver3D,
    _closest_points_polylines_matrix,
    _compute_cylinder_periodic_shifts,
    _fallback_unit_normal,
    _project_out_normals,
    _sample_cylinder_surface_rings,
    _self_excluded_shift_mask,
    verify_cylinder_packing,
)
from fiber_matrix.generation.nurbs_collision import (
    ContactPoint,
    SurfaceCollisionMesh,
    _aabb_gap,
    _evaluate_independent_mesh,
    _transform_aabbs_arvo,
    closest_points_paired,
    detect_boundary_contacts,
    detect_particle_contact,
    generalized_winding_number,
    verify_nurbs_packing_independent,
)
from fiber_matrix.generation.nurbs_packing_3d import _aggregate_contacts
from fiber_matrix.generation.orientation_sampling import (
    sample_orientations_bingham,
    sample_orientations_folgar_tucker,
)
from fiber_matrix.generation.void_insertion_3d import (
    VoidInsertionResult,
    estimate_void_volume_fraction,
    insert_voids_in_domain,
)
from fiber_matrix.models.beam import BeamEndCondition
from fiber_matrix.models.boundary import BoundaryType
from fiber_matrix.models.boundary_3d import BoxDomain3D, PlanarBoundary3D
from fiber_matrix.models.cylinder_3d import DeformableCylinder3D
from fiber_matrix.models.nurbs import ClosedNURBSShape
from fiber_matrix.models.nurbs_generator import (
    ParticleShapeDescriptor,
    generate_nerds_nurbs_particle,
)
from fiber_matrix.models.rigid_particle_3d import (
    RigidNURBSParticle3D,
    quat_normalize,
    random_unit_quaternion,
)
from fiber_matrix.models.void_3d import (
    RigidNURBSVoid3D,
    VoidShapeDescriptor,
    generate_nurbs_void,
    scale_closed_nurbs_shape,
)


# ---------------------------------------------------------------------------
# Result & Verification Report Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class HybridPackingResult3D:
    """Summary and final state of a multi-phase hybrid 3D packing solve."""

    converged: bool
    iterations: int
    max_fiber_overlap: float
    max_particle_overlap: float
    max_fiber_particle_overlap: float
    max_boundary_violation: float
    fiber_vf: float
    particle_vf: float
    void_vf: float
    cylinders: List[DeformableCylinder3D]
    particles: List[RigidNURBSParticle3D]
    voids: List[RigidNURBSVoid3D] = field(default_factory=list)


@dataclass(frozen=True)
class HybridVerificationReport3D:
    """Independent geometric verification report for a hybrid 3D microstructure."""

    passed: bool
    max_fiber_overlap: float
    max_particle_overlap: float
    max_fiber_particle_overlap: float
    max_boundary_violation: float
    min_fiber_clearance: float
    min_particle_clearance: float
    min_fiber_particle_clearance: float
    overlapping_fiber_pairs: List[Tuple[int, int]]
    overlapping_particle_pairs: List[Tuple[int, int]]
    overlapping_fiber_particle_pairs: List[Tuple[int, int]]
    fiber_vf: float
    particle_vf: float
    void_vf: float
    rigidity_preserved: bool
    max_equilibrium_residual: float


# ---------------------------------------------------------------------------
# Cylinder-Particle Exact Contact Detection
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _FiberParticleContact:
    """Single contact point between a cylinder centerline station and a NURBS particle."""

    s_cyl: float
    world_point: np.ndarray
    normal_p_to_c: np.ndarray  # Unit separation normal pushing cylinder away from particle
    penetration: float


def _point_to_polyline_closest(
    points: np.ndarray, poly: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized exact closest point from ``(K, 3)`` points to ``(M, 3)`` polyline segments.

    Returns ``(min_dist, best_seg_idx, best_u, closest_pts)``.
    """
    k = points.shape[0]
    if k == 0:
        return (
            np.empty((0,), dtype=np.float64),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.float64),
            np.empty((0, 3), dtype=np.float64),
        )
    p0 = poly[:-1]  # (S, 3)
    d = poly[1:] - p0  # (S, 3)
    d2 = np.sum(d * d, axis=1)  # (S,)
    safe_d2 = np.where(d2 > 1e-300, d2, 1.0)

    # (K, S, 3)
    ap = points[:, np.newaxis, :] - p0[np.newaxis, :, :]
    u = np.clip(np.sum(ap * d[np.newaxis, :, :], axis=2) / safe_d2[np.newaxis, :], 0.0, 1.0)
    u = np.where(d2[np.newaxis, :] > 1e-300, u, 0.0)
    diff = ap - u[:, :, np.newaxis] * d[np.newaxis, :, :]
    dist2 = np.sum(diff * diff, axis=2)

    best_e = np.argmin(dist2, axis=1)
    idx = np.arange(k)
    best_d2 = dist2[idx, best_e]
    best_u = u[idx, best_e]
    cp = p0[best_e] + best_u[:, np.newaxis] * d[best_e]
    return np.sqrt(np.maximum(best_d2, 0.0)), best_e, best_u, cp


def _subdivide_polyline(
    pts: np.ndarray, s_vals: np.ndarray, max_seg_len: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Linearly subdivide polyline segments longer than ``max_seg_len``."""
    seg_lens = np.linalg.norm(pts[1:] - pts[:-1], axis=1)
    max_len = float(np.max(seg_lens)) if seg_lens.size > 0 else 0.0
    if max_len <= max_seg_len or max_seg_len <= 0.0:
        return pts, s_vals
    sub = max(2, int(math.ceil(max_len / max_seg_len)))
    sub = min(sub, 16)
    n_seg = len(pts) - 1
    out_pts = np.empty((n_seg * sub + 1, 3), dtype=np.float64)
    out_s = np.empty(n_seg * sub + 1, dtype=np.float64)
    alphas = np.linspace(0.0, 1.0, sub, endpoint=False)
    for e in range(n_seg):
        base = e * sub
        out_pts[base : base + sub] = (
            (1.0 - alphas)[:, np.newaxis] * pts[e] + alphas[:, np.newaxis] * pts[e + 1]
        )
        out_s[base : base + sub] = (1.0 - alphas) * s_vals[e] + alphas * s_vals[e + 1]
    out_pts[-1] = pts[-1]
    out_s[-1] = s_vals[-1]
    return out_pts, out_s


def _detect_cylinder_particle_contact(
    cyl: DeformableCylinder3D,
    pts_cyl: np.ndarray,
    s_grid: np.ndarray,
    sag_cyl: float,
    cyl_aabb_min: np.ndarray,
    cyl_aabb_max: np.ndarray,
    particle: RigidNURBSParticle3D,
    mesh_p: SurfaceCollisionMesh,
    R_p: np.ndarray,
    p_aabb_min_base: np.ndarray,
    p_aabb_max_base: np.ndarray,
    shift_p: np.ndarray,
    min_gap: float,
) -> Tuple[float, List[_FiberParticleContact]]:
    """Detect exact cylinder-vs-NURBS-particle contacts across one periodic shift.

    Returns ``(max_penetration, contacts)``.
    """
    target_clear = (
        float(cyl.radius) + float(min_gap) + float(sag_cyl) + float(mesh_p.chordal_error_bound)
    )

    # 1. World AABB broad-phase cull
    pmin = p_aabb_min_base + shift_p
    pmax = p_aabb_max_base + shift_p
    # cyl_aabb already includes cyl.radius + sag_cyl; add remaining clearance margin
    extra_pad = float(min_gap) + float(mesh_p.chordal_error_bound) + 1e-12
    if (
        cyl_aabb_max[0] + extra_pad < pmin[0]
        or pmax[0] + extra_pad < cyl_aabb_min[0]
        or cyl_aabb_max[1] + extra_pad < pmin[1]
        or pmax[1] + extra_pad < cyl_aabb_min[1]
        or cyl_aabb_max[2] + extra_pad < pmin[2]
        or pmax[2] + extra_pad < cyl_aabb_min[2]
    ):
        return 0.0, []

    pos_p_img = particle.position + shift_p
    q_pts = (pts_cyl - pos_p_img[np.newaxis, :]) @ R_p

    # Local AABB check in particle frame
    q_min = np.min(q_pts, axis=0)
    q_max = np.max(q_pts, axis=0)
    lo_p = mesh_p.local_aabb_min - target_clear
    hi_p = mesh_p.local_aabb_max + target_clear
    if np.any(q_max < lo_p) or np.any(q_min > hi_p):
        return 0.0, []

    contacts: List[_FiberParticleContact] = []
    max_pen = 0.0

    # Escape direction in local particle frame (from particle centroid to closest centerline point)
    _, _, _, cp_cent = _point_to_polyline_closest(mesh_p.centroid[np.newaxis, :], q_pts)
    esc_vec = cp_cent[0] - mesh_p.centroid
    esc_len = float(np.linalg.norm(esc_vec))
    scale_ref = max(cyl.radius, mesh_p.equivalent_radius, 1e-300)
    if esc_len > 1e-12 * scale_ref:
        escape_local = esc_vec / esc_len
    else:
        # Fallback perpendicular to local cylinder axis
        local_dir = R_p.T @ cyl.direction
        escape_local = _fallback_unit_normal(local_dir, cyl.index, particle.index)

    # 2. Dense cylinder centerline points queried against particle BVH signed distance
    max_step = 0.35 * min(cyl.radius, max(mesh_p.radius_min, 0.25 * mesh_p.equivalent_radius))
    q_sub, s_sub = _subdivide_polyline(q_pts, s_grid, max_step)
    in_pbox = np.all((q_sub >= lo_p) & (q_sub <= hi_p), axis=1)
    if np.any(in_pbox):
        cand_idx = np.flatnonzero(in_pbox)
        q_cand = q_sub[cand_idx]
        act, sd, cp_loc, n_loc = mesh_p.query_signed_distance(q_cand, target_clear)
        if np.any(act):
            act_ids = np.flatnonzero(act)
            pens = target_clear - sd[act_ids]
            pos_m = pens > 0.0
            if np.any(pos_m):
                hit_ids = act_ids[pos_m]
                hit_pens = pens[pos_m]
                # Keep up to 12 deepest centerline contacts for clean resolution-invariant response
                if len(hit_ids) > 12:
                    top_k = np.argsort(hit_pens)[::-1][:12]
                    hit_ids = hit_ids[top_k]
                    hit_pens = hit_pens[top_k]
                for loc_k, pen_val in zip(hit_ids, hit_pens):
                    sd_k = float(sd[loc_k])
                    n_l = n_loc[loc_k].copy()
                    # Bias deep containment away from particle centroid to avoid central deadlock
                    if sd_k < -0.25 * mesh_p.radius_min:
                        n_l = n_l + 1.25 * escape_local
                        nl_len = float(np.linalg.norm(n_l))
                        n_l = n_l / nl_len if nl_len > 1e-12 else escape_local
                    world_n = R_p @ n_l
                    wn_len = float(np.linalg.norm(world_n))
                    if wn_len > 1e-12:
                        world_n /= wn_len
                    else:
                        world_n = R_p @ escape_local
                    world_pt = pos_p_img + R_p @ cp_loc[loc_k]
                    s_val = float(s_sub[cand_idx[loc_k]])
                    pv = float(pen_val)
                    if pv > max_pen:
                        max_pen = pv
                    contacts.append(
                        _FiberParticleContact(
                            s_cyl=s_val,
                            world_point=world_pt,
                            normal_p_to_c=world_n,
                            penetration=pv,
                        )
                    )

    # 3. Particle surface vertices queried against exact cylinder centerline segments
    v_lo = q_min - target_clear
    v_hi = q_max + target_clear
    v_in = np.all((mesh_p.vertices >= v_lo) & (mesh_p.vertices <= v_hi), axis=1)
    if np.any(v_in):
        v_ids = np.flatnonzero(v_in)
        v_cand = mesh_p.vertices[v_ids]
        dists, seg_e, seg_u, cl_pts = _point_to_polyline_closest(v_cand, q_pts)
        hit_m = dists < target_clear
        if np.any(hit_m):
            h_local = np.flatnonzero(hit_m)
            # Check exact inside/outside status of each closest centerline point
            cl_hits = cl_pts[h_local]
            _, cl_sd, _, _ = mesh_p.query_signed_distance(cl_hits, 0.0)
            ext_mask = cl_sd >= 0.0  # Only use vertex->centerline normal when centerline point is outside
            if np.any(ext_mask):
                ext_h = h_local[ext_mask]
                pens_v = target_clear - dists[ext_h]
                if len(ext_h) > 12:
                    top_k = np.argsort(pens_v)[::-1][:12]
                    ext_h = ext_h[top_k]
                    pens_v = pens_v[top_k]
                for hk, pen_val in zip(ext_h, pens_v):
                    vid = int(v_ids[hk])
                    d_v = float(dists[hk])
                    if d_v > 1e-12 * scale_ref:
                        n_l = (cl_pts[hk] - v_cand[hk]) / d_v
                    else:
                        n_l = mesh_p.vertex_normals[vid]
                    # Confirm outward consistency with particle vertex normal
                    if float(np.dot(n_l, mesh_p.vertex_normals[vid])) < -0.5:
                        n_l = mesh_p.vertex_normals[vid]
                    world_n = R_p @ n_l
                    wn_len = float(np.linalg.norm(world_n))
                    if wn_len > 1e-12:
                        world_n /= wn_len
                    else:
                        world_n = R_p @ escape_local
                    world_pt = pos_p_img + R_p @ v_cand[hk]
                    e_idx = int(seg_e[hk])
                    u_val = float(seg_u[hk])
                    s_val = float(s_grid[e_idx] + u_val * (s_grid[e_idx + 1] - s_grid[e_idx]))
                    pv = float(pen_val)
                    if pv > max_pen:
                        max_pen = pv
                    contacts.append(
                        _FiberParticleContact(
                            s_cyl=s_val,
                            world_point=world_pt,
                            normal_p_to_c=world_n,
                            penetration=pv,
                        )
                    )

    return max_pen, contacts


# ---------------------------------------------------------------------------
# Joint Hybrid Packing Solver
# ---------------------------------------------------------------------------


class HybridPackingSolver3D:
    """Coupled multi-phase 3D packing solver for deformable fibers and rigid NURBS particles."""

    def __init__(
        self,
        min_spacing_ratio: float = 0.05,
        iterations_max: int = 800,
        bending_relaxation: float = 0.25,
        rigid_mobility: float = 0.35,
        samples_per_element: int = 2,
        wall_clearance: float = 0.0,
        eta_trans: float = 0.78,
        eta_rot: float = 0.40,
        theta_max: float = 0.15,
        solver_grid: Tuple[int, int] = ClosedNURBSShape.DEFAULT_SOLVER_GRID,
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
        if wall_clearance < 0.0:
            raise ValueError("wall_clearance must be >= 0.")

        self.min_spacing_ratio: float = float(min_spacing_ratio)
        self.iterations_max: int = int(iterations_max)
        self.bending_relaxation: float = float(bending_relaxation)
        self.rigid_mobility: float = float(rigid_mobility)
        self.samples_per_element: int = int(samples_per_element)
        self.wall_clearance: float = float(wall_clearance)
        self.eta_trans: float = float(eta_trans)
        self.eta_rot: float = float(eta_rot)
        self.theta_max: float = float(theta_max)
        self.solver_grid: Tuple[int, int] = (int(solver_grid[0]), int(solver_grid[1]))
        self.tol: Optional[float] = None if tol is None else float(tol)
        self.iteration_callback = iteration_callback

    def solve(
        self,
        cylinders: Sequence[DeformableCylinder3D],
        particles: Sequence[RigidNURBSParticle3D],
        domain: BoxDomain3D,
        *,
        voids: Optional[Sequence[RigidNURBSVoid3D]] = None,
        min_gap: Optional[float] = None,
        freeze_fibers: bool = False,
        freeze_particles: bool = False,
        frozen_particle_indices: Optional[Sequence[int]] = None,
        ignore_mobile_particle_pairs: bool = False,
    ) -> HybridPackingResult3D:
        """Jointly resolve fiber-fiber, particle-particle, fiber-particle, and wall contacts."""
        cyl_list = list(cylinders)
        part_list = list(particles)
        void_list = list(voids) if voids is not None else []
        n_cyl = len(cyl_list)
        n_part = len(part_list)

        frozen_p_mask = np.full(n_part, bool(freeze_particles), dtype=bool)
        if frozen_particle_indices is not None:
            for idx_f in frozen_particle_indices:
                idx_int = int(idx_f)
                if 0 <= idx_int < n_part:
                    frozen_p_mask[idx_int] = True
        has_movable_particles = bool(n_part > 0 and np.any(~frozen_p_mask))

        if n_cyl == 0 and n_part == 0:
            void_vf = (
                estimate_void_volume_fraction(void_list, domain) if void_list else 0.0
            )
            return HybridPackingResult3D(
                converged=True,
                iterations=0,
                max_fiber_overlap=0.0,
                max_particle_overlap=0.0,
                max_fiber_particle_overlap=0.0,
                max_boundary_violation=0.0,
                fiber_vf=0.0,
                particle_vf=0.0,
                void_vf=void_vf,
                cylinders=[],
                particles=[],
                voids=void_list,
            )

        # Build particle BVH collision meshes
        mesh_cache: Dict[int, SurfaceCollisionMesh] = {}
        meshes: List[SurfaceCollisionMesh] = []
        for p in part_list:
            sid = id(p.shape)
            mesh = mesh_cache.get(sid)
            if mesh is None:
                mesh = SurfaceCollisionMesh(
                    p.shape,
                    num_u=self.solver_grid[0],
                    num_v=self.solver_grid[1],
                )
                mesh_cache[sid] = mesh
            meshes.append(mesh)

        # Characteristic length scale & target minimum gap
        scale_radii: List[float] = []
        if n_cyl > 0:
            scale_radii.extend(float(c.radius) for c in cyl_list)
        if n_part > 0:
            scale_radii.extend(float(m.equivalent_radius) for m in meshes)
        avg_scale = float(np.mean(scale_radii))
        gap = (
            float(min_gap)
            if min_gap is not None
            else (2.0 * avg_scale * self.min_spacing_ratio)
        )
        eff_tol = self.tol if self.tol is not None else (1e-4 * avg_scale)
        dist_eps = 1e-12 * avg_scale

        # Cylinder metadata
        s_grids: List[np.ndarray] = []
        s_mids_grids: List[np.ndarray] = []
        cyl_vols = np.zeros(n_cyl, dtype=np.float64)
        for i, c in enumerate(cyl_list):
            n_seg = c.beam.num_elements * self.samples_per_element
            s_arr = np.linspace(0.0, c.length, n_seg + 1)
            s_grids.append(s_arr)
            s_mids_grids.append(0.5 * (s_arr[:-1] + s_arr[1:]))
            cyl_vols[i] = math.pi * (c.radius**2) * c.reference_arc_length()

        # Particle metadata
        eq_radii = np.array([m.equivalent_radius for m in meshes], dtype=np.float64)
        part_vols = np.array([m.volume for m in meshes], dtype=np.float64)
        r_mins = np.array([m.radius_min for m in meshes], dtype=np.float64)
        ctrl_radii = np.array([m.control_bounding_radius for m in meshes], dtype=np.float64)
        local_centroids = (
            np.array([m.centroid for m in meshes], dtype=np.float64)
            if n_part > 0
            else np.empty((0, 3), dtype=np.float64)
        )
        rg2_arr = (
            0.4 * (eq_radii**2) + np.sum(local_centroids**2, axis=1)
            if n_part > 0
            else np.empty((0,), dtype=np.float64)
        )
        chordals = np.array([m.chordal_error_bound for m in meshes], dtype=np.float64)

        # Boundary sets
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
                    if not freeze_fibers:
                        c.midpoint = (
                            c.midpoint
                            - float(b.get_signed_distance(c.midpoint)) * b.inward_normal
                        )

        # Wrap initial poses
        for c in cyl_list:
            if not freeze_fibers:
                if c.continuous:
                    c.midpoint[2] = float(domain.center[2])
                c.midpoint = domain.wrap_point(c.midpoint)
                c.solve_beam()
        for i, p in enumerate(part_list):
            if not frozen_p_mask[i]:
                p.position = domain.wrap_point(p.position)

        # Periodic shift lattices
        cyl_shifts = (
            _compute_cylinder_periodic_shifts(cyl_list, domain)
            if n_cyl > 0
            else domain.get_periodic_shifts(include_zero=True)
        )
        cyl_shifts_arr = np.asarray(cyl_shifts, dtype=np.float64)
        shift_eps = 1e-12 * float(np.min(domain.dims))
        cyl_shift_is_zero = np.linalg.norm(cyl_shifts_arr, axis=1) < shift_eps

        part_shifts_all = domain.get_periodic_shifts(include_zero=True)
        part_shifts_nz = domain.get_periodic_shifts(include_zero=False)
        part_shifts_all_arr = np.asarray(part_shifts_all, dtype=np.float64)
        part_shifts_nz_arr = (
            np.asarray(part_shifts_nz, dtype=np.float64)
            if part_shifts_nz
            else np.empty((0, 3), dtype=np.float64)
        )

        # ------------------------------------------------------------------
        # Stage 0: Fast sphere/capsule pre-separation for deeply overlapping particles
        # ------------------------------------------------------------------
        if has_movable_particles:
            for _ in range(30):
                s0_disp = np.zeros((n_part, 3), dtype=np.float64)
                any_deep = False
                s0_cents = np.array(
                    [
                        part_list[i].position
                        + part_list[i].rotation_matrix() @ local_centroids[i]
                        for i in range(n_part)
                    ],
                    dtype=np.float64,
                )
                # Particle-particle deep overlap
                for i in range(n_part):
                    fi = bool(frozen_p_mask[i])
                    for j in range(i + 1, n_part):
                        fj = bool(frozen_p_mask[j])
                        if fi and fj:
                            continue
                        if ignore_mobile_particle_pairs and (not fi) and (not fj):
                            continue
                        thresh = 0.75 * (r_mins[i] + r_mins[j])
                        delta = domain.minimum_image_vector(s0_cents[j], s0_cents[i])
                        d = float(np.linalg.norm(delta))
                        if d < thresh:
                            any_deep = True
                            ov = thresh - d
                            n_vec = (
                                delta / d
                                if d > 1e-12 * avg_scale
                                else np.eye(3)[(i + 3 * j) % 3]
                            )
                            if fi:
                                wi, wj = 0.0, 1.0
                            elif fj:
                                wi, wj = 1.0, 0.0
                            else:
                                wi = part_vols[j] / (part_vols[i] + part_vols[j])
                                wj = 1.0 - wi
                            if wi > 0.0:
                                s0_disp[i] += 0.55 * wi * ov * n_vec
                            if wj > 0.0:
                                s0_disp[j] -= 0.55 * wj * ov * n_vec
                # Particle-fiber deep overlap
                if n_cyl > 0:
                    c_polys = [c.get_centerline_points(s_grids[i]) for i, c in enumerate(cyl_list)]
                    for j in range(n_part):
                        if frozen_p_mask[j]:
                            continue
                        cent_j = s0_cents[j]
                        for i, ci in enumerate(cyl_list):
                            thresh = ci.radius + 0.75 * r_mins[j]
                            for sh in cyl_shifts:
                                q_c = cent_j + sh
                                d_arr, _, _, cp_arr = _point_to_polyline_closest(
                                    q_c[np.newaxis, :], c_polys[i]
                                )
                                d = float(d_arr[0])
                                if d < thresh:
                                    any_deep = True
                                    ov = thresh - d
                                    vec = q_c - cp_arr[0]
                                    n_vec = (
                                        vec / d
                                        if d > 1e-12 * avg_scale
                                        else _fallback_unit_normal(ci.direction, i, j)
                                    )
                                    s0_disp[j] += 0.60 * ov * n_vec
                if not any_deep:
                    break
                for j, p in enumerate(part_list):
                    if frozen_p_mask[j]:
                        continue
                    dp = s0_disp[j]
                    dp_len = float(np.linalg.norm(dp))
                    max_s = 0.4 * eq_radii[j]
                    if dp_len > max_s:
                        dp = dp * (max_s / dp_len)
                    if dp_len > 0.0:
                        p.translate(dp)
                        p.position = domain.wrap_point(p.position)

        # ------------------------------------------------------------------
        # Stage 1: Coupled fiber + particle + fiber-particle relaxation
        # ------------------------------------------------------------------
        omega_bend = self.bending_relaxation
        omega_rigid = 0.95
        mu_rigid = self.rigid_mobility
        rigid_momentum = 0.75
        cyl_rigid_vel = np.zeros((n_cyl, 3), dtype=np.float64)

        clean_passes = 0
        converged = False
        iterations_done = 0
        last_fiber_ov = 0.0
        last_part_ov = 0.0
        last_fp_ov = 0.0
        last_bviol = 0.0

        best_err = float("inf")
        stagnation_steps = 0
        escape_rng = np.random.default_rng(314159 + 17 * n_cyl + 31 * n_part)

        for it in range(1, self.iterations_max + 1):
            iterations_done = it

            # Evaluate cylinders
            polylines: List[np.ndarray] = []
            sagitta_pads: List[float] = []
            cyl_aabb_min: List[np.ndarray] = []
            cyl_aabb_max: List[np.ndarray] = []
            for i, c in enumerate(cyl_list):
                pts = c.get_centerline_points(s_grids[i])
                pts_mid_exact = c.get_centerline_points(s_mids_grids[i])
                pts_mid_chord = 0.5 * (pts[:-1] + pts[1:])
                sag = float(np.max(np.linalg.norm(pts_mid_exact - pts_mid_chord, axis=1)))
                polylines.append(pts)
                sagitta_pads.append(sag)
                pad = c.radius + sag
                cyl_aabb_min.append(pts.min(axis=0) - pad)
                cyl_aabb_max.append(pts.max(axis=0) + pad)

            elem_min_surplus: List[np.ndarray] = [
                np.full(c.beam.num_elements, np.inf, dtype=np.float64) for c in cyl_list
            ]

            # Evaluate particles
            rot_mats: List[np.ndarray] = []
            world_centroids = np.empty((n_part, 3), dtype=np.float64)
            p_aabb_min = np.empty((n_part, 3), dtype=np.float64)
            p_aabb_max = np.empty((n_part, 3), dtype=np.float64)
            for i, (p, m) in enumerate(zip(part_list, meshes)):
                R = p.rotation_matrix()
                rot_mats.append(R)
                world_centroids[i] = p.position + R @ local_centroids[i]
                bmin, bmax = _transform_aabbs_arvo(
                    m.local_aabb_min[np.newaxis, :],
                    m.local_aabb_max[np.newaxis, :],
                    R,
                    p.position,
                )
                p_aabb_min[i] = bmin[0]
                p_aabb_max[i] = bmax[0]

            # Accumulators
            cyl_pair_contacts: List[
                Tuple[int, int, float, float, np.ndarray, float, float, float, int, bool]
            ] = []
            cyl_wall_contacts: List[Tuple[int, float, np.ndarray, float, float, int]] = []
            cyl_fp_contacts: List[Tuple[int, float, np.ndarray, float, int]] = []
            cyl_obstacle_counts = np.zeros(n_cyl, dtype=np.int64)

            part_trans_accum = np.zeros((n_part, 3), dtype=np.float64)
            part_omega_accum = np.zeros((n_part, 3), dtype=np.float64)
            part_contact_counts = np.zeros(n_part, dtype=np.int64)
            part_in_contact = np.zeros(n_part, dtype=bool)

            max_fiber_ov = 0.0
            max_part_ov = 0.0
            max_fp_ov = 0.0
            max_bviol = 0.0

            # --------------------------------------------------------------
            # 1. Cylinder-cylinder contacts
            # --------------------------------------------------------------
            if n_cyl > 0 and not freeze_fibers:
                spe = self.samples_per_element
                for i in range(n_cyl):
                    ci = cyl_list[i]
                    pts_i = polylines[i]
                    min_i = cyl_aabb_min[i]
                    max_i = cyl_aabb_max[i]
                    r_i = ci.radius
                    sag_i = sagitta_pads[i]
                    seg_len_i = ci.length / float(len(pts_i) - 1)

                    for j in range(i, n_cyl):
                        cj = cyl_list[j]
                        pts_j_base = polylines[j]
                        min_j_base = cyl_aabb_min[j]
                        max_j_base = cyl_aabb_max[j]
                        r_j = cj.radius
                        sag_j = sagitta_pads[j]
                        seg_len_j = cj.length / float(len(pts_j_base) - 1)

                        base_clear = r_i + r_j + gap
                        thresh = base_clear + sag_i + sag_j + 0.5 * eff_tol
                        broad_margin = gap + 0.1 * max(r_i, r_j) + 0.5 * eff_tol
                        is_self = i == j

                        shifted_min_j = min_j_base[np.newaxis, :] + cyl_shifts_arr
                        shifted_max_j = max_j_base[np.newaxis, :] + cyl_shifts_arr
                        cand_mask = np.all(
                            (max_i[np.newaxis, :] + broad_margin) >= shifted_min_j, axis=1
                        ) & np.all(
                            (shifted_max_j + broad_margin) >= min_i[np.newaxis, :], axis=1
                        )
                        if is_self:
                            self_excl = _self_excluded_shift_mask(
                                ci, cyl_shifts_arr, cyl_shift_is_zero, domain
                            )
                            cand_mask = cand_mask & (~self_excl)
                        cand_indices = np.nonzero(cand_mask)[0]

                        for s_idx in cand_indices:
                            shift = cyl_shifts_arr[s_idx]
                            pts_j = (
                                pts_j_base
                                if cyl_shift_is_zero[s_idx]
                                else (pts_j_base + shift)
                            )
                            dist_mat, u_mat, v_mat, diff_mat = (
                                _closest_points_polylines_matrix(pts_i, pts_j)
                            )

                            surplus_mat = dist_mat - thresh
                            min_per_seg_i = np.min(surplus_mat, axis=1)
                            min_per_elem_i = np.min(
                                min_per_seg_i.reshape(ci.beam.num_elements, spe), axis=1
                            )
                            np.minimum(
                                elem_min_surplus[i], min_per_elem_i, out=elem_min_surplus[i]
                            )
                            if not is_self:
                                min_per_seg_j = np.min(surplus_mat, axis=0)
                                min_per_elem_j = np.min(
                                    min_per_seg_j.reshape(cj.beam.num_elements, spe), axis=1
                                )
                                np.minimum(
                                    elem_min_surplus[j],
                                    min_per_elem_j,
                                    out=elem_min_surplus[j],
                                )

                            min_dist_val = float(np.min(dist_mat))
                            phys_ov = (base_clear + sag_i + sag_j) - min_dist_val
                            if phys_ov > max_fiber_ov:
                                max_fiber_ov = phys_ov
                            if min_dist_val >= thresh:
                                continue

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
                                cyl_obstacle_counts[i] += 2 if is_self else 1
                                if not is_self:
                                    cyl_obstacle_counts[j] += 1
                                for s_i, s_j, normal, delta in pair_entries:
                                    cyl_pair_contacts.append(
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

                # Cylinder wall contacts
                for i, c in enumerate(cyl_list):
                    if not non_periodic_boundaries:
                        break
                    pts = polylines[i]
                    tans = c.get_centerline_tangents(s_grids[i])
                    sag_i = sagitta_pads[i]
                    for b in non_periodic_boundaries:
                        if b.name in snapped_faces[i]:
                            continue
                        if c.continuous and b.axis == 2:
                            continue
                        sd = b.get_signed_distance(pts)
                        tn = tans @ b.inward_normal
                        r_eff = c.radius * np.sqrt(np.maximum(0.0, 1.0 - tn * tn))
                        gap_offset = 0.5 * gap if b.type is BoundaryType.SYMMETRIC else 0.0
                        phys_target = r_eff + gap_offset + sag_i
                        solver_target = phys_target + 0.5 * eff_tol

                        phys_viol = float(np.max(phys_target - sd))
                        if phys_viol > max_bviol:
                            max_bviol = phys_viol

                        pt_surplus = sd - solver_target
                        seg_surplus = np.minimum(pt_surplus[:-1], pt_surplus[1:])
                        elem_surplus = np.min(
                            seg_surplus.reshape(c.beam.num_elements, spe), axis=1
                        )
                        np.minimum(
                            elem_min_surplus[i], elem_surplus, out=elem_min_surplus[i]
                        )

                        viols = solver_target - sd
                        hit_indices = np.nonzero(viols > 0.0)[0]
                        m_wall = int(hit_indices.size)
                        if m_wall > 0:
                            unif_wall = (
                                max(0.0, float(np.min(viols))) if mu_rigid > 0.0 else 0.0
                            )
                            cyl_obstacle_counts[i] += 1
                            for idx_pt in hit_indices:
                                cyl_wall_contacts.append(
                                    (
                                        i,
                                        float(s_grids[i][idx_pt]),
                                        b.inward_normal,
                                        float(viols[idx_pt]),
                                        unif_wall,
                                        m_wall,
                                    )
                                )

            # --------------------------------------------------------------
            # 2. Particle-particle & particle-wall contacts
            # --------------------------------------------------------------
            if has_movable_particles:
                for i in range(n_part):
                    fi = bool(frozen_p_mask[i])
                    p_i = part_list[i]
                    m_i = meshes[i]
                    R_i = rot_mats[i]
                    pos_i = p_i.position
                    cent_i = world_centroids[i]
                    amin_i = p_aabb_min[i]
                    amax_i = p_aabb_max[i]
                    rg2_i = float(rg2_arr[i])

                    for j in range(i + 1, n_part):
                        fj = bool(frozen_p_mask[j])
                        if fi and fj:
                            continue
                        if ignore_mobile_particle_pairs and (not fi) and (not fj):
                            continue
                        p_j = part_list[j]
                        m_j = meshes[j]
                        R_j = rot_mats[j]
                        target_ij = gap + chordals[i] + chordals[j]
                        max_reach_sq = (ctrl_radii[i] + ctrl_radii[j] + target_ij) ** 2
                        bmin_base = p_aabb_min[j]
                        bmax_base = p_aabb_max[j]
                        rg2_j = float(rg2_arr[j])

                        d_centers = (
                            p_j.position[np.newaxis, :] + part_shifts_all_arr
                        ) - pos_i[np.newaxis, :]
                        d2_centers = np.einsum("ij,ij->i", d_centers, d_centers)
                        s_cand = np.flatnonzero(d2_centers <= max_reach_sq)
                        for s_idx in s_cand:
                            shift = part_shifts_all[int(s_idx)]
                            if (
                                amax_i[0] + target_ij < bmin_base[0] + shift[0]
                                or bmax_base[0] + shift[0] + target_ij < amin_i[0]
                                or amax_i[1] + target_ij < bmin_base[1] + shift[1]
                                or bmax_base[1] + shift[1] + target_ij < amin_i[1]
                                or amax_i[2] + target_ij < bmin_base[2] + shift[2]
                                or bmax_base[2] + shift[2] + target_ij < amin_i[2]
                            ):
                                continue

                            manifold = detect_particle_contact(
                                p_i,
                                m_i,
                                p_j,
                                m_j,
                                min_gap=gap,
                                shift_b=shift,
                                R_a=R_i,
                                R_b=R_j,
                            )
                            if not manifold.has_contact:
                                continue
                            if manifold.max_penetration > max_part_ov:
                                max_part_ov = manifold.max_penetration

                            if fi:
                                w_i, w_j = 0.0, 1.0
                            elif fj:
                                w_i, w_j = 1.0, 0.0
                            else:
                                w_i = part_vols[j] / (part_vols[i] + part_vols[j])
                                w_j = 1.0 - w_i
                            pos_j_img = p_j.position + shift
                            cent_j_img = world_centroids[j] + shift
                            disp_i, tau_i, _ = _aggregate_contacts(
                                manifold.contact_points, p_i.position, sign=1.0
                            )
                            disp_j, tau_j, _ = _aggregate_contacts(
                                manifold.contact_points, pos_j_img, sign=-1.0
                            )
                            if float(np.linalg.norm(disp_i)) < 0.25 * manifold.max_penetration:
                                c_vec = cent_i - cent_j_img
                                c_len = float(np.linalg.norm(c_vec))
                                fallback_dir = (
                                    c_vec / c_len
                                    if c_len > 1e-12 * avg_scale
                                    else np.eye(3)[(i + 3 * j) % 3]
                                )
                                disp_i = disp_i + 0.5 * manifold.max_penetration * fallback_dir
                                disp_j = -disp_i

                            if w_i > 0.0:
                                part_trans_accum[i] += self.eta_trans * w_i * disp_i
                                part_omega_accum[i] += (self.eta_rot * w_i / rg2_i) * tau_i
                                part_contact_counts[i] += 1
                                part_in_contact[i] = True
                            if w_j > 0.0:
                                part_trans_accum[j] += self.eta_trans * w_j * disp_j
                                part_omega_accum[j] += (self.eta_rot * w_j / rg2_j) * tau_j
                                part_contact_counts[j] += 1
                                part_in_contact[j] = True

                # Particle self-periodic contacts
                if len(part_shifts_nz_arr) > 0:
                    nz_len_sq = np.einsum("ij,ij->i", part_shifts_nz_arr, part_shifts_nz_arr)
                    for i in range(n_part):
                        if frozen_p_mask[i]:
                            continue
                        p_i = part_list[i]
                        m_i = meshes[i]
                        R_i = rot_mats[i]
                        amin_i = p_aabb_min[i]
                        amax_i = p_aabb_max[i]
                        target_ii = gap + 2.0 * chordals[i]
                        max_reach_sq = (2.0 * ctrl_radii[i] + target_ii) ** 2
                        rg2_i = float(rg2_arr[i])
                        for s_idx in np.flatnonzero(nz_len_sq <= max_reach_sq):
                            shift = part_shifts_nz[int(s_idx)]
                            manifold = detect_particle_contact(
                                p_i, m_i, p_i, m_i, min_gap=gap, shift_b=shift, R_a=R_i, R_b=R_i
                            )
                            if not manifold.has_contact:
                                continue
                            if manifold.max_penetration > max_part_ov:
                                max_part_ov = manifold.max_penetration
                            _, tau_i, _ = _aggregate_contacts(
                                manifold.contact_points, p_i.position, sign=1.0
                            )
                            part_omega_accum[i] += (self.eta_rot / rg2_i) * tau_i
                            part_contact_counts[i] += 1
                            part_in_contact[i] = True

                # Particle boundary contacts
                for i in range(n_part):
                    if frozen_p_mask[i]:
                        continue
                    p_i = part_list[i]
                    m_i = meshes[i]
                    rg2_i = float(rg2_arr[i])
                    wall_contacts = detect_boundary_contacts(
                        p_i,
                        m_i,
                        domain,
                        min_gap=gap,
                        wall_clearance=self.wall_clearance,
                    )
                    if not wall_contacts:
                        continue
                    face_groups: Dict[Tuple[float, float, float], List[ContactPoint]] = {}
                    for cp in wall_contacts:
                        key = (
                            round(float(cp.normal_on_a[0]), 3),
                            round(float(cp.normal_on_a[1]), 3),
                            round(float(cp.normal_on_a[2]), 3),
                        )
                        face_groups.setdefault(key, []).append(cp)
                    for grp in face_groups.values():
                        disp_w, tau_w, w_pen = _aggregate_contacts(
                            grp, p_i.position, sign=1.0
                        )
                        if w_pen > max_bviol:
                            max_bviol = w_pen
                        part_trans_accum[i] += self.eta_trans * disp_w
                        part_omega_accum[i] += (self.eta_rot / rg2_i) * tau_w
                        part_contact_counts[i] += 1
                        part_in_contact[i] = True

            # --------------------------------------------------------------
            # 3. Cylinder-Particle coupled contacts
            # --------------------------------------------------------------
            if n_cyl > 0 and n_part > 0:
                for i in range(n_cyl):
                    ci = cyl_list[i]
                    pts_i = polylines[i]
                    s_i_grid = s_grids[i]
                    sag_i = sagitta_pads[i]
                    cmin_i = cyl_aabb_min[i]
                    cmax_i = cyl_aabb_max[i]

                    for j in range(n_part):
                        fj = bool(frozen_p_mask[j])
                        if freeze_fibers and fj:
                            continue
                        pj = part_list[j]
                        mj = meshes[j]
                        Rj = rot_mats[j]
                        pmin_base = p_aabb_min[j]
                        pmax_base = p_aabb_max[j]
                        rg2_j = float(rg2_arr[j])
                        extra_pad = gap + chordals[j] + 1e-12

                        # Vectorized broad-phase shift culling
                        sh_min = pmin_base[np.newaxis, :] + cyl_shifts_arr
                        sh_max = pmax_base[np.newaxis, :] + cyl_shifts_arr
                        cand_s = np.nonzero(
                            np.all((cmax_i[np.newaxis, :] + extra_pad) >= sh_min, axis=1)
                            & np.all((sh_max + extra_pad) >= cmin_i[np.newaxis, :], axis=1)
                        )[0]

                        for s_idx in cand_s:
                            shift = cyl_shifts_arr[int(s_idx)]
                            fp_pen, fp_list = _detect_cylinder_particle_contact(
                                ci,
                                pts_i,
                                s_i_grid,
                                sag_i,
                                cmin_i,
                                cmax_i,
                                pj,
                                mj,
                                Rj,
                                pmin_base,
                                pmax_base,
                                shift,
                                gap,
                            )
                            if not fp_list:
                                continue
                            if fp_pen > max_fp_ov:
                                max_fp_ov = fp_pen

                            # Keep cylinder beam from unloading nodes near an active particle
                            if not freeze_fibers:
                                elem_min_surplus[i].fill(0.0)

                            # Volume-based mobility split (clamped so both bodies can move unless frozen)
                            if freeze_fibers and not fj:
                                w_c, w_p = 0.0, 1.0
                            elif fj and not freeze_fibers:
                                w_c, w_p = 1.0, 0.0
                            elif freeze_fibers and fj:
                                w_c, w_p = 0.0, 0.0
                            else:
                                raw_wc = float(part_vols[j] / max(cyl_vols[i] + part_vols[j], 1e-300))
                                w_c = float(np.clip(raw_wc, 0.10, 0.90))
                                w_p = 1.0 - w_c

                            # Particle translational + SO(3) rotational response
                            if w_p > 0.0:
                                cp_for_p = [
                                    ContactPoint(
                                        world_point=fp.world_point,
                                        normal_on_a=fp.normal_p_to_c,
                                        penetration=fp.penetration,
                                    )
                                    for fp in fp_list
                                ]
                                pos_p_img = pj.position + shift
                                disp_p, tau_p, _ = _aggregate_contacts(
                                    cp_for_p, pos_p_img, sign=-1.0
                                )
                                part_trans_accum[j] += self.eta_trans * w_p * disp_p
                                part_omega_accum[j] += (self.eta_rot * w_p / rg2_j) * tau_p
                                part_contact_counts[j] += 1
                                part_in_contact[j] = True

                            # Cylinder translational + Euler-Bernoulli bending response
                            if w_c > 0.0:
                                m_fp = len(fp_list)
                                cyl_obstacle_counts[i] += 1
                                for fp in fp_list:
                                    cyl_fp_contacts.append(
                                        (
                                            i,
                                            fp.s_cyl,
                                            fp.normal_p_to_c,
                                            w_c * fp.penetration,
                                            m_fp,
                                        )
                                    )

            last_fiber_ov = max_fiber_ov
            last_part_ov = max_part_ov
            last_fp_ov = max_fp_ov
            last_bviol = max_bviol

            max_ov_all = max(max_fiber_ov, max_part_ov, max_fp_ov)
            if self.iteration_callback is not None:
                self.iteration_callback(it, max_ov_all, max_bviol)

            if max_ov_all <= eff_tol and max_bviol <= eff_tol:
                clean_passes += 1
                if clean_passes >= 2:
                    converged = True
                    break
                continue
            clean_passes = 0

            # Stagnation detection for deterministic escape perturbation
            curr_err = max(max_ov_all, max_bviol)
            if curr_err < 0.985 * best_err:
                best_err = curr_err
                stagnation_steps = 0
            else:
                stagnation_steps += 1
            apply_escape = stagnation_steps >= 25
            if apply_escape:
                stagnation_steps = 0
                best_err = curr_err

            # --------------------------------------------------------------
            # 4. Update Cylinders
            # --------------------------------------------------------------
            if n_cyl > 0 and not freeze_fibers:
                cyl_rigid_shifts = np.zeros((n_cyl, 3), dtype=np.float64)

                for (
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
                ) in cyl_pair_contacts:
                    ci = cyl_list[i]
                    cj = cyl_list[j]
                    if is_self:
                        eff_mi = max(int(cyl_obstacle_counts[i]) * m_pair, 1)
                        DeformableCylinderPackingSolver3D._apply_contact_step(
                            ci, s_i, normal, 0.5 * delta, 0.0, eff_mi,
                            omega_bend, 0.0, 0.0, cyl_rigid_shifts[i], snapped_normals[i],
                        )
                        DeformableCylinderPackingSolver3D._apply_contact_step(
                            ci, s_j, -normal, 0.5 * delta, 0.0, eff_mi,
                            omega_bend, 0.0, 0.0, cyl_rigid_shifts[i], snapped_normals[i],
                        )
                    else:
                        w_i = cj.radius / (ci.radius + cj.radius)
                        w_j = ci.radius / (ci.radius + cj.radius)
                        n_i = (
                            _project_out_normals(normal, snapped_normals[i])
                            if snapped_normals[i]
                            else normal
                        )
                        n_j = (
                            _project_out_normals(-normal, snapped_normals[j])
                            if snapped_normals[j]
                            else -normal
                        )
                        if float(np.linalg.norm(n_i)) < 1e-10 and float(np.linalg.norm(n_j)) >= 1e-10:
                            w_i, w_j = 0.0, 1.0
                        elif float(np.linalg.norm(n_j)) < 1e-10 and float(np.linalg.norm(n_i)) >= 1e-10:
                            w_i, w_j = 1.0, 0.0
                        if w_i > 0.0:
                            DeformableCylinderPackingSolver3D._apply_contact_step(
                                ci, s_i, normal, w_i * delta, w_i * min(unif_i, delta),
                                max(int(cyl_obstacle_counts[i]) * m_pair, 1),
                                omega_bend, omega_rigid, mu_rigid,
                                cyl_rigid_shifts[i], snapped_normals[i],
                            )
                        if w_j > 0.0:
                            DeformableCylinderPackingSolver3D._apply_contact_step(
                                cj, s_j, -normal, w_j * delta, w_j * min(unif_j, delta),
                                max(int(cyl_obstacle_counts[j]) * m_pair, 1),
                                omega_bend, omega_rigid, mu_rigid,
                                cyl_rigid_shifts[j], snapped_normals[j],
                            )

                for i, s_i, inward_n, delta, unif_wall, m_wall in cyl_wall_contacts:
                    DeformableCylinderPackingSolver3D._apply_contact_step(
                        cyl_list[i], s_i, inward_n, delta, min(unif_wall, delta),
                        max(int(cyl_obstacle_counts[i]) * m_wall, 1),
                        omega_bend, omega_rigid, mu_rigid,
                        cyl_rigid_shifts[i], snapped_normals[i],
                    )

                for i, s_i, normal, target_d, m_fp in cyl_fp_contacts:
                    DeformableCylinderPackingSolver3D._apply_contact_step(
                        cyl_list[i], s_i, normal, target_d, 0.0,
                        max(int(cyl_obstacle_counts[i]) * m_fp, 1),
                        omega_bend, omega_rigid, mu_rigid,
                        cyl_rigid_shifts[i], snapped_normals[i],
                    )

                DeformableCylinderPackingSolver3D._unload_stale_loads(
                    cyl_list, elem_min_surplus
                )

                for i, c in enumerate(cyl_list):
                    if snapped_normals[i]:
                        shift_i = _project_out_normals(
                            cyl_rigid_shifts[i], snapped_normals[i]
                        )
                        DeformableCylinderPackingSolver3D._enforce_snapped_plane_loads(
                            c, snapped_normals[i]
                        )
                    else:
                        shift_i = cyl_rigid_shifts[i]

                    if c.continuous and abs(float(shift_i[2])) > 0.0:
                        shift_i = (
                            shift_i
                            - (float(shift_i[2]) / float(c.direction[2])) * c.direction
                        )
                        shift_i[2] = 0.0
                        if snapped_normals[i]:
                            shift_i = _project_out_normals(shift_i, snapped_normals[i])
                            shift_i[2] = 0.0

                    if np.any(shift_i != 0.0):
                        if float(np.dot(cyl_rigid_vel[i], shift_i)) > 0.0:
                            step_i = shift_i + rigid_momentum * cyl_rigid_vel[i]
                            step_norm = float(np.linalg.norm(step_i))
                            max_step = 0.5 * c.radius
                            if step_norm > max_step:
                                step_i = step_i * (max_step / step_norm)
                            cyl_rigid_vel[i] = step_i
                        else:
                            step_i = shift_i
                            cyl_rigid_vel[i] = shift_i.copy()
                        c.translate(step_i)
                    else:
                        cyl_rigid_vel[i].fill(0.0)

                    for b in sym_boundaries:
                        if b.name in snapped_faces[i]:
                            sd_m = float(b.get_signed_distance(c.midpoint))
                            if sd_m != 0.0:
                                c.midpoint = c.midpoint - sd_m * b.inward_normal
                    c.midpoint = domain.wrap_point(c.midpoint)
                    c.solve_beam()

            # --------------------------------------------------------------
            # 5. Update Particles
            # --------------------------------------------------------------
            if has_movable_particles:
                for i, p in enumerate(part_list):
                    if frozen_p_mask[i]:
                        continue
                    cnt = int(part_contact_counts[i])
                    if cnt == 0:
                        continue
                    damp = 1.0 / max(1.0, 0.70 * float(cnt))
                    dp = part_trans_accum[i] * damp
                    d_omega = part_omega_accum[i] * damp

                    if apply_escape and part_in_contact[i]:
                        rt = escape_rng.normal(0.0, 1.0, size=3)
                        rt_len = float(np.linalg.norm(rt))
                        if rt_len > 1e-12:
                            dp = dp + (0.04 * eq_radii[i] / rt_len) * rt
                        rw = escape_rng.normal(0.0, 1.0, size=3)
                        rw_len = float(np.linalg.norm(rw))
                        if rw_len > 1e-12:
                            d_omega = d_omega + (0.07 / rw_len) * rw

                    dp_len = float(np.linalg.norm(dp))
                    max_dp = 0.35 * eq_radii[i]
                    if dp_len > max_dp:
                        dp = dp * (max_dp / dp_len)
                        dp_len = max_dp

                    w_len = float(np.linalg.norm(d_omega))
                    if w_len > self.theta_max:
                        d_omega = d_omega * (self.theta_max / w_len)
                        w_len = self.theta_max

                    if dp_len > 0.0:
                        p.translate(dp)
                        p.position = domain.wrap_point(p.position)
                    if w_len > 0.0:
                        p.rotate_by_angular_step(d_omega)

        fiber_vf = float(np.sum(cyl_vols) / domain.volume) if n_cyl > 0 else 0.0
        particle_vf = float(np.sum(part_vols) / domain.volume) if n_part > 0 else 0.0
        void_vf = (
            estimate_void_volume_fraction(void_list, domain) if void_list else 0.0
        )

        return HybridPackingResult3D(
            converged=converged,
            iterations=iterations_done,
            max_fiber_overlap=max(0.0, float(last_fiber_ov)),
            max_particle_overlap=max(0.0, float(last_part_ov)),
            max_fiber_particle_overlap=max(0.0, float(last_fp_ov)),
            max_boundary_violation=max(0.0, float(last_bviol)),
            fiber_vf=fiber_vf,
            particle_vf=particle_vf,
            void_vf=void_vf,
            cylinders=cyl_list,
            particles=part_list,
            voids=void_list,
        )


# ---------------------------------------------------------------------------
# Independent Hybrid Packing Verifier
# ---------------------------------------------------------------------------


def verify_hybrid_packing_3d(
    cylinders: Sequence[DeformableCylinder3D],
    particles: Sequence[RigidNURBSParticle3D],
    domain: BoxDomain3D,
    *,
    voids: Optional[Sequence[RigidNURBSVoid3D]] = None,
    min_gap: float = 0.0,
    wall_clearance: float = 0.0,
    surface_samples_per_cylinder: int = 64,
    num_u: int = 24,
    num_v: int = 36,
    tol: Optional[float] = None,
) -> HybridVerificationReport3D:
    """Independently verify zero fiber-fiber, particle-particle, and fiber-particle overlaps."""
    cyl_list = list(cylinders)
    part_list = list(particles)
    void_list = list(voids) if voids is not None else []

    scale_radii: List[float] = [float(c.radius) for c in cyl_list] + [
        float(p.shape.compute_shape_metrics().equivalent_radius) for p in part_list
    ]
    avg_scale = float(np.mean(scale_radii)) if scale_radii else 1.0
    eff_tol = (1e-3 * avg_scale) if tol is None else float(tol)

    # 1. Verify fiber-fiber and cylinder boundaries
    cyl_rep = verify_cylinder_packing(
        cyl_list,
        domain,
        min_gap=min_gap,
        surface_samples_per_cylinder=surface_samples_per_cylinder,
        tol=eff_tol,
    )

    # 2. Verify particle-particle and particle boundaries
    part_rep = verify_nurbs_packing_independent(
        part_list,
        domain,
        min_gap=min_gap,
        wall_clearance=wall_clearance,
        num_u=num_u,
        num_v=num_v,
        tol=eff_tol,
    )

    # 3. Independently verify every fiber-particle pair across all periodic shifts
    max_fp_overlap = 0.0
    min_fp_clearance = float("inf")
    fp_overlap_pairs_set = set()

    if cyl_list and part_list:
        n_samples = max(int(surface_samples_per_cylinder), 48)
        cyl_pts_list: List[np.ndarray] = []
        cyl_rings_list: List[np.ndarray] = []
        cyl_amin: List[np.ndarray] = []
        cyl_amax: List[np.ndarray] = []
        for c in cyl_list:
            s_vals = np.linspace(0.0, c.length, n_samples)
            pts = c.get_centerline_points(s_vals)
            tans = c.get_centerline_tangents(s_vals)
            rings = _sample_cylinder_surface_rings(pts, tans, c.radius, ring_points=16)
            cyl_pts_list.append(pts)
            cyl_rings_list.append(rings)
            cyl_amin.append(pts.min(axis=0) - c.radius)
            cyl_amax.append(pts.max(axis=0) + c.radius)

        part_verts_list: List[np.ndarray] = []
        part_tris_list: List[np.ndarray] = []
        part_amin: List[np.ndarray] = []
        part_amax: List[np.ndarray] = []
        for p in part_list:
            _, wv, tris, _ = _evaluate_independent_mesh(p, num_u=num_u, num_v=num_v)
            part_verts_list.append(wv)
            part_tris_list.append(tris)
            part_amin.append(np.min(wv, axis=0))
            part_amax.append(np.max(wv, axis=0))

        shifts = _compute_cylinder_periodic_shifts(cyl_list, domain)
        check_thresh = float(min_gap) + eff_tol

        for i, ci in enumerate(cyl_list):
            c_pts = cyl_pts_list[i]
            c_rings = cyl_rings_list[i]
            cmin = cyl_amin[i]
            cmax = cyl_amax[i]
            r_f = float(ci.radius)

            for j, pj in enumerate(part_list):
                pv_base = part_verts_list[j]
                ptris = part_tris_list[j]
                pmin_base = part_amin[j]
                pmax_base = part_amax[j]

                for sh in shifts:
                    pmin = pmin_base + sh
                    pmax = pmax_base + sh
                    bgap = _aabb_gap(cmin, cmax, pmin, pmax)
                    if bgap > check_thresh and bgap >= min_fp_clearance:
                        continue

                    pv = pv_base if not np.any(sh) else (pv_base + sh[np.newaxis, :])

                    # (a) Exact particle surface vertices -> cylinder centerline segments
                    d_v, _, _, _ = _point_to_polyline_closest(pv, c_pts)
                    min_surf_d_v = float(np.min(d_v)) - r_f
                    if min_surf_d_v < min_fp_clearance:
                        min_fp_clearance = min_surf_d_v
                    ov_v = float(min_gap) - min_surf_d_v
                    if ov_v > max_fp_overlap:
                        max_fp_overlap = ov_v
                    if ov_v > eff_tol:
                        fp_overlap_pairs_set.add((ci.index, pj.index))

                    # (b) Cylinder centerline & surface rings inside particle AABB
                    if bgap <= check_thresh:
                        # Check centerline containment via winding number
                        in_p_cl = np.all((c_pts >= pmin) & (c_pts <= pmax), axis=1)
                        if np.any(in_p_cl):
                            w_cl = generalized_winding_number(c_pts[in_p_cl], pv, ptris)
                            if np.any(w_cl > 0.5):
                                fp_overlap_pairs_set.add((ci.index, pj.index))
                                # Deep penetration >= r_f
                                max_fp_overlap = max(max_fp_overlap, r_f + float(min_gap))
                                min_fp_clearance = min(min_fp_clearance, -r_f)

                        # Check cylinder surface ring points inside particle
                        in_p_ring = np.all(
                            (c_rings >= pmin - check_thresh)
                            & (c_rings <= pmax + check_thresh),
                            axis=1,
                        )
                        if np.any(in_p_ring):
                            cand_r = c_rings[in_p_ring]
                            w_r = generalized_winding_number(cand_r, pv, ptris)
                            if np.any(w_r > 0.5):
                                fp_overlap_pairs_set.add((ci.index, pj.index))
                                # Compute depth of penetrating ring points to particle triangles
                                tv0 = pv[ptris[:, 0]]
                                tv1 = pv[ptris[:, 1]]
                                tv2 = pv[ptris[:, 2]]
                                for rp in cand_r[w_r > 0.5][:16]:
                                    _, dsq = closest_points_paired(
                                        np.broadcast_to(rp, (len(ptris), 3)),
                                        tv0,
                                        tv1,
                                        tv2,
                                    )
                                    depth = float(np.sqrt(max(0.0, float(np.min(dsq)))))
                                    max_fp_overlap = max(max_fp_overlap, depth + float(min_gap))
                                    min_fp_clearance = min(min_fp_clearance, -depth)
                            else:
                                # Outside ring points: check exact distance to nearby triangles
                                tv0 = pv[ptris[:, 0]]
                                tv1 = pv[ptris[:, 1]]
                                tv2 = pv[ptris[:, 2]]
                                tmin = np.minimum(np.minimum(tv0, tv1), tv2)
                                tmax = np.maximum(np.maximum(tv0, tv1), tv2)
                                r_lo = np.min(cand_r, axis=0) - check_thresh
                                r_hi = np.max(cand_r, axis=0) + check_thresh
                                ct = np.flatnonzero(
                                    np.all((tmax >= r_lo) & (tmin <= r_hi), axis=1)
                                )
                                if len(ct) > 0:
                                    # Subsample up to 48 closest ring points to particle AABB
                                    if len(cand_r) > 48:
                                        d_box = np.linalg.norm(
                                            np.maximum(
                                                0.0,
                                                np.maximum(pmin - cand_r, cand_r - pmax),
                                            ),
                                            axis=1,
                                        )
                                        cand_r = cand_r[np.argpartition(d_box, 47)[:48]]
                                    rr = np.repeat(cand_r, len(ct), axis=0)
                                    tt = np.tile(ct, len(cand_r))
                                    _, dsq = closest_points_paired(
                                        rr, tv0[tt], tv1[tt], tv2[tt]
                                    )
                                    d_min_r = float(np.sqrt(max(0.0, float(np.min(dsq)))))
                                    if d_min_r < min_fp_clearance:
                                        min_fp_clearance = d_min_r
                                    ov_r = float(min_gap) - d_min_r
                                    if ov_r > max_fp_overlap:
                                        max_fp_overlap = ov_r
                                    if ov_r > eff_tol:
                                        fp_overlap_pairs_set.add((ci.index, pj.index))

    fiber_vf = (
        float(
            sum(math.pi * (c.radius**2) * c.reference_arc_length() for c in cyl_list)
            / domain.volume
        )
        if cyl_list
        else 0.0
    )
    particle_vf = (
        float(
            sum(p.shape.compute_shape_metrics().volume for p in part_list) / domain.volume
        )
        if part_list
        else 0.0
    )
    void_vf = estimate_void_volume_fraction(void_list, domain) if void_list else 0.0

    max_bviol = max(cyl_rep.max_boundary_violation, part_rep.max_boundary_violation)
    fp_ok = (len(fp_overlap_pairs_set) == 0) and (max_fp_overlap <= eff_tol)
    passed = bool(cyl_rep.passed and part_rep.passed and fp_ok)

    return HybridVerificationReport3D(
        passed=passed,
        max_fiber_overlap=float(cyl_rep.max_overlap),
        max_particle_overlap=float(part_rep.max_penetration),
        max_fiber_particle_overlap=float(max_fp_overlap),
        max_boundary_violation=float(max_bviol),
        min_fiber_clearance=float(cyl_rep.min_clearance),
        min_particle_clearance=float(part_rep.min_clearance),
        min_fiber_particle_clearance=float(min_fp_clearance),
        overlapping_fiber_pairs=list(cyl_rep.overlapping_pairs),
        overlapping_particle_pairs=list(part_rep.intersecting_pairs),
        overlapping_fiber_particle_pairs=sorted(fp_overlap_pairs_set),
        fiber_vf=fiber_vf,
        particle_vf=particle_vf,
        void_vf=void_vf,
        rigidity_preserved=bool(part_rep.rigidity_preserved),
        max_equilibrium_residual=float(cyl_rep.max_equilibrium_residual),
    )


# ---------------------------------------------------------------------------
# High-Level Multi-Phase Hybrid 3D RVE Facade
# ---------------------------------------------------------------------------


class HybridRVE3D:
    """Unified multi-phase 3D RVE combining fibers, rigid NURBS particles, and voids."""

    def __init__(self) -> None:
        self.domain: Optional[BoxDomain3D] = None
        self.cylinders: List[DeformableCylinder3D] = []
        self.particles: List[RigidNURBSParticle3D] = []
        self.voids: List[RigidNURBSVoid3D] = []
        self.last_result: Optional[HybridPackingResult3D] = None

    def initialize_box_rve(
        self,
        box_dims: Sequence[float],
        boundary_type: Union[
            BoundaryType,
            Sequence[BoundaryType],
            Mapping[str, BoundaryType],
        ] = BoundaryType.PERIODIC,
        origin: Sequence[float] = (0.0, 0.0, 0.0),
    ) -> "HybridRVE3D":
        """Initialize the shared 3D box domain for the hybrid RVE."""
        self.domain = BoxDomain3D(
            dims=box_dims, boundary_type=boundary_type, origin=origin
        )
        self.cylinders = []
        self.particles = []
        self.voids = []
        self.last_result = None
        return self

    def add_fibers(
        self,
        num_fibers: Optional[int] = None,
        *,
        fiber_vf: Optional[float] = None,
        avg_diam: Optional[float] = None,
        fiber_length: Optional[float] = None,
        fiber_length_ratio: float = 0.65,
        continuous: bool = False,
        diam_std_dev: float = 0.0,
        misalignment_std_deg: float = 0.0,
        max_misalignment_deg: float = 30.0,
        target_orientation_tensor: Optional[np.ndarray] = None,
        target_orientation_tensor_4: Optional[np.ndarray] = None,
        orientation_method: str = "bingham",
        orientation_refine: bool = True,
        youngs_modulus: float = 1.0,
        end_condition: Optional[BeamEndCondition] = None,
        num_elements: int = 10,
        foundation_stiffness: float = 0.0,
        radii: Optional[Sequence[float]] = None,
        initial_midpoints: Optional[Sequence[Sequence[float]]] = None,
        initial_orientations: Optional[Sequence[Sequence[float]]] = None,
        cylinders: Optional[Sequence[DeformableCylinder3D]] = None,
        waviness_harmonics: int = 1,
        seed: Optional[int] = None,
    ) -> "HybridRVE3D":
        """Add continuous or chopped deformable fibers into the initialized domain."""
        if self.domain is None:
            raise ValueError("Call initialize_box_rve() before add_fibers().")

        if cylinders is not None:
            start_idx = len(self.cylinders)
            for k, c in enumerate(cylinders):
                if not isinstance(c, DeformableCylinder3D):
                    raise ValueError(
                        f"All cylinders must be DeformableCylinder3D, got {type(c).__name__}."
                    )
                c.index = start_idx + k
                self.cylinders.append(c)
            return self

        if num_fibers is None or isinstance(num_fibers, bool) or int(num_fibers) < 1:
            raise ValueError(f"num_fibers must be an integer >= 1, got {num_fibers!r}.")
        n_fib = int(num_fibers)
        domain = self.domain
        is_cont = bool(continuous)
        z_periodic = bool(domain.periodic_axes[2])

        if is_cont and target_orientation_tensor is not None:
            raise ValueError(
                "target_orientation_tensor is only supported for finite/chopped fibers (continuous=False)."
            )

        rng = np.random.default_rng(seed)

        # 1. Orientations
        if target_orientation_tensor is not None:
            meth = str(orientation_method).strip().lower()
            if meth == "bingham":
                ores = sample_orientations_bingham(
                    n_fib,
                    target_orientation_tensor,
                    target_a4=target_orientation_tensor_4,
                    refine=orientation_refine,
                    seed=int(rng.integers(0, 2**31 - 1)),
                )
            elif meth in ("folgar_tucker", "folgar-tucker"):
                ores = sample_orientations_folgar_tucker(
                    n_fib,
                    target_orientation_tensor,
                    target_a4=target_orientation_tensor_4,
                    refine=orientation_refine,
                    seed=int(rng.integers(0, 2**31 - 1)),
                )
            else:
                raise ValueError(
                    f"Unknown orientation_method {orientation_method!r}; expected 'bingham' or 'folgar_tucker'."
                )
            directions = ores.orientations.copy()
        elif initial_orientations is not None:
            if len(initial_orientations) != n_fib:
                raise ValueError("initial_orientations must have length num_fibers.")
            directions = np.empty((n_fib, 3), dtype=np.float64)
            for k, orient in enumerate(initial_orientations):
                arr_o = np.asarray(orient, dtype=np.float64)
                if arr_o.shape == (2,):
                    th, ph = float(arr_o[0]), float(arr_o[1])
                    vec_o = np.array(
                        [math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th)],
                        dtype=np.float64,
                    )
                elif arr_o.shape == (3,):
                    nrm = float(np.linalg.norm(arr_o))
                    if nrm <= 0.0 or not np.all(np.isfinite(arr_o)):
                        raise ValueError("Orientation direction vectors must be finite and non-zero.")
                    vec_o = arr_o / nrm
                else:
                    raise ValueError("Each orientation must be (theta, phi) or a 3D vector.")
                if is_cont:
                    if abs(float(vec_o[2])) <= 1e-6:
                        raise ValueError("Continuous cylinders must have non-zero z direction.")
                    if vec_o[2] < 0.0:
                        vec_o = -vec_o
                directions[k] = vec_o
        elif misalignment_std_deg == 0.0:
            directions = np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float64), (n_fib, 1))
        else:
            directions = np.empty((n_fib, 3), dtype=np.float64)
            for k in range(n_fib):
                th_deg = abs(float(rng.normal(0.0, misalignment_std_deg)))
                while th_deg > max_misalignment_deg:
                    th_deg = abs(float(rng.normal(0.0, misalignment_std_deg)))
                th = math.radians(th_deg)
                ph = float(rng.uniform(0.0, 2.0 * math.pi))
                directions[k] = [
                    math.sin(th) * math.cos(ph),
                    math.sin(th) * math.sin(ph),
                    math.cos(th),
                ]

        # 2. Lengths
        lz = float(domain.dims[2])
        if is_cont:
            fiber_lengths = lz / np.abs(directions[:, 2])
        else:
            if fiber_length is not None:
                fl_val = float(fiber_length)
                if not math.isfinite(fl_val) or fl_val <= 0.0:
                    raise ValueError(f"fiber_length must be positive finite, got {fiber_length!r}.")
            else:
                fl_val = float(fiber_length_ratio) * float(np.min(domain.dims))
            fiber_lengths = np.full(n_fib, fl_val, dtype=np.float64)

        # 3. Radii
        if radii is not None:
            radii_arr = np.asarray(radii, dtype=np.float64)
            if radii_arr.shape != (n_fib,) or not np.all(radii_arr > 0.0):
                raise ValueError("radii must be positive finite array of length num_fibers.")
        elif avg_diam is not None:
            avg_d = float(avg_diam)
            if not math.isfinite(avg_d) or avg_d <= 0.0:
                raise ValueError(f"avg_diam must be positive finite, got {avg_diam!r}.")
            if diam_std_dev == 0.0:
                radii_arr = np.full(n_fib, 0.5 * avg_d, dtype=np.float64)
            else:
                diams = np.empty(n_fib, dtype=np.float64)
                min_d = 0.2 * avg_d
                for k in range(n_fib):
                    dv = float(rng.normal(avg_d, diam_std_dev))
                    while dv < min_d:
                        dv = float(rng.normal(avg_d, diam_std_dev))
                    diams[k] = dv
                radii_arr = 0.5 * diams
        elif fiber_vf is not None:
            vf_val = float(fiber_vf)
            if not math.isfinite(vf_val) or not (0.0 < vf_val < 1.0):
                raise ValueError(f"fiber_vf must be in (0, 1), got {fiber_vf!r}.")
            sum_len = float(np.sum(fiber_lengths))
            r_eq = math.sqrt((vf_val * domain.volume) / (math.pi * sum_len))
            radii_arr = np.full(n_fib, r_eq, dtype=np.float64)
        else:
            raise ValueError("Specify avg_diam, fiber_vf, or radii in add_fibers().")

        # Validate geometric fit along ALL 3 axes for finite cylinders
        if not is_cont:
            for k in range(n_fib):
                r_k = float(radii_arr[k])
                len_k = float(fiber_lengths[k])
                d_k = directions[k]
                for axis in range(3):
                    l_ax = float(domain.dims[axis])
                    comp = abs(float(d_k[axis]))
                    sin_a = math.sqrt(max(0.0, 1.0 - comp * comp))
                    if domain.periodic_axes[axis]:
                        if len_k * comp + 2.0 * r_k >= l_ax:
                            raise ValueError(
                                f"Fiber {k} (L={len_k:.4g}, r={r_k:.4g}) cannot clear "
                                f"self-periodic image along axis {axis} (L_axis={l_ax:.4g})."
                            )
                    else:
                        if len_k * comp + 2.0 * r_k * sin_a >= l_ax:
                            raise ValueError(
                                f"Fiber {k} (L={len_k:.4g}, r={r_k:.4g}) does not fit "
                                f"inside non-periodic axis {axis} (L_axis={l_ax:.4g})."
                            )

        # 4. Initial midpoints
        resolved_end_condition = (
            (BeamEndCondition.PERIODIC if (is_cont and z_periodic) else BeamEndCondition.SIMPLY_SUPPORTED)
            if end_condition is None
            else end_condition
        )

        if initial_midpoints is not None:
            mids = np.asarray(initial_midpoints, dtype=np.float64).copy()
            if mids.shape != (n_fib, 3) or not np.all(np.isfinite(mids)):
                raise ValueError("initial_midpoints must have shape (num_fibers, 3).")
            if is_cont:
                mids[:, 2] = float(domain.center[2])
        else:
            mids = np.empty((n_fib, 3), dtype=np.float64)
            aligned_mode = (
                misalignment_std_deg == 0.0
                and initial_orientations is None
                and target_orientation_tensor is None
            )
            for k in range(n_fib):
                r_k = float(radii_arr[k])
                d_k = directions[k]
                len_k = float(fiber_lengths[k])
                for axis in range(3):
                    if is_cont and axis == 2:
                        mids[k, axis] = float(domain.center[2])
                    elif domain.periodic_axes[axis]:
                        if axis == 2 and aligned_mode and is_cont:
                            mids[k, axis] = float(domain.center[axis])
                        else:
                            mids[k, axis] = float(
                                rng.uniform(domain.origin[axis], domain.max_corner[axis])
                            )
                    else:
                        comp = abs(float(d_k[axis]))
                        sin_a = math.sqrt(max(0.0, 1.0 - comp * comp))
                        half_span = 0.5 * len_k * comp + r_k * sin_a
                        lo = float(domain.origin[axis]) + half_span + 0.05 * r_k
                        hi = float(domain.max_corner[axis]) - half_span - 0.05 * r_k
                        mids[k, axis] = (
                            float(rng.uniform(lo, hi))
                            if lo < hi
                            else float(domain.center[axis])
                        )

        start_idx = len(self.cylinders)
        for k in range(n_fib):
            self.cylinders.append(
                DeformableCylinder3D(
                    index=start_idx + k,
                    midpoint=mids[k],
                    direction=directions[k],
                    length=float(fiber_lengths[k]),
                    radius=float(radii_arr[k]),
                    youngs_modulus=youngs_modulus,
                    end_condition=resolved_end_condition,
                    num_elements=num_elements,
                    foundation_stiffness=foundation_stiffness,
                    continuous=is_cont,
                    waviness_harmonics=waviness_harmonics,
                )
            )
        return self

    def add_particles(
        self,
        num_particles: Optional[int] = None,
        *,
        particle_vf: Optional[float] = None,
        equivalent_radius: Optional[float] = None,
        aspect_ratios: Sequence[float] = (1.0, 1.0, 1.0),
        roughness: float = 0.20,
        angularity: float = 0.40,
        shape_descriptors: Optional[Sequence[ParticleShapeDescriptor]] = None,
        shapes: Optional[Sequence[ClosedNURBSShape]] = None,
        initial_positions: Optional[Sequence[Sequence[float]]] = None,
        initial_quaternions: Optional[Sequence[Sequence[float]]] = None,
        particles: Optional[Sequence[RigidNURBSParticle3D]] = None,
        seed: Optional[int] = None,
    ) -> "HybridRVE3D":
        """Add rigid closed-NURBS secondary particles into the initialized domain."""
        if self.domain is None:
            raise ValueError("Call initialize_box_rve() before add_particles().")

        if particles is not None:
            start_idx = len(self.particles)
            for k, p in enumerate(particles):
                if not isinstance(p, RigidNURBSParticle3D):
                    raise ValueError(
                        f"All particles must be RigidNURBSParticle3D, got {type(p).__name__}."
                    )
                p.index = start_idx + k
                self.particles.append(p)
            return self

        if num_particles is None or isinstance(num_particles, bool) or int(num_particles) < 1:
            raise ValueError(f"num_particles must be an integer >= 1, got {num_particles!r}.")
        n_part = int(num_particles)
        domain = self.domain
        rng = np.random.default_rng(seed)

        # 1. Shapes
        if shapes is not None:
            if len(shapes) != n_part:
                raise ValueError(f"shapes length ({len(shapes)}) must equal num_particles ({n_part}).")
            part_shapes = list(shapes)
        elif shape_descriptors is not None:
            if len(shape_descriptors) != n_part:
                raise ValueError(
                    f"shape_descriptors length ({len(shape_descriptors)}) must equal num_particles ({n_part})."
                )
            part_shapes = [generate_nerds_nurbs_particle(d) for d in shape_descriptors]
        else:
            if equivalent_radius is not None:
                base_r = float(equivalent_radius)
            elif particle_vf is not None:
                vf_val = float(particle_vf)
                if not math.isfinite(vf_val) or not (0.0 < vf_val < 1.0):
                    raise ValueError(f"particle_vf must be in (0, 1), got {particle_vf!r}.")
                base_r = ((3.0 * vf_val * domain.volume) / (4.0 * math.pi * n_part)) ** (1.0 / 3.0)
            else:
                raise ValueError("Specify equivalent_radius, particle_vf, shapes, or shape_descriptors.")

            ar_t = (float(aspect_ratios[0]), float(aspect_ratios[1]), float(aspect_ratios[2]))
            part_shapes = []
            for i in range(n_part):
                sub_seed = int(rng.integers(0, 2**24)) * 1024 + i + 3
                desc = ParticleShapeDescriptor(
                    equivalent_radius=base_r,
                    aspect_ratios=ar_t,
                    roughness=float(roughness),
                    angularity=float(angularity),
                    seed=sub_seed,
                )
                part_shapes.append(generate_nerds_nurbs_particle(desc))

        # Calibrate volume strictly to particle_vf if provided alongside shapes/descriptors
        if particle_vf is not None:
            vf_val = float(particle_vf)
            raw_vol = float(sum(s.compute_shape_metrics().volume for s in part_shapes))
            scale = ((vf_val * domain.volume) / raw_vol) ** (1.0 / 3.0)
            if abs(scale - 1.0) > 1e-12:
                part_shapes = [scale_closed_nurbs_shape(s, scale) for s in part_shapes]

        metrics_list = [s.compute_shape_metrics() for s in part_shapes]

        # 2. Positions (with light rejection sampling away from existing fibers to speed up convergence)
        if initial_positions is not None:
            if len(initial_positions) != n_part:
                raise ValueError("initial_positions length must equal num_particles.")
            positions = [
                domain.wrap_point(np.asarray(pos, dtype=np.float64))
                for pos in initial_positions
            ]
        else:
            cyl_polys = [c.get_centerline_points() for c in self.cylinders]
            cyl_rads = [c.radius for c in self.cylinders]
            positions = []
            for m in metrics_list:
                best_pos = None
                best_clearance = -math.inf
                n_tries = 24 if self.cylinders else 1
                for _ in range(n_tries):
                    pos = np.empty(3, dtype=np.float64)
                    for axis in range(3):
                        lo = float(domain.origin[axis])
                        hi = float(domain.max_corner[axis])
                        if not domain.periodic_axes[axis]:
                            pad = min(0.95 * m.equivalent_radius, 0.35 * (hi - lo))
                            lo += pad
                            hi -= pad
                        pos[axis] = float(rng.uniform(lo, hi))
                    pos = domain.wrap_point(pos)
                    if not self.cylinders:
                        best_pos = pos
                        break
                    min_c = math.inf
                    for c_poly, r_f in zip(cyl_polys, cyl_rads):
                        d_arr, _, _, _ = _point_to_polyline_closest(pos[np.newaxis, :], c_poly)
                        clr = float(d_arr[0]) - (r_f + m.equivalent_radius)
                        if clr < min_c:
                            min_c = clr
                    if min_c > best_clearance:
                        best_clearance = min_c
                        best_pos = pos
                    if min_c > 0.1 * m.equivalent_radius:
                        break
                assert best_pos is not None
                positions.append(best_pos)

        if initial_quaternions is not None:
            if len(initial_quaternions) != n_part:
                raise ValueError("initial_quaternions length must equal num_particles.")
            quaternions = [quat_normalize(q) for q in initial_quaternions]
        else:
            quaternions = [random_unit_quaternion(rng) for _ in range(n_part)]

        start_idx = len(self.particles)
        for i in range(n_part):
            self.particles.append(
                RigidNURBSParticle3D(
                    index=start_idx + i,
                    shape=part_shapes[i],
                    position=positions[i],
                    quaternion=quaternions[i],
                )
            )
        return self

    def insert_voids(
        self,
        num_voids: int,
        void_vf: Optional[float] = 0.05,
        *,
        avoid_inclusions: bool = False,
        **kwargs: Any,
    ) -> VoidInsertionResult:
        """Insert 3D closed-NURBS voids into the hybrid RVE.

        When ``avoid_inclusions=False`` (default), voids are inserted without
        inclusion repulsion and subtracted only from the matrix at mesh time
        (keeping fibers and particles intact). When ``avoid_inclusions=True``,
        voids are placed and relaxed in matrix pockets to avoid overlapping
        fibers and particles.
        """
        if self.domain is None:
            raise ValueError("Call initialize_box_rve() before insert_voids().")

        if not avoid_inclusions or (not self.cylinders and not self.particles):
            from fiber_matrix.generation.void_insertion_3d import build_solid_occupancy_fn

            if "solid_occupancy_fn" not in kwargs and (self.cylinders or self.particles):
                kwargs["solid_occupancy_fn"] = build_solid_occupancy_fn(
                    self.domain, cylinders=self.cylinders, particles=self.particles
                )
            res = insert_voids_in_domain(
                domain=self.domain,
                num_voids=num_voids,
                void_vf=void_vf,
                **kwargs,
            )
            self.voids = list(res.voids)
            return res

        # Matrix-only void insertion: place & relax voids against frozen fibers and particles
        domain = self.domain
        seed = kwargs.get("seed", None)
        rng = np.random.default_rng(seed)

        # Generate initial void shapes & positions via insert_voids_in_domain
        base_res = insert_voids_in_domain(
            domain=domain,
            num_voids=num_voids,
            void_vf=void_vf,
            **kwargs,
        )
        voids = list(base_res.voids)
        if not voids:
            self.voids = []
            return base_res

        # Rejection-seed void centers away from existing fibers and particles
        cyl_polys = [c.get_centerline_points() for c in self.cylinders]
        cyl_rads = [c.radius for c in self.cylinders]
        part_pos = [p.position for p in self.particles]
        part_rads = [p.shape.compute_shape_metrics().equivalent_radius for p in self.particles]

        for v in voids:
            r_v = v.shape.compute_shape_metrics().equivalent_radius
            best_p = v.position.copy()
            best_c = -math.inf
            for _ in range(32):
                cand = np.array(
                    [
                        float(rng.uniform(domain.origin[a], domain.max_corner[a]))
                        for a in range(3)
                    ],
                    dtype=np.float64,
                )
                cand = domain.wrap_point(cand)
                min_c = math.inf
                for cp, rf in zip(cyl_polys, cyl_rads):
                    d_arr, _, _, _ = _point_to_polyline_closest(cand[np.newaxis, :], cp)
                    min_c = min(min_c, float(d_arr[0]) - (rf + r_v))
                for pp, rp in zip(part_pos, part_rads):
                    d_pp = float(np.linalg.norm(domain.minimum_image_vector(pp, cand)))
                    min_c = min(min_c, d_pp - (rp + r_v))
                if min_c > best_c:
                    best_c = min_c
                    best_p = cand
                if min_c > 0.1 * r_v:
                    break
            v.position = best_p

        # Jointly relax voids against frozen fibers and frozen particles in a single pass
        # (single SurfaceCollisionMesh BVH build and single relaxation loop).
        min_spacing_ratio = float(kwargs.get("min_spacing_ratio", 0.04))
        iterations_max = int(kwargs.get("iterations_max", 400))
        wall_clearance_kw = kwargs.get("wall_clearance", None)
        tol_kw = kwargs.get("tol", None)
        allow_void_overlap = bool(kwargs.get("allow_void_overlap", False))

        solver = HybridPackingSolver3D(
            min_spacing_ratio=min_spacing_ratio,
            iterations_max=iterations_max,
            wall_clearance=0.0 if wall_clearance_kw is None else float(wall_clearance_kw),
            tol=tol_kw,
        )
        all_bodies: List[RigidNURBSParticle3D] = list(self.particles) + list(voids)
        frozen_indices = tuple(range(len(self.particles)))
        pack_res = solver.solve(
            self.cylinders,
            all_bodies,
            domain,
            freeze_fibers=True,
            frozen_particle_indices=frozen_indices,
            ignore_mobile_particle_pairs=allow_void_overlap,
        )

        est_vf = estimate_void_volume_fraction(voids, domain)
        nom_vf = float(sum(v.shape.compute_shape_metrics().volume for v in voids) / domain.volume)
        self.voids = voids
        return VoidInsertionResult(
            converged=bool(pack_res.converged),
            iterations=int(base_res.iterations + pack_res.iterations),
            allow_void_overlap=base_res.allow_void_overlap,
            mirror_across_symmetric=base_res.mirror_across_symmetric,
            target_void_vf=base_res.target_void_vf,
            nominal_sum_void_vf=nom_vf,
            estimated_void_vf=est_vf,
            scale_factor_applied=base_res.scale_factor_applied,
            max_void_penetration=float(
                max(pack_res.max_particle_overlap, pack_res.max_fiber_particle_overlap)
            ),
            max_boundary_violation=float(pack_res.max_boundary_violation),
            voids=voids,
        )

    def solve(
        self,
        *,
        min_spacing_ratio: float = 0.05,
        iterations_max: int = 800,
        bending_relaxation: float = 0.25,
        rigid_mobility: float = 0.35,
        samples_per_element: int = 2,
        wall_clearance: float = 0.0,
        eta_trans: float = 0.78,
        eta_rot: float = 0.40,
        theta_max: float = 0.15,
        solver_grid: Tuple[int, int] = ClosedNURBSShape.DEFAULT_SOLVER_GRID,
        tol: Optional[float] = None,
        min_gap: Optional[float] = None,
        iteration_callback: Optional[Callable[[int, float, float], None]] = None,
    ) -> HybridPackingResult3D:
        """Run joint hybrid 3D overlap relaxation on fibers and particles."""
        if self.domain is None:
            raise ValueError("Call initialize_box_rve() before solve().")
        solver = HybridPackingSolver3D(
            min_spacing_ratio=min_spacing_ratio,
            iterations_max=iterations_max,
            bending_relaxation=bending_relaxation,
            rigid_mobility=rigid_mobility,
            samples_per_element=samples_per_element,
            wall_clearance=wall_clearance,
            eta_trans=eta_trans,
            eta_rot=eta_rot,
            theta_max=theta_max,
            solver_grid=solver_grid,
            tol=tol,
            iteration_callback=iteration_callback,
        )
        res = solver.solve(
            self.cylinders,
            self.particles,
            self.domain,
            voids=self.voids,
            min_gap=min_gap,
        )
        self.last_result = res
        return res

    def verify(
        self,
        *,
        min_gap: float = 0.0,
        wall_clearance: float = 0.0,
        tol: Optional[float] = None,
    ) -> HybridVerificationReport3D:
        """Independently verify non-overlapping hybrid geometry."""
        if self.domain is None:
            raise ValueError("Call initialize_box_rve() before verify().")
        return verify_hybrid_packing_3d(
            self.cylinders,
            self.particles,
            self.domain,
            voids=self.voids,
            min_gap=min_gap,
            wall_clearance=wall_clearance,
            tol=tol,
        )

    def create_mesh(
        self,
        mesh_name: str = "HybridRVE3D",
        **kwargs: Any,
    ) -> Any:
        """Generate a conforming multi-phase 3D tetrahedral mesh via :class:`HybridMesher3D`."""
        if self.domain is None:
            raise ValueError("Call initialize_box_rve() before create_mesh().")
        from fiber_matrix.meshing.hybrid_mesher_3d import HybridMesher3D

        if "voids" not in kwargs and self.voids:
            kwargs["voids"] = self.voids
        return HybridMesher3D(mesh_name).create_mesh(
            self.cylinders, self.particles, self.domain, **kwargs
        )
