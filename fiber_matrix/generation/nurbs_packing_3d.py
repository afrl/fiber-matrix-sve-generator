"""3D rigid closed NURBS particle packing solver and RVE facade.

Resolves particle-particle (including periodic and self-periodic images) and
particle-boundary (FINITE and SYMMETRIC) overlaps via strictly rigid-body
translations and scale-invariant dimensionless SO(3) quaternion rotations.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from fiber_matrix.generation.nurbs_collision import (
    ContactPoint,
    SurfaceCollisionMesh,
    _transform_aabbs_arvo,
    detect_boundary_contacts,
    detect_particle_contact,
)
from fiber_matrix.models.boundary import BoundaryType
from fiber_matrix.models.boundary_3d import BoxDomain3D
from fiber_matrix.models.coating import CoatingSpec, offset_closed_nurbs_shape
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


@dataclass
class NURBSPackingResult:
    """Summary and final state of a 3D rigid NURBS particle packing run."""

    converged: bool
    iterations: int
    max_penetration: float
    max_boundary_violation: float
    volume_fraction: float
    total_translation: float
    total_rotation_rad: float
    particles: List[RigidNURBSParticle3D]


def _aggregate_contacts(
    contacts: Sequence[ContactPoint],
    body_pos: np.ndarray,
    sign: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Aggregate a contact manifold into a resolution-invariant net impulse and torque.

    Weights each contact point proportionally to its penetration depth so that
    dense meshes do not amplify step sizes while deepest contacts dominate both
    separation direction and rotational torque.

    Returns ``(net_disp_vec, net_torque_vec, max_pen)`` where ``net_disp_vec``
    has units ``[L]`` and ``net_torque_vec`` has units ``[L^2]``.
    """
    n = len(contacts)
    if n == 0:
        return np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.float64), 0.0

    pens = np.fromiter((cp.penetration for cp in contacts), dtype=np.float64, count=n)
    pos_mask = pens > 0.0
    if not np.any(pos_mask):
        return np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.float64), 0.0

    pts = np.array([cp.world_point for cp in contacts], dtype=np.float64)
    nrms = np.array([cp.normal_on_a for cp in contacts], dtype=np.float64)
    if not np.all(pos_mask):
        pens = pens[pos_mask]
        pts = pts[pos_mask]
        nrms = nrms[pos_mask]

    max_pen = float(np.max(pens))
    sum_w = float(np.sum(pens))
    forces = (sign * pens)[:, np.newaxis] * nrms
    arms = pts - body_pos[np.newaxis, :]

    # Vectorized cross product without moveaxis overhead
    torques = np.empty_like(forces)
    torques[:, 0] = arms[:, 1] * forces[:, 2] - arms[:, 2] * forces[:, 1]
    torques[:, 1] = arms[:, 2] * forces[:, 0] - arms[:, 0] * forces[:, 2]
    torques[:, 2] = arms[:, 0] * forces[:, 1] - arms[:, 1] * forces[:, 0]

    inv_w = 1.0 / sum_w
    disp_vec = (pens @ forces) * inv_w
    torque_vec = (pens @ torques) * inv_w
    return disp_vec, torque_vec, max_pen


class RigidNURBSPackingSolver3D:
    """Deterministic two-stage rigid-body overlap relaxation solver for closed NURBS particles.

    - **Stage 0 (Sphere pre-separation)**: quickly separates deeply overlapping
      initial centers (``dist < 0.75 * (r_min_a + r_min_b)``) across periodic
      images and walls so narrow-phase NURBS contact resolution starts free of
      coincident-center deadlocks.
    - **Stage 1 (Exact NURBS translation + quaternion rotation)**: resolves all
      pairwise, self-periodic, and FINITE/SYMMETRIC wall contacts using
      dimensionally consistent, scale-invariant updates, requiring 2 consecutive
      clean passes to declare convergence.
    """

    def __init__(
        self,
        min_spacing_ratio: float = 0.04,
        iterations_max: int = 600,
        wall_clearance: float = 0.0,
        eta_trans: float = 0.78,
        eta_rot: float = 0.40,
        theta_max: float = 0.15,
        solver_grid: Tuple[int, int] = ClosedNURBSShape.DEFAULT_SOLVER_GRID,
        tol: Optional[float] = None,
        *,
        enforce_finite_walls: bool = True,
        enforce_symmetric_walls: bool = True,
    ) -> None:
        if min_spacing_ratio < 0.0:
            raise ValueError(f"min_spacing_ratio must be >= 0, got {min_spacing_ratio}.")
        if iterations_max < 1:
            raise ValueError(f"iterations_max must be >= 1, got {iterations_max}.")
        if wall_clearance < 0.0:
            raise ValueError(f"wall_clearance must be >= 0, got {wall_clearance}.")

        self.min_spacing_ratio: float = float(min_spacing_ratio)
        self.iterations_max: int = int(iterations_max)
        self.wall_clearance: float = float(wall_clearance)
        self.eta_trans: float = float(eta_trans)
        self.eta_rot: float = float(eta_rot)
        self.theta_max: float = float(theta_max)
        self.solver_grid: Tuple[int, int] = (int(solver_grid[0]), int(solver_grid[1]))
        self.tol: Optional[float] = None if tol is None else float(tol)
        self.enforce_finite_walls: bool = bool(enforce_finite_walls)
        self.enforce_symmetric_walls: bool = bool(enforce_symmetric_walls)

    def solve(
        self,
        particles: List[RigidNURBSParticle3D],
        domain: BoxDomain3D,
        min_gap: Optional[float] = None,
        iteration_callback: Optional[Callable[[int, float, float], None]] = None,
    ) -> NURBSPackingResult:
        """Run deterministic rigid-body packing until 2 consecutive clean passes or max iterations."""
        n_p = len(particles)
        if n_p == 0:
            return NURBSPackingResult(
                converged=True,
                iterations=0,
                max_penetration=0.0,
                max_boundary_violation=0.0,
                volume_fraction=0.0,
                total_translation=0.0,
                total_rotation_rad=0.0,
                particles=[],
            )

        # Build (and reuse by shape identity) local BVH collision meshes
        mesh_cache: Dict[int, SurfaceCollisionMesh] = {}
        meshes: List[SurfaceCollisionMesh] = []
        for p in particles:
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

        eq_radii = np.array([m.equivalent_radius for m in meshes], dtype=np.float64)
        volumes = np.array([m.volume for m in meshes], dtype=np.float64)
        r_mins = np.array([m.radius_min for m in meshes], dtype=np.float64)
        ctrl_radii = np.array([m.control_bounding_radius for m in meshes], dtype=np.float64)
        local_centroids = np.array([m.centroid for m in meshes], dtype=np.float64)
        # Parallel-axis squared radius of gyration around local pivot (equals 0.4*R_eq^2 when centered)
        rg2_arr = 0.4 * (eq_radii**2) + np.sum(local_centroids**2, axis=1)
        chordals = np.array([m.chordal_error_bound for m in meshes], dtype=np.float64)

        avg_r_eq = float(np.mean(eq_radii))
        gap = (
            float(min_gap)
            if min_gap is not None
            else (2.0 * avg_r_eq * self.min_spacing_ratio)
        )
        tol = self.tol if self.tol is not None else (1e-4 * avg_r_eq)

        shifts_all = domain.get_periodic_shifts(include_zero=True)
        shifts_nonzero = domain.get_periodic_shifts(include_zero=False)
        shifts_all_arr = np.asarray(shifts_all, dtype=np.float64)
        shifts_nz_arr = (
            np.asarray(shifts_nonzero, dtype=np.float64)
            if shifts_nonzero
            else np.empty((0, 3), dtype=np.float64)
        )

        total_translation = 0.0
        total_rotation_rad = 0.0

        # Ensure initial positions are wrapped along periodic axes
        for p in particles:
            p.position = domain.wrap_point(p.position)

        # ------------------------------------------------------------------
        # Stage 0: Fast sphere pre-separation for deeply overlapping centers
        # ------------------------------------------------------------------
        for _ in range(40):
            stage0_disp = np.zeros((n_p, 3), dtype=np.float64)
            any_deep = False
            stage0_centroids = np.array(
                [
                    particles[i].position + particles[i].rotation_matrix() @ local_centroids[i]
                    for i in range(n_p)
                ],
                dtype=np.float64,
            )

            for i in range(n_p):
                cent_i = stage0_centroids[i]
                for j in range(i + 1, n_p):
                    thresh = 0.75 * (r_mins[i] + r_mins[j])
                    cent_j = stage0_centroids[j]
                    # Use minimum image vector for O(1) periodic check
                    delta = domain.minimum_image_vector(cent_j, cent_i)
                    dist = float(np.linalg.norm(delta))
                    if dist < thresh:
                        any_deep = True
                        overlap = thresh - dist
                        if dist > 1e-12 * avg_r_eq:
                            n_vec = delta / dist
                        else:
                            ax = (i + 3 * j) % 3
                            n_vec = np.zeros(3, dtype=np.float64)
                            n_vec[ax] = 1.0
                        w_i = volumes[j] / (volumes[i] + volumes[j])
                        w_j = 1.0 - w_i
                        stage0_disp[i] += 0.55 * w_i * overlap * n_vec
                        stage0_disp[j] -= 0.55 * w_j * overlap * n_vec

            # Push centers inside FINITE / SYMMETRIC walls if deeply protruding
            for i in range(n_p):
                cent_i = stage0_centroids[i]
                for face in domain.boundaries:
                    if face.type is BoundaryType.PERIODIC:
                        continue
                    if face.type is BoundaryType.FINITE and not self.enforce_finite_walls:
                        d = float(face.get_signed_distance(cent_i))
                        if d < 0.0:
                            any_deep = True
                            stage0_disp[i] += 0.65 * (-d) * face.inward_normal
                        continue
                    if face.type is BoundaryType.SYMMETRIC and not self.enforce_symmetric_walls:
                        d = float(face.get_signed_distance(cent_i))
                        if d < 0.0:
                            any_deep = True
                            stage0_disp[i] += 0.65 * (-d) * face.inward_normal
                        continue
                    target = (
                        (self.wall_clearance if face.type is BoundaryType.FINITE else 0.5 * gap)
                        + 0.75 * r_mins[i]
                    )
                    d = float(face.get_signed_distance(cent_i))
                    if d < target:
                        any_deep = True
                        stage0_disp[i] += 0.65 * (target - d) * face.inward_normal

            if not any_deep:
                break

            for i, p in enumerate(particles):
                dp = stage0_disp[i]
                dp_len = float(np.linalg.norm(dp))
                max_step = 0.4 * eq_radii[i]
                if dp_len > max_step:
                    dp = dp * (max_step / dp_len)
                    dp_len = max_step
                if dp_len > 0.0:
                    p.translate(dp)
                    p.position = domain.wrap_point(p.position)
                    if not self.enforce_finite_walls or not self.enforce_symmetric_walls:
                        for face in domain.boundaries:
                            if face.type is BoundaryType.FINITE and not self.enforce_finite_walls:
                                sd = float(face.get_signed_distance(p.position))
                                if sd < 0.0:
                                    p.position = p.position + (-sd) * face.inward_normal
                            elif face.type is BoundaryType.SYMMETRIC and not self.enforce_symmetric_walls:
                                sd = float(face.get_signed_distance(p.position))
                                if sd < 0.0:
                                    p.position = p.position + (-sd) * face.inward_normal
                    total_translation += dp_len

        # ------------------------------------------------------------------
        # Stage 1: Exact NURBS translation + dimensionless SO(3) rotation
        # ------------------------------------------------------------------
        clean_passes = 0
        converged = False
        iterations_done = 0
        last_max_pen = 0.0
        last_max_wall = 0.0

        best_err = float("inf")
        stagnation_steps = 0
        escape_rng = np.random.default_rng(1729 + 31 * n_p)

        for it in range(1, self.iterations_max + 1):
            iterations_done = it
            trans_accum = np.zeros((n_p, 3), dtype=np.float64)
            omega_accum = np.zeros((n_p, 3), dtype=np.float64)
            contact_counts = np.zeros(n_p, dtype=np.int64)
            in_contact = np.zeros(n_p, dtype=bool)

            max_pen = 0.0
            max_wall = 0.0

            # Precompute rotation matrices, world centroids, and tight world AABBs once per iteration
            rot_mats: List[np.ndarray] = []
            world_centroids = np.empty((n_p, 3), dtype=np.float64)
            aabb_min = np.empty((n_p, 3), dtype=np.float64)
            aabb_max = np.empty((n_p, 3), dtype=np.float64)
            for i, (p, m) in enumerate(zip(particles, meshes)):
                R = p.rotation_matrix()
                rot_mats.append(R)
                world_centroids[i] = p.position + R @ local_centroids[i]
                bmin, bmax = _transform_aabbs_arvo(
                    m.local_aabb_min[np.newaxis, :],
                    m.local_aabb_max[np.newaxis, :],
                    R,
                    p.position,
                )
                aabb_min[i] = bmin[0]
                aabb_max[i] = bmax[0]

            # 1a. Pairwise particle-particle contacts across all periodic shifts
            for i in range(n_p):
                p_i = particles[i]
                m_i = meshes[i]
                R_i = rot_mats[i]
                pos_i = p_i.position
                cent_i = world_centroids[i]
                amin_i = aabb_min[i]
                amax_i = aabb_max[i]
                rg2_i = float(rg2_arr[i])

                for j in range(i + 1, n_p):
                    p_j = particles[j]
                    m_j = meshes[j]
                    R_j = rot_mats[j]
                    target_ij = gap + chordals[i] + chordals[j]
                    max_reach_sq = (ctrl_radii[i] + ctrl_radii[j] + target_ij) ** 2
                    bmin_base = aabb_min[j]
                    bmax_base = aabb_max[j]
                    rg2_j = float(rg2_arr[j])

                    # Vectorized exact conservative sphere + AABB filter across all periodic shifts
                    d_centers = (p_j.position[np.newaxis, :] + shifts_all_arr) - pos_i[np.newaxis, :]
                    d2_centers = (
                        d_centers[:, 0] * d_centers[:, 0]
                        + d_centers[:, 1] * d_centers[:, 1]
                        + d_centers[:, 2] * d_centers[:, 2]
                    )
                    s_cand = np.flatnonzero(d2_centers <= max_reach_sq)
                    if len(s_cand) == 0:
                        continue

                    for s_idx in s_cand:
                        shift = shifts_all[int(s_idx)]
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
                            p_i, m_i, p_j, m_j, min_gap=gap, shift_b=shift, R_a=R_i, R_b=R_j
                        )
                        if not manifold.has_contact:
                            continue

                        if manifold.max_penetration > max_pen:
                            max_pen = manifold.max_penetration

                        w_i = volumes[j] / (volumes[i] + volumes[j])
                        w_j = 1.0 - w_i

                        pos_j_img = p_j.position + shift
                        cent_j_img = world_centroids[j] + shift
                        disp_i, tau_i, _ = _aggregate_contacts(
                            manifold.contact_points, p_i.position, sign=1.0
                        )
                        disp_j, tau_j, _ = _aggregate_contacts(
                            manifold.contact_points, pos_j_img, sign=-1.0
                        )

                        # Guard against opposing contact normal cancellation
                        disp_norm = float(np.linalg.norm(disp_i))
                        if disp_norm < 0.25 * manifold.max_penetration:
                            c_vec = cent_i - cent_j_img
                            c_len = float(np.linalg.norm(c_vec))
                            if c_len > 1e-12 * avg_r_eq:
                                fallback_dir = c_vec / c_len
                            else:
                                fallback_dir = np.zeros(3, dtype=np.float64)
                                fallback_dir[(i + 3 * j) % 3] = 1.0
                            disp_i = disp_i + 0.5 * manifold.max_penetration * fallback_dir
                            disp_j = -disp_i

                        trans_accum[i] += self.eta_trans * w_i * disp_i
                        trans_accum[j] += self.eta_trans * w_j * disp_j

                        # Dimensionless rotational update (radians): scale-invariant across all R_eq
                        omega_accum[i] += (self.eta_rot * w_i / rg2_i) * tau_i
                        omega_accum[j] += (self.eta_rot * w_j / rg2_j) * tau_j

                        contact_counts[i] += 1
                        contact_counts[j] += 1
                        in_contact[i] = True
                        in_contact[j] = True

            # 1b. Self-periodic contacts (i == j across non-zero periodic shifts)
            if len(shifts_nz_arr) > 0:
                nz_len_sq = (
                    shifts_nz_arr[:, 0] * shifts_nz_arr[:, 0]
                    + shifts_nz_arr[:, 1] * shifts_nz_arr[:, 1]
                    + shifts_nz_arr[:, 2] * shifts_nz_arr[:, 2]
                )
                for i in range(n_p):
                    p_i = particles[i]
                    m_i = meshes[i]
                    R_i = rot_mats[i]
                    amin_i = aabb_min[i]
                    amax_i = aabb_max[i]
                    target_ii = gap + 2.0 * chordals[i]
                    max_reach_sq = (2.0 * ctrl_radii[i] + target_ii) ** 2
                    rg2_i = float(rg2_arr[i])

                    s_cand = np.flatnonzero(nz_len_sq <= max_reach_sq)
                    if len(s_cand) == 0:
                        continue

                    for s_idx in s_cand:
                        shift = shifts_nonzero[int(s_idx)]
                        if (
                            amax_i[0] + target_ii < amin_i[0] + shift[0]
                            or amax_i[0] + shift[0] + target_ii < amin_i[0]
                            or amax_i[1] + target_ii < amin_i[1] + shift[1]
                            or amax_i[1] + shift[1] + target_ii < amin_i[1]
                            or amax_i[2] + target_ii < amin_i[2] + shift[2]
                            or amax_i[2] + shift[2] + target_ii < amin_i[2]
                        ):
                            continue

                        manifold = detect_particle_contact(
                            p_i, m_i, p_i, m_i, min_gap=gap, shift_b=shift, R_a=R_i, R_b=R_i
                        )
                        if not manifold.has_contact:
                            continue

                        if manifold.max_penetration > max_pen:
                            max_pen = manifold.max_penetration

                        # Only rotation can separate a particle from its own periodic image
                        _, tau_i, _ = _aggregate_contacts(
                            manifold.contact_points, p_i.position, sign=1.0
                        )
                        if float(np.linalg.norm(tau_i)) < 1e-12 * (eq_radii[i] ** 2):
                            # Canonicalize s_dir so +shift and -shift produce constructive torque
                            shift_len = float(np.linalg.norm(shift))
                            s_dir = shift / max(shift_len, 1e-300)
                            for comp in s_dir:
                                if abs(float(comp)) > 1e-12:
                                    if comp < 0.0:
                                        s_dir = -s_dir
                                    break
                            ref = (
                                np.array([1.0, 0.0, 0.0])
                                if abs(s_dir[0]) < 0.8
                                else np.array([0.0, 1.0, 0.0])
                            )
                            tau_i = (manifold.max_penetration * eq_radii[i]) * np.cross(s_dir, ref)

                        omega_accum[i] += (self.eta_rot / rg2_i) * tau_i
                        contact_counts[i] += 1
                        in_contact[i] = True

            # 1c. Boundary wall contacts (FINITE and SYMMETRIC faces)
            for i in range(n_p):
                p_i = particles[i]
                m_i = meshes[i]
                rg2_i = float(rg2_arr[i])

                wall_contacts = detect_boundary_contacts(
                    p_i,
                    m_i,
                    domain,
                    min_gap=gap,
                    wall_clearance=self.wall_clearance,
                    enforce_finite_walls=self.enforce_finite_walls,
                    enforce_symmetric_walls=self.enforce_symmetric_walls,
                )
                if not wall_contacts:
                    continue

                # Group wall contacts by face normal so opposite walls don't dilute each other
                face_groups: Dict[Tuple[float, float, float], List[ContactPoint]] = {}
                for cp in wall_contacts:
                    key = (
                        round(float(cp.normal_on_a[0]), 3),
                        round(float(cp.normal_on_a[1]), 3),
                        round(float(cp.normal_on_a[2]), 3),
                    )
                    face_groups.setdefault(key, []).append(cp)

                for grp in face_groups.values():
                    disp_w, tau_w, w_pen = _aggregate_contacts(grp, p_i.position, sign=1.0)
                    if w_pen > max_wall:
                        max_wall = w_pen
                    trans_accum[i] += self.eta_trans * disp_w
                    omega_accum[i] += (self.eta_rot / rg2_i) * tau_w
                    contact_counts[i] += 1
                    in_contact[i] = True

            last_max_pen = max_pen
            last_max_wall = max_wall

            if iteration_callback is not None:
                iteration_callback(it, max_pen, max_wall)

            # Convergence check: require 2 consecutive clean passes
            if max_pen <= tol and max_wall <= tol:
                clean_passes += 1
                if clean_passes >= 2:
                    converged = True
                    break
                continue
            clean_passes = 0

            # Stagnation monitor for deterministic escape perturbation
            curr_err = max(max_pen, max_wall)
            if curr_err < 0.985 * best_err:
                best_err = curr_err
                stagnation_steps = 0
            else:
                stagnation_steps += 1

            apply_escape = stagnation_steps >= 25
            if apply_escape:
                stagnation_steps = 0
                best_err = curr_err

            # Apply rigid-body translations and SO(3) quaternion updates
            for i, p in enumerate(particles):
                cnt = int(contact_counts[i])
                if cnt == 0:
                    continue

                damp = 1.0 / max(1.0, 0.70 * float(cnt))
                dp = trans_accum[i] * damp
                d_omega = omega_accum[i] * damp

                if apply_escape and in_contact[i]:
                    rand_t = escape_rng.normal(0.0, 1.0, size=3)
                    rand_t_len = float(np.linalg.norm(rand_t))
                    if rand_t_len > 1e-12:
                        dp = dp + (0.03 * eq_radii[i] / rand_t_len) * rand_t
                    rand_w = escape_rng.normal(0.0, 1.0, size=3)
                    rand_w_len = float(np.linalg.norm(rand_w))
                    if rand_w_len > 1e-12:
                        d_omega = d_omega + (0.06 / rand_w_len) * rand_w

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
                    if not self.enforce_finite_walls or not self.enforce_symmetric_walls:
                        for face in domain.boundaries:
                            if face.type is BoundaryType.FINITE and not self.enforce_finite_walls:
                                sd = float(face.get_signed_distance(p.position))
                                if sd < 0.0:
                                    p.position = p.position + (-sd) * face.inward_normal
                            elif face.type is BoundaryType.SYMMETRIC and not self.enforce_symmetric_walls:
                                sd = float(face.get_signed_distance(p.position))
                                if sd < 0.0:
                                    p.position = p.position + (-sd) * face.inward_normal
                    total_translation += dp_len

                if w_len > 0.0:
                    p.rotate_by_angular_step(d_omega)
                    total_rotation_rad += w_len

        total_volume = float(np.sum(volumes))
        vf_actual = total_volume / domain.volume

        return NURBSPackingResult(
            converged=converged,
            iterations=iterations_done,
            max_penetration=float(last_max_pen),
            max_boundary_violation=float(last_max_wall),
            volume_fraction=float(vf_actual),
            total_translation=float(total_translation),
            total_rotation_rad=float(total_rotation_rad),
            particles=list(particles),
        )


class RigidNURBSPackingRVE3D:
    """High-level 3D RVE facade for generating and packing rigid closed NURBS particles."""

    def __init__(self) -> None:
        self.domain: Optional[BoxDomain3D] = None
        self.particles: List[RigidNURBSParticle3D] = []
        self.voids: List[Any] = []
        self.coating: Optional[CoatingSpec] = None

    def set_coating(self, coating: Optional[CoatingSpec]) -> None:
        """Attach or clear a :class:`CoatingSpec` on this particle RVE."""
        if coating is not None and not isinstance(coating, CoatingSpec):
            raise ValueError(
                f"coating must be a CoatingSpec instance or None, got {type(coating).__name__}."
            )
        self.coating = coating

    def initialize_box_rve(
        self,
        num_particles: int,
        vf: float = 0.25,
        equivalent_radius: float = 1.0,
        box_dims: Optional[Sequence[float]] = None,
        aspect_ratios: Sequence[float] = (1.0, 1.0, 1.0),
        boundary_type: Union[
            BoundaryType,
            Sequence[BoundaryType],
            Mapping[str, BoundaryType],
        ] = BoundaryType.PERIODIC,
        shape_descriptors: Optional[Sequence[ParticleShapeDescriptor]] = None,
        shapes: Optional[Sequence[ClosedNURBSShape]] = None,
        roughness: float = 0.22,
        angularity: float = 0.45,
        initial_positions: Optional[Sequence[Union[Sequence[float], np.ndarray]]] = None,
        initial_quaternions: Optional[Sequence[Union[Sequence[float], np.ndarray]]] = None,
        seed: Optional[int] = None,
        *,
        coating: Optional[CoatingSpec] = None,
    ) -> None:
        """Initialize a 3D box RVE populated with distinct irregular closed NURBS particles."""
        if isinstance(num_particles, bool) or num_particles < 1:
            raise ValueError(f"num_particles must be >= 1, got {num_particles}.")
        if coating is not None and not isinstance(coating, CoatingSpec):
            raise ValueError(
                f"coating must be a CoatingSpec instance or None, got {type(coating).__name__}."
            )

        if seed is not None:
            rng = np.random.default_rng(int(seed))
        else:
            rng = np.random.default_rng(int(np.random.randint(0, 2**31 - 1)))

        # 1. Obtain or generate closed NURBS shapes
        particle_shapes: List[ClosedNURBSShape] = []
        if shapes is not None:
            if len(shapes) != num_particles:
                raise ValueError(
                    f"shapes length ({len(shapes)}) must equal num_particles ({num_particles})."
                )
            particle_shapes = list(shapes)
        elif shape_descriptors is not None:
            if len(shape_descriptors) != num_particles:
                raise ValueError(
                    f"shape_descriptors length ({len(shape_descriptors)}) must equal "
                    f"num_particles ({num_particles})."
                )
            particle_shapes = [
                generate_nerds_nurbs_particle(desc) for desc in shape_descriptors
            ]
        else:
            for i in range(num_particles):
                # Deterministic, guaranteed-distinct sub-seed per particle
                sub_seed = int(rng.integers(0, 2**24)) * 1024 + i + 1
                desc = ParticleShapeDescriptor(
                    equivalent_radius=float(equivalent_radius),
                    roughness=float(roughness),
                    angularity=float(angularity),
                    seed=sub_seed,
                )
                particle_shapes.append(generate_nerds_nurbs_particle(desc))

        # 2. Construct BoxDomain3D from actual exact NURBS volumes (or explicit box_dims)
        metrics_list = [s.compute_shape_metrics() for s in particle_shapes]
        total_particle_vol = float(sum(m.volume for m in metrics_list))

        if box_dims is None:
            if not math.isfinite(vf) or vf <= 0.0 or vf >= 1.0:
                raise ValueError(f"vf must be in (0, 1), got {vf}.")
            ar = np.asarray(aspect_ratios, dtype=np.float64)
            if ar.shape != (3,) or not np.all(np.isfinite(ar)) or not np.all(ar > 0.0):
                raise ValueError(
                    f"aspect_ratios must be 3 strictly positive finite numbers, got {aspect_ratios}."
                )
            target_box_vol = total_particle_vol / float(vf)
            scale = (target_box_vol / float(np.prod(ar))) ** (1.0 / 3.0)
            dims = ar * scale
        else:
            dims = np.asarray(box_dims, dtype=np.float64)

        self.domain = BoxDomain3D(dims=dims, boundary_type=boundary_type)

        # 3. Assign initial poses (deterministic random or user-supplied)
        if initial_positions is not None:
            if len(initial_positions) != num_particles:
                raise ValueError(
                    f"initial_positions length ({len(initial_positions)}) must equal "
                    f"num_particles ({num_particles})."
                )
            positions = [
                self.domain.wrap_point(np.asarray(pos, dtype=np.float64))
                for pos in initial_positions
            ]
        else:
            positions = []
            for m in metrics_list:
                pos = np.empty(3, dtype=np.float64)
                for axis in range(3):
                    lo = float(self.domain.origin[axis])
                    hi = float(self.domain.max_corner[axis])
                    if not self.domain.periodic_axes[axis]:
                        pad = min(0.85 * m.equivalent_radius, 0.35 * (hi - lo))
                        lo += pad
                        hi -= pad
                    pos[axis] = float(rng.uniform(lo, hi))
                positions.append(self.domain.wrap_point(pos))

        if initial_quaternions is not None:
            if len(initial_quaternions) != num_particles:
                raise ValueError(
                    f"initial_quaternions length ({len(initial_quaternions)}) must equal "
                    f"num_particles ({num_particles})."
                )
            quaternions = [quat_normalize(q) for q in initial_quaternions]
        else:
            quaternions = [random_unit_quaternion(rng) for _ in range(num_particles)]

        self.particles = [
            RigidNURBSParticle3D(
                index=i,
                shape=particle_shapes[i],
                position=positions[i],
                quaternion=quaternions[i],
            )
            for i in range(num_particles)
        ]
        self.voids = []
        self.coating = coating

    def solve(
        self,
        min_spacing_ratio: float = 0.04,
        iterations_max: int = 600,
        wall_clearance: float = 0.0,
        eta_trans: float = 0.78,
        eta_rot: float = 0.40,
        theta_max: float = 0.15,
        solver_grid: Tuple[int, int] = ClosedNURBSShape.DEFAULT_SOLVER_GRID,
        tol: Optional[float] = None,
        iteration_callback: Optional[Callable[[int, float, float], None]] = None,
        *,
        coating: Optional[CoatingSpec] = None,
    ) -> NURBSPackingResult:
        """Solve the initialized 3D rigid NURBS packing problem."""
        if self.domain is None or len(self.particles) == 0:
            raise ValueError("RVE must be initialized via initialize_box_rve() before solve().")
        if coating is not None and not isinstance(coating, CoatingSpec):
            raise ValueError(
                f"coating must be a CoatingSpec instance or None, got {type(coating).__name__}."
            )
        eff_coating = coating if coating is not None else self.coating

        solver = RigidNURBSPackingSolver3D(
            min_spacing_ratio=min_spacing_ratio,
            iterations_max=iterations_max,
            wall_clearance=wall_clearance,
            eta_trans=eta_trans,
            eta_rot=eta_rot,
            theta_max=theta_max,
            solver_grid=solver_grid,
            tol=tol,
        )

        if eff_coating is not None and not eff_coating.allow_coating_merge:
            # Enforce strict non-overlap on the outermost normal-offset coating shells
            coated_particles = [
                RigidNURBSParticle3D(
                    index=p.index,
                    shape=offset_closed_nurbs_shape(p.shape, eff_coating.total_thickness),
                    position=p.position.copy(),
                    quaternion=p.quaternion.copy(),
                )
                for p in self.particles
            ]
            coated_res = solver.solve(
                coated_particles,
                self.domain,
                iteration_callback=iteration_callback,
            )
            for p_core, p_coat in zip(self.particles, coated_particles):
                p_core.position = p_coat.position.copy()
                p_core.quaternion = p_coat.quaternion.copy()

            core_vol = float(
                sum(p.shape.compute_shape_metrics().volume for p in self.particles)
            )
            return NURBSPackingResult(
                converged=coated_res.converged,
                iterations=coated_res.iterations,
                max_penetration=coated_res.max_penetration,
                max_boundary_violation=coated_res.max_boundary_violation,
                volume_fraction=core_vol / self.domain.volume,
                total_translation=coated_res.total_translation,
                total_rotation_rad=coated_res.total_rotation_rad,
                particles=list(self.particles),
            )

        return solver.solve(
            self.particles,
            self.domain,
            iteration_callback=iteration_callback,
        )

    def solid_occupancy_fn(self) -> Any:
        """Return a vectorized predicate for points inside this RVE's particles (and coatings)."""
        if self.domain is None:
            raise ValueError("Call initialize_box_rve() before solid_occupancy_fn().")
        from fiber_matrix.generation.void_insertion_3d import build_solid_occupancy_fn

        return build_solid_occupancy_fn(
            self.domain, particles=self.particles, coating=self.coating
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

        if "solid_occupancy_fn" not in kwargs and self.particles:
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
        mesh_name: str = "RigidNURBSRVE3D",
        **kwargs: Any,
    ) -> "Mesh3DResult":
        """Generate a conforming 3D volume mesh for the initialized NURBS particle RVE."""
        if self.domain is None:
            raise ValueError("Call initialize_box_rve() before create_mesh().")
        from fiber_matrix.meshing.gmsh_mesher_3d_packing import RigidNURBSMesher3D

        if "voids" not in kwargs and self.voids:
            kwargs["voids"] = self.voids
        if "coating" not in kwargs and self.coating is not None:
            kwargs["coating"] = self.coating
        return RigidNURBSMesher3D(mesh_name).create_mesh(
            self.particles, self.domain, **kwargs
        )

    def draw(self, **kwargs: Any) -> Tuple[Any, Any]:
        """Draw the 3D rigid NURBS particle microstructure."""
        if self.domain is None:
            raise ValueError("Call initialize_box_rve() before draw().")
        from fiber_matrix.visualization.plotting_3d import draw_nurbs_particles_3d

        if "voids" not in kwargs and self.voids:
            kwargs["voids"] = self.voids
        return draw_nurbs_particles_3d(self.particles, self.domain, **kwargs)

    def animate(
        self,
        output_path: Union[str, Path],
        *,
        solve_kwargs: Optional[Dict[str, Any]] = None,
        **gif_kwargs: Any,
    ) -> Tuple[NURBSPackingResult, Path]:
        """Solve the RVE while recording and exporting a 3D relaxation GIF."""
        if self.domain is None:
            raise ValueError("Call initialize_box_rve() before animate().")
        from fiber_matrix.visualization.animation_3d import animate_nurbs_packing_3d

        return animate_nurbs_packing_3d(
            self, output_path, solve_kwargs=solve_kwargs, **gif_kwargs
        )

    def create_viewer(
        self,
        *,
        show: bool = False,
        block: bool = True,
        **kwargs: Any,
    ) -> "InteractiveViewer3D":
        """Create an interactive 3D viewer for the initialized NURBS particle RVE."""
        if self.domain is None:
            raise ValueError("Call initialize_box_rve() before create_viewer().")
        from fiber_matrix.visualization.viewer_3d import create_nurbs_viewer_3d

        if "voids" not in kwargs and self.voids:
            kwargs["voids"] = self.voids
        return create_nurbs_viewer_3d(
            self.particles, self.domain, show=show, block=block, **kwargs
        )
