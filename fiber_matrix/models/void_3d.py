"""3D closed-NURBS void shape descriptors, rigid void cavities, and 3D prism lattice adapter.

Provides:
- :class:`VoidShapeDescriptor` and :func:`generate_nurbs_void` for watertight genus-0
  closed irregular NURBS pore geometries (spherical microvoids, elongated inter-fiber
  tubular pores, oblate inter-ply pancake voids, and general irregular cavities).
- :class:`RigidNURBSVoid3D` subclassing :class:`~fiber_matrix.models.rigid_particle_3d.RigidNURBSParticle3D`
  with exact affine scaling (for target porosity calibration) and proper ``SO(3)``
  mirror-plane reflection (for ``SYMMETRIC`` boundary mirror union).
- :class:`PrismDomain3D` adapting 2D :class:`~fiber_matrix.models.boundary.LinearBoundary`
  loops extruded along ``+z`` (rectangles, 3-axis periodic hexagons, and arbitrary
  simple polygons) to the 3D domain protocol of :class:`~fiber_matrix.models.boundary_3d.BoxDomain3D`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import List, Optional, Tuple, Union

import numpy as np

from fiber_matrix.models.boundary import BoundaryType, LinearBoundary
from fiber_matrix.models.boundary_3d import BoxDomain3D, PlanarBoundary3D
from fiber_matrix.models.nurbs import ClosedNURBSShape, NURBSSurface
from fiber_matrix.models.nurbs_generator import (
    ParticleShapeDescriptor,
    generate_nerds_nurbs_particle,
)
from fiber_matrix.models.rigid_particle_3d import (
    RigidNURBSParticle3D,
    quat_normalize,
)


def quat_from_rotation_matrix(R: np.ndarray) -> np.ndarray:
    """Convert a proper orthogonal ``(3, 3)`` rotation matrix to scalar-first ``(w, x, y, z)``."""
    mat = np.asarray(R, dtype=np.float64)
    if mat.shape != (3, 3) or not np.all(np.isfinite(mat)):
        raise ValueError(f"R must be a finite shape-(3, 3) matrix, got {mat.shape}.")

    trace = float(mat[0, 0] + mat[1, 1] + mat[2, 2])
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = float(mat[2, 1] - mat[1, 2]) / s
        y = float(mat[0, 2] - mat[2, 0]) / s
        z = float(mat[1, 0] - mat[0, 1]) / s
    elif mat[0, 0] > mat[1, 1] and mat[0, 0] > mat[2, 2]:
        s = math.sqrt(1.0 + float(mat[0, 0] - mat[1, 1] - mat[2, 2])) * 2.0
        w = float(mat[2, 1] - mat[1, 2]) / s
        x = 0.25 * s
        y = float(mat[0, 1] + mat[1, 0]) / s
        z = float(mat[0, 2] + mat[2, 0]) / s
    elif mat[1, 1] > mat[2, 2]:
        s = math.sqrt(1.0 + float(mat[1, 1] - mat[0, 0] - mat[2, 2])) * 2.0
        w = float(mat[0, 2] - mat[2, 0]) / s
        x = float(mat[0, 1] + mat[1, 0]) / s
        y = 0.25 * s
        z = float(mat[1, 2] + mat[2, 1]) / s
    else:
        s = math.sqrt(1.0 + float(mat[2, 2] - mat[0, 0] - mat[1, 1])) * 2.0
        w = float(mat[1, 0] - mat[0, 1]) / s
        x = float(mat[0, 2] + mat[2, 0]) / s
        y = float(mat[1, 2] + mat[2, 1]) / s
        z = 0.25 * s

    return quat_normalize(np.array([w, x, y, z], dtype=np.float64))


@dataclass(frozen=True)
class VoidShapeDescriptor(ParticleShapeDescriptor):
    """Shape descriptor for synthetic 3D closed-NURBS voids (pores/cavities).

    Inherits all parameters and invariants of :class:`ParticleShapeDescriptor`
    with default morphology tuned to moderately irregular triaxial composite pores,
    plus convenience constructors for common composite void morphologies.
    """

    equivalent_radius: float = 1.0
    aspect_ratios: Tuple[float, float, float] = (1.20, 1.0, 0.85)
    roughness: float = 0.18
    lobe_modes: int = 4
    lobe_amplitudes: Optional[Tuple[float, ...]] = None
    angularity: float = 0.30
    num_u: int = 10
    num_v: int = 14
    degree_u: int = 3
    degree_v: int = 3
    seed: Optional[int] = None

    @classmethod
    def spherical_pore(
        cls,
        equivalent_radius: float = 1.0,
        *,
        roughness: float = 0.06,
        angularity: float = 0.10,
        seed: Optional[int] = None,
    ) -> "VoidShapeDescriptor":
        """Create a nearly spherical entrapped-gas microvoid descriptor."""
        return cls(
            equivalent_radius=float(equivalent_radius),
            aspect_ratios=(1.0, 1.0, 1.0),
            roughness=float(roughness),
            angularity=float(angularity),
            seed=seed,
        )

    @classmethod
    def inter_fiber_tubular(
        cls,
        equivalent_radius: float = 1.0,
        *,
        elongation: float = 2.8,
        roughness: float = 0.16,
        angularity: float = 0.28,
        seed: Optional[int] = None,
    ) -> "VoidShapeDescriptor":
        """Create an elongated prolate intra-tow / inter-fiber capillary void descriptor."""
        if not math.isfinite(elongation) or elongation <= 0.0:
            raise ValueError(f"elongation must be finite and > 0, got {elongation}.")
        return cls(
            equivalent_radius=float(equivalent_radius),
            aspect_ratios=(1.0, 1.0, float(elongation)),
            roughness=float(roughness),
            angularity=float(angularity),
            seed=seed,
        )

    @classmethod
    def inter_ply_pancake(
        cls,
        equivalent_radius: float = 1.0,
        *,
        flatness: float = 0.35,
        roughness: float = 0.20,
        angularity: float = 0.32,
        seed: Optional[int] = None,
    ) -> "VoidShapeDescriptor":
        """Create an oblate inter-ply / resin-starved delamination-like void descriptor."""
        if not math.isfinite(flatness) or flatness <= 0.0:
            raise ValueError(f"flatness must be finite and > 0, got {flatness}.")
        return cls(
            equivalent_radius=float(equivalent_radius),
            aspect_ratios=(1.15, 1.0, float(flatness)),
            roughness=float(roughness),
            angularity=float(angularity),
            seed=seed,
        )


def generate_nurbs_void(
    descriptor: Union[VoidShapeDescriptor, ParticleShapeDescriptor],
) -> ClosedNURBSShape:
    """Generate a watertight, volume-calibrated closed NURBS void shape."""
    if not isinstance(descriptor, ParticleShapeDescriptor):
        raise ValueError(
            "descriptor must be a VoidShapeDescriptor or ParticleShapeDescriptor, "
            f"got {type(descriptor).__name__}."
        )
    return generate_nerds_nurbs_particle(descriptor)


def scale_closed_nurbs_shape(
    shape: ClosedNURBSShape, linear_scale: float
) -> ClosedNURBSShape:
    """Return an affinely scaled copy of ``shape`` with volume scaled by ``linear_scale**3``."""
    if not isinstance(shape, ClosedNURBSShape):
        raise ValueError(
            f"shape must be a ClosedNURBSShape, got {type(shape).__name__}."
        )
    s = float(linear_scale)
    if not math.isfinite(s) or s <= 0.0:
        raise ValueError(f"linear_scale must be finite and > 0, got {linear_scale}.")
    if abs(s - 1.0) <= 1e-15:
        return shape

    surf = shape.surface
    scaled_surf = NURBSSurface(
        control_points=surf.control_points * s,
        weights=surf.weights.copy(),
        knots_u=surf.knots_u.copy(),
        knots_v=surf.knots_v.copy(),
        degree_u=surf.degree_u,
        degree_v=surf.degree_v,
    )
    return ClosedNURBSShape(
        surface=scaled_surf,
        validate=False,
        solver_grid=shape._solver_grid,
    )


def _flip_x_closed_nurbs_shape(shape: ClosedNURBSShape) -> ClosedNURBSShape:
    """Return a local x-negated copy of ``shape`` (orientation-corrected to positive volume)."""
    surf = shape.surface
    ctrl = surf.control_points.copy()
    ctrl[:, :, 0] *= -1.0
    flipped_surf = NURBSSurface(
        control_points=ctrl,
        weights=surf.weights.copy(),
        knots_u=surf.knots_u.copy(),
        knots_v=surf.knots_v.copy(),
        degree_u=surf.degree_u,
        degree_v=surf.degree_v,
    )
    return ClosedNURBSShape(
        surface=flipped_surf,
        validate=False,
        solver_grid=shape._solver_grid,
    )


class RigidNURBSVoid3D(RigidNURBSParticle3D):
    """Rigid 3D cavity backed by an immutable watertight :class:`ClosedNURBSShape`.

    Subclasses :class:`RigidNURBSParticle3D` so all BVH collision detection,
    SO(3) quaternion updates, AABB queries, and Boehm 2-patch OCC solid builders
    operate identically on voids while preserving distinct semantic typing for
    subtractive meshing and visualization.
    """

    def scaled_copy(self, linear_scale: float) -> "RigidNURBSVoid3D":
        """Return a new :class:`RigidNURBSVoid3D` at the same pose with scaled ``shape``."""
        new_shape = scale_closed_nurbs_shape(self.shape, linear_scale)
        return RigidNURBSVoid3D(
            index=self.index,
            shape=new_shape,
            position=self.position.copy(),
            quaternion=self.quaternion.copy(),
        )

    def reflected_across_plane(
        self, boundary: PlanarBoundary3D, *, new_index: Optional[int] = None
    ) -> "RigidNURBSVoid3D":
        """Return the exact mirror-reflected :class:`RigidNURBSVoid3D` across ``boundary``.

        Decomposes the improper reflection ``H * R`` (``det = -1``) into a proper
        rotation ``R' = H * R * diag(-1, 1, 1)`` in ``SO(3)`` paired with a local
        x-reflected ``ClosedNURBSShape`` so the mirrored void retains a unit
        quaternion and strictly positive outward solid orientation.
        """
        if not isinstance(boundary, PlanarBoundary3D):
            raise ValueError(
                f"boundary must be a PlanarBoundary3D, got {type(boundary).__name__}."
            )
        n = boundary.inward_normal
        H = np.eye(3, dtype=np.float64) - 2.0 * np.outer(n, n)
        R = self.rotation_matrix()
        # Multiply rightmost column by -1: equivalent to right-multiplying by diag(-1, 1, 1)
        R_prime = H @ R
        R_prime[:, 0] *= -1.0
        quat_prime = quat_from_rotation_matrix(R_prime)
        pos_prime = boundary.reflect_point(self.position)
        flipped_shape = _flip_x_closed_nurbs_shape(self.shape)
        return RigidNURBSVoid3D(
            index=self.index if new_index is None else int(new_index),
            shape=flipped_shape,
            position=pos_prime,
            quaternion=quat_prime,
        )


def _halton_sequence(num_points: int, dims: int, skip: int = 19) -> np.ndarray:
    """Deterministic low-discrepancy Halton sequence on ``(0, 1)^dims`` (pure NumPy)."""
    primes = (2, 3, 5, 7, 11, 13)
    if dims < 1 or dims > len(primes):
        raise ValueError(f"dims must be in [1, {len(primes)}], got {dims}.")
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


class PrismDomain3D:
    """3D extruded polygonal prism domain ``Polygon2D x [z_origin, z_origin + thickness]``.

    Implements the same geometric, boundary, wrapping, and periodic-shift interface
    as :class:`BoxDomain3D` so 3D void placement, SO(3) void-void relaxation,
    porosity calibration, and verification support rectangular, 3-axis periodic
    hexagonal, and arbitrary polygonal :class:`~fiber_matrix.rve.FiberRVE` domains.
    """

    def __init__(
        self,
        boundaries_2d: Sequence[LinearBoundary],
        thickness: float,
        *,
        periodic_z: bool = False,
        z_origin: float = 0.0,
    ) -> None:
        b_list = list(boundaries_2d)
        if len(b_list) < 3:
            raise ValueError(
                f"PrismDomain3D requires at least 3 2D LinearBoundary edges, got {len(b_list)}."
            )
        if isinstance(thickness, bool) or not math.isfinite(float(thickness)) or float(thickness) <= 0.0:
            raise ValueError(f"thickness must be finite and > 0, got {thickness}.")
        lz = float(thickness)
        z0 = float(z_origin)

        # Order 2D polygon vertices into a connected counter-clockwise chain
        verts_2d, ordered_edges = self._extract_ccw_polygon(b_list)
        area_2d, centroid_2d = self._polygon_area_and_centroid(verts_2d)
        if area_2d <= 1e-18:
            raise ValueError("2D boundary polygon has zero area.")

        xy_min = np.min(verts_2d, axis=0)
        xy_max = np.max(verts_2d, axis=0)

        self.vertices_2d: np.ndarray = verts_2d
        self.boundaries_2d: List[LinearBoundary] = ordered_edges
        self.area_2d: float = area_2d
        self.thickness: float = lz
        self.periodic_z: bool = bool(periodic_z)

        self.origin: np.ndarray = np.array([xy_min[0], xy_min[1], z0], dtype=np.float64)
        self.max_corner: np.ndarray = np.array(
            [xy_max[0], xy_max[1], z0 + lz], dtype=np.float64
        )
        self.dims: np.ndarray = self.max_corner - self.origin
        self.center: np.ndarray = np.array(
            [centroid_2d[0], centroid_2d[1], z0 + 0.5 * lz], dtype=np.float64
        )
        self.volume: float = area_2d * lz

        # Build 3D PlanarBoundary3D list: lateral faces + bottom + top
        planar_faces: List[PlanarBoundary3D] = []
        edge_to_face: dict[int, PlanarBoundary3D] = {}
        for idx, b in enumerate(ordered_edges):
            n2 = b.get_move_vector()
            pf = PlanarBoundary3D(
                name=f"side_{idx}",
                point=(float(b.points[0][0]), float(b.points[0][1]), z0),
                inward_normal=(float(n2[0]), float(n2[1]), 0.0),
                btype=b.type,
                axis=None,
                side=None,
                index=idx,
            )
            planar_faces.append(pf)
            edge_to_face[id(b)] = pf

        for b in ordered_edges:
            if b.pair is not None and id(b.pair) in edge_to_face:
                f_a = edge_to_face[id(b)]
                f_b = edge_to_face[id(b.pair)]
                f_a.pair = f_b
                f_b.pair = f_a

        z_btype = BoundaryType.PERIODIC if self.periodic_z else BoundaryType.FINITE
        bottom_face = PlanarBoundary3D(
            name="bottom",
            point=(float(centroid_2d[0]), float(centroid_2d[1]), z0),
            inward_normal=(0.0, 0.0, 1.0),
            btype=z_btype,
            axis=2,
            side=-1,
            index=len(planar_faces),
        )
        top_face = PlanarBoundary3D(
            name="top",
            point=(float(centroid_2d[0]), float(centroid_2d[1]), z0 + lz),
            inward_normal=(0.0, 0.0, -1.0),
            btype=z_btype,
            axis=2,
            side=1,
            index=len(planar_faces) + 1,
        )
        bottom_face.pair = top_face
        top_face.pair = bottom_face
        planar_faces.extend((bottom_face, top_face))

        self.boundaries: List[PlanarBoundary3D] = planar_faces
        self.face_map = {f.name: f for f in planar_faces}

        has_xy_periodic = any(b.type is BoundaryType.PERIODIC for b in ordered_edges)
        self.periodic_axes: Tuple[bool, bool, bool] = (
            has_xy_periodic,
            has_xy_periodic,
            self.periodic_z,
        )

        # Precompute unique 2D periodic lattice shifts (1-hop + 2-hop combinations)
        self._xy_shifts_1hop: List[np.ndarray] = self._compute_2d_periodic_shifts(
            ordered_edges, max_hops=2
        )
        # Ear-clipping / fan triangulation of polygon for uniform & QMC interior sampling
        self._tris_2d, self._tri_areas_2d = self._triangulate_polygon(verts_2d)

    @staticmethod
    def _extract_ccw_polygon(
        boundaries: List[LinearBoundary],
    ) -> Tuple[np.ndarray, List[LinearBoundary]]:
        rem = list(boundaries)
        curr = rem.pop(0)
        chain_pts = [np.asarray(curr.points[0], dtype=np.float64)]
        curr_end = np.asarray(curr.points[1], dtype=np.float64)
        ordered = [curr]

        all_pts = np.vstack([np.asarray(b.points[0], dtype=np.float64) for b in boundaries])
        scale = max(float(np.linalg.norm(np.max(all_pts, axis=0) - np.min(all_pts, axis=0))), 1e-15)
        tol = 1e-4 * scale

        while rem:
            best_i = -1
            best_d = tol
            flip = False
            for i, b in enumerate(rem):
                p0 = np.asarray(b.points[0], dtype=np.float64)
                p1 = np.asarray(b.points[1], dtype=np.float64)
                d0 = float(np.linalg.norm(p0 - curr_end))
                d1 = float(np.linalg.norm(p1 - curr_end))
                if d0 < best_d:
                    best_d = d0
                    best_i = i
                    flip = False
                if d1 < best_d:
                    best_d = d1
                    best_i = i
                    flip = True
            if best_i == -1:
                raise ValueError("2D boundaries do not form a closed connected polygon.")
            nxt = rem.pop(best_i)
            ordered.append(nxt)
            chain_pts.append(curr_end)
            curr_end = np.asarray(
                nxt.points[0] if flip else nxt.points[1], dtype=np.float64
            )

        verts = np.asarray(chain_pts, dtype=np.float64)
        n = len(verts)
        signed_area = 0.5 * sum(
            float(verts[i, 0] * verts[(i + 1) % n, 1] - verts[(i + 1) % n, 0] * verts[i, 1])
            for i in range(n)
        )
        if signed_area < 0.0:
            verts = verts[::-1].copy()
        return verts, boundaries

    @staticmethod
    def _polygon_area_and_centroid(verts: np.ndarray) -> Tuple[float, np.ndarray]:
        x = verts[:, 0]
        y = verts[:, 1]
        x_nxt = np.roll(x, -1)
        y_nxt = np.roll(y, -1)
        cross = x * y_nxt - x_nxt * y
        signed_2a = float(np.sum(cross))
        if abs(signed_2a) <= 1e-30:
            return 0.0, np.mean(verts, axis=0)
        cx = float(np.sum((x + x_nxt) * cross)) / (3.0 * signed_2a)
        cy = float(np.sum((y + y_nxt) * cross)) / (3.0 * signed_2a)
        return 0.5 * abs(signed_2a), np.array([cx, cy], dtype=np.float64)

    @staticmethod
    def _triangulate_polygon(verts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Ear-clipping triangulation of a simple CCW 2D polygon (pure NumPy)."""
        n = len(verts)
        idx_list = list(range(n))
        tris: List[Tuple[int, int, int]] = []

        def _cross2(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
            return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))

        def _pt_in_tri(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> bool:
            c1 = _cross2(a, b, p)
            c2 = _cross2(b, c, p)
            c3 = _cross2(c, a, p)
            return c1 >= -1e-14 and c2 >= -1e-14 and c3 >= -1e-14

        guard = 0
        while len(idx_list) > 3 and guard < n * n + 10:
            guard += 1
            ear_found = False
            m = len(idx_list)
            for k in range(m):
                i_prev = idx_list[(k - 1) % m]
                i_curr = idx_list[k]
                i_next = idx_list[(k + 1) % m]
                a, b, c = verts[i_prev], verts[i_curr], verts[i_next]
                if _cross2(a, b, c) <= 1e-15:
                    continue
                if any(
                    _pt_in_tri(verts[j], a, b, c)
                    for j in idx_list
                    if j not in (i_prev, i_curr, i_next)
                ):
                    continue
                tris.append((i_prev, i_curr, i_next))
                idx_list.pop(k)
                ear_found = True
                break
            if not ear_found:
                # Fallback fan if collinear vertices prevented strict ear test
                for k in range(1, len(idx_list) - 1):
                    tris.append((idx_list[0], idx_list[k], idx_list[k + 1]))
                idx_list = []
                break

        if len(idx_list) == 3:
            tris.append((idx_list[0], idx_list[1], idx_list[2]))

        tri_arr = np.asarray(tris, dtype=np.int64)
        a = verts[tri_arr[:, 0]]
        b = verts[tri_arr[:, 1]]
        c = verts[tri_arr[:, 2]]
        areas = 0.5 * np.abs(
            (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1])
            - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
        )
        return tri_arr, areas

    @staticmethod
    def _compute_2d_periodic_shifts(
        boundaries: List[LinearBoundary], max_hops: int = 2
    ) -> List[np.ndarray]:
        base_vecs: List[np.ndarray] = []
        for b in boundaries:
            if b.type is BoundaryType.PERIODIC and b.pair is not None:
                pv = b.get_periodic_vector()
                if pv is not None:
                    base_vecs.append(np.asarray(pv, dtype=np.float64))

        if not base_vecs:
            return []

        ref_len = max(float(np.linalg.norm(v)) for v in base_vecs)
        dedup_tol = max(1e-7 * ref_len, 1e-15)

        unique: List[np.ndarray] = []

        def _try_add(cand: np.ndarray) -> None:
            if float(np.linalg.norm(cand)) <= dedup_tol:
                return
            if any(float(np.linalg.norm(cand - u)) <= dedup_tol for u in unique):
                return
            unique.append(cand)

        for v in base_vecs:
            _try_add(v)
            _try_add(-v)

        for _ in range(max_hops - 1):
            snapshot = list(unique)
            for s in snapshot:
                for v in base_vecs:
                    # Keep within 1.85 * max_base_vec so hexagonal 3-axis shifts stay compact
                    cand = s + v
                    if float(np.linalg.norm(cand)) <= 1.85 * ref_len:
                        _try_add(cand)

        return unique

    def is_inside_2d(self, xy_points: np.ndarray) -> np.ndarray:
        """Vectorized 2D ray-casting + boundary tolerance containment for ``(N, 2)`` points."""
        pts = np.asarray(xy_points, dtype=np.float64)
        n_pts = len(pts)
        if n_pts == 0:
            return np.empty((0,), dtype=bool)

        x = pts[:, 0]
        y = pts[:, 1]
        inside = np.zeros(n_pts, dtype=bool)
        verts = self.vertices_2d
        nv = len(verts)
        tol = max(1e-12 * float(np.linalg.norm(self.dims[:2])), 1e-15)

        for i in range(nv):
            x0, y0 = float(verts[i, 0]), float(verts[i, 1])
            x1, y1 = float(verts[(i + 1) % nv, 0]), float(verts[(i + 1) % nv, 1])
            # On-segment check
            dx, dy = x1 - x0, y1 - y0
            seg_len2 = dx * dx + dy * dy
            if seg_len2 > 0.0:
                t = np.clip(((x - x0) * dx + (y - y0) * dy) / seg_len2, 0.0, 1.0)
                dist2 = (x - (x0 + t * dx)) ** 2 + (y - (y0 + t * dy)) ** 2
                on_edge = dist2 <= tol * tol
            else:
                on_edge = np.zeros(n_pts, dtype=bool)

            cross_y = (y0 > y) != (y1 > y)
            if np.any(cross_y):
                dy_safe = y1 - y0 if abs(y1 - y0) > 1e-300 else 1.0
                x_int = x0 + (y - y0) * (x1 - x0) / dy_safe
                inside ^= cross_y & (x < x_int)
            inside |= on_edge

        return inside

    def is_inside(
        self, points: Union[Sequence[float], np.ndarray], tol: float = 1e-12
    ) -> Union[bool, np.ndarray]:
        """Return True where 3D point(s) lie inside ``Polygon2D x [z_min, z_max]``."""
        arr = np.asarray(points, dtype=np.float64)
        is_single = arr.ndim == 1
        pts = arr[np.newaxis, :] if is_single else arr
        z_ok = (pts[:, 2] >= float(self.origin[2]) - tol) & (
            pts[:, 2] <= float(self.max_corner[2]) + tol
        )
        xy_ok = self.is_inside_2d(pts[:, :2])
        res = xy_ok & z_ok
        return bool(res[0]) if is_single else res

    def _wrap_single_point(self, pt: np.ndarray) -> np.ndarray:
        out = np.asarray(pt, dtype=np.float64).copy()
        # Wrap z along periodic thickness
        if self.periodic_z:
            z0 = float(self.origin[2])
            lz = self.thickness
            z_max = float(self.max_corner[2])
            if not (z0 <= out[2] < z_max):
                rel = float(np.mod(out[2] - z0, lz))
                val = z0 + rel
                if val >= z_max or val < z0:
                    val = z0
                out[2] = val

        # Wrap xy across periodic 2D LinearBoundary pairs
        if any(b.type is BoundaryType.PERIODIC for b in self.boundaries_2d):
            tol = max(1e-12 * float(np.linalg.norm(self.dims[:2])), 1e-15)
            for _ in range(8):
                moved = False
                for b in self.boundaries_2d:
                    if b.type is not BoundaryType.PERIODIC or b.pair is None:
                        continue
                    sd = b.get_signed_distance(out[:2])
                    # Tie-break exact boundary points consistently toward lower-index edge
                    is_upper_tie = (
                        abs(sd) <= tol
                        and hasattr(b, "index")
                        and hasattr(b.pair, "index")
                        and b.index > b.pair.index
                    )
                    if sd < -tol or is_upper_tie:
                        pv = b.get_periodic_vector()
                        if pv is not None:
                            out[:2] += pv
                            moved = True
                            break
                if not moved:
                    break
        return out

    def wrap_point(self, point: Union[Sequence[float], np.ndarray]) -> np.ndarray:
        """Wrap 3D point(s) into the fundamental prism cell across periodic boundaries."""
        arr = np.asarray(point, dtype=np.float64)
        if arr.ndim == 1:
            return self._wrap_single_point(arr)
        return np.vstack([self._wrap_single_point(p) for p in arr])

    def get_periodic_shifts(
        self,
        include_zero: bool = False,
        max_image: Union[int, Sequence[int]] = 1,
    ) -> List[np.ndarray]:
        """Return 3D periodic lattice shift vectors for the prism."""
        m_int = int(max_image) if isinstance(max_image, (int, np.integer)) else int(max(max_image))
        if m_int == 0:
            return [np.zeros(3, dtype=np.float64)] if include_zero else []

        xy_list = [np.zeros(2, dtype=np.float64)] + list(self._xy_shifts_1hop)
        z_mults = (-1, 0, 1) if self.periodic_z else (0,)

        shifts: List[np.ndarray] = []
        for s_xy in xy_list:
            for sz in z_mults:
                is_zero = float(np.linalg.norm(s_xy)) <= 1e-15 and sz == 0
                if is_zero and not include_zero:
                    continue
                shifts.append(
                    np.array([s_xy[0], s_xy[1], sz * self.thickness], dtype=np.float64)
                )
        return shifts

    def get_relevant_periodic_shifts(
        self,
        aabb_min: Union[Sequence[float], np.ndarray],
        aabb_max: Union[Sequence[float], np.ndarray],
        margin: float = 0.0,
        include_zero: bool = False,
        max_image: Optional[Union[int, Sequence[int]]] = 1,
    ) -> List[np.ndarray]:
        """Return periodic shifts whose shifted AABB overlaps the prism's expanded AABB."""
        amin = np.asarray(aabb_min, dtype=np.float64)
        amax = np.asarray(aabb_max, dtype=np.float64)
        box_min = self.origin - float(margin)
        box_max = self.max_corner + float(margin)
        m_img = 1 if max_image is None else max_image
        out: List[np.ndarray] = []
        for shift in self.get_periodic_shifts(include_zero=include_zero, max_image=m_img):
            if np.all(amax + shift >= box_min) and np.all(amin + shift <= box_max):
                out.append(shift)
        return out

    def minimum_image_vector(
        self,
        p1: Union[Sequence[float], np.ndarray],
        p2: Union[Sequence[float], np.ndarray],
    ) -> np.ndarray:
        """Return minimum-image displacement ``p2 - p1`` modulo periodic prism shifts."""
        a1 = np.asarray(p1, dtype=np.float64)
        a2 = np.asarray(p2, dtype=np.float64)
        raw = a2 - a1
        shifts = self.get_periodic_shifts(include_zero=True)
        if len(shifts) <= 1:
            return raw
        s_arr = np.asarray(shifts, dtype=np.float64)
        if raw.ndim == 1:
            cands = raw[np.newaxis, :] + s_arr
            d2 = np.einsum("ij,ij->i", cands, cands)
            return cands[int(np.argmin(d2))].copy()
        cands = raw[:, np.newaxis, :] + s_arr[np.newaxis, :, :]
        d2 = np.einsum("nsi,nsi->ns", cands, cands)
        best = np.argmin(d2, axis=1)
        return cands[np.arange(len(raw)), best, :].copy()

    def sample_random_points(
        self,
        num_points: int,
        rng: np.random.Generator,
        *,
        pad: float = 0.0,
    ) -> np.ndarray:
        """Sample ``num_points`` uniformly inside the 3D prism (with optional wall padding)."""
        n = int(num_points)
        if n <= 0:
            return np.empty((0, 3), dtype=np.float64)

        probs = self._tri_areas_2d / float(np.sum(self._tri_areas_2d))
        tri_choices = rng.choice(len(self._tris_2d), size=n, p=probs)
        r1 = rng.random(n)
        r2 = rng.random(n)
        sr1 = np.sqrt(r1)

        t_verts = self.vertices_2d[self._tris_2d[tri_choices]]  # (n, 3, 2)
        xy = (
            (1.0 - sr1)[:, np.newaxis] * t_verts[:, 0, :]
            + (sr1 * (1.0 - r2))[:, np.newaxis] * t_verts[:, 1, :]
            + (sr1 * r2)[:, np.newaxis] * t_verts[:, 2, :]
        )

        z_lo = float(self.origin[2])
        z_hi = float(self.max_corner[2])
        if not self.periodic_z and pad > 0.0:
            eff_pad = min(float(pad), 0.35 * self.thickness)
            z_lo += eff_pad
            z_hi -= eff_pad
        z = rng.uniform(z_lo, z_hi, size=n)

        pts = np.column_stack((xy, z))
        if pad > 0.0:
            for i in range(n):
                for b in self.boundaries_2d:
                    if b.type is BoundaryType.PERIODIC:
                        continue
                    sd = b.get_signed_distance(pts[i, :2])
                    if sd < pad:
                        pts[i, :2] += (pad - sd) * b.get_move_vector()
        return pts

    def sample_qmc_points(self, num_points: int) -> np.ndarray:
        """Generate ``num_points`` deterministic low-discrepancy points uniformly in the prism."""
        n = int(num_points)
        if n <= 0:
            return np.empty((0, 3), dtype=np.float64)

        # Stratified allocation across triangles proportional to area + Halton barycentrics
        u = _halton_sequence(n, 3)
        cum_probs = np.cumsum(self._tri_areas_2d) / float(np.sum(self._tri_areas_2d))
        cum_probs[-1] = 1.0
        tri_idx = np.searchsorted(cum_probs, u[:, 0], side="right")
        tri_idx = np.clip(tri_idx, 0, len(self._tris_2d) - 1)

        sr1 = np.sqrt(u[:, 1])
        r2 = u[:, 2]
        t_verts = self.vertices_2d[self._tris_2d[tri_idx]]
        xy = (
            (1.0 - sr1)[:, np.newaxis] * t_verts[:, 0, :]
            + (sr1 * (1.0 - r2))[:, np.newaxis] * t_verts[:, 1, :]
            + (sr1 * r2)[:, np.newaxis] * t_verts[:, 2, :]
        )
        # Separate prime (base 7) for z so z is uncorrelated with triangle/xy coordinates
        u_z = _halton_sequence(n, 4)[:, 3]
        z = float(self.origin[2]) + u_z * self.thickness
        return np.column_stack((xy, z))


Domain3DLike = Union[BoxDomain3D, PrismDomain3D]


def sample_domain_qmc_points(domain: Domain3DLike, num_points: int) -> np.ndarray:
    """Return ``num_points`` deterministic low-discrepancy points inside ``domain``."""
    if isinstance(domain, PrismDomain3D):
        return domain.sample_qmc_points(num_points)
    if isinstance(domain, BoxDomain3D):
        u = _halton_sequence(int(num_points), 3)
        return domain.origin[np.newaxis, :] + u * domain.dims[np.newaxis, :]
    raise ValueError(
        f"domain must be a BoxDomain3D or PrismDomain3D, got {type(domain).__name__}."
    )
