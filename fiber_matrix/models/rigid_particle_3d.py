"""Strictly rigid 3D NURBS particle representation and SO(3) quaternion utilities.

All quaternions follow the scalar-first ``(w, x, y, z)`` convention. Particle
shapes are held as immutable ``ClosedNURBSShape`` references and undergo only
exact rigid-body translations and proper orthogonal SO(3) rotations.
"""

from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Optional, Tuple, Union

import numpy as np

from fiber_matrix.models.nurbs import ClosedNURBSShape


def quat_normalize(q: Union[Sequence[float], np.ndarray]) -> np.ndarray:
    """Normalize a ``(w, x, y, z)`` quaternion to unit length."""
    arr = np.asarray(q, dtype=np.float64)
    if arr.shape != (4,) or not np.all(np.isfinite(arr)):
        raise ValueError(f"Quaternion must be a finite shape-(4,) array, got {arr.shape}.")
    norm = float(np.linalg.norm(arr))
    if norm <= 0.0:
        raise ValueError("Cannot normalize zero quaternion.")
    return arr / norm


def quat_multiply(
    q1: Union[Sequence[float], np.ndarray], q2: Union[Sequence[float], np.ndarray]
) -> np.ndarray:
    """Hamilton product ``q1 * q2`` in ``(w, x, y, z)`` convention."""
    a = np.asarray(q1, dtype=np.float64)
    b = np.asarray(q2, dtype=np.float64)
    w1, x1, y1, z1 = float(a[0]), float(a[1]), float(a[2]), float(a[3])
    w2, x2, y2, z2 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def quat_from_axis_angle(
    axis: Union[Sequence[float], np.ndarray], angle: float
) -> np.ndarray:
    """Build a unit quaternion rotating by ``angle`` radians about ``axis``."""
    ax = np.asarray(axis, dtype=np.float64)
    if ax.shape != (3,) or not np.all(np.isfinite(ax)):
        raise ValueError(f"axis must be a finite shape-(3,) vector, got {ax.shape}.")
    ang = float(angle)
    if not math.isfinite(ang):
        raise ValueError(f"angle must be finite, got {angle}.")
    ax_norm = float(np.linalg.norm(ax))
    if ax_norm <= 1e-15 or abs(ang) <= 1e-15:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    u = ax / ax_norm
    half = 0.5 * ang
    s = math.sin(half)
    return np.array([math.cos(half), u[0] * s, u[1] * s, u[2] * s], dtype=np.float64)


def quat_to_rotation_matrix(q: Union[Sequence[float], np.ndarray]) -> np.ndarray:
    """Convert a ``(w, x, y, z)`` quaternion to a proper orthogonal ``(3, 3)`` matrix."""
    qn = quat_normalize(q)
    w, x, y, z = float(qn[0]), float(qn[1]), float(qn[2]), float(qn[3])

    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z

    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )


def random_unit_quaternion(rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Sample a uniformly distributed unit quaternion on ``SO(3)`` (Shoemake method)."""
    gen = rng if rng is not None else np.random.default_rng()
    u1, u2, u3 = gen.random(3)
    s1 = math.sqrt(1.0 - u1)
    s2 = math.sqrt(u1)
    t1 = 2.0 * math.pi * u2
    t2 = 2.0 * math.pi * u3
    return quat_normalize(
        np.array(
            [
                s2 * math.cos(t2),
                s1 * math.sin(t1),
                s1 * math.cos(t1),
                s2 * math.sin(t2),
            ],
            dtype=np.float64,
        )
    )


class RigidNURBSParticle3D:
    """Strictly rigid 3D particle backed by an immutable ``ClosedNURBSShape``.

    All geometric motion is strictly constrained to 3D translation (``position``)
    and proper 3D rotation (unit ``quaternion``). The underlying ``shape`` and
    its NURBS control net are never modified.
    """

    def __init__(
        self,
        index: int,
        shape: ClosedNURBSShape,
        position: Union[Sequence[float], np.ndarray],
        quaternion: Optional[Union[Sequence[float], np.ndarray]] = None,
    ) -> None:
        if not isinstance(shape, ClosedNURBSShape):
            raise ValueError(
                f"shape must be a ClosedNURBSShape, got {type(shape).__name__}."
            )
        pos = np.asarray(position, dtype=np.float64).copy()
        if pos.shape != (3,) or not np.all(np.isfinite(pos)):
            raise ValueError(f"position must be a finite shape-(3,) vector, got {pos.shape}.")

        if quaternion is None:
            quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        else:
            quat = quat_normalize(quaternion)

        self.index: int = int(index)
        self.shape: ClosedNURBSShape = shape
        self.position: np.ndarray = pos
        self.quaternion: np.ndarray = quat

        # Precompute flat control points for fast conservative AABB evaluation
        self._local_ctrl_flat: np.ndarray = shape.surface.control_points.reshape(-1, 3)

    def rotation_matrix(self) -> np.ndarray:
        """Return the ``(3, 3)`` proper orthogonal rotation matrix ``R``."""
        return quat_to_rotation_matrix(self.quaternion)

    def transform_points(
        self,
        local_pts: Union[Sequence[float], np.ndarray],
        shift: Optional[Union[Sequence[float], np.ndarray]] = None,
    ) -> np.ndarray:
        """Transform local point(s) ``(3,)`` or ``(N, 3)`` into world coordinates."""
        pts = np.asarray(local_pts, dtype=np.float64)
        R = self.rotation_matrix()
        offset = self.position if shift is None else (self.position + np.asarray(shift, dtype=np.float64))
        if pts.ndim == 1:
            return R @ pts + offset
        return pts @ R.T + offset[np.newaxis, :]

    def inverse_transform_points(
        self,
        world_pts: Union[Sequence[float], np.ndarray],
        shift: Optional[Union[Sequence[float], np.ndarray]] = None,
    ) -> np.ndarray:
        """Transform world point(s) ``(3,)`` or ``(N, 3)`` back into local coordinates."""
        pts = np.asarray(world_pts, dtype=np.float64)
        R = self.rotation_matrix()
        offset = self.position if shift is None else (self.position + np.asarray(shift, dtype=np.float64))
        if pts.ndim == 1:
            return R.T @ (pts - offset)
        return (pts - offset[np.newaxis, :]) @ R

    def translate(self, delta: Union[Sequence[float], np.ndarray]) -> None:
        """Translate particle center by ``delta``."""
        d = np.asarray(delta, dtype=np.float64)
        if d.shape != (3,) or not np.all(np.isfinite(d)):
            raise ValueError(f"delta must be a finite shape-(3,) vector, got {d.shape}.")
        self.position = self.position + d

    def rotate_by_angular_step(
        self, omega_vec: Union[Sequence[float], np.ndarray]
    ) -> None:
        """Apply exact SO(3) exponential-map incremental rotation ``exp([omega]_x)``."""
        w = np.asarray(omega_vec, dtype=np.float64)
        if w.shape != (3,) or not np.all(np.isfinite(w)):
            raise ValueError(f"omega_vec must be a finite shape-(3,) vector, got {w.shape}.")
        angle = float(np.linalg.norm(w))
        if angle <= 1e-15:
            return
        dq = quat_from_axis_angle(w / angle, angle)
        self.quaternion = quat_normalize(quat_multiply(dq, self.quaternion))

    def get_world_aabb(
        self, shift: Optional[Union[Sequence[float], np.ndarray]] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return exact conservative world AABB from transformed NURBS control points.

        Guaranteed to enclose the entire exact NURBS surface by the convex hull
        property of non-negative B-spline basis functions with positive weights.
        """
        world_ctrl = self.transform_points(self._local_ctrl_flat, shift=shift)
        return np.min(world_ctrl, axis=0), np.max(world_ctrl, axis=0)

    def get_world_surface_vertices(
        self,
        shift: Optional[Union[Sequence[float], np.ndarray]] = None,
        num_u: int = ClosedNURBSShape.DEFAULT_SOLVER_GRID[0],
        num_v: int = ClosedNURBSShape.DEFAULT_SOLVER_GRID[1],
    ) -> np.ndarray:
        """Return world-space surface mesh vertices for this particle."""
        local_verts, _, _ = self.shape.tessellate(num_u=num_u, num_v=num_v)
        return self.transform_points(local_verts, shift=shift)

    def get_world_surface_normals(
        self,
        num_u: int = ClosedNURBSShape.DEFAULT_SOLVER_GRID[0],
        num_v: int = ClosedNURBSShape.DEFAULT_SOLVER_GRID[1],
    ) -> np.ndarray:
        """Return world-space outward unit vertex normals for this particle."""
        _, _, local_normals = self.shape.tessellate(num_u=num_u, num_v=num_v)
        R = self.rotation_matrix()
        return local_normals @ R.T

    def effective_inertia_scalar(self) -> float:
        """Return equivalent-sphere rotational inertia scalar ``(2/5) * V * R_eq^2``."""
        m = self.shape.compute_shape_metrics()
        return float(0.4 * m.volume * (m.equivalent_radius**2))
