"""2D microstructural defect data models: irregular pores, interfacial debond arcs,
and pre-existing matrix microcracks.

Provides:
- :class:`Pore2D` — closed irregular 2D void/pore backed by :class:`CrossSection2D`.
- :class:`DebondArc2D` — prescribed interfacial debond arc ``(theta0, delta_theta)``
  on a target circular fiber.
- :class:`MatrixMicrocrack2D` — pre-existing open 1D crack polyline embedded inside
  the 2D matrix phase.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Sequence, Tuple, Union

import numpy as np

from fiber_matrix.models.cross_section import (
    CrossSection2D,
    _segments_properly_intersect,
)


def _wrap_angle_2pi(angle: float) -> float:
    """Wrap an angle in radians into ``[0, 2*pi)``."""
    return float(angle % (2.0 * math.pi))


class Pore2D:
    """An irregular closed 2D pore / void inside a 2D RVE.

    Reuses :class:`CrossSection2D` (Fourier / periodic cubic B-spline / polygonal
    closed contour) positioned at ``center`` with orientation ``angle``.

    Parameters
    ----------
    index : int
        Non-negative integer identifier for this pore.
    center : Sequence[float] or np.ndarray
        2D centroid coordinate ``(x, y)`` of the pore.
    angle : float
        In-plane rotation angle in radians.
    contour : CrossSection2D
        Non-hollow closed 2D contour representing the pore cavity.
    """

    def __init__(
        self,
        index: int,
        center: Union[Sequence[float], np.ndarray],
        angle: float,
        contour: CrossSection2D,
    ) -> None:
        if (
            isinstance(index, bool)
            or not isinstance(index, (int, np.integer))
            or int(index) < 0
        ):
            raise ValueError(f"index must be an integer >= 0, got {index!r}.")
        if not isinstance(contour, CrossSection2D):
            raise ValueError(
                f"contour must be a CrossSection2D instance, got {type(contour).__name__}."
            )
        if contour.is_hollow:
            raise ValueError("Pore2D contour must be a solid (non-hollow) closed loop.")
        if contour.area <= 0.0:
            raise ValueError("Pore2D contour must have strictly positive area.")

        c = np.asarray(center, dtype=np.float64).copy()
        if c.shape != (2,) or not np.all(np.isfinite(c)):
            raise ValueError("center must be a finite 2D coordinate of shape (2,).")
        ang = float(angle)
        if not math.isfinite(ang):
            raise ValueError(f"angle must be finite, got {angle!r}.")

        self.index: int = int(index)
        self.center: np.ndarray = c
        self.angle: float = ang
        self.contour: CrossSection2D = contour
        self._local_poly_cache: dict[int, np.ndarray] = {}

    @property
    def area(self) -> float:
        """Exact area of the 2D pore cavity."""
        return float(self.contour.area)

    @property
    def bounding_radius(self) -> float:
        """Bounding radius of the pore contour about its center."""
        return float(self.contour.bounding_radius)

    def _get_local_polygon(self, n_pts: int) -> np.ndarray:
        poly = self._local_poly_cache.get(n_pts)
        if poly is None:
            poly = self.contour.sample_polygon(n_pts)
            self._local_poly_cache[n_pts] = poly
        return poly

    def _transform(
        self,
        local_pts: np.ndarray,
        shift: Optional[Union[Sequence[float], np.ndarray]] = None,
    ) -> np.ndarray:
        c = math.cos(self.angle)
        s = math.sin(self.angle)
        rot = np.array([[c, -s], [s, c]], dtype=np.float64)
        world = local_pts @ rot.T + self.center[np.newaxis, :]
        if shift is not None:
            world = world + np.asarray(shift, dtype=np.float64)[np.newaxis, :]
        return world

    def world_polygon(
        self,
        n_pts: int = 64,
        shift: Optional[Union[Sequence[float], np.ndarray]] = None,
    ) -> np.ndarray:
        """Return CCW world-space ``(K, 2)`` sampled boundary polygon."""
        return self._transform(self._get_local_polygon(n_pts), shift=shift)

    def world_control_points(
        self, shift: Optional[Union[Sequence[float], np.ndarray]] = None
    ) -> np.ndarray:
        """Return world-space OCC B-spline control points (or polygon vertices)."""
        local = (
            self.contour.outer_vertices
            if (self.contour.is_polygonal and self.contour.outer_vertices is not None)
            else self.contour.outer_control_points
        )
        return self._transform(local, shift=shift)

    def world_aabb(
        self,
        shift: Optional[Union[Sequence[float], np.ndarray]] = None,
        n_pts: int = 64,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return world-space 2D AABB ``(aabb_min, aabb_max)``."""
        poly = self.world_polygon(n_pts=n_pts, shift=shift)
        return poly.min(axis=0), poly.max(axis=0)

    def translate(self, dx: Union[Sequence[float], np.ndarray]) -> None:
        """Translate pore center by 2D vector ``dx``."""
        d = np.asarray(dx, dtype=np.float64)
        if d.shape != (2,) or not np.all(np.isfinite(d)):
            raise ValueError("dx must be a finite 2D vector of shape (2,).")
        self.center = self.center + d

    def rotate(self, dtheta: float) -> None:
        """Rotate pore in ``SO(2)`` by ``dtheta`` radians."""
        self.angle = (self.angle + float(dtheta)) % (2.0 * math.pi)

    def scaled(self, scale: float) -> "Pore2D":
        """Return a new :class:`Pore2D` with contour scaled uniformly by ``scale``."""
        return Pore2D(
            index=self.index,
            center=self.center.copy(),
            angle=self.angle,
            contour=self.contour.scaled(float(scale)),
        )


@dataclass(frozen=True)
class DebondArc2D:
    """Prescribed interfacial debond arc on a target circular fiber.

    Angles use standard polar coordinates ``atan2(y - y_c, x - x_c)`` around the
    target fiber center, spanning counter-clockwise from ``theta0`` to
    ``theta0 + delta_theta``.

    Parameters
    ----------
    fiber_index : int
        Index of the target :class:`PeriodicPrimaryFiber` in ``rve.fibers``.
    theta0 : float
        Start angle in radians.
    delta_theta : float
        Counter-clockwise angular span in radians, strictly in ``(0, 2*pi)``.
    emit_cohesive : bool, optional
        If ``False`` (default), nodes along the arc are split into unconnected
        crack faces (tagged ``"Debond_Fiber"`` and ``"Debond_Matrix"``). If
        ``True``, zero-thickness ``quad4`` cohesive elements are emitted along
        the arc instead.
    """

    fiber_index: int
    theta0: float
    delta_theta: float
    emit_cohesive: bool = False

    def __post_init__(self) -> None:
        if (
            isinstance(self.fiber_index, bool)
            or not isinstance(self.fiber_index, (int, np.integer))
            or int(self.fiber_index) < 0
        ):
            raise ValueError(
                f"fiber_index must be an integer >= 0, got {self.fiber_index!r}."
            )
        t0 = float(self.theta0)
        dt = float(self.delta_theta)
        if not math.isfinite(t0):
            raise ValueError(f"theta0 must be finite, got {self.theta0!r}.")
        if not math.isfinite(dt) or not (0.0 < dt < 2.0 * math.pi):
            raise ValueError(
                f"delta_theta must be finite and strictly in (0, 2*pi), got {self.delta_theta!r}."
            )
        object.__setattr__(self, "fiber_index", int(self.fiber_index))
        object.__setattr__(self, "theta0", t0)
        object.__setattr__(self, "delta_theta", dt)
        object.__setattr__(self, "emit_cohesive", bool(self.emit_cohesive))

    @property
    def theta1(self) -> float:
        """End angle ``theta0 + delta_theta`` in radians."""
        return self.theta0 + self.delta_theta

    @property
    def split_angles_mod_2pi(self) -> Tuple[float, float]:
        """Endpoint angles wrapped to ``[0, 2*pi)``."""
        return (_wrap_angle_2pi(self.theta0), _wrap_angle_2pi(self.theta1))

    def contains_angle(self, theta: float, tol: float = 0.0) -> bool:
        """Return True if polar angle ``theta`` lies inside ``[theta0, theta0 + delta_theta] (mod 2*pi)``."""
        rel = (float(theta) - self.theta0) % (2.0 * math.pi)
        if tol <= 0.0:
            return 0.0 <= rel <= self.delta_theta
        return (-tol <= rel <= self.delta_theta + tol) or (
            rel >= 2.0 * math.pi - tol
        )


class MatrixMicrocrack2D:
    """A pre-existing 1D open microcrack polyline embedded inside the 2D matrix.

    Parameters
    ----------
    index : int
        Non-negative integer identifier.
    points : Sequence[Sequence[float]] or np.ndarray
        Ordered polyline vertices of shape ``(K, 2)`` with ``K >= 2``.
    emit_cohesive : bool, optional
        If ``False`` (default), interior crack nodes are split into unconnected
        coincident pairs tagged ``"Microcrack_Pos"`` / ``"Microcrack_Neg"`` while
        crack-tip endpoints remain tied. If ``True``, zero-thickness ``quad4``
        cohesive elements are emitted along the crack segments.
    """

    def __init__(
        self,
        index: int,
        points: Union[Sequence[Sequence[float]], np.ndarray],
        emit_cohesive: bool = False,
    ) -> None:
        if (
            isinstance(index, bool)
            or not isinstance(index, (int, np.integer))
            or int(index) < 0
        ):
            raise ValueError(f"index must be an integer >= 0, got {index!r}.")
        pts = np.asarray(points, dtype=np.float64).copy()
        if pts.ndim != 2 or pts.shape[1] != 2 or pts.shape[0] < 2:
            raise ValueError(
                f"points must have shape (K, 2) with K >= 2, got {pts.shape}."
            )
        if not np.all(np.isfinite(pts)):
            raise ValueError("MatrixMicrocrack2D points must contain only finite coordinates.")

        seg_lens = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        if np.any(seg_lens <= 1e-15):
            raise ValueError(
                "MatrixMicrocrack2D polyline contains zero-length or duplicate consecutive segments."
            )

        # Reject closed loops (tips must be distinct) and self-intersections
        if float(np.linalg.norm(pts[-1] - pts[0])) <= 1e-12 * float(np.sum(seg_lens)):
            raise ValueError(
                "MatrixMicrocrack2D must be an open polyline with distinct crack-tip endpoints."
            )
        n_seg = pts.shape[0] - 1
        for i in range(n_seg):
            for j in range(i + 2, n_seg):
                if _segments_properly_intersect(
                    pts[i], pts[i + 1], pts[j], pts[j + 1], tol=1e-11
                ):
                    raise ValueError(
                        "MatrixMicrocrack2D polyline must not self-intersect."
                    )

        self.index: int = int(index)
        self.points: np.ndarray = pts
        self.emit_cohesive: bool = bool(emit_cohesive)

    @classmethod
    def from_center_length_angle(
        cls,
        index: int,
        center: Union[Sequence[float], np.ndarray],
        length: float,
        angle: float,
        *,
        emit_cohesive: bool = False,
    ) -> "MatrixMicrocrack2D":
        """Construct a straight 2-point microcrack from center, total length, and angle (rad)."""
        c = np.asarray(center, dtype=np.float64)
        if c.shape != (2,) or not np.all(np.isfinite(c)):
            raise ValueError("center must be a finite 2D coordinate of shape (2,).")
        L = float(length)
        if not math.isfinite(L) or L <= 0.0:
            raise ValueError(f"length must be finite and > 0, got {length!r}.")
        ang = float(angle)
        if not math.isfinite(ang):
            raise ValueError(f"angle must be finite, got {angle!r}.")
        half = 0.5 * L * np.array([math.cos(ang), math.sin(ang)], dtype=np.float64)
        pts = np.vstack([c - half, c + half])
        return cls(index=index, points=pts, emit_cohesive=emit_cohesive)

    @property
    def length(self) -> float:
        """Total polyline arc length of the microcrack."""
        return float(np.sum(np.linalg.norm(np.diff(self.points, axis=0), axis=1)))

    @property
    def endpoints(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return ``(start_tip, end_tip)`` crack-tip coordinates."""
        return (self.points[0].copy(), self.points[-1].copy())

    def segments(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return ``(starts, ends)`` arrays of shape ``(K-1, 2)``."""
        return (self.points[:-1].copy(), self.points[1:].copy())

    def reference_normal(self) -> np.ndarray:
        """Return unit 2D normal perpendicular to the overall crack chord."""
        chord = self.points[-1] - self.points[0]
        norm = float(np.linalg.norm(chord))
        if norm <= 0.0:
            return np.array([0.0, 1.0], dtype=np.float64)
        t = chord / norm
        return np.array([-t[1], t[0]], dtype=np.float64)
