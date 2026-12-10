"""3D planar boundary and axis-aligned box domain definitions.

Extends the 2D boundary conventions in ``fiber_matrix.models.boundary`` to 3D
axis-aligned representative volume elements (RVEs) using pure Python and NumPy.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

from fiber_matrix.models.boundary import BoundaryType


def _as_vec3(value: Union[Sequence[float], np.ndarray], name: str) -> np.ndarray:
    """Validate and convert a 3D vector to a finite float64 ndarray of shape (3,)."""
    try:
        arr = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a 3-element sequence of finite numbers.") from exc
    if arr.ndim != 1 or arr.shape != (3,):
        raise ValueError(f"{name} must have shape (3,), got {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values.")
    return arr.copy()


def _as_points_or_vec3(
    value: Union[Sequence[float], np.ndarray], name: str
) -> Tuple[np.ndarray, bool]:
    """Validate a single (3,) vector or batch (N, 3) array.

    Returns
    -------
    Tuple[np.ndarray, bool]
        ``(array, is_single)`` where ``is_single`` is True for shape ``(3,)``
        and False for shape ``(N, 3)``.
    """
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim == 1:
        if arr.shape != (3,):
            raise ValueError(f"{name} must have shape (3,) or (N, 3), got {arr.shape}.")
        return arr, True
    if arr.ndim == 2:
        if arr.shape[1] != 3:
            raise ValueError(f"{name} must have shape (3,) or (N, 3), got {arr.shape}.")
        return arr, False
    raise ValueError(f"{name} must have shape (3,) or (N, 3), got {arr.shape}.")


class PlanarBoundary3D:
    """An oriented 3D planar face of an RVE domain.

    Parameters
    ----------
    name : str
        Human-readable face identifier (e.g., ``"left"``, ``"right"``,
        ``"front"``, ``"back"``, ``"bottom"``, ``"top"``).
    point : Sequence[float] or np.ndarray
        A 3D point lying on the plane.
    inward_normal : Sequence[float] or np.ndarray
        Vector pointing into the domain interior; normalized to unit length.
    btype : BoundaryType
        Boundary condition type (``FINITE``, ``SYMMETRIC``, or ``PERIODIC``).
    axis : Optional[int], optional
        Axis index ``0``, ``1``, or ``2`` for axis-aligned faces, else ``None``.
    side : Optional[int], optional
        ``-1`` for min faces (left/front/bottom) or ``+1`` for max faces
        (right/back/top), else ``None``.
    index : int, optional
        Canonical index of this boundary within a domain.
    """

    def __init__(
        self,
        name: str,
        point: Union[Sequence[float], np.ndarray],
        inward_normal: Union[Sequence[float], np.ndarray],
        btype: BoundaryType,
        axis: Optional[int] = None,
        side: Optional[int] = None,
        index: int = 0,
    ) -> None:
        if not isinstance(btype, BoundaryType):
            raise ValueError(f"btype must be a BoundaryType, got {type(btype).__name__}.")
        if axis is not None and (isinstance(axis, bool) or axis not in (0, 1, 2)):
            raise ValueError(f"axis must be None or one of (0, 1, 2), got {axis!r}.")
        if side is not None and (isinstance(side, bool) or side not in (-1, 1)):
            raise ValueError(f"side must be None, -1, or +1, got {side!r}.")

        pt = _as_vec3(point, "point")
        normal = _as_vec3(inward_normal, "inward_normal")
        norm = float(np.linalg.norm(normal))
        if norm == 0.0:
            raise ValueError("inward_normal must have non-zero length.")

        self.name: str = str(name)
        self.point: np.ndarray = pt
        self.inward_normal: np.ndarray = normal / norm
        self.type: BoundaryType = btype
        self.axis: Optional[int] = axis
        self.side: Optional[int] = side
        self.pair: Optional[PlanarBoundary3D] = None
        self.index: int = int(index)

    def get_move_vector(self) -> np.ndarray:
        """Return a copy of the unit inward normal vector."""
        return self.inward_normal.copy()

    def get_signed_distance(
        self, points: Union[Sequence[float], np.ndarray]
    ) -> Union[float, np.ndarray]:
        """Compute signed perpendicular distance from the plane along inward normal.

        Positive values lie inside the domain, zero lies on the plane, and
        negative values lie outside.
        """
        pts, is_single = _as_points_or_vec3(points, "points")
        if is_single:
            return float(np.dot(pts - self.point, self.inward_normal))
        return np.asarray((pts - self.point) @ self.inward_normal, dtype=np.float64)

    def is_pair(self, other: object) -> bool:
        """Return True iff ``other`` is a distinct, anti-parallel, separated plane."""
        if other is self or not isinstance(other, PlanarBoundary3D):
            return False
        normal_dot = float(np.dot(self.inward_normal, other.inward_normal))
        if normal_dot > -1.0 + 1e-7:
            return False
        delta = other.point - self.point
        separation = abs(float(np.dot(delta, self.inward_normal)))
        sep_tol = max(1e-12, 1e-12 * float(np.linalg.norm(delta)))
        return separation > sep_tol

    def get_periodic_vector(self) -> Optional[np.ndarray]:
        """Return the perpendicular vector from ``self`` toward ``self.pair``, or None."""
        if self.pair is None:
            return None
        distance = float(np.dot(self.pair.point - self.point, self.inward_normal))
        return distance * self.inward_normal

    def reflect_point(
        self, points: Union[Sequence[float], np.ndarray]
    ) -> np.ndarray:
        """Mirror 3D point(s) across this plane: ``p - 2 * d * n``."""
        pts, is_single = _as_points_or_vec3(points, "points")
        if is_single:
            d = float(np.dot(pts - self.point, self.inward_normal))
            return np.asarray(pts - (2.0 * d) * self.inward_normal, dtype=np.float64)
        d = (pts - self.point) @ self.inward_normal
        return np.asarray(
            pts - 2.0 * d[:, np.newaxis] * self.inward_normal[np.newaxis, :],
            dtype=np.float64,
        )

    def reflect_vector(
        self, vectors: Union[Sequence[float], np.ndarray]
    ) -> np.ndarray:
        """Mirror 3D direction vector(s) across this plane: ``v - 2 * (v . n) * n``."""
        vecs, is_single = _as_points_or_vec3(vectors, "vectors")
        if is_single:
            proj = float(np.dot(vecs, self.inward_normal))
            return np.asarray(vecs - (2.0 * proj) * self.inward_normal, dtype=np.float64)
        proj = vecs @ self.inward_normal
        return np.asarray(
            vecs - 2.0 * proj[:, np.newaxis] * self.inward_normal[np.newaxis, :],
            dtype=np.float64,
        )


class BoxDomain3D:
    """Axis-aligned 3D RVE box domain.

    Spans ``[origin[0], origin[0] + Lx] x [origin[1], origin[1] + Ly] x
    [origin[2], origin[2] + Lz]`` with 6 planar faces in canonical order
    ``("left", "right", "front", "back", "bottom", "top")``.
    """

    FACE_NAMES: Tuple[str, ...] = (
        "left",
        "right",
        "front",
        "back",
        "bottom",
        "top",
    )
    _AXIS_KEYS: Tuple[str, ...] = ("x", "y", "z")

    def __init__(
        self,
        dims: Sequence[float],
        boundary_type: Union[
            BoundaryType,
            Sequence[BoundaryType],
            Mapping[str, BoundaryType],
        ] = BoundaryType.PERIODIC,
        origin: Sequence[float] = (0.0, 0.0, 0.0),
    ) -> None:
        dims_arr = _as_vec3(dims, "dims")
        if not np.all(dims_arr > 0.0):
            raise ValueError("dims must contain 3 strictly positive finite values.")
        origin_arr = _as_vec3(origin, "origin")

        face_btypes = self._resolve_boundary_types(boundary_type)

        # Validate periodic pairing consistency across opposite faces.
        for axis in range(3):
            b_min = face_btypes[2 * axis]
            b_max = face_btypes[2 * axis + 1]
            if (b_min is BoundaryType.PERIODIC) != (b_max is BoundaryType.PERIODIC):
                raise ValueError(
                    "One boundary of a pair was periodic but the other was not."
                )

        self.dims: np.ndarray = dims_arr
        self.origin: np.ndarray = origin_arr
        self.max_corner: np.ndarray = origin_arr + dims_arr
        self.center: np.ndarray = origin_arr + 0.5 * dims_arr
        self.volume: float = float(np.prod(dims_arr))

        face_specs = (
            ("left", 0, -1, self.origin, (1.0, 0.0, 0.0)),
            ("right", 0, 1, self.max_corner, (-1.0, 0.0, 0.0)),
            ("front", 1, -1, self.origin, (0.0, 1.0, 0.0)),
            ("back", 1, 1, self.max_corner, (0.0, -1.0, 0.0)),
            ("bottom", 2, -1, self.origin, (0.0, 0.0, 1.0)),
            ("top", 2, 1, self.max_corner, (0.0, 0.0, -1.0)),
        )

        self.boundaries: List[PlanarBoundary3D] = [
            PlanarBoundary3D(
                name=name,
                point=pt,
                inward_normal=normal,
                btype=face_btypes[idx],
                axis=axis,
                side=side,
                index=idx,
            )
            for idx, (name, axis, side, pt, normal) in enumerate(face_specs)
        ]

        # Link opposite face pairs.
        for axis in range(3):
            min_face = self.boundaries[2 * axis]
            max_face = self.boundaries[2 * axis + 1]
            min_face.pair = max_face
            max_face.pair = min_face

        self.face_map: Dict[str, PlanarBoundary3D] = {
            boundary.name: boundary for boundary in self.boundaries
        }
        self.periodic_axes: Tuple[bool, bool, bool] = (
            face_btypes[0] is BoundaryType.PERIODIC,
            face_btypes[2] is BoundaryType.PERIODIC,
            face_btypes[4] is BoundaryType.PERIODIC,
        )

    @classmethod
    def _resolve_boundary_types(
        cls,
        boundary_type: Union[
            BoundaryType,
            Sequence[BoundaryType],
            Mapping[str, BoundaryType],
        ],
    ) -> Tuple[BoundaryType, ...]:
        """Normalize boundary_type input into a 6-tuple in canonical face order."""
        if isinstance(boundary_type, BoundaryType):
            return (boundary_type,) * 6

        if isinstance(boundary_type, Mapping):
            keys = set(boundary_type.keys())
            if keys == set(cls._AXIS_KEYS):
                vals = [boundary_type[k] for k in cls._AXIS_KEYS]
                if not all(isinstance(v, BoundaryType) for v in vals):
                    raise ValueError(
                        "All boundary_type mapping values must be BoundaryType instances."
                    )
                return (vals[0], vals[0], vals[1], vals[1], vals[2], vals[2])
            if keys == set(cls.FACE_NAMES):
                vals = [boundary_type[k] for k in cls.FACE_NAMES]
                if not all(isinstance(v, BoundaryType) for v in vals):
                    raise ValueError(
                        "All boundary_type mapping values must be BoundaryType instances."
                    )
                return tuple(vals)
            raise ValueError(
                "boundary_type mapping must have keys {'x', 'y', 'z'} or "
                f"{set(cls.FACE_NAMES)}."
            )

        if isinstance(boundary_type, Sequence) and not isinstance(
            boundary_type, (str, bytes)
        ):
            seq = list(boundary_type)
            if len(seq) not in (3, 6):
                raise ValueError(
                    f"boundary_type sequence must have length 3 or 6, got {len(seq)}."
                )
            if not all(isinstance(v, BoundaryType) for v in seq):
                raise ValueError(
                    "All elements of boundary_type sequence must be BoundaryType instances."
                )
            if len(seq) == 3:
                return (seq[0], seq[0], seq[1], seq[1], seq[2], seq[2])
            return tuple(seq)

        raise ValueError(
            "boundary_type must be a BoundaryType, a 3- or 6-element sequence of "
            "BoundaryType, or a mapping from axis/face names to BoundaryType."
        )

    def is_inside(
        self, points: Union[Sequence[float], np.ndarray], tol: float = 1e-12
    ) -> Union[bool, np.ndarray]:
        """Return True where all 6 face signed distances are ``>= -tol``."""
        pts, is_single = _as_points_or_vec3(points, "points")
        tol_val = float(tol)
        if is_single:
            d_min = pts - self.origin
            d_max = self.max_corner - pts
            return bool(np.all(d_min >= -tol_val) and np.all(d_max >= -tol_val))
        d_min = pts - self.origin[np.newaxis, :]
        d_max = self.max_corner[np.newaxis, :] - pts
        return np.asarray(
            np.all(d_min >= -tol_val, axis=1) & np.all(d_max >= -tol_val, axis=1),
            dtype=bool,
        )

    def wrap_point(self, point: Union[Sequence[float], np.ndarray]) -> np.ndarray:
        """Wrap coordinates along periodic axes into ``[origin[a], origin[a] + dims[a])``.

        Non-periodic axes are left unchanged. Supports a single ``(3,)`` point
        or a batch ``(N, 3)`` array and always returns a new float64 ndarray.
        """
        pts, is_single = _as_points_or_vec3(point, "point")
        wrapped = pts.copy()

        for axis in range(3):
            if not self.periodic_axes[axis]:
                continue
            orig = float(self.origin[axis])
            dim = float(self.dims[axis])
            max_c = float(self.max_corner[axis])

            if is_single:
                val = float(wrapped[axis])
                if not (orig <= val < max_c):
                    rel = float(np.mod(val - orig, dim))
                    val = orig + rel
                    # Guard against float rounding (e.g., nextafter(orig, -inf) -> rel == dim)
                    if val >= max_c or val < orig:
                        val = orig
                if val == 0.0:
                    val = 0.0
                wrapped[axis] = val
            else:
                col = wrapped[:, axis]
                out_of_range = (col < orig) | (col >= max_c)
                if np.any(out_of_range):
                    rel = np.mod(col[out_of_range] - orig, dim)
                    cand = orig + rel
                    bad = (cand >= max_c) | (cand < orig)
                    if np.any(bad):
                        cand[bad] = orig
                    col[out_of_range] = cand
                col[col == 0.0] = 0.0
                wrapped[:, axis] = col

        return wrapped

    def minimum_image_vector(
        self,
        p1: Union[Sequence[float], np.ndarray],
        p2: Union[Sequence[float], np.ndarray],
    ) -> np.ndarray:
        """Return ``p2 - p1`` wrapped to ``[-dims[a] / 2, dims[a] / 2]`` on periodic axes."""
        a1, _ = _as_points_or_vec3(p1, "p1")
        a2, _ = _as_points_or_vec3(p2, "p2")
        delta = np.array(a2 - a1, dtype=np.float64, copy=True)
        for axis in range(3):
            if not self.periodic_axes[axis]:
                continue
            dim = float(self.dims[axis])
            delta[..., axis] -= dim * np.round(delta[..., axis] / dim)
        return delta

    def get_periodic_shifts(
        self,
        include_zero: bool = False,
        max_image: Union[int, Sequence[int]] = 1,
    ) -> List[np.ndarray]:
        """Return periodic lattice shift vectors across periodic axes."""
        if isinstance(max_image, (int, np.integer)) and not isinstance(max_image, bool):
            m_int = int(max_image)
            if m_int < 0:
                raise ValueError("max_image must be >= 0.")
            m_per_axis = (m_int, m_int, m_int)
        elif isinstance(max_image, Sequence) and not isinstance(max_image, (str, bytes)):
            if len(max_image) != 3:
                raise ValueError("max_image sequence must have length 3.")
            m_per_axis = tuple(int(v) for v in max_image)
            if any(v < 0 for v in m_per_axis):
                raise ValueError("max_image entries must be >= 0.")
        else:
            raise ValueError("max_image must be a non-negative int or 3-tuple of ints.")

        axis_multipliers = [
            tuple(range(-m_per_axis[a], m_per_axis[a] + 1)) if self.periodic_axes[a] else (0,)
            for a in range(3)
        ]
        lx, ly, lz = float(self.dims[0]), float(self.dims[1]), float(self.dims[2])
        shifts: List[np.ndarray] = []
        for sx in axis_multipliers[0]:
            for sy in axis_multipliers[1]:
                for sz in axis_multipliers[2]:
                    if not include_zero and sx == 0 and sy == 0 and sz == 0:
                        continue
                    shifts.append(
                        np.array([sx * lx, sy * ly, sz * lz], dtype=np.float64)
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
        """Return periodic shifts whose shifted AABB intersects the expanded box.

        A shift ``s`` is retained iff ``[aabb_min + s, aabb_max + s]`` intersects
        ``[origin - margin, max_corner + margin]``. When ``max_image`` is ``None``,
        the exact integer periodic lattice range intersecting the box is computed
        dynamically (useful for tilted continuous fibers spanning multiple cells).
        """
        a_min = _as_vec3(aabb_min, "aabb_min")
        a_max = _as_vec3(aabb_max, "aabb_max")
        margin_val = float(margin)
        if not np.isfinite(margin_val):
            raise ValueError("margin must be finite.")
        box_min = self.origin - margin_val
        box_max = self.max_corner + margin_val

        if max_image is None:
            lx, ly, lz = float(self.dims[0]), float(self.dims[1]), float(self.dims[2])
            dims_t = (lx, ly, lz)
            axis_ranges: List[Sequence[int]] = []
            for a in range(3):
                if not self.periodic_axes[a]:
                    axis_ranges.append((0,))
                else:
                    dim_a = dims_t[a]
                    lo_k = int(math.ceil((float(box_min[a]) - float(a_max[a])) / dim_a))
                    hi_k = int(math.floor((float(box_max[a]) - float(a_min[a])) / dim_a))
                    if lo_k > hi_k:
                        return []
                    axis_ranges.append(range(lo_k, hi_k + 1))

            relevant: List[np.ndarray] = []
            for sx in axis_ranges[0]:
                for sy in axis_ranges[1]:
                    for sz in axis_ranges[2]:
                        if not include_zero and sx == 0 and sy == 0 and sz == 0:
                            continue
                        shift = np.array([sx * lx, sy * ly, sz * lz], dtype=np.float64)
                        if np.all(a_max + shift >= box_min) and np.all(a_min + shift <= box_max):
                            relevant.append(shift)
            return relevant

        relevant = []
        for shift in self.get_periodic_shifts(include_zero=include_zero, max_image=max_image):
            if np.all(a_max + shift >= box_min) and np.all(a_min + shift <= box_max):
                relevant.append(shift)
        return relevant
