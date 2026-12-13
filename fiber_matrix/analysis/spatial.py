"""Spatial microstructural statistics: RDF g(r), Ripley's K(r)/L(r), and
exact surface-to-surface nearest-neighbor spacing distributions.

Pure Python + NumPy + SciPy implementation with structural duck-typing for all
2D/3D RVE, inclusion, and domain objects.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any, List, Optional, Tuple, Union

import numpy as np
from scipy.spatial import cKDTree

from fiber_matrix.models.boundary import BoundaryType


# ---------------------------------------------------------------------------
# Internal domain and geometry helpers (shared across fiber_matrix.analysis)
# ---------------------------------------------------------------------------


@dataclass
class _DomainInfo:
    """Normalized representation of a 2D or 3D RVE domain."""

    dimension: int
    measure: float
    is_box: bool
    origin: np.ndarray
    dims: np.ndarray
    periodic_axes: Tuple[bool, ...]
    # 2D polygon / lattice fields (used for rectangular, hexagonal, or general 2D polygons)
    vertices_2d: Optional[np.ndarray] = None
    boundaries_2d: Optional[List[Any]] = None
    lattice_basis_2d: Optional[np.ndarray] = None  # shape (k, 2), k in {0, 1, 2}
    # Optional 3D prism support
    prism_domain: Optional[Any] = None

    @property
    def all_periodic(self) -> bool:
        if self.dimension == 2 and not self.is_box and self.lattice_basis_2d is not None:
            return self.lattice_basis_2d.shape[0] == 2
        return all(self.periodic_axes)

    @property
    def any_periodic(self) -> bool:
        if self.dimension == 2 and not self.is_box and self.lattice_basis_2d is not None:
            return self.lattice_basis_2d.shape[0] > 0
        return any(self.periodic_axes)

    def min_periodic_half_length(self) -> float:
        """Exact inradius of the Wigner-Seitz cell (max unambiguous minimum-image radius)."""
        if self.dimension == 2 and not self.is_box and self.lattice_basis_2d is not None:
            basis = self.lattice_basis_2d
            if basis.shape[0] == 0:
                return 0.5 * float(np.min(self.dims))
            if basis.shape[0] == 1:
                return 0.5 * float(np.linalg.norm(basis[0]))
            # Shortest nonzero lattice vector among m*v1 + n*v2, m,n in {-1, 0, 1}
            v1, v2 = basis[0], basis[1]
            cands = [
                m * v1 + n * v2
                for m in (-1, 0, 1)
                for n in (-1, 0, 1)
                if not (m == 0 and n == 0)
            ]
            min_len = min(float(np.linalg.norm(c)) for c in cands)
            return 0.5 * min_len

        if self.prism_domain is not None:
            shifts = self.prism_domain.get_periodic_shifts(include_zero=False)
            if shifts:
                return 0.5 * min(float(np.linalg.norm(s)) for s in shifts)
            return 0.5 * float(np.min(self.dims))

        periodic_dims = [
            float(self.dims[a]) for a in range(self.dimension) if self.periodic_axes[a]
        ]
        if periodic_dims:
            return 0.5 * min(periodic_dims)
        return 0.5 * float(np.min(self.dims))

    def wrap_points(self, pts: np.ndarray) -> np.ndarray:
        """Wrap points (N, d) into the fundamental domain along periodic directions."""
        arr = np.asarray(pts, dtype=np.float64)
        out = arr.copy()
        if out.shape[0] == 0:
            return out

        if self.prism_domain is not None:
            return np.asarray(self.prism_domain.wrap_point(out), dtype=np.float64)

        if self.is_box:
            for a in range(self.dimension):
                if not self.periodic_axes[a]:
                    continue
                orig = float(self.origin[a])
                dim = float(self.dims[a])
                rel = np.mod(out[:, a] - orig, dim)
                rel[rel >= dim] = 0.0
                out[:, a] = orig + rel
            return out

        # 2D periodic polygon (e.g., hexagon or parallelogram)
        if self.dimension == 2 and self.boundaries_2d is not None and self.any_periodic:
            tol = max(1e-12 * float(np.linalg.norm(self.dims)), 1e-15)
            # First coarse reduction if full 2D lattice is present
            if self.lattice_basis_2d is not None and self.lattice_basis_2d.shape[0] == 2:
                B = self.lattice_basis_2d.T  # (2, 2) columns are v1, v2
                centroid = np.mean(self.vertices_2d, axis=0)
                rel = out - centroid[np.newaxis, :]
                frac = np.linalg.solve(B, rel.T).T
                frac -= np.round(frac)
                out = centroid[np.newaxis, :] + (B @ frac.T).T

            for i in range(out.shape[0]):
                p = out[i]
                for _ in range(12):
                    moved = False
                    for b in self.boundaries_2d:
                        if b.type is not BoundaryType.PERIODIC or b.pair is None:
                            continue
                        sd = float(b.get_signed_distance(p))
                        if sd < -tol:
                            pv = b.get_periodic_vector()
                            if pv is not None:
                                p = p + np.asarray(pv, dtype=np.float64)
                                moved = True
                                break
                    if not moved:
                        break
                out[i] = p
            return out

        return out

    def get_lattice_shifts(
        self,
        *,
        periodic: bool = True,
        max_image: int = 1,
        include_zero: bool = True,
    ) -> np.ndarray:
        """Return periodic lattice shift vectors of shape (S, d)."""
        if not periodic or not self.any_periodic:
            return np.zeros((1, self.dimension), dtype=np.float64) if include_zero else np.empty((0, self.dimension), dtype=np.float64)

        if self.prism_domain is not None:
            shifts = self.prism_domain.get_periodic_shifts(
                include_zero=include_zero, max_image=max_image
            )
            if not shifts:
                return np.empty((0, 3), dtype=np.float64)
            return np.asarray(shifts, dtype=np.float64)

        if self.is_box:
            ranges = [
                range(-max_image, max_image + 1) if self.periodic_axes[a] else (0,)
                for a in range(self.dimension)
            ]
            shifts_list: List[List[float]] = []
            if self.dimension == 2:
                for sx in ranges[0]:
                    for sy in ranges[1]:
                        if not include_zero and sx == 0 and sy == 0:
                            continue
                        shifts_list.append([sx * float(self.dims[0]), sy * float(self.dims[1])])
            else:
                for sx in ranges[0]:
                    for sy in ranges[1]:
                        for sz in ranges[2]:
                            if not include_zero and sx == 0 and sy == 0 and sz == 0:
                                continue
                            shifts_list.append(
                                [
                                    sx * float(self.dims[0]),
                                    sy * float(self.dims[1]),
                                    sz * float(self.dims[2]),
                                ]
                            )
            return np.asarray(shifts_list, dtype=np.float64).reshape(-1, self.dimension)

        # 2D lattice (e.g., hexagonal or 1-axis periodic)
        basis = self.lattice_basis_2d
        if basis is None or basis.shape[0] == 0:
            return np.zeros((1, 2), dtype=np.float64) if include_zero else np.empty((0, 2), dtype=np.float64)
        shifts_2d: List[np.ndarray] = []
        if basis.shape[0] == 1:
            v1 = basis[0]
            for m in range(-max_image, max_image + 1):
                if not include_zero and m == 0:
                    continue
                shifts_2d.append(m * v1)
        else:
            v1, v2 = basis[0], basis[1]
            for m in range(-max_image, max_image + 1):
                for n in range(-max_image, max_image + 1):
                    if not include_zero and m == 0 and n == 0:
                        continue
                    shifts_2d.append(m * v1 + n * v2)
        return np.asarray(shifts_2d, dtype=np.float64).reshape(-1, 2)

    def minimum_image_deltas(self, deltas: np.ndarray, *, periodic: bool = True) -> np.ndarray:
        """Apply exact minimum-image convention to displacement array (..., d)."""
        arr = np.asarray(deltas, dtype=np.float64).copy()
        if not periodic or not self.any_periodic:
            return arr

        if self.prism_domain is not None:
            orig_shape = arr.shape
            flat = arr.reshape(-1, 3)
            shifts = self.get_lattice_shifts(periodic=True, max_image=1, include_zero=True)
            cands = flat[:, np.newaxis, :] + shifts[np.newaxis, :, :]
            d2 = np.einsum("nsi,nsi->ns", cands, cands)
            best = np.argmin(d2, axis=1)
            out = cands[np.arange(flat.shape[0]), best, :]
            return out.reshape(orig_shape)

        if self.is_box:
            for a in range(self.dimension):
                if self.periodic_axes[a]:
                    L = float(self.dims[a])
                    arr[..., a] -= L * np.round(arr[..., a] / L)
            return arr

        # General 2D periodic lattice (e.g., hexagonal)
        basis = self.lattice_basis_2d
        if basis is None or basis.shape[0] == 0:
            return arr
        orig_shape = arr.shape
        flat = arr.reshape(-1, 2)
        if basis.shape[0] == 1:
            v1 = basis[0]
            v1_sq = float(np.dot(v1, v1))
            proj = (flat @ v1) / v1_sq
            flat = flat - np.round(proj)[:, np.newaxis] * v1[np.newaxis, :]
            return flat.reshape(orig_shape)

        # Full 2D lattice: reduce modulo fundamental parallelogram, then check {-1, 0, 1}^2
        B = basis.T  # (2, 2)
        frac = np.linalg.solve(B, flat.T).T
        frac -= np.round(frac)
        reduced = (B @ frac.T).T
        shifts = self.get_lattice_shifts(periodic=True, max_image=1, include_zero=True)
        cands = reduced[:, np.newaxis, :] + shifts[np.newaxis, :, :]
        d2 = np.einsum("nsi,nsi->ns", cands, cands)
        best = np.argmin(d2, axis=1)
        out = cands[np.arange(flat.shape[0]), best, :]
        return out.reshape(orig_shape)


def _polygon_area_2d(vertices: np.ndarray) -> float:
    """Compute unsigned area of a simple 2D polygon via the shoelace formula."""
    v = np.asarray(vertices, dtype=np.float64)
    x = v[:, 0]
    y = v[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _polygon_signed_area_2d(vertices: np.ndarray) -> float:
    """Compute signed area of a simple 2D polygon (positive if CCW)."""
    v = np.asarray(vertices, dtype=np.float64)
    x = v[:, 0]
    y = v[:, 1]
    return float(0.5 * (np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _extract_2d_lattice_basis(
    boundaries: Sequence[Any], polygon_area: float
) -> Tuple[np.ndarray, bool, Tuple[bool, bool]]:
    """Extract independent periodic lattice basis vectors from 2D LinearBoundaries.

    Returns ``(basis, is_axis_aligned_rect, periodic_axes_xy)``.
    """
    raw_vecs: List[np.ndarray] = []
    for b in boundaries:
        if getattr(b, "type", None) is BoundaryType.PERIODIC and getattr(b, "pair", None) is not None:
            pv = b.get_periodic_vector()
            if pv is not None:
                v = np.asarray(pv, dtype=np.float64).ravel()[:2]
                if float(np.linalg.norm(v)) > 1e-15:
                    raw_vecs.append(v)

    if not raw_vecs:
        return np.empty((0, 2), dtype=np.float64), False, (False, False)

    ref_len = max(float(np.linalg.norm(v)) for v in raw_vecs)
    tol = max(1e-7 * ref_len, 1e-12)

    # Deduplicate parallel/antiparallel vectors keeping canonical half-plane direction
    unique: List[np.ndarray] = []
    for v in raw_vecs:
        vc = v.copy()
        if vc[0] < -tol or (abs(vc[0]) <= tol and vc[1] < 0.0):
            vc = -vc
        if not any(float(np.linalg.norm(vc - u)) <= tol for u in unique):
            unique.append(vc)

    if len(unique) == 1:
        v1 = unique[0]
        px = abs(v1[1]) <= tol and abs(v1[0]) > tol
        py = abs(v1[0]) <= tol and abs(v1[1]) > tol
        return np.asarray([v1], dtype=np.float64), (px or py), (px, py)

    # Find pair of primitive vectors spanning the lattice (smallest positive |det| ~ polygon_area)
    best_pair: Optional[Tuple[np.ndarray, np.ndarray]] = None
    best_score = float("inf")
    for i in range(len(unique)):
        for j in range(i + 1, len(unique)):
            v1, v2 = unique[i], unique[j]
            det = abs(float(v1[0] * v2[1] - v1[1] * v2[0]))
            if det <= 1e-12 * ref_len * ref_len:
                continue
            # Prefer |det| matching polygon_area, then shorter vector sum
            area_err = abs(det - polygon_area) / max(polygon_area, 1e-30)
            score = area_err * 1e6 + float(np.linalg.norm(v1) + np.linalg.norm(v2))
            if score < best_score:
                best_score = score
                best_pair = (v1, v2)

    if best_pair is None:
        return np.asarray([unique[0]], dtype=np.float64), False, (False, False)

    v1, v2 = best_pair[0].copy(), best_pair[1].copy()
    # Orient so v1 . v2 >= 0 (acute or right angle basis: 60 deg for hex, 90 deg for rect)
    if float(np.dot(v1, v2)) < -tol * ref_len:
        v2 = -v2

    # Check if axis-aligned rectangle
    is_rect = (
        len(boundaries) == 4
        and (
            (abs(v1[1]) <= tol and abs(v2[0]) <= tol)
            or (abs(v1[0]) <= tol and abs(v2[1]) <= tol)
        )
    )
    if is_rect:
        # Order as (Lx, 0), (0, Ly)
        if abs(v1[0]) <= tol:
            v1, v2 = v2, v1
        if v1[0] < 0:
            v1 = -v1
        if v2[1] < 0:
            v2 = -v2
        return np.asarray([v1, v2], dtype=np.float64), True, (True, True)

    return np.asarray([v1, v2], dtype=np.float64), False, (True, True)


def _domain_from_2d_boundaries(boundaries: Sequence[Any]) -> _DomainInfo:
    """Build a 2D _DomainInfo from a sequence of LinearBoundary objects."""
    b_list = list(boundaries)
    if len(b_list) < 3:
        raise ValueError("2D boundary sequence must contain at least 3 LinearBoundary edges.")
    verts = np.asarray([np.asarray(b.points[0], dtype=np.float64)[:2] for b in b_list], dtype=np.float64)
    if _polygon_signed_area_2d(verts) < 0.0:
        verts = verts[::-1].copy()
    area = _polygon_area_2d(verts)
    if area <= 0.0:
        raise ValueError("2D domain polygon has non-positive area.")

    vmin = np.min(verts, axis=0)
    vmax = np.max(verts, axis=0)
    dims = vmax - vmin

    basis, is_rect_periodic, per_xy = _extract_2d_lattice_basis(b_list, area)

    # Check if geometry itself is an axis-aligned rectangle (even if non-periodic or partially periodic)
    is_axis_rect = False
    if len(verts) == 4:
        bbox_area = float(dims[0] * dims[1])
        if abs(bbox_area - area) <= max(1e-9 * area, 1e-15):
            is_axis_rect = True

    if is_axis_rect:
        # Determine per-axis periodicity even if only 1 axis is periodic
        if basis.shape[0] == 0:
            per_axes = (False, False)
        elif basis.shape[0] == 1:
            per_axes = per_xy
        else:
            per_axes = (True, True) if is_rect_periodic else (False, False)
        return _DomainInfo(
            dimension=2,
            measure=area,
            is_box=True,
            origin=vmin.copy(),
            dims=dims.copy(),
            periodic_axes=per_axes,
            vertices_2d=verts,
            boundaries_2d=b_list,
            lattice_basis_2d=basis,
        )

    return _DomainInfo(
        dimension=2,
        measure=area,
        is_box=False,
        origin=vmin.copy(),
        dims=dims.copy(),
        periodic_axes=(basis.shape[0] == 2, basis.shape[0] == 2),
        vertices_2d=verts,
        boundaries_2d=b_list,
        lattice_basis_2d=basis,
    )


def _extract_domain_info(
    domain: Any,
    dimension: Optional[int] = None,
    *,
    periodic_default: bool = True,
) -> _DomainInfo:
    """Convert any supported domain object into a normalized _DomainInfo."""
    if domain is None:
        raise ValueError("domain must be provided when input is not an RVE object.")

    if isinstance(domain, _DomainInfo):
        return domain

    # PrismDomain3D (duck-typed: has vertices_2d, boundaries_2d, thickness, volume)
    if (
        hasattr(domain, "vertices_2d")
        and hasattr(domain, "boundaries_2d")
        and hasattr(domain, "thickness")
        and hasattr(domain, "volume")
    ):
        origin = np.asarray(domain.origin, dtype=np.float64)
        dims = np.asarray(domain.dims, dtype=np.float64)
        p_axes = tuple(bool(x) for x in getattr(domain, "periodic_axes", (True, True, False)))
        return _DomainInfo(
            dimension=3,
            measure=float(domain.volume),
            is_box=False,
            origin=origin,
            dims=dims,
            periodic_axes=p_axes,
            vertices_2d=np.asarray(domain.vertices_2d, dtype=np.float64),
            boundaries_2d=list(domain.boundaries_2d),
            prism_domain=domain,
        )

    # BoxDomain3D or duck-typed 2D/3D box domain with .dims & .origin
    if hasattr(domain, "dims") and hasattr(domain, "origin"):
        dims = np.asarray(domain.dims, dtype=np.float64).ravel()
        origin = np.asarray(domain.origin, dtype=np.float64).ravel()
        d = len(dims)
        if d not in (2, 3):
            raise ValueError(f"Box domain must be 2D or 3D, got {d}D.")
        p_axes_attr = getattr(domain, "periodic_axes", (periodic_default,) * d)
        p_axes = tuple(bool(x) for x in p_axes_attr[:d])
        vol = float(getattr(domain, "volume", float(np.prod(dims))))
        verts_2d = None
        if d == 2:
            x0, y0 = float(origin[0]), float(origin[1])
            lx, ly = float(dims[0]), float(dims[1])
            verts_2d = np.array(
                [[x0, y0], [x0 + lx, y0], [x0 + lx, y0 + ly], [x0, y0 + ly]],
                dtype=np.float64,
            )
        return _DomainInfo(
            dimension=d,
            measure=vol,
            is_box=True,
            origin=origin,
            dims=dims,
            periodic_axes=p_axes,
            vertices_2d=verts_2d,
        )

    # Mapping / dict spec
    if isinstance(domain, Mapping):
        dims = np.asarray(domain["dims"], dtype=np.float64).ravel()
        d = len(dims)
        origin = np.asarray(domain.get("origin", np.zeros(d)), dtype=np.float64).ravel()
        p_axes = tuple(bool(x) for x in domain.get("periodic_axes", (periodic_default,) * d))
        verts_2d = None
        if d == 2:
            x0, y0 = float(origin[0]), float(origin[1])
            lx, ly = float(dims[0]), float(dims[1])
            verts_2d = np.array(
                [[x0, y0], [x0 + lx, y0], [x0 + lx, y0 + ly], [x0, y0 + ly]],
                dtype=np.float64,
            )
        return _DomainInfo(
            dimension=d,
            measure=float(np.prod(dims)),
            is_box=True,
            origin=origin,
            dims=dims,
            periodic_axes=p_axes,
            vertices_2d=verts_2d,
        )

    # Sequence of LinearBoundary (2D)
    if isinstance(domain, Sequence) and not isinstance(domain, (str, bytes)) and len(domain) > 0:
        first = domain[0]
        if hasattr(first, "points") and hasattr(first, "get_signed_distance"):
            return _domain_from_2d_boundaries(domain)

    # Numeric array / tuple: (Lx, Ly), (Lx, Ly, Lz), or ((x0,...), (x1,...))
    arr = np.asarray(domain, dtype=np.float64)
    if arr.ndim == 1 and arr.shape[0] in (2, 3):
        if np.any(arr <= 0.0) or not np.all(np.isfinite(arr)):
            raise ValueError("Domain dimensions must be strictly positive finite numbers.")
        d = int(arr.shape[0])
        origin = np.zeros(d, dtype=np.float64)
        verts_2d = None
        if d == 2:
            verts_2d = np.array(
                [[0.0, 0.0], [arr[0], 0.0], [arr[0], arr[1]], [0.0, arr[1]]],
                dtype=np.float64,
            )
        return _DomainInfo(
            dimension=d,
            measure=float(np.prod(arr)),
            is_box=True,
            origin=origin,
            dims=arr.copy(),
            periodic_axes=(periodic_default,) * d,
            vertices_2d=verts_2d,
        )
    if arr.ndim == 2 and arr.shape[0] == 2 and arr.shape[1] in (2, 3):
        origin = arr[0].copy()
        dims = arr[1] - arr[0]
        if np.any(dims <= 0.0) or not np.all(np.isfinite(dims)):
            raise ValueError("Domain box [min_corner, max_corner] must have positive extents.")
        d = int(arr.shape[1])
        verts_2d = None
        if d == 2:
            x0, y0 = float(origin[0]), float(origin[1])
            lx, ly = float(dims[0]), float(dims[1])
            verts_2d = np.array(
                [[x0, y0], [x0 + lx, y0], [x0 + lx, y0 + ly], [x0, y0 + ly]],
                dtype=np.float64,
            )
        return _DomainInfo(
            dimension=d,
            measure=float(np.prod(dims)),
            is_box=True,
            origin=origin,
            dims=dims,
            periodic_axes=(periodic_default,) * d,
            vertices_2d=verts_2d,
        )

    raise ValueError(f"Unsupported domain specification of type {type(domain).__name__}.")


def _clip_segment_2d_box(
    p0: np.ndarray, p1: np.ndarray, box_min: np.ndarray, box_max: np.ndarray
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Exact Liang-Barsky clip of 2D segment ``(p0, p1)`` to ``[box_min, box_max]``."""
    dx = float(p1[0] - p0[0])
    dy = float(p1[1] - p0[1])
    t0, t1 = 0.0, 1.0
    for p_val, q_val in (
        (-dx, float(p0[0] - box_min[0])),
        (dx, float(box_max[0] - p0[0])),
        (-dy, float(p0[1] - box_min[1])),
        (dy, float(box_max[1] - p0[1])),
    ):
        if abs(p_val) <= 1e-15:
            if q_val < -1e-12:
                return None
        else:
            r = q_val / p_val
            if p_val < 0.0:
                if r > t1:
                    return None
                if r > t0:
                    t0 = r
            else:
                if r < t0:
                    return None
                if r < t1:
                    t1 = r
    if t1 < t0:
        return None
    c0 = np.array([float(p0[0]) + t0 * dx, float(p0[1]) + t0 * dy], dtype=np.float64)
    c1 = np.array([float(p0[0]) + t1 * dx, float(p0[1]) + t1 * dy], dtype=np.float64)
    return c0, c1


def _laminate_fiber_center(fiber: Any, dom: Optional[_DomainInfo] = None) -> np.ndarray:
    """Extract a canonical 3D in-domain center point for a LaminateFiber3D (or generic fiber)."""
    if hasattr(fiber, "midpoint"):
        return np.asarray(fiber.midpoint, dtype=np.float64)[:3]
    if hasattr(fiber, "center"):
        c_arr = np.asarray(fiber.center, dtype=np.float64)
        return c_arr[:3] if c_arr.size >= 3 else np.array([c_arr[0], c_arr[1], 0.0], dtype=np.float64)

    if hasattr(fiber, "tiled_segments") and dom is not None:
        # Lightweight duck-typed box carrying .origin and .dims for tiled_segments
        class _BoxAdapter:
            def __init__(self, orig: np.ndarray, dims: np.ndarray) -> None:
                self.origin = orig
                self.dims = dims

        segs = fiber.tiled_segments(_BoxAdapter(dom.origin[:3], dom.dims[:3]), axial_pad=0.0)
        bmin = dom.origin[:2]
        bmax = dom.origin[:2] + dom.dims[:2]
        best_mid_xy: Optional[np.ndarray] = None
        best_len = -1.0
        for p0, p1 in segs:
            clipped = _clip_segment_2d_box(
                np.asarray(p0, dtype=np.float64)[:2],
                np.asarray(p1, dtype=np.float64)[:2],
                bmin,
                bmax,
            )
            if clipped is None:
                continue
            c0, c1 = clipped
            seg_len = float(np.linalg.norm(c1 - c0))
            if seg_len > best_len:
                best_len = seg_len
                best_mid_xy = 0.5 * (c0 + c1)
        if best_mid_xy is not None:
            z_val = float(getattr(fiber, "z", float(segs[0][0][2]) if segs else 0.0))
            return np.array([float(best_mid_xy[0]), float(best_mid_xy[1]), z_val], dtype=np.float64)

    if hasattr(fiber, "reference_point"):
        ref = np.asarray(fiber.reference_point, dtype=np.float64)[:3]
        if dom is not None and dom.any_periodic:
            return dom.wrap_points(ref[np.newaxis, :])[0]
        return ref

    raise AttributeError(
        f"Cannot determine 3D center for fiber of type {type(fiber).__name__}: "
        "expected 'midpoint', 'center', 'tiled_segments', or 'reference_point'."
    )


def _extract_centers_and_domain(
    centers_or_rve: Any,
    domain: Any = None,
    *,
    periodic: bool = True,
) -> Tuple[np.ndarray, _DomainInfo]:
    """Extract (N, d) center coordinates and _DomainInfo from an RVE, sequence, or array."""
    # Case 1: 2D RVE (FiberRVE or duck-typed ShapedFiberRVE2D)
    if hasattr(centers_or_rve, "fibers") and hasattr(centers_or_rve, "boundaries") and not hasattr(centers_or_rve, "plies"):
        fibers = list(centers_or_rve.fibers)
        centers = (
            np.asarray([np.asarray(f.center, dtype=np.float64)[:2] for f in fibers], dtype=np.float64)
            if fibers
            else np.empty((0, 2), dtype=np.float64)
        )
        dom_obj = domain if domain is not None else centers_or_rve.boundaries
        dom = _extract_domain_info(dom_obj, dimension=2, periodic_default=periodic)
        return centers, dom

    # Case 2: 3D RVE (HybridRVE3D, DeformableCylinderRVE3D, RigidNURBSPackingRVE3D, VoidPackingRVE3D, LaminateRVE3D, SweptShaped RVE)
    if hasattr(centers_or_rve, "domain") and (
        hasattr(centers_or_rve, "cylinders")
        or hasattr(centers_or_rve, "swept_fibers")
        or hasattr(centers_or_rve, "particles")
        or hasattr(centers_or_rve, "voids")
        or hasattr(centers_or_rve, "fibers")
    ):
        dom_obj = domain if domain is not None else centers_or_rve.domain
        dom = _extract_domain_info(dom_obj, dimension=3, periodic_default=periodic)
        pts_list: List[np.ndarray] = []
        if hasattr(centers_or_rve, "cylinders") and centers_or_rve.cylinders:
            for c in centers_or_rve.cylinders:
                pts_list.append(np.asarray(c.midpoint, dtype=np.float64)[:3])
        if hasattr(centers_or_rve, "swept_fibers") and centers_or_rve.swept_fibers:
            for sf in centers_or_rve.swept_fibers:
                pts_list.append(np.asarray(sf.midpoint, dtype=np.float64)[:3])
        if hasattr(centers_or_rve, "particles") and centers_or_rve.particles:
            for p in centers_or_rve.particles:
                pts_list.append(np.asarray(p.position, dtype=np.float64)[:3])
        if not pts_list and hasattr(centers_or_rve, "fibers") and centers_or_rve.fibers:
            for f in centers_or_rve.fibers:
                pts_list.append(_laminate_fiber_center(f, dom))
        if not pts_list and hasattr(centers_or_rve, "voids") and centers_or_rve.voids:
            for v in centers_or_rve.voids:
                pts_list.append(np.asarray(v.position, dtype=np.float64)[:3])
        centers = (
            np.asarray(pts_list, dtype=np.float64)
            if pts_list
            else np.empty((0, dom.dimension), dtype=np.float64)
        )
        return centers, dom

    # Case 3: Tuple (centers, radii)
    if (
        isinstance(centers_or_rve, tuple)
        and len(centers_or_rve) == 2
        and np.asarray(centers_or_rve[0]).ndim == 2
        and np.asarray(centers_or_rve[1]).ndim == 1
    ):
        centers = np.asarray(centers_or_rve[0], dtype=np.float64)
        if centers.shape[1] not in (2, 3):
            raise ValueError(f"centers must have shape (N, 2) or (N, 3), got {centers.shape}.")
        dom = _extract_domain_info(domain, dimension=centers.shape[1], periodic_default=periodic)
        return centers, dom

    # Case 4: Sequence of inclusion objects
    if isinstance(centers_or_rve, Sequence) and not isinstance(centers_or_rve, (str, bytes, np.ndarray)) and len(centers_or_rve) > 0:
        first = centers_or_rve[0]
        if hasattr(first, "center") and not isinstance(first, (list, tuple, np.ndarray)):
            centers = np.asarray([np.asarray(x.center, dtype=np.float64) for x in centers_or_rve], dtype=np.float64)
            dom = _extract_domain_info(domain, dimension=centers.shape[1], periodic_default=periodic)
            return centers, dom
        if hasattr(first, "midpoint"):
            centers = np.asarray([np.asarray(x.midpoint, dtype=np.float64)[:3] for x in centers_or_rve], dtype=np.float64)
            dom = _extract_domain_info(domain, dimension=3, periodic_default=periodic)
            return centers, dom
        if hasattr(first, "reference_point") or hasattr(first, "tiled_segments"):
            dom = _extract_domain_info(domain, dimension=3, periodic_default=periodic)
            centers = np.asarray([_laminate_fiber_center(x, dom) for x in centers_or_rve], dtype=np.float64)
            return centers, dom
        if hasattr(first, "position"):
            centers = np.asarray([np.asarray(x.position, dtype=np.float64)[:3] for x in centers_or_rve], dtype=np.float64)
            dom = _extract_domain_info(domain, dimension=3, periodic_default=periodic)
            return centers, dom

    # Case 5: Raw ndarray (N, 2) or (N, 3)
    centers = np.asarray(centers_or_rve, dtype=np.float64)
    if centers.ndim != 2 or centers.shape[1] not in (2, 3):
        raise ValueError(f"centers must have shape (N, 2) or (N, 3), got {centers.shape}.")
    if not np.all(np.isfinite(centers)):
        raise ValueError("centers must contain only finite values.")
    dom = _extract_domain_info(domain, dimension=centers.shape[1], periodic_default=periodic)
    return centers, dom


def _compute_pairwise_distances_and_weights(
    centers: np.ndarray,
    dom: _DomainInfo,
    *,
    r_max: float,
    periodic: bool = True,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Compute unordered pairwise distances (i < j) up to r_max and optional edge weights.

    For periodic domains with ``r_max <= dom.min_periodic_half_length()``, uses exact
    minimum-image distances with unit weights. For periodic domains with larger ``r_max``,
    tiles over all periodic image shifts needed to cover ``r_max``. For non-periodic
    rectangular/box domains, applies exact Ohser-Stoyan translational edge-correction
    weights along non-periodic axes.
    """
    n, d = centers.shape
    pts = dom.wrap_points(centers) if (periodic and dom.any_periodic) else centers

    use_min_image_only = True
    max_img = 1
    if periodic and dom.any_periodic:
        half_min = dom.min_periodic_half_length()
        if r_max > half_min * (1.0 + 1e-12):
            use_min_image_only = False
            denom = max(2.0 * half_min, 1e-30)
            max_img = max(1, int(math.ceil((r_max + float(np.linalg.norm(dom.dims))) / denom)))

    # Determine whether translational edge correction applies (non-periodic box axes)
    finite_box_axes = [
        a for a in range(d) if dom.is_box and (not periodic or not dom.periodic_axes[a])
    ]
    use_edge_weights = len(finite_box_axes) > 0

    dist_chunks: List[np.ndarray] = []
    weight_chunks: List[np.ndarray] = []
    chunk_size = 512

    if use_min_image_only:
        for i0 in range(0, n, chunk_size):
            i1 = min(i0 + chunk_size, n)
            p_i = pts[i0:i1]  # (B, d)
            # Only compare against j > i to avoid double-counting
            if i0 + 1 >= n:
                continue
            p_j = pts[i0 + 1 :]  # (M, d)
            diff = p_j[np.newaxis, :, :] - p_i[:, np.newaxis, :]  # (B, M, d)
            # Upper triangular mask: global j > global i  <=>  (i0 + 1 + col) > (i0 + row) <=> col >= row
            b_len = i1 - i0
            m_len = n - (i0 + 1)
            rows = np.arange(b_len)[:, np.newaxis]
            cols = np.arange(m_len)[np.newaxis, :]
            mask = cols >= rows
            valid_diff = diff[mask]
            if valid_diff.shape[0] == 0:
                continue

            if periodic and dom.any_periodic:
                valid_diff = dom.minimum_image_deltas(valid_diff, periodic=True)

            dists = np.linalg.norm(valid_diff, axis=1)
            in_range = dists <= r_max
            if not np.any(in_range):
                continue

            dist_chunks.append(dists[in_range])
            if use_edge_weights:
                sel_diff = valid_diff[in_range]
                w = np.ones(sel_diff.shape[0], dtype=np.float64)
                for a in finite_box_axes:
                    L_a = float(dom.dims[a])
                    overlap = np.maximum(L_a - np.abs(sel_diff[:, a]), 1e-12 * L_a)
                    w *= L_a / overlap
                weight_chunks.append(w)
    else:
        # Multi-image periodic tiling when r_max exceeds Wigner-Seitz inradius
        shifts = dom.get_lattice_shifts(periodic=True, max_image=max_img, include_zero=True)
        for s in shifts:
            is_zero = float(np.linalg.norm(s)) <= 1e-15
            for i0 in range(0, n, chunk_size):
                i1 = min(i0 + chunk_size, n)
                p_i = pts[i0:i1]
                if is_zero:
                    if i0 + 1 >= n:
                        continue
                    p_j = pts[i0 + 1 :]
                    diff = p_j[np.newaxis, :, :] - p_i[:, np.newaxis, :]
                    rows = np.arange(i1 - i0)[:, np.newaxis]
                    cols = np.arange(n - (i0 + 1))[np.newaxis, :]
                    valid_diff = diff[cols >= rows]
                else:
                    # Include j >= i (each unordered pair counted once by taking half-space of shifts or
                    # counting ordered pairs and weighting by 0.5). Here we include all (i, j) with s != 0
                    # only for canonical half of nonzero shifts to keep unordered pair convention!
                    # Canonical half: first nonzero coordinate of s is positive.
                    first_nz = 0
                    while first_nz < d and abs(float(s[first_nz])) <= 1e-15:
                        first_nz += 1
                    if first_nz < d and float(s[first_nz]) < 0.0:
                        continue
                    diff = (pts[np.newaxis, :, :] + s[np.newaxis, np.newaxis, :]) - p_i[:, np.newaxis, :]
                    # Exclude self-pair? No, periodic self-images ARE physical pairs at distance ||s||!
                    valid_diff = diff.reshape(-1, d)

                dists = np.linalg.norm(valid_diff, axis=1)
                in_range = (dists > 0.0) & (dists <= r_max)
                if np.any(in_range):
                    dist_chunks.append(dists[in_range])
                    if use_edge_weights:
                        sel_diff = valid_diff[in_range]
                        w = np.ones(sel_diff.shape[0], dtype=np.float64)
                        for a in finite_box_axes:
                            L_a = float(dom.dims[a])
                            overlap = np.maximum(L_a - np.abs(sel_diff[:, a]), 1e-12 * L_a)
                            w *= L_a / overlap
                        weight_chunks.append(w)

    if not dist_chunks:
        empty_d = np.empty((0,), dtype=np.float64)
        return empty_d, (np.empty((0,), dtype=np.float64) if use_edge_weights else None)

    all_dists = np.concatenate(dist_chunks)
    all_weights = np.concatenate(weight_chunks) if use_edge_weights else None
    return all_dists, all_weights


# ---------------------------------------------------------------------------
# 1. Radial Distribution Function g(r)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RDFResult:
    """Result of radial distribution function ``g(r)`` characterization."""

    r_centers: np.ndarray
    r_edges: np.ndarray
    g_r: np.ndarray
    pair_counts: np.ndarray
    number_density: float
    dimension: int


def compute_rdf(
    centers_or_rve: Any,
    domain: Any = None,
    *,
    r_max: Optional[float] = None,
    num_bins: int = 50,
    periodic: bool = True,
) -> RDFResult:
    """Compute the radial distribution function ``g(r)`` in 2D or 3D.

    Uses exact minimum-image distances on periodic domains (rectangular, box,
    hexagonal, or prism) and exact spherical/annular shell volumes/areas.
    """
    if isinstance(num_bins, bool) or int(num_bins) < 1:
        raise ValueError(f"num_bins must be an integer >= 1, got {num_bins!r}.")
    nb = int(num_bins)

    centers, dom = _extract_centers_and_domain(centers_or_rve, domain, periodic=periodic)
    n, d = centers.shape
    if n < 2:
        raise ValueError(f"At least 2 inclusion centers are required for RDF, got {n}.")

    if r_max is None:
        r_hi = dom.min_periodic_half_length() if periodic else 0.5 * float(np.min(dom.dims))
    else:
        r_hi = float(r_max)
        if not math.isfinite(r_hi) or r_hi <= 0.0:
            raise ValueError(f"r_max must be positive and finite, got {r_max!r}.")

    r_edges = np.linspace(0.0, r_hi, nb + 1, dtype=np.float64)
    r_centers = 0.5 * (r_edges[:-1] + r_edges[1:])

    dists, weights = _compute_pairwise_distances_and_weights(
        centers, dom, r_max=r_hi, periodic=periodic
    )

    raw_counts, _ = np.histogram(dists, bins=r_edges)
    # Ordered pair counts = 2 * unordered pair counts
    pair_counts = (2 * raw_counts).astype(np.int64)

    if weights is not None:
        weighted_counts, _ = np.histogram(dists, bins=r_edges, weights=2.0 * weights)
    else:
        weighted_counts = pair_counts.astype(np.float64)

    if d == 2:
        shell_measures = math.pi * (r_edges[1:] ** 2 - r_edges[:-1] ** 2)
    else:
        shell_measures = (4.0 / 3.0) * math.pi * (r_edges[1:] ** 3 - r_edges[:-1] ** 3)

    # Unbiased finite-N CSR expectation of ordered pairs in each shell: N(N-1) * V_shell / V
    expected = (float(n) * float(n - 1) / dom.measure) * shell_measures
    g_r = np.divide(
        weighted_counts,
        expected,
        out=np.zeros_like(weighted_counts, dtype=np.float64),
        where=expected > 0.0,
    )

    return RDFResult(
        r_centers=r_centers,
        r_edges=r_edges,
        g_r=g_r,
        pair_counts=pair_counts,
        number_density=float(n) / dom.measure,
        dimension=d,
    )


# ---------------------------------------------------------------------------
# 2. Ripley's K(r) and L(r)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RipleyResult:
    """Result of Ripley's ``K(r)``, ``L(r)``, and ``L(r) - r`` clustering analysis."""

    r_values: np.ndarray
    K: np.ndarray
    L: np.ndarray
    L_minus_r: np.ndarray
    dimension: int


def compute_ripley_k_l(
    centers_or_rve: Any,
    domain: Any = None,
    *,
    r_values: Optional[Union[Sequence[float], np.ndarray]] = None,
    num_r: int = 50,
    r_max: Optional[float] = None,
    periodic: bool = True,
) -> RipleyResult:
    """Compute unbiased Ripley's ``K(r)``, ``L(r)``, and ``L(r) - r`` in 2D or 3D."""
    centers, dom = _extract_centers_and_domain(centers_or_rve, domain, periodic=periodic)
    n, d = centers.shape
    if n < 2:
        raise ValueError(f"At least 2 inclusion centers are required for Ripley K/L, got {n}.")

    if r_values is not None:
        r_arr = np.asarray(r_values, dtype=np.float64).ravel()
        if r_arr.size == 0 or not np.all(np.isfinite(r_arr)) or np.any(r_arr < 0.0):
            raise ValueError("r_values must be a non-empty 1D array of finite non-negative radii.")
        r_hi = float(np.max(r_arr))
    else:
        if isinstance(num_r, bool) or int(num_r) < 1:
            raise ValueError(f"num_r must be an integer >= 1, got {num_r!r}.")
        if r_max is None:
            r_hi = dom.min_periodic_half_length() if periodic else 0.5 * float(np.min(dom.dims))
        else:
            r_hi = float(r_max)
            if not math.isfinite(r_hi) or r_hi <= 0.0:
                raise ValueError(f"r_max must be positive and finite, got {r_max!r}.")
        r_arr = np.linspace(r_hi / float(num_r), r_hi, int(num_r), dtype=np.float64)

    dists, weights = _compute_pairwise_distances_and_weights(
        centers, dom, r_max=r_hi, periodic=periodic
    )

    prefactor = dom.measure / (float(n) * float(n - 1))
    if dists.size == 0:
        K = np.zeros_like(r_arr, dtype=np.float64)
    else:
        order = np.argsort(dists)
        sorted_d = dists[order]
        idx = np.searchsorted(sorted_d, r_arr, side="right")
        if weights is None:
            # 2 * unordered count
            K = prefactor * (2.0 * idx.astype(np.float64))
        else:
            sorted_w = weights[order]
            cum_w = np.concatenate(([0.0], np.cumsum(2.0 * sorted_w)))
            K = prefactor * cum_w[idx]

    if d == 2:
        L = np.sqrt(np.maximum(K, 0.0) / math.pi)
    else:
        L = np.cbrt(3.0 * np.maximum(K, 0.0) / (4.0 * math.pi))

    return RipleyResult(
        r_values=r_arr,
        K=K,
        L=L,
        L_minus_r=L - r_arr,
        dimension=d,
    )


# ---------------------------------------------------------------------------
# 3. Exact Surface-to-Surface Nearest-Neighbor Spacing
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NearestNeighborSpacingResult:
    """Exact surface-to-surface nearest-neighbor gap distribution."""

    spacings: np.ndarray
    nearest_indices: np.ndarray
    mean: float
    std: float
    min: float
    max: float
    median: float
    histogram_counts: np.ndarray
    histogram_edges: np.ndarray


def _point_segment_dist_sq_2d(
    pts: np.ndarray, seg_a: np.ndarray, seg_b: np.ndarray
) -> np.ndarray:
    """Compute squared distance from each point in ``pts`` (P, 2) to each segment (S, 2)."""
    # Returns (P, S)
    ab = seg_b - seg_a  # (S, 2)
    ab_sq = ab[:, 0] ** 2 + ab[:, 1] ** 2  # (S,)
    ap = pts[:, np.newaxis, :] - seg_a[np.newaxis, :, :]  # (P, S, 2)
    dot = ap[:, :, 0] * ab[np.newaxis, :, 0] + ap[:, :, 1] * ab[np.newaxis, :, 1]
    safe_ab = np.where(ab_sq > 1e-30, ab_sq, 1.0)
    t = np.where(ab_sq[np.newaxis, :] > 1e-30, np.clip(dot / safe_ab[np.newaxis, :], 0.0, 1.0), 0.0)
    closest = seg_a[np.newaxis, :, :] + t[:, :, np.newaxis] * ab[np.newaxis, :, :]
    diff = pts[:, np.newaxis, :] - closest
    return diff[:, :, 0] ** 2 + diff[:, :, 1] ** 2


def _points_in_polygon_2d(pts: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Vectorized ray-casting containment test for 2D points (P, 2) inside closed polygon (V, 2)."""
    x = pts[:, 0]
    y = pts[:, 1]
    inside = np.zeros(pts.shape[0], dtype=bool)
    nv = poly.shape[0]
    for i in range(nv):
        x0, y0 = float(poly[i, 0]), float(poly[i, 1])
        x1, y1 = float(poly[(i + 1) % nv, 0]), float(poly[(i + 1) % nv, 1])
        cross = (y0 > y) != (y1 > y)
        if np.any(cross):
            dy = y1 - y0
            x_int = x0 + (y - y0) * (x1 - x0) / dy
            inside ^= cross & (x < x_int)
    return inside


def _polygon_to_polygon_gap_2d(poly_a: np.ndarray, poly_b: np.ndarray) -> float:
    """Exact signed surface-to-surface gap between two closed 2D polygons."""
    seg_a0 = poly_a
    seg_a1 = np.roll(poly_a, -1, axis=0)
    seg_b0 = poly_b
    seg_b1 = np.roll(poly_b, -1, axis=0)

    d2_ab = _point_segment_dist_sq_2d(poly_a, seg_b0, seg_b1)  # (Va, Vb)
    d2_ba = _point_segment_dist_sq_2d(poly_b, seg_a0, seg_a1)  # (Vb, Va)

    in_b = _points_in_polygon_2d(poly_a, poly_b)
    in_a = _points_in_polygon_2d(poly_b, poly_a)

    if np.any(in_b) or np.any(in_a):
        max_pen = 0.0
        if np.any(in_b):
            max_pen = max(max_pen, float(np.sqrt(np.max(np.min(d2_ab[in_b], axis=1)))))
        if np.any(in_a):
            max_pen = max(max_pen, float(np.sqrt(np.max(np.min(d2_ba[in_a], axis=1)))))
        return -max_pen

    min_d2 = min(float(np.min(d2_ab)), float(np.min(d2_ba)))
    return math.sqrt(max(min_d2, 0.0))


def _segment_segment_dist_sq_3d(
    p1: np.ndarray, q1: np.ndarray, p2: np.ndarray, q2: np.ndarray
) -> np.ndarray:
    """Exact vectorized Ericson squared distance between segment batches (K, 3)."""
    d1 = q1 - p1
    d2 = q2 - p2
    r = p1 - p2

    a = np.einsum("ij,ij->i", d1, d1)
    e = np.einsum("ij,ij->i", d2, d2)
    f = np.einsum("ij,ij->i", d2, r)

    eps = 1e-24
    s = np.zeros_like(a)
    t = np.zeros_like(a)

    deg_both = (a <= eps) & (e <= eps)
    deg_1 = (a <= eps) & (~deg_both)
    deg_2 = (e <= eps) & (~deg_both)
    general = (~deg_both) & (~deg_1) & (~deg_2)

    if np.any(deg_1):
        t[deg_1] = np.clip(f[deg_1] / e[deg_1], 0.0, 1.0)
    if np.any(deg_2):
        c2 = np.einsum("ij,ij->i", d1[deg_2], r[deg_2])
        s[deg_2] = np.clip(-c2 / a[deg_2], 0.0, 1.0)
    if np.any(general):
        ag = a[general]
        eg = e[general]
        fg = f[general]
        cg = np.einsum("ij,ij->i", d1[general], r[general])
        bg = np.einsum("ij,ij->i", d1[general], d2[general])
        denom = ag * eg - bg * bg

        sg = np.where(denom > eps * ag * eg, np.clip((bg * fg - cg * eg) / np.where(denom > eps * ag * eg, denom, 1.0), 0.0, 1.0), 0.0)
        tg = (bg * sg + fg) / eg

        t_lo = tg < 0.0
        if np.any(t_lo):
            tg[t_lo] = 0.0
            sg[t_lo] = np.clip(-cg[t_lo] / ag[t_lo], 0.0, 1.0)
        t_hi = tg > 1.0
        if np.any(t_hi):
            tg[t_hi] = 1.0
            sg[t_hi] = np.clip((bg[t_hi] - cg[t_hi]) / ag[t_hi], 0.0, 1.0)

        s[general] = sg
        t[general] = tg

    c1 = p1 + s[:, np.newaxis] * d1
    c2 = p2 + t[:, np.newaxis] * d2
    diff = c1 - c2
    return np.einsum("ij,ij->i", diff, diff)


def _polyline_min_dist_3d(pts_a: np.ndarray, pts_b: np.ndarray) -> float:
    """Exact minimum Euclidean distance between two 3D polylines (Ma, 3) and (Mb, 3)."""
    sa0 = pts_a[:-1]
    sa1 = pts_a[1:]
    sb0 = pts_b[:-1]
    sb1 = pts_b[1:]
    na = sa0.shape[0]
    nb = sb0.shape[0]
    p1 = np.repeat(sa0, nb, axis=0)
    q1 = np.repeat(sa1, nb, axis=0)
    p2 = np.tile(sb0, (na, 1))
    q2 = np.tile(sb1, (na, 1))
    d2 = _segment_segment_dist_sq_3d(p1, q1, p2, q2)
    return math.sqrt(max(float(np.min(d2)), 0.0))


def _get_cylinder_polyline(cyl: Any) -> Tuple[np.ndarray, float]:
    """Extract exact centerline polyline and outer radius for a 3D cylinder/fiber."""
    if hasattr(cyl, "radius"):
        radius = float(cyl.radius)
    elif hasattr(cyl, "bounding_radius"):
        radius = float(cyl.bounding_radius)
    elif hasattr(cyl, "equivalent_radius"):
        radius = float(cyl.equivalent_radius)
    else:
        raise AttributeError(f"Cylinder/fiber of type {type(cyl).__name__} has no radius attribute.")

    if hasattr(cyl, "get_centerline_points"):
        has_curve = (
            getattr(cyl, "has_waviness", False)
            or (hasattr(cyl, "max_deflection") and float(cyl.max_deflection()) > 1e-12 * float(cyl.length))
        )
        if not has_curve:
            s_vals = np.array([0.0, float(cyl.length)], dtype=np.float64)
        else:
            n_el = int(getattr(getattr(cyl, "beam", None), "num_elements", 10))
            s_vals = np.linspace(0.0, float(cyl.length), max(2 * n_el + 1, 33), dtype=np.float64)
        pts = np.asarray(cyl.get_centerline_points(s_vals), dtype=np.float64)
        return pts, radius

    # Fallback straight 3D fiber with midpoint/center/reference_point + direction + length
    mid = _laminate_fiber_center(cyl, None)
    d = np.asarray(cyl.direction, dtype=np.float64)[:3]
    d = d / max(float(np.linalg.norm(d)), 1e-30)
    length = float(getattr(cyl, "length", 1.0))
    pts = np.vstack([mid - 0.5 * length * d, mid + 0.5 * length * d])
    return pts, radius


def _spacing_laminate_fibers_3d(
    fibers: Sequence[Any],
    dom: Optional[_DomainInfo],
    *,
    periodic: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact 3D surface-to-surface NN spacing for periodic/finite LaminateFiber3D fibers."""
    n = len(fibers)
    if n == 0:
        return np.empty((0,), dtype=np.float64), np.empty((0,), dtype=np.int64)
    if n == 1 and not periodic:
        raise ValueError("At least 2 fibers are required for non-periodic NN spacing.")

    # Fast exact analytical periodic distance for LaminateFiber3D (infinite periodic straight
    # cylinders in XY with optional Z periodicity).
    has_laminate_attrs = all(
        hasattr(f, "eta")
        and hasattr(f, "z")
        and hasattr(f, "direction")
        and hasattr(f, "transverse")
        and hasattr(f, "transverse_period")
        and hasattr(f, "radius")
        for f in fibers
    )
    if periodic and has_laminate_attrs:
        periodic_z = bool(dom is not None and dom.dimension == 3 and dom.periodic_axes[2])
        lz = float(dom.dims[2]) if dom is not None else 0.0

        spacings = np.full(n, np.inf, dtype=np.float64)
        nearest = np.full(n, -1, dtype=np.int64)

        for i in range(n):
            fi = fibers[i]
            di = np.asarray(fi.direction, dtype=np.float64)[:3]
            ni = np.asarray(fi.transverse, dtype=np.float64)[:3]
            ri = float(fi.radius)
            zi = float(fi.z)
            ei = float(fi.eta)
            pi_eta = float(fi.transverse_period)

            best_gap = float("inf")
            best_j = -1

            # Self periodic images (XY transverse repeat P_eta, and Z repeat Lz if periodic_z)
            if pi_eta > 0.0:
                gap_self_xy = pi_eta - 2.0 * ri
                if gap_self_xy < best_gap:
                    best_gap = gap_self_xy
                    best_j = i
            if periodic_z and lz > 0.0:
                gap_self_z = lz - 2.0 * ri
                if gap_self_z < best_gap:
                    best_gap = gap_self_z
                    best_j = i

            for j in range(n):
                if j == i:
                    continue
                fj = fibers[j]
                dj = np.asarray(fj.direction, dtype=np.float64)[:3]
                nj = np.asarray(fj.transverse, dtype=np.float64)[:3]
                rj = float(fj.radius)
                zj = float(fj.z)

                dz = abs(zj - zi)
                if periodic_z and lz > 0.0:
                    dz = min(dz, lz - dz)

                cross_norm = float(np.linalg.norm(np.cross(di, dj)))
                if cross_norm <= 1e-9:
                    # Parallel periodic lines (same ply or parallel ply):
                    # exact distance = hypot(d_eta mod P_eta, dz)
                    ej = float(fj.eta)
                    if float(np.dot(ni, nj)) < 0.0:
                        ej = -ej
                    period = pi_eta
                    d_eta_raw = abs((ej - ei) % period)
                    d_eta = min(d_eta_raw, period - d_eta_raw)
                    dist_center = math.hypot(d_eta, dz)
                else:
                    # Non-parallel infinite periodic horizontal lines always intersect in XY
                    dist_center = dz

                gap = dist_center - (ri + rj)
                if gap < best_gap:
                    best_gap = gap
                    best_j = j

            spacings[i] = best_gap
            nearest[i] = best_j

        return spacings, nearest

    # Non-periodic or generic tiled-segment laminate fibers: clip tiled_segments to domain box
    if dom is not None and all(hasattr(f, "tiled_segments") for f in fibers):
        class _BoxAdapter:
            def __init__(self, orig: np.ndarray, dims: np.ndarray) -> None:
                self.origin = orig
                self.dims = dims

        box_ad = _BoxAdapter(dom.origin[:3], dom.dims[:3])
        bmin = dom.origin[:2]
        bmax = dom.origin[:2] + dom.dims[:2]
        fiber_segs: List[List[np.ndarray]] = []
        radii = np.empty(n, dtype=np.float64)
        for i, f in enumerate(fibers):
            radii[i] = float(f.radius)
            z_val = float(getattr(f, "z", 0.0))
            clipped_list: List[np.ndarray] = []
            for p0, p1 in f.tiled_segments(box_ad, axial_pad=0.0):
                res_clip = _clip_segment_2d_box(
                    np.asarray(p0, dtype=np.float64)[:2],
                    np.asarray(p1, dtype=np.float64)[:2],
                    bmin,
                    bmax,
                )
                if res_clip is not None:
                    c0, c1 = res_clip
                    clipped_list.append(
                        np.array([[c0[0], c0[1], z_val], [c1[0], c1[1], z_val]], dtype=np.float64)
                    )
            if not clipped_list:
                c_pt = _laminate_fiber_center(f, dom)
                clipped_list.append(np.vstack([c_pt, c_pt]))
            fiber_segs.append(clipped_list)

        spacings = np.full(n, np.inf, dtype=np.float64)
        nearest = np.full(n, -1, dtype=np.int64)
        for i in range(n):
            best_gap = float("inf")
            best_j = -1
            for j in range(n):
                if j == i:
                    continue
                for sa in fiber_segs[i]:
                    for sb in fiber_segs[j]:
                        d_c = _polyline_min_dist_3d(sa, sb)
                        gap = d_c - (radii[i] + radii[j])
                        if gap < best_gap:
                            best_gap = gap
                            best_j = j
            spacings[i] = best_gap
            nearest[i] = best_j
        return spacings, nearest

    return _spacing_cylinders_3d(fibers, dom, periodic=periodic)


def _tessellate_swept_shaped_fiber_3d(
    fiber: Any, *, n_contour: int = 48
) -> Tuple[np.ndarray, np.ndarray]:
    """Build a closed outward-oriented surface triangle mesh for a SweptShapedFiber3D."""
    L = float(fiber.length)
    n_el = int(getattr(getattr(fiber, "beam", None), "num_elements", 10))
    twist = abs(float(getattr(fiber, "total_twist", 0.0)))
    n_stations = max(17, 2 * n_el + 1, int(math.ceil(twist / (math.pi / 12.0))) + 1)
    s_vals = np.linspace(0.0, L, n_stations, dtype=np.float64)

    if hasattr(fiber, "get_frames") and hasattr(fiber, "section") and hasattr(fiber.section, "sample_polygon"):
        centers = np.asarray(fiber.get_centerline_points(s_vals), dtype=np.float64)
        U, V, _ = fiber.get_frames(s_vals, apply_twist=True)
        local_poly = np.asarray(fiber.section.sample_polygon(n_contour), dtype=np.float64)
        nc = local_poly.shape[0]
        # (n_stations, nc, 3)
        rings = (
            centers[:, np.newaxis, :]
            + local_poly[np.newaxis, :, 0:1] * U[:, np.newaxis, :]
            + local_poly[np.newaxis, :, 1:2] * V[:, np.newaxis, :]
        )
        c_start = centers[0]
        c_end = centers[-1]
    else:
        rings_list = [
            np.asarray(fiber.evaluate_cross_section_3d(float(s), n_contour=n_contour), dtype=np.float64)
            for s in s_vals
        ]
        rings = np.asarray(rings_list, dtype=np.float64)
        nc = rings.shape[1]
        c_start = np.mean(rings[0], axis=0)
        c_end = np.mean(rings[-1], axis=0)

    verts = np.vstack([rings.reshape(-1, 3), c_start[np.newaxis, :], c_end[np.newaxis, :]])
    idx_start = n_stations * nc
    idx_end = idx_start + 1

    # Lateral surface triangles
    k_idx = np.arange(n_stations - 1, dtype=np.int64)[:, np.newaxis]
    m_idx = np.arange(nc, dtype=np.int64)[np.newaxis, :]
    m_next = (m_idx + 1) % nc

    i00 = k_idx * nc + m_idx
    i01 = k_idx * nc + m_next
    i10 = (k_idx + 1) * nc + m_idx
    i11 = (k_idx + 1) * nc + m_next

    lat_t1 = np.stack([i00, i01, i11], axis=-1).reshape(-1, 3)
    lat_t2 = np.stack([i00, i11, i10], axis=-1).reshape(-1, 3)

    # End-cap triangle fans
    m_arr = np.arange(nc, dtype=np.int64)
    m_arr_next = (m_arr + 1) % nc
    cap_start = np.column_stack([np.full(nc, idx_start, dtype=np.int64), m_arr_next, m_arr])
    last_off = (n_stations - 1) * nc
    cap_end = np.column_stack(
        [np.full(nc, idx_end, dtype=np.int64), last_off + m_arr, last_off + m_arr_next]
    )

    tris = np.vstack([lat_t1, lat_t2, cap_start, cap_end])

    # Ensure strictly positive signed volume (outward orientation) for winding-number checks
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    signed_vol = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)
    if signed_vol < 0.0:
        tris = tris[:, [0, 2, 1]].copy()

    return verts, tris


def _spacing_swept_shaped_3d(
    fibers: Sequence[Any],
    dom: Optional[_DomainInfo],
    *,
    periodic: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact surface-to-surface NN spacing for 3D SweptShapedFiber3D fibers."""
    n = len(fibers)
    if n == 0:
        return np.empty((0,), dtype=np.float64), np.empty((0,), dtype=np.int64)
    if n == 1 and (not periodic or dom is None or not dom.any_periodic):
        raise ValueError("At least 2 inclusions are required for non-periodic NN spacing.")

    verts_list: List[np.ndarray] = []
    tris_list: List[np.ndarray] = []
    trees: List[cKDTree] = []
    aabbs_min = np.empty((n, 3), dtype=np.float64)
    aabbs_max = np.empty((n, 3), dtype=np.float64)

    for i, f in enumerate(fibers):
        wv, wt = _tessellate_swept_shaped_fiber_3d(f, n_contour=48)
        verts_list.append(wv)
        tris_list.append(wt)
        tri_centers = (wv[wt[:, 0]] + wv[wt[:, 1]] + wv[wt[:, 2]]) / 3.0
        trees.append(cKDTree(tri_centers))
        aabbs_min[i] = wv.min(axis=0)
        aabbs_max[i] = wv.max(axis=0)

    shifts = (
        dom.get_lattice_shifts(periodic=True, max_image=1, include_zero=True)
        if (periodic and dom is not None and dom.any_periodic)
        else np.zeros((1, 3), dtype=np.float64)
    )

    spacings = np.full(n, np.inf, dtype=np.float64)
    nearest = np.full(n, -1, dtype=np.int64)

    for i in range(n):
        best_gap = float("inf")
        best_j = -1
        a_min_i = aabbs_min[i]
        a_max_i = aabbs_max[i]
        cands: List[Tuple[float, int, np.ndarray]] = []
        for j in range(n):
            for s in shifts:
                if i == j and float(np.linalg.norm(s)) <= 1e-15:
                    continue
                b_min = aabbs_min[j] + s
                b_max = aabbs_max[j] + s
                dx = np.maximum(0.0, np.maximum(a_min_i - b_max, b_min - a_max_i))
                lb = float(np.linalg.norm(dx))
                cands.append((lb, j, s))
        cands.sort(key=lambda item: item[0])
        for lb, j, s in cands:
            if lb >= best_gap and best_gap >= 0.0:
                break
            gap = _mesh_to_mesh_gap_3d(
                verts_list[i], tris_list[i], trees[i],
                verts_list[j], tris_list[j], trees[j],
                s,
            )
            if gap < best_gap:
                best_gap = gap
                best_j = j
        spacings[i] = best_gap
        nearest[i] = best_j

    return spacings, nearest


def _point_to_triangles_min_dist_3d(
    pts: np.ndarray, verts: np.ndarray, tris: np.ndarray, tri_kdtree: cKDTree, k_cand: int = 12
) -> float:
    """Compute exact minimum distance from query points (P, 3) to a triangle mesh."""
    from fiber_matrix.generation.nurbs_collision import closest_points_paired

    k_use = min(k_cand, tris.shape[0])
    _, cand_idx = tri_kdtree.query(pts, k=k_use)
    if k_use == 1:
        cand_idx = cand_idx[:, np.newaxis]
    p_rep = np.repeat(pts, k_use, axis=0)
    t_flat = cand_idx.ravel()
    a = verts[tris[t_flat, 0]]
    b = verts[tris[t_flat, 1]]
    c = verts[tris[t_flat, 2]]
    _, d2 = closest_points_paired(p_rep, a, b, c)
    return math.sqrt(max(float(np.min(d2)), 0.0))


def _mesh_to_mesh_gap_3d(
    verts_a: np.ndarray,
    tris_a: np.ndarray,
    tree_a: cKDTree,
    verts_b: np.ndarray,
    tris_b: np.ndarray,
    tree_b: cKDTree,
    shift_b: np.ndarray,
) -> float:
    """Surface-to-surface gap between two closed 3D triangle meshes (b shifted by shift_b)."""
    from fiber_matrix.generation.nurbs_collision import generalized_winding_number

    vb = verts_b + shift_b[np.newaxis, :]
    # Distance A vertices -> B triangles (transform A by -shift_b to reuse tree_b!)
    va_shifted = verts_a - shift_b[np.newaxis, :]
    d_ab = _point_to_triangles_min_dist_3d(va_shifted, verts_b, tris_b, tree_b)
    d_ba = _point_to_triangles_min_dist_3d(vb, verts_a, tris_a, tree_a)
    min_d = min(d_ab, d_ba)

    # Check containment only if AABBs overlap
    if np.all(va_shifted.max(axis=0) >= verts_b.min(axis=0)) and np.all(
        va_shifted.min(axis=0) <= verts_b.max(axis=0)
    ):
        w_a = generalized_winding_number(va_shifted, verts_b, tris_b)
        if np.any(w_a > 0.5):
            # Approximate penetration depth as negative max distance of inside vertices to surface
            from fiber_matrix.generation.nurbs_collision import closest_points_paired

            inside_pts = va_shifted[w_a > 0.5]
            k_use = min(8, tris_b.shape[0])
            _, cand = tree_b.query(inside_pts, k=k_use)
            if k_use == 1:
                cand = cand[:, np.newaxis]
            p_rep = np.repeat(inside_pts, k_use, axis=0)
            t_flat = cand.ravel()
            _, d2 = closest_points_paired(
                p_rep,
                verts_b[tris_b[t_flat, 0]],
                verts_b[tris_b[t_flat, 1]],
                verts_b[tris_b[t_flat, 2]],
            )
            d2_per_pt = d2.reshape(inside_pts.shape[0], k_use).min(axis=1)
            return -math.sqrt(max(float(np.max(d2_per_pt)), 0.0))
        w_b = generalized_winding_number(vb, verts_a, tris_a)
        if np.any(w_b > 0.5):
            return -min_d

    return min_d


def _spacing_circles_or_spheres(
    centers: np.ndarray,
    radii: np.ndarray,
    dom: Optional[_DomainInfo],
    *,
    periodic: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact surface-to-surface NN spacing for 2D circles or 3D spheres."""
    n, d = centers.shape
    if n == 0:
        return np.empty((0,), dtype=np.float64), np.empty((0,), dtype=np.int64)
    if n == 1 and (not periodic or dom is None or not dom.any_periodic):
        raise ValueError("At least 2 inclusions are required for non-periodic NN spacing.")

    pts = dom.wrap_points(centers) if (periodic and dom is not None and dom.any_periodic) else centers
    spacings = np.full(n, np.inf, dtype=np.float64)
    nearest = np.full(n, -1, dtype=np.int64)

    # Check periodic self-image distance (important for N=1 or skinny domains)
    if periodic and dom is not None and dom.any_periodic:
        min_self_dist = 2.0 * dom.min_periodic_half_length()
        self_gaps = min_self_dist - 2.0 * radii
        spacings = self_gaps.copy()
        nearest = np.arange(n, dtype=np.int64)

    if n >= 2:
        chunk_size = 512
        for i0 in range(0, n, chunk_size):
            i1 = min(i0 + chunk_size, n)
            diff = pts[np.newaxis, :, :] - pts[i0:i1, np.newaxis, :]  # (B, N, d)
            if periodic and dom is not None and dom.any_periodic:
                diff = dom.minimum_image_deltas(diff, periodic=True)
            dists = np.linalg.norm(diff, axis=2)  # (B, N)
            gaps = dists - (radii[i0:i1, np.newaxis] + radii[np.newaxis, :])
            # Mask self-pair (j == i) since self-image was already handled above
            for local_i in range(i1 - i0):
                gaps[local_i, i0 + local_i] = np.inf
            best_j = np.argmin(gaps, axis=1)
            best_gap = gaps[np.arange(i1 - i0), best_j]
            better = best_gap < spacings[i0:i1]
            spacings[i0:i1] = np.where(better, best_gap, spacings[i0:i1])
            nearest[i0:i1] = np.where(better, best_j, nearest[i0:i1])

    return spacings, nearest


def _spacing_shaped_2d(
    fibers: Sequence[Any],
    dom: Optional[_DomainInfo],
    *,
    periodic: bool,
    n_pts: int = 96,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact surface-to-surface NN spacing for 2D shaped (non-circular) fibers."""
    n = len(fibers)
    if n == 0:
        return np.empty((0,), dtype=np.float64), np.empty((0,), dtype=np.int64)
    if n == 1 and (not periodic or dom is None or not dom.any_periodic):
        raise ValueError("At least 2 inclusions are required for non-periodic NN spacing.")

    polys = [np.asarray(f.world_outer_polygon(n_pts=n_pts), dtype=np.float64) for f in fibers]
    centers = np.asarray([np.asarray(f.center, dtype=np.float64)[:2] for f in fibers], dtype=np.float64)
    b_radii = np.asarray(
        [
            float(getattr(getattr(f, "section", None), "bounding_radius", np.max(np.linalg.norm(polys[i] - centers[i], axis=1))))
            for i, f in enumerate(fibers)
        ],
        dtype=np.float64,
    )

    shifts = (
        dom.get_lattice_shifts(periodic=True, max_image=1, include_zero=True)
        if (periodic and dom is not None and dom.any_periodic)
        else np.zeros((1, 2), dtype=np.float64)
    )

    spacings = np.full(n, np.inf, dtype=np.float64)
    nearest = np.full(n, -1, dtype=np.int64)

    for i in range(n):
        best_gap = float("inf")
        best_j = -1
        # Collect candidate (lower_bound, j, shift) sorted by lower bound
        cands: List[Tuple[float, int, np.ndarray]] = []
        for j in range(n):
            for s in shifts:
                if i == j and float(np.linalg.norm(s)) <= 1e-15:
                    continue
                d_c = float(np.linalg.norm((centers[j] + s) - centers[i]))
                lb = d_c - (b_radii[i] + b_radii[j])
                cands.append((lb, j, s))
        cands.sort(key=lambda item: item[0])
        for lb, j, s in cands:
            if lb >= best_gap:
                break
            gap = _polygon_to_polygon_gap_2d(polys[i], polys[j] + s[np.newaxis, :])
            if gap < best_gap:
                best_gap = gap
                best_j = j
        spacings[i] = best_gap
        nearest[i] = best_j

    return spacings, nearest


def _spacing_cylinders_3d(
    cylinders: Sequence[Any],
    dom: Optional[_DomainInfo],
    *,
    periodic: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact surface-to-surface NN spacing for 3D cylinders (straight or curved)."""
    n = len(cylinders)
    if n == 0:
        return np.empty((0,), dtype=np.float64), np.empty((0,), dtype=np.int64)
    if n == 1 and (not periodic or dom is None or not dom.any_periodic):
        raise ValueError("At least 2 inclusions are required for non-periodic NN spacing.")

    polylines: List[np.ndarray] = []
    radii = np.empty(n, dtype=np.float64)
    aabbs_min = np.empty((n, 3), dtype=np.float64)
    aabbs_max = np.empty((n, 3), dtype=np.float64)

    for i, cyl in enumerate(cylinders):
        pts, r = _get_cylinder_polyline(cyl)
        polylines.append(pts)
        radii[i] = r
        aabbs_min[i] = pts.min(axis=0) - r
        aabbs_max[i] = pts.max(axis=0) + r

    shifts = (
        dom.get_lattice_shifts(periodic=True, max_image=1, include_zero=True)
        if (periodic and dom is not None and dom.any_periodic)
        else np.zeros((1, 3), dtype=np.float64)
    )

    spacings = np.full(n, np.inf, dtype=np.float64)
    nearest = np.full(n, -1, dtype=np.int64)

    for i in range(n):
        best_gap = float("inf")
        best_j = -1
        cands: List[Tuple[float, int, np.ndarray]] = []
        a_min_i = aabbs_min[i]
        a_max_i = aabbs_max[i]
        for j in range(n):
            for s in shifts:
                if i == j and float(np.linalg.norm(s)) <= 1e-15:
                    continue
                # AABB lower bound distance
                b_min = aabbs_min[j] + s
                b_max = aabbs_max[j] + s
                dx = np.maximum(0.0, np.maximum(a_min_i - b_max, b_min - a_max_i))
                lb = float(np.linalg.norm(dx))
                # If AABBs overlap, lb == 0, still check exact gap (could be negative or small positive)
                cands.append((lb, j, s))
        cands.sort(key=lambda item: item[0])
        for lb, j, s in cands:
            if lb >= best_gap and best_gap >= 0.0:
                break
            d_center = _polyline_min_dist_3d(polylines[i], polylines[j] + s[np.newaxis, :])
            gap = d_center - (radii[i] + radii[j])
            if gap < best_gap:
                best_gap = gap
                best_j = j
        spacings[i] = best_gap
        nearest[i] = best_j

    return spacings, nearest


def _spacing_nurbs_particles_3d(
    particles: Sequence[Any],
    dom: Optional[_DomainInfo],
    *,
    periodic: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact surface-to-surface NN spacing for 3D closed-NURBS particles."""
    n = len(particles)
    if n == 0:
        return np.empty((0,), dtype=np.float64), np.empty((0,), dtype=np.int64)
    if n == 1 and (not periodic or dom is None or not dom.any_periodic):
        raise ValueError("At least 2 inclusions are required for non-periodic NN spacing.")

    verts_list: List[np.ndarray] = []
    tris_list: List[np.ndarray] = []
    trees: List[cKDTree] = []
    positions = np.empty((n, 3), dtype=np.float64)
    b_radii = np.empty(n, dtype=np.float64)

    for i, p in enumerate(particles):
        lv, lt, _ = p.shape.tessellate(num_u=24, num_v=36)
        wv = np.asarray(p.transform_points(lv), dtype=np.float64)
        verts_list.append(wv)
        tris_list.append(lt)
        tri_centers = (wv[lt[:, 0]] + wv[lt[:, 1]] + wv[lt[:, 2]]) / 3.0
        trees.append(cKDTree(tri_centers))
        positions[i] = np.asarray(p.position, dtype=np.float64)[:3]
        b_radii[i] = float(getattr(p.shape, "control_bounding_radius", np.max(np.linalg.norm(wv - positions[i], axis=1))))

    shifts = (
        dom.get_lattice_shifts(periodic=True, max_image=1, include_zero=True)
        if (periodic and dom is not None and dom.any_periodic)
        else np.zeros((1, 3), dtype=np.float64)
    )

    spacings = np.full(n, np.inf, dtype=np.float64)
    nearest = np.full(n, -1, dtype=np.int64)

    for i in range(n):
        best_gap = float("inf")
        best_j = -1
        cands: List[Tuple[float, int, np.ndarray]] = []
        for j in range(n):
            for s in shifts:
                if i == j and float(np.linalg.norm(s)) <= 1e-15:
                    continue
                d_c = float(np.linalg.norm((positions[j] + s) - positions[i]))
                lb = d_c - (b_radii[i] + b_radii[j])
                cands.append((lb, j, s))
        cands.sort(key=lambda item: item[0])
        for lb, j, s in cands:
            if lb >= best_gap:
                break
            gap = _mesh_to_mesh_gap_3d(
                verts_list[i], tris_list[i], trees[i],
                verts_list[j], tris_list[j], trees[j],
                s,
            )
            if gap < best_gap:
                best_gap = gap
                best_j = j
        spacings[i] = best_gap
        nearest[i] = best_j

    return spacings, nearest


def compute_nearest_neighbor_spacing(
    inclusions_or_rve: Any,
    domain: Any = None,
    *,
    periodic: bool = True,
    num_bins: int = 30,
) -> NearestNeighborSpacingResult:
    """Compute exact surface-to-surface nearest-neighbor spacing distribution.

    Supports 2D circular fibers (``FiberRVE`` / ``Sequence[Fiber]``), 2D shaped
    fibers (duck-typed ``ShapedFiberRVE2D`` / ``Sequence[ShapedFiber2D]``),
    3D cylinders (``DeformableCylinderRVE3D`` / ``Sequence[DeformableCylinder3D]``),
    3D NURBS particles (``RigidNURBSPackingRVE3D`` / ``Sequence[RigidNURBSParticle3D]``),
    ``HybridRVE3D``, ``LaminateRVE3D``, and raw ``(centers, radii)`` tuples.
    """
    if isinstance(num_bins, bool) or int(num_bins) < 1:
        raise ValueError(f"num_bins must be an integer >= 1, got {num_bins!r}.")
    nb = int(num_bins)

    spacings: np.ndarray
    nearest: np.ndarray

    # Case 1: Raw (centers, radii) tuple
    if (
        isinstance(inclusions_or_rve, tuple)
        and len(inclusions_or_rve) == 2
    ):
        centers = np.asarray(inclusions_or_rve[0], dtype=np.float64)
        radii = np.asarray(inclusions_or_rve[1], dtype=np.float64).ravel()
        if centers.ndim != 2 or centers.shape[1] not in (2, 3):
            raise ValueError(f"centers must have shape (N, 2) or (N, 3), got {centers.shape}.")
        if radii.shape[0] != centers.shape[0]:
            raise ValueError("radii length must match number of centers.")
        dom = _extract_domain_info(domain, dimension=centers.shape[1], periodic_default=periodic) if domain is not None else None
        spacings, nearest = _spacing_circles_or_spheres(centers, radii, dom, periodic=periodic)

    # Case 2: 2D RVE (FiberRVE or duck-typed ShapedFiberRVE2D)
    elif hasattr(inclusions_or_rve, "fibers") and hasattr(inclusions_or_rve, "boundaries") and not hasattr(inclusions_or_rve, "plies"):
        fibers = list(inclusions_or_rve.fibers)
        dom_obj = domain if domain is not None else inclusions_or_rve.boundaries
        dom = _extract_domain_info(dom_obj, dimension=2, periodic_default=periodic)
        if fibers and hasattr(fibers[0], "world_outer_polygon"):
            spacings, nearest = _spacing_shaped_2d(fibers, dom, periodic=periodic)
        else:
            centers = np.asarray([np.asarray(f.center, dtype=np.float64)[:2] for f in fibers], dtype=np.float64)
            radii = np.asarray([float(f.radius) for f in fibers], dtype=np.float64)
            spacings, nearest = _spacing_circles_or_spheres(centers, radii, dom, periodic=periodic)

    # Case 3: 3D RVEs (DeformableCylinderRVE3D, RigidNURBSPackingRVE3D, HybridRVE3D, LaminateRVE3D, SweptShaped RVE)
    elif hasattr(inclusions_or_rve, "domain"):
        dom_obj = domain if domain is not None else inclusions_or_rve.domain
        dom = _extract_domain_info(dom_obj, dimension=3, periodic_default=periodic)
        cyls = list(getattr(inclusions_or_rve, "cylinders", []) or [])
        swept = list(getattr(inclusions_or_rve, "swept_fibers", []) or [])
        parts = list(getattr(inclusions_or_rve, "particles", []) or [])
        lam_fibs = list(getattr(inclusions_or_rve, "fibers", []) or []) if hasattr(inclusions_or_rve, "plies") else []
        if swept and not cyls and not parts:
            spacings, nearest = _spacing_swept_shaped_3d(swept, dom, periodic=periodic)
        elif cyls and not parts:
            if hasattr(cyls[0], "evaluate_cross_section_3d") and hasattr(cyls[0], "section"):
                spacings, nearest = _spacing_swept_shaped_3d(cyls, dom, periodic=periodic)
            else:
                spacings, nearest = _spacing_cylinders_3d(cyls, dom, periodic=periodic)
        elif parts and not cyls:
            spacings, nearest = _spacing_nurbs_particles_3d(parts, dom, periodic=periodic)
        elif cyls and parts:
            # Hybrid RVE: compute exact spacing across cylinders and particles combined
            spacings, nearest = _spacing_hybrid_3d(cyls, parts, dom, periodic=periodic)
        elif lam_fibs:
            spacings, nearest = _spacing_laminate_fibers_3d(lam_fibs, dom, periodic=periodic)
        else:
            raise ValueError("RVE contains no supported inclusions for nearest-neighbor spacing.")

    # Case 4: Sequence of inclusion objects
    elif isinstance(inclusions_or_rve, Sequence) and not isinstance(inclusions_or_rve, (str, bytes, np.ndarray)):
        items = list(inclusions_or_rve)
        if not items:
            raise ValueError("Inclusion sequence must be non-empty.")
        first = items[0]
        if hasattr(first, "world_outer_polygon"):
            dom = _extract_domain_info(domain, dimension=2, periodic_default=periodic) if domain is not None else None
            spacings, nearest = _spacing_shaped_2d(items, dom, periodic=periodic)
        elif hasattr(first, "evaluate_cross_section_3d") and hasattr(first, "section"):
            dom = _extract_domain_info(domain, dimension=3, periodic_default=periodic) if domain is not None else None
            spacings, nearest = _spacing_swept_shaped_3d(items, dom, periodic=periodic)
        elif hasattr(first, "tiled_segments") or (hasattr(first, "eta") and hasattr(first, "transverse_period")):
            dom = _extract_domain_info(domain, dimension=3, periodic_default=periodic) if domain is not None else None
            spacings, nearest = _spacing_laminate_fibers_3d(items, dom, periodic=periodic)
        elif hasattr(first, "center") and hasattr(first, "radius") and not hasattr(first, "direction"):
            centers = np.asarray([np.asarray(f.center, dtype=np.float64) for f in items], dtype=np.float64)
            radii = np.asarray([float(f.radius) for f in items], dtype=np.float64)
            dom = _extract_domain_info(domain, dimension=centers.shape[1], periodic_default=periodic) if domain is not None else None
            spacings, nearest = _spacing_circles_or_spheres(centers, radii, dom, periodic=periodic)
        elif hasattr(first, "get_centerline_points") or (hasattr(first, "direction") and hasattr(first, "radius")):
            dom = _extract_domain_info(domain, dimension=3, periodic_default=periodic) if domain is not None else None
            spacings, nearest = _spacing_cylinders_3d(items, dom, periodic=periodic)
        elif hasattr(first, "shape") and hasattr(first, "position"):
            dom = _extract_domain_info(domain, dimension=3, periodic_default=periodic) if domain is not None else None
            spacings, nearest = _spacing_nurbs_particles_3d(items, dom, periodic=periodic)
        else:
            raise ValueError(f"Unsupported inclusion element type: {type(first).__name__}.")
    else:
        raise ValueError(
            f"Unsupported input type for compute_nearest_neighbor_spacing: {type(inclusions_or_rve).__name__}."
        )

    s_min = float(np.min(spacings))
    s_max = float(np.max(spacings))
    span_scale = max(abs(s_min), abs(s_max), 1.0)
    if s_max - s_min <= 1e-12 * span_scale:
        counts, edges = np.histogram(spacings, bins=nb, range=(s_min - 0.5, s_max + 0.5))
    else:
        counts, edges = np.histogram(spacings, bins=nb)
    return NearestNeighborSpacingResult(
        spacings=spacings,
        nearest_indices=nearest,
        mean=float(np.mean(spacings)),
        std=float(np.std(spacings)),
        min=s_min,
        max=s_max,
        median=float(np.median(spacings)),
        histogram_counts=counts.astype(np.int64),
        histogram_edges=edges.astype(np.float64),
    )


def _spacing_hybrid_3d(
    cylinders: Sequence[Any],
    particles: Sequence[Any],
    dom: Optional[_DomainInfo],
    *,
    periodic: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    """Surface-to-surface NN spacing across combined 3D cylinders and NURBS particles."""
    nc = len(cylinders)
    np_ = len(particles)
    n_tot = nc + np_

    # Start with intra-phase spacings
    spacings = np.full(n_tot, np.inf, dtype=np.float64)
    nearest = np.full(n_tot, -1, dtype=np.int64)

    if nc >= 2 or (nc == 1 and periodic and dom is not None and dom.any_periodic):
        sc, jc = _spacing_cylinders_3d(cylinders, dom, periodic=periodic)
        spacings[:nc] = sc
        nearest[:nc] = jc

    if np_ >= 2 or (np_ == 1 and periodic and dom is not None and dom.any_periodic):
        sp, jp = _spacing_nurbs_particles_3d(particles, dom, periodic=periodic)
        spacings[nc:] = sp
        nearest[nc:] = jp + nc

    # Cross-phase cylinder <-> particle distances
    polylines = [_get_cylinder_polyline(c) for c in cylinders]
    p_verts = []
    for p in particles:
        lv, _, _ = p.shape.tessellate(num_u=24, num_v=36)
        p_verts.append(np.asarray(p.transform_points(lv), dtype=np.float64))

    shifts = (
        dom.get_lattice_shifts(periodic=True, max_image=1, include_zero=True)
        if (periodic and dom is not None and dom.any_periodic)
        else np.zeros((1, 3), dtype=np.float64)
    )

    for ic in range(nc):
        pts_c, r_c = polylines[ic]
        sa0, sa1 = pts_c[:-1], pts_c[1:]
        for ip in range(np_):
            vp0 = p_verts[ip]
            best_cp = float("inf")
            for s in shifts:
                vp = vp0 + s[np.newaxis, :]
                # Exact point-to-segment distance from particle surface vertices to cylinder centerline
                # Vectorized over segments
                for k in range(sa0.shape[0]):
                    ab = sa1[k] - sa0[k]
                    ab2 = float(np.dot(ab, ab))
                    ap = vp - sa0[k][np.newaxis, :]
                    if ab2 > 1e-30:
                        t = np.clip((ap @ ab) / ab2, 0.0, 1.0)
                        closest = sa0[k][np.newaxis, :] + t[:, np.newaxis] * ab[np.newaxis, :]
                    else:
                        closest = np.broadcast_to(sa0[k], vp.shape)
                    d_min = math.sqrt(max(float(np.min(np.sum((vp - closest) ** 2, axis=1))), 0.0))
                    gap = d_min - r_c
                    if gap < best_cp:
                        best_cp = gap
            if best_cp < spacings[ic]:
                spacings[ic] = best_cp
                nearest[ic] = nc + ip
            if best_cp < spacings[nc + ip]:
                spacings[nc + ip] = best_cp
                nearest[nc + ip] = ic

    return spacings, nearest
