"""Periodic and finite-domain Voronoi tessellation local volume fraction analysis.

Computes exact 2D (rectangular, hexagonal, and general convex polygon) and 3D
(periodic box, finite/mixed box, and prism) Voronoi cell measures and local
inclusion volume fractions while preserving exact domain-measure conservation:

.. math::
    \\sum_i V_{\\text{cell}, i} = V_{\\text{domain}}, \\qquad
    \\frac{\\sum_i V_{\\text{cell}, i} \\phi_i}{\\sum_i V_{\\text{cell}, i}} = \\phi_{\\text{global}}.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Any, List, Optional, Tuple

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull, HalfspaceIntersection, Voronoi

from fiber_matrix.analysis.spatial import (
    _DomainInfo,
    _extract_domain_info,
    _laminate_fiber_center,
    _polygon_area_2d,
)


@dataclass(frozen=True)
class VoronoiLocalVFResult:
    """Result of Voronoi tessellation local volume fraction characterization."""

    local_vf: np.ndarray
    cell_measures: np.ndarray
    inclusion_measures: np.ndarray
    global_vf: float
    weighted_mean_vf: float
    cell_vertices: List[np.ndarray]
    dimension: int


# ---------------------------------------------------------------------------
# Input extraction
# ---------------------------------------------------------------------------


def _cylinder_volume(cyl: Any) -> float:
    """Compute exact 3D volume of a cylinder, swept shaped fiber, or laminate fiber."""
    if hasattr(cyl, "volume"):
        return float(cyl.volume)
    if hasattr(cyl, "section") and hasattr(cyl.section, "area"):
        area = float(cyl.section.area)
    else:
        r = float(cyl.radius)
        area = math.pi * r * r
    if hasattr(cyl, "arc_length"):
        length = float(cyl.arc_length())
    else:
        length = float(getattr(cyl, "length", 1.0))
    return area * length


def _particle_volume(p: Any) -> float:
    """Compute exact 3D volume of a RigidNURBSParticle3D / RigidNURBSVoid3D."""
    return float(p.shape.compute_shape_metrics().volume)


def _extract_voronoi_inputs(
    inclusions_or_rve: Any,
    domain: Any,
    *,
    periodic: bool,
) -> Tuple[np.ndarray, np.ndarray, _DomainInfo]:
    """Extract ``(centers, inclusion_measures, domain_info)`` via structural duck-typing."""
    # Case 1: Raw (centers, radii) tuple
    if isinstance(inclusions_or_rve, tuple) and len(inclusions_or_rve) == 2:
        centers = np.asarray(inclusions_or_rve[0], dtype=np.float64)
        radii = np.asarray(inclusions_or_rve[1], dtype=np.float64).ravel()
        if centers.ndim != 2 or centers.shape[1] not in (2, 3):
            raise ValueError(f"centers must have shape (N, 2) or (N, 3), got {centers.shape}.")
        if radii.shape[0] != centers.shape[0]:
            raise ValueError("radii length must match number of centers.")
        if np.any(radii < 0.0) or not np.all(np.isfinite(radii)):
            raise ValueError("radii must be finite and non-negative.")
        d = centers.shape[1]
        measures = (
            math.pi * (radii ** 2)
            if d == 2
            else (4.0 / 3.0) * math.pi * (radii ** 3)
        )
        dom = _extract_domain_info(domain, dimension=d, periodic_default=periodic)
        return centers, measures, dom

    # Case 2: 2D RVE (FiberRVE or duck-typed ShapedFiberRVE2D)
    if (
        hasattr(inclusions_or_rve, "fibers")
        and hasattr(inclusions_or_rve, "boundaries")
        and not hasattr(inclusions_or_rve, "plies")
    ):
        fibers = list(inclusions_or_rve.fibers)
        dom_obj = domain if domain is not None else inclusions_or_rve.boundaries
        dom = _extract_domain_info(dom_obj, dimension=2, periodic_default=periodic)
        centers = np.asarray(
            [np.asarray(f.center, dtype=np.float64)[:2] for f in fibers],
            dtype=np.float64,
        ).reshape(-1, 2)
        if fibers and hasattr(fibers[0], "section") and hasattr(fibers[0].section, "area"):
            measures = np.asarray([float(f.section.area) for f in fibers], dtype=np.float64)
        else:
            measures = np.asarray([math.pi * float(f.radius) ** 2 for f in fibers], dtype=np.float64)
        return centers, measures, dom

    # Case 3: 3D RVEs (DeformableCylinderRVE3D, RigidNURBSPackingRVE3D, HybridRVE3D, VoidPackingRVE3D, LaminateRVE3D, SweptShaped RVE)
    if hasattr(inclusions_or_rve, "domain"):
        dom_obj = domain if domain is not None else inclusions_or_rve.domain
        dom = _extract_domain_info(dom_obj, dimension=3, periodic_default=periodic)
        pts_list: List[np.ndarray] = []
        vol_list: List[float] = []

        cyls = list(getattr(inclusions_or_rve, "cylinders", []) or [])
        swept = list(getattr(inclusions_or_rve, "swept_fibers", []) or [])
        parts = list(getattr(inclusions_or_rve, "particles", []) or [])
        for c in cyls:
            pts_list.append(np.asarray(c.midpoint, dtype=np.float64)[:3])
            vol_list.append(_cylinder_volume(c))
        for sf in swept:
            pts_list.append(np.asarray(sf.midpoint, dtype=np.float64)[:3])
            vol_list.append(_cylinder_volume(sf))
        for p in parts:
            pts_list.append(np.asarray(p.position, dtype=np.float64)[:3])
            vol_list.append(_particle_volume(p))

        if not pts_list and hasattr(inclusions_or_rve, "fibers") and inclusions_or_rve.fibers:
            for f in inclusions_or_rve.fibers:
                pts_list.append(_laminate_fiber_center(f, dom))
                vol_list.append(_cylinder_volume(f))

        if not pts_list and hasattr(inclusions_or_rve, "voids") and inclusions_or_rve.voids:
            for v in inclusions_or_rve.voids:
                pts_list.append(np.asarray(v.position, dtype=np.float64)[:3])
                vol_list.append(_particle_volume(v))

        centers = np.asarray(pts_list, dtype=np.float64).reshape(-1, 3)
        measures = np.asarray(vol_list, dtype=np.float64)
        return centers, measures, dom

    # Case 4: Sequence of inclusion objects + domain
    if isinstance(inclusions_or_rve, Sequence) and not isinstance(
        inclusions_or_rve, (str, bytes, np.ndarray)
    ):
        items = list(inclusions_or_rve)
        if not items:
            raise ValueError("Inclusion sequence must be non-empty.")
        first = items[0]
        if hasattr(first, "center") and hasattr(first, "section") and hasattr(first.section, "area"):
            centers = np.asarray([np.asarray(f.center, dtype=np.float64)[:2] for f in items], dtype=np.float64)
            measures = np.asarray([float(f.section.area) for f in items], dtype=np.float64)
            dom = _extract_domain_info(domain, dimension=2, periodic_default=periodic)
            return centers, measures, dom
        if hasattr(first, "center") and hasattr(first, "radius") and not hasattr(first, "direction"):
            centers = np.asarray([np.asarray(f.center, dtype=np.float64) for f in items], dtype=np.float64)
            d = centers.shape[1]
            radii = np.asarray([float(f.radius) for f in items], dtype=np.float64)
            measures = math.pi * radii ** 2 if d == 2 else (4.0 / 3.0) * math.pi * radii ** 3
            dom = _extract_domain_info(domain, dimension=d, periodic_default=periodic)
            return centers, measures, dom
        if hasattr(first, "midpoint") and (hasattr(first, "radius") or hasattr(first, "section")):
            centers = np.asarray([np.asarray(c.midpoint, dtype=np.float64)[:3] for c in items], dtype=np.float64)
            measures = np.asarray([_cylinder_volume(c) for c in items], dtype=np.float64)
            dom = _extract_domain_info(domain, dimension=3, periodic_default=periodic)
            return centers, measures, dom
        if hasattr(first, "reference_point") or hasattr(first, "tiled_segments"):
            dom = _extract_domain_info(domain, dimension=3, periodic_default=periodic)
            centers = np.asarray([_laminate_fiber_center(f, dom) for f in items], dtype=np.float64)
            measures = np.asarray([_cylinder_volume(f) for f in items], dtype=np.float64)
            return centers, measures, dom
        if hasattr(first, "position") and hasattr(first, "shape"):
            centers = np.asarray([np.asarray(p.position, dtype=np.float64)[:3] for p in items], dtype=np.float64)
            measures = np.asarray([_particle_volume(p) for p in items], dtype=np.float64)
            dom = _extract_domain_info(domain, dimension=3, periodic_default=periodic)
            return centers, measures, dom

    raise ValueError(
        "compute_voronoi_local_vf requires an RVE object, a sequence of inclusions + domain, "
        f"or a (centers, radii) tuple + domain; got {type(inclusions_or_rve).__name__}."
    )


# ---------------------------------------------------------------------------
# 2D Voronoi helpers
# ---------------------------------------------------------------------------


def _order_and_dedup_polygon_2d(verts: np.ndarray, tol: float = 1e-12) -> np.ndarray:
    """Sort 2D convex polygon vertices CCW around centroid and drop duplicate points."""
    pts = np.asarray(verts, dtype=np.float64)
    if pts.shape[0] <= 2:
        return pts
    cx, cy = float(np.mean(pts[:, 0])), float(np.mean(pts[:, 1]))
    angles = np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx)
    ordered = pts[np.argsort(angles)]

    scale = max(float(np.max(np.linalg.norm(ordered - np.array([cx, cy]), axis=1))), 1.0)
    eps = tol * scale
    cleaned: List[np.ndarray] = [ordered[0]]
    for pt in ordered[1:]:
        if float(np.linalg.norm(pt - cleaned[-1])) > eps:
            cleaned.append(pt)
    if len(cleaned) > 1 and float(np.linalg.norm(cleaned[-1] - cleaned[0])) <= eps:
        cleaned.pop()
    return np.asarray(cleaned, dtype=np.float64)


def _clip_polygon_halfspace_2d(
    poly: np.ndarray, point_on_line: np.ndarray, outward_normal: np.ndarray
) -> np.ndarray:
    """Exact Sutherland-Hodgman clip of CCW polygon ``poly`` to ``(x - p) . n <= 0``."""
    if poly.shape[0] == 0:
        return poly
    signed = (poly - point_on_line[np.newaxis, :]) @ outward_normal
    scale = max(float(np.max(np.abs(signed))), 1.0)
    eps = 1e-13 * scale
    inside = signed <= eps
    if np.all(inside):
        return poly
    if not np.any(inside):
        return np.empty((0, 2), dtype=np.float64)

    out: List[np.ndarray] = []
    n = poly.shape[0]
    for i in range(n):
        j = (i + 1) % n
        pi, pj = poly[i], poly[j]
        si, sj = float(signed[i]), float(signed[j])
        in_i = si <= eps
        in_j = sj <= eps
        if in_i:
            out.append(pi)
        if in_i != in_j:
            denom = si - sj
            if abs(denom) > 1e-30:
                t = si / denom
                t = max(0.0, min(1.0, t))
                out.append(pi + t * (pj - pi))
    if not out:
        return np.empty((0, 2), dtype=np.float64)
    return np.asarray(out, dtype=np.float64)


def _voronoi_2d_periodic(
    centers: np.ndarray, dom: _DomainInfo
) -> Tuple[np.ndarray, List[np.ndarray]]:
    """Exact 2D periodic Voronoi cells for rectangular or hexagonal 2-basis-vector domains."""
    n = centers.shape[0]
    pts = dom.wrap_points(centers)

    # For axis-aligned rectangular periodic domains, 3x3 tiling is mathematically exact.
    # For hexagonal 2-basis-vector periodic domains, 2-ring m,n in {-2..2} guarantees exactness
    # even for N=1 or extreme corner placements.
    max_img = 1 if dom.is_box else 2
    nonzero_shifts = dom.get_lattice_shifts(periodic=True, max_image=max_img, include_zero=False)
    all_shifts = np.vstack([np.zeros((1, 2), dtype=np.float64), nonzero_shifts])

    tiled = np.vstack([pts + s[np.newaxis, :] for s in all_shifts])
    vor = Voronoi(tiled)

    areas = np.empty(n, dtype=np.float64)
    cells: List[np.ndarray] = []
    for i in range(n):
        reg_idx = vor.point_region[i]
        reg = vor.regions[reg_idx]
        if not reg or -1 in reg:
            raise RuntimeError(
                f"Periodic 2D Voronoi cell {i} was unbounded; check domain periodicity or duplicate points."
            )
        verts = _order_and_dedup_polygon_2d(vor.vertices[reg])
        areas[i] = _polygon_area_2d(verts)
        cells.append(verts)
    return areas, cells


def _voronoi_2d_clipped(
    centers: np.ndarray, dom: _DomainInfo, *, periodic: bool
) -> Tuple[np.ndarray, List[np.ndarray]]:
    """Exact 2D Voronoi cells clipped to a finite or partially-periodic convex 2D polygon."""
    n = centers.shape[0]
    if dom.vertices_2d is None:
        x0, y0 = float(dom.origin[0]), float(dom.origin[1])
        lx, ly = float(dom.dims[0]), float(dom.dims[1])
        base_poly = np.array(
            [[x0, y0], [x0 + lx, y0], [x0 + lx, y0 + ly], [x0, y0 + ly]],
            dtype=np.float64,
        )
    else:
        base_poly = dom.vertices_2d.copy()

    pts = dom.wrap_points(centers) if (periodic and dom.any_periodic) else centers.copy()
    if periodic and dom.any_periodic:
        shifts = dom.get_lattice_shifts(periodic=True, max_image=1, include_zero=True)
    else:
        shifts = np.zeros((1, 2), dtype=np.float64)

    # All candidate generator copies
    all_sites = np.vstack([pts + s[np.newaxis, :] for s in shifts])
    scale = max(float(np.linalg.norm(dom.dims)), 1.0)

    areas = np.empty(n, dtype=np.float64)
    cells: List[np.ndarray] = []

    for i in range(n):
        pi = pts[i]
        poly = base_poly.copy()
        diff = all_sites - pi[np.newaxis, :]
        dists = np.linalg.norm(diff, axis=1)
        order = np.argsort(dists)
        for idx in order:
            d_ij = float(dists[idx])
            if d_ij <= 1e-13 * scale:
                continue
            if poly.shape[0] == 0:
                break
            max_r = float(np.max(np.linalg.norm(poly - pi[np.newaxis, :], axis=1)))
            if d_ij > 2.0 * max_r + 1e-10 * scale:
                break
            qj = all_sites[idx]
            mid = 0.5 * (pi + qj)
            normal = (qj - pi) / d_ij
            poly = _clip_polygon_halfspace_2d(poly, mid, normal)

        poly = _order_and_dedup_polygon_2d(poly)
        areas[i] = _polygon_area_2d(poly) if poly.shape[0] >= 3 else 0.0
        cells.append(poly)

    return areas, cells


# ---------------------------------------------------------------------------
# 3D Voronoi helpers
# ---------------------------------------------------------------------------


def _chebyshev_interior_point_3d(halfspaces: np.ndarray) -> np.ndarray:
    """Find a strictly interior point of ``A x + b <= 0`` via Chebyshev center LP."""
    A = halfspaces[:, :3]
    b = halfspaces[:, 3]
    norms = np.linalg.norm(A, axis=1)
    # Maximize r  <=>  minimize -r  s.t.  A x + norms * r <= -b, r >= 0
    c = np.array([0.0, 0.0, 0.0, -1.0], dtype=np.float64)
    A_ub = np.column_stack([A, norms])
    b_ub = -b
    bounds = [(None, None), (None, None), (None, None), (0.0, None)]
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if not res.success or res.x is None or float(res.x[3]) <= 0.0:
        raise RuntimeError("Could not find a strictly interior point for 3D clipped Voronoi cell.")
    return np.asarray(res.x[:3], dtype=np.float64)


def _voronoi_3d_periodic_box(
    centers: np.ndarray, dom: _DomainInfo
) -> Tuple[np.ndarray, List[np.ndarray]]:
    """Exact 3D periodic Voronoi cells on an all-periodic BoxDomain3D via 3^3 tiling."""
    n = centers.shape[0]
    pts = dom.wrap_points(centers)
    nonzero_shifts = dom.get_lattice_shifts(periodic=True, max_image=1, include_zero=False)
    all_shifts = np.vstack([np.zeros((1, 3), dtype=np.float64), nonzero_shifts])
    tiled = np.vstack([pts + s[np.newaxis, :] for s in all_shifts])

    vor = Voronoi(tiled)
    volumes = np.empty(n, dtype=np.float64)
    cells: List[np.ndarray] = []
    for i in range(n):
        reg = vor.regions[vor.point_region[i]]
        if not reg or -1 in reg:
            raise RuntimeError(f"Periodic 3D Voronoi cell {i} was unbounded.")
        verts = vor.vertices[reg]
        hull = ConvexHull(verts)
        volumes[i] = float(hull.volume)
        cells.append(verts[hull.vertices].copy())
    return volumes, cells


def _voronoi_3d_box_mirror_or_clip(
    centers: np.ndarray, dom: _DomainInfo, *, periodic: bool
) -> Tuple[np.ndarray, List[np.ndarray]]:
    """Exact 3D Voronoi cells for finite or partially-periodic 3D box/prism domains."""
    n = centers.shape[0]
    pts = dom.wrap_points(centers) if (periodic and dom.any_periodic) else centers.copy()
    scale = max(float(np.linalg.norm(dom.dims)), 1.0)

    # Fast exact path for axis-aligned boxes when all points are strictly interior to finite faces:
    # reflect across finite axes and translate across periodic axes (exact Coxeter image tiling!).
    if dom.is_box:
        eff_periodic = tuple(periodic and dom.periodic_axes[a] for a in range(3))
        strictly_interior = True
        for a in range(3):
            if not eff_periodic[a]:
                lo = float(dom.origin[a])
                hi = lo + float(dom.dims[a])
                margin = 1e-8 * float(dom.dims[a])
                if np.any(pts[:, a] <= lo + margin) or np.any(pts[:, a] >= hi - margin):
                    strictly_interior = False
                    break

        if strictly_interior:
            tiled_chunks: List[np.ndarray] = [pts]
            for sx in (-1, 0, 1):
                for sy in (-1, 0, 1):
                    for sz in (-1, 0, 1):
                        if sx == 0 and sy == 0 and sz == 0:
                            continue
                        img = pts.copy()
                        for a, s_val in enumerate((sx, sy, sz)):
                            if s_val == 0:
                                continue
                            lo = float(dom.origin[a])
                            L = float(dom.dims[a])
                            if eff_periodic[a]:
                                img[:, a] = img[:, a] + s_val * L
                            else:
                                # Mirror across lo (s_val == -1) or lo + L (s_val == +1)
                                wall = lo if s_val == -1 else (lo + L)
                                img[:, a] = 2.0 * wall - img[:, a]
                        tiled_chunks.append(img)

            tiled = np.vstack(tiled_chunks)
            vor = Voronoi(tiled)
            volumes = np.empty(n, dtype=np.float64)
            cells: List[np.ndarray] = []
            ok = True
            for i in range(n):
                reg = vor.regions[vor.point_region[i]]
                if not reg or -1 in reg or len(reg) < 4:
                    ok = False
                    break
                verts = vor.vertices[reg]
                hull = ConvexHull(verts)
                volumes[i] = float(hull.volume)
                cells.append(verts[hull.vertices].copy())
            if ok:
                return volumes, cells

    # General exact fallback: HalfspaceIntersection against domain walls + Voronoi bisectors
    dom_hs_list: List[np.ndarray] = []
    if dom.is_box:
        for a in range(3):
            if not (periodic and dom.periodic_axes[a]):
                n_lo = np.zeros(3, dtype=np.float64)
                n_lo[a] = -1.0
                dom_hs_list.append(np.append(n_lo, float(dom.origin[a])))
                n_hi = np.zeros(3, dtype=np.float64)
                n_hi[a] = 1.0
                dom_hs_list.append(np.append(n_hi, -(float(dom.origin[a]) + float(dom.dims[a]))))
    elif dom.prism_domain is not None:
        # Non-periodic z faces + non-periodic 2D edges
        if not (periodic and dom.periodic_axes[2]):
            dom_hs_list.append(np.array([0.0, 0.0, -1.0, float(dom.origin[2])], dtype=np.float64))
            dom_hs_list.append(
                np.array([0.0, 0.0, 1.0, -(float(dom.origin[2]) + float(dom.dims[2]))], dtype=np.float64)
            )
        for b in dom.boundaries_2d or []:
            if not (periodic and getattr(b, "type", None) is not None and b.type.name == "PERIODIC"):
                inward = np.asarray(b.get_move_vector(), dtype=np.float64)[:2]
                outward = -inward
                p0 = np.asarray(b.points[0], dtype=np.float64)[:2]
                dom_hs_list.append(
                    np.array([outward[0], outward[1], 0.0, -float(np.dot(outward, p0))], dtype=np.float64)
                )

    shifts = (
        dom.get_lattice_shifts(periodic=True, max_image=1, include_zero=True)
        if (periodic and dom.any_periodic)
        else np.zeros((1, 3), dtype=np.float64)
    )
    all_sites = np.vstack([pts + s[np.newaxis, :] for s in shifts])

    volumes = np.empty(n, dtype=np.float64)
    cells = []
    for i in range(n):
        pi = pts[i]
        hs_rows = list(dom_hs_list)
        diff = all_sites - pi[np.newaxis, :]
        dists = np.linalg.norm(diff, axis=1)
        order = np.argsort(dists)
        for idx in order:
            d_ij = float(dists[idx])
            if d_ij <= 1e-13 * scale:
                continue
            qj = all_sites[idx]
            normal = (qj - pi) / d_ij
            mid = 0.5 * (pi + qj)
            hs_rows.append(np.append(normal, -float(np.dot(normal, mid))))

        hs = np.asarray(hs_rows, dtype=np.float64)
        # Use pi if strictly feasible, else compute exact Chebyshev center
        vals = hs[:, :3] @ pi + hs[:, 3]
        if float(np.max(vals)) < -1e-9 * scale:
            interior = pi
        else:
            interior = _chebyshev_interior_point_3d(hs)

        hsi = HalfspaceIntersection(hs, interior)
        verts = hsi.intersections
        hull = ConvexHull(verts)
        volumes[i] = float(hull.volume)
        cells.append(verts[hull.vertices].copy())

    return volumes, cells


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def compute_voronoi_local_vf(
    inclusions_or_rve: Any,
    domain: Any = None,
    *,
    periodic: bool = True,
) -> VoronoiLocalVFResult:
    """Compute Voronoi tessellation cell measures and local phase volume fractions.

    Supports 2D rectangular and hexagonal periodic domains (2-basis-vector
    tiling), 3D periodic boxes ($3^3$-tiling), and finite or partially-periodic
    clipped domains, including single-inclusion ($N = 1$) unit cells.
    """
    centers, inc_measures, dom = _extract_voronoi_inputs(
        inclusions_or_rve, domain, periodic=periodic
    )
    n, d = centers.shape
    if n < 1:
        raise ValueError("At least 1 inclusion is required for Voronoi local VF analysis.")

    # Validate no exact duplicate centers
    if n >= 2:
        pts_chk = dom.wrap_points(centers) if (periodic and dom.any_periodic) else centers
        scale = max(float(np.linalg.norm(dom.dims)), 1.0)
        # Quick pairwise check only on nearest neighbor via cKDTree
        from scipy.spatial import cKDTree

        tree = cKDTree(pts_chk)
        dd, _ = tree.query(pts_chk, k=2)
        if float(np.min(dd[:, 1])) <= 1e-12 * scale:
            raise ValueError("Duplicate inclusion centers detected; Voronoi tessellation is degenerate.")

    if d == 2:
        if periodic and dom.all_periodic:
            cell_measures, cell_vertices = _voronoi_2d_periodic(centers, dom)
        else:
            cell_measures, cell_vertices = _voronoi_2d_clipped(centers, dom, periodic=periodic)
    else:
        if periodic and dom.is_box and dom.all_periodic:
            cell_measures, cell_vertices = _voronoi_3d_periodic_box(centers, dom)
        else:
            cell_measures, cell_vertices = _voronoi_3d_box_mirror_or_clip(
                centers, dom, periodic=periodic
            )

    local_vf = np.divide(
        inc_measures,
        cell_measures,
        out=np.zeros_like(inc_measures, dtype=np.float64),
        where=cell_measures > 0.0,
    )
    total_cell = float(np.sum(cell_measures))
    global_vf = float(np.sum(inc_measures)) / dom.measure
    weighted_mean_vf = (
        float(np.sum(cell_measures * local_vf)) / total_cell if total_cell > 0.0 else 0.0
    )

    return VoronoiLocalVFResult(
        local_vf=local_vf,
        cell_measures=cell_measures,
        inclusion_measures=inc_measures,
        global_vf=global_vf,
        weighted_mean_vf=weighted_mean_vf,
        cell_vertices=cell_vertices,
        dimension=d,
    )
