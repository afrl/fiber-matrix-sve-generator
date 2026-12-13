"""Void connectivity, percolation, and periodic EDT pore-throat watershed analysis.

Pure Python + NumPy + SciPy implementation supporting 2D and 3D binary void masks,
duck-typed ``VoxelGridResult`` grids, ``VoidPackingRVE3D`` / ``HybridRVE3D``, and
sequences of ``RigidNURBSVoid3D`` with a domain.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
import heapq
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import ndimage

from fiber_matrix.analysis.spatial import _extract_domain_info


@dataclass(frozen=True)
class VoidConnectivityResult:
    """Result of periodic void connectivity, percolation, and pore-throat network analysis."""

    num_pores: int
    num_throats: int
    num_connected_components: int
    pore_centers: np.ndarray
    pore_radii: np.ndarray
    pore_volumes: np.ndarray
    edges: np.ndarray
    throat_radii: np.ndarray
    throat_areas: np.ndarray
    component_labels: np.ndarray
    component_volumes: np.ndarray
    percolates: Tuple[bool, ...]
    adjacency: Dict[int, List[int]]


# ---------------------------------------------------------------------------
# Input normalization & NURBS void rasterization
# ---------------------------------------------------------------------------


def _rasterize_nurbs_voids(
    voids: Sequence[Any],
    domain: Any,
    resolution: Sequence[int],
    periodic_axes: Optional[Sequence[bool]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Tuple[bool, bool, bool]]:
    """Rasterize a sequence of RigidNURBSVoid3D objects onto a cell-centered 3D boolean grid."""
    from fiber_matrix.generation.nurbs_collision import generalized_winding_number

    dom = _extract_domain_info(domain, dimension=3, periodic_default=True)
    res = tuple(int(r) for r in resolution)
    if len(res) != 3 or any(r < 2 for r in res):
        raise ValueError(f"resolution must be a 3-tuple of integers >= 2, got {resolution!r}.")

    p_axes = (
        tuple(bool(x) for x in periodic_axes[:3])
        if periodic_axes is not None
        else (bool(dom.periodic_axes[0]), bool(dom.periodic_axes[1]), bool(dom.periodic_axes[2]))
    )
    origin = dom.origin.copy()
    dims = dom.dims.copy()
    spacing = dims / np.asarray(res, dtype=np.float64)

    mask = np.zeros(res, dtype=bool)
    if not voids:
        return mask, origin, spacing, p_axes

    xs = origin[0] + (np.arange(res[0], dtype=np.float64) + 0.5) * spacing[0]
    ys = origin[1] + (np.arange(res[1], dtype=np.float64) + 0.5) * spacing[1]
    zs = origin[2] + (np.arange(res[2], dtype=np.float64) + 0.5) * spacing[2]

    shifts = dom.get_lattice_shifts(
        periodic=any(p_axes), max_image=1, include_zero=True
    )
    # Filter shifts to respect explicit p_axes
    if not all(p_axes):
        keep = []
        for s in shifts:
            ok = True
            for a in range(3):
                if not p_axes[a] and abs(float(s[a])) > 1e-12:
                    ok = False
                    break
            if ok:
                keep.append(s)
        shifts = np.asarray(keep, dtype=np.float64).reshape(-1, 3)

    box_min = origin
    box_max = origin + dims

    for v in voids:
        lv, lt, _ = v.shape.tessellate(num_u=16, num_v=24)
        a_min, a_max = v.get_world_aabb()
        for s in shifts:
            s_min = a_min + s
            s_max = a_max + s
            if np.any(s_max < box_min) or np.any(s_min > box_max):
                continue

            ix0 = int(np.searchsorted(xs, s_min[0], side="left"))
            ix1 = int(np.searchsorted(xs, s_max[0], side="right"))
            iy0 = int(np.searchsorted(ys, s_min[1], side="left"))
            iy1 = int(np.searchsorted(ys, s_max[1], side="right"))
            iz0 = int(np.searchsorted(zs, s_min[2], side="left"))
            iz1 = int(np.searchsorted(zs, s_max[2], side="right"))

            if ix0 >= ix1 or iy0 >= iy1 or iz0 >= iz1:
                continue

            gx, gy, gz = np.meshgrid(
                xs[ix0:ix1], ys[iy0:iy1], zs[iz0:iz1], indexing="ij"
            )
            pts = np.column_stack((gx.ravel(), gy.ravel(), gz.ravel()))
            wv = np.asarray(v.transform_points(lv, shift=s), dtype=np.float64)
            wn = generalized_winding_number(pts, wv, lt)
            inside = (wn > 0.5).reshape(ix1 - ix0, iy1 - iy0, iz1 - iz0)
            mask[ix0:ix1, iy0:iy1, iz0:iz1] |= inside

    return mask, origin, spacing, p_axes


def _extract_void_mask(
    void_source: Any,
    domain: Any,
    spacing: Any,
    periodic_axes: Optional[Sequence[bool]],
    resolution: Sequence[int],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Tuple[bool, ...]]:
    """Normalize input into ``(mask, origin, spacing, periodic_axes)``."""
    # Case 1: Duck-typed VoxelGridResult
    if hasattr(void_source, "phase_id") and hasattr(void_source, "spacing"):
        phase_id = np.asarray(void_source.phase_id)
        phase_map = getattr(void_source, "phase_map", {}) or {}
        void_ids = [
            int(k) for k, name in phase_map.items() if str(name).strip().lower() == "void"
        ]
        if void_ids:
            mask = np.isin(phase_id, void_ids)
        elif hasattr(void_source, "phase_fractions") and isinstance(void_source.phase_fractions, dict):
            vf_dict = void_source.phase_fractions
            vf_key = next((k for k in vf_dict if str(k).strip().lower() == "void"), None)
            if vf_key is not None:
                mask = np.asarray(vf_dict[vf_key], dtype=np.float64) >= 0.5
            else:
                mask = phase_id == 4
        else:
            mask = phase_id == 4

        ndim = mask.ndim
        sp = (
            _normalize_spacing(spacing, ndim)
            if spacing is not None
            else np.asarray(void_source.spacing, dtype=np.float64).ravel()[:ndim]
        )
        orig = np.asarray(
            getattr(void_source, "origin", np.zeros(ndim, dtype=np.float64)),
            dtype=np.float64,
        ).ravel()[:ndim]
        if periodic_axes is not None:
            p_axes = tuple(bool(x) for x in periodic_axes[:ndim])
        else:
            vg_pa = getattr(void_source, "periodic_axes", (True,) * ndim)
            p_axes = tuple(bool(x) for x in vg_pa[:ndim])
        return mask.astype(bool), orig, sp, p_axes

    # Case 2: VoidPackingRVE3D / HybridRVE3D (has .voids and .domain)
    if hasattr(void_source, "voids") and hasattr(void_source, "domain"):
        dom_obj = domain if domain is not None else void_source.domain
        if dom_obj is None:
            raise ValueError("domain must be provided when RVE.domain is None.")
        mask, orig, sp, p_axes = _rasterize_nurbs_voids(
            list(void_source.voids), dom_obj, resolution, periodic_axes
        )
        if spacing is not None:
            sp = _normalize_spacing(spacing, 3)
        return mask, orig, sp, p_axes

    # Case 3: Sequence of RigidNURBSVoid3D objects
    if (
        isinstance(void_source, Sequence)
        and not isinstance(void_source, (str, bytes, np.ndarray))
        and len(void_source) > 0
        and hasattr(void_source[0], "shape")
        and hasattr(void_source[0], "position")
    ):
        if domain is None:
            raise ValueError("domain must be provided when passing a sequence of RigidNURBSVoid3D.")
        mask, orig, sp, p_axes = _rasterize_nurbs_voids(
            list(void_source), domain, resolution, periodic_axes
        )
        if spacing is not None:
            sp = _normalize_spacing(spacing, 3)
        return mask, orig, sp, p_axes

    # Case 4: Binary/boolean ndarray (2D or 3D)
    arr = np.asarray(void_source)
    if arr.ndim not in (2, 3):
        raise ValueError(f"Void mask must be a 2D or 3D array, got shape {arr.shape}.")
    mask = arr.astype(bool)
    ndim = mask.ndim

    if domain is not None:
        dom = _extract_domain_info(domain, dimension=ndim, periodic_default=True)
        orig = dom.origin[:ndim].copy()
        sp = (
            _normalize_spacing(spacing, ndim)
            if spacing is not None
            else dom.dims[:ndim] / np.asarray(mask.shape, dtype=np.float64)
        )
        p_axes = (
            tuple(bool(x) for x in periodic_axes[:ndim])
            if periodic_axes is not None
            else tuple(bool(x) for x in dom.periodic_axes[:ndim])
        )
    else:
        orig = np.zeros(ndim, dtype=np.float64)
        sp = _normalize_spacing(spacing, ndim) if spacing is not None else np.ones(ndim, dtype=np.float64)
        p_axes = (
            tuple(bool(x) for x in periodic_axes[:ndim])
            if periodic_axes is not None
            else (True,) * ndim
        )

    return mask, orig, sp, p_axes


def _normalize_spacing(spacing: Any, ndim: int) -> np.ndarray:
    arr = np.asarray(spacing, dtype=np.float64)
    if arr.ndim == 0:
        val = float(arr)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"spacing must be positive and finite, got {spacing!r}.")
        return np.full(ndim, val, dtype=np.float64)
    flat = arr.ravel()
    if flat.shape[0] < ndim or np.any(flat[:ndim] <= 0.0) or not np.all(np.isfinite(flat[:ndim])):
        raise ValueError(f"spacing must contain {ndim} positive finite values, got {spacing!r}.")
    return flat[:ndim].copy()


# ---------------------------------------------------------------------------
# Periodic connected components & exact winding-number percolation check
# ---------------------------------------------------------------------------


def _periodic_connected_components_and_percolation(
    mask: np.ndarray, periodic_axes: Tuple[bool, ...]
) -> Tuple[np.ndarray, int, Tuple[bool, ...]]:
    """Find periodic connected components and exact winding-number percolation flags.

    Uses ``scipy.ndimage.label`` for fast non-periodic region labeling followed by
    exact region-graph BFS with lattice-shift winding-number cycle detection along
    periodic axes and face-to-face spanning detection along non-periodic axes.

    Returns ``(comp_grid, num_components, percolates)`` where ``comp_grid`` is
    ``-1`` on solid voxels and ``0 .. num_components - 1`` on void voxels.
    """
    ndim = mask.ndim
    struct = ndimage.generate_binary_structure(ndim, 1)  # 4-conn (2D) / 6-conn (3D)
    raw_labels, n_raw = ndimage.label(mask, structure=struct)

    if n_raw == 0:
        return np.full(mask.shape, -1, dtype=np.int32), 0, (False,) * ndim

    # Build directed multigraph on raw labels 1..n_raw from periodic face crossings
    adj: Dict[int, List[Tuple[int, Tuple[int, ...]]]] = {r: [] for r in range(1, n_raw + 1)}

    for a in range(ndim):
        if not periodic_axes[a]:
            continue
        sl_hi = [slice(None)] * ndim
        sl_lo = [slice(None)] * ndim
        sl_hi[a] = -1
        sl_lo[a] = 0
        hi_face = raw_labels[tuple(sl_hi)]
        lo_face = raw_labels[tuple(sl_lo)]
        both = (hi_face > 0) & (lo_face > 0)
        if not np.any(both):
            continue
        pairs = np.unique(
            np.column_stack((hi_face[both], lo_face[both])), axis=0
        )
        pos_shift = tuple(1 if ax == a else 0 for ax in range(ndim))
        neg_shift = tuple(-1 if ax == a else 0 for ax in range(ndim))
        for u_val, v_val in pairs:
            u = int(u_val)
            v = int(v_val)
            adj[u].append((v, pos_shift))
            adj[v].append((u, neg_shift))

    # Track non-periodic face contacts per raw region
    touches_lo = [np.zeros(n_raw + 1, dtype=bool) for _ in range(ndim)]
    touches_hi = [np.zeros(n_raw + 1, dtype=bool) for _ in range(ndim)]
    for a in range(ndim):
        if periodic_axes[a]:
            continue
        sl_lo = [slice(None)] * ndim
        sl_hi = [slice(None)] * ndim
        sl_lo[a] = 0
        sl_hi[a] = -1
        lo_vals = raw_labels[tuple(sl_lo)]
        hi_vals = raw_labels[tuple(sl_hi)]
        lo_u = np.unique(lo_vals[lo_vals > 0])
        hi_u = np.unique(hi_vals[hi_vals > 0])
        touches_lo[a][lo_u] = True
        touches_hi[a][hi_u] = True

    region_to_comp = np.full(n_raw + 1, -1, dtype=np.int32)
    region_shift: Dict[int, Tuple[int, ...]] = {}
    percolates = [False] * ndim
    zero_shift = (0,) * ndim
    comp_id = 0

    for start in range(1, n_raw + 1):
        if region_to_comp[start] != -1:
            continue
        queue: deque[int] = deque([start])
        region_to_comp[start] = comp_id
        region_shift[start] = zero_shift
        comp_lo = [bool(touches_lo[a][start]) for a in range(ndim)]
        comp_hi = [bool(touches_hi[a][start]) for a in range(ndim)]

        while queue:
            u = queue.popleft()
            su = region_shift[u]
            for v, delta in adj[u]:
                cand_shift = tuple(su[ax] + delta[ax] for ax in range(ndim))
                if region_to_comp[v] == -1:
                    region_to_comp[v] = comp_id
                    region_shift[v] = cand_shift
                    for a in range(ndim):
                        if not periodic_axes[a]:
                            comp_lo[a] = comp_lo[a] or bool(touches_lo[a][v])
                            comp_hi[a] = comp_hi[a] or bool(touches_hi[a][v])
                    queue.append(v)
                else:
                    sv = region_shift[v]
                    for a in range(ndim):
                        if periodic_axes[a] and (cand_shift[a] - sv[a]) != 0:
                            percolates[a] = True

        for a in range(ndim):
            if not periodic_axes[a] and comp_lo[a] and comp_hi[a]:
                percolates[a] = True

        comp_id += 1

    comp_grid = np.full(mask.shape, -1, dtype=np.int32)
    comp_grid[mask] = region_to_comp[raw_labels[mask]]
    return comp_grid, comp_id, tuple(percolates)


# ---------------------------------------------------------------------------
# Periodic EDT, Peak Detection, Primary-Grid Modulo Watershed & Throat Graph
# ---------------------------------------------------------------------------


def _periodic_edt(
    mask: np.ndarray, spacing: np.ndarray, periodic_axes: Tuple[bool, ...]
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact periodic Euclidean distance transform in physical & voxel units."""
    ndim = mask.ndim
    shape = mask.shape
    pad_widths = tuple(
        (shape[a] // 2, shape[a] // 2) if periodic_axes[a] else (0, 0)
        for a in range(ndim)
    )
    padded = mask
    for a in range(ndim):
        if pad_widths[a][0] > 0:
            pw = [(0, 0)] * ndim
            pw[a] = pad_widths[a]
            padded = np.pad(padded, pw, mode="wrap")

    slices = tuple(
        slice(pad_widths[a][0], pad_widths[a][0] + shape[a]) for a in range(ndim)
    )
    edt_phys = ndimage.distance_transform_edt(padded, sampling=tuple(float(s) for s in spacing))[slices]
    edt_vox = ndimage.distance_transform_edt(padded)[slices]
    return edt_phys.astype(np.float64), edt_vox.astype(np.float64)


def _periodic_circular_mean(
    coords: np.ndarray, shape: Tuple[int, ...], periodic_axes: Tuple[bool, ...]
) -> np.ndarray:
    """Compute mean voxel index coordinate respecting periodic wrap along periodic axes."""
    ndim = coords.shape[1]
    out = np.empty(ndim, dtype=np.float64)
    for a in range(ndim):
        vals = coords[:, a].astype(np.float64)
        if periodic_axes[a]:
            n_a = float(shape[a])
            angles = (2.0 * math.pi / n_a) * vals
            s_mean = float(np.mean(np.sin(angles)))
            c_mean = float(np.mean(np.cos(angles)))
            if abs(s_mean) < 1e-12 and abs(c_mean) < 1e-12:
                out[a] = float(vals[0])
            else:
                ang = math.atan2(s_mean, c_mean)
                if ang < 0.0:
                    ang += 2.0 * math.pi
                out[a] = (ang / (2.0 * math.pi)) * n_a
        else:
            out[a] = float(np.mean(vals))
    return out


def _detect_pore_seeds(
    mask: np.ndarray,
    edt_phys: np.ndarray,
    edt_vox: np.ndarray,
    comp_grid: np.ndarray,
    num_components: int,
    spacing: np.ndarray,
    periodic_axes: Tuple[bool, ...],
    min_pore_radius_voxels: float,
) -> List[np.ndarray]:
    """Detect non-redundant local EDT maxima strictly on the primary grid.

    Returns a list of seed coordinate arrays (each shape ``(K_p, d)`` int64) — one
    per pore — ensuring every connected component has at least one seed and no
    periodic-boundary double-counting occurs.
    """
    ndim = mask.ndim
    shape = mask.shape
    min_sp = float(np.min(spacing))

    # Local maximum filter with per-axis wrap/nearest boundary mode
    modes = tuple("wrap" if p else "nearest" for p in periodic_axes)
    local_max = ndimage.maximum_filter(edt_phys, size=3, mode=modes)

    tol = 1e-9 * max(min_sp, 1.0)
    is_peak = mask & (edt_phys >= local_max - tol) & (edt_vox >= float(min_pore_radius_voxels))

    # Group connected plateau voxels (full 8-/26-connectivity) with periodic wrap!
    full_struct = np.ones((3,) * ndim, dtype=int)
    raw_peaks, n_raw_peaks = ndimage.label(is_peak, structure=full_struct)

    # Precompute 8- (2D) or 26- (3D) neighbor offset tuples excluding zero
    if ndim == 2:
        nb_offsets = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if not (dx == 0 and dy == 0)]
    else:
        nb_offsets = [
            (dx, dy, dz)
            for dx in (-1, 0, 1)
            for dy in (-1, 0, 1)
            for dz in (-1, 0, 1)
            if not (dx == 0 and dy == 0 and dz == 0)
        ]

    # Merge plateau pieces that wrap across periodic boundaries using full
    # 8-connectivity (2D) / 26-connectivity (3D) consistent with internal labeling
    # and the regional-maximum check (covering faces, edges, and corners).
    parent = list(range(n_raw_peaks + 1))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(x: int, y: int) -> None:
        rx, ry = _find(x), _find(y)
        if rx != ry:
            parent[max(rx, ry)] = min(rx, ry)

    peak_coords = np.argwhere(raw_peaks > 0) if n_raw_peaks > 0 else np.empty((0, ndim), dtype=np.int64)
    peak_raw_ids = raw_peaks[tuple(peak_coords.T)] if n_raw_peaks > 0 else np.empty((0,), dtype=np.int32)

    if n_raw_peaks > 0 and any(periodic_axes):
        on_per_boundary = np.zeros(peak_coords.shape[0], dtype=bool)
        for a in range(ndim):
            if periodic_axes[a]:
                on_per_boundary |= (peak_coords[:, a] == 0) | (peak_coords[:, a] == shape[a] - 1)
        b_coords = peak_coords[on_per_boundary]
        b_rids = peak_raw_ids[on_per_boundary]
        for coord, rid_val in zip(b_coords, b_rids):
            rid = int(rid_val)
            pt = tuple(int(v) for v in coord)
            for off in nb_offsets:
                nb = []
                valid_nb = True
                wrapped = False
                for a in range(ndim):
                    ca = pt[a] + off[a]
                    if ca < 0 or ca >= shape[a]:
                        if periodic_axes[a]:
                            ca %= shape[a]
                            wrapped = True
                        else:
                            valid_nb = False
                            break
                    nb.append(ca)
                if not valid_nb or not wrapped:
                    continue
                nb_rid = int(raw_peaks[tuple(nb)])
                if nb_rid > 0 and nb_rid != rid:
                    _union(rid, nb_rid)

    # Collect plateau voxel groups and retain ONLY strict regional maxima:
    # A connected plateau P of constant height v in is_peak is a strict regional
    # maximum iff every external 8-/26-neighbor q not in P satisfies edt[q] < v - tol.
    # This cleanly rejects flat saddle plateaus along cylindrical throats while keeping
    # true pore peaks and uniform closed-loop periodic channels.
    plateau_groups: Dict[int, List[np.ndarray]] = {}
    if n_raw_peaks > 0:
        for coord, rid in zip(peak_coords, peak_raw_ids):
            root = _find(int(rid))
            plateau_groups.setdefault(root, []).append(coord)

    # Build candidate list: (max_edt, center_phys, comp_id, coords_arr)
    dims_phys = np.asarray(shape, dtype=np.float64) * spacing
    candidates: List[Tuple[float, np.ndarray, int, np.ndarray]] = []
    for coord_list in plateau_groups.values():
        c_arr = np.asarray(coord_list, dtype=np.int64)
        vals = edt_phys[tuple(c_arr.T)]
        max_val = float(np.max(vals))
        # Keep only highest voxels on the plateau
        top_coords = c_arr[vals >= max_val - tol]
        top_set = {tuple(int(v) for v in row) for row in top_coords}

        # Exact strict regional maximum test against all external neighbors
        is_regional_max = True
        for pt in top_set:
            for off in nb_offsets:
                nb = []
                valid_nb = True
                for a in range(ndim):
                    ca = pt[a] + off[a]
                    if ca < 0 or ca >= shape[a]:
                        if periodic_axes[a]:
                            ca %= shape[a]
                        else:
                            valid_nb = False
                            break
                    nb.append(ca)
                if not valid_nb:
                    continue
                nb_t = tuple(nb)
                if nb_t in top_set:
                    continue
                if float(edt_phys[nb_t]) >= max_val - tol:
                    is_regional_max = False
                    break
            if not is_regional_max:
                break

        if not is_regional_max:
            continue

        mean_idx = _periodic_circular_mean(top_coords, shape, periodic_axes)
        center_phys = (mean_idx + 0.5) * spacing
        cc = int(comp_grid[tuple(top_coords[0])])
        candidates.append((max_val, center_phys, cc, top_coords))

    # Sort descending by EDT radius
    candidates.sort(key=lambda item: item[0], reverse=True)

    # Inscribed-sphere peak suppression within same connected component
    accepted_seeds: List[np.ndarray] = []
    accepted_meta: List[Tuple[float, np.ndarray, int]] = []  # (radius, center_phys, comp_id)
    comp_has_seed = np.zeros(num_components, dtype=bool)

    for r_c, x_c, cc_c, coords_c in candidates:
        suppressed = False
        for r_a, x_a, cc_a in accepted_meta:
            if cc_a != cc_c:
                continue
            delta = x_c - x_a
            for a in range(ndim):
                if periodic_axes[a]:
                    delta[a] -= dims_phys[a] * round(delta[a] / dims_phys[a])
            dist = float(np.linalg.norm(delta))
            if dist < 0.75 * r_a:
                suppressed = True
                break
        if not suppressed:
            accepted_seeds.append(coords_c)
            accepted_meta.append((r_c, x_c, cc_c))
            comp_has_seed[cc_c] = True

    # Guarantee at least one seed per connected component
    for cc in range(num_components):
        if comp_has_seed[cc]:
            continue
        cc_coords = np.argwhere(comp_grid == cc)
        if cc_coords.shape[0] == 0:
            continue
        vals = edt_phys[tuple(cc_coords.T)]
        max_val = float(np.max(vals))
        top_coords = cc_coords[vals >= max_val - tol]
        accepted_seeds.append(top_coords)
        comp_has_seed[cc] = True

    return accepted_seeds


def _priority_flood_watershed_primary(
    mask: np.ndarray,
    edt_phys: np.ndarray,
    seeds: List[np.ndarray],
    periodic_axes: Tuple[bool, ...],
) -> np.ndarray:
    """Run exact priority-flood watershed on the primary grid with modulo neighbor indexing."""
    ndim = mask.ndim
    shape = mask.shape
    mask_flat = mask.ravel()
    edt_flat = edt_phys.ravel()
    basin_flat = np.full(mask_flat.size, -1, dtype=np.int32)

    if ndim == 2:
        nx, ny = shape
        px, py = periodic_axes
        heap: List[Tuple[float, int, int]] = []
        for p_id, coord_arr in enumerate(seeds):
            for c in coord_arr:
                idx = int(c[0]) * ny + int(c[1])
                if basin_flat[idx] == -1:
                    basin_flat[idx] = p_id
                    heapq.heappush(heap, (-float(edt_flat[idx]), p_id, idx))

        while heap:
            _, p_id, idx = heapq.heappop(heap)
            ix, iy = divmod(idx, ny)

            # x - 1
            if ix > 0:
                nb = idx - ny
                if mask_flat[nb] and basin_flat[nb] == -1:
                    basin_flat[nb] = p_id
                    heapq.heappush(heap, (-float(edt_flat[nb]), p_id, nb))
            elif px:
                nb = (nx - 1) * ny + iy
                if mask_flat[nb] and basin_flat[nb] == -1:
                    basin_flat[nb] = p_id
                    heapq.heappush(heap, (-float(edt_flat[nb]), p_id, nb))

            # x + 1
            if ix + 1 < nx:
                nb = idx + ny
                if mask_flat[nb] and basin_flat[nb] == -1:
                    basin_flat[nb] = p_id
                    heapq.heappush(heap, (-float(edt_flat[nb]), p_id, nb))
            elif px:
                nb = iy
                if mask_flat[nb] and basin_flat[nb] == -1:
                    basin_flat[nb] = p_id
                    heapq.heappush(heap, (-float(edt_flat[nb]), p_id, nb))

            # y - 1
            if iy > 0:
                nb = idx - 1
                if mask_flat[nb] and basin_flat[nb] == -1:
                    basin_flat[nb] = p_id
                    heapq.heappush(heap, (-float(edt_flat[nb]), p_id, nb))
            elif py:
                nb = idx + (ny - 1)
                if mask_flat[nb] and basin_flat[nb] == -1:
                    basin_flat[nb] = p_id
                    heapq.heappush(heap, (-float(edt_flat[nb]), p_id, nb))

            # y + 1
            if iy + 1 < ny:
                nb = idx + 1
                if mask_flat[nb] and basin_flat[nb] == -1:
                    basin_flat[nb] = p_id
                    heapq.heappush(heap, (-float(edt_flat[nb]), p_id, nb))
            elif py:
                nb = idx - (ny - 1)
                if mask_flat[nb] and basin_flat[nb] == -1:
                    basin_flat[nb] = p_id
                    heapq.heappush(heap, (-float(edt_flat[nb]), p_id, nb))

        return basin_flat.reshape(shape)

    # 3D fast flat-index priority flood
    nx, ny, nz = shape
    nyz = ny * nz
    px, py, pz = periodic_axes
    heap3: List[Tuple[float, int, int]] = []
    for p_id, coord_arr in enumerate(seeds):
        for c in coord_arr:
            idx = int(c[0]) * nyz + int(c[1]) * nz + int(c[2])
            if basin_flat[idx] == -1:
                basin_flat[idx] = p_id
                heapq.heappush(heap3, (-float(edt_flat[idx]), p_id, idx))

    while heap3:
        _, p_id, idx = heapq.heappop(heap3)
        ix, rem = divmod(idx, nyz)
        iy, iz = divmod(rem, nz)

        # x - 1
        if ix > 0:
            nb = idx - nyz
            if mask_flat[nb] and basin_flat[nb] == -1:
                basin_flat[nb] = p_id
                heapq.heappush(heap3, (-float(edt_flat[nb]), p_id, nb))
        elif px:
            nb = (nx - 1) * nyz + rem
            if mask_flat[nb] and basin_flat[nb] == -1:
                basin_flat[nb] = p_id
                heapq.heappush(heap3, (-float(edt_flat[nb]), p_id, nb))

        # x + 1
        if ix + 1 < nx:
            nb = idx + nyz
            if mask_flat[nb] and basin_flat[nb] == -1:
                basin_flat[nb] = p_id
                heapq.heappush(heap3, (-float(edt_flat[nb]), p_id, nb))
        elif px:
            nb = rem
            if mask_flat[nb] and basin_flat[nb] == -1:
                basin_flat[nb] = p_id
                heapq.heappush(heap3, (-float(edt_flat[nb]), p_id, nb))

        # y - 1
        if iy > 0:
            nb = idx - nz
            if mask_flat[nb] and basin_flat[nb] == -1:
                basin_flat[nb] = p_id
                heapq.heappush(heap3, (-float(edt_flat[nb]), p_id, nb))
        elif py:
            nb = idx + (ny - 1) * nz
            if mask_flat[nb] and basin_flat[nb] == -1:
                basin_flat[nb] = p_id
                heapq.heappush(heap3, (-float(edt_flat[nb]), p_id, nb))

        # y + 1
        if iy + 1 < ny:
            nb = idx + nz
            if mask_flat[nb] and basin_flat[nb] == -1:
                basin_flat[nb] = p_id
                heapq.heappush(heap3, (-float(edt_flat[nb]), p_id, nb))
        elif py:
            nb = idx - (ny - 1) * nz
            if mask_flat[nb] and basin_flat[nb] == -1:
                basin_flat[nb] = p_id
                heapq.heappush(heap3, (-float(edt_flat[nb]), p_id, nb))

        # z - 1
        if iz > 0:
            nb = idx - 1
            if mask_flat[nb] and basin_flat[nb] == -1:
                basin_flat[nb] = p_id
                heapq.heappush(heap3, (-float(edt_flat[nb]), p_id, nb))
        elif pz:
            nb = idx + (nz - 1)
            if mask_flat[nb] and basin_flat[nb] == -1:
                basin_flat[nb] = p_id
                heapq.heappush(heap3, (-float(edt_flat[nb]), p_id, nb))

        # z + 1
        if iz + 1 < nz:
            nb = idx + 1
            if mask_flat[nb] and basin_flat[nb] == -1:
                basin_flat[nb] = p_id
                heapq.heappush(heap3, (-float(edt_flat[nb]), p_id, nb))
        elif pz:
            nb = idx - (nz - 1)
            if mask_flat[nb] and basin_flat[nb] == -1:
                basin_flat[nb] = p_id
                heapq.heappush(heap3, (-float(edt_flat[nb]), p_id, nb))

    return basin_flat.reshape(shape)


def _extract_throats(
    basin: np.ndarray,
    edt_phys: np.ndarray,
    spacing: np.ndarray,
    periodic_axes: Tuple[bool, ...],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract unique throat edges ``(u < v)``, throat radii, and throat areas on primary grid."""
    ndim = basin.ndim
    throat_max_r: Dict[Tuple[int, int], float] = {}
    throat_area: Dict[Tuple[int, int], float] = {}

    for a in range(ndim):
        face_measure = 1.0
        for b in range(ndim):
            if b != a:
                face_measure *= float(spacing[b])

        if periodic_axes[a]:
            b0 = basin
            b1 = np.roll(basin, -1, axis=a)
            e0 = edt_phys
            e1 = np.roll(edt_phys, -1, axis=a)
        else:
            sl0 = [slice(None)] * ndim
            sl1 = [slice(None)] * ndim
            sl0[a] = slice(0, -1)
            sl1[a] = slice(1, None)
            b0 = basin[tuple(sl0)]
            b1 = basin[tuple(sl1)]
            e0 = edt_phys[tuple(sl0)]
            e1 = edt_phys[tuple(sl1)]

        diff = (b0 >= 0) & (b1 >= 0) & (b0 != b1)
        if not np.any(diff):
            continue

        u_arr = np.minimum(b0[diff], b1[diff])
        v_arr = np.maximum(b0[diff], b1[diff])
        r_arr = 0.5 * (e0[diff] + e1[diff])

        # Aggregate per unique (u, v) pair
        pairs = np.column_stack((u_arr, v_arr))
        # Pack (u, v) into single int64 key for fast grouping
        max_v = int(np.max(v_arr)) + 1
        keys = u_arr.astype(np.int64) * max_v + v_arr.astype(np.int64)
        order = np.argsort(keys)
        keys_s = keys[order]
        r_s = r_arr[order]
        u_s = u_arr[order]
        v_s = v_arr[order]

        split_idx = np.flatnonzero(np.diff(keys_s)) + 1
        starts = np.concatenate(([0], split_idx))
        ends = np.concatenate((split_idx, [keys_s.size]))

        for s_i, e_i in zip(starts, ends):
            edge = (int(u_s[s_i]), int(v_s[s_i]))
            seg_max = float(np.max(r_s[s_i:e_i]))
            seg_area = float(e_i - s_i) * face_measure
            if edge in throat_max_r:
                if seg_max > throat_max_r[edge]:
                    throat_max_r[edge] = seg_max
                throat_area[edge] += seg_area
            else:
                throat_max_r[edge] = seg_max
                throat_area[edge] = seg_area

    if not throat_max_r:
        return (
            np.empty((0, 2), dtype=np.int64),
            np.empty((0,), dtype=np.float64),
            np.empty((0,), dtype=np.float64),
        )

    sorted_edges = sorted(throat_max_r.keys())
    edges = np.asarray(sorted_edges, dtype=np.int64)
    radii = np.asarray([throat_max_r[e] for e in sorted_edges], dtype=np.float64)
    areas = np.asarray([throat_area[e] for e in sorted_edges], dtype=np.float64)
    return edges, radii, areas


def _merge_flat_ridge_basins(
    basin: np.ndarray,
    edt_phys: np.ndarray,
    num_pores: int,
    spacing: np.ndarray,
    periodic_axes: Tuple[bool, ...],
) -> Tuple[np.ndarray, int]:
    """Merge adjacent basins separated only by a non-constricted flat EDT ridge."""
    if num_pores <= 1:
        return basin, num_pores

    edges, throat_radii, _ = _extract_throats(basin, edt_phys, spacing, periodic_axes)
    if edges.shape[0] == 0:
        return basin, num_pores

    pore_max_r = np.zeros(num_pores, dtype=np.float64)
    for p in range(num_pores):
        vals = edt_phys[basin == p]
        if vals.size > 0:
            pore_max_r[p] = float(np.max(vals))

    parent = list(range(num_pores))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    merged_any = False
    for (u, v), tr in zip(edges, throat_radii):
        ru, rv = pore_max_r[int(u)], pore_max_r[int(v)]
        if tr >= 0.995 * min(ru, rv):
            pu, pv = _find(int(u)), _find(int(v))
            if pu != pv:
                parent[max(pu, pv)] = min(pu, pv)
                merged_any = True

    if not merged_any:
        return basin, num_pores

    roots = [_find(p) for p in range(num_pores)]
    unique_roots = sorted(set(roots))
    remap = {r: new_id for new_id, r in enumerate(unique_roots)}
    lut = np.asarray([remap[r] for r in roots], dtype=np.int32)
    out = np.where(basin >= 0, lut[np.maximum(basin, 0)], -1).astype(np.int32)
    return out, len(unique_roots)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def analyze_void_connectivity(
    void_source: Any,
    *,
    domain: Any = None,
    spacing: Any = None,
    periodic_axes: Optional[Sequence[bool]] = None,
    resolution: Sequence[int] = (48, 48, 48),
    min_pore_radius_voxels: float = 1.5,
) -> VoidConnectivityResult:
    """Analyze periodic void connected components, percolation, and pore-throat graph.

    Accepts a 2D/3D boolean or binary void mask, a duck-typed ``VoxelGridResult``,
    a ``VoidPackingRVE3D``/``HybridRVE3D``, or a sequence of ``RigidNURBSVoid3D``
    plus ``domain``.
    """
    if not math.isfinite(float(min_pore_radius_voxels)) or float(min_pore_radius_voxels) < 0.0:
        raise ValueError(
            f"min_pore_radius_voxels must be finite and >= 0, got {min_pore_radius_voxels!r}."
        )

    mask, origin, sp, p_axes = _extract_void_mask(
        void_source, domain, spacing, periodic_axes, resolution
    )
    ndim = mask.ndim
    shape = mask.shape
    voxel_vol = float(np.prod(sp))

    # Empty void mask
    if not np.any(mask):
        return VoidConnectivityResult(
            num_pores=0,
            num_throats=0,
            num_connected_components=0,
            pore_centers=np.empty((0, ndim), dtype=np.float64),
            pore_radii=np.empty((0,), dtype=np.float64),
            pore_volumes=np.empty((0,), dtype=np.float64),
            edges=np.empty((0, 2), dtype=np.int64),
            throat_radii=np.empty((0,), dtype=np.float64),
            throat_areas=np.empty((0,), dtype=np.float64),
            component_labels=np.empty((0,), dtype=np.int64),
            component_volumes=np.empty((0,), dtype=np.float64),
            percolates=(False,) * ndim,
            adjacency={},
        )

    # All-void mask edge case
    if np.all(mask):
        dims_phys = np.asarray(shape, dtype=np.float64) * sp
        center = origin + 0.5 * dims_phys
        total_vol = float(mask.size) * voxel_vol
        return VoidConnectivityResult(
            num_pores=1,
            num_throats=0,
            num_connected_components=1,
            pore_centers=center[np.newaxis, :],
            pore_radii=np.array([0.5 * float(np.min(dims_phys))], dtype=np.float64),
            pore_volumes=np.array([total_vol], dtype=np.float64),
            edges=np.empty((0, 2), dtype=np.int64),
            throat_radii=np.empty((0,), dtype=np.float64),
            throat_areas=np.empty((0,), dtype=np.float64),
            component_labels=np.array([0], dtype=np.int64),
            component_volumes=np.array([total_vol], dtype=np.float64),
            percolates=(True,) * ndim,
            adjacency={0: []},
        )

    comp_grid, num_cc, percolates = _periodic_connected_components_and_percolation(
        mask, p_axes
    )
    edt_phys, edt_vox = _periodic_edt(mask, sp, p_axes)

    seeds = _detect_pore_seeds(
        mask,
        edt_phys,
        edt_vox,
        comp_grid,
        num_cc,
        sp,
        p_axes,
        float(min_pore_radius_voxels),
    )

    basin = _priority_flood_watershed_primary(mask, edt_phys, seeds, p_axes)
    num_pores = len(seeds)

    # Merge any flat-ridge non-constricted artifacts (e.g., uniform periodic channels)
    basin, num_pores = _merge_flat_ridge_basins(basin, edt_phys, num_pores, sp, p_axes)

    edges, throat_radii, throat_areas = _extract_throats(basin, edt_phys, sp, p_axes)

    # Compute per-pore geometric metrics
    pore_centers = np.empty((num_pores, ndim), dtype=np.float64)
    pore_radii = np.empty(num_pores, dtype=np.float64)
    pore_volumes = np.empty(num_pores, dtype=np.float64)
    component_labels = np.empty(num_pores, dtype=np.int64)
    dims_phys = np.asarray(shape, dtype=np.float64) * sp
    tol = 1e-9 * max(float(np.min(sp)), 1.0)

    for p in range(num_pores):
        coords = np.argwhere(basin == p)
        pore_volumes[p] = float(coords.shape[0]) * voxel_vol
        vals = edt_phys[tuple(coords.T)]
        r_max = float(np.max(vals))
        pore_radii[p] = r_max
        top_coords = coords[vals >= r_max - tol]
        mean_idx = _periodic_circular_mean(top_coords, shape, p_axes)
        c_phys = origin + (mean_idx + 0.5) * sp
        for a in range(ndim):
            if p_axes[a]:
                rel = math.fmod(c_phys[a] - origin[a], dims_phys[a])
                if rel < 0.0:
                    rel += dims_phys[a]
                c_phys[a] = origin[a] + rel
        pore_centers[p] = c_phys
        component_labels[p] = int(comp_grid[tuple(coords[0])])

    component_volumes = np.zeros(num_cc, dtype=np.float64)
    for c in range(num_cc):
        component_volumes[c] = float(np.count_nonzero(comp_grid == c)) * voxel_vol

    adjacency: Dict[int, List[int]] = {p: [] for p in range(num_pores)}
    for u, v in edges:
        iu, iv = int(u), int(v)
        adjacency[iu].append(iv)
        adjacency[iv].append(iu)
    for p in adjacency:
        adjacency[p].sort()

    return VoidConnectivityResult(
        num_pores=num_pores,
        num_throats=int(edges.shape[0]),
        num_connected_components=num_cc,
        pore_centers=pore_centers,
        pore_radii=pore_radii,
        pore_volumes=pore_volumes,
        edges=edges,
        throat_radii=throat_radii,
        throat_areas=throat_areas,
        component_labels=component_labels,
        component_volumes=component_volumes,
        percolates=percolates,
        adjacency=adjacency,
    )
