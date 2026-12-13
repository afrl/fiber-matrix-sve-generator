"""Fiber and particle coating / interphase data models and 3D NURBS normal-offset engine.

Provides:
- :class:`CoatingLayerSpec`: immutable specification for a single concentric or
  eccentrically offset coating layer.
- :class:`CoatingSpec`: immutable single- or multi-layer interphase specification
  with packing-merge policy, radial boundary-layer sizing target, and physical
  group naming rules.
- :func:`offset_closed_nurbs_shape`: pure-NumPy/SciPy outward normal-offset
  construction for watertight genus-0 :class:`ClosedNURBSShape` surfaces with
  pole-collapse preservation, periodic azimuthal continuity, and concave-foldover
  validation.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import List, Optional, Tuple

import numpy as np

from fiber_matrix.models.nurbs import (
    ClosedNURBSShape,
    NURBSSurface,
    _build_basis_matrices,
    _is_periodic_knot_vector,
    _point_to_triangle_distances,
    make_periodic_uniform_knots,
)


_RESERVED_BULK_NAMES = frozenset({"Matrix", "Fibers", "Particles"})


def _validate_positive_finite(value: float, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a strictly positive finite float, got bool.")
    try:
        fval = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{name} must be a strictly positive finite float, got {value!r}."
        ) from exc
    if not math.isfinite(fval) or fval <= 0.0:
        raise ValueError(
            f"{name} must be a strictly positive finite float, got {value!r}."
        )
    return fval


def _validate_offset_2d(offset: Sequence[float]) -> Tuple[float, float]:
    if isinstance(offset, (str, bytes)):
        raise ValueError(f"offset must be a 2-element sequence of floats, got {offset!r}.")
    try:
        vals = list(offset)
    except TypeError as exc:
        raise ValueError(
            f"offset must be a 2-element sequence of floats, got {offset!r}."
        ) from exc
    if len(vals) != 2:
        raise ValueError(f"offset must have length 2, got length {len(vals)}.")
    out: List[float] = []
    for idx, v in enumerate(vals):
        if isinstance(v, bool):
            raise ValueError(f"offset[{idx}] must be a finite float, got bool.")
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError(f"offset[{idx}] must be finite, got {v!r}.")
        out.append(fv)
    return (out[0], out[1])


@dataclass(frozen=True)
class CoatingLayerSpec:
    """Immutable specification of a single finite-thickness coating / interphase layer.

    Parameters
    ----------
    thickness : float
        Strictly positive radial thickness of this layer.
    offset : Tuple[float, float], optional
        Optional 2D eccentric center offset ``(dx, dy)`` of this layer's outer
        boundary relative to the previous layer's center. Must satisfy
        ``hypot(dx, dy) < thickness * (1.0 - 1e-6)`` so the inner boundary lies
        strictly inside the outer boundary.
    name : Optional[str], optional
        Optional explicit physical group name for this layer.
    """

    thickness: float
    offset: Tuple[float, float] = (0.0, 0.0)
    name: Optional[str] = None

    def __post_init__(self) -> None:
        t = _validate_positive_finite(self.thickness, "thickness")
        off = _validate_offset_2d(self.offset)
        off_mag = math.hypot(off[0], off[1])
        if off_mag >= t * (1.0 - 1e-6):
            raise ValueError(
                f"CoatingLayerSpec eccentric offset magnitude ({off_mag:.6g}) must be "
                f"strictly less than thickness * (1 - 1e-6) ({t * (1.0 - 1e-6):.6g}) "
                "so the inner contour lies strictly inside the outer contour."
            )
        if self.name is not None:
            if not isinstance(self.name, str) or not self.name.strip():
                raise ValueError("CoatingLayerSpec name must be a non-empty string or None.")
            clean_name = self.name.strip()
            if clean_name in _RESERVED_BULK_NAMES:
                raise ValueError(
                    f"CoatingLayerSpec name {clean_name!r} conflicts with a reserved bulk group name."
                )
            object.__setattr__(self, "name", clean_name)

        object.__setattr__(self, "thickness", t)
        object.__setattr__(self, "offset", off)


@dataclass(frozen=True)
class CoatingSpec:
    """Immutable specification for single- or multi-layer fiber/particle interphases.

    Parameters
    ----------
    layers : Tuple[CoatingLayerSpec, ...]
        Non-empty tuple of layers ordered from innermost to outermost.
    allow_coating_merge : bool, optional
        If ``False`` (default), packing keeps outer coating shells non-overlapping.
        If ``True``, inclusion cores remain non-overlapping while outer coating
        shells may overlap and boolean-coalesce during OCC fragmentation.
    radial_elements : int, optional
        Target number of radial element subdivisions across the thinnest coating
        layer for dedicated boundary-layer sizing (must be ``>= 1``).
    combine_layers_in_group : bool, optional
        If ``True``, assign all coating layers to a single ``"Interphase"``
        physical group. If ``False`` (default), single-layer coatings use
        ``"Interphase"`` (or ``layers[0].name``) and multi-layer coatings use
        ``"Interphase_1"``, ..., ``"Interphase_K"`` (or custom ``layer.name``).
    """

    layers: Tuple[CoatingLayerSpec, ...]
    allow_coating_merge: bool = False
    radial_elements: int = 2
    combine_layers_in_group: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.layers, (str, bytes)):
            raise ValueError("layers must be a non-empty sequence of CoatingLayerSpec.")
        layer_tuple = tuple(self.layers)
        if not layer_tuple:
            raise ValueError("CoatingSpec requires at least one CoatingLayerSpec.")
        for idx, layer in enumerate(layer_tuple):
            if not isinstance(layer, CoatingLayerSpec):
                raise ValueError(
                    f"layers[{idx}] must be a CoatingLayerSpec, got {type(layer).__name__}."
                )
        if isinstance(self.radial_elements, bool) or not isinstance(
            self.radial_elements, (int, np.integer)
        ):
            raise ValueError(
                f"radial_elements must be an integer >= 1, got {self.radial_elements!r}."
            )
        rad_el = int(self.radial_elements)
        if rad_el < 1:
            raise ValueError(f"radial_elements must be >= 1, got {rad_el}.")

        object.__setattr__(self, "layers", layer_tuple)
        object.__setattr__(self, "allow_coating_merge", bool(self.allow_coating_merge))
        object.__setattr__(self, "radial_elements", rad_el)
        object.__setattr__(
            self, "combine_layers_in_group", bool(self.combine_layers_in_group)
        )

    @classmethod
    def uniform(
        cls,
        thickness: float,
        *,
        offset: Tuple[float, float] = (0.0, 0.0),
        allow_coating_merge: bool = False,
        radial_elements: int = 2,
        name: Optional[str] = None,
    ) -> "CoatingSpec":
        """Create a single-layer coating specification."""
        return cls(
            layers=(CoatingLayerSpec(thickness=thickness, offset=offset, name=name),),
            allow_coating_merge=allow_coating_merge,
            radial_elements=radial_elements,
            combine_layers_in_group=False,
        )

    @classmethod
    def multilayer(
        cls,
        thicknesses: Sequence[float],
        *,
        offsets: Optional[Sequence[Tuple[float, float]]] = None,
        allow_coating_merge: bool = False,
        radial_elements: int = 2,
        combine_layers_in_group: bool = False,
        names: Optional[Sequence[Optional[str]]] = None,
    ) -> "CoatingSpec":
        """Create a multi-layer coating specification ordered innermost to outermost."""
        t_list = list(thicknesses)
        if not t_list:
            raise ValueError("thicknesses must be a non-empty sequence.")
        if offsets is not None:
            off_list = list(offsets)
            if len(off_list) != len(t_list):
                raise ValueError(
                    f"offsets length ({len(off_list)}) must match thicknesses length ({len(t_list)})."
                )
        else:
            off_list = [(0.0, 0.0)] * len(t_list)

        if names is not None:
            name_list = list(names)
            if len(name_list) != len(t_list):
                raise ValueError(
                    f"names length ({len(name_list)}) must match thicknesses length ({len(t_list)})."
                )
        else:
            name_list = [None] * len(t_list)

        layers = tuple(
            CoatingLayerSpec(thickness=t, offset=off, name=nm)
            for t, off, nm in zip(t_list, off_list, name_list)
        )
        return cls(
            layers=layers,
            allow_coating_merge=allow_coating_merge,
            radial_elements=radial_elements,
            combine_layers_in_group=combine_layers_in_group,
        )

    @property
    def num_layers(self) -> int:
        return len(self.layers)

    @property
    def total_thickness(self) -> float:
        return float(sum(layer.thickness for layer in self.layers))

    @property
    def min_layer_thickness(self) -> float:
        return float(min(layer.thickness for layer in self.layers))

    @property
    def cumulative_thicknesses(self) -> Tuple[float, ...]:
        acc = 0.0
        out: List[float] = []
        for layer in self.layers:
            acc += layer.thickness
            out.append(float(acc))
        return tuple(out)

    @property
    def cumulative_offsets(self) -> Tuple[Tuple[float, float], ...]:
        ox = 0.0
        oy = 0.0
        out: List[Tuple[float, float]] = []
        for layer in self.layers:
            ox += layer.offset[0]
            oy += layer.offset[1]
            out.append((float(ox), float(oy)))
        return tuple(out)

    @property
    def max_outer_extent_increase(self) -> float:
        return float(
            sum(
                layer.thickness + math.hypot(layer.offset[0], layer.offset[1])
                for layer in self.layers
            )
        )

    def layer_group_names(self) -> Tuple[str, ...]:
        """Return physical group names for each layer (innermost to outermost)."""
        if self.combine_layers_in_group:
            return tuple("Interphase" for _ in self.layers)
        if len(self.layers) == 1:
            return (self.layers[0].name or "Interphase",)
        return tuple(
            layer.name or f"Interphase_{k + 1}" for k, layer in enumerate(self.layers)
        )


def _greville_abscissae(knots: np.ndarray, num_ctrl: int, degree: int) -> np.ndarray:
    """Compute Greville parameter abscissae for a B-spline knot vector."""
    absc = np.empty(num_ctrl, dtype=np.float64)
    inv_p = 1.0 / float(degree)
    for i in range(num_ctrl):
        absc[i] = float(np.sum(knots[i + 1 : i + 1 + degree])) * inv_p
    return absc


def _generalized_winding_number(
    points: np.ndarray,
    vertices: np.ndarray,
    triangles: np.ndarray,
    chunk_size: int = 64,
) -> np.ndarray:
    """Vectorized Van Oosterom & Strackee generalized winding number."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts[np.newaxis, :]
    m = len(pts)
    if m == 0:
        return np.empty((0,), dtype=np.float64)

    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(triangles, dtype=np.int64)
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]

    v0x, v0y, v0z = v0[:, 0][np.newaxis, :], v0[:, 1][np.newaxis, :], v0[:, 2][np.newaxis, :]
    v1x, v1y, v1z = v1[:, 0][np.newaxis, :], v1[:, 1][np.newaxis, :], v1[:, 2][np.newaxis, :]
    v2x, v2y, v2z = v2[:, 0][np.newaxis, :], v2[:, 1][np.newaxis, :], v2[:, 2][np.newaxis, :]

    out = np.empty(m, dtype=np.float64)
    inv_2pi = 1.0 / (2.0 * math.pi)

    for start in range(0, m, chunk_size):
        end = min(start + chunk_size, m)
        q = pts[start:end]
        qx, qy, qz = q[:, 0:1], q[:, 1:2], q[:, 2:3]

        ax = v0x - qx
        ay = v0y - qy
        az = v0z - qz
        bx = v1x - qx
        by = v1y - qy
        bz = v1z - qz
        cx = v2x - qx
        cy = v2y - qy
        cz = v2z - qz

        la = np.sqrt(ax * ax + ay * ay + az * az)
        lb = np.sqrt(bx * bx + by * by + bz * bz)
        lc = np.sqrt(cx * cx + cy * cy + cz * cz)

        num = (
            ax * (by * cz - bz * cy)
            + ay * (bz * cx - bx * cz)
            + az * (bx * cy - by * cx)
        )
        ab = ax * bx + ay * by + az * bz
        bc = bx * cx + by * cy + bz * cz
        ca = cx * ax + cy * ay + cz * az

        den = la * lb * lc + ab * lc + bc * la + ca * lb
        out[start:end] = np.sum(np.arctan2(num, den), axis=1) * inv_2pi

    return out


def _min_points_to_mesh_distance(
    points: np.ndarray,
    vertices: np.ndarray,
    triangles: np.ndarray,
    chunk_size: int = 32,
) -> float:
    """Compute exact minimum Euclidean distance from ``points`` to triangle mesh."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(pts) == 0 or len(triangles) == 0:
        return 0.0
    v0 = vertices[triangles[:, 0]]
    v1 = vertices[triangles[:, 1]]
    v2 = vertices[triangles[:, 2]]
    n_tris = len(triangles)
    min_d = math.inf

    for start in range(0, len(pts), chunk_size):
        batch = pts[start : start + chunk_size]
        b = len(batch)
        p_rep = np.repeat(batch, n_tris, axis=0)
        a_rep = np.tile(v0, (b, 1))
        b_rep = np.tile(v1, (b, 1))
        c_rep = np.tile(v2, (b, 1))
        dists = _point_to_triangle_distances(p_rep, a_rep, b_rep, c_rep)
        local_min = float(np.min(dists))
        if local_min < min_d:
            min_d = local_min
    return float(min_d)


def _refine_clamped_knots(knots: np.ndarray, degree: int, mult: int) -> np.ndarray:
    """Subdivide every distinct knot interval of a clamped knot vector by ``mult``."""
    if mult <= 1:
        return knots.copy()
    u_min = float(knots[degree])
    u_max = float(knots[-(degree + 1)])
    uniq = [u_min]
    for val in knots[degree + 1 : -(degree + 1)]:
        fval = float(val)
        if fval - uniq[-1] > 1e-14 * max(u_max - u_min, 1.0):
            uniq.append(fval)
    if u_max - uniq[-1] > 1e-14 * max(u_max - u_min, 1.0):
        uniq.append(u_max)
    interior: List[float] = []
    for a, b in zip(uniq[:-1], uniq[1:]):
        for k in range(1, mult):
            interior.append(a + (b - a) * (float(k) / float(mult)))
        if b < u_max - 1e-14 * max(u_max - u_min, 1.0):
            interior.append(b)
    return np.concatenate(
        (
            np.full(degree + 1, u_min, dtype=np.float64),
            np.asarray(interior, dtype=np.float64),
            np.full(degree + 1, u_max, dtype=np.float64),
        )
    )


def _build_offset_nurbs_candidate(
    shape: ClosedNURBSShape,
    thickness: float,
    mult: int,
) -> ClosedNURBSShape:
    """Build one polynomial B-spline normal-offset candidate at knot refinement ``mult``."""
    surf = shape.surface
    pu = surf.degree_u
    pv = surf.degree_v
    is_periodic_v = _is_periodic_knot_vector(surf.knots_v, pv)

    v_min = float(surf.knots_v[pv])
    v_max = float(surf.knots_v[surf.num_v_ctrl])
    v_period = v_max - v_min

    ku_out = _refine_clamped_knots(surf.knots_u, pu, mult)
    nu_out = len(ku_out) - pu - 1

    if is_periodic_v:
        nv_unique_base = surf.num_v_ctrl - pv
        if nv_unique_base <= pv:
            raise ValueError(
                f"Periodic NURBS surface has insufficient unique v control points ({nv_unique_base} <= {pv})."
            )
        nv_unique_out = nv_unique_base * mult
        if mult == 1:
            kv_out = surf.knots_v.copy()
        else:
            kv_unit = make_periodic_uniform_knots(nv_unique_out, pv)
            kv_out = v_min + kv_unit * v_period
        nv_total_out = nv_unique_out + pv
    else:
        kv_out = _refine_clamped_knots(surf.knots_v, pv, mult)
        nv_total_out = len(kv_out) - pv - 1
        nv_unique_out = nv_total_out

    # 1. Greville abscissae on output knot grid
    u_min = float(ku_out[pu])
    u_max = float(ku_out[nu_out])
    u_vals = _greville_abscissae(ku_out, nu_out, pu)
    u_vals = np.clip(u_vals, u_min, u_max)
    u_vals[0] = u_min
    u_vals[-1] = u_max

    if is_periodic_v:
        v_raw = _greville_abscissae(kv_out, nv_unique_out, pv)
        v_vals = v_min + np.mod(v_raw - v_min, v_period)
        v_vals = np.where(v_vals >= v_max - 1e-14 * v_period, v_min, v_vals)
    else:
        v_vals = _greville_abscissae(kv_out, nv_total_out, pv)
        v_vals = np.clip(v_vals, v_min, v_max)
        v_vals[0] = v_min
        v_vals[-1] = v_max

    # 2. Evaluate exact original surface points & derivatives at (u_vals, v_vals)
    Bu_eval, dBu_eval = _build_basis_matrices(
        u_vals, surf.num_u_ctrl, pu, surf.knots_u, include_first_deriv=True
    )
    Bv_eval, dBv_eval = _build_basis_matrices(
        v_vals, surf.num_v_ctrl, pv, surf.knots_v, include_first_deriv=True
    )
    assert dBu_eval is not None and dBv_eval is not None

    H = np.einsum("iu,uvd,jv->ijd", Bu_eval, surf._pw, Bv_eval, optimize=True)
    H_u = np.einsum("iu,uvd,jv->ijd", dBu_eval, surf._pw, Bv_eval, optimize=True)
    H_v = np.einsum("iu,uvd,jv->ijd", Bu_eval, surf._pw, dBv_eval, optimize=True)

    W = H[:, :, 3:4]
    pts = H[:, :, :3] / W
    S_u = (H_u[:, :, :3] - H_u[:, :, 3:4] * pts) / W
    S_v = (H_v[:, :, :3] - H_v[:, :, 3:4] * pts) / W

    orient_sign = -1.0 if bool(getattr(shape, "_invert_orientation", False)) else 1.0
    raw_normals = orient_sign * np.cross(S_u, S_v)
    norms = np.linalg.norm(raw_normals, axis=-1)

    pts_center = np.mean(pts, axis=(0, 1))
    pts_scale = max(
        float(np.max(np.linalg.norm(pts - pts_center, axis=-1))), 1e-300
    )
    area_tol = 1e-14 * pts_scale * pts_scale
    cap_tol = 1e-18 * pts_scale * pts_scale

    unit_normals = np.zeros_like(pts)
    valid = norms > area_tol
    unit_normals[valid] = raw_normals[valid] / norms[valid, np.newaxis]

    if is_periodic_v:
        v_order = np.argsort(v_vals)
    else:
        v_order = np.argsort(v_vals[:-1]) if nv_total_out > 1 else np.arange(nv_total_out)

    p_north = np.mean(pts[0], axis=0)
    ring1 = pts[1, v_order]
    ring1_next = np.roll(ring1, -1, axis=0)
    cap_n = orient_sign * np.sum(np.cross(ring1 - p_north, ring1_next - p_north), axis=0)
    cap_n_len = float(np.linalg.norm(cap_n))
    if cap_n_len > cap_tol:
        north_unit = cap_n / cap_n_len
    else:
        radial_n = p_north - pts_center
        rn_len = float(np.linalg.norm(radial_n))
        north_unit = (
            radial_n / rn_len if rn_len > 1e-18 * pts_scale else np.array([0.0, 0.0, 1.0])
        )
    unit_normals[0, :] = north_unit

    p_south = np.mean(pts[-1], axis=0)
    ring_last = pts[-2, v_order]
    ring_last_next = np.roll(ring_last, -1, axis=0)
    cap_s = orient_sign * np.sum(
        np.cross(ring_last_next - p_south, ring_last - p_south), axis=0
    )
    cap_s_len = float(np.linalg.norm(cap_s))
    if cap_s_len > cap_tol:
        south_unit = cap_s / cap_s_len
    else:
        radial_s = p_south - pts_center
        rs_len = float(np.linalg.norm(radial_s))
        south_unit = (
            radial_s / rs_len if rs_len > 1e-18 * pts_scale else np.array([0.0, 0.0, -1.0])
        )
    unit_normals[-1, :] = south_unit

    bad_interior = ~valid[1:-1]
    if np.any(bad_interior):
        inv_order = np.empty_like(v_order)
        inv_order[v_order] = np.arange(len(v_order))
        n_ring = len(v_order)
        bad_rows, bad_cols = np.where(bad_interior)
        for r_off, c in zip(bad_rows, bad_cols):
            r = int(r_off) + 1
            ci = int(c)
            pos = int(inv_order[ci]) if ci < len(inv_order) else 0
            c_next = int(v_order[(pos + 1) % n_ring])
            c_prev = int(v_order[(pos - 1) % n_ring])
            p_c = pts[r, ci]
            n_acc = orient_sign * (
                np.cross(pts[r + 1, ci] - p_c, pts[r, c_next] - p_c)
                + np.cross(pts[r, c_next] - p_c, pts[r - 1, ci] - p_c)
                + np.cross(pts[r - 1, ci] - p_c, pts[r, c_prev] - p_c)
                + np.cross(pts[r, c_prev] - p_c, pts[r + 1, ci] - p_c)
            )
            n_len = float(np.linalg.norm(n_acc))
            if n_len > cap_tol:
                unit_normals[r, ci] = n_acc / n_len
            else:
                radial = p_c - pts_center
                r_len = float(np.linalg.norm(radial))
                unit_normals[r, ci] = (
                    radial / r_len if r_len > 1e-18 * pts_scale else north_unit
                )

    # 3. Target offset sample points (collapsed at poles)
    Q = pts + thickness * unit_normals
    q_north = p_north + thickness * north_unit
    q_south = p_south + thickness * south_unit
    Q[0, :, :] = q_north[np.newaxis, :]
    Q[-1, :, :] = q_south[np.newaxis, :]
    if not is_periodic_v and nv_total_out > 1:
        q_seam = 0.5 * (Q[:, 0, :] + Q[:, -1, :])
        Q[:, 0, :] = q_seam
        Q[:, -1, :] = q_seam

    # 4. Separable polynomial B-spline interpolation on output knot grid (uniform weights = 1.0)
    Bu_out, _ = _build_basis_matrices(u_vals, nu_out, pu, ku_out, include_first_deriv=False)
    Bv_out, _ = _build_basis_matrices(
        v_vals, nv_total_out, pv, kv_out, include_first_deriv=False
    )
    if is_periodic_v:
        Bv_sys = Bv_out[:, :nv_unique_out].copy()
        for col in range(nv_unique_out, nv_total_out):
            Bv_sys[:, col % nv_unique_out] += Bv_out[:, col]
    else:
        Bv_sys = Bv_out

    try:
        tmp = np.linalg.solve(Bu_out, Q.reshape(nu_out, nv_unique_out * 3)).reshape(
            nu_out, nv_unique_out, 3
        )
        P_unique = np.empty((nu_out, nv_unique_out, 3), dtype=np.float64)
        for d in range(3):
            P_unique[:, :, d] = np.linalg.solve(Bv_sys, tmp[:, :, d].T).T
    except np.linalg.LinAlgError as exc:
        raise ValueError(
            "Singular B-spline interpolation matrix during NURBS normal offset."
        ) from exc

    P_off = np.empty((nu_out, nv_total_out, 3), dtype=np.float64)
    if is_periodic_v:
        P_off[:, :nv_unique_out, :] = P_unique
        for col in range(nv_unique_out, nv_total_out):
            P_off[:, col, :] = P_unique[:, col % nv_unique_out, :]
    else:
        P_off[:, :, :] = P_unique
        P_off[:, -1, :] = P_off[:, 0, :]

    P_off[0, :, :] = q_north[np.newaxis, :]
    P_off[-1, :, :] = q_south[np.newaxis, :]

    uniform_weights = np.ones((nu_out, nv_total_out), dtype=np.float64)
    offset_surf = NURBSSurface(
        control_points=P_off,
        weights=uniform_weights,
        knots_u=ku_out,
        knots_v=kv_out,
        degree_u=pu,
        degree_v=pv,
    )
    return ClosedNURBSShape(offset_surf, validate=True)


def _validate_offset_enclosure(
    shape: ClosedNURBSShape,
    offset_shape: ClosedNURBSShape,
    thickness: float,
) -> Optional[str]:
    """Return None if ``offset_shape`` passes all enclosure & foldover checks, else error string."""
    inner_metrics = shape.compute_shape_metrics()
    offset_metrics = offset_shape.compute_shape_metrics()
    if offset_metrics.volume <= inner_metrics.volume:
        return (
            f"Normal-offset NURBS volume ({offset_metrics.volume:.6g}) is not strictly "
            f"greater than inner volume ({inner_metrics.volume:.6g}) for thickness={thickness:.6g}."
        )

    check_u, check_v = 20, 28
    in_verts, in_tris, _ = shape.tessellate(num_u=check_u, num_v=check_v)
    off_verts, off_tris, _ = offset_shape.tessellate(num_u=check_u, num_v=check_v)

    in_fn = np.cross(
        in_verts[in_tris[:, 1]] - in_verts[in_tris[:, 0]],
        in_verts[in_tris[:, 2]] - in_verts[in_tris[:, 0]],
    )
    off_fn = np.cross(
        off_verts[off_tris[:, 1]] - off_verts[off_tris[:, 0]],
        off_verts[off_tris[:, 2]] - off_verts[off_tris[:, 0]],
    )
    in_fn_len = np.linalg.norm(in_fn, axis=1)
    off_fn_len = np.linalg.norm(off_fn, axis=1)
    tri_area_tol = 1e-16 * (inner_metrics.equivalent_radius**2)

    nondeg = in_fn_len > tri_area_tol
    if np.any(off_fn_len[nondeg] <= tri_area_tol):
        return (
            f"Normal-offset NURBS surface collapsed to degenerate triangles for thickness={thickness:.6g}."
        )
    dots = np.einsum("ij,ij->i", off_fn[nondeg], in_fn[nondeg])
    if np.any(dots <= 0.0):
        return (
            f"Normal-offset NURBS surface has inverted/folded triangles for thickness={thickness:.6g} "
            "(offset likely exceeds local concave radius of curvature)."
        )

    w_in = _generalized_winding_number(in_verts, off_verts, off_tris)
    if not np.all(w_in > 0.5):
        return (
            f"Inner NURBS vertices are not strictly enclosed by normal-offset shell "
            f"(min winding={float(np.min(w_in)):.4f}) for thickness={thickness:.6g}."
        )

    w_off = _generalized_winding_number(off_verts, in_verts, in_tris)
    if not np.all(w_off < 0.5):
        return (
            f"Normal-offset NURBS surface penetrates inner surface "
            f"(max winding={float(np.max(w_off)):.4f}) for thickness={thickness:.6g}."
        )

    min_clearance = _min_points_to_mesh_distance(in_verts, off_verts, off_tris)
    if min_clearance <= 1e-6 * min(thickness, inner_metrics.equivalent_radius):
        return (
            f"Normal-offset NURBS shell has insufficient clearance ({min_clearance:.3e}) "
            f"from inner surface for thickness={thickness:.6g}."
        )

    return None


def offset_closed_nurbs_shape(
    shape: ClosedNURBSShape,
    thickness: float,
) -> ClosedNURBSShape:
    """Construct a watertight outward normal-offset :class:`ClosedNURBSShape`.

    Evaluates exact surface points and outward unit normals at the Greville
    parameter abscissae of ``shape``, offsets each sample by ``thickness`` along
    its outward unit normal (collapsing north and south poles to unique offset
    pole points), and solves separable tensor-product polynomial B-spline
    interpolation with uniform weights. When the source NURBS surface has
    non-uniform rational weights and a thin coating is requested, automatically
    refines the output knot density (up to 3x) so the uniform-weight polynomial
    offset surface accurately tracks the inner rational surface without
    oscillation.

    Parameters
    ----------
    shape : ClosedNURBSShape
        Inner closed genus-0 NURBS surface.
    thickness : float
        Strictly positive outward normal offset distance.

    Returns
    -------
    ClosedNURBSShape
        Validated watertight outward normal-offset closed NURBS shape.

    Raises
    ------
    ValueError
        If ``shape`` is invalid, ``thickness <= 0``, or the offset produces
        inverted/folded triangles or fails strict enclosure validation.
    """
    if not isinstance(shape, ClosedNURBSShape):
        raise ValueError(
            f"shape must be a ClosedNURBSShape instance, got {type(shape).__name__}."
        )
    t = _validate_positive_finite(thickness, "thickness")

    inner_metrics = shape.compute_shape_metrics()
    has_nonuniform_weights = inner_metrics.weight_ratio_max_min > 1.0 + 1e-9
    t_over_r = t / max(inner_metrics.equivalent_radius, 1e-300)

    if has_nonuniform_weights and t_over_r < 0.15:
        mult_schedule: Tuple[int, ...] = (2, 3) if t_over_r < 0.06 else (1, 2)
    elif has_nonuniform_weights:
        mult_schedule = (1, 2)
    else:
        mult_schedule = (1,)

    last_err: Optional[str] = None
    for mult in mult_schedule:
        try:
            candidate = _build_offset_nurbs_candidate(shape, t, mult=mult)
        except ValueError as exc:
            last_err = str(exc)
            continue
        err = _validate_offset_enclosure(shape, candidate, t)
        if err is None:
            return candidate
        last_err = err

    raise ValueError(last_err or f"Failed to construct valid normal-offset NURBS for thickness={t:.6g}.")
