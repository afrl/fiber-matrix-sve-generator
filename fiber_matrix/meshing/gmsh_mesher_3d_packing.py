"""Conforming 3D volume meshing for deformable cylinders and rigid NURBS particles.

Provides OpenCASCADE-based conforming 3D tetrahedral volume meshing via Gmsh for
both 3D packing modes:

- :class:`DeformableCylinderMesher3D` for Euler-Bernoulli deformable cylinders
  (:class:`~fiber_matrix.models.cylinder_3d.DeformableCylinder3D`).
- :class:`RigidNURBSMesher3D` for closed genus-0 irregular NURBS particles
  (:class:`~fiber_matrix.models.rigid_particle_3d.RigidNURBSParticle3D`), using
  in-house Boehm knot insertion to split each closed NURBS surface into two
  exact clamped azimuthal half-patches prior to OpenCASCADE sewing and boolean
  fragmentation.

Also provides :func:`verify_3d_volume_mesh` to independently reload a generated
``.msh`` file and verify element orientation, volume conservation, topological
interface conformance, physical groups, and bidirectional 3D periodicity.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace as _dc_replace
import math
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple, Union

import numpy as np
from scipy.spatial import KDTree

try:
    import gmsh

    _gmsh_import_error: Optional[BaseException] = None
except (ImportError, OSError) as exc:  # pragma: no cover - environment dependent
    gmsh = None
    _gmsh_import_error = exc

from fiber_matrix.meshing.mesh_controls import (
    GMSH_3D_ELEMENT_NAMES,
    MeshControls,
    _ELEMENT_3D_FACES,
    apply_high_order_and_periodic_sync_3d,
    compute_gmsh_3d_volume_metrics,
    configure_gmsh_sizing_3d,
    untangle_3d_subdivided_hex_mesh,
)
from fiber_matrix.models.boundary import BoundaryType
from fiber_matrix.models.boundary_3d import BoxDomain3D
from fiber_matrix.models.coating import CoatingSpec, offset_closed_nurbs_shape
from fiber_matrix.models.cylinder_3d import DeformableCylinder3D
from fiber_matrix.models.nurbs import NURBSSurface
from fiber_matrix.models.rigid_particle_3d import RigidNURBSParticle3D
from fiber_matrix.models.void_3d import PrismDomain3D, RigidNURBSVoid3D


_AXIS_NAMES: Tuple[str, str, str] = ("x", "y", "z")
_SIDE_SPECS: Tuple[Tuple[int, int, str, str], ...] = (
    (0, 0, "Left", "left"),
    (0, 1, "Right", "right"),
    (1, 0, "Front", "front"),
    (1, 1, "Back", "back"),
    (2, 0, "Bottom", "bottom"),
    (2, 1, "Top", "top"),
)


@dataclass(frozen=True)
class Mesh3DQualityReport:
    """Independent quality, conformance, and periodicity report for a 3D mesh."""

    passed: bool
    num_nodes: int
    num_elements: int
    num_matrix_elements: int
    num_inclusion_elements: int
    min_element_volume: float
    max_element_volume: float
    inverted_element_count: int
    matrix_volume: float
    inclusion_volume: float
    total_volume: float
    mesh_volume_fraction: float
    conformal_interface: bool
    shared_interface_face_count: int
    non_conformal_internal_face_count: int
    physical_groups: Tuple[Tuple[int, str], ...]
    periodicity_checked: bool
    periodicity_passed: bool
    periodic_max_discrepancies: Dict[str, float]
    void_volume: float = 0.0
    void_volume_fraction: float = 0.0
    effective_inclusion_vf: float = 0.0
    effective_matrix_vf: float = 0.0
    void_surface_face_count: int = 0
    interphase_volume: float = 0.0
    interphase_volume_fraction: float = 0.0
    interphase_layer_volumes: Tuple[Tuple[str, float], ...] = ()
    num_interphase_elements: int = 0
    phase_volumes: Dict[str, float] = field(default_factory=dict)
    cohesive_element_count: int = 0
    cohesive_groups: Tuple[str, ...] = ()
    element_order: int = 1
    element_types: Tuple[int, ...] = (4,)
    element_type_counts: Dict[str, int] = field(default_factory=dict)
    min_jacobian: float = 0.0
    max_jacobian: float = 0.0


@dataclass(frozen=True)
class Mesh3DResult:
    """Summary returned after generating and exporting a conforming 3D volume mesh."""

    msh_path: str
    vtk_path: str
    inclusion_group_name: str
    num_nodes: int
    num_elements: int
    matrix_volume: float
    inclusion_volume: float
    total_volume: float
    mesh_volume_fraction: float
    physical_groups: Tuple[Tuple[int, str], ...]
    periodic_axes_enforced: Tuple[bool, bool, bool]
    periodic_max_discrepancies: Dict[str, float]
    void_volume: float = 0.0
    void_volume_fraction: float = 0.0
    effective_inclusion_vf: float = 0.0
    effective_matrix_vf: float = 0.0
    interphase_volume: float = 0.0
    interphase_volume_fraction: float = 0.0
    interphase_layer_volumes: Tuple[Tuple[str, float], ...] = ()
    num_interphase_elements: int = 0
    phase_volumes: Dict[str, float] = field(default_factory=dict)
    cohesive_element_count: int = 0
    cohesive_groups: Tuple[str, ...] = ()
    element_order: int = 1
    element_types: Tuple[int, ...] = (4,)
    element_type_counts: Dict[str, int] = field(default_factory=dict)
    min_element_volume: float = 0.0
    max_element_volume: float = 0.0
    min_jacobian: float = 0.0
    max_jacobian: float = 0.0
    inverted_element_count: int = 0
    periodicity_passed: bool = True


def _check_gmsh() -> None:
    """Raise a clear ImportError if the Gmsh Python library is unavailable."""
    if gmsh is None:
        detail = f" ({_gmsh_import_error})" if _gmsh_import_error is not None else ""
        raise ImportError(
            "GMSH python library is not available or missing system shared libraries"
            f"{detail}. Please install gmsh ('pip install gmsh') and required "
            "OpenGL/X11 libraries."
        ) from _gmsh_import_error


def _validate_positive_finite(value: Optional[float], name: str) -> Optional[float]:
    """Validate that an optional numeric parameter is a strictly positive finite float."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive finite number, got bool.")
    try:
        val = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}.") from exc
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be strictly positive and finite, got {value!r}.")
    return val


def _validate_domain(domain: BoxDomain3D) -> BoxDomain3D:
    """Validate that ``domain`` is a :class:`BoxDomain3D`."""
    if not isinstance(domain, BoxDomain3D):
        raise ValueError(
            f"domain must be a BoxDomain3D instance, got {type(domain).__name__}."
        )
    return domain


def _validate_inclusion_group_name(name: str) -> str:
    """Validate the physical group name assigned to inclusion volumes."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("inclusion_group_name must be a non-empty string.")
    if name == "Matrix":
        raise ValueError("inclusion_group_name cannot be 'Matrix'.")
    return name


def _translation_matrix(tx: float, ty: float, tz: float) -> List[float]:
    """Build a 4x4 row-major affine translation matrix for Gmsh ``setPeriodic``."""
    return [
        1.0, 0.0, 0.0, float(tx),
        0.0, 1.0, 0.0, float(ty),
        0.0, 0.0, 1.0, float(tz),
        0.0, 0.0, 0.0, 1.0,
    ]


def _unique_knots_and_multiplicities(
    knots: np.ndarray, tol: float = 1e-12
) -> Tuple[List[float], List[int]]:
    """Convert a non-decreasing knot vector into unique values and multiplicities."""
    kv = np.asarray(knots, dtype=np.float64)
    if kv.size == 0:
        raise ValueError("Knot vector cannot be empty.")
    unique_knots: List[float] = [float(kv[0])]
    multiplicities: List[int] = [1]
    for val in kv[1:]:
        fval = float(val)
        if abs(fval - unique_knots[-1]) <= tol:
            multiplicities[-1] += 1
        else:
            unique_knots.append(fval)
            multiplicities.append(1)
    return unique_knots, multiplicities


def _insert_knot_v_once(
    pw: np.ndarray, kv: np.ndarray, degree: int, t: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Insert a single knot ``t`` along the ``v``-direction via Boehm's algorithm (A5.1).

    Parameters
    ----------
    pw : np.ndarray
        Homogeneous control net of shape ``(Nu, Nv, 4)``.
    kv : np.ndarray
        Non-decreasing ``v``-knot vector of length ``Nv + degree + 1``.
    degree : int
        B-spline degree ``p`` along ``v``.
    t : float
        Knot value to insert inside the active parameter domain ``[kv[p], kv[Nv]]``.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        Updated ``(pw_new, kv_new)`` with ``Nv + 1`` control columns.
    """
    nu, nv, _ = pw.shape
    n = nv - 1
    p = int(degree)

    # Find largest knot index k with kv[k] <= t (clamped to valid Boehm range [p, n]).
    # Clamping k <= n handles the right boundary t == kv[n + 1] of unclamped
    # periodic knot vectors cleanly with identical alpha weights.
    cand = np.flatnonzero(kv <= t + 1e-14)
    k = int(cand[-1]) if cand.size > 0 else p
    k = max(p, min(k, n))

    qw = np.empty((nu, nv + 1, 4), dtype=np.float64)
    qw[:, : k - p + 1, :] = pw[:, : k - p + 1, :]
    qw[:, k + 1 :, :] = pw[:, k:, :]

    for i in range(k - p + 1, k + 1):
        denom = float(kv[i + p] - kv[i])
        alpha = (t - float(kv[i])) / denom if abs(denom) > 1e-15 else 0.0
        qw[:, i, :] = alpha * pw[:, i, :] + (1.0 - alpha) * pw[:, i - 1, :]

    kv_new = np.insert(kv, k + 1, t)
    return qw, kv_new


def _extract_clamped_v_subpatch(
    surf: NURBSSurface,
    v0: float,
    v1: float,
    *,
    invert_v: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract an exact clamped ``v in [v0, v1]`` subpatch via Boehm knot insertion.

    Supports both unclamped periodic ``knots_v`` (endpoint multiplicity ``< p``)
    and already-clamped ``knots_v`` (endpoint multiplicity ``p + 1``).

    Returns
    -------
    Tuple[np.ndarray, np.ndarray, np.ndarray]
        ``(ctrl_sub, weights_sub, knots_v_sub)`` representing the exact same
        rational surface over ``u in [u_min, u_max], v in [v0, v1]``.
    """
    if v1 <= v0:
        raise ValueError(f"Subpatch interval must satisfy v0 < v1, got ({v0}, {v1}).")

    pw = surf._pw.copy()
    kv = surf.knots_v.copy()
    p = int(surf.degree_v)
    knot_tol = 1e-12

    for t in (float(v0), float(v1)):
        while int(np.sum(np.abs(kv - t) < knot_tol)) < p:
            pw, kv = _insert_knot_v_once(pw, kv, p, t)

    idx_v0 = np.flatnonzero(np.abs(kv - v0) < knot_tol)
    idx_v1 = np.flatnonzero(np.abs(kv - v1) < knot_tol)
    if idx_v0.size == 0 or idx_v1.size == 0:
        raise RuntimeError(
            f"Boehm knot insertion failed to locate endpoints ({v0}, {v1}) in knot vector."
        )

    k0_last = int(idx_v0[-1])
    k1_first = int(idx_v1[0])
    if k1_first <= k0_last:
        raise RuntimeError(
            f"Degenerate knot indices after insertion: k0_last={k0_last}, k1_first={k1_first}."
        )

    kv_sub = np.concatenate(
        (
            np.full(p + 1, float(v0), dtype=np.float64),
            kv[k0_last + 1 : k1_first],
            np.full(p + 1, float(v1), dtype=np.float64),
        )
    )
    n_c = len(kv_sub) - p - 1
    start_col = k0_last - p
    if start_col < 0 or start_col + n_c > pw.shape[1]:
        raise RuntimeError(
            f"Invalid active control column slice [{start_col}:{start_col + n_c}] "
            f"for Nv={pw.shape[1]}."
        )

    pw_sub = pw[:, start_col : start_col + n_c, :].copy()

    if invert_v:
        pw_sub = pw_sub[:, ::-1, :].copy()
        kv_sub = (float(v0) + float(v1)) - kv_sub[::-1]

    w_sub = pw_sub[:, :, 3]
    ctrl_sub = pw_sub[:, :, :3] / w_sub[:, :, np.newaxis]
    return ctrl_sub, w_sub, kv_sub


def _signed_tet_volumes(
    coords: np.ndarray, tets: np.ndarray
) -> np.ndarray:
    """Compute exact signed volumes for 4-node tetrahedra ``(K, 4)``.

    Uses ``V_e = (p1 - p0) . ((p2 - p0) x (p3 - p0)) / 6.0``, which is positive
    for properly oriented Gmsh type-4 tetrahedra.
    """
    if tets.size == 0:
        return np.empty((0,), dtype=np.float64)
    p0 = coords[tets[:, 0]]
    e1 = coords[tets[:, 1]] - p0
    e2 = coords[tets[:, 2]] - p0
    e3 = coords[tets[:, 3]] - p0
    return np.einsum("ij,ij->i", e1, np.cross(e2, e3)) / 6.0


def _extract_material_boundary_faces(
    tets: np.ndarray,
) -> Tuple[np.ndarray, int]:
    """Return boundary faces (count == 1) and non-manifold face count (count > 2).

    Each returned face is a sorted 3-tuple of 0-based node indices.
    """
    if tets.size == 0:
        return np.empty((0, 3), dtype=np.int64), 0

    faces = np.vstack(
        (
            tets[:, [0, 1, 2]],
            tets[:, [0, 1, 3]],
            tets[:, [0, 2, 3]],
            tets[:, [1, 2, 3]],
        )
    )
    faces = np.sort(faces, axis=1)
    unique_faces, counts = np.unique(faces, axis=0, return_counts=True)
    boundary = unique_faces[counts == 1]
    non_manifold = int(np.sum(counts > 2))
    return boundary, non_manifold


def _rows_to_view(arr: np.ndarray) -> np.ndarray:
    """View a contiguous ``(M, 3)`` int64 array as a 1D structured array for set ops."""
    c_arr = np.ascontiguousarray(arr, dtype=np.int64)
    if c_arr.shape[0] == 0:
        return np.empty((0,), dtype=np.dtype((np.void, 3 * c_arr.dtype.itemsize)))
    return c_arr.view(np.dtype((np.void, 3 * c_arr.dtype.itemsize))).ravel()


def _sample_curve_points(
    ctag: int, n_curved: int = 33, reverse: bool = False
) -> np.ndarray:
    """Sample 3D points along 1D entity ``ctag`` (2 exact endpoints for lines)."""
    t0, t1 = gmsh.model.getParametrizationBounds(1, ctag)
    ctype = gmsh.model.getType(1, ctag)
    n_pts = 2 if ctype == "Line" else n_curved
    ts = np.linspace(float(t0[0]), float(t1[0]), n_pts, dtype=np.float64)
    if reverse:
        ts = ts[::-1]
    return np.asarray(gmsh.model.getValue(1, ctag, ts), dtype=np.float64).reshape(-1, 3)


def _exact_surface_geometry(
    tag: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute scale-invariant tight bbox, planarity bbox, and COM for surface ``tag``.

    Avoids OpenCASCADE's fixed ``1e-7`` absolute BRep bounding-box padding so
    planarity and bounding-box checks remain exact across micron-to-meter scales.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ``(bbox_lo, bbox_hi, plane_lo, plane_hi, com)`` each of shape ``(3,)``.
    """
    com = np.asarray(gmsh.model.occ.getCenterOfMass(2, tag), dtype=np.float64)

    boundary_chunks: List[np.ndarray] = []
    curves = [
        int(t)
        for d, t in gmsh.model.getBoundary([(2, tag)], oriented=False, recursive=False)
        if d == 1
    ]
    for ctag in curves:
        boundary_chunks.append(_sample_curve_points(ctag, n_curved=33))

    vert_pts = [
        gmsh.model.getValue(0, int(t), [])
        for d, t in gmsh.model.getBoundary([(2, tag)], oriented=False, recursive=True)
        if d == 0
    ]
    if vert_pts:
        boundary_chunks.append(np.asarray(vert_pts, dtype=np.float64).reshape(-1, 3))

    uv_min, uv_max = gmsh.model.getParametrizationBounds(2, tag)
    us = np.linspace(float(uv_min[0]), float(uv_max[0]), 5, dtype=np.float64)
    vs = np.linspace(float(uv_min[1]), float(uv_max[1]), 5, dtype=np.float64)
    uu, vv = np.meshgrid(us, vs, indexing="ij")
    uv_flat = np.column_stack((uu.ravel(), vv.ravel())).ravel()
    surf_pts = np.asarray(
        gmsh.model.getValue(2, tag, uv_flat), dtype=np.float64
    ).reshape(-1, 3)

    if boundary_chunks:
        bnd_all = np.vstack(boundary_chunks)
        bbox_lo = np.min(bnd_all, axis=0)
        bbox_hi = np.max(bnd_all, axis=0)
    else:
        bbox_lo = np.min(surf_pts, axis=0)
        bbox_hi = np.max(surf_pts, axis=0)

    plane_lo = np.minimum(np.minimum(bbox_lo, np.min(surf_pts, axis=0)), com)
    plane_hi = np.maximum(np.maximum(bbox_hi, np.max(surf_pts, axis=0)), com)
    return bbox_lo, bbox_hi, plane_lo, plane_hi, com


def _refine_planar_surface_info(
    info: _SurfaceInfo, axis: int, coord: float
) -> _SurfaceInfo:
    """Compute high-precision 2D Green-theorem area, COM, and tight bbox on a planar face.

    Avoids OpenCASCADE's coarse default ``BRepGProp::SurfaceProperties`` quadrature
    noise on closed trimmed NURBS cross-section loops whose seam start parameters
    differ between opposite periodic faces.
    """
    a1, a2 = [a for a in (0, 1, 2) if a != axis]
    curves = gmsh.model.getBoundary([(2, info.tag)], oriented=True, recursive=False)
    signed_2a = 0.0
    m1 = 0.0
    m2 = 0.0
    all_pts: List[np.ndarray] = []

    for dim, signed_c in curves:
        if dim != 1:
            continue
        ctag = abs(int(signed_c))
        pts = _sample_curve_points(ctag, n_curved=257, reverse=(signed_c < 0))
        all_pts.append(pts)
        u = pts[:, a1]
        v = pts[:, a2]
        cross = u[:-1] * v[1:] - u[1:] * v[:-1]
        signed_2a += float(np.sum(cross))
        m1 += float(np.sum((u[:-1] + u[1:]) * cross))
        m2 += float(np.sum((v[:-1] + v[1:]) * cross))

    if not all_pts or abs(signed_2a) <= 1e-30:
        return info

    area = 0.5 * abs(signed_2a)
    com = np.empty(3, dtype=np.float64)
    com[axis] = coord
    com[a1] = m1 / (3.0 * signed_2a)
    com[a2] = m2 / (3.0 * signed_2a)
    pts_arr = np.vstack(all_pts)
    bbox_lo = np.min(pts_arr, axis=0)
    bbox_hi = np.max(pts_arr, axis=0)
    bbox_lo[axis] = coord
    bbox_hi[axis] = coord

    return _SurfaceInfo(
        tag=info.tag,
        material=info.material,
        com=com,
        area=area,
        bbox_lo=bbox_lo,
        bbox_hi=bbox_hi,
        plane_lo=info.plane_lo,
        plane_hi=info.plane_hi,
    )


def _rescale_msh_periodic_section(msh_path: Path, inv_scale: float) -> None:
    """Rescale translation entries in an ASCII MSH 4.1 ``$Periodic`` section.

    When meshing is performed in normalized ``[0, 1]^3`` coordinates and the
    resulting mesh is mapped back to physical coordinates via
    ``p_phys = inv_scale * p_norm + origin``, pure periodic translations scale
    by ``inv_scale`` while the linear part remains the identity.
    """
    text = msh_path.read_text(encoding="utf-8")
    start_marker = "$Periodic\n"
    end_marker = "$EndPeriodic"
    i0 = text.find(start_marker)
    if i0 == -1:
        return
    i1 = text.find(end_marker, i0)
    if i1 == -1:
        return

    lines = text[i0 + len(start_marker) : i1].splitlines()
    if not lines:
        return

    out_lines: List[str] = [lines[0]]
    num_links = int(lines[0].strip())
    cursor = 1
    for _ in range(num_links):
        if cursor >= len(lines):
            break
        # Entity header: entityDim entityTag entityTagMaster
        out_lines.append(lines[cursor])
        cursor += 1
        if cursor >= len(lines):
            break
        # Affine transform line: numAffine [16 values]
        aff_parts = lines[cursor].split()
        if len(aff_parts) == 17 and aff_parts[0] == "16":
            vals = [float(x) for x in aff_parts[1:]]
            vals[3] *= inv_scale
            vals[7] *= inv_scale
            vals[11] *= inv_scale
            out_lines.append("16 " + " ".join(f"{v:.17g}" for v in vals))
        else:
            out_lines.append(lines[cursor])
        cursor += 1
        if cursor >= len(lines):
            break
        # Number of corresponding nodes
        num_nodes_line = lines[cursor]
        out_lines.append(num_nodes_line)
        num_corr = int(num_nodes_line.strip())
        cursor += 1
        # Copy node pairs verbatim
        end_pairs = min(cursor + num_corr, len(lines))
        out_lines.extend(lines[cursor:end_pairs])
        cursor = end_pairs

    if cursor < len(lines):
        out_lines.extend(lines[cursor:])

    new_text = (
        text[: i0 + len(start_marker)]
        + "\n".join(out_lines)
        + "\n"
        + text[i1:]
    )
    msh_path.write_text(new_text, encoding="utf-8")


def _surface_on_plane_from_bounds(
    plane_lo: np.ndarray, plane_hi: np.ndarray, axis: int, coord: float, face_tol: float
) -> bool:
    """Return True iff the surface lies entirely on ``x_axis == coord`` within ``face_tol``."""
    return bool(
        abs(float(plane_lo[axis]) - coord) < face_tol
        and abs(float(plane_hi[axis]) - coord) < face_tol
    )


def _surface_material(
    surface_tag: int,
    matrix_vol_set: Set[int],
    inclusion_vol_set: Set[int],
    inclusion_group_name: str,
    extra_vol_sets: Optional[Dict[str, Set[int]]] = None,
) -> Optional[str]:
    """Determine the material class of an exterior 2D surface via volume adjacency."""
    adj_vols, _ = gmsh.model.getAdjacencies(2, surface_tag)
    adj_set = {int(v) for v in adj_vols}
    if adj_set & inclusion_vol_set:
        return inclusion_group_name
    if extra_vol_sets:
        for gname, vset in extra_vol_sets.items():
            if adj_set & vset:
                return gname
    if adj_set & matrix_vol_set:
        return "Matrix"
    return None


@dataclass(frozen=True)
class _SurfaceInfo:
    """Cached geometric and material metadata for a 2D surface entity."""

    tag: int
    material: Optional[str]
    com: np.ndarray
    area: float
    bbox_lo: np.ndarray
    bbox_hi: np.ndarray
    plane_lo: np.ndarray
    plane_hi: np.ndarray


class _BasePackingMesher3D:
    """Shared OpenCASCADE conforming 3D volume meshing pipeline for packing modes."""

    def __init__(self, mesh_name: str) -> None:
        if not isinstance(mesh_name, str) or not mesh_name.strip():
            raise ValueError("mesh_name must be a non-empty string.")
        self.mesh_name = mesh_name
        _check_gmsh()

    def _run_meshing_pipeline(
        self,
        *,
        domain: BoxDomain3D,
        build_inclusion_solids,
        avg_inclusion_radius: Optional[float],
        mesh_size_factor: Optional[float],
        visualize_gui: bool,
        check_periodicity: bool,
        surface_groups: bool,
        composite_surface_groups: bool,
        anchor_node_groups: bool,
        interface_group: bool,
        uniform_mesh: bool,
        inclusion_mesh_size: Optional[float],
        inclusion_mesh_size_name: str,
        matrix_mesh_size: Optional[float],
        boundary_mesh_size: Optional[float],
        interface_refinement_distance: Optional[float],
        boundary_refinement_distance: Optional[float],
        inclusion_group_name: str,
        verbose: bool,
        build_void_solids=None,
        avg_void_radius: Optional[float] = None,
        void_surface_group: bool = False,
        void_mesh_size: Optional[float] = None,
        prune_floating_islands: bool = True,
        build_coating_layer_solids=None,
        coating: Optional[CoatingSpec] = None,
        cohesive_interfaces: Optional[Sequence[Tuple[str, str]]] = None,
        cohesive_group_names: Optional[Dict[Tuple[str, str], str]] = None,
        mesh_controls: Optional[MeshControls] = None,
    ) -> Mesh3DResult:
        _check_gmsh()
        _validate_domain(domain)
        inc_group = _validate_inclusion_group_name(inclusion_group_name)
        if coating is not None and not isinstance(coating, CoatingSpec):
            raise ValueError(
                f"coating must be a CoatingSpec instance or None, got {type(coating).__name__}."
            )
        if mesh_controls is not None and not isinstance(mesh_controls, MeshControls):
            raise ValueError(
                f"mesh_controls must be a MeshControls instance or None, got {type(mesh_controls).__name__}."
            )
        resolved_et3 = "tet"
        if mesh_controls is not None:
            resolved_et3 = mesh_controls.resolved_element_type_3d(
                extruded=False, has_3d_voids=bool(build_void_solids is not None)
            )
            mesh_controls.validate_cohesive_compatibility(
                has_cohesive_or_cracks=bool(cohesive_interfaces),
                dim=3,
                extruded_3d=False,
                has_3d_voids=bool(build_void_solids is not None),
            )

        msf = _validate_positive_finite(mesh_size_factor, "mesh_size_factor")
        inc_ms = _validate_positive_finite(inclusion_mesh_size, inclusion_mesh_size_name)
        void_ms = _validate_positive_finite(void_mesh_size, "void_mesh_size")
        mat_ms = _validate_positive_finite(matrix_mesh_size, "matrix_mesh_size")
        bnd_ms = _validate_positive_finite(boundary_mesh_size, "boundary_mesh_size")
        iface_dist = _validate_positive_finite(
            interface_refinement_distance, "interface_refinement_distance"
        )
        bnd_dist = _validate_positive_finite(
            boundary_refinement_distance, "boundary_refinement_distance"
        )

        mesh_result: Optional[Mesh3DResult] = None
        gmsh.initialize()
        try:
            gmsh.option.setNumber("General.Terminal", 1 if verbose else 0)
            gmsh.model.add(self.mesh_name)

            extent = float(np.linalg.norm(domain.dims))
            scale_factor = 1.0 / extent
            dims_scaled = domain.dims * scale_factor
            scaled_box_vol = float(np.prod(dims_scaled))

            # 1. Normalized domain box at [0, dims_scaled]
            box_tag = gmsh.model.occ.addBox(
                0.0,
                0.0,
                0.0,
                float(dims_scaled[0]),
                float(dims_scaled[1]),
                float(dims_scaled[2]),
            )

            # 2. Construct normalized inclusion, coating layer, and void solids
            inclusion_vols: List[Tuple[int, int]] = build_inclusion_solids(
                domain, scale_factor
            )
            raw_coating_layers: List[Tuple[str, List[Tuple[int, int]]]] = (
                build_coating_layer_solids(domain, scale_factor)
                if build_coating_layer_solids is not None
                else []
            )
            void_vols: List[Tuple[int, int]] = (
                build_void_solids(domain, scale_factor)
                if build_void_solids is not None
                else []
            )

            # 3. Boolean clipping, sliver filtering, unified General Fuse fragmentation, & void removal
            sliver_tol = 1e-12 * scaled_box_vol
            clipped_inc_3d, sliver_inc = self._clip_solids_to_domain(
                inclusion_vols, [(3, box_tag)], sliver_tol
            )
            clipped_layers: List[Tuple[str, List[Tuple[int, int]]]] = []
            sliver_coat = 0
            for layer_name, layer_vols in raw_coating_layers:
                c_layer, s_cnt = self._clip_solids_to_domain(
                    layer_vols, [(3, box_tag)], sliver_tol
                )
                clipped_layers.append((layer_name, c_layer))
                sliver_coat += s_cnt

            clipped_void_3d, sliver_void = self._clip_solids_to_domain(
                void_vols, [(3, box_tag)], sliver_tol
            )
            discarded_sliver_count = sliver_inc + sliver_coat + sliver_void

            flat_clipped_layers = [dt for _, c_l in clipped_layers for dt in c_l]
            solid_tools = clipped_inc_3d + flat_clipped_layers
            if clipped_void_3d and solid_tools:
                clipped_void_3d, sliver_vcut = self._trim_voids_by_solids(
                    clipped_void_3d, solid_tools, sliver_tol
                )
                discarded_sliver_count += sliver_vcut
            all_tools = solid_tools + clipped_void_3d
            has_voids_cut = len(clipped_void_3d) > 0
            interphase_vol_groups: Dict[str, List[int]] = {}
            if all_tools:
                out_dt, out_map = gmsh.model.occ.fragment(
                    [(3, box_tag)], all_tools
                )
                if not out_map:
                    raise RuntimeError(
                        "GMSH OCC fragment operation returned an empty entity map."
                    )
                cursor = 1
                n_inc = len(clipped_inc_3d)
                box_vol_tags = {dt[1] for dt in out_map[0] if dt[0] == 3}
                raw_inc_tags = {
                    dt[1]
                    for mapped in out_map[cursor : cursor + n_inc]
                    for dt in mapped
                    if dt[0] == 3
                }
                cursor += n_inc

                raw_layer_tag_sets: List[Tuple[str, Set[int]]] = []
                for layer_name, c_layer in clipped_layers:
                    n_l = len(c_layer)
                    l_tags = {
                        dt[1]
                        for mapped in out_map[cursor : cursor + n_l]
                        for dt in mapped
                        if dt[0] == 3
                    }
                    cursor += n_l
                    raw_layer_tag_sets.append((layer_name, l_tags))

                raw_void_tags = {
                    dt[1] for mapped in out_map[cursor:] for dt in mapped if dt[0] == 3
                }

                all_layer_union: Set[int] = set()
                for _, l_tags in raw_layer_tag_sets:
                    all_layer_union.update(l_tags)

                # Voids subtract ONLY from the Matrix — inclusions and interphases stay intact.
                void_vol_tags = raw_void_tags - raw_inc_tags - all_layer_union

                # Filter any degenerate solid slivers created by near-tangent void/inclusion cuts
                surviving_candidates = (box_vol_tags | raw_inc_tags | all_layer_union) - void_vol_tags
                for vtag in list(surviving_candidates):
                    if abs(float(gmsh.model.occ.getMass(3, vtag))) <= sliver_tol:
                        void_vol_tags.add(vtag)
                        discarded_sliver_count += 1

                if void_vol_tags:
                    gmsh.model.occ.remove(
                        [(3, t) for t in sorted(void_vol_tags)], recursive=True
                    )

                inclusion_vol_tags = sorted(raw_inc_tags - void_vol_tags)
                claimed_vols = set(inclusion_vol_tags) | set(void_vol_tags)
                for layer_name, l_tags in raw_layer_tag_sets:
                    excl_l = sorted(l_tags - claimed_vols)
                    claimed_vols.update(excl_l)
                    if excl_l:
                        interphase_vol_groups.setdefault(layer_name, []).extend(excl_l)
                for gname in list(interphase_vol_groups.keys()):
                    interphase_vol_groups[gname] = sorted(set(interphase_vol_groups[gname]))

                matrix_vol_tags = sorted(box_vol_tags - claimed_vols)
            else:
                out_dt = [(3, box_tag)]
                matrix_vol_tags = [box_tag]
                inclusion_vol_tags = []

            # 4. Synchronize exact normalized [0, 1]^3 geometry & clean orphans / floating islands
            gmsh.model.occ.synchronize()
            if has_voids_cut:
                matrix_vol_tags, inclusion_vol_tags = self._cleanup_after_void_cut(
                    matrix_vol_tags=matrix_vol_tags,
                    inclusion_vol_tags=inclusion_vol_tags,
                    scaled_domain_vol=scaled_box_vol,
                    prune_floating_islands=prune_floating_islands,
                    extra_vol_groups=interphase_vol_groups if interphase_vol_groups else None,
                )

            norm_extent = 1.0
            norm_domain = BoxDomain3D(
                dims=dims_scaled,
                boundary_type=[b.type for b in domain.boundaries],
                origin=(0.0, 0.0, 0.0),
            )

            matrix_vol_set = set(matrix_vol_tags)
            inclusion_vol_set = set(inclusion_vol_tags)
            interphase_vol_sets = {
                gname: set(vtags) for gname, vtags in interphase_vol_groups.items() if vtags
            }
            all_interphase_vol_set: Set[int] = set()
            for vset in interphase_vol_sets.values():
                all_interphase_vol_set.update(vset)

            all_surface_infos = self._collect_all_surface_infos(
                matrix_vol_set=matrix_vol_set,
                inclusion_vol_set=inclusion_vol_set,
                inclusion_group_name=inc_group,
                extra_vol_sets=interphase_vol_sets if interphase_vol_sets else None,
            )

            # 5. Periodic surface detection, 4-criteria pairing, setPeriodic BEFORE meshing
            periodic_pairs_norm, periodic_axes_enforced = self._setup_periodic_surfaces(
                domain=norm_domain,
                extent=norm_extent,
                all_surface_infos=all_surface_infos,
                check_periodicity=check_periodicity,
                discarded_sliver_count=discarded_sliver_count,
            )

            # 6. Physical groups (including optional Interphase & VoidSurface)
            interface_surfaces = self._collect_interface_surfaces(
                matrix_vol_set,
                inclusion_vol_set,
                extra_vol_sets=interphase_vol_sets if interphase_vol_sets else None,
            )
            exterior_surfaces = self._collect_exterior_surfaces(
                norm_domain, norm_extent, all_surface_infos
            )
            void_surfaces = self._collect_void_surfaces(
                matrix_vol_set,
                inclusion_vol_set | all_interphase_vol_set,
                set(exterior_surfaces),
            )
            coating_surfaces: List[int] = []
            if all_interphase_vol_set:
                coating_surfaces = sorted(
                    {
                        abs(int(t))
                        for d, t in gmsh.model.getBoundary(
                            [(3, v) for v in sorted(all_interphase_vol_set)],
                            combined=False,
                            oriented=False,
                            recursive=False,
                        )
                        if d == 2
                    }
                )
            self._create_physical_groups(
                domain=norm_domain,
                extent=norm_extent,
                all_surface_infos=all_surface_infos,
                matrix_vol_tags=matrix_vol_tags,
                inclusion_vol_tags=inclusion_vol_tags,
                inclusion_group_name=inc_group,
                interface_surfaces=interface_surfaces,
                void_surfaces=void_surfaces,
                surface_groups=surface_groups,
                composite_surface_groups=composite_surface_groups,
                anchor_node_groups=anchor_node_groups,
                interface_group=interface_group,
                void_surface_group=void_surface_group,
                interphase_vol_groups=interphase_vol_groups if interphase_vol_groups else None,
            )

            # 7. Mesh sizing (scaled uniformly by scale_factor into [0, 1]^3)
            def _s(val: Optional[float]) -> Optional[float]:
                return None if val is None else val * scale_factor

            eff_feature_radius = avg_inclusion_radius
            if eff_feature_radius is None:
                eff_feature_radius = avg_void_radius
            elif avg_void_radius is not None:
                eff_feature_radius = min(eff_feature_radius, avg_void_radius)

            coat_ms_scaled: Optional[float] = None
            coat_min_t_scaled: Optional[float] = None
            coat_tot_t_scaled: Optional[float] = None
            if coating is not None and coating_surfaces:
                coat_min_t_scaled = coating.min_layer_thickness * scale_factor
                coat_tot_t_scaled = coating.total_thickness * scale_factor
                coat_ms_scaled = coat_min_t_scaled / float(max(coating.radial_elements, 1))

            has_inc_any = bool(
                inclusion_vol_tags or all_interphase_vol_set or void_surfaces
            )
            scaled_controls: Optional[MeshControls] = (
                mesh_controls.scaled(scale_factor)
                if mesh_controls is not None
                else None
            )

            if scaled_controls is not None:
                sc_feat_r = _s(eff_feature_radius)
                if has_inc_any and sc_feat_r is not None and sc_feat_r > 0.0:
                    auto_norm_h = float(
                        np.clip(0.4 * sc_feat_r, norm_extent / 40.0, norm_extent / 6.0)
                    )
                else:
                    auto_norm_h = norm_extent / 8.0
                base_norm_h = _s(msf) if msf is not None else auto_norm_h
                coat_dmin_s = 0.5 * coat_min_t_scaled if coat_min_t_scaled is not None else 0.0
                coat_dmax_s = (
                    max(4.0 * coat_tot_t_scaled, 0.5 * (sc_feat_r or coat_tot_t_scaled))
                    if coat_tot_t_scaled is not None
                    else None
                )
                configure_gmsh_sizing_3d(
                    scaled_controls,
                    base_size=base_norm_h,
                    extent=norm_extent,
                    domain=norm_domain,
                    interface_surfaces=interface_surfaces,
                    void_surfaces=void_surfaces,
                    exterior_surfaces=exterior_surfaces,
                    coating_surfaces=coating_surfaces if coating_surfaces else None,
                    coating_size=coat_ms_scaled,
                    coating_dist_min=coat_dmin_s,
                    coating_dist_max=coat_dmax_s,
                    will_subdivide=(resolved_et3 == "hex"),
                )
            else:
                self._configure_mesh_sizing(
                    extent=norm_extent,
                    avg_inclusion_radius=_s(eff_feature_radius),
                    has_inclusions=has_inc_any,
                    uniform_mesh=uniform_mesh,
                    mesh_size_factor=_s(msf),
                    inclusion_mesh_size=_s(inc_ms),
                    void_mesh_size=_s(void_ms),
                    matrix_mesh_size=_s(mat_ms),
                    boundary_mesh_size=_s(bnd_ms),
                    interface_refinement_distance=_s(iface_dist),
                    boundary_refinement_distance=_s(bnd_dist),
                    interface_surfaces=interface_surfaces,
                    void_surfaces=void_surfaces,
                    exterior_surfaces=exterior_surfaces,
                    coating_surfaces=coating_surfaces if coating_surfaces else None,
                    coating_mesh_size=coat_ms_scaled,
                    coating_min_thickness=coat_min_t_scaled,
                    coating_total_thickness=coat_tot_t_scaled,
                )

            # 8. Generate 3D tetrahedral mesh first (NEVER set SubdivisionAlgorithm=2 before generate(3)!)
            gmsh.option.setNumber("Mesh.ElementOrder", 1)
            gmsh.option.setNumber("Mesh.RecombineAll", 0)
            gmsh.option.setNumber("Mesh.SubdivisionAlgorithm", 0)
            gmsh.option.setNumber("Mesh.Algorithm3D", 1)
            gmsh.option.setNumber("Mesh.Optimize", 1)
            self._generate_3d_mesh_with_periodic_sync(periodic_pairs_norm)

            # Compensate for any 1e-7 OCC 1D curve-projection stop on periodic curves
            if periodic_pairs_norm:
                self._snap_periodic_slave_nodes(periodic_pairs_norm, norm_extent)

            per_surf_tuples = [
                (max_tags, min_tags, shift_norm)
                for _, max_tags, min_tags, shift_norm in periodic_pairs_norm
            ]
            used_subdiv_3d = False
            pre_coords_3d: Optional[np.ndarray] = None
            if scaled_controls is not None and resolved_et3 == "hex":
                pre_coords_3d = (
                    np.asarray(gmsh.model.mesh.getNodes()[1], dtype=np.float64)
                    .reshape(-1, 3)
                    .copy()
                )
                gmsh.option.setNumber("Mesh.SubdivisionAlgorithm", 2)
                try:
                    gmsh.model.mesh.refine()
                    used_subdiv_3d = True
                finally:
                    gmsh.option.setNumber("Mesh.SubdivisionAlgorithm", 0)

            if scaled_controls is not None:
                apply_high_order_and_periodic_sync_3d(
                    scaled_controls,
                    extent=norm_extent,
                    periodic_surface_pairs=per_surf_tuples,
                    used_subdivision=used_subdiv_3d,
                    pre_refine_coords=pre_coords_3d,
                )

            # 9. Restore exact physical coordinates: p_phys = inv_scale * p_norm + origin
            inv_scale = 1.0 / scale_factor
            ox, oy, oz = (
                float(domain.origin[0]),
                float(domain.origin[1]),
                float(domain.origin[2]),
            )
            phys_affine = [
                inv_scale, 0.0, 0.0, ox,
                0.0, inv_scale, 0.0, oy,
                0.0, 0.0, inv_scale, oz,
                0.0, 0.0, 0.0, 1.0,
            ]
            gmsh.model.mesh.affineTransform(phys_affine)

            if visualize_gui:  # pragma: no cover - interactive GUI
                gmsh.fltk.run()

            # 10. Bidirectional KDTree periodicity verification in physical coordinates
            periodic_pairs_phys = [
                (ax_name, max_tags, min_tags, shift_norm * inv_scale)
                for ax_name, max_tags, min_tags, shift_norm in periodic_pairs_norm
            ]
            periodic_max_discrepancies = self._verify_mesh_periodicity(
                periodic_pairs=periodic_pairs_phys,
                extent=extent,
                enforce_raise=check_periodicity,
            )

            # 11. Collect mesh statistics in physical coordinates before export
            stats = self._collect_mesh_statistics(
                matrix_vol_tags=matrix_vol_tags,
                inclusion_vol_tags=inclusion_vol_tags,
                interphase_vol_groups=interphase_vol_groups if interphase_vol_groups else None,
                inclusion_group_name=inc_group,
            )
            physical_groups = tuple(
                (int(dim), gmsh.model.getPhysicalName(dim, tag))
                for dim, tag in gmsh.model.getPhysicalGroups()
            )

            # 12. Export ASCII .msh (with rescaled $Periodic translations) and .vtk
            msh_path = f"{self.mesh_name}.msh"
            vtk_path = f"{self.mesh_name}.vtk"
            parent_dir = Path(msh_path).parent
            if str(parent_dir) not in ("", "."):
                parent_dir.mkdir(parents=True, exist_ok=True)
            gmsh.option.setNumber("Mesh.Binary", 0)
            gmsh.write(msh_path)
            if periodic_pairs_norm:
                _rescale_msh_periodic_section(Path(msh_path), inv_scale)
            gmsh.write(vtk_path)

            dom_vol = float(domain.volume)
            tot_vol = float(stats["total_volume"])
            mat_vol = float(stats["matrix_volume"])
            inc_vol = float(stats["inclusion_volume"])
            inter_vol = float(stats["interphase_volume"])
            void_vol = max(0.0, dom_vol - tot_vol) if has_voids_cut else 0.0
            void_vf = void_vol / dom_vol if dom_vol > 0.0 else 0.0
            eff_inc_vf = inc_vol / dom_vol if dom_vol > 0.0 else 0.0
            eff_mat_vf = mat_vol / dom_vol if dom_vol > 0.0 else 0.0
            inter_vf = inter_vol / dom_vol if dom_vol > 0.0 else 0.0

            mesh_result = Mesh3DResult(
                msh_path=msh_path,
                vtk_path=vtk_path,
                inclusion_group_name=inc_group,
                num_nodes=int(stats["num_nodes"]),
                num_elements=int(stats["num_elements"]),
                matrix_volume=mat_vol,
                inclusion_volume=inc_vol,
                total_volume=tot_vol,
                mesh_volume_fraction=float(stats["mesh_volume_fraction"]),
                physical_groups=physical_groups,
                periodic_axes_enforced=periodic_axes_enforced,
                periodic_max_discrepancies=periodic_max_discrepancies,
                void_volume=void_vol,
                void_volume_fraction=void_vf,
                effective_inclusion_vf=eff_inc_vf,
                effective_matrix_vf=eff_mat_vf,
                interphase_volume=inter_vol,
                interphase_volume_fraction=inter_vf,
                interphase_layer_volumes=tuple(stats["interphase_layer_volumes"]),
                num_interphase_elements=int(stats["num_interphase_elements"]),
                phase_volumes=dict(stats["phase_volumes"]),
                element_order=int(stats["element_order"]),
                element_types=tuple(stats["element_types"]),
                element_type_counts=dict(stats["element_type_counts"]),
                min_element_volume=float(stats["min_element_volume"]),
                max_element_volume=float(stats["max_element_volume"]),
                min_jacobian=float(stats["min_jacobian"]),
                max_jacobian=float(stats["max_jacobian"]),
                inverted_element_count=int(stats["inverted_element_count"]),
                periodicity_passed=bool(
                    all(
                        v <= max(extent * 1e-5, 1e-12)
                        for v in periodic_max_discrepancies.values()
                    )
                ),
            )
        finally:
            if gmsh.isInitialized():
                gmsh.finalize()

        assert mesh_result is not None
        if cohesive_interfaces:
            from fiber_matrix.meshing.cohesive import insert_cohesive_elements

            coh_res = insert_cohesive_elements(
                mesh_result.msh_path,
                cohesive_interfaces,
                output_msh_path=mesh_result.msh_path,
                output_vtk_path=mesh_result.vtk_path,
                cohesive_group_names=cohesive_group_names,
                domain=domain,
            )
            updated_pgs = list(mesh_result.physical_groups)
            for cg in coh_res.cohesive_groups:
                if (3, cg) not in updated_pgs:
                    updated_pgs.append((3, cg))
            mesh_result = _dc_replace(
                mesh_result,
                num_nodes=coh_res.num_nodes_after,
                physical_groups=tuple(updated_pgs),
                cohesive_element_count=coh_res.num_cohesive_elements,
                cohesive_groups=coh_res.cohesive_groups,
            )

        return mesh_result

    @staticmethod
    def _trim_voids_by_solids(
        void_solids: List[Tuple[int, int]],
        solid_tools: List[Tuple[int, int]],
        sliver_tol: float,
    ) -> Tuple[List[Tuple[int, int]], int]:
        """Subtract solid inclusions/interphases from clipped voids before fragmentation.

        Ensures voids only carve the Matrix and never create internal grazing sliver
        volumes inside intact fibers, particles, or coatings.
        """
        if not void_solids or not solid_tools:
            return void_solids, 0
        cut_out, _ = gmsh.model.occ.cut(
            list(void_solids),
            list(solid_tools),
            removeObject=True,
            removeTool=False,
        )
        kept: List[Tuple[int, int]] = []
        discarded = 0
        for dt in cut_out:
            if dt[0] != 3:
                continue
            if abs(float(gmsh.model.occ.getMass(3, dt[1]))) <= sliver_tol:
                gmsh.model.occ.remove([dt], recursive=True)
                discarded += 1
            else:
                kept.append((3, int(dt[1])))
        return kept, discarded

    @staticmethod
    def _clip_solids_to_domain(
        solids: List[Tuple[int, int]],
        domain_dimtags: List[Tuple[int, int]],
        sliver_tol: float,
    ) -> Tuple[List[Tuple[int, int]], int]:
        """Intersect ``solids`` with ``domain_dimtags`` and discard near-tangent slivers."""
        if not solids:
            return [], 0
        clipped, _ = gmsh.model.occ.intersect(
            solids,
            domain_dimtags,
            removeObject=True,
            removeTool=False,
        )
        clipped_3d: List[Tuple[int, int]] = []
        stray_non3d: List[Tuple[int, int]] = []
        discarded = 0
        for dt in clipped:
            if dt[0] != 3:
                stray_non3d.append(dt)
                continue
            vol_mass = abs(float(gmsh.model.occ.getMass(3, dt[1])))
            if vol_mass <= sliver_tol:
                gmsh.model.occ.remove([dt], recursive=True)
                discarded += 1
            else:
                clipped_3d.append(dt)
        if stray_non3d:
            gmsh.model.occ.remove(stray_non3d, recursive=True)
        return clipped_3d, discarded

    @staticmethod
    def _cleanup_after_void_cut(
        *,
        matrix_vol_tags: List[int],
        inclusion_vol_tags: List[int],
        scaled_domain_vol: float,
        prune_floating_islands: bool,
        island_rel_tol: float = 5e-3,
        extra_vol_groups: Optional[Dict[str, List[int]]] = None,
    ) -> Tuple[List[int], List[int]]:
        """Remove unattached lower-dim entities and tiny severed floating solid islands."""
        solid_set = set(matrix_vol_tags) | set(inclusion_vol_tags)
        if extra_vol_groups:
            for vtags in extra_vol_groups.values():
                solid_set.update(vtags)
        if not solid_set:
            raise RuntimeError("Void subtraction removed 100% of the RVE solid volume.")

        # 1. Remove any orphan 2D/1D/0D entities not bounding a surviving 3D solid
        orphan_2d = [
            (2, int(tag))
            for _, tag in gmsh.model.getEntities(2)
            if not (set(int(v) for v in gmsh.model.getAdjacencies(2, tag)[0]) & solid_set)
        ]
        if orphan_2d:
            gmsh.model.occ.remove(orphan_2d, recursive=True)
            gmsh.model.occ.synchronize()

        bound_1d = {
            abs(int(t))
            for d, t in gmsh.model.getBoundary(
                [(3, v) for v in sorted(solid_set)], oriented=False, recursive=False
            )
            for _, t in gmsh.model.getBoundary([(d, abs(int(t)))], oriented=False, recursive=False)
        }
        orphan_1d = [
            (1, int(tag))
            for _, tag in gmsh.model.getEntities(1)
            if int(tag) not in bound_1d
        ]
        if orphan_1d:
            gmsh.model.occ.remove(orphan_1d, recursive=True)
            gmsh.model.occ.synchronize()

        bound_0d = {
            int(t)
            for d, t in gmsh.model.getBoundary(
                [(3, v) for v in sorted(solid_set)], oriented=False, recursive=True
            )
            if d == 0
        }
        orphan_0d = [
            (0, int(tag))
            for _, tag in gmsh.model.getEntities(0)
            if int(tag) not in bound_0d
        ]
        if orphan_0d:
            gmsh.model.occ.remove(orphan_0d, recursive=False)
            gmsh.model.occ.synchronize()

        if not prune_floating_islands or len(solid_set) <= 1:
            return matrix_vol_tags, inclusion_vol_tags

        # 2. Connected components of 3D solids via shared 2D internal faces
        adj_graph: Dict[int, Set[int]] = {v: set() for v in solid_set}
        for _, stag in gmsh.model.getEntities(2):
            adj_v = [int(v) for v in gmsh.model.getAdjacencies(2, stag)[0] if int(v) in solid_set]
            if len(adj_v) >= 2:
                for i in range(len(adj_v)):
                    for j in range(i + 1, len(adj_v)):
                        adj_graph[adj_v[i]].add(adj_v[j])
                        adj_graph[adj_v[j]].add(adj_v[i])

        visited: Set[int] = set()
        components: List[List[int]] = []
        for v in sorted(solid_set):
            if v in visited:
                continue
            comp: List[int] = []
            stack = [v]
            visited.add(v)
            while stack:
                curr = stack.pop()
                comp.append(curr)
                for nbr in adj_graph[curr]:
                    if nbr not in visited:
                        visited.add(nbr)
                        stack.append(nbr)
            components.append(comp)

        if len(components) <= 1:
            return matrix_vol_tags, inclusion_vol_tags

        comp_vols = [
            sum(abs(float(gmsh.model.occ.getMass(3, v))) for v in comp)
            for comp in components
        ]
        main_idx = int(np.argmax(comp_vols))
        to_prune: Set[int] = set()
        for idx, (comp, cvol) in enumerate(zip(components, comp_vols)):
            if idx == main_idx:
                continue
            if cvol <= island_rel_tol * scaled_domain_vol:
                to_prune.update(comp)

        if to_prune:
            gmsh.model.occ.remove([(3, v) for v in sorted(to_prune)], recursive=True)
            gmsh.model.occ.synchronize()
            matrix_vol_tags = [v for v in matrix_vol_tags if v not in to_prune]
            inclusion_vol_tags = [v for v in inclusion_vol_tags if v not in to_prune]
            if extra_vol_groups:
                for gname in list(extra_vol_groups.keys()):
                    extra_vol_groups[gname] = [
                        v for v in extra_vol_groups[gname] if v not in to_prune
                    ]

        return matrix_vol_tags, inclusion_vol_tags

    def _collect_all_surface_infos(
        self,
        *,
        matrix_vol_set: Set[int],
        inclusion_vol_set: Set[int],
        inclusion_group_name: str,
        extra_vol_sets: Optional[Dict[str, Set[int]]] = None,
    ) -> List[_SurfaceInfo]:
        """Collect scale-invariant geometric and material metadata for all 2D surfaces."""
        infos: List[_SurfaceInfo] = []
        for _, tag in gmsh.model.getEntities(2):
            itag = int(tag)
            bbox_lo, bbox_hi, plane_lo, plane_hi, com = _exact_surface_geometry(itag)
            area = abs(float(gmsh.model.occ.getMass(2, itag)))
            material = _surface_material(
                itag,
                matrix_vol_set,
                inclusion_vol_set,
                inclusion_group_name,
                extra_vol_sets=extra_vol_sets,
            )
            infos.append(
                _SurfaceInfo(
                    tag=itag,
                    material=material,
                    com=com,
                    area=area,
                    bbox_lo=bbox_lo,
                    bbox_hi=bbox_hi,
                    plane_lo=plane_lo,
                    plane_hi=plane_hi,
                )
            )
        return infos

    def _setup_periodic_surfaces(
        self,
        *,
        domain: BoxDomain3D,
        extent: float,
        all_surface_infos: Sequence[_SurfaceInfo],
        check_periodicity: bool,
        discarded_sliver_count: int,
    ) -> Tuple[List[Tuple[str, List[int], List[int], np.ndarray]], Tuple[bool, bool, bool]]:
        """Pair periodic surfaces via 4 scale-invariant criteria and call ``setPeriodic``."""
        face_tol = max(extent * 1e-6, 1e-15)
        match_tol = max(extent * 1e-4, 1e-15)
        area_floor = 1e-8 * extent * extent

        periodic_pairs: List[Tuple[str, List[int], List[int], np.ndarray]] = []
        enforced = [False, False, False]

        for axis in range(3):
            if not domain.periodic_axes[axis]:
                continue
            axis_name = _AXIS_NAMES[axis]
            lo_coord = float(domain.origin[axis])
            hi_coord = float(domain.max_corner[axis])
            min_surfaces = [
                _refine_planar_surface_info(s, axis, lo_coord)
                for s in all_surface_infos
                if _surface_on_plane_from_bounds(
                    s.plane_lo, s.plane_hi, axis, lo_coord, face_tol
                )
            ]
            max_surfaces = [
                _refine_planar_surface_info(s, axis, hi_coord)
                for s in all_surface_infos
                if _surface_on_plane_from_bounds(
                    s.plane_lo, s.plane_hi, axis, hi_coord, face_tol
                )
            ]

            shift_vec = np.zeros(3, dtype=np.float64)
            shift_vec[axis] = float(domain.dims[axis])

            remaining = list(min_surfaces)
            matched_max: List[int] = []
            matched_min: List[int] = []

            for s_max in max_surfaces:
                expected_com = s_max.com - shift_vec
                expected_lo = s_max.bbox_lo - shift_vec
                expected_hi = s_max.bbox_hi - shift_vec

                best_idx = -1
                best_com_dist = match_tol
                for idx, s_min in enumerate(remaining):
                    # Criterion 1: same material class
                    if s_max.material is None or s_max.material != s_min.material:
                        continue
                    # Criterion 2: center-of-mass agreement
                    com_dist = float(np.linalg.norm(expected_com - s_min.com))
                    if com_dist > match_tol:
                        continue
                    # Criterion 3: relative area agreement
                    area_tol = max(1e-3 * max(s_max.area, s_min.area), area_floor)
                    if abs(s_max.area - s_min.area) > area_tol:
                        continue
                    # Criterion 4: shifted 3D bounding-box agreement
                    bbox_err = max(
                        float(np.max(np.abs(expected_lo - s_min.bbox_lo))),
                        float(np.max(np.abs(expected_hi - s_min.bbox_hi))),
                    )
                    if bbox_err > match_tol:
                        continue
                    if com_dist <= best_com_dist:
                        best_com_dist = com_dist
                        best_idx = idx

                if best_idx != -1:
                    matched_max.append(s_max.tag)
                    matched_min.append(remaining.pop(best_idx).tag)

            fully_paired = (
                len(matched_max) == len(max_surfaces)
                and len(max_surfaces) == len(min_surfaces)
                and len(matched_max) > 0
            )
            if not fully_paired and check_periodicity:
                sliver_note = (
                    f" ({discarded_sliver_count} near-tangent grazing sliver volume(s) "
                    "were discarded after clipping, which may cause asymmetric periodic "
                    "face topology)"
                    if discarded_sliver_count > 0
                    else ""
                )
                raise RuntimeError(
                    f"Periodic surface pairing failed on axis '{axis_name}': "
                    f"matched {len(matched_max)} pairs from {len(max_surfaces)} max-face "
                    f"surfaces and {len(min_surfaces)} min-face surfaces{sliver_note}."
                )

            if matched_max:
                trans_mat = _translation_matrix(
                    shift_vec[0], shift_vec[1], shift_vec[2]
                )
                self._set_periodic_with_occ_fallback(2, matched_max, matched_min, trans_mat)
                periodic_pairs.append((axis_name, matched_max, matched_min, shift_vec))
                enforced[axis] = fully_paired

        return periodic_pairs, (enforced[0], enforced[1], enforced[2])

    @staticmethod
    def _set_periodic_with_occ_fallback(
        dim: int,
        slave_tags: Sequence[int],
        master_tags: Sequence[int],
        trans_mat: Sequence[float],
    ) -> None:
        """Call ``gmsh.model.mesh.setPeriodic`` with OCC precision & lens-curve fallback."""
        try:
            gmsh.model.mesh.setPeriodic(dim, list(slave_tags), list(master_tags), list(trans_mat))
            return
        except Exception as err:
            msg = str(err)
            if (
                "No corresponding point" not in msg
                and "Could not find counterpart of curve" not in msg
            ):
                raise
        shift = np.array([trans_mat[3], trans_mat[7], trans_mat[11]], dtype=np.float64)
        old_geom_tol = gmsh.option.getNumber("Geometry.Tolerance")
        try:
            gmsh.option.setNumber("Geometry.Tolerance", max(old_geom_tol, 1e-6))
            try:
                gmsh.model.mesh.setPeriodic(
                    dim, list(slave_tags), list(master_tags), list(trans_mat)
                )
                return
            except Exception as err2:
                if dim != 2 or "Could not find counterpart of curve" not in str(err2):
                    raise
            # Per-surface fallback: apply 2D setPeriodic to every surface pair that
            # succeeds, and for 2-curve sliver/lens surfaces where OCC BSpline
            # intersection curves share identical endpoints with slight parametric
            # midpoint drift, explicitly pair their 1D boundary curves by midpoint.
            for s_tag, m_tag in zip(slave_tags, master_tags):
                try:
                    gmsh.model.mesh.setPeriodic(2, [int(s_tag)], [int(m_tag)], list(trans_mat))
                except Exception as err_pair:
                    if "Could not find counterpart of curve" not in str(err_pair):
                        raise
                    sc = sorted(
                        {abs(int(t)) for _, t in gmsh.model.getBoundary([(2, int(s_tag))], oriented=False)}
                    )
                    mc = sorted(
                        {abs(int(t)) for _, t in gmsh.model.getBoundary([(2, int(m_tag))], oriented=False)}
                    )
                    if len(sc) != len(mc) or not sc:
                        raise

                    def _curve_mid(c_tag: int) -> np.ndarray:
                        b0, b1 = gmsh.model.getParametrizationBounds(1, c_tag)
                        return np.asarray(
                            gmsh.model.getValue(1, c_tag, [0.5 * (b0[0] + b1[0])]),
                            dtype=np.float64,
                        )

                    m_mids = {c: _curve_mid(c) for c in mc}
                    remaining = set(mc)
                    for cs in sc:
                        expected = _curve_mid(cs) - shift
                        best = min(
                            remaining,
                            key=lambda cm: float(np.linalg.norm(expected - m_mids[cm])),
                        )
                        remaining.remove(best)
                        gmsh.model.mesh.setPeriodic(1, [cs], [best], list(trans_mat))
        finally:
            gmsh.option.setNumber("Geometry.Tolerance", old_geom_tol)

    def _collect_interface_surfaces(
        self,
        matrix_vol_set: Set[int],
        inclusion_vol_set: Set[int],
        extra_vol_sets: Optional[Dict[str, Set[int]]] = None,
    ) -> List[int]:
        """Collect all 2D surfaces shared between distinct bulk material phases."""
        phase_sets: List[Set[int]] = []
        if matrix_vol_set:
            phase_sets.append(matrix_vol_set)
        if inclusion_vol_set:
            phase_sets.append(inclusion_vol_set)
        if extra_vol_sets:
            for vset in extra_vol_sets.values():
                if vset:
                    phase_sets.append(vset)
        if len(phase_sets) < 2:
            return []
        interface_tags: List[int] = []
        for _, tag in gmsh.model.getEntities(2):
            adj_vols, _ = gmsh.model.getAdjacencies(2, tag)
            adj_set = {int(v) for v in adj_vols}
            matched_phases = sum(1 for pset in phase_sets if adj_set & pset)
            if matched_phases >= 2:
                interface_tags.append(int(tag))
        return sorted(interface_tags)

    def _collect_exterior_surfaces(
        self,
        domain: BoxDomain3D,
        extent: float,
        all_surface_infos: Sequence[_SurfaceInfo],
    ) -> List[int]:
        """Collect all 2D surfaces lying on any of the 6 exterior faces of ``domain``."""
        face_tol = max(extent * 1e-6, 1e-15)
        exterior: List[int] = []
        for s in all_surface_infos:
            for axis, is_max, _, _ in _SIDE_SPECS:
                coord = float(
                    domain.max_corner[axis] if is_max else domain.origin[axis]
                )
                if _surface_on_plane_from_bounds(
                    s.plane_lo, s.plane_hi, axis, coord, face_tol
                ):
                    exterior.append(s.tag)
                    break
        return sorted(exterior)

    def _collect_void_surfaces(
        self,
        matrix_vol_set: Set[int],
        inclusion_vol_set: Set[int],
        exterior_surface_set: Set[int],
    ) -> List[int]:
        """Collect internal void cavity wall surfaces (interior 2D faces bounding exactly 1 solid)."""
        solid_set = matrix_vol_set | inclusion_vol_set
        if not solid_set:
            return []
        void_tags: List[int] = []
        for _, tag in gmsh.model.getEntities(2):
            itag = int(tag)
            if itag in exterior_surface_set:
                continue
            adj_vols, _ = gmsh.model.getAdjacencies(2, itag)
            adj_solid = {int(v) for v in adj_vols} & solid_set
            if len(adj_solid) == 1:
                void_tags.append(itag)
        return sorted(void_tags)

    def _create_physical_groups(
        self,
        *,
        domain: BoxDomain3D,
        extent: float,
        all_surface_infos: Sequence[_SurfaceInfo],
        matrix_vol_tags: List[int],
        inclusion_vol_tags: List[int],
        inclusion_group_name: str,
        interface_surfaces: List[int],
        void_surfaces: Optional[List[int]] = None,
        surface_groups: bool,
        composite_surface_groups: bool,
        anchor_node_groups: bool,
        interface_group: bool,
        void_surface_group: bool = False,
        interphase_vol_groups: Optional[Dict[str, List[int]]] = None,
    ) -> None:
        """Create requested 3D, 2D, and 0D physical groups in the Gmsh model."""
        if matrix_vol_tags:
            pg = gmsh.model.addPhysicalGroup(3, matrix_vol_tags)
            gmsh.model.setPhysicalName(3, pg, "Matrix")
        if inclusion_vol_tags:
            pg = gmsh.model.addPhysicalGroup(3, inclusion_vol_tags)
            gmsh.model.setPhysicalName(3, pg, inclusion_group_name)
        if interphase_vol_groups:
            for gname, vtags in interphase_vol_groups.items():
                uniq_v = sorted(set(vtags))
                if uniq_v:
                    pg = gmsh.model.addPhysicalGroup(3, uniq_v)
                    gmsh.model.setPhysicalName(3, pg, gname)

        face_tol = max(extent * 1e-6, 1e-15)

        if surface_groups:
            grouped: Dict[Tuple[str, str], List[int]] = {}
            for s in all_surface_infos:
                if s.material is None:
                    continue
                for axis, is_max, side_cap, _ in _SIDE_SPECS:
                    coord = float(
                        domain.max_corner[axis] if is_max else domain.origin[axis]
                    )
                    if _surface_on_plane_from_bounds(
                        s.plane_lo, s.plane_hi, axis, coord, face_tol
                    ):
                        grouped.setdefault((s.material, side_cap), []).append(s.tag)

            mat_names_ordered = ["Matrix", inclusion_group_name]
            if interphase_vol_groups:
                for gname in interphase_vol_groups:
                    if gname not in mat_names_ordered:
                        mat_names_ordered.append(gname)

            for mat in mat_names_ordered:
                for _, _, side_cap, _ in _SIDE_SPECS:
                    tags = grouped.get((mat, side_cap))
                    if tags:
                        pg = gmsh.model.addPhysicalGroup(2, sorted(tags))
                        gmsh.model.setPhysicalName(2, pg, f"{mat}_{side_cap}")

        if composite_surface_groups:
            comp_grouped: Dict[str, List[int]] = {
                side_low: [] for _, _, _, side_low in _SIDE_SPECS
            }
            for s in all_surface_infos:
                for axis, is_max, _, side_low in _SIDE_SPECS:
                    coord = float(
                        domain.max_corner[axis] if is_max else domain.origin[axis]
                    )
                    if _surface_on_plane_from_bounds(
                        s.plane_lo, s.plane_hi, axis, coord, face_tol
                    ):
                        comp_grouped[side_low].append(s.tag)

            for _, _, _, side_low in _SIDE_SPECS:
                tags = comp_grouped[side_low]
                if tags:
                    pg = gmsh.model.addPhysicalGroup(2, sorted(tags))
                    gmsh.model.setPhysicalName(2, pg, f"composite_{side_low}")

        if interface_group and interface_surfaces:
            pg = gmsh.model.addPhysicalGroup(2, interface_surfaces)
            gmsh.model.setPhysicalName(2, pg, "Interface")

        if void_surface_group and void_surfaces:
            pg = gmsh.model.addPhysicalGroup(2, sorted(void_surfaces))
            gmsh.model.setPhysicalName(2, pg, "VoidSurface")

        if anchor_node_groups:
            self._add_anchor_node_physical_groups(domain, extent)

    def _add_anchor_node_physical_groups(
        self, domain: BoxDomain3D, extent: float
    ) -> None:
        """Create 0D physical groups ``anchor_xyz``, ``anchor_yz``, and ``anchor_z``.

        Uses exact box corners when present; if a corner was removed by a void cut,
        deterministically selects 3 maximally non-collinear surviving exterior vertices.
        """
        tol = max(extent * 1e-5, 1e-15)
        targets = {
            "anchor_xyz": np.array(
                [domain.origin[0], domain.origin[1], domain.origin[2]], dtype=np.float64
            ),
            "anchor_yz": np.array(
                [domain.max_corner[0], domain.origin[1], domain.origin[2]],
                dtype=np.float64,
            ),
            "anchor_z": np.array(
                [domain.origin[0], domain.max_corner[1], domain.origin[2]],
                dtype=np.float64,
            ),
        }

        pts = [
            (int(tag), np.asarray(gmsh.model.getValue(0, tag, []), dtype=np.float64))
            for _, tag in gmsh.model.getEntities(0)
        ]
        exact_tags: Dict[str, int] = {}
        missing_corner = False
        for name, target in targets.items():
            best_tag = None
            best_dist = math.inf
            for tag, coords in pts:
                dist = float(np.linalg.norm(coords - target))
                if dist < best_dist:
                    best_dist = dist
                    best_tag = tag
            if best_tag is None or best_dist > tol:
                missing_corner = True
                break
            exact_tags[name] = best_tag

        if not missing_corner and len(set(exact_tags.values())) == 3:
            for name, btag in exact_tags.items():
                pg = gmsh.model.addPhysicalGroup(0, [btag])
                gmsh.model.setPhysicalName(0, pg, name)
            return

        # Fallback when a void cut removed one or more box corners
        selected = self._select_noncollinear_anchor_points(pts, domain, tol)
        for name, btag in selected.items():
            pg = gmsh.model.addPhysicalGroup(0, [btag])
            gmsh.model.setPhysicalName(0, pg, name)

    @staticmethod
    def _select_noncollinear_anchor_points(
        pts: Sequence[Tuple[int, np.ndarray]],
        domain: Union[BoxDomain3D, PrismDomain3D],
        tol: float,
    ) -> Dict[str, int]:
        """Select 3 well-separated, non-collinear 0D point entities for mechanical anchoring."""
        if len(pts) < 3:
            raise RuntimeError(
                f"Need at least 3 geometric vertices for anchor node groups, found {len(pts)}."
            )

        # Prefer vertices on z == origin[2] bottom plane if 3 non-collinear points exist there
        z0 = float(domain.origin[2])
        z0_pts = [(t, c) for t, c in pts if abs(float(c[2]) - z0) <= tol]

        for pool in (z0_pts, list(pts)):
            if len(pool) < 3:
                continue
            tag_xyz, c_xyz = min(
                pool,
                key=lambda item: (
                    round(float(item[1][2]), 9),
                    round(float(item[1][1]), 9),
                    round(float(item[1][0]), 9),
                    item[0],
                ),
            )
            rem1 = [(t, c) for t, c in pool if t != tag_xyz]
            tag_yz, c_yz = max(
                rem1,
                key=lambda item: (float(np.linalg.norm(item[1] - c_xyz)), -item[0]),
            )
            base_vec = c_yz - c_xyz
            base_len = float(np.linalg.norm(base_vec))
            if base_len <= tol:
                continue
            rem2 = [(t, c) for t, c in rem1 if t != tag_yz]
            if not rem2:
                continue
            tag_z, c_z = max(
                rem2,
                key=lambda item: (
                    float(np.linalg.norm(np.cross(base_vec, item[1] - c_xyz))) / base_len,
                    -item[0],
                ),
            )
            alt = float(np.linalg.norm(np.cross(base_vec, c_z - c_xyz))) / base_len
            if alt > tol:
                return {
                    "anchor_xyz": tag_xyz,
                    "anchor_yz": tag_yz,
                    "anchor_z": tag_z,
                }

        raise RuntimeError(
            "Could not locate 3 non-collinear geometric vertices for anchor node groups."
        )

    def _configure_mesh_sizing(
        self,
        *,
        extent: float,
        avg_inclusion_radius: Optional[float],
        has_inclusions: bool,
        uniform_mesh: bool,
        mesh_size_factor: Optional[float],
        inclusion_mesh_size: Optional[float],
        matrix_mesh_size: Optional[float],
        boundary_mesh_size: Optional[float],
        interface_refinement_distance: Optional[float],
        boundary_refinement_distance: Optional[float],
        interface_surfaces: List[int],
        exterior_surfaces: List[int],
        void_mesh_size: Optional[float] = None,
        void_surfaces: Optional[List[int]] = None,
        coating_surfaces: Optional[List[int]] = None,
        coating_mesh_size: Optional[float] = None,
        coating_min_thickness: Optional[float] = None,
        coating_total_thickness: Optional[float] = None,
    ) -> None:
        """Apply uniform or Distance+Threshold background mesh sizing fields."""
        if has_inclusions and avg_inclusion_radius is not None and avg_inclusion_radius > 0.0:
            auto_size = float(
                np.clip(0.4 * avg_inclusion_radius, extent / 40.0, extent / 6.0)
            )
        else:
            auto_size = extent / 8.0

        has_coating_field = bool(
            coating_surfaces
            and coating_mesh_size is not None
            and coating_mesh_size > 0.0
        )

        if uniform_mesh and not has_coating_field:
            target_size = mesh_size_factor if mesh_size_factor is not None else auto_size
            gmsh.option.setNumber("Mesh.MeshSizeMin", 0.1 * target_size)
            gmsh.option.setNumber("Mesh.MeshSizeMax", target_size)
            # Curvature-aware refinement (bounded by [0.1*target_size, target_size])
            # prevents coarse uniform sizes from flattening curved NURBS/pipe/void caps
            # or losing inclusion/void volume on high-curvature surfaces.
            gmsh.option.setNumber(
                "Mesh.MeshSizeFromCurvature", 12 if has_inclusions else 0
            )
            gmsh.model.mesh.setSize(gmsh.model.getEntities(0), target_size)
            return

        if uniform_mesh and has_coating_field:
            assert coating_surfaces is not None and coating_mesh_size is not None
            target_size = mesh_size_factor if mesh_size_factor is not None else auto_size
            h_coat = min(target_size, float(coating_mesh_size))
            min_t = (
                float(coating_min_thickness)
                if coating_min_thickness is not None
                else h_coat
            )
            tot_t = (
                float(coating_total_thickness)
                if coating_total_thickness is not None
                else min_t
            )
            avg_r = float(avg_inclusion_radius) if avg_inclusion_radius else tot_t
            f_cdist = gmsh.model.mesh.field.add("Distance")
            gmsh.model.mesh.field.setNumbers(f_cdist, "SurfacesList", coating_surfaces)
            gmsh.model.mesh.field.setNumber(f_cdist, "Sampling", 100)
            f_cthresh = gmsh.model.mesh.field.add("Threshold")
            gmsh.model.mesh.field.setNumber(f_cthresh, "InField", f_cdist)
            gmsh.model.mesh.field.setNumber(f_cthresh, "SizeMin", h_coat)
            gmsh.model.mesh.field.setNumber(f_cthresh, "SizeMax", target_size)
            gmsh.model.mesh.field.setNumber(f_cthresh, "DistMin", 0.5 * min_t)
            gmsh.model.mesh.field.setNumber(
                f_cthresh, "DistMax", max(4.0 * tot_t, 0.5 * avg_r)
            )
            gmsh.model.mesh.field.setAsBackgroundMesh(f_cthresh)
            gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
            gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
            gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
            gmsh.option.setNumber("Mesh.MeshSizeMin", 0.2 * h_coat)
            gmsh.option.setNumber("Mesh.MeshSizeMax", target_size)
            return

        base_size = mesh_size_factor if mesh_size_factor is not None else auto_size
        inc_size = inclusion_mesh_size if inclusion_mesh_size is not None else base_size
        v_size = void_mesh_size if void_mesh_size is not None else inc_size
        mat_size = matrix_mesh_size if matrix_mesh_size is not None else base_size
        bnd_size = (
            boundary_mesh_size
            if boundary_mesh_size is not None
            else min(inc_size, v_size, mat_size)
        )
        i_dist = (
            interface_refinement_distance
            if interface_refinement_distance is not None
            else 3.0 * inc_size
        )
        v_dist = (
            interface_refinement_distance
            if interface_refinement_distance is not None
            else 3.0 * v_size
        )
        b_dist = (
            boundary_refinement_distance
            if boundary_refinement_distance is not None
            else 3.0 * bnd_size
        )

        field_ids: List[int] = []
        if has_coating_field:
            assert coating_surfaces is not None and coating_mesh_size is not None
            h_coat = min(mat_size, float(coating_mesh_size))
            min_t = (
                float(coating_min_thickness)
                if coating_min_thickness is not None
                else h_coat
            )
            tot_t = (
                float(coating_total_thickness)
                if coating_total_thickness is not None
                else min_t
            )
            avg_r = float(avg_inclusion_radius) if avg_inclusion_radius else tot_t
            f_cdist = gmsh.model.mesh.field.add("Distance")
            gmsh.model.mesh.field.setNumbers(f_cdist, "SurfacesList", coating_surfaces)
            gmsh.model.mesh.field.setNumber(f_cdist, "Sampling", 100)
            f_cthresh = gmsh.model.mesh.field.add("Threshold")
            gmsh.model.mesh.field.setNumber(f_cthresh, "InField", f_cdist)
            gmsh.model.mesh.field.setNumber(f_cthresh, "SizeMin", h_coat)
            gmsh.model.mesh.field.setNumber(f_cthresh, "SizeMax", mat_size)
            gmsh.model.mesh.field.setNumber(f_cthresh, "DistMin", 0.5 * min_t)
            gmsh.model.mesh.field.setNumber(
                f_cthresh, "DistMax", max(4.0 * tot_t, 0.5 * avg_r)
            )
            field_ids.append(f_cthresh)
        else:
            h_coat = min(inc_size, v_size, mat_size, bnd_size)

        if interface_surfaces:
            f_dist = gmsh.model.mesh.field.add("Distance")
            gmsh.model.mesh.field.setNumbers(f_dist, "SurfacesList", interface_surfaces)
            gmsh.model.mesh.field.setNumber(f_dist, "Sampling", 100)
            f_thresh = gmsh.model.mesh.field.add("Threshold")
            gmsh.model.mesh.field.setNumber(f_thresh, "InField", f_dist)
            gmsh.model.mesh.field.setNumber(f_thresh, "SizeMin", inc_size)
            gmsh.model.mesh.field.setNumber(f_thresh, "SizeMax", mat_size)
            gmsh.model.mesh.field.setNumber(f_thresh, "DistMin", 0.0)
            gmsh.model.mesh.field.setNumber(f_thresh, "DistMax", i_dist)
            field_ids.append(f_thresh)

        if void_surfaces:
            f_vdist = gmsh.model.mesh.field.add("Distance")
            gmsh.model.mesh.field.setNumbers(f_vdist, "SurfacesList", void_surfaces)
            gmsh.model.mesh.field.setNumber(f_vdist, "Sampling", 100)
            f_vthresh = gmsh.model.mesh.field.add("Threshold")
            gmsh.model.mesh.field.setNumber(f_vthresh, "InField", f_vdist)
            gmsh.model.mesh.field.setNumber(f_vthresh, "SizeMin", v_size)
            gmsh.model.mesh.field.setNumber(f_vthresh, "SizeMax", mat_size)
            gmsh.model.mesh.field.setNumber(f_vthresh, "DistMin", 0.0)
            gmsh.model.mesh.field.setNumber(f_vthresh, "DistMax", v_dist)
            field_ids.append(f_vthresh)

        if exterior_surfaces and bnd_size < mat_size:
            f_bdist = gmsh.model.mesh.field.add("Distance")
            gmsh.model.mesh.field.setNumbers(f_bdist, "SurfacesList", exterior_surfaces)
            gmsh.model.mesh.field.setNumber(f_bdist, "Sampling", 100)
            f_bthresh = gmsh.model.mesh.field.add("Threshold")
            gmsh.model.mesh.field.setNumber(f_bthresh, "InField", f_bdist)
            gmsh.model.mesh.field.setNumber(f_bthresh, "SizeMin", bnd_size)
            gmsh.model.mesh.field.setNumber(f_bthresh, "SizeMax", mat_size)
            gmsh.model.mesh.field.setNumber(f_bthresh, "DistMin", 0.0)
            gmsh.model.mesh.field.setNumber(f_bthresh, "DistMax", b_dist)
            field_ids.append(f_bthresh)

        min_s = min(inc_size, v_size, mat_size, bnd_size, h_coat)
        max_s = max(inc_size, v_size, mat_size, bnd_size)
        gmsh.option.setNumber("Mesh.MeshSizeMin", 0.1 * min_s)
        gmsh.option.setNumber("Mesh.MeshSizeMax", max_s)

        if field_ids:
            if len(field_ids) == 1:
                bg_field = field_ids[0]
            else:
                bg_field = gmsh.model.mesh.field.add("Min")
                gmsh.model.mesh.field.setNumbers(bg_field, "FieldsList", field_ids)
            gmsh.model.mesh.field.setAsBackgroundMesh(bg_field)
            gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
            gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
            gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
        else:
            gmsh.model.mesh.setSize(gmsh.model.getEntities(0), mat_size)

    def _get_unique_surface_nodes(self, surface_tags: Sequence[int]) -> np.ndarray:
        """Return unique 3D node coordinates belonging to a set of 2D surface entities."""
        nodes: Dict[int, np.ndarray] = {}
        for tag in surface_tags:
            node_tags, coords, _ = gmsh.model.mesh.getNodes(
                2, int(tag), includeBoundary=True
            )
            if len(node_tags) == 0:
                continue
            pts = np.asarray(coords, dtype=np.float64).reshape(-1, 3)
            for idx, ntag in enumerate(node_tags):
                nodes[int(ntag)] = pts[idx]
        if not nodes:
            return np.empty((0, 3), dtype=np.float64)
        return np.asarray(list(nodes.values()), dtype=np.float64)

    @staticmethod
    def _ordered_curve_nodes(ctag: int) -> List[int]:
        """Return ordered 1D mesh node tags along curve ``ctag`` from start to end."""
        _, enodes = gmsh.model.mesh.getElementsByType(1, ctag)
        if len(enodes) == 0:
            return []
        pairs = np.asarray(enodes, dtype=np.int64).reshape(-1, 2)
        adj: Dict[int, List[int]] = {}
        for a, b in pairs:
            ia, ib = int(a), int(b)
            adj.setdefault(ia, []).append(ib)
            adj.setdefault(ib, []).append(ia)
        endpoints = [n for n, nbrs in adj.items() if len(nbrs) == 1]
        if endpoints:
            start = endpoints[0]
        else:
            start = int(pairs[0, 0])
            for dim, vtag in gmsh.model.getBoundary(
                [(1, ctag)], combined=False, oriented=False, recursive=False
            ):
                if dim != 0:
                    continue
                v_nodes, _, _ = gmsh.model.mesh.getNodes(0, int(vtag))
                if len(v_nodes) > 0 and int(v_nodes[0]) in adj:
                    start = int(v_nodes[0])
                    break
        chain = [start]
        prev: Optional[int] = None
        curr = start
        while True:
            nbrs = [x for x in adj[curr] if x != prev]
            if not nbrs:
                break
            nxt = nbrs[0]
            chain.append(nxt)
            if nxt == start:
                break
            prev, curr = curr, nxt
        return chain

    @classmethod
    def _copy_curve_mesh(cls, c_src: int, c_dst: int, delta: np.ndarray) -> bool:
        """Copy the exact 1D mesh of ``c_src`` onto cleared curve ``c_dst`` shifted by ``delta``."""
        chain_src = cls._ordered_curve_nodes(c_src)
        if len(chain_src) < 2:
            return False
        coords_src = np.array(
            [gmsh.model.mesh.getNode(n)[0] for n in chain_src], dtype=np.float64
        )
        dst_pts = sorted(
            {
                int(t)
                for d, t in gmsh.model.getBoundary(
                    [(1, c_dst)], combined=False, oriented=False, recursive=False
                )
                if d == 0
            }
        )
        dst_vnodes: List[Tuple[int, np.ndarray]] = []
        for pt in dst_pts:
            nts, cos, _ = gmsh.model.mesh.getNodes(0, pt)
            if len(nts) > 0:
                dst_vnodes.append((int(nts[0]), np.asarray(cos[:3], dtype=np.float64)))
        if not dst_vnodes:
            return False

        p_start = coords_src[0] + delta
        p_end = coords_src[-1] + delta
        is_closed = chain_src[0] == chain_src[-1]

        if not dst_vnodes:
            if not is_closed:
                return False
            # Vertexless periodic closed loop: create seam node on c_dst at p_start
            seam_tag = int(gmsh.model.mesh.getMaxNodeTag()) + 1
            seam_param = gmsh.model.getParametrization(1, c_dst, p_start.tolist())
            gmsh.model.mesh.addNodes(
                1, c_dst, [seam_tag], p_start.tolist(), list(seam_param)
            )
            n_start = seam_tag
            n_end = seam_tag
        else:
            n_start = min(
                dst_vnodes, key=lambda item: float(np.linalg.norm(item[1] - p_start))
            )[0]
            n_end = (
                n_start
                if is_closed
                else min(
                    dst_vnodes, key=lambda item: float(np.linalg.norm(item[1] - p_end))
                )[0]
            )

        interior_coords = coords_src[1:-1] + delta[np.newaxis, :]
        max_tag = int(gmsh.model.mesh.getMaxNodeTag())
        new_tags = list(range(max_tag + 1, max_tag + 1 + len(interior_coords)))
        if new_tags:
            params = gmsh.model.getParametrization(
                1, c_dst, interior_coords.ravel().tolist()
            )
            gmsh.model.mesh.addNodes(
                1, c_dst, new_tags, interior_coords.ravel().tolist(), list(params)
            )

        full_chain = [n_start] + new_tags + [n_end]
        elem_nodes: List[int] = []
        for a, b in zip(full_chain[:-1], full_chain[1:]):
            elem_nodes.extend((a, b))
        gmsh.model.mesh.addElementsByType(c_dst, 1, [], elem_nodes)
        return True

    def _generate_3d_mesh_with_periodic_sync(
        self,
        periodic_pairs: Sequence[Tuple[str, List[int], List[int], np.ndarray]],
    ) -> None:
        """Generate 1D, 2D (synchronizing any 2D-triggered periodic 1D splits), and 3D mesh.

        When Gmsh meshes curved NURBS/pipe surfaces adjacent to a periodic face,
        2D boundary-edge recovery can subdivide a periodic 1D curve without
        propagating the split to its periodic partner. This loop detects any
        mismatched periodic 1D curve pair, copies the refined 1D discretization
        onto its counterpart under the exact periodic translation, re-registers
        periodic correspondence, and completes 2D and 3D meshing cleanly.
        """
        if not periodic_pairs:
            gmsh.model.mesh.generate(3)
            etags, _ = gmsh.model.mesh.getElementsByType(4)
            if len(etags) == 0:
                raise RuntimeError("Gmsh produced zero 3D tetrahedral elements.")
            return

        gmsh.model.mesh.generate(1)

        max_sync_iters = 8
        for _ in range(max_sync_iters):
            try:
                gmsh.model.mesh.generate(2)
                break
            except Exception as err:
                if "Periodic meshing of surface" not in str(err):
                    raise

                # Collect all mismatched periodic 1D curves (both directions:
                # master split -> copy to slave, or slave split -> copy to master)
                ops: List[Tuple[int, int, np.ndarray, int, int, List[float]]] = []
                touched_curves: Set[int] = set()
                for _, ctag in gmsh.model.getEntities(1):
                    ct = int(ctag)
                    try:
                        master, _, _, aff = gmsh.model.mesh.getPeriodicNodes(1, ct)
                    except Exception:
                        continue
                    imaster = int(master)
                    if imaster == ct or imaster <= 0 or len(aff) != 16:
                        continue
                    if ct in touched_curves or imaster in touched_curves:
                        continue
                    ns = len(
                        gmsh.model.mesh.getNodes(1, ct, includeBoundary=False)[0]
                    )
                    nm = len(
                        gmsh.model.mesh.getNodes(1, imaster, includeBoundary=False)[0]
                    )
                    if ns == nm:
                        continue
                    shift = np.array(
                        [float(aff[3]), float(aff[7]), float(aff[11])],
                        dtype=np.float64,
                    )
                    aff_list = [float(v) for v in aff]
                    if nm > ns:
                        ops.append((imaster, ct, shift, ct, imaster, aff_list))
                    else:
                        ops.append((ct, imaster, -shift, ct, imaster, aff_list))
                    touched_curves.add(ct)
                    touched_curves.add(imaster)

                if not ops:
                    raise

                # Clear all 2D surfaces first, then clear destination 1D curves,
                # copy refined 1D discretizations, and rebuild periodic links.
                gmsh.model.mesh.clear(gmsh.model.getEntities(2))
                gmsh.model.mesh.clear([(1, dst) for _, dst, _, _, _, _ in ops])
                synced = 0
                for src, dst, delta, c_slave, c_master, aff_list in ops:
                    if self._copy_curve_mesh(src, dst, delta):
                        gmsh.model.mesh.setPeriodic(1, [c_slave], [c_master], aff_list)
                        synced += 1
                if synced == 0:
                    raise
                for _, max_tags, min_tags, shift_vec in periodic_pairs:
                    trans_mat = _translation_matrix(
                        shift_vec[0], shift_vec[1], shift_vec[2]
                    )
                    self._set_periodic_with_occ_fallback(2, max_tags, min_tags, trans_mat)
        else:
            raise RuntimeError(
                "Periodic 2D surface meshing failed to converge after "
                f"{max_sync_iters} 1D curve synchronization iterations."
            )

        gmsh.model.mesh.generate(3)
        etags, _ = gmsh.model.mesh.getElementsByType(4)
        if len(etags) == 0:
            raise RuntimeError("Gmsh produced zero 3D tetrahedral elements.")

    def _snap_periodic_slave_nodes(
        self,
        periodic_pairs: Sequence[Tuple[str, List[int], List[int], np.ndarray]],
        extent: float,
    ) -> None:
        """Align periodic slave nodes whose 1D OCC curve projection stopped at ``1e-7``."""
        min_snap = 1e-14 * extent
        max_snap = min(1e-6, 0.05 * extent)
        if max_snap <= min_snap:
            return

        for _, max_tags, _, _ in periodic_pairs:
            for slave_tag in max_tags:
                try:
                    master_tag, slave_nodes, master_nodes, affine = (
                        gmsh.model.mesh.getPeriodicNodes(2, int(slave_tag))
                    )
                except Exception:
                    continue
                if master_tag == slave_tag or len(affine) != 16:
                    continue
                shift = np.array(
                    [float(affine[3]), float(affine[7]), float(affine[11])],
                    dtype=np.float64,
                )
                for ns, nm in zip(slave_nodes, master_nodes):
                    cm, _, _, _ = gmsh.model.mesh.getNode(int(nm))
                    cs, ps, _, _ = gmsh.model.mesh.getNode(int(ns))
                    target = np.asarray(cm, dtype=np.float64) + shift
                    diff = float(
                        np.linalg.norm(np.asarray(cs, dtype=np.float64) - target)
                    )
                    if min_snap < diff <= max_snap:
                        gmsh.model.mesh.setNode(int(ns), target.tolist(), list(ps))

    def _verify_mesh_periodicity(
        self,
        *,
        periodic_pairs: Sequence[Tuple[str, List[int], List[int], np.ndarray]],
        extent: float,
        enforce_raise: bool,
    ) -> Dict[str, float]:
        """Compute bidirectional KDTree periodic discrepancies across all paired axes."""
        tol = max(extent * 1e-5, 1e-12)
        discrepancies: Dict[str, float] = {}

        for axis_name, max_tags, min_tags, shift_vec in periodic_pairs:
            primary_pts = self._get_unique_surface_nodes(min_tags)
            secondary_pts = self._get_unique_surface_nodes(max_tags)

            if len(primary_pts) == 0 or len(secondary_pts) == 0:
                discrepancies[axis_name] = math.inf
                if enforce_raise:
                    raise RuntimeError(
                        f"Periodic 3D mesh verification failed on axis '{axis_name}': "
                        f"empty boundary node set (primary={len(primary_pts)}, "
                        f"secondary={len(secondary_pts)})."
                    )
                continue

            d_fwd, _ = KDTree(secondary_pts).query(primary_pts + shift_vec, k=1)
            d_bwd, _ = KDTree(primary_pts).query(secondary_pts - shift_vec, k=1)
            max_disc = max(float(np.max(d_fwd)), float(np.max(d_bwd)))
            discrepancies[axis_name] = max_disc

            if enforce_raise and (
                len(primary_pts) != len(secondary_pts) or max_disc > tol
            ):
                raise RuntimeError(
                    f"Periodic 3D mesh verification failed on axis '{axis_name}': "
                    f"primary_nodes={len(primary_pts)}, "
                    f"secondary_nodes={len(secondary_pts)}, "
                    f"max_discrepancy={max_disc:.3e} > tol={tol:.3e}."
                )

        return discrepancies

    def _collect_mesh_statistics(
        self,
        *,
        matrix_vol_tags: Sequence[int],
        inclusion_vol_tags: Sequence[int],
        interphase_vol_groups: Optional[Dict[str, List[int]]] = None,
        inclusion_group_name: str = "Inclusion",
    ) -> Dict[str, object]:
        """Extract node count, element count, Jacobians, and exact 3D volumes from Gmsh."""
        node_tags, coords_flat, _ = gmsh.model.mesh.getNodes()
        num_nodes = int(len(node_tags))
        if num_nodes == 0:
            return {
                "num_nodes": 0,
                "num_elements": 0,
                "element_order": 1,
                "element_types": (),
                "element_type_counts": {},
                "min_element_volume": 0.0,
                "max_element_volume": 0.0,
                "min_jacobian": 0.0,
                "max_jacobian": 0.0,
                "inverted_element_count": 0,
                "matrix_volume": 0.0,
                "inclusion_volume": 0.0,
                "interphase_volume": 0.0,
                "interphase_layer_volumes": (),
                "num_interphase_elements": 0,
                "phase_volumes": {},
                "total_volume": 0.0,
                "mesh_volume_fraction": 0.0,
            }

        all_etypes_3d = {int(t) for t in gmsh.model.mesh.getElementTypes(3)}
        if all_etypes_3d and not all_etypes_3d.issubset({4}):
            phase_vol_map: Dict[str, Sequence[int]] = {
                "Matrix": matrix_vol_tags,
                inclusion_group_name: inclusion_vol_tags,
            }
            if interphase_vol_groups:
                for gname, vtags in interphase_vol_groups.items():
                    phase_vol_map[gname] = vtags

            m3 = compute_gmsh_3d_volume_metrics(phase_vol_map)
            p_vols = m3["phase_volumes"]
            p_cnts = m3["phase_elem_counts"]
            matrix_volume = float(p_vols.get("Matrix", 0.0))
            inclusion_volume = float(p_vols.get(inclusion_group_name, 0.0))
            phase_volumes: Dict[str, float] = {}
            if p_cnts.get("Matrix", 0) > 0 or matrix_volume > 0.0:
                phase_volumes["Matrix"] = matrix_volume
            if p_cnts.get(inclusion_group_name, 0) > 0 or inclusion_volume > 0.0:
                phase_volumes[inclusion_group_name] = inclusion_volume

            interphase_volume = 0.0
            num_interphase_elements = 0
            interphase_layer_vols: List[Tuple[str, float]] = []
            if interphase_vol_groups:
                for gname in interphase_vol_groups:
                    iv = float(p_vols.get(gname, 0.0))
                    ic = int(p_cnts.get(gname, 0))
                    interphase_volume += iv
                    num_interphase_elements += ic
                    interphase_layer_vols.append((gname, iv))
                    phase_volumes[gname] = iv

            total_volume = matrix_volume + inclusion_volume + interphase_volume
            vf = inclusion_volume / total_volume if total_volume > 0.0 else 0.0
            return {
                "num_nodes": int(m3["num_nodes"]),
                "num_elements": int(m3["num_elements"]),
                "element_order": int(m3["element_order"]),
                "element_types": tuple(m3["element_types"]),
                "element_type_counts": dict(m3["element_type_counts"]),
                "min_element_volume": float(m3["min_element_volume"]),
                "max_element_volume": float(m3["max_element_volume"]),
                "min_jacobian": float(m3["min_jacobian"]),
                "max_jacobian": float(m3["max_jacobian"]),
                "inverted_element_count": int(m3["inverted_element_count"]),
                "matrix_volume": matrix_volume,
                "inclusion_volume": inclusion_volume,
                "interphase_volume": interphase_volume,
                "interphase_layer_volumes": tuple(interphase_layer_vols),
                "num_interphase_elements": num_interphase_elements,
                "phase_volumes": phase_volumes,
                "total_volume": total_volume,
                "mesh_volume_fraction": vf,
            }

        ntags_arr = np.asarray(node_tags, dtype=np.int64)
        coords_arr = np.asarray(coords_flat, dtype=np.float64).reshape(-1, 3)
        order = np.argsort(ntags_arr)
        ntags_sorted = ntags_arr[order]
        coords_sorted = coords_arr[order]

        def _extract_tets(vol_tags: Sequence[int]) -> np.ndarray:
            chunks: List[np.ndarray] = []
            for vtag in vol_tags:
                elem_types, _, elem_nodes = gmsh.model.mesh.getElements(3, int(vtag))
                for etype, enodes in zip(elem_types, elem_nodes):
                    if int(etype) == 4 and len(enodes) > 0:
                        raw = np.asarray(enodes, dtype=np.int64).reshape(-1, 4)
                        chunks.append(np.searchsorted(ntags_sorted, raw))
            if not chunks:
                return np.empty((0, 4), dtype=np.int64)
            return np.vstack(chunks)

        mat_tets = _extract_tets(matrix_vol_tags)
        inc_tets = _extract_tets(inclusion_vol_tags)

        mat_vols = _signed_tet_volumes(coords_sorted, mat_tets)
        inc_vols = _signed_tet_volumes(coords_sorted, inc_tets)
        all_vol_chunks = [v for v in (mat_vols, inc_vols) if v.size > 0]

        matrix_volume = float(np.sum(mat_vols))
        inclusion_volume = float(np.sum(inc_vols))

        phase_volumes = {}
        if len(mat_tets) > 0 or matrix_volume > 0.0:
            phase_volumes["Matrix"] = matrix_volume
        if len(inc_tets) > 0 or inclusion_volume > 0.0:
            phase_volumes[inclusion_group_name] = inclusion_volume

        interphase_volume = 0.0
        num_interphase_elements = 0
        interphase_layer_vols = []
        if interphase_vol_groups:
            for gname, vtags in interphase_vol_groups.items():
                it_tets = _extract_tets(vtags)
                it_vols = _signed_tet_volumes(coords_sorted, it_tets)
                if it_vols.size > 0:
                    all_vol_chunks.append(it_vols)
                it_vol = float(np.sum(it_vols))
                interphase_volume += it_vol
                num_interphase_elements += int(len(it_tets))
                interphase_layer_vols.append((gname, it_vol))
                phase_volumes[gname] = it_vol

        total_elems = int(len(mat_tets) + len(inc_tets) + num_interphase_elements)
        if all_vol_chunks:
            all_v = np.concatenate(all_vol_chunks)
            min_ev = float(np.min(all_v))
            max_ev = float(np.max(all_v))
            inv_cnt = int(np.sum(all_v <= 0.0))
        else:
            min_ev = 0.0
            max_ev = 0.0
            inv_cnt = 0

        total_volume = matrix_volume + inclusion_volume + interphase_volume
        vf = inclusion_volume / total_volume if total_volume > 0.0 else 0.0

        return {
            "num_nodes": num_nodes,
            "num_elements": total_elems,
            "element_order": 1,
            "element_types": (4,) if total_elems > 0 else (),
            "element_type_counts": {"tet4": total_elems} if total_elems > 0 else {},
            "min_element_volume": min_ev,
            "max_element_volume": max_ev,
            "min_jacobian": 6.0 * min_ev,
            "max_jacobian": 6.0 * max_ev,
            "inverted_element_count": inv_cnt,
            "matrix_volume": matrix_volume,
            "inclusion_volume": inclusion_volume,
            "interphase_volume": interphase_volume,
            "interphase_layer_volumes": tuple(interphase_layer_vols),
            "num_interphase_elements": num_interphase_elements,
            "phase_volumes": phase_volumes,
            "total_volume": total_volume,
            "mesh_volume_fraction": vf,
        }

    def _build_single_nurbs_solid_at_origin(
        self,
        body: RigidNURBSParticle3D,
        origin: np.ndarray,
        base_shift: np.ndarray,
        scale_factor: float,
        invert_v: bool,
    ) -> Tuple[int, int]:
        """Build one sewn 2-patch watertight OCC NURBS solid in normalized coordinates."""
        surf = body.shape.surface
        uk_u, um_u = _unique_knots_and_multiplicities(surf.knots_u)
        v_min = float(surf.knots_v[surf.degree_v])
        v_max = float(surf.knots_v[surf.num_v_ctrl])
        v_mid = 0.5 * (v_min + v_max)

        surface_tags: List[int] = []
        temp_points: List[int] = []

        for v0, v1 in ((v_min, v_mid), (v_mid, v_max)):
            ctrl_sub, w_sub, kv_sub = _extract_clamped_v_subpatch(
                surf, v0, v1, invert_v=invert_v
            )
            nu, nv_sub, _ = ctrl_sub.shape
            world_flat = body.transform_points(
                ctrl_sub.reshape(-1, 3), shift=base_shift
            )
            norm_ctrl = (
                (world_flat - origin[np.newaxis, :]) * scale_factor
            ).reshape(nu, nv_sub, 3)

            # Column-major ordering: u varies fastest, then v
            pt_tags: List[int] = []
            weights_flat: List[float] = []
            for j in range(nv_sub):
                for i in range(nu):
                    p = norm_ctrl[i, j]
                    pt_tags.append(
                        gmsh.model.occ.addPoint(float(p[0]), float(p[1]), float(p[2]))
                    )
                    weights_flat.append(float(w_sub[i, j]))

            uk_v, um_v = _unique_knots_and_multiplicities(kv_sub)
            s_tag = gmsh.model.occ.addBSplineSurface(
                pt_tags,
                nu,
                degreeU=surf.degree_u,
                degreeV=surf.degree_v,
                weights=weights_flat,
                knotsU=uk_u,
                knotsV=uk_v,
                multiplicitiesU=um_u,
                multiplicitiesV=um_v,
            )
            surface_tags.append(int(s_tag))
            temp_points.extend(pt_tags)

        sl_tag = gmsh.model.occ.addSurfaceLoop(surface_tags, sewing=True)
        vol_tag = gmsh.model.occ.addVolume([sl_tag])
        if temp_points:
            gmsh.model.occ.remove([(0, t) for t in temp_points], recursive=False)
        return (3, int(vol_tag))

    def _build_nurbs_body_solids(
        self,
        bodies: Sequence[RigidNURBSParticle3D],
        domain: Union[BoxDomain3D, PrismDomain3D],
        scale_factor: float,
        *,
        mirror_across_symmetric: bool = False,
    ) -> List[Tuple[int, int]]:
        """Construct normalized OCC solids for NURBS bodies (particles or voids) + periodic/mirror images."""
        if not bodies:
            return []

        primary_ids = {id(b) for b in bodies}
        if mirror_across_symmetric:
            from fiber_matrix.generation.void_insertion_3d import (
                expand_symmetric_mirror_voids,
            )

            active_bodies: List[RigidNURBSParticle3D] = list(
                expand_symmetric_mirror_voids(
                    bodies,  # type: ignore[arg-type]
                    domain,
                    mirror_across_symmetric=True,
                )
            )
        else:
            active_bodies = list(bodies)

        solids: List[Tuple[int, int]] = []
        origin = np.asarray(domain.origin, dtype=np.float64)

        for body in active_bodies:
            if id(body) in primary_ids:
                wrapped_pos = domain.wrap_point(body.position)
                base_shift = wrapped_pos - body.position
            else:
                base_shift = np.zeros(3, dtype=np.float64)

            aabb_min, aabb_max = body.get_world_aabb(shift=base_shift)
            eq_r = body.shape.compute_shape_metrics().equivalent_radius
            shifts = domain.get_relevant_periodic_shifts(
                aabb_min,
                aabb_max,
                margin=0.05 * eq_r,
                include_zero=True,
            )
            if not shifts:
                continue

            invert_v = bool(getattr(body.shape, "_invert_orientation", False))
            base_dt = self._build_single_nurbs_solid_at_origin(
                body, origin, base_shift, scale_factor, invert_v=invert_v
            )

            mass = float(gmsh.model.occ.getMass(3, base_dt[1]))
            if mass <= 0.0:
                gmsh.model.occ.remove([base_dt], recursive=True)
                base_dt = self._build_single_nurbs_solid_at_origin(
                    body, origin, base_shift, scale_factor, invert_v=(not invert_v)
                )
                mass = float(gmsh.model.occ.getMass(3, base_dt[1]))
                if mass <= 0.0:
                    healed = gmsh.model.occ.healShapes(
                        [base_dt], sewFaces=True, makeSolids=True
                    )
                    healed_3d = [dt for dt in healed if dt[0] == 3]
                    if healed_3d:
                        base_dt = (3, int(healed_3d[0][1]))
                        mass = float(gmsh.model.occ.getMass(3, base_dt[1]))
                if mass <= 0.0:
                    raise RuntimeError(
                        f"OCC NURBS solid for body {body.index} has non-positive "
                        f"volume ({mass:.3e}) after orientation correction."
                    )

            has_zero = False
            for shift in shifts:
                if float(np.linalg.norm(shift)) <= 1e-15:
                    has_zero = True
                    continue
                copied = gmsh.model.occ.copy([base_dt])
                delta = shift * scale_factor
                gmsh.model.occ.translate(
                    copied, float(delta[0]), float(delta[1]), float(delta[2])
                )
                solids.extend(dt for dt in copied if dt[0] == 3)

            if has_zero:
                solids.append(base_dt)
            else:
                gmsh.model.occ.remove([base_dt], recursive=True)

        return solids


class DeformableCylinderMesher3D(_BasePackingMesher3D):
    """Conforming 3D volume mesher for :class:`DeformableCylinder3D` packings.

    Straight cylinders are built as exact OpenCASCADE analytic cylinders;
    deflected Euler-Bernoulli beams are swept along smooth OCC spline centerlines
    using ``addPipe(..., trihedron="DiscreteTrihedron")``.
    """

    def __init__(self, mesh_name: str = "DeformableCylinderRVE3D") -> None:
        super().__init__(mesh_name=mesh_name)

    def create_mesh(
        self,
        cylinders: Sequence[DeformableCylinder3D],
        domain: BoxDomain3D,
        *,
        mesh_size_factor: Optional[float] = None,
        centerline_samples: Optional[int] = None,
        visualize_gui: bool = False,
        check_periodicity: bool = False,
        surface_groups: bool = False,
        composite_surface_groups: bool = False,
        anchor_node_groups: bool = False,
        interface_group: bool = False,
        uniform_mesh: bool = True,
        fiber_mesh_size: Optional[float] = None,
        matrix_mesh_size: Optional[float] = None,
        boundary_mesh_size: Optional[float] = None,
        interface_refinement_distance: Optional[float] = None,
        boundary_refinement_distance: Optional[float] = None,
        inclusion_group_name: str = "Fibers",
        voids: Optional[Sequence[RigidNURBSParticle3D]] = None,
        void_surface_group: bool = False,
        void_mesh_size: Optional[float] = None,
        mirror_across_symmetric: bool = False,
        prune_floating_islands: bool = True,
        verbose: bool = False,
        coating: Optional[CoatingSpec] = None,
        cohesive_interfaces: Optional[Sequence[Tuple[str, str]]] = None,
        cohesive_group_names: Optional[Dict[Tuple[str, str], str]] = None,
        mesh_controls: Optional[MeshControls] = None,
    ) -> Mesh3DResult:
        """Generate a conforming 3D tetrahedral mesh for a deformable cylinder packing."""
        if centerline_samples is not None:
            if isinstance(centerline_samples, bool) or not isinstance(
                centerline_samples, (int, np.integer)
            ):
                raise ValueError(
                    f"centerline_samples must be an integer >= 2, got {centerline_samples!r}."
                )
            if int(centerline_samples) < 2:
                raise ValueError(
                    f"centerline_samples must be >= 2, got {centerline_samples}."
                )
        if coating is not None and not isinstance(coating, CoatingSpec):
            raise ValueError(
                f"coating must be a CoatingSpec instance or None, got {type(coating).__name__}."
            )

        total_coat_t = coating.total_thickness if coating is not None else 0.0
        cyl_list = list(cylinders)
        for cyl in cyl_list:
            if not isinstance(cyl, DeformableCylinder3D):
                raise ValueError(
                    "All elements of cylinders must be DeformableCylinder3D instances, "
                    f"got {type(cyl).__name__}."
                )
            eff_r = float(cyl.radius + total_coat_t)
            kr = float(eff_r * cyl.max_curvature())
            if kr >= 0.95:
                raise ValueError(
                    f"Cylinder {cyl.index} has locally self-intersecting tube geometry: "
                    f"(radius + coating) * max_curvature = {kr:.4f} >= 0.95."
                )

        void_list = list(voids) if voids is not None else []
        for vd in void_list:
            if not isinstance(vd, RigidNURBSParticle3D):
                raise ValueError(
                    "All elements of voids must be RigidNURBSVoid3D or RigidNURBSParticle3D "
                    f"instances, got {type(vd).__name__}."
                )

        avg_radius = (
            float(np.mean([c.radius for c in cyl_list])) if cyl_list else None
        )
        avg_void_radius = (
            float(
                np.mean(
                    [v.shape.compute_shape_metrics().equivalent_radius for v in void_list]
                )
            )
            if void_list
            else None
        )

        def _build_solids(
            dom: BoxDomain3D, scale_factor: float
        ) -> List[Tuple[int, int]]:
            return self._build_cylinder_solids(
                cyl_list,
                dom,
                scale_factor,
                centerline_samples,
                pad_radius_delta=total_coat_t if coating is not None else None,
            )

        def _build_coating_layers(
            dom: BoxDomain3D, scale_factor: float
        ) -> List[Tuple[str, List[Tuple[int, int]]]]:
            assert coating is not None
            layer_names = coating.layer_group_names()
            out_layers: List[Tuple[str, List[Tuple[int, int]]]] = []
            for lname, cum_t in zip(layer_names, coating.cumulative_thicknesses):
                layer_vols = self._build_cylinder_solids(
                    cyl_list,
                    dom,
                    scale_factor,
                    centerline_samples,
                    radius_delta=cum_t,
                    pad_radius_delta=total_coat_t,
                )
                out_layers.append((lname, layer_vols))
            return out_layers

        def _build_voids(
            dom: BoxDomain3D, scale_factor: float
        ) -> List[Tuple[int, int]]:
            return self._build_nurbs_body_solids(
                void_list,
                dom,
                scale_factor,
                mirror_across_symmetric=mirror_across_symmetric,
            )

        return self._run_meshing_pipeline(
            domain=domain,
            build_inclusion_solids=_build_solids,
            avg_inclusion_radius=avg_radius,
            mesh_size_factor=mesh_size_factor,
            visualize_gui=visualize_gui,
            check_periodicity=check_periodicity,
            surface_groups=surface_groups,
            composite_surface_groups=composite_surface_groups,
            anchor_node_groups=anchor_node_groups,
            interface_group=interface_group,
            uniform_mesh=uniform_mesh,
            inclusion_mesh_size=fiber_mesh_size,
            inclusion_mesh_size_name="fiber_mesh_size",
            matrix_mesh_size=matrix_mesh_size,
            boundary_mesh_size=boundary_mesh_size,
            interface_refinement_distance=interface_refinement_distance,
            boundary_refinement_distance=boundary_refinement_distance,
            inclusion_group_name=inclusion_group_name,
            verbose=verbose,
            build_void_solids=_build_voids if void_list else None,
            avg_void_radius=avg_void_radius,
            void_surface_group=void_surface_group,
            void_mesh_size=void_mesh_size,
            prune_floating_islands=prune_floating_islands,
            build_coating_layer_solids=_build_coating_layers if coating is not None else None,
            coating=coating,
            cohesive_interfaces=cohesive_interfaces,
            cohesive_group_names=cohesive_group_names,
            mesh_controls=mesh_controls,
        )

    def _build_cylinder_solids(
        self,
        cylinders: Sequence[DeformableCylinder3D],
        domain: BoxDomain3D,
        scale_factor: float,
        centerline_samples: Optional[int],
        *,
        radius_delta: float = 0.0,
        pad_radius_delta: Optional[float] = None,
    ) -> List[Tuple[int, int]]:
        """Construct normalized OCC solids for all cylinders and relevant periodic images."""
        inclusion_vols: List[Tuple[int, int]] = []
        eff_pad_delta = float(pad_radius_delta) if pad_radius_delta is not None else float(radius_delta)

        for cyl in cylinders:
            r_eff = float(cyl.radius + radius_delta)
            r_pad = float(cyl.radius + eff_pad_delta)
            wrapped_mid = domain.wrap_point(cyl.midpoint)
            base_shift = wrapped_mid - cyl.midpoint

            n_samples = (
                int(centerline_samples)
                if centerline_samples is not None
                else max(int(cyl.beam.num_elements) + 1, 9)
            )
            if cyl.continuous:
                z_periodic = bool(domain.periodic_axes[2])
                ends_base = cyl.get_centerline_points(
                    np.array([0.0, cyl.length], dtype=np.float64)
                ) + base_shift[np.newaxis, :]
                end_tans = cyl.get_centerline_tangents(
                    np.array([0.0, cyl.length], dtype=np.float64)
                )
                min_tz = min(
                    abs(float(end_tans[0, 2])),
                    abs(float(end_tans[1, 2])),
                    abs(float(cyl.direction[2])),
                )
                safe_tz = max(min_tz, 0.1)
                z_shortfall = max(
                    0.0,
                    float(ends_base[0, 2]) - float(domain.origin[2]),
                    float(domain.max_corner[2]) - float(ends_base[1, 2]),
                )
                tilt_pad = (
                    r_pad
                    * math.sqrt(max(0.0, 1.0 - min_tz * min_tz))
                    / safe_tz
                )
                pad_s = tilt_pad + (z_shortfall / safe_tz) + 0.75 * r_pad
                if z_periodic:
                    pad_s = min(pad_s, 0.45 * cyl.length)
                n_ext = max(n_samples + 4, 15)
                pts_ext, tans_ext = cyl.get_extended_centerline_points_and_tangents(
                    pad_s, n_ext, z_periodic=z_periodic
                )
                pts_world = pts_ext + base_shift[np.newaxis, :]
                tan0 = tans_ext[0]
                aabb_min = pts_world.min(axis=0) - r_eff
                aabb_max = pts_world.max(axis=0) + r_eff
                raw_shifts = domain.get_relevant_periodic_shifts(
                    aabb_min,
                    aabb_max,
                    margin=0.05 * r_eff,
                    include_zero=True,
                    max_image=None,
                )
                # Continuous cylinder already spans [z0 - pad, z1 + pad]; only tile lateral (x, y) shifts.
                z_eps = 1e-12 * float(domain.dims[2])
                shifts = [sh for sh in raw_shifts if abs(float(sh[2])) <= z_eps]
            else:
                aabb_min, aabb_max = cyl.get_aabb(shift=base_shift)
                if radius_delta > 0.0:
                    aabb_min = aabb_min - radius_delta
                    aabb_max = aabb_max + radius_delta
                shifts = domain.get_relevant_periodic_shifts(
                    aabb_min,
                    aabb_max,
                    margin=0.05 * r_eff,
                    include_zero=True,
                )
                s_vals = np.linspace(0.0, cyl.length, n_samples, dtype=np.float64)
                pts_world = cyl.get_centerline_points(s_vals) + base_shift[np.newaxis, :]
                tan0 = cyl.get_centerline_tangents(np.array([0.0], dtype=np.float64))[0]

            if not shifts:
                continue

            pts_norm = (pts_world - domain.origin[np.newaxis, :]) * scale_factor
            r_scaled = float(r_eff * scale_factor)

            is_straight = (
                cyl.max_deflection() <= 1e-10 * cyl.radius and not cyl.has_waviness
            )
            if is_straight:
                p0 = pts_norm[0]
                vec = pts_norm[-1] - pts_norm[0]
                vol_tag = gmsh.model.occ.addCylinder(
                    float(p0[0]),
                    float(p0[1]),
                    float(p0[2]),
                    float(vec[0]),
                    float(vec[1]),
                    float(vec[2]),
                    r_scaled,
                )
                base_dt = (3, int(vol_tag))
            elif cyl.continuous and domain.periodic_axes[2]:
                # Build a holonomy-free lofted solid via path-independent cross-section
                # frames so the OCC seam vertex on z=0 and z=Lz matches to machine precision.
                max_tx = float(np.max(np.abs(tans_ext[:, 0])))
                ref_axis = (
                    np.array([1.0, 0.0, 0.0], dtype=np.float64)
                    if max_tx < 0.85
                    else np.array([0.0, 1.0, 0.0], dtype=np.float64)
                )
                circle_tags: List[int] = []
                wire_tags: List[int] = []
                for p_n, t_k in zip(pts_norm, tans_ext):
                    tn = t_k / max(float(np.linalg.norm(t_k)), 1e-15)
                    uk = ref_axis - float(np.dot(ref_axis, tn)) * tn
                    uk /= max(float(np.linalg.norm(uk)), 1e-15)
                    ctag = gmsh.model.occ.addCircle(
                        float(p_n[0]),
                        float(p_n[1]),
                        float(p_n[2]),
                        r_scaled,
                        zAxis=[float(tn[0]), float(tn[1]), float(tn[2])],
                        xAxis=[float(uk[0]), float(uk[1]), float(uk[2])],
                    )
                    wtag = gmsh.model.occ.addWire([ctag])
                    circle_tags.append(int(ctag))
                    wire_tags.append(int(wtag))
                loft_out = gmsh.model.occ.addThruSections(wire_tags, makeSolid=True)
                loft_vols = [dt for dt in loft_out if dt[0] == 3]
                if not loft_vols:
                    raise RuntimeError(
                        f"OCC addThruSections did not return a 3D solid for cylinder {cyl.index}."
                    )
                base_dt = (3, int(loft_vols[0][1]))
                helper_entities = [(1, w) for w in wire_tags] + [(1, c) for c in circle_tags]
                gmsh.model.occ.remove(helper_entities, recursive=True)
            else:
                pt_tags = [
                    gmsh.model.occ.addPoint(float(p[0]), float(p[1]), float(p[2]))
                    for p in pts_norm
                ]
                spline_tag = gmsh.model.occ.addSpline(pt_tags)
                wire_tag = gmsh.model.occ.addWire([spline_tag])

                tan_norm = float(np.linalg.norm(tan0))
                if tan_norm <= 1e-15:
                    tan0 = cyl.direction
                else:
                    tan0 = tan0 / tan_norm

                disk_tag = gmsh.model.occ.addDisk(
                    float(pts_norm[0, 0]),
                    float(pts_norm[0, 1]),
                    float(pts_norm[0, 2]),
                    r_scaled,
                    r_scaled,
                    zAxis=[float(tan0[0]), float(tan0[1]), float(tan0[2])],
                )
                pipe_out = gmsh.model.occ.addPipe(
                    [(2, disk_tag)], wire_tag, trihedron="DiscreteTrihedron"
                )
                pipe_vols = [dt for dt in pipe_out if dt[0] == 3]
                if not pipe_vols:
                    raise RuntimeError(
                        f"OCC addPipe did not return a 3D solid for cylinder {cyl.index}."
                    )
                base_dt = (3, int(pipe_vols[0][1]))
                helper_entities = (
                    [(2, disk_tag), (1, wire_tag), (1, spline_tag)]
                    + [(0, t) for t in pt_tags]
                )
                gmsh.model.occ.remove(helper_entities, recursive=True)

            has_zero = False
            for shift in shifts:
                if float(np.linalg.norm(shift)) <= 1e-15:
                    has_zero = True
                    continue
                copied = gmsh.model.occ.copy([base_dt])
                delta = shift * scale_factor
                gmsh.model.occ.translate(
                    copied, float(delta[0]), float(delta[1]), float(delta[2])
                )
                inclusion_vols.extend(dt for dt in copied if dt[0] == 3)

            if has_zero:
                inclusion_vols.append(base_dt)
            else:
                gmsh.model.occ.remove([base_dt], recursive=True)

        return inclusion_vols


class RigidNURBSMesher3D(_BasePackingMesher3D):
    """Conforming 3D volume mesher for :class:`RigidNURBSParticle3D` packings.

    Splits each closed genus-0 NURBS surface into two exact clamped azimuthal
    half-patches via in-house Boehm knot insertion and sews them into a
    watertight OpenCASCADE solid before boolean clipping and fragmentation.
    """

    def __init__(self, mesh_name: str = "RigidNURBSRVE3D") -> None:
        super().__init__(mesh_name=mesh_name)

    def create_mesh(
        self,
        particles: Sequence[RigidNURBSParticle3D],
        domain: BoxDomain3D,
        *,
        mesh_size_factor: Optional[float] = None,
        visualize_gui: bool = False,
        check_periodicity: bool = False,
        surface_groups: bool = False,
        composite_surface_groups: bool = False,
        anchor_node_groups: bool = False,
        interface_group: bool = False,
        uniform_mesh: bool = True,
        particle_mesh_size: Optional[float] = None,
        matrix_mesh_size: Optional[float] = None,
        boundary_mesh_size: Optional[float] = None,
        interface_refinement_distance: Optional[float] = None,
        boundary_refinement_distance: Optional[float] = None,
        inclusion_group_name: str = "Particles",
        voids: Optional[Sequence[RigidNURBSParticle3D]] = None,
        void_surface_group: bool = False,
        void_mesh_size: Optional[float] = None,
        mirror_across_symmetric: bool = False,
        prune_floating_islands: bool = True,
        verbose: bool = False,
        coating: Optional[CoatingSpec] = None,
        cohesive_interfaces: Optional[Sequence[Tuple[str, str]]] = None,
        cohesive_group_names: Optional[Dict[Tuple[str, str], str]] = None,
        mesh_controls: Optional[MeshControls] = None,
    ) -> Mesh3DResult:
        """Generate a conforming 3D tetrahedral mesh for a rigid NURBS particle packing."""
        if coating is not None and not isinstance(coating, CoatingSpec):
            raise ValueError(
                f"coating must be a CoatingSpec instance or None, got {type(coating).__name__}."
            )
        part_list = list(particles)
        for part in part_list:
            if not isinstance(part, RigidNURBSParticle3D):
                raise ValueError(
                    "All elements of particles must be RigidNURBSParticle3D instances, "
                    f"got {type(part).__name__}."
                )

        void_list = list(voids) if voids is not None else []
        for vd in void_list:
            if not isinstance(vd, RigidNURBSParticle3D):
                raise ValueError(
                    "All elements of voids must be RigidNURBSVoid3D or RigidNURBSParticle3D "
                    f"instances, got {type(vd).__name__}."
                )

        # Precompute & validate normal-offset NURBS particle layers before launching Gmsh
        coating_particle_layers: List[Tuple[str, List[RigidNURBSParticle3D]]] = []
        if coating is not None and part_list:
            layer_names = coating.layer_group_names()
            for lname, cum_t in zip(layer_names, coating.cumulative_thicknesses):
                offset_parts: List[RigidNURBSParticle3D] = []
                for p in part_list:
                    off_shape = offset_closed_nurbs_shape(p.shape, cum_t)
                    offset_parts.append(
                        RigidNURBSParticle3D(
                            index=p.index,
                            shape=off_shape,
                            position=p.position,
                            quaternion=p.quaternion,
                        )
                    )
                coating_particle_layers.append((lname, offset_parts))

        avg_radius = (
            float(
                np.mean(
                    [p.shape.compute_shape_metrics().equivalent_radius for p in part_list]
                )
            )
            if part_list
            else None
        )
        avg_void_radius = (
            float(
                np.mean(
                    [v.shape.compute_shape_metrics().equivalent_radius for v in void_list]
                )
            )
            if void_list
            else None
        )

        def _build_solids(
            dom: BoxDomain3D, scale_factor: float
        ) -> List[Tuple[int, int]]:
            return self._build_nurbs_body_solids(part_list, dom, scale_factor)

        def _build_coating_layers(
            dom: BoxDomain3D, scale_factor: float
        ) -> List[Tuple[str, List[Tuple[int, int]]]]:
            return [
                (lname, self._build_nurbs_body_solids(offset_parts, dom, scale_factor))
                for lname, offset_parts in coating_particle_layers
            ]

        def _build_voids(
            dom: BoxDomain3D, scale_factor: float
        ) -> List[Tuple[int, int]]:
            return self._build_nurbs_body_solids(
                void_list,
                dom,
                scale_factor,
                mirror_across_symmetric=mirror_across_symmetric,
            )

        return self._run_meshing_pipeline(
            domain=domain,
            build_inclusion_solids=_build_solids,
            avg_inclusion_radius=avg_radius,
            mesh_size_factor=mesh_size_factor,
            visualize_gui=visualize_gui,
            check_periodicity=check_periodicity,
            surface_groups=surface_groups,
            composite_surface_groups=composite_surface_groups,
            anchor_node_groups=anchor_node_groups,
            interface_group=interface_group,
            uniform_mesh=uniform_mesh,
            inclusion_mesh_size=particle_mesh_size,
            inclusion_mesh_size_name="particle_mesh_size",
            matrix_mesh_size=matrix_mesh_size,
            boundary_mesh_size=boundary_mesh_size,
            interface_refinement_distance=interface_refinement_distance,
            boundary_refinement_distance=boundary_refinement_distance,
            inclusion_group_name=inclusion_group_name,
            verbose=verbose,
            build_void_solids=_build_voids if void_list else None,
            avg_void_radius=avg_void_radius,
            void_surface_group=void_surface_group,
            void_mesh_size=void_mesh_size,
            prune_floating_islands=prune_floating_islands,
            build_coating_layer_solids=(
                _build_coating_layers if coating_particle_layers else None
            ),
            coating=coating,
            cohesive_interfaces=cohesive_interfaces,
            cohesive_group_names=cohesive_group_names,
            mesh_controls=mesh_controls,
        )

    def _build_single_nurbs_solid(
        self,
        particle: RigidNURBSParticle3D,
        domain: BoxDomain3D,
        base_shift: np.ndarray,
        scale_factor: float,
        invert_v: bool,
    ) -> Tuple[int, int]:
        """Build one sewn 2-patch watertight OCC NURBS solid in normalized coordinates."""
        return self._build_single_nurbs_solid_at_origin(
            particle, domain.origin, base_shift, scale_factor, invert_v=invert_v
        )

    def _build_particle_solids(
        self,
        particles: Sequence[RigidNURBSParticle3D],
        domain: BoxDomain3D,
        scale_factor: float,
    ) -> List[Tuple[int, int]]:
        """Construct normalized OCC solids for all NURBS particles and periodic images."""
        return self._build_nurbs_body_solids(particles, domain, scale_factor)


class VoidMesher3D(_BasePackingMesher3D):
    """Conforming 3D volume mesher for porous pure-matrix RVEs with subtracted NURBS voids."""

    def __init__(self, mesh_name: str = "VoidPackingRVE3D") -> None:
        super().__init__(mesh_name=mesh_name)

    def create_mesh(
        self,
        voids: Sequence[RigidNURBSParticle3D],
        domain: BoxDomain3D,
        *,
        mesh_size_factor: Optional[float] = None,
        visualize_gui: bool = False,
        check_periodicity: bool = False,
        surface_groups: bool = False,
        composite_surface_groups: bool = False,
        anchor_node_groups: bool = False,
        void_surface_group: bool = False,
        uniform_mesh: bool = True,
        void_mesh_size: Optional[float] = None,
        matrix_mesh_size: Optional[float] = None,
        boundary_mesh_size: Optional[float] = None,
        interface_refinement_distance: Optional[float] = None,
        boundary_refinement_distance: Optional[float] = None,
        mirror_across_symmetric: bool = False,
        prune_floating_islands: bool = True,
        verbose: bool = False,
        mesh_controls: Optional[MeshControls] = None,
    ) -> Mesh3DResult:
        """Generate a conforming porous 3D tetrahedral mesh with voids subtracted from Matrix."""
        void_list = list(voids)
        for vd in void_list:
            if not isinstance(vd, RigidNURBSParticle3D):
                raise ValueError(
                    "All elements of voids must be RigidNURBSVoid3D or RigidNURBSParticle3D "
                    f"instances, got {type(vd).__name__}."
                )

        avg_void_radius = (
            float(
                np.mean(
                    [v.shape.compute_shape_metrics().equivalent_radius for v in void_list]
                )
            )
            if void_list
            else None
        )

        def _build_empty(
            dom: BoxDomain3D, scale_factor: float
        ) -> List[Tuple[int, int]]:
            return []

        def _build_voids(
            dom: BoxDomain3D, scale_factor: float
        ) -> List[Tuple[int, int]]:
            return self._build_nurbs_body_solids(
                void_list,
                dom,
                scale_factor,
                mirror_across_symmetric=mirror_across_symmetric,
            )

        return self._run_meshing_pipeline(
            domain=domain,
            build_inclusion_solids=_build_empty,
            avg_inclusion_radius=None,
            mesh_size_factor=mesh_size_factor,
            visualize_gui=visualize_gui,
            check_periodicity=check_periodicity,
            surface_groups=surface_groups,
            composite_surface_groups=composite_surface_groups,
            anchor_node_groups=anchor_node_groups,
            interface_group=False,
            uniform_mesh=uniform_mesh,
            inclusion_mesh_size=void_mesh_size,
            inclusion_mesh_size_name="void_mesh_size",
            matrix_mesh_size=matrix_mesh_size,
            boundary_mesh_size=boundary_mesh_size,
            interface_refinement_distance=interface_refinement_distance,
            boundary_refinement_distance=boundary_refinement_distance,
            inclusion_group_name="Voids",
            verbose=verbose,
            build_void_solids=_build_voids if void_list else None,
            avg_void_radius=avg_void_radius,
            void_surface_group=void_surface_group,
            void_mesh_size=void_mesh_size,
            prune_floating_islands=prune_floating_islands,
            mesh_controls=mesh_controls,
        )


def _is_interphase_group_name(name: str) -> bool:
    return name == "Interphase" or name.startswith("Interphase_")


def _is_ply_fiber_group_name(name: str) -> bool:
    return name.startswith("Ply_") and name.endswith("_Fibers")


def _is_cohesive_group_name(name: str) -> bool:
    return name.startswith("Cohesive_")


def _is_zero_thickness_wedge6_entity(
    vtag: int,
    ntags_sorted: np.ndarray,
    coords_sorted: np.ndarray,
    zero_thick_tol: float,
) -> bool:
    """Return True iff dim-3 entity ``vtag`` contains only zero-thickness ``wedge6`` elements."""
    elem_types, _, elem_nodes_list = gmsh.model.mesh.getElements(3, int(vtag))
    found_wedge = False
    for etype, enodes in zip(elem_types, elem_nodes_list):
        if len(enodes) == 0:
            continue
        if int(etype) != 6:
            return False
        found_wedge = True
        raw = np.asarray(enodes, dtype=np.int64).reshape(-1, 6)
        mapped = np.searchsorted(ntags_sorted, raw)
        for k in range(3):
            diff = coords_sorted[mapped[:, k]] - coords_sorted[mapped[:, k + 3]]
            if float(np.max(np.linalg.norm(diff, axis=1))) > zero_thick_tol:
                return False
    return found_wedge


def verify_3d_volume_mesh(
    msh_path: str,
    domain: Optional[Union[BoxDomain3D, PrismDomain3D]] = None,
    *,
    inclusion_group_name: Optional[str] = None,
    check_periodicity: Optional[bool] = None,
    periodicity_tol: Optional[float] = None,
    volume_tol_rel: float = 1e-2,
    has_voids: Optional[bool] = None,
    expected_void_volume: Optional[float] = None,
    phase_groups: Optional[Sequence[str]] = None,
    cohesive_group_names: Optional[Sequence[str]] = None,
) -> Mesh3DQualityReport:
    """Independently reload a ``.msh`` file and verify 3D quality, conformance, and periodicity.

    Supports single-inclusion, multi-phase hybrid, coated/interphase, laminated,
    and porous RVEs with subtracted 3D void cavities across both
    :class:`BoxDomain3D` and extruded :class:`PrismDomain3D` domains.
    """
    _check_gmsh()
    path = Path(msh_path)
    if not path.is_file():
        raise FileNotFoundError(f"Mesh file does not exist: {msh_path}")
    if domain is not None and not isinstance(domain, (BoxDomain3D, PrismDomain3D)):
        raise ValueError(
            f"domain must be a BoxDomain3D or PrismDomain3D instance, got {type(domain).__name__}."
        )
    vol_tol = _validate_positive_finite(volume_tol_rel, "volume_tol_rel")
    assert vol_tol is not None
    per_tol_opt = _validate_positive_finite(periodicity_tol, "periodicity_tol")
    if expected_void_volume is not None:
        if isinstance(expected_void_volume, bool) or not math.isfinite(float(expected_void_volume)) or float(expected_void_volume) < 0.0:
            raise ValueError(
                f"expected_void_volume must be a non-negative finite number, got {expected_void_volume!r}."
            )

    do_check_periodicity = (
        bool(check_periodicity)
        if check_periodicity is not None
        else (domain is not None and any(domain.periodic_axes))
    )
    if do_check_periodicity and domain is None:
        raise ValueError("domain must be provided when check_periodicity=True.")

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.open(str(path))

        node_tags, coords_flat, _ = gmsh.model.mesh.getNodes()
        num_nodes = int(len(node_tags))
        if num_nodes > 0:
            ntags_arr = np.asarray(node_tags, dtype=np.int64)
            coords_arr = np.asarray(coords_flat, dtype=np.float64).reshape(-1, 3)
            order = np.argsort(ntags_arr)
            ntags_sorted = ntags_arr[order]
            coords_sorted = coords_arr[order]
        else:
            ntags_sorted = np.empty((0,), dtype=np.int64)
            coords_sorted = np.empty((0, 3), dtype=np.float64)

        raw_phys = gmsh.model.getPhysicalGroups()
        physical_groups = tuple(
            (int(dim), gmsh.model.getPhysicalName(dim, tag)) for dim, tag in raw_phys
        )

        # Map dim=3 physical group names -> sets of volume entity tags
        vol_group_entities: Dict[str, Set[int]] = {}
        for dim, tag in raw_phys:
            if int(dim) != 3:
                continue
            name = gmsh.model.getPhysicalName(dim, tag)
            ent_tags = gmsh.model.getEntitiesForPhysicalGroup(3, tag)
            vol_group_entities.setdefault(name, set()).update(int(e) for e in ent_tags)

        # Separate cohesive dim-3 groups from bulk dim-3 groups (prefix, explicit, or zero-thickness wedge6)
        explicit_coh_set: Set[str] = (
            {str(g) for g in cohesive_group_names}
            if cohesive_group_names is not None
            else set()
        )
        mesh_extent = (
            max(
                float(
                    np.linalg.norm(
                        np.max(coords_sorted, axis=0) - np.min(coords_sorted, axis=0)
                    )
                ),
                1e-12,
            )
            if num_nodes > 0
            else 1.0
        )
        zt_tol = 1e-12 * mesh_extent

        detected_cohesive_groups: List[str] = []
        for g in sorted(vol_group_entities.keys()):
            ents = vol_group_entities[g]
            if (
                _is_cohesive_group_name(g)
                or g in explicit_coh_set
                or (
                    bool(ents)
                    and all(
                        _is_zero_thickness_wedge6_entity(
                            et, ntags_sorted, coords_sorted, zt_tol
                        )
                        for et in ents
                    )
                )
            ):
                detected_cohesive_groups.append(g)

        detected_cohesive_set = set(detected_cohesive_groups)
        cohesive_entities: Set[int] = set()
        for cg in detected_cohesive_groups:
            cohesive_entities.update(vol_group_entities[cg])

        bulk_candidate_names = [
            g for g in vol_group_entities if g not in detected_cohesive_set
        ]

        # Determine recognized bulk phase groups
        recognized_bulk_names: Set[str] = set()
        if phase_groups is not None:
            recognized_bulk_names.add("Matrix")
            recognized_bulk_names.update(str(g) for g in phase_groups)
            if inclusion_group_name is not None:
                recognized_bulk_names.add(inclusion_group_name)
        elif inclusion_group_name is not None:
            recognized_bulk_names.add("Matrix")
            recognized_bulk_names.add(inclusion_group_name)
            for g in bulk_candidate_names:
                if _is_interphase_group_name(g) or g == "Interply":
                    recognized_bulk_names.add(g)
        else:
            has_known_inclusion = False
            for g in bulk_candidate_names:
                if (
                    g in ("Matrix", "Fibers", "Particles", "Interply")
                    or _is_interphase_group_name(g)
                    or _is_ply_fiber_group_name(g)
                ):
                    recognized_bulk_names.add(g)
                    if g in ("Fibers", "Particles") or _is_ply_fiber_group_name(g):
                        has_known_inclusion = True
            if not has_known_inclusion:
                other_names = [
                    g
                    for g in bulk_candidate_names
                    if g not in recognized_bulk_names
                ]
                if other_names:
                    recognized_bulk_names.add(other_names[0])

        # Build entity -> list of recognized bulk group names
        entity_to_bulk_groups: Dict[int, List[str]] = {}
        for gname in sorted(recognized_bulk_names):
            for etag in vol_group_entities.get(gname, set()):
                entity_to_bulk_groups.setdefault(etag, []).append(gname)

        phase_tet_chunks: Dict[str, List[np.ndarray]] = {}
        unassigned_3d_elements = 0
        cohesive_element_count = 0

        phase_vol_entities: Dict[str, List[int]] = {}
        phase_tet_chunks: Dict[str, List[np.ndarray]] = {}
        phase_general_faces: Dict[
            str, List[Tuple[Tuple[int, ...], Tuple[int, ...]]]
        ] = {}
        seen_bulk_etypes: Set[int] = set()
        unassigned_3d_elements = 0
        cohesive_element_count = 0

        for _, vtag in gmsh.model.getEntities(3):
            ivtag = int(vtag)
            elem_types, elem_tags_list, elem_nodes_list = gmsh.model.mesh.getElements(
                3, ivtag
            )
            if ivtag in cohesive_entities and ivtag not in entity_to_bulk_groups:
                for etags in elem_tags_list:
                    cohesive_element_count += int(len(etags))
                continue

            assigned_groups = entity_to_bulk_groups.get(ivtag, [])
            if len(assigned_groups) != 1:
                for etags in elem_tags_list:
                    unassigned_3d_elements += int(len(etags))
                continue

            gname = assigned_groups[0]
            has_valid_3d_on_ent = False
            for etype, etags, enodes in zip(
                elem_types, elem_tags_list, elem_nodes_list
            ):
                count = int(len(etags))
                if count == 0:
                    continue
                iet = int(etype)
                if iet not in _ELEMENT_3D_FACES:
                    unassigned_3d_elements += count
                    continue
                has_valid_3d_on_ent = True
                seen_bulk_etypes.add(iet)
                n_per_el = len(enodes) // count
                mapped = np.searchsorted(
                    ntags_sorted,
                    np.asarray(enodes, dtype=np.int64).reshape(count, n_per_el),
                )
                if iet == 4:
                    phase_tet_chunks.setdefault(gname, []).append(mapped)
                face_defs = _ELEMENT_3D_FACES[iet]
                g_faces = phase_general_faces.setdefault(gname, [])
                for all_loc, prim_loc in face_defs:
                    all_cols = np.sort(mapped[:, list(all_loc)], axis=1)
                    prim_cols = mapped[:, list(prim_loc)]
                    for row_a, row_p in zip(all_cols, prim_cols):
                        g_faces.append(
                            (
                                tuple(int(x) for x in row_a),
                                tuple(int(x) for x in row_p),
                            )
                        )

            if has_valid_3d_on_ent:
                phase_vol_entities.setdefault(gname, []).append(ivtag)

        is_pure_tet4 = seen_bulk_etypes.issubset({4})
        gmsh_metrics_3d: Optional[Dict[str, Any]] = None
        if not is_pure_tet4:
            gmsh_metrics_3d = compute_gmsh_3d_volume_metrics(phase_vol_entities)

        phase_tets: Dict[str, np.ndarray] = {
            gname: np.vstack(chunks)
            for gname, chunks in phase_tet_chunks.items()
            if chunks
        }
    finally:
        if gmsh.isInitialized():
            gmsh.finalize()

    if is_pure_tet4:
        phase_volumes: Dict[str, float] = {}
        phase_elem_counts: Dict[str, int] = {}
        vol_chunks: List[np.ndarray] = []

        for gname in sorted(phase_tets.keys()):
            tets_g = phase_tets[gname]
            vols_g = _signed_tet_volumes(coords_sorted, tets_g)
            phase_volumes[gname] = float(np.sum(vols_g))
            phase_elem_counts[gname] = int(len(tets_g))
            if len(vols_g) > 0:
                vol_chunks.append(vols_g)

        all_vols = (
            np.concatenate(vol_chunks)
            if vol_chunks
            else np.empty((0,), dtype=np.float64)
        )
        num_elements = int(sum(phase_elem_counts.values()))

        if num_elements > 0:
            min_vol = float(np.min(all_vols))
            max_vol = float(np.max(all_vols))
            inverted_count = int(np.sum(all_vols <= 0.0))
        else:
            min_vol = 0.0
            max_vol = 0.0
            inverted_count = 0
        elem_order_out = 1
        elem_types_out: Tuple[int, ...] = (4,) if num_elements > 0 else ()
        elem_type_counts_out: Dict[str, int] = (
            {"tet4": num_elements} if num_elements > 0 else {}
        )
        min_jac_out = 6.0 * min_vol
        max_jac_out = 6.0 * max_vol
        active_phase_names = sorted(phase_tets.keys())
    else:
        assert gmsh_metrics_3d is not None
        phase_volumes = {
            k: float(v)
            for k, v in gmsh_metrics_3d["phase_volumes"].items()
            if gmsh_metrics_3d["phase_elem_counts"].get(k, 0) > 0
        }
        phase_elem_counts = {
            k: int(c)
            for k, c in gmsh_metrics_3d["phase_elem_counts"].items()
            if c > 0
        }
        num_elements = int(gmsh_metrics_3d["num_elements"])
        min_vol = float(gmsh_metrics_3d["min_element_volume"])
        max_vol = float(gmsh_metrics_3d["max_element_volume"])
        min_jac_out = float(gmsh_metrics_3d["min_jacobian"])
        max_jac_out = float(gmsh_metrics_3d["max_jacobian"])
        inverted_count = int(gmsh_metrics_3d["inverted_element_count"])
        elem_order_out = int(gmsh_metrics_3d["element_order"])
        elem_types_out = tuple(gmsh_metrics_3d["element_types"])
        elem_type_counts_out = dict(gmsh_metrics_3d["element_type_counts"])
        active_phase_names = sorted(phase_elem_counts.keys())

    matrix_volume = phase_volumes.get("Matrix", 0.0)
    num_mat = phase_elem_counts.get("Matrix", 0)

    interphase_layer_volumes = tuple(
        (g, phase_volumes[g])
        for g in sorted(phase_volumes.keys())
        if _is_interphase_group_name(g)
    )
    interphase_volume = float(sum(v for _, v in interphase_layer_volumes))
    num_interphase_elements = int(
        sum(phase_elem_counts[g] for g, _ in interphase_layer_volumes)
    )

    if inclusion_group_name is not None:
        inc_group_list = [inclusion_group_name]
    else:
        inc_group_list = [
            g
            for g in sorted(phase_volumes.keys())
            if g != "Matrix" and g != "Interply" and not _is_interphase_group_name(g)
        ]

    inclusion_volume = float(sum(phase_volumes.get(g, 0.0) for g in inc_group_list))
    num_inc = int(sum(phase_elem_counts.get(g, 0) for g in inc_group_list))
    total_volume = float(sum(phase_volumes.values()))
    vf = inclusion_volume / total_volume if total_volume > 0.0 else 0.0

    extent = float(np.linalg.norm(domain.dims)) if domain is not None else 0.0
    has_void_pg = any(dim == 2 and name == "VoidSurface" for dim, name in physical_groups)
    if has_voids is not None:
        eff_has_voids = bool(has_voids)
    else:
        eff_has_voids = bool(
            has_void_pg
            or expected_void_volume is not None
            or (domain is not None and total_volume < domain.volume * (1.0 - 5e-4))
        )

    # Multi-phase topological conformal shared interface & closed 2-manifold exterior shell verification
    non_manifold_total = 0
    bad_boundary_edge_count = 0
    void_surface_face_count = 0

    if is_pure_tet4:
        phase_bnd_list: List[np.ndarray] = []
        for gname in sorted(phase_tets.keys()):
            bnd_g, nm_g = _extract_material_boundary_faces(phase_tets[gname])
            non_manifold_total += nm_g
            if bnd_g.shape[0] > 0:
                phase_bnd_list.append(bnd_g)

        if len(phase_bnd_list) >= 2:
            all_bnd = np.vstack(phase_bnd_list)
            uniq_bnd, bnd_counts = np.unique(all_bnd, axis=0, return_counts=True)
            shared_interface_face_count = int(np.sum(bnd_counts == 2))
            non_manifold_total += int(np.sum(bnd_counts > 2))
            exterior_tris = uniq_bnd[bnd_counts == 1]
        elif len(phase_bnd_list) == 1:
            shared_interface_face_count = 0
            exterior_tris = phase_bnd_list[0]
        else:
            shared_interface_face_count = 0
            exterior_tris = np.empty((0, 3), dtype=np.int64)

        if exterior_tris.shape[0] > 0:
            ext_edges = np.vstack(
                (
                    exterior_tris[:, [0, 1]],
                    exterior_tris[:, [1, 2]],
                    exterior_tris[:, [2, 0]],
                )
            )
            ext_edges = np.sort(ext_edges, axis=1)
            _, edge_counts = np.unique(ext_edges, axis=0, return_counts=True)
            bad_boundary_edge_count = int(np.sum(edge_counts != 2))

        if domain is not None and exterior_tris.shape[0] > 0:
            ext_tol = max(extent * 1e-4, 1e-12)
            p0 = coords_sorted[exterior_tris[:, 0]]
            p1 = coords_sorted[exterior_tris[:, 1]]
            p2 = coords_sorted[exterior_tris[:, 2]]
            on_box = np.zeros(exterior_tris.shape[0], dtype=bool)
            for face in domain.boundaries:
                d0 = np.abs(face.get_signed_distance(p0))
                d1 = np.abs(face.get_signed_distance(p1))
                d2 = np.abs(face.get_signed_distance(p2))
                on_box |= (d0 <= ext_tol) & (d1 <= ext_tol) & (d2 <= ext_tol)
            off_box_count = int(np.sum(~on_box))
        else:
            off_box_count = 0

        ext_all_node_indices = (
            np.unique(exterior_tris.ravel())
            if exterior_tris.shape[0] > 0
            else np.empty((0,), dtype=np.int64)
        )
    else:
        # General mixed tri/quad + linear/quadratic 3D face conformance
        phase_bnd_records: List[Tuple[Tuple[int, ...], Tuple[int, ...]]] = []
        for gname in active_phase_names:
            flist = phase_general_faces.get(gname, [])
            f_counts: Dict[Tuple[int, ...], int] = {}
            f_prim_map: Dict[Tuple[int, ...], Tuple[int, ...]] = {}
            prim_to_all: Dict[Tuple[int, ...], Set[Tuple[int, ...]]] = {}
            for all_k, cyc_p in flist:
                f_counts[all_k] = f_counts.get(all_k, 0) + 1
                f_prim_map[all_k] = cyc_p
                prim_sorted = tuple(sorted(cyc_p))
                prim_to_all.setdefault(prim_sorted, set()).add(all_k)
            for prim_s, full_set in prim_to_all.items():
                if len(full_set) > 1:
                    non_manifold_total += len(full_set) - 1
            for all_k, cnt in f_counts.items():
                if cnt == 1:
                    phase_bnd_records.append((all_k, f_prim_map[all_k]))
                elif cnt > 2:
                    non_manifold_total += cnt - 2

        cross_counts: Dict[Tuple[int, ...], int] = {}
        cross_prim_map: Dict[Tuple[int, ...], Tuple[int, ...]] = {}
        cross_prim_to_all: Dict[Tuple[int, ...], Set[Tuple[int, ...]]] = {}
        for all_k, cyc_p in phase_bnd_records:
            cross_counts[all_k] = cross_counts.get(all_k, 0) + 1
            cross_prim_map[all_k] = cyc_p
            prim_s = tuple(sorted(cyc_p))
            cross_prim_to_all.setdefault(prim_s, set()).add(all_k)

        if not detected_cohesive_set:
            for prim_s, full_set in cross_prim_to_all.items():
                if len(full_set) > 1:
                    non_manifold_total += len(full_set) - 1

        shared_interface_face_count = int(sum(1 for c in cross_counts.values() if c == 2))
        non_manifold_total += int(sum(c - 2 for c in cross_counts.values() if c > 2))

        ext_records = [
            (all_k, cross_prim_map[all_k])
            for all_k, c in cross_counts.items()
            if c == 1
        ]

        # Closed 2-manifold exterior shell check via undirected primary-corner perimeter edges
        perim_edge_counts: Dict[Tuple[int, int], int] = {}
        tri_rows: List[Tuple[int, int, int]] = []
        off_box_count = 0
        ext_tol = max(extent * 1e-4, 1e-12)
        all_ext_nids: Set[int] = set()

        for all_k, cyc_p in ext_records:
            all_ext_nids.update(all_k)
            m_c = len(cyc_p)
            for k in range(m_c):
                u = cyc_p[k]
                v = cyc_p[(k + 1) % m_c]
                ek = (u, v) if u < v else (v, u)
                perim_edge_counts[ek] = perim_edge_counts.get(ek, 0) + 1
            if m_c == 3:
                tri_rows.append((cyc_p[0], cyc_p[1], cyc_p[2]))
            elif m_c == 4:
                tri_rows.append((cyc_p[0], cyc_p[1], cyc_p[2]))
                tri_rows.append((cyc_p[0], cyc_p[2], cyc_p[3]))

            if domain is not None:
                c_pts = coords_sorted[list(cyc_p)]
                face_on_box = any(
                    bool(np.all(np.abs(bface.get_signed_distance(c_pts)) <= ext_tol))
                    for bface in domain.boundaries
                )
                if not face_on_box:
                    off_box_count += 1

        bad_boundary_edge_count = int(
            sum(1 for cnt in perim_edge_counts.values() if cnt != 2)
        )
        exterior_tris = (
            np.asarray(tri_rows, dtype=np.int64)
            if tri_rows
            else np.empty((0, 3), dtype=np.int64)
        )
        ext_all_node_indices = (
            np.asarray(sorted(all_ext_nids), dtype=np.int64)
            if all_ext_nids
            else np.empty((0,), dtype=np.int64)
        )

    if domain is not None:
        if eff_has_voids:
            void_surface_face_count = off_box_count
            non_conformal_internal_face_count = non_manifold_total + bad_boundary_edge_count
        else:
            non_conformal_internal_face_count = (
                off_box_count + non_manifold_total + bad_boundary_edge_count
            )
    else:
        non_conformal_internal_face_count = non_manifold_total + bad_boundary_edge_count

    num_nonempty_phases = len(active_phase_names)
    if num_nonempty_phases >= 2:
        conformal_interface = bool(
            (shared_interface_face_count > 0 or eff_has_voids)
            and non_conformal_internal_face_count == 0
        )
    else:
        conformal_interface = bool(non_conformal_internal_face_count == 0)

    # Volume conservation & effective phase fractions
    if domain is not None and domain.volume > 0.0:
        dom_vol = float(domain.volume)
        void_volume = max(0.0, dom_vol - total_volume) if eff_has_voids else 0.0
        void_vf = void_volume / dom_vol
        eff_inc_vf = inclusion_volume / dom_vol
        eff_mat_vf = matrix_volume / dom_vol
        inter_vf = interphase_volume / dom_vol
        if expected_void_volume is not None:
            vol_ok = bool(
                abs((total_volume + float(expected_void_volume)) - dom_vol) / dom_vol
                <= vol_tol
            )
        elif eff_has_voids:
            vol_ok = bool(0.0 < total_volume <= dom_vol * (1.0 + vol_tol))
        else:
            vol_ok = bool(abs(total_volume - dom_vol) / dom_vol <= vol_tol)
    else:
        void_volume = 0.0
        void_vf = 0.0
        eff_inc_vf = vf
        eff_mat_vf = matrix_volume / total_volume if total_volume > 0.0 else 0.0
        inter_vf = interphase_volume / total_volume if total_volume > 0.0 else 0.0
        vol_ok = True

    # Geometric periodic face-node & perforated face-area verification
    periodic_max_discrepancies: Dict[str, float] = {}
    if do_check_periodicity and domain is not None:
        periodicity_checked = True
        periodicity_passed = True
        face_tol = max(extent * 1e-5, 1e-12)
        per_tol = per_tol_opt if per_tol_opt is not None else max(extent * 1e-5, 1e-12)

        if ext_all_node_indices.size > 0 and exterior_tris.shape[0] > 0:
            ext_coords = coords_sorted[ext_all_node_indices]
            fp0 = coords_sorted[exterior_tris[:, 0]]
            fp1 = coords_sorted[exterior_tris[:, 1]]
            fp2 = coords_sorted[exterior_tris[:, 2]]
            face_areas = 0.5 * np.linalg.norm(np.cross(fp1 - fp0, fp2 - fp0), axis=1)
        else:
            ext_coords = np.empty((0, 3), dtype=np.float64)
            fp0 = fp1 = fp2 = np.empty((0, 3), dtype=np.float64)
            face_areas = np.empty((0,), dtype=np.float64)

        def _check_face_pair(
            pair_name: str,
            f_min,
            f_max,
            shift_vec: np.ndarray,
        ) -> None:
            nonlocal periodicity_passed
            if len(ext_coords) == 0:
                periodic_max_discrepancies[pair_name] = math.inf
                periodicity_passed = False
                return

            d_min_pts = np.abs(f_min.get_signed_distance(ext_coords))
            d_max_pts = np.abs(f_max.get_signed_distance(ext_coords))
            prim_pts = ext_coords[d_min_pts <= face_tol]
            sec_pts = ext_coords[d_max_pts <= face_tol]
            if len(prim_pts) == 0 or len(sec_pts) == 0:
                periodic_max_discrepancies[pair_name] = math.inf
                periodicity_passed = False
                return

            d_fwd, _ = KDTree(sec_pts).query(prim_pts + shift_vec, k=1)
            d_bwd, _ = KDTree(prim_pts).query(sec_pts - shift_vec, k=1)
            max_disc = max(float(np.max(d_fwd)), float(np.max(d_bwd)))
            periodic_max_discrepancies[pair_name] = max_disc
            if len(prim_pts) != len(sec_pts) or max_disc > per_tol:
                periodicity_passed = False
                return

            # Also verify perforated solid face areas match across periodic pair
            if len(face_areas) > 0:
                on_fmin = (
                    (np.abs(f_min.get_signed_distance(fp0)) <= face_tol)
                    & (np.abs(f_min.get_signed_distance(fp1)) <= face_tol)
                    & (np.abs(f_min.get_signed_distance(fp2)) <= face_tol)
                )
                on_fmax = (
                    (np.abs(f_max.get_signed_distance(fp0)) <= face_tol)
                    & (np.abs(f_max.get_signed_distance(fp1)) <= face_tol)
                    & (np.abs(f_max.get_signed_distance(fp2)) <= face_tol)
                )
                area_min = float(np.sum(face_areas[on_fmin]))
                area_max = float(np.sum(face_areas[on_fmax]))
                ref_area = max(area_min, area_max, 1e-12 * extent * extent)
                if abs(area_min - area_max) > 2e-3 * ref_area:
                    periodicity_passed = False

        if isinstance(domain, BoxDomain3D):
            for axis in range(3):
                if not domain.periodic_axes[axis]:
                    continue
                axis_name = _AXIS_NAMES[axis]
                f_min = domain.boundaries[2 * axis]
                f_max = domain.boundaries[2 * axis + 1]
                shift_vec = np.zeros(3, dtype=np.float64)
                shift_vec[axis] = float(domain.dims[axis])
                _check_face_pair(axis_name, f_min, f_max, shift_vec)
        else:
            for b in domain.boundaries_2d:
                if (
                    b.type is BoundaryType.PERIODIC
                    and b.pair is not None
                    and b.index < b.pair.index
                ):
                    f_min = domain.face_map[f"side_{b.index}"]
                    f_max = domain.face_map[f"side_{b.pair.index}"]
                    pvec2 = b.get_periodic_vector()
                    if pvec2 is not None:
                        shift_vec = np.array(
                            [float(pvec2[0]), float(pvec2[1]), 0.0], dtype=np.float64
                        )
                        _check_face_pair(f"edge_{b.index}", f_min, f_max, shift_vec)
            if domain.periodic_z:
                f_bot = domain.face_map["bottom"]
                f_top = domain.face_map["top"]
                _check_face_pair(
                    "z",
                    f_bot,
                    f_top,
                    np.array([0.0, 0.0, float(domain.thickness)], dtype=np.float64),
                )
    else:
        periodicity_checked = False
        periodicity_passed = True

    passed = bool(
        num_elements > 0
        and unassigned_3d_elements == 0
        and inverted_count == 0
        and min_jac_out > 0.0
        and conformal_interface
        and vol_ok
        and (periodicity_passed if periodicity_checked else True)
    )

    return Mesh3DQualityReport(
        passed=passed,
        num_nodes=num_nodes,
        num_elements=num_elements,
        num_matrix_elements=num_mat,
        num_inclusion_elements=num_inc,
        min_element_volume=min_vol,
        max_element_volume=max_vol,
        inverted_element_count=inverted_count,
        matrix_volume=matrix_volume,
        inclusion_volume=inclusion_volume,
        total_volume=total_volume,
        mesh_volume_fraction=vf,
        conformal_interface=conformal_interface,
        shared_interface_face_count=shared_interface_face_count,
        non_conformal_internal_face_count=non_conformal_internal_face_count,
        physical_groups=physical_groups,
        periodicity_checked=periodicity_checked,
        periodicity_passed=periodicity_passed,
        periodic_max_discrepancies=periodic_max_discrepancies,
        void_volume=void_volume,
        void_volume_fraction=void_vf,
        effective_inclusion_vf=eff_inc_vf,
        effective_matrix_vf=eff_mat_vf,
        void_surface_face_count=void_surface_face_count,
        interphase_volume=interphase_volume,
        interphase_volume_fraction=inter_vf,
        interphase_layer_volumes=interphase_layer_volumes,
        num_interphase_elements=num_interphase_elements,
        phase_volumes=phase_volumes,
        cohesive_element_count=cohesive_element_count,
        cohesive_groups=tuple(detected_cohesive_groups),
        element_order=elem_order_out,
        element_types=elem_types_out,
        element_type_counts=elem_type_counts_out,
        min_jacobian=min_jac_out,
        max_jacobian=max_jac_out,
    )
