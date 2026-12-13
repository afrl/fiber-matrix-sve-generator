"""Per-element local orthonormal material orientation basis computation and export.

Computes right-handed orthonormal material frames ``(e1, e2, e3)`` for every
highest-dimension bulk element in a conforming Gmsh ``.msh`` mesh across:
- Curved 3D fibers (:class:`DeformableCylinder3D`, :class:`SweptShapedFiber3D`,
  :class:`LaminateRVE3D` fibers, and 2D/extruded :class:`FiberRVE` /
  :class:`ShapedFiberRVE2D` fibers) using vectorized KDTree lookup and batched
  Gauss-Newton closest-point refinement along the exact centerline.
- Finite-thickness coatings / interphases (``"Interphase"``, ``"Interphase_*"``)
  around fibers (``"radial_hoop_axial"`` or ``"axial_radial_hoop"``) and around
  rigid 3D NURBS particles (outward surface normal + deterministic surface
  tangent basis).
- Rotated ellipsoidal / irregular 3D NURBS particles (:class:`RigidNURBSParticle3D`)
  using the exact closed-triangle-mesh volume second-moment tensor (signed
  tetrahedral integration) so principal axes have zero ``(u, v)`` pole-clustering
  bias.
- Matrix and laminate inter-ply bulk elements (global Cartesian frame).

Exporters:
- ``export_orientations_npz`` / ``load_orientations_npz``
- ``export_orientations_hdf5`` / ``load_orientations_hdf5``
- ``export_orientations_json`` / ``load_orientations_json``
- ``export_orientations_vtk`` (ParaView ``CELL_DATA`` vector visualization only;
  NOT an FEA solver deck).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Set, Tuple, Union

import numpy as np
from scipy.spatial import KDTree

try:
    import gmsh
except (ImportError, OSError):  # pragma: no cover - environment dependent
    gmsh = None

from fiber_matrix.export.voxel import _read_hdf5_structured, _write_hdf5_structured
from fiber_matrix.generation.nurbs_collision import SurfaceCollisionMesh
from fiber_matrix.generation.shaped_packing_2d import (
    _extract_periodic_shifts as _extract_2d_periodic_shifts,
)
from fiber_matrix.models.cylinder_3d import DeformableCylinder3D
from fiber_matrix.models.nurbs import ClosedNURBSShape
from fiber_matrix.models.rigid_particle_3d import RigidNURBSParticle3D
from fiber_matrix.models.shaped_fiber_3d import SweptShapedFiber3D


# Gmsh element type metadata: (dim, num_nodes, vtk_cell_type)
_GMSH_ELEM_INFO: Dict[int, Tuple[int, int, int]] = {
    1: (1, 2, 3),    # line2 -> VTK_LINE
    2: (2, 3, 5),    # tri3 -> VTK_TRIANGLE
    3: (2, 4, 9),    # quad4 -> VTK_QUAD
    4: (3, 4, 10),   # tet4 -> VTK_TETRA
    5: (3, 8, 12),   # hex8 -> VTK_HEXAHEDRON
    6: (3, 6, 13),   # wedge6 -> VTK_WEDGE
    15: (0, 1, 1),   # point -> VTK_VERTEX
}


# ---------------------------------------------------------------------------
# Result & Verification Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OrientationVerificationReport:
    """Quantitative orthonormality and right-handedness report for an orientation field."""

    passed: bool
    num_elements: int
    max_unit_length_error: float
    max_orthogonality_error: float
    max_det_error: float
    tol: float


@dataclass(frozen=True)
class OrientationFieldResult:
    """Per-element right-handed orthonormal material basis ``(e1, e2, e3)``.

    Attributes
    ----------
    element_ids : np.ndarray
        Bulk Gmsh element tags of shape ``(E,)``, ``int64``.
    element_centroids : np.ndarray
        Bulk element centroids in world coordinates, shape ``(E, 3)``, ``float64``.
    element_groups : Tuple[str, ...]
        Physical group name for each element (length ``E``).
    e1, e2, e3 : np.ndarray
        Unit basis vector arrays of shape ``(E, 3)``, ``float64`` satisfying
        ``||e_i|| = 1``, ``e_i . e_j = delta_ij``, and ``det([e1, e2, e3]) = +1``.
    """

    element_ids: np.ndarray
    element_centroids: np.ndarray
    element_groups: Tuple[str, ...]
    e1: np.ndarray
    e2: np.ndarray
    e3: np.ndarray

    def verify_orthonormality(self, tol: float = 1e-10) -> OrientationVerificationReport:
        """Verify unit length, mutual orthogonality, and right-handed ``det == +1``."""
        tol_val = float(tol)
        n = int(self.element_ids.shape[0])
        if n == 0:
            return OrientationVerificationReport(
                passed=True,
                num_elements=0,
                max_unit_length_error=0.0,
                max_orthogonality_error=0.0,
                max_det_error=0.0,
                tol=tol_val,
            )

        e1 = np.asarray(self.e1, dtype=np.float64)
        e2 = np.asarray(self.e2, dtype=np.float64)
        e3 = np.asarray(self.e3, dtype=np.float64)

        n1 = np.linalg.norm(e1, axis=1)
        n2 = np.linalg.norm(e2, axis=1)
        n3 = np.linalg.norm(e3, axis=1)
        max_len_err = float(
            max(
                np.max(np.abs(n1 - 1.0)),
                np.max(np.abs(n2 - 1.0)),
                np.max(np.abs(n3 - 1.0)),
            )
        )

        d12 = np.abs(np.einsum("ij,ij->i", e1, e2))
        d13 = np.abs(np.einsum("ij,ij->i", e1, e3))
        d23 = np.abs(np.einsum("ij,ij->i", e2, e3))
        max_orth_err = float(max(np.max(d12), np.max(d13), np.max(d23)))

        dets = np.einsum("ij,ij->i", e1, np.cross(e2, e3))
        max_det_err = float(np.max(np.abs(dets - 1.0)))

        passed = (
            math.isfinite(max_len_err)
            and math.isfinite(max_orth_err)
            and math.isfinite(max_det_err)
            and max_len_err <= tol_val
            and max_orth_err <= tol_val
            and max_det_err <= tol_val
        )
        return OrientationVerificationReport(
            passed=passed,
            num_elements=n,
            max_unit_length_error=max_len_err,
            max_orthogonality_error=max_orth_err,
            max_det_error=max_det_err,
            tol=tol_val,
        )


# ---------------------------------------------------------------------------
# Internal Mesh Reader (Gmsh API, preserving existing Gmsh session if active)
# ---------------------------------------------------------------------------


def _read_bulk_mesh_elements(
    msh_path: Union[str, Path],
) -> Tuple[int, Dict[int, np.ndarray], List[Tuple[int, int, str, List[int]]]]:
    """Load nodes and highest-dimension bulk elements (excluding Cohesive_*) from ``.msh``."""
    if gmsh is None:
        raise ImportError("GMSH python library is required to read .msh files.")
    path = Path(msh_path)
    if not path.is_file():
        raise FileNotFoundError(f"Mesh file does not exist: {path}")

    was_init = gmsh.isInitialized()
    prev_model: Optional[str] = None
    if was_init:
        try:
            prev_model = gmsh.model.getCurrent()
        except Exception:
            prev_model = None
    else:
        gmsh.initialize()

    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.open(str(path))

        ntags, coords_flat, _ = gmsh.model.mesh.getNodes()
        coords_arr = np.asarray(coords_flat, dtype=np.float64).reshape(-1, 3)
        node_coords: Dict[int, np.ndarray] = {
            int(nt): coords_arr[i].copy() for i, nt in enumerate(ntags)
        }

        ent_phys: Dict[Tuple[int, int], Set[str]] = {}
        for dim, pg_tag in gmsh.model.getPhysicalGroups():
            name = gmsh.model.getPhysicalName(dim, pg_tag)
            for etag in gmsh.model.getEntitiesForPhysicalGroup(dim, pg_tag):
                ent_phys.setdefault((int(dim), int(etag)), set()).add(name)

        has_3d = False
        for _, etag in gmsh.model.getEntities(3):
            etypes, _, _ = gmsh.model.mesh.getElements(3, etag)
            if len(etypes) > 0:
                has_3d = True
                break
        if has_3d:
            dimension = 3
        else:
            has_2d = False
            for _, etag in gmsh.model.getEntities(2):
                etypes, _, _ = gmsh.model.mesh.getElements(2, etag)
                if len(etypes) > 0:
                    has_2d = True
                    break
            if not has_2d:
                raise ValueError(f"Mesh file '{path}' contains no 2D or 3D elements.")
            dimension = 2

        bulk_elems: List[Tuple[int, int, str, List[int]]] = []
        for _, etag in gmsh.model.getEntities(dimension):
            ietag = int(etag)
            pg_names = sorted(ent_phys.get((dimension, ietag), set()))
            cohesive_pgs = [n for n in pg_names if n.startswith("Cohesive_")]
            bulk_pgs = [n for n in pg_names if not n.startswith("Cohesive_")]
            if cohesive_pgs and not bulk_pgs:
                continue
            gname = bulk_pgs[0] if bulk_pgs else "Unassigned"
            etypes, etags_list, enodes_list = gmsh.model.mesh.getElements(dimension, ietag)
            for etype, etags_arr, enodes_arr in zip(etypes, etags_list, enodes_list):
                iet = int(etype)
                if iet not in _GMSH_ELEM_INFO or len(etags_arr) == 0:
                    continue
                _, n_per_el, _ = _GMSH_ELEM_INFO[iet]
                conn = np.asarray(enodes_arr, dtype=np.int64).reshape(-1, n_per_el)
                for tag_val, row in zip(etags_arr, conn):
                    bulk_elems.append((int(tag_val), iet, gname, [int(x) for x in row]))

        bulk_elems.sort(key=lambda item: item[0])
        return dimension, node_coords, bulk_elems
    finally:
        if was_init:
            if prev_model is not None:
                try:
                    gmsh.model.setCurrent(prev_model)
                except Exception:
                    pass
        else:
            if gmsh.isInitialized():
                gmsh.finalize()


# ---------------------------------------------------------------------------
# Vectorized Exact Geometric Frame Helpers
# ---------------------------------------------------------------------------


def _fallback_orthogonal_batch(axes: np.ndarray) -> np.ndarray:
    """Deterministic unit vectors strictly orthogonal to unit ``axes (N, 3)``."""
    n = axes.shape[0]
    ref = np.zeros((n, 3), dtype=np.float64)
    use_x = np.abs(axes[:, 0]) < 0.9
    ref[use_x, 0] = 1.0
    ref[~use_x, 1] = 1.0
    dots = np.einsum("ij,ij->i", ref, axes)
    perp = ref - dots[:, np.newaxis] * axes
    norms = np.linalg.norm(perp, axis=1, keepdims=True)
    return perp / np.maximum(norms, 1e-15)


def _orthonormalize_right_handed_batch(
    v1: np.ndarray, v2: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized right-handed orthonormalization ``(e1, e2, e3)`` for ``(N, 3)`` inputs."""
    n1 = np.linalg.norm(v1, axis=1, keepdims=True)
    e1 = v1 / np.maximum(n1, 1e-15)

    d12 = np.einsum("ij,ij->i", v2, e1)
    v2_perp = v2 - d12[:, np.newaxis] * e1
    n2 = np.linalg.norm(v2_perp, axis=1)
    bad = n2 <= 1e-13
    e2 = np.empty_like(e1)
    good = ~bad
    if np.any(good):
        e2[good] = v2_perp[good] / n2[good, np.newaxis]
    if np.any(bad):
        e2[bad] = _fallback_orthogonal_batch(e1[bad])

    e3 = np.cross(e1, e2)
    e3 /= np.maximum(np.linalg.norm(e3, axis=1, keepdims=True), 1e-15)
    # Final Gram-Schmidt polish for machine-precision orthogonality
    e2 = np.cross(e3, e1)
    e2 /= np.maximum(np.linalg.norm(e2, axis=1, keepdims=True), 1e-15)
    return e1, e2, e3


def _compute_particle_volume_principal_frame(
    shape: ClosedNURBSShape, *, num_u: int = 33, num_v: int = 64
) -> np.ndarray:
    """Compute exact local principal eigenbasis ``Q_loc in SO(3)`` from volume second moments.

    Uses exact analytical signed-tetrahedron integration of
    :math:`\\int_V (\\mathbf{x} - \\bar{\\mathbf{x}})(\\mathbf{x} - \\bar{\\mathbf{x}})^T dV`
    over the closed outward-oriented tessellated triangle mesh (eliminating any
    ``(u, v)`` pole-clustering bias). Columns are ordered by descending
    eigenvalue (major principal axis in column 0) with deterministic sign fixing
    and ``det(Q_loc) = +1``.
    """
    verts, tris, _ = shape.tessellate(num_u=num_u, num_v=num_v)
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]

    dv = np.einsum("ij,ij->i", v0, np.cross(v1, v2)) / 6.0
    vol = float(np.sum(dv))
    if vol < 0.0:
        dv = -dv
        vol = -vol
    if vol <= 1e-30:
        return np.eye(3, dtype=np.float64)

    centroid = np.sum(dv[:, np.newaxis] * (v0 + v1 + v2) * 0.25, axis=0) / vol

    p0 = v0 - centroid[np.newaxis, :]
    p1 = v1 - centroid[np.newaxis, :]
    p2 = v2 - centroid[np.newaxis, :]
    s = p0 + p1 + p2

    w = dv / 20.0
    m_mat = (
        np.einsum("k,ki,kj->ij", w, p0, p0)
        + np.einsum("k,ki,kj->ij", w, p1, p1)
        + np.einsum("k,ki,kj->ij", w, p2, p2)
        + np.einsum("k,ki,kj->ij", w, s, s)
    )
    m_mat = 0.5 * (m_mat + m_mat.T)

    evals, evecs = np.linalg.eigh(m_mat)
    order = np.array([2, 1, 0], dtype=np.intp)
    evals = evals[order]
    evecs = evecs[:, order]

    if evals[0] <= 1e-30 or (evals[0] - evals[2]) <= 1e-12 * evals[0]:
        return np.eye(3, dtype=np.float64)

    q0 = evecs[:, 0].copy()
    q1 = evecs[:, 1].copy()

    idx0 = int(np.argmax(np.abs(q0)))
    if q0[idx0] < 0.0:
        q0 = -q0
    q0 /= float(np.linalg.norm(q0))

    q1 = q1 - float(np.dot(q1, q0)) * q0
    q1 /= float(np.linalg.norm(q1))
    idx1 = int(np.argmax(np.abs(q1)))
    if q1[idx1] < 0.0:
        q1 = -q1

    q2 = np.cross(q0, q1)
    q2 /= float(np.linalg.norm(q2))
    q1 = np.cross(q2, q0)
    q1 /= float(np.linalg.norm(q1))

    return np.column_stack((q0, q1, q2))


def _eval_fiber_batch(
    fiber: Union[DeformableCylinder3D, SweptShapedFiber3D],
    s_vals: np.ndarray,
    *,
    is_continuous: bool,
    z_periodic: bool,
    cont_vec: Optional[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized evaluation of ``(r(s), t(s))`` for a curved fiber including continuation."""
    L = float(fiber.length)
    s = np.asarray(s_vals, dtype=np.float64)
    if is_continuous and z_periodic and cont_vec is not None:
        k = np.floor(s / L)
        at_end = np.isclose(s, L, atol=1e-12 * L)
        k = np.where(at_end, 0.0, k)
        s_w = np.clip(s - k * L, 0.0, L)
        r = fiber.get_centerline_points(s_w) + k[:, np.newaxis] * cont_vec[np.newaxis, :]
        t = fiber.get_centerline_tangents(s_w)
        return r, t

    if is_continuous:
        r = np.empty((s.size, 3), dtype=np.float64)
        t = np.empty((s.size, 3), dtype=np.float64)
        m_lo = s < 0.0
        m_hi = s > L
        m_mid = ~(m_lo | m_hi)
        if np.any(m_mid):
            r[m_mid] = fiber.get_centerline_points(s[m_mid])
            t[m_mid] = fiber.get_centerline_tangents(s[m_mid])
        if np.any(m_lo) or np.any(m_hi):
            ends = fiber.get_centerline_points(np.array([0.0, L], dtype=np.float64))
            etans = fiber.get_centerline_tangents(np.array([0.0, L], dtype=np.float64))
            if np.any(m_lo):
                r[m_lo] = ends[0][np.newaxis, :] + s[m_lo, np.newaxis] * etans[0][np.newaxis, :]
                t[m_lo] = etans[0]
            if np.any(m_hi):
                r[m_hi] = ends[1][np.newaxis, :] + (s[m_hi] - L)[:, np.newaxis] * etans[1][np.newaxis, :]
                t[m_hi] = etans[1]
        return r, t

    s_cl = np.clip(s, 0.0, L)
    return fiber.get_centerline_points(s_cl), fiber.get_centerline_tangents(s_cl)


def _refine_closest_s_batch(
    fiber: Union[DeformableCylinder3D, SweptShapedFiber3D],
    pts_unshifted: np.ndarray,
    s_init: np.ndarray,
    *,
    is_continuous: bool,
    z_periodic: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized Gauss-Newton refinement of closest ``s*`` for ``(K, 3)`` points on one fiber."""
    L = float(fiber.length)
    cont_vec = fiber.continuation_vector() if (is_continuous and z_periodic) else None
    s_curr = s_init.astype(np.float64, copy=True)
    if not is_continuous:
        s_curr = np.clip(s_curr, 0.0, L)

    eps = 1e-6 * L
    for _ in range(5):
        r_pt, _ = _eval_fiber_batch(
            fiber, s_curr, is_continuous=is_continuous, z_periodic=z_periodic, cont_vec=cont_vec
        )
        r_p, _ = _eval_fiber_batch(
            fiber, s_curr + eps, is_continuous=is_continuous, z_periodic=z_periodic, cont_vec=cont_vec
        )
        r_m, _ = _eval_fiber_batch(
            fiber, s_curr - eps, is_continuous=is_continuous, z_periodic=z_periodic, cont_vec=cont_vec
        )
        dr_ds = (r_p - r_m) / (2.0 * eps)
        dr2 = np.einsum("ij,ij->i", dr_ds, dr_ds)
        num = np.einsum("ij,ij->i", pts_unshifted - r_pt, dr_ds)
        delta = np.where(dr2 > 1e-30, num / np.maximum(dr2, 1e-30), 0.0)
        s_next = s_curr + delta
        if not is_continuous:
            s_next = np.clip(s_next, 0.0, L)
        max_step = float(np.max(np.abs(s_next - s_curr))) if s_curr.size > 0 else 0.0
        s_curr = s_next
        if max_step <= 1e-12 * L:
            break

    r_final, t_final = _eval_fiber_batch(
        fiber, s_curr, is_continuous=is_continuous, z_periodic=z_periodic, cont_vec=cont_vec
    )
    t_final = t_final / np.maximum(np.linalg.norm(t_final, axis=1, keepdims=True), 1e-15)
    if is_continuous and z_periodic:
        k = np.floor(s_curr / L)
        s_wrapped = np.clip(s_curr - k * L, 0.0, L)
    else:
        s_wrapped = np.clip(s_curr, 0.0, L)
    return s_wrapped, r_final, t_final


# ---------------------------------------------------------------------------
# Orientation Source Adapters (Fully Batch-Vectorized)
# ---------------------------------------------------------------------------


def _is_fiber_group(gname: str) -> bool:
    return (
        gname == "Fibers"
        or gname == "Fiber"
        or (gname.startswith("Ply_") and gname.endswith("_Fibers"))
    )


def _is_interphase_group(gname: str) -> bool:
    return gname == "Interphase" or gname.startswith("Interphase_")


def _is_particle_group(gname: str) -> bool:
    return gname == "Particles" or gname == "Particle"


class _OrientationResolver:
    """Batch-vectorized geometric lookup structures for any RVE / inclusion source."""

    def __init__(self, source: Any) -> None:
        self.has_curved_fibers: bool = False
        self.has_2d_circular_fibers: bool = False
        self.has_2d_shaped_fibers: bool = False
        self.has_laminate_fibers: bool = False
        self.has_particles: bool = False

        # Curved 3D fibers:
        # (fib, shift, pts_img, s_arr, is_swept, is_cont, z_per, rad, rec_kdtree, bmin, bmax, section_poly_or_None)
        self._curved_records: List[
            Tuple[
                Any,
                np.ndarray,
                np.ndarray,
                np.ndarray,
                bool,
                bool,
                bool,
                float,
                KDTree,
                np.ndarray,
                np.ndarray,
                Optional[np.ndarray],
            ]
        ] = []
        self._coating_total_thickness: float = 0.0

        # Laminate straight 3D fiber segments
        self._lam_segments: List[Tuple[np.ndarray, np.ndarray, np.ndarray, float]] = []

        # 2D circular fibers
        self._circ_centers: np.ndarray = np.empty((0, 2), dtype=np.float64)
        self._circ_radii: np.ndarray = np.empty((0,), dtype=np.float64)
        self._circ_kdtree: Optional[KDTree] = None

        # 2D shaped fibers
        self._shaped_2d_records: List[Tuple[np.ndarray, float, np.ndarray]] = []

        # 3D rigid NURBS particles
        self._particle_records: List[
            Tuple[RigidNURBSParticle3D, np.ndarray, SurfaceCollisionMesh, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ] = []
        self._particle_surf_pts: np.ndarray = np.empty((0, 3), dtype=np.float64)
        self._particle_surf_normals: np.ndarray = np.empty((0, 3), dtype=np.float64)
        self._particle_surf_kdtree: Optional[KDTree] = None

        self._build(source)

    def _build(self, source: Any) -> None:
        domain = None
        cylinders: List[Any] = []
        swept_fibers: List[SweptShapedFiber3D] = []
        particles: List[RigidNURBSParticle3D] = []

        if isinstance(source, tuple) and len(source) == 2:
            inc, domain = source
            inc_list = list(inc) if isinstance(inc, Sequence) else [inc]
            for obj in inc_list:
                if isinstance(obj, SweptShapedFiber3D):
                    swept_fibers.append(obj)
                elif isinstance(obj, DeformableCylinder3D):
                    cylinders.append(obj)
                elif isinstance(obj, RigidNURBSParticle3D):
                    particles.append(obj)
        elif isinstance(source, Sequence) and not isinstance(source, (str, bytes)):
            for obj in source:
                if isinstance(obj, SweptShapedFiber3D):
                    swept_fibers.append(obj)
                elif isinstance(obj, DeformableCylinder3D):
                    cylinders.append(obj)
                elif isinstance(obj, RigidNURBSParticle3D):
                    particles.append(obj)
        elif isinstance(source, (DeformableCylinder3D, SweptShapedFiber3D, RigidNURBSParticle3D)):
            if isinstance(source, SweptShapedFiber3D):
                swept_fibers.append(source)
            elif isinstance(source, DeformableCylinder3D):
                cylinders.append(source)
            else:
                particles.append(source)
        else:
            domain = getattr(source, "domain", None)
            coating = getattr(source, "coating", None)
            if coating is not None and hasattr(coating, "total_thickness"):
                self._coating_total_thickness = float(coating.total_thickness)
            if hasattr(source, "plies") and hasattr(source, "fibers") and hasattr(source, "delamination_z_planes"):
                self._build_laminate(source, domain)
                return

            boundaries = getattr(source, "boundaries", None)
            if domain is None and boundaries:
                self._build_2d(source, boundaries)
                return

            for obj in getattr(source, "cylinders", []) or []:
                if isinstance(obj, SweptShapedFiber3D):
                    swept_fibers.append(obj)
                else:
                    cylinders.append(obj)
            for obj in getattr(source, "swept_fibers", []) or []:
                swept_fibers.append(obj)
            for obj in getattr(source, "particles", []) or []:
                particles.append(obj)

        self._build_curved_3d(cylinders, swept_fibers, domain)
        self._build_particles_3d(particles, domain)

    def _build_laminate(self, source: Any, domain: Any) -> None:
        self.has_laminate_fibers = True
        for lf in source.fibers:
            d_unit = np.asarray(lf.direction, dtype=np.float64)
            d_unit = d_unit / float(np.linalg.norm(d_unit))
            for p0, p1 in lf.tiled_segments(domain):
                self._lam_segments.append((p0, p1, d_unit, float(lf.radius)))

    def _build_2d(self, source: Any, boundaries: Sequence[Any]) -> None:
        fibers = getattr(source, "fibers", []) or []
        if not fibers:
            return
        shifts_2d = _extract_2d_periodic_shifts(boundaries, max_ring=1)
        if hasattr(fibers[0], "section"):
            self.has_2d_shaped_fibers = True
            for f in fibers:
                _, _, alpha_sec = f.section.principal_moments()
                eff_angle = float(f.angle) + float(alpha_sec)
                for sh in shifts_2d:
                    c_xy = np.asarray(f.center, dtype=np.float64)[:2] + sh
                    poly = f.world_outer_polygon(n_pts=48, shift=sh)
                    self._shaped_2d_records.append((c_xy, eff_angle, poly))
        else:
            self.has_2d_circular_fibers = True
            centers: List[np.ndarray] = []
            radii: List[float] = []
            for f in fibers:
                c0 = np.asarray(f.center, dtype=np.float64)[:2]
                r0 = float(f.radius)
                for sh in shifts_2d:
                    centers.append(c0 + sh)
                    radii.append(r0)
            self._circ_centers = np.asarray(centers, dtype=np.float64)
            self._circ_radii = np.asarray(radii, dtype=np.float64)
            self._circ_kdtree = KDTree(self._circ_centers)

    def _build_curved_3d(
        self,
        cylinders: Sequence[DeformableCylinder3D],
        swept_fibers: Sequence[SweptShapedFiber3D],
        domain: Optional[Any],
    ) -> None:
        all_fibers: List[Tuple[Any, bool, float]] = [
            (c, False, float(c.radius)) for c in cylinders
        ] + [
            (sf, True, float(sf.bounding_radius)) for sf in swept_fibers
        ]
        if not all_fibers:
            return
        self.has_curved_fibers = True

        if domain is not None:
            dom_min = np.asarray(domain.origin, dtype=np.float64)
            dom_max = dom_min + np.asarray(domain.dims, dtype=np.float64)
            z_periodic = bool(domain.periodic_axes[2])
            shifts = list(domain.get_periodic_shifts(include_zero=True))
            if cylinders:
                from fiber_matrix.generation.cylinder_packing_3d import (
                    _compute_cylinder_periodic_shifts,
                )

                for sv in _compute_cylinder_periodic_shifts(cylinders, domain):
                    if not any(float(np.linalg.norm(sv - p)) <= 1e-9 for p in shifts):
                        shifts.append(sv)
            pad_z = 0.25 * float(domain.dims[2])
        else:
            dom_min = None
            dom_max = None
            z_periodic = False
            shifts = [np.zeros(3, dtype=np.float64)]
            pad_z = 0.0

        for fib, is_swept, rad in all_fibers:
            L = float(fib.length)
            n_samp = max(8 * fib.beam.num_elements + 1, 97)
            is_cont = bool(fib.continuous)
            cont_vec = fib.continuation_vector() if (is_cont and z_periodic) else None
            if is_cont:
                pad = max(3.0 * rad, pad_z)
                if z_periodic:
                    n_per = max(n_samp - 1, 96)
                    ds = L / float(n_per)
                    k_pad = max(4, int(math.ceil(pad / ds)))
                    s_arr = np.arange(-k_pad, n_per + k_pad + 1, dtype=np.float64) * ds
                else:
                    s_arr = np.linspace(-pad, L + pad, n_samp + 24, dtype=np.float64)
            else:
                s_arr = np.linspace(0.0, L, n_samp, dtype=np.float64)

            pts_base, _ = _eval_fiber_batch(
                fib, s_arr, is_continuous=is_cont, z_periodic=z_periodic, cont_vec=cont_vec
            )
            sec_poly = fib.section.sample_polygon(48) if is_swept else None

            for sh in shifts:
                pts_img = pts_base + sh[np.newaxis, :]
                bmin = pts_img.min(axis=0) - rad
                bmax = pts_img.max(axis=0) + rad
                if dom_min is not None and dom_max is not None:
                    cull_pad = max(3.0 * rad, 2.0 * self._coating_total_thickness)
                    if np.any(bmax + cull_pad < dom_min) or np.any(bmin - cull_pad > dom_max):
                        continue
                rec_tree = KDTree(pts_img)
                self._curved_records.append(
                    (
                        fib,
                        sh.copy(),
                        pts_img,
                        s_arr,
                        is_swept,
                        is_cont,
                        z_periodic,
                        rad,
                        rec_tree,
                        bmin,
                        bmax,
                        sec_poly,
                    )
                )

    def _build_particles_3d(
        self, particles: Sequence[RigidNURBSParticle3D], domain: Optional[Any]
    ) -> None:
        if not particles:
            return
        self.has_particles = True

        if domain is not None:
            dom_min = np.asarray(domain.origin, dtype=np.float64)
            dom_max = dom_min + np.asarray(domain.dims, dtype=np.float64)
            shifts = list(domain.get_periodic_shifts(include_zero=True))
        else:
            dom_min = None
            dom_max = None
            shifts = [np.zeros(3, dtype=np.float64)]

        surf_pts_list: List[np.ndarray] = []
        surf_nrm_list: List[np.ndarray] = []

        for p in particles:
            q_loc = _compute_particle_volume_principal_frame(p.shape, num_u=33, num_v=64)
            R_p = p.rotation_matrix()
            w_frame = R_p @ q_loc
            mesh = SurfaceCollisionMesh(p.shape, num_u=20, num_v=30)

            local_verts, _, local_normals = p.shape.tessellate(num_u=28, num_v=48)
            world_normals = local_normals @ R_p.T
            wn_len = np.linalg.norm(world_normals, axis=1, keepdims=True)
            world_normals = world_normals / np.maximum(wn_len, 1e-15)

            for sh in shifts:
                pos = p.position + sh
                w_verts = local_verts @ R_p.T + pos[np.newaxis, :]
                bmin = w_verts.min(axis=0)
                bmax = w_verts.max(axis=0)
                if dom_min is not None and dom_max is not None:
                    pad = 2.0 * mesh.equivalent_radius
                    if np.any(bmax + pad < dom_min) or np.any(bmin - pad > dom_max):
                        continue
                self._particle_records.append((p, sh.copy(), mesh, R_p, w_frame, bmin, bmax))
                surf_pts_list.append(w_verts)
                surf_nrm_list.append(world_normals)

        if surf_pts_list:
            self._particle_surf_pts = np.vstack(surf_pts_list)
            self._particle_surf_normals = np.vstack(surf_nrm_list)
            self._particle_surf_kdtree = KDTree(self._particle_surf_pts)

    def query_fibers_batch(
        self, pts: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Batch-vectorized nearest fiber lookup for ``pts (M, 3)``.

        Returns
        -------
        Tuple[np.ndarray, ...]
            ``(surf_dist (M,), r_closest (M, 3), t_unit (M, 3), has_swept (M,), swept_u (M, 3))``
        """
        m = pts.shape[0]
        surf_dist = np.full(m, np.inf, dtype=np.float64)
        r_closest = np.zeros((m, 3), dtype=np.float64)
        t_unit = np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float64), (m, 1))
        has_swept = np.zeros(m, dtype=bool)
        swept_u = np.zeros((m, 3), dtype=np.float64)
        if m == 0:
            return surf_dist, r_closest, t_unit, has_swept, swept_u

        # A. Laminate straight fibers
        if self.has_laminate_fibers:
            for p0, _p1, d_unit, rad in self._lam_segments:
                rel = pts - p0[np.newaxis, :]
                proj = rel @ d_unit
                r_cl = p0[np.newaxis, :] + proj[:, np.newaxis] * d_unit[np.newaxis, :]
                dist_axis = np.linalg.norm(pts - r_cl, axis=1)
                score = dist_axis - rad
                better = score < surf_dist
                if np.any(better):
                    surf_dist[better] = score[better]
                    r_closest[better] = r_cl[better]
                    t_unit[better] = d_unit
            return surf_dist, r_closest, t_unit, has_swept, swept_u

        # B. Curved 3D fibers (DeformableCylinder3D or SweptShapedFiber3D)
        # Radius- and AABB-aware per-fiber candidate evaluation guarantees exact
        # nearest-surface assignment even for polydisperse or high-aspect-ratio fibers.
        if self.has_curved_fibers and self._curved_records:
            from fiber_matrix.export.voxel import _polygon_signed_distance_batch

            def _eval_record_on_indices(rec: Tuple[Any, ...], sel: np.ndarray) -> None:
                (
                    fib,
                    sh,
                    _pts_img,
                    s_arr,
                    is_swept,
                    is_cont,
                    z_per,
                    rad,
                    rec_tree,
                    _bmin,
                    _bmax,
                    sec_poly,
                ) = rec
                q_sel = pts[sel]
                _, near_idx = rec_tree.query(q_sel, k=1)
                s_init = s_arr[near_idx]
                pts_unsh = q_sel - sh[np.newaxis, :]
                s_wrap, r_unsh, t_b = _refine_closest_s_batch(
                    fib, pts_unsh, s_init, is_continuous=is_cont, z_periodic=z_per
                )
                r_w = r_unsh + sh[np.newaxis, :]

                if is_swept and sec_poly is not None:
                    U_b, V_b, T_b = fib.get_frames(s_wrap, apply_twist=True)
                    rel = q_sel - r_w
                    loc_2d = np.column_stack(
                        (np.einsum("ij,ij->i", rel, U_b), np.einsum("ij,ij->i", rel, V_b))
                    )
                    sd_2d = _polygon_signed_distance_batch(loc_2d, sec_poly)
                    if not is_cont:
                        ax_s = np.einsum("ij,ij->i", rel, T_b)
                        # Account for axial overshoot past fiber ends
                        at_ends = (s_wrap <= 1e-12 * fib.length) | (
                            s_wrap >= (1.0 - 1e-12) * fib.length
                        )
                        over = np.where(at_ends, np.abs(ax_s), 0.0)
                        score = np.where(
                            (sd_2d <= 0.0) & (over <= 1e-12),
                            sd_2d,
                            np.hypot(np.maximum(sd_2d, 0.0), over),
                        )
                    else:
                        score = sd_2d
                    t_use = T_b
                else:
                    dist_ax = np.linalg.norm(q_sel - r_w, axis=1)
                    score = dist_ax - rad
                    U_b = None
                    t_use = t_b

                better = score < surf_dist[sel]
                if np.any(better):
                    upd = sel[better]
                    surf_dist[upd] = score[better]
                    r_closest[upd] = r_w[better]
                    t_unit[upd] = t_use[better]
                    if is_swept and U_b is not None:
                        has_swept[upd] = True
                        swept_u[upd] = U_b[better]
                    else:
                        has_swept[upd] = False

            # Pass 1: AABB-culled per-fiber evaluation covering fiber cores & coatings
            for rec in self._curved_records:
                rad = rec[7]
                bmin = rec[9]
                bmax = rec[10]
                pad = max(1.5 * rad, 2.5 * self._coating_total_thickness, 1e-6)
                in_box = (
                    (pts[:, 0] >= bmin[0] - pad) & (pts[:, 0] <= bmax[0] + pad)
                    & (pts[:, 1] >= bmin[1] - pad) & (pts[:, 1] <= bmax[1] + pad)
                    & (pts[:, 2] >= bmin[2] - pad) & (pts[:, 2] <= bmax[2] + pad)
                )
                if np.any(in_box):
                    _eval_record_on_indices(rec, np.flatnonzero(in_box))

            # Pass 2: Fallback for any points outside all padded fiber AABBs
            unresolved = ~np.isfinite(surf_dist)
            if np.any(unresolved):
                u_idx = np.flatnonzero(unresolved)
                for rec in self._curved_records:
                    _eval_record_on_indices(rec, u_idx)

            return surf_dist, r_closest, t_unit, has_swept, swept_u

        # C. 2D Circular Fibers (exact minimum surface distance across all tiled circles)
        if self.has_2d_circular_fibers and self._circ_centers.shape[0] > 0:
            n_c = self._circ_centers.shape[0]
            if n_c <= 512:
                chunk = 4096
                for s in range(0, m, chunk):
                    e = min(s + chunk, m)
                    q2 = pts[s:e, :2]
                    dx = q2[:, 0:1] - self._circ_centers[np.newaxis, :, 0]
                    dy = q2[:, 1:2] - self._circ_centers[np.newaxis, :, 1]
                    scores = np.hypot(dx, dy) - self._circ_radii[np.newaxis, :]
                    best_ci = np.argmin(scores, axis=1)
                    row_ar = np.arange(e - s)
                    surf_dist[s:e] = scores[row_ar, best_ci]
                    r_closest[s:e, :2] = self._circ_centers[best_ci]
                    r_closest[s:e, 2] = pts[s:e, 2]
            elif self._circ_kdtree is not None:
                k_q = min(64, n_c)
                dists, idxs = self._circ_kdtree.query(pts[:, :2], k=k_q)
                if k_q == 1:
                    dists = dists[:, np.newaxis]
                    idxs = idxs[:, np.newaxis]
                scores = dists - self._circ_radii[idxs]
                best_col = np.argmin(scores, axis=1)
                row_ar = np.arange(m)
                best_ci = idxs[row_ar, best_col]
                surf_dist = scores[row_ar, best_col]
                r_closest[:, :2] = self._circ_centers[best_ci]
                r_closest[:, 2] = pts[:, 2]
            return surf_dist, r_closest, t_unit, has_swept, swept_u

        return surf_dist, r_closest, t_unit, has_swept, swept_u

    def query_particles_batch(
        self, pts: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Batch-vectorized owning particle world frame lookup for ``pts (M, 3)``.

        Returns ``(best_sd (M,), frames (M, 3, 3))``.
        """
        m = pts.shape[0]
        best_sd = np.full(m, np.inf, dtype=np.float64)
        frames = np.broadcast_to(np.eye(3, dtype=np.float64), (m, 3, 3)).copy()
        if m == 0 or not self._particle_records:
            return best_sd, frames

        for p, sh, mesh, R_p, w_frame, bmin, bmax in self._particle_records:
            pos = p.position + sh
            pad = 0.5 * mesh.equivalent_radius
            in_box = (
                (pts[:, 0] >= bmin[0] - pad) & (pts[:, 0] <= bmax[0] + pad)
                & (pts[:, 1] >= bmin[1] - pad) & (pts[:, 1] <= bmax[1] + pad)
                & (pts[:, 2] >= bmin[2] - pad) & (pts[:, 2] <= bmax[2] + pad)
            )
            if np.any(in_box):
                idx = np.flatnonzero(in_box)
                q_loc = (pts[idx] - pos[np.newaxis, :]) @ R_p
                active, sdist, _, _ = mesh.query_signed_distance(q_loc, margin=pad)
                if np.any(active):
                    upd_local = np.flatnonzero(active)
                    upd = idx[upd_local]
                    sd_vals = sdist[upd_local]
                    better = sd_vals < best_sd[upd]
                    if np.any(better):
                        hit = upd[better]
                        best_sd[hit] = sd_vals[better]
                        frames[hit] = w_frame

        # Fallback for any point outside all padded particle AABBs (nearest center)
        unresolved = ~np.isfinite(best_sd)
        if np.any(unresolved):
            u_idx = np.flatnonzero(unresolved)
            for p, sh, _mesh, _R_p, w_frame, _bmin, _bmax in self._particle_records:
                pos = p.position + sh
                d = np.linalg.norm(pts[u_idx] - pos[np.newaxis, :], axis=1)
                better = d < best_sd[u_idx]
                if np.any(better):
                    hit = u_idx[better]
                    best_sd[hit] = d[better]
                    frames[hit] = w_frame

        return best_sd, frames

    def query_particle_normals_batch(
        self, pts: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Batch-vectorized nearest particle outward unit surface normal for ``pts (M, 3)``."""
        m = pts.shape[0]
        if m == 0 or self._particle_surf_kdtree is None:
            return (
                np.full(m, np.inf, dtype=np.float64),
                np.tile(np.array([1.0, 0.0, 0.0], dtype=np.float64), (m, 1)),
            )
        dists, idxs = self._particle_surf_kdtree.query(pts)
        return np.asarray(dists, dtype=np.float64), self._particle_surf_normals[idxs].copy()

    def query_shaped_2d_angles_batch(self, pts: np.ndarray) -> np.ndarray:
        """Batch-vectorized principal rotation angle lookup for 2D shaped fibers."""
        from fiber_matrix.export.voxel import _polygon_signed_distance_batch

        m = pts.shape[0]
        best_sd = np.full(m, np.inf, dtype=np.float64)
        best_ang = np.zeros(m, dtype=np.float64)
        pts_2d = pts[:, :2]
        for _c_xy, eff_ang, poly in self._shaped_2d_records:
            sd = _polygon_signed_distance_batch(pts_2d, poly)
            better = sd < best_sd
            if np.any(better):
                best_sd[better] = sd[better]
                best_ang[better] = eff_ang
        return best_ang


# ---------------------------------------------------------------------------
# Public API: compute_element_orientations
# ---------------------------------------------------------------------------


def compute_element_orientations(
    msh_path: Union[str, Path],
    source: Any,
    *,
    coating_basis_mode: Literal["radial_hoop_axial", "axial_radial_hoop"] = "radial_hoop_axial",
) -> OrientationFieldResult:
    """Compute right-handed orthonormal material basis ``(e1, e2, e3)`` for every bulk element.

    Parameters
    ----------
    msh_path : str or Path
        Path to a conforming 2D or 3D Gmsh ``.msh`` file.
    source : Any
        RVE or inclusion source (``FiberRVE``, ``ShapedFiberRVE2D``,
        ``DeformableCylinderRVE3D``, ``RigidNURBSPackingRVE3D``, ``HybridRVE3D``,
        ``LaminateRVE3D``, or sequence/tuple of ``SweptShapedFiber3D`` /
        ``DeformableCylinder3D`` / ``RigidNURBSParticle3D`` + optional domain).
    coating_basis_mode : {"radial_hoop_axial", "axial_radial_hoop"}, optional
        Basis convention for ``"Interphase"`` / ``"Interphase_*"`` elements:
        - ``"radial_hoop_axial"`` (default): ``(e1, e2, e3) = (n_r, n_theta, t)``
        - ``"axial_radial_hoop"``: ``(e1, e2, e3) = (t, n_r, n_theta)``
    """
    if coating_basis_mode not in ("radial_hoop_axial", "axial_radial_hoop"):
        raise ValueError(
            "coating_basis_mode must be 'radial_hoop_axial' or 'axial_radial_hoop', "
            f"got {coating_basis_mode!r}."
        )

    _, node_coords, bulk_elems = _read_bulk_mesh_elements(msh_path)
    n_el = len(bulk_elems)

    element_ids = np.empty(n_el, dtype=np.int64)
    centroids = np.empty((n_el, 3), dtype=np.float64)
    groups: List[str] = []

    for i, (etag, _etype, gname, nodes) in enumerate(bulk_elems):
        element_ids[i] = etag
        pts_el = np.asarray([node_coords[nid] for nid in nodes], dtype=np.float64)
        centroids[i] = np.mean(pts_el, axis=0)
        groups.append(gname)

    # Default: global Cartesian basis (Matrix, Interply, etc.)
    e1_arr = np.zeros((n_el, 3), dtype=np.float64)
    e2_arr = np.zeros((n_el, 3), dtype=np.float64)
    e3_arr = np.zeros((n_el, 3), dtype=np.float64)
    e1_arr[:, 0] = 1.0
    e2_arr[:, 1] = 1.0
    e3_arr[:, 2] = 1.0

    if n_el == 0:
        return OrientationFieldResult(
            element_ids=element_ids,
            element_centroids=centroids,
            element_groups=(),
            e1=e1_arr,
            e2=e2_arr,
            e3=e3_arr,
        )

    resolver = _OrientationResolver(source)
    has_any_fiber = (
        resolver.has_curved_fibers
        or resolver.has_laminate_fibers
        or resolver.has_2d_circular_fibers
    )

    fib_idx = np.array([i for i, g in enumerate(groups) if _is_fiber_group(g)], dtype=np.int64)
    part_idx = np.array([i for i, g in enumerate(groups) if _is_particle_group(g)], dtype=np.int64)
    coat_idx = np.array([i for i, g in enumerate(groups) if _is_interphase_group(g)], dtype=np.int64)

    # 1. Fiber elements
    if fib_idx.size > 0:
        f_pts = centroids[fib_idx]
        if resolver.has_2d_shaped_fibers:
            angs = resolver.query_shaped_2d_angles_batch(f_pts)
            t_vec = np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float64), (fib_idx.size, 1))
            u_vec = np.column_stack((np.cos(angs), np.sin(angs), np.zeros_like(angs)))
            e1_f, e2_f, e3_f = _orthonormalize_right_handed_batch(t_vec, u_vec)
            e1_arr[fib_idx] = e1_f
            e2_arr[fib_idx] = e2_f
            e3_arr[fib_idx] = e3_f
        elif has_any_fiber:
            _, r_cl, t_unit, has_sw, sw_u = resolver.query_fibers_batch(f_pts)
            diff = f_pts - r_cl
            r_perp = diff - np.einsum("ij,ij->i", diff, t_unit)[:, np.newaxis] * t_unit
            v2_cand = np.where(has_sw[:, np.newaxis], sw_u, r_perp)
            e1_f, e2_f, e3_f = _orthonormalize_right_handed_batch(t_unit, v2_cand)
            e1_arr[fib_idx] = e1_f
            e2_arr[fib_idx] = e2_f
            e3_arr[fib_idx] = e3_f

    # 2. Particle elements
    if part_idx.size > 0 and resolver.has_particles:
        _, w_frames = resolver.query_particles_batch(centroids[part_idx])
        e1_p, e2_p, e3_p = _orthonormalize_right_handed_batch(
            w_frames[:, :, 0], w_frames[:, :, 1]
        )
        e1_arr[part_idx] = e1_p
        e2_arr[part_idx] = e2_p
        e3_arr[part_idx] = e3_p

    # 3. Coating / Interphase elements
    if coat_idx.size > 0:
        c_pts = centroids[coat_idx]
        d_fib = np.full(coat_idx.size, np.inf, dtype=np.float64)
        r_cl = np.zeros((coat_idx.size, 3), dtype=np.float64)
        t_unit = np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float64), (coat_idx.size, 1))
        if has_any_fiber:
            d_fib, r_cl, t_unit, _, _ = resolver.query_fibers_batch(c_pts)

        d_part = np.full(coat_idx.size, np.inf, dtype=np.float64)
        n_part = np.tile(np.array([1.0, 0.0, 0.0], dtype=np.float64), (coat_idx.size, 1))
        if resolver.has_particles:
            d_part, n_part = resolver.query_particle_normals_batch(c_pts)

        use_fib = has_any_fiber & (d_fib <= d_part)
        if np.any(use_fib):
            sel = np.flatnonzero(use_fib)
            glob_sel = coat_idx[sel]
            diff = c_pts[sel] - r_cl[sel]
            t_s = t_unit[sel]
            r_perp = diff - np.einsum("ij,ij->i", diff, t_s)[:, np.newaxis] * t_s
            rn = np.linalg.norm(r_perp, axis=1)
            bad = rn <= 1e-13
            n_r = np.empty_like(r_perp)
            good = ~bad
            if np.any(good):
                n_r[good] = r_perp[good] / rn[good, np.newaxis]
            if np.any(bad):
                n_r[bad] = _fallback_orthogonal_batch(t_s[bad])
            n_theta = np.cross(t_s, n_r)
            if coating_basis_mode == "radial_hoop_axial":
                e1_c, e2_c, e3_c = _orthonormalize_right_handed_batch(n_r, n_theta)
            else:
                e1_c, e2_c, e3_c = _orthonormalize_right_handed_batch(t_s, n_r)
            e1_arr[glob_sel] = e1_c
            e2_arr[glob_sel] = e2_c
            e3_arr[glob_sel] = e3_c

        use_part = (~use_fib) & resolver.has_particles
        if np.any(use_part):
            sel = np.flatnonzero(use_part)
            glob_sel = coat_idx[sel]
            n_r = n_part[sel]
            n_r = n_r / np.maximum(np.linalg.norm(n_r, axis=1, keepdims=True), 1e-15)
            t1 = _fallback_orthogonal_batch(n_r)
            t2 = np.cross(n_r, t1)
            if coating_basis_mode == "radial_hoop_axial":
                e1_c, e2_c, e3_c = _orthonormalize_right_handed_batch(n_r, t1)
            else:
                e1_c, e2_c, e3_c = _orthonormalize_right_handed_batch(t2, n_r)
            e1_arr[glob_sel] = e1_c
            e2_arr[glob_sel] = e2_c
            e3_arr[glob_sel] = e3_c

    return OrientationFieldResult(
        element_ids=element_ids,
        element_centroids=centroids,
        element_groups=tuple(groups),
        e1=e1_arr,
        e2=e2_arr,
        e3=e3_arr,
    )


# ---------------------------------------------------------------------------
# Exporters & Loaders: NPZ, HDF5, JSON, VTK (Visualization Only)
# ---------------------------------------------------------------------------


def export_orientations_npz(
    res: OrientationFieldResult, path: Union[str, Path]
) -> Path:
    """Export per-element orientation basis metadata to a NumPy ``.npz`` archive."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        element_ids=np.asarray(res.element_ids, dtype=np.int64),
        element_centroids=np.asarray(res.element_centroids, dtype=np.float64),
        element_groups=np.asarray(res.element_groups, dtype=str),
        e1=np.asarray(res.e1, dtype=np.float64),
        e2=np.asarray(res.e2, dtype=np.float64),
        e3=np.asarray(res.e3, dtype=np.float64),
    )
    return out_path


def load_orientations_npz(path: Union[str, Path]) -> OrientationFieldResult:
    """Load an :class:`OrientationFieldResult` from a ``.npz`` archive."""
    in_path = Path(path)
    if not in_path.is_file():
        raise FileNotFoundError(f"Orientation .npz file does not exist: {in_path}")
    with np.load(in_path, allow_pickle=False) as data:
        return OrientationFieldResult(
            element_ids=np.asarray(data["element_ids"], dtype=np.int64),
            element_centroids=np.asarray(data["element_centroids"], dtype=np.float64),
            element_groups=tuple(str(x) for x in data["element_groups"].tolist()),
            e1=np.asarray(data["e1"], dtype=np.float64),
            e2=np.asarray(data["e2"], dtype=np.float64),
            e3=np.asarray(data["e3"], dtype=np.float64),
        )


def export_orientations_hdf5(
    res: OrientationFieldResult, path: Union[str, Path]
) -> Path:
    """Export per-element orientation basis metadata to an HDF5 (``.h5``) file."""
    unique_groups = sorted(set(res.element_groups))
    g_to_id = {g: idx for idx, g in enumerate(unique_groups)}
    group_indices = np.array([g_to_id[g] for g in res.element_groups], dtype=np.int32)

    datasets = {
        "element_ids": np.asarray(res.element_ids, dtype=np.int64),
        "element_centroids": np.asarray(res.element_centroids, dtype=np.float64),
        "element_group_ids": group_indices,
        "e1": np.asarray(res.e1, dtype=np.float64),
        "e2": np.asarray(res.e2, dtype=np.float64),
        "e3": np.asarray(res.e3, dtype=np.float64),
    }
    root_attrs = {
        "num_elements": np.int64(len(res.element_ids)),
        "group_names": json.dumps(unique_groups),
    }
    return _write_hdf5_structured(path, datasets=datasets, root_attrs=root_attrs)


def load_orientations_hdf5(path: Union[str, Path]) -> OrientationFieldResult:
    """Load an :class:`OrientationFieldResult` from an HDF5 (``.h5``) file."""
    root = _read_hdf5_structured(path)
    children = root["children"]
    attrs = root["attrs"]
    group_names = [str(x) for x in json.loads(str(attrs["group_names"]))]
    group_ids = np.asarray(children["element_group_ids"]["data"], dtype=np.int32)
    element_groups = tuple(group_names[int(i)] for i in group_ids)
    return OrientationFieldResult(
        element_ids=np.asarray(children["element_ids"]["data"], dtype=np.int64),
        element_centroids=np.asarray(children["element_centroids"]["data"], dtype=np.float64),
        element_groups=element_groups,
        e1=np.asarray(children["e1"]["data"], dtype=np.float64),
        e2=np.asarray(children["e2"]["data"], dtype=np.float64),
        e3=np.asarray(children["e3"]["data"], dtype=np.float64),
    )


def export_orientations_json(
    res: OrientationFieldResult, path: Union[str, Path]
) -> Path:
    """Export per-element orientation basis metadata to a human-readable JSON file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "num_elements": int(len(res.element_ids)),
        "element_ids": [int(x) for x in res.element_ids.tolist()],
        "element_groups": list(res.element_groups),
        "element_centroids": res.element_centroids.tolist(),
        "e1": res.e1.tolist(),
        "e2": res.e2.tolist(),
        "e3": res.e3.tolist(),
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_path


def load_orientations_json(path: Union[str, Path]) -> OrientationFieldResult:
    """Load an :class:`OrientationFieldResult` from a JSON file."""
    in_path = Path(path)
    if not in_path.is_file():
        raise FileNotFoundError(f"Orientation .json file does not exist: {in_path}")
    payload = json.loads(in_path.read_text(encoding="utf-8"))
    return OrientationFieldResult(
        element_ids=np.asarray(payload["element_ids"], dtype=np.int64),
        element_centroids=np.asarray(payload["element_centroids"], dtype=np.float64),
        element_groups=tuple(str(x) for x in payload["element_groups"]),
        e1=np.asarray(payload["e1"], dtype=np.float64),
        e2=np.asarray(payload["e2"], dtype=np.float64),
        e3=np.asarray(payload["e3"], dtype=np.float64),
    )


def export_orientations_vtk(
    msh_path: Union[str, Path],
    res: OrientationFieldResult,
    out_vtk_path: Union[str, Path],
) -> Path:
    """Export bulk mesh with ``CELL_DATA`` orientation vectors ``e1``, ``e2``, ``e3`` to legacy VTK.

    Strictly intended for visual inspection (e.g. ParaView glyph rendering), NOT
    a finite-element solver input deck.
    """
    _, node_coords, bulk_elems = _read_bulk_mesh_elements(msh_path)
    eid_to_idx = {int(eid): idx for idx, eid in enumerate(res.element_ids.tolist())}

    matched_elems: List[Tuple[int, int, str, List[int], int]] = []
    used_nodes: Set[int] = set()
    for etag, etype, gname, nodes in bulk_elems:
        ridx = eid_to_idx.get(int(etag))
        if ridx is None:
            continue
        matched_elems.append((etag, etype, gname, nodes, ridx))
        used_nodes.update(nodes)

    sorted_node_tags = sorted(used_nodes)
    tag_to_vtk_idx = {tag: i for i, tag in enumerate(sorted_node_tags)}

    unique_groups = sorted(set(g for _, _, g, _, _ in matched_elems))
    g_to_id = {g: idx for idx, g in enumerate(unique_groups)}

    lines: List[str] = [
        "# vtk DataFile Version 3.0",
        "Fiber-Matrix SVE Per-Element Material Orientation Vectors (Visualization Only)",
        "ASCII",
        "DATASET UNSTRUCTURED_GRID",
        f"POINTS {len(sorted_node_tags)} double",
    ]
    for tag in sorted_node_tags:
        c = node_coords[tag]
        lines.append(f"{c[0]:.17g} {c[1]:.17g} {c[2]:.17g}")

    n_cells = len(matched_elems)
    total_conn_ints = sum(1 + len(nodes) for _, _, _, nodes, _ in matched_elems)
    lines.append(f"CELLS {n_cells} {total_conn_ints}")
    for _, _, _, nodes, _ in matched_elems:
        vidxs = " ".join(str(tag_to_vtk_idx[nid]) for nid in nodes)
        lines.append(f"{len(nodes)} {vidxs}")

    lines.append(f"CELL_TYPES {n_cells}")
    for _, etype, _, _, _ in matched_elems:
        _, _, vtk_ctype = _GMSH_ELEM_INFO[etype]
        lines.append(str(vtk_ctype))

    lines.append(f"CELL_DATA {n_cells}")
    lines.append("SCALARS group_id int 1")
    lines.append("LOOKUP_TABLE default")
    for _, _, gname, _, _ in matched_elems:
        lines.append(str(g_to_id[gname]))

    lines.append("SCALARS element_id int 1")
    lines.append("LOOKUP_TABLE default")
    for etag, _, _, _, _ in matched_elems:
        lines.append(str(etag))

    for vec_name, vec_arr in (("e1", res.e1), ("e2", res.e2), ("e3", res.e3)):
        lines.append(f"VECTORS {vec_name} double")
        for _, _, _, _, ridx in matched_elems:
            v = vec_arr[ridx]
            lines.append(f"{v[0]:.17g} {v[1]:.17g} {v[2]:.17g}")

    out_path = Path(out_vtk_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path
