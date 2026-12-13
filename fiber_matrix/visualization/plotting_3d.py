"""3D static visualization for deformable cylinders, rigid NURBS particles, and 3D meshes.

Uses Matplotlib ``Axes3D`` with merged depth-sorted ``Poly3DCollection`` meshes,
Lambertian directional shading, equal physical box aspect ratios, explicit padded
axis limits, and boundary-type styling consistent with the 2D visualizer.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

try:
    import matplotlib
    import matplotlib.colors as mcolors
    import matplotlib.cm as mcm
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

    _mpl_import_error: Optional[BaseException] = None
except (ImportError, OSError) as exc:
    matplotlib = None  # type: ignore[assignment]
    mcolors = None  # type: ignore[assignment]
    mcm = None  # type: ignore[assignment]
    plt = None  # type: ignore[assignment]
    Line3DCollection = None  # type: ignore[assignment]
    Poly3DCollection = None  # type: ignore[assignment]
    _mpl_import_error = exc

try:
    import gmsh

    _gmsh_import_error: Optional[BaseException] = None
except (ImportError, OSError) as exc:
    gmsh = None  # type: ignore[assignment]
    _gmsh_import_error = exc

from fiber_matrix.models.boundary import BoundaryType
from fiber_matrix.models.boundary_3d import BoxDomain3D
from fiber_matrix.models.cylinder_3d import DeformableCylinder3D
from fiber_matrix.models.rigid_particle_3d import RigidNURBSParticle3D


# Consistent boundary color styling per SPEC Section 3.2.1.
BOUNDARY_COLORS_3D: Dict[BoundaryType, str] = {
    BoundaryType.PERIODIC: "#16a34a",
    BoundaryType.FINITE: "#dc2626",
    BoundaryType.SYMMETRIC: "#7c3aed",
}

_LIGHT_DIR: np.ndarray = np.array([0.45, -0.55, 0.70], dtype=np.float64)
_LIGHT_DIR /= float(np.linalg.norm(_LIGHT_DIR))

_VALID_CYLINDER_COLOR_BY = ("deflection", "misalignment", "index", "uniform")
_VALID_NURBS_COLOR_BY = ("index", "sphericity", "volume", "uniform")
_VALID_CUTAWAY_MODES = ("octant", "plane_x", "plane_y", "plane_z", "none")

# Curated crisp categorical palette for index-colored 3D inclusions.
_INDEX_PALETTE: Tuple[str, ...] = (
    "#2563eb",
    "#ea580c",
    "#059669",
    "#7c3aed",
    "#db2777",
    "#0891b2",
    "#ca8a04",
    "#4f46e5",
    "#dc2626",
    "#16a34a",
    "#9333ea",
    "#0284c7",
)


def _check_matplotlib() -> None:
    if matplotlib is None or plt is None:
        detail = f" ({_mpl_import_error})" if _mpl_import_error is not None else ""
        raise ImportError(
            f"Matplotlib is required for 3D visualization{detail}."
        ) from _mpl_import_error


def _check_gmsh() -> None:
    if gmsh is None:
        detail = f" ({_gmsh_import_error})" if _gmsh_import_error is not None else ""
        raise ImportError(
            "GMSH python library is not available or missing system shared libraries"
            f"{detail}. Please install gmsh ('pip install gmsh') and required OpenGL/X11 libraries."
        ) from _gmsh_import_error


@dataclass(frozen=True)
class Mesh3DPlotData:
    """Extracted tetrahedral volume mesh data ready for 3D cutaway plotting."""

    nodes: np.ndarray
    matrix_tets: np.ndarray
    inclusion_tets: np.ndarray
    inclusion_group_name: str
    bbox_min: np.ndarray
    bbox_max: np.ndarray
    physical_groups: Tuple[Tuple[int, str], ...]
    matrix_volume: float
    inclusion_volume: float
    mesh_volume_fraction: float
    void_volume: float = 0.0
    void_volume_fraction: float = 0.0
    void_cavity_faces: Optional[np.ndarray] = None


def _tet_volumes(nodes: np.ndarray, tets: np.ndarray) -> np.ndarray:
    """Compute signed tetrahedral volumes ``(p1 - p0) . ((p2 - p0) x (p3 - p0)) / 6``."""
    if tets.size == 0:
        return np.empty(0, dtype=np.float64)
    p0 = nodes[tets[:, 0]]
    p1 = nodes[tets[:, 1]]
    p2 = nodes[tets[:, 2]]
    p3 = nodes[tets[:, 3]]
    cross = np.cross(p2 - p0, p3 - p0)
    return np.einsum("ij,ij->i", p1 - p0, cross) / 6.0


def load_3d_mesh_for_plotting(
    msh_path: Union[str, Path],
    inclusion_group_name: Optional[str] = None,
) -> Mesh3DPlotData:
    """Load a 3D tetrahedral ``.msh`` file via Gmsh for 3D visualization.

    Parameters
    ----------
    msh_path : str or Path
        Path to the Gmsh ``.msh`` volume mesh file.
    inclusion_group_name : str, optional
        Name of the dim=3 physical group for inclusions. If ``None``, auto-detects
        ``"Fibers"``, ``"Particles"``, or the first non-``"Matrix"`` dim=3 group.

    Returns
    -------
    Mesh3DPlotData
        Dense 0-indexed node coordinates, matrix/inclusion tetrahedra, bounding box,
        physical group list, and domain volumes.
    """
    _check_gmsh()
    path = Path(msh_path)
    if not path.is_file():
        raise FileNotFoundError(f"3D mesh file not found: {path}")

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.open(str(path))

        node_tags, node_coords, _ = gmsh.model.mesh.getNodes()
        if len(node_tags) == 0:
            raise ValueError(f"Mesh file contains no nodes: {path}")

        node_tags_arr = np.asarray(node_tags, dtype=np.int64)
        nodes = np.asarray(node_coords, dtype=np.float64).reshape(-1, 3)

        # Build fast tag -> 0-based index mapping (handles non-contiguous tags cleanly).
        max_tag = int(np.max(node_tags_arr))
        if max_tag < 10_000_000 and int(np.min(node_tags_arr)) >= 0:
            tag_lookup = np.full(max_tag + 1, -1, dtype=np.int64)
            tag_lookup[node_tags_arr] = np.arange(len(node_tags_arr), dtype=np.int64)
            use_dense_lookup = True
        else:
            tag_map = {int(t): idx for idx, t in enumerate(node_tags_arr)}
            use_dense_lookup = False

        def _map_tet_nodes(raw_nodes: np.ndarray) -> np.ndarray:
            if raw_nodes.size == 0:
                return np.empty((0, 4), dtype=np.int64)
            arr = np.asarray(raw_nodes, dtype=np.int64).reshape(-1, 4)
            if use_dense_lookup:
                return tag_lookup[arr]
            flat = np.fromiter((tag_map[int(v)] for v in arr.ravel()), dtype=np.int64, count=arr.size)
            return flat.reshape(-1, 4)

        raw_pgs = gmsh.model.getPhysicalGroups()
        physical_groups: List[Tuple[int, str]] = []
        vol_group_entities: Dict[str, List[int]] = {}
        for dim, pg_tag in raw_pgs:
            name = gmsh.model.getPhysicalName(dim, pg_tag) or f"Group_{dim}_{pg_tag}"
            physical_groups.append((int(dim), str(name)))
            if int(dim) == 3:
                ent_tags = list(gmsh.model.getEntitiesForPhysicalGroup(3, pg_tag))
                vol_group_entities.setdefault(str(name), []).extend(int(e) for e in ent_tags)

        # Resolve inclusion group name.
        resolved_inc_name: str
        if inclusion_group_name is not None:
            resolved_inc_name = str(inclusion_group_name)
        else:
            non_matrix = [name for name in vol_group_entities if name != "Matrix"]
            if "Fibers" in non_matrix:
                resolved_inc_name = "Fibers"
            elif "Particles" in non_matrix:
                resolved_inc_name = "Particles"
            elif non_matrix:
                resolved_inc_name = non_matrix[0]
            else:
                resolved_inc_name = "Inclusions"

        def _collect_tets_for_entities(entity_tags: Sequence[int]) -> np.ndarray:
            chunks: List[np.ndarray] = []
            for ent in entity_tags:
                elem_types, _, elem_node_tags = gmsh.model.mesh.getElements(3, int(ent))
                for etype, enodes in zip(elem_types, elem_node_tags):
                    # Element type 4 = 4-node linear tetrahedron; type 11 = 10-node tet (take 4 corners)
                    if int(etype) == 4:
                        chunks.append(_map_tet_nodes(np.asarray(enodes, dtype=np.int64)))
                    elif int(etype) == 11:
                        arr10 = np.asarray(enodes, dtype=np.int64).reshape(-1, 10)
                        chunks.append(_map_tet_nodes(arr10[:, :4].ravel()))
            if not chunks:
                return np.empty((0, 4), dtype=np.int64)
            return np.vstack(chunks)

        if vol_group_entities:
            matrix_tets = _collect_tets_for_entities(vol_group_entities.get("Matrix", []))
            inclusion_tets = _collect_tets_for_entities(
                vol_group_entities.get(resolved_inc_name, [])
            )
        else:
            # Fallback if mesh has no dim=3 physical groups: treat all 3D tets as matrix.
            all_vols = [int(tag) for _, tag in gmsh.model.getEntities(3)]
            matrix_tets = _collect_tets_for_entities(all_vols)
            inclusion_tets = np.empty((0, 4), dtype=np.int64)

        mat_vol = float(np.sum(np.abs(_tet_volumes(nodes, matrix_tets))))
        inc_vol = float(np.sum(np.abs(_tet_volumes(nodes, inclusion_tets))))
        total_vol = mat_vol + inc_vol
        vf = float(inc_vol / total_vol) if total_vol > 0.0 else 0.0

        # Compute bounding box from nodes actually referenced by 3D elements if available.
        used_chunks = []
        if matrix_tets.size > 0:
            used_chunks.append(matrix_tets.ravel())
        if inclusion_tets.size > 0:
            used_chunks.append(inclusion_tets.ravel())
        if used_chunks:
            used_idx = np.unique(np.concatenate(used_chunks))
            used_pts = nodes[used_idx]
        else:
            used_pts = nodes

        bbox_min = np.min(used_pts, axis=0)
        bbox_max = np.max(used_pts, axis=0)

        # Identify internal void cavity boundary triangles (single-incident across all solid tets, off outer bbox)
        all_solid_tets = (
            np.vstack((matrix_tets, inclusion_tets))
            if (matrix_tets.size > 0 and inclusion_tets.size > 0)
            else (matrix_tets if matrix_tets.size > 0 else inclusion_tets)
        )
        cavity_faces = np.empty((0, 3), dtype=np.int64)
        void_vol = 0.0
        void_vf = 0.0
        if all_solid_tets.size > 0:
            ext_oriented = _extract_oriented_boundary_faces(nodes, all_solid_tets)
            if ext_oriented.shape[0] > 0:
                spans = bbox_max - bbox_min
                extent = float(np.linalg.norm(spans))
                tol_b = max(extent * 1e-4, 1e-12)
                p0 = nodes[ext_oriented[:, 0]]
                p1 = nodes[ext_oriented[:, 1]]
                p2 = nodes[ext_oriented[:, 2]]
                on_outer = np.zeros(ext_oriented.shape[0], dtype=bool)
                for ax_i in range(3):
                    lo_v = float(bbox_min[ax_i])
                    hi_v = float(bbox_max[ax_i])
                    on_outer |= (
                        (np.abs(p0[:, ax_i] - lo_v) <= tol_b)
                        & (np.abs(p1[:, ax_i] - lo_v) <= tol_b)
                        & (np.abs(p2[:, ax_i] - lo_v) <= tol_b)
                    )
                    on_outer |= (
                        (np.abs(p0[:, ax_i] - hi_v) <= tol_b)
                        & (np.abs(p1[:, ax_i] - hi_v) <= tol_b)
                        & (np.abs(p2[:, ax_i] - hi_v) <= tol_b)
                    )
                cavity_faces = ext_oriented[~on_outer]
                box_vol = float(np.prod(spans))
                if cavity_faces.shape[0] > 0 and box_vol > 0.0 and total_vol < box_vol:
                    void_vol = max(0.0, box_vol - total_vol)
                    void_vf = void_vol / box_vol

        return Mesh3DPlotData(
            nodes=nodes,
            matrix_tets=matrix_tets,
            inclusion_tets=inclusion_tets,
            inclusion_group_name=resolved_inc_name,
            bbox_min=bbox_min,
            bbox_max=bbox_max,
            physical_groups=tuple(physical_groups),
            matrix_volume=mat_vol,
            inclusion_volume=inc_vol,
            mesh_volume_fraction=vf,
            void_volume=void_vol,
            void_volume_fraction=void_vf,
            void_cavity_faces=cavity_faces,
        )
    finally:
        if gmsh.isInitialized():
            gmsh.finalize()


def _remove_managed_colorbar(ax: Any) -> None:
    """Safely remove any previously attached colorbar tracked on ``ax`` and restore geometry."""
    old_cbar = getattr(ax, "_fm_colorbar", None)
    if old_cbar is not None:
        try:
            old_cbar.remove()
        except Exception:
            pass
        ax._fm_colorbar = None

    orig_ss = getattr(ax, "_fm_orig_subplotspec", None)
    if orig_ss is not None and hasattr(ax, "set_subplotspec"):
        try:
            ax.set_subplotspec(orig_ss)
        except Exception:
            pass

    orig_pos = getattr(ax, "_fm_orig_position", None)
    if orig_pos is not None:
        try:
            ax.set_position(orig_pos, which="both")
        except Exception:
            pass


def _prepare_axes_3d(
    fig: Optional[Any],
    ax: Optional[Any],
    figsize: Tuple[float, float] = (8.0, 6.5),
) -> Tuple[Any, Any]:
    """Validate or construct a Matplotlib ``(Figure, Axes3D)`` pair."""
    _check_matplotlib()

    if ax is not None:
        if not hasattr(ax, "get_zlim"):
            raise ValueError(
                "Provided axes 'ax' must be a 3D Axes3D (created with projection='3d')."
            )
        _remove_managed_colorbar(ax)
        if fig is None:
            fig = ax.figure
        ax.clear()
        return fig, ax

    if fig is None:
        fig = plt.figure(figsize=figsize, facecolor="white")
        ax = fig.add_subplot(111, projection="3d")
        return fig, ax

    ax = fig.add_subplot(111, projection="3d")
    return fig, ax


def _configure_axes_3d(
    ax: Any,
    bbox_min: np.ndarray,
    bbox_max: np.ndarray,
    *,
    elev: float,
    azim: float,
    title: Optional[str] = None,
    pad_fraction: float = 0.08,
) -> None:
    """Apply equal physical box aspect ratio, padded limits, lighting-friendly panes, and view."""
    lo = np.asarray(bbox_min, dtype=np.float64)
    hi = np.asarray(bbox_max, dtype=np.float64)
    spans = np.maximum(hi - lo, 1e-30)
    max_span = float(np.max(spans))
    pad = max(pad_fraction * max_span, 1e-30)

    ax.set_xlim(float(lo[0] - pad), float(hi[0] + pad))
    ax.set_ylim(float(lo[1] - pad), float(hi[1] + pad))
    ax.set_zlim(float(lo[2] - pad), float(hi[2] + pad))

    # Equal physical aspect ratio matching padded limits.
    padded_spans = spans + 2.0 * pad
    ax.set_box_aspect(padded_spans.tolist())
    ax.view_init(elev=float(elev), azim=float(azim))

    ax.set_xlabel("X", labelpad=6)
    ax.set_ylabel("Y", labelpad=6)
    ax.set_zlabel("Z", labelpad=6)

    # Clean, subtle panes so shaded 3D geometry stands out clearly.
    for axis_obj in (ax.xaxis, ax.yaxis, ax.zaxis):
        try:
            axis_obj.pane.fill = True
            axis_obj.pane.set_facecolor((0.97, 0.98, 0.99, 0.55))
            axis_obj.pane.set_edgecolor((0.82, 0.85, 0.90, 0.8))
        except Exception:
            pass
    ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.45)

    if title:
        ax.set_title(title, fontsize=11, fontweight="bold", pad=10)


def _shade_triangles_lambertian(
    tri_verts: np.ndarray,
    base_rgba: np.ndarray,
    *,
    two_sided: bool = False,
    ambient: float = 0.38,
    diffuse: float = 0.62,
) -> np.ndarray:
    """Apply vectorized Lambertian directional shading to per-triangle RGBA colors.

    Parameters
    ----------
    tri_verts : np.ndarray
        Shape ``(M, 3, 3)`` triangle vertex coordinates.
    base_rgba : np.ndarray
        Shape ``(M, 4)`` base RGBA colors in ``[0, 1]``.
    two_sided : bool, optional
        If True, use ``|n . L|``; otherwise use oriented ``max(0, n . L)``.
    """
    m = tri_verts.shape[0]
    if m == 0:
        return np.empty((0, 4), dtype=np.float64)

    e1 = tri_verts[:, 1, :] - tri_verts[:, 0, :]
    e2 = tri_verts[:, 2, :] - tri_verts[:, 0, :]
    normals = np.cross(e1, e2)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-30, norms, 1.0)
    unit_n = normals / safe_norms

    ndotl = unit_n @ _LIGHT_DIR
    if two_sided:
        lambert = np.abs(ndotl)
    else:
        # Mild wrap-around hemisphere fill prevents pitch-black backfaces while preserving strong 3D relief.
        lambert = np.maximum(0.0, ndotl) + 0.12 * np.maximum(0.0, -ndotl)

    intensity = np.clip(ambient + diffuse * lambert, 0.0, 1.0)
    shaded = base_rgba.copy()
    shaded[:, :3] = np.clip(base_rgba[:, :3] * intensity[:, np.newaxis], 0.0, 1.0)
    return shaded


def _draw_domain_box_3d(ax: Any, domain: BoxDomain3D) -> None:
    """Draw the 12 edges of ``BoxDomain3D`` colored by adjacent ``BoundaryType``."""
    x0, y0, z0 = (float(domain.origin[0]), float(domain.origin[1]), float(domain.origin[2]))
    x1, y1, z1 = (
        float(domain.max_corner[0]),
        float(domain.max_corner[1]),
        float(domain.max_corner[2]),
    )

    corners = np.array(
        [
            [x0, y0, z0],  # 0
            [x1, y0, z0],  # 1
            [x1, y1, z0],  # 2
            [x0, y1, z0],  # 3
            [x0, y0, z1],  # 4
            [x1, y0, z1],  # 5
            [x1, y1, z1],  # 6
            [x0, y1, z1],  # 7
        ],
        dtype=np.float64,
    )

    # Each edge is shared by two faces: (corner_a, corner_b, face_name_1, face_name_2)
    edge_specs = (
        (0, 1, "front", "bottom"),
        (1, 2, "right", "bottom"),
        (2, 3, "back", "bottom"),
        (3, 0, "left", "bottom"),
        (4, 5, "front", "top"),
        (5, 6, "right", "top"),
        (6, 7, "back", "top"),
        (7, 4, "left", "top"),
        (0, 4, "left", "front"),
        (1, 5, "right", "front"),
        (2, 6, "right", "back"),
        (3, 7, "left", "back"),
    )

    # Priority when two faces with different boundary types meet at an edge:
    # FINITE > SYMMETRIC > PERIODIC so non-periodic walls are clearly highlighted.
    priority = {
        BoundaryType.FINITE: 2,
        BoundaryType.SYMMETRIC: 1,
        BoundaryType.PERIODIC: 0,
    }

    segments = []
    colors = []
    linestyles = []
    for c_a, c_b, f1, f2 in edge_specs:
        t1 = domain.face_map[f1].type
        t2 = domain.face_map[f2].type
        chosen = t1 if priority[t1] >= priority[t2] else t2
        segments.append([corners[c_a], corners[c_b]])
        colors.append(BOUNDARY_COLORS_3D[chosen])
        if chosen is BoundaryType.PERIODIC:
            linestyles.append("--")
        elif chosen is BoundaryType.SYMMETRIC:
            linestyles.append("-.")
        else:
            linestyles.append("-")

    lc = Line3DCollection(
        segments,
        colors=colors,
        linewidths=1.45,
        linestyles=linestyles,
        alpha=0.90,
    )
    ax.add_collection3d(lc)


def _parallel_transport_frames(tans: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute twist-free parallel-transport (Bishop) orthonormal frames ``(u, v)`` along tangents."""
    m = tans.shape[0]
    u = np.zeros((m, 3), dtype=np.float64)
    v = np.zeros((m, 3), dtype=np.float64)

    t0 = tans[0]
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(t0[0]) < 0.85 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    u0 = ref - float(np.dot(ref, t0)) * t0
    u0_norm = float(np.linalg.norm(u0))
    if u0_norm <= 1e-12:
        u0 = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        u0 = u0 - float(np.dot(u0, t0)) * t0
        u0 /= float(np.linalg.norm(u0))
    else:
        u0 /= u0_norm

    u[0] = u0
    v[0] = np.cross(t0, u0)

    for k in range(1, m):
        t_prev = tans[k - 1]
        t_curr = tans[k]
        axis = np.cross(t_prev, t_curr)
        sin_ang = float(np.linalg.norm(axis))
        cos_ang = float(np.clip(np.dot(t_prev, t_curr), -1.0, 1.0))

        if sin_ang <= 1e-12:
            # Nearly parallel tangents: project previous normal onto new normal plane.
            uk = u[k - 1] - float(np.dot(u[k - 1], t_curr)) * t_curr
        else:
            axis_unit = axis / sin_ang
            ang = math.atan2(sin_ang, cos_ang)
            # Rodrigues rotation of u[k - 1] around axis_unit by ang.
            u_prev = u[k - 1]
            uk = (
                u_prev * math.cos(ang)
                + np.cross(axis_unit, u_prev) * math.sin(ang)
                + axis_unit * float(np.dot(axis_unit, u_prev)) * (1.0 - math.cos(ang))
            )
            # Remove numerical drift along t_curr.
            uk = uk - float(np.dot(uk, t_curr)) * t_curr

        uk_norm = float(np.linalg.norm(uk))
        if uk_norm <= 1e-12:
            r_fb = np.array([1.0, 0.0, 0.0]) if abs(t_curr[0]) < 0.85 else np.array([0.0, 1.0, 0.0])
            uk = r_fb - float(np.dot(r_fb, t_curr)) * t_curr
            uk /= float(np.linalg.norm(uk))
        else:
            uk /= uk_norm

        u[k] = uk
        vk = np.cross(t_curr, uk)
        vk_norm = float(np.linalg.norm(vk))
        v[k] = vk / vk_norm if vk_norm > 1e-12 else vk

    return u, v


def _clip_tris_against_z_plane(
    tri_verts: np.ndarray,
    tri_vals: np.ndarray,
    z_plane: float,
    keep_above: bool,
) -> Tuple[np.ndarray, np.ndarray, List[Tuple[np.ndarray, np.ndarray]]]:
    """Clip triangles against ``z >= z_plane`` (or ``z <= z_plane``) and return cut edges."""
    if tri_verts.shape[0] == 0:
        return tri_verts, tri_vals, []

    sign = 1.0 if keep_above else -1.0
    signed_d = sign * (tri_verts[:, :, 2] - z_plane)  # (T, 3)
    inside = signed_d >= -1e-12
    n_in = np.sum(inside, axis=1)

    out_tris: List[np.ndarray] = []
    out_vals: List[np.ndarray] = []
    cut_edges: List[Tuple[np.ndarray, np.ndarray]] = []

    all_in = n_in == 3
    if np.any(all_in):
        out_tris.append(tri_verts[all_in])
        out_vals.append(tri_vals[all_in])

    partial_indices = np.nonzero((n_in == 1) | (n_in == 2))[0]
    for idx in partial_indices:
        tri = tri_verts[idx]
        d = signed_d[idx]
        val = float(tri_vals[idx])
        poly: List[np.ndarray] = []
        intersections: List[np.ndarray] = []
        for k in range(3):
            p_curr = tri[k]
            p_next = tri[(k + 1) % 3]
            d_curr = float(d[k])
            d_next = float(d[(k + 1) % 3])
            in_curr = d_curr >= -1e-12
            in_next = d_next >= -1e-12
            if in_curr:
                poly.append(p_curr)
            if in_curr != in_next:
                denom = d_curr - d_next
                t = 0.0 if abs(denom) <= 1e-30 else (d_curr / denom)
                t = min(1.0, max(0.0, t))
                p_int = p_curr + t * (p_next - p_curr)
                p_int[2] = z_plane
                poly.append(p_int)
                intersections.append(p_int)
        if len(intersections) == 2:
            if float(np.linalg.norm(intersections[1] - intersections[0])) > 1e-12:
                cut_edges.append((intersections[0], intersections[1]))
        if len(poly) == 3:
            out_tris.append(np.array([poly], dtype=np.float64))
            out_vals.append(np.array([val], dtype=np.float64))
        elif len(poly) == 4:
            out_tris.append(
                np.array([[poly[0], poly[1], poly[2]], [poly[0], poly[2], poly[3]]], dtype=np.float64)
            )
            out_vals.append(np.array([val, val], dtype=np.float64))

    if not out_tris:
        return np.empty((0, 3, 3), dtype=np.float64), np.empty(0, dtype=np.float64), cut_edges
    return np.concatenate(out_tris, axis=0), np.concatenate(out_vals, axis=0), cut_edges


def _build_flat_z_cap_tris(
    cut_edges: List[Tuple[np.ndarray, np.ndarray]],
    z_plane: float,
    outward_z: float,
    cap_val: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build outward-oriented fan triangles closing a convex/star cut loop on ``z = z_plane``."""
    if len(cut_edges) < 3:
        return np.empty((0, 3, 3), dtype=np.float64), np.empty(0, dtype=np.float64)
    pts_all = np.array([p for edge in cut_edges for p in edge], dtype=np.float64)
    center = np.mean(pts_all, axis=0)
    center[2] = z_plane

    tris: List[np.ndarray] = []
    for p_a, p_b in cut_edges:
        cross_z = (p_a[0] - center[0]) * (p_b[1] - center[1]) - (p_a[1] - center[1]) * (p_b[0] - center[0])
        if abs(cross_z) <= 1e-24:
            continue
        if (cross_z * outward_z) > 0.0:
            tris.append(np.array([center, p_a, p_b], dtype=np.float64))
        else:
            tris.append(np.array([center, p_b, p_a], dtype=np.float64))
    if not tris:
        return np.empty((0, 3, 3), dtype=np.float64), np.empty(0, dtype=np.float64)
    arr = np.stack(tris, axis=0)
    return arr, np.full(arr.shape[0], float(cap_val), dtype=np.float64)


def _build_cylinder_tube_mesh(
    cyl: DeformableCylinder3D,
    *,
    axial_samples: int,
    ring_points: int,
    shift: Optional[np.ndarray] = None,
    domain: Optional[BoxDomain3D] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build closed outward-oriented tubular triangle mesh for a deformable cylinder.

    For continuous cylinders (``cyl.continuous=True``) when ``domain`` is supplied,
    the tube is extended past the bottom and top faces and cleanly clipped flush
    with ``z = domain.origin[2]`` and ``z = domain.max_corner[2]`` with flat caps.
    """
    if cyl.continuous and domain is not None:
        z_min = float(domain.origin[2])
        z_max = float(domain.max_corner[2])
        z_periodic = bool(domain.periodic_axes[2])
        end_tans = cyl.get_centerline_tangents(np.array([0.0, cyl.length], dtype=np.float64))
        min_tz = min(
            abs(float(end_tans[0, 2])),
            abs(float(end_tans[1, 2])),
            abs(float(cyl.direction[2])),
        )
        safe_tz = max(min_tz, 0.1)
        pad_s = (
            cyl.radius * math.sqrt(max(0.0, 1.0 - min_tz * min_tz)) / safe_tz
            + 0.75 * cyl.radius
        )
        if z_periodic:
            pad_s = min(pad_s, 0.45 * cyl.length)
        n_ext = max(int(axial_samples) + 4, 16)
        pts, tans = cyl.get_extended_centerline_points_and_tangents(
            pad_s, n_ext, z_periodic=z_periodic
        )
        n_actual = pts.shape[0]
        if z_periodic:
            n_per_period = max(n_ext - 1, 2 * cyl.beam.num_elements, 24)
            ds = cyl.length / float(n_per_period)
            k_pad = max(4, int(math.ceil(pad_s / ds)))
            s_ext = np.arange(-k_pad, n_per_period + k_pad + 1, dtype=np.float64) * ds
            s_clamped = np.mod(s_ext, cyl.length)
        else:
            s_ext = np.linspace(-pad_s, cyl.length + pad_s, n_actual, dtype=np.float64)
            s_clamped = np.clip(s_ext, 0.0, cyl.length)
        v_def = cyl.beam.beam_1d.evaluate_deflection(cyl.dofs_1, s_clamped)
        w_def = cyl.beam.beam_1d.evaluate_deflection(cyl.dofs_2, s_clamped)
        def_mag = np.hypot(v_def, w_def)
    else:
        s_vals = np.linspace(0.0, cyl.length, axial_samples, dtype=np.float64)
        pts = cyl.get_centerline_points(s_vals)
        tans = cyl.get_centerline_tangents(s_vals)
        v_def = cyl.beam.beam_1d.evaluate_deflection(cyl.dofs_1, s_vals)
        w_def = cyl.beam.beam_1d.evaluate_deflection(cyl.dofs_2, s_vals)
        def_mag = np.hypot(v_def, w_def)

    if shift is not None:
        pts = pts + shift[np.newaxis, :]

    u_frame, v_frame = _parallel_transport_frames(tans)
    angles = np.linspace(0.0, 2.0 * math.pi, ring_points, endpoint=False)
    cos_a = np.cos(angles)[np.newaxis, :, np.newaxis]
    sin_a = np.sin(angles)[np.newaxis, :, np.newaxis]

    rings = (
        pts[:, np.newaxis, :]
        + cyl.radius * (cos_a * u_frame[:, np.newaxis, :] + sin_a * v_frame[:, np.newaxis, :])
    )

    j_idx = np.arange(ring_points)
    j_next = (j_idx + 1) % ring_points

    r00 = rings[:-1, j_idx, :]
    r01 = rings[:-1, j_next, :]
    r10 = rings[1:, j_idx, :]
    r11 = rings[1:, j_next, :]

    lat_tri1 = np.stack((r00, r01, r11), axis=2).reshape(-1, 3, 3)
    lat_tri2 = np.stack((r00, r11, r10), axis=2).reshape(-1, 3, 3)

    seg_def = 0.5 * (def_mag[:-1] + def_mag[1:])
    seg_def_rep = np.repeat(seg_def, ring_points)

    if cyl.continuous and domain is not None:
        lat_verts = np.concatenate((lat_tri1, lat_tri2), axis=0)
        lat_defs = np.concatenate((seg_def_rep, seg_def_rep), axis=0)
        z_min = float(domain.origin[2])
        z_max = float(domain.max_corner[2])
        v_bot_clipped, d_bot_clipped, edges_bot = _clip_tris_against_z_plane(
            lat_verts, lat_defs, z_min, keep_above=True
        )
        v_clipped, d_clipped, edges_top = _clip_tris_against_z_plane(
            v_bot_clipped, d_bot_clipped, z_max, keep_above=False
        )
        end_v0 = float(np.hypot(
            cyl.beam.beam_1d.evaluate_deflection(cyl.dofs_1, np.array([0.0]))[0],
            cyl.beam.beam_1d.evaluate_deflection(cyl.dofs_2, np.array([0.0]))[0],
        ))
        end_v1 = float(np.hypot(
            cyl.beam.beam_1d.evaluate_deflection(cyl.dofs_1, np.array([cyl.length]))[0],
            cyl.beam.beam_1d.evaluate_deflection(cyl.dofs_2, np.array([cyl.length]))[0],
        ))
        cap_bot_v, cap_bot_d = _build_flat_z_cap_tris(edges_bot, z_min, -1.0, end_v0)
        cap_top_v, cap_top_d = _build_flat_z_cap_tris(edges_top, z_max, +1.0, end_v1)
        parts_v = [arr for arr in (v_clipped, cap_bot_v, cap_top_v) if arr.shape[0] > 0]
        parts_d = [arr for arr in (d_clipped, cap_bot_d, cap_top_d) if arr.shape[0] > 0]
        if not parts_v:
            return np.empty((0, 3, 3), dtype=np.float64), np.empty(0, dtype=np.float64)
        return np.concatenate(parts_v, axis=0), np.concatenate(parts_d, axis=0)

    # Start cap at s = 0 (outward normal = -t[0]): (center, ring[j_next], ring[j])
    c_start = np.broadcast_to(pts[0], (ring_points, 3))
    cap_start = np.stack((c_start, rings[0, j_next, :], rings[0, j_idx, :]), axis=1)
    cap_start_def = np.full(ring_points, float(def_mag[0]), dtype=np.float64)

    # End cap at s = L (outward normal = +t[-1]): (center, ring[j], ring[j_next])
    c_end = np.broadcast_to(pts[-1], (ring_points, 3))
    cap_end = np.stack((c_end, rings[-1, j_idx, :], rings[-1, j_next, :]), axis=1)
    cap_end_def = np.full(ring_points, float(def_mag[-1]), dtype=np.float64)

    tri_verts = np.concatenate((lat_tri1, lat_tri2, cap_start, cap_end), axis=0)
    tri_defs = np.concatenate((seg_def_rep, seg_def_rep, cap_start_def, cap_end_def), axis=0)
    return tri_verts, tri_defs


def _filter_tris_in_domain(
    tri_verts: np.ndarray, domain: BoxDomain3D
) -> np.ndarray:
    """Return boolean mask of triangles whose centroids lie inside ``[origin, max_corner]``."""
    if tri_verts.shape[0] == 0:
        return np.empty(0, dtype=bool)
    centroids = np.mean(tri_verts, axis=1)
    return np.asarray(
        np.all(centroids >= domain.origin[np.newaxis, :], axis=1)
        & np.all(centroids <= domain.max_corner[np.newaxis, :], axis=1),
        dtype=bool,
    )


def _attach_colorbar(
    fig: Any,
    ax: Any,
    cmap_obj: Any,
    norm: Any,
    label: str,
) -> Any:
    """Attach a managed colorbar to ``fig``/``ax`` and track it on ``ax._fm_colorbar``.

    Snapshots the original ``subplotspec`` and axes position before ``fig.colorbar``
    shrinks ``ax`` so subsequent redraws restore the exact unshrunk geometry without
    recursive ``SubGridSpec`` collapse.
    """
    if not hasattr(ax, "_fm_orig_position"):
        ax._fm_orig_position = ax.get_position(original=True).frozen()
    if not hasattr(ax, "_fm_orig_subplotspec") and hasattr(ax, "get_subplotspec"):
        try:
            ax._fm_orig_subplotspec = ax.get_subplotspec()
        except Exception:
            ax._fm_orig_subplotspec = None

    sm = mcm.ScalarMappable(cmap=cmap_obj, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, shrink=0.68, pad=0.08, aspect=20)
    cbar.set_label(label, fontsize=9)
    cbar.ax.tick_params(labelsize=8)
    ax._fm_colorbar = cbar
    return cbar


def _collect_void_overlay_triangles(
    voids: Sequence[RigidNURBSParticle3D],
    domain: BoxDomain3D,
    *,
    show_periodic_ghosts: bool = True,
    clip_to_domain: bool = False,
    void_color: str = "#e11d48",
    void_alpha: float = 0.42,
    num_u: int = 14,
    num_v: int = 20,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build shaded translucent triangle arrays ``(tris, facecolors, edgecolors)`` for void overlays."""
    v_list = list(voids)
    if not v_list:
        return (
            np.empty((0, 3, 3), dtype=np.float64),
            np.empty((0, 4), dtype=np.float64),
            np.empty((0, 4), dtype=np.float64),
        )

    v_alpha = float(np.clip(void_alpha, 0.0, 1.0))
    base_col = np.array(mcolors.to_rgba(void_color, alpha=v_alpha), dtype=np.float64)
    ghost_col = np.array(
        mcolors.to_rgba(void_color, alpha=min(0.18, 0.5 * v_alpha)), dtype=np.float64
    )

    t_chunks: List[np.ndarray] = []
    fc_chunks: List[np.ndarray] = []
    ec_chunks: List[np.ndarray] = []

    for v in v_list:
        lverts, tris, _ = v.shape.tessellate(num_u=num_u, num_v=num_v)
        wverts = v.transform_points(lverts)
        tv = wverts[tris]
        eq_r = v.shape.compute_shape_metrics().equivalent_radius
        amin, amax = v.get_world_aabb()
        rel_shifts = domain.get_relevant_periodic_shifts(
            amin, amax, margin=0.05 * eq_r, include_zero=False
        )

        if clip_to_domain:
            mask = _filter_tris_in_domain(tv, domain)
            tv = tv[mask]
            for sh in rel_shifts:
                gw = v.transform_points(lverts, shift=sh)
                gtv = gw[tris]
                gm = _filter_tris_in_domain(gtv, domain)
                if np.any(gm):
                    tv = np.concatenate((tv, gtv[gm]), axis=0)

        if tv.shape[0] > 0:
            raw_fc = np.broadcast_to(base_col, (tv.shape[0], 4)).copy()
            shaded_fc = _shade_triangles_lambertian(tv, raw_fc, two_sided=True)
            ec = shaded_fc.copy()
            ec[:, :3] *= 0.55
            ec[:, 3] = min(0.45, 0.85 * v_alpha)
            t_chunks.append(tv)
            fc_chunks.append(shaded_fc)
            ec_chunks.append(ec)

        if show_periodic_ghosts and not clip_to_domain and rel_shifts:
            gu = max(8, num_u // 2)
            gv = max(12, num_v // 2)
            gl, gt, _ = v.shape.tessellate(num_u=gu, num_v=gv)
            for sh in rel_shifts:
                gtv = v.transform_points(gl, shift=sh)[gt]
                g_fc = _shade_triangles_lambertian(
                    gtv,
                    np.broadcast_to(ghost_col, (gtv.shape[0], 4)).copy(),
                    two_sided=True,
                )
                t_chunks.append(gtv)
                fc_chunks.append(g_fc)
                ec_chunks.append(np.zeros((gtv.shape[0], 4), dtype=np.float64))

    if not t_chunks:
        return (
            np.empty((0, 3, 3), dtype=np.float64),
            np.empty((0, 4), dtype=np.float64),
            np.empty((0, 4), dtype=np.float64),
        )
    return (
        np.concatenate(t_chunks, axis=0),
        np.concatenate(fc_chunks, axis=0),
        np.concatenate(ec_chunks, axis=0),
    )


def draw_cylinders_3d(
    cylinders: Sequence[DeformableCylinder3D],
    domain: BoxDomain3D,
    *,
    fig: Optional[Any] = None,
    ax: Optional[Any] = None,
    show_periodic_ghosts: bool = True,
    show_centerlines: bool = False,
    show_domain_box: bool = True,
    clip_to_domain: bool = False,
    color_by: str = "deflection",
    cmap: str = "viridis",
    ring_points: int = 16,
    axial_samples: int = 24,
    elev: float = 24.0,
    azim: float = -52.0,
    title: Optional[str] = None,
    show_colorbar: bool = True,
    alpha: float = 1.0,
    voids: Optional[Sequence[RigidNURBSParticle3D]] = None,
    show_voids: bool = True,
    void_color: str = "#e11d48",
    void_alpha: float = 0.42,
) -> Tuple[Any, Any]:
    """Render 3D deformable cylinders inside a ``BoxDomain3D``.

    Parameters
    ----------
    cylinders : Sequence[DeformableCylinder3D]
        Deformable cylinders to visualize. Empty sequences are handled cleanly.
    domain : BoxDomain3D
        3D RVE box domain.
    fig : Figure, optional
        Existing Matplotlib figure.
    ax : Axes3D, optional
        Existing 3D axes. Raises ``ValueError`` if not 3D.
    show_periodic_ghosts : bool, optional
        Draw translucent periodic ghost images when ``clip_to_domain`` is False.
    show_centerlines : bool, optional
        Overlay deformed beam centerlines.
    show_domain_box : bool, optional
        Draw domain box wireframe colored by ``BoundaryType``.
    clip_to_domain : bool, optional
        Filter out tube triangles whose centroids lie outside the domain box
        and omit exterior periodic ghosts.
    color_by : {"deflection", "misalignment", "index", "uniform"}, optional
        Surface coloring mode.
    cmap : str, optional
        Matplotlib colormap name for continuous scalar modes.
    ring_points : int, optional
        Circumferential discretization per cylinder cross-section (``>= 3``).
    axial_samples : int, optional
        Axial discretization along each cylinder centerline (``>= 2``).
    elev : float, optional
        Camera elevation angle in degrees.
    azim : float, optional
        Camera azimuth angle in degrees.
    title : str, optional
        Plot title.
    show_colorbar : bool, optional
        Display colorbar for scalar coloring modes (``"deflection"``, ``"misalignment"``).
    alpha : float, optional
        Opacity of primary cylinder surfaces in ``[0, 1]``.

    Returns
    -------
    Tuple[Figure, Axes3D]
        Matplotlib figure and 3D axes.
    """
    if color_by not in _VALID_CYLINDER_COLOR_BY:
        raise ValueError(
            f"color_by must be one of {_VALID_CYLINDER_COLOR_BY}, got {color_by!r}."
        )
    if isinstance(ring_points, bool) or ring_points < 3:
        raise ValueError(f"ring_points must be an integer >= 3, got {ring_points!r}.")
    if isinstance(axial_samples, bool) or axial_samples < 2:
        raise ValueError(f"axial_samples must be an integer >= 2, got {axial_samples!r}.")
    alpha_val = float(alpha)
    if not math.isfinite(alpha_val) or not (0.0 <= alpha_val <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {alpha!r}.")

    fig, ax = _prepare_axes_3d(fig, ax)
    cyl_list = list(cylinders)
    cmap_obj = plt.get_cmap(cmap)

    primary_tris_list: List[np.ndarray] = []
    primary_defs_list: List[np.ndarray] = []
    primary_cyl_idx_list: List[np.ndarray] = []

    ghost_tris_list: List[np.ndarray] = []
    ghost_rgba_list: List[np.ndarray] = []
    centerline_segs: List[np.ndarray] = []

    misalignments = [c.effective_misalignment_angle() for c in cyl_list]

    # Precompute periodic shifts and meshes.
    z_eps = 1e-12 * float(domain.dims[2])
    for idx_i, cyl in enumerate(cyl_list):
        aabb_min, aabb_max = cyl.get_aabb()
        rel_shifts = domain.get_relevant_periodic_shifts(
            aabb_min,
            aabb_max,
            margin=0.05 * cyl.radius,
            include_zero=False,
            max_image=None if cyl.continuous else 1,
        )
        if cyl.continuous:
            rel_shifts = [sh for sh in rel_shifts if abs(float(sh[2])) <= z_eps]

        # Primary cylinder mesh.
        tri_v, tri_d = _build_cylinder_tube_mesh(
            cyl, axial_samples=axial_samples, ring_points=ring_points, shift=None, domain=domain
        )
        if clip_to_domain:
            mask = _filter_tris_in_domain(tri_v, domain)
            tri_v = tri_v[mask]
            tri_d = tri_d[mask]
            # Also include the clipped interior portion of periodic images entering the box.
            for sh in rel_shifts:
                g_v, g_d = _build_cylinder_tube_mesh(
                    cyl, axial_samples=axial_samples, ring_points=ring_points, shift=sh, domain=domain
                )
                g_mask = _filter_tris_in_domain(g_v, domain)
                if np.any(g_mask):
                    tri_v = np.concatenate((tri_v, g_v[g_mask]), axis=0)
                    tri_d = np.concatenate((tri_d, g_d[g_mask]), axis=0)

        if tri_v.shape[0] > 0:
            primary_tris_list.append(tri_v)
            primary_defs_list.append(tri_d)
            primary_cyl_idx_list.append(np.full(tri_v.shape[0], idx_i, dtype=np.int64))

        # Translucent periodic ghost images when not clipping.
        if show_periodic_ghosts and not clip_to_domain and rel_shifts:
            ghost_col = np.array(mcolors.to_rgba("#64748b", alpha=0.22), dtype=np.float64)
            for sh in rel_shifts:
                g_v, _ = _build_cylinder_tube_mesh(
                    cyl,
                    axial_samples=max(8, axial_samples // 2),
                    ring_points=max(8, ring_points // 2),
                    shift=sh,
                    domain=domain,
                )
                ghost_tris_list.append(g_v)
                ghost_rgba_list.append(np.broadcast_to(ghost_col, (g_v.shape[0], 4)).copy())

        if show_centerlines:
            s_vals = np.linspace(0.0, cyl.length, max(axial_samples, 20), dtype=np.float64)
            cl_pts = cyl.get_centerline_points(s_vals)
            if clip_to_domain:
                in_box = domain.is_inside(cl_pts, tol=1e-9 * float(np.max(domain.dims)))
                for k in range(len(cl_pts) - 1):
                    if in_box[k] and in_box[k + 1]:
                        centerline_segs.append(cl_pts[k : k + 2])
            else:
                for k in range(len(cl_pts) - 1):
                    centerline_segs.append(cl_pts[k : k + 2])

    # Determine bounding box for framing.
    bbox_min = domain.origin.copy()
    bbox_max = domain.max_corner.copy()
    if not clip_to_domain and primary_tris_list:
        all_primary = np.concatenate(primary_tris_list, axis=0)
        pts_flat = all_primary.reshape(-1, 3)
        # Expand slightly to avoid clipping protruding cylinder ends, while keeping domain dominant.
        ext_min = np.min(pts_flat, axis=0)
        ext_max = np.max(pts_flat, axis=0)
        max_expand = 0.25 * domain.dims
        bbox_min = np.minimum(bbox_min, np.maximum(ext_min, domain.origin - max_expand))
        bbox_max = np.maximum(bbox_max, np.minimum(ext_max, domain.max_corner + max_expand))

    # Build merged depth-sorted Lambertian-shaded Poly3DCollection (primary + periodic ghosts).
    cbar_norm = None
    cbar_label = ""
    all_tris_chunks: List[np.ndarray] = []
    all_fc_chunks: List[np.ndarray] = []

    if primary_tris_list:
        merged_tris = np.concatenate(primary_tris_list, axis=0)
        merged_defs = np.concatenate(primary_defs_list, axis=0)
        merged_cidx = np.concatenate(primary_cyl_idx_list, axis=0)

        if color_by == "deflection":
            vmax = float(np.max(merged_defs)) if merged_defs.size > 0 else 0.0
            avg_r = float(np.mean([c.radius for c in cyl_list])) if cyl_list else 1.0
            if vmax <= 1e-12 * max(avg_r, 1e-30):
                vmax = max(avg_r * 0.1, 1e-30)
            cbar_norm = mcolors.Normalize(vmin=0.0, vmax=vmax)
            cbar_label = "Transverse Deflection"
            base_rgba = cmap_obj(cbar_norm(merged_defs))
        elif color_by == "misalignment":
            mis_arr = np.asarray(misalignments, dtype=np.float64)
            vmin = float(np.min(mis_arr)) if mis_arr.size > 0 else 0.0
            vmax = float(np.max(mis_arr)) if mis_arr.size > 0 else 1.0
            scale_ref = max(abs(vmin), abs(vmax), 1.0)
            if vmax - vmin <= 1e-12 * scale_ref:
                vmax = vmin + 1.0
            cbar_norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
            cbar_label = "Misalignment Angle (deg)"
            per_tri_mis = mis_arr[merged_cidx]
            base_rgba = cmap_obj(cbar_norm(per_tri_mis))
        elif color_by == "index":
            palette_rgba = np.array(
                [mcolors.to_rgba(_INDEX_PALETTE[c.index % len(_INDEX_PALETTE)]) for c in cyl_list],
                dtype=np.float64,
            )
            base_rgba = palette_rgba[merged_cidx]
        else:  # "uniform"
            uniform_col = np.array(mcolors.to_rgba("#2563eb"), dtype=np.float64)
            base_rgba = np.broadcast_to(uniform_col, (merged_tris.shape[0], 4)).copy()

        base_rgba = np.asarray(base_rgba, dtype=np.float64)
        base_rgba[:, 3] = alpha_val
        shaded_rgba = _shade_triangles_lambertian(merged_tris, base_rgba, two_sided=False)
        all_tris_chunks.append(merged_tris)
        all_fc_chunks.append(shaded_rgba)

    if ghost_tris_list:
        merged_ghosts = np.concatenate(ghost_tris_list, axis=0)
        merged_ghost_rgba = np.concatenate(ghost_rgba_list, axis=0)
        shaded_ghosts = _shade_triangles_lambertian(
            merged_ghosts, merged_ghost_rgba, two_sided=False
        )
        all_tris_chunks.append(merged_ghosts)
        all_fc_chunks.append(shaded_ghosts)

    v_tris = np.empty((0, 3, 3), dtype=np.float64)
    v_fc = np.empty((0, 4), dtype=np.float64)
    v_ec = np.empty((0, 4), dtype=np.float64)
    if show_voids and voids:
        v_tris, v_fc, v_ec = _collect_void_overlay_triangles(
            voids,
            domain,
            show_periodic_ghosts=show_periodic_ghosts,
            clip_to_domain=clip_to_domain,
            void_color=void_color,
            void_alpha=void_alpha,
        )

    if all_tris_chunks or v_tris.shape[0] > 0:
        if v_tris.shape[0] > 0:
            cyl_ec_chunks = [
                np.zeros((chunk.shape[0], 4), dtype=np.float64)
                for chunk in all_tris_chunks
            ]
            all_tris_chunks.append(v_tris)
            all_fc_chunks.append(v_fc)
            cyl_ec_chunks.append(v_ec)
            poly = Poly3DCollection(
                np.concatenate(all_tris_chunks, axis=0),
                facecolors=np.concatenate(all_fc_chunks, axis=0),
                edgecolors=np.concatenate(cyl_ec_chunks, axis=0),
                linewidths=0.25,
                zsort="average",
            )
        else:
            poly = Poly3DCollection(
                np.concatenate(all_tris_chunks, axis=0),
                facecolors=np.concatenate(all_fc_chunks, axis=0),
                edgecolors="none",
                linewidths=0.0,
                zsort="average",
            )
        ax.add_collection3d(poly)

    if show_centerlines and centerline_segs:
        cl_lc = Line3DCollection(
            centerline_segs,
            colors="#111827",
            linewidths=1.6,
            alpha=0.95,
        )
        ax.add_collection3d(cl_lc)

    if show_domain_box:
        _draw_domain_box_3d(ax, domain)

    _configure_axes_3d(
        ax,
        bbox_min,
        bbox_max,
        elev=elev,
        azim=azim,
        title=title,
    )

    if show_colorbar and cbar_norm is not None:
        _attach_colorbar(fig, ax, cmap_obj, cbar_norm, cbar_label)

    return fig, ax


def draw_nurbs_particles_3d(
    particles: Sequence[RigidNURBSParticle3D],
    domain: BoxDomain3D,
    *,
    fig: Optional[Any] = None,
    ax: Optional[Any] = None,
    show_periodic_ghosts: bool = True,
    show_domain_box: bool = True,
    color_by: str = "index",
    cmap: str = "turbo",
    num_u: int = 16,
    num_v: int = 24,
    elev: float = 24.0,
    azim: float = -52.0,
    title: Optional[str] = None,
    show_colorbar: bool = True,
    alpha: float = 1.0,
    voids: Optional[Sequence[RigidNURBSParticle3D]] = None,
    show_voids: bool = True,
    void_color: str = "#e11d48",
    void_alpha: float = 0.42,
) -> Tuple[Any, Any]:
    """Render 3D rigid closed irregular NURBS particles inside a ``BoxDomain3D``.

    Parameters
    ----------
    particles : Sequence[RigidNURBSParticle3D]
        Rigid NURBS particles to visualize. Empty sequences are handled cleanly.
    domain : BoxDomain3D
        3D RVE box domain.
    fig : Figure, optional
        Existing Matplotlib figure.
    ax : Axes3D, optional
        Existing 3D axes. Raises ``ValueError`` if not 3D.
    show_periodic_ghosts : bool, optional
        Draw translucent periodic ghost particles on periodic axes.
    show_domain_box : bool, optional
        Draw domain box wireframe colored by ``BoundaryType``.
    color_by : {"index", "sphericity", "volume", "uniform"}, optional
        Particle coloring mode.
    cmap : str, optional
        Matplotlib colormap name.
    num_u : int, optional
        Polar tessellation resolution (``>= 3``).
    num_v : int, optional
        Azimuthal tessellation resolution (``>= 3``).
    elev : float, optional
        Camera elevation angle in degrees.
    azim : float, optional
        Camera azimuth angle in degrees.
    title : str, optional
        Plot title.
    show_colorbar : bool, optional
        Display colorbar for continuous scalar modes (``"sphericity"``, ``"volume"``).
    alpha : float, optional
        Opacity of primary particle surfaces in ``[0, 1]``.

    Returns
    -------
    Tuple[Figure, Axes3D]
        Matplotlib figure and 3D axes.
    """
    if color_by not in _VALID_NURBS_COLOR_BY:
        raise ValueError(
            f"color_by must be one of {_VALID_NURBS_COLOR_BY}, got {color_by!r}."
        )
    if isinstance(num_u, bool) or num_u < 3:
        raise ValueError(f"num_u must be an integer >= 3, got {num_u!r}.")
    if isinstance(num_v, bool) or num_v < 3:
        raise ValueError(f"num_v must be an integer >= 3, got {num_v!r}.")
    alpha_val = float(alpha)
    if not math.isfinite(alpha_val) or not (0.0 <= alpha_val <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {alpha!r}.")

    fig, ax = _prepare_axes_3d(fig, ax)
    part_list = list(particles)
    cmap_obj = plt.get_cmap(cmap)

    primary_tris_list: List[np.ndarray] = []
    primary_pidx_list: List[np.ndarray] = []
    ghost_tris_list: List[np.ndarray] = []
    ghost_rgba_list: List[np.ndarray] = []

    metrics_list = [p.shape.compute_shape_metrics() for p in part_list]

    for idx_i, (p, metrics) in enumerate(zip(part_list, metrics_list)):
        local_verts, tris, _ = p.shape.tessellate(num_u=num_u, num_v=num_v)
        world_verts = p.transform_points(local_verts)
        tri_verts = world_verts[tris]  # (T, 3, 3)

        primary_tris_list.append(tri_verts)
        primary_pidx_list.append(np.full(tri_verts.shape[0], idx_i, dtype=np.int64))

        if show_periodic_ghosts:
            aabb_min, aabb_max = p.get_world_aabb()
            rel_shifts = domain.get_relevant_periodic_shifts(
                aabb_min, aabb_max, margin=0.05 * metrics.equivalent_radius, include_zero=False
            )
            if rel_shifts:
                g_u = max(8, num_u // 2)
                g_v = max(12, num_v // 2)
                g_local, g_tris, _ = p.shape.tessellate(num_u=g_u, num_v=g_v)
                g_col = np.array(mcolors.to_rgba("#64748b", alpha=0.20), dtype=np.float64)
                for sh in rel_shifts:
                    g_world = p.transform_points(g_local, shift=sh)
                    g_tv = g_world[g_tris]
                    ghost_tris_list.append(g_tv)
                    ghost_rgba_list.append(np.broadcast_to(g_col, (g_tv.shape[0], 4)).copy())

    bbox_min = domain.origin.copy()
    bbox_max = domain.max_corner.copy()
    if primary_tris_list:
        all_primary = np.concatenate(primary_tris_list, axis=0)
        pts_flat = all_primary.reshape(-1, 3)
        ext_min = np.min(pts_flat, axis=0)
        ext_max = np.max(pts_flat, axis=0)
        max_expand = 0.25 * domain.dims
        bbox_min = np.minimum(bbox_min, np.maximum(ext_min, domain.origin - max_expand))
        bbox_max = np.maximum(bbox_max, np.minimum(ext_max, domain.max_corner + max_expand))

    cbar_norm = None
    cbar_label = ""
    all_tris_chunks: List[np.ndarray] = []
    all_fc_chunks: List[np.ndarray] = []
    all_ec_chunks: List[np.ndarray] = []

    if primary_tris_list:
        merged_tris = np.concatenate(primary_tris_list, axis=0)
        merged_pidx = np.concatenate(primary_pidx_list, axis=0)

        if color_by == "index":
            n_p = len(part_list)
            if n_p <= len(_INDEX_PALETTE):
                p_colors = np.array(
                    [mcolors.to_rgba(_INDEX_PALETTE[p.index % len(_INDEX_PALETTE)]) for p in part_list],
                    dtype=np.float64,
                )
            else:
                # Sample cmap avoiding extreme dark/bright ends.
                p_colors = np.asarray(
                    cmap_obj(np.linspace(0.08, 0.92, n_p)), dtype=np.float64
                )
            base_rgba = p_colors[merged_pidx]
        elif color_by == "sphericity":
            vals = np.array([m.sphericity for m in metrics_list], dtype=np.float64)
            vmin = float(np.min(vals))
            vmax = float(np.max(vals))
            scale_ref = max(abs(vmin), abs(vmax), 1.0)
            if vmax - vmin <= 1e-12 * scale_ref:
                vmin = max(0.0, vmin - 0.05)
                vmax = min(1.0, vmax + 0.05)
            cbar_norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
            cbar_label = "Sphericity"
            base_rgba = cmap_obj(cbar_norm(vals[merged_pidx]))
        elif color_by == "volume":
            vals = np.array([m.volume for m in metrics_list], dtype=np.float64)
            vmin = float(np.min(vals))
            vmax = float(np.max(vals))
            scale_ref = max(abs(vmin), abs(vmax))
            if vmax - vmin <= 1e-12 * max(scale_ref, 1e-30):
                vmax = vmin + max(scale_ref * 0.1, 1e-30)
            cbar_norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
            cbar_label = "Particle Volume"
            base_rgba = cmap_obj(cbar_norm(vals[merged_pidx]))
        else:  # "uniform"
            u_col = np.array(mcolors.to_rgba("#0ea5e9"), dtype=np.float64)
            base_rgba = np.broadcast_to(u_col, (merged_tris.shape[0], 4)).copy()

        base_rgba = np.asarray(base_rgba, dtype=np.float64)
        base_rgba[:, 3] = alpha_val
        shaded_rgba = _shade_triangles_lambertian(merged_tris, base_rgba, two_sided=False)

        # Subtle darkened facet edges accentuate irregular curvature & lumps cleanly.
        edge_rgba = shaded_rgba.copy()
        edge_rgba[:, :3] *= 0.65
        edge_rgba[:, 3] = min(0.28, 0.35 * alpha_val)

        all_tris_chunks.append(merged_tris)
        all_fc_chunks.append(shaded_rgba)
        all_ec_chunks.append(edge_rgba)

    if ghost_tris_list:
        merged_ghosts = np.concatenate(ghost_tris_list, axis=0)
        merged_ghost_rgba = np.concatenate(ghost_rgba_list, axis=0)
        shaded_ghosts = _shade_triangles_lambertian(
            merged_ghosts, merged_ghost_rgba, two_sided=False
        )
        ghost_edges = np.zeros((merged_ghosts.shape[0], 4), dtype=np.float64)
        all_tris_chunks.append(merged_ghosts)
        all_fc_chunks.append(shaded_ghosts)
        all_ec_chunks.append(ghost_edges)

    if show_voids and voids:
        v_tris, v_fc, v_ec = _collect_void_overlay_triangles(
            voids,
            domain,
            show_periodic_ghosts=show_periodic_ghosts,
            clip_to_domain=False,
            void_color=void_color,
            void_alpha=void_alpha,
            num_u=max(10, num_u),
            num_v=max(16, num_v),
        )
        if v_tris.shape[0] > 0:
            all_tris_chunks.append(v_tris)
            all_fc_chunks.append(v_fc)
            all_ec_chunks.append(v_ec)

    if all_tris_chunks:
        poly = Poly3DCollection(
            np.concatenate(all_tris_chunks, axis=0),
            facecolors=np.concatenate(all_fc_chunks, axis=0),
            edgecolors=np.concatenate(all_ec_chunks, axis=0),
            linewidths=0.22,
            zsort="average",
        )
        ax.add_collection3d(poly)

    if show_domain_box:
        _draw_domain_box_3d(ax, domain)

    _configure_axes_3d(
        ax,
        bbox_min,
        bbox_max,
        elev=elev,
        azim=azim,
        title=title,
    )

    if show_colorbar and cbar_norm is not None:
        _attach_colorbar(fig, ax, cmap_obj, cbar_norm, cbar_label)

    return fig, ax


def _extract_oriented_boundary_faces(
    nodes: np.ndarray, tets: np.ndarray
) -> np.ndarray:
    """Extract exposed boundary triangles from a set of tetrahedra with strictly outward orientation.

    Each returned triangle ``(v0, v1, v2)`` is oriented so that its geometric normal
    ``(p1 - p0) x (p2 - p0)`` points strictly AWAY from the parent tetrahedron's
    opposite 4th vertex ``v_opp``.
    """
    if tets.shape[0] == 0:
        return np.empty((0, 3), dtype=np.int64)

    # 4 triangular faces per tet + their opposite 4th vertex.
    f0 = tets[:, [0, 1, 2]]
    o0 = tets[:, 3]
    f1 = tets[:, [0, 1, 3]]
    o1 = tets[:, 2]
    f2 = tets[:, [0, 2, 3]]
    o2 = tets[:, 1]
    f3 = tets[:, [1, 2, 3]]
    o3 = tets[:, 0]

    all_faces = np.vstack((f0, f1, f2, f3))  # (4*K, 3)
    all_opp = np.concatenate((o0, o1, o2, o3))  # (4*K,)

    # Sort vertex IDs within each face to identify shared interior faces canonically.
    sorted_faces = np.sort(all_faces, axis=1)

    # Vectorized lexicographic sort (overflow-proof for any node count).
    order = np.lexsort((sorted_faces[:, 2], sorted_faces[:, 1], sorted_faces[:, 0]))
    sf_ord = sorted_faces[order]

    # Identify run boundaries of identical sorted faces.
    n_f = sf_ord.shape[0]
    diff = np.any(sf_ord[1:] != sf_ord[:-1], axis=1)
    run_starts = np.concatenate(([0], np.flatnonzero(diff) + 1))
    run_ends = np.concatenate((run_starts[1:], [n_f]))
    run_counts = run_ends - run_starts

    # Boundary faces occur exactly once.
    boundary_run_starts = run_starts[run_counts == 1]
    if boundary_run_starts.size == 0:
        return np.empty((0, 3), dtype=np.int64)

    orig_idx = order[boundary_run_starts]
    b_faces = all_faces[orig_idx].copy()
    b_opp = all_opp[orig_idx]

    # Orient every boundary face outward away from b_opp:
    # require dot(cross(p1 - p0, p2 - p0), p_opp - p0) < 0.
    p0 = nodes[b_faces[:, 0]]
    p1 = nodes[b_faces[:, 1]]
    p2 = nodes[b_faces[:, 2]]
    p_opp = nodes[b_opp]

    normals = np.cross(p1 - p0, p2 - p0)
    dots = np.einsum("ij,ij->i", normals, p_opp - p0)
    flip_mask = dots > 0.0
    if np.any(flip_mask):
        b_faces[flip_mask, 1], b_faces[flip_mask, 2] = (
            b_faces[flip_mask, 2].copy(),
            b_faces[flip_mask, 1].copy(),
        )

    return b_faces


def _resolve_cut_fractions(
    cut_fraction: Union[float, Sequence[float]],
) -> Tuple[float, float, float]:
    """Validate and normalize ``cut_fraction`` to a 3-tuple in ``[0, 1]``."""
    if isinstance(cut_fraction, (int, float, np.floating, np.integer)) and not isinstance(
        cut_fraction, bool
    ):
        val = float(cut_fraction)
        if not math.isfinite(val) or not (0.0 <= val <= 1.0):
            raise ValueError(f"cut_fraction must be in [0, 1], got {cut_fraction!r}.")
        return (val, val, val)

    if isinstance(cut_fraction, Sequence) and not isinstance(cut_fraction, (str, bytes)):
        vals = [float(v) for v in cut_fraction]
        if len(vals) != 3 or not all(math.isfinite(v) and 0.0 <= v <= 1.0 for v in vals):
            raise ValueError(
                f"cut_fraction sequence must contain 3 finite values in [0, 1], got {cut_fraction!r}."
            )
        return (vals[0], vals[1], vals[2])

    raise ValueError(
        f"cut_fraction must be a float or 3-element sequence in [0, 1], got {cut_fraction!r}."
    )


def _apply_tet_cutaway(
    nodes: np.ndarray,
    tets: np.ndarray,
    bbox_min: np.ndarray,
    bbox_max: np.ndarray,
    cutaway: str,
    fracs: Tuple[float, float, float],
) -> np.ndarray:
    """Filter tetrahedra according to the requested cutaway mode."""
    if tets.shape[0] == 0 or cutaway == "none":
        return tets

    centroids = np.mean(nodes[tets], axis=1)  # (K, 3)
    spans = bbox_max - bbox_min
    cut_x = float(bbox_min[0] + fracs[0] * spans[0])
    cut_y = float(bbox_min[1] + fracs[1] * spans[1])
    cut_z = float(bbox_min[2] + fracs[2] * spans[2])

    if cutaway == "octant":
        # Remove front-right-top octant facing default camera (azim=-52, elev=24):
        # x > cut_x, y < cut_y, z > cut_z.
        remove_mask = (
            (centroids[:, 0] > cut_x)
            & (centroids[:, 1] < cut_y)
            & (centroids[:, 2] > cut_z)
        )
        return tets[~remove_mask]
    if cutaway == "plane_x":
        return tets[centroids[:, 0] <= cut_x]
    if cutaway == "plane_y":
        return tets[centroids[:, 1] <= cut_y]
    if cutaway == "plane_z":
        return tets[centroids[:, 2] <= cut_z]
    raise ValueError(f"Unsupported cutaway mode: {cutaway!r}.")


def draw_mesh_3d(
    mesh: Union[str, Path, Mesh3DPlotData],
    *,
    fig: Optional[Any] = None,
    ax: Optional[Any] = None,
    cutaway: str = "octant",
    cut_fraction: Union[float, Sequence[float]] = 0.52,
    clip_inclusions: bool = False,
    show_matrix: bool = True,
    show_inclusions: bool = True,
    show_wireframe: bool = True,
    matrix_color: str = "#cbd5e1",
    inclusion_color: str = "#2563eb",
    matrix_alpha: float = 1.0,
    inclusion_alpha: float = 1.0,
    edge_linewidth: float = 0.28,
    elev: float = 24.0,
    azim: float = -52.0,
    title: Optional[str] = None,
    inclusion_group_name: Optional[str] = None,
    highlight_void_cavities: bool = True,
    void_cavity_color: str = "#fda4af",
) -> Tuple[Any, Any]:
    """Render a conforming 3D tetrahedral volume mesh with cutaway inspection.

    Parameters
    ----------
    mesh : str, Path, or Mesh3DPlotData
        Path to a ``.msh`` file or pre-loaded ``Mesh3DPlotData``.
    fig : Figure, optional
        Existing Matplotlib figure.
    ax : Axes3D, optional
        Existing 3D axes. Raises ``ValueError`` if not 3D.
    cutaway : {"octant", "plane_x", "plane_y", "plane_z", "none"}, optional
        Cutaway slicing mode exposing internal matrix cross-sections and inclusions.
    cut_fraction : float or Sequence[float], optional
        Normalized cut position(s) in ``[0, 1]``.
    clip_inclusions : bool, optional
        If True, apply the cutaway slice to inclusion elements as well. If False,
        inclusions remain intact and protrude cleanly from the cutaway matrix.
    show_matrix : bool, optional
        Display matrix elements.
    show_inclusions : bool, optional
        Display inclusion elements.
    show_wireframe : bool, optional
        Overlay crisp triangle edges on exposed mesh surfaces.
    matrix_color : str, optional
        Base color for matrix elements.
    inclusion_color : str, optional
        Base color for inclusion elements.
    matrix_alpha : float, optional
        Opacity of matrix surfaces in ``[0, 1]``.
    inclusion_alpha : float, optional
        Opacity of inclusion surfaces in ``[0, 1]``.
    edge_linewidth : float, optional
        Linewidth for mesh wireframe edges.
    elev : float, optional
        Camera elevation angle in degrees.
    azim : float, optional
        Camera azimuth angle in degrees.
    title : str, optional
        Plot title.
    inclusion_group_name : str, optional
        Optional physical group name passed to ``load_3d_mesh_for_plotting`` if
        ``mesh`` is a file path.

    Returns
    -------
    Tuple[Figure, Axes3D]
        Matplotlib figure and 3D axes.
    """
    if cutaway not in _VALID_CUTAWAY_MODES:
        raise ValueError(
            f"cutaway must be one of {_VALID_CUTAWAY_MODES}, got {cutaway!r}."
        )
    fracs = _resolve_cut_fractions(cut_fraction)

    m_alpha = float(matrix_alpha)
    i_alpha = float(inclusion_alpha)
    if not math.isfinite(m_alpha) or not (0.0 <= m_alpha <= 1.0):
        raise ValueError(f"matrix_alpha must be in [0, 1], got {matrix_alpha!r}.")
    if not math.isfinite(i_alpha) or not (0.0 <= i_alpha <= 1.0):
        raise ValueError(f"inclusion_alpha must be in [0, 1], got {inclusion_alpha!r}.")
    lw = float(edge_linewidth)
    if not math.isfinite(lw) or lw < 0.0:
        raise ValueError(f"edge_linewidth must be finite and >= 0, got {edge_linewidth!r}.")

    mesh_data = (
        mesh
        if isinstance(mesh, Mesh3DPlotData)
        else load_3d_mesh_for_plotting(mesh, inclusion_group_name=inclusion_group_name)
    )

    fig, ax = _prepare_axes_3d(fig, ax)
    nodes = mesh_data.nodes

    mat_tris = np.empty((0, 3, 3), dtype=np.float64)
    inc_tris = np.empty((0, 3, 3), dtype=np.float64)

    mat_faces = np.empty((0, 3), dtype=np.int64)
    inc_faces = np.empty((0, 3), dtype=np.int64)

    if show_matrix and mesh_data.matrix_tets.shape[0] > 0:
        kept_mat = _apply_tet_cutaway(
            nodes,
            mesh_data.matrix_tets,
            mesh_data.bbox_min,
            mesh_data.bbox_max,
            cutaway,
            fracs,
        )
        mat_faces = _extract_oriented_boundary_faces(nodes, kept_mat)
        if mat_faces.shape[0] > 0:
            mat_tris = nodes[mat_faces]

    if show_inclusions and mesh_data.inclusion_tets.shape[0] > 0:
        kept_inc = (
            _apply_tet_cutaway(
                nodes,
                mesh_data.inclusion_tets,
                mesh_data.bbox_min,
                mesh_data.bbox_max,
                cutaway,
                fracs,
            )
            if clip_inclusions
            else mesh_data.inclusion_tets
        )
        inc_faces = _extract_oriented_boundary_faces(nodes, kept_inc)
        if inc_faces.shape[0] > 0:
            inc_tris = nodes[inc_faces]

    # Build shaded facecolors and crisp wireframe edgecolors.
    mat_base = np.array(mcolors.to_rgba(matrix_color, alpha=m_alpha), dtype=np.float64)
    inc_base = np.array(mcolors.to_rgba(inclusion_color, alpha=i_alpha), dtype=np.float64)
    mat_raw_fc = np.broadcast_to(mat_base, (mat_tris.shape[0], 4)).copy()
    inc_raw_fc = np.broadcast_to(inc_base, (inc_tris.shape[0], 4)).copy()

    if (
        highlight_void_cavities
        and mesh_data.void_cavity_faces is not None
        and mesh_data.void_cavity_faces.shape[0] > 0
    ):
        cav_sorted = np.ascontiguousarray(np.sort(mesh_data.void_cavity_faces, axis=1), dtype=np.int64)
        cav_view = cav_sorted.view(np.dtype((np.void, 3 * cav_sorted.dtype.itemsize))).ravel()
        cav_rgba = np.array(mcolors.to_rgba(void_cavity_color, alpha=m_alpha), dtype=np.float64)
        if mat_faces.shape[0] > 0:
            ms = np.ascontiguousarray(np.sort(mat_faces, axis=1), dtype=np.int64)
            mv = ms.view(np.dtype((np.void, 3 * ms.dtype.itemsize))).ravel()
            hit_m = np.isin(mv, cav_view)
            if np.any(hit_m):
                mat_raw_fc[hit_m] = cav_rgba

    mat_shaded = _shade_triangles_lambertian(
        mat_tris,
        mat_raw_fc,
        two_sided=False,
    )
    inc_shaded = _shade_triangles_lambertian(
        inc_tris,
        inc_raw_fc,
        two_sided=False,
    )

    if show_wireframe and lw > 0.0:
        mat_edge_col = np.array(
            mcolors.to_rgba("#334155", alpha=min(0.60, 0.65 * m_alpha)), dtype=np.float64
        )
        inc_edge_col = np.array(
            mcolors.to_rgba("#0f172a", alpha=min(0.55, 0.60 * i_alpha)), dtype=np.float64
        )
        mat_edges = np.broadcast_to(mat_edge_col, (mat_tris.shape[0], 4)).copy()
        inc_edges = np.broadcast_to(inc_edge_col, (inc_tris.shape[0], 4)).copy()
    else:
        mat_edges = np.zeros((mat_tris.shape[0], 4), dtype=np.float64)
        inc_edges = np.zeros((inc_tris.shape[0], 4), dtype=np.float64)

    # Always merge exposed matrix and inclusion triangles into a single depth-sorted
    # Poly3DCollection so cutaway cavities, protruding inclusions, and translucent
    # matrix layers sort accurately back-to-front without z-order pop-through.
    mesh_tris_chunks: List[np.ndarray] = []
    mesh_fc_chunks: List[np.ndarray] = []
    mesh_ec_chunks: List[np.ndarray] = []

    if mat_tris.shape[0] > 0:
        mesh_tris_chunks.append(mat_tris)
        mesh_fc_chunks.append(mat_shaded)
        mesh_ec_chunks.append(mat_edges)
    if inc_tris.shape[0] > 0:
        mesh_tris_chunks.append(inc_tris)
        mesh_fc_chunks.append(inc_shaded)
        mesh_ec_chunks.append(inc_edges)

    if mesh_tris_chunks:
        merged_tris = np.concatenate(mesh_tris_chunks, axis=0)
        merged_fc = np.concatenate(mesh_fc_chunks, axis=0)
        merged_ec = np.concatenate(mesh_ec_chunks, axis=0)
        poly = Poly3DCollection(
            merged_tris,
            facecolors=merged_fc,
            edgecolors=merged_ec if (show_wireframe and lw > 0.0) else "none",
            linewidths=lw if show_wireframe else 0.0,
            zsort="average",
        )
        ax.add_collection3d(poly)

    _configure_axes_3d(
        ax,
        mesh_data.bbox_min,
        mesh_data.bbox_max,
        elev=elev,
        azim=azim,
        title=title,
        pad_fraction=0.06,
    )

    return fig, ax


def save_cylinders_figure_3d(
    cylinders: Sequence[DeformableCylinder3D],
    domain: BoxDomain3D,
    output_path: Union[str, Path],
    *,
    figsize: Tuple[float, float] = (8.0, 6.5),
    dpi: int = 180,
    **kwargs: Any,
) -> Path:
    """Render and save a static 3D deformable-cylinder figure to ``output_path``."""
    _check_matplotlib()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=figsize, facecolor="white")
    try:
        draw_cylinders_3d(cylinders, domain, fig=fig, **kwargs)
        fig.savefig(str(out), dpi=int(dpi), bbox_inches="tight", facecolor="white")
    finally:
        plt.close(fig)
    return out


def save_nurbs_figure_3d(
    particles: Sequence[RigidNURBSParticle3D],
    domain: BoxDomain3D,
    output_path: Union[str, Path],
    *,
    figsize: Tuple[float, float] = (8.0, 6.5),
    dpi: int = 180,
    **kwargs: Any,
) -> Path:
    """Render and save a static 3D rigid-NURBS particle figure to ``output_path``."""
    _check_matplotlib()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=figsize, facecolor="white")
    try:
        draw_nurbs_particles_3d(particles, domain, fig=fig, **kwargs)
        fig.savefig(str(out), dpi=int(dpi), bbox_inches="tight", facecolor="white")
    finally:
        plt.close(fig)
    return out


def draw_voids_3d(
    voids: Sequence[RigidNURBSParticle3D],
    domain: BoxDomain3D,
    *,
    fig: Optional[Any] = None,
    ax: Optional[Any] = None,
    show_periodic_ghosts: bool = True,
    show_domain_box: bool = True,
    color_by: str = "index",
    cmap: str = "plasma",
    num_u: int = 16,
    num_v: int = 24,
    elev: float = 24.0,
    azim: float = -52.0,
    title: Optional[str] = None,
    show_colorbar: bool = True,
    alpha: float = 0.78,
) -> Tuple[Any, Any]:
    """Render 3D closed-NURBS void cavities inside a ``BoxDomain3D``."""
    return draw_nurbs_particles_3d(
        voids,
        domain,
        fig=fig,
        ax=ax,
        show_periodic_ghosts=show_periodic_ghosts,
        show_domain_box=show_domain_box,
        color_by=color_by,
        cmap=cmap,
        num_u=num_u,
        num_v=num_v,
        elev=elev,
        azim=azim,
        title=title,
        show_colorbar=show_colorbar,
        alpha=alpha,
    )


def save_voids_figure_3d(
    voids: Sequence[RigidNURBSParticle3D],
    domain: BoxDomain3D,
    output_path: Union[str, Path],
    *,
    figsize: Tuple[float, float] = (8.0, 6.5),
    dpi: int = 180,
    **kwargs: Any,
) -> Path:
    """Render and save a static 3D closed-NURBS void figure to ``output_path``."""
    _check_matplotlib()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=figsize, facecolor="white")
    try:
        draw_voids_3d(voids, domain, fig=fig, **kwargs)
        fig.savefig(str(out), dpi=int(dpi), bbox_inches="tight", facecolor="white")
    finally:
        plt.close(fig)
    return out


def save_mesh_figure_3d(
    mesh: Union[str, Path, Mesh3DPlotData],
    output_path: Union[str, Path],
    *,
    figsize: Tuple[float, float] = (8.0, 6.5),
    dpi: int = 180,
    **kwargs: Any,
) -> Path:
    """Render and save a static 3D conforming volume mesh figure to ``output_path``."""
    _check_matplotlib()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=figsize, facecolor="white")
    try:
        draw_mesh_3d(mesh, fig=fig, **kwargs)
        fig.savefig(str(out), dpi=int(dpi), bbox_inches="tight", facecolor="white")
    finally:
        plt.close(fig)
    return out
