"""Post-meshing topological node splitting and zero-thickness cohesive zone element insertion.

Implements an in-house connected-component topological node splitter operating on
2D (``tri3``/``quad4``) and 3D (``tet4``/``wedge6``) conforming Gmsh meshes:

- Splits bulk element connectivity along user-specified material-pair interfaces
  (e.g., ``Fibers-Matrix``, ``Fibers-Interphase``, ``Interphase-Matrix``) or
  embedded crack/delamination curves/surfaces while keeping crack-tip and
  crack-front nodes tied (single connected component ``m == 1``).
- Emits properly oriented zero-thickness cohesive zone elements (``quad4`` in 2D,
  ``wedge6`` plus recorded quad surface pairs in 3D) with exact bit-for-bit
  coincident opposite-face nodes.
- Updates exterior boundary and 0D anchor physical groups conformally and preserves
  1-to-1 periodic boundary node pairing (matching coordinates AND post-split
  material signatures).
- Exports valid ASCII Gmsh MSH v4.1 (cleanly reloadable via ``gmsh.open``) and
  legacy ASCII ``.vtk`` files, plus an independent :func:`verify_cohesive_mesh`
  verifier.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Optional, Set, Tuple

import numpy as np
from scipy.spatial import KDTree

try:
    import gmsh

    _gmsh_import_error: Optional[BaseException] = None
except (ImportError, OSError) as exc:  # pragma: no cover - environment dependent
    gmsh = None
    _gmsh_import_error = exc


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


@dataclass(frozen=True)
class CohesiveInsertionResult:
    """Summary returned after topological interface splitting / cohesive element insertion."""

    msh_path: str
    vtk_path: str
    dimension: int
    num_nodes_before: int
    num_nodes_after: int
    num_split_nodes: int
    num_cohesive_elements: int
    cohesive_element_type: str
    cohesive_groups: Tuple[str, ...]
    interface_element_counts: Dict[str, int]
    surface_pairs: Dict[str, Tuple[np.ndarray, np.ndarray]]
    periodic_node_pairs: Dict[str, List[Tuple[int, int]]]


@dataclass(frozen=True)
class CohesiveVerificationReport:
    """Independent verification report for a post-split / cohesive zone mesh."""

    passed: bool
    dimension: int
    num_cohesive_elements: int
    max_zero_thickness_error: float
    coupled_bulk_facet_count: int
    min_bulk_measure: float
    inverted_bulk_count: int
    periodicity_checked: bool
    periodicity_passed: bool
    periodic_max_discrepancies: Dict[str, float]
    periodic_unmatched_count: int


def _check_gmsh() -> None:
    if gmsh is None:
        detail = f" ({_gmsh_import_error})" if _gmsh_import_error is not None else ""
        raise ImportError(
            f"GMSH python library is not available{detail}."
        ) from _gmsh_import_error


def _canonical_alias_label(name: str) -> str:
    """Canonicalize singular/plural convenience names for default cohesive group naming."""
    clean = name.strip()
    if clean == "Fiber":
        return "Fibers"
    if clean == "Particle":
        return "Particles"
    return clean


def _resolve_group_name_set(req_name: str, available_bulk_groups: Set[str]) -> Set[str]:
    """Resolve a user interface group name (including singular/plural & multi-layer aliases)."""
    clean = req_name.strip()
    if clean == "Interphase":
        matches = {
            g for g in available_bulk_groups if g == "Interphase" or g.startswith("Interphase_")
        }
        return matches

    if clean in available_bulk_groups:
        return {clean}

    alias_map = {
        "Fiber": "Fibers",
        "Fibers": "Fiber",
        "Particle": "Particles",
        "Particles": "Particle",
    }
    alt = alias_map.get(clean)
    if alt is not None and alt in available_bulk_groups:
        return {alt}

    # Support multi-ply fiber groups when user requests "Fibers" or "Fiber"
    if clean in ("Fiber", "Fibers"):
        ply_fibs = {
            g
            for g in available_bulk_groups
            if g.startswith("Ply_") and g.endswith("_Fibers")
        }
        if ply_fibs:
            return ply_fibs

    return set()


def _resolve_cohesive_group_name(
    req_a: str,
    req_b: str,
    cohesive_group_names: Optional[Mapping[Tuple[str, str], str]],
) -> str:
    if cohesive_group_names is not None:
        for key in (
            (req_a, req_b),
            (req_b, req_a),
            (_canonical_alias_label(req_a), _canonical_alias_label(req_b)),
            (_canonical_alias_label(req_b), _canonical_alias_label(req_a)),
        ):
            if key in cohesive_group_names:
                return str(cohesive_group_names[key])
    ca = _canonical_alias_label(req_a)
    cb = _canonical_alias_label(req_b)
    return f"Cohesive_{ca}_{cb}"


def _group_rank(group_name: str) -> Tuple[int, str]:
    """Deterministic component sorting rank preferring Matrix as component 0."""
    if group_name == "Matrix":
        return (0, group_name)
    if group_name == "Interply":
        return (1, group_name)
    if group_name == "Interphase" or group_name.startswith("Interphase_"):
        return (2, group_name)
    if group_name == "Fibers" or (
        group_name.startswith("Ply_") and group_name.endswith("_Fibers")
    ):
        return (10, group_name)
    if group_name == "Particles":
        return (11, group_name)
    return (20, group_name)


def _element_facets(elem_type: int, nodes: Sequence[int]) -> List[Tuple[int, ...]]:
    """Return ordered local facet node tuples for a bulk element."""
    if elem_type == 2:  # tri3
        return [(nodes[0], nodes[1]), (nodes[1], nodes[2]), (nodes[2], nodes[0])]
    if elem_type == 3:  # quad4
        return [
            (nodes[0], nodes[1]),
            (nodes[1], nodes[2]),
            (nodes[2], nodes[3]),
            (nodes[3], nodes[0]),
        ]
    if elem_type == 4:  # tet4
        return [
            (nodes[0], nodes[1], nodes[2]),
            (nodes[0], nodes[1], nodes[3]),
            (nodes[0], nodes[2], nodes[3]),
            (nodes[1], nodes[2], nodes[3]),
        ]
    if elem_type == 6:  # wedge6 (2 triangular end caps + 3 lateral quad faces)
        return [
            (nodes[0], nodes[1], nodes[2]),
            (nodes[3], nodes[4], nodes[5]),
            (nodes[0], nodes[1], nodes[4], nodes[3]),
            (nodes[1], nodes[2], nodes[5], nodes[4]),
            (nodes[2], nodes[0], nodes[3], nodes[5]),
        ]
    if elem_type == 5:  # hex8
        return [
            (nodes[0], nodes[1], nodes[2], nodes[3]),
            (nodes[4], nodes[5], nodes[6], nodes[7]),
            (nodes[0], nodes[1], nodes[5], nodes[4]),
            (nodes[1], nodes[2], nodes[6], nodes[5]),
            (nodes[2], nodes[3], nodes[7], nodes[6]),
            (nodes[3], nodes[0], nodes[4], nodes[7]),
        ]
    raise ValueError(f"Unsupported bulk Gmsh element type: {elem_type}.")


def _signed_bulk_measure(elem_type: int, pts: np.ndarray) -> float:
    """Compute exact signed area (2D) or signed volume (3D) for a single bulk element."""
    if elem_type == 2:  # tri3 in XY
        return 0.5 * float(
            (pts[1, 0] - pts[0, 0]) * (pts[2, 1] - pts[0, 1])
            - (pts[1, 1] - pts[0, 1]) * (pts[2, 0] - pts[0, 0])
        )
    if elem_type == 3:  # quad4 in XY
        a1 = 0.5 * float(
            (pts[1, 0] - pts[0, 0]) * (pts[2, 1] - pts[0, 1])
            - (pts[1, 1] - pts[0, 1]) * (pts[2, 0] - pts[0, 0])
        )
        a2 = 0.5 * float(
            (pts[2, 0] - pts[0, 0]) * (pts[3, 1] - pts[0, 1])
            - (pts[2, 1] - pts[0, 1]) * (pts[3, 0] - pts[0, 0])
        )
        return a1 + a2
    if elem_type == 4:  # tet4
        e1 = pts[1] - pts[0]
        e2 = pts[2] - pts[0]
        e3 = pts[3] - pts[0]
        return float(np.dot(e1, np.cross(e2, e3))) / 6.0
    if elem_type == 6:  # wedge6 -> 3-tet exact decomposition
        def _tet(i0: int, i1: int, i2: int, i3: int) -> float:
            return float(
                np.dot(pts[i1] - pts[i0], np.cross(pts[i2] - pts[i0], pts[i3] - pts[i0]))
            ) / 6.0

        return _tet(0, 1, 2, 3) + _tet(1, 2, 3, 4) + _tet(2, 3, 4, 5)
    if elem_type == 5:  # hex8 -> 5-tet decomposition
        def _tet(i0: int, i1: int, i2: int, i3: int) -> float:
            return float(
                np.dot(pts[i1] - pts[i0], np.cross(pts[i2] - pts[i0], pts[i3] - pts[i0]))
            ) / 6.0

        return (
            _tet(0, 1, 2, 5)
            + _tet(0, 2, 3, 7)
            + _tet(0, 5, 7, 4)
            + _tet(2, 5, 6, 7)
            + _tet(0, 2, 7, 5)
        )
    return 0.0


@dataclass
class _LoadedMeshData:
    dimension: int
    node_coords: Dict[int, np.ndarray]
    bulk_elements: List[Tuple[int, int, str, List[int]]]  # (elem_tag, etype, group_name, nodes)
    existing_cohesive: List[Tuple[int, int, str, List[int]]]  # (elem_tag, etype, group_name, nodes)
    lower_elements: List[Tuple[int, int, int, FrozenSet[str], List[int]]]  # (dim, elem_tag, etype, pg_names, nodes)
    periodic_shifts_from_msh: Dict[str, np.ndarray]


def _is_zero_thickness_cohesive_block(
    dimension: int,
    elem_type: int,
    conn: np.ndarray,
    node_coords: Dict[int, np.ndarray],
    zero_thick_tol: float,
) -> bool:
    """Detect whether an element connectivity block consists solely of zero-thickness cohesive elements."""
    if conn.shape[0] == 0:
        return False
    if dimension == 2 and elem_type == 3 and conn.shape[1] == 4:
        for row in conn:
            d0 = float(np.linalg.norm(node_coords[int(row[0])] - node_coords[int(row[3])]))
            d1 = float(np.linalg.norm(node_coords[int(row[1])] - node_coords[int(row[2])]))
            if d0 > zero_thick_tol or d1 > zero_thick_tol:
                return False
        return True
    if dimension == 3 and elem_type == 6 and conn.shape[1] == 6:
        for row in conn:
            for k in range(3):
                dk = float(
                    np.linalg.norm(node_coords[int(row[k])] - node_coords[int(row[k + 3])])
                )
                if dk > zero_thick_tol:
                    return False
        return True
    return False


def _load_mesh_via_gmsh(
    msh_path: str,
    *,
    extra_cohesive_group_names: Optional[Set[str]] = None,
) -> _LoadedMeshData:
    """Load nodes, bulk/cohesive/lower elements, physical groups, and periodic shifts via Gmsh."""
    _check_gmsh()
    path = Path(msh_path)
    if not path.is_file():
        raise FileNotFoundError(f"Mesh file does not exist: {msh_path}")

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

        # 1. Nodes
        ntags, coords_flat, _ = gmsh.model.mesh.getNodes()
        coords_arr = np.asarray(coords_flat, dtype=np.float64).reshape(-1, 3)
        node_coords: Dict[int, np.ndarray] = {
            int(nt): coords_arr[i].copy() for i, nt in enumerate(ntags)
        }
        if coords_arr.shape[0] > 0:
            extent = max(
                float(np.linalg.norm(np.max(coords_arr, axis=0) - np.min(coords_arr, axis=0))),
                1e-12,
            )
        else:
            extent = 1.0
        zero_thick_tol = 1e-12 * extent

        # 2. Physical group -> entities map
        ent_phys: Dict[Tuple[int, int], Set[str]] = {}
        for dim, pg_tag in gmsh.model.getPhysicalGroups():
            name = gmsh.model.getPhysicalName(dim, pg_tag)
            for etag in gmsh.model.getEntitiesForPhysicalGroup(dim, pg_tag):
                ent_phys.setdefault((int(dim), int(etag)), set()).add(name)

        # 3. Determine highest mesh dimension present
        has_3d = False
        has_2d = False
        for _, etag in gmsh.model.getEntities(3):
            etypes, _, _ = gmsh.model.mesh.getElements(3, etag)
            if len(etypes) > 0:
                has_3d = True
                break
        if not has_3d:
            for _, etag in gmsh.model.getEntities(2):
                etypes, _, _ = gmsh.model.mesh.getElements(2, etag)
                if len(etypes) > 0:
                    has_2d = True
                    break

        if has_3d:
            dimension = 3
        elif has_2d:
            dimension = 2
        else:
            raise ValueError(f"Mesh file '{msh_path}' contains no 2D or 3D elements.")

        bulk_elements: List[Tuple[int, int, str, List[int]]] = []
        existing_cohesive: List[Tuple[int, int, str, List[int]]] = []
        lower_elements: List[Tuple[int, int, int, FrozenSet[str], List[int]]] = []
        explicit_coh = extra_cohesive_group_names or set()

        # 4. Extract highest-dimension elements
        for _, etag in gmsh.model.getEntities(dimension):
            ietag = int(etag)
            pg_names = sorted(ent_phys.get((dimension, ietag), set()))
            etypes, etags_list, enodes_list = gmsh.model.mesh.getElements(dimension, ietag)
            for etype, etags_arr, enodes_arr in zip(etypes, etags_list, enodes_list):
                iet = int(etype)
                if iet not in _GMSH_ELEM_INFO or len(etags_arr) == 0:
                    continue
                _, n_per_el, _ = _GMSH_ELEM_INFO[iet]
                conn = np.asarray(enodes_arr, dtype=np.int64).reshape(-1, n_per_el)
                cohesive_pgs = [
                    n for n in pg_names if n.startswith("Cohesive_") or n in explicit_coh
                ]
                bulk_pgs = [n for n in pg_names if n not in cohesive_pgs]
                is_cohesive = bool(cohesive_pgs and not bulk_pgs) or _is_zero_thickness_cohesive_block(
                    dimension, iet, conn, node_coords, zero_thick_tol
                )
                if is_cohesive:
                    cname = (
                        cohesive_pgs[0]
                        if cohesive_pgs
                        else (pg_names[0] if pg_names else "Cohesive")
                    )
                    for tag_val, row in zip(etags_arr, conn):
                        existing_cohesive.append(
                            (int(tag_val), iet, cname, [int(x) for x in row])
                        )
                else:
                    gname = bulk_pgs[0] if bulk_pgs else "Unassigned"
                    for tag_val, row in zip(etags_arr, conn):
                        bulk_elements.append(
                            (int(tag_val), iet, gname, [int(x) for x in row])
                        )

        # 5. Extract lower-dimension elements belonging to physical groups
        for d in range(dimension):
            for _, etag in gmsh.model.getEntities(d):
                ietag = int(etag)
                pg_names_set = ent_phys.get((d, ietag), set())
                if not pg_names_set:
                    continue
                pg_frozen = frozenset(pg_names_set)
                etypes, etags_list, enodes_list = gmsh.model.mesh.getElements(d, ietag)
                for etype, etags_arr, enodes_arr in zip(etypes, etags_list, enodes_list):
                    iet = int(etype)
                    if iet not in _GMSH_ELEM_INFO or len(etags_arr) == 0:
                        continue
                    _, n_per_el, _ = _GMSH_ELEM_INFO[iet]
                    conn = np.asarray(enodes_arr, dtype=np.int64).reshape(-1, n_per_el)
                    for tag_val, row in zip(etags_arr, conn):
                        lower_elements.append(
                            (d, int(tag_val), iet, pg_frozen, [int(x) for x in row])
                        )

        # 6. Extract unique periodic shift vectors from Gmsh $Periodic metadata
        all_coords_mat = (
            np.asarray(list(node_coords.values()), dtype=np.float64)
            if node_coords
            else np.zeros((1, 3), dtype=np.float64)
        )
        extent = max(
            float(np.linalg.norm(np.max(all_coords_mat, axis=0) - np.min(all_coords_mat, axis=0))),
            1e-12,
        )
        raw_shifts: List[np.ndarray] = []
        for _, etag in gmsh.model.getEntities(dimension - 1):
            try:
                master, _, _, aff = gmsh.model.mesh.getPeriodicNodes(dimension - 1, int(etag))
            except Exception:
                continue
            if int(master) == int(etag) or int(master) <= 0 or len(aff) != 16:
                continue
            vec = np.array([float(aff[3]), float(aff[7]), float(aff[11])], dtype=np.float64)
            if float(np.linalg.norm(vec)) <= 1e-12 * extent:
                continue
            # Canonicalize sign so first significant component is positive
            for comp in vec:
                if abs(float(comp)) > 1e-9 * extent:
                    if comp < 0.0:
                        vec = -vec
                    break
            if not any(float(np.linalg.norm(vec - prev)) <= 1e-5 * extent for prev in raw_shifts):
                raw_shifts.append(vec)

        periodic_shifts_from_msh: Dict[str, np.ndarray] = {}
        for idx, vec in enumerate(raw_shifts):
            # Give readable axis name when axis-aligned
            nz = [ax for ax in range(3) if abs(float(vec[ax])) > 1e-6 * extent]
            if len(nz) == 1:
                aname = ("x", "y", "z")[nz[0]]
                if aname not in periodic_shifts_from_msh:
                    periodic_shifts_from_msh[aname] = vec
                    continue
            periodic_shifts_from_msh[f"periodic_{idx}"] = vec

        return _LoadedMeshData(
            dimension=dimension,
            node_coords=node_coords,
            bulk_elements=bulk_elements,
            existing_cohesive=existing_cohesive,
            lower_elements=lower_elements,
            periodic_shifts_from_msh=periodic_shifts_from_msh,
        )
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


def _extract_periodic_shifts(
    *,
    periodic_shifts: Optional[Mapping[str, Any]],
    domain: Optional[Any],
    msh_shifts: Mapping[str, np.ndarray],
) -> Dict[str, np.ndarray]:
    """Resolve periodic translation vectors from explicit arg, domain object, or .msh metadata."""
    if periodic_shifts is not None:
        out: Dict[str, np.ndarray] = {}
        for k, v in periodic_shifts.items():
            arr = np.asarray(v, dtype=np.float64).ravel()
            if arr.size == 2:
                arr = np.array([arr[0], arr[1], 0.0], dtype=np.float64)
            elif arr.size != 3:
                raise ValueError(f"Periodic shift '{k}' must have length 2 or 3, got {arr.size}.")
            out[str(k)] = arr
        return out

    if domain is not None:
        from fiber_matrix.models.boundary import BoundaryType

        out = {}
        # BoxDomain3D
        if hasattr(domain, "dims") and hasattr(domain, "periodic_axes") and not hasattr(
            domain, "boundaries_2d"
        ):
            for ax, name in enumerate(("x", "y", "z")):
                if domain.periodic_axes[ax]:
                    vec = np.zeros(3, dtype=np.float64)
                    vec[ax] = float(domain.dims[ax])
                    out[name] = vec
            return out

        # PrismDomain3D
        if hasattr(domain, "boundaries_2d") and hasattr(domain, "thickness"):
            for b in domain.boundaries_2d:
                if b.type is BoundaryType.PERIODIC and b.pair is not None and b.index < b.pair.index:
                    pvec = b.get_periodic_vector()
                    if pvec is not None:
                        out[f"edge_{b.index}"] = np.array(
                            [float(pvec[0]), float(pvec[1]), 0.0], dtype=np.float64
                        )
            if getattr(domain, "periodic_z", False):
                out["z"] = np.array([0.0, 0.0, float(domain.thickness)], dtype=np.float64)
            return out

        # Sequence of 2D LinearBoundary objects
        if isinstance(domain, Sequence):
            for b in domain:
                if (
                    hasattr(b, "type")
                    and b.type is BoundaryType.PERIODIC
                    and getattr(b, "pair", None) is not None
                    and hasattr(b, "index")
                    and b.index < b.pair.index
                ):
                    mid_s = 0.5 * (np.asarray(b.points[0], dtype=np.float64) + np.asarray(b.points[1], dtype=np.float64))
                    mid_p = 0.5 * (np.asarray(b.pair.points[0], dtype=np.float64) + np.asarray(b.pair.points[1], dtype=np.float64))
                    diff = mid_s - mid_p
                    out[f"edge_{b.index}"] = np.array([float(diff[0]), float(diff[1]), 0.0], dtype=np.float64)
            return out

    return {k: v.copy() for k, v in msh_shifts.items()}


def _match_periodic_boundary_nodes(
    *,
    exterior_node_ids: Set[int],
    node_coords: Dict[int, np.ndarray],
    node_groups: Dict[int, FrozenSet[str]],
    node_bulk_centroids: Dict[int, List[np.ndarray]],
    shifts: Mapping[str, np.ndarray],
    extent: float,
    tol: Optional[float] = None,
    domain: Optional[Any] = None,
) -> Tuple[Dict[str, List[Tuple[int, int]]], Dict[str, float], int]:
    """Match opposite periodic boundary nodes 1-to-1 by coordinates + material signature.

    Returns ``(pairs_by_shift, max_discrepancies, unmatched_count)`` where each pair is
    ``(slave_node_id_on_F_plus, master_node_id_on_F_minus)`` satisfying
    ``x(slave) == x(master) + T``.
    """
    if not shifts or not exterior_node_ids:
        return {}, {}, 0

    match_tol = float(tol) if tol is not None else max(extent * 1e-5, 1e-12)
    face_tol = max(extent * 1e-5, 1e-12)
    ext_ids = np.array(sorted(exterior_node_ids), dtype=np.int64)
    ext_pts = np.array([node_coords[int(n)] for n in ext_ids], dtype=np.float64)
    ext_tree = KDTree(ext_pts)

    pairs_by_shift: Dict[str, List[Tuple[int, int]]] = {}
    max_discrepancies: Dict[str, float] = {}
    total_unmatched = 0

    def _tie_break_dir(nid: int, shift_unit: np.ndarray) -> np.ndarray:
        cents = node_bulk_centroids.get(nid)
        if not cents:
            return np.zeros(3, dtype=np.float64)
        mean_c = np.mean(np.asarray(cents, dtype=np.float64), axis=0)
        v = mean_c - node_coords[nid]
        # Project perpendicular to shift_unit so opposite faces have identical tangential sign
        v_perp = v - float(np.dot(v, shift_unit)) * shift_unit
        nrm = float(np.linalg.norm(v_perp))
        if nrm > 1e-15 * extent:
            return v_perp / nrm
        return np.zeros(3, dtype=np.float64)

    for shift_name, shift_vec in shifts.items():
        T = np.asarray(shift_vec, dtype=np.float64)
        t_norm = float(np.linalg.norm(T))
        if t_norm <= 1e-15 * extent:
            continue
        t_unit = T / t_norm

        # Determine candidate F- (master) and F+ (slave) boundary nodes
        f_minus_ids: List[int] = []
        f_plus_ids: List[int] = []

        used_domain_planes = False
        if domain is not None and hasattr(domain, "boundaries") and not isinstance(domain, Sequence):
            # BoxDomain3D or PrismDomain3D
            if hasattr(domain, "origin") and hasattr(domain, "max_corner") and not hasattr(domain, "boundaries_2d"):
                # BoxDomain3D: match axis-aligned shift to exact opposite box faces
                for ax in range(3):
                    if abs(abs(float(T[ax])) - float(domain.dims[ax])) <= 1e-6 * extent and abs(t_norm - abs(float(T[ax]))) <= 1e-6 * extent:
                        lo_c = float(domain.origin[ax])
                        hi_c = float(domain.max_corner[ax])
                        if T[ax] > 0:
                            f_minus_ids = [int(n) for n, p in zip(ext_ids, ext_pts) if abs(float(p[ax]) - lo_c) <= face_tol]
                            f_plus_ids = [int(n) for n, p in zip(ext_ids, ext_pts) if abs(float(p[ax]) - hi_c) <= face_tol]
                        else:
                            f_minus_ids = [int(n) for n, p in zip(ext_ids, ext_pts) if abs(float(p[ax]) - hi_c) <= face_tol]
                            f_plus_ids = [int(n) for n, p in zip(ext_ids, ext_pts) if abs(float(p[ax]) - lo_c) <= face_tol]
                        used_domain_planes = True
                        break

        if not used_domain_planes:
            # General polygonal / hexagonal / prism domain:
            # F- = exterior nodes whose shifted point x + T lands on the exterior boundary
            # F+ = exterior nodes whose shifted point x - T lands on the exterior boundary
            d_fwd, _ = ext_tree.query(ext_pts + T[np.newaxis, :], k=1)
            d_bwd, _ = ext_tree.query(ext_pts - T[np.newaxis, :], k=1)
            f_minus_ids = [int(ext_ids[i]) for i in np.flatnonzero(d_fwd <= match_tol)]
            f_plus_ids = [int(ext_ids[i]) for i in np.flatnonzero(d_bwd <= match_tol)]

        if not f_minus_ids and not f_plus_ids:
            pairs_by_shift[shift_name] = []
            max_discrepancies[shift_name] = 0.0
            continue

        if not f_minus_ids or not f_plus_ids:
            pairs_by_shift[shift_name] = []
            max_discrepancies[shift_name] = math.inf
            total_unmatched += max(len(f_minus_ids), len(f_plus_ids))
            continue

        plus_pts = np.array([node_coords[n] for n in f_plus_ids], dtype=np.float64)
        plus_tree = KDTree(plus_pts)
        used_plus: Set[int] = set()
        shift_pairs: List[Tuple[int, int]] = []
        shift_max_d = 0.0
        shift_unmatched = 0

        # Group queries by spatial proximity (allows multiple split copies at same coordinate)
        for m_id in f_minus_ids:
            target = node_coords[m_id] + T
            m_sig = node_groups.get(m_id, frozenset())
            cand_indices = plus_tree.query_ball_point(target, r=match_tol)
            avail = [idx for idx in cand_indices if idx not in used_plus]
            if not avail:
                shift_unmatched += 1
                continue

            # Prefer exact material-signature match
            sig_matches = [idx for idx in avail if node_groups.get(f_plus_ids[idx], frozenset()) == m_sig]
            if not sig_matches:
                shift_unmatched += 1
                continue

            if len(sig_matches) == 1:
                best_idx = sig_matches[0]
            else:
                # Break tie among coincident same-material copies via perpendicular bulk direction
                m_dir = _tie_break_dir(m_id, t_unit)
                best_idx = max(
                    sig_matches,
                    key=lambda idx: (
                        float(np.dot(m_dir, _tie_break_dir(f_plus_ids[idx], t_unit))),
                        -float(np.linalg.norm(plus_pts[idx] - target)),
                    ),
                )

            dist = float(np.linalg.norm(plus_pts[best_idx] - target))
            if dist > shift_max_d:
                shift_max_d = dist
            used_plus.add(best_idx)
            shift_pairs.append((f_plus_ids[best_idx], m_id))

        shift_unmatched += len(f_plus_ids) - len(used_plus)
        total_unmatched += shift_unmatched
        pairs_by_shift[shift_name] = shift_pairs
        max_discrepancies[shift_name] = math.inf if shift_unmatched > 0 and not shift_pairs else shift_max_d

    return pairs_by_shift, max_discrepancies, total_unmatched


def _write_msh_v41(
    msh_path: Path,
    *,
    dimension: int,
    node_coords: Dict[int, np.ndarray],
    bulk_elements: List[Tuple[int, int, str, List[int]]],
    cohesive_elements: List[Tuple[int, int, str, List[int]]],
    lower_elements: List[Tuple[int, int, int, FrozenSet[str], List[int]]],
    periodic_shifts: Mapping[str, np.ndarray],
    periodic_node_pairs: Mapping[str, List[Tuple[int, int]]],
) -> None:
    """Write a valid ASCII Gmsh MSH v4.1 file with globally unique tags and physical groups."""
    parent = msh_path.parent
    if str(parent) not in ("", "."):
        parent.mkdir(parents=True, exist_ok=True)

    # 1. Assign unique physical group tags per (dim, name)
    phys_name_to_tag: Dict[Tuple[int, str], int] = {}
    phys_list: List[Tuple[int, int, str]] = []
    next_pg_tag = 1

    def _get_pg_tag(dim: int, name: str) -> int:
        nonlocal next_pg_tag
        key = (dim, name)
        tag = phys_name_to_tag.get(key)
        if tag is None:
            tag = next_pg_tag
            next_pg_tag += 1
            phys_name_to_tag[key] = tag
            phys_list.append((dim, tag, name))
        return tag

    # 2. Group elements into discrete entities per (dim, frozenset(phys_names))
    # Map: dim -> list of (ent_tag, phys_tags_sorted, elem_blocks_by_type)
    # where elem_blocks_by_type: Dict[etype, List[Tuple[elem_tag, nodes]]]
    entities_by_dim: Dict[int, List[Tuple[int, List[int], Dict[int, List[Tuple[int, List[int]]]]]]] = {
        0: [],
        1: [],
        2: [],
        3: [],
    }
    next_ent_tag: Dict[int, int] = {0: 1, 1: 1, 2: 1, 3: 1}

    # Lower-dim elements grouped by (dim, frozenset(pg_names))
    lower_buckets: Dict[Tuple[int, FrozenSet[str]], Dict[int, List[Tuple[int, List[int]]]]] = {}
    for d, etag, etype, pg_names, nodes in lower_elements:
        lower_buckets.setdefault((d, pg_names), {}).setdefault(etype, []).append((etag, nodes))

    for (d, pg_names), by_type in sorted(
        lower_buckets.items(), key=lambda item: (item[0][0], sorted(item[0][1]))
    ):
        ent_tag = next_ent_tag[d]
        next_ent_tag[d] += 1
        pg_tags = sorted(_get_pg_tag(d, nm) for nm in sorted(pg_names))
        entities_by_dim[d].append((ent_tag, pg_tags, by_type))

    # Highest-dim bulk elements grouped by group_name
    bulk_buckets: Dict[str, Dict[int, List[Tuple[int, List[int]]]]] = {}
    for etag, etype, gname, nodes in bulk_elements:
        bulk_buckets.setdefault(gname, {}).setdefault(etype, []).append((etag, nodes))

    for gname in sorted(bulk_buckets.keys()):
        ent_tag = next_ent_tag[dimension]
        next_ent_tag[dimension] += 1
        pg_tags = [_get_pg_tag(dimension, gname)] if gname != "Unassigned" else []
        entities_by_dim[dimension].append((ent_tag, pg_tags, bulk_buckets[gname]))

    # Cohesive elements grouped by group_name (each in its own discrete dim=dimension entity)
    coh_buckets: Dict[str, Dict[int, List[Tuple[int, List[int]]]]] = {}
    for etag, etype, gname, nodes in cohesive_elements:
        coh_buckets.setdefault(gname, {}).setdefault(etype, []).append((etag, nodes))

    for gname in sorted(coh_buckets.keys()):
        ent_tag = next_ent_tag[dimension]
        next_ent_tag[dimension] += 1
        pg_tags = [_get_pg_tag(dimension, gname)]
        entities_by_dim[dimension].append((ent_tag, pg_tags, coh_buckets[gname]))

    # Periodic discrete boundary entities (dim = dimension - 1, no physical group)
    periodic_links: List[Tuple[int, int, int, np.ndarray, List[Tuple[int, int]]]] = []
    per_dim = dimension - 1
    for shift_name, pairs in periodic_node_pairs.items():
        if not pairs or shift_name not in periodic_shifts:
            continue
        master_ent = next_ent_tag[per_dim]
        next_ent_tag[per_dim] += 1
        slave_ent = next_ent_tag[per_dim]
        next_ent_tag[per_dim] += 1
        entities_by_dim[per_dim].append((master_ent, [], {}))
        entities_by_dim[per_dim].append((slave_ent, [], {}))
        periodic_links.append(
            (per_dim, slave_ent, master_ent, periodic_shifts[shift_name], pairs)
        )

    # Global bounding box for entities without elements
    all_node_ids = sorted(node_coords.keys())
    all_pts = np.array([node_coords[n] for n in all_node_ids], dtype=np.float64)
    gmin = np.min(all_pts, axis=0)
    gmax = np.max(all_pts, axis=0)

    def _entity_bbox(by_type: Dict[int, List[Tuple[int, List[int]]]]) -> Tuple[np.ndarray, np.ndarray]:
        nids: Set[int] = set()
        for el_list in by_type.values():
            for _, nodes in el_list:
                nids.update(nodes)
        if not nids:
            return gmin, gmax
        pts = np.array([node_coords[n] for n in nids], dtype=np.float64)
        return np.min(pts, axis=0), np.max(pts, axis=0)

    # Re-assign globally unique sequential element tags (1..total_elements)
    elem_blocks: List[Tuple[int, int, int, List[Tuple[int, List[int]]]]] = []
    next_elem_tag = 1
    for d in (0, 1, 2, 3):
        for ent_tag, _, by_type in entities_by_dim[d]:
            for etype, el_list in sorted(by_type.items()):
                if not el_list:
                    continue
                tagged_list: List[Tuple[int, List[int]]] = []
                for _, nodes in el_list:
                    tagged_list.append((next_elem_tag, nodes))
                    next_elem_tag += 1
                elem_blocks.append((d, ent_tag, etype, tagged_list))

    total_elems = next_elem_tag - 1
    num_nodes = len(all_node_ids)
    min_node_tag = all_node_ids[0]
    max_node_tag = all_node_ids[-1]

    # Pick first highest-dim entity as owner for the single $Nodes block
    node_owner_ent = entities_by_dim[dimension][0][0]

    lines: List[str] = []
    lines.append("$MeshFormat")
    lines.append("4.1 0 8")
    lines.append("$EndMeshFormat")

    if phys_list:
        lines.append("$PhysicalNames")
        lines.append(str(len(phys_list)))
        for d, pg_tag, name in sorted(phys_list, key=lambda x: (x[0], x[1])):
            lines.append(f'{d} {pg_tag} "{name}"')
        lines.append("$EndPhysicalNames")

    lines.append("$Entities")
    lines.append(
        f"{len(entities_by_dim[0])} {len(entities_by_dim[1])} "
        f"{len(entities_by_dim[2])} {len(entities_by_dim[3])}"
    )
    for ent_tag, pg_tags, by_type in entities_by_dim[0]:
        bmin, _ = _entity_bbox(by_type)
        pg_part = f"{len(pg_tags)}" + (
            (" " + " ".join(str(t) for t in pg_tags)) if pg_tags else ""
        )
        lines.append(
            f"{ent_tag} {bmin[0]:.17g} {bmin[1]:.17g} {bmin[2]:.17g} {pg_part}"
        )
    for d in (1, 2, 3):
        for ent_tag, pg_tags, by_type in entities_by_dim[d]:
            bmin, bmax = _entity_bbox(by_type)
            pg_part = f"{len(pg_tags)}" + (
                (" " + " ".join(str(t) for t in pg_tags)) if pg_tags else ""
            )
            lines.append(
                f"{ent_tag} {bmin[0]:.17g} {bmin[1]:.17g} {bmin[2]:.17g} "
                f"{bmax[0]:.17g} {bmax[1]:.17g} {bmax[2]:.17g} {pg_part} 0"
            )
    lines.append("$EndEntities")

    lines.append("$Nodes")
    lines.append(f"1 {num_nodes} {min_node_tag} {max_node_tag}")
    lines.append(f"{dimension} {node_owner_ent} 0 {num_nodes}")
    for nid in all_node_ids:
        lines.append(str(nid))
    for nid in all_node_ids:
        c = node_coords[nid]
        lines.append(f"{c[0]:.17g} {c[1]:.17g} {c[2]:.17g}")
    lines.append("$EndNodes")

    lines.append("$Elements")
    lines.append(f"{len(elem_blocks)} {total_elems} 1 {max(total_elems, 1)}")
    for d, ent_tag, etype, tagged_list in elem_blocks:
        lines.append(f"{d} {ent_tag} {etype} {len(tagged_list)}")
        for etag, nodes in tagged_list:
            lines.append(f"{etag} " + " ".join(str(n) for n in nodes))
    lines.append("$EndElements")

    if periodic_links:
        lines.append("$Periodic")
        lines.append(str(len(periodic_links)))
        for pdim, slave_ent, master_ent, shift_vec, pairs in periodic_links:
            lines.append(f"{pdim} {slave_ent} {master_ent}")
            tx, ty, tz = float(shift_vec[0]), float(shift_vec[1]), float(shift_vec[2])
            lines.append(
                f"16 1 0 0 {tx:.17g} 0 1 0 {ty:.17g} 0 0 1 {tz:.17g} 0 0 0 1"
            )
            lines.append(str(len(pairs)))
            for s_node, m_node in pairs:
                lines.append(f"{s_node} {m_node}")
        lines.append("$EndPeriodic")

    msh_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_legacy_vtk(
    vtk_path: Path,
    *,
    node_coords: Dict[int, np.ndarray],
    bulk_elements: List[Tuple[int, int, str, List[int]]],
    cohesive_elements: List[Tuple[int, int, str, List[int]]],
) -> None:
    """Write a clean legacy ASCII VTK unstructured grid containing bulk & cohesive cells."""
    parent = vtk_path.parent
    if str(parent) not in ("", "."):
        parent.mkdir(parents=True, exist_ok=True)

    sorted_nids = sorted(node_coords.keys())
    nid_to_idx = {nid: idx for idx, nid in enumerate(sorted_nids)}

    all_cells: List[Tuple[int, int, List[int]]] = []
    group_id_map: Dict[str, int] = {}
    next_gid = 1

    for _, etype, gname, nodes in bulk_elements + cohesive_elements:
        if etype not in _GMSH_ELEM_INFO:
            continue
        gid = group_id_map.get(gname)
        if gid is None:
            gid = next_gid
            next_gid += 1
            group_id_map[gname] = gid
        vtk_type = _GMSH_ELEM_INFO[etype][2]
        all_cells.append((vtk_type, gid, [nid_to_idx[n] for n in nodes]))

    total_int_entries = sum(1 + len(c[2]) for c in all_cells)
    lines: List[str] = [
        "# vtk DataFile Version 2.0",
        "FiberMatrixSVE Cohesive Mesh",
        "ASCII",
        "DATASET UNSTRUCTURED_GRID",
        f"POINTS {len(sorted_nids)} double",
    ]
    for nid in sorted_nids:
        c = node_coords[nid]
        lines.append(f"{c[0]:.17g} {c[1]:.17g} {c[2]:.17g}")
    lines.append(f"CELLS {len(all_cells)} {total_int_entries}")
    for _, _, conn in all_cells:
        lines.append(f"{len(conn)} " + " ".join(str(i) for i in conn))
    lines.append(f"CELL_TYPES {len(all_cells)}")
    for vtk_type, _, _ in all_cells:
        lines.append(str(vtk_type))
    lines.append(f"CELL_DATA {len(all_cells)}")
    lines.append("SCALARS physical_group int 1")
    lines.append("LOOKUP_TABLE default")
    for _, gid, _ in all_cells:
        lines.append(str(gid))

    vtk_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@dataclass
class _SplitFacetRecord:
    facet_key: Tuple[int, ...]
    elem_a: int
    elem_b: int
    group_a: str
    group_b: str
    ordered_pre_nodes_a: Tuple[int, ...]
    cohesive_group_name: Optional[str]
    emit_cohesive: bool
    side_a_group: Optional[str] = None
    side_b_group: Optional[str] = None


def split_mesh_interfaces(
    msh_path: str,
    interfaces: Sequence[Tuple[str, str]] = (),
    *,
    output_msh_path: Optional[str] = None,
    output_vtk_path: Optional[str] = None,
    cohesive_group_names: Optional[Mapping[Tuple[str, str], str]] = None,
    spatial_filter: Optional[Callable[[np.ndarray, str, str], bool]] = None,
    emit_cohesive_elements: bool = False,
    cohesive_filter: Optional[Callable[[np.ndarray, str, str], bool]] = None,
    split_side_group_names: Optional[Mapping[Tuple[str, str], Tuple[str, str]]] = None,
    embedded_crack_groups: Optional[Sequence[str]] = None,
    embedded_side_group_names: Optional[Mapping[str, Tuple[str, str]]] = None,
    embedded_reference_normals: Optional[Mapping[str, Sequence[float]]] = None,
    embedded_cohesive_group_names: Optional[Mapping[str, str]] = None,
    periodic_shifts: Optional[Mapping[str, Any]] = None,
    domain: Optional[Any] = None,
    periodicity_tol: Optional[float] = None,
) -> CohesiveInsertionResult:
    """Split mesh connectivity across target material interfaces or embedded crack entities.

    Parameters
    ----------
    msh_path : str
        Path to input conforming Gmsh ``.msh`` file.
    interfaces : Sequence[Tuple[str, str]], optional
        Sequence of material physical-group pairs ``(group_a, group_b)`` to split
        (supports singular/plural aliases and multi-layer ``"Interphase"`` expansion).
    output_msh_path : Optional[str], optional
        Destination ``.msh`` path. Defaults to overwriting ``msh_path``.
    output_vtk_path : Optional[str], optional
        Destination ``.vtk`` path. Defaults to ``output_msh_path`` with ``.vtk`` suffix.
    cohesive_group_names : Optional[Mapping[Tuple[str, str], str]], optional
        Custom physical group name mapping for emitted cohesive elements.
    spatial_filter : Optional[Callable[[np.ndarray, str, str], bool]], optional
        Predicate ``(facet_centroid_3d, group_a, group_b) -> bool`` selecting which
        interface facets to split.
    emit_cohesive_elements : bool, optional
        If ``True``, emit zero-thickness ``quad4`` (2D) or ``wedge6`` (3D) cohesive
        elements across split facets (optionally gated per facet by ``cohesive_filter``).
    cohesive_filter : Optional[Callable[[np.ndarray, str, str], bool]], optional
        Optional predicate ``(facet_centroid_3d, group_a, group_b) -> bool`` deciding,
        among split facets, which emit cohesive elements vs remain unconnected crack faces.
    split_side_group_names : Optional[Mapping[Tuple[str, str], Tuple[str, str]]], optional
        Optional ``(side_a_name, side_b_name)`` lower-dim physical group names for split
        crack faces (useful for debond arcs and zero-thickness delaminations).
    embedded_crack_groups : Optional[Sequence[str]], optional
        Names of lower-dim physical groups (1D curves in 2D, 2D surfaces in 3D) embedded
        inside a single bulk material to split as internal cracks/delaminations.
    embedded_side_group_names : Optional[Mapping[str, Tuple[str, str]]], optional
        Optional ``(pos_side_name, neg_side_name)`` names for split embedded crack faces.
    embedded_reference_normals : Optional[Mapping[str, Sequence[float]]], optional
        Optional reference normal vector per embedded crack group orienting side A -> B.
    embedded_cohesive_group_names : Optional[Mapping[str, str]], optional
        Optional cohesive group name per embedded crack group when emitting cohesive elements.
    periodic_shifts : Optional[Mapping[str, Any]], optional
        Explicit periodic translation vectors.
    domain : Optional[Any], optional
        Domain object (``BoxDomain3D``, ``PrismDomain3D``, or 2D ``LinearBoundary`` list)
        used to derive periodic shifts and boundary faces.
    periodicity_tol : Optional[float], optional
        Optional distance tolerance for periodic node pairing.

    Returns
    -------
    CohesiveInsertionResult
    """
    extra_coh: Set[str] = set()
    if cohesive_group_names is not None:
        extra_coh.update(str(v) for v in cohesive_group_names.values())
    if embedded_cohesive_group_names is not None:
        extra_coh.update(str(v) for v in embedded_cohesive_group_names.values())
    loaded = _load_mesh_via_gmsh(msh_path, extra_cohesive_group_names=extra_coh or None)
    dimension = loaded.dimension
    node_coords: Dict[int, np.ndarray] = {k: v.copy() for k, v in loaded.node_coords.items()}
    num_nodes_before = len(node_coords)

    bulk_elems = [
        (etag, etype, gname, list(nodes))
        for etag, etype, gname, nodes in loaded.bulk_elements
    ]
    num_bulk = len(bulk_elems)
    if num_bulk == 0:
        raise ValueError(f"Mesh '{msh_path}' contains no bulk elements.")

    all_coords_mat = np.asarray(list(node_coords.values()), dtype=np.float64)
    extent = max(
        float(np.linalg.norm(np.max(all_coords_mat, axis=0) - np.min(all_coords_mat, axis=0))),
        1e-12,
    )

    available_bulk_groups = {gname for _, _, gname, _ in bulk_elems}
    elem_centroids = [
        np.mean(np.asarray([node_coords[n] for n in nodes], dtype=np.float64), axis=0)
        for _, _, _, nodes in bulk_elems
    ]

    # 1. Build pre-split facet adjacency across all bulk elements
    facet_to_elems: Dict[Tuple[int, ...], List[Tuple[int, Tuple[int, ...]]]] = {}
    for e_idx, (_, etype, _, nodes) in enumerate(bulk_elems):
        for ordered_f in _element_facets(etype, nodes):
            fkey = tuple(sorted(ordered_f))
            facet_to_elems.setdefault(fkey, []).append((e_idx, ordered_f))

    # Record pre-split exterior boundary facets (exactly 1 incident bulk element)
    pre_exterior_facets: List[Tuple[Tuple[int, ...], int]] = [
        (fkey, inc[0][0]) for fkey, inc in facet_to_elems.items() if len(inc) == 1
    ]

    # 2. Identify target split facets (material-pair mode + embedded-entity mode)
    split_records: Dict[Tuple[int, ...], _SplitFacetRecord] = {}

    resolved_specs: List[
        Tuple[Tuple[str, str], Set[str], Set[str], str, Optional[Tuple[str, str]]]
    ] = []
    for pair in interfaces:
        if len(pair) != 2:
            raise ValueError(f"Each interface must be a 2-tuple (group_a, group_b), got {pair!r}.")
        req_a, req_b = str(pair[0]), str(pair[1])
        set_a = _resolve_group_name_set(req_a, available_bulk_groups)
        set_b = _resolve_group_name_set(req_b, available_bulk_groups)
        coh_name = _resolve_cohesive_group_name(req_a, req_b, cohesive_group_names)
        side_names: Optional[Tuple[str, str]] = None
        if split_side_group_names is not None:
            for key in (
                (req_a, req_b),
                (_canonical_alias_label(req_a), _canonical_alias_label(req_b)),
            ):
                if key in split_side_group_names:
                    side_names = (
                        str(split_side_group_names[key][0]),
                        str(split_side_group_names[key][1]),
                    )
                    break
        resolved_specs.append(((req_a, req_b), set_a, set_b, coh_name, side_names))

    # Material-pair mode
    if resolved_specs:
        for fkey, inc in facet_to_elems.items():
            if len(inc) != 2:
                continue
            (e0, ord0), (e1, ord1) = inc[0], inc[1]
            g0 = bulk_elems[e0][2]
            g1 = bulk_elems[e1][2]
            if g0 == g1:
                continue

            for _, set_a, set_b, coh_name, side_names in resolved_specs:
                matched = False
                if g0 in set_a and g1 in set_b:
                    e_a, ord_a, g_a = e0, ord0, g0
                    e_b, g_b = e1, g1
                    matched = True
                elif g1 in set_a and g0 in set_b:
                    e_a, ord_a, g_a = e1, ord1, g1
                    e_b, g_b = e0, g0
                    matched = True
                if not matched:
                    continue

                f_centroid = np.mean(
                    np.asarray([node_coords[n] for n in ord_a], dtype=np.float64), axis=0
                )
                if spatial_filter is not None and not spatial_filter(f_centroid, g_a, g_b):
                    continue

                do_emit = bool(emit_cohesive_elements)
                if do_emit and cohesive_filter is not None:
                    do_emit = bool(cohesive_filter(f_centroid, g_a, g_b))

                split_records[fkey] = _SplitFacetRecord(
                    facet_key=fkey,
                    elem_a=e_a,
                    elem_b=e_b,
                    group_a=g_a,
                    group_b=g_b,
                    ordered_pre_nodes_a=ord_a,
                    cohesive_group_name=coh_name if do_emit else None,
                    emit_cohesive=do_emit,
                    side_a_group=side_names[0] if side_names is not None else None,
                    side_b_group=side_names[1] if side_names is not None else None,
                )
                break

    # Embedded-entity mode (internal cracks / delaminations inside a single bulk material)
    embedded_set = set(embedded_crack_groups) if embedded_crack_groups else set()
    if embedded_set:
        target_dim = dimension - 1
        for d, _, _, pg_names, nodes in loaded.lower_elements:
            if d != target_dim:
                continue
            hit_groups = sorted(pg_names & embedded_set)
            if not hit_groups:
                continue
            crack_grp = hit_groups[0]
            fkey = tuple(sorted(nodes))
            if fkey in split_records:
                continue
            inc = facet_to_elems.get(fkey)
            if inc is None or len(inc) != 2:
                continue
            (e0, ord0), (e1, ord1) = inc[0], inc[1]
            g0, g1 = bulk_elems[e0][2], bulk_elems[e1][2]
            f_centroid = np.mean(
                np.asarray([node_coords[n] for n in ord0], dtype=np.float64), axis=0
            )
            if spatial_filter is not None and not spatial_filter(f_centroid, g0, g1):
                continue

            # Orient side A -> side B consistently via reference normal
            ref_n: Optional[np.ndarray] = None
            if embedded_reference_normals is not None and crack_grp in embedded_reference_normals:
                ref_n = np.asarray(embedded_reference_normals[crack_grp], dtype=np.float64).ravel()
                if ref_n.size == 2:
                    ref_n = np.array([ref_n[0], ref_n[1], 0.0], dtype=np.float64)
            if ref_n is None:
                if dimension == 2 and len(ord0) == 2:
                    p0, p1 = node_coords[ord0[0]], node_coords[ord0[1]]
                    ref_n = np.array([p1[1] - p0[1], -(p1[0] - p0[0]), 0.0], dtype=np.float64)
                else:
                    ref_n = np.array([0.0, 0.0, 1.0], dtype=np.float64)

            delta_c = elem_centroids[e1] - elem_centroids[e0]
            if float(np.dot(delta_c, ref_n)) >= 0.0:
                e_a, ord_a, g_a = e0, ord0, g0
                e_b, g_b = e1, g1
            else:
                e_a, ord_a, g_a = e1, ord1, g1
                e_b, g_b = e0, g0

            do_emit = bool(emit_cohesive_elements)
            if do_emit and cohesive_filter is not None:
                do_emit = bool(cohesive_filter(f_centroid, g_a, g_b))

            coh_name: Optional[str] = None
            if do_emit:
                if (
                    embedded_cohesive_group_names is not None
                    and crack_grp in embedded_cohesive_group_names
                ):
                    coh_name = str(embedded_cohesive_group_names[crack_grp])
                else:
                    coh_name = f"Cohesive_{crack_grp}"

            side_a_nm: Optional[str] = None
            side_b_nm: Optional[str] = None
            if embedded_side_group_names is not None and crack_grp in embedded_side_group_names:
                side_a_nm, side_b_nm = embedded_side_group_names[crack_grp]

            split_records[fkey] = _SplitFacetRecord(
                facet_key=fkey,
                elem_a=e_a,
                elem_b=e_b,
                group_a=g_a,
                group_b=g_b,
                ordered_pre_nodes_a=ord_a,
                cohesive_group_name=coh_name,
                emit_cohesive=do_emit,
                side_a_group=side_a_nm,
                side_b_group=side_b_nm,
            )

    # 3. Connected-component topological node duplication
    candidate_nodes: Set[int] = set()
    for fkey in split_records:
        candidate_nodes.update(fkey)

    node_to_elems: Dict[int, List[int]] = {v: [] for v in candidate_nodes}
    for e_idx, (_, _, _, nodes) in enumerate(bulk_elems):
        for v in nodes:
            if v in node_to_elems:
                node_to_elems[v].append(e_idx)

    # Build per-node adjacency graph using non-split interior facets incident to each node
    node_adj: Dict[int, Dict[int, List[int]]] = {
        v: {e: [] for e in elems} for v, elems in node_to_elems.items()
    }
    for fkey, inc in facet_to_elems.items():
        if len(inc) != 2 or fkey in split_records:
            continue
        e0, e1 = inc[0][0], inc[1][0]
        for v in fkey:
            adj_v = node_adj.get(v)
            if adj_v is not None:
                adj_v[e0].append(e1)
                adj_v[e1].append(e0)

    next_node_tag = max(node_coords.keys()) + 1
    elem_node_map: Dict[Tuple[int, int], int] = {}
    node_primary_copy: Dict[int, int] = {}
    num_split_nodes = 0

    for v in sorted(candidate_nodes):
        elems_v = node_to_elems[v]
        adj_v = node_adj[v]
        visited: Set[int] = set()
        components: List[List[int]] = []

        for e_start in elems_v:
            if e_start in visited:
                continue
            comp: List[int] = []
            q: deque[int] = deque([e_start])
            visited.add(e_start)
            while q:
                curr = q.popleft()
                comp.append(curr)
                for nbr in adj_v[curr]:
                    if nbr not in visited:
                        visited.add(nbr)
                        q.append(nbr)
            components.append(comp)

        if len(components) <= 1:
            node_primary_copy[v] = v
            continue

        # Sort components deterministically by (min group rank, min element index)
        components.sort(
            key=lambda comp: (
                min(_group_rank(bulk_elems[e][2]) for e in comp),
                min(comp),
            )
        )
        num_split_nodes += 1
        node_primary_copy[v] = v

        coord_v = node_coords[v]
        for comp_idx, comp in enumerate(components):
            if comp_idx == 0:
                assigned_tag = v
            else:
                assigned_tag = next_node_tag
                next_node_tag += 1
                node_coords[assigned_tag] = coord_v.copy()
            for e_idx in comp:
                elem_node_map[(e_idx, v)] = assigned_tag

    # Update bulk element connectivity
    for e_idx, (etag, etype, gname, nodes) in enumerate(bulk_elems):
        updated = [elem_node_map.get((e_idx, v), v) for v in nodes]
        bulk_elems[e_idx] = (etag, etype, gname, updated)

    # 4. Update lower-dimension boundary & anchor element connectivity conformally
    updated_lower: List[Tuple[int, int, int, FrozenSet[str], List[int]]] = []
    for d, etag, etype, pg_names, nodes in loaded.lower_elements:
        # Remove raw embedded crack group tag after splitting (replaced by side A/B groups if requested)
        clean_pgs = pg_names - embedded_set
        if not clean_pgs:
            continue
        if d == dimension - 1:
            fkey = tuple(sorted(nodes))
            inc = facet_to_elems.get(fkey)
            if inc is not None and len(inc) == 1:
                e_adj = inc[0][0]
                new_nodes = [elem_node_map.get((e_adj, v), v) for v in nodes]
            elif fkey in split_records:
                e_adj = split_records[fkey].elem_a
                new_nodes = [elem_node_map.get((e_adj, v), v) for v in nodes]
            elif inc is not None and len(inc) > 0:
                e_adj = inc[0][0]
                new_nodes = [elem_node_map.get((e_adj, v), v) for v in nodes]
            else:
                new_nodes = [node_primary_copy.get(v, v) for v in nodes]
            updated_lower.append((d, etag, etype, clean_pgs, new_nodes))
        elif d == 0:
            new_nodes = [node_primary_copy.get(v, v) for v in nodes]
            updated_lower.append((d, etag, etype, clean_pgs, new_nodes))
        else:
            # 1D curve in 3D: find a bulk element containing all vertices (preferring Matrix)
            v0 = nodes[0]
            cand_e = [
                e_idx
                for e_idx in node_to_elems.get(v0, [])
                if all(v in loaded.bulk_elements[e_idx][3] for v in nodes)
            ]
            if cand_e:
                e_adj = min(cand_e, key=lambda e: (_group_rank(bulk_elems[e][2]), e))
                new_nodes = [elem_node_map.get((e_adj, v), v) for v in nodes]
            else:
                new_nodes = [node_primary_copy.get(v, v) for v in nodes]
            updated_lower.append((d, etag, etype, clean_pgs, new_nodes))

    # 5. Emit zero-thickness cohesive elements & optional split crack-side surface groups
    cohesive_elements: List[Tuple[int, int, str, List[int]]] = list(loaded.existing_cohesive)
    next_coh_tag = (
        max([e[0] for e in bulk_elems] + [e[0] for e in cohesive_elements] + [0]) + 1
    )
    interface_element_counts: Dict[str, int] = {}
    surface_pair_lists: Dict[str, Tuple[List[List[int]], List[List[int]]]] = {}
    cohesive_elem_type_str = "quad4" if dimension == 2 else "wedge6"

    for fkey in sorted(split_records.keys()):
        rec = split_records[fkey]
        pre_nodes = rec.ordered_pre_nodes_a
        a_nodes = [elem_node_map.get((rec.elem_a, v), v) for v in pre_nodes]
        b_nodes = [elem_node_map.get((rec.elem_b, v), v) for v in pre_nodes]

        c_a = elem_centroids[rec.elem_a]
        c_b = elem_centroids[rec.elem_b]
        diff_c = c_b - c_a

        # Orient a_nodes (and paired b_nodes) so outward normal points from side A toward side B
        if dimension == 2 and len(a_nodes) == 2:
            p0 = node_coords[a_nodes[0]]
            p1 = node_coords[a_nodes[1]]
            n_vec = np.array([p1[1] - p0[1], -(p1[0] - p0[0])], dtype=np.float64)
            if float(np.dot(n_vec, diff_c[:2])) < 0.0:
                a_nodes = [a_nodes[1], a_nodes[0]]
                b_nodes = [b_nodes[1], b_nodes[0]]
        elif dimension == 3 and len(a_nodes) == 3:
            p0 = node_coords[a_nodes[0]]
            p1 = node_coords[a_nodes[1]]
            p2 = node_coords[a_nodes[2]]
            n_vec = np.cross(p1 - p0, p2 - p0)
            if float(np.dot(n_vec, diff_c)) < 0.0:
                a_nodes = [a_nodes[0], a_nodes[2], a_nodes[1]]
                b_nodes = [b_nodes[0], b_nodes[2], b_nodes[1]]
        elif dimension == 3 and len(a_nodes) == 4:
            p0 = node_coords[a_nodes[0]]
            p1 = node_coords[a_nodes[1]]
            p2 = node_coords[a_nodes[2]]
            p3 = node_coords[a_nodes[3]]
            n_vec = np.cross(p1 - p0, p2 - p0) + np.cross(p2 - p0, p3 - p0)
            if float(np.dot(n_vec, diff_c)) < 0.0:
                a_nodes = [a_nodes[0], a_nodes[3], a_nodes[2], a_nodes[1]]
                b_nodes = [b_nodes[0], b_nodes[3], b_nodes[2], b_nodes[1]]

        # Optional split crack-face physical groups (for unconnected debonds / delaminations)
        if not rec.emit_cohesive and (rec.side_a_group or rec.side_b_group):
            face_dim = dimension - 1
            if dimension == 2:
                f_etype = 1  # line2
            else:
                f_etype = 2 if len(a_nodes) == 3 else 3  # tri3 or quad4
            if rec.side_a_group:
                updated_lower.append(
                    (face_dim, next_coh_tag, f_etype, frozenset({rec.side_a_group}), list(a_nodes))
                )
                next_coh_tag += 1
            if rec.side_b_group:
                updated_lower.append(
                    (face_dim, next_coh_tag, f_etype, frozenset({rec.side_b_group}), list(b_nodes))
                )
                next_coh_tag += 1

        if not rec.emit_cohesive or rec.cohesive_group_name is None:
            continue

        cg_name = rec.cohesive_group_name
        pair_a_list, pair_b_list = surface_pair_lists.setdefault(cg_name, ([], []))
        pair_a_list.append(list(a_nodes))
        pair_b_list.append(list(b_nodes))

        if dimension == 2 and len(a_nodes) == 2:
            # 2D quad4: [a0, a1, b1, b0]
            conn = [a_nodes[0], a_nodes[1], b_nodes[1], b_nodes[0]]
            cohesive_elements.append((next_coh_tag, 3, cg_name, conn))
            next_coh_tag += 1
            interface_element_counts[cg_name] = interface_element_counts.get(cg_name, 0) + 1
        elif dimension == 3 and len(a_nodes) == 3:
            # 3D triangular facet -> wedge6: [a0, a1, a2, b0, b1, b2]
            conn = [a_nodes[0], a_nodes[1], a_nodes[2], b_nodes[0], b_nodes[1], b_nodes[2]]
            cohesive_elements.append((next_coh_tag, 6, cg_name, conn))
            next_coh_tag += 1
            interface_element_counts[cg_name] = interface_element_counts.get(cg_name, 0) + 1
        elif dimension == 3 and len(a_nodes) == 4:
            # 3D quad facet (extruded prisms) -> deterministic diagonal (0, 2) into 2 wedge6 elements
            conn1 = [a_nodes[0], a_nodes[1], a_nodes[2], b_nodes[0], b_nodes[1], b_nodes[2]]
            conn2 = [a_nodes[0], a_nodes[2], a_nodes[3], b_nodes[0], b_nodes[2], b_nodes[3]]
            cohesive_elements.append((next_coh_tag, 6, cg_name, conn1))
            next_coh_tag += 1
            cohesive_elements.append((next_coh_tag, 6, cg_name, conn2))
            next_coh_tag += 1
            interface_element_counts[cg_name] = interface_element_counts.get(cg_name, 0) + 2

    # 6. Preserve 1-to-1 periodic boundary node pairing across all periodic shifts
    eff_shifts = _extract_periodic_shifts(
        periodic_shifts=periodic_shifts,
        domain=domain,
        msh_shifts=loaded.periodic_shifts_from_msh,
    )

    # Collect post-split exterior boundary nodes & post-split material signatures
    exterior_node_ids: Set[int] = set()
    for fkey, e_adj in pre_exterior_facets:
        for v in fkey:
            exterior_node_ids.add(elem_node_map.get((e_adj, v), v))

    post_node_groups: Dict[int, Set[str]] = {}
    post_node_centroids: Dict[int, List[np.ndarray]] = {}
    for e_idx, (_, _, gname, nodes) in enumerate(bulk_elems):
        ec = elem_centroids[e_idx]
        for nid in nodes:
            if nid in exterior_node_ids:
                post_node_groups.setdefault(nid, set()).add(gname)
                post_node_centroids.setdefault(nid, []).append(ec)

    frozen_node_groups = {nid: frozenset(gs) for nid, gs in post_node_groups.items()}
    periodic_node_pairs, periodic_max_disc, periodic_unmatched = _match_periodic_boundary_nodes(
        exterior_node_ids=exterior_node_ids,
        node_coords=node_coords,
        node_groups=frozen_node_groups,
        node_bulk_centroids=post_node_centroids,
        shifts=eff_shifts,
        extent=extent,
        tol=periodicity_tol,
        domain=domain,
    )
    if eff_shifts and periodic_unmatched > 0:
        raise RuntimeError(
            "Periodic boundary node pairing failed after topological splitting: "
            f"unmatched_nodes={periodic_unmatched}, max_discrepancies={periodic_max_disc}."
        )

    # 7. Write ASCII MSH v4.1 and legacy VTK
    out_msh = Path(output_msh_path) if output_msh_path is not None else Path(msh_path)
    out_vtk = (
        Path(output_vtk_path)
        if output_vtk_path is not None
        else out_msh.with_suffix(".vtk")
    )

    _write_msh_v41(
        out_msh,
        dimension=dimension,
        node_coords=node_coords,
        bulk_elements=bulk_elems,
        cohesive_elements=cohesive_elements,
        lower_elements=updated_lower,
        periodic_shifts=eff_shifts,
        periodic_node_pairs=periodic_node_pairs,
    )
    _write_legacy_vtk(
        out_vtk,
        node_coords=node_coords,
        bulk_elements=bulk_elems,
        cohesive_elements=cohesive_elements,
    )

    surface_pairs: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for cg_name, (a_list, b_list) in surface_pair_lists.items():
        if a_list:
            # Handle uniform facet arity cleanly (or object array if mixed tri+quad in one group)
            arities = {len(row) for row in a_list}
            if len(arities) == 1:
                surface_pairs[cg_name] = (
                    np.asarray(a_list, dtype=np.int64),
                    np.asarray(b_list, dtype=np.int64),
                )
            else:
                surface_pairs[cg_name] = (
                    np.asarray(a_list, dtype=object),
                    np.asarray(b_list, dtype=object),
                )

    new_coh_count = sum(interface_element_counts.values())
    coh_groups = tuple(sorted(interface_element_counts.keys()))

    return CohesiveInsertionResult(
        msh_path=str(out_msh),
        vtk_path=str(out_vtk),
        dimension=dimension,
        num_nodes_before=num_nodes_before,
        num_nodes_after=len(node_coords),
        num_split_nodes=num_split_nodes,
        num_cohesive_elements=new_coh_count,
        cohesive_element_type=cohesive_elem_type_str,
        cohesive_groups=coh_groups,
        interface_element_counts=interface_element_counts,
        surface_pairs=surface_pairs,
        periodic_node_pairs=periodic_node_pairs,
    )


def insert_cohesive_elements(
    msh_path: str,
    interfaces: Sequence[Tuple[str, str]],
    *,
    output_msh_path: Optional[str] = None,
    output_vtk_path: Optional[str] = None,
    cohesive_group_names: Optional[Mapping[Tuple[str, str], str]] = None,
    spatial_filter: Optional[Callable[[np.ndarray, str, str], bool]] = None,
    emit_cohesive_elements: bool = True,
    periodic_shifts: Optional[Mapping[str, Any]] = None,
    domain: Optional[Any] = None,
    periodicity_tol: Optional[float] = None,
) -> CohesiveInsertionResult:
    """Post-process a conforming 2D or 3D mesh to insert zero-thickness cohesive zone elements.

    Splits shared interface nodes along every target ``(group_a, group_b)`` pair,
    emits zero-thickness ``quad4`` (2D) or ``wedge6`` (3D) cohesive elements with
    exact opposite-face node coincidence, and preserves 1-to-1 periodic boundary
    node pairing.
    """
    return split_mesh_interfaces(
        msh_path=msh_path,
        interfaces=interfaces,
        output_msh_path=output_msh_path,
        output_vtk_path=output_vtk_path,
        cohesive_group_names=cohesive_group_names,
        spatial_filter=spatial_filter,
        emit_cohesive_elements=emit_cohesive_elements,
        periodic_shifts=periodic_shifts,
        domain=domain,
        periodicity_tol=periodicity_tol,
    )


def verify_cohesive_mesh(
    msh_path: str,
    interfaces: Sequence[Tuple[str, str]],
    *,
    domain: Optional[Any] = None,
    periodic_shifts: Optional[Mapping[str, Any]] = None,
    expect_cohesive: bool = True,
    tol: Optional[float] = None,
    cohesive_group_names: Optional[Any] = None,
) -> CohesiveVerificationReport:
    """Independently reload a cohesive ``.msh`` file and verify all R1 cohesive invariants.

    Checks:
    1. Cohesive element zero-thickness error ``<= 1e-12 * L`` between paired opposite faces.
    2. Decoupled bulk connectivity: zero shared bulk facets across any target interface.
    3. Positive bulk element measures (zero inverted triangles/quads/tets/prisms).
    4. Preserved 1-to-1 periodic boundary node pairing (coordinates + material signatures).
    """
    extra_coh: Optional[Set[str]] = None
    if cohesive_group_names is not None:
        if isinstance(cohesive_group_names, Mapping):
            extra_coh = {str(v) for v in cohesive_group_names.values()}
        else:
            extra_coh = {str(v) for v in cohesive_group_names}
    loaded = _load_mesh_via_gmsh(msh_path, extra_cohesive_group_names=extra_coh)
    dimension = loaded.dimension
    node_coords = loaded.node_coords
    bulk_elems = loaded.bulk_elements
    coh_elems = loaded.existing_cohesive

    all_pts = np.asarray(list(node_coords.values()), dtype=np.float64)
    extent = max(
        float(np.linalg.norm(np.max(all_pts, axis=0) - np.min(all_pts, axis=0))),
        1e-12,
    )
    zero_thick_tol = 1e-12 * extent
    per_tol = float(tol) if tol is not None else max(extent * 1e-5, 1e-12)

    # 1. Cohesive element opposite-face coincidence check
    max_zt_err = 0.0
    for _, etype, _, nodes in coh_elems:
        if dimension == 2 and etype == 3 and len(nodes) == 4:
            # [a0, a1, b1, b0]
            d0 = float(np.linalg.norm(node_coords[nodes[0]] - node_coords[nodes[3]]))
            d1 = float(np.linalg.norm(node_coords[nodes[1]] - node_coords[nodes[2]]))
            max_zt_err = max(max_zt_err, d0, d1)
        elif dimension == 3 and etype == 6 and len(nodes) == 6:
            # [a0, a1, a2, b0, b1, b2]
            for k in range(3):
                dk = float(np.linalg.norm(node_coords[nodes[k]] - node_coords[nodes[k + 3]]))
                if dk > max_zt_err:
                    max_zt_err = dk

    # 2. Bulk element measure & inversion check
    min_measure = math.inf
    inverted_count = 0
    elem_centroids: List[np.ndarray] = []
    facet_to_elems: Dict[Tuple[int, ...], List[int]] = {}

    for e_idx, (_, etype, _, nodes) in enumerate(bulk_elems):
        pts = np.asarray([node_coords[n] for n in nodes], dtype=np.float64)
        elem_centroids.append(np.mean(pts, axis=0))
        meas = _signed_bulk_measure(etype, pts)
        if meas < min_measure:
            min_measure = meas
        if meas <= 0.0:
            inverted_count += 1
        for ordered_f in _element_facets(etype, nodes):
            fkey = tuple(sorted(ordered_f))
            facet_to_elems.setdefault(fkey, []).append(e_idx)

    if not bulk_elems:
        min_measure = 0.0

    # 3. Decoupled bulk interface facet check
    available_bulk = {gname for _, _, gname, _ in bulk_elems}
    resolved_pairs: List[Tuple[Set[str], Set[str]]] = [
        (
            _resolve_group_name_set(str(a), available_bulk),
            _resolve_group_name_set(str(b), available_bulk),
        )
        for a, b in interfaces
    ]

    coupled_count = 0
    for inc in facet_to_elems.values():
        if len(inc) != 2:
            continue
        g0 = bulk_elems[inc[0]][2]
        g1 = bulk_elems[inc[1]][2]
        if g0 == g1:
            continue
        for set_a, set_b in resolved_pairs:
            if (g0 in set_a and g1 in set_b) or (g1 in set_a and g0 in set_b):
                coupled_count += 1
                break

    # 4. Periodic boundary node pairing check
    eff_shifts = _extract_periodic_shifts(
        periodic_shifts=periodic_shifts,
        domain=domain,
        msh_shifts=loaded.periodic_shifts_from_msh,
    )

    if eff_shifts:
        periodicity_checked = True
        # Identify exterior boundary nodes (on domain boundary, excluding internal split faces)
        # An exterior facet has count == 1 in facet_to_elems AND is NOT a cohesive face
        coh_face_keys: Set[Tuple[int, ...]] = set()
        for _, etype, _, nodes in coh_elems:
            if dimension == 2 and etype == 3 and len(nodes) == 4:
                coh_face_keys.add(tuple(sorted((nodes[0], nodes[1]))))
                coh_face_keys.add(tuple(sorted((nodes[3], nodes[2]))))
            elif dimension == 3 and etype == 6 and len(nodes) == 6:
                coh_face_keys.add(tuple(sorted((nodes[0], nodes[1], nodes[2]))))
                coh_face_keys.add(tuple(sorted((nodes[3], nodes[4], nodes[5]))))

        ext_node_ids: Set[int] = set()
        for fkey, inc in facet_to_elems.items():
            if len(inc) != 1:
                continue
            if fkey in coh_face_keys:
                continue
            if dimension == 3 and len(fkey) == 4:
                # Extruded prism quad facet split into two wedge6 triangles
                v0, v1, v2, v3 = fkey
                tri_pairs = (
                    (tuple(sorted((v0, v1, v2))), tuple(sorted((v0, v2, v3)))),
                    (tuple(sorted((v0, v1, v3))), tuple(sorted((v1, v2, v3)))),
                    (tuple(sorted((v0, v1, v2))), tuple(sorted((v1, v2, v3)))),
                    (tuple(sorted((v0, v1, v3))), tuple(sorted((v0, v2, v3)))),
                )
                if any(t1 in coh_face_keys and t2 in coh_face_keys for t1, t2 in tri_pairs):
                    continue
            ext_node_ids.update(fkey)

        # If domain is given, restrict ext_node_ids strictly to domain boundary planes/edges
        if domain is not None:
            face_tol = max(extent * 1e-4, 1e-12)
            filtered_ext: Set[int] = set()
            if hasattr(domain, "boundaries") and not isinstance(domain, Sequence):
                for nid in ext_node_ids:
                    p = node_coords[nid]
                    if any(abs(float(f.get_signed_distance(p))) <= face_tol for f in domain.boundaries):
                        filtered_ext.add(nid)
                ext_node_ids = filtered_ext
            elif isinstance(domain, Sequence):
                for nid in ext_node_ids:
                    p2 = node_coords[nid][:2]
                    if any(abs(float(b.get_distance_to_fiber(p2))) <= face_tol for b in domain):
                        filtered_ext.add(nid)
                ext_node_ids = filtered_ext

        node_groups_mut: Dict[int, Set[str]] = {}
        node_centroids: Dict[int, List[np.ndarray]] = {}
        for e_idx, (_, _, gname, nodes) in enumerate(bulk_elems):
            ec = elem_centroids[e_idx]
            for nid in nodes:
                if nid in ext_node_ids:
                    node_groups_mut.setdefault(nid, set()).add(gname)
                    node_centroids.setdefault(nid, []).append(ec)
        node_groups = {k: frozenset(v) for k, v in node_groups_mut.items()}

        _, periodic_max_disc, periodic_unmatched = _match_periodic_boundary_nodes(
            exterior_node_ids=ext_node_ids,
            node_coords=node_coords,
            node_groups=node_groups,
            node_bulk_centroids=node_centroids,
            shifts=eff_shifts,
            extent=extent,
            tol=per_tol,
            domain=domain,
        )
        periodicity_passed = bool(
            periodic_unmatched == 0
            and all(d <= per_tol for d in periodic_max_disc.values())
        )
    else:
        periodicity_checked = False
        periodicity_passed = True
        periodic_max_disc = {}
        periodic_unmatched = 0

    num_coh = len(coh_elems)
    cohesive_ok = (num_coh > 0) if expect_cohesive else True
    passed = bool(
        len(bulk_elems) > 0
        and cohesive_ok
        and max_zt_err <= zero_thick_tol
        and coupled_count == 0
        and inverted_count == 0
        and min_measure > 0.0
        and (periodicity_passed if periodicity_checked else True)
    )

    return CohesiveVerificationReport(
        passed=passed,
        dimension=dimension,
        num_cohesive_elements=num_coh,
        max_zero_thickness_error=max_zt_err,
        coupled_bulk_facet_count=coupled_count,
        min_bulk_measure=float(min_measure),
        inverted_bulk_count=inverted_count,
        periodicity_checked=periodicity_checked,
        periodicity_passed=periodicity_passed,
        periodic_max_discrepancies=periodic_max_disc,
        periodic_unmatched_count=periodic_unmatched,
    )
