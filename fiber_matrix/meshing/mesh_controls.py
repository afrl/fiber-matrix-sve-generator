"""Unified 2D and 3D mesh controls, Gmsh sizing/element helpers, and 2D quality verification.

Provides:
- :class:`MeshControls`: frozen configuration dataclass covering element order
  (linear and quadratic, full Lagrange or serendipity), element type and
  recombination/subdivision controls (``tri``, ``quad``, ``quad_dominant``,
  ``tet``, ``hex``, ``prism``), global mesh sizing, and local proximity/gap,
  curvature, and grading/transition sizing controls.
- :class:`Mesh2DResult` and :class:`Mesh2DQualityReport`: structured 2D mesh
  summary and independent quality/conformance/periodicity verification report.
- :func:`verify_2d_mesh`: universal 2D ``.msh`` verifier supporting all linear
  and quadratic triangle/quadrilateral Gmsh element types using exact signed 2D
  in-plane Gauss-quadrature Jacobians.
- Gmsh 2D and 3D sizing, recombination/subdivision, high-order curving, and
  periodic slave-node synchronization helpers shared across all 2D and 3D
  meshers in :mod:`fiber_matrix.meshing`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace as _dc_replace
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from scipy.spatial import KDTree, cKDTree

try:
    import gmsh

    _gmsh_import_error: Optional[BaseException] = None
except (ImportError, OSError) as exc:  # pragma: no cover - environment dependent
    gmsh = None
    _gmsh_import_error = exc

from fiber_matrix.models.boundary import BoundaryType, LinearBoundary


# Gmsh 2D element codes:
#   2 = tri3, 3 = quad4, 9 = tri6, 10 = quad9, 16 = quad8
GMSH_2D_ELEMENT_NAMES: Dict[int, str] = {
    2: "tri3",
    3: "quad4",
    9: "tri6",
    10: "quad9",
    16: "quad8",
}

# Gmsh 3D element codes:
#   4 = tet4, 5 = hex8, 6 = prism6, 7 = pyramid5,
#   11 = tet10, 12 = hex27, 13 = prism18, 14 = pyramid14,
#   17 = hex20, 18 = prism15, 19 = pyramid13
GMSH_3D_ELEMENT_NAMES: Dict[int, str] = {
    4: "tet4",
    5: "hex8",
    6: "prism6",
    7: "pyramid5",
    11: "tet10",
    12: "hex27",
    13: "prism18",
    14: "pyramid14",
    17: "hex20",
    18: "prism15",
    19: "pyramid13",
}

# Exact local edge node tables for 2D elements:
# Each entry is a tuple of (all_edge_local_nodes, (primary_corner_0, primary_corner_1)).
_ELEMENT_2D_EDGES: Dict[int, Tuple[Tuple[Tuple[int, ...], Tuple[int, int]], ...]] = {
    2: (
        ((0, 1), (0, 1)),
        ((1, 2), (1, 2)),
        ((2, 0), (2, 0)),
    ),
    3: (
        ((0, 1), (0, 1)),
        ((1, 2), (1, 2)),
        ((2, 3), (2, 3)),
        ((3, 0), (3, 0)),
    ),
    9: (
        ((0, 1, 3), (0, 1)),
        ((1, 2, 4), (1, 2)),
        ((2, 0, 5), (2, 0)),
    ),
    10: (
        ((0, 1, 4), (0, 1)),
        ((1, 2, 5), (1, 2)),
        ((2, 3, 6), (2, 3)),
        ((3, 0, 7), (3, 0)),
    ),
    16: (
        ((0, 1, 4), (0, 1)),
        ((1, 2, 5), (1, 2)),
        ((2, 3, 6), (2, 3)),
        ((3, 0, 7), (3, 0)),
    ),
}

# Exact local face node tables for 3D elements (verified against Gmsh 4.15.2 localNodeCoord):
# Each entry is a tuple of (all_face_local_nodes, cyclical_primary_corners).
_ELEMENT_3D_FACES: Dict[int, Tuple[Tuple[Tuple[int, ...], Tuple[int, ...]], ...]] = {
    4: (
        ((0, 1, 2), (0, 1, 2)),
        ((0, 1, 3), (0, 1, 3)),
        ((0, 2, 3), (0, 2, 3)),
        ((1, 2, 3), (1, 2, 3)),
    ),
    11: (
        ((0, 1, 2, 4, 5, 6), (0, 1, 2)),
        ((0, 1, 3, 4, 7, 9), (0, 1, 3)),
        ((0, 2, 3, 6, 7, 8), (0, 2, 3)),
        ((1, 2, 3, 5, 8, 9), (1, 2, 3)),
    ),
    5: (
        ((0, 1, 2, 3), (0, 1, 2, 3)),
        ((4, 5, 6, 7), (4, 5, 6, 7)),
        ((0, 1, 5, 4), (0, 1, 5, 4)),
        ((1, 2, 6, 5), (1, 2, 6, 5)),
        ((2, 3, 7, 6), (2, 3, 7, 6)),
        ((3, 0, 4, 7), (3, 0, 4, 7)),
    ),
    17: (
        ((0, 1, 2, 3, 8, 9, 11, 13), (0, 1, 2, 3)),
        ((4, 5, 6, 7, 16, 17, 18, 19), (4, 5, 6, 7)),
        ((0, 1, 5, 4, 8, 10, 12, 16), (0, 1, 5, 4)),
        ((1, 2, 6, 5, 11, 12, 14, 18), (1, 2, 6, 5)),
        ((2, 3, 7, 6, 13, 14, 15, 19), (2, 3, 7, 6)),
        ((3, 0, 4, 7, 9, 10, 15, 17), (3, 0, 4, 7)),
    ),
    12: (
        ((0, 1, 2, 3, 8, 9, 11, 13, 20), (0, 1, 2, 3)),
        ((4, 5, 6, 7, 16, 17, 18, 19, 25), (4, 5, 6, 7)),
        ((0, 1, 5, 4, 8, 10, 12, 16, 21), (0, 1, 5, 4)),
        ((1, 2, 6, 5, 11, 12, 14, 18, 23), (1, 2, 6, 5)),
        ((2, 3, 7, 6, 13, 14, 15, 19, 24), (2, 3, 7, 6)),
        ((3, 0, 4, 7, 9, 10, 15, 17, 22), (3, 0, 4, 7)),
    ),
    6: (
        ((0, 1, 2), (0, 1, 2)),
        ((3, 4, 5), (3, 4, 5)),
        ((0, 1, 4, 3), (0, 1, 4, 3)),
        ((1, 2, 5, 4), (1, 2, 5, 4)),
        ((2, 0, 3, 5), (2, 0, 3, 5)),
    ),
    18: (
        ((0, 1, 2, 6, 7, 9), (0, 1, 2)),
        ((3, 4, 5, 12, 13, 14), (3, 4, 5)),
        ((0, 1, 4, 3, 6, 8, 10, 12), (0, 1, 4, 3)),
        ((1, 2, 5, 4, 9, 10, 11, 14), (1, 2, 5, 4)),
        ((2, 0, 3, 5, 7, 8, 11, 13), (2, 0, 3, 5)),
    ),
    13: (
        ((0, 1, 2, 6, 7, 9), (0, 1, 2)),
        ((3, 4, 5, 12, 13, 14), (3, 4, 5)),
        ((0, 1, 4, 3, 6, 8, 10, 12, 15), (0, 1, 4, 3)),
        ((1, 2, 5, 4, 9, 10, 11, 14, 17), (1, 2, 5, 4)),
        ((2, 0, 3, 5, 7, 8, 11, 13, 16), (2, 0, 3, 5)),
    ),
    7: (
        ((0, 1, 2, 3), (0, 1, 2, 3)),
        ((0, 1, 4), (0, 1, 4)),
        ((1, 2, 4), (1, 2, 4)),
        ((2, 3, 4), (2, 3, 4)),
        ((3, 0, 4), (3, 0, 4)),
    ),
    19: (
        ((0, 1, 2, 3, 5, 6, 8, 10), (0, 1, 2, 3)),
        ((0, 1, 4, 5, 7, 9), (0, 1, 4)),
        ((1, 2, 4, 8, 9, 11), (1, 2, 4)),
        ((2, 3, 4, 10, 11, 12), (2, 3, 4)),
        ((3, 0, 4, 6, 7, 12), (3, 0, 4)),
    ),
    14: (
        ((0, 1, 2, 3, 5, 6, 8, 10, 13), (0, 1, 2, 3)),
        ((0, 1, 4, 5, 7, 9), (0, 1, 4)),
        ((1, 2, 4, 8, 9, 11), (1, 2, 4)),
        ((2, 3, 4, 10, 11, 12), (2, 3, 4)),
        ((3, 0, 4, 6, 7, 12), (3, 0, 4)),
    ),
}

_VALID_ELEMENT_TYPES = (
    "auto",
    "tri",
    "quad",
    "quad_dominant",
    "tet",
    "hex",
    "prism",
    "wedge",
)

_VALID_RECOMBINATION_ALGORITHMS = (
    "blossom_full_quad",
    "blossom",
    "subdivide",
)


def _check_gmsh() -> None:
    if gmsh is None:
        detail = f" ({_gmsh_import_error})" if _gmsh_import_error is not None else ""
        raise ImportError(
            f"GMSH python library is not available{detail}. Please install gmsh."
        ) from _gmsh_import_error


def _validate_opt_pos_float(val: Optional[float], name: str) -> Optional[float]:
    if val is None:
        return None
    if isinstance(val, bool):
        raise ValueError(f"{name} must be a positive finite float, got bool.")
    try:
        fval = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive finite float, got {val!r}.") from exc
    if not math.isfinite(fval) or fval <= 0.0:
        raise ValueError(f"{name} must be strictly positive and finite, got {val!r}.")
    return fval


def _validate_nonneg_float(val: float, name: str) -> float:
    if isinstance(val, bool):
        raise ValueError(f"{name} must be a non-negative finite float, got bool.")
    try:
        fval = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{name} must be a non-negative finite float, got {val!r}."
        ) from exc
    if not math.isfinite(fval) or fval < 0.0:
        raise ValueError(f"{name} must be non-negative and finite, got {val!r}.")
    return fval


def _validate_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise ValueError(f"{name} must be a bool, got {type(val).__name__}.")
    return val


@dataclass(frozen=True)
class MeshControls:
    """Unified 2D and 3D finite-element mesh generation controls.

    Covers element polynomial order (linear and quadratic, full Lagrange or
    serendipity), element topology/recombination (``tri``, ``quad``,
    ``quad_dominant``, ``tet``, ``hex``, ``prism``), global sizing bounds, and
    local proximity/narrow-gap, curvature, and grading/transition sizing.
    """

    # Element Order & Formulation
    element_order: int = 1
    serendipity: bool = False
    high_order_optimize: bool = True

    # Element Type & Recombination / Subdivision
    element_type: str = "auto"
    recombine: bool = False
    recombination_algorithm: str = "blossom_full_quad"
    compensate_subdivision_size: bool = True

    # Global Base Size
    mesh_size: Optional[float] = None
    min_mesh_size: Optional[float] = None
    max_mesh_size: Optional[float] = None

    # Proximity / Narrow-Gap Sizing
    proximity_sizing: bool = False
    min_gap_elements: int = 3
    proximity_size_min: Optional[float] = None
    proximity_activation_distance: Optional[float] = None

    # Curvature Sizing
    curvature_sizing: bool = False
    elements_per_2pi: float = 24.0
    curvature_size_min: Optional[float] = None

    # Grading / Transition Sizing
    grading_sizing: bool = False
    interface_size: Optional[float] = None
    void_size: Optional[float] = None
    boundary_size: Optional[float] = None
    matrix_size: Optional[float] = None
    transition_dist_min: float = 0.0
    transition_dist_max: Optional[float] = None
    size_gradation: Optional[float] = None

    def __post_init__(self) -> None:
        if isinstance(self.element_order, bool) or not isinstance(
            self.element_order, (int, np.integer)
        ):
            raise ValueError(
                f"element_order must be 1 or 2, got {self.element_order!r}."
            )
        order_int = int(self.element_order)
        if order_int not in (1, 2):
            raise ValueError(f"element_order must be 1 or 2, got {order_int}.")
        object.__setattr__(self, "element_order", order_int)

        _validate_bool(self.serendipity, "serendipity")
        _validate_bool(self.high_order_optimize, "high_order_optimize")
        _validate_bool(self.recombine, "recombine")
        _validate_bool(
            self.compensate_subdivision_size, "compensate_subdivision_size"
        )
        _validate_bool(self.proximity_sizing, "proximity_sizing")
        _validate_bool(self.curvature_sizing, "curvature_sizing")
        _validate_bool(self.grading_sizing, "grading_sizing")

        if not isinstance(self.element_type, str):
            raise ValueError(
                f"element_type must be a string, got {type(self.element_type).__name__}."
            )
        et_norm = self.element_type.strip().lower()
        if et_norm not in _VALID_ELEMENT_TYPES:
            raise ValueError(
                f"element_type must be one of {_VALID_ELEMENT_TYPES}, got {self.element_type!r}."
            )
        object.__setattr__(self, "element_type", et_norm)

        if not isinstance(self.recombination_algorithm, str):
            raise ValueError(
                "recombination_algorithm must be a string, got "
                f"{type(self.recombination_algorithm).__name__}."
            )
        ra_norm = self.recombination_algorithm.strip().lower()
        if ra_norm not in _VALID_RECOMBINATION_ALGORITHMS:
            raise ValueError(
                f"recombination_algorithm must be one of {_VALID_RECOMBINATION_ALGORITHMS}, "
                f"got {self.recombination_algorithm!r}."
            )
        object.__setattr__(self, "recombination_algorithm", ra_norm)

        if isinstance(self.min_gap_elements, bool) or not isinstance(
            self.min_gap_elements, (int, np.integer)
        ):
            raise ValueError(
                f"min_gap_elements must be an integer >= 1, got {self.min_gap_elements!r}."
            )
        mge = int(self.min_gap_elements)
        if mge < 1:
            raise ValueError(f"min_gap_elements must be >= 1, got {mge}.")
        object.__setattr__(self, "min_gap_elements", mge)

        ep2pi = _validate_opt_pos_float(self.elements_per_2pi, "elements_per_2pi")
        assert ep2pi is not None
        object.__setattr__(self, "elements_per_2pi", ep2pi)

        for fname in (
            "mesh_size",
            "min_mesh_size",
            "max_mesh_size",
            "proximity_size_min",
            "proximity_activation_distance",
            "curvature_size_min",
            "interface_size",
            "void_size",
            "boundary_size",
            "matrix_size",
            "transition_dist_max",
        ):
            fval = _validate_opt_pos_float(getattr(self, fname), fname)
            object.__setattr__(self, fname, fval)

        td_min = _validate_nonneg_float(
            self.transition_dist_min, "transition_dist_min"
        )
        object.__setattr__(self, "transition_dist_min", td_min)

        if (
            self.transition_dist_max is not None
            and self.transition_dist_max <= self.transition_dist_min
        ):
            raise ValueError(
                f"transition_dist_max ({self.transition_dist_max}) must be strictly "
                f"greater than transition_dist_min ({self.transition_dist_min})."
            )

        if self.size_gradation is not None:
            sg = _validate_opt_pos_float(self.size_gradation, "size_gradation")
            assert sg is not None
            if sg <= 1.0:
                raise ValueError(
                    f"size_gradation must be strictly > 1.0 when provided, got {sg}."
                )
            object.__setattr__(self, "size_gradation", sg)

        if (
            self.min_mesh_size is not None
            and self.max_mesh_size is not None
            and self.min_mesh_size > self.max_mesh_size
        ):
            raise ValueError(
                f"min_mesh_size ({self.min_mesh_size}) cannot exceed "
                f"max_mesh_size ({self.max_mesh_size})."
            )

    @property
    def has_grading_controls(self) -> bool:
        """Return ``True`` if grading/transition sizing is explicitly or implicitly active."""
        return bool(
            self.grading_sizing
            or self.interface_size is not None
            or self.void_size is not None
            or self.boundary_size is not None
            or self.matrix_size is not None
            or self.transition_dist_max is not None
            or self.size_gradation is not None
        )

    def resolved_element_type_2d(self) -> str:
        """Resolve effective 2D element family (``'tri'``, ``'quad'``, or ``'quad_dominant'``)."""
        et = self.element_type
        if et == "auto":
            return "quad" if self.recombine else "tri"
        if et in ("tri", "quad", "quad_dominant"):
            return et
        raise ValueError(
            f"element_type={self.element_type!r} is a 3D element family and cannot be "
            "used on a 2D RVE; choose 'auto', 'tri', 'quad', or 'quad_dominant'."
        )

    def resolved_element_type_3d(
        self, *, extruded: bool = False, has_3d_voids: bool = False
    ) -> str:
        """Resolve effective 3D element family (``'tet'``, ``'hex'``, or ``'prism'``)."""
        et = "prism" if self.element_type == "wedge" else self.element_type
        if et == "auto":
            if self.recombine:
                return "prism" if (extruded and not has_3d_voids) else "hex"
            return "tet"
        if et in ("tri", "quad", "quad_dominant"):
            raise ValueError(
                f"element_type={self.element_type!r} is a 2D element family and cannot be "
                "used on a 3D RVE; choose 'auto', 'tet', 'hex', or 'prism'."
            )
        if et == "prism":
            if not extruded or has_3d_voids:
                raise ValueError(
                    "element_type='prism'/'wedge' requires structured 3D extrusion "
                    "(GmshMesher3D without 3D NURBS voids); unstructured 3D RVEs "
                    "support 'tet' and 'hex'."
                )
            return "prism"
        return et

    def validate_cohesive_compatibility(
        self,
        *,
        has_cohesive_or_cracks: bool,
        dim: int,
        extruded_3d: bool = False,
        has_3d_voids: bool = False,
    ) -> None:
        """Raise ``ValueError`` if cohesive/debond/microcrack splitting is combined with non-linear-simplex controls."""
        if not has_cohesive_or_cracks:
            return
        if self.element_order != 1:
            raise ValueError(
                "Cohesive zone insertion, interfacial debond arcs, and embedded "
                f"microcracks require linear elements (element_order=1), got element_order={self.element_order}."
            )
        if dim == 2:
            et2 = self.resolved_element_type_2d()
            if et2 != "tri":
                raise ValueError(
                    "2D cohesive zones, debond arcs, and microcracks require simplex "
                    f"'tri' elements, got {et2!r}."
                )
        elif dim == 3:
            et3 = self.resolved_element_type_3d(
                extruded=extruded_3d, has_3d_voids=has_3d_voids
            )
            if et3 != "tet":
                raise ValueError(
                    "3D cohesive zone insertion requires simplex 'tet' elements, "
                    f"got {et3!r}."
                )

    def scaled(self, length_scale: float) -> "MeshControls":
        """Return a copy with all dimensional length fields scaled by ``length_scale``."""
        s = _validate_opt_pos_float(length_scale, "length_scale")
        assert s is not None

        def _sc(v: Optional[float]) -> Optional[float]:
            return None if v is None else float(v) * s

        return _dc_replace(
            self,
            mesh_size=_sc(self.mesh_size),
            min_mesh_size=_sc(self.min_mesh_size),
            max_mesh_size=_sc(self.max_mesh_size),
            proximity_size_min=_sc(self.proximity_size_min),
            proximity_activation_distance=_sc(self.proximity_activation_distance),
            curvature_size_min=_sc(self.curvature_size_min),
            interface_size=_sc(self.interface_size),
            void_size=_sc(self.void_size),
            boundary_size=_sc(self.boundary_size),
            matrix_size=_sc(self.matrix_size),
            transition_dist_min=float(self.transition_dist_min) * s,
            transition_dist_max=_sc(self.transition_dist_max),
        )


@dataclass(frozen=True)
class Mesh2DResult:
    """Summary returned after generating and writing a 2D RVE mesh."""

    msh_path: str
    vtk_path: str
    num_nodes: int
    num_elements: int
    element_order: int
    element_types: Tuple[int, ...]
    element_type_counts: Dict[str, int]
    matrix_area: float
    fiber_area: float
    interphase_area: float
    total_area: float
    rve_area: float
    area_fraction: float
    min_element_area: float
    min_jacobian: float
    max_jacobian: float
    inverted_element_count: int
    physical_groups: Tuple[Tuple[int, str], ...]
    periodicity_checked: bool
    periodicity_passed: bool
    periodic_max_discrepancies: Dict[str, float]


@dataclass(frozen=True)
class Mesh2DQualityReport:
    """Independent quality, conformance, and periodicity report for a 2D mesh."""

    passed: bool
    num_nodes: int
    num_elements: int
    element_order: int
    element_types: Tuple[int, ...]
    element_type_counts: Dict[str, int]
    matrix_area: float
    inclusion_area: float
    fiber_area: float
    interphase_area: float
    void_area: float
    total_area: float
    rve_area: float
    inclusion_area_fraction: float
    void_area_fraction: float
    min_element_area: float
    max_element_area: float
    min_jacobian: float
    max_jacobian: float
    inverted_element_count: int
    conformal_interface: bool
    shared_interface_edge_count: int
    non_conformal_internal_edge_count: int
    physical_groups: Tuple[Tuple[int, str], ...]
    periodicity_checked: bool
    periodicity_passed: bool
    periodic_max_discrepancies: Dict[str, float]
    cohesive_element_count: int = 0


# ---------------------------------------------------------------------------
# Signed 2D / 3D Gauss-Quadrature Jacobian & Area/Volume Helpers
# ---------------------------------------------------------------------------


def compute_gmsh_2d_surface_metrics(
    phase_surface_tags: Mapping[str, Sequence[int]],
) -> Dict[str, Any]:
    """Compute exact signed 2D in-plane Gauss-quadrature Jacobians and areas on the active Gmsh model.

    Always reshapes ``jacs`` from ``gmsh.model.mesh.getJacobians`` to ``(-1, 3, 3)``
    and computes the signed 2D in-plane determinant
    ``det_2d = jacs[:, 0, 0] * jacs[:, 1, 1] - jacs[:, 0, 1] * jacs[:, 1, 0]``.
    """
    node_tags, _, _ = gmsh.model.mesh.getNodes()
    num_nodes = int(len(node_tags))
    phase_areas: Dict[str, float] = {k: 0.0 for k in phase_surface_tags}
    type_counts: Dict[str, int] = {}
    etype_set: Set[int] = set()
    max_order = 1
    num_elements = 0
    inverted_count = 0
    min_elem_area = math.inf
    max_elem_area = -math.inf
    min_jac = math.inf
    max_jac = -math.inf

    gauss_cache: Dict[int, Tuple[List[float], np.ndarray]] = {}

    for pname, stags in phase_surface_tags.items():
        p_area = 0.0
        for stag in stags:
            istag = int(stag)
            etypes = gmsh.model.mesh.getElementTypes(2, istag)
            for et in etypes:
                iet = int(et)
                if iet not in GMSH_2D_ELEMENT_NAMES:
                    continue
                etags, _ = gmsh.model.mesh.getElementsByType(iet, istag)
                n_el = int(len(etags))
                if n_el == 0:
                    continue
                if iet not in gauss_cache:
                    lc, wg = gmsh.model.mesh.getIntegrationPoints(iet, "Gauss4")
                    gauss_cache[iet] = (list(lc), np.asarray(wg, dtype=np.float64))
                lc_list, weights = gauss_cache[iet]
                n_g = int(len(weights))

                jacs, _, _ = gmsh.model.mesh.getJacobians(iet, lc_list, tag=istag)
                j3 = np.asarray(jacs, dtype=np.float64).reshape(-1, 3, 3)
                det_2d = (
                    j3[:, 0, 0] * j3[:, 1, 1] - j3[:, 0, 1] * j3[:, 1, 0]
                ).reshape(n_el, n_g)

                elem_areas = det_2d @ weights
                p_area += float(np.sum(elem_areas))
                min_elem_area = min(min_elem_area, float(np.min(elem_areas)))
                max_elem_area = max(max_elem_area, float(np.max(elem_areas)))
                min_jac = min(min_jac, float(np.min(det_2d)))
                max_jac = max(max_jac, float(np.max(det_2d)))
                inverted_count += int(np.sum(np.any(det_2d <= 0.0, axis=1)))
                num_elements += n_el
                etype_set.add(iet)
                ename = GMSH_2D_ELEMENT_NAMES[iet]
                type_counts[ename] = type_counts.get(ename, 0) + n_el
                if iet in (9, 10, 16):
                    max_order = 2
        phase_areas[pname] = p_area

    if num_elements == 0:
        min_elem_area = 0.0
        max_elem_area = 0.0
        min_jac = 0.0
        max_jac = 0.0

    return {
        "num_nodes": num_nodes,
        "num_elements": num_elements,
        "element_order": max_order,
        "element_types": tuple(sorted(etype_set)),
        "element_type_counts": type_counts,
        "phase_areas": phase_areas,
        "min_element_area": float(min_elem_area),
        "max_element_area": float(max_elem_area),
        "min_jacobian": float(min_jac),
        "max_jacobian": float(max_jac),
        "inverted_element_count": int(inverted_count),
    }


def compute_gmsh_3d_volume_metrics(
    phase_volume_tags: Mapping[str, Sequence[int]],
) -> Dict[str, Any]:
    """Compute exact 3D Gauss-quadrature Jacobians and volumes across all 3D element types."""
    node_tags, _, _ = gmsh.model.mesh.getNodes()
    num_nodes = int(len(node_tags))
    phase_volumes: Dict[str, float] = {k: 0.0 for k in phase_volume_tags}
    phase_elem_counts: Dict[str, int] = {k: 0 for k in phase_volume_tags}
    type_counts: Dict[str, int] = {}
    etype_set: Set[int] = set()
    max_order = 1
    num_elements = 0
    inverted_count = 0
    min_elem_vol = math.inf
    max_elem_vol = -math.inf
    min_jac = math.inf
    max_jac = -math.inf

    gauss_cache: Dict[int, Tuple[List[float], np.ndarray]] = {}

    for pname, vtags in phase_volume_tags.items():
        p_vol = 0.0
        p_cnt = 0
        for vtag in vtags:
            ivtag = int(vtag)
            etypes = gmsh.model.mesh.getElementTypes(3, ivtag)
            for et in etypes:
                iet = int(et)
                if iet not in GMSH_3D_ELEMENT_NAMES:
                    continue
                etags, _ = gmsh.model.mesh.getElementsByType(iet, ivtag)
                n_el = int(len(etags))
                if n_el == 0:
                    continue
                if iet not in gauss_cache:
                    lc, wg = gmsh.model.mesh.getIntegrationPoints(iet, "Gauss4")
                    gauss_cache[iet] = (list(lc), np.asarray(wg, dtype=np.float64))
                lc_list, weights = gauss_cache[iet]
                n_g = int(len(weights))

                _, dets, _ = gmsh.model.mesh.getJacobians(iet, lc_list, tag=ivtag)
                det_3d = np.asarray(dets, dtype=np.float64).reshape(n_el, n_g)

                elem_vols = det_3d @ weights
                p_vol += float(np.sum(elem_vols))
                p_cnt += n_el
                min_elem_vol = min(min_elem_vol, float(np.min(elem_vols)))
                max_elem_vol = max(max_elem_vol, float(np.max(elem_vols)))
                min_jac = min(min_jac, float(np.min(det_3d)))
                max_jac = max(max_jac, float(np.max(det_3d)))
                inverted_count += int(np.sum(np.any(det_3d <= 0.0, axis=1)))
                num_elements += n_el
                etype_set.add(iet)
                ename = GMSH_3D_ELEMENT_NAMES[iet]
                type_counts[ename] = type_counts.get(ename, 0) + n_el
                if iet in (11, 12, 13, 14, 17, 18, 19):
                    max_order = 2
        phase_volumes[pname] = p_vol
        phase_elem_counts[pname] = p_cnt

    if num_elements == 0:
        min_elem_vol = 0.0
        max_elem_vol = 0.0
        min_jac = 0.0
        max_jac = 0.0

    return {
        "num_nodes": num_nodes,
        "num_elements": num_elements,
        "element_order": max_order,
        "element_types": tuple(sorted(etype_set)),
        "element_type_counts": type_counts,
        "phase_volumes": phase_volumes,
        "phase_elem_counts": phase_elem_counts,
        "min_element_volume": float(min_elem_vol),
        "max_element_volume": float(max_elem_vol),
        "min_jacobian": float(min_jac),
        "max_jacobian": float(max_jac),
        "inverted_element_count": int(inverted_count),
    }


# ---------------------------------------------------------------------------
# Local Proximity / Curvature / Grading Sizing Field Builders (2D & 3D)
# ---------------------------------------------------------------------------


def _compute_transition_dist_max(
    controls: MeshControls,
    *,
    h_fine: float,
    h_coarse: float,
    dist_min: float,
    extent: float,
) -> float:
    if controls.transition_dist_max is not None:
        return max(float(controls.transition_dist_max), dist_min + 1e-9 * extent)
    if controls.size_gradation is not None and controls.size_gradation > 1.0:
        span = abs(h_coarse - h_fine) / (float(controls.size_gradation) - 1.0)
        return max(dist_min + span, dist_min + 0.5 * h_fine, dist_min + 1e-9 * extent)
    return max(dist_min + 3.0 * h_fine, dist_min + 1e-9 * extent)


def _extract_2d_periodic_shifts_for_balls(
    boundaries: Optional[Sequence[LinearBoundary]],
    explicit_shifts: Optional[Sequence[np.ndarray]],
) -> List[np.ndarray]:
    shifts_3d: List[np.ndarray] = [np.zeros(3, dtype=np.float64)]
    raw_2d: List[np.ndarray] = []
    if explicit_shifts is not None:
        for sh in explicit_shifts:
            arr = np.asarray(sh, dtype=np.float64).ravel()
            if arr.size >= 2 and float(np.linalg.norm(arr[:2])) > 1e-14:
                raw_2d.append(np.array([arr[0], arr[1], 0.0], dtype=np.float64))
    elif boundaries:
        basis: List[np.ndarray] = []
        for b in boundaries:
            if b.type == BoundaryType.PERIODIC and b.pair is not None and b.index < b.pair.index:
                mid_s = 0.5 * (b.points[0] + b.points[1])
                mid_p = 0.5 * (b.pair.points[0] + b.pair.points[1])
                v = mid_s - mid_p
                if float(np.linalg.norm(v)) > 1e-14:
                    basis.append(np.array([float(v[0]), float(v[1]), 0.0], dtype=np.float64))
        if len(basis) == 1:
            raw_2d.extend([basis[0], -basis[0]])
        elif len(basis) >= 2:
            for i in (-1, 0, 1):
                for j in (-1, 0, 1):
                    if i == 0 and j == 0:
                        continue
                    sh = i * basis[0] + j * basis[1]
                    if len(basis) >= 3:
                        for k in (-1, 0, 1):
                            sh3 = sh + k * basis[2]
                            if float(np.linalg.norm(sh3)) > 1e-14:
                                raw_2d.append(sh3)
                    else:
                        raw_2d.append(sh)

    for cand in raw_2d:
        if not any(float(np.linalg.norm(cand - ex)) <= 1e-10 for ex in shifts_3d):
            shifts_3d.append(cand)
    return shifts_3d


def _sample_1d_curve_points(ctag: int, target_step: float) -> np.ndarray:
    t0, t1 = gmsh.model.getParametrizationBounds(1, int(ctag))
    u0, u1 = float(t0[0]), float(t1[0])
    try:
        clen = abs(float(gmsh.model.occ.getMass(1, int(ctag))))
    except Exception:
        clen = 0.0
    n_pts = max(9, min(97, int(math.ceil(clen / max(target_step, 1e-12))) + 1))
    ts = np.linspace(u0, u1, n_pts, dtype=np.float64)
    return np.asarray(gmsh.model.getValue(1, int(ctag), ts), dtype=np.float64).reshape(-1, 3)


def _sample_2d_surface_points(stag: int, target_step: float, extent: float) -> np.ndarray:
    istag = int(stag)
    uv_min, uv_max = gmsh.model.getParametrizationBounds(2, istag)
    try:
        area = abs(float(gmsh.model.occ.getMass(2, istag)))
    except Exception:
        area = (0.1 * extent) ** 2
    lin_span = math.sqrt(max(area, 1e-24))
    n_uv = max(6, min(22, int(math.ceil(lin_span / max(target_step, 1e-12))) + 1))
    us = np.linspace(float(uv_min[0]), float(uv_max[0]), n_uv, dtype=np.float64)
    vs = np.linspace(float(uv_min[1]), float(uv_max[1]), n_uv, dtype=np.float64)
    uu, vv = np.meshgrid(us, vs, indexing="ij")
    uv_flat = np.column_stack((uu.ravel(), vv.ravel())).ravel()
    chunks = [
        np.asarray(gmsh.model.getValue(2, istag, uv_flat), dtype=np.float64).reshape(-1, 3)
    ]
    for d, ctag in gmsh.model.getBoundary([(2, istag)], oriented=False, recursive=False):
        if d == 1:
            chunks.append(_sample_1d_curve_points(abs(int(ctag)), target_step))
    return np.vstack(chunks)


def _emit_proximity_ball_fields(
    *,
    component_points: Sequence[np.ndarray],
    periodic_shifts_3d: Sequence[np.ndarray],
    domain_lo: np.ndarray,
    domain_hi: np.ndarray,
    h_far: float,
    h_prox_min: float,
    d_act: float,
    min_gap_elements: int,
    touch_tol: float,
) -> Tuple[List[int], float]:
    """Detect narrow inter-component gaps via cKDTree and emit periodic-symmetrized Gmsh Ball fields."""
    valid_comps = [pts for pts in component_points if len(pts) > 0]
    if len(valid_comps) == 0:
        return [], h_far

    # Build primary point cloud + component IDs
    prim_pts_list: List[np.ndarray] = []
    prim_cids_list: List[np.ndarray] = []
    for cid, pts in enumerate(valid_comps):
        prim_pts_list.append(pts)
        prim_cids_list.append(np.full(len(pts), cid, dtype=np.int32))
    prim_pts = np.vstack(prim_pts_list)
    prim_cids = np.concatenate(prim_cids_list)

    # Build extended point cloud including non-zero periodic shifts (with distinct virtual component IDs)
    ext_pts_list: List[np.ndarray] = [prim_pts]
    ext_cids_list: List[np.ndarray] = [prim_cids]
    next_cid = len(valid_comps)
    pad = d_act * 1.15
    for sh in periodic_shifts_3d:
        if float(np.linalg.norm(sh)) <= 1e-14:
            continue
        for pts in valid_comps:
            shifted = pts + sh[np.newaxis, :]
            in_band = np.all(
                (shifted >= (domain_lo - pad)[np.newaxis, :])
                & (shifted <= (domain_hi + pad)[np.newaxis, :]),
                axis=1,
            )
            if np.any(in_band):
                kept = shifted[in_band]
                ext_pts_list.append(kept)
                ext_cids_list.append(np.full(len(kept), next_cid, dtype=np.int32))
                next_cid += 1

    ext_pts = np.vstack(ext_pts_list)
    ext_cids = np.concatenate(ext_cids_list)
    if next_cid < 2:
        return [], h_far

    tree = cKDTree(ext_pts)
    # First compute minimum pairwise distance between component pairs so touching CAD entities
    # (e.g., an inclusion arc meeting an exterior wall at a shared vertex) are excluded cleanly.
    k_query = min(len(ext_pts), 24)
    dists_all, idxs_all = tree.query(prim_pts, k=k_query, distance_upper_bound=d_act)
    if k_query == 1:
        dists_all = dists_all[:, np.newaxis]
        idxs_all = idxs_all[:, np.newaxis]

    pair_min_dist: Dict[Tuple[int, int], float] = {}
    candidates: List[Tuple[float, np.ndarray]] = []
    n_ext = len(ext_pts)

    for i in range(len(prim_pts)):
        ca = int(prim_cids[i])
        best_by_cb: Dict[int, Tuple[float, int]] = {}
        for d_val, j_idx in zip(dists_all[i], idxs_all[i]):
            if not math.isfinite(float(d_val)) or int(j_idx) >= n_ext:
                break
            cb = int(ext_cids[int(j_idx)])
            if cb == ca:
                continue
            d_f = float(d_val)
            key = (ca, cb) if ca < cb else (cb, ca)
            prev_min = pair_min_dist.get(key)
            if prev_min is None or d_f < prev_min:
                pair_min_dist[key] = d_f
            prev_cb = best_by_cb.get(cb)
            if prev_cb is None or d_f < prev_cb[0]:
                best_by_cb[cb] = (d_f, int(j_idx))

        for cb, (d_f, j_idx) in best_by_cb.items():
            key = (ca, cb) if ca < cb else (cb, ca)
            candidates.append((d_f, 0.5 * (prim_pts[i] + ext_pts[j_idx]), key))  # type: ignore[arg-type]

    # Filter out touching components (pair_min_dist <= touch_tol) and sort smallest gap first
    separated: List[Tuple[float, np.ndarray]] = []
    for item in candidates:
        g_val = item[0]
        mid_pt = item[1]
        key = item[2]  # type: ignore[index]
        if pair_min_dist.get(key, 0.0) <= touch_tol:
            continue
        if g_val <= touch_tol or g_val > d_act:
            continue
        h_cand = max(h_prox_min, g_val / float(min_gap_elements))
        if h_cand < 0.98 * h_far:
            separated.append((g_val, mid_pt))

    if not separated:
        return [], h_far

    separated.sort(key=lambda x: x[0])

    # Greedy spatial deduplication of narrow-gap midpoints within radius max(0.45 * g, 0.5 * h_prox_min)
    selected: List[Tuple[float, np.ndarray]] = []
    for g_val, mid_pt in separated:
        dedup_r = max(0.45 * g_val, 0.5 * h_prox_min)
        if any(
            float(np.linalg.norm(mid_pt - prev_m)) <= max(dedup_r, 0.45 * prev_g)
            for prev_g, prev_m in selected
        ):
            continue
        selected.append((g_val, mid_pt))
        if len(selected) >= 120:
            break

    field_ids: List[int] = []
    min_h_emitted = h_far
    for g_val, mid_pt in selected:
        h_gap = max(h_prox_min, g_val / float(min_gap_elements))
        min_h_emitted = min(min_h_emitted, h_gap)
        radius = max(0.75 * g_val, h_gap)
        thickness = max(1.5 * g_val, 2.0 * h_gap)
        reach = radius + thickness

        emitted_centers: List[np.ndarray] = []
        for sh in periodic_shifts_3d:
            c_sh = mid_pt + sh
            if np.all(c_sh >= domain_lo - reach) and np.all(c_sh <= domain_hi + reach):
                if not any(float(np.linalg.norm(c_sh - ex)) <= 1e-10 for ex in emitted_centers):
                    emitted_centers.append(c_sh)
                    fb = gmsh.model.mesh.field.add("Ball")
                    gmsh.model.mesh.field.setNumber(fb, "VIn", h_gap)
                    gmsh.model.mesh.field.setNumber(fb, "VOut", h_far)
                    gmsh.model.mesh.field.setNumber(fb, "Radius", radius)
                    gmsh.model.mesh.field.setNumber(fb, "Thickness", thickness)
                    gmsh.model.mesh.field.setNumber(fb, "XCenter", float(c_sh[0]))
                    gmsh.model.mesh.field.setNumber(fb, "YCenter", float(c_sh[1]))
                    gmsh.model.mesh.field.setNumber(fb, "ZCenter", float(c_sh[2]))
                    field_ids.append(int(fb))

    return field_ids, min_h_emitted


def _infer_2d_entity_curve_sets(
    boundaries: Optional[Sequence[LinearBoundary]],
    rve_extent: float,
) -> Tuple[List[int], List[int], List[int]]:
    """Infer ``(interface_curves, void_curves, exterior_curves)`` from the active 2D Gmsh model."""
    exterior_set: Set[int] = set()
    bnd_tol = max(rve_extent * 1e-6, 1e-14)
    all_curves = [int(t) for _, t in gmsh.model.getEntities(1)]
    if boundaries:
        for ctag in all_curves:
            try:
                com = gmsh.model.occ.getCenterOfMass(1, ctag)
            except Exception:
                t0, t1 = gmsh.model.getParametrizationBounds(1, ctag)
                com = gmsh.model.getValue(1, ctag, [0.5 * (t0[0] + t1[0])])
            p2 = np.array([float(com[0]), float(com[1])], dtype=np.float64)
            if any(b.get_distance_to_fiber(p2) <= bnd_tol for b in boundaries):
                exterior_set.add(ctag)

    # Map surface tags -> physical group names if assigned
    surf_to_group: Dict[int, str] = {}
    for dim, ptag in gmsh.model.getPhysicalGroups(2):
        gname = gmsh.model.getPhysicalName(dim, ptag)
        for stag in gmsh.model.getEntitiesForPhysicalGroup(2, ptag):
            surf_to_group[int(stag)] = gname

    interface_curves: List[int] = []
    void_curves: List[int] = []
    all_2d_surfs = {int(t) for _, t in gmsh.model.getEntities(2)}

    for ctag in all_curves:
        if ctag in exterior_set:
            continue
        adj_2d = [int(s) for s in gmsh.model.getAdjacencies(1, ctag)[0] if int(s) in all_2d_surfs]
        if len(adj_2d) >= 2:
            groups = {surf_to_group.get(s, f"s_{s}") for s in adj_2d}
            if len(groups) >= 2:
                interface_curves.append(ctag)
        elif len(adj_2d) == 1:
            void_curves.append(ctag)

    return sorted(interface_curves), sorted(void_curves), sorted(exterior_set)


def configure_gmsh_sizing_2d(
    controls: MeshControls,
    *,
    base_size: Optional[float] = None,
    base_h: Optional[float] = None,
    target_h: Optional[float] = None,
    rve_extent: float = 1.0,
    boundaries: Optional[Sequence[LinearBoundary]] = None,
    periodic_shifts: Optional[Sequence[np.ndarray]] = None,
    interface_curves: Optional[Sequence[int]] = None,
    void_curves: Optional[Sequence[int]] = None,
    exterior_curves: Optional[Sequence[int]] = None,
    coating_curves: Optional[Sequence[int]] = None,
    coating_size: Optional[float] = None,
    coating_dist_min: float = 0.0,
    coating_dist_max: Optional[float] = None,
    will_subdivide: Optional[bool] = None,
    **kwargs: Any,
) -> float:
    """Configure Gmsh 2D global and local (grading, proximity, curvature) sizing fields.

    Returns the effective far-field base mesh size applied to the model.
    """
    extent = float(kwargs.get("extent", rve_extent))
    raw_base = (
        base_size
        if base_size is not None
        else (
            base_h
            if base_h is not None
            else (
                target_h
                if target_h is not None
                else kwargs.get("mesh_size_factor", kwargs.get("default_h"))
            )
        )
    )
    fallback_h = float(raw_base) if raw_base is not None else (extent / 16.0)
    eff_controls = controls

    if will_subdivide is None:
        et2 = controls.resolved_element_type_2d()
        # Compensate unconditionally only when explicit 'subdivide' algorithm is requested;
        # when Blossom is requested, pre-subdivision sizing is kept unscaled unless fallback clears and rebuilds.
        will_subdivide = bool(
            et2 == "quad" and controls.recombination_algorithm == "subdivide"
        )

    if will_subdivide and controls.compensate_subdivision_size:
        eff_controls = controls.scaled(1.8)
        fallback_h *= 1.8

    h_base = (
        float(eff_controls.mesh_size)
        if eff_controls.mesh_size is not None
        else fallback_h
    )
    h_far = (
        float(eff_controls.matrix_size)
        if eff_controls.matrix_size is not None
        else h_base
    )

    # Alias handling & automatic topology discovery when curve lists are omitted
    iface_arg = interface_curves if interface_curves is not None else kwargs.get("interface_entities")
    void_arg = void_curves if void_curves is not None else kwargs.get("void_entities")
    ext_arg = (
        exterior_curves
        if exterior_curves is not None
        else kwargs.get("exterior_entities", kwargs.get("boundary_curves"))
    )
    if iface_arg is None or void_arg is None or ext_arg is None:
        inf_i, inf_v, inf_e = _infer_2d_entity_curve_sets(boundaries, extent)
        if iface_arg is None:
            iface_arg = inf_i
        if void_arg is None:
            void_arg = inf_v
        if ext_arg is None:
            ext_arg = inf_e

    iface_list = sorted({abs(int(t)) for t in iface_arg}) if iface_arg else []
    void_list = sorted({abs(int(t)) for t in void_arg}) if void_arg else []
    ext_list = sorted({abs(int(t)) for t in ext_arg}) if ext_arg else []
    coat_list = sorted({abs(int(t)) for t in coating_curves}) if coating_curves else []

    field_ids: List[int] = []
    active_min_h = h_far
    active_max_h = h_far

    # 1. Optional thin-coating radial field
    if coat_list and coating_size is not None and coating_size > 0.0:
        h_coat = min(
            h_far,
            float(coating_size) * (1.8 if (will_subdivide and controls.compensate_subdivision_size) else 1.0),
        )
        c_dmax = (
            float(coating_dist_max)
            if coating_dist_max is not None
            else max(4.0 * h_coat, 0.05 * extent)
        )
        fd = gmsh.model.mesh.field.add("Distance")
        gmsh.model.mesh.field.setNumbers(fd, "CurvesList", coat_list)
        gmsh.model.mesh.field.setNumber(fd, "Sampling", 120)
        ft = gmsh.model.mesh.field.add("Threshold")
        gmsh.model.mesh.field.setNumber(ft, "InField", fd)
        gmsh.model.mesh.field.setNumber(ft, "SizeMin", h_coat)
        gmsh.model.mesh.field.setNumber(ft, "SizeMax", h_far)
        gmsh.model.mesh.field.setNumber(ft, "DistMin", float(coating_dist_min))
        gmsh.model.mesh.field.setNumber(ft, "DistMax", max(c_dmax, float(coating_dist_min) + 1e-9 * extent))
        field_ids.append(int(ft))
        active_min_h = min(active_min_h, h_coat)

    # 2. Grading / Transition Sizing (Distance + Threshold)
    if eff_controls.has_grading_controls:
        default_fine = (
            0.35 * h_far
            if (
                eff_controls.grading_sizing
                and eff_controls.interface_size is None
                and eff_controls.void_size is None
                and eff_controls.boundary_size is None
            )
            else None
        )
        d_min = float(eff_controls.transition_dist_min)

        h_int = (
            float(eff_controls.interface_size)
            if eff_controls.interface_size is not None
            else default_fine
        )
        if iface_list and h_int is not None:
            d_max = _compute_transition_dist_max(
                eff_controls, h_fine=h_int, h_coarse=h_far, dist_min=d_min, extent=extent
            )
            fd = gmsh.model.mesh.field.add("Distance")
            gmsh.model.mesh.field.setNumbers(fd, "CurvesList", iface_list)
            gmsh.model.mesh.field.setNumber(fd, "Sampling", 120)
            ft = gmsh.model.mesh.field.add("Threshold")
            gmsh.model.mesh.field.setNumber(ft, "InField", fd)
            gmsh.model.mesh.field.setNumber(ft, "SizeMin", h_int)
            gmsh.model.mesh.field.setNumber(ft, "SizeMax", h_far)
            gmsh.model.mesh.field.setNumber(ft, "DistMin", d_min)
            gmsh.model.mesh.field.setNumber(ft, "DistMax", d_max)
            field_ids.append(int(ft))
            active_min_h = min(active_min_h, h_int)
            active_max_h = max(active_max_h, h_int)

        h_void = (
            float(eff_controls.void_size)
            if eff_controls.void_size is not None
            else default_fine
        )
        if void_list and h_void is not None:
            d_max = _compute_transition_dist_max(
                eff_controls, h_fine=h_void, h_coarse=h_far, dist_min=d_min, extent=extent
            )
            fd = gmsh.model.mesh.field.add("Distance")
            gmsh.model.mesh.field.setNumbers(fd, "CurvesList", void_list)
            gmsh.model.mesh.field.setNumber(fd, "Sampling", 120)
            ft = gmsh.model.mesh.field.add("Threshold")
            gmsh.model.mesh.field.setNumber(ft, "InField", fd)
            gmsh.model.mesh.field.setNumber(ft, "SizeMin", h_void)
            gmsh.model.mesh.field.setNumber(ft, "SizeMax", h_far)
            gmsh.model.mesh.field.setNumber(ft, "DistMin", d_min)
            gmsh.model.mesh.field.setNumber(ft, "DistMax", d_max)
            field_ids.append(int(ft))
            active_min_h = min(active_min_h, h_void)
            active_max_h = max(active_max_h, h_void)

        h_bnd = (
            float(eff_controls.boundary_size)
            if eff_controls.boundary_size is not None
            else (default_fine if (not iface_list and not void_list) else None)
        )
        if ext_list and h_bnd is not None:
            d_max = _compute_transition_dist_max(
                eff_controls, h_fine=h_bnd, h_coarse=h_far, dist_min=d_min, extent=extent
            )
            fd = gmsh.model.mesh.field.add("Distance")
            gmsh.model.mesh.field.setNumbers(fd, "CurvesList", ext_list)
            gmsh.model.mesh.field.setNumber(fd, "Sampling", 120)
            ft = gmsh.model.mesh.field.add("Threshold")
            gmsh.model.mesh.field.setNumber(ft, "InField", fd)
            gmsh.model.mesh.field.setNumber(ft, "SizeMin", h_bnd)
            gmsh.model.mesh.field.setNumber(ft, "SizeMax", h_far)
            gmsh.model.mesh.field.setNumber(ft, "DistMin", d_min)
            gmsh.model.mesh.field.setNumber(ft, "DistMax", d_max)
            field_ids.append(int(ft))
            active_min_h = min(active_min_h, h_bnd)
            active_max_h = max(active_max_h, h_bnd)

    # 3. Proximity / Narrow-Gap Sizing (inter-component cKDTree + periodic-symmetric Ball fields)
    if eff_controls.proximity_sizing:
        h_prox_min = (
            float(eff_controls.proximity_size_min)
            if eff_controls.proximity_size_min is not None
            else 0.08 * h_base
        )
        d_act = (
            float(eff_controls.proximity_activation_distance)
            if eff_controls.proximity_activation_distance is not None
            else max(0.75 * h_base, float(eff_controls.min_gap_elements) * h_far)
        )
        sample_step = max(0.25 * h_prox_min, 0.005 * extent)

        # Connected components of internal curves (via non-exterior 0D vertices so curves clipped
        # by the same RVE boundary edge remain separate components!)
        ext_set = set(ext_list)
        ext_verts: Set[int] = set()
        for ectag in ext_list:
            for d, vt in gmsh.model.getBoundary([(1, ectag)], oriented=False, recursive=False):
                if d == 0:
                    ext_verts.add(int(vt))

        internal_curves = sorted(set(iface_list) | set(void_list))
        vert_to_curves: Dict[int, List[int]] = {}
        curve_verts: Dict[int, List[int]] = {}
        for ctag in internal_curves:
            vlist = [
                int(vt)
                for d, vt in gmsh.model.getBoundary([(1, ctag)], oriented=False, recursive=False)
                if d == 0 and int(vt) not in ext_verts
            ]
            curve_verts[ctag] = vlist
            for vt in vlist:
                vert_to_curves.setdefault(vt, []).append(ctag)

        visited_c: Set[int] = set()
        comp_pts: List[np.ndarray] = []
        for ctag in internal_curves:
            if ctag in visited_c:
                continue
            stack = [ctag]
            visited_c.add(ctag)
            group_c: List[int] = []
            while stack:
                curr = stack.pop()
                group_c.append(curr)
                for vt in curve_verts.get(curr, []):
                    for nbr in vert_to_curves.get(vt, []):
                        if nbr not in visited_c:
                            visited_c.add(nbr)
                            stack.append(nbr)
            comp_pts.append(
                np.vstack([_sample_1d_curve_points(c, sample_step) for c in group_c])
            )

        # Also add non-periodic exterior wall curves as separate components
        if boundaries:
            bnd_tol = max(extent * 1e-6, 1e-14)
            nonper_bounds = [b for b in boundaries if b.type != BoundaryType.PERIODIC]
            for b in nonper_bounds:
                b_curves: List[int] = []
                for ectag in ext_set:
                    try:
                        com = gmsh.model.occ.getCenterOfMass(1, ectag)
                    except Exception:
                        t0, t1 = gmsh.model.getParametrizationBounds(1, ectag)
                        com = gmsh.model.getValue(1, ectag, [0.5 * (t0[0] + t1[0])])
                    if b.get_distance_to_fiber(np.array([com[0], com[1]], dtype=np.float64)) <= bnd_tol:
                        b_curves.append(ectag)
                if b_curves:
                    comp_pts.append(
                        np.vstack([_sample_1d_curve_points(c, sample_step) for c in b_curves])
                    )

        # Domain bounding box
        if boundaries:
            bpts = np.vstack([np.asarray(b.points, dtype=np.float64) for b in boundaries])
            dom_lo = np.array([float(np.min(bpts[:, 0])), float(np.min(bpts[:, 1])), -0.1], dtype=np.float64)
            dom_hi = np.array([float(np.max(bpts[:, 0])), float(np.max(bpts[:, 1])), 0.1], dtype=np.float64)
        else:
            all_0d = [
                np.asarray(gmsh.model.getValue(0, int(vt), []), dtype=np.float64)
                for _, vt in gmsh.model.getEntities(0)
            ]
            if all_0d:
                arr0 = np.vstack(all_0d)
                dom_lo = np.min(arr0, axis=0) - 1e-6
                dom_hi = np.max(arr0, axis=0) + 1e-6
            else:
                dom_lo = np.array([-extent, -extent, -0.1], dtype=np.float64)
                dom_hi = np.array([extent, extent, 0.1], dtype=np.float64)

        shifts_3d = _extract_2d_periodic_shifts_for_balls(boundaries, periodic_shifts)
        prox_fields, min_h_prox = _emit_proximity_ball_fields(
            component_points=comp_pts,
            periodic_shifts_3d=shifts_3d,
            domain_lo=dom_lo,
            domain_hi=dom_hi,
            h_far=h_far,
            h_prox_min=h_prox_min,
            d_act=d_act,
            min_gap_elements=eff_controls.min_gap_elements,
            touch_tol=max(1e-5 * extent, 1e-12),
        )
        field_ids.extend(prox_fields)
        active_min_h = min(active_min_h, min_h_prox)

    # 4. Curvature Sizing + Background Field Composition
    if eff_controls.curvature_sizing:
        ep2pi = float(eff_controls.elements_per_2pi)
        if will_subdivide and controls.compensate_subdivision_size:
            ep2pi = max(4.0, ep2pi / 1.8)
        h_curv_min = (
            float(eff_controls.curvature_size_min)
            if eff_controls.curvature_size_min is not None
            else 0.08 * h_base
        )
        active_min_h = min(active_min_h, h_curv_min)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", ep2pi)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 1)
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 1)
    else:
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
        if field_ids:
            gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
            gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
        else:
            gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 1)
            gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 1)

    gmsh.model.mesh.setSize(gmsh.model.getEntities(0), h_far)

    if field_ids:
        if len(field_ids) == 1:
            bg = field_ids[0]
        else:
            bg = gmsh.model.mesh.field.add("Min")
            gmsh.model.mesh.field.setNumbers(bg, "FieldsList", field_ids)
        gmsh.model.mesh.field.setAsBackgroundMesh(bg)

    eff_min = (
        float(eff_controls.min_mesh_size)
        if eff_controls.min_mesh_size is not None
        else 0.2 * active_min_h
    )
    eff_max = (
        float(eff_controls.max_mesh_size)
        if eff_controls.max_mesh_size is not None
        else active_max_h
    )
    eff_min = min(eff_min, eff_max)
    gmsh.option.setNumber("Mesh.MeshSizeMin", eff_min)
    gmsh.option.setNumber("Mesh.MeshSizeMax", eff_max)
    return h_far


# Alias matching SPEC.md §3.1.C
apply_mesh_controls_sizing_2d = configure_gmsh_sizing_2d


def configure_gmsh_sizing_3d(
    controls: MeshControls,
    *,
    base_size: float,
    extent: float,
    domain: Optional[Any] = None,
    interface_surfaces: Optional[Sequence[int]] = None,
    void_surfaces: Optional[Sequence[int]] = None,
    exterior_surfaces: Optional[Sequence[int]] = None,
    coating_surfaces: Optional[Sequence[int]] = None,
    coating_size: Optional[float] = None,
    coating_dist_min: float = 0.0,
    coating_dist_max: Optional[float] = None,
    will_subdivide: Optional[bool] = None,
) -> float:
    """Configure Gmsh 3D global and local (grading, proximity, curvature) sizing fields."""
    eff_controls = controls
    eff_fallback = float(base_size)

    if will_subdivide and controls.compensate_subdivision_size:
        eff_controls = controls.scaled(1.8)
        eff_fallback *= 1.8

    h_base = (
        float(eff_controls.mesh_size)
        if eff_controls.mesh_size is not None
        else eff_fallback
    )
    h_far = (
        float(eff_controls.matrix_size)
        if eff_controls.matrix_size is not None
        else h_base
    )

    iface_list = sorted({abs(int(t)) for t in interface_surfaces}) if interface_surfaces else []
    void_list = sorted({abs(int(t)) for t in void_surfaces}) if void_surfaces else []
    ext_list = sorted({abs(int(t)) for t in exterior_surfaces}) if exterior_surfaces else []
    coat_list = sorted({abs(int(t)) for t in coating_surfaces}) if coating_surfaces else []

    field_ids: List[int] = []
    active_min_h = h_far
    active_max_h = h_far

    # 1. Optional coating field
    if coat_list and coating_size is not None and coating_size > 0.0:
        h_coat = min(
            h_far,
            float(coating_size) * (1.8 if (will_subdivide and controls.compensate_subdivision_size) else 1.0),
        )
        c_dmax = (
            float(coating_dist_max)
            if coating_dist_max is not None
            else max(4.0 * h_coat, 0.05 * extent)
        )
        fd = gmsh.model.mesh.field.add("Distance")
        gmsh.model.mesh.field.setNumbers(fd, "SurfacesList", coat_list)
        gmsh.model.mesh.field.setNumber(fd, "Sampling", 100)
        ft = gmsh.model.mesh.field.add("Threshold")
        gmsh.model.mesh.field.setNumber(ft, "InField", fd)
        gmsh.model.mesh.field.setNumber(ft, "SizeMin", h_coat)
        gmsh.model.mesh.field.setNumber(ft, "SizeMax", h_far)
        gmsh.model.mesh.field.setNumber(ft, "DistMin", float(coating_dist_min))
        gmsh.model.mesh.field.setNumber(ft, "DistMax", max(c_dmax, float(coating_dist_min) + 1e-9 * extent))
        field_ids.append(int(ft))
        active_min_h = min(active_min_h, h_coat)

    # 2. Grading / Transition Sizing
    if eff_controls.has_grading_controls:
        default_fine = (
            0.35 * h_far
            if (
                eff_controls.grading_sizing
                and eff_controls.interface_size is None
                and eff_controls.void_size is None
                and eff_controls.boundary_size is None
            )
            else None
        )
        d_min = float(eff_controls.transition_dist_min)

        h_int = (
            float(eff_controls.interface_size)
            if eff_controls.interface_size is not None
            else default_fine
        )
        if iface_list and h_int is not None:
            d_max = _compute_transition_dist_max(
                eff_controls, h_fine=h_int, h_coarse=h_far, dist_min=d_min, extent=extent
            )
            fd = gmsh.model.mesh.field.add("Distance")
            gmsh.model.mesh.field.setNumbers(fd, "SurfacesList", iface_list)
            gmsh.model.mesh.field.setNumber(fd, "Sampling", 100)
            ft = gmsh.model.mesh.field.add("Threshold")
            gmsh.model.mesh.field.setNumber(ft, "InField", fd)
            gmsh.model.mesh.field.setNumber(ft, "SizeMin", h_int)
            gmsh.model.mesh.field.setNumber(ft, "SizeMax", h_far)
            gmsh.model.mesh.field.setNumber(ft, "DistMin", d_min)
            gmsh.model.mesh.field.setNumber(ft, "DistMax", d_max)
            field_ids.append(int(ft))
            active_min_h = min(active_min_h, h_int)
            active_max_h = max(active_max_h, h_int)

        h_void = (
            float(eff_controls.void_size)
            if eff_controls.void_size is not None
            else default_fine
        )
        if void_list and h_void is not None:
            d_max = _compute_transition_dist_max(
                eff_controls, h_fine=h_void, h_coarse=h_far, dist_min=d_min, extent=extent
            )
            fd = gmsh.model.mesh.field.add("Distance")
            gmsh.model.mesh.field.setNumbers(fd, "SurfacesList", void_list)
            gmsh.model.mesh.field.setNumber(fd, "Sampling", 100)
            ft = gmsh.model.mesh.field.add("Threshold")
            gmsh.model.mesh.field.setNumber(ft, "InField", fd)
            gmsh.model.mesh.field.setNumber(ft, "SizeMin", h_void)
            gmsh.model.mesh.field.setNumber(ft, "SizeMax", h_far)
            gmsh.model.mesh.field.setNumber(ft, "DistMin", d_min)
            gmsh.model.mesh.field.setNumber(ft, "DistMax", d_max)
            field_ids.append(int(ft))
            active_min_h = min(active_min_h, h_void)
            active_max_h = max(active_max_h, h_void)

        h_bnd = (
            float(eff_controls.boundary_size)
            if eff_controls.boundary_size is not None
            else (default_fine if (not iface_list and not void_list) else None)
        )
        if ext_list and h_bnd is not None:
            d_max = _compute_transition_dist_max(
                eff_controls, h_fine=h_bnd, h_coarse=h_far, dist_min=d_min, extent=extent
            )
            fd = gmsh.model.mesh.field.add("Distance")
            gmsh.model.mesh.field.setNumbers(fd, "SurfacesList", ext_list)
            gmsh.model.mesh.field.setNumber(fd, "Sampling", 100)
            ft = gmsh.model.mesh.field.add("Threshold")
            gmsh.model.mesh.field.setNumber(ft, "InField", fd)
            gmsh.model.mesh.field.setNumber(ft, "SizeMin", h_bnd)
            gmsh.model.mesh.field.setNumber(ft, "SizeMax", h_far)
            gmsh.model.mesh.field.setNumber(ft, "DistMin", d_min)
            gmsh.model.mesh.field.setNumber(ft, "DistMax", d_max)
            field_ids.append(int(ft))
            active_min_h = min(active_min_h, h_bnd)
            active_max_h = max(active_max_h, h_bnd)

    # 3. Proximity / Narrow-Gap Sizing in 3D
    if eff_controls.proximity_sizing:
        h_prox_min = (
            float(eff_controls.proximity_size_min)
            if eff_controls.proximity_size_min is not None
            else 0.08 * h_base
        )
        d_act = (
            float(eff_controls.proximity_activation_distance)
            if eff_controls.proximity_activation_distance is not None
            else max(0.75 * h_base, float(eff_controls.min_gap_elements) * h_far)
        )
        sample_step = max(0.35 * h_prox_min, 0.015 * extent)

        ext_curves: Set[int] = set()
        for estag in ext_list:
            for d, ct in gmsh.model.getBoundary([(2, estag)], oriented=False, recursive=False):
                if d == 1:
                    ext_curves.add(abs(int(ct)))

        internal_surfs = sorted(set(iface_list) | set(void_list))
        curve_to_surfs: Dict[int, List[int]] = {}
        surf_curves: Dict[int, List[int]] = {}
        for stag in internal_surfs:
            clist = [
                abs(int(ct))
                for d, ct in gmsh.model.getBoundary([(2, stag)], oriented=False, recursive=False)
                if d == 1 and abs(int(ct)) not in ext_curves
            ]
            surf_curves[stag] = clist
            for ct in clist:
                curve_to_surfs.setdefault(ct, []).append(stag)

        visited_s: Set[int] = set()
        comp_pts_3d: List[np.ndarray] = []
        for stag in internal_surfs:
            if stag in visited_s:
                continue
            stack = [stag]
            visited_s.add(stag)
            group_s: List[int] = []
            while stack:
                curr = stack.pop()
                group_s.append(curr)
                for ct in surf_curves.get(curr, []):
                    for nbr in curve_to_surfs.get(ct, []):
                        if nbr not in visited_s:
                            visited_s.add(nbr)
                            stack.append(nbr)
            comp_pts_3d.append(
                np.vstack([_sample_2d_surface_points(s, sample_step, extent) for s in group_s])
            )

        # Domain bounds & non-periodic wall surfaces + periodic shifts
        shifts_3d: List[np.ndarray] = [np.zeros(3, dtype=np.float64)]
        if domain is not None and hasattr(domain, "origin") and hasattr(domain, "max_corner"):
            dom_lo = np.asarray(domain.origin, dtype=np.float64)
            dom_hi = np.asarray(domain.max_corner, dtype=np.float64)
            if hasattr(domain, "get_relevant_periodic_shifts"):
                raw_sh = domain.get_relevant_periodic_shifts(
                    dom_lo, dom_hi, margin=d_act, include_zero=True
                )
                shifts_3d = [np.asarray(sh, dtype=np.float64) for sh in raw_sh]
            # Non-periodic planar walls
            if hasattr(domain, "boundaries"):
                face_tol = max(extent * 1e-5, 1e-12)
                for bface in domain.boundaries:
                    if getattr(bface, "type", None) == BoundaryType.PERIODIC:
                        continue
                    f_surfs: List[int] = []
                    for estag in ext_list:
                        try:
                            com = np.asarray(gmsh.model.occ.getCenterOfMass(2, estag), dtype=np.float64)
                        except Exception:
                            continue
                        if abs(float(bface.get_signed_distance(com))) <= face_tol:
                            f_surfs.append(estag)
                    if f_surfs:
                        comp_pts_3d.append(
                            np.vstack([_sample_2d_surface_points(s, sample_step, extent) for s in f_surfs])
                        )
        else:
            all_0d = [
                np.asarray(gmsh.model.getValue(0, int(vt), []), dtype=np.float64)
                for _, vt in gmsh.model.getEntities(0)
            ]
            if all_0d:
                arr0 = np.vstack(all_0d)
                dom_lo = np.min(arr0, axis=0)
                dom_hi = np.max(arr0, axis=0)
            else:
                dom_lo = np.zeros(3, dtype=np.float64)
                dom_hi = np.full(3, extent, dtype=np.float64)

        prox_fields, min_h_prox = _emit_proximity_ball_fields(
            component_points=comp_pts_3d,
            periodic_shifts_3d=shifts_3d,
            domain_lo=dom_lo,
            domain_hi=dom_hi,
            h_far=h_far,
            h_prox_min=h_prox_min,
            d_act=d_act,
            min_gap_elements=eff_controls.min_gap_elements,
            touch_tol=max(1e-5 * extent, 1e-12),
        )
        field_ids.extend(prox_fields)
        active_min_h = min(active_min_h, min_h_prox)

    # 4. Curvature Sizing + Background Field Composition
    if eff_controls.curvature_sizing:
        ep2pi = float(eff_controls.elements_per_2pi)
        if will_subdivide and controls.compensate_subdivision_size:
            ep2pi = max(4.0, ep2pi / 1.8)
        h_curv_min = (
            float(eff_controls.curvature_size_min)
            if eff_controls.curvature_size_min is not None
            else 0.08 * h_base
        )
        active_min_h = min(active_min_h, h_curv_min)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", ep2pi)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 1)
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 1)
    else:
        if field_ids:
            gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
            gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
            gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
        else:
            # Gentle geometric sanity floor (10 segments per 2*pi, bounded below by 0.30*h_far)
            # prevents coarse uniform 3D meshes from collapsing narrow curved tubes/lumens to 3-gons.
            gmsh.option.setNumber(
                "Mesh.MeshSizeFromCurvature", 10 if (iface_list or void_list) else 0
            )
            gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 1)
            gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 1)

    gmsh.model.mesh.setSize(gmsh.model.getEntities(0), h_far)

    if field_ids:
        if len(field_ids) == 1:
            bg = field_ids[0]
        else:
            bg = gmsh.model.mesh.field.add("Min")
            gmsh.model.mesh.field.setNumbers(bg, "FieldsList", field_ids)
        gmsh.model.mesh.field.setAsBackgroundMesh(bg)

    min_floor_factor = 0.15 if (eff_controls.curvature_sizing or field_ids) else 0.30
    eff_min = (
        float(eff_controls.min_mesh_size)
        if eff_controls.min_mesh_size is not None
        else min_floor_factor * active_min_h
    )
    eff_max = (
        float(eff_controls.max_mesh_size)
        if eff_controls.max_mesh_size is not None
        else active_max_h
    )
    eff_min = min(eff_min, eff_max)
    gmsh.option.setNumber("Mesh.MeshSizeMin", eff_min)
    gmsh.option.setNumber("Mesh.MeshSizeMax", eff_max)
    return h_far


# ---------------------------------------------------------------------------
# Element Generation, Recombination / Subdivision, High-Order & Periodic Sync
# ---------------------------------------------------------------------------


def sync_periodic_slave_nodes_from_gmsh(dims: Sequence[int] = (0, 1, 2)) -> None:
    """Snap every periodic slave node registered in Gmsh to ``master_coord + shift``."""
    for dim in dims:
        for _, etag in gmsh.model.getEntities(int(dim)):
            islave = int(etag)
            try:
                imaster, slave_nodes, master_nodes, affine = (
                    gmsh.model.mesh.getPeriodicNodes(int(dim), islave)
                )
            except Exception:
                continue
            if int(imaster) == islave or int(imaster) <= 0 or len(affine) != 16:
                continue
            shift = np.array(
                [float(affine[3]), float(affine[7]), float(affine[11])],
                dtype=np.float64,
            )
            for ns, nm in zip(slave_nodes, master_nodes):
                cm, _, _, _ = gmsh.model.mesh.getNode(int(nm))
                _, ps, _, _ = gmsh.model.mesh.getNode(int(ns))
                target = np.asarray(cm, dtype=np.float64) + shift
                gmsh.model.mesh.setNode(int(ns), target.tolist(), list(ps))


def _mutual_periodic_node_pairs(
    entity_dim: int,
    slave_master_shift_pairs: Sequence[Tuple[Sequence[int], Sequence[int], np.ndarray]],
    *,
    max_snap_dist: float,
) -> List[Tuple[int, int, np.ndarray, List[float]]]:
    """Return unambiguous mutual-nearest-neighbor ``(slave_tag, master_tag, target_xyz, slave_param)`` tuples."""
    matched: List[Tuple[int, int, np.ndarray, List[float]]] = []
    seen_slaves: Set[int] = set()
    for slave_tags, master_tags, shift_vec in slave_master_shift_pairs:
        m_nodes: Dict[int, np.ndarray] = {}
        for mt in master_tags:
            nts, cos, _ = gmsh.model.mesh.getNodes(entity_dim, int(mt), includeBoundary=True)
            if len(nts) == 0:
                continue
            pts = np.asarray(cos, dtype=np.float64).reshape(-1, 3)
            for idx, nt in enumerate(nts):
                m_nodes[int(nt)] = pts[idx]
        if not m_nodes:
            continue

        s_nodes: Dict[int, Tuple[np.ndarray, List[float]]] = {}
        for st in slave_tags:
            nts, cos, _ = gmsh.model.mesh.getNodes(entity_dim, int(st), includeBoundary=True)
            if len(nts) == 0:
                continue
            pts = np.asarray(cos, dtype=np.float64).reshape(-1, 3)
            for idx, nt in enumerate(nts):
                int_nt = int(nt)
                if int_nt in m_nodes or int_nt in seen_slaves:
                    continue
                if int_nt not in s_nodes:
                    _, ps, _, _ = gmsh.model.mesh.getNode(int_nt)
                    s_nodes[int_nt] = (pts[idx], list(ps))
        if not s_nodes:
            continue

        shift3 = np.zeros(3, dtype=np.float64)
        sh_arr = np.asarray(shift_vec, dtype=np.float64).ravel()
        shift3[: min(3, sh_arr.size)] = sh_arr[: min(3, sh_arr.size)]

        m_nt_list = list(m_nodes.keys())
        m_shifted = np.asarray(list(m_nodes.values()), dtype=np.float64) + shift3[np.newaxis, :]
        s_nt_list = list(s_nodes.keys())
        s_pts = np.asarray([ v[0] for v in s_nodes.values() ], dtype=np.float64)

        tree_m = cKDTree(m_shifted)
        tree_s = cKDTree(s_pts)
        if len(m_shifted) >= 2:
            d_self, _ = tree_m.query(m_shifted, k=2)
            nn_limit = np.minimum(max_snap_dist, 0.35 * np.asarray(d_self[:, 1], dtype=np.float64))
        else:
            nn_limit = np.full(1, max_snap_dist, dtype=np.float64)

        d_s2m, idx_s2m = tree_m.query(s_pts, k=1)
        _, idx_m2s = tree_s.query(m_shifted, k=1)

        for s_i, (d_val, m_j_raw) in enumerate(zip(d_s2m, idx_s2m)):
            m_j = int(m_j_raw)
            if int(idx_m2s[m_j]) != s_i:
                continue
            if float(d_val) <= float(nn_limit[m_j]):
                s_nt = s_nt_list[s_i]
                seen_slaves.add(s_nt)
                matched.append((s_nt, m_nt_list[m_j], m_shifted[m_j], s_nodes[s_nt][1]))
    return matched


def snap_periodic_entity_pairs_kdtree(
    entity_dim: int,
    slave_master_shift_pairs: Sequence[Tuple[Sequence[int], Sequence[int], np.ndarray]],
    *,
    max_snap_dist: float,
) -> None:
    """Snap slave boundary/surface nodes (including subdivided/quadratic nodes) via mutual KDTree."""
    pairs = _mutual_periodic_node_pairs(
        entity_dim,
        slave_master_shift_pairs,
        max_snap_dist=max_snap_dist,
    )
    for s_nt, _, target_xyz, s_param in pairs:
        gmsh.model.mesh.setNode(s_nt, target_xyz.tolist(), s_param)


def _min_max_2d_signed_jacobian() -> Tuple[float, float]:
    min_j = math.inf
    max_j = -math.inf
    for _, stag in gmsh.model.getEntities(2):
        istag = int(stag)
        for et in gmsh.model.mesh.getElementTypes(2, istag):
            iet = int(et)
            if iet not in GMSH_2D_ELEMENT_NAMES:
                continue
            lc, _ = gmsh.model.mesh.getIntegrationPoints(iet, "Gauss4")
            jacs, _, _ = gmsh.model.mesh.getJacobians(iet, lc, tag=istag)
            if len(jacs) == 0:
                continue
            j3 = np.asarray(jacs, dtype=np.float64).reshape(-1, 3, 3)
            det_2d = j3[:, 0, 0] * j3[:, 1, 1] - j3[:, 0, 1] * j3[:, 1, 0]
            min_j = min(min_j, float(np.min(det_2d)))
            max_j = max(max_j, float(np.max(det_2d)))
    if not math.isfinite(min_j):
        return 0.0, 0.0
    return min_j, max_j


def _min_max_3d_jacobian() -> Tuple[float, float, int]:
    min_j = math.inf
    max_j = -math.inf
    total_elems = 0
    for _, vtag in gmsh.model.getEntities(3):
        ivtag = int(vtag)
        for et in gmsh.model.mesh.getElementTypes(3, ivtag):
            iet = int(et)
            if iet not in GMSH_3D_ELEMENT_NAMES:
                continue
            etags, _ = gmsh.model.mesh.getElementsByType(iet, ivtag)
            total_elems += int(len(etags))
            lc, _ = gmsh.model.mesh.getIntegrationPoints(iet, "Gauss4")
            _, dets, _ = gmsh.model.mesh.getJacobians(iet, lc, tag=ivtag)
            if len(dets) == 0:
                continue
            d_arr = np.asarray(dets, dtype=np.float64)
            min_j = min(min_j, float(np.min(d_arr)))
            max_j = max(max_j, float(np.max(d_arr)))
    if not math.isfinite(min_j):
        return 0.0, 0.0, total_elems
    return min_j, max_j, total_elems


def _collect_1d_periodic_links_from_gmsh() -> List[Tuple[List[int], List[int], List[float], np.ndarray]]:
    links: List[Tuple[List[int], List[int], List[float], np.ndarray]] = []
    for _, ctag in gmsh.model.getEntities(1):
        islave = int(ctag)
        try:
            imaster, _, _, aff = gmsh.model.mesh.getPeriodicNodes(1, islave)
        except Exception:
            continue
        if int(imaster) != islave and int(imaster) > 0 and len(aff) == 16:
            aff_list = [float(x) for x in aff]
            shift = np.array([aff_list[3], aff_list[7], aff_list[11]], dtype=np.float64)
            links.append(([islave], [int(imaster)], aff_list, shift))
    return links


def _periodic_1d_counts_match(
    links: Sequence[Tuple[List[int], List[int], List[float], np.ndarray]]
) -> bool:
    for s_tags, m_tags, _, _ in links:
        ns = sum(len(gmsh.model.mesh.getNodes(1, st, includeBoundary=True)[0]) for st in s_tags)
        nm = sum(len(gmsh.model.mesh.getNodes(1, mt, includeBoundary=True)[0]) for mt in m_tags)
        if ns != nm:
            return False
    return True


_HIGH_ORDER_TO_LINEAR_ETYPE: Dict[int, int] = {
    9: 2,
    10: 3,
    16: 3,
    11: 4,
    12: 5,
    17: 5,
    13: 6,
    18: 6,
    14: 7,
    19: 7,
}


def _untangle_barycentric_subdivision(
    dim: int,
    pre_refine_coords: np.ndarray,
    periodic_pairs: Sequence[Tuple[Sequence[int], Sequence[int], np.ndarray]],
    extent: float,
) -> None:
    """Fix any folded ``quad4``/``quad8``/``quad9`` (2D) or ``hex8``/``hex20``/``hex27`` (3D) primary cells after ``refine()``.

    Matches original ``L0`` simplex vertices by pre-``refine()`` XYZ coordinates
    (immune to Gmsh node-tag renumbering across ``refine()`` and ``setOrder(2)``),
    evaluates exact linear ``quad4``/``hex8`` Gauss-quadrature Jacobians via
    ``GradLagrange``, and blends only folded subdivision corners toward their
    provably positive-Jacobian barycentric positions ``X_bary`` symmetrically
    across periodic boundaries while smoothly advecting incident high-order nodes.
    """
    if pre_refine_coords.size == 0:
        return

    if dim == 2:
        lin_et = 3
        n_prim = 4
        valid_ets = (3, 10, 16)
        edge_pairs: Tuple[Tuple[int, int], ...] = ((0, 1), (1, 2), (2, 3), (3, 0))
    else:
        lin_et = 5
        n_prim = 8
        valid_ets = (5, 12, 17)
        edge_pairs = (
            (0, 1), (1, 2), (2, 3), (3, 0),
            (4, 5), (5, 6), (6, 7), (7, 4),
            (0, 4), (1, 5), (2, 6), (3, 7),
        )

    node_tags, coords_flat, _ = gmsh.model.mesh.getNodes()
    if len(node_tags) == 0:
        return
    ntags_arr = np.asarray(node_tags, dtype=np.int64)
    coords_arr = np.asarray(coords_flat, dtype=np.float64).reshape(-1, 3)
    order = np.argsort(ntags_arr)
    ntags_s = ntags_arr[order]
    cur_coords = coords_arr[order].copy()
    n_tot = len(ntags_s)

    ent_tags = [int(t) for _, t in gmsh.model.getEntities(dim)]
    conn_chunks: List[np.ndarray] = []
    ho_blocks: List[Tuple[int, np.ndarray, np.ndarray]] = []
    ho_bmat_cache: Dict[int, Tuple[int, np.ndarray]] = {}

    for etag in ent_tags:
        for et in gmsh.model.mesh.getElementTypes(dim, etag):
            iet = int(et)
            if iet not in valid_ets:
                continue
            etags_el, enodes_el = gmsh.model.mesh.getElementsByType(iet, etag)
            n_el = int(len(etags_el))
            if n_el == 0:
                continue
            if iet == lin_et:
                conn_prim = np.searchsorted(
                    ntags_s,
                    np.asarray(enodes_el, dtype=np.int64).reshape(n_el, n_prim),
                )
                conn_chunks.append(conn_prim)
            else:
                if iet not in ho_bmat_cache:
                    props = gmsh.model.mesh.getElementProperties(iet)
                    n_nodes = int(props[3])
                    lc = np.asarray(props[4], dtype=np.float64).reshape(n_nodes, dim)
                    lc3 = (
                        np.column_stack((lc, np.zeros(n_nodes, dtype=np.float64)))
                        if dim == 2
                        else lc
                    )
                    _, bvals, _ = gmsh.model.mesh.getBasisFunctions(
                        lin_et, lc3.ravel().tolist(), "Lagrange"
                    )
                    b_mat = np.asarray(bvals, dtype=np.float64).reshape(n_nodes, n_prim)
                    ho_bmat_cache[iet] = (n_nodes, b_mat)
                n_nodes, b_mat = ho_bmat_cache[iet]
                conn_full = np.searchsorted(
                    ntags_s,
                    np.asarray(enodes_el, dtype=np.int64).reshape(n_el, n_nodes),
                )
                conn_chunks.append(conn_full[:, :n_prim])
                ho_blocks.append((iet, conn_full, b_mat))

    if not conn_chunks:
        return
    all_conn = np.vstack(conn_chunks)

    lc_g, _ = gmsh.model.mesh.getIntegrationPoints(lin_et, "Gauss4")
    _, grad_flat, _ = gmsh.model.mesh.getBasisFunctions(lin_et, list(lc_g), "GradLagrange")
    n_g = len(lc_g) // 3
    grad_mat = np.asarray(grad_flat, dtype=np.float64).reshape(n_g, n_prim, 3)

    def _eval_linear_dets(coords: np.ndarray) -> np.ndarray:
        if dim == 2:
            j_mat = np.einsum(
                "gpd,kpm->kgmd", grad_mat[:, :, :2], coords[all_conn][:, :, :2]
            )
            return (
                j_mat[:, :, 0, 0] * j_mat[:, :, 1, 1]
                - j_mat[:, :, 0, 1] * j_mat[:, :, 1, 0]
            )
        j_mat = np.einsum("gpd,kpm->kgmd", grad_mat, coords[all_conn])
        return np.linalg.det(j_mat)

    det0 = _eval_linear_dets(cur_coords)
    if not np.any(det0 <= 0.0):
        return

    prim_indices = np.unique(all_conn)
    nbrs: List[Set[int]] = [set() for _ in range(n_tot)]
    for u_loc, v_loc in edge_pairs:
        us = all_conn[:, u_loc]
        vs = all_conn[:, v_loc]
        for u_i, v_i in zip(us, vs):
            iu, iv = int(u_i), int(v_i)
            nbrs[iu].add(iv)
            nbrs[iv].add(iu)

    layer = np.full(n_tot, -1, dtype=np.int8)
    bary_coords = cur_coords.copy()
    tree_pre = cKDTree(np.asarray(pre_refine_coords, dtype=np.float64).reshape(-1, 3))
    d_pre, _ = tree_pre.query(cur_coords[prim_indices], k=1)
    l0_tol = max(1e-7 * extent, 1e-11)
    for idx_p, d_val in zip(prim_indices, d_pre):
        if float(d_val) <= l0_tol:
            layer[int(idx_p)] = 0

    for idx_p in prim_indices:
        i = int(idx_p)
        if layer[i] != -1:
            continue
        l0_n = [nb for nb in nbrs[i] if layer[nb] == 0]
        if len(l0_n) >= 2:
            layer[i] = 1
            bary_coords[i] = np.mean(bary_coords[l0_n], axis=0)

    for idx_p in prim_indices:
        i = int(idx_p)
        if layer[i] != -1:
            continue
        l1_n = [nb for nb in nbrs[i] if layer[nb] == 1]
        if len(l1_n) >= 2:
            layer[i] = 2
            bary_coords[i] = np.mean(bary_coords[l1_n], axis=0)

    if dim == 3:
        for idx_p in prim_indices:
            i = int(idx_p)
            if layer[i] != -1:
                continue
            l2_n = [nb for nb in nbrs[i] if layer[nb] == 2]
            if len(l2_n) >= 2:
                layer[i] = 3
                bary_coords[i] = np.mean(bary_coords[l2_n], axis=0)

    orig_coords = cur_coords.copy()

    parent = np.arange(n_tot, dtype=np.int64)

    def _find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = int(parent[i])
        return i

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    if periodic_pairs:
        mut_pairs = _mutual_periodic_node_pairs(
            dim - 1,
            periodic_pairs,
            max_snap_dist=max(0.03 * extent, 1e-6),
        )
        for s_nt, m_nt, _, _ in mut_pairs:
            si = int(np.searchsorted(ntags_s, s_nt))
            mi = int(np.searchsorted(ntags_s, m_nt))
            if (
                si < n_tot
                and mi < n_tot
                and int(ntags_s[si]) == s_nt
                and int(ntags_s[mi]) == m_nt
            ):
                _union(si, mi)

    root_to_members: Dict[int, List[int]] = {}
    for idx_n in prim_indices:
        ii = int(idx_n)
        root_to_members.setdefault(_find(ii), []).append(ii)

    top_layer = 2 if dim == 2 else 3
    centroid_to_simplex_subnodes: Dict[int, Set[int]] = {}
    for row in all_conn:
        row_list = [int(x) for x in row]
        top_nodes = [x for x in row_list if layer[x] == top_layer]
        non_l0 = [x for x in row_list if layer[x] > 0]
        for tn in top_nodes:
            centroid_to_simplex_subnodes.setdefault(tn, set()).update(non_l0)

    alpha_bary = np.zeros(n_tot, dtype=np.float64)

    for it in range(24):
        det_cur = _eval_linear_dets(cur_coords) if it > 0 else det0
        bad_mask = np.any(det_cur <= 0.0, axis=1)
        if not np.any(bad_mask):
            break

        bad_sub_nodes: Set[int] = set()
        for row_bad in all_conn[bad_mask]:
            for idx_i in row_bad:
                ii = int(idx_i)
                if layer[ii] > 0:
                    bad_sub_nodes.add(ii)
                if layer[ii] == top_layer:
                    bad_sub_nodes.update(centroid_to_simplex_subnodes.get(ii, set()))

        if not bad_sub_nodes:
            break

        expanded: Set[int] = set()
        for ii in bad_sub_nodes:
            for mem in root_to_members.get(_find(ii), [ii]):
                if layer[mem] > 0:
                    expanded.add(mem)

        step_inc = 0.25 if it < 4 else (0.5 if it < 8 else 1.0)
        any_changed = False
        for ii in sorted(expanded):
            new_a = min(1.0, float(alpha_bary[ii]) + step_inc)
            if new_a <= float(alpha_bary[ii]) + 1e-12:
                continue
            alpha_bary[ii] = new_a
            cur_coords[ii] = (1.0 - new_a) * orig_coords[ii] + new_a * bary_coords[ii]
            any_changed = True
        if not any_changed:
            break

    if not np.any(alpha_bary > 0.0):
        return

    # Smoothly advect incident high-order nodes using C0 multilinear Lagrange interpolation
    if ho_blocks:
        delta_all = cur_coords - orig_coords
        for _, conn_full, b_mat in ho_blocks:
            p_conn = conn_full[:, :n_prim]
            has_move = np.any(alpha_bary[p_conn] > 0.0, axis=1)
            if not np.any(has_move):
                continue
            delta_ho = np.einsum(
                "mp,kpd->kmd", b_mat[n_prim:], delta_all[p_conn[has_move]]
            )
            ho_idx = conn_full[has_move, n_prim:].ravel()
            cur_coords[ho_idx] = orig_coords[ho_idx] + delta_ho.reshape(-1, 3)

    moved_indices = np.flatnonzero(
        np.linalg.norm(cur_coords - orig_coords, axis=1) > 0.0
    )
    for idx_m in moved_indices:
        im = int(idx_m)
        nt_m = int(ntags_s[im])
        _, ps_m, _, _ = gmsh.model.mesh.getNode(nt_m)
        gmsh.model.mesh.setNode(nt_m, cur_coords[im].tolist(), list(ps_m))


def untangle_3d_subdivided_hex_mesh(
    pre_refine_coords: np.ndarray,
    periodic_surface_pairs: Optional[Sequence[Tuple[Sequence[int], Sequence[int], np.ndarray]]] = None,
    *,
    extent: float = 1.0,
) -> None:
    """Public helper to untangle any curved-boundary ``hex`` folds after 3D ``SubdivisionAlgorithm=2`` ``refine()``."""
    _untangle_barycentric_subdivision(
        dim=3,
        pre_refine_coords=np.asarray(pre_refine_coords, dtype=np.float64).reshape(-1, 3),
        periodic_pairs=list(periodic_surface_pairs) if periodic_surface_pairs else [],
        extent=extent,
    )


def _relax_invalid_high_order_elements(
    dim: int,
    periodic_pairs: Sequence[Tuple[Sequence[int], Sequence[int], np.ndarray]],
    extent: float,
    *,
    used_subdivision: bool = False,
) -> None:
    """Guarantee strictly positive Jacobians on curved order-2 elements without C++ barrier aborts.

    In Gmsh 4.15.2, ``gmsh.model.mesh.optimize("HighOrder")`` throws an uncaught
    ``std::runtime_error`` inside an OpenMP ``GOMP_parallel`` region (invoking
    ``std::terminate()``) if any patch fails to reach its barrier target.
    Instead, because the underlying order-1 mesh already has strictly positive
    Jacobians everywhere, iteratively blending only the high-order mid-edge /
    mid-face / interior nodes of invalid elements toward their exact multilinear
    corner-interpolated positions ``X_lin`` (identically across periodic master/slave
    partners) preserves 100% interface conformity and periodicity while
    mathematically guaranteeing ``det(J) > 0`` at every Gauss point.
    """
    node_tags, coords_flat, _ = gmsh.model.mesh.getNodes()
    if len(node_tags) == 0:
        return
    ntags_arr = np.asarray(node_tags, dtype=np.int64)
    coords_arr = np.asarray(coords_flat, dtype=np.float64).reshape(-1, 3)
    order = np.argsort(ntags_arr)
    ntags_s = ntags_arr[order]
    cur_coords = coords_arr[order].copy()
    n_tot = len(ntags_s)

    # Precompute linear-interpolated coordinates X_lin for every high-order node tag (by index in ntags_s)
    lin_coords = cur_coords.copy()
    basis_cache: Dict[int, Tuple[int, int, np.ndarray]] = {}
    gauss_cache: Dict[int, Tuple[List[float], int]] = {}

    ent_tags = [int(t) for _, t in gmsh.model.getEntities(dim)]
    has_any_ho = False

    for etag in ent_tags:
        for et in gmsh.model.mesh.getElementTypes(dim, etag):
            iet = int(et)
            if iet not in _HIGH_ORDER_TO_LINEAR_ETYPE:
                continue
            has_any_ho = True
            if iet not in basis_cache:
                lin_et = _HIGH_ORDER_TO_LINEAR_ETYPE[iet]
                props = gmsh.model.mesh.getElementProperties(iet)
                n_nodes = int(props[3])
                n_prim = int(props[5])
                lc = np.asarray(props[4], dtype=np.float64).reshape(n_nodes, dim)
                if dim == 2:
                    lc3 = np.column_stack((lc, np.zeros(n_nodes, dtype=np.float64)))
                else:
                    lc3 = lc
                _, bvals, _ = gmsh.model.mesh.getBasisFunctions(
                    lin_et, lc3.ravel().tolist(), "Lagrange"
                )
                b_mat = np.asarray(bvals, dtype=np.float64).reshape(n_nodes, n_prim)
                basis_cache[iet] = (n_nodes, n_prim, b_mat)
                lc_g, wg = gmsh.model.mesh.getIntegrationPoints(iet, "Gauss4")
                gauss_cache[iet] = (list(lc_g), int(len(wg)))

            n_nodes, n_prim, b_mat = basis_cache[iet]
            etags_el, enodes_el = gmsh.model.mesh.getElementsByType(iet, etag)
            n_el = int(len(etags_el))
            if n_el == 0:
                continue
            conn = np.searchsorted(
                ntags_s,
                np.asarray(enodes_el, dtype=np.int64).reshape(n_el, n_nodes),
            )
            p_corners = cur_coords[conn[:, :n_prim]]  # (n_el, n_prim, 3)
            x_lin_ho = np.einsum("mp,kpd->kmd", b_mat[n_prim:], p_corners)  # (n_el, n_ho, 3)
            ho_indices = conn[:, n_prim:].ravel()
            lin_coords[ho_indices] = x_lin_ho.reshape(-1, 3)

    if not has_any_ho:
        return

    # Build undirected equivalence classes of periodic nodes (index in ntags_s) so paired nodes
    # always receive identical blending weights alpha -> exact periodic displacement preservation!
    parent = np.arange(n_tot, dtype=np.int64)

    def _find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = int(parent[i])
        return i

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    p_dim = dim - 1
    if not used_subdivision:
        for d_sub in range(p_dim + 1):
            for _, sub_tag in gmsh.model.getEntities(d_sub):
                try:
                    imaster, s_nodes, m_nodes, _ = gmsh.model.mesh.getPeriodicNodes(
                        d_sub, int(sub_tag)
                    )
                except Exception:
                    continue
                if int(imaster) == int(sub_tag) or int(imaster) <= 0 or len(s_nodes) == 0:
                    continue
                for s_nt_raw, m_nt_raw in zip(s_nodes, m_nodes):
                    s_nt, m_nt = int(s_nt_raw), int(m_nt_raw)
                    si = int(np.searchsorted(ntags_s, s_nt))
                    mi = int(np.searchsorted(ntags_s, m_nt))
                    if (
                        si < n_tot
                        and mi < n_tot
                        and int(ntags_s[si]) == s_nt
                        and int(ntags_s[mi]) == m_nt
                    ):
                        _union(si, mi)

    if periodic_pairs:
        mut_pairs = _mutual_periodic_node_pairs(
            p_dim,
            periodic_pairs,
            max_snap_dist=max(0.03 * extent, 1e-6),
        )
        for s_nt, m_nt, _, _ in mut_pairs:
            si = int(np.searchsorted(ntags_s, s_nt))
            mi = int(np.searchsorted(ntags_s, m_nt))
            if (
                si < n_tot
                and mi < n_tot
                and int(ntags_s[si]) == s_nt
                and int(ntags_s[mi]) == m_nt
            ):
                _union(si, mi)

    root_to_members: Dict[int, List[int]] = {}
    for idx_n in range(n_tot):
        r = _find(idx_n)
        root_to_members.setdefault(r, []).append(idx_n)

    def _find_invalid_ho_node_indices() -> Set[int]:
        bad_ho: Set[int] = set()
        for etag in ent_tags:
            for et in gmsh.model.mesh.getElementTypes(dim, etag):
                iet = int(et)
                if iet not in basis_cache:
                    continue
                n_nodes, n_prim, _ = basis_cache[iet]
                lc_g, n_g = gauss_cache[iet]
                etags_el, enodes_el = gmsh.model.mesh.getElementsByType(iet, etag)
                n_el = int(len(etags_el))
                if n_el == 0:
                    continue
                if dim == 2:
                    jacs, _, _ = gmsh.model.mesh.getJacobians(iet, lc_g, tag=etag)
                    j3 = np.asarray(jacs, dtype=np.float64).reshape(-1, 3, 3)
                    det_g = (
                        j3[:, 0, 0] * j3[:, 1, 1] - j3[:, 0, 1] * j3[:, 1, 0]
                    ).reshape(n_el, n_g)
                else:
                    _, dets, _ = gmsh.model.mesh.getJacobians(iet, lc_g, tag=etag)
                    det_g = np.asarray(dets, dtype=np.float64).reshape(n_el, n_g)

                bad_mask = np.any(det_g <= 0.0, axis=1)
                if np.any(bad_mask):
                    conn = np.searchsorted(
                        ntags_s,
                        np.asarray(enodes_el, dtype=np.int64).reshape(n_el, n_nodes),
                    )
                    for idx_i in conn[bad_mask, n_prim:].ravel():
                        bad_ho.add(int(idx_i))
        return bad_ho

    orig_ho = cur_coords.copy()
    alpha_ho = np.zeros(n_tot, dtype=np.float64)
    param_ho_cache: Dict[int, List[float]] = {}

    for it in range(20):
        bad_ho_set = _find_invalid_ho_node_indices()
        if not bad_ho_set:
            return
        expanded: Set[int] = set()
        for idx_i in bad_ho_set:
            r = _find(idx_i)
            expanded.update(root_to_members.get(r, [idx_i]))

        step_inc = 1.0 if it >= 6 else 0.5
        for idx_i in sorted(expanded):
            new_a = min(1.0, float(alpha_ho[idx_i]) + step_inc)
            if new_a <= float(alpha_ho[idx_i]) + 1e-12:
                continue
            alpha_ho[idx_i] = new_a
            new_pt = (1.0 - new_a) * orig_ho[idx_i] + new_a * lin_coords[idx_i]
            cur_coords[idx_i] = new_pt
            nt_i = int(ntags_s[idx_i])
            if nt_i not in param_ho_cache:
                _, ps_i, _, _ = gmsh.model.mesh.getNode(nt_i)
                param_ho_cache[nt_i] = list(ps_i)
            gmsh.model.mesh.setNode(nt_i, new_pt.tolist(), param_ho_cache[nt_i])


def apply_mesh_controls_elements_2d(
    controls: MeshControls,
    *,
    rve_extent: float = 1.0,
    boundaries: Optional[Sequence[LinearBoundary]] = None,
    boundary_line_map: Optional[Mapping[Any, Sequence[int]]] = None,
    periodic_pairs: Optional[Sequence[Any]] = None,
    **kwargs: Any,
) -> None:
    """Generate 2D elements, apply recombination/subdivision & high-order curving, and sync periodicity."""
    extent = float(kwargs.get("extent", rve_extent))
    et2 = controls.resolved_element_type_2d()
    links_1d = _collect_1d_periodic_links_from_gmsh()
    used_subdivision = False
    pre_coords_2d: Optional[np.ndarray] = None

    # Reset options cleanly before generation
    gmsh.option.setNumber("Mesh.ElementOrder", 1)
    gmsh.option.setNumber("Mesh.SecondOrderIncomplete", 1 if controls.serendipity else 0)

    if et2 == "tri":
        gmsh.option.setNumber("Mesh.RecombineAll", 0)
        gmsh.option.setNumber("Mesh.SubdivisionAlgorithm", 0)
        gmsh.model.mesh.generate(2)
    elif et2 == "quad_dominant":
        gmsh.option.setNumber("Mesh.RecombineAll", 1)
        gmsh.option.setNumber("Mesh.RecombinationAlgorithm", 1)
        gmsh.option.setNumber("Mesh.SubdivisionAlgorithm", 0)
        gmsh.model.mesh.generate(2)
    elif et2 == "quad":
        need_subdiv = controls.recombination_algorithm == "subdivide"
        if not need_subdiv:
            rec_alg = 2 if controls.recombination_algorithm == "blossom_full_quad" else 1
            gmsh.option.setNumber("Mesh.RecombineAll", 1)
            gmsh.option.setNumber("Mesh.RecombinationAlgorithm", rec_alg)
            gmsh.option.setNumber("Mesh.SubdivisionAlgorithm", 0)
            try:
                gmsh.model.mesh.generate(2)
                etypes_now = [int(t) for t in gmsh.model.mesh.getElementTypes(2)]
                has_tri = 2 in etypes_now or 3 not in etypes_now
                per_ok = _periodic_1d_counts_match(links_1d)
                min_j0, _ = _min_max_2d_signed_jacobian()
                if has_tri or not per_ok or min_j0 <= 0.0:
                    need_subdiv = True
            except Exception:
                need_subdiv = True

        if need_subdiv:
            gmsh.model.mesh.clear()
            # Re-register 1D periodic constraints after mesh.clear()
            for s_tags, m_tags, aff_list, _ in links_1d:
                gmsh.model.mesh.setPeriodic(1, s_tags, m_tags, aff_list)
            if (
                controls.recombination_algorithm != "subdivide"
                and controls.compensate_subdivision_size
            ):
                cur_min = gmsh.option.getNumber("Mesh.MeshSizeMin")
                cur_max = gmsh.option.getNumber("Mesh.MeshSizeMax")
                gmsh.option.setNumber("Mesh.MeshSizeMin", cur_min * 1.8)
                gmsh.option.setNumber("Mesh.MeshSizeMax", cur_max * 1.8)
                gmsh.option.setNumber("Mesh.MeshSizeFactor", 1.8)
            try:
                gmsh.option.setNumber("Mesh.RecombineAll", 0)
                gmsh.option.setNumber("Mesh.SubdivisionAlgorithm", 0)
                gmsh.model.mesh.generate(2)
                pre_coords_2d = (
                    np.asarray(gmsh.model.mesh.getNodes()[1], dtype=np.float64)
                    .reshape(-1, 3)
                    .copy()
                )
                gmsh.option.setNumber("Mesh.SubdivisionAlgorithm", 1)
                gmsh.model.mesh.refine()
                used_subdivision = True
            finally:
                gmsh.option.setNumber("Mesh.SubdivisionAlgorithm", 0)
                gmsh.option.setNumber("Mesh.MeshSizeFactor", 1.0)

    kd_pairs_1d = [(s_t, m_t, sh) for s_t, m_t, _, sh in links_1d]

    if used_subdivision and pre_coords_2d is not None:
        _fix_reversed_subdivision_orientations(
            dim=2, pre_refine_coords=pre_coords_2d, extent=extent
        )

    # Elevate to quadratic order BEFORE untangling subdivision corners
    if controls.element_order == 2:
        gmsh.option.setNumber(
            "Mesh.SecondOrderIncomplete", 1 if controls.serendipity else 0
        )
        if used_subdivision:
            _clear_gmsh_periodic_entity_masters(max_dim=1)
            gmsh.option.setNumber("Mesh.HighOrderPeriodic", 0)
            gmsh.model.mesh.setOrder(2)
        else:
            try:
                gmsh.option.setNumber("Mesh.HighOrderPeriodic", 1)
                gmsh.model.mesh.setOrder(2)
            except Exception as err:
                if "periodic counterpart" not in str(err).lower():
                    raise
                _clear_gmsh_periodic_entity_masters(max_dim=1)
                gmsh.option.setNumber("Mesh.HighOrderPeriodic", 0)
                gmsh.model.mesh.setOrder(2)

    if used_subdivision and pre_coords_2d is not None:
        _untangle_barycentric_subdivision(
            dim=2,
            pre_refine_coords=pre_coords_2d,
            periodic_pairs=kd_pairs_1d,
            extent=extent,
        )

    if controls.element_order == 2 and controls.high_order_optimize:
        min_j, max_j = _min_max_2d_signed_jacobian()
        if not used_subdivision and (
            min_j <= 0.0 or (max_j > 0.0 and (min_j / max_j) < 0.02)
        ):
            try:
                gmsh.model.mesh.optimize("HighOrderFastCurving")
            except Exception:
                pass
            min_j, _ = _min_max_2d_signed_jacobian()
        if min_j <= 0.0:
            _relax_invalid_high_order_elements(
                dim=2,
                periodic_pairs=kd_pairs_1d,
                extent=extent,
                used_subdivision=used_subdivision,
            )

    # Synchronize periodic slave nodes
    if links_1d:
        if not used_subdivision:
            sync_periodic_slave_nodes_from_gmsh(dims=(0, 1))
        snap_periodic_entity_pairs_kdtree(
            1, kd_pairs_1d, max_snap_dist=max(0.02 * extent, 1e-6)
        )


def _clear_gmsh_periodic_entity_masters(max_dim: int) -> None:
    """Reset entity-master links in Gmsh so ``setOrder(2)`` does not abort after ``refine()``."""
    ident_aff = [
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ]
    for d_clear in range(int(max_dim), -1, -1):
        for _, t_clear in gmsh.model.getEntities(d_clear):
            it_c = int(t_clear)
            try:
                gmsh.model.mesh.setPeriodic(d_clear, [it_c], [it_c], ident_aff)
            except Exception:
                pass


def _fix_reversed_subdivision_orientations(
    dim: int,
    pre_refine_coords: np.ndarray,
    extent: float,
) -> None:
    """Reverse any order-1 sub-quad / sub-hex emitted upside-down by Gmsh ``refine()`` near curved entities."""
    if pre_refine_coords.size == 0:
        return
    lin_et = 3 if dim == 2 else 5
    n_prim = 4 if dim == 2 else 8
    edge_pairs: Tuple[Tuple[int, int], ...] = (
        ((0, 1), (1, 2), (2, 3), (3, 0))
        if dim == 2
        else (
            (0, 1), (1, 2), (2, 3), (3, 0),
            (4, 5), (5, 6), (6, 7), (7, 4),
            (0, 4), (1, 5), (2, 6), (3, 7),
        )
    )
    node_tags, coords_flat, _ = gmsh.model.mesh.getNodes()
    if len(node_tags) == 0:
        return
    ntags_arr = np.asarray(node_tags, dtype=np.int64)
    coords_arr = np.asarray(coords_flat, dtype=np.float64).reshape(-1, 3)
    order = np.argsort(ntags_arr)
    ntags_s = ntags_arr[order]
    cur_coords = coords_arr[order]
    n_tot = len(ntags_s)

    etag_chunks: List[np.ndarray] = []
    conn_chunks: List[np.ndarray] = []
    for _, ent_tag in gmsh.model.getEntities(dim):
        etags_el, enodes_el = gmsh.model.mesh.getElementsByType(lin_et, int(ent_tag))
        n_el = int(len(etags_el))
        if n_el > 0:
            etag_chunks.append(np.asarray(etags_el, dtype=np.int64))
            conn_chunks.append(
                np.searchsorted(
                    ntags_s,
                    np.asarray(enodes_el, dtype=np.int64).reshape(n_el, n_prim),
                )
            )
    if not conn_chunks:
        return
    all_etags = np.concatenate(etag_chunks)
    all_conn = np.vstack(conn_chunks)

    nbrs: List[Set[int]] = [set() for _ in range(n_tot)]
    for u_loc, v_loc in edge_pairs:
        for u_i, v_i in zip(all_conn[:, u_loc], all_conn[:, v_loc]):
            iu, iv = int(u_i), int(v_i)
            nbrs[iu].add(iv)
            nbrs[iv].add(iu)

    layer = np.full(n_tot, -1, dtype=np.int8)
    bary_coords = cur_coords.copy()
    tree_pre = cKDTree(np.asarray(pre_refine_coords, dtype=np.float64).reshape(-1, 3))
    d_pre, _ = tree_pre.query(cur_coords, k=1)
    l0_tol = max(1e-7 * extent, 1e-11)
    layer[d_pre <= l0_tol] = 0

    max_lv = 2 if dim == 2 else 3
    for lv in range(1, max_lv + 1):
        for i in range(n_tot):
            if layer[i] != -1:
                continue
            prev_n = [nb for nb in nbrs[i] if layer[nb] == lv - 1]
            if len(prev_n) >= 2:
                layer[i] = lv
                bary_coords[i] = np.mean(bary_coords[prev_n], axis=0)

    lc_g, _ = gmsh.model.mesh.getIntegrationPoints(lin_et, "Gauss4")
    _, grad_flat, _ = gmsh.model.mesh.getBasisFunctions(lin_et, list(lc_g), "GradLagrange")
    n_g = len(lc_g) // 3
    grad_mat = np.asarray(grad_flat, dtype=np.float64).reshape(n_g, n_prim, 3)

    if dim == 2:
        j_mat = np.einsum(
            "gpd,kpm->kgmd", grad_mat[:, :, :2], bary_coords[all_conn][:, :, :2]
        )
        det_bary = (
            j_mat[:, :, 0, 0] * j_mat[:, :, 1, 1]
            - j_mat[:, :, 0, 1] * j_mat[:, :, 1, 0]
        )
    else:
        j_mat = np.einsum("gpd,kpm->kgmd", grad_mat, bary_coords[all_conn])
        det_bary = np.linalg.det(j_mat)

    flipped = np.all(det_bary < 0.0, axis=1)
    if np.any(flipped):
        gmsh.model.mesh.reverseElements([int(t) for t in all_etags[flipped]])


def apply_high_order_and_periodic_sync_3d(
    controls: MeshControls,
    *,
    extent: float = 1.0,
    periodic_surface_pairs: Optional[Sequence[Tuple[Sequence[int], Sequence[int], np.ndarray]]] = None,
    used_subdivision: bool = False,
    pre_refine_coords: Optional[np.ndarray] = None,
    structured_extrusion: bool = False,
) -> None:
    """Elevate a 3D mesh to quadratic order if requested, untangle/optimize curved Jacobians, and sync periodicity."""
    eff_pairs = list(periodic_surface_pairs) if periodic_surface_pairs else []
    if used_subdivision and pre_refine_coords is not None:
        _fix_reversed_subdivision_orientations(
            dim=3, pre_refine_coords=pre_refine_coords, extent=extent
        )

    if controls.element_order == 2:
        gmsh.option.setNumber(
            "Mesh.SecondOrderIncomplete", 1 if controls.serendipity else 0
        )
        if structured_extrusion or used_subdivision:
            if used_subdivision:
                _clear_gmsh_periodic_entity_masters(max_dim=2)
            gmsh.option.setNumber("Mesh.HighOrderPeriodic", 0)
            gmsh.model.mesh.setOrder(2)
        else:
            try:
                gmsh.option.setNumber("Mesh.HighOrderPeriodic", 1)
                gmsh.model.mesh.setOrder(2)
            except Exception as err:
                if "periodic counterpart" not in str(err).lower():
                    raise
                _clear_gmsh_periodic_entity_masters(max_dim=2)
                gmsh.option.setNumber("Mesh.HighOrderPeriodic", 0)
                gmsh.model.mesh.setOrder(2)

    if used_subdivision and pre_refine_coords is not None:
        untangle_3d_subdivided_hex_mesh(
            pre_refine_coords,
            periodic_surface_pairs=eff_pairs,
            extent=extent,
        )

    if controls.element_order == 2 and controls.high_order_optimize:
        min_j, max_j, n_elems = _min_max_3d_jacobian()
        etypes_3d = {int(t) for t in gmsh.model.mesh.getElementTypes(3)}
        is_tet_only = etypes_3d.issubset({4, 11})
        needs_curve_opt = not used_subdivision and (
            min_j <= 0.0
            or (is_tet_only and n_elems <= 40000 and max_j > 0.0 and (min_j / max_j) < 0.02)
        )
        if needs_curve_opt:
            try:
                gmsh.model.mesh.optimize("HighOrderFastCurving")
            except Exception:
                pass
            min_j, _, _ = _min_max_3d_jacobian()
        if min_j <= 0.0:
            _relax_invalid_high_order_elements(
                dim=3,
                periodic_pairs=eff_pairs,
                extent=extent,
                used_subdivision=used_subdivision,
            )

    if not used_subdivision and not structured_extrusion:
        sync_periodic_slave_nodes_from_gmsh(dims=(0, 1, 2))
    if eff_pairs:
        snap_periodic_entity_pairs_kdtree(
            2, eff_pairs, max_snap_dist=max(0.02 * extent, 1e-6)
        )


# ---------------------------------------------------------------------------
# Universal 2D Mesh Quality & Conformance Verifier
# ---------------------------------------------------------------------------


def _is_interphase_group_2d(name: str) -> bool:
    return name == "Interphase" or name.startswith("Interphase_")


def _is_cohesive_group_2d(name: str) -> bool:
    return name.startswith("Cohesive_")


def _is_zero_thickness_quad4_entity_2d(
    stag: int,
    ntags_sorted: np.ndarray,
    coords_sorted: np.ndarray,
    zt_tol: float,
) -> bool:
    etypes, _, enodes_list = gmsh.model.mesh.getElements(2, int(stag))
    found_q4 = False
    for et, enodes in zip(etypes, enodes_list):
        if len(enodes) == 0:
            continue
        if int(et) != 3:
            return False
        found_q4 = True
        raw = np.asarray(enodes, dtype=np.int64).reshape(-1, 4)
        mapped = np.searchsorted(ntags_sorted, raw)
        d03 = np.linalg.norm(coords_sorted[mapped[:, 0]] - coords_sorted[mapped[:, 3]], axis=1)
        d12 = np.linalg.norm(coords_sorted[mapped[:, 1]] - coords_sorted[mapped[:, 2]], axis=1)
        if float(np.max(d03)) > zt_tol or float(np.max(d12)) > zt_tol:
            return False
    return found_q4


def verify_2d_mesh(
    msh_path: str,
    boundaries: Optional[Sequence[LinearBoundary]] = None,
    *,
    check_periodicity: Optional[bool] = None,
    has_voids: Optional[bool] = None,
    area_tol_rel: float = 1e-2,
    periodicity_tol: Optional[float] = None,
) -> Mesh2DQualityReport:
    """Independently reload a 2D ``.msh`` file and verify quality, conformance, and periodicity.

    Supports all linear and quadratic 2D Gmsh element types (``tri3``, ``quad4``,
    ``tri6``, ``quad9``, ``quad8``) using exact signed 2D in-plane Gauss-quadrature
    Jacobians (``det_2d = jacs[:, 0, 0] * jacs[:, 1, 1] - jacs[:, 0, 1] * jacs[:, 1, 0]``).
    """
    _check_gmsh()
    path = Path(msh_path)
    if not path.is_file():
        raise FileNotFoundError(f"Mesh file does not exist: {msh_path}")

    area_tol = _validate_opt_pos_float(area_tol_rel, "area_tol_rel")
    assert area_tol is not None
    per_tol_opt = _validate_opt_pos_float(periodicity_tol, "periodicity_tol")

    boundary_list = list(boundaries) if boundaries is not None else None
    has_periodic_bounds = bool(
        boundary_list
        and any(b.type == BoundaryType.PERIODIC and b.pair is not None for b in boundary_list)
    )
    do_check_periodicity = (
        bool(check_periodicity)
        if check_periodicity is not None
        else has_periodic_bounds
    )
    if do_check_periodicity and not boundary_list:
        raise ValueError("boundaries must be provided when check_periodicity=True.")

    rve_area = 0.0
    rve_extent = 1.0
    if boundary_list:
        from fiber_matrix.generation.shaped_packing_2d import (
            _boundary_polygon_vertices,
            _compute_rve_area,
        )

        rve_verts = _boundary_polygon_vertices(boundary_list)
        rve_area = float(_compute_rve_area(boundary_list))
        rve_extent = float(
            np.linalg.norm(np.max(rve_verts, axis=0) - np.min(rve_verts, axis=0))
        )

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.open(str(path))

        node_tags, coords_flat, _ = gmsh.model.mesh.getNodes()
        num_nodes = int(len(node_tags))
        if num_nodes > 0:
            ntags_arr = np.asarray(node_tags, dtype=np.int64)
            coords_arr = np.asarray(coords_flat, dtype=np.float64).reshape(-1, 3)[:, :2]
            order = np.argsort(ntags_arr)
            ntags_sorted = ntags_arr[order]
            coords_sorted = coords_arr[order]
        else:
            ntags_sorted = np.empty((0,), dtype=np.int64)
            coords_sorted = np.empty((0, 2), dtype=np.float64)

        if not boundary_list and num_nodes > 0:
            rve_extent = max(
                float(
                    np.linalg.norm(
                        np.max(coords_sorted, axis=0) - np.min(coords_sorted, axis=0)
                    )
                ),
                1e-12,
            )

        raw_phys = gmsh.model.getPhysicalGroups()
        physical_groups = tuple(
            (int(dim), gmsh.model.getPhysicalName(dim, tag)) for dim, tag in raw_phys
        )

        surf_group_entities: Dict[str, Set[int]] = {}
        for dim, tag in raw_phys:
            if int(dim) != 2:
                continue
            name = gmsh.model.getPhysicalName(dim, tag)
            ents = gmsh.model.getEntitiesForPhysicalGroup(2, tag)
            surf_group_entities.setdefault(name, set()).update(int(e) for e in ents)

        zt_tol = 1e-12 * max(rve_extent, 1e-12)
        cohesive_groups: Set[str] = set()
        for gname, ents in surf_group_entities.items():
            if _is_cohesive_group_2d(gname) or (
                bool(ents)
                and all(
                    _is_zero_thickness_quad4_entity_2d(
                        et, ntags_sorted, coords_sorted, zt_tol
                    )
                    for et in ents
                )
            ):
                cohesive_groups.add(gname)

        cohesive_entities: Set[int] = set()
        for cg in cohesive_groups:
            cohesive_entities.update(surf_group_entities[cg])

        # Map non-cohesive 2D entities -> bulk phase name
        entity_to_bulk: Dict[int, List[str]] = {}
        for gname, ents in sorted(surf_group_entities.items()):
            if gname in cohesive_groups:
                continue
            for etag in ents:
                entity_to_bulk.setdefault(etag, []).append(gname)

        # If mesh has no 2D physical groups at all, treat all 2D entities as "Matrix"
        if not surf_group_entities:
            for _, stag in gmsh.model.getEntities(2):
                entity_to_bulk[int(stag)] = ["Matrix"]

        phase_surface_tags: Dict[str, List[int]] = {}
        unassigned_2d_elements = 0
        cohesive_element_count = 0
        # Per-phase edge records: list of (sorted_all_edge_nodes, sorted_primary_corners)
        phase_edges: Dict[str, List[Tuple[Tuple[int, ...], Tuple[int, int]]]] = {}

        for _, stag in gmsh.model.getEntities(2):
            istag = int(stag)
            etypes, etags_list, enodes_list = gmsh.model.mesh.getElements(2, istag)
            if istag in cohesive_entities and istag not in entity_to_bulk:
                for etags in etags_list:
                    cohesive_element_count += int(len(etags))
                continue

            assigned = entity_to_bulk.get(istag, [])
            if len(assigned) != 1:
                for etags in etags_list:
                    unassigned_2d_elements += int(len(etags))
                continue

            pname = assigned[0]
            phase_surface_tags.setdefault(pname, []).append(istag)
            p_edge_list = phase_edges.setdefault(pname, [])

            for et, etags, enodes in zip(etypes, etags_list, enodes_list):
                iet = int(et)
                n_el = int(len(etags))
                if n_el == 0:
                    continue
                if iet not in _ELEMENT_2D_EDGES:
                    unassigned_2d_elements += n_el
                    continue
                edge_defs = _ELEMENT_2D_EDGES[iet]
                n_per_el = len(enodes) // n_el
                conn = np.searchsorted(
                    ntags_sorted,
                    np.asarray(enodes, dtype=np.int64).reshape(n_el, n_per_el),
                )
                for all_loc, prim_loc in edge_defs:
                    all_cols = conn[:, list(all_loc)]
                    prim_cols = conn[:, list(prim_loc)]
                    all_sorted = np.sort(all_cols, axis=1)
                    prim_sorted = np.sort(prim_cols, axis=1)
                    for row_a, row_p in zip(all_sorted, prim_sorted):
                        p_edge_list.append(
                            (
                                tuple(int(x) for x in row_a),
                                (int(row_p[0]), int(row_p[1])),
                            )
                        )

        metrics = compute_gmsh_2d_surface_metrics(phase_surface_tags)
    finally:
        if gmsh.isInitialized():
            gmsh.finalize()

    phase_areas: Dict[str, float] = metrics["phase_areas"]
    matrix_area = float(phase_areas.get("Matrix", 0.0))
    interphase_area = float(
        sum(v for k, v in phase_areas.items() if _is_interphase_group_2d(k))
    )
    inclusion_area = float(
        sum(
            v
            for k, v in phase_areas.items()
            if k != "Matrix" and not _is_interphase_group_2d(k)
        )
    )
    total_area = matrix_area + inclusion_area + interphase_area

    if rve_area <= 0.0:
        rve_area = total_area

    has_void_pg = any(dim == 1 and name == "VoidBoundary" for dim, name in physical_groups)
    has_split_defect_pg = any(
        name.startswith("Debond_") or name.startswith("Microcrack_")
        for _, name in physical_groups
    )
    if has_voids is not None:
        eff_has_voids = bool(has_voids)
    else:
        eff_has_voids = bool(
            has_void_pg or (rve_area > 0.0 and total_area < rve_area * (1.0 - 5e-4))
        )

    void_area = max(0.0, rve_area - total_area) if eff_has_voids else 0.0
    inc_af = inclusion_area / rve_area if rve_area > 0.0 else 0.0
    void_af = void_area / rve_area if rve_area > 0.0 else 0.0

    # Topological conformance across internal edges and phase interfaces
    non_conformal_edges = 0
    phase_bnd_edges: List[Tuple[Tuple[int, ...], Tuple[int, int]]] = []
    for pname, elist in phase_edges.items():
        all_counts: Dict[Tuple[int, ...], int] = {}
        prim_to_all: Dict[Tuple[int, int], Set[Tuple[int, ...]]] = {}
        edge_prim_map: Dict[Tuple[int, ...], Tuple[int, int]] = {}
        for all_k, prim_k in elist:
            all_counts[all_k] = all_counts.get(all_k, 0) + 1
            edge_prim_map[all_k] = prim_k
            prim_to_all.setdefault(prim_k, set()).add(all_k)
        # Any primary corner pair with >1 distinct full-edge node tuple has mid-edge mismatch
        for prim_k, full_set in prim_to_all.items():
            if len(full_set) > 1:
                non_conformal_edges += len(full_set) - 1
        for all_k, cnt in all_counts.items():
            if cnt == 1:
                phase_bnd_edges.append((all_k, edge_prim_map[all_k]))
            elif cnt > 2:
                non_conformal_edges += cnt - 2

    cross_counts: Dict[Tuple[int, ...], int] = {}
    cross_prim_map: Dict[Tuple[int, ...], Tuple[int, int]] = {}
    cross_prim_to_all: Dict[Tuple[int, int], Set[Tuple[int, ...]]] = {}
    for all_k, prim_k in phase_bnd_edges:
        cross_counts[all_k] = cross_counts.get(all_k, 0) + 1
        cross_prim_map[all_k] = prim_k
        cross_prim_to_all.setdefault(prim_k, set()).add(all_k)

    if not cohesive_groups and not has_split_defect_pg:
        for prim_k, full_set in cross_prim_to_all.items():
            if len(full_set) > 1:
                non_conformal_edges += len(full_set) - 1

    shared_interface_edge_count = int(sum(1 for c in cross_counts.values() if c == 2))
    non_conformal_edges += int(sum(c - 2 for c in cross_counts.values() if c > 2))

    exterior_edges = [
        (all_k, cross_prim_map[all_k]) for all_k, c in cross_counts.items() if c == 1
    ]

    # Closed 1-manifold loop check on exterior + void boundary primary corners (every vertex has even degree >= 2)
    if exterior_edges:
        v_deg: Dict[int, int] = {}
        for _, (u0, u1) in exterior_edges:
            v_deg[u0] = v_deg.get(u0, 0) + 1
            v_deg[u1] = v_deg.get(u1, 0) + 1
        bad_verts = sum(1 for deg in v_deg.values() if deg < 2 or (deg % 2) != 0)
        non_conformal_edges += bad_verts

    # Check that off-boundary single-sided edges only exist when voids, cohesive zones, or split cracks/debonds exist
    if (
        boundary_list
        and exterior_edges
        and not eff_has_voids
        and not cohesive_groups
        and not has_split_defect_pg
    ):
        ext_tol = max(rve_extent * 1e-4, 1e-12)
        off_bnd = 0
        for _, (u0, u1) in exterior_edges:
            p0 = coords_sorted[u0]
            p1 = coords_sorted[u1]
            on_any = any(
                b.get_distance_to_fiber(p0) <= ext_tol
                and b.get_distance_to_fiber(p1) <= ext_tol
                for b in boundary_list
            )
            if not on_any:
                off_bnd += 1
        non_conformal_edges += off_bnd

    num_nonempty_phases = sum(1 for k, v in phase_areas.items() if v > 0.0)
    if num_nonempty_phases >= 2 and not cohesive_groups:
        conformal_interface = bool(
            (shared_interface_edge_count > 0 or eff_has_voids)
            and non_conformal_edges == 0
        )
    else:
        conformal_interface = bool(non_conformal_edges == 0)

    if boundary_list and rve_area > 0.0:
        if eff_has_voids:
            area_ok = bool(0.0 < total_area <= rve_area * (1.0 + area_tol))
        else:
            area_ok = bool(abs(total_area - rve_area) / rve_area <= area_tol)
    else:
        area_ok = True

    # Bidirectional KDTree 1D periodic verification across all boundary nodes (including quadratic mid-edge nodes)
    periodic_max_discrepancies: Dict[str, float] = {}
    if do_check_periodicity and boundary_list:
        periodicity_checked = True
        periodicity_passed = True
        bnd_tol = max(rve_extent * 1e-5, 1e-12)
        per_tol = per_tol_opt if per_tol_opt is not None else max(rve_extent * 1e-5, 1e-12)

        ext_all_node_ids = sorted({nid for all_k, _ in exterior_edges for nid in all_k})
        ext_coords = (
            coords_sorted[ext_all_node_ids]
            if ext_all_node_ids
            else np.empty((0, 2), dtype=np.float64)
        )

        for b in boundary_list:
            if b.type == BoundaryType.PERIODIC and b.pair is not None and b.index < b.pair.index:
                label = f"b{b.index}_b{b.pair.index}"
                if len(ext_coords) == 0:
                    periodic_max_discrepancies[label] = math.inf
                    periodicity_passed = False
                    continue

                sec_mask = np.array(
                    [b.get_distance_to_fiber(pt) <= bnd_tol for pt in ext_coords],
                    dtype=bool,
                )
                pri_mask = np.array(
                    [b.pair.get_distance_to_fiber(pt) <= bnd_tol for pt in ext_coords],
                    dtype=bool,
                )
                sec_pts = ext_coords[sec_mask]
                pri_pts = ext_coords[pri_mask]
                if len(sec_pts) == 0 or len(pri_pts) == 0:
                    periodic_max_discrepancies[label] = math.inf
                    periodicity_passed = False
                    continue

                trans = 0.5 * (b.points[0] + b.points[1]) - 0.5 * (
                    b.pair.points[0] + b.pair.points[1]
                )
                d_fwd, _ = KDTree(sec_pts).query(pri_pts + trans[np.newaxis, :], k=1)
                d_bwd, _ = KDTree(pri_pts).query(sec_pts - trans[np.newaxis, :], k=1)
                disc = max(float(np.max(d_fwd)), float(np.max(d_bwd)))
                periodic_max_discrepancies[label] = disc
                if len(sec_pts) != len(pri_pts) or disc > per_tol:
                    periodicity_passed = False
    else:
        periodicity_checked = False
        periodicity_passed = True

    num_elements = int(metrics["num_elements"])
    inverted_count = int(metrics["inverted_element_count"])
    min_jac = float(metrics["min_jacobian"])

    passed = bool(
        num_elements > 0
        and unassigned_2d_elements == 0
        and inverted_count == 0
        and min_jac > 0.0
        and conformal_interface
        and area_ok
        and (periodicity_passed if periodicity_checked else True)
    )

    return Mesh2DQualityReport(
        passed=passed,
        num_nodes=int(metrics["num_nodes"]),
        num_elements=num_elements,
        element_order=int(metrics["element_order"]),
        element_types=tuple(metrics["element_types"]),
        element_type_counts=dict(metrics["element_type_counts"]),
        matrix_area=matrix_area,
        inclusion_area=inclusion_area,
        fiber_area=inclusion_area,
        interphase_area=interphase_area,
        void_area=void_area,
        total_area=total_area,
        rve_area=rve_area,
        inclusion_area_fraction=inc_af,
        void_area_fraction=void_af,
        min_element_area=float(metrics["min_element_area"]),
        max_element_area=float(metrics["max_element_area"]),
        min_jacobian=min_jac,
        max_jacobian=float(metrics["max_jacobian"]),
        inverted_element_count=inverted_count,
        conformal_interface=conformal_interface,
        shared_interface_edge_count=shared_interface_edge_count,
        non_conformal_internal_edge_count=non_conformal_edges,
        physical_groups=physical_groups,
        periodicity_checked=periodicity_checked,
        periodicity_passed=periodicity_passed,
        periodic_max_discrepancies=periodic_max_discrepancies,
        cohesive_element_count=cohesive_element_count,
    )
