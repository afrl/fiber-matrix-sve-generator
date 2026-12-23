"""Systematic 2D and 3D mesh-refinement sequences and Richardson/GCI convergence analysis.

Provides:
- :class:`MeshRefinementLevel`: per-level mesh metadata, built-in geometric QoIs,
  and user callback QoIs.
- :class:`QoIConvergenceMetrics`: asymptotic observed order ``p`` (exact for both
  uniform and non-uniform refinement ratios), OLS log-log regression order,
  Richardson extrapolation, Roache Grid Convergence Index (GCI), asymptotic
  ratio, and regime classification.
- :class:`MeshConvergenceResult`: complete multi-level 2D/3D convergence study
  container with JSON-ready ``summary_dict()``.
- :func:`evaluate_convergence_metrics`: standalone analytical/numerical sequence
  convergence evaluator.
- :func:`run_mesh_convergence`: fixed-microstructure systematic mesh refinement
  runner supporting all solved 2D and 3D RVE classes as well as custom mesh
  builder callables and user scalar/dictionary callbacks.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace as _dc_replace
import inspect
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import numpy as np
from scipy.optimize import brentq

try:
    import gmsh

    _gmsh_import_error: Optional[BaseException] = None
except (ImportError, OSError) as exc:  # pragma: no cover - environment dependent
    gmsh = None
    _gmsh_import_error = exc

from fiber_matrix.meshing.mesh_controls import (
    MeshControls,
    _ELEMENT_2D_EDGES,
    _ELEMENT_3D_FACES,
)
from fiber_matrix.models.boundary import BoundaryType


# 3-point Gauss-Legendre on [-1, 1] for exact quadratic curve/surface interface integration
_GL3_XI, _GL3_W = np.polynomial.legendre.leggauss(3)


@dataclass(frozen=True)
class MeshRefinementLevel:
    """Single mesh-refinement level record within a convergence study."""

    level_index: int
    nominal_h: float
    effective_h: float
    msh_path: str
    vtk_path: str
    num_nodes: int
    num_elements: int
    element_order: int
    element_types: Tuple[int, ...]
    mesh_result: Any
    builtin_qois: Dict[str, float]
    callback_qois: Dict[str, float]


@dataclass(frozen=True)
class QoIConvergenceMetrics:
    """Grid-convergence metrics for a single scalar Quantity of Interest (QoI)."""

    name: str
    h_values: Tuple[float, ...]
    values: Tuple[float, ...]
    step_differences: Tuple[float, ...]
    relative_errors: Tuple[float, ...]
    refinement_ratios: Tuple[float, ...]
    observed_order: Optional[float]
    regression_order: Optional[float]
    richardson_extrapolated: Optional[float]
    gci_fine: Optional[float]
    gci_coarse: Optional[float]
    asymptotic_ratio: Optional[float]
    convergence_regime: str

    def to_dict(self) -> Dict[str, Any]:
        """Serialize convergence metrics to a plain JSON-compatible dictionary."""
        return {
            "name": self.name,
            "h_values": list(self.h_values),
            "values": list(self.values),
            "step_differences": list(self.step_differences),
            "relative_errors": list(self.relative_errors),
            "refinement_ratios": list(self.refinement_ratios),
            "observed_order": self.observed_order,
            "regression_order": self.regression_order,
            "richardson_extrapolated": self.richardson_extrapolated,
            "gci_fine": self.gci_fine,
            "gci_coarse": self.gci_coarse,
            "asymptotic_ratio": self.asymptotic_ratio,
            "convergence_regime": self.convergence_regime,
        }


@dataclass(frozen=True)
class MeshConvergenceResult:
    """Complete result of a 2D or 3D systematic mesh-refinement convergence study."""

    dimension: int
    levels: Tuple[MeshRefinementLevel, ...]
    qoi_metrics: Dict[str, QoIConvergenceMetrics]

    def summary_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable summary of all refinement levels and QoI metrics."""
        return {
            "dimension": self.dimension,
            "num_levels": len(self.levels),
            "levels": [
                {
                    "level_index": lvl.level_index,
                    "nominal_h": lvl.nominal_h,
                    "effective_h": lvl.effective_h,
                    "msh_path": lvl.msh_path,
                    "vtk_path": lvl.vtk_path,
                    "num_nodes": lvl.num_nodes,
                    "num_elements": lvl.num_elements,
                    "element_order": lvl.element_order,
                    "element_types": list(lvl.element_types),
                    "builtin_qois": dict(lvl.builtin_qois),
                    "callback_qois": dict(lvl.callback_qois),
                }
                for lvl in self.levels
            ],
            "qoi_metrics": {
                k: v.to_dict() for k, v in self.qoi_metrics.items()
            },
        }


def _ols_slope(x: np.ndarray, y: np.ndarray) -> Optional[float]:
    if x.size < 2:
        return None
    xm = float(np.mean(x))
    ym = float(np.mean(y))
    dx = x - xm
    denom = float(np.sum(dx * dx))
    if denom <= 1e-30:
        return None
    return float(np.sum(dx * (y - ym)) / denom)


def _solve_nonuniform_observed_order(
    r_cm: float, r_mf: float, rho: float
) -> float:
    """Solve ``r_mf^p * (r_cm^p - 1) / (r_mf^p - 1) = rho`` for ``p > 0``."""
    if abs(r_cm - r_mf) <= 1e-9 * r_mf:
        return math.log(rho) / math.log(r_mf)

    def _func(p: float) -> float:
        rmf_p = math.pow(r_mf, p)
        rcm_p = math.pow(r_cm, p)
        denom = rmf_p - 1.0
        if denom <= 0.0:
            return (math.log(r_cm) / math.log(r_mf)) - rho
        return rmf_p * (rcm_p - 1.0) / denom - rho

    p_lo = 1e-6
    while p_lo > 1e-13 and _func(p_lo) >= 0.0:
        p_lo *= 0.1

    p_hi = 64.0
    while p_hi < 512.0:
        try:
            f_hi = _func(p_hi)
        except OverflowError:
            f_hi = math.inf
        if f_hi >= 0.0:
            break
        p_hi *= 2.0

    f_lo = _func(p_lo)
    try:
        f_hi = _func(p_hi)
    except OverflowError:
        # Narrow p_hi down until finite and >= 0
        lo_b, hi_b = p_lo, p_hi
        for _ in range(40):
            mid_b = 0.5 * (lo_b + hi_b)
            try:
                fm = _func(mid_b)
                if math.isfinite(fm):
                    if fm >= 0.0:
                        hi_b = mid_b
                    else:
                        lo_b = mid_b
                else:
                    hi_b = mid_b
            except OverflowError:
                hi_b = mid_b
        p_lo, p_hi = lo_b, hi_b
        f_lo = _func(p_lo)
        f_hi = _func(p_hi)

    if f_lo >= 0.0:
        return p_lo
    if f_hi <= 0.0:
        return p_hi
    return float(brentq(_func, p_lo, p_hi, xtol=1e-14, rtol=1e-14, maxiter=200))


def evaluate_convergence_metrics(
    h_values: Sequence[float],
    values: Sequence[float],
    *,
    name: str = "qoi",
    safety_factor: float = 1.25,
    assumed_order: Optional[float] = None,
) -> QoIConvergenceMetrics:
    """Evaluate asymptotic order, Richardson extrapolation, and Roache GCI on a refinement sequence.

    Parameters
    ----------
    h_values : Sequence[float]
        Characteristic mesh sizes (strictly positive, finite, and distinct).
        Automatically ordered coarse-to-fine (descending ``h``) if needed.
    values : Sequence[float]
        Corresponding scalar QoI values at each mesh size.
    name : str, optional
        Identifier for the QoI. Default ``"qoi"``.
    safety_factor : float, optional
        Roache GCI safety factor :math:`F_s`. Default ``1.25``.
    assumed_order : float, optional
        Optional formal order override used for Richardson extrapolation and GCI.
    """
    if not isinstance(name, str) or not name.strip():
        raise ValueError("name must be a non-empty string.")
    if isinstance(safety_factor, bool) or not math.isfinite(float(safety_factor)) or float(safety_factor) <= 0.0:
        raise ValueError(
            f"safety_factor must be strictly positive and finite, got {safety_factor!r}."
        )
    fs = float(safety_factor)

    p_assumed: Optional[float] = None
    if assumed_order is not None:
        if isinstance(assumed_order, bool) or not math.isfinite(float(assumed_order)) or float(assumed_order) <= 0.0:
            raise ValueError(
                f"assumed_order must be strictly positive and finite, got {assumed_order!r}."
            )
        p_assumed = float(assumed_order)

    if len(h_values) != len(values):
        raise ValueError(
            f"h_values ({len(h_values)}) and values ({len(values)}) must have equal length."
        )
    m = len(h_values)
    if m < 1:
        raise ValueError("h_values and values must contain at least 1 level.")

    parsed_pairs: List[Tuple[float, float]] = []
    for raw_h, raw_v in zip(h_values, values):
        if isinstance(raw_h, bool) or isinstance(raw_v, bool):
            raise ValueError("h_values and values cannot contain booleans.")
        fh = float(raw_h)
        fv = float(raw_v)
        if not math.isfinite(fh) or fh <= 0.0:
            raise ValueError(
                f"All h_values must be strictly positive and finite, got {raw_h!r}."
            )
        if not math.isfinite(fv):
            raise ValueError(f"All values must be finite, got {raw_v!r}.")
        parsed_pairs.append((fh, fv))

    # Sort descending by h (coarse-to-fine canonical ordering)
    parsed_pairs.sort(key=lambda item: item[0], reverse=True)
    h_tuple = tuple(item[0] for item in parsed_pairs)
    v_tuple = tuple(item[1] for item in parsed_pairs)

    for k in range(1, m):
        if abs(h_tuple[k - 1] - h_tuple[k]) <= 1e-15 * h_tuple[k - 1]:
            raise ValueError(
                f"h_values must be strictly distinct, got duplicate sizes near {h_tuple[k]:.6g}."
            )

    step_diffs = tuple(v_tuple[k] - v_tuple[k - 1] for k in range(1, m))
    rel_errs = tuple(
        abs(v_tuple[k] - v_tuple[k - 1]) / max(abs(v_tuple[k]), 1e-15)
        for k in range(1, m)
    )
    ref_ratios = tuple(h_tuple[k - 1] / h_tuple[k] for k in range(1, m))

    if m < 3:
        rich_2: Optional[float] = None
        gci_f_2: Optional[float] = None
        if m == 2 and p_assumed is not None:
            r_mf = ref_ratios[0]
            denom = math.pow(r_mf, p_assumed) - 1.0
            if denom > 0.0:
                f_m, f_f = v_tuple[0], v_tuple[1]
                rich_2 = f_f + (f_f - f_m) / denom
                gci_f_2 = fs * abs(f_f - f_m) / (max(abs(f_f), 1e-15) * denom)
        return QoIConvergenceMetrics(
            name=name,
            h_values=h_tuple,
            values=v_tuple,
            step_differences=step_diffs,
            relative_errors=rel_errs,
            refinement_ratios=ref_ratios,
            observed_order=None,
            regression_order=None,
            richardson_extrapolated=rich_2,
            gci_fine=gci_f_2,
            gci_coarse=None,
            asymptotic_ratio=None,
            convergence_regime="insufficient_levels",
        )

    h_c, h_m, h_f = h_tuple[-3], h_tuple[-2], h_tuple[-1]
    f_c, f_m, f_f = v_tuple[-3], v_tuple[-2], v_tuple[-1]
    r_cm = h_c / h_m
    r_mf = h_m / h_f

    exact_tol = 1e-15 * max(1.0, abs(f_f), abs(f_m), abs(f_c))
    d_cm = f_c - f_m
    d_mf = f_m - f_f

    observed_order: Optional[float] = None
    richardson: Optional[float] = None
    gci_fine: Optional[float] = None
    gci_coarse: Optional[float] = None
    asymptotic_ratio: Optional[float] = None

    if abs(d_mf) <= exact_tol and abs(d_cm) <= exact_tol:
        regime = "converged_exact"
        richardson = f_f
        gci_fine = 0.0
        gci_coarse = 0.0
        asymptotic_ratio = 1.0
    elif d_cm * d_mf > 0.0:
        rho = d_cm / d_mf
        lim_zero = math.log(r_cm) / math.log(r_mf)
        if rho <= lim_zero * (1.0 + 1e-12):
            regime = "divergent"
            p_eff = p_assumed
        else:
            regime = "monotonic_converging"
            observed_order = _solve_nonuniform_observed_order(r_cm, r_mf, rho)
            p_eff = p_assumed if p_assumed is not None else observed_order

        if p_eff is not None:
            denom_mf = math.pow(r_mf, p_eff) - 1.0
            denom_cm = math.pow(r_cm, p_eff) - 1.0
            if denom_mf > 0.0 and denom_cm > 0.0:
                richardson = f_f + (f_f - f_m) / denom_mf
                scale_f = max(abs(f_f), 1e-15)
                scale_m = max(abs(f_m), 1e-15)
                gci_fine = fs * abs(f_f - f_m) / (scale_f * denom_mf)
                gci_coarse = fs * abs(f_m - f_c) / (scale_m * denom_cm)
                if gci_fine > 0.0:
                    asymptotic_ratio = (
                        gci_coarse / (math.pow(r_mf, p_eff) * gci_fine)
                    ) * (scale_m / scale_f)
                else:
                    asymptotic_ratio = 1.0
    else:
        regime = "oscillatory"
        if p_assumed is not None:
            denom_mf = math.pow(r_mf, p_assumed) - 1.0
            denom_cm = math.pow(r_cm, p_assumed) - 1.0
            if denom_mf > 0.0 and denom_cm > 0.0:
                richardson = f_f + (f_f - f_m) / denom_mf
                scale_f = max(abs(f_f), 1e-15)
                scale_m = max(abs(f_m), 1e-15)
                gci_fine = fs * abs(f_f - f_m) / (scale_f * denom_mf)
                gci_coarse = fs * abs(f_m - f_c) / (scale_m * denom_cm)
                if gci_fine > 0.0:
                    asymptotic_ratio = (
                        gci_coarse / (math.pow(r_mf, p_assumed) * gci_fine)
                    ) * (scale_m / scale_f)

    # Compute OLS log-log regression_order
    regression_order: Optional[float] = None
    h_arr = np.asarray(h_tuple, dtype=np.float64)
    v_arr = np.asarray(v_tuple, dtype=np.float64)
    if richardson is not None:
        f_ref = float(richardson)
        err_tol = 1e-15 * max(1.0, abs(f_ref))
        errs = np.abs(v_arr - f_ref)
        mask = errs > err_tol
        if int(np.sum(mask)) >= 2:
            regression_order = _ols_slope(np.log(h_arr[mask]), np.log(errs[mask]))
    else:
        diffs_abs = np.abs(np.asarray(step_diffs, dtype=np.float64))
        mask_d = diffs_abs > 1e-15
        if int(np.sum(mask_d)) >= 2:
            h_mid = np.sqrt(h_arr[:-1] * h_arr[1:])
            regression_order = _ols_slope(
                np.log(h_mid[mask_d]), np.log(diffs_abs[mask_d])
            )

    return QoIConvergenceMetrics(
        name=name,
        h_values=h_tuple,
        values=v_tuple,
        step_differences=step_diffs,
        relative_errors=rel_errs,
        refinement_ratios=ref_ratios,
        observed_order=observed_order,
        regression_order=regression_order,
        richardson_extrapolated=richardson,
        gci_fine=gci_fine,
        gci_coarse=gci_coarse,
        asymptotic_ratio=asymptotic_ratio,
        convergence_regime=regime,
    )


# ---------------------------------------------------------------------------
# Interface Measure & Built-In QoI Extraction from Generated Meshes
# ---------------------------------------------------------------------------


def _quad_edge_lengths_2d(coords: np.ndarray, edge_conn: np.ndarray) -> float:
    """Exact arc length of 2-node linear or 3-node quadratic 2D edges."""
    if edge_conn.shape[0] == 0:
        return 0.0
    if edge_conn.shape[1] == 2:
        d = coords[edge_conn[:, 1]] - coords[edge_conn[:, 0]]
        return float(np.sum(np.linalg.norm(d, axis=1)))
    # 3-node quadratic edge (p0 at -1, p1 at +1, p2 at 0)
    p0 = coords[edge_conn[:, 0]]
    p1 = coords[edge_conn[:, 1]]
    pm = coords[edge_conn[:, 2]]
    total = 0.0
    for xi, w in zip(_GL3_XI, _GL3_W):
        dn0 = xi - 0.5
        dn1 = xi + 0.5
        dnm = -2.0 * xi
        tang = dn0 * p0 + dn1 * p1 + dnm * pm
        total += float(w) * float(np.sum(np.linalg.norm(tang, axis=1)))
    return total


def _tri6_surface_areas_3d(coords: np.ndarray, tri6: np.ndarray) -> float:
    """3-point Hammer quadrature surface area for 6-node quadratic 3D triangles."""
    if tri6.shape[0] == 0:
        return 0.0
    # 3-point degree-2 triangle rule on (u, v) in [0, 1] with weight sum = 0.5
    pts_uv = ((1.0 / 6.0, 1.0 / 6.0), (2.0 / 3.0, 1.0 / 6.0), (1.0 / 6.0, 2.0 / 3.0))
    w_tri = 1.0 / 6.0
    c = coords[tri6]  # (K, 6, 3), order: 0=(0,0), 1=(1,0), 2=(0,1), 3=(0.5,0), 4=(0.5,0.5), 5=(0,0.5)
    total = 0.0
    for u, v in pts_uv:
        l0 = 1.0 - u - v
        # dN/du and dN/dv for standard Gmsh tri6
        dnu = np.array([-(4.0 * l0 - 1.0), 4.0 * u - 1.0, 0.0, 4.0 * (l0 - u), 4.0 * v, -4.0 * v])
        dnv = np.array([-(4.0 * l0 - 1.0), 0.0, 4.0 * v - 1.0, -4.0 * u, 4.0 * u, 4.0 * (l0 - v)])
        ru = np.einsum("m,kmd->kd", dnu, c)
        rv = np.einsum("m,kmd->kd", dnv, c)
        total += w_tri * float(np.sum(np.linalg.norm(np.cross(ru, rv), axis=1)))
    return total


def _compute_mesh_interface_and_fallback_stats(
    msh_path: str,
    dimension: int,
    boundaries_2d: Optional[Sequence[Any]] = None,
    domain_3d: Optional[Any] = None,
) -> Dict[str, Any]:
    """Read ``.msh`` once to compute exact internal interface/void-wall measure and element metadata."""
    if gmsh is None or not Path(msh_path).is_file():
        return {
            "interface_measure": 0.0,
            "num_nodes": 0,
            "num_elements": 0,
            "element_order": 1,
            "element_types": (),
            "min_jacobian": 0.0,
        }

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.open(str(msh_path))
        ntags, coords_flat, _ = gmsh.model.mesh.getNodes()
        num_nodes = int(len(ntags))
        if num_nodes == 0:
            return {
                "interface_measure": 0.0,
                "num_nodes": 0,
                "num_elements": 0,
                "element_order": 1,
                "element_types": (),
                "min_jacobian": 0.0,
            }
        ntags_arr = np.asarray(ntags, dtype=np.int64)
        coords_3d = np.asarray(coords_flat, dtype=np.float64).reshape(-1, 3)
        order = np.argsort(ntags_arr)
        ntags_s = ntags_arr[order]
        coords_s = coords_3d[order]

        raw_pgs = gmsh.model.getPhysicalGroups(dimension)
        ent_to_phase: Dict[int, str] = {}
        for _, ptag in raw_pgs:
            gname = gmsh.model.getPhysicalName(dimension, ptag)
            if gname.startswith("Cohesive_"):
                continue
            for ent in gmsh.model.getEntitiesForPhysicalGroup(dimension, ptag):
                ent_to_phase[int(ent)] = gname

        if not ent_to_phase:
            for _, ent in gmsh.model.getEntities(dimension):
                ent_to_phase[int(ent)] = "Matrix"

        etypes_seen: Set[int] = set()
        num_elements = 0
        max_order = 1

        if dimension == 2:
            coords_2d = coords_s[:, :2]
            extent_2d = max(
                float(np.linalg.norm(np.max(coords_2d, axis=0) - np.min(coords_2d, axis=0))),
                1e-12,
            )
            ext_tol = max(1e-4 * extent_2d, 1e-12)
            # Collect per-phase boundary edges preserving ordered nodes (c0, c1[, mid])
            phase_edge_map: Dict[str, Dict[Tuple[int, ...], Tuple[int, ...]]] = {}
            phase_edge_cnt: Dict[str, Dict[Tuple[int, ...], int]] = {}
            for ent, pname in ent_to_phase.items():
                emap = phase_edge_map.setdefault(pname, {})
                ecnt = phase_edge_cnt.setdefault(pname, {})
                ets, etags_l, enodes_l = gmsh.model.mesh.getElements(2, ent)
                for et, etags, enodes in zip(ets, etags_l, enodes_l):
                    iet = int(et)
                    n_el = int(len(etags))
                    if n_el == 0 or iet not in _ELEMENT_2D_EDGES:
                        continue
                    etypes_seen.add(iet)
                    num_elements += n_el
                    if iet in (9, 10, 16):
                        max_order = 2
                    conn = np.searchsorted(
                        ntags_s,
                        np.asarray(enodes, dtype=np.int64).reshape(n_el, len(enodes) // n_el),
                    )
                    for all_loc, _ in _ELEMENT_2D_EDGES[iet]:
                        sub = conn[:, list(all_loc)]
                        s_sub = np.sort(sub, axis=1)
                        for row_raw, row_s in zip(sub, s_sub):
                            k_s = tuple(int(x) for x in row_s)
                            ecnt[k_s] = ecnt.get(k_s, 0) + 1
                            if k_s not in emap:
                                emap[k_s] = tuple(int(x) for x in row_raw)

            cross_cnt: Dict[Tuple[int, ...], int] = {}
            cross_raw: Dict[Tuple[int, ...], Tuple[int, ...]] = {}
            for pname, ecnt in phase_edge_cnt.items():
                emap = phase_edge_map[pname]
                for k_s, cnt in ecnt.items():
                    if cnt == 1:
                        cross_cnt[k_s] = cross_cnt.get(k_s, 0) + 1
                        cross_raw[k_s] = emap[k_s]

            iface_2: List[Tuple[int, ...]] = []
            iface_3: List[Tuple[int, ...]] = []
            for k_s, c in cross_cnt.items():
                raw_e = cross_raw[k_s]
                is_internal = c >= 2
                if not is_internal and boundaries_2d:
                    p0 = coords_2d[raw_e[0]]
                    p1 = coords_2d[raw_e[1]]
                    on_ext = any(
                        b.get_distance_to_fiber(p0) <= ext_tol
                        and b.get_distance_to_fiber(p1) <= ext_tol
                        for b in boundaries_2d
                    )
                    if not on_ext:
                        is_internal = True
                if is_internal:
                    if len(raw_e) == 2:
                        iface_2.append(raw_e)
                    elif len(raw_e) == 3:
                        iface_3.append(raw_e)

            iface_len = 0.0
            if iface_2:
                iface_len += _quad_edge_lengths_2d(
                    coords_2d, np.asarray(iface_2, dtype=np.int64)
                )
            if iface_3:
                iface_len += _quad_edge_lengths_2d(
                    coords_2d, np.asarray(iface_3, dtype=np.int64)
                )

            return {
                "interface_measure": float(iface_len),
                "num_nodes": num_nodes,
                "num_elements": num_elements,
                "element_order": max_order,
                "element_types": tuple(sorted(etypes_seen)),
                "min_jacobian": 0.0,
            }

        # 3D interface + internal void surface area
        extent_3d = max(
            float(np.linalg.norm(np.max(coords_s, axis=0) - np.min(coords_s, axis=0))),
            1e-12,
        )
        ext_tol_3d = max(1e-4 * extent_3d, 1e-12)
        phase_f_raw: Dict[str, Dict[Tuple[int, ...], Tuple[Tuple[int, ...], Tuple[int, ...]]]] = {}
        phase_f_cnt: Dict[str, Dict[Tuple[int, ...], int]] = {}
        for ent, pname in ent_to_phase.items():
            fmap = phase_f_raw.setdefault(pname, {})
            fcnt = phase_f_cnt.setdefault(pname, {})
            ets, etags_l, enodes_l = gmsh.model.mesh.getElements(3, ent)
            for et, etags, enodes in zip(ets, etags_l, enodes_l):
                iet = int(et)
                n_el = int(len(etags))
                if n_el == 0 or iet not in _ELEMENT_3D_FACES:
                    continue
                etypes_seen.add(iet)
                num_elements += n_el
                if iet in (11, 12, 13, 14, 17, 18, 19):
                    max_order = 2
                conn = np.searchsorted(
                    ntags_s,
                    np.asarray(enodes, dtype=np.int64).reshape(n_el, len(enodes) // n_el),
                )
                for all_loc, prim_loc in _ELEMENT_3D_FACES[iet]:
                    sub_a = conn[:, list(all_loc)]
                    sub_p = conn[:, list(prim_loc)]
                    s_a = np.sort(sub_a, axis=1)
                    for row_a, row_p, row_sa in zip(sub_a, sub_p, s_a):
                        k_s = tuple(int(x) for x in row_sa)
                        fcnt[k_s] = fcnt.get(k_s, 0) + 1
                        if k_s not in fmap:
                            fmap[k_s] = (
                                tuple(int(x) for x in row_a),
                                tuple(int(x) for x in row_p),
                            )

        cross_fcnt: Dict[Tuple[int, ...], int] = {}
        cross_fraw: Dict[Tuple[int, ...], Tuple[Tuple[int, ...], Tuple[int, ...]]] = {}
        for pname, fcnt in phase_f_cnt.items():
            fmap = phase_f_raw[pname]
            for k_s, cnt in fcnt.items():
                if cnt == 1:
                    cross_fcnt[k_s] = cross_fcnt.get(k_s, 0) + 1
                    cross_fraw[k_s] = fmap[k_s]

        tri3_list: List[Tuple[int, int, int]] = []
        tri6_list: List[Tuple[int, ...]] = []
        for k_s, c in cross_fcnt.items():
            raw_a, cyc_p = cross_fraw[k_s]
            is_internal = c >= 2
            if not is_internal and domain_3d is not None and hasattr(domain_3d, "boundaries"):
                c_pts = coords_s[list(cyc_p)]
                on_box = any(
                    bool(np.all(np.abs(bface.get_signed_distance(c_pts)) <= ext_tol_3d))
                    for bface in domain_3d.boundaries
                )
                if not on_box:
                    is_internal = True
            if is_internal:
                if len(raw_a) == 6 and len(cyc_p) == 3:
                    # Reconstruct canonical tri6 [c0, c1, c2, m01, m12, m20] by midpoint proximity
                    c0, c1, c2 = cyc_p
                    mids = [n for n in raw_a if n not in cyc_p]
                    if len(mids) == 3:
                        mid_pts = coords_s[mids]
                        m01 = mids[int(np.argmin(np.linalg.norm(mid_pts - 0.5 * (coords_s[c0] + coords_s[c1]), axis=1)))]
                        m12 = mids[int(np.argmin(np.linalg.norm(mid_pts - 0.5 * (coords_s[c1] + coords_s[c2]), axis=1)))]
                        m20 = mids[int(np.argmin(np.linalg.norm(mid_pts - 0.5 * (coords_s[c2] + coords_s[c0]), axis=1)))]
                        tri6_list.append((c0, c1, c2, m01, m12, m20))
                        continue
                if len(cyc_p) == 3:
                    tri3_list.append((cyc_p[0], cyc_p[1], cyc_p[2]))
                elif len(cyc_p) == 4:
                    tri3_list.append((cyc_p[0], cyc_p[1], cyc_p[2]))
                    tri3_list.append((cyc_p[0], cyc_p[2], cyc_p[3]))

        iface_area = 0.0
        if tri3_list:
            t_arr = np.asarray(tri3_list, dtype=np.int64)
            p0 = coords_s[t_arr[:, 0]]
            p1 = coords_s[t_arr[:, 1]]
            p2 = coords_s[t_arr[:, 2]]
            iface_area += float(0.5 * np.sum(np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)))
        if tri6_list:
            iface_area += _tri6_surface_areas_3d(coords_s, np.asarray(tri6_list, dtype=np.int64))

        return {
            "interface_measure": float(iface_area),
            "num_nodes": num_nodes,
            "num_elements": num_elements,
            "element_order": max_order,
            "element_types": tuple(sorted(etypes_seen)),
            "min_jacobian": 0.0,
        }
    finally:
        if gmsh.isInitialized():
            gmsh.finalize()


def _extract_level_qois_and_info(
    *,
    mesh_result: Any,
    fallback_msh_path: str,
    fallback_vtk_path: str,
    dimension: int,
    boundaries_2d: Optional[Sequence[Any]],
    domain_3d: Optional[Any],
) -> Tuple[str, str, int, int, int, Tuple[int, ...], Dict[str, float]]:
    """Extract standardized level metadata and ``builtin_qois`` from any 2D/3D mesh result."""
    if isinstance(mesh_result, (str, Path)):
        msh_path = str(mesh_result)
        vtk_path = fallback_vtk_path
    else:
        msh_path = str(getattr(mesh_result, "msh_path", fallback_msh_path))
        vtk_path = str(getattr(mesh_result, "vtk_path", fallback_vtk_path))

    aux = _compute_mesh_interface_and_fallback_stats(
        msh_path, dimension, boundaries_2d=boundaries_2d, domain_3d=domain_3d
    )

    num_nodes = int(getattr(mesh_result, "num_nodes", aux["num_nodes"]))
    num_elements = int(getattr(mesh_result, "num_elements", aux["num_elements"]))
    elem_order = int(getattr(mesh_result, "element_order", aux["element_order"]))
    raw_ets = getattr(mesh_result, "element_types", aux["element_types"])
    elem_types = tuple(int(x) for x in raw_ets) if raw_ets is not None else tuple(aux["element_types"])

    if dimension == 2:
        mat_m = float(getattr(mesh_result, "matrix_area", 0.0))
        inc_m = float(
            getattr(
                mesh_result,
                "inclusion_area",
                getattr(mesh_result, "fiber_area", 0.0),
            )
        )
        inter_m = float(getattr(mesh_result, "interphase_area", 0.0))
        tot_m = float(
            getattr(mesh_result, "total_area", mat_m + inc_m + inter_m)
        )
        rve_m = float(getattr(mesh_result, "rve_area", tot_m))
        void_m = float(
            getattr(mesh_result, "void_area", max(0.0, rve_m - tot_m))
        )
        if rve_m <= 0.0:
            rve_m = tot_m + void_m
        inc_frac = float(
            getattr(
                mesh_result,
                "inclusion_area_fraction",
                getattr(
                    mesh_result,
                    "area_fraction",
                    getattr(
                        mesh_result,
                        "fiber_vf",
                        inc_m / rve_m if rve_m > 0.0 else 0.0,
                    ),
                ),
            )
        )
        void_frac = float(
            getattr(
                mesh_result,
                "void_area_fraction",
                getattr(
                    mesh_result,
                    "void_vf",
                    void_m / rve_m if rve_m > 0.0 else 0.0,
                ),
            )
        )
        min_jac = float(
            getattr(
                mesh_result,
                "min_jacobian",
                2.0 * float(getattr(mesh_result, "min_element_area", 0.0)),
            )
        )
    else:
        mat_m = float(getattr(mesh_result, "matrix_volume", 0.0))
        if hasattr(mesh_result, "inclusion_volume"):
            inc_m = float(mesh_result.inclusion_volume)
        elif hasattr(mesh_result, "cylinder_volume") or hasattr(mesh_result, "particle_volume"):
            inc_m = float(getattr(mesh_result, "cylinder_volume", 0.0)) + float(
                getattr(mesh_result, "particle_volume", 0.0)
            )
        else:
            inc_m = float(getattr(mesh_result, "fiber_volume", 0.0))
        inter_m = float(
            getattr(
                mesh_result,
                "interphase_volume",
                getattr(mesh_result, "interply_volume", 0.0),
            )
        )
        tot_m = float(
            getattr(mesh_result, "total_volume", mat_m + inc_m + inter_m)
        )
        void_m = float(getattr(mesh_result, "void_volume", 0.0))
        dom_m = (
            float(domain_3d.volume)
            if (domain_3d is not None and getattr(domain_3d, "volume", 0.0) > 0.0)
            else (tot_m + void_m)
        )
        inc_frac = float(
            getattr(
                mesh_result,
                "effective_inclusion_vf",
                inc_m / dom_m if dom_m > 0.0 else 0.0,
            )
        )
        void_frac = float(
            getattr(
                mesh_result,
                "void_volume_fraction",
                void_m / dom_m if dom_m > 0.0 else 0.0,
            )
        )
        raw_min_j = float(getattr(mesh_result, "min_jacobian", 0.0))
        if raw_min_j == 0.0 and hasattr(mesh_result, "min_element_volume"):
            raw_min_j = 6.0 * float(getattr(mesh_result, "min_element_volume", 0.0))
        min_jac = raw_min_j

    builtin_qois = {
        "inclusion_fraction": float(inc_frac),
        "void_fraction": float(void_frac),
        "total_measure": float(tot_m),
        "inclusion_measure": float(inc_m),
        "matrix_measure": float(mat_m),
        "interface_measure": float(aux["interface_measure"]),
        "min_jacobian": float(min_jac),
        "num_elements": float(num_elements),
        "num_nodes": float(num_nodes),
    }
    return msh_path, vtk_path, num_nodes, num_elements, elem_order, elem_types, builtin_qois


def _infer_rve_dimension_and_extent(
    rve_or_builder: Any,
    dimension_override: Optional[int],
    mesh_kwargs: Mapping[str, Any],
) -> Tuple[int, float, Optional[Sequence[Any]], Optional[Any]]:
    """Infer ``(dimension, characteristic_span, boundaries_2d, domain_3d)`` for an RVE or callable."""
    cls_name = type(rve_or_builder).__name__

    if callable(rve_or_builder) and not hasattr(rve_or_builder, "create_mesh"):
        dim = int(dimension_override) if dimension_override is not None else 2
        if dim not in (2, 3):
            raise ValueError(f"dimension must be 2 or 3, got {dim}.")
        return dim, 1.0, None, None

    if cls_name == "FiberRVE":
        has_3d_hint = bool(
            dimension_override == 3
            or getattr(rve_or_builder, "voids_3d", None)
            or "thickness" in mesh_kwargs
            or "z_layers" in mesh_kwargs
            or "periodic_z" in mesh_kwargs
        )
        dim = int(dimension_override) if dimension_override is not None else (3 if has_3d_hint else 2)
        if dim not in (2, 3):
            raise ValueError(f"dimension must be 2 or 3, got {dim}.")
        bounds = list(getattr(rve_or_builder, "boundaries", []))
        if not bounds:
            raise ValueError("FiberRVE boundaries must be initialized before run_mesh_convergence().")
        bpts = np.vstack([np.asarray(b.points, dtype=np.float64) for b in bounds])
        span_xy = float(np.max(np.max(bpts, axis=0) - np.min(bpts, axis=0)))
        if dim == 3:
            from fiber_matrix.models.void_3d import PrismDomain3D

            thick = float(
                mesh_kwargs.get(
                    "thickness",
                    rve_or_builder.rve_dims[0] if getattr(rve_or_builder, "rve_dims", None) else span_xy,
                )
            )
            per_z = bool(mesh_kwargs.get("periodic_z", False))
            prism = PrismDomain3D(bounds, thick, periodic_z=per_z)
            return 3, max(span_xy, thick), bounds, prism
        return 2, span_xy, bounds, None

    if hasattr(rve_or_builder, "domain") and getattr(rve_or_builder, "domain") is not None:
        dom = getattr(rve_or_builder, "domain")
        dim = int(dimension_override) if dimension_override is not None else 3
        if dim != 3:
            raise ValueError(f"3D RVE {cls_name} requires dimension=3, got {dim}.")
        span = float(np.max(dom.dims))
        return 3, span, None, dom

    if hasattr(rve_or_builder, "plies") and hasattr(rve_or_builder, "total_thickness"):
        dim = int(dimension_override) if dimension_override is not None else 3
        if dim != 3:
            raise ValueError(f"LaminateRVE3D requires dimension=3, got {dim}.")
        dom = getattr(rve_or_builder, "domain", None)
        span = (
            float(np.max(dom.dims))
            if dom is not None
            else float(getattr(rve_or_builder, "total_thickness", 1.0))
        )
        return 3, span, None, dom

    if hasattr(rve_or_builder, "boundaries"):
        bounds = list(getattr(rve_or_builder, "boundaries", []))
        if not bounds:
            raise ValueError(f"{cls_name} boundaries must be initialized before run_mesh_convergence().")
        dim = int(dimension_override) if dimension_override is not None else 2
        if dim != 2:
            raise ValueError(f"2D RVE {cls_name} requires dimension=2, got {dim}.")
        bpts = np.vstack([np.asarray(b.points, dtype=np.float64) for b in bounds])
        span = float(np.max(np.max(bpts, axis=0) - np.min(bpts, axis=0)))
        return 2, span, bounds, None

    if dimension_override is None:
        raise ValueError(
            f"Could not infer spatial dimension (2 or 3) for {cls_name}; pass dimension=2 or dimension=3."
        )
    dim = int(dimension_override)
    if dim not in (2, 3):
        raise ValueError(f"dimension must be 2 or 3, got {dim}.")
    return dim, 1.0, None, None


def _invoke_user_callback(
    callback: Callable[..., Union[float, Mapping[str, float]]],
    level: MeshRefinementLevel,
) -> Dict[str, float]:
    """Invoke 1-arg ``callback(level)`` or 2-arg ``callback(mesh_result, nominal_h)``."""
    sig = inspect.signature(callback)
    pos_params = [
        p
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    has_varargs = any(
        p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values()
    )
    required_pos = [p for p in pos_params if p.default is inspect.Parameter.empty]

    if len(required_pos) >= 2 or (len(pos_params) == 2 and not has_varargs):
        raw_out = callback(level.mesh_result, level.nominal_h)
    else:
        raw_out = callback(level)

    if isinstance(raw_out, Mapping):
        out: Dict[str, float] = {}
        for k, v in raw_out.items():
            if isinstance(v, bool):
                raise ValueError(f"Callback QoI {k!r} returned bool; expected float.")
            fv = float(v)
            if not math.isfinite(fv):
                raise ValueError(f"Callback QoI {k!r} returned non-finite value {v!r}.")
            out[str(k)] = fv
        return out

    if isinstance(raw_out, bool):
        raise ValueError("Callback returned bool; expected float or Mapping[str, float].")
    fv = float(raw_out)
    if not math.isfinite(fv):
        raise ValueError(f"Callback returned non-finite value {raw_out!r}.")
    return {"callback": fv}


def run_mesh_convergence(
    rve_or_builder: Any,
    *,
    mesh_sizes: Optional[Sequence[float]] = None,
    coarse_mesh_size: Optional[float] = None,
    num_levels: int = 3,
    refinement_ratio: float = 2.0,
    output_dir: Union[str, Path] = "mesh_convergence",
    mesh_prefix: str = "rve_level",
    dimension: Optional[int] = None,
    mesh_controls: Optional[MeshControls] = None,
    mesh_kwargs: Optional[Mapping[str, Any]] = None,
    callback: Optional[Callable[..., Union[float, Mapping[str, float]]]] = None,
    h_source: str = "nominal",
    check_periodicity: bool = True,
) -> MeshConvergenceResult:
    """Execute a systematic coarse-to-fine mesh convergence study on a fixed 2D or 3D RVE.

    Never re-runs microstructure placement/packing: all refinement levels mesh the
    exact same microstructure realization.
    """
    if h_source not in ("nominal", "effective"):
        raise ValueError(
            f"h_source must be 'nominal' or 'effective', got {h_source!r}."
        )
    if mesh_controls is not None and not isinstance(mesh_controls, MeshControls):
        raise ValueError(
            f"mesh_controls must be a MeshControls instance or None, got {type(mesh_controls).__name__}."
        )
    if not isinstance(mesh_prefix, str) or not mesh_prefix.strip():
        raise ValueError("mesh_prefix must be a non-empty string.")

    extra_kw: Dict[str, Any] = dict(mesh_kwargs) if mesh_kwargs is not None else {}
    dim, span, bounds_2d, dom_3d = _infer_rve_dimension_and_extent(
        rve_or_builder, dimension, extra_kw
    )

    # Resolve coarse-to-fine h sequence
    if mesh_sizes is not None:
        raw_hs: List[float] = []
        for h_item in mesh_sizes:
            if isinstance(h_item, bool) or not math.isfinite(float(h_item)) or float(h_item) <= 0.0:
                raise ValueError(
                    f"All mesh_sizes must be strictly positive and finite, got {h_item!r}."
                )
            raw_hs.append(float(h_item))
        if len(raw_hs) < 2:
            raise ValueError(
                f"mesh_sizes must contain at least 2 refinement levels, got {len(raw_hs)}."
            )
        raw_hs.sort(reverse=True)
        for k in range(1, len(raw_hs)):
            if abs(raw_hs[k - 1] - raw_hs[k]) <= 1e-15 * raw_hs[k - 1]:
                raise ValueError("mesh_sizes must be strictly distinct.")
        h_seq = raw_hs
    else:
        if isinstance(num_levels, bool) or not isinstance(num_levels, (int, np.integer)) or int(num_levels) < 2:
            raise ValueError(f"num_levels must be an integer >= 2, got {num_levels!r}.")
        if isinstance(refinement_ratio, bool) or not math.isfinite(float(refinement_ratio)) or float(refinement_ratio) <= 1.0:
            raise ValueError(
                f"refinement_ratio must be strictly > 1.0 and finite, got {refinement_ratio!r}."
            )
        if coarse_mesh_size is not None:
            if isinstance(coarse_mesh_size, bool) or not math.isfinite(float(coarse_mesh_size)) or float(coarse_mesh_size) <= 0.0:
                raise ValueError(
                    f"coarse_mesh_size must be strictly positive and finite, got {coarse_mesh_size!r}."
                )
            h_0_init = float(coarse_mesh_size)
        elif mesh_controls is not None and mesh_controls.mesh_size is not None:
            h_0_init = float(mesh_controls.mesh_size)
        else:
            h_0_init = 0.22 * span
        n_lvl = int(num_levels)
        r_rat = float(refinement_ratio)
        h_seq = [h_0_init / (r_rat ** k) for k in range(n_lvl)]

    h_0 = h_seq[0]
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cls_name = type(rve_or_builder).__name__
    is_custom_callable = callable(rve_or_builder) and not hasattr(rve_or_builder, "create_mesh")

    if not is_custom_callable and mesh_controls is not None:
        if cls_name in ("HybridRVE3D", "LaminateRVE3D"):
            raise ValueError(
                f"{cls_name} uses a specialized multi-phase/laminate mesher that does not "
                "accept MeshControls; pass mesh_controls=None to run mesh_size_factor convergence."
            )

    # Determine whether periodic boundaries exist so default check_periodicity=True is safe on finite RVEs
    if bounds_2d is not None:
        has_any_per = any(
            getattr(b, "type", None) == BoundaryType.PERIODIC and getattr(b, "pair", None) is not None
            for b in bounds_2d
        )
        if dim == 3 and dom_3d is not None and hasattr(dom_3d, "periodic_axes"):
            has_any_per = bool(any(dom_3d.periodic_axes))
    elif dom_3d is not None and hasattr(dom_3d, "periodic_axes"):
        has_any_per = bool(any(dom_3d.periodic_axes))
    else:
        has_any_per = bool(check_periodicity)

    eff_check_per = bool(check_periodicity and has_any_per)

    levels: List[MeshRefinementLevel] = []

    for idx, h_k in enumerate(h_seq):
        mesh_base = str(out_dir / f"{mesh_prefix}_{idx}")
        scale_k = h_k / h_0
        lvl_controls: Optional[MeshControls] = None
        if mesh_controls is not None:
            lvl_controls = _dc_replace(
                mesh_controls.scaled(scale_k),
                mesh_size=h_k,
            )

        if is_custom_callable:
            sig_c = inspect.signature(rve_or_builder)
            pos_c = [
                p
                for p in sig_c.parameters.values()
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
            var_c = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig_c.parameters.values())
            if var_c or len(pos_c) >= 4:
                mesh_res = rve_or_builder(idx, h_k, mesh_base, lvl_controls)
            elif len(pos_c) == 3:
                mesh_res = rve_or_builder(idx, h_k, mesh_base)
            elif len(pos_c) == 2:
                mesh_res = rve_or_builder(h_k, mesh_base)
            else:
                mesh_res = rve_or_builder(h_k)
        elif cls_name == "FiberRVE":
            call_kw = dict(extra_kw)
            call_kw.pop("visualize_gui", None)
            if dim == 2:
                eff_coating = call_kw.pop("coating", getattr(rve_or_builder, "coating", None))
                eff_pores = call_kw.pop("pores_2d", getattr(rve_or_builder, "pores_2d", None))
                eff_debonds = call_kw.pop("debond_arcs", getattr(rve_or_builder, "debond_arcs", None))
                eff_cracks = call_kw.pop(
                    "matrix_microcracks", getattr(rve_or_builder, "matrix_microcracks", None)
                )
                if eff_pores or eff_debonds or eff_cracks:
                    from fiber_matrix.meshing.defects_mesher_2d import DefectsMesher2D

                    mesh_res = DefectsMesher2D(mesh_base).create_mesh(
                        rve_or_builder.fibers,
                        rve_or_builder.boundaries,
                        pores=eff_pores,
                        debond_arcs=eff_debonds,
                        matrix_microcracks=eff_cracks,
                        coating=eff_coating,
                        mesh_size_factor=h_k,
                        mesh_controls=lvl_controls,
                        check_periodicity=eff_check_per,
                        visualize_gui=False,
                        **call_kw,
                    )
                else:
                    from fiber_matrix.meshing.gmsh_mesher import GmshMesher

                    mesh_res = GmshMesher(mesh_base).create_mesh(
                        rve_or_builder.fibers,
                        rve_or_builder.boundaries,
                        mesh_size_factor=h_k,
                        visualize_gui=False,
                        check_periodicity=eff_check_per,
                        coating=eff_coating,
                        mesh_controls=lvl_controls,
                        **call_kw,
                    )
            else:
                from fiber_matrix.meshing.gmsh_mesher_3d import GmshMesher3D

                thick = float(
                    call_kw.pop(
                        "thickness",
                        rve_or_builder.rve_dims[0] if getattr(rve_or_builder, "rve_dims", None) else span,
                    )
                )
                base_z = int(call_kw.pop("z_layers", max(2, int(round(thick / h_0)))))
                z_k = max(1, int(round(base_z * (h_0 / h_k))))
                eff_voids = call_kw.pop("voids", getattr(rve_or_builder, "voids_3d", None))
                eff_coating = call_kw.pop("coating", getattr(rve_or_builder, "coating", None))
                per_z = bool(call_kw.pop("periodic_z", False))
                mesh_res = GmshMesher3D(mesh_base).create_mesh(
                    rve_or_builder.fibers,
                    rve_or_builder.boundaries,
                    thickness=thick,
                    mesh_size_factor=h_k,
                    z_layers=z_k,
                    visualize_gui=False,
                    check_periodicity=eff_check_per,
                    periodic_z=per_z,
                    voids=eff_voids,
                    coating=eff_coating,
                    mesh_controls=lvl_controls,
                    **call_kw,
                )
        else:
            create_fn = getattr(rve_or_builder, "create_mesh")
            sig_m = inspect.signature(create_fn)
            params_m = sig_m.parameters
            has_varkw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in params_m.values()
            )
            call_kw = dict(extra_kw)
            call_kw["mesh_size_factor"] = h_k
            if "check_periodicity" in params_m or has_varkw:
                call_kw.setdefault("check_periodicity", eff_check_per)
            if "visualize_gui" in params_m:
                call_kw["visualize_gui"] = False

            if lvl_controls is not None:
                if "mesh_controls" in params_m or has_varkw:
                    call_kw["mesh_controls"] = lvl_controls
                else:
                    raise ValueError(
                        f"{cls_name}.create_mesh() does not accept mesh_controls."
                    )
            mesh_res = create_fn(mesh_base, **call_kw)

        msh_p, vtk_p, n_nodes, n_elems, e_order, e_types, b_qois = (
            _extract_level_qois_and_info(
                mesh_result=mesh_res,
                fallback_msh_path=f"{mesh_base}.msh",
                fallback_vtk_path=f"{mesh_base}.vtk",
                dimension=dim,
                boundaries_2d=bounds_2d,
                domain_3d=dom_3d,
            )
        )

        tot_m = b_qois["total_measure"]
        eff_h = (
            math.pow(tot_m / float(max(n_elems, 1)), 1.0 / float(dim))
            if tot_m > 0.0 and n_elems > 0
            else h_k
        )

        prelim_level = MeshRefinementLevel(
            level_index=idx,
            nominal_h=h_k,
            effective_h=eff_h,
            msh_path=msh_p,
            vtk_path=vtk_p,
            num_nodes=n_nodes,
            num_elements=n_elems,
            element_order=e_order,
            element_types=e_types,
            mesh_result=mesh_res,
            builtin_qois=b_qois,
            callback_qois={},
        )

        cb_qois: Dict[str, float] = {}
        if callback is not None:
            cb_qois = _invoke_user_callback(callback, prelim_level)
            prelim_level = _dc_replace(prelim_level, callback_qois=cb_qois)

        levels.append(prelim_level)

    # Assemble h vector for QoI evaluation
    if h_source == "nominal":
        h_eval = [lvl.nominal_h for lvl in levels]
    else:
        raw_eff = [lvl.effective_h for lvl in levels]
        # Ensure strict distinctness even if two very coarse meshes produced identical element count
        for i in range(1, len(raw_eff)):
            if abs(raw_eff[i] - raw_eff[i - 1]) <= 1e-14 * max(raw_eff[i - 1], 1e-15):
                raw_eff[i] = raw_eff[i - 1] * (1.0 - 1e-9)
        h_eval = raw_eff

    qoi_metrics: Dict[str, QoIConvergenceMetrics] = {}
    all_b_keys = list(levels[0].builtin_qois.keys()) if levels else []
    for bk in all_b_keys:
        vals = [lvl.builtin_qois[bk] for lvl in levels]
        qoi_metrics[bk] = evaluate_convergence_metrics(h_eval, vals, name=bk)

    if callback is not None and levels:
        cb_keys: List[str] = []
        for lvl in levels:
            for ck in lvl.callback_qois:
                if ck not in cb_keys:
                    cb_keys.append(ck)
        for ck in cb_keys:
            if all(ck in lvl.callback_qois for lvl in levels):
                cvals = [lvl.callback_qois[ck] for lvl in levels]
                qoi_metrics[ck] = evaluate_convergence_metrics(
                    h_eval, cvals, name=ck
                )

    return MeshConvergenceResult(
        dimension=dim,
        levels=tuple(levels),
        qoi_metrics=qoi_metrics,
    )
