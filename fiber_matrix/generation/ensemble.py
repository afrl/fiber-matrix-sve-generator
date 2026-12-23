"""Multi-seed 2D and 3D SVE ensemble generation, batch meshing, and statistical aggregation.

Provides:
- :func:`derive_realization_seeds`: deterministic, collision-free per-realization seed
  derivation from a ``master_seed`` or explicit distinct seed sequence.
- :class:`SVEEnsembleConfig`: frozen configuration covering all 8 built-in 2D/3D RVE
  modes plus custom builder workflows, secondary pore/void insertion, and batch meshing
  with optional :class:`~fiber_matrix.meshing.mesh_controls.MeshControls`.
- :class:`RealizationRecord` and :class:`SVEEnsembleResult`: per-realization and
  ensemble-level result containers with UTF-8 JSON and CSV export helpers.
- :class:`SVEEnsembleRunner` and :func:`run_sve_ensemble`: strict RNG-isolated one-shot
  and two-step (``generate`` -> ``mesh_ensemble``) ensemble execution.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import contextlib
import csv
from dataclasses import dataclass, field, replace as _dc_replace
import inspect
import json
import math
from pathlib import Path
import random
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import numpy as np

from fiber_matrix.analysis.ensemble_stats import (
    EnsembleStatisticsReport,
    compute_ensemble_statistics,
)
from fiber_matrix.analysis.spatial import compute_nearest_neighbor_spacing
from fiber_matrix.generation.irregular_packing_2d import (
    IrregularParticleRVE2D,
    VoidPackingRVE2D,
    compute_2d_packing_clearance,
)
from fiber_matrix.generation.shaped_packing_2d import (
    ShapedFiberRVE2D,
    _compute_rve_area,
)
from fiber_matrix.meshing.mesh_controls import MeshControls
from fiber_matrix.models.boundary import BoundaryType, LinearBoundary
from fiber_matrix.models.cross_section import CrossSection2D
from fiber_matrix.rve import FiberRVE


_MODES_2D: Tuple[str, ...] = (
    "circular_2d",
    "shaped_2d",
    "irregular_2d",
    "porous_2d",
)

_MODES_3D: Tuple[str, ...] = (
    "extruded_3d",
    "cylinders_3d",
    "nurbs_particles_3d",
    "porous_3d",
)

_VALID_ENSEMBLE_MODES: Tuple[str, ...] = (*_MODES_2D, *_MODES_3D, "custom")

_SEED_MODULUS: int = (1 << 31) - 1


def _validate_nonbool_int(val: Any, name: str) -> int:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise ValueError(f"{name} must be a non-boolean integer, got {val!r}.")
    return int(val)


def derive_realization_seeds(
    num_realizations: int,
    *,
    master_seed: Optional[int] = 42,
    seeds: Optional[Sequence[int]] = None,
) -> Tuple[int, ...]:
    """Derive ``num_realizations`` deterministic, strictly distinct integer seeds.

    Parameters
    ----------
    num_realizations : int
        Number of realizations (``>= 1``).
    master_seed : Optional[int], optional
        Master seed passed to :class:`numpy.random.SeedSequence` when ``seeds``
        is ``None``. Default ``42``.
    seeds : Optional[Sequence[int]], optional
        Explicit per-realization non-negative integer seeds. Must match
        ``num_realizations`` in length and contain no duplicates.

    Returns
    -------
    Tuple[int, ...]
        Strictly distinct integer seeds of length ``num_realizations``.
    """
    n = _validate_nonbool_int(num_realizations, "num_realizations")
    if n < 1:
        raise ValueError(f"num_realizations must be >= 1, got {num_realizations!r}.")

    if seeds is not None:
        if isinstance(seeds, (str, bytes)):
            raise ValueError("seeds must be a sequence of non-negative integers.")
        raw_list = list(seeds)
        if len(raw_list) != n:
            raise ValueError(
                f"Explicit seeds length ({len(raw_list)}) must equal "
                f"num_realizations ({n})."
            )
        parsed: List[int] = []
        for idx, s in enumerate(raw_list):
            s_int = _validate_nonbool_int(s, f"seeds[{idx}]")
            if s_int < 0 or s_int > (1 << 32) - 1:
                raise ValueError(
                    f"seeds[{idx}] must satisfy 0 <= seed <= 2**32 - 1, got {s!r}."
                )
            parsed.append(s_int)
        if len(set(parsed)) != n:
            raise ValueError("Explicit seeds must be strictly distinct (no duplicates).")
        return tuple(parsed)

    if master_seed is None:
        m_seed = 0
    else:
        m_seed = _validate_nonbool_int(master_seed, "master_seed")
        if m_seed < 0:
            raise ValueError(f"master_seed must be >= 0 or None, got {master_seed!r}.")

    ss = np.random.SeedSequence(m_seed)
    raw = ss.generate_state(max(n * 2, 16), dtype=np.uint64)
    out: List[int] = []
    seen: Set[int] = set()
    for val in raw:
        cand = int(int(val) % _SEED_MODULUS)
        if cand > 0 and cand not in seen:
            seen.add(cand)
            out.append(cand)
            if len(out) == n:
                return tuple(out)

    salt = 1
    while len(out) < n:
        extra_ss = np.random.SeedSequence([m_seed, salt])
        for val in extra_ss.generate_state(max(n * 2, 16), dtype=np.uint64):
            cand = int(int(val) % _SEED_MODULUS)
            if cand > 0 and cand not in seen:
                seen.add(cand)
                out.append(cand)
                if len(out) == n:
                    return tuple(out)
        salt += 1

    return tuple(out)


@dataclass(frozen=True)
class SVEEnsembleConfig:
    """Configuration for reproducible multi-seed 2D and 3D SVE ensembles.

    Supports built-in 2D modes (``"circular_2d"``, ``"shaped_2d"``,
    ``"irregular_2d"``, ``"porous_2d"``), built-in 3D modes (``"extruded_3d"``,
    ``"cylinders_3d"``, ``"nurbs_particles_3d"``, ``"porous_3d"``), and
    ``mode="custom"`` driven by a user ``realization_builder`` callable with
    signature ``builder(index, seed, config)``, ``builder(index, seed)``, or
    ``builder(seed)``.
    """

    mode: str = "irregular_2d"
    num_realizations: int = 5
    master_seed: Optional[int] = 42
    seeds: Optional[Tuple[int, ...]] = None
    rve_kwargs: Mapping[str, Any] = field(default_factory=dict)
    solve_kwargs: Mapping[str, Any] = field(default_factory=dict)
    void_kwargs: Optional[Mapping[str, Any]] = None
    generate_meshes: bool = False
    output_dir: Optional[Union[str, Path]] = None
    mesh_prefix: str = "sve"
    mesh_size_factor: Optional[float] = None
    mesh_controls: Optional[MeshControls] = None
    mesh_kwargs: Mapping[str, Any] = field(default_factory=dict)
    confidence_level: float = 0.95

    def __post_init__(self) -> None:
        if not isinstance(self.mode, str) or self.mode not in _VALID_ENSEMBLE_MODES:
            raise ValueError(
                f"Unsupported SVEEnsembleConfig mode {self.mode!r}; expected one of "
                f"{_VALID_ENSEMBLE_MODES}."
            )
        derived = derive_realization_seeds(
            self.num_realizations,
            master_seed=self.master_seed,
            seeds=self.seeds,
        )
        if self.seeds is not None:
            object.__setattr__(self, "seeds", derived)
        object.__setattr__(self, "num_realizations", int(self.num_realizations))

        if not isinstance(self.generate_meshes, bool):
            raise ValueError(
                f"generate_meshes must be a bool, got {type(self.generate_meshes).__name__}."
            )
        if not isinstance(self.mesh_prefix, str) or not self.mesh_prefix.strip():
            raise ValueError("mesh_prefix must be a non-empty string.")

        if self.mesh_size_factor is not None:
            if isinstance(self.mesh_size_factor, (bool, np.bool_)):
                raise ValueError("mesh_size_factor must be a positive float, got bool.")
            msf = float(self.mesh_size_factor)
            if not math.isfinite(msf) or msf <= 0.0:
                raise ValueError(
                    f"mesh_size_factor must be strictly positive and finite, got {self.mesh_size_factor!r}."
                )
            object.__setattr__(self, "mesh_size_factor", msf)

        if self.mesh_controls is not None and not isinstance(
            self.mesh_controls, MeshControls
        ):
            raise ValueError(
                f"mesh_controls must be a MeshControls instance or None, got {type(self.mesh_controls).__name__}."
            )

        if isinstance(self.confidence_level, (bool, np.bool_)):
            raise ValueError("confidence_level must lie strictly in (0, 1), got bool.")
        conf = float(self.confidence_level)
        if not math.isfinite(conf) or not (0.0 < conf < 1.0):
            raise ValueError(
                f"confidence_level must lie strictly in (0, 1), got {self.confidence_level!r}."
            )
        object.__setattr__(self, "confidence_level", conf)

        if not isinstance(self.rve_kwargs, Mapping):
            raise ValueError("rve_kwargs must be a Mapping.")
        if not isinstance(self.solve_kwargs, Mapping):
            raise ValueError("solve_kwargs must be a Mapping.")
        if self.void_kwargs is not None and not isinstance(self.void_kwargs, Mapping):
            raise ValueError("void_kwargs must be a Mapping or None.")
        if not isinstance(self.mesh_kwargs, Mapping):
            raise ValueError("mesh_kwargs must be a Mapping.")

        object.__setattr__(self, "rve_kwargs", dict(self.rve_kwargs))
        object.__setattr__(self, "solve_kwargs", dict(self.solve_kwargs))
        if self.void_kwargs is not None:
            object.__setattr__(self, "void_kwargs", dict(self.void_kwargs))
        object.__setattr__(self, "mesh_kwargs", dict(self.mesh_kwargs))


@dataclass
class RealizationRecord:
    """Single SVE realization record containing geometry, optional mesh, and metrics."""

    index: int
    seed: int
    rve: Any
    packing_result: Any = None
    mesh_result: Optional[Any] = None
    msh_path: Optional[str] = None
    vtk_path: Optional[str] = None
    metrics: Dict[str, float] = field(default_factory=dict)


@dataclass
class SVEEnsembleResult:
    """Complete multi-realization SVE ensemble result and aggregated statistics."""

    config: SVEEnsembleConfig
    dimension: int
    seeds: Tuple[int, ...]
    realizations: Tuple[RealizationRecord, ...]
    statistics: EnsembleStatisticsReport

    def to_dict(self) -> Dict[str, Any]:
        """Serialize ensemble metadata, aggregated statistics, and per-realization records."""
        stats_dict = self.statistics.to_dict()
        return {
            "mode": self.config.mode,
            "dimension": int(self.dimension),
            "num_realizations": len(self.realizations),
            "seeds": [int(s) for s in self.seeds],
            "confidence_level": float(self.statistics.confidence_level),
            "metrics": stats_dict["metrics"],
            "realizations": [
                {
                    "index": int(rec.index),
                    "seed": int(rec.seed),
                    "msh_path": rec.msh_path,
                    "vtk_path": rec.vtk_path,
                    "metrics": {k: float(v) for k, v in rec.metrics.items()},
                }
                for rec in self.realizations
            ],
        }

    def save_summary_json(self, path: Union[str, Path]) -> Path:
        """Write ensemble statistics and realization summary to UTF-8 JSON."""
        out_path = Path(path)
        if out_path.parent and str(out_path.parent) != ".":
            out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(self.to_dict(), indent=2) + "\n",
            encoding="utf-8",
        )
        return out_path

    def save_realizations_csv(self, path: Union[str, Path]) -> Path:
        """Write per-realization seeds, mesh paths, and scalar metrics to UTF-8 CSV."""
        out_path = Path(path)
        if out_path.parent and str(out_path.parent) != ".":
            out_path.parent.mkdir(parents=True, exist_ok=True)

        metric_cols: List[str] = []
        seen_cols: Set[str] = set()
        for rec in self.realizations:
            for k in rec.metrics.keys():
                if k not in seen_cols:
                    seen_cols.add(k)
                    metric_cols.append(k)

        fieldnames = ["index", "seed", "msh_path", "vtk_path", *metric_cols]
        with out_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for rec in self.realizations:
                row: Dict[str, Any] = {
                    "index": int(rec.index),
                    "seed": int(rec.seed),
                    "msh_path": rec.msh_path or "",
                    "vtk_path": rec.vtk_path or "",
                }
                for col in metric_cols:
                    if col in rec.metrics and math.isfinite(float(rec.metrics[col])):
                        row[col] = f"{float(rec.metrics[col]):.17g}"
                    else:
                        row[col] = ""
                writer.writerow(row)
        return out_path


# ---------------------------------------------------------------------------
# Internal RNG Isolation & Mode Helpers
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def _isolated_rng_context(seed: int):
    """Save and restore global NumPy and Python ``random`` RNG state around ``seed``."""
    np_state = np.random.get_state()
    py_state = random.getstate()
    try:
        np.random.seed(int(seed) % (1 << 32))
        random.seed(int(seed))
        yield
    finally:
        np.random.set_state(np_state)
        random.setstate(py_state)


def _derive_subseed(base_seed: int, salt: int) -> int:
    cand = int((int(base_seed) * 2654435761 + int(salt) * 1013904223) % _SEED_MODULUS)
    return cand if cand > 0 else 1


def _has_periodic_2d(boundaries: Sequence[LinearBoundary]) -> bool:
    return any(
        b.type == BoundaryType.PERIODIC and b.pair is not None for b in boundaries
    )


def _resolve_2d_domain_kind(rkw: Dict[str, Any]) -> str:
    kind_raw = rkw.pop("domain_shape", None)
    if kind_raw is not None:
        k = str(kind_raw).strip().lower()
        if k in ("rectangle", "rect"):
            return "rectangle"
        if k in ("hexagon", "hexagonal", "hex"):
            return "hexagon"
        if k in ("polygon", "poly"):
            return "polygon"
        raise ValueError(
            f"Unsupported 2D domain_shape {kind_raw!r}; expected 'rectangle', 'hexagon', or 'polygon'."
        )
    if "vertices" in rkw:
        return "polygon"
    if "side_length" in rkw:
        return "hexagon"
    return "rectangle"


def _seed_unseeded_3d_descriptors(
    descriptors: Sequence[Any], base_seed: int
) -> List[Any]:
    rng = np.random.default_rng(int(base_seed))
    resolved: List[Any] = []
    for idx, desc in enumerate(descriptors):
        if getattr(desc, "seed", None) is None:
            sub = int(rng.integers(0, 2**24)) * 1024 + idx + 19
            resolved.append(_dc_replace(desc, seed=sub))
        else:
            resolved.append(desc)
    return resolved


_SEED_PARAM_NAMES: Tuple[str, ...] = ("seed", "seed_i", "realization_seed")
_INDEX_PARAM_NAMES: Tuple[str, ...] = ("index", "idx", "realization_index")


def _invoke_custom_builder(
    builder: Callable[..., Any],
    idx: int,
    seed_i: int,
    config: SVEEnsembleConfig,
) -> Tuple[Any, Any]:
    sig: Optional[inspect.Signature]
    try:
        sig = inspect.signature(builder)
    except (TypeError, ValueError):
        sig = None

    if sig is None:
        built = builder(idx, seed_i)
    else:
        params = [
            p
            for p in sig.parameters.values()
            if p.kind
            in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            )
        ]
        has_varargs = any(
            p.kind == inspect.Parameter.VAR_POSITIONAL
            for p in sig.parameters.values()
        )
        swapped_seed_index = (
            len(params) >= 2
            and params[0].name.lower() in _SEED_PARAM_NAMES
            and params[1].name.lower() in _INDEX_PARAM_NAMES
        )

        if len(params) >= 3:
            if swapped_seed_index:
                built = builder(seed_i, idx, config)
            else:
                built = builder(idx, seed_i, config)
        elif len(params) == 2:
            if swapped_seed_index:
                built = builder(seed_i, idx)
            else:
                built = builder(idx, seed_i)
        elif has_varargs:
            built = builder(idx, seed_i)
        elif len(params) == 1:
            if params[0].name.lower() in _INDEX_PARAM_NAMES:
                built = builder(idx)
            else:
                built = builder(seed_i)
        else:
            built = builder()

    if (
        isinstance(built, tuple)
        and len(built) == 2
        and (hasattr(built[0], "boundaries") or hasattr(built[0], "domain"))
    ):
        return built[0], built[1]
    return built, None


def _apply_callback_metrics(
    rec: RealizationRecord,
    callback: Optional[Callable[[RealizationRecord], Any]],
) -> None:
    if callback is None:
        return
    out = callback(rec)
    if out is None:
        return
    if isinstance(out, Mapping):
        for k, v in out.items():
            if isinstance(v, (bool, np.bool_)):
                raise ValueError(
                    f"Callback metric {k!r} returned bool; expected numeric float."
                )
            fval = float(v)
            if not math.isfinite(fval):
                raise ValueError(
                    f"Callback metric {k!r} must be finite, got {v!r}."
                )
            rec.metrics[str(k)] = fval
        return

    if isinstance(out, (bool, np.bool_)):
        raise ValueError("Callback returned bool; expected float or Mapping[str, float].")
    fscalar = float(out)
    if not math.isfinite(fscalar):
        raise ValueError(f"Callback scalar output must be finite, got {out!r}.")
    rec.metrics["callback"] = fscalar


def _extract_mesh_metrics(
    mesh_result: Any,
    dimension: int,
    rve: Any,
) -> Dict[str, float]:
    num_nodes = float(getattr(mesh_result, "num_nodes", 0))
    num_elements = float(getattr(mesh_result, "num_elements", 0))
    inverted = float(getattr(mesh_result, "inverted_element_count", 0))

    if dimension == 2:
        mat_a = float(getattr(mesh_result, "matrix_area", 0.0))
        inc_a = float(
            getattr(
                mesh_result,
                "inclusion_area",
                getattr(mesh_result, "fiber_area", 0.0),
            )
        )
        inter_a = float(getattr(mesh_result, "interphase_area", 0.0))
        tot_a = float(getattr(mesh_result, "total_area", mat_a + inc_a + inter_a))
        rve_a = float(getattr(mesh_result, "rve_area", tot_a))
        void_a = float(getattr(mesh_result, "void_area", max(0.0, rve_a - tot_a)))
        if rve_a <= 0.0:
            rve_a = tot_a + void_a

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
                        inc_a / rve_a if rve_a > 0.0 else 0.0,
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
                    void_a / rve_a if rve_a > 0.0 else 0.0,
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
        tot_measure = tot_a
    else:
        mat_v = float(getattr(mesh_result, "matrix_volume", 0.0))
        inc_v = float(
            getattr(
                mesh_result,
                "inclusion_volume",
                getattr(mesh_result, "fiber_volume", 0.0),
            )
        )
        inter_v = float(getattr(mesh_result, "interphase_volume", 0.0))
        tot_v = float(getattr(mesh_result, "total_volume", mat_v + inc_v + inter_v))
        void_v = float(getattr(mesh_result, "void_volume", 0.0))
        dom_obj = getattr(rve, "domain", None)
        dom_v = (
            float(dom_obj.volume)
            if (dom_obj is not None and getattr(dom_obj, "volume", 0.0) > 0.0)
            else (tot_v + void_v)
        )
        inc_frac = float(
            getattr(
                mesh_result,
                "effective_inclusion_vf",
                inc_v / dom_v if dom_v > 0.0 else 0.0,
            )
        )
        void_frac = float(
            getattr(
                mesh_result,
                "void_volume_fraction",
                void_v / dom_v if dom_v > 0.0 else 0.0,
            )
        )
        min_jac = float(getattr(mesh_result, "min_jacobian", 0.0))
        if min_jac == 0.0 and hasattr(mesh_result, "min_element_volume"):
            min_jac = 6.0 * float(getattr(mesh_result, "min_element_volume", 0.0))
        tot_measure = tot_v

    return {
        "mesh_num_nodes": num_nodes,
        "mesh_num_elements": num_elements,
        "mesh_inclusion_fraction": inc_frac,
        "mesh_void_fraction": void_frac,
        "mesh_total_measure": tot_measure,
        "mesh_min_jacobian": min_jac,
        "mesh_inverted_elements": inverted,
    }


def _extract_builtin_realization_metrics(
    mode: str,
    rve: Any,
    packing_result: Any,
    void_result: Any = None,
) -> Dict[str, float]:
    """Extract standardized geometric, packing, and nearest-neighbor metrics."""
    if mode == "custom":
        # If custom builder returned a known 2D/3D RVE object, extract standard metrics when possible
        if hasattr(rve, "boundaries") or hasattr(rve, "domain"):
            pass
        else:
            return {}

    metrics: Dict[str, float] = {}

    if mode in ("circular_2d", "extruded_3d"):
        rve_area = _compute_rve_area(rve.boundaries)
        inc_frac = float(rve.fiber_vf)
        if mode == "circular_2d":
            void_frac = (
                float(void_result.realized_void_vf)
                if void_result is not None
                else (
                    float(sum(p.area for p in rve.pores_2d)) / rve_area
                    if (rve.pores_2d and rve_area > 0.0)
                    else 0.0
                )
            )
            num_voids = float(len(rve.pores_2d))
            dom_measure = float(rve_area)
        else:
            thickness = float(getattr(rve, "_ensemble_thickness", 1.0))
            dom_measure = float(rve_area) * thickness
            void_frac = (
                float(void_result.estimated_void_vf)
                if void_result is not None
                else 0.0
            )
            num_voids = float(len(rve.voids_3d))

        num_inc = float(len(rve.fibers))
        iters = float(packing_result) if isinstance(packing_result, (int, np.integer)) else 0.0
        crep = compute_2d_packing_clearance(
            rve.fibers, rve.boundaries, min_distance=0.0
        )
        conv = 1.0 if crep.passed else 0.0
        nn_entities: Sequence[Any] = rve.fibers
        nn_domain: Any = rve.boundaries
        has_per = _has_periodic_2d(rve.boundaries)

    elif mode == "shaped_2d":
        rve_area = _compute_rve_area(rve.boundaries)
        inc_frac = float(rve.area_fraction)
        extra_pores = list(getattr(rve, "pores", ()) or ())
        void_frac = (
            float(void_result.realized_void_vf)
            if void_result is not None
            else (
                float(sum(p.area for p in extra_pores)) / rve_area
                if (extra_pores and rve_area > 0.0)
                else 0.0
            )
        )
        num_inc = float(len(rve.fibers))
        num_voids = float(len(extra_pores))
        dom_measure = float(rve_area)
        conv = 1.0 if bool(getattr(packing_result, "converged", True)) else 0.0
        iters = float(getattr(packing_result, "iterations", 0))
        nn_entities = rve.fibers
        nn_domain = rve.boundaries
        has_per = _has_periodic_2d(rve.boundaries)

    elif mode == "irregular_2d":
        rve_area = _compute_rve_area(rve.boundaries)
        inc_frac = float(rve.area_fraction)
        void_frac = float(rve.void_area_fraction)
        num_inc = float(len(rve.particles))
        num_voids = float(len(rve.pores))
        dom_measure = float(rve_area)
        conv = 1.0 if bool(getattr(packing_result, "converged", True)) else 0.0
        iters = float(getattr(packing_result, "iterations", 0))
        nn_entities = rve.particles
        nn_domain = rve.boundaries
        has_per = _has_periodic_2d(rve.boundaries)

    elif mode == "porous_2d":
        rve_area = _compute_rve_area(rve.boundaries)
        inc_frac = 0.0
        void_frac = float(rve.estimated_void_vf)
        num_inc = 0.0
        num_voids = float(len(rve.voids))
        dom_measure = float(rve_area)
        conv = 1.0 if bool(getattr(packing_result, "converged", True)) else 0.0
        iters = float(getattr(packing_result, "iterations", 0))
        nn_entities = rve.voids
        nn_domain = rve.boundaries
        has_per = _has_periodic_2d(rve.boundaries)

    elif mode == "cylinders_3d":
        dom_measure = float(rve.domain.volume)
        inc_frac = float(
            getattr(
                packing_result,
                "volume_fraction",
                sum(math.pi * (c.radius**2) * c.arc_length() for c in rve.cylinders)
                / dom_measure
                if dom_measure > 0.0
                else 0.0,
            )
        )
        void_frac = (
            float(void_result.estimated_void_vf)
            if void_result is not None
            else 0.0
        )
        num_inc = float(len(rve.cylinders))
        num_voids = float(len(rve.voids))
        conv = 1.0 if bool(getattr(packing_result, "converged", True)) else 0.0
        iters = float(getattr(packing_result, "iterations", 0))
        nn_entities = rve.cylinders
        nn_domain = rve.domain
        has_per = bool(any(rve.domain.periodic_axes))

    elif mode == "nurbs_particles_3d":
        dom_measure = float(rve.domain.volume)
        inc_frac = float(
            getattr(
                packing_result,
                "volume_fraction",
                sum(p.shape.compute_shape_metrics().volume for p in rve.particles)
                / dom_measure
                if dom_measure > 0.0
                else 0.0,
            )
        )
        void_frac = (
            float(void_result.estimated_void_vf)
            if void_result is not None
            else 0.0
        )
        num_inc = float(len(rve.particles))
        num_voids = float(len(rve.voids))
        conv = 1.0 if bool(getattr(packing_result, "converged", True)) else 0.0
        iters = float(getattr(packing_result, "iterations", 0))
        nn_entities = rve.particles
        nn_domain = rve.domain
        has_per = bool(any(rve.domain.periodic_axes))

    elif mode == "porous_3d":
        dom_measure = float(rve.domain.volume)
        inc_frac = 0.0
        void_frac = float(getattr(packing_result, "estimated_void_vf", 0.0))
        num_inc = 0.0
        num_voids = float(len(rve.voids))
        conv = 1.0 if bool(getattr(packing_result, "converged", True)) else 0.0
        iters = float(getattr(packing_result, "iterations", 0))
        nn_entities = rve.voids
        nn_domain = rve.domain
        has_per = bool(any(rve.domain.periodic_axes))

    else:
        # Custom mode with an RVE-like object
        if hasattr(rve, "boundaries"):
            rve_area = _compute_rve_area(rve.boundaries)
            inc_frac = float(getattr(rve, "area_fraction", getattr(rve, "fiber_vf", 0.0)))
            void_frac = float(
                getattr(rve, "void_area_fraction", getattr(rve, "estimated_void_vf", 0.0))
            )
            ents = list(getattr(rve, "particles", None) or getattr(rve, "fibers", None) or getattr(rve, "voids", ()) or ())
            num_inc = float(len(getattr(rve, "particles", None) or getattr(rve, "fibers", ()) or ()))
            num_voids = float(len(getattr(rve, "pores", None) or getattr(rve, "pores_2d", None) or getattr(rve, "voids", ()) or ()))
            dom_measure = float(rve_area)
            conv = 1.0 if bool(getattr(packing_result, "converged", True)) else 0.0
            iters = float(getattr(packing_result, "iterations", 0))
            nn_entities = ents
            nn_domain = rve.boundaries
            has_per = _has_periodic_2d(rve.boundaries)
        elif hasattr(rve, "domain") and rve.domain is not None:
            dom_measure = float(rve.domain.volume)
            inc_frac = float(getattr(packing_result, "volume_fraction", 0.0))
            void_frac = float(getattr(packing_result, "estimated_void_vf", 0.0))
            ents = list(
                getattr(rve, "particles", None)
                or getattr(rve, "cylinders", None)
                or getattr(rve, "voids", ())
                or ()
            )
            num_inc = float(len(getattr(rve, "particles", None) or getattr(rve, "cylinders", ()) or ()))
            num_voids = float(len(getattr(rve, "voids", ()) or ()))
            conv = 1.0 if bool(getattr(packing_result, "converged", True)) else 0.0
            iters = float(getattr(packing_result, "iterations", 0))
            nn_entities = ents
            nn_domain = rve.domain
            has_per = bool(any(rve.domain.periodic_axes))
        else:
            return {}

    metrics["inclusion_fraction"] = float(inc_frac)
    metrics["void_fraction"] = float(void_frac)
    metrics["matrix_fraction"] = max(0.0, 1.0 - float(inc_frac) - float(void_frac))
    metrics["num_inclusions"] = float(num_inc)
    metrics["num_voids"] = float(num_voids)
    metrics["domain_measure"] = float(dom_measure)
    metrics["packing_converged"] = float(conv)
    metrics["packing_iterations"] = float(iters)

    if len(nn_entities) >= 2 or (len(nn_entities) == 1 and has_per):
        nn_res = compute_nearest_neighbor_spacing(
            nn_entities, domain=nn_domain, periodic=True
        )
        metrics["mean_nearest_neighbor_distance"] = float(nn_res.mean)
        metrics["min_nearest_neighbor_distance"] = float(nn_res.min)

    return metrics


# ---------------------------------------------------------------------------
# Public Runner & Convenience Entrypoint
# ---------------------------------------------------------------------------


class SVEEnsembleRunner:
    """Runner for reproducible multi-seed 2D and 3D SVE generation and batch meshing."""

    @staticmethod
    def _mode_dimension(mode: str, sample_rve: Any = None) -> int:
        if mode in _MODES_2D:
            return 2
        if mode in _MODES_3D:
            return 3
        if sample_rve is not None:
            if hasattr(sample_rve, "domain") and getattr(sample_rve, "domain", None) is not None:
                return 3
            if hasattr(sample_rve, "boundaries"):
                return 2
        return 0

    def _build_single_realization(
        self,
        config: SVEEnsembleConfig,
        idx: int,
        seed_i: int,
        realization_builder: Optional[Callable[..., Any]],
    ) -> Tuple[Any, Any, Any]:
        """Construct and solve a single realization ``(rve, packing_result, void_result)``."""
        mode = config.mode
        if mode == "custom":
            if realization_builder is None:
                raise ValueError(
                    "SVEEnsembleConfig(mode='custom') requires a callable realization_builder."
                )
            rve_obj, pack_res = _invoke_custom_builder(
                realization_builder, idx, seed_i, config
            )
            return rve_obj, pack_res, None

        rkw = dict(config.rve_kwargs)
        skw = dict(config.solve_kwargs)
        void_res = None

        if mode in ("circular_2d", "extruded_3d"):
            rve = FiberRVE()
            thickness_opt = rkw.pop("thickness", None)
            periodic_z_opt = bool(rkw.pop("periodic_z", False))
            dom_kind = _resolve_2d_domain_kind(rkw)
            if "num_fibers" not in rkw:
                rkw["num_fibers"] = len(rkw["radii"]) if "radii" in rkw else 6
            if dom_kind == "rectangle":
                rve.initialize_rectangle_rve(**rkw)
            elif dom_kind == "hexagon":
                rve.initialize_hexagonal_rve(**rkw)
            else:
                verts = rkw.pop("vertices")
                rve.initialize_polygon_rve(verts, **rkw)

            rve.place_initial_fibers()

            if "max_iterations" in skw and "iterations_max" not in skw:
                skw["iterations_max"] = skw.pop("max_iterations")
            min_sr = float(skw.pop("min_spacing_ratio", 0.0))
            pack_res = rve.solve_fiber_locations(min_sr, **skw)

            if mode == "extruded_3d":
                eff_thick = (
                    float(thickness_opt)
                    if thickness_opt is not None
                    else float(
                        config.mesh_kwargs.get(
                            "thickness",
                            rve.rve_dims[0] if rve.rve_dims else 1.0,
                        )
                    )
                )
                rve._ensemble_thickness = eff_thick
                rve._ensemble_periodic_z = bool(
                    config.mesh_kwargs.get("periodic_z", periodic_z_opt)
                )

            if config.void_kwargs is not None:
                vkw = dict(config.void_kwargs)
                void_seed = _derive_subseed(seed_i, 71)
                if mode == "circular_2d":
                    n_p = int(vkw.pop("num_pores", vkw.pop("num_voids", 3)))
                    vvf = float(vkw.pop("void_vf", 0.05))
                    vkw.setdefault("seed", void_seed)
                    void_res = rve.insert_pores_2d(n_p, void_vf=vvf, **vkw)
                else:
                    n_v = int(vkw.pop("num_voids", vkw.pop("num_pores", 3)))
                    vvf_3d = vkw.pop("void_vf", 0.05)
                    t_v = float(vkw.pop("thickness", rve._ensemble_thickness))
                    pz_v = bool(vkw.pop("periodic_z", rve._ensemble_periodic_z))
                    vkw.setdefault("seed", void_seed)
                    void_res = rve.insert_voids_3d(
                        n_v, thickness=t_v, void_vf=vvf_3d, periodic_z=pz_v, **vkw
                    )
            return rve, pack_res, void_res

        if mode == "shaped_2d":
            rve_s = ShapedFiberRVE2D()
            dom_kind = _resolve_2d_domain_kind(rkw)
            if "sections" not in rkw:
                rkw.setdefault("num_fibers", 6)
                rkw.setdefault("section", CrossSection2D.elliptical(1.2, 0.75))
            rkw.setdefault("seed", seed_i)
            if dom_kind == "rectangle":
                rve_s.initialize_rectangle_rve(**rkw)
            elif dom_kind == "hexagon":
                rve_s.initialize_hexagonal_rve(**rkw)
            else:
                verts = rkw.pop("vertices")
                rve_s.initialize_polygon_rve(verts, **rkw)

            if "iterations_max" in skw and "max_iterations" not in skw:
                skw["max_iterations"] = skw.pop("iterations_max")
            skw.setdefault("seed", _derive_subseed(seed_i, 37))
            pack_res = rve_s.solve(**skw)

            if config.void_kwargs is not None:
                from fiber_matrix.generation.defects_2d import insert_pores_2d

                vkw = dict(config.void_kwargs)
                n_p = int(vkw.pop("num_pores", vkw.pop("num_voids", 3)))
                vvf = float(vkw.pop("void_vf", 0.05))
                vkw.setdefault("seed", _derive_subseed(seed_i, 73))
                void_res = insert_pores_2d(
                    boundaries=rve_s.boundaries,
                    fibers=rve_s.fibers,
                    num_pores=n_p,
                    void_vf=vvf,
                    **vkw,
                )
                rve_s.pores = list(void_res.pores)  # type: ignore[attr-defined]
            return rve_s, pack_res, void_res

        if mode == "irregular_2d":
            rve_i = IrregularParticleRVE2D()
            dom_kind = _resolve_2d_domain_kind(rkw)
            if "num_fibers" in rkw and "num_particles" not in rkw:
                rkw["num_particles"] = rkw.pop("num_fibers")
            if (
                "num_particles" not in rkw
                and "shape_descriptors" not in rkw
                and "sections" not in rkw
            ):
                rkw["num_particles"] = 6
            rkw.setdefault("seed", seed_i)
            if dom_kind == "rectangle":
                rve_i.initialize_rectangle_rve(**rkw)
            elif dom_kind == "hexagon":
                rve_i.initialize_hexagonal_rve(**rkw)
            else:
                verts = rkw.pop("vertices")
                rve_i.initialize_polygon_rve(verts, **rkw)

            if "iterations_max" in skw and "max_iterations" not in skw:
                skw["max_iterations"] = skw.pop("iterations_max")
            skw.setdefault("seed", _derive_subseed(seed_i, 41))
            pack_res = rve_i.solve(**skw)

            if config.void_kwargs is not None:
                vkw = dict(config.void_kwargs)
                n_p = int(vkw.pop("num_pores", vkw.pop("num_voids", 3)))
                vvf = float(vkw.pop("void_vf", 0.05))
                vkw.setdefault("seed", _derive_subseed(seed_i, 79))
                void_res = rve_i.insert_pores(n_p, void_vf=vvf, **vkw)
            return rve_i, pack_res, void_res

        if mode == "porous_2d":
            rve_v2 = VoidPackingRVE2D()
            dom_kind = _resolve_2d_domain_kind(rkw)
            if "num_pores" in rkw and "num_voids" not in rkw:
                rkw["num_voids"] = rkw.pop("num_pores")
            if (
                "num_voids" not in rkw
                and "shape_descriptors" not in rkw
                and "contours" not in rkw
            ):
                rkw["num_voids"] = 5
            rkw.setdefault("seed", seed_i)
            if dom_kind == "rectangle":
                rve_v2.initialize_rectangle_rve(**rkw)
            elif dom_kind == "hexagon":
                rve_v2.initialize_hexagonal_rve(**rkw)
            else:
                verts = rkw.pop("vertices")
                rve_v2.initialize_polygon_rve(verts, **rkw)

            if "iterations_max" in skw and "max_iterations" not in skw:
                skw["max_iterations"] = skw.pop("iterations_max")
            skw.setdefault("seed", _derive_subseed(seed_i, 43))
            pack_res = rve_v2.solve(**skw)
            return rve_v2, pack_res, None

        if mode == "cylinders_3d":
            from fiber_matrix.generation.cylinder_packing_3d import (
                DeformableCylinderRVE3D,
            )

            rve_c3 = DeformableCylinderRVE3D()
            if "num_fibers" not in rkw:
                rkw["num_fibers"] = len(rkw["radii"]) if "radii" in rkw else 4
            rkw.setdefault("seed", seed_i)
            rve_c3.initialize_box_rve(**rkw)

            if "max_iterations" in skw and "iterations_max" not in skw:
                skw["iterations_max"] = skw.pop("max_iterations")
            pack_res = rve_c3.solve(**skw)

            if config.void_kwargs is not None:
                vkw = dict(config.void_kwargs)
                n_v = int(vkw.pop("num_voids", vkw.pop("num_pores", 3)))
                vvf_3 = vkw.pop("void_vf", 0.05)
                vkw.setdefault("seed", _derive_subseed(seed_i, 83))
                void_res = rve_c3.insert_voids(n_v, void_vf=vvf_3, **vkw)
            return rve_c3, pack_res, void_res

        if mode == "nurbs_particles_3d":
            from fiber_matrix.generation.nurbs_packing_3d import (
                RigidNURBSPackingRVE3D,
            )

            rve_n3 = RigidNURBSPackingRVE3D()
            if "num_fibers" in rkw and "num_particles" not in rkw:
                rkw["num_particles"] = rkw.pop("num_fibers")
            if "shape_descriptors" in rkw and rkw["shape_descriptors"] is not None:
                rkw["shape_descriptors"] = _seed_unseeded_3d_descriptors(
                    rkw["shape_descriptors"], _derive_subseed(seed_i, 13)
                )
            if "num_particles" not in rkw:
                if "shapes" in rkw and rkw["shapes"] is not None:
                    rkw["num_particles"] = len(rkw["shapes"])
                elif "shape_descriptors" in rkw and rkw["shape_descriptors"] is not None:
                    rkw["num_particles"] = len(rkw["shape_descriptors"])
                else:
                    rkw["num_particles"] = 4
            rkw.setdefault("seed", seed_i)
            rve_n3.initialize_box_rve(**rkw)

            if "max_iterations" in skw and "iterations_max" not in skw:
                skw["iterations_max"] = skw.pop("max_iterations")
            pack_res = rve_n3.solve(**skw)

            if config.void_kwargs is not None:
                vkw = dict(config.void_kwargs)
                n_v = int(vkw.pop("num_voids", vkw.pop("num_pores", 3)))
                vvf_3 = vkw.pop("void_vf", 0.05)
                vkw.setdefault("seed", _derive_subseed(seed_i, 89))
                void_res = rve_n3.insert_voids(n_v, void_vf=vvf_3, **vkw)
            return rve_n3, pack_res, void_res

        if mode == "porous_3d":
            from fiber_matrix.generation.void_insertion_3d import VoidPackingRVE3D

            rve_v3 = VoidPackingRVE3D()
            if "num_pores" in rkw and "num_voids" not in rkw:
                rkw["num_voids"] = rkw.pop("num_pores")
            if "shape_descriptors" in rkw and rkw["shape_descriptors"] is not None:
                rkw["shape_descriptors"] = _seed_unseeded_3d_descriptors(
                    rkw["shape_descriptors"], _derive_subseed(seed_i, 17)
                )
            if "num_voids" not in rkw:
                if "shapes" in rkw and rkw["shapes"] is not None:
                    rkw["num_voids"] = len(rkw["shapes"])
                elif "shape_descriptors" in rkw and rkw["shape_descriptors"] is not None:
                    rkw["num_voids"] = len(rkw["shape_descriptors"])
                else:
                    rkw["num_voids"] = 4
            rkw.setdefault("seed", seed_i)
            rve_v3.initialize_box_rve(**rkw)

            if "max_iterations" in skw and "iterations_max" not in skw:
                skw["max_iterations"] = skw.pop("iterations_max")
            pack_res = rve_v3.solve(**skw)
            return rve_v3, pack_res, None

        raise ValueError(f"Unhandled ensemble mode {mode!r}.")

    def _mesh_single_realization(
        self,
        mode: str,
        rve: Any,
        mesh_stem: str,
        *,
        mesh_size_factor: Optional[float],
        mesh_controls: Optional[MeshControls],
        mesh_kwargs: Mapping[str, Any],
    ) -> Tuple[Any, str, str, int]:
        """Mesh a single solved RVE realization and return ``(mesh_res, msh_path, vtk_path, dim)``."""
        mkw = dict(mesh_kwargs)
        mkw["visualize_gui"] = False
        if mesh_size_factor is not None:
            mkw.setdefault("mesh_size_factor", float(mesh_size_factor))
        if mesh_controls is not None:
            mkw["mesh_controls"] = mesh_controls

        if mode == "extruded_3d":
            mkw.setdefault("thickness", float(getattr(rve, "_ensemble_thickness", 1.0)))
            mkw.setdefault("periodic_z", bool(getattr(rve, "_ensemble_periodic_z", False)))
            mkw.setdefault(
                "check_periodicity",
                _has_periodic_2d(rve.boundaries) or bool(mkw["periodic_z"]),
            )
            mres = rve.create_3d_mesh(mesh_name=mesh_stem, **mkw)
            dim = 3
        elif mode == "shaped_2d" and getattr(rve, "pores", None):
            from fiber_matrix.meshing.irregular_mesher_2d import IrregularMesher2D

            mkw.setdefault("check_periodicity", _has_periodic_2d(rve.boundaries))
            mkw.setdefault("inclusion_group_name", "Fibers")
            mres = IrregularMesher2D(mesh_name=mesh_stem).create_mesh(
                particles=rve.fibers,
                boundaries=rve.boundaries,
                voids=getattr(rve, "pores"),
                **mkw,
            )
            dim = 2
        elif mode in _MODES_2D:
            mkw.setdefault("check_periodicity", _has_periodic_2d(rve.boundaries))
            mres = rve.create_mesh(mesh_name=mesh_stem, **mkw)
            dim = 2
        elif mode in _MODES_3D:
            mkw.setdefault("check_periodicity", bool(any(rve.domain.periodic_axes)))
            mres = rve.create_mesh(mesh_name=mesh_stem, **mkw)
            dim = 3
        else:
            # Custom mode
            if not hasattr(rve, "create_mesh"):
                raise ValueError(
                    f"Realization object of type {type(rve).__name__} has no create_mesh() method."
                )
            if hasattr(rve, "domain") and getattr(rve, "domain", None) is not None:
                mkw.setdefault("check_periodicity", bool(any(rve.domain.periodic_axes)))
                dim = 3
            elif hasattr(rve, "boundaries"):
                mkw.setdefault("check_periodicity", _has_periodic_2d(rve.boundaries))
                dim = 2
            else:
                dim = 2
            sig = inspect.signature(rve.create_mesh)
            if "mesh_controls" not in sig.parameters and not any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            ):
                mkw.pop("mesh_controls", None)
            if "visualize_gui" not in sig.parameters and not any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            ):
                mkw.pop("visualize_gui", None)
            mres = rve.create_mesh(mesh_stem, **mkw)

        msh_p = str(getattr(mres, "msh_path", f"{mesh_stem}.msh"))
        vtk_p = str(getattr(mres, "vtk_path", f"{mesh_stem}.vtk"))
        return mres, msh_p, vtk_p, dim

    def _execute(
        self,
        config: SVEEnsembleConfig,
        *,
        do_mesh: bool,
        realization_builder: Optional[Callable[..., Any]] = None,
        realization_callback: Optional[Callable[[RealizationRecord], Any]] = None,
    ) -> SVEEnsembleResult:
        if not isinstance(config, SVEEnsembleConfig):
            raise ValueError(
                f"config must be an SVEEnsembleConfig instance, got {type(config).__name__}."
            )

        seeds = derive_realization_seeds(
            config.num_realizations,
            master_seed=config.master_seed,
            seeds=config.seeds,
        )

        out_dir_path: Optional[Path] = None
        if do_mesh:
            out_dir_path = (
                Path(config.output_dir)
                if config.output_dir is not None
                else Path("sve_meshes")
            )
            out_dir_path.mkdir(parents=True, exist_ok=True)

        records: List[RealizationRecord] = []
        ens_dim: Optional[int] = None

        for idx, seed_i in enumerate(seeds):
            with _isolated_rng_context(seed_i):
                rve_obj, pack_res, void_res = self._build_single_realization(
                    config, idx, seed_i, realization_builder
                )
                dim_i = self._mode_dimension(config.mode, rve_obj)
                if ens_dim is None:
                    ens_dim = dim_i

                base_metrics = _extract_builtin_realization_metrics(
                    config.mode, rve_obj, pack_res, void_res
                )
                rec = RealizationRecord(
                    index=idx,
                    seed=int(seed_i),
                    rve=rve_obj,
                    packing_result=pack_res,
                    mesh_result=None,
                    msh_path=None,
                    vtk_path=None,
                    metrics=base_metrics,
                )

                if do_mesh:
                    assert out_dir_path is not None
                    stem = str(
                        out_dir_path / f"{config.mesh_prefix}_r{idx:03d}_seed{seed_i}"
                    )
                    mres, msh_p, vtk_p, mesh_dim = self._mesh_single_realization(
                        config.mode,
                        rve_obj,
                        stem,
                        mesh_size_factor=config.mesh_size_factor,
                        mesh_controls=config.mesh_controls,
                        mesh_kwargs=config.mesh_kwargs,
                    )
                    rec.mesh_result = mres
                    rec.msh_path = msh_p
                    rec.vtk_path = vtk_p
                    rec.metrics.update(_extract_mesh_metrics(mres, mesh_dim, rve_obj))

                _apply_callback_metrics(rec, realization_callback)
                records.append(rec)

        stats = compute_ensemble_statistics(
            [r.metrics for r in records],
            seeds=seeds,
            confidence_level=config.confidence_level,
        )
        return SVEEnsembleResult(
            config=config,
            dimension=int(ens_dim if ens_dim is not None else 0),
            seeds=seeds,
            realizations=tuple(records),
            statistics=stats,
        )

    def generate(
        self,
        config: SVEEnsembleConfig,
        *,
        realization_builder: Optional[Callable[..., Any]] = None,
        realization_callback: Optional[
            Callable[[RealizationRecord], Optional[Union[float, Mapping[str, float]]]]
        ] = None,
    ) -> SVEEnsembleResult:
        """Generate all SVE microstructure realizations without meshing (step 1 of 2).

        Parameters
        ----------
        config : SVEEnsembleConfig
            Ensemble configuration.
        realization_builder : Optional[Callable[..., Any]], optional
            Custom builder callable required when ``config.mode == "custom"``.
            Supports call signatures ``builder(index, seed, config)``,
            ``builder(index, seed)``, or ``builder(seed)`` (also recognizing
            explicit ``(seed, index[, config])`` parameter names).
        realization_callback : Optional[Callable[[RealizationRecord], Union[float, Mapping[str, float]]]], optional
            Optional per-realization scalar or mapping QoI callback.
        """
        return self._execute(
            config,
            do_mesh=False,
            realization_builder=realization_builder,
            realization_callback=realization_callback,
        )

    def run(
        self,
        config: SVEEnsembleConfig,
        *,
        realization_builder: Optional[Callable[..., Any]] = None,
        realization_callback: Optional[
            Callable[[RealizationRecord], Optional[Union[float, Mapping[str, float]]]]
        ] = None,
    ) -> SVEEnsembleResult:
        """Execute SVE ensemble generation and (when ``config.generate_meshes=True``) batch meshing.

        Parameters
        ----------
        config : SVEEnsembleConfig
            Ensemble configuration.
        realization_builder : Optional[Callable[..., Any]], optional
            Custom builder callable required when ``config.mode == "custom"``.
            Supports call signatures ``builder(index, seed, config)``,
            ``builder(index, seed)``, or ``builder(seed)`` (also recognizing
            explicit ``(seed, index[, config])`` parameter names).
        realization_callback : Optional[Callable[[RealizationRecord], Union[float, Mapping[str, float]]]], optional
            Optional per-realization scalar or mapping QoI callback.
        """
        return self._execute(
            config,
            do_mesh=bool(config.generate_meshes),
            realization_builder=realization_builder,
            realization_callback=realization_callback,
        )

    def mesh_ensemble(
        self,
        ensemble: SVEEnsembleResult,
        *,
        output_dir: Optional[Union[str, Path]] = None,
        mesh_prefix: Optional[str] = None,
        mesh_size_factor: Optional[float] = None,
        mesh_controls: Optional[MeshControls] = None,
        mesh_kwargs: Optional[Mapping[str, Any]] = None,
        callback: Optional[
            Callable[[RealizationRecord], Optional[Union[float, Mapping[str, float]]]]
        ] = None,
        realization_callback: Optional[
            Callable[[RealizationRecord], Optional[Union[float, Mapping[str, float]]]]
        ] = None,
    ) -> SVEEnsembleResult:
        """Batch-mesh all realizations of an existing ensemble and recompute statistics."""
        if not isinstance(ensemble, SVEEnsembleResult):
            raise ValueError(
                f"ensemble must be an SVEEnsembleResult, got {type(ensemble).__name__}."
            )
        if callback is not None and realization_callback is not None:
            raise ValueError("Specify at most one of callback or realization_callback.")
        eff_cb = callback if callback is not None else realization_callback

        cfg = ensemble.config
        eff_out_dir = Path(
            output_dir
            if output_dir is not None
            else (cfg.output_dir if cfg.output_dir is not None else "sve_meshes")
        )
        eff_out_dir.mkdir(parents=True, exist_ok=True)

        eff_prefix = str(mesh_prefix if mesh_prefix is not None else cfg.mesh_prefix)
        if not eff_prefix.strip():
            raise ValueError("mesh_prefix must be a non-empty string.")

        eff_msf = (
            mesh_size_factor
            if mesh_size_factor is not None
            else cfg.mesh_size_factor
        )
        eff_controls = (
            mesh_controls if mesh_controls is not None else cfg.mesh_controls
        )
        if eff_controls is not None and not isinstance(eff_controls, MeshControls):
            raise ValueError(
                f"mesh_controls must be a MeshControls instance or None, got {type(eff_controls).__name__}."
            )

        eff_mkw: Dict[str, Any] = dict(cfg.mesh_kwargs)
        if mesh_kwargs is not None:
            eff_mkw.update(mesh_kwargs)

        meshed_records: List[RealizationRecord] = []
        ens_dim = ensemble.dimension

        for orig in ensemble.realizations:
            with _isolated_rng_context(orig.seed):
                stem = str(
                    eff_out_dir / f"{eff_prefix}_r{orig.index:03d}_seed{orig.seed}"
                )
                mres, msh_p, vtk_p, mesh_dim = self._mesh_single_realization(
                    cfg.mode,
                    orig.rve,
                    stem,
                    mesh_size_factor=eff_msf,
                    mesh_controls=eff_controls,
                    mesh_kwargs=eff_mkw,
                )
                if ens_dim == 0:
                    ens_dim = mesh_dim
                new_metrics = dict(orig.metrics)
                new_metrics.update(_extract_mesh_metrics(mres, mesh_dim, orig.rve))
                rec_m = RealizationRecord(
                    index=orig.index,
                    seed=orig.seed,
                    rve=orig.rve,
                    packing_result=orig.packing_result,
                    mesh_result=mres,
                    msh_path=msh_p,
                    vtk_path=vtk_p,
                    metrics=new_metrics,
                )
                _apply_callback_metrics(rec_m, eff_cb)
                meshed_records.append(rec_m)

        updated_cfg = _dc_replace(
            cfg,
            generate_meshes=True,
            output_dir=eff_out_dir,
            mesh_prefix=eff_prefix,
            mesh_size_factor=eff_msf,
            mesh_controls=eff_controls,
            mesh_kwargs=eff_mkw,
        )
        stats = compute_ensemble_statistics(
            [r.metrics for r in meshed_records],
            seeds=ensemble.seeds,
            confidence_level=cfg.confidence_level,
        )
        return SVEEnsembleResult(
            config=updated_cfg,
            dimension=int(ens_dim),
            seeds=ensemble.seeds,
            realizations=tuple(meshed_records),
            statistics=stats,
        )


def run_sve_ensemble(
    config: SVEEnsembleConfig,
    *,
    realization_builder: Optional[Callable[..., Any]] = None,
    realization_callback: Optional[
        Callable[[RealizationRecord], Optional[Union[float, Mapping[str, float]]]]
    ] = None,
) -> SVEEnsembleResult:
    """Convenience entrypoint executing :meth:`SVEEnsembleRunner.run`.

    Parameters
    ----------
    config : SVEEnsembleConfig
        Ensemble configuration.
    realization_builder : Optional[Callable[..., Any]], optional
        Custom builder callable required when ``config.mode == "custom"``.
        Supports call signatures ``builder(index, seed, config)``,
        ``builder(index, seed)``, or ``builder(seed)`` (also recognizing
        explicit ``(seed, index[, config])`` parameter names).
    realization_callback : Optional[Callable[[RealizationRecord], Union[float, Mapping[str, float]]]], optional
        Optional per-realization scalar or mapping QoI callback.
    """
    return SVEEnsembleRunner().run(
        config,
        realization_builder=realization_builder,
        realization_callback=realization_callback,
    )
