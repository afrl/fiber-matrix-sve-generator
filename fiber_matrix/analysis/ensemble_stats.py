"""Aggregated statistical summaries across multi-seed SVE realizations.

Provides:
- :class:`MetricEnsembleSummary`: exact sample and population statistics,
  standard error of the mean, two-sided Student-*t* confidence interval,
  order statistics/percentiles, and cumulative running estimators over
  realizations ``1 .. N``.
- :class:`EnsembleStatisticsReport`: multi-metric ensemble statistics report
  with dictionary-style lookup and JSON export.
- :func:`compute_ensemble_statistics`: pure NumPy/SciPy statistical aggregator
  over per-realization scalar metric dictionaries.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from scipy import stats as sp_stats


@dataclass(frozen=True)
class MetricEnsembleSummary:
    """Statistical summary of a single scalar metric across ``N`` SVE realizations."""

    name: str
    count: int
    values: Tuple[float, ...]
    mean: float
    std: float
    pop_std: float
    variance: float
    pop_variance: float
    sem: float
    confidence_level: float
    ci_low: float
    ci_high: float
    cov: float
    min: float
    max: float
    median: float
    q25: float
    q75: float
    iqr: float
    p05: float
    p95: float
    running_mean: Tuple[float, ...]
    running_std: Tuple[float, ...]
    running_sem: Tuple[float, ...]

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable dictionary representation of this summary."""
        return {
            "name": str(self.name),
            "count": int(self.count),
            "values": [float(v) for v in self.values],
            "mean": float(self.mean),
            "std": float(self.std),
            "pop_std": float(self.pop_std),
            "variance": float(self.variance),
            "pop_variance": float(self.pop_variance),
            "sem": float(self.sem),
            "confidence_level": float(self.confidence_level),
            "ci_low": float(self.ci_low),
            "ci_high": float(self.ci_high),
            "cov": float(self.cov),
            "min": float(self.min),
            "max": float(self.max),
            "median": float(self.median),
            "q25": float(self.q25),
            "q75": float(self.q75),
            "iqr": float(self.iqr),
            "p05": float(self.p05),
            "p95": float(self.p95),
            "running_mean": [float(v) for v in self.running_mean],
            "running_std": [float(v) for v in self.running_std],
            "running_sem": [float(v) for v in self.running_sem],
        }


@dataclass(frozen=True)
class EnsembleStatisticsReport:
    """Aggregated ensemble statistics across all tracked scalar metrics."""

    num_realizations: int
    seeds: Tuple[int, ...]
    confidence_level: float
    metrics: Dict[str, MetricEnsembleSummary]

    def __getitem__(self, metric_name: str) -> MetricEnsembleSummary:
        return self.metrics[metric_name]

    def __contains__(self, metric_name: object) -> bool:
        return metric_name in self.metrics

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable dictionary representation of the report."""
        return {
            "num_realizations": int(self.num_realizations),
            "seeds": [int(s) for s in self.seeds],
            "confidence_level": float(self.confidence_level),
            "metrics": {k: v.to_dict() for k, v in self.metrics.items()},
        }

    def save_json(self, path: Union[str, Path]) -> Path:
        """Write this report to ``path`` as formatted UTF-8 JSON and return ``Path(path)``."""
        out_path = Path(path)
        if out_path.parent and str(out_path.parent) != ".":
            out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(self.to_dict(), indent=2) + "\n",
            encoding="utf-8",
        )
        return out_path


def _summarize_single_metric(
    name: str,
    vals: Sequence[float],
    confidence_level: float,
) -> MetricEnsembleSummary:
    arr = np.asarray(vals, dtype=np.float64)
    n = int(arr.size)
    if n < 1:
        raise ValueError(f"Metric {name!r} has no finite observations.")

    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if n >= 2 else 0.0
    pop_std = float(np.std(arr, ddof=0))
    var = float(np.var(arr, ddof=1)) if n >= 2 else 0.0
    pop_var = float(np.var(arr, ddof=0))
    sem = std / math.sqrt(float(n)) if n >= 2 else 0.0

    if n >= 2 and sem > 0.0:
        alpha = 1.0 - confidence_level
        t_crit = float(sp_stats.t.ppf(1.0 - 0.5 * alpha, df=n - 1))
        ci_low = mean - t_crit * sem
        ci_high = mean + t_crit * sem
    else:
        ci_low = mean
        ci_high = mean

    cov = std / abs(mean) if abs(mean) > 1e-15 else 0.0
    q25 = float(np.percentile(arr, 25.0))
    q75 = float(np.percentile(arr, 75.0))
    iqr = q75 - q25
    p05 = float(np.percentile(arr, 5.0))
    p95 = float(np.percentile(arr, 95.0))

    run_mean = tuple(float(np.mean(arr[: k + 1])) for k in range(n))
    run_std = tuple(
        0.0 if k == 0 else float(np.std(arr[: k + 1], ddof=1)) for k in range(n)
    )
    run_sem = tuple(run_std[k] / math.sqrt(float(k + 1)) for k in range(n))

    return MetricEnsembleSummary(
        name=str(name),
        count=n,
        values=tuple(float(x) for x in arr),
        mean=mean,
        std=std,
        pop_std=pop_std,
        variance=var,
        pop_variance=pop_var,
        sem=sem,
        confidence_level=float(confidence_level),
        ci_low=ci_low,
        ci_high=ci_high,
        cov=cov,
        min=float(np.min(arr)),
        max=float(np.max(arr)),
        median=float(np.median(arr)),
        q25=q25,
        q75=q75,
        iqr=iqr,
        p05=p05,
        p95=p95,
        running_mean=run_mean,
        running_std=run_std,
        running_sem=run_sem,
    )


def compute_ensemble_statistics(
    realization_metrics: Sequence[Mapping[str, float]],
    *,
    seeds: Optional[Sequence[int]] = None,
    confidence_level: float = 0.95,
) -> EnsembleStatisticsReport:
    """Aggregate sample/population moments, Student-*t* CIs, quantiles, and running stats.

    Parameters
    ----------
    realization_metrics : Sequence[Mapping[str, float]]
        Non-empty sequence of per-realization scalar metric mappings.
    seeds : Optional[Sequence[int]], optional
        Realization seeds corresponding to ``realization_metrics``. Defaults to
        ``(0, 1, ..., N - 1)`` when omitted.
    confidence_level : float, optional
        Two-sided Student-*t* confidence level strictly in ``(0, 1)``. Default ``0.95``.

    Returns
    -------
    EnsembleStatisticsReport
    """
    if isinstance(confidence_level, (bool, np.bool_)):
        raise ValueError("confidence_level must be a float strictly in (0, 1), got bool.")
    try:
        conf = float(confidence_level)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"confidence_level must be a float strictly in (0, 1), got {confidence_level!r}."
        ) from exc
    if not math.isfinite(conf) or not (0.0 < conf < 1.0):
        raise ValueError(
            f"confidence_level must lie strictly in (0, 1), got {confidence_level!r}."
        )

    if isinstance(realization_metrics, (str, bytes, Mapping)):
        raise ValueError(
            "realization_metrics must be a non-empty sequence of metric mappings."
        )
    rows = list(realization_metrics)
    n_rows = len(rows)
    if n_rows < 1:
        raise ValueError("realization_metrics must contain at least 1 realization.")
    for idx, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ValueError(
                f"realization_metrics[{idx}] must be a Mapping, got {type(row).__name__}."
            )

    if seeds is None:
        seeds_tuple = tuple(range(n_rows))
    else:
        raw_seeds = list(seeds)
        if len(raw_seeds) != n_rows:
            raise ValueError(
                f"seeds length ({len(raw_seeds)}) must match len(realization_metrics) ({n_rows})."
            )
        parsed_seeds: List[int] = []
        for idx, s in enumerate(raw_seeds):
            if isinstance(s, (bool, np.bool_)) or not isinstance(s, (int, np.integer)):
                raise ValueError(
                    f"seeds[{idx}] must be a non-boolean integer, got {s!r}."
                )
            parsed_seeds.append(int(s))
        seeds_tuple = tuple(parsed_seeds)

    ordered_keys: List[str] = []
    seen_keys: set[str] = set()
    for row in rows:
        for raw_key in row.keys():
            key = str(raw_key)
            if key not in seen_keys:
                seen_keys.add(key)
                ordered_keys.append(key)

    summaries: Dict[str, MetricEnsembleSummary] = {}
    for key in ordered_keys:
        vals: List[float] = []
        for idx, row in enumerate(rows):
            if key not in row or row[key] is None:
                continue
            raw_v = row[key]
            if isinstance(raw_v, (bool, np.bool_)):
                raise ValueError(
                    f"Metric {key!r} at realization {idx} must be numeric, got bool."
                )
            try:
                fval = float(raw_v)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Metric {key!r} at realization {idx} is not convertible to float: {raw_v!r}."
                ) from exc
            if math.isnan(fval):
                continue
            if not math.isfinite(fval):
                raise ValueError(
                    f"Metric {key!r} at realization {idx} must be finite, got {raw_v!r}."
                )
            vals.append(fval)

        if vals:
            summaries[key] = _summarize_single_metric(key, vals, conf)

    return EnsembleStatisticsReport(
        num_realizations=n_rows,
        seeds=seeds_tuple,
        confidence_level=conf,
        metrics=summaries,
    )
