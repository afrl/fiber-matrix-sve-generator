"""Black-box acceptance tests for R3:
- Multi-seed 2D and 3D SVE ensemble generation (`SVEEnsembleConfig`,
  `SVEEnsembleRunner`, `run_sve_ensemble`, `derive_realization_seeds`)
- RNG isolation, seed reproducibility, and distinct per-realization morphologies
- One-shot and two-step batch meshing (including custom `MeshControls`)
- Independent NumPy/SciPy verification of all `EnsembleStatisticsReport` /
  `MetricEnsembleSummary` statistics to `1e-12` tolerance, plus JSON/CSV export.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import random
from typing import Dict, List, Mapping, Sequence

import numpy as np
import pytest
from scipy import stats as sp_stats

from fiber_matrix.analysis.ensemble_stats import (
    EnsembleStatisticsReport,
    MetricEnsembleSummary,
    compute_ensemble_statistics,
)
from fiber_matrix.generation.ensemble import (
    RealizationRecord,
    SVEEnsembleConfig,
    SVEEnsembleResult,
    SVEEnsembleRunner,
    derive_realization_seeds,
    run_sve_ensemble,
)
from fiber_matrix.meshing.gmsh_mesher_3d_packing import verify_3d_volume_mesh
from fiber_matrix.meshing.mesh_controls import MeshControls, verify_2d_mesh
from fiber_matrix.models.boundary import BoundaryType
from fiber_matrix.models.cross_section import CrossSection2D


# ---------------------------------------------------------------------------
# Independent Statistical Reference Yardstick (1e-12 Tolerance)
# ---------------------------------------------------------------------------


def _independent_metric_summary(
    vals: Sequence[float], confidence_level: float = 0.95
) -> Dict[str, object]:
    arr = np.asarray(vals, dtype=np.float64)
    n = len(arr)
    assert n >= 1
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
    run_mean = tuple(float(np.mean(arr[: k + 1])) for k in range(n))
    run_std = tuple(
        0.0 if k == 0 else float(np.std(arr[: k + 1], ddof=1)) for k in range(n)
    )
    run_sem = tuple(run_std[k] / math.sqrt(float(k + 1)) for k in range(n))
    return {
        "count": n,
        "values": tuple(float(x) for x in arr),
        "mean": mean,
        "std": std,
        "pop_std": pop_std,
        "variance": var,
        "pop_variance": pop_var,
        "sem": sem,
        "confidence_level": confidence_level,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "cov": cov,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "median": float(np.median(arr)),
        "q25": q25,
        "q75": q75,
        "iqr": q75 - q25,
        "p05": float(np.percentile(arr, 5.0)),
        "p95": float(np.percentile(arr, 95.0)),
        "running_mean": run_mean,
        "running_std": run_std,
        "running_sem": run_sem,
    }


def _assert_summary_matches_reference(
    summary: MetricEnsembleSummary, vals: Sequence[float], confidence_level: float = 0.95
) -> None:
    ref = _independent_metric_summary(vals, confidence_level=confidence_level)
    assert summary.count == ref["count"]
    assert np.allclose(summary.values, ref["values"], rtol=1e-12, atol=1e-12)
    for scalar_key in (
        "mean",
        "std",
        "pop_std",
        "variance",
        "pop_variance",
        "sem",
        "confidence_level",
        "ci_low",
        "ci_high",
        "cov",
        "min",
        "max",
        "median",
        "q25",
        "q75",
        "iqr",
        "p05",
        "p95",
    ):
        got = float(getattr(summary, scalar_key))
        exp = float(ref[scalar_key])
        assert math.isclose(got, exp, rel_tol=1e-12, abs_tol=1e-12), (
            f"Mismatch in {summary.name}.{scalar_key}: got {got!r}, expected {exp!r}"
        )
    for seq_key in ("running_mean", "running_std", "running_sem"):
        got_seq = getattr(summary, seq_key)
        exp_seq = ref[seq_key]
        assert len(got_seq) == len(exp_seq)
        assert np.allclose(got_seq, exp_seq, rtol=1e-12, atol=1e-12), (
            f"Mismatch in {summary.name}.{seq_key}: got {got_seq!r}, expected {exp_seq!r}"
        )


def _assert_full_report_matches_realizations(
    report: EnsembleStatisticsReport,
    records: Sequence[RealizationRecord],
    confidence_level: float = 0.95,
) -> None:
    all_keys = sorted({k for r in records for k in r.metrics.keys()})
    assert set(report.metrics.keys()) == set(all_keys)
    for key in all_keys:
        vals = [
            float(r.metrics[key])
            for r in records
            if key in r.metrics and math.isfinite(float(r.metrics[key]))
        ]
        _assert_summary_matches_reference(report[key], vals, confidence_level=confidence_level)


# ---------------------------------------------------------------------------
# 1. Pure Ensemble Statistics & Deterministic Seed Derivation
# ---------------------------------------------------------------------------


class TestEnsembleStatisticsAndSeedDerivation:
    def test_compute_ensemble_statistics_exact_match_and_edge_cases(self, tmp_path: Path):
        rows = [
            {"stiffness": 142.3, "vf": 0.30, "zero_mean": -1.5},
            {"stiffness": 148.9, "vf": 0.30, "zero_mean": 0.0},
            {"stiffness": 139.4, "vf": 0.30, "zero_mean": 1.5},
            {"stiffness": 151.2, "vf": 0.30, "zero_mean": 0.5},
            {"stiffness": 145.0, "vf": 0.30, "zero_mean": -0.5},
        ]
        rep = compute_ensemble_statistics(rows, seeds=[11, 22, 33, 44, 55], confidence_level=0.90)
        assert isinstance(rep, EnsembleStatisticsReport)
        assert rep.num_realizations == 5
        assert rep.seeds == (11, 22, 33, 44, 55)
        for k in ("stiffness", "vf", "zero_mean"):
            _assert_summary_matches_reference(
                rep[k], [r[k] for r in rows], confidence_level=0.90
            )
        assert rep["vf"].sem == 0.0
        assert rep["vf"].ci_low == rep["vf"].ci_high == 0.30
        assert rep["zero_mean"].cov == 0.0

        json_path = rep.save_json(tmp_path / "stats.json")
        loaded = json.loads(json_path.read_text(encoding="utf-8"))
        assert loaded["num_realizations"] == 5
        assert math.isclose(loaded["metrics"]["stiffness"]["mean"], rep["stiffness"].mean, rel_tol=1e-12)

        # Single-realization (N=1) edge case
        rep_one = compute_ensemble_statistics([{"x": 4.2}], seeds=[7])
        _assert_summary_matches_reference(rep_one["x"], [4.2])

    def test_derive_realization_seeds_determinism_uniqueness_and_validation(self):
        s1 = derive_realization_seeds(8, master_seed=2026)
        s2 = derive_realization_seeds(8, master_seed=2026)
        s3 = derive_realization_seeds(8, master_seed=2027)
        assert s1 == s2
        assert s1 != s3
        assert len(s1) == 8 and len(set(s1)) == 8
        assert all(isinstance(x, int) and not isinstance(x, bool) and x > 0 for x in s1)

        explicit = derive_realization_seeds(3, seeds=[101, 202, 303])
        assert explicit == (101, 202, 303)

        with pytest.raises(ValueError):
            derive_realization_seeds(0)
        with pytest.raises(ValueError):
            derive_realization_seeds(3, seeds=[10, 10, 20])  # duplicates rejected
        with pytest.raises(ValueError):
            derive_realization_seeds(3, seeds=[10, 20])  # length mismatch
        with pytest.raises(ValueError):
            derive_realization_seeds(2, seeds=[-1, 5])
        with pytest.raises(ValueError):
            derive_realization_seeds(2, seeds=[True, False])  # type: ignore[list-item]


# ---------------------------------------------------------------------------
# 2. Reproducibility, RNG Isolation & All 2D / 3D SVE Modes
# ---------------------------------------------------------------------------


class TestSVEEnsemble2DAnd3DModes:
    def test_rng_state_isolation_and_exact_reproducibility_2d_and_3d(self):
        # Record unperturbed RNG continuation
        np.random.seed(7777)
        random.seed(6666)
        expected_np = np.random.rand(6)
        expected_py = [random.random() for _ in range(6)]

        # Re-seed identically, run both a 2D and a 3D ensemble, then draw from caller RNGs
        np.random.seed(7777)
        random.seed(6666)

        cfg_2d = SVEEnsembleConfig(
            mode="irregular_2d",
            num_realizations=3,
            master_seed=515,
            rve_kwargs={"num_particles": 4, "vf": 0.24, "equivalent_radius": 0.8},
            solve_kwargs={"min_distance": 0.08},
        )
        ens_2d_a = run_sve_ensemble(cfg_2d)

        cfg_3d = SVEEnsembleConfig(
            mode="nurbs_particles_3d",
            num_realizations=3,
            seeds=(11, 22, 33),
            rve_kwargs={"num_particles": 2, "vf": 0.10, "equivalent_radius": 0.8},
            solve_kwargs={"min_spacing_ratio": 0.06, "iterations_max": 250},
        )
        ens_3d_a = run_sve_ensemble(cfg_3d)

        actual_np = np.random.rand(6)
        actual_py = [random.random() for _ in range(6)]
        assert np.allclose(actual_np, expected_np, atol=0.0), "Caller NumPy RNG state was mutated!"
        assert actual_py == expected_py, "Caller Python random state was mutated!"

        # Re-running with identical configs reproduces bit-for-bit identical microstructures
        ens_2d_b = run_sve_ensemble(cfg_2d)
        ens_3d_b = run_sve_ensemble(cfg_3d)

        for ra, rb in zip(ens_2d_a.realizations, ens_2d_b.realizations):
            assert ra.seed == rb.seed
            for pa, pb in zip(ra.rve.particles, rb.rve.particles):
                assert np.allclose(pa.center, pb.center, atol=0.0)
                assert math.isclose(pa.angle, pb.angle, abs_tol=0.0)
                assert np.allclose(pa.world_outer_polygon(64), pb.world_outer_polygon(64), atol=0.0)

        for ra, rb in zip(ens_3d_a.realizations, ens_3d_b.realizations):
            assert ra.seed == rb.seed
            for pa, pb in zip(ra.rve.particles, rb.rve.particles):
                assert np.allclose(pa.position, pb.position, atol=0.0)
                assert np.allclose(pa.quaternion, pb.quaternion, atol=0.0)

        # Distinct realization seeds within an ensemble produce distinct positions & irregular shapes
        r0_2d, r1_2d = ens_2d_a.realizations[0], ens_2d_a.realizations[1]
        assert not np.allclose(r0_2d.rve.particles[0].center, r1_2d.rve.particles[0].center)
        assert not np.allclose(
            r0_2d.rve.particles[0].section.sample_polygon(64),
            r1_2d.rve.particles[0].section.sample_polygon(64),
        )
        r0_3d, r1_3d = ens_3d_a.realizations[0], ens_3d_a.realizations[1]
        assert not np.allclose(r0_3d.rve.particles[0].position, r1_3d.rve.particles[0].position)
        assert not np.allclose(
            r0_3d.rve.particles[0].shape.surface.control_points,
            r1_3d.rve.particles[0].shape.surface.control_points,
        )

    @pytest.mark.parametrize(
        "mode,expected_dim,rve_kwargs,solve_kwargs",
        [
            ("circular_2d", 2, {"num_fibers": 4, "vf": 0.25, "avg_diam": 2.0}, {"min_spacing_ratio": 0.10}),
            (
                "shaped_2d",
                2,
                {"num_fibers": 4, "vf": 0.22, "section": CrossSection2D.elliptical(1.1, 0.7)},
                {"min_distance": 0.08},
            ),
            ("irregular_2d", 2, {"num_particles": 4, "vf": 0.22, "equivalent_radius": 0.85}, {"min_distance": 0.08}),
            ("porous_2d", 2, {"num_voids": 4, "void_vf": 0.12, "equivalent_radius": 0.75}, {"min_distance": 0.08}),
            ("extruded_3d", 3, {"num_fibers": 3, "vf": 0.22, "avg_diam": 2.0}, {"min_spacing_ratio": 0.10}),
            (
                "cylinders_3d",
                3,
                {"num_fibers": 3, "vf": 0.14, "avg_diam": 1.0, "box_dims": (4.2, 4.2, 4.5), "fiber_length": 3.2},
                {"min_spacing_ratio": 0.06, "iterations_max": 300},
            ),
            (
                "nurbs_particles_3d",
                3,
                {"num_particles": 3, "vf": 0.11, "equivalent_radius": 0.80},
                {"min_spacing_ratio": 0.06, "iterations_max": 300},
            ),
            ("porous_3d", 3, {"num_voids": 3, "void_vf": 0.10}, {}),
        ],
    )
    def test_all_eight_builtin_2d_and_3d_modes_and_statistics(
        self, mode: str, expected_dim: int, rve_kwargs: Dict, solve_kwargs: Dict
    ):
        cfg = SVEEnsembleConfig(
            mode=mode,
            num_realizations=3,
            master_seed=909,
            rve_kwargs=rve_kwargs,
            solve_kwargs=solve_kwargs,
            generate_meshes=False,
        )
        res = run_sve_ensemble(cfg)
        assert isinstance(res, SVEEnsembleResult)
        assert res.dimension == expected_dim
        assert len(res.realizations) == 3

        for rec in res.realizations:
            assert "inclusion_fraction" in rec.metrics
            assert "void_fraction" in rec.metrics
            assert "matrix_fraction" in rec.metrics
            assert "mean_nearest_neighbor_distance" in rec.metrics
            assert math.isfinite(rec.metrics["mean_nearest_neighbor_distance"])
            assert rec.metrics["mean_nearest_neighbor_distance"] > 0.0

        _assert_full_report_matches_realizations(res.statistics, res.realizations)

    def test_secondary_void_kwargs_and_custom_mode(self):
        # Solid 2D irregular RVE + secondary void_kwargs
        cfg_hybrid = SVEEnsembleConfig(
            mode="irregular_2d",
            num_realizations=3,
            master_seed=44,
            rve_kwargs={"num_particles": 4, "vf": 0.20, "equivalent_radius": 0.85},
            solve_kwargs={"min_distance": 0.08},
            void_kwargs={"num_pores": 2, "void_vf": 0.05, "min_distance": 0.06},
        )
        res_h = run_sve_ensemble(cfg_hybrid)
        for rec in res_h.realizations:
            assert rec.metrics["num_inclusions"] == 4.0
            assert rec.metrics["num_voids"] == 2.0
            assert rec.metrics["void_fraction"] > 0.03
        _assert_full_report_matches_realizations(res_h.statistics, res_h.realizations)

        # Custom builder mode
        def _builder(idx: int, seed: int):
            rng = np.random.default_rng(seed)
            val = float(rng.uniform(0.2, 0.4))
            return {"custom_obj": idx, "val": val}

        cfg_custom = SVEEnsembleConfig(mode="custom", num_realizations=4, master_seed=77)
        res_c = run_sve_ensemble(
            cfg_custom,
            realization_builder=_builder,
            realization_callback=lambda rec: {"custom_val": rec.rve["val"], "idx_sq": float(rec.index**2)},
        )
        assert len(res_c.realizations) == 4
        _assert_full_report_matches_realizations(res_c.statistics, res_c.realizations)

    def test_custom_mode_realization_builder_three_arg_signatures(self):
        """Regression test: 3-arg custom realization_builder receives exact
        `(index, seed, config)` and also handles parameter names `(seed, index, config)`.
        """
        cfg = SVEEnsembleConfig(
            mode="custom",
            num_realizations=3,
            seeds=(1001, 2002, 3003),
        )

        seen_canonical: List[tuple] = []

        def _builder_index_seed_config(index: int, seed: int, config: SVEEnsembleConfig):
            seen_canonical.append((index, seed, config))
            return {"idx": index, "seed": seed}

        res_canon = run_sve_ensemble(
            cfg,
            realization_builder=_builder_index_seed_config,
            realization_callback=lambda rec: {"seed_metric": float(rec.rve["seed"])},
        )
        assert len(seen_canonical) == 3
        for expected_idx, (got_idx, got_seed, got_cfg) in enumerate(seen_canonical):
            assert 0 <= got_idx < cfg.num_realizations
            assert got_idx == expected_idx
            assert got_seed in res_canon.seeds
            assert got_seed == res_canon.seeds[expected_idx]
            assert got_cfg == cfg

        seen_reversed: List[tuple] = []

        def _builder_seed_index_config(seed: int, index: int, config: SVEEnsembleConfig):
            seen_reversed.append((index, seed, config))
            return {"idx": index, "seed": seed}

        res_rev = run_sve_ensemble(
            cfg,
            realization_builder=_builder_seed_index_config,
            realization_callback=lambda rec: {"seed_metric": float(rec.rve["seed"])},
        )
        assert len(seen_reversed) == 3
        for expected_idx, (got_idx, got_seed, got_cfg) in enumerate(seen_reversed):
            assert 0 <= got_idx < cfg.num_realizations
            assert got_idx == expected_idx
            assert got_seed in res_rev.seeds
            assert got_seed == res_rev.seeds[expected_idx]
            assert got_cfg == cfg


# ---------------------------------------------------------------------------
# 3. Batch Meshing (One-Shot & Two-Step) + JSON/CSV Export
# ---------------------------------------------------------------------------


class TestSVEEnsembleBatchMeshingAndExport:
    def test_2d_one_shot_batch_meshing_with_mesh_controls_and_exports(self, tmp_path: Path):
        out_dir = tmp_path / "ens_2d_meshes"
        cfg = SVEEnsembleConfig(
            mode="irregular_2d",
            num_realizations=3,
            master_seed=314,
            rve_kwargs={
                "num_particles": 3,
                "vf": 0.22,
                "equivalent_radius": 0.85,
                "boundary_type": BoundaryType.PERIODIC,
            },
            solve_kwargs={"min_distance": 0.10},
            generate_meshes=True,
            output_dir=out_dir,
            mesh_prefix="irreg2d",
            mesh_controls=MeshControls(element_order=2, element_type="tri", mesh_size=0.80),
        )
        res = run_sve_ensemble(
            cfg,
            realization_callback=lambda rec: {"nodes_per_elem": rec.metrics["mesh_num_nodes"] / rec.metrics["mesh_num_elements"]},
        )
        assert len(res.realizations) == 3
        for rec in res.realizations:
            assert rec.msh_path is not None and Path(rec.msh_path).is_file()
            assert rec.vtk_path is not None and Path(rec.vtk_path).is_file()
            assert rec.metrics["mesh_inverted_elements"] == 0.0
            assert rec.metrics["mesh_min_jacobian"] > 0.0
            q2 = verify_2d_mesh(rec.msh_path, rec.rve.boundaries, check_periodicity=True)
            assert q2.passed and q2.element_order == 2 and q2.periodicity_passed

        _assert_full_report_matches_realizations(res.statistics, res.realizations)
        assert "nodes_per_elem" in res.statistics.metrics

        # Verify JSON & CSV export fidelity
        json_file = res.save_summary_json(tmp_path / "ens2d_summary.json")
        csv_file = res.save_realizations_csv(tmp_path / "ens2d_realizations.csv")
        assert json_file.is_file() and csv_file.is_file()

        jdata = json.loads(json_file.read_text(encoding="utf-8"))
        assert math.isclose(
            jdata["metrics"]["mesh_inclusion_fraction"]["mean"],
            res.statistics["mesh_inclusion_fraction"].mean,
            rel_tol=1e-12,
        )
        with csv_file.open("r", encoding="utf-8", newline="") as f:
            reader = list(csv.DictReader(f))
        assert len(reader) == 3
        for row, rec in zip(reader, res.realizations):
            assert int(row["seed"]) == rec.seed
            assert math.isclose(float(row["mesh_num_elements"]), rec.metrics["mesh_num_elements"], rel_tol=1e-12)

    def test_3d_two_step_generate_then_mesh_ensemble(self, tmp_path: Path):
        runner = SVEEnsembleRunner()
        cfg_3d = SVEEnsembleConfig(
            mode="cylinders_3d",
            num_realizations=3,
            seeds=(17, 29, 43),
            rve_kwargs={
                "num_fibers": 2,
                "vf": 0.12,
                "avg_diam": 1.0,
                "box_dims": (4.0, 4.0, 4.5),
                "fiber_length": 3.2,
                "boundary_type": BoundaryType.PERIODIC,
            },
            solve_kwargs={"min_spacing_ratio": 0.08, "iterations_max": 300},
            generate_meshes=False,
        )
        unmeshed = runner.generate(cfg_3d)
        assert all(r.mesh_result is None for r in unmeshed.realizations)

        meshed = runner.mesh_ensemble(
            unmeshed,
            output_dir=tmp_path / "ens_3d_meshes",
            mesh_prefix="cyl3d",
            mesh_controls=MeshControls(element_order=1, element_type="tet", mesh_size=1.10),
            callback=lambda rec: float(rec.mesh_result.num_elements),
        )
        assert len(meshed.realizations) == 3
        for rec in meshed.realizations:
            assert rec.msh_path is not None and Path(rec.msh_path).is_file()
            assert rec.vtk_path is not None and Path(rec.vtk_path).is_file()
            q3 = verify_3d_volume_mesh(rec.msh_path, rec.rve.domain, check_periodicity=True)
            assert q3.passed and q3.conformal_interface and q3.periodicity_passed
            assert rec.metrics["mesh_inverted_elements"] == 0.0
            assert rec.metrics["mesh_min_jacobian"] > 0.0

        _assert_full_report_matches_realizations(meshed.statistics, meshed.realizations)
