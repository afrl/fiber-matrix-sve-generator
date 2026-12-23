"""Black-box acceptance tests for R4 & Package Integration:
- Public exports on `fiber_matrix`, `fiber_matrix.meshing`, and `fiber_matrix.analysis`
  plus `FiberRVE` facade `mesh_controls` integration
- End-to-end headless execution of the 3 new runnable example scripts
  (`irregular_shapes_and_voids_2d.py`, `mesh_controls_and_convergence.py`,
  `sve_ensemble_2d_3d.py`)
- Documentation completeness (`docs/`, `mkdocs.yml`, `README.md`, `examples/README.md`),
  preservation of 3D void docs in `build_docs.py`, and clean `build_docs.py --offline`
  / `mkdocs build` site generation.
"""

from __future__ import annotations

import ast
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

import fiber_matrix
import fiber_matrix.analysis as analysis_pkg
import fiber_matrix.meshing as meshing_pkg
from fiber_matrix.rve import FiberRVE


REPO_ROOT = Path(__file__).resolve().parent.parent

EXPECTED_TOP_LEVEL_EXPORTS = [
    # R1
    "ParticleShapeDescriptor2D",
    "VoidShapeDescriptor2D",
    "generate_irregular_particle_2d",
    "generate_irregular_void_2d",
    "IrregularParticle2D",
    "IrregularVoid2D",
    "compute_2d_pair_boundary_distance",
    "ClearanceReport2D",
    "compute_2d_packing_clearance",
    "IrregularParticleRVE2D",
    "VoidPackingRVE2D",
    "IrregularMesh2DResult",
    "IrregularMesher2D",
    "VoidMesher2D",
    # R2
    "MeshControls",
    "Mesh2DResult",
    "Mesh2DQualityReport",
    "verify_2d_mesh",
    "MeshRefinementLevel",
    "QoIConvergenceMetrics",
    "MeshConvergenceResult",
    "evaluate_convergence_metrics",
    "run_mesh_convergence",
    # R3
    "MetricEnsembleSummary",
    "EnsembleStatisticsReport",
    "compute_ensemble_statistics",
    "derive_realization_seeds",
    "SVEEnsembleConfig",
    "RealizationRecord",
    "SVEEnsembleResult",
    "SVEEnsembleRunner",
    "run_sve_ensemble",
]

EXPECTED_MESHING_EXPORTS = [
    "MeshControls",
    "Mesh2DResult",
    "Mesh2DQualityReport",
    "verify_2d_mesh",
    "IrregularMesher2D",
    "VoidMesher2D",
    "IrregularMesh2DResult",
    "MeshRefinementLevel",
    "QoIConvergenceMetrics",
    "MeshConvergenceResult",
    "evaluate_convergence_metrics",
    "run_mesh_convergence",
]

EXPECTED_ANALYSIS_EXPORTS = [
    "MetricEnsembleSummary",
    "EnsembleStatisticsReport",
    "compute_ensemble_statistics",
]

NEW_EXAMPLE_SCRIPTS = [
    "examples/irregular_shapes_and_voids_2d.py",
    "examples/mesh_controls_and_convergence.py",
    "examples/sve_ensemble_2d_3d.py",
]


class TestPublicPackageExportsAndFacade:
    def test_top_level_and_subpackage_exports(self):
        all_set = set(getattr(fiber_matrix, "__all__", ()))
        for sym in EXPECTED_TOP_LEVEL_EXPORTS:
            assert hasattr(fiber_matrix, sym), f"Missing `fiber_matrix.{sym}`"
            assert sym in all_set, f"`{sym}` missing from `fiber_matrix.__all__`"

        for sym in EXPECTED_MESHING_EXPORTS:
            assert hasattr(meshing_pkg, sym), f"Missing `fiber_matrix.meshing.{sym}`"

        for sym in EXPECTED_ANALYSIS_EXPORTS:
            assert hasattr(analysis_pkg, sym), f"Missing `fiber_matrix.analysis.{sym}`"

    def test_fiber_rve_facade_mesh_controls_2d_and_3d(self, tmp_path: Path):
        mc_cls = getattr(fiber_matrix, "MeshControls")
        rve = FiberRVE()
        rve.initialize_rectangle_rve(num_fibers=2, vf=0.20, avg_diam=2.0)
        rve.place_initial_fibers()
        rve.solve_fiber_locations(0.10, min_distance=0.15)

        res_2d = rve.create_mesh(
            mesh_name=str(tmp_path / "rve_facade_2d"),
            check_periodicity=True,
            mesh_controls=mc_cls(element_order=2, element_type="tri", mesh_size=0.80),
        )
        assert res_2d.element_order == 2
        assert res_2d.inverted_element_count == 0
        assert res_2d.periodicity_passed

        res_3d = rve.create_3d_mesh(
            mesh_name=str(tmp_path / "rve_facade_3d"),
            thickness=2.2,
            z_layers=2,
            check_periodicity=True,
            mesh_controls=mc_cls(element_order=1, element_type="prism", mesh_size=0.90),
        )
        assert res_3d.inverted_element_count == 0
        assert res_3d.periodicity_passed


class TestNewRunnableExamplesR4:
    @pytest.mark.parametrize("rel_path", NEW_EXAMPLE_SCRIPTS)
    def test_example_script_parses_exposes_entrypoints_and_executes_headless(
        self, rel_path: str
    ):
        script_path = REPO_ROOT / rel_path
        assert script_path.is_file(), f"Missing example script: {rel_path}"

        src = script_path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(script_path))
        top_funcs = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
        assert "main" in top_funcs, f"{rel_path} must define top-level main()"
        if rel_path == "examples/irregular_shapes_and_voids_2d.py":
            assert "build_rve" in top_funcs, f"{rel_path} must define top-level build_rve()"

        spec = importlib.util.spec_from_file_location(script_path.stem, script_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        assert callable(getattr(mod, "main", None))

        env = os.environ.copy()
        env["LIBGL_ALWAYS_SOFTWARE"] = "1"
        env["MPLBACKEND"] = "Agg"
        env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")

        proc = subprocess.run(
            [sys.executable, str(script_path)],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=90,
        )
        assert proc.returncode == 0, (
            f"{rel_path} exited with {proc.returncode}.\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )

        out_dir = REPO_ROOT / "examples" / "output"
        assert out_dir.is_dir()
        non_empty_outputs = [
            p for p in out_dir.rglob("*") if p.is_file() and p.stat().st_size > 0
        ]
        assert len(non_empty_outputs) > 0


class TestDocumentationAndBuildDocsR4:
    def test_readme_examples_readme_and_docs_pages_cover_r1_r2_r3(self):
        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        ex_readme = (REPO_ROOT / "examples" / "README.md").read_text(encoding="utf-8")
        mkdocs_yml = (REPO_ROOT / "mkdocs.yml").read_text(encoding="utf-8")
        build_docs_src = (REPO_ROOT / "build_docs.py").read_text(encoding="utf-8")

        for rel in NEW_EXAMPLE_SCRIPTS:
            name = Path(rel).name
            assert name in ex_readme, f"{name} missing from examples/README.md"
            assert rel in readme or name in readme, f"{rel} missing from README.md"

        expected_docs = [
            "docs/irregular_shapes_2d.md",
            "docs/mesh_controls_and_convergence.md",
            "docs/sve_ensembles.md",
            "docs/api/analysis.md",
        ]
        for drel in expected_docs:
            dpath = REPO_ROOT / drel
            assert dpath.is_file() and dpath.stat().st_size > 100, f"Missing/empty doc page: {drel}"
            short_rel = drel.removeprefix("docs/")
            assert short_rel in mkdocs_yml, f"{short_rel} missing from mkdocs.yml nav"

        # Verify 3D void docs are preserved in both tracked docs/ and build_docs.py
        assert "fiber_matrix.models.void_3d" in (REPO_ROOT / "docs/api/models.md").read_text(encoding="utf-8")
        assert "fiber_matrix.models.void_3d" in build_docs_src
        assert "fiber_matrix.generation.void_insertion_3d" in (REPO_ROOT / "docs/api/generation.md").read_text(encoding="utf-8")
        assert "fiber_matrix.generation.void_insertion_3d" in build_docs_src
        assert "void_mesh_size" in (REPO_ROOT / "docs/3d_meshing.md").read_text(encoding="utf-8")
        assert "void_mesh_size" in build_docs_src

        # Verify custom realization_builder signature documentation in docs/sve_ensembles.md
        sve_doc = (REPO_ROOT / "docs/sve_ensembles.md").read_text(encoding="utf-8")
        assert "realization_builder(index, seed, config)" in sve_doc
        assert "realization_builder(seed, index, config)" not in sve_doc

    def test_build_docs_offline_in_isolated_workspace_and_sync_check(self, tmp_path: Path):
        """Run `build_docs.py --offline` in an isolated temp workspace (without
        mutating repo files) and verify exit 0, generated HTML pages, and exact
        sync between `build_docs.py` output and tracked `docs/` + `mkdocs.yml`.
        """
        work = tmp_path / "doc_build"
        work.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_ROOT / "build_docs.py", work / "build_docs.py")
        os.symlink(REPO_ROOT / "fiber_matrix", work / "fiber_matrix")
        (work / "docs").mkdir(parents=True, exist_ok=True)
        os.symlink(REPO_ROOT / "docs" / "assets", work / "docs" / "assets")

        env = os.environ.copy()
        env["LIBGL_ALWAYS_SOFTWARE"] = "1"
        env["MPLBACKEND"] = "Agg"
        env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")

        proc = subprocess.run(
            [sys.executable, "build_docs.py", "--offline"],
            cwd=str(work),
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert proc.returncode == 0, (
            f"build_docs.py --offline failed ({proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )

        site_dir = work / "site"
        for html_rel in (
            "index.html",
            "3d_meshing.html",
            "irregular_shapes_2d.html",
            "mesh_controls_and_convergence.html",
            "sve_ensembles.html",
            "api/models.html",
            "api/generation.html",
            "api/meshing.html",
            "api/meshing_3d.html",
            "api/analysis.html",
        ):
            hp = site_dir / html_rel
            assert hp.is_file() and hp.stat().st_size > 500, f"Missing built HTML page: {html_rel}"

        # Confirm build_docs.py output is in sync with repository mkdocs.yml and docs/*.md
        assert (work / "mkdocs.yml").read_text(encoding="utf-8") == (
            REPO_ROOT / "mkdocs.yml"
        ).read_text(encoding="utf-8")
        for gen_md in (work / "docs").rglob("*.md"):
            rel_md = gen_md.relative_to(work)
            repo_md = REPO_ROOT / rel_md
            assert repo_md.is_file(), f"build_docs.py generated untracked doc page: {rel_md}"
            assert gen_md.read_text(encoding="utf-8") == repo_md.read_text(encoding="utf-8"), (
                f"{rel_md} in repo is out of sync with build_docs.py!"
            )
