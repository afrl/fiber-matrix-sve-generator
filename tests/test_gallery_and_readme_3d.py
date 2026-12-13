"""Phase B black-box acceptance tests for 3D gallery assets, standalone 3D
example scripts, README.md documentation/snippets, and dependency integrity.
"""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
import re
import tomllib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import pytest


REPO_ROOT = Path(__file__).resolve().parent.parent
README_PATH = REPO_ROOT / "README.md"
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"

EXPECTED_2D_GALLERY_ASSETS = [
    "docs/assets/gallery/gallery_overview.png",
    "docs/assets/gallery/periodic_square_sve.png",
    "docs/assets/gallery/periodic_hexagonal_sve.png",
    "docs/assets/gallery/polydisperse_sve.png",
    "docs/assets/gallery/bimodal_hybrid_sve.png",
    "docs/assets/gallery/composite_ply_mixed_sve.png",
    "docs/assets/gallery/symmetric_sve.png",
    "docs/assets/gallery/packing_relaxation.gif",
]

EXPECTED_3D_GALLERY_ASSETS = [
    "docs/assets/gallery/gallery_3d_overview.png",
    "docs/assets/gallery/cylinders_3d_periodic_misaligned.png",
    "docs/assets/gallery/cylinders_3d_finite_bending.png",
    "docs/assets/gallery/cylinders_3d_continuous.png",
    "docs/assets/gallery/cylinders_3d_relaxation.gif",
    "docs/assets/gallery/nurbs_3d_periodic_particles.png",
    "docs/assets/gallery/nurbs_3d_mixed_boundary.png",
    "docs/assets/gallery/nurbs_3d_relaxation.gif",
    "docs/assets/gallery/voids_3d_cylinders_periodic.png",
    "docs/assets/gallery/voids_3d_nurbs_coalesced.png",
    "docs/assets/gallery/voids_3d_relaxation.gif",
]

STANDALONE_3D_BUILDERS = [
    "examples/deformable_cylinders_periodic_3d.py",
    "examples/deformable_cylinders_bending_3d.py",
    "examples/continuous_cylinders_3d.py",
    "examples/nurbs_particles_periodic_3d.py",
    "examples/nurbs_particles_mixed_3d.py",
    "examples/voids_in_cylinders_periodic_3d.py",
    "examples/voids_in_nurbs_coalesced_3d.py",
]

GALLERY_3D_SCRIPT = "examples/generate_gallery_3d.py"


def _extract_readme_image_paths(readme_text: str) -> list[str]:
    md_imgs = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", readme_text)
    html_imgs = re.findall(r'<img\s+[^>]*src="([^"]+)"', readme_text)
    return md_imgs + html_imgs


def _extract_readme_python_blocks(readme_text: str) -> list[str]:
    return re.findall(r"```python\s*\n(.*?)```", readme_text, flags=re.DOTALL)


def _assert_valid_gallery_png(path: Path) -> None:
    assert path.is_file(), f"Missing gallery PNG: {path}"
    assert path.stat().st_size > 1000, f"Gallery PNG unexpectedly small: {path}"
    with Image.open(path) as img:
        assert img.format == "PNG"
        w, h = img.size
        assert w >= 200 and h >= 200, f"Unexpectedly tiny gallery PNG {path}: {w}x{h}"
        arr = np.asarray(img.convert("RGB"), dtype=np.float64)
        assert float(np.std(arr)) > 3.0, f"Gallery PNG appears blank: {path}"


def _assert_valid_gallery_gif(path: Path) -> None:
    assert path.is_file(), f"Missing gallery GIF: {path}"
    assert path.stat().st_size > 1000, f"Gallery GIF unexpectedly small: {path}"
    with Image.open(path) as img:
        assert img.format == "GIF"
        n_frames = int(getattr(img, "n_frames", 1))
        assert n_frames >= 2, f"Expected multi-frame GIF (>=2 frames) at {path}, got {n_frames}"

        sample_indices = sorted({0, n_frames // 2, n_frames - 1})
        sampled = {}
        for idx in sample_indices:
            img.seek(idx)
            arr = np.asarray(img.convert("RGB"), dtype=np.float64)
            assert float(np.std(arr)) > 3.0, f"Gallery GIF {path} frame {idx} appears blank"
            sampled[idx] = arr

        diff = float(np.mean(np.abs(sampled[n_frames - 1] - sampled[0])))
        assert diff > 0.3, f"Gallery GIF {path} shows no visible progression between start and end"


class TestGalleryAssetsAndReadmeLinks:
    def test_all_2d_and_3d_gallery_assets_linked_and_valid(self):
        readme_text = README_PATH.read_text(encoding="utf-8")
        linked_imgs = _extract_readme_image_paths(readme_text)
        linked_set = set(linked_imgs)

        for rel in EXPECTED_2D_GALLERY_ASSETS:
            assert rel in linked_set, f"Existing 2D gallery asset link missing from README.md: {rel}"
        for rel in EXPECTED_3D_GALLERY_ASSETS:
            assert rel in linked_set, f"New 3D gallery asset link missing from README.md: {rel}"

        # Validate every local linked gallery image/GIF in README.md
        for rel in linked_imgs:
            if rel.startswith(("http://", "https://")):
                continue
            asset_path = REPO_ROOT / rel
            if asset_path.suffix.lower() == ".png":
                _assert_valid_gallery_png(asset_path)
            elif asset_path.suffix.lower() == ".gif":
                _assert_valid_gallery_gif(asset_path)
            else:
                assert asset_path.is_file() and asset_path.stat().st_size > 0

    def test_all_readme_example_script_links_exist_and_parse(self):
        readme_text = README_PATH.read_text(encoding="utf-8")
        example_links = re.findall(r"\]\((examples/[^)]+\.py)\)", readme_text)
        assert len(example_links) >= 10

        for rel in STANDALONE_3D_BUILDERS + [GALLERY_3D_SCRIPT]:
            assert rel in example_links, f"Expected 3D example link missing from README.md: {rel}"

        for rel in sorted(set(example_links)):
            script_path = REPO_ROOT / rel
            assert script_path.is_file(), f"Linked example script missing: {rel}"
            source = script_path.read_text(encoding="utf-8")
            ast.parse(source, filename=str(script_path))


class TestStandalone3DExampleModules:
    @pytest.mark.parametrize("rel_path", STANDALONE_3D_BUILDERS + [GALLERY_3D_SCRIPT])
    def test_3d_example_scripts_parse_and_expose_entrypoints(self, rel_path):
        script_path = REPO_ROOT / rel_path
        assert script_path.is_file(), f"Missing 3D example script: {rel_path}"
        source = script_path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(script_path))

        top_funcs = {
            node.name for node in tree.body if isinstance(node, ast.FunctionDef)
        }
        assert "main" in top_funcs, f"{rel_path} missing top-level main()"
        if rel_path in STANDALONE_3D_BUILDERS:
            assert "build_rve" in top_funcs, f"{rel_path} missing top-level build_rve()"

        # Import module safely (without running __main__) and confirm callables
        spec = importlib.util.spec_from_file_location(script_path.stem, script_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        assert callable(getattr(mod, "main", None))
        if rel_path in STANDALONE_3D_BUILDERS:
            assert callable(getattr(mod, "build_rve", None))


class TestReadme3DQuickStartSnippets:
    def test_all_readme_python_blocks_parse_and_3d_snippets_execute(
        self, tmp_path, monkeypatch
    ):
        readme_text = README_PATH.read_text(encoding="utf-8")
        py_blocks = _extract_readme_python_blocks(readme_text)
        assert len(py_blocks) >= 5

        for idx, block in enumerate(py_blocks):
            ast.parse(block, filename=f"README.md#python-block-{idx}")

        # Identify the 3D Quick Start blocks (deformable cylinders, rigid NURBS,
        # voids in cylinders, & standalone porous voids)
        blocks_3d = [
            block
            for block in py_blocks
            if ("DeformableCylinderRVE3D" in block)
            or ("RigidNURBSPackingRVE3D" in block)
            or ("VoidPackingRVE3D" in block)
        ]
        assert len(blocks_3d) == 4, (
            f"Expected 4 3D Quick Start Python blocks in README.md, found {len(blocks_3d)}"
        )

        try:
            for idx, code in enumerate(blocks_3d):
                run_dir = tmp_path / f"readme_snippet_{idx}"
                run_dir.mkdir(parents=True, exist_ok=True)
                monkeypatch.chdir(run_dir)
                ns: dict = {}
                exec(compile(code, f"README.md#3d-snippet-{idx}", "exec"), ns, ns)
                plt.close("all")

                # Verify snippet actually produced expected non-empty mesh & figure artifacts
                produced = list(run_dir.iterdir())
                suffixes = {p.suffix.lower() for p in produced if p.is_file() and p.stat().st_size > 0}
                assert ".msh" in suffixes, f"3D snippet {idx} did not produce .msh output"
                assert ".png" in suffixes, f"3D snippet {idx} did not produce .png output"
                if ".animate(" in code:
                    assert ".gif" in suffixes, f"3D snippet {idx} did not produce .gif output"
        finally:
            plt.close("all")


class TestDependencyIntegrity:
    def test_pyproject_toml_dependencies_strictly_original_six(self):
        data = tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))
        deps = set(data["project"]["dependencies"])
        assert deps == {"numpy", "scipy", "gmsh", "matplotlib", "Pillow", "PythonCDT"}
