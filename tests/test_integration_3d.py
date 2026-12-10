import ast
import math
from pathlib import Path
import tomllib

import numpy as np
import pytest

import fiber_matrix
from fiber_matrix import (
    BeamEndCondition,
    BoundaryType,
    BoxDomain3D,
    ClosedNURBSShape,
    CylinderPackingResult,
    DeformableCylinder3D,
    DeformableCylinderPackingSolver3D,
    DeformableCylinderRVE3D,
    EulerBernoulliBeam1D,
    EulerBernoulliBeam3D,
    FiberRVE,
    NURBSPackingResult,
    NURBSSurface,
    ParticleShapeDescriptor,
    PlanarBoundary3D,
    RigidNURBSPackingRVE3D,
    RigidNURBSPackingSolver3D,
    RigidNURBSParticle3D,
    generate_nerds_nurbs_particle,
    verify_cylinder_packing,
    verify_nurbs_packing_independent,
)

REPO_ROOT = Path(__file__).resolve().parent.parent

NEW_CORE_MODULES = [
    "fiber_matrix/models/boundary_3d.py",
    "fiber_matrix/models/beam.py",
    "fiber_matrix/models/cylinder_3d.py",
    "fiber_matrix/generation/cylinder_packing_3d.py",
    "fiber_matrix/models/nurbs.py",
    "fiber_matrix/models/nurbs_generator.py",
    "fiber_matrix/models/rigid_particle_3d.py",
    "fiber_matrix/generation/nurbs_collision.py",
    "fiber_matrix/generation/nurbs_packing_3d.py",
]

FORBIDDEN_IMPORT_ROOTS = {
    "geomdl",
    "nurbs",
    "trimesh",
    "pybullet",
    "fcl",
    "python_fcl",
    "open3d",
    "pyvista",
    "vtk",
    "shapely",
    "gmsh",
    "pythoncdt",
    "PythonCDT",
    "cdt",
    "splipy",
    "nurbs_python",
    "pygalmesh",
    "meshio",
    "pymeshlab",
    "subprocess",
    "pty",
    "ctypes",
    "cffi",
    "cupy",
    "jax",
    "torch",
    "tensorflow",
    "numba",
    "pycuda",
    "pyopencl",
}

FORBIDDEN_SUBMODULES = {
    "scipy.interpolate",
}

FORBIDDEN_CALL_NAMES = {"exec", "eval", "__import__", "compile"}
FORBIDDEN_ATTR_CALLS = {
    ("os", "system"),
    ("os", "popen"),
    ("os", "spawnl"),
    ("os", "spawnlp"),
    ("os", "spawnv"),
    ("os", "spawnvp"),
    ("os", "execl"),
    ("os", "execv"),
    ("shutil", "which"),
    ("importlib", "import_module"),
}


class TestTopLevelPublicAPI:
    def test_top_level_exports_complete_and_2d_rve_preserved(self):
        expected_exports = {
            # Preserved 2D exports
            "FiberRVE",
            "BoundaryType",
            # Milestone A
            "PlanarBoundary3D",
            "BoxDomain3D",
            # Milestone B
            "BeamEndCondition",
            "EulerBernoulliBeam1D",
            "EulerBernoulliBeam3D",
            "DeformableCylinder3D",
            "DeformableCylinderPackingSolver3D",
            "DeformableCylinderRVE3D",
            "CylinderPackingResult",
            "verify_cylinder_packing",
            # Milestone C
            "NURBSSurface",
            "ClosedNURBSShape",
            "ParticleShapeDescriptor",
            "generate_nerds_nurbs_particle",
            "RigidNURBSParticle3D",
            "RigidNURBSPackingSolver3D",
            "RigidNURBSPackingRVE3D",
            "NURBSPackingResult",
            "verify_nurbs_packing_independent",
        }
        assert expected_exports.issubset(set(fiber_matrix.__all__))
        for sym in expected_exports:
            assert hasattr(fiber_matrix, sym), f"Missing top-level export: {sym}"

        # Backward-compatibility smoke test for existing 2D FiberRVE
        np.random.seed(2026)
        rve_2d = FiberRVE()
        rve_2d.initialize_rectangle_rve(
            num_fibers=8, vf=0.35, avg_diam=1.0, boundary_type=BoundaryType.PERIODIC
        )
        rve_2d.place_initial_fibers()
        iters = rve_2d.solve_fiber_locations(min_spacing_ratio=0.05)
        assert iters >= 1
        assert len(rve_2d.fibers) == 8


class TestEndToEndMisalignmentExploration:
    def test_fiber_misalignment_sweep_and_reproducibility(self):
        # Nominal 3x3 periodic array: aligned (0 deg) has clean clearance and zero bending;
        # increasing misalignment (8 deg, 14 deg) induces crossing contacts and beam bending.
        spacing = 1.4
        box_dims = (3.0 * spacing, 3.0 * spacing, 12.0)
        grid_midpoints = [
            np.array([(ix + 0.5) * spacing, (iy + 0.5) * spacing, 6.0], dtype=np.float64)
            for ix in range(3)
            for iy in range(3)
        ]

        def _run_sweep(misalignment_std_deg: float, seed: int) -> tuple[CylinderPackingResult, BoxDomain3D]:
            rve = DeformableCylinderRVE3D()
            rve.initialize_box_rve(
                num_fibers=9,
                vf=0.25,
                avg_diam=1.0,
                box_dims=box_dims,
                fiber_length=8.0,
                boundary_type=BoundaryType.PERIODIC,
                misalignment_std_deg=misalignment_std_deg,
                max_misalignment_deg=25.0,
                youngs_modulus=1.0,
                end_condition=BeamEndCondition.SIMPLY_SUPPORTED,
                num_elements=8,
                initial_midpoints=grid_midpoints,
                seed=seed,
            )
            res = rve.solve(min_spacing_ratio=0.05, iterations_max=600)
            return res, rve.domain

        res_0, dom_0 = _run_sweep(0.0, seed=512)
        res_8, dom_8 = _run_sweep(8.0, seed=512)
        res_14, dom_14 = _run_sweep(14.0, seed=512)

        for res, dom in [(res_0, dom_0), (res_8, dom_8), (res_14, dom_14)]:
            assert res.converged is True
            report = verify_cylinder_packing(
                res.cylinders, dom, min_gap=0.05, tol=1e-4
            )
            assert report.passed is True
            assert report.max_overlap <= 1e-4
            assert report.max_boundary_violation <= 1e-4
            assert report.max_equilibrium_residual < 1e-8

        # Aligned configuration remains undeformed (zero bending)
        assert res_0.max_deflection <= 1e-10
        assert res_0.total_bending_energy <= 1e-12
        assert res_0.mean_misalignment_deg <= 1e-10

        # Misaligned configurations exhibit genuine contact-induced bending deformation
        for res_m in (res_8, res_14):
            assert res_m.max_deflection > 1e-3
            assert res_m.total_bending_energy > 0.0
            assert res_m.mean_rms_tangent_misalignment_deg > 1.0
            assert res_m.mean_max_bending_angle_deg > 0.0

        # Monotonically informative misalignment trend
        assert (
            res_0.mean_rms_tangent_misalignment_deg
            < res_8.mean_rms_tangent_misalignment_deg
            < res_14.mean_rms_tangent_misalignment_deg
        )

        # Strict seed reproducibility
        res_14_repeat, _ = _run_sweep(14.0, seed=512)
        assert res_14_repeat.iterations == res_14.iterations
        assert math.isclose(
            res_14_repeat.total_bending_energy,
            res_14.total_bending_energy,
            rel_tol=1e-12,
            abs_tol=1e-12,
        )
        for c1, c2 in zip(res_14.cylinders, res_14_repeat.cylinders):
            np.testing.assert_allclose(c1.midpoint, c2.midpoint, atol=1e-12)
            np.testing.assert_allclose(c1.dofs_1, c2.dofs_1, atol=1e-12)
            np.testing.assert_allclose(c1.dofs_2, c2.dofs_2, atol=1e-12)


class TestEndToEndRigidNURBSPacking:
    @pytest.mark.parametrize(
        "btypes,vf,seed",
        [
            (BoundaryType.PERIODIC, 0.16, 1001),
            (BoundaryType.FINITE, 0.12, 1002),
            (BoundaryType.SYMMETRIC, 0.12, 1003),
            ((BoundaryType.PERIODIC, BoundaryType.PERIODIC, BoundaryType.FINITE), 0.14, 1004),
        ],
    )
    def test_multi_particle_nurbs_packing_and_independent_verification(
        self, btypes, vf, seed
    ):
        rve = RigidNURBSPackingRVE3D()
        rve.initialize_box_rve(
            num_particles=5,
            vf=vf,
            equivalent_radius=1.0,
            boundary_type=btypes,
            roughness=0.22,
            angularity=0.45,
            seed=seed,
        )
        init_sigs = [p.shape.rigidity_signature() for p in rve.particles]
        assert len(set(init_sigs)) == 5

        min_spacing_ratio = 0.04
        min_gap = 2.0 * 1.0 * min_spacing_ratio
        result = rve.solve(min_spacing_ratio=min_spacing_ratio, iterations_max=500)
        assert result.converged is True

        report = verify_nurbs_packing_independent(
            result.particles,
            rve.domain,
            min_gap=min_gap,
            initial_signatures=init_sigs,
            tol=1e-3,
        )
        assert report.passed is True
        assert len(report.intersecting_pairs) == 0
        assert report.penetrating_point_count == 0
        assert report.min_clearance >= min_gap - 1e-3
        assert report.max_boundary_violation <= 1e-3
        assert report.rigidity_preserved is True

    def test_end_to_end_nurbs_reproducibility(self):
        def _pack():
            rve = RigidNURBSPackingRVE3D()
            rve.initialize_box_rve(
                num_particles=4,
                vf=0.15,
                equivalent_radius=1.0,
                boundary_type=BoundaryType.PERIODIC,
                seed=2025,
            )
            return rve.solve(min_spacing_ratio=0.04, iterations_max=400)

        r1 = _pack()
        r2 = _pack()
        assert r1.converged is True and r2.converged is True
        assert r1.iterations == r2.iterations
        for p1, p2 in zip(r1.particles, r2.particles):
            assert p1.shape.rigidity_signature() == p2.shape.rigidity_signature()
            np.testing.assert_allclose(p1.position, p2.position, atol=1e-12)
            np.testing.assert_allclose(p1.quaternion, p2.quaternion, atol=1e-12)


class TestIntegrityAndDependencyAudit:
    def test_ast_audit_no_forbidden_imports_or_external_execution(self):
        for rel_path in NEW_CORE_MODULES:
            path = REPO_ROOT / rel_path
            assert path.exists(), f"Expected new core module missing: {rel_path}"
            source = path.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(path))

            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        mod = alias.name
                        root = mod.split(".")[0]
                        assert root not in FORBIDDEN_IMPORT_ROOTS, (
                            f"Forbidden import '{mod}' in {rel_path}"
                        )
                        for sub in FORBIDDEN_SUBMODULES:
                            assert mod != sub and not mod.startswith(sub + "."), (
                                f"Forbidden submodule import '{mod}' in {rel_path}"
                            )

                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    root = mod.split(".")[0]
                    assert root not in FORBIDDEN_IMPORT_ROOTS, (
                        f"Forbidden from-import '{mod}' in {rel_path}"
                    )
                    for sub in FORBIDDEN_SUBMODULES:
                        assert mod != sub and not mod.startswith(sub + "."), (
                            f"Forbidden submodule from-import '{mod}' in {rel_path}"
                        )
                    # Catch `from scipy import interpolate`
                    if mod == "scipy":
                        for alias in node.names:
                            assert alias.name != "interpolate", (
                                f"Forbidden 'from scipy import interpolate' in {rel_path}"
                            )

                elif isinstance(node, ast.Call):
                    if isinstance(node.func, ast.Name):
                        assert node.func.id not in FORBIDDEN_CALL_NAMES, (
                            f"Forbidden builtin call '{node.func.id}' in {rel_path}"
                        )
                    elif isinstance(node.func, ast.Attribute) and isinstance(
                        node.func.value, ast.Name
                    ):
                        pair = (node.func.value.id, node.func.attr)
                        assert pair not in FORBIDDEN_ATTR_CALLS, (
                            f"Forbidden external execution call '{pair[0]}.{pair[1]}' in {rel_path}"
                        )

    def test_pyproject_toml_dependencies_unmodified(self):
        pyproject_path = REPO_ROOT / "pyproject.toml"
        data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
        deps = set(data["project"]["dependencies"])
        assert deps == {"numpy", "scipy", "gmsh", "matplotlib", "Pillow", "PythonCDT"}
