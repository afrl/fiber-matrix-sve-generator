"""Black-box acceptance tests for 3D conforming volume meshing of
deformable cylinders and rigid closed irregular NURBS particles.
"""

from __future__ import annotations

import math
from pathlib import Path

import gmsh
import numpy as np
import pytest

import fiber_matrix
import fiber_matrix.meshing as meshing_pkg
import fiber_matrix.meshing.gmsh_mesher_3d_packing as mesher_3d_packing_mod
from fiber_matrix import (
    BeamEndCondition,
    BoundaryType,
    BoxDomain3D,
    ClosedNURBSShape,
    DeformableCylinder3D,
    DeformableCylinderMesher3D,
    DeformableCylinderRVE3D,
    Mesh3DQualityReport,
    Mesh3DResult,
    NURBSSurface,
    ParticleShapeDescriptor,
    RigidNURBSMesher3D,
    RigidNURBSPackingRVE3D,
    RigidNURBSParticle3D,
    generate_nerds_nurbs_particle,
    verify_3d_volume_mesh,
)
from fiber_matrix.models.nurbs import (
    _is_periodic_knot_vector,
    make_clamped_uniform_knots,
)


# ---------------------------------------------------------------------------
# Helpers for deterministic lightweight 3D test fixtures
# ---------------------------------------------------------------------------


def _make_bent_cylinder(
    index: int,
    midpoint,
    direction=(0.0, 0.0, 1.0),
    length: float = 4.0,
    radius: float = 0.45,
    load_force=(0.15, 0.05, 0.0),
    num_elements: int = 8,
) -> DeformableCylinder3D:
    """Create a gently bent Euler-Bernoulli cylinder with genuine non-zero deflection."""
    cyl = DeformableCylinder3D(
        index=index,
        midpoint=midpoint,
        direction=direction,
        length=length,
        radius=radius,
        youngs_modulus=20.0,
        end_condition=BeamEndCondition.SIMPLY_SUPPORTED,
        num_elements=num_elements,
    )
    cyl.apply_point_load(0.5 * length, load_force)
    cyl.solve_beam()
    assert cyl.max_deflection() > 1e-3
    assert cyl.radius * cyl.max_curvature() < 0.5
    return cyl


def _build_solved_cylinder_rve(
    boundary_type=BoundaryType.PERIODIC,
    misalignment_std_deg: float = 10.0,
    seed: int = 42,
) -> DeformableCylinderRVE3D:
    """Build and solve a small 3-cylinder 3D RVE for fast meshing tests."""
    rve = DeformableCylinderRVE3D()
    box_dims = (4.2, 4.2, 6.0)
    # Place 3 cylinders close enough that misalignment triggers contact bending
    midpoints = [
        [1.3, 1.4, 3.0],
        [2.7, 1.5, 3.0],
        [2.0, 2.8, 3.0],
    ]
    rve.initialize_box_rve(
        num_fibers=3,
        vf=0.18,
        avg_diam=0.9,
        box_dims=box_dims,
        fiber_length=4.2,
        boundary_type=boundary_type,
        misalignment_std_deg=misalignment_std_deg,
        max_misalignment_deg=20.0,
        youngs_modulus=1.0,
        end_condition=BeamEndCondition.SIMPLY_SUPPORTED,
        num_elements=6,
        initial_midpoints=midpoints,
        seed=seed,
    )
    res = rve.solve(min_spacing_ratio=0.06, iterations_max=400)
    assert res.converged is True
    return rve


def _build_solved_nurbs_rve(
    boundary_type=BoundaryType.PERIODIC,
    num_particles: int = 2,
    seed: int = 101,
) -> RigidNURBSPackingRVE3D:
    """Build and solve a small 2-3 particle 3D irregular NURBS RVE."""
    rve = RigidNURBSPackingRVE3D()
    rve.initialize_box_rve(
        num_particles=num_particles,
        vf=0.12,
        equivalent_radius=0.85,
        boundary_type=boundary_type,
        roughness=0.20,
        angularity=0.40,
        seed=seed,
    )
    res = rve.solve(min_spacing_ratio=0.06, iterations_max=400)
    assert res.converged is True
    return rve


def _make_clamped_v_closed_nurbs_shape(radius: float = 0.85) -> ClosedNURBSShape:
    """Construct a watertight closed NURBS ellipsoid with clamped knots_v."""
    nu, nv = 8, 13
    du, dv = 3, 3
    thetas = np.linspace(0.0, math.pi, nu)
    phis = np.linspace(0.0, 2.0 * math.pi, nv)

    ctrl = np.zeros((nu, nv, 3), dtype=np.float64)
    rx, ry, rz = 1.15 * radius, 0.95 * radius, 0.85 * radius
    for i, th in enumerate(thetas):
        if i == 0:
            ctrl[i, :, :] = [0.0, 0.0, rz]
        elif i == nu - 1:
            ctrl[i, :, :] = [0.0, 0.0, -rz]
        else:
            st = math.sin(th)
            ct = math.cos(th)
            for j, ph in enumerate(phis):
                # Ensure exact seam identity at j == nv - 1
                ang = 0.0 if j == nv - 1 else ph
                ctrl[i, j, :] = [rx * st * math.cos(ang), ry * st * math.sin(ang), rz * ct]

    weights = np.ones((nu, nv), dtype=np.float64)
    knots_u = make_clamped_uniform_knots(nu, du)
    knots_v = make_clamped_uniform_knots(nv, dv)
    assert not _is_periodic_knot_vector(knots_v, dv)

    shape = ClosedNURBSShape.from_control_net(ctrl, weights, knots_u, knots_v, du, dv)
    assert shape.check_watertightness().is_watertight is True
    return shape


def _make_inverted_orientation_nurbs_shape(seed: int = 77) -> ClosedNURBSShape:
    """Construct a watertight closed NURBS shape with _invert_orientation == True."""
    base = generate_nerds_nurbs_particle(
        ParticleShapeDescriptor(
            equivalent_radius=0.85,
            roughness=0.18,
            angularity=0.35,
            seed=seed,
        )
    )
    surf = base.surface
    # Reversing u-order swaps north/south poles and flips raw surface orientation
    ctrl_rev = surf.control_points[::-1, :, :].copy()
    weights_rev = surf.weights[::-1, :].copy()
    ku_rev = (1.0 - surf.knots_u[::-1]).copy()
    kv = surf.knots_v.copy()
    inverted = ClosedNURBSShape.from_control_net(
        ctrl_rev, weights_rev, ku_rev, kv, surf.degree_u, surf.degree_v
    )
    assert inverted._invert_orientation is True
    assert inverted.check_watertightness().is_watertight is True
    return inverted


def _read_mesh_node_bounds(msh_path: str) -> tuple[np.ndarray, np.ndarray]:
    """Independently read min/max 3D node coordinates from a .msh file."""
    gmsh.initialize()
    try:
        gmsh.open(msh_path)
        _, coords, _ = gmsh.model.mesh.getNodes()
        pts = np.asarray(coords, dtype=np.float64).reshape(-1, 3)
        return pts.min(axis=0), pts.max(axis=0)
    finally:
        if gmsh.isInitialized():
            gmsh.finalize()


# ---------------------------------------------------------------------------
# Exports & Lifecycle Safety
# ---------------------------------------------------------------------------


class TestMeshing3DExportsAndLifecycle:
    def test_public_exports_present_in_package_and_meshing_subpackage(self):
        expected = {
            "DeformableCylinderMesher3D",
            "RigidNURBSMesher3D",
            "Mesh3DResult",
            "Mesh3DQualityReport",
            "verify_3d_volume_mesh",
        }
        for sym in expected:
            assert hasattr(meshing_pkg, sym), f"Missing fiber_matrix.meshing.{sym}"
            assert hasattr(fiber_matrix, sym), f"Missing fiber_matrix.{sym}"
            assert sym in fiber_matrix.__all__, f"{sym} missing from fiber_matrix.__all__"

        # Existing meshing exports preserved
        assert hasattr(meshing_pkg, "GmshMesher")
        assert hasattr(meshing_pkg, "GmshMesher3D")

    def test_missing_gmsh_raises_clean_import_error(self, monkeypatch):
        monkeypatch.setattr(mesher_3d_packing_mod, "gmsh", None)
        monkeypatch.setattr(
            mesher_3d_packing_mod,
            "_gmsh_import_error",
            OSError("simulated missing libGLU.so.1"),
        )
        with pytest.raises(ImportError, match="libGLU.so.1"):
            DeformableCylinderMesher3D("no_gmsh_cyl")
        with pytest.raises(ImportError, match="libGLU.so.1"):
            RigidNURBSMesher3D("no_gmsh_nurbs")


# ---------------------------------------------------------------------------
# 3D Deformable Cylinder Conforming Meshing
# ---------------------------------------------------------------------------


class TestDeformableCylinderMeshing3D:
    @pytest.mark.parametrize("surface_groups", [False, True])
    def test_periodic_3axis_straight_and_bent_cylinders(self, tmp_path, surface_groups):
        domain = BoxDomain3D((4.5, 4.5, 6.0), boundary_type=BoundaryType.PERIODIC)
        # Straight cylinder crossing periodic x-face + bent cylinder inside/crossing y-face
        c_straight = DeformableCylinder3D(
            index=0,
            midpoint=[0.2, 1.5, 3.0],
            direction=[0.0, 0.0, 1.0],
            length=4.0,
            radius=0.45,
            num_elements=6,
        )
        c_bent = _make_bent_cylinder(
            index=1,
            midpoint=[2.4, 4.3, 3.0],
            direction=[0.08, 0.0, 0.9968],
            length=4.0,
            radius=0.45,
            load_force=(0.18, 0.08, 0.0),
            num_elements=6,
        )
        prefix = str(tmp_path / f"cyl_per_sg{int(surface_groups)}")
        mesher = DeformableCylinderMesher3D(prefix)
        result = mesher.create_mesh(
            [c_straight, c_bent],
            domain,
            mesh_size_factor=0.7,
            check_periodicity=True,
            surface_groups=surface_groups,
            anchor_node_groups=True,
        )

        assert not gmsh.isInitialized()
        assert isinstance(result, Mesh3DResult)
        assert Path(result.msh_path).is_file() and Path(result.msh_path).stat().st_size > 0
        assert Path(result.vtk_path).is_file() and Path(result.vtk_path).stat().st_size > 0
        assert result.inclusion_group_name == "Fibers"
        assert result.periodic_axes_enforced == (True, True, True)
        assert result.num_nodes > 0 and result.num_elements > 0
        assert math.isclose(result.total_volume, domain.volume, rel_tol=1e-2)

        # Independent quality, conformance, physical groups, and periodicity verification
        report = verify_3d_volume_mesh(
            result.msh_path,
            domain,
            check_periodicity=True,
        )
        assert isinstance(report, Mesh3DQualityReport)
        assert report.passed is True
        assert report.inverted_element_count == 0
        assert report.min_element_volume > 0.0
        assert report.num_matrix_elements > 0
        assert report.num_inclusion_elements > 0
        assert report.num_matrix_elements + report.num_inclusion_elements == report.num_elements
        assert report.conformal_interface is True
        assert report.shared_interface_face_count > 0
        assert report.non_conformal_internal_face_count == 0
        assert math.isclose(report.total_volume, domain.volume, rel_tol=1e-2)
        assert report.periodicity_checked is True
        assert report.periodicity_passed is True
        assert len(report.periodic_max_discrepancies) == 3

        expected_fiber_vol = sum(math.pi * c.radius**2 * c.length for c in (c_straight, c_bent))
        assert math.isclose(report.inclusion_volume, expected_fiber_vol, rel_tol=0.06)

        groups = set(report.physical_groups)
        assert (3, "Matrix") in groups
        assert (3, "Fibers") in groups
        assert (0, "anchor_xyz") in groups
        assert (0, "anchor_yz") in groups
        assert (0, "anchor_z") in groups
        if surface_groups:
            assert (2, "Matrix_Left") in groups
            assert (2, "Matrix_Right") in groups
            assert (2, "Fibers_Left") in groups
            assert (2, "Fibers_Right") in groups

    def test_mixed_xy_periodic_z_finite_and_all_finite_cylinders(self, tmp_path):
        # Mixed: xy periodic, z finite
        rve_mixed = _build_solved_cylinder_rve(
            boundary_type=(BoundaryType.PERIODIC, BoundaryType.PERIODIC, BoundaryType.FINITE),
            misalignment_std_deg=8.0,
            seed=55,
        )
        mixed_prefix = str(tmp_path / "cyl_mixed")
        res_mixed = rve_mixed.create_mesh(
            mesh_name=mixed_prefix,
            mesh_size_factor=0.75,
            check_periodicity=True,
            surface_groups=True,
        )
        assert res_mixed.periodic_axes_enforced == (True, True, False)
        rep_mixed = verify_3d_volume_mesh(res_mixed.msh_path, rve_mixed.domain)
        assert rep_mixed.passed is True
        assert rep_mixed.inverted_element_count == 0
        assert rep_mixed.conformal_interface is True
        assert rep_mixed.shared_interface_face_count > 0
        assert rep_mixed.non_conformal_internal_face_count == 0
        assert rep_mixed.periodicity_checked is True
        assert rep_mixed.periodicity_passed is True
        assert len(rep_mixed.periodic_max_discrepancies) == 2

        # All finite
        rve_fin = _build_solved_cylinder_rve(
            boundary_type=BoundaryType.FINITE,
            misalignment_std_deg=6.0,
            seed=56,
        )
        fin_prefix = str(tmp_path / "cyl_finite")
        res_fin = rve_fin.create_mesh(
            mesh_name=fin_prefix,
            mesh_size_factor=0.75,
            check_periodicity=False,
        )
        assert res_fin.periodic_axes_enforced == (False, False, False)
        rep_fin = verify_3d_volume_mesh(res_fin.msh_path, rve_fin.domain)
        assert rep_fin.passed is True
        assert rep_fin.inverted_element_count == 0
        assert rep_fin.conformal_interface is True
        assert rep_fin.shared_interface_face_count > 0
        assert rep_fin.non_conformal_internal_face_count == 0
        assert rep_fin.periodicity_checked is False

    def test_nonzero_origin_and_drifted_periodic_cylinder(self, tmp_path):
        origin = np.array([-2.0, 3.5, -1.0], dtype=np.float64)
        dims = np.array([4.5, 4.5, 5.5], dtype=np.float64)
        domain = BoxDomain3D(dims, boundary_type=BoundaryType.PERIODIC, origin=origin)

        # Deliberately place cylinder midpoint OUTSIDE the domain along periodic x & y
        drifted_mid = origin + np.array([-0.25, 1.05 * dims[1], 0.5 * dims[2]])
        cyl = _make_bent_cylinder(
            index=0,
            midpoint=drifted_mid,
            direction=(0.05, -0.04, 0.9979),
            length=3.6,
            radius=0.45,
            load_force=(0.12, -0.06, 0.0),
            num_elements=6,
        )
        orig_mid_copy = cyl.midpoint.copy()

        prefix = str(tmp_path / "cyl_origin_drifted")
        res = DeformableCylinderMesher3D(prefix).create_mesh(
            [cyl],
            domain,
            mesh_size_factor=0.7,
            check_periodicity=True,
            surface_groups=True,
        )
        # Caller cylinder must NOT be mutated
        np.testing.assert_allclose(cyl.midpoint, orig_mid_copy, atol=0.0)

        rep = verify_3d_volume_mesh(res.msh_path, domain, check_periodicity=True)
        assert rep.passed is True
        assert rep.inverted_element_count == 0
        assert rep.conformal_interface is True
        assert rep.shared_interface_face_count > 0
        assert rep.periodicity_passed is True

        lo, hi = _read_mesh_node_bounds(res.msh_path)
        np.testing.assert_allclose(lo, domain.origin, atol=1e-4)
        np.testing.assert_allclose(hi, domain.max_corner, atol=1e-4)

    def test_micron_scale_periodic_cylinder_mesh(self, tmp_path):
        scale = 1e-6
        domain = BoxDomain3D(
            (25.0 * scale, 25.0 * scale, 30.0 * scale),
            boundary_type=BoundaryType.PERIODIC,
        )
        cyl = DeformableCylinder3D(
            index=0,
            midpoint=[1.0 * scale, 12.5 * scale, 15.0 * scale],
            direction=[0.0, 0.0, 1.0],
            length=20.0 * scale,
            radius=2.5 * scale,
            num_elements=6,
        )
        res = DeformableCylinderMesher3D(str(tmp_path / "cyl_micron")).create_mesh(
            [cyl],
            domain,
            mesh_size_factor=4.0 * scale,
            check_periodicity=True,
            anchor_node_groups=True,
        )
        rep = verify_3d_volume_mesh(res.msh_path, domain, check_periodicity=True)
        assert rep.passed is True
        assert rep.inverted_element_count == 0
        assert rep.conformal_interface is True
        assert rep.shared_interface_face_count > 0
        assert rep.periodicity_passed is True
        assert math.isclose(rep.total_volume, domain.volume, rel_tol=1e-2)

    def test_nonuniform_mesh_sizing_and_all_physical_groups(self, tmp_path):
        domain = BoxDomain3D((4.5, 4.5, 5.5), boundary_type=BoundaryType.PERIODIC)
        c0 = _make_bent_cylinder(
            index=0,
            midpoint=[0.15, 2.2, 2.75],
            direction=(0.0, 0.0, 1.0),
            length=3.6,
            radius=0.45,
            load_force=(0.14, 0.04, 0.0),
            num_elements=6,
        )
        c1 = DeformableCylinder3D(
            index=1,
            midpoint=[2.6, 2.2, 2.75],
            direction=(0.0, 0.0, 1.0),
            length=3.6,
            radius=0.45,
            num_elements=6,
        )

        # Uniform auto-sized mesh first
        auto_prefix = str(tmp_path / "cyl_auto_uniform")
        res_auto = DeformableCylinderMesher3D(auto_prefix).create_mesh(
            [c0, c1],
            domain,
            mesh_size_factor=None,
            uniform_mesh=True,
            check_periodicity=True,
        )
        rep_auto = verify_3d_volume_mesh(res_auto.msh_path, domain, check_periodicity=True)
        assert rep_auto.passed is True

        # Non-uniform mesh with all optional physical groups enabled
        nu_prefix = str(tmp_path / "cyl_nonuniform_groups")
        res_nu = DeformableCylinderMesher3D(nu_prefix).create_mesh(
            [c0, c1],
            domain,
            uniform_mesh=False,
            fiber_mesh_size=0.45,
            matrix_mesh_size=0.95,
            boundary_mesh_size=0.65,
            interface_refinement_distance=0.8,
            boundary_refinement_distance=0.8,
            check_periodicity=True,
            surface_groups=True,
            composite_surface_groups=True,
            anchor_node_groups=True,
            interface_group=True,
            inclusion_group_name="CustomFibers",
        )
        assert res_nu.inclusion_group_name == "CustomFibers"
        rep_nu = verify_3d_volume_mesh(
            res_nu.msh_path,
            domain,
            inclusion_group_name="CustomFibers",
            check_periodicity=True,
        )
        assert rep_nu.passed is True
        assert rep_nu.inverted_element_count == 0
        assert rep_nu.conformal_interface is True
        assert rep_nu.periodicity_passed is True

        groups = set(rep_nu.physical_groups)
        assert (3, "Matrix") in groups
        assert (3, "CustomFibers") in groups
        assert (2, "Interface") in groups
        assert (0, "anchor_xyz") in groups
        assert (0, "anchor_yz") in groups
        assert (0, "anchor_z") in groups
        for side in ("left", "right", "front", "back", "bottom", "top"):
            assert (2, f"composite_{side}") in groups
            assert (2, f"Matrix_{side.capitalize()}") in groups
        assert (2, "CustomFibers_Left") in groups
        assert (2, "CustomFibers_Right") in groups

    def test_pure_matrix_empty_cylinders(self, tmp_path):
        domain = BoxDomain3D((3.0, 3.0, 3.0), boundary_type=BoundaryType.PERIODIC)
        prefix = str(tmp_path / "cyl_pure_matrix")
        res = DeformableCylinderMesher3D(prefix).create_mesh(
            [],
            domain,
            mesh_size_factor=0.9,
            check_periodicity=True,
            surface_groups=True,
            anchor_node_groups=True,
        )
        assert res.inclusion_volume == 0.0
        assert res.mesh_volume_fraction == 0.0
        rep = verify_3d_volume_mesh(res.msh_path, domain, check_periodicity=True)
        assert rep.passed is True
        assert rep.num_matrix_elements > 0
        assert rep.num_inclusion_elements == 0
        assert rep.inverted_element_count == 0
        assert rep.conformal_interface is True
        assert rep.non_conformal_internal_face_count == 0
        assert rep.periodicity_passed is True
        assert math.isclose(rep.total_volume, domain.volume, rel_tol=1e-6)
        assert (3, "Matrix") in set(rep.physical_groups)

    def test_validation_errors_and_uninitialized_facade(self, tmp_path):
        domain = BoxDomain3D((4.0, 4.0, 5.0), boundary_type=BoundaryType.FINITE)
        cyl = DeformableCylinder3D(
            index=0, midpoint=[2.0, 2.0, 2.5], direction=[0, 0, 1], length=3.0, radius=0.4
        )
        mesher = DeformableCylinderMesher3D(str(tmp_path / "invalid_cyl"))

        for bad_kwargs in [
            {"mesh_size_factor": 0.0},
            {"mesh_size_factor": -0.5},
            {"mesh_size_factor": float("nan")},
            {"mesh_size_factor": float("inf")},
            {"uniform_mesh": False, "fiber_mesh_size": 0.0, "matrix_mesh_size": 1.0},
            {"uniform_mesh": False, "fiber_mesh_size": 0.5, "matrix_mesh_size": -1.0},
            {"uniform_mesh": False, "fiber_mesh_size": 0.5, "matrix_mesh_size": 1.0, "boundary_mesh_size": 0.0},
            {"uniform_mesh": False, "fiber_mesh_size": 0.5, "matrix_mesh_size": 1.0, "interface_refinement_distance": -0.2},
            {"uniform_mesh": False, "fiber_mesh_size": 0.5, "matrix_mesh_size": 1.0, "boundary_refinement_distance": 0.0},
            {"centerline_samples": 1},
            {"centerline_samples": 0},
        ]:
            with pytest.raises(ValueError):
                mesher.create_mesh([cyl], domain, **bad_kwargs)
            assert not gmsh.isInitialized()

        # Self-intersecting curvature (radius * max_curvature >= 0.95)
        kinked = DeformableCylinder3D(
            index=0,
            midpoint=[2.0, 2.0, 2.5],
            direction=[0, 0, 1],
            length=3.0,
            radius=0.8,
            youngs_modulus=1.0,
            num_elements=8,
        )
        kinked.apply_point_load(1.5, [100.0, 0.0, 0.0])
        kinked.solve_beam()
        assert kinked.radius * kinked.max_curvature() >= 0.95
        with pytest.raises(ValueError):
            mesher.create_mesh([kinked], domain, mesh_size_factor=0.5)
        assert not gmsh.isInitialized()

        # Uninitialized RVE facade
        empty_rve = DeformableCylinderRVE3D()
        with pytest.raises(ValueError):
            empty_rve.create_mesh(mesh_name=str(tmp_path / "uninit"))


# ---------------------------------------------------------------------------
# 3D Rigid Closed Irregular NURBS Particle Conforming Meshing
# ---------------------------------------------------------------------------


class TestRigidNURBSMeshing3D:
    @pytest.mark.parametrize("surface_groups", [False, True])
    def test_periodic_3axis_irregular_nurbs_particles(self, tmp_path, surface_groups):
        rve = _build_solved_nurbs_rve(
            boundary_type=BoundaryType.PERIODIC,
            num_particles=2,
            seed=202,
        )
        # Ensure at least one particle crosses a periodic face by placing a second
        # test-friendly check if already solved cleanly; rve.particles are valid periodic poses.
        prefix = str(tmp_path / f"nurbs_per_sg{int(surface_groups)}")
        res = rve.create_mesh(
            mesh_name=prefix,
            mesh_size_factor=0.65,
            check_periodicity=True,
            surface_groups=surface_groups,
            anchor_node_groups=True,
        )
        assert not gmsh.isInitialized()
        assert isinstance(res, Mesh3DResult)
        assert Path(res.msh_path).is_file() and Path(res.msh_path).stat().st_size > 0
        assert Path(res.vtk_path).is_file() and Path(res.vtk_path).stat().st_size > 0
        assert res.inclusion_group_name == "Particles"
        assert res.periodic_axes_enforced == (True, True, True)

        rep = verify_3d_volume_mesh(res.msh_path, rve.domain, check_periodicity=True)
        assert isinstance(rep, Mesh3DQualityReport)
        assert rep.passed is True
        assert rep.inverted_element_count == 0
        assert rep.min_element_volume > 0.0
        assert rep.num_matrix_elements > 0
        assert rep.num_inclusion_elements > 0
        assert rep.conformal_interface is True
        assert rep.shared_interface_face_count > 0
        assert rep.non_conformal_internal_face_count == 0
        assert math.isclose(rep.total_volume, rve.domain.volume, rel_tol=1e-2)
        assert rep.periodicity_checked is True
        assert rep.periodicity_passed is True
        assert len(rep.periodic_max_discrepancies) == 3

        expected_vol = sum(p.shape.compute_shape_metrics().volume for p in rve.particles)
        assert math.isclose(rep.inclusion_volume, expected_vol, rel_tol=0.06)

        groups = set(rep.physical_groups)
        assert (3, "Matrix") in groups
        assert (3, "Particles") in groups
        assert (0, "anchor_xyz") in groups
        assert (0, "anchor_yz") in groups
        assert (0, "anchor_z") in groups
        if surface_groups:
            assert (2, "Matrix_Left") in groups
            assert (2, "Matrix_Right") in groups

    def test_mixed_xy_periodic_z_finite_and_all_finite_nurbs(self, tmp_path):
        # Mixed xy periodic, z finite
        rve_mixed = _build_solved_nurbs_rve(
            boundary_type=(BoundaryType.PERIODIC, BoundaryType.PERIODIC, BoundaryType.FINITE),
            num_particles=2,
            seed=205,
        )
        res_mixed = rve_mixed.create_mesh(
            mesh_name=str(tmp_path / "nurbs_mixed"),
            mesh_size_factor=0.65,
            check_periodicity=True,
        )
        assert res_mixed.periodic_axes_enforced == (True, True, False)
        rep_mixed = verify_3d_volume_mesh(res_mixed.msh_path, rve_mixed.domain)
        assert rep_mixed.passed is True
        assert rep_mixed.inverted_element_count == 0
        assert rep_mixed.conformal_interface is True
        assert rep_mixed.shared_interface_face_count > 0
        assert rep_mixed.periodicity_checked is True
        assert rep_mixed.periodicity_passed is True
        assert len(rep_mixed.periodic_max_discrepancies) == 2

        # All finite
        rve_fin = _build_solved_nurbs_rve(
            boundary_type=BoundaryType.FINITE,
            num_particles=2,
            seed=206,
        )
        res_fin = rve_fin.create_mesh(
            mesh_name=str(tmp_path / "nurbs_finite"),
            mesh_size_factor=0.65,
            check_periodicity=False,
        )
        assert res_fin.periodic_axes_enforced == (False, False, False)
        rep_fin = verify_3d_volume_mesh(res_fin.msh_path, rve_fin.domain)
        assert rep_fin.passed is True
        assert rep_fin.inverted_element_count == 0
        assert rep_fin.conformal_interface is True
        assert rep_fin.shared_interface_face_count > 0
        assert rep_fin.periodicity_checked is False

    def test_nonzero_origin_and_drifted_periodic_nurbs_particle(self, tmp_path):
        origin = np.array([5.0, -3.0, 1.5], dtype=np.float64)
        dims = np.array([4.5, 4.5, 4.5], dtype=np.float64)
        domain = BoxDomain3D(dims, boundary_type=BoundaryType.PERIODIC, origin=origin)

        shape = generate_nerds_nurbs_particle(
            ParticleShapeDescriptor(
                equivalent_radius=0.85, roughness=0.20, angularity=0.40, seed=303
            )
        )
        # Place particle intentionally outside domain box so it wraps and crosses x=origin[0]
        drifted_pos = origin + np.array([1.02 * dims[0], -0.05 * dims[1], 0.5 * dims[2]])
        particle = RigidNURBSParticle3D(index=0, shape=shape, position=drifted_pos)
        orig_pos = particle.position.copy()

        prefix = str(tmp_path / "nurbs_origin_drifted")
        res = RigidNURBSMesher3D(prefix).create_mesh(
            [particle],
            domain,
            mesh_size_factor=0.65,
            check_periodicity=True,
            surface_groups=True,
        )
        # Caller particle must NOT be mutated
        np.testing.assert_allclose(particle.position, orig_pos, atol=0.0)

        rep = verify_3d_volume_mesh(res.msh_path, domain, check_periodicity=True)
        assert rep.passed is True
        assert rep.inverted_element_count == 0
        assert rep.conformal_interface is True
        assert rep.shared_interface_face_count > 0
        assert rep.periodicity_passed is True
        assert math.isclose(
            rep.inclusion_volume, shape.compute_shape_metrics().volume, rel_tol=0.06
        )

        lo, hi = _read_mesh_node_bounds(res.msh_path)
        np.testing.assert_allclose(lo, domain.origin, atol=1e-4)
        np.testing.assert_allclose(hi, domain.max_corner, atol=1e-4)

    def test_clamped_knots_v_and_inverted_orientation_nurbs_particles(self, tmp_path):
        domain = BoxDomain3D((5.0, 5.0, 5.0), boundary_type=BoundaryType.PERIODIC)

        # 1. Clamped knots_v particle crossing a periodic face
        clamped_shape = _make_clamped_v_closed_nurbs_shape(radius=0.85)
        p_clamped = RigidNURBSParticle3D(
            index=0, shape=clamped_shape, position=[0.1, 2.5, 2.5]
        )
        res_clamped = RigidNURBSMesher3D(str(tmp_path / "nurbs_clamped_v")).create_mesh(
            [p_clamped],
            domain,
            mesh_size_factor=0.65,
            check_periodicity=True,
            surface_groups=True,
        )
        rep_clamped = verify_3d_volume_mesh(
            res_clamped.msh_path, domain, check_periodicity=True
        )
        assert rep_clamped.passed is True
        assert rep_clamped.inverted_element_count == 0
        assert rep_clamped.conformal_interface is True
        assert rep_clamped.shared_interface_face_count > 0
        assert rep_clamped.periodicity_passed is True
        assert math.isclose(
            rep_clamped.inclusion_volume,
            clamped_shape.compute_shape_metrics().volume,
            rel_tol=0.06,
        )

        # 2. _invert_orientation == True particle crossing a periodic face
        inv_shape = _make_inverted_orientation_nurbs_shape(seed=88)
        p_inv = RigidNURBSParticle3D(
            index=0, shape=inv_shape, position=[2.5, 4.9, 2.5]
        )
        res_inv = RigidNURBSMesher3D(str(tmp_path / "nurbs_inverted_orient")).create_mesh(
            [p_inv],
            domain,
            mesh_size_factor=0.65,
            check_periodicity=True,
            surface_groups=True,
        )
        rep_inv = verify_3d_volume_mesh(res_inv.msh_path, domain, check_periodicity=True)
        assert rep_inv.passed is True
        assert rep_inv.inverted_element_count == 0
        assert rep_inv.conformal_interface is True
        assert rep_inv.shared_interface_face_count > 0
        assert rep_inv.periodicity_passed is True
        assert math.isclose(
            rep_inv.inclusion_volume,
            inv_shape.compute_shape_metrics().volume,
            rel_tol=0.06,
        )

    def test_nonuniform_mesh_sizing_and_all_physical_groups_nurbs(self, tmp_path):
        domain = BoxDomain3D((4.8, 4.8, 4.8), boundary_type=BoundaryType.PERIODIC)
        shape = generate_nerds_nurbs_particle(
            ParticleShapeDescriptor(
                equivalent_radius=0.85, roughness=0.22, angularity=0.45, seed=404
            )
        )
        # Position crossing x=0/Lx so Particles_Left and Particles_Right are non-empty
        p = RigidNURBSParticle3D(index=0, shape=shape, position=[0.1, 2.4, 2.4])

        # Uniform auto-sized mesh
        res_auto = RigidNURBSMesher3D(str(tmp_path / "nurbs_auto_u")).create_mesh(
            [p], domain, mesh_size_factor=None, uniform_mesh=True, check_periodicity=True
        )
        rep_auto = verify_3d_volume_mesh(res_auto.msh_path, domain, check_periodicity=True)
        assert rep_auto.passed is True

        # Non-uniform mesh with all physical groups
        res_nu = RigidNURBSMesher3D(str(tmp_path / "nurbs_nu_groups")).create_mesh(
            [p],
            domain,
            uniform_mesh=False,
            particle_mesh_size=0.45,
            matrix_mesh_size=0.95,
            boundary_mesh_size=0.65,
            interface_refinement_distance=0.8,
            boundary_refinement_distance=0.8,
            check_periodicity=True,
            surface_groups=True,
            composite_surface_groups=True,
            anchor_node_groups=True,
            interface_group=True,
        )
        rep_nu = verify_3d_volume_mesh(res_nu.msh_path, domain, check_periodicity=True)
        assert rep_nu.passed is True
        assert rep_nu.inverted_element_count == 0
        assert rep_nu.conformal_interface is True
        assert rep_nu.periodicity_passed is True

        groups = set(rep_nu.physical_groups)
        assert (3, "Matrix") in groups
        assert (3, "Particles") in groups
        assert (2, "Interface") in groups
        assert (0, "anchor_xyz") in groups
        assert (0, "anchor_yz") in groups
        assert (0, "anchor_z") in groups
        for side in ("left", "right", "front", "back", "bottom", "top"):
            assert (2, f"composite_{side}") in groups
            assert (2, f"Matrix_{side.capitalize()}") in groups
        assert (2, "Particles_Left") in groups
        assert (2, "Particles_Right") in groups

    def test_pure_matrix_empty_particles(self, tmp_path):
        domain = BoxDomain3D((3.0, 3.0, 3.0), boundary_type=BoundaryType.PERIODIC)
        res = RigidNURBSMesher3D(str(tmp_path / "nurbs_pure_matrix")).create_mesh(
            [], domain, mesh_size_factor=0.9, check_periodicity=True
        )
        assert res.inclusion_volume == 0.0
        assert res.mesh_volume_fraction == 0.0
        rep = verify_3d_volume_mesh(res.msh_path, domain, check_periodicity=True)
        assert rep.passed is True
        assert rep.num_matrix_elements > 0
        assert rep.num_inclusion_elements == 0
        assert rep.inverted_element_count == 0
        assert rep.conformal_interface is True
        assert rep.periodicity_passed is True
        assert math.isclose(rep.total_volume, domain.volume, rel_tol=1e-6)

    def test_validation_errors_and_broken_periodicity_detection(self, tmp_path):
        domain_fin = BoxDomain3D((4.5, 4.5, 4.5), boundary_type=BoundaryType.FINITE)
        shape = generate_nerds_nurbs_particle(
            ParticleShapeDescriptor(equivalent_radius=0.8, seed=505)
        )
        p = RigidNURBSParticle3D(index=0, shape=shape, position=[0.5, 2.2, 2.2])
        mesher = RigidNURBSMesher3D(str(tmp_path / "invalid_nurbs"))

        for bad_kwargs in [
            {"mesh_size_factor": 0.0},
            {"mesh_size_factor": -1.0},
            {"mesh_size_factor": float("nan")},
            {"uniform_mesh": False, "particle_mesh_size": 0.0, "matrix_mesh_size": 1.0},
            {"uniform_mesh": False, "particle_mesh_size": 0.5, "matrix_mesh_size": -0.5},
            {"uniform_mesh": False, "particle_mesh_size": 0.5, "matrix_mesh_size": 1.0, "boundary_mesh_size": -0.1},
            {"uniform_mesh": False, "particle_mesh_size": 0.5, "matrix_mesh_size": 1.0, "interface_refinement_distance": 0.0},
            {"uniform_mesh": False, "particle_mesh_size": 0.5, "matrix_mesh_size": 1.0, "boundary_refinement_distance": -1.0},
        ]:
            with pytest.raises(ValueError):
                mesher.create_mesh([p], domain_fin, **bad_kwargs)
            assert not gmsh.isInitialized()

        # Uninitialized RVE facade
        empty_rve = RigidNURBSPackingRVE3D()
        with pytest.raises(ValueError):
            empty_rve.create_mesh(mesh_name=str(tmp_path / "uninit_nurbs"))

        # Non-periodic mesh with particle cutting ONLY x=0 face (not x=Lx) MUST fail
        # periodicity verification when audited against a periodic BoxDomain3D.
        res_nonper = RigidNURBSMesher3D(str(tmp_path / "asym_finite")).create_mesh(
            [p], domain_fin, mesh_size_factor=0.65, check_periodicity=False
        )
        domain_per = BoxDomain3D((4.5, 4.5, 4.5), boundary_type=BoundaryType.PERIODIC)
        rep_fail = verify_3d_volume_mesh(
            res_nonper.msh_path, domain_per, check_periodicity=True
        )
        assert rep_fail.periodicity_checked is True
        assert rep_fail.periodicity_passed is False
        assert rep_fail.passed is False

    def test_regression_periodic_3axis_nurbs_curve_sync_seed11(self, tmp_path):
        """Regression test for 3-axis periodic NURBS curve-synchronization case (seed=11)."""
        rve = RigidNURBSPackingRVE3D()
        rve.initialize_box_rve(
            num_particles=2,
            vf=0.08,
            equivalent_radius=1.0,
            boundary_type=BoundaryType.PERIODIC,
            seed=11,
        )
        pack_res = rve.solve(min_spacing_ratio=0.05, iterations_max=400)
        assert pack_res.converged is True

        mesh_res = rve.create_mesh(
            mesh_name=str(tmp_path / "nurbs_curve_sync_seed11"),
            check_periodicity=True,
            surface_groups=True,
        )
        assert mesh_res.periodic_axes_enforced == (True, True, True)
        rep = verify_3d_volume_mesh(mesh_res.msh_path, rve.domain, check_periodicity=True)
        assert rep.passed is True
        assert rep.inverted_element_count == 0
        assert rep.conformal_interface is True
        assert rep.shared_interface_face_count > 0
        assert rep.non_conformal_internal_face_count == 0
        assert rep.periodicity_checked is True
        assert rep.periodicity_passed is True
        assert len(rep.periodic_max_discrepancies) == 3
        assert math.isclose(rep.total_volume, rve.domain.volume, rel_tol=1e-2)
