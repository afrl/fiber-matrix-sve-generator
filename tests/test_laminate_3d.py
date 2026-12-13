"""Automated tests for Milestone M4 (R4): Periodic Laminated Composite Unit Cells & Interlaminar Voids."""

from __future__ import annotations

import math
from pathlib import Path

import gmsh
import numpy as np
import pytest

from fiber_matrix.analysis.orientation import compute_orientation_tensor
from fiber_matrix.generation.laminate_3d import LaminateRVE3D
from fiber_matrix.meshing.gmsh_mesher_3d_packing import verify_3d_volume_mesh
from fiber_matrix.meshing.laminate_mesher_3d import (
    LaminateMesher3D,
    verify_laminate_mesh,
)
from fiber_matrix.models.laminate import InterlaminarVoidSpec, PlySpec


def _assert_gmsh_reloads_cleanly(msh_path: str) -> None:
    """Verify the exported ASCII MSH v4.1 file reloads via ``gmsh.open`` without error."""
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.open(msh_path)
        ntags, _, _ = gmsh.model.mesh.getNodes()
        assert len(ntags) > 0
    finally:
        if gmsh.isInitialized():
            gmsh.finalize()


# ---------------------------------------------------------------------------
# 1. Data Model & Validation Tests
# ---------------------------------------------------------------------------


def test_ply_and_void_spec_validation():
    ply = PlySpec(angle_deg=45.0, thickness=4.0, fiber_vf=0.45, fiber_radius=0.6)
    assert math.isclose(ply.angle_rad, math.pi / 4.0)
    assert np.allclose(ply.direction_3d, [math.sqrt(0.5), math.sqrt(0.5), 0.0])

    with pytest.raises(ValueError):
        PlySpec(angle_deg=0.0, thickness=0.0)
    with pytest.raises(ValueError):
        PlySpec(angle_deg=0.0, thickness=4.0, fiber_vf=1.0)
    with pytest.raises(ValueError):
        PlySpec(angle_deg=0.0, thickness=4.0, fiber_radius=-0.5)

    # Zero-thickness delamination forbids positive thickness
    with pytest.raises(ValueError):
        InterlaminarVoidSpec(
            interface_index=0,
            mode="zero_thickness_delamination",
            center_xy=(2.0, 2.0),
            size_xy=(2.0, 1.5),
            thickness=0.2,
        )

    # Finite-thickness void requires strictly positive thickness
    with pytest.raises(ValueError):
        InterlaminarVoidSpec(
            interface_index=0,
            mode="finite_thickness_void",
            center_xy=(2.0, 2.0),
            size_xy=(2.0, 1.5),
            thickness=None,
        )

    # Circle requires equal diameters
    with pytest.raises(ValueError):
        InterlaminarVoidSpec(
            interface_index=0,
            mode="zero_thickness_delamination",
            shape="circle",
            center_xy=(2.0, 2.0),
            size_xy=(2.0, 1.5),
        )


def test_commensurate_and_wrap_interface_guards():
    # Non-commensurate in_plane_dims for [30, -30] on a square cell
    with pytest.raises(ValueError, match="not commensurate"):
        LaminateRVE3D.initialize_laminate(
            [30.0, -30.0],
            in_plane_dims=(10.0, 10.0),
            ply_thickness=4.0,
            fiber_radius=0.6,
            seed=7,
        )

    # Ply thickness too thin for 2 * (r_f + m_z)
    with pytest.raises(ValueError, match="thickness"):
        LaminateRVE3D.initialize_laminate(
            [0.0, 90.0],
            ply_thickness=1.6,
            fiber_radius=0.8,
            seed=7,
        )

    # Wrap-interface rule: zero_thickness_delamination requires interior interface 0..N-2
    wrap_zero = InterlaminarVoidSpec(
        interface_index=1,  # N - 1 for 2-ply laminate
        mode="zero_thickness_delamination",
        shape="ellipse",
        center_xy=(3.0, 3.0),
        size_xy=(2.0, 1.5),
    )
    with pytest.raises(ValueError, match="interior interface"):
        LaminateRVE3D.initialize_laminate(
            [0.0, 90.0],
            in_plane_dims=(6.0, 6.0),
            ply_thickness=3.5,
            fiber_radius=0.5,
            periodic_z=True,
            interlaminar_voids=[wrap_zero],
            seed=7,
        )

    # Wrap-interface finite-thickness void forbidden when periodic_z=False
    wrap_finite = InterlaminarVoidSpec(
        interface_index=1,
        mode="finite_thickness_void",
        shape="ellipse",
        center_xy=(3.0, 3.0),
        size_xy=(2.0, 1.5),
        thickness=0.3,
    )
    with pytest.raises(ValueError, match="out of valid range"):
        LaminateRVE3D.initialize_laminate(
            [0.0, 90.0],
            in_plane_dims=(6.0, 6.0),
            ply_thickness=3.5,
            fiber_radius=0.5,
            periodic_z=False,
            interlaminar_voids=[wrap_finite],
            seed=7,
        )


def test_commensurate_packing_general_angles_and_orientation_tensor():
    # Auto-commensurate [30, -30] chooses Ly / Lx = tan(30 deg)
    lam_30 = LaminateRVE3D.initialize_laminate(
        [30.0, -30.0],
        ply_thickness=3.5,
        fiber_vf=0.35,
        fiber_radius=0.5,
        interply_thickness=0.4,
        seed=11,
    )
    lx, ly = lam_30.in_plane_dims
    assert math.isclose(ly / lx, math.tan(math.radians(30.0)), rel_tol=1e-9)
    assert lam_30.ply_lattice_pq == [(1, 1), (1, -1)]
    rep_30 = lam_30.verify_packing()
    assert rep_30.passed
    assert rep_30.min_ply_z_margin >= 0.15 * 0.5 - 1e-9

    # [0, 45, -45, 90] quasi-isotropic on a square cell
    lam_qi = LaminateRVE3D.initialize_laminate(
        [0.0, 45.0, -45.0, 90.0],
        in_plane_dims=(7.0, 7.0),
        ply_thickness=3.0,
        fiber_vf=0.35,
        fiber_radius=0.45,
        interply_thickness=0.3,
        periodic_z=True,
        seed=13,
    )
    assert lam_qi.ply_lattice_pq == [(1, 0), (1, 1), (1, -1), (0, 1)]
    assert lam_qi.verify_packing().passed

    # Cross-ply [0, 90] equal fibers -> exact planar isotropic a2 = diag(0.5, 0.5, 0)
    lam_090 = LaminateRVE3D.initialize_laminate(
        [
            PlySpec(0.0, thickness=3.5, fiber_vf=0.35, fiber_radius=0.5, num_fibers=4),
            PlySpec(90.0, thickness=3.5, fiber_vf=0.35, fiber_radius=0.5, num_fibers=4),
        ],
        in_plane_dims=(6.0, 6.0),
        interply_thickness=0.4,
        seed=17,
    )
    ot = compute_orientation_tensor(lam_090)
    assert np.allclose(ot.a2, np.diag([0.5, 0.5, 0.0]), atol=1e-12)


# ---------------------------------------------------------------------------
# 2. Cross-Ply [0/90] & Angle-Ply [+45/-45] Meshing & Periodicity (X/Y & X/Y/Z)
# ---------------------------------------------------------------------------


def test_cross_ply_0_90_in_plane_periodic(tmp_path: Path):
    lam = LaminateRVE3D.initialize_laminate(
        [0.0, 90.0],
        in_plane_dims=(6.0, 6.0),
        ply_thickness=3.2,
        fiber_vf=0.35,
        fiber_radius=0.55,
        interply_thickness=0.4,
        periodic_z=False,
        seed=42,
    )
    assert lam.verify_packing().passed
    assert lam.domain is not None
    assert lam.domain.periodic_axes == (True, True, False)

    mesher = LaminateMesher3D(mesh_name=str(tmp_path / "laminate_0_90_xy"))
    res = mesher.create_mesh(
        lam,
        mesh_size_factor=0.65,
        cohesive_delamination=False,
        check_periodicity=True,
        surface_groups=True,
        anchor_node_groups=True,
    )
    assert res.periodic_axes_enforced == (True, True, False)
    extent = float(np.linalg.norm(lam.domain.dims))
    assert set(res.periodic_max_discrepancies.keys()) == {"x", "y"}
    assert all(d <= 1e-5 * extent for d in res.periodic_max_discrepancies.values())

    pg_names = {name for dim, name in res.physical_groups if dim == 3}
    assert {"Fibers", "Matrix", "Interply"}.issubset(pg_names)
    assert res.interply_volume > 0.0

    # Verify with BOTH standard verify_3d_volume_mesh AND verify_laminate_mesh
    qrep = verify_3d_volume_mesh(res.msh_path, lam.domain, check_periodicity=True)
    assert qrep.passed, f"verify_3d_volume_mesh failed: {qrep}"
    assert qrep.inverted_element_count == 0
    assert qrep.periodicity_passed

    lrep = verify_laminate_mesh(res.msh_path, lam, cohesive_delamination=False)
    assert lrep.passed
    assert lrep.inverted_bulk_count == 0
    _assert_gmsh_reloads_cleanly(res.msh_path)


def test_cross_ply_0_90_full_3d_periodic_with_cohesive_delamination(tmp_path: Path):
    lam = LaminateRVE3D.initialize_laminate(
        [0.0, 90.0],
        in_plane_dims=(6.0, 6.0),
        ply_thickness=3.2,
        fiber_vf=0.35,
        fiber_radius=0.55,
        interply_thickness=0.5,
        periodic_z=True,
        seed=43,
    )
    assert lam.verify_packing().passed
    assert lam.domain is not None
    assert lam.domain.periodic_axes == (True, True, True)

    res = lam.create_mesh(
        mesh_name=str(tmp_path / "laminate_0_90_xyz_coh"),
        mesh_size_factor=0.65,
        cohesive_delamination=True,
        check_periodicity=True,
    )
    assert res.periodic_axes_enforced == (True, True, True)
    assert res.cohesive_element_count > 0
    assert "Cohesive_Delamination" in res.cohesive_groups

    pg3 = {name for dim, name in res.physical_groups if dim == 3}
    assert {"Fibers", "Matrix", "Interply", "Cohesive_Delamination"}.issubset(pg3)

    extent = float(np.linalg.norm(lam.domain.dims))
    assert set(res.periodic_max_discrepancies.keys()) == {"x", "y", "z"}
    assert all(d <= 1e-5 * extent for d in res.periodic_max_discrepancies.values())

    lrep = verify_laminate_mesh(res.msh_path, lam, cohesive_delamination=True)
    assert lrep.passed, f"verify_laminate_mesh failed: {lrep}"
    assert lrep.inverted_bulk_count == 0
    assert lrep.cohesive_element_count > 0
    assert lrep.max_cohesive_zero_thickness_error <= 1e-12 * extent
    assert lrep.periodicity_passed
    assert set(lrep.periodic_max_discrepancies.keys()) == {"x", "y", "z"}
    assert all(d <= 1e-5 * extent for d in lrep.periodic_max_discrepancies.values())
    _assert_gmsh_reloads_cleanly(res.msh_path)


def test_angle_ply_pm45_cohesive_and_full_3d_periodic(tmp_path: Path):
    # Case A: [+45/-45] in-plane periodic with delamination cohesive zone
    lam_xy = LaminateRVE3D.initialize_laminate(
        [45.0, -45.0],
        in_plane_dims=(7.0, 7.0),
        ply_thickness=3.2,
        fiber_vf=0.32,
        fiber_radius=0.5,
        interply_thickness=0.5,
        periodic_z=False,
        seed=51,
    )
    assert lam_xy.verify_packing().passed
    assert lam_xy.ply_lattice_pq == [(1, 1), (1, -1)]

    res_xy = lam_xy.create_mesh(
        mesh_name=str(tmp_path / "laminate_pm45_xy_coh"),
        mesh_size_factor=0.75,
        cohesive_delamination=True,
        check_periodicity=True,
    )
    assert res_xy.cohesive_element_count > 0
    assert "Cohesive_Delamination" in res_xy.cohesive_groups
    lrep_xy = verify_laminate_mesh(res_xy.msh_path, lam_xy, cohesive_delamination=True)
    assert lrep_xy.passed, f"angle-ply XY cohesive verification failed: {lrep_xy}"
    extent_xy = float(np.linalg.norm(lam_xy.domain.dims))
    assert set(lrep_xy.periodic_max_discrepancies.keys()) == {"x", "y"}
    assert all(d <= 1e-5 * extent_xy for d in lrep_xy.periodic_max_discrepancies.values())
    _assert_gmsh_reloads_cleanly(res_xy.msh_path)

    # Case B: [+45/-45] full 3D X/Y/Z periodic with per-ply fiber physical groups
    lam_xyz = LaminateRVE3D.initialize_laminate(
        [45.0, -45.0],
        in_plane_dims=(7.0, 7.0),
        ply_thickness=3.2,
        fiber_vf=0.32,
        fiber_radius=0.5,
        interply_thickness=0.5,
        periodic_z=True,
        seed=52,
    )
    res_xyz = lam_xyz.create_mesh(
        mesh_name=str(tmp_path / "laminate_pm45_xyz_perply"),
        mesh_size_factor=0.75,
        cohesive_delamination=False,
        per_ply_groups=True,
        check_periodicity=True,
    )
    pg3 = {name for dim, name in res_xyz.physical_groups if dim == 3}
    assert {"Ply_0_Fibers", "Ply_1_Fibers", "Matrix", "Interply"}.issubset(pg3)
    assert res_xyz.periodic_axes_enforced == (True, True, True)

    qrep = verify_3d_volume_mesh(res_xyz.msh_path, lam_xyz.domain, check_periodicity=True)
    assert qrep.passed, f"verify_3d_volume_mesh failed on +45/-45 per-ply: {qrep}"
    assert qrep.inverted_element_count == 0
    assert set(qrep.periodic_max_discrepancies.keys()) == {"x", "y", "z"}
    extent_xyz = float(np.linalg.norm(lam_xyz.domain.dims))
    assert all(d <= 1e-5 * extent_xyz for d in qrep.periodic_max_discrepancies.values())
    _assert_gmsh_reloads_cleanly(res_xyz.msh_path)


# ---------------------------------------------------------------------------
# 3. Interlaminar Voids: Zero-Thickness Delamination & Finite-Thickness Voids
# ---------------------------------------------------------------------------


def test_zero_thickness_delamination_interior_and_boundary_crossing(tmp_path: Path):
    # Case A: Interior elliptical zero-thickness delamination patch
    delam_patch = InterlaminarVoidSpec(
        interface_index=0,
        mode="zero_thickness_delamination",
        shape="ellipse",
        center_xy=(3.0, 3.0),
        size_xy=(2.6, 2.0),
        angle_deg=20.0,
    )
    lam = LaminateRVE3D.initialize_laminate(
        [0.0, 90.0],
        in_plane_dims=(6.0, 6.0),
        ply_thickness=3.2,
        fiber_vf=0.32,
        fiber_radius=0.5,
        interply_thickness=0.5,
        periodic_z=True,
        interlaminar_voids=[delam_patch],
        seed=61,
    )
    res = lam.create_mesh(
        mesh_name=str(tmp_path / "laminate_zero_delam"),
        mesh_size_factor=0.60,
        cohesive_delamination=False,
        check_periodicity=True,
    )
    assert res.cohesive_element_count == 0
    assert res.num_delamination_split_nodes > 0
    assert res.delamination_facet_count > 0

    pg2 = {name for dim, name in res.physical_groups if dim == 2}
    assert {"Delamination_Lower", "Delamination_Upper"}.issubset(pg2)

    extent = float(np.linalg.norm(lam.domain.dims))
    lrep = verify_laminate_mesh(res.msh_path, lam, cohesive_delamination=False)
    assert lrep.passed, f"Zero-thickness delamination verification failed: {lrep}"
    assert lrep.inverted_bulk_count == 0
    assert lrep.delamination_lower_faces == lrep.delamination_upper_faces > 0
    assert lrep.delamination_unshared_interior_nodes > 0
    assert lrep.delamination_shared_interior_nodes == 0
    assert lrep.max_delamination_node_gap <= 1e-12 * extent
    assert lrep.outside_delam_shared_facets > 0
    assert lrep.outside_delam_unshared_facets == 0
    assert lrep.periodicity_passed
    assert set(lrep.periodic_max_discrepancies.keys()) == {"x", "y", "z"}
    _assert_gmsh_reloads_cleanly(res.msh_path)

    # Case B: Rectangular zero-thickness delamination crossing periodic X boundary
    edge_patch = InterlaminarVoidSpec(
        interface_index=0,
        mode="zero_thickness_delamination",
        shape="rectangle",
        center_xy=(0.0, 3.0),
        size_xy=(2.2, 2.0),
    )
    lam_edge = LaminateRVE3D.initialize_laminate(
        [0.0, 90.0],
        in_plane_dims=(6.0, 6.0),
        ply_thickness=3.2,
        fiber_vf=0.32,
        fiber_radius=0.5,
        interply_thickness=0.5,
        periodic_z=False,
        interlaminar_voids=[edge_patch],
        seed=62,
    )
    res_edge = lam_edge.create_mesh(
        mesh_name=str(tmp_path / "laminate_zero_delam_edge"),
        mesh_size_factor=0.60,
        cohesive_delamination=False,
        check_periodicity=True,
    )
    lrep_edge = verify_laminate_mesh(res_edge.msh_path, lam_edge, cohesive_delamination=False)
    assert lrep_edge.passed, f"Boundary-crossing delamination failed: {lrep_edge}"
    assert lrep_edge.outside_delam_unshared_facets == 0
    assert lrep_edge.periodicity_passed
    _assert_gmsh_reloads_cleanly(res_edge.msh_path)


def test_finite_thickness_interlaminar_voids_ellipsoid_nurbs_and_wrap(tmp_path: Path):
    # Case A: Interior oblate ellipsoid interlaminar void
    ellip_void = InterlaminarVoidSpec(
        interface_index=0,
        mode="finite_thickness_void",
        shape="ellipse",
        center_xy=(3.0, 3.0),
        size_xy=(2.4, 1.8),
        thickness=0.48,
        angle_deg=15.0,
    )
    lam_e = LaminateRVE3D.initialize_laminate(
        [0.0, 90.0],
        in_plane_dims=(6.0, 6.0),
        ply_thickness=3.2,
        fiber_vf=0.32,
        fiber_radius=0.5,
        interply_thickness=0.6,
        periodic_z=False,
        interlaminar_voids=[ellip_void],
        seed=71,
    )
    res_e = lam_e.create_mesh(
        mesh_name=str(tmp_path / "laminate_void_ellipsoid"),
        mesh_size_factor=0.65,
        void_surface_group=True,
        check_periodicity=True,
    )
    assert res_e.void_volume > 0.0
    assert (2, "VoidSurface") in res_e.physical_groups

    lrep_e = verify_laminate_mesh(res_e.msh_path, lam_e, cohesive_delamination=False)
    assert lrep_e.passed, f"Oblate ellipsoid void verification failed: {lrep_e}"
    assert lrep_e.inverted_bulk_count == 0
    assert lrep_e.void_volume_rel_error <= 0.05, (
        f"Void volume error {lrep_e.void_volume_rel_error:.4f} > 5% "
        f"(sub={lrep_e.subtracted_void_volume:.6f}, ana={lrep_e.analytical_void_volume:.6f})"
    )
    assert lrep_e.periodicity_passed

    qrep_e = verify_3d_volume_mesh(
        res_e.msh_path,
        lam_e.domain,
        check_periodicity=True,
        has_voids=True,
        expected_void_volume=ellip_void.analytical_volume(),
        volume_tol_rel=0.05,
    )
    assert qrep_e.passed, f"verify_3d_volume_mesh failed on ellipsoid void: {qrep_e}"
    _assert_gmsh_reloads_cleanly(res_e.msh_path)

    # Case B: Closed-NURBS pancake void on periodic-Z wrap interface (interface_index == N - 1)
    wrap_void = InterlaminarVoidSpec(
        interface_index=1,
        mode="finite_thickness_void",
        shape="nurbs",
        center_xy=(3.0, 3.0),
        size_xy=(2.2, 1.8),
        thickness=0.50,
        seed=99,
    )
    lam_w = LaminateRVE3D.initialize_laminate(
        [0.0, 90.0],
        in_plane_dims=(6.0, 6.0),
        ply_thickness=3.2,
        fiber_vf=0.32,
        fiber_radius=0.5,
        interply_thickness=0.6,
        periodic_z=True,
        interlaminar_voids=[wrap_void],
        seed=72,
    )
    res_w = lam_w.create_mesh(
        mesh_name=str(tmp_path / "laminate_void_nurbs_wrap"),
        mesh_size_factor=0.65,
        void_surface_group=True,
        check_periodicity=True,
    )
    assert res_w.periodic_axes_enforced == (True, True, True)
    lrep_w = verify_laminate_mesh(res_w.msh_path, lam_w, cohesive_delamination=False)
    assert lrep_w.passed, f"NURBS wrap-interface void verification failed: {lrep_w}"
    assert lrep_w.inverted_bulk_count == 0
    assert lrep_w.void_volume_rel_error <= 0.05
    assert lrep_w.periodicity_passed
    assert set(lrep_w.periodic_max_discrepancies.keys()) == {"x", "y", "z"}
    _assert_gmsh_reloads_cleanly(res_w.msh_path)


# ---------------------------------------------------------------------------
# 4. Combined Cohesive Delamination + Zero-Thickness Delamination (Single Pass)
# ---------------------------------------------------------------------------


def test_combined_cohesive_and_zero_thickness_delamination_single_pass(tmp_path: Path):
    crack_patch = InterlaminarVoidSpec(
        interface_index=0,
        mode="zero_thickness_delamination",
        shape="ellipse",
        center_xy=(3.0, 3.0),
        size_xy=(2.4, 1.8),
    )
    lam = LaminateRVE3D.initialize_laminate(
        [45.0, -45.0],
        in_plane_dims=(6.5, 6.5),
        ply_thickness=3.2,
        fiber_vf=0.30,
        fiber_radius=0.5,
        interply_thickness=0.5,
        periodic_z=True,
        interlaminar_voids=[crack_patch],
        seed=81,
    )
    res = lam.create_mesh(
        mesh_name=str(tmp_path / "laminate_combined_coh_delam"),
        mesh_size_factor=0.65,
        cohesive_delamination=True,
        check_periodicity=True,
    )
    assert res.cohesive_element_count > 0
    assert "Cohesive_Delamination" in res.cohesive_groups
    assert res.delamination_facet_count > 0
    assert res.num_delamination_split_nodes > 0

    pg_all = set(res.physical_groups)
    assert (3, "Cohesive_Delamination") in pg_all
    assert (2, "Delamination_Lower") in pg_all
    assert (2, "Delamination_Upper") in pg_all
    assert (3, "Interply") in pg_all
    assert (3, "Fibers") in pg_all
    assert (3, "Matrix") in pg_all

    extent = float(np.linalg.norm(lam.domain.dims))
    lrep = verify_laminate_mesh(res.msh_path, lam, cohesive_delamination=True)
    assert lrep.passed, f"Combined cohesive + zero-thickness delam failed: {lrep}"
    assert lrep.inverted_bulk_count == 0
    assert lrep.cohesive_element_count > 0
    assert lrep.max_cohesive_zero_thickness_error <= 1e-12 * extent
    assert lrep.delamination_lower_faces == lrep.delamination_upper_faces > 0
    assert lrep.delamination_unshared_interior_nodes > 0
    assert lrep.delamination_shared_interior_nodes == 0
    assert lrep.max_delamination_node_gap <= 1e-12 * extent
    assert lrep.periodicity_passed
    assert set(lrep.periodic_max_discrepancies.keys()) == {"x", "y", "z"}
    assert all(d <= 1e-5 * extent for d in lrep.periodic_max_discrepancies.values())
    _assert_gmsh_reloads_cleanly(res.msh_path)


def test_rational_angle_ply_pm30_and_rectangular_finite_void(tmp_path: Path):
    """Verify general commensurate angle-ply ([+30/-30]) + rectangular finite-thickness void."""
    lam_probe = LaminateRVE3D.initialize_laminate(
        [30.0, -30.0],
        ply_thickness=3.0,
        fiber_vf=0.28,
        fiber_radius=0.45,
        interply_thickness=0.5,
        periodic_z=False,
        seed=91,
    )
    lx, ly = lam_probe.in_plane_dims
    rect_void = InterlaminarVoidSpec(
        interface_index=0,
        mode="finite_thickness_void",
        shape="rectangle",
        center_xy=(0.5 * lx, 0.5 * ly),
        size_xy=(0.35 * lx, 0.35 * ly),
        thickness=0.40,
        angle_deg=10.0,
    )
    lam = LaminateRVE3D.initialize_laminate(
        [30.0, -30.0],
        in_plane_dims=(lx, ly),
        ply_thickness=3.0,
        fiber_vf=0.28,
        fiber_radius=0.45,
        interply_thickness=0.5,
        periodic_z=False,
        interlaminar_voids=[rect_void],
        seed=91,
    )
    assert lam.verify_packing().passed
    res = lam.create_mesh(
        mesh_name=str(tmp_path / "laminate_pm30_rect_void"),
        mesh_size_factor=0.80,
        void_surface_group=True,
        check_periodicity=True,
    )
    assert (2, "VoidSurface") in res.physical_groups
    lrep = verify_laminate_mesh(res.msh_path, lam, cohesive_delamination=False)
    assert lrep.passed, f"[+30/-30] rectangular void failed: {lrep}"
    assert lrep.inverted_bulk_count == 0
    assert lrep.void_volume_rel_error <= 0.05
    assert lrep.periodicity_passed
    extent = float(np.linalg.norm(lam.domain.dims))
    assert set(lrep.periodic_max_discrepancies.keys()) == {"x", "y"}
    assert all(d <= 1e-5 * extent for d in lrep.periodic_max_discrepancies.values())
    _assert_gmsh_reloads_cleanly(res.msh_path)


def test_micron_scale_rectangular_zero_thickness_delamination(tmp_path: Path):
    """Regression test for P1-2: dimensionless relative tol in contains_xy at micron scale."""
    scale = 1e-5  # 10 microns per unit -> rx ~ 1.1e-5 m
    lx = 6.0 * scale
    ly = 6.0 * scale
    rect_delam = InterlaminarVoidSpec(
        interface_index=0,
        mode="zero_thickness_delamination",
        shape="rectangle",
        center_xy=(3.0 * scale, 3.0 * scale),
        size_xy=(2.2 * scale, 1.8 * scale),
    )

    # Unit-level check of dimensionless tol at micron scale (rx = 1.1e-5, ry = 0.9e-5)
    rx, ry = rect_delam.semi_axes_xy
    cx, cy = rect_delam.center_xy
    assert bool(rect_delam.contains_xy(np.array([cx, cy]), lx=lx, ly=ly, tol=-2e-2))
    assert bool(
        rect_delam.contains_xy(np.array([cx + 0.95 * rx, cy]), lx=lx, ly=ly, tol=-2e-2)
    )
    assert not bool(
        rect_delam.contains_xy(np.array([cx + 1.05 * rx, cy]), lx=lx, ly=ly, tol=1e-6)
    )
    assert not bool(
        rect_delam.contains_xy(np.array([cx + 1.05 * rx, cy]), lx=lx, ly=ly, tol=1e-5)
    )
    assert not bool(rect_delam.contains_xy(np.array([cx, cy]), lx=lx, ly=ly, tol=-1.5))

    # Full 3D micron-scale meshing + verification
    lam = LaminateRVE3D.initialize_laminate(
        [0.0, 90.0],
        in_plane_dims=(lx, ly),
        ply_thickness=3.2 * scale,
        fiber_vf=0.32,
        fiber_radius=0.5 * scale,
        interply_thickness=0.5 * scale,
        periodic_z=False,
        interlaminar_voids=[rect_delam],
        seed=97,
    )
    res = lam.create_mesh(
        mesh_name=str(tmp_path / "laminate_micron_rect_delam"),
        mesh_size_factor=0.65 * scale,
        cohesive_delamination=False,
        check_periodicity=True,
    )
    extent = float(np.linalg.norm(lam.domain.dims))
    lrep = verify_laminate_mesh(res.msh_path, lam, cohesive_delamination=False)
    assert lrep.passed, f"Micron-scale rectangular delamination failed: {lrep}"
    assert lrep.inverted_bulk_count == 0
    assert lrep.delamination_lower_faces == lrep.delamination_upper_faces > 0
    assert lrep.delamination_unshared_interior_nodes > 0
    assert lrep.delamination_shared_interior_nodes == 0
    assert lrep.max_delamination_node_gap <= 1e-12 * extent
    assert lrep.outside_delam_shared_facets > 0
    assert lrep.outside_delam_unshared_facets == 0
    assert lrep.periodicity_passed
    assert set(lrep.periodic_max_discrepancies.keys()) == {"x", "y"}
    assert all(d <= 1e-5 * extent for d in lrep.periodic_max_discrepancies.values())
    _assert_gmsh_reloads_cleanly(res.msh_path)
