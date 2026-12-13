"""Tests for per-element local orthonormal material orientation basis computation and export."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from fiber_matrix.export.orientation import (
    OrientationFieldResult,
    OrientationVerificationReport,
    compute_element_orientations,
    export_orientations_hdf5,
    export_orientations_json,
    export_orientations_npz,
    export_orientations_vtk,
    load_orientations_hdf5,
    load_orientations_json,
    load_orientations_npz,
)
from fiber_matrix.generation.cylinder_packing_3d import DeformableCylinderRVE3D
from fiber_matrix.generation.laminate_3d import LaminateRVE3D
from fiber_matrix.generation.nurbs_packing_3d import RigidNURBSPackingRVE3D
from fiber_matrix.meshing.gmsh_mesher_3d_packing import (
    DeformableCylinderMesher3D,
    RigidNURBSMesher3D,
)
from fiber_matrix.meshing.shaped_mesher_3d import SweptShapedFiberMesher3D
from fiber_matrix.models.beam import BeamEndCondition
from fiber_matrix.models.boundary import BoundaryType
from fiber_matrix.models.boundary_3d import BoxDomain3D
from fiber_matrix.models.coating import CoatingSpec
from fiber_matrix.models.cross_section import CrossSection2D
from fiber_matrix.models.cylinder_3d import DeformableCylinder3D
from fiber_matrix.models.nurbs_generator import (
    ParticleShapeDescriptor,
    generate_nerds_nurbs_particle,
)
from fiber_matrix.models.rigid_particle_3d import (
    RigidNURBSParticle3D,
    quat_from_axis_angle,
    quat_to_rotation_matrix,
)
from fiber_matrix.models.shaped_fiber_3d import SweptShapedFiber3D
from fiber_matrix.rve import FiberRVE


def test_curved_3d_fiber_orientations_and_exporters(tmp_path: Path):
    """Curved wavy 3D fiber elements match analytical centerline tangents >= 1 - 1e-4."""
    domain = BoxDomain3D(
        dims=(6.0, 6.0, 10.0),
        boundary_type=BoundaryType.PERIODIC,
        origin=(0.0, 0.0, 0.0),
    )
    cyl = DeformableCylinder3D(
        index=0,
        midpoint=(3.0, 3.0, 5.0),
        direction=(0.0, 0.0, 1.0),
        length=10.0,
        radius=0.75,
        end_condition=BeamEndCondition.PERIODIC,
        num_elements=12,
        continuous=True,
        waviness_amplitude_1=0.45,
        waviness_amplitude_2=0.25,
        waviness_phase_1=0.3,
        waviness_phase_2=1.1,
        waviness_harmonics=1,
    )
    rve = DeformableCylinderRVE3D()
    rve.domain = domain
    rve.cylinders = [cyl]

    coating = CoatingSpec.uniform(thickness=0.18, radial_elements=1)
    rve.set_coating(coating)

    mesher = DeformableCylinderMesher3D(mesh_name=str(tmp_path / "curved_coated"))
    mres = mesher.create_mesh(
        [cyl],
        domain,
        mesh_size_factor=0.65,
        coating=coating,
        check_periodicity=False,
    )

    # 1. Default radial_hoop_axial mode
    ori = compute_element_orientations(
        mres.msh_path, rve, coating_basis_mode="radial_hoop_axial"
    )
    rep = ori.verify_orthonormality(tol=1e-10)
    assert isinstance(rep, OrientationVerificationReport)
    assert rep.passed, f"Orthonormality failed: {rep}"
    assert rep.max_unit_length_error <= 1e-10
    assert rep.max_orthogonality_error <= 1e-10
    assert rep.max_det_error <= 1e-10

    groups = np.array(ori.element_groups)
    fib_idx = np.flatnonzero(groups == "Fibers")
    coat_idx = np.flatnonzero(groups == "Interphase")
    mat_idx = np.flatnonzero(groups == "Matrix")
    assert fib_idx.size > 0
    assert coat_idx.size > 0
    assert mat_idx.size > 0

    # Refine s_exact analytically on the periodic-extended centerline (matching z_periodic=True)
    s_ext = np.linspace(-0.2 * cyl.length, 1.2 * cyl.length, 6001)
    k_sh = np.floor(s_ext / cyl.length)
    s_wrap = np.clip(s_ext - k_sh * cyl.length, 0.0, cyl.length)
    cont_vec = cyl.continuation_vector()
    r_dense = cyl.get_centerline_points(s_wrap) + k_sh[:, np.newaxis] * cont_vec[np.newaxis, :]
    t_dense = cyl.get_centerline_tangents(s_wrap)

    min_fib_dot = 1.0
    for loc_i, el_i in enumerate(fib_idx):
        c_pt = ori.element_centroids[el_i]
        best_j = int(np.argmin(np.sum((r_dense - c_pt[np.newaxis, :]) ** 2, axis=1)))
        t_ref = t_dense[best_j]
        dot_val = abs(float(np.dot(ori.e1[el_i], t_ref)))
        min_fib_dot = min(min_fib_dot, dot_val)
    assert min_fib_dot >= 1.0 - 1e-4, f"Fiber tangent alignment too low: {min_fib_dot}"

    # Verify curved coating radial/hoop/axial alignment >= 1 - 1e-3
    min_coat_nr_dot = 1.0
    min_coat_nt_dot = 1.0
    min_coat_ax_dot = 1.0
    for el_i in coat_idx:
        c_pt = ori.element_centroids[el_i]
        best_j = int(np.argmin(np.sum((r_dense - c_pt[np.newaxis, :]) ** 2, axis=1)))
        r_ref = r_dense[best_j]
        t_ref = t_dense[best_j]
        diff = c_pt - r_ref
        rp = diff - float(np.dot(diff, t_ref)) * t_ref
        nr_ref = rp / float(np.linalg.norm(rp))
        nth_ref = np.cross(t_ref, nr_ref)
        nth_ref /= float(np.linalg.norm(nth_ref))

        min_coat_nr_dot = min(min_coat_nr_dot, float(np.dot(ori.e1[el_i], nr_ref)))
        min_coat_nt_dot = min(min_coat_nt_dot, float(np.dot(ori.e2[el_i], nth_ref)))
        min_coat_ax_dot = min(min_coat_ax_dot, float(np.dot(ori.e3[el_i], t_ref)))

    assert min_coat_nr_dot >= 1.0 - 1e-3
    assert min_coat_nt_dot >= 1.0 - 1e-3
    assert min_coat_ax_dot >= 1.0 - 1e-3

    # Verify matrix elements are exact global Cartesian
    assert np.allclose(ori.e1[mat_idx], [1.0, 0.0, 0.0], atol=1e-14)
    assert np.allclose(ori.e2[mat_idx], [0.0, 1.0, 0.0], atol=1e-14)
    assert np.allclose(ori.e3[mat_idx], [0.0, 0.0, 1.0], atol=1e-14)

    # 2. axial_radial_hoop mode check
    ori_arh = compute_element_orientations(
        mres.msh_path, rve, coating_basis_mode="axial_radial_hoop"
    )
    assert ori_arh.verify_orthonormality(tol=1e-10).passed
    # In axial_radial_hoop: e1 = t (which was e3), e2 = n_r (which was e1), e3 = n_theta (which was e2)
    assert np.allclose(ori_arh.e1[coat_idx], ori.e3[coat_idx], atol=1e-12)
    assert np.allclose(ori_arh.e2[coat_idx], ori.e1[coat_idx], atol=1e-12)
    assert np.allclose(ori_arh.e3[coat_idx], ori.e2[coat_idx], atol=1e-12)

    # 3. Round-trip verification for ALL exporters (.npz, .h5, .json, .vtk)
    npz_path = export_orientations_npz(ori, tmp_path / "ori.npz")
    ori_npz = load_orientations_npz(npz_path)
    assert np.array_equal(ori_npz.element_ids, ori.element_ids)
    assert ori_npz.element_groups == ori.element_groups
    assert np.allclose(ori_npz.e1, ori.e1, atol=0.0, rtol=0.0)
    assert np.allclose(ori_npz.e2, ori.e2, atol=0.0, rtol=0.0)
    assert np.allclose(ori_npz.e3, ori.e3, atol=0.0, rtol=0.0)

    h5_path = export_orientations_hdf5(ori, tmp_path / "ori.h5")
    assert h5_path.read_bytes()[:8] == b"\x89HDF\r\n\x1a\n"
    ori_h5 = load_orientations_hdf5(h5_path)
    assert np.array_equal(ori_h5.element_ids, ori.element_ids)
    assert ori_h5.element_groups == ori.element_groups
    assert np.allclose(ori_h5.e1, ori.e1, atol=0.0, rtol=0.0)
    assert np.allclose(ori_h5.e2, ori.e2, atol=0.0, rtol=0.0)
    assert np.allclose(ori_h5.e3, ori.e3, atol=0.0, rtol=0.0)

    json_path = export_orientations_json(ori, tmp_path / "ori.json")
    ori_json = load_orientations_json(json_path)
    assert np.array_equal(ori_json.element_ids, ori.element_ids)
    assert ori_json.element_groups == ori.element_groups
    assert np.allclose(ori_json.e1, ori.e1, atol=1e-14)

    vtk_path = export_orientations_vtk(mres.msh_path, ori, tmp_path / "ori.vtk")
    vtk_text = vtk_path.read_text(encoding="utf-8")
    assert "DATASET UNSTRUCTURED_GRID" in vtk_text
    assert f"CELL_DATA {len(ori.element_ids)}" in vtk_text
    assert "VECTORS e1 double" in vtk_text
    assert "VECTORS e2 double" in vtk_text
    assert "VECTORS e3 double" in vtk_text


def test_rotated_ellipsoid_particle_and_coating_orientations(tmp_path: Path):
    """Rotated ellipsoid particle e1 matches rotated major axis to <= 1e-10 (no pole bias)."""
    # Smooth exact triaxial ellipsoid: a > b > c along local (x, y, z)
    desc = ParticleShapeDescriptor(
        equivalent_radius=1.0,
        aspect_ratios=(2.2, 1.3, 0.8),
        roughness=0.0,
        angularity=0.0,
        num_u=12,
        num_v=16,
        seed=7,
    )
    shape = generate_nerds_nurbs_particle(desc)

    axis = np.array([1.0, 2.0, -1.5], dtype=np.float64)
    angle = 1.13  # rad
    q_rot = quat_from_axis_angle(axis, angle)
    R_p = quat_to_rotation_matrix(q_rot)
    expected_major = R_p @ np.array([1.0, 0.0, 0.0], dtype=np.float64)
    expected_inter = R_p @ np.array([0.0, 1.0, 0.0], dtype=np.float64)
    expected_minor = R_p @ np.array([0.0, 0.0, 1.0], dtype=np.float64)

    domain = BoxDomain3D(
        dims=(8.0, 8.0, 8.0),
        boundary_type=BoundaryType.PERIODIC,
        origin=(0.0, 0.0, 0.0),
    )
    particle = RigidNURBSParticle3D(
        index=0,
        shape=shape,
        position=np.array([4.0, 4.0, 4.0], dtype=np.float64),
        quaternion=q_rot,
    )
    rve = RigidNURBSPackingRVE3D()
    rve.domain = domain
    rve.particles = [particle]
    coating = CoatingSpec.uniform(thickness=0.20, radial_elements=1)
    rve.set_coating(coating)

    mesher = RigidNURBSMesher3D(mesh_name=str(tmp_path / "rot_ellipsoid"))
    mres = mesher.create_mesh(
        [particle],
        domain,
        mesh_size_factor=0.60,
        coating=coating,
        check_periodicity=False,
    )

    ori = compute_element_orientations(
        mres.msh_path, rve, coating_basis_mode="radial_hoop_axial"
    )
    rep = ori.verify_orthonormality(tol=1e-10)
    assert rep.passed, f"Orthonormality failed: {rep}"

    groups = np.array(ori.element_groups)
    part_idx = np.flatnonzero(groups == "Particles")
    coat_idx = np.flatnonzero(groups == "Interphase")
    assert part_idx.size > 0
    assert coat_idx.size > 0

    # Rotated ellipsoid major axis alignment <= 1e-10!
    dots_major = np.abs(ori.e1[part_idx] @ expected_major)
    dots_inter = np.abs(ori.e2[part_idx] @ expected_inter)
    dots_minor = np.abs(ori.e3[part_idx] @ expected_minor)
    assert float(np.min(dots_major)) >= 1.0 - 1e-10, (
        f"Major axis alignment error: {1.0 - float(np.min(dots_major)):.3e}"
    )
    assert float(np.min(dots_inter)) >= 1.0 - 1e-10
    assert float(np.min(dots_minor)) >= 1.0 - 1e-10

    # Coating elements around particle: e1 points outward (positive dot with centroid - center)
    rel_coat = ori.element_centroids[coat_idx] - particle.position[np.newaxis, :]
    rel_coat /= np.linalg.norm(rel_coat, axis=1, keepdims=True)
    outward_dots = np.einsum("ij,ij->i", ori.e1[coat_idx], rel_coat)
    assert float(np.min(outward_dots)) > 0.5


def test_2d_coated_fiber_rve_orientations(tmp_path: Path):
    """2D FiberRVE with single-layer coating verifies exact radial/hoop/axial frames."""
    rve = FiberRVE()
    coating = CoatingSpec.uniform(thickness=0.15, radial_elements=2)
    rve.initialize_rectangle_rve(
        num_fibers=4,
        vf=0.25,
        avg_diam=2.0,
        boundary_type=BoundaryType.PERIODIC,
        coating=coating,
    )
    rve.place_initial_fibers()
    rve.solve_fiber_locations(min_spacing_ratio=0.05, iterations_max=400)
    mesh_stem = tmp_path / "coated_2d"
    rve.create_mesh(
        mesh_name=str(mesh_stem),
        mesh_size_factor=0.35,
        coating=coating,
    )
    msh_path = mesh_stem.with_suffix(".msh")

    ori = compute_element_orientations(
        msh_path, rve, coating_basis_mode="radial_hoop_axial"
    )
    rep = ori.verify_orthonormality(tol=1e-10)
    assert rep.passed

    groups = np.array(ori.element_groups)
    fib_idx = np.flatnonzero(groups == "Fibers")
    coat_idx = np.flatnonzero(groups == "Interphase")
    assert fib_idx.size > 0 and coat_idx.size > 0

    # Fiber axial vector e1 == (0, 0, 1)
    assert np.allclose(ori.e1[fib_idx], [0.0, 0.0, 1.0], atol=1e-12)
    # Coating axial vector e3 == (0, 0, 1), and e1 . e2 == 0 in XY plane
    assert np.allclose(ori.e3[coat_idx], [0.0, 0.0, 1.0], atol=1e-12)
    assert np.allclose(ori.e1[coat_idx, 2], 0.0, atol=1e-12)
    assert np.allclose(ori.e2[coat_idx, 2], 0.0, atol=1e-12)

    # Check exact analytical radial & hoop direction against periodic fiber centers
    from fiber_matrix.generation.shaped_packing_2d import _extract_periodic_shifts

    shifts = _extract_periodic_shifts(rve.boundaries, max_ring=1)
    all_centers = np.array(
        [f.center[:2] + sh for f in rve.fibers for sh in shifts], dtype=np.float64
    )
    min_nr = 1.0
    min_nt = 1.0
    for el_i in coat_idx:
        c2 = ori.element_centroids[el_i, :2]
        j = int(np.argmin(np.sum((all_centers - c2[np.newaxis, :]) ** 2, axis=1)))
        d = c2 - all_centers[j]
        nr = np.array([d[0], d[1], 0.0], dtype=np.float64)
        nr /= float(np.linalg.norm(nr))
        nth = np.array([-nr[1], nr[0], 0.0], dtype=np.float64)
        min_nr = min(min_nr, float(np.dot(ori.e1[el_i], nr)))
        min_nt = min(min_nt, float(np.dot(ori.e2[el_i], nth)))
    assert min_nr >= 1.0 - 1e-10
    assert min_nt >= 1.0 - 1e-10


def test_swept_twisted_fiber_and_laminate_orientations(tmp_path: Path):
    """Swept twisted elliptical 3D fiber and [0/90] laminate produce exact frames."""
    # A. Swept & twisted non-circular 3D fiber
    domain = BoxDomain3D(
        dims=(6.0, 6.0, 8.0),
        boundary_type=(BoundaryType.PERIODIC, BoundaryType.PERIODIC, BoundaryType.FINITE),
        origin=(0.0, 0.0, 0.0),
    )
    section = CrossSection2D.elliptical(a=0.9, b=0.45)
    sf = SweptShapedFiber3D(
        index=0,
        midpoint=(3.0, 3.0, 4.0),
        direction=(0.0, 0.0, 1.0),
        length=8.0,
        section=section,
        total_twist=math.pi / 2.0,
        continuous=True,
        waviness_amplitude_1=0.25,
    )
    smesher = SweptShapedFiberMesher3D(mesh_name=str(tmp_path / "swept"))
    smres = smesher.create_mesh([sf], domain, mesh_size_factor=0.65, check_periodicity=False)

    ori_sw = compute_element_orientations(smres.msh_path, ([sf], domain))
    assert ori_sw.verify_orthonormality(tol=1e-10).passed
    fib_idx = np.flatnonzero(np.array(ori_sw.element_groups) == "Fibers")
    assert fib_idx.size > 0
    # Check twisted frame e2 aligns with twisted Bishop u(s*)
    s_dense = np.linspace(0.0, sf.length, 2001)
    r_dense = sf.get_centerline_points(s_dense)
    U_d, _, T_d = sf.get_frames(s_dense, apply_twist=True)
    min_t_dot = 1.0
    min_u_dot = 1.0
    for el_i in fib_idx:
        c = ori_sw.element_centroids[el_i]
        j = int(np.argmin(np.sum((r_dense - c[np.newaxis, :]) ** 2, axis=1)))
        min_t_dot = min(min_t_dot, abs(float(np.dot(ori_sw.e1[el_i], T_d[j]))))
        min_u_dot = min(min_u_dot, abs(float(np.dot(ori_sw.e2[el_i], U_d[j]))))
    assert min_t_dot >= 1.0 - 1e-4
    assert min_u_dot >= 1.0 - 1e-3

    # B. [0/90] Laminate RVE
    lam = LaminateRVE3D.initialize_laminate(
        layup=[0.0, 90.0],
        ply_thickness=3.2,
        in_plane_dims=(6.0, 6.0),
        fiber_vf=0.25,
        fiber_radius=0.65,
        interply_thickness=0.4,
        periodic_z=False,
        seed=42,
    )
    lres = lam.create_mesh(
        mesh_name=str(tmp_path / "lam_0_90"),
        mesh_size_factor=0.75,
        per_ply_groups=True,
        check_periodicity=False,
    )
    ori_lam = compute_element_orientations(lres.msh_path, lam)
    assert ori_lam.verify_orthonormality(tol=1e-10).passed
    g_lam = np.array(ori_lam.element_groups)
    ply0 = np.flatnonzero(g_lam == "Ply_0_Fibers")
    ply1 = np.flatnonzero(g_lam == "Ply_1_Fibers")
    interply = np.flatnonzero(g_lam == "Interply")
    assert ply0.size > 0 and ply1.size > 0 and interply.size > 0
    assert np.allclose(np.abs(ori_lam.e1[ply0, 0]), 1.0, atol=1e-12)
    assert np.allclose(np.abs(ori_lam.e1[ply1, 1]), 1.0, atol=1e-12)
    assert np.allclose(ori_lam.e1[interply], [1.0, 0.0, 0.0], atol=1e-14)


def test_shaped_2d_fiber_rve_orientations(tmp_path: Path):
    """ShapedFiberRVE2D elliptical fibers align e1 with +z and e2 with rotated major axis."""
    from fiber_matrix.generation.shaped_packing_2d import ShapedFiberRVE2D

    sec = CrossSection2D.elliptical(a=1.3, b=0.65)
    rve = ShapedFiberRVE2D()
    rve.initialize_rectangle_rve(
        num_fibers=1, section=sec, vf=0.25, boundary_type=BoundaryType.PERIODIC, seed=4
    )
    rve.fibers[0].center = np.array([0.5 * rve.rve_dims[0], 0.5 * rve.rve_dims[1]])
    target_angle = 0.65  # rad
    rve.fibers[0].angle = target_angle

    mres = rve.create_mesh(
        mesh_name=str(tmp_path / "shaped_ellip"),
        mesh_size_factor=0.35,
        check_periodicity=False,
    )
    ori = compute_element_orientations(mres.msh_path, rve)
    assert ori.verify_orthonormality(tol=1e-10).passed
    fib_idx = np.flatnonzero(np.array(ori.element_groups) == "Fibers")
    assert fib_idx.size > 0
    expected_e2 = np.array([math.cos(target_angle), math.sin(target_angle), 0.0])
    assert np.allclose(ori.e1[fib_idx], [0.0, 0.0, 1.0], atol=1e-12)
    assert np.allclose(np.abs(ori.e2[fib_idx] @ expected_e2), 1.0, atol=1e-12)


def test_polydisperse_adjacent_3d_fibers_exact_nearest_surface(tmp_path: Path):
    """Polydisperse thick (r=1.5, z-aligned) + thin (r=0.5, y-aligned) fibers have zero 90-deg misassignment."""
    from fiber_matrix.export.orientation import _OrientationResolver

    domain = BoxDomain3D(
        dims=(10.0, 10.0, 10.0),
        boundary_type=BoundaryType.FINITE,
        origin=(0.0, 0.0, 0.0),
    )
    c_thick = DeformableCylinder3D(
        index=0,
        midpoint=(3.0, 5.0, 5.0),
        direction=(0.0, 0.0, 1.0),
        length=6.0,
        radius=1.5,
        continuous=False,
    )
    c_thin = DeformableCylinder3D(
        index=1,
        midpoint=(5.2, 5.0, 5.0),
        direction=(0.0, 1.0, 0.0),
        length=6.0,
        radius=0.5,
        continuous=False,
    )
    rve = DeformableCylinderRVE3D()
    rve.domain = domain
    rve.cylinders = [c_thick, c_thin]

    # Direct resolver check at point strictly inside thick fiber (x=4.35 -> dist_thick=1.35 < 1.5,
    # dist_thin=0.85 > 0.5: closer to thin centerline, yet strictly inside thick fiber!)
    resolver = _OrientationResolver(rve)
    q = np.array([[4.35, 5.0, 5.0], [4.85, 5.0, 5.0]], dtype=np.float64)
    sd, _rc, tan, _, _ = resolver.query_fibers_batch(q)
    assert abs(float(sd[0]) - (-0.15)) <= 1e-10
    assert abs(float(np.dot(tan[0], [0.0, 0.0, 1.0]))) >= 1.0 - 1e-12
    assert abs(float(sd[1]) - (-0.15)) <= 1e-10
    assert abs(float(np.dot(tan[1], [0.0, 1.0, 0.0]))) >= 1.0 - 1e-12

    # Full end-to-end mesh orientation check
    mesher = DeformableCylinderMesher3D(mesh_name=str(tmp_path / "polydisperse_3d"))
    mres = mesher.create_mesh(
        [c_thick, c_thin],
        domain,
        mesh_size_factor=0.75,
        check_periodicity=False,
    )
    ori = compute_element_orientations(mres.msh_path, rve)
    assert ori.verify_orthonormality(tol=1e-10).passed

    groups = np.array(ori.element_groups)
    fib_idx = np.flatnonzero(groups == "Fibers")
    assert fib_idx.size > 0
    fib_c = ori.element_centroids[fib_idx]
    in_thick = fib_idx[fib_c[:, 0] < 4.55]
    in_thin = fib_idx[fib_c[:, 0] > 4.65]
    assert in_thick.size > 0 and in_thin.size > 0
    assert float(np.min(np.abs(ori.e1[in_thick] @ np.array([0.0, 0.0, 1.0])))) >= 1.0 - 1e-10
    assert float(np.min(np.abs(ori.e1[in_thin] @ np.array([0.0, 1.0, 0.0])))) >= 1.0 - 1e-10


def test_orientation_validation_errors(tmp_path: Path):
    """Invalid coating_basis_mode and missing mesh files raise clear errors."""
    with pytest.raises(ValueError, match="coating_basis_mode"):
        compute_element_orientations(
            tmp_path / "nonexistent.msh", FiberRVE(), coating_basis_mode="bad_mode"  # type: ignore[arg-type]
        )
    with pytest.raises(FileNotFoundError):
        compute_element_orientations(tmp_path / "nonexistent.msh", FiberRVE())
