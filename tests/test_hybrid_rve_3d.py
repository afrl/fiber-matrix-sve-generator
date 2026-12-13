"""Tests for multi-phase hybrid 3D RVEs (fibers + rigid NURBS particles + voids):
joint packing, independent verification, and conforming periodic 3D meshing.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from fiber_matrix.generation.hybrid_rve_3d import (
    HybridPackingSolver3D,
    HybridRVE3D,
    verify_hybrid_packing_3d,
)
from fiber_matrix.meshing.hybrid_mesher_3d import (
    HybridMesher3D,
    verify_hybrid_3d_volume_mesh,
)
from fiber_matrix.models.boundary import BoundaryType
from fiber_matrix.models.boundary_3d import BoxDomain3D
from fiber_matrix.models.cylinder_3d import DeformableCylinder3D
from fiber_matrix.models.nurbs_generator import (
    ParticleShapeDescriptor,
    generate_nerds_nurbs_particle,
)
from fiber_matrix.models.rigid_particle_3d import RigidNURBSParticle3D


# ---------------------------------------------------------------------------
# 1. Deep Fiber-Particle Overlap Resolution & Negative-Case Verifier Test
# ---------------------------------------------------------------------------


def test_fiber_particle_deep_overlap_detection_and_resolution() -> None:
    """Deliberately place a NURBS particle centered directly on a fiber centerline,
    verify the verifier catches the overlap, then solve and verify zero overlap.
    """
    domain = BoxDomain3D(dims=(10.0, 10.0, 10.0), boundary_type=BoundaryType.PERIODIC)
    cyl = DeformableCylinder3D(
        index=0,
        midpoint=(5.0, 5.0, 5.0),
        direction=(0.0, 0.0, 1.0),
        length=10.0,
        radius=0.8,
        youngs_modulus=5.0,
        continuous=True,
    )
    shape = generate_nerds_nurbs_particle(
        ParticleShapeDescriptor(
            equivalent_radius=1.0,
            aspect_ratios=(1.3, 1.0, 0.8),
            roughness=0.18,
            angularity=0.35,
            seed=101,
        )
    )
    # Deliberately intersecting right at (5.0, 5.0, 5.0)
    part = RigidNURBSParticle3D(index=0, shape=shape, position=(5.0, 5.0, 5.0))

    # Verifier must catch the overlap before solving
    rep_before = verify_hybrid_packing_3d([cyl], [part], domain, min_gap=0.0)
    assert not rep_before.passed
    assert (0, 0) in rep_before.overlapping_fiber_particle_pairs
    assert rep_before.max_fiber_particle_overlap > 0.5

    solver = HybridPackingSolver3D(min_spacing_ratio=0.06, iterations_max=400)
    res = solver.solve([cyl], [part], domain)
    assert res.converged, f"Failed to resolve deep overlap: {res}"

    rep_after = verify_hybrid_packing_3d([cyl], [part], domain, min_gap=0.0)
    assert rep_after.passed, f"Verification failed after solve: {rep_after}"
    assert rep_after.overlapping_fiber_particle_pairs == []
    assert rep_after.rigidity_preserved
    assert rep_after.max_equilibrium_residual < 1e-10


# ---------------------------------------------------------------------------
# 2. Multi-Phase Hybrid Packing (Continuous & Chopped, Periodic & Mixed BCs)
# ---------------------------------------------------------------------------


def test_hybrid_rve_continuous_fibers_and_particles_periodic_packing() -> None:
    rve = HybridRVE3D().initialize_box_rve(
        box_dims=(10.0, 10.0, 10.0),
        boundary_type=BoundaryType.PERIODIC,
    )
    rve.add_fibers(
        num_fibers=4,
        avg_diam=1.5,
        continuous=True,
        youngs_modulus=10.0,
        seed=11,
    )
    rve.add_particles(
        num_particles=6,
        equivalent_radius=0.85,
        roughness=0.18,
        angularity=0.35,
        seed=22,
    )

    res = rve.solve(min_spacing_ratio=0.05, iterations_max=600)
    assert res.converged, f"Hybrid periodic packing did not converge: {res}"
    assert res.fiber_vf > 0.05
    assert res.particle_vf > 0.01

    rep = rve.verify(min_gap=0.0)
    assert rep.passed, f"Hybrid verification failed: {rep}"
    assert rep.overlapping_fiber_pairs == []
    assert rep.overlapping_particle_pairs == []
    assert rep.overlapping_fiber_particle_pairs == []
    assert rep.rigidity_preserved


def test_hybrid_rve_chopped_orientation_fibers_and_particles_mixed_bcs() -> None:
    target_a2 = np.diag([0.5, 0.3, 0.2])
    rve = HybridRVE3D().initialize_box_rve(
        box_dims=(12.0, 12.0, 12.0),
        boundary_type=(BoundaryType.PERIODIC, BoundaryType.PERIODIC, BoundaryType.FINITE),
    )
    rve.add_fibers(
        num_fibers=6,
        avg_diam=0.9,
        fiber_length=4.0,
        continuous=False,
        target_orientation_tensor=target_a2,
        orientation_method="bingham",
        seed=31,
    )
    rve.add_particles(
        num_particles=5,
        equivalent_radius=0.8,
        roughness=0.15,
        angularity=0.30,
        seed=41,
    )

    res = rve.solve(min_spacing_ratio=0.05, iterations_max=600)
    assert res.converged, f"Mixed-BC hybrid packing did not converge: {res}"

    rep = rve.verify(min_gap=0.0)
    assert rep.passed, f"Mixed-BC hybrid verification failed: {rep}"
    assert rep.max_boundary_violation <= 1e-3


# ---------------------------------------------------------------------------
# 3. Conforming Periodic Hybrid 3D Meshing (Fibers + Particles)
# ---------------------------------------------------------------------------


def test_hybrid_mesher_3d_fibers_and_particles_periodic(tmp_path: Path) -> None:
    rve = HybridRVE3D().initialize_box_rve(
        box_dims=(10.0, 10.0, 10.0),
        boundary_type=BoundaryType.PERIODIC,
    )
    rve.add_fibers(
        num_fibers=2,
        avg_diam=1.6,
        continuous=True,
        initial_midpoints=[(2.5, 2.5, 5.0), (7.5, 7.5, 5.0)],
        seed=5,
    )
    rve.add_particles(
        num_particles=2,
        equivalent_radius=1.0,
        roughness=0.14,
        angularity=0.25,
        initial_positions=[(7.5, 2.5, 5.0), (2.5, 7.5, 5.0)],
        seed=6,
    )

    pack_res = rve.solve(min_spacing_ratio=0.05, iterations_max=300)
    assert pack_res.converged
    assert rve.verify(min_gap=0.0).passed

    mesh_prefix = str(tmp_path / "hybrid_fp")
    mres = rve.create_mesh(
        mesh_name=mesh_prefix,
        mesh_size_factor=1.6,
        check_periodicity=True,
        surface_groups=True,
        interface_group=True,
        anchor_node_groups=True,
    )

    assert Path(mres.msh_path).is_file()
    assert Path(mres.vtk_path).is_file()

    pg_names_3d = {name for dim, name in mres.physical_groups if dim == 3}
    assert pg_names_3d == {"Matrix", "Fibers", "Particles"}
    assert mres.periodic_axes_enforced == (True, True, True)
    assert mres.num_fiber_elements > 0
    assert mres.num_particle_elements > 0
    assert mres.num_matrix_elements > 0

    # Independent reload & verification
    qrep = verify_hybrid_3d_volume_mesh(
        mres.msh_path, rve.domain, check_periodicity=True
    )
    assert qrep.passed, f"Hybrid mesh verification failed: {qrep}"
    assert qrep.unassigned_3d_elements == 0
    assert qrep.inverted_element_count == 0
    assert qrep.conformal_interface
    assert qrep.shared_interface_face_count > 0
    assert qrep.periodicity_passed
    assert abs(qrep.fiber_vf - pack_res.fiber_vf) < 0.015
    assert abs(qrep.particle_vf - pack_res.particle_vf) < 0.015


# ---------------------------------------------------------------------------
# 4. Full 3-Phase + Void Hybrid RVE (Fibers + Particles + Subtracted Voids)
# ---------------------------------------------------------------------------


def test_hybrid_rve_3d_fibers_particles_and_subtracted_voids(tmp_path: Path) -> None:
    """End-to-end test combining continuous fibers, rigid NURBS particles, and
    subtracted 3D NURBS voids in a periodic box domain.
    """
    rve = HybridRVE3D().initialize_box_rve(
        box_dims=(10.0, 10.0, 10.0),
        boundary_type=BoundaryType.PERIODIC,
    )
    rve.add_fibers(
        num_fibers=2,
        avg_diam=1.5,
        continuous=True,
        initial_midpoints=[(2.5, 2.5, 5.0), (7.5, 7.5, 5.0)],
        seed=15,
    )
    rve.add_particles(
        num_particles=2,
        equivalent_radius=0.95,
        roughness=0.14,
        angularity=0.25,
        initial_positions=[(7.5, 2.5, 3.0), (2.5, 7.5, 7.0)],
        seed=16,
    )
    pack_res = rve.solve(min_spacing_ratio=0.05, iterations_max=300)
    assert pack_res.converged
    assert rve.verify(min_gap=0.0).passed

    # Insert 2 voids targeting 5% void volume fraction
    target_void_vf = 0.05
    void_res = rve.insert_voids(
        num_voids=2,
        void_vf=target_void_vf,
        roughness=0.12,
        angularity=0.20,
        initial_positions=[(5.0, 5.0, 5.0), (7.5, 2.5, 7.8)],
        seed=17,
    )
    assert len(rve.voids) == 2
    assert abs(void_res.estimated_void_vf - target_void_vf) < 0.015

    mesh_prefix = str(tmp_path / "hybrid_fpv")
    mres = rve.create_mesh(
        mesh_name=mesh_prefix,
        mesh_size_factor=1.6,
        check_periodicity=True,
        void_surface_group=True,
        anchor_node_groups=True,
    )

    assert Path(mres.msh_path).is_file()
    pg_3d = {name for dim, name in mres.physical_groups if dim == 3}
    pg_2d = {name for dim, name in mres.physical_groups if dim == 2}
    assert pg_3d == {"Matrix", "Fibers", "Particles"}
    assert "VoidSurface" in pg_2d

    # Independent reload verification
    qrep = verify_hybrid_3d_volume_mesh(
        mres.msh_path,
        rve.domain,
        check_periodicity=True,
        has_voids=True,
    )
    assert qrep.passed, f"Hybrid porous mesh verification failed: {qrep}"
    assert qrep.unassigned_3d_elements == 0
    assert qrep.inverted_element_count == 0
    assert qrep.conformal_interface
    assert qrep.periodicity_passed
    assert qrep.void_surface_face_count > 0
    assert abs(qrep.void_volume_fraction - target_void_vf) <= 0.02


def test_hybrid_rve_3d_matrix_only_voids_avoid_inclusions(tmp_path: Path) -> None:
    """Verify avoid_inclusions=True places voids in matrix pockets avoiding fibers & particles."""
    rve = HybridRVE3D().initialize_box_rve(
        box_dims=(12.0, 12.0, 12.0),
        boundary_type=BoundaryType.PERIODIC,
    )
    rve.add_fibers(
        num_fibers=2,
        avg_diam=1.4,
        continuous=True,
        initial_midpoints=[(3.0, 3.0, 6.0), (9.0, 9.0, 6.0)],
        seed=51,
    )
    rve.add_particles(
        num_particles=2,
        equivalent_radius=0.9,
        roughness=0.12,
        angularity=0.20,
        initial_positions=[(9.0, 3.0, 3.5), (3.0, 9.0, 8.5)],
        seed=52,
    )
    assert rve.solve(min_spacing_ratio=0.05, iterations_max=300).converged

    saved_fiber_mids = [c.midpoint.copy() for c in rve.cylinders]
    saved_part_poses = [(p.position.copy(), p.quaternion.copy()) for p in rve.particles]

    vres = rve.insert_voids(
        num_voids=2,
        void_vf=0.03,
        avoid_inclusions=True,
        roughness=0.10,
        angularity=0.15,
        seed=53,
    )
    assert vres.converged
    assert len(rve.voids) == 2
    assert abs(vres.estimated_void_vf - 0.03) <= 0.015
    assert vres.max_void_penetration <= 1e-3
    assert vres.max_boundary_violation <= 1e-3

    # Existing fibers and particles must stay strictly frozen
    for c, mid0 in zip(rve.cylinders, saved_fiber_mids):
        assert np.array_equal(c.midpoint, mid0)
    for p, (pos0, quat0) in zip(rve.particles, saved_part_poses):
        assert np.array_equal(p.position, pos0)
        assert np.array_equal(p.quaternion, quat0)

    # Verify voids do not overlap fibers or particles
    v_check = verify_hybrid_packing_3d(
        rve.cylinders,
        list(rve.particles) + list(rve.voids),
        rve.domain,
        min_gap=0.0,
    )
    assert v_check.passed, f"Matrix-only voids overlapped inclusions: {v_check}"

    # Mesh with non-uniform interface/void refinement too
    mesh_prefix = str(tmp_path / "hybrid_matrix_voids")
    mres = HybridMesher3D(mesh_prefix).create_mesh(
        rve.cylinders,
        rve.particles,
        rve.domain,
        voids=rve.voids,
        uniform_mesh=False,
        inclusion_mesh_size=1.2,
        void_mesh_size=1.1,
        matrix_mesh_size=2.0,
        check_periodicity=True,
        void_surface_group=True,
    )
    qrep = verify_hybrid_3d_volume_mesh(
        mres.msh_path, rve.domain, check_periodicity=True, has_voids=True
    )
    assert qrep.passed, f"Non-uniform hybrid porous mesh verification failed: {qrep}"
    assert qrep.inverted_element_count == 0
    assert abs(qrep.void_volume_fraction - 0.03) <= 0.015


def test_hybrid_rve_3d_avoid_inclusions_reports_real_nonconvergence() -> None:
    """Verify avoid_inclusions=True reports real converged=False and positive overlap when infeasible."""
    rve = HybridRVE3D().initialize_box_rve(
        box_dims=(6.0, 6.0, 6.0),
        boundary_type=BoundaryType.FINITE,
    )
    rve.add_fibers(
        num_fibers=1,
        avg_diam=2.0,
        continuous=True,
        initial_midpoints=[(3.0, 3.0, 3.0)],
        seed=1,
    )
    rve.add_particles(
        num_particles=1,
        equivalent_radius=1.0,
        roughness=0.05,
        angularity=0.10,
        initial_positions=[(1.5, 1.5, 3.0)],
        seed=2,
    )
    # Request a huge void (vf=0.55) with iterations_max=1 so separation is impossible
    vres = rve.insert_voids(
        num_voids=1,
        void_vf=0.55,
        avoid_inclusions=True,
        roughness=0.05,
        angularity=0.05,
        iterations_max=1,
        wall_clearance=0.2,
        seed=3,
    )
    assert not vres.converged
    assert vres.max_void_penetration > 0.0 or vres.max_boundary_violation > 0.0
