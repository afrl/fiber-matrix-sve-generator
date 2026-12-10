import math
import numpy as np
import pytest

from fiber_matrix.models.boundary import BoundaryType
from fiber_matrix.models.boundary_3d import BoxDomain3D
from fiber_matrix.models.nurbs_generator import (
    ParticleShapeDescriptor,
    generate_nerds_nurbs_particle,
)
from fiber_matrix.models.rigid_particle_3d import (
    RigidNURBSParticle3D,
    quat_from_axis_angle,
)
from fiber_matrix.generation.nurbs_collision import (
    NURBSVerificationReport,
    generalized_winding_number,
    verify_nurbs_packing_independent,
)
from fiber_matrix.generation.nurbs_packing_3d import (
    NURBSPackingResult,
    RigidNURBSPackingRVE3D,
)


class TestNURBSCollisionAndIndependentVerifier:
    def test_generalized_winding_number_inside_vs_outside_irregular_kernel(self):
        shape = generate_nerds_nurbs_particle(
            ParticleShapeDescriptor(equivalent_radius=1.0, roughness=0.25, seed=31)
        )
        verts, tris, _ = shape.tessellate(num_u=20, num_v=28)
        m = shape.compute_shape_metrics()

        # Points strictly inside (origin and small displacements < 0.5 * r_min)
        inside_pts = np.array(
            [
                [0.0, 0.0, 0.0],
                [0.3 * m.radius_min, 0.0, 0.0],
                [0.0, -0.3 * m.radius_min, 0.2 * m.radius_min],
            ],
            dtype=np.float64,
        )
        # Points strictly outside (> 1.5 * r_max)
        r_out = 1.6 * m.radius_max
        outside_pts = np.array(
            [
                [r_out, 0.0, 0.0],
                [-r_out, r_out, 0.0],
                [0.0, 0.0, -r_out],
            ],
            dtype=np.float64,
        )
        w_in = generalized_winding_number(inside_pts, verts, tris)
        w_out = generalized_winding_number(outside_pts, verts, tris)
        assert np.all(w_in > 0.95)
        assert np.all(np.abs(w_out) < 0.05)

    def test_independent_verifier_positive_and_negative_cases(self):
        s_a = generate_nerds_nurbs_particle(ParticleShapeDescriptor(equivalent_radius=1.0, seed=1))
        s_b = generate_nerds_nurbs_particle(ParticleShapeDescriptor(equivalent_radius=1.0, seed=2))
        q_id = np.array([1.0, 0.0, 0.0, 0.0])

        # 1. Well-separated valid pair -> PASS
        dom_fin = BoxDomain3D((14.0, 14.0, 14.0), BoundaryType.FINITE)
        p_a = RigidNURBSParticle3D(0, s_a, np.array([4.0, 7.0, 7.0]), q_id)
        p_b = RigidNURBSParticle3D(1, s_b, np.array([10.0, 7.0, 7.0]), q_id)
        rep_ok = verify_nurbs_packing_independent(
            [p_a, p_b],
            dom_fin,
            min_gap=0.08,
            initial_signatures=[s_a.rigidity_signature(), s_b.rigidity_signature()],
            tol=1e-3,
        )
        assert isinstance(rep_ok, NURBSVerificationReport)
        assert rep_ok.passed is True
        assert len(rep_ok.intersecting_pairs) == 0
        assert rep_ok.penetrating_point_count == 0
        assert rep_ok.min_clearance > 1.0
        assert rep_ok.max_boundary_violation <= 1e-4
        assert rep_ok.rigidity_preserved is True

        # 2. Direct surface-crossing overlap -> FAIL
        p_ov = RigidNURBSParticle3D(1, s_b, np.array([4.8, 7.0, 7.0]), q_id)
        rep_ov = verify_nurbs_packing_independent([p_a, p_ov], dom_fin, min_gap=0.08)
        assert rep_ov.passed is False
        assert len(rep_ov.intersecting_pairs) > 0 or rep_ov.penetrating_point_count > 0

        # 3. Concentric containment (tiny particle strictly inside larger particle, 0 tri intersections) -> FAIL
        s_big = generate_nerds_nurbs_particle(ParticleShapeDescriptor(equivalent_radius=2.0, seed=3))
        s_small = generate_nerds_nurbs_particle(ParticleShapeDescriptor(equivalent_radius=0.25, seed=4))
        p_big = RigidNURBSParticle3D(0, s_big, np.array([7.0, 7.0, 7.0]), q_id)
        p_small = RigidNURBSParticle3D(1, s_small, np.array([7.0, 7.0, 7.0]), q_id)
        rep_cont = verify_nurbs_packing_independent([p_big, p_small], dom_fin, min_gap=0.0)
        assert rep_cont.passed is False
        assert rep_cont.penetrating_point_count > 0

        # 4. Periodic cross-boundary overlap -> FAIL
        dom_per = BoxDomain3D((10.0, 10.0, 10.0), BoundaryType.PERIODIC)
        pp_0 = RigidNURBSParticle3D(0, s_a, np.array([0.4, 5.0, 5.0]), q_id)
        pp_1 = RigidNURBSParticle3D(1, s_b, np.array([9.6, 5.0, 5.0]), q_id)
        rep_per = verify_nurbs_packing_independent([pp_0, pp_1], dom_per, min_gap=0.08)
        assert rep_per.passed is False

        # 5. Self-periodic overlap -> FAIL
        dom_tight = BoxDomain3D((2.2, 10.0, 10.0), BoundaryType.PERIODIC)
        p_self_per = RigidNURBSParticle3D(0, s_big, np.array([1.1, 5.0, 5.0]), q_id)
        rep_self_per = verify_nurbs_packing_independent([p_self_per], dom_tight, min_gap=0.05)
        assert rep_self_per.passed is False

        # 6. FINITE wall penetration -> FAIL
        p_wall = RigidNURBSParticle3D(0, s_a, np.array([0.3, 7.0, 7.0]), q_id)
        rep_wall = verify_nurbs_packing_independent([p_wall], dom_fin, min_gap=0.05)
        assert rep_wall.passed is False
        assert rep_wall.max_boundary_violation > 0.1

        # 7. SYMMETRIC self-mirror overlap -> FAIL
        dom_sym = BoxDomain3D((10.0, 10.0, 10.0), BoundaryType.SYMMETRIC)
        p_sym = RigidNURBSParticle3D(0, s_a, np.array([0.3, 5.0, 5.0]), q_id)
        rep_sym = verify_nurbs_packing_independent([p_sym], dom_sym, min_gap=0.05)
        assert rep_sym.passed is False


class TestRigidNURBSPacking3D:
    @pytest.mark.parametrize(
        "btypes,num_particles,vf,seed",
        [
            (BoundaryType.PERIODIC, 6, 0.18, 101),
            (BoundaryType.FINITE, 5, 0.12, 202),
            (BoundaryType.SYMMETRIC, 5, 0.12, 303),
            ((BoundaryType.PERIODIC, BoundaryType.PERIODIC, BoundaryType.FINITE), 5, 0.14, 404),
            ((BoundaryType.PERIODIC, BoundaryType.PERIODIC, BoundaryType.SYMMETRIC), 5, 0.14, 505),
        ],
    )
    def test_multi_particle_packing_across_3d_boundary_types(
        self, btypes, num_particles, vf, seed
    ):
        rve = RigidNURBSPackingRVE3D()
        rve.initialize_box_rve(
            num_particles=num_particles,
            vf=vf,
            equivalent_radius=1.0,
            boundary_type=btypes,
            roughness=0.22,
            angularity=0.45,
            seed=seed,
        )
        init_sigs = [p.shape.rigidity_signature() for p in rve.particles]
        # Distinct particles have distinct irregular shapes
        assert len(set(init_sigs)) == num_particles

        min_spacing_ratio = 0.04
        min_gap = 2.0 * 1.0 * min_spacing_ratio
        result = rve.solve(min_spacing_ratio=min_spacing_ratio, iterations_max=500)

        assert isinstance(result, NURBSPackingResult)
        assert result.converged is True
        assert math.isclose(result.volume_fraction, vf, rel_tol=1e-4)

        # Independent finer-grid geometric/surface collision & rigidity verification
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

    def test_strict_rigidity_with_nonzero_translation_and_rotation(self):
        # Place 3 distinct irregular particles with deliberate oblique overlap to guarantee
        # both translation and rotational torque during packing
        shapes = [
            generate_nerds_nurbs_particle(
                ParticleShapeDescriptor(
                    equivalent_radius=1.0,
                    aspect_ratios=(1.40, 1.0, 0.68),
                    roughness=0.24,
                    angularity=0.50,
                    seed=70 + i,
                )
            )
            for i in range(3)
        ]
        init_sigs = [s.rigidity_signature() for s in shapes]
        init_ctrl_copies = [s.surface.control_points.copy() for s in shapes]
        local_landmarks = [s.tessellate(10, 14)[0][::4] for s in shapes]

        init_positions = [
            np.array([5.0, 5.0, 5.0]),
            np.array([6.0, 5.35, 5.2]),
            np.array([5.4, 6.0, 4.75]),
        ]
        init_quats = [
            np.array([1.0, 0.0, 0.0, 0.0]),
            quat_from_axis_angle(np.array([1.0, 1.0, 0.0]), 0.4),
            quat_from_axis_angle(np.array([0.0, 1.0, 1.0]), 0.7),
        ]

        rve = RigidNURBSPackingRVE3D()
        rve.initialize_box_rve(
            num_particles=3,
            box_dims=(12.0, 12.0, 12.0),
            boundary_type=BoundaryType.FINITE,
            shapes=shapes,
            initial_positions=init_positions,
            initial_quaternions=init_quats,
            seed=99,
        )
        result = rve.solve(min_spacing_ratio=0.04, iterations_max=400)
        assert result.converged is True
        assert result.total_translation > 0.1
        assert result.total_rotation_rad > 1e-3

        # Verify strict rigidity: SHA-256 signatures, control points, SO(3) matrices,
        # and all pairwise landmark Euclidean distances unchanged to < 1e-11
        for i, p in enumerate(result.particles):
            assert p.shape.rigidity_signature() == init_sigs[i]
            np.testing.assert_array_equal(p.shape.surface.control_points, init_ctrl_copies[i])
            R = p.rotation_matrix()
            np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-12)
            assert math.isclose(float(np.linalg.det(R)), 1.0, abs_tol=1e-12)

            lm_local = local_landmarks[i]
            lm_world = p.transform_points(lm_local)
            d_local = np.linalg.norm(lm_local[:, None, :] - lm_local[None, :, :], axis=-1)
            d_world = np.linalg.norm(lm_world[:, None, :] - lm_world[None, :, :], axis=-1)
            np.testing.assert_allclose(d_world, d_local, atol=1e-11)

        report = verify_nurbs_packing_independent(
            result.particles,
            rve.domain,
            min_gap=0.08,
            initial_signatures=init_sigs,
            tol=1e-3,
        )
        assert report.passed is True
        assert report.rigidity_preserved is True

    def test_micron_scale_invariance_without_rotational_blowup(self):
        R_micro = 1e-5
        rve = RigidNURBSPackingRVE3D()
        rve.initialize_box_rve(
            num_particles=5,
            vf=0.16,
            equivalent_radius=R_micro,
            boundary_type=BoundaryType.PERIODIC,
            roughness=0.22,
            angularity=0.45,
            seed=808,
        )
        init_sigs = [p.shape.rigidity_signature() for p in rve.particles]
        min_spacing_ratio = 0.04
        min_gap = 2.0 * R_micro * min_spacing_ratio
        result = rve.solve(min_spacing_ratio=min_spacing_ratio, iterations_max=500)

        assert result.converged is True
        assert math.isfinite(result.total_rotation_rad)
        assert result.total_rotation_rad < 50.0  # proves scale-invariant angular update

        report = verify_nurbs_packing_independent(
            result.particles,
            rve.domain,
            min_gap=min_gap,
            initial_signatures=init_sigs,
            tol=1e-3 * R_micro,
        )
        assert report.passed is True
        assert report.rigidity_preserved is True

    def test_seed_reproducibility(self):
        def _run():
            rve = RigidNURBSPackingRVE3D()
            rve.initialize_box_rve(
                num_particles=5,
                vf=0.16,
                equivalent_radius=1.0,
                boundary_type=BoundaryType.PERIODIC,
                seed=909,
            )
            return rve.solve(min_spacing_ratio=0.04, iterations_max=400)

        r1 = _run()
        r2 = _run()
        assert r1.converged is True and r2.converged is True
        assert r1.iterations == r2.iterations
        for p1, p2 in zip(r1.particles, r2.particles):
            assert p1.shape.rigidity_signature() == p2.shape.rigidity_signature()
            np.testing.assert_allclose(p1.position, p2.position, atol=1e-12)
            np.testing.assert_allclose(p1.quaternion, p2.quaternion, atol=1e-12)
