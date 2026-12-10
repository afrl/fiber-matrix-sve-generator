import math
import numpy as np
import pytest

from fiber_matrix.models.boundary import BoundaryType
from fiber_matrix.models.boundary_3d import BoxDomain3D
from fiber_matrix.models.nurbs import ClosedNURBSShape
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
    SurfaceCollisionMesh,
    detect_particle_contact,
    generalized_winding_number,
    verify_nurbs_packing_independent,
)
from fiber_matrix.generation.nurbs_packing_3d import (
    NURBSPackingResult,
    RigidNURBSPackingRVE3D,
    RigidNURBSPackingSolver3D,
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

    def test_off_center_from_control_net_broadphase_and_packing(self):
        base_a = generate_nerds_nurbs_particle(ParticleShapeDescriptor(equivalent_radius=1.0, seed=17))
        base_b = generate_nerds_nurbs_particle(ParticleShapeDescriptor(equivalent_radius=1.0, seed=18))
        offset = np.array([2.0, 0.0, 0.0], dtype=np.float64)

        shape_a = ClosedNURBSShape.from_control_net(
            base_a.surface.control_points + offset,
            base_a.surface.weights.copy(),
            base_a.surface.knots_u.copy(),
            base_a.surface.knots_v.copy(),
            base_a.surface.degree_u,
            base_a.surface.degree_v,
        )
        shape_b = ClosedNURBSShape.from_control_net(
            base_b.surface.control_points + offset,
            base_b.surface.weights.copy(),
            base_b.surface.knots_u.copy(),
            base_b.surface.knots_v.copy(),
            base_b.surface.degree_u,
            base_b.surface.degree_v,
        )
        m_a = shape_a.compute_shape_metrics()
        m_b = shape_b.compute_shape_metrics()

        # World centroids sit at x=6.0 and x=7.2 (overlapping), while pos_a and pos_b
        # are separated by 5.2 > m_a.radius_max + m_b.radius_max (~2.8)
        p_a = RigidNURBSParticle3D(
            0, shape_a, np.array([4.0, 7.0, 7.0]), np.array([1.0, 0.0, 0.0, 0.0])
        )
        p_b = RigidNURBSParticle3D(
            1,
            shape_b,
            np.array([9.2, 7.0, 7.0]),
            quat_from_axis_angle(np.array([0.0, 0.0, 1.0]), math.pi),
        )
        assert float(np.linalg.norm(p_a.position - p_b.position)) > (
            m_a.radius_max + m_b.radius_max
        )

        mesh_a = SurfaceCollisionMesh(shape_a)
        mesh_b = SurfaceCollisionMesh(shape_b)
        manifold = detect_particle_contact(p_a, mesh_a, p_b, mesh_b, min_gap=0.08)
        assert manifold.has_contact is True

        domain = BoxDomain3D((16.0, 16.0, 16.0), BoundaryType.FINITE)
        solver = RigidNURBSPackingSolver3D(min_spacing_ratio=0.04, iterations_max=400)
        result = solver.solve([p_a, p_b], domain)
        assert result.converged is True

        report = verify_nurbs_packing_independent(
            result.particles,
            domain,
            min_gap=0.08,
            initial_signatures=[shape_a.rigidity_signature(), shape_b.rigidity_signature()],
        )
        assert report.passed is True
        assert report.rigidity_preserved is True

    def test_submicron_signed_distance_query_and_default_tol_wall_catch(self):
        # 1. Sub-micron R_eq = 1e-7 signed distance query 0.01*R above a polar triangle centroid
        r_sub = 1e-7
        shape_sub = generate_nerds_nurbs_particle(
            ParticleShapeDescriptor(equivalent_radius=r_sub, seed=41)
        )
        mesh_sub = SurfaceCollisionMesh(shape_sub)
        tri_centroids = (mesh_sub.tri_v0 + mesh_sub.tri_v1 + mesh_sub.tri_v2) / 3.0
        polar_idx = int(np.argmax(tri_centroids[:, 2]))
        d_expected = 0.01 * r_sub
        q_pt = tri_centroids[polar_idx] + d_expected * mesh_sub.tri_normals[polar_idx]

        active, sd, _, _ = mesh_sub.query_signed_distance(
            q_pt[np.newaxis, :], margin=0.2 * r_sub
        )
        assert bool(active[0]) is True
        assert float(sd[0]) > 0.0
        assert abs(float(sd[0]) - d_expected) / d_expected < 1e-2

        # 2. R_eq = 1e-6 particle protruding 1.5e-6 outside FINITE wall caught with default tol=None
        r_micro = 1e-6
        shape_micro = generate_nerds_nurbs_particle(
            ParticleShapeDescriptor(equivalent_radius=r_micro, seed=42)
        )
        dom_micro = BoxDomain3D((10e-6, 10e-6, 10e-6), BoundaryType.FINITE)
        min_local_x = float(shape_micro.tessellate(24, 36)[0][:, 0].min())
        # Place particle so its minimum world x sits at -1.5e-6
        pos_x = -1.5e-6 - min_local_x
        p_micro = RigidNURBSParticle3D(
            0,
            shape_micro,
            np.array([pos_x, 5e-6, 5e-6]),
            np.array([1.0, 0.0, 0.0, 0.0]),
        )
        rep = verify_nurbs_packing_independent([p_micro], dom_micro, min_gap=0.0, tol=None)
        assert rep.passed is False
        assert rep.max_boundary_violation >= 1.4e-6

    def test_tight_chordal_bound_and_dense_hard_wall_symmetric_packing(self):
        default_shape = generate_nerds_nurbs_particle(
            ParticleShapeDescriptor(equivalent_radius=1.0, roughness=0.22, seed=42)
        )
        assert default_shape.chordal_error_bound < 0.08 * 1.0

        rve = RigidNURBSPackingRVE3D()
        rve.initialize_box_rve(
            num_particles=8,
            vf=0.26,
            equivalent_radius=1.0,
            boundary_type=BoundaryType.SYMMETRIC,
            roughness=0.22,
            angularity=0.45,
            seed=33,
        )
        init_sigs = [p.shape.rigidity_signature() for p in rve.particles]
        result = rve.solve(min_spacing_ratio=0.04, iterations_max=600)
        assert result.converged is True

        report = verify_nurbs_packing_independent(
            result.particles,
            rve.domain,
            min_gap=0.08,
            initial_signatures=init_sigs,
        )
        assert report.passed is True
        assert len(report.intersecting_pairs) == 0
        assert report.penetrating_point_count == 0
        assert report.rigidity_preserved is True
