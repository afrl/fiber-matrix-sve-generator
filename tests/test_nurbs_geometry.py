import math
import numpy as np
import pytest

from fiber_matrix.models.nurbs import (
    ClosedNURBSShape,
    NURBSSurface,
    bspline_basis,
    bspline_basis_ders,
    find_knot_span,
    make_clamped_uniform_knots,
    make_periodic_uniform_knots,
)
from fiber_matrix.models.nurbs_generator import (
    ParticleShapeDescriptor,
    generate_nerds_nurbs_particle,
)
from fiber_matrix.models.rigid_particle_3d import (
    RigidNURBSParticle3D,
    quat_from_axis_angle,
    quat_multiply,
    quat_normalize,
    quat_to_rotation_matrix,
    random_unit_quaternion,
)


class TestBSplinePrimitives:
    def test_clamped_knots_find_span_and_basis_properties(self):
        # Degree 2, 4 control points -> knots = [0, 0, 0, 0.5, 1, 1, 1]
        knots = make_clamped_uniform_knots(num_ctrl=4, degree=2)
        np.testing.assert_allclose(knots, [0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0], atol=1e-14)
        n = 3  # num_ctrl - 1

        # Exact endpoint span handling
        assert find_knot_span(n, 2, 0.0, knots) == 2
        assert find_knot_span(n, 2, -0.1, knots) == 2
        assert find_knot_span(n, 2, 0.25, knots) == 2
        assert find_knot_span(n, 2, 0.5, knots) == 3
        assert find_knot_span(n, 2, 1.0, knots) == 3
        assert find_knot_span(n, 2, 1.1, knots) == 3

        # Exact analytical quadratic B-spline values at u = 0.25: [0.25, 0.625, 0.125]
        basis = bspline_basis(2, 0.25, 2, knots)
        assert basis.shape == (3,)
        np.testing.assert_allclose(basis, [0.25, 0.625, 0.125], atol=1e-13)

        # Partition of unity and non-negativity across degrees 1, 2, 3
        for degree, num_ctrl in [(1, 5), (2, 6), (3, 8)]:
            kv = make_clamped_uniform_knots(num_ctrl, degree)
            n_idx = num_ctrl - 1
            for u in np.linspace(0.0, 1.0, 21):
                span = find_knot_span(n_idx, degree, float(u), kv)
                assert degree <= span <= n_idx
                N = bspline_basis(span, float(u), degree, kv)
                assert N.shape == (degree + 1,)
                assert np.all(N >= -1e-15)
                assert math.isclose(float(np.sum(N)), 1.0, rel_tol=1e-13, abs_tol=1e-13)

    def test_periodic_knots_find_span_and_cubic_endpoint_values(self):
        num_unique = 6
        degree = 3
        knots = make_periodic_uniform_knots(num_unique, degree)
        assert len(knots) == num_unique + 2 * degree + 1
        assert math.isclose(float(knots[degree]), 0.0, abs_tol=1e-14)
        assert math.isclose(float(knots[num_unique + degree]), 1.0, abs_tol=1e-14)
        # Uniform knot spacing
        np.testing.assert_allclose(
            np.diff(knots), np.full(len(knots) - 1, 1.0 / num_unique), atol=1e-14
        )

        # Wrapped control count is num_unique + degree -> n = num_unique + degree - 1
        n = num_unique + degree - 1
        span_0 = find_knot_span(n, degree, 0.0, knots)
        span_1 = find_knot_span(n, degree, 1.0, knots)
        assert span_0 == degree
        assert span_1 == n

        # Exact uniform cubic B-spline basis at periodic boundaries u=0 and u=1
        N0 = bspline_basis(span_0, 0.0, degree, knots)
        N1 = bspline_basis(span_1, 1.0, degree, knots)
        np.testing.assert_allclose(N0, [1.0 / 6.0, 4.0 / 6.0, 1.0 / 6.0, 0.0], atol=1e-13)
        np.testing.assert_allclose(N1, [0.0, 1.0 / 6.0, 4.0 / 6.0, 1.0 / 6.0], atol=1e-13)

        for u in np.linspace(0.0, 1.0, 25):
            span = find_knot_span(n, degree, float(u), knots)
            N = bspline_basis(span, float(u), degree, knots)
            assert np.all(N >= -1e-15)
            assert math.isclose(float(np.sum(N)), 1.0, rel_tol=1e-13, abs_tol=1e-13)

    def test_bspline_basis_ders_matches_finite_differences(self):
        h = 1e-6
        cases = [
            (make_clamped_uniform_knots(7, 3), 6, 3, [0.13, 0.37, 0.62, 0.89]),
            (make_clamped_uniform_knots(5, 2), 4, 2, [0.18, 0.41, 0.77]),
            (make_periodic_uniform_knots(8, 3), 10, 3, [0.07, 0.31, 0.58, 0.93]),
        ]
        for knots, n, degree, test_us in cases:
            for u in test_us:
                span = find_knot_span(n, degree, u, knots)
                ders = bspline_basis_ders(span, u, degree, knots, n_ders=2)
                assert ders.shape == (3, degree + 1)
                np.testing.assert_allclose(
                    ders[0], bspline_basis(span, u, degree, knots), atol=1e-14
                )
                # Derivative of partition of unity vanishes
                assert abs(float(np.sum(ders[1]))) < 1e-12
                assert abs(float(np.sum(ders[2]))) < 1e-11

                # Central finite difference check (all within same knot span)
                N_p = bspline_basis(span, u + h, degree, knots)
                N_m = bspline_basis(span, u - h, degree, knots)
                N_0 = ders[0]
                fd1 = (N_p - N_m) / (2.0 * h)
                fd2 = (N_p - 2.0 * N_0 + N_m) / (h * h)
                np.testing.assert_allclose(ders[1], fd1, rtol=1e-7, atol=1e-8)
                np.testing.assert_allclose(ders[2], fd2, rtol=1e-4, atol=1e-5)


class TestNURBSSurface:
    def test_exact_rational_quarter_cylinder_and_derivatives_and_immutability(self):
        # Exact rational quadratic circular arc in (x, y) extruded along z in [0, 2]
        w_mid = math.sqrt(2.0) / 2.0
        ctrl = np.array(
            [
                [[1.0, 0.0, 0.0], [1.0, 0.0, 2.0]],
                [[1.0, 1.0, 0.0], [1.0, 1.0, 2.0]],
                [[0.0, 1.0, 0.0], [0.0, 1.0, 2.0]],
            ],
            dtype=np.float64,
        )
        weights = np.array(
            [
                [1.0, 1.0],
                [w_mid, w_mid],
                [1.0, 1.0],
            ],
            dtype=np.float64,
        )
        knots_u = make_clamped_uniform_knots(3, 2)
        knots_v = make_clamped_uniform_knots(2, 1)

        surf = NURBSSurface(ctrl, weights, knots_u, knots_v, degree_u=2, degree_v=1)

        # Strict immutability: read-only arrays raise ValueError on mutation
        assert surf.control_points.flags.writeable is False
        assert surf.weights.flags.writeable is False
        assert surf.knots_u.flags.writeable is False
        assert surf.knots_v.flags.writeable is False
        with pytest.raises(ValueError):
            surf.control_points[0, 0, 0] = 99.0
        with pytest.raises(ValueError):
            surf.weights[0, 0] = 5.0

        # Exact unit circle cross-section for every (u, v) proves rational weighting is exact
        u_vals = np.linspace(0.0, 1.0, 17)
        v_vals = np.linspace(0.0, 1.0, 9)
        grid = surf.evaluate(u_vals, v_vals)
        assert grid.shape == (17, 9, 3)
        radii = np.sqrt(grid[:, :, 0] ** 2 + grid[:, :, 1] ** 2)
        np.testing.assert_allclose(radii, np.ones_like(radii), atol=1e-13)
        np.testing.assert_allclose(grid[:, :, 2], np.broadcast_to(2.0 * v_vals, (17, 9)), atol=1e-13)

        # Rational quotient-rule analytical derivatives match finite differences
        h = 1e-6
        for u, v in [(0.2, 0.3), (0.5, 0.5), (0.83, 0.71)]:
            S, S_u, S_v = surf.evaluate_point_and_derivatives(u, v)
            S_up = surf.evaluate(np.array([u + h]), np.array([v]))[0, 0]
            S_um = surf.evaluate(np.array([u - h]), np.array([v]))[0, 0]
            S_vp = surf.evaluate(np.array([u]), np.array([v + h]))[0, 0]
            S_vm = surf.evaluate(np.array([u]), np.array([v - h]))[0, 0]
            fd_u = (S_up - S_um) / (2.0 * h)
            fd_v = (S_vp - S_vm) / (2.0 * h)
            np.testing.assert_allclose(S, surf.evaluate(np.array([u]), np.array([v]))[0, 0], atol=1e-14)
            np.testing.assert_allclose(S_u, fd_u, rtol=1e-7, atol=1e-8)
            np.testing.assert_allclose(S_v, fd_v, rtol=1e-7, atol=1e-8)


class TestClosedNURBSShapeAndGenerator:
    def test_default_nerds_particle_watertight_irregular_and_calibrated(self):
        desc = ParticleShapeDescriptor(equivalent_radius=1.0, seed=42)
        shape = generate_nerds_nurbs_particle(desc)
        assert isinstance(shape, ClosedNURBSShape)

        wt = shape.check_watertightness(num_u=24, num_v=36)
        assert wt.is_watertight is True
        assert wt.pole_north_error <= 1e-11
        assert wt.pole_south_error <= 1e-11
        assert wt.seam_position_error <= 1e-11
        assert wt.seam_tangent_error <= 1e-9
        assert wt.euler_characteristic == 2
        assert wt.boundary_edge_count == 0
        assert wt.non_manifold_edge_count == 0
        assert wt.volume > 0.0

        # Tessellation produces valid closed manifold mesh with smooth unit normals (no NaNs at poles)
        verts, tris, vnormals = shape.tessellate(num_u=20, num_v=28)
        assert verts.ndim == 2 and verts.shape[1] == 3
        assert tris.ndim == 2 and tris.shape[1] == 3
        assert vnormals.shape == verts.shape
        assert not np.any(np.isnan(vnormals))
        np.testing.assert_allclose(np.linalg.norm(vnormals, axis=1), np.ones(len(verts)), atol=1e-10)

        # Irregularity & calibration checks
        metrics = shape.compute_shape_metrics()
        expected_vol = (4.0 / 3.0) * math.pi * (1.0**3)
        assert math.isclose(metrics.volume, expected_vol, rel_tol=2e-3)
        assert math.isclose(metrics.equivalent_radius, 1.0, rel_tol=1e-3)
        assert float(np.linalg.norm(metrics.centroid)) <= 1e-3
        assert metrics.sphericity < 0.96
        assert metrics.radius_max / metrics.radius_min > 1.25
        assert metrics.radial_cv > 0.06
        assert metrics.weight_ratio_max_min > 1.05
        assert shape.control_bounding_radius >= metrics.radius_max - 1e-10
        assert shape.chordal_error_bound >= 0.0

        # Evaluate grid with normals produces valid unit normals including poles
        g_pts, g_nrm = shape.surface.evaluate_grid_with_normals(16, 24)
        assert g_pts.shape == (16, 24, 3)
        assert g_nrm.shape == (16, 24, 3)
        assert not np.any(np.isnan(g_nrm))
        np.testing.assert_allclose(np.linalg.norm(g_nrm, axis=-1), np.ones((16, 24)), atol=1e-10)

    def test_from_control_net_hook_validation_and_rigidity_signature(self):
        shape = generate_nerds_nurbs_particle(ParticleShapeDescriptor(seed=7))
        surf = shape.surface

        # Valid reconstruction via surrogate hook matches identically
        rebuilt = ClosedNURBSShape.from_control_net(
            surf.control_points.copy(),
            surf.weights.copy(),
            surf.knots_u.copy(),
            surf.knots_v.copy(),
            surf.degree_u,
            surf.degree_v,
        )
        assert rebuilt.rigidity_signature() == shape.rigidity_signature()
        assert len(shape.rigidity_signature()) == 64  # SHA-256 hex digest

        # Sensitivity: perturbing a single interior control point changes SHA-256 signature
        ctrl_mod = surf.control_points.copy()
        ctrl_mod[ctrl_mod.shape[0] // 2, 3] += np.array([0.02, 0.0, 0.0])
        # Keep periodic seam intact if index 3 wraps (for degree 3, indices 0..2 wrap to -3..-1)
        shape_mod = ClosedNURBSShape.from_control_net(
            ctrl_mod,
            surf.weights.copy(),
            surf.knots_u.copy(),
            surf.knots_v.copy(),
            surf.degree_u,
            surf.degree_v,
        )
        assert shape_mod.rigidity_signature() != shape.rigidity_signature()

        # Broken north pole closure -> ValueError
        ctrl_bad_pole = surf.control_points.copy()
        ctrl_bad_pole[0, 0, 0] += 0.25
        with pytest.raises(ValueError):
            ClosedNURBSShape.from_control_net(
                ctrl_bad_pole,
                surf.weights.copy(),
                surf.knots_u.copy(),
                surf.knots_v.copy(),
                surf.degree_u,
                surf.degree_v,
            )

        # Broken azimuthal seam -> ValueError
        ctrl_bad_seam = surf.control_points.copy()
        ctrl_bad_seam[ctrl_bad_seam.shape[0] // 2, -1, 0] += 0.25
        with pytest.raises(ValueError):
            ClosedNURBSShape.from_control_net(
                ctrl_bad_seam,
                surf.weights.copy(),
                surf.knots_u.copy(),
                surf.knots_v.copy(),
                surf.degree_u,
                surf.degree_v,
            )

        # Non-positive weight -> ValueError
        w_bad = surf.weights.copy()
        w_bad[2, 2] = 0.0
        with pytest.raises(ValueError):
            ClosedNURBSShape.from_control_net(
                surf.control_points.copy(),
                w_bad,
                surf.knots_u.copy(),
                surf.knots_v.copy(),
                surf.degree_u,
                surf.degree_v,
            )

    def test_generator_determinism_diversity_scale_invariance_and_validation(self):
        # Identical seeds match; distinct seeds produce genuinely distinct shapes
        s1 = generate_nerds_nurbs_particle(ParticleShapeDescriptor(seed=100))
        s2 = generate_nerds_nurbs_particle(ParticleShapeDescriptor(seed=100))
        s3 = generate_nerds_nurbs_particle(ParticleShapeDescriptor(seed=101))
        assert s1.rigidity_signature() == s2.rigidity_signature()
        assert s1.rigidity_signature() != s3.rigidity_signature()

        # Custom lobe_amplitudes spectrum (scan-statistics surrogate interface)
        s_custom = generate_nerds_nurbs_particle(
            ParticleShapeDescriptor(
                equivalent_radius=1.0,
                lobe_modes=4,
                lobe_amplitudes=(0.14, 0.09, 0.05),
                roughness=0.20,
                seed=55,
            )
        )
        assert s_custom.check_watertightness().is_watertight is True

        # Scale invariance across micron (1e-6) and macro (10.0) radii
        for R in (1e-6, 10.0):
            s_scaled = generate_nerds_nurbs_particle(
                ParticleShapeDescriptor(equivalent_radius=R, seed=42)
            )
            wt = s_scaled.check_watertightness()
            assert wt.is_watertight is True
            assert wt.pole_north_error <= 1e-11 * R
            assert wt.seam_position_error <= 1e-11 * R
            m = s_scaled.compute_shape_metrics()
            assert math.isclose(m.equivalent_radius, R, rel_tol=2e-3)
            assert math.isclose(m.volume, (4.0 / 3.0) * math.pi * R**3, rel_tol=5e-3)

        # Invalid descriptor parameters -> ValueError
        for bad_kwargs in [
            {"equivalent_radius": 0.0},
            {"equivalent_radius": -1.0},
            {"aspect_ratios": (1.0, -0.5, 0.8)},
            {"roughness": -0.1},
            {"roughness": 0.6},
            {"angularity": -0.1},
            {"angularity": 0.95},
            {"num_u": 4, "degree_u": 3},
            {"num_v": 4, "degree_v": 3},
        ]:
            with pytest.raises(ValueError):
                generate_nerds_nurbs_particle(ParticleShapeDescriptor(**bad_kwargs))


class TestRigidNURBSParticle3DAndQuaternions:
    def test_quaternion_so3_invariants_and_strict_rigidity(self):
        rng = np.random.default_rng(123)
        q1 = random_unit_quaternion(rng)
        q2 = random_unit_quaternion(rng)
        assert math.isclose(float(np.linalg.norm(q1)), 1.0, abs_tol=1e-13)

        q12 = quat_multiply(q1, q2)
        R1 = quat_to_rotation_matrix(q1)
        R2 = quat_to_rotation_matrix(q2)
        R12 = quat_to_rotation_matrix(q12)
        np.testing.assert_allclose(R1.T @ R1, np.eye(3), atol=1e-12)
        assert math.isclose(float(np.linalg.det(R1)), 1.0, abs_tol=1e-12)
        np.testing.assert_allclose(R12, R1 @ R2, atol=1e-12)

        q_aa = quat_from_axis_angle(np.array([0.0, 0.0, 1.0]), math.pi / 2.0)
        R_z90 = quat_to_rotation_matrix(q_aa)
        np.testing.assert_allclose(R_z90 @ np.array([1.0, 0.0, 0.0]), [0.0, 1.0, 0.0], atol=1e-12)

        q_unnorm = quat_normalize(np.array([2.0, -4.0, 4.0, 0.0]))
        assert math.isclose(float(np.linalg.norm(q_unnorm)), 1.0, abs_tol=1e-13)

        # Rigid particle preserves all pairwise Euclidean surface distances under arbitrary motion
        shape = generate_nerds_nurbs_particle(ParticleShapeDescriptor(seed=9))
        sig_before = shape.rigidity_signature()
        particle = RigidNURBSParticle3D(
            index=0,
            shape=shape,
            position=np.array([1.0, -2.0, 3.0]),
            quaternion=q1,
        )
        local_verts = shape.tessellate(12, 18)[0]
        world_before = particle.transform_points(local_verts)
        np.testing.assert_allclose(
            particle.inverse_transform_points(world_before), local_verts, atol=1e-12
        )

        # Apply sequence of translations and SO(3) rotational steps
        for _ in range(10):
            particle.translate(rng.uniform(-2.0, 2.0, size=3))
            particle.rotate_by_angular_step(rng.uniform(-0.5, 0.5, size=3))

        assert math.isclose(float(np.linalg.norm(particle.quaternion)), 1.0, abs_tol=1e-12)
        R_final = particle.rotation_matrix()
        np.testing.assert_allclose(R_final.T @ R_final, np.eye(3), atol=1e-12)
        assert math.isclose(float(np.linalg.det(R_final)), 1.0, abs_tol=1e-12)
        assert particle.shape.rigidity_signature() == sig_before

        world_after = particle.transform_points(local_verts)
        # Pairwise distances between 25 landmark vertices are strictly invariant
        idx = np.linspace(0, len(local_verts) - 1, 25, dtype=int)
        d_local = np.linalg.norm(
            local_verts[idx, None, :] - local_verts[None, idx, :], axis=-1
        )
        d_world = np.linalg.norm(
            world_after[idx, None, :] - world_after[None, idx, :], axis=-1
        )
        np.testing.assert_allclose(d_world, d_local, atol=1e-12)

        # Conservative world AABB encloses all world surface vertices
        aabb_min, aabb_max = particle.get_world_aabb()
        w_verts = particle.get_world_surface_vertices()
        assert np.all(aabb_min <= w_verts.min(axis=0) + 1e-10)
        assert np.all(aabb_max >= w_verts.max(axis=0) - 1e-10)

        # Effective inertia scalar = (2/5) * V * R_eq^2
        m = shape.compute_shape_metrics()
        assert math.isclose(
            particle.effective_inertia_scalar(),
            0.4 * m.volume * m.equivalent_radius**2,
            rel_tol=1e-6,
        )
