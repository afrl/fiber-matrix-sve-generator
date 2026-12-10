import math
import numpy as np
import pytest

from fiber_matrix.models.beam import BeamEndCondition
from fiber_matrix.models.boundary import BoundaryType
from fiber_matrix.models.boundary_3d import BoxDomain3D
from fiber_matrix.models.cylinder_3d import DeformableCylinder3D
from fiber_matrix.generation.cylinder_packing_3d import (
    CylinderPackingResult,
    DeformableCylinderPackingSolver3D,
    DeformableCylinderRVE3D,
    closest_points_between_segments,
    verify_cylinder_packing,
)


class TestClosestPointsBetweenSegments:
    def test_skew_and_crossing_segments(self):
        # Skew perpendicular segments separated by z = 3.0
        dist, u, v, cp_p, cp_q = closest_points_between_segments(
            np.array([0.0, 0.0, 0.0]),
            np.array([2.0, 0.0, 0.0]),
            np.array([1.0, -1.0, 3.0]),
            np.array([1.0, 1.0, 3.0]),
        )
        assert math.isclose(dist, 3.0, rel_tol=1e-12)
        assert math.isclose(u, 0.5, abs_tol=1e-12)
        assert math.isclose(v, 0.5, abs_tol=1e-12)
        np.testing.assert_allclose(cp_p, np.array([1.0, 0.0, 0.0]), atol=1e-12)
        np.testing.assert_allclose(cp_q, np.array([1.0, 0.0, 3.0]), atol=1e-12)

        # Intersecting X-crossing segments
        dist, u, v, cp_p, cp_q = closest_points_between_segments(
            np.array([0.0, 0.0, 0.0]),
            np.array([2.0, 2.0, 0.0]),
            np.array([0.0, 2.0, 0.0]),
            np.array([2.0, 0.0, 0.0]),
        )
        assert dist < 1e-12
        assert math.isclose(u, 0.5, abs_tol=1e-12)
        assert math.isclose(v, 0.5, abs_tol=1e-12)
        np.testing.assert_allclose(cp_p, np.array([1.0, 1.0, 0.0]), atol=1e-12)
        np.testing.assert_allclose(cp_q, np.array([1.0, 1.0, 0.0]), atol=1e-12)

    def test_parallel_collinear_clamped_and_degenerate_segments(self):
        # Parallel overlapping
        dist, u, v, cp_p, cp_q = closest_points_between_segments(
            np.array([0.0, 0.0, 0.0]),
            np.array([2.0, 0.0, 0.0]),
            np.array([0.0, 1.5, 0.0]),
            np.array([2.0, 1.5, 0.0]),
        )
        assert math.isclose(dist, 1.5, rel_tol=1e-12)
        assert 0.0 <= u <= 1.0 and 0.0 <= v <= 1.0
        assert math.isclose(float(np.linalg.norm(cp_p - cp_q)), dist, rel_tol=1e-12)

        # Parallel disjoint along axis
        dist, u, v, cp_p, cp_q = closest_points_between_segments(
            np.array([0.0, 0.0, 0.0]),
            np.array([1.0, 0.0, 0.0]),
            np.array([3.0, 1.0, 0.0]),
            np.array([5.0, 1.0, 0.0]),
        )
        assert math.isclose(dist, math.sqrt(5.0), rel_tol=1e-12)
        assert math.isclose(u, 1.0, abs_tol=1e-12)
        assert math.isclose(v, 0.0, abs_tol=1e-12)

        # Collinear disjoint
        dist, u, v, cp_p, cp_q = closest_points_between_segments(
            np.array([0.0, 0.0, 0.0]),
            np.array([1.0, 0.0, 0.0]),
            np.array([3.0, 0.0, 0.0]),
            np.array([5.0, 0.0, 0.0]),
        )
        assert math.isclose(dist, 2.0, rel_tol=1e-12)
        assert math.isclose(u, 1.0, abs_tol=1e-12)
        assert math.isclose(v, 0.0, abs_tol=1e-12)

        # Endpoint-clamped oblique segments
        p0, p1 = np.array([0.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0])
        q0, q1 = np.array([2.0, 1.0, 1.0]), np.array([3.0, 2.0, 2.0])
        dist, u, v, cp_p, cp_q = closest_points_between_segments(p0, p1, q0, q1)
        assert math.isclose(dist, math.sqrt(3.0), rel_tol=1e-12)
        assert math.isclose(u, 1.0, abs_tol=1e-12)
        assert math.isclose(v, 0.0, abs_tol=1e-12)
        np.testing.assert_allclose(cp_p, p1, atol=1e-12)
        np.testing.assert_allclose(cp_q, q0, atol=1e-12)

        # Degenerate: one zero-length segment
        dist, u, v, cp_p, cp_q = closest_points_between_segments(
            np.array([1.0, 2.0, 0.0]),
            np.array([1.0, 2.0, 0.0]),
            np.array([0.0, 0.0, 0.0]),
            np.array([4.0, 0.0, 0.0]),
        )
        assert not math.isnan(dist)
        assert math.isclose(dist, 2.0, rel_tol=1e-12)
        np.testing.assert_allclose(cp_q, np.array([1.0, 0.0, 0.0]), atol=1e-12)

        # Degenerate: both zero-length segments
        dist, u, v, cp_p, cp_q = closest_points_between_segments(
            np.array([1.0, 2.0, 3.0]),
            np.array([1.0, 2.0, 3.0]),
            np.array([1.0, 2.0, 6.0]),
            np.array([1.0, 2.0, 6.0]),
        )
        assert not math.isnan(dist)
        assert math.isclose(dist, 3.0, rel_tol=1e-12)

    def test_nanometer_scale_crossing_segments(self):
        dist, u, v, cp_p, cp_q = closest_points_between_segments(
            np.array([0.0, 0.0, 0.0]),
            np.array([2e-8, 0.0, 0.0]),
            np.array([1e-8, 1e-8, 0.0]),
            np.array([1e-8, -1e-8, 0.0]),
        )
        assert dist <= 1e-20
        assert math.isclose(u, 0.5, abs_tol=1e-12)
        assert math.isclose(v, 0.5, abs_tol=1e-12)
        np.testing.assert_allclose(cp_p, np.array([1e-8, 0.0, 0.0]), atol=1e-20)
        np.testing.assert_allclose(cp_q, np.array([1e-8, 0.0, 0.0]), atol=1e-20)


class TestDeformableCylinder3D:
    def test_from_angles_loading_equilibrium_and_metrics(self):
        theta = math.radians(15.0)
        phi = math.radians(35.0)
        L = 8.0
        r = 0.5
        E = 20.0
        cyl = DeformableCylinder3D.from_angles(
            index=0,
            midpoint=np.array([5.0, 5.0, 5.0]),
            theta=theta,
            phi=phi,
            length=L,
            radius=r,
            youngs_modulus=E,
            end_condition=BeamEndCondition.SIMPLY_SUPPORTED,
            num_elements=10,
        )
        expected_dir = np.array(
            [
                math.sin(theta) * math.cos(phi),
                math.sin(theta) * math.sin(phi),
                math.cos(theta),
            ]
        )
        np.testing.assert_allclose(cyl.direction, expected_dir, atol=1e-12)
        assert cyl.max_deflection() == 0.0
        assert cyl.rms_deflection() == 0.0
        assert cyl.max_curvature() == 0.0
        assert cyl.bending_energy() == 0.0
        assert cyl.max_bending_angle_deg() == 0.0
        assert math.isclose(cyl.effective_misalignment_angle(), 15.0, rel_tol=1e-6)
        assert math.isclose(cyl.rms_tangent_misalignment_deg(), 15.0, rel_tol=1e-6)
        assert cyl.verify_beam_equilibrium() < 1e-12

        # Apply midspan transverse force along beam.e1
        P = 1.5
        cyl.apply_point_load(0.5 * L, P * cyl.beam.e1)
        cyl.solve_beam()

        EI = E * math.pi * r**4 / 4.0
        assert math.isclose(cyl.max_deflection(), P * L**3 / (48.0 * EI), rel_tol=1e-6)
        assert math.isclose(cyl.bending_energy(), P**2 * L**3 / (96.0 * EI), rel_tol=1e-6)
        assert cyl.rms_deflection() > 0.0
        assert cyl.max_curvature() > 0.0
        assert cyl.max_bending_angle_deg() > 0.0
        assert cyl.verify_beam_equilibrium() < 1e-10

        pts = cyl.get_centerline_points(np.linspace(0.0, L, 21))
        tans = cyl.get_centerline_tangents(np.linspace(0.0, L, 21))
        assert pts.shape == (21, 3)
        assert tans.shape == (21, 3)
        np.testing.assert_allclose(np.linalg.norm(tans, axis=1), np.ones(21), atol=1e-12)

        # AABB encloses all centerline points plus radius, and shift translates it
        aabb_min, aabb_max = cyl.get_aabb()
        assert np.all(aabb_min <= pts.min(axis=0) - r + 1e-12)
        assert np.all(aabb_max >= pts.max(axis=0) + r - 1e-12)
        shift = np.array([10.0, -5.0, 2.0])
        s_min, s_max = cyl.get_aabb(shift=shift)
        np.testing.assert_allclose(s_min, aabb_min + shift, atol=1e-12)
        np.testing.assert_allclose(s_max, aabb_max + shift, atol=1e-12)

        # Rigid translation shifts centerline without altering deformation metrics
        old_energy = cyl.bending_energy()
        delta = np.array([1.2, -0.8, 0.5])
        cyl.translate(delta)
        np.testing.assert_allclose(
            cyl.get_centerline_points(np.linspace(0.0, L, 21)), pts + delta, atol=1e-12
        )
        assert math.isclose(cyl.bending_energy(), old_energy, rel_tol=1e-12)


class TestContactInducedBending:
    @pytest.mark.parametrize("rigid_mobility", [0.0, 0.35])
    def test_crossing_misaligned_cylinders_deform_under_contact(self, rigid_mobility):
        domain = BoxDomain3D((20.0, 20.0, 20.0), BoundaryType.FINITE)
        # Two cylinders crossing at midspan (dx=0.3 < 2r=1.0), ends separated by ~3.4 >> 2r
        c0 = DeformableCylinder3D.from_angles(
            index=0,
            midpoint=np.array([9.85, 10.0, 10.0]),
            theta=math.radians(20.0),
            phi=math.pi / 2.0,
            length=10.0,
            radius=0.5,
            youngs_modulus=1.0,
            end_condition=BeamEndCondition.SIMPLY_SUPPORTED,
            num_elements=10,
        )
        c1 = DeformableCylinder3D.from_angles(
            index=1,
            midpoint=np.array([10.15, 10.0, 10.0]),
            theta=math.radians(20.0),
            phi=-math.pi / 2.0,
            length=10.0,
            radius=0.5,
            youngs_modulus=1.0,
            end_condition=BeamEndCondition.SIMPLY_SUPPORTED,
            num_elements=10,
        )
        init_mid0 = c0.midpoint.copy()
        init_mid1 = c1.midpoint.copy()

        solver = DeformableCylinderPackingSolver3D(
            min_spacing_ratio=0.05,
            iterations_max=600,
            rigid_mobility=rigid_mobility,
        )
        result = solver.solve([c0, c1], domain)

        assert isinstance(result, CylinderPackingResult)
        assert result.converged is True
        assert result.max_deflection > 0.05
        assert result.total_bending_energy > 0.0
        assert result.mean_max_curvature > 0.0
        assert result.mean_max_bending_angle_deg > 0.0

        for cyl in result.cylinders:
            assert cyl.max_deflection() > 0.05
            assert cyl.bending_energy() > 0.0
            assert cyl.verify_beam_equilibrium() < 1e-8

        if rigid_mobility == 0.0:
            # Pure Euler-Bernoulli bending with fixed midpoints
            np.testing.assert_allclose(c0.midpoint, init_mid0, atol=1e-12)
            np.testing.assert_allclose(c1.midpoint, init_mid1, atol=1e-12)
            assert result.max_deflection > 0.30
        else:
            # Coupled mode combines both bending and rigid-body translation
            shift_norm = np.linalg.norm(c0.midpoint - init_mid0) + np.linalg.norm(
                c1.midpoint - init_mid1
            )
            assert shift_norm > 1e-3

        min_gap = 2.0 * 0.5 * 0.05
        report = verify_cylinder_packing(
            result.cylinders, domain, min_gap=min_gap, tol=1e-4
        )
        assert report.passed is True
        assert report.max_overlap <= 1e-4
        assert report.max_boundary_violation <= 1e-4
        assert report.max_equilibrium_residual < 1e-8


class TestDeformableCylinderPacking3D:
    @pytest.mark.parametrize("misalignment_std_deg", [0.0, 12.0])
    def test_all_periodic_aligned_and_misaligned_packing(self, misalignment_std_deg):
        rve = DeformableCylinderRVE3D()
        rve.initialize_box_rve(
            num_fibers=8,
            vf=0.14,
            avg_diam=1.0,
            boundary_type=BoundaryType.PERIODIC,
            misalignment_std_deg=misalignment_std_deg,
            max_misalignment_deg=25.0,
            youngs_modulus=1.0,
            end_condition=BeamEndCondition.SIMPLY_SUPPORTED,
            num_elements=8,
            seed=101,
        )
        result = rve.solve(min_spacing_ratio=0.05, iterations_max=600)

        assert result.converged is True
        assert math.isclose(result.volume_fraction, 0.14, rel_tol=1e-6)
        for cyl in result.cylinders:
            assert rve.domain.is_inside(cyl.midpoint) is True
            assert cyl.verify_beam_equilibrium() < 1e-8

        if misalignment_std_deg == 0.0:
            assert result.mean_misalignment_deg < 1e-3
        else:
            assert result.mean_misalignment_deg > 1.0
            assert result.mean_rms_tangent_misalignment_deg > 1.0

        report = verify_cylinder_packing(
            result.cylinders, rve.domain, min_gap=0.05, tol=1e-4
        )
        assert report.passed is True
        assert report.max_overlap <= 1e-4
        assert report.max_boundary_violation <= 1e-4
        assert report.max_equilibrium_residual < 1e-8

    def test_all_finite_box_misaligned_packing_respects_projected_radius(self):
        rve = DeformableCylinderRVE3D()
        rve.initialize_box_rve(
            num_fibers=8,
            vf=0.10,
            avg_diam=1.0,
            boundary_type=BoundaryType.FINITE,
            misalignment_std_deg=12.0,
            max_misalignment_deg=25.0,
            youngs_modulus=1.0,
            end_condition=BeamEndCondition.SIMPLY_SUPPORTED,
            num_elements=8,
            seed=202,
        )
        result = rve.solve(min_spacing_ratio=0.05, iterations_max=600)
        assert result.converged is True

        # Independently verify projected-radius FINITE clearance on every face
        s_dense = np.linspace(0.0, 1.0, 41)
        for cyl in result.cylinders:
            pts = cyl.get_centerline_points(s_dense * cyl.length)
            tans = cyl.get_centerline_tangents(s_dense * cyl.length)
            for b in rve.domain.boundaries:
                sd = b.get_signed_distance(pts)
                tn = tans @ b.inward_normal
                r_eff = cyl.radius * np.sqrt(np.maximum(0.0, 1.0 - tn**2))
                assert float(np.min(sd - r_eff)) >= -1e-4

        report = verify_cylinder_packing(
            result.cylinders, rve.domain, min_gap=0.05, tol=1e-4
        )
        assert report.passed is True

    @pytest.mark.parametrize(
        "btypes,seed",
        [
            ((BoundaryType.PERIODIC, BoundaryType.PERIODIC, BoundaryType.FINITE), 303),
            ((BoundaryType.PERIODIC, BoundaryType.PERIODIC, BoundaryType.SYMMETRIC), 304),
            (BoundaryType.SYMMETRIC, 305),
        ],
    )
    def test_symmetric_and_mixed_boundary_packing(self, btypes, seed):
        rve = DeformableCylinderRVE3D()
        rve.initialize_box_rve(
            num_fibers=6,
            vf=0.10,
            avg_diam=1.0,
            boundary_type=btypes,
            misalignment_std_deg=10.0,
            max_misalignment_deg=22.0,
            youngs_modulus=1.0,
            end_condition=BeamEndCondition.SIMPLY_SUPPORTED,
            num_elements=8,
            seed=seed,
        )
        result = rve.solve(min_spacing_ratio=0.05, iterations_max=600)
        assert result.converged is True

        report = verify_cylinder_packing(
            result.cylinders, rve.domain, min_gap=0.05, tol=1e-4
        )
        assert report.passed is True
        assert report.max_overlap <= 1e-4
        assert report.max_boundary_violation <= 1e-4
        assert report.max_equilibrium_residual < 1e-8

    def test_symmetric_snapped_aligned_cylinder_stays_on_symmetry_plane(self):
        domain = BoxDomain3D(
            (12.0, 12.0, 12.0),
            (BoundaryType.SYMMETRIC, BoundaryType.FINITE, BoundaryType.FINITE),
        )
        # Cylinder 0 lies directly on left SYMMETRIC plane (x = 0), aligned with +z
        c_sym = DeformableCylinder3D.from_angles(
            index=0,
            midpoint=np.array([0.0, 6.0, 6.0]),
            theta=0.0,
            phi=0.0,
            length=8.0,
            radius=0.5,
            youngs_modulus=1.0,
            end_condition=BeamEndCondition.SIMPLY_SUPPORTED,
            num_elements=8,
        )
        # Cylinder 1 overlaps cylinder 0 from the interior side (+x)
        c_int = DeformableCylinder3D.from_angles(
            index=1,
            midpoint=np.array([0.7, 6.0, 6.0]),
            theta=0.0,
            phi=0.0,
            length=8.0,
            radius=0.5,
            youngs_modulus=1.0,
            end_condition=BeamEndCondition.SIMPLY_SUPPORTED,
            num_elements=8,
        )
        solver = DeformableCylinderPackingSolver3D(
            min_spacing_ratio=0.05, iterations_max=400
        )
        result = solver.solve([c_sym, c_int], domain)
        assert result.converged is True

        # Snapped cylinder stays exactly on x = 0 plane with zero normal tangent component
        left_plane = domain.face_map["left"]
        pts_sym = c_sym.get_centerline_points(np.linspace(0.0, c_sym.length, 21))
        tans_sym = c_sym.get_centerline_tangents(np.linspace(0.0, c_sym.length, 21))
        assert float(np.max(np.abs(left_plane.get_signed_distance(pts_sym)))) <= 1e-4
        assert float(np.max(np.abs(tans_sym @ left_plane.inward_normal))) <= 1e-4

        report = verify_cylinder_packing(
            result.cylinders, domain, min_gap=0.05, tol=1e-4
        )
        assert report.passed is True

    @pytest.mark.parametrize(
        "end_condition,kw",
        [
            (BeamEndCondition.FREE_ELASTIC, 1.0),
            (BeamEndCondition.PERIODIC, 0.0),
        ],
    )
    def test_alternative_beam_end_conditions_in_packing(self, end_condition, kw):
        rve = DeformableCylinderRVE3D()
        rve.initialize_box_rve(
            num_fibers=6,
            vf=0.12,
            avg_diam=1.0,
            boundary_type=BoundaryType.PERIODIC,
            misalignment_std_deg=10.0,
            youngs_modulus=1.0,
            end_condition=end_condition,
            num_elements=8,
            foundation_stiffness=kw,
            seed=404,
        )
        result = rve.solve(min_spacing_ratio=0.05, iterations_max=600)
        assert result.converged is True
        report = verify_cylinder_packing(
            result.cylinders, rve.domain, min_gap=0.05, tol=1e-4
        )
        assert report.passed is True
        assert report.max_equilibrium_residual < 1e-8

    def test_fiber_length_volume_fraction_and_invalid_fit_validation(self):
        # Exact volume fraction with default fiber_length_ratio
        rve = DeformableCylinderRVE3D()
        rve.initialize_box_rve(
            num_fibers=5,
            vf=0.16,
            avg_diam=1.0,
            fiber_length_ratio=0.65,
            aspect_ratios=(1.0, 1.0, 1.5),
            boundary_type=BoundaryType.PERIODIC,
            seed=11,
        )
        assert math.isclose(
            rve.cylinders[0].length, 0.65 * float(rve.domain.dims[2]), rel_tol=1e-10
        )
        total_fiber_vol = sum(
            math.pi * c.radius**2 * c.length for c in rve.cylinders
        )
        assert math.isclose(total_fiber_vol / rve.domain.volume, 0.16, rel_tol=1e-10)

        # Explicit fiber_length with box_dims=None
        rve_len = DeformableCylinderRVE3D()
        rve_len.initialize_box_rve(
            num_fibers=5,
            vf=0.12,
            avg_diam=1.0,
            fiber_length=6.0,
            aspect_ratios=(1.0, 1.0, 2.0),
            boundary_type=BoundaryType.FINITE,
            seed=12,
        )
        assert math.isclose(rve_len.cylinders[0].length, 6.0, rel_tol=1e-12)
        total_vol_2 = sum(
            math.pi * c.radius**2 * c.length for c in rve_len.cylinders
        )
        assert math.isclose(total_vol_2 / rve_len.domain.volume, 0.12, rel_tol=1e-10)

        # Fiber too long for explicit box_dims must raise ValueError across z boundary types
        for btype in (BoundaryType.PERIODIC, BoundaryType.FINITE, BoundaryType.SYMMETRIC):
            with pytest.raises(ValueError):
                DeformableCylinderRVE3D().initialize_box_rve(
                    num_fibers=2,
                    vf=0.1,
                    avg_diam=1.0,
                    box_dims=(10.0, 10.0, 5.0),
                    fiber_length=5.5,
                    boundary_type=btype,
                    seed=1,
                )

        # For PERIODIC z, length=4.8 with avg_diam=1.0 (2r=1.0) cannot clear self-periodic image in Lz=5.0
        with pytest.raises(ValueError):
            DeformableCylinderRVE3D().initialize_box_rve(
                num_fibers=2,
                vf=0.1,
                avg_diam=1.0,
                box_dims=(10.0, 10.0, 5.0),
                fiber_length=4.8,
                boundary_type=BoundaryType.PERIODIC,
                seed=1,
            )

        # Invalid scalar inputs
        with pytest.raises(ValueError):
            DeformableCylinderRVE3D().initialize_box_rve(num_fibers=0, vf=0.1, avg_diam=1.0)
        with pytest.raises(ValueError):
            DeformableCylinderRVE3D().initialize_box_rve(num_fibers=4, vf=1.2, avg_diam=1.0)
        with pytest.raises(ValueError):
            DeformableCylinderRVE3D().initialize_box_rve(
                num_fibers=4, vf=0.1, avg_diam=1.0, fiber_length_ratio=1.0
            )

    def test_seed_reproducibility(self):
        def _run():
            rve = DeformableCylinderRVE3D()
            rve.initialize_box_rve(
                num_fibers=6,
                vf=0.14,
                avg_diam=1.0,
                boundary_type=BoundaryType.PERIODIC,
                misalignment_std_deg=12.0,
                youngs_modulus=1.0,
                num_elements=8,
                seed=777,
            )
            return rve.solve(min_spacing_ratio=0.05, iterations_max=500)

        r1 = _run()
        r2 = _run()
        assert r1.converged is True and r2.converged is True
        assert r1.iterations == r2.iterations
        assert math.isclose(r1.total_bending_energy, r2.total_bending_energy, rel_tol=1e-12, abs_tol=1e-12)
        for c1, c2 in zip(r1.cylinders, r2.cylinders):
            np.testing.assert_allclose(c1.midpoint, c2.midpoint, atol=1e-12)
            np.testing.assert_allclose(c1.direction, c2.direction, atol=1e-12)
            np.testing.assert_allclose(c1.dofs_1, c2.dofs_1, atol=1e-12)
            np.testing.assert_allclose(c1.dofs_2, c2.dofs_2, atol=1e-12)

    def test_verify_cylinder_packing_catches_deliberate_violations(self):
        # 1. Direct interior overlap
        dom_fin = BoxDomain3D((10.0, 10.0, 10.0), BoundaryType.FINITE)
        c0 = DeformableCylinder3D.from_angles(0, [5.0, 5.0, 5.0], 0.0, 0.0, 6.0, 0.5)
        c1 = DeformableCylinder3D.from_angles(1, [5.4, 5.0, 5.0], 0.0, 0.0, 6.0, 0.5)
        rep_ov = verify_cylinder_packing([c0, c1], dom_fin, min_gap=0.05, tol=1e-4)
        assert rep_ov.passed is False
        assert rep_ov.max_overlap > 0.5

        # 2. Periodic cross-boundary overlap (x=0.2 and x=9.8 in Lx=10 -> dist=0.4 < 2r=1.0)
        dom_per = BoxDomain3D((10.0, 10.0, 10.0), BoundaryType.PERIODIC)
        p0 = DeformableCylinder3D.from_angles(0, [0.2, 5.0, 5.0], 0.0, 0.0, 6.0, 0.5)
        p1 = DeformableCylinder3D.from_angles(1, [9.8, 5.0, 5.0], 0.0, 0.0, 6.0, 0.5)
        rep_per = verify_cylinder_packing([p0, p1], dom_per, min_gap=0.05, tol=1e-4)
        assert rep_per.passed is False
        assert rep_per.max_overlap > 0.5

        # 3. FINITE wall penetration
        c_wall = DeformableCylinder3D.from_angles(0, [0.2, 5.0, 5.0], 0.0, 0.0, 6.0, 0.5)
        rep_wall = verify_cylinder_packing([c_wall], dom_fin, min_gap=0.05, tol=1e-4)
        assert rep_wall.passed is False
        assert rep_wall.max_boundary_violation > 0.2

        # 4. SYMMETRIC self-mirror overlap (tilted near x=0.3 -> overlaps mirror across x=0)
        dom_sym = BoxDomain3D((10.0, 10.0, 10.0), BoundaryType.SYMMETRIC)
        c_sym_bad = DeformableCylinder3D.from_angles(
            0, [0.3, 5.0, 5.0], math.radians(10.0), 0.0, 6.0, 0.5
        )
        rep_sym = verify_cylinder_packing([c_sym_bad], dom_sym, min_gap=0.05, tol=1e-4)
        assert rep_sym.passed is False

    def test_micron_scale_packing_with_default_tol_none(self):
        avg_diam = 7e-6
        rve = DeformableCylinderRVE3D()
        rve.initialize_box_rve(
            num_fibers=6,
            vf=0.18,
            avg_diam=avg_diam,
            misalignment_std_deg=12.0,
            youngs_modulus=2.3e11,
            boundary_type={
                "x": BoundaryType.PERIODIC,
                "y": BoundaryType.SYMMETRIC,
                "z": BoundaryType.FINITE,
            },
            end_condition=BeamEndCondition.CLAMPED_CLAMPED,
            num_elements=8,
            seed=808,
        )
        result = rve.solve()
        assert result.converged is True

        min_gap = avg_diam * 0.05
        report = verify_cylinder_packing(result.cylinders, rve.domain, min_gap=min_gap)
        assert report.passed is True
        assert report.max_overlap <= 1e-4 * (0.5 * avg_diam)
        assert report.max_boundary_violation <= 1e-4 * (0.5 * avg_diam)
        assert report.max_equilibrium_residual < 1e-8

    def test_micron_scale_symmetric_non_snapping_resolves_inward(self):
        avg_diam = 7e-6
        radius = 0.5 * avg_diam  # 3.5e-6
        domain = BoxDomain3D(
            (40e-6, 40e-6, 40e-6),
            (BoundaryType.SYMMETRIC, BoundaryType.FINITE, BoundaryType.FINITE),
        )
        # Placed at x = 0.8e-6 (~23% of radius inside x=0 SYMMETRIC wall): must push inward, not snap
        cyl = DeformableCylinder3D.from_angles(
            index=0,
            midpoint=np.array([0.8e-6, 20e-6, 20e-6]),
            theta=0.0,
            phi=0.0,
            length=24e-6,
            radius=radius,
            youngs_modulus=2.3e11,
            end_condition=BeamEndCondition.SIMPLY_SUPPORTED,
            num_elements=8,
        )
        solver = DeformableCylinderPackingSolver3D(min_spacing_ratio=0.05, iterations_max=400)
        result = solver.solve([cyl], domain)
        assert result.converged is True

        min_gap = avg_diam * 0.05
        assert cyl.midpoint[0] >= radius + 0.5 * min_gap - 1e-10
        report = verify_cylinder_packing(result.cylinders, domain, min_gap=min_gap)
        assert report.passed is True
        assert report.max_boundary_violation <= 1e-4 * radius
