"""Comprehensive tests for anisotropic beams, Bishop frames, and 3D swept/twisted fibers (R2)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from fiber_matrix.meshing.gmsh_mesher_3d_packing import verify_3d_volume_mesh
from fiber_matrix.meshing.shaped_mesher_3d import SweptShapedFiberMesher3D
from fiber_matrix.models.beam import BeamEndCondition, EulerBernoulliBeam3D, PointLoad3D
from fiber_matrix.models.boundary import BoundaryType
from fiber_matrix.models.boundary_3d import BoxDomain3D
from fiber_matrix.models.cross_section import CrossSection2D
from fiber_matrix.models.cylinder_3d import DeformableCylinder3D
from fiber_matrix.models.shaped_fiber_3d import (
    SweptShapedFiber3D,
    compute_bishop_frames,
    measure_discrete_twist,
)


class TestAnisotropicEulerBernoulliBeam3D:
    def test_isotropic_backward_compatibility(self):
        beam = EulerBernoulliBeam3D(
            length=10.0,
            radius=0.5,
            youngs_modulus=50.0,
            direction=(0.0, 0.0, 1.0),
            num_elements=8,
            end_condition=BeamEndCondition.SIMPLY_SUPPORTED,
        )
        assert not beam.is_anisotropic
        assert beam.beam_1 is beam.beam_2 is beam.beam_1d
        expected_I = math.pi * (0.5**4) / 4.0
        assert math.isclose(beam.moment_of_inertia, expected_I, rel_tol=1e-14)
        assert math.isclose(beam.EI, 50.0 * expected_I, rel_tol=1e-14)

    def test_anisotropic_bending_deflection_ratio_exact(self):
        L = 8.0
        EI1 = 36.0
        EI2 = 9.0  # ratio EI1 / EI2 = 4.0 => deflection ratio v / w = EI2 / EI1 = 0.25
        beam = EulerBernoulliBeam3D(
            length=L,
            radius=0.5,
            youngs_modulus=10.0,
            direction=(0.2, -0.1, 1.0),
            num_elements=12,
            end_condition=BeamEndCondition.SIMPLY_SUPPORTED,
            EI1=EI1,
            EI2=EI2,
        )
        assert beam.is_anisotropic
        assert beam.beam_1 is not beam.beam_2

        P = 3.5
        # Load along e1 and equal load along e2 at midspan
        u1, u2 = beam.solve(
            point_loads=[PointLoad3D(0.5 * L, P * (beam.e1 + beam.e2))]
        )
        disp_mid = beam.evaluate_displacement(u1, u2, np.array([0.5 * L]))[0]
        v_mid = float(np.dot(disp_mid, beam.e1))
        w_mid = float(np.dot(disp_mid, beam.e2))

        v_exact = P * (L**3) / (48.0 * EI1)
        w_exact = P * (L**3) / (48.0 * EI2)
        assert math.isclose(v_mid, v_exact, rel_tol=1e-10)
        assert math.isclose(w_mid, w_exact, rel_tol=1e-10)
        assert math.isclose(v_mid / w_mid, EI2 / EI1, rel_tol=1e-10)

        # Compliance axes match analytical values
        c1, c2 = beam.local_compliance_axes(0.5 * L)
        assert math.isclose(c1, L**3 / (48.0 * EI1), rel_tol=1e-10)
        assert math.isclose(c2, L**3 / (48.0 * EI2), rel_tol=1e-10)
        assert math.isclose(beam.local_compliance(0.5 * L), max(c1, c2), rel_tol=1e-12)

        # Energy and equilibrium residual
        expected_energy = (P**2) * (L**3) / (96.0 * EI1) + (P**2) * (L**3) / (96.0 * EI2)
        assert math.isclose(beam.bending_energy(u1, u2), expected_energy, rel_tol=1e-10)

        f1 = beam.beam_1.assemble_point_load(0.5 * L, P)
        f2 = beam.beam_2.assemble_point_load(0.5 * L, P)
        assert beam.equilibrium_residual(u1, u2, f1, f2) < 1e-12

    def test_custom_principal_e1_orientation_and_validation(self):
        beam = EulerBernoulliBeam3D(
            length=5.0,
            radius=0.5,
            youngs_modulus=20.0,
            direction=(0.0, 0.0, 1.0),
            I1=2.0,
            I2=0.5,
            principal_e1=(1.0, 1.0, 0.2),
        )
        expected_e1 = np.array([1.0, 1.0, 0.0]) / math.sqrt(2.0)
        np.testing.assert_allclose(beam.e1, expected_e1, atol=1e-12)
        assert abs(float(np.dot(beam.e1, beam.t))) < 1e-14
        assert abs(float(np.linalg.det(np.column_stack((beam.e1, beam.e2, beam.t)))) - 1.0) < 1e-14

        with pytest.raises(ValueError):
            EulerBernoulliBeam3D(
                length=5.0,
                radius=0.5,
                youngs_modulus=20.0,
                direction=(0.0, 0.0, 1.0),
                principal_e1=(0.0, 0.0, 2.0),
            )


class TestBishopFramesAndSweptFiber3D:
    def test_bishop_frames_zero_twist_on_3d_spatial_helix(self):
        """Non-planar 3D helical curve must have orthonormal right-handed frames and zero discrete twist."""
        s = np.linspace(0.0, 2.0 * math.pi, 121)
        R, pitch = 2.0, 1.5
        pts = np.column_stack((R * np.cos(s), R * np.sin(s), pitch * s))
        tans = np.column_stack((-R * np.sin(s), R * np.cos(s), np.full_like(s, pitch)))

        U, V, T = compute_bishop_frames(pts, tans)
        # Orthonormality and right-handedness at every station
        np.testing.assert_allclose(np.linalg.norm(U, axis=1), 1.0, atol=1e-13)
        np.testing.assert_allclose(np.linalg.norm(V, axis=1), 1.0, atol=1e-13)
        np.testing.assert_allclose(np.linalg.norm(T, axis=1), 1.0, atol=1e-13)
        np.testing.assert_allclose(np.einsum("ij,ij->i", U, T), 0.0, atol=1e-13)
        np.testing.assert_allclose(np.einsum("ij,ij->i", V, T), 0.0, atol=1e-13)
        np.testing.assert_allclose(np.einsum("ij,ij->i", U, V), 0.0, atol=1e-13)

        dets = np.einsum("ij,ij->i", np.cross(U, V), T)
        np.testing.assert_allclose(dets, 1.0, atol=1e-13)

        # Exact zero discrete twist (strictly < 1e-10 rad)
        taus = measure_discrete_twist(U, V, T)
        assert float(np.max(np.abs(taus))) <= 1e-10

    def test_swept_fiber_direct_composition_anisotropic_response_and_twist(self):
        ell = CrossSection2D.elliptical(a=1.2, b=0.4)  # I1 / I2 = (a/b)^2 = 9.0
        L = 10.0
        E = 100.0
        twist_target = 1.5 * math.pi
        roll_init = 0.25

        fib = SweptShapedFiber3D(
            index=0,
            midpoint=(0.0, 0.0, 0.5 * L),
            direction=(0.0, 0.0, 1.0),
            length=L,
            section=ell,
            youngs_modulus=E,
            end_condition=BeamEndCondition.SIMPLY_SUPPORTED,
            num_elements=12,
            initial_roll=roll_init,
            total_twist=twist_target,
        )
        assert not isinstance(fib, DeformableCylinder3D)

        i1, i2, _ = ell.principal_moments()
        assert math.isclose(fib.EI1 / fib.EI2, 9.0, rel_tol=1e-12)
        assert math.isclose(fib.EI1, E * i1, rel_tol=1e-12)
        assert math.isclose(fib.EI2, E * i2, rel_tol=1e-12)

        # Apply equal point loads along e1 and e2 at midspan -> verify v / w == EI2 / EI1
        P = 1.0
        fib.apply_point_load(0.5 * L, P * (fib.beam.e1 + fib.beam.e2))
        fib.solve_beam()
        assert fib.verify_beam_equilibrium() < 1e-12

        mid_pt = fib.get_centerline_points(np.array([0.5 * L]))[0]
        disp = mid_pt - np.array([0.0, 0.0, 0.5 * L])
        v_mid = float(np.dot(disp, fib.beam.e1))
        w_mid = float(np.dot(disp, fib.beam.e2))
        assert math.isclose(v_mid / w_mid, fib.EI2 / fib.EI1, rel_tol=1e-10)

        # Verify zero-twist Bishop transport along the curved beam
        s_grid = np.linspace(0.0, L, 61)
        U0, V0, T0 = fib.get_frames(s_grid, apply_twist=False)
        taus0 = measure_discrete_twist(U0, V0, T0)
        assert float(np.max(np.abs(taus0))) <= 1e-10

        # Verify prescribed twist rotation relative to untwisted Bishop frame
        Ut, Vt, Tt = fib.get_frames(s_grid, apply_twist=True)
        np.testing.assert_allclose(Tt, T0, atol=1e-14)
        expected_psi = roll_init + twist_target * (s_grid / L)
        measured_cos = np.einsum("ij,ij->i", Ut, U0)
        measured_sin = np.einsum("ij,ij->i", Ut, V0)
        angle_diff = np.arctan2(
            measured_sin * np.cos(expected_psi) - measured_cos * np.sin(expected_psi),
            measured_cos * np.cos(expected_psi) + measured_sin * np.sin(expected_psi),
        )
        assert float(np.max(np.abs(angle_diff))) <= 1e-6

        # Verify 3D cross-section contour points lie in normal plane at exact twist
        ring_mid = fib.evaluate_cross_section_3d(0.5 * L, n_contour=32, apply_twist=True)
        assert ring_mid.shape == (32, 3)
        t_mid = fib.get_centerline_tangents(np.array([0.5 * L]))[0]
        # Every point on ring lies in plane orthogonal to t_mid
        normal_proj = (ring_mid - mid_pt[np.newaxis, :]) @ t_mid
        assert float(np.max(np.abs(normal_proj))) < 1e-12

    def test_principal_axis_alignment_with_alpha_sec_and_initial_roll(self):
        """Beam stiff axis (EI1) must match physical wide cross-section axis when alpha_sec != 0 or initial_roll != 0."""
        L = 10.0
        E = 100.0
        P = 1.0

        # Case 1: a < b (alpha_sec = pi/2), initial_roll = 0 => physical wide axis is world +y
        ell_tall = CrossSection2D.elliptical(a=0.4, b=1.2)
        i1, i2, alpha_sec = ell_tall.principal_moments()
        assert math.isclose(alpha_sec, 0.5 * math.pi, abs_tol=1e-12)
        assert math.isclose(i1 / i2, 9.0, rel_tol=1e-12)

        fib_tall = SweptShapedFiber3D(
            index=0,
            midpoint=(0.0, 0.0, 0.5 * L),
            direction=(0.0, 0.0, 1.0),
            length=L,
            section=ell_tall,
            youngs_modulus=E,
            end_condition=BeamEndCondition.SIMPLY_SUPPORTED,
            num_elements=12,
        )
        # Confirm 3D geometry is thin in world X (0.4) and wide in world Y (1.2)
        ring0 = fib_tall.evaluate_cross_section_3d(0.0, n_contour=64, apply_twist=True)
        assert math.isclose(float(np.max(np.abs(ring0[:, 0]))), 0.4, rel_tol=1e-3)
        assert math.isclose(float(np.max(np.abs(ring0[:, 1]))), 1.2, rel_tol=1e-3)

        # Apply equal world-frame loads along +x (thin) and +y (wide)
        fib_tall.apply_point_load(0.5 * L, np.array([P, P, 0.0]))
        fib_tall.solve_beam()
        disp_tall = fib_tall.get_centerline_points(np.array([0.5 * L]))[0] - np.array([0.0, 0.0, 0.5 * L])
        # Wide axis (+y) must deflect 9x LESS than thin axis (+x)
        assert math.isclose(disp_tall[1] / disp_tall[0], i2 / i1, rel_tol=1e-10)
        assert math.isclose(disp_tall[1], P * L**3 / (48.0 * E * i1), rel_tol=1e-10)
        assert math.isclose(disp_tall[0], P * L**3 / (48.0 * E * i2), rel_tol=1e-10)

        # Case 2: a > b (alpha_sec = 0) rolled by initial_roll = pi/2 => physical wide axis is world +y
        ell_wide = CrossSection2D.elliptical(a=1.2, b=0.4)
        fib_rolled = SweptShapedFiber3D(
            index=1,
            midpoint=(0.0, 0.0, 0.5 * L),
            direction=(0.0, 0.0, 1.0),
            length=L,
            section=ell_wide,
            youngs_modulus=E,
            end_condition=BeamEndCondition.SIMPLY_SUPPORTED,
            num_elements=12,
            initial_roll=0.5 * math.pi,
        )
        ring_r0 = fib_rolled.evaluate_cross_section_3d(0.0, n_contour=64, apply_twist=True)
        assert math.isclose(float(np.max(np.abs(ring_r0[:, 0]))), 0.4, rel_tol=1e-3)
        assert math.isclose(float(np.max(np.abs(ring_r0[:, 1]))), 1.2, rel_tol=1e-3)

        fib_rolled.apply_point_load(0.5 * L, np.array([P, P, 0.0]))
        fib_rolled.solve_beam()
        disp_rolled = fib_rolled.get_centerline_points(np.array([0.5 * L]))[0] - np.array([0.0, 0.0, 0.5 * L])
        assert math.isclose(disp_rolled[1] / disp_rolled[0], i2 / i1, rel_tol=1e-10)
        assert math.isclose(disp_rolled[1], P * L**3 / (48.0 * E * i1), rel_tol=1e-10)
        assert math.isclose(disp_rolled[0], P * L**3 / (48.0 * E * i2), rel_tol=1e-10)

        # Case 3: Rotated polygon (alpha_sec = pi/6) + initial_roll = pi/6 => world major axis at pi/3 (60 deg)
        th_loc = math.pi / 6.0
        c, s = math.cos(th_loc), math.sin(th_loc)
        rect_verts = np.array([[-1.0, -0.3], [1.0, -0.3], [1.0, 0.3], [-1.0, 0.3]])
        rot_verts = rect_verts @ np.array([[c, s], [-s, c]])
        poly_sec = CrossSection2D.polygonal(rot_verts)
        pi1, pi2, p_alpha = poly_sec.principal_moments()
        assert math.isclose(p_alpha, th_loc, abs_tol=1e-10)

        roll_ang = math.pi / 6.0
        fib_poly = SweptShapedFiber3D(
            index=2,
            midpoint=(0.0, 0.0, 0.5 * L),
            direction=(0.0, 0.0, 1.0),
            length=L,
            section=poly_sec,
            youngs_modulus=E,
            end_condition=BeamEndCondition.SIMPLY_SUPPORTED,
            num_elements=12,
            initial_roll=roll_ang,
        )
        world_ang = th_loc + roll_ang  # 60 deg
        d_wide = np.array([math.cos(world_ang), math.sin(world_ang), 0.0])
        d_thin = np.array([-math.sin(world_ang), math.cos(world_ang), 0.0])

        fib_poly.apply_point_load(0.5 * L, P * (d_wide + d_thin))
        fib_poly.solve_beam()
        disp_p = fib_poly.get_centerline_points(np.array([0.5 * L]))[0] - np.array([0.0, 0.0, 0.5 * L])
        v_wide = float(np.dot(disp_p, d_wide))
        v_thin = float(np.dot(disp_p, d_thin))
        assert math.isclose(v_wide / v_thin, pi2 / pi1, rel_tol=1e-10)


class TestSweptShapedFiberMesher3D:
    def test_curved_twisted_elliptical_fiber_watertight_mesh(self, tmp_path: Path):
        domain = BoxDomain3D(
            dims=(6.0, 6.0, 8.0),
            boundary_type=BoundaryType.FINITE,
        )
        ell = CrossSection2D.elliptical(a=0.85, b=0.45)
        fib = SweptShapedFiber3D(
            index=0,
            midpoint=(3.0, 3.0, 4.0),
            direction=(0.0, 0.0, 1.0),
            length=6.5,
            section=ell,
            youngs_modulus=50.0,
            end_condition=BeamEndCondition.SIMPLY_SUPPORTED,
            num_elements=8,
            total_twist=math.pi,
        )
        # Bend anisotropically along both transverse axes
        fib.apply_point_load(0.5 * fib.length, np.array([0.15, 0.05, 0.0]))
        fib.solve_beam()
        assert fib.max_deflection() > 0.05

        mesher = SweptShapedFiberMesher3D(mesh_name=str(tmp_path / "swept_ellipse"))
        res = mesher.create_mesh(
            [fib],
            domain,
            mesh_size_factor=0.65,
            check_periodicity=False,
        )
        report = verify_3d_volume_mesh(
            res.msh_path,
            domain,
            inclusion_group_name="Fibers",
            check_periodicity=False,
        )
        assert report.passed, f"3D mesh quality failed: {report}"
        assert report.inverted_element_count == 0
        assert report.conformal_interface
        assert math.isclose(report.total_volume, domain.volume, rel_tol=1e-2)
        expected_vol = ell.area * fib.length
        assert math.isclose(report.inclusion_volume, expected_vol, rel_tol=0.05)

    def test_curved_twisted_kidney_and_rectangular_fibers_mesh(self, tmp_path: Path):
        domain = BoxDomain3D(
            dims=(8.0, 6.0, 7.0),
            boundary_type=BoundaryType.FINITE,
        )
        kidney = CrossSection2D.kidney(scale=0.55, indentation=0.35, elongation=1.35)
        rect = CrossSection2D.rectangular(0.95, 0.55, corner_radius=0.0)

        f_kid = SweptShapedFiber3D(
            index=0,
            midpoint=(2.2, 3.0, 3.5),
            direction=(0.0, 0.0, 1.0),
            length=5.5,
            section=kidney,
            youngs_modulus=40.0,
            num_elements=8,
            total_twist=0.75 * math.pi,
            waviness_amplitude_1=0.18,
            waviness_harmonics=1,
        )
        f_rect = SweptShapedFiber3D(
            index=1,
            midpoint=(5.8, 3.0, 3.5),
            direction=(0.0, 0.0, 1.0),
            length=5.5,
            section=rect,
            youngs_modulus=40.0,
            num_elements=8,
            total_twist=0.5 * math.pi,
        )

        mesher = SweptShapedFiberMesher3D(mesh_name=str(tmp_path / "swept_kidney_rect"))
        res = mesher.create_mesh(
            [f_kid, f_rect],
            domain,
            mesh_size_factor=0.65,
            check_periodicity=False,
        )
        report = verify_3d_volume_mesh(
            res.msh_path,
            domain,
            inclusion_group_name="Fibers",
            check_periodicity=False,
        )
        assert report.passed, f"Kidney+Rect 3D mesh failed: {report}"
        assert report.inverted_element_count == 0
        assert report.conformal_interface
        expected_vol = kidney.area * f_kid.length + rect.area * f_rect.length
        assert math.isclose(report.inclusion_volume, expected_vol, rel_tol=0.06)

    def test_z_periodic_twist_validation_and_continuous_periodic_mesh(self, tmp_path: Path):
        domain_per = BoxDomain3D(
            dims=(5.0, 5.0, 6.0),
            boundary_type=BoundaryType.PERIODIC,
        )
        ell = CrossSection2D.elliptical(a=0.75, b=0.4)

        # Incompatible twist (pi/3 is not a multiple of pi for 2-fold ellipse) MUST raise ValueError
        bad_fib = SweptShapedFiber3D(
            index=0,
            midpoint=(2.5, 2.5, 3.0),
            direction=(0.0, 0.0, 1.0),
            length=6.0,
            section=ell,
            end_condition=BeamEndCondition.PERIODIC,
            continuous=True,
            total_twist=math.pi / 3.0,
        )
        mesher_bad = SweptShapedFiberMesher3D(mesh_name=str(tmp_path / "bad_twist"))
        with pytest.raises(ValueError, match="FINITE"):
            mesher_bad.create_mesh([bad_fib], domain_per, mesh_size_factor=0.7)

        # Compatible full-turn twist (2*pi) on continuous wavy trilobal fiber with full 3D periodicity
        tri = CrossSection2D.trilobal(base_radius=0.6, lobe_amplitude=0.22)
        good_fib = SweptShapedFiber3D(
            index=0,
            midpoint=(2.5, 2.5, 3.0),
            direction=(0.0, 0.0, 1.0),
            length=6.0,
            section=tri,
            end_condition=BeamEndCondition.PERIODIC,
            continuous=True,
            total_twist=2.0 * math.pi,
            waviness_amplitude_1=0.15,
            waviness_harmonics=1,
        )
        mesher_ok = SweptShapedFiberMesher3D(mesh_name=str(tmp_path / "per_trilobal_2pi"))
        res = mesher_ok.create_mesh(
            [good_fib],
            domain_per,
            mesh_size_factor=0.65,
            check_periodicity=True,
        )
        report = verify_3d_volume_mesh(
            res.msh_path,
            domain_per,
            inclusion_group_name="Fibers",
            check_periodicity=True,
        )
        assert report.passed, f"Periodic 3D trilobal mesh failed: {report}"
        assert report.periodicity_passed
        assert report.inverted_element_count == 0

        # Fractional-turn symmetry-compatible twist: pi on 2-fold ellipse & 2*pi/3 on 3-fold trilobal
        ell_pi = SweptShapedFiber3D(
            index=0,
            midpoint=(2.5, 2.5, 3.0),
            direction=(0.0, 0.0, 1.0),
            length=6.0,
            section=ell,
            end_condition=BeamEndCondition.PERIODIC,
            continuous=True,
            total_twist=math.pi,
        )
        m_ell = SweptShapedFiberMesher3D(mesh_name=str(tmp_path / "per_ell_pi"))
        res_ell = m_ell.create_mesh(
            [ell_pi], domain_per, mesh_size_factor=0.65, check_periodicity=True
        )
        rep_ell = verify_3d_volume_mesh(
            res_ell.msh_path, domain_per, inclusion_group_name="Fibers", check_periodicity=True
        )
        assert rep_ell.passed and rep_ell.periodicity_passed
        assert rep_ell.inverted_element_count == 0

    def test_hollow_tubular_swept_3d_void_and_matrix_modes(self, tmp_path: Path):
        domain = BoxDomain3D(
            dims=(5.0, 5.0, 6.0),
            boundary_type=BoundaryType.FINITE,
        )
        tube = CrossSection2D.hollow_tubular(outer_radius=0.85, inner_radius=0.45)
        fib = SweptShapedFiber3D(
            index=0,
            midpoint=(2.5, 2.5, 3.0),
            direction=(0.0, 0.0, 1.0),
            length=4.5,
            section=tube,
            waviness_amplitude_1=0.12,
            waviness_harmonics=1,
        )

        # Void lumen mode
        m_void = SweptShapedFiberMesher3D(mesh_name=str(tmp_path / "hollow_3d_void"))
        res_v = m_void.create_mesh(
            [fib],
            domain,
            mesh_size_factor=0.55,
            hollow_lumen_mode="void",
            void_surface_group=True,
        )
        rep_v = verify_3d_volume_mesh(
            res_v.msh_path, domain, inclusion_group_name="Fibers", check_periodicity=False
        )
        assert rep_v.passed
        assert rep_v.inverted_element_count == 0
        expected_fiber_vol = tube.area * fib.length
        expected_void_vol = tube.inner_area * fib.length
        assert math.isclose(rep_v.inclusion_volume, expected_fiber_vol, rel_tol=0.06)
        assert math.isclose(rep_v.void_volume, expected_void_vol, rel_tol=0.08)

        # Matrix lumen mode
        m_mat = SweptShapedFiberMesher3D(mesh_name=str(tmp_path / "hollow_3d_matrix"))
        res_m = m_mat.create_mesh(
            [fib],
            domain,
            mesh_size_factor=0.55,
            hollow_lumen_mode="matrix",
        )
        rep_m = verify_3d_volume_mesh(
            res_m.msh_path, domain, inclusion_group_name="Fibers", check_periodicity=False
        )
        assert rep_m.passed
        assert rep_m.inverted_element_count == 0
        assert math.isclose(rep_m.total_volume, domain.volume, rel_tol=1e-2)
        assert math.isclose(rep_m.inclusion_volume, expected_fiber_vol, rel_tol=0.06)

    def test_hollow_polygonal_outer_smooth_circular_inner_3d(self, tmp_path: Path):
        """Polygonal outer section with smooth circular inner lumen must loft cleanly in 3D."""
        domain = BoxDomain3D(dims=(5.0, 5.0, 6.0), boundary_type=BoundaryType.FINITE)
        rect_outer = CrossSection2D.rectangular(1.6, 1.2, corner_radius=0.0)
        hollow_rect = CrossSection2D.hollow_tubular(
            outer_radius=1.0, inner_radius=0.35, outer_section=rect_outer
        )
        assert hollow_rect.is_polygonal
        assert hollow_rect.inner_vertices is None

        fib = SweptShapedFiber3D(
            index=0,
            midpoint=(2.5, 2.5, 3.0),
            direction=(0.0, 0.0, 1.0),
            length=4.5,
            section=hollow_rect,
            total_twist=0.25 * math.pi,
        )
        mesher = SweptShapedFiberMesher3D(mesh_name=str(tmp_path / "hollow_rect_circ_3d"))
        res = mesher.create_mesh(
            [fib], domain, mesh_size_factor=0.55, hollow_lumen_mode="void"
        )
        rep = verify_3d_volume_mesh(
            res.msh_path, domain, inclusion_group_name="Fibers", check_periodicity=False
        )
        assert rep.passed
        assert rep.inverted_element_count == 0
        assert math.isclose(rep.inclusion_volume, hollow_rect.area * fib.length, rel_tol=0.06)
        assert math.isclose(rep.void_volume, hollow_rect.inner_area * fib.length, rel_tol=0.08)
