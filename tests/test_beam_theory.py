import math
import numpy as np
import pytest

from fiber_matrix.models.beam import (
    BeamEndCondition,
    EulerBernoulliBeam1D,
    EulerBernoulliBeam3D,
    PointLoad1D,
    PointLoad3D,
)


def _rotation_matrix_from_axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    k = np.asarray(axis, dtype=np.float64)
    k = k / np.linalg.norm(k)
    K = np.array(
        [
            [0.0, -k[2], k[1]],
            [k[2], 0.0, -k[0]],
            [-k[1], k[0], 0.0],
        ],
        dtype=np.float64,
    )
    return np.eye(3) + math.sin(angle) * K + (1.0 - math.cos(angle)) * (K @ K)


class TestEulerBernoulliBeam1D:
    def test_cantilever_tip_point_load_analytical(self):
        L = 4.0
        EI = 12.5
        P = 3.2
        beam = EulerBernoulliBeam1D(
            length=L,
            EI=EI,
            num_elements=8,
            end_condition=BeamEndCondition.CANTILEVER,
        )
        u = beam.solve(point_loads=[PointLoad1D(L, P)])

        s_vals = np.linspace(0.0, L, 41)
        w = beam.evaluate_deflection(u, s_vals)
        theta = beam.evaluate_slope(u, s_vals)
        kappa = beam.evaluate_curvature(u, s_vals)

        w_exact = P * s_vals**2 * (3.0 * L - s_vals) / (6.0 * EI)
        theta_exact = P * s_vals * (2.0 * L - s_vals) / (2.0 * EI)
        kappa_exact = P * (L - s_vals) / EI

        np.testing.assert_allclose(w, w_exact, rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(theta, theta_exact, rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(kappa, kappa_exact, rtol=1e-9, atol=1e-12)

        assert math.isclose(w[-1], P * L**3 / (3.0 * EI), rel_tol=1e-10)
        assert math.isclose(theta[-1], P * L**2 / (2.0 * EI), rel_tol=1e-10)
        assert abs(w[0]) < 1e-14 and abs(theta[0]) < 1e-14

        energy = beam.bending_energy(u)
        assert math.isclose(energy, P**2 * L**3 / (6.0 * EI), rel_tol=1e-10)

    def test_cantilever_uniform_distributed_load_analytical(self):
        L = 5.0
        EI = 20.0
        q = 2.4
        beam = EulerBernoulliBeam1D(
            length=L,
            EI=EI,
            num_elements=40,
            end_condition=BeamEndCondition.CANTILEVER,
        )
        u = beam.solve(distributed_load=q)

        w_tip_exact = q * L**4 / (8.0 * EI)
        tip_s = np.array([0.0, L])
        w_ends = beam.evaluate_deflection(u, tip_s)
        theta_ends = beam.evaluate_slope(u, tip_s)
        assert abs(w_ends[0]) < 1e-14 and abs(theta_ends[0]) < 1e-14
        assert math.isclose(w_ends[1], w_tip_exact, rel_tol=1e-9)
        assert math.isclose(theta_ends[1], q * L**3 / (6.0 * EI), rel_tol=1e-9)

        # Nodal deflections are exact to machine precision (superconvergence of Hermite FEM)
        s_nodes = np.linspace(0.0, L, 41)
        w_nodes_exact = (
            q * s_nodes**2 * (6.0 * L**2 - 4.0 * L * s_nodes + s_nodes**2) / (24.0 * EI)
        )
        np.testing.assert_allclose(
            beam.evaluate_deflection(u, s_nodes), w_nodes_exact, rtol=1e-10, atol=1e-12
        )

        # Non-nodal interior profile matches quartic solution within O(h^4) bound (< 1e-7 * w_tip)
        s_vals = np.linspace(0.0, L, 81)
        w_exact = q * s_vals**2 * (6.0 * L**2 - 4.0 * L * s_vals + s_vals**2) / (24.0 * EI)
        np.testing.assert_allclose(
            beam.evaluate_deflection(u, s_vals),
            w_exact,
            rtol=1e-6,
            atol=1e-7 * w_tip_exact,
        )

        # Bending strain energy: q^2 L^5 / (40 EI)
        assert math.isclose(
            beam.bending_energy(u), q**2 * L**5 / (40.0 * EI), rel_tol=1e-6
        )

    def test_simply_supported_midspan_point_load_analytical(self):
        L = 6.0
        EI = 15.0
        P = 4.5
        beam = EulerBernoulliBeam1D(
            length=L,
            EI=EI,
            num_elements=10,
            end_condition=BeamEndCondition.SIMPLY_SUPPORTED,
        )
        u = beam.solve(point_loads=[PointLoad1D(0.5 * L, P)])

        s_check = np.array([0.0, 0.5 * L, L])
        w = beam.evaluate_deflection(u, s_check)
        theta = beam.evaluate_slope(u, s_check)

        assert abs(w[0]) < 1e-14 and abs(w[2]) < 1e-14
        assert math.isclose(w[1], P * L**3 / (48.0 * EI), rel_tol=1e-10)
        assert math.isclose(theta[0], P * L**2 / (16.0 * EI), rel_tol=1e-10)
        assert abs(theta[1]) < 1e-12
        assert math.isclose(theta[2], -P * L**2 / (16.0 * EI), rel_tol=1e-10)
        assert math.isclose(
            beam.bending_energy(u), P**2 * L**3 / (96.0 * EI), rel_tol=1e-10
        )

    def test_simply_supported_off_center_point_load_analytical(self):
        L = 10.0
        EI = 25.0
        P = 7.0
        a = 3.0  # nodal load at node 3 for num_elements=10
        b = L - a
        beam = EulerBernoulliBeam1D(
            length=L,
            EI=EI,
            num_elements=10,
            end_condition=BeamEndCondition.SIMPLY_SUPPORTED,
        )
        u = beam.solve(point_loads=[PointLoad1D(a, P)])

        # Evaluate at both load location and non-nodal interior points
        s_vals = np.array([0.0, 0.73, 1.85, a, 4.42, 7.61, L])
        w = beam.evaluate_deflection(u, s_vals)

        w_exact = np.where(
            s_vals <= a,
            P * b * s_vals * (L**2 - b**2 - s_vals**2) / (6.0 * EI * L),
            P * a * (L - s_vals) * (L**2 - a**2 - (L - s_vals) ** 2) / (6.0 * EI * L),
        )
        np.testing.assert_allclose(w, w_exact, rtol=1e-9, atol=1e-12)
        assert math.isclose(w[3], P * a**2 * b**2 / (3.0 * EI * L), rel_tol=1e-10)

        # Also test non-nodal load location with consistent Hermite point-load assembly
        a_non_nodal = 3.73
        b_non_nodal = L - a_non_nodal
        beam_fine = EulerBernoulliBeam1D(
            length=L,
            EI=EI,
            num_elements=40,
            end_condition=BeamEndCondition.SIMPLY_SUPPORTED,
        )
        u_fine = beam_fine.solve(point_loads=[PointLoad1D(a_non_nodal, P)])
        w_at_a = float(beam_fine.evaluate_deflection(u_fine, np.array([a_non_nodal]))[0])
        assert math.isclose(
            w_at_a, P * a_non_nodal**2 * b_non_nodal**2 / (3.0 * EI * L), rel_tol=1e-4
        )

    def test_simply_supported_uniform_distributed_load_analytical(self):
        L = 8.0
        EI = 18.0
        q = 1.5
        beam = EulerBernoulliBeam1D(
            length=L,
            EI=EI,
            num_elements=40,
            end_condition=BeamEndCondition.SIMPLY_SUPPORTED,
        )
        u = beam.solve(distributed_load=q)

        w_mid = float(beam.evaluate_deflection(u, np.array([0.5 * L]))[0])
        theta_ends = beam.evaluate_slope(u, np.array([0.0, 0.5 * L, L]))

        assert math.isclose(w_mid, 5.0 * q * L**4 / (384.0 * EI), rel_tol=1e-9)
        assert math.isclose(theta_ends[0], q * L**3 / (24.0 * EI), rel_tol=1e-9)
        assert abs(theta_ends[1]) < 1e-12
        assert math.isclose(theta_ends[2], -q * L**3 / (24.0 * EI), rel_tol=1e-9)
        assert math.isclose(
            beam.bending_energy(u), q**2 * L**5 / (240.0 * EI), rel_tol=1e-6
        )

    def test_clamped_clamped_midspan_point_load_analytical(self):
        L = 5.0
        EI = 9.0
        P = 6.0
        beam = EulerBernoulliBeam1D(
            length=L,
            EI=EI,
            num_elements=10,
            end_condition=BeamEndCondition.CLAMPED_CLAMPED,
        )
        u = beam.solve(point_loads=[PointLoad1D(0.5 * L, P)])

        s_check = np.array([0.0, 0.5 * L, L])
        w = beam.evaluate_deflection(u, s_check)
        theta = beam.evaluate_slope(u, s_check)

        assert abs(w[0]) < 1e-14 and abs(w[2]) < 1e-14
        assert abs(theta[0]) < 1e-14 and abs(theta[2]) < 1e-14
        assert abs(theta[1]) < 1e-12
        assert math.isclose(w[1], P * L**3 / (192.0 * EI), rel_tol=1e-10)
        assert math.isclose(
            beam.bending_energy(u), P**2 * L**3 / (384.0 * EI), rel_tol=1e-10
        )

    def test_clamped_clamped_uniform_distributed_load_analytical(self):
        L = 4.0
        EI = 10.0
        q = 3.0
        beam = EulerBernoulliBeam1D(
            length=L,
            EI=EI,
            num_elements=40,
            end_condition=BeamEndCondition.CLAMPED_CLAMPED,
        )
        u = beam.solve(distributed_load=q)

        w_mid = float(beam.evaluate_deflection(u, np.array([0.5 * L]))[0])
        theta_ends = beam.evaluate_slope(u, np.array([0.0, L]))
        assert abs(theta_ends[0]) < 1e-14 and abs(theta_ends[1]) < 1e-14
        assert math.isclose(w_mid, q * L**4 / (384.0 * EI), rel_tol=1e-9)
        assert math.isclose(
            beam.bending_energy(u), q**2 * L**5 / (1440.0 * EI), rel_tol=1e-6
        )

    def test_periodic_beam_zero_and_positive_foundation(self):
        L = 8.0
        EI = 16.0
        P = 4.0

        # 1. kw = 0 with self-equilibrating opposite loads at L/4 and 3L/4
        beam_zero_kw = EulerBernoulliBeam1D(
            length=L,
            EI=EI,
            num_elements=16,
            end_condition=BeamEndCondition.PERIODIC,
            foundation_stiffness=0.0,
        )
        u = beam_zero_kw.solve(
            point_loads=[PointLoad1D(0.25 * L, P), PointLoad1D(0.75 * L, -P)]
        )
        w_ends = beam_zero_kw.evaluate_deflection(u, np.array([0.0, L]))
        theta_ends = beam_zero_kw.evaluate_slope(u, np.array([0.0, L]))
        assert math.isclose(w_ends[0], w_ends[1], rel_tol=1e-12, abs_tol=1e-12)
        assert math.isclose(theta_ends[0], theta_ends[1], rel_tol=1e-12, abs_tol=1e-12)

        # Exact closed-form deflection for opposite quarter-span loads: +/- P L^3 / (384 EI)
        w_q = beam_zero_kw.evaluate_deflection(u, np.array([0.25 * L, 0.75 * L]))
        expected_q = P * L**3 / (384.0 * EI)
        assert math.isclose(w_q[0], expected_q, rel_tol=1e-9)
        assert math.isclose(w_q[1], -expected_q, rel_tol=1e-9)

        # Zero-mean deflection
        s_grid = np.linspace(0.0, L, 401)
        integral_mean = float(
            np.trapezoid(beam_zero_kw.evaluate_deflection(u, s_grid), s_grid) / L
        )
        assert abs(integral_mean) < 1e-10

        # Single net point load on kw=0 periodic beam still solves cleanly via orthogonal projection
        u_single = beam_zero_kw.solve(point_loads=[PointLoad1D(0.5 * L, P)])
        w_s_ends = beam_zero_kw.evaluate_deflection(u_single, np.array([0.0, 0.5 * L, L]))
        assert math.isclose(w_s_ends[0], w_s_ends[2], rel_tol=1e-12, abs_tol=1e-12)
        assert w_s_ends[1] > w_s_ends[0]
        # Mean nodal deflection across unique periodic nodes is zero
        nodal_u = u_single[0 : 2 * 16 : 2]
        assert abs(float(np.mean(nodal_u))) < 1e-11

        # 2. kw > 0 with uniform distributed load q -> exact constant u(s) = q / kw
        kw = 5.0
        q = 2.5
        beam_pos_kw = EulerBernoulliBeam1D(
            length=L,
            EI=EI,
            num_elements=12,
            end_condition=BeamEndCondition.PERIODIC,
            foundation_stiffness=kw,
        )
        u_unif = beam_pos_kw.solve(distributed_load=q)
        s_sample = np.linspace(0.0, L, 25)
        np.testing.assert_allclose(
            beam_pos_kw.evaluate_deflection(u_unif, s_sample),
            np.full_like(s_sample, q / kw),
            rtol=1e-10,
            atol=1e-12,
        )
        assert abs(beam_pos_kw.bending_energy(u_unif)) < 1e-12

    def test_free_elastic_beam_uniform_load_and_validation(self):
        L = 6.0
        EI = 12.0
        kw = 3.5
        q = 4.2

        # Must reject foundation_stiffness == 0
        with pytest.raises(ValueError):
            EulerBernoulliBeam1D(
                length=L,
                EI=EI,
                num_elements=10,
                end_condition=BeamEndCondition.FREE_ELASTIC,
                foundation_stiffness=0.0,
            )

        beam = EulerBernoulliBeam1D(
            length=L,
            EI=EI,
            num_elements=12,
            end_condition=BeamEndCondition.FREE_ELASTIC,
            foundation_stiffness=kw,
        )
        u = beam.solve(distributed_load=q)
        s_vals = np.linspace(0.0, L, 31)
        np.testing.assert_allclose(
            beam.evaluate_deflection(u, s_vals),
            np.full_like(s_vals, q / kw),
            rtol=1e-10,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            beam.evaluate_slope(u, s_vals), np.zeros_like(s_vals), atol=1e-11
        )
        assert abs(beam.bending_energy(u)) < 1e-12

        # Midspan point load: symmetric profile and exact global force balance int(kw * u) == P
        P = 2.0
        u_pt = beam.solve(point_loads=[PointLoad1D(0.5 * L, P)])
        w_pt = beam.evaluate_deflection(u_pt, s_vals)
        np.testing.assert_allclose(w_pt, w_pt[::-1], rtol=1e-10, atol=1e-12)
        s_fine = np.linspace(0.0, L, 401)
        reaction = float(np.trapezoid(kw * beam.evaluate_deflection(u_pt, s_fine), s_fine))
        assert math.isclose(reaction, P, rel_tol=1e-5)

    def test_local_compliance_matches_unit_point_load_deflection(self):
        L = 4.0
        EI = 10.0
        cases = [
            (BeamEndCondition.CANTILEVER, 0.0, L, L**3 / (3.0 * EI)),
            (BeamEndCondition.SIMPLY_SUPPORTED, 0.0, 0.5 * L, L**3 / (48.0 * EI)),
            (BeamEndCondition.CLAMPED_CLAMPED, 0.0, 0.5 * L, L**3 / (192.0 * EI)),
            (BeamEndCondition.FREE_ELASTIC, 2.0, 0.5 * L, None),
        ]
        for end_cond, kw, s_test, expected in cases:
            beam = EulerBernoulliBeam1D(
                length=L,
                EI=EI,
                num_elements=10,
                end_condition=end_cond,
                foundation_stiffness=kw,
            )
            c_val = beam.local_compliance(s_test)
            u_unit = beam.solve(point_loads=[PointLoad1D(s_test, 1.0)])
            w_unit = float(beam.evaluate_deflection(u_unit, np.array([s_test]))[0])
            assert math.isclose(c_val, w_unit, rel_tol=1e-9, abs_tol=1e-12)
            if expected is not None:
                assert math.isclose(c_val, expected, rel_tol=1e-9)

        # Support compliance is zero at clamped/pinned ends
        beam_ss = EulerBernoulliBeam1D(
            length=L, EI=EI, num_elements=10, end_condition=BeamEndCondition.SIMPLY_SUPPORTED
        )
        assert abs(beam_ss.local_compliance(0.0)) < 1e-14
        assert abs(beam_ss.local_compliance(L)) < 1e-14

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"length": 0.0, "EI": 1.0},
            {"length": -2.0, "EI": 1.0},
            {"length": float("nan"), "EI": 1.0},
            {"length": 2.0, "EI": 0.0},
            {"length": 2.0, "EI": -5.0},
            {"length": 2.0, "EI": float("inf")},
            {"length": 2.0, "EI": 1.0, "num_elements": 1},
            {"length": 2.0, "EI": 1.0, "num_elements": 0},
            {"length": 2.0, "EI": 1.0, "foundation_stiffness": -1.0},
            {
                "length": 2.0,
                "EI": 1.0,
                "end_condition": BeamEndCondition.FREE_ELASTIC,
                "foundation_stiffness": 0.0,
            },
        ],
    )
    def test_invalid_parameters_raise_value_error(self, kwargs):
        with pytest.raises(ValueError):
            EulerBernoulliBeam1D(**kwargs)


class TestEulerBernoulliBeam3D:
    def test_oblique_dual_axis_superposition_and_zero_axial_deflection(self):
        L = 6.0
        radius = 0.5
        E = 100.0
        direction = np.array([1.0, -2.0, 2.0]) / 3.0

        beam = EulerBernoulliBeam3D(
            length=L,
            radius=radius,
            youngs_modulus=E,
            direction=direction,
            num_elements=12,
            end_condition=BeamEndCondition.SIMPLY_SUPPORTED,
        )
        expected_EI = E * math.pi * radius**4 / 4.0
        assert math.isclose(beam.EI, expected_EI, rel_tol=1e-12)

        # Orthonormal frame check
        np.testing.assert_allclose(np.linalg.norm(beam.e1), 1.0, atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(beam.e2), 1.0, atol=1e-12)
        np.testing.assert_allclose(beam.t, direction, atol=1e-12)
        assert abs(float(np.dot(beam.e1, beam.e2))) < 1e-12
        assert abs(float(np.dot(beam.e1, beam.t))) < 1e-12
        assert abs(float(np.dot(beam.e2, beam.t))) < 1e-12

        # Oblique 3D load with both transverse components + non-zero axial component
        P1, P2, P_axial = 2.5, -1.75, 9.0
        force_3d = P1 * beam.e1 + P2 * beam.e2 + P_axial * beam.t
        u1, u2 = beam.solve(point_loads=[PointLoad3D(0.5 * L, force_3d)])

        s_vals = np.linspace(0.0, L, 25)
        disp = beam.evaluate_displacement(u1, u2, s_vals)
        assert disp.shape == (25, 3)

        # Axial component must be identically zero
        axial_disp = disp @ beam.t
        np.testing.assert_allclose(axial_disp, np.zeros_like(axial_disp), atol=1e-12)

        # Midspan transverse deflection matches exact superposition along e1 and e2
        mid_disp = beam.evaluate_displacement(u1, u2, np.array([0.5 * L]))[0]
        expected_mid = (P1 * beam.e1 + P2 * beam.e2) * L**3 / (48.0 * expected_EI)
        np.testing.assert_allclose(mid_disp, expected_mid, rtol=1e-9, atol=1e-12)

        # Total bending energy equals sum of independent transverse energies
        expected_energy = (P1**2 + P2**2) * L**3 / (96.0 * expected_EI)
        assert math.isclose(beam.bending_energy(u1, u2), expected_energy, rel_tol=1e-9)

        # Curvature at midspan for simply supported point load: M / EI = (P_trans * L / 4) / EI
        kappa_mid = float(beam.evaluate_curvature(u1, u2, np.array([0.5 * L]))[0])
        p_trans = math.hypot(P1, P2)
        assert math.isclose(kappa_mid, p_trans * L / (4.0 * expected_EI), rel_tol=1e-9)

    def test_frame_rotation_invariance_and_cubic_quartic_scaling(self):
        L = 5.0
        radius = 0.4
        E = 50.0
        t0 = np.array([0.0, 0.0, 1.0])
        F0 = np.array([3.0, -2.0, 1.5])  # includes axial component along z

        beam0 = EulerBernoulliBeam3D(
            length=L,
            radius=radius,
            youngs_modulus=E,
            direction=t0,
            num_elements=10,
            end_condition=BeamEndCondition.CANTILEVER,
        )
        u1_0, u2_0 = beam0.solve(point_loads=[PointLoad3D(L, F0)])
        s_vals = np.linspace(0.0, L, 21)
        disp0 = beam0.evaluate_displacement(u1_0, u2_0, s_vals)
        kappa0 = beam0.evaluate_curvature(u1_0, u2_0, s_vals)
        energy0 = beam0.bending_energy(u1_0, u2_0)

        # Rotate both beam axis and 3D load by an arbitrary SO(3) rotation
        R = _rotation_matrix_from_axis_angle(np.array([1.0, 2.0, -0.5]), 1.13)
        beam_rot = EulerBernoulliBeam3D(
            length=L,
            radius=radius,
            youngs_modulus=E,
            direction=R @ t0,
            num_elements=10,
            end_condition=BeamEndCondition.CANTILEVER,
        )
        u1_r, u2_r = beam_rot.solve(point_loads=[PointLoad3D(L, R @ F0)])
        disp_r = beam_rot.evaluate_displacement(u1_r, u2_r, s_vals)
        kappa_r = beam_rot.evaluate_curvature(u1_r, u2_r, s_vals)
        energy_r = beam_rot.bending_energy(u1_r, u2_r)

        np.testing.assert_allclose(disp_r, disp0 @ R.T, rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(kappa_r, kappa0, rtol=1e-9, atol=1e-12)
        assert math.isclose(energy_r, energy0, rel_tol=1e-9)

        # Deflection scales strictly as L^3 / (E * r^4)
        base_tip = float(np.linalg.norm(disp0[-1]))
        for L_mul, E_mul, r_mul in [(2.0, 1.0, 1.0), (1.0, 3.0, 1.0), (1.0, 1.0, 2.0), (1.5, 2.5, 0.5)]:
            b_scaled = EulerBernoulliBeam3D(
                length=L * L_mul,
                radius=radius * r_mul,
                youngs_modulus=E * E_mul,
                direction=t0,
                num_elements=10,
                end_condition=BeamEndCondition.CANTILEVER,
            )
            su1, su2 = b_scaled.solve(point_loads=[PointLoad3D(L * L_mul, F0)])
            tip_disp = float(
                np.linalg.norm(
                    b_scaled.evaluate_displacement(su1, su2, np.array([L * L_mul]))[0]
                )
            )
            expected_ratio = (L_mul**3) / (E_mul * (r_mul**4))
            assert math.isclose(tip_disp / base_tip, expected_ratio, rel_tol=1e-9)
