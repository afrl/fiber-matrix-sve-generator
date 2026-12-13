"""Comprehensive tests for 2D non-circular cross-sections, packing, and meshing (R2)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from fiber_matrix.generation.shaped_packing_2d import (
    ShapedFiber2D,
    ShapedFiberPackingSolver2D,
    ShapedFiberRVE2D,
    verify_shaped_packing_2d,
)
from fiber_matrix.meshing.shaped_mesher_2d import ShapedFiberMesher2D
from fiber_matrix.models.boundary import BoundaryType, LinearBoundary
from fiber_matrix.models.cross_section import (
    CrossSection2D,
    _polygon_second_moments,
    _polygon_signed_area_and_centroid,
)


def _make_rect_boundaries(w: float, h: float, btype: BoundaryType = BoundaryType.PERIODIC):
    pts = [
        np.array([0.0, 0.0]),
        np.array([w, 0.0]),
        np.array([w, h]),
        np.array([0.0, h]),
    ]
    bnds = []
    for i in range(4):
        b = LinearBoundary([pts[i], pts[(i + 1) % 4]], [i, (i + 1) % 4], btype)
        b.index = i
        bnds.append(b)
    if btype == BoundaryType.PERIODIC:
        bnds[0].pair, bnds[2].pair = bnds[2], bnds[0]
        bnds[1].pair, bnds[3].pair = bnds[3], bnds[1]
    return bnds


class TestCrossSection2D:
    def test_elliptical_exact_geometry_and_moments(self):
        a, b = 1.8, 0.9
        sec = CrossSection2D.elliptical(a, b, n_ctrl=24)
        assert sec.family == "elliptical"
        assert not sec.is_hollow
        assert not sec.is_polygonal
        assert math.isclose(sec.area, math.pi * a * b, rel_tol=1e-12)
        assert math.isclose(sec.bounding_radius, a, rel_tol=1e-4)
        assert math.isclose(sec.inscribed_radius, b, rel_tol=1e-4)

        ixx, iyy, ixy = sec.second_moments()
        assert math.isclose(ixx, 0.25 * math.pi * a * b**3, rel_tol=1e-12)
        assert math.isclose(iyy, 0.25 * math.pi * a**3 * b, rel_tol=1e-12)
        assert abs(ixy) < 1e-12

        i1, i2, alpha = sec.principal_moments()
        assert math.isclose(i1, iyy, rel_tol=1e-12)
        assert math.isclose(i2, ixx, rel_tol=1e-12)
        assert abs(alpha) < 1e-12
        assert math.isclose(i1 + i2, sec.polar_moment, rel_tol=1e-12)

    def test_kidney_and_bean_alias_nonconvex(self):
        sec = CrossSection2D.kidney(scale=1.0, indentation=0.35, elongation=1.4)
        bean = CrossSection2D.bean(scale=1.0, indentation=0.35, elongation=1.4)
        assert sec.family == "kidney"
        assert math.isclose(sec.area, bean.area, rel_tol=1e-12)

        poly = sec.sample_polygon(512)
        area_num, cent_num = _polygon_signed_area_and_centroid(poly)
        assert math.isclose(sec.area, area_num, rel_tol=1e-4)
        assert float(np.linalg.norm(cent_num)) < 1e-4

        # Verify genuinely non-convex (upper notch dips below tip y-coordinates)
        top_at_zero = float(np.max(poly[np.abs(poly[:, 0]) < 0.05, 1]))
        max_y = float(np.max(poly[:, 1]))
        assert max_y > top_at_zero + 0.1

    def test_trilobal_and_multilobal(self):
        tri = CrossSection2D.trilobal(base_radius=1.0, lobe_amplitude=0.25)
        assert tri.family == "multilobal"
        assert tri.rotational_symmetry_order == 3
        expected_area = math.pi * (1.0**2) * (1.0 + 0.5 * 0.25**2)
        assert math.isclose(tri.area, expected_area, rel_tol=1e-12)

        # 3-fold symmetry => I1 == I2
        i1, i2, _ = tri.principal_moments()
        assert math.isclose(i1, i2, rel_tol=1e-10)

        penta = CrossSection2D.multilobal(base_radius=0.8, num_lobes=5, lobe_amplitude=0.2)
        assert penta.rotational_symmetry_order == 5
        assert math.isclose(penta.area, math.pi * 0.64 * (1.0 + 0.5 * 0.04), rel_tol=1e-12)

    def test_polygonal_rectangular_and_rounded(self):
        rect = CrossSection2D.rectangular(2.4, 1.2, corner_radius=0.0)
        assert rect.family == "polygonal"
        assert rect.is_polygonal
        assert rect.rotational_symmetry_order == 2
        assert math.isclose(rect.area, 2.4 * 1.2, rel_tol=1e-12)
        ixx, iyy, ixy = rect.second_moments()
        assert math.isclose(ixx, 2.4 * (1.2**3) / 12.0, rel_tol=1e-12)
        assert math.isclose(iyy, (2.4**3) * 1.2 / 12.0, rel_tol=1e-12)
        assert abs(ixy) < 1e-12

        r = 0.2
        rrect = CrossSection2D.rectangular(2.4, 1.2, corner_radius=r)
        assert not rrect.is_polygonal
        expected_rounded_area = 2.4 * 1.2 - (4.0 - math.pi) * r * r
        assert math.isclose(rrect.area, expected_rounded_area, rel_tol=5e-3)

        reg_hex = CrossSection2D.regular_polygon(6, circumradius=1.0)
        assert reg_hex.rotational_symmetry_order == 6
        assert math.isclose(reg_hex.area, 1.5 * math.sqrt(3.0), rel_tol=1e-12)

    def test_hollow_tubular_circular_and_custom_outer(self):
        ro, ri = 1.2, 0.6
        tube = CrossSection2D.hollow_tubular(ro, ri)
        assert tube.family == "hollow_tubular"
        assert tube.is_hollow
        assert math.isclose(tube.outer_area, math.pi * ro**2, rel_tol=1e-12)
        assert math.isclose(tube.inner_area, math.pi * ri**2, rel_tol=1e-12)
        assert math.isclose(tube.area, math.pi * (ro**2 - ri**2), rel_tol=1e-12)
        i1, i2, _ = tube.principal_moments()
        assert math.isclose(i1, 0.25 * math.pi * (ro**4 - ri**4), rel_tol=1e-12)
        assert math.isclose(i2, i1, rel_tol=1e-12)
        assert tube.evaluate_inner(np.linspace(0.0, 1.0, 16, endpoint=False)) is not None

        # Wall thickness mode & custom outer section
        tube_wt = CrossSection2D.hollow_tubular(1.2, wall_thickness=0.6)
        assert math.isclose(tube_wt.area, tube.area, rel_tol=1e-12)

        ell_outer = CrossSection2D.elliptical(1.5, 1.0)
        hollow_ell = CrossSection2D.hollow_tubular(
            1.5, outer_section=ell_outer, wall_thickness=0.3
        )
        assert hollow_ell.is_hollow
        assert 0.0 < hollow_ell.area < ell_outer.area

    def test_fourier_and_scaling(self):
        sec = CrossSection2D.from_fourier(1.0, cos_coeffs=[0.0, 0.15, 0.08], sin_coeffs=[0.0, 0.05])
        assert sec.family == "fourier"
        expected_area = math.pi * (1.0 + 0.5 * (0.15**2 + 0.08**2 + 0.05**2))
        assert math.isclose(sec.area, expected_area, rel_tol=1e-10)

        scaled = sec.scaled(2.5)
        assert math.isclose(scaled.area, 6.25 * sec.area, rel_tol=1e-10)
        assert math.isclose(scaled.bounding_radius, 2.5 * sec.bounding_radius, rel_tol=1e-5)

        with pytest.raises(ValueError):
            CrossSection2D.from_fourier(1.0, cos_coeffs=[1.2])


class TestShapedPacking2D:
    def test_so2_torque_rotates_colliding_ellipses(self):
        """Verify that off-center non-circular contact produces non-zero SO(2) rotation."""
        bnds = _make_rect_boundaries(12.0, 12.0, BoundaryType.PERIODIC)
        ell = CrossSection2D.elliptical(2.0, 0.6)
        # Place two overlapping ellipses in an off-axis T-like configuration that creates torque
        f0 = ShapedFiber2D(0, [5.0, 6.0], angle=0.35, section=ell)
        f1 = ShapedFiber2D(1, [7.2, 6.4], angle=1.25, section=ell)
        init_angles = (f0.angle, f1.angle)

        solver = ShapedFiberPackingSolver2D()
        res = solver.solve([f0, f1], bnds, min_gap=0.05, max_iterations=400, seed=7)
        assert res.converged and res.passed

        angle_delta = abs(f0.angle - init_angles[0]) + abs(f1.angle - init_angles[1])
        assert angle_delta > 1e-3, "Expected SO(2) torque to rotate overlapping ellipses."

        report = verify_shaped_packing_2d([f0, f1], bnds, min_gap=0.05, n_pts=96)
        assert report.passed
        assert report.overlapping_pairs == 0
        assert report.edge_crossing_pairs == 0
        assert report.min_clearance >= 0.05 - 1e-3

    @pytest.mark.parametrize(
        "family_name,section",
        [
            ("elliptical", CrossSection2D.elliptical(1.4, 0.7)),
            ("kidney", CrossSection2D.kidney(scale=1.0, indentation=0.35, elongation=1.4)),
            ("trilobal", CrossSection2D.trilobal(base_radius=1.0, lobe_amplitude=0.25)),
            ("rectangular", CrossSection2D.rectangular(2.0, 1.0, corner_radius=0.0)),
            ("hollow_tubular", CrossSection2D.hollow_tubular(1.1, 0.55)),
        ],
    )
    def test_pack_and_mesh_all_five_families_periodic(
        self, tmp_path: Path, family_name: str, section: CrossSection2D
    ):
        rve = ShapedFiberRVE2D()
        target_vf = 0.32 if family_name != "hollow_tubular" else 0.25
        rve.initialize_rectangle_rve(
            num_fibers=8,
            section=section,
            vf=target_vf,
            boundary_type=BoundaryType.PERIODIC,
            seed=42,
        )
        min_gap = 0.08 * section.inscribed_radius
        pack_res = rve.solve(min_gap=min_gap, max_iterations=1000, seed=42)
        assert pack_res.converged, f"{family_name} packing failed to converge"
        assert pack_res.passed

        verify = rve.verify(min_gap=min_gap, n_pts=96)
        assert verify.passed, f"{family_name} verification failed: {verify}"
        assert verify.overlapping_pairs == 0
        assert verify.edge_crossing_pairs == 0
        assert math.isclose(verify.area_fraction, target_vf, rel_tol=1e-6)

        mesh_prefix = str(tmp_path / f"shaped_2d_{family_name}")
        mesh_res = rve.create_mesh(
            mesh_name=mesh_prefix,
            check_periodicity=True,
            hollow_lumen_mode="void",
        )
        assert Path(mesh_res.msh_path).exists()
        assert Path(mesh_res.vtk_path).exists()
        assert mesh_res.num_elements > 0
        assert mesh_res.inverted_element_count == 0
        assert mesh_res.min_element_area > 0.0
        assert mesh_res.periodicity_passed

        group_names = {name for dim, name in mesh_res.physical_groups if dim == 2}
        assert "Matrix" in group_names
        assert "Fibers" in group_names

        # Meshed fiber area fraction must match analytical solid fraction within <= 2% relative
        rel_vf_err = abs(mesh_res.area_fraction - target_vf) / target_vf
        assert rel_vf_err <= 0.02, (
            f"{family_name}: meshed VF {mesh_res.area_fraction:.5f} vs analytical "
            f"{target_vf:.5f} (rel err {rel_vf_err:.4%})"
        )

        # For hollow tubular in void mode, meshed total solid area = A_RVE - sum(A_inner)
        if section.is_hollow:
            expected_total = mesh_res.rve_area - sum(f.section.inner_area for f in rve.fibers)
            assert math.isclose(mesh_res.total_area, expected_total, rel_tol=0.02)
        else:
            assert math.isclose(mesh_res.total_area, mesh_res.rve_area, rel_tol=0.01)

    def test_hollow_tubular_matrix_lumen_mode(self, tmp_path: Path):
        sec = CrossSection2D.hollow_tubular(1.0, 0.5)
        rve = ShapedFiberRVE2D()
        rve.initialize_rectangle_rve(num_fibers=6, section=sec, vf=0.25, seed=11)
        pack_res = rve.solve(min_gap=0.05, seed=11)
        assert pack_res.converged and pack_res.passed

        mesh_res = rve.create_mesh(
            mesh_name=str(tmp_path / "hollow_matrix_lumen"),
            check_periodicity=True,
            hollow_lumen_mode="matrix",
        )
        assert mesh_res.inverted_element_count == 0
        assert mesh_res.periodicity_passed
        assert math.isclose(mesh_res.total_area, mesh_res.rve_area, rel_tol=0.01)
        assert abs(mesh_res.area_fraction - 0.25) / 0.25 <= 0.02

    def test_hexagonal_periodic_and_finite_wall_packing(self, tmp_path: Path):
        # Hexagonal periodic RVE with rounded rectangles
        sec_r = CrossSection2D.rectangular(1.6, 0.9, corner_radius=0.15)
        rve_hex = ShapedFiberRVE2D()
        rve_hex.initialize_hexagonal_rve(num_fibers=6, section=sec_r, vf=0.30, seed=19)
        res_hex = rve_hex.solve(min_gap=0.05, seed=19)
        assert res_hex.converged and res_hex.passed
        assert rve_hex.verify(min_gap=0.05).passed

        mesh_hex = rve_hex.create_mesh(
            mesh_name=str(tmp_path / "shaped_hex"),
            check_periodicity=True,
        )
        assert mesh_hex.inverted_element_count == 0
        assert mesh_hex.periodicity_passed
        assert abs(mesh_hex.area_fraction - 0.30) / 0.30 <= 0.02

        # Finite-wall RVE with mixed shapes
        mixed = [
            CrossSection2D.elliptical(1.2, 0.6),
            CrossSection2D.kidney(0.85, 0.35, 1.4),
            CrossSection2D.trilobal(0.85, 0.22),
            CrossSection2D.regular_polygon(5, 0.9),
        ]
        rve_fin = ShapedFiberRVE2D()
        rve_fin.initialize_rectangle_rve(
            sections=mixed, vf=0.25, boundary_type=BoundaryType.FINITE, seed=23
        )
        res_fin = rve_fin.solve(min_gap=0.05, seed=23)
        assert res_fin.converged and res_fin.passed
        ver_fin = rve_fin.verify(min_gap=0.05)
        assert ver_fin.passed
        assert ver_fin.max_boundary_violation <= 1e-4

    def test_hollow_polygonal_outer_smooth_circular_inner_2d(self, tmp_path: Path):
        """Sharp polygonal outer section with smooth circular inner lumen meshes cleanly in 2D."""
        rect_outer = CrossSection2D.rectangular(1.6, 1.2, corner_radius=0.0)
        hollow_rect = CrossSection2D.hollow_tubular(
            outer_radius=1.0, inner_radius=0.35, outer_section=rect_outer
        )
        assert hollow_rect.is_polygonal
        assert hollow_rect.inner_vertices is None

        rve = ShapedFiberRVE2D()
        rve.initialize_rectangle_rve(num_fibers=4, section=hollow_rect, vf=0.25, seed=31)
        pack_res = rve.solve(min_gap=0.06, seed=31)
        assert pack_res.converged and pack_res.passed

        mesh_res = rve.create_mesh(
            mesh_name=str(tmp_path / "hollow_rect_circ_2d"),
            check_periodicity=True,
            hollow_lumen_mode="void",
        )
        assert mesh_res.inverted_element_count == 0
        assert mesh_res.periodicity_passed
        assert abs(mesh_res.area_fraction - 0.25) / 0.25 <= 0.02
        expected_total = mesh_res.rve_area - sum(f.section.inner_area for f in rve.fibers)
        assert math.isclose(mesh_res.total_area, expected_total, rel_tol=0.02)
