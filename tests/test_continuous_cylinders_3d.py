"""Tests for infinite-length (continuous) 3D deformable cylinders across
modeling, packing, conforming 3D meshing, and 3D visualization.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import pytest

from fiber_matrix import (
    BeamEndCondition,
    BoundaryType,
    BoxDomain3D,
    DeformableCylinder3D,
    DeformableCylinderRVE3D,
    draw_cylinders_3d,
    save_cylinders_figure_3d,
    verify_3d_volume_mesh,
    verify_cylinder_packing,
)


class TestContinuousCylinderModel:
    def test_continuous_flag_and_validation(self):
        cyl = DeformableCylinder3D(
            index=0,
            midpoint=[5.0, 5.0, 5.0],
            direction=[0.0, 0.0, 1.0],
            length=10.0,
            radius=0.5,
            continuous=True,
            end_condition=BeamEndCondition.PERIODIC,
        )
        assert cyl.continuous is True
        assert cyl.has_waviness is False
        assert cyl.arc_length() == pytest.approx(10.0, rel=1e-9)

        # Continuous cylinder cannot lie purely in the xy-plane (t_z == 0).
        with pytest.raises(ValueError, match="z"):
            DeformableCylinder3D(
                index=1,
                midpoint=[5.0, 5.0, 5.0],
                direction=[1.0, 0.0, 0.0],
                length=10.0,
                radius=0.5,
                continuous=True,
            )

    def test_periodic_waviness_is_c1_periodic_and_increases_arc_length(self):
        L = 12.0
        amp = 0.6
        cyl = DeformableCylinder3D(
            index=0,
            midpoint=[5.0, 5.0, 6.0],
            direction=[0.0, 0.0, 1.0],
            length=L,
            radius=0.5,
            end_condition=BeamEndCondition.PERIODIC,
            continuous=True,
            waviness_amplitude_1=amp,
            waviness_amplitude_2=0.3,
            waviness_phase_1=0.4,
            waviness_phase_2=1.2,
            waviness_harmonics=1,
        )
        assert cyl.has_waviness is True
        ends = cyl.get_centerline_points(np.array([0.0, L]))
        tans = cyl.get_centerline_tangents(np.array([0.0, L]))
        # Exact C1 periodicity across z = 0 <-> z = L
        assert np.allclose(ends[1] - ends[0], np.array([0.0, 0.0, L]), atol=1e-12)
        assert np.allclose(tans[1], tans[0], atol=1e-12)
        assert cyl.arc_length() > L
        assert cyl.max_curvature() > 0.0
        assert cyl.rms_tangent_misalignment_deg() > 0.0
        # Zero elastic deflection when unloaded
        assert cyl.max_deflection() == pytest.approx(0.0, abs=1e-15)
        assert cyl.bending_energy() == pytest.approx(0.0, abs=1e-15)

    def test_extended_centerline_periodic_continuation_matches_shift(self):
        L = 10.0
        cyl = DeformableCylinder3D(
            index=0,
            midpoint=[4.0, 4.0, 5.0],
            direction=[0.0, 0.0, 1.0],
            length=L,
            radius=0.5,
            end_condition=BeamEndCondition.PERIODIC,
            continuous=True,
            waviness_amplitude_1=0.5,
            waviness_phase_1=0.7,
        )
        # Apply a transverse contact load so elastic bending is also non-zero
        cyl.apply_point_load(0.35 * L, [0.5, -0.25, 0.0])
        cyl.solve_beam()
        assert cyl.max_deflection() > 0.0

        pad = 1.0
        pts_ext, tans_ext = cyl.get_extended_centerline_points_and_tangents(
            pad_length=pad, n_samples=41, z_periodic=True
        )
        assert pts_ext[0, 2] <= -0.99
        assert pts_ext[-1, 2] >= L + 0.99
        # Points at s = -pad and s = L - pad should differ by exactly (0, 0, L)
        p_minus = pts_ext[0]
        p_match = cyl.get_centerline_points(np.array([L - pad]))[0]
        assert np.allclose(p_match - p_minus, np.array([0.0, 0.0, L]), atol=1e-10)
        assert np.linalg.norm(tans_ext[0]) == pytest.approx(1.0, abs=1e-12)


class TestContinuousCylinderInitializationAndPacking:
    def test_initialize_with_fiber_length_inf_and_validation(self):
        rve_inf = DeformableCylinderRVE3D().initialize_box_rve(
            num_fibers=6,
            vf=0.25,
            avg_diam=1.0,
            fiber_length=math.inf,
            boundary_type=BoundaryType.PERIODIC,
            seed=11,
        )
        assert all(c.continuous for c in rve_inf.cylinders)
        assert all(
            c.beam.beam_1d.end_condition is BeamEndCondition.PERIODIC
            for c in rve_inf.cylinders
        )
        # Exact analytical VF for aligned continuous cylinders
        expected_vf = sum(math.pi * c.radius**2 * c.length for c in rve_inf.cylinders) / rve_inf.domain.volume
        assert expected_vf == pytest.approx(0.25, rel=1e-9)

        # Passing both continuous=True and a finite fiber_length is an error
        with pytest.raises(ValueError, match="fiber_length"):
            DeformableCylinderRVE3D().initialize_box_rve(
                num_fibers=4,
                vf=0.2,
                avg_diam=1.0,
                continuous=True,
                fiber_length=5.0,
            )

        # Non-commensurate explicit straight tilt on z-periodic box raises ValueError
        with pytest.raises(ValueError, match="periodic"):
            DeformableCylinderRVE3D().initialize_box_rve(
                num_fibers=2,
                vf=0.15,
                avg_diam=1.0,
                continuous=True,
                boundary_type=BoundaryType.PERIODIC,
                initial_orientations=[(math.radians(12.0), 0.0), (0.0, 0.0)],
            )

    def test_3d_periodic_aligned_continuous_fibers_pack_and_verify(self):
        rve = DeformableCylinderRVE3D().initialize_box_rve(
            num_fibers=10,
            vf=0.35,
            avg_diam=1.0,
            aspect_ratios=(1.0, 1.0, 1.2),
            continuous=True,
            boundary_type=BoundaryType.PERIODIC,
            seed=7,
        )
        res = rve.solve(min_spacing_ratio=0.05, iterations_max=400)
        assert res.converged
        assert res.volume_fraction == pytest.approx(0.35, rel=1e-3)

        report = verify_cylinder_packing(
            rve.cylinders, rve.domain, min_gap=0.05 * 1.0
        )
        assert report.passed, f"Verification failed: {report}"
        # Every cylinder must span from bottom to top
        for c in rve.cylinders:
            ends = c.get_centerline_points(np.array([0.0, c.length]))
            assert ends[0, 2] == pytest.approx(rve.domain.origin[2], abs=1e-9)
            assert ends[1, 2] == pytest.approx(rve.domain.max_corner[2], abs=1e-9)

    def test_straight_misaligned_continuous_fibers_xy_periodic_z_finite(self):
        btypes = {
            "x": BoundaryType.PERIODIC,
            "y": BoundaryType.PERIODIC,
            "z": BoundaryType.FINITE,
        }
        rve = DeformableCylinderRVE3D().initialize_box_rve(
            num_fibers=8,
            vf=0.22,
            avg_diam=1.5,
            aspect_ratios=(1.0, 1.0, 1.4),
            continuous=True,
            boundary_type=btypes,
            misalignment_std_deg=9.0,
            max_misalignment_deg=20.0,
            end_condition=BeamEndCondition.SIMPLY_SUPPORTED,
            seed=23,
        )
        assert all(c.continuous for c in rve.cylinders)
        assert all(not c.has_waviness for c in rve.cylinders)

        res = rve.solve(
            min_spacing_ratio=0.06,
            iterations_max=600,
            bending_relaxation=0.25,
            rigid_mobility=0.20,
        )
        assert res.converged
        assert res.mean_misalignment_deg > 1.0
        assert res.volume_fraction == pytest.approx(0.22, rel=0.05)

        report = verify_cylinder_packing(
            rve.cylinders, rve.domain, min_gap=0.06 * 1.5
        )
        assert report.passed, f"Verification failed: {report}"
        # Confirm continuous fibers span full z thickness flush with bottom/top
        for c in rve.cylinders:
            ends = c.get_centerline_points(np.array([0.0, c.length]))
            assert ends[0, 2] <= rve.domain.origin[2] + 1e-6
            assert ends[1, 2] >= rve.domain.max_corner[2] - 1e-6

    def test_3d_periodic_wavy_continuous_fibers_bend_and_stay_c1_periodic(self):
        rve = DeformableCylinderRVE3D().initialize_box_rve(
            num_fibers=8,
            vf=0.22,
            avg_diam=1.5,
            aspect_ratios=(1.0, 1.0, 1.5),
            continuous=True,
            boundary_type=BoundaryType.PERIODIC,
            misalignment_std_deg=8.0,
            max_misalignment_deg=18.0,
            num_elements=12,
            seed=31,
        )
        assert all(c.continuous for c in rve.cylinders)
        assert any(c.has_waviness for c in rve.cylinders)
        assert all(
            c.beam.beam_1d.end_condition is BeamEndCondition.PERIODIC
            for c in rve.cylinders
        )

        res = rve.solve(
            min_spacing_ratio=0.06,
            iterations_max=600,
            bending_relaxation=0.25,
            rigid_mobility=0.25,
        )
        assert res.converged
        assert res.mean_rms_tangent_misalignment_deg > 1.0

        report = verify_cylinder_packing(
            rve.cylinders, rve.domain, min_gap=0.06 * 1.5
        )
        assert report.passed, f"Verification failed: {report}"

        # Exact C1 periodicity across z = 0 <-> z = Lz even after Euler-Bernoulli deformation
        lz = float(rve.domain.dims[2])
        for c in rve.cylinders:
            ends = c.get_centerline_points(np.array([0.0, c.length]))
            tans = c.get_centerline_tangents(np.array([0.0, c.length]))
            assert np.allclose(ends[1] - ends[0], np.array([0.0, 0.0, lz]), atol=1e-9)
            assert np.allclose(tans[1], tans[0], atol=1e-9)

    def test_lattice_commensurate_tilted_continuous_fiber_3d_periodic(self):
        # Box (10, 10, 20), fiber along (10, 0, 20) wraps +1 cell in x per +1 cell in z
        rve = DeformableCylinderRVE3D().initialize_box_rve(
            num_fibers=2,
            vf=0.1,
            avg_diam=1.0,
            box_dims=(10.0, 10.0, 20.0),
            continuous=True,
            boundary_type=BoundaryType.PERIODIC,
            initial_orientations=[(10.0, 0.0, 20.0), (0.0, 0.0, 1.0)],
            initial_midpoints=[(2.5, 2.5, 10.0), (7.5, 7.5, 10.0)],
        )
        res = rve.solve(min_spacing_ratio=0.05, iterations_max=300)
        assert res.converged
        report = verify_cylinder_packing(rve.cylinders, rve.domain, min_gap=0.05)
        assert report.passed, f"Verification failed: {report}"

    def test_confined_lateral_walls_continuous_fibers(self):
        rve = DeformableCylinderRVE3D().initialize_box_rve(
            num_fibers=6,
            vf=0.18,
            avg_diam=1.0,
            aspect_ratios=(1.0, 1.0, 1.3),
            continuous=True,
            boundary_type=BoundaryType.FINITE,
            misalignment_std_deg=6.0,
            max_misalignment_deg=14.0,
            seed=41,
        )
        res = rve.solve(min_spacing_ratio=0.05, iterations_max=500)
        assert res.converged
        report = verify_cylinder_packing(rve.cylinders, rve.domain, min_gap=0.05)
        assert report.passed, f"Verification failed: {report}"

    def test_continuous_fibers_deform_via_beam_theory_under_contact(self):
        # Place two tilted continuous cylinders crossing right at mid-height
        # with rigid_mobility=0 so contact MUST be resolved by Euler-Bernoulli bending.
        domain = BoxDomain3D((10.0, 10.0, 12.0), boundary_type={"x": BoundaryType.PERIODIC, "y": BoundaryType.PERIODIC, "z": BoundaryType.FINITE})
        ang = math.radians(12.0)
        length = 12.0 / math.cos(ang)
        c0 = DeformableCylinder3D(
            index=0,
            midpoint=[5.0, 5.0, 6.0],
            direction=[math.sin(ang), 0.0, math.cos(ang)],
            length=length,
            radius=0.5,
            end_condition=BeamEndCondition.SIMPLY_SUPPORTED,
            continuous=True,
        )
        c1 = DeformableCylinder3D(
            index=1,
            midpoint=[5.0, 5.2, 6.0],
            direction=[-math.sin(ang), 0.0, math.cos(ang)],
            length=length,
            radius=0.5,
            end_condition=BeamEndCondition.SIMPLY_SUPPORTED,
            continuous=True,
        )
        rve = DeformableCylinderRVE3D()
        rve.domain = domain
        rve.cylinders = [c0, c1]

        res = rve.solve(min_spacing_ratio=0.05, rigid_mobility=0.0, iterations_max=500)
        assert res.converged
        assert res.max_deflection > 0.1
        assert res.total_bending_energy > 0.0
        report = verify_cylinder_packing(rve.cylinders, rve.domain, min_gap=0.05)
        assert report.passed, f"Verification failed: {report}"


class TestContinuousCylinderMeshingAndVisualization:
    def test_conforming_mesh_straight_misaligned_continuous_fibers_xy_periodic(self, tmp_path):
        btypes = {
            "x": BoundaryType.PERIODIC,
            "y": BoundaryType.PERIODIC,
            "z": BoundaryType.FINITE,
        }
        rve = DeformableCylinderRVE3D().initialize_box_rve(
            num_fibers=4,
            vf=0.20,
            avg_diam=1.5,
            aspect_ratios=(1.0, 1.0, 1.25),
            continuous=True,
            boundary_type=btypes,
            misalignment_std_deg=8.0,
            max_misalignment_deg=16.0,
            seed=17,
        )
        res = rve.solve(min_spacing_ratio=0.08, iterations_max=400)
        assert res.converged

        mesh_res = rve.create_mesh(
            mesh_name=str(tmp_path / "cont_misaligned"),
            mesh_size_factor=0.9,
            check_periodicity=True,
            surface_groups=True,
            interface_group=True,
            anchor_node_groups=True,
        )
        quality = verify_3d_volume_mesh(
            mesh_res.msh_path, rve.domain, check_periodicity=True
        )
        assert quality.passed, f"Mesh quality failed: {quality}"
        assert quality.conformal_interface
        assert quality.periodicity_passed
        assert quality.inverted_element_count == 0
        # Continuous fibers must pierce both bottom and top faces
        group_names = {name for _, name in quality.physical_groups}
        assert "Fibers_Bottom" in group_names
        assert "Fibers_Top" in group_names
        # Clipped volume fraction in mesh matches target continuous fiber VF
        assert quality.mesh_volume_fraction == pytest.approx(0.20, abs=0.02)

    def test_conforming_mesh_3d_periodic_wavy_continuous_fibers_xyz_periodic(self, tmp_path):
        rve = DeformableCylinderRVE3D().initialize_box_rve(
            num_fibers=4,
            vf=0.18,
            avg_diam=1.5,
            aspect_ratios=(1.0, 1.0, 1.4),
            continuous=True,
            boundary_type=BoundaryType.PERIODIC,
            misalignment_std_deg=7.0,
            max_misalignment_deg=14.0,
            num_elements=10,
            seed=29,
        )
        res = rve.solve(min_spacing_ratio=0.08, iterations_max=400)
        assert res.converged

        mesh_res = rve.create_mesh(
            mesh_name=str(tmp_path / "cont_wavy_xyz"),
            mesh_size_factor=0.95,
            check_periodicity=True,
            surface_groups=True,
            interface_group=True,
            anchor_node_groups=True,
        )
        quality = verify_3d_volume_mesh(
            mesh_res.msh_path, rve.domain, check_periodicity=True
        )
        assert quality.passed, f"Mesh quality failed: {quality}"
        assert quality.conformal_interface
        assert quality.periodicity_passed
        assert set(quality.periodic_max_discrepancies.keys()) == {"x", "y", "z"}
        group_names = {name for _, name in quality.physical_groups}
        assert "Fibers_Bottom" in group_names
        assert "Fibers_Top" in group_names
        assert quality.mesh_volume_fraction == pytest.approx(0.18, abs=0.025)

    def test_visualization_animation_and_viewer_for_continuous_fibers(self, tmp_path):
        btypes = {
            "x": BoundaryType.PERIODIC,
            "y": BoundaryType.PERIODIC,
            "z": BoundaryType.FINITE,
        }
        rve = DeformableCylinderRVE3D().initialize_box_rve(
            num_fibers=4,
            vf=0.20,
            avg_diam=1.5,
            aspect_ratios=(1.0, 1.0, 1.3),
            continuous=True,
            boundary_type=btypes,
            misalignment_std_deg=8.0,
            max_misalignment_deg=16.0,
            seed=13,
        )

        # Animation (verifies lightweight cloning preserves continuous & waviness fields)
        gif_path = tmp_path / "cont_relax.gif"
        res, out_gif = rve.animate(
            gif_path,
            solve_kwargs=dict(min_spacing_ratio=0.06, iterations_max=300),
            max_frames=8,
            duration_ms=100,
        )
        assert res.converged
        assert out_gif.is_file() and out_gif.stat().st_size > 1000
        with Image.open(out_gif) as img:
            assert img.format == "GIF"
            assert getattr(img, "n_frames", 1) >= 2

        # Static figure (both clipped and unclipped)
        png_path = save_cylinders_figure_3d(
            rve.cylinders,
            rve.domain,
            tmp_path / "cont_static.png",
            clip_to_domain=True,
            color_by="misalignment",
        )
        assert png_path.is_file() and png_path.stat().st_size > 1000

        fig, ax = draw_cylinders_3d(
            rve.cylinders, rve.domain, clip_to_domain=False, show_periodic_ghosts=True
        )
        plt.close(fig)

        # Interactive viewer
        viewer = rve.create_viewer(show=False)
        viewer.close()
