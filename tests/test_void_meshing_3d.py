"""Integration tests for conforming 3D void subtraction meshing, perforated
periodicity, corner-engulfing anchor fallback, extruded FiberRVE 3D voids,
and 3D void visualization/animation/viewer.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from fiber_matrix import (
    BoundaryType,
    DeformableCylinderRVE3D,
    FiberRVE,
    RigidNURBSPackingRVE3D,
    VoidPackingRVE3D,
    VoidShapeDescriptor,
    create_mesh_viewer_3d,
    create_void_viewer_3d,
    draw_cylinders_3d,
    draw_mesh_3d,
    draw_nurbs_particles_3d,
    draw_voids_3d,
    load_3d_mesh_for_plotting,
    save_mesh_figure_3d,
    save_voids_figure_3d,
    verify_3d_volume_mesh,
)


class TestConformingVoidMeshing3D:
    def test_pure_matrix_periodic_void_meshing_and_corner_anchor_fallback(self, tmp_path):
        rve = VoidPackingRVE3D()
        rve.initialize_box_rve(
            num_voids=3,
            void_vf=0.12,
            boundary_type=BoundaryType.PERIODIC,
            # Put void 0 directly at (0, 0, 0) so all 8 box corners are cut away!
            initial_positions=[[0.0, 0.0, 0.0], [3.2, 3.1, 3.0], [1.8, 4.2, 2.2]],
            allow_void_overlap=True,
            seed=15,
        )
        rve.solve()

        m_res = rve.create_mesh(
            str(tmp_path / "porous_corner"),
            mesh_size_factor=0.80,
            check_periodicity=True,
            surface_groups=True,
            composite_surface_groups=True,
            anchor_node_groups=True,
            void_surface_group=True,
        )
        q = verify_3d_volume_mesh(m_res.msh_path, rve.domain, check_periodicity=True)
        assert q.passed and q.periodicity_passed
        assert q.void_surface_face_count > 0
        assert abs((m_res.total_volume + m_res.void_volume) - rve.domain.volume) < 1e-6 * rve.domain.volume
        assert abs(m_res.void_volume_fraction - 0.12) < 0.025

        pg_names = {name for _, name in m_res.physical_groups}
        assert {"Matrix", "VoidSurface", "anchor_xyz", "anchor_yz", "anchor_z"}.issubset(pg_names)

    def test_continuous_cylinders_with_overlapping_periodic_voids(self, tmp_path):
        rve = DeformableCylinderRVE3D()
        rve.initialize_box_rve(
            num_fibers=4,
            vf=0.20,
            avg_diam=2.0,
            continuous=True,
            boundary_type=BoundaryType.PERIODIC,
            misalignment_std_deg=5.0,
            seed=11,
        )
        rve.solve(min_spacing_ratio=0.06)

        # Place one void overlapping cylinder 0 on a periodic boundary and one in interior
        p0 = rve.cylinders[0].midpoint.copy()
        p0[0] = float(rve.domain.origin[0])  # straddles x-periodic boundary & fiber!
        rve.insert_voids(
            num_voids=2,
            void_vf=0.09,
            initial_positions=[p0, rve.domain.center.copy()],
            allow_void_overlap=True,
            seed=41,
        )

        m_res = rve.create_mesh(
            str(tmp_path / "cyl_voids"),
            mesh_size_factor=0.85,
            check_periodicity=True,
            surface_groups=True,
            interface_group=True,
            anchor_node_groups=True,
            void_surface_group=True,
        )
        q = verify_3d_volume_mesh(m_res.msh_path, rve.domain, check_periodicity=True)
        assert q.passed and q.conformal_interface and q.periodicity_passed
        # Voids subtract ONLY from the Matrix — fibers stay intact while matrix decreases
        assert abs(m_res.effective_inclusion_vf - 0.20) < 0.015
        assert m_res.void_volume_fraction > 0.05
        assert m_res.effective_matrix_vf < 0.76
        assert max(q.periodic_max_discrepancies.values()) < 1e-5 * float(np.linalg.norm(rve.domain.dims))

    def test_nurbs_particles_with_coalescing_voids_and_nonuniform_sizing(self, tmp_path):
        rve = RigidNURBSPackingRVE3D()
        rve.initialize_box_rve(
            num_particles=3,
            vf=0.14,
            boundary_type={
                "x": BoundaryType.PERIODIC,
                "y": BoundaryType.SYMMETRIC,
                "z": BoundaryType.FINITE,
            },
            seed=7,
        )
        rve.solve(min_spacing_ratio=0.05)

        rve.insert_voids(
            num_voids=3,
            void_vf=0.08,
            allow_void_overlap=True,
            wall_clearance=None,
            mirror_across_symmetric=True,
            seed=29,
        )

        m_res = rve.create_mesh(
            str(tmp_path / "nurbs_voids_nonunif"),
            check_periodicity=True,
            surface_groups=True,
            anchor_node_groups=True,
            void_surface_group=True,
            mirror_across_symmetric=True,
            uniform_mesh=False,
            particle_mesh_size=0.45,
            void_mesh_size=0.45,
            matrix_mesh_size=0.95,
            boundary_mesh_size=0.55,
        )
        q = verify_3d_volume_mesh(m_res.msh_path, rve.domain, check_periodicity=True)
        assert q.passed and q.periodicity_passed
        assert q.void_surface_face_count > 0
        # Particles remain intact; voids carve matrix only
        assert abs(m_res.effective_inclusion_vf - 0.14) < 0.015

    def test_extruded_fiber_rve_3d_with_voids_rect_and_hexagonal(self, tmp_path):
        # 1. Rectangular extruded FiberRVE + voids (verify recombine_prisms=True raises)
        rect_rve = FiberRVE()
        rect_rve.initialize_rectangle_rve(
            num_fibers=4, vf=0.35, avg_diam=4.0, boundary_type=BoundaryType.PERIODIC
        )
        rect_rve.solve_fiber_locations(min_spacing_ratio=0.08)
        lz = rect_rve.rve_dims[0]
        rect_rve.insert_voids_3d(
            num_voids=2, thickness=lz, void_vf=0.08, periodic_z=True, seed=18
        )

        with pytest.raises(ValueError, match="recombine_prisms=True"):
            rect_rve.create_3d_mesh(
                str(tmp_path / "bad_prisms"),
                thickness=lz,
                recombine_prisms=True,
            )

        m_rect = rect_rve.create_3d_mesh(
            str(tmp_path / "rect_extruded_voids"),
            thickness=lz,
            mesh_size_factor=0.9,
            check_periodicity=True,
            periodic_z=True,
            surface_groups=True,
            anchor_node_groups=True,
            void_surface_group=True,
            recombine_prisms=False,
        )
        q_rect = verify_3d_volume_mesh(
            m_rect.msh_path, rect_rve.voids_3d_domain, check_periodicity=True
        )
        assert q_rect.passed and q_rect.periodicity_passed
        assert abs(m_rect.void_volume_fraction - 0.08) < 0.025
        assert abs(m_rect.effective_inclusion_vf - 0.35) < 0.015

        # 2. Regular hexagonal 3-axis periodic extruded FiberRVE + voids
        hex_rve = FiberRVE()
        hex_rve.initialize_hexagonal_rve(
            num_fibers=4, vf=0.35, avg_diam=4.0, boundary_type=BoundaryType.PERIODIC
        )
        hex_rve.solve_fiber_locations(min_spacing_ratio=0.08)
        hz = hex_rve.rve_dims[0] * 1.4
        hex_rve.insert_voids_3d(
            num_voids=2, thickness=hz, void_vf=0.07, periodic_z=True, seed=25
        )
        m_hex = hex_rve.create_3d_mesh(
            str(tmp_path / "hex_extruded_voids"),
            thickness=hz,
            mesh_size_factor=0.9,
            check_periodicity=True,
            periodic_z=True,
            anchor_node_groups=True,
            void_surface_group=True,
        )
        q_hex = verify_3d_volume_mesh(
            m_hex.msh_path, hex_rve.voids_3d_domain, check_periodicity=True
        )
        assert q_hex.passed and q_hex.periodicity_passed
        assert set(q_hex.periodic_max_discrepancies.keys()) == {
            "edge_0",
            "edge_1",
            "edge_2",
            "z",
        }


class TestVoidVisualizationAndViewer3D:
    def test_void_plotting_animation_and_interactive_viewers(self, tmp_path):
        try:
            # 1. Standalone VoidPackingRVE3D animation, plot, mesh, and viewer
            v_rve = VoidPackingRVE3D()
            v_rve.initialize_box_rve(
                num_voids=3,
                void_vf=0.10,
                shape_descriptors=[
                    VoidShapeDescriptor.spherical_pore(1.0, seed=1),
                    VoidShapeDescriptor.inter_fiber_tubular(1.0, seed=2),
                    VoidShapeDescriptor.inter_ply_pancake(1.0, seed=3),
                ],
                seed=12,
            )
            res, gif_path = v_rve.animate(tmp_path / "voids.gif", max_frames=4)
            assert res.converged and gif_path.is_file() and gif_path.stat().st_size > 1000

            fig_v, _ = draw_voids_3d(v_rve.voids, v_rve.domain, color_by="sphericity")
            plt.close(fig_v)
            png_v = save_voids_figure_3d(v_rve.voids, v_rve.domain, tmp_path / "voids.png")
            assert png_v.is_file()

            vw = create_void_viewer_3d(v_rve.voids, v_rve.domain, show=False)
            vw.set_opacity(0.5)
            vw.set_toggle("ghosts", False)
            vw.close()

            # 2. Overlays & Voids toggle on cylinder and NURBS particle viewers
            c_rve = DeformableCylinderRVE3D()
            c_rve.initialize_box_rve(num_fibers=2, vf=0.12, avg_diam=2.0, seed=4)
            c_rve.solve()
            c_rve.insert_voids(num_voids=2, void_vf=0.06, seed=6)
            fig_c, _ = draw_cylinders_3d(c_rve.cylinders, c_rve.domain, voids=c_rve.voids)
            plt.close(fig_c)
            cvw = c_rve.create_viewer(show=False)
            cvw.set_toggle("voids", False)
            cvw.set_toggle("voids", True)
            cvw.close()

            n_rve = RigidNURBSPackingRVE3D()
            n_rve.initialize_box_rve(num_particles=2, vf=0.12, seed=8)
            n_rve.solve()
            n_rve.insert_voids(num_voids=2, void_vf=0.06, seed=9)
            fig_n, _ = draw_nurbs_particles_3d(n_rve.particles, n_rve.domain, voids=n_rve.voids)
            plt.close(fig_n)
            nvw = n_rve.create_viewer(show=False)
            nvw.set_toggle("voids", False)
            nvw.close()

            # 3. Porous mesh cutaway highlighting
            m_res = v_rve.create_mesh(str(tmp_path / "porous_viz"), void_surface_group=True)
            pdata = load_3d_mesh_for_plotting(m_res.msh_path)
            assert pdata.void_cavity_faces is not None and pdata.void_cavity_faces.shape[0] > 0
            fig_m, _ = draw_mesh_3d(pdata, cutaway="octant", highlight_void_cavities=True)
            plt.close(fig_m)
            mpng = save_mesh_figure_3d(pdata, tmp_path / "porous_mesh.png", cutaway="plane_z")
            assert mpng.is_file()
            mvw = create_mesh_viewer_3d(pdata, show=False)
            mvw.close()
        finally:
            plt.close("all")
