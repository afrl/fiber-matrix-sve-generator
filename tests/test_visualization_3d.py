"""Black-box acceptance tests for 3D visualization (static figures,
mesh cutaway plots, packing-relaxation GIF animations, and interactive viewers)
for both 3D deformable cylinders and 3D rigid irregular NURBS particles.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import pytest

import fiber_matrix
import fiber_matrix.visualization as viz_pkg
from fiber_matrix import (
    BeamEndCondition,
    BoundaryType,
    BoxDomain3D,
    CylinderPackingRecorder3D,
    DeformableCylinder3D,
    DeformableCylinderMesher3D,
    DeformableCylinderRVE3D,
    InteractiveViewer3D,
    Mesh3DPlotData,
    NURBSPackingRecorder3D,
    RigidNURBSMesher3D,
    RigidNURBSPackingRVE3D,
    animate_cylinder_packing_3d,
    animate_nurbs_packing_3d,
    create_cylinder_viewer_3d,
    create_mesh_viewer_3d,
    create_nurbs_viewer_3d,
    draw_cylinders_3d,
    draw_mesh_3d,
    draw_nurbs_particles_3d,
    load_3d_mesh_for_plotting,
    save_cylinders_figure_3d,
    save_mesh_figure_3d,
    save_nurbs_figure_3d,
)
from fiber_matrix.visualization import CylinderSnapshot3D, NURBSSnapshot3D


# ---------------------------------------------------------------------------
# Image / GIF verification helpers
# ---------------------------------------------------------------------------


def _assert_valid_nonblank_png(path: Path) -> None:
    assert path.is_file(), f"Expected PNG file does not exist: {path}"
    assert path.stat().st_size > 1000, f"PNG file unexpectedly small: {path}"
    with Image.open(path) as img:
        assert img.format == "PNG"
        w, h = img.size
        assert w >= 100 and h >= 100
        arr = np.asarray(img.convert("RGB"), dtype=np.float64)
        # Must contain visible non-uniform rendered content (not blank white/black)
        assert float(np.std(arr)) > 3.0, f"Rendered PNG appears blank: {path}"


def _assert_valid_multiframe_gif(path: Path, expect_distinct: bool = True) -> int:
    assert path.is_file(), f"Expected GIF file does not exist: {path}"
    assert path.stat().st_size > 1000, f"GIF file unexpectedly small: {path}"
    with Image.open(path) as img:
        assert img.format == "GIF"
        n_frames = int(getattr(img, "n_frames", 1))
        assert n_frames >= 2, f"Expected multi-frame GIF (>=2 frames), got {n_frames}"

        frames = []
        for idx in range(n_frames):
            img.seek(idx)
            arr = np.asarray(img.convert("RGB"), dtype=np.float64)
            assert float(np.std(arr)) > 3.0, f"GIF frame {idx} appears blank"
            frames.append(arr)

        if expect_distinct:
            max_diff = max(
                float(np.mean(np.abs(frames[k] - frames[0])))
                for k in range(1, n_frames)
            )
            assert max_diff > 0.3, "GIF frames appear identical with no visible progression"
    return n_frames


# ---------------------------------------------------------------------------
# Shared lightweight fixtures (module-scoped for speed)
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _cleanup_figures():
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def solved_cylinder_rve() -> DeformableCylinderRVE3D:
    rve = DeformableCylinderRVE3D()
    rve.initialize_box_rve(
        num_fibers=3,
        vf=0.18,
        avg_diam=0.9,
        box_dims=(4.2, 4.2, 6.0),
        fiber_length=4.2,
        boundary_type=BoundaryType.PERIODIC,
        misalignment_std_deg=10.0,
        max_misalignment_deg=20.0,
        youngs_modulus=1.0,
        end_condition=BeamEndCondition.SIMPLY_SUPPORTED,
        num_elements=6,
        initial_midpoints=[[1.3, 1.4, 3.0], [2.7, 1.5, 3.0], [2.0, 2.8, 3.0]],
        seed=42,
    )
    res = rve.solve(min_spacing_ratio=0.06, iterations_max=400)
    assert res.converged is True
    return rve


@pytest.fixture(scope="module")
def solved_nurbs_rve() -> RigidNURBSPackingRVE3D:
    rve = RigidNURBSPackingRVE3D()
    rve.initialize_box_rve(
        num_particles=3,
        vf=0.14,
        equivalent_radius=0.85,
        boundary_type=BoundaryType.PERIODIC,
        roughness=0.20,
        angularity=0.40,
        seed=123,
    )
    res = rve.solve(min_spacing_ratio=0.05, iterations_max=400)
    assert res.converged is True
    return rve


@pytest.fixture(scope="module")
def sample_3d_meshes(tmp_path_factory, solved_cylinder_rve, solved_nurbs_rve):
    mesh_dir = tmp_path_factory.mktemp("viz_meshes")

    cyl_res = solved_cylinder_rve.create_mesh(
        mesh_name=str(mesh_dir / "cyl_viz"),
        mesh_size_factor=0.8,
        check_periodicity=True,
    )

    nurbs_res = solved_nurbs_rve.create_mesh(
        mesh_name=str(mesh_dir / "nurbs_viz"),
        mesh_size_factor=0.75,
        check_periodicity=True,
    )

    pure_domain = BoxDomain3D((3.0, 3.0, 3.0), boundary_type=BoundaryType.FINITE)
    pure_res = DeformableCylinderMesher3D(str(mesh_dir / "pure_viz")).create_mesh(
        [], pure_domain, mesh_size_factor=1.0
    )

    return {
        "cyl_msh": cyl_res.msh_path,
        "nurbs_msh": nurbs_res.msh_path,
        "pure_msh": pure_res.msh_path,
    }


# ---------------------------------------------------------------------------
# Public Exports
# ---------------------------------------------------------------------------


class TestVisualization3DExports:
    def test_public_exports_in_visualization_and_top_level(self):
        viz_expected = {
            "Mesh3DPlotData",
            "load_3d_mesh_for_plotting",
            "draw_cylinders_3d",
            "draw_nurbs_particles_3d",
            "draw_mesh_3d",
            "save_cylinders_figure_3d",
            "save_nurbs_figure_3d",
            "save_mesh_figure_3d",
            "CylinderSnapshot3D",
            "NURBSSnapshot3D",
            "CylinderPackingRecorder3D",
            "NURBSPackingRecorder3D",
            "animate_cylinder_packing_3d",
            "animate_nurbs_packing_3d",
            "InteractiveViewer3D",
            "create_cylinder_viewer_3d",
            "create_nurbs_viewer_3d",
            "create_mesh_viewer_3d",
        }
        for sym in viz_expected:
            assert hasattr(viz_pkg, sym), f"Missing fiber_matrix.visualization.{sym}"

        top_expected = viz_expected - {"CylinderSnapshot3D", "NURBSSnapshot3D"}
        for sym in top_expected:
            assert hasattr(fiber_matrix, sym), f"Missing fiber_matrix.{sym}"
            assert sym in fiber_matrix.__all__, f"{sym} missing from fiber_matrix.__all__"

        # Existing 2D visualization preserved
        assert hasattr(viz_pkg, "plotting")
        assert hasattr(viz_pkg.plotting, "draw_rve")


# ---------------------------------------------------------------------------
# Static 3D Microstructure Figures
# ---------------------------------------------------------------------------


class TestStaticMicrostructureFigures3D:
    @pytest.mark.parametrize("color_by", ["deflection", "misalignment", "index", "uniform"])
    def test_draw_and_save_cylinders_color_modes(self, tmp_path, solved_cylinder_rve, color_by):
        out = tmp_path / f"cyl_{color_by}.png"
        saved = save_cylinders_figure_3d(
            solved_cylinder_rve.cylinders,
            solved_cylinder_rve.domain,
            out,
            figsize=(5.0, 4.2),
            dpi=90,
            color_by=color_by,
            ring_points=10,
            axial_samples=12,
            show_periodic_ghosts=True,
            show_centerlines=(color_by == "deflection"),
            title=f"Cylinders ({color_by})",
        )
        assert Path(saved) == out
        _assert_valid_nonblank_png(out)

    def test_draw_cylinders_options_clip_empty_reuse_and_errors(self, tmp_path, solved_cylinder_rve):
        # clip_to_domain=True and periodic ghosts off
        out_clip = tmp_path / "cyl_clipped.png"
        save_cylinders_figure_3d(
            solved_cylinder_rve.cylinders,
            solved_cylinder_rve.domain,
            out_clip,
            figsize=(5.0, 4.2),
            dpi=90,
            clip_to_domain=True,
            show_periodic_ghosts=False,
            show_colorbar=False,
            ring_points=10,
            axial_samples=12,
        )
        _assert_valid_nonblank_png(out_clip)

        # Reuse caller-provided 3D axes without leaking figures
        fig = plt.figure(figsize=(4.5, 4.0))
        ax = fig.add_subplot(111, projection="3d")
        n_before = len(plt.get_fignums())
        ret_fig, ret_ax = draw_cylinders_3d(
            solved_cylinder_rve.cylinders,
            solved_cylinder_rve.domain,
            fig=fig,
            ax=ax,
            ring_points=10,
            axial_samples=12,
        )
        assert ret_fig is fig
        assert ret_ax is ax
        assert len(plt.get_fignums()) == n_before
        plt.close(fig)

        # Empty cylinders draws domain box cleanly
        fig_e, ax_e = draw_cylinders_3d([], solved_cylinder_rve.domain, title="Empty")
        assert hasattr(ax_e, "get_zlim")
        plt.close(fig_e)

        # Facade .draw() works
        fig_f, ax_f = solved_cylinder_rve.draw(ring_points=10, axial_samples=12)
        assert hasattr(ax_f, "get_zlim")
        plt.close(fig_f)

        # Error handling: invalid color_by, non-3D ax, uninitialized RVE
        with pytest.raises(ValueError):
            draw_cylinders_3d(
                solved_cylinder_rve.cylinders,
                solved_cylinder_rve.domain,
                color_by="unknown_mode",
            )

        fig_2d, ax_2d = plt.subplots()
        with pytest.raises(ValueError):
            draw_cylinders_3d(
                solved_cylinder_rve.cylinders,
                solved_cylinder_rve.domain,
                fig=fig_2d,
                ax=ax_2d,
            )
        plt.close(fig_2d)

        with pytest.raises(ValueError):
            DeformableCylinderRVE3D().draw()

    @pytest.mark.parametrize("color_by", ["index", "sphericity", "volume", "uniform"])
    def test_draw_and_save_nurbs_color_modes(self, tmp_path, solved_nurbs_rve, color_by):
        out = tmp_path / f"nurbs_{color_by}.png"
        saved = save_nurbs_figure_3d(
            solved_nurbs_rve.particles,
            solved_nurbs_rve.domain,
            out,
            figsize=(5.0, 4.2),
            dpi=90,
            color_by=color_by,
            num_u=10,
            num_v=14,
            show_periodic_ghosts=(color_by != "uniform"),
            title=f"NURBS ({color_by})",
        )
        assert Path(saved) == out
        _assert_valid_nonblank_png(out)

    def test_draw_nurbs_empty_reuse_facade_and_errors(self, solved_nurbs_rve):
        # Reuse 3D axes
        fig = plt.figure(figsize=(4.5, 4.0))
        ax = fig.add_subplot(111, projection="3d")
        n_before = len(plt.get_fignums())
        ret_fig, ret_ax = draw_nurbs_particles_3d(
            solved_nurbs_rve.particles,
            solved_nurbs_rve.domain,
            fig=fig,
            ax=ax,
            num_u=10,
            num_v=14,
        )
        assert ret_fig is fig
        assert ret_ax is ax
        assert len(plt.get_fignums()) == n_before
        plt.close(fig)

        # Empty particles draws domain box cleanly
        fig_e, ax_e = draw_nurbs_particles_3d([], solved_nurbs_rve.domain)
        assert hasattr(ax_e, "get_zlim")
        plt.close(fig_e)

        # Facade .draw() works
        fig_f, ax_f = solved_nurbs_rve.draw(num_u=10, num_v=14)
        assert hasattr(ax_f, "get_zlim")
        plt.close(fig_f)

        # Errors: invalid color_by, non-3D ax, uninitialized RVE
        with pytest.raises(ValueError):
            draw_nurbs_particles_3d(
                solved_nurbs_rve.particles,
                solved_nurbs_rve.domain,
                color_by="invalid_color",
            )

        fig_2d, ax_2d = plt.subplots()
        with pytest.raises(ValueError):
            draw_nurbs_particles_3d(
                solved_nurbs_rve.particles,
                solved_nurbs_rve.domain,
                fig=fig_2d,
                ax=ax_2d,
            )
        plt.close(fig_2d)

        with pytest.raises(ValueError):
            RigidNURBSPackingRVE3D().draw()


# ---------------------------------------------------------------------------
# Static 3D Mesh Figures
# ---------------------------------------------------------------------------


class TestStaticMeshFigures3D:
    def test_load_3d_mesh_for_plotting_both_modes(self, sample_3d_meshes):
        cyl_data = load_3d_mesh_for_plotting(sample_3d_meshes["cyl_msh"])
        assert isinstance(cyl_data, Mesh3DPlotData)
        assert cyl_data.nodes.ndim == 2 and cyl_data.nodes.shape[1] == 3
        assert cyl_data.matrix_tets.ndim == 2 and cyl_data.matrix_tets.shape[1] == 4
        assert cyl_data.inclusion_tets.ndim == 2 and cyl_data.inclusion_tets.shape[1] == 4
        assert len(cyl_data.matrix_tets) > 0 and len(cyl_data.inclusion_tets) > 0
        assert cyl_data.inclusion_group_name == "Fibers"
        assert cyl_data.matrix_volume > 0.0 and cyl_data.inclusion_volume > 0.0
        assert 0.0 < cyl_data.mesh_volume_fraction < 1.0
        assert np.all(cyl_data.bbox_max > cyl_data.bbox_min)

        nurbs_data = load_3d_mesh_for_plotting(sample_3d_meshes["nurbs_msh"])
        assert isinstance(nurbs_data, Mesh3DPlotData)
        assert nurbs_data.inclusion_group_name == "Particles"
        assert len(nurbs_data.matrix_tets) > 0 and len(nurbs_data.inclusion_tets) > 0

        pure_data = load_3d_mesh_for_plotting(sample_3d_meshes["pure_msh"])
        assert len(pure_data.matrix_tets) > 0
        assert len(pure_data.inclusion_tets) == 0

    @pytest.mark.parametrize("cutaway", ["octant", "plane_x", "plane_y", "plane_z", "none"])
    def test_save_mesh_figure_all_cutaway_modes(self, tmp_path, sample_3d_meshes, cutaway):
        cyl_data = load_3d_mesh_for_plotting(sample_3d_meshes["cyl_msh"])
        out_cyl = tmp_path / f"mesh_cyl_{cutaway}.png"
        saved = save_mesh_figure_3d(
            cyl_data,
            out_cyl,
            figsize=(5.0, 4.2),
            dpi=90,
            cutaway=cutaway,
            cut_fraction=0.52,
            matrix_alpha=0.35 if cutaway == "none" else 1.0,
            title=f"Cyl Mesh ({cutaway})",
        )
        assert Path(saved) == out_cyl
        _assert_valid_nonblank_png(out_cyl)

    def test_save_nurbs_and_pure_matrix_mesh_figures_and_errors(self, tmp_path, sample_3d_meshes):
        # Pass path directly (str) for NURBS mesh
        out_nurbs = tmp_path / "mesh_nurbs_octant.png"
        save_mesh_figure_3d(
            sample_3d_meshes["nurbs_msh"],
            out_nurbs,
            figsize=(5.0, 4.2),
            dpi=90,
            cutaway="octant",
            clip_inclusions=True,
            show_wireframe=True,
        )
        _assert_valid_nonblank_png(out_nurbs)

        # Pure-matrix mesh renders cleanly without error
        out_pure = tmp_path / "mesh_pure.png"
        save_mesh_figure_3d(
            sample_3d_meshes["pure_msh"],
            out_pure,
            figsize=(5.0, 4.2),
            dpi=90,
            cutaway="octant",
        )
        _assert_valid_nonblank_png(out_pure)

        # Invalid cutaway & non-3D axes raise ValueError
        with pytest.raises(ValueError):
            draw_mesh_3d(sample_3d_meshes["cyl_msh"], cutaway="diagonal_bad")

        fig_2d, ax_2d = plt.subplots()
        with pytest.raises(ValueError):
            draw_mesh_3d(sample_3d_meshes["cyl_msh"], fig=fig_2d, ax=ax_2d)
        plt.close(fig_2d)


# ---------------------------------------------------------------------------
# Animated Packing-Relaxation Renders (GIF)
# ---------------------------------------------------------------------------


class TestAnimation3D:
    def test_cylinder_packing_animation_no_mutation_and_callback_composition(self, tmp_path):
        # Create an intentionally overlapping 3-cylinder RVE so relaxation moves & bends them
        rve = DeformableCylinderRVE3D()
        rve.initialize_box_rve(
            num_fibers=3,
            vf=0.18,
            avg_diam=1.0,
            box_dims=(4.4, 4.4, 6.0),
            fiber_length=4.2,
            boundary_type=BoundaryType.PERIODIC,
            misalignment_std_deg=12.0,
            max_misalignment_deg=22.0,
            num_elements=6,
            initial_midpoints=[[1.8, 2.0, 3.0], [2.2, 2.1, 3.0], [2.0, 2.4, 3.0]],
            seed=301,
        )

        cb_log = []

        def user_cb(it, max_ov, max_bv):
            cb_log.append((it, max_ov, max_bv))

        gif_path = tmp_path / "cyl_relax.gif"
        res, out_path = animate_cylinder_packing_3d(
            rve,
            gif_path,
            solve_kwargs={
                "min_spacing_ratio": 0.05,
                "iterations_max": 300,
                "iteration_callback": user_cb,
            },
            max_frames=8,
            duration_ms=120,
            hold_final_frames=2,
            figsize=(4.2, 3.6),
            dpi=72,
            ring_points=8,
            axial_samples=10,
        )
        assert res.converged is True
        assert Path(out_path) == gif_path
        assert len(cb_log) >= 2, "User iteration_callback was not preserved/invoked"
        _assert_valid_multiframe_gif(gif_path, expect_distinct=True)

        # Verify recorder.save_gif NEVER mutates solved cylinders
        solved_mids = [c.midpoint.copy() for c in rve.cylinders]
        solved_d1 = [c.dofs_1.copy() for c in rve.cylinders]
        solved_d2 = [c.dofs_2.copy() for c in rve.cylinders]

        rec = CylinderPackingRecorder3D(rve.cylinders, rve.domain)
        rec.capture_initial()
        rec.callback(1, 0.0, 0.0)
        rec.finalize()
        assert isinstance(rec.snapshots[0], CylinderSnapshot3D)

        gif_already_conv = tmp_path / "cyl_converged.gif"
        rec.save_gif(
            gif_already_conv,
            max_frames=4,
            hold_final_frames=1,
            figsize=(4.0, 3.4),
            dpi=72,
            ring_points=8,
            axial_samples=10,
        )
        _assert_valid_multiframe_gif(gif_already_conv, expect_distinct=False)

        for c, mid0, d10, d20 in zip(rve.cylinders, solved_mids, solved_d1, solved_d2):
            np.testing.assert_allclose(c.midpoint, mid0, atol=0.0)
            np.testing.assert_allclose(c.dofs_1, d10, atol=0.0)
            np.testing.assert_allclose(c.dofs_2, d20, atol=0.0)

        # Empty recorder raises ValueError
        empty_rec = CylinderPackingRecorder3D(rve.cylinders, rve.domain)
        with pytest.raises(ValueError):
            empty_rec.save_gif(tmp_path / "empty_cyl.gif")

        # Uninitialized RVE facade .animate() raises ValueError
        with pytest.raises(ValueError):
            DeformableCylinderRVE3D().animate(tmp_path / "uninit_cyl.gif")

    def test_nurbs_packing_animation_no_mutation_and_callback_composition(self, tmp_path):
        # Intentionally overlapping initial positions so particles translate & rotate visibly
        rve = RigidNURBSPackingRVE3D()
        rve.initialize_box_rve(
            num_particles=3,
            vf=0.14,
            equivalent_radius=0.85,
            box_dims=(4.8, 4.8, 4.8),
            boundary_type=BoundaryType.PERIODIC,
            roughness=0.20,
            angularity=0.40,
            initial_positions=[[2.1, 2.2, 2.4], [2.6, 2.3, 2.4], [2.3, 2.7, 2.4]],
            seed=401,
        )
        init_sigs = [p.shape.rigidity_signature() for p in rve.particles]

        cb_log = []

        def user_cb(it, max_pen, max_wall):
            cb_log.append((it, max_pen, max_wall))

        gif_path = tmp_path / "nurbs_relax.gif"
        res, out_path = rve.animate(
            gif_path,
            solve_kwargs={
                "min_spacing_ratio": 0.05,
                "iterations_max": 300,
                "iteration_callback": user_cb,
            },
            max_frames=8,
            duration_ms=120,
            hold_final_frames=2,
            figsize=(4.2, 3.6),
            dpi=72,
            num_u=10,
            num_v=14,
        )
        assert res.converged is True
        assert Path(out_path) == gif_path
        assert len(cb_log) >= 2, "User iteration_callback was not preserved/invoked"
        _assert_valid_multiframe_gif(gif_path, expect_distinct=True)

        # Snapshot solved poses and verify recorder.save_gif does NOT mutate them
        solved_pos = [p.position.copy() for p in rve.particles]
        solved_quat = [p.quaternion.copy() for p in rve.particles]

        rec = NURBSPackingRecorder3D(rve.particles, rve.domain)
        rec.capture_initial()
        rec.callback(1, 0.0, 0.0)
        rec.finalize()
        assert isinstance(rec.snapshots[0], NURBSSnapshot3D)

        gif_conv = tmp_path / "nurbs_converged.gif"
        rec.save_gif(
            gif_conv,
            max_frames=4,
            hold_final_frames=1,
            figsize=(4.0, 3.4),
            dpi=72,
            num_u=10,
            num_v=14,
        )
        _assert_valid_multiframe_gif(gif_conv, expect_distinct=False)

        for p, pos0, q0, sig0 in zip(rve.particles, solved_pos, solved_quat, init_sigs):
            np.testing.assert_allclose(p.position, pos0, atol=0.0)
            np.testing.assert_allclose(p.quaternion, q0, atol=0.0)
            assert p.shape.rigidity_signature() == sig0

        # Also test direct animate_nurbs_packing_3d entry point with empty recorder error
        empty_rec = NURBSPackingRecorder3D(rve.particles, rve.domain)
        with pytest.raises(ValueError):
            empty_rec.save_gif(tmp_path / "empty_nurbs.gif")

        with pytest.raises(ValueError):
            RigidNURBSPackingRVE3D().animate(tmp_path / "uninit_nurbs.gif")


# ---------------------------------------------------------------------------
# Interactive 3D Viewers (Non-Blocking under Agg)
# ---------------------------------------------------------------------------


class TestInteractiveViewer3D:
    def test_cylinder_viewer_controls_no_colorbar_stacking_and_snapshot(
        self, tmp_path, solved_cylinder_rve
    ):
        viewer = solved_cylinder_rve.create_viewer(
            show=False, ring_points=10, axial_samples=12
        )
        assert isinstance(viewer, InteractiveViewer3D)
        assert viewer.mode == "cylinders"
        assert viewer.fig is not None
        assert hasattr(viewer.ax, "get_zlim")
        assert set(viewer.widgets.keys()) == {"alpha_slider", "toggles", "reset_button"}
        for key in ("elev", "azim", "alpha", "show_ghosts", "show_box", "show_centerlines"):
            assert key in viewer.state

        n_axes_initial = len(viewer.fig.axes)
        viewer.set_view(32.0, -35.0)
        assert viewer.state["elev"] == pytest.approx(32.0)
        assert viewer.state["azim"] == pytest.approx(-35.0)

        viewer.set_opacity(0.7)
        assert viewer.state["alpha"] == pytest.approx(0.7)

        viewer.set_toggle("show_ghosts", False)
        assert viewer.state["show_ghosts"] is False
        viewer.set_toggle("show_centerlines", True)
        assert viewer.state["show_centerlines"] is True

        # Repeated update() must NOT stack duplicate colorbars or axes
        for _ in range(4):
            viewer.update()
        assert len(viewer.fig.axes) == n_axes_initial

        viewer.reset_view()
        snap = tmp_path / "viewer_cyl_snap.png"
        saved = viewer.save_snapshot(snap, dpi=90)
        assert Path(saved) == snap
        _assert_valid_nonblank_png(snap)

        fignum = viewer.fig.number
        viewer.close()
        assert fignum not in plt.get_fignums()

        # Direct factory entry point
        v2 = create_cylinder_viewer_3d(
            solved_cylinder_rve.cylinders,
            solved_cylinder_rve.domain,
            show=False,
            ring_points=10,
            axial_samples=12,
        )
        assert v2.mode == "cylinders"
        v2.close()

    def test_nurbs_viewer_controls_and_snapshot(self, tmp_path, solved_nurbs_rve):
        viewer = solved_nurbs_rve.create_viewer(show=False, num_u=10, num_v=14)
        assert isinstance(viewer, InteractiveViewer3D)
        assert viewer.mode == "nurbs"
        assert hasattr(viewer.ax, "get_zlim")
        assert set(viewer.widgets.keys()) == {"alpha_slider", "toggles", "reset_button"}
        for key in ("elev", "azim", "alpha", "show_ghosts", "show_box"):
            assert key in viewer.state

        n_axes_initial = len(viewer.fig.axes)
        viewer.set_view(28.0, -60.0)
        viewer.set_opacity(0.8)
        viewer.set_toggle("show_ghosts", False)
        viewer.set_toggle("show_box", True)
        for _ in range(3):
            viewer.update()
        assert len(viewer.fig.axes) == n_axes_initial

        viewer.reset_view()
        snap = tmp_path / "viewer_nurbs_snap.png"
        viewer.save_snapshot(snap, dpi=90)
        _assert_valid_nonblank_png(snap)

        fignum = viewer.fig.number
        viewer.close()
        assert fignum not in plt.get_fignums()

        v2 = create_nurbs_viewer_3d(
            solved_nurbs_rve.particles,
            solved_nurbs_rve.domain,
            show=False,
            num_u=10,
            num_v=14,
        )
        assert v2.mode == "nurbs"
        v2.close()

    def test_mesh_viewer_cutaway_controls_snapshot_and_validation(
        self, tmp_path, sample_3d_meshes
    ):
        viewer = create_mesh_viewer_3d(sample_3d_meshes["nurbs_msh"], show=False)
        assert isinstance(viewer, InteractiveViewer3D)
        assert viewer.mode == "mesh"
        assert hasattr(viewer.ax, "get_zlim")
        assert set(viewer.widgets.keys()) == {
            "cutaway_slider",
            "alpha_slider",
            "toggles",
            "reset_button",
        }
        for key in (
            "elev",
            "azim",
            "cutaway_mode",
            "cut_fraction",
            "alpha",
            "show_matrix",
            "show_inclusions",
            "show_wireframe",
            "clip_inclusions",
        ):
            assert key in viewer.state

        n_axes_initial = len(viewer.fig.axes)
        viewer.set_cutaway("plane_x", 0.6)
        assert viewer.state["cutaway_mode"] == "plane_x"
        assert viewer.state["cut_fraction"] == pytest.approx(0.6)

        viewer.set_cutaway("octant", 0.5)
        viewer.set_opacity(0.75)
        viewer.set_toggle("show_wireframe", False)
        viewer.set_toggle("clip_inclusions", True)
        for _ in range(3):
            viewer.update()
        assert len(viewer.fig.axes) == n_axes_initial

        snap = tmp_path / "viewer_mesh_snap.png"
        viewer.save_snapshot(snap, dpi=90)
        _assert_valid_nonblank_png(snap)

        # Validation errors on cutaway & opacity
        with pytest.raises(ValueError):
            viewer.set_cutaway("bad_mode", 0.5)
        with pytest.raises(ValueError):
            viewer.set_cutaway("octant", 1.5)
        with pytest.raises(ValueError):
            viewer.set_cutaway("octant", -0.1)
        with pytest.raises(ValueError):
            viewer.set_opacity(-0.05)
        with pytest.raises(ValueError):
            viewer.set_opacity(1.2)

        viewer.close()

        # Unknown mode raises ValueError
        with pytest.raises(ValueError):
            InteractiveViewer3D(mode="invalid_mode")

        # Uninitialized RVE facade .create_viewer() raises ValueError
        with pytest.raises(ValueError):
            DeformableCylinderRVE3D().create_viewer(show=False)
        with pytest.raises(ValueError):
            RigidNURBSPackingRVE3D().create_viewer(show=False)

    def test_regression_colorbar_does_not_shrink_axes_across_updates_or_gif_frames(
        self, tmp_path, solved_cylinder_rve, monkeypatch
    ):
        """Regression test: repeated colorbar redraws must keep 3D axes bounds and axes count invariant."""
        from matplotlib.backends.backend_agg import FigureCanvasAgg

        # 1. InteractiveViewer3D: >= 10 repeated updates with colorbar enabled
        viewer = solved_cylinder_rve.create_viewer(
            show=False,
            color_by="deflection",
            ring_points=8,
            axial_samples=10,
        )
        init_bounds = tuple(viewer.ax.get_position().bounds)
        init_n_axes = len(viewer.fig.axes)
        assert init_n_axes >= 2  # 3D axes + widgets/colorbar

        for step in range(12):
            viewer.set_view(20.0 + step * 1.5, -55.0 + step * 3.0)
            viewer.update()
            assert len(viewer.fig.axes) == init_n_axes
            np.testing.assert_allclose(
                viewer.ax.get_position().bounds, init_bounds, atol=1e-9
            )
        viewer.close()

        # 2. Multi-frame GIF (>= 12 frames) with color_by="deflection" colorbar
        rec = CylinderPackingRecorder3D(
            solved_cylinder_rve.cylinders, solved_cylinder_rve.domain, sample_every=1
        )
        rec.capture_initial()
        for it in range(1, 14):
            rec.callback(it, max(0.0, 0.05 * (14 - it)), 0.0)
        rec.finalize()

        frame_bounds = []
        frame_n_axes = []
        orig_draw = FigureCanvasAgg.draw

        def _spy_draw(canvas_self, *args, **kwargs):
            ret = orig_draw(canvas_self, *args, **kwargs)
            axes_3d = [a for a in canvas_self.figure.axes if hasattr(a, "get_zlim")]
            if axes_3d:
                frame_bounds.append(tuple(axes_3d[0].get_position().bounds))
                frame_n_axes.append(len(canvas_self.figure.axes))
            return ret

        monkeypatch.setattr(FigureCanvasAgg, "draw", _spy_draw)

        gif_path = tmp_path / "colorbar_no_shrink.gif"
        rec.save_gif(
            gif_path,
            max_frames=14,
            duration_ms=100,
            hold_final_frames=1,
            figsize=(4.4, 3.6),
            dpi=72,
            color_by="deflection",
            ring_points=8,
            axial_samples=10,
        )

        n_frames = _assert_valid_multiframe_gif(gif_path, expect_distinct=False)
        assert n_frames >= 12
        assert len(frame_bounds) >= 12
        ref_bounds = frame_bounds[0]
        ref_n_axes = frame_n_axes[0]
        for b, na in zip(frame_bounds, frame_n_axes):
            assert na == ref_n_axes
            np.testing.assert_allclose(b, ref_bounds, atol=1e-9)
