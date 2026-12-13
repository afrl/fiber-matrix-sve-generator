"""Generates the 3D microstructure & conforming FE mesh gallery for README.md.

Reproducibly builds all standalone 3D examples (Euler-Bernoulli deformable
cylinder packing, rigid closed irregular NURBS particle packing, and 3D
closed-NURBS void insertion & subtraction), verifies packing clearances and
conforming 3D tetrahedral volume meshes, and exports all gallery assets into
``docs/assets/gallery/``.

Run from the repository root (headless / 0 MiB GPU vRAM):
    LIBGL_ALWAYS_SOFTWARE=1 MPLBACKEND=Agg python examples/generate_gallery_3d.py
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
from typing import Any, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, REPO_ROOT.as_posix())

from examples import (
    continuous_cylinders_3d,
    deformable_cylinders_bending_3d,
    deformable_cylinders_periodic_3d,
    nurbs_particles_mixed_3d,
    nurbs_particles_periodic_3d,
    voids_in_cylinders_periodic_3d,
    voids_in_nurbs_coalesced_3d,
)
from fiber_matrix import (
    BoundaryType,
    Mesh3DPlotData,
    Mesh3DQualityReport,
    VoidPackingRVE3D,
    VoidShapeDescriptor,
    draw_cylinders_3d,
    draw_mesh_3d,
    draw_nurbs_particles_3d,
    load_3d_mesh_for_plotting,
    verify_3d_volume_mesh,
    verify_cylinder_packing,
    verify_nurbs_packing_independent,
    verify_void_configuration,
)


BOUNDARY_LEGEND_STYLE = {
    BoundaryType.PERIODIC: ("#16a34a", "--", "Periodic Boundary"),
    BoundaryType.FINITE: ("#dc2626", "-", "Finite Wall Boundary"),
    BoundaryType.SYMMETRIC: ("#7c3aed", "-.", "Symmetry Plane"),
}


def _boundary_legend_handles(domain: Any) -> List[Any]:
    seen = {b.type for b in domain.boundaries}
    handles: List[Any] = []
    for bt in (BoundaryType.PERIODIC, BoundaryType.FINITE, BoundaryType.SYMMETRIC):
        if bt in seen:
            col, ls, lbl = BOUNDARY_LEGEND_STYLE[bt]
            handles.append(Line2D([0], [0], color=col, lw=2.0, ls=ls, label=lbl))
    return handles


def _offset_colorbar(fig: Any, ax: Any, dx: float = 0.032) -> None:
    """Shift a managed colorbar rightwards so 3D Z-axis labels never clip against it."""
    cbar = getattr(ax, "_fm_colorbar", None)
    if cbar is None:
        return
    fig.canvas.draw()
    pos = cbar.ax.get_position()
    cbar.ax.set_position([pos.x0 + dx, pos.y0, pos.width, pos.height])


def _format_periodic_badge(domain: Any, quality: Mesh3DQualityReport) -> str:
    axes = [
        ax_name
        for ax_name, is_per in zip(("X", "Y", "Z"), domain.periodic_axes)
        if is_per
    ]
    if not axes:
        return "Conformal Interface Verified"
    axis_str = "/".join(axes)
    status = "Verified" if quality.periodicity_passed else "Failed"
    return f"{axis_str} Periodic Nodes {status}"


def _render_cylinder_card(
    *,
    rve: Any,
    result: Any,
    mesh_data: Mesh3DPlotData,
    quality: Mesh3DQualityReport,
    title: str,
    subtitle: str,
    color_by: str,
    cmap: str,
    show_centerlines: bool,
    inclusion_color: str,
    elev: float,
    azim: float,
    out_path: Path,
    voids: Any = None,
    void_color: str = "#e11d48",
    void_cavity_color: str = "#fda4af",
) -> None:
    fig = plt.figure(figsize=(13.8, 6.5), facecolor="#ffffff")
    gs = fig.add_gridspec(
        1, 2, width_ratios=[1.12, 1.0], left=0.02, right=0.98, top=0.82, bottom=0.10, wspace=0.10
    )
    ax_geo = fig.add_subplot(gs[0, 0], projection="3d")
    ax_mesh = fig.add_subplot(gs[0, 1], projection="3d")

    any_wavy = any(c.has_waviness for c in rve.cylinders)
    misalign_text = (
        f"RMS misalignment={result.mean_rms_tangent_misalignment_deg:.1f}°"
        if any_wavy
        else f"mean misalignment={result.mean_misalignment_deg:.1f}°"
    )
    void_note = f", {len(voids)} NURBS voids" if voids else ""
    draw_cylinders_3d(
        rve.cylinders,
        rve.domain,
        fig=fig,
        ax=ax_geo,
        show_periodic_ghosts=True,
        show_centerlines=show_centerlines,
        show_domain_box=True,
        color_by=color_by,
        cmap=cmap,
        ring_points=18,
        axial_samples=28,
        elev=elev,
        azim=azim,
        show_colorbar=True,
        voids=voids,
        void_color=void_color,
        void_alpha=0.45,
        title=(
            f"3D Microstructure ({len(rve.cylinders)} fibers{void_note}, solved in {result.iterations} iters)\n"
            f"max defl={result.max_deflection:.2f} | {misalign_text}"
        ),
    )
    ax_geo.title.set_fontsize(9.8)
    ax_geo.title.set_fontweight("bold")
    ax_geo.title.set_color("#1e293b")
    ax_geo.tick_params(labelsize=8)
    _offset_colorbar(fig, ax_geo, dx=0.025)

    per_badge = _format_periodic_badge(rve.domain, quality)
    mesh_vf_str = (
        f"Fiber VF={quality.mesh_volume_fraction * 100:.1f}%, Void VF={quality.void_volume_fraction * 100:.1f}%"
        if voids
        else f"VF={quality.mesh_volume_fraction * 100:.1f}%"
    )
    draw_mesh_3d(
        mesh_data,
        fig=fig,
        ax=ax_mesh,
        cutaway="octant",
        cut_fraction=0.52,
        clip_inclusions=False,
        show_wireframe=True,
        matrix_color="#cbd5e1",
        inclusion_color=inclusion_color,
        highlight_void_cavities=bool(voids),
        void_cavity_color=void_cavity_color,
        edge_linewidth=0.22,
        elev=elev,
        azim=azim,
        title=(
            f"Conforming 3D Mesh ({quality.num_nodes:,} nodes, {quality.num_elements:,} tets, "
            f"{mesh_vf_str})\n{per_badge}"
        ),
    )
    ax_mesh.title.set_fontsize(9.8)
    ax_mesh.title.set_fontweight("bold")
    ax_mesh.title.set_color("#1e293b")
    ax_mesh.tick_params(labelsize=8)

    handles = _boundary_legend_handles(rve.domain) + [
        mpatches.Patch(facecolor="#64748b", alpha=0.30, label="Periodic Ghost Images"),
        mpatches.Patch(facecolor="#cbd5e1", edgecolor="#334155", label="Matrix Tetrahedra"),
        mpatches.Patch(facecolor=inclusion_color, edgecolor="#0f172a", label="Fiber Tetrahedra"),
    ]
    if voids:
        handles.extend(
            [
                mpatches.Patch(facecolor=void_color, alpha=0.50, edgecolor="#881337", label="NURBS Void Cavities"),
                mpatches.Patch(facecolor=void_cavity_color, edgecolor="#9f1239", label="Subtracted Void Walls"),
            ]
        )
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
        ncol=len(handles),
        fontsize=8.5,
        framealpha=0.96,
        edgecolor="#cbd5e1",
    )

    fig.suptitle(
        f"{title} — {subtitle}",
        fontsize=13.2,
        fontweight="bold",
        color="#0f172a",
        y=0.96,
    )
    fig.savefig(str(out_path), dpi=180, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)


def _render_nurbs_card(
    *,
    rve: Any,
    result: Any,
    mesh_data: Mesh3DPlotData,
    quality: Mesh3DQualityReport,
    title: str,
    subtitle: str,
    color_by: str,
    cmap: str,
    inclusion_color: str,
    elev: float,
    azim: float,
    out_path: Path,
    voids: Any = None,
    void_color: str = "#e11d48",
    void_cavity_color: str = "#fda4af",
) -> None:
    show_cbar = color_by in ("sphericity", "volume")
    fig = plt.figure(figsize=(13.8, 6.5), facecolor="#ffffff")
    gs = fig.add_gridspec(
        1,
        2,
        width_ratios=[1.16 if show_cbar else 1.0, 1.0],
        left=0.02,
        right=0.98,
        top=0.82,
        bottom=0.10,
        wspace=0.14 if show_cbar else 0.10,
    )
    ax_geo = fig.add_subplot(gs[0, 0], projection="3d")
    ax_mesh = fig.add_subplot(gs[0, 1], projection="3d")

    void_note = f", {len(voids)} coalescing voids" if voids else ""
    draw_nurbs_particles_3d(
        rve.particles,
        rve.domain,
        fig=fig,
        ax=ax_geo,
        show_periodic_ghosts=True,
        show_domain_box=True,
        color_by=color_by,
        cmap=cmap,
        num_u=18,
        num_v=28,
        elev=elev,
        azim=azim,
        show_colorbar=show_cbar,
        voids=voids,
        void_color=void_color,
        void_alpha=0.45,
        title=(
            f"3D Microstructure ({len(rve.particles)} NURBS particles{void_note}, solved in {result.iterations} iters)\n"
            f"SO(3) rotation={result.total_rotation_rad:.2f} rad | rigidity verified"
        ),
    )
    ax_geo.title.set_fontsize(9.8)
    ax_geo.title.set_fontweight("bold")
    ax_geo.title.set_color("#1e293b")
    ax_geo.tick_params(labelsize=8)
    if show_cbar:
        _offset_colorbar(fig, ax_geo, dx=0.052)

    per_badge = _format_periodic_badge(rve.domain, quality)
    mesh_vf_str = (
        f"Particle VF={quality.mesh_volume_fraction * 100:.1f}%, Void VF={quality.void_volume_fraction * 100:.1f}%"
        if voids
        else f"VF={quality.mesh_volume_fraction * 100:.1f}%"
    )
    draw_mesh_3d(
        mesh_data,
        fig=fig,
        ax=ax_mesh,
        cutaway="octant",
        cut_fraction=0.52,
        clip_inclusions=False,
        show_wireframe=True,
        matrix_color="#cbd5e1",
        inclusion_color=inclusion_color,
        highlight_void_cavities=bool(voids),
        void_cavity_color=void_cavity_color,
        edge_linewidth=0.20,
        elev=elev,
        azim=azim,
        title=(
            f"Conforming 3D Mesh ({quality.num_nodes:,} nodes, {quality.num_elements:,} tets, "
            f"{mesh_vf_str})\n{per_badge}"
        ),
    )
    ax_mesh.title.set_fontsize(9.8)
    ax_mesh.title.set_fontweight("bold")
    ax_mesh.title.set_color("#1e293b")
    ax_mesh.tick_params(labelsize=8)

    handles = _boundary_legend_handles(rve.domain) + [
        mpatches.Patch(facecolor="#64748b", alpha=0.30, label="Periodic Ghost Images"),
        mpatches.Patch(facecolor="#cbd5e1", edgecolor="#334155", label="Matrix Tetrahedra"),
        mpatches.Patch(facecolor=inclusion_color, edgecolor="#0f172a", label="Particle Tetrahedra"),
    ]
    if voids:
        handles.extend(
            [
                mpatches.Patch(facecolor=void_color, alpha=0.50, edgecolor="#881337", label="NURBS Void Cavities"),
                mpatches.Patch(facecolor=void_cavity_color, edgecolor="#9f1239", label="Subtracted Void Walls"),
            ]
        )
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
        ncol=len(handles),
        fontsize=8.5,
        framealpha=0.96,
        edgecolor="#cbd5e1",
    )

    fig.suptitle(
        f"{title} — {subtitle}",
        fontsize=13.2,
        fontweight="bold",
        color="#0f172a",
        y=0.96,
    )
    fig.savefig(str(out_path), dpi=180, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)


def _render_overview_grid(
    *,
    cyl_rve: Any,
    cyl_res: Any,
    cyl_mesh: Mesh3DPlotData,
    cyl_qual: Mesh3DQualityReport,
    nurbs_rve: Any,
    nurbs_res: Any,
    nurbs_mesh: Mesh3DPlotData,
    nurbs_qual: Mesh3DQualityReport,
    void_rve: Any,
    void_res: Any,
    void_mesh: Mesh3DPlotData,
    void_qual: Mesh3DQualityReport,
    out_path: Path,
) -> None:
    """Render a 3x2 overview showcasing deformable cylinders, NURBS particles, and porous void RVEs."""
    fig = plt.figure(figsize=(14.0, 16.4), facecolor="#ffffff")
    gs = fig.add_gridspec(
        3,
        2,
        width_ratios=[1.10, 1.0],
        left=0.02,
        right=0.98,
        top=0.925,
        bottom=0.045,
        hspace=0.22,
        wspace=0.10,
    )

    ax_tl = fig.add_subplot(gs[0, 0], projection="3d")
    ax_tr = fig.add_subplot(gs[0, 1], projection="3d")
    ax_ml = fig.add_subplot(gs[1, 0], projection="3d")
    ax_mr = fig.add_subplot(gs[1, 1], projection="3d")
    ax_bl = fig.add_subplot(gs[2, 0], projection="3d")
    ax_br = fig.add_subplot(gs[2, 1], projection="3d")

    draw_cylinders_3d(
        cyl_rve.cylinders,
        cyl_rve.domain,
        fig=fig,
        ax=ax_tl,
        show_periodic_ghosts=True,
        show_centerlines=True,
        show_domain_box=True,
        color_by="deflection",
        cmap="plasma",
        ring_points=18,
        axial_samples=28,
        elev=22.0,
        azim=-50.0,
        show_colorbar=True,
        title=(
            f"Deformable Cylinders (Euler-Bernoulli Bending)\n"
            f"{len(cyl_rve.cylinders)} fibers | max defl={cyl_res.max_deflection:.2f} | "
            f"mean bend={cyl_res.mean_max_bending_angle_deg:.1f}°"
        ),
    )

    draw_mesh_3d(
        cyl_mesh,
        fig=fig,
        ax=ax_tr,
        cutaway="octant",
        cut_fraction=0.52,
        clip_inclusions=False,
        show_wireframe=True,
        matrix_color="#cbd5e1",
        inclusion_color="#2563eb",
        edge_linewidth=0.20,
        elev=22.0,
        azim=-50.0,
        title=(
            f"Conforming 3D Curved-Fiber Volume Mesh\n"
            f"{cyl_qual.num_elements:,} tets | VF={cyl_qual.mesh_volume_fraction * 100:.1f}% | "
            f"X/Y Periodic Verified"
        ),
    )

    draw_nurbs_particles_3d(
        nurbs_rve.particles,
        nurbs_rve.domain,
        fig=fig,
        ax=ax_ml,
        show_periodic_ghosts=True,
        show_domain_box=True,
        color_by="index",
        num_u=18,
        num_v=28,
        elev=24.0,
        azim=-52.0,
        show_colorbar=False,
        title=(
            f"Rigid Closed Irregular NURBS Particles (3-Axis Periodic)\n"
            f"{len(nurbs_rve.particles)} distinct genus-0 shapes | "
            f"SO(3) rot={nurbs_res.total_rotation_rad:.2f} rad"
        ),
    )

    draw_mesh_3d(
        nurbs_mesh,
        fig=fig,
        ax=ax_mr,
        cutaway="octant",
        cut_fraction=0.52,
        clip_inclusions=False,
        show_wireframe=True,
        matrix_color="#cbd5e1",
        inclusion_color="#ea580c",
        edge_linewidth=0.20,
        elev=24.0,
        azim=-52.0,
        title=(
            f"Conforming 3D Irregular NURBS Volume Mesh\n"
            f"{nurbs_qual.num_elements:,} tets | VF={nurbs_qual.mesh_volume_fraction * 100:.1f}% | "
            f"X/Y/Z Periodic Verified"
        ),
    )

    draw_cylinders_3d(
        void_rve.cylinders,
        void_rve.domain,
        fig=fig,
        ax=ax_bl,
        show_periodic_ghosts=True,
        show_centerlines=False,
        show_domain_box=True,
        color_by="deflection",
        cmap="viridis",
        ring_points=18,
        axial_samples=28,
        elev=22.0,
        azim=-52.0,
        show_colorbar=True,
        voids=void_rve.voids,
        void_color="#e11d48",
        void_alpha=0.45,
        title=(
            f"Continuous Fibers + Overlapping Closed-NURBS Voids\n"
            f"{len(void_rve.cylinders)} fibers, {len(void_rve.voids)} voids | "
            f"void VF={void_res.estimated_void_vf * 100:.1f}% | 3-Axis Periodic"
        ),
    )

    draw_mesh_3d(
        void_mesh,
        fig=fig,
        ax=ax_br,
        cutaway="octant",
        cut_fraction=0.52,
        clip_inclusions=False,
        show_wireframe=True,
        matrix_color="#cbd5e1",
        inclusion_color="#0284c7",
        highlight_void_cavities=True,
        void_cavity_color="#fda4af",
        edge_linewidth=0.20,
        elev=22.0,
        azim=-52.0,
        title=(
            f"Conforming Porous 3D Volume Mesh (Voids Subtracted)\n"
            f"{void_qual.num_elements:,} tets | Fiber VF={void_qual.mesh_volume_fraction * 100:.1f}%, "
            f"Void VF={void_qual.void_volume_fraction * 100:.1f}% | X/Y/Z Periodic Verified"
        ),
    )

    for ax in (ax_tl, ax_tr, ax_ml, ax_mr, ax_bl, ax_br):
        ax.title.set_fontsize(10.0)
        ax.title.set_fontweight("bold")
        ax.title.set_color("#1e293b")
        ax.tick_params(labelsize=8)
    _offset_colorbar(fig, ax_tl, dx=0.024)
    _offset_colorbar(fig, ax_bl, dx=0.024)

    handles = [
        Line2D([0], [0], color="#16a34a", lw=2.0, ls="--", label="Periodic Boundary"),
        Line2D([0], [0], color="#dc2626", lw=2.0, ls="-", label="Finite Wall Boundary"),
        mpatches.Patch(facecolor="#cbd5e1", edgecolor="#334155", label="Matrix Tetrahedra"),
        mpatches.Patch(facecolor="#2563eb", edgecolor="#0f172a", label="Fiber Tetrahedra"),
        mpatches.Patch(facecolor="#ea580c", edgecolor="#0f172a", label="NURBS Particle Tetrahedra"),
        mpatches.Patch(facecolor="#e11d48", alpha=0.50, edgecolor="#881337", label="NURBS Void Cavities"),
        mpatches.Patch(facecolor="#fda4af", edgecolor="#9f1239", label="Subtracted Void Walls"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.008),
        ncol=4,
        fontsize=8.8,
        framealpha=0.96,
        edgecolor="#cbd5e1",
    )

    fig.suptitle(
        "Fiber-Matrix SVE Generator — 3D Microstructure, Porosity & Conforming Mesh Gallery",
        fontsize=15.0,
        fontweight="bold",
        color="#0f172a",
        y=0.98,
    )
    fig.savefig(str(out_path), dpi=180, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)


def main() -> None:
    gallery_dir = REPO_ROOT / "docs" / "assets" / "gallery"
    gallery_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        # 1. 3D Periodic Misaligned Deformable Cylinders
        print("[1/4] Building 3D periodic misaligned deformable cylinders...")
        rve_c1 = deformable_cylinders_periodic_3d.build_rve()
        res_c1 = rve_c1.solve(**deformable_cylinders_periodic_3d.SOLVE_KWARGS)
        vrep_c1 = verify_cylinder_packing(
            rve_c1.cylinders,
            rve_c1.domain,
            min_gap=deformable_cylinders_periodic_3d.SOLVE_KWARGS["min_spacing_ratio"] * 2.0,
        )
        assert res_c1.converged and vrep_c1.passed, f"Case 1 failed: {res_c1}, {vrep_c1}"

        mres_c1 = rve_c1.create_mesh(
            mesh_name=os.path.join(tmpdir, "cylinders_periodic"),
            **deformable_cylinders_periodic_3d.MESH_KWARGS,
        )
        qual_c1 = verify_3d_volume_mesh(mres_c1.msh_path, rve_c1.domain, check_periodicity=True)
        assert qual_c1.passed, f"Case 1 mesh failed: {qual_c1}"
        mdata_c1 = load_3d_mesh_for_plotting(mres_c1.msh_path)

        c1_png = gallery_dir / "cylinders_3d_periodic_misaligned.png"
        _render_cylinder_card(
            rve=rve_c1,
            result=res_c1,
            mesh_data=mdata_c1,
            quality=qual_c1,
            title="3D Periodic Misaligned Deformable Cylinders",
            subtitle="3-axis periodic box with Euler-Bernoulli contact relaxation (VF = 18%, 8 fibers)",
            color_by="misalignment",
            cmap="viridis",
            show_centerlines=False,
            inclusion_color="#2563eb",
            elev=24.0,
            azim=-52.0,
            out_path=c1_png,
        )
        print(f"  Saved {c1_png.relative_to(REPO_ROOT)}")

        # 2. 3D Mixed-Boundary Euler-Bernoulli Fiber Bending + Cylinder Relaxation GIF
        print("[2/4] Building 3D finite/mixed Euler-Bernoulli fiber bending + relaxation GIF...")
        rve_c2 = deformable_cylinders_bending_3d.build_rve()
        cyl_gif = gallery_dir / "cylinders_3d_relaxation.gif"
        res_c2, _ = rve_c2.animate(
            cyl_gif,
            solve_kwargs=deformable_cylinders_bending_3d.SOLVE_KWARGS,
            sample_every=4,
            max_frames=28,
            duration_ms=155,
            hold_final_frames=6,
            figsize=(6.8, 5.6),
            dpi=120,
            orbit_deg=24.0,
            elev=22.0,
            azim=-50.0,
            show_periodic_ghosts=True,
            color_by="deflection",
            ring_points=14,
            axial_samples=20,
        )
        vrep_c2 = verify_cylinder_packing(
            rve_c2.cylinders,
            rve_c2.domain,
            min_gap=deformable_cylinders_bending_3d.SOLVE_KWARGS["min_spacing_ratio"] * 2.0,
        )
        assert res_c2.converged and vrep_c2.passed, f"Case 2 failed: {res_c2}, {vrep_c2}"
        print(f"  Saved {cyl_gif.relative_to(REPO_ROOT)}")

        mres_c2 = rve_c2.create_mesh(
            mesh_name=os.path.join(tmpdir, "cylinders_bending"),
            **deformable_cylinders_bending_3d.MESH_KWARGS,
        )
        qual_c2 = verify_3d_volume_mesh(mres_c2.msh_path, rve_c2.domain, check_periodicity=True)
        assert qual_c2.passed, f"Case 2 mesh failed: {qual_c2}"
        mdata_c2 = load_3d_mesh_for_plotting(mres_c2.msh_path)

        c2_png = gallery_dir / "cylinders_3d_finite_bending.png"
        _render_cylinder_card(
            rve=rve_c2,
            result=res_c2,
            mesh_data=mdata_c2,
            quality=qual_c2,
            title="3D Euler-Bernoulli Fiber Bending (Mixed Boundaries)",
            subtitle="X/Y periodic + finite Z walls with pronounced beam curvature (VF = 20%, 9 fibers)",
            color_by="deflection",
            cmap="plasma",
            show_centerlines=True,
            inclusion_color="#2563eb",
            elev=22.0,
            azim=-50.0,
            out_path=c2_png,
        )
        print(f"  Saved {c2_png.relative_to(REPO_ROOT)}")

        # 2b. 3D Continuous (Infinite-Length) Periodic Wavy Deformable Cylinders
        print("[3/5] Building 3D continuous (infinite-length) periodic wavy deformable cylinders...")
        rve_c3 = continuous_cylinders_3d.build_rve()
        res_c3 = rve_c3.solve(**continuous_cylinders_3d.SOLVE_KWARGS)
        vrep_c3 = verify_cylinder_packing(
            rve_c3.cylinders,
            rve_c3.domain,
            min_gap=continuous_cylinders_3d.SOLVE_KWARGS["min_spacing_ratio"] * 1.8,
        )
        assert res_c3.converged and vrep_c3.passed, f"Continuous case failed: {res_c3}, {vrep_c3}"

        mres_c3 = rve_c3.create_mesh(
            mesh_name=os.path.join(tmpdir, "cylinders_continuous"),
            **continuous_cylinders_3d.MESH_KWARGS,
        )
        qual_c3 = verify_3d_volume_mesh(mres_c3.msh_path, rve_c3.domain, check_periodicity=True)
        assert qual_c3.passed, f"Continuous mesh failed: {qual_c3}"
        mdata_c3 = load_3d_mesh_for_plotting(mres_c3.msh_path)

        c3_png = gallery_dir / "cylinders_3d_continuous.png"
        _render_cylinder_card(
            rve=rve_c3,
            result=res_c3,
            mesh_data=mdata_c3,
            quality=qual_c3,
            title="3D Continuous (Infinite-Length) Wavy Deformable Cylinders",
            subtitle="3-axis periodic continuous fiber composite spanning full RVE thickness (VF = 24%, 8 fibers)",
            color_by="deflection",
            cmap="plasma",
            show_centerlines=True,
            inclusion_color="#0284c7",
            elev=22.0,
            azim=-52.0,
            out_path=c3_png,
        )
        print(f"  Saved {c3_png.relative_to(REPO_ROOT)}")

        # 3. 3D Periodic Closed Irregular NURBS Particles + NURBS Relaxation GIF
        print("[3/4] Building 3D periodic irregular NURBS particles + relaxation GIF...")
        rve_n1 = nurbs_particles_periodic_3d.build_rve()
        sigs_n1 = [p.shape.rigidity_signature() for p in rve_n1.particles]
        nurbs_gif = gallery_dir / "nurbs_3d_relaxation.gif"
        res_n1, _ = rve_n1.animate(
            nurbs_gif,
            solve_kwargs=nurbs_particles_periodic_3d.SOLVE_KWARGS,
            sample_every=1,
            max_frames=26,
            duration_ms=165,
            hold_final_frames=6,
            figsize=(6.8, 5.6),
            dpi=120,
            orbit_deg=24.0,
            elev=24.0,
            azim=-52.0,
            show_periodic_ghosts=True,
            color_by="index",
            num_u=14,
            num_v=22,
        )
        vrep_n1 = verify_nurbs_packing_independent(
            rve_n1.particles,
            rve_n1.domain,
            min_gap=nurbs_particles_periodic_3d.SOLVE_KWARGS["min_spacing_ratio"] * 2.0,
            initial_signatures=sigs_n1,
        )
        assert res_n1.converged and vrep_n1.passed, f"Case 3 failed: {res_n1}, {vrep_n1}"
        print(f"  Saved {nurbs_gif.relative_to(REPO_ROOT)}")

        mres_n1 = rve_n1.create_mesh(
            mesh_name=os.path.join(tmpdir, "nurbs_periodic"),
            **nurbs_particles_periodic_3d.MESH_KWARGS,
        )
        qual_n1 = verify_3d_volume_mesh(mres_n1.msh_path, rve_n1.domain, check_periodicity=True)
        assert qual_n1.passed, f"Case 3 mesh failed: {qual_n1}"
        mdata_n1 = load_3d_mesh_for_plotting(mres_n1.msh_path)

        n1_png = gallery_dir / "nurbs_3d_periodic_particles.png"
        _render_nurbs_card(
            rve=rve_n1,
            result=res_n1,
            mesh_data=mdata_n1,
            quality=qual_n1,
            title="3D Periodic Closed Irregular NURBS Particles",
            subtitle="3-axis periodic watertight genus-0 NURBS shapes with SO(3) relaxation (VF = 16%, 6 particles)",
            color_by="index",
            cmap="turbo",
            inclusion_color="#ea580c",
            elev=24.0,
            azim=-52.0,
            out_path=n1_png,
        )
        print(f"  Saved {n1_png.relative_to(REPO_ROOT)}")

        # 4. 3D Mixed-Boundary Triaxial NURBS Particles
        print("[4/4] Building 3D mixed-boundary triaxial NURBS particles...")
        rve_n2 = nurbs_particles_mixed_3d.build_rve()
        sigs_n2 = [p.shape.rigidity_signature() for p in rve_n2.particles]
        res_n2 = rve_n2.solve(**nurbs_particles_mixed_3d.SOLVE_KWARGS)
        vrep_n2 = verify_nurbs_packing_independent(
            rve_n2.particles,
            rve_n2.domain,
            min_gap=nurbs_particles_mixed_3d.SOLVE_KWARGS["min_spacing_ratio"] * 2.0,
            wall_clearance=nurbs_particles_mixed_3d.SOLVE_KWARGS["wall_clearance"],
            initial_signatures=sigs_n2,
        )
        assert res_n2.converged and vrep_n2.passed, f"Case 4 failed: {res_n2}, {vrep_n2}"

        mres_n2 = rve_n2.create_mesh(
            mesh_name=os.path.join(tmpdir, "nurbs_mixed"),
            **nurbs_particles_mixed_3d.MESH_KWARGS,
        )
        qual_n2 = verify_3d_volume_mesh(mres_n2.msh_path, rve_n2.domain, check_periodicity=True)
        assert qual_n2.passed, f"Case 4 mesh failed: {qual_n2}"
        mdata_n2 = load_3d_mesh_for_plotting(mres_n2.msh_path)

        n2_png = gallery_dir / "nurbs_3d_mixed_boundary.png"
        _render_nurbs_card(
            rve=rve_n2,
            result=res_n2,
            mesh_data=mdata_n2,
            quality=qual_n2,
            title="3D Mixed-Boundary Triaxial NURBS Particles",
            subtitle="X/Y periodic + finite Z walls with custom irregular descriptors (VF = 15%, 7 particles)",
            color_by="sphericity",
            cmap="turbo",
            inclusion_color="#0d9488",
            elev=22.0,
            azim=-50.0,
            out_path=n2_png,
        )
        print(f"  Saved {n2_png.relative_to(REPO_ROOT)}")

        # 6. 3D Periodic Continuous Cylinders + Overlapping Closed-NURBS Voids
        print("[6/8] Building 3D periodic continuous cylinders with overlapping tubular NURBS voids...")
        rve_v1 = voids_in_cylinders_periodic_3d.build_rve()
        res_v1_cyl = rve_v1.solve(min_spacing_ratio=0.06, rigid_mobility=0.25)
        vrep_v1_cyl = verify_cylinder_packing(
            rve_v1.cylinders, rve_v1.domain, min_gap=0.06 * 2.0
        )
        assert res_v1_cyl.converged and vrep_v1_cyl.passed, f"Void-cylinders case failed: {res_v1_cyl}, {vrep_v1_cyl}"

        void_descs_v1 = [
            VoidShapeDescriptor.inter_fiber_tubular(
                equivalent_radius=1.0, elongation=2.2, seed=200 + i
            )
            for i in range(4)
        ]
        res_v1_void = rve_v1.insert_voids(
            num_voids=len(void_descs_v1),
            void_vf=0.08,
            shape_descriptors=void_descs_v1,
            allow_void_overlap=False,
            min_spacing_ratio=0.05,
            seed=voids_in_cylinders_periodic_3d.DEFAULT_SEED + 100,
        )
        avg_vr_v1 = sum(
            v.shape.compute_shape_metrics().equivalent_radius for v in rve_v1.voids
        ) / len(rve_v1.voids)
        vrep_v1_void = verify_void_configuration(
            rve_v1.voids,
            rve_v1.domain,
            allow_void_overlap=False,
            min_gap=0.05 * 2.0 * avg_vr_v1,
            target_void_vf=0.08,
            solid_occupancy_fn=rve_v1.solid_occupancy_fn(),
        )
        assert res_v1_void.converged and vrep_v1_void.passed, f"Void-cylinders voids failed: {res_v1_void}, {vrep_v1_void}"

        mres_v1 = rve_v1.create_mesh(
            mesh_name=os.path.join(tmpdir, "voids_in_cylinders_periodic"),
            mesh_size_factor=0.85,
            check_periodicity=True,
            surface_groups=True,
            anchor_node_groups=True,
            void_surface_group=True,
        )
        qual_v1 = verify_3d_volume_mesh(mres_v1.msh_path, rve_v1.domain, check_periodicity=True)
        assert qual_v1.passed and qual_v1.periodicity_passed, f"Void-cylinders mesh failed: {qual_v1}"
        mdata_v1 = load_3d_mesh_for_plotting(mres_v1.msh_path)

        v1_png = gallery_dir / "voids_3d_cylinders_periodic.png"
        _render_cylinder_card(
            rve=rve_v1,
            result=res_v1_cyl,
            mesh_data=mdata_v1,
            quality=qual_v1,
            title="3D Periodic Continuous Fibers with Matrix Closed-NURBS Voids",
            subtitle="3-axis periodic wavy fibers intact with tubular inter-fiber matrix voids (Void VF = 8%, 4 voids)",
            color_by="deflection",
            cmap="viridis",
            show_centerlines=False,
            inclusion_color="#0284c7",
            elev=22.0,
            azim=-52.0,
            out_path=v1_png,
            voids=rve_v1.voids,
        )
        print(f"  Saved {v1_png.relative_to(REPO_ROOT)}")

        # 7. 3D Mixed-Boundary NURBS Particles + Coalescing Closed-NURBS Voids
        print("[7/8] Building 3D mixed-boundary NURBS particles with coalescing QMC-calibrated voids...")
        rve_v2 = voids_in_nurbs_coalesced_3d.build_rve()
        sigs_v2 = [p.shape.rigidity_signature() for p in rve_v2.particles]
        res_v2_p = rve_v2.solve(min_spacing_ratio=0.06, iterations_max=400)
        vrep_v2_p = verify_nurbs_packing_independent(
            rve_v2.particles,
            rve_v2.domain,
            min_gap=0.06 * 2.0,
            initial_signatures=sigs_v2,
        )
        assert res_v2_p.converged and vrep_v2_p.passed, f"Void-NURBS particles failed: {res_v2_p}, {vrep_v2_p}"

        res_v2_void = rve_v2.insert_voids(
            num_voids=6,
            void_vf=0.10,
            allow_void_overlap=True,
            wall_clearance=None,
            seed=voids_in_nurbs_coalesced_3d.DEFAULT_SEED + 50,
        )
        vrep_v2_void = verify_void_configuration(
            rve_v2.voids,
            rve_v2.domain,
            allow_void_overlap=True,
            wall_clearance=None,
            target_void_vf=0.10,
            vf_tol=0.02,
            solid_occupancy_fn=rve_v2.solid_occupancy_fn(),
        )
        assert res_v2_void.converged and vrep_v2_void.passed, f"Void-NURBS voids failed: {res_v2_void}, {vrep_v2_void}"

        mres_v2 = rve_v2.create_mesh(
            mesh_name=os.path.join(tmpdir, "voids_in_nurbs_coalesced"),
            mesh_size_factor=0.78,
            check_periodicity=True,
            surface_groups=True,
            anchor_node_groups=True,
            void_surface_group=True,
        )
        qual_v2 = verify_3d_volume_mesh(mres_v2.msh_path, rve_v2.domain, check_periodicity=True)
        assert qual_v2.passed and qual_v2.periodicity_passed, f"Void-NURBS mesh failed: {qual_v2}"
        mdata_v2 = load_3d_mesh_for_plotting(mres_v2.msh_path)

        v2_png = gallery_dir / "voids_3d_nurbs_coalesced.png"
        _render_nurbs_card(
            rve=rve_v2,
            result=res_v2_p,
            mesh_data=mdata_v2,
            quality=qual_v2,
            title="3D Mixed-Boundary NURBS Particles with Coalescing Matrix Voids",
            subtitle="X/Y periodic + finite Z walls with particles intact and coalesced matrix voids calibrated via QMC (Void VF = 10%)",
            color_by="sphericity",
            cmap="turbo",
            inclusion_color="#ea580c",
            elev=22.0,
            azim=-50.0,
            out_path=v2_png,
            voids=rve_v2.voids,
        )
        print(f"  Saved {v2_png.relative_to(REPO_ROOT)}")

        # 8. Standalone 3D Void SO(3) Packing Relaxation GIF
        print("[8/8] Building 3D closed-NURBS void packing relaxation GIF...")
        void_anim_descs = [
            VoidShapeDescriptor.inter_fiber_tubular(
                equivalent_radius=1.0, elongation=2.0, seed=50 + i
            )
            for i in range(6)
        ]
        rve_v_anim = VoidPackingRVE3D()
        rve_v_anim.initialize_box_rve(
            num_voids=len(void_anim_descs),
            void_vf=0.14,
            boundary_type=BoundaryType.PERIODIC,
            shape_descriptors=void_anim_descs,
            allow_void_overlap=False,
            seed=17,
        )
        void_gif = gallery_dir / "voids_3d_relaxation.gif"
        res_v_anim, _ = rve_v_anim.animate(
            void_gif,
            solve_kwargs={"min_spacing_ratio": 0.05, "iterations_max": 300},
            sample_every=1,
            max_frames=24,
            duration_ms=165,
            hold_final_frames=6,
            figsize=(6.8, 5.6),
            dpi=120,
            orbit_deg=24.0,
            elev=24.0,
            azim=-52.0,
            show_periodic_ghosts=True,
            num_u=14,
            num_v=22,
        )
        assert res_v_anim.converged, f"Void animation failed: {res_v_anim}"
        print(f"  Saved {void_gif.relative_to(REPO_ROOT)}")

        # 9. 3x2 Gallery Overview Grid (cylinders, NURBS particles, and porous void RVEs)
        overview_png = gallery_dir / "gallery_3d_overview.png"
        _render_overview_grid(
            cyl_rve=rve_c2,
            cyl_res=res_c2,
            cyl_mesh=mdata_c2,
            cyl_qual=qual_c2,
            nurbs_rve=rve_n1,
            nurbs_res=res_n1,
            nurbs_mesh=mdata_n1,
            nurbs_qual=qual_n1,
            void_rve=rve_v1,
            void_res=res_v1_void,
            void_mesh=mdata_v1,
            void_qual=qual_v1,
            out_path=overview_png,
        )
        print(f"Saved 3D gallery overview: {overview_png.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
