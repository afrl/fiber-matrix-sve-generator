"""3D Mixed-Boundary Euler-Bernoulli Fiber Bending RVE Example.

Demonstrates pronounced Euler-Bernoulli beam bending curvature in a 3D box RVE
combining PERIODIC lateral boundaries (x/y) with FINITE top/bottom walls (z)
and elevated fiber misalignment. Generates a conforming 3D volume mesh with
verified x/y periodic node correspondence and saves figures + relaxation GIF
into ``examples/output/``.

Run from the repository root:
    LIBGL_ALWAYS_SOFTWARE=1 MPLBACKEND=Agg python examples/deformable_cylinders_bending_3d.py
"""

from pathlib import Path
import sys

sys.path.insert(0, Path(__file__).resolve().parent.parent.as_posix())

from fiber_matrix import (
    BeamEndCondition,
    BoundaryType,
    DeformableCylinderRVE3D,
    save_cylinders_figure_3d,
    save_mesh_figure_3d,
    verify_3d_volume_mesh,
    verify_cylinder_packing,
)

DEFAULT_SEED = 13

SOLVE_KWARGS = dict(
    min_spacing_ratio=0.06,
    iterations_max=700,
    bending_relaxation=0.28,
    rigid_mobility=0.01,
)

MESH_KWARGS = dict(
    mesh_size_factor=0.95,
    check_periodicity=True,
    surface_groups=True,
    anchor_node_groups=True,
)


def build_rve(seed: int = DEFAULT_SEED) -> DeformableCylinderRVE3D:
    """Build a deterministic mixed-boundary deformable cylinder RVE with strong bending."""
    rve = DeformableCylinderRVE3D()
    rve.initialize_box_rve(
        num_fibers=9,
        vf=0.20,
        avg_diam=2.0,
        aspect_ratios=(1.0, 1.0, 1.50),
        fiber_length_ratio=0.78,
        boundary_type={
            "left": BoundaryType.PERIODIC,
            "right": BoundaryType.PERIODIC,
            "front": BoundaryType.PERIODIC,
            "back": BoundaryType.PERIODIC,
            "bottom": BoundaryType.FINITE,
            "top": BoundaryType.FINITE,
        },
        misalignment_std_deg=14.0,
        max_misalignment_deg=28.0,
        end_condition=BeamEndCondition.SIMPLY_SUPPORTED,
        num_elements=12,
        seed=seed,
    )
    return rve


def main() -> None:
    output_dir = Path(__file__).resolve().parent / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(__file__).stem

    rve = build_rve(seed=DEFAULT_SEED)
    print(f"Domain dimensions: {rve.domain.dims}")

    # Solve while recording relaxation animation showing progressive beam bending
    result, gif_path = rve.animate(
        output_dir / f"{stem}.gif",
        solve_kwargs=SOLVE_KWARGS,
        sample_every=4,
        max_frames=28,
        duration_ms=150,
        color_by="deflection",
    )
    print(
        f"Converged={result.converged} in {result.iterations} iterations | "
        f"max deflection={result.max_deflection:.4f} | "
        f"mean bending angle={result.mean_max_bending_angle_deg:.2f} deg | "
        f"saved {gif_path.name}"
    )

    pack_report = verify_cylinder_packing(
        rve.cylinders,
        rve.domain,
        min_gap=SOLVE_KWARGS["min_spacing_ratio"] * 2.0,
    )
    assert pack_report.passed, f"Packing verification failed: {pack_report}"
    print(
        f"Packing verified: min_clearance={pack_report.min_clearance:.4f}, "
        f"max_eq_residual={pack_report.max_equilibrium_residual:.2e}"
    )

    # Save static 3D bent-fiber microstructure figure
    micro_png = save_cylinders_figure_3d(
        rve.cylinders,
        rve.domain,
        output_dir / f"{stem}_microstructure.png",
        color_by="deflection",
        cmap="plasma",
        show_periodic_ghosts=True,
        show_centerlines=True,
        title="3D Euler-Bernoulli Fiber Bending (Mixed Boundaries)",
    )
    print(f"Saved microstructure figure: {micro_png.name}")

    # Generate conforming 3D volume mesh with x/y periodicity verification
    mesh_prefix = str(output_dir / stem)
    mesh_res = rve.create_mesh(mesh_name=mesh_prefix, **MESH_KWARGS)
    quality = verify_3d_volume_mesh(
        mesh_res.msh_path, rve.domain, check_periodicity=True
    )
    assert quality.passed, f"3D mesh quality verification failed: {quality}"
    print(
        f"Mesh verified: {quality.num_nodes:,} nodes, {quality.num_elements:,} tets, "
        f"VF={quality.mesh_volume_fraction * 100:.1f}%, "
        f"shared_interface_faces={quality.shared_interface_face_count:,}, "
        f"periodicity_passed={quality.periodicity_passed}"
    )

    # Save cutaway 3D mesh figure
    mesh_png = save_mesh_figure_3d(
        mesh_res.msh_path,
        output_dir / f"{stem}_mesh.png",
        cutaway="octant",
        title="Conforming 3D Curved-Fiber Mesh (Octant Cutaway)",
    )
    print(f"Saved 3D mesh figure: {mesh_png.name}")


if __name__ == "__main__":
    main()
