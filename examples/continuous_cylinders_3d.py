"""3D Continuous (Infinite-Length) Deformable Cylinder RVE Example.

Generates a 3-axis periodic 3D RVE of infinite-length continuous fibers
(``continuous=True`` / ``fiber_length=math.inf``) with periodic sinusoidal
waviness and Euler-Bernoulli contact bending, verifies packing clearances,
beam equilibrium, and C1 z-periodicity, exports a conforming 3D periodic
tetrahedral volume mesh (X/Y/Z periodic nodes verified), and saves static
microstructure/mesh figures and a relaxation GIF into ``examples/output/``.

For straight misaligned continuous fibers (non-periodic along z), pass
``boundary_type={"x": BoundaryType.PERIODIC, "y": BoundaryType.PERIODIC,
"z": BoundaryType.FINITE}`` with ``continuous=True``.

Run from the repository root:
    LIBGL_ALWAYS_SOFTWARE=1 MPLBACKEND=Agg python examples/continuous_cylinders_3d.py
"""

from pathlib import Path
import sys

sys.path.insert(0, Path(__file__).resolve().parent.parent.as_posix())

from fiber_matrix import (
    BoundaryType,
    DeformableCylinderRVE3D,
    save_cylinders_figure_3d,
    save_mesh_figure_3d,
    verify_3d_volume_mesh,
    verify_cylinder_packing,
)

DEFAULT_SEED = 37

SOLVE_KWARGS = dict(
    min_spacing_ratio=0.07,
    iterations_max=600,
    bending_relaxation=0.25,
    rigid_mobility=0.25,
)

MESH_KWARGS = dict(
    mesh_size_factor=0.95,
    check_periodicity=True,
    surface_groups=True,
    interface_group=True,
    anchor_node_groups=True,
)


def build_rve(seed: int = DEFAULT_SEED) -> DeformableCylinderRVE3D:
    """Build a deterministic 3-axis periodic continuous-fiber deformable cylinder RVE."""
    rve = DeformableCylinderRVE3D()
    rve.initialize_box_rve(
        num_fibers=8,
        vf=0.24,
        avg_diam=1.8,
        aspect_ratios=(1.0, 1.0, 1.4),
        continuous=True,
        boundary_type=BoundaryType.PERIODIC,
        misalignment_std_deg=7.5,
        max_misalignment_deg=16.0,
        num_elements=12,
        seed=seed,
    )
    return rve


def main() -> None:
    output_dir = Path(__file__).resolve().parent / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(__file__).stem

    rve = build_rve(seed=DEFAULT_SEED)
    print(f"Domain dimensions: {rve.domain.dims} (continuous fibers={len(rve.cylinders)})")

    result, gif_path = rve.animate(
        output_dir / f"{stem}.gif",
        solve_kwargs=SOLVE_KWARGS,
        max_frames=24,
        duration_ms=160,
        color_by="deflection",
    )
    print(
        f"Converged={result.converged} in {result.iterations} iterations | "
        f"RMS tangent misalignment={result.mean_rms_tangent_misalignment_deg:.2f} deg | "
        f"max deflection={result.max_deflection:.4f} | saved {gif_path.name}"
    )

    pack_report = verify_cylinder_packing(
        rve.cylinders,
        rve.domain,
        min_gap=SOLVE_KWARGS["min_spacing_ratio"] * 1.8,
    )
    assert pack_report.passed, f"Packing verification failed: {pack_report}"
    print(
        f"Packing verified: min_clearance={pack_report.min_clearance:.4f}, "
        f"max_eq_residual={pack_report.max_equilibrium_residual:.2e}"
    )

    micro_png = save_cylinders_figure_3d(
        rve.cylinders,
        rve.domain,
        output_dir / f"{stem}_microstructure.png",
        color_by="deflection",
        cmap="plasma",
        show_periodic_ghosts=True,
        title="3D Continuous Periodic Wavy Deformable Cylinders",
    )
    print(f"Saved microstructure figure: {micro_png.name}")

    mesh_prefix = str(output_dir / stem)
    mesh_res = rve.create_mesh(mesh_name=mesh_prefix, **MESH_KWARGS)
    quality = verify_3d_volume_mesh(
        mesh_res.msh_path, rve.domain, check_periodicity=True
    )
    assert quality.passed, f"3D mesh quality verification failed: {quality}"
    print(
        f"Mesh verified: {quality.num_nodes:,} nodes, {quality.num_elements:,} tets, "
        f"VF={quality.mesh_volume_fraction * 100:.1f}%, "
        f"periodicity_passed={quality.periodicity_passed}"
    )

    mesh_png = save_mesh_figure_3d(
        mesh_res.msh_path,
        output_dir / f"{stem}_mesh.png",
        cutaway="octant",
        inclusion_color="#0284c7",
        title="Conforming 3D Periodic Continuous-Fiber Mesh (Octant Cutaway)",
    )
    print(f"Saved 3D mesh figure: {mesh_png.name}")


if __name__ == "__main__":
    main()
