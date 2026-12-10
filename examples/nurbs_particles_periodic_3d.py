"""3D Periodic Irregular Closed NURBS Particle RVE Example.

Generates a 3-axis periodic 3D RVE of distinct watertight genus-0 irregular
NURBS particles, resolves overlaps via rigid-body translation and SO(3)
quaternion rotation, independently verifies non-overlap and strict rigidity,
generates a conforming 3-axis periodic 3D volume mesh via exact Boehm-split
NURBS solids, and saves static figures + a relaxation GIF into ``examples/output/``.

Run from the repository root:
    LIBGL_ALWAYS_SOFTWARE=1 MPLBACKEND=Agg python examples/nurbs_particles_periodic_3d.py
"""

from pathlib import Path
import sys

sys.path.insert(0, Path(__file__).resolve().parent.parent.as_posix())

from fiber_matrix import (
    BoundaryType,
    RigidNURBSPackingRVE3D,
    save_mesh_figure_3d,
    save_nurbs_figure_3d,
    verify_3d_volume_mesh,
    verify_nurbs_packing_independent,
)

DEFAULT_SEED = 11

SOLVE_KWARGS = dict(
    min_spacing_ratio=0.06,
    iterations_max=400,
)

MESH_KWARGS = dict(
    mesh_size_factor=0.72,
    check_periodicity=True,
    surface_groups=True,
    anchor_node_groups=True,
)


def build_rve(seed: int = DEFAULT_SEED) -> RigidNURBSPackingRVE3D:
    """Build a deterministic 3-axis periodic irregular closed NURBS particle RVE."""
    rve = RigidNURBSPackingRVE3D()
    rve.initialize_box_rve(
        num_particles=6,
        vf=0.16,
        equivalent_radius=1.0,
        aspect_ratios=(1.0, 1.0, 1.0),
        boundary_type=BoundaryType.PERIODIC,
        roughness=0.22,
        angularity=0.45,
        seed=seed,
    )
    return rve


def main() -> None:
    output_dir = Path(__file__).resolve().parent / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(__file__).stem

    rve = build_rve(seed=DEFAULT_SEED)
    initial_sigs = [p.shape.rigidity_signature() for p in rve.particles]
    print(f"Domain dimensions: {rve.domain.dims}")

    # Solve while recording rigid-body + SO(3) relaxation GIF
    result, gif_path = rve.animate(
        output_dir / f"{stem}.gif",
        solve_kwargs=SOLVE_KWARGS,
        max_frames=26,
        duration_ms=165,
        color_by="index",
    )
    print(
        f"Converged={result.converged} in {result.iterations} iterations | "
        f"total translation={result.total_translation:.3f} | "
        f"total rotation={result.total_rotation_rad:.3f} rad | "
        f"saved {gif_path.name}"
    )

    pack_report = verify_nurbs_packing_independent(
        rve.particles,
        rve.domain,
        min_gap=SOLVE_KWARGS["min_spacing_ratio"] * 2.0,
        initial_signatures=initial_sigs,
    )
    assert pack_report.passed, f"NURBS packing verification failed: {pack_report}"
    print(
        f"Packing verified: min_clearance={pack_report.min_clearance:.4f}, "
        f"rigidity_preserved={pack_report.rigidity_preserved}"
    )

    # Save static 3D microstructure figure
    micro_png = save_nurbs_figure_3d(
        rve.particles,
        rve.domain,
        output_dir / f"{stem}_microstructure.png",
        color_by="index",
        show_periodic_ghosts=True,
        title="3D Periodic Closed Irregular NURBS Particles",
    )
    print(f"Saved microstructure figure: {micro_png.name}")

    # Generate conforming 3-axis periodic 3D volume mesh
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
        inclusion_color="#ea580c",
        title="Conforming 3D Periodic NURBS Particle Mesh (Octant Cutaway)",
    )
    print(f"Saved 3D mesh figure: {mesh_png.name}")


if __name__ == "__main__":
    main()
