"""3D Mixed-Boundary High-Irregularity Triaxial NURBS Particle RVE Example.

Generates a mixed-boundary 3D RVE (PERIODIC in x/y, FINITE top/bottom walls in
z) populated with 7 custom triaxial closed irregular NURBS particles defined via
explicit ``ParticleShapeDescriptor`` parameters. Solves non-overlapping rigid
translation and SO(3) rotation with wall clearance, verifies packing and
conforming x/y-periodic 3D volume meshing, and saves figures into
``examples/output/``.

Run from the repository root:
    LIBGL_ALWAYS_SOFTWARE=1 MPLBACKEND=Agg python examples/nurbs_particles_mixed_3d.py
"""

from pathlib import Path
import sys

sys.path.insert(0, Path(__file__).resolve().parent.parent.as_posix())

from fiber_matrix import (
    BoundaryType,
    ParticleShapeDescriptor,
    RigidNURBSPackingRVE3D,
    save_mesh_figure_3d,
    save_nurbs_figure_3d,
    verify_3d_volume_mesh,
    verify_nurbs_packing_independent,
)

DEFAULT_SEED = 15

# (aspect_a, aspect_b, aspect_c, roughness, angularity, equivalent_radius)
TRIAXIAL_SPECS = (
    (1.45, 1.00, 0.68, 0.24, 0.50, 1.08),
    (1.30, 0.95, 0.72, 0.26, 0.45, 0.96),
    (1.50, 1.05, 0.65, 0.22, 0.52, 1.04),
    (1.25, 1.00, 0.78, 0.28, 0.48, 0.92),
    (1.40, 0.92, 0.70, 0.25, 0.55, 1.02),
    (1.35, 1.08, 0.66, 0.23, 0.46, 0.98),
    (1.20, 1.00, 0.75, 0.27, 0.50, 1.00),
)

SOLVE_KWARGS = dict(
    min_spacing_ratio=0.06,
    wall_clearance=0.08,
    iterations_max=400,
)

MESH_KWARGS = dict(
    mesh_size_factor=0.72,
    check_periodicity=True,
    surface_groups=True,
    anchor_node_groups=True,
)


def build_rve(seed: int = DEFAULT_SEED) -> RigidNURBSPackingRVE3D:
    """Build a deterministic mixed-boundary triaxial NURBS particle RVE."""
    descriptors = [
        ParticleShapeDescriptor(
            equivalent_radius=r_eq,
            aspect_ratios=(a, b, c),
            roughness=rough,
            angularity=ang,
            lobe_modes=4,
            seed=seed * 100 + idx + 1,
        )
        for idx, (a, b, c, rough, ang, r_eq) in enumerate(TRIAXIAL_SPECS)
    ]

    rve = RigidNURBSPackingRVE3D()
    rve.initialize_box_rve(
        num_particles=len(descriptors),
        vf=0.15,
        aspect_ratios=(1.15, 1.15, 0.95),
        boundary_type={
            "left": BoundaryType.PERIODIC,
            "right": BoundaryType.PERIODIC,
            "front": BoundaryType.PERIODIC,
            "back": BoundaryType.PERIODIC,
            "bottom": BoundaryType.FINITE,
            "top": BoundaryType.FINITE,
        },
        shape_descriptors=descriptors,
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

    result = rve.solve(**SOLVE_KWARGS)
    print(
        f"Converged={result.converged} in {result.iterations} iterations | "
        f"total translation={result.total_translation:.3f} | "
        f"total rotation={result.total_rotation_rad:.3f} rad"
    )

    pack_report = verify_nurbs_packing_independent(
        rve.particles,
        rve.domain,
        min_gap=SOLVE_KWARGS["min_spacing_ratio"] * 2.0,
        wall_clearance=SOLVE_KWARGS["wall_clearance"],
        initial_signatures=initial_sigs,
    )
    assert pack_report.passed, f"NURBS packing verification failed: {pack_report}"
    print(
        f"Packing verified: min_clearance={pack_report.min_clearance:.4f}, "
        f"max_wall_viol={pack_report.max_boundary_violation:.2e}, "
        f"rigidity_preserved={pack_report.rigidity_preserved}"
    )

    # Save static 3D microstructure figure colored by particle sphericity
    micro_png = save_nurbs_figure_3d(
        rve.particles,
        rve.domain,
        output_dir / f"{stem}_microstructure.png",
        color_by="sphericity",
        cmap="turbo",
        show_periodic_ghosts=True,
        title="3D Mixed-Boundary Triaxial NURBS Particles",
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
        inclusion_color="#0d9488",
        title="Conforming 3D Mixed-Boundary NURBS Mesh (Octant Cutaway)",
    )
    print(f"Saved 3D mesh figure: {mesh_png.name}")


if __name__ == "__main__":
    main()
