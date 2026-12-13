"""3D Mixed-Boundary Irregular NURBS Particles with Coalescing Matrix Voids.

Generates a mixed-boundary 3D RVE (PERIODIC in x/y, FINITE top/bottom walls in z)
populated with irregular closed-NURBS particles, inserts overlapping closed-NURBS
voids (`allow_void_overlap=True`) calibrated via solid-masked Halton QMC
winding-number search to achieve target matrix porosity (`void_vf=0.10`),
subtracts coalesced cavities from the matrix only (keeping all particles intact),
and exports static figures into ``examples/output/``.

Run from the repository root:
    LIBGL_ALWAYS_SOFTWARE=1 MPLBACKEND=Agg python examples/voids_in_nurbs_coalesced_3d.py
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
    verify_void_configuration,
)

DEFAULT_SEED = 31


def build_rve(seed: int = DEFAULT_SEED) -> RigidNURBSPackingRVE3D:
    """Build a mixed-boundary irregular NURBS particle RVE."""
    rve = RigidNURBSPackingRVE3D()
    rve.initialize_box_rve(
        num_particles=5,
        vf=0.15,
        equivalent_radius=1.0,
        boundary_type={
            "x": BoundaryType.PERIODIC,
            "y": BoundaryType.PERIODIC,
            "z": BoundaryType.FINITE,
        },
        roughness=0.22,
        angularity=0.42,
        seed=seed,
    )
    return rve


def main() -> None:
    output_dir = Path(__file__).resolve().parent / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(__file__).stem

    rve = build_rve(seed=DEFAULT_SEED)
    res = rve.solve(min_spacing_ratio=0.06, iterations_max=400)
    rep = verify_nurbs_packing_independent(
        rve.particles, rve.domain, min_gap=0.06 * 2.0
    )
    assert res.converged and rep.passed

    void_res = rve.insert_voids(
        num_voids=6,
        void_vf=0.10,
        allow_void_overlap=True,
        wall_clearance=None,  # Allow open surface pores on FINITE top/bottom walls
        seed=DEFAULT_SEED + 50,
    )
    void_rep = verify_void_configuration(
        rve.voids,
        rve.domain,
        allow_void_overlap=True,
        wall_clearance=None,
        target_void_vf=0.10,
        vf_tol=0.02,
        solid_occupancy_fn=rve.solid_occupancy_fn(),
    )
    assert void_res.converged and void_rep.passed

    micro_png = save_nurbs_figure_3d(
        rve.particles,
        rve.domain,
        output_dir / f"{stem}_microstructure.png",
        voids=rve.voids,
        color_by="sphericity",
        title="3D Mixed-Boundary NURBS Particles + Coalescing Voids",
    )

    mesh_prefix = str(output_dir / stem)
    mesh_res = rve.create_mesh(
        mesh_name=mesh_prefix,
        mesh_size_factor=0.78,
        check_periodicity=True,
        surface_groups=True,
        anchor_node_groups=True,
        void_surface_group=True,
    )
    quality = verify_3d_volume_mesh(
        mesh_res.msh_path, rve.domain, check_periodicity=True
    )
    assert quality.passed and quality.periodicity_passed

    mesh_png = save_mesh_figure_3d(
        mesh_res.msh_path,
        output_dir / f"{stem}_mesh.png",
        cutaway="octant",
        inclusion_color="#ea580c",
        title="Conforming Mixed-Boundary NURBS Mesh with Subtracted Coalesced Voids",
    )
    print(
        f"Saved {micro_png.name} & {mesh_png.name} | "
        f"void_vf={mesh_res.void_volume_fraction:.3f}, "
        f"eff_particle_vf={mesh_res.effective_inclusion_vf:.3f}"
    )


if __name__ == "__main__":
    main()
