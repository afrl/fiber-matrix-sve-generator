"""3D Periodic Continuous Deformable Cylinders with Matrix-Only Closed-NURBS Voids.

Generates a 3-axis periodic 3D continuous wavy fiber composite RVE, inserts
prolate inter-fiber closed-NURBS void cavities that may touch/wrap around fibers,
subtracts the voids from the Matrix only via unified OpenCASCADE General Fuse
boolean fragmentation (keeping all fibers completely intact), verifies 3-axis
perforated periodic node correspondence and volume conservation, and exports
static microstructure + cutaway mesh figures into ``examples/output/``.

Run from the repository root:
    LIBGL_ALWAYS_SOFTWARE=1 MPLBACKEND=Agg python examples/voids_in_cylinders_periodic_3d.py
"""

from pathlib import Path
import sys

sys.path.insert(0, Path(__file__).resolve().parent.parent.as_posix())

from fiber_matrix import (
    BoundaryType,
    DeformableCylinderRVE3D,
    VoidShapeDescriptor,
    save_cylinders_figure_3d,
    save_mesh_figure_3d,
    verify_3d_volume_mesh,
    verify_cylinder_packing,
    verify_void_configuration,
)

DEFAULT_SEED = 23


def build_rve(seed: int = DEFAULT_SEED) -> DeformableCylinderRVE3D:
    """Build a 3-axis periodic continuous cylinder RVE with tubular NURBS voids."""
    rve = DeformableCylinderRVE3D()
    rve.initialize_box_rve(
        num_fibers=6,
        vf=0.22,
        avg_diam=2.0,
        aspect_ratios=(1.0, 1.0, 1.35),
        continuous=True,
        boundary_type=BoundaryType.PERIODIC,
        misalignment_std_deg=6.5,
        num_elements=10,
        seed=seed,
    )
    return rve


def main() -> None:
    output_dir = Path(__file__).resolve().parent / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(__file__).stem

    rve = build_rve(seed=DEFAULT_SEED)
    cyl_res = rve.solve(min_spacing_ratio=0.06, rigid_mobility=0.25)
    cyl_rep = verify_cylinder_packing(rve.cylinders, rve.domain, min_gap=0.06 * 2.0)
    assert cyl_res.converged and cyl_rep.passed

    void_descs = [
        VoidShapeDescriptor.inter_fiber_tubular(
            equivalent_radius=1.0, elongation=2.2, seed=200 + i
        )
        for i in range(4)
    ]
    void_res = rve.insert_voids(
        num_voids=len(void_descs),
        void_vf=0.08,
        shape_descriptors=void_descs,
        allow_void_overlap=False,
        min_spacing_ratio=0.05,
        seed=DEFAULT_SEED + 100,
    )
    avg_vr = sum(v.shape.compute_shape_metrics().equivalent_radius for v in rve.voids) / len(rve.voids)
    void_rep = verify_void_configuration(
        rve.voids,
        rve.domain,
        allow_void_overlap=False,
        min_gap=0.05 * 2.0 * avg_vr,
        target_void_vf=0.08,
        solid_occupancy_fn=rve.solid_occupancy_fn(),
    )
    assert void_res.converged and void_rep.passed

    micro_png = save_cylinders_figure_3d(
        rve.cylinders,
        rve.domain,
        output_dir / f"{stem}_microstructure.png",
        voids=rve.voids,
        color_by="deflection",
        title="3D Periodic Continuous Cylinders + Tubular NURBS Voids",
    )

    mesh_prefix = str(output_dir / stem)
    mesh_res = rve.create_mesh(
        mesh_name=mesh_prefix,
        mesh_size_factor=0.85,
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
        title="Conforming Porous 3D Periodic Cylinder Mesh (Voids Subtracted)",
    )
    print(
        f"Saved {micro_png.name} & {mesh_png.name} | "
        f"void_vf={mesh_res.void_volume_fraction:.3f}, "
        f"eff_fiber_vf={mesh_res.effective_inclusion_vf:.3f}"
    )


if __name__ == "__main__":
    main()
