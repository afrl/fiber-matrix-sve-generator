"""2D Irregular Solid Inclusions and Voids with Minimum Inter-Shape Clearance.

Demonstrates:
1. Periodic 2D irregular solid particle packing (``ParticleShapeDescriptor2D``,
   ``IrregularParticleRVE2D``) with explicit minimum boundary-to-boundary
   clearance ``min_distance > 0`` plus secondary interstitial matrix pores
   (``VoidShapeDescriptor2D``, ``rve.insert_pores``), verified via
   ``compute_2d_packing_clearance`` and meshed with ``IrregularMesher2D``.
2. Finite-wall 2D porous matrix RVE (``VoidPackingRVE2D``) populated with
   elongated and circular irregular voids enforcing ``min_distance > 0``,
   verified via ``verify_2d_mesh``.

Run from the repository root:
    LIBGL_ALWAYS_SOFTWARE=1 MPLBACKEND=Agg python examples/irregular_shapes_and_voids_2d.py
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Optional

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon
import numpy as np

sys.path.insert(0, Path(__file__).resolve().parent.parent.as_posix())

from fiber_matrix import (
    BoundaryType,
    IrregularParticleRVE2D,
    ParticleShapeDescriptor2D,
    VoidPackingRVE2D,
    VoidShapeDescriptor2D,
    compute_2d_packing_clearance,
    verify_2d_mesh,
)

DEFAULT_SEED = 42


def build_rve(
    seed: int = DEFAULT_SEED,
    *,
    num_particles: int = 6,
    vf: float = 0.32,
    min_distance: float = 0.18,
) -> IrregularParticleRVE2D:
    """Build and solve a periodic 2D irregular particle RVE with minimum clearance."""
    descriptors = [
        ParticleShapeDescriptor2D(
            equivalent_radius=1.0,
            aspect_ratio=1.20 + 0.12 * (i % 3),
            roughness=0.20,
            lobe_modes=5,
            angularity=0.24,
            is_polygonal=(i % 4 == 3),
            corner_radius=0.06 if (i % 4 == 3) else 0.0,
            seed=seed + 10 * i,
        )
        for i in range(num_particles)
    ]
    rve = IrregularParticleRVE2D()
    rve.initialize_rectangle_rve(
        num_particles=num_particles,
        vf=vf,
        boundary_type=BoundaryType.PERIODIC,
        shape_descriptors=descriptors,
        seed=seed,
    )
    res = rve.solve(min_distance=min_distance, seed=seed)
    if not res.converged:
        raise RuntimeError("Periodic 2D irregular particle packing did not converge.")
    return rve


def _plot_2d_rve_panel(
    ax: plt.Axes,
    boundaries,
    inclusions,
    voids,
    title: str,
) -> None:
    for b in boundaries:
        p0, p1 = b.points[0], b.points[1]
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color="#1e293b", lw=1.6, zorder=4)

    for inc in inclusions:
        poly = inc.world_outer_polygon(160)
        ax.add_patch(
            MplPolygon(
                poly,
                closed=True,
                facecolor="#2563eb",
                edgecolor="#0f172a",
                alpha=0.80,
                lw=1.0,
                zorder=2,
            )
        )

    for pore in voids:
        poly = pore.world_polygon(160)
        ax.add_patch(
            MplPolygon(
                poly,
                closed=True,
                facecolor="#fef2f2",
                edgecolor="#dc2626",
                linestyle="--",
                alpha=0.92,
                lw=1.2,
                zorder=3,
            )
        )

    ax.set_aspect("equal", adjustable="box")
    ax.set_title(title, fontsize=10.5)
    ax.set_xlabel("x")
    ax.set_ylabel("y")


def main(output_dir: Optional[Path] = None) -> None:
    out_dir = (
        Path(output_dir)
        if output_dir is not None
        else Path(__file__).resolve().parent / "output"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(__file__).stem

    # 1. Periodic 2D irregular solid particles + interstitial irregular pores
    min_particle_dist = 0.18
    min_pore_dist = 0.12
    hybrid_rve = build_rve(seed=DEFAULT_SEED, min_distance=min_particle_dist)
    part_clearance = hybrid_rve.verify(min_distance=min_particle_dist)
    assert part_clearance.passed

    pore_descs = [
        VoidShapeDescriptor2D.interstitial_pore(equivalent_radius=0.45, seed=300 + i)
        for i in range(3)
    ]
    pore_res = hybrid_rve.insert_pores(
        num_pores=len(pore_descs),
        void_vf=0.04,
        min_distance=min_pore_dist,
        shape_descriptors=pore_descs,
        avoid_particles=True,
        seed=DEFAULT_SEED + 100,
    )
    assert pore_res.converged

    all_shapes = [*hybrid_rve.particles, *hybrid_rve.pores]
    combined_clearance = compute_2d_packing_clearance(
        all_shapes,
        hybrid_rve.boundaries,
        min_distance=min_pore_dist,
    )
    assert combined_clearance.passed

    hybrid_mesh = hybrid_rve.create_mesh(
        mesh_name=str(out_dir / f"{stem}_periodic_hybrid"),
        mesh_size_factor=0.55,
        check_periodicity=True,
        interface_group=True,
        void_boundary_group=True,
        visualize_gui=False,
    )
    hybrid_quality = verify_2d_mesh(
        hybrid_mesh.msh_path,
        hybrid_rve.boundaries,
        check_periodicity=True,
        has_voids=True,
    )
    assert hybrid_quality.passed and hybrid_quality.periodicity_passed

    # 2. Finite-wall standalone 2D porous matrix RVE with irregular voids
    min_void_dist = 0.15
    void_descs = [
        (
            VoidShapeDescriptor2D.elongated_pore(
                equivalent_radius=0.85, aspect_ratio=2.0, seed=500 + i
            )
            if i % 2 == 0
            else VoidShapeDescriptor2D.circular_pore(
                equivalent_radius=0.80, roughness=0.12, seed=500 + i
            )
        )
        for i in range(5)
    ]
    porous_rve = VoidPackingRVE2D()
    porous_rve.initialize_rectangle_rve(
        num_voids=len(void_descs),
        void_vf=0.13,
        boundary_type=BoundaryType.FINITE,
        shape_descriptors=void_descs,
        allow_void_overlap=False,
        wall_clearance=0.10,
        seed=DEFAULT_SEED + 5,
    )
    void_pack = porous_rve.solve(min_distance=min_void_dist, seed=DEFAULT_SEED + 5)
    void_clearance = porous_rve.verify(min_distance=min_void_dist)
    assert void_pack.converged and void_clearance.passed

    porous_mesh = porous_rve.create_mesh(
        mesh_name=str(out_dir / f"{stem}_finite_porous"),
        mesh_size_factor=0.55,
        check_periodicity=False,
        void_boundary_group=True,
        visualize_gui=False,
    )
    porous_quality = verify_2d_mesh(
        porous_mesh.msh_path,
        porous_rve.boundaries,
        check_periodicity=False,
        has_voids=True,
    )
    assert porous_quality.passed

    # 3. Save summary visualization
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.8), dpi=160)
    _plot_2d_rve_panel(
        axes[0],
        hybrid_rve.boundaries,
        hybrid_rve.particles,
        hybrid_rve.pores,
        f"Periodic Irregular Particles + Pores\n"
        f"(d_min={combined_clearance.min_pairwise_distance:.3f}, "
        f"VF={hybrid_mesh.inclusion_area_fraction:.3f}, "
        f"Void={hybrid_mesh.void_area_fraction:.3f})",
    )
    _plot_2d_rve_panel(
        axes[1],
        porous_rve.boundaries,
        [],
        porous_rve.voids,
        f"Finite Irregular Porous Matrix RVE\n"
        f"(d_min={void_clearance.min_pairwise_distance:.3f}, "
        f"Void VF={porous_mesh.void_area_fraction:.3f})",
    )
    fig.tight_layout()
    fig_path = out_dir / f"{stem}.png"
    fig.savefig(fig_path)
    plt.close(fig)

    print(
        f"Saved {fig_path.name} | "
        f"periodic hybrid elements={hybrid_mesh.num_elements} "
        f"(min_d={combined_clearance.min_pairwise_distance:.3f}), "
        f"finite porous elements={porous_mesh.num_elements} "
        f"(min_d={void_clearance.min_pairwise_distance:.3f})"
    )


if __name__ == "__main__":
    main()
