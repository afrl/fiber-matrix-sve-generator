"""2D & 3D Mesh Controls and Systematic Mesh-Refinement Convergence Workflows.

Demonstrates:
1. ``MeshControls`` across 2D and 3D RVEs:
   - Quadratic (``element_order=2``) pure-quadrilateral (``element_type="quad"``)
     2D irregular particle mesh with local proximity/gap, curvature, and
     interface-grading sizing controls.
   - Conformal periodic all-hexahedral (``element_type="hex"``) native 3D
     deformable cylinder volume mesh with interface grading.
2. ``run_mesh_convergence`` across fixed 2D and 3D RVEs with built-in geometric
   QoIs, custom user callbacks, Richardson extrapolation, and Roache GCI
   metrics exported to JSON and plotted to PNG.

Run from the repository root:
    LIBGL_ALWAYS_SOFTWARE=1 MPLBACKEND=Agg python examples/mesh_controls_and_convergence.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from typing import Dict, Optional

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt

sys.path.insert(0, Path(__file__).resolve().parent.parent.as_posix())

from fiber_matrix import (
    BoundaryType,
    DeformableCylinderRVE3D,
    FiberRVE,
    IrregularParticleRVE2D,
    MeshControls,
    MeshRefinementLevel,
    run_mesh_convergence,
    verify_2d_mesh,
    verify_3d_volume_mesh,
)


def _aspect_weighted_qoi_2d(level: MeshRefinementLevel) -> Dict[str, float]:
    """Example user callback computing mesh-derived homogenized proxy QoIs."""
    vf = float(level.builtin_qois["inclusion_fraction"])
    iface = float(level.builtin_qois["interface_measure"])
    # Halpin-Tsai-like transverse stiffness ratio proxy + specific interface length
    eta = (8.0 - 1.0) / (8.0 + 2.0)
    e_trans_ratio = (1.0 + 2.0 * eta * vf) / max(1.0 - eta * vf, 1e-9)
    return {
        "transverse_modulus_ratio": e_trans_ratio,
        "specific_interface_density": iface / max(float(level.builtin_qois["total_measure"]), 1e-12),
    }


def _axial_rule_of_mixtures_3d(level: MeshRefinementLevel) -> float:
    """Scalar user callback on each 3D refinement level."""
    vf = float(level.builtin_qois["inclusion_fraction"])
    return 70.0 * vf + 3.5 * (1.0 - vf)


def main(output_dir: Optional[Path] = None) -> None:
    out_dir = (
        Path(output_dir)
        if output_dir is not None
        else Path(__file__).resolve().parent / "output"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(__file__).stem

    # 1. 2D Irregular RVE with quadratic pure-quad + proximity/curvature/grading controls
    rve_2d = IrregularParticleRVE2D()
    rve_2d.initialize_rectangle_rve(
        num_particles=4,
        vf=0.30,
        equivalent_radius=1.0,
        boundary_type=BoundaryType.PERIODIC,
        roughness=0.20,
        angularity=0.22,
        seed=17,
    )
    rve_2d.solve(min_distance=0.14, seed=17)

    controls_2d_quad = MeshControls(
        element_order=2,
        element_type="quad",
        mesh_size=0.65,
        proximity_sizing=True,
        min_gap_elements=3,
        curvature_sizing=True,
        elements_per_2pi=24.0,
        grading_sizing=True,
        interface_size=0.24,
        matrix_size=0.65,
        transition_dist_max=0.60,
    )
    quad_mesh = rve_2d.create_mesh(
        mesh_name=str(out_dir / f"{stem}_2d_quad2"),
        mesh_controls=controls_2d_quad,
        check_periodicity=True,
        visualize_gui=False,
    )
    quad_rep = verify_2d_mesh(
        quad_mesh.msh_path, rve_2d.boundaries, check_periodicity=True
    )
    assert quad_rep.passed and quad_rep.periodicity_passed and quad_mesh.element_order == 2

    # 2. Native 3D Deformable Cylinder RVE with periodic all-hex MeshControls
    cyl_rve = DeformableCylinderRVE3D()
    cyl_rve.initialize_box_rve(
        num_fibers=3,
        vf=0.14,
        avg_diam=2.0,
        aspect_ratios=(1.0, 1.0, 1.25),
        continuous=True,
        boundary_type=BoundaryType.PERIODIC,
        misalignment_std_deg=4.0,
        seed=29,
    )
    cyl_rve.solve(min_spacing_ratio=0.08, rigid_mobility=0.25)

    controls_3d_hex = MeshControls(
        element_order=1,
        element_type="hex",
        mesh_size=1.15,
        grading_sizing=True,
        interface_size=0.75,
        matrix_size=1.20,
    )
    hex_mesh = cyl_rve.create_mesh(
        mesh_name=str(out_dir / f"{stem}_3d_hex"),
        mesh_controls=controls_3d_hex,
        check_periodicity=True,
        visualize_gui=False,
    )
    hex_rep = verify_3d_volume_mesh(
        hex_mesh.msh_path, cyl_rve.domain, check_periodicity=True
    )
    assert hex_rep.passed and hex_rep.periodicity_passed

    # 3. Systematic 2D Mesh Convergence Study (fixed microstructure, 3 levels)
    conv_2d_dir = out_dir / f"{stem}_2d_levels"
    conv_2d = run_mesh_convergence(
        rve_2d,
        coarse_mesh_size=0.95,
        num_levels=3,
        refinement_ratio=1.55,
        output_dir=conv_2d_dir,
        mesh_prefix="irr2d",
        mesh_controls=MeshControls(element_order=1, element_type="tri"),
        callback=_aspect_weighted_qoi_2d,
        check_periodicity=True,
    )

    # 4. Systematic 3D Extruded RVE Mesh Convergence Study (fixed microstructure, 3 levels)
    rve_extruded = FiberRVE()
    rve_extruded.initialize_rectangle_rve(
        num_fibers=3, vf=0.28, avg_diam=2.0, rve_aspect_ratio=1.0
    )
    rve_extruded.place_initial_fibers()
    rve_extruded.solve_fiber_locations(0.08, min_distance=0.16)

    conv_3d_dir = out_dir / f"{stem}_3d_levels"
    conv_3d = run_mesh_convergence(
        rve_extruded,
        dimension=3,
        coarse_mesh_size=0.95,
        num_levels=3,
        refinement_ratio=1.5,
        output_dir=conv_3d_dir,
        mesh_prefix="ext3d",
        mesh_controls=MeshControls(element_order=1, element_type="prism"),
        mesh_kwargs={"thickness": 2.4, "z_layers": 2, "periodic_z": True},
        callback=_axial_rule_of_mixtures_3d,
        check_periodicity=True,
    )

    # 5. Export convergence summary JSON and plot
    summary_payload = {
        "quad_2d_mesh": {
            "num_nodes": quad_mesh.num_nodes,
            "num_elements": quad_mesh.num_elements,
            "element_order": quad_mesh.element_order,
            "min_jacobian": quad_mesh.min_jacobian,
        },
        "hex_3d_mesh": {
            "num_nodes": hex_mesh.num_nodes,
            "num_elements": hex_mesh.num_elements,
            "element_types": list(hex_mesh.element_types),
            "min_jacobian": hex_mesh.min_jacobian,
        },
        "convergence_2d": conv_2d.summary_dict(),
        "convergence_3d": conv_3d.summary_dict(),
    }
    json_path = out_dir / f"{stem}_summary.json"
    json_path.write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), dpi=160)
    m2d = conv_2d.qoi_metrics["transverse_modulus_ratio"]
    axes[0].plot(m2d.h_values, m2d.values, "o-", color="#2563eb", lw=1.8, label="FEM/Mesh QoI")
    if m2d.richardson_extrapolated is not None:
        axes[0].axhline(
            m2d.richardson_extrapolated,
            color="#dc2626",
            ls="--",
            lw=1.3,
            label=f"Richardson = {m2d.richardson_extrapolated:.5f}",
        )
    axes[0].invert_xaxis()
    axes[0].set_xlabel("Nominal element size h (coarse -> fine)")
    axes[0].set_ylabel("Transverse modulus ratio proxy")
    axes[0].set_title("2D Irregular RVE Mesh Convergence")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(True, alpha=0.3)

    m3d = conv_3d.qoi_metrics["callback"]
    axes[1].plot(m3d.h_values, m3d.values, "s-", color="#059669", lw=1.8, label="3D Axial E [GPa]")
    if m3d.richardson_extrapolated is not None:
        axes[1].axhline(
            m3d.richardson_extrapolated,
            color="#dc2626",
            ls="--",
            lw=1.3,
            label=f"Richardson = {m3d.richardson_extrapolated:.4f}",
        )
    axes[1].invert_xaxis()
    axes[1].set_xlabel("Nominal element size h (coarse -> fine)")
    axes[1].set_ylabel("Homogenized axial modulus proxy [GPa]")
    axes[1].set_title("3D Extruded RVE Mesh Convergence")
    axes[1].legend(fontsize=8.5)
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig_path = out_dir / f"{stem}.png"
    fig.savefig(fig_path)
    plt.close(fig)

    print(
        f"Saved {fig_path.name} & {json_path.name} | "
        f"2D quad2 elems={quad_mesh.num_elements}, "
        f"3D hex elems={hex_mesh.num_elements}, "
        f"2D GCI_fine={m2d.gci_fine}"
    )


if __name__ == "__main__":
    main()
