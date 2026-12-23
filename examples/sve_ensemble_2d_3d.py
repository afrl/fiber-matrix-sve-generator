"""Reproducible Multi-Seed 2D and 3D SVE Ensembles & Statistical Aggregation.

Demonstrates:
1. Multi-seed 2D irregular solid particle + interstitial pore SVE ensemble
   (``SVEEnsembleConfig(mode="irregular_2d", ...)``) with batch conforming
   meshing, ``MeshControls``, custom realization callback, and JSON/CSV export.
2. Multi-seed 3D deformable cylinder SVE ensemble
   (``SVEEnsembleConfig(mode="cylinders_3d", ...)``) with batch 3D meshing and
   aggregated Student-*t* confidence intervals.
3. Cumulative running-mean and 95% confidence-band visualization across SVE
   realizations saved to ``examples/output/``.

Run from the repository root:
    LIBGL_ALWAYS_SOFTWARE=1 MPLBACKEND=Agg python examples/sve_ensemble_2d_3d.py
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Dict, Optional

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, Path(__file__).resolve().parent.parent.as_posix())

from fiber_matrix import (
    BoundaryType,
    MeshControls,
    RealizationRecord,
    SVEEnsembleConfig,
    run_sve_ensemble,
)


def _effective_stiffness_callback(record: RealizationRecord) -> Dict[str, float]:
    """Per-realization callback combining inclusion & void fractions."""
    vf = float(record.metrics.get("mesh_inclusion_fraction", record.metrics["inclusion_fraction"]))
    void_vf = float(record.metrics.get("mesh_void_fraction", record.metrics["void_fraction"]))
    knockdown = max(0.0, 1.0 - 1.8 * void_vf)
    e_eff_gpa = knockdown * (72.0 * vf + 3.4 * max(0.0, 1.0 - vf - void_vf))
    return {"effective_modulus_gpa": e_eff_gpa}


def main(output_dir: Optional[Path] = None) -> None:
    out_dir = (
        Path(output_dir)
        if output_dir is not None
        else Path(__file__).resolve().parent / "output"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(__file__).stem

    # 1. 2D Irregular Particle + Pore SVE Ensemble with Batch Meshing
    cfg_2d = SVEEnsembleConfig(
        mode="irregular_2d",
        num_realizations=3,
        master_seed=2026,
        rve_kwargs={
            "num_particles": 4,
            "vf": 0.30,
            "equivalent_radius": 1.0,
            "boundary_type": BoundaryType.PERIODIC,
            "roughness": 0.22,
            "angularity": 0.25,
        },
        solve_kwargs={"min_distance": 0.14},
        void_kwargs={"num_pores": 2, "void_vf": 0.03, "min_distance": 0.10},
        generate_meshes=True,
        output_dir=out_dir / f"{stem}_2d_meshes",
        mesh_prefix="sve2d",
        mesh_controls=MeshControls(
            element_order=1,
            element_type="tri",
            mesh_size=0.80,
            curvature_sizing=True,
        ),
        confidence_level=0.95,
    )
    ens_2d = run_sve_ensemble(cfg_2d, realization_callback=_effective_stiffness_callback)
    json_2d = ens_2d.save_summary_json(out_dir / f"{stem}_2d_summary.json")
    csv_2d = ens_2d.save_realizations_csv(out_dir / f"{stem}_2d_realizations.csv")

    # 2. 3D Periodic Deformable Cylinder SVE Ensemble with Batch Meshing
    cfg_3d = SVEEnsembleConfig(
        mode="cylinders_3d",
        num_realizations=3,
        master_seed=3030,
        rve_kwargs={
            "num_fibers": 3,
            "vf": 0.14,
            "avg_diam": 2.0,
            "fiber_length_ratio": 0.70,
            "boundary_type": BoundaryType.PERIODIC,
            "misalignment_std_deg": 6.0,
            "num_elements": 6,
        },
        solve_kwargs={"min_spacing_ratio": 0.06, "rigid_mobility": 0.25},
        generate_meshes=True,
        output_dir=out_dir / f"{stem}_3d_meshes",
        mesh_prefix="sve3d",
        mesh_size_factor=1.35,
        confidence_level=0.95,
    )
    ens_3d = run_sve_ensemble(cfg_3d, realization_callback=_effective_stiffness_callback)
    json_3d = ens_3d.save_summary_json(out_dir / f"{stem}_3d_summary.json")
    csv_3d = ens_3d.save_realizations_csv(out_dir / f"{stem}_3d_realizations.csv")

    # 3. Plot cumulative running mean +/- SEM across 2D & 3D realizations
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), dpi=160)

    stat_2d = ens_2d.statistics["effective_modulus_gpa"]
    idx_2d = np.arange(1, stat_2d.count + 1)
    rm_2d = np.asarray(stat_2d.running_mean)
    rs_2d = np.asarray(stat_2d.running_sem)
    axes[0].plot(idx_2d, stat_2d.values, "o", color="#94a3b8", label="Realization value")
    axes[0].plot(idx_2d, rm_2d, "-o", color="#2563eb", lw=1.8, label="Running mean")
    axes[0].fill_between(
        idx_2d, rm_2d - rs_2d, rm_2d + rs_2d, color="#2563eb", alpha=0.20, label="Running +/- 1 SEM"
    )
    axes[0].set_xticks(idx_2d)
    axes[0].set_xlabel("Number of 2D SVE realizations")
    axes[0].set_ylabel("Effective modulus proxy [GPa]")
    axes[0].set_title(
        f"2D Irregular Porous SVE Ensemble\n"
        f"Mean={stat_2d.mean:.2f} GPa, 95% CI=[{stat_2d.ci_low:.2f}, {stat_2d.ci_high:.2f}]"
    )
    axes[0].legend(fontsize=8.5)
    axes[0].grid(True, alpha=0.3)

    stat_3d = ens_3d.statistics["mean_nearest_neighbor_distance"]
    idx_3d = np.arange(1, stat_3d.count + 1)
    rm_3d = np.asarray(stat_3d.running_mean)
    rs_3d = np.asarray(stat_3d.running_sem)
    axes[1].plot(idx_3d, stat_3d.values, "s", color="#94a3b8", label="Realization value")
    axes[1].plot(idx_3d, rm_3d, "-s", color="#059669", lw=1.8, label="Running mean")
    axes[1].fill_between(
        idx_3d, rm_3d - rs_3d, rm_3d + rs_3d, color="#059669", alpha=0.20, label="Running +/- 1 SEM"
    )
    axes[1].set_xticks(idx_3d)
    axes[1].set_xlabel("Number of 3D SVE realizations")
    axes[1].set_ylabel("Mean nearest-neighbor spacing")
    axes[1].set_title(
        f"3D Deformable Cylinder SVE Ensemble\n"
        f"Mean NND={stat_3d.mean:.3f}, CoV={stat_3d.cov:.3f}"
    )
    axes[1].legend(fontsize=8.5)
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig_path = out_dir / f"{stem}.png"
    fig.savefig(fig_path)
    plt.close(fig)

    print(
        f"Saved {fig_path.name}, {json_2d.name}, {csv_2d.name}, {json_3d.name}, {csv_3d.name} | "
        f"2D E_eff={stat_2d.mean:.2f}+/-{stat_2d.sem:.2f} GPa, "
        f"3D NND={stat_3d.mean:.3f}+/-{stat_3d.sem:.3f}"
    )


if __name__ == "__main__":
    main()
