# 2D & 3D SVE Ensembles and Statistical Analysis

Statistical Volume Element (SVE) homogenization requires generating reproducible multi-seed realization ensembles, optionally batch-meshing every realization, and quantifying ensemble means, standard errors, and confidence intervals.

## 1. Supported 2D & 3D Ensemble Modes

`SVEEnsembleConfig` and `run_sve_ensemble` (or two-stage `SVEEnsembleRunner.generate` followed by `SVEEnsembleRunner.mesh_ensemble`) support:

- **2D modes**: `"circular_2d"`, `"shaped_2d"`, `"irregular_2d"`, `"porous_2d"`
- **3D modes**: `"extruded_3d"`, `"cylinders_3d"`, `"nurbs_particles_3d"`, `"porous_3d"`
- **Custom mode**: `"custom"` with a user `realization_builder(index, seed, config)` (also accepting 2-arg `realization_builder(index, seed)` or 1-arg `realization_builder(seed)`)

Every realization executes inside an isolated RNG context (restoring both NumPy and Python `random` state afterwards), so identical `master_seed` or explicit `seeds` reproduce identical microstructures and meshes bit-for-bit while distinct realization seeds produce distinct random morphologies and spatial packings.

## 2. Running a Multi-Seed Ensemble & Exporting Statistics

```python
from fiber_matrix import (
    BoundaryType,
    MeshControls,
    SVEEnsembleConfig,
    run_sve_ensemble,
)

cfg = SVEEnsembleConfig(
    mode="irregular_2d",
    num_realizations=5,
    master_seed=2026,
    rve_kwargs={
        "num_particles": 8,
        "vf": 0.35,
        "boundary_type": BoundaryType.PERIODIC,
    },
    solve_kwargs={"min_distance": 0.14},
    void_kwargs={"num_pores": 2, "void_vf": 0.03, "min_distance": 0.10},
    generate_meshes=True,
    output_dir="sve_meshes_2d",
    mesh_controls=MeshControls(element_order=1, element_type="tri", mesh_size=0.60),
    confidence_level=0.95,
)

ens = run_sve_ensemble(
    cfg,
    realization_callback=lambda rec: {"porosity_adjusted_vf": rec.metrics["inclusion_fraction"] * (1.0 - rec.metrics["void_fraction"])},
)

vf_stat = ens.statistics["inclusion_fraction"]
print(f"Mean VF = {vf_stat.mean:.4f} +/- {vf_stat.sem:.4f} (95% CI: [{vf_stat.ci_low:.4f}, {vf_stat.ci_high:.4f}])")

ens.save_summary_json("sve_summary.json")
ens.save_realizations_csv("sve_realizations.csv")
```

## 3. Standalone Statistical Aggregation

You can also aggregate any sequence of per-realization metric dictionaries directly with `compute_ensemble_statistics`:

```python
from fiber_matrix import compute_ensemble_statistics

report = compute_ensemble_statistics(
    [{"E11": 42.1, "G12": 4.3}, {"E11": 43.4, "G12": 4.5}, {"E11": 41.8, "G12": 4.2}],
    seeds=[101, 102, 103],
    confidence_level=0.95,
)
print(report["E11"].mean, report["E11"].ci_low, report["E11"].ci_high)
```

## Runnable Example

```bash
LIBGL_ALWAYS_SOFTWARE=1 MPLBACKEND=Agg python examples/sve_ensemble_2d_3d.py
```
