import os
import subprocess
import sys


def main():
    print("Initializing Documentation Structure...")

    # 1. Create docs directory
    if not os.path.exists("docs"):
        os.makedirs("docs")

    # 2. Create docs/index.md
    index_content = """# Fiber Matrix SVE Generator

Welcome to the documentation for the `fiber_matrix` package, hosted on [GitHub (`afrl/fiber-matrix-sve-generator`)](https://github.com/afrl/fiber-matrix-sve-generator).

## Introduction

This package generates Representative Volume Elements (RVEs) and Statistical Volume Elements (SVEs) for fiber- and particle-reinforced composites in 2D and 3D. It handles:

- **2D Fiber & Irregular Inclusion Packing**: Deterministic random or user-specified placement of circular fibers (`FiberRVE`), non-circular shaped fibers (`ShapedFiberRVE2D`), 2D irregular solid particles (`IrregularParticleRVE2D`), and 2D irregular voids/pores (`VoidPackingRVE2D`) in square, rectangular, hexagonal, and general polygonal domains with periodic, finite, symmetric, or mixed boundary conditions and optional minimum inter-shape distance enforcement (`min_distance`).
- **3D Deformable Cylinder Packing**: Misaligned 3D cylinders modeled with Euler-Bernoulli beam theory (`DeformableCylinderRVE3D`) under periodic, finite, symmetric, or mixed 3D box boundaries.
- **3D Rigid Closed NURBS Particle & Void Packing**: Watertight irregular closed NURBS particles (`RigidNURBSPackingRVE3D`) and 3D closed-NURBS voids (`VoidPackingRVE3D`) relaxed via rigid-body translation and SO(3) quaternion rotation.
- **Conforming 2D & 3D Meshing, Mesh Controls & Convergence**: High-quality unstructured 2D, extruded 3D, and native conforming 3D volume meshes via GMSH OpenCASCADE with unified `MeshControls` (linear/quadratic order, triangle/quad/tet/hex/prism recombination, proximity/gap, curvature, and grading/transition sizing) and automated Richardson/GCI mesh convergence (`run_mesh_convergence`).
- **2D & 3D SVE Ensembles & Statistical Analysis**: Reproducible multi-seed SVE realization generation, batch meshing, and Student-*t* statistical aggregation (`SVEEnsembleConfig`, `run_sve_ensemble`, `compute_ensemble_statistics`).
- **2D & 3D Visualization**: Static figures, cutaway 3D mesh renders, multi-frame packing-relaxation GIF animations, and an interactive 3D Matplotlib viewer.

## Gallery Preview

### 2D Microstructure & Mesh Gallery
![2D Microstructure & Mesh Gallery Overview](assets/gallery/gallery_overview.png)

### 3D Microstructure & Conforming Volume Mesh Gallery
![3D Microstructure & Conforming Volume Mesh Gallery Overview](assets/gallery/gallery_3d_overview.png)

## Getting Started

- Check out the [2D RVE Interface](api/rve.md) to see how to use `FiberRVE`.
- Explore [2D Irregular Shapes & Voids](irregular_shapes_2d.md) for 2D irregular solid inclusions, pores, and `min_distance` clearance control.
- Explore [3D RVE Meshing](3d_meshing.md) for extruded 3D and native 3D conforming volume meshes.
- See [Mesh Controls & Convergence](mesh_controls_and_convergence.md) for quadratic/recombined elements, local sizing, and systematic grid convergence.
- See [SVE Ensembles (2D & 3D)](sve_ensembles.md) for multi-seed ensemble workflows and statistical summaries.
- Browse the [API Reference](api/models.md) for 2D/3D models, packing solvers, meshing, analysis, and visualization.
- See [Offline / GitHub Pages](offline.md) for local documentation builds and deployment to `https://afrl.github.io/fiber-matrix-sve-generator/`.
"""
    with open("docs/index.md", "w", encoding="utf-8") as f:
        f.write(index_content)

    # 3. Create docs/api directory
    if not os.path.exists("docs/api"):
        os.makedirs("docs/api")

    # 4. Create API Documentation Pages using mkdocstrings
    api_pages = {
        "rve.md": (
            "# 2D RVE Interface\n\n"
            "::: fiber_matrix.rve.FiberRVE\n"
            "    options:\n"
            "      show_root_heading: true\n"
            "      show_source: false\n"
        ),
        "models.md": (
            "# Models\n\n"
            "## 2D Boundary\n"
            "::: fiber_matrix.models.boundary\n\n"
            "## 2D Fiber\n"
            "::: fiber_matrix.models.fiber\n\n"
            "## 2D Parametric & Irregular Cross-Sections\n"
            "::: fiber_matrix.models.cross_section\n\n"
            "## 2D Irregular Particles & Voids\n"
            "::: fiber_matrix.models.irregular_2d\n\n"
            "## 2D Pores & Defects\n"
            "::: fiber_matrix.models.defects_2d\n\n"
            "## 3D Box Domain & Boundaries\n"
            "::: fiber_matrix.models.boundary_3d\n\n"
            "## Euler-Bernoulli Beam Theory\n"
            "::: fiber_matrix.models.beam\n\n"
            "## 3D Deformable Cylinders\n"
            "::: fiber_matrix.models.cylinder_3d\n\n"
            "## Closed NURBS Surfaces\n"
            "::: fiber_matrix.models.nurbs\n\n"
            "## Irregular NURBS Particle Generator\n"
            "::: fiber_matrix.models.nurbs_generator\n\n"
            "## 3D Rigid NURBS Particles\n"
            "::: fiber_matrix.models.rigid_particle_3d\n\n"
            "## 3D Closed-NURBS Voids & Prism Lattice\n"
            "::: fiber_matrix.models.void_3d\n"
        ),
        "generation.md": (
            "# Generation & Packing\n\n"
            "## 2D Fiber Placement\n"
            "::: fiber_matrix.generation.placement\n\n"
            "## 2D Non-Circular Shaped Fiber Packing\n"
            "::: fiber_matrix.generation.shaped_packing_2d\n\n"
            "## 2D Irregular Particle & Void Packing and Clearance\n"
            "::: fiber_matrix.generation.irregular_packing_2d\n\n"
            "## 2D Pore & Defect Insertion\n"
            "::: fiber_matrix.generation.defects_2d\n\n"
            "## 3D Deformable Cylinder Packing\n"
            "::: fiber_matrix.generation.cylinder_packing_3d\n\n"
            "## 3D NURBS Collision Detection\n"
            "::: fiber_matrix.generation.nurbs_collision\n\n"
            "## 3D Rigid NURBS Particle Packing\n"
            "::: fiber_matrix.generation.nurbs_packing_3d\n\n"
            "## 3D Void Insertion & Porosity Calibration\n"
            "::: fiber_matrix.generation.void_insertion_3d\n\n"
            "## 2D & 3D SVE Ensemble Generation\n"
            "::: fiber_matrix.generation.ensemble\n"
        ),
        "meshing.md": (
            "# 2D Meshing, Controls & Convergence\n\n"
            "## Circular 2D RVE Meshing\n"
            "::: fiber_matrix.meshing.gmsh_mesher\n\n"
            "## 2D Irregular Particle & Void Meshing\n"
            "::: fiber_matrix.meshing.irregular_mesher_2d\n\n"
            "## 2D Non-Circular Shaped Fiber Meshing\n"
            "::: fiber_matrix.meshing.shaped_mesher_2d\n\n"
            "## 2D Defects & Porous RVE Meshing\n"
            "::: fiber_matrix.meshing.defects_mesher_2d\n\n"
            "## Unified 2D & 3D Mesh Controls & 2D Verification\n"
            "::: fiber_matrix.meshing.mesh_controls\n\n"
            "## Systematic 2D & 3D Mesh Convergence\n"
            "::: fiber_matrix.meshing.convergence\n"
        ),
        "meshing_3d.md": (
            "# 3D Meshing\n\n"
            "## Extruded 3D RVE Meshing\n"
            "::: fiber_matrix.meshing.gmsh_mesher_3d\n\n"
            "## Native 3D Conforming Cylinder & NURBS Meshing\n"
            "::: fiber_matrix.meshing.gmsh_mesher_3d_packing\n\n"
            "## 3D Swept Non-Circular Fiber Meshing\n"
            "::: fiber_matrix.meshing.shaped_mesher_3d\n"
        ),
        "analysis.md": (
            "# Analysis & SVE Statistics\n\n"
            "## Ensemble Statistics Aggregation\n"
            "::: fiber_matrix.analysis.ensemble_stats\n\n"
            "## Spatial Point-Process & Spacing Metrics\n"
            "::: fiber_matrix.analysis.spatial\n\n"
            "## Periodic & Finite Voronoi Local Volume Fractions\n"
            "::: fiber_matrix.analysis.voronoi\n\n"
            "## Void Connectivity & Percolation\n"
            "::: fiber_matrix.analysis.pores\n\n"
            "## Realized Orientation Tensors\n"
            "::: fiber_matrix.analysis.orientation\n"
        ),
        "visualization.md": (
            "# Visualization\n\n"
            "## 2D Plotting\n"
            "::: fiber_matrix.visualization.plotting\n\n"
            "## 3D Static Microstructure & Mesh Plotting\n"
            "::: fiber_matrix.visualization.plotting_3d\n\n"
            "## 3D Packing-Relaxation Animations\n"
            "::: fiber_matrix.visualization.animation_3d\n\n"
            "## Interactive 3D Viewer\n"
            "::: fiber_matrix.visualization.viewer_3d\n"
        ),
    }

    for filename, content in api_pages.items():
        with open(os.path.join("docs/api", filename), "w", encoding="utf-8") as f:
            f.write(content)

    # 5. Create workflow documentation pages
    irregular_2d_content = """# 2D Irregular Shapes, Voids & Minimum Distance Control

`fiber_matrix` provides synthetic 2D irregular shape generation, exact continuous B-spline and polygonal clearance verification, optional minimum inter-shape distance enforcement (`min_distance`), and conforming OpenCASCADE 2D meshing for both solid inclusions and voids/pores.

## 1. 2D Shape Descriptors & Contours

`ParticleShapeDescriptor2D` and `VoidShapeDescriptor2D` generate non-self-intersecting, centroid-centered `CrossSection2D` contours calibrated to exact enclosed area $A = \\pi R_{\\text{eq}}^2$:

- **Smooth periodic cubic B-splines** (`is_polygonal=False`, default): multi-mode harmonic roughness (`roughness`, `lobe_modes`, `lobe_amplitudes`) combined with localized directional facets (`angularity`) and elliptical stretch (`aspect_ratio`).
- **Sharp or filleted irregular polygons** (`is_polygonal=True`, optional `corner_radius >= 0.0`).
- **Pore presets**: `VoidShapeDescriptor2D.circular_pore(...)`, `VoidShapeDescriptor2D.elongated_pore(...)`, and `VoidShapeDescriptor2D.interstitial_pore(...)`.

```python
from fiber_matrix import (
    ParticleShapeDescriptor2D,
    VoidShapeDescriptor2D,
    generate_irregular_particle_2d,
    generate_irregular_void_2d,
)

p_sec = generate_irregular_particle_2d(
    ParticleShapeDescriptor2D(
        equivalent_radius=1.2,
        aspect_ratio=1.45,
        roughness=0.22,
        angularity=0.30,
        seed=101,
    )
)
v_sec = generate_irregular_void_2d(
    VoidShapeDescriptor2D.interstitial_pore(equivalent_radius=0.6, seed=202)
)
```

## 2. Packing with Minimum Inter-Shape Clearance (`min_distance`)

All 2D placement and packing solvers accept `min_distance` to enforce a strict boundary-to-boundary clearance $d_{\\min} \\ge 0$ across interior pairs, periodic lattice images, and finite/symmetric domain boundaries:

- `IrregularParticleRVE2D.solve(min_distance=...)` and `rve.insert_pores(..., min_distance=...)`
- `VoidPackingRVE2D.solve(min_distance=...)` (for disjoint or boolean-coalescing 2D porous matrices across `PERIODIC`, `FINITE`, `SYMMETRIC`, and polygonal domains)
- `FiberRVE.solve_fiber_locations(..., min_distance=...)` and `ShapedFiberRVE2D.solve(min_distance=...)`

```python
from fiber_matrix import (
    BoundaryType,
    IrregularParticleRVE2D,
    compute_2d_packing_clearance,
    verify_2d_mesh,
)

rve = IrregularParticleRVE2D()
rve.initialize_rectangle_rve(
    num_particles=10,
    vf=0.36,
    equivalent_radius=1.0,
    boundary_type=BoundaryType.PERIODIC,
    seed=42,
)
rve.solve(min_distance=0.18, seed=42)
rve.insert_pores(num_pores=3, void_vf=0.04, min_distance=0.12, seed=99)

report = compute_2d_packing_clearance(
    [*rve.particles, *rve.pores], rve.boundaries, min_distance=0.12
)
assert report.passed and report.min_pairwise_distance >= 0.12

mesh_res = rve.create_mesh(
    mesh_name="irregular_2d_hybrid",
    mesh_size_factor=0.55,
    check_periodicity=True,
    interface_group=True,
    void_boundary_group=True,
)
quality = verify_2d_mesh(mesh_res.msh_path, rve.boundaries, check_periodicity=True, has_voids=True)
assert quality.passed and quality.periodicity_passed
```

## Runnable Example

```bash
LIBGL_ALWAYS_SOFTWARE=1 MPLBACKEND=Agg python examples/irregular_shapes_and_voids_2d.py
```
"""

    mesh_controls_content = """# 2D & 3D Mesh Controls and Mesh Convergence

`fiber_matrix` provides a unified `MeshControls` configuration across all 2D and 3D RVE meshers together with automated fixed-microstructure mesh refinement and Richardson/Roache GCI convergence evaluation (`run_mesh_convergence`, `evaluate_convergence_metrics`).

## 1. Unified `MeshControls` (2D & 3D)

Pass `mesh_controls=MeshControls(...)` to `FiberRVE.create_mesh`, `FiberRVE.create_3d_mesh`, `ShapedFiberRVE2D.create_mesh`, `IrregularParticleRVE2D.create_mesh`, `VoidPackingRVE2D.create_mesh`, `DeformableCylinderRVE3D.create_mesh`, `RigidNURBSPackingRVE3D.create_mesh`, or `VoidPackingRVE3D.create_mesh`:

- **Element Order**: `element_order=1` (linear) or `element_order=2` (quadratic curved elements, full Lagrange `serendipity=False` or incomplete `serendipity=True`) with automatic high-order curving check and periodic mid-side node synchronization.
- **Element Type & Recombination**:
  - **2D**: `"tri"`, `"quad"` (100% conformal periodic quadrilaterals), `"quad_dominant"`.
  - **3D**: `"tet"`, `"hex"` (100% conformal periodic hexahedra on both extruded and unstructured native 3D RVEs), and `"prism"` / `"wedge"` (structured extruded 3D RVEs).
- **Local Sizing Controls** (composed cleanly via a Gmsh `Min` background field):
  - **Proximity / Narrow-Gap Sizing**: `proximity_sizing=True`, `min_gap_elements=3`, `proximity_size_min`, `proximity_activation_distance`.
  - **Curvature Sizing**: `curvature_sizing=True`, `elements_per_2pi=24.0`, `curvature_size_min`.
  - **Grading / Transition Sizing**: `grading_sizing=True`, `interface_size`, `void_size`, `boundary_size`, `matrix_size`, `transition_dist_min`, `transition_dist_max`, `size_gradation`.

```python
from fiber_matrix import IrregularParticleRVE2D, MeshControls, verify_2d_mesh

rve = IrregularParticleRVE2D()
rve.initialize_rectangle_rve(num_particles=6, vf=0.34, seed=7)
rve.solve(min_distance=0.15, seed=7)

controls = MeshControls(
    element_order=2,
    element_type="quad",
    mesh_size=0.60,
    proximity_sizing=True,
    min_gap_elements=3,
    curvature_sizing=True,
    elements_per_2pi=24.0,
    grading_sizing=True,
    interface_size=0.22,
    matrix_size=0.60,
    transition_dist_max=0.55,
)
res = rve.create_mesh("irregular_quad2", mesh_controls=controls, check_periodicity=True)
rep = verify_2d_mesh(res.msh_path, rve.boundaries, check_periodicity=True)
assert rep.passed and rep.periodicity_passed
```

## 2. Systematic Mesh Convergence (`run_mesh_convergence`)

`run_mesh_convergence` generates an ordered coarse-to-fine sequence of meshes on a **strictly fixed** 2D or 3D microstructure (never re-solving placement), evaluates built-in geometric/quality QoIs plus optional user callbacks (`callback(level)` or `callback(mesh_result, h)`), and computes observed order $p$, OLS regression order, Richardson extrapolation $f_*$, and Roache Grid Convergence Index (`gci_fine`, `gci_coarse`, `asymptotic_ratio`):

```python
from fiber_matrix import MeshControls, run_mesh_convergence

conv = run_mesh_convergence(
    rve,
    coarse_mesh_size=0.90,
    num_levels=3,
    refinement_ratio=1.6,
    output_dir="convergence_out",
    mesh_controls=MeshControls(element_order=2, element_type="tri"),
    callback=lambda lvl: {"specific_interface": lvl.builtin_qois["interface_measure"] / lvl.builtin_qois["total_measure"]},
)
metrics = conv.qoi_metrics["specific_interface"]
print(metrics.observed_order, metrics.richardson_extrapolated, metrics.gci_fine)
```

## Runnable Example

```bash
LIBGL_ALWAYS_SOFTWARE=1 MPLBACKEND=Agg python examples/mesh_controls_and_convergence.py
```
"""

    sve_ensembles_content = """# 2D & 3D SVE Ensembles and Statistical Analysis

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
"""

    three_d_content = """# 3D RVE Meshing

`fiber_matrix` supports both extruded 3D RVE meshing from 2D microstructures and native 3D conforming volume meshing for 3D deformable cylinders and 3D rigid closed irregular NURBS particles.

## Extruded 3D Mesh (from 2D RVE)

The extruded 3D workflow extrudes a periodic 2D fiber/matrix RVE into a volume mesh via `FiberRVE.create_3d_mesh`:

```python
rve.create_3d_mesh(
    mesh_name="periodic_square_rve_3d",
    thickness=rve.rve_dims[0],
    mesh_size_factor=0.75,
    z_layers=24,
    check_periodicity=True,
    surface_groups=True,
    composite_surface_groups=False,
    anchor_node_groups=True,
    uniform_mesh=False,
    fiber_mesh_size=0.25,
    matrix_mesh_size=1.5,
    boundary_mesh_size=0.5,
    interface_refinement_distance=0.5,
    boundary_refinement_distance=0.5,
    recombine_prisms=True,
)
```

## Native 3D Conforming Meshes (Cylinders & NURBS Particles)

Both `DeformableCylinderRVE3D.create_mesh(...)` (`DeformableCylinderMesher3D`) and `RigidNURBSPackingRVE3D.create_mesh(...)` (`RigidNURBSMesher3D`) build conforming 3D tetrahedral meshes via GMSH OpenCASCADE boolean fragmentation and can be independently verified with `verify_3d_volume_mesh`:

```python
from fiber_matrix import verify_3d_volume_mesh

mesh_result = rve.create_mesh(
    mesh_name="native_3d_rve",
    mesh_size_factor=0.5,
    check_periodicity=True,
    surface_groups=True,
    interface_group=True,
    anchor_node_groups=True,
)
quality = verify_3d_volume_mesh(
    mesh_result.msh_path, rve.domain, check_periodicity=True
)
assert quality.passed and quality.conformal_interface and quality.periodicity_passed
```

## Physical Groups

The 3D meshes always include volume groups named `Matrix` and `Fibers` (or `Particles` for NURBS packings, customizable via `inclusion_group_name`).

When `surface_groups=True`, material-specific side groups are created:

```text
Matrix_Left    Matrix_Right    Matrix_Bottom
Matrix_Top     Matrix_Front    Matrix_Back
Fibers_Left    Fibers_Right    Fibers_Bottom
Fibers_Top     Fibers_Front    Fibers_Back
```

(For NURBS particle meshes, `Particles_*` replaces `Fibers_*`.)

When `anchor_node_groups=True`, three 0D physical groups are created for
mechanical constraints:

```text
anchor_xyz    left-front-bottom corner
anchor_yz     right-front-bottom point along the x direction
anchor_z      left-back-bottom point in the xy plane
```

For MOOSE/libMesh, avoid assigning one geometric entity to multiple boundary
IDs. Use `surface_groups=True` and `composite_surface_groups=False`, then combine
material-specific groups in the input file when a whole-composite face is needed.

## Non-Uniform Mesh Controls

Set `uniform_mesh=False` to enable separate sizing controls:

- `fiber_mesh_size` (or `particle_mesh_size`): fine size near inclusion/matrix interfaces.
- `matrix_mesh_size`: coarse size away from refinement bands.
- `boundary_mesh_size`: fine size near exterior domain boundaries.
- `interface_refinement_distance`: width of the interface refinement band.
- `boundary_refinement_distance`: width of the exterior boundary refinement band.
- `void_mesh_size`: target element size along internal void cavity walls when `voids` are subtracted.

You can also pass `mesh_controls=MeshControls(...)` to any 3D mesher for quadratic (`element_order=2`), all-hexahedral (`element_type="hex"`), or proximity/curvature/grading sizing controls (see [Mesh Controls & Convergence](mesh_controls_and_convergence.md)).

## 3D Closed-NURBS Void Subtraction

Closed irregular NURBS voids (`VoidShapeDescriptor`, `RigidNURBSVoid3D`) can be inserted into `DeformableCylinderRVE3D` (`rve.insert_voids(...)`), `RigidNURBSPackingRVE3D` (`rve.insert_voids(...)`), extruded `FiberRVE` (`rve.insert_voids_3d(...)`), or standalone `VoidPackingRVE3D`. Voids may overlap fibers and inclusions during placement while subtracting exclusively from the `Matrix` via unified OpenCASCADE General Fuse fragmentation (keeping `Fibers`, `Particles`, and `Interphase` volumes intact), preserve perforated 3D periodicity across periodic faces, and optionally tag cavity walls with `void_surface_group=True` (`VoidSurface`).

## Fixed Distribution Workflow

For extruded 3D mesh convergence studies, use `run_mesh_convergence(rve, dimension=3, ...)` or the standalone two-step scripts:

```bash
python examples/periodic_square_rve_3d_save_distribution.py
python examples/periodic_square_rve_3d_mesh_from_distribution.py
```

The first script saves fiber centers and radii. The second script reloads that
same distribution and generates meshes with different sizing parameters.
"""

    offline_content = """# Offline And GitHub Pages Documentation

Published documentation for this repository is hosted on AFRL GitHub Pages:

https://afrl.github.io/fiber-matrix-sve-generator/

Source repository: https://github.com/afrl/fiber-matrix-sve-generator

`build_docs.py` supports both a live preview server and a static offline build.

## Live Preview

```bash
python build_docs.py --serve
```

Open `http://127.0.0.1:8000` in a browser.

## Static Offline Build

```bash
python build_docs.py --offline
```

This creates a static site in the `site/` directory. The generated HTML uses
relative links, so it can be opened locally from:

```text
site/index.html
```

The same `site/` directory is also deployed to GitHub Pages.

## GitHub Pages Deployment

Pushes to `main` automatically build and deploy the MkDocs site to
`https://afrl.github.io/fiber-matrix-sve-generator/` via the GitHub Actions
workflow at `.github/workflows/docs.yml`.

You can also deploy manually with:

```bash
python build_docs.py --offline
python -m mkdocs gh-deploy
```
"""

    workflow_pages = {
        "irregular_shapes_2d.md": irregular_2d_content,
        "3d_meshing.md": three_d_content,
        "mesh_controls_and_convergence.md": mesh_controls_content,
        "sve_ensembles.md": sve_ensembles_content,
        "offline.md": offline_content,
    }

    for filename, content in workflow_pages.items():
        with open(os.path.join("docs", filename), "w", encoding="utf-8") as f:
            f.write(content)

    # 6. Create mkdocs.yml
    mkdocs_yaml = """site_name: Fiber Matrix SVE Generator
site_url: https://afrl.github.io/fiber-matrix-sve-generator/
repo_url: https://github.com/afrl/fiber-matrix-sve-generator
repo_name: afrl/fiber-matrix-sve-generator
use_directory_urls: false
theme:
  name: material
  logo: assets/logo.png
  features:
    - navigation.sections
    - navigation.indexes

plugins:
  - search
  - mkdocstrings:
      handlers:
        python:
          paths: [.]
          options:
            docstring_style: numpy
            show_source: true
            show_root_heading: true

nav:
  - Home: index.md
  - 2D Irregular Shapes & Voids: irregular_shapes_2d.md
  - 3D RVE Meshing: 3d_meshing.md
  - Mesh Controls & Convergence: mesh_controls_and_convergence.md
  - SVE Ensembles (2D & 3D): sve_ensembles.md
  - API Reference:
    - 2D RVE Interface: api/rve.md
    - Models: api/models.md
    - Generation & Packing: api/generation.md
    - 2D Meshing & Convergence: api/meshing.md
    - 3D Meshing: api/meshing_3d.md
    - Analysis & SVE Statistics: api/analysis.md
    - Visualization: api/visualization.md
  - Offline / GitHub Pages: offline.md
"""

    with open("mkdocs.yml", "w", encoding="utf-8") as f:
        f.write(mkdocs_yaml)

    print("Configuration and content generated.")

    # 7. Run MkDocs
    # Ensure current directory is in PYTHONPATH so mkdocstrings can find the package
    env = os.environ.copy()
    env["PYTHONPATH"] = (
        os.path.dirname(os.path.abspath(__file__))
        + os.pathsep
        + env.get("PYTHONPATH", "")
    )
    env.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")
    env.setdefault("MPLBACKEND", "Agg")

    # Check for --serve argument
    if "--serve" in sys.argv:
        print("Starting MkDocs Live Preview...")
        try:
            subprocess.call([sys.executable, "-m", "mkdocs", "serve"], env=env)
        except KeyboardInterrupt:
            print("\nStopped.")
        return

    if "--offline" in sys.argv:
        print("Building offline documentation site...")
    else:
        print("Building documentation site...")

    try:
        subprocess.check_call([sys.executable, "-m", "mkdocs", "build"], env=env)
        print("\nDocumentation build successful!")
        print("Static site generated in 'site/' directory.")
        print("Offline entry point: site/index.html")
        print("To preview, run: python build_docs.py --serve")
    except subprocess.CalledProcessError as e:
        print(f"Error building documentation: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
