# Fiber Matrix SVE Generator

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
