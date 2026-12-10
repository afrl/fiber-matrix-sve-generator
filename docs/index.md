# Fiber Matrix SVE Generator

Welcome to the documentation for the `fiber_matrix` package, hosted on [GitHub (`afrl/fiber-matrix-sve-generator`)](https://github.com/afrl/fiber-matrix-sve-generator).

## Introduction

This package generates Representative Volume Elements (RVEs) and Statistical Volume Elements (SVEs) for fiber- and particle-reinforced composites in 2D and 3D. It handles:

- **2D Fiber Packing**: Deterministic random or user-specified placement of fibers in square, rectangular, hexagonal, and general polygonal domains with periodic, finite, symmetric, or mixed boundary conditions.
- **3D Deformable Cylinder Packing**: Misaligned 3D cylinders modeled with Euler-Bernoulli beam theory (`DeformableCylinderRVE3D`) under periodic, finite, symmetric, or mixed 3D box boundaries.
- **3D Rigid Closed NURBS Particle Packing**: Watertight irregular closed NURBS particles (`RigidNURBSPackingRVE3D`) relaxed via rigid-body translation and SO(3) quaternion rotation.
- **Conforming 2D & 3D Meshing**: High-quality unstructured 2D, extruded 3D, and native conforming 3D volume meshes via GMSH OpenCASCADE with physical groups and periodic node verification.
- **2D & 3D Visualization**: Static figures, cutaway 3D mesh renders, multi-frame packing-relaxation GIF animations, and an interactive 3D Matplotlib viewer.

## Gallery Preview

### 2D Microstructure & Mesh Gallery
![2D Microstructure & Mesh Gallery Overview](assets/gallery/gallery_overview.png)

### 3D Microstructure & Conforming Volume Mesh Gallery
![3D Microstructure & Conforming Volume Mesh Gallery Overview](assets/gallery/gallery_3d_overview.png)

## Getting Started

- Check out the [2D RVE Interface](api/rve.md) to see how to use `FiberRVE`.
- Explore [3D RVE Meshing](3d_meshing.md) for extruded 3D and native 3D conforming volume meshes.
- Browse the [API Reference](api/models.md) for 2D/3D models, packing solvers, meshing, and visualization.
- See [Offline / GitHub Pages](offline.md) for local documentation builds and deployment to `https://afrl.github.io/fiber-matrix-sve-generator/`.
