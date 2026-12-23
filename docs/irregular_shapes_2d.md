# 2D Irregular Shapes, Voids & Minimum Distance Control

`fiber_matrix` provides synthetic 2D irregular shape generation, exact continuous B-spline and polygonal clearance verification, optional minimum inter-shape distance enforcement (`min_distance`), and conforming OpenCASCADE 2D meshing for both solid inclusions and voids/pores.

## 1. 2D Shape Descriptors & Contours

`ParticleShapeDescriptor2D` and `VoidShapeDescriptor2D` generate non-self-intersecting, centroid-centered `CrossSection2D` contours calibrated to exact enclosed area $A = \pi R_{\text{eq}}^2$:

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

All 2D placement and packing solvers accept `min_distance` to enforce a strict boundary-to-boundary clearance $d_{\min} \ge 0$ across interior pairs, periodic lattice images, and finite/symmetric domain boundaries:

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
