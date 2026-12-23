# 2D & 3D Mesh Controls and Mesh Convergence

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
