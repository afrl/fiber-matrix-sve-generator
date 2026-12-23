# Fiber Matrix SVE Generator

A Python library for generating Representative Volume Elements (RVEs) and Statistical Volume Elements (SVEs) of fiber- and particle-reinforced composites in 2D and 3D. It handles deterministic random inclusion placement, periodic/finite/symmetric boundary conditions, 3D Euler-Bernoulli deformable cylinders (fiber misalignment), 3D rigid closed irregular NURBS particles, conforming unstructured meshing via [GMSH](https://gmsh.info/), and static, animated, and interactive visualization.

## Features

- **2D Geometric Generation & Irregular Shapes**:
  - Random or user-specified fiber placement with deterministic overlap resolution (`np.random.seed`) and optional explicit minimum inter-shape clearance (`min_distance >= 0`).
  - Square, rectangular, regular hexagonal, and arbitrary simple polygon RVE/SVE domains.
  - Periodic (ghost fibers + corner periodic images), finite wall, reflection-symmetric, and per-edge mixed boundary conditions.
  - Monodisperse, Gaussian polydisperse, and custom/bimodal hybrid fiber radius distributions.
  - **2D Irregular Solid Inclusions & Voids**: Parametric smooth $C^2$ cubic B-spline and polygonal irregular particles (`ParticleShapeDescriptor2D`, `IrregularParticleRVE2D`) and irregular voids/pores (`VoidShapeDescriptor2D`, `VoidPackingRVE2D`) with exact continuous boundary clearance verification (`compute_2d_packing_clearance`) and conforming 2D meshing (`IrregularMesher2D`, `VoidMesher2D`).
- **3D Microstructure Packing**:
  - **3D Deformable Cylinders (Euler-Bernoulli Beam Theory)**: Models both finite-length (chopped) and infinite-length continuous (`continuous=True` or `fiber_length=math.inf`) misaligned 3D fibers (`DeformableCylinderRVE3D`, `DeformableCylinder3D`, `BeamEndCondition`) with coupled transverse beam bending (and $C^\infty$ periodic waviness for 3D-periodic continuous fibers) and rigid-body contact relaxation inside `PERIODIC`, `FINITE`, `SYMMETRIC`, or per-face mixed `BoxDomain3D` domains, verified via `verify_cylinder_packing`.
  - **3D Rigid Closed Irregular NURBS Particles**: Generates distinct watertight genus-0 irregular shapes (`ParticleShapeDescriptor`, `generate_nerds_nurbs_particle`, `ClosedNURBSShape`) and solves non-overlapping packing via rigid translation and SO(3) quaternion rotation (`RigidNURBSPackingRVE3D`), independently verified for clearance and strict rigidity (`verify_nurbs_packing_independent`).
  - **3D Closed-NURBS Void Insertion & Porosity Subtraction**: Inserts irregular closed-NURBS pores (`VoidShapeDescriptor`, `RigidNURBSVoid3D`, `VoidPackingRVE3D`, `rve.insert_voids(...)`, `rve.insert_voids_3d(...)`) with either non-overlapping SO(3) relaxation or boolean void-void coalescence (`allow_void_overlap=True`) and solid-masked QMC porosity calibration, subtracting exclusively from the `Matrix` while keeping fibers, particles, and interphases intact and preserving perforated 3D periodicity.
- **Conforming 2D & 3D Meshing**:
  - Unstructured 2D surface meshes and extruded 3D volume meshes (tetrahedral or recombined prism/wedge elements) via GMSH OpenCASCADE boolean fragmentation with periodic node verification (`KDTree`).
  - **Native 3D Conforming Volume Meshing**: Exact OpenCASCADE curved swept pipes (`DeformableCylinderMesher3D`) and Boehm knot-insertion split closed NURBS solids (`RigidNURBSMesher3D`) with conformal shared matrix/inclusion interfaces, physical volume/surface/interface/anchor groups, bidirectional 3D periodicity enforcement, and independent mesh quality verification (`verify_3d_volume_mesh`).
  - Automatic physical group tagging for `Matrix`, `Fibers` / `Particles`, optional material-specific or composite 3D boundary surfaces, optional `Interface` surfaces, and mechanical 3D anchor nodes (`anchor_xyz`, `anchor_yz`, `anchor_z`).
  - **Unified 2D & 3D Mesh Controls & Mesh Convergence**: `MeshControls` across all 2D and 3D RVE meshers covering linear/quadratic element order (`element_order=1, 2`, full Lagrange or serendipity), element type/recombination (`tri`, `quad`, `quad_dominant`, `tet`, `hex`, `prism`), and local proximity/gap, curvature, and grading/transition sizing, paired with systematic Richardson/GCI mesh convergence (`run_mesh_convergence`, `evaluate_convergence_metrics`).
- **2D & 3D SVE Ensembles & Statistical Analysis**:
  - Reproducible RNG-isolated multi-seed SVE realization generation and batch meshing across 8 built-in 2D/3D modes (`SVEEnsembleConfig`, `SVEEnsembleRunner`, `run_sve_ensemble`), with exact sample/population statistics, Student-*t* confidence intervals, running estimators, and JSON/CSV export (`compute_ensemble_statistics`).
- **2D & 3D Visualization**:
  - 2D Matplotlib plotting (`draw_rve`) and animated GIF export of 2D packing relaxation.
  - **3D Static Visualization**: Lambertian-shaded 3D microstructure renders (`draw_cylinders_3d`, `draw_nurbs_particles_3d`, `save_*_figure_3d`) and octant/planar cutaway conforming 3D tetrahedral mesh renders (`draw_mesh_3d`, `save_mesh_figure_3d`).
  - **3D Relaxation Animations**: Multi-frame animated GIF exporters for both 3D packing modes (`CylinderPackingRecorder3D`, `NURBSPackingRecorder3D`, `animate_cylinder_packing_3d`, `animate_nurbs_packing_3d`).
  - **Interactive 3D Viewer**: Matplotlib-based interactive 3D inspector (`InteractiveViewer3D`, `create_cylinder_viewer_3d`, `create_nurbs_viewer_3d`, `create_mesh_viewer_3d`) with cutaway slice slider, opacity slider, visibility toggles, and camera reset controls.

## Microstructure & Mesh Gallery

All gallery figures below are generated reproducibly by [`examples/generate_gallery.py`](examples/generate_gallery.py) using the standalone scripts in [`examples/`](examples/).

![2D Microstructure & Mesh Gallery Overview](docs/assets/gallery/gallery_overview.png)

### 1. Periodic Square High-VF SVE (`VF = 60%`)
Dense unidirectional fiber packing with 2-axis periodic boundary conditions, corner ghost fibers, and verified 1-to-1 periodic boundary mesh nodes.
- **Example script:** [`examples/periodic_square_rve.py`](examples/periodic_square_rve.py)

![Periodic Square High-VF SVE](docs/assets/gallery/periodic_square_sve.png)

### 2. Periodic Hexagonal SVE (`VF = 50%`)
Flat-topped regular hexagonal SVE enforcing 3-axis periodic pairing across all six edges.
- **Example script:** [`examples/periodic_hex_rve.py`](examples/periodic_hex_rve.py)

![Periodic Hexagonal SVE](docs/assets/gallery/periodic_hexagonal_sve.png)

### 3. Polydisperse Variable-Diameter SVE (`CoV = 22%`, `VF = 52%`)
Gaussian-distributed fiber diameters with radius-aware `KDTree` neighbor queries and periodic boundary matching.
- **Example script:** [`examples/polydisperse_square_rve.py`](examples/polydisperse_square_rve.py)

![Polydisperse Variable-Diameter SVE](docs/assets/gallery/polydisperse_sve.png)

### 4. Bimodal Hybrid Composite SVE (`VF = 55%`)
Hybrid reinforcement combining coarse primary structural fibers and fine interstitial fibers via explicit `radii` specification.
- **Example script:** [`examples/bimodal_hybrid_rve.py`](examples/bimodal_hybrid_rve.py)

![Bimodal Hybrid Composite SVE](docs/assets/gallery/bimodal_hybrid_sve.png)

### 5. Composite Ply Mixed-Boundary SVE (`VF = 48%`)
Thin composite ply cross-section combining `PERIODIC` lateral boundaries (along ply width) with `FINITE` resin-rich top and bottom ply surfaces.
- **Example script:** [`examples/composite_ply_mixed_rve.py`](examples/composite_ply_mixed_rve.py)

![Composite Ply Mixed-Boundary SVE](docs/assets/gallery/composite_ply_mixed_sve.png)

### 6. Symmetric Mirror-Plane Sub-Cell SVE
Reflection-symmetric unit/sub-cell (`BoundaryType.SYMMETRIC`) supporting quarter-fibers at corners, half-fibers centered on symmetry planes, and interior fibers.
- **Example script:** [`examples/symmetric_unit_cell_rve.py`](examples/symmetric_unit_cell_rve.py)

![Symmetric Mirror-Plane Sub-Cell SVE](docs/assets/gallery/symmetric_sve.png)

### Iterative Overlap-Resolution Animation
During `solve_fiber_locations`, overlapping random placements are iteratively relaxed while enforcing minimum inter-fiber spacing and periodic/wall constraints:

<p align="center">
  <img src="docs/assets/gallery/packing_relaxation.gif" alt="Iterative Fiber Packing Relaxation" width="460" />
</p>

## 3D Microstructure & Conforming Mesh Gallery

All 3D gallery figures and animations below are generated reproducibly by [`examples/generate_gallery_3d.py`](examples/generate_gallery_3d.py) using the standalone 3D scripts in [`examples/`](examples/). Every 3D volume mesh shown is independently verified via `verify_3d_volume_mesh` for positive element volumes, zero inverted tetrahedra, conformal shared interfaces, and bidirectional periodic node matching.

![3D Microstructure & Conforming Volume Mesh Gallery Overview](docs/assets/gallery/gallery_3d_overview.png)

### 1. 3D Periodic Misaligned Deformable Cylinders (`VF = 18%`, 8 fibers)
3-axis `PERIODIC` 3D box RVE of misaligned Euler-Bernoulli cylinders colored by effective misalignment angle, paired with its octant-cutaway conforming 3D tetrahedral volume mesh (`X/Y/Z` periodic boundary nodes verified).
- **Example script:** [`examples/deformable_cylinders_periodic_3d.py`](examples/deformable_cylinders_periodic_3d.py)

![3D Periodic Misaligned Deformable Cylinders](docs/assets/gallery/cylinders_3d_periodic_misaligned.png)

### 2. 3D Euler-Bernoulli Fiber Bending — Mixed Boundaries (`VF = 20%`, 9 fibers)
Mixed-boundary 3D RVE (`PERIODIC` in x/y, `FINITE` top/bottom walls in z) with elevated initial misalignment producing pronounced Euler-Bernoulli beam bending curvature (colored by local Euler-Bernoulli transverse deflection magnitude) and a conforming curved-pipe 3D mesh (`X/Y` periodic nodes verified).
- **Example script:** [`examples/deformable_cylinders_bending_3d.py`](examples/deformable_cylinders_bending_3d.py)

![3D Euler-Bernoulli Fiber Bending](docs/assets/gallery/cylinders_3d_finite_bending.png)

### 3. 3D Continuous (Infinite-Length) Wavy Deformable Cylinders (`VF = 24%`, 8 fibers)
3-axis `PERIODIC` continuous-fiber composite RVE (`continuous=True` / `fiber_length=math.inf`) whose fibers span the full RVE thickness from `bottom` to `top` with $C^1$-periodic sinusoidal waviness and Euler-Bernoulli contact bending, paired with its conforming 3D tetrahedral mesh (`X/Y/Z` periodic nodes verified, flush `Fibers_Bottom` / `Fibers_Top` cross-sections).
- **Example script:** [`examples/continuous_cylinders_3d.py`](examples/continuous_cylinders_3d.py)

![3D Continuous Wavy Deformable Cylinders](docs/assets/gallery/cylinders_3d_continuous.png)

### 4. 3D Periodic Closed Irregular NURBS Particles (`VF = 16%`, 6 particles)
3-axis `PERIODIC` 3D box populated with distinct watertight genus-0 irregular NURBS particles relaxed via rigid-body translation and SO(3) quaternion rotation, paired with its conforming 3D volume mesh constructed from exact Boehm-split NURBS solids (`X/Y/Z` periodic nodes verified).
- **Example script:** [`examples/nurbs_particles_periodic_3d.py`](examples/nurbs_particles_periodic_3d.py)

![3D Periodic Closed Irregular NURBS Particles](docs/assets/gallery/nurbs_3d_periodic_particles.png)

### 5. 3D Mixed-Boundary Triaxial NURBS Particles (`VF = 15%`, 7 particles)
Mixed-boundary 3D RVE (`PERIODIC` in x/y, `FINITE` top/bottom walls in z) of custom triaxial closed irregular NURBS shapes defined via explicit `ParticleShapeDescriptor`s, colored by sphericity alongside its conforming cutaway 3D tetrahedral mesh (`X/Y` periodic nodes verified).
- **Example script:** [`examples/nurbs_particles_mixed_3d.py`](examples/nurbs_particles_mixed_3d.py)

![3D Mixed-Boundary Triaxial NURBS Particles](docs/assets/gallery/nurbs_3d_mixed_boundary.png)

### 6. 3D Periodic Continuous Fibers with Matrix Closed-NURBS Voids (`Void VF = 8%`, 4 voids)
3-axis `PERIODIC` continuous wavy fiber composite RVE (`DeformableCylinderRVE3D.insert_voids`) with prolate inter-fiber tubular closed-NURBS voids (`VoidShapeDescriptor.inter_fiber_tubular`) that may wrap around and touch fibers while subtracting **only from the matrix** (leaving all fibers completely intact). Single-pass OpenCASCADE General Fuse boolean subtraction removes matrix void cavities while preserving perforated `X/Y/Z` periodic boundary nodes and tagging cavity walls (both matrix walls and exposed bare fiber patches) as `"VoidSurface"`.
- **Example script:** [`examples/voids_in_cylinders_periodic_3d.py`](examples/voids_in_cylinders_periodic_3d.py)

![3D Periodic Continuous Fibers with Matrix Closed-NURBS Voids](docs/assets/gallery/voids_3d_cylinders_periodic.png)

### 7. 3D Mixed-Boundary NURBS Particles with Coalescing Matrix Voids (`Void VF = 10%`, 6 voids)
Mixed-boundary 3D RVE (`PERIODIC` in x/y, `FINITE` top/bottom walls in z) populated with irregular NURBS particles and overlapping closed-NURBS voids (`allow_void_overlap=True`, `wall_clearance=None`). Overlapping voids boolean-coalesce into connected multi-lobe matrix pores wrapping around intact particles and opening cleanly onto `FINITE` faces, automatically scaled via solid-masked Halton QMC winding-number secant calibration to hit the target matrix porosity (`X/Y` periodic nodes verified).
- **Example script:** [`examples/voids_in_nurbs_coalesced_3d.py`](examples/voids_in_nurbs_coalesced_3d.py)

![3D Mixed-Boundary NURBS Particles with Coalescing Matrix Voids](docs/assets/gallery/voids_3d_nurbs_coalesced.png)

### 3D Packing-Relaxation Animations
All 3D packing modes support multi-frame relaxation GIF export via `rve.animate(...)` (or `CylinderPackingRecorder3D`, `NURBSPackingRecorder3D`, `VoidPackingRecorder3D`), capturing progression from initial overlapping placement to converged equilibrium:

<table>
  <tr>
    <td align="center">
      <img src="docs/assets/gallery/cylinders_3d_relaxation.gif" alt="3D Deformable Cylinder Bending Relaxation" width="320" /><br />
      <em>3D Deformable Cylinder Euler-Bernoulli Bending Relaxation</em>
    </td>
    <td align="center">
      <img src="docs/assets/gallery/nurbs_3d_relaxation.gif" alt="3D Rigid NURBS Particle SO(3) Relaxation" width="320" /><br />
      <em>3D Rigid Closed NURBS Particle Translation + SO(3) Relaxation</em>
    </td>
    <td align="center">
      <img src="docs/assets/gallery/voids_3d_relaxation.gif" alt="3D Closed-NURBS Void Packing SO(3) Relaxation" width="320" /><br />
      <em>3D Closed-NURBS Void Packing Translation + SO(3) Relaxation</em>
    </td>
  </tr>
</table>

## Installation

### Prerequisites

- Python 3.10+
- [GMSH SDK](https://gmsh.info/) (installed via `pip`)

### Install Dependencies

```bash
pip install -r requirements.txt
```

For building documentation:
```bash
pip install .[docs]
```

For development (editable install with testing dependencies):
```bash
pip install -e ".[dev]"
```

## Packaging

To build the library as a `.whl` (wheel) file for distribution:

1. Ensure you have `build` installed:
   ```bash
   pip install build
   ```

2. Run the build command:
   ```bash
   python -m build
   ```

The output `.whl` and `.tar.gz` files will be located in the `dist/` directory.

## Quick Start

### 1. Generate and Mesh an RVE

Here is a minimal example to generate a square SVE with periodic boundaries and create a mesh.

```python
from fiber_matrix.rve import FiberRVE

# 1. Initialize RVE
rve = FiberRVE()
rve.initialize_rectangle_rve(
    num_fibers=20,
    vf=0.45,
    avg_diam=5.0,  # microns
    rve_aspect_ratio=1.0
)

# 2. Place Fibers (Solve for non-overlapping configuration)
print("Solving fiber placement...")
iterations = rve.solve_fiber_locations(
    min_spacing_ratio=0.05,
    visualization_path="my_composite_rve.gif",  # Optional GIF of packing relaxation
)
print(f"Solved in {iterations} iterations.")

# 3. Generate Mesh (Save to .msh file)
print("Generating mesh...")
rve.create_mesh(
    mesh_name="my_composite_rve",
    mesh_size_factor=1.0,
    visualize_gui=False
)
print("Mesh generated: my_composite_rve.msh")
```

### 2. Generate a 3D Volume Mesh

The 2D RVE geometry can also be extruded into a 3D volume mesh. For a cubic
RVE, use the generated square RVE width as the extrusion thickness.

```python
from fiber_matrix.rve import FiberRVE

rve = FiberRVE()
rve.initialize_rectangle_rve(
    num_fibers=20,
    vf=0.45,
    avg_diam=5.0,
    rve_aspect_ratio=1.0
)

iterations = rve.solve_fiber_locations(
    min_spacing_ratio=0.1,
    visualization_path="my_composite_rve_3d.gif"
)
print(f"Solved in {iterations} iterations.")

rve.create_3d_mesh(
    mesh_name="my_composite_rve_3d",
    thickness=rve.rve_dims[0],
    mesh_size_factor=1.0,
    z_layers=16,
    visualize_gui=False,
    check_periodicity=True,
    periodic_z=False,
    surface_groups=True,
    composite_surface_groups=False,
    anchor_node_groups=True,
    uniform_mesh=False,
    fiber_mesh_size=0.25,
    matrix_mesh_size=0.75,
    boundary_mesh_size=0.25,
    interface_refinement_distance=0.75,
    boundary_refinement_distance=0.75,
    recombine_prisms=True,
)
print("3D mesh generated: my_composite_rve_3d.msh")
```

When `surface_groups=True`, the 3D mesh includes volume groups named `Matrix`
and `Fibers`, plus material-specific physical surface groups:

```text
Matrix_Left    Matrix_Right    Matrix_Bottom
Matrix_Top     Matrix_Front    Matrix_Back
Fibers_Left    Fibers_Right    Fibers_Bottom
Fibers_Top     Fibers_Front    Fibers_Back
```

When `composite_surface_groups=True`, the 3D mesh also includes whole-face
surface groups that combine matrix and fiber patches:

```text
composite_left    composite_right    composite_bottom
composite_top     composite_front    composite_back
```

When `anchor_node_groups=True`, the 3D mesh includes three 0D physical groups
for mechanical constraints:

```text
anchor_xyz    left-front-bottom corner
anchor_yz     right-front-bottom point along the x direction
anchor_z      left-back-bottom point in the xy plane
```

For MOOSE/libMesh, avoid overlapping physical groups by keeping
`composite_surface_groups=False` and applying whole-face boundary conditions to
both material-specific surfaces in the input file, for example
`boundary = 'Matrix_Left Fibers_Left'`.

Use `mesh_size_factor` with `uniform_mesh=True` for a single global mesh size.
For non-uniform meshes, set `uniform_mesh=False` and control material/domain
sizes with `fiber_mesh_size`, `matrix_mesh_size`, and `boundary_mesh_size`.
The non-uniform mode adds refinement partitions before meshing:
`fiber_mesh_size` applies near fiber/matrix interfaces, `boundary_mesh_size`
applies near exterior domain boundaries, and `matrix_mesh_size` applies away
from those refinement bands. Use `interface_refinement_distance` and
`boundary_refinement_distance` to control how far the fine mesh extends from
those surfaces. Use `z_layers` to control refinement through the extrusion
direction.
Set `recombine_prisms=True` to keep the structured extrusion as prism/wedge
elements, which avoids the radial tetrahedral subdivision pattern inside each
fiber. Set it to `False` if a downstream solver requires tetrahedral elements.

### 3. Visualize Results

You can visualize the generated geometry using the built-in plotting tools or optional callbacks.

```python
import matplotlib.pyplot as plt
from fiber_matrix.visualization import plotting

fig, ax = plt.subplots()
plotting.draw_rve(rve.fibers, rve.boundaries, ax=ax)
plt.show()
```

### 4. 3D Deformable Cylinders: Packing, Conforming Mesh & Visualization

Generate a 3D misaligned deformable cylinder RVE (Euler-Bernoulli beam theory), record a relaxation GIF, build a conforming periodic 3D tetrahedral volume mesh, verify mesh quality, save cutaway figures, and launch an interactive 3D viewer:

```python
from fiber_matrix import (
    BeamEndCondition,
    BoundaryType,
    DeformableCylinderRVE3D,
    create_mesh_viewer_3d,
    save_cylinders_figure_3d,
    save_mesh_figure_3d,
    verify_3d_volume_mesh,
    verify_cylinder_packing,
)

# 1. Initialize a 3-axis periodic 3D box RVE of misaligned deformable cylinders
rve = DeformableCylinderRVE3D()
rve.initialize_box_rve(
    num_fibers=6,
    vf=0.16,
    avg_diam=2.0,
    aspect_ratios=(1.0, 1.0, 1.45),
    fiber_length_ratio=0.72,
    boundary_type=BoundaryType.PERIODIC,
    misalignment_std_deg=10.0,
    end_condition=BeamEndCondition.SIMPLY_SUPPORTED,
    num_elements=10,
    seed=19,
)

# 2. Solve coupled Euler-Bernoulli bending + rigid translation and export GIF
result, gif_path = rve.animate(
    "cylinders_3d_relaxation.gif",
    solve_kwargs={"min_spacing_ratio": 0.06, "rigid_mobility": 0.20},
    color_by="deflection",
    max_frames=20,
)
pack_report = verify_cylinder_packing(rve.cylinders, rve.domain, min_gap=0.06 * 2.0)
assert result.converged and pack_report.passed

# 3. Generate a conforming 3D periodic tetrahedral volume mesh (.msh + .vtk)
mesh_result = rve.create_mesh(
    mesh_name="cylinders_rve_3d",
    mesh_size_factor=0.95,
    check_periodicity=True,
    surface_groups=True,
    interface_group=True,
    anchor_node_groups=True,
)
quality = verify_3d_volume_mesh(mesh_result.msh_path, rve.domain, check_periodicity=True)
assert quality.passed and quality.conformal_interface and quality.periodicity_passed

# 4. Save static shaded 3D figures (microstructure + octant-cutaway mesh)
save_cylinders_figure_3d(
    rve.cylinders, rve.domain, "cylinders_3d.png", color_by="deflection", show_centerlines=True
)
save_mesh_figure_3d(mesh_result.msh_path, "cylinders_3d_mesh.png", cutaway="octant")

# 5. Construct interactive 3D viewers (call viewer.show() in an interactive session)
cyl_viewer = rve.create_viewer(show=False)
mesh_viewer = create_mesh_viewer_3d(mesh_result.msh_path, cutaway_mode="octant", show=False)
mesh_viewer.set_cutaway("plane_z", fraction=0.55)
# cyl_viewer.show()
# mesh_viewer.show()
cyl_viewer.close()
mesh_viewer.close()
```

**Continuous (infinite-length) fiber composites**: Pass `continuous=True` (or `fiber_length=math.inf`) to `DeformableCylinderRVE3D.initialize_box_rve(...)` so fibers span wall-to-wall from `bottom` to `top` without internal fiber ends:
- With `boundary_type=BoundaryType.PERIODIC` (all 3 axes periodic) and `misalignment_std_deg > 0`, fibers are initialized with $C^\infty$ z-periodic waviness and default to `BeamEndCondition.PERIODIC`, yielding strictly 3D-periodic (`X/Y/Z`) conforming volume meshes (see [`examples/continuous_cylinders_3d.py`](examples/continuous_cylinders_3d.py)).
- With `boundary_type={"x": BoundaryType.PERIODIC, "y": BoundaryType.PERIODIC, "z": BoundaryType.FINITE}` and `misalignment_std_deg > 0`, fibers are straight tilted continuous cylinders spanning the full thickness with flush elliptical cut faces on `Fibers_Bottom` / `Fibers_Top` and verified `X/Y` periodic matching.

### 5. 3D Rigid Closed Irregular NURBS Particles: Packing, Conforming Mesh & Visualization

Generate distinct watertight genus-0 irregular NURBS particles, solve non-overlapping rigid translation + SO(3) rotation, generate a conforming periodic 3D volume mesh via exact Boehm-split NURBS solids, and visualize:

```python
from fiber_matrix import (
    BoundaryType,
    ParticleShapeDescriptor,
    RigidNURBSPackingRVE3D,
    save_mesh_figure_3d,
    save_nurbs_figure_3d,
    verify_3d_volume_mesh,
    verify_nurbs_packing_independent,
)

# 1. Define distinct triaxial irregular NURBS particle descriptors
descriptors = [
    ParticleShapeDescriptor(
        equivalent_radius=1.0,
        aspect_ratios=(1.35, 1.0, 0.72),
        roughness=0.22,
        angularity=0.45,
        seed=100 + i,
    )
    for i in range(4)
]

rve = RigidNURBSPackingRVE3D()
rve.initialize_box_rve(
    num_particles=len(descriptors),
    vf=0.14,
    boundary_type=BoundaryType.PERIODIC,
    shape_descriptors=descriptors,
    seed=11,
)
initial_sigs = [p.shape.rigidity_signature() for p in rve.particles]

# 2. Solve rigid-body + SO(3) relaxation while recording an animated GIF
result, gif_path = rve.animate(
    "nurbs_3d_relaxation.gif",
    solve_kwargs={"min_spacing_ratio": 0.06, "iterations_max": 400},
    color_by="index",
    max_frames=20,
)
pack_report = verify_nurbs_packing_independent(
    rve.particles, rve.domain, min_gap=0.06 * 2.0, initial_signatures=initial_sigs
)
assert result.converged and pack_report.passed and pack_report.rigidity_preserved

# 3. Generate a conforming 3D periodic tetrahedral volume mesh (.msh + .vtk)
mesh_result = rve.create_mesh(
    mesh_name="nurbs_rve_3d",
    mesh_size_factor=0.78,
    check_periodicity=True,
    surface_groups=True,
    anchor_node_groups=True,
)
quality = verify_3d_volume_mesh(mesh_result.msh_path, rve.domain, check_periodicity=True)
assert quality.passed and quality.conformal_interface and quality.periodicity_passed

# 4. Save static 3D microstructure & cutaway mesh figures, or open interactive viewer
save_nurbs_figure_3d(rve.particles, rve.domain, "nurbs_3d.png", color_by="sphericity")
save_mesh_figure_3d(
    mesh_result.msh_path, "nurbs_3d_mesh.png", cutaway="octant", inclusion_color="#ea580c"
)
viewer = rve.create_viewer(show=False)
# viewer.show()
viewer.close()
```

Native 3D conforming meshes (`DeformableCylinderMesher3D` and `RigidNURBSMesher3D`) follow the same physical group conventions as the extruded 3D mesher:
- **Volume groups (3D)**: `Matrix` and `Fibers` (cylinders) or `Particles` (NURBS particles; customizable via `inclusion_group_name`).
- **Exterior boundary surface groups (2D)**: `Matrix_{Side}` and `{Fibers|Particles}_{Side}` when `surface_groups=True`, optional `composite_{side}` when `composite_surface_groups=True`, and optional shared internal `Interface` surfaces when `interface_group=True`.
- **Anchor node groups (0D)**: `anchor_xyz`, `anchor_yz`, and `anchor_z` when `anchor_node_groups=True`.
- **Non-uniform refinement**: Pass `uniform_mesh=False` with `fiber_mesh_size` (or `particle_mesh_size`), `void_mesh_size`, `matrix_mesh_size`, `boundary_mesh_size`, `interface_refinement_distance`, and `boundary_refinement_distance`.

### 6. 3D Closed-NURBS Voids & Porosity Subtraction

Insert irregular closed-NURBS void cavities into any 3D RVE (`DeformableCylinderRVE3D.insert_voids`, `RigidNURBSPackingRVE3D.insert_voids`, extruded `FiberRVE.insert_voids_3d`, or standalone `VoidPackingRVE3D`), as well as 2D irregular pores (`FiberRVE` + `insert_voids_2d`) and zero- or finite-thickness interlaminar voids in periodic laminates (`LaminateRVE3D`).

Key void capabilities:
- **Morphology Presets**: `VoidShapeDescriptor.spherical_pore(...)`, `VoidShapeDescriptor.inter_fiber_tubular(...)`, `VoidShapeDescriptor.inter_ply_pancake(...)`, or custom irregular NURBS parameters.
- **Matrix-Only Volume Subtraction**: Voids may touch or wrap around fibers and particle inclusions during placement without repulsion, subtracting **exclusively from the `Matrix`** in a single OpenCASCADE General Fuse pass while keeping `Fibers`, `Particles`, and `Interphase` volumes completely intact and reporting exact post-cut fractions (`mesh_result.void_volume_fraction`, `mesh_result.effective_inclusion_vf`, `mesh_result.effective_matrix_vf`).
- **Non-Overlapping vs. Coalescing Pores**: Set `allow_void_overlap=False` (default) for SO(3) + translation void-void relaxation, or `allow_void_overlap=True` for overlapping voids that boolean-coalesce into connected matrix cavities with automatic solid-masked Halton QMC winding-number calibration to match target `void_vf`.
- **Boundary Semantics & Cavity Tagging**: Preserves perforated `PERIODIC` faces (including 3-axis periodic hexagons), opens onto `FINITE` faces by default (`wall_clearance=None`) or stays interior (`wall_clearance >= 0.0`), supports symmetry-plane mirroring (`mirror_across_symmetric=True`), and optionally exports internal cavity walls as a `"VoidSurface"` physical group (`void_surface_group=True`) with local cavity refinement (`void_mesh_size`).

#### 6a. Matrix Voids Wrapping Around Intact Fibers in a Periodic 3D Composite RVE

See [`examples/voids_in_cylinders_periodic_3d.py`](examples/voids_in_cylinders_periodic_3d.py) and [`examples/voids_in_nurbs_coalesced_3d.py`](examples/voids_in_nurbs_coalesced_3d.py) for complete scripts:

```python
from fiber_matrix import (
    BoundaryType,
    DeformableCylinderRVE3D,
    VoidShapeDescriptor,
    save_cylinders_figure_3d,
    save_mesh_figure_3d,
    verify_3d_volume_mesh,
)

# 1. Pack a 3-axis periodic continuous fiber composite RVE
rve = DeformableCylinderRVE3D()
rve.initialize_box_rve(
    num_fibers=6,
    vf=0.22,
    avg_diam=2.0,
    aspect_ratios=(1.0, 1.0, 1.35),
    continuous=True,
    boundary_type=BoundaryType.PERIODIC,
    misalignment_std_deg=6.5,
    seed=23,
)
rve.solve(min_spacing_ratio=0.06, rigid_mobility=0.25)

# 2. Insert prolate inter-fiber NURBS voids (calibrated to matrix-only porosity; fibers stay intact)
void_descs = [
    VoidShapeDescriptor.inter_fiber_tubular(equivalent_radius=1.0, elongation=2.2, seed=200 + i)
    for i in range(4)
]
void_res = rve.insert_voids(
    num_voids=len(void_descs),
    void_vf=0.08,
    shape_descriptors=void_descs,
    allow_void_overlap=False,  # Set True to allow void-void coalescence
    min_spacing_ratio=0.05,
    seed=123,
)
assert void_res.converged

# 3. Mesh with conforming void subtraction and verify perforated X/Y/Z periodicity
mesh_result = rve.create_mesh(
    mesh_name="porous_cylinders_3d",
    mesh_size_factor=0.85,
    check_periodicity=True,
    surface_groups=True,
    anchor_node_groups=True,
    void_surface_group=True,
)
quality = verify_3d_volume_mesh(mesh_result.msh_path, rve.domain, check_periodicity=True)
assert quality.passed and quality.periodicity_passed and quality.void_surface_face_count > 0
print(
    f"Void VF={mesh_result.void_volume_fraction:.3f}, "
    f"Effective Fiber VF={mesh_result.effective_inclusion_vf:.3f}"
)

# 4. Visualize microstructure with translucent void overlay & cutaway porous mesh
save_cylinders_figure_3d(rve.cylinders, rve.domain, "porous_cylinders_3d.png", voids=rve.voids)
save_mesh_figure_3d(mesh_result.msh_path, "porous_cylinders_mesh_3d.png", cutaway="octant")
```

#### 6b. Standalone Porous Matrix RVE (`VoidPackingRVE3D`)

```python
from fiber_matrix import (
    BoundaryType,
    VoidPackingRVE3D,
    VoidShapeDescriptor,
    save_mesh_figure_3d,
    save_voids_figure_3d,
    verify_3d_volume_mesh,
    verify_void_configuration,
)

# 1. Initialize a 3-axis periodic porous RVE of irregular closed-NURBS voids
void_descs = [
    VoidShapeDescriptor.inter_fiber_tubular(equivalent_radius=1.0, elongation=2.0, seed=50 + i)
    for i in range(4)
]
rve = VoidPackingRVE3D()
rve.initialize_box_rve(
    num_voids=len(void_descs),
    void_vf=0.12,
    boundary_type=BoundaryType.PERIODIC,
    shape_descriptors=void_descs,
    allow_void_overlap=False,
    seed=17,
)

# 2. Relax void-void overlaps via SO(3) + translation and export GIF
result, gif_path = rve.animate(
    "voids_3d_relaxation.gif",
    solve_kwargs={"min_spacing_ratio": 0.05, "iterations_max": 300},
    max_frames=16,
)
void_report = verify_void_configuration(
    rve.voids, rve.domain, allow_void_overlap=False, min_gap=0.05 * 2.0, target_void_vf=0.12
)
assert result.converged and void_report.passed

# 3. Subtract voids from the 3D volume mesh and verify perforated periodicity
mesh_result = rve.create_mesh(
    mesh_name="porous_rve_3d",
    mesh_size_factor=0.80,
    check_periodicity=True,
    surface_groups=True,
    anchor_node_groups=True,
    void_surface_group=True,
)
quality = verify_3d_volume_mesh(mesh_result.msh_path, rve.domain, check_periodicity=True)
assert quality.passed and quality.periodicity_passed and quality.void_surface_face_count > 0

# 4. Save static 3D void microstructure & cutaway porous mesh figures
save_voids_figure_3d(rve.voids, rve.domain, "voids_3d.png", color_by="sphericity")
save_mesh_figure_3d(mesh_result.msh_path, "porous_3d_mesh.png", cutaway="octant")
```

### 7. 2D Irregular Solid Inclusions, Voids & Minimum Clearance (`min_distance`)

Generate distinct 2D irregular solid inclusions (`ParticleShapeDescriptor2D`, `IrregularParticleRVE2D`) and irregular voids/pores (`VoidShapeDescriptor2D`, `VoidPackingRVE2D`), enforce an explicit minimum boundary-to-boundary clearance `min_distance > 0` across interior and periodic images, and generate conforming 2D meshes (see [`examples/irregular_shapes_and_voids_2d.py`](examples/irregular_shapes_and_voids_2d.py)):

```python
from fiber_matrix import (
    BoundaryType,
    IrregularParticleRVE2D,
    ParticleShapeDescriptor2D,
    VoidShapeDescriptor2D,
    compute_2d_packing_clearance,
    verify_2d_mesh,
)

# 1. Pack irregular 2D solid particles with explicit min_distance >= 0.18
descs = [
    ParticleShapeDescriptor2D(
        equivalent_radius=1.0, aspect_ratio=1.35, roughness=0.22, angularity=0.25, seed=10 + i
    )
    for i in range(6)
]
rve = IrregularParticleRVE2D()
rve.initialize_rectangle_rve(
    num_particles=len(descs),
    vf=0.32,
    boundary_type=BoundaryType.PERIODIC,
    shape_descriptors=descs,
    seed=42,
)
rve.solve(min_distance=0.18, seed=42)

# 2. Insert interstitial irregular pores while maintaining clearance >= 0.12
pore_descs = [VoidShapeDescriptor2D.interstitial_pore(equivalent_radius=0.45, seed=90 + i) for i in range(2)]
rve.insert_pores(num_pores=2, void_vf=0.03, min_distance=0.12, shape_descriptors=pore_descs, seed=99)

clearance = compute_2d_packing_clearance([*rve.particles, *rve.pores], rve.boundaries, min_distance=0.12)
assert clearance.passed and clearance.min_pairwise_distance >= 0.12

# 3. Generate a conforming periodic 2D mesh and verify signed Jacobians & periodicity
mesh_res = rve.create_mesh("irregular_2d_rve", mesh_size_factor=0.55, check_periodicity=True)
quality = verify_2d_mesh(mesh_res.msh_path, rve.boundaries, check_periodicity=True, has_voids=True)
assert quality.passed and quality.periodicity_passed
```

### 8. 2D & 3D Mesh Controls and Systematic Mesh Convergence

Configure linear or quadratic elements (`element_order=1, 2`), element recombination (`tri`, `quad`, `quad_dominant`, `tet`, `hex`, `prism`), and local proximity/gap, curvature, and grading sizing via `MeshControls`, and evaluate systematic Richardson/Roache GCI mesh convergence on fixed 2D or 3D microstructures via `run_mesh_convergence` (see [`examples/mesh_controls_and_convergence.py`](examples/mesh_controls_and_convergence.py)):

```python
from fiber_matrix import (
    IrregularParticleRVE2D,
    MeshControls,
    run_mesh_convergence,
    verify_2d_mesh,
)

rve = IrregularParticleRVE2D()
rve.initialize_rectangle_rve(num_particles=4, vf=0.30, seed=17)
rve.solve(min_distance=0.14, seed=17)

# Quadratic pure-quadrilateral mesh with proximity, curvature, and interface-grading sizing
controls = MeshControls(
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
quad_res = rve.create_mesh("irregular_quad2", mesh_controls=controls, check_periodicity=True)
assert verify_2d_mesh(quad_res.msh_path, rve.boundaries, check_periodicity=True).passed

# Fixed-microstructure coarse-to-fine convergence study with user callback
conv = run_mesh_convergence(
    rve,
    coarse_mesh_size=0.95,
    num_levels=3,
    refinement_ratio=1.55,
    output_dir="conv_study_2d",
    mesh_controls=MeshControls(element_order=1, element_type="tri"),
    callback=lambda lvl: {"specific_interface": lvl.builtin_qois["interface_measure"] / lvl.builtin_qois["total_measure"]},
)
print(conv.qoi_metrics["specific_interface"].to_dict())
```

### 9. Reproducible Multi-Seed 2D & 3D SVE Ensembles

Generate RNG-isolated multi-seed 2D and 3D SVE realization ensembles (`"circular_2d"`, `"shaped_2d"`, `"irregular_2d"`, `"porous_2d"`, `"extruded_3d"`, `"cylinders_3d"`, `"nurbs_particles_3d"`, `"porous_3d"`, or `"custom"`), batch-mesh all realizations, and export aggregated Student-*t* confidence intervals to JSON/CSV (see [`examples/sve_ensemble_2d_3d.py`](examples/sve_ensemble_2d_3d.py)):

```python
from fiber_matrix import BoundaryType, MeshControls, SVEEnsembleConfig, run_sve_ensemble

cfg = SVEEnsembleConfig(
    mode="irregular_2d",
    num_realizations=4,
    master_seed=2026,
    rve_kwargs={"num_particles": 5, "vf": 0.32, "boundary_type": BoundaryType.PERIODIC},
    solve_kwargs={"min_distance": 0.14},
    generate_meshes=True,
    output_dir="sve_2d_batch",
    mesh_controls=MeshControls(element_order=1, element_type="tri", mesh_size=0.75),
    confidence_level=0.95,
)
ens = run_sve_ensemble(cfg)
vf_summary = ens.statistics["inclusion_fraction"]
print(f"VF mean={vf_summary.mean:.4f}, 95% CI=[{vf_summary.ci_low:.4f}, {vf_summary.ci_high:.4f}]")
ens.save_summary_json("sve_2d_summary.json")
ens.save_realizations_csv("sve_2d_realizations.csv")
```

## Documentation

Full API documentation is published on GitHub Pages at:

https://afrl.github.io/fiber-matrix-sve-generator/

Source repository: https://github.com/afrl/fiber-matrix-sve-generator

You can also build and view it locally:

```bash
# Build and serve the documentation site
python build_docs.py --serve
```

Then open your browser to `http://127.0.0.1:8000`.

You can also build a static offline version:

```bash
python build_docs.py --offline
```

Then open `site/index.html`, or deploy the generated `site/` directory to
GitHub Pages.

## Project Structure

- `fiber_matrix/`: Main package source.
  - `models/`: 2D and 3D geometric entities (`fiber.py`, `boundary.py`, `irregular_2d.py`, `boundary_3d.py`, `beam.py`, `cylinder_3d.py`, `nurbs.py`, `nurbs_generator.py`, `rigid_particle_3d.py`, `void_3d.py`, `coating.py`, `cross_section.py`, `shaped_fiber_3d.py`, `defects_2d.py`, `laminate.py`).
  - `generation/`: 2D fiber/shaped/irregular placement & clearance (`placement.py`, `shaped_packing_2d.py`, `irregular_packing_2d.py`, `defects_2d.py`), 3D deformable cylinder & orientation-tensor packing (`cylinder_packing_3d.py`, `orientation_sampling.py`), 3D rigid NURBS & void insertion (`nurbs_collision.py`, `nurbs_packing_3d.py`, `void_insertion_3d.py`), 3D hybrid/laminate RVEs (`hybrid_rve_3d.py`, `laminate_3d.py`), and multi-seed 2D/3D SVE ensembles (`ensemble.py`).
  - `meshing/`: GMSH OpenCASCADE meshers for 2D (`gmsh_mesher.py`, `irregular_mesher_2d.py`, `shaped_mesher_2d.py`, `defects_mesher_2d.py`), extruded 3D (`gmsh_mesher_3d.py`), native 3D conforming cylinders, NURBS particles, voids, hybrid & laminate RVEs (`gmsh_mesher_3d_packing.py`, `shaped_mesher_3d.py`, `hybrid_mesher_3d.py`, `laminate_mesher_3d.py`), unified 2D/3D controls & convergence (`mesh_controls.py`, `convergence.py`), and zero-thickness cohesive zone element splitting (`cohesive.py`).
  - `export/`: Per-element local material orientation field export (`orientation.py`) and periodic voxel/FFT rasterization to `.vti`, `.npy`, and HDF5 (`voxel.py`).
  - `analysis/`: Quantitative microstructure characterization & SVE ensemble statistics (`ensemble_stats.py`, `spatial.py`, `voronoi.py`, `pores.py`, `orientation.py`).
  - `visualization/`: 2D plotting (`plotting.py`), 3D static microstructure, void & cutaway mesh plotting (`plotting_3d.py`), 3D packing-relaxation GIF exporters (`animation_3d.py`), and interactive 3D Matplotlib viewer (`viewer_3d.py`).
- `docs/`: Documentation source files and 2D/3D gallery assets (`docs/assets/gallery/`).
- `examples/`: Runnable 2D, extruded 3D, and native 3D example scripts plus gallery generators (`generate_gallery.py`, `generate_gallery_3d.py`).
- `tests/`: Automated test suite covering 2D/3D packing, conforming meshing, visualization, and documentation integrity.

## Troubleshooting

### Headless VM / Docker / Cloud Workstations: `OSError: libGLU.so.1`

When importing `fiber_matrix` (specifically its `gmsh` dependency) on a headless system, you may receive an error such as:
```text
OSError: libGLU.so.1: cannot open shared object file: No such file or directory
```
This occurs because `gmsh` relies on dynamic system graphics libraries even when running in headless mode. To resolve this issue, use one of the following options:

#### Method 1: Install Mesa software-rendering libraries (Requires `sudo`)
On Debian/Ubuntu-based cloud workstations or Docker containers, install the software-rendering Mesa libraries:
```bash
sudo apt-get update && sudo apt-get install -y libglu1-mesa libgl1
```
For extremely minimal environments, you may also need related X11/GL system components:
```bash
sudo apt-get update && sudo apt-get install -y \
    libglu1-mesa \
    libgl1-mesa-glx \
    libxcursor1 \
    libxinerama1 \
    libxft2 \
    libxrender1
```

#### Method 2: Force software rendering
To prevent OpenGL errors on headless VMs, force CPU software rendering via environment variable:
```bash
export LIBGL_ALWAYS_SOFTWARE=1
```
Or set it programmatically in your Python script before importing `gmsh`:
```python
import os
os.environ["LIBGL_ALWAYS_SOFTWARE"] = "1"
```

#### Method 3: Use Conda (No `sudo` required)
If you lack administrative privileges on the workstation, install `gmsh` via Conda. Conda packs precompiled headless-compatible versions of these graphic libraries directly within your user-space virtual environment:
```bash
conda install -c conda-forge gmsh
```

## License

[Apache 2.0](LICENSE)

