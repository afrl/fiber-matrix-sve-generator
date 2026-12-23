# Examples

These scripts show how to generate 2D RVEs, extruded 3D RVEs, native 3D
deformable cylinder & rigid irregular NURBS particle RVEs, and fixed fiber
distributions for mesh convergence studies. Run commands from the repository
root.

All examples write files into `examples/output/`.

## 2D RVE / SVE Examples

Use these examples when you want a 2D fiber/matrix cross-section microstructure and mesh:

```bash
python examples/periodic_square_rve.py
python examples/finite_square_rve.py
python examples/periodic_hex_rve.py
python examples/finite_hex_rve.py
python examples/polydisperse_square_rve.py
python examples/bimodal_hybrid_rve.py
python examples/composite_ply_mixed_rve.py
python examples/symmetric_unit_cell_rve.py
```

To regenerate all 2D gallery figures and the relaxation GIF displayed in the root `README.md` (`docs/assets/gallery/`):

```bash
python examples/generate_gallery.py
```

Each standalone 2D script:

- Initializes the selected RVE/SVE geometry (`square`, `rectangular`, or `hexagonal`).
- Places monodisperse, polydisperse, or bimodal fibers.
- Solves fiber overlap and minimum spacing constraints under `PERIODIC`, `FINITE`, `SYMMETRIC`, or mixed per-edge boundaries.
- Writes `.msh`, `.vtk`, and `.gif` files in `examples/output/`.

## 2D Irregular Shapes, Mesh Controls/Convergence & SVE Ensemble Examples

Use these standalone headless scripts for 2D irregular solid inclusions and voids with `min_distance` clearance enforcement, 2D/3D `MeshControls` and systematic Richardson/GCI mesh convergence, and multi-seed 2D/3D SVE ensembles:

```bash
LIBGL_ALWAYS_SOFTWARE=1 MPLBACKEND=Agg python examples/irregular_shapes_and_voids_2d.py
LIBGL_ALWAYS_SOFTWARE=1 MPLBACKEND=Agg python examples/mesh_controls_and_convergence.py
LIBGL_ALWAYS_SOFTWARE=1 MPLBACKEND=Agg python examples/sve_ensemble_2d_3d.py
```

- `irregular_shapes_and_voids_2d.py`: Packs and meshes a periodic 2D irregular particle + interstitial pore RVE (`ParticleShapeDescriptor2D`, `IrregularParticleRVE2D`) and a finite-wall 2D porous void RVE (`VoidShapeDescriptor2D`, `VoidPackingRVE2D`) with `min_distance > 0`, verifying exact boundary clearance (`compute_2d_packing_clearance`) and 2D mesh quality (`verify_2d_mesh`).
- `mesh_controls_and_convergence.py`: Demonstrates `MeshControls` (quadratic `element_order=2` 2D pure-quad meshes with proximity, curvature, and interface-grading sizing; 3D periodic all-hexahedral cylinder meshes) and runs systematic 2D and 3D `run_mesh_convergence` studies with user callbacks, Richardson extrapolation, and Roache GCI metrics.
- `sve_ensemble_2d_3d.py`: Runs reproducible multi-seed 2D (`irregular_2d`) and 3D (`cylinders_3d`) SVE ensembles (`SVEEnsembleConfig`, `run_sve_ensemble`) with batch meshing, exports JSON/CSV statistical summaries, and plots cumulative running-mean and 95% Student-*t* confidence intervals.

## Native 3D Examples (Deformable Cylinders & Irregular NURBS Particles)

Use these standalone scripts to pack, verify, mesh, and visualize native 3D
microstructures (Euler-Bernoulli deformable cylinders with fiber misalignment
and watertight closed irregular NURBS particles):

```bash
LIBGL_ALWAYS_SOFTWARE=1 MPLBACKEND=Agg python examples/deformable_cylinders_periodic_3d.py
LIBGL_ALWAYS_SOFTWARE=1 MPLBACKEND=Agg python examples/deformable_cylinders_bending_3d.py
LIBGL_ALWAYS_SOFTWARE=1 MPLBACKEND=Agg python examples/continuous_cylinders_3d.py
LIBGL_ALWAYS_SOFTWARE=1 MPLBACKEND=Agg python examples/nurbs_particles_periodic_3d.py
LIBGL_ALWAYS_SOFTWARE=1 MPLBACKEND=Agg python examples/nurbs_particles_mixed_3d.py
LIBGL_ALWAYS_SOFTWARE=1 MPLBACKEND=Agg python examples/voids_in_cylinders_periodic_3d.py
LIBGL_ALWAYS_SOFTWARE=1 MPLBACKEND=Agg python examples/voids_in_nurbs_coalesced_3d.py
```

To regenerate all 8 3D gallery figures and relaxation GIFs displayed in the root
`README.md` (`docs/assets/gallery/`):

```bash
LIBGL_ALWAYS_SOFTWARE=1 MPLBACKEND=Agg python examples/generate_gallery_3d.py
```

Each standalone native 3D script:

- Exposes a deterministic `build_rve(seed=...)` helper plus a runnable `main()`.
- Solves 3D overlap resolution (coupled Euler-Bernoulli beam bending + rigid translation for cylinders, or rigid translation + SO(3) quaternion rotation for closed NURBS particles) and verifies clearances independently.
- Generates a conforming 3D tetrahedral volume mesh (`.msh` and `.vtk`) with physical groups and runs `verify_3d_volume_mesh(..., check_periodicity=True)`.
- Saves shaded 3D microstructure PNGs and octant-cutaway 3D mesh PNGs into `examples/output/` (plus multi-frame relaxation GIFs in `deformable_cylinders_periodic_3d.py`, `deformable_cylinders_bending_3d.py`, and `nurbs_particles_periodic_3d.py`).

*(Setting `LIBGL_ALWAYS_SOFTWARE=1 MPLBACKEND=Agg` runs Gmsh and Matplotlib in headless CPU mode with zero GPU vRAM usage.)*

## Direct 3D RVE Example

Use this example when you want to generate a new random fiber distribution and
mesh it in one run:

```bash
python examples/periodic_square_rve_3d.py
```

This script:

- Creates a periodic square 2D RVE.
- Solves the fiber distribution.
- Extrudes the 2D RVE into a 3D volume mesh.
- Writes `periodic_square_rve_3d.msh` and `periodic_square_rve_3d.vtk`.

Important controls inside the script:

```python
uniform_mesh=False
fiber_mesh_size=0.25
matrix_mesh_size=0.75
boundary_mesh_size=0.25
interface_refinement_distance=0.75
boundary_refinement_distance=0.75
z_layers=24
recombine_prisms=True
surface_groups=True
composite_surface_groups=False
anchor_node_groups=True
```

Set `uniform_mesh=True` to use the old global `mesh_size_factor` behavior. Set
`uniform_mesh=False` to use separate mesh sizes for the fiber, matrix, and
exterior domain boundaries. Decrease `fiber_mesh_size`, `matrix_mesh_size`, or
`boundary_mesh_size` to refine the corresponding region. The non-uniform mode
adds refinement partitions, so `interface_refinement_distance` and
`boundary_refinement_distance` control how far the fine mesh extends from the
fiber/matrix interfaces and exterior domain boundaries. Increase `z_layers` for
more through-thickness refinement. Set `recombine_prisms=True` to use prism/wedge
elements in the extrusion direction, which avoids the radial tetrahedral
subdivision pattern inside fibers. Set it to `False` if you need tetrahedra.

For MOOSE/libMesh, avoid overlapping physical groups. The recommended setting is:

```python
surface_groups=True
composite_surface_groups=False
```

This creates non-overlapping physical groups:

```text
Matrix_Left    Matrix_Right    Matrix_Bottom
Matrix_Top     Matrix_Front    Matrix_Back
Fibers_Left    Fibers_Right    Fibers_Bottom
Fibers_Top     Fibers_Front    Fibers_Back
Matrix         Fibers
```

Set `anchor_node_groups=True` to add 0D physical groups for mechanical
constraints:

```text
anchor_xyz    left-front-bottom corner
anchor_yz     right-front-bottom point along the x direction
anchor_z      left-back-bottom point in the xy plane
```

For a whole composite face in MOOSE, combine matrix and fiber boundaries in the
input file instead of writing an overlapping physical group. For example:

```text
boundary = 'Matrix_Left Fibers_Left'
```

For a matrix-only concentration boundary condition, use only:

```text
boundary = 'Matrix_Left'
```

## Fixed Distribution Workflow For Mesh Convergence

Use this workflow when you want the same fiber distribution for multiple mesh
sizes. This avoids accidentally changing the microstructure every time you
rerun a mesh convergence study.

### Step 1: Generate And Save One Distribution

```bash
python examples/periodic_square_rve_3d_save_distribution.py
```

This creates one solved fiber distribution and writes:

```text
examples/output/periodic_square_rve_3d_distribution.npz
examples/output/periodic_square_rve_3d_distribution.csv
examples/output/periodic_square_rve_3d_save_distribution.gif
```

The `.npz` file is used by the mesh-generation example. The `.csv` file is for
inspection and records:

```text
fiber_id, x, y, radius
```

Useful controls inside the save-distribution script:

```python
NUM_FIBERS = 77
VF = 0.60
AVG_DIAM = 5.0
RVE_ASPECT_RATIO = 1.0
MIN_SPACING_RATIO = 0.1
RANDOM_SEED = None
```

Set `RANDOM_SEED` to an integer if you want reproducible distribution generation
from scratch.

### Step 2: Mesh The Saved Distribution

```bash
python examples/periodic_square_rve_3d_mesh_from_distribution.py
```

This loads:

```text
examples/output/periodic_square_rve_3d_distribution.npz
```

and writes:

```text
examples/output/periodic_square_rve_3d_from_distribution.msh
examples/output/periodic_square_rve_3d_from_distribution.vtk
```

For mesh convergence studies, edit only these values:

```python
UNIFORM_MESH = False
FIBER_MESH_SIZE = 0.25
MATRIX_MESH_SIZE = 0.75
BOUNDARY_MESH_SIZE = 0.25
Z_LAYERS = 24
```

Example convergence sequence:

```python
FIBER_MESH_SIZE = 0.50
MATRIX_MESH_SIZE = 1.00
BOUNDARY_MESH_SIZE = 0.50
Z_LAYERS = 12
```

```python
FIBER_MESH_SIZE = 0.35
MATRIX_MESH_SIZE = 0.75
BOUNDARY_MESH_SIZE = 0.35
Z_LAYERS = 18
```

```python
FIBER_MESH_SIZE = 0.25
MATRIX_MESH_SIZE = 0.50
BOUNDARY_MESH_SIZE = 0.25
Z_LAYERS = 24
```

Each run uses the same saved fiber distribution. Change `MESH_NAME` if you want
to keep multiple mesh files side by side:

```python
MESH_NAME = "periodic_square_rve_3d_h05"
```

## Output Notes

- `.msh`: Gmsh mesh file for importing into MOOSE/libMesh or other solvers.
- `.vtk`: VTK output for visualization.
- `.png`: Static 2D/3D microstructure and cutaway volume mesh figures.
- `.gif`: 2D or 3D packing-relaxation animation.
- `.npz`: saved NumPy distribution data for remeshing.
- `.csv`: human-readable fiber coordinates and radii.

The extruded 3D examples (`periodic_square_rve_3d*.py`) generate periodic square
RVEs extruded along the z direction, while the native 3D examples
(`deformable_cylinders_*_3d.py`, `continuous_cylinders_3d.py`, and
`nurbs_particles_*_3d.py`) build full 3D box RVEs with finite or continuous
curved cylinders or closed irregular NURBS particles and conforming tetrahedral
volume meshes.
