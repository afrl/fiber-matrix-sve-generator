# 3D RVE Meshing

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
