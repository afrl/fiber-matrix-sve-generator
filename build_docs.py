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
            "::: fiber_matrix.models.rigid_particle_3d\n"
        ),
        "generation.md": (
            "# Generation & Packing\n\n"
            "## 2D Fiber Placement\n"
            "::: fiber_matrix.generation.placement\n\n"
            "## 3D Deformable Cylinder Packing\n"
            "::: fiber_matrix.generation.cylinder_packing_3d\n\n"
            "## 3D NURBS Collision Detection\n"
            "::: fiber_matrix.generation.nurbs_collision\n\n"
            "## 3D Rigid NURBS Particle Packing\n"
            "::: fiber_matrix.generation.nurbs_packing_3d\n"
        ),
        "meshing.md": "# 2D Meshing\n\n::: fiber_matrix.meshing.gmsh_mesher\n",
        "meshing_3d.md": (
            "# 3D Meshing\n\n"
            "## Extruded 3D RVE Meshing\n"
            "::: fiber_matrix.meshing.gmsh_mesher_3d\n\n"
            "## Native 3D Conforming Cylinder & NURBS Meshing\n"
            "::: fiber_matrix.meshing.gmsh_mesher_3d_packing\n"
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

## Fixed Distribution Workflow

For extruded 3D mesh convergence studies, use:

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
        "3d_meshing.md": three_d_content,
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
  - 3D RVE Meshing: 3d_meshing.md
  - API Reference:
    - 2D RVE Interface: api/rve.md
    - Models: api/models.md
    - Generation & Packing: api/generation.md
    - 2D Meshing: api/meshing.md
    - 3D Meshing: api/meshing_3d.md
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
            # interactive process, let it take over stdout/stderr
            subprocess.call([sys.executable, "-m", "mkdocs", "serve"], env=env)
        except KeyboardInterrupt:
            print("\nStopped.")
        return

    if "--offline" in sys.argv:
        print("Building offline documentation site...")
    else:
        print("Building documentation site...")

    try:
        # Use python -m mkdocs to ensure we use the module in the current venv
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
