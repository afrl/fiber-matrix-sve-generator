from . import plotting
from .animation_3d import (
    CylinderPackingRecorder3D,
    CylinderSnapshot3D,
    NURBSPackingRecorder3D,
    NURBSSnapshot3D,
    VoidPackingRecorder3D,
    animate_cylinder_packing_3d,
    animate_nurbs_packing_3d,
    animate_void_packing_3d,
)
from .plotting import draw_rve
from .plotting_3d import (
    Mesh3DPlotData,
    draw_cylinders_3d,
    draw_mesh_3d,
    draw_nurbs_particles_3d,
    draw_voids_3d,
    load_3d_mesh_for_plotting,
    save_cylinders_figure_3d,
    save_mesh_figure_3d,
    save_nurbs_figure_3d,
    save_voids_figure_3d,
)
from .viewer_3d import (
    InteractiveViewer3D,
    create_cylinder_viewer_3d,
    create_mesh_viewer_3d,
    create_nurbs_viewer_3d,
    create_void_viewer_3d,
)

__all__ = [
    # Existing 2D visualization
    "plotting",
    "draw_rve",
    # 3D static visualization
    "Mesh3DPlotData",
    "load_3d_mesh_for_plotting",
    "draw_cylinders_3d",
    "draw_nurbs_particles_3d",
    "draw_voids_3d",
    "draw_mesh_3d",
    "save_cylinders_figure_3d",
    "save_nurbs_figure_3d",
    "save_voids_figure_3d",
    "save_mesh_figure_3d",
    # 3D packing animations
    "CylinderSnapshot3D",
    "NURBSSnapshot3D",
    "CylinderPackingRecorder3D",
    "NURBSPackingRecorder3D",
    "VoidPackingRecorder3D",
    "animate_cylinder_packing_3d",
    "animate_nurbs_packing_3d",
    "animate_void_packing_3d",
    # 3D interactive viewer
    "InteractiveViewer3D",
    "create_cylinder_viewer_3d",
    "create_nurbs_viewer_3d",
    "create_void_viewer_3d",
    "create_mesh_viewer_3d",
]
