from .generation.cylinder_packing_3d import (
    CylinderPackingResult,
    DeformableCylinderPackingSolver3D,
    DeformableCylinderRVE3D,
    verify_cylinder_packing,
)
from .generation.nurbs_collision import verify_nurbs_packing_independent
from .generation.nurbs_packing_3d import (
    NURBSPackingResult,
    RigidNURBSPackingRVE3D,
    RigidNURBSPackingSolver3D,
)
from .meshing import (
    DeformableCylinderMesher3D,
    Mesh3DQualityReport,
    Mesh3DResult,
    RigidNURBSMesher3D,
    verify_3d_volume_mesh,
)
from .models.beam import (
    BeamEndCondition,
    EulerBernoulliBeam1D,
    EulerBernoulliBeam3D,
)
from .models.boundary import BoundaryType
from .models.boundary_3d import BoxDomain3D, PlanarBoundary3D
from .models.cylinder_3d import DeformableCylinder3D
from .models.nurbs import ClosedNURBSShape, NURBSSurface
from .models.nurbs_generator import (
    ParticleShapeDescriptor,
    generate_nerds_nurbs_particle,
)
from .models.rigid_particle_3d import RigidNURBSParticle3D
from .rve import FiberRVE
from .visualization import (
    CylinderPackingRecorder3D,
    InteractiveViewer3D,
    Mesh3DPlotData,
    NURBSPackingRecorder3D,
    animate_cylinder_packing_3d,
    animate_nurbs_packing_3d,
    create_cylinder_viewer_3d,
    create_mesh_viewer_3d,
    create_nurbs_viewer_3d,
    draw_cylinders_3d,
    draw_mesh_3d,
    draw_nurbs_particles_3d,
    load_3d_mesh_for_plotting,
    save_cylinders_figure_3d,
    save_mesh_figure_3d,
    save_nurbs_figure_3d,
)

__all__ = [
    # Existing 2D API
    "FiberRVE",
    "BoundaryType",
    # 3D Domain & Boundaries
    "PlanarBoundary3D",
    "BoxDomain3D",
    # 3D Deformable Cylinders (Euler-Bernoulli Beam Theory)
    "BeamEndCondition",
    "EulerBernoulliBeam1D",
    "EulerBernoulliBeam3D",
    "DeformableCylinder3D",
    "DeformableCylinderPackingSolver3D",
    "DeformableCylinderRVE3D",
    "CylinderPackingResult",
    "verify_cylinder_packing",
    # 3D Rigid Closed NURBS Particles
    "NURBSSurface",
    "ClosedNURBSShape",
    "ParticleShapeDescriptor",
    "generate_nerds_nurbs_particle",
    "RigidNURBSParticle3D",
    "RigidNURBSPackingSolver3D",
    "RigidNURBSPackingRVE3D",
    "NURBSPackingResult",
    "verify_nurbs_packing_independent",
    # 3D Conforming Volume Meshing
    "DeformableCylinderMesher3D",
    "RigidNURBSMesher3D",
    "Mesh3DResult",
    "Mesh3DQualityReport",
    "verify_3d_volume_mesh",
    # 3D Visualization, Animation & Interactive Viewer
    "Mesh3DPlotData",
    "load_3d_mesh_for_plotting",
    "draw_cylinders_3d",
    "draw_nurbs_particles_3d",
    "draw_mesh_3d",
    "save_cylinders_figure_3d",
    "save_nurbs_figure_3d",
    "save_mesh_figure_3d",
    "CylinderPackingRecorder3D",
    "NURBSPackingRecorder3D",
    "animate_cylinder_packing_3d",
    "animate_nurbs_packing_3d",
    "InteractiveViewer3D",
    "create_cylinder_viewer_3d",
    "create_nurbs_viewer_3d",
    "create_mesh_viewer_3d",
]
