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
]
