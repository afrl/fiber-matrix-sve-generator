"""Solver-ready physics metadata and periodic voxel/FFT export subpackage.

Provides:
- Per-element local orthonormal material orientation basis computation and export
  (:mod:`fiber_matrix.export.orientation`).
- Periodic 2D/3D voxel grid rasterization with volume-averaged composite
  boundary voxels and lossless export to ``.vti``, ``.npy``, and HDF5
  (:mod:`fiber_matrix.export.voxel`).
"""

from fiber_matrix.export.orientation import (
    OrientationFieldResult,
    OrientationVerificationReport,
    compute_element_orientations,
    export_orientations_hdf5,
    export_orientations_json,
    export_orientations_npz,
    export_orientations_vtk,
    load_orientations_hdf5,
    load_orientations_json,
    load_orientations_npz,
)
from fiber_matrix.export.voxel import (
    PHASE_FIBER,
    PHASE_INTERPHASE,
    PHASE_MATRIX,
    PHASE_PARTICLE,
    PHASE_VOID,
    VoxelGridResult,
    load_voxel_hdf5,
    load_voxel_npy,
    load_voxel_vti,
    rasterize_rve_voxels,
    save_voxel_hdf5,
    save_voxel_npy,
    save_voxel_vti,
)

__all__ = [
    "OrientationFieldResult",
    "OrientationVerificationReport",
    "compute_element_orientations",
    "export_orientations_npz",
    "export_orientations_hdf5",
    "export_orientations_json",
    "export_orientations_vtk",
    "load_orientations_npz",
    "load_orientations_hdf5",
    "load_orientations_json",
    "PHASE_MATRIX",
    "PHASE_FIBER",
    "PHASE_PARTICLE",
    "PHASE_INTERPHASE",
    "PHASE_VOID",
    "VoxelGridResult",
    "rasterize_rve_voxels",
    "save_voxel_npy",
    "load_voxel_npy",
    "save_voxel_hdf5",
    "load_voxel_hdf5",
    "save_voxel_vti",
    "load_voxel_vti",
]
