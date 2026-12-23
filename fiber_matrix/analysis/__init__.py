"""Microstructural characterization and SVE ensemble statistics for 2D and 3D RVEs.

Provides pure NumPy/SciPy implementations of:
- Radial distribution function ``g(r)`` (:func:`compute_rdf`),
- Ripley's ``K(r)`` and ``L(r)`` clustering metrics (:func:`compute_ripley_k_l`),
- Surface-to-surface nearest-neighbor spacing distributions (:func:`compute_nearest_neighbor_spacing`),
- Periodic and finite Voronoi tessellation local volume fractions (:func:`compute_voronoi_local_vf`),
- Periodic void connectivity, percolation, and pore-throat graphs (:func:`analyze_void_connectivity`),
- Realized Advani-Tucker orientation tensors ``a2`` / ``a4`` (:func:`compute_orientation_tensor`),
- Multi-seed SVE ensemble statistics (:func:`compute_ensemble_statistics`).
"""

from .ensemble_stats import (
    EnsembleStatisticsReport,
    MetricEnsembleSummary,
    compute_ensemble_statistics,
)
from .orientation import OrientationTensorResult, compute_orientation_tensor
from .pores import VoidConnectivityResult, analyze_void_connectivity
from .spatial import (
    NearestNeighborSpacingResult,
    RDFResult,
    RipleyResult,
    compute_nearest_neighbor_spacing,
    compute_rdf,
    compute_ripley_k_l,
)
from .voronoi import VoronoiLocalVFResult, compute_voronoi_local_vf

__all__ = [
    "RDFResult",
    "compute_rdf",
    "RipleyResult",
    "compute_ripley_k_l",
    "NearestNeighborSpacingResult",
    "compute_nearest_neighbor_spacing",
    "VoronoiLocalVFResult",
    "compute_voronoi_local_vf",
    "VoidConnectivityResult",
    "analyze_void_connectivity",
    "OrientationTensorResult",
    "compute_orientation_tensor",
    "MetricEnsembleSummary",
    "EnsembleStatisticsReport",
    "compute_ensemble_statistics",
]
