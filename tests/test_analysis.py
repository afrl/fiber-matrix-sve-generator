"""Comprehensive analytical-fixture tests for fiber_matrix.analysis (Milestone M5)."""

from __future__ import annotations

from dataclasses import dataclass
import itertools
import math
from types import SimpleNamespace
from typing import Dict, List, Tuple

import numpy as np
import pytest

from fiber_matrix.analysis import (
    NearestNeighborSpacingResult,
    OrientationTensorResult,
    RDFResult,
    RipleyResult,
    VoidConnectivityResult,
    VoronoiLocalVFResult,
    analyze_void_connectivity,
    compute_nearest_neighbor_spacing,
    compute_orientation_tensor,
    compute_rdf,
    compute_ripley_k_l,
    compute_voronoi_local_vf,
)
from fiber_matrix.generation.cylinder_packing_3d import DeformableCylinderRVE3D
from fiber_matrix.generation.laminate_3d import LaminateRVE3D
from fiber_matrix.generation.nurbs_packing_3d import RigidNURBSPackingRVE3D
from fiber_matrix.models.boundary import BoundaryType
from fiber_matrix.models.boundary_3d import BoxDomain3D
from fiber_matrix.models.cross_section import CrossSection2D
from fiber_matrix.models.cylinder_3d import DeformableCylinder3D
from fiber_matrix.models.nurbs_generator import (
    ParticleShapeDescriptor,
    generate_nerds_nurbs_particle,
)
from fiber_matrix.models.rigid_particle_3d import RigidNURBSParticle3D
from fiber_matrix.models.shaped_fiber_3d import SweptShapedFiber3D
from fiber_matrix.models.void_3d import (
    RigidNURBSVoid3D,
    VoidShapeDescriptor,
    generate_nurbs_void,
)
from fiber_matrix.rve import FiberRVE


# ===========================================================================
# Helper fixtures & duck-typed mocks (zero imports from M1-M4/M7)
# ===========================================================================


class _MockShapedSection:
    def __init__(self, polygon: np.ndarray, area: float):
        self._poly = np.asarray(polygon, dtype=np.float64)
        self.area = float(area)
        self.bounding_radius = float(np.max(np.linalg.norm(self._poly, axis=1)))


class _MockShapedFiber2D:
    def __init__(self, center: Tuple[float, float], angle: float, section: _MockShapedSection):
        self.center = np.asarray(center, dtype=np.float64)
        self.angle = float(angle)
        self.section = section

    def world_outer_polygon(self, n_pts: int = 64) -> np.ndarray:
        c, s = math.cos(self.angle), math.sin(self.angle)
        R = np.array([[c, -s], [s, c]], dtype=np.float64)
        return self.section._poly @ R.T + self.center[np.newaxis, :]


def _make_sphere_mask_3d(
    shape: Tuple[int, int, int],
    center: Tuple[float, float, float],
    radius: float,
    periodic: bool = True,
) -> np.ndarray:
    nx, ny, nz = shape
    x = np.arange(nx, dtype=np.float64)[:, None, None]
    y = np.arange(ny, dtype=np.float64)[None, :, None]
    z = np.arange(nz, dtype=np.float64)[None, None, :]
    dx = x - center[0]
    dy = y - center[1]
    dz = z - center[2]
    if periodic:
        dx -= nx * np.round(dx / nx)
        dy -= ny * np.round(dy / ny)
        dz -= nz * np.round(dz / nz)
    return (dx * dx + dy * dy + dz * dz) <= radius * radius


# ===========================================================================
# 1. RDF g(r) Tests
# ===========================================================================


class TestRDF:
    def test_2d_csr_g_r_near_unity(self):
        rng = np.random.default_rng(42)
        L = 100.0
        pts = rng.uniform(0.0, L, size=(800, 2))
        res = compute_rdf(pts, domain=(L, L), r_max=25.0, num_bins=25, periodic=True)

        assert isinstance(res, RDFResult)
        assert res.dimension == 2
        assert res.r_centers.shape == (25,)
        assert res.r_edges.shape == (26,)
        assert res.g_r.shape == (25,)
        assert res.pair_counts.shape == (25,)
        assert np.isclose(res.number_density, 800.0 / (L * L), rtol=1e-12)
        # Skip innermost tiny-area bin; mean g(r) across bulk bins must be ~ 1.0
        mean_g = float(np.mean(res.g_r[3:]))
        assert abs(mean_g - 1.0) < 0.04
        assert np.all(np.abs(res.g_r[5:] - 1.0) < 0.12)

    def test_3d_csr_g_r_near_unity(self):
        rng = np.random.default_rng(123)
        L = 50.0
        pts = rng.uniform(0.0, L, size=(600, 3))
        dom = BoxDomain3D((L, L, L), boundary_type=BoundaryType.PERIODIC)
        res = compute_rdf(pts, domain=dom, r_max=20.0, num_bins=20, periodic=True)

        assert res.dimension == 3
        assert np.isclose(res.number_density, 600.0 / (L ** 3), rtol=1e-12)
        mean_g = float(np.mean(res.g_r[4:]))
        assert abs(mean_g - 1.0) < 0.05
        assert np.all(np.abs(res.g_r[6:] - 1.0) < 0.12)

    def test_2d_square_lattice_peak_at_exact_spacing(self):
        a = 4.0
        m = 6
        L = m * a
        xs = (np.arange(m) + 0.5) * a
        gx, gy = np.meshgrid(xs, xs, indexing="ij")
        pts = np.column_stack((gx.ravel(), gy.ravel()))  # 36 points
        res = compute_rdf(pts, domain=(L, L), r_max=0.5 * L, num_bins=60, periodic=True)

        # Zero pairs strictly inside r < a
        below = res.r_edges[1:] < a - 1e-9
        assert np.all(res.pair_counts[below] == 0)

        # Peak bin contains exact r = a with exactly 4 * N ordered nearest-neighbor pairs
        peak_bin = int(np.argmax(res.g_r))
        assert res.r_edges[peak_bin] <= a <= res.r_edges[peak_bin + 1]
        assert res.pair_counts[peak_bin] == 4 * len(pts)

    def test_3d_simple_cubic_lattice_peak_at_exact_spacing(self):
        a = 5.0
        m = 4
        L = m * a
        xs = (np.arange(m) + 0.5) * a
        gx, gy, gz = np.meshgrid(xs, xs, xs, indexing="ij")
        pts = np.column_stack((gx.ravel(), gy.ravel(), gz.ravel()))  # 64 points
        res = compute_rdf(pts, domain=(L, L, L), r_max=0.5 * L, num_bins=50, periodic=True)

        below = res.r_edges[1:] < a - 1e-9
        assert np.all(res.pair_counts[below] == 0)
        nonzero_bins = np.flatnonzero(res.pair_counts > 0)
        first_peak = int(nonzero_bins[0])
        assert res.r_edges[first_peak] <= a <= res.r_edges[first_peak + 1]
        assert res.pair_counts[first_peak] == 6 * len(pts)
        # Second coordination shell at sqrt(2)*a has 12 * N ordered pairs
        second_peak = int(nonzero_bins[1])
        r2 = math.sqrt(2.0) * a
        assert res.r_edges[second_peak] <= r2 <= res.r_edges[second_peak + 1]
        assert res.pair_counts[second_peak] == 12 * len(pts)

    def test_rdf_on_hexagonal_fiber_rve_and_nonperiodic(self):
        np.random.seed(7)
        rve = FiberRVE()
        rve.initialize_hexagonal_rve(num_fibers=18, vf=0.35, avg_diam=2.0)
        rve.place_initial_fibers()
        rve.solve_fiber_locations(min_spacing_ratio=0.05)
        res = compute_rdf(rve, num_bins=20, periodic=True)
        assert res.dimension == 2
        assert np.sum(res.pair_counts) > 0
        # Non-overlapping fibers => g(r) = 0 for r < diameter = 2.0
        assert np.all(res.pair_counts[res.r_edges[1:] < 1.99] == 0)

        # Non-periodic 2D CSR box with translational edge correction
        rng = np.random.default_rng(9)
        pts = rng.uniform(0.0, 40.0, size=(500, 2))
        res_np = compute_rdf(pts, domain=(40.0, 40.0), r_max=12.0, num_bins=12, periodic=False)
        assert abs(float(np.mean(res_np.g_r[2:])) - 1.0) < 0.08

        # Multi-image periodic RDF with r_max > 0.5 * L (e.g. 0.75 * L)
        pts_mi = rng.uniform(0.0, 40.0, size=(500, 2))
        res_mi = compute_rdf(pts_mi, domain=(40.0, 40.0), r_max=30.0, num_bins=30, periodic=True)
        assert abs(float(np.mean(res_mi.g_r[4:])) - 1.0) < 0.05
        assert np.all(np.abs(res_mi.g_r[15:] - 1.0) < 0.10)


# ===========================================================================
# 2. Ripley's K(r) and L(r) Tests
# ===========================================================================


class TestRipleyKL:
    def test_2d_csr_clustered_and_regular_lattice(self):
        rng = np.random.default_rng(101)
        L = 100.0
        r_vals = np.linspace(2.0, 20.0, 19)

        # CSR: L(r) - r ~ 0
        csr_pts = rng.uniform(0.0, L, size=(600, 2))
        res_csr = compute_ripley_k_l(csr_pts, domain=(L, L), r_values=r_vals, periodic=True)
        assert isinstance(res_csr, RipleyResult)
        assert res_csr.dimension == 2
        assert np.max(np.abs(res_csr.L_minus_r)) < 0.6

        # Clustered (10 tight Gaussian clusters): L(r) - r > 0 strongly
        centers_c = rng.uniform(0.0, L, size=(10, 2))
        cl_pts = np.vstack(
            [np.mod(c + rng.normal(0.0, 1.5, size=(40, 2)), L) for c in centers_c]
        )
        res_cl = compute_ripley_k_l(cl_pts, domain=(L, L), r_values=r_vals, periodic=True)
        assert np.all(res_cl.L_minus_r[:8] > 1.5)

        # Regular square lattice of spacing a = 10: K(r) = 0 and L(r) - r = -r for r < 10
        a = 10.0
        xs = (np.arange(10) + 0.5) * a
        gx, gy = np.meshgrid(xs, xs, indexing="ij")
        lat_pts = np.column_stack((gx.ravel(), gy.ravel()))
        res_lat = compute_ripley_k_l(lat_pts, domain=(L, L), r_values=r_vals, periodic=True)
        sub_a = r_vals < a - 1e-9
        assert np.allclose(res_lat.K[sub_a], 0.0, atol=1e-12)
        assert np.allclose(res_lat.L_minus_r[sub_a], -r_vals[sub_a], atol=1e-12)

    def test_3d_csr_clustered_and_regular_lattice(self):
        rng = np.random.default_rng(202)
        L = 40.0
        r_vals = np.linspace(1.5, 10.0, 18)

        # 3D CSR
        csr_pts = rng.uniform(0.0, L, size=(500, 3))
        res_csr = compute_ripley_k_l(csr_pts, domain=(L, L, L), r_values=r_vals, periodic=True)
        assert res_csr.dimension == 3
        assert np.max(np.abs(res_csr.L_minus_r)) < 0.5

        # 3D Clustered
        c_pts = rng.uniform(0.0, L, size=(8, 3))
        cl_pts = np.vstack(
            [np.mod(c + rng.normal(0.0, 1.0, size=(35, 3)), L) for c in c_pts]
        )
        res_cl = compute_ripley_k_l(cl_pts, domain=(L, L, L), r_values=r_vals, periodic=True)
        assert np.all(res_cl.L_minus_r[:6] > 1.0)

        # 3D Simple cubic lattice of spacing a = 8
        a = 8.0
        xs = (np.arange(5) + 0.5) * a
        gx, gy, gz = np.meshgrid(xs, xs, xs, indexing="ij")
        lat_pts = np.column_stack((gx.ravel(), gy.ravel(), gz.ravel()))
        res_lat = compute_ripley_k_l(lat_pts, domain=(L, L, L), r_values=r_vals, periodic=True)
        sub_a = r_vals < a - 1e-9
        assert np.allclose(res_lat.L_minus_r[sub_a], -r_vals[sub_a], atol=1e-12)


# ===========================================================================
# 3. Exact Surface-to-Surface Nearest-Neighbor Spacing Tests
# ===========================================================================


class TestNearestNeighborSpacing:
    def test_2d_periodic_lattice_and_seam_wrap_exact(self):
        # 2D square lattice: spacing a = 5.0, radius r = 1.2 => exact gap = 2.6
        a, r = 5.0, 1.2
        m = 4
        L = m * a
        xs = (np.arange(m) + 0.5) * a
        gx, gy = np.meshgrid(xs, xs, indexing="ij")
        centers = np.column_stack((gx.ravel(), gy.ravel()))
        radii = np.full(len(centers), r)

        res = compute_nearest_neighbor_spacing((centers, radii), domain=(L, L), periodic=True)
        assert isinstance(res, NearestNeighborSpacingResult)
        expected_gap = a - 2.0 * r
        assert np.allclose(res.spacings, expected_gap, atol=1e-12)
        assert abs(res.mean - expected_gap) < 1e-12
        assert abs(res.median - expected_gap) < 1e-12
        assert abs(res.min - expected_gap) < 1e-12
        assert abs(res.max - expected_gap) < 1e-12
        assert res.std < 1e-12
        assert int(np.sum(res.histogram_counts)) == len(centers)

        # Periodic seam wrap: two disks near opposite x-walls in [0, 10]^2
        # c0 = (0.8, 5.0), r0 = 0.5; c1 = (9.3, 5.0), r1 = 0.4
        # Periodic center distance = 1.5, exact surface gap = 1.5 - 0.9 = 0.6
        c_seam = np.array([[0.8, 5.0], [9.3, 5.0]], dtype=np.float64)
        r_seam = np.array([0.5, 0.4], dtype=np.float64)
        res_seam = compute_nearest_neighbor_spacing((c_seam, r_seam), domain=(10.0, 10.0), periodic=True)
        assert np.allclose(res_seam.spacings, 0.6, atol=1e-12)
        assert list(res_seam.nearest_indices) == [1, 0]

        # Non-periodic: distance is 8.5, gap = 7.6
        res_np = compute_nearest_neighbor_spacing((c_seam, r_seam), domain=(10.0, 10.0), periodic=False)
        assert np.allclose(res_np.spacings, 7.6, atol=1e-12)

    def test_2d_single_fiber_periodic_unit_cell_and_shaped_fibers(self):
        # N=1 periodic unit cell: nearest neighbor is self-image at distance L - 2r
        np.random.seed(1)
        rve = FiberRVE()
        dims = rve.initialize_rectangle_rve(num_fibers=1, vf=0.25, avg_diam=2.0, rve_aspect_ratio=1.0)
        rve.place_initial_fibers()
        rve.solve_fiber_locations(min_spacing_ratio=0.05)
        res_single = compute_nearest_neighbor_spacing(rve, periodic=True)
        expected = dims[0] - 2.0
        assert res_single.spacings.shape == (1,)
        assert abs(res_single.spacings[0] - expected) < 1e-10
        assert res_single.nearest_indices[0] == 0

        # Duck-typed 2D shaped fibers (two axis-aligned rectangles 2x1 separated along x)
        rect_poly = np.array([[-1.0, -0.5], [1.0, -0.5], [1.0, 0.5], [-1.0, 0.5]])
        sec = _MockShapedSection(rect_poly, area=2.0)
        # f0 at (1.5, 5.0), f1 at (8.5, 5.0) in [0, 10]^2 => periodic x-dist = 3.0, half-widths 1+1=2 => exact gap = 1.0
        f0 = _MockShapedFiber2D((1.5, 5.0), 0.0, sec)
        f1 = _MockShapedFiber2D((8.5, 5.0), 0.0, sec)
        rve_shaped = SimpleNamespace(fibers=[f0, f1], boundaries=rve.boundaries)
        res_sh = compute_nearest_neighbor_spacing(rve_shaped, domain=(10.0, 10.0), periodic=True)
        assert np.allclose(res_sh.spacings, 1.0, atol=1e-12)
        assert list(res_sh.nearest_indices) == [1, 0]

    def test_3d_cylinders_and_nurbs_particles_exact(self):
        dom = BoxDomain3D((10.0, 10.0, 10.0), boundary_type=BoundaryType.PERIODIC)
        # Two parallel z-cylinders wrapping across x-boundary: x=0.9 and x=9.2 => periodic dist = 1.7
        # r0=0.4, r1=0.3 => exact surface gap = 1.0
        c0 = DeformableCylinder3D(0, midpoint=(0.9, 5.0, 5.0), direction=(0, 0, 1), length=8.0, radius=0.4)
        c1 = DeformableCylinder3D(1, midpoint=(9.2, 5.0, 5.0), direction=(0, 0, 1), length=8.0, radius=0.3)
        res_cyl = compute_nearest_neighbor_spacing([c0, c1], domain=dom, periodic=True)
        assert np.allclose(res_cyl.spacings, 1.0, atol=1e-12)

        # Two spherical NURBS particles of radius R=1.0 separated across periodic x-wall by 3.0 => exact gap = 1.0
        desc = ParticleShapeDescriptor(
            equivalent_radius=1.0,
            aspect_ratios=(1.0, 1.0, 1.0),
            roughness=0.0,
            angularity=0.0,
            seed=5,
        )
        shape = generate_nerds_nurbs_particle(desc)
        p0 = RigidNURBSParticle3D(0, shape, position=(1.2, 5.0, 5.0))
        p1 = RigidNURBSParticle3D(1, shape, position=(8.2, 5.0, 5.0))
        res_p = compute_nearest_neighbor_spacing([p0, p1], domain=dom, periodic=True)
        lv_ref, _, _ = shape.tessellate(num_u=32, num_v=48)
        exact_nurbs_gap = 3.0 - float(lv_ref[:, 0].max() - lv_ref[:, 0].min())
        assert np.allclose(res_p.spacings, exact_nurbs_gap, atol=1e-2)
        assert list(res_p.nearest_indices) == [1, 0]

        # Duck-typed HybridRVE3D combining cylinder + particle
        c_hyb = DeformableCylinder3D(0, midpoint=(5.0, 5.0, 5.0), direction=(0, 0, 1), length=8.0, radius=0.5)
        p_hyb = RigidNURBSParticle3D(0, shape, position=(7.5, 5.0, 5.0))
        # Center-to-axis dist = 2.5, r_cyl=0.5, particle x_min ~ -0.991 => exact gap ~ 1.009
        expected_hyb_gap = 2.5 - 0.5 + float(lv_ref[:, 0].min())
        hybrid_rve = SimpleNamespace(cylinders=[c_hyb], particles=[p_hyb], voids=[], domain=dom)
        res_h = compute_nearest_neighbor_spacing(hybrid_rve, periodic=True)
        assert res_h.spacings.shape == (2,)
        assert np.allclose(res_h.spacings, expected_hyb_gap, atol=1e-2)


# ===========================================================================
# 4. Voronoi Local Volume Fraction Conservation Tests
# ===========================================================================


class TestVoronoiLocalVF:
    def test_2d_rectangular_periodic_and_single_fiber(self):
        # Multi-fiber packed rectangular periodic RVE
        np.random.seed(11)
        rve = FiberRVE()
        rve.initialize_rectangle_rve(num_fibers=25, vf=0.50, avg_diam=2.0, diam_std_dev=0.1)
        rve.place_initial_fibers()
        rve.solve_fiber_locations(min_spacing_ratio=0.05)
        res = compute_voronoi_local_vf(rve, periodic=True)

        assert isinstance(res, VoronoiLocalVFResult)
        assert res.dimension == 2
        assert res.local_vf.shape == (25,)
        domain_area = rve.rve_dims[0] * rve.rve_dims[1]
        assert abs(float(np.sum(res.cell_measures)) - domain_area) / domain_area < 1e-10
        assert abs(res.weighted_mean_vf - res.global_vf) < 1e-10
        assert abs(res.global_vf - 0.50) < 1e-10
        assert np.all(res.local_vf > 0.0)

        # N = 1 periodic rectangular unit cell
        np.random.seed(2)
        rve1 = FiberRVE()
        rve1.initialize_rectangle_rve(num_fibers=1, vf=0.40, avg_diam=2.0)
        rve1.place_initial_fibers()
        rve1.solve_fiber_locations(min_spacing_ratio=0.05)
        res1 = compute_voronoi_local_vf(rve1, periodic=True)
        area1 = rve1.rve_dims[0] * rve1.rve_dims[1]
        assert abs(res1.cell_measures[0] - area1) / area1 < 1e-12
        assert abs(res1.weighted_mean_vf - res1.global_vf) < 1e-12
        assert abs(res1.local_vf[0] - 0.40) < 1e-12

    def test_2d_hexagonal_periodic_single_and_multifiber(self):
        # N = 1 periodic hexagonal unit cell
        np.random.seed(3)
        rve_h1 = FiberRVE()
        rve_h1.initialize_hexagonal_rve(num_fibers=1, vf=0.45, avg_diam=2.0)
        rve_h1.place_initial_fibers()
        rve_h1.solve_fiber_locations(min_spacing_ratio=0.05)
        res_h1 = compute_voronoi_local_vf(rve_h1, periodic=True)
        s = rve_h1.rve_dims[0]
        hex_area = 1.5 * math.sqrt(3.0) * s * s
        assert res_h1.cell_vertices[0].shape[0] == 6
        assert abs(res_h1.cell_measures[0] - hex_area) / hex_area < 1e-12
        assert abs(res_h1.weighted_mean_vf - res_h1.global_vf) < 1e-12
        assert abs(res_h1.local_vf[0] - 0.45) < 1e-12

        # Multi-fiber periodic hexagonal RVE
        np.random.seed(17)
        rve_hm = FiberRVE()
        rve_hm.initialize_hexagonal_rve(num_fibers=16, vf=0.45, avg_diam=2.0)
        rve_hm.place_initial_fibers()
        rve_hm.solve_fiber_locations(min_spacing_ratio=0.05)
        res_hm = compute_voronoi_local_vf(rve_hm, periodic=True)
        sm = rve_hm.rve_dims[0]
        hex_area_m = 1.5 * math.sqrt(3.0) * sm * sm
        assert abs(float(np.sum(res_hm.cell_measures)) - hex_area_m) / hex_area_m < 1e-10
        assert abs(res_hm.weighted_mean_vf - res_hm.global_vf) < 1e-10

        # Extreme corner-to-opposite-corner placement inside periodic hexagon (exercises 2-ring tiling)
        rve_corner = FiberRVE()
        rve_corner.initialize_hexagonal_rve(num_fibers=2, vf=0.10, avg_diam=1.0)
        sc = rve_corner.rve_dims[0]
        hex_area_c = 1.5 * math.sqrt(3.0) * sc * sc
        corner_pts = np.array([[sc * 0.92, 0.0], [-sc * 0.92, 0.0]], dtype=np.float64)
        res_corner = compute_voronoi_local_vf(
            (corner_pts, np.array([0.5, 0.5])), domain=rve_corner.boundaries, periodic=True
        )
        assert abs(float(np.sum(res_corner.cell_measures)) - hex_area_c) / hex_area_c < 1e-10
        assert abs(res_corner.weighted_mean_vf - res_corner.global_vf) < 1e-10

    def test_2d_finite_clipped_and_shaped_fibers(self):
        # Non-periodic finite rectangle (including small N=2 and multi-fiber N=15)
        rng = np.random.default_rng(31)
        pts = rng.uniform(0.5, 9.5, size=(15, 2))
        radii = rng.uniform(0.2, 0.4, size=15)
        res_fin = compute_voronoi_local_vf((pts, radii), domain=(10.0, 10.0), periodic=False)
        assert abs(float(np.sum(res_fin.cell_measures)) - 100.0) / 100.0 < 1e-10
        assert abs(res_fin.weighted_mean_vf - res_fin.global_vf) < 1e-10

        # Non-periodic finite hexagonal domain with N=3
        np.random.seed(5)
        rve_hex = FiberRVE()
        rve_hex.initialize_hexagonal_rve(
            num_fibers=3, vf=0.25, avg_diam=2.0, boundary_type=BoundaryType.FINITE
        )
        rve_hex.place_initial_fibers()
        rve_hex.solve_fiber_locations(min_spacing_ratio=0.05)
        res_hf = compute_voronoi_local_vf(rve_hex, periodic=False)
        s = rve_hex.rve_dims[0]
        hex_area = 1.5 * math.sqrt(3.0) * s * s
        assert abs(float(np.sum(res_hf.cell_measures)) - hex_area) / hex_area < 1e-10
        assert abs(res_hf.weighted_mean_vf - res_hf.global_vf) < 1e-10

        # Duck-typed ShapedFiberRVE2D
        rect_poly = np.array([[-1.0, -0.5], [1.0, -0.5], [1.0, 0.5], [-1.0, 0.5]])
        sec = _MockShapedSection(rect_poly, area=2.0)
        fibs = [_MockShapedFiber2D((2.5, 5.0), 0.2, sec), _MockShapedFiber2D((7.5, 5.0), 0.7, sec)]
        shaped_rve = SimpleNamespace(fibers=fibs, boundaries=rve_hex.boundaries)
        res_sh = compute_voronoi_local_vf(shaped_rve, domain=(10.0, 10.0), periodic=True)
        assert abs(float(np.sum(res_sh.cell_measures)) - 100.0) / 100.0 < 1e-10
        assert abs(res_sh.global_vf - 0.04) < 1e-12
        assert abs(res_sh.weighted_mean_vf - res_sh.global_vf) < 1e-12

    def test_3d_periodic_finite_mixed_and_single_inclusion(self):
        rng = np.random.default_rng(77)
        dom_per = BoxDomain3D((10.0, 12.0, 8.0), boundary_type=BoundaryType.PERIODIC)
        pts = np.column_stack(
            (rng.uniform(0.0, 10.0, 20), rng.uniform(0.0, 12.0, 20), rng.uniform(0.0, 8.0, 20))
        )
        radii = rng.uniform(0.3, 0.6, size=20)

        # 3D Periodic box
        res_3d = compute_voronoi_local_vf((pts, radii), domain=dom_per, periodic=True)
        assert res_3d.dimension == 3
        assert abs(float(np.sum(res_3d.cell_measures)) - dom_per.volume) / dom_per.volume < 1e-10
        assert abs(res_3d.weighted_mean_vf - res_3d.global_vf) < 1e-10

        # 3D N=1 periodic unit cell
        res_3d_1 = compute_voronoi_local_vf(
            (np.array([[3.0, 4.0, 2.0]]), np.array([1.0])), domain=dom_per, periodic=True
        )
        assert abs(res_3d_1.cell_measures[0] - dom_per.volume) / dom_per.volume < 1e-12
        assert abs(res_3d_1.weighted_mean_vf - res_3d_1.global_vf) < 1e-12

        # 3D Finite clipped box (including one point strictly on a finite wall -> Chebyshev LP path)
        dom_fin = BoxDomain3D((10.0, 10.0, 10.0), boundary_type=BoundaryType.FINITE)
        pts_fin = np.array(
            [
                [0.0, 5.0, 5.0],  # on left finite wall!
                [5.0, 2.0, 3.0],
                [5.0, 8.0, 7.0],
                [8.5, 5.0, 5.0],
            ],
            dtype=np.float64,
        )
        r_fin = np.array([0.5, 0.6, 0.4, 0.7], dtype=np.float64)
        res_fin = compute_voronoi_local_vf((pts_fin, r_fin), domain=dom_fin, periodic=False)
        assert abs(float(np.sum(res_fin.cell_measures)) - 1000.0) / 1000.0 < 1e-10
        assert abs(res_fin.weighted_mean_vf - res_fin.global_vf) < 1e-10

        # 3D Mixed periodic X/Y, finite Z (laminate-style box)
        dom_mix = BoxDomain3D(
            (10.0, 10.0, 6.0),
            boundary_type=(BoundaryType.PERIODIC, BoundaryType.PERIODIC, BoundaryType.FINITE),
        )
        pts_mix = np.column_stack(
            (rng.uniform(0.5, 9.5, 10), rng.uniform(0.5, 9.5, 10), rng.uniform(0.5, 5.5, 10))
        )
        r_mix = np.full(10, 0.5)
        res_mix = compute_voronoi_local_vf((pts_mix, r_mix), domain=dom_mix, periodic=True)
        assert abs(float(np.sum(res_mix.cell_measures)) - dom_mix.volume) / dom_mix.volume < 1e-10
        assert abs(res_mix.weighted_mean_vf - res_mix.global_vf) < 1e-10

        # 3D DeformableCylinderRVE3D and RigidNURBSPackingRVE3D directly
        cyl_rve = DeformableCylinderRVE3D()
        cyl_rve.domain = dom_per
        cyl_rve.cylinders = [
            DeformableCylinder3D(0, (2.5, 3.0, 4.0), (0, 0, 1), length=6.0, radius=0.4),
            DeformableCylinder3D(1, (7.5, 9.0, 4.0), (0, 0, 1), length=6.0, radius=0.5),
        ]
        res_cyl_rve = compute_voronoi_local_vf(cyl_rve, periodic=True)
        assert abs(float(np.sum(res_cyl_rve.cell_measures)) - dom_per.volume) / dom_per.volume < 1e-10
        assert abs(res_cyl_rve.weighted_mean_vf - res_cyl_rve.global_vf) < 1e-10

        nurbs_rve = RigidNURBSPackingRVE3D()
        nurbs_rve.domain = dom_per
        p_shape = generate_nerds_nurbs_particle(
            ParticleShapeDescriptor(equivalent_radius=0.8, roughness=0.1, seed=4)
        )
        nurbs_rve.particles = [
            RigidNURBSParticle3D(0, p_shape, position=(2.0, 3.0, 2.0)),
            RigidNURBSParticle3D(1, p_shape, position=(8.0, 9.0, 6.0)),
        ]
        res_nrve = compute_voronoi_local_vf(nurbs_rve, periodic=True)
        assert abs(float(np.sum(res_nrve.cell_measures)) - dom_per.volume) / dom_per.volume < 1e-10
        assert abs(res_nrve.weighted_mean_vf - res_nrve.global_vf) < 1e-10


# ===========================================================================
# 5. Void Connectivity, Percolation & Pore-Throat Graph Tests
# ===========================================================================


class TestVoidConnectivity:
    def test_empty_and_all_void_masks(self):
        empty = np.zeros((16, 16, 16), dtype=bool)
        res_e = analyze_void_connectivity(empty)
        assert isinstance(res_e, VoidConnectivityResult)
        assert res_e.num_pores == 0
        assert res_e.num_throats == 0
        assert res_e.num_connected_components == 0
        assert res_e.percolates == (False, False, False)
        assert res_e.adjacency == {}

        full = np.ones((12, 12, 12), dtype=bool)
        res_f = analyze_void_connectivity(full, spacing=0.5)
        assert res_f.num_pores == 1
        assert res_f.num_throats == 0
        assert res_f.num_connected_components == 1
        assert res_f.percolates == (True, True, True)
        assert np.isclose(res_f.pore_volumes[0], (12 * 0.5) ** 3, rtol=1e-12)

    def test_disconnected_two_spheres_3d(self):
        shape = (40, 40, 40)
        m1 = _make_sphere_mask_3d(shape, (10.0, 20.0, 20.0), radius=6.0, periodic=True)
        m2 = _make_sphere_mask_3d(shape, (30.0, 20.0, 20.0), radius=6.0, periodic=True)
        mask = m1 | m2

        res = analyze_void_connectivity(mask, spacing=1.0, periodic_axes=(True, True, True))
        assert res.num_connected_components == 2
        assert res.num_pores == 2
        assert res.num_throats == 0
        assert res.edges.shape == (0, 2)
        assert res.percolates == (False, False, False)
        assert set(res.component_labels.tolist()) == {0, 1}
        assert np.isclose(np.sum(res.pore_volumes), float(np.count_nonzero(mask)), rtol=1e-12)
        assert np.isclose(np.sum(res.component_volumes), float(np.count_nonzero(mask)), rtol=1e-12)
        assert np.all(np.abs(res.pore_radii - 6.0) <= 1.0)

    def test_connected_dumbbell_throat_radius_and_topology(self):
        shape = (48, 32, 32)
        # Two spherical pores of radius 8 at x=12 and x=36, connected by a cylindrical throat of radius 3
        s1 = _make_sphere_mask_3d(shape, (12.0, 16.0, 16.0), radius=8.0, periodic=True)
        s2 = _make_sphere_mask_3d(shape, (36.0, 16.0, 16.0), radius=8.0, periodic=True)
        x = np.arange(shape[0])[:, None, None]
        y = np.arange(shape[1])[None, :, None]
        z = np.arange(shape[2])[None, None, :]
        r_throat_true = 3.0
        neck = (x >= 12) & (x <= 36) & (((y - 16.0) ** 2 + (z - 16.0) ** 2) <= r_throat_true ** 2)
        mask = s1 | s2 | neck

        res = analyze_void_connectivity(mask, spacing=1.0, periodic_axes=(True, True, True))
        assert res.num_connected_components == 1
        assert res.num_pores == 2
        assert res.num_throats == 1
        assert res.edges.tolist() == [[0, 1]]
        assert res.adjacency == {0: [1], 1: [0]}
        assert res.percolates == (False, False, False)
        # Throat radius within <= 1.5 voxels of true 3.0
        assert abs(float(res.throat_radii[0]) - r_throat_true) <= 1.5
        assert float(res.throat_areas[0]) > 0.0
        assert np.isclose(np.sum(res.pore_volumes), float(np.count_nonzero(mask)), rtol=1e-12)

    def test_periodic_boundary_straddling_no_double_counting_and_winding_percolation(self):
        shape = (32, 32, 32)
        # Single sphere centered at (0, 0, 0) splits across all 8 periodic corners!
        corner_sphere = _make_sphere_mask_3d(shape, (0.0, 0.0, 0.0), radius=6.0, periodic=True)
        res_corner = analyze_void_connectivity(
            corner_sphere, spacing=1.0, periodic_axes=(True, True, True)
        )
        assert res_corner.num_connected_components == 1
        assert res_corner.num_pores == 1
        assert res_corner.num_throats == 0
        # Winding-number check MUST NOT falsely report percolation even though sphere touches all 6 faces
        assert res_corner.percolates == (False, False, False)

        # Periodic dumbbell whose throat wraps across x = 0 / Nx!
        shape2 = (48, 32, 32)
        s1 = _make_sphere_mask_3d(shape2, (8.0, 16.0, 16.0), radius=7.0, periodic=True)
        s2 = _make_sphere_mask_3d(shape2, (40.0, 16.0, 16.0), radius=7.0, periodic=True)
        x = np.arange(shape2[0])[:, None, None]
        y = np.arange(shape2[1])[None, :, None]
        z = np.arange(shape2[2])[None, None, :]
        neck_wrap = ((x <= 8) | (x >= 40)) & (((y - 16.0) ** 2 + (z - 16.0) ** 2) <= 3.0 ** 2)
        res_wrap = analyze_void_connectivity(
            s1 | s2 | neck_wrap, spacing=1.0, periodic_axes=(True, True, True)
        )
        assert res_wrap.num_connected_components == 1
        assert res_wrap.num_pores == 2
        assert res_wrap.num_throats == 1
        assert abs(float(res_wrap.throat_radii[0]) - 3.0) <= 1.5
        assert res_wrap.percolates == (False, False, False)

    def test_percolating_channel_periodic_and_finite_plus_2d(self):
        shape = (32, 32, 32)
        x = np.arange(shape[0])[:, None, None]
        y = np.arange(shape[1])[None, :, None]
        z = np.arange(shape[2])[None, None, :]
        # Straight cylindrical channel spanning all x in [0, 32)
        tube_x = ((x >= 0) & (((y - 16.0) ** 2 + (z - 16.0) ** 2) <= 4.0 ** 2))

        res_p = analyze_void_connectivity(tube_x, spacing=1.0, periodic_axes=(True, True, True))
        assert res_p.num_connected_components == 1
        assert res_p.percolates == (True, False, False)

        # Non-periodic: still spans x from face 0 to face Nx-1
        res_f = analyze_void_connectivity(tube_x, spacing=1.0, periodic_axes=(False, False, False))
        assert res_f.num_connected_components == 1
        assert res_f.percolates == (True, False, False)

        # Break the channel at x=15..16 => no longer percolates along x!
        broken = tube_x.copy()
        broken[15:17, :, :] = False
        res_b = analyze_void_connectivity(broken, spacing=1.0, periodic_axes=(True, True, True))
        assert res_b.num_connected_components == 1  # still connected across x=0/31 wrap!
        assert res_b.percolates == (False, False, False)

        # 2D binary mask: percolating channel along y + isolated disk
        mask2d = np.zeros((40, 40), dtype=bool)
        mask2d[8:13, :] = True  # vertical channel percolating along axis 1 (y)
        gx, gy = np.meshgrid(np.arange(40), np.arange(40), indexing="ij")
        disk = ((gx - 28.0) ** 2 + (gy - 20.0) ** 2) <= 5.0 ** 2
        mask2d |= disk
        res_2d = analyze_void_connectivity(mask2d, spacing=(0.5, 0.5), periodic_axes=(True, True))
        assert res_2d.num_connected_components == 2
        assert res_2d.percolates == (False, True)

    def test_duck_typed_voxel_grid_and_nurbs_void_sequence(self):
        # Duck-typed VoxelGridResult
        shape = (32, 32, 32)
        v_mask = _make_sphere_mask_3d(shape, (10.0, 16.0, 16.0), radius=5.0) | _make_sphere_mask_3d(
            shape, (24.0, 16.0, 16.0), radius=5.0
        )
        phase_id = np.where(v_mask, 4, 0).astype(np.int32)
        mock_vgrid = SimpleNamespace(
            phase_id=phase_id,
            spacing=np.array([0.5, 0.5, 0.5]),
            origin=np.array([0.0, 0.0, 0.0]),
            periodic_axes=(True, True, True),
            phase_map={0: "Matrix", 4: "Void"},
        )
        res_vg = analyze_void_connectivity(mock_vgrid)
        assert res_vg.num_connected_components == 2
        assert res_vg.num_pores == 2
        assert res_vg.percolates == (False, False, False)
        assert np.all(np.abs(res_vg.pore_radii - 2.5) <= 0.75)

        # Sequence of RigidNURBSVoid3D + BoxDomain3D (auto-rasterized)
        dom = BoxDomain3D((10.0, 10.0, 10.0), boundary_type=BoundaryType.PERIODIC)
        vshape = generate_nurbs_void(VoidShapeDescriptor.spherical_pore(equivalent_radius=1.4, seed=9))
        v0 = RigidNURBSVoid3D(0, vshape, position=(2.5, 5.0, 5.0))
        v1 = RigidNURBSVoid3D(1, vshape, position=(7.5, 5.0, 5.0))
        res_nurbs = analyze_void_connectivity([v0, v1], domain=dom, resolution=(32, 32, 32))
        assert res_nurbs.num_connected_components == 2
        assert res_nurbs.num_pores == 2
        assert res_nurbs.percolates == (False, False, False)

    def test_three_pore_chain_2d_dumbbell_and_diagonal_percolation(self):
        # 1) 3-pore linear chain A --(r=2.5)-- B --(r=4.0)-- C plus 1-voxel isolated speck
        shape = (64, 32, 32)
        s_a = _make_sphere_mask_3d(shape, (10.0, 16.0, 16.0), radius=7.0, periodic=True)
        s_b = _make_sphere_mask_3d(shape, (32.0, 16.0, 16.0), radius=8.0, periodic=True)
        s_c = _make_sphere_mask_3d(shape, (54.0, 16.0, 16.0), radius=7.0, periodic=True)
        x = np.arange(shape[0])[:, None, None]
        y = np.arange(shape[1])[None, :, None]
        z = np.arange(shape[2])[None, None, :]
        r2_yz = (y - 16.0) ** 2 + (z - 16.0) ** 2
        t_ab = (x >= 10) & (x <= 32) & (r2_yz <= 2.5 ** 2)
        t_bc = (x >= 32) & (x <= 54) & (r2_yz <= 4.0 ** 2)
        mask = s_a | s_b | s_c | t_ab | t_bc
        mask[2, 2, 2] = True  # tiny 1-voxel isolated pore below min_pore_radius_voxels

        res = analyze_void_connectivity(mask, spacing=1.0, periodic_axes=(True, True, True))
        assert res.num_connected_components == 2
        assert res.num_pores == 4
        assert res.num_throats == 2
        degrees = sorted(len(nbs) for nbs in res.adjacency.values())
        assert degrees == [0, 1, 1, 2]
        sorted_tr = sorted(float(r) for r in res.throat_radii)
        assert abs(sorted_tr[0] - 2.5) <= 1.5
        assert abs(sorted_tr[1] - 4.0) <= 1.5
        assert res.percolates == (False, False, False)
        assert np.isclose(np.sum(res.pore_volumes), float(np.count_nonzero(mask)), rtol=1e-12)

        # 2) 2D diagonal periodic channel wrapping once in X and once in Y -> percolates=(True, True)
        n2 = 32
        gx, gy = np.meshgrid(np.arange(n2), np.arange(n2), indexing="ij")
        diff_diag = (gx - gy) % n2
        dist_diag = np.minimum(diff_diag, n2 - diff_diag)
        diag_mask = dist_diag <= 2
        res_diag = analyze_void_connectivity(diag_mask, spacing=1.0, periodic_axes=(True, True))
        assert res_diag.num_connected_components == 1
        assert res_diag.percolates == (True, True)

        # 3) 2D dumbbell (two disks of radius 7 connected by throat of half-width 2)
        gx2, gy2 = np.meshgrid(np.arange(48), np.arange(32), indexing="ij")
        d1 = ((gx2 - 12.0) ** 2 + (gy2 - 16.0) ** 2) <= 7.0 ** 2
        d2 = ((gx2 - 36.0) ** 2 + (gy2 - 16.0) ** 2) <= 7.0 ** 2
        neck2 = (gx2 >= 12) & (gx2 <= 36) & (np.abs(gy2 - 16.0) <= 2.0)
        res_db2 = analyze_void_connectivity(d1 | d2 | neck2, spacing=1.0, periodic_axes=(True, True))
        assert res_db2.num_connected_components == 1
        assert res_db2.num_pores == 2
        assert res_db2.num_throats == 1
        assert abs(float(res_db2.throat_radii[0]) - 2.5) <= 1.5
        assert res_db2.percolates == (False, False)


# ===========================================================================
# 6. Advani-Tucker Orientation Tensor Tests
# ===========================================================================


class TestOrientationTensor:
    def test_uniaxial_planar_and_3d_isotropic_analytical(self):
        # 1) Uniaxial along arbitrary unit vector u
        u = np.array([1.0, 2.0, -2.0], dtype=np.float64) / 3.0
        vecs_uni = np.tile(u, (20, 1))
        res_uni = compute_orientation_tensor(vecs_uni, order=4)
        assert isinstance(res_uni, OrientationTensorResult)
        assert np.allclose(res_uni.a2, np.outer(u, u), atol=1e-12)
        assert abs(res_uni.trace_a2 - 1.0) < 1e-12
        assert np.allclose(res_uni.eigenvalues, [1.0, 0.0, 0.0], atol=1e-12)
        assert abs(res_uni.herman_factor - 1.0) < 1e-12
        assert res_uni.a4 is not None
        assert np.allclose(res_uni.a4, np.einsum("i,j,k,l->ijkl", u, u, u, u), atol=1e-12)

        # 2) Planar isotropic in XY plane (M equally spaced angles, M >= 8 gives exact 2nd & 4th order!)
        angles = np.linspace(0.0, math.pi, 16, endpoint=False)
        vecs_pl = np.column_stack((np.cos(angles), np.sin(angles), np.zeros_like(angles)))
        res_pl = compute_orientation_tensor(vecs_pl, order=4)
        expected_a2_pl = np.diag([0.5, 0.5, 0.0])
        assert np.allclose(res_pl.a2, expected_a2_pl, atol=1e-12)
        assert abs(res_pl.trace_a2 - 1.0) < 1e-12
        assert np.allclose(res_pl.eigenvalues, [0.5, 0.5, 0.0], atol=1e-12)
        assert abs(res_pl.herman_factor - 0.25) < 1e-12
        # Reference axis = z gives Herman factor = -0.5 for planar XY fibers
        res_pl_z = compute_orientation_tensor(vecs_pl, order=2, reference_axis=(0.0, 0.0, 1.0))
        assert abs(res_pl_z.herman_factor - (-0.5)) < 1e-12
        assert res_pl_z.a4 is None
        # Exact 4th-order planar isotropic components
        assert abs(res_pl.a4[0, 0, 0, 0] - 0.375) < 1e-12
        assert abs(res_pl.a4[1, 1, 1, 1] - 0.375) < 1e-12
        assert abs(res_pl.a4[0, 0, 1, 1] - 0.125) < 1e-12
        assert np.allclose(np.einsum("ijkk->ij", res_pl.a4), res_pl.a2, atol=1e-12)

        # 3) Exact 3D isotropic (6 icosahedral vertex axes -> exact 2nd AND 4th order isotropic!)
        phi = 0.5 * (1.0 + math.sqrt(5.0))
        ico = np.array(
            [
                [0.0, 1.0, phi],
                [0.0, -1.0, phi],
                [1.0, phi, 0.0],
                [-1.0, phi, 0.0],
                [phi, 0.0, 1.0],
                [-phi, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        res_iso = compute_orientation_tensor(ico, order=4)
        assert np.allclose(res_iso.a2, np.eye(3) / 3.0, atol=1e-12)
        assert abs(res_iso.herman_factor) < 1e-12
        assert np.allclose(res_iso.eigenvalues, [1.0 / 3.0] * 3, atol=1e-12)
        # Exact 4th-order 3D isotropic tensor: (1/15)(d_ij d_kl + d_ik d_jl + d_il d_jk)
        eye = np.eye(3)
        expected_a4_iso = (
            np.einsum("ij,kl->ijkl", eye, eye)
            + np.einsum("ik,jl->ijkl", eye, eye)
            + np.einsum("il,jk->ijkl", eye, eye)
        ) / 15.0
        assert np.allclose(res_iso.a4, expected_a4_iso, atol=1e-12)

    def test_a4_total_symmetry_and_contraction_on_random_weighted_vectors(self):
        rng = np.random.default_rng(55)
        vecs = rng.normal(size=(50, 3))
        weights = rng.uniform(0.5, 3.0, size=50)
        res = compute_orientation_tensor(vecs, weights=weights, order=4)

        assert res.a4 is not None
        assert abs(res.trace_a2 - 1.0) < 1e-12
        assert np.allclose(res.a2, res.a2.T, atol=1e-14)
        assert np.allclose(np.einsum("ijkk->ij", res.a4), res.a2, atol=1e-12)
        # Check total symmetry across all 24 permutations of (0, 1, 2, 3)
        for perm in itertools.permutations((0, 1, 2, 3)):
            assert np.allclose(np.transpose(res.a4, perm), res.a4, atol=1e-14)
        # Eigenvectors orthonormal & right-handed
        assert np.allclose(res.eigenvectors.T @ res.eigenvectors, np.eye(3), atol=1e-12)
        assert abs(float(np.linalg.det(res.eigenvectors)) - 1.0) < 1e-12

    def test_curved_wavy_cylinder_tangent_integral_vs_chord_and_rve_duck_typing(self):
        # Sinusoidal wavy fiber along z: x(s) = A sin(2*pi*s/L), y=0, z=s
        L = 10.0
        A = 0.8
        cyl = DeformableCylinder3D(
            index=0,
            midpoint=(5.0, 5.0, 5.0),
            direction=(0.0, 0.0, 1.0),
            length=L,
            radius=0.3,
            waviness_amplitude_1=A,
            waviness_harmonics=1,
        )

        # Chord mode: r(L) - r(0) is purely along +z
        res_chord = compute_orientation_tensor([cyl], mode="chord")
        assert np.allclose(res_chord.a2, np.diag([0.0, 0.0, 1.0]), atol=1e-12)

        # Tangent-integral mode: compare against high-order analytical integral along e1 & t
        res_tan = compute_orientation_tensor([cyl], mode="tangent_integral", order=4)
        omega = 2.0 * math.pi / L
        s_ref = np.linspace(0.0, L, 4001)
        slope = A * omega * np.cos(omega * s_ref)
        speed = np.sqrt(1.0 + slope * slope)
        L_arc = float(np.trapezoid(speed, s_ref))
        # Local tangent = (t + slope * e1) / speed
        # Therefore <t_z^2> = int (1/speed^2) * speed ds / L_arc = int (1/speed) ds / L_arc
        # and <t_e1^2> = int (slope^2 / speed) ds / L_arc
        tz2_ref = float(np.trapezoid(1.0 / speed, s_ref)) / L_arc
        te1_ref = float(np.trapezoid((slope * slope) / speed, s_ref)) / L_arc
        e1 = cyl.beam.e1
        t = cyl.beam.t
        a2_ref = tz2_ref * np.outer(t, t) + te1_ref * np.outer(e1, e1)
        assert np.allclose(res_tan.a2, a2_ref, atol=1e-7)
        assert res_tan.a2[2, 2] < 1.0 - 0.05  # strictly less than straight chord 1.0
        assert np.allclose(np.einsum("ijkk->ij", res_tan.a4), res_tan.a2, atol=1e-12)

        # Duck-typed [0/90] LaminateRVE3D
        f_0 = SimpleNamespace(direction=np.array([1.0, 0.0, 0.0]), radius=0.5, length=10.0)
        f_90 = SimpleNamespace(direction=np.array([0.0, 1.0, 0.0]), radius=0.5, length=10.0)
        mock_lam = SimpleNamespace(fibers=[f_0, f_90], plies=[0.0, 90.0])
        res_lam = compute_orientation_tensor(mock_lam, order=2)
        assert np.allclose(res_lam.a2, np.diag([0.5, 0.5, 0.0]), atol=1e-12)

        # DeformableCylinderRVE3D directly
        cyl_rve = DeformableCylinderRVE3D()
        cyl_rve.cylinders = [
            DeformableCylinder3D(0, (2.0, 2.0, 5.0), (1.0, 0.0, 0.0), length=4.0, radius=0.3),
            DeformableCylinder3D(1, (2.0, 6.0, 5.0), (0.0, 1.0, 0.0), length=4.0, radius=0.3),
            DeformableCylinder3D(2, (6.0, 2.0, 5.0), (0.0, 0.0, 1.0), length=4.0, radius=0.3),
        ]
        res_rve = compute_orientation_tensor(cyl_rve, order=2)
        assert np.allclose(res_rve.a2, np.eye(3) / 3.0, atol=1e-12)


# ===========================================================================
# 7. Validation & Error Handling Tests
# ===========================================================================


class TestValidationErrors:
    def test_invalid_inputs_raise_value_error(self):
        with pytest.raises(ValueError):
            compute_rdf(np.array([[0.0, 0.0]]), domain=(10.0, 10.0))
        with pytest.raises(ValueError):
            compute_rdf(np.array([[0.0, 0.0], [1.0, 1.0]]), domain=(10.0, 10.0), num_bins=0)
        with pytest.raises(ValueError):
            compute_ripley_k_l(np.array([[0.0, 0.0]]), domain=(10.0, 10.0))
        with pytest.raises(ValueError):
            compute_voronoi_local_vf(
                (np.array([[1.0, 1.0], [1.0, 1.0]]), np.array([0.2, 0.2])), domain=(10.0, 10.0)
            )
        with pytest.raises(ValueError):
            compute_orientation_tensor(np.array([[1.0, 0.0, 0.0]]), order=3)
        with pytest.raises(ValueError):
            compute_orientation_tensor(np.array([[0.0, 0.0, 0.0]]))
        with pytest.raises(ValueError):
            analyze_void_connectivity(np.zeros((4,), dtype=bool))


# ===========================================================================
# 8. Real Cross-Module Integration Regressions (LaminateRVE3D, SweptShapedFiber3D, Diagonal Seam)
# ===========================================================================


class TestRealRVEIntegrationRegressions:
    def test_real_laminate_rve_3d_all_metrics(self):
        # Cross-ply [0/90] laminate (periodic XY, finite Z)
        lam_cp = LaminateRVE3D().initialize_laminate(
            [0.0, 90.0],
            ply_thickness=4.0,
            fiber_vf=0.35,
            fiber_radius=0.6,
            interply_thickness=0.4,
            periodic_z=False,
            seed=42,
        )
        n_fibs = len(lam_cp.fibers)
        assert n_fibs >= 4

        # RDF & Ripley K/L
        rdf = compute_rdf(lam_cp, num_bins=15, periodic=True)
        assert rdf.dimension == 3
        assert np.isclose(rdf.number_density, n_fibs / lam_cp.domain.volume, rtol=1e-12)

        rip = compute_ripley_k_l(lam_cp, num_r=15, periodic=True)
        assert rip.dimension == 3
        assert rip.K.shape == (15,)

        # Exact surface-to-surface NN spacing (periodic & finite)
        nn_per = compute_nearest_neighbor_spacing(lam_cp, periodic=True)
        assert nn_per.spacings.shape == (n_fibs,)
        assert np.all(np.isfinite(nn_per.spacings))
        assert nn_per.min > 0.0  # packed non-overlapping laminate fibers

        nn_fin = compute_nearest_neighbor_spacing(lam_cp, periodic=False)
        assert nn_fin.spacings.shape == (n_fibs,)
        assert nn_fin.min >= nn_per.min - 1e-10

        # Voronoi local VF exact conservation on real LaminateRVE3D
        vor = compute_voronoi_local_vf(lam_cp, periodic=True)
        assert vor.dimension == 3
        assert vor.local_vf.shape == (n_fibs,)
        assert abs(float(np.sum(vor.cell_measures)) - lam_cp.domain.volume) / lam_cp.domain.volume < 1e-10
        assert abs(vor.weighted_mean_vf - vor.global_vf) < 1e-10
        expected_global_vf = sum(f.volume for f in lam_cp.fibers) / lam_cp.domain.volume
        assert abs(vor.global_vf - expected_global_vf) < 1e-12

        # Orientation tensor on real [0/90] laminate
        ot = compute_orientation_tensor(lam_cp, order=4)
        assert np.allclose(ot.a2, np.diag([0.5, 0.5, 0.0]), atol=1e-12)
        assert np.allclose(np.einsum("ijkk->ij", ot.a4), ot.a2, atol=1e-12)

        # Angle-ply [+45/-45] with full 3D periodicity (periodic_z=True)
        lam_ap = LaminateRVE3D().initialize_laminate(
            [45.0, -45.0],
            ply_thickness=4.0,
            fiber_vf=0.30,
            fiber_radius=0.6,
            interply_thickness=0.4,
            periodic_z=True,
            seed=99,
        )
        vor_ap = compute_voronoi_local_vf(lam_ap, periodic=True)
        assert abs(float(np.sum(vor_ap.cell_measures)) - lam_ap.domain.volume) / lam_ap.domain.volume < 1e-10
        assert abs(vor_ap.weighted_mean_vf - vor_ap.global_vf) < 1e-10
        nn_ap = compute_nearest_neighbor_spacing(lam_ap, periodic=True)
        assert nn_ap.min > 0.0
        # Also verify passing Sequence[LaminateFiber3D] directly with domain
        nn_seq = compute_nearest_neighbor_spacing(lam_ap.fibers, domain=lam_ap.domain, periodic=True)
        assert np.allclose(nn_seq.spacings, nn_ap.spacings, atol=1e-12)

    def test_real_swept_shaped_fiber_3d_all_metrics(self):
        dom = BoxDomain3D((10.0, 10.0, 10.0), boundary_type=BoundaryType.PERIODIC)
        rect_sec = CrossSection2D.rectangular(2.0, 1.0)  # half-widths: 1.0 along u, 0.5 along v

        # Two parallel z-fibers separated along x across periodic seam by 3.0 (x=1.5 and x=8.5)
        # With initial_roll=0.0, major axis (half-width 1.0) aligns with x => exact gap = 3.0 - 2.0 = 1.0
        sf0 = SweptShapedFiber3D(
            0, midpoint=(1.5, 5.0, 5.0), direction=(0, 0, 1), length=8.0, section=rect_sec, initial_roll=0.0
        )
        sf1 = SweptShapedFiber3D(
            1, midpoint=(8.5, 5.0, 5.0), direction=(0, 0, 1), length=8.0, section=rect_sec, initial_roll=0.0
        )
        res_roll0 = compute_nearest_neighbor_spacing([sf0, sf1], domain=dom, periodic=True)
        assert np.allclose(res_roll0.spacings, 1.0, atol=1e-10)
        assert list(res_roll0.nearest_indices) == [1, 0]

        # Rotate both by 90 deg (initial_roll = pi/2): half-width along x becomes 0.5 => exact gap = 3.0 - 1.0 = 2.0
        sf0_r = SweptShapedFiber3D(
            0, midpoint=(1.5, 5.0, 5.0), direction=(0, 0, 1), length=8.0, section=rect_sec, initial_roll=0.5 * math.pi
        )
        sf1_r = SweptShapedFiber3D(
            1, midpoint=(8.5, 5.0, 5.0), direction=(0, 0, 1), length=8.0, section=rect_sec, initial_roll=0.5 * math.pi
        )
        res_roll90 = compute_nearest_neighbor_spacing([sf0_r, sf1_r], domain=dom, periodic=True)
        assert np.allclose(res_roll90.spacings, 2.0, atol=1e-10)

        # Twisted elliptical SweptShapedFiber3D inside duck-typed container (.swept_fibers)
        ell_sec = CrossSection2D.elliptical(1.0, 0.5)
        sf_tw0 = SweptShapedFiber3D(
            0, midpoint=(2.5, 5.0, 5.0), direction=(0, 0, 1), length=8.0, section=ell_sec, total_twist=0.5 * math.pi
        )
        sf_tw1 = SweptShapedFiber3D(
            1, midpoint=(6.5, 5.0, 5.0), direction=(0, 0, 1), length=8.0, section=ell_sec, total_twist=0.5 * math.pi
        )
        swept_rve = SimpleNamespace(swept_fibers=[sf_tw0, sf_tw1], domain=dom)

        rdf_sf = compute_rdf(swept_rve, num_bins=10, periodic=True)
        assert rdf_sf.dimension == 3
        rip_sf = compute_ripley_k_l(swept_rve, num_r=10, periodic=True)
        assert rip_sf.dimension == 3
        nn_sf = compute_nearest_neighbor_spacing(swept_rve, periodic=True)
        # Both fibers twist identically from 0 to pi/2 along z, separated by 4.0 along x:
        # at s=0 both major semi-axes (1.0) point along x => min surface gap = 4.0 - 2.0 = 2.0
        assert np.allclose(nn_sf.spacings, 2.0, atol=1e-2)

        # Voronoi local VF exact conservation on SweptShapedFiber3D sequence & container
        vor_sf = compute_voronoi_local_vf(swept_rve, periodic=True)
        assert abs(float(np.sum(vor_sf.cell_measures)) - dom.volume) / dom.volume < 1e-10
        assert abs(vor_sf.weighted_mean_vf - vor_sf.global_vf) < 1e-10
        expected_vf_sf = 2.0 * ell_sec.area * 8.0 / dom.volume
        assert abs(vor_sf.global_vf - expected_vf_sf) < 1e-12

        # Orientation tensor on Sequence[SweptShapedFiber3D]
        ot_sf = compute_orientation_tensor([sf_tw0, sf_tw1], order=2)
        assert np.allclose(ot_sf.a2, np.diag([0.0, 0.0, 1.0]), atol=1e-12)

    def test_periodic_diagonal_plateau_26_connectivity_merge(self):
        # 2D 1-voxel-wide diagonal channel crossing periodic corner (0,0) <-> (N-1,N-1)
        # where the constant-EDT centerline plateau touches only diagonally across the seam.
        n = 24
        gx, gy = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        diff = (gx - gy) % n
        dist = np.minimum(diff, n - diff)
        # Make width 3 pixels (dist <= 1): exact 1-voxel-wide diagonal peak ridge at gx == gy
        # where (0, 0) wraps ONLY diagonally to (n-1, n-1) (no face-adjacent peak wrap!).
        diag_band = dist <= 1
        res = analyze_void_connectivity(diag_band, spacing=1.0, periodic_axes=(True, True), min_pore_radius_voxels=1.0)
        assert res.num_connected_components == 1
        assert res.num_pores == 1
        assert res.num_throats == 0
        assert res.percolates == (True, True)
