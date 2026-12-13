"""Tests for periodic 2D/3D voxel/FFT rasterization and lossless export (.vti, .npy, HDF5)."""

from __future__ import annotations

import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from fiber_matrix.analysis import analyze_void_connectivity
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
from fiber_matrix.generation.cylinder_packing_3d import DeformableCylinderRVE3D
from fiber_matrix.generation.hybrid_rve_3d import HybridRVE3D
from fiber_matrix.generation.laminate_3d import LaminateRVE3D
from fiber_matrix.generation.nurbs_packing_3d import RigidNURBSPackingRVE3D
from fiber_matrix.generation.shaped_packing_2d import ShapedFiberRVE2D
from fiber_matrix.generation.void_insertion_3d import VoidPackingRVE3D
from fiber_matrix.models.beam import BeamEndCondition
from fiber_matrix.models.boundary import BoundaryType
from fiber_matrix.models.boundary_3d import BoxDomain3D
from fiber_matrix.models.coating import CoatingSpec, offset_closed_nurbs_shape
from fiber_matrix.models.cross_section import CrossSection2D
from fiber_matrix.models.cylinder_3d import DeformableCylinder3D
from fiber_matrix.models.laminate import InterlaminarVoidSpec
from fiber_matrix.models.nurbs_generator import (
    ParticleShapeDescriptor,
    generate_nerds_nurbs_particle,
)
from fiber_matrix.models.rigid_particle_3d import RigidNURBSParticle3D
from fiber_matrix.rve import FiberRVE


def _assert_partition_of_unity(grid: VoxelGridResult, tol: float = 1e-12) -> None:
    total = np.zeros(grid.shape, dtype=np.float64)
    for arr in grid.phase_fractions.values():
        assert arr.shape == grid.shape
        assert float(np.min(arr)) >= -tol
        assert float(np.max(arr)) <= 1.0 + tol
        total += arr
    max_err = float(np.max(np.abs(total - 1.0)))
    assert max_err <= tol, f"Partition of unity error {max_err:.3e} exceeds {tol}"


def _assert_voxel_grids_equal(
    g1: VoxelGridResult, g2: VoxelGridResult, *, atol: float = 0.0
) -> None:
    assert g1.shape == g2.shape
    assert g1.periodic_axes == g2.periodic_axes
    assert g1.phase_map == g2.phase_map
    assert np.allclose(g1.origin, g2.origin, atol=atol, rtol=0.0)
    assert np.allclose(g1.spacing, g2.spacing, atol=atol, rtol=0.0)
    assert np.array_equal(g1.phase_id, g2.phase_id)
    assert set(g1.phase_fractions.keys()) == set(g2.phase_fractions.keys())
    for k in g1.phase_fractions:
        assert np.allclose(g1.phase_fractions[k], g2.phase_fractions[k], atol=atol, rtol=0.0)
    assert np.allclose(g1.tangent_vectors, g2.tangent_vectors, atol=atol, rtol=0.0)


def test_2d_coated_and_porous_fiber_rve_voxels_and_all_exporters(tmp_path: Path):
    """2D FiberRVE with coating and 2D pores converges <= 1.5% and round-trips .npy/.h5/.vti."""
    np.random.seed(123)
    rve = FiberRVE()
    coating = CoatingSpec.uniform(thickness=0.18, radial_elements=2)
    rve.initialize_rectangle_rve(
        num_fibers=5,
        vf=0.30,
        avg_diam=2.0,
        boundary_type=BoundaryType.PERIODIC,
        coating=coating,
    )
    rve.place_initial_fibers()
    rve.solve_fiber_locations(min_spacing_ratio=0.05, iterations_max=400)
    pore_res = rve.insert_pores_2d(
        num_pores=2, void_vf=0.04, avoid_fibers=True, seed=11
    )

    grid = rasterize_rve_voxels(rve, (64, 64, 1), subsampling=4, thickness=1.0)
    _assert_partition_of_unity(grid)

    # Composite boundary voxels must exist (0 < vf_fiber < 1)
    vf_f = grid.phase_fractions["fiber"]
    assert np.any((vf_f > 0.0) & (vf_f < 1.0))

    # Analytical area fractions
    w, h = rve.rve_dims
    rve_area = w * h
    exact_fiber_vf = sum(math.pi * f.radius**2 for f in rve.fibers) / rve_area
    exact_coat_vf = (
        sum(
            math.pi * ((f.radius + coating.total_thickness) ** 2 - f.radius**2)
            for f in rve.fibers
        )
        / rve_area
    )
    exact_void_vf = sum(p.area for p in rve.pores_2d) / rve_area

    gvf = grid.global_phase_fractions
    assert abs(gvf["fiber"] - exact_fiber_vf) <= 0.015
    assert abs(gvf["interphase"] - exact_coat_vf) <= 0.015
    assert abs(gvf["void"] - exact_void_vf) <= 0.015
    assert abs(sum(gvf.values()) - 1.0) <= 1e-12

    # Fiber tangent vectors are unit +z on fiber voxels, zero on non-fiber voxels
    has_fib = vf_f > 0.0
    assert np.allclose(grid.tangent_vectors[has_fib], [0.0, 0.0, 1.0], atol=1e-12)
    assert np.allclose(grid.tangent_vectors[~has_fib], 0.0, atol=1e-12)

    # 1. .npy + companion _metadata.npz exact round-trip
    npy_path = save_voxel_npy(grid, tmp_path / "rve2d.npy")
    raw_phase = np.load(npy_path)
    assert raw_phase.dtype == np.int32
    assert np.array_equal(raw_phase, grid.phase_id)
    assert npy_path.with_name("rve2d_metadata.npz").is_file()
    grid_npy = load_voxel_npy(npy_path)
    _assert_voxel_grids_equal(grid, grid_npy, atol=0.0)

    # 2. HDF5 exact round-trip + valid HDF5 signature
    h5_path = save_voxel_hdf5(grid, tmp_path / "rve2d.h5")
    assert h5_path.read_bytes()[:8] == b"\x89HDF\r\n\x1a\n"
    grid_h5 = load_voxel_hdf5(h5_path)
    _assert_voxel_grids_equal(grid, grid_h5, atol=0.0)

    # 3. .vti binary exact round-trip
    vti_bin_path = save_voxel_vti(grid, tmp_path / "rve2d_bin.vti", encoding="binary")
    root_xml = ET.parse(vti_bin_path).getroot()
    assert root_xml.tag == "VTKFile"
    assert root_xml.attrib["type"] == "ImageData"
    grid_vti_bin = load_voxel_vti(vti_bin_path)
    _assert_voxel_grids_equal(grid, grid_vti_bin, atol=0.0)

    # 4. .vti ascii round-trip
    vti_asc_path = save_voxel_vti(grid, tmp_path / "rve2d_asc.vti", encoding="ascii")
    grid_vti_asc = load_voxel_vti(vti_asc_path)
    _assert_voxel_grids_equal(grid, grid_vti_asc, atol=1e-13)


@pytest.mark.parametrize(
    "family,section",
    [
        ("elliptical", CrossSection2D.elliptical(a=1.3, b=0.7)),
        ("kidney", CrossSection2D.kidney(scale=1.0, indentation=0.35, elongation=1.35)),
        ("trilobal", CrossSection2D.trilobal(base_radius=1.0, lobe_amplitude=0.24)),
        ("rectangular", CrossSection2D.rectangular(width=1.8, height=1.0, corner_radius=0.15)),
        ("hollow_tubular", CrossSection2D.hollow_tubular(outer_radius=1.1, inner_radius=0.55)),
    ],
)
def test_shaped_fiber_2d_all_five_families_voxel_accuracy(family: str, section: CrossSection2D):
    """All 5 non-circular 2D shaped fiber families converge within <= 1.5% of analytical area fraction."""
    rve = ShapedFiberRVE2D()
    rve.initialize_rectangle_rve(
        num_fibers=4,
        section=section,
        vf=0.32,
        boundary_type=BoundaryType.PERIODIC,
        seed=21,
    )
    res = rve.solve(max_iterations=800, seed=21)
    assert res.passed

    grid = rasterize_rve_voxels(rve, (64, 64, 1), subsampling=4)
    _assert_partition_of_unity(grid)

    gvf = grid.global_phase_fractions
    assert abs(gvf["fiber"] - rve.area_fraction) <= 0.015, (
        f"{family}: got {gvf['fiber']:.4f} vs exact {rve.area_fraction:.4f}"
    )
    if section.is_hollow:
        w, h = rve.rve_dims
        exact_lumen_vf = sum(f.section.inner_area for f in rve.fibers) / (w * h)
        assert abs(gvf["void"] - exact_lumen_vf) <= 0.015


def test_periodic_boundary_slice_consistency_and_nematic_tangent_alignment():
    """Verify exact periodic boundary wrapping and nematic sign-aligned tangent averaging."""
    # A. Periodic boundary slice consistency: single cylinder centered right on x=0, y=0 corner!
    domain = BoxDomain3D(
        dims=(6.0, 6.0, 6.0),
        boundary_type=BoundaryType.PERIODIC,
        origin=(0.0, 0.0, 0.0),
    )
    cyl_corner = DeformableCylinder3D(
        index=0,
        midpoint=(0.0, 0.0, 3.0),
        direction=(0.0, 0.0, 1.0),
        length=6.0,
        radius=1.1,
        end_condition=BeamEndCondition.PERIODIC,
        continuous=True,
    )
    rve = DeformableCylinderRVE3D()
    rve.domain = domain
    rve.cylinders = [cyl_corner]
    coating = CoatingSpec.uniform(thickness=0.25)
    rve.set_coating(coating)

    grid = rasterize_rve_voxels(rve, (32, 32, 16), subsampling=4)
    _assert_partition_of_unity(grid)

    # Because cylinder is symmetric about x=0 and y=0 with cell-centered periodic grid:
    # slice x=0 and x=-1 must match identically, y=0 and y=-1 must match identically, z=0 and z=-1 identically!
    assert np.allclose(
        grid.phase_fractions["fiber"][0, :, :],
        grid.phase_fractions["fiber"][-1, :, :],
        atol=1e-12,
    )
    assert np.allclose(
        grid.phase_fractions["fiber"][:, 0, :],
        grid.phase_fractions["fiber"][:, -1, :],
        atol=1e-12,
    )
    assert np.allclose(
        grid.phase_fractions["fiber"][:, :, 0],
        grid.phase_fractions["fiber"][:, :, -1],
        atol=1e-12,
    )
    assert np.allclose(
        grid.phase_fractions["interphase"][0, :, :],
        grid.phase_fractions["interphase"][-1, :, :],
        atol=1e-12,
    )

    exact_f_vf = (math.pi * 1.1**2 * 6.0) / domain.volume
    exact_c_vf = (math.pi * (1.35**2 - 1.1**2) * 6.0) / domain.volume
    assert abs(grid.global_phase_fractions["fiber"] - exact_f_vf) <= 0.015
    assert abs(grid.global_phase_fractions["interphase"] - exact_c_vf) <= 0.015

    # B. Nematic tangent sign alignment: two closely spaced antiparallel chopped fibers
    # sharing a coarse boundary voxel MUST NOT cancel to zero!
    cyl_pos = DeformableCylinder3D(
        index=0,
        midpoint=(2.75, 3.0, 3.0),
        direction=(0.0, 0.0, 1.0),
        length=4.0,
        radius=0.22,
        continuous=False,
    )
    cyl_neg = DeformableCylinder3D(
        index=1,
        midpoint=(3.25, 3.0, 3.0),
        direction=(0.0, 0.0, -1.0),
        length=4.0,
        radius=0.22,
        continuous=False,
    )
    rve_anti = DeformableCylinderRVE3D()
    rve_anti.domain = domain
    rve_anti.cylinders = [cyl_pos, cyl_neg]
    # Coarse resolution (6, 6, 6) puts BOTH antiparallel fibers inside voxel (2..3, 2..3, 2..3)
    # Use resolution (3, 3, 3) so voxel (1, 1, 1) spans [2, 4]^3 containing BOTH fibers equally!
    g_anti = rasterize_rve_voxels(rve_anti, (3, 3, 3), subsampling=6)
    _assert_partition_of_unity(g_anti)
    t_center = g_anti.tangent_vectors[1, 1, 1]
    assert g_anti.phase_fractions["fiber"][1, 1, 1] > 0.0
    assert abs(float(np.linalg.norm(t_center)) - 1.0) <= 1e-12
    assert abs(float(t_center[2])) >= 1.0 - 1e-12


def test_nurbs_particle_with_coating_and_void_rve_voxels():
    """3D NURBS particle+coating RVE and VoidPackingRVE3D converge <= 1.5% and interop with pores.py."""
    # A. NURBS particle with normal-offset coating
    desc = ParticleShapeDescriptor(
        equivalent_radius=1.2,
        aspect_ratios=(1.3, 1.0, 0.8),
        roughness=0.10,
        angularity=0.20,
        seed=5,
    )
    shape = generate_nerds_nurbs_particle(desc)
    coating = CoatingSpec.uniform(thickness=0.22)
    outer_shape = offset_closed_nurbs_shape(shape, coating.total_thickness)

    domain = BoxDomain3D(dims=(6.0, 6.0, 6.0), boundary_type=BoundaryType.PERIODIC)
    p = RigidNURBSParticle3D(index=0, shape=shape, position=(3.0, 3.0, 3.0))
    rve_p = RigidNURBSPackingRVE3D()
    rve_p.domain = domain
    rve_p.particles = [p]
    rve_p.set_coating(coating)

    grid_p = rasterize_rve_voxels(rve_p, (28, 28, 28), subsampling=3)
    _assert_partition_of_unity(grid_p)

    exact_p_vf = shape.compute_shape_metrics().volume / domain.volume
    exact_c_vf = (
        outer_shape.compute_shape_metrics().volume - shape.compute_shape_metrics().volume
    ) / domain.volume
    assert abs(grid_p.global_phase_fractions["particle"] - exact_p_vf) <= 0.015
    assert abs(grid_p.global_phase_fractions["interphase"] - exact_c_vf) <= 0.015

    # B. VoidPackingRVE3D + duck-typed analysis.analyze_void_connectivity interop
    vrve = VoidPackingRVE3D()
    vrve.initialize_box_rve(
        num_voids=3,
        void_vf=0.10,
        equivalent_radius=0.85,
        boundary_type=BoundaryType.PERIODIC,
        seed=17,
    )
    vres = vrve.solve(iterations_max=200)
    grid_v = rasterize_rve_voxels(vrve, (28, 28, 28), subsampling=3)
    _assert_partition_of_unity(grid_v)
    assert abs(grid_v.global_phase_fractions["void"] - vres.estimated_void_vf) <= 0.015

    conn = analyze_void_connectivity(grid_v)
    assert conn.num_connected_components >= 1
    assert conn.num_pores >= 1


def test_hybrid_3d_rve_and_laminate_3d_voxels(tmp_path: Path):
    """HybridRVE3D (fibers+particles+voids) and LaminateRVE3D (+45/-45 + finite void) rasterize accurately."""
    # A. Hybrid 3D RVE
    hybrid = HybridRVE3D()
    hybrid.initialize_box_rve(box_dims=(8.0, 8.0, 8.0), boundary_type=BoundaryType.PERIODIC)
    hybrid.add_fibers(
        num_fibers=2,
        avg_diam=1.4,
        continuous=True,
        initial_midpoints=[(2.0, 2.0, 4.0), (6.0, 6.0, 4.0)],
        seed=3,
    )
    hybrid.add_particles(
        num_particles=2,
        equivalent_radius=0.95,
        roughness=0.10,
        angularity=0.15,
        initial_positions=[(2.0, 6.0, 4.0), (6.0, 2.0, 4.0)],
        seed=4,
    )
    hybrid.insert_voids(
        num_voids=1,
        void_vf=0.04,
        avoid_inclusions=True,
        seed=5,
    )
    hybrid.solve(iterations_max=150)

    grid_h = rasterize_rve_voxels(hybrid, (28, 28, 28), subsampling=3)
    _assert_partition_of_unity(grid_h)
    gvf_h = grid_h.global_phase_fractions
    assert set(gvf_h.keys()) == {"matrix", "fiber", "particle", "void"}

    vol_dom = hybrid.domain.volume
    exact_fib = sum(math.pi * c.radius**2 * c.arc_length() for c in hybrid.cylinders) / vol_dom
    exact_part = sum(p.shape.compute_shape_metrics().volume for p in hybrid.particles) / vol_dom
    exact_void = sum(v.shape.compute_shape_metrics().volume for v in hybrid.voids) / vol_dom
    # Since void avoided inclusions, all 3 should match closely
    assert abs(gvf_h["fiber"] - exact_fib) <= 0.015
    assert abs(gvf_h["particle"] - exact_part) <= 0.015
    assert abs(gvf_h["void"] - exact_void) <= 0.015

    # Round-trip 3D hybrid grid through .vti binary and .h5
    p_vti = save_voxel_vti(grid_h, tmp_path / "hybrid.vti", encoding="binary")
    _assert_voxel_grids_equal(grid_h, load_voxel_vti(p_vti), atol=0.0)
    p_h5 = save_voxel_hdf5(grid_h, tmp_path / "hybrid.h5")
    _assert_voxel_grids_equal(grid_h, load_voxel_hdf5(p_h5), atol=0.0)

    # B. [+45/-45] LaminateRVE3D with finite-thickness interlaminar void
    void_spec = InterlaminarVoidSpec(
        interface_index=0,
        mode="finite_thickness_void",
        shape="ellipse",
        center_xy=(4.0, 4.0),
        size_xy=(3.0, 2.0),
        thickness=0.6,
        angle_deg=15.0,
    )
    lam = LaminateRVE3D.initialize_laminate(
        layup=[45.0, -45.0],
        ply_thickness=3.2,
        in_plane_dims=(8.0, 8.0),
        fiber_vf=0.28,
        fiber_radius=0.65,
        interply_thickness=0.8,
        periodic_z=False,
        interlaminar_voids=[void_spec],
        seed=9,
    )
    grid_l = rasterize_rve_voxels(lam, (32, 32, 24), subsampling=3)
    _assert_partition_of_unity(grid_l)

    exact_lam_void = void_spec.analytical_volume() / lam.domain.volume
    assert abs(grid_l.global_phase_fractions["fiber"] - lam.overall_fiber_vf) <= 0.015
    assert abs(grid_l.global_phase_fractions["void"] - exact_lam_void) <= 0.015

    # Verify +45/-45 fiber tangent directions in lower vs upper ply
    z_mid_idx = grid_l.shape[2] // 2
    t_lower = grid_l.tangent_vectors[:, :, :z_mid_idx, :]
    m_lower = grid_l.phase_id[:, :, :z_mid_idx] == PHASE_FIBER
    d_p45 = np.array([math.sqrt(0.5), math.sqrt(0.5), 0.0])
    assert np.allclose(np.abs(t_lower[m_lower] @ d_p45), 1.0, atol=1e-10)

    t_upper = grid_l.tangent_vectors[:, :, z_mid_idx:, :]
    m_upper = grid_l.phase_id[:, :, z_mid_idx:] == PHASE_FIBER
    d_m45 = np.array([math.sqrt(0.5), -math.sqrt(0.5), 0.0])
    assert np.allclose(np.abs(t_upper[m_upper] @ d_m45), 1.0, atol=1e-10)


def test_multilayer_coating_voxel_export_roundtrip(tmp_path: Path):
    """Multi-layer CoatingSpec produces distinct interphase_1/interphase_2 phases with exact VF."""
    np.random.seed(99)
    rve = FiberRVE()
    coating = CoatingSpec.multilayer([0.12, 0.16], radial_elements=2)
    rve.initialize_rectangle_rve(
        num_fibers=2, vf=0.22, avg_diam=2.0, boundary_type=BoundaryType.PERIODIC, coating=coating
    )
    rve.place_initial_fibers()
    rve.solve_fiber_locations(min_spacing_ratio=0.05, iterations_max=300)

    grid = rasterize_rve_voxels(rve, (64, 64, 1), subsampling=4)
    _assert_partition_of_unity(grid)
    assert set(grid.phase_fractions.keys()) == {"matrix", "fiber", "interphase_1", "interphase_2"}

    w, h = rve.rve_dims
    rve_area = w * h
    t1, t2 = coating.cumulative_thicknesses
    exact_c1 = sum(math.pi * ((f.radius + t1) ** 2 - f.radius**2) for f in rve.fibers) / rve_area
    exact_c2 = (
        sum(math.pi * ((f.radius + t2) ** 2 - (f.radius + t1) ** 2) for f in rve.fibers)
        / rve_area
    )
    gvf = grid.global_phase_fractions
    assert abs(gvf["interphase_1"] - exact_c1) <= 0.015
    assert abs(gvf["interphase_2"] - exact_c2) <= 0.015

    # Round-trip custom multi-layer phase_map through all 3 formats
    _assert_voxel_grids_equal(grid, load_voxel_npy(save_voxel_npy(grid, tmp_path / "ml.npy")))
    _assert_voxel_grids_equal(grid, load_voxel_hdf5(save_voxel_hdf5(grid, tmp_path / "ml.h5")))
    _assert_voxel_grids_equal(
        grid, load_voxel_vti(save_voxel_vti(grid, tmp_path / "ml.vti", encoding="binary"))
    )


def test_chopped_cylinder_flat_end_cap_stage1_and_subvoxel_vf():
    """Stage-1 culling never skips chopped-cylinder flat end caps; end-cap voxel gets exact sub-voxel VF."""
    domain = BoxDomain3D(
        dims=(10.0, 10.0, 10.0),
        boundary_type=BoundaryType.PERIODIC,
        origin=(0.0, 0.0, 0.0),
    )
    # Flat start cap at z = 5.0 - 2.55 = 2.45, flat end cap at z = 5.0 + 2.55 = 7.55
    cyl = DeformableCylinder3D(
        index=0,
        midpoint=(5.5, 5.5, 5.0),
        direction=(0.0, 0.0, 1.0),
        length=5.1,
        radius=1.5,
        continuous=False,
    )
    rve = DeformableCylinderRVE3D()
    rve.domain = domain
    rve.cylinders = [cyl]

    grid = rasterize_rve_voxels(rve, (10, 10, 10), subsampling=8)
    _assert_partition_of_unity(grid)

    vf_f = grid.phase_fractions["fiber"]
    # Voxel (5, 5, 2) spans [5,6]x[5,6]x[2,3]: z-subsamples at 2.0625..2.4375 (4 outside) and
    # 2.5625..2.9375 (4 inside) -> exact subsampling=8 fraction is 0.50 (never 1.0!)
    assert abs(float(vf_f[5, 5, 2]) - 0.50) <= 1e-12, f"Expected 0.50 on start cap, got {vf_f[5, 5, 2]}"
    # Symmetric end cap at z = 7.55 inside voxel (5, 5, 7) spanning [5,6]x[5,6]x[7,8]
    assert abs(float(vf_f[5, 5, 7]) - 0.50) <= 1e-12, f"Expected 0.50 on end cap, got {vf_f[5, 5, 7]}"
    # Pure interior voxel well inside cylinder
    assert abs(float(vf_f[5, 5, 5]) - 1.0) <= 1e-12

    exact_vf = (math.pi * (1.5**2) * 5.1) / domain.volume
    assert abs(grid.global_phase_fractions["fiber"] - exact_vf) <= 0.005


def test_hexagonal_2d_rve_bbox_periodic_axes():
    """Hexagonal 2D RVE AABB does not falsely claim Cartesian X-periodicity."""
    np.random.seed(7)
    rve = FiberRVE()
    rve.initialize_hexagonal_rve(
        num_fibers=3, vf=0.25, avg_diam=2.0, boundary_type=BoundaryType.PERIODIC
    )
    rve.place_initial_fibers()
    rve.solve_fiber_locations(min_spacing_ratio=0.05, iterations_max=200)
    grid = rasterize_rve_voxels(rve, (24, 24, 1), subsampling=2)
    _assert_partition_of_unity(grid)
    # Flat-topped hexagon AABB width is 2s (not X-periodic), height is sqrt(3)*s (Y-periodic)
    assert grid.periodic_axes[0] is False
    assert grid.periodic_axes[1] is True


def test_voxel_subsampling_convergence_and_validation(tmp_path: Path):
    """Subsampling=4 reduces phase fraction error vs subsampling=1; invalid args rejected."""
    rve = FiberRVE()
    rve.initialize_rectangle_rve(
        num_fibers=1, vf=0.35, avg_diam=2.0, boundary_type=BoundaryType.PERIODIC
    )
    rve.place_initial_fibers()
    rve.solve_fiber_locations(min_spacing_ratio=0.05, iterations_max=100)
    w, h = rve.rve_dims
    exact_vf = (math.pi * rve.fibers[0].radius**2) / (w * h)

    g1 = rasterize_rve_voxels(rve, (16, 16, 1), subsampling=1)
    g4 = rasterize_rve_voxels(rve, (16, 16, 1), subsampling=4)
    assert abs(g4.global_phase_fractions["fiber"] - exact_vf) <= abs(
        g1.global_phase_fractions["fiber"] - exact_vf
    ) + 1e-3
    assert abs(g4.global_phase_fractions["fiber"] - exact_vf) <= 0.01

    with pytest.raises(ValueError, match="resolution"):
        rasterize_rve_voxels(rve, (0, 16, 1))
    with pytest.raises(ValueError, match="subsampling"):
        rasterize_rve_voxels(rve, (16, 16, 1), subsampling=0)
    with pytest.raises(ValueError, match="encoding"):
        save_voxel_vti(g4, tmp_path / "bad.vti", encoding="bad")  # type: ignore[arg-type]
