"""Integration tests for R1 coating / interphase packing & meshing hooks on
FiberRVE (2D & extruded 3D, including eccentric offsets and merge toggle)
and DeformableCylinderRVE3D (native 3D non-overlapping & merged curved cylinders).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Tuple

import gmsh
import numpy as np
import pytest

from fiber_matrix import BoundaryType, FiberRVE
from fiber_matrix.generation.cylinder_packing_3d import (
    DeformableCylinderRVE3D,
    verify_cylinder_packing,
)
from fiber_matrix.meshing.cohesive import verify_cohesive_mesh
from fiber_matrix.meshing.gmsh_mesher_3d_packing import verify_3d_volume_mesh
from fiber_matrix.models.coating import CoatingLayerSpec, CoatingSpec
from fiber_matrix.models.cylinder_3d import DeformableCylinder3D
from fiber_matrix.models.void_3d import PrismDomain3D


def _compute_2d_group_areas(msh_path: str) -> Tuple[Dict[str, float], float, int]:
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.open(msh_path)
        ntags, coords_flat, _ = gmsh.model.mesh.getNodes()
        ntags_arr = np.asarray(ntags, dtype=np.int64)
        coords_arr = np.asarray(coords_flat, dtype=np.float64).reshape(-1, 3)
        order = np.argsort(ntags_arr)
        ntags_s = ntags_arr[order]
        coords_s = coords_arr[order]

        areas: Dict[str, float] = {}
        min_area = math.inf
        inverted = 0
        for dim, tag in gmsh.model.getPhysicalGroups(2):
            name = gmsh.model.getPhysicalName(dim, tag)
            if name.startswith("Cohesive_"):
                continue
            total = 0.0
            for ent in gmsh.model.getEntitiesForPhysicalGroup(2, tag):
                etypes, _, nlist = gmsh.model.mesh.getElements(2, ent)
                for etype, nts in zip(etypes, nlist):
                    if int(etype) != 2 or len(nts) == 0:
                        continue
                    conn = np.searchsorted(
                        ntags_s, np.asarray(nts, dtype=np.int64).reshape(-1, 3)
                    )
                    p0, p1, p2 = coords_s[conn[:, 0]], coords_s[conn[:, 1]], coords_s[conn[:, 2]]
                    signed = 0.5 * (
                        (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1])
                        - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0])
                    )
                    total += float(np.sum(signed))
                    min_area = min(min_area, float(np.min(signed)))
                    inverted += int(np.sum(signed <= 0.0))
            areas[name] = total
        return areas, min_area, inverted
    finally:
        if gmsh.isInitialized():
            gmsh.finalize()


# ---------------------------------------------------------------------------
# 1. FiberRVE 2D Coating Packing & Meshing (Thin Shell, Eccentric, Merged)
# ---------------------------------------------------------------------------


def test_fiber_rve_2d_thin_coating_non_overlapping(tmp_path: Path) -> None:
    """Thin interphase shell (t/R = 0.05) packed non-overlapping via FiberRVE facade."""
    np.random.seed(11)
    r_core = 0.5
    t_coat = 0.025  # t/R = 0.05 in [0.02, 0.10]
    coating = CoatingSpec.uniform(
        thickness=t_coat, allow_coating_merge=False, radial_elements=2
    )

    rve = FiberRVE()
    rve.initialize_rectangle_rve(
        num_fibers=8,
        vf=0.35,
        avg_diam=2.0 * r_core,
        boundary_type=BoundaryType.PERIODIC,
        coating=coating,
    )
    rve.place_initial_fibers()
    rve.solve_fiber_locations(min_spacing_ratio=0.05, iterations_max=1000)

    # Verify core radii preserved & outer coating circles strictly non-overlapping across periodic images
    w, h = rve.rve_dims
    for i, fi in enumerate(rve.fibers):
        assert math.isclose(fi.radius, r_core, rel_tol=1e-12)
        for j in range(i + 1, len(rve.fibers)):
            fj = rve.fibers[j]
            dx = abs(fi.center[0] - fj.center[0])
            dy = abs(fi.center[1] - fj.center[1])
            dx = min(dx, w - dx)
            dy = min(dy, h - dy)
            dist = math.hypot(dx, dy)
            assert dist >= (r_core + t_coat) * 2.0 - 1e-6

    msh_base = str(tmp_path / "rve_2d_thin_coat")
    rve.create_mesh(
        mesh_name=msh_base,
        mesh_size_factor=0.14,
        check_periodicity=True,
    )
    areas, min_area, inverted = _compute_2d_group_areas(msh_base + ".msh")
    assert inverted == 0 and min_area > 0.0
    assert {"Matrix", "Fibers", "Interphase"}.issubset(areas.keys())

    rve_area = w * h
    analytical_inter_vf = (
        len(rve.fibers) * math.pi * ((r_core + t_coat) ** 2 - r_core**2) / rve_area
    )
    meshed_inter_vf = areas["Interphase"] / rve_area
    assert abs(meshed_inter_vf - analytical_inter_vf) / analytical_inter_vf <= 0.05


def test_fiber_rve_2d_eccentric_multilayer_coating_finite_walls(tmp_path: Path) -> None:
    """Eccentrically offset multi-layer coating stays strictly inside FINITE walls and non-overlapping."""
    np.random.seed(23)
    r_core = 0.5
    coating = CoatingSpec.multilayer(
        thicknesses=[0.06, 0.08],
        offsets=[(0.02, -0.01), (0.025, 0.02)],
        allow_coating_merge=False,
        radial_elements=2,
    )

    rve = FiberRVE()
    rve.initialize_rectangle_rve(
        num_fibers=5,
        vf=0.22,
        avg_diam=2.0 * r_core,
        boundary_type=BoundaryType.FINITE,
        coating=coating,
    )
    rve.place_initial_fibers()
    rve.solve_fiber_locations(min_spacing_ratio=0.06, iterations_max=1000)

    # Verify outermost eccentric circle (center + cum_offset[-1], r_core + total_t)
    # neither protrudes past any FINITE wall nor overlaps any neighbor's outermost eccentric circle
    w, h = rve.rve_dims
    ox, oy = coating.cumulative_offsets[-1]
    r_outer = r_core + coating.total_thickness
    outer_centers = [f.center + np.array([ox, oy]) for f in rve.fibers]
    for oc in outer_centers:
        assert oc[0] - r_outer >= -1e-6
        assert oc[0] + r_outer <= w + 1e-6
        assert oc[1] - r_outer >= -1e-6
        assert oc[1] + r_outer <= h + 1e-6
    for i in range(len(outer_centers)):
        for j in range(i + 1, len(outer_centers)):
            assert float(np.linalg.norm(outer_centers[i] - outer_centers[j])) >= 2.0 * r_outer - 1e-6

    msh_base = str(tmp_path / "rve_2d_eccentric_multi")
    rve.create_mesh(mesh_name=msh_base, mesh_size_factor=0.14)
    areas, min_area, inverted = _compute_2d_group_areas(msh_base + ".msh")
    assert inverted == 0 and min_area > 0.0
    assert {"Matrix", "Fibers", "Interphase_1", "Interphase_2"}.issubset(areas.keys())

    rve_area = w * h
    t1, t2 = coating.cumulative_thicknesses
    anal_1 = len(rve.fibers) * math.pi * ((r_core + t1) ** 2 - r_core**2) / rve_area
    anal_2 = len(rve.fibers) * math.pi * ((r_core + t2) ** 2 - (r_core + t1) ** 2) / rve_area
    assert abs(areas["Interphase_1"] / rve_area - anal_1) / anal_1 <= 0.05
    assert abs(areas["Interphase_2"] / rve_area - anal_2) / anal_2 <= 0.05


def test_fiber_rve_2d_coating_merge_coalescence(tmp_path: Path) -> None:
    """With allow_coating_merge=True, closely spaced cores coalesce their interphase shells cleanly."""
    r_core = 0.5
    t_coat = 0.16  # 2 * t_coat = 0.32 > core gap 0.10 -> shells must overlap & coalesce
    coating = CoatingSpec.uniform(
        thickness=t_coat, allow_coating_merge=True, radial_elements=2
    )

    rve = FiberRVE()
    rve.initialize_rectangle_rve(
        num_fibers=2,
        vf=0.15,
        avg_diam=2.0 * r_core,
        boundary_type=BoundaryType.PERIODIC,
        coating=coating,
    )
    w, h = rve.rve_dims
    # Place two cores with surface-to-surface gap 0.10 (< 2 * t_coat = 0.32)
    rve.place_initial_fibers(
        specified_fiber_centers=[[0.5 * w - 0.55, 0.5 * h], [0.5 * w + 0.55, 0.5 * h]]
    )
    rve.solve_fiber_locations(min_spacing_ratio=0.05, iterations_max=200)
    # Core-only packing keeps them close so coatings overlap
    dist_cores = float(np.linalg.norm(rve.fibers[0].center - rve.fibers[1].center))
    assert 2.0 * r_core <= dist_cores < 2.0 * (r_core + t_coat)

    msh_base = str(tmp_path / "rve_2d_merged_coat")
    rve.create_mesh(mesh_name=msh_base, mesh_size_factor=0.12, check_periodicity=True)
    areas, min_area, inverted = _compute_2d_group_areas(msh_base + ".msh")
    assert inverted == 0 and min_area > 0.0
    unmerged_sum = 2.0 * math.pi * ((r_core + t_coat) ** 2 - r_core**2)
    assert 0.0 < areas["Interphase"] < unmerged_sum * 0.98


def test_fiber_rve_extruded_3d_coating_and_cohesive_facade(tmp_path: Path) -> None:
    """FiberRVE.create_3d_mesh forwards self.coating and cohesive_interfaces seamlessly."""
    np.random.seed(5)
    r_core = 0.5
    t_coat = 0.08
    rve = FiberRVE()
    rve.initialize_rectangle_rve(
        num_fibers=2, vf=0.18, avg_diam=2.0 * r_core, boundary_type=BoundaryType.PERIODIC
    )
    rve.set_coating(CoatingSpec.uniform(t_coat, allow_coating_merge=False, radial_elements=1))
    rve.place_initial_fibers()
    rve.solve_fiber_locations(min_spacing_ratio=0.10, iterations_max=500)

    thickness = 1.0
    msh_base = str(tmp_path / "rve_3d_coat_czm")
    ifaces = [("Fibers", "Interphase"), ("Interphase", "Matrix")]
    rve.create_3d_mesh(
        mesh_name=msh_base,
        thickness=thickness,
        mesh_size_factor=0.22,
        z_layers=2,
        periodic_z=True,
        check_periodicity=True,
        cohesive_interfaces=ifaces,
    )
    prism = PrismDomain3D(rve.boundaries, thickness, periodic_z=True)
    rep = verify_cohesive_mesh(msh_base + ".msh", ifaces, domain=prism, expect_cohesive=True)
    assert rep.passed
    assert rep.num_cohesive_elements > 0
    assert rep.coupled_bulk_facet_count == 0
    assert rep.inverted_bulk_count == 0
    assert rep.periodicity_passed


# ---------------------------------------------------------------------------
# 2. DeformableCylinderRVE3D Native 3D Coating Packing & Meshing
# ---------------------------------------------------------------------------


def test_cylinder_rve_3d_non_overlapping_curved_coating_pack_and_mesh(
    tmp_path: Path,
) -> None:
    """Non-overlapping coating packing on curved DeformableCylinder3D + native 3D meshing."""
    r_core = 0.55
    t_coat = 0.09
    coating = CoatingSpec.uniform(
        thickness=t_coat, allow_coating_merge=False, radial_elements=1
    )

    rve = DeformableCylinderRVE3D()
    rve.initialize_box_rve(
        num_fibers=2,
        vf=0.10,
        avg_diam=2.0 * r_core,
        box_dims=(6.0, 6.0, 6.0),
        boundary_type=BoundaryType.PERIODIC,
        continuous=True,
        misalignment_std_deg=6.0,
        seed=17,
        coating=coating,
    )
    pack_res = rve.solve(min_spacing_ratio=0.08, iterations_max=600)
    assert pack_res.converged
    assert max(c.verify_beam_equilibrium() for c in rve.cylinders) <= 1e-7

    # Independently verify outer coaxial sleeves (radius = r_core + t_coat) do NOT overlap!
    outer_cyls = []
    for c in rve.cylinders:
        assert math.isclose(c.radius, r_core, rel_tol=1e-12)
        oc = DeformableCylinder3D(
            index=c.index,
            midpoint=c.midpoint.copy(),
            direction=c.direction.copy(),
            length=c.length,
            radius=c.radius + t_coat,
            youngs_modulus=c.youngs_modulus * ((c.radius / (c.radius + t_coat)) ** 4),
            end_condition=c.beam.end_condition,
            num_elements=c.beam.num_elements,
            foundation_stiffness=c.beam.foundation_stiffness,
            continuous=c.continuous,
            waviness_amplitude_1=c.waviness_amplitude_1,
            waviness_amplitude_2=c.waviness_amplitude_2,
            waviness_phase_1=c.waviness_phase_1,
            waviness_phase_2=c.waviness_phase_2,
            waviness_harmonics=c.waviness_harmonics,
        )
        oc.nodal_loads_1 = c.nodal_loads_1.copy()
        oc.nodal_loads_2 = c.nodal_loads_2.copy()
        oc.dofs_1 = c.dofs_1.copy()
        oc.dofs_2 = c.dofs_2.copy()
        outer_cyls.append(oc)

    ver_outer = verify_cylinder_packing(outer_cyls, rve.domain)
    assert ver_outer.passed, f"Outer coaxial sleeves overlapped: {ver_outer}"

    mesh_res = rve.create_mesh(
        mesh_name=str(tmp_path / "cyl_3d_coat_nonoverlap"),
        mesh_size_factor=0.75,
        check_periodicity=True,
    )
    qrep = verify_3d_volume_mesh(
        mesh_res.msh_path, rve.domain, inclusion_group_name="Fibers"
    )
    assert qrep.passed
    assert qrep.inverted_element_count == 0
    assert mesh_res.interphase_volume > 0.0

    analytical_inter_vol = sum(
        math.pi * ((c.radius + t_coat) ** 2 - c.radius**2) * c.arc_length()
        for c in rve.cylinders
    )
    analytical_inter_vf = analytical_inter_vol / rve.domain.volume
    rel_err = abs(mesh_res.interphase_volume_fraction - analytical_inter_vf) / analytical_inter_vf
    assert rel_err <= 0.05 or abs(mesh_res.interphase_volume_fraction - analytical_inter_vf) <= 0.01


def test_cylinder_rve_3d_merged_coating_coalescence(tmp_path: Path) -> None:
    """With allow_coating_merge=True, closely packed curved cylinders coalesce interphases cleanly."""
    r_core = 0.45
    t_coat = 0.22  # Thick enough that closely spaced cores have overlapping coaxial sleeves
    coating = CoatingSpec.uniform(
        thickness=t_coat, allow_coating_merge=True, radial_elements=1
    )

    rve = DeformableCylinderRVE3D()
    rve.initialize_box_rve(
        num_fibers=2,
        vf=0.10,
        avg_diam=2.0 * r_core,
        box_dims=(4.0, 4.0, 4.0),
        boundary_type=BoundaryType.PERIODIC,
        continuous=True,
        initial_midpoints=[[1.45, 2.0, 2.0], [2.55, 2.0, 2.0]],
        seed=9,
        coating=coating,
    )
    # Cores separated by 1.10 (gap 0.20 > 0, but < 2*t_coat = 0.44 -> shells coalesce)
    pack_res = rve.solve(min_spacing_ratio=0.05, iterations_max=200)
    assert pack_res.converged
    ver_core = verify_cylinder_packing(rve.cylinders, rve.domain)
    assert ver_core.passed

    mesh_res = rve.create_mesh(
        mesh_name=str(tmp_path / "cyl_3d_coat_merged"),
        mesh_size_factor=0.75,
        check_periodicity=True,
    )
    qrep = verify_3d_volume_mesh(
        mesh_res.msh_path, rve.domain, inclusion_group_name="Fibers"
    )
    assert qrep.passed
    assert qrep.inverted_element_count == 0
    unmerged_vol = sum(
        math.pi * ((c.radius + t_coat) ** 2 - c.radius**2) * c.arc_length()
        for c in rve.cylinders
    )
    assert 0.0 < mesh_res.interphase_volume < unmerged_vol * 0.98
