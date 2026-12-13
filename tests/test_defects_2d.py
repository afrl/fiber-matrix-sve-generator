"""Comprehensive tests for R3 2D defects parity:
- Irregular 2D pores (Pore2D, insert_pores_2d)
- Prescribed interfacial debond arcs (DebondArc2D, exact arc-endpoint splitting)
- Pre-existing matrix microcracks (MatrixMicrocrack2D, interior node splitting + tied tips)
- Combined defects and FiberRVE facade integration.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Set, Tuple

import gmsh
import numpy as np
import pytest

from fiber_matrix import BoundaryType, FiberRVE
from fiber_matrix.generation.defects_2d import (
    generate_matrix_microcracks_2d,
    insert_pores_2d,
)
from fiber_matrix.meshing.defects_mesher_2d import DefectsMesher2D
from fiber_matrix.models.cross_section import CrossSection2D
from fiber_matrix.models.defects_2d import (
    DebondArc2D,
    MatrixMicrocrack2D,
    Pore2D,
)


def _inspect_2d_mesh_topology(msh_path: str):
    """Reload a 2D .msh file and return node coords, bulk triangles by group, and 1D edges by group."""
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.open(msh_path)
        ntags, coords_flat, _ = gmsh.model.mesh.getNodes()
        ntags_arr = np.asarray(ntags, dtype=np.int64)
        coords_arr = np.asarray(coords_flat, dtype=np.float64).reshape(-1, 3)
        node_coords: Dict[int, np.ndarray] = {
            int(t): coords_arr[i].copy() for i, t in enumerate(ntags_arr)
        }

        bulk_tris: Dict[str, List[Tuple[int, int, int]]] = {}
        coh_quads: Dict[str, List[Tuple[int, int, int, int]]] = {}
        edges_1d: Dict[str, List[Tuple[int, int]]] = {}

        for dim, tag in gmsh.model.getPhysicalGroups():
            name = gmsh.model.getPhysicalName(dim, tag)
            if dim == 1:
                elist: List[Tuple[int, int]] = []
                for ent in gmsh.model.getEntitiesForPhysicalGroup(1, tag):
                    etypes, _, nlist = gmsh.model.mesh.getElements(1, ent)
                    for etype, nts in zip(etypes, nlist):
                        if int(etype) == 1 and len(nts) > 0:
                            arr = np.asarray(nts, dtype=np.int64).reshape(-1, 2)
                            for r in arr:
                                elist.append((int(r[0]), int(r[1])))
                edges_1d[name] = elist
            elif dim == 2:
                is_coh = name.startswith("Cohesive_")
                for ent in gmsh.model.getEntitiesForPhysicalGroup(2, tag):
                    etypes, _, nlist = gmsh.model.mesh.getElements(2, ent)
                    for etype, nts in zip(etypes, nlist):
                        if len(nts) == 0:
                            continue
                        if int(etype) == 2 and not is_coh:
                            arr = np.asarray(nts, dtype=np.int64).reshape(-1, 3)
                            bulk_tris.setdefault(name, []).extend(
                                (int(r[0]), int(r[1]), int(r[2])) for r in arr
                            )
                        elif int(etype) == 3 and is_coh:
                            arr = np.asarray(nts, dtype=np.int64).reshape(-1, 4)
                            coh_quads.setdefault(name, []).extend(
                                (int(r[0]), int(r[1]), int(r[2]), int(r[3])) for r in arr
                            )
        return node_coords, bulk_tris, coh_quads, edges_1d
    finally:
        if gmsh.isInitialized():
            gmsh.finalize()


def _make_clean_2d_rve(
    num_fibers: int = 6,
    vf: float = 0.25,
    avg_diam: float = 1.0,
    seed: int = 123,
    boundary_type: BoundaryType = BoundaryType.PERIODIC,
) -> FiberRVE:
    np.random.seed(seed)
    rve = FiberRVE()
    rve.initialize_rectangle_rve(
        num_fibers=num_fibers,
        vf=vf,
        avg_diam=avg_diam,
        boundary_type=boundary_type,
    )
    rve.place_initial_fibers()
    rve.solve_fiber_locations(min_spacing_ratio=0.15, iterations_max=1000)
    return rve


# ---------------------------------------------------------------------------
# 1. Model Validation Tests
# ---------------------------------------------------------------------------


def test_defect_2d_model_validation() -> None:
    hollow = CrossSection2D.hollow_tubular(1.0, 0.5)
    with pytest.raises(ValueError, match="non-hollow"):
        Pore2D(0, [0.0, 0.0], 0.0, hollow)

    ell = CrossSection2D.elliptical(0.4, 0.25)
    pore = Pore2D(0, [1.0, 2.0], 0.3, ell)
    assert math.isclose(pore.area, math.pi * 0.4 * 0.25, rel_tol=1e-6)

    with pytest.raises(ValueError, match="delta_theta"):
        DebondArc2D(0, 0.0, 0.0)
    with pytest.raises(ValueError, match="delta_theta"):
        DebondArc2D(0, 0.0, 2.0 * math.pi)
    with pytest.raises(ValueError, match="fiber_index"):
        DebondArc2D(-1, 0.0, 1.0)

    arc = DebondArc2D(0, 1.5 * math.pi, math.pi)
    assert arc.contains_angle(1.75 * math.pi)
    assert arc.contains_angle(0.25 * math.pi)
    assert not arc.contains_angle(math.pi)

    with pytest.raises(ValueError, match="K >= 2"):
        MatrixMicrocrack2D(0, [[0.0, 0.0]])
    with pytest.raises(ValueError, match="zero-length"):
        MatrixMicrocrack2D(0, [[0.0, 0.0], [0.0, 0.0]])
    with pytest.raises(ValueError, match="self-intersect"):
        MatrixMicrocrack2D(0, [[0.0, 0.0], [2.0, 2.0], [0.0, 2.0], [2.0, 0.0]])


# ---------------------------------------------------------------------------
# 2. Irregular 2D Pores Tests
# ---------------------------------------------------------------------------


def test_irregular_2d_pores_generation_and_meshing(tmp_path: Path) -> None:
    rve = _make_clean_2d_rve(num_fibers=6, vf=0.25, avg_diam=1.0, seed=42)
    target_void_vf = 0.06
    pore_res = rve.insert_pores_2d(
        num_pores=4,
        void_vf=target_void_vf,
        roughness=0.22,
        aspect_ratio=1.35,
        allow_pore_overlap=False,
        avoid_fibers=True,
        min_spacing=0.05,
        seed=101,
    )
    assert pore_res.converged
    assert len(rve.pores_2d) == 4
    assert pore_res.max_fiber_overlap <= 1e-3
    assert pore_res.max_pore_overlap <= 1e-3
    assert abs(pore_res.realized_void_vf - target_void_vf) <= 1e-4

    mesh_base = str(tmp_path / "rve_pores_2d")
    mesh_res = rve.create_mesh(
        mesh_name=mesh_base,
        mesh_size_factor=0.18,
        check_periodicity=True,
        void_boundary_group=True,
    )
    assert mesh_res.inverted_element_count == 0
    assert mesh_res.min_element_area > 0.0
    assert mesh_res.periodicity_checked and mesh_res.periodicity_passed
    assert abs(mesh_res.void_vf - target_void_vf) <= 0.02
    assert abs(mesh_res.fiber_vf - rve.fiber_vf) <= 0.02
    group_names = {name for _, name in mesh_res.physical_groups}
    assert {"Matrix", "Fibers", "VoidBoundary"}.issubset(group_names)


def test_periodic_boundary_crossing_pore_2d(tmp_path: Path) -> None:
    """Explicit irregular pore crossing a periodic boundary stays periodic after subtraction."""
    rve = FiberRVE()
    rve.initialize_rectangle_rve(num_fibers=1, vf=0.10, avg_diam=1.0, boundary_type=BoundaryType.PERIODIC)
    w, h = rve.rve_dims
    rve.place_initial_fibers(specified_fiber_centers=[[0.5 * w, 0.5 * h]])

    pore_contour = CrossSection2D.from_fourier(
        a0=0.30, cos_coeffs=[0.0, 0.04, 0.02], sin_coeffs=[0.0, 0.0, 0.02], n_ctrl=28
    )
    # Place pore squarely across the x=0 / x=w periodic boundary
    crossing_pore = Pore2D(index=0, center=[0.0, 0.25 * h], angle=0.3, contour=pore_contour)
    rve.pores_2d = [crossing_pore]

    mesh_res = rve.create_mesh(
        mesh_name=str(tmp_path / "rve_periodic_pore"),
        mesh_size_factor=0.14,
        check_periodicity=True,
        void_boundary_group=True,
    )
    assert mesh_res.inverted_element_count == 0
    assert mesh_res.periodicity_checked and mesh_res.periodicity_passed
    expected_void_vf = crossing_pore.area / (w * h)
    assert abs(mesh_res.void_vf - expected_void_vf) <= 0.005


# ---------------------------------------------------------------------------
# 3. Interfacial Debond Arcs Tests
# ---------------------------------------------------------------------------


def test_interfacial_debond_arc_strict_disconnection_and_intact_elsewhere(
    tmp_path: Path,
) -> None:
    rve = FiberRVE()
    rve.initialize_rectangle_rve(
        num_fibers=2, vf=0.16, avg_diam=1.0, boundary_type=BoundaryType.PERIODIC
    )
    w, h = rve.rve_dims
    rve.place_initial_fibers(
        specified_fiber_centers=[[0.30 * w, 0.50 * h], [0.72 * w, 0.50 * h]]
    )

    theta0 = math.radians(30.0)
    delta_theta = math.radians(110.0)
    arc = rve.add_debond_arc(0, theta0, delta_theta, emit_cohesive=False)
    assert len(rve.debond_arcs) == 1

    mesh_base = str(tmp_path / "rve_debond_arc")
    res = rve.create_mesh(
        mesh_name=mesh_base,
        mesh_size_factor=0.12,
        check_periodicity=True,
    )
    assert res.inverted_element_count == 0
    assert res.min_element_area > 0.0
    assert res.num_debond_edges > 0
    assert res.num_cohesive_elements == 0

    node_coords, bulk_tris, _, edges_1d = _inspect_2d_mesh_topology(res.msh_path)
    assert "Debond_Fiber" in edges_1d and "Debond_Matrix" in edges_1d
    assert len(edges_1d["Debond_Fiber"]) == len(edges_1d["Debond_Matrix"])
    assert len(edges_1d["Debond_Fiber"]) >= 3

    # Build edge -> bulk groups incidence map
    edge_groups: Dict[Tuple[int, int], Set[str]] = {}
    for gname, tris in bulk_tris.items():
        for t0, t1, t2 in tris:
            for u, v in ((t0, t1), (t1, t2), (t2, t0)):
                ek = (u, v) if u < v else (v, u)
                edge_groups.setdefault(ek, set()).add(gname)

    f0 = rve.fibers[0]
    f1 = rve.fibers[1]
    c0, r0 = f0.center, f0.radius
    c1, r1 = f1.center, f1.radius

    # 1. Verify EVERY shared Fibers-Matrix edge is strictly outside the debond arc on fiber 0
    shared_on_f0_outside = 0
    shared_on_f1 = 0
    for (u, v), grps in edge_groups.items():
        if grps != {"Fibers", "Matrix"}:
            continue
        mid = 0.5 * (node_coords[u][:2] + node_coords[v][:2])
        d0 = abs(float(np.linalg.norm(mid - c0)) - r0)
        d1 = abs(float(np.linalg.norm(mid - c1)) - r1)
        if d0 < d1:
            ang = math.atan2(float(mid[1] - c0[1]), float(mid[0] - c0[0]))
            assert not arc.contains_angle(ang, tol=0.0), (
                f"Found coupled Fibers-Matrix edge strictly inside debond arc at angle {math.degrees(ang):.2f} deg!"
            )
            shared_on_f0_outside += 1
        else:
            shared_on_f1 += 1

    assert shared_on_f0_outside >= 5
    assert shared_on_f1 >= 8

    # 2. Verify EVERY Debond_Fiber / Debond_Matrix edge lies strictly inside the arc and has zero-thickness coincidence
    for u, v in edges_1d["Debond_Fiber"]:
        ek = (u, v) if u < v else (v, u)
        assert edge_groups[ek] == {"Fibers"}
        mid = 0.5 * (node_coords[u][:2] + node_coords[v][:2])
        ang = math.atan2(float(mid[1] - c0[1]), float(mid[0] - c0[0]))
        assert arc.contains_angle(ang, tol=0.0)

    for u, v in edges_1d["Debond_Matrix"]:
        ek = (u, v) if u < v else (v, u)
        assert edge_groups[ek] == {"Matrix"}
        mid = 0.5 * (node_coords[u][:2] + node_coords[v][:2])
        ang = math.atan2(float(mid[1] - c0[1]), float(mid[0] - c0[0]))
        assert arc.contains_angle(ang, tol=0.0)

    # 3. Verify exact arc endpoints at theta0 and theta0 + delta_theta exist and are TIED (shared between Fibers and Matrix)
    fiber_nodes = {n for tri in bulk_tris["Fibers"] for n in tri}
    matrix_nodes = {n for tri in bulk_tris["Matrix"] for n in tri}
    shared_nodes = fiber_nodes & matrix_nodes
    for end_ang in (theta0, theta0 + delta_theta):
        ep = c0 + r0 * np.array([math.cos(end_ang), math.sin(end_ang)])
        dists_shared = [
            float(np.linalg.norm(node_coords[n][:2] - ep)) for n in shared_nodes
        ]
        assert min(dists_shared) < 1e-6 * r0, (
            f"Arc endpoint at {math.degrees(end_ang):.1f} deg must be an exact tied node!"
        )

    # 4. Verify interior debond nodes are strictly unshared (coincident pairs)
    deb_f_nodes = {n for e in edges_1d["Debond_Fiber"] for n in e}
    deb_m_nodes = {n for e in edges_1d["Debond_Matrix"] for n in e}
    interior_f = deb_f_nodes - shared_nodes
    interior_m = deb_m_nodes - shared_nodes
    assert len(interior_f) == len(interior_m) >= 2
    assert interior_f.isdisjoint(interior_m)
    for nf in interior_f:
        pf = node_coords[nf]
        min_d = min(float(np.linalg.norm(pf - node_coords[nm])) for nm in interior_m)
        assert min_d <= 1e-12 * max(w, h)


def test_debond_arc_periodic_ghost_and_cohesive_mode(tmp_path: Path) -> None:
    """Debond arc on a boundary-crossing fiber splits periodic ghost arc and optionally emits quad4 CZM."""
    rve = FiberRVE()
    rve.initialize_rectangle_rve(
        num_fibers=1, vf=0.14, avg_diam=1.0, boundary_type=BoundaryType.PERIODIC
    )
    w, h = rve.rve_dims
    # Fiber straddles the x=0 / x=w periodic boundary; debond arc wraps from -60 deg to +60 deg
    rve.place_initial_fibers(specified_fiber_centers=[[0.0, 0.5 * h]])
    rve.add_debond_arc(0, math.radians(-50.0), math.radians(100.0), emit_cohesive=True)

    res = rve.create_mesh(
        mesh_name=str(tmp_path / "rve_periodic_debond_czm"),
        mesh_size_factor=0.12,
        check_periodicity=True,
    )
    assert res.inverted_element_count == 0
    assert res.periodicity_checked and res.periodicity_passed
    assert res.num_cohesive_elements >= 3

    node_coords, _, coh_quads, _ = _inspect_2d_mesh_topology(res.msh_path)
    assert "Cohesive_Fibers_Matrix" in coh_quads
    for q0, q1, q2, q3 in coh_quads["Cohesive_Fibers_Matrix"]:
        # [a0, a1, b1, b0] -> exact zero thickness
        assert float(np.linalg.norm(node_coords[q0] - node_coords[q3])) <= 1e-12 * max(w, h)
        assert float(np.linalg.norm(node_coords[q1] - node_coords[q2])) <= 1e-12 * max(w, h)


# ---------------------------------------------------------------------------
# 4. Pre-Existing Matrix Microcracks Tests
# ---------------------------------------------------------------------------


def test_matrix_microcracks_interior_split_and_tied_tips(tmp_path: Path) -> None:
    rve = _make_clean_2d_rve(num_fibers=4, vf=0.18, avg_diam=1.0, seed=77)
    cracks = rve.generate_matrix_microcracks_2d(
        num_cracks=2,
        crack_length=0.55,
        min_fiber_clearance=0.06,
        seed=202,
    )
    assert len(cracks) == 2

    res = rve.create_mesh(
        mesh_name=str(tmp_path / "rve_microcracks"),
        mesh_size_factor=0.16,
        check_periodicity=True,
    )
    assert res.inverted_element_count == 0
    assert res.min_element_area > 0.0
    assert res.periodicity_checked and res.periodicity_passed
    assert res.num_microcrack_edges >= 6  # >= 3 segments per crack

    node_coords, bulk_tris, _, edges_1d = _inspect_2d_mesh_topology(res.msh_path)
    assert "Microcrack_Pos" in edges_1d and "Microcrack_Neg" in edges_1d
    assert len(edges_1d["Microcrack_Pos"]) == len(edges_1d["Microcrack_Neg"])

    pos_nodes = {n for e in edges_1d["Microcrack_Pos"] for n in e}
    neg_nodes = {n for e in edges_1d["Microcrack_Neg"] for n in e}

    # Crack-tip nodes MUST be tied (shared in both Pos and Neg, single unique node at tip coords)
    tied_nodes = pos_nodes & neg_nodes
    split_pos = pos_nodes - tied_nodes
    split_neg = neg_nodes - tied_nodes

    # 2 cracks * 2 tips = 4 tied endpoints
    assert len(tied_nodes) == 4
    assert len(split_pos) == len(split_neg) >= 4
    assert split_pos.isdisjoint(split_neg)

    # Every crack tip coordinate must correspond to a single tied node tag
    all_nodes_in_mesh = list(node_coords.keys())
    for cr in cracks:
        for tip in cr.endpoints:
            near_tip = [
                n
                for n in all_nodes_in_mesh
                if float(np.linalg.norm(node_coords[n][:2] - tip)) < 1e-6
            ]
            assert len(near_tip) == 1, f"Crack tip must have exactly 1 tied node, got {near_tip}"
            assert near_tip[0] in tied_nodes

    # Every interior split node on Pos must have an exact coincident distinct partner on Neg
    extent = max(rve.rve_dims)
    for np_id in split_pos:
        p = node_coords[np_id]
        min_d = min(float(np.linalg.norm(p - node_coords[nn_id])) for nn_id in split_neg)
        assert min_d <= 1e-12 * extent

    # Verify bulk Matrix triangles do NOT share any microcrack edge
    edge_count: Dict[Tuple[int, int], int] = {}
    for t0, t1, t2 in bulk_tris["Matrix"]:
        for u, v in ((t0, t1), (t1, t2), (t2, t0)):
            ek = (u, v) if u < v else (v, u)
            edge_count[ek] = edge_count.get(ek, 0) + 1
    for u, v in edges_1d["Microcrack_Pos"] + edges_1d["Microcrack_Neg"]:
        ek = (u, v) if u < v else (v, u)
        assert edge_count[ek] == 1, "Split microcrack edge must bound exactly one matrix triangle!"


# ---------------------------------------------------------------------------
# 5. Combined 2D Defects (Pores + Debond Arc + Microcrack)
# ---------------------------------------------------------------------------


def test_combined_2d_defects_all_three_simultaneously(tmp_path: Path) -> None:
    rve = _make_clean_2d_rve(num_fibers=5, vf=0.20, avg_diam=1.0, seed=19)
    pore_res = rve.insert_pores_2d(
        num_pores=2, void_vf=0.04, roughness=0.18, min_spacing=0.05, seed=31
    )
    assert pore_res.converged
    rve.add_debond_arc(0, math.radians(15.0), math.radians(90.0))
    cracks = rve.generate_matrix_microcracks_2d(
        num_cracks=1, crack_length=0.45, min_fiber_clearance=0.05, seed=33
    )
    assert len(cracks) == 1

    res = rve.create_mesh(
        mesh_name=str(tmp_path / "rve_all_defects"),
        mesh_size_factor=0.15,
        check_periodicity=True,
    )
    assert res.inverted_element_count == 0
    assert res.min_element_area > 0.0
    assert res.periodicity_checked and res.periodicity_passed
    assert res.num_debond_edges > 0
    assert res.num_microcrack_edges > 0
    assert abs(res.void_vf - 0.04) <= 0.02

    gnames = {name for _, name in res.physical_groups}
    assert {
        "Matrix",
        "Fibers",
        "VoidBoundary",
        "Debond_Fiber",
        "Debond_Matrix",
        "Microcrack_Pos",
        "Microcrack_Neg",
    }.issubset(gnames)


def test_debond_arc_combined_with_global_cohesive_interfaces(tmp_path: Path) -> None:
    """Combining a local DebondArc2D with global cohesive_interfaces=[("Matrix", "Fibers")]
    tags ONLY the debond arc facets in Debond_Fiber/Debond_Matrix while emitting quad4
    cohesive elements on all remaining fiber-matrix facets (both intact fiber 0 and fiber 1).
    """
    rve = FiberRVE()
    rve.initialize_rectangle_rve(
        num_fibers=2, vf=0.16, avg_diam=1.0, boundary_type=BoundaryType.PERIODIC
    )
    w, h = rve.rve_dims
    rve.place_initial_fibers(
        specified_fiber_centers=[[0.30 * w, 0.50 * h], [0.72 * w, 0.50 * h]]
    )

    theta0 = math.radians(20.0)
    delta_theta = math.radians(100.0)
    arc = rve.add_debond_arc(0, theta0, delta_theta, emit_cohesive=False)

    # Deliberately pass reversed order ("Matrix", "Fibers") to verify canonical side tagging
    res = rve.create_mesh(
        mesh_name=str(tmp_path / "rve_debond_plus_global_czm"),
        mesh_size_factor=0.14,
        check_periodicity=True,
        cohesive_interfaces=[("Matrix", "Fibers")],
    )
    assert res.inverted_element_count == 0
    assert res.num_debond_edges >= 3
    assert res.num_cohesive_elements >= 10

    node_coords, bulk_tris, coh_quads, edges_1d = _inspect_2d_mesh_topology(res.msh_path)
    assert "Debond_Fiber" in edges_1d and "Debond_Matrix" in edges_1d
    assert len(edges_1d["Debond_Fiber"]) == len(edges_1d["Debond_Matrix"])
    assert "Cohesive_Fibers_Matrix" in coh_quads

    edge_groups: Dict[Tuple[int, int], Set[str]] = {}
    for gname, tris in bulk_tris.items():
        for t0, t1, t2 in tris:
            for u, v in ((t0, t1), (t1, t2), (t2, t0)):
                ek = (u, v) if u < v else (v, u)
                edge_groups.setdefault(ek, set()).add(gname)

    c0, r0 = rve.fibers[0].center, rve.fibers[0].radius
    c1, r1 = rve.fibers[1].center, rve.fibers[1].radius

    # Every Debond_Fiber / Debond_Matrix edge must belong strictly to fiber 0's debond arc
    for gname, expected_bulk in (("Debond_Fiber", "Fibers"), ("Debond_Matrix", "Matrix")):
        for u, v in edges_1d[gname]:
            ek = (u, v) if u < v else (v, u)
            assert edge_groups[ek] == {expected_bulk}
            mid = 0.5 * (node_coords[u][:2] + node_coords[v][:2])
            d0 = abs(float(np.linalg.norm(mid - c0)) - r0)
            d1 = abs(float(np.linalg.norm(mid - c1)) - r1)
            assert d0 < d1, "Non-target fiber facets must NOT be tagged as Debond_*!"
            ang = math.atan2(float(mid[1] - c0[1]), float(mid[0] - c0[0]))
            assert arc.contains_angle(ang, tol=0.0), (
                "Intact arc facets must NOT be tagged as Debond_*!"
            )

    # Cohesive quad4 elements must cover fiber 1 and intact fiber 0, NEVER the debond arc
    coh_on_f0_intact = 0
    coh_on_f1 = 0
    for q0, q1, q2, q3 in coh_quads["Cohesive_Fibers_Matrix"]:
        mid = 0.5 * (node_coords[q0][:2] + node_coords[q1][:2])
        d0 = abs(float(np.linalg.norm(mid - c0)) - r0)
        d1 = abs(float(np.linalg.norm(mid - c1)) - r1)
        if d0 < d1:
            ang = math.atan2(float(mid[1] - c0[1]), float(mid[0] - c0[0]))
            assert not arc.contains_angle(ang, tol=0.0), (
                "Debond arc with emit_cohesive=False must not emit cohesive quad4 elements!"
            )
            coh_on_f0_intact += 1
        else:
            coh_on_f1 += 1
    assert coh_on_f0_intact >= 5
    assert coh_on_f1 >= 8


def test_insert_pores_2d_physical_micron_scale_invariance() -> None:
    """Scale-invariant pore torque relaxation works cleanly at micron scale (avg_diam=5e-6)."""
    np.random.seed(99)
    rve = FiberRVE()
    rve.initialize_rectangle_rve(
        num_fibers=5, vf=0.25, avg_diam=5e-6, boundary_type=BoundaryType.PERIODIC
    )
    rve.place_initial_fibers()
    rve.solve_fiber_locations(min_spacing_ratio=0.15, iterations_max=1000)

    pore_res = rve.insert_pores_2d(
        num_pores=3,
        void_vf=0.05,
        roughness=0.20,
        aspect_ratio=1.35,
        allow_pore_overlap=False,
        avoid_fibers=True,
        seed=7,
    )
    assert pore_res.converged
    assert pore_res.max_fiber_overlap <= 1e-8
    assert pore_res.max_pore_overlap <= 1e-8
    assert abs(pore_res.realized_void_vf - 0.05) <= 1e-4
