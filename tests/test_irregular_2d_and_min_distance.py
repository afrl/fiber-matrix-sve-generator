"""Black-box acceptance tests for R1:
- 2D irregular solid particle and void/pore shape generation (`irregular_2d`)
- Conforming 2D meshing across periodic, finite, symmetric, mixed, hexagonal,
  and non-convex polygonal domains (`irregular_mesher_2d`)
- Exact 2D inter-shape clearance verification and `min_distance` enforcement
  across `IrregularParticleRVE2D`, `VoidPackingRVE2D`, `ShapedFiberRVE2D`,
  `FiberPlacementSolver` / `FiberRVE`, and `insert_pores_2d`.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import gmsh
import numpy as np
import pytest
from scipy.spatial import KDTree

from fiber_matrix.generation.defects_2d import insert_pores_2d
from fiber_matrix.generation.irregular_packing_2d import (
    ClearanceReport2D,
    IrregularParticleRVE2D,
    VoidPackingRVE2D,
    compute_2d_packing_clearance,
    compute_2d_pair_boundary_distance,
)
from fiber_matrix.generation.placement import FiberPlacementSolver
from fiber_matrix.generation.shaped_packing_2d import (
    ShapedFiber2D,
    ShapedFiberPackingSolver2D,
    ShapedFiberRVE2D,
    _extract_periodic_shifts,
    verify_shaped_packing_2d,
)
from fiber_matrix.meshing.irregular_mesher_2d import (
    IrregularMesh2DResult,
    IrregularMesher2D,
    VoidMesher2D,
)
from fiber_matrix.models.boundary import BoundaryType, LinearBoundary
from fiber_matrix.models.cross_section import (
    CrossSection2D,
    _is_simple_polygon,
    _point_in_polygon_batch,
    _polygon_signed_area_and_centroid,
)
from fiber_matrix.models.irregular_2d import (
    IrregularParticle2D,
    IrregularVoid2D,
    ParticleShapeDescriptor2D,
    VoidShapeDescriptor2D,
    generate_irregular_particle_2d,
    generate_irregular_void_2d,
)
from fiber_matrix.rve import FiberRVE


# ---------------------------------------------------------------------------
# Independent Geometric & Mesh Verification Helpers (Black-Box Yardstick)
# ---------------------------------------------------------------------------


def _make_rect_boundaries(
    w: float,
    h: float,
    btypes: BoundaryType | Sequence[BoundaryType] = BoundaryType.PERIODIC,
) -> List[LinearBoundary]:
    pts = [
        np.array([0.0, 0.0], dtype=np.float64),
        np.array([w, 0.0], dtype=np.float64),
        np.array([w, h], dtype=np.float64),
        np.array([0.0, h], dtype=np.float64),
    ]
    bt_list = [btypes] * 4 if isinstance(btypes, BoundaryType) else list(btypes)
    bnds: List[LinearBoundary] = []
    for i in range(4):
        b = LinearBoundary([pts[i], pts[(i + 1) % 4]], [i, (i + 1) % 4], bt_list[i])
        b.index = i
        bnds.append(b)
    for b in bnds:
        for other in bnds:
            if b.is_pair(other):
                b.pair = other
                other.pair = b
    return bnds


def _point_to_segments_min_dist(pts: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Vectorized minimum distance from points `(N, 2)` to closed polygon edges `(M, 2)`."""
    a = poly[np.newaxis, :, :]
    b = np.roll(poly, -1, axis=0)[np.newaxis, :, :]
    ab = b - a
    ab2 = np.sum(ab * ab, axis=2)
    ap = pts[:, np.newaxis, :] - a
    t = np.where(ab2 > 1e-30, np.sum(ap * ab, axis=2) / np.maximum(ab2, 1e-30), 0.0)
    t = np.clip(t, 0.0, 1.0)
    proj = a + t[:, :, np.newaxis] * ab
    d2 = np.sum((pts[:, np.newaxis, :] - proj) ** 2, axis=2)
    return np.sqrt(np.min(d2, axis=1))


def _shape_dense_world_contour(shape, shift: Optional[np.ndarray] = None, n_pts: int = 512) -> np.ndarray:
    sh = np.zeros(2, dtype=np.float64) if shift is None else np.asarray(shift, dtype=np.float64)
    if hasattr(shape, "world_outer_polygon"):
        return shape.world_outer_polygon(n_pts=n_pts, shift=sh)
    if hasattr(shape, "world_polygon"):
        return shape.world_polygon(n_pts=n_pts, shift=sh)
    # Circular Fiber
    phi = np.linspace(0.0, 2.0 * math.pi, n_pts, endpoint=False)
    c = np.asarray(shape.center, dtype=np.float64) + sh
    r = float(shape.radius)
    return np.column_stack((c[0] + r * np.cos(phi), c[1] + r * np.sin(phi)))


def _independent_signed_pair_distance(
    shape_a, shape_b, shift_b: Optional[np.ndarray] = None, n_pts: int = 512
) -> float:
    poly_a = _shape_dense_world_contour(shape_a, None, n_pts=n_pts)
    poly_b = _shape_dense_world_contour(shape_b, shift_b, n_pts=n_pts)
    in_b = _point_in_polygon_batch(poly_a, poly_b)
    in_a = _point_in_polygon_batch(poly_b, poly_a)
    da = _point_to_segments_min_dist(poly_a, poly_b)
    db = _point_to_segments_min_dist(poly_b, poly_a)
    if np.any(in_b) or np.any(in_a):
        pen_a = float(np.max(da[in_b])) if np.any(in_b) else 0.0
        pen_b = float(np.max(db[in_a])) if np.any(in_a) else 0.0
        return -max(pen_a, pen_b)
    return min(float(np.min(da)), float(np.min(db)))


def _independent_min_periodic_clearance(
    shapes: Sequence, boundaries: Sequence[LinearBoundary], n_pts: int = 384
) -> float:
    shifts = _extract_periodic_shifts(boundaries, max_ring=2)
    min_d = math.inf
    n = len(shapes)
    for i in range(n):
        for j in range(i, n):
            for sh in shifts:
                is_zero = float(np.linalg.norm(sh)) <= 1e-14
                if i == j and is_zero:
                    continue
                d = _independent_signed_pair_distance(shapes[i], shapes[j], shift_b=sh, n_pts=n_pts)
                if d < min_d:
                    min_d = d
    return min_d


def _inspect_2d_msh_independently(
    msh_path: str | Path,
    boundaries: Sequence[LinearBoundary],
    *,
    check_periodic: bool = True,
) -> Dict[str, object]:
    """Open `.msh` directly in Gmsh and verify signed 2D Jacobians, areas,
    conformal shared edges, physical groups, and 1D periodic node matching.
    """
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.open(str(msh_path))

        phys_groups: Dict[Tuple[int, str], List[int]] = {}
        for dim, ptag in gmsh.model.getPhysicalGroups():
            name = gmsh.model.getPhysicalName(dim, ptag)
            ents = list(gmsh.model.getEntitiesForPhysicalGroup(dim, ptag))
            phys_groups[(int(dim), name)] = [int(e) for e in ents]

        min_det = math.inf
        inverted = 0
        phase_areas: Dict[str, float] = {}
        phase_edge_sets: Dict[str, set] = {}
        num_2d_elements = 0

        for (dim, name), ent_tags in phys_groups.items():
            if dim != 2:
                continue
            area_sum = 0.0
            edge_set = set()
            for stag in ent_tags:
                etypes, etags, enodes = gmsh.model.mesh.getElements(2, stag)
                for et, et_list, en_list in zip(etypes, etags, enodes):
                    if len(et_list) == 0:
                        continue
                    num_2d_elements += len(et_list)
                    local_coord, weights = gmsh.model.mesh.getIntegrationPoints(int(et), "Gauss4")
                    jacs, _, _ = gmsh.model.mesh.getJacobians(int(et), local_coord, tag=stag)
                    j_mat = np.asarray(jacs, dtype=np.float64).reshape(-1, 3, 3)
                    det_2d = j_mat[:, 0, 0] * j_mat[:, 1, 1] - j_mat[:, 0, 1] * j_mat[:, 1, 0]
                    min_det = min(min_det, float(np.min(det_2d)))
                    det_by_elem = det_2d.reshape(len(et_list), len(weights))
                    inverted += int(np.sum(np.any(det_by_elem <= 0.0, axis=1)))
                    area_sum += float(np.sum(det_by_elem @ np.asarray(weights, dtype=np.float64)))

                    # Collect undirected element boundary edges (including mid-side nodes if order 2)
                    n_per = len(en_list) // len(et_list)
                    conn = np.asarray(en_list, dtype=np.int64).reshape(len(et_list), n_per)
                    if int(et) == 2:  # tri3
                        loc_edges = [(0, 1), (1, 2), (2, 0)]
                    elif int(et) == 3:  # quad4
                        loc_edges = [(0, 1), (1, 2), (2, 3), (3, 0)]
                    elif int(et) == 9:  # tri6
                        loc_edges = [(0, 1, 3), (1, 2, 4), (2, 0, 5)]
                    elif int(et) in (10, 16):  # quad9 / quad8
                        loc_edges = [(0, 1, 4), (1, 2, 5), (2, 3, 6), (3, 0, 7)]
                    else:
                        loc_edges = []
                    for le in loc_edges:
                        for row in conn[:, le]:
                            edge_set.add(tuple(sorted(int(x) for x in row)))
            phase_areas[name] = area_sum
            phase_edge_sets[name] = edge_set

        # Check periodic 1D boundary node matching independently via KDTree
        node_tags, coords_flat, _ = gmsh.model.mesh.getNodes()
        coords_2d = np.asarray(coords_flat, dtype=np.float64).reshape(-1, 3)[:, :2]
        all_b_pts = np.vstack([np.asarray(b.points[0], dtype=np.float64) for b in boundaries])
        extent = float(np.linalg.norm(all_b_pts.max(axis=0) - all_b_pts.min(axis=0)))
        on_tol = max(1e-6 * extent, 1e-12)

        periodic_ok = True
        max_per_disc = 0.0
        if check_periodic:
            for b in boundaries:
                if b.type == BoundaryType.PERIODIC and b.pair is not None and b.index < b.pair.index:
                    d_s = np.array([b.get_distance_to_fiber(pt) for pt in coords_2d])
                    d_p = np.array([b.pair.get_distance_to_fiber(pt) for pt in coords_2d])
                    pts_s = coords_2d[d_s <= on_tol]
                    pts_p = coords_2d[d_p <= on_tol]
                    if len(pts_s) == 0 or len(pts_p) == 0 or len(pts_s) != len(pts_p):
                        periodic_ok = False
                        max_per_disc = math.inf
                        break
                    mid_s = 0.5 * (b.points[0] + b.points[1])
                    mid_p = 0.5 * (b.pair.points[0] + b.pair.points[1])
                    trans = mid_s - mid_p
                    df, _ = KDTree(pts_s).query(pts_p + trans[np.newaxis, :], k=1)
                    db, _ = KDTree(pts_p).query(pts_s - trans[np.newaxis, :], k=1)
                    disc = max(float(np.max(df)), float(np.max(db)))
                    max_per_disc = max(max_per_disc, disc)
                    if disc > max(1e-5 * extent, 1e-11):
                        periodic_ok = False

        return {
            "phys_groups": set(phys_groups.keys()),
            "num_elements": num_2d_elements,
            "min_det": min_det,
            "inverted": inverted,
            "phase_areas": phase_areas,
            "phase_edge_sets": phase_edge_sets,
            "periodic_ok": periodic_ok,
            "max_per_disc": max_per_disc,
        }
    finally:
        if gmsh.isInitialized():
            gmsh.finalize()


# ---------------------------------------------------------------------------
# 1. Irregular 2D Shape Descriptors, Generators & Improper Reflections
# ---------------------------------------------------------------------------


class TestIrregular2DModels:
    @pytest.mark.parametrize("is_polygonal,corner_r", [(False, 0.0), (True, 0.0), (True, 0.06)])
    def test_particle_and_void_generators_area_centroid_and_simplicity(
        self, is_polygonal: bool, corner_r: float
    ):
        r_eq = 1.35
        n_ctrl = 10 if is_polygonal else 36
        p_desc = ParticleShapeDescriptor2D(
            equivalent_radius=r_eq,
            aspect_ratio=1.45,
            roughness=0.26,
            lobe_modes=5,
            angularity=0.35,
            n_ctrl=n_ctrl,
            is_polygonal=is_polygonal,
            corner_radius=corner_r,
            seed=101,
        )
        sec_p = generate_irregular_particle_2d(p_desc)
        target_area = math.pi * r_eq * r_eq
        assert math.isclose(sec_p.area, target_area, rel_tol=1e-10)
        assert sec_p.family == "irregular_particle"
        assert sec_p.is_polygonal is (is_polygonal and corner_r == 0.0)

        dense = sec_p.sample_polygon(512)
        assert _is_simple_polygon(dense)
        num_area, num_cent = _polygon_signed_area_and_centroid(dense)
        assert num_area > 0.0
        assert math.isclose(num_area, target_area, rel_tol=2e-3)
        assert float(np.linalg.norm(num_cent)) < 2e-3

        v_desc = VoidShapeDescriptor2D(
            equivalent_radius=0.85,
            aspect_ratio=0.72,  # aspect_ratio in (0, 1) valid
            roughness=0.22,
            lobe_modes=4,
            angularity=0.28,
            n_ctrl=n_ctrl,
            is_polygonal=is_polygonal,
            corner_radius=0.5 * corner_r,
            seed=202,
        )
        sec_v = generate_irregular_void_2d(v_desc)
        assert sec_v.family == "irregular_void"
        assert math.isclose(sec_v.area, math.pi * 0.85**2, rel_tol=1e-10)
        assert _is_simple_polygon(sec_v.sample_polygon(512))

    def test_distinct_seeds_scale_invariance_and_void_convenience_constructors(self):
        s1 = generate_irregular_particle_2d(ParticleShapeDescriptor2D(equivalent_radius=1.0, seed=11))
        s1_dup = generate_irregular_particle_2d(ParticleShapeDescriptor2D(equivalent_radius=1.0, seed=11))
        s2 = generate_irregular_particle_2d(ParticleShapeDescriptor2D(equivalent_radius=1.0, seed=12))
        s1_scaled = generate_irregular_particle_2d(
            ParticleShapeDescriptor2D(equivalent_radius=2.5, seed=11)
        )

        p1 = s1.sample_polygon(128)
        p1_dup = s1_dup.sample_polygon(128)
        p2 = s2.sample_polygon(128)
        p1_sc = s1_scaled.sample_polygon(128)

        assert np.allclose(p1, p1_dup, atol=1e-13)
        assert float(np.max(np.linalg.norm(p1 - p2, axis=1))) > 0.05
        assert np.allclose(p1_sc, 2.5 * p1, rtol=1e-10, atol=1e-10)

        # Void convenience constructors
        for factory in (
            VoidShapeDescriptor2D.circular_pore,
            VoidShapeDescriptor2D.elongated_pore,
            VoidShapeDescriptor2D.interstitial_pore,
        ):
            vd = factory(equivalent_radius=0.9, seed=33)
            vsec = generate_irregular_void_2d(vd)
            assert math.isclose(vsec.area, math.pi * 0.81, rel_tol=1e-10)
            assert _is_simple_polygon(vsec.sample_polygon(256))

    def test_descriptor_validation_rejects_invalid_inputs(self):
        with pytest.raises(ValueError):
            ParticleShapeDescriptor2D(equivalent_radius=0.0)
        with pytest.raises(ValueError):
            ParticleShapeDescriptor2D(aspect_ratio=-1.0)
        with pytest.raises(ValueError):
            ParticleShapeDescriptor2D(roughness=0.55)
        with pytest.raises(ValueError):
            ParticleShapeDescriptor2D(angularity=0.95)
        with pytest.raises(ValueError):
            ParticleShapeDescriptor2D(lobe_modes=True)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            ParticleShapeDescriptor2D(lobe_modes=4, lobe_amplitudes=(0.1, 0.1))

    @pytest.mark.parametrize("is_polygonal", [False, True])
    def test_improper_reflection_across_oblique_boundary(self, is_polygonal: bool):
        """Reflecting an asymmetric 2D particle/void across an oblique line must match
        exact Householder reflection p0 + H_beta(p - p0) while keeping positive CCW area.
        """
        p0 = np.array([1.2, -0.4], dtype=np.float64)
        p1 = np.array([4.7, 2.1], dtype=np.float64)
        bnd = LinearBoundary([p0, p1], [0, 1], BoundaryType.SYMMETRIC)
        t_hat = (p1 - p0) / np.linalg.norm(p1 - p0)
        h_mat = 2.0 * np.outer(t_hat, t_hat) - np.eye(2)

        desc = ParticleShapeDescriptor2D(
            equivalent_radius=1.1,
            roughness=0.30,
            angularity=0.40,
            n_ctrl=9 if is_polygonal else 32,
            is_polygonal=is_polygonal,
            seed=77,
        )
        sec = generate_irregular_particle_2d(desc)
        part = IrregularParticle2D(0, center=[2.0, 1.5], angle=0.63, section=sec, descriptor=desc)
        refl = part.reflected_across_boundary(bnd, new_index=5)

        assert refl.index == 5
        assert math.isclose(refl.area, part.area, rel_tol=1e-12)

        orig_pts = part.world_outer_polygon(n_pts=256)
        expected_refl_pts = p0[np.newaxis, :] + (orig_pts - p0[np.newaxis, :]) @ h_mat.T
        actual_refl_pts = refl.world_outer_polygon(n_pts=256)

        signed_area, _ = _polygon_signed_area_and_centroid(actual_refl_pts)
        assert signed_area > 0.0, "Reflected contour must maintain CCW positive signed area."

        # Every point on actual_refl_pts must lie on expected_refl_pts within chord/machine tolerance
        d_fwd, _ = KDTree(actual_refl_pts).query(expected_refl_pts, k=1)
        assert float(np.max(d_fwd)) < 2e-2 * part.equivalent_radius

        # Also test IrregularVoid2D reflection & aliases
        vdesc = VoidShapeDescriptor2D(equivalent_radius=0.8, roughness=0.25, seed=88)
        void = IrregularVoid2D(0, center=[2.3, 1.1], angle=1.1, contour=generate_irregular_void_2d(vdesc))
        assert void.section is void.contour
        assert np.allclose(void.world_outer_polygon(64), void.world_polygon(64))
        v_refl = void.reflected_across_boundary(bnd, new_index=9)
        assert v_refl.index == 9
        assert math.isclose(v_refl.area, void.area, rel_tol=1e-12)
        va, _ = _polygon_signed_area_and_centroid(v_refl.world_polygon(128))
        assert va > 0.0


# ---------------------------------------------------------------------------
# 2. Irregular Solid & Void Packing + Conforming 2D Meshing Across Domains
# ---------------------------------------------------------------------------


class TestIrregular2DPackingAndMeshing:
    @pytest.mark.parametrize(
        "domain_kind,btype",
        [
            ("rect", BoundaryType.PERIODIC),
            ("rect", BoundaryType.FINITE),
            ("rect_mixed", [BoundaryType.PERIODIC, BoundaryType.FINITE, BoundaryType.PERIODIC, BoundaryType.FINITE]),
            ("rect_sym", [BoundaryType.SYMMETRIC, BoundaryType.FINITE, BoundaryType.FINITE, BoundaryType.SYMMETRIC]),
            ("hex", BoundaryType.PERIODIC),
            ("hex", BoundaryType.FINITE),
        ],
    )
    def test_irregular_solid_particles_domains_and_conforming_meshes(
        self, tmp_path: Path, domain_kind: str, btype
    ):
        rve = IrregularParticleRVE2D()
        target_vf = 0.28
        is_poly = domain_kind == "rect_mixed"
        if domain_kind.startswith("rect"):
            rve.initialize_rectangle_rve(
                num_particles=6,
                vf=target_vf,
                equivalent_radius=0.9,
                boundary_type=btype,
                roughness=0.24,
                angularity=0.30,
                is_polygonal=is_poly,
                seed=42,
            )
        else:
            rve.initialize_hexagonal_rve(
                num_particles=6,
                vf=target_vf,
                equivalent_radius=0.9,
                boundary_type=btype,
                roughness=0.22,
                angularity=0.28,
                seed=42,
            )

        res = rve.solve(min_distance=0.08, seed=42)
        assert res.converged and res.passed
        assert math.isclose(rve.area_fraction, target_vf, rel_tol=1e-6)
        assert rve.fibers == rve.particles

        rep = rve.verify(min_distance=0.08)
        assert rep.passed
        assert rep.min_pairwise_distance >= 0.08 - 1e-5

        has_periodic = any(b.type == BoundaryType.PERIODIC for b in rve.boundaries)
        mres = rve.create_mesh(
            mesh_name=str(tmp_path / f"irreg_solid_{domain_kind}"),
            check_periodicity=has_periodic,
            interface_group=True,
        )
        assert isinstance(mres, IrregularMesh2DResult)
        assert mres.inverted_element_count == 0
        assert mres.min_jacobian > 0.0
        assert mres.conformal_interface
        assert abs(mres.inclusion_area_fraction - target_vf) <= 0.015
        if has_periodic:
            assert mres.periodicity_passed

        ind = _inspect_2d_msh_independently(mres.msh_path, rve.boundaries, check_periodic=has_periodic)
        assert ind["inverted"] == 0
        assert float(ind["min_det"]) > 0.0
        assert ind["periodic_ok"]
        assert (2, "Matrix") in ind["phys_groups"]
        assert (2, "Particles") in ind["phys_groups"]
        assert (1, "Interface") in ind["phys_groups"]
        shared_edges = ind["phase_edge_sets"]["Matrix"] & ind["phase_edge_sets"]["Particles"]
        assert len(shared_edges) >= 6

    def test_nonconvex_l_shaped_polygon_domain_packing_and_meshing(self, tmp_path: Path):
        """Shapes in a non-convex L-shaped polygon must pack strictly inside without
        crossing reflex edges or suffering false infinite half-plane rejection.
        """
        l_verts = [
            [0.0, 0.0],
            [10.0, 0.0],
            [10.0, 4.5],
            [4.5, 4.5],
            [4.5, 10.0],
            [0.0, 10.0],
        ]
        rve = IrregularParticleRVE2D()
        rve.initialize_polygon_rve(
            vertices=l_verts,
            num_particles=5,
            vf=0.20,
            equivalent_radius=0.75,
            boundary_type=BoundaryType.FINITE,
            seed=19,
        )
        res = rve.solve(min_distance=0.10, seed=19)
        assert res.converged and res.passed

        rep = rve.verify(min_distance=0.10)
        assert rep.passed
        assert rep.min_pairwise_distance >= 0.10 - 1e-5

        poly_rve = np.array([b.points[0] for b in rve.boundaries], dtype=np.float64)
        for p in rve.particles:
            pts = p.world_outer_polygon(128)
            assert np.all(_point_in_polygon_batch(pts, poly_rve))

        mres = rve.create_mesh(
            mesh_name=str(tmp_path / "l_poly_irreg"),
            check_periodicity=False,
        )
        assert mres.inverted_element_count == 0
        assert mres.min_jacobian > 0.0
        assert math.isclose(mres.total_area, mres.rve_area, rel_tol=5e-3)

    @pytest.mark.parametrize(
        "mode",
        ["periodic_disjoint", "periodic_coalesced", "finite_open_wall", "symmetric_mirrored"],
    )
    def test_void_packing_rve_2d_modes_porosity_and_perforated_meshes(
        self, tmp_path: Path, mode: str
    ):
        vrve = VoidPackingRVE2D()
        target_void_vf = 0.14
        if mode == "periodic_disjoint":
            vrve.initialize_rectangle_rve(
                num_voids=5,
                void_vf=target_void_vf,
                equivalent_radius=0.8,
                boundary_type=BoundaryType.PERIODIC,
                allow_void_overlap=False,
                seed=31,
            )
            sres = vrve.solve(min_distance=0.12, seed=31)
            assert sres.converged
            vrep = vrve.verify(min_distance=0.12)
            assert vrep.passed
            assert vrep.min_pairwise_distance >= 0.12 - 1e-5
            check_per = True
        elif mode == "periodic_coalesced":
            vrve.initialize_hexagonal_rve(
                num_voids=6,
                void_vf=target_void_vf,
                equivalent_radius=0.8,
                boundary_type=BoundaryType.PERIODIC,
                allow_void_overlap=True,
                seed=37,
            )
            vrve.solve(seed=37)
            check_per = True
        elif mode == "finite_open_wall":
            vrve.initialize_rectangle_rve(
                num_voids=5,
                void_vf=target_void_vf,
                equivalent_radius=0.85,
                boundary_type=BoundaryType.FINITE,
                allow_void_overlap=False,
                wall_clearance=None,  # open-wall clipped pores
                seed=43,
            )
            vrve.solve(min_distance=0.06, calibrate_porosity=True, seed=43)
            vrep = vrve.verify(min_distance=0.06)
            assert vrep.passed
            check_per = False
        else:
            btypes = [
                BoundaryType.SYMMETRIC,
                BoundaryType.FINITE,
                BoundaryType.FINITE,
                BoundaryType.SYMMETRIC,
            ]
            vrve.initialize_rectangle_rve(
                num_voids=4,
                void_vf=target_void_vf,
                equivalent_radius=0.8,
                boundary_type=btypes,
                allow_void_overlap=False,
                mirror_across_symmetric=True,
                seed=53,
            )
            vrve.solve(min_distance=0.05, calibrate_porosity=True, seed=53)
            check_per = False

        mres = vrve.create_mesh(
            mesh_name=str(tmp_path / f"void_2d_{mode}"),
            check_periodicity=check_per,
            void_boundary_group=True,
        )
        assert mres.inverted_element_count == 0
        assert mres.min_jacobian > 0.0
        if check_per:
            assert mres.periodicity_passed
        assert math.isclose(mres.total_area + mres.void_area, mres.rve_area, rel_tol=1e-4)
        assert abs(mres.void_area_fraction - target_void_vf) <= 0.025

        ind = _inspect_2d_msh_independently(mres.msh_path, vrve.boundaries, check_periodic=check_per)
        assert ind["inverted"] == 0
        assert float(ind["min_det"]) > 0.0
        assert ind["periodic_ok"]
        assert (2, "Matrix") in ind["phys_groups"]
        assert (1, "VoidBoundary") in ind["phys_groups"]

    def test_hybrid_irregular_particles_plus_pores_periodic_meshing(self, tmp_path: Path):
        rve = IrregularParticleRVE2D()
        rve.initialize_rectangle_rve(
            num_particles=5,
            vf=0.24,
            equivalent_radius=0.9,
            boundary_type=BoundaryType.PERIODIC,
            seed=61,
        )
        rve.solve(min_distance=0.10, seed=61)
        pres = rve.insert_pores(
            num_pores=3,
            void_vf=0.06,
            min_distance=0.08,
            avoid_particles=True,
            allow_pore_overlap=False,
            seed=62,
        )
        assert pres.converged

        # Verify joint clearance across all particles + pores + periodic images!
        combined = list(rve.particles) + list(rve.pores)
        crep = compute_2d_packing_clearance(combined, rve.boundaries, min_distance=0.08)
        assert crep.passed
        assert crep.min_pairwise_distance >= 0.08 - 1e-4

        mres = rve.create_mesh(
            mesh_name=str(tmp_path / "hybrid_irreg_2d"),
            check_periodicity=True,
            interface_group=True,
            void_boundary_group=True,
        )
        assert mres.inverted_element_count == 0
        assert mres.min_jacobian > 0.0
        assert mres.periodicity_passed
        assert abs(mres.inclusion_area_fraction - 0.24) <= 0.015
        assert abs(mres.void_area_fraction - 0.06) <= 0.015
        assert math.isclose(mres.matrix_area + mres.inclusion_area + mres.void_area, mres.rve_area, rel_tol=1e-4)


# ---------------------------------------------------------------------------
# 3. Minimum Distance Enforcement & Independent Clearance Verification
# ---------------------------------------------------------------------------


class TestMinimumDistanceEnforcement2D:
    def test_pair_boundary_distance_accuracy_smooth_and_overlapping(self):
        """Verify compute_2d_pair_boundary_distance matches analytical & dense curve distances."""
        s_a = generate_irregular_particle_2d(ParticleShapeDescriptor2D(equivalent_radius=1.0, roughness=0.30, seed=5))
        s_b = generate_irregular_particle_2d(ParticleShapeDescriptor2D(equivalent_radius=0.9, roughness=0.28, seed=9))
        p_a = IrregularParticle2D(0, [0.0, 0.0], 0.4, s_a)
        p_b = IrregularParticle2D(1, [2.7, 0.3], 1.7, s_b)

        d_exact = compute_2d_pair_boundary_distance(p_a, p_b)
        d_dense = _independent_signed_pair_distance(p_a, p_b, n_pts=2048)
        assert d_exact > 0.0
        assert math.isclose(d_exact, d_dense, abs_tol=2e-4)

        # Overlapping pair returns strictly negative signed distance
        p_b_ov = IrregularParticle2D(1, [0.8, 0.1], 1.7, s_b)
        assert compute_2d_pair_boundary_distance(p_a, p_b_ov) < -0.1

    @pytest.mark.parametrize("d_min", [0.0, 0.28])
    def test_irregular_particle_and_void_rve_min_distance_periodic_and_finite(self, d_min: float):
        # Periodic irregular particles (including periodic boundary images)
        rve = IrregularParticleRVE2D()
        rve.initialize_rectangle_rve(
            num_particles=6,
            vf=0.22,
            equivalent_radius=0.8,
            boundary_type=BoundaryType.PERIODIC,
            seed=105,
        )
        res = rve.solve(min_distance=d_min if d_min > 0 else None, seed=105)
        assert res.converged and res.passed

        crep = compute_2d_packing_clearance(rve.particles, rve.boundaries, min_distance=d_min)
        assert crep.passed
        ind_min = _independent_min_periodic_clearance(rve.particles, rve.boundaries)
        assert ind_min >= d_min - 5e-4
        assert math.isclose(crep.min_pairwise_distance, ind_min, abs_tol=2e-3)

        # Finite void packing with positive min_distance
        vrve = VoidPackingRVE2D()
        vrve.initialize_rectangle_rve(
            num_voids=5,
            void_vf=0.15,
            equivalent_radius=0.75,
            boundary_type=BoundaryType.FINITE,
            wall_clearance=0.5 * d_min,
            seed=107,
        )
        vres = vrve.solve(min_distance=d_min, seed=107)
        assert vres.converged
        vcrep = compute_2d_packing_clearance(vrve.voids, vrve.boundaries, min_distance=d_min)
        assert vcrep.passed
        assert _independent_min_periodic_clearance(vrve.voids, vrve.boundaries) >= d_min - 5e-4

    def test_shaped_fiber_rve_2d_min_distance_and_polygon_domain(self):
        sec = CrossSection2D.kidney(scale=0.85, indentation=0.32, elongation=1.35)
        rve = ShapedFiberRVE2D()
        rve.initialize_rectangle_rve(
            num_fibers=6,
            section=sec,
            vf=0.22,
            boundary_type=BoundaryType.PERIODIC,
            seed=71,
        )
        d_min = 0.24
        res = rve.solve(min_distance=d_min, seed=71)
        assert res.converged and res.passed

        vrep = verify_shaped_packing_2d(rve.fibers, rve.boundaries, min_distance=d_min)
        assert vrep.passed
        crep = compute_2d_packing_clearance(rve.fibers, rve.boundaries, min_distance=d_min)
        assert crep.passed
        assert crep.min_pairwise_distance >= d_min - 1e-5
        assert _independent_min_periodic_clearance(rve.fibers, rve.boundaries) >= d_min - 5e-4

        # Conflicting min_distance and min_gap must raise ValueError
        with pytest.raises(ValueError):
            rve.solve(min_distance=0.2, min_gap=0.1)

        # Polygon domain initialization on ShapedFiberRVE2D
        pent = [[0.0, 0.0], [8.0, 0.0], [9.5, 5.0], [4.0, 8.5], [-1.5, 5.0]]
        rve_poly = ShapedFiberRVE2D()
        rve_poly.initialize_polygon_rve(
            vertices=pent,
            num_fibers=4,
            section=CrossSection2D.elliptical(0.9, 0.55),
            vf=0.18,
            boundary_type=BoundaryType.FINITE,
            seed=14,
        )
        pres = rve_poly.solve(min_distance=0.15, seed=14)
        assert pres.converged and pres.passed
        assert compute_2d_packing_clearance(rve_poly.fibers, rve_poly.boundaries, min_distance=0.15).passed

    def test_circular_fiber_solver_min_distance_periodic_and_finite(self):
        rve = FiberRVE()
        rve.initialize_rectangle_rve(
            num_fibers=8,
            vf=0.28,
            avg_diam=2.0,
            boundary_type=BoundaryType.PERIODIC,
        )
        np.random.seed(123)
        rve.place_initial_fibers()
        d_min = 0.35
        solver = FiberPlacementSolver()
        solver.solve_fiber_locations(
            rve.fibers, rve.boundaries, min_spacing_ratio=0.0, min_distance=d_min, iterations_max=1000
        )
        crep = compute_2d_packing_clearance(rve.fibers, rve.boundaries, min_distance=d_min)
        assert crep.passed
        assert crep.min_pairwise_distance >= d_min - 1e-5

        # Finite boundary wall clearance check with min_distance
        rve_fin = FiberRVE()
        rve_fin.initialize_rectangle_rve(
            num_fibers=6,
            vf=0.22,
            avg_diam=2.0,
            boundary_type=BoundaryType.FINITE,
        )
        np.random.seed(456)
        rve_fin.place_initial_fibers()
        solver.solve_fiber_locations(
            rve_fin.fibers, rve_fin.boundaries, min_spacing_ratio=0.0, min_distance=0.30, iterations_max=1000
        )
        crep_fin = compute_2d_packing_clearance(rve_fin.fibers, rve_fin.boundaries, min_distance=0.30)
        assert crep_fin.passed
        assert crep_fin.min_boundary_distance >= 0.15 - 1e-5

    def test_fiber_rve_facade_solve_fiber_locations_min_distance(self):
        rve = FiberRVE()
        rve.initialize_rectangle_rve(
            num_fibers=7,
            vf=0.25,
            avg_diam=2.0,
            boundary_type=BoundaryType.PERIODIC,
        )
        np.random.seed(321)
        rve.place_initial_fibers()
        d_min = 0.32
        rve.solve_fiber_locations(0.0, iterations_max=1000, min_distance=d_min)
        crep = compute_2d_packing_clearance(rve.fibers, rve.boundaries, min_distance=d_min)
        assert crep.passed
        assert crep.min_pairwise_distance >= d_min - 1e-5

    def test_insert_pores_2d_min_distance_and_shape_descriptors(self):
        rve = FiberRVE()
        rve.initialize_rectangle_rve(
            num_fibers=5,
            vf=0.22,
            avg_diam=2.0,
            boundary_type=BoundaryType.PERIODIC,
        )
        np.random.seed(99)
        rve.place_initial_fibers()
        FiberPlacementSolver().solve_fiber_locations(rve.fibers, rve.boundaries, 0.12)

        descs = [
            VoidShapeDescriptor2D.elongated_pore(equivalent_radius=0.5, seed=10 + k)
            for k in range(3)
        ]
        d_min = 0.20
        pres = insert_pores_2d(
            rve.boundaries,
            rve.fibers,
            num_pores=3,
            void_vf=0.06,
            min_distance=d_min,
            shape_descriptors=descs,
            seed=99,
        )
        assert pres.converged
        all_shapes = list(rve.fibers) + list(pres.pores)
        crep = compute_2d_packing_clearance(all_shapes, rve.boundaries, min_distance=d_min)
        assert crep.passed
        assert crep.min_pairwise_distance >= d_min - 1e-4
