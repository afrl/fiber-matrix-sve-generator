"""Black-box acceptance tests for R2:
- 2D and 3D `MeshControls`: element order (`1` and `2`, Lagrange & serendipity),
  element type / recombination (`tri`, `quad`, `quad_dominant` in 2D; `tet`,
  `prism`/`wedge`, `hex` in extruded & native 3D), and local sizing controls
  (`proximity_sizing`, `curvature_sizing`, `grading_sizing`)
- Universal 2D & 3D mesh quality verification (`verify_2d_mesh`, `verify_3d_volume_mesh`)
  and `SweptShapedFiberMesher3D` hollow-lumen regression check
- Systematic 2D & 3D mesh convergence (`evaluate_convergence_metrics`,
  `run_mesh_convergence`) with fixed-microstructure verification and independent
  closed-form callback checks.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Sequence, Set, Tuple

import gmsh
import numpy as np
import pytest

from fiber_matrix.generation.cylinder_packing_3d import DeformableCylinderRVE3D
from fiber_matrix.generation.nurbs_packing_3d import RigidNURBSPackingRVE3D
from fiber_matrix.generation.placement import FiberPlacementSolver
from fiber_matrix.generation.shaped_packing_2d import ShapedFiberRVE2D
from fiber_matrix.generation.void_insertion_3d import VoidPackingRVE3D
from fiber_matrix.meshing.convergence import (
    MeshConvergenceResult,
    MeshRefinementLevel,
    QoIConvergenceMetrics,
    evaluate_convergence_metrics,
    run_mesh_convergence,
)
from fiber_matrix.meshing.defects_mesher_2d import DefectsMesher2D
from fiber_matrix.meshing.gmsh_mesher import GmshMesher
from fiber_matrix.meshing.gmsh_mesher_3d import GmshMesher3D
from fiber_matrix.meshing.gmsh_mesher_3d_packing import (
    DeformableCylinderMesher3D,
    verify_3d_volume_mesh,
)
from fiber_matrix.meshing.mesh_controls import (
    Mesh2DQualityReport,
    Mesh2DResult,
    MeshControls,
    verify_2d_mesh,
)
from fiber_matrix.meshing.shaped_mesher_3d import SweptShapedFiberMesher3D
from fiber_matrix.models.beam import BeamEndCondition
from fiber_matrix.models.boundary import BoundaryType
from fiber_matrix.models.boundary_3d import BoxDomain3D
from fiber_matrix.models.cross_section import CrossSection2D
from fiber_matrix.models.defects_2d import DebondArc2D
from fiber_matrix.models.nurbs_generator import ParticleShapeDescriptor
from fiber_matrix.models.shaped_fiber_3d import SweptShapedFiber3D
from fiber_matrix.rve import FiberRVE


# ---------------------------------------------------------------------------
# Independent Mesh Inspection Helpers
# ---------------------------------------------------------------------------


def _read_msh_dim_element_types_and_centroids(
    msh_path: str | Path, target_dim: int
) -> Tuple[Set[int], np.ndarray, np.ndarray]:
    """Return `(element_type_codes, elem_centroids, elem_char_sizes)` for all
    elements of dimension `target_dim` by opening `.msh` directly in Gmsh.
    """
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.open(str(msh_path))
        ntags, ncoords, _ = gmsh.model.mesh.getNodes()
        ntags_arr = np.asarray(ntags, dtype=np.int64)
        coords = np.asarray(ncoords, dtype=np.float64).reshape(-1, 3)
        order = np.argsort(ntags_arr)
        ntags_sorted = ntags_arr[order]
        coords_sorted = coords[order]

        etypes_found: Set[int] = set()
        centroids_list: List[np.ndarray] = []
        sizes_list: List[float] = []

        for _, ent_tag in gmsh.model.getEntities(target_dim):
            etypes, etags, enodes = gmsh.model.mesh.getElements(target_dim, ent_tag)
            for et, et_arr, en_arr in zip(etypes, etags, enodes):
                if len(et_arr) == 0:
                    continue
                et_code = int(et)
                etypes_found.add(et_code)
                n_per = len(en_arr) // len(et_arr)
                conn_idx = np.searchsorted(
                    ntags_sorted, np.asarray(en_arr, dtype=np.int64).reshape(len(et_arr), n_per)
                )
                pts = coords_sorted[conn_idx]  # (Ne, n_per, 3)
                cents = np.mean(pts, axis=1)
                # Characteristic element diameter = max pairwise distance from centroid * 2
                radii = np.max(np.linalg.norm(pts - cents[:, np.newaxis, :], axis=2), axis=1)
                centroids_list.append(cents)
                sizes_list.extend((2.0 * radii).tolist())

        all_cents = (
            np.vstack(centroids_list)
            if centroids_list
            else np.empty((0, 3), dtype=np.float64)
        )
        return etypes_found, all_cents, np.asarray(sizes_list, dtype=np.float64)
    finally:
        if gmsh.isInitialized():
            gmsh.finalize()


def _make_compact_2d_fiber_rve(
    num_fibers: int = 3, vf: float = 0.22, avg_diam: float = 2.0, seed: int = 17
) -> FiberRVE:
    rve = FiberRVE()
    rve.initialize_rectangle_rve(
        num_fibers=num_fibers,
        vf=vf,
        avg_diam=avg_diam,
        boundary_type=BoundaryType.PERIODIC,
    )
    np.random.seed(seed)
    rve.place_initial_fibers()
    FiberPlacementSolver().solve_fiber_locations(rve.fibers, rve.boundaries, 0.12)
    return rve


def _make_compact_3d_cylinder_rve(
    num_fibers: int = 2, vf: float = 0.14, seed: int = 23
) -> DeformableCylinderRVE3D:
    rve = DeformableCylinderRVE3D()
    rve.initialize_box_rve(
        num_fibers=num_fibers,
        vf=vf,
        avg_diam=1.0,
        box_dims=(4.0, 4.0, 4.5),
        fiber_length=3.2,
        boundary_type=BoundaryType.PERIODIC,
        misalignment_std_deg=6.0,
        max_misalignment_deg=12.0,
        youngs_modulus=5.0,
        end_condition=BeamEndCondition.SIMPLY_SUPPORTED,
        num_elements=5,
        seed=seed,
    )
    res = rve.solve(min_spacing_ratio=0.08, iterations_max=300)
    assert res.converged
    return rve


# ---------------------------------------------------------------------------
# 1. MeshControls Validation, Scaling & Compatibility Guards
# ---------------------------------------------------------------------------


class TestMeshControlsValidationAndScaling:
    def test_validation_and_dimensional_scaling(self):
        with pytest.raises(ValueError):
            MeshControls(element_order=3)
        with pytest.raises(ValueError):
            MeshControls(element_type="octahedron")
        with pytest.raises(ValueError):
            MeshControls(recombination_algorithm="invalid_algo")
        with pytest.raises(ValueError):
            MeshControls(min_gap_elements=0)
        with pytest.raises(ValueError):
            MeshControls(elements_per_2pi=0.0)
        with pytest.raises(ValueError):
            MeshControls(size_gradation=1.0)
        with pytest.raises(ValueError):
            MeshControls(mesh_size=-0.2)

        mc = MeshControls(
            element_order=2,
            serendipity=True,
            element_type="wedge",  # alias for prism
            mesh_size=0.8,
            min_mesh_size=0.1,
            max_mesh_size=1.2,
            proximity_sizing=True,
            min_gap_elements=4,
            proximity_size_min=0.08,
            proximity_activation_distance=0.5,
            curvature_sizing=True,
            elements_per_2pi=28.0,
            curvature_size_min=0.06,
            grading_sizing=True,
            interface_size=0.15,
            void_size=0.12,
            boundary_size=0.25,
            matrix_size=0.9,
            transition_dist_min=0.1,
            transition_dist_max=0.6,
            size_gradation=1.3,
        )
        sc = mc.scaled(0.5)
        assert sc.element_order == 2
        assert sc.serendipity is True
        assert sc.min_gap_elements == 4
        assert math.isclose(sc.elements_per_2pi, 28.0)
        assert math.isclose(sc.size_gradation, 1.3)
        assert math.isclose(sc.mesh_size, 0.4)
        assert math.isclose(sc.min_mesh_size, 0.05)
        assert math.isclose(sc.max_mesh_size, 0.6)
        assert math.isclose(sc.proximity_size_min, 0.04)
        assert math.isclose(sc.proximity_activation_distance, 0.25)
        assert math.isclose(sc.curvature_size_min, 0.03)
        assert math.isclose(sc.interface_size, 0.075)
        assert math.isclose(sc.void_size, 0.06)
        assert math.isclose(sc.boundary_size, 0.125)
        assert math.isclose(sc.matrix_size, 0.45)
        assert math.isclose(sc.transition_dist_min, 0.05)
        assert math.isclose(sc.transition_dist_max, 0.3)

    def test_incompatibility_guards_cohesive_cracks_and_unstructured_prism(self, tmp_path: Path):
        rve_2d = _make_compact_2d_fiber_rve(num_fibers=2, seed=9)
        mesher_2d = GmshMesher(str(tmp_path / "guard_coh_2d"))
        with pytest.raises(ValueError):
            mesher_2d.create_mesh(
                rve_2d.fibers,
                rve_2d.boundaries,
                cohesive_interfaces=[("Fibers", "Matrix")],
                mesh_controls=MeshControls(element_order=2),
            )

        deb_mesher = DefectsMesher2D(str(tmp_path / "guard_deb_2d"))
        with pytest.raises(ValueError):
            deb_mesher.create_mesh(
                rve_2d.fibers,
                rve_2d.boundaries,
                debond_arcs=[DebondArc2D(0, 0.0, 1.0)],
                mesh_controls=MeshControls(element_type="quad"),
            )

        rve_3d = _make_compact_3d_cylinder_rve(num_fibers=1, seed=12)
        mesher_3d = DeformableCylinderMesher3D(str(tmp_path / "guard_prism_3d"))
        with pytest.raises(ValueError):
            mesher_3d.create_mesh(
                rve_3d.cylinders,
                rve_3d.domain,
                mesh_controls=MeshControls(element_type="prism"),
            )


# ---------------------------------------------------------------------------
# 2. 2D & 3D Element Order & Element Type / Recombination Controls
# ---------------------------------------------------------------------------


class TestElementOrderAndTypeControls2DAnd3D:
    @pytest.mark.parametrize(
        "controls,expected_etypes",
        [
            (MeshControls(element_order=1, element_type="tri", mesh_size=0.65), {2}),
            (MeshControls(element_order=2, element_type="tri", mesh_size=0.75), {9}),
            (MeshControls(element_order=1, element_type="quad", mesh_size=0.65), {3}),
            (MeshControls(element_order=1, element_type="auto", recombine=True, mesh_size=0.65), {3}),
            (MeshControls(element_order=2, element_type="quad", serendipity=False, mesh_size=0.80), {10}),
            (MeshControls(element_order=2, element_type="quad", serendipity=True, mesh_size=0.80), {16}),
            (MeshControls(element_order=1, element_type="quad_dominant", mesh_size=0.65), {2, 3}),
        ],
    )
    def test_2d_element_orders_and_types_periodic(
        self, tmp_path: Path, controls: MeshControls, expected_etypes: Set[int]
    ):
        rve = _make_compact_2d_fiber_rve(num_fibers=3, vf=0.22, seed=41)
        tag = f"m2d_o{controls.element_order}_{controls.element_type}_s{int(controls.serendipity)}_r{int(controls.recombine)}"
        mesher = GmshMesher(str(tmp_path / tag))
        res = mesher.create_mesh(
            rve.fibers,
            rve.boundaries,
            check_periodicity=True,
            mesh_controls=controls,
        )
        assert isinstance(res, Mesh2DResult)
        assert res.element_order == controls.element_order
        assert res.inverted_element_count == 0
        assert res.min_jacobian > 0.0
        assert res.periodicity_passed

        etypes_msh, _, _ = _read_msh_dim_element_types_and_centroids(res.msh_path, 2)
        if controls.element_type == "quad_dominant":
            assert etypes_msh.issubset(expected_etypes)
            assert 3 in etypes_msh
        else:
            assert etypes_msh == expected_etypes

        q2 = verify_2d_mesh(res.msh_path, rve.boundaries, check_periodicity=True)
        assert isinstance(q2, Mesh2DQualityReport)
        assert q2.passed
        assert q2.inverted_element_count == 0
        assert q2.min_jacobian > 0.0
        assert q2.conformal_interface
        assert q2.periodicity_passed
        assert math.isclose(q2.total_area, res.rve_area, rel_tol=1.5e-2)

    def test_shaped_2d_and_defects_2d_quadratic_quad_meshes(self, tmp_path: Path):
        srve = ShapedFiberRVE2D()
        srve.initialize_rectangle_rve(
            num_fibers=3,
            section=CrossSection2D.elliptical(1.1, 0.65),
            vf=0.20,
            boundary_type=BoundaryType.PERIODIC,
            seed=29,
        )
        srve.solve(min_gap=0.08, seed=29)
        sres = srve.create_mesh(
            mesh_name=str(tmp_path / "shaped_quad8"),
            check_periodicity=True,
            mesh_controls=MeshControls(
                element_order=2, element_type="quad", serendipity=True, mesh_size=0.75
            ),
        )
        assert sres.inverted_element_count == 0
        assert sres.min_jacobian > 0.0
        assert sres.periodicity_passed
        etypes_s, _, _ = _read_msh_dim_element_types_and_centroids(sres.msh_path, 2)
        assert etypes_s == {16}
        assert verify_2d_mesh(sres.msh_path, srve.boundaries, check_periodicity=True).passed

        # DefectsMesher2D with quadratic tri6 around pores
        frve = _make_compact_2d_fiber_rve(num_fibers=2, vf=0.18, seed=31)
        frve.insert_pores_2d(num_pores=2, void_vf=0.05, seed=31)
        dres = DefectsMesher2D(str(tmp_path / "defects_tri6")).create_mesh(
            frve.fibers,
            frve.boundaries,
            pores=frve.pores_2d,
            check_periodicity=True,
            mesh_controls=MeshControls(element_order=2, element_type="tri", mesh_size=0.75),
        )
        assert dres.inverted_element_count == 0
        assert dres.periodicity_passed
        etypes_d, _, _ = _read_msh_dim_element_types_and_centroids(dres.msh_path, 2)
        assert etypes_d == {9}
        assert verify_2d_mesh(
            dres.msh_path, frve.boundaries, check_periodicity=True, has_voids=True
        ).passed

    @pytest.mark.parametrize(
        "controls,expected_etypes",
        [
            (MeshControls(element_order=1, element_type="tet", mesh_size=0.9), {4}),
            (MeshControls(element_order=2, element_type="tet", mesh_size=1.0), {11}),
            (MeshControls(element_order=1, element_type="prism", mesh_size=0.9), {6}),
            (MeshControls(element_order=2, element_type="wedge", serendipity=False, mesh_size=1.1), {13}),
            (MeshControls(element_order=2, element_type="prism", serendipity=True, mesh_size=1.1), {18}),
            (MeshControls(element_order=1, element_type="hex", mesh_size=1.0), {5}),
            (MeshControls(element_order=2, element_type="hex", serendipity=False, mesh_size=1.25), {12}),
            (MeshControls(element_order=2, element_type="hex", serendipity=True, mesh_size=1.25), {17}),
        ],
    )
    def test_extruded_3d_element_orders_and_types_periodic(
        self, tmp_path: Path, controls: MeshControls, expected_etypes: Set[int]
    ):
        rve = _make_compact_2d_fiber_rve(num_fibers=2, vf=0.20, avg_diam=2.0, seed=55)
        thickness = 2.5
        tag = f"ext3d_o{controls.element_order}_{controls.element_type}_s{int(controls.serendipity)}"
        m3d = GmshMesher3D(str(tmp_path / tag))
        res3 = m3d.create_mesh(
            rve.fibers,
            rve.boundaries,
            thickness=thickness,
            z_layers=3,
            check_periodicity=True,
            mesh_controls=controls,
        )
        assert res3.inverted_element_count == 0
        assert res3.min_jacobian > 0.0
        assert res3.periodicity_passed

        etypes_3d, _, _ = _read_msh_dim_element_types_and_centroids(res3.msh_path, 3)
        assert etypes_3d == expected_etypes

        w, h = rve.rve_dims[0], rve.rve_dims[1]
        box = BoxDomain3D(
            dims=(w, h, thickness),
            boundary_type={
                "x": BoundaryType.PERIODIC,
                "y": BoundaryType.PERIODIC,
                "z": BoundaryType.PERIODIC,
            },
        )
        q3 = verify_3d_volume_mesh(res3.msh_path, box, inclusion_group_name="Fibers", check_periodicity=True)
        assert q3.passed
        assert q3.inverted_element_count == 0
        assert q3.min_jacobian > 0.0
        assert q3.conformal_interface
        assert q3.periodicity_passed

    @pytest.mark.parametrize(
        "controls,expected_etypes",
        [
            (MeshControls(element_order=1, element_type="tet", mesh_size=1.1), {4}),
            (MeshControls(element_order=2, element_type="tet", mesh_size=1.2), {11}),
            (MeshControls(element_order=1, element_type="hex", mesh_size=1.35), {5}),
            (MeshControls(element_order=2, element_type="hex", serendipity=False, mesh_size=1.6), {12}),
            (MeshControls(element_order=2, element_type="hex", serendipity=True, mesh_size=1.6), {17}),
        ],
    )
    def test_native_3d_packing_element_orders_and_types_periodic(
        self, tmp_path: Path, controls: MeshControls, expected_etypes: Set[int]
    ):
        rve = _make_compact_3d_cylinder_rve(num_fibers=1, vf=0.10, seed=63)
        tag = f"nat3d_o{controls.element_order}_{controls.element_type}_s{int(controls.serendipity)}"
        res = rve.create_mesh(
            mesh_name=str(tmp_path / tag),
            check_periodicity=True,
            mesh_controls=controls,
        )
        assert res.inverted_element_count == 0
        assert res.min_jacobian > 0.0

        etypes_3d, _, _ = _read_msh_dim_element_types_and_centroids(res.msh_path, 3)
        assert etypes_3d == expected_etypes

        q3 = verify_3d_volume_mesh(res.msh_path, rve.domain, check_periodicity=True)
        assert q3.passed
        assert q3.inverted_element_count == 0
        assert q3.min_jacobian > 0.0
        assert q3.conformal_interface
        assert q3.periodicity_passed

    def test_swept_shaped_3d_hollow_lumen_regression_and_mesh_controls(self, tmp_path: Path):
        domain = BoxDomain3D(dims=(5.0, 5.0, 6.0), boundary_type=BoundaryType.FINITE)
        tube = CrossSection2D.hollow_tubular(outer_radius=0.85, inner_radius=0.45)
        fib = SweptShapedFiber3D(
            index=0,
            midpoint=(2.5, 2.5, 3.0),
            direction=(0.0, 0.0, 1.0),
            length=4.5,
            section=tube,
            waviness_amplitude_1=0.10,
            waviness_harmonics=1,
        )
        res_v = SweptShapedFiberMesher3D(str(tmp_path / "swept_hollow_void")).create_mesh(
            [fib],
            domain,
            hollow_lumen_mode="void",
            void_surface_group=True,
            mesh_controls=MeshControls(element_order=1, element_type="tet", mesh_size=0.60),
        )
        rep_v = verify_3d_volume_mesh(
            res_v.msh_path, domain, inclusion_group_name="Fibers", check_periodicity=False
        )
        assert rep_v.passed and rep_v.inverted_element_count == 0
        assert math.isclose(rep_v.inclusion_volume, tube.area * fib.length, rel_tol=0.06)
        assert math.isclose(rep_v.void_volume, tube.inner_area * fib.length, rel_tol=0.08)


# ---------------------------------------------------------------------------
# 3. Local Sizing Controls (Proximity/Gap, Curvature, Grading) in 2D & 3D
# ---------------------------------------------------------------------------


class TestLocalSizingControls2DAnd3D:
    def test_2d_proximity_curvature_and_grading_refinement(self, tmp_path: Path):
        # (A) 2D Proximity / Narrow-Gap Sizing
        rve_gap = FiberRVE()
        rve_gap.initialize_rectangle_rve(
            num_fibers=2,
            vf=0.20,
            avg_diam=2.0,
            fixed_height=8.0,
            boundary_type=BoundaryType.PERIODIC,
            radii=[1.0, 1.0],
        )
        w = rve_gap.rve_dims[0]
        # Place two radius-1.0 fibers separated by a narrow gap g = 0.22 around midpoint (w/2, 4.0)
        gap = 0.22
        mid_xy = np.array([0.5 * w, 4.0])
        rve_gap.place_initial_fibers(
            specified_fiber_centers=[
                [0.5 * w - (1.0 + 0.5 * gap), 4.0],
                [0.5 * w + (1.0 + 0.5 * gap), 4.0],
            ]
        )
        h_base = 0.85
        m_unif = GmshMesher(str(tmp_path / "prox2d_unif")).create_mesh(
            rve_gap.fibers,
            rve_gap.boundaries,
            check_periodicity=True,
            mesh_controls=MeshControls(mesh_size=h_base),
        )
        m_prox = GmshMesher(str(tmp_path / "prox2d_fine")).create_mesh(
            rve_gap.fibers,
            rve_gap.boundaries,
            check_periodicity=True,
            mesh_controls=MeshControls(
                mesh_size=h_base,
                proximity_sizing=True,
                min_gap_elements=4,
                proximity_size_min=0.04,
                proximity_activation_distance=0.60,
            ),
        )
        assert verify_2d_mesh(m_prox.msh_path, rve_gap.boundaries, check_periodicity=True).passed
        _, cents_u, sizes_u = _read_msh_dim_element_types_and_centroids(m_unif.msh_path, 2)
        _, cents_p, sizes_p = _read_msh_dim_element_types_and_centroids(m_prox.msh_path, 2)
        in_gap_u = np.linalg.norm(cents_u[:, :2] - mid_xy[np.newaxis, :], axis=1) < 0.65
        in_gap_p = np.linalg.norm(cents_p[:, :2] - mid_xy[np.newaxis, :], axis=1) < 0.65
        far_p = np.linalg.norm(cents_p[:, :2] - mid_xy[np.newaxis, :], axis=1) > 2.8
        assert float(np.mean(sizes_p[in_gap_p])) < 0.60 * float(np.mean(sizes_u[in_gap_u]))
        assert float(np.mean(sizes_p[in_gap_p])) < 0.60 * float(np.mean(sizes_p[far_p]))

        # (B) 2D Curvature Sizing on a sharp-tip ellipse (a=1.8, b=0.36)
        srve = ShapedFiberRVE2D()
        ell = CrossSection2D.elliptical(1.8, 0.36)
        srve.initialize_rectangle_rve(
            num_fibers=1,
            section=ell,
            vf=0.10,
            boundary_type=BoundaryType.PERIODIC,
            seed=7,
        )
        srve.fibers[0].center = np.array([0.5 * srve.rve_dims[0], 0.5 * srve.rve_dims[1]])
        srve.fibers[0].angle = 0.0

        c_unif = srve.create_mesh(
            mesh_name=str(tmp_path / "curv2d_unif"),
            check_periodicity=True,
            mesh_controls=MeshControls(mesh_size=0.90, curvature_sizing=False),
        )
        c_curv = srve.create_mesh(
            mesh_name=str(tmp_path / "curv2d_fine"),
            check_periodicity=True,
            mesh_controls=MeshControls(
                mesh_size=0.90,
                curvature_sizing=True,
                elements_per_2pi=36.0,
                curvature_size_min=0.04,
            ),
        )
        assert verify_2d_mesh(c_curv.msh_path, srve.boundaries, check_periodicity=True).passed
        _, cents_cu, sizes_cu = _read_msh_dim_element_types_and_centroids(c_unif.msh_path, 2)
        _, cents_cf, sizes_cf = _read_msh_dim_element_types_and_centroids(c_curv.msh_path, 2)
        tip_pos = srve.fibers[0].center + np.array([1.8, 0.0])
        near_tip_u = np.linalg.norm(cents_cu[:, :2] - tip_pos[np.newaxis, :], axis=1) < 0.45
        near_tip_f = np.linalg.norm(cents_cf[:, :2] - tip_pos[np.newaxis, :], axis=1) < 0.45
        assert float(np.mean(sizes_cf[near_tip_f])) < 0.65 * float(np.mean(sizes_cu[near_tip_u]))

        # (C) 2D Grading / Transition Sizing around fiber interface
        g_res = GmshMesher(str(tmp_path / "grad2d_fine")).create_mesh(
            rve_gap.fibers[:1],
            rve_gap.boundaries,
            check_periodicity=True,
            mesh_controls=MeshControls(
                grading_sizing=True,
                interface_size=0.14,
                matrix_size=0.95,
                size_gradation=1.35,
            ),
        )
        assert verify_2d_mesh(g_res.msh_path, rve_gap.boundaries, check_periodicity=True).passed
        _, cents_g, sizes_g = _read_msh_dim_element_types_and_centroids(g_res.msh_path, 2)
        fc0 = rve_gap.fibers[0].center
        r_dist = np.abs(np.linalg.norm(cents_g[:, :2] - fc0[np.newaxis, :], axis=1) - 1.0)
        assert float(np.mean(sizes_g[r_dist < 0.25])) < 0.55 * float(np.mean(sizes_g[r_dist > 2.2]))

    def test_3d_proximity_curvature_and_grading_refinement(self, tmp_path: Path):
        # (A) 3D Proximity / Narrow-Gap Sizing between two close cylinders
        rve_3d = DeformableCylinderRVE3D()
        rve_3d.initialize_box_rve(
            num_fibers=2,
            vf=0.12,
            avg_diam=1.2,
            box_dims=(6.0, 6.0, 5.0),
            fiber_length=3.6,
            boundary_type=BoundaryType.PERIODIC,
            misalignment_std_deg=0.0,
            initial_midpoints=[[2.28, 3.0, 2.5], [3.72, 3.0, 2.5]],  # gap = 1.44 - 1.20 = 0.24
            seed=11,
        )
        m3_unif = rve_3d.create_mesh(
            str(tmp_path / "prox3d_unif"),
            check_periodicity=True,
            mesh_controls=MeshControls(mesh_size=1.05),
        )
        m3_prox = rve_3d.create_mesh(
            str(tmp_path / "prox3d_fine"),
            check_periodicity=True,
            mesh_controls=MeshControls(
                mesh_size=1.05,
                proximity_sizing=True,
                min_gap_elements=3,
                proximity_size_min=0.07,
                proximity_activation_distance=0.55,
            ),
        )
        q_prox = verify_3d_volume_mesh(m3_prox.msh_path, rve_3d.domain, check_periodicity=True)
        assert q_prox.passed and q_prox.conformal_interface and q_prox.periodicity_passed
        _, cents_3u, sizes_3u = _read_msh_dim_element_types_and_centroids(m3_unif.msh_path, 3)
        _, cents_3p, sizes_3p = _read_msh_dim_element_types_and_centroids(m3_prox.msh_path, 3)
        gap_center = np.array([3.0, 3.0, 2.5])
        mask_u = np.linalg.norm(cents_3u - gap_center[np.newaxis, :], axis=1) < 0.75
        mask_p = np.linalg.norm(cents_3p - gap_center[np.newaxis, :], axis=1) < 0.75
        assert float(np.mean(sizes_3p[mask_p])) < 0.72 * float(np.mean(sizes_3u[mask_u]))

        # (B) 3D Curvature Sizing on an elongated irregular NURBS particle
        nrve = RigidNURBSPackingRVE3D()
        p_desc = ParticleShapeDescriptor(
            equivalent_radius=0.95,
            aspect_ratios=(2.2, 0.75, 0.75),
            roughness=0.22,
            angularity=0.35,
            seed=19,
        )
        nrve.initialize_box_rve(
            num_particles=1,
            vf=0.04,
            shape_descriptors=[p_desc],
            boundary_type=BoundaryType.PERIODIC,
            seed=19,
        )
        n_unif = nrve.create_mesh(
            str(tmp_path / "curv3d_unif"),
            check_periodicity=True,
            mesh_controls=MeshControls(mesh_size=1.15, curvature_sizing=False),
        )
        n_curv = nrve.create_mesh(
            str(tmp_path / "curv3d_fine"),
            check_periodicity=True,
            mesh_controls=MeshControls(
                mesh_size=1.15,
                curvature_sizing=True,
                elements_per_2pi=30.0,
                curvature_size_min=0.10,
            ),
        )
        q_curv = verify_3d_volume_mesh(n_curv.msh_path, nrve.domain, check_periodicity=True)
        assert q_curv.passed and q_curv.conformal_interface and q_curv.periodicity_passed
        assert n_curv.num_elements > int(1.25 * n_unif.num_elements)

        # (C) 3D Grading / Transition Sizing around cylinder interface
        g3_res = rve_3d.create_mesh(
            str(tmp_path / "grad3d_fine"),
            check_periodicity=True,
            mesh_controls=MeshControls(
                grading_sizing=True,
                interface_size=0.24,
                matrix_size=1.15,
                transition_dist_max=0.90,
            ),
        )
        q_grad = verify_3d_volume_mesh(g3_res.msh_path, rve_3d.domain, check_periodicity=True)
        assert q_grad.passed and q_grad.conformal_interface and q_grad.periodicity_passed
        _, cents_g3, sizes_g3 = _read_msh_dim_element_types_and_centroids(g3_res.msh_path, 3)
        c0_xy = rve_3d.cylinders[0].midpoint[:2]
        d_rad = np.abs(np.linalg.norm(cents_g3[:, :2] - c0_xy[np.newaxis, :], axis=1) - 0.60)
        in_z = np.abs(cents_g3[:, 2] - 2.5) < 1.2
        near_if = in_z & (d_rad < 0.30)
        far_mat = np.linalg.norm(cents_g3 - np.array([[0.5, 0.5, 0.5]]), axis=1) < 1.2
        assert float(np.mean(sizes_g3[near_if])) < 0.65 * float(np.mean(sizes_g3[far_mat]))


# ---------------------------------------------------------------------------
# 4. Systematic Mesh Convergence & Independent Analytical Verification
# ---------------------------------------------------------------------------


class TestMeshConvergence2DAnd3D:
    def test_evaluate_convergence_metrics_uniform_and_nonuniform_closed_form(self):
        # 1. Uniform refinement ratio r = 2: f(h) = f_star + C * h^p
        f_star = 3.25
        c_coeff = -1.80
        p_true = 2.0
        hs_u = [0.40, 0.20, 0.10]
        fs_u = [f_star + c_coeff * (h**p_true) for h in hs_u]

        m_u = evaluate_convergence_metrics(hs_u, fs_u, name="analytic_u", safety_factor=1.25)
        assert m_u.convergence_regime == "monotonic_converging"
        assert math.isclose(m_u.observed_order, p_true, rel_tol=1e-11)
        assert math.isclose(m_u.regression_order, p_true, rel_tol=1e-11)
        assert math.isclose(m_u.richardson_extrapolated, f_star, rel_tol=1e-11)

        # Independent GCI & asymptotic ratio verification
        r_mf = 0.20 / 0.10
        r_cm = 0.40 / 0.20
        exp_gci_fine = 1.25 * abs(fs_u[2] - fs_u[1]) / (abs(fs_u[2]) * (r_mf**p_true - 1.0))
        exp_gci_coarse = 1.25 * abs(fs_u[1] - fs_u[0]) / (abs(fs_u[1]) * (r_cm**p_true - 1.0))
        assert math.isclose(m_u.gci_fine, exp_gci_fine, rel_tol=1e-11)
        assert math.isclose(m_u.gci_coarse, exp_gci_coarse, rel_tol=1e-11)
        assert math.isclose(m_u.asymptotic_ratio, 1.0, rel_tol=1e-11)

        # 2. Non-uniform refinement ratios (scrambled input order -> sorted coarse-to-fine!)
        f_star_nu = -2.10
        c_nu = 0.95
        p_nu = 1.65
        hs_nu_scrambled = [0.29, 0.52, 0.14, 0.85]
        fs_nu_scrambled = [f_star_nu + c_nu * (h**p_nu) for h in hs_nu_scrambled]

        m_nu = evaluate_convergence_metrics(hs_nu_scrambled, fs_nu_scrambled, name="analytic_nu")
        assert m_nu.h_values == (0.85, 0.52, 0.29, 0.14)
        assert m_nu.convergence_regime == "monotonic_converging"
        assert math.isclose(m_nu.observed_order, p_nu, rel_tol=1e-9)
        assert math.isclose(m_nu.regression_order, p_nu, rel_tol=1e-9)
        assert math.isclose(m_nu.richardson_extrapolated, f_star_nu, rel_tol=1e-9)
        assert math.isclose(m_nu.asymptotic_ratio, 1.0, rel_tol=1e-9)

        # 3. Special regimes: exact, oscillatory, divergent, insufficient_levels
        m_ex = evaluate_convergence_metrics([0.4, 0.2, 0.1], [5.0, 5.0, 5.0])
        assert m_ex.convergence_regime == "converged_exact"
        assert math.isclose(m_ex.richardson_extrapolated, 5.0)
        assert m_ex.gci_fine == 0.0

        m_osc = evaluate_convergence_metrics([0.4, 0.2, 0.1], [1.0, 1.2, 1.1])
        assert m_osc.convergence_regime == "oscillatory"
        assert m_osc.observed_order is None

        m_div = evaluate_convergence_metrics([0.4, 0.2, 0.1], [1.0, 2.0, 5.0])
        assert m_div.convergence_regime == "divergent"

        m_two = evaluate_convergence_metrics([0.4, 0.2], [1.1, 1.05])
        assert m_two.convergence_regime == "insufficient_levels"
        assert m_two.observed_order is None

    def test_run_mesh_convergence_2d_fixed_microstructure_and_callbacks(self, tmp_path: Path):
        rve = _make_compact_2d_fiber_rve(num_fibers=3, vf=0.25, avg_diam=2.0, seed=77)
        centers_before = [f.center.copy() for f in rve.fibers]
        radii_before = [float(f.radius) for f in rve.fibers]

        def _dict_cb(level: MeshRefinementLevel) -> Dict[str, float]:
            h = level.nominal_h
            return {
                "quad_law": 10.0 + 2.5 * (h**2.0),
                "frac_order": -4.0 + 1.2 * (h**1.5),
            }

        conv = run_mesh_convergence(
            rve,
            mesh_sizes=[0.90, 0.55, 0.32],
            output_dir=tmp_path / "conv_2d",
            mesh_prefix="c2d",
            mesh_controls=MeshControls(
                element_order=1,
                element_type="tri",
                grading_sizing=True,
                interface_size=0.45,
                matrix_size=0.90,
            ),
            callback=_dict_cb,
            check_periodicity=True,
        )
        assert isinstance(conv, MeshConvergenceResult)
        assert conv.dimension == 2
        assert len(conv.levels) == 3

        # Microstructure must remain 100% untouched across all levels
        for cb, f in zip(centers_before, rve.fibers):
            assert np.allclose(cb, f.center, atol=0.0)
        assert [float(f.radius) for f in rve.fibers] == radii_before

        # Ordered coarse-to-fine progression & valid meshes
        elems = [lv.num_elements for lv in conv.levels]
        eff_hs = [lv.effective_h for lv in conv.levels]
        assert elems[0] < elems[1] < elems[2]
        assert eff_hs[0] > eff_hs[1] > eff_hs[2]
        for lv in conv.levels:
            assert verify_2d_mesh(lv.msh_path, rve.boundaries, check_periodicity=True).passed
            assert "inclusion_fraction" in lv.builtin_qois
            assert lv.builtin_qois["min_jacobian"] > 0.0

        # Polygonized circle area approaches exact VF = 0.25 monotonically from below
        vf_errs = [abs(lv.builtin_qois["inclusion_fraction"] - 0.25) for lv in conv.levels]
        assert vf_errs[2] < vf_errs[0]

        # Analytical callback metrics match closed form
        qm_q = conv.qoi_metrics["quad_law"]
        assert math.isclose(qm_q.observed_order, 2.0, rel_tol=1e-9)
        assert math.isclose(qm_q.richardson_extrapolated, 10.0, rel_tol=1e-9)
        qm_f = conv.qoi_metrics["frac_order"]
        assert math.isclose(qm_f.observed_order, 1.5, rel_tol=1e-9)
        assert math.isclose(qm_f.richardson_extrapolated, -4.0, rel_tol=1e-9)
        summary = conv.summary_dict()
        assert summary["dimension"] == 2 and "quad_law" in summary["qoi_metrics"]

    def test_run_mesh_convergence_3d_native_and_extruded(self, tmp_path: Path):
        # 1. Native 3D cylinder RVE with 2-arg scalar callback(mesh_result, h)
        rve_3d = _make_compact_3d_cylinder_rve(num_fibers=2, vf=0.14, seed=83)
        mids_before = [c.midpoint.copy() for c in rve_3d.cylinders]

        conv3 = run_mesh_convergence(
            rve_3d,
            coarse_mesh_size=1.35,
            num_levels=3,
            refinement_ratio=1.35,
            output_dir=tmp_path / "conv_3d_nat",
            mesh_prefix="c3d",
            callback=lambda mres, h: 7.5 - 0.9 * (h**2.0),
            check_periodicity=True,
        )
        assert conv3.dimension == 3
        assert len(conv3.levels) == 3
        for mb, cyl in zip(mids_before, rve_3d.cylinders):
            assert np.allclose(mb, cyl.midpoint, atol=0.0)

        elems3 = [lv.num_elements for lv in conv3.levels]
        eff_h3 = [lv.effective_h for lv in conv3.levels]
        assert elems3[0] < elems3[1] < elems3[2]
        assert eff_h3[0] > eff_h3[1] > eff_h3[2]
        for lv in conv3.levels:
            q = verify_3d_volume_mesh(lv.msh_path, rve_3d.domain, check_periodicity=True)
            assert q.passed and q.periodicity_passed

        cb_m = conv3.qoi_metrics["callback"]
        assert math.isclose(cb_m.observed_order, 2.0, rel_tol=1e-9)
        assert math.isclose(cb_m.richardson_extrapolated, 7.5, rel_tol=1e-9)

        # 2. Extruded 3D FiberRVE convergence (`dimension=3`)
        rve_ext = _make_compact_2d_fiber_rve(num_fibers=2, vf=0.20, seed=91)
        conv_ext = run_mesh_convergence(
            rve_ext,
            mesh_sizes=[1.10, 0.75, 0.50],
            dimension=3,
            mesh_kwargs={"thickness": 2.4, "z_layers": 2},
            mesh_controls=MeshControls(element_type="prism"),
            output_dir=tmp_path / "conv_3d_ext",
            check_periodicity=True,
        )
        assert conv_ext.dimension == 3
        assert [lv.num_elements for lv in conv_ext.levels] == sorted(
            [lv.num_elements for lv in conv_ext.levels]
        )
        assert conv_ext.levels[2].num_elements > conv_ext.levels[0].num_elements
