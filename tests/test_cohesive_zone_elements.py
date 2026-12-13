"""Tests for R1 post-meshing zero-thickness cohesive zone element insertion."""

from __future__ import annotations

import math

import gmsh
import numpy as np
import pytest

from fiber_matrix import BoundaryType, FiberRVE
from fiber_matrix.meshing.cohesive import (
    CohesiveInsertionResult,
    CohesiveVerificationReport,
    insert_cohesive_elements,
    split_mesh_interfaces,
    verify_cohesive_mesh,
)
from fiber_matrix.meshing.gmsh_mesher import GmshMesher
from fiber_matrix.meshing.gmsh_mesher_3d import GmshMesher3D
from fiber_matrix.meshing.gmsh_mesher_3d_packing import (
    DeformableCylinderMesher3D,
    RigidNURBSMesher3D,
)
from fiber_matrix.models.boundary_3d import BoxDomain3D
from fiber_matrix.models.coating import CoatingSpec
from fiber_matrix.models.cylinder_3d import DeformableCylinder3D
from fiber_matrix.models.nurbs_generator import (
    ParticleShapeDescriptor,
    generate_nerds_nurbs_particle,
)
from fiber_matrix.models.rigid_particle_3d import RigidNURBSParticle3D
from fiber_matrix.models.void_3d import PrismDomain3D


def _reload_gmsh_cleanly(msh_path: str):
    """Verify the .msh file reloads cleanly via gmsh.open and return (phys_groups, num_nodes)."""
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.open(msh_path)
        pgs = {
            (int(d), gmsh.model.getPhysicalName(d, t))
            for d, t in gmsh.model.getPhysicalGroups()
        }
        nt, _, _ = gmsh.model.mesh.getNodes()
        return pgs, len(nt)
    finally:
        if gmsh.isInitialized():
            gmsh.finalize()


class TestCohesiveZoneElements2D:
    def test_2d_periodic_fiber_matrix_cohesive_quad4(self, tmp_path):
        np.random.seed(12)
        rve = FiberRVE()
        rve.initialize_rectangle_rve(num_fibers=5, vf=0.38, avg_diam=4.0)
        rve.solve_fiber_locations(min_spacing_ratio=0.12)

        # Ensure at least one fiber crosses a periodic boundary
        prefix = str(tmp_path / "coh2d_fm")
        GmshMesher(prefix).create_mesh(
            rve.fibers,
            rve.boundaries,
            mesh_size_factor=0.75,
            check_periodicity=True,
        )

        # Unsplit mesh must fail verify_cohesive_mesh
        rep_unsplit = verify_cohesive_mesh(
            prefix + ".msh", [("Fiber", "Matrix")], domain=rve.boundaries
        )
        assert rep_unsplit.passed is False
        assert rep_unsplit.coupled_bulk_facet_count > 0

        # Insert quad4 cohesive elements along Fiber-Matrix
        out_msh = str(tmp_path / "coh2d_fm_out.msh")
        res = insert_cohesive_elements(
            prefix + ".msh",
            [("Fiber", "Matrix")],
            output_msh_path=out_msh,
            domain=rve.boundaries,
        )
        assert isinstance(res, CohesiveInsertionResult)
        assert res.dimension == 2
        assert res.cohesive_element_type == "quad4"
        assert res.num_cohesive_elements > 0
        assert res.num_split_nodes > 0
        assert res.num_nodes_after > res.num_nodes_before
        assert res.cohesive_groups == ("Cohesive_Fibers_Matrix",)
        assert "Cohesive_Fibers_Matrix" in res.surface_pairs

        rep = verify_cohesive_mesh(out_msh, [("Fiber", "Matrix")], domain=rve.boundaries)
        assert isinstance(rep, CohesiveVerificationReport)
        assert rep.passed is True
        assert rep.max_zero_thickness_error <= 1e-12
        assert rep.coupled_bulk_facet_count == 0
        assert rep.inverted_bulk_count == 0
        assert rep.periodicity_checked is True
        assert rep.periodicity_passed is True
        assert rep.periodic_unmatched_count == 0

        pgs, n_nodes = _reload_gmsh_cleanly(out_msh)
        assert (2, "Matrix") in pgs
        assert (2, "Fibers") in pgs
        assert (2, "Cohesive_Fibers_Matrix") in pgs
        assert n_nodes == res.num_nodes_after

    def test_2d_coated_fiber_interphase_and_interphase_matrix_cohesive(self, tmp_path):
        np.random.seed(25)
        rve = FiberRVE()
        rve.initialize_rectangle_rve(num_fibers=3, vf=0.22, avg_diam=4.0)
        rve.solve_fiber_locations(min_spacing_ratio=0.35)

        # Single-layer coating via direct mesher cohesive_interfaces hook
        coat = CoatingSpec.uniform(0.25, radial_elements=2)
        prefix = str(tmp_path / "coh2d_coated_single")
        GmshMesher(prefix).create_mesh(
            rve.fibers,
            rve.boundaries,
            mesh_size_factor=0.65,
            check_periodicity=True,
            coating=coat,
            cohesive_interfaces=[("Fiber", "Interphase"), ("Interphase", "Matrix")],
        )
        rep = verify_cohesive_mesh(
            prefix + ".msh",
            [("Fiber", "Interphase"), ("Interphase", "Matrix")],
            domain=rve.boundaries,
        )
        assert rep.passed is True
        assert rep.num_cohesive_elements > 0
        assert rep.max_zero_thickness_error <= 1e-12
        assert rep.coupled_bulk_facet_count == 0
        assert rep.inverted_bulk_count == 0
        assert rep.periodicity_passed is True

        pgs, _ = _reload_gmsh_cleanly(prefix + ".msh")
        assert (2, "Cohesive_Fibers_Interphase") in pgs
        assert (2, "Cohesive_Interphase_Matrix") in pgs

        # Multi-layer coating: "Interphase" alias auto-expands to Interphase_1 & Interphase_2
        coat_multi = CoatingSpec.multilayer([0.15, 0.18], radial_elements=1)
        p_multi = str(tmp_path / "coh2d_coated_multi")
        GmshMesher(p_multi).create_mesh(
            rve.fibers,
            rve.boundaries,
            mesh_size_factor=0.7,
            check_periodicity=True,
            coating=coat_multi,
            cohesive_interfaces=[("Fiber", "Interphase"), ("Interphase", "Matrix")],
        )
        rep_m = verify_cohesive_mesh(
            p_multi + ".msh",
            [("Fiber", "Interphase"), ("Interphase", "Matrix")],
            domain=rve.boundaries,
        )
        assert rep_m.passed is True
        assert rep_m.coupled_bulk_facet_count == 0
        assert rep_m.periodicity_passed is True

    def test_2d_partial_arc_split_without_cohesive_preserves_tied_endpoints(self, tmp_path):
        rve = FiberRVE()
        rve.initialize_rectangle_rve(num_fibers=1, vf=0.18, avg_diam=4.0)
        L = float(np.linalg.norm(rve.boundaries[0].points[1] - rve.boundaries[0].points[0]))
        center = np.array([0.5 * L, 0.5 * L])
        rve.place_initial_fibers(specified_fiber_centers=[center.tolist()])

        prefix = str(tmp_path / "partial_debond")
        GmshMesher(prefix).create_mesh(rve.fibers, rve.boundaries, mesh_size_factor=0.5)

        # Split strictly upper semicircle (y > center_y) with emit_cohesive_elements=False
        def upper_arc_filter(centroid: np.ndarray, _ga: str, _gb: str) -> bool:
            return float(centroid[1]) > float(center[1])

        out_msh = str(tmp_path / "partial_debond_split.msh")
        res = split_mesh_interfaces(
            prefix + ".msh",
            [("Fibers", "Matrix")],
            output_msh_path=out_msh,
            spatial_filter=upper_arc_filter,
            emit_cohesive_elements=False,
            split_side_group_names={("Fibers", "Matrix"): ("Debond_Fiber", "Debond_Matrix")},
            domain=rve.boundaries,
        )
        assert res.num_cohesive_elements == 0
        assert res.num_split_nodes > 0
        pgs, _ = _reload_gmsh_cleanly(out_msh)
        assert (1, "Debond_Fiber") in pgs
        assert (1, "Debond_Matrix") in pgs

        # Verify lower semicircle remains coupled while mesh has 0 inverted elements
        rep = verify_cohesive_mesh(
            out_msh, [("Fibers", "Matrix")], domain=rve.boundaries, expect_cohesive=False
        )
        assert rep.inverted_bulk_count == 0
        assert rep.coupled_bulk_facet_count > 0  # lower semicircle still bonded!


class TestCohesiveZoneElements3D:
    def test_extruded_3d_tet_and_prism_cohesive_with_periodicity(self, tmp_path):
        np.random.seed(18)
        rve = FiberRVE()
        rve.initialize_rectangle_rve(num_fibers=3, vf=0.22, avg_diam=4.0)
        rve.solve_fiber_locations(min_spacing_ratio=0.30)
        thickness = 2.5
        prism_dom = PrismDomain3D(rve.boundaries, thickness, periodic_z=True)

        # 1. Extruded 3D tetrahedral coated mesh with Fiber-Interphase & Interphase-Matrix CZM
        coat = CoatingSpec.uniform(0.22, radial_elements=1)
        p_tet = str(tmp_path / "coh3d_ext_tet")
        GmshMesher3D(p_tet).create_mesh(
            rve.fibers,
            rve.boundaries,
            thickness=thickness,
            mesh_size_factor=0.95,
            z_layers=2,
            check_periodicity=True,
            periodic_z=True,
            recombine_prisms=False,
            coating=coat,
            cohesive_interfaces=[("Fibers", "Interphase"), ("Interphase", "Matrix")],
        )
        rep_tet = verify_cohesive_mesh(
            p_tet + ".msh",
            [("Fibers", "Interphase"), ("Interphase", "Matrix")],
            domain=prism_dom,
        )
        assert rep_tet.passed is True
        assert rep_tet.dimension == 3
        assert rep_tet.num_cohesive_elements > 0
        assert rep_tet.max_zero_thickness_error <= 1e-12
        assert rep_tet.coupled_bulk_facet_count == 0
        assert rep_tet.inverted_bulk_count == 0
        assert rep_tet.periodicity_passed is True
        assert rep_tet.periodic_unmatched_count == 0

        # 2. Extruded 3D prism mesh (recombine_prisms=True): quad surface pairs + wedge6 emission
        p_prism = str(tmp_path / "coh3d_ext_prism")
        GmshMesher3D(p_prism).create_mesh(
            rve.fibers,
            rve.boundaries,
            thickness=thickness,
            mesh_size_factor=1.0,
            z_layers=2,
            check_periodicity=True,
            periodic_z=True,
            recombine_prisms=True,
        )
        out_prism = str(tmp_path / "coh3d_ext_prism_czm.msh")
        res_p = insert_cohesive_elements(
            p_prism + ".msh",
            [("Fibers", "Matrix")],
            output_msh_path=out_prism,
            domain=prism_dom,
        )
        assert res_p.cohesive_element_type == "wedge6"
        assert "Cohesive_Fibers_Matrix" in res_p.surface_pairs
        side_a, side_b = res_p.surface_pairs["Cohesive_Fibers_Matrix"]
        assert side_a.shape[1] == 4 and side_b.shape == side_a.shape
        assert res_p.num_cohesive_elements == 2 * side_a.shape[0]

        rep_p = verify_cohesive_mesh(out_prism, [("Fibers", "Matrix")], domain=prism_dom)
        assert rep_p.passed is True
        assert rep_p.max_zero_thickness_error <= 1e-12
        assert rep_p.coupled_bulk_facet_count == 0
        assert rep_p.inverted_bulk_count == 0
        assert rep_p.periodicity_passed is True

    def test_native_3d_curved_cylinder_and_nurbs_particle_cohesive(self, tmp_path):
        # 1. Curved continuous DeformableCylinder3D with coating + CZM (periodic)
        domain = BoxDomain3D((7.0, 7.0, 7.0), BoundaryType.PERIODIC)
        cyl = DeformableCylinder3D(
            index=0,
            midpoint=np.array([0.2, 3.5, 3.5]),  # Deliberately crosses X=0 / X=7 periodic face!
            direction=np.array([0.0, 0.0, 1.0]),
            length=7.0,
            radius=0.75,
            continuous=True,
            waviness_amplitude_1=0.15,
        )
        coat = CoatingSpec.uniform(0.16, radial_elements=1)
        p_cyl = str(tmp_path / "coh3d_cyl")
        res_cyl = DeformableCylinderMesher3D(p_cyl).create_mesh(
            [cyl],
            domain,
            mesh_size_factor=0.85,
            check_periodicity=True,
            coating=coat,
            cohesive_interfaces=[("Fibers", "Interphase"), ("Interphase", "Matrix")],
        )
        assert res_cyl.cohesive_element_count > 0
        assert set(res_cyl.cohesive_groups) == {
            "Cohesive_Fibers_Interphase",
            "Cohesive_Interphase_Matrix",
        }
        rep_cyl = verify_cohesive_mesh(
            res_cyl.msh_path,
            [("Fibers", "Interphase"), ("Interphase", "Matrix")],
            domain=domain,
        )
        assert rep_cyl.passed is True
        assert rep_cyl.max_zero_thickness_error <= 1e-12 * float(np.linalg.norm(domain.dims))
        assert rep_cyl.coupled_bulk_facet_count == 0
        assert rep_cyl.inverted_bulk_count == 0
        assert rep_cyl.periodicity_passed is True
        assert rep_cyl.periodic_unmatched_count == 0
        pgs_cyl, _ = _reload_gmsh_cleanly(res_cyl.msh_path)
        assert (3, "Cohesive_Fibers_Interphase") in pgs_cyl
        assert (3, "Cohesive_Interphase_Matrix") in pgs_cyl

        # 2. RigidNURBSParticle3D with coating + CZM (periodic particle crossing X=0 / X=6 face!)
        dom_p = BoxDomain3D((6.0, 6.0, 6.0), BoundaryType.PERIODIC)
        shape = generate_nerds_nurbs_particle(
            ParticleShapeDescriptor(equivalent_radius=0.85, roughness=0.16, angularity=0.25, seed=55)
        )
        part = RigidNURBSParticle3D(0, shape, np.array([0.1, 3.0, 3.0]))
        coat_p = CoatingSpec.uniform(0.18, radial_elements=1)
        p_nurbs = str(tmp_path / "coh3d_nurbs")
        res_p = RigidNURBSMesher3D(p_nurbs).create_mesh(
            [part],
            dom_p,
            mesh_size_factor=0.75,
            check_periodicity=True,
            coating=coat_p,
            cohesive_interfaces=[("Particle", "Interphase"), ("Interphase", "Matrix")],
        )
        assert res_p.cohesive_element_count > 0
        assert set(res_p.cohesive_groups) == {
            "Cohesive_Particles_Interphase",
            "Cohesive_Interphase_Matrix",
        }
        rep_n = verify_cohesive_mesh(
            res_p.msh_path,
            [("Particle", "Interphase"), ("Interphase", "Matrix")],
            domain=dom_p,
        )
        assert rep_n.passed is True
        assert rep_n.max_zero_thickness_error <= 1e-12 * float(np.linalg.norm(dom_p.dims))
        assert rep_n.coupled_bulk_facet_count == 0
        assert rep_n.inverted_bulk_count == 0
        assert rep_n.periodicity_passed is True
        assert rep_n.periodic_unmatched_count == 0
        pgs_n, _ = _reload_gmsh_cleanly(res_p.msh_path)
        assert (3, "Cohesive_Particles_Interphase") in pgs_n
        assert (3, "Cohesive_Interphase_Matrix") in pgs_n

    def test_custom_non_cohesive_prefix_group_names_and_hex8_measure_and_nonuniform_coating(
        self, tmp_path
    ):
        from fiber_matrix.meshing.cohesive import _signed_bulk_measure
        from fiber_matrix.meshing.gmsh_mesher_3d_packing import verify_3d_volume_mesh

        # 1. [P2-1] Unit cube hex8 signed volume must equal +1.0
        unit_cube = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 0.0, 1.0],
                [1.0, 1.0, 1.0],
                [0.0, 1.0, 1.0],
            ],
            dtype=np.float64,
        )
        assert math.isclose(_signed_bulk_measure(5, unit_cube), 1.0, abs_tol=1e-12)

        # 2. [P1-1] 2D custom cohesive group name without "Cohesive_" prefix ("CZM_FM")
        np.random.seed(7)
        rve = FiberRVE()
        rve.initialize_rectangle_rve(num_fibers=3, vf=0.25, avg_diam=4.0)
        rve.solve_fiber_locations(min_spacing_ratio=0.25)
        p2d = str(tmp_path / "custom_czm_2d")
        GmshMesher(p2d).create_mesh(
            rve.fibers,
            rve.boundaries,
            mesh_size_factor=0.8,
            check_periodicity=True,
            cohesive_interfaces=[("Fiber", "Matrix")],
            cohesive_group_names={("Fiber", "Matrix"): "CZM_FM"},
        )
        # Verify BOTH with and without explicit cohesive_group_names
        rep_auto = verify_cohesive_mesh(p2d + ".msh", [("Fiber", "Matrix")], domain=rve.boundaries)
        assert rep_auto.passed is True
        assert rep_auto.num_cohesive_elements > 0
        assert rep_auto.inverted_bulk_count == 0
        assert rep_auto.coupled_bulk_facet_count == 0
        assert rep_auto.periodicity_passed is True

        rep_exp = verify_cohesive_mesh(
            p2d + ".msh",
            [("Fiber", "Matrix")],
            domain=rve.boundaries,
            cohesive_group_names={("Fiber", "Matrix"): "CZM_FM"},
        )
        assert rep_exp.passed is True
        assert rep_exp.num_cohesive_elements == rep_auto.num_cohesive_elements
        pgs_2d, _ = _reload_gmsh_cleanly(p2d + ".msh")
        assert (2, "CZM_FM") in pgs_2d

        # 3. [P1-1] + [P2-2] 3D extruded coated non-uniform mesh with custom non-"Cohesive_" group name
        thickness = 2.0
        prism_dom = PrismDomain3D(rve.boundaries, thickness, periodic_z=True)
        coat = CoatingSpec.uniform(0.22, radial_elements=1)
        p3d = str(tmp_path / "custom_czm_3d_nu")
        GmshMesher3D(p3d).create_mesh(
            rve.fibers,
            rve.boundaries,
            thickness=thickness,
            mesh_size_factor=1.0,
            z_layers=2,
            check_periodicity=True,
            periodic_z=True,
            uniform_mesh=False,
            fiber_mesh_size=0.45,
            matrix_mesh_size=1.1,
            boundary_mesh_size=0.65,
            recombine_prisms=False,
            coating=coat,
            cohesive_interfaces=[("Fibers", "Interphase")],
            cohesive_group_names={("Fibers", "Interphase"): "CZM_FI"},
        )
        rep3d = verify_cohesive_mesh(
            p3d + ".msh", [("Fibers", "Interphase")], domain=prism_dom
        )
        assert rep3d.passed is True
        assert rep3d.num_cohesive_elements > 0
        assert rep3d.inverted_bulk_count == 0
        assert rep3d.coupled_bulk_facet_count == 0
        assert rep3d.periodicity_passed is True

        # verify_3d_volume_mesh recognizes custom-named zero-thickness wedge6 group without misclassifying as bulk
        q3d = verify_3d_volume_mesh(p3d + ".msh", prism_dom, check_periodicity=False)
        assert q3d.cohesive_groups == ("CZM_FI",)
        assert q3d.cohesive_element_count == rep3d.num_cohesive_elements
        assert q3d.inverted_element_count == 0
        assert q3d.interphase_volume > 0.0
