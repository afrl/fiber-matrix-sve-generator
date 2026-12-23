"""Adversarial empirical regression tests for R2 (2D/3D Mesh Controls, Verifier
Honesty, and Convergence Evaluator) and R4 (Documentation & Export Guardrails).
"""

from __future__ import annotations

import ast
import math
from pathlib import Path
import re
from typing import Dict, List, Tuple

import gmsh
import numpy as np
import pytest

import fiber_matrix
from fiber_matrix import (
    BoundaryType,
    BoxDomain3D,
    DeformableCylinderRVE3D,
    FiberRVE,
    IrregularParticleRVE2D,
    MeshControls,
    ParticleShapeDescriptor,
    ParticleShapeDescriptor2D,
    RigidNURBSPackingRVE3D,
    VoidPackingRVE2D,
    VoidPackingRVE3D,
    VoidShapeDescriptor,
    evaluate_convergence_metrics,
    run_mesh_convergence,
    verify_2d_mesh,
    verify_3d_volume_mesh,
)


REPO_ROOT = Path(__file__).resolve().parent.parent


def _strip_msh_periodic_section(src: Path, dst: Path) -> None:
    """Copy `.msh` file without `$Periodic..$EndPeriodic` so Gmsh does not auto-heal slave nodes on open."""
    txt = src.read_text(encoding="utf-8")
    cleaned = re.sub(r"\$Periodic\n.*?\$EndPeriodic\n", "", txt, flags=re.DOTALL)
    dst.write_text(cleaned, encoding="utf-8")


def _independent_3d_gauss4_min_det(msh_path: str | Path) -> Tuple[float, int, Tuple[int, ...]]:
    """Independently open `.msh` in Gmsh and evaluate `det_3d` at all Gauss4 points."""
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.open(str(msh_path))
        min_det = math.inf
        inv_cnt = 0
        etypes_seen = set()
        for _, vtag in gmsh.model.getEntities(3):
            for et in gmsh.model.mesh.getElementTypes(3, int(vtag)):
                iet = int(et)
                etypes_seen.add(iet)
                etags, _ = gmsh.model.mesh.getElementsByType(iet, int(vtag))
                n_el = len(etags)
                if n_el == 0:
                    continue
                lc, wg = gmsh.model.mesh.getIntegrationPoints(iet, "Gauss4")
                _, dets, _ = gmsh.model.mesh.getJacobians(iet, lc, tag=int(vtag))
                d_arr = np.asarray(dets, dtype=np.float64).reshape(n_el, len(wg))
                min_det = min(min_det, float(np.min(d_arr)))
                inv_cnt += int(np.sum(np.any(d_arr <= 0.0, axis=1)))
        return min_det, inv_cnt, tuple(sorted(etypes_seen))
    finally:
        if gmsh.isInitialized():
            gmsh.finalize()


class TestVerifierHonestyR2:
    """Ensure `verify_2d_mesh` and `verify_3d_volume_mesh` reject inverted high-order
    elements, non-conformal quadratic mid-side nodes, and broken periodic shifts.
    """

    def test_2d_verifier_catches_signed_det2d_inversion_when_gmsh_scalar_det_is_positive(
        self, tmp_path: Path
    ):
        # (1) Clockwise-oriented 2D tri6: Gmsh's scalar `dets` is +1.0 (> 0) because the
        #     surface normal flips to -z, whereas signed in-plane `det_2d` is -1.0 (< 0).
        cw_tri6_msh = tmp_path / "cw_tri6.msh"
        gmsh.initialize()
        try:
            gmsh.option.setNumber("General.Terminal", 0)
            gmsh.model.add("cw_tri6")
            s_tag = gmsh.model.addDiscreteEntity(2, 1)
            pts = [
                0.0, 0.0, 0.0,
                0.0, 1.0, 0.0,
                1.0, 0.0, 0.0,
                0.0, 0.5, 0.0,
                0.5, 0.5, 0.0,
                0.5, 0.0, 0.0,
            ]
            gmsh.model.mesh.addNodes(2, s_tag, [1, 2, 3, 4, 5, 6], pts)
            gmsh.model.mesh.addElementsByType(s_tag, 9, [1], [1, 2, 3, 4, 5, 6])
            pg = gmsh.model.addPhysicalGroup(2, [s_tag])
            gmsh.model.setPhysicalName(2, pg, "Matrix")
            lc, _ = gmsh.model.mesh.getIntegrationPoints(9, "Gauss4")
            _, scalar_dets, _ = gmsh.model.mesh.getJacobians(9, lc, tag=s_tag)
            assert float(np.min(scalar_dets)) > 0.0
            gmsh.option.setNumber("Mesh.Binary", 0)
            gmsh.write(str(cw_tri6_msh))
        finally:
            if gmsh.isInitialized():
                gmsh.finalize()

        rep_cw = verify_2d_mesh(str(cw_tri6_msh), check_periodicity=False)
        assert not rep_cw.passed
        assert rep_cw.inverted_element_count == 1
        assert rep_cw.min_jacobian < 0.0

        # (2) Folded 2D quad9 where mid-edge node crosses opposite edge (`det_2d < 0`)
        folded_q9_msh = tmp_path / "folded_quad9.msh"
        gmsh.initialize()
        try:
            gmsh.option.setNumber("General.Terminal", 0)
            gmsh.model.add("folded_q9")
            s_tag = gmsh.model.addDiscreteEntity(2, 1)
            pts_q9 = [
                0.0, 0.0, 0.0,
                1.0, 0.0, 0.0,
                1.0, 1.0, 0.0,
                0.0, 1.0, 0.0,
                0.5, 1.4, 0.0,  # mid-edge 0-1 pushed past top edge y=1
                1.0, 0.5, 0.0,
                0.5, 1.0, 0.0,
                0.0, 0.5, 0.0,
                0.5, 0.5, 0.0,
            ]
            gmsh.model.mesh.addNodes(2, s_tag, list(range(1, 10)), pts_q9)
            gmsh.model.mesh.addElementsByType(s_tag, 10, [1], list(range(1, 10)))
            pg = gmsh.model.addPhysicalGroup(2, [s_tag])
            gmsh.model.setPhysicalName(2, pg, "Matrix")
            gmsh.option.setNumber("Mesh.Binary", 0)
            gmsh.write(str(folded_q9_msh))
        finally:
            if gmsh.isInitialized():
                gmsh.finalize()

        rep_q9 = verify_2d_mesh(str(folded_q9_msh), check_periodicity=False)
        assert not rep_q9.passed
        assert rep_q9.inverted_element_count == 1
        assert rep_q9.min_jacobian < 0.0

    def test_2d_verifier_catches_nonconformal_midnode_and_shifted_periodic_midnode(
        self, tmp_path: Path
    ):
        # (1) Two-phase tri6 mesh with matching corners and positive Jacobians,
        #     but duplicated mid-edge node on the shared interface.
        for disconnect_mid in (False, True):
            msh_p = tmp_path / f"tri6_iface_{int(disconnect_mid)}.msh"
            gmsh.initialize()
            try:
                gmsh.option.setNumber("General.Terminal", 0)
                gmsh.model.add("tri6_if")
                s_mat = gmsh.model.addDiscreteEntity(2, 1)
                s_fib = gmsh.model.addDiscreteEntity(2, 2)
                gmsh.model.mesh.addNodes(
                    2,
                    s_mat,
                    [1, 2, 3, 5, 6, 7],
                    [
                        0.0, 0.0, 0.0,
                        1.0, 0.0, 0.0,
                        0.0, 1.0, 0.0,
                        0.5, 0.0, 0.0,
                        0.5, 0.5, 0.0,
                        0.0, 0.5, 0.0,
                    ],
                )
                if disconnect_mid:
                    gmsh.model.mesh.addNodes(
                        2,
                        s_fib,
                        [4, 8, 9, 10],
                        [1.0, 1.0, 0.0, 1.0, 0.5, 0.0, 0.5, 1.0, 0.0, 0.5, 0.5, 0.0],
                    )
                    fib_conn = [2, 4, 3, 8, 9, 10]
                else:
                    gmsh.model.mesh.addNodes(
                        2,
                        s_fib,
                        [4, 8, 9],
                        [1.0, 1.0, 0.0, 1.0, 0.5, 0.0, 0.5, 1.0, 0.0],
                    )
                    fib_conn = [2, 4, 3, 8, 9, 6]
                gmsh.model.mesh.addElementsByType(s_mat, 9, [1], [1, 2, 3, 5, 6, 7])
                gmsh.model.mesh.addElementsByType(s_fib, 9, [2], fib_conn)
                pg1 = gmsh.model.addPhysicalGroup(2, [s_mat])
                gmsh.model.setPhysicalName(2, pg1, "Matrix")
                pg2 = gmsh.model.addPhysicalGroup(2, [s_fib])
                gmsh.model.setPhysicalName(2, pg2, "Fibers")
                gmsh.option.setNumber("Mesh.Binary", 0)
                gmsh.write(str(msh_p))
            finally:
                if gmsh.isInitialized():
                    gmsh.finalize()

            rep = verify_2d_mesh(str(msh_p), check_periodicity=False)
            if disconnect_mid:
                assert not rep.passed
                assert not rep.conformal_interface
                assert rep.non_conformal_internal_edge_count > 0
            else:
                assert rep.passed and rep.conformal_interface

        # (2) Shifted periodic mid-edge node ONLY (corners remain periodic)
        rve = FiberRVE()
        rve.initialize_rectangle_rve(num_fibers=1, vf=0.18, avg_diam=2.0)
        rve.place_initial_fibers([[0.5 * rve.rve_dims[0], 0.5 * rve.rve_dims[1]]])
        clean_res = rve.create_mesh(
            mesh_name=str(tmp_path / "per_tri6_clean"),
            mesh_controls=MeshControls(element_order=2, element_type="tri", mesh_size=0.9),
            check_periodicity=True,
        )
        raw_shifted = tmp_path / "per_tri6_shifted_raw.msh"
        stripped_shifted = tmp_path / "per_tri6_shifted.msh"
        gmsh.initialize()
        try:
            gmsh.option.setNumber("General.Terminal", 0)
            gmsh.open(clean_res.msh_path)
            w_box = rve.rve_dims[0]
            corners, mids = set(), set()
            for _, stag in gmsh.model.getEntities(2):
                _, en = gmsh.model.mesh.getElementsByType(9, int(stag))
                if len(en) > 0:
                    c = np.asarray(en, dtype=np.int64).reshape(-1, 6)
                    corners.update(int(x) for x in c[:, :3].ravel())
                    mids.update(int(x) for x in c[:, 3:].ravel())
            moved = False
            for m_nt in sorted(mids - corners):
                xyz, _, _, _ = gmsh.model.mesh.getNode(m_nt)
                if abs(xyz[0] - w_box) < 1e-7:
                    gmsh.model.mesh.setNode(m_nt, [xyz[0], xyz[1] + 0.02, xyz[2]], [])
                    moved = True
                    break
            assert moved
            gmsh.option.setNumber("Mesh.Binary", 0)
            gmsh.write(str(raw_shifted))
        finally:
            if gmsh.isInitialized():
                gmsh.finalize()

        _strip_msh_periodic_section(raw_shifted, stripped_shifted)
        rep_bad = verify_2d_mesh(str(stripped_shifted), rve.boundaries, check_periodicity=True)
        assert not rep_bad.passed
        assert not rep_bad.periodicity_passed

    def test_3d_verifier_catches_inverted_tet10_hex8_bad_periodicity_and_midnode_disconnect(
        self, tmp_path: Path
    ):
        dom3 = BoxDomain3D(dims=(1.0, 1.0, 1.0), boundary_type=BoundaryType.PERIODIC)

        # (1) Inverted quadratic tet10 (mid-edge node pushed across opposite face)
        tet10_inv_msh = tmp_path / "inv_tet10.msh"
        gmsh.initialize()
        try:
            gmsh.option.setNumber("General.Terminal", 0)
            gmsh.model.add("inv_tet10")
            box = gmsh.model.occ.addBox(0, 0, 0, 1, 1, 1)
            gmsh.model.occ.synchronize()
            pg = gmsh.model.addPhysicalGroup(3, [box])
            gmsh.model.setPhysicalName(3, pg, "Matrix")
            gmsh.option.setNumber("Mesh.MeshSizeMax", 0.65)
            gmsh.model.mesh.generate(3)
            gmsh.model.mesh.setOrder(2)
            _, enodes = gmsh.model.mesh.getElementsByType(11)
            conn = np.asarray(enodes, dtype=np.int64).reshape(-1, 10)
            row = conn[0]
            c0 = np.asarray(gmsh.model.mesh.getNode(int(row[0]))[0])
            c1 = np.asarray(gmsh.model.mesh.getNode(int(row[1]))[0])
            c2 = np.asarray(gmsh.model.mesh.getNode(int(row[2]))[0])
            mid01 = int(row[4])
            _, p_m, _, _ = gmsh.model.mesh.getNode(mid01)
            gmsh.model.mesh.setNode(
                mid01, (c2 + 2.0 * (c2 - 0.5 * (c0 + c1))).tolist(), list(p_m)
            )
            gmsh.option.setNumber("Mesh.Binary", 0)
            gmsh.write(str(tet10_inv_msh))
        finally:
            if gmsh.isInitialized():
                gmsh.finalize()

        rep_t10 = verify_3d_volume_mesh(str(tet10_inv_msh), dom3, check_periodicity=False)
        assert not rep_t10.passed
        assert rep_t10.inverted_element_count > 0
        assert rep_t10.min_jacobian <= 0.0

        # (2) Structured hex8 cube: clean vs broken periodic node shift vs inverted hex8
        hex8_clean = tmp_path / "hex8_clean.msh"
        hex8_badper = tmp_path / "hex8_badper.msh"
        hex8_inv = tmp_path / "hex8_inv.msh"
        gmsh.initialize()
        try:
            gmsh.option.setNumber("General.Terminal", 0)
            gmsh.model.add("hex8_cube")
            f2d = gmsh.model.occ.addRectangle(0, 0, 0, 1, 1)
            gmsh.model.occ.synchronize()
            gmsh.model.mesh.setTransfiniteSurface(f2d)
            gmsh.model.mesh.setRecombine(2, f2d)
            ext = gmsh.model.occ.extrude([(2, f2d)], 0, 0, 1, numElements=[2], recombine=True)
            gmsh.model.occ.synchronize()
            vols = [dt[1] for dt in ext if dt[0] == 3]
            pg = gmsh.model.addPhysicalGroup(3, vols)
            gmsh.model.setPhysicalName(3, pg, "Matrix")
            gmsh.option.setNumber("Mesh.MeshSizeMin", 0.5)
            gmsh.option.setNumber("Mesh.MeshSizeMax", 0.5)
            gmsh.model.mesh.generate(3)
            gmsh.option.setNumber("Mesh.Binary", 0)
            gmsh.write(str(hex8_clean))

            ntags, coords_flat, _ = gmsh.model.mesh.getNodes()
            coords = np.asarray(coords_flat, dtype=np.float64).reshape(-1, 3)
            saved_node = None
            for nt, xyz in zip(ntags, coords):
                if abs(xyz[0] - 1.0) < 1e-9 and 0.1 < xyz[1] < 0.9 and 0.1 < xyz[2] < 0.9:
                    saved_node = (int(nt), xyz.copy())
                    gmsh.model.mesh.setNode(int(nt), [1.0, xyz[1] + 0.05, xyz[2]], [])
                    break
            assert saved_node is not None
            gmsh.write(str(hex8_badper))

            gmsh.model.mesh.setNode(saved_node[0], saved_node[1].tolist(), [])
            _, enodes_h = gmsh.model.mesh.getElementsByType(5)
            conn_h = np.asarray(enodes_h, dtype=np.int64).reshape(-1, 8)
            n0 = int(conn_h[0, 0])
            c6 = np.asarray(gmsh.model.mesh.getNode(int(conn_h[0, 6]))[0])
            c0_orig = np.asarray(gmsh.model.mesh.getNode(n0)[0])
            gmsh.model.mesh.setNode(n0, (c6 + 0.8 * (c6 - c0_orig)).tolist(), [])
            gmsh.write(str(hex8_inv))
        finally:
            if gmsh.isInitialized():
                gmsh.finalize()

        assert verify_3d_volume_mesh(str(hex8_clean), dom3, check_periodicity=True).passed
        rep_bp = verify_3d_volume_mesh(str(hex8_badper), dom3, check_periodicity=True)
        assert not rep_bp.passed and not rep_bp.periodicity_passed
        rep_hi = verify_3d_volume_mesh(str(hex8_inv), dom3, check_periodicity=False)
        assert not rep_hi.passed and rep_hi.inverted_element_count > 0 and rep_hi.min_jacobian <= 0.0


class TestCombinedControlsStress2DAnd3D:
    """Simultaneous `element_order=2` + `recombine=True` + `proximity_sizing=True` +
    `curvature_sizing=True` + `grading_sizing=True` across periodic 2D and 3D RVEs.
    """

    def test_2d_combined_quadratic_recombined_local_sizing_stress(self, tmp_path: Path):
        descs = [
            ParticleShapeDescriptor2D(
                equivalent_radius=0.9, aspect_ratio=1.35, roughness=0.22, angularity=0.26, seed=11
            ),
            ParticleShapeDescriptor2D(
                equivalent_radius=0.85,
                aspect_ratio=1.25,
                roughness=0.18,
                angularity=0.22,
                is_polygonal=True,
                corner_radius=0.08,
                seed=22,
            ),
        ]
        irr_rve = IrregularParticleRVE2D()
        irr_rve.initialize_rectangle_rve(
            num_particles=2,
            vf=0.26,
            boundary_type=BoundaryType.PERIODIC,
            shape_descriptors=descs,
            seed=42,
        )
        irr_rve.solve(min_distance=0.14, seed=42)
        irr_rve.insert_pores(num_pores=1, void_vf=0.03, min_distance=0.12, seed=77)

        for serendipity, expected_et in ((False, (10,)), (True, (16,))):
            ctrl = MeshControls(
                element_order=2,
                serendipity=serendipity,
                recombine=True,
                mesh_size=0.80,
                proximity_sizing=True,
                min_gap_elements=3,
                curvature_sizing=True,
                elements_per_2pi=20.0,
                grading_sizing=True,
                interface_size=0.32,
                void_size=0.28,
                matrix_size=0.80,
                transition_dist_max=0.60,
            )
            tag = "quad8" if serendipity else "quad9"
            res = irr_rve.create_mesh(
                mesh_name=str(tmp_path / f"irr2d_{tag}"),
                mesh_controls=ctrl,
                check_periodicity=True,
                interface_group=True,
                void_boundary_group=True,
            )
            assert res.element_types == expected_et
            assert res.inverted_element_count == 0 and res.min_jacobian > 0.0
            assert res.conformal_interface and res.periodicity_passed

            # Verify raw `$Nodes` on disk without `$Periodic` section relocation
            raw_msh = tmp_path / f"irr2d_{tag}_noper.msh"
            _strip_msh_periodic_section(Path(res.msh_path), raw_msh)
            rep = verify_2d_mesh(
                str(raw_msh), irr_rve.boundaries, check_periodicity=True, has_voids=True
            )
            assert rep.passed and rep.conformal_interface and rep.periodicity_passed
            assert rep.element_types == expected_et
            assert max(rep.periodic_max_discrepancies.values()) <= 1e-10

        # Periodic hexagonal VoidPackingRVE2D with combined `quad9` controls
        void_rve = VoidPackingRVE2D()
        void_rve.initialize_hexagonal_rve(
            num_voids=2, void_vf=0.12, boundary_type=BoundaryType.PERIODIC, seed=19
        )
        void_rve.solve(min_distance=0.15, seed=19)
        res_v = void_rve.create_mesh(
            mesh_name=str(tmp_path / "void2d_hex_q9"),
            mesh_controls=MeshControls(
                element_order=2,
                serendipity=False,
                recombine=True,
                mesh_size=0.85,
                proximity_sizing=True,
                curvature_sizing=True,
                elements_per_2pi=20.0,
                grading_sizing=True,
                void_size=0.30,
                matrix_size=0.85,
                size_gradation=1.4,
            ),
            check_periodicity=True,
        )
        rep_v = verify_2d_mesh(
            res_v.msh_path, void_rve.boundaries, check_periodicity=True, has_voids=True
        )
        assert rep_v.passed and rep_v.conformal_interface and rep_v.periodicity_passed
        assert rep_v.element_types == (10,)

    def test_3d_combined_quadratic_hex_local_sizing_stress(self, tmp_path: Path):
        # (1) Periodic DeformableCylinderRVE3D with hex27 (serendipity=False)
        cyl_rve = DeformableCylinderRVE3D()
        cyl_rve.initialize_box_rve(
            num_fibers=1,
            vf=0.12,
            avg_diam=2.0,
            aspect_ratios=(1.0, 1.0, 1.15),
            continuous=True,
            boundary_type=BoundaryType.PERIODIC,
            misalignment_std_deg=3.5,
            seed=29,
        )
        cyl_rve.solve(min_spacing_ratio=0.08, rigid_mobility=0.25)
        res_c = cyl_rve.create_mesh(
            mesh_name=str(tmp_path / "cyl3d_hex27"),
            mesh_controls=MeshControls(
                element_order=2,
                serendipity=False,
                recombine=True,
                mesh_size=1.60,
                proximity_sizing=True,
                min_gap_elements=2,
                curvature_sizing=True,
                elements_per_2pi=14.0,
                grading_sizing=True,
                interface_size=1.10,
                matrix_size=1.60,
            ),
            check_periodicity=True,
            surface_groups=True,
            interface_group=True,
        )
        rep_c = verify_3d_volume_mesh(res_c.msh_path, cyl_rve.domain, check_periodicity=True)
        min_det_c, inv_c, ets_c = _independent_3d_gauss4_min_det(res_c.msh_path)
        assert rep_c.passed and rep_c.conformal_interface and rep_c.periodicity_passed
        assert ets_c == (12,) and inv_c == 0 and min_det_c > 0.0

        # (2) Periodic RigidNURBSPackingRVE3D with hex20 (serendipity=True)
        nurbs_rve = RigidNURBSPackingRVE3D()
        nurbs_rve.initialize_box_rve(
            num_particles=1,
            vf=0.10,
            boundary_type=BoundaryType.PERIODIC,
            shape_descriptors=[
                ParticleShapeDescriptor(
                    equivalent_radius=1.0,
                    aspect_ratios=(1.25, 1.0, 0.85),
                    roughness=0.16,
                    angularity=0.22,
                    seed=101,
                )
            ],
            seed=15,
        )
        res_n = nurbs_rve.create_mesh(
            mesh_name=str(tmp_path / "nurbs3d_hex20"),
            mesh_controls=MeshControls(
                element_order=2,
                serendipity=True,
                recombine=True,
                mesh_size=1.65,
                proximity_sizing=True,
                min_gap_elements=2,
                curvature_sizing=True,
                elements_per_2pi=14.0,
                grading_sizing=True,
                interface_size=1.10,
                matrix_size=1.65,
            ),
            check_periodicity=True,
        )
        rep_n = verify_3d_volume_mesh(res_n.msh_path, nurbs_rve.domain, check_periodicity=True)
        min_det_n, inv_n, ets_n = _independent_3d_gauss4_min_det(res_n.msh_path)
        assert rep_n.passed and rep_n.conformal_interface and rep_n.periodicity_passed
        assert ets_n == (17,) and inv_n == 0 and min_det_n > 0.0

        # (3) Periodic VoidPackingRVE3D with hex20 (serendipity=True)
        void3_rve = VoidPackingRVE3D()
        void3_rve.initialize_box_rve(
            num_voids=1,
            void_vf=0.09,
            boundary_type=BoundaryType.PERIODIC,
            shape_descriptors=[
                VoidShapeDescriptor.spherical_pore(equivalent_radius=1.0, roughness=0.12, seed=301)
            ],
            seed=31,
        )
        res_v3 = void3_rve.create_mesh(
            mesh_name=str(tmp_path / "void3d_hex20"),
            mesh_controls=MeshControls(
                element_order=2,
                serendipity=True,
                recombine=True,
                mesh_size=1.65,
                proximity_sizing=True,
                curvature_sizing=True,
                elements_per_2pi=14.0,
                grading_sizing=True,
                void_size=1.10,
                matrix_size=1.65,
            ),
            check_periodicity=True,
            void_surface_group=True,
        )
        rep_v3 = verify_3d_volume_mesh(
            res_v3.msh_path, void3_rve.domain, check_periodicity=True, has_voids=True
        )
        min_det_v3, inv_v3, ets_v3 = _independent_3d_gauss4_min_det(res_v3.msh_path)
        assert rep_v3.passed and rep_v3.conformal_interface and rep_v3.periodicity_passed
        assert ets_v3 == (17,) and inv_v3 == 0 and min_det_v3 > 0.0
        assert rep_v3.void_surface_face_count > 0


class TestConvergenceEvaluatorAdversarialR2:
    """Adversarial edge cases for `evaluate_convergence_metrics` and `run_mesh_convergence`."""

    @pytest.mark.parametrize("f_star", [3.75, 0.0, -4.25])
    @pytest.mark.parametrize("c_coeff", [1.8, -1.8])
    @pytest.mark.parametrize("p_true", [0.15, 1.35, 2.0, 5.5])
    def test_nonuniform_ratios_zero_and_negative_limits_and_both_signs(
        self, f_star: float, c_coeff: float, p_true: float
    ):
        # Scrambled non-uniform mesh sizes -> must canonicalize to (0.5, 0.31, 0.17, 0.08)
        h_scrambled = [0.08, 0.31, 0.50, 0.17]
        vals = [f_star - c_coeff * (h**p_true) for h in h_scrambled]
        m = evaluate_convergence_metrics(h_scrambled, vals, name="qoi")

        assert m.h_values == (0.50, 0.31, 0.17, 0.08)
        assert m.convergence_regime == "monotonic_converging"
        assert m.observed_order is not None and math.isclose(
            m.observed_order, p_true, rel_tol=1e-9, abs_tol=1e-9
        )
        assert m.regression_order is not None and math.isclose(
            m.regression_order, p_true, rel_tol=1e-8, abs_tol=1e-8
        )
        assert m.richardson_extrapolated is not None and math.isclose(
            m.richardson_extrapolated, f_star, rel_tol=1e-9, abs_tol=1e-10
        )
        assert m.asymptotic_ratio is not None and math.isclose(
            m.asymptotic_ratio, 1.0, rel_tol=1e-9
        )

    def test_oscillatory_divergent_log_border_and_two_level_sequences(self):
        hs = [0.50, 0.31, 0.17, 0.08]

        # Oscillatory alternating signs (without and with assumed_order)
        vals_osc = [1.0 + ((-1) ** i) * (h**2) for i, h in enumerate(hs)]
        m_osc = evaluate_convergence_metrics(hs, vals_osc, name="osc")
        assert m_osc.convergence_regime == "oscillatory"
        assert m_osc.observed_order is None and m_osc.richardson_extrapolated is None
        m_osc_a = evaluate_convergence_metrics(hs, vals_osc, name="osc_a", assumed_order=2.0)
        assert m_osc_a.convergence_regime == "oscillatory"
        assert m_osc_a.gci_fine is not None and m_osc_a.gci_fine > 0.0

        # Divergent algebraic (p < 0) and logarithmic border (-ln(h) -> p -> 0+)
        vals_div = [1.0 + 0.1 * (h**-0.5) for h in hs]
        m_div = evaluate_convergence_metrics(hs, vals_div, name="div")
        assert m_div.convergence_regime == "divergent"
        assert m_div.observed_order is None and m_div.richardson_extrapolated is None
        assert m_div.regression_order is not None and m_div.regression_order < 0.0

        vals_log = [1.0 - math.log(h) for h in hs]
        m_log = evaluate_convergence_metrics(hs, vals_log, name="log_div")
        assert m_log.convergence_regime == "divergent"

        # 2-level sequence (without and with assumed_order)
        m2 = evaluate_convergence_metrics([0.4, 0.2], [1.0 + 0.16, 1.0 + 0.04], name="two")
        assert m2.convergence_regime == "insufficient_levels"
        assert m2.richardson_extrapolated is None
        m2_a = evaluate_convergence_metrics(
            [0.4, 0.2], [1.0 + 0.16, 1.0 + 0.04], name="two_a", assumed_order=2.0
        )
        assert m2_a.convergence_regime == "insufficient_levels"
        assert m2_a.richardson_extrapolated is not None and math.isclose(
            m2_a.richardson_extrapolated, 1.0, abs_tol=1e-12
        )

    def test_custom_mesh_builder_callable_and_effective_h_source(self, tmp_path: Path):
        rve = IrregularParticleRVE2D()
        rve.initialize_rectangle_rve(num_particles=2, vf=0.24, seed=7)
        rve.solve(min_distance=0.12, seed=7)

        calls: List[Tuple[int, float, float | None]] = []

        def _builder(level_idx: int, h: float, mesh_name: str, controls: MeshControls):
            calls.append((level_idx, h, controls.mesh_size if controls else None))
            return rve.create_mesh(
                mesh_name=mesh_name, mesh_controls=controls, check_periodicity=True
            )

        conv = run_mesh_convergence(
            _builder,
            mesh_sizes=[0.42, 0.90, 0.62],
            output_dir=tmp_path / "custom_builder_conv",
            mesh_prefix="cb",
            dimension=2,
            mesh_controls=MeshControls(element_order=1, element_type="tri"),
            h_source="effective",
            callback=lambda lvl: {
                "eff_zero_lim": -2.5 * (lvl.effective_h**1.8),
                "eff_neg_lim": -3.0 + 1.4 * (lvl.effective_h**2.2),
            },
        )
        assert [lvl.nominal_h for lvl in conv.levels] == [0.90, 0.62, 0.42]
        assert len(calls) == 3
        mz = conv.qoi_metrics["eff_zero_lim"]
        mn = conv.qoi_metrics["eff_neg_lim"]
        assert math.isclose(mz.observed_order, 1.8, rel_tol=1e-9)
        assert math.isclose(mz.richardson_extrapolated, 0.0, abs_tol=1e-11)
        assert math.isclose(mn.observed_order, 2.2, rel_tol=1e-9)
        assert math.isclose(mn.richardson_extrapolated, -3.0, abs_tol=1e-11)


class TestDocsCodeBlocksAndReadmeGuardrailsR4:
    """Verify all Markdown Python code blocks parse cleanly and README guardrails hold."""

    def test_all_markdown_python_blocks_parse_and_readme_3d_block_count_invariant(self):
        missing = [s for s in fiber_matrix.__all__ if not hasattr(fiber_matrix, s)]
        assert not missing

        md_files = [
            REPO_ROOT / "README.md",
            REPO_ROOT / "examples" / "README.md",
            *sorted((REPO_ROOT / "docs").rglob("*.md")),
        ]
        for md_path in md_files:
            txt = md_path.read_text(encoding="utf-8")
            for idx, blk in enumerate(re.findall(r"```python\n(.*?)```", txt, flags=re.DOTALL)):
                ast.parse(blk, filename=f"{md_path.relative_to(REPO_ROOT)}:block_{idx}")

        readme_txt = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        readme_blocks = re.findall(r"```python\n(.*?)```", readme_txt, flags=re.DOTALL)
        three_d_tokens = (
            "DeformableCylinderRVE3D",
            "RigidNURBSPackingRVE3D",
            "VoidPackingRVE3D",
        )
        matched_3d = sum(
            1 for blk in readme_blocks if any(tok in blk for tok in three_d_tokens)
        )
        assert matched_3d == 4
