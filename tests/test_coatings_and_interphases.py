"""Tests for R1 coatings / interphases across 2D, extruded 3D, and native 3D workflows."""

from __future__ import annotations

import math

import gmsh
import numpy as np
import pytest

from fiber_matrix import BoundaryType, FiberRVE
from fiber_matrix.generation.nurbs_collision import verify_nurbs_packing_independent
from fiber_matrix.generation.nurbs_packing_3d import RigidNURBSPackingRVE3D
from fiber_matrix.meshing.gmsh_mesher import GmshMesher
from fiber_matrix.meshing.gmsh_mesher_3d import GmshMesher3D
from fiber_matrix.meshing.gmsh_mesher_3d_packing import (
    DeformableCylinderMesher3D,
    RigidNURBSMesher3D,
    verify_3d_volume_mesh,
)
from fiber_matrix.models.boundary_3d import BoxDomain3D
from fiber_matrix.models.coating import (
    CoatingLayerSpec,
    CoatingSpec,
    offset_closed_nurbs_shape,
)
from fiber_matrix.models.cylinder_3d import DeformableCylinder3D
from fiber_matrix.models.nurbs_generator import (
    ParticleShapeDescriptor,
    generate_nerds_nurbs_particle,
)
from fiber_matrix.models.rigid_particle_3d import RigidNURBSParticle3D
from fiber_matrix.models.void_3d import PrismDomain3D


def _compute_2d_mesh_group_areas_and_quality(msh_path: str):
    """Reload a 2D .msh file and return (areas_by_group, min_tri_area, inverted_count)."""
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

        areas = {}
        min_area = math.inf
        inverted = 0
        for dim, tag in gmsh.model.getPhysicalGroups(2):
            name = gmsh.model.getPhysicalName(dim, tag)
            total = 0.0
            for ent in gmsh.model.getEntitiesForPhysicalGroup(dim, tag):
                etypes, _, node_tags_list = gmsh.model.mesh.getElements(2, ent)
                for etype, nt in zip(etypes, node_tags_list):
                    if int(etype) != 2 or len(nt) == 0:
                        continue
                    tris = np.searchsorted(ntags_s, np.asarray(nt, dtype=np.int64).reshape(-1, 3))
                    p0 = coords_s[tris[:, 0]]
                    p1 = coords_s[tris[:, 1]]
                    p2 = coords_s[tris[:, 2]]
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


def _compute_3d_prism_group_volumes_and_quality(msh_path: str):
    """Reload a 3D prism/tet .msh file and return (vols_by_group, inverted_count)."""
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

        def _tet_vol(p0, p1, p2, p3):
            return np.einsum("ij,ij->i", p1 - p0, np.cross(p2 - p0, p3 - p0)) / 6.0

        vols = {}
        inverted = 0
        for dim, tag in gmsh.model.getPhysicalGroups(3):
            name = gmsh.model.getPhysicalName(dim, tag)
            total = 0.0
            for ent in gmsh.model.getEntitiesForPhysicalGroup(3, tag):
                etypes, _, node_tags_list = gmsh.model.mesh.getElements(3, ent)
                for etype, nt in zip(etypes, node_tags_list):
                    if len(nt) == 0:
                        continue
                    iet = int(etype)
                    if iet == 4:
                        conn = np.searchsorted(ntags_s, np.asarray(nt, dtype=np.int64).reshape(-1, 4))
                        v = _tet_vol(
                            coords_s[conn[:, 0]],
                            coords_s[conn[:, 1]],
                            coords_s[conn[:, 2]],
                            coords_s[conn[:, 3]],
                        )
                    elif iet == 6:
                        conn = np.searchsorted(ntags_s, np.asarray(nt, dtype=np.int64).reshape(-1, 6))
                        p = [coords_s[conn[:, k]] for k in range(6)]
                        v = (
                            _tet_vol(p[0], p[1], p[2], p[3])
                            + _tet_vol(p[1], p[2], p[3], p[4])
                            + _tet_vol(p[2], p[3], p[4], p[5])
                        )
                    else:
                        continue
                    total += float(np.sum(v))
                    inverted += int(np.sum(v <= 0.0))
            vols[name] = total
        return vols, inverted
    finally:
        if gmsh.isInitialized():
            gmsh.finalize()


class TestCoatingDataModelAndNURBSOffset:
    def test_coating_spec_validation_and_properties(self):
        c1 = CoatingSpec.uniform(0.15, offset=(0.03, -0.02), radial_elements=3)
        assert c1.num_layers == 1
        assert math.isclose(c1.total_thickness, 0.15)
        assert c1.cumulative_thicknesses == (0.15,)
        assert c1.cumulative_offsets == ((0.03, -0.02),)
        assert c1.layer_group_names() == ("Interphase",)
        assert math.isclose(c1.max_outer_extent_increase, 0.15 + math.hypot(0.03, -0.02))

        c_multi = CoatingSpec.multilayer(
            [0.08, 0.12],
            offsets=[(0.01, 0.0), (0.0, 0.02)],
            allow_coating_merge=True,
            radial_elements=2,
        )
        assert c_multi.num_layers == 2
        assert math.isclose(c_multi.total_thickness, 0.20)
        assert c_multi.cumulative_thicknesses == (0.08, 0.20)
        assert c_multi.cumulative_offsets == ((0.01, 0.0), (0.01, 0.02))
        assert c_multi.layer_group_names() == ("Interphase_1", "Interphase_2")

        c_comb = CoatingSpec.multilayer([0.08, 0.12], combine_layers_in_group=True)
        assert c_comb.layer_group_names() == ("Interphase", "Interphase")

        with pytest.raises(ValueError, match="thickness"):
            CoatingLayerSpec(thickness=0.0)
        with pytest.raises(ValueError, match="thickness"):
            CoatingLayerSpec(thickness=-0.1)
        with pytest.raises(ValueError, match="eccentric offset"):
            CoatingLayerSpec(thickness=0.1, offset=(0.1, 0.0))
        with pytest.raises(ValueError, match="reserved"):
            CoatingLayerSpec(thickness=0.1, name="Matrix")
        with pytest.raises(ValueError, match="at least one"):
            CoatingSpec(layers=())
        with pytest.raises(ValueError, match="radial_elements"):
            CoatingSpec.uniform(0.1, radial_elements=0)

    def test_offset_closed_nurbs_shape_sphere_irregular_and_foldover_rejection(self):
        # 1. Exact sphere radius & volume accuracy
        sphere = generate_nerds_nurbs_particle(
            ParticleShapeDescriptor(
                equivalent_radius=1.5,
                aspect_ratios=(1.0, 1.0, 1.0),
                roughness=0.0,
                angularity=0.0,
                seed=5,
            )
        )
        t = 0.18
        off_s = offset_closed_nurbs_shape(sphere, t)
        assert off_s.check_watertightness().is_watertight
        m_in = sphere.compute_shape_metrics()
        m_off = off_s.compute_shape_metrics()
        expected_vol = (4.0 / 3.0) * math.pi * ((1.5 + t) ** 3)
        assert abs(m_off.volume - expected_vol) / expected_vol < 0.01
        assert abs(m_off.equivalent_radius - (1.5 + t)) < 0.01
        assert np.all(off_s.surface.weights == 1.0)

        # 2. Irregular rational NERDS particle at thin (t/R = 0.03) and thicker (t/R = 0.12)
        part = generate_nerds_nurbs_particle(
            ParticleShapeDescriptor(
                equivalent_radius=1.0, roughness=0.22, angularity=0.45, seed=42
            )
        )
        for thickness in (0.03, 0.12):
            off_p = offset_closed_nurbs_shape(part, thickness)
            assert off_p.check_watertightness().is_watertight
            assert off_p.compute_shape_metrics().volume > part.compute_shape_metrics().volume

        # 3. Concave dimpled particle with excessive thickness -> foldover ValueError
        concave = generate_nerds_nurbs_particle(
            ParticleShapeDescriptor(
                equivalent_radius=1.0, roughness=0.35, angularity=0.50, seed=7
            )
        )
        with pytest.raises(ValueError):
            offset_closed_nurbs_shape(concave, 2.5)


class TestCoatings2DAndExtruded3D:
    def test_2d_single_thin_eccentric_and_multilayer_interphases(self, tmp_path):
        np.random.seed(21)
        rve = FiberRVE()
        rve.initialize_rectangle_rve(num_fibers=4, vf=0.22, avg_diam=4.0)
        rve.solve_fiber_locations(min_spacing_ratio=0.35)
        r_core = rve.fibers[0].radius  # 2.0
        Lx = float(np.linalg.norm(rve.boundaries[0].points[1] - rve.boundaries[0].points[0]))
        Ly = float(np.linalg.norm(rve.boundaries[1].points[1] - rve.boundaries[1].points[0]))
        rve_area = Lx * Ly

        # 1. Thin single-layer interphase (t / R = 0.04 in [0.02, 0.10])
        t_thin = 0.04 * r_core
        coat_thin = CoatingSpec.uniform(t_thin, radial_elements=2)
        p_thin = str(tmp_path / "coat2d_thin")
        GmshMesher(p_thin).create_mesh(
            rve.fibers,
            rve.boundaries,
            mesh_size_factor=0.6,
            check_periodicity=True,
            coating=coat_thin,
        )
        areas, min_a, inv = _compute_2d_mesh_group_areas_and_quality(p_thin + ".msh")
        assert inv == 0 and min_a > 0.0
        assert set(areas.keys()) == {"Matrix", "Fibers", "Interphase"}
        expected_inter_area = len(rve.fibers) * math.pi * ((r_core + t_thin) ** 2 - r_core**2)
        expected_vf = expected_inter_area / rve_area
        actual_vf = areas["Interphase"] / sum(areas.values())
        assert abs(actual_vf - expected_vf) / expected_vf < 0.05

        # 2. Eccentric offset coating (same exact analytical area pi*((R+t)^2 - R^2))
        t_ecc = 0.10 * r_core
        coat_ecc = CoatingSpec.uniform(t_ecc, offset=(0.04 * r_core, -0.02 * r_core), radial_elements=2)
        p_ecc = str(tmp_path / "coat2d_ecc")
        GmshMesher(p_ecc).create_mesh(
            rve.fibers,
            rve.boundaries,
            mesh_size_factor=0.6,
            check_periodicity=True,
            coating=coat_ecc,
        )
        areas_e, _, inv_e = _compute_2d_mesh_group_areas_and_quality(p_ecc + ".msh")
        assert inv_e == 0
        expected_ecc_area = len(rve.fibers) * math.pi * ((r_core + t_ecc) ** 2 - r_core**2)
        assert abs(areas_e["Interphase"] - expected_ecc_area) / expected_ecc_area < 0.05

        # 3. Multi-layer coating (Interphase_1, Interphase_2) + combine_layers_in_group=True
        t1, t2 = 0.05 * r_core, 0.07 * r_core
        coat_multi = CoatingSpec.multilayer([t1, t2], radial_elements=2)
        p_multi = str(tmp_path / "coat2d_multi")
        GmshMesher(p_multi).create_mesh(
            rve.fibers,
            rve.boundaries,
            mesh_size_factor=0.6,
            check_periodicity=True,
            coating=coat_multi,
        )
        areas_m, _, inv_m = _compute_2d_mesh_group_areas_and_quality(p_multi + ".msh")
        assert inv_m == 0
        assert set(areas_m.keys()) == {"Matrix", "Fibers", "Interphase_1", "Interphase_2"}
        exp_a1 = len(rve.fibers) * math.pi * ((r_core + t1) ** 2 - r_core**2)
        exp_a2 = len(rve.fibers) * math.pi * ((r_core + t1 + t2) ** 2 - (r_core + t1) ** 2)
        assert abs(areas_m["Interphase_1"] - exp_a1) / exp_a1 < 0.05
        assert abs(areas_m["Interphase_2"] - exp_a2) / exp_a2 < 0.05

        coat_comb = CoatingSpec.multilayer([t1, t2], combine_layers_in_group=True)
        p_comb = str(tmp_path / "coat2d_comb")
        GmshMesher(p_comb).create_mesh(
            rve.fibers,
            rve.boundaries,
            mesh_size_factor=0.6,
            check_periodicity=True,
            coating=coat_comb,
        )
        areas_c, _, inv_c = _compute_2d_mesh_group_areas_and_quality(p_comb + ".msh")
        assert inv_c == 0
        assert set(areas_c.keys()) == {"Matrix", "Fibers", "Interphase"}
        assert abs(areas_c["Interphase"] - (exp_a1 + exp_a2)) / (exp_a1 + exp_a2) < 0.05

    def test_2d_coalesced_coatings_allow_merge(self, tmp_path):
        rve = FiberRVE()
        rve.initialize_rectangle_rve(num_fibers=2, vf=0.20, avg_diam=2.0)
        L = float(np.linalg.norm(rve.boundaries[0].points[1] - rve.boundaries[0].points[0]))
        # Place two close fibers (gap = 0.25) with coating thickness = 0.25 -> shells overlap & merge
        rve.place_initial_fibers(
            specified_fiber_centers=[[0.5 * L - 1.125, 0.5 * L], [0.5 * L + 1.125, 0.5 * L]]
        )
        r = rve.fibers[0].radius  # 1.0
        coat = CoatingSpec.uniform(0.25, allow_coating_merge=True, radial_elements=2)
        prefix = str(tmp_path / "coat2d_merge")
        GmshMesher(prefix).create_mesh(
            rve.fibers,
            rve.boundaries,
            mesh_size_factor=0.45,
            check_periodicity=True,
            coating=coat,
        )
        areas, _, inv = _compute_2d_mesh_group_areas_and_quality(prefix + ".msh")
        assert inv == 0
        unmerged_sum = 2.0 * math.pi * ((r + 0.25) ** 2 - r**2)
        assert 0.5 * unmerged_sum < areas["Interphase"] < unmerged_sum * 0.98

    def test_extruded_3d_coated_tet_and_prism_meshes(self, tmp_path):
        np.random.seed(33)
        rve = FiberRVE()
        rve.initialize_rectangle_rve(num_fibers=3, vf=0.20, avg_diam=4.0)
        rve.solve_fiber_locations(min_spacing_ratio=0.30)
        r_core = rve.fibers[0].radius
        thickness = 2.5

        # 1. Thin interphase extruded 3D tetrahedral mesh verified with verify_3d_volume_mesh
        t_thin = 0.06 * r_core
        coat_single = CoatingSpec.uniform(t_thin, radial_elements=2)
        p_tet = str(tmp_path / "ext3d_coat_tet")
        GmshMesher3D(p_tet).create_mesh(
            rve.fibers,
            rve.boundaries,
            thickness=thickness,
            mesh_size_factor=0.8,
            z_layers=2,
            check_periodicity=True,
            periodic_z=True,
            surface_groups=True,
            recombine_prisms=False,
            coating=coat_single,
        )
        prism_dom = PrismDomain3D(rve.boundaries, thickness, periodic_z=True)
        q = verify_3d_volume_mesh(p_tet + ".msh", prism_dom, check_periodicity=True)
        assert q.passed is True
        assert q.inverted_element_count == 0
        assert q.periodicity_passed is True
        assert "Interphase" in q.phase_volumes
        exp_vol = len(rve.fibers) * math.pi * ((r_core + t_thin) ** 2 - r_core**2) * thickness
        assert abs(q.interphase_volume - exp_vol) / exp_vol < 0.05

        # 2. Multi-layer extruded 3D prism mesh (recombine_prisms=True)
        coat_multi = CoatingSpec.multilayer([0.05 * r_core, 0.07 * r_core], radial_elements=1)
        p_prism = str(tmp_path / "ext3d_coat_prism")
        GmshMesher3D(p_prism).create_mesh(
            rve.fibers,
            rve.boundaries,
            thickness=thickness,
            mesh_size_factor=0.9,
            z_layers=2,
            check_periodicity=True,
            periodic_z=True,
            recombine_prisms=True,
            coating=coat_multi,
        )
        vols, inv = _compute_3d_prism_group_volumes_and_quality(p_prism + ".msh")
        assert inv == 0
        assert set(vols.keys()) == {"Matrix", "Fibers", "Interphase_1", "Interphase_2"}
        assert vols["Interphase_1"] > 0.0 and vols["Interphase_2"] > 0.0


class TestNative3DCoatings:
    def test_curved_deformable_cylinders_single_multilayer_and_merged_coatings(self, tmp_path):
        # 1. Curved deflected continuous cylinder with single & multi-layer coaxial shells
        domain = BoxDomain3D((8.0, 8.0, 8.0), BoundaryType.PERIODIC)
        cyl_cont = DeformableCylinder3D(
            index=0,
            midpoint=np.array([4.0, 4.0, 4.0]),
            direction=np.array([0.0, 0.0, 1.0]),
            length=8.0,
            radius=0.8,
            continuous=True,
            waviness_amplitude_1=0.22,
            waviness_harmonics=1,
        )
        coat_multi = CoatingSpec.multilayer([0.06, 0.08], radial_elements=1)
        p_cont = str(tmp_path / "cyl3d_cont_multi")
        res = DeformableCylinderMesher3D(p_cont).create_mesh(
            [cyl_cont],
            domain,
            mesh_size_factor=0.75,
            check_periodicity=True,
            coating=coat_multi,
        )
        assert (3, "Interphase_1") in res.physical_groups
        assert (3, "Interphase_2") in res.physical_groups
        q = verify_3d_volume_mesh(res.msh_path, domain, check_periodicity=True)
        assert q.passed is True
        assert q.inverted_element_count == 0
        assert q.periodicity_passed is True
        assert q.interphase_volume > 0.0

        # 2. Finite chopped curved cylinder: open-ended coaxial sleeve matches analytical volume
        domain_fin = BoxDomain3D((8.0, 8.0, 8.0), BoundaryType.FINITE)
        cyl_chop = DeformableCylinder3D(
            index=0,
            midpoint=np.array([4.0, 4.0, 4.0]),
            direction=np.array([0.0, 0.0, 1.0]),
            length=4.5,
            radius=0.6,
            continuous=False,
        )
        cyl_chop.apply_point_load(2.25, np.array([0.02, 0.0, 0.0]))
        cyl_chop.solve_beam()
        assert cyl_chop.max_deflection() > 1e-3
        t_sleeve = 0.06  # t / R = 0.10
        coat_sleeve = CoatingSpec.uniform(t_sleeve, radial_elements=1)
        p_chop = str(tmp_path / "cyl3d_chop_sleeve")
        res_chop = DeformableCylinderMesher3D(p_chop).create_mesh(
            [cyl_chop],
            domain_fin,
            mesh_size_factor=0.7,
            coating=coat_sleeve,
        )
        q_chop = verify_3d_volume_mesh(res_chop.msh_path, domain_fin, check_periodicity=False)
        assert q_chop.passed is True
        assert q_chop.inverted_element_count == 0
        exp_sleeve_vol = math.pi * ((0.6 + t_sleeve) ** 2 - 0.6**2) * 4.5
        assert abs(q_chop.interphase_volume - exp_sleeve_vol) / exp_sleeve_vol < 0.05

        # 3. Merged coaxial coatings (allow_coating_merge=True) around two close curved fibers
        cyl_a = DeformableCylinder3D(
            index=0,
            midpoint=np.array([3.3, 4.0, 4.0]),
            direction=np.array([0.0, 0.0, 1.0]),
            length=8.0,
            radius=0.55,
            continuous=True,
            waviness_amplitude_1=0.12,
        )
        cyl_b = DeformableCylinder3D(
            index=1,
            midpoint=np.array([4.7, 4.0, 4.0]),
            direction=np.array([0.0, 0.0, 1.0]),
            length=8.0,
            radius=0.55,
            continuous=True,
            waviness_amplitude_1=0.12,
        )
        # Distance between centers = 1.4, core sum = 1.1 (gap=0.3), coating t=0.22 -> merge!
        coat_merge = CoatingSpec.uniform(0.22, allow_coating_merge=True, radial_elements=1)
        p_merge = str(tmp_path / "cyl3d_merged")
        res_m = DeformableCylinderMesher3D(p_merge).create_mesh(
            [cyl_a, cyl_b],
            domain,
            mesh_size_factor=0.75,
            check_periodicity=True,
            coating=coat_merge,
        )
        q_m = verify_3d_volume_mesh(res_m.msh_path, domain, check_periodicity=True)
        assert q_m.passed is True
        assert q_m.inverted_element_count == 0
        unmerged_sum = 2.0 * math.pi * ((0.55 + 0.22) ** 2 - 0.55**2) * 8.0
        assert 0.5 * unmerged_sum < q_m.interphase_volume < unmerged_sum * 0.98

    def test_nurbs_particles_non_overlapping_and_merged_coatings(self, tmp_path):
        # 1. Non-overlapping coated packing via RigidNURBSPackingRVE3D (allow_coating_merge=False)
        coat_no_merge = CoatingSpec.uniform(0.10, allow_coating_merge=False, radial_elements=1)
        rve = RigidNURBSPackingRVE3D()
        rve.initialize_box_rve(
            num_particles=2,
            box_dims=(6.5, 6.5, 6.5),
            equivalent_radius=0.85,
            roughness=0.16,
            angularity=0.30,
            boundary_type=BoundaryType.PERIODIC,
            seed=11,
            coating=coat_no_merge,
        )
        pack_res = rve.solve(min_spacing_ratio=0.04, iterations_max=400)
        assert pack_res.converged is True

        # Independently verify outer normal-offset shells do NOT overlap!
        coated_proxies = [
            RigidNURBSParticle3D(
                index=p.index,
                shape=offset_closed_nurbs_shape(p.shape, coat_no_merge.total_thickness),
                position=p.position,
                quaternion=p.quaternion,
            )
            for p in rve.particles
        ]
        indep_rep = verify_nurbs_packing_independent(
            coated_proxies, rve.domain, min_gap=0.0, tol=1e-2
        )
        assert indep_rep.passed is True
        assert indep_rep.min_clearance >= -1e-2

        # Mesh the non-overlapping coated NURBS RVE
        p_nm = str(tmp_path / "nurbs3d_non_overlapping")
        mesh_res = rve.create_mesh(
            mesh_name=p_nm,
            mesh_size_factor=0.65,
            check_periodicity=True,
        )
        assert (3, "Interphase") in mesh_res.physical_groups
        q_nm = verify_3d_volume_mesh(mesh_res.msh_path, rve.domain, check_periodicity=True)
        assert q_nm.passed is True
        assert q_nm.inverted_element_count == 0
        assert q_nm.periodicity_passed is True
        exp_inter_vol = sum(
            cp.shape.compute_shape_metrics().volume - p.shape.compute_shape_metrics().volume
            for p, cp in zip(rve.particles, coated_proxies)
        )
        assert abs(q_nm.interphase_volume - exp_inter_vol) / exp_inter_vol < 0.05

        # 2. Merged-interphase NURBS particles (allow_coating_merge=True)
        s0 = generate_nerds_nurbs_particle(
            ParticleShapeDescriptor(
                equivalent_radius=0.85,
                aspect_ratios=(1.0, 1.0, 1.0),
                roughness=0.10,
                angularity=0.20,
                seed=101,
            )
        )
        s1 = generate_nerds_nurbs_particle(
            ParticleShapeDescriptor(
                equivalent_radius=0.85,
                aspect_ratios=(1.0, 1.0, 1.0),
                roughness=0.10,
                angularity=0.20,
                seed=102,
            )
        )
        dom_m = BoxDomain3D((7.0, 7.0, 7.0), BoundaryType.FINITE)
        # Place cores with exact gap = 0.08 along X so cores stay strictly disjoint
        # while t=0.22 coatings overlap deeply (~0.36 overlap depth) and coalesce
        v0 = s0.tessellate(20, 28)[0]
        v1 = s1.tessellate(20, 28)[0]
        sep_x = float(np.max(v0[:, 0]) - np.min(v1[:, 0])) + 0.08
        p0 = RigidNURBSParticle3D(0, s0, np.array([3.5 - 0.5 * sep_x, 3.5, 3.5]))
        p1 = RigidNURBSParticle3D(1, s1, np.array([3.5 + 0.5 * sep_x, 3.5, 3.5]))
        coat_merge = CoatingSpec.uniform(0.22, allow_coating_merge=True, radial_elements=1)
        p_mg = str(tmp_path / "nurbs3d_merged")
        res_mg = RigidNURBSMesher3D(p_mg).create_mesh(
            [p0, p1],
            dom_m,
            mesh_size_factor=0.65,
            coating=coat_merge,
        )
        q_mg = verify_3d_volume_mesh(res_mg.msh_path, dom_m, check_periodicity=False)
        assert q_mg.passed is True
        assert q_mg.inverted_element_count == 0
        unmerged_inter = sum(
            offset_closed_nurbs_shape(p.shape, 0.22).compute_shape_metrics().volume
            - p.shape.compute_shape_metrics().volume
            for p in (p0, p1)
        )
        assert 0.5 * unmerged_inter < q_mg.interphase_volume < unmerged_inter * 0.98
