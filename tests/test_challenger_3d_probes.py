"""Adversarial boundary, multi-scale, widget-callback, and regression probes for 3D meshing & visualization.

Authored during Gate 2 empirical challenge to cover high-signal edge cases beyond
standard acceptance tests and pin reproducible bugs.
"""

from __future__ import annotations

import math
from pathlib import Path

import gmsh
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import pytest

from fiber_matrix import (
    BeamEndCondition,
    BoundaryType,
    BoxDomain3D,
    CylinderPackingRecorder3D,
    DeformableCylinder3D,
    DeformableCylinderMesher3D,
    DeformableCylinderRVE3D,
    NURBSPackingRecorder3D,
    ParticleShapeDescriptor,
    RigidNURBSMesher3D,
    RigidNURBSPackingRVE3D,
    RigidNURBSParticle3D,
    animate_cylinder_packing_3d,
    animate_nurbs_packing_3d,
    create_cylinder_viewer_3d,
    create_mesh_viewer_3d,
    create_nurbs_viewer_3d,
    draw_cylinders_3d,
    draw_mesh_3d,
    draw_nurbs_particles_3d,
    generate_nerds_nurbs_particle,
    load_3d_mesh_for_plotting,
    save_cylinders_figure_3d,
    save_mesh_figure_3d,
    save_nurbs_figure_3d,
    verify_3d_volume_mesh,
)


@pytest.fixture(autouse=True)
def _close_mpl_figures():
    yield
    plt.close("all")


def _parse_vtk_points(vtk_path: str) -> np.ndarray:
    """Parse ASCII legacy VTK POINTS coordinates directly."""
    lines = Path(vtk_path).read_text(encoding="utf-8", errors="replace").splitlines()
    for idx, line in enumerate(lines):
        if line.strip().upper().startswith("POINTS "):
            n_pts = int(line.split()[1])
            coords: list[float] = []
            cursor = idx + 1
            while len(coords) < 3 * n_pts and cursor < len(lines):
                coords.extend(float(x) for x in lines[cursor].split())
                cursor += 1
            return np.asarray(coords[: 3 * n_pts], dtype=np.float64).reshape(-1, 3)
    raise ValueError(f"No POINTS section found in {vtk_path}")


def _parse_msh_periodic_affines(msh_path: str) -> list[tuple[int, int, int, np.ndarray]]:
    """Parse ASCII MSH 4.1 $Periodic affine matrices directly."""
    text = Path(msh_path).read_text(encoding="utf-8")
    i0 = text.find("$Periodic\n")
    if i0 == -1:
        return []
    i1 = text.find("$EndPeriodic", i0)
    lines = text[i0 + len("$Periodic\n") : i1].splitlines()
    num_links = int(lines[0].strip())
    cursor = 1
    links = []
    for _ in range(num_links):
        dim, tag, master = (int(x) for x in lines[cursor].split())
        cursor += 1
        aff_parts = lines[cursor].split()
        assert aff_parts[0] == "16"
        aff = np.array([float(x) for x in aff_parts[1:]], dtype=np.float64).reshape(4, 4)
        cursor += 1
        n_corr = int(lines[cursor].strip())
        cursor += 1 + n_corr
        links.append((dim, tag, master, aff))
    return links


def _make_bent_cylinder(
    index: int,
    midpoint,
    direction,
    length: float,
    radius: float,
    load_force,
    youngs_modulus: float = 15.0,
    num_elements: int = 8,
) -> DeformableCylinder3D:
    cyl = DeformableCylinder3D(
        index=index,
        midpoint=midpoint,
        direction=direction,
        length=length,
        radius=radius,
        youngs_modulus=youngs_modulus,
        end_condition=BeamEndCondition.SIMPLY_SUPPORTED,
        num_elements=num_elements,
    )
    cyl.apply_point_load(0.5 * length, load_force)
    cyl.solve_beam()
    return cyl


# ---------------------------------------------------------------------------
# 1. 3D Meshing Adversarial & Boundary Probes
# ---------------------------------------------------------------------------


class TestMeshing3DAdversarialProbes:
    def test_corner_straddling_bent_cylinder_8_octants(self, tmp_path):
        domain = BoxDomain3D((5.0, 5.0, 5.0), boundary_type=BoundaryType.PERIODIC)
        direction = np.array([1.0, 1.0, 1.0], dtype=np.float64) / math.sqrt(3.0)
        cyl = _make_bent_cylinder(
            index=0,
            midpoint=[0.05, 0.05, 0.05],
            direction=direction,
            length=3.2,
            radius=0.65,
            load_force=(0.15, -0.10, 0.05),
            youngs_modulus=15.0,
            num_elements=8,
        )
        assert cyl.max_deflection() > 1e-3

        res = DeformableCylinderMesher3D(str(tmp_path / "corner_cyl")).create_mesh(
            [cyl],
            domain,
            mesh_size_factor=0.7,
            check_periodicity=True,
            surface_groups=True,
            composite_surface_groups=True,
            interface_group=True,
            anchor_node_groups=True,
        )
        report = verify_3d_volume_mesh(res.msh_path, domain, check_periodicity=True)
        assert report.passed is True
        assert report.inverted_element_count == 0
        assert report.min_element_volume > 0.0
        assert report.conformal_interface is True
        assert report.non_conformal_internal_face_count == 0
        assert report.shared_interface_face_count > 0
        assert report.periodicity_passed is True
        assert res.periodic_axes_enforced == (True, True, True)

        expected_vol = math.pi * (cyl.radius ** 2) * cyl.length
        assert math.isclose(report.inclusion_volume, expected_vol, rel_tol=0.03)

        gmsh.initialize()
        try:
            gmsh.option.setNumber("General.Terminal", 0)
            gmsh.open(res.msh_path)
            fib_pg = [
                tag
                for _, tag in gmsh.model.getPhysicalGroups(3)
                if gmsh.model.getPhysicalName(3, tag) == "Fibers"
            ]
            assert len(fib_pg) == 1
            assert len(gmsh.model.getEntitiesForPhysicalGroup(3, fib_pg[0])) == 8
        finally:
            gmsh.finalize()

    def test_corner_straddling_irregular_nurbs_8_octants(self, tmp_path):
        domain = BoxDomain3D((5.0, 5.0, 5.0), boundary_type=BoundaryType.PERIODIC)
        shape = generate_nerds_nurbs_particle(
            ParticleShapeDescriptor(
                equivalent_radius=0.95, roughness=0.22, angularity=0.45, seed=777
            )
        )
        q = np.array([0.85, 0.3, -0.25, 0.35], dtype=np.float64)
        q /= np.linalg.norm(q)
        particle = RigidNURBSParticle3D(
            index=0, shape=shape, position=np.array([0.04, 0.04, 0.04]), quaternion=q
        )

        res = RigidNURBSMesher3D(str(tmp_path / "corner_nurbs")).create_mesh(
            [particle],
            domain,
            mesh_size_factor=0.7,
            check_periodicity=True,
            surface_groups=True,
            composite_surface_groups=True,
            interface_group=True,
            anchor_node_groups=True,
        )
        report = verify_3d_volume_mesh(res.msh_path, domain, check_periodicity=True)
        assert report.passed is True
        assert report.inverted_element_count == 0
        assert report.conformal_interface is True
        assert report.periodicity_passed is True
        assert res.periodic_axes_enforced == (True, True, True)

        expected_vol = shape.compute_shape_metrics().volume
        assert math.isclose(report.inclusion_volume, expected_vol, rel_tol=0.05)

        gmsh.initialize()
        try:
            gmsh.option.setNumber("General.Terminal", 0)
            gmsh.open(res.msh_path)
            part_pg = [
                tag
                for _, tag in gmsh.model.getPhysicalGroups(3)
                if gmsh.model.getPhysicalName(3, tag) == "Particles"
            ]
            assert len(part_pg) == 1
            assert len(gmsh.model.getEntitiesForPhysicalGroup(3, part_pg[0])) == 8
        finally:
            gmsh.finalize()

    @pytest.mark.parametrize(
        "L,origin",
        [
            (2e-6, (0.0, 0.0, 0.0)),
            (2e-6, (500.0, -250.0, 100.0)),
            (1e3, (500.0, -250.0, 100.0)),
        ],
    )
    @pytest.mark.parametrize("mode", ["cylinder", "nurbs"])
    def test_multiscale_and_large_origin_msh_vtk_and_periodic_affines(
        self, tmp_path, L, origin, mode
    ):
        domain = BoxDomain3D((L, L, L), boundary_type=BoundaryType.PERIODIC, origin=origin)
        o = np.asarray(origin, dtype=np.float64)
        prefix = str(tmp_path / f"ms_{mode}_{L:.0e}_{int(origin[0])}")

        if mode == "cylinder":
            cyl = _make_bent_cylinder(
                index=0,
                midpoint=o + np.array([0.08 * L, 0.5 * L, 0.5 * L]),
                direction=[0.05, 0.0, 0.9987],
                length=0.65 * L,
                radius=0.10 * L,
                load_force=(1e-4 * (L ** 2), 5e-5 * (L ** 2), 0.0),
                youngs_modulus=1.0,
                num_elements=6,
            )
            expected_inc_vol = math.pi * (cyl.radius ** 2) * cyl.length
            res = DeformableCylinderMesher3D(prefix).create_mesh(
                [cyl],
                domain,
                mesh_size_factor=0.25 * L,
                check_periodicity=True,
                surface_groups=True,
                anchor_node_groups=True,
            )
        else:
            shape = generate_nerds_nurbs_particle(
                ParticleShapeDescriptor(
                    equivalent_radius=0.18 * L, roughness=0.18, angularity=0.35, seed=55
                )
            )
            part = RigidNURBSParticle3D(
                index=0, shape=shape, position=o + np.array([0.05 * L, 0.5 * L, 0.5 * L])
            )
            expected_inc_vol = shape.compute_shape_metrics().volume
            res = RigidNURBSMesher3D(prefix).create_mesh(
                [part],
                domain,
                mesh_size_factor=0.25 * L,
                check_periodicity=True,
                surface_groups=True,
                anchor_node_groups=True,
            )

        report = verify_3d_volume_mesh(res.msh_path, domain, check_periodicity=True)
        assert report.passed is True
        assert math.isclose(report.total_volume, domain.volume, rel_tol=1e-2)
        assert math.isclose(report.inclusion_volume, expected_inc_vol, rel_tol=0.05)

        # Verify raw .vtk physical coordinates
        vtk_pts = _parse_vtk_points(res.vtk_path)
        coord_tol = max(1e-5 * L, 1e-11 * max(1.0, float(np.max(np.abs(o)))))
        assert np.allclose(vtk_pts.min(axis=0), domain.origin, atol=coord_tol, rtol=0.0)
        assert np.allclose(vtk_pts.max(axis=0), domain.max_corner, atol=coord_tol, rtol=0.0)

        # Verify raw .msh $Periodic translation vectors match exact physical L
        links = _parse_msh_periodic_affines(res.msh_path)
        dim2_links = [aff for dim, _, _, aff in links if dim == 2]
        assert len(dim2_links) > 0
        for aff in dim2_links:
            t_norm = float(np.linalg.norm(aff[:3, 3]))
            assert math.isclose(t_norm, L, rel_tol=1e-5)

    @pytest.mark.parametrize(
        "btype,expected_per",
        [
            (
                [
                    BoundaryType.PERIODIC,
                    BoundaryType.PERIODIC,
                    BoundaryType.FINITE,
                    BoundaryType.FINITE,
                    BoundaryType.FINITE,
                    BoundaryType.FINITE,
                ],
                (True, False, False),
            ),
            (
                [
                    BoundaryType.FINITE,
                    BoundaryType.FINITE,
                    BoundaryType.FINITE,
                    BoundaryType.FINITE,
                    BoundaryType.PERIODIC,
                    BoundaryType.PERIODIC,
                ],
                (False, False, True),
            ),
            (
                [
                    BoundaryType.SYMMETRIC,
                    BoundaryType.SYMMETRIC,
                    BoundaryType.PERIODIC,
                    BoundaryType.PERIODIC,
                    BoundaryType.FINITE,
                    BoundaryType.FINITE,
                ],
                (False, True, False),
            ),
        ],
    )
    @pytest.mark.parametrize("mode", ["cylinder", "nurbs"])
    def test_partial_periodicity_and_all_physical_groups_simultaneously(
        self, tmp_path, btype, expected_per, mode
    ):
        domain = BoxDomain3D((5.0, 5.0, 5.0), boundary_type=btype)
        assert domain.periodic_axes == expected_per
        pos = np.array([2.5, 2.5, 2.5], dtype=np.float64)
        for ax_i, is_per in enumerate(expected_per):
            if is_per:
                pos[ax_i] = 0.15

        prefix = str(tmp_path / f"part_{mode}_{''.join(str(int(x)) for x in expected_per)}")
        if mode == "cylinder":
            cyl = _make_bent_cylinder(
                index=0,
                midpoint=pos,
                direction=[0.1, 0.0, 0.995] if not expected_per[2] else [0.995, 0.1, 0.0],
                length=3.0,
                radius=0.55,
                load_force=(0.15, 0.05, 0.0) if not expected_per[2] else (0.0, 0.15, 0.05),
                youngs_modulus=20.0,
                num_elements=6,
            )
            res = DeformableCylinderMesher3D(prefix).create_mesh(
                [cyl],
                domain,
                mesh_size_factor=0.8,
                check_periodicity=True,
                surface_groups=True,
                composite_surface_groups=True,
                interface_group=True,
                anchor_node_groups=True,
            )
            inc_name = "Fibers"
        else:
            shape = generate_nerds_nurbs_particle(
                ParticleShapeDescriptor(equivalent_radius=0.85, roughness=0.18, angularity=0.35, seed=88)
            )
            part = RigidNURBSParticle3D(index=0, shape=shape, position=pos)
            res = RigidNURBSMesher3D(prefix).create_mesh(
                [part],
                domain,
                mesh_size_factor=0.8,
                check_periodicity=True,
                surface_groups=True,
                composite_surface_groups=True,
                interface_group=True,
                anchor_node_groups=True,
            )
            inc_name = "Particles"

        assert res.periodic_axes_enforced == expected_per
        report = verify_3d_volume_mesh(res.msh_path, domain, check_periodicity=True)
        assert report.passed is True
        pgs = set(report.physical_groups)
        assert (3, "Matrix") in pgs
        assert (3, inc_name) in pgs
        assert (2, "Interface") in pgs
        assert {(0, "anchor_xyz"), (0, "anchor_yz"), (0, "anchor_z")}.issubset(pgs)
        for side_cap, side_low in [
            ("Left", "left"),
            ("Right", "right"),
            ("Front", "front"),
            ("Back", "back"),
            ("Bottom", "bottom"),
            ("Top", "top"),
        ]:
            assert (2, f"Matrix_{side_cap}") in pgs
            assert (2, f"composite_{side_low}") in pgs

    def test_verify_3d_volume_mesh_catches_nonperiodic_and_inverted_meshes(self, tmp_path):
        finite_domain = BoxDomain3D((4.0, 4.0, 4.0), boundary_type=BoundaryType.FINITE)
        periodic_domain = BoxDomain3D((4.0, 4.0, 4.0), boundary_type=BoundaryType.PERIODIC)
        cyl = DeformableCylinder3D(
            index=0, midpoint=[0.3, 1.2, 2.0], direction=[0.0, 0.0, 1.0], length=2.5, radius=0.45
        )
        res = DeformableCylinderMesher3D(str(tmp_path / "nonper")).create_mesh(
            [cyl], finite_domain, mesh_size_factor=0.8
        )
        rep_fin = verify_3d_volume_mesh(res.msh_path, finite_domain, check_periodicity=False)
        assert rep_fin.passed is True

        # Must fail when verified as periodic
        rep_per = verify_3d_volume_mesh(res.msh_path, periodic_domain, check_periodicity=True)
        assert rep_per.passed is False
        assert rep_per.periodicity_checked is True
        assert rep_per.periodicity_passed is False

        # Must fail when inclusion group is unassigned
        rep_unassigned = verify_3d_volume_mesh(
            res.msh_path, finite_domain, inclusion_group_name="WrongGroup", check_periodicity=False
        )
        assert rep_unassigned.passed is False

        # Must fail when a tetrahedron is inverted
        pure_res = DeformableCylinderMesher3D(str(tmp_path / "pure")).create_mesh(
            [], finite_domain, mesh_size_factor=1.5
        )
        lines = Path(pure_res.msh_path).read_text(encoding="utf-8").splitlines()
        in_elems = False
        i = 0
        swapped = False
        while i < len(lines):
            if lines[i].strip() == "$Elements":
                in_elems = True
                i += 2
                continue
            if in_elems and lines[i].strip() == "$EndElements":
                break
            if in_elems:
                parts = lines[i].split()
                if len(parts) == 4:
                    edim, _, etype, n_e = (int(x) for x in parts)
                    if edim == 3 and etype == 4 and n_e > 0:
                        el = lines[i + 1].split()
                        el[3], el[4] = el[4], el[3]
                        lines[i + 1] = " ".join(el)
                        swapped = True
                        break
                    i += 1 + n_e
                    continue
            i += 1
        assert swapped
        inv_path = tmp_path / "inverted.msh"
        inv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        rep_inv = verify_3d_volume_mesh(str(inv_path), finite_domain, check_periodicity=False)
        assert rep_inv.passed is False
        assert rep_inv.inverted_element_count == 1


# ---------------------------------------------------------------------------
# 2. 3D Visualization, Animation & Interactive Viewer Adversarial Probes
# ---------------------------------------------------------------------------


class TestVisualization3DAdversarialProbes:
    @pytest.mark.parametrize("dims", [(20.0, 20.0, 2.0), (3.0, 3.0, 18.0)])
    def test_extreme_aspect_ratio_rendering_all_modes(self, tmp_path, dims):
        domain = BoxDomain3D(dims, boundary_type=BoundaryType.PERIODIC)
        lx, ly, lz = dims
        if lz < lx:
            cyl = _make_bent_cylinder(
                0, [0.5 * lx, 0.5 * ly, 0.5 * lz], [1.0, 0.1, 0.0], 8.0, 0.35, (0.0, 0.1, 0.05), 20.0, 6
            )
            r_part, msf = 0.45, 1.8
        else:
            cyl = _make_bent_cylinder(
                0, [0.5 * lx, 0.5 * ly, 0.5 * lz], [0.05, 0.0, 1.0], 10.0, 0.4, (0.08, 0.04, 0.0), 20.0, 6
            )
            r_part, msf = 0.6, 1.8

        shape = generate_nerds_nurbs_particle(
            ParticleShapeDescriptor(equivalent_radius=r_part, roughness=0.18, angularity=0.35, seed=12)
        )
        part = RigidNURBSParticle3D(index=0, shape=shape, position=np.array([0.5 * lx, 0.5 * ly, 0.5 * lz]))

        m_res = DeformableCylinderMesher3D(str(tmp_path / f"ar_{int(lx)}_{int(lz)}")).create_mesh(
            [cyl], domain, mesh_size_factor=msf
        )

        for out, fn in [
            (tmp_path / "cyl.png", lambda p: save_cylinders_figure_3d([cyl], domain, p, dpi=80)),
            (tmp_path / "nurbs.png", lambda p: save_nurbs_figure_3d([part], domain, p, dpi=80)),
            (tmp_path / "mesh.png", lambda p: save_mesh_figure_3d(m_res.msh_path, p, dpi=80)),
        ]:
            fn(out)
            with Image.open(out) as img:
                arr = np.asarray(img.convert("RGB"), dtype=np.float64)
                assert float(np.std(arr)) > 3.0

    def test_micron_scale_nurbs_volume_colorbar_scale_invariance_regression(self):
        """Regression test: draw_nurbs_particles_3d(color_by='volume') must preserve
        distinct volume normalization at micron scale (L=5e-6, V ~ 1e-18) instead of
        collapsing to vmax = 1e-6 due to an unscaled `vmax - vmin <= 1e-12` check.
        """
        L = 5e-6
        origin = (1e-4, -5e-5, 2e-5)
        o = np.asarray(origin, dtype=np.float64)
        domain = BoxDomain3D((L, L, L), boundary_type=BoundaryType.PERIODIC, origin=origin)

        s1 = generate_nerds_nurbs_particle(
            ParticleShapeDescriptor(equivalent_radius=0.10 * L, roughness=0.15, angularity=0.3, seed=1)
        )
        s2 = generate_nerds_nurbs_particle(
            ParticleShapeDescriptor(equivalent_radius=0.20 * L, roughness=0.20, angularity=0.4, seed=2)
        )
        p1 = RigidNURBSParticle3D(index=0, shape=s1, position=o + np.array([0.25 * L, 0.3 * L, 0.5 * L]))
        p2 = RigidNURBSParticle3D(index=1, shape=s2, position=o + np.array([0.70 * L, 0.7 * L, 0.5 * L]))

        v1 = s1.compute_shape_metrics().volume
        v2 = s2.compute_shape_metrics().volume
        assert v2 > 5.0 * v1

        fig, ax = draw_nurbs_particles_3d([p1, p2], domain, color_by="volume", num_u=8, num_v=12)
        cbar = getattr(ax, "_fm_colorbar", None)
        assert cbar is not None
        assert math.isclose(cbar.norm.vmin, v1, rel_tol=1e-6)
        assert math.isclose(cbar.norm.vmax, v2, rel_tol=1e-6)
        plt.close(fig)

    def test_micron_scale_straight_cylinder_deflection_colorbar_scale_invariance_regression(self):
        """Regression test: draw_cylinders_3d(color_by='deflection') on a straight
        micron-scale cylinder must scale its fallback colorbar vmax with cylinder radius
        rather than clamping to a hardcoded 1e-6 floor.
        """
        L = 5e-6
        domain = BoxDomain3D((L, L, L), boundary_type=BoundaryType.PERIODIC)
        cyl = DeformableCylinder3D(
            index=0,
            midpoint=[0.5 * L, 0.5 * L, 0.5 * L],
            direction=[0.0, 0.0, 1.0],
            length=0.7 * L,
            radius=0.09 * L,
            num_elements=6,
        )
        fig, ax = draw_cylinders_3d([cyl], domain, color_by="deflection", ring_points=8, axial_samples=8)
        cbar = getattr(ax, "_fm_colorbar", None)
        assert cbar is not None
        assert cbar.norm.vmax <= 0.5 * cyl.radius
        assert cbar.norm.vmax > 0.0
        plt.close(fig)

    def test_micron_nonzero_origin_cutaway_extremes_and_3tuple(self, tmp_path):
        L = 5e-6
        origin = (500.0, -250.0, 100.0)
        o = np.asarray(origin, dtype=np.float64)
        domain = BoxDomain3D((L, L, L), boundary_type=BoundaryType.PERIODIC, origin=origin)
        cyl = _make_bent_cylinder(
            index=0,
            midpoint=o + np.array([0.3 * L, 0.5 * L, 0.5 * L]),
            direction=[0.08, 0.0, 0.9968],
            length=0.7 * L,
            radius=0.09 * L,
            load_force=(8e-5 * (L ** 2), 4e-5 * (L ** 2), 0.0),
            youngs_modulus=1.0,
            num_elements=6,
        )
        m_res = DeformableCylinderMesher3D(str(tmp_path / "micro_cut")).create_mesh(
            [cyl], domain, mesh_size_factor=0.3 * L, check_periodicity=True
        )
        mdata = load_3d_mesh_for_plotting(m_res.msh_path)
        for cmode, cfrac, clip_inc in [
            ("octant", 0.0, False),
            ("octant", 1.0, False),
            ("octant", (0.3, 0.7, 0.4), False),
            ("octant", (0.3, 0.7, 0.4), True),
            ("plane_x", 0.0, True),
            ("plane_y", 1.0, False),
            ("plane_z", 0.0, True),
            ("none", 0.5, False),
        ]:
            fig, _ = draw_mesh_3d(mdata, cutaway=cmode, cut_fraction=cfrac, clip_inclusions=clip_inc)
            fig.canvas.draw()
            plt.close(fig)

    def test_interactive_viewer_direct_widget_callbacks_all_modes(self, tmp_path):
        domain = BoxDomain3D((4.0, 4.0, 4.0), boundary_type=BoundaryType.PERIODIC)
        cyl = _make_bent_cylinder(0, [1.5, 2.0, 2.0], [0.1, 0.0, 0.995], 3.0, 0.4, (0.2, 0.05, 0.0), 10.0, 6)
        s1 = generate_nerds_nurbs_particle(ParticleShapeDescriptor(equivalent_radius=0.65, roughness=0.2, angularity=0.4, seed=3))
        s2 = generate_nerds_nurbs_particle(ParticleShapeDescriptor(equivalent_radius=0.80, roughness=0.12, angularity=0.25, seed=4))
        parts = [
            RigidNURBSParticle3D(index=0, shape=s1, position=np.array([1.2, 1.5, 2.0])),
            RigidNURBSParticle3D(index=1, shape=s2, position=np.array([2.8, 2.5, 2.0])),
        ]
        m_res = DeformableCylinderMesher3D(str(tmp_path / "vmesh")).create_mesh(
            [cyl], domain, mesh_size_factor=0.9
        )

        factories = [
            lambda: create_cylinder_viewer_3d([cyl], domain, color_by="deflection", ring_points=8, axial_samples=10),
            lambda: create_nurbs_viewer_3d(parts, domain, color_by="sphericity", num_u=8, num_v=12),
            lambda: create_mesh_viewer_3d(m_res.msh_path),
        ]
        for factory in factories:
            viewer = factory()
            try:
                init_axes = len(viewer.fig.axes)
                init_pos = viewer.ax.get_position().bounds
                init_elev, init_azim = viewer.state["elev"], viewer.state["azim"]

                for val in (0.3, 0.0, 1.0, 0.64):
                    viewer.widgets["alpha_slider"].set_val(val)
                    assert math.isclose(viewer.state["alpha"], viewer.widgets["alpha_slider"].val, abs_tol=1e-6)

                if "cutaway_slider" in viewer.widgets:
                    for val in (0.0, 0.5, 1.0):
                        viewer.widgets["cutaway_slider"].set_val(val)
                        assert math.isclose(viewer.state["cut_fraction"], viewer.widgets["cutaway_slider"].val, abs_tol=1e-6)

                toggles = viewer.widgets["toggles"]
                for idx in range(len(toggles.get_status())):
                    before = bool(toggles.get_status()[idx])
                    toggles.set_active(idx)
                    assert bool(toggles.get_status()[idx]) is (not before)
                    toggles.set_active(idx)
                    assert bool(toggles.get_status()[idx]) is before

                viewer.set_view(60.0, 45.0)
                viewer.widgets["reset_button"]._observers.process("clicked", None)
                assert math.isclose(viewer.state["elev"], init_elev, abs_tol=1e-9)
                assert math.isclose(viewer.state["azim"], init_azim, abs_tol=1e-9)

                # Zero colorbar leaks & no progressive axes shrinkage
                assert len(viewer.fig.axes) == init_axes
                final_pos = viewer.ax.get_position().bounds
                assert max(abs(a - b) for a, b in zip(init_pos, final_pos)) < 1e-3
                viewer.fig.canvas.draw()
            finally:
                viewer.close()

    @pytest.mark.parametrize("mode", ["cylinders", "nurbs"])
    def test_animation_edge_cases_immediate_convergence_immutability_and_cb_error(self, tmp_path, mode):
        gif_ok = tmp_path / f"imm_{mode}.gif"
        user_calls: list[tuple] = []

        def _ucb(it, m1, m2):
            user_calls.append((it, m1, m2))

        if mode == "cylinders":
            rve = DeformableCylinderRVE3D()
            rve.initialize_box_rve(
                num_fibers=2, vf=0.05, avg_diam=0.6, box_dims=(6.0, 6.0, 6.0),
                fiber_length=3.0, boundary_type=BoundaryType.PERIODIC,
                misalignment_std_deg=0.0,
                initial_midpoints=[[1.5, 3.0, 3.0], [4.5, 3.0, 3.0]], seed=1,
            )
            solve_kwargs = {"iterations_max": 20, "min_spacing_ratio": 0.05, "iteration_callback": _ucb}
            snapshot_kwargs = dict(solve_kwargs)
            res, out = animate_cylinder_packing_3d(
                rve, gif_ok, solve_kwargs=solve_kwargs,
                orbit_deg=0.0, hold_final_frames=0, dpi=72, figsize=(4.0, 3.5),
                ring_points=8, axial_samples=8,
            )
        else:
            rve = RigidNURBSPackingRVE3D()
            rve.initialize_box_rve(
                num_particles=2, vf=0.03, equivalent_radius=0.5, box_dims=(6.0, 6.0, 6.0),
                boundary_type=BoundaryType.PERIODIC, roughness=0.15, angularity=0.3, seed=2,
            )
            rve.particles[0].position = np.array([1.5, 3.0, 3.0])
            rve.particles[1].position = np.array([4.5, 3.0, 3.0])
            solve_kwargs = {"iterations_max": 20, "min_spacing_ratio": 0.05, "iteration_callback": _ucb}
            snapshot_kwargs = dict(solve_kwargs)
            res, out = animate_nurbs_packing_3d(
                rve, gif_ok, solve_kwargs=solve_kwargs,
                orbit_deg=0.0, hold_final_frames=0, dpi=72, figsize=(4.0, 3.5),
                num_u=8, num_v=12,
            )

        assert res.converged is True
        assert solve_kwargs == snapshot_kwargs
        assert len(user_calls) >= 1
        with Image.open(out) as img:
            assert img.format == "GIF"
            assert int(getattr(img, "n_frames", 1)) >= 2

        # User callback error propagation (must propagate, not swallow, and leave solve_kwargs untouched)
        gif_err = tmp_path / f"err_{mode}.gif"

        def _boom(it, m1, m2):
            raise RuntimeError(f"user_cb_boom_{it}")

        err_kwargs = {"iterations_max": 10, "iteration_callback": _boom}
        err_kwargs_copy = dict(err_kwargs)
        with pytest.raises(RuntimeError, match="user_cb_boom"):
            if mode == "cylinders":
                animate_cylinder_packing_3d(rve, gif_err, solve_kwargs=err_kwargs, dpi=72)
            else:
                animate_nurbs_packing_3d(rve, gif_err, solve_kwargs=err_kwargs, dpi=72)
        assert err_kwargs == err_kwargs_copy
        assert not gif_err.exists()
