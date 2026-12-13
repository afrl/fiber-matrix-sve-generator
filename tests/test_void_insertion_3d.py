"""Unit and property tests for 3D closed-NURBS void models, placement, relaxation,
coalescence, Halton QMC porosity calibration, and PrismDomain3D lattice operations.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from fiber_matrix import (
    BoundaryType,
    BoxDomain3D,
    DeformableCylinderRVE3D,
    FiberRVE,
    PlanarBoundary3D,
    PrismDomain3D,
    RigidNURBSPackingRVE3D,
    RigidNURBSVoid3D,
    VoidPackingRVE3D,
    VoidShapeDescriptor,
    estimate_void_volume_fraction,
    generate_nurbs_void,
    insert_voids_in_domain,
    verify_void_configuration,
)
from fiber_matrix.generation.void_insertion_3d import expand_symmetric_mirror_voids


class TestVoidModelsAndTransforms:
    def test_void_shape_presets_and_watertight_volume(self):
        d_sph = VoidShapeDescriptor.spherical_pore(equivalent_radius=1.5, seed=10)
        d_tub = VoidShapeDescriptor.inter_fiber_tubular(
            equivalent_radius=1.2, elongation=2.6, seed=11
        )
        d_pan = VoidShapeDescriptor.inter_ply_pancake(
            equivalent_radius=0.9, flatness=0.35, seed=12
        )

        for desc in (d_sph, d_tub, d_pan):
            shape = generate_nurbs_void(desc)
            wt = shape.check_watertightness()
            assert wt.is_watertight
            metrics = shape.compute_shape_metrics()
            expected_vol = (4.0 / 3.0) * math.pi * (desc.equivalent_radius**3)
            assert abs(metrics.volume - expected_vol) / expected_vol < 2e-2
            assert float(np.linalg.norm(metrics.centroid)) < 1e-2 * desc.equivalent_radius

        with pytest.raises(ValueError):
            VoidShapeDescriptor.inter_fiber_tubular(elongation=-1.0)
        with pytest.raises(ValueError):
            VoidShapeDescriptor.inter_ply_pancake(flatness=0.0)

    def test_rigid_void_scaled_copy_and_plane_reflection(self):
        shape = generate_nurbs_void(VoidShapeDescriptor(equivalent_radius=1.0, seed=42))
        v = RigidNURBSVoid3D(
            index=3,
            shape=shape,
            position=(2.5, -1.0, 4.0),
            quaternion=(0.8, 0.3, -0.4, 0.2),
        )
        v_scaled = v.scaled_copy(1.5)
        m0 = v.shape.compute_shape_metrics()
        m1 = v_scaled.shape.compute_shape_metrics()
        assert abs(m1.volume / m0.volume - (1.5**3)) < 1e-10
        assert np.allclose(v_scaled.position, v.position)
        assert np.allclose(v_scaled.quaternion, v.quaternion)

        # Reflect across an oblique PlanarBoundary3D and verify SO(3) + exact point reflection
        plane = PlanarBoundary3D(
            name="sym_oblique",
            point=(1.0, 0.5, -0.5),
            inward_normal=(1.0, 2.0, -0.5),
            btype=BoundaryType.SYMMETRIC,
        )
        v_ref = v.reflected_across_plane(plane)
        R_ref = v_ref.rotation_matrix()
        assert np.allclose(R_ref.T @ R_ref, np.eye(3), atol=1e-12)
        assert abs(float(np.linalg.det(R_ref)) - 1.0) < 1e-12
        assert v_ref.shape.compute_shape_metrics().volume > 0.0
        assert abs(v_ref.shape.compute_shape_metrics().volume - m0.volume) / m0.volume < 1e-10

        # Set of surface vertices of v_ref must equal exact plane reflection of v's surface vertices
        w_orig = v.get_world_surface_vertices(num_u=16, num_v=24)
        w_expected = plane.reflect_point(w_orig)
        w_actual = v_ref.get_world_surface_vertices(num_u=16, num_v=24)
        # Every point in w_actual matches a point in w_expected to machine precision
        dists = np.min(
            np.linalg.norm(w_actual[:, np.newaxis, :] - w_expected[np.newaxis, :, :], axis=-1),
            axis=1,
        )
        assert float(np.max(dists)) < 1e-11


class TestPrismDomain3D:
    def test_hexagonal_prism_wrapping_shifts_and_sampling(self):
        rve = FiberRVE()
        rve.initialize_hexagonal_rve(
            num_fibers=4, vf=0.40, avg_diam=4.0, boundary_type=BoundaryType.PERIODIC
        )
        s = rve.rve_dims[0]
        hz = 6.0
        prism = PrismDomain3D(rve.boundaries, thickness=hz, periodic_z=True)

        expected_area = 1.5 * math.sqrt(3.0) * (s**2)
        assert abs(prism.area_2d - expected_area) / expected_area < 1e-12
        assert abs(prism.volume - expected_area * hz) / (expected_area * hz) < 1e-12
        assert prism.periodic_axes == (True, True, True)

        # Shifts should include at least 6 in-plane hex neighbors x 3 z-layers
        shifts_nz = prism.get_periodic_shifts(include_zero=False)
        assert len(shifts_nz) >= 20

        # Arbitrary outside point shifted by periodic lattice vectors wraps back inside prism
        p_in = np.array([0.2 * s, -0.15 * s, 2.3], dtype=np.float64)
        assert prism.is_inside(p_in)
        for sh in shifts_nz[:8]:
            wrapped = prism.wrap_point(p_in + sh)
            assert prism.is_inside(wrapped, tol=1e-9)
            mvec = prism.minimum_image_vector(p_in, p_in + sh)
            assert float(np.linalg.norm(mvec)) < 1e-10

        qmc = prism.sample_qmc_points(256)
        assert qmc.shape == (256, 3)
        assert np.all(prism.is_inside(qmc, tol=1e-9))


class TestVoidInsertionAndCalibration:
    def test_non_overlapping_periodic_voids_and_scale_invariance(self):
        for scale in (1.0, 1e-6):
            dom = BoxDomain3D(
                dims=(10.0 * scale, 10.0 * scale, 10.0 * scale),
                boundary_type=BoundaryType.PERIODIC,
            )
            res = insert_voids_in_domain(
                dom,
                num_voids=5,
                void_vf=0.09,
                allow_void_overlap=False,
                min_spacing_ratio=0.05,
                seed=77,
            )
            assert res.converged
            avg_r = float(
                np.mean([v.shape.compute_shape_metrics().equivalent_radius for v in res.voids])
            )
            rep = verify_void_configuration(
                res.voids,
                dom,
                allow_void_overlap=False,
                min_gap=0.05 * 2.0 * avg_r,
                target_void_vf=0.09,
                vf_tol=0.015,
            )
            assert rep.passed
            assert len(rep.intersecting_void_pairs) == 0

    def test_coalescing_overlapping_voids_porosity_calibration(self):
        dom = BoxDomain3D(dims=(8.0, 8.0, 8.0), boundary_type=BoundaryType.PERIODIC)
        # Force heavy overlap at domain center so sum of volumes >> union volume without calibration
        c = dom.center
        init_pos = [
            c + np.array([0.35 * (i - 1.5), 0.15 * ((i % 2) - 0.5), 0.0])
            for i in range(4)
        ]
        res = insert_voids_in_domain(
            dom,
            num_voids=4,
            void_vf=0.12,
            initial_positions=init_pos,
            allow_void_overlap=True,
            calibrate_porosity=True,
            seed=99,
        )
        assert res.converged
        assert res.scale_factor_applied > 1.05
        assert res.nominal_sum_void_vf > 0.14
        assert abs(res.estimated_void_vf - 0.12) <= 0.015

    def test_finite_wall_clearance_vs_open_clipping_and_symmetric_mirrors(self):
        dom = BoxDomain3D(
            dims=(10.0, 10.0, 10.0),
            boundary_type={
                "x": BoundaryType.SYMMETRIC,
                "y": BoundaryType.PERIODIC,
                "z": BoundaryType.FINITE,
            },
        )
        # 1. Strict interior wall_clearance on FINITE z walls + non-overlapping SYMMETRIC clearance
        res_int = insert_voids_in_domain(
            dom,
            num_voids=4,
            void_vf=0.06,
            allow_void_overlap=False,
            wall_clearance=0.25,
            mirror_across_symmetric=False,
            seed=33,
        )
        rep_int = verify_void_configuration(
            res_int.voids,
            dom,
            allow_void_overlap=False,
            wall_clearance=0.25,
            mirror_across_symmetric=False,
        )
        assert res_int.converged and rep_int.passed

        # 2. Symmetric boundary crossing with mirror_across_symmetric=True
        res_sym = insert_voids_in_domain(
            dom,
            num_voids=2,
            void_vf=0.08,
            initial_positions=[[0.2, 5.0, 0.2], [9.8, 3.0, 9.8]],
            allow_void_overlap=True,
            wall_clearance=None,
            mirror_across_symmetric=True,
            seed=34,
        )
        expanded = expand_symmetric_mirror_voids(
            res_sym.voids, dom, mirror_across_symmetric=True
        )
        assert len(expanded) == 4
        assert abs(res_sym.estimated_void_vf - 0.08) <= 0.015

    def test_host_rves_untouched_when_overlapping_voids_inserted(self):
        # Cylinders
        c_rve = DeformableCylinderRVE3D()
        c_rve.initialize_box_rve(
            num_fibers=3, vf=0.15, avg_diam=2.0, boundary_type=BoundaryType.PERIODIC, seed=5
        )
        c_rve.solve(min_spacing_ratio=0.05)
        mids_before = [c.midpoint.copy() for c in c_rve.cylinders]
        defs_before = [c.max_deflection() for c in c_rve.cylinders]

        # Place void directly on cylinder 0's midpoint!
        vres = c_rve.insert_voids(
            num_voids=1,
            void_vf=0.06,
            initial_positions=[c_rve.cylinders[0].midpoint.copy()],
            allow_void_overlap=True,
            seed=8,
        )
        assert len(c_rve.voids) == 1 and vres.converged
        for m0, d0, cyl in zip(mids_before, defs_before, c_rve.cylinders):
            assert np.allclose(m0, cyl.midpoint)
            assert abs(d0 - cyl.max_deflection()) < 1e-15

        # NURBS particles
        p_rve = RigidNURBSPackingRVE3D()
        p_rve.initialize_box_rve(
            num_particles=3, vf=0.14, boundary_type=BoundaryType.PERIODIC, seed=12
        )
        p_rve.solve(min_spacing_ratio=0.05)
        sigs_before = [p.shape.rigidity_signature() for p in p_rve.particles]
        pos_before = [p.position.copy() for p in p_rve.particles]

        p_rve.insert_voids(
            num_voids=2,
            void_vf=0.07,
            initial_positions=[p_rve.particles[0].position.copy(), p_rve.particles[1].position.copy()],
            allow_void_overlap=True,
            seed=19,
        )
        for s0, p0, part in zip(sigs_before, pos_before, p_rve.particles):
            assert part.shape.rigidity_signature() == s0
            assert np.allclose(part.position, p0)

        # Standalone VoidPackingRVE3D
        v_rve = VoidPackingRVE3D()
        v_rve.initialize_box_rve(num_voids=3, void_vf=0.10, seed=21)
        sres = v_rve.solve(min_spacing_ratio=0.05)
        assert sres.converged
        assert estimate_void_volume_fraction(v_rve.voids, v_rve.domain) > 0.08
