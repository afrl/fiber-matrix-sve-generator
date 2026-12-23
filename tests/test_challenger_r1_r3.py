"""Gate 2 empirical challenger adversarial regression tests for R1 and R3.

Covers:
1. R1 scale invariance & micron-scale (``equivalent_radius = 2.5e-6``) irregular
   particle/void generation, packing, clearance, OCC meshing, and ensemble runs.
2. R1 exact continuous curve clearance near concave bays without 512-pt chord
   sagitta false-overlap bias, plus true micro-overlap detection.
3. R1 sharp-polygon '+' / 'X' edge crossings without interior vertices at unit and
   sub-micron scales in ``compute_2d_pair_boundary_distance``,
   ``compute_2d_packing_clearance``, and ``verify_shaped_packing_2d``.
4. R1 determinism & global RNG state preservation in ``insert_pores_2d`` and
   ``IrregularParticleRVE2D.insert_pores`` when unseeded ``VoidShapeDescriptor2D``
   instances are supplied alongside an explicit ``seed``.
5. R1 extreme valid ``ParticleShapeDescriptor2D`` / ``VoidShapeDescriptor2D``
   parameters, improper 2D reflection (``det = -1``), periodic corner shifts,
   multi-ring ``d_min``, non-convex L-shaped ``FINITE`` reflex walls, and
   ``SYMMETRIC`` boundary mirror clearance.
6. R3 ``N = 1`` single-realization statistics, zero-variance & negative-mean
   metrics, independent Student-*t* / running-statistics verification, caller
   NumPy & Python ``random`` RNG isolation under callback exceptions, extreme
   ``0`` and ``2**32 - 1`` seeds, and ``generate`` -> ``mesh_ensemble`` idempotency.
"""

from __future__ import annotations

import math
from pathlib import Path
import random

import numpy as np
import pytest
from scipy import stats as sp_stats

from fiber_matrix.analysis.ensemble_stats import compute_ensemble_statistics
from fiber_matrix.generation.defects_2d import insert_pores_2d
from fiber_matrix.generation.ensemble import (
    SVEEnsembleConfig,
    SVEEnsembleRunner,
    run_sve_ensemble,
)
from fiber_matrix.generation.irregular_packing_2d import (
    IrregularParticleRVE2D,
    VoidPackingRVE2D,
    compute_2d_packing_clearance,
    compute_2d_pair_boundary_distance,
)
from fiber_matrix.generation.shaped_packing_2d import (
    ShapedFiber2D,
    verify_shaped_packing_2d,
)
from fiber_matrix.models.boundary import BoundaryType, LinearBoundary
from fiber_matrix.models.cross_section import CrossSection2D, _is_simple_polygon
from fiber_matrix.models.irregular_2d import (
    IrregularParticle2D,
    IrregularVoid2D,
    ParticleShapeDescriptor2D,
    VoidShapeDescriptor2D,
    generate_irregular_particle_2d,
    generate_irregular_void_2d,
)


def _brute_force_curve_min_distance(
    shape_a,
    shape_b,
    shift_b=(0.0, 0.0),
    n_dense: int = 4096,
) -> float:
    """Independent dense-sampling Euclidean boundary distance reference."""
    t = np.linspace(0.0, 1.0, n_dense, endpoint=False)
    sh = np.asarray(shift_b, dtype=np.float64)

    def _world_pts(s, offset):
        sec = s.section if hasattr(s, "section") else s.contour
        ang = float(s.angle)
        rot = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
        if sec.is_polygonal and sec.outer_vertices is not None:
            verts = sec.outer_vertices
            per_edge = max(16, n_dense // len(verts))
            u = np.linspace(0.0, 1.0, per_edge, endpoint=False)
            chunks = [
                verts[k][None, :] * (1.0 - u[:, None])
                + verts[(k + 1) % len(verts)][None, :] * u[:, None]
                for k in range(len(verts))
            ]
            loc = np.vstack(chunks)
        else:
            loc = sec.evaluate(t)
        return loc @ rot.T + np.asarray(s.center, dtype=np.float64) + offset

    pa = _world_pts(shape_a, np.zeros(2, dtype=np.float64))
    pb = _world_pts(shape_b, sh)
    min_d2 = math.inf
    for i in range(0, len(pa), 512):
        diff = pa[i : i + 512, None, :] - pb[None, :, :]
        min_d2 = min(min_d2, float(np.min(np.sum(diff * diff, axis=2))))
    return math.sqrt(min_d2)


def test_r1_scale_invariance_and_micron_scale_generation_and_meshing(
    tmp_path: Path,
) -> None:
    """Micron-scale R_eq=2.5e-6 contours must match scaled unit contours and mesh cleanly."""
    r_mic = 2.5e-6
    for is_poly, cr in ((False, 0.0), (True, 0.0), (True, 0.25)):
        d_unit = ParticleShapeDescriptor2D(
            equivalent_radius=1.0,
            aspect_ratio=1.45,
            roughness=0.28,
            angularity=0.35,
            is_polygonal=is_poly,
            corner_radius=cr,
            n_ctrl=10 if is_poly else 32,
            seed=19,
        )
        d_mic = ParticleShapeDescriptor2D(
            equivalent_radius=r_mic,
            aspect_ratio=1.45,
            roughness=0.28,
            angularity=0.35,
            is_polygonal=is_poly,
            corner_radius=cr * r_mic,
            n_ctrl=10 if is_poly else 32,
            seed=19,
        )
        sec_unit = generate_irregular_particle_2d(d_unit)
        sec_mic = generate_irregular_particle_2d(d_mic)
        target_area = math.pi * (r_mic**2)
        assert abs(sec_mic.area - target_area) / target_area <= 1e-11
        assert np.allclose(
            sec_mic.outer_control_points,
            r_mic * sec_unit.outer_control_points,
            rtol=1e-11,
            atol=1e-20,
        )

    v_mic = generate_irregular_void_2d(
        VoidShapeDescriptor2D(equivalent_radius=r_mic, seed=23)
    )
    assert abs(v_mic.area - math.pi * (r_mic**2)) / (math.pi * (r_mic**2)) <= 1e-11

    rve = IrregularParticleRVE2D()
    rve.initialize_rectangle_rve(
        num_particles=3,
        vf=0.26,
        equivalent_radius=r_mic,
        roughness=0.25,
        angularity=0.30,
        seed=19,
    )
    pres = rve.solve(min_distance=0.35e-6, seed=19)
    assert pres.converged
    rep = rve.verify(min_distance=0.35e-6)
    assert rep.passed and rep.min_pairwise_distance >= 0.35e-6 - 1e-12

    mres = rve.create_mesh(str(tmp_path / "micron_rve"), check_periodicity=True)
    assert mres.inverted_element_count == 0
    assert mres.min_jacobian > 0.0
    assert mres.conformal_interface
    assert mres.periodicity_passed
    assert abs(mres.inclusion_area_fraction - 0.26) < 6e-3

    ens = run_sve_ensemble(
        SVEEnsembleConfig(
            mode="irregular_2d",
            num_realizations=2,
            master_seed=11,
            rve_kwargs={"num_particles": 2, "vf": 0.22, "equivalent_radius": r_mic},
            solve_kwargs={"min_distance": 0.2e-6},
        )
    )
    assert len(ens.realizations) == 2


def test_r1_concave_bay_micro_clearance_no_false_overlap() -> None:
    """Disjoint smooth B-splines near a concave bay must not report false negative penetration."""
    kidney = CrossSection2D.kidney(scale=2.0, indentation=0.48, elongation=1.4, n_ctrl=32)
    kidney_bspline = CrossSection2D(
        family="irregular_particle",
        outer_control_points=kidney.outer_control_points.copy(),
        is_polygonal=False,
    )
    tiny_probe = generate_irregular_particle_2d(
        ParticleShapeDescriptor2D(
            equivalent_radius=0.08,
            aspect_ratio=1.0,
            roughness=0.0,
            angularity=0.0,
            seed=1,
        )
    )
    t_notch = 0.25
    p_bay = kidney_bspline.evaluate([t_notch])[0]
    tang = (
        kidney_bspline.evaluate([t_notch + 1e-5])[0]
        - kidney_bspline.evaluate([t_notch - 1e-5])[0]
    )
    out_n = np.array([tang[1], -tang[0]], dtype=np.float64)
    out_n /= float(np.linalg.norm(out_n))

    ts = np.linspace(0.0, 1.0, 4096, endpoint=False)
    max_proj = float(np.max(tiny_probe.evaluate(ts) @ (-out_n)))
    s_concave = IrregularParticle2D(0, [5.0, 5.0], 0.0, kidney_bspline)

    rve_box = IrregularParticleRVE2D()
    rve_box.initialize_rectangle_rve(
        sections=[kidney_bspline], box_dims=[12.0, 12.0], boundary_type=BoundaryType.FINITE, seed=1
    )

    for true_gap in (5.0e-6, 1.0e-6):
        c_probe = np.array([5.0, 5.0]) + p_bay + (max_proj + true_gap) * out_n
        s_probe = IrregularParticle2D(1, c_probe, 0.0, tiny_probe)
        d_calc = compute_2d_pair_boundary_distance(s_concave, s_probe)
        d_ref = _brute_force_curve_min_distance(s_concave, s_probe, n_dense=4096)
        assert d_calc > 0.0, f"Expected disjoint > 0 at gap={true_gap}, got {d_calc}"
        assert abs(d_calc - d_ref) < 2.5e-7
        crep = compute_2d_packing_clearance(
            [s_concave, s_probe], rve_box.boundaries, min_distance=0.5 * true_gap
        )
        assert crep.passed

    # Conversely, genuine micro-overlap of smooth convex contours must return strictly < 0
    c_sec = generate_irregular_particle_2d(
        ParticleShapeDescriptor2D(
            equivalent_radius=1.0, aspect_ratio=1.0, roughness=0.0, angularity=0.0, seed=1
        )
    )
    pts_c = c_sec.evaluate(ts)
    span_x = float(np.max(pts_c[:, 0]) - np.min(pts_c[:, 0]))
    sa = IrregularParticle2D(0, [0.0, 0.0], 0.0, c_sec)
    sb = IrregularParticle2D(1, [span_x - 2.0e-6, 0.0], 0.0, c_sec)
    assert compute_2d_pair_boundary_distance(sa, sb) < -1.0e-6


def test_r1_crossing_polygons_without_interior_vertices_and_micron_crossing() -> None:
    """Crossing '+' polygons with zero vertices inside each other must fail clearance at any scale."""
    for scale in (1.0, 1.0e-7):
        rect = CrossSection2D.rectangular(width=6.0, height=1.0).scaled(scale)
        cx = 10.0 * scale
        s_horiz = ShapedFiber2D(0, [cx, cx], 0.0, rect)
        s_vert = ShapedFiber2D(1, [cx, cx], 0.5 * math.pi, rect)

        d_pair = compute_2d_pair_boundary_distance(s_horiz, s_vert)
        assert d_pair < -0.05 * scale, (
            f"Expected substantive negative penetration at scale={scale}, got {d_pair}"
        )

        rve = IrregularParticleRVE2D()
        rve.initialize_rectangle_rve(
            sections=[rect],
            box_dims=[20.0 * scale, 20.0 * scale],
            boundary_type=BoundaryType.FINITE,
            seed=1,
        )
        crep = compute_2d_packing_clearance(
            [s_horiz, s_vert], rve.boundaries, min_distance=0.0
        )
        assert not crep.passed
        assert (0, 1) in crep.violating_pairs
        assert crep.max_overlap > 0.05 * scale

        vrep = verify_shaped_packing_2d([s_horiz, s_vert], rve.boundaries)
        assert not vrep.passed
        assert vrep.edge_crossing_pairs >= 1


def test_r1_insert_pores_2d_unseeded_descriptors_deterministic_and_rng_isolated() -> None:
    """Explicit seed in insert_pores_2d / insert_pores must be deterministic and preserve global RNG."""
    rve = IrregularParticleRVE2D()
    rve.initialize_rectangle_rve(num_particles=3, vf=0.22, equivalent_radius=0.7, seed=14)
    rve.solve(min_distance=0.12, seed=14)

    np.random.seed(77777)
    random.seed(88888)
    _ = np.random.rand(3)
    _ = random.random()
    np_before = np.random.get_state()
    py_before = random.getstate()

    descs_1 = [VoidShapeDescriptor2D(), VoidShapeDescriptor2D()]
    descs_2 = [VoidShapeDescriptor2D(), VoidShapeDescriptor2D()]

    p1 = insert_pores_2d(
        rve.boundaries,
        fibers=rve.particles,
        num_pores=2,
        void_vf=0.05,
        shape_descriptors=descs_1,
        min_distance=0.08,
        seed=42,
    )
    np_after = np.random.get_state()
    py_after = random.getstate()

    assert np.array_equal(np_before[1], np_after[1]) and np_before[2] == np_after[2]
    assert py_before == py_after

    p2 = insert_pores_2d(
        rve.boundaries,
        fibers=rve.particles,
        num_pores=2,
        void_vf=0.05,
        shape_descriptors=descs_2,
        min_distance=0.08,
        seed=42,
    )
    for a, b in zip(p1.pores, p2.pores):
        assert np.allclose(a.contour.outer_control_points, b.contour.outer_control_points)
        assert np.allclose(a.center, b.center)
        assert math.isclose(a.angle, b.angle, abs_tol=1e-14)


def test_r1_extreme_shape_descriptors_reflection_and_meshing(tmp_path: Path) -> None:
    """Extreme valid roughness/angularity/aspect_ratio/polygonal fillets & improper 2D reflection."""
    extreme_descs = [
        ParticleShapeDescriptor2D(
            equivalent_radius=1.1,
            aspect_ratio=0.3,
            roughness=0.49,
            lobe_modes=12,
            angularity=0.89,
            n_ctrl=30,
            seed=101,
        ),
        ParticleShapeDescriptor2D(
            equivalent_radius=0.9,
            aspect_ratio=3.5,
            roughness=0.49,
            lobe_modes=12,
            angularity=0.89,
            n_ctrl=30,
            seed=102,
        ),
        ParticleShapeDescriptor2D(
            equivalent_radius=1.0,
            aspect_ratio=2.8,
            roughness=0.49,
            lobe_modes=8,
            angularity=0.89,
            n_ctrl=3,
            is_polygonal=True,
            corner_radius=0.0,
            seed=103,
        ),
        ParticleShapeDescriptor2D(
            equivalent_radius=1.0,
            aspect_ratio=0.35,
            roughness=0.49,
            lobe_modes=8,
            angularity=0.89,
            n_ctrl=8,
            is_polygonal=True,
            corner_radius=2.5,
            seed=104,
        ),
    ]
    t512 = np.linspace(0.0, 1.0, 512, endpoint=False)
    for d in extreme_descs:
        sec = generate_irregular_particle_2d(d)
        target_a = math.pi * (d.equivalent_radius**2)
        assert abs(sec.area - target_a) / target_a <= 1e-11
        if d.is_polygonal and d.corner_radius == 0.0:
            assert _is_simple_polygon(sec.outer_vertices)
        else:
            assert _is_simple_polygon(sec.evaluate(t512))

    # Improper reflection (det = -1) across an oblique line
    oblique_bnd = LinearBoundary(
        [np.array([1.3, -0.7]), np.array([4.2, 2.9])], [0, 1], BoundaryType.SYMMETRIC
    )
    asym_sec = generate_irregular_particle_2d(extreme_descs[0])
    part = IrregularParticle2D(0, [2.1, 1.8], 0.73, asym_sec)
    part_ref = part.reflected_across_boundary(oblique_bnd)
    assert math.isclose(part_ref.area, part.area, rel_tol=1e-12)
    # Householder check at exact corresponding B-spline parameter t_ref = (1 - 1/n_ctrl - t) mod 1
    p0 = oblique_bnd.points[0]
    t_hat = (oblique_bnd.points[1] - p0) / oblique_bnd.get_length()
    h_mat = 2.0 * np.outer(t_hat, t_hat) - np.eye(2)
    t_vals = np.linspace(0.0, 1.0, 256, endpoint=False)
    t_ref = (1.0 - 1.0 / float(len(asym_sec.outer_control_points)) - t_vals) % 1.0
    ca, sa = math.cos(part.angle), math.sin(part.angle)
    cr, sr = math.cos(part_ref.angle), math.sin(part_ref.angle)
    w_orig = asym_sec.evaluate(t_vals) @ np.array([[ca, -sa], [sa, ca]]).T + part.center
    w_expected = p0[None, :] + (w_orig - p0[None, :]) @ h_mat.T
    w_ref = part_ref.section.evaluate(t_ref) @ np.array([[cr, -sr], [sr, cr]]).T + part_ref.center
    assert float(np.max(np.linalg.norm(w_ref - w_expected, axis=1))) < 1e-13

    # Pack and mesh extreme shapes
    rve = IrregularParticleRVE2D()
    rve.initialize_rectangle_rve(vf=0.24, shape_descriptors=extreme_descs[:3], seed=9)
    pres = rve.solve(min_distance=0.10, seed=9)
    assert pres.converged
    mres = rve.create_mesh(str(tmp_path / "extreme_mesh"), check_periodicity=True)
    assert mres.inverted_element_count == 0
    assert mres.min_jacobian > 0.0
    assert mres.conformal_interface
    assert mres.periodicity_passed


def test_r1_periodic_corners_multiring_lshape_and_symmetric(tmp_path: Path) -> None:
    """Periodic corner straddling, multi-ring d_min, L-shaped reflex polygon, and SYMMETRIC walls."""
    # 1. Simultaneous corner straddling (+Lx, +Ly, +Lx+Ly)
    rve = IrregularParticleRVE2D()
    rve.initialize_rectangle_rve(num_particles=4, vf=0.26, equivalent_radius=0.8, seed=55)
    assert rve.solve(min_distance=0.22, seed=55).converged
    w, h = rve.rve_dims
    shift_to_corner = np.array([0.03, 0.04]) - rve.particles[0].center
    for p in rve.particles:
        p.center = np.array(
            [(p.center[0] + shift_to_corner[0]) % w, (p.center[1] + shift_to_corner[1]) % h]
        )
    crep = rve.verify(min_distance=0.22)
    assert crep.passed and crep.min_pairwise_distance >= 0.22 - 1e-6

    shifts9 = [np.array([ix * w, iy * h]) for ix in (-1, 0, 1) for iy in (-1, 0, 1)]
    min_ref = min(
        _brute_force_curve_min_distance(
            rve.particles[i], rve.particles[j], shift_b=sh, n_dense=1024
        )
        for i in range(len(rve.particles))
        for j in range(i, len(rve.particles))
        for sh in shifts9
        if not (i == j and float(np.linalg.norm(sh)) < 1e-12)
    )
    assert abs(crep.min_pairwise_distance - min_ref) < 3e-4

    m_corner = rve.create_mesh(str(tmp_path / "corner_rve"), check_periodicity=True)
    assert m_corner.inverted_element_count == 0 and m_corner.periodicity_passed

    # 2. Multi-ring self-periodic clearance detection when d_min exceeds domain span
    rve_narrow = IrregularParticleRVE2D()
    rve_narrow.initialize_rectangle_rve(
        num_particles=1,
        equivalent_radius=0.5,
        box_dims=[10.0, 2.2],
        aspect_ratio=1.0,
        roughness=0.04,
        angularity=0.04,
        seed=3,
    )
    assert not compute_2d_packing_clearance(
        rve_narrow.particles, rve_narrow.boundaries, min_distance=2.5
    ).passed

    # 3. Non-convex L-shaped FINITE polygon with reflex interior corner
    l_verts = [[0.0, 0.0], [3.0, 0.0], [3.0, 1.2], [1.2, 1.2], [1.2, 3.0], [0.0, 3.0]]
    rve_l = IrregularParticleRVE2D()
    rve_l.initialize_polygon_rve(
        l_verts,
        num_particles=3,
        vf=0.20,
        equivalent_radius=0.4,
        boundary_type=BoundaryType.FINITE,
        seed=77,
    )
    assert rve_l.solve(min_distance=0.10, wall_clearance=0.07, seed=77).converged
    rep_l = rve_l.verify(min_distance=0.10, wall_clearance=0.07)
    assert rep_l.passed and rep_l.min_boundary_distance >= 0.07 - 1e-6

    # 4. SYMMETRIC boundary mirror-image separation >= d_min
    rve_sym = IrregularParticleRVE2D()
    rve_sym.initialize_rectangle_rve(
        num_particles=3,
        vf=0.20,
        equivalent_radius=0.6,
        boundary_type=[
            BoundaryType.SYMMETRIC,
            BoundaryType.FINITE,
            BoundaryType.FINITE,
            BoundaryType.SYMMETRIC,
        ],
        seed=88,
    )
    d_sym = 0.24
    assert rve_sym.solve(min_distance=d_sym, seed=88).converged
    assert rve_sym.verify(min_distance=d_sym).passed
    for b in rve_sym.boundaries:
        if b.type == BoundaryType.SYMMETRIC:
            for p in rve_sym.particles:
                assert (
                    compute_2d_pair_boundary_distance(p, p.reflected_across_boundary(b))
                    >= d_sym - 1e-5
                )


def test_r3_ensemble_edge_cases_rng_isolation_and_twostep_idempotency(
    tmp_path: Path,
) -> None:
    """N=1, zero-variance, negative-mean, RNG isolation under exceptions, and 2-step meshing."""
    # N = 1 single realization
    rep1 = compute_ensemble_statistics([{"m": -3.25}], seeds=[0])
    sm = rep1["m"]
    assert sm.count == 1
    assert sm.std == 0.0 and sm.pop_std == 0.0
    assert sm.sem == 0.0
    assert sm.ci_low == -3.25 and sm.ci_high == -3.25
    assert sm.cov == 0.0
    assert sm.running_mean == (-3.25,) and sm.running_std == (0.0,) and sm.running_sem == (0.0,)

    # Constant zero-variance + negative-mean Student-t & running stats reference check
    neg_vals = [-10.0, -4.0, -7.0, -3.0, -6.0]
    rows = [{"neg": v, "const": 2.5} for v in neg_vals]
    rep5 = compute_ensemble_statistics(
        rows, seeds=[100, 5, 2**32 - 1, 0, 42], confidence_level=0.90
    )
    sc = rep5["const"]
    assert sc.std == 0.0 and sc.sem == 0.0 and sc.ci_low == 2.5 and sc.ci_high == 2.5

    sn = rep5["neg"]
    arr = np.asarray(neg_vals, dtype=np.float64)
    mean_ref = float(np.mean(arr))
    std_ref = float(np.std(arr, ddof=1))
    sem_ref = std_ref / math.sqrt(5.0)
    t_crit = float(sp_stats.t.ppf(0.95, df=4))
    assert math.isclose(sn.mean, mean_ref, rel_tol=1e-14)
    assert math.isclose(sn.std, std_ref, rel_tol=1e-14)
    assert math.isclose(sn.cov, std_ref / abs(mean_ref), rel_tol=1e-14)
    assert math.isclose(sn.ci_low, mean_ref - t_crit * sem_ref, rel_tol=1e-14)
    assert math.isclose(sn.ci_high, mean_ref + t_crit * sem_ref, rel_tol=1e-14)
    for k in range(5):
        rs = 0.0 if k == 0 else float(np.std(arr[: k + 1], ddof=1))
        assert math.isclose(sn.running_mean[k], float(np.mean(arr[: k + 1])), rel_tol=1e-14)
        assert math.isclose(sn.running_std[k], rs, rel_tol=1e-14)
        assert math.isclose(sn.running_sem[k], rs / math.sqrt(k + 1), rel_tol=1e-14)

    # Caller RNG isolation under callback exception + extreme seeds (2**32 - 1, 0)
    np.random.seed(314159)
    random.seed(271828)
    _ = np.random.rand(4)
    _ = random.random()
    np_s0 = np.random.get_state()
    py_s0 = random.getstate()

    cfg = SVEEnsembleConfig(
        mode="irregular_2d",
        num_realizations=2,
        seeds=(2**32 - 1, 0),
        rve_kwargs={"num_particles": 2, "vf": 0.20, "equivalent_radius": 0.6},
        solve_kwargs={"min_distance": 0.08},
    )

    def _failing_cb(rec):
        np.random.rand(11)
        random.random()
        if rec.index == 1:
            raise RuntimeError("boom")
        return 1.0

    with pytest.raises(RuntimeError, match="boom"):
        run_sve_ensemble(cfg, realization_callback=_failing_cb)

    np_s1 = np.random.get_state()
    assert np.array_equal(np_s0[1], np_s1[1]) and np_s0[2] == np_s1[2]
    assert py_s0 == random.getstate()

    # Two-step generate -> mesh_ensemble idempotency vs one-shot run_sve_ensemble
    runner = SVEEnsembleRunner()
    step1 = runner.generate(
        cfg, realization_callback=lambda rec: {"neg_qoi": -1.5 * (rec.index + 1)}
    )
    meshed_a = runner.mesh_ensemble(step1, output_dir=tmp_path / "m_a", mesh_prefix="sve")
    meshed_b = runner.mesh_ensemble(meshed_a, output_dir=tmp_path / "m_b", mesh_prefix="sve")

    oneshot = run_sve_ensemble(
        SVEEnsembleConfig(
            mode="irregular_2d",
            num_realizations=2,
            seeds=(2**32 - 1, 0),
            rve_kwargs={"num_particles": 2, "vf": 0.20, "equivalent_radius": 0.6},
            solve_kwargs={"min_distance": 0.08},
            generate_meshes=True,
            output_dir=tmp_path / "m_one",
            mesh_prefix="sve",
        ),
        realization_callback=lambda rec: {"neg_qoi": -1.5 * (rec.index + 1)},
    )
    for key in oneshot.statistics.metrics:
        assert np.allclose(
            meshed_a.statistics[key].values,
            meshed_b.statistics[key].values,
            rtol=1e-12,
            atol=1e-12,
        )
        assert np.allclose(
            meshed_a.statistics[key].values,
            oneshot.statistics[key].values,
            rtol=1e-12,
            atol=1e-12,
        )
