"""Tests for Advani-Tucker orientation-tensor validation, Bingham & Folgar-Tucker sampling,
and orientation-targeted short-fiber 3D packing.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from fiber_matrix.generation.cylinder_packing_3d import (
    DeformableCylinderPackingSolver3D,
    verify_cylinder_packing,
)
from fiber_matrix.generation.hybrid_rve_3d import HybridRVE3D
from fiber_matrix.generation.orientation_sampling import (
    compute_orientation_tensor_a2,
    compute_orientation_tensor_a4,
    evolve_folgar_tucker_ode,
    hybrid_closure_a4,
    linear_closure_a4,
    sample_orientations_bingham,
    sample_orientations_folgar_tucker,
    validate_orientation_tensor,
)
from fiber_matrix.models.boundary import BoundaryType
from fiber_matrix.models.boundary_3d import BoxDomain3D
from fiber_matrix.models.cylinder_3d import DeformableCylinder3D


def _rotation_matrix_from_euler(alpha: float, beta: float, gamma: float) -> np.ndarray:
    ca, sa = math.cos(alpha), math.sin(alpha)
    cb, sb = math.cos(beta), math.sin(beta)
    cg, sg = math.cos(gamma), math.sin(gamma)
    rz1 = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]])
    ry = np.array([[cb, 0.0, sb], [0.0, 1.0, 0.0], [-sb, 0.0, cb]])
    rz2 = np.array([[cg, -sg, 0.0], [sg, cg, 0.0], [0.0, 0.0, 1.0]])
    return rz1 @ ry @ rz2


# ---------------------------------------------------------------------------
# 1. Validation Tests
# ---------------------------------------------------------------------------


def test_validate_orientation_tensor_valid_and_invalid() -> None:
    iso_a2 = np.eye(3) / 3.0
    iso_a4 = linear_closure_a4(iso_a2)
    a2_c, a4_c = validate_orientation_tensor(iso_a2, iso_a4)
    assert np.allclose(a2_c, iso_a2)
    assert a4_c is not None and np.allclose(np.einsum("ijkk->ij", a4_c), iso_a2)

    # Wrong shape
    with pytest.raises(ValueError, match="shape"):
        validate_orientation_tensor(np.eye(2))

    # Non-finite
    bad = iso_a2.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        validate_orientation_tensor(bad)

    # Asymmetric
    asym = iso_a2.copy()
    asym[0, 1] = 0.1
    with pytest.raises(ValueError, match="symmetric"):
        validate_orientation_tensor(asym)

    # Trace != 1
    with pytest.raises(ValueError, match="trace"):
        validate_orientation_tensor(np.diag([0.5, 0.5, 0.5]))

    # Indefinite (negative eigenvalue)
    with pytest.raises(ValueError, match="positive semi-definite"):
        validate_orientation_tensor(np.diag([1.2, -0.2, 0.0]))

    # Invalid a4 symmetry
    bad_a4 = iso_a4.copy()
    bad_a4[0, 1, 2, 2] += 0.05
    with pytest.raises(ValueError, match="totally symmetric"):
        validate_orientation_tensor(iso_a2, bad_a4)

    # Invalid a4 contraction
    wrong_a4 = linear_closure_a4(np.diag([0.6, 0.2, 0.2]))
    with pytest.raises(ValueError, match="contraction"):
        validate_orientation_tensor(iso_a2, wrong_a4)


# ---------------------------------------------------------------------------
# 2. Bingham Sampler Tests (Including Rank-Deficient Degenerate Guards)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "axis",
    [
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
        np.array([1.0, 2.0, -1.5]) / math.sqrt(7.25),
    ],
)
def test_bingham_degenerate_uniaxial(axis: np.ndarray) -> None:
    target_a2 = np.outer(axis, axis)
    res = sample_orientations_bingham(25, target_a2, refine=True, seed=42)
    assert np.all(np.isfinite(res.orientations))
    assert res.orientations.shape == (25, 3)
    assert np.allclose(np.linalg.norm(res.orientations, axis=1), 1.0, atol=1e-12)
    assert res.error_a2_frobenius < 1e-12
    assert res.parameters["regime"] == "uniaxial"


def test_bingham_degenerate_planar_isotropic_and_anisotropic() -> None:
    # Exact planar-isotropic in XY plane: lambda = (0.5, 0.5, 0)
    a2_xy = np.diag([0.5, 0.5, 0.0])
    res_xy = sample_orientations_bingham(40, a2_xy, refine=True, seed=7)
    assert np.all(np.isfinite(res_xy.orientations))
    assert res_xy.parameters["regime"] == "planar"
    assert float(np.max(np.abs(res_xy.orientations[:, 2]))) < 1e-12
    assert res_xy.error_a2_frobenius < 1e-4

    # Tilted planar-anisotropic: lambda = (0.75, 0.25, 0) in a rotated plane
    R = _rotation_matrix_from_euler(0.4, 0.9, -0.6)
    a2_rot = R @ np.diag([0.75, 0.25, 0.0]) @ R.T
    normal = R[:, 2]
    res_rot = sample_orientations_bingham(50, a2_rot, refine=True, seed=11)
    assert np.all(np.isfinite(res_rot.orientations))
    assert res_rot.parameters["regime"] == "planar"
    assert float(np.max(np.abs(res_rot.orientations @ normal))) < 1e-12
    assert res_rot.error_a2_frobenius < 1e-4


def test_bingham_3d_isotropic_triaxial_and_high_concentration() -> None:
    # 3D isotropic
    iso = np.eye(3) / 3.0
    res_iso = sample_orientations_bingham(40, iso, refine=True, seed=101)
    assert res_iso.error_a2_frobenius < 1e-4
    assert np.all(np.isfinite(res_iso.orientations))

    # Rotated triaxial 3D target: check both unrefined Monte Carlo & refined accuracy
    R = _rotation_matrix_from_euler(0.7, 1.1, 0.3)
    target = R @ np.diag([0.62, 0.28, 0.10]) @ R.T
    res_mc = sample_orientations_bingham(2500, target, refine=False, seed=202)
    assert res_mc.error_a2_frobenius < 0.04

    res_ref = sample_orientations_bingham(45, target, refine=True, seed=202)
    assert res_ref.error_a2_frobenius < 1e-4

    # Strongly concentrated 3D target (small lambda_3 = 0.01) - zero NaN/overflow
    sharp = R @ np.diag([0.93, 0.06, 0.01]) @ R.T
    res_sharp = sample_orientations_bingham(50, sharp, refine=True, seed=303)
    assert np.all(np.isfinite(res_sharp.orientations))
    assert res_sharp.error_a2_frobenius < 1e-3

    # Reproducibility check
    res_rep = sample_orientations_bingham(45, target, refine=True, seed=202)
    assert np.array_equal(res_ref.orientations, res_rep.orientations)


def test_bingham_joint_a2_and_a4_matching() -> None:
    # Build a realizable bimodal 3D ground-truth (a2*, a4*) target
    rng = np.random.default_rng(1234)
    n_gt = 2000
    p1 = rng.normal([1.0, 0.2, 0.0], 0.25, size=(n_gt // 2, 3))
    p2 = rng.normal([0.0, 0.9, 0.4], 0.30, size=(n_gt // 2, 3))
    gt = np.vstack((p1, p2))
    gt /= np.linalg.norm(gt, axis=1, keepdims=True)
    target_a2 = compute_orientation_tensor_a2(gt)
    target_a4 = compute_orientation_tensor_a4(gt)

    res = sample_orientations_bingham(
        60, target_a2, target_a4=target_a4, refine=True, max_refine_iters=300, seed=55
    )
    assert res.error_a2_frobenius < 0.01
    assert res.error_a4_frobenius is not None
    assert res.error_a4_frobenius < 0.02


# ---------------------------------------------------------------------------
# 3. Folgar-Tucker Sampler Tests (Target ODF Mode + Flow-Evolution ODE Mode)
# ---------------------------------------------------------------------------


def test_folgar_tucker_degenerate_guards_and_target_odf() -> None:
    # Exact uniaxial
    u = np.array([0.0, 1.0, 0.0])
    res_u = sample_orientations_folgar_tucker(20, np.outer(u, u), seed=1)
    assert np.all(np.isfinite(res_u.orientations))
    assert res_u.error_a2_frobenius < 1e-12
    assert res_u.parameters["regime"] == "uniaxial"

    # Exact planar-isotropic
    a2_pl = np.diag([0.5, 0.5, 0.0])
    res_pl = sample_orientations_folgar_tucker(40, a2_pl, refine=True, seed=2)
    assert np.all(np.isfinite(res_pl.orientations))
    assert res_pl.parameters["regime"] == "planar"
    assert float(np.max(np.abs(res_pl.orientations[:, 2]))) < 1e-12
    assert res_pl.error_a2_frobenius < 1e-4

    # 3D isotropic
    iso = np.eye(3) / 3.0
    res_iso = sample_orientations_folgar_tucker(40, iso, refine=True, seed=3)
    assert res_iso.error_a2_frobenius < 1e-4

    # Joint 2nd + 4th order target matching
    rng = np.random.default_rng(777)
    raw = rng.normal([0.8, 0.5, 0.3], [0.5, 0.35, 0.25], size=(1500, 3))
    raw /= np.linalg.norm(raw, axis=1, keepdims=True)
    t_a2 = compute_orientation_tensor_a2(raw)
    t_a4 = compute_orientation_tensor_a4(raw)

    res_4 = sample_orientations_folgar_tucker(
        60, t_a2, target_a4=t_a4, refine=True, max_refine_iters=300, seed=4
    )
    assert res_4.error_a2_frobenius < 0.01
    assert res_4.error_a4_frobenius is not None
    assert res_4.error_a4_frobenius < 0.02

    # Missing both target_a2 and velocity_gradient raises ValueError
    with pytest.raises(ValueError, match="target_a2 or velocity_gradient"):
        sample_orientations_folgar_tucker(10)


def test_folgar_tucker_flow_evolution_ode_mode() -> None:
    # 1. Simple shear flow v_x = gamma_dot * y => L[0, 1] = 1.0
    L_shear = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    a2_low_ci, _ = evolve_folgar_tucker_ode(L_shear, ci=0.005, strain=8.0)
    a2_high_ci, _ = evolve_folgar_tucker_ode(L_shear, ci=0.10, strain=8.0)

    # Validate mathematical invariants on evolved tensors
    validate_orientation_tensor(a2_low_ci)
    validate_orientation_tensor(a2_high_ci)
    # Fibers align predominantly with the shear flow direction (+x)
    assert a2_low_ci[0, 0] > 0.55
    assert a2_low_ci[0, 0] > a2_high_ci[0, 0]

    # Sample orientations from flow-evolution mode
    res_shear = sample_orientations_folgar_tucker(
        50, velocity_gradient=L_shear, ci=0.01, strain=6.0, refine=True, seed=99
    )
    assert res_shear.parameters["mode"] == "flow_evolution"
    assert res_shear.error_a2_frobenius < 1e-3
    assert res_shear.realized_a2[0, 0] > 0.5

    # 2. Uniaxial extensional flow L = diag(1, -0.5, -0.5)
    L_ext = np.diag([1.0, -0.5, -0.5])
    res_ext = sample_orientations_folgar_tucker(
        40, velocity_gradient=L_ext, ci=0.005, strain=4.0, refine=True, seed=100
    )
    assert res_ext.realized_a2[0, 0] > 0.85
    assert res_ext.error_a2_frobenius < 1e-3


# ---------------------------------------------------------------------------
# 4. End-to-End Orientation-Targeted Chopped-Fiber Packing Verification
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "label,target_a2,method",
    [
        ("uniaxial_z", np.diag([0.0, 0.0, 1.0]), "bingham"),
        ("planar_isotropic_xy", np.diag([0.5, 0.5, 0.0]), "bingham"),
        ("isotropic_3d", np.eye(3) / 3.0, "bingham"),
        ("triaxial_ft", np.diag([0.60, 0.25, 0.15]), "folgar_tucker"),
    ],
)
def test_orientation_targeted_short_fiber_packing_preserves_tensor(
    label: str, target_a2: np.ndarray, method: str
) -> None:
    """Pack chopped fibers initialized from Bingham/Folgar-Tucker into a periodic 3D box
    and verify both zero overlap and tight realized orientation tensor error <= 0.03.
    """
    rve = HybridRVE3D().initialize_box_rve(
        box_dims=(16.0, 16.0, 16.0),
        boundary_type=BoundaryType.PERIODIC,
    )
    rve.add_fibers(
        num_fibers=24,
        avg_diam=0.9,
        fiber_length=4.5,
        continuous=False,
        target_orientation_tensor=target_a2,
        orientation_method=method,
        orientation_refine=True,
        youngs_modulus=50.0,
        seed=42,
    )

    solver = DeformableCylinderPackingSolver3D(
        min_spacing_ratio=0.05,
        iterations_max=600,
    )
    pack_res = solver.solve(rve.cylinders, rve.domain)
    assert pack_res.converged, f"{label} failed to converge (max_ov={pack_res.max_overlap})"

    vrep = verify_cylinder_packing(rve.cylinders, rve.domain, min_gap=0.0)
    assert vrep.passed, f"{label} verification failed: {vrep}"

    # Compute exact chord orientation tensor of packed deformed fibers
    chords = []
    for cyl in rve.cylinders:
        ends = cyl.get_centerline_points(np.array([0.0, cyl.length]))
        ch = ends[1] - ends[0]
        ch /= float(np.linalg.norm(ch))
        chords.append(ch)
    realized_a2 = compute_orientation_tensor_a2(np.asarray(chords))
    err_f = float(np.linalg.norm(realized_a2 - target_a2, ord="fro"))
    assert err_f <= 0.03, f"{label}: ||a2 - a2*||_F = {err_f:.4f} > 0.03"


def test_orientation_targeted_short_fiber_packing_preserves_a2_and_a4() -> None:
    """Pack chopped fibers matching joint (a2*, a4*) target and verify realized
    tensors after full non-overlapping relaxation satisfy ||a2 - a2*||_F <= 0.03
    and ||a4 - a4*||_F <= 0.06.
    """
    rng = np.random.default_rng(2026)
    p1 = rng.normal([1.0, 0.0, 0.2], 0.25, size=(1000, 3))
    p2 = rng.normal([0.0, 1.0, 0.2], 0.25, size=(1000, 3))
    gt = np.vstack((p1, p2))
    gt /= np.linalg.norm(gt, axis=1, keepdims=True)
    target_a2 = compute_orientation_tensor_a2(gt)
    target_a4 = compute_orientation_tensor_a4(gt)

    rve = HybridRVE3D().initialize_box_rve(
        box_dims=(18.0, 18.0, 18.0),
        boundary_type=BoundaryType.PERIODIC,
    )
    rve.add_fibers(
        num_fibers=30,
        avg_diam=0.9,
        fiber_length=4.5,
        continuous=False,
        target_orientation_tensor=target_a2,
        target_orientation_tensor_4=target_a4,
        orientation_method="folgar_tucker",
        orientation_refine=True,
        youngs_modulus=50.0,
        seed=88,
    )

    solver = DeformableCylinderPackingSolver3D(
        min_spacing_ratio=0.05,
        iterations_max=600,
    )
    pack_res = solver.solve(rve.cylinders, rve.domain)
    assert pack_res.converged
    vrep = verify_cylinder_packing(rve.cylinders, rve.domain, min_gap=0.0)
    assert vrep.passed

    chords = []
    for cyl in rve.cylinders:
        ends = cyl.get_centerline_points(np.array([0.0, cyl.length]))
        ch = ends[1] - ends[0]
        ch /= float(np.linalg.norm(ch))
        chords.append(ch)
    chords_arr = np.asarray(chords)
    realized_a2 = compute_orientation_tensor_a2(chords_arr)
    realized_a4 = compute_orientation_tensor_a4(chords_arr)
    err_a2 = float(np.linalg.norm(realized_a2 - target_a2, ord="fro"))
    err_a4 = float(np.linalg.norm(realized_a4 - target_a4))
    assert err_a2 <= 0.03, f"||a2 - a2*||_F = {err_a2:.4f} > 0.03"
    assert err_a4 <= 0.06, f"||a4 - a4*||_F = {err_a4:.4f} > 0.06"
