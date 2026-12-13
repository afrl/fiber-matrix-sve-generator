"""Integration tests for Advani-Tucker orientation-tensor targeted short-fiber packing
in DeformableCylinderRVE3D (including aligned_mode guard and 3-axis length-fit validation).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from fiber_matrix.generation.cylinder_packing_3d import (
    DeformableCylinderRVE3D,
    verify_cylinder_packing,
)
from fiber_matrix.generation.orientation_sampling import (
    compute_orientation_tensor_a2,
    compute_orientation_tensor_a4,
    hybrid_closure_a4,
)
from fiber_matrix.models.boundary import BoundaryType


def _realized_tensors_from_cylinders(rve: DeformableCylinderRVE3D):
    """Compute exact realized Advani-Tucker a2 and a4 from deformed cylinder tangents."""
    s_grid_pts = []
    weights = []
    for cyl in rve.cylinders:
        s_vals = np.linspace(0.0, cyl.length, 33)
        tans = cyl.get_centerline_tangents(s_vals)
        ds = cyl.length / 32.0
        w = np.full(len(s_vals), ds, dtype=np.float64)
        w[0] *= 0.5
        w[-1] *= 0.5
        s_grid_pts.append(tans)
        weights.append(w)
    all_tans = np.vstack(s_grid_pts)
    all_w = np.concatenate(weights)
    return (
        compute_orientation_tensor_a2(all_tans, weights=all_w),
        compute_orientation_tensor_a4(all_tans, weights=all_w),
    )


def test_uniaxial_x_orientation_tensor_no_z_collapse() -> None:
    """Uniaxial target along +x must NOT collapse fiber midpoints onto z = Lz/2."""
    target_a2 = np.diag([1.0, 0.0, 0.0])
    rve = DeformableCylinderRVE3D()
    rve.initialize_box_rve(
        num_fibers=18,
        vf=0.06,
        avg_diam=0.6,
        aspect_ratios=(1.0, 1.0, 1.0),
        fiber_length_ratio=0.35,
        boundary_type=BoundaryType.PERIODIC,
        target_orientation_tensor=target_a2,
        orientation_method="bingham",
        orientation_refine=True,
        seed=42,
    )
    # Critical SPEC fix: aligned_mode must be False when target_orientation_tensor is given
    z_mids = np.array([c.midpoint[2] for c in rve.cylinders])
    lz = float(rve.domain.dims[2])
    assert float(np.std(z_mids)) > 0.10 * lz, (
        "Fibers collapsed onto z midplane; aligned_mode was not guarded against target_orientation_tensor!"
    )

    pack_res = rve.solve(min_spacing_ratio=0.05, iterations_max=600)
    assert pack_res.converged
    ver = verify_cylinder_packing(rve.cylinders, rve.domain)
    assert ver.passed

    realized_a2, _ = _realized_tensors_from_cylinders(rve)
    err_a2 = float(np.linalg.norm(realized_a2 - target_a2, ord="fro"))
    assert err_a2 <= 0.03


def test_planar_isotropic_orientation_tensor_packing_bingham() -> None:
    """Planar-isotropic target diag(0.5, 0.5, 0.0) packs cleanly with ||a2 - a2*||_F <= 0.03."""
    target_a2 = np.diag([0.5, 0.5, 0.0])
    rve = DeformableCylinderRVE3D()
    rve.initialize_box_rve(
        num_fibers=24,
        vf=0.06,
        avg_diam=0.5,
        aspect_ratios=(1.0, 1.0, 1.0),
        fiber_length_ratio=0.35,
        boundary_type=BoundaryType.PERIODIC,
        target_orientation_tensor=target_a2,
        orientation_method="bingham",
        orientation_refine=True,
        seed=101,
    )
    pack_res = rve.solve(min_spacing_ratio=0.05, iterations_max=600)
    assert pack_res.converged
    ver = verify_cylinder_packing(rve.cylinders, rve.domain)
    assert ver.passed

    realized_a2, _ = _realized_tensors_from_cylinders(rve)
    err_a2 = float(np.linalg.norm(realized_a2 - target_a2, ord="fro"))
    assert err_a2 <= 0.03


@pytest.mark.parametrize("method", ["bingham", "folgar_tucker"])
def test_3d_isotropic_orientation_tensor_packing(method: str) -> None:
    """3D isotropic target I/3 packs cleanly with Bingham and Folgar-Tucker samplers."""
    target_a2 = np.eye(3) / 3.0
    rve = DeformableCylinderRVE3D()
    rve.initialize_box_rve(
        num_fibers=30,
        vf=0.06,
        avg_diam=0.5,
        aspect_ratios=(1.0, 1.0, 1.0),
        fiber_length_ratio=0.32,
        boundary_type=BoundaryType.PERIODIC,
        target_orientation_tensor=target_a2,
        orientation_method=method,
        orientation_refine=True,
        seed=2026,
    )
    pack_res = rve.solve(min_spacing_ratio=0.05, iterations_max=800)
    assert pack_res.converged
    ver = verify_cylinder_packing(rve.cylinders, rve.domain)
    assert ver.passed

    realized_a2, _ = _realized_tensors_from_cylinders(rve)
    err_a2 = float(np.linalg.norm(realized_a2 - target_a2, ord="fro"))
    assert err_a2 <= 0.03


def test_fourth_order_orientation_tensor_target_packing() -> None:
    """Anisotropic 3D target specifying both a2 and feasible a4 matches within tolerances."""
    # Construct a guaranteed-feasible target (a2, a4) from a known reference ensemble
    rng = np.random.default_rng(55)
    raw = rng.normal(size=(400, 3)) * np.array([2.2, 1.2, 0.8])
    ref_dirs = raw / np.linalg.norm(raw, axis=1, keepdims=True)
    target_a2 = compute_orientation_tensor_a2(ref_dirs)
    target_a4 = compute_orientation_tensor_a4(ref_dirs)

    rve = DeformableCylinderRVE3D()
    rve.initialize_box_rve(
        num_fibers=32,
        vf=0.05,
        avg_diam=0.5,
        aspect_ratios=(1.0, 1.0, 1.0),
        fiber_length_ratio=0.30,
        boundary_type=BoundaryType.PERIODIC,
        target_orientation_tensor=target_a2,
        target_orientation_tensor_4=target_a4,
        orientation_method="bingham",
        orientation_refine=True,
        seed=88,
    )
    pack_res = rve.solve(min_spacing_ratio=0.05, iterations_max=800)
    assert pack_res.converged
    ver = verify_cylinder_packing(rve.cylinders, rve.domain)
    assert ver.passed

    realized_a2, realized_a4 = _realized_tensors_from_cylinders(rve)
    err_a2 = float(np.linalg.norm(realized_a2 - target_a2, ord="fro"))
    err_a4 = float(np.linalg.norm(realized_a4 - target_a4))
    assert err_a2 <= 0.03
    assert err_a4 <= 0.06


def test_three_axis_geometric_length_fit_validation() -> None:
    """Chopped fibers oriented along X or Y must be validated against Lx and Ly (not only Lz)."""
    # Periodic X axis: fiber along +x with L=4.5, r=0.5 -> 4.5 + 1.0 = 5.5 >= Lx=5.0 -> ValueError
    rve = DeformableCylinderRVE3D()
    with pytest.raises(ValueError, match="Lx"):
        rve.initialize_box_rve(
            num_fibers=2,
            vf=0.05,
            avg_diam=1.0,
            box_dims=(5.0, 10.0, 10.0),
            fiber_length=4.5,
            boundary_type=BoundaryType.PERIODIC,
            initial_orientations=[[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        )

    # Finite Y axis: fiber along +y with L=5.1 > Ly=5.0 -> ValueError
    with pytest.raises(ValueError, match="Ly"):
        rve.initialize_box_rve(
            num_fibers=2,
            vf=0.05,
            avg_diam=1.0,
            box_dims=(10.0, 5.0, 10.0),
            fiber_length=5.1,
            boundary_type=BoundaryType.FINITE,
            initial_orientations=[[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
        )

    # Valid fit along +x in periodic box (4.0 * 1 + 2 * 0.4 = 4.8 < 5.0)
    rve.initialize_box_rve(
        num_fibers=2,
        vf=0.04,
        avg_diam=0.8,
        box_dims=(5.0, 10.0, 10.0),
        fiber_length=4.0,
        boundary_type=BoundaryType.PERIODIC,
        initial_orientations=[[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        seed=1,
    )
    assert len(rve.cylinders) == 2


def test_orientation_tensor_argument_validation() -> None:
    rve = DeformableCylinderRVE3D()
    iso = np.eye(3) / 3.0

    # continuous=True incompatible with target_orientation_tensor
    with pytest.raises(ValueError, match="continuous=False"):
        rve.initialize_box_rve(
            num_fibers=4,
            vf=0.1,
            avg_diam=1.0,
            continuous=True,
            target_orientation_tensor=iso,
        )

    # Cannot pass both initial_orientations and target_orientation_tensor
    with pytest.raises(ValueError, match="Cannot specify both"):
        rve.initialize_box_rve(
            num_fibers=2,
            vf=0.05,
            avg_diam=0.5,
            aspect_ratios=(1.0, 1.0, 1.0),
            fiber_length_ratio=0.35,
            initial_orientations=[[0, 0, 1], [0, 0, 1]],
            target_orientation_tensor=iso,
        )

    # target_orientation_tensor_4 without target_orientation_tensor
    with pytest.raises(ValueError, match="requires target_orientation_tensor"):
        rve.initialize_box_rve(
            num_fibers=4,
            vf=0.05,
            avg_diam=0.5,
            target_orientation_tensor_4=hybrid_closure_a4(iso),
        )

    # Unknown method
    with pytest.raises(ValueError, match="Unsupported orientation_method"):
        rve.initialize_box_rve(
            num_fibers=4,
            vf=0.05,
            avg_diam=0.5,
            aspect_ratios=(1.0, 1.0, 1.0),
            fiber_length_ratio=0.35,
            target_orientation_tensor=iso,
            orientation_method="invalid_sampler",
        )
