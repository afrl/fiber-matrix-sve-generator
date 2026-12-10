"""Synthetic irregular closed NURBS ("Nerds candy kernel") particle generator.

Designed around a scan-statistics-ready ``ParticleShapeDescriptor`` dataclass
so future statistical surrogates can either supply descriptor parameters or
predict NURBS control nets directly via ``ClosedNURBSShape.from_control_net``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Tuple

import numpy as np

from fiber_matrix.models.nurbs import (
    ClosedNURBSShape,
    NURBSSurface,
    make_clamped_uniform_knots,
    make_periodic_uniform_knots,
)


@dataclass(frozen=True)
class ParticleShapeDescriptor:
    """Scan-statistics-ready shape descriptor for synthetic 3D NURBS particles.

    Attributes
    ----------
    equivalent_radius : float
        Target volume-equivalent sphere radius ``R_eq = (3V / (4*pi))^(1/3)``.
    aspect_ratios : Tuple[float, float, float]
        Zingg-like triaxial principal axis ratios ``(a, b, c)``.
    roughness : float
        Overall multi-mode radial lobe amplitude in ``[0.0, 0.5)``.
    lobe_modes : int
        Maximum spherical-harmonic degree ``l_max >= 2``.
    lobe_amplitudes : Optional[Tuple[float, ...]]
        Optional explicit amplitude spectrum for harmonic degrees ``2..lobe_modes``.
    angularity : float
        Non-uniform rational NURBS weight modulation amplitude in ``[0.0, 0.9)``.
    num_u : int
        Number of polar (latitude) control rows (``>= degree_u + 2``).
    num_v : int
        Number of unique azimuthal (longitude) control columns (``>= degree_v + 2``).
    degree_u : int
        B-spline degree in the polar direction (default 3).
    degree_v : int
        B-spline degree in the periodic azimuthal direction (default 3).
    seed : Optional[int]
        Random seed for deterministic generation; if ``None``, draws from NumPy's
        global RNG state.
    """

    equivalent_radius: float = 1.0
    aspect_ratios: Tuple[float, float, float] = (1.30, 1.0, 0.72)
    roughness: float = 0.22
    lobe_modes: int = 4
    lobe_amplitudes: Optional[Tuple[float, ...]] = None
    angularity: float = 0.45
    num_u: int = 10
    num_v: int = 14
    degree_u: int = 3
    degree_v: int = 3
    seed: Optional[int] = None


def _validate_descriptor(desc: ParticleShapeDescriptor) -> Tuple[float, float, float]:
    """Validate all descriptor invariants and return normalized triaxial ratios."""
    if not np.isfinite(desc.equivalent_radius) or desc.equivalent_radius <= 0.0:
        raise ValueError(
            f"equivalent_radius must be finite and > 0, got {desc.equivalent_radius}."
        )

    if len(desc.aspect_ratios) != 3:
        raise ValueError(
            f"aspect_ratios must have length 3, got {len(desc.aspect_ratios)}."
        )
    ar = tuple(float(v) for v in desc.aspect_ratios)
    if not all(math.isfinite(v) and v > 0.0 for v in ar):
        raise ValueError(f"aspect_ratios must be strictly positive finite values, got {ar}.")

    if not math.isfinite(desc.roughness) or not (0.0 <= desc.roughness < 0.5):
        raise ValueError(f"roughness must be in [0.0, 0.5), got {desc.roughness}.")

    if isinstance(desc.lobe_modes, bool) or desc.lobe_modes < 2:
        raise ValueError(f"lobe_modes must be an integer >= 2, got {desc.lobe_modes}.")

    if desc.lobe_amplitudes is not None:
        expected_len = desc.lobe_modes - 1
        if len(desc.lobe_amplitudes) != expected_len:
            raise ValueError(
                f"lobe_amplitudes must have length lobe_modes - 1 = {expected_len}, "
                f"got {len(desc.lobe_amplitudes)}."
            )
        if not all(math.isfinite(float(a)) and float(a) >= 0.0 for a in desc.lobe_amplitudes):
            raise ValueError("All lobe_amplitudes must be finite and non-negative.")

    if not math.isfinite(desc.angularity) or not (0.0 <= desc.angularity < 0.9):
        raise ValueError(f"angularity must be in [0.0, 0.9), got {desc.angularity}.")

    if isinstance(desc.degree_u, bool) or desc.degree_u < 1:
        raise ValueError(f"degree_u must be an integer >= 1, got {desc.degree_u}.")
    if isinstance(desc.degree_v, bool) or desc.degree_v < 1:
        raise ValueError(f"degree_v must be an integer >= 1, got {desc.degree_v}.")

    if isinstance(desc.num_u, bool) or desc.num_u < desc.degree_u + 2:
        raise ValueError(
            f"num_u ({desc.num_u}) must be >= degree_u + 2 ({desc.degree_u + 2})."
        )
    if isinstance(desc.num_v, bool) or desc.num_v < desc.degree_v + 2:
        raise ValueError(
            f"num_v ({desc.num_v}) must be >= degree_v + 2 ({desc.degree_v + 2})."
        )

    geom_mean = (ar[0] * ar[1] * ar[2]) ** (1.0 / 3.0)
    return (ar[0] / geom_mean, ar[1] / geom_mean, ar[2] / geom_mean)


def _associated_legendre(l: int, m: int, x: np.ndarray) -> np.ndarray:
    """Evaluate associated Legendre polynomial ``P_l^m(x)`` from scratch for ``0 <= m <= l``."""
    pmm = np.ones_like(x, dtype=np.float64)
    if m > 0:
        somx2 = np.sqrt(np.maximum(0.0, 1.0 - x * x))
        fact = 1.0
        for _ in range(m):
            pmm = -pmm * fact * somx2
            fact += 2.0
    if l == m:
        return pmm

    pmmp1 = x * (2.0 * m + 1.0) * pmm
    if l == m + 1:
        return pmmp1

    pll = pmmp1
    for ll in range(m + 2, l + 1):
        pll = ((2.0 * ll - 1.0) * x * pmmp1 - (ll + m - 1.0) * pmm) / float(ll - m)
        pmm = pmmp1
        pmmp1 = pll
    return pll


def _real_spherical_harmonic(
    l: int, m: int, theta: np.ndarray, phi: np.ndarray
) -> np.ndarray:
    """Evaluate orthonormal real spherical harmonic ``Y_l^m(theta, phi)``."""
    abs_m = abs(m)
    norm = math.sqrt(
        (2.0 * l + 1.0)
        / (4.0 * math.pi)
        * math.factorial(l - abs_m)
        / math.factorial(l + abs_m)
    )
    plm = _associated_legendre(l, abs_m, np.cos(theta))
    if m == 0:
        return norm * plm
    if m > 0:
        return math.sqrt(2.0) * norm * plm * np.cos(abs_m * phi)
    return math.sqrt(2.0) * norm * plm * np.sin(abs_m * phi)


def _sample_radial_field(
    theta: np.ndarray,
    phi: np.ndarray,
    roughness: float,
    lobe_modes: int,
    lobe_amplitudes: Optional[Tuple[float, ...]],
    rng: np.random.Generator,
) -> np.ndarray:
    """Evaluate smooth multi-lobe spherical-harmonic + candy-bump radial field."""
    delta = np.zeros_like(theta, dtype=np.float64)
    if roughness <= 0.0 and lobe_amplitudes is None:
        return np.ones_like(theta, dtype=np.float64)

    degrees = list(range(2, lobe_modes + 1))
    if lobe_amplitudes is not None:
        amps = [float(a) for a in lobe_amplitudes]
    else:
        raw_weights = np.array([1.0 / (float(l) ** 0.85) for l in degrees], dtype=np.float64)
        rms_scale = float(np.linalg.norm(raw_weights))
        amps = [float(roughness * w / rms_scale) for w in raw_weights]

    # 1. Real spherical harmonic expansion (C-infinity smooth at both poles and across seam)
    for l, amp_l in zip(degrees, amps):
        if amp_l <= 0.0:
            continue
        coeffs = rng.normal(0.0, 1.0, size=2 * l + 1)
        c_norm = float(np.linalg.norm(coeffs))
        if c_norm > 0.0:
            # Normalize so expected point-wise RMS equals amp_l
            coeffs *= math.sqrt(4.0 * math.pi) * amp_l / c_norm
        for idx, m in enumerate(range(-l, l + 1)):
            delta += coeffs[idx] * _real_spherical_harmonic(l, m, theta, phi)

    # 2. Localized Nerds-kernel directional bumps (depends only on dot product u . d_k)
    if roughness > 0.0:
        ux = np.sin(theta) * np.cos(phi)
        uy = np.sin(theta) * np.sin(phi)
        uz = np.cos(theta)
        num_bumps = 4
        for _ in range(num_bumps):
            d = rng.normal(0.0, 1.0, size=3)
            d_len = float(np.linalg.norm(d))
            if d_len < 1e-12:
                d = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            else:
                d /= d_len
            dot = ux * d[0] + uy * d[1] + uz * d[2]
            sigma = float(rng.uniform(0.38, 0.68))
            bump_amp = float(rng.uniform(0.22, 0.45) * roughness)
            sign = 1.0 if rng.random() >= 0.35 else -0.75
            delta += sign * bump_amp * np.exp(-np.maximum(0.0, 1.0 - dot) / (sigma * sigma))

    # Guarantee strictly star-shaped, non-self-intersecting geometry
    return np.clip(1.0 + delta, 0.50, 1.65)


def generate_nerds_nurbs_particle(
    descriptor: ParticleShapeDescriptor,
) -> ClosedNURBSShape:
    """Generate a watertight, genuinely irregular, volume-calibrated closed NURBS particle.

    The returned ``ClosedNURBSShape`` has:
      - exact north/south pole closure and C1 periodic azimuthal seam closure,
      - non-uniform rational NURBS weights controlled by ``descriptor.angularity``,
      - volumetric centroid centered at ``(0, 0, 0)``,
      - enclosed volume calibrated to ``(4/3) * pi * descriptor.equivalent_radius**3``,
      - strict scale invariance across arbitrary ``equivalent_radius`` values.
    """
    ax, ay, az = _validate_descriptor(descriptor)

    if descriptor.seed is not None:
        rng = np.random.default_rng(int(descriptor.seed))
    else:
        seed_val = int(np.random.randint(0, 2**31 - 1))
        rng = np.random.default_rng(seed_val)

    nu = int(descriptor.num_u)
    nv_unique = int(descriptor.num_v)
    pu = int(descriptor.degree_u)
    pv = int(descriptor.degree_v)
    nv_total = nv_unique + pv

    knots_u = make_clamped_uniform_knots(nu, pu)
    knots_v = make_periodic_uniform_knots(nv_unique, pv)

    # Parameter grid for unique control points at unit scale
    thetas = np.linspace(0.0, math.pi, nu, dtype=np.float64)
    phis = np.linspace(0.0, 2.0 * math.pi, nv_unique, endpoint=False, dtype=np.float64)
    theta_grid, phi_grid = np.meshgrid(thetas, phis, indexing="ij")

    # Smooth radial lobe field evaluated on the unit sphere
    radial = _sample_radial_field(
        theta=theta_grid,
        phi=phi_grid,
        roughness=float(descriptor.roughness),
        lobe_modes=int(descriptor.lobe_modes),
        lobe_amplitudes=descriptor.lobe_amplitudes,
        rng=rng,
    )

    ux = np.sin(theta_grid) * np.cos(phi_grid)
    uy = np.sin(theta_grid) * np.sin(phi_grid)
    uz = np.cos(theta_grid)

    ctrl_unique = np.empty((nu, nv_unique, 3), dtype=np.float64)
    ctrl_unique[:, :, 0] = radial * ax * ux
    ctrl_unique[:, :, 1] = radial * ay * uy
    ctrl_unique[:, :, 2] = radial * az * uz

    # Enforce exact collapsed north and south poles (all columns identical at row 0 and row -1)
    p_north = np.mean(ctrl_unique[0], axis=0)
    p_south = np.mean(ctrl_unique[-1], axis=0)
    ctrl_unique[0, :, :] = p_north
    ctrl_unique[-1, :, :] = p_south

    # Non-uniform positive rational NURBS weights creating ridges/facets
    weights_unique = np.ones((nu, nv_unique), dtype=np.float64)
    ang = float(descriptor.angularity)
    if ang > 0.0:
        raw_w = rng.uniform(-1.0, 1.0, size=(nu - 2, nv_unique))
        # Stretch range so extreme weights reach full +/- angularity modulation
        w_min = float(np.min(raw_w))
        w_max = float(np.max(raw_w))
        if w_max - w_min > 1e-12:
            raw_w = 2.0 * (raw_w - w_min) / (w_max - w_min) - 1.0
        weights_unique[1:-1, :] = 1.0 + ang * raw_w
        # Uniform positive weights at north and south poles
        w_north = 1.0 + 0.35 * ang * float(rng.uniform(-1.0, 1.0))
        w_south = 1.0 + 0.35 * ang * float(rng.uniform(-1.0, 1.0))
        weights_unique[0, :] = max(0.1, w_north)
        weights_unique[-1, :] = max(0.1, w_south)

    # Periodic azimuthal wrap: repeat first degree_v columns at the end
    ctrl = np.empty((nu, nv_total, 3), dtype=np.float64)
    ctrl[:, :nv_unique, :] = ctrl_unique
    ctrl[:, nv_unique:, :] = ctrl_unique[:, :pv, :]

    weights = np.empty((nu, nv_total), dtype=np.float64)
    weights[:, :nv_unique] = weights_unique
    weights[:, nv_unique:] = weights_unique[:, :pv]

    # Calibrate centroid to (0, 0, 0) and exact enclosed volume to (4/3)*pi*R_eq^3.
    # Because NURBS surfaces are affinely invariant under uniform translation/scaling
    # of control points, this achieves exact calibration and strict scale invariance.
    surf_unit = NURBSSurface(ctrl, weights, knots_u, knots_v, pu, pv)
    shape_unit = ClosedNURBSShape(surf_unit, validate=False)
    metrics_unit = shape_unit.compute_shape_metrics()

    scale_factor = float(descriptor.equivalent_radius) / metrics_unit.equivalent_radius
    ctrl_calibrated = (ctrl - metrics_unit.centroid[np.newaxis, np.newaxis, :]) * scale_factor

    # Re-enforce exact pole identity and periodic wrap after floating-point calibration
    ctrl_calibrated[0, :, :] = ctrl_calibrated[0, 0, :]
    ctrl_calibrated[-1, :, :] = ctrl_calibrated[-1, 0, :]
    ctrl_calibrated[:, nv_unique:, :] = ctrl_calibrated[:, :pv, :]

    return ClosedNURBSShape.from_control_net(
        control_points=ctrl_calibrated,
        weights=weights,
        knots_u=knots_u,
        knots_v=knots_v,
        degree_u=pu,
        degree_v=pv,
    )
