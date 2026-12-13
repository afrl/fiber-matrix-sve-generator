"""Advani-Tucker orientation-tensor validation and fiber orientation sampling.

Implements pure Python/NumPy/SciPy orientation-tensor validation, tensor evaluation,
Bingham distribution sampling (Kent-Ganeiber-Mardia ACG rejection sampling),
Folgar-Tucker distribution sampling (target-tensor 4th-order maximum-entropy ODF
mode and Jeffery/Folgar-Tucker flow-evolution ODE mode), rank-deficient degenerate
guards (exact uniaxial and exact planar distributions), and Riemannian projected
gradient refinement on ``(S^2)^N`` and ``(S^1)^N``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Dict, Optional, Tuple

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, least_squares
from scipy.special import ive


# ---------------------------------------------------------------------------
# Result dataclass & Advani-Tucker tensor utilities
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OrientationSampleResult:
    """Result returned by orientation-tensor sampling routines."""

    orientations: np.ndarray
    method: str
    target_a2: np.ndarray
    realized_a2: np.ndarray
    error_a2_frobenius: float
    realized_a4: np.ndarray
    target_a4: Optional[np.ndarray] = None
    error_a4_frobenius: Optional[float] = None
    refined: bool = False
    refine_iterations: int = 0
    parameters: Dict[str, Any] = field(default_factory=dict)


def compute_orientation_tensor_a2(
    orientations: np.ndarray, weights: Optional[np.ndarray] = None
) -> np.ndarray:
    """Compute the Advani-Tucker second-order orientation tensor ``a_ij``.

    .. math::
        a_{ij} = \\frac{1}{\\sum_k w_k} \\sum_{k=1}^N w_k p_i^{(k)} p_j^{(k)}.
    """
    pts = np.asarray(orientations, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] == 0:
        raise ValueError(
            f"orientations must have shape (N, 3) with N >= 1, got {pts.shape}."
        )
    norms = np.linalg.norm(pts, axis=1, keepdims=True)
    if np.any(norms <= 0.0) or not np.all(np.isfinite(pts)):
        raise ValueError("orientations must contain finite non-zero 3D vectors.")
    u = pts / norms

    if weights is None:
        a2 = (u.T @ u) / float(u.shape[0])
    else:
        w = np.asarray(weights, dtype=np.float64).ravel()
        if w.shape != (u.shape[0],) or not np.all(np.isfinite(w)) or np.any(w < 0.0):
            raise ValueError("weights must be finite non-negative values of length N.")
        w_sum = float(np.sum(w))
        if w_sum <= 0.0:
            raise ValueError("weights must have a strictly positive sum.")
        a2 = ((u * w[:, np.newaxis]).T @ u) / w_sum

    return 0.5 * (a2 + a2.T)


def compute_orientation_tensor_a4(
    orientations: np.ndarray, weights: Optional[np.ndarray] = None
) -> np.ndarray:
    """Compute the Advani-Tucker fourth-order orientation tensor ``a_ijkl``.

    .. math::
        a_{ijkl} = \\frac{1}{\\sum_k w_k} \\sum_{k=1}^N w_k p_i^{(k)} p_j^{(k)} p_k^{(k)} p_l^{(k)}.
    """
    pts = np.asarray(orientations, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] == 0:
        raise ValueError(
            f"orientations must have shape (N, 3) with N >= 1, got {pts.shape}."
        )
    norms = np.linalg.norm(pts, axis=1, keepdims=True)
    if np.any(norms <= 0.0) or not np.all(np.isfinite(pts)):
        raise ValueError("orientations must contain finite non-zero 3D vectors.")
    u = pts / norms

    if weights is None:
        a4 = np.einsum("ni,nj,nk,nl->ijkl", u, u, u, u) / float(u.shape[0])
    else:
        w = np.asarray(weights, dtype=np.float64).ravel()
        if w.shape != (u.shape[0],) or not np.all(np.isfinite(w)) or np.any(w < 0.0):
            raise ValueError("weights must be finite non-negative values of length N.")
        w_sum = float(np.sum(w))
        if w_sum <= 0.0:
            raise ValueError("weights must have a strictly positive sum.")
        a4 = np.einsum("n,ni,nj,nk,nl->ijkl", w, u, u, u, u) / w_sum

    return a4


def linear_closure_a4(a2: np.ndarray) -> np.ndarray:
    """Compute Hand's exact totally-symmetric linear fourth-order closure ``a_ijkl``."""
    a = 0.5 * (np.asarray(a2, dtype=np.float64) + np.asarray(a2, dtype=np.float64).T)
    eye = np.eye(3, dtype=np.float64)
    d_ij_kl = np.einsum("ij,kl->ijkl", eye, eye)
    d_ik_jl = np.einsum("ik,jl->ijkl", eye, eye)
    d_il_jk = np.einsum("il,jk->ijkl", eye, eye)

    term_iso = -(1.0 / 35.0) * (d_ij_kl + d_ik_jl + d_il_jk)
    term_lin = (1.0 / 7.0) * (
        np.einsum("ij,kl->ijkl", a, eye)
        + np.einsum("ik,jl->ijkl", a, eye)
        + np.einsum("il,jk->ijkl", a, eye)
        + np.einsum("kl,ij->ijkl", a, eye)
        + np.einsum("jl,ik->ijkl", a, eye)
        + np.einsum("jk,il->ijkl", a, eye)
    )
    return term_iso + term_lin


def hybrid_closure_a4(a2: np.ndarray) -> np.ndarray:
    """Compute Advani-Tucker hybrid closure ``a_ijkl = (1 - f) a_lin + f a_quad``."""
    a = 0.5 * (np.asarray(a2, dtype=np.float64) + np.asarray(a2, dtype=np.float64).T)
    det_a = float(np.linalg.det(a))
    f = float(np.clip(1.0 - 27.0 * det_a, 0.0, 1.0))
    a_lin = linear_closure_a4(a)
    a_quad = np.einsum("ij,kl->ijkl", a, a)
    return (1.0 - f) * a_lin + f * a_quad


def validate_orientation_tensor(
    target_a2: np.ndarray,
    target_a4: Optional[np.ndarray] = None,
    *,
    tol: float = 1e-6,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Validate Advani-Tucker second-order (and optional fourth-order) orientation tensors.

    Checks:
    - ``target_a2`` is ``(3, 3)`` finite, symmetric (``||a2 - a2.T||_F <= tol``),
      positive semi-definite (``lambda_min >= -1e-8``), and has unit trace
      (``|tr(a2) - 1| <= tol``).
    - If ``target_a4`` is given, checks shape ``(3, 3, 3, 3)``, finiteness,
      total symmetry under all index permutations, and exact contraction
      ``sum_k a_{ijkk} = a_{ij}``.
    """
    a2 = np.asarray(target_a2, dtype=np.float64)
    if a2.shape != (3, 3):
        raise ValueError(f"target_a2 must have shape (3, 3), got {a2.shape}.")
    if not np.all(np.isfinite(a2)):
        raise ValueError("target_a2 must contain only finite values.")

    sym_err = float(np.linalg.norm(a2 - a2.T, ord="fro"))
    if sym_err > tol:
        raise ValueError(
            f"target_a2 must be symmetric (||a2 - a2.T||_F = {sym_err:.3e} > {tol:.3e})."
        )

    a2_sym = 0.5 * (a2 + a2.T)
    tr_err = abs(float(np.trace(a2_sym)) - 1.0)
    if tr_err > tol:
        raise ValueError(
            f"target_a2 must have unit trace (|tr(a2) - 1| = {tr_err:.3e} > {tol:.3e})."
        )

    eigvals = np.linalg.eigvalsh(a2_sym)
    psd_tol = max(1e-8, tol)
    if float(eigvals[0]) < -psd_tol:
        raise ValueError(
            f"target_a2 must be positive semi-definite (lambda_min = {eigvals[0]:.3e} < -{psd_tol:.3e})."
        )

    # Clean tiny numerical drift while keeping exact symmetry & unit trace
    a2_clean = a2_sym.copy()
    tr = float(np.trace(a2_clean))
    if tr > 0.0:
        a2_clean /= tr

    if target_a4 is None:
        return a2_clean, None

    a4 = np.asarray(target_a4, dtype=np.float64)
    if a4.shape != (3, 3, 3, 3):
        raise ValueError(f"target_a4 must have shape (3, 3, 3, 3), got {a4.shape}.")
    if not np.all(np.isfinite(a4)):
        raise ValueError("target_a4 must contain only finite values.")

    # Adjacent transpositions (0,1), (1,2), (2,3) generate the full symmetric group S_4.
    a4_sym_tol = max(tol, 1e-6)
    for axes in ((1, 0, 2, 3), (0, 2, 1, 3), (0, 1, 3, 2)):
        err = float(np.max(np.abs(a4 - np.transpose(a4, axes))))
        if err > a4_sym_tol:
            raise ValueError(
                f"target_a4 must be totally symmetric under index permutations "
                f"(transpose {axes} max error = {err:.3e} > {a4_sym_tol:.3e})."
            )

    contracted = np.einsum("ijkk->ij", a4)
    cont_err = float(np.linalg.norm(contracted - a2_clean, ord="fro"))
    if cont_err > max(10.0 * tol, 1e-5):
        raise ValueError(
            f"target_a4 contraction sum_k a_ijkk must equal target_a2 "
            f"(||contract(a4) - a2||_F = {cont_err:.3e})."
        )

    return a2_clean, a4.copy()


def _validate_num_fibers(num_fibers: int) -> int:
    if (
        isinstance(num_fibers, bool)
        or not isinstance(num_fibers, (int, np.integer))
        or int(num_fibers) < 1
    ):
        raise ValueError(f"num_fibers must be an integer >= 1, got {num_fibers!r}.")
    return int(num_fibers)


def _eigendecompose_descending(a2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return descending eigenvalues ``lam`` and right-handed eigenvectors ``Q`` of ``a2``."""
    vals, vecs = np.linalg.eigh(a2)
    order = np.argsort(vals)[::-1]
    lam = np.maximum(vals[order], 0.0)
    lam_sum = float(np.sum(lam))
    if lam_sum > 0.0:
        lam /= lam_sum
    Q = vecs[:, order].copy()
    if float(np.linalg.det(Q)) < 0.0:
        Q[:, 2] *= -1.0
    return lam, Q


# ---------------------------------------------------------------------------
# 1D & 2D spherical/circular quadrature and Bingham parameter solver
# ---------------------------------------------------------------------------

_GL_NODES_48, _GL_WEIGHTS_48 = np.polynomial.legendre.leggauss(48)
_GL_NODES_24, _GL_WEIGHTS_24 = np.polynomial.legendre.leggauss(24)


def _bingham_moments_3d(z1: float, z2: float) -> Tuple[float, float, float]:
    """Compute exact second moments ``(E[x1^2], E[x2^2], E[x3^2])`` for Bingham ``Z = diag(z1, z2, 0)``.

    Assumes ``z1 >= z2 >= 0``. Analytically integrates the azimuth via
    exponentially scaled modified Bessel functions ``ive(0, alpha)`` and
    ``ive(1, alpha)``, and uses singularity-free ``theta in [0, pi/2]`` split
    Gauss-Legendre quadrature for overflow-free accuracy up to ``z1 = 1e5``.
    """
    dz = max(0.0, float(z1) - float(z2))
    z2_pos = max(0.0, float(z2))

    # Split [0, pi/2] near the peak at theta = 0 when dz is large
    half_pi = 0.5 * math.pi
    if dz > 4.0:
        theta_split = min(half_pi * 0.5, math.sqrt(16.0 / dz))
        intervals = ((0.0, theta_split), (theta_split, half_pi))
    else:
        intervals = ((0.0, half_pi),)

    z_norm = 0.0
    m1 = 0.0
    m2 = 0.0
    m3 = 0.0

    for a, b in intervals:
        mid = 0.5 * (a + b)
        half = 0.5 * (b - a)
        th = mid + half * _GL_NODES_48
        w = half * _GL_WEIGHTS_48

        sin_t = np.sin(th)
        cos_t = np.cos(th)
        sin2 = sin_t * sin_t
        cos2 = cos_t * cos_t

        alpha = 0.5 * z2_pos * sin2
        # Always <= 0 -> zero overflow risk
        g = np.exp(-dz * sin2)
        i0 = ive(0, alpha)
        i1 = ive(1, alpha)

        base = w * sin_t * g
        z_norm += float(np.sum(base * i0))
        m1 += float(np.sum(base * cos2 * i0))
        m2 += float(np.sum(base * 0.5 * sin2 * (i0 + i1)))
        m3 += float(np.sum(base * 0.5 * sin2 * (i0 - i1)))

    if z_norm <= 0.0 or not math.isfinite(z_norm):
        return (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
    return (m1 / z_norm, m2 / z_norm, m3 / z_norm)


def _solve_bingham_params_3d(lam: np.ndarray) -> Tuple[float, float]:
    """Solve ``Z = diag(z1, z2, 0)`` (``z1 >= z2 >= 0``) matching ``lam = (l1, l2, l3)``."""
    l1, l2, l3 = float(lam[0]), float(lam[1]), float(lam[2])
    if abs(l1 - 1.0 / 3.0) < 1e-9 and abs(l2 - 1.0 / 3.0) < 1e-9:
        return 0.0, 0.0

    # Asymptotic initial guess from Laplace approximation: lam_i ~ 1 / (2*(z_max - z_i) + c)
    # Works accurately across both near-isotropic and strongly concentrated regimes.
    z1_init = max(0.0, 0.5 * (1.0 / max(l3, 1e-6) - 1.0 / max(l1, 1e-6)))
    z2_init = max(0.0, 0.5 * (1.0 / max(l3, 1e-6) - 1.0 / max(l2, 1e-6)))
    if l1 - l3 < 0.15:
        # Perturbative expansion around isotropic: E[x_i^2] ~ 1/3 + (2/15)*(z_i - mean(z))
        z1_init = 7.5 * (l1 - l3)
        z2_init = 7.5 * (l2 - l3)

    d1_init = max(0.0, z1_init - z2_init)
    d2_init = max(0.0, z2_init)
    x0 = np.array([min(d1_init, 5e3), min(d2_init, 5e3)], dtype=np.float64)

    def _residual(x: np.ndarray) -> np.ndarray:
        d1 = float(x[0])
        d2 = float(x[1])
        e1, e2, _ = _bingham_moments_3d(d1 + d2, d2)
        return np.array([e1 - l1, e2 - l2], dtype=np.float64)

    res = least_squares(
        _residual,
        x0,
        bounds=([0.0, 0.0], [1e5, 1e5]),
        ftol=1e-13,
        xtol=1e-13,
        gtol=1e-13,
        max_nfev=200,
    )
    d1_sol = float(res.x[0])
    d2_sol = float(res.x[1])
    return d1_sol + d2_sol, d2_sol


def _sample_bingham_acg_3d(
    num_samples: int,
    z1: float,
    z2: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw exact IID samples from Bingham ``Z = diag(z1, z2, 0)`` via Kent-Ganeiber-Mardia ACG rejection.

    Uses ``A = diag(0, z1 - z2, z1) >= 0`` so ``f(x) proportional to exp(-x^T A x)``
    with optimal Angular Central Gaussian envelope ``Omega = I + 2 A / b``.
    """
    q = 3
    a1 = 0.0
    a2 = max(0.0, float(z1) - float(z2))
    a3 = max(0.0, float(z1))

    if a3 < 1e-12:
        # Exact 3D uniform on S^2
        raw = rng.normal(0.0, 1.0, size=(num_samples, 3))
        norms = np.linalg.norm(raw, axis=1, keepdims=True)
        norms = np.where(norms > 1e-15, norms, 1.0)
        return raw / norms

    # Unique optimal b in [1, 3] solving sum_i 1 / (b + 2 a_i) = 1
    def _b_eq(b: float) -> float:
        return (1.0 / (b + 2.0 * a1)) + (1.0 / (b + 2.0 * a2)) + (1.0 / (b + 2.0 * a3)) - 1.0

    b_opt = float(brentq(_b_eq, 1.0, 3.0, xtol=1e-12, rtol=1e-12))

    # Proposal covariance Omega^{-1} = diag(1 / (1 + 2 a_i / b_opt))
    inv_omega_diag = np.array(
        [
            1.0 / (1.0 + 2.0 * a1 / b_opt),
            1.0 / (1.0 + 2.0 * a2 / b_opt),
            1.0 / (1.0 + 2.0 * a3 / b_opt),
        ],
        dtype=np.float64,
    )
    std_diag = np.sqrt(inv_omega_diag)
    a_diag = np.array([a1, a2, a3], dtype=np.float64)

    # Maximum of h(s) = -s + (q/2) log(1 + 2s/b) occurs at s* = (q - b) / 2
    h_star = -0.5 * (q - b_opt) + 0.5 * q * math.log(q / b_opt)

    accepted: list[np.ndarray] = []
    n_collected = 0
    # Batch size scales with remaining count; acceptance rate is always > 50% for q=3
    while n_collected < num_samples:
        need = num_samples - n_collected
        batch = max(int(math.ceil(2.4 * need)), 64)
        y = rng.normal(0.0, 1.0, size=(batch, 3)) * std_diag[np.newaxis, :]
        y_norm = np.linalg.norm(y, axis=1, keepdims=True)
        valid = y_norm[:, 0] > 1e-15
        if not np.any(valid):
            continue
        x = y[valid] / y_norm[valid]
        s = (x * x) @ a_diag
        log_ratio = (-s + 0.5 * q * np.log(1.0 + (2.0 / b_opt) * s)) - h_star
        log_u = np.log(np.maximum(rng.random(x.shape[0]), 1e-300))
        acc = x[log_u <= log_ratio]
        if acc.shape[0] > 0:
            take = min(need, acc.shape[0])
            accepted.append(acc[:take])
            n_collected += take

    return np.vstack(accepted)


# ---------------------------------------------------------------------------
# Planar (S^1) axial von Mises & 4th-order planar max-entropy helpers
# ---------------------------------------------------------------------------


def _solve_planar_kappa(lam1: float) -> float:
    """Solve ``I_1(kappa) / I_0(kappa) = 2 * lam1 - 1`` for ``lam1 in [0.5, 1.0)``."""
    target = float(np.clip(2.0 * lam1 - 1.0, 0.0, 1.0 - 1e-12))
    if target <= 1e-12:
        return 0.0

    def _ratio_diff(k: float) -> float:
        return float(ive(1, k) / max(float(ive(0, k)), 1e-300)) - target

    # Bracket upper bound dynamically
    hi = max(1.0, 0.5 / max(1.0 - target, 1e-9))
    while _ratio_diff(hi) < 0.0 and hi < 1e6:
        hi *= 2.0
    if _ratio_diff(hi) < 0.0:
        return hi
    return float(brentq(_ratio_diff, 0.0, hi, xtol=1e-12, rtol=1e-12))


def _sample_planar_axial_von_mises(
    num_samples: int,
    lam1: float,
    q1: np.ndarray,
    q2: np.ndarray,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, float]:
    """Sample directions strictly on ``span(q1, q2)`` matching planar ``lam1``."""
    kappa = _solve_planar_kappa(lam1)
    if kappa <= 1e-12:
        phi = rng.uniform(0.0, math.pi, size=num_samples)
    else:
        # theta ~ vonMises(0, kappa) on [-pi, pi] => phi = theta/2 has density ~ exp(kappa cos(2 phi))
        theta = rng.vonmises(0.0, kappa, size=num_samples)
        phi = 0.5 * theta
    # Randomly flip sign +/-1 (nematic symmetry)
    signs = rng.choice(np.array([-1.0, 1.0]), size=num_samples)
    pts = (
        (signs * np.cos(phi))[:, np.newaxis] * q1[np.newaxis, :]
        + (signs * np.sin(phi))[:, np.newaxis] * q2[np.newaxis, :]
    )
    pts /= np.linalg.norm(pts, axis=1, keepdims=True)
    return pts, kappa


def _sample_planar_maxent_4th(
    num_samples: int,
    target_a2: np.ndarray,
    target_a4: Optional[np.ndarray],
    q1: np.ndarray,
    q2: np.ndarray,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fit 1D 4th-order max-entropy ODF on ``S^1`` and sample via inverse CDF."""
    # Periodic trapezoidal quadrature on [0, pi) has spectral accuracy for trigonometric polynomials
    n_grid = 512
    phi_grid = np.linspace(0.0, math.pi, n_grid, endpoint=False)
    c2 = np.cos(2.0 * phi_grid)
    s2 = np.sin(2.0 * phi_grid)
    c4 = np.cos(4.0 * phi_grid)
    s4 = np.sin(4.0 * phi_grid)

    # Project target moments onto (q1, q2) plane
    Q2 = np.column_stack((q1, q2))  # (3, 2)
    a2_loc = Q2.T @ target_a2 @ Q2
    mu_c2 = float(a2_loc[0, 0] - a2_loc[1, 1])
    mu_s2 = float(2.0 * a2_loc[0, 1])

    if target_a4 is not None:
        a4_loc = np.einsum("ai,bj,ck,dl,ijkl->abcd", Q2.T, Q2.T, Q2.T, Q2.T, target_a4)
        # cos(4 phi) = cos^4 - 6 cos^2 sin^2 + sin^4
        mu_c4 = float(a4_loc[0, 0, 0, 0] - 6.0 * a4_loc[0, 0, 1, 1] + a4_loc[1, 1, 1, 1])
        # sin(4 phi) = 4 cos^3 sin - 4 cos sin^3
        mu_s4 = float(4.0 * a4_loc[0, 0, 0, 1] - 4.0 * a4_loc[0, 1, 1, 1])
        basis = np.vstack((c2, s2, c4, s4))  # (4, G)
        mu_target = np.array([mu_c2, mu_s2, mu_c4, mu_s4], dtype=np.float64)
        reg = np.array([1e-10, 1e-10, 1e-6, 1e-6], dtype=np.float64)
    else:
        basis = np.vstack((c2, s2))
        mu_target = np.array([mu_c2, mu_s2], dtype=np.float64)
        reg = np.array([1e-10, 1e-10], dtype=np.float64)

    theta = _fit_maxent_dual(basis, np.full(n_grid, 1.0 / n_grid), mu_target, reg)
    logits = theta @ basis
    logits -= float(np.max(logits))
    pdf = np.exp(logits)
    pdf /= float(np.sum(pdf))

    cdf = np.cumsum(pdf)
    cdf[-1] = 1.0
    u = rng.random(num_samples)
    idx = np.searchsorted(cdf, u, side="right")
    idx = np.clip(idx, 0, n_grid - 1)
    # Add sub-grid jitter within one quadrature cell for continuous angles
    dphi = math.pi / float(n_grid)
    phi = phi_grid[idx] + rng.uniform(-0.5 * dphi, 0.5 * dphi, size=num_samples)
    signs = rng.choice(np.array([-1.0, 1.0]), size=num_samples)
    pts = (
        (signs * np.cos(phi))[:, np.newaxis] * q1[np.newaxis, :]
        + (signs * np.sin(phi))[:, np.newaxis] * q2[np.newaxis, :]
    )
    pts /= np.linalg.norm(pts, axis=1, keepdims=True)
    return pts, theta


# ---------------------------------------------------------------------------
# 3D Spherical Harmonic Basis (l=2, l=4) & Max-Entropy Dual Solver
# ---------------------------------------------------------------------------


def _spherical_basis_l2_l4(p: np.ndarray, include_l4: bool) -> np.ndarray:
    """Evaluate real orthonormal spherical polynomial basis for ``l=2`` (and optionally ``l=4``).

    Parameters
    ----------
    p : np.ndarray
        Unit vectors of shape ``(M, 3)``.
    include_l4 : bool
        If True, returns shape ``(14, M)`` (5 ``l=2`` + 9 ``l=4``); else ``(5, M)``.
    """
    x = p[:, 0]
    y = p[:, 1]
    z = p[:, 2]
    x2, y2, z2 = x * x, y * y, z * z

    # 5 orthonormal l=2 real spherical harmonics (up to common constant sqrt(15/(4pi)))
    b2 = [
        0.5 * (3.0 * z2 - 1.0),
        math.sqrt(3.0) * x * z,
        math.sqrt(3.0) * y * z,
        0.5 * math.sqrt(3.0) * (x2 - y2),
        math.sqrt(3.0) * x * y,
    ]
    if not include_l4:
        return np.vstack(b2)

    z4 = z2 * z2
    x4 = x2 * x2
    y4 = y2 * y2
    # 9 linearly independent real l=4 spherical harmonics
    b4 = [
        0.125 * (35.0 * z4 - 30.0 * z2 + 3.0),
        x * z * (7.0 * z2 - 3.0),
        y * z * (7.0 * z2 - 3.0),
        (x2 - y2) * (7.0 * z2 - 1.0),
        x * y * (7.0 * z2 - 1.0),
        x * z * (x2 - 3.0 * y2),
        y * z * (3.0 * x2 - y2),
        x4 - 6.0 * x2 * y2 + y4,
        4.0 * x * y * (x2 - y2),
    ]
    return np.vstack(b2 + b4)


def _tensor_moments_in_basis(
    a2: np.ndarray, a4: Optional[np.ndarray]
) -> np.ndarray:
    """Compute exact target expectations ``E[basis(p)]`` from ``a2`` and optional ``a4``."""
    m2 = [
        0.5 * (3.0 * a2[2, 2] - 1.0),
        math.sqrt(3.0) * a2[0, 2],
        math.sqrt(3.0) * a2[1, 2],
        0.5 * math.sqrt(3.0) * (a2[0, 0] - a2[1, 1]),
        math.sqrt(3.0) * a2[0, 1],
    ]
    if a4 is None:
        return np.array(m2, dtype=np.float64)

    m4 = [
        0.125 * (35.0 * a4[2, 2, 2, 2] - 30.0 * a2[2, 2] + 3.0),
        7.0 * a4[0, 2, 2, 2] - 3.0 * a2[0, 2],
        7.0 * a4[1, 2, 2, 2] - 3.0 * a2[1, 2],
        7.0 * (a4[0, 0, 2, 2] - a4[1, 1, 2, 2]) - (a2[0, 0] - a2[1, 1]),
        7.0 * a4[0, 1, 2, 2] - a2[0, 1],
        a4[0, 0, 0, 2] - 3.0 * a4[0, 1, 1, 2],
        3.0 * a4[0, 0, 1, 2] - a4[1, 1, 1, 2],
        a4[0, 0, 0, 0] - 6.0 * a4[0, 0, 1, 1] + a4[1, 1, 1, 1],
        4.0 * (a4[0, 0, 0, 1] - a4[0, 1, 1, 1]),
    ]
    return np.array(m2 + m4, dtype=np.float64)


def _fit_maxent_dual(
    basis: np.ndarray,
    quad_weights: np.ndarray,
    mu_target: np.ndarray,
    reg_diag: np.ndarray,
    max_iters: int = 80,
) -> np.ndarray:
    """Solve strictly convex regularized max-entropy dual via damped Newton with backtracking.

    Minimizes ``log(sum_q w_q exp(theta . phi_q)) - theta . mu_target + 0.5 * sum_i reg_i theta_i^2``.
    """
    k = basis.shape[0]
    theta = np.zeros(k, dtype=np.float64)
    w = quad_weights / float(np.sum(quad_weights))

    def _eval_obj(th: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
        logits = th @ basis
        m_log = float(np.max(logits))
        ew = w * np.exp(logits - m_log)
        z = float(np.sum(ew))
        p = ew / z
        obj = (m_log + math.log(max(z, 1e-300))) - float(np.dot(th, mu_target)) + 0.5 * float(np.sum(reg_diag * th * th))
        mean = basis @ p
        grad = (mean - mu_target) + reg_diag * th
        return obj, grad, p

    obj, grad, p = _eval_obj(theta)
    for _ in range(max_iters):
        if float(np.linalg.norm(grad)) < 1e-10:
            break
        mean = basis @ p
        centered = basis - mean[:, np.newaxis]
        hess = (centered * p[np.newaxis, :]) @ centered.T + np.diag(reg_diag + 1e-12)
        try:
            step = np.linalg.solve(hess, -grad)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(hess, -grad, rcond=None)[0]

        step_norm = float(np.linalg.norm(step))
        if step_norm > 8.0:
            step *= 8.0 / step_norm

        slope = float(np.dot(grad, step))
        if slope >= 0.0:
            step = -grad
            slope = -float(np.dot(grad, grad))

        alpha = 1.0
        accepted = False
        for _ in range(25):
            cand = theta + alpha * step
            cand_obj, cand_grad, cand_p = _eval_obj(cand)
            if math.isfinite(cand_obj) and cand_obj <= obj + 1e-4 * alpha * slope:
                theta = cand
                obj = cand_obj
                grad = cand_grad
                p = cand_p
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            break

    return theta


def _build_sphere_quadrature() -> Tuple[np.ndarray, np.ndarray]:
    """Build exact tensor-product Gauss-Legendre x trapezoidal quadrature on ``S^2``."""
    u_nodes = _GL_NODES_24  # cos(theta) in [-1, 1]
    u_weights = _GL_WEIGHTS_24
    n_phi = 48
    phi_nodes = np.linspace(0.0, 2.0 * math.pi, n_phi, endpoint=False)
    phi_weight = 2.0 * math.pi / float(n_phi)

    uu, pp = np.meshgrid(u_nodes, phi_nodes, indexing="ij")
    ww = np.broadcast_to(u_weights[:, np.newaxis] * phi_weight, uu.shape)
    sin_t = np.sqrt(np.maximum(0.0, 1.0 - uu * uu))

    pts = np.column_stack(
        (
            (sin_t * np.cos(pp)).ravel(),
            (sin_t * np.sin(pp)).ravel(),
            uu.ravel(),
        )
    )
    weights = ww.ravel() / (4.0 * math.pi)
    return pts, weights


_SPHERE_QUAD_PTS, _SPHERE_QUAD_WEIGHTS = _build_sphere_quadrature()
_SPHERE_BASIS_L2 = _spherical_basis_l2_l4(_SPHERE_QUAD_PTS, include_l4=False)
_SPHERE_BASIS_L2_L4 = _spherical_basis_l2_l4(_SPHERE_QUAD_PTS, include_l4=True)


# ---------------------------------------------------------------------------
# Riemannian Projected Gradient Refinement on (S^2)^N and (S^1)^N
# ---------------------------------------------------------------------------


def _refine_orientations_s2(
    initial: np.ndarray,
    target_a2: np.ndarray,
    target_a4: Optional[np.ndarray] = None,
    *,
    beta_a4: float = 1.0,
    max_iters: int = 300,
    tol_a2: float = 1e-7,
) -> Tuple[np.ndarray, int]:
    """Deterministic Riemannian projected gradient descent with BB step & Armijo backtracking on ``(S^2)^N``."""
    P = np.asarray(initial, dtype=np.float64).copy()
    P /= np.linalg.norm(P, axis=1, keepdims=True)
    n = P.shape[0]
    inv_n = 1.0 / float(n)
    use_a4 = target_a4 is not None and beta_a4 > 0.0

    def _loss_and_grad(pts: np.ndarray) -> Tuple[float, np.ndarray, float]:
        a2 = (pts.T @ pts) * inv_n
        e2 = a2 - target_a2
        err2_sq = float(np.sum(e2 * e2))
        grad = (4.0 * inv_n) * (pts @ e2)
        loss = err2_sq
        if use_a4:
            a4 = np.einsum("ni,nj,nk,nl->ijkl", pts, pts, pts, pts) * inv_n
            e4 = a4 - target_a4
            loss += beta_a4 * float(np.sum(e4 * e4))
            grad += (8.0 * beta_a4 * inv_n) * np.einsum(
                "ijlm,nj,nl,nm->ni", e4, pts, pts, pts
            )
        # Project Euclidean gradient onto tangent space T_{p_k} S^2
        radial = np.sum(grad * pts, axis=1, keepdims=True)
        rgrad = grad - radial * pts
        return loss, rgrad, math.sqrt(err2_sq)

    loss, rgrad, err_a2 = _loss_and_grad(P)
    # Initial step scales with N since gradient magnitude is O(1/N)
    alpha = 0.25 * float(n)
    iters_done = 0

    for it in range(1, max_iters + 1):
        gnorm_sq = float(np.sum(rgrad * rgrad))
        if (not use_a4 and err_a2 <= tol_a2) or gnorm_sq <= 1e-24:
            break
        iters_done = it

        # Armijo backtracking along geodesic / normalization retraction
        step = alpha
        accepted = False
        for _ in range(25):
            cand = P - step * rgrad
            cand_norms = np.linalg.norm(cand, axis=1, keepdims=True)
            cand /= np.maximum(cand_norms, 1e-15)
            cand_loss, cand_rgrad, cand_err_a2 = _loss_and_grad(cand)
            if cand_loss <= loss - 1e-4 * step * gnorm_sq:
                # Barzilai-Borwein step size estimate for rapid convergence
                s_vec = cand - P
                y_vec = cand_rgrad - rgrad
                sy = float(np.sum(s_vec * y_vec))
                ss = float(np.sum(s_vec * s_vec))
                P = cand
                loss = cand_loss
                rgrad = cand_rgrad
                err_a2 = cand_err_a2
                if sy > 1e-20:
                    alpha = float(np.clip(ss / sy, 1e-4 * n, 50.0 * n))
                else:
                    alpha = min(step * 1.5, 50.0 * n)
                accepted = True
                break
            step *= 0.5
        if not accepted:
            break

    return P, iters_done


def _refine_orientations_s1(
    initial: np.ndarray,
    q1: np.ndarray,
    q2: np.ndarray,
    target_a2: np.ndarray,
    target_a4: Optional[np.ndarray] = None,
    *,
    beta_a4: float = 1.0,
    max_iters: int = 300,
    tol_a2: float = 1e-7,
) -> Tuple[np.ndarray, int]:
    """Deterministic Riemannian gradient descent strictly on the great circle ``span(q1, q2)``."""
    c_init = initial @ q1
    s_init = initial @ q2
    phi = np.arctan2(s_init, c_init)
    n = phi.shape[0]
    inv_n = 1.0 / float(n)
    use_a4 = target_a4 is not None and beta_a4 > 0.0

    def _pts_and_tan(angles: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        ca = np.cos(angles)[:, np.newaxis]
        sa = np.sin(angles)[:, np.newaxis]
        pts = ca * q1[np.newaxis, :] + sa * q2[np.newaxis, :]
        tans = -sa * q1[np.newaxis, :] + ca * q2[np.newaxis, :]
        return pts, tans

    def _loss_and_grad(angles: np.ndarray) -> Tuple[float, np.ndarray, float]:
        pts, tans = _pts_and_tan(angles)
        a2 = (pts.T @ pts) * inv_n
        e2 = a2 - target_a2
        err2_sq = float(np.sum(e2 * e2))
        grad3 = (4.0 * inv_n) * (pts @ e2)
        loss = err2_sq
        if use_a4:
            a4 = np.einsum("ni,nj,nk,nl->ijkl", pts, pts, pts, pts) * inv_n
            e4 = a4 - target_a4
            loss += beta_a4 * float(np.sum(e4 * e4))
            grad3 += (8.0 * beta_a4 * inv_n) * np.einsum(
                "ijlm,nj,nl,nm->ni", e4, pts, pts, pts
            )
        g_phi = np.sum(grad3 * tans, axis=1)
        return loss, g_phi, math.sqrt(err2_sq)

    loss, g_phi, err_a2 = _loss_and_grad(phi)
    alpha = 0.25 * float(n)
    iters_done = 0

    for it in range(1, max_iters + 1):
        gnorm_sq = float(np.sum(g_phi * g_phi))
        if (not use_a4 and err_a2 <= tol_a2) or gnorm_sq <= 1e-24:
            break
        iters_done = it

        step = alpha
        accepted = False
        for _ in range(25):
            cand_phi = phi - step * g_phi
            cand_loss, cand_g, cand_err_a2 = _loss_and_grad(cand_phi)
            if cand_loss <= loss - 1e-4 * step * gnorm_sq:
                s_vec = cand_phi - phi
                y_vec = cand_g - g_phi
                sy = float(np.dot(s_vec, y_vec))
                ss = float(np.dot(s_vec, s_vec))
                phi = cand_phi
                loss = cand_loss
                g_phi = cand_g
                err_a2 = cand_err_a2
                if sy > 1e-20:
                    alpha = float(np.clip(ss / sy, 1e-4 * n, 50.0 * n))
                else:
                    alpha = min(step * 1.5, 50.0 * n)
                accepted = True
                break
            step *= 0.5
        if not accepted:
            break

    pts_final, _ = _pts_and_tan(phi)
    pts_final /= np.linalg.norm(pts_final, axis=1, keepdims=True)
    return pts_final, iters_done


def _build_sample_result(
    orientations: np.ndarray,
    method: str,
    target_a2: np.ndarray,
    target_a4: Optional[np.ndarray],
    refined: bool,
    refine_iters: int,
    parameters: Dict[str, Any],
) -> OrientationSampleResult:
    realized_a2 = compute_orientation_tensor_a2(orientations)
    realized_a4 = compute_orientation_tensor_a4(orientations)
    err_a2 = float(np.linalg.norm(realized_a2 - target_a2, ord="fro"))
    err_a4 = (
        float(np.linalg.norm(realized_a4 - target_a4))
        if target_a4 is not None
        else None
    )
    return OrientationSampleResult(
        orientations=orientations,
        method=method,
        target_a2=target_a2,
        realized_a2=realized_a2,
        error_a2_frobenius=err_a2,
        realized_a4=realized_a4,
        target_a4=target_a4,
        error_a4_frobenius=err_a4,
        refined=refined,
        refine_iterations=refine_iters,
        parameters=parameters,
    )


# ---------------------------------------------------------------------------
# Public Samplers: Bingham & Folgar-Tucker
# ---------------------------------------------------------------------------


def sample_orientations_bingham(
    num_fibers: int,
    target_a2: np.ndarray,
    *,
    target_a4: Optional[np.ndarray] = None,
    refine: bool = True,
    max_refine_iters: int = 300,
    seed: Optional[int] = None,
) -> OrientationSampleResult:
    """Sample fiber orientations matching Advani-Tucker tensor ``target_a2`` via the Bingham distribution.

    Handles rank-deficient degenerate targets (exact uniaxial ``lambda_1 >= 1 - 1e-6``
    and exact planar ``lambda_3 <= 1e-6``) analytically without singular 3D quadrature.
    For strictly 3D targets, solves Bingham concentration parameters ``Z = diag(z1, z2, 0)``,
    draws IID samples via Kent-Ganeiber-Mardia ACG rejection sampling, and optionally
    applies deterministic Riemannian projected gradient refinement on ``(S^2)^N``
    (or ``(S^1)^N`` for planar targets).
    """
    n_fib = _validate_num_fibers(num_fibers)
    a2, a4 = validate_orientation_tensor(target_a2, target_a4)
    rng = np.random.default_rng(seed)

    lam, Q = _eigendecompose_descending(a2)
    params: Dict[str, Any] = {
        "eigenvalues": lam.tolist(),
    }

    # Degenerate Guard 1: Exact uniaxial (rank-1)
    if float(lam[0]) >= 1.0 - 1e-6:
        q1 = Q[:, 0]
        orientations = np.tile(q1, (n_fib, 1))
        params["regime"] = "uniaxial"
        return _build_sample_result(
            orientations, "bingham", a2, a4, False, 0, params
        )

    # Degenerate Guard 2: Exact planar (rank-2)
    if float(lam[2]) <= 1e-6:
        q1, q2 = Q[:, 0], Q[:, 1]
        orientations, kappa = _sample_planar_axial_von_mises(n_fib, float(lam[0]), q1, q2, rng)
        params["regime"] = "planar"
        params["kappa_2d"] = float(kappa)
        refine_iters = 0
        if refine:
            orientations, refine_iters = _refine_orientations_s1(
                orientations,
                q1,
                q2,
                a2,
                a4,
                beta_a4=1.0 if a4 is not None else 0.0,
                max_iters=int(max_refine_iters),
            )
        return _build_sample_result(
            orientations, "bingham", a2, a4, bool(refine), refine_iters, params
        )

    # Strictly 3D interior target
    z1, z2 = _solve_bingham_params_3d(lam)
    x_local = _sample_bingham_acg_3d(n_fib, z1, z2, rng)
    orientations = x_local @ Q.T
    orientations /= np.linalg.norm(orientations, axis=1, keepdims=True)
    params["regime"] = "3d"
    params["Z"] = [float(z1), float(z2), 0.0]

    refine_iters = 0
    if refine:
        orientations, refine_iters = _refine_orientations_s2(
            orientations,
            a2,
            a4,
            beta_a4=1.0 if a4 is not None else 0.0,
            max_iters=int(max_refine_iters),
        )

    return _build_sample_result(
        orientations, "bingham", a2, a4, bool(refine), refine_iters, params
    )


def evolve_folgar_tucker_ode(
    velocity_gradient: np.ndarray,
    *,
    ci: float = 0.01,
    strain: float = 5.0,
    xi: float = 1.0,
    initial_a2: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Integrate the Folgar-Tucker orientation tensor ODE using hybrid closure.

    .. math::
        \\frac{da_{ij}}{dt} = (W_{ik} a_{kj} - a_{ik} W_{kj})
        + \\xi(D_{ik} a_{kj} + a_{ik} D_{kj} - 2 D_{kl} a_{ijkl}^{\\text{hyb}})
        + 2 C_I \\dot{\\gamma} (\\delta_{ij} - 3 a_{ij})

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        ``(evolved_a2, evolved_a4_hybrid)``.
    """
    L = np.asarray(velocity_gradient, dtype=np.float64)
    if L.shape != (3, 3) or not np.all(np.isfinite(L)):
        raise ValueError(
            f"velocity_gradient must be a finite (3, 3) matrix, got shape {L.shape}."
        )
    ci_val = float(ci)
    strain_val = float(strain)
    xi_val = float(xi)
    if not math.isfinite(ci_val) or ci_val < 0.0:
        raise ValueError(f"ci must be finite and >= 0, got {ci}.")
    if not math.isfinite(strain_val) or strain_val < 0.0:
        raise ValueError(f"strain must be finite and >= 0, got {strain}.")
    if not math.isfinite(xi_val) or not (-1.0 <= xi_val <= 1.0):
        raise ValueError(f"xi must be finite in [-1, 1], got {xi}.")

    if initial_a2 is None:
        a0 = np.eye(3, dtype=np.float64) / 3.0
    else:
        a0, _ = validate_orientation_tensor(initial_a2)

    D = 0.5 * (L + L.T)
    W = 0.5 * (L - L.T)
    gamma_dot = math.sqrt(max(0.0, 2.0 * float(np.sum(D * D))))

    if gamma_dot <= 1e-15 or strain_val == 0.0:
        return a0.copy(), hybrid_closure_a4(a0)

    t_end = strain_val / gamma_dot
    eye = np.eye(3, dtype=np.float64)

    def _rhs(_t: float, y: np.ndarray) -> np.ndarray:
        a = y.reshape(3, 3)
        a = 0.5 * (a + a.T)
        a4 = hybrid_closure_a4(a)
        contract_d_a4 = np.einsum("kl,ijkl->ij", D, a4)
        da = (
            (W @ a - a @ W)
            + xi_val * (D @ a + a @ D - 2.0 * contract_d_a4)
            + 2.0 * ci_val * gamma_dot * (eye - 3.0 * a)
        )
        da = 0.5 * (da + da.T)
        return da.ravel()

    sol = solve_ivp(
        _rhs,
        (0.0, t_end),
        a0.ravel(),
        method="RK45",
        rtol=1e-8,
        atol=1e-10,
    )
    if not sol.success:
        raise RuntimeError(f"Folgar-Tucker ODE integration failed: {sol.message}")

    a_end = sol.y[:, -1].reshape(3, 3)
    a_end = 0.5 * (a_end + a_end.T)
    vals, vecs = np.linalg.eigh(a_end)
    vals = np.maximum(vals, 0.0)
    vals /= float(np.sum(vals))
    a_clean = vecs @ np.diag(vals) @ vecs.T
    a_clean = 0.5 * (a_clean + a_clean.T)
    a_clean /= float(np.trace(a_clean))
    return a_clean, hybrid_closure_a4(a_clean)


def _sample_maxent_s2_importance(
    num_samples: int,
    theta: np.ndarray,
    include_l4: bool,
    target_a2: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw samples from ``psi(p) proportional to exp(theta . phi(p))`` via ACG importance resampling."""
    # Proposal: ACG(Sigma = target_a2 + eps*I) concentrates mass where target_a2 lives
    eigvals, Q = _eigendecompose_descending(target_a2)
    # Slightly broaden proposal to ensure heavy-tailed coverage of 4th-order peaks
    prop_eigs = np.maximum(eigvals, 0.02)
    prop_eigs /= float(np.sum(prop_eigs))
    inv_prop_eigs = 1.0 / prop_eigs
    std_prop = np.sqrt(prop_eigs)

    # Generate large pool of ACG proposals so importance weights have high ESS
    pool_size = max(48 * num_samples, 4096)
    z = rng.normal(0.0, 1.0, size=(pool_size, 3)) * std_prop[np.newaxis, :]
    z_norm = np.linalg.norm(z, axis=1, keepdims=True)
    z = z / np.maximum(z_norm, 1e-15)
    pts = z @ Q.T
    pts /= np.linalg.norm(pts, axis=1, keepdims=True)

    # log proposal density on S^2: -(3/2) log(x^T Sigma^{-1} x) + const
    quad_prop = (z * z) @ inv_prop_eigs
    log_q = -1.5 * np.log(np.maximum(quad_prop, 1e-300))

    # log target density: theta . phi(p)
    basis_pts = _spherical_basis_l2_l4(pts, include_l4=include_l4)
    log_p = theta @ basis_pts

    log_w = log_p - log_q
    log_w -= float(np.max(log_w))
    w = np.exp(log_w)
    w_sum = float(np.sum(w))
    if w_sum <= 0.0 or not math.isfinite(w_sum):
        probs = np.full(pool_size, 1.0 / float(pool_size))
    else:
        probs = w / w_sum

    # Systematic low-variance resampling from the weighted candidate pool
    cdf = np.cumsum(probs)
    cdf[-1] = 1.0
    u0 = float(rng.random()) / float(num_samples)
    u_sys = u0 + np.arange(num_samples, dtype=np.float64) / float(num_samples)
    chosen = np.searchsorted(cdf, u_sys, side="right")
    chosen = np.clip(chosen, 0, pool_size - 1)
    selected = pts[chosen].copy()
    # Randomize order and nematic sign
    rng.shuffle(selected, axis=0)
    signs = rng.choice(np.array([-1.0, 1.0]), size=num_samples)
    selected *= signs[:, np.newaxis]
    return selected


def sample_orientations_folgar_tucker(
    num_fibers: int,
    target_a2: Optional[np.ndarray] = None,
    *,
    target_a4: Optional[np.ndarray] = None,
    velocity_gradient: Optional[np.ndarray] = None,
    ci: float = 0.01,
    strain: float = 5.0,
    xi: float = 1.0,
    refine: bool = True,
    max_refine_iters: int = 300,
    seed: Optional[int] = None,
) -> OrientationSampleResult:
    """Sample fiber orientations via Folgar-Tucker ODF or flow-evolution ODE.

    Supports two complementary workflows:
    1. **Target-tensor ODF mode** (``target_a2`` provided): applies exact uniaxial
       and planar degenerate guards; for strictly 3D targets, fits a 4th-order
       maximum-entropy spherical distribution matching ``target_a2`` (and
       ``target_a4`` when provided), draws samples via ACG importance resampling,
       and optionally applies Riemannian projected gradient refinement.
    2. **Flow-evolution mode** (``velocity_gradient`` provided without ``target_a2``):
       integrates the Folgar-Tucker ODE with hybrid closure up to ``strain``,
       then samples fiber directions matching the evolved orientation tensor.
    """
    n_fib = _validate_num_fibers(num_fibers)
    if target_a2 is None and velocity_gradient is None:
        raise ValueError(
            "Either target_a2 or velocity_gradient must be provided to "
            "sample_orientations_folgar_tucker."
        )

    rng = np.random.default_rng(seed)
    params: Dict[str, Any] = {}

    if target_a2 is None:
        assert velocity_gradient is not None
        a2, _a4_hyb = evolve_folgar_tucker_ode(
            velocity_gradient, ci=ci, strain=strain, xi=xi
        )
        a4 = None
        params["mode"] = "flow_evolution"
        params["ci"] = float(ci)
        params["strain"] = float(strain)
        params["xi"] = float(xi)
    else:
        a2, a4 = validate_orientation_tensor(target_a2, target_a4)
        params["mode"] = "target_odf"

    lam, Q = _eigendecompose_descending(a2)
    params["eigenvalues"] = lam.tolist()

    # Degenerate Guard 1: Exact uniaxial (rank-1)
    if float(lam[0]) >= 1.0 - 1e-6:
        q1 = Q[:, 0]
        orientations = np.tile(q1, (n_fib, 1))
        params["regime"] = "uniaxial"
        return _build_sample_result(
            orientations, "folgar_tucker", a2, a4, False, 0, params
        )

    # Degenerate Guard 2: Exact planar (rank-2)
    if float(lam[2]) <= 1e-6:
        q1, q2 = Q[:, 0], Q[:, 1]
        orientations, theta_1d = _sample_planar_maxent_4th(
            n_fib, a2, a4, q1, q2, rng
        )
        params["regime"] = "planar"
        params["theta_1d"] = theta_1d.tolist()
        refine_iters = 0
        if refine:
            orientations, refine_iters = _refine_orientations_s1(
                orientations,
                q1,
                q2,
                a2,
                a4,
                beta_a4=1.0 if a4 is not None else 0.0,
                max_iters=int(max_refine_iters),
            )
        return _build_sample_result(
            orientations, "folgar_tucker", a2, a4, bool(refine), refine_iters, params
        )

    # Strictly 3D interior target: fit spherical maximum-entropy distribution on S^2
    # When target_a4 is omitted, build a totally-symmetric closure target for l=4
    # or fit exact l=2 max-entropy (regularized l=4 when closure is used).
    include_l4 = a4 is not None
    if include_l4:
        basis = _SPHERE_BASIS_L2_L4
        mu_target = _tensor_moments_in_basis(a2, a4)
        reg_diag = np.array([1e-8] * 5 + [1e-5] * 9, dtype=np.float64)
    else:
        basis = _SPHERE_BASIS_L2
        mu_target = _tensor_moments_in_basis(a2, None)
        reg_diag = np.array([1e-8] * 5, dtype=np.float64)

    theta = _fit_maxent_dual(basis, _SPHERE_QUAD_WEIGHTS, mu_target, reg_diag)
    orientations = _sample_maxent_s2_importance(n_fib, theta, include_l4, a2, rng)
    params["regime"] = "3d"
    params["theta"] = theta.tolist()

    refine_iters = 0
    if refine:
        orientations, refine_iters = _refine_orientations_s2(
            orientations,
            a2,
            a4,
            beta_a4=1.0 if a4 is not None else 0.0,
            max_iters=int(max_refine_iters),
        )

    return _build_sample_result(
        orientations, "folgar_tucker", a2, a4, bool(refine), refine_iters, params
    )
