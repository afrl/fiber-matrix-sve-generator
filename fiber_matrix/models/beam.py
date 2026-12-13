"""Pure Euler-Bernoulli simple beam theory models in 1D and 3D.

Implements exact cubic Hermite finite elements with optional consistent Winkler
elastic foundation stiffness and SPD Cholesky factorization, written from
scratch using pure Python, NumPy, and ``scipy.linalg``.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Iterable, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import linalg


class BeamEndCondition(Enum):
    """Supported Euler-Bernoulli beam end boundary conditions."""

    CANTILEVER = "cantilever"
    SIMPLY_SUPPORTED = "simply_supported"
    CLAMPED_CLAMPED = "clamped_clamped"
    PERIODIC = "periodic"
    FREE_ELASTIC = "free_elastic"


@dataclass(frozen=True)
class PointLoad1D:
    """Transverse point load on a 1D Euler-Bernoulli beam."""

    s: float
    force: float


@dataclass(frozen=True)
class PointLoad3D:
    """3D point load applied at arc-length coordinate ``s`` along a 3D beam."""

    s: float
    force_vec: np.ndarray

    def __post_init__(self) -> None:
        vec = np.asarray(self.force_vec, dtype=np.float64)
        if vec.shape != (3,) or not np.all(np.isfinite(vec)):
            raise ValueError("force_vec must be a finite 3D vector of shape (3,).")
        object.__setattr__(self, "force_vec", vec.copy())


def _hermite_element_bending_matrix(EI: float, h: float) -> np.ndarray:
    """Exact 4x4 cubic Hermite Euler-Bernoulli element bending stiffness matrix."""
    c = EI / (h**3)
    h2 = h * h
    return c * np.array(
        [
            [12.0, 6.0 * h, -12.0, 6.0 * h],
            [6.0 * h, 4.0 * h2, -6.0 * h, 2.0 * h2],
            [-12.0, -6.0 * h, 12.0, -6.0 * h],
            [6.0 * h, 2.0 * h2, -6.0 * h, 4.0 * h2],
        ],
        dtype=np.float64,
    )


def _hermite_element_winkler_matrix(kw: float, h: float) -> np.ndarray:
    """Exact 4x4 consistent Winkler elastic foundation stiffness matrix."""
    c = (kw * h) / 420.0
    h2 = h * h
    return c * np.array(
        [
            [156.0, 22.0 * h, 54.0, -13.0 * h],
            [22.0 * h, 4.0 * h2, 13.0 * h, -3.0 * h2],
            [54.0, 13.0 * h, 156.0, -22.0 * h],
            [-13.0 * h, -3.0 * h2, -22.0 * h, 4.0 * h2],
        ],
        dtype=np.float64,
    )


def _hermite_shape_functions(xi: np.ndarray, h: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate cubic Hermite shape functions N1..N4 at dimensionless xi in [0, 1]."""
    xi2 = xi * xi
    xi3 = xi2 * xi
    n1 = 1.0 - 3.0 * xi2 + 2.0 * xi3
    n2 = h * (xi - 2.0 * xi2 + xi3)
    n3 = 3.0 * xi2 - 2.0 * xi3
    n4 = h * (-xi2 + xi3)
    return n1, n2, n3, n4


def _hermite_shape_first_derivs(xi: np.ndarray, h: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate first derivatives dN/ds of cubic Hermite shape functions."""
    xi2 = xi * xi
    inv_h = 1.0 / h
    dn1 = (-6.0 * xi + 6.0 * xi2) * inv_h
    dn2 = 1.0 - 4.0 * xi + 3.0 * xi2
    dn3 = (6.0 * xi - 6.0 * xi2) * inv_h
    dn4 = -2.0 * xi + 3.0 * xi2
    return dn1, dn2, dn3, dn4


def _hermite_shape_second_derivs(xi: np.ndarray, h: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate second derivatives d^2N/ds^2 of cubic Hermite shape functions."""
    inv_h = 1.0 / h
    inv_h2 = inv_h * inv_h
    ddn1 = (-6.0 + 12.0 * xi) * inv_h2
    ddn2 = (-4.0 + 6.0 * xi) * inv_h
    ddn3 = (6.0 - 12.0 * xi) * inv_h2
    ddn4 = (-2.0 + 6.0 * xi) * inv_h
    return ddn1, ddn2, ddn3, ddn4


class EulerBernoulliBeam1D:
    """1D Euler-Bernoulli beam discretized with cubic Hermite elements.

    Solves :math:`EI u'''' + k_w u = q(s)` using exact cubic Hermite finite
    elements with pre-factored SPD Cholesky solves.
    """

    def __init__(
        self,
        length: float,
        EI: float,
        num_elements: int = 10,
        end_condition: BeamEndCondition = BeamEndCondition.SIMPLY_SUPPORTED,
        foundation_stiffness: float = 0.0,
    ) -> None:
        if not isinstance(end_condition, BeamEndCondition):
            raise ValueError(
                f"end_condition must be a BeamEndCondition, got {type(end_condition).__name__}."
            )
        if isinstance(num_elements, bool) or not isinstance(num_elements, (int, np.integer)):
            raise ValueError("num_elements must be an integer >= 2.")
        num_elements_int = int(num_elements)
        if num_elements_int < 2:
            raise ValueError(f"num_elements must be >= 2, got {num_elements_int}.")

        length_val = float(length)
        if not math.isfinite(length_val) or length_val <= 0.0:
            raise ValueError(f"length must be finite and > 0, got {length!r}.")

        ei_val = float(EI)
        if not math.isfinite(ei_val) or ei_val <= 0.0:
            raise ValueError(f"EI must be finite and > 0, got {EI!r}.")

        kw_val = float(foundation_stiffness)
        if not math.isfinite(kw_val) or kw_val < 0.0:
            raise ValueError(
                f"foundation_stiffness must be finite and >= 0, got {foundation_stiffness!r}."
            )
        if end_condition is BeamEndCondition.FREE_ELASTIC and kw_val <= 0.0:
            raise ValueError(
                "FREE_ELASTIC end condition requires foundation_stiffness > 0."
            )

        self.length: float = length_val
        self.EI: float = ei_val
        self.num_elements: int = num_elements_int
        self.num_nodes: int = num_elements_int + 1
        self.num_dofs: int = 2 * self.num_nodes
        self.h: float = length_val / float(num_elements_int)
        self.end_condition: BeamEndCondition = end_condition
        self.foundation_stiffness: float = kw_val

        # Assemble global bending and foundation stiffness matrices.
        k_e_bend = _hermite_element_bending_matrix(self.EI, self.h)
        k_bend = np.zeros((self.num_dofs, self.num_dofs), dtype=np.float64)
        for e in range(self.num_elements):
            i0 = 2 * e
            k_bend[i0 : i0 + 4, i0 : i0 + 4] += k_e_bend
        self.K_bend: np.ndarray = k_bend

        if self.foundation_stiffness > 0.0:
            k_e_w = _hermite_element_winkler_matrix(self.foundation_stiffness, self.h)
            k_w = np.zeros((self.num_dofs, self.num_dofs), dtype=np.float64)
            for e in range(self.num_elements):
                i0 = 2 * e
                k_w[i0 : i0 + 4, i0 : i0 + 4] += k_e_w
            self.K_winkler: np.ndarray = k_w
            self.K_total: np.ndarray = k_bend + k_w
        else:
            self.K_winkler = np.zeros((self.num_dofs, self.num_dofs), dtype=np.float64)
            self.K_total = k_bend.copy()

        # Precompute consistent uniform distributed load vector for q = 1.
        self._unit_dist_load: np.ndarray = np.zeros(self.num_dofs, dtype=np.float64)
        f_e_unit = np.array(
            [0.5 * self.h, self.h**2 / 12.0, 0.5 * self.h, -(self.h**2) / 12.0],
            dtype=np.float64,
        )
        for e in range(self.num_elements):
            i0 = 2 * e
            self._unit_dist_load[i0 : i0 + 4] += f_e_unit

        # Setup reduced system, Cholesky factorization, and full compliance operator.
        self._fixed_dofs: np.ndarray = np.array([], dtype=np.intp)
        self._free_dofs: np.ndarray = np.arange(self.num_dofs, dtype=np.intp)
        self._K_reduced: np.ndarray
        self._cho_factor: Tuple[np.ndarray, bool]
        self._periodic_c: Optional[np.ndarray] = None
        self._periodic_c_norm2: float = 0.0
        self._K_per_raw: Optional[np.ndarray] = None

        if self.end_condition is BeamEndCondition.PERIODIC:
            n_per = 2 * self.num_elements
            # Build mapping M: u_full = M @ u_per, merging last node into node 0.
            M = np.zeros((self.num_dofs, n_per), dtype=np.float64)
            M[:n_per, :n_per] = np.eye(n_per, dtype=np.float64)
            M[n_per, 0] = 1.0
            M[n_per + 1, 1] = 1.0

            K_per = M.T @ self.K_total @ M
            K_per = 0.5 * (K_per + K_per.T)
            self._K_per_raw = K_per

            if self.foundation_stiffness == 0.0:
                c = np.zeros(n_per, dtype=np.float64)
                c[0::2] = 1.0
                c_norm2 = float(np.dot(c, c))
                alpha = float(np.mean(np.diag(K_per))) / c_norm2
                K_reg = K_per + alpha * np.outer(c, c)
                K_reg = 0.5 * (K_reg + K_reg.T)
                self._periodic_c = c
                self._periodic_c_norm2 = c_norm2
                self._K_reduced = K_reg
                self._cho_factor = linalg.cho_factor(K_reg, lower=True, check_finite=False)

                # Symmetric compliance on periodic space: P_perp @ K_reg^{-1} @ P_perp
                P_perp = np.eye(n_per, dtype=np.float64) - np.outer(c, c) / c_norm2
                K_reg_inv_P = linalg.cho_solve(self._cho_factor, P_perp, check_finite=False)
                X_per = P_perp @ K_reg_inv_P
                X_per = 0.5 * (X_per + X_per.T)
                self._K_inv_full: np.ndarray = M @ X_per @ M.T
            else:
                self._K_reduced = K_per
                self._cho_factor = linalg.cho_factor(K_per, lower=True, check_finite=False)
                X_per = linalg.cho_solve(
                    self._cho_factor, np.eye(n_per, dtype=np.float64), check_finite=False
                )
                X_per = 0.5 * (X_per + X_per.T)
                self._K_inv_full = M @ X_per @ M.T
        else:
            if self.end_condition is BeamEndCondition.CANTILEVER:
                fixed = [0, 1]
            elif self.end_condition is BeamEndCondition.SIMPLY_SUPPORTED:
                fixed = [0, 2 * self.num_elements]
            elif self.end_condition is BeamEndCondition.CLAMPED_CLAMPED:
                fixed = [0, 1, 2 * self.num_elements, 2 * self.num_elements + 1]
            elif self.end_condition is BeamEndCondition.FREE_ELASTIC:
                fixed = []
            else:  # pragma: no cover - defensive
                raise ValueError(f"Unsupported end condition: {self.end_condition}")

            self._fixed_dofs = np.array(fixed, dtype=np.intp)
            mask = np.ones(self.num_dofs, dtype=bool)
            if len(fixed) > 0:
                mask[self._fixed_dofs] = False
            self._free_dofs = np.nonzero(mask)[0]

            K_ff = self.K_total[np.ix_(self._free_dofs, self._free_dofs)]
            K_ff = 0.5 * (K_ff + K_ff.T)
            self._K_reduced = K_ff
            self._cho_factor = linalg.cho_factor(K_ff, lower=True, check_finite=False)

            n_free = len(self._free_dofs)
            K_ff_inv = linalg.cho_solve(
                self._cho_factor, np.eye(n_free, dtype=np.float64), check_finite=False
            )
            K_ff_inv = 0.5 * (K_ff_inv + K_ff_inv.T)
            K_inv_full = np.zeros((self.num_dofs, self.num_dofs), dtype=np.float64)
            K_inv_full[np.ix_(self._free_dofs, self._free_dofs)] = K_ff_inv
            self._K_inv_full = K_inv_full

        # Precompute displacement rows of compliance operator and max local compliance.
        self._K_inv_u: np.ndarray = self._K_inv_full[0::2, :].copy()
        s_probe = np.linspace(0.0, self.length, 2 * self.num_elements + 1)
        self.max_compliance: float = max(self.local_compliance(float(s)) for s in s_probe)

    def _locate_scalar(self, s: float) -> Tuple[int, float]:
        """Locate element index and local coordinate xi in [0, 1] for scalar s."""
        s_val = float(s)
        tol = 1e-12 * max(1.0, self.length)
        if not math.isfinite(s_val) or s_val < -tol or s_val > self.length + tol:
            raise ValueError(f"Arc-length s={s_val} out of beam domain [0, {self.length}].")
        s_clamped = min(max(s_val, 0.0), self.length)
        if s_clamped >= self.length:
            return self.num_elements - 1, 1.0
        pos = s_clamped / self.h
        elem = int(math.floor(pos))
        if elem >= self.num_elements:
            elem = self.num_elements - 1
            xi = 1.0
        else:
            xi = pos - elem
        return elem, xi

    def _locate_array(self, s: Union[float, np.ndarray, Sequence[float]]) -> Tuple[np.ndarray, np.ndarray, bool]:
        """Locate element indices and local coordinates xi for scalar or 1D array s."""
        arr = np.asarray(s, dtype=np.float64)
        is_scalar = arr.ndim == 0
        s_1d = np.atleast_1d(arr).astype(np.float64, copy=False)
        tol = 1e-12 * max(1.0, self.length)
        if not np.all(np.isfinite(s_1d)) or np.any(s_1d < -tol) or np.any(s_1d > self.length + tol):
            raise ValueError(f"Arc-length values must lie in [0, {self.length}].")
        s_clamped = np.clip(s_1d, 0.0, self.length)
        pos = s_clamped / self.h
        elem = np.floor(pos).astype(np.intp)
        at_end = elem >= self.num_elements
        elem[at_end] = self.num_elements - 1
        xi = pos - elem
        xi[at_end] = 1.0
        return elem, xi, is_scalar

    def local_compliance(self, s: float) -> float:
        """Exact local transverse compliance N(s)^T K_eff^{-1} N(s) >= 0."""
        elem, xi = self._locate_scalar(s)
        xi2 = xi * xi
        xi3 = xi2 * xi
        n_vec = np.array(
            [
                1.0 - 3.0 * xi2 + 2.0 * xi3,
                self.h * (xi - 2.0 * xi2 + xi3),
                3.0 * xi2 - 2.0 * xi3,
                self.h * (-xi2 + xi3),
            ],
            dtype=np.float64,
        )
        i0 = 2 * elem
        block = self._K_inv_full[i0 : i0 + 4, i0 : i0 + 4]
        val = float(n_vec @ block @ n_vec)
        return max(0.0, val)

    def peak_compliance(self, s: float) -> float:
        """Maximum nodal deflection anywhere along the beam per unit point load at ``s``."""
        elem, xi = self._locate_scalar(s)
        xi2 = xi * xi
        xi3 = xi2 * xi
        n_vec = np.array(
            [
                1.0 - 3.0 * xi2 + 2.0 * xi3,
                self.h * (xi - 2.0 * xi2 + xi3),
                3.0 * xi2 - 2.0 * xi3,
                self.h * (-xi2 + xi3),
            ],
            dtype=np.float64,
        )
        i0 = 2 * elem
        u_nodes = self._K_inv_u[:, i0 : i0 + 4] @ n_vec
        return float(np.max(np.abs(u_nodes)))

    def add_point_load_inplace(self, nodal_loads: np.ndarray, s: float, force: float) -> None:
        """Accumulate consistent Hermite nodal load for a point force into ``nodal_loads``."""
        elem, xi = self._locate_scalar(s)
        xi2 = xi * xi
        xi3 = xi2 * xi
        f_val = float(force)
        i0 = 2 * elem
        nodal_loads[i0] += f_val * (1.0 - 3.0 * xi2 + 2.0 * xi3)
        nodal_loads[i0 + 1] += f_val * self.h * (xi - 2.0 * xi2 + xi3)
        nodal_loads[i0 + 2] += f_val * (3.0 * xi2 - 2.0 * xi3)
        nodal_loads[i0 + 3] += f_val * self.h * (-xi2 + xi3)

    def assemble_point_load(self, s: float, force: float) -> np.ndarray:
        """Assemble consistent global nodal load vector for a single point load."""
        f = np.zeros(self.num_dofs, dtype=np.float64)
        self.add_point_load_inplace(f, s, force)
        return f

    def assemble_distributed_load(self, q: float) -> np.ndarray:
        """Assemble exact consistent nodal load vector for uniform distributed load ``q``."""
        return float(q) * self._unit_dist_load

    def solve_from_nodal_loads(self, f: np.ndarray) -> np.ndarray:
        """Solve constrained Euler-Bernoulli system ``K u = f`` returning full DOFs."""
        f_arr = np.asarray(f, dtype=np.float64)
        if f_arr.shape != (self.num_dofs,):
            raise ValueError(f"Expected nodal load vector of shape ({self.num_dofs},), got {f_arr.shape}.")

        if self.end_condition is BeamEndCondition.PERIODIC:
            n_per = 2 * self.num_elements
            f_per = f_arr[:n_per].copy()
            f_per[0] += f_arr[n_per]
            f_per[1] += f_arr[n_per + 1]
            if self._periodic_c is not None:
                c = self._periodic_c
                f_per = f_per - (float(np.dot(c, f_per)) / self._periodic_c_norm2) * c
            u_per = linalg.cho_solve(self._cho_factor, f_per, check_finite=False)
            u_full = np.empty(self.num_dofs, dtype=np.float64)
            u_full[:n_per] = u_per
            u_full[n_per] = u_per[0]
            u_full[n_per + 1] = u_per[1]
            return u_full

        f_free = f_arr[self._free_dofs]
        u_free = linalg.cho_solve(self._cho_factor, f_free, check_finite=False)
        u_full = np.zeros(self.num_dofs, dtype=np.float64)
        u_full[self._free_dofs] = u_free
        return u_full

    def solve(
        self,
        point_loads: Iterable[PointLoad1D] = (),
        distributed_load: float = 0.0,
    ) -> np.ndarray:
        """Assemble point and distributed loads and solve for nodal DOFs."""
        f = np.zeros(self.num_dofs, dtype=np.float64)
        if distributed_load != 0.0:
            f += self.assemble_distributed_load(distributed_load)
        for load in point_loads:
            self.add_point_load_inplace(f, load.s, load.force)
        return self.solve_from_nodal_loads(f)

    def evaluate_deflection(
        self, u: np.ndarray, s: Union[float, np.ndarray, Sequence[float]]
    ) -> np.ndarray:
        """Evaluate exact cubic Hermite deflection ``u(s)``."""
        u_arr = np.asarray(u, dtype=np.float64)
        elem, xi, _ = self._locate_array(s)
        n1, n2, n3, n4 = _hermite_shape_functions(xi, self.h)
        i0 = 2 * elem
        return (
            n1 * u_arr[i0]
            + n2 * u_arr[i0 + 1]
            + n3 * u_arr[i0 + 2]
            + n4 * u_arr[i0 + 3]
        )

    def evaluate_slope(
        self, u: np.ndarray, s: Union[float, np.ndarray, Sequence[float]]
    ) -> np.ndarray:
        """Evaluate exact cubic Hermite slope ``u'(s)``."""
        u_arr = np.asarray(u, dtype=np.float64)
        elem, xi, _ = self._locate_array(s)
        dn1, dn2, dn3, dn4 = _hermite_shape_first_derivs(xi, self.h)
        i0 = 2 * elem
        return (
            dn1 * u_arr[i0]
            + dn2 * u_arr[i0 + 1]
            + dn3 * u_arr[i0 + 2]
            + dn4 * u_arr[i0 + 3]
        )

    def evaluate_curvature(
        self, u: np.ndarray, s: Union[float, np.ndarray, Sequence[float]]
    ) -> np.ndarray:
        """Evaluate exact cubic Hermite curvature ``u''(s)``."""
        u_arr = np.asarray(u, dtype=np.float64)
        elem, xi, _ = self._locate_array(s)
        ddn1, ddn2, ddn3, ddn4 = _hermite_shape_second_derivs(xi, self.h)
        i0 = 2 * elem
        return (
            ddn1 * u_arr[i0]
            + ddn2 * u_arr[i0 + 1]
            + ddn3 * u_arr[i0 + 2]
            + ddn4 * u_arr[i0 + 3]
        )

    def bending_energy(self, u: np.ndarray) -> float:
        """Compute bending strain energy ``0.5 * u^T K_bend u``."""
        u_arr = np.asarray(u, dtype=np.float64)
        val = 0.5 * float(u_arr @ self.K_bend @ u_arr)
        return max(0.0, val)

    def equilibrium_residual(self, u: np.ndarray, f: np.ndarray) -> float:
        """Evaluate reduced free-DOF relative equilibrium residual and BC error."""
        u_arr = np.asarray(u, dtype=np.float64)
        f_arr = np.asarray(f, dtype=np.float64)

        if self.end_condition is BeamEndCondition.PERIODIC:
            n_per = 2 * self.num_elements
            u_per = u_arr[:n_per]
            bc_err = max(
                abs(float(u_arr[n_per] - u_arr[0])),
                abs(float(u_arr[n_per + 1] - u_arr[1])),
            )
            f_per = f_arr[:n_per].copy()
            f_per[0] += f_arr[n_per]
            f_per[1] += f_arr[n_per + 1]
            if self._periodic_c is not None:
                c = self._periodic_c
                f_per = f_per - (float(np.dot(c, f_per)) / self._periodic_c_norm2) * c
                mean_err = abs(float(np.dot(c, u_per))) / self._periodic_c_norm2
                bc_err = max(bc_err, mean_err)
            assert self._K_per_raw is not None
            res_vec = self._K_per_raw @ u_per - f_per
            denom = max(float(np.linalg.norm(f_per)), 1.0)
            rel_res = float(np.linalg.norm(res_vec)) / denom
            return max(rel_res, bc_err)

        bc_err = 0.0
        if len(self._fixed_dofs) > 0:
            bc_err = float(np.max(np.abs(u_arr[self._fixed_dofs])))
        u_free = u_arr[self._free_dofs]
        f_free = f_arr[self._free_dofs]
        res_vec = self._K_reduced @ u_free - f_free
        denom = max(float(np.linalg.norm(f_free)), 1.0)
        rel_res = float(np.linalg.norm(res_vec)) / denom
        return max(rel_res, bc_err)


def _build_orthonormal_frame(
    direction: Sequence[float],
    principal_e1: Optional[Sequence[float]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct deterministic right-handed orthonormal frame ``(e1, e2, t)``."""
    t_raw = np.asarray(direction, dtype=np.float64)
    if t_raw.shape != (3,) or not np.all(np.isfinite(t_raw)):
        raise ValueError("direction must be a finite 3D vector of shape (3,).")
    norm = float(np.linalg.norm(t_raw))
    if norm <= 0.0:
        raise ValueError("direction must have non-zero length.")
    t = t_raw / norm

    if principal_e1 is not None:
        p1_raw = np.asarray(principal_e1, dtype=np.float64)
        if p1_raw.shape != (3,) or not np.all(np.isfinite(p1_raw)):
            raise ValueError("principal_e1 must be a finite 3D vector of shape (3,).")
        p1_norm = float(np.linalg.norm(p1_raw))
        if p1_norm <= 0.0:
            raise ValueError("principal_e1 must have non-zero length.")
        e1_proj = p1_raw - float(np.dot(p1_raw, t)) * t
        proj_norm = float(np.linalg.norm(e1_proj))
        if proj_norm <= 1e-12 * p1_norm:
            raise ValueError("principal_e1 cannot be collinear with beam direction.")
        e1 = e1_proj / proj_norm
    else:
        ref = (
            np.array([1.0, 0.0, 0.0], dtype=np.float64)
            if abs(t[0]) < 0.9
            else np.array([0.0, 1.0, 0.0], dtype=np.float64)
        )
        e1 = ref - float(np.dot(ref, t)) * t
        e1 /= float(np.linalg.norm(e1))

    e2 = np.cross(t, e1)
    e2 /= float(np.linalg.norm(e2))
    return e1, e2, t


def _resolve_axis_stiffness(
    *,
    youngs_modulus: float,
    iso_I: float,
    I_val: Optional[float],
    EI_val: Optional[float],
    axis_label: str,
) -> Tuple[float, float]:
    """Resolve ``(I, EI)`` for one principal bending axis with validation."""
    if I_val is not None:
        i_f = float(I_val)
        if not math.isfinite(i_f) or i_f <= 0.0:
            raise ValueError(f"I{axis_label} must be finite and > 0, got {I_val!r}.")
    else:
        i_f = None

    if EI_val is not None:
        ei_f = float(EI_val)
        if not math.isfinite(ei_f) or ei_f <= 0.0:
            raise ValueError(f"EI{axis_label} must be finite and > 0, got {EI_val!r}.")
    else:
        ei_f = None

    if i_f is not None and ei_f is not None:
        if not math.isclose(ei_f, youngs_modulus * i_f, rel_tol=1e-9, abs_tol=1e-15):
            raise ValueError(
                f"Conflicting I{axis_label}={i_f} and EI{axis_label}={ei_f} for E={youngs_modulus}."
            )
        return i_f, ei_f
    if ei_f is not None:
        return ei_f / youngs_modulus, ei_f
    if i_f is not None:
        return i_f, youngs_modulus * i_f
    return iso_I, youngs_modulus * iso_I


class EulerBernoulliBeam3D:
    """3D Euler-Bernoulli beam with isotropic or anisotropic dual-axis bending.

    Axis convention:
    - ``EI1`` governs transverse bending displacement ``v(s)`` along ``e1``
      (resisted by :math:`I_1 = \\int x_1^2\\,dA`).
    - ``EI2`` governs transverse bending displacement ``w(s)`` along ``e2``
      (resisted by :math:`I_2 = \\int x_2^2\\,dA`).
    """

    def __init__(
        self,
        length: float,
        radius: float,
        youngs_modulus: float,
        direction: Sequence[float] = (0.0, 0.0, 1.0),
        num_elements: int = 10,
        end_condition: BeamEndCondition = BeamEndCondition.SIMPLY_SUPPORTED,
        foundation_stiffness: float = 0.0,
        *,
        I1: Optional[float] = None,
        I2: Optional[float] = None,
        EI1: Optional[float] = None,
        EI2: Optional[float] = None,
        principal_e1: Optional[Sequence[float]] = None,
    ) -> None:
        radius_val = float(radius)
        if not math.isfinite(radius_val) or radius_val <= 0.0:
            raise ValueError(f"radius must be finite and > 0, got {radius!r}.")
        e_val = float(youngs_modulus)
        if not math.isfinite(e_val) or e_val <= 0.0:
            raise ValueError(f"youngs_modulus must be finite and > 0, got {youngs_modulus!r}.")

        self.length: float = float(length)
        self.radius: float = radius_val
        self.youngs_modulus: float = e_val

        iso_I = math.pi * (radius_val**4) / 4.0
        i1, ei1 = _resolve_axis_stiffness(
            youngs_modulus=e_val, iso_I=iso_I, I_val=I1, EI_val=EI1, axis_label="1"
        )
        i2, ei2 = _resolve_axis_stiffness(
            youngs_modulus=e_val, iso_I=iso_I, I_val=I2, EI_val=EI2, axis_label="2"
        )

        self.I1: float = i1
        self.I2: float = i2
        self.EI1: float = ei1
        self.EI2: float = ei2
        if I1 is None and I2 is None and EI1 is None and EI2 is None:
            self.moment_of_inertia: float = iso_I
            self.EI: float = e_val * iso_I
        else:
            self.moment_of_inertia = 0.5 * (i1 + i2)
            self.EI = 0.5 * (ei1 + ei2)

        self.e1, self.e2, self.t = _build_orthonormal_frame(direction, principal_e1=principal_e1)

        # Share one pre-factored 1D solver when isotropic; use independent solvers when EI1 != EI2.
        self.beam_1: EulerBernoulliBeam1D = EulerBernoulliBeam1D(
            length=self.length,
            EI=self.EI1,
            num_elements=num_elements,
            end_condition=end_condition,
            foundation_stiffness=foundation_stiffness,
        )
        if self.EI1 == self.EI2:
            self.beam_2: EulerBernoulliBeam1D = self.beam_1
        else:
            self.beam_2 = EulerBernoulliBeam1D(
                length=self.length,
                EI=self.EI2,
                num_elements=num_elements,
                end_condition=end_condition,
                foundation_stiffness=foundation_stiffness,
            )
        self.beam_1d: EulerBernoulliBeam1D = self.beam_1

    @property
    def is_anisotropic(self) -> bool:
        """Whether the two principal bending rigidities differ."""
        return not math.isclose(self.EI1, self.EI2, rel_tol=1e-12, abs_tol=0.0)

    @property
    def num_elements(self) -> int:
        return self.beam_1.num_elements

    @property
    def num_nodes(self) -> int:
        return self.beam_1.num_nodes

    @property
    def num_dofs(self) -> int:
        return self.beam_1.num_dofs

    @property
    def end_condition(self) -> BeamEndCondition:
        return self.beam_1.end_condition

    @property
    def foundation_stiffness(self) -> float:
        return self.beam_1.foundation_stiffness

    @property
    def max_compliance(self) -> float:
        return max(self.beam_1.max_compliance, self.beam_2.max_compliance)

    def local_compliance(self, s: float) -> float:
        """Return max transverse local compliance across both axes at arc-length ``s``."""
        return max(self.beam_1.local_compliance(s), self.beam_2.local_compliance(s))

    def local_compliance_axes(self, s: float) -> Tuple[float, float]:
        """Return ``(c1, c2)`` transverse local compliances along ``(e1, e2)`` at ``s``."""
        return (self.beam_1.local_compliance(s), self.beam_2.local_compliance(s))

    def peak_compliance(self, s: float) -> float:
        """Return peak beam-wide transverse deflection per unit point load at ``s``."""
        return max(self.beam_1.peak_compliance(s), self.beam_2.peak_compliance(s))

    def solve_from_nodal_loads(
        self, f1: np.ndarray, f2: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Solve transverse nodal DOFs ``(u1, u2)`` from projected nodal load vectors."""
        return (
            self.beam_1.solve_from_nodal_loads(f1),
            self.beam_2.solve_from_nodal_loads(f2),
        )

    def solve(
        self,
        point_loads: Iterable[PointLoad3D] = (),
        distributed_load: Optional[Sequence[float]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Project 3D point and distributed loads onto ``(e1, e2)`` and solve."""
        f1 = np.zeros(self.num_dofs, dtype=np.float64)
        f2 = np.zeros(self.num_dofs, dtype=np.float64)

        if distributed_load is not None:
            q_vec = np.asarray(distributed_load, dtype=np.float64)
            if q_vec.shape != (3,) or not np.all(np.isfinite(q_vec)):
                raise ValueError("distributed_load must be a finite 3D vector.")
            q1 = float(np.dot(q_vec, self.e1))
            q2 = float(np.dot(q_vec, self.e2))
            if q1 != 0.0:
                f1 += self.beam_1.assemble_distributed_load(q1)
            if q2 != 0.0:
                f2 += self.beam_2.assemble_distributed_load(q2)

        for load in point_loads:
            p1 = float(np.dot(load.force_vec, self.e1))
            p2 = float(np.dot(load.force_vec, self.e2))
            if p1 != 0.0:
                self.beam_1.add_point_load_inplace(f1, load.s, p1)
            if p2 != 0.0:
                self.beam_2.add_point_load_inplace(f2, load.s, p2)

        return self.solve_from_nodal_loads(f1, f2)

    def evaluate_displacement(
        self,
        u1: np.ndarray,
        u2: np.ndarray,
        s: Union[float, np.ndarray, Sequence[float]],
    ) -> np.ndarray:
        """Evaluate 3D transverse displacement ``v(s)*e1 + w(s)*e2`` of shape ``(M, 3)``."""
        v = self.beam_1.evaluate_deflection(u1, s)
        w = self.beam_2.evaluate_deflection(u2, s)
        return v[:, np.newaxis] * self.e1[np.newaxis, :] + w[:, np.newaxis] * self.e2[np.newaxis, :]

    def evaluate_tangent(
        self,
        u1: np.ndarray,
        u2: np.ndarray,
        s: Union[float, np.ndarray, Sequence[float]],
    ) -> np.ndarray:
        """Evaluate unit deformed centerline tangent ``(t + v' e1 + w' e2) / ||...||``."""
        dv = self.beam_1.evaluate_slope(u1, s)
        dw = self.beam_2.evaluate_slope(u2, s)
        raw = (
            self.t[np.newaxis, :]
            + dv[:, np.newaxis] * self.e1[np.newaxis, :]
            + dw[:, np.newaxis] * self.e2[np.newaxis, :]
        )
        norms = np.linalg.norm(raw, axis=1, keepdims=True)
        return raw / norms

    def evaluate_curvature(
        self,
        u1: np.ndarray,
        u2: np.ndarray,
        s: Union[float, np.ndarray, Sequence[float]],
    ) -> np.ndarray:
        """Evaluate total centerline bending curvature ``sqrt(v''(s)^2 + w''(s)^2)``."""
        ddv = self.beam_1.evaluate_curvature(u1, s)
        ddw = self.beam_2.evaluate_curvature(u2, s)
        return np.hypot(ddv, ddw)

    def bending_energy(self, u1: np.ndarray, u2: np.ndarray) -> float:
        """Return total bending strain energy ``U_1 + U_2``."""
        return self.beam_1.bending_energy(u1) + self.beam_2.bending_energy(u2)

    def equilibrium_residual(
        self,
        u1: np.ndarray,
        u2: np.ndarray,
        f1: np.ndarray,
        f2: np.ndarray,
    ) -> float:
        """Return max reduced free-DOF relative equilibrium residual across both planes."""
        return max(
            self.beam_1.equilibrium_residual(u1, f1),
            self.beam_2.equilibrium_residual(u2, f2),
        )
