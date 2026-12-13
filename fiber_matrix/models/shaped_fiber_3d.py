"""3D swept and twisted non-circular fibers on anisotropic Euler-Bernoulli beams.

Provides:
- :func:`compute_bishop_frames` — exact discrete parallel-transport (Bishop) frames
  with zero discrete twist (``< 1e-12`` rad).
- :func:`measure_discrete_twist` — exact incremental discrete twist diagnostic
  relative to parallel transport.
- :class:`SweptShapedFiber3D` — 3D shaped fiber composing an anisotropic
  :class:`~fiber_matrix.models.beam.EulerBernoulliBeam3D` (strictly dispatching
  plane-1 and plane-2 mechanics to ``beam.beam_1`` and ``beam.beam_2``), with
  optional intrinsic waviness, initial roll, and linear axial twist.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple, Union

import numpy as np

from fiber_matrix.models.beam import (
    BeamEndCondition,
    EulerBernoulliBeam3D,
    _build_orthonormal_frame,
)
from fiber_matrix.models.cross_section import CrossSection2D


def _parallel_transport_vector(
    vec: np.ndarray, t_from: np.ndarray, t_to: np.ndarray
) -> np.ndarray:
    """Apply the minimal Rodrigues rotation mapping unit ``t_from`` to unit ``t_to``."""
    axis_raw = np.cross(t_from, t_to)
    sin_phi = float(np.linalg.norm(axis_raw))
    cos_phi = float(np.clip(np.dot(t_from, t_to), -1.0, 1.0))

    if sin_phi > 1e-14:
        axis = axis_raw / sin_phi
        # Exact Rodrigues formula using cos_phi and sin_phi directly
        rotated = (
            vec * cos_phi
            + np.cross(axis, vec) * sin_phi
            + axis * (float(np.dot(axis, vec)) * (1.0 - cos_phi))
        )
    elif cos_phi < 0.0:
        rotated = -vec
    else:
        rotated = vec.copy()

    # Re-orthogonalize against t_to to eliminate floating-point drift
    rotated = rotated - float(np.dot(rotated, t_to)) * t_to
    norm = float(np.linalg.norm(rotated))
    if norm <= 1e-15:
        raise RuntimeError("Parallel transport produced a degenerate normal vector.")
    return rotated / norm


def compute_bishop_frames(
    points: np.ndarray,
    tangents: np.ndarray,
    initial_u: Optional[Sequence[float]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact discrete Bishop (parallel-transport) orthonormal frames ``(U, V, T)``.

    Parameters
    ----------
    points : np.ndarray
        Centerline points of shape ``(M, 3)`` (validated for shape and finiteness).
    tangents : np.ndarray
        Centerline tangent vectors of shape ``(M, 3)`` (automatically unit-normalized).
    initial_u : Sequence[float], optional
        Optional initial normal direction projected orthogonal to ``tangents[0]``.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray, np.ndarray]
        Right-handed orthonormal frame arrays ``(U, V, T)``, each of shape ``(M, 3)``,
        satisfying ``U[k] . T[k] == 0``, ``V[k] = T[k] x U[k]``,
        ``det([U[k], V[k], T[k]]) == +1``, and zero discrete twist between adjacent
        stations to machine precision (``< 1e-12`` rad).
    """
    pts = np.asarray(points, dtype=np.float64)
    tans_raw = np.asarray(tangents, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] < 1:
        raise ValueError("points must have shape (M, 3) with M >= 1.")
    if tans_raw.shape != pts.shape:
        raise ValueError(
            f"tangents shape {tans_raw.shape} must match points shape {pts.shape}."
        )
    if not (np.all(np.isfinite(pts)) and np.all(np.isfinite(tans_raw))):
        raise ValueError("points and tangents must be finite.")

    t_norms = np.linalg.norm(tans_raw, axis=1, keepdims=True)
    if np.any(t_norms <= 1e-15):
        raise ValueError("All tangent vectors must have non-zero length.")
    T = tans_raw / t_norms

    m = pts.shape[0]
    U = np.empty((m, 3), dtype=np.float64)
    V = np.empty((m, 3), dtype=np.float64)

    t0 = T[0]
    if initial_u is not None:
        u0_raw = np.asarray(initial_u, dtype=np.float64)
        if u0_raw.shape != (3,) or not np.all(np.isfinite(u0_raw)):
            raise ValueError("initial_u must be a finite 3D vector of shape (3,).")
        u0_norm_in = float(np.linalg.norm(u0_raw))
        if u0_norm_in <= 0.0:
            raise ValueError("initial_u must have non-zero length.")
        u0_proj = u0_raw - float(np.dot(u0_raw, t0)) * t0
        proj_norm = float(np.linalg.norm(u0_proj))
        if proj_norm <= 1e-12 * u0_norm_in:
            raise ValueError("initial_u cannot be collinear with tangents[0].")
        u_curr = u0_proj / proj_norm
    else:
        ref = (
            np.array([1.0, 0.0, 0.0], dtype=np.float64)
            if abs(float(t0[0])) < 0.9
            else np.array([0.0, 1.0, 0.0], dtype=np.float64)
        )
        u_curr = ref - float(np.dot(ref, t0)) * t0
        u_curr /= float(np.linalg.norm(u_curr))

    v_curr = np.cross(t0, u_curr)
    v_curr /= float(np.linalg.norm(v_curr))
    U[0] = u_curr
    V[0] = v_curr

    for k in range(m - 1):
        u_next = _parallel_transport_vector(u_curr, T[k], T[k + 1])
        v_next = np.cross(T[k + 1], u_next)
        v_next /= float(np.linalg.norm(v_next))
        U[k + 1] = u_next
        V[k + 1] = v_next
        u_curr = u_next

    return U, V, T


def measure_discrete_twist(
    U: np.ndarray, V: np.ndarray, T: np.ndarray
) -> np.ndarray:
    """Measure incremental discrete twist angles ``tau_k`` (rad) relative to parallel transport.

    For each interval ``k -> k + 1``, parallel-transports ``(U[k], V[k])`` from
    ``T[k]`` to ``T[k+1]`` yielding ``(u_p, v_p)`` and computes
    ``tau_k = atan2(U[k+1] . v_p, U[k+1] . u_p)``.
    """
    m = T.shape[0]
    if m < 2:
        return np.empty((0,), dtype=np.float64)
    taus = np.empty(m - 1, dtype=np.float64)
    for k in range(m - 1):
        u_p = _parallel_transport_vector(U[k], T[k], T[k + 1])
        v_p = np.cross(T[k + 1], u_p)
        v_p /= float(np.linalg.norm(v_p))
        taus[k] = math.atan2(
            float(np.dot(U[k + 1], v_p)), float(np.dot(U[k + 1], u_p))
        )
    return taus


class SweptShapedFiber3D:
    """3D deformable swept and twisted non-circular fiber on an anisotropic beam.

    Directly composes an anisotropic :class:`EulerBernoulliBeam3D` (dispatching
    all plane-1 and plane-2 mechanics strictly to ``beam.beam_1`` and
    ``beam.beam_2``) and sweeps a :class:`CrossSection2D` along Bishop
    parallel-transport frames with linear axial twist
    :math:`\\psi(s) = \\psi_0 + \\Delta\\psi \\cdot (s / L)`.
    """

    def __init__(
        self,
        index: int,
        midpoint: Union[Sequence[float], np.ndarray],
        direction: Union[Sequence[float], np.ndarray],
        length: float,
        section: CrossSection2D,
        youngs_modulus: float = 1.0,
        end_condition: BeamEndCondition = BeamEndCondition.SIMPLY_SUPPORTED,
        num_elements: int = 10,
        foundation_stiffness: float = 0.0,
        *,
        initial_roll: float = 0.0,
        total_twist: float = 0.0,
        EI1: Optional[float] = None,
        EI2: Optional[float] = None,
        principal_e1: Optional[Sequence[float]] = None,
        max_deflection_ratio: Optional[float] = None,
        continuous: bool = False,
        waviness_amplitude_1: float = 0.0,
        waviness_amplitude_2: float = 0.0,
        waviness_phase_1: float = 0.0,
        waviness_phase_2: float = 0.0,
        waviness_harmonics: int = 1,
    ) -> None:
        if not isinstance(section, CrossSection2D):
            raise ValueError(
                f"section must be a CrossSection2D instance, got {type(section).__name__}."
            )
        mid = np.asarray(midpoint, dtype=np.float64).copy()
        if mid.shape != (3,) or not np.all(np.isfinite(mid)):
            raise ValueError("midpoint must be a finite 3D vector of shape (3,).")
        roll_f = float(initial_roll)
        twist_f = float(total_twist)
        if not (math.isfinite(roll_f) and math.isfinite(twist_f)):
            raise ValueError("initial_roll and total_twist must be finite floats.")

        if max_deflection_ratio is not None:
            ratio_val = float(max_deflection_ratio)
            if not math.isfinite(ratio_val) or ratio_val <= 0.0:
                raise ValueError("max_deflection_ratio must be None or a positive finite float.")
        else:
            ratio_val = None

        amp1 = float(waviness_amplitude_1)
        amp2 = float(waviness_amplitude_2)
        ph1 = float(waviness_phase_1)
        ph2 = float(waviness_phase_2)
        if not (math.isfinite(amp1) and math.isfinite(amp2) and math.isfinite(ph1) and math.isfinite(ph2)):
            raise ValueError("Waviness amplitudes and phases must be finite floats.")
        if (
            isinstance(waviness_harmonics, bool)
            or not isinstance(waviness_harmonics, (int, np.integer))
            or int(waviness_harmonics) < 1
        ):
            raise ValueError(f"waviness_harmonics must be an integer >= 1, got {waviness_harmonics!r}.")

        # Build cross-section reference frame (u_ref0, v_ref0, t) from direction and
        # optional principal_e1, separate from the beam's physical principal bending
        # frame so beam.e1 aligns with the cross-section's true physical major axis
        # rotated by (alpha_sec + initial_roll) at s = 0.
        u_ref0, v_ref0, _ = _build_orthonormal_frame(direction, principal_e1=principal_e1)
        i1_sec, i2_sec, alpha_sec = section.principal_moments()
        r_eq = math.sqrt(section.area / math.pi)

        self.reference_u0: np.ndarray = u_ref0.copy()
        self.reference_v0: np.ndarray = v_ref0.copy()
        self.section_principal_angle: float = float(alpha_sec)

        if EI1 is None and EI2 is None:
            theta_principal = self.section_principal_angle + roll_f
            beam_e1_dir = (
                math.cos(theta_principal) * u_ref0
                + math.sin(theta_principal) * v_ref0
            )
        else:
            beam_e1_dir = u_ref0

        self.beam: EulerBernoulliBeam3D = EulerBernoulliBeam3D(
            length=length,
            radius=r_eq,
            youngs_modulus=youngs_modulus,
            direction=direction,
            num_elements=num_elements,
            end_condition=end_condition,
            foundation_stiffness=foundation_stiffness,
            I1=None if EI1 is not None else i1_sec,
            I2=None if EI2 is not None else i2_sec,
            EI1=EI1,
            EI2=EI2,
            principal_e1=beam_e1_dir,
        )

        is_cont = bool(continuous)
        if is_cont and abs(float(self.beam.t[2])) <= 1e-6:
            raise ValueError(
                "Continuous swept fibers must have a non-zero z direction component."
            )

        self.index: int = int(index)
        self.midpoint: np.ndarray = mid
        self.direction: np.ndarray = self.beam.t.copy()
        self.length: float = self.beam.length
        self.section: CrossSection2D = section
        self.equivalent_radius: float = r_eq
        self.bounding_radius: float = section.bounding_radius
        self.youngs_modulus: float = self.beam.youngs_modulus
        self.initial_roll: float = roll_f
        self.total_twist: float = twist_f
        self.max_deflection_ratio: Optional[float] = ratio_val
        self.continuous: bool = is_cont
        self.waviness_amplitude_1: float = amp1
        self.waviness_amplitude_2: float = amp2
        self.waviness_phase_1: float = ph1
        self.waviness_phase_2: float = ph2
        self.waviness_harmonics: int = int(waviness_harmonics)

        n_dofs = self.beam.num_dofs
        self.nodal_loads_1: np.ndarray = np.zeros(n_dofs, dtype=np.float64)
        self.nodal_loads_2: np.ndarray = np.zeros(n_dofs, dtype=np.float64)
        self.dofs_1: np.ndarray = np.zeros(n_dofs, dtype=np.float64)
        self.dofs_2: np.ndarray = np.zeros(n_dofs, dtype=np.float64)

        n_metric = max(4 * self.beam.num_elements + 1, 41)
        self._metric_s: np.ndarray = np.linspace(0.0, self.length, n_metric)
        self._default_s: np.ndarray = np.linspace(0.0, self.length, 2 * self.beam.num_elements + 1)

    @property
    def EI1(self) -> float:
        return self.beam.EI1

    @property
    def EI2(self) -> float:
        return self.beam.EI2

    @property
    def has_waviness(self) -> bool:
        return abs(self.waviness_amplitude_1) > 0.0 or abs(self.waviness_amplitude_2) > 0.0

    def _evaluate_waviness(self, s_arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        omega = 2.0 * math.pi * float(self.waviness_harmonics) / self.length
        v0 = (
            self.waviness_amplitude_1 * np.sin(omega * s_arr + self.waviness_phase_1)
            if self.waviness_amplitude_1 != 0.0
            else np.zeros_like(s_arr)
        )
        w0 = (
            self.waviness_amplitude_2 * np.sin(omega * s_arr + self.waviness_phase_2)
            if self.waviness_amplitude_2 != 0.0
            else np.zeros_like(s_arr)
        )
        return v0, w0

    def _evaluate_waviness_slopes(self, s_arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        omega = 2.0 * math.pi * float(self.waviness_harmonics) / self.length
        dv0 = (
            (self.waviness_amplitude_1 * omega) * np.cos(omega * s_arr + self.waviness_phase_1)
            if self.waviness_amplitude_1 != 0.0
            else np.zeros_like(s_arr)
        )
        dw0 = (
            (self.waviness_amplitude_2 * omega) * np.cos(omega * s_arr + self.waviness_phase_2)
            if self.waviness_amplitude_2 != 0.0
            else np.zeros_like(s_arr)
        )
        return dv0, dw0

    def _evaluate_waviness_second_derivs(
        self, s_arr: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        omega = 2.0 * math.pi * float(self.waviness_harmonics) / self.length
        omega2 = omega * omega
        ddv0 = (
            -(self.waviness_amplitude_1 * omega2) * np.sin(omega * s_arr + self.waviness_phase_1)
            if self.waviness_amplitude_1 != 0.0
            else np.zeros_like(s_arr)
        )
        ddw0 = (
            -(self.waviness_amplitude_2 * omega2) * np.sin(omega * s_arr + self.waviness_phase_2)
            if self.waviness_amplitude_2 != 0.0
            else np.zeros_like(s_arr)
        )
        return ddv0, ddw0

    def reset_loads(self) -> None:
        """Clear accumulated nodal loads and deflections."""
        self.nodal_loads_1.fill(0.0)
        self.nodal_loads_2.fill(0.0)
        self.dofs_1.fill(0.0)
        self.dofs_2.fill(0.0)

    def apply_point_load(
        self, s: float, force_3d: Union[Sequence[float], np.ndarray]
    ) -> None:
        """Project a 3D point load onto ``(e1, e2)`` and accumulate onto ``beam_1`` / ``beam_2``."""
        f_vec = np.asarray(force_3d, dtype=np.float64)
        if f_vec.shape != (3,) or not np.all(np.isfinite(f_vec)):
            raise ValueError("force_3d must be a finite 3D vector of shape (3,).")
        p1 = float(np.dot(f_vec, self.beam.e1))
        p2 = float(np.dot(f_vec, self.beam.e2))
        if p1 != 0.0:
            self.beam.beam_1.add_point_load_inplace(self.nodal_loads_1, s, p1)
        if p2 != 0.0:
            self.beam.beam_2.add_point_load_inplace(self.nodal_loads_2, s, p2)

    def solve_beam(self) -> None:
        """Solve anisotropic dual-axis Euler-Bernoulli system updating ``dofs_1`` and ``dofs_2``."""
        u1, u2 = self.beam.solve_from_nodal_loads(self.nodal_loads_1, self.nodal_loads_2)
        if self.max_deflection_ratio is not None:
            v = self.beam.beam_1.evaluate_deflection(u1, self._metric_s)
            w = self.beam.beam_2.evaluate_deflection(u2, self._metric_s)
            max_d = float(np.max(np.hypot(v, w)))
            cap = self.max_deflection_ratio * self.length
            if max_d > cap and max_d > 0.0:
                scale = cap / max_d
                self.nodal_loads_1 *= scale
                self.nodal_loads_2 *= scale
                u1 = u1 * scale
                u2 = u2 * scale
        self.dofs_1 = u1
        self.dofs_2 = u2

    def translate(self, delta: Union[Sequence[float], np.ndarray]) -> None:
        """Apply rigid-body 3D translation to the reference midpoint."""
        d = np.asarray(delta, dtype=np.float64)
        if d.shape != (3,):
            raise ValueError("delta must have shape (3,).")
        self.midpoint = self.midpoint + d

    def twist_angle(self, s: Union[float, np.ndarray, Sequence[float]]) -> np.ndarray:
        """Linear axial twist angle ``psi(s) = initial_roll + total_twist * (s / L)``."""
        s_arr = np.atleast_1d(np.asarray(s, dtype=np.float64))
        return self.initial_roll + self.total_twist * (s_arr / self.length)

    def get_centerline_points(
        self, s_values: Optional[Union[float, Sequence[float], np.ndarray]] = None
    ) -> np.ndarray:
        """Return ``(M, 3)`` deformed 3D centerline points at ``s_values``."""
        s_arr = (
            self._default_s
            if s_values is None
            else np.atleast_1d(np.asarray(s_values, dtype=np.float64))
        )
        axial = (s_arr - 0.5 * self.length)[:, np.newaxis] * self.direction[np.newaxis, :]
        disp = self.beam.evaluate_displacement(self.dofs_1, self.dofs_2, s_arr)
        if self.has_waviness:
            v0, w0 = self._evaluate_waviness(s_arr)
            disp = disp + (
                v0[:, np.newaxis] * self.beam.e1[np.newaxis, :]
                + w0[:, np.newaxis] * self.beam.e2[np.newaxis, :]
            )
        return self.midpoint[np.newaxis, :] + axial + disp

    def get_centerline_tangents(
        self, s_values: Optional[Union[float, Sequence[float], np.ndarray]] = None
    ) -> np.ndarray:
        """Return ``(M, 3)`` unit deformed centerline tangents at ``s_values``."""
        s_arr = (
            self._default_s
            if s_values is None
            else np.atleast_1d(np.asarray(s_values, dtype=np.float64))
        )
        if not self.has_waviness:
            return self.beam.evaluate_tangent(self.dofs_1, self.dofs_2, s_arr)
        dv_e = self.beam.beam_1.evaluate_slope(self.dofs_1, s_arr)
        dw_e = self.beam.beam_2.evaluate_slope(self.dofs_2, s_arr)
        dv0, dw0 = self._evaluate_waviness_slopes(s_arr)
        dv = dv_e + dv0
        dw = dw_e + dw0
        raw = (
            self.beam.t[np.newaxis, :]
            + dv[:, np.newaxis] * self.beam.e1[np.newaxis, :]
            + dw[:, np.newaxis] * self.beam.e2[np.newaxis, :]
        )
        norms = np.linalg.norm(raw, axis=1, keepdims=True)
        return raw / norms

    def continuation_vector(self) -> np.ndarray:
        """End-to-end vector ``r(L) - r(0)`` for z-periodic continuation."""
        ends = self.get_centerline_points(np.array([0.0, self.length], dtype=np.float64))
        return ends[1] - ends[0]

    def get_frames(
        self,
        s_values: Optional[Union[float, Sequence[float], np.ndarray]] = None,
        *,
        apply_twist: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(U, V, T)`` orthonormal cross-section frames along the centerline.

        When ``apply_twist=False``, returns the exact untwisted Bishop parallel-transport
        frame starting from ``self.reference_u0`` at ``s = 0``. When ``apply_twist=True``,
        rotates ``(U, V)`` in each normal plane by
        ``psi(s) = initial_roll + total_twist * (s / L)``.
        """
        s_arr = (
            self._default_s
            if s_values is None
            else np.atleast_1d(np.asarray(s_values, dtype=np.float64))
        )
        if np.any(s_arr < -1e-12 * self.length) or np.any(s_arr > self.length * (1.0 + 1e-12)):
            raise ValueError(f"s_values must lie in [0, {self.length}].")
        s_clamped = np.clip(s_arr, 0.0, self.length)

        # If s_clamped is already a dense ascending grid starting at 0, compute directly
        # so consecutive intervals have machine-zero discrete twist.
        max_step_thresh = self.length / float(max(2 * self.beam.num_elements, 16))
        is_dense_from_zero = (
            s_clamped.size >= 2
            and abs(float(s_clamped[0])) <= 1e-12 * self.length
            and bool(np.all(np.diff(s_clamped) > 0.0))
            and float(np.max(np.diff(s_clamped))) <= max_step_thresh * 1.01
        )

        if is_dense_from_zero:
            pts = self.get_centerline_points(s_clamped)
            tans = self.get_centerline_tangents(s_clamped)
            U, V, T = compute_bishop_frames(pts, tans, initial_u=self.reference_u0)
        else:
            # Merge with dense grid starting at s=0 so sparse/interior queries receive
            # accurate parallel transport from s=0.
            n_dense = max(4 * self.beam.num_elements + 1, 65)
            s_dense = np.linspace(0.0, self.length, n_dense, dtype=np.float64)
            s_union, inv_idx = np.unique(
                np.concatenate((s_dense, s_clamped)), return_inverse=True
            )
            pts_u = self.get_centerline_points(s_union)
            tans_u = self.get_centerline_tangents(s_union)
            U_u, V_u, T_u = compute_bishop_frames(pts_u, tans_u, initial_u=self.reference_u0)
            q_idx = inv_idx[n_dense:]
            U = U_u[q_idx]
            V = V_u[q_idx]
            T = T_u[q_idx]

        if apply_twist:
            psi = self.twist_angle(s_clamped)
            c = np.cos(psi)[:, np.newaxis]
            s = np.sin(psi)[:, np.newaxis]
            U_tw = c * U + s * V
            V_tw = -s * U + c * V
            return U_tw, V_tw, T

        return U, V, T

    def evaluate_cross_section_3d(
        self,
        s: float,
        n_contour: int = 32,
        *,
        apply_twist: bool = True,
        inner: bool = False,
    ) -> np.ndarray:
        """Evaluate 3D world-space cross-section contour points ``(n_contour, 3)`` at ``s``."""
        s_val = float(s)
        s_arr = np.array([s_val], dtype=np.float64)
        center = self.get_centerline_points(s_arr)[0]
        U, V, _ = self.get_frames(s_arr, apply_twist=apply_twist)
        u = U[0]
        v = V[0]

        if inner:
            local = self.section.sample_inner_polygon(n_contour)
            if local is None:
                raise ValueError("Cross-section is not hollow; cannot evaluate inner contour.")
        else:
            local = self.section.sample_polygon(n_contour)

        return (
            center[np.newaxis, :]
            + local[:, 0:1] * u[np.newaxis, :]
            + local[:, 1:2] * v[np.newaxis, :]
        )

    def get_extended_centerline_and_frames(
        self,
        pad_length: float,
        n_stations: int,
        *,
        z_periodic: bool = False,
        apply_twist: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Sample centerline points and orthonormal frames ``(pts, U, V, T)`` optionally padded past ends."""
        pad = float(pad_length)
        if not math.isfinite(pad) or pad < 0.0:
            raise ValueError(f"pad_length must be finite and >= 0, got {pad_length!r}.")
        n_st = max(int(n_stations), 2)

        if pad == 0.0:
            s_vals = np.linspace(0.0, self.length, n_st, dtype=np.float64)
            pts = self.get_centerline_points(s_vals)
            U, V, T = self.get_frames(s_vals, apply_twist=apply_twist)
            return pts, U, V, T

        if z_periodic:
            n_per_period = max(n_st - 1, 2 * self.beam.num_elements, 24)
            ds = self.length / float(n_per_period)
            k_pad = max(3, int(math.ceil(pad / ds)))
            s_period = np.arange(0, n_per_period + 1, dtype=np.float64) * ds
            pts_p = self.get_centerline_points(s_period)
            tans_p = self.get_centerline_tangents(s_period)
            U_p, V_p, T_p = compute_bishop_frames(pts_p, tans_p, initial_u=self.reference_u0)

            # Compensate any small 3D closed-loop geometric holonomy so frame at s=L
            # aligns strictly with frame at s=0 modulo total_twist.
            holonomy = math.atan2(
                float(np.dot(U_p[-1], V_p[0])), float(np.dot(U_p[-1], U_p[0]))
            )
            eff_twist_per_period = (self.total_twist if apply_twist else 0.0) - holonomy

            # Build periodic frames on [0, L)
            psi_p = (self.initial_roll if apply_twist else 0.0) + eff_twist_per_period * (
                s_period[:-1] / self.length
            )
            c_p = np.cos(psi_p)[:, np.newaxis]
            s_p = np.sin(psi_p)[:, np.newaxis]
            U_base = c_p * U_p[:-1] + s_p * V_p[:-1]
            V_base = -s_p * U_p[:-1] + c_p * V_p[:-1]
            T_base = T_p[:-1]

            cont_vec = self.continuation_vector()
            idx_ext = np.arange(-k_pad, n_per_period + k_pad + 1, dtype=np.int64)
            k_shift = np.floor_divide(idx_ext, n_per_period)
            mod_idx = np.mod(idx_ext, n_per_period)

            pts_ext = pts_p[mod_idx] + k_shift[:, np.newaxis] * cont_vec[np.newaxis, :]
            T_ext = T_base[mod_idx]
            # Rotate shifted-period frames by integer multiples of total_twist so twist is C^inf continuous
            if apply_twist and abs(self.total_twist) > 1e-15:
                dpsi = k_shift.astype(np.float64) * self.total_twist
                cd = np.cos(dpsi)[:, np.newaxis]
                sd = np.sin(dpsi)[:, np.newaxis]
                U_ext = cd * U_base[mod_idx] + sd * V_base[mod_idx]
                V_ext = -sd * U_base[mod_idx] + cd * V_base[mod_idx]
            else:
                U_ext = U_base[mod_idx]
                V_ext = V_base[mod_idx]
            return pts_ext, U_ext, V_ext, T_ext

        # Non-periodic extension: linear tangent continuation past ends
        s_mid = np.linspace(0.0, self.length, n_st, dtype=np.float64)
        ds_nom = self.length / float(n_st - 1)
        k_pad = max(2, int(math.ceil(pad / ds_nom)))
        s_lo = np.linspace(-pad, 0.0, k_pad + 1, dtype=np.float64)[:-1]
        s_hi = np.linspace(self.length, self.length + pad, k_pad + 1, dtype=np.float64)[1:]
        s_all = np.concatenate((s_lo, s_mid, s_hi))

        pts_mid = self.get_centerline_points(s_mid)
        U_mid, V_mid, T_mid = self.get_frames(s_mid, apply_twist=False)

        pts_lo = pts_mid[0][np.newaxis, :] + s_lo[:, np.newaxis] * T_mid[0][np.newaxis, :]
        pts_hi = (
            pts_mid[-1][np.newaxis, :]
            + (s_hi - self.length)[:, np.newaxis] * T_mid[-1][np.newaxis, :]
        )
        pts_ext = np.vstack((pts_lo, pts_mid, pts_hi))
        U_ext = np.vstack(
            (np.repeat(U_mid[0:1], len(s_lo), axis=0), U_mid, np.repeat(U_mid[-1:], len(s_hi), axis=0))
        )
        V_ext = np.vstack(
            (np.repeat(V_mid[0:1], len(s_lo), axis=0), V_mid, np.repeat(V_mid[-1:], len(s_hi), axis=0))
        )
        T_ext = np.vstack(
            (np.repeat(T_mid[0:1], len(s_lo), axis=0), T_mid, np.repeat(T_mid[-1:], len(s_hi), axis=0))
        )

        if apply_twist:
            psi = self.twist_angle(s_all)
            c = np.cos(psi)[:, np.newaxis]
            s = np.sin(psi)[:, np.newaxis]
            U_tw = c * U_ext + s * V_ext
            V_tw = -s * U_ext + c * V_ext
            return pts_ext, U_tw, V_tw, T_ext
        return pts_ext, U_ext, V_ext, T_ext

    def get_aabb(
        self, shift: Optional[Union[Sequence[float], np.ndarray]] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return conservative 3D AABB ``(aabb_min, aabb_max)`` inflated by ``bounding_radius``."""
        pts = self.get_centerline_points(self._metric_s)
        pad = self.bounding_radius
        aabb_min = pts.min(axis=0) - pad
        aabb_max = pts.max(axis=0) + pad
        if shift is not None:
            s_vec = np.asarray(shift, dtype=np.float64)
            aabb_min = aabb_min + s_vec
            aabb_max = aabb_max + s_vec
        return aabb_min, aabb_max

    def max_deflection(self) -> float:
        """Maximum transverse deflection magnitude along the fiber."""
        v = self.beam.beam_1.evaluate_deflection(self.dofs_1, self._metric_s)
        w = self.beam.beam_2.evaluate_deflection(self.dofs_2, self._metric_s)
        return float(np.max(np.hypot(v, w)))

    def max_curvature(self) -> float:
        """Maximum centerline bending curvature along the fiber."""
        if not self.has_waviness:
            kappa = self.beam.evaluate_curvature(self.dofs_1, self.dofs_2, self._metric_s)
            return float(np.max(kappa))
        s_arr = self._metric_s
        dv = self.beam.beam_1.evaluate_slope(self.dofs_1, s_arr)
        dw = self.beam.beam_2.evaluate_slope(self.dofs_2, s_arr)
        ddv = self.beam.beam_1.evaluate_curvature(self.dofs_1, s_arr)
        ddw = self.beam.beam_2.evaluate_curvature(self.dofs_2, s_arr)
        dv0, dw0 = self._evaluate_waviness_slopes(s_arr)
        ddv0, ddw0 = self._evaluate_waviness_second_derivs(s_arr)
        dv_tot = dv + dv0
        dw_tot = dw + dw0
        ddv_tot = ddv + ddv0
        ddw_tot = ddw + ddw0
        r1 = (
            self.beam.t[np.newaxis, :]
            + dv_tot[:, np.newaxis] * self.beam.e1[np.newaxis, :]
            + dw_tot[:, np.newaxis] * self.beam.e2[np.newaxis, :]
        )
        r2 = (
            ddv_tot[:, np.newaxis] * self.beam.e1[np.newaxis, :]
            + ddw_tot[:, np.newaxis] * self.beam.e2[np.newaxis, :]
        )
        cross = np.cross(r1, r2)
        speed = np.linalg.norm(r1, axis=1)
        kappa = np.linalg.norm(cross, axis=1) / np.maximum(speed**3, 1e-30)
        return float(np.max(kappa))

    def bending_energy(self) -> float:
        """Total anisotropic Euler-Bernoulli bending strain energy."""
        return self.beam.bending_energy(self.dofs_1, self.dofs_2)

    def verify_beam_equilibrium(self) -> float:
        """Return max reduced free-DOF relative equilibrium residual across both axes."""
        return self.beam.equilibrium_residual(
            self.dofs_1, self.dofs_2, self.nodal_loads_1, self.nodal_loads_2
        )
