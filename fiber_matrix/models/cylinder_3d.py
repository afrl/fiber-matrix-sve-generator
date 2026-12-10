"""Deformable 3D cylinder model backed by Euler-Bernoulli simple beam theory."""

from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple, Union

import numpy as np

from fiber_matrix.models.beam import BeamEndCondition, EulerBernoulliBeam3D


class DeformableCylinder3D:
    """A 3D deformable circular cylinder modeled as an Euler-Bernoulli beam.

    The deformed centerline is given by:

    .. math::
        \\mathbf{r}(s) = \\mathbf{p}_{\\text{mid}} + (s - L/2)\\mathbf{t}
        + v(s)\\mathbf{e}_1 + w(s)\\mathbf{e}_2, \\quad s \\in [0, L].
    """

    def __init__(
        self,
        index: int,
        midpoint: Union[Sequence[float], np.ndarray],
        direction: Union[Sequence[float], np.ndarray],
        length: float,
        radius: float,
        youngs_modulus: float = 1.0,
        end_condition: BeamEndCondition = BeamEndCondition.SIMPLY_SUPPORTED,
        num_elements: int = 10,
        foundation_stiffness: float = 0.0,
        max_deflection_ratio: Optional[float] = None,
        continuous: bool = False,
        waviness_amplitude_1: float = 0.0,
        waviness_amplitude_2: float = 0.0,
        waviness_phase_1: float = 0.0,
        waviness_phase_2: float = 0.0,
        waviness_harmonics: int = 1,
    ) -> None:
        mid = np.asarray(midpoint, dtype=np.float64)
        if mid.shape != (3,) or not np.all(np.isfinite(mid)):
            raise ValueError("midpoint must be a finite 3D vector of shape (3,).")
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
        if isinstance(waviness_harmonics, bool) or not isinstance(waviness_harmonics, (int, np.integer)) or int(waviness_harmonics) < 1:
            raise ValueError(f"waviness_harmonics must be an integer >= 1, got {waviness_harmonics!r}.")

        self.beam: EulerBernoulliBeam3D = EulerBernoulliBeam3D(
            length=length,
            radius=radius,
            youngs_modulus=youngs_modulus,
            direction=direction,
            num_elements=num_elements,
            end_condition=end_condition,
            foundation_stiffness=foundation_stiffness,
        )

        is_cont = bool(continuous)
        if is_cont and abs(float(self.beam.t[2])) <= 1e-6:
            raise ValueError(
                "Continuous (infinite-length) cylinders must have a non-zero z direction component."
            )

        self.index: int = int(index)
        self.midpoint: np.ndarray = mid.copy()
        self.direction: np.ndarray = self.beam.t.copy()
        self.length: float = self.beam.length
        self.radius: float = self.beam.radius
        self.youngs_modulus: float = self.beam.youngs_modulus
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

        # Reusable dense grid for metric evaluation and AABB estimation.
        n_metric = max(4 * self.beam.num_elements + 1, 41)
        self._metric_s: np.ndarray = np.linspace(0.0, self.length, n_metric)
        self._default_s: np.ndarray = np.linspace(0.0, self.length, 2 * self.beam.num_elements + 1)

    @classmethod
    def from_angles(
        cls,
        index: int,
        midpoint: Union[Sequence[float], np.ndarray],
        theta: float,
        phi: float,
        length: float,
        radius: float,
        youngs_modulus: float = 1.0,
        end_condition: BeamEndCondition = BeamEndCondition.SIMPLY_SUPPORTED,
        num_elements: int = 10,
        foundation_stiffness: float = 0.0,
        max_deflection_ratio: Optional[float] = None,
        continuous: bool = False,
        waviness_amplitude_1: float = 0.0,
        waviness_amplitude_2: float = 0.0,
        waviness_phase_1: float = 0.0,
        waviness_phase_2: float = 0.0,
        waviness_harmonics: int = 1,
    ) -> "DeformableCylinder3D":
        """Construct a cylinder from polar misalignment angle ``theta`` (from +z) and azimuth ``phi``."""
        th = float(theta)
        ph = float(phi)
        if not (math.isfinite(th) and math.isfinite(ph)):
            raise ValueError("theta and phi must be finite.")
        direction = np.array(
            [
                math.sin(th) * math.cos(ph),
                math.sin(th) * math.sin(ph),
                math.cos(th),
            ],
            dtype=np.float64,
        )
        return cls(
            index=index,
            midpoint=midpoint,
            direction=direction,
            length=length,
            radius=radius,
            youngs_modulus=youngs_modulus,
            end_condition=end_condition,
            num_elements=num_elements,
            foundation_stiffness=foundation_stiffness,
            max_deflection_ratio=max_deflection_ratio,
            continuous=continuous,
            waviness_amplitude_1=waviness_amplitude_1,
            waviness_amplitude_2=waviness_amplitude_2,
            waviness_phase_1=waviness_phase_1,
            waviness_phase_2=waviness_phase_2,
            waviness_harmonics=waviness_harmonics,
        )

    @property
    def has_waviness(self) -> bool:
        """Whether this cylinder has non-zero intrinsic periodic waviness."""
        return (
            abs(self.waviness_amplitude_1) > 0.0
            or abs(self.waviness_amplitude_2) > 0.0
        )

    def _evaluate_waviness(
        self, s_arr: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Evaluate stress-free intrinsic periodic waviness ``(v0, w0)`` at ``s_arr``."""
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

    def _evaluate_waviness_slopes(
        self, s_arr: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Evaluate first derivatives ``(dv0/ds, dw0/ds)`` of intrinsic waviness."""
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
        """Evaluate second derivatives ``(d^2v0/ds^2, d^2w0/ds^2)`` of intrinsic waviness."""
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

    def apply_point_load(self, s: float, force_3d: Union[Sequence[float], np.ndarray]) -> None:
        """Project a 3D point force onto ``(e1, e2)`` and accumulate consistent Hermite nodal loads."""
        f_vec = np.asarray(force_3d, dtype=np.float64)
        p1 = float(np.dot(f_vec, self.beam.e1))
        p2 = float(np.dot(f_vec, self.beam.e2))
        if p1 != 0.0:
            self.beam.beam_1d.add_point_load_inplace(self.nodal_loads_1, s, p1)
        if p2 != 0.0:
            self.beam.beam_1d.add_point_load_inplace(self.nodal_loads_2, s, p2)

    def solve_beam(self) -> None:
        """Solve ``K u = f`` to update ``dofs_1`` and ``dofs_2`` from accumulated loads."""
        u1, u2 = self.beam.solve_from_nodal_loads(self.nodal_loads_1, self.nodal_loads_2)
        if self.max_deflection_ratio is not None:
            v = self.beam.beam_1d.evaluate_deflection(u1, self._metric_s)
            w = self.beam.beam_1d.evaluate_deflection(u2, self._metric_s)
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
        """Apply rigid-body translation to the cylinder reference midpoint."""
        d = np.asarray(delta, dtype=np.float64)
        if d.shape != (3,):
            raise ValueError("delta must have shape (3,).")
        self.midpoint = self.midpoint + d

    def get_centerline_points(
        self, s_values: Optional[Union[Sequence[float], np.ndarray]] = None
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
        self, s_values: Optional[Union[Sequence[float], np.ndarray]] = None
    ) -> np.ndarray:
        """Return ``(M, 3)`` unit deformed centerline tangents at ``s_values``."""
        s_arr = (
            self._default_s
            if s_values is None
            else np.atleast_1d(np.asarray(s_values, dtype=np.float64))
        )
        if not self.has_waviness:
            return self.beam.evaluate_tangent(self.dofs_1, self.dofs_2, s_arr)
        dv_e = self.beam.beam_1d.evaluate_slope(self.dofs_1, s_arr)
        dw_e = self.beam.beam_1d.evaluate_slope(self.dofs_2, s_arr)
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
        """Return end-to-end vector ``r(L) - r(0)`` (the z-continuation shift for periodic continuous fibers)."""
        ends = self.get_centerline_points(np.array([0.0, self.length], dtype=np.float64))
        return ends[1] - ends[0]

    def reference_arc_length(self) -> float:
        """Stress-free reference centerline arc length over ``s in [0, L]``."""
        if not self.has_waviness:
            return float(self.length)
        s_arr = self._metric_s
        dv0, dw0 = self._evaluate_waviness_slopes(s_arr)
        speed0 = np.sqrt(1.0 + dv0 * dv0 + dw0 * dw0)
        return float(np.trapezoid(speed0, s_arr))

    def arc_length(self) -> float:
        """Total deformed centerline arc length over ``s in [0, L]``."""
        if not self.has_waviness and self.max_deflection() <= 1e-14 * self.length:
            return float(self.length)
        s_arr = self._metric_s
        dv = self.beam.beam_1d.evaluate_slope(self.dofs_1, s_arr)
        dw = self.beam.beam_1d.evaluate_slope(self.dofs_2, s_arr)
        if self.has_waviness:
            dv0, dw0 = self._evaluate_waviness_slopes(s_arr)
            dv = dv + dv0
            dw = dw + dw0
        speed = np.sqrt(1.0 + dv * dv + dw * dw)
        return float(np.trapezoid(speed, s_arr))

    def get_extended_centerline_points_and_tangents(
        self,
        pad_length: float,
        n_samples: int,
        *,
        z_periodic: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Sample deformed centerline and unit tangents extended by ``pad_length`` past both ends.

        When ``z_periodic`` is True, points outside ``[0, L]`` use the exact periodic
        continuation ``r(s mod L) +/- (r(L) - r(0))`` so cross-sections cut on the
        bottom and top periodic planes are congruent translates. Otherwise, linear
        tangent extrapolation is used past ``s = 0`` and ``s = L``.
        """
        pad = float(pad_length)
        if not math.isfinite(pad) or pad < 0.0:
            raise ValueError(f"pad_length must be finite and >= 0, got {pad_length!r}.")
        n_pts = int(n_samples)
        if n_pts < 2:
            raise ValueError(f"n_samples must be >= 2, got {n_samples!r}.")

        if pad == 0.0:
            s_vals = np.linspace(0.0, self.length, n_pts, dtype=np.float64)
            return self.get_centerline_points(s_vals), self.get_centerline_tangents(s_vals)

        if z_periodic:
            # Use an exact integer-aligned grid over [0, L] extended symmetrically by
            # k_pad steps on each side so s=0 and s=L see identical spline neighborhoods.
            n_per_period = max(n_pts - 1, 2 * self.beam.num_elements, 24)
            ds = self.length / float(n_per_period)
            k_pad = max(4, int(math.ceil(pad / ds)))
            s_ext = np.arange(-k_pad, n_per_period + k_pad + 1, dtype=np.float64) * ds
            n_out = s_ext.shape[0]
            pts = np.empty((n_out, 3), dtype=np.float64)
            tans = np.empty((n_out, 3), dtype=np.float64)
            cont_vec = self.continuation_vector()
            k_shift = np.floor(s_ext / self.length)
            # Snap exact integer endpoints so s = L evaluates at s = L (not wrapped to 0)
            at_end = np.isclose(s_ext, self.length, atol=1e-12 * self.length)
            k_shift = np.where(at_end, 0.0, k_shift)
            s_wrapped = np.clip(s_ext - k_shift * self.length, 0.0, self.length)
            pts = (
                self.get_centerline_points(s_wrapped)
                + k_shift[:, np.newaxis] * cont_vec[np.newaxis, :]
            )
            tans = self.get_centerline_tangents(s_wrapped)
            return pts, tans

        s_ext = np.linspace(-pad, self.length + pad, n_pts, dtype=np.float64)
        pts = np.empty((n_pts, 3), dtype=np.float64)
        tans = np.empty((n_pts, 3), dtype=np.float64)

        mask_lo = s_ext < 0.0
        mask_hi = s_ext > self.length
        mask_mid = ~(mask_lo | mask_hi)

        if np.any(mask_mid):
            pts[mask_mid] = self.get_centerline_points(s_ext[mask_mid])
            tans[mask_mid] = self.get_centerline_tangents(s_ext[mask_mid])

        ends = self.get_centerline_points(np.array([0.0, self.length], dtype=np.float64))
        end_tans = self.get_centerline_tangents(np.array([0.0, self.length], dtype=np.float64))
        if np.any(mask_lo):
            ds_lo = s_ext[mask_lo]
            pts[mask_lo] = ends[0][np.newaxis, :] + ds_lo[:, np.newaxis] * end_tans[0][np.newaxis, :]
            tans[mask_lo] = end_tans[0][np.newaxis, :]
        if np.any(mask_hi):
            ds_hi = s_ext[mask_hi] - self.length
            pts[mask_hi] = ends[1][np.newaxis, :] + ds_hi[:, np.newaxis] * end_tans[1][np.newaxis, :]
            tans[mask_hi] = end_tans[1][np.newaxis, :]

        return pts, tans

    def chordal_sagitta_pad(self, s_polyline: np.ndarray) -> float:
        """Compute max midpoint deviation between polyline chords and exact Hermite curve."""
        pts = self.get_centerline_points(s_polyline)
        s_mids = 0.5 * (s_polyline[:-1] + s_polyline[1:])
        pts_mid_exact = self.get_centerline_points(s_mids)
        pts_mid_chord = 0.5 * (pts[:-1] + pts[1:])
        devs = np.linalg.norm(pts_mid_exact - pts_mid_chord, axis=1)
        return float(np.max(devs)) if devs.size > 0 else 0.0

    def get_aabb(
        self, shift: Optional[Union[Sequence[float], np.ndarray]] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return conservative 3D AABB ``(aabb_min, aabb_max)`` inflated by ``radius``."""
        pts = self.get_centerline_points(self._metric_s)
        sag_pad = self.chordal_sagitta_pad(self._metric_s)
        pad = self.radius + sag_pad
        aabb_min = pts.min(axis=0) - pad
        aabb_max = pts.max(axis=0) + pad
        if shift is not None:
            s_vec = np.asarray(shift, dtype=np.float64)
            aabb_min = aabb_min + s_vec
            aabb_max = aabb_max + s_vec
        return aabb_min, aabb_max

    def max_deflection(self) -> float:
        """Maximum transverse deflection magnitude along the cylinder."""
        v = self.beam.beam_1d.evaluate_deflection(self.dofs_1, self._metric_s)
        w = self.beam.beam_1d.evaluate_deflection(self.dofs_2, self._metric_s)
        return float(np.max(np.hypot(v, w)))

    def rms_deflection(self) -> float:
        """Root-mean-square transverse deflection along ``s in [0, L]``."""
        v = self.beam.beam_1d.evaluate_deflection(self.dofs_1, self._metric_s)
        w = self.beam.beam_1d.evaluate_deflection(self.dofs_2, self._metric_s)
        sq = v * v + w * w
        mean_sq = float(np.trapezoid(sq, self._metric_s) / self.length)
        return math.sqrt(max(0.0, mean_sq))

    def max_curvature(self) -> float:
        """Maximum centerline bending curvature along the cylinder."""
        if not self.has_waviness:
            kappa = self.beam.evaluate_curvature(self.dofs_1, self.dofs_2, self._metric_s)
            return float(np.max(kappa))
        s_arr = self._metric_s
        dv = self.beam.beam_1d.evaluate_slope(self.dofs_1, s_arr)
        dw = self.beam.beam_1d.evaluate_slope(self.dofs_2, s_arr)
        ddv = self.beam.beam_1d.evaluate_curvature(self.dofs_1, s_arr)
        ddw = self.beam.beam_1d.evaluate_curvature(self.dofs_2, s_arr)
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
        """Total Euler-Bernoulli bending strain energy."""
        return self.beam.bending_energy(self.dofs_1, self.dofs_2)

    def effective_misalignment_angle(self) -> float:
        """Angle in degrees between end-to-end deformed chord and the +z axis."""
        ends = self.get_centerline_points(np.array([0.0, self.length], dtype=np.float64))
        chord = ends[1] - ends[0]
        norm = float(np.linalg.norm(chord))
        if norm <= 0.0:
            return 0.0
        cos_ang = min(1.0, max(0.0, abs(float(chord[2]) / norm)))
        return math.degrees(math.acos(cos_ang))

    def rms_tangent_misalignment_deg(self) -> float:
        """RMS angle in degrees between deformed local tangent and the +z axis."""
        tans = self.get_centerline_tangents(self._metric_s)
        cos_ang = np.clip(np.abs(tans[:, 2]), 0.0, 1.0)
        angles_deg = np.degrees(np.arccos(cos_ang))
        mean_sq = float(np.trapezoid(angles_deg * angles_deg, self._metric_s) / self.length)
        return math.sqrt(max(0.0, mean_sq))

    def max_bending_angle_deg(self) -> float:
        """Maximum angle in degrees between deformed local tangent and undeformed axis."""
        tans = self.get_centerline_tangents(self._metric_s)
        cos_ang = np.clip(tans @ self.direction, -1.0, 1.0)
        angles_deg = np.degrees(np.arccos(cos_ang))
        return float(np.max(angles_deg))

    def verify_beam_equilibrium(self) -> float:
        """Return reduced free-DOF relative equilibrium residual across both transverse planes."""
        return self.beam.equilibrium_residual(
            self.dofs_1, self.dofs_2, self.nodal_loads_1, self.nodal_loads_2
        )
