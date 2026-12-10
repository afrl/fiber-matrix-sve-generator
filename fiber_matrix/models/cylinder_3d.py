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

        self.beam: EulerBernoulliBeam3D = EulerBernoulliBeam3D(
            length=length,
            radius=radius,
            youngs_modulus=youngs_modulus,
            direction=direction,
            num_elements=num_elements,
            end_condition=end_condition,
            foundation_stiffness=foundation_stiffness,
        )

        self.index: int = int(index)
        self.midpoint: np.ndarray = mid.copy()
        self.direction: np.ndarray = self.beam.t.copy()
        self.length: float = self.beam.length
        self.radius: float = self.beam.radius
        self.youngs_modulus: float = self.beam.youngs_modulus
        self.max_deflection_ratio: Optional[float] = ratio_val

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
        )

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
        return self.beam.evaluate_tangent(self.dofs_1, self.dofs_2, s_arr)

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
        kappa = self.beam.evaluate_curvature(self.dofs_1, self.dofs_2, self._metric_s)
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
