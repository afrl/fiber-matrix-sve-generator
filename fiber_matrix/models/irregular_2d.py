"""2D irregular solid particle and void/pore shape descriptors, generators, and entities.

Mirrors the 3D ``ParticleShapeDescriptor`` / ``VoidShapeDescriptor`` idioms in 2D,
producing non-self-intersecting, centroid-centered, area-calibrated
:class:`~fiber_matrix.models.cross_section.CrossSection2D` contours (smooth periodic
cubic B-splines or sharp/filleted irregular polygons), together with rigid 2D entity
models (:class:`IrregularParticle2D` and :class:`IrregularVoid2D`) supporting exact
uniform scaling and improper 2D boundary reflection (``det = -1``).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Optional, Sequence, Tuple, Union

import numpy as np

from fiber_matrix.generation.shaped_packing_2d import ShapedFiber2D
from fiber_matrix.models.boundary import LinearBoundary
from fiber_matrix.models.cross_section import (
    CrossSection2D,
    _bspline_greens_integrals,
    _eval_periodic_cubic_bspline,
    _eval_piecewise_polygon,
    _is_simple_polygon,
    _polygon_signed_area_and_centroid,
    _sample_polygon_preserving_corners,
    _solve_periodic_cubic_bspline_ctrl,
)
from fiber_matrix.models.defects_2d import Pore2D


def _reject_bool_float(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a real number, not bool.")
    try:
        out = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a real number, got {value!r}.") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    return out


def _reject_bool_int(value: object, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {value!r}.")
    return int(value)


@dataclass(frozen=True)
class ParticleShapeDescriptor2D:
    """Shape descriptor for synthetic 2D irregular solid inclusions/particles.

    Parameters
    ----------
    equivalent_radius : float, optional
        Target area-equivalent circle radius ``R_eq = sqrt(A / pi)`` (``> 0``).
    aspect_ratio : float, optional
        Major-to-minor axis stretch ratio ``AR > 0`` (``a = sqrt(AR), b = 1/sqrt(AR)``;
        values in ``(0, 1)`` are valid and represent ``a < b``).
    roughness : float, optional
        Overall multi-mode radial harmonic perturbation amplitude in ``[0.0, 0.5)``.
    lobe_modes : int, optional
        Maximum harmonic mode ``k_max >= 2`` (modes ``k = 2 .. lobe_modes``).
    lobe_amplitudes : Optional[Tuple[float, ...]], optional
        Optional explicit non-negative amplitude spectrum of length ``lobe_modes - 1``.
    angularity : float, optional
        Sharpness / facet modulation parameter in ``[0.0, 0.9)``.
    n_ctrl : int, optional
        Number of periodic cubic B-spline control points (``>= max(8, 2 * lobe_modes)``
        when ``is_polygonal=False``) or polygon vertices (``>= 3`` when ``is_polygonal=True``).
    is_polygonal : bool, optional
        If ``True``, produces a straight-edged irregular polygon (or corner-filleted
        polygon if ``corner_radius > 0``); if ``False``, produces a smooth ``C^2``
        periodic cubic B-spline contour.
    corner_radius : float, optional
        Optional corner fillet radius (``>= 0.0``) when ``is_polygonal=True``.
    seed : Optional[int], optional
        Random seed for deterministic shape generation; if ``None``, draws from
        NumPy's global RNG state.
    """

    equivalent_radius: float = 1.0
    aspect_ratio: float = 1.30
    roughness: float = 0.22
    lobe_modes: int = 5
    lobe_amplitudes: Optional[Tuple[float, ...]] = None
    angularity: float = 0.25
    n_ctrl: int = 32
    is_polygonal: bool = False
    corner_radius: float = 0.0
    seed: Optional[int] = None

    def __post_init__(self) -> None:
        r_eq = _reject_bool_float(self.equivalent_radius, "equivalent_radius")
        if r_eq <= 0.0:
            raise ValueError(
                f"equivalent_radius must be > 0, got {self.equivalent_radius!r}."
            )

        ar = _reject_bool_float(self.aspect_ratio, "aspect_ratio")
        if ar <= 0.0:
            raise ValueError(f"aspect_ratio must be > 0, got {self.aspect_ratio!r}.")

        rough = _reject_bool_float(self.roughness, "roughness")
        if not (0.0 <= rough < 0.5):
            raise ValueError(
                f"roughness must lie in [0.0, 0.5), got {self.roughness!r}."
            )

        modes = _reject_bool_int(self.lobe_modes, "lobe_modes")
        if modes < 2:
            raise ValueError(f"lobe_modes must be >= 2, got {self.lobe_modes!r}.")

        amps_tuple: Optional[Tuple[float, ...]] = None
        if self.lobe_amplitudes is not None:
            if isinstance(self.lobe_amplitudes, (str, bytes)) or not isinstance(
                self.lobe_amplitudes, Sequence
            ):
                raise ValueError("lobe_amplitudes must be a sequence of floats or None.")
            expected_len = modes - 1
            if len(self.lobe_amplitudes) != expected_len:
                raise ValueError(
                    f"lobe_amplitudes must have length lobe_modes - 1 = {expected_len}, "
                    f"got {len(self.lobe_amplitudes)}."
                )
            parsed_amps = []
            for idx, val in enumerate(self.lobe_amplitudes):
                af = _reject_bool_float(val, f"lobe_amplitudes[{idx}]")
                if af < 0.0:
                    raise ValueError(
                        f"All lobe_amplitudes must be >= 0, got {val!r} at index {idx}."
                    )
                parsed_amps.append(af)
            amps_tuple = tuple(parsed_amps)

        ang = _reject_bool_float(self.angularity, "angularity")
        if not (0.0 <= ang < 0.9):
            raise ValueError(
                f"angularity must lie in [0.0, 0.9), got {self.angularity!r}."
            )

        if not isinstance(self.is_polygonal, (bool, np.bool_)):
            raise ValueError(
                f"is_polygonal must be a bool, got {self.is_polygonal!r}."
            )
        is_poly = bool(self.is_polygonal)

        n_c = _reject_bool_int(self.n_ctrl, "n_ctrl")
        if is_poly:
            if n_c < 3:
                raise ValueError(
                    f"n_ctrl must be >= 3 when is_polygonal=True, got {self.n_ctrl!r}."
                )
        else:
            min_ctrl = max(8, 2 * modes)
            if n_c < min_ctrl:
                raise ValueError(
                    f"n_ctrl must be >= max(8, 2 * lobe_modes) = {min_ctrl} when "
                    f"is_polygonal=False, got {self.n_ctrl!r}."
                )

        cr = _reject_bool_float(self.corner_radius, "corner_radius")
        if cr < 0.0:
            raise ValueError(
                f"corner_radius must be >= 0.0, got {self.corner_radius!r}."
            )

        seed_val: Optional[int] = None
        if self.seed is not None:
            seed_val = _reject_bool_int(self.seed, "seed")

        object.__setattr__(self, "equivalent_radius", r_eq)
        object.__setattr__(self, "aspect_ratio", ar)
        object.__setattr__(self, "roughness", rough)
        object.__setattr__(self, "lobe_modes", modes)
        object.__setattr__(self, "lobe_amplitudes", amps_tuple)
        object.__setattr__(self, "angularity", ang)
        object.__setattr__(self, "n_ctrl", n_c)
        object.__setattr__(self, "is_polygonal", is_poly)
        object.__setattr__(self, "corner_radius", cr)
        object.__setattr__(self, "seed", seed_val)


@dataclass(frozen=True)
class VoidShapeDescriptor2D(ParticleShapeDescriptor2D):
    """Shape descriptor for synthetic 2D irregular voids/pores.

    Inherits all parameters and validation rules of :class:`ParticleShapeDescriptor2D`
    with default morphology tuned to 2D composite pores.
    """

    equivalent_radius: float = 1.0
    aspect_ratio: float = 1.25
    roughness: float = 0.18
    lobe_modes: int = 5
    lobe_amplitudes: Optional[Tuple[float, ...]] = None
    angularity: float = 0.20
    n_ctrl: int = 32
    is_polygonal: bool = False
    corner_radius: float = 0.0
    seed: Optional[int] = None

    @classmethod
    def circular_pore(
        cls,
        equivalent_radius: float = 1.0,
        *,
        roughness: float = 0.06,
        angularity: float = 0.08,
        seed: Optional[int] = None,
    ) -> "VoidShapeDescriptor2D":
        """Create a nearly circular entrapped-gas microvoid descriptor."""
        return cls(
            equivalent_radius=equivalent_radius,
            aspect_ratio=1.0,
            roughness=roughness,
            angularity=angularity,
            seed=seed,
        )

    @classmethod
    def elongated_pore(
        cls,
        equivalent_radius: float = 1.0,
        *,
        aspect_ratio: float = 2.4,
        roughness: float = 0.16,
        angularity: float = 0.22,
        seed: Optional[int] = None,
    ) -> "VoidShapeDescriptor2D":
        """Create an elongated inter-ply / delamination-like pore descriptor."""
        return cls(
            equivalent_radius=equivalent_radius,
            aspect_ratio=aspect_ratio,
            roughness=roughness,
            angularity=angularity,
            seed=seed,
        )

    @classmethod
    def interstitial_pore(
        cls,
        equivalent_radius: float = 1.0,
        *,
        lobe_modes: int = 3,
        roughness: float = 0.28,
        angularity: float = 0.38,
        seed: Optional[int] = None,
    ) -> "VoidShapeDescriptor2D":
        """Create a cuspate multi-lobed interstitial matrix pore descriptor."""
        return cls(
            equivalent_radius=equivalent_radius,
            aspect_ratio=1.20,
            lobe_modes=lobe_modes,
            roughness=roughness,
            angularity=angularity,
            seed=seed,
        )


# ---------------------------------------------------------------------------
# Internal Radial Perturbation, Filleting & Reflection Helpers
# ---------------------------------------------------------------------------


def _sample_unit_radial_perturbation_2d(
    phi: np.ndarray,
    descriptor: ParticleShapeDescriptor2D,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(delta_low, delta_high)`` unit-scale radial perturbations at ``phi``.

    Separating ``k = 2`` from higher modes / sharp bumps allows iterative high-frequency
    damping by ``0.85`` if an extreme realization ever self-intersects after B-spline
    interpolation.
    """
    n_pts = phi.shape[0]
    delta_low = np.zeros(n_pts, dtype=np.float64)
    delta_high = np.zeros(n_pts, dtype=np.float64)

    modes = np.arange(2, descriptor.lobe_modes + 1, dtype=np.float64)
    phases = rng.uniform(0.0, 2.0 * math.pi, size=len(modes))

    if descriptor.lobe_amplitudes is not None:
        amps = np.asarray(descriptor.lobe_amplitudes, dtype=np.float64)
    elif descriptor.roughness > 0.0:
        weights = modes ** (-0.85)
        jitter = rng.uniform(0.65, 1.35, size=len(modes))
        raw = weights * jitter
        # Normalize so RMS of sum_k amp_k cos(k*phi + psi_k) equals descriptor.roughness:
        # RMS^2 = 0.5 * sum(amp_k^2) => sum(amp_k^2) = 2 * roughness^2
        norm = float(np.linalg.norm(raw))
        amps = (
            (math.sqrt(2.0) * descriptor.roughness / norm) * raw
            if norm > 0.0
            else np.zeros_like(raw)
        )
    else:
        amps = np.zeros(len(modes), dtype=np.float64)

    for idx, (k_val, amp_k, psi_k) in enumerate(zip(modes, amps, phases)):
        if amp_k <= 0.0:
            continue
        term = amp_k * np.cos(k_val * phi + psi_k)
        if idx == 0:
            delta_low += term
        else:
            delta_high += term

    # Add 3-5 localized directional von-Mises / Gaussian bumps controlled by angularity & roughness
    n_bumps = int(rng.integers(3, 6))
    bump_centers = rng.uniform(0.0, 2.0 * math.pi, size=n_bumps)
    ang_frac = descriptor.angularity / 0.9  # in [0, 1)
    # Narrower width sigma in [0.18, 0.55] as angularity increases
    sig_hi = max(0.20, 0.55 - 0.30 * ang_frac)
    sig_lo = max(0.18, 0.36 - 0.18 * ang_frac)
    if sig_lo > sig_hi:
        sig_lo, sig_hi = sig_hi, sig_lo
    bump_sigmas = rng.uniform(sig_lo, sig_hi, size=n_bumps)
    bump_scales = rng.uniform(0.65, 1.25, size=n_bumps)
    bump_signs = np.where(rng.random(size=n_bumps) >= 0.38, 1.0, -0.75)

    bump_base_amp = 0.30 * descriptor.angularity + 0.22 * descriptor.roughness
    if bump_base_amp > 0.0:
        bump_total = np.zeros(n_pts, dtype=np.float64)
        for c_ang, sig, b_sc, b_sgn in zip(
            bump_centers, bump_sigmas, bump_scales, bump_signs
        ):
            # Periodic Gaussian via 1 - cos(phi - c_ang) ~ 0.5 * dphi^2
            d_cos = np.maximum(0.0, 1.0 - np.cos(phi - c_ang))
            prof = np.exp(-d_cos / (0.5 * sig * sig))
            bump_total += (b_sgn * b_sc) * (prof - float(np.mean(prof)))
        b_rms = float(np.sqrt(np.mean(bump_total * bump_total)))
        if b_rms > 1e-12:
            bump_total *= (0.55 * bump_base_amp) / b_rms
        delta_high += bump_total

    return delta_low, delta_high


def _fillet_general_polygon_samples(
    verts: np.ndarray, corner_radius: float, pts_per_arc: int = 8
) -> np.ndarray:
    """Build smooth CCW sample points for a general (convex or concave) polygon with corner fillets."""
    r_req = float(corner_radius)
    n = verts.shape[0]
    pts: list[np.ndarray] = []

    # Precompute safe trim distance at each corner (capped at 0.42 of adjacent edge lengths)
    trims = np.zeros(n, dtype=np.float64)
    half_angs = np.zeros(n, dtype=np.float64)
    cross_vals = np.zeros(n, dtype=np.float64)
    eff_radii = np.zeros(n, dtype=np.float64)

    for i in range(n):
        p_prev = verts[(i - 1) % n]
        p_curr = verts[i]
        p_next = verts[(i + 1) % n]
        e_in = p_prev - p_curr
        e_out = p_next - p_curr
        l_in = float(np.linalg.norm(e_in))
        l_out = float(np.linalg.norm(e_out))
        if l_in <= 1e-15 or l_out <= 1e-15:
            continue
        u_in = e_in / l_in
        u_out = e_out / l_out
        cross_val = float(u_out[0] * u_in[1] - u_out[1] * u_in[0])
        dot_val = float(np.clip(np.dot(u_in, u_out), -1.0, 1.0))
        ang = math.acos(dot_val)
        if abs(cross_val) <= 1e-10 or ang >= math.pi - 1e-6 or ang <= 1e-4:
            continue
        half_a = 0.5 * ang
        tan_h = math.tan(half_a)
        max_trim = 0.42 * min(l_in, l_out)
        d_trim = min(r_req / tan_h, max_trim)
        r_eff = d_trim * tan_h
        trims[i] = d_trim
        half_angs[i] = half_a
        cross_vals[i] = cross_val
        eff_radii[i] = r_eff

    for i in range(n):
        p_prev = verts[(i - 1) % n]
        p_curr = verts[i]
        p_next = verts[(i + 1) % n]
        e_in = p_prev - p_curr
        e_out = p_next - p_curr
        l_in = float(np.linalg.norm(e_in))
        l_out = float(np.linalg.norm(e_out))
        u_in = e_in / max(l_in, 1e-30)
        u_out = e_out / max(l_out, 1e-30)

        if eff_radii[i] <= 1e-14:
            t_out = p_curr.copy()
            pts.append(t_out)
        else:
            d_trim = float(trims[i])
            r_eff = float(eff_radii[i])
            half_a = float(half_angs[i])
            t_in = p_curr + d_trim * u_in
            t_out = p_curr + d_trim * u_out
            bis = u_in + u_out
            bis_norm = float(np.linalg.norm(bis))
            if bis_norm <= 1e-14:
                pts.append(p_curr.copy())
                t_out = p_curr.copy()
            else:
                bis /= bis_norm
                center = p_curr + (r_eff / math.sin(half_a)) * bis
                ang_start = math.atan2(
                    float(t_in[1] - center[1]), float(t_in[0] - center[0])
                )
                ang_end = math.atan2(
                    float(t_out[1] - center[1]), float(t_out[0] - center[0])
                )
                if cross_vals[i] > 0.0:
                    # Convex CCW corner: arc sweeps CCW
                    d_ang = (ang_end - ang_start) % (2.0 * math.pi)
                    if d_ang > math.pi:
                        d_ang -= 2.0 * math.pi
                else:
                    # Concave reflex corner: arc sweeps CW
                    d_ang = -((ang_start - ang_end) % (2.0 * math.pi))
                    if d_ang < -math.pi:
                        d_ang += 2.0 * math.pi
                angles = np.linspace(ang_start, ang_start + d_ang, pts_per_arc + 1)
                for a_val in angles:
                    pts.append(
                        center
                        + r_eff
                        * np.array([math.cos(a_val), math.sin(a_val)], dtype=np.float64)
                    )

        # Intermediate samples along straight edge toward next corner's t_in
        j = (i + 1) % n
        next_curr = verts[j]
        ne_in = p_curr - next_curr
        nl_in = float(np.linalg.norm(ne_in))
        nu_in = ne_in / max(nl_in, 1e-30)
        next_t_in = (
            next_curr + float(trims[j]) * nu_in if eff_radii[j] > 1e-14 else next_curr
        )
        seg = next_t_in - t_out
        seg_len = float(np.linalg.norm(seg))
        if seg_len > 1e-12:
            n_mid = int(np.clip(round(seg_len / max(r_req, 1e-3 * seg_len)), 2, 8))
            for k in range(1, n_mid):
                pts.append(t_out + (k / float(n_mid)) * seg)

    cleaned: list[np.ndarray] = []
    for p in pts:
        if not cleaned or float(np.linalg.norm(p - cleaned[-1])) > 1e-11:
            cleaned.append(p)
    if len(cleaned) > 1 and float(np.linalg.norm(cleaned[0] - cleaned[-1])) <= 1e-11:
        cleaned.pop()
    return np.asarray(cleaned, dtype=np.float64)


def _generate_irregular_section_2d(
    descriptor: ParticleShapeDescriptor2D,
    *,
    family: str,
) -> CrossSection2D:
    if not isinstance(descriptor, ParticleShapeDescriptor2D):
        raise ValueError(
            "descriptor must be a ParticleShapeDescriptor2D or VoidShapeDescriptor2D, "
            f"got {type(descriptor).__name__}."
        )

    if descriptor.seed is not None:
        rng = np.random.default_rng(int(descriptor.seed))
    else:
        seed_val = int(np.random.randint(0, 2**31 - 1))
        rng = np.random.default_rng(seed_val)

    n = int(descriptor.n_ctrl)
    a_stretch = math.sqrt(descriptor.aspect_ratio)
    b_stretch = 1.0 / a_stretch
    r_eq = float(descriptor.equivalent_radius)
    unit_target_area = math.pi
    unit_corner_radius = float(descriptor.corner_radius) / r_eq

    if descriptor.is_polygonal:
        base_phi = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False, dtype=np.float64)
        dphi_step = 2.0 * math.pi / float(n)
        ang_frac = descriptor.angularity / 0.9
        raw_ang_jitter = rng.uniform(
            -0.34 * ang_frac * dphi_step, 0.34 * ang_frac * dphi_step, size=n
        )
        delta_low, delta_high = _sample_unit_radial_perturbation_2d(
            base_phi + raw_ang_jitter, descriptor, rng
        )
        if descriptor.angularity > 0.0:
            vertex_jitter = (
                0.16 * descriptor.angularity * rng.uniform(-1.0, 1.0, size=n)
            )
            delta_high = delta_high + (vertex_jitter - float(np.mean(vertex_jitter)))

        damp = 1.0
        verts_unit: Optional[np.ndarray] = None
        for _ in range(45):
            phi = base_phi + damp * raw_ang_jitter
            r = np.clip(1.0 + delta_low + damp * delta_high, 0.42, 1.68)
            cand = np.column_stack((a_stretch * r * np.cos(phi), b_stretch * r * np.sin(phi)))
            s_area, _ = _polygon_signed_area_and_centroid(cand)
            if s_area > 1e-12 and _is_simple_polygon(cand):
                verts_unit = cand
                break
            damp *= 0.85
            delta_low *= 0.95

        if verts_unit is None:
            r_clean = np.ones(n, dtype=np.float64)
            verts_unit = np.column_stack(
                (a_stretch * r_clean * np.cos(base_phi), b_stretch * r_clean * np.sin(base_phi))
            )

        u_area, u_cent = _polygon_signed_area_and_centroid(verts_unit)
        if u_area < 0.0:
            verts_unit = verts_unit[::-1].copy()
            u_area, u_cent = _polygon_signed_area_and_centroid(verts_unit)
        verts_centered = verts_unit - u_cent[np.newaxis, :]
        verts_cal = verts_centered * math.sqrt(unit_target_area / u_area)
        f_area, f_cent = _polygon_signed_area_and_centroid(verts_cal)
        verts_cal = (verts_cal - f_cent[np.newaxis, :]) * math.sqrt(
            unit_target_area / f_area
        )

        if unit_corner_radius <= 0.0:
            dense = _sample_polygon_preserving_corners(
                verts_cal, max(24, 4 * len(verts_cal))
            )
            ctrl = _solve_periodic_cubic_bspline_ctrl(dense)
            unit_sec = CrossSection2D(
                family=family,
                outer_control_points=ctrl,
                is_polygonal=True,
                outer_vertices=verts_cal,
                corner_radius=0.0,
                rotational_symmetry_order=1,
            )
            return unit_sec if r_eq == 1.0 else unit_sec.scaled(r_eq)

        # Corner-filleted irregular polygon calibrated at unit scale (R_eq = 1.0)
        # so validation and scale invariance hold across arbitrary equivalent_radius > 0.
        cr_try = unit_corner_radius
        ctrl_fillet: Optional[np.ndarray] = None
        m_ctrl = max(64, 8 * len(verts_cal))
        t_unif = np.linspace(0.0, 1.0, m_ctrl, endpoint=False, dtype=np.float64)
        t512 = np.linspace(0.0, 1.0, 512, endpoint=False, dtype=np.float64)
        t256 = np.linspace(0.0, 1.0, 256, endpoint=False, dtype=np.float64)
        t72 = np.linspace(0.0, 1.0, 72, endpoint=False, dtype=np.float64)

        for _ in range(20):
            rounded_pts = _fillet_general_polygon_samples(
                verts_cal, cr_try, pts_per_arc=16
            )
            if len(rounded_pts) >= 4 and _is_simple_polygon(rounded_pts):
                uniform_pts = _eval_piecewise_polygon(rounded_pts, t_unif)
                for cand_ctrl in (
                    _solve_periodic_cubic_bspline_ctrl(uniform_pts),
                    uniform_pts,
                ):
                    p512 = _eval_periodic_cubic_bspline(cand_ctrl, t512, deriv=0)
                    p256 = _eval_periodic_cubic_bspline(cand_ctrl, t256, deriv=0)
                    p72 = _eval_periodic_cubic_bspline(cand_ctrl, t72, deriv=0)
                    c_area, _, _ = _bspline_greens_integrals(cand_ctrl)
                    if (
                        c_area > 0.0
                        and _is_simple_polygon(p512)
                        and _is_simple_polygon(p256)
                        and _is_simple_polygon(p72)
                    ):
                        ctrl_fillet = cand_ctrl
                        break
                if ctrl_fillet is not None:
                    break
            cr_try *= 0.80

        if ctrl_fillet is None:
            ctrl_fillet = _sample_polygon_preserving_corners(verts_cal, m_ctrl)

        c_area, c_cent, _ = _bspline_greens_integrals(ctrl_fillet)
        ctrl_cal = (ctrl_fillet - c_cent[np.newaxis, :]) * math.sqrt(
            unit_target_area / c_area
        )
        c_area2, c_cent2, _ = _bspline_greens_integrals(ctrl_cal)
        ctrl_cal = (ctrl_cal - c_cent2[np.newaxis, :]) * math.sqrt(
            unit_target_area / c_area2
        )
        unit_sec = CrossSection2D(
            family=family,
            outer_control_points=ctrl_cal,
            is_polygonal=False,
            corner_radius=cr_try * math.sqrt(unit_target_area / c_area),
            rotational_symmetry_order=1,
        )
        return unit_sec if r_eq == 1.0 else unit_sec.scaled(r_eq)

    # Smooth periodic cubic B-spline contour built & validated at unit scale (R_eq = 1.0)
    phi = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False, dtype=np.float64)
    delta_low, delta_high = _sample_unit_radial_perturbation_2d(phi, descriptor, rng)

    t256 = np.linspace(0.0, 1.0, 256, endpoint=False, dtype=np.float64)
    t72 = np.linspace(0.0, 1.0, 72, endpoint=False, dtype=np.float64)

    damp = 1.0
    ctrl_unit: Optional[np.ndarray] = None
    for attempt in range(50):
        low_scale = 1.0 if attempt < 15 else (0.92 ** (attempt - 14))
        r = np.clip(1.0 + low_scale * delta_low + damp * delta_high, 0.42, 1.68)
        pts = np.column_stack((a_stretch * r * np.cos(phi), b_stretch * r * np.sin(phi)))
        cand_ctrl = _solve_periodic_cubic_bspline_ctrl(pts)
        u_area, _, _ = _bspline_greens_integrals(cand_ctrl)
        if u_area > 1e-12:
            p256 = _eval_periodic_cubic_bspline(cand_ctrl, t256, deriv=0)
            p72 = _eval_periodic_cubic_bspline(cand_ctrl, t72, deriv=0)
            if _is_simple_polygon(p256) and _is_simple_polygon(p72):
                ctrl_unit = cand_ctrl
                break
        damp *= 0.85

    if ctrl_unit is None:
        pts_ell = np.column_stack((a_stretch * np.cos(phi), b_stretch * np.sin(phi)))
        ctrl_unit = _solve_periodic_cubic_bspline_ctrl(pts_ell)

    u_area, u_cent, _ = _bspline_greens_integrals(ctrl_unit)
    if u_area < 0.0:
        ctrl_unit = ctrl_unit[::-1].copy()
        u_area, u_cent, _ = _bspline_greens_integrals(ctrl_unit)

    ctrl_centered = ctrl_unit - u_cent[np.newaxis, :]
    ctrl_cal = ctrl_centered * math.sqrt(unit_target_area / u_area)
    f_area, f_cent, _ = _bspline_greens_integrals(ctrl_cal)
    ctrl_cal = (ctrl_cal - f_cent[np.newaxis, :]) * math.sqrt(
        unit_target_area / f_area
    )

    unit_sec = CrossSection2D(
        family=family,
        outer_control_points=ctrl_cal,
        is_polygonal=False,
        corner_radius=0.0,
        rotational_symmetry_order=1,
    )
    return unit_sec if r_eq == 1.0 else unit_sec.scaled(r_eq)


def generate_irregular_particle_2d(
    descriptor: ParticleShapeDescriptor2D,
) -> CrossSection2D:
    """Generate a simple, centroid-centered, area-calibrated irregular 2D particle contour."""
    return _generate_irregular_section_2d(descriptor, family="irregular_particle")


def generate_irregular_void_2d(
    descriptor: Union[VoidShapeDescriptor2D, ParticleShapeDescriptor2D],
) -> CrossSection2D:
    """Generate a simple, centroid-centered, area-calibrated irregular 2D void/pore contour."""
    return _generate_irregular_section_2d(descriptor, family="irregular_void")


def _reflect_cross_section_local_y(sec: CrossSection2D) -> CrossSection2D:
    """Reflect ``sec`` across the local x-axis ``(x, y) -> (x, -y)`` while keeping CCW orientation."""
    flip = np.array([1.0, -1.0], dtype=np.float64)
    outer_ctrl = (sec.outer_control_points * flip[np.newaxis, :])[::-1].copy()
    outer_verts = (
        None
        if sec.outer_vertices is None
        else (sec.outer_vertices * flip[np.newaxis, :])[::-1].copy()
    )
    inner_ctrl = (
        None
        if sec.inner_control_points is None
        else (sec.inner_control_points * flip[np.newaxis, :])[::-1].copy()
    )
    inner_verts = (
        None
        if sec.inner_vertices is None
        else (sec.inner_vertices * flip[np.newaxis, :])[::-1].copy()
    )

    outer_eval = None
    if sec._exact_outer_eval is not None:
        orig_o = sec._exact_outer_eval
        outer_eval = lambda t_arr, fn=orig_o: fn(np.mod(1.0 - t_arr, 1.0)) * flip[
            np.newaxis, :
        ]
    inner_eval = None
    if sec._exact_inner_eval is not None:
        orig_i = sec._exact_inner_eval
        inner_eval = lambda t_arr, fn=orig_i: fn(np.mod(1.0 - t_arr, 1.0)) * flip[
            np.newaxis, :
        ]

    ixx, iyy, ixy = sec.second_moments()
    return CrossSection2D(
        family=sec.family,
        outer_control_points=outer_ctrl,
        inner_control_points=inner_ctrl,
        is_polygonal=sec.is_polygonal,
        outer_vertices=outer_verts,
        inner_vertices=inner_verts,
        corner_radius=sec.corner_radius,
        rotational_symmetry_order=sec.rotational_symmetry_order,
        _exact_outer_eval=outer_eval,
        _exact_inner_eval=inner_eval,
        _exact_outer_area=sec.outer_area,
        _exact_inner_area=sec.inner_area,
        _exact_moments=(ixx, iyy, -ixy),
        _validate=False,
    )


def _reflect_pose_across_boundary_2d(
    center: np.ndarray, angle: float, boundary: LinearBoundary
) -> Tuple[np.ndarray, float]:
    """Compute reflected center ``c'`` and reflected angle ``(2*beta - theta) mod 2*pi``."""
    if not isinstance(boundary, LinearBoundary):
        raise ValueError(
            f"boundary must be a LinearBoundary, got {type(boundary).__name__}."
        )
    p0 = np.asarray(boundary.points[0], dtype=np.float64)
    p1 = np.asarray(boundary.points[1], dtype=np.float64)
    seg = p1 - p0
    seg_len = float(np.linalg.norm(seg))
    if seg_len <= 1e-15:
        raise ValueError("Cannot reflect across a zero-length LinearBoundary.")
    t_hat = seg / seg_len
    beta = math.atan2(float(t_hat[1]), float(t_hat[0]))
    h_mat = 2.0 * np.outer(t_hat, t_hat) - np.eye(2, dtype=np.float64)
    c_ref = p0 + h_mat @ (np.asarray(center, dtype=np.float64) - p0)
    ang_ref = float((2.0 * beta - float(angle)) % (2.0 * math.pi))
    return c_ref, ang_ref


# ---------------------------------------------------------------------------
# Rigid 2D Entity Classes
# ---------------------------------------------------------------------------


class IrregularParticle2D(ShapedFiber2D):
    """Rigid 2D irregular solid particle backed by :class:`CrossSection2D`."""

    def __init__(
        self,
        index: int,
        center: Union[Sequence[float], np.ndarray],
        angle: float,
        section: CrossSection2D,
        descriptor: Optional[ParticleShapeDescriptor2D] = None,
    ) -> None:
        super().__init__(index=index, center=center, angle=angle, section=section)
        if descriptor is not None and not isinstance(
            descriptor, ParticleShapeDescriptor2D
        ):
            raise ValueError(
                "descriptor must be a ParticleShapeDescriptor2D or None, "
                f"got {type(descriptor).__name__}."
            )
        self.descriptor: Optional[ParticleShapeDescriptor2D] = descriptor

    @property
    def area(self) -> float:
        """Exact enclosed area of the particle cross-section."""
        return float(self.section.area)

    @property
    def equivalent_radius(self) -> float:
        """Area-equivalent circle radius ``sqrt(area / pi)``."""
        return math.sqrt(self.area / math.pi)

    def scaled(self, scale: float) -> "IrregularParticle2D":
        """Return a uniformly scaled copy of this particle at the same pose."""
        s = _reject_bool_float(scale, "scale")
        new_sec = self.section.scaled(s)
        new_desc = (
            None
            if self.descriptor is None
            else replace(
                self.descriptor,
                equivalent_radius=self.descriptor.equivalent_radius * s,
                corner_radius=self.descriptor.corner_radius * s,
            )
        )
        return IrregularParticle2D(
            index=self.index,
            center=self.center.copy(),
            angle=self.angle,
            section=new_sec,
            descriptor=new_desc,
        )

    def reflected_across_boundary(
        self, boundary: LinearBoundary, *, new_index: Optional[int] = None
    ) -> "IrregularParticle2D":
        """Return the exact improper 2D mirror image (``det = -1``) across ``boundary``."""
        c_ref, ang_ref = _reflect_pose_across_boundary_2d(
            self.center, self.angle, boundary
        )
        sec_ref = _reflect_cross_section_local_y(self.section)
        idx = self.index if new_index is None else _reject_bool_int(new_index, "new_index")
        return IrregularParticle2D(
            index=idx,
            center=c_ref,
            angle=ang_ref,
            section=sec_ref,
            descriptor=None,
        )


class IrregularVoid2D(Pore2D):
    """Rigid 2D irregular void/pore cavity backed by :class:`CrossSection2D`."""

    def __init__(
        self,
        index: int,
        center: Union[Sequence[float], np.ndarray],
        angle: float,
        contour: CrossSection2D,
        descriptor: Optional[ParticleShapeDescriptor2D] = None,
    ) -> None:
        super().__init__(index=index, center=center, angle=angle, contour=contour)
        if descriptor is not None and not isinstance(
            descriptor, ParticleShapeDescriptor2D
        ):
            raise ValueError(
                "descriptor must be a VoidShapeDescriptor2D, ParticleShapeDescriptor2D, "
                f"or None, got {type(descriptor).__name__}."
            )
        self.descriptor: Optional[ParticleShapeDescriptor2D] = descriptor

    @property
    def section(self) -> CrossSection2D:
        """Alias for ``self.contour`` for uniform compatibility with ``ShapedFiber2D`` and ``analysis``."""
        return self.contour

    def world_outer_polygon(
        self,
        n_pts: int = 64,
        shift: Optional[Union[Sequence[float], np.ndarray]] = None,
    ) -> np.ndarray:
        """Alias for :meth:`world_polygon` for seamless ``fiber_matrix.analysis`` compatibility."""
        return self.world_polygon(n_pts=n_pts, shift=shift)

    @property
    def equivalent_radius(self) -> float:
        """Area-equivalent circle radius ``sqrt(area / pi)``."""
        return math.sqrt(self.area / math.pi)

    def scaled(self, scale: float) -> "IrregularVoid2D":
        """Return a uniformly scaled copy of this void at the same pose."""
        s = _reject_bool_float(scale, "scale")
        new_contour = self.contour.scaled(s)
        new_desc = (
            None
            if self.descriptor is None
            else replace(
                self.descriptor,
                equivalent_radius=self.descriptor.equivalent_radius * s,
                corner_radius=self.descriptor.corner_radius * s,
            )
        )
        return IrregularVoid2D(
            index=self.index,
            center=self.center.copy(),
            angle=self.angle,
            contour=new_contour,
            descriptor=new_desc,
        )

    def reflected_across_boundary(
        self, boundary: LinearBoundary, *, new_index: Optional[int] = None
    ) -> "IrregularVoid2D":
        """Return the exact improper 2D mirror image (``det = -1``) across ``boundary``."""
        c_ref, ang_ref = _reflect_pose_across_boundary_2d(
            self.center, self.angle, boundary
        )
        contour_ref = _reflect_cross_section_local_y(self.contour)
        idx = self.index if new_index is None else _reject_bool_int(new_index, "new_index")
        return IrregularVoid2D(
            index=idx,
            center=c_ref,
            angle=ang_ref,
            contour=contour_ref,
            descriptor=None,
        )
