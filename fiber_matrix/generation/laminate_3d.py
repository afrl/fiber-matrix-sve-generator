"""Commensurate periodic stacked laminated composite 3D unit cell generator.

Supports stacked cross-ply (``[0/90]``), angle-ply (``[+45/-45]``), and general
rational-slope commensurate multi-directional laminates with thin resin-rich
inter-ply layers (``"Interply"``), both in-plane (X/Y) periodicity
(``periodic_z=False``) and full 3D (X/Y/Z) periodicity (``periodic_z=True``),
and interlaminar voids / delaminations (:class:`InterlaminarVoidSpec`).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
import math
from typing import List, Optional, Tuple, Union

import numpy as np

from fiber_matrix.generation.placement import FiberPlacementSolver
from fiber_matrix.models.boundary import BoundaryType, LinearBoundary
from fiber_matrix.models.boundary_3d import BoxDomain3D
from fiber_matrix.models.fiber import PeriodicPrimaryFiber
from fiber_matrix.models.laminate import (
    InterlaminarVoidSpec,
    LaminateFiber3D,
    PlySpec,
)


@dataclass(frozen=True)
class LaminatePackingReport:
    """Verification report for geometric packing & periodicity of a :class:`LaminateRVE3D`."""

    passed: bool
    num_plies: int
    num_fibers: int
    max_intra_ply_overlap: float
    min_intra_ply_clearance: float
    min_ply_z_margin: float
    max_periodicity_error: float


def _normalize_angle_deg(angle_deg: float) -> float:
    """Wrap an angle in degrees into ``(-90, 90]`` (since fibers are undirected)."""
    a = ((float(angle_deg) + 90.0) % 180.0) - 90.0
    if a <= -90.0 + 1e-12:
        a = 90.0
    if abs(a) <= 1e-12:
        a = 0.0
    return a


def _resolve_commensurate_pq(
    angle_deg: float,
    lx: float,
    ly: float,
    *,
    max_den: int = 16,
    angle_tol_rad: float = 1e-4,
) -> Tuple[int, int, float, float]:
    """Compute coprime lattice integers ``(p, q)``, transverse period ``P_eta``, and repeat length ``D``.

    Solves ``tan(theta) = (q * Ly) / (p * Lx)`` with ``gcd(|p|, |q|) == 1`` and
    canonical sign ``p > 0`` (or ``(0, 1)`` for ``90 deg``). Raises ``ValueError``
    if ``angle_deg`` is not commensurate with ``(lx, ly)``.
    """
    ang_norm = _normalize_angle_deg(angle_deg)
    rad = math.radians(ang_norm)
    c = math.cos(rad)
    s = math.sin(rad)

    if abs(s) <= 1e-9:
        p, q = 1, 0
    elif abs(c) <= 1e-9:
        p, q = 0, 1
    else:
        ratio = (lx / ly) * (s / c)
        frac = Fraction(ratio).limit_denominator(max_den)
        p = int(frac.denominator)
        q = int(frac.numerator)
        g = math.gcd(abs(p), abs(q))
        p //= g
        q //= g
        if p < 0:
            p, q = -p, -q

        approx_rad = math.atan2(q * ly, p * lx)
        # Compare undirected lines modulo pi
        ang_diff = abs(((approx_rad - rad + 0.5 * math.pi) % math.pi) - 0.5 * math.pi)
        if ang_diff > angle_tol_rad:
            raise ValueError(
                f"Ply angle {angle_deg:.4g} deg is not commensurate with in_plane_dims=({lx:.6g}, {ly:.6g}) "
                f"(nearest rational slope ({p}, {q}) has angular mismatch {math.degrees(ang_diff):.4g} deg). "
                "Adjust in_plane_dims so (Lx / Ly) * tan(theta) is rational with small denominator, "
                "or omit in_plane_dims for automatic commensurate sizing."
            )

    repeat_len = math.hypot(p * lx, q * ly)
    p_eta = (lx * ly) / repeat_len
    return p, q, p_eta, repeat_len


def _compute_auto_in_plane_dims(
    plies: Sequence[PlySpec],
    *,
    min_spacing_ratio: float,
) -> Tuple[float, float]:
    """Choose compact, exact commensurate ``(Lx, Ly)`` for ``plies``."""
    oblique_mags: List[float] = []
    for ply in plies:
        ang = _normalize_angle_deg(ply.angle_deg)
        if abs(ang) > 1e-6 and abs(abs(ang) - 90.0) > 1e-6:
            mag = abs(ang)
            if not any(abs(mag - prev) <= 1e-4 for prev in oblique_mags):
                oblique_mags.append(mag)

    # Choose aspect ratio Ly / Lx
    if len(oblique_mags) == 0:
        aspect = 1.0
    elif len(oblique_mags) == 1:
        # Exact (p, q) = (1, +-1) for +-theta as well as (1, 0) for 0 deg and (0, 1) for 90 deg
        aspect = math.tan(math.radians(oblique_mags[0]))
    else:
        # Multiple distinct oblique magnitudes: use square cell and verify rational commensurability
        aspect = 1.0

    # Determine unit-Lx transverse period factor per ply
    unit_lx = 1.0
    unit_ly = aspect
    min_scale_req = 0.0
    for ply in plies:
        _, _, p_eta_unit, _ = _resolve_commensurate_pq(ply.angle_deg, unit_lx, unit_ly)
        r = ply.fiber_radius
        h = ply.thickness
        # Guarantee comfortable transverse width for packing and requested num_fibers/vf
        min_p_eta = max(6.0 * r * (1.0 + min_spacing_ratio), 1.2 * h)
        if ply.num_fibers is not None:
            # Ensure target vf (or physical packing) fits comfortably
            req_area = (ply.num_fibers * math.pi * r * r) / ply.fiber_vf
            min_p_eta = max(min_p_eta, req_area / h)
        else:
            # Ensure at least ~4 fibers per ply so realized vf tracks target vf well
            req_area = (4.0 * math.pi * r * r) / ply.fiber_vf
            min_p_eta = max(min_p_eta, req_area / h)
        min_scale_req = max(min_scale_req, min_p_eta / p_eta_unit)

    lx = float(min_scale_req)
    ly = float(min_scale_req * aspect)
    return lx, ly


def _create_ply_2d_boundaries(
    p_eta: float, z_lo_inner: float, z_hi_inner: float
) -> List[LinearBoundary]:
    """Build 2D rectangle boundaries ``[0, P_eta] x [z_lo_inner, z_hi_inner]``: PERIODIC in eta, FINITE in z."""
    pts = [
        np.array([0.0, z_lo_inner], dtype=np.float64),
        np.array([p_eta, z_lo_inner], dtype=np.float64),
        np.array([p_eta, z_hi_inner], dtype=np.float64),
        np.array([0.0, z_hi_inner], dtype=np.float64),
    ]
    # Edge order: [bottom (FINITE), right (PERIODIC), top (FINITE), left (PERIODIC)]
    btypes = [
        BoundaryType.FINITE,
        BoundaryType.PERIODIC,
        BoundaryType.FINITE,
        BoundaryType.PERIODIC,
    ]
    boundaries: List[LinearBoundary] = []
    for i in range(4):
        b = LinearBoundary([pts[i], pts[(i + 1) % 4]], [i, (i + 1) % 4], btypes[i])
        b.index = i
        boundaries.append(b)
    # Pair periodic left/right edges
    boundaries[1].pair = boundaries[3]
    boundaries[3].pair = boundaries[1]
    return boundaries


def _circ_dist(a: float, b: float, period: float) -> float:
    d = abs((a - b) % period)
    return min(d, period - d)


def _optimize_eta_phase_shift(
    etas: np.ndarray,
    radius: float,
    p_eta: float,
    *,
    n_candidates: int = 180,
) -> float:
    """Find a rigid periodic shift in ``eta`` maximizing clearance from tangent box-edge/corner hits.

    Because all four unit-cell corners project to ``eta == 0 (mod P_eta)``, a fiber
    grazes a corner (or parallel X/Y box face for 0/90 deg) when its center sits
    at ``eta == +-radius (mod P_eta)``. Shifting all fibers uniformly by ``delta``
    preserves inter-fiber distances, volume fraction, and periodicity exactly while
    eliminating near-tangent OCC slivers.
    """
    if len(etas) == 0 or p_eta <= 0.0:
        return 0.0
    t1 = radius % p_eta
    t2 = (-radius) % p_eta
    best_shift = 0.0
    best_min_dist = -1.0
    for k in range(n_candidates):
        delta = (k / float(n_candidates)) * p_eta
        min_d = math.inf
        for eta_val in etas:
            shifted = (float(eta_val) + delta) % p_eta
            d = min(_circ_dist(shifted, t1, p_eta), _circ_dist(shifted, t2, p_eta))
            if d < min_d:
                min_d = d
        if min_d > best_min_dist:
            best_min_dist = min_d
            best_shift = delta
    return best_shift


def _pack_ply_2d_fibers(
    *,
    num_fibers: int,
    radius: float,
    p_eta: float,
    z_lo: float,
    z_hi: float,
    margin_z: float,
    min_spacing_ratio: float,
    rng: np.random.Generator,
    max_attempts: int = 6,
) -> List[Tuple[float, float]]:
    """Pack ``num_fibers`` circular fibers in ``[0, P_eta] x [z_lo + margin_z, z_hi - margin_z]``.

    Uses :class:`FiberPlacementSolver` with ``PERIODIC`` along ``eta`` and
    ``FINITE`` along ``z``, followed by a rigid periodic phase shift along ``eta``
    and strict clearance verification.
    """
    h = z_hi - z_lo
    z_center_lo = z_lo + radius + margin_z
    z_center_hi = z_hi - radius - margin_z
    if z_center_hi <= z_center_lo:
        raise ValueError(
            f"Ply thickness {h:.6g} is too small for fiber_radius={radius:.6g} "
            f"and z-margin={margin_z:.6g} (requires 2 * (fiber_radius + margin_z) < thickness)."
        )

    min_center_dist = 2.0 * radius * (1.0 + min_spacing_ratio)
    if p_eta <= min_center_dist:
        raise ValueError(
            f"Transverse period P_eta={p_eta:.6g} is too small for fiber diameter "
            f"{2.0 * radius:.6g} with min_spacing_ratio={min_spacing_ratio:.4g}."
        )

    # Fiber.adjust_for_bounds enforces signed_dist >= 1.05 * radius from FINITE walls.
    # Inset bottom/top walls by max(0, margin_z - 0.05 * radius) so solved fiber centers
    # strictly satisfy z in [z_lo + radius + margin_z, z_hi - radius - margin_z].
    wall_inset = max(0.0, margin_z - 0.05 * radius)
    boundaries = _create_ply_2d_boundaries(p_eta, z_lo + wall_inset, z_hi - wall_inset)
    solver = FiberPlacementSolver()

    last_err = ""
    for attempt in range(max_attempts):
        fibers_2d: List[PeriodicPrimaryFiber] = []
        # Stratified initial seeding along eta reduces solver iterations substantially
        eta_bins = np.linspace(0.0, p_eta, num_fibers + 1, dtype=np.float64)
        for i in range(num_fibers):
            if attempt == 0:
                eta0 = float(rng.uniform(eta_bins[i], eta_bins[i + 1]))
            else:
                eta0 = float(rng.uniform(0.0, p_eta))
            z0 = float(rng.uniform(z_center_lo, z_center_hi))
            f = PeriodicPrimaryFiber(
                center=np.array([eta0, z0], dtype=np.float64),
                radius=radius,
                index=i,
                boundaries=boundaries,
            )
            f.adjust_for_bounds(boundaries)
            fibers_2d.append(f)

        if num_fibers >= 2:
            solver.solve_fiber_locations(
                fibers_2d,
                boundaries,
                min_spacing_ratio=min_spacing_ratio,
                iterations_max=6000,
            )

        # Wrap eta into [0, P_eta) and clamp z strictly inside [z_center_lo, z_center_hi]
        coords = np.empty((num_fibers, 2), dtype=np.float64)
        for i, f in enumerate(fibers_2d):
            eta_val = float(f.center[0]) % p_eta
            z_val = float(np.clip(f.center[1], z_center_lo, z_center_hi))
            coords[i, 0] = eta_val
            coords[i, 1] = z_val

        # Verify pairwise periodic clearance (with tiny numerical slack)
        ok = True
        min_req = 2.0 * radius * (1.0 + 0.5 * min_spacing_ratio)
        for i in range(num_fibers):
            for j in range(i + 1, num_fibers):
                d_eta = _circ_dist(coords[i, 0], coords[j, 0], p_eta)
                d_z = abs(coords[i, 1] - coords[j, 1])
                dist = math.hypot(d_eta, d_z)
                if dist < min_req - 1e-9:
                    ok = False
                    last_err = (
                        f"Fibers {i} and {j} remain too close (dist={dist:.6g} < {min_req:.6g})."
                    )
                    break
            if not ok:
                break

        if ok:
            phase_shift = _optimize_eta_phase_shift(coords[:, 0], radius, p_eta)
            result: List[Tuple[float, float]] = []
            for i in range(num_fibers):
                result.append((float((coords[i, 0] + phase_shift) % p_eta), float(coords[i, 1])))
            return result

    raise RuntimeError(
        f"Failed to pack {num_fibers} fibers (r={radius:.6g}) inside ply rectangle "
        f"[0, {p_eta:.6g}] x [{z_lo:.6g}, {z_hi:.6g}] with margin_z={margin_z:.6g}: {last_err}"
    )


class LaminateRVE3D:
    """Periodic stacked laminated composite 3D representative volume element.

    Supports stacked unidirectional plies along the Z-axis (e.g. ``[0/90]``,
    ``[+45/-45]``, ``[0/+45/-45/90]``) with thin resin-rich inter-ply layers,
    exact in-plane (X/Y) periodicity, optional full 3D (X/Y/Z) periodicity, and
    optional interlaminar voids or zero-thickness delamination patches.
    """

    def __init__(self) -> None:
        self.domain: Optional[BoxDomain3D] = None
        self.plies: List[PlySpec] = []
        self.fibers: List[LaminateFiber3D] = []
        self.ply_z_bounds: List[Tuple[float, float]] = []
        self.interply_z_bounds: List[Tuple[float, float]] = []
        self.delamination_z_planes: List[float] = []
        self.interlaminar_voids: List[InterlaminarVoidSpec] = []
        self.periodic_z: bool = False
        self.interply_thickness: float = 0.0
        self.in_plane_dims: Tuple[float, float] = (0.0, 0.0)
        self.ply_transverse_periods: List[float] = []
        self.ply_lattice_pq: List[Tuple[int, int]] = []
        self.ply_fiber_vf_realized: List[float] = []
        self.overall_fiber_vf: float = 0.0
        self.min_z_margin_ratio: float = 0.15

    @classmethod
    def initialize_laminate(
        cls,
        layup: Union[Sequence[float], Sequence[PlySpec]],
        *,
        ply_thickness: float = 5.0,
        in_plane_dims: Optional[Tuple[float, float]] = None,
        fiber_vf: float = 0.45,
        fiber_radius: float = 0.8,
        interply_thickness: float = 0.4,
        periodic_z: bool = False,
        interlaminar_voids: Optional[Sequence[InterlaminarVoidSpec]] = None,
        min_spacing_ratio: float = 0.08,
        seed: Optional[int] = None,
    ) -> "LaminateRVE3D":
        """Construct and pack a commensurate periodic laminated composite 3D unit cell.

        Parameters
        ----------
        layup : Sequence[float] or Sequence[PlySpec]
            Ordered bottom-to-top ply orientation angles in degrees (e.g. ``[0, 90]``,
            ``[45, -45]``) or explicit :class:`PlySpec` objects.
        ply_thickness : float, optional
            Default thickness per ply when ``layup`` is a sequence of angles. Default ``5.0``.
        in_plane_dims : Optional[Tuple[float, float]], optional
            Explicit ``(Lx, Ly)`` in-plane unit-cell dimensions. Must be commensurate
            with all ply angles in ``layup``. If ``None``, compact commensurate
            dimensions are computed automatically.
        fiber_vf : float, optional
            Default intra-ply fiber volume fraction when ``layup`` is angles. Default ``0.45``.
        fiber_radius : float, optional
            Default circular fiber radius when ``layup`` is angles. Default ``0.8``.
        interply_thickness : float, optional
            Thickness of each resin-rich inter-ply layer (``>= 0``). Default ``0.4``.
        periodic_z : bool, optional
            If ``False`` (default), boundaries are ``(PERIODIC, PERIODIC, FINITE)``
            with ``N - 1`` internal inter-ply layers. If ``True``, boundaries are
            ``(PERIODIC, PERIODIC, PERIODIC)`` with half inter-ply layers at ``z = 0``
            and ``z = H`` plus ``N - 1`` internal inter-ply layers.
        interlaminar_voids : Optional[Sequence[InterlaminarVoidSpec]], optional
            Optional list of zero-thickness delaminations and/or finite-thickness
            interlaminar voids.
        min_spacing_ratio : float, optional
            Minimum fiber surface-to-surface spacing ratio relative to fiber diameter.
            Default ``0.08``.
        seed : Optional[int], optional
            Optional random seed for reproducible fiber packing.

        Returns
        -------
        LaminateRVE3D
        """
        if isinstance(layup, (str, bytes)) or len(layup) == 0:
            raise ValueError("layup must be a non-empty sequence of ply angles or PlySpec instances.")

        plies: List[PlySpec] = []
        for idx, item in enumerate(layup):
            if isinstance(item, PlySpec):
                plies.append(item)
            elif isinstance(item, (int, float, np.integer, np.floating)) and not isinstance(
                item, bool
            ):
                plies.append(
                    PlySpec(
                        angle_deg=float(item),
                        thickness=float(ply_thickness),
                        fiber_vf=float(fiber_vf),
                        fiber_radius=float(fiber_radius),
                        name=f"Ply_{idx}",
                    )
                )
            else:
                raise ValueError(
                    f"layup[{idx}] must be a numeric angle or PlySpec, got {type(item).__name__}."
                )

        if isinstance(interply_thickness, bool) or not math.isfinite(float(interply_thickness)):
            raise ValueError(f"interply_thickness must be finite, got {interply_thickness!r}.")
        t_ip = float(interply_thickness)
        if t_ip < 0.0:
            raise ValueError(f"interply_thickness must be >= 0, got {t_ip}.")

        if isinstance(min_spacing_ratio, bool) or not math.isfinite(float(min_spacing_ratio)):
            raise ValueError(f"min_spacing_ratio must be finite, got {min_spacing_ratio!r}.")
        msr = float(min_spacing_ratio)
        if msr < 0.0:
            raise ValueError(f"min_spacing_ratio must be >= 0, got {msr}.")

        per_z = bool(periodic_z)
        n_plies = len(plies)

        # Validate z-band clearance for every ply: 2 * (r_f + m_z) < h_k with m_z >= 0.15 * r_f
        margin_z_ratio = 0.15
        for idx, ply in enumerate(plies):
            m_z = margin_z_ratio * ply.fiber_radius
            if 2.0 * (ply.fiber_radius + m_z) >= ply.thickness:
                raise ValueError(
                    f"Ply {idx} thickness ({ply.thickness:.6g}) must strictly exceed "
                    f"2 * (fiber_radius + margin_z) = {2.0 * (ply.fiber_radius + m_z):.6g} "
                    f"(fiber_radius={ply.fiber_radius:.6g}, margin_z={m_z:.6g})."
                )

        # Resolve and validate commensurate (Lx, Ly)
        if in_plane_dims is not None:
            if isinstance(in_plane_dims, (str, bytes)) or len(in_plane_dims) != 2:
                raise ValueError("in_plane_dims must be a 2-tuple (Lx, Ly).")
            lx = float(in_plane_dims[0])
            ly = float(in_plane_dims[1])
            if not (math.isfinite(lx) and math.isfinite(ly) and lx > 0.0 and ly > 0.0):
                raise ValueError(
                    f"in_plane_dims must contain strictly positive finite values, got {in_plane_dims!r}."
                )
        else:
            lx, ly = _compute_auto_in_plane_dims(plies, min_spacing_ratio=msr)

        ply_pq: List[Tuple[int, int]] = []
        ply_p_eta: List[float] = []
        ply_repeat_len: List[float] = []
        for ply in plies:
            p, q, p_eta, d_len = _resolve_commensurate_pq(ply.angle_deg, lx, ly)
            ply_pq.append((p, q))
            ply_p_eta.append(p_eta)
            ply_repeat_len.append(d_len)

        # Validate interlaminar voids (including wrap-interface semantics)
        void_specs: List[InterlaminarVoidSpec] = []
        if interlaminar_voids is not None:
            for v_idx, vspec in enumerate(interlaminar_voids):
                if not isinstance(vspec, InterlaminarVoidSpec):
                    raise ValueError(
                        f"interlaminar_voids[{v_idx}] must be an InterlaminarVoidSpec, "
                        f"got {type(vspec).__name__}."
                    )
                if n_plies < 2 and not (per_z and vspec.mode == "finite_thickness_void"):
                    raise ValueError(
                        "Interlaminar voids require at least 2 plies (or periodic_z=True "
                        "for a finite-thickness wrap void)."
                    )
                if vspec.mode == "zero_thickness_delamination":
                    if vspec.interface_index > n_plies - 2:
                        raise ValueError(
                            f"zero_thickness_delamination requires an interior interface index "
                            f"in 0..{n_plies - 2}, got interface_index={vspec.interface_index}. "
                            "Exterior periodic-Z wrap faces (z=0/H) have no opposing bulk volume "
                            "outside the domain to split."
                        )
                else:
                    max_allowed = n_plies - 1 if per_z else n_plies - 2
                    if vspec.interface_index > max_allowed:
                        raise ValueError(
                            f"finite_thickness_void interface_index={vspec.interface_index} "
                            f"out of valid range 0..{max_allowed} "
                            f"(num_plies={n_plies}, periodic_z={per_z})."
                        )
                void_specs.append(vspec)

        # Compute exact Z-stacking geometry
        ply_z_bounds: List[Tuple[float, float]] = []
        interply_z_bounds: List[Tuple[float, float]] = []
        delamination_z_planes: List[float] = []

        z_cursor = 0.0
        if per_z and t_ip > 0.0:
            interply_z_bounds.append((0.0, 0.5 * t_ip))
            z_cursor = 0.5 * t_ip

        for k, ply in enumerate(plies):
            z_lo = z_cursor
            z_hi = z_lo + ply.thickness
            ply_z_bounds.append((z_lo, z_hi))
            z_cursor = z_hi
            if k < n_plies - 1:
                if t_ip > 0.0:
                    ip_lo = z_cursor
                    ip_hi = ip_lo + t_ip
                    interply_z_bounds.append((ip_lo, ip_hi))
                    delamination_z_planes.append(0.5 * (ip_lo + ip_hi))
                    z_cursor = ip_hi
                else:
                    delamination_z_planes.append(z_cursor)

        if per_z and t_ip > 0.0:
            interply_z_bounds.append((z_cursor, z_cursor + 0.5 * t_ip))
            z_cursor += 0.5 * t_ip

        total_height = float(z_cursor)
        if per_z:
            # Wrap interface (interface_index == n_plies - 1) sits at z = 0 (equiv z = H)
            delamination_z_planes.append(0.0)

        btypes = (
            (BoundaryType.PERIODIC, BoundaryType.PERIODIC, BoundaryType.PERIODIC)
            if per_z
            else (BoundaryType.PERIODIC, BoundaryType.PERIODIC, BoundaryType.FINITE)
        )
        domain = BoxDomain3D(
            dims=(lx, ly, total_height),
            boundary_type=btypes,
            origin=(0.0, 0.0, 0.0),
        )

        # Pack fibers ply-by-ply in 2D [0, P_eta] x [z_lo + m_z, z_hi - m_z]
        rng = np.random.default_rng(seed)
        fibers: List[LaminateFiber3D] = []
        ply_vf_realized: List[float] = []
        global_idx = 0

        for k, ply in enumerate(plies):
            p, q = ply_pq[k]
            p_eta = ply_p_eta[k]
            d_len = ply_repeat_len[k]
            z_lo, z_hi = ply_z_bounds[k]
            m_z = margin_z_ratio * ply.fiber_radius

            if ply.num_fibers is not None:
                n_fib = ply.num_fibers
            else:
                target_n = (ply.fiber_vf * p_eta * ply.thickness) / (
                    math.pi * ply.fiber_radius * ply.fiber_radius
                )
                n_fib = max(1, int(round(target_n)))

            # Check packing feasibility against effective packable area (excluding z-margins)
            usable_h = ply.thickness - 2.0 * m_z
            max_approx_vf = 0.78
            if (n_fib * math.pi * ply.fiber_radius * ply.fiber_radius) > (
                max_approx_vf * p_eta * usable_h
            ):
                raise ValueError(
                    f"Ply {k} target fiber count ({n_fib}, r={ply.fiber_radius:.6g}) exceeds "
                    f"feasible 2D packing density in [0, {p_eta:.6g}] x [{z_lo + m_z:.6g}, {z_hi - m_z:.6g}]."
                )

            packed_2d = _pack_ply_2d_fibers(
                num_fibers=n_fib,
                radius=ply.fiber_radius,
                p_eta=p_eta,
                z_lo=z_lo,
                z_hi=z_hi,
                margin_z=m_z,
                min_spacing_ratio=msr,
                rng=rng,
            )

            d_vec = ply.direction_3d
            n_vec = np.array(
                [float(ply.transverse_xy[0]), float(ply.transverse_xy[1]), 0.0],
                dtype=np.float64,
            )

            for eta_val, z_val in packed_2d:
                fibers.append(
                    LaminateFiber3D(
                        index=global_idx,
                        ply_index=k,
                        angle_deg=ply.angle_deg,
                        radius=ply.fiber_radius,
                        eta=eta_val,
                        z=z_val,
                        direction=d_vec.copy(),
                        transverse=n_vec.copy(),
                        p=p,
                        q=q,
                        transverse_period=p_eta,
                        length=d_len,
                    )
                )
                global_idx += 1

            realized_vf = (n_fib * math.pi * ply.fiber_radius * ply.fiber_radius) / (
                p_eta * ply.thickness
            )
            ply_vf_realized.append(float(realized_vf))

        total_fiber_vol = sum(f.volume for f in fibers)
        overall_vf = total_fiber_vol / float(domain.volume) if domain.volume > 0.0 else 0.0

        rve = cls()
        rve.domain = domain
        rve.plies = plies
        rve.fibers = fibers
        rve.ply_z_bounds = ply_z_bounds
        rve.interply_z_bounds = interply_z_bounds
        rve.delamination_z_planes = delamination_z_planes
        rve.interlaminar_voids = void_specs
        rve.periodic_z = per_z
        rve.interply_thickness = t_ip
        rve.in_plane_dims = (lx, ly)
        rve.ply_transverse_periods = ply_p_eta
        rve.ply_lattice_pq = ply_pq
        rve.ply_fiber_vf_realized = ply_vf_realized
        rve.overall_fiber_vf = float(overall_vf)
        rve.min_z_margin_ratio = margin_z_ratio
        return rve

    def verify_packing(self, tol: float = 1e-9) -> LaminatePackingReport:
        """Independently verify non-overlap, ply z-containment, and XY periodicity."""
        if self.domain is None:
            raise RuntimeError("LaminateRVE3D has not been initialized.")

        lx, ly = self.in_plane_dims
        max_overlap = 0.0
        min_clearance = math.inf
        min_z_margin = math.inf
        max_per_err = 0.0

        for k, ply in enumerate(self.plies):
            z_lo, z_hi = self.ply_z_bounds[k]
            p_eta = self.ply_transverse_periods[k]
            ply_fibs = [f for f in self.fibers if f.ply_index == k]

            # Check XY lattice shift maps eta -> eta (mod P_eta)
            n_xy = ply.transverse_xy
            d_eta_x = abs(((-lx * math.sin(ply.angle_rad)) % p_eta))
            d_eta_x = min(d_eta_x, p_eta - d_eta_x)
            d_eta_y = abs(((ly * math.cos(ply.angle_rad)) % p_eta))
            d_eta_y = min(d_eta_y, p_eta - d_eta_y)
            max_per_err = max(max_per_err, d_eta_x, d_eta_y)

            for f in ply_fibs:
                m_lo = (f.z - f.radius) - z_lo
                m_hi = z_hi - (f.z + f.radius)
                min_z_margin = min(min_z_margin, m_lo, m_hi)

                # Self-periodic image clearance along eta
                self_clr = p_eta - 2.0 * f.radius
                min_clearance = min(min_clearance, self_clr)
                if self_clr < 0.0:
                    max_overlap = max(max_overlap, -self_clr)

            for i in range(len(ply_fibs)):
                fi = ply_fibs[i]
                for j in range(i + 1, len(ply_fibs)):
                    fj = ply_fibs[j]
                    d_eta = _circ_dist(fi.eta, fj.eta, p_eta)
                    d_z = abs(fi.z - fj.z)
                    clr = math.hypot(d_eta, d_z) - (fi.radius + fj.radius)
                    min_clearance = min(min_clearance, clr)
                    if clr < 0.0:
                        max_overlap = max(max_overlap, -clr)

        if not self.fibers:
            min_clearance = 0.0
            min_z_margin = 0.0

        extent = float(np.linalg.norm(self.domain.dims))
        passed = bool(
            max_overlap <= tol
            and min_z_margin >= -tol
            and max_per_err <= max(1e-5 * extent, 1e-10)
        )
        return LaminatePackingReport(
            passed=passed,
            num_plies=len(self.plies),
            num_fibers=len(self.fibers),
            max_intra_ply_overlap=float(max_overlap),
            min_intra_ply_clearance=float(min_clearance),
            min_ply_z_margin=float(min_z_margin),
            max_periodicity_error=float(max_per_err),
        )

    def create_mesh(
        self,
        mesh_name: str = "LaminateRVE3D",
        *,
        mesh_size_factor: Optional[float] = None,
        cohesive_delamination: bool = False,
        check_periodicity: bool = True,
        surface_groups: bool = False,
        composite_surface_groups: bool = False,
        anchor_node_groups: bool = False,
        void_surface_group: bool = False,
        per_ply_groups: bool = False,
        verbose: bool = False,
    ):
        """Convenience wrapper invoking :class:`LaminateMesher3D` on this laminate."""
        from fiber_matrix.meshing.laminate_mesher_3d import LaminateMesher3D

        mesher = LaminateMesher3D(mesh_name=mesh_name)
        return mesher.create_mesh(
            self,
            mesh_size_factor=mesh_size_factor,
            cohesive_delamination=cohesive_delamination,
            check_periodicity=check_periodicity,
            surface_groups=surface_groups,
            composite_surface_groups=composite_surface_groups,
            anchor_node_groups=anchor_node_groups,
            void_surface_group=void_surface_group,
            per_ply_groups=per_ply_groups,
            verbose=verbose,
        )
