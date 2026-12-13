"""Realized Advani-Tucker second- and fourth-order fiber orientation tensors.

Computes exact symmetric ``a2`` (:math:`a_{ij}`, :math:`\\mathrm{tr}(a_2) = 1`),
optional fully symmetric ``a4`` (:math:`a_{ijkl}` contracting :math:`a_{ijkk} = a_{ij}`),
principal eigenvalues/eigenvectors, and the Herman orientation factor for raw
3D unit vectors, curved 3D fibers (tangent-integral or chord mode), and 3D RVEs.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Any, List, Literal, Optional, Tuple, Union

import numpy as np


@dataclass(frozen=True)
class OrientationTensorResult:
    """Realized Advani-Tucker fiber orientation tensor statistics."""

    a2: np.ndarray
    a4: Optional[np.ndarray]
    eigenvalues: np.ndarray
    eigenvectors: np.ndarray
    herman_factor: float
    trace_a2: float


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _normalize_vec3(v: np.ndarray, label: str = "direction") -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64).ravel()
    if arr.shape != (3,) or not np.all(np.isfinite(arr)):
        raise ValueError(f"{label} must be a finite 3D vector, got shape {arr.shape}.")
    nrm = float(np.linalg.norm(arr))
    if nrm <= 1e-15:
        raise ValueError(f"{label} must have non-zero length.")
    return arr / nrm


def _fiber_cross_section_area(fiber: Any) -> float:
    if hasattr(fiber, "section") and hasattr(fiber.section, "area"):
        return float(fiber.section.area)
    if hasattr(fiber, "radius"):
        r = float(fiber.radius)
        return math.pi * r * r
    return 1.0


def _sample_fiber_tangents_and_weights(
    fiber: Any, mode: str
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Return ``(unit_tangents (M, 3), sub_weights (M,), default_fiber_weight)``.

    ``sub_weights`` sum to 1.0 (representing the normalized arc-length quadrature
    distribution along this fiber). ``default_fiber_weight`` is the physical
    fiber volume (or length/1.0 fallback) used when user ``weights`` is None.
    """
    has_curve_api = (
        hasattr(fiber, "get_centerline_points")
        and hasattr(fiber, "get_centerline_tangents")
        and hasattr(fiber, "length")
    )
    area = _fiber_cross_section_area(fiber)

    if has_curve_api:
        L = float(fiber.length)
        if not math.isfinite(L) or L <= 0.0:
            raise ValueError(f"Fiber length must be positive and finite, got {L!r}.")

        if mode == "chord":
            ends = np.asarray(
                fiber.get_centerline_points(np.array([0.0, L], dtype=np.float64)),
                dtype=np.float64,
            )
            chord = ends[1] - ends[0]
            chord_len = float(np.linalg.norm(chord))
            if chord_len <= 1e-15:
                raise ValueError("Fiber has degenerate zero-length end-to-end chord.")
            unit_c = (chord / chord_len)[np.newaxis, :]
            arc_l = float(fiber.arc_length()) if hasattr(fiber, "arc_length") else L
            return unit_c, np.array([1.0], dtype=np.float64), area * arc_l

        # mode == "tangent_integral": composite 2-point Gauss-Legendre quadrature over [0, L]
        n_el = int(getattr(getattr(fiber, "beam", None), "num_elements", 10))
        n_sub = max(4 * n_el, 64)
        edges = np.linspace(0.0, L, n_sub + 1, dtype=np.float64)
        h = L / float(n_sub)
        gl_offset = 0.5 * h / math.sqrt(3.0)
        mids = 0.5 * (edges[:-1] + edges[1:])
        s_nodes = np.empty(2 * n_sub, dtype=np.float64)
        s_nodes[0::2] = mids - gl_offset
        s_nodes[1::2] = mids + gl_offset
        gl_w = np.full(2 * n_sub, 0.5 * h, dtype=np.float64)

        tans = np.asarray(fiber.get_centerline_tangents(s_nodes), dtype=np.float64)
        norms = np.linalg.norm(tans, axis=1, keepdims=True)
        if np.any(norms <= 1e-15):
            raise ValueError("Fiber centerline tangent has zero norm.")
        tans = tans / norms

        # Compute exact speed ||dr/ds|| via central differences on centerline
        eps_s = min(1e-6 * L, 0.25 * (h - 2.0 * gl_offset))
        eps_s = max(eps_s, 1e-12 * L)
        s_lo = np.clip(s_nodes - eps_s, 0.0, L)
        s_hi = np.clip(s_nodes + eps_s, 0.0, L)
        ds = s_hi - s_lo
        pts_lo = np.asarray(fiber.get_centerline_points(s_lo), dtype=np.float64)
        pts_hi = np.asarray(fiber.get_centerline_points(s_hi), dtype=np.float64)
        speeds = np.linalg.norm(pts_hi - pts_lo, axis=1) / ds

        arc_weights = gl_w * speeds
        total_arc = float(np.sum(arc_weights))
        if total_arc <= 1e-30:
            raise ValueError("Fiber has zero integrated arc length.")
        return tans, arc_weights / total_arc, area * total_arc

    # Straight fiber object (e.g., LaminateFiber3D) with .direction or .angle_deg
    if hasattr(fiber, "direction"):
        d_vec = _normalize_vec3(fiber.direction, "fiber.direction")
    elif hasattr(fiber, "angle_deg"):
        ang = math.radians(float(fiber.angle_deg))
        d_vec = np.array([math.cos(ang), math.sin(ang), 0.0], dtype=np.float64)
    else:
        raise ValueError(f"Unsupported fiber object type: {type(fiber).__name__}.")

    if hasattr(fiber, "volume"):
        def_w = float(fiber.volume)
    elif hasattr(fiber, "length"):
        def_w = area * float(fiber.length)
    else:
        def_w = area
    return d_vec[np.newaxis, :], np.array([1.0], dtype=np.float64), def_w


def _extract_orientation_samples(
    source: Any,
    weights: Optional[Union[Sequence[float], np.ndarray]],
    mode: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract normalized ``(unit_vectors (Q, 3), sample_weights (Q,))``."""
    # Case 1: RVE objects via duck-typing
    fibers: Optional[List[Any]] = None
    if hasattr(source, "cylinders") and getattr(source, "cylinders") is not None:
        fibers = list(source.cylinders)
    elif hasattr(source, "fibers") and hasattr(source, "plies"):
        fibers = list(source.fibers)
    elif (
        isinstance(source, Sequence)
        and not isinstance(source, (str, bytes, np.ndarray))
        and len(source) > 0
        and (
            hasattr(source[0], "get_centerline_tangents")
            or hasattr(source[0], "direction")
            or hasattr(source[0], "angle_deg")
        )
    ):
        fibers = list(source)

    if fibers is not None:
        n_fib = len(fibers)
        if n_fib == 0:
            raise ValueError("Cannot compute orientation tensor from an empty fiber collection.")

        user_w: Optional[np.ndarray] = None
        if weights is not None:
            user_w = np.asarray(weights, dtype=np.float64).ravel()
            if user_w.shape != (n_fib,):
                raise ValueError(
                    f"weights length ({user_w.shape[0]}) must match number of fibers ({n_fib})."
                )
            if not np.all(np.isfinite(user_w)) or np.any(user_w < 0.0) or float(np.sum(user_w)) <= 0.0:
                raise ValueError("weights must be finite, non-negative, and have positive sum.")

        vec_chunks: List[np.ndarray] = []
        w_chunks: List[np.ndarray] = []
        for idx, fib in enumerate(fibers):
            tans, sub_w, def_w = _sample_fiber_tangents_and_weights(fib, mode)
            fw = float(user_w[idx]) if user_w is not None else float(def_w)
            vec_chunks.append(tans)
            w_chunks.append(sub_w * fw)

        all_vecs = np.vstack(vec_chunks)
        all_w = np.concatenate(w_chunks)
        w_sum = float(np.sum(all_w))
        if w_sum <= 0.0:
            raise ValueError("Total fiber weight must be strictly positive.")
        return all_vecs, all_w / w_sum

    # Case 2: Raw (N, 3) vector array
    arr = np.asarray(source, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(
            f"source must be an (N, 3) direction array or fiber/RVE collection, got shape {arr.shape}."
        )
    n = arr.shape[0]
    if n == 0:
        raise ValueError("source must contain at least one direction vector.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Direction vectors must contain only finite values.")

    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    if np.any(norms <= 1e-15):
        raise ValueError("Direction vectors must all have non-zero length.")
    unit_vecs = arr / norms

    if weights is None:
        w = np.full(n, 1.0 / float(n), dtype=np.float64)
    else:
        w_arr = np.asarray(weights, dtype=np.float64).ravel()
        if w_arr.shape != (n,):
            raise ValueError(
                f"weights length ({w_arr.shape[0]}) must match number of vectors ({n})."
            )
        if not np.all(np.isfinite(w_arr)) or np.any(w_arr < 0.0) or float(np.sum(w_arr)) <= 0.0:
            raise ValueError("weights must be finite, non-negative, and have positive sum.")
        w = w_arr / float(np.sum(w_arr))

    return unit_vecs, w


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def compute_orientation_tensor(
    source: Any,
    *,
    weights: Optional[Union[Sequence[float], np.ndarray]] = None,
    order: Literal[2, 4] = 2,
    mode: Literal["tangent_integral", "chord"] = "tangent_integral",
    reference_axis: Optional[Sequence[float]] = None,
) -> OrientationTensorResult:
    """Compute exact Advani-Tucker orientation tensors ``a2`` (and optional ``a4``).

    Parameters
    ----------
    source : array-like or RVE or Sequence of fibers
        Accepts ``(N, 3)`` direction vectors, ``Sequence[DeformableCylinder3D]``,
        ``DeformableCylinderRVE3D``, ``HybridRVE3D``, or ``LaminateRVE3D``.
    weights : Sequence[float] or np.ndarray, optional
        Optional non-negative per-vector / per-fiber weights. Defaults to uniform
        for raw vectors and volume-weighted for 3D fibers.
    order : {2, 4}, optional
        Tensor order to compute. Default ``2`` (``a4`` is ``None``). When ``4``,
        computes both ``a2`` and the fully symmetric 4th-order tensor ``a4``
        satisfying exact contraction :math:`a_{ijkk} = a_{ij}`.
    mode : {"tangent_integral", "chord"}, optional
        Centerline integration mode for curved 3D fibers. ``"tangent_integral"``
        integrates :math:`\\mathbf{t}(s)^{\\otimes m}\\,ds_{\\text{arc}}` along
        each fiber; ``"chord"`` uses the normalized end-to-end chord vector.
    reference_axis : Sequence[float], optional
        Optional 3D reference axis for the Herman orientation factor
        :math:`f_H = (3 \\langle \\cos^2 \\theta \\rangle - 1) / 2`. Defaults to
        the principal eigenvector (largest eigenvalue) of ``a2``.
    """
    if order not in (2, 4):
        raise ValueError(f"order must be 2 or 4, got {order!r}.")
    if mode not in ("tangent_integral", "chord"):
        raise ValueError(f"mode must be 'tangent_integral' or 'chord', got {mode!r}.")

    unit_vecs, w_norm = _extract_orientation_samples(source, weights, mode)

    # Second-order Advani-Tucker tensor a_ij = sum_q w_q p_qi p_qj
    a2 = np.einsum("q,qi,qj->ij", w_norm, unit_vecs, unit_vecs)
    a2 = 0.5 * (a2 + a2.T)
    trace_a2 = float(np.trace(a2))

    # Optional fourth-order fully symmetric tensor a_ijkl = sum_q w_q p_qi p_qj p_qk p_ql
    a4: Optional[np.ndarray] = None
    if order == 4:
        a4 = np.einsum(
            "q,qi,qj,qk,ql->ijkl",
            w_norm,
            unit_vecs,
            unit_vecs,
            unit_vecs,
            unit_vecs,
        )

    # Eigendecomposition in descending order with right-handed basis
    eigvals_asc, eigvecs_asc = np.linalg.eigh(a2)
    eigenvalues = np.clip(eigvals_asc[::-1].copy(), 0.0, 1.0)
    eigenvectors = eigvecs_asc[:, ::-1].copy()
    if float(np.linalg.det(eigenvectors)) < 0.0:
        eigenvectors[:, 2] *= -1.0

    # Herman orientation factor f_H = (3 <cos^2 theta> - 1) / 2
    if reference_axis is None:
        cos2_mean = float(eigenvalues[0])
    else:
        n_ref = _normalize_vec3(np.asarray(reference_axis, dtype=np.float64), "reference_axis")
        cos2_mean = float(n_ref @ a2 @ n_ref)
    herman_factor = 0.5 * (3.0 * cos2_mean - 1.0)

    return OrientationTensorResult(
        a2=a2,
        a4=a4,
        eigenvalues=eigenvalues,
        eigenvectors=eigenvectors,
        herman_factor=herman_factor,
        trace_a2=trace_a2,
    )
