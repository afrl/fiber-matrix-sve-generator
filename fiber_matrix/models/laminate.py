"""Data models for periodic stacked laminated composite unit cells and interlaminar voids.

Provides frozen, strictly validated specification dataclasses:

- :class:`PlySpec`: Single unidirectional ply orientation, thickness, fiber volume
  fraction, and fiber radius.
- :class:`InterlaminarVoidSpec`: Interlaminar delamination / cavity specification
  supporting both ``"zero_thickness_delamination"`` (unconnected-node planar crack
  patch) and ``"finite_thickness_void"`` (3D oblate ellipsoid, extruded rectangle,
  or closed-NURBS pancake cavity).
- :class:`LaminateFiber3D`: Periodic straight 3D fiber belonging to a laminate ply,
  carrying exact in-plane lattice repeat parameters ``(p, q, transverse_period)``
  and helper methods to tile centerline segments across a unit cell.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import List, Literal, Optional, Sequence, Tuple

import numpy as np

from fiber_matrix.models.boundary_3d import BoxDomain3D


VoidMode = Literal["zero_thickness_delamination", "finite_thickness_void"]
VoidShape = Literal["ellipse", "circle", "rectangle", "nurbs"]


def _validate_positive_finite(value: float, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive finite number, got bool.")
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be strictly positive and finite, got {value!r}.")
    return val


def _validate_finite(value: float, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number, got bool.")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    return val


def _validate_pair_finite(
    value: Sequence[float], name: str, *, strictly_positive: bool = False
) -> Tuple[float, float]:
    if isinstance(value, (str, bytes)):
        raise ValueError(f"{name} must be a 2-tuple of numbers, got {type(value).__name__}.")
    seq = tuple(value)
    if len(seq) != 2:
        raise ValueError(f"{name} must have length 2, got {len(seq)}.")
    if strictly_positive:
        return (
            _validate_positive_finite(seq[0], f"{name}[0]"),
            _validate_positive_finite(seq[1], f"{name}[1]"),
        )
    return (
        _validate_finite(seq[0], f"{name}[0]"),
        _validate_finite(seq[1], f"{name}[1]"),
    )


@dataclass(frozen=True)
class PlySpec:
    """Specification of a single unidirectional lamina ply in a laminate stack.

    Parameters
    ----------
    angle_deg : float
        In-plane fiber orientation angle in degrees measured CCW from ``+x``.
    thickness : float
        Ply thickness along the stacking axis ``z`` (strictly positive).
    fiber_vf : float, optional
        Target intra-ply fiber volume fraction in ``(0, 1)``. Default ``0.50``.
    fiber_radius : float, optional
        Circular fiber radius (strictly positive). Default ``1.0``.
    num_fibers : Optional[int], optional
        Explicit number of fibers per transverse period ``P_eta``. If ``None``,
        computed automatically from ``fiber_vf``, ``thickness``, and ``P_eta``.
    name : Optional[str], optional
        Optional human-readable ply label.
    """

    angle_deg: float
    thickness: float
    fiber_vf: float = 0.50
    fiber_radius: float = 1.0
    num_fibers: Optional[int] = None
    name: Optional[str] = None

    def __post_init__(self) -> None:
        ang = _validate_finite(self.angle_deg, "angle_deg")
        thick = _validate_positive_finite(self.thickness, "thickness")
        vf = _validate_finite(self.fiber_vf, "fiber_vf")
        if not (0.0 < vf < 1.0):
            raise ValueError(f"fiber_vf must lie strictly in (0, 1), got {self.fiber_vf!r}.")
        rad = _validate_positive_finite(self.fiber_radius, "fiber_radius")

        nf: Optional[int] = None
        if self.num_fibers is not None:
            if isinstance(self.num_fibers, bool) or not isinstance(
                self.num_fibers, (int, np.integer)
            ):
                raise ValueError(
                    f"num_fibers must be a positive integer or None, got {self.num_fibers!r}."
                )
            nf = int(self.num_fibers)
            if nf < 1:
                raise ValueError(f"num_fibers must be >= 1, got {nf}.")

        clean_name: Optional[str] = None
        if self.name is not None:
            if not isinstance(self.name, str) or not self.name.strip():
                raise ValueError("name must be a non-empty string or None.")
            clean_name = self.name.strip()

        object.__setattr__(self, "angle_deg", ang)
        object.__setattr__(self, "thickness", thick)
        object.__setattr__(self, "fiber_vf", vf)
        object.__setattr__(self, "fiber_radius", rad)
        object.__setattr__(self, "num_fibers", nf)
        object.__setattr__(self, "name", clean_name)

    @property
    def angle_rad(self) -> float:
        """Ply orientation angle in radians."""
        return math.radians(self.angle_deg)

    @property
    def direction_xy(self) -> np.ndarray:
        """Unit in-plane fiber direction ``(cos(theta), sin(theta))``."""
        rad = self.angle_rad
        return np.array([math.cos(rad), math.sin(rad)], dtype=np.float64)

    @property
    def direction_3d(self) -> np.ndarray:
        """Unit 3D fiber direction ``(cos(theta), sin(theta), 0)``."""
        rad = self.angle_rad
        return np.array([math.cos(rad), math.sin(rad), 0.0], dtype=np.float64)

    @property
    def transverse_xy(self) -> np.ndarray:
        """Unit in-plane transverse vector ``(-sin(theta), cos(theta))``."""
        rad = self.angle_rad
        return np.array([-math.sin(rad), math.cos(rad)], dtype=np.float64)


@dataclass(frozen=True)
class InterlaminarVoidSpec:
    """Specification of an interlaminar void or zero-thickness delamination patch.

    Parameters
    ----------
    interface_index : int
        0-based inter-ply interface index between ply ``k`` and ply ``k + 1``.
        When ``periodic_z=True`` and ``mode == "finite_thickness_void"``,
        ``interface_index == len(plies) - 1`` addresses the periodic wrap
        interface at ``z = 0 / H``. For ``mode == "zero_thickness_delamination"``,
        an interior interface ``0 <= interface_index <= len(plies) - 2`` is required.
    mode : {"zero_thickness_delamination", "finite_thickness_void"}
        Whether to represent the defect as a zero-thickness unconnected-node
        delamination patch or as a 3D subtracted cavity of finite ``thickness``.
    shape : {"ellipse", "circle", "rectangle", "nurbs"}, optional
        Planform / 3D void morphology. Default ``"ellipse"``.
    center_xy : Tuple[float, float]
        In-plane ``(cx, cy)`` center of the void or delamination patch.
    size_xy : Tuple[float, float]
        Full in-plane ``(width_x, height_y)`` (major/minor diameters for ellipse/circle
        or side lengths for rectangle).
    thickness : Optional[float], optional
        Full through-thickness height along ``z`` (strictly positive, required
        when ``mode == "finite_thickness_void"``; must be ``None`` or ``0.0``
        when ``mode == "zero_thickness_delamination"``).
    angle_deg : float, optional
        In-plane CCW rotation angle in degrees. Default ``0.0``.
    seed : Optional[int], optional
        Optional RNG seed used when ``shape == "nurbs"``.
    """

    interface_index: int
    mode: VoidMode
    shape: VoidShape = "ellipse"
    center_xy: Tuple[float, float] = (0.0, 0.0)
    size_xy: Tuple[float, float] = (1.0, 1.0)
    thickness: Optional[float] = None
    angle_deg: float = 0.0
    seed: Optional[int] = None

    def __post_init__(self) -> None:
        if isinstance(self.interface_index, bool) or not isinstance(
            self.interface_index, (int, np.integer)
        ):
            raise ValueError(
                f"interface_index must be a non-negative integer, got {self.interface_index!r}."
            )
        idx = int(self.interface_index)
        if idx < 0:
            raise ValueError(f"interface_index must be >= 0, got {idx}.")

        if self.mode not in ("zero_thickness_delamination", "finite_thickness_void"):
            raise ValueError(
                "mode must be 'zero_thickness_delamination' or 'finite_thickness_void', "
                f"got {self.mode!r}."
            )
        if self.shape not in ("ellipse", "circle", "rectangle", "nurbs"):
            raise ValueError(
                "shape must be one of ('ellipse', 'circle', 'rectangle', 'nurbs'), "
                f"got {self.shape!r}."
            )

        cxy = _validate_pair_finite(self.center_xy, "center_xy", strictly_positive=False)
        sxy = _validate_pair_finite(self.size_xy, "size_xy", strictly_positive=True)
        if self.shape == "circle" and abs(sxy[0] - sxy[1]) > 1e-9 * max(sxy[0], sxy[1]):
            raise ValueError(
                f"For shape='circle', size_xy[0] and size_xy[1] must be equal, got {sxy}."
            )

        ang = _validate_finite(self.angle_deg, "angle_deg")

        thick: Optional[float]
        if self.mode == "finite_thickness_void":
            if self.thickness is None:
                raise ValueError(
                    "thickness must be strictly positive when mode == 'finite_thickness_void'."
                )
            thick = _validate_positive_finite(self.thickness, "thickness")
        else:
            if self.thickness is not None:
                tval = _validate_finite(self.thickness, "thickness")
                if tval != 0.0:
                    raise ValueError(
                        "thickness must be None or 0.0 when mode == 'zero_thickness_delamination', "
                        f"got {self.thickness!r}."
                    )
            thick = None

        clean_seed: Optional[int] = None
        if self.seed is not None:
            if isinstance(self.seed, bool) or not isinstance(self.seed, (int, np.integer)):
                raise ValueError(f"seed must be an integer or None, got {self.seed!r}.")
            clean_seed = int(self.seed)

        object.__setattr__(self, "interface_index", idx)
        object.__setattr__(self, "center_xy", cxy)
        object.__setattr__(self, "size_xy", sxy)
        object.__setattr__(self, "thickness", thick)
        object.__setattr__(self, "angle_deg", ang)
        object.__setattr__(self, "seed", clean_seed)

    @property
    def semi_axes_xy(self) -> Tuple[float, float]:
        """In-plane half-widths / semi-axes ``(rx, ry)``."""
        return (0.5 * self.size_xy[0], 0.5 * self.size_xy[1])

    def analytical_area(self) -> float:
        """Exact analytical XY planform area of the void or delamination patch."""
        rx, ry = self.semi_axes_xy
        if self.shape == "rectangle":
            return float(self.size_xy[0] * self.size_xy[1])
        return float(math.pi * rx * ry)

    def analytical_volume(self) -> float:
        """Exact analytical 3D volume (``0.0`` for zero-thickness delamination)."""
        if self.mode == "zero_thickness_delamination" or self.thickness is None:
            return 0.0
        rx, ry = self.semi_axes_xy
        rz = 0.5 * self.thickness
        if self.shape == "rectangle":
            return float(self.size_xy[0] * self.size_xy[1] * self.thickness)
        # Oblate ellipsoid ("ellipse", "circle") and volume-calibrated NURBS pancake
        return float((4.0 / 3.0) * math.pi * rx * ry * rz)

    def contains_xy(
        self,
        points_xy: np.ndarray,
        *,
        lx: float,
        ly: float,
        periodic_xy: bool = True,
        tol: float = 1e-9,
    ) -> np.ndarray:
        """Return boolean mask of 2D points ``(M, 2)`` lying inside this patch.

        Parameters
        ----------
        points_xy : np.ndarray
            2D coordinates of shape ``(2,)`` or ``(M, 2)``.
        lx, ly : float
            In-plane periodic cell dimensions.
        periodic_xy : bool, optional
            When ``True``, checks all periodic image shifts in ``{-1, 0, +1}^2``.
        tol : float, optional
            Dimensionless relative boundary tolerance (positive expands, negative
            shrinks the patch uniformly across all shapes and physical length scales).
        """
        pts = np.asarray(points_xy, dtype=np.float64)
        single = pts.ndim == 1
        if single:
            pts = pts.reshape(1, 2)
        if pts.ndim != 2 or pts.shape[1] != 2:
            raise ValueError(f"points_xy must have shape (2,) or (M, 2), got {pts.shape}.")

        scale_bound = 1.0 + float(tol)
        if scale_bound < 0.0:
            empty = np.zeros(pts.shape[0], dtype=bool)
            return empty[0] if single else empty

        cx = float(self.center_xy[0]) % lx if periodic_xy else float(self.center_xy[0])
        cy = float(self.center_xy[1]) % ly if periodic_xy else float(self.center_xy[1])
        rx, ry = self.semi_axes_xy
        rad = math.radians(self.angle_deg)
        ca, sa = math.cos(rad), math.sin(rad)

        shifts = (
            ((ix * lx, iy * ly) for ix in (-1, 0, 1) for iy in (-1, 0, 1))
            if periodic_xy
            else ((0.0, 0.0),)
        )

        inside = np.zeros(pts.shape[0], dtype=bool)
        for sx, sy in shifts:
            dx = pts[:, 0] - (cx + sx)
            dy = pts[:, 1] - (cy + sy)
            u = ca * dx + sa * dy
            v = -sa * dx + ca * dy
            if self.shape == "rectangle":
                hit = (np.abs(u) <= rx * scale_bound) & (np.abs(v) <= ry * scale_bound)
            else:
                # ellipse / circle / nurbs planform
                hit = (u / rx) ** 2 + (v / ry) ** 2 <= scale_bound
            inside |= hit

        return inside[0] if single else inside


@dataclass(frozen=True)
class LaminateFiber3D:
    """Straight continuous fiber inside a laminate ply with exact XY periodicity.

    Attributes
    ----------
    index : int
        Global 0-based fiber index across the laminate.
    ply_index : int
        0-based ply index containing this fiber.
    angle_deg : float
        Ply fiber orientation in degrees from ``+x``.
    radius : float
        Circular fiber radius.
    eta : float
        Transverse coordinate in ``[0, transverse_period)`` along ``transverse``.
    z : float
        Through-thickness centerline coordinate strictly inside the ply z-band.
    direction : np.ndarray
        Unit 3D fiber tangent vector ``(cos(theta), sin(theta), 0)``.
    transverse : np.ndarray
        Unit 3D in-plane transverse vector ``(-sin(theta), cos(theta), 0)``.
    p : int
        Commensurate lattice integer along ``x`` (coprime with ``q``).
    q : int
        Commensurate lattice integer along ``y`` (coprime with ``p``).
    transverse_period : float
        Exact transverse repeat period ``P_eta = Lx * Ly / sqrt((p*Lx)^2 + (q*Ly)^2)``.
    length : float
        Exact total fiber centerline length per unit cell ``D = sqrt((p*Lx)^2 + (q*Ly)^2)``.
    """

    index: int
    ply_index: int
    angle_deg: float
    radius: float
    eta: float
    z: float
    direction: np.ndarray
    transverse: np.ndarray
    p: int
    q: int
    transverse_period: float
    length: float

    @property
    def reference_point(self) -> np.ndarray:
        """A 3D point on the primary centerline: ``eta * transverse + z * e_z``."""
        return np.array(
            [
                float(self.eta * self.transverse[0]),
                float(self.eta * self.transverse[1]),
                float(self.z),
            ],
            dtype=np.float64,
        )

    @property
    def volume(self) -> float:
        """Exact fiber volume inside one periodic unit cell ``pi * r^2 * length``."""
        return float(math.pi * self.radius * self.radius * self.length)

    def tiled_segments(
        self, domain: BoxDomain3D, *, axial_pad: Optional[float] = None
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Return all periodic XY lattice-shifted centerline segments covering ``domain``.

        Every returned segment ``(p_start, p_end)`` extends past the domain box by
        ``axial_pad`` at both ends so clipping the resulting OCC cylinder against
        ``domain`` produces exact, cap-free periodic cross-sections on X and Y faces.
        """
        ox, oy = float(domain.origin[0]), float(domain.origin[1])
        lx, ly = float(domain.dims[0]), float(domain.dims[1])
        corners_xy = np.array(
            [
                [ox, oy],
                [ox + lx, oy],
                [ox, oy + ly],
                [ox + lx, oy + ly],
            ],
            dtype=np.float64,
        )
        d_xy = self.direction[:2]
        n_xy = self.transverse[:2]

        pad = (
            float(axial_pad)
            if axial_pad is not None
            else max(2.5 * self.radius, 0.15 * max(lx, ly))
        )
        eta_proj = corners_xy @ n_xy
        s_proj = corners_xy @ d_xy

        eta_min = float(np.min(eta_proj)) - (self.radius + 1e-6 * max(lx, ly))
        eta_max = float(np.max(eta_proj)) + (self.radius + 1e-6 * max(lx, ly))
        s_min = float(np.min(s_proj)) - pad
        s_max = float(np.max(s_proj)) + pad

        k_min = int(math.floor((eta_min - self.eta) / self.transverse_period)) - 1
        k_max = int(math.ceil((eta_max - self.eta) / self.transverse_period)) + 1

        segments: List[Tuple[np.ndarray, np.ndarray]] = []
        for k in range(k_min, k_max + 1):
            eta_k = self.eta + k * self.transverse_period
            if eta_k < eta_min or eta_k > eta_max:
                continue
            base_xy = eta_k * n_xy
            p0_xy = base_xy + s_min * d_xy
            p1_xy = base_xy + s_max * d_xy
            p0 = np.array([float(p0_xy[0]), float(p0_xy[1]), float(self.z)], dtype=np.float64)
            p1 = np.array([float(p1_xy[0]), float(p1_xy[1]), float(self.z)], dtype=np.float64)
            segments.append((p0, p1))
        return segments
