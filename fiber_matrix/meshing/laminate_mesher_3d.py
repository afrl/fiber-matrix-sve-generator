"""Conforming 3D volume meshing for periodic laminated composite unit cells.

Supports stacked cross-ply (``[0/90]``), angle-ply (``[+45/-45]``), and general
commensurate multi-directional laminates (:class:`~fiber_matrix.generation.laminate_3d.LaminateRVE3D`)
with:

- Thin resin-rich inter-ply layers (``"Interply"``), intra-ply ``"Matrix"``,
  and ``"Fibers"`` (or per-ply ``"Ply_{k}_Fibers"``).
- Exact in-plane (X/Y) periodicity (``periodic_z=False``) and full 3D (X/Y/Z)
  periodicity (``periodic_z=True``).
- Zero-thickness cohesive zone delamination interfaces (``"Cohesive_Delamination"``
  ``wedge6`` elements).
- Both interlaminar void modes:
  - ``"zero_thickness_delamination"``: embedded XY crack patch + topological node
    splitting via :func:`~fiber_matrix.meshing.cohesive.split_mesh_interfaces`
    yielding coincident unshared upper/lower nodes (``"Delamination_Lower"`` /
    ``"Delamination_Upper"``) inside the crack patch and tied perimeter/outside nodes.
  - ``"finite_thickness_void"``: 3D oblate ellipsoid, extruded box, or closed-NURBS
    pancake cavity tiled periodically and subtracted via OCC fragmentation.
- Single-pass combined splitting when both ``cohesive_delamination=True`` and
  ``"zero_thickness_delamination"`` coexist on the same laminate.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from scipy.spatial import KDTree

try:
    import gmsh

    _gmsh_import_error: Optional[BaseException] = None
except (ImportError, OSError) as exc:  # pragma: no cover - environment dependent
    gmsh = None
    _gmsh_import_error = exc

from fiber_matrix.generation.laminate_3d import LaminateRVE3D
from fiber_matrix.meshing.cohesive import split_mesh_interfaces
from fiber_matrix.meshing.gmsh_mesher_3d_packing import (
    _BasePackingMesher3D,
    _check_gmsh,
    _rescale_msh_periodic_section,
    _signed_tet_volumes,
    _surface_on_plane_from_bounds,
    _validate_positive_finite,
)
from fiber_matrix.models.boundary_3d import BoxDomain3D
from fiber_matrix.models.laminate import InterlaminarVoidSpec
from fiber_matrix.models.nurbs import ClosedNURBSShape, NURBSSurface
from fiber_matrix.models.void_3d import (
    RigidNURBSVoid3D,
    VoidShapeDescriptor,
    generate_nurbs_void,
)


_INTERNAL_DELAM_PG = "_DelamPlane_Internal"


@dataclass(frozen=True)
class LaminateMesh3DResult:
    """Summary returned after generating and exporting a laminated 3D volume mesh."""

    msh_path: str
    vtk_path: str
    inclusion_group_name: str
    num_nodes: int
    num_elements: int
    matrix_volume: float
    inclusion_volume: float
    total_volume: float
    mesh_volume_fraction: float
    physical_groups: Tuple[Tuple[int, str], ...]
    periodic_axes_enforced: Tuple[bool, bool, bool]
    periodic_max_discrepancies: Dict[str, float]
    void_volume: float = 0.0
    void_volume_fraction: float = 0.0
    effective_inclusion_vf: float = 0.0
    effective_matrix_vf: float = 0.0
    interply_volume: float = 0.0
    interply_volume_fraction: float = 0.0
    num_interply_elements: int = 0
    phase_volumes: Dict[str, float] = field(default_factory=dict)
    cohesive_element_count: int = 0
    cohesive_groups: Tuple[str, ...] = ()
    num_delamination_split_nodes: int = 0
    delamination_facet_count: int = 0
    analytical_void_volume: float = 0.0
    periodic_node_pairs: Dict[str, List[Tuple[int, int]]] = field(default_factory=dict)


@dataclass(frozen=True)
class LaminateMeshVerificationReport:
    """Independent quality, delamination, void-volume, and periodicity report."""

    passed: bool
    num_nodes: int
    num_bulk_elements: int
    inverted_bulk_count: int
    min_bulk_volume: float
    phase_volumes: Dict[str, float]
    total_bulk_volume: float
    subtracted_void_volume: float
    analytical_void_volume: float
    void_volume_rel_error: float
    cohesive_element_count: int
    max_cohesive_zero_thickness_error: float
    delamination_lower_faces: int
    delamination_upper_faces: int
    delamination_unshared_interior_nodes: int
    delamination_shared_interior_nodes: int
    max_delamination_node_gap: float
    outside_delam_shared_facets: int
    outside_delam_unshared_facets: int
    periodicity_checked: bool
    periodicity_passed: bool
    periodic_max_discrepancies: Dict[str, float]
    physical_groups: Tuple[Tuple[int, str], ...]


def _add_symmetric_cylinder(
    p0: np.ndarray, p1: np.ndarray, radius: float
) -> Tuple[int, int]:
    """Build a 4-quarter-arc extruded circular cylinder with deterministic seam symmetry.

    Unlike ``occ.addCylinder`` (whose single seam edge can flip by 180 deg when
    intersecting opposite periodic box faces at oblique angles like +-45 deg),
    placing four exact 90-degree arcs meeting at ``(+e_z, +n_lat, -e_z, -n_lat)``
    guarantees bit-for-bit identical cross-section BRep vertices on opposite
    periodic X and Y faces for every ply angle.
    """
    d = p1 - p0
    length = float(np.linalg.norm(d))
    t = d / length
    ez = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    n_lat = np.cross(ez, t)
    n_lat_norm = float(np.linalg.norm(n_lat))
    if n_lat_norm <= 1e-12:
        n_lat = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        n_lat = n_lat / n_lat_norm
    n_up = np.cross(t, n_lat)

    pc = gmsh.model.occ.addPoint(float(p0[0]), float(p0[1]), float(p0[2]))
    pt = gmsh.model.occ.addPoint(*(p0 + radius * n_up).tolist())
    p_pos = gmsh.model.occ.addPoint(*(p0 + radius * n_lat).tolist())
    pb = gmsh.model.occ.addPoint(*(p0 - radius * n_up).tolist())
    p_neg = gmsh.model.occ.addPoint(*(p0 - radius * n_lat).tolist())

    c1 = gmsh.model.occ.addCircleArc(pt, pc, p_pos)
    c2 = gmsh.model.occ.addCircleArc(p_pos, pc, pb)
    c3 = gmsh.model.occ.addCircleArc(pb, pc, p_neg)
    c4 = gmsh.model.occ.addCircleArc(p_neg, pc, pt)
    cl = gmsh.model.occ.addCurveLoop([c1, c2, c3, c4])
    face = gmsh.model.occ.addPlaneSurface([cl])
    ext = gmsh.model.occ.extrude(
        [(2, int(face))], float(d[0]), float(d[1]), float(d[2])
    )
    vols = [dt for dt in ext if dt[0] == 3]
    gmsh.model.occ.remove([(0, int(pc))], recursive=False)
    if not vols:
        raise RuntimeError("Failed to extrude 4-arc symmetric fiber cylinder solid.")
    return (3, int(vols[0][1]))


def _build_nurbs_pancake_shape(vspec: InterlaminarVoidSpec) -> ClosedNURBSShape:
    """Construct a watertight closed-NURBS pancake shape matched to ``vspec`` dimensions & volume."""
    rx, ry = vspec.semi_axes_xy
    assert vspec.thickness is not None
    rz = 0.5 * vspec.thickness
    ref_r = max(rx, ry)
    flatness = max(0.15, min(0.95, rz / ref_r))
    desc = VoidShapeDescriptor.inter_ply_pancake(
        equivalent_radius=1.0,
        flatness=flatness,
        roughness=0.10,
        angularity=0.15,
        seed=vspec.seed if vspec.seed is not None else 42,
    )
    base_shape = generate_nurbs_void(desc)
    surf = base_shape.surface
    ctrl = surf.control_points.copy()

    # Anisotropically match bounding semi-axes to (rx, ry, rz)
    lo = np.min(ctrl.reshape(-1, 3), axis=0)
    hi = np.max(ctrl.reshape(-1, 3), axis=0)
    center = 0.5 * (lo + hi)
    half_ext = np.maximum(0.5 * (hi - lo), 1e-12)
    ctrl_centered = ctrl - center[np.newaxis, np.newaxis, :]
    scale_xyz = np.array([rx / half_ext[0], ry / half_ext[1], rz / half_ext[2]], dtype=np.float64)
    ctrl_aniso = ctrl_centered * scale_xyz[np.newaxis, np.newaxis, :]

    scaled_surf = NURBSSurface(
        control_points=ctrl_aniso,
        weights=surf.weights.copy(),
        knots_u=surf.knots_u.copy(),
        knots_v=surf.knots_v.copy(),
        degree_u=surf.degree_u,
        degree_v=surf.degree_v,
    )
    aniso_shape = ClosedNURBSShape(surface=scaled_surf, validate=False)
    cur_vol = float(aniso_shape.compute_shape_metrics().volume)
    target_vol = vspec.analytical_volume()
    if cur_vol > 1e-30 and target_vol > 0.0:
        iso_factor = (target_vol / cur_vol) ** (1.0 / 3.0)
        final_surf = NURBSSurface(
            control_points=ctrl_aniso * iso_factor,
            weights=surf.weights.copy(),
            knots_u=surf.knots_u.copy(),
            knots_v=surf.knots_v.copy(),
            degree_u=surf.degree_u,
            degree_v=surf.degree_v,
        )
        return ClosedNURBSShape(surface=final_surf, validate=False)
    return aniso_shape


class LaminateMesher3D(_BasePackingMesher3D):
    """Conforming 3D tetrahedral volume mesher for :class:`LaminateRVE3D` unit cells."""

    def __init__(self, mesh_name: str = "LaminateRVE3D") -> None:
        super().__init__(mesh_name=mesh_name)

    def create_mesh(
        self,
        laminate: LaminateRVE3D,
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
    ) -> LaminateMesh3DResult:
        """Generate a conforming periodic 3D volume mesh for ``laminate``.

        Parameters
        ----------
        laminate : LaminateRVE3D
            Initialized laminated composite unit cell.
        mesh_size_factor : Optional[float], optional
            Target global mesh element size in physical units.
        cohesive_delamination : bool, optional
            If ``True``, insert zero-thickness ``wedge6`` cohesive elements
            (``"Cohesive_Delamination"``) on all interior delamination planes
            (excluding facets inside any ``zero_thickness_delamination`` patch).
        check_periodicity : bool, optional
            If ``True``, enforce and verify bidirectional KDTree periodic node
            matching on X/Y (and Z when ``laminate.periodic_z=True``).
        surface_groups : bool, optional
            If ``True``, create ``{Material}_{Side}`` exterior 2D physical groups.
        composite_surface_groups : bool, optional
            If ``True``, create ``composite_{side}`` exterior 2D physical groups.
        anchor_node_groups : bool, optional
            If ``True``, create ``anchor_xyz``, ``anchor_yz``, ``anchor_z`` 0D groups.
        void_surface_group : bool, optional
            If ``True``, create ``"VoidSurface"`` 2D group for finite-thickness void walls.
        per_ply_groups : bool, optional
            If ``True``, assign fiber volumes to ``"Ply_{k}_Fibers"`` instead of
            a single ``"Fibers"`` physical group.
        verbose : bool, optional
            If ``True``, enable Gmsh terminal output.

        Returns
        -------
        LaminateMesh3DResult
        """
        _check_gmsh()
        if not isinstance(laminate, LaminateRVE3D) or laminate.domain is None:
            raise ValueError("laminate must be an initialized LaminateRVE3D instance.")

        msf = _validate_positive_finite(mesh_size_factor, "mesh_size_factor")
        domain = laminate.domain
        n_plies = len(laminate.plies)
        lx, ly = laminate.in_plane_dims
        height = float(domain.dims[2])
        ox, oy, oz = (
            float(domain.origin[0]),
            float(domain.origin[1]),
            float(domain.origin[2]),
        )

        # Separate interlaminar void modes and enforce SPEC wrap-interface rule
        zero_thick_voids: List[InterlaminarVoidSpec] = []
        finite_thick_voids: List[InterlaminarVoidSpec] = []
        for vspec in laminate.interlaminar_voids:
            if vspec.mode == "zero_thickness_delamination":
                if vspec.interface_index < 0 or vspec.interface_index > n_plies - 2:
                    raise ValueError(
                        f"zero_thickness_delamination requires an interior interface index "
                        f"in 0..{n_plies - 2}, got {vspec.interface_index}."
                    )
                zero_thick_voids.append(vspec)
            else:
                max_idx = n_plies - 1 if laminate.periodic_z else n_plies - 2
                if vspec.interface_index < 0 or vspec.interface_index > max_idx:
                    raise ValueError(
                        f"finite_thickness_void interface_index={vspec.interface_index} "
                        f"out of valid range 0..{max_idx}."
                    )
                finite_thick_voids.append(vspec)

        # Interior delamination planes requiring explicit planar mesh faces
        need_delam_planes: Set[int] = set()
        if cohesive_delamination:
            need_delam_planes.update(range(max(0, n_plies - 1)))
        for vspec in zero_thick_voids:
            need_delam_planes.add(vspec.interface_index)

        analytical_void_vol = float(sum(v.analytical_volume() for v in finite_thick_voids))
        extent = float(np.linalg.norm(domain.dims))
        scale_factor = 1.0 / extent
        dims_scaled = domain.dims * scale_factor
        lx_s, ly_s, h_s = float(dims_scaled[0]), float(dims_scaled[1]), float(dims_scaled[2])
        scaled_box_vol = float(np.prod(dims_scaled))
        sliver_tol = 1e-12 * scaled_box_vol

        gmsh.initialize()
        try:
            gmsh.option.setNumber("General.Terminal", 1 if verbose else 0)
            gmsh.model.add(self.mesh_name)

            # 1. Build stacked horizontal slabs for plies (Matrix) and inter-ply layers (Interply)
            matrix_slab_dts: List[Tuple[int, int]] = []
            interply_slab_dts: List[Tuple[int, int]] = []

            def _add_z_slab(z0: float, z1: float) -> Tuple[int, int]:
                z0_s = (z0 - oz) * scale_factor
                dz_s = (z1 - z0) * scale_factor
                return (3, int(gmsh.model.occ.addBox(0.0, 0.0, z0_s, lx_s, ly_s, dz_s)))

            t_ip = laminate.interply_thickness
            if laminate.periodic_z and t_ip > 0.0:
                interply_slab_dts.append(_add_z_slab(0.0, 0.5 * t_ip))

            for k in range(n_plies):
                z_lo, z_hi = laminate.ply_z_bounds[k]
                matrix_slab_dts.append(_add_z_slab(z_lo, z_hi))
                if k < n_plies - 1 and t_ip > 0.0:
                    ip_lo = z_hi
                    ip_hi = laminate.ply_z_bounds[k + 1][0]
                    if k in need_delam_planes:
                        z_mid = laminate.delamination_z_planes[k]
                        interply_slab_dts.append(_add_z_slab(ip_lo, z_mid))
                        interply_slab_dts.append(_add_z_slab(z_mid, ip_hi))
                    else:
                        interply_slab_dts.append(_add_z_slab(ip_lo, ip_hi))

            if laminate.periodic_z and t_ip > 0.0:
                interply_slab_dts.append(_add_z_slab(height - 0.5 * t_ip, height))

            # Temporary bounding box solely for clipping cylinders & finite-thickness voids
            clip_box = int(gmsh.model.occ.addBox(0.0, 0.0, 0.0, lx_s, ly_s, h_s))

            # 2. Build & clip ply fiber cylinders (tiled periodically in XY)
            clipped_ply_fibers: List[List[Tuple[int, int]]] = [[] for _ in range(n_plies)]
            discarded_slivers = 0
            for k in range(n_plies):
                raw_cyls: List[Tuple[int, int]] = []
                for fib in laminate.fibers:
                    if fib.ply_index != k:
                        continue
                    r_s = fib.radius * scale_factor
                    for p0, p1 in fib.tiled_segments(domain):
                        p0_s = (p0 - domain.origin) * scale_factor
                        p1_s = (p1 - domain.origin) * scale_factor
                        raw_cyls.append(_add_symmetric_cylinder(p0_s, p1_s, float(r_s)))
                if raw_cyls:
                    c_k, s_k = self._clip_solids_to_domain(raw_cyls, [(3, clip_box)], sliver_tol)
                    clipped_ply_fibers[k] = c_k
                    discarded_slivers += s_k

            # 3. Build & clip 2D zero-thickness delamination patch faces on z = z_delam
            clipped_delam_faces: List[Tuple[int, int]] = []
            area_sliver_tol = 1e-12 * lx_s * ly_s
            for vspec in zero_thick_voids:
                z_d = laminate.delamination_z_planes[vspec.interface_index]
                z_s = (z_d - oz) * scale_factor
                cx = float(vspec.center_xy[0]) % lx
                cy = float(vspec.center_xy[1]) % ly
                rx, ry = vspec.semi_axes_xy
                r_bnd = math.hypot(rx, ry)
                rx_s = rx * scale_factor
                ry_s = ry * scale_factor

                raw_patch_faces: List[Tuple[int, int]] = []
                for ix in (-1, 0, 1):
                    for iy in (-1, 0, 1):
                        pcx = cx + ix * lx
                        pcy = cy + iy * ly
                        if (
                            pcx + r_bnd < -1e-9 * lx
                            or pcx - r_bnd > lx * (1.0 + 1e-9)
                            or pcy + r_bnd < -1e-9 * ly
                            or pcy - r_bnd > ly * (1.0 + 1e-9)
                        ):
                            continue
                        eff_angle = vspec.angle_deg
                        if vspec.shape == "rectangle":
                            ftag = gmsh.model.occ.addRectangle(
                                -rx_s, -ry_s, 0.0, 2.0 * rx_s, 2.0 * ry_s
                            )
                        else:
                            # Gmsh occ.addDisk requires rx >= ry
                            if rx_s >= ry_s:
                                ftag = gmsh.model.occ.addDisk(0.0, 0.0, 0.0, rx_s, ry_s)
                            else:
                                ftag = gmsh.model.occ.addDisk(0.0, 0.0, 0.0, ry_s, rx_s)
                                eff_angle += 90.0
                        if abs(eff_angle) > 1e-12:
                            gmsh.model.occ.rotate(
                                [(2, int(ftag))],
                                0.0,
                                0.0,
                                0.0,
                                0.0,
                                0.0,
                                1.0,
                                math.radians(eff_angle),
                            )
                        gmsh.model.occ.translate(
                            [(2, int(ftag))],
                            (pcx - ox) * scale_factor,
                            (pcy - oy) * scale_factor,
                            z_s,
                        )
                        raw_patch_faces.append((2, int(ftag)))

                if raw_patch_faces:
                    clip_rect = int(gmsh.model.occ.addRectangle(0.0, 0.0, z_s, lx_s, ly_s))
                    c_2d, _ = gmsh.model.occ.intersect(
                        raw_patch_faces,
                        [(2, clip_rect)],
                        removeObject=True,
                        removeTool=True,
                    )
                    for dt in c_2d:
                        if dt[0] != 2:
                            gmsh.model.occ.remove([dt], recursive=True)
                            continue
                        if abs(float(gmsh.model.occ.getMass(2, dt[1]))) <= area_sliver_tol:
                            gmsh.model.occ.remove([dt], recursive=True)
                        else:
                            clipped_delam_faces.append(dt)

            # 4. Build & clip 3D finite-thickness interlaminar void solids
            raw_void_solids: List[Tuple[int, int]] = []
            for v_idx, vspec in enumerate(finite_thick_voids):
                k = vspec.interface_index
                is_wrap = bool(laminate.periodic_z and k == n_plies - 1)
                z_d = 0.0 if is_wrap else laminate.delamination_z_planes[k]
                z_shifts = (0.0, height) if is_wrap else (0.0,)

                cx = float(vspec.center_xy[0]) % lx
                cy = float(vspec.center_xy[1]) % ly
                rx, ry = vspec.semi_axes_xy
                assert vspec.thickness is not None
                rz = 0.5 * vspec.thickness
                r_bnd = math.hypot(rx, ry)
                rx_s, ry_s, rz_s = rx * scale_factor, ry * scale_factor, rz * scale_factor

                nurbs_shape = (
                    _build_nurbs_pancake_shape(vspec) if vspec.shape == "nurbs" else None
                )
                half_ang = 0.5 * math.radians(vspec.angle_deg)
                quat_z = np.array(
                    [math.cos(half_ang), 0.0, 0.0, math.sin(half_ang)], dtype=np.float64
                )

                for ix in (-1, 0, 1):
                    for iy in (-1, 0, 1):
                        pcx = cx + ix * lx
                        pcy = cy + iy * ly
                        if (
                            pcx + r_bnd < -1e-9 * lx
                            or pcx - r_bnd > lx * (1.0 + 1e-9)
                            or pcy + r_bnd < -1e-9 * ly
                            or pcy - r_bnd > ly * (1.0 + 1e-9)
                        ):
                            continue
                        for zs in z_shifts:
                            pcz = z_d + zs
                            if (
                                pcz + rz < -1e-9 * height
                                or pcz - rz > height * (1.0 + 1e-9)
                            ):
                                continue
                            if nurbs_shape is not None:
                                vbody = RigidNURBSVoid3D(
                                    index=v_idx,
                                    shape=nurbs_shape,
                                    position=np.array([pcx, pcy, pcz], dtype=np.float64),
                                    quaternion=quat_z,
                                )
                                invert_v = bool(
                                    getattr(nurbs_shape, "_invert_orientation", False)
                                )
                                zero_shift = np.zeros(3, dtype=np.float64)
                                solid_dt = self._build_single_nurbs_solid_at_origin(
                                    vbody,
                                    domain.origin,
                                    zero_shift,
                                    scale_factor,
                                    invert_v=invert_v,
                                )
                                mass = float(gmsh.model.occ.getMass(3, solid_dt[1]))
                                if mass <= 0.0:
                                    gmsh.model.occ.remove([solid_dt], recursive=True)
                                    solid_dt = self._build_single_nurbs_solid_at_origin(
                                        vbody,
                                        domain.origin,
                                        zero_shift,
                                        scale_factor,
                                        invert_v=(not invert_v),
                                    )
                                    mass = float(gmsh.model.occ.getMass(3, solid_dt[1]))
                                    if mass <= 0.0:
                                        healed = gmsh.model.occ.healShapes(
                                            [solid_dt], sewFaces=True, makeSolids=True
                                        )
                                        healed_3d = [dt for dt in healed if dt[0] == 3]
                                        if healed_3d:
                                            solid_dt = (3, int(healed_3d[0][1]))
                                            mass = float(
                                                gmsh.model.occ.getMass(3, solid_dt[1])
                                            )
                                    if mass <= 0.0:
                                        raise RuntimeError(
                                            f"OCC NURBS interlaminar void {v_idx} has "
                                            f"non-positive volume ({mass:.3e}) after "
                                            "orientation correction and shape healing."
                                        )
                                raw_void_solids.append(solid_dt)
                            elif vspec.shape == "rectangle":
                                vtag = gmsh.model.occ.addBox(
                                    -rx_s,
                                    -ry_s,
                                    -rz_s,
                                    2.0 * rx_s,
                                    2.0 * ry_s,
                                    2.0 * rz_s,
                                )
                                if abs(vspec.angle_deg) > 1e-12:
                                    gmsh.model.occ.rotate(
                                        [(3, int(vtag))],
                                        0.0,
                                        0.0,
                                        0.0,
                                        0.0,
                                        0.0,
                                        1.0,
                                        math.radians(vspec.angle_deg),
                                    )
                                gmsh.model.occ.translate(
                                    [(3, int(vtag))],
                                    (pcx - ox) * scale_factor,
                                    (pcy - oy) * scale_factor,
                                    (pcz - oz) * scale_factor,
                                )
                                raw_void_solids.append((3, int(vtag)))
                            else:
                                # Exact oblate ellipsoid ("ellipse" / "circle")
                                vtag = gmsh.model.occ.addSphere(0.0, 0.0, 0.0, 1.0)
                                gmsh.model.occ.dilate(
                                    [(3, int(vtag))], 0.0, 0.0, 0.0, rx_s, ry_s, rz_s
                                )
                                if abs(vspec.angle_deg) > 1e-12:
                                    gmsh.model.occ.rotate(
                                        [(3, int(vtag))],
                                        0.0,
                                        0.0,
                                        0.0,
                                        0.0,
                                        0.0,
                                        1.0,
                                        math.radians(vspec.angle_deg),
                                    )
                                gmsh.model.occ.translate(
                                    [(3, int(vtag))],
                                    (pcx - ox) * scale_factor,
                                    (pcy - oy) * scale_factor,
                                    (pcz - oz) * scale_factor,
                                )
                                raw_void_solids.append((3, int(vtag)))

            clipped_void_solids, sliver_v = self._clip_solids_to_domain(
                raw_void_solids, [(3, clip_box)], sliver_tol
            )
            discarded_slivers += sliver_v
            has_voids_cut = len(clipped_void_solids) > 0

            # Remove temporary clipping box
            gmsh.model.occ.remove([(3, clip_box)], recursive=True)

            # 5. Pre-trim voids by ply fibers, then unified General Fuse fragmentation
            all_slabs = matrix_slab_dts + interply_slab_dts
            flat_fibers = [dt for ply_list in clipped_ply_fibers for dt in ply_list]
            if clipped_void_solids and flat_fibers:
                clipped_void_solids, sliver_vcut = self._trim_voids_by_solids(
                    clipped_void_solids, flat_fibers, sliver_tol
                )
                discarded_slivers += sliver_vcut
                has_voids_cut = len(clipped_void_solids) > 0
            all_tools = flat_fibers + clipped_delam_faces + clipped_void_solids

            if all_tools:
                _, out_map = gmsh.model.occ.fragment(all_slabs, all_tools)
            elif len(all_slabs) >= 2:
                _, out_map = gmsh.model.occ.fragment([all_slabs[0]], all_slabs[1:])
            else:
                out_map = [[all_slabs[0]]]

            if not out_map:
                raise RuntimeError("GMSH OCC fragment operation returned an empty entity map.")

            cursor = 0
            n_mat_slabs = len(matrix_slab_dts)
            n_ip_slabs = len(interply_slab_dts)

            raw_matrix_vols = {
                dt[1]
                for mapped in out_map[cursor : cursor + n_mat_slabs]
                for dt in mapped
                if dt[0] == 3
            }
            cursor += n_mat_slabs

            raw_interply_vols = {
                dt[1]
                for mapped in out_map[cursor : cursor + n_ip_slabs]
                for dt in mapped
                if dt[0] == 3
            }
            cursor += n_ip_slabs

            raw_ply_fiber_vols: List[Set[int]] = []
            for k in range(n_plies):
                n_fk = len(clipped_ply_fibers[k])
                f_tags = {
                    dt[1]
                    for mapped in out_map[cursor : cursor + n_fk]
                    for dt in mapped
                    if dt[0] == 3
                }
                cursor += n_fk
                raw_ply_fiber_vols.append(f_tags)

            # Skip 2D delamination patch tool entries in out_map
            cursor += len(clipped_delam_faces)

            raw_void_tags = {
                dt[1]
                for mapped in out_map[cursor : cursor + len(clipped_void_solids)]
                for dt in mapped
                if dt[0] == 3
            }

            all_fiber_union: Set[int] = set()
            for fset in raw_ply_fiber_vols:
                all_fiber_union.update(fset)

            # Voids subtract ONLY from resin (Interply / Matrix) — ply fibers stay intact.
            void_vol_tags = raw_void_tags - all_fiber_union

            # Filter degenerate solid slivers
            surviving_cand = (raw_matrix_vols | raw_interply_vols | all_fiber_union) - void_vol_tags
            for vtag in list(surviving_cand):
                if abs(float(gmsh.model.occ.getMass(3, vtag))) <= sliver_tol:
                    void_vol_tags.add(vtag)
                    discarded_slivers += 1

            if void_vol_tags:
                gmsh.model.occ.remove([(3, t) for t in sorted(void_vol_tags)], recursive=True)

            # Strict non-overlapping material classification: Fibers > Interply > Matrix
            claimed: Set[int] = set(void_vol_tags)
            ply_fiber_groups: Dict[str, List[int]] = {}
            all_fiber_vol_tags: List[int] = []

            for k in range(n_plies):
                fk = sorted(raw_ply_fiber_vols[k] - claimed)
                claimed.update(fk)
                all_fiber_vol_tags.extend(fk)
                if per_ply_groups and fk:
                    ply_fiber_groups[f"Ply_{k}_Fibers"] = fk

            all_fiber_vol_tags = sorted(set(all_fiber_vol_tags))
            interply_vol_tags = sorted(raw_interply_vols - claimed)
            claimed.update(interply_vol_tags)
            matrix_vol_tags = sorted(raw_matrix_vols - claimed)

            gmsh.model.occ.synchronize()

            # Build extra_vol_groups map for shared base pipeline helpers
            extra_vol_groups: Dict[str, List[int]] = {}
            if interply_vol_tags:
                extra_vol_groups["Interply"] = interply_vol_tags

            if per_ply_groups:
                inc_group_name = "Ply_0_Fibers"
                inclusion_vol_tags = ply_fiber_groups.get("Ply_0_Fibers", [])
                for gname, vtags in ply_fiber_groups.items():
                    if gname != "Ply_0_Fibers":
                        extra_vol_groups[gname] = vtags
            else:
                inc_group_name = "Fibers"
                inclusion_vol_tags = all_fiber_vol_tags

            if has_voids_cut or clipped_delam_faces:
                matrix_vol_tags, inclusion_vol_tags = self._cleanup_after_void_cut(
                    matrix_vol_tags=matrix_vol_tags,
                    inclusion_vol_tags=inclusion_vol_tags,
                    scaled_domain_vol=scaled_box_vol,
                    prune_floating_islands=has_voids_cut,
                    extra_vol_groups=extra_vol_groups if extra_vol_groups else None,
                )
                interply_vol_tags = extra_vol_groups.get("Interply", [])
                if per_ply_groups:
                    all_fiber_vol_tags = sorted(
                        set(inclusion_vol_tags)
                        | {
                            v
                            for gn, vs in extra_vol_groups.items()
                            if gn.startswith("Ply_") and gn.endswith("_Fibers")
                            for v in vs
                        }
                    )
                else:
                    all_fiber_vol_tags = list(inclusion_vol_tags)

            # 6. Collect surface metadata, setup periodic faces, and assign physical groups
            norm_extent = 1.0
            norm_domain = BoxDomain3D(
                dims=dims_scaled,
                boundary_type=[b.type for b in domain.boundaries],
                origin=(0.0, 0.0, 0.0),
            )

            matrix_vol_set = set(matrix_vol_tags)
            inclusion_vol_set = set(inclusion_vol_tags)
            extra_vol_sets = {
                gn: set(vs) for gn, vs in extra_vol_groups.items() if vs
            }
            all_extra_set: Set[int] = set()
            for vset in extra_vol_sets.values():
                all_extra_set.update(vset)
            all_solid_set = matrix_vol_set | inclusion_vol_set | all_extra_set

            all_surface_infos = self._collect_all_surface_infos(
                matrix_vol_set=matrix_vol_set,
                inclusion_vol_set=inclusion_vol_set,
                inclusion_group_name=inc_group_name,
                extra_vol_sets=extra_vol_sets if extra_vol_sets else None,
            )

            periodic_pairs_norm, periodic_axes_enforced = self._setup_periodic_surfaces(
                domain=norm_domain,
                extent=norm_extent,
                all_surface_infos=all_surface_infos,
                check_periodicity=check_periodicity,
                discarded_sliver_count=discarded_slivers,
            )

            interface_surfaces = self._collect_interface_surfaces(
                matrix_vol_set,
                inclusion_vol_set,
                extra_vol_sets=extra_vol_sets if extra_vol_sets else None,
            )
            exterior_surfaces = self._collect_exterior_surfaces(
                norm_domain, norm_extent, all_surface_infos
            )
            void_surfaces = self._collect_void_surfaces(
                matrix_vol_set,
                inclusion_vol_set | all_extra_set,
                set(exterior_surfaces),
            )

            self._create_physical_groups(
                domain=norm_domain,
                extent=norm_extent,
                all_surface_infos=all_surface_infos,
                matrix_vol_tags=matrix_vol_tags,
                inclusion_vol_tags=inclusion_vol_tags,
                inclusion_group_name=inc_group_name,
                interface_surfaces=interface_surfaces,
                void_surfaces=void_surfaces,
                surface_groups=surface_groups,
                composite_surface_groups=composite_surface_groups,
                anchor_node_groups=anchor_node_groups,
                interface_group=False,
                void_surface_group=void_surface_group,
                interphase_vol_groups=extra_vol_groups if extra_vol_groups else None,
            )

            # Tag internal delamination plane 2D faces for single-pass post-meshing splitting
            delam_surface_tags: List[int] = []
            if need_delam_planes:
                target_z_s = [
                    (laminate.delamination_z_planes[k] - oz) * scale_factor
                    for k in sorted(need_delam_planes)
                ]
                plane_tol = max(norm_extent * 1e-6, 1e-12)
                for s in all_surface_infos:
                    if not any(
                        _surface_on_plane_from_bounds(s.plane_lo, s.plane_hi, 2, zs, plane_tol)
                        for zs in target_z_s
                    ):
                        continue
                    adj_vols, _ = gmsh.model.getAdjacencies(2, s.tag)
                    adj_solid = [int(v) for v in adj_vols if int(v) in all_solid_set]
                    if len(adj_solid) == 2:
                        delam_surface_tags.append(s.tag)
                if not delam_surface_tags:
                    raise RuntimeError(
                        "Failed to locate internal 2D delamination plane surfaces for splitting."
                    )
                pg_delam = gmsh.model.addPhysicalGroup(2, sorted(delam_surface_tags))
                gmsh.model.setPhysicalName(2, pg_delam, _INTERNAL_DELAM_PG)

            # 7. Mesh sizing (resolving fibers, thin inter-ply slabs, and finite-thickness voids)
            avg_r = float(np.mean([p.fiber_radius for p in laminate.plies]))
            auto_h = float(np.clip(0.55 * avg_r, extent / 32.0, extent / 10.0))
            target_h_phys = msf if msf is not None else auto_h
            target_h_s = target_h_phys * scale_factor

            if void_surfaces:
                min_void_t = min(
                    float(v.thickness) for v in finite_thick_voids if v.thickness is not None
                )
                max_void_t = max(
                    float(v.thickness) for v in finite_thick_voids if v.thickness is not None
                )
                void_h_s = min(target_h_s, 0.55 * min_void_t * scale_factor)
                f_vdist = gmsh.model.mesh.field.add("Distance")
                gmsh.model.mesh.field.setNumbers(f_vdist, "SurfacesList", void_surfaces)
                gmsh.model.mesh.field.setNumber(f_vdist, "Sampling", 120)
                f_vthresh = gmsh.model.mesh.field.add("Threshold")
                gmsh.model.mesh.field.setNumber(f_vthresh, "InField", f_vdist)
                gmsh.model.mesh.field.setNumber(f_vthresh, "SizeMin", void_h_s)
                gmsh.model.mesh.field.setNumber(f_vthresh, "SizeMax", target_h_s)
                gmsh.model.mesh.field.setNumber(f_vthresh, "DistMin", 0.0)
                gmsh.model.mesh.field.setNumber(
                    f_vthresh, "DistMax", max(2.5 * max_void_t * scale_factor, 2.0 * target_h_s)
                )
                gmsh.model.mesh.field.setAsBackgroundMesh(f_vthresh)
                gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
                gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
                gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 16)
                gmsh.option.setNumber("Mesh.MeshSizeMin", 0.08 * min(void_h_s, target_h_s))
                gmsh.option.setNumber("Mesh.MeshSizeMax", target_h_s)
            else:
                gmsh.option.setNumber("Mesh.MeshSizeMin", 0.1 * target_h_s)
                gmsh.option.setNumber("Mesh.MeshSizeMax", target_h_s)
                gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 12)
                gmsh.model.mesh.setSize(gmsh.model.getEntities(0), target_h_s)

            # 8. Generate conforming periodic 3D tetrahedral mesh
            gmsh.option.setNumber("Mesh.Algorithm3D", 1)
            gmsh.option.setNumber("Mesh.Optimize", 1)
            self._generate_3d_mesh_with_periodic_sync(periodic_pairs_norm)

            if periodic_pairs_norm:
                self._snap_periodic_slave_nodes(periodic_pairs_norm, norm_extent)

            # 9. Transform mesh back to physical coordinates
            inv_scale = 1.0 / scale_factor
            phys_affine = [
                inv_scale, 0.0, 0.0, ox,
                0.0, inv_scale, 0.0, oy,
                0.0, 0.0, inv_scale, oz,
                0.0, 0.0, 0.0, 1.0,
            ]
            gmsh.model.mesh.affineTransform(phys_affine)

            # 10. Verify pre-split bidirectional periodicity in physical coordinates
            periodic_pairs_phys = [
                (ax_name, max_tags, min_tags, shift_norm * inv_scale)
                for ax_name, max_tags, min_tags, shift_norm in periodic_pairs_norm
            ]
            periodic_max_discrepancies = self._verify_mesh_periodicity(
                periodic_pairs=periodic_pairs_phys,
                extent=extent,
                enforce_raise=check_periodicity,
            )

            # 11. Compute exact per-phase mesh volumes
            stats = self._collect_laminate_statistics(
                matrix_vol_tags=matrix_vol_tags,
                interply_vol_tags=interply_vol_tags,
                all_fiber_vol_tags=all_fiber_vol_tags,
                ply_fiber_groups=ply_fiber_groups if per_ply_groups else None,
            )
            physical_groups = tuple(
                (int(dim), gmsh.model.getPhysicalName(dim, tag))
                for dim, tag in gmsh.model.getPhysicalGroups()
            )

            # 12. Write ASCII .msh (rescaling $Periodic) and .vtk
            msh_path = f"{self.mesh_name}.msh"
            vtk_path = f"{self.mesh_name}.vtk"
            parent_dir = Path(msh_path).parent
            if str(parent_dir) not in ("", "."):
                parent_dir.mkdir(parents=True, exist_ok=True)
            gmsh.option.setNumber("Mesh.Binary", 0)
            gmsh.write(msh_path)
            if periodic_pairs_norm:
                _rescale_msh_periodic_section(Path(msh_path), inv_scale)
            gmsh.write(vtk_path)
        finally:
            if gmsh.isInitialized():
                gmsh.finalize()

        num_nodes_out = int(stats["num_nodes"])
        num_elements_out = int(stats["num_elements"])
        coh_count = 0
        coh_groups: Tuple[str, ...] = ()
        num_split_nodes = 0
        delam_facet_count = 0
        periodic_node_pairs: Dict[str, List[Tuple[int, int]]] = {}

        # 13. Single-pass post-meshing topological splitting for cohesive delamination &/or zero-thickness crack
        if need_delam_planes:
            z_plane_tol = max(extent * 1e-4, 1e-9)

            def _is_inside_zero_thick_patch(
                centroid_3d: np.ndarray, _ga: str, _gb: str
            ) -> bool:
                for vspec in zero_thick_voids:
                    z_d = laminate.delamination_z_planes[vspec.interface_index]
                    if abs(float(centroid_3d[2]) - z_d) <= z_plane_tol:
                        if bool(
                            vspec.contains_xy(
                                centroid_3d[:2],
                                lx=lx,
                                ly=ly,
                                periodic_xy=True,
                                tol=1e-6,
                            )
                        ):
                            return True
                return False

            if cohesive_delamination and not zero_thick_voids:
                emit_coh = True
                s_filter = None
                c_filter = None
            elif not cohesive_delamination and zero_thick_voids:
                emit_coh = False
                s_filter = _is_inside_zero_thick_patch
                c_filter = None
            else:
                # Combined single-pass split: entire delamination plane splits once;
                # facets inside zero-thickness crack get unconnected lower/upper faces,
                # while remaining bonded plane facets emit Cohesive_Delamination wedge6 elements.
                emit_coh = True
                s_filter = None
                c_filter = lambda c, ga, gb: not _is_inside_zero_thick_patch(c, ga, gb)

            split_res = split_mesh_interfaces(
                msh_path=msh_path,
                interfaces=(),
                output_msh_path=msh_path,
                output_vtk_path=vtk_path,
                spatial_filter=s_filter,
                emit_cohesive_elements=emit_coh,
                cohesive_filter=c_filter,
                embedded_crack_groups=(_INTERNAL_DELAM_PG,),
                embedded_side_group_names={
                    _INTERNAL_DELAM_PG: ("Delamination_Lower", "Delamination_Upper")
                },
                embedded_reference_normals={_INTERNAL_DELAM_PG: (0.0, 0.0, 1.0)},
                embedded_cohesive_group_names={
                    _INTERNAL_DELAM_PG: "Cohesive_Delamination"
                },
                domain=domain,
            )

            num_nodes_out = split_res.num_nodes_after
            coh_count = split_res.num_cohesive_elements
            coh_groups = split_res.cohesive_groups
            num_split_nodes = split_res.num_split_nodes
            periodic_node_pairs = split_res.periodic_node_pairs

            # Reload final physical groups & post-split delamination face count cleanly
            physical_groups, delam_facet_count, periodic_max_discrepancies = (
                self._inspect_post_split_mesh(
                    msh_path, domain, extent, periodic_node_pairs
                )
            )

        dom_vol = float(domain.volume)
        tot_vol = float(stats["total_volume"])
        mat_vol = float(stats["matrix_volume"])
        fib_vol = float(stats["fiber_volume"])
        ip_vol = float(stats["interply_volume"])
        void_vol = max(0.0, dom_vol - tot_vol) if has_voids_cut else 0.0
        void_vf = void_vol / dom_vol if dom_vol > 0.0 else 0.0
        eff_inc_vf = fib_vol / dom_vol if dom_vol > 0.0 else 0.0
        eff_mat_vf = mat_vol / dom_vol if dom_vol > 0.0 else 0.0
        ip_vf = ip_vol / dom_vol if dom_vol > 0.0 else 0.0
        mesh_vf = fib_vol / tot_vol if tot_vol > 0.0 else 0.0

        return LaminateMesh3DResult(
            msh_path=msh_path,
            vtk_path=vtk_path,
            inclusion_group_name="Fibers" if not per_ply_groups else "Ply_0_Fibers",
            num_nodes=num_nodes_out,
            num_elements=num_elements_out,
            matrix_volume=mat_vol,
            inclusion_volume=fib_vol,
            total_volume=tot_vol,
            mesh_volume_fraction=mesh_vf,
            physical_groups=physical_groups,
            periodic_axes_enforced=periodic_axes_enforced,
            periodic_max_discrepancies=periodic_max_discrepancies,
            void_volume=void_vol,
            void_volume_fraction=void_vf,
            effective_inclusion_vf=eff_inc_vf,
            effective_matrix_vf=eff_mat_vf,
            interply_volume=ip_vol,
            interply_volume_fraction=ip_vf,
            num_interply_elements=int(stats["num_interply_elements"]),
            phase_volumes=dict(stats["phase_volumes"]),
            cohesive_element_count=coh_count,
            cohesive_groups=coh_groups,
            num_delamination_split_nodes=num_split_nodes,
            delamination_facet_count=delam_facet_count,
            analytical_void_volume=analytical_void_vol,
            periodic_node_pairs=periodic_node_pairs,
        )

    @staticmethod
    def _collect_laminate_statistics(
        *,
        matrix_vol_tags: Sequence[int],
        interply_vol_tags: Sequence[int],
        all_fiber_vol_tags: Sequence[int],
        ply_fiber_groups: Optional[Dict[str, List[int]]],
    ) -> Dict[str, object]:
        node_tags, coords_flat, _ = gmsh.model.mesh.getNodes()
        num_nodes = int(len(node_tags))
        if num_nodes == 0:
            return {
                "num_nodes": 0,
                "num_elements": 0,
                "matrix_volume": 0.0,
                "fiber_volume": 0.0,
                "interply_volume": 0.0,
                "num_interply_elements": 0,
                "total_volume": 0.0,
                "phase_volumes": {},
            }

        ntags_arr = np.asarray(node_tags, dtype=np.int64)
        coords_arr = np.asarray(coords_flat, dtype=np.float64).reshape(-1, 3)
        order = np.argsort(ntags_arr)
        ntags_sorted = ntags_arr[order]
        coords_sorted = coords_arr[order]

        def _extract_tets(vtags: Sequence[int]) -> np.ndarray:
            chunks: List[np.ndarray] = []
            for vt in vtags:
                etypes, _, enodes = gmsh.model.mesh.getElements(3, int(vt))
                for et, en in zip(etypes, enodes):
                    if int(et) == 4 and len(en) > 0:
                        raw = np.asarray(en, dtype=np.int64).reshape(-1, 4)
                        chunks.append(np.searchsorted(ntags_sorted, raw))
            if not chunks:
                return np.empty((0, 4), dtype=np.int64)
            return np.vstack(chunks)

        mat_tets = _extract_tets(matrix_vol_tags)
        ip_tets = _extract_tets(interply_vol_tags)
        fib_tets = _extract_tets(all_fiber_vol_tags)

        mat_vol = float(np.sum(_signed_tet_volumes(coords_sorted, mat_tets)))
        ip_vol = float(np.sum(_signed_tet_volumes(coords_sorted, ip_tets)))
        fib_vol = float(np.sum(_signed_tet_volumes(coords_sorted, fib_tets)))

        phase_volumes: Dict[str, float] = {}
        if len(mat_tets) > 0 or mat_vol > 0.0:
            phase_volumes["Matrix"] = mat_vol
        if len(ip_tets) > 0 or ip_vol > 0.0:
            phase_volumes["Interply"] = ip_vol
        if ply_fiber_groups:
            for gn in sorted(ply_fiber_groups.keys()):
                pt = _extract_tets(ply_fiber_groups[gn])
                phase_volumes[gn] = float(np.sum(_signed_tet_volumes(coords_sorted, pt)))
        elif len(fib_tets) > 0 or fib_vol > 0.0:
            phase_volumes["Fibers"] = fib_vol

        return {
            "num_nodes": num_nodes,
            "num_elements": int(len(mat_tets) + len(ip_tets) + len(fib_tets)),
            "matrix_volume": mat_vol,
            "fiber_volume": fib_vol,
            "interply_volume": ip_vol,
            "num_interply_elements": int(len(ip_tets)),
            "total_volume": mat_vol + ip_vol + fib_vol,
            "phase_volumes": phase_volumes,
        }

    @staticmethod
    def _inspect_post_split_mesh(
        msh_path: str,
        domain: BoxDomain3D,
        extent: float,
        periodic_node_pairs: Dict[str, List[Tuple[int, int]]],
    ) -> Tuple[Tuple[Tuple[int, str], ...], int, Dict[str, float]]:
        gmsh.initialize()
        try:
            gmsh.option.setNumber("General.Terminal", 0)
            gmsh.open(msh_path)
            raw_pg = gmsh.model.getPhysicalGroups()
            phys_groups = tuple(
                (int(dim), gmsh.model.getPhysicalName(dim, tag)) for dim, tag in raw_pg
            )

            delam_lower_count = 0
            for dim, tag in raw_pg:
                if int(dim) == 2 and gmsh.model.getPhysicalName(dim, tag) == "Delamination_Lower":
                    for ent in gmsh.model.getEntitiesForPhysicalGroup(2, tag):
                        _, etags_list, _ = gmsh.model.mesh.getElements(2, int(ent))
                        for ea in etags_list:
                            delam_lower_count += int(len(ea))

            ntags, coords_flat, _ = gmsh.model.mesh.getNodes()
            coords_arr = np.asarray(coords_flat, dtype=np.float64).reshape(-1, 3)
            coord_map = {int(nt): coords_arr[i] for i, nt in enumerate(ntags)}

            disc: Dict[str, float] = {}
            axis_map = {"x": 0, "y": 1, "z": 2}
            for ax_name, pairs in periodic_node_pairs.items():
                if ax_name not in axis_map or not pairs:
                    continue
                ax = axis_map[ax_name]
                shift = np.zeros(3, dtype=np.float64)
                shift[ax] = float(domain.dims[ax])
                max_d = 0.0
                for s_nid, m_nid in pairs:
                    d = float(np.linalg.norm(coord_map[s_nid] - (coord_map[m_nid] + shift)))
                    if d > max_d:
                        max_d = d
                disc[ax_name] = max_d

            return phys_groups, delam_lower_count, disc
        finally:
            if gmsh.isInitialized():
                gmsh.finalize()


def verify_laminate_mesh(
    msh_path: str,
    laminate: LaminateRVE3D,
    *,
    cohesive_delamination: bool = False,
    check_periodicity: bool = True,
    periodicity_tol: Optional[float] = None,
    void_volume_rel_tol: float = 0.05,
) -> LaminateMeshVerificationReport:
    """Independently reload a laminate ``.msh`` file and verify all R4 acceptance invariants.

    Checks:
    1. Positive tetrahedral volumes (0 inverted bulk elements) across all bulk phases.
    2. Cohesive delamination ``wedge6`` zero-thickness coincidence (``<= 1e-12 * L``).
    3. Zero-thickness delamination patch: coincident unshared upper/lower nodes strictly
       inside the crack patch (``<= 1e-12 * L``), and tied connectivity outside when
       ``cohesive_delamination=False``.
    4. Finite-thickness interlaminar void: subtracted void volume within
       ``void_volume_rel_tol`` (default 5%) of analytical cavity volume.
    5. Bidirectional KDTree periodic node matching on X, Y (and Z when
       ``laminate.periodic_z=True``) within ``<= 1e-5 * L``.
    """
    _check_gmsh()
    if laminate.domain is None:
        raise ValueError("laminate must be initialized.")
    path = Path(msh_path)
    if not path.is_file():
        raise FileNotFoundError(f"Mesh file does not exist: {msh_path}")

    domain = laminate.domain
    lx, ly = laminate.in_plane_dims
    extent = float(np.linalg.norm(domain.dims))
    per_tol = float(periodicity_tol) if periodicity_tol is not None else max(extent * 1e-5, 1e-12)
    zt_tol = 1e-12 * extent

    zero_voids = [
        v for v in laminate.interlaminar_voids if v.mode == "zero_thickness_delamination"
    ]
    finite_voids = [
        v for v in laminate.interlaminar_voids if v.mode == "finite_thickness_void"
    ]
    analytical_void_vol = float(sum(v.analytical_volume() for v in finite_voids))

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.open(str(path))

        ntags, coords_flat, _ = gmsh.model.mesh.getNodes()
        num_nodes = int(len(ntags))
        ntags_arr = np.asarray(ntags, dtype=np.int64)
        coords_arr = np.asarray(coords_flat, dtype=np.float64).reshape(-1, 3)
        order = np.argsort(ntags_arr)
        ntags_sorted = ntags_arr[order]
        coords_sorted = coords_arr[order]
        coord_map = {int(nt): coords_sorted[i] for i, nt in enumerate(ntags_sorted)}

        raw_phys = gmsh.model.getPhysicalGroups()
        physical_groups = tuple(
            (int(d), gmsh.model.getPhysicalName(d, t)) for d, t in raw_phys
        )

        ent_to_pg: Dict[Tuple[int, int], Set[str]] = {}
        for d, t in raw_phys:
            nm = gmsh.model.getPhysicalName(d, t)
            for et in gmsh.model.getEntitiesForPhysicalGroup(d, t):
                ent_to_pg.setdefault((int(d), int(et)), set()).add(nm)

        phase_tet_chunks: Dict[str, List[np.ndarray]] = {}
        coh_wedges: List[np.ndarray] = []
        delam_lower_tris: List[np.ndarray] = []
        delam_upper_tris: List[np.ndarray] = []

        for _, vtag in gmsh.model.getEntities(3):
            pgs = sorted(ent_to_pg.get((3, int(vtag)), set()))
            etypes, _, enodes_list = gmsh.model.mesh.getElements(3, int(vtag))
            for et, en in zip(etypes, enodes_list):
                iet = int(et)
                if len(en) == 0:
                    continue
                if iet == 6 and any(p.startswith("Cohesive_") for p in pgs):
                    coh_wedges.append(np.asarray(en, dtype=np.int64).reshape(-1, 6))
                elif iet == 4:
                    gname = pgs[0] if pgs else "Unassigned"
                    raw = np.asarray(en, dtype=np.int64).reshape(-1, 4)
                    phase_tet_chunks.setdefault(gname, []).append(
                        np.searchsorted(ntags_sorted, raw)
                    )

        for _, stag in gmsh.model.getEntities(2):
            pgs = ent_to_pg.get((2, int(stag)), set())
            if "Delamination_Lower" not in pgs and "Delamination_Upper" not in pgs:
                continue
            etypes, _, enodes_list = gmsh.model.mesh.getElements(2, int(stag))
            for et, en in zip(etypes, enodes_list):
                if int(et) == 2 and len(en) > 0:
                    tris = np.asarray(en, dtype=np.int64).reshape(-1, 3)
                    if "Delamination_Lower" in pgs:
                        delam_lower_tris.append(tris)
                    if "Delamination_Upper" in pgs:
                        delam_upper_tris.append(tris)
    finally:
        if gmsh.isInitialized():
            gmsh.finalize()

    # 1. Bulk volumes & inversions
    phase_volumes: Dict[str, float] = {}
    all_tets_list: List[np.ndarray] = []
    all_vols_list: List[np.ndarray] = []
    for gname in sorted(phase_tet_chunks.keys()):
        tets = np.vstack(phase_tet_chunks[gname])
        vols = _signed_tet_volumes(coords_sorted, tets)
        phase_volumes[gname] = float(np.sum(vols))
        all_tets_list.append(tets)
        all_vols_list.append(vols)

    all_tets = np.vstack(all_tets_list) if all_tets_list else np.empty((0, 4), dtype=np.int64)
    all_vols = np.concatenate(all_vols_list) if all_vols_list else np.empty((0,), dtype=np.float64)
    num_bulk = int(len(all_tets))
    inverted_count = int(np.sum(all_vols <= 0.0)) if num_bulk > 0 else 0
    min_bulk_vol = float(np.min(all_vols)) if num_bulk > 0 else 0.0
    total_bulk_vol = float(np.sum(all_vols)) if num_bulk > 0 else 0.0

    # 2. Finite-thickness void volume check
    dom_vol = float(domain.volume)
    sub_void_vol = max(0.0, dom_vol - total_bulk_vol) if finite_voids else 0.0
    if analytical_void_vol > 0.0:
        void_rel_err = abs(sub_void_vol - analytical_void_vol) / analytical_void_vol
    else:
        void_rel_err = 0.0

    # 3. Cohesive wedge6 zero-thickness check
    all_coh = np.vstack(coh_wedges) if coh_wedges else np.empty((0, 6), dtype=np.int64)
    coh_count = int(len(all_coh))
    max_coh_zt_err = 0.0
    for row in all_coh:
        for k in range(3):
            d = float(np.linalg.norm(coord_map[int(row[k])] - coord_map[int(row[k + 3])]))
            if d > max_coh_zt_err:
                max_coh_zt_err = d

    # 4. Zero-thickness delamination checks
    lower_arr = np.vstack(delam_lower_tris) if delam_lower_tris else np.empty((0, 3), dtype=np.int64)
    upper_arr = np.vstack(delam_upper_tris) if delam_upper_tris else np.empty((0, 3), dtype=np.int64)
    delam_lower_n = int(len(lower_arr))
    delam_upper_n = int(len(upper_arr))

    unshared_interior = 0
    shared_interior = 0
    max_delam_gap = 0.0
    outside_shared = 0
    outside_unshared = 0

    if zero_voids:
        lower_nodes = {int(n) for n in lower_arr.ravel()}
        upper_nodes = {int(n) for n in upper_arr.ravel()}
        z_tol = max(extent * 1e-4, 1e-9)

        # Nodes strictly inside a crack patch (away from perimeter by > 1e-4 * min_axis)
        lower_only = lower_nodes - upper_nodes
        upper_only = upper_nodes - lower_nodes
        shared_lu = lower_nodes & upper_nodes

        if lower_only and upper_only:
            lo_pts = np.array([coord_map[n] for n in sorted(lower_only)], dtype=np.float64)
            up_pts = np.array([coord_map[n] for n in sorted(upper_only)], dtype=np.float64)
            d_lu, _ = KDTree(up_pts).query(lo_pts, k=1)
            d_ul, _ = KDTree(lo_pts).query(up_pts, k=1)
            max_delam_gap = max(float(np.max(d_lu)), float(np.max(d_ul)))
            unshared_interior = len(lower_only)
        else:
            unshared_interior = 0

        # Check if any node strictly inside the crack patch remained mistakenly shared
        for nid in shared_lu:
            pt = coord_map[nid]
            for vspec in zero_voids:
                z_d = laminate.delamination_z_planes[vspec.interface_index]
                if abs(float(pt[2]) - z_d) <= z_tol:
                    # Strictly inside (shrunk tolerance -1e-2)
                    if bool(vspec.contains_xy(pt[:2], lx=lx, ly=ly, periodic_xy=True, tol=-2e-2)):
                        shared_interior += 1
                        break

        # When cohesive_delamination=False, verify delamination-plane facets OUTSIDE crack patches stay tied (count == 2)
        if not cohesive_delamination and num_bulk > 0:
            all_faces = np.vstack(
                (
                    all_tets[:, [0, 1, 2]],
                    all_tets[:, [0, 1, 3]],
                    all_tets[:, [0, 2, 3]],
                    all_tets[:, [1, 2, 3]],
                )
            )
            all_faces = np.sort(all_faces, axis=1)
            uniq_f, f_counts = np.unique(all_faces, axis=0, return_counts=True)
            f_z0 = coords_sorted[uniq_f[:, 0], 2]
            f_z1 = coords_sorted[uniq_f[:, 1], 2]
            f_z2 = coords_sorted[uniq_f[:, 2], 2]
            f_cent = (
                coords_sorted[uniq_f[:, 0]]
                + coords_sorted[uniq_f[:, 1]]
                + coords_sorted[uniq_f[:, 2]]
            ) / 3.0

            target_zs = {laminate.delamination_z_planes[v.interface_index] for v in zero_voids}
            for z_d in target_zs:
                on_plane = (
                    (np.abs(f_z0 - z_d) <= z_tol)
                    & (np.abs(f_z1 - z_d) <= z_tol)
                    & (np.abs(f_z2 - z_d) <= z_tol)
                )
                for idx in np.flatnonzero(on_plane):
                    c_xy = f_cent[idx, :2]
                    in_patch = any(
                        bool(v.contains_xy(c_xy, lx=lx, ly=ly, periodic_xy=True, tol=1e-5))
                        for v in zero_voids
                        if abs(laminate.delamination_z_planes[v.interface_index] - z_d) <= z_tol
                    )
                    if not in_patch:
                        if f_counts[idx] == 2:
                            outside_shared += 1
                        else:
                            outside_unshared += 1

    # 5. Bidirectional KDTree periodic node matching on exterior domain faces
    periodic_max_disc: Dict[str, float] = {}
    if check_periodicity and any(domain.periodic_axes):
        periodicity_checked = True
        periodicity_passed = True
        face_tol = max(extent * 1e-5, 1e-12)
        for ax, ax_name in enumerate(("x", "y", "z")):
            if not domain.periodic_axes[ax]:
                continue
            lo_c = float(domain.origin[ax])
            hi_c = float(domain.max_corner[ax])
            shift = np.zeros(3, dtype=np.float64)
            shift[ax] = float(domain.dims[ax])

            pts_lo = coords_sorted[np.abs(coords_sorted[:, ax] - lo_c) <= face_tol]
            pts_hi = coords_sorted[np.abs(coords_sorted[:, ax] - hi_c) <= face_tol]
            if len(pts_lo) == 0 or len(pts_hi) == 0:
                periodic_max_disc[ax_name] = math.inf
                periodicity_passed = False
                continue

            d_fwd, _ = KDTree(pts_hi).query(pts_lo + shift, k=1)
            d_bwd, _ = KDTree(pts_lo).query(pts_hi - shift, k=1)
            max_d = max(float(np.max(d_fwd)), float(np.max(d_bwd)))
            periodic_max_disc[ax_name] = max_d
            if len(pts_lo) != len(pts_hi) or max_d > per_tol:
                periodicity_passed = False
    else:
        periodicity_checked = False
        periodicity_passed = True

    # Overall pass verdict
    coh_ok = (coh_count > 0 and max_coh_zt_err <= zt_tol) if cohesive_delamination else True
    delam_ok = True
    if zero_voids:
        delam_ok = bool(
            delam_lower_n > 0
            and delam_lower_n == delam_upper_n
            and unshared_interior > 0
            and shared_interior == 0
            and max_delam_gap <= zt_tol
            and (outside_unshared == 0 if not cohesive_delamination else True)
        )
    void_ok = (void_rel_err <= void_volume_rel_tol) if finite_voids else (
        abs(total_bulk_vol - dom_vol) / dom_vol <= 1e-2
    )
    passed = bool(
        num_bulk > 0
        and inverted_count == 0
        and min_bulk_vol > 0.0
        and coh_ok
        and delam_ok
        and void_ok
        and (periodicity_passed if periodicity_checked else True)
    )

    return LaminateMeshVerificationReport(
        passed=passed,
        num_nodes=num_nodes,
        num_bulk_elements=num_bulk,
        inverted_bulk_count=inverted_count,
        min_bulk_volume=min_bulk_vol,
        phase_volumes=phase_volumes,
        total_bulk_volume=total_bulk_vol,
        subtracted_void_volume=sub_void_vol,
        analytical_void_volume=analytical_void_vol,
        void_volume_rel_error=void_rel_err,
        cohesive_element_count=coh_count,
        max_cohesive_zero_thickness_error=max_coh_zt_err,
        delamination_lower_faces=delam_lower_n,
        delamination_upper_faces=delam_upper_n,
        delamination_unshared_interior_nodes=unshared_interior,
        delamination_shared_interior_nodes=shared_interior,
        max_delamination_node_gap=max_delam_gap,
        outside_delam_shared_facets=outside_shared,
        outside_delam_unshared_facets=outside_unshared,
        periodicity_checked=periodicity_checked,
        periodicity_passed=periodicity_passed,
        periodic_max_discrepancies=periodic_max_disc,
        physical_groups=physical_groups,
    )
