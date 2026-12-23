"""Conforming 3D volume meshing for swept and twisted non-circular fibers.

Subclasses :class:`~fiber_matrix.meshing.gmsh_mesher_3d_packing._BasePackingMesher3D`
using only its frozen ``_run_meshing_pipeline`` interface to generate watertight,
conforming tetrahedral 3D meshes for :class:`~fiber_matrix.models.shaped_fiber_3d.SweptShapedFiber3D`
packings with optional axial twist, anisotropic beam curvature, hollow lumens,
and periodic boundaries.
"""

from __future__ import annotations

from collections.abc import Sequence
import math
from typing import List, Optional, Tuple

import numpy as np

try:
    import gmsh

    _gmsh_import_error: Optional[BaseException] = None
except (ImportError, OSError) as exc:  # pragma: no cover - environment dependent
    gmsh = None
    _gmsh_import_error = exc

from fiber_matrix.meshing.gmsh_mesher_3d_packing import (
    Mesh3DResult,
    _BasePackingMesher3D,
)
from fiber_matrix.meshing.mesh_controls import MeshControls
from fiber_matrix.models.boundary_3d import BoxDomain3D
from fiber_matrix.models.rigid_particle_3d import RigidNURBSParticle3D
from fiber_matrix.models.shaped_fiber_3d import SweptShapedFiber3D


def _validate_z_periodic_twist(fiber: SweptShapedFiber3D) -> None:
    """Validate that a continuous z-periodic swept fiber's total_twist matches cross-section symmetry."""
    m = int(fiber.section.rotational_symmetry_order)
    if m == 0:
        # Continuous SO(2) symmetry (e.g., circular hollow tube): any twist is compatible
        return
    period = 2.0 * math.pi / float(m)
    ratio = fiber.total_twist / period
    nearest = round(ratio)
    if abs(ratio - nearest) > 1e-6:
        raise ValueError(
            f"Continuous swept fiber {fiber.index} on a z-periodic domain has "
            f"total_twist={fiber.total_twist:.6g} rad, which is incompatible with "
            f"{fiber.section.family} cross-section symmetry period 2*pi/{m} "
            f"({period:.6g} rad). Use an integer multiple of the symmetry period "
            f"or use FINITE z-boundaries."
        )


def _build_loft_solid_from_stations(
    local_2d_pts: np.ndarray,
    centers_norm: np.ndarray,
    U: np.ndarray,
    V: np.ndarray,
    scale_factor: float,
    *,
    sharp_polygon: bool,
    fiber_index: int,
    symmetry_arcs: int = 1,
) -> Tuple[int, int]:
    """Build one watertight 3D OCC loft solid via ``addThruSections`` along station frames.

    When ``symmetry_arcs >= 2`` (for smooth ``m``-fold rotationally symmetric sections
    under fractional-turn z-periodic twist), the contour is split into ``m`` equal
    interpolating C2 spline arcs so the ``m`` OCC seam vertices form an ``m``-fold
    symmetric set that matches identically across ``z = 0`` and ``z = L_z``.
    """
    wire_tags: List[int] = []
    curve_tags: List[int] = []
    pt_tags_all: List[int] = []

    local_scaled = local_2d_pts * float(scale_factor)
    lx = local_scaled[:, 0:1]
    ly = local_scaled[:, 1:2]
    n_pts = local_scaled.shape[0]
    use_sym_arcs = (not sharp_polygon) and int(symmetry_arcs) >= 2 and (n_pts % int(symmetry_arcs) == 0)
    m_arcs = int(symmetry_arcs) if use_sym_arcs else 1
    k_per_arc = n_pts // m_arcs if use_sym_arcs else n_pts

    for c_pt, u_vec, v_vec in zip(centers_norm, U, V):
        pts_3d = (
            c_pt[np.newaxis, :]
            + lx * u_vec[np.newaxis, :]
            + ly * v_vec[np.newaxis, :]
        )
        st_pts = [
            gmsh.model.occ.addPoint(float(p[0]), float(p[1]), float(p[2]))
            for p in pts_3d
        ]
        pt_tags_all.extend(st_pts)

        if sharp_polygon:
            n = len(st_pts)
            st_curves = [
                int(gmsh.model.occ.addLine(st_pts[i], st_pts[(i + 1) % n]))
                for i in range(n)
            ]
        elif use_sym_arcs:
            st_curves = []
            for r in range(m_arcs):
                i0 = r * k_per_arc
                seg_pts = [st_pts[(i0 + j) % n_pts] for j in range(k_per_arc + 1)]
                st_curves.append(int(gmsh.model.occ.addSpline(seg_pts)))
        else:
            c_tag = int(gmsh.model.occ.addBSpline(st_pts + [st_pts[0]], degree=3))
            st_curves = [c_tag]

        curve_tags.extend(st_curves)
        w_tag = int(gmsh.model.occ.addWire(st_curves))
        wire_tags.append(w_tag)

    loft_out = gmsh.model.occ.addThruSections(
        wire_tags, makeSolid=True, makeRuled=False
    )
    loft_vols = [dt for dt in loft_out if dt[0] == 3]
    if not loft_vols:
        raise RuntimeError(
            f"OCC addThruSections did not return a 3D solid for swept fiber {fiber_index}."
        )
    solid_dt = (3, int(loft_vols[0][1]))

    # Remove temporary construction wires, curves, and points
    helpers = (
        [(1, w) for w in wire_tags]
        + [(1, c) for c in curve_tags]
        + [(0, p) for p in pt_tags_all]
    )
    gmsh.model.occ.remove(helpers, recursive=True)

    # Ensure strictly positive solid volume (heal orientation if needed)
    mass = float(gmsh.model.occ.getMass(3, solid_dt[1]))
    if mass <= 0.0:
        healed = gmsh.model.occ.healShapes([solid_dt], sewFaces=True, makeSolids=True)
        healed_3d = [dt for dt in healed if dt[0] == 3]
        if healed_3d:
            solid_dt = (3, int(healed_3d[0][1]))
            mass = float(gmsh.model.occ.getMass(3, solid_dt[1]))
        if mass <= 0.0:
            raise RuntimeError(
                f"OCC loft solid for swept fiber {fiber_index} has non-positive volume ({mass:.3e})."
            )
    return solid_dt


class SweptShapedFiberMesher3D(_BasePackingMesher3D):
    """Conforming 3D tetrahedral volume mesher for :class:`SweptShapedFiber3D` collections."""

    def __init__(self, mesh_name: str = "SweptShapedFiberRVE3D") -> None:
        super().__init__(mesh_name=mesh_name)

    def create_mesh(
        self,
        fibers: Sequence[SweptShapedFiber3D],
        domain: BoxDomain3D,
        *,
        mesh_size_factor: Optional[float] = None,
        centerline_samples: Optional[int] = None,
        hollow_lumen_mode: str = "void",
        visualize_gui: bool = False,
        check_periodicity: bool = False,
        surface_groups: bool = False,
        composite_surface_groups: bool = False,
        anchor_node_groups: bool = False,
        interface_group: bool = False,
        uniform_mesh: bool = True,
        fiber_mesh_size: Optional[float] = None,
        matrix_mesh_size: Optional[float] = None,
        boundary_mesh_size: Optional[float] = None,
        interface_refinement_distance: Optional[float] = None,
        boundary_refinement_distance: Optional[float] = None,
        inclusion_group_name: str = "Fibers",
        voids: Optional[Sequence[RigidNURBSParticle3D]] = None,
        void_surface_group: bool = False,
        void_mesh_size: Optional[float] = None,
        mirror_across_symmetric: bool = False,
        prune_floating_islands: bool = True,
        verbose: bool = False,
        mesh_controls: Optional[MeshControls] = None,
    ) -> Mesh3DResult:
        """Generate a watertight conforming 3D tetrahedral mesh for swept/twisted shaped fibers."""
        if hollow_lumen_mode not in ("void", "matrix"):
            raise ValueError(
                f"hollow_lumen_mode must be 'void' or 'matrix', got {hollow_lumen_mode!r}."
            )
        if centerline_samples is not None:
            if isinstance(centerline_samples, bool) or not isinstance(
                centerline_samples, (int, np.integer)
            ):
                raise ValueError(
                    f"centerline_samples must be an integer >= 2, got {centerline_samples!r}."
                )
            if int(centerline_samples) < 2:
                raise ValueError(
                    f"centerline_samples must be >= 2, got {centerline_samples}."
                )

        fiber_list = list(fibers)
        for fib in fiber_list:
            if not isinstance(fib, SweptShapedFiber3D):
                raise ValueError(
                    "All elements of fibers must be SweptShapedFiber3D instances, "
                    f"got {type(fib).__name__}."
                )
            kr = float(fib.bounding_radius * fib.max_curvature())
            if kr >= 0.95:
                raise ValueError(
                    f"Swept fiber {fib.index} has locally self-intersecting geometry: "
                    f"bounding_radius * max_curvature = {kr:.4f} >= 0.95."
                )
            if fib.continuous and domain.periodic_axes[2]:
                _validate_z_periodic_twist(fib)

        void_list = list(voids) if voids is not None else []
        for vd in void_list:
            if not isinstance(vd, RigidNURBSParticle3D):
                raise ValueError(
                    "All elements of voids must be RigidNURBSVoid3D or RigidNURBSParticle3D "
                    f"instances, got {type(vd).__name__}."
                )

        has_hollow_voids = hollow_lumen_mode == "void" and any(
            f.section.is_hollow for f in fiber_list
        )
        avg_radius = (
            float(np.mean([f.section.inscribed_radius for f in fiber_list]))
            if fiber_list
            else None
        )
        avg_void_radius: Optional[float] = None
        void_radii_pool: List[float] = [
            v.shape.compute_shape_metrics().equivalent_radius for v in void_list
        ]
        if has_hollow_voids:
            for f in fiber_list:
                if f.section.is_hollow and f.section.inner_area > 0.0:
                    void_radii_pool.append(math.sqrt(f.section.inner_area / math.pi))
        if void_radii_pool:
            avg_void_radius = float(np.mean(void_radii_pool))

        lumen_void_solids: List[Tuple[int, int]] = []

        def _build_solids(
            dom: BoxDomain3D, scale_factor: float
        ) -> List[Tuple[int, int]]:
            lumen_void_solids.clear()
            inc_vols, lum_vols = self._build_swept_fiber_solids(
                fiber_list,
                dom,
                scale_factor,
                centerline_samples=centerline_samples,
                hollow_lumen_mode=hollow_lumen_mode,
            )
            lumen_void_solids.extend(lum_vols)
            return inc_vols

        def _build_voids(
            dom: BoxDomain3D, scale_factor: float
        ) -> List[Tuple[int, int]]:
            all_voids = list(lumen_void_solids)
            if void_list:
                all_voids.extend(
                    self._build_nurbs_body_solids(
                        void_list,
                        dom,
                        scale_factor,
                        mirror_across_symmetric=mirror_across_symmetric,
                    )
                )
            return all_voids

        use_void_builder = bool(void_list) or has_hollow_voids
        return self._run_meshing_pipeline(
            domain=domain,
            build_inclusion_solids=_build_solids,
            avg_inclusion_radius=avg_radius,
            mesh_size_factor=mesh_size_factor,
            visualize_gui=visualize_gui,
            check_periodicity=check_periodicity,
            surface_groups=surface_groups,
            composite_surface_groups=composite_surface_groups,
            anchor_node_groups=anchor_node_groups,
            interface_group=interface_group,
            uniform_mesh=uniform_mesh,
            inclusion_mesh_size=fiber_mesh_size,
            inclusion_mesh_size_name="fiber_mesh_size",
            matrix_mesh_size=matrix_mesh_size,
            boundary_mesh_size=boundary_mesh_size,
            interface_refinement_distance=interface_refinement_distance,
            boundary_refinement_distance=boundary_refinement_distance,
            inclusion_group_name=inclusion_group_name,
            verbose=verbose,
            build_void_solids=_build_voids if use_void_builder else None,
            avg_void_radius=avg_void_radius,
            void_surface_group=void_surface_group,
            void_mesh_size=void_mesh_size,
            prune_floating_islands=prune_floating_islands,
            mesh_controls=mesh_controls,
        )

    def _build_swept_fiber_solids(
        self,
        fibers: Sequence[SweptShapedFiber3D],
        domain: BoxDomain3D,
        scale_factor: float,
        *,
        centerline_samples: Optional[int],
        hollow_lumen_mode: str,
    ) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        """Construct normalized OCC loft solids for all swept fibers and periodic images."""
        inclusion_vols: List[Tuple[int, int]] = []
        lumen_void_vols: List[Tuple[int, int]] = []

        for fib in fibers:
            wrapped_mid = domain.wrap_point(fib.midpoint)
            base_shift = wrapped_mid - fib.midpoint

            base_stations = (
                int(centerline_samples)
                if centerline_samples is not None
                else max(int(fib.beam.num_elements) + 1, 11)
            )
            twist_stations = int(math.ceil(abs(fib.total_twist) / (math.pi / 8.0))) + 1
            n_stations = max(base_stations, twist_stations)

            br = fib.bounding_radius
            if fib.continuous:
                z_periodic = bool(domain.periodic_axes[2])
                ends_base = (
                    fib.get_centerline_points(np.array([0.0, fib.length], dtype=np.float64))
                    + base_shift[np.newaxis, :]
                )
                end_tans = fib.get_centerline_tangents(
                    np.array([0.0, fib.length], dtype=np.float64)
                )
                min_tz = min(
                    abs(float(end_tans[0, 2])),
                    abs(float(end_tans[1, 2])),
                    abs(float(fib.direction[2])),
                )
                safe_tz = max(min_tz, 0.1)
                z_shortfall = max(
                    0.0,
                    float(ends_base[0, 2]) - float(domain.origin[2]),
                    float(domain.max_corner[2]) - float(ends_base[1, 2]),
                )
                tilt_pad = br * math.sqrt(max(0.0, 1.0 - min_tz * min_tz)) / safe_tz
                pad_s = tilt_pad + (z_shortfall / safe_tz) + 0.75 * br
                if z_periodic:
                    pad_s = min(pad_s, 0.45 * fib.length)
                pts_ext, U_ext, V_ext, _ = fib.get_extended_centerline_and_frames(
                    pad_s, n_stations, z_periodic=z_periodic, apply_twist=True
                )
                pts_world = pts_ext + base_shift[np.newaxis, :]
                aabb_min = pts_world.min(axis=0) - br
                aabb_max = pts_world.max(axis=0) + br
                raw_shifts = domain.get_relevant_periodic_shifts(
                    aabb_min,
                    aabb_max,
                    margin=0.05 * br,
                    include_zero=True,
                    max_image=None,
                )
                z_eps = 1e-12 * float(domain.dims[2])
                shifts = [sh for sh in raw_shifts if abs(float(sh[2])) <= z_eps]
            else:
                aabb_min, aabb_max = fib.get_aabb(shift=base_shift)
                shifts = domain.get_relevant_periodic_shifts(
                    aabb_min,
                    aabb_max,
                    margin=0.05 * br,
                    include_zero=True,
                )
                pts_local, U_ext, V_ext, _ = fib.get_extended_centerline_and_frames(
                    0.0, n_stations, z_periodic=False, apply_twist=True
                )
                pts_world = pts_local + base_shift[np.newaxis, :]

            if not shifts:
                continue

            pts_norm = (pts_world - domain.origin[np.newaxis, :]) * scale_factor
            sec = fib.section

            # For continuous z-periodic smooth fibers with fractional-turn symmetry-compatible
            # twist (e.g. pi on 2-fold ellipse or 2*pi/3 on 3-fold trilobal), split the
            # cross-section wire into m equal symmetric spline arcs so OCC seam vertices
            # match identically across z=0 and z=Lz.
            m_sym = int(sec.rotational_symmetry_order)
            full_turns = fib.total_twist / (2.0 * math.pi)
            is_fractional_turn = abs(full_turns - round(full_turns)) > 1e-6
            use_sym_arcs = (
                fib.continuous
                and bool(domain.periodic_axes[2])
                and (not sec.is_polygonal)
                and m_sym >= 2
                and is_fractional_turn
            )
            sym_arcs = m_sym if use_sym_arcs else 1

            if sec.is_polygonal and sec.outer_vertices is not None:
                outer_local = sec.outer_vertices
            elif use_sym_arcs:
                k_per_arc = max(8, int(math.ceil(36 / float(m_sym))))
                outer_local = sec.sample_polygon(m_sym * k_per_arc)
            else:
                outer_local = sec.outer_control_points

            outer_dt = _build_loft_solid_from_stations(
                outer_local,
                pts_norm,
                U_ext,
                V_ext,
                scale_factor,
                sharp_polygon=sec.is_polygonal,
                fiber_index=fib.index,
                symmetry_arcs=sym_arcs,
            )

            inner_void_base: Optional[Tuple[int, int]] = None
            if sec.is_hollow:
                inner_is_sharp = bool(sec.is_polygonal and sec.inner_vertices is not None)
                inner_use_sym_arcs = (
                    fib.continuous
                    and bool(domain.periodic_axes[2])
                    and (not inner_is_sharp)
                    and m_sym >= 2
                    and is_fractional_turn
                )
                inner_sym_arcs = m_sym if inner_use_sym_arcs else 1
                if inner_is_sharp:
                    inner_local = sec.inner_vertices
                elif inner_use_sym_arcs:
                    k_per_arc = max(8, int(math.ceil(36 / float(m_sym))))
                    inner_local = sec.sample_inner_polygon(m_sym * k_per_arc)
                else:
                    inner_local = sec.inner_control_points
                assert inner_local is not None
                inner_dt = _build_loft_solid_from_stations(
                    inner_local,
                    pts_norm,
                    U_ext,
                    V_ext,
                    scale_factor,
                    sharp_polygon=inner_is_sharp,
                    fiber_index=fib.index,
                    symmetry_arcs=inner_sym_arcs,
                )
                cut_out, _ = gmsh.model.occ.cut(
                    [outer_dt],
                    [inner_dt],
                    removeObject=True,
                    removeTool=(hollow_lumen_mode == "matrix"),
                )
                cut_3d = [dt for dt in cut_out if dt[0] == 3]
                if not cut_3d:
                    raise RuntimeError(
                        f"Hollow tube boolean cut failed for swept fiber {fib.index}."
                    )
                base_dt = (3, int(cut_3d[0][1]))
                if hollow_lumen_mode == "void":
                    inner_void_base = inner_dt
            else:
                base_dt = outer_dt

            # Tile base_dt (and optional inner_void_base) across all relevant periodic shifts
            has_zero = False
            for sh in shifts:
                if float(np.linalg.norm(sh)) <= 1e-15:
                    has_zero = True
                    continue
                delta = sh * scale_factor
                copied = gmsh.model.occ.copy([base_dt])
                gmsh.model.occ.translate(
                    copied, float(delta[0]), float(delta[1]), float(delta[2])
                )
                inclusion_vols.extend(dt for dt in copied if dt[0] == 3)

                if inner_void_base is not None:
                    copied_v = gmsh.model.occ.copy([inner_void_base])
                    gmsh.model.occ.translate(
                        copied_v, float(delta[0]), float(delta[1]), float(delta[2])
                    )
                    lumen_void_vols.extend(dt for dt in copied_v if dt[0] == 3)

            if has_zero:
                inclusion_vols.append(base_dt)
                if inner_void_base is not None:
                    lumen_void_vols.append(inner_void_base)
            else:
                gmsh.model.occ.remove([base_dt], recursive=True)
                if inner_void_base is not None:
                    gmsh.model.occ.remove([inner_void_base], recursive=True)

        return inclusion_vols, lumen_void_vols
