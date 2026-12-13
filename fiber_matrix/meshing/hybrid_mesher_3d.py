"""Conforming 3D volume meshing for multi-phase hybrid RVEs (fibers + particles + voids).

Builds OpenCASCADE solids for :class:`DeformableCylinder3D` fibers,
:class:`RigidNURBSParticle3D` secondary particles, and optional
:class:`RigidNURBSVoid3D` voids in normalized ``[0, 1]^3`` coordinates, clips
them to the domain box, runs a single unified OCC fragmentation, removes void
volumes, assigns distinct dim-3 physical groups (``"Matrix"``, ``"Fibers"``,
``"Particles"``, plus optional ``"VoidSurface"``), enforces 3D periodic surface
matching, and exports ASCII ``.msh`` and ``.vtk`` files.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from scipy.spatial import KDTree

from fiber_matrix.meshing.gmsh_mesher_3d_packing import (
    _AXIS_NAMES,
    _SIDE_SPECS,
    DeformableCylinderMesher3D,
    _SurfaceInfo,
    _check_gmsh,
    _exact_surface_geometry,
    _extract_material_boundary_faces,
    _rescale_msh_periodic_section,
    _rows_to_view,
    _signed_tet_volumes,
    _surface_on_plane_from_bounds,
    _validate_domain,
    _validate_positive_finite,
)
from fiber_matrix.models.boundary import BoundaryType
from fiber_matrix.models.boundary_3d import BoxDomain3D
from fiber_matrix.models.cylinder_3d import DeformableCylinder3D
from fiber_matrix.models.rigid_particle_3d import RigidNURBSParticle3D

try:
    import gmsh
except (ImportError, OSError):  # pragma: no cover
    gmsh = None


# ---------------------------------------------------------------------------
# Result & Verification Report Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HybridMesh3DResult:
    """Summary returned after generating a multi-phase hybrid 3D volume mesh.

    Fully compatible with :class:`Mesh3DResult` field names while reporting
    distinct fiber and particle phase volumes and volume fractions.
    """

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
    fiber_volume: float = 0.0
    particle_volume: float = 0.0
    fiber_vf: float = 0.0
    particle_vf: float = 0.0
    num_matrix_elements: int = 0
    num_fiber_elements: int = 0
    num_particle_elements: int = 0


@dataclass(frozen=True)
class HybridMesh3DQualityReport:
    """Independent quality, multi-phase conformance, and periodicity report."""

    passed: bool
    num_nodes: int
    num_elements: int
    num_matrix_elements: int
    num_fiber_elements: int
    num_particle_elements: int
    unassigned_3d_elements: int
    min_element_volume: float
    max_element_volume: float
    inverted_element_count: int
    matrix_volume: float
    fiber_volume: float
    particle_volume: float
    total_volume: float
    void_volume: float
    void_volume_fraction: float
    fiber_vf: float
    particle_vf: float
    matrix_vf: float
    conformal_interface: bool
    shared_interface_face_count: int
    non_conformal_internal_face_count: int
    void_surface_face_count: int
    physical_groups: Tuple[Tuple[int, str], ...]
    periodicity_checked: bool
    periodicity_passed: bool
    periodic_max_discrepancies: Dict[str, float]
    phase_volumes: Dict[str, float] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Hybrid 3D Mesher
# ---------------------------------------------------------------------------


class HybridMesher3D(DeformableCylinderMesher3D):
    """Conforming 3D volume mesher for hybrid fiber + particle + void RVEs."""

    def __init__(self, mesh_name: str = "HybridRVE3D") -> None:
        super().__init__(mesh_name=mesh_name)

    def create_mesh(
        self,
        cylinders: Sequence[DeformableCylinder3D],
        particles: Sequence[RigidNURBSParticle3D],
        domain: BoxDomain3D,
        *,
        voids: Optional[Sequence[RigidNURBSParticle3D]] = None,
        mesh_size_factor: Optional[float] = None,
        centerline_samples: Optional[int] = None,
        visualize_gui: bool = False,
        check_periodicity: bool = False,
        surface_groups: bool = False,
        composite_surface_groups: bool = False,
        anchor_node_groups: bool = False,
        interface_group: bool = False,
        void_surface_group: bool = False,
        uniform_mesh: bool = True,
        inclusion_mesh_size: Optional[float] = None,
        void_mesh_size: Optional[float] = None,
        matrix_mesh_size: Optional[float] = None,
        boundary_mesh_size: Optional[float] = None,
        interface_refinement_distance: Optional[float] = None,
        boundary_refinement_distance: Optional[float] = None,
        mirror_across_symmetric: bool = False,
        prune_floating_islands: bool = True,
        verbose: bool = False,
    ) -> HybridMesh3DResult:
        """Generate a conforming multi-phase 3D tetrahedral mesh with distinct physical groups."""
        _check_gmsh()
        _validate_domain(domain)

        if centerline_samples is not None:
            if (
                isinstance(centerline_samples, bool)
                or not isinstance(centerline_samples, (int, np.integer))
                or int(centerline_samples) < 2
            ):
                raise ValueError(
                    f"centerline_samples must be an integer >= 2, got {centerline_samples!r}."
                )

        cyl_list = list(cylinders)
        for cyl in cyl_list:
            if not isinstance(cyl, DeformableCylinder3D):
                raise ValueError(
                    f"All cylinders must be DeformableCylinder3D, got {type(cyl).__name__}."
                )
            kr = float(cyl.radius * cyl.max_curvature())
            if kr >= 0.95:
                raise ValueError(
                    f"Cylinder {cyl.index} has locally self-intersecting tube geometry: "
                    f"radius * max_curvature = {kr:.4f} >= 0.95."
                )

        part_list = list(particles)
        for part in part_list:
            if not isinstance(part, RigidNURBSParticle3D):
                raise ValueError(
                    f"All particles must be RigidNURBSParticle3D, got {type(part).__name__}."
                )

        void_list = list(voids) if voids is not None else []
        for vd in void_list:
            if not isinstance(vd, RigidNURBSParticle3D):
                raise ValueError(
                    f"All voids must be RigidNURBSVoid3D or RigidNURBSParticle3D, "
                    f"got {type(vd).__name__}."
                )

        msf = _validate_positive_finite(mesh_size_factor, "mesh_size_factor")
        inc_ms = _validate_positive_finite(inclusion_mesh_size, "inclusion_mesh_size")
        void_ms = _validate_positive_finite(void_mesh_size, "void_mesh_size")
        mat_ms = _validate_positive_finite(matrix_mesh_size, "matrix_mesh_size")
        bnd_ms = _validate_positive_finite(boundary_mesh_size, "boundary_mesh_size")
        iface_dist = _validate_positive_finite(
            interface_refinement_distance, "interface_refinement_distance"
        )
        bnd_dist = _validate_positive_finite(
            boundary_refinement_distance, "boundary_refinement_distance"
        )

        # Characteristic feature radius for automatic mesh sizing
        feature_radii: List[float] = [float(c.radius) for c in cyl_list] + [
            float(p.shape.compute_shape_metrics().equivalent_radius) for p in part_list
        ]
        avg_inc_radius: Optional[float] = (
            float(np.min(feature_radii)) if feature_radii else None
        )
        avg_void_radius: Optional[float] = (
            float(
                np.mean(
                    [v.shape.compute_shape_metrics().equivalent_radius for v in void_list]
                )
            )
            if void_list
            else None
        )

        gmsh.initialize()
        try:
            gmsh.option.setNumber("General.Terminal", 1 if verbose else 0)
            gmsh.model.add(self.mesh_name)

            extent = float(np.linalg.norm(domain.dims))
            scale_factor = 1.0 / extent
            dims_scaled = domain.dims * scale_factor
            scaled_box_vol = float(np.prod(dims_scaled))

            # 1. Normalized domain box
            box_tag = gmsh.model.occ.addBox(
                0.0,
                0.0,
                0.0,
                float(dims_scaled[0]),
                float(dims_scaled[1]),
                float(dims_scaled[2]),
            )

            # 2. Build normalized OCC solids using frozen parent helpers
            fiber_vols = self._build_cylinder_solids(
                cyl_list, domain, scale_factor, centerline_samples
            )
            particle_vols = self._build_nurbs_body_solids(
                part_list, domain, scale_factor
            )
            void_vols = (
                self._build_nurbs_body_solids(
                    void_list,
                    domain,
                    scale_factor,
                    mirror_across_symmetric=mirror_across_symmetric,
                )
                if void_list
                else []
            )

            # 3. Clip each inclusion/void group to domain box and discard tiny slivers
            sliver_tol = 1e-12 * scaled_box_vol
            clipped_fibers, sliver_f = self._clip_solids_to_domain(
                fiber_vols, [(3, box_tag)], sliver_tol
            )
            clipped_particles, sliver_p = self._clip_solids_to_domain(
                particle_vols, [(3, box_tag)], sliver_tol
            )
            clipped_voids, sliver_v = self._clip_solids_to_domain(
                void_vols, [(3, box_tag)], sliver_tol
            )
            discarded_sliver_count = sliver_f + sliver_p + sliver_v

            # Trim voids by intact fibers and particles before General Fuse so voids
            # carve Matrix only and never create grazing internal slivers inside inclusions.
            solid_tools = clipped_fibers + clipped_particles
            if clipped_voids and solid_tools:
                clipped_voids, sliver_vcut = self._trim_voids_by_solids(
                    clipped_voids, solid_tools, sliver_tol
                )
                discarded_sliver_count += sliver_vcut

            # 4. Unified General Fuse fragmentation across box + fibers + particles + matrix-only voids
            n_fib = len(clipped_fibers)
            n_part = len(clipped_particles)
            all_tools = solid_tools + clipped_voids
            has_voids_cut = len(clipped_voids) > 0

            if all_tools:
                _, out_map = gmsh.model.occ.fragment([(3, box_tag)], all_tools)
                if not out_map:
                    raise RuntimeError(
                        "GMSH OCC fragment operation returned an empty entity map."
                    )
                box_vol_tags = {dt[1] for dt in out_map[0] if dt[0] == 3}
                raw_fiber_tags = {
                    dt[1]
                    for mapped in out_map[1 : 1 + n_fib]
                    for dt in mapped
                    if dt[0] == 3
                }
                raw_particle_tags = {
                    dt[1]
                    for mapped in out_map[1 + n_fib : 1 + n_fib + n_part]
                    for dt in mapped
                    if dt[0] == 3
                }
                raw_void_tags = {
                    dt[1]
                    for mapped in out_map[1 + n_fib + n_part :]
                    for dt in mapped
                    if dt[0] == 3
                }
                # Voids subtract ONLY from the Matrix — fibers and particles stay intact.
                void_vol_tags = raw_void_tags - raw_fiber_tags - raw_particle_tags

                # Filter degenerate slivers created by near-tangent cuts
                surviving = (box_vol_tags | raw_fiber_tags | raw_particle_tags) - void_vol_tags
                for vtag in list(surviving):
                    if abs(float(gmsh.model.occ.getMass(3, vtag))) <= sliver_tol:
                        void_vol_tags.add(vtag)
                        discarded_sliver_count += 1

                if void_vol_tags:
                    gmsh.model.occ.remove(
                        [(3, t) for t in sorted(void_vol_tags)], recursive=True
                    )

                # Strict disjoint material priority: Fibers > Particles > Matrix
                fiber_vol_tags = sorted(raw_fiber_tags - void_vol_tags)
                particle_vol_tags = sorted(
                    raw_particle_tags - raw_fiber_tags - void_vol_tags
                )
                matrix_vol_tags = sorted(
                    box_vol_tags - raw_fiber_tags - raw_particle_tags - void_vol_tags
                )
            else:
                matrix_vol_tags = [box_tag]
                fiber_vol_tags = []
                particle_vol_tags = []

            # 5. Synchronize and clean orphan entities / tiny floating islands after void cut
            gmsh.model.occ.synchronize()
            if has_voids_cut:
                combined_inc = sorted(set(fiber_vol_tags) | set(particle_vol_tags))
                matrix_vol_tags, surviving_inc = self._cleanup_after_void_cut(
                    matrix_vol_tags=matrix_vol_tags,
                    inclusion_vol_tags=combined_inc,
                    scaled_domain_vol=scaled_box_vol,
                    prune_floating_islands=prune_floating_islands,
                )
                surviving_inc_set = set(surviving_inc)
                fiber_vol_tags = [v for v in fiber_vol_tags if v in surviving_inc_set]
                particle_vol_tags = [v for v in particle_vol_tags if v in surviving_inc_set]

            norm_extent = 1.0
            norm_domain = BoxDomain3D(
                dims=dims_scaled,
                boundary_type=[b.type for b in domain.boundaries],
                origin=(0.0, 0.0, 0.0),
            )

            matrix_vol_set = set(matrix_vol_tags)
            fiber_vol_set = set(fiber_vol_tags)
            particle_vol_set = set(particle_vol_tags)
            all_inc_set = fiber_vol_set | particle_vol_set

            all_surface_infos = self._collect_hybrid_surface_infos(
                matrix_vol_set=matrix_vol_set,
                fiber_vol_set=fiber_vol_set,
                particle_vol_set=particle_vol_set,
            )

            # 6. Periodic surface pairing & setPeriodic before meshing
            periodic_pairs_norm, periodic_axes_enforced = self._setup_periodic_surfaces(
                domain=norm_domain,
                extent=norm_extent,
                all_surface_infos=all_surface_infos,
                check_periodicity=check_periodicity,
                discarded_sliver_count=discarded_sliver_count,
            )

            # 7. Physical groups
            interface_surfaces = self._collect_hybrid_interface_surfaces(
                matrix_vol_set=matrix_vol_set,
                fiber_vol_set=fiber_vol_set,
                particle_vol_set=particle_vol_set,
            )
            exterior_surfaces = self._collect_exterior_surfaces(
                norm_domain, norm_extent, all_surface_infos
            )
            void_surfaces = self._collect_void_surfaces(
                matrix_vol_set, all_inc_set, set(exterior_surfaces)
            )
            self._create_hybrid_physical_groups(
                domain=norm_domain,
                extent=norm_extent,
                all_surface_infos=all_surface_infos,
                matrix_vol_tags=matrix_vol_tags,
                fiber_vol_tags=fiber_vol_tags,
                particle_vol_tags=particle_vol_tags,
                interface_surfaces=interface_surfaces,
                void_surfaces=void_surfaces,
                surface_groups=surface_groups,
                composite_surface_groups=composite_surface_groups,
                anchor_node_groups=anchor_node_groups,
                interface_group=interface_group,
                void_surface_group=void_surface_group,
            )

            # 8. Mesh sizing in normalized [0, 1]^3 coordinates
            def _s(val: Optional[float]) -> Optional[float]:
                return None if val is None else val * scale_factor

            eff_feature_radius = avg_inc_radius
            if eff_feature_radius is None:
                eff_feature_radius = avg_void_radius
            elif avg_void_radius is not None:
                eff_feature_radius = min(eff_feature_radius, avg_void_radius)

            self._configure_mesh_sizing(
                extent=norm_extent,
                avg_inclusion_radius=_s(eff_feature_radius),
                has_inclusions=bool(fiber_vol_tags or particle_vol_tags or void_surfaces),
                uniform_mesh=uniform_mesh,
                mesh_size_factor=_s(msf),
                inclusion_mesh_size=_s(inc_ms),
                void_mesh_size=_s(void_ms),
                matrix_mesh_size=_s(mat_ms),
                boundary_mesh_size=_s(bnd_ms),
                interface_refinement_distance=_s(iface_dist),
                boundary_refinement_distance=_s(bnd_dist),
                interface_surfaces=interface_surfaces,
                void_surfaces=void_surfaces,
                exterior_surfaces=exterior_surfaces,
            )

            # 9. Generate 3D mesh with periodic 1D/2D sync & slave snap
            gmsh.option.setNumber("Mesh.Algorithm3D", 1)
            gmsh.option.setNumber("Mesh.Optimize", 1)
            self._generate_3d_mesh_with_periodic_sync(periodic_pairs_norm)
            if periodic_pairs_norm:
                self._snap_periodic_slave_nodes(periodic_pairs_norm, norm_extent)

            # 10. Transform back to exact physical coordinates
            inv_scale = 1.0 / scale_factor
            ox, oy, oz = (
                float(domain.origin[0]),
                float(domain.origin[1]),
                float(domain.origin[2]),
            )
            phys_affine = [
                inv_scale, 0.0, 0.0, ox,
                0.0, inv_scale, 0.0, oy,
                0.0, 0.0, inv_scale, oz,
                0.0, 0.0, 0.0, 1.0,
            ]
            gmsh.model.mesh.affineTransform(phys_affine)

            if visualize_gui:  # pragma: no cover
                gmsh.fltk.run()

            # 11. Bidirectional KDTree periodicity verification
            periodic_pairs_phys = [
                (ax_name, max_tags, min_tags, shift_norm * inv_scale)
                for ax_name, max_tags, min_tags, shift_norm in periodic_pairs_norm
            ]
            periodic_max_discrepancies = self._verify_mesh_periodicity(
                periodic_pairs=periodic_pairs_phys,
                extent=extent,
                enforce_raise=check_periodicity,
            )

            # 12. Per-phase tetrahedral volume statistics
            stats = self._collect_hybrid_mesh_statistics(
                matrix_vol_tags=matrix_vol_tags,
                fiber_vol_tags=fiber_vol_tags,
                particle_vol_tags=particle_vol_tags,
            )
            physical_groups = tuple(
                (int(dim), gmsh.model.getPhysicalName(dim, tag))
                for dim, tag in gmsh.model.getPhysicalGroups()
            )

            # 13. Export ASCII .msh (with rescaled $Periodic section) and .vtk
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

            dom_vol = float(domain.volume)
            mat_vol = float(stats["matrix_volume"])
            fib_vol = float(stats["fiber_volume"])
            part_vol = float(stats["particle_volume"])
            inc_vol = fib_vol + part_vol
            tot_vol = mat_vol + inc_vol
            void_vol = max(0.0, dom_vol - tot_vol) if has_voids_cut else 0.0
            void_vf = void_vol / dom_vol if dom_vol > 0.0 else 0.0
            mesh_vf = inc_vol / tot_vol if tot_vol > 0.0 else 0.0

            return HybridMesh3DResult(
                msh_path=msh_path,
                vtk_path=vtk_path,
                inclusion_group_name="Fibers+Particles",
                num_nodes=int(stats["num_nodes"]),
                num_elements=int(stats["num_elements"]),
                matrix_volume=mat_vol,
                inclusion_volume=inc_vol,
                total_volume=tot_vol,
                mesh_volume_fraction=mesh_vf,
                physical_groups=physical_groups,
                periodic_axes_enforced=periodic_axes_enforced,
                periodic_max_discrepancies=periodic_max_discrepancies,
                void_volume=void_vol,
                void_volume_fraction=void_vf,
                effective_inclusion_vf=inc_vol / dom_vol if dom_vol > 0.0 else 0.0,
                effective_matrix_vf=mat_vol / dom_vol if dom_vol > 0.0 else 0.0,
                fiber_volume=fib_vol,
                particle_volume=part_vol,
                fiber_vf=fib_vol / dom_vol if dom_vol > 0.0 else 0.0,
                particle_vf=part_vol / dom_vol if dom_vol > 0.0 else 0.0,
                num_matrix_elements=int(stats["num_matrix_elements"]),
                num_fiber_elements=int(stats["num_fiber_elements"]),
                num_particle_elements=int(stats["num_particle_elements"]),
            )
        finally:
            if gmsh.isInitialized():
                gmsh.finalize()

    @staticmethod
    def _collect_hybrid_surface_infos(
        *,
        matrix_vol_set: Set[int],
        fiber_vol_set: Set[int],
        particle_vol_set: Set[int],
    ) -> List[_SurfaceInfo]:
        infos: List[_SurfaceInfo] = []
        for _, tag in gmsh.model.getEntities(2):
            itag = int(tag)
            bbox_lo, bbox_hi, plane_lo, plane_hi, com = _exact_surface_geometry(itag)
            area = abs(float(gmsh.model.occ.getMass(2, itag)))
            adj_vols, _ = gmsh.model.getAdjacencies(2, itag)
            adj_set = {int(v) for v in adj_vols}
            if adj_set & fiber_vol_set:
                material: Optional[str] = "Fibers"
            elif adj_set & particle_vol_set:
                material = "Particles"
            elif adj_set & matrix_vol_set:
                material = "Matrix"
            else:
                material = None
            infos.append(
                _SurfaceInfo(
                    tag=itag,
                    material=material,
                    com=com,
                    area=area,
                    bbox_lo=bbox_lo,
                    bbox_hi=bbox_hi,
                    plane_lo=plane_lo,
                    plane_hi=plane_hi,
                )
            )
        return infos

    @staticmethod
    def _collect_hybrid_interface_surfaces(
        *,
        matrix_vol_set: Set[int],
        fiber_vol_set: Set[int],
        particle_vol_set: Set[int],
    ) -> List[int]:
        """Collect all 2D surfaces shared between any two distinct solid phases."""
        iface: List[int] = []
        for _, tag in gmsh.model.getEntities(2):
            itag = int(tag)
            adj_vols, _ = gmsh.model.getAdjacencies(2, itag)
            adj_set = {int(v) for v in adj_vols}
            phases_touched = (
                (1 if (adj_set & matrix_vol_set) else 0)
                + (1 if (adj_set & fiber_vol_set) else 0)
                + (1 if (adj_set & particle_vol_set) else 0)
            )
            if phases_touched >= 2:
                iface.append(itag)
        return sorted(iface)

    def _create_hybrid_physical_groups(
        self,
        *,
        domain: BoxDomain3D,
        extent: float,
        all_surface_infos: Sequence[_SurfaceInfo],
        matrix_vol_tags: List[int],
        fiber_vol_tags: List[int],
        particle_vol_tags: List[int],
        interface_surfaces: List[int],
        void_surfaces: List[int],
        surface_groups: bool,
        composite_surface_groups: bool,
        anchor_node_groups: bool,
        interface_group: bool,
        void_surface_group: bool,
    ) -> None:
        if matrix_vol_tags:
            pg = gmsh.model.addPhysicalGroup(3, matrix_vol_tags)
            gmsh.model.setPhysicalName(3, pg, "Matrix")
        if fiber_vol_tags:
            pg = gmsh.model.addPhysicalGroup(3, fiber_vol_tags)
            gmsh.model.setPhysicalName(3, pg, "Fibers")
        if particle_vol_tags:
            pg = gmsh.model.addPhysicalGroup(3, particle_vol_tags)
            gmsh.model.setPhysicalName(3, pg, "Particles")

        face_tol = max(extent * 1e-6, 1e-15)

        if surface_groups:
            grouped: Dict[Tuple[str, str], List[int]] = {}
            for s in all_surface_infos:
                if s.material is None:
                    continue
                for axis, is_max, side_cap, _ in _SIDE_SPECS:
                    coord = float(
                        domain.max_corner[axis] if is_max else domain.origin[axis]
                    )
                    if _surface_on_plane_from_bounds(
                        s.plane_lo, s.plane_hi, axis, coord, face_tol
                    ):
                        grouped.setdefault((s.material, side_cap), []).append(s.tag)
            for mat in ("Matrix", "Fibers", "Particles"):
                for _, _, side_cap, _ in _SIDE_SPECS:
                    tags = grouped.get((mat, side_cap))
                    if tags:
                        pg = gmsh.model.addPhysicalGroup(2, sorted(tags))
                        gmsh.model.setPhysicalName(2, pg, f"{mat}_{side_cap}")

        if composite_surface_groups:
            comp_grouped: Dict[str, List[int]] = {
                side_low: [] for _, _, _, side_low in _SIDE_SPECS
            }
            for s in all_surface_infos:
                for axis, is_max, _, side_low in _SIDE_SPECS:
                    coord = float(
                        domain.max_corner[axis] if is_max else domain.origin[axis]
                    )
                    if _surface_on_plane_from_bounds(
                        s.plane_lo, s.plane_hi, axis, coord, face_tol
                    ):
                        comp_grouped[side_low].append(s.tag)
            for _, _, _, side_low in _SIDE_SPECS:
                tags = comp_grouped[side_low]
                if tags:
                    pg = gmsh.model.addPhysicalGroup(2, sorted(tags))
                    gmsh.model.setPhysicalName(2, pg, f"composite_{side_low}")

        if interface_group and interface_surfaces:
            pg = gmsh.model.addPhysicalGroup(2, interface_surfaces)
            gmsh.model.setPhysicalName(2, pg, "Interface")

        if void_surface_group and void_surfaces:
            pg = gmsh.model.addPhysicalGroup(2, sorted(void_surfaces))
            gmsh.model.setPhysicalName(2, pg, "VoidSurface")

        if anchor_node_groups:
            self._add_anchor_node_physical_groups(domain, extent)

    @staticmethod
    def _collect_hybrid_mesh_statistics(
        *,
        matrix_vol_tags: Sequence[int],
        fiber_vol_tags: Sequence[int],
        particle_vol_tags: Sequence[int],
    ) -> Dict[str, object]:
        node_tags, coords_flat, _ = gmsh.model.mesh.getNodes()
        num_nodes = int(len(node_tags))
        if num_nodes == 0:
            return {
                "num_nodes": 0,
                "num_elements": 0,
                "num_matrix_elements": 0,
                "num_fiber_elements": 0,
                "num_particle_elements": 0,
                "matrix_volume": 0.0,
                "fiber_volume": 0.0,
                "particle_volume": 0.0,
            }

        ntags_arr = np.asarray(node_tags, dtype=np.int64)
        coords_arr = np.asarray(coords_flat, dtype=np.float64).reshape(-1, 3)
        order = np.argsort(ntags_arr)
        ntags_sorted = ntags_arr[order]
        coords_sorted = coords_arr[order]

        def _extract_tets(vol_tags: Sequence[int]) -> np.ndarray:
            chunks: List[np.ndarray] = []
            for vtag in vol_tags:
                elem_types, _, elem_nodes = gmsh.model.mesh.getElements(3, int(vtag))
                for etype, enodes in zip(elem_types, elem_nodes):
                    if int(etype) == 4 and len(enodes) > 0:
                        raw = np.asarray(enodes, dtype=np.int64).reshape(-1, 4)
                        chunks.append(np.searchsorted(ntags_sorted, raw))
            if not chunks:
                return np.empty((0, 4), dtype=np.int64)
            return np.vstack(chunks)

        mat_tets = _extract_tets(matrix_vol_tags)
        fib_tets = _extract_tets(fiber_vol_tags)
        part_tets = _extract_tets(particle_vol_tags)

        mat_vol = float(np.sum(_signed_tet_volumes(coords_sorted, mat_tets)))
        fib_vol = float(np.sum(_signed_tet_volumes(coords_sorted, fib_tets)))
        part_vol = float(np.sum(_signed_tet_volumes(coords_sorted, part_tets)))

        return {
            "num_nodes": num_nodes,
            "num_elements": int(len(mat_tets) + len(fib_tets) + len(part_tets)),
            "num_matrix_elements": int(len(mat_tets)),
            "num_fiber_elements": int(len(fib_tets)),
            "num_particle_elements": int(len(part_tets)),
            "matrix_volume": mat_vol,
            "fiber_volume": fib_vol,
            "particle_volume": part_vol,
        }


# ---------------------------------------------------------------------------
# Independent Multi-Phase Hybrid 3D Mesh Verifier
# ---------------------------------------------------------------------------


def verify_hybrid_3d_volume_mesh(
    msh_path: str,
    domain: Optional[BoxDomain3D] = None,
    *,
    check_periodicity: Optional[bool] = None,
    periodicity_tol: Optional[float] = None,
    volume_tol_rel: float = 1e-2,
    has_voids: Optional[bool] = None,
    expected_void_volume: Optional[float] = None,
) -> HybridMesh3DQualityReport:
    """Independently reload a hybrid 3D ``.msh`` file and verify quality, phases, conformance, and periodicity."""
    _check_gmsh()
    path = Path(msh_path)
    if not path.is_file():
        raise FileNotFoundError(f"Mesh file does not exist: {msh_path}")
    if domain is not None:
        _validate_domain(domain)

    do_check_periodicity = (
        bool(check_periodicity)
        if check_periodicity is not None
        else (domain is not None and any(domain.periodic_axes))
    )
    if do_check_periodicity and domain is None:
        raise ValueError("domain must be provided when check_periodicity=True.")

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.open(str(path))

        node_tags, coords_flat, _ = gmsh.model.mesh.getNodes()
        num_nodes = int(len(node_tags))
        if num_nodes > 0:
            ntags_arr = np.asarray(node_tags, dtype=np.int64)
            coords_arr = np.asarray(coords_flat, dtype=np.float64).reshape(-1, 3)
            order = np.argsort(ntags_arr)
            ntags_sorted = ntags_arr[order]
            coords_sorted = coords_arr[order]
        else:
            ntags_sorted = np.empty((0,), dtype=np.int64)
            coords_sorted = np.empty((0, 3), dtype=np.float64)

        raw_phys = gmsh.model.getPhysicalGroups()
        physical_groups = tuple(
            (int(dim), gmsh.model.getPhysicalName(dim, tag)) for dim, tag in raw_phys
        )

        # Map dim=3 physical group names -> sets of volume tags
        vol_group_entities: Dict[str, Set[int]] = {}
        for dim, tag in raw_phys:
            if int(dim) != 3:
                continue
            name = gmsh.model.getPhysicalName(dim, tag)
            ent_tags = gmsh.model.getEntitiesForPhysicalGroup(3, tag)
            vol_group_entities.setdefault(name, set()).update(int(e) for e in ent_tags)

        phase_tets_chunks: Dict[str, List[np.ndarray]] = {
            name: [] for name in vol_group_entities
        }
        unassigned_3d_elements = 0

        for _, vtag in gmsh.model.getEntities(3):
            ivtag = int(vtag)
            matching_groups = [
                name for name, ents in vol_group_entities.items() if ivtag in ents
            ]
            elem_types, elem_tags_list, elem_nodes_list = gmsh.model.mesh.getElements(
                3, ivtag
            )
            for etype, etags, enodes in zip(
                elem_types, elem_tags_list, elem_nodes_list
            ):
                count = int(len(etags))
                if count == 0:
                    continue
                if len(matching_groups) != 1 or int(etype) != 4:
                    unassigned_3d_elements += count
                    continue
                raw = np.asarray(enodes, dtype=np.int64).reshape(-1, 4)
                mapped = np.searchsorted(ntags_sorted, raw)
                phase_tets_chunks[matching_groups[0]].append(mapped)
    finally:
        if gmsh.isInitialized():
            gmsh.finalize()

    phase_tets: Dict[str, np.ndarray] = {
        name: (np.vstack(chunks) if chunks else np.empty((0, 4), dtype=np.int64))
        for name, chunks in phase_tets_chunks.items()
    }

    phase_volumes: Dict[str, float] = {}
    all_vols_chunks: List[np.ndarray] = []
    all_tets_chunks: List[np.ndarray] = []
    for name, tets in phase_tets.items():
        vols = _signed_tet_volumes(coords_sorted, tets)
        phase_volumes[name] = float(np.sum(vols))
        if len(vols) > 0:
            all_vols_chunks.append(vols)
            all_tets_chunks.append(tets)

    all_tets = (
        np.vstack(all_tets_chunks)
        if all_tets_chunks
        else np.empty((0, 4), dtype=np.int64)
    )
    all_vols = (
        np.concatenate(all_vols_chunks)
        if all_vols_chunks
        else np.empty((0,), dtype=np.float64)
    )

    num_elements = int(len(all_tets))
    num_mat = int(len(phase_tets.get("Matrix", np.empty((0, 4), dtype=np.int64))))
    num_fib = int(len(phase_tets.get("Fibers", np.empty((0, 4), dtype=np.int64))))
    num_part = int(len(phase_tets.get("Particles", np.empty((0, 4), dtype=np.int64))))

    if num_elements > 0:
        min_vol = float(np.min(all_vols))
        max_vol = float(np.max(all_vols))
        inverted_count = int(np.sum(all_vols <= 0.0))
    else:
        min_vol = 0.0
        max_vol = 0.0
        inverted_count = 0

    matrix_vol = float(phase_volumes.get("Matrix", 0.0))
    fiber_vol = float(phase_volumes.get("Fibers", 0.0))
    particle_vol = float(phase_volumes.get("Particles", 0.0))
    total_vol = float(sum(phase_volumes.values()))

    # Conformal multi-phase face check across ALL bulk phases
    exterior_faces, global_non_manifold = _extract_material_boundary_faces(all_tets)

    # Count shared faces across distinct phase pairs
    phase_names = [n for n, t in phase_tets.items() if len(t) > 0]
    phase_bnds: Dict[str, np.ndarray] = {}
    phase_non_manifold = 0
    for name in phase_names:
        bnd, nm = _extract_material_boundary_faces(phase_tets[name])
        phase_bnds[name] = bnd
        phase_non_manifold += nm

    shared_interface_face_count = 0
    for i in range(len(phase_names)):
        v_i = _rows_to_view(phase_bnds[phase_names[i]])
        for j in range(i + 1, len(phase_names)):
            v_j = _rows_to_view(phase_bnds[phase_names[j]])
            if len(v_i) > 0 and len(v_j) > 0:
                shared_interface_face_count += int(np.sum(np.isin(v_i, v_j)))

    extent = float(np.linalg.norm(domain.dims)) if domain is not None else 0.0
    has_void_pg = any(dim == 2 and name == "VoidSurface" for dim, name in physical_groups)
    if has_voids is not None:
        eff_has_voids = bool(has_voids)
    else:
        eff_has_voids = bool(
            has_void_pg
            or expected_void_volume is not None
            or (domain is not None and total_vol < domain.volume * (1.0 - 5e-4))
        )

    # Closed 2-manifold boundary check
    bad_boundary_edge_count = 0
    if exterior_faces.shape[0] > 0:
        ext_edges = np.vstack(
            (
                exterior_faces[:, [0, 1]],
                exterior_faces[:, [1, 2]],
                exterior_faces[:, [2, 0]],
            )
        )
        ext_edges = np.sort(ext_edges, axis=1)
        _, edge_counts = np.unique(ext_edges, axis=0, return_counts=True)
        bad_boundary_edge_count = int(np.sum(edge_counts != 2))

    void_surface_face_count = 0
    non_manifold_total = global_non_manifold + phase_non_manifold
    if domain is not None and exterior_faces.shape[0] > 0:
        ext_tol = max(extent * 1e-4, 1e-12)
        p0 = coords_sorted[exterior_faces[:, 0]]
        p1 = coords_sorted[exterior_faces[:, 1]]
        p2 = coords_sorted[exterior_faces[:, 2]]
        on_box = np.zeros(exterior_faces.shape[0], dtype=bool)
        for face in domain.boundaries:
            d0 = np.abs(face.get_signed_distance(p0))
            d1 = np.abs(face.get_signed_distance(p1))
            d2 = np.abs(face.get_signed_distance(p2))
            on_box |= (d0 <= ext_tol) & (d1 <= ext_tol) & (d2 <= ext_tol)
        off_box_count = int(np.sum(~on_box))
        if eff_has_voids:
            void_surface_face_count = off_box_count
            non_conformal_internal_face_count = non_manifold_total + bad_boundary_edge_count
        else:
            non_conformal_internal_face_count = (
                off_box_count + non_manifold_total + bad_boundary_edge_count
            )
    else:
        non_conformal_internal_face_count = non_manifold_total + bad_boundary_edge_count

    if len(phase_names) >= 2:
        conformal_interface = bool(
            (shared_interface_face_count > 0 or eff_has_voids)
            and non_conformal_internal_face_count == 0
        )
    else:
        conformal_interface = bool(non_conformal_internal_face_count == 0)

    # Volume conservation
    if domain is not None and domain.volume > 0.0:
        dom_vol = float(domain.volume)
        void_vol = max(0.0, dom_vol - total_vol) if eff_has_voids else 0.0
        void_vf = void_vol / dom_vol
        fiber_vf = fiber_vol / dom_vol
        particle_vf = particle_vol / dom_vol
        matrix_vf = matrix_vol / dom_vol
        if expected_void_volume is not None:
            vol_ok = bool(
                abs((total_vol + float(expected_void_volume)) - dom_vol) / dom_vol
                <= volume_tol_rel
            )
        elif eff_has_voids:
            vol_ok = bool(0.0 < total_vol <= dom_vol * (1.0 + volume_tol_rel))
        else:
            vol_ok = bool(abs(total_vol - dom_vol) / dom_vol <= volume_tol_rel)
    else:
        void_vol = 0.0
        void_vf = 0.0
        fiber_vf = fiber_vol / total_vol if total_vol > 0.0 else 0.0
        particle_vf = particle_vol / total_vol if total_vol > 0.0 else 0.0
        matrix_vf = matrix_vol / total_vol if total_vol > 0.0 else 0.0
        vol_ok = True

    # Bidirectional KDTree periodicity check
    periodic_max_discrepancies: Dict[str, float] = {}
    if do_check_periodicity and domain is not None:
        periodicity_checked = True
        periodicity_passed = True
        face_tol = max(extent * 1e-5, 1e-12)
        per_tol = (
            float(periodicity_tol)
            if periodicity_tol is not None
            else max(extent * 1e-5, 1e-12)
        )
        ext_coords = (
            coords_sorted[np.unique(exterior_faces.ravel())]
            if exterior_faces.shape[0] > 0
            else np.empty((0, 3), dtype=np.float64)
        )
        for axis in range(3):
            if not domain.periodic_axes[axis]:
                continue
            axis_name = _AXIS_NAMES[axis]
            f_min = domain.boundaries[2 * axis]
            f_max = domain.boundaries[2 * axis + 1]
            shift_vec = np.zeros(3, dtype=np.float64)
            shift_vec[axis] = float(domain.dims[axis])

            if len(ext_coords) == 0:
                periodic_max_discrepancies[axis_name] = math.inf
                periodicity_passed = False
                continue
            prim_pts = ext_coords[np.abs(f_min.get_signed_distance(ext_coords)) <= face_tol]
            sec_pts = ext_coords[np.abs(f_max.get_signed_distance(ext_coords)) <= face_tol]
            if len(prim_pts) == 0 or len(sec_pts) == 0:
                periodic_max_discrepancies[axis_name] = math.inf
                periodicity_passed = False
                continue
            d_fwd, _ = KDTree(sec_pts).query(prim_pts + shift_vec, k=1)
            d_bwd, _ = KDTree(prim_pts).query(sec_pts - shift_vec, k=1)
            max_disc = max(float(np.max(d_fwd)), float(np.max(d_bwd)))
            periodic_max_discrepancies[axis_name] = max_disc
            if len(prim_pts) != len(sec_pts) or max_disc > per_tol:
                periodicity_passed = False
    else:
        periodicity_checked = False
        periodicity_passed = True

    passed = bool(
        num_elements > 0
        and unassigned_3d_elements == 0
        and inverted_count == 0
        and conformal_interface
        and vol_ok
        and (periodicity_passed if periodicity_checked else True)
    )

    return HybridMesh3DQualityReport(
        passed=passed,
        num_nodes=num_nodes,
        num_elements=num_elements,
        num_matrix_elements=num_mat,
        num_fiber_elements=num_fib,
        num_particle_elements=num_part,
        unassigned_3d_elements=unassigned_3d_elements,
        min_element_volume=min_vol,
        max_element_volume=max_vol,
        inverted_element_count=inverted_count,
        matrix_volume=matrix_vol,
        fiber_volume=fiber_vol,
        particle_volume=particle_vol,
        total_volume=total_vol,
        void_volume=void_vol,
        void_volume_fraction=void_vf,
        fiber_vf=fiber_vf,
        particle_vf=particle_vf,
        matrix_vf=matrix_vf,
        conformal_interface=conformal_interface,
        shared_interface_face_count=shared_interface_face_count,
        non_conformal_internal_face_count=non_conformal_internal_face_count,
        void_surface_face_count=void_surface_face_count,
        physical_groups=physical_groups,
        periodicity_checked=periodicity_checked,
        periodicity_passed=periodicity_passed,
        periodic_max_discrepancies=periodic_max_discrepancies,
        phase_volumes=phase_volumes,
    )
