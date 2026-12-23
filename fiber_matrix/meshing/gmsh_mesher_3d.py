from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import KDTree

try:
    import gmsh
    _gmsh_import_error = None
except (ImportError, OSError) as exc:
    gmsh = None
    _gmsh_import_error = exc

from fiber_matrix.meshing.mesh_controls import (
    MeshControls,
    apply_high_order_and_periodic_sync_3d,
    configure_gmsh_sizing_3d,
    untangle_3d_subdivided_hex_mesh,
)
from fiber_matrix.models.boundary import BoundaryType, LinearBoundary
from fiber_matrix.models.coating import CoatingSpec
from fiber_matrix.models.fiber import Fiber, PeriodicPrimaryFiber


class GmshMesher3D:
    """Handles 3D volume meshing of an RVE using GMSH.

    The 3D mesh is built by creating the same fragmented 2D fiber/matrix
    geometry as :class:`GmshMesher`, then extruding those surfaces through a
    user-provided thickness. Matching exterior surfaces are paired and can be
    checked for periodic node correspondence.
    """

    def __init__(self, mesh_name: str = "FiberMatrixRVE3D"):
        self.mesh_name = mesh_name
        self._check_gmsh()

    def _check_gmsh(self):
        if gmsh is None:
            detail = f" ({_gmsh_import_error})" if _gmsh_import_error is not None else ""
            raise ImportError(
                "GMSH python library is not available or missing system shared libraries"
                f"{detail}. Please install gmsh ('pip install gmsh') and required OpenGL/X11 libraries."
            ) from _gmsh_import_error

    def create_mesh(
        self,
        fibers: List[PeriodicPrimaryFiber],
        boundaries: List[LinearBoundary],
        thickness: float,
        mesh_size_factor: float = 1.0,
        z_layers: int = 4,
        visualize_gui: bool = False,
        check_periodicity: bool = False,
        periodic_z: bool = False,
        surface_groups: bool = False,
        composite_surface_groups: bool = False,
        anchor_node_groups: bool = False,
        uniform_mesh: bool = True,
        fiber_mesh_size: float = None,
        matrix_mesh_size: float = None,
        boundary_mesh_size: float = None,
        interface_refinement_distance: float = None,
        boundary_refinement_distance: float = None,
        recombine_prisms: bool = False,
        voids=None,
        void_surface_group: bool = False,
        void_mesh_size: float = None,
        mirror_across_symmetric=None,
        *,
        coating: Optional[CoatingSpec] = None,
        cohesive_interfaces: Optional[Sequence[Tuple[str, str]]] = None,
        cohesive_group_names: Optional[Dict[Tuple[str, str], str]] = None,
        mesh_controls: Optional[MeshControls] = None,
    ):
        """Creates a 3D fiber/matrix volume mesh using GMSH.

        Parameters
        ----------
        fibers : List[PeriodicPrimaryFiber]
            List of fibers to include in the mesh.
        boundaries : List[LinearBoundary]
            List of boundaries defining the 2D RVE cross-section.
        thickness : float
            Extrusion thickness in the positive z direction.
        mesh_size_factor : float, optional
            Factor to control mesh refinement. Default is 1.0.
        z_layers : int, optional
            Number of mesh layers through the thickness. Default is 4.
        visualize_gui : bool, optional
            If True, launches GMSH GUI to visualize geometry/mesh. Default is False.
        check_periodicity : bool, optional
            If True, verifies generated nodes on periodic surfaces. Default is False.
        periodic_z : bool, optional
            If True, applies periodic constraints between bottom and top surfaces.
            Default is False.
        surface_groups : bool, optional
            If True, creates material-specific physical surface groups for
            left, right, bottom, top, front, and back. Default is False.
        composite_surface_groups : bool, optional
            If True, creates whole-composite physical surface groups for
            left, right, bottom, top, front, and back. Default is False.
        anchor_node_groups : bool, optional
            If True, creates 0D physical groups named ``anchor_xyz``,
            ``anchor_yz``, and ``anchor_z`` for mechanical constraint boundary
            conditions. Default is False.
        uniform_mesh : bool, optional
            If True, uses ``mesh_size_factor`` as a global uniform size.
            If False, applies separate mesh sizes for fiber, matrix, and
            exterior boundary regions. Default is True.
        fiber_mesh_size : float, optional
            Target element size on fiber surfaces when ``uniform_mesh`` is False.
            Defaults to ``mesh_size_factor``.
        matrix_mesh_size : float, optional
            Target element size on matrix surfaces when ``uniform_mesh`` is False.
            Defaults to ``mesh_size_factor``.
        boundary_mesh_size : float, optional
            Target element size on exterior domain boundaries when
            ``uniform_mesh`` is False. Defaults to the smaller of fiber and
            matrix mesh sizes.
        interface_refinement_distance : float, optional
            Distance away from fiber/matrix interfaces over which the mesh
            transitions from ``fiber_mesh_size`` to ``matrix_mesh_size`` when
            ``uniform_mesh`` is False. Defaults to three times
            ``fiber_mesh_size``.
        boundary_refinement_distance : float, optional
            Distance away from exterior domain boundaries over which the mesh
            transitions from ``boundary_mesh_size`` to ``matrix_mesh_size``
            when ``uniform_mesh`` is False. Defaults to three times
            ``boundary_mesh_size``.
        recombine_prisms : bool, optional
            If True, recombines the structured extrusion into prism/wedge
            elements instead of subdividing into tetrahedra. This can remove
            radial-looking tetrahedral subdivision patterns. Default is False.
        """
        if not boundaries:
            raise ValueError("No boundaries provided.")
        if thickness <= 0:
            raise ValueError("thickness must be positive.")
        if z_layers < 1:
            raise ValueError("z_layers must be at least 1.")
        if coating is not None and not isinstance(coating, CoatingSpec):
            raise ValueError(
                f"coating must be a CoatingSpec instance or None, got {type(coating).__name__}."
            )
        if mesh_controls is not None and not isinstance(mesh_controls, MeshControls):
            raise ValueError(
                f"mesh_controls must be a MeshControls instance or None, got {type(mesh_controls).__name__}."
            )

        void_list = list(voids) if voids is not None else []
        if void_list and recombine_prisms:
            raise ValueError(
                "recombine_prisms=True cannot be combined with 3D NURBS voids; "
                "set recombine_prisms=False for unstructured 3D tetrahedral meshing."
            )
        if mesh_controls is not None:
            mesh_controls.resolved_element_type_3d(
                extruded=True, has_3d_voids=bool(void_list)
            )
            mesh_controls.validate_cohesive_compatibility(
                has_cohesive_or_cracks=bool(cohesive_interfaces),
                dim=3,
                extruded_3d=True,
                has_3d_voids=bool(void_list),
            )

        result = None
        gmsh.initialize()
        try:
            if void_list:
                result = self._build_and_write_mesh_with_voids(
                    fibers=fibers,
                    boundaries=boundaries,
                    thickness=thickness,
                    mesh_size_factor=mesh_size_factor,
                    visualize_gui=visualize_gui,
                    check_periodicity=check_periodicity,
                    periodic_z=periodic_z,
                    surface_groups=surface_groups,
                    composite_surface_groups=composite_surface_groups,
                    anchor_node_groups=anchor_node_groups,
                    uniform_mesh=uniform_mesh,
                    fiber_mesh_size=fiber_mesh_size,
                    matrix_mesh_size=matrix_mesh_size,
                    boundary_mesh_size=boundary_mesh_size,
                    interface_refinement_distance=interface_refinement_distance,
                    boundary_refinement_distance=boundary_refinement_distance,
                    voids=void_list,
                    void_surface_group=void_surface_group,
                    void_mesh_size=void_mesh_size,
                    mirror_across_symmetric=mirror_across_symmetric,
                    coating=coating,
                    mesh_controls=mesh_controls,
                )
            else:
                result = self._build_and_write_mesh(
                    fibers=fibers,
                    boundaries=boundaries,
                    thickness=thickness,
                    mesh_size_factor=mesh_size_factor,
                    z_layers=z_layers,
                    visualize_gui=visualize_gui,
                    check_periodicity=check_periodicity,
                    periodic_z=periodic_z,
                    surface_groups=surface_groups,
                    composite_surface_groups=composite_surface_groups,
                    anchor_node_groups=anchor_node_groups,
                    uniform_mesh=uniform_mesh,
                    fiber_mesh_size=fiber_mesh_size,
                    matrix_mesh_size=matrix_mesh_size,
                    boundary_mesh_size=boundary_mesh_size,
                    interface_refinement_distance=interface_refinement_distance,
                    boundary_refinement_distance=boundary_refinement_distance,
                    recombine_prisms=recombine_prisms,
                    coating=coating,
                    mesh_controls=mesh_controls,
                )
        finally:
            if gmsh.isInitialized():
                gmsh.finalize()

        if cohesive_interfaces:
            from dataclasses import replace as _dc_replace
            from fiber_matrix.meshing.cohesive import insert_cohesive_elements
            from fiber_matrix.models.void_3d import PrismDomain3D

            prism = PrismDomain3D(boundaries, thickness, periodic_z=bool(periodic_z))
            coh_res = insert_cohesive_elements(
                self.mesh_name + ".msh",
                cohesive_interfaces,
                output_msh_path=self.mesh_name + ".msh",
                output_vtk_path=self.mesh_name + ".vtk",
                cohesive_group_names=cohesive_group_names,
                domain=prism,
            )
            if result is not None:
                existing_pgs = list(result.physical_groups)
                for cg in coh_res.cohesive_groups:
                    if (3, cg) not in existing_pgs:
                        existing_pgs.append((3, cg))
                result = _dc_replace(
                    result,
                    num_nodes=coh_res.num_nodes_after,
                    physical_groups=tuple(existing_pgs),
                    cohesive_element_count=coh_res.num_cohesive_elements,
                    cohesive_groups=coh_res.cohesive_groups,
                )

        return result

    def _build_and_write_mesh(
        self,
        fibers: List[PeriodicPrimaryFiber],
        boundaries: List[LinearBoundary],
        thickness: float,
        mesh_size_factor: float,
        z_layers: int,
        visualize_gui: bool,
        check_periodicity: bool,
        periodic_z: bool,
        surface_groups: bool,
        composite_surface_groups: bool,
        anchor_node_groups: bool,
        uniform_mesh: bool,
        fiber_mesh_size: float,
        matrix_mesh_size: float,
        boundary_mesh_size: float,
        interface_refinement_distance: float,
        boundary_refinement_distance: float,
        recombine_prisms: bool,
        coating: Optional[CoatingSpec] = None,
        mesh_controls: Optional[MeshControls] = None,
        _force_hex_subdivide: bool = False,
    ):
        from fiber_matrix.meshing.gmsh_mesher_3d_packing import (
            Mesh3DResult,
            _BasePackingMesher3D,
        )
        from fiber_matrix.models.void_3d import PrismDomain3D

        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add(self.mesh_name)

        all_b_points = []
        for b in boundaries:
            all_b_points.append(b.points[0])
            all_b_points.append(b.points[1])
        all_b_points = np.array(all_b_points)

        rve_extent = np.linalg.norm(
            np.max(all_b_points, axis=0) - np.min(all_b_points, axis=0)
        )
        if rve_extent <= 0:
            raise ValueError("RVE boundary extent must be positive.")
        scale_factor = 1.0 / rve_extent

        ordered_chain = self._order_boundary_chain(boundaries, scale_factor)

        occ_line_tags = []
        first_pt_tag = gmsh.model.occ.addPoint(
            ordered_chain[0][1][0], ordered_chain[0][1][1], 0
        )
        prev_pt_tag = first_pt_tag

        for i, item in enumerate(ordered_chain):
            if i == len(ordered_chain) - 1:
                next_pt_tag = first_pt_tag
            else:
                p_end = item[2]
                next_pt_tag = gmsh.model.occ.addPoint(p_end[0], p_end[1], 0)

            l_tag = gmsh.model.occ.addLine(prev_pt_tag, next_pt_tag)
            occ_line_tags.append(l_tag)
            prev_pt_tag = next_pt_tag

        rve_wire = gmsh.model.occ.addWire(occ_line_tags)
        rve_face = gmsh.model.occ.addPlaneSurface([rve_wire])

        coords_min = np.min(all_b_points, axis=0)
        coords_max = np.max(all_b_points, axis=0)
        extra_extent = coating.max_outer_extent_increase if coating is not None else 0.0
        cum_thicknesses = coating.cumulative_thicknesses if coating is not None else ()
        cum_offsets = coating.cumulative_offsets if coating is not None else ()
        max_r = max((f.radius for f in fibers), default=0.0) + extra_extent

        def overlaps_bbox(f):
            tol = (f.radius + extra_extent) * 1.05
            return not (
                f.center[0] < coords_min[0] - tol
                or f.center[0] > coords_max[0] + tol
                or f.center[1] < coords_min[1] - tol
                or f.center[1] > coords_max[1] + tol
            )

        fiber_disks = []
        coating_layer_disks: List[List[int]] = (
            [[] for _ in range(coating.num_layers)] if coating is not None else []
        )

        def add_coating_disks(f):
            for k, (ct, coff) in enumerate(zip(cum_thicknesses, cum_offsets)):
                r_k = f.radius + ct
                cx_k = f.center[0] + coff[0]
                cy_k = f.center[1] + coff[1]
                coating_layer_disks[k].append(
                    gmsh.model.occ.addDisk(
                        cx_k * scale_factor,
                        cy_k * scale_factor,
                        0,
                        r_k * scale_factor,
                        r_k * scale_factor,
                    )
                )

        for f in fibers:
            if hasattr(f, "calc_ghost_fibers"):
                f.calc_ghost_fibers(boundaries, max_fiber_radius=max_r)
            if overlaps_bbox(f):
                fiber_disks.append(self._add_fiber_disk(f, scale_factor))
                if coating is not None:
                    add_coating_disks(f)
            for g in getattr(f, "ghost_fibers", []):
                if overlaps_bbox(g):
                    fiber_disks.append(self._add_fiber_disk(g, scale_factor))
                    if coating is not None:
                        add_coating_disks(g)

        gmsh.model.occ.synchronize()
        if visualize_gui:
            gmsh.fltk.run()

        rve_dimtag = (2, rve_face)
        fiber_dimtags = [(2, tag) for tag in fiber_disks]
        if fiber_dimtags:
            clipped_fibers_dimtags, _ = gmsh.model.occ.intersect(
                fiber_dimtags, [rve_dimtag], removeObject=True, removeTool=False
            )
            clipped_fibers_dimtags = [dt for dt in clipped_fibers_dimtags if dt[0] == 2]
            gmsh.model.occ.synchronize()
        else:
            clipped_fibers_dimtags = []

        clipped_layers_dimtags: List[List[Tuple[int, int]]] = []
        for layer_disks in coating_layer_disks:
            if layer_disks:
                clipped_k, _ = gmsh.model.occ.intersect(
                    [(2, tag) for tag in layer_disks],
                    [rve_dimtag],
                    removeObject=True,
                    removeTool=False,
                )
                clipped_layers_dimtags.append([dt for dt in clipped_k if dt[0] == 2])
                gmsh.model.occ.synchronize()
            else:
                clipped_layers_dimtags.append([])

        refinement_dimtags = []
        if not uniform_mesh and coating is None and mesh_controls is None:
            refinement_distance = self._default_refinement_distance(
                mesh_size_factor,
                fiber_mesh_size,
                interface_refinement_distance,
            )
            boundary_distance = self._default_refinement_distance(
                mesh_size_factor,
                boundary_mesh_size,
                boundary_refinement_distance,
            )
            refinement_dimtags = self._add_refinement_partition_disks(
                fibers,
                rve_dimtag,
                scale_factor,
                refinement_distance,
                rve_extent,
            )
            refinement_dimtags += self._add_boundary_refinement_partition(
                ordered_chain,
                rve_dimtag,
                scale_factor,
                boundary_distance,
            )

        flat_clipped_layers = [dt for layer in clipped_layers_dimtags for dt in layer]
        tool_dimtags = clipped_fibers_dimtags + flat_clipped_layers + refinement_dimtags
        if tool_dimtags:
            out_dimtags, out_dimtags_map = gmsh.model.occ.fragment(
                [rve_dimtag], tool_dimtags
            )
            if not out_dimtags_map:
                raise RuntimeError("GMSH Fragment operation returned an empty map.")
        else:
            out_dimtags = [rve_dimtag]
            out_dimtags_map = [[rve_dimtag]]

        cursor = 1
        fiber_surface_tags = set()
        for i in range(len(clipped_fibers_dimtags)):
            for dt in out_dimtags_map[cursor + i]:
                if dt[0] == 2:
                    fiber_surface_tags.add(dt[1])
        cursor += len(clipped_fibers_dimtags)

        claimed_2d = set(fiber_surface_tags)
        interphase_2d_groups: Dict[str, List[int]] = {}
        if coating is not None:
            layer_names = coating.layer_group_names()
            for k, clipped_k in enumerate(clipped_layers_dimtags):
                raw_k = set()
                for i in range(len(clipped_k)):
                    for dt in out_dimtags_map[cursor + i]:
                        if dt[0] == 2:
                            raw_k.add(dt[1])
                cursor += len(clipped_k)
                exclusive_k = sorted(raw_k - claimed_2d)
                claimed_2d.update(exclusive_k)
                interphase_2d_groups.setdefault(layer_names[k], []).extend(exclusive_k)

        rve_related_tags = {
            dt[1] for dt in out_dimtags_map[0] if dt[0] == 2
        }
        final_matrix_tags = sorted(rve_related_tags - claimed_2d)
        final_fiber_tags = sorted(fiber_surface_tags)
        all_interphase_2d_tags = sorted(claimed_2d - fiber_surface_tags)

        gmsh.model.occ.dilate(
            out_dimtags,
            0,
            0,
            0,
            1.0 / scale_factor,
            1.0 / scale_factor,
            1.0 / scale_factor,
        )
        gmsh.model.occ.synchronize()

        all_base_surfaces = [
            (2, tag)
            for tag in final_matrix_tags + final_fiber_tags + all_interphase_2d_tags
        ]

        resolved_et3 = "prism" if recombine_prisms else "tet"
        use_hex_subdivide = False
        eff_recombine_extrude = bool(recombine_prisms)
        eff_z_layers = int(z_layers)
        if mesh_controls is not None:
            resolved_et3 = mesh_controls.resolved_element_type_3d(
                extruded=True, has_3d_voids=False
            )
            if resolved_et3 == "prism":
                eff_recombine_extrude = True
            elif resolved_et3 == "tet":
                eff_recombine_extrude = False
            elif resolved_et3 == "hex":
                if (
                    _force_hex_subdivide
                    or mesh_controls.recombination_algorithm == "subdivide"
                ):
                    use_hex_subdivide = True
                    eff_recombine_extrude = False
                    if mesh_controls.compensate_subdivision_size:
                        eff_z_layers = max(1, int(round(z_layers / 2.0)))
                else:
                    eff_recombine_extrude = True

        gmsh.model.occ.extrude(
            all_base_surfaces,
            0,
            0,
            thickness,
            numElements=[eff_z_layers],
            recombine=eff_recombine_extrude,
        )
        gmsh.model.occ.synchronize()

        all_fiber_copies = self._get_all_fiber_copies(fibers)
        matrix_volume_tags, fiber_volume_tags, interphase_volume_groups = (
            self._classify_volumes_with_interphase(
                final_matrix_tags,
                final_fiber_tags,
                interphase_2d_groups,
                all_fiber_copies,
            )
        )
        all_interphase_vol_tags = sorted(
            {t for tags in interphase_volume_groups.values() for t in tags}
        )

        side_surface_map, bottom_surface_tags, top_surface_tags = (
            self._collect_periodic_surfaces(boundaries, rve_extent, thickness)
        )

        periodic_surface_pairs = []
        for b in boundaries:
            if b.type == BoundaryType.PERIODIC and b.pair is not None:
                if hasattr(b, "index") and b.index < b.pair.index:
                    secondary_tags = side_surface_map[b]
                    primary_tags = side_surface_map[b.pair]
                    trans = self._boundary_translation(b, b.pair)
                    translation = self._translation_matrix(trans[0], trans[1], 0.0)
                    matched_secondary, matched_primary = self._get_periodic_surface_mapping(
                        secondary_tags, primary_tags, translation, rve_extent
                    )

                    if matched_secondary:
                        periodic_surface_pairs.append(
                            (matched_secondary, matched_primary, translation)
                        )
                    else:
                        print(
                            f"Warning: No matching periodic surfaces found for boundary {b.index} vs {b.pair.index}."
                        )

        if periodic_z:
            translation = self._translation_matrix(0.0, 0.0, thickness)
            matched_top, matched_bottom = self._get_periodic_surface_mapping(
                top_surface_tags, bottom_surface_tags, translation, max(rve_extent, thickness)
            )
            if matched_top:
                periodic_surface_pairs.append((matched_top, matched_bottom, translation))
            else:
                print("Warning: No matching periodic surfaces found for top vs bottom.")

        if matrix_volume_tags:
            p_matrix = gmsh.model.addPhysicalGroup(3, matrix_volume_tags)
            gmsh.model.setPhysicalName(3, p_matrix, "Matrix")
        if fiber_volume_tags:
            p_fibers = gmsh.model.addPhysicalGroup(3, fiber_volume_tags)
            gmsh.model.setPhysicalName(3, p_fibers, "Fibers")
        for gname, vtags in interphase_volume_groups.items():
            uniq_v = sorted(set(vtags))
            if uniq_v:
                p_inter = gmsh.model.addPhysicalGroup(3, uniq_v)
                gmsh.model.setPhysicalName(3, p_inter, gname)
        if surface_groups:
            self._add_surface_physical_groups(
                all_b_points,
                thickness,
                matrix_volume_tags,
                fiber_volume_tags,
                rve_extent,
                interphase_volume_groups=interphase_volume_groups,
            )
        if composite_surface_groups:
            self._add_composite_surface_physical_groups(
                all_b_points,
                thickness,
                rve_extent,
            )
        if anchor_node_groups:
            self._add_anchor_node_physical_groups(all_b_points, thickness, rve_extent)

        if mesh_controls is not None:
            prism_dom = PrismDomain3D(boundaries, thickness, periodic_z=bool(periodic_z))
            mat_set_e = set(matrix_volume_tags)
            fib_set_e = set(fiber_volume_tags)
            inter_sets_e = {
                gn: set(vt) for gn, vt in interphase_volume_groups.items() if vt
            }
            helper_e = _BasePackingMesher3D(self.mesh_name)
            iface_surfs_e = helper_e._collect_interface_surfaces(
                mat_set_e,
                fib_set_e,
                extra_vol_sets=inter_sets_e if inter_sets_e else None,
            )
            ext_surfs_e = sorted(
                set(bottom_surface_tags)
                | set(top_surface_tags)
                | {t for tlist in side_surface_map.values() for t in tlist}
            )
            coat_surfs_e: Optional[List[int]] = None
            coat_h_e: Optional[float] = None
            coat_dmin_e = 0.0
            coat_dmax_e: Optional[float] = None
            if coating is not None and all_interphase_vol_tags:
                coat_surfs_e = sorted(
                    {
                        abs(int(t))
                        for d, t in gmsh.model.getBoundary(
                            [(3, int(v)) for v in all_interphase_vol_tags],
                            combined=False,
                            oriented=False,
                            recursive=False,
                        )
                        if d == 2
                    }
                )
                min_t = coating.min_layer_thickness
                total_t = coating.total_thickness
                avg_r = float(np.mean([f.radius for f in fibers])) if fibers else min_t
                coat_h_e = min_t / float(max(coating.radial_elements, 1))
                coat_dmin_e = 0.5 * min_t
                coat_dmax_e = max(4.0 * total_t, 0.5 * avg_r)

            base_h_e = (
                float(mesh_size_factor)
                if mesh_size_factor
                else max(rve_extent / 12.0, 1e-12)
            )
            configure_gmsh_sizing_3d(
                mesh_controls,
                base_size=base_h_e,
                extent=float(np.linalg.norm(prism_dom.dims)),
                domain=prism_dom,
                interface_surfaces=iface_surfs_e,
                void_surfaces=[],
                exterior_surfaces=ext_surfs_e,
                coating_surfaces=coat_surfs_e,
                coating_size=coat_h_e,
                coating_dist_min=coat_dmin_e,
                coating_dist_max=coat_dmax_e,
                will_subdivide=use_hex_subdivide,
            )
            # Register 1D z=0 base curve periodic constraints BEFORE structured extrusion meshing;
            # 2D lateral extruded surfaces already carry Extrude constraints and get setPeriodic AFTER meshing.
            self._set_periodic_base_curve_constraints(boundaries, rve_extent, thickness)

            gmsh.option.setNumber("Mesh.ElementOrder", 1)
            gmsh.option.setNumber("Mesh.SubdivisionAlgorithm", 0)
            if resolved_et3 == "hex" and not use_hex_subdivide:
                rec_alg = (
                    2
                    if mesh_controls.recombination_algorithm == "blossom_full_quad"
                    else 1
                )
                gmsh.option.setNumber("Mesh.RecombineAll", 1)
                gmsh.option.setNumber("Mesh.RecombinationAlgorithm", rec_alg)
            else:
                gmsh.option.setNumber("Mesh.RecombineAll", 0)

            need_hex_fallback = False
            try:
                gmsh.model.mesh.generate(3)
                if resolved_et3 == "hex" and not use_hex_subdivide:
                    etypes_now = {int(t) for t in gmsh.model.mesh.getElementTypes(3)}
                    if etypes_now != {5}:
                        need_hex_fallback = True
            except Exception:
                if resolved_et3 == "hex" and not use_hex_subdivide:
                    need_hex_fallback = True
                else:
                    raise

            if need_hex_fallback:
                gmsh.option.setNumber("Mesh.RecombineAll", 0)
                gmsh.option.setNumber("Mesh.SubdivisionAlgorithm", 0)
                gmsh.model.remove()
                return self._build_and_write_mesh(
                    fibers=fibers,
                    boundaries=boundaries,
                    thickness=thickness,
                    mesh_size_factor=mesh_size_factor,
                    z_layers=z_layers,
                    visualize_gui=visualize_gui,
                    check_periodicity=check_periodicity,
                    periodic_z=periodic_z,
                    surface_groups=surface_groups,
                    composite_surface_groups=composite_surface_groups,
                    anchor_node_groups=anchor_node_groups,
                    uniform_mesh=uniform_mesh,
                    fiber_mesh_size=fiber_mesh_size,
                    matrix_mesh_size=matrix_mesh_size,
                    boundary_mesh_size=boundary_mesh_size,
                    interface_refinement_distance=interface_refinement_distance,
                    boundary_refinement_distance=boundary_refinement_distance,
                    recombine_prisms=False,
                    coating=coating,
                    mesh_controls=mesh_controls,
                    _force_hex_subdivide=True,
                )

            per_surf_tuples = [
                (
                    sec_t,
                    pri_t,
                    np.array([tr[3], tr[7], tr[11]], dtype=np.float64),
                )
                for sec_t, pri_t, tr in periodic_surface_pairs
            ]
            if not periodic_z and top_surface_tags and bottom_surface_tags:
                t_z_lock = self._translation_matrix(0.0, 0.0, thickness)
                mt_z, mb_z = self._get_periodic_surface_mapping(
                    top_surface_tags,
                    bottom_surface_tags,
                    t_z_lock,
                    max(rve_extent, thickness),
                )
                if mt_z:
                    per_surf_tuples.append(
                        (mt_z, mb_z, np.array([0.0, 0.0, float(thickness)], dtype=np.float64))
                    )

            pre_coords_e: Optional[np.ndarray] = None
            if use_hex_subdivide:
                pre_coords_e = (
                    np.asarray(gmsh.model.mesh.getNodes()[1], dtype=np.float64)
                    .reshape(-1, 3)
                    .copy()
                )
                gmsh.option.setNumber("Mesh.SubdivisionAlgorithm", 2)
                try:
                    gmsh.model.mesh.refine()
                finally:
                    gmsh.option.setNumber("Mesh.SubdivisionAlgorithm", 0)

            gmsh.option.setNumber("Mesh.RecombineAll", 0)
            apply_high_order_and_periodic_sync_3d(
                mesh_controls,
                extent=max(rve_extent, thickness),
                periodic_surface_pairs=per_surf_tuples,
                used_subdivision=use_hex_subdivide,
                pre_refine_coords=pre_coords_e,
                structured_extrusion=True,
            )
            if mesh_controls.element_order == 1 and not use_hex_subdivide:
                self._set_periodic_surface_constraints(periodic_surface_pairs)
        else:
            if coating is not None and all_interphase_vol_tags:
                self._apply_coating_radial_mesh_field(
                    coating=coating,
                    fibers=fibers,
                    interphase_volume_tags=all_interphase_vol_tags,
                    rve_extent=rve_extent,
                    mesh_size_factor=mesh_size_factor,
                    matrix_mesh_size=matrix_mesh_size if not uniform_mesh else None,
                    uniform_mesh=uniform_mesh,
                    fiber_mesh_size=fiber_mesh_size,
                    boundary_mesh_size=boundary_mesh_size,
                    interface_refinement_distance=interface_refinement_distance,
                    boundary_refinement_distance=boundary_refinement_distance,
                    boundaries=boundaries,
                    thickness=thickness,
                    fiber_volume_tags=fiber_volume_tags,
                )
                # Enforce periodic 1D correspondence on z=0 base curves before structured extrusion
                self._set_periodic_base_curve_constraints(boundaries, rve_extent, thickness)
            elif uniform_mesh and mesh_size_factor:
                gmsh.model.mesh.setSize(gmsh.model.getEntities(0), mesh_size_factor)
            elif not uniform_mesh:
                self._apply_material_mesh_sizes(
                    boundaries,
                    all_b_points,
                    thickness,
                    matrix_volume_tags,
                    fiber_volume_tags,
                    rve_extent,
                    mesh_size_factor,
                    fiber_mesh_size,
                    matrix_mesh_size,
                    boundary_mesh_size,
                    interface_refinement_distance,
                    boundary_refinement_distance,
                    periodic_surface_pairs,
                )

            gmsh.model.mesh.generate(3)

        if visualize_gui:
            gmsh.fltk.run()

        if check_periodicity:
            self._check_periodicity(
                periodic_surface_pairs,
                max(rve_extent, thickness) * (10.0 if mesh_controls is not None else 1.0),
            )

        if mesh_controls is None:
            self._set_periodic_surface_constraints(periodic_surface_pairs)

        prism_out = PrismDomain3D(boundaries, thickness, periodic_z=bool(periodic_z))
        helper_stat = _BasePackingMesher3D(self.mesh_name)
        stats = helper_stat._collect_mesh_statistics(
            matrix_vol_tags=matrix_volume_tags,
            inclusion_vol_tags=fiber_volume_tags,
            interphase_vol_groups=interphase_volume_groups if interphase_volume_groups else None,
            inclusion_group_name="Fibers",
        )
        physical_groups = tuple(
            (int(dim), gmsh.model.getPhysicalName(dim, tag))
            for dim, tag in gmsh.model.getPhysicalGroups()
        )
        per_pairs_named = [
            (
                f"pair_{idx}",
                sec_t,
                pri_t,
                np.array([tr[3], tr[7], tr[11]], dtype=np.float64),
            )
            for idx, (sec_t, pri_t, tr) in enumerate(periodic_surface_pairs)
        ]
        periodic_max_disc = helper_stat._verify_mesh_periodicity(
            periodic_pairs=per_pairs_named,
            extent=float(np.linalg.norm(prism_out.dims)),
            enforce_raise=False,
        )

        msh_path = self.mesh_name + ".msh"
        vtk_path = self.mesh_name + ".vtk"
        parent_dir = Path(msh_path).parent
        if str(parent_dir) not in ("", "."):
            parent_dir.mkdir(parents=True, exist_ok=True)
        gmsh.option.setNumber("Mesh.Binary", 0)
        gmsh.write(msh_path)
        gmsh.write(vtk_path)

        dom_vol = float(prism_out.volume)
        tot_vol = float(stats["total_volume"])
        mat_vol = float(stats["matrix_volume"])
        inc_vol = float(stats["inclusion_volume"])
        inter_vol = float(stats["interphase_volume"])
        ext_out = float(np.linalg.norm(prism_out.dims))
        return Mesh3DResult(
            msh_path=msh_path,
            vtk_path=vtk_path,
            inclusion_group_name="Fibers",
            num_nodes=int(stats["num_nodes"]),
            num_elements=int(stats["num_elements"]),
            matrix_volume=mat_vol,
            inclusion_volume=inc_vol,
            total_volume=tot_vol,
            mesh_volume_fraction=float(stats["mesh_volume_fraction"]),
            physical_groups=physical_groups,
            periodic_axes_enforced=prism_out.periodic_axes,
            periodic_max_discrepancies=periodic_max_disc,
            void_volume=0.0,
            void_volume_fraction=0.0,
            effective_inclusion_vf=inc_vol / dom_vol if dom_vol > 0.0 else 0.0,
            effective_matrix_vf=mat_vol / dom_vol if dom_vol > 0.0 else 0.0,
            interphase_volume=inter_vol,
            interphase_volume_fraction=inter_vol / dom_vol if dom_vol > 0.0 else 0.0,
            interphase_layer_volumes=tuple(stats["interphase_layer_volumes"]),
            num_interphase_elements=int(stats["num_interphase_elements"]),
            phase_volumes=dict(stats["phase_volumes"]),
            element_order=int(stats["element_order"]),
            element_types=tuple(stats["element_types"]),
            element_type_counts=dict(stats["element_type_counts"]),
            min_element_volume=float(stats["min_element_volume"]),
            max_element_volume=float(stats["max_element_volume"]),
            min_jacobian=float(stats["min_jacobian"]),
            max_jacobian=float(stats["max_jacobian"]),
            inverted_element_count=int(stats["inverted_element_count"]),
            periodicity_passed=bool(
                all(v <= max(ext_out * 1e-5, 1e-12) for v in periodic_max_disc.values())
            ),
        )

    def _order_boundary_chain(self, boundaries, scale_factor):
        ordered_chain = []
        remaining_boundaries = list(boundaries)
        if not remaining_boundaries:
            raise ValueError("No boundaries provided.")

        current_b = remaining_boundaries.pop(0)
        current_start = current_b.points[0] * scale_factor
        current_end = current_b.points[1] * scale_factor
        ordered_chain.append((current_b, current_start, current_end))

        while remaining_boundaries:
            found_idx = -1
            found_orientation = 0
            best_dist = 1e-4
            for i, b in enumerate(remaining_boundaries):
                p0 = b.points[0] * scale_factor
                p1 = b.points[1] * scale_factor
                d0 = np.linalg.norm(p0 - current_end)
                d1 = np.linalg.norm(p1 - current_end)
                if d0 < best_dist:
                    best_dist = d0
                    found_idx = i
                    found_orientation = 0
                if d1 < best_dist:
                    best_dist = d1
                    found_idx = i
                    found_orientation = 1

            if found_idx == -1:
                raise RuntimeError(
                    f"Could not find connected boundary in loop during meshing. Current tip: {current_end}"
                )

            b = remaining_boundaries.pop(found_idx)
            if found_orientation == 0:
                ordered_chain.append(
                    (b, b.points[0] * scale_factor, b.points[1] * scale_factor)
                )
                current_end = b.points[1] * scale_factor
            else:
                ordered_chain.append(
                    (b, b.points[1] * scale_factor, b.points[0] * scale_factor)
                )
                current_end = b.points[0] * scale_factor

        signed_area = 0.5 * sum(
            float(st[0] * en[1] - en[0] * st[1]) for _, st, en in ordered_chain
        )
        if signed_area < 0.0:
            ordered_chain = [
                (b, en, st) for b, st, en in reversed(ordered_chain)
            ]

        return ordered_chain

    def _add_fiber_disk(self, fiber: Fiber, scale_factor: float) -> int:
        return gmsh.model.occ.addDisk(
            fiber.center[0] * scale_factor,
            fiber.center[1] * scale_factor,
            0,
            fiber.radius * scale_factor,
            fiber.radius * scale_factor,
        )

    def _default_refinement_distance(
        self,
        mesh_size_factor,
        fiber_mesh_size,
        interface_refinement_distance,
    ):
        if interface_refinement_distance is not None:
            return interface_refinement_distance
        base_size = mesh_size_factor if mesh_size_factor is not None else 1.0
        fiber_size = fiber_mesh_size if fiber_mesh_size is not None else base_size
        return 3.0 * fiber_size

    def _add_refinement_partition_disks(
        self,
        fibers,
        rve_dimtag,
        scale_factor,
        refinement_distance,
        rve_extent,
    ):
        if refinement_distance <= 0:
            raise ValueError("interface_refinement_distance must be positive.")

        partition_disks = []
        min_radius = max(rve_extent * 1e-8, 1e-15)
        for fiber in self._get_all_fiber_copies(fibers):
            outer_radius = fiber.radius + refinement_distance
            partition_disks.append(
                gmsh.model.occ.addDisk(
                    fiber.center[0] * scale_factor,
                    fiber.center[1] * scale_factor,
                    0,
                    outer_radius * scale_factor,
                    outer_radius * scale_factor,
                )
            )

            inner_radius = fiber.radius - refinement_distance
            if inner_radius > min_radius:
                partition_disks.append(
                    gmsh.model.occ.addDisk(
                        fiber.center[0] * scale_factor,
                        fiber.center[1] * scale_factor,
                        0,
                        inner_radius * scale_factor,
                        inner_radius * scale_factor,
                    )
                )

        if not partition_disks:
            return []

        gmsh.model.occ.synchronize()
        clipped_partitions, _ = gmsh.model.occ.intersect(
            [(2, tag) for tag in partition_disks],
            [rve_dimtag],
            removeObject=True,
            removeTool=False,
        )
        gmsh.model.occ.synchronize()
        return [dt for dt in clipped_partitions if dt[0] == 2]

    def _add_boundary_refinement_partition(
        self,
        ordered_chain,
        rve_dimtag,
        scale_factor,
        boundary_refinement_distance,
    ):
        if boundary_refinement_distance <= 0:
            raise ValueError("boundary_refinement_distance must be positive.")

        delta_scaled = boundary_refinement_distance * scale_factor
        verts = [np.asarray(item[1], dtype=float) for item in ordered_chain]
        n_verts = len(verts)
        if n_verts < 3:
            return []

        signed_area = 0.5 * sum(
            verts[i][0] * verts[(i + 1) % n_verts][1]
            - verts[(i + 1) % n_verts][0] * verts[i][1]
            for i in range(n_verts)
        )
        if abs(signed_area) < 1e-15:
            return []
        orient = 1.0 if signed_area > 0 else -1.0

        edge_dirs = []
        inward_normals = []
        for i in range(n_verts):
            edge_vec = verts[(i + 1) % n_verts] - verts[i]
            edge_len = np.linalg.norm(edge_vec)
            if edge_len <= 1e-12:
                return []
            d_i = edge_vec / edge_len
            n_i = orient * np.array([-d_i[1], d_i[0]])
            edge_dirs.append(d_i)
            inward_normals.append(n_i)

        inset_verts = []
        for i in range(n_verts):
            prev_idx = (i - 1) % n_verts
            d_prev = edge_dirs[prev_idx]
            d_curr = edge_dirs[i]
            p_prev = verts[i] + delta_scaled * inward_normals[prev_idx]
            p_curr = verts[i] + delta_scaled * inward_normals[i]
            denom = d_prev[0] * d_curr[1] - d_prev[1] * d_curr[0]
            if abs(denom) < 1e-10:
                inset_verts.append(p_curr)
            else:
                diff = p_curr - p_prev
                t = (diff[0] * d_curr[1] - diff[1] * d_curr[0]) / denom
                inset_verts.append(p_prev + t * d_prev)

        for i in range(n_verts):
            inset_edge = inset_verts[(i + 1) % n_verts] - inset_verts[i]
            if np.dot(inset_edge, edge_dirs[i]) <= 1e-8:
                return []

        inset_signed_area = 0.5 * sum(
            inset_verts[i][0] * inset_verts[(i + 1) % n_verts][1]
            - inset_verts[(i + 1) % n_verts][0] * inset_verts[i][1]
            for i in range(n_verts)
        )
        if inset_signed_area * orient <= 1e-12:
            return []

        point_tags = [
            gmsh.model.occ.addPoint(float(pt[0]), float(pt[1]), 0.0)
            for pt in inset_verts
        ]
        line_tags = [
            gmsh.model.occ.addLine(point_tags[i], point_tags[(i + 1) % n_verts])
            for i in range(n_verts)
        ]
        wire = gmsh.model.occ.addWire(line_tags)
        face = gmsh.model.occ.addPlaneSurface([wire])
        gmsh.model.occ.synchronize()
        clipped, _ = gmsh.model.occ.intersect(
            [(2, face)],
            [rve_dimtag],
            removeObject=True,
            removeTool=False,
        )
        gmsh.model.occ.synchronize()
        return [dt for dt in clipped if dt[0] == 2]

    def _get_all_fiber_copies(self, fibers):
        all_fibers = []
        for f in fibers:
            all_fibers.append(f)
            all_fibers.extend(f.ghost_fibers)
        return all_fibers

    def _classify_volumes_with_interphase(
        self,
        matrix_surface_tags,
        fiber_surface_tags,
        interphase_2d_groups: Dict[str, List[int]],
        fiber_copies,
    ):
        matrix_surface_set = set(matrix_surface_tags)
        fiber_surface_set = set(fiber_surface_tags)
        interphase_2d_sets = {
            gname: set(stags) for gname, stags in interphase_2d_groups.items()
        }
        matrix_volume_tags = []
        fiber_volume_tags = []
        interphase_volume_groups: Dict[str, List[int]] = {
            gname: [] for gname in interphase_2d_groups
        }

        for _, tag in gmsh.model.getEntities(3):
            boundary_surfaces = {
                surface_tag
                for dim, surface_tag in gmsh.model.getBoundary(
                    [(3, tag)], oriented=False, recursive=False
                )
                if dim == 2
            }
            if boundary_surfaces & fiber_surface_set:
                fiber_volume_tags.append(tag)
                continue
            matched_inter = False
            for gname, sset in interphase_2d_sets.items():
                if boundary_surfaces & sset:
                    interphase_volume_groups[gname].append(tag)
                    matched_inter = True
                    break
            if matched_inter:
                continue
            if boundary_surfaces & matrix_surface_set:
                matrix_volume_tags.append(tag)
                continue

            com = np.array(gmsh.model.occ.getCenterOfMass(3, tag))
            if any(self._is_inside_fiber(com, f) for f in fiber_copies):
                fiber_volume_tags.append(tag)
            else:
                matrix_volume_tags.append(tag)
        return matrix_volume_tags, fiber_volume_tags, interphase_volume_groups

    def _apply_coating_radial_mesh_field(
        self,
        *,
        coating: CoatingSpec,
        fibers: List[PeriodicPrimaryFiber],
        interphase_volume_tags: List[int],
        rve_extent: float,
        mesh_size_factor: Optional[float],
        matrix_mesh_size: Optional[float],
        uniform_mesh: bool = True,
        fiber_mesh_size: Optional[float] = None,
        boundary_mesh_size: Optional[float] = None,
        interface_refinement_distance: Optional[float] = None,
        boundary_refinement_distance: Optional[float] = None,
        boundaries: Optional[List[LinearBoundary]] = None,
        thickness: Optional[float] = None,
        fiber_volume_tags: Optional[List[int]] = None,
    ) -> None:
        """Configure radial Distance+Threshold coating sizing (combined via Min when non-uniform)."""
        interphase_surfs = sorted(
            {
                abs(int(t))
                for d, t in gmsh.model.getBoundary(
                    [(3, int(v)) for v in interphase_volume_tags],
                    combined=False,
                    oriented=False,
                    recursive=False,
                )
                if d == 2
            }
        )
        min_t = coating.min_layer_thickness
        total_t = coating.total_thickness
        avg_r = float(np.mean([f.radius for f in fibers])) if fibers else min_t
        base_size = (
            float(mesh_size_factor)
            if mesh_size_factor
            else max(rve_extent / 12.0, total_t)
        )
        eff_mat_size = (
            float(matrix_mesh_size)
            if (not uniform_mesh and matrix_mesh_size is not None)
            else base_size
        )
        h_coat = min(eff_mat_size, min_t / float(max(coating.radial_elements, 1)))

        field_ids: List[int] = []
        min_active_size = h_coat
        max_active_size = eff_mat_size

        if interphase_surfs:
            f_dist = gmsh.model.mesh.field.add("Distance")
            gmsh.model.mesh.field.setNumbers(f_dist, "SurfacesList", interphase_surfs)
            gmsh.model.mesh.field.setNumber(f_dist, "Sampling", 100)

            f_thresh = gmsh.model.mesh.field.add("Threshold")
            gmsh.model.mesh.field.setNumber(f_thresh, "InField", f_dist)
            gmsh.model.mesh.field.setNumber(f_thresh, "SizeMin", h_coat)
            gmsh.model.mesh.field.setNumber(f_thresh, "SizeMax", eff_mat_size)
            gmsh.model.mesh.field.setNumber(f_thresh, "DistMin", 0.5 * min_t)
            gmsh.model.mesh.field.setNumber(
                f_thresh, "DistMax", max(4.0 * total_t, 0.5 * avg_r)
            )
            field_ids.append(f_thresh)

        if not uniform_mesh:
            fiber_size = float(fiber_mesh_size) if fiber_mesh_size is not None else base_size
            bnd_size = (
                float(boundary_mesh_size)
                if boundary_mesh_size is not None
                else min(fiber_size, eff_mat_size)
            )
            for name, size in [
                ("fiber_mesh_size", fiber_size),
                ("matrix_mesh_size", eff_mat_size),
                ("boundary_mesh_size", bnd_size),
            ]:
                if size <= 0.0:
                    raise ValueError(f"{name} must be positive.")

            iface_dist = self._default_refinement_distance(
                mesh_size_factor, fiber_size, interface_refinement_distance
            )
            bnd_dist = self._default_refinement_distance(
                mesh_size_factor, bnd_size, boundary_refinement_distance
            )
            min_active_size = min(min_active_size, fiber_size, bnd_size, eff_mat_size)
            max_active_size = max(max_active_size, fiber_size, bnd_size, eff_mat_size)

            if fiber_volume_tags and fiber_size < eff_mat_size:
                fiber_surfs = sorted(
                    {
                        abs(int(t))
                        for d, t in gmsh.model.getBoundary(
                            [(3, int(v)) for v in fiber_volume_tags],
                            combined=False,
                            oriented=False,
                            recursive=False,
                        )
                        if d == 2
                    }
                )
                if fiber_surfs:
                    f_fdist = gmsh.model.mesh.field.add("Distance")
                    gmsh.model.mesh.field.setNumbers(f_fdist, "SurfacesList", fiber_surfs)
                    gmsh.model.mesh.field.setNumber(f_fdist, "Sampling", 100)
                    f_fthresh = gmsh.model.mesh.field.add("Threshold")
                    gmsh.model.mesh.field.setNumber(f_fthresh, "InField", f_fdist)
                    gmsh.model.mesh.field.setNumber(f_fthresh, "SizeMin", fiber_size)
                    gmsh.model.mesh.field.setNumber(f_fthresh, "SizeMax", eff_mat_size)
                    gmsh.model.mesh.field.setNumber(f_fthresh, "DistMin", 0.0)
                    gmsh.model.mesh.field.setNumber(f_fthresh, "DistMax", iface_dist)
                    field_ids.append(f_fthresh)

            if boundaries and thickness is not None and bnd_size < eff_mat_size:
                xy_tol = max(rve_extent * 1e-7, 1e-15)
                z_tol = max(float(thickness) * 1e-7, 1e-15)
                ext_surfs: List[int] = []
                for _, stag in gmsh.model.getEntities(2):
                    com = np.asarray(gmsh.model.occ.getCenterOfMass(2, stag), dtype=np.float64)
                    if (
                        abs(float(com[2])) < z_tol
                        or abs(float(com[2]) - float(thickness)) < z_tol
                        or any(b.get_distance_to_fiber(com[:2]) < xy_tol for b in boundaries)
                    ):
                        ext_surfs.append(int(stag))
                if ext_surfs:
                    f_bdist = gmsh.model.mesh.field.add("Distance")
                    gmsh.model.mesh.field.setNumbers(f_bdist, "SurfacesList", sorted(ext_surfs))
                    gmsh.model.mesh.field.setNumber(f_bdist, "Sampling", 100)
                    f_bthresh = gmsh.model.mesh.field.add("Threshold")
                    gmsh.model.mesh.field.setNumber(f_bthresh, "InField", f_bdist)
                    gmsh.model.mesh.field.setNumber(f_bthresh, "SizeMin", bnd_size)
                    gmsh.model.mesh.field.setNumber(f_bthresh, "SizeMax", eff_mat_size)
                    gmsh.model.mesh.field.setNumber(f_bthresh, "DistMin", 0.0)
                    gmsh.model.mesh.field.setNumber(f_bthresh, "DistMax", bnd_dist)
                    field_ids.append(f_bthresh)

        if field_ids:
            if len(field_ids) == 1:
                bg_field = field_ids[0]
            else:
                bg_field = gmsh.model.mesh.field.add("Min")
                gmsh.model.mesh.field.setNumbers(bg_field, "FieldsList", field_ids)
            gmsh.model.mesh.field.setAsBackgroundMesh(bg_field)
            gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
            gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
            gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
            gmsh.option.setNumber("Mesh.MeshSizeMin", 0.25 * min_active_size)
            gmsh.option.setNumber("Mesh.MeshSizeMax", max_active_size)
        elif mesh_size_factor:
            gmsh.model.mesh.setSize(gmsh.model.getEntities(0), mesh_size_factor)

    def _set_periodic_base_curve_constraints(
        self,
        boundaries: List[LinearBoundary],
        rve_extent: float,
        thickness: float,
    ) -> None:
        """Apply periodic 1D constraints to ``z = 0`` boundary curves before structured extrusion."""
        xy_tol = max(rve_extent * 1e-6, 1e-15)
        z_tol = max(thickness * 1e-6, 1e-15)
        match_tol = max(rve_extent * 1e-4, 1e-15)
        b_curves: Dict[LinearBoundary, List[Tuple[int, np.ndarray]]] = {b: [] for b in boundaries}

        for _, ctag in gmsh.model.getEntities(1):
            com = np.asarray(gmsh.model.occ.getCenterOfMass(1, ctag), dtype=np.float64)
            if abs(float(com[2])) > z_tol:
                continue
            for b in boundaries:
                if b.get_distance_to_fiber(com[:2]) < xy_tol:
                    b_curves[b].append((int(ctag), com))
                    break

        for b in boundaries:
            if b.type == BoundaryType.PERIODIC and b.pair is not None:
                if hasattr(b, "index") and b.index < b.pair.index:
                    sec_list = b_curves[b]
                    prim_list = list(b_curves[b.pair])
                    trans = self._boundary_translation(b, b.pair)
                    trans_vec = np.array([float(trans[0]), float(trans[1]), 0.0], dtype=np.float64)
                    translation = self._translation_matrix(trans[0], trans[1], 0.0)
                    matched_s: List[int] = []
                    matched_p: List[int] = []
                    for s_tag, s_com in sec_list:
                        exp_p = s_com - trans_vec
                        best_i = -1
                        best_d = match_tol
                        for idx, (p_tag, p_com) in enumerate(prim_list):
                            d = float(np.linalg.norm(p_com - exp_p))
                            if d < best_d:
                                best_d = d
                                best_i = idx
                        if best_i != -1:
                            matched_s.append(s_tag)
                            matched_p.append(prim_list.pop(best_i)[0])
                    if matched_s:
                        gmsh.model.mesh.setPeriodic(1, matched_s, matched_p, translation)

    def _classify_volumes(self, matrix_surface_tags, fiber_surface_tags, fiber_copies):
        matrix_surface_tags = set(matrix_surface_tags)
        fiber_surface_tags = set(fiber_surface_tags)
        matrix_volume_tags = []
        fiber_volume_tags = []
        for _, tag in gmsh.model.getEntities(3):
            boundary_surfaces = {
                surface_tag
                for dim, surface_tag in gmsh.model.getBoundary(
                    [(3, tag)], oriented=False, recursive=False
                )
                if dim == 2
            }
            if boundary_surfaces & fiber_surface_tags:
                fiber_volume_tags.append(tag)
                continue
            if boundary_surfaces & matrix_surface_tags:
                matrix_volume_tags.append(tag)
                continue

            com = np.array(gmsh.model.occ.getCenterOfMass(3, tag))
            if any(self._is_inside_fiber(com, f) for f in fiber_copies):
                fiber_volume_tags.append(tag)
            else:
                matrix_volume_tags.append(tag)
        return matrix_volume_tags, fiber_volume_tags

    def _collect_periodic_surfaces(self, boundaries, rve_extent, thickness):
        tolerance = max(rve_extent * 1e-7, 1e-15)
        z_tolerance = max(thickness * 1e-7, 1e-15)
        side_surface_map = {b: [] for b in boundaries}
        bottom_surface_tags = []
        top_surface_tags = []

        for _, tag in gmsh.model.getEntities(2):
            com = np.array(gmsh.model.occ.getCenterOfMass(2, tag))
            if abs(com[2]) < z_tolerance:
                bottom_surface_tags.append(tag)
                continue
            if abs(com[2] - thickness) < z_tolerance:
                top_surface_tags.append(tag)
                continue

            for b in boundaries:
                dist = b.get_distance_to_fiber(np.array(com[:2]))
                if dist < tolerance:
                    side_surface_map[b].append(tag)

        return side_surface_map, bottom_surface_tags, top_surface_tags

    def _add_surface_physical_groups(
        self,
        boundary_points,
        thickness,
        matrix_volume_tags,
        fiber_volume_tags,
        rve_extent,
        interphase_volume_groups: Optional[Dict[str, List[int]]] = None,
    ):
        coords_min = np.min(boundary_points, axis=0)
        coords_max = np.max(boundary_points, axis=0)
        tolerance = max(max(rve_extent, thickness) * 1e-7, 1e-15)
        matrix_volume_tags = set(matrix_volume_tags)
        fiber_volume_tags = set(fiber_volume_tags)
        interphase_vol_sets = {
            gname: set(tags) for gname, tags in (interphase_volume_groups or {}).items()
        }
        grouped_surfaces: Dict[Tuple[str, str], List[int]] = {}
        mat_names = ["Matrix", "Fibers"] + list(interphase_vol_sets.keys())
        for mat_name in mat_names:
            for side in ("Left", "Right", "Bottom", "Top", "Front", "Back"):
                grouped_surfaces[(mat_name, side)] = []

        for _, tag in gmsh.model.getEntities(2):
            com = np.array(gmsh.model.occ.getCenterOfMass(2, tag))
            sides = self._surface_sides(com, coords_min, coords_max, thickness, tolerance)
            if not sides:
                continue

            material = self._surface_material(
                tag,
                matrix_volume_tags,
                fiber_volume_tags,
                interphase_vol_sets=interphase_vol_sets,
            )
            if material is None:
                continue

            for side in sides:
                grouped_surfaces[(material, side)].append(tag)

        for (material, side), surface_tags in grouped_surfaces.items():
            if not surface_tags:
                continue
            group = gmsh.model.addPhysicalGroup(2, surface_tags)
            gmsh.model.setPhysicalName(2, group, f"{material}_{side}")

    def _add_composite_surface_physical_groups(
        self,
        boundary_points,
        thickness,
        rve_extent,
    ):
        coords_min = np.min(boundary_points, axis=0)
        coords_max = np.max(boundary_points, axis=0)
        tolerance = max(max(rve_extent, thickness) * 1e-7, 1e-15)
        grouped_surfaces = {
            "left": [],
            "right": [],
            "bottom": [],
            "top": [],
            "front": [],
            "back": [],
        }

        for _, tag in gmsh.model.getEntities(2):
            com = np.array(gmsh.model.occ.getCenterOfMass(2, tag))
            sides = self._surface_sides(com, coords_min, coords_max, thickness, tolerance)
            for side in sides:
                grouped_surfaces[side.lower()].append(tag)

        for side, surface_tags in grouped_surfaces.items():
            if not surface_tags:
                continue
            group = gmsh.model.addPhysicalGroup(2, surface_tags)
            gmsh.model.setPhysicalName(2, group, f"composite_{side}")

    def _add_anchor_node_physical_groups(self, boundary_points, thickness, rve_extent):
        coords_min = np.min(boundary_points, axis=0)
        coords_max = np.max(boundary_points, axis=0)
        tolerance = max(rve_extent * 1e-6, 1e-15)
        rect_targets = {
            "anchor_xyz": np.array([coords_min[0], coords_min[1], 0.0]),
            "anchor_yz": np.array([coords_max[0], coords_min[1], 0.0]),
            "anchor_z": np.array([coords_min[0], coords_max[1], 0.0]),
        }

        try:
            anchor_tags = {
                name: self._find_nearest_point_entity(target, tolerance)
                for name, target in rect_targets.items()
            }
        except RuntimeError:
            # General polygonal cross-section fallback: select 3 non-collinear z=0 boundary vertices
            z0_candidates = []
            unique_bpts = np.unique(np.round(boundary_points, decimals=12), axis=0)
            for _, tag in gmsh.model.getEntities(0):
                coords = np.array(gmsh.model.getValue(0, tag, []))
                if abs(coords[2]) <= tolerance:
                    dists = np.linalg.norm(unique_bpts - coords[:2], axis=1)
                    if np.min(dists) <= tolerance * 10.0:
                        z0_candidates.append((tag, coords))

            if len(z0_candidates) < 3:
                for _, tag in gmsh.model.getEntities(0):
                    coords = np.array(gmsh.model.getValue(0, tag, []))
                    if abs(coords[2]) <= tolerance:
                        z0_candidates.append((tag, coords))

            if len(z0_candidates) < 3:
                raise RuntimeError(
                    "Could not find 3 geometric points on z=0 for anchor node groups."
                )

            tag_xyz, c_xyz = min(
                z0_candidates, key=lambda item: (float(item[1][1]), float(item[1][0]))
            )
            rem_1 = [item for item in z0_candidates if item[0] != tag_xyz]
            tag_yz, c_yz = min(
                rem_1,
                key=lambda item: (
                    round(abs(float(item[1][1] - c_xyz[1])) / max(rve_extent, 1e-15), 6),
                    -float(item[1][0]),
                ),
            )
            base_vec = c_yz[:2] - c_xyz[:2]
            base_len = np.linalg.norm(base_vec)
            if base_len <= tolerance:
                raise RuntimeError("Degenerate anchor points selected on z=0.")
            rem_2 = [item for item in rem_1 if item[0] != tag_yz]
            tag_z, _ = max(
                rem_2,
                key=lambda item: abs(
                    base_vec[0] * (item[1][1] - c_xyz[1])
                    - base_vec[1] * (item[1][0] - c_xyz[0])
                )
                / base_len,
            )
            anchor_tags = {
                "anchor_xyz": tag_xyz,
                "anchor_yz": tag_yz,
                "anchor_z": tag_z,
            }

        for name, point_tag in anchor_tags.items():
            group = gmsh.model.addPhysicalGroup(0, [point_tag])
            gmsh.model.setPhysicalName(0, group, name)

    def _find_nearest_point_entity(self, target, tolerance):
        best_tag = None
        best_dist = np.inf
        for _, tag in gmsh.model.getEntities(0):
            coords = np.array(gmsh.model.getValue(0, tag, []))
            dist = np.linalg.norm(coords - target)
            if dist < best_dist:
                best_dist = dist
                best_tag = tag

        if best_tag is None or best_dist > tolerance:
            raise RuntimeError(
                "Could not find geometric point for anchor node group near "
                f"{target.tolist()}."
            )
        return best_tag

    def _surface_sides(self, com, coords_min, coords_max, thickness, tolerance):
        sides = []
        if abs(com[0] - coords_min[0]) < tolerance:
            sides.append("Left")
        if abs(com[0] - coords_max[0]) < tolerance:
            sides.append("Right")
        if abs(com[2]) < tolerance:
            sides.append("Bottom")
        if abs(com[2] - thickness) < tolerance:
            sides.append("Top")
        if abs(com[1] - coords_min[1]) < tolerance:
            sides.append("Front")
        if abs(com[1] - coords_max[1]) < tolerance:
            sides.append("Back")
        return sides

    def _surface_material(
        self,
        surface_tag,
        matrix_volume_tags,
        fiber_volume_tags,
        interphase_vol_sets: Optional[Dict[str, set]] = None,
    ):
        adjacent_volumes, _ = gmsh.model.getAdjacencies(2, surface_tag)
        adjacent_volumes = set(int(tag) for tag in adjacent_volumes)
        if adjacent_volumes & fiber_volume_tags:
            return "Fibers"
        if interphase_vol_sets:
            for gname, vset in interphase_vol_sets.items():
                if adjacent_volumes & vset:
                    return gname
        if adjacent_volumes & matrix_volume_tags:
            return "Matrix"
        return None

    def _apply_material_mesh_sizes(
        self,
        boundaries,
        boundary_points,
        thickness,
        matrix_volume_tags,
        fiber_volume_tags,
        rve_extent,
        mesh_size_factor,
        fiber_mesh_size,
        matrix_mesh_size,
        boundary_mesh_size,
        interface_refinement_distance,
        boundary_refinement_distance,
        periodic_surface_pairs,
    ):
        base_size = mesh_size_factor if mesh_size_factor is not None else 1.0
        fiber_size = fiber_mesh_size if fiber_mesh_size is not None else base_size
        matrix_size = matrix_mesh_size if matrix_mesh_size is not None else base_size
        boundary_size = (
            boundary_mesh_size
            if boundary_mesh_size is not None
            else min(fiber_size, matrix_size)
        )
        for name, size in [
            ("fiber_mesh_size", fiber_size),
            ("matrix_mesh_size", matrix_size),
            ("boundary_mesh_size", boundary_size),
        ]:
            if size <= 0:
                raise ValueError(f"{name} must be positive.")

        tolerance = max(rve_extent * 1e-7, 1e-15)
        z_tolerance = max(thickness * 1e-7, 1e-15)
        matrix_volume_tags = set(matrix_volume_tags)
        fiber_volume_tags = set(fiber_volume_tags)

        interface_points = set()
        exterior_points = set()

        for _, tag in gmsh.model.getEntities(2):
            points = self._get_surface_boundary_points(tag)
            adjacent_volumes, _ = gmsh.model.getAdjacencies(2, tag)
            adjacent_volumes = set(int(volume_tag) for volume_tag in adjacent_volumes)

            has_matrix = bool(adjacent_volumes & matrix_volume_tags)
            has_fiber = bool(adjacent_volumes & fiber_volume_tags)
            if has_matrix and has_fiber:
                interface_points.update(points)

            com = np.array(gmsh.model.occ.getCenterOfMass(2, tag))
            is_exterior = (
                abs(com[2]) < z_tolerance
                or abs(com[2] - thickness) < z_tolerance
                or any(
                    b.get_distance_to_fiber(np.array(com[:2])) < tolerance
                    for b in boundaries
                )
            )
            if is_exterior:
                exterior_points.update(points)

        gmsh.option.setNumber("Mesh.Algorithm", 6)
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 1)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
        gmsh.option.setNumber("Mesh.MeshSizeMin", min(fiber_size, matrix_size, boundary_size))
        gmsh.option.setNumber("Mesh.MeshSizeMax", matrix_size)

        gmsh.model.mesh.setSize(gmsh.model.getEntities(0), matrix_size)
        if interface_points:
            gmsh.model.mesh.setSize([(0, tag) for tag in interface_points], fiber_size)
        if exterior_points:
            gmsh.model.mesh.setSize([(0, tag) for tag in exterior_points], boundary_size)

    def _set_periodic_surface_constraints(self, periodic_surface_pairs):
        for secondary_tags, primary_tags, translation in periodic_surface_pairs:
            try:
                gmsh.model.mesh.setPeriodic(2, secondary_tags, primary_tags, translation)
            except Exception as err:
                print(f"Warning: Could not set GMSH periodic metadata: {err}")

    def _get_surface_boundary_points(self, surface_tag):
        return {
            point_tag
            for dim, point_tag in gmsh.model.getBoundary(
                [(2, surface_tag)], oriented=False, recursive=True
            )
            if dim == 0
        }

    def _boundary_translation(self, secondary_boundary, primary_boundary):
        mid_s = (secondary_boundary.points[0] + secondary_boundary.points[1]) / 2.0
        mid_p = (primary_boundary.points[0] + primary_boundary.points[1]) / 2.0
        return mid_s - mid_p

    def _translation_matrix(self, tx, ty, tz):
        return [
            1,
            0,
            0,
            tx,
            0,
            1,
            0,
            ty,
            0,
            0,
            1,
            tz,
            0,
            0,
            0,
            1,
        ]

    def _is_inside_fiber(self, point_3d, fiber):
        dist = np.linalg.norm(np.array(point_3d[:2]) - fiber.center)
        return dist < fiber.radius * (1.0 - 1e-6)

    def _get_periodic_surface_mapping(
        self,
        secondary_tags: List[int],
        primary_tags: List[int],
        translation: List[float],
        rve_extent: float,
    ) -> Tuple[List[int], List[int]]:
        matched_secondary = []
        matched_primary = []
        remaining_primaries = list(primary_tags)
        trans_vec = np.array(translation[3:12:4])
        tolerance = max(rve_extent * 1e-5, 1e-15)

        for s_tag in secondary_tags:
            s_com = np.array(gmsh.model.occ.getCenterOfMass(2, s_tag))
            expected_p_com = s_com - trans_vec

            best_idx = -1
            min_dist = tolerance
            for i, p_tag in enumerate(remaining_primaries):
                p_com = np.array(gmsh.model.occ.getCenterOfMass(2, p_tag))
                dist = np.linalg.norm(p_com - expected_p_com)
                if dist < min_dist:
                    min_dist = dist
                    best_idx = i

            if best_idx != -1:
                matched_secondary.append(s_tag)
                matched_primary.append(remaining_primaries[best_idx])
                remaining_primaries.pop(best_idx)

        return matched_secondary, matched_primary

    def _check_periodicity(self, periodic_surface_pairs, rve_extent):
        tolerance = max(rve_extent * 1e-6, 1e-15)
        message = None
        for secondary_tags, primary_tags, translation in periodic_surface_pairs:
            secondary_coords = self._get_unique_surface_nodes(secondary_tags)
            primary_coords = self._get_unique_surface_nodes(primary_tags)
            if len(secondary_coords) == 0 or len(primary_coords) == 0:
                continue

            trans_vec = np.array(translation[3:12:4])
            translated_primary = primary_coords + trans_vec
            tree = KDTree(secondary_coords)
            dists, _ = tree.query(translated_primary, k=1)
            unmatched = np.where(dists > tolerance)[0]
            if len(unmatched) > 0:
                raise RuntimeError(
                    "Periodic 3D mesh verification failed. "
                    f"Unmatched nodes: {len(unmatched)}; "
                    f"max discrepancy: {np.max(dists[unmatched]):.2e}"
                )

            avg_dist = np.mean(dists) if len(dists) > 0 else 0.0
            message = f"3D periodic check passed (avg dist: {avg_dist:.2e})"
            print(message)
        return message

    def _get_unique_surface_nodes(self, surface_tags):
        nodes = {}
        for tag in surface_tags:
            node_tags, coords, _ = gmsh.model.mesh.getNodes(
                2, tag, includeBoundary=True
            )
            for i, node_tag in enumerate(node_tags):
                nodes[int(node_tag)] = coords[3 * i : 3 * i + 3]
        return np.array(list(nodes.values()))

    @staticmethod
    def _planar_face_green_area_and_com(
        stag: int, normal: np.ndarray, plane_point: np.ndarray
    ) -> Tuple[float, np.ndarray]:
        """Exact 2D Green's theorem net area and 3D COM on an arbitrary oriented plane."""
        from fiber_matrix.meshing.gmsh_mesher_3d_packing import _sample_curve_points

        n = np.asarray(normal, dtype=np.float64)
        n = n / max(float(np.linalg.norm(n)), 1e-15)
        ref = (
            np.array([1.0, 0.0, 0.0], dtype=np.float64)
            if abs(float(n[0])) < 0.85
            else np.array([0.0, 1.0, 0.0], dtype=np.float64)
        )
        u_hat = ref - float(np.dot(ref, n)) * n
        u_hat /= max(float(np.linalg.norm(u_hat)), 1e-15)
        v_hat = np.cross(n, u_hat)

        curves = gmsh.model.getBoundary([(2, int(stag))], oriented=True, recursive=False)
        signed_2a = 0.0
        mu = 0.0
        mv = 0.0
        for dim, signed_c in curves:
            if dim != 1:
                continue
            ctag = abs(int(signed_c))
            pts = _sample_curve_points(ctag, n_curved=257, reverse=(signed_c < 0))
            rel = pts - plane_point[np.newaxis, :]
            u = rel @ u_hat
            v = rel @ v_hat
            cross = u[:-1] * v[1:] - u[1:] * v[:-1]
            signed_2a += float(np.sum(cross))
            mu += float(np.sum((u[:-1] + u[1:]) * cross))
            mv += float(np.sum((v[:-1] + v[1:]) * cross))

        if abs(signed_2a) <= 1e-30:
            com_occ = np.asarray(gmsh.model.occ.getCenterOfMass(2, int(stag)), dtype=np.float64)
            area_occ = abs(float(gmsh.model.occ.getMass(2, int(stag))))
            return area_occ, com_occ

        cu = mu / (3.0 * signed_2a)
        cv = mv / (3.0 * signed_2a)
        com_3d = plane_point + cu * u_hat + cv * v_hat
        return 0.5 * abs(signed_2a), com_3d

    def _build_and_write_mesh_with_voids(
        self,
        *,
        fibers: List[PeriodicPrimaryFiber],
        boundaries: List[LinearBoundary],
        thickness: float,
        mesh_size_factor: float,
        visualize_gui: bool,
        check_periodicity: bool,
        periodic_z: bool,
        surface_groups: bool,
        composite_surface_groups: bool,
        anchor_node_groups: bool,
        uniform_mesh: bool,
        fiber_mesh_size: float,
        matrix_mesh_size: float,
        boundary_mesh_size: float,
        interface_refinement_distance: float,
        boundary_refinement_distance: float,
        voids: list,
        void_surface_group: bool,
        void_mesh_size: float,
        mirror_across_symmetric,
        coating: Optional[CoatingSpec] = None,
        mesh_controls: Optional[MeshControls] = None,
    ):
        """Build extruded 3D fiber/matrix prism with subtracted 3D NURBS voids in normalized OCC."""
        from pathlib import Path
        from fiber_matrix.meshing.gmsh_mesher_3d_packing import (
            Mesh3DResult,
            _BasePackingMesher3D,
            _exact_surface_geometry,
            _rescale_msh_periodic_section,
            _translation_matrix,
        )
        from fiber_matrix.models.void_3d import PrismDomain3D

        helper = _BasePackingMesher3D(self.mesh_name)
        prism = PrismDomain3D(boundaries, thickness, periodic_z=bool(periodic_z))
        origin = prism.origin.copy()
        extent = float(np.linalg.norm(prism.dims))
        scale_factor = 1.0 / extent
        scaled_prism_vol = float(prism.volume * (scale_factor**3))
        lz_scaled = float(thickness * scale_factor)

        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add(self.mesh_name)

        # 1. Build normalized 2D polygon wire/face shifted by -origin[:2]
        def _build_norm_prism_face() -> int:
            ordered = self._order_boundary_chain(boundaries, 1.0)
            pts_norm = [(np.asarray(item[1], dtype=np.float64) - origin[:2]) * scale_factor for item in ordered]
            pt_tags = [gmsh.model.occ.addPoint(float(p[0]), float(p[1]), 0.0) for p in pts_norm]
            n_p = len(pt_tags)
            l_tags = [gmsh.model.occ.addLine(pt_tags[i], pt_tags[(i + 1) % n_p]) for i in range(n_p)]
            w_tag = gmsh.model.occ.addWire(l_tags)
            return int(gmsh.model.occ.addPlaneSurface([w_tag]))

        rve_face = _build_norm_prism_face()
        coords_min = origin[:2]
        coords_max = prism.max_corner[:2]
        extra_extent = coating.max_outer_extent_increase if coating is not None else 0.0
        cum_thicknesses = coating.cumulative_thicknesses if coating is not None else ()
        cum_offsets = coating.cumulative_offsets if coating is not None else ()
        max_r = max((f.radius for f in fibers), default=0.0) + extra_extent

        def _overlaps_bbox(f) -> bool:
            tol = (f.radius + extra_extent) * 1.05
            return not (
                f.center[0] < coords_min[0] - tol
                or f.center[0] > coords_max[0] + tol
                or f.center[1] < coords_min[1] - tol
                or f.center[1] > coords_max[1] + tol
            )

        def _add_norm_disk(f) -> int:
            cx = (float(f.center[0]) - float(origin[0])) * scale_factor
            cy = (float(f.center[1]) - float(origin[1])) * scale_factor
            return int(gmsh.model.occ.addDisk(cx, cy, 0.0, f.radius * scale_factor, f.radius * scale_factor))

        fiber_disks: List[int] = []
        coating_layer_disks: List[List[int]] = (
            [[] for _ in range(coating.num_layers)] if coating is not None else []
        )

        def _add_norm_coating_disks(f) -> None:
            for k, (ct, coff) in enumerate(zip(cum_thicknesses, cum_offsets)):
                cx = (float(f.center[0]) + coff[0] - float(origin[0])) * scale_factor
                cy = (float(f.center[1]) + coff[1] - float(origin[1])) * scale_factor
                rk = (float(f.radius) + ct) * scale_factor
                coating_layer_disks[k].append(int(gmsh.model.occ.addDisk(cx, cy, 0.0, rk, rk)))

        for f in fibers:
            if hasattr(f, "calc_ghost_fibers"):
                f.calc_ghost_fibers(boundaries, max_fiber_radius=max_r)
            if _overlaps_bbox(f):
                fiber_disks.append(_add_norm_disk(f))
                if coating is not None:
                    _add_norm_coating_disks(f)
            for g in getattr(f, "ghost_fibers", []):
                if _overlaps_bbox(g):
                    fiber_disks.append(_add_norm_disk(g))
                    if coating is not None:
                        _add_norm_coating_disks(g)

        rve_dimtag = (2, rve_face)
        if fiber_disks:
            clipped_fibs, _ = gmsh.model.occ.intersect(
                [(2, t) for t in fiber_disks], [rve_dimtag], removeObject=True, removeTool=False
            )
            clipped_fibs_2d = [dt for dt in clipped_fibs if dt[0] == 2]
        else:
            clipped_fibs_2d = []

        clipped_layers_2d: List[List[Tuple[int, int]]] = []
        for l_disks in coating_layer_disks:
            if l_disks:
                c_l, _ = gmsh.model.occ.intersect(
                    [(2, t) for t in l_disks], [rve_dimtag], removeObject=True, removeTool=False
                )
                clipped_layers_2d.append([dt for dt in c_l if dt[0] == 2])
            else:
                clipped_layers_2d.append([])

        flat_layers_2d = [dt for cl in clipped_layers_2d for dt in cl]
        tools_2d = clipped_fibs_2d + flat_layers_2d
        inter_2d_groups: Dict[str, List[int]] = {}
        if tools_2d:
            _, out_map_2d = gmsh.model.occ.fragment([rve_dimtag], tools_2d)
            cursor_2d = 1
            n_f2d = len(clipped_fibs_2d)
            fib_2d_tags = sorted(
                {dt[1] for mapped in out_map_2d[cursor_2d : cursor_2d + n_f2d] for dt in mapped if dt[0] == 2}
            )
            cursor_2d += n_f2d
            claimed_2d = set(fib_2d_tags)
            if coating is not None:
                layer_names = coating.layer_group_names()
                for k, cl in enumerate(clipped_layers_2d):
                    n_l = len(cl)
                    raw_l = {
                        dt[1]
                        for mapped in out_map_2d[cursor_2d : cursor_2d + n_l]
                        for dt in mapped
                        if dt[0] == 2
                    }
                    cursor_2d += n_l
                    excl_l = sorted(raw_l - claimed_2d)
                    claimed_2d.update(excl_l)
                    if excl_l:
                        inter_2d_groups.setdefault(layer_names[k], []).extend(excl_l)
            rve_2d_tags = {dt[1] for dt in out_map_2d[0] if dt[0] == 2}
            mat_2d_tags = sorted(rve_2d_tags - claimed_2d)
            all_inter_2d = sorted(claimed_2d - set(fib_2d_tags))
        else:
            mat_2d_tags = [rve_face]
            fib_2d_tags = []
            all_inter_2d = []

        # 2. Extrude 2D fragmented surfaces into 3D solids (unstructured, no z_layers constraint)
        all_2d = [(2, t) for t in mat_2d_tags + fib_2d_tags + all_inter_2d]
        gmsh.model.occ.extrude(all_2d, 0.0, 0.0, lz_scaled)
        gmsh.model.occ.synchronize()

        # Classify extruded 3D volumes via base surface adjacency
        mat_2d_set = set(mat_2d_tags)
        fib_2d_set = set(fib_2d_tags)
        inter_2d_sets = {gn: set(st) for gn, st in inter_2d_groups.items()}
        raw_mat_vols: List[int] = []
        raw_fib_vols: List[int] = []
        raw_inter_vols: Dict[str, List[int]] = {gn: [] for gn in inter_2d_groups}
        for _, vtag in gmsh.model.getEntities(3):
            iv = int(vtag)
            bsurfs = {
                int(st)
                for d, st in gmsh.model.getBoundary([(3, iv)], oriented=False, recursive=False)
                if d == 2
            }
            if bsurfs & fib_2d_set:
                raw_fib_vols.append(iv)
                continue
            matched_i = False
            for gn, sset in inter_2d_sets.items():
                if bsurfs & sset:
                    raw_inter_vols[gn].append(iv)
                    matched_i = True
                    break
            if matched_i:
                continue
            if bsurfs & mat_2d_set:
                raw_mat_vols.append(iv)
            else:
                raw_mat_vols.append(iv)

        # 3. Build unpartitioned outer prism tool to clip void solids cleanly
        outer_face = _build_norm_prism_face()
        ext_outer = gmsh.model.occ.extrude([(2, outer_face)], 0.0, 0.0, lz_scaled)
        outer_vols = [dt for dt in ext_outer if dt[0] == 3]

        eff_mirror = bool(mirror_across_symmetric) if mirror_across_symmetric is not None else False
        void_vols = helper._build_nurbs_body_solids(
            voids, prism, scale_factor, mirror_across_symmetric=eff_mirror
        )
        sliver_tol = 1e-12 * scaled_prism_vol
        clipped_void_3d, _ = helper._clip_solids_to_domain(void_vols, outer_vols, sliver_tol)
        gmsh.model.occ.remove(outer_vols + [(2, outer_face)], recursive=True)

        # 4. Pre-trim voids by intact fibers/interphases, then General Fuse across prism + voids
        inter_group_order = list(raw_inter_vols.keys())
        inter_flat = [v for gn in inter_group_order for v in raw_inter_vols[gn]]
        solid_inc_dts = [(3, v) for v in raw_fib_vols + inter_flat]
        if clipped_void_3d and solid_inc_dts:
            clipped_void_3d, _ = helper._trim_voids_by_solids(
                clipped_void_3d, solid_inc_dts, sliver_tol
            )
        prism_objs = [(3, v) for v in raw_mat_vols + raw_fib_vols + inter_flat]
        inter_vol_groups: Dict[str, List[int]] = {}
        if clipped_void_3d:
            _, out_map_3d = gmsh.model.occ.fragment(prism_objs, clipped_void_3d)
            n_m = len(raw_mat_vols)
            n_f = len(raw_fib_vols)
            mat_mapped = {
                dt[1] for mapped in out_map_3d[:n_m] for dt in mapped if dt[0] == 3
            }
            fib_mapped = {
                dt[1] for mapped in out_map_3d[n_m : n_m + n_f] for dt in mapped if dt[0] == 3
            }
            cur3 = n_m + n_f
            raw_inter_mapped: List[Tuple[str, set]] = []
            for gn in inter_group_order:
                n_g = len(raw_inter_vols[gn])
                g_set = {
                    dt[1]
                    for mapped in out_map_3d[cur3 : cur3 + n_g]
                    for dt in mapped
                    if dt[0] == 3
                }
                cur3 += n_g
                raw_inter_mapped.append((gn, g_set))
            raw_void_tags = {
                dt[1] for mapped in out_map_3d[cur3:] for dt in mapped if dt[0] == 3
            }
            all_inter_m = set()
            for _, g_set in raw_inter_mapped:
                all_inter_m.update(g_set)
            # Voids subtract ONLY from the Matrix — fibers and interphases stay intact.
            void_vol_tags = raw_void_tags - fib_mapped - all_inter_m
            for vtag in list((mat_mapped | fib_mapped | all_inter_m) - void_vol_tags):
                if abs(float(gmsh.model.occ.getMass(3, vtag))) <= sliver_tol:
                    void_vol_tags.add(vtag)
            if void_vol_tags:
                gmsh.model.occ.remove(
                    [(3, t) for t in sorted(void_vol_tags)], recursive=True
                )
            fiber_vol_tags = sorted(fib_mapped - void_vol_tags)
            claimed3 = set(fiber_vol_tags) | set(void_vol_tags)
            for gn, g_set in raw_inter_mapped:
                excl_g = sorted(g_set - claimed3)
                claimed3.update(excl_g)
                if excl_g:
                    inter_vol_groups[gn] = excl_g
            matrix_vol_tags = sorted(mat_mapped - claimed3)
        else:
            matrix_vol_tags = sorted(raw_mat_vols)
            fiber_vol_tags = sorted(raw_fib_vols)
            for gn in inter_group_order:
                if raw_inter_vols[gn]:
                    inter_vol_groups[gn] = sorted(raw_inter_vols[gn])

        gmsh.model.occ.synchronize()
        matrix_vol_tags, fiber_vol_tags = helper._cleanup_after_void_cut(
            matrix_vol_tags=matrix_vol_tags,
            inclusion_vol_tags=fiber_vol_tags,
            scaled_domain_vol=scaled_prism_vol,
            prune_floating_islands=True,
            extra_vol_groups=inter_vol_groups if inter_vol_groups else None,
        )

        # 5. Collect surface sample points & metadata and pair periodic lateral + top/bottom faces BEFORE meshing
        mat_set = set(matrix_vol_tags)
        fib_set = set(fiber_vol_tags)
        inter_vol_sets = {gn: set(vt) for gn, vt in inter_vol_groups.items() if vt}
        all_inter_vol_set = {v for vt in inter_vol_groups.values() for v in vt}
        surf_records = []
        for _, stag in gmsh.model.getEntities(2):
            istag = int(stag)
            bbox_lo, bbox_hi, plane_lo, plane_hi, com_raw = _exact_surface_geometry(istag)
            uv_min, uv_max = gmsh.model.getParametrizationBounds(2, istag)
            us = np.linspace(float(uv_min[0]), float(uv_max[0]), 5, dtype=np.float64)
            vs = np.linspace(float(uv_min[1]), float(uv_max[1]), 5, dtype=np.float64)
            uu, vv = np.meshgrid(us, vs, indexing="ij")
            uv_flat = np.column_stack((uu.ravel(), vv.ravel())).ravel()
            s_pts = np.asarray(gmsh.model.getValue(2, istag, uv_flat), dtype=np.float64).reshape(-1, 3)
            v_pts = [
                gmsh.model.getValue(0, int(vt), [])
                for d, vt in gmsh.model.getBoundary([(2, istag)], oriented=False, recursive=True)
                if d == 0
            ]
            if v_pts:
                s_pts = np.vstack((s_pts, np.asarray(v_pts, dtype=np.float64).reshape(-1, 3)))
            adj_v = {int(v) for v in gmsh.model.getAdjacencies(2, istag)[0]}
            if adj_v & fib_set:
                mat_cls = "Fibers"
            else:
                mat_cls = None
                for gn, vset in inter_vol_sets.items():
                    if adj_v & vset:
                        mat_cls = gn
                        break
                if mat_cls is None and (adj_v & mat_set):
                    mat_cls = "Matrix"
            surf_records.append((istag, mat_cls, bbox_lo, bbox_hi, plane_lo, plane_hi, com_raw, s_pts))

        # Normalized prism planar boundaries
        norm_faces = []
        for pf in prism.boundaries:
            p_norm = (pf.point - origin) * scale_factor
            norm_faces.append((pf, p_norm, pf.inward_normal))

        face_tol = 1e-6
        match_tol = 1e-4

        def _surfaces_on_norm_plane(p_pt: np.ndarray, n_vec: np.ndarray):
            hits = []
            for istag, mat_cls, _, _, _, _, _, s_pts in surf_records:
                d = np.abs((s_pts - p_pt[np.newaxis, :]) @ n_vec)
                if float(np.max(d)) <= face_tol:
                    area_g, com_g = self._planar_face_green_area_and_com(istag, n_vec, p_pt)
                    hits.append((istag, mat_cls, area_g, com_g))
            return hits

        periodic_pairs_norm = []
        # Pair 2D periodic boundary edges
        for b in prism.boundaries_2d:
            if b.type is BoundaryType.PERIODIC and b.pair is not None and b.index < b.pair.index:
                p0_min = (np.asarray(b.points[0], dtype=np.float64) - origin[:2]) * scale_factor
                n_min = np.array([b.get_move_vector()[0], b.get_move_vector()[1], 0.0], dtype=np.float64)
                p0_max = (np.asarray(b.pair.points[0], dtype=np.float64) - origin[:2]) * scale_factor
                n_max = np.array([b.pair.get_move_vector()[0], b.pair.get_move_vector()[1], 0.0], dtype=np.float64)

                min_surfs = _surfaces_on_norm_plane(np.array([p0_min[0], p0_min[1], 0.0]), n_min)
                max_surfs = _surfaces_on_norm_plane(np.array([p0_max[0], p0_max[1], 0.0]), n_max)
                pv2 = b.get_periodic_vector()
                if pv2 is None:
                    continue
                # Vector from min_face (b) to max_face (b.pair)
                shift_norm = np.array([pv2[0] * scale_factor, pv2[1] * scale_factor, 0.0], dtype=np.float64)

                rem = list(min_surfs)
                m_max: List[int] = []
                m_min: List[int] = []
                for s_max_tag, s_max_mat, s_max_area, s_max_com in max_surfs:
                    exp_com = s_max_com - shift_norm
                    best_i = -1
                    best_d = match_tol
                    for idx, (s_min_tag, s_min_mat, s_min_area, s_min_com) in enumerate(rem):
                        if s_max_mat != s_min_mat:
                            continue
                        if abs(s_max_area - s_min_area) > max(1e-3 * max(s_max_area, s_min_area), 1e-8):
                            continue
                        cd = float(np.linalg.norm(exp_com - s_min_com))
                        if cd <= best_d:
                            best_d = cd
                            best_i = idx
                    if best_i != -1:
                        m_max.append(s_max_tag)
                        m_min.append(rem.pop(best_i)[0])

                if check_periodicity and (
                    len(m_max) == 0
                    or len(m_max) != len(max_surfs)
                    or len(max_surfs) != len(min_surfs)
                ):
                    raise RuntimeError(
                        f"Periodic surface pairing failed on extruded boundary {b.index} vs {b.pair.index}."
                    )
                if m_max:
                    tmat = _translation_matrix(shift_norm[0], shift_norm[1], shift_norm[2])
                    helper._set_periodic_with_occ_fallback(2, m_max, m_min, tmat)
                    periodic_pairs_norm.append((f"edge_{b.index}", m_max, m_min, shift_norm))

        if periodic_z:
            min_z_surfs = _surfaces_on_norm_plane(
                np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])
            )
            max_z_surfs = _surfaces_on_norm_plane(
                np.array([0.0, 0.0, lz_scaled]), np.array([0.0, 0.0, -1.0])
            )
            shift_z = np.array([0.0, 0.0, lz_scaled], dtype=np.float64)
            rem_z = list(min_z_surfs)
            mz_max: List[int] = []
            mz_min: List[int] = []
            for s_max_tag, s_max_mat, s_max_area, s_max_com in max_z_surfs:
                exp_com = s_max_com - shift_z
                best_i = -1
                best_d = match_tol
                for idx, (s_min_tag, s_min_mat, s_min_area, s_min_com) in enumerate(rem_z):
                    if s_max_mat != s_min_mat:
                        continue
                    if abs(s_max_area - s_min_area) > max(1e-3 * max(s_max_area, s_min_area), 1e-8):
                        continue
                    cd = float(np.linalg.norm(exp_com - s_min_com))
                    if cd <= best_d:
                        best_d = cd
                        best_i = idx
                if best_i != -1:
                    mz_max.append(s_max_tag)
                    mz_min.append(rem_z.pop(best_i)[0])
            if check_periodicity and (
                len(mz_max) == 0
                or len(mz_max) != len(max_z_surfs)
                or len(max_z_surfs) != len(min_z_surfs)
            ):
                raise RuntimeError("Periodic surface pairing failed on extruded top vs bottom faces.")
            if mz_max:
                tmat_z = _translation_matrix(0.0, 0.0, lz_scaled)
                helper._set_periodic_with_occ_fallback(2, mz_max, mz_min, tmat_z)
                periodic_pairs_norm.append(("z", mz_max, mz_min, shift_z))

        # 6. Physical groups
        exterior_set: set = set()
        for _, p_pt, n_vec in norm_faces:
            for s_tag, _, _, _ in _surfaces_on_norm_plane(p_pt, n_vec):
                exterior_set.add(s_tag)

        interface_surfs = helper._collect_interface_surfaces(
            mat_set, fib_set, extra_vol_sets=inter_vol_sets if inter_vol_sets else None
        )
        void_surfs = helper._collect_void_surfaces(
            mat_set, fib_set | all_inter_vol_set, exterior_set
        )
        coating_surfs: List[int] = []
        if all_inter_vol_set:
            coating_surfs = sorted(
                {
                    abs(int(t))
                    for d, t in gmsh.model.getBoundary(
                        [(3, v) for v in sorted(all_inter_vol_set)],
                        combined=False,
                        oriented=False,
                        recursive=False,
                    )
                    if d == 2
                }
            )

        if matrix_vol_tags:
            pg = gmsh.model.addPhysicalGroup(3, matrix_vol_tags)
            gmsh.model.setPhysicalName(3, pg, "Matrix")
        if fiber_vol_tags:
            pg = gmsh.model.addPhysicalGroup(3, fiber_vol_tags)
            gmsh.model.setPhysicalName(3, pg, "Fibers")
        for gn, vtags in inter_vol_groups.items():
            if vtags:
                pg = gmsh.model.addPhysicalGroup(3, sorted(vtags))
                gmsh.model.setPhysicalName(3, pg, gn)

        norm_max = (prism.max_corner - origin) * scale_factor
        if surface_groups or composite_surface_groups:
            side_specs = (
                (0, 0.0, "Left", "left"),
                (0, float(norm_max[0]), "Right", "right"),
                (1, 0.0, "Front", "front"),
                (1, float(norm_max[1]), "Back", "back"),
                (2, 0.0, "Bottom", "bottom"),
                (2, lz_scaled, "Top", "top"),
            )
            grouped_mat: dict = {}
            grouped_comp: dict = {sl: [] for _, _, _, sl in side_specs}
            for istag, mat_cls, _, _, plo, phi, _, _ in surf_records:
                for ax, coord, scap, slow in side_specs:
                    if abs(float(plo[ax]) - coord) < face_tol and abs(float(phi[ax]) - coord) < face_tol:
                        grouped_comp[slow].append(istag)
                        if mat_cls is not None:
                            grouped_mat.setdefault((mat_cls, scap), []).append(istag)
            if surface_groups:
                for mat_n in ("Matrix", "Fibers") + tuple(inter_vol_groups.keys()):
                    for _, _, scap, _ in side_specs:
                        tlist = grouped_mat.get((mat_n, scap))
                        if tlist:
                            pg = gmsh.model.addPhysicalGroup(2, sorted(tlist))
                            gmsh.model.setPhysicalName(2, pg, f"{mat_n}_{scap}")
            if composite_surface_groups:
                for _, _, _, slow in side_specs:
                    tlist = grouped_comp[slow]
                    if tlist:
                        pg = gmsh.model.addPhysicalGroup(2, sorted(tlist))
                        gmsh.model.setPhysicalName(2, pg, f"composite_{slow}")

        if void_surface_group and void_surfs:
            pg = gmsh.model.addPhysicalGroup(2, sorted(void_surfs))
            gmsh.model.setPhysicalName(2, pg, "VoidSurface")

        if anchor_node_groups:
            pts_0d = [
                (int(tag), np.asarray(gmsh.model.getValue(0, tag, []), dtype=np.float64))
                for _, tag in gmsh.model.getEntities(0)
            ]
            from fiber_matrix.models.boundary_3d import BoxDomain3D as _Box3D

            norm_bbox = _Box3D(dims=norm_max, origin=(0.0, 0.0, 0.0))
            anchors = helper._select_noncollinear_anchor_points(pts_0d, norm_bbox, 1e-5)
            for aname, atag in anchors.items():
                pg = gmsh.model.addPhysicalGroup(0, [atag])
                gmsh.model.setPhysicalName(0, pg, aname)

        # 7. Mesh sizing & 3D generation with periodic 1D/2D sync
        def _s(v):
            return None if v is None else float(v) * scale_factor

        avg_fib_r = float(np.mean([f.radius for f in fibers])) if fibers else None
        avg_void_r = (
            float(np.mean([v.shape.compute_shape_metrics().equivalent_radius for v in voids]))
            if voids
            else None
        )
        feat_r = (
            min(avg_fib_r, avg_void_r)
            if (avg_fib_r is not None and avg_void_r is not None)
            else (avg_fib_r if avg_fib_r is not None else avg_void_r)
        )

        coat_ms_scaled = None
        coat_min_t_scaled = None
        coat_tot_t_scaled = None
        if coating is not None and coating_surfs:
            coat_min_t_scaled = coating.min_layer_thickness * scale_factor
            coat_tot_t_scaled = coating.total_thickness * scale_factor
            coat_ms_scaled = coat_min_t_scaled / float(max(coating.radial_elements, 1))

        has_inc_v = bool(fiber_vol_tags or all_inter_vol_set or void_surfs)
        resolved_et3_v = (
            mesh_controls.resolved_element_type_3d(extruded=True, has_3d_voids=True)
            if mesh_controls is not None
            else "tet"
        )
        scaled_controls_v = (
            mesh_controls.scaled(scale_factor) if mesh_controls is not None else None
        )

        if scaled_controls_v is not None:
            sc_feat = _s(feat_r)
            auto_norm_h = (
                float(np.clip(0.4 * sc_feat, 1.0 / 40.0, 1.0 / 6.0))
                if (has_inc_v and sc_feat is not None and sc_feat > 0.0)
                else (1.0 / 8.0)
            )
            base_norm_h = (
                _s(mesh_size_factor) if mesh_size_factor is not None else auto_norm_h
            )
            from fiber_matrix.models.boundary_3d import BoxDomain3D as _Box3D_s

            norm_dom_s = _Box3D_s(dims=norm_max, origin=(0.0, 0.0, 0.0))
            configure_gmsh_sizing_3d(
                scaled_controls_v,
                base_size=base_norm_h,
                extent=1.0,
                domain=norm_dom_s,
                interface_surfaces=interface_surfs,
                void_surfaces=void_surfs,
                exterior_surfaces=sorted(exterior_set),
                coating_surfaces=coating_surfs if coating_surfs else None,
                coating_size=coat_ms_scaled,
                coating_dist_min=0.5 * coat_min_t_scaled if coat_min_t_scaled is not None else 0.0,
                coating_dist_max=(
                    max(4.0 * coat_tot_t_scaled, 0.5 * (sc_feat or coat_tot_t_scaled))
                    if coat_tot_t_scaled is not None
                    else None
                ),
                will_subdivide=(resolved_et3_v == "hex"),
            )
        else:
            helper._configure_mesh_sizing(
                extent=1.0,
                avg_inclusion_radius=_s(feat_r),
                has_inclusions=has_inc_v,
                uniform_mesh=uniform_mesh,
                mesh_size_factor=_s(mesh_size_factor),
                inclusion_mesh_size=_s(fiber_mesh_size),
                void_mesh_size=_s(void_mesh_size),
                matrix_mesh_size=_s(matrix_mesh_size),
                boundary_mesh_size=_s(boundary_mesh_size),
                interface_refinement_distance=_s(interface_refinement_distance),
                boundary_refinement_distance=_s(boundary_refinement_distance),
                interface_surfaces=interface_surfs,
                void_surfaces=void_surfs,
                exterior_surfaces=sorted(exterior_set),
                coating_surfaces=coating_surfs if coating_surfs else None,
                coating_mesh_size=coat_ms_scaled,
                coating_min_thickness=coat_min_t_scaled,
                coating_total_thickness=coat_tot_t_scaled,
            )

        gmsh.option.setNumber("Mesh.ElementOrder", 1)
        gmsh.option.setNumber("Mesh.RecombineAll", 0)
        gmsh.option.setNumber("Mesh.SubdivisionAlgorithm", 0)
        gmsh.option.setNumber("Mesh.Algorithm3D", 1)
        gmsh.option.setNumber("Mesh.Optimize", 1)
        helper._generate_3d_mesh_with_periodic_sync(periodic_pairs_norm)
        if periodic_pairs_norm:
            helper._snap_periodic_slave_nodes(periodic_pairs_norm, 1.0)

        per_surf_v = [
            (max_t, min_t, sh) for _, max_t, min_t, sh in periodic_pairs_norm
        ]
        used_subdiv_v = False
        pre_coords_v: Optional[np.ndarray] = None
        if scaled_controls_v is not None and resolved_et3_v == "hex":
            pre_coords_v = (
                np.asarray(gmsh.model.mesh.getNodes()[1], dtype=np.float64)
                .reshape(-1, 3)
                .copy()
            )
            gmsh.option.setNumber("Mesh.SubdivisionAlgorithm", 2)
            try:
                gmsh.model.mesh.refine()
                used_subdiv_v = True
            finally:
                gmsh.option.setNumber("Mesh.SubdivisionAlgorithm", 0)

        if scaled_controls_v is not None:
            apply_high_order_and_periodic_sync_3d(
                scaled_controls_v,
                extent=1.0,
                periodic_surface_pairs=per_surf_v,
                used_subdivision=used_subdiv_v,
                pre_refine_coords=pre_coords_v,
            )

        # 8. Restore physical coordinates
        inv_scale = 1.0 / scale_factor
        phys_affine = [
            inv_scale, 0.0, 0.0, float(origin[0]),
            0.0, inv_scale, 0.0, float(origin[1]),
            0.0, 0.0, inv_scale, float(origin[2]),
            0.0, 0.0, 0.0, 1.0,
        ]
        gmsh.model.mesh.affineTransform(phys_affine)

        if visualize_gui:
            gmsh.fltk.run()

        periodic_pairs_phys = [
            (pname, max_t, min_t, sh * inv_scale)
            for pname, max_t, min_t, sh in periodic_pairs_norm
        ]
        periodic_max_disc = helper._verify_mesh_periodicity(
            periodic_pairs=periodic_pairs_phys,
            extent=extent,
            enforce_raise=check_periodicity,
        )

        stats = helper._collect_mesh_statistics(
            matrix_vol_tags=matrix_vol_tags,
            inclusion_vol_tags=fiber_vol_tags,
            interphase_vol_groups=inter_vol_groups if inter_vol_groups else None,
            inclusion_group_name="Fibers",
        )
        physical_groups = tuple(
            (int(dim), gmsh.model.getPhysicalName(dim, tag))
            for dim, tag in gmsh.model.getPhysicalGroups()
        )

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

        dom_vol = float(prism.volume)
        tot_vol = float(stats["total_volume"])
        mat_vol = float(stats["matrix_volume"])
        inc_vol = float(stats["inclusion_volume"])
        inter_vol = float(stats["interphase_volume"])
        void_vol = max(0.0, dom_vol - tot_vol)
        return Mesh3DResult(
            msh_path=msh_path,
            vtk_path=vtk_path,
            inclusion_group_name="Fibers",
            num_nodes=int(stats["num_nodes"]),
            num_elements=int(stats["num_elements"]),
            matrix_volume=mat_vol,
            inclusion_volume=inc_vol,
            total_volume=tot_vol,
            mesh_volume_fraction=float(stats["mesh_volume_fraction"]),
            physical_groups=physical_groups,
            periodic_axes_enforced=prism.periodic_axes,
            periodic_max_discrepancies=periodic_max_disc,
            void_volume=void_vol,
            void_volume_fraction=void_vol / dom_vol if dom_vol > 0.0 else 0.0,
            effective_inclusion_vf=inc_vol / dom_vol if dom_vol > 0.0 else 0.0,
            effective_matrix_vf=mat_vol / dom_vol if dom_vol > 0.0 else 0.0,
            interphase_volume=inter_vol,
            interphase_volume_fraction=inter_vol / dom_vol if dom_vol > 0.0 else 0.0,
            interphase_layer_volumes=tuple(stats["interphase_layer_volumes"]),
            num_interphase_elements=int(stats["num_interphase_elements"]),
            phase_volumes=dict(stats["phase_volumes"]),
            element_order=int(stats["element_order"]),
            element_types=tuple(stats["element_types"]),
            element_type_counts=dict(stats["element_type_counts"]),
            min_element_volume=float(stats["min_element_volume"]),
            max_element_volume=float(stats["max_element_volume"]),
            min_jacobian=float(stats["min_jacobian"]),
            max_jacobian=float(stats["max_jacobian"]),
            inverted_element_count=int(stats["inverted_element_count"]),
            periodicity_passed=bool(
                all(v <= max(extent * 1e-5, 1e-12) for v in periodic_max_disc.values())
            ),
        )
