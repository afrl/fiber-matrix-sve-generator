from dataclasses import replace as _dc_replace
import math
from pathlib import Path
import sys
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
    Mesh2DResult,
    MeshControls,
    apply_mesh_controls_elements_2d,
    compute_gmsh_2d_surface_metrics,
    configure_gmsh_sizing_2d,
)
from fiber_matrix.models.boundary import LinearBoundary, BoundaryType
from fiber_matrix.models.coating import CoatingSpec
from fiber_matrix.models.fiber import Fiber, PeriodicPrimaryFiber


class GmshMesher:
    """Handles meshing of the RVE using GMSH."""

    def __init__(self, mesh_name: str = "FiberMatrixRVE"):
        """
        Parameters
        ----------
        mesh_name : str, optional
            The name prefix for generated mesh files. Default is "FiberMatrixRVE".
        """
        self.mesh_name = mesh_name
        self._check_gmsh()

    def _check_gmsh(self):
        """Checks if the gmsh library is imported.

        Raises
        ------
        ImportError
            If gmsh is not available.
        """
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
        mesh_size_factor: float = 1.0,
        visualize_gui: bool = False,
        check_periodicity: bool = False,
        *,
        coating: Optional[CoatingSpec] = None,
        cohesive_interfaces: Optional[Sequence[Tuple[str, str]]] = None,
        cohesive_group_names: Optional[Dict[Tuple[str, str], str]] = None,
        mesh_controls: Optional[MeshControls] = None,
    ) -> Mesh2DResult:
        """Creates the mesh using GMSH.

        Parameters
        ----------
        fibers : List[PeriodicPrimaryFiber]
            List of fibers to include in the mesh.
        boundaries : List[LinearBoundary]
            List of boundaries defining the RVE.
        mesh_size_factor : float, optional
            Factor to control mesh refinement. Default is 1.0.
        visualize_gui : bool, optional
            If True, launches GMSH GUI to visualize the geometry/mesh. Default is False.
        check_periodicity : bool, optional
            If True, asserts that the generated mesh nodes on periodic boundaries match. Default is False.
        coating : Optional[CoatingSpec], optional
            Optional single- or multi-layer fiber coating / interphase specification.
        cohesive_interfaces : Optional[Sequence[Tuple[str, str]]], optional
            Optional list of ``(group_a, group_b)`` material interface pairs along which
            to insert post-meshing zero-thickness ``quad4`` cohesive zone elements.
        cohesive_group_names : Optional[Dict[Tuple[str, str], str]], optional
            Optional custom physical group names for emitted cohesive zones.

        Notes
        -----
        To ensure robust boolean operations (OpenCASCADE kernel), the geometry is temporarily
        scaled up such that the RVE extent is order ~1.0. This avoids precision issues with
        very small coordinates (e.g. 1e-6). The geometry is scaled back to original size
        after boolean fragmenting and before mesh generation.
        """

        if not boundaries:
            raise ValueError("No boundaries provided.")
        if coating is not None and not isinstance(coating, CoatingSpec):
            raise ValueError(
                f"coating must be a CoatingSpec instance or None, got {type(coating).__name__}."
            )
        if mesh_controls is not None and not isinstance(mesh_controls, MeshControls):
            raise ValueError(
                f"mesh_controls must be a MeshControls instance or None, got {type(mesh_controls).__name__}."
            )
        if mesh_controls is not None and cohesive_interfaces:
            mesh_controls.validate_cohesive_compatibility(
                has_cohesive_or_cracks=True, dim=2
            )

        gmsh.initialize()
        try:
            result = self._build_and_write_mesh(
                fibers=fibers,
                boundaries=boundaries,
                mesh_size_factor=mesh_size_factor,
                visualize_gui=visualize_gui,
                check_periodicity=check_periodicity,
                coating=coating,
                mesh_controls=mesh_controls,
            )
        finally:
            if gmsh.isInitialized():
                gmsh.finalize()

        if cohesive_interfaces:
            from fiber_matrix.meshing.cohesive import insert_cohesive_elements

            coh_res = insert_cohesive_elements(
                self.mesh_name + ".msh",
                cohesive_interfaces,
                output_msh_path=self.mesh_name + ".msh",
                output_vtk_path=self.mesh_name + ".vtk",
                cohesive_group_names=cohesive_group_names,
                domain=boundaries,
            )
            existing_pgs = list(result.physical_groups)
            for cg in coh_res.cohesive_groups:
                if (2, cg) not in existing_pgs:
                    existing_pgs.append((2, cg))
            result = _dc_replace(
                result,
                num_nodes=coh_res.num_nodes_after,
                physical_groups=tuple(existing_pgs),
            )

        return result

    def _build_and_write_mesh(
        self,
        fibers: List[PeriodicPrimaryFiber],
        boundaries: List[LinearBoundary],
        mesh_size_factor: float,
        visualize_gui: bool,
        check_periodicity: bool,
        coating: Optional[CoatingSpec] = None,
        mesh_controls: Optional[MeshControls] = None,
    ) -> Mesh2DResult:
        gmsh.model.add(self.mesh_name)

        # Gather all points for scaling extent
        all_b_points = []
        for b in boundaries:
            all_b_points.append(b.points[0])
            all_b_points.append(b.points[1])
        all_b_points = np.array(all_b_points)

        # Boolean operations require the points to be sufficiently large in magnitude
        rve_extent = np.linalg.norm(
            np.max(all_b_points, axis=0) - np.min(all_b_points, axis=0)
        )
        if rve_extent <= 0:
            raise ValueError("RVE boundary extent must be positive.")
        scale_factor = 1.0 / rve_extent

        # Sort boundaries to form a continuous loop
        ordered_chain = []  # List of (LinearBoundary, start_point, end_point)
        remaining_boundaries = list(boundaries)

        current_b = remaining_boundaries.pop(0)
        current_start = current_b.points[0] * scale_factor
        current_end = current_b.points[1] * scale_factor

        ordered_chain.append((current_b, current_start, current_end))

        # Iteratively find the next connected boundary (closest endpoint within tolerance)
        while remaining_boundaries:
            found_idx = -1
            found_orientation = 0  # 0: p0->p1, 1: p1->p0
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

        # Ensure counter-clockwise orientation so the 2D OCC plane surface has +z normal
        signed_scaled_area = 0.5 * sum(
            float(st[0] * en[1] - en[0] * st[1]) for _, st, en in ordered_chain
        )
        if signed_scaled_area < 0.0:
            ordered_chain = [
                (b, en, st) for b, st, en in reversed(ordered_chain)
            ]
            signed_scaled_area = -signed_scaled_area
        rve_area = float(signed_scaled_area) / (scale_factor * scale_factor)

        # Create GMSH Lines
        occ_line_tags = []
        first_pt_tag = gmsh.model.occ.addPoint(
            ordered_chain[0][1][0], ordered_chain[0][1][1], 0
        )
        prev_pt_tag = first_pt_tag

        for i in range(len(ordered_chain)):
            item = ordered_chain[i]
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

        # 2. Add Fibers (and optional Coating Layer Disks)
        fiber_disks = []
        coating_layer_disks: List[List[int]] = (
            [[] for _ in range(coating.num_layers)] if coating is not None else []
        )
        cum_thicknesses = coating.cumulative_thicknesses if coating is not None else ()
        cum_offsets = coating.cumulative_offsets if coating is not None else ()
        extra_extent = coating.max_outer_extent_increase if coating is not None else 0.0

        coords_min = np.min(all_b_points, axis=0)
        coords_max = np.max(all_b_points, axis=0)
        max_r = max((f.radius for f in fibers), default=0.0) + extra_extent

        def overlaps_bbox(f):
            tol = (f.radius + extra_extent) * 1.05
            return not (
                f.center[0] < coords_min[0] - tol
                or f.center[0] > coords_max[0] + tol
                or f.center[1] < coords_min[1] - tol
                or f.center[1] > coords_max[1] + tol
            )

        def add_fiber_disk(f):
            return gmsh.model.occ.addDisk(
                f.center[0] * scale_factor,
                f.center[1] * scale_factor,
                0,
                f.radius * scale_factor,
                f.radius * scale_factor,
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
                fiber_disks.append(add_fiber_disk(f))
                if coating is not None:
                    add_coating_disks(f)
            for g in getattr(f, "ghost_fibers", []):
                if overlaps_bbox(g):
                    fiber_disks.append(add_fiber_disk(g))
                    if coating is not None:
                        add_coating_disks(g)

        gmsh.model.occ.synchronize()

        if visualize_gui:
            gmsh.fltk.run()

        rve_dimtag = (2, rve_face)
        fiber_dimtags = [(2, t) for t in fiber_disks]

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
                    [(2, t) for t in layer_disks],
                    [rve_dimtag],
                    removeObject=True,
                    removeTool=False,
                )
                clipped_layers_dimtags.append([dt for dt in clipped_k if dt[0] == 2])
                gmsh.model.occ.synchronize()
            else:
                clipped_layers_dimtags.append([])

        if visualize_gui:
            gmsh.fltk.run()

        all_tool_dimtags = list(clipped_fibers_dimtags)
        for clipped_k in clipped_layers_dimtags:
            all_tool_dimtags.extend(clipped_k)

        if all_tool_dimtags:
            out_dimtags, out_dimtags_map = gmsh.model.occ.fragment(
                [rve_dimtag], all_tool_dimtags
            )
            if not out_dimtags_map:
                raise RuntimeError(
                    f"GMSH Fragment operation returned empty map. "
                    f"rve_dimtag={rve_dimtag}, # tools={len(all_tool_dimtags)}"
                )
        else:
            out_dimtags = [rve_dimtag]
            out_dimtags_map = [[rve_dimtag]]

        # Scale the geometry back to its original size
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
        if visualize_gui:
            gmsh.fltk.run()

        # 5. Identify Matrix, Fibers, and optional Interphase layers (strict priority order)
        cursor = 1
        fiber_surface_tags = set()
        for i in range(len(clipped_fibers_dimtags)):
            for dt in out_dimtags_map[cursor + i]:
                if dt[0] == 2:
                    fiber_surface_tags.add(dt[1])
        cursor += len(clipped_fibers_dimtags)

        claimed_tags = set(fiber_surface_tags)
        interphase_group_tags: Dict[str, List[int]] = {}
        if coating is not None:
            layer_names = coating.layer_group_names()
            for k, clipped_k in enumerate(clipped_layers_dimtags):
                raw_k = set()
                for i in range(len(clipped_k)):
                    for dt in out_dimtags_map[cursor + i]:
                        if dt[0] == 2:
                            raw_k.add(dt[1])
                cursor += len(clipped_k)
                exclusive_k = sorted(raw_k - claimed_tags)
                claimed_tags.update(exclusive_k)
                gname = layer_names[k]
                interphase_group_tags.setdefault(gname, []).extend(exclusive_k)

        rve_related_tags = {
            dt[1] for dt in out_dimtags_map[0] if dt[0] == 2
        }

        final_matrix_tags = sorted(rve_related_tags - claimed_tags)
        final_fiber_tags = sorted(fiber_surface_tags)
        all_interphase_tags = sorted(claimed_tags - fiber_surface_tags)

        gmsh.model.occ.synchronize()

        # 6. Apply Periodic Conditions
        lines = gmsh.model.getEntities(1)
        boundary_line_map = {b: [] for b in boundaries}

        boundary_dist_tolerance = max(rve_extent * 1e-7, 1e-15)

        for l in lines:
            tag = l[1]
            com = gmsh.model.occ.getCenterOfMass(1, tag)
            for b in boundaries:
                dist = b.get_distance_to_fiber(np.array(com[:2]))
                if dist < boundary_dist_tolerance:
                    boundary_line_map[b].append(tag)

        for b in boundaries:
            if b.type == BoundaryType.PERIODIC and b.pair is not None:
                if hasattr(b, "index") and b.index < b.pair.index:
                    secondary_tags = boundary_line_map[b]
                    primary_tags = boundary_line_map[b.pair]

                    mid_s = (b.points[0] + b.points[1]) / 2.0
                    mid_p = (b.pair.points[0] + b.pair.points[1]) / 2.0
                    trans = mid_s - mid_p

                    translation = [
                        1,
                        0,
                        0,
                        trans[0],
                        0,
                        1,
                        0,
                        trans[1],
                        0,
                        0,
                        1,
                        0,
                        0,
                        0,
                        0,
                        1,
                    ]

                    if secondary_tags and primary_tags:
                        matched_secondary, matched_primary = (
                            self._get_periodic_boundary_mapping(
                                secondary_tags, primary_tags, translation, rve_extent
                            )
                        )

                        if matched_secondary:
                            if len(matched_secondary) != len(secondary_tags) or len(
                                matched_primary
                            ) != len(primary_tags):
                                print(
                                    f"Warning: Partial periodic match for boundary {b.index} vs {b.pair.index}. Matched {len(matched_secondary)} segments."
                                )
                                print(
                                    f"  Total Secondary: {len(secondary_tags)}, Total Primary: {len(primary_tags)}"
                                )

                            gmsh.model.mesh.setPeriodic(
                                1, matched_secondary, matched_primary, translation
                            )
                        else:
                            print(
                                f"Warning: No matching periodic segments found for boundary {b.index} vs {b.pair.index}."
                            )

        # 7. Physical Groups and Generation
        if final_matrix_tags:
            p_matrix = gmsh.model.addPhysicalGroup(2, final_matrix_tags)
            gmsh.model.setPhysicalName(2, p_matrix, "Matrix")

        if final_fiber_tags:
            p_fibers = gmsh.model.addPhysicalGroup(2, final_fiber_tags)
            gmsh.model.setPhysicalName(2, p_fibers, "Fibers")

        for gname, gtags in interphase_group_tags.items():
            uniq_tags = sorted(set(gtags))
            if uniq_tags:
                p_inter = gmsh.model.addPhysicalGroup(2, uniq_tags)
                gmsh.model.setPhysicalName(2, p_inter, gname)

        if mesh_controls is not None:
            eff_base_h = (
                float(mesh_size_factor)
                if mesh_size_factor
                else max(rve_extent / 16.0, 1e-12)
            )
            coat_curves: Optional[List[int]] = None
            coat_h: Optional[float] = None
            coat_dmin = 0.0
            coat_dmax: Optional[float] = None
            if coating is not None and all_interphase_tags:
                coat_curves = sorted(
                    {
                        abs(int(t))
                        for d, t in gmsh.model.getBoundary(
                            [(2, tag) for tag in all_interphase_tags],
                            combined=False,
                            oriented=False,
                            recursive=False,
                        )
                        if d == 1
                    }
                )
                min_t = coating.min_layer_thickness
                total_t = coating.total_thickness
                avg_r = float(np.mean([f.radius for f in fibers])) if fibers else min_t
                coat_h = min_t / float(max(coating.radial_elements, 1))
                coat_dmin = 0.5 * min_t
                coat_dmax = max(4.0 * total_t, 0.5 * avg_r)

            ext_curves = sorted({t for tlist in boundary_line_map.values() for t in tlist})
            configure_gmsh_sizing_2d(
                mesh_controls,
                base_size=eff_base_h,
                rve_extent=rve_extent,
                boundaries=boundaries,
                exterior_curves=ext_curves,
                coating_curves=coat_curves,
                coating_size=coat_h,
                coating_dist_min=coat_dmin,
                coating_dist_max=coat_dmax,
            )
            apply_mesh_controls_elements_2d(
                mesh_controls,
                rve_extent=rve_extent,
                boundaries=boundaries,
                boundary_line_map=boundary_line_map,
            )
        elif coating is not None and all_interphase_tags:
            interphase_curves = sorted(
                {
                    abs(int(t))
                    for d, t in gmsh.model.getBoundary(
                        [(2, tag) for tag in all_interphase_tags],
                        combined=False,
                        oriented=False,
                        recursive=False,
                    )
                    if d == 1
                }
            )
            min_t = coating.min_layer_thickness
            total_t = coating.total_thickness
            avg_r = float(np.mean([f.radius for f in fibers])) if fibers else min_t
            eff_mat_size = (
                float(mesh_size_factor)
                if mesh_size_factor
                else max(rve_extent / 15.0, total_t)
            )
            h_coat = min(eff_mat_size, min_t / float(max(coating.radial_elements, 1)))

            if interphase_curves:
                f_dist = gmsh.model.mesh.field.add("Distance")
                gmsh.model.mesh.field.setNumbers(f_dist, "CurvesList", interphase_curves)
                gmsh.model.mesh.field.setNumber(f_dist, "Sampling", 100)

                f_thresh = gmsh.model.mesh.field.add("Threshold")
                gmsh.model.mesh.field.setNumber(f_thresh, "InField", f_dist)
                gmsh.model.mesh.field.setNumber(f_thresh, "SizeMin", h_coat)
                gmsh.model.mesh.field.setNumber(f_thresh, "SizeMax", eff_mat_size)
                gmsh.model.mesh.field.setNumber(f_thresh, "DistMin", 0.5 * min_t)
                gmsh.model.mesh.field.setNumber(
                    f_thresh, "DistMax", max(4.0 * total_t, 0.5 * avg_r)
                )

                gmsh.model.mesh.field.setAsBackgroundMesh(f_thresh)
                gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
                gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
                gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
                gmsh.option.setNumber("Mesh.MeshSizeMin", 0.25 * h_coat)
                gmsh.option.setNumber("Mesh.MeshSizeMax", eff_mat_size)
            elif mesh_size_factor:
                gmsh.model.mesh.setSize(gmsh.model.getEntities(0), mesh_size_factor)
            gmsh.model.mesh.generate(2)
        else:
            if mesh_size_factor:
                gmsh.model.mesh.setSize(gmsh.model.getEntities(0), mesh_size_factor)
            gmsh.model.mesh.generate(2)

        if visualize_gui:
            gmsh.fltk.run()

        msh_path = self.mesh_name + ".msh"
        vtk_path = self.mesh_name + ".vtk"
        parent_dir = Path(msh_path).parent
        if str(parent_dir) not in ("", "."):
            parent_dir.mkdir(parents=True, exist_ok=True)
        gmsh.option.setNumber("Mesh.Binary", 0)
        gmsh.write(msh_path)
        gmsh.write(vtk_path)

        periodicity_tol = max(rve_extent * 1e-5, 1e-12)
        periodic_discs: Dict[str, float] = {}
        periodicity_passed = True
        has_periodic_pairs = False
        for b in boundaries:
            if b.type == BoundaryType.PERIODIC and b.pair is not None:
                if hasattr(b, "index") and b.index < b.pair.index:
                    has_periodic_pairs = True
                    label = f"b{b.index}_b{b.pair.index}"
                    s_tags = boundary_line_map[b]
                    p_tags = boundary_line_map[b.pair]
                    if not s_tags or not p_tags:
                        periodic_discs[label] = math.inf
                        periodicity_passed = False
                        continue
                    trans = 0.5 * (b.points[0] + b.points[1]) - 0.5 * (
                        b.pair.points[0] + b.pair.points[1]
                    )
                    s_map: Dict[int, np.ndarray] = {}
                    for t in s_tags:
                        nts, cos, _ = gmsh.model.mesh.getNodes(1, t, includeBoundary=True)
                        pts = np.asarray(cos, dtype=np.float64).reshape(-1, 3)[:, :2]
                        for idx, nt in enumerate(nts):
                            s_map[int(nt)] = pts[idx]
                    p_map: Dict[int, np.ndarray] = {}
                    for t in p_tags:
                        nts, cos, _ = gmsh.model.mesh.getNodes(1, t, includeBoundary=True)
                        pts = np.asarray(cos, dtype=np.float64).reshape(-1, 3)[:, :2]
                        for idx, nt in enumerate(nts):
                            p_map[int(nt)] = pts[idx]
                    if not s_map or not p_map:
                        periodic_discs[label] = math.inf
                        periodicity_passed = False
                        continue
                    s_pts = np.asarray(list(s_map.values()), dtype=np.float64)
                    p_pts = np.asarray(list(p_map.values()), dtype=np.float64)
                    d_fwd, _ = KDTree(s_pts).query(p_pts + trans[np.newaxis, :], k=1)
                    d_bwd, _ = KDTree(p_pts).query(s_pts - trans[np.newaxis, :], k=1)
                    disc = max(float(np.max(d_fwd)), float(np.max(d_bwd)))
                    periodic_discs[label] = disc
                    if len(s_pts) != len(p_pts) or disc > periodicity_tol:
                        periodicity_passed = False

        if check_periodicity:
            strict_tol = (
                max(rve_extent * 1e-5, 1e-12)
                if mesh_controls is not None
                else max(rve_extent * 1e-6, 1e-15)
            )
            self._check_periodicity(
                boundaries, boundary_line_map, strict_tol
            )

        phase_map: Dict[str, List[int]] = {
            "Matrix": list(final_matrix_tags),
            "Fibers": list(final_fiber_tags),
        }
        for gname, gtags in interphase_group_tags.items():
            uniq_g = sorted(set(gtags))
            if uniq_g:
                phase_map[gname] = uniq_g

        metrics = compute_gmsh_2d_surface_metrics(phase_map)
        p_areas = metrics["phase_areas"]
        mat_area = float(p_areas.get("Matrix", 0.0))
        fib_area = float(p_areas.get("Fibers", 0.0))
        inter_area = float(
            sum(v for k, v in p_areas.items() if k not in ("Matrix", "Fibers"))
        )
        tot_area = mat_area + fib_area + inter_area
        af = fib_area / rve_area if rve_area > 0.0 else 0.0
        physical_groups = tuple(
            (int(dim), gmsh.model.getPhysicalName(dim, tag))
            for dim, tag in gmsh.model.getPhysicalGroups()
        )

        return Mesh2DResult(
            msh_path=msh_path,
            vtk_path=vtk_path,
            num_nodes=int(metrics["num_nodes"]),
            num_elements=int(metrics["num_elements"]),
            element_order=int(metrics["element_order"]),
            element_types=tuple(metrics["element_types"]),
            element_type_counts=dict(metrics["element_type_counts"]),
            matrix_area=mat_area,
            fiber_area=fib_area,
            interphase_area=inter_area,
            total_area=tot_area,
            rve_area=rve_area,
            area_fraction=af,
            min_element_area=float(metrics["min_element_area"]),
            min_jacobian=float(metrics["min_jacobian"]),
            max_jacobian=float(metrics["max_jacobian"]),
            inverted_element_count=int(metrics["inverted_element_count"]),
            physical_groups=physical_groups,
            periodicity_checked=bool(check_periodicity and has_periodic_pairs),
            periodicity_passed=periodicity_passed,
            periodic_max_discrepancies=periodic_discs,
        )

    def _is_inside_fiber(self, point_3d, fiber):
        """Checks if a point lies strictly inside a fiber (excluding boundary).

        Parameters
        ----------
        point_3d : Sequence[float]
            The 3D point to check (z is ignored).
        fiber : Fiber
            The fiber to check against.

        Returns
        -------
        bool
            True if the point is inside the fiber radius (with a small buffer).
        """
        dist = np.linalg.norm(np.array(point_3d[:2]) - fiber.center)
        return dist < fiber.radius * (1.0 - 1e-6)

    def _check_periodicity(self, boundaries, boundary_line_map, tolerance):
        """Verifies that nodes on periodic boundaries match up.

        Parameters
        ----------
        boundaries : List[LinearBoundary]
            List of boundaries to check.
        boundary_line_map : dict
            Mapping from boundaries to curve tags.
        tolerance : float
            Distance tolerance for node matching.
        """
        for b in boundaries:
            if b.type == BoundaryType.PERIODIC and b.pair is not None:
                # Ensure we only check once per pair
                if hasattr(b, "index") and b.index < b.pair.index:
                    secondary_tags = boundary_line_map[b]
                    primary_tags = boundary_line_map[b.pair]

                    if not secondary_tags or not primary_tags:
                        continue

                    # Calculate translation
                    mid_s = (b.points[0] + b.points[1]) / 2.0
                    mid_p = (b.pair.points[0] + b.pair.points[1]) / 2.0
                    trans = mid_s - mid_p

                    # Get nodes
                    secondary_node_tags = []
                    secondary_coords = []
                    for t in secondary_tags:
                        node_tags, coords, _ = gmsh.model.mesh.getNodes(
                            1, t, includeBoundary=True
                        )
                        secondary_node_tags.extend(node_tags)
                        for i in range(0, len(coords), 3):
                            secondary_coords.append(coords[i : i + 3])

                    primary_node_tags = []
                    primary_coords = []
                    for t in primary_tags:
                        node_tags, coords, _ = gmsh.model.mesh.getNodes(
                            1, t, includeBoundary=True
                        )
                        primary_node_tags.extend(node_tags)
                        for i in range(0, len(coords), 3):
                            # Apply translation to primary nodes
                            p = np.array(coords[i : i + 3])
                            p[0] += trans[0]
                            p[1] += trans[1]
                            primary_coords.append(p)

                    primary_node_tags = np.array(primary_node_tags)
                    secondary_node_tags = np.array(secondary_node_tags)

                    if not secondary_coords or not primary_coords:
                        continue

                    # Robust comparison using KDTree
                    secondary_coords = np.array(secondary_coords)
                    primary_coords = np.array(primary_coords)

                    tree = KDTree(secondary_coords)
                    # Query distances to nearest neighbors
                    dists, closest_indices = tree.query(primary_coords, k=1)

                    unmatched_indices = np.where(dists > tolerance)[0]

                    if len(unmatched_indices) > 0:
                        max_msg = (
                            f"Max discrepancy: {np.max(dists[unmatched_indices]):.2e}"
                        )

                        unmatched_primary_tags = primary_node_tags[unmatched_indices]
                        unmatched_closest_indices = closest_indices[unmatched_indices]
                        unmatched_secondary_tags = secondary_node_tags[
                            unmatched_closest_indices
                        ]

                        # Show up to 10 unmatched nodes for diagnostic purposes
                        num_show = 10
                        unmatched_details = []
                        for i in range(min(num_show, len(unmatched_indices))):
                            idx = unmatched_indices[i]
                            p_tag = unmatched_primary_tags[i]
                            s_tag = unmatched_secondary_tags[i]
                            dist = dists[idx]
                            unmatched_details.append(
                                f"  Primary Tag {p_tag} -> Closest Secondary Tag {s_tag} (dist: {dist:.2e})"
                            )

                        unmatched_str = "\n".join(unmatched_details)
                        if len(unmatched_indices) > num_show:
                            unmatched_str += (
                                f"\n  ... and {len(unmatched_indices) - num_show} more."
                            )

                        raise RuntimeError(
                            f"Periodic mesh verification failed for boundary {b.index} vs {b.pair.index}.\n"
                            f"Total # of Primary Nodes: {len(primary_coords)}\n"
                            f"Total # of Unmatched Nodes (dist > {tolerance}): {len(unmatched_indices)}\n"
                            f"{max_msg}\n"
                            f"Unmatched Node Details:\n{unmatched_str}"
                        )
                    else:
                        avg_dist = np.mean(dists) if len(dists) > 0 else 0
                        print(
                            f"Periodic check passed (KDTree) for boundary {b.index} <-> {b.pair.index} (avg dist: {avg_dist:.2e})"
                        )

    def _get_periodic_boundary_mapping(
        self,
        secondary_tags: List[int],
        primary_tags: List[int],
        translation: List[float],
        rve_extent: float = 1.0,
    ) -> Tuple[List[int], List[int]]:
        """Finds a 1-to-1 mapping between secondary and primary curve segments based on CoM.

        Parameters
        ----------
        secondary_tags : List[int]
            List of curve tags on the secondary boundary.
        primary_tags : List[int]
            List of curve tags on the primary boundary.
        translation : List[float]
            The 16-element transformation matrix (GMSH format).
        rve_extent : float, optional
            Characteristic RVE size used to scale the matching tolerance.

        Returns
        -------
        Tuple[List[int], List[int]]
            A tuple of (matched_secondary_tags, matched_primary_tags).
        """
        matched_secondary = []
        matched_primary = []
        remaining_primaries = list(primary_tags)
        trans_vec = np.array(translation[3:12:4])  # Extract [tx, ty, tz]
        tolerance = max(rve_extent * 1e-5, 1e-15)

        # In GMSH: Secondary = Primary + Translation, so Primary = Secondary - Translation
        for s_tag in secondary_tags:
            s_com = np.array(gmsh.model.occ.getCenterOfMass(1, s_tag))
            expected_p_com = s_com - trans_vec

            best_idx = -1
            min_dist = tolerance

            for i, p_tag in enumerate(remaining_primaries):
                p_com = np.array(gmsh.model.occ.getCenterOfMass(1, p_tag))
                dist = np.linalg.norm(p_com - expected_p_com)
                if dist < min_dist:
                    min_dist = dist
                    best_idx = i

            if best_idx != -1:
                matched_secondary.append(s_tag)
                matched_primary.append(remaining_primaries[best_idx])
                remaining_primaries.pop(best_idx)

        return matched_secondary, matched_primary
