import math
import random
import time
import numpy as np
from scipy import spatial
from typing import List, Tuple, Optional, Callable, Any
from fiber_matrix.models.boundary import LinearBoundary
from fiber_matrix.models.fiber import Fiber, PeriodicPrimaryFiber, PeriodicGhostFiber


class FiberPlacementSolver:
    """Class enabling the random placement and subsequent overlap resolution of fibers."""

    def __init__(self):
        pass

    def solve_fiber_locations(
        self,
        fibers: List[PeriodicPrimaryFiber],
        boundaries: List[LinearBoundary],
        min_spacing_ratio: float = 0.0,
        iterations_max: int = 10000,
        iteration_callback: Optional[
            Callable[[int, List[PeriodicPrimaryFiber], List[LinearBoundary]], None]
        ] = None,
        *,
        min_distance: Optional[float] = None,
        wall_clearance: Optional[float] = None,
    ) -> int:
        """
        Iteratively resolves overlaps between fibers to ensure minimum spacing.

        Parameters
        ----------
        fibers : List[PeriodicPrimaryFiber]
            List of fibers to overlap resolve.
        boundaries : List[LinearBoundary]
            List of RVE boundaries for constraints.
        min_spacing_ratio : float, optional
            Minimum spacing ratio relative to average diameter. Default is 0.0.
        iterations_max : int, optional
            Maximum number of iterations. Default is 10000.
        iteration_callback : Callable, optional
            Callback function called at the start of each iteration.
            Signature: (iteration_count, fibers, boundaries) -> None.
        min_distance : Optional[float], optional
            Optional absolute minimum surface-to-surface clearance distance (>= 0).
        wall_clearance : Optional[float], optional
            Optional explicit minimum surface-to-wall clearance distance (>= 0)
            for FINITE and non-midline SYMMETRIC boundaries.
        """
        if min_distance is not None:
            if (
                isinstance(min_distance, (bool, np.bool_))
                or not math.isfinite(float(min_distance))
                or float(min_distance) < 0.0
            ):
                raise ValueError(
                    f"min_distance must be finite and >= 0, got {min_distance!r}."
                )
        if wall_clearance is not None:
            if (
                isinstance(wall_clearance, (bool, np.bool_))
                or not math.isfinite(float(wall_clearance))
                or float(wall_clearance) < 0.0
            ):
                raise ValueError(
                    f"wall_clearance must be finite and >= 0, got {wall_clearance!r}."
                )

        start = time.time()
        num_diams_for_search = 4
        num_diams_for_update = 3

        # Calculate average radius for spacing logic
        if not fibers:
            return 0
        avg_radius = float(np.mean([f.radius for f in fibers]))
        ratio_space = float(min_spacing_ratio) * avg_radius * 2.0
        eff_min_space = max(
            ratio_space, 0.0 if min_distance is None else float(min_distance)
        )
        min_wall_gap: Optional[float] = (
            float(wall_clearance)
            if wall_clearance is not None
            else (
                0.5 * eff_min_space
                if (min_distance is not None or eff_min_space > 0.0)
                else None
            )
        )
        enforce_explicit_walls = (min_distance is not None) or (
            wall_clearance is not None
        )

        self._recalculate_neighbors(
            fibers,
            boundaries,
            num_diams_for_search,
            extra_margin=eff_min_space,
        )

        iteration_count = 0
        iterations_no_overlap = 0

        # Require at least 2 consecutive overlap-free passes so that the fresh
        # ghost/KDTree rebuild triggered on the first clean pass is verified too.
        while iterations_no_overlap < 2 and iteration_count < iterations_max:
            if iteration_callback is not None:
                iteration_callback(iteration_count, fibers, boundaries)

            found_overlap = self._iterate_on_interference(
                fibers,
                boundaries,
                eff_min_space,
                min_wall_gap=min_wall_gap,
                enforce_explicit_walls=enforce_explicit_walls,
            )

            need_to_recalc_neighbors = False
            for fiber in fibers:
                # if any fiber has moved more than half the neighbor search
                # distance minus the radius, then we need to re-calculate the neighbors
                # Heuristic from original code
                if fiber.get_distance_since_last_neighbor_update() > fiber.radius * (
                    num_diams_for_update - 1
                ):
                    need_to_recalc_neighbors = True
                    break

            if need_to_recalc_neighbors or not found_overlap:
                self._recalculate_neighbors(
                    fibers,
                    boundaries,
                    num_diams_for_search,
                    extra_margin=eff_min_space,
                )

            if not found_overlap:
                iterations_no_overlap += 1
            else:
                iterations_no_overlap = 0

            iteration_count += 1
            if iteration_count >= iterations_max:
                print(
                    "WARNING: Maximum iterations exceeded. Stopping solve. Check input parameters to make sure an RVE is possible."
                )

        elapsed = time.time() - start
        # print("Total Time to generate RVE Geometry: " + str(elapsed) + ' seconds')
        return iteration_count

    def _recalculate_neighbors(
        self,
        fibers: List[PeriodicPrimaryFiber],
        boundaries: List[LinearBoundary],
        fiber_diams_to_search: float,
        extra_margin: float = 0.0,
    ):
        """Recalculates ghost fibers and neighbor lists for efficient collision detection."""
        if not fibers:
            return
        max_fiber_radius = max(f.radius for f in fibers)
        fibers_with_ghosts: List[Fiber] = []
        for fiber in fibers:
            fiber.calc_ghost_fibers(
                boundaries,
                max_fiber_radius=max_fiber_radius,
                extra_margin=extra_margin,
            )
            fibers_with_ghosts.append(fiber)
            fibers_with_ghosts.extend(fiber.ghost_fibers)

        fiber_centers = [f.center for f in fibers_with_ghosts]
        fiber_center_kd_tree = spatial.KDTree(fiber_centers)

        for fiber in fibers:
            fiber.update_neighbors(
                fiber_center_kd_tree,
                fibers_with_ghosts,
                fiber_diams_to_search,
                max_fiber_radius=max_fiber_radius,
                extra_margin=extra_margin,
            )

    def _iterate_on_interference(
        self,
        fibers: List[PeriodicPrimaryFiber],
        boundaries: List[LinearBoundary],
        min_space_between_fibers: float,
        *,
        min_wall_gap: Optional[float] = None,
        enforce_explicit_walls: bool = False,
    ) -> bool:
        """Performs a single pass of interference resolution on all fibers."""
        found_overlap = False
        for fiber in fibers:
            if enforce_explicit_walls:
                prev_c = fiber.center.copy()
                fiber.adjust_for_bounds(boundaries, min_wall_gap=min_wall_gap)
                if float(np.linalg.norm(fiber.center - prev_c)) > max(
                    1e-12 * fiber.radius, 1e-15
                ):
                    found_overlap = True
            # fix_overlap_with_neighbors returns True if it adjusted anything
            found_overlap |= fiber.fix_overlap_with_neighbors(
                boundaries,
                min_space_between_fibers,
                min_wall_gap=min_wall_gap,
            )
        return found_overlap
