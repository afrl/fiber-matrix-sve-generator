"""3D packing-relaxation snapshot recorders and multi-frame GIF exporters.

Records lightweight geometry snapshots during 3D deformable cylinder packing and
3D rigid closed NURBS particle packing, renders frames onto isolated temporary
clones (never mutating the caller's solved objects), and exports multi-frame
animated GIFs via Pillow.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image

try:
    import matplotlib.pyplot as plt

    _mpl_import_error: Optional[BaseException] = None
except (ImportError, OSError) as exc:
    plt = None  # type: ignore[assignment]
    _mpl_import_error = exc

from fiber_matrix.generation.cylinder_packing_3d import (
    CylinderPackingResult,
    DeformableCylinderRVE3D,
)
from fiber_matrix.generation.nurbs_packing_3d import (
    NURBSPackingResult,
    RigidNURBSPackingRVE3D,
)
from fiber_matrix.models.boundary_3d import BoxDomain3D
from fiber_matrix.models.cylinder_3d import DeformableCylinder3D
from fiber_matrix.models.rigid_particle_3d import RigidNURBSParticle3D
from fiber_matrix.visualization.plotting_3d import (
    _remove_managed_colorbar,
    draw_cylinders_3d,
    draw_nurbs_particles_3d,
    draw_voids_3d,
)


def _check_matplotlib() -> None:
    if plt is None:
        detail = f" ({_mpl_import_error})" if _mpl_import_error is not None else ""
        raise ImportError(
            f"Matplotlib is required for 3D packing animation{detail}."
        ) from _mpl_import_error


@dataclass
class CylinderSnapshot3D:
    """Lightweight state snapshot of 3D deformable cylinders at one iteration."""

    iteration: int
    max_overlap: float
    max_boundary_violation: float
    midpoints: List[np.ndarray]
    dofs_1: List[np.ndarray]
    dofs_2: List[np.ndarray]


@dataclass
class NURBSSnapshot3D:
    """Lightweight state snapshot of 3D rigid NURBS particles at one iteration."""

    iteration: int
    max_penetration: float
    max_boundary_violation: float
    positions: List[np.ndarray]
    quaternions: List[np.ndarray]


def _clone_cylinder_lightweight(cyl: DeformableCylinder3D) -> DeformableCylinder3D:
    """Create a lightweight clone sharing immutable beam properties with independent state arrays."""
    clone = object.__new__(DeformableCylinder3D)
    clone.beam = cyl.beam
    clone.index = cyl.index
    clone.midpoint = cyl.midpoint.copy()
    clone.direction = cyl.direction.copy()
    clone.length = cyl.length
    clone.radius = cyl.radius
    clone.youngs_modulus = cyl.youngs_modulus
    clone.max_deflection_ratio = cyl.max_deflection_ratio
    clone.continuous = cyl.continuous
    clone.waviness_amplitude_1 = cyl.waviness_amplitude_1
    clone.waviness_amplitude_2 = cyl.waviness_amplitude_2
    clone.waviness_phase_1 = cyl.waviness_phase_1
    clone.waviness_phase_2 = cyl.waviness_phase_2
    clone.waviness_harmonics = cyl.waviness_harmonics
    clone.nodal_loads_1 = np.zeros_like(cyl.nodal_loads_1)
    clone.nodal_loads_2 = np.zeros_like(cyl.nodal_loads_2)
    clone.dofs_1 = cyl.dofs_1.copy()
    clone.dofs_2 = cyl.dofs_2.copy()
    clone._metric_s = cyl._metric_s
    clone._default_s = cyl._default_s
    return clone


def _clone_nurbs_particle_lightweight(p: RigidNURBSParticle3D) -> RigidNURBSParticle3D:
    """Create a lightweight rigid particle clone sharing the immutable ``ClosedNURBSShape``."""
    return RigidNURBSParticle3D(
        index=p.index,
        shape=p.shape,
        position=p.position.copy(),
        quaternion=p.quaternion.copy(),
    )


def _select_snapshots(snapshots: Sequence[Any], max_frames: int) -> List[Any]:
    """Subsample snapshots evenly while preserving the first and last states."""
    n = len(snapshots)
    if n <= max_frames:
        return list(snapshots)
    indices = np.linspace(0, n - 1, max_frames)
    picked = sorted({int(round(i)) for i in indices} | {0, n - 1})
    return [snapshots[i] for i in picked]


def _capture_figure_rgb(fig: Any) -> Image.Image:
    """Render Matplotlib canvas to an RGB ``PIL.Image``."""
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    # Copy ensures detached image buffer before next frame overwrites canvas.
    return Image.fromarray(rgba[:, :, :3].copy(), mode="RGB")


def _write_gif_frames(
    frames: List[Image.Image],
    output_path: Union[str, Path],
    *,
    duration_ms: int,
    hold_final_frames: int,
) -> Path:
    """Save RGB PIL frames as a looping multi-frame GIF."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    all_frames = list(frames)
    extra = max(0, int(hold_final_frames))
    if extra > 0 and all_frames:
        all_frames.extend([all_frames[-1].copy() for _ in range(extra)])

    # Convert to adaptive palette mode for crisp, compact multi-frame GIF output.
    pal_frames = [
        frame.convert("P", palette=Image.Palette.ADAPTIVE, colors=256)
        for frame in all_frames
    ]

    pal_frames[0].save(
        str(out),
        format="GIF",
        save_all=True,
        append_images=pal_frames[1:],
        duration=max(20, int(duration_ms)),
        loop=0,
        optimize=False,
    )
    return out


class CylinderPackingRecorder3D:
    """Snapshot recorder and GIF exporter for 3D deformable cylinder packing."""

    def __init__(
        self,
        cylinders: Sequence[DeformableCylinder3D],
        domain: BoxDomain3D,
        *,
        sample_every: int = 1,
    ) -> None:
        if isinstance(sample_every, bool) or sample_every < 1:
            raise ValueError(f"sample_every must be an integer >= 1, got {sample_every!r}.")
        self._cylinders: List[DeformableCylinder3D] = list(cylinders)
        self.domain: BoxDomain3D = domain
        self.sample_every: int = int(sample_every)
        self.snapshots: List[CylinderSnapshot3D] = []
        self._latest_snapshot: Optional[CylinderSnapshot3D] = None

    def _make_snapshot(
        self, iteration: int, max_overlap: float, max_boundary_violation: float
    ) -> CylinderSnapshot3D:
        return CylinderSnapshot3D(
            iteration=int(iteration),
            max_overlap=float(max_overlap),
            max_boundary_violation=float(max_boundary_violation),
            midpoints=[c.midpoint.copy() for c in self._cylinders],
            dofs_1=[c.dofs_1.copy() for c in self._cylinders],
            dofs_2=[c.dofs_2.copy() for c in self._cylinders],
        )

    def capture_initial(self) -> None:
        """Record iteration-0 initial cylinder state prior to ``solve()``."""
        snap = self._make_snapshot(0, 0.0, 0.0)
        self._latest_snapshot = snap
        self.snapshots.append(snap)

    def callback(
        self,
        iteration: int,
        max_overlap: float,
        max_boundary_violation: float,
    ) -> None:
        """Iteration callback compatible with ``DeformableCylinderRVE3D.solve()``."""
        snap = self._make_snapshot(iteration, max_overlap, max_boundary_violation)
        self._latest_snapshot = snap
        if (
            iteration == 1
            or (iteration % self.sample_every == 0)
            or len(self.snapshots) == 0
        ):
            self.snapshots.append(snap)

    def finalize(self) -> None:
        """Ensure the final recorded state is appended to ``self.snapshots``."""
        if self._latest_snapshot is None:
            return
        if (
            not self.snapshots
            or self.snapshots[-1].iteration != self._latest_snapshot.iteration
        ):
            self.snapshots.append(self._latest_snapshot)

    def save_gif(
        self,
        output_path: Union[str, Path],
        *,
        max_frames: int = 30,
        duration_ms: int = 160,
        hold_final_frames: int = 5,
        figsize: Tuple[float, float] = (6.4, 5.4),
        dpi: int = 120,
        orbit_deg: float = 25.0,
        elev: float = 24.0,
        azim: float = -52.0,
        show_periodic_ghosts: bool = True,
        color_by: str = "deflection",
        ring_points: int = 12,
        axial_samples: int = 16,
    ) -> Path:
        """Render captured snapshots onto temporary clones and export a multi-frame GIF."""
        _check_matplotlib()
        if isinstance(max_frames, bool) or max_frames < 2:
            raise ValueError(f"max_frames must be >= 2, got {max_frames!r}.")
        if len(self.snapshots) == 0:
            raise ValueError(
                "No snapshots captured. Call capture_initial() or run solve() with callback first."
            )

        selected = _select_snapshots(self.snapshots, int(max_frames))

        # Guarantee at least 2 distinct rendered frames (gentle orbit if only 1 state).
        if len(selected) == 1:
            n_orbit = max(4, min(6, int(max_frames)))
            eff_orbit = float(orbit_deg) if abs(float(orbit_deg)) > 1e-3 else 18.0
            frame_specs = [
                (selected[0], float(azim) + eff_orbit * (k / max(1, n_orbit - 1)))
                for k in range(n_orbit)
            ]
        else:
            n_sel = len(selected)
            frame_specs = [
                (
                    snap,
                    float(azim) + float(orbit_deg) * (k / max(1, n_sel - 1)),
                )
                for k, snap in enumerate(selected)
            ]

        clones = [_clone_cylinder_lightweight(c) for c in self._cylinders]
        frames: List[Image.Image] = []

        fig = plt.figure(figsize=figsize, dpi=int(dpi), facecolor="white")
        # Use explicit axes rect (no SubplotSpec) so repeated colorbar attachment
        # never triggers recursive SubGridSpec shrinking across frames.
        base_rect = (0.04, 0.05, 0.86, 0.84)
        ax = fig.add_axes(base_rect, projection="3d")

        try:
            for snap, frame_azim in frame_specs:
                for clone, mid, d1, d2 in zip(
                    clones, snap.midpoints, snap.dofs_1, snap.dofs_2
                ):
                    clone.midpoint = mid.copy()
                    clone.dofs_1 = d1.copy()
                    clone.dofs_2 = d2.copy()

                _remove_managed_colorbar(ax)
                ax.set_position(base_rect, which="both")

                if snap.iteration == 0:
                    hud_title = "Iter 0 | Initial Placement"
                else:
                    hud_title = (
                        f"Iter {snap.iteration} | "
                        f"Max Overlap: {snap.max_overlap:.2e} | "
                        f"Wall Viol: {snap.max_boundary_violation:.2e}"
                    )

                draw_cylinders_3d(
                    clones,
                    self.domain,
                    fig=fig,
                    ax=ax,
                    show_periodic_ghosts=show_periodic_ghosts,
                    color_by=color_by,
                    ring_points=ring_points,
                    axial_samples=axial_samples,
                    elev=elev,
                    azim=frame_azim,
                    title=hud_title,
                    show_colorbar=True,
                )
                frames.append(_capture_figure_rgb(fig))
        finally:
            plt.close(fig)

        return _write_gif_frames(
            frames,
            output_path,
            duration_ms=duration_ms,
            hold_final_frames=hold_final_frames,
        )


class NURBSPackingRecorder3D:
    """Snapshot recorder and GIF exporter for 3D rigid closed NURBS particle packing."""

    def __init__(
        self,
        particles: Sequence[RigidNURBSParticle3D],
        domain: BoxDomain3D,
        *,
        sample_every: int = 1,
    ) -> None:
        if isinstance(sample_every, bool) or sample_every < 1:
            raise ValueError(f"sample_every must be an integer >= 1, got {sample_every!r}.")
        self._particles: List[RigidNURBSParticle3D] = list(particles)
        self.domain: BoxDomain3D = domain
        self.sample_every: int = int(sample_every)
        self.snapshots: List[NURBSSnapshot3D] = []
        self._latest_snapshot: Optional[NURBSSnapshot3D] = None

    def _make_snapshot(
        self, iteration: int, max_penetration: float, max_boundary_violation: float
    ) -> NURBSSnapshot3D:
        return NURBSSnapshot3D(
            iteration=int(iteration),
            max_penetration=float(max_penetration),
            max_boundary_violation=float(max_boundary_violation),
            positions=[p.position.copy() for p in self._particles],
            quaternions=[p.quaternion.copy() for p in self._particles],
        )

    def capture_initial(self) -> None:
        """Record iteration-0 initial particle poses prior to ``solve()``."""
        snap = self._make_snapshot(0, 0.0, 0.0)
        self._latest_snapshot = snap
        self.snapshots.append(snap)

    def callback(
        self,
        iteration: int,
        max_penetration: float,
        max_boundary_violation: float,
    ) -> None:
        """Iteration callback compatible with ``RigidNURBSPackingRVE3D.solve()``."""
        snap = self._make_snapshot(iteration, max_penetration, max_boundary_violation)
        self._latest_snapshot = snap
        if (
            iteration == 1
            or (iteration % self.sample_every == 0)
            or len(self.snapshots) == 0
        ):
            self.snapshots.append(snap)

    def finalize(self) -> None:
        """Ensure the final recorded state is appended to ``self.snapshots``."""
        if self._latest_snapshot is None:
            return
        if (
            not self.snapshots
            or self.snapshots[-1].iteration != self._latest_snapshot.iteration
        ):
            self.snapshots.append(self._latest_snapshot)

    def save_gif(
        self,
        output_path: Union[str, Path],
        *,
        max_frames: int = 30,
        duration_ms: int = 160,
        hold_final_frames: int = 5,
        figsize: Tuple[float, float] = (6.4, 5.4),
        dpi: int = 120,
        orbit_deg: float = 25.0,
        elev: float = 24.0,
        azim: float = -52.0,
        show_periodic_ghosts: bool = True,
        color_by: str = "index",
        num_u: int = 12,
        num_v: int = 18,
    ) -> Path:
        """Render captured snapshots onto temporary clones and export a multi-frame GIF."""
        _check_matplotlib()
        if isinstance(max_frames, bool) or max_frames < 2:
            raise ValueError(f"max_frames must be >= 2, got {max_frames!r}.")
        if len(self.snapshots) == 0:
            raise ValueError(
                "No snapshots captured. Call capture_initial() or run solve() with callback first."
            )

        selected = _select_snapshots(self.snapshots, int(max_frames))

        if len(selected) == 1:
            n_orbit = max(4, min(6, int(max_frames)))
            eff_orbit = float(orbit_deg) if abs(float(orbit_deg)) > 1e-3 else 18.0
            frame_specs = [
                (selected[0], float(azim) + eff_orbit * (k / max(1, n_orbit - 1)))
                for k in range(n_orbit)
            ]
        else:
            n_sel = len(selected)
            frame_specs = [
                (
                    snap,
                    float(azim) + float(orbit_deg) * (k / max(1, n_sel - 1)),
                )
                for k, snap in enumerate(selected)
            ]

        clones = [_clone_nurbs_particle_lightweight(p) for p in self._particles]
        frames: List[Image.Image] = []

        fig = plt.figure(figsize=figsize, dpi=int(dpi), facecolor="white")
        # Use explicit axes rect (no SubplotSpec) so repeated colorbar attachment
        # never triggers recursive SubGridSpec shrinking across frames.
        base_rect = (0.04, 0.05, 0.86, 0.84)
        ax = fig.add_axes(base_rect, projection="3d")

        try:
            for snap, frame_azim in frame_specs:
                for clone, pos, quat in zip(clones, snap.positions, snap.quaternions):
                    clone.position = pos.copy()
                    clone.quaternion = quat.copy()

                _remove_managed_colorbar(ax)
                ax.set_position(base_rect, which="both")

                if snap.iteration == 0:
                    hud_title = "Iter 0 | Initial Placement"
                else:
                    hud_title = (
                        f"Iter {snap.iteration} | "
                        f"Max Pen: {snap.max_penetration:.2e} | "
                        f"Wall Viol: {snap.max_boundary_violation:.2e}"
                    )

                draw_nurbs_particles_3d(
                    clones,
                    self.domain,
                    fig=fig,
                    ax=ax,
                    show_periodic_ghosts=show_periodic_ghosts,
                    color_by=color_by,
                    num_u=num_u,
                    num_v=num_v,
                    elev=elev,
                    azim=frame_azim,
                    title=hud_title,
                    show_colorbar=True,
                )
                frames.append(_capture_figure_rgb(fig))
        finally:
            plt.close(fig)

        return _write_gif_frames(
            frames,
            output_path,
            duration_ms=duration_ms,
            hold_final_frames=hold_final_frames,
        )


def _compose_callbacks(
    recorder_cb: Callable[[int, float, float], None],
    user_cb: Optional[Callable[[int, float, float], None]],
) -> Callable[[int, float, float], None]:
    """Compose recorder callback with an optional user-supplied iteration callback."""
    if user_cb is None:
        return recorder_cb

    def _combined(iteration: int, metric_a: float, metric_b: float) -> None:
        recorder_cb(iteration, metric_a, metric_b)
        user_cb(iteration, metric_a, metric_b)

    return _combined


def animate_cylinder_packing_3d(
    rve: DeformableCylinderRVE3D,
    output_path: Union[str, Path],
    *,
    solve_kwargs: Optional[Dict[str, Any]] = None,
    **gif_kwargs: Any,
) -> Tuple[CylinderPackingResult, Path]:
    """Solve a 3D deformable cylinder RVE while recording and exporting a relaxation GIF."""
    if rve.domain is None or len(rve.cylinders) == 0:
        raise ValueError(
            "Call initialize_box_rve() on DeformableCylinderRVE3D before animate_cylinder_packing_3d()."
        )

    gif_opts = dict(gif_kwargs)
    sample_every = int(gif_opts.pop("sample_every", 1))

    recorder = CylinderPackingRecorder3D(
        rve.cylinders, rve.domain, sample_every=sample_every
    )
    recorder.capture_initial()

    merged_solve_kwargs = dict(solve_kwargs) if solve_kwargs is not None else {}
    user_cb = merged_solve_kwargs.get("iteration_callback")
    merged_solve_kwargs["iteration_callback"] = _compose_callbacks(
        recorder.callback, user_cb
    )

    result = rve.solve(**merged_solve_kwargs)
    recorder.finalize()
    gif_path = recorder.save_gif(output_path, **gif_opts)
    return result, gif_path


class VoidPackingRecorder3D(NURBSPackingRecorder3D):
    """Snapshot recorder and GIF exporter for 3D closed-NURBS void relaxation."""

    def save_gif(
        self,
        output_path: Union[str, Path],
        *,
        max_frames: int = 30,
        duration_ms: int = 160,
        hold_final_frames: int = 5,
        figsize: Tuple[float, float] = (6.4, 5.4),
        dpi: int = 120,
        orbit_deg: float = 25.0,
        elev: float = 24.0,
        azim: float = -52.0,
        show_periodic_ghosts: bool = True,
        color_by: str = "index",
        num_u: int = 12,
        num_v: int = 18,
        alpha: float = 0.78,
    ) -> Path:
        """Render captured void snapshots and export a multi-frame GIF."""
        _check_matplotlib()
        if isinstance(max_frames, bool) or max_frames < 2:
            raise ValueError(f"max_frames must be >= 2, got {max_frames!r}.")
        if len(self.snapshots) == 0:
            raise ValueError(
                "No snapshots captured. Call capture_initial() or run solve() with callback first."
            )

        selected = _select_snapshots(self.snapshots, int(max_frames))
        if len(selected) == 1:
            n_orbit = max(4, min(6, int(max_frames)))
            eff_orbit = float(orbit_deg) if abs(float(orbit_deg)) > 1e-3 else 18.0
            frame_specs = [
                (selected[0], float(azim) + eff_orbit * (k / max(1, n_orbit - 1)))
                for k in range(n_orbit)
            ]
        else:
            n_sel = len(selected)
            frame_specs = [
                (snap, float(azim) + float(orbit_deg) * (k / max(1, n_sel - 1)))
                for k, snap in enumerate(selected)
            ]

        clones = [_clone_nurbs_particle_lightweight(p) for p in self._particles]
        frames: List[Image.Image] = []
        fig = plt.figure(figsize=figsize, dpi=int(dpi), facecolor="white")
        base_rect = (0.04, 0.05, 0.86, 0.84)
        ax = fig.add_axes(base_rect, projection="3d")

        try:
            for snap, frame_azim in frame_specs:
                for clone, pos, quat in zip(clones, snap.positions, snap.quaternions):
                    clone.position = pos.copy()
                    clone.quaternion = quat.copy()

                _remove_managed_colorbar(ax)
                ax.set_position(base_rect, which="both")

                hud_title = (
                    "Iter 0 | Initial Void Placement"
                    if snap.iteration == 0
                    else (
                        f"Iter {snap.iteration} | "
                        f"Max Pen: {snap.max_penetration:.2e} | "
                        f"Wall Viol: {snap.max_boundary_violation:.2e}"
                    )
                )

                draw_voids_3d(
                    clones,
                    self.domain,
                    fig=fig,
                    ax=ax,
                    show_periodic_ghosts=show_periodic_ghosts,
                    color_by=color_by,
                    num_u=num_u,
                    num_v=num_v,
                    elev=elev,
                    azim=frame_azim,
                    title=hud_title,
                    show_colorbar=True,
                    alpha=alpha,
                )
                frames.append(_capture_figure_rgb(fig))
        finally:
            plt.close(fig)

        return _write_gif_frames(
            frames,
            output_path,
            duration_ms=duration_ms,
            hold_final_frames=hold_final_frames,
        )


def animate_void_packing_3d(
    rve: Any,
    output_path: Union[str, Path],
    *,
    solve_kwargs: Optional[Dict[str, Any]] = None,
    **gif_kwargs: Any,
) -> Tuple[Any, Path]:
    """Solve a 3D void RVE while recording and exporting a relaxation GIF."""
    if rve.domain is None or len(rve.voids) == 0:
        raise ValueError(
            "Call initialize_box_rve() on VoidPackingRVE3D before animate_void_packing_3d()."
        )

    gif_opts = dict(gif_kwargs)
    sample_every = int(gif_opts.pop("sample_every", 1))

    recorder = VoidPackingRecorder3D(
        rve.voids, rve.domain, sample_every=sample_every
    )
    recorder.capture_initial()

    merged_solve_kwargs = dict(solve_kwargs) if solve_kwargs is not None else {}
    user_cb = merged_solve_kwargs.get("iteration_callback")
    merged_solve_kwargs["iteration_callback"] = _compose_callbacks(
        recorder.callback, user_cb
    )

    result = rve.solve(**merged_solve_kwargs)
    recorder.finalize()
    gif_path = recorder.save_gif(output_path, **gif_opts)
    return result, gif_path


def animate_nurbs_packing_3d(
    rve: RigidNURBSPackingRVE3D,
    output_path: Union[str, Path],
    *,
    solve_kwargs: Optional[Dict[str, Any]] = None,
    **gif_kwargs: Any,
) -> Tuple[NURBSPackingResult, Path]:
    """Solve a 3D rigid NURBS particle RVE while recording and exporting a relaxation GIF."""
    if rve.domain is None or len(rve.particles) == 0:
        raise ValueError(
            "Call initialize_box_rve() on RigidNURBSPackingRVE3D before animate_nurbs_packing_3d()."
        )

    gif_opts = dict(gif_kwargs)
    sample_every = int(gif_opts.pop("sample_every", 1))

    recorder = NURBSPackingRecorder3D(
        rve.particles, rve.domain, sample_every=sample_every
    )
    recorder.capture_initial()

    merged_solve_kwargs = dict(solve_kwargs) if solve_kwargs is not None else {}
    user_cb = merged_solve_kwargs.get("iteration_callback")
    merged_solve_kwargs["iteration_callback"] = _compose_callbacks(
        recorder.callback, user_cb
    )

    result = rve.solve(**merged_solve_kwargs)
    recorder.finalize()
    gif_path = recorder.save_gif(output_path, **gif_opts)
    return result, gif_path


class VoidPackingRecorder3D(NURBSPackingRecorder3D):
    """Snapshot recorder and GIF exporter for 3D closed-NURBS void relaxation."""

    def save_gif(
        self,
        output_path: Union[str, Path],
        *,
        max_frames: int = 30,
        duration_ms: int = 160,
        hold_final_frames: int = 5,
        figsize: Tuple[float, float] = (6.4, 5.4),
        dpi: int = 120,
        orbit_deg: float = 25.0,
        elev: float = 24.0,
        azim: float = -52.0,
        show_periodic_ghosts: bool = True,
        color_by: str = "index",
        num_u: int = 12,
        num_v: int = 18,
        alpha: float = 0.78,
    ) -> Path:
        """Render captured void snapshots and export a multi-frame GIF."""
        _check_matplotlib()
        if isinstance(max_frames, bool) or max_frames < 2:
            raise ValueError(f"max_frames must be >= 2, got {max_frames!r}.")
        if len(self.snapshots) == 0:
            raise ValueError(
                "No snapshots captured. Call capture_initial() or run solve() with callback first."
            )

        selected = _select_snapshots(self.snapshots, int(max_frames))
        if len(selected) == 1:
            n_orbit = max(4, min(6, int(max_frames)))
            eff_orbit = float(orbit_deg) if abs(float(orbit_deg)) > 1e-3 else 18.0
            frame_specs = [
                (selected[0], float(azim) + eff_orbit * (k / max(1, n_orbit - 1)))
                for k in range(n_orbit)
            ]
        else:
            n_sel = len(selected)
            frame_specs = [
                (snap, float(azim) + float(orbit_deg) * (k / max(1, n_sel - 1)))
                for k, snap in enumerate(selected)
            ]

        clones = [_clone_nurbs_particle_lightweight(p) for p in self._particles]
        frames: List[Image.Image] = []
        fig = plt.figure(figsize=figsize, dpi=int(dpi), facecolor="white")
        base_rect = (0.04, 0.05, 0.86, 0.84)
        ax = fig.add_axes(base_rect, projection="3d")

        try:
            for snap, frame_azim in frame_specs:
                for clone, pos, quat in zip(clones, snap.positions, snap.quaternions):
                    clone.position = pos.copy()
                    clone.quaternion = quat.copy()

                _remove_managed_colorbar(ax)
                ax.set_position(base_rect, which="both")

                hud_title = (
                    "Iter 0 | Initial Void Placement"
                    if snap.iteration == 0
                    else (
                        f"Iter {snap.iteration} | "
                        f"Max Pen: {snap.max_penetration:.2e} | "
                        f"Wall Viol: {snap.max_boundary_violation:.2e}"
                    )
                )

                draw_voids_3d(
                    clones,
                    self.domain,
                    fig=fig,
                    ax=ax,
                    show_periodic_ghosts=show_periodic_ghosts,
                    color_by=color_by,
                    num_u=num_u,
                    num_v=num_v,
                    elev=elev,
                    azim=frame_azim,
                    title=hud_title,
                    show_colorbar=True,
                    alpha=alpha,
                )
                frames.append(_capture_figure_rgb(fig))
        finally:
            plt.close(fig)

        return _write_gif_frames(
            frames,
            output_path,
            duration_ms=duration_ms,
            hold_final_frames=hold_final_frames,
        )


def animate_void_packing_3d(
    rve: Any,
    output_path: Union[str, Path],
    *,
    solve_kwargs: Optional[Dict[str, Any]] = None,
    **gif_kwargs: Any,
) -> Tuple[Any, Path]:
    """Solve a 3D void RVE while recording and exporting a relaxation GIF."""
    if rve.domain is None or len(rve.voids) == 0:
        raise ValueError(
            "Call initialize_box_rve() on VoidPackingRVE3D before animate_void_packing_3d()."
        )

    gif_opts = dict(gif_kwargs)
    sample_every = int(gif_opts.pop("sample_every", 1))

    recorder = VoidPackingRecorder3D(
        rve.voids, rve.domain, sample_every=sample_every
    )
    recorder.capture_initial()

    merged_solve_kwargs = dict(solve_kwargs) if solve_kwargs is not None else {}
    user_cb = merged_solve_kwargs.get("iteration_callback")
    merged_solve_kwargs["iteration_callback"] = _compose_callbacks(
        recorder.callback, user_cb
    )

    result = rve.solve(**merged_solve_kwargs)
    recorder.finalize()
    gif_path = recorder.save_gif(output_path, **gif_opts)
    return result, gif_path
