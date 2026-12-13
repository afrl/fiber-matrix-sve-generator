"""Interactive 3D Matplotlib viewer for deformable cylinders, NURBS particles, and meshes.

Provides an interactive ``Axes3D`` session with ``matplotlib.widgets`` controls
(cutaway slice slider, opacity slider, visibility toggles, and camera reset button).
Constructing viewers with ``show=False`` (the default) is completely non-blocking and
safe under the headless ``Agg`` backend for automated testing.
"""

from __future__ import annotations

from collections.abc import Sequence
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

try:
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Button, CheckButtons, Slider

    _mpl_import_error: Optional[BaseException] = None
except (ImportError, OSError) as exc:
    plt = None  # type: ignore[assignment]
    Button = None  # type: ignore[assignment]
    CheckButtons = None  # type: ignore[assignment]
    Slider = None  # type: ignore[assignment]
    _mpl_import_error = exc

from fiber_matrix.models.boundary_3d import BoxDomain3D
from fiber_matrix.models.cylinder_3d import DeformableCylinder3D
from fiber_matrix.models.rigid_particle_3d import RigidNURBSParticle3D
from fiber_matrix.visualization.plotting_3d import (
    Mesh3DPlotData,
    _VALID_CUTAWAY_MODES,
    _remove_managed_colorbar,
    draw_cylinders_3d,
    draw_mesh_3d,
    draw_nurbs_particles_3d,
    draw_voids_3d,
    load_3d_mesh_for_plotting,
)


_VALID_VIEWER_MODES = ("cylinders", "nurbs", "voids", "mesh")

_TOGGLE_NAME_MAP: Dict[str, str] = {
    "ghosts": "show_ghosts",
    "show_ghosts": "show_ghosts",
    "box": "show_box",
    "show_box": "show_box",
    "centerlines": "show_centerlines",
    "show_centerlines": "show_centerlines",
    "voids": "show_voids",
    "show_voids": "show_voids",
    "wireframe": "show_wireframe",
    "show_wireframe": "show_wireframe",
    "matrix": "show_matrix",
    "show_matrix": "show_matrix",
    "inclusions": "show_inclusions",
    "show_inclusions": "show_inclusions",
    "clip inclusions": "clip_inclusions",
    "clip_inclusions": "clip_inclusions",
}


def _check_matplotlib() -> None:
    if plt is None:
        detail = f" ({_mpl_import_error})" if _mpl_import_error is not None else ""
        raise ImportError(
            f"Matplotlib is required for InteractiveViewer3D{detail}."
        ) from _mpl_import_error


class InteractiveViewer3D:
    """Interactive 3D viewer supporting ``"cylinders"``, ``"nurbs"``, and ``"mesh"`` modes.

    Attributes
    ----------
    mode : str
        One of ``"cylinders"``, ``"nurbs"``, or ``"mesh"``.
    fig : matplotlib.figure.Figure
        Matplotlib figure hosting the 3D scene and control widgets.
    ax : mpl_toolkits.mplot3d.Axes3D
        Primary 3D axes.
    widgets : Dict[str, Any]
        Mode-specific widget handles:
        - ``"cylinders"``: ``{"alpha_slider", "toggles", "reset_button"}``
        - ``"nurbs"``: ``{"alpha_slider", "toggles", "reset_button"}``
        - ``"mesh"``: ``{"cutaway_slider", "alpha_slider", "toggles", "reset_button"}``
    state : Dict[str, Any]
        Mutable viewer state dictionary synchronized with all widgets.
    """

    def __init__(
        self,
        mode: str,
        *,
        cylinders: Optional[Sequence[DeformableCylinder3D]] = None,
        particles: Optional[Sequence[RigidNURBSParticle3D]] = None,
        voids: Optional[Sequence[RigidNURBSParticle3D]] = None,
        domain: Optional[BoxDomain3D] = None,
        mesh: Optional[Union[str, Path, Mesh3DPlotData]] = None,
        figsize: Tuple[float, float] = (10.2, 6.8),
        elev: float = 24.0,
        azim: float = -52.0,
        cutaway_mode: str = "octant",
        cut_fraction: float = 0.52,
        alpha: float = 1.0,
        show_ghosts: bool = True,
        show_box: bool = True,
        show_centerlines: bool = False,
        show_voids: bool = True,
        show_wireframe: bool = True,
        show_matrix: bool = True,
        show_inclusions: bool = True,
        clip_inclusions: bool = False,
        title: Optional[str] = None,
        render_kwargs: Optional[Dict[str, Any]] = None,
    ) -> None:
        _check_matplotlib()
        if mode not in _VALID_VIEWER_MODES:
            raise ValueError(
                f"mode must be one of {_VALID_VIEWER_MODES}, got {mode!r}."
            )
        if cutaway_mode not in _VALID_CUTAWAY_MODES:
            raise ValueError(
                f"cutaway_mode must be one of {_VALID_CUTAWAY_MODES}, got {cutaway_mode!r}."
            )
        if not math.isfinite(cut_fraction) or not (0.0 <= float(cut_fraction) <= 1.0):
            raise ValueError(f"cut_fraction must be in [0, 1], got {cut_fraction!r}.")
        if not math.isfinite(alpha) or not (0.0 <= float(alpha) <= 1.0):
            raise ValueError(f"alpha must be in [0, 1], got {alpha!r}.")

        if mode == "cylinders":
            if cylinders is None or domain is None:
                raise ValueError("mode='cylinders' requires both 'cylinders' and 'domain'.")
        elif mode == "nurbs":
            if particles is None or domain is None:
                raise ValueError("mode='nurbs' requires both 'particles' and 'domain'.")
        elif mode == "voids":
            if voids is None or domain is None:
                raise ValueError("mode='voids' requires both 'voids' and 'domain'.")
        elif mode == "mesh":
            if mesh is None:
                raise ValueError("mode='mesh' requires 'mesh'.")

        self.mode: str = mode
        self._cylinders: List[DeformableCylinder3D] = list(cylinders) if cylinders is not None else []
        self._particles: List[RigidNURBSParticle3D] = list(particles) if particles is not None else []
        self._voids: List[RigidNURBSParticle3D] = list(voids) if voids is not None else []
        self._domain: Optional[BoxDomain3D] = domain
        self._render_kwargs: Dict[str, Any] = dict(render_kwargs) if render_kwargs is not None else {}

        if mode == "mesh":
            inc_group = self._render_kwargs.pop("inclusion_group_name", None)
            self._mesh_data: Optional[Mesh3DPlotData] = (
                mesh
                if isinstance(mesh, Mesh3DPlotData)
                else load_3d_mesh_for_plotting(mesh, inclusion_group_name=inc_group)
            )
        else:
            self._mesh_data = None

        self._initial_elev: float = float(elev)
        self._initial_azim: float = float(azim)
        self._title: Optional[str] = title
        self._colorbar: Any = None
        self._syncing_widgets: bool = False
        self._toggle_labels: Tuple[str, ...] = ()

        self.state: Dict[str, Any] = {
            "elev": float(elev),
            "azim": float(azim),
            "cutaway_mode": str(cutaway_mode),
            "cut_fraction": float(cut_fraction),
            "alpha": float(alpha),
            "show_ghosts": bool(show_ghosts),
            "show_box": bool(show_box),
            "show_centerlines": bool(show_centerlines),
            "show_voids": bool(show_voids),
            "show_wireframe": bool(show_wireframe),
            "show_matrix": bool(show_matrix),
            "show_inclusions": bool(show_inclusions),
            "clip_inclusions": bool(clip_inclusions),
        }

        self.fig = plt.figure(figsize=figsize, facecolor="white")
        # Reserve left panel for toggles/reset and bottom strip for sliders;
        # leave right margin clear for optional managed colorbar.
        self._ax_rect: Tuple[float, float, float, float] = (0.26, 0.18, 0.62, 0.74)
        self.ax = self.fig.add_axes(self._ax_rect, projection="3d")
        self.widgets: Dict[str, Any] = {}

        self._build_widgets()
        self.update()

    def _build_widgets(self) -> None:
        """Create mode-specific Matplotlib widgets and connect callbacks."""
        if self.mode == "cylinders":
            labels = ["Ghosts", "Box", "Centerlines"]
            actives = [
                self.state["show_ghosts"],
                self.state["show_box"],
                self.state["show_centerlines"],
            ]
            if self._voids:
                labels.append("Voids")
                actives.append(self.state["show_voids"])
            self._toggle_labels = tuple(labels)
        elif self.mode == "nurbs":
            labels = ["Ghosts", "Box"]
            actives = [
                self.state["show_ghosts"],
                self.state["show_box"],
            ]
            if self._voids:
                labels.append("Voids")
                actives.append(self.state["show_voids"])
            self._toggle_labels = tuple(labels)
        elif self.mode == "voids":
            self._toggle_labels = ("Ghosts", "Box")
            actives = [
                self.state["show_ghosts"],
                self.state["show_box"],
            ]
        else:  # "mesh"
            self._toggle_labels = ("Matrix", "Inclusions", "Wireframe", "Clip Inclusions")
            actives = [
                self.state["show_matrix"],
                self.state["show_inclusions"],
                self.state["show_wireframe"],
                self.state["clip_inclusions"],
            ]

        toggle_ax = self.fig.add_axes([0.02, 0.48, 0.20, 0.32], facecolor="#f8fafc")
        toggles = CheckButtons(toggle_ax, list(self._toggle_labels), actives)
        toggles.on_clicked(self._on_toggle_clicked)
        self.widgets["toggles"] = toggles

        reset_ax = self.fig.add_axes([0.04, 0.36, 0.16, 0.07])
        reset_btn = Button(reset_ax, "Reset View", color="#e2e8f0", hovercolor="#cbd5e1")
        reset_btn.on_clicked(self._on_reset_clicked)
        self.widgets["reset_button"] = reset_btn

        if self.mode == "mesh":
            cut_ax = self.fig.add_axes([0.28, 0.09, 0.56, 0.035], facecolor="#f1f5f9")
            cut_slider = Slider(
                cut_ax,
                "Cutaway",
                0.0,
                1.0,
                valinit=self.state["cut_fraction"],
                valstep=0.01,
            )
            cut_slider.on_changed(self._on_cutaway_changed)
            self.widgets["cutaway_slider"] = cut_slider

            alpha_ax = self.fig.add_axes([0.28, 0.035, 0.56, 0.035], facecolor="#f1f5f9")
        else:
            alpha_ax = self.fig.add_axes([0.28, 0.06, 0.56, 0.035], facecolor="#f1f5f9")

        alpha_slider = Slider(
            alpha_ax,
            "Opacity",
            0.0,
            1.0,
            valinit=self.state["alpha"],
            valstep=0.02,
        )
        alpha_slider.on_changed(self._on_alpha_changed)
        self.widgets["alpha_slider"] = alpha_slider

    def _capture_camera_from_axes(self) -> None:
        """Preserve any interactive mouse rotation before widget-triggered redraws."""
        if getattr(self.ax, "elev", None) is not None:
            self.state["elev"] = float(self.ax.elev)
        if getattr(self.ax, "azim", None) is not None:
            self.state["azim"] = float(self.ax.azim)

    def _on_toggle_clicked(self, label: Optional[str]) -> None:
        if self._syncing_widgets or label is None:
            return
        key = _TOGGLE_NAME_MAP.get(str(label).strip().lower())
        if key is None:
            return
        self._capture_camera_from_axes()
        self.state[key] = not bool(self.state[key])
        self.update()

    def _on_alpha_changed(self, val: float) -> None:
        if self._syncing_widgets:
            return
        self._capture_camera_from_axes()
        self.state["alpha"] = float(val)
        self.update()

    def _on_cutaway_changed(self, val: float) -> None:
        if self._syncing_widgets:
            return
        self._capture_camera_from_axes()
        self.state["cut_fraction"] = float(val)
        self.update()

    def _on_reset_clicked(self, _event: Any) -> None:
        self.reset_view()

    def _clear_managed_colorbar(self) -> None:
        """Remove any prior colorbar cleanly and restore the 3D axes geometry."""
        if self._colorbar is not None:
            try:
                self._colorbar.remove()
            except Exception:
                pass
            self._colorbar = None
        _remove_managed_colorbar(self.ax)
        self.ax.set_position(self._ax_rect, which="both")

    def update(self) -> None:
        """Redraw the 3D scene reflecting ``self.state`` without stacking colorbars."""
        self._clear_managed_colorbar()

        if self.mode == "cylinders":
            assert self._domain is not None
            kwargs = dict(self._render_kwargs)
            kwargs.update(
                {
                    "fig": self.fig,
                    "ax": self.ax,
                    "show_periodic_ghosts": bool(self.state["show_ghosts"]),
                    "show_domain_box": bool(self.state["show_box"]),
                    "show_centerlines": bool(self.state["show_centerlines"]),
                    "voids": self._voids if self._voids else None,
                    "show_voids": bool(self.state["show_voids"]),
                    "elev": float(self.state["elev"]),
                    "azim": float(self.state["azim"]),
                    "alpha": float(self.state["alpha"]),
                }
            )
            if self._title is not None and "title" not in kwargs:
                kwargs["title"] = self._title
            draw_cylinders_3d(self._cylinders, self._domain, **kwargs)
        elif self.mode == "nurbs":
            assert self._domain is not None
            kwargs = dict(self._render_kwargs)
            kwargs.update(
                {
                    "fig": self.fig,
                    "ax": self.ax,
                    "show_periodic_ghosts": bool(self.state["show_ghosts"]),
                    "show_domain_box": bool(self.state["show_box"]),
                    "voids": self._voids if self._voids else None,
                    "show_voids": bool(self.state["show_voids"]),
                    "elev": float(self.state["elev"]),
                    "azim": float(self.state["azim"]),
                    "alpha": float(self.state["alpha"]),
                }
            )
            if self._title is not None and "title" not in kwargs:
                kwargs["title"] = self._title
            draw_nurbs_particles_3d(self._particles, self._domain, **kwargs)
        elif self.mode == "voids":
            assert self._domain is not None
            kwargs = dict(self._render_kwargs)
            kwargs.update(
                {
                    "fig": self.fig,
                    "ax": self.ax,
                    "show_periodic_ghosts": bool(self.state["show_ghosts"]),
                    "show_domain_box": bool(self.state["show_box"]),
                    "elev": float(self.state["elev"]),
                    "azim": float(self.state["azim"]),
                    "alpha": float(self.state["alpha"]),
                }
            )
            if self._title is not None and "title" not in kwargs:
                kwargs["title"] = self._title
            draw_voids_3d(self._voids, self._domain, **kwargs)
        else:  # "mesh"
            assert self._mesh_data is not None
            kwargs = dict(self._render_kwargs)
            kwargs.update(
                {
                    "fig": self.fig,
                    "ax": self.ax,
                    "cutaway": str(self.state["cutaway_mode"]),
                    "cut_fraction": float(self.state["cut_fraction"]),
                    "clip_inclusions": bool(self.state["clip_inclusions"]),
                    "show_matrix": bool(self.state["show_matrix"]),
                    "show_inclusions": bool(self.state["show_inclusions"]),
                    "show_wireframe": bool(self.state["show_wireframe"]),
                    "matrix_alpha": float(self.state["alpha"]),
                    "elev": float(self.state["elev"]),
                    "azim": float(self.state["azim"]),
                }
            )
            if self._title is not None and "title" not in kwargs:
                kwargs["title"] = self._title
            draw_mesh_3d(self._mesh_data, **kwargs)

        self._colorbar = getattr(self.ax, "_fm_colorbar", None)
        self.fig.canvas.draw_idle()

    def set_view(self, elev: float, azim: float) -> None:
        """Set camera elevation and azimuth angles in degrees."""
        el = float(elev)
        az = float(azim)
        if not (math.isfinite(el) and math.isfinite(az)):
            raise ValueError(f"elev and azim must be finite floats, got ({elev!r}, {azim!r}).")
        self.state["elev"] = el
        self.state["azim"] = az
        self.ax.view_init(elev=el, azim=az)
        self.fig.canvas.draw_idle()

    def set_cutaway(self, mode: str, fraction: float = 0.52) -> None:
        """Update cutaway mode and normalized cut fraction in ``[0, 1]``."""
        if mode not in _VALID_CUTAWAY_MODES:
            raise ValueError(
                f"cutaway mode must be one of {_VALID_CUTAWAY_MODES}, got {mode!r}."
            )
        frac = float(fraction)
        if not math.isfinite(frac) or not (0.0 <= frac <= 1.0):
            raise ValueError(f"fraction must be in [0, 1], got {fraction!r}.")

        self.state["cutaway_mode"] = str(mode)
        self.state["cut_fraction"] = frac

        if "cutaway_slider" in self.widgets:
            self._syncing_widgets = True
            try:
                self.widgets["cutaway_slider"].set_val(frac)
            finally:
                self._syncing_widgets = False

        self.update()

    def set_opacity(self, alpha: float) -> None:
        """Update opacity in ``[0, 1]``."""
        val = float(alpha)
        if not math.isfinite(val) or not (0.0 <= val <= 1.0):
            raise ValueError(f"alpha must be in [0, 1], got {alpha!r}.")

        self.state["alpha"] = val
        if "alpha_slider" in self.widgets:
            self._syncing_widgets = True
            try:
                self.widgets["alpha_slider"].set_val(val)
            finally:
                self._syncing_widgets = False

        self.update()

    def set_toggle(self, name: str, value: bool) -> None:
        """Programmatically set a boolean toggle by label or state key."""
        key = _TOGGLE_NAME_MAP.get(str(name).strip().lower())
        if key is None:
            raise ValueError(
                f"Unknown toggle name {name!r}. Valid names: {sorted(_TOGGLE_NAME_MAP.keys())}."
            )
        desired = bool(value)
        self.state[key] = desired

        # Synchronize CheckButtons visual state without triggering recursive callbacks.
        toggles = self.widgets.get("toggles")
        if toggles is not None:
            statuses = list(toggles.get_status())
            for idx, lbl in enumerate(self._toggle_labels):
                if _TOGGLE_NAME_MAP.get(lbl.strip().lower()) == key:
                    if bool(statuses[idx]) != desired:
                        self._syncing_widgets = True
                        try:
                            toggles.set_active(idx)
                        finally:
                            self._syncing_widgets = False
                    break

        self.update()

    def reset_view(self) -> None:
        """Reset camera angles back to initial defaults."""
        self.set_view(self._initial_elev, self._initial_azim)

    def save_snapshot(
        self, output_path: Union[str, Path], dpi: int = 150
    ) -> Path:
        """Save the current interactive viewer canvas to an image file."""
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        self.fig.savefig(str(out), dpi=int(dpi), facecolor="white")
        return out

    def show(self, block: bool = True) -> None:
        """Display the interactive Matplotlib window."""
        plt.show(block=bool(block))

    def close(self) -> None:
        """Close the viewer figure cleanly."""
        plt.close(self.fig)


def create_cylinder_viewer_3d(
    cylinders: Sequence[DeformableCylinder3D],
    domain: BoxDomain3D,
    *,
    show: bool = False,
    block: bool = True,
    **kwargs: Any,
) -> InteractiveViewer3D:
    """Create an ``InteractiveViewer3D`` for 3D deformable cylinders."""
    viewer_opts = {}
    render_opts = {}
    viewer_keys = {
        "figsize",
        "elev",
        "azim",
        "alpha",
        "show_ghosts",
        "show_box",
        "show_centerlines",
        "show_voids",
        "voids",
        "title",
    }
    for k, v in kwargs.items():
        if k == "show_periodic_ghosts":
            viewer_opts["show_ghosts"] = v
        elif k == "show_domain_box":
            viewer_opts["show_box"] = v
        elif k in viewer_keys:
            viewer_opts[k] = v
        else:
            render_opts[k] = v

    viewer = InteractiveViewer3D(
        mode="cylinders",
        cylinders=cylinders,
        domain=domain,
        render_kwargs=render_opts,
        **viewer_opts,
    )
    if show:
        viewer.show(block=block)
    return viewer


def create_void_viewer_3d(
    voids: Sequence[RigidNURBSParticle3D],
    domain: BoxDomain3D,
    *,
    show: bool = False,
    block: bool = True,
    **kwargs: Any,
) -> InteractiveViewer3D:
    """Create an ``InteractiveViewer3D`` for 3D closed-NURBS voids."""
    viewer_opts: Dict[str, Any] = {"alpha": 0.78}
    render_opts: Dict[str, Any] = {}
    viewer_keys = {
        "figsize",
        "elev",
        "azim",
        "alpha",
        "show_ghosts",
        "show_box",
        "title",
    }
    for k, v in kwargs.items():
        if k == "show_periodic_ghosts":
            viewer_opts["show_ghosts"] = v
        elif k == "show_domain_box":
            viewer_opts["show_box"] = v
        elif k in viewer_keys:
            viewer_opts[k] = v
        else:
            render_opts[k] = v

    viewer = InteractiveViewer3D(
        mode="voids",
        voids=voids,
        domain=domain,
        render_kwargs=render_opts,
        **viewer_opts,
    )
    if show:
        viewer.show(block=block)
    return viewer


def create_nurbs_viewer_3d(
    particles: Sequence[RigidNURBSParticle3D],
    domain: BoxDomain3D,
    *,
    show: bool = False,
    block: bool = True,
    **kwargs: Any,
) -> InteractiveViewer3D:
    """Create an ``InteractiveViewer3D`` for 3D rigid closed NURBS particles."""
    viewer_opts = {}
    render_opts = {}
    viewer_keys = {
        "figsize",
        "elev",
        "azim",
        "alpha",
        "show_ghosts",
        "show_box",
        "show_voids",
        "voids",
        "title",
    }
    for k, v in kwargs.items():
        if k == "show_periodic_ghosts":
            viewer_opts["show_ghosts"] = v
        elif k == "show_domain_box":
            viewer_opts["show_box"] = v
        elif k in viewer_keys:
            viewer_opts[k] = v
        else:
            render_opts[k] = v

    viewer = InteractiveViewer3D(
        mode="nurbs",
        particles=particles,
        domain=domain,
        render_kwargs=render_opts,
        **viewer_opts,
    )
    if show:
        viewer.show(block=block)
    return viewer


def create_void_viewer_3d(
    voids: Sequence[RigidNURBSParticle3D],
    domain: BoxDomain3D,
    *,
    show: bool = False,
    block: bool = True,
    **kwargs: Any,
) -> InteractiveViewer3D:
    """Create an ``InteractiveViewer3D`` for 3D closed-NURBS voids."""
    viewer_opts: Dict[str, Any] = {"alpha": 0.78}
    render_opts: Dict[str, Any] = {}
    viewer_keys = {
        "figsize",
        "elev",
        "azim",
        "alpha",
        "show_ghosts",
        "show_box",
        "title",
    }
    for k, v in kwargs.items():
        if k == "show_periodic_ghosts":
            viewer_opts["show_ghosts"] = v
        elif k == "show_domain_box":
            viewer_opts["show_box"] = v
        elif k in viewer_keys:
            viewer_opts[k] = v
        else:
            render_opts[k] = v

    viewer = InteractiveViewer3D(
        mode="voids",
        voids=voids,
        domain=domain,
        render_kwargs=render_opts,
        **viewer_opts,
    )
    if show:
        viewer.show(block=block)
    return viewer


def create_mesh_viewer_3d(
    mesh: Union[str, Path, Mesh3DPlotData],
    *,
    show: bool = False,
    block: bool = True,
    **kwargs: Any,
) -> InteractiveViewer3D:
    """Create an ``InteractiveViewer3D`` for a 3D conforming tetrahedral volume mesh."""
    viewer_opts = {}
    render_opts = {}
    viewer_keys = {
        "figsize",
        "elev",
        "azim",
        "cutaway_mode",
        "cut_fraction",
        "alpha",
        "show_wireframe",
        "show_matrix",
        "show_inclusions",
        "clip_inclusions",
        "title",
    }
    for k, v in kwargs.items():
        if k == "cutaway":
            viewer_opts["cutaway_mode"] = v
        elif k == "matrix_alpha":
            viewer_opts["alpha"] = v
        elif k in viewer_keys:
            viewer_opts[k] = v
        else:
            render_opts[k] = v

    viewer = InteractiveViewer3D(
        mode="mesh",
        mesh=mesh,
        render_kwargs=render_opts,
        **viewer_opts,
    )
    if show:
        viewer.show(block=block)
    return viewer


def create_void_viewer_3d(
    voids: Sequence[RigidNURBSParticle3D],
    domain: BoxDomain3D,
    *,
    show: bool = False,
    block: bool = True,
    **kwargs: Any,
) -> InteractiveViewer3D:
    """Create an ``InteractiveViewer3D`` for 3D closed-NURBS voids."""
    viewer_opts: Dict[str, Any] = {"alpha": 0.78}
    render_opts: Dict[str, Any] = {}
    viewer_keys = {
        "figsize",
        "elev",
        "azim",
        "alpha",
        "show_ghosts",
        "show_box",
        "title",
    }
    for k, v in kwargs.items():
        if k == "show_periodic_ghosts":
            viewer_opts["show_ghosts"] = v
        elif k == "show_domain_box":
            viewer_opts["show_box"] = v
        elif k in viewer_keys:
            viewer_opts[k] = v
        else:
            render_opts[k] = v

    viewer = InteractiveViewer3D(
        mode="voids",
        voids=voids,
        domain=domain,
        render_kwargs=render_opts,
        **viewer_opts,
    )
    if show:
        viewer.show(block=block)
    return viewer
