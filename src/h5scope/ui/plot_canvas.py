"""Matplotlib canvas used for general arrays and JOREK field meshes."""

from __future__ import annotations

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from matplotlib.tri import Triangulation

from h5scope.hdf5.jorek import JOREKFieldMesh


class PlotCanvas(FigureCanvasQTAgg):
    """A canvas for curves, heatmaps, contours, surfaces, and unstructured fields."""

    def __init__(self, parent=None) -> None:
        self.figure = Figure(figsize=(6, 4), constrained_layout=True)
        super().__init__(self.figure)
        if parent is not None:
            self.setParent(parent)
        self.show_message("Select a numeric dataset to visualize.")

    def show_message(self, message: str) -> None:
        self.figure.clear()
        axes = self.figure.add_subplot(111)
        axes.set_axis_off()
        axes.text(
            0.5,
            0.5,
            message,
            horizontalalignment="center",
            verticalalignment="center",
            transform=axes.transAxes,
            wrap=True,
        )
        self.draw_idle()

    def plot_array(
        self,
        values: np.ndarray,
        *,
        title: str,
        plot_kind: str = "auto",
        x_values: np.ndarray | None = None,
        y_values: np.ndarray | None = None,
        x_label: str | None = None,
        y_label: str | None = None,
    ) -> None:
        """Plot a scalar, vector, or matrix when its dtype is numeric."""

        array = np.asarray(values)
        self.figure.clear()

        if array.size == 0:
            axes = self.figure.add_subplot(111)
            axes.set_axis_off()
            axes.text(0.5, 0.5, "The selected dataset slice is empty.", ha="center", va="center")
            self.draw_idle()
            return

        if array.dtype.kind not in "biufc":
            axes = self.figure.add_subplot(111)
            axes.set_axis_off()
            axes.text(
                0.5,
                0.5,
                "Visualization is available for numeric datasets.",
                ha="center",
                va="center",
                wrap=True,
            )
            self.draw_idle()
            return

        if np.iscomplexobj(array):
            array = np.abs(array)

        if array.ndim == 0:
            axes = self.figure.add_subplot(111)
            axes.set_axis_off()
            axes.text(0.5, 0.5, f"Value: {array.item():.6g}", ha="center", va="center")
        elif array.ndim == 1:
            axes = self.figure.add_subplot(111)
            x_axis = np.arange(array.size) if x_values is None else np.asarray(x_values)
            axes.plot(x_axis, array)
            axes.set_xlabel(x_label or "Sample index")
            axes.set_ylabel(y_label or "Value")
            axes.grid(True, alpha=0.25)
        elif array.ndim == 2:
            x_axis = np.arange(array.shape[1]) if x_values is None else np.asarray(x_values)
            y_axis = np.arange(array.shape[0]) if y_values is None else np.asarray(y_values)
            x_grid, y_grid = np.meshgrid(x_axis, y_axis)
            can_draw_surface = min(array.shape) >= 2

            if plot_kind == "surface" and can_draw_surface:
                axes = self.figure.add_subplot(111, projection="3d")
                artist = axes.plot_surface(x_grid, y_grid, array, cmap="viridis")
                axes.set_zlabel("Value")
                self.figure.colorbar(artist, ax=axes, label="Value", shrink=0.75)
            else:
                axes = self.figure.add_subplot(111)
                if plot_kind == "contour" and can_draw_surface:
                    artist = axes.contour(x_grid, y_grid, array, levels=20)
                    self.figure.colorbar(artist, ax=axes, label="Value")
                elif plot_kind == "contourf" and can_draw_surface:
                    artist = axes.contourf(x_grid, y_grid, array, levels=32)
                    self.figure.colorbar(artist, ax=axes, label="Value")
                else:
                    x_extent = (
                        (x_axis[0] - 0.5, x_axis[0] + 0.5)
                        if x_axis.size == 1
                        else (x_axis[0], x_axis[-1])
                    )
                    y_extent = (
                        (y_axis[0] - 0.5, y_axis[0] + 0.5)
                        if y_axis.size == 1
                        else (y_axis[0], y_axis[-1])
                    )
                    artist = axes.imshow(
                        array,
                        origin="lower",
                        aspect="auto",
                        interpolation="nearest",
                        extent=(*x_extent, *y_extent),
                    )
                    self.figure.colorbar(artist, ax=axes, label="Value")
            axes.set_xlabel(x_label or "Sample index (x)")
            axes.set_ylabel(y_label or "Sample index (y)")
        else:
            axes = self.figure.add_subplot(111)
            axes.set_axis_off()
            axes.text(
                0.5,
                0.5,
                "Select a scalar, vector, or matrix slice to visualize.",
                ha="center",
                va="center",
            )

        axes.set_title(title)
        self.draw_idle()

    def plot_jorek_field(
        self,
        mesh: JOREKFieldMesh,
        *,
        plot_kind: str = "field",
    ) -> None:
        """Render an interpolated JOREK poloidal field on its unstructured mesh."""

        self.figure.clear()
        triangulation = Triangulation(mesh.r, mesh.z, mesh.triangles)
        title = f"{mesh.variable.name} — toroidal angle {mesh.phi:.5g} rad"

        if plot_kind == "surface":
            axes = self.figure.add_subplot(111, projection="3d")
            artist = axes.plot_trisurf(
                triangulation,
                mesh.values,
                cmap="viridis",
                linewidth=0.0,
            )
            axes.set_xlabel("R (m)")
            axes.set_ylabel("Z (m)")
            axes.set_zlabel(mesh.variable.name)
            self.figure.colorbar(artist, ax=axes, label=mesh.variable.name, shrink=0.75)
        else:
            axes = self.figure.add_subplot(111)
            if plot_kind == "contour":
                artist = axes.tricontour(triangulation, mesh.values, levels=24)
            elif plot_kind == "contourf":
                artist = axes.tricontourf(triangulation, mesh.values, levels=48)
            else:
                artist = axes.tripcolor(
                    triangulation,
                    mesh.values,
                    shading="gouraud",
                )
            self.figure.colorbar(artist, ax=axes, label=mesh.variable.name)
            axes.set_xlabel("R (m)")
            axes.set_ylabel("Z (m)")
            axes.set_aspect("equal", adjustable="datalim")
            axes.grid(True, alpha=0.15)

        axes.set_title(title)
        self.draw_idle()


__all__ = ["NavigationToolbar2QT", "PlotCanvas"]
