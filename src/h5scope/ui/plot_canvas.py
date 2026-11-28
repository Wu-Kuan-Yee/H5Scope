"""Matplotlib canvas used for dataset previews."""

from __future__ import annotations

import numpy as np
from matplotlib.backends.backend_qtagg import (
    FigureCanvasQTAgg,
    NavigationToolbar2QT,
)
from matplotlib.figure import Figure


class PlotCanvas(FigureCanvasQTAgg):
    """A compact canvas for one-dimensional and two-dimensional arrays."""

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

    def plot_array(self, values: np.ndarray, *, title: str) -> None:
        """Plot a scalar, vector, or matrix when its dtype is numeric."""

        array = np.asarray(values)
        self.figure.clear()
        axes = self.figure.add_subplot(111)

        if array.size == 0:
            axes.set_axis_off()
            axes.text(0.5, 0.5, "The selected dataset slice is empty.", ha="center", va="center")
            self.draw_idle()
            return

        if array.dtype.kind not in "biufc":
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
            axes.set_axis_off()
            axes.text(
                0.5,
                0.5,
                f"Value: {array.item():.6g}",
                ha="center",
                va="center",
            )
        elif array.ndim == 1:
            axes.plot(np.arange(array.size), array)
            axes.set_xlabel("Sample index")
            axes.set_ylabel("Value")
            axes.grid(True, alpha=0.25)
        elif array.ndim == 2:
            image = axes.imshow(
                array,
                origin="lower",
                aspect="auto",
                interpolation="nearest",
            )
            axes.set_xlabel("Sample index (axis -1)")
            axes.set_ylabel("Sample index (axis -2)")
            self.figure.colorbar(image, ax=axes, label="Value")
        else:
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


__all__ = ["NavigationToolbar2QT", "PlotCanvas"]
