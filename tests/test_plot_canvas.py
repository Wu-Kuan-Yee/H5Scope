"""Headless tests for scientific plot rendering."""

from __future__ import annotations

import os

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from h5scope.hdf5.jorek import JOREKFieldMesh, JOREKVariable
from h5scope.ui.plot_canvas import PlotCanvas


@pytest.fixture(scope="module")
def qapplication() -> QApplication:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QApplication.instance() or QApplication([])


@pytest.mark.parametrize("plot_kind", ["heatmap", "contour", "contourf", "surface"])
def test_matrix_plot_modes_render(plot_kind: str, qapplication: QApplication) -> None:
    del qapplication
    canvas = PlotCanvas()
    values = np.arange(12, dtype=np.float64).reshape(3, 4)

    canvas.plot_array(
        values,
        title="test field",
        plot_kind=plot_kind,
        x_values=np.asarray([0, 2, 4, 6]),
        y_values=np.asarray([1, 3, 5]),
        x_label="Radial index",
        y_label="Poloidal index",
    )

    assert canvas.figure.axes
    assert canvas.figure.axes[0].get_title() == "test field"
    assert canvas.figure.axes[0].get_xlabel() == "Radial index"
    assert canvas.figure.axes[0].get_ylabel() == "Poloidal index"


def test_single_row_matrix_falls_back_to_heatmap(qapplication: QApplication) -> None:
    del qapplication
    canvas = PlotCanvas()
    canvas.plot_array(np.arange(4).reshape(1, 4), title="single row", plot_kind="contour")

    assert canvas.figure.axes[0].images


def test_jorek_field_map_renders(qapplication: QApplication) -> None:
    del qapplication
    canvas = PlotCanvas()
    mesh = JOREKFieldMesh(
        r=np.asarray([1.0, 2.0, 2.0, 1.0]),
        z=np.asarray([-1.0, -1.0, 1.0, 1.0]),
        values=np.asarray([0.0, 1.0, 2.0, 1.0]),
        triangles=np.asarray([[0, 1, 2], [0, 2, 3]]),
        variable=JOREKVariable(1, "Psi", "Poloidal magnetic flux"),
        phi=0.0,
        subdivisions=2,
    )

    canvas.plot_jorek_field(mesh)

    assert canvas.figure.axes
    assert canvas.figure.axes[0].get_title().startswith("Psi")
