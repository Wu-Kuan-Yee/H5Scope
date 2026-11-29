"""Headless smoke tests for the desktop interface."""

from __future__ import annotations

import os
from pathlib import Path

import h5py
import numpy as np
import pytest
from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication

from h5scope.ui.main_window import MainWindow


@pytest.fixture(scope="session")
def qapplication() -> QApplication:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QApplication.instance() or QApplication([])


def test_main_window_opens_file_and_displays_dataset(
    tmp_path: Path,
    qapplication: QApplication,
) -> None:
    del qapplication
    filename = tmp_path / "sample.h5"
    with h5py.File(filename, "w") as h5file:
        mesh = h5file.create_group("mesh")
        mesh.create_dataset("coordinates", data=np.arange(6).reshape(2, 3))
        h5file.create_dataset("field", data=np.arange(6).reshape(2, 3))
        h5file.create_dataset("cube", data=np.arange(24).reshape(2, 3, 4))

    window = MainWindow()
    window.open_file(filename)

    assert window.windowTitle() == "H5Scope — sample.h5"
    assert window.object_viewer.heading.text() == "File root"

    root = window.file_tree.topLevelItem(0)
    field_item = next(
        root.child(index)
        for index in range(root.childCount())
        if root.child(index).text(0) == "field"
    )
    loaded = QEventLoop()
    window.object_viewer.dataset_loaded.connect(loaded.quit)
    window.file_tree.setCurrentItem(field_item)
    QTimer.singleShot(5000, loaded.quit)
    loaded.exec()

    assert window.object_viewer.heading.text() == "/field"
    assert window.object_viewer.data_table.rowCount() == 2
    assert window.object_viewer.data_table.columnCount() == 4

    cube_item = next(
        root.child(index)
        for index in range(root.childCount())
        if root.child(index).text(0) == "cube"
    )
    cube_loaded = QEventLoop()
    window.object_viewer.preview_loaded.connect(cube_loaded.quit)
    window.file_tree.setCurrentItem(cube_item)
    QTimer.singleShot(5000, cube_loaded.quit)
    cube_loaded.exec()

    assert window.object_viewer._x_axis_combo.currentData() == 2
    assert window.object_viewer._y_axis_combo.currentData() == 1
    assert set(window.object_viewer._fixed_controls) == {0}

    sliced = QEventLoop()
    window.object_viewer.preview_loaded.connect(sliced.quit)
    window.object_viewer._x_axis_combo.setCurrentIndex(0)
    QTimer.singleShot(5000, sliced.quit)
    sliced.exec()

    assert window.object_viewer._x_axis_combo.currentData() == 0
    assert window.object_viewer._y_axis_combo.currentData() == 1
    assert set(window.object_viewer._fixed_controls) == {2}
    assert window.object_viewer.data_table.rowCount() == 3
    assert window.object_viewer.data_table.columnCount() == 3

    window.close()
