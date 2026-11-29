"""Asynchronous JOREK restart field visualizer."""

from __future__ import annotations

import math
from pathlib import Path

from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from h5scope.hdf5.jorek import JOREKFieldMesh, JOREKMetadata, JOREKReader

from .async_tasks import AsyncTaskPool, TaskHandle
from .plot_canvas import NavigationToolbar2QT, PlotCanvas


class JOREKViewer(QWidget):
    """Inspect restart metadata and visualize interpolated JOREK poloidal fields."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._reader: JOREKReader | None = None
        self._filename: Path | None = None
        self._metadata: JOREKMetadata | None = None
        self._mesh: JOREKFieldMesh | None = None
        self._active_task: TaskHandle | None = None
        self._tasks = AsyncTaskPool(self, max_workers=1)

        layout = QVBoxLayout(self)
        controls = QHBoxLayout()

        controls.addWidget(QLabel("Variable layout:"))
        self.layout_combo = QComboBox()
        self.layout_combo.addItem("Automatic / unknown extensions", None)
        self.layout_combo.addItem(
            "Model 600: T, Vpar, rho, rhoimp (current build)",
            "model600-tite0-vpar1-rho1-neutrals0-impurities1",
        )
        self.layout_combo.currentIndexChanged.connect(self._layout_changed)
        controls.addWidget(self.layout_combo)

        controls.addWidget(QLabel("Variable:"))
        self.variable_combo = QComboBox()
        self.variable_combo.setMinimumWidth(160)
        self.variable_combo.currentIndexChanged.connect(self._request_field)
        controls.addWidget(self.variable_combo)

        controls.addWidget(QLabel("Toroidal angle:"))
        self.phi_spin = QDoubleSpinBox()
        self.phi_spin.setRange(-360.0, 360.0)
        self.phi_spin.setDecimals(2)
        self.phi_spin.setSuffix("°")
        self.phi_spin.setToolTip("Toroidal angle in degrees.")
        self.phi_spin.valueChanged.connect(self._request_field)
        controls.addWidget(self.phi_spin)

        controls.addWidget(QLabel("Points / element:"))
        self.resolution_spin = QSpinBox()
        self.resolution_spin.setRange(2, 32)
        self.resolution_spin.setValue(8)
        self.resolution_spin.valueChanged.connect(self._request_field)
        controls.addWidget(self.resolution_spin)

        controls.addWidget(QLabel("Rendering:"))
        self.plot_kind_combo = QComboBox()
        self.plot_kind_combo.addItem("Field map", "field")
        self.plot_kind_combo.addItem("Contour lines", "contour")
        self.plot_kind_combo.addItem("Filled contours", "contourf")
        self.plot_kind_combo.addItem("3D surface", "surface")
        self.plot_kind_combo.currentIndexChanged.connect(self._render_cached_mesh)
        controls.addWidget(self.plot_kind_combo)
        controls.addStretch(1)
        self.refresh_button = QPushButton("Rebuild")
        self.refresh_button.clicked.connect(self._request_field)
        controls.addWidget(self.refresh_button)
        layout.addLayout(controls)

        self.status_label = QLabel("Open a JOREK HDF5 restart file to inspect its fields.")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        self.plot_canvas = PlotCanvas()
        self.plot_toolbar = NavigationToolbar2QT(self.plot_canvas, self)
        layout.addWidget(self.plot_toolbar)
        layout.addWidget(self.plot_canvas, 1)

        self._set_controls_enabled(False)

    def _set_controls_enabled(self, enabled: bool) -> None:
        self.layout_combo.setEnabled(enabled)
        self.variable_combo.setEnabled(enabled)
        self.phi_spin.setEnabled(enabled)
        self.resolution_spin.setEnabled(enabled)
        self.plot_kind_combo.setEnabled(enabled)
        self.refresh_button.setEnabled(enabled)

    def _cancel_active_task(self) -> None:
        if self._active_task is not None:
            self._tasks.cancel(self._active_task)
            self._active_task = None

    def _layout_changed(self, *_args) -> None:
        if self._filename is not None:
            self.set_file(self._filename)

    def set_file(self, filename: str | Path | None) -> None:
        """Load metadata for a JOREK file in a background task."""

        self._cancel_active_task()
        self._filename = Path(filename).expanduser() if filename is not None else None
        self._reader = None
        self._metadata = None
        self._mesh = None
        self.variable_combo.clear()

        if filename is None:
            self._set_controls_enabled(False)
            self.status_label.setText("No JOREK restart file is open.")
            self.plot_canvas.show_message("Open a JOREK HDF5 restart file.")
            return

        self._set_controls_enabled(False)
        self.layout_combo.setEnabled(True)
        self._reader = JOREKReader(
            filename,
            variable_layout=self.layout_combo.currentData(),
        )
        self.status_label.setText("Reading JOREK restart metadata…")
        self.plot_canvas.show_message("Reading JOREK restart metadata…")
        reader = self._reader
        handle = self._tasks.submit(reader.get_metadata)
        self._active_task = handle
        handle.signals.finished.connect(self._metadata_loaded)
        handle.signals.failed.connect(self._task_failed)

    def _metadata_loaded(self, task_id: int, result: object) -> None:
        if self._active_task is None or task_id != self._active_task.task_id:
            return
        self._active_task = None
        metadata = result
        if not isinstance(metadata, JOREKMetadata):
            self.status_label.setText("The JOREK metadata reader returned an unexpected result.")
            return

        self._metadata = metadata
        self.variable_combo.blockSignals(True)
        for variable in metadata.variables:
            self.variable_combo.addItem(
                f"{variable.index}: {variable.name}",
                variable.index,
            )
        self.variable_combo.blockSignals(False)

        time_text = "not recorded" if metadata.time is None else f"{metadata.time:.8g}"
        layout_text = metadata.variable_layout or "compile-time layout not specified"
        self.status_label.setText(
            f"JOREK model {metadata.model} · restart v{metadata.restart_version} · "
            f"{metadata.n_nodes:,} nodes · {metadata.n_elements:,} elements · "
            f"{metadata.n_var} variables · t = {time_text} · layout: {layout_text}"
        )
        self._set_controls_enabled(True)
        self._request_field()

    def _request_field(self, *_args) -> None:
        if self._reader is None or self._metadata is None:
            return
        variable_index = self.variable_combo.currentData()
        if variable_index is None:
            return

        self._cancel_active_task()
        reader = self._reader
        phi = math.radians(self.phi_spin.value())
        subdivisions = self.resolution_spin.value()
        self.status_label.setText(f"Interpolating variable {variable_index} at phi={phi:.5g} rad…")
        self.plot_canvas.show_message("Interpolating JOREK finite-element field…")
        handle = self._tasks.submit(
            lambda: reader.read_field_mesh(
                int(variable_index),
                phi=phi,
                subdivisions=subdivisions,
            )
        )
        self._active_task = handle
        handle.signals.finished.connect(self._field_loaded)
        handle.signals.failed.connect(self._task_failed)

    def _field_loaded(self, task_id: int, result: object) -> None:
        if self._active_task is None or task_id != self._active_task.task_id:
            return
        self._active_task = None
        if not isinstance(result, JOREKFieldMesh):
            self.status_label.setText("The JOREK field reader returned an unexpected result.")
            return
        self._mesh = result
        self._render_cached_mesh()
        self.status_label.setText(
            f"Rendered {result.variable.name}: {result.values.size:,} sample points, "
            f"{result.triangles.shape[0]:,} triangles, phi={result.phi:.5g} rad."
        )

    def _render_cached_mesh(self, *_args) -> None:
        if self._mesh is None:
            return
        self.plot_canvas.plot_jorek_field(
            self._mesh,
            plot_kind=str(self.plot_kind_combo.currentData()),
        )

    def _task_failed(self, task_id: int, message: str) -> None:
        if self._active_task is None or task_id != self._active_task.task_id:
            return
        self._active_task = None
        self.status_label.setText(f"JOREK operation failed: {message}")
        self.plot_canvas.show_message(
            "This JOREK restart could not be reconstructed by the current visualizer.\n\n" + message
        )
