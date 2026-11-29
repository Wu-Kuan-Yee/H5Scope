"""Dataset metadata, attribute, table, and plot views."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPlainTextEdit,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from h5scope.hdf5 import DatasetMetadata, DatasetSlice, HDF5DataService, HDF5Reader

from .async_tasks import AsyncTaskPool, TaskHandle
from .jorek_viewer import JOREKViewer
from .plot_canvas import NavigationToolbar2QT, PlotCanvas


def _format_bytes(value: int) -> str:
    amount = float(value)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if amount < 1024.0 or unit == "TiB":
            return f"{amount:.3g} {unit}"
        amount /= 1024.0
    return f"{amount:.3g} TiB"


def _format_value(value: Any, *, limit: int = 500) -> str:
    if isinstance(value, np.ndarray):
        rendered = np.array2string(value, threshold=16, edgeitems=3)
    elif isinstance(value, str):
        rendered = value
    elif isinstance(value, bytes):
        rendered = repr(value)
    else:
        rendered = repr(value)

    if len(rendered) > limit:
        rendered = rendered[: limit - 1] + "…"
    return rendered


def _format_cell(value: Any) -> str:
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return str(value)
        return f"{value:.7g}"
    if isinstance(value, complex):
        return f"{value.real:.5g}{value.imag:+.5g}j"
    return str(value)


class DatasetViewer(QWidget):
    """Show information and bounded previews for the selected HDF5 object."""

    dataset_loaded = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._reader: HDF5Reader | None = None
        self._dataset_path: str | None = None
        self._slice_controls: list[QSpinBox] = []
        self._fixed_controls: dict[int, QSpinBox] = {}
        self._x_axis_combo: QComboBox | None = None
        self._y_axis_combo: QComboBox | None = None
        self._tasks = AsyncTaskPool(self, max_workers=2)
        self._active_task: TaskHandle | None = None
        self._last_values: np.ndarray | None = None
        self._last_slice: DatasetSlice | None = None
        self._metadata: DatasetMetadata | None = None
        self._data_service = HDF5DataService(cache_bytes=128 * 1024 * 1024)
        self._plot_title = ""

        layout = QVBoxLayout(self)
        self.heading = QLabel("Select a group or dataset")
        self.heading.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.heading)

        self.tabs = QTabWidget()
        layout.addWidget(self.tabs, 1)

        self.overview = QPlainTextEdit()
        self.overview.setReadOnly(True)
        self.overview.setPlaceholderText("Object metadata will appear here.")
        self.tabs.addTab(self.overview, "Overview")

        data_page = QWidget()
        data_layout = QVBoxLayout(data_page)
        self.slice_controls_widget = QWidget()
        self.slice_controls_layout = QHBoxLayout(self.slice_controls_widget)
        self.slice_controls_layout.setContentsMargins(0, 0, 0, 0)
        data_layout.addWidget(self.slice_controls_widget)
        self.data_note = QLabel()
        self.data_note.setWordWrap(True)
        data_layout.addWidget(self.data_note)
        self.data_table = QTableWidget()
        self._configure_table(self.data_table)
        data_layout.addWidget(self.data_table, 1)
        self.tabs.addTab(data_page, "Data")

        self.attributes_table = QTableWidget()
        self._configure_table(self.attributes_table)
        self.attributes_table.setColumnCount(2)
        self.attributes_table.setHorizontalHeaderLabels(["Attribute", "Value"])
        self.attributes_table.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeMode.ResizeToContents
        )
        self.attributes_table.horizontalHeader().setSectionResizeMode(
            1, QHeaderView.ResizeMode.Stretch
        )
        self.tabs.addTab(self.attributes_table, "Attributes")

        plot_page = QWidget()
        plot_layout = QVBoxLayout(plot_page)
        plot_controls = QHBoxLayout()
        plot_controls.addWidget(QLabel("Plot type:"))
        self.plot_kind_combo = QComboBox()
        self.plot_kind_combo.addItem("Automatic", "auto")
        self.plot_kind_combo.addItem("Heatmap", "heatmap")
        self.plot_kind_combo.addItem("Contour lines", "contour")
        self.plot_kind_combo.addItem("Filled contours", "contourf")
        self.plot_kind_combo.addItem("3D surface", "surface")
        self.plot_kind_combo.currentIndexChanged.connect(self._refresh_plot)
        plot_controls.addWidget(self.plot_kind_combo)
        plot_controls.addStretch(1)
        plot_layout.addLayout(plot_controls)
        self.plot_canvas = PlotCanvas()
        self.plot_toolbar = NavigationToolbar2QT(self.plot_canvas, self)
        plot_layout.addWidget(self.plot_toolbar)
        plot_layout.addWidget(self.plot_canvas, 1)
        self.tabs.addTab(plot_page, "Plot")

        self.jorek_viewer = JOREKViewer()
        self.jorek_tab_index = self.tabs.addTab(self.jorek_viewer, "JOREK")
        self.tabs.setTabEnabled(self.jorek_tab_index, False)

        self._set_dataset_tabs_enabled(False)
        self.show_empty()

    @staticmethod
    def _configure_table(table: QTableWidget) -> None:
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectItems)
        table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        table.setAlternatingRowColors(True)
        table.setSortingEnabled(False)
        table.verticalHeader().setVisible(False)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)

    def _set_dataset_tabs_enabled(self, enabled: bool) -> None:
        self.tabs.setTabEnabled(1, enabled)
        self.tabs.setTabEnabled(3, enabled)

    def _cancel_active_task(self) -> None:
        if self._active_task is not None:
            self._tasks.cancel(self._active_task)
            self._active_task = None

    def set_jorek_file(self, filename: str | Path | None) -> None:
        """Enable the JOREK-specific field viewer for a recognized restart file."""

        enabled = filename is not None
        self.tabs.setTabEnabled(self.jorek_tab_index, enabled)
        self.jorek_viewer.set_file(filename)

    def _clear_slice_controls(self) -> None:
        self._slice_controls = []
        self._fixed_controls = {}
        self._x_axis_combo = None
        self._y_axis_combo = None
        while self.slice_controls_layout.count():
            item = self.slice_controls_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self.slice_controls_widget.hide()

    def _populate_attributes(self, attributes: dict[str, Any]) -> None:
        self.attributes_table.setRowCount(len(attributes))
        for row, (name, value) in enumerate(attributes.items()):
            self.attributes_table.setItem(row, 0, QTableWidgetItem(str(name)))
            self.attributes_table.setItem(row, 1, QTableWidgetItem(_format_value(value)))

    def _populate_data_table(self, values: np.ndarray) -> None:
        array = np.asarray(values)
        self.data_table.clear()

        if array.ndim == 0:
            self.data_table.setRowCount(1)
            self.data_table.setColumnCount(1)
            self.data_table.setHorizontalHeaderLabels(["Value"])
            self.data_table.setItem(0, 0, QTableWidgetItem(_format_cell(array.item())))
            return

        if array.ndim == 1:
            row_count = min(array.shape[0], 100)
            self.data_table.setRowCount(row_count)
            self.data_table.setColumnCount(2)
            self.data_table.setHorizontalHeaderLabels(["Sample", "Value"])
            for row in range(row_count):
                self.data_table.setItem(row, 0, QTableWidgetItem(str(row)))
                self.data_table.setItem(row, 1, QTableWidgetItem(_format_cell(array[row])))
            return

        row_count = min(array.shape[0], 100)
        column_count = min(array.shape[1], 30)
        self.data_table.setRowCount(row_count)
        self.data_table.setColumnCount(column_count + 1)
        headers = ["Sample row"] + [f"Col {column}" for column in range(column_count)]
        self.data_table.setHorizontalHeaderLabels(headers)

        for row in range(row_count):
            self.data_table.setItem(row, 0, QTableWidgetItem(str(row)))
            for column in range(column_count):
                self.data_table.setItem(
                    row,
                    column + 1,
                    QTableWidgetItem(_format_cell(array[row, column])),
                )

    def show_empty(self) -> None:
        self._cancel_active_task()
        self._reader = None
        self._dataset_path = None
        self._last_values = None
        self._last_slice = None
        self._metadata = None
        self._data_service.clear()
        self._plot_title = ""
        self._clear_slice_controls()
        self.set_jorek_file(None)
        self.heading.setText("H5Scope")
        self.overview.setPlainText(
            "Open an HDF5 file to browse its groups and datasets.\n\n"
            "Use File → Open, drag a file onto this window, or pass a file path "
            "when launching H5Scope."
        )
        self.data_table.setRowCount(0)
        self.data_table.setColumnCount(0)
        self.attributes_table.setRowCount(0)
        self.data_note.clear()
        self.plot_canvas.show_message("Open an HDF5 file to begin.")
        self._set_dataset_tabs_enabled(False)
        self.tabs.setCurrentIndex(0)

    def show_group(self, reader: HDF5Reader, object_path: str) -> None:
        self._cancel_active_task()
        self._last_values = None
        self._last_slice = None
        self._metadata = None
        self._plot_title = ""
        children = reader.list_children(object_path)
        attributes = reader.get_attributes(object_path)
        self._reader = reader
        self._dataset_path = None
        self._clear_slice_controls()
        self.heading.setText(object_path if object_path != "/" else "File root")
        self.overview.setPlainText(
            "\n".join(
                [
                    "Object type: Group",
                    f"Path: {object_path}",
                    f"Immediate children: {len(children):,}",
                    f"Attributes: {len(attributes):,}",
                ]
            )
        )
        self._populate_attributes(attributes)
        self.data_table.setRowCount(0)
        self.data_table.setColumnCount(0)
        self.data_note.setText("Select a dataset in the file tree to preview its values.")
        self.plot_canvas.show_message("Select a dataset to visualize its contents.")
        self._set_dataset_tabs_enabled(False)
        self.tabs.setCurrentIndex(0)

    def show_dataset(self, reader: HDF5Reader, dataset_path: str) -> None:
        self._cancel_active_task()
        self._reader = reader
        self._dataset_path = dataset_path
        self._last_values = None
        self._last_slice = None
        self._metadata = None
        self._plot_title = dataset_path
        self.heading.setText(dataset_path)
        self.overview.setPlainText("Loading dataset metadata and preview…")
        self.attributes_table.setRowCount(0)
        self.data_table.setRowCount(0)
        self.data_table.setColumnCount(0)
        self.data_note.setText("Reading dataset in the background…")
        self.plot_canvas.show_message("Reading dataset preview…")
        self._set_dataset_tabs_enabled(True)
        self.tabs.setCurrentIndex(1)

        def load_dataset():
            metadata = reader.get_dataset_metadata(dataset_path)
            ndim = len(metadata.shape)
            indices = tuple(0 for _ in metadata.shape[:-2]) if ndim > 2 else ()
            fixed_indices = dict(enumerate(indices))
            x_axis = ndim - 1 if ndim else None
            y_axis = ndim - 2 if ndim >= 2 else None
            values = self._data_service.read_dataset_slice(
                reader.path,
                dataset_path,
                x_axis=x_axis,
                y_axis=y_axis,
                fixed_indices=fixed_indices,
                max_points_per_axis=512,
            )
            return metadata, values, indices

        handle = self._tasks.submit(load_dataset)
        self._active_task = handle
        handle.signals.finished.connect(self._initial_dataset_loaded)
        handle.signals.failed.connect(self._async_failed)

    @staticmethod
    def _format_metadata(metadata: DatasetMetadata) -> str:
        shape = " × ".join(str(length) for length in metadata.shape) or "Scalar"
        chunks = str(metadata.chunks) if metadata.chunks is not None else "Contiguous"
        maxshape = str(metadata.maxshape) if metadata.maxshape is not None else "Not available"
        compression = metadata.compression or "None"
        minimum = _format_value(metadata.minimum) if metadata.minimum is not None else "—"
        maximum = _format_value(metadata.maximum) if metadata.maximum is not None else "—"
        mean = _format_value(metadata.mean) if metadata.mean is not None else "—"

        lines = [
            "Object type: Dataset",
            f"Path: {metadata.path}",
            f"Shape: {shape}",
            f"Data type: {metadata.dtype}",
            f"Elements: {metadata.size:,}",
            f"Logical size: {_format_bytes(metadata.logical_size)}",
            f"Stored size: {_format_bytes(metadata.storage_size)}",
            f"Layout: {chunks}",
            f"Compression: {compression}",
            f"Compression options: {metadata.compression_opts}",
            f"Shuffle filter: {metadata.shuffle}",
            f"Fletcher32 checksum: {metadata.fletcher32}",
            f"Maximum shape: {maxshape}",
            "",
            "Summary statistics:",
            f"  Minimum: {minimum}",
            f"  Maximum: {maximum}",
            f"  Mean: {mean}",
            f"  {metadata.statistics_note}",
            f"Attributes: {len(metadata.attributes):,}",
        ]
        return "\n".join(lines)

    def _configure_slice_controls(self, metadata: DatasetMetadata) -> None:
        self._metadata = metadata
        ndim = len(metadata.shape)
        if ndim == 0:
            self._clear_slice_controls()
            return
        self._build_slice_controls(
            metadata,
            x_axis=ndim - 1,
            y_axis=ndim - 2 if ndim >= 2 else None,
            fixed_indices={},
        )

    def _build_slice_controls(
        self,
        metadata: DatasetMetadata,
        *,
        x_axis: int,
        y_axis: int | None,
        fixed_indices: dict[int, int],
    ) -> None:
        self._clear_slice_controls()
        ndim = len(metadata.shape)

        self.slice_controls_layout.addWidget(QLabel("X axis:"))
        self._x_axis_combo = QComboBox()
        for axis, length in enumerate(metadata.shape):
            self._x_axis_combo.addItem(f"{axis} ({length})", axis)
        self._x_axis_combo.setCurrentIndex(x_axis)
        self._x_axis_combo.currentIndexChanged.connect(self._axis_selection_changed)
        self.slice_controls_layout.addWidget(self._x_axis_combo)

        if ndim >= 2:
            self.slice_controls_layout.addWidget(QLabel("Y axis:"))
            self._y_axis_combo = QComboBox()
            for axis, length in enumerate(metadata.shape):
                self._y_axis_combo.addItem(f"{axis} ({length})", axis)
            self._y_axis_combo.setCurrentIndex(int(y_axis))
            self._y_axis_combo.currentIndexChanged.connect(self._axis_selection_changed)
            self.slice_controls_layout.addWidget(self._y_axis_combo)

        selected_axes = {x_axis}
        if y_axis is not None:
            selected_axes.add(y_axis)

        for axis, length in enumerate(metadata.shape):
            if axis in selected_axes:
                continue
            label = QLabel(f"Index {axis}:")
            spin = QSpinBox()
            spin.setRange(0, max(0, length - 1))
            spin.setValue(min(max(0, fixed_indices.get(axis, 0)), max(0, length - 1)))
            spin.setEnabled(length > 0)
            spin.setToolTip(f"Select an index along axis {axis} (length {length}).")
            spin.valueChanged.connect(lambda _value: self._refresh_preview())
            self.slice_controls_layout.addWidget(label)
            self.slice_controls_layout.addWidget(spin)
            self._slice_controls.append(spin)
            self._fixed_controls[axis] = spin

        self.slice_controls_layout.addStretch(1)
        self.slice_controls_widget.setVisible(True)

    def _axis_selection_changed(self, *_args) -> None:
        if self._metadata is None or self._x_axis_combo is None:
            return
        ndim = len(self._metadata.shape)
        x_axis = int(self._x_axis_combo.currentData())
        y_axis = (
            int(self._y_axis_combo.currentData())
            if self._y_axis_combo is not None
            else None
        )
        if y_axis == x_axis:
            y_axis = (y_axis + 1) % ndim
        fixed_indices = {
            axis: control.value() for axis, control in self._fixed_controls.items()
        }
        self._build_slice_controls(
            self._metadata,
            x_axis=x_axis,
            y_axis=y_axis,
            fixed_indices=fixed_indices,
        )
        self._refresh_preview()

    def _initial_dataset_loaded(self, task_id: int, result: object) -> None:
        if self._active_task is None or task_id != self._active_task.task_id:
            return
        self._active_task = None
        metadata, values, indices = result
        if not isinstance(metadata, DatasetMetadata) or not isinstance(values, DatasetSlice):
            self._async_failed(task_id, "Unexpected dataset metadata or slice result.")
            return
        self._metadata = metadata
        self._populate_attributes(metadata.attributes)
        self.overview.setPlainText(self._format_metadata(metadata))
        self._configure_slice_controls(metadata)
        self._display_preview(values, indices)
        self.dataset_loaded.emit()

    def _refresh_preview(self) -> None:
        if self._reader is None or self._dataset_path is None:
            return

        self._cancel_active_task()
        reader = self._reader
        metadata = self._metadata
        dataset_path = self._dataset_path
        if metadata is None:
            return
        x_axis = (
            int(self._x_axis_combo.currentData())
            if self._x_axis_combo is not None
            else None
        )
        y_axis = (
            int(self._y_axis_combo.currentData())
            if self._y_axis_combo is not None
            else None
        )
        fixed_indices = {
            axis: control.value() for axis, control in self._fixed_controls.items()
        }
        indices = tuple(fixed_indices[axis] for axis in sorted(fixed_indices))
        self.data_note.setText("Reading selected slice in the background…")
        handle = self._tasks.submit(
            lambda: (
                self._data_service.read_dataset_slice(
                    reader.path,
                    dataset_path,
                    x_axis=x_axis,
                    y_axis=y_axis,
                    fixed_indices=fixed_indices,
                    max_points_per_axis=512,
                ),
                indices,
            )
        )
        self._active_task = handle
        handle.signals.finished.connect(self._preview_loaded)
        handle.signals.failed.connect(self._async_failed)

    def _preview_loaded(self, task_id: int, result: object) -> None:
        if self._active_task is None or task_id != self._active_task.task_id:
            return
        self._active_task = None
        values, indices = result
        self._display_preview(values, indices)

    def _display_preview(self, slice_data: DatasetSlice, indices: tuple[int, ...]) -> None:
        self._last_values = np.asarray(slice_data.values)
        self._populate_data_table(self._last_values)
        if slice_data.x_axis is None:
            axes_text = "scalar dataset"
        elif slice_data.y_axis is None:
            axes_text = f"X axis {slice_data.x_axis}"
        else:
            axes_text = f"X axis {slice_data.x_axis}, Y axis {slice_data.y_axis}"
        self._last_slice = slice_data
        self.data_note.setText(
            f"Preview uses {axes_text}; at most 512 points are sampled per displayed axis. "
            "The table shows at most 100 rows and 30 columns."
        )
        suffix = ""
        if indices:
            suffix = " — slice " + ", ".join(str(index) for index in indices)
        self._plot_title = (self._dataset_path or "Dataset") + suffix
        self._refresh_plot()

    def _refresh_plot(self, *_args) -> None:
        if self._last_values is None:
            return
        slice_data = self._last_slice
        self.plot_canvas.plot_array(
            self._last_values,
            title=self._plot_title,
            plot_kind=str(self.plot_kind_combo.currentData()),
            x_values=slice_data.x_indices if slice_data is not None else None,
            y_values=slice_data.y_indices if slice_data is not None else None,
            x_label=(
                f"Axis {slice_data.x_axis} index"
                if slice_data is not None and slice_data.x_axis is not None
                else "Sample index"
            ),
            y_label=(
                f"Axis {slice_data.y_axis} index"
                if slice_data is not None and slice_data.y_axis is not None
                else "Value"
            ),
        )

    def _async_failed(self, task_id: int, message: str) -> None:
        if self._active_task is None or task_id != self._active_task.task_id:
            return
        self._active_task = None
        self.data_note.setText(f"Unable to read this dataset: {message}")
        self.plot_canvas.show_message("The selected dataset could not be read.\n\n" + message)
