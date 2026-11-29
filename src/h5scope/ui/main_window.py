"""Main application window."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QMimeData, Qt
from PySide6.QtGui import QAction, QDragEnterEvent, QDropEvent, QKeySequence
from PySide6.QtWidgets import (
    QFileDialog,
    QMainWindow,
    QMessageBox,
    QSplitter,
)

from h5scope.hdf5 import HDF5Reader, JOREKReader

from .dataset_viewer import DatasetViewer
from .file_tree import HDF5TreeWidget


class MainWindow(QMainWindow):
    """Main H5Scope window with a file tree and an object inspector."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._current_file: Path | None = None
        self.setWindowTitle("H5Scope")
        self.setMinimumSize(900, 600)
        self.resize(1200, 800)
        self.setAcceptDrops(True)

        self.file_tree = HDF5TreeWidget()
        self.file_tree.setMinimumWidth(200)
        self.file_tree.object_selected.connect(self._show_selected_object)

        self.object_viewer = DatasetViewer()
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self.file_tree)
        splitter.addWidget(self.object_viewer)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([280, 920])
        self.setCentralWidget(splitter)

        self._create_actions()
        self.statusBar().showMessage("Ready")

    def _create_actions(self) -> None:
        file_menu = self.menuBar().addMenu("&File")

        open_action = QAction("&Open…", self)
        open_action.setShortcut(QKeySequence.StandardKey.Open)
        open_action.setStatusTip("Open an HDF5 file")
        open_action.triggered.connect(self.open_file_dialog)
        file_menu.addAction(open_action)

        close_action = QAction("&Close file", self)
        close_action.setShortcut(QKeySequence("Ctrl+W"))
        close_action.setStatusTip("Close the current HDF5 file")
        close_action.triggered.connect(self.close_file)
        file_menu.addAction(close_action)

        file_menu.addSeparator()
        exit_action = QAction("E&xit", self)
        exit_action.setShortcut(QKeySequence.StandardKey.Quit)
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)

        help_menu = self.menuBar().addMenu("&Help")
        about_action = QAction("&About H5Scope", self)
        about_action.triggered.connect(self.show_about)
        help_menu.addAction(about_action)

    def open_file_dialog(self) -> None:
        filename, _selected_filter = QFileDialog.getOpenFileName(
            self,
            "Open HDF5 file",
            "",
            "HDF5 files (*.h5 *.hdf5 *.hdf);;All files (*)",
        )
        if filename:
            self.open_file(filename)

    def open_file(self, filename: str | Path) -> None:
        path = Path(filename).expanduser()
        if not path.is_file():
            QMessageBox.warning(self, "Unable to open file", f"File not found:\n{path.name}")
            return

        reader = HDF5Reader(path)
        try:
            reader.validate()
        except (OSError, RuntimeError, ValueError) as error:
            QMessageBox.critical(
                self,
                "Unable to open HDF5 file",
                f"The selected file could not be opened as a readable HDF5 file.\n\n{error}",
            )
            return

        # Set the active path before changing the tree: selecting its root
        # emits object_selected synchronously and must use the newly opened file.
        self._current_file = path
        try:
            self.file_tree.set_file(path)
        except (OSError, RuntimeError, ValueError) as error:
            self._current_file = None
            QMessageBox.critical(
                self,
                "Unable to inspect HDF5 file",
                f"The selected file was opened but its structure could not be read.\n\n{error}",
            )
            self.file_tree.clear_file()
            self.object_viewer.show_empty()
            return

        self.object_viewer.set_jorek_file(
            path if JOREKReader.is_jorek_file(path) else None
        )
        self.setWindowTitle(f"H5Scope — {path.name}")
        self.statusBar().showMessage(f"Opened {path.name}")

    def close_file(self) -> None:
        self.file_tree.clear_file()
        self.object_viewer.show_empty()
        self._current_file = None
        self.setWindowTitle("H5Scope")
        self.statusBar().showMessage("Ready")

    def _show_selected_object(self, object_path: str, object_kind: str) -> None:
        if self._current_file is None:
            return

        reader = HDF5Reader(self._current_file)
        try:
            if object_kind == "dataset":
                self.object_viewer.show_dataset(reader, object_path)
            else:
                self.object_viewer.show_group(reader, object_path)
        except (OSError, KeyError, RuntimeError, TypeError, ValueError) as error:
            QMessageBox.warning(
                self,
                "Unable to inspect object",
                f"Could not inspect {object_path}:\n\n{error}",
            )

    def show_about(self) -> None:
        QMessageBox.about(
            self,
            "About H5Scope",
            "H5Scope\n"
            "A graphical explorer for HDF5 files and multidimensional scientific datasets.",
        )

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if self._has_local_files(event.mimeData()):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:
        urls = event.mimeData().urls()
        for url in urls:
            if url.isLocalFile():
                self.open_file(url.toLocalFile())
                event.acceptProposedAction()
                return
        event.ignore()

    @staticmethod
    def _has_local_files(mime_data: QMimeData) -> bool:
        return any(url.isLocalFile() for url in mime_data.urls())
