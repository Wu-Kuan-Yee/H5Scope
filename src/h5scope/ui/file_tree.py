"""Lazy-loading tree view for HDF5 groups and datasets."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QApplication, QStyle, QTreeWidget, QTreeWidgetItem

from h5scope.hdf5 import HDF5Reader


_PATH_ROLE = int(Qt.ItemDataRole.UserRole)
_KIND_ROLE = _PATH_ROLE + 1
_LOADED_ROLE = _PATH_ROLE + 2


class HDF5TreeWidget(QTreeWidget):
    """Display an HDF5 hierarchy and load group children on demand."""

    object_selected = Signal(str, str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._reader: HDF5Reader | None = None
        self.setHeaderHidden(True)
        self.setUniformRowHeights(True)
        self.itemExpanded.connect(self._populate_group)
        self.currentItemChanged.connect(self._selection_changed)

    def set_file(self, filename: str | Path) -> None:
        self._reader = HDF5Reader(filename)
        self.clear()

        root = QTreeWidgetItem([Path(filename).name])
        root.setData(0, _PATH_ROLE, "/")
        root.setData(0, _KIND_ROLE, "group")
        root.setData(0, _LOADED_ROLE, False)
        root.setIcon(
            0,
            QApplication.style().standardIcon(QStyle.StandardPixmap.SP_DirIcon),
        )
        self.addTopLevelItem(root)
        self._add_placeholder(root)
        self._populate_group(root)
        root.setExpanded(True)
        self.setCurrentItem(root)

    def clear_file(self) -> None:
        self._reader = None
        self.clear()

    def _add_placeholder(self, item: QTreeWidgetItem) -> None:
        placeholder = QTreeWidgetItem([""])
        placeholder.setData(0, _LOADED_ROLE, True)
        item.addChild(placeholder)

    def _populate_group(self, item: QTreeWidgetItem) -> None:
        if self._reader is None or item.data(0, _LOADED_ROLE):
            return

        item.takeChildren()
        object_path = str(item.data(0, _PATH_ROLE))
        try:
            children = self._reader.list_children(object_path)
        except (OSError, KeyError, TypeError, ValueError) as error:
            item.addChild(QTreeWidgetItem([f"Unable to read group: {error}"]))
            item.setData(0, _LOADED_ROLE, True)
            return

        style = QApplication.style()
        for child in children:
            child_item = QTreeWidgetItem([child.name])
            child_item.setData(0, _PATH_ROLE, child.path)
            child_item.setData(0, _KIND_ROLE, child.kind)
            child_item.setData(0, _LOADED_ROLE, child.kind == "dataset")
            child_item.setToolTip(0, child.path)

            if child.kind == "group":
                child_item.setIcon(
                    0,
                    style.standardIcon(QStyle.StandardPixmap.SP_DirIcon),
                )
                self._add_placeholder(child_item)
            else:
                child_item.setIcon(
                    0,
                    style.standardIcon(QStyle.StandardPixmap.SP_FileIcon),
                )
                child_item.setToolTip(
                    0,
                    f"{child.path}\nShape: {child.shape}\nData type: {child.dtype}",
                )

            item.addChild(child_item)

        item.setData(0, _LOADED_ROLE, True)

    def _selection_changed(
        self,
        current: QTreeWidgetItem | None,
        previous: QTreeWidgetItem | None,
    ) -> None:
        del previous
        if current is None:
            return

        object_path = current.data(0, _PATH_ROLE)
        object_kind = current.data(0, _KIND_ROLE)
        if object_path is not None and object_kind is not None:
            self.object_selected.emit(str(object_path), str(object_kind))
