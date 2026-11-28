"""Application entry point."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from PySide6.QtWidgets import QApplication

from h5scope import __version__
from h5scope.ui.main_window import MainWindow


def _parse_arguments(arguments: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="h5scope",
        description="Browse, inspect, and visualize HDF5 files.",
    )
    parser.add_argument(
        "file",
        nargs="?",
        type=Path,
        help="HDF5 file to open when the application starts",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    return parser.parse_args(arguments)


def main(arguments: Sequence[str] | None = None) -> int:
    """Start the graphical application."""

    parsed = _parse_arguments(sys.argv[1:] if arguments is None else arguments)
    application = QApplication(sys.argv[:1])
    application.setApplicationName("H5Scope")
    application.setApplicationVersion(__version__)

    window = MainWindow()
    window.show()

    if parsed.file is not None:
        window.open_file(parsed.file)

    return application.exec()
