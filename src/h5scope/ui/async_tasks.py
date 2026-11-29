"""Small cancellable background-task pool for Qt UI work."""

from __future__ import annotations

import itertools
import threading
from dataclasses import dataclass
from collections.abc import Callable

from PySide6.QtCore import QObject, QRunnable, QThreadPool, QTimer, Signal


class WorkerSignals(QObject):
    """Signals emitted by a background task."""

    finished = Signal(int, object)
    failed = Signal(int, str)
    done = Signal(int)


@dataclass(slots=True)
class TaskHandle:
    """Handle used to cancel a task and receive its completion signals."""

    task_id: int
    cancellation: threading.Event
    signals: WorkerSignals


class _FunctionWorker(QRunnable):
    def __init__(
        self,
        task_id: int,
        function: Callable[[], object],
        cancellation: threading.Event,
        signals: WorkerSignals,
    ) -> None:
        super().__init__()
        self.task_id = task_id
        self.function = function
        self.cancellation = cancellation
        self.signals = signals
        self.setAutoDelete(True)

    def run(self) -> None:
        try:
            if self.cancellation.is_set():
                return
            result = self.function()
            if not self.cancellation.is_set():
                self.signals.finished.emit(self.task_id, result)
        except Exception as error:  # noqa: BLE001 - report worker errors to the UI
            if not self.cancellation.is_set():
                message = f"{type(error).__name__}: {error}"
                self.signals.failed.emit(self.task_id, message)
        finally:
            self.signals.done.emit(self.task_id)


class AsyncTaskPool(QObject):
    """A bounded Qt thread pool with cooperative cancellation.

    Cancelling a queued task prevents it from starting. Cancelling a running
    HDF5 operation discards its eventual result; HDF5 itself does not provide a
    general safe mechanism for interrupting an in-progress dataset read.
    """

    def __init__(self, parent: QObject | None = None, *, max_workers: int = 2) -> None:
        super().__init__(parent)
        if max_workers < 1:
            raise ValueError("max_workers must be positive")
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(max_workers)
        self._ids = itertools.count(1)
        self._workers: dict[int, _FunctionWorker] = {}

    @property
    def active_count(self) -> int:
        return len(self._workers)

    def submit(self, function: Callable[[], object]) -> TaskHandle:
        task_id = next(self._ids)
        cancellation = threading.Event()
        signals = WorkerSignals()
        worker = _FunctionWorker(task_id, function, cancellation, signals)
        signals.done.connect(self._on_done)
        self._workers[task_id] = worker
        QTimer.singleShot(0, lambda: self._pool.start(worker))
        return TaskHandle(task_id, cancellation, signals)

    def cancel(self, handle: TaskHandle | None) -> None:
        if handle is not None:
            handle.cancellation.set()

    def cancel_all(self) -> None:
        for worker in tuple(self._workers.values()):
            worker.cancellation.set()

    def _on_done(self, task_id: int) -> None:
        self._workers.pop(task_id, None)
