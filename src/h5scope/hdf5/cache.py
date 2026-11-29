"""Thread-safe, byte-bounded caches for HDF5 previews."""

from __future__ import annotations

import threading
from collections import OrderedDict
from pathlib import Path
from collections.abc import Hashable
from typing import Generic, TypeVar

from .reader import DatasetMetadata, DatasetSlice, HDF5Reader


K = TypeVar("K", bound=Hashable)
V = TypeVar("V")


class ByteLRUCache(Generic[K, V]):
    """A small LRU cache with an explicit byte budget."""

    def __init__(self, max_bytes: int = 128 * 1024 * 1024) -> None:
        if max_bytes < 0:
            raise ValueError("max_bytes must not be negative")
        self.max_bytes = int(max_bytes)
        self._entries: OrderedDict[K, tuple[V, int]] = OrderedDict()
        self._bytes_used = 0
        self._lock = threading.RLock()

    @property
    def bytes_used(self) -> int:
        with self._lock:
            return self._bytes_used

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def get(self, key: K) -> V | None:
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            self._entries.move_to_end(key)
            return entry[0]

    def put(self, key: K, value: V, size_bytes: int) -> None:
        size_bytes = max(0, int(size_bytes))
        if self.max_bytes == 0 or size_bytes > self.max_bytes:
            return

        with self._lock:
            previous = self._entries.pop(key, None)
            if previous is not None:
                self._bytes_used -= previous[1]

            self._entries[key] = (value, size_bytes)
            self._bytes_used += size_bytes

            while self._bytes_used > self.max_bytes and self._entries:
                _old_key, (_old_value, old_size) = self._entries.popitem(last=False)
                self._bytes_used -= old_size

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._bytes_used = 0


class HDF5DataService:
    """Shared HDF5 access service with file-aware caching of bounded slices."""

    def __init__(self, *, cache_bytes: int = 128 * 1024 * 1024) -> None:
        self._slice_cache: ByteLRUCache[tuple[object, ...], DatasetSlice] = ByteLRUCache(
            cache_bytes
        )

    @staticmethod
    def _file_signature(filename: str | Path) -> tuple[str, int, int, int]:
        path = Path(filename).expanduser().resolve()
        stat = path.stat()
        return str(path), int(stat.st_mtime_ns), int(stat.st_ctime_ns), int(stat.st_size)

    def get_dataset_metadata(self, filename: str | Path, dataset_path: str) -> DatasetMetadata:
        """Retrieve metadata without retaining any open HDF5 handles."""

        return HDF5Reader(filename).get_dataset_metadata(dataset_path)

    def read_dataset_slice(
        self,
        filename: str | Path,
        dataset_path: str,
        *,
        x_axis: int | None = -1,
        y_axis: int | None = None,
        fixed_indices: dict[int, int] | None = None,
        max_points_per_axis: int = 1024,
    ) -> DatasetSlice:
        """Read or retrieve a cached dataset slice."""

        fixed_key = tuple(sorted((fixed_indices or {}).items()))
        key = (
            self._file_signature(filename),
            dataset_path,
            x_axis,
            y_axis,
            fixed_key,
            max_points_per_axis,
        )
        cached = self._slice_cache.get(key)
        if cached is not None:
            return cached

        result = HDF5Reader(filename).read_dataset_slice(
            dataset_path,
            x_axis=x_axis,
            y_axis=y_axis,
            fixed_indices=fixed_indices,
            max_points_per_axis=max_points_per_axis,
        )
        result.values.setflags(write=False)
        result.x_indices.setflags(write=False)
        if result.y_indices is not None:
            result.y_indices.setflags(write=False)
        self._slice_cache.put(key, result, result.nbytes)
        return result

    def clear(self) -> None:
        """Release all cached slices."""

        self._slice_cache.clear()
