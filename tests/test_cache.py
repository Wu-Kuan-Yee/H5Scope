"""Tests for byte-bounded HDF5 slice caching."""

from __future__ import annotations

from pathlib import Path
import time

import h5py
import numpy as np

from h5scope.hdf5 import ByteLRUCache, HDF5DataService


def test_lru_cache_evicts_oldest_entries_to_respect_budget() -> None:
    cache: ByteLRUCache[str, bytes] = ByteLRUCache(max_bytes=5)
    cache.put("first", b"12", 2)
    cache.put("second", b"34", 2)

    assert cache.get("first") == b"12"
    cache.put("third", b"567", 3)

    assert cache.get("first") == b"12"
    assert cache.get("second") is None
    assert cache.get("third") == b"567"
    assert cache.bytes_used == 5


def test_hdf5_service_caches_immutable_slices(tmp_path: Path) -> None:
    filename = tmp_path / "cache.h5"
    with h5py.File(filename, "w") as h5file:
        h5file.create_dataset("signal", data=np.arange(100, dtype=np.float64))

    service = HDF5DataService(cache_bytes=4096)
    first = service.read_dataset_slice(filename, "/signal", x_axis=0)
    second = service.read_dataset_slice(filename, "/signal", x_axis=0)

    np.testing.assert_array_equal(first.values, second.values)
    assert not first.values.flags.writeable
    assert service._slice_cache.bytes_used > 0

    service.clear()
    assert service._slice_cache.bytes_used == 0


def test_cache_key_tracks_file_changes(tmp_path: Path) -> None:
    filename = tmp_path / "changing.h5"
    with h5py.File(filename, "w") as h5file:
        h5file.create_dataset("signal", data=np.arange(4))

    service = HDF5DataService(cache_bytes=4096)
    first = service.read_dataset_slice(filename, "/signal", x_axis=0)
    time.sleep(0.02)
    with h5py.File(filename, "a") as h5file:
        h5file["signal"][...] = np.arange(4) + 10

    second = service.read_dataset_slice(filename, "/signal", x_axis=0)
    np.testing.assert_array_equal(first.values, [0, 1, 2, 3])
    np.testing.assert_array_equal(second.values, [10, 11, 12, 13])
