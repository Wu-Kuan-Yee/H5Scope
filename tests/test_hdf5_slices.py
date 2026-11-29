"""Tests for arbitrary-axis HDF5 slicing."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest

from h5scope.hdf5 import HDF5Reader


@pytest.fixture
def array_file(tmp_path: Path) -> Path:
    filename = tmp_path / "axes.h5"
    with h5py.File(filename, "w") as h5file:
        h5file.create_dataset("cube", data=np.arange(24).reshape(2, 3, 4))
        h5file.create_dataset("scalar", data=np.asarray(2.5))
    return filename


def test_select_arbitrary_axes_and_transpose_to_y_x(array_file: Path) -> None:
    source = np.arange(24).reshape(2, 3, 4)
    result = HDF5Reader(array_file).read_dataset_slice(
        "/cube",
        x_axis=0,
        y_axis=2,
        fixed_indices={1: 1},
    )

    np.testing.assert_array_equal(result.values, source[:, 1, :].T)
    np.testing.assert_array_equal(result.x_indices, [0, 1])
    np.testing.assert_array_equal(result.y_indices, [0, 1, 2, 3])
    assert result.values.shape == (4, 2)
    assert result.x_axis == 0
    assert result.y_axis == 2
    assert result.fixed_indices == ((1, 1),)


def test_sampling_is_bounded_and_indices_remain_original(array_file: Path) -> None:
    source = np.arange(24).reshape(2, 3, 4)
    result = HDF5Reader(array_file).read_dataset_slice(
        "/cube",
        x_axis=2,
        y_axis=1,
        fixed_indices={0: 1},
        max_points_per_axis=2,
    )

    expected = source[1, ::2, ::2]
    np.testing.assert_array_equal(result.values, expected)
    np.testing.assert_array_equal(result.x_indices, [0, 2])
    np.testing.assert_array_equal(result.y_indices, [0, 2])


def test_scalar_slice(array_file: Path) -> None:
    result = HDF5Reader(array_file).read_dataset_slice(
        "/scalar",
        x_axis=None,
        y_axis=None,
    )

    assert result.values.ndim == 0
    assert result.values.item() == 2.5
    assert result.x_indices.size == 0
    assert result.y_indices is None


def test_invalid_axes_and_indices_are_rejected(array_file: Path) -> None:
    reader = HDF5Reader(array_file)

    with pytest.raises(ValueError, match="different"):
        reader.read_dataset_slice("/cube", x_axis=1, y_axis=1)

    with pytest.raises(IndexError, match="out of range"):
        reader.read_dataset_slice("/cube", x_axis=3)

    with pytest.raises(ValueError, match="selected for display"):
        reader.read_dataset_slice("/cube", x_axis=0, fixed_indices={0: 1})

    with pytest.raises(IndexError, match="out of range"):
        reader.read_dataset_slice("/cube", x_axis=2, fixed_indices={0: 4})


def test_original_preview_api_is_preserved(array_file: Path) -> None:
    preview = HDF5Reader(array_file).read_dataset_preview(
        "/cube",
        leading_indices=(1,),
        max_points_per_axis=2,
    )

    np.testing.assert_array_equal(preview, np.arange(24).reshape(2, 3, 4)[1, ::2, ::2])
