"""Tests for read-only HDF5 inspection and preview operations."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest

from h5scope.hdf5 import HDF5Reader


@pytest.fixture
def sample_hdf5_file(tmp_path: Path) -> Path:
    filename = tmp_path / "sample.h5"
    with h5py.File(filename, "w") as h5file:
        h5file.attrs["title"] = "Test file"

        mesh = h5file.create_group("mesh")
        mesh.attrs["coordinate_units"] = "m"
        mesh.create_dataset("coordinates", data=np.arange(12).reshape(3, 4))

        field = h5file.create_dataset(
            "field",
            data=np.arange(24, dtype=np.float64).reshape(2, 3, 4),
            chunks=(1, 3, 4),
            compression="gzip",
        )
        field.attrs["units"] = "T"

        h5file.create_dataset("scalar", data=np.asarray(3.5))
        h5file.create_dataset("signal", data=np.arange(10))
        h5file.create_dataset("empty", shape=(0, 3), dtype=np.float64)
        h5file.create_dataset(
            "labels",
            data=np.asarray(["north", "south"], dtype=h5py.string_dtype(encoding="utf-8")),
        )
        h5file.create_dataset("tensor", data=np.arange(120).reshape(2, 3, 4, 5))

    return filename


def test_validate_and_list_children(sample_hdf5_file: Path) -> None:
    reader = HDF5Reader(sample_hdf5_file)

    reader.validate()
    children = reader.list_children()

    assert [child.name for child in children] == [
        "mesh",
        "empty",
        "field",
        "labels",
        "scalar",
        "signal",
        "tensor",
    ]
    assert children[0].kind == "group"
    assert children[0].path == "/mesh"
    assert children[2].kind == "dataset"
    assert children[2].shape == (2, 3, 4)
    assert children[2].dtype == "float64"


def test_list_group_children_and_attributes(sample_hdf5_file: Path) -> None:
    reader = HDF5Reader(sample_hdf5_file)

    children = reader.list_children("mesh")

    assert len(children) == 1
    assert children[0].path == "/mesh/coordinates"
    assert children[0].shape == (3, 4)
    assert reader.get_attributes("/")["title"] == "Test file"
    assert reader.get_attributes("/mesh")["coordinate_units"] == "m"


def test_dataset_metadata_and_statistics(sample_hdf5_file: Path) -> None:
    metadata = HDF5Reader(sample_hdf5_file).get_dataset_metadata("/field")

    assert metadata.path == "/field"
    assert metadata.shape == (2, 3, 4)
    assert metadata.dtype == "float64"
    assert metadata.size == 24
    assert metadata.logical_size == 24 * np.dtype(np.float64).itemsize
    assert metadata.storage_size > 0
    assert metadata.chunks == (1, 3, 4)
    assert metadata.compression == "gzip"
    assert metadata.attributes["units"] == "T"
    assert metadata.minimum == 0.0
    assert metadata.maximum == 23.0
    assert metadata.mean == 11.5
    assert metadata.statistics_note == "Calculated from all dataset elements."


def test_statistics_limit_avoids_reading_large_datasets(sample_hdf5_file: Path) -> None:
    metadata = HDF5Reader(sample_hdf5_file).get_dataset_metadata(
        "/field",
        statistics_limit=1,
    )

    assert metadata.minimum is None
    assert metadata.maximum is None
    assert metadata.mean is None
    assert "exceeds the statistics limit" in metadata.statistics_note


def test_scalar_and_vector_previews(sample_hdf5_file: Path) -> None:
    reader = HDF5Reader(sample_hdf5_file)

    scalar = reader.read_dataset_preview("/scalar")
    signal = reader.read_dataset_preview("/signal", max_points_per_axis=3)

    assert scalar.ndim == 0
    assert scalar.item() == 3.5
    np.testing.assert_array_equal(signal, np.asarray([0, 4, 8]))


def test_matrix_preview_is_sampled_on_each_axis(sample_hdf5_file: Path) -> None:
    reader = HDF5Reader(sample_hdf5_file)

    preview = reader.read_dataset_preview(
        "/mesh/coordinates",
        max_points_per_axis=2,
    )

    expected = np.arange(12).reshape(3, 4)[::2, ::2]
    np.testing.assert_array_equal(preview, expected)


def test_higher_dimensional_preview_selects_leading_axes(sample_hdf5_file: Path) -> None:
    reader = HDF5Reader(sample_hdf5_file)

    preview = reader.read_dataset_preview(
        "/tensor",
        leading_indices=(1, 2),
        max_points_per_axis=2,
    )
    expected = np.arange(120).reshape(2, 3, 4, 5)[1, 2, ::2, ::3]

    np.testing.assert_array_equal(preview, expected)


def test_empty_and_non_numeric_datasets(sample_hdf5_file: Path) -> None:
    reader = HDF5Reader(sample_hdf5_file)

    empty_metadata = reader.get_dataset_metadata("/empty")
    empty_preview = reader.read_dataset_preview("/empty")
    labels_metadata = reader.get_dataset_metadata("/labels")

    assert empty_metadata.size == 0
    assert empty_metadata.statistics_note == "The dataset is empty."
    assert empty_preview.shape == (0, 3)
    assert labels_metadata.minimum is None
    assert "non-numeric" in labels_metadata.statistics_note


def test_invalid_preview_indices_are_rejected(sample_hdf5_file: Path) -> None:
    reader = HDF5Reader(sample_hdf5_file)

    with pytest.raises(ValueError, match="Expected 2 leading indices"):
        reader.read_dataset_preview("/tensor", leading_indices=(1,))

    with pytest.raises(IndexError, match="out of range"):
        reader.read_dataset_preview("/tensor", leading_indices=(2, 0))

    with pytest.raises(ValueError, match="positive integer"):
        reader.read_dataset_preview("/signal", max_points_per_axis=0)


def test_group_cannot_be_read_as_a_dataset(sample_hdf5_file: Path) -> None:
    reader = HDF5Reader(sample_hdf5_file)

    with pytest.raises(TypeError, match="not an HDF5 dataset"):
        reader.get_dataset_metadata("/mesh")

    with pytest.raises(TypeError, match="not an HDF5 group"):
        reader.list_children("/field")


def test_invalid_file_is_rejected(tmp_path: Path) -> None:
    filename = tmp_path / "not-hdf5.txt"
    filename.write_text("This is not an HDF5 file.", encoding="utf-8")

    with pytest.raises(OSError):
        HDF5Reader(filename).validate()
