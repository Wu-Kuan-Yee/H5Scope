"""Read-only helpers for inspecting HDF5 files."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import h5py
import numpy as np


ObjectKind = Literal["group", "dataset"]


@dataclass(frozen=True, slots=True)
class HDF5ObjectInfo:
    """A lightweight description of an HDF5 group or dataset."""

    path: str
    name: str
    kind: ObjectKind
    shape: tuple[int, ...] | None = None
    dtype: str | None = None


@dataclass(frozen=True, slots=True)
class DatasetMetadata:
    """Metadata and optional summary statistics for a dataset."""

    path: str
    shape: tuple[int, ...]
    dtype: str
    size: int
    logical_size: int
    storage_size: int
    chunks: tuple[int, ...] | None
    compression: str | None
    compression_opts: Any
    shuffle: bool
    fletcher32: bool
    maxshape: tuple[int | None, ...] | None
    attributes: dict[str, Any]
    minimum: int | float | None
    maximum: int | float | None
    mean: int | float | None
    statistics_note: str


def normalize_object_path(path: str) -> str:
    """Return an absolute HDF5 object path using POSIX separators."""

    if not path or path == "/":
        return "/"
    return "/" + path.strip("/")


def _normalise_attribute(value: Any) -> Any:
    """Convert NumPy scalar attributes to ordinary Python scalar values."""

    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, bytes):
        try:
            return value.decode("utf-8")
        except UnicodeDecodeError:
            return value
    return value


def _python_number(value: Any) -> int | float:
    result = np.asarray(value).item()
    if isinstance(result, (int, float)):
        return result
    return float(result)


def _sampling_step(length: int, maximum: int) -> int:
    if maximum < 1:
        raise ValueError("max_points_per_axis must be a positive integer")
    return max(1, math.ceil(length / maximum))


class HDF5Reader:
    """A small, read-only HDF5 reader that opens files only for each operation.

    Avoiding persistent file handles makes it easier for callers to close or
    replace files outside the application and keeps the reader straightforward
    to use from multiple UI components.
    """

    def __init__(self, filename: str | Path) -> None:
        self.path = Path(filename).expanduser()

    def validate(self) -> None:
        """Open the file once to verify that it is a readable HDF5 file."""

        with h5py.File(self.path, "r"):
            pass

    def list_children(self, object_path: str = "/") -> list[HDF5ObjectInfo]:
        """List the immediate children of a group, with groups listed first."""

        normalized_path = normalize_object_path(object_path)
        with h5py.File(self.path, "r") as h5file:
            obj = h5file[normalized_path]
            if not isinstance(obj, h5py.Group):
                raise TypeError(f"{normalized_path} is not an HDF5 group")

            children: list[HDF5ObjectInfo] = []
            for name in obj:
                child = obj[name]
                child_path = (
                    f"/{name}" if normalized_path == "/" else f"{normalized_path}/{name}"
                )
                if isinstance(child, h5py.Group):
                    children.append(
                        HDF5ObjectInfo(
                            path=child_path,
                            name=name,
                            kind="group",
                        )
                    )
                elif isinstance(child, h5py.Dataset):
                    children.append(
                        HDF5ObjectInfo(
                            path=child_path,
                            name=name,
                            kind="dataset",
                            shape=tuple(child.shape),
                            dtype=str(child.dtype),
                        )
                    )

            return sorted(
                children,
                key=lambda item: (item.kind != "group", item.name.casefold()),
            )

    def get_attributes(self, object_path: str = "/") -> dict[str, Any]:
        """Return an object's attributes without modifying the file."""

        normalized_path = normalize_object_path(object_path)
        with h5py.File(self.path, "r") as h5file:
            obj = h5file[normalized_path]
            return {
                str(name): _normalise_attribute(value)
                for name, value in obj.attrs.items()
            }

    def get_dataset_metadata(
        self,
        dataset_path: str,
        *,
        statistics_limit: int = 1_000_000,
    ) -> DatasetMetadata:
        """Read dataset metadata and calculate statistics for reasonably small arrays."""

        normalized_path = normalize_object_path(dataset_path)
        if statistics_limit < 0:
            raise ValueError("statistics_limit must not be negative")

        with h5py.File(self.path, "r") as h5file:
            dataset = h5file[normalized_path]
            if not isinstance(dataset, h5py.Dataset):
                raise TypeError(f"{normalized_path} is not an HDF5 dataset")

            minimum: int | float | None = None
            maximum: int | float | None = None
            mean: int | float | None = None
            statistics_note = "Not available for non-numeric data."

            if dataset.size == 0:
                statistics_note = "The dataset is empty."
            elif dataset.dtype.kind not in "biufc":
                statistics_note = "Not available for non-numeric data."
            elif dataset.size > statistics_limit:
                statistics_note = (
                    f"Skipped because the dataset exceeds the statistics limit "
                    f"of {statistics_limit:,} elements."
                )
            else:
                values = np.asarray(dataset[()])
                if np.iscomplexobj(values):
                    values = np.abs(values)
                values = values.reshape(-1)
                if values.dtype.kind in "fc":
                    values = values[np.isfinite(values)]

                if values.size == 0:
                    statistics_note = "No finite numeric values are available."
                else:
                    minimum = _python_number(np.min(values))
                    maximum = _python_number(np.max(values))
                    mean = _python_number(np.mean(values))
                    statistics_note = "Calculated from all dataset elements."

            return DatasetMetadata(
                path=normalized_path,
                shape=tuple(dataset.shape),
                dtype=str(dataset.dtype),
                size=int(dataset.size),
                logical_size=int(dataset.nbytes),
                storage_size=int(dataset.id.get_storage_size()),
                chunks=tuple(dataset.chunks) if dataset.chunks is not None else None,
                compression=dataset.compression,
                compression_opts=dataset.compression_opts,
                shuffle=bool(dataset.shuffle),
                fletcher32=bool(dataset.fletcher32),
                maxshape=tuple(dataset.maxshape) if dataset.maxshape is not None else None,
                attributes={
                    str(name): _normalise_attribute(value)
                    for name, value in dataset.attrs.items()
                },
                minimum=minimum,
                maximum=maximum,
                mean=mean,
                statistics_note=statistics_note,
            )

    def read_dataset_preview(
        self,
        dataset_path: str,
        *,
        leading_indices: tuple[int, ...] = (),
        max_points_per_axis: int = 512,
    ) -> np.ndarray:
        """Read a bounded preview of a dataset.

        Scalars are returned as zero-dimensional arrays. One-dimensional
        datasets are sampled along their only axis. For datasets with two or
        more dimensions, the last two axes are returned as a 2-D slice and
        each preceding axis is selected by leading_indices.
        """

        normalized_path = normalize_object_path(dataset_path)
        if max_points_per_axis < 1:
            raise ValueError("max_points_per_axis must be a positive integer")

        with h5py.File(self.path, "r") as h5file:
            dataset = h5file[normalized_path]
            if not isinstance(dataset, h5py.Dataset):
                raise TypeError(f"{normalized_path} is not an HDF5 dataset")

            shape = tuple(dataset.shape)
            ndim = len(shape)

            if ndim == 0:
                if leading_indices:
                    raise ValueError("Scalar datasets do not accept slice indices")
                return np.asarray(dataset[()])

            if ndim == 1:
                if leading_indices:
                    raise ValueError("One-dimensional datasets do not accept leading indices")
                step = _sampling_step(shape[0], max_points_per_axis)
                return np.asarray(dataset[slice(0, shape[0], step)])

            expected_indices = ndim - 2
            if len(leading_indices) != expected_indices:
                raise ValueError(
                    f"Expected {expected_indices} leading indices, "
                    f"received {len(leading_indices)}"
                )

            selection: list[int | slice] = []
            for axis, (index, length) in enumerate(zip(leading_indices, shape[:-2])):
                if length == 0:
                    raise ValueError(f"Axis {axis} is empty and cannot be indexed")
                if index < 0 or index >= length:
                    raise IndexError(
                        f"Index {index} is out of range for axis {axis} of length {length}"
                    )
                selection.append(int(index))

            row_step = _sampling_step(shape[-2], max_points_per_axis)
            column_step = _sampling_step(shape[-1], max_points_per_axis)
            selection.extend(
                [
                    slice(0, shape[-2], row_step),
                    slice(0, shape[-1], column_step),
                ]
            )
            return np.asarray(dataset[tuple(selection)])
