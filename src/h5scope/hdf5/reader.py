"""Read-only helpers for inspecting HDF5 files."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from collections.abc import Mapping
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


@dataclass(frozen=True, slots=True)
class DatasetSlice:
    """A bounded one- or two-dimensional view of a dataset."""

    values: np.ndarray
    x_axis: int | None
    y_axis: int | None
    x_indices: np.ndarray
    y_indices: np.ndarray | None
    fixed_indices: tuple[tuple[int, int], ...]

    @property
    def nbytes(self) -> int:
        """Approximate memory occupied by the result and its coordinate indices."""

        total = int(self.values.nbytes + self.x_indices.nbytes)
        if self.y_indices is not None:
            total += int(self.y_indices.nbytes)
        return total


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


def _normalise_axis(axis: int, ndim: int) -> int:
    normalized = axis + ndim if axis < 0 else axis
    if normalized < 0 or normalized >= ndim:
        raise IndexError(f"Axis {axis} is out of range for a {ndim}-dimensional dataset")
    return normalized


class HDF5Reader:
    """A read-only reader that opens files only for each operation.

    No h5py file, group, or dataset handles escape an operation. This makes
    readers safe to create inside background tasks and avoids keeping files
    locked while the user browses the interface.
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
                        HDF5ObjectInfo(path=child_path, name=name, kind="group")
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
        """Read metadata and calculate statistics only for bounded numeric arrays."""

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
                    statistics_note = "Calculated from all finite dataset elements."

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

    def read_dataset_slice(
        self,
        dataset_path: str,
        *,
        x_axis: int | None = -1,
        y_axis: int | None = None,
        fixed_indices: Mapping[int, int] | None = None,
        max_points_per_axis: int = 1024,
    ) -> DatasetSlice:
        """Read a bounded 1-D line or 2-D plane using HDF5 hyperslab selection.

        The user may choose any two axes for display. Every other axis is fixed
        at the supplied index (default zero). Returned 2-D values are always
        arranged as (y, x), independent of the original axis order.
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
                if x_axis is not None or y_axis is not None or fixed_indices:
                    raise ValueError("Scalar datasets do not accept axis selections")
                return DatasetSlice(
                    values=np.asarray(dataset[()]),
                    x_axis=None,
                    y_axis=None,
                    x_indices=np.asarray([], dtype=np.int64),
                    y_indices=None,
                    fixed_indices=(),
                )

            if x_axis is None:
                raise ValueError("A non-scalar dataset requires an x axis")
            x_axis = _normalise_axis(x_axis, ndim)
            if y_axis is not None:
                y_axis = _normalise_axis(y_axis, ndim)
                if y_axis == x_axis:
                    raise ValueError("The x and y axes must be different")

            selected_axes = {x_axis}
            if y_axis is not None:
                selected_axes.add(y_axis)

            fixed = {
                _normalise_axis(axis, ndim): int(index)
                for axis, index in (fixed_indices or {}).items()
            }
            for axis in fixed:
                if axis in selected_axes:
                    raise ValueError(f"Axis {axis} is selected for display")

            selection: list[int | slice] = []
            x_step = _sampling_step(shape[x_axis], max_points_per_axis)
            y_step = (
                _sampling_step(shape[y_axis], max_points_per_axis)
                if y_axis is not None
                else None
            )

            for axis, length in enumerate(shape):
                if axis == x_axis:
                    selection.append(slice(0, length, x_step))
                elif axis == y_axis:
                    selection.append(slice(0, length, y_step))
                else:
                    if length == 0:
                        raise ValueError(
                            f"Axis {axis} is empty and cannot be fixed to an index"
                        )
                    index = fixed.get(axis, 0)
                    if index < 0 or index >= length:
                        raise IndexError(
                            f"Index {index} is out of range for axis {axis} of length {length}"
                        )
                    fixed[axis] = index
                    selection.append(index)

            values = np.asarray(dataset[tuple(selection)])
            x_indices = np.arange(0, shape[x_axis], x_step, dtype=np.int64)
            y_indices = (
                np.arange(0, shape[y_axis], y_step, dtype=np.int64)
                if y_axis is not None
                else None
            )

            if y_axis is not None and sorted(selected_axes) == [x_axis, y_axis]:
                values = values.T

            return DatasetSlice(
                values=values,
                x_axis=x_axis,
                y_axis=y_axis,
                x_indices=x_indices,
                y_indices=y_indices,
                fixed_indices=tuple(sorted(fixed.items())),
            )

    def read_dataset_preview(
        self,
        dataset_path: str,
        *,
        leading_indices: tuple[int, ...] = (),
        max_points_per_axis: int = 512,
    ) -> np.ndarray:
        """Read a bounded preview, preserving the original simple preview API."""

        normalized_path = normalize_object_path(dataset_path)
        with h5py.File(self.path, "r") as h5file:
            dataset = h5file[normalized_path]
            if not isinstance(dataset, h5py.Dataset):
                raise TypeError(f"{normalized_path} is not an HDF5 dataset")
            ndim = dataset.ndim

        if ndim == 0:
            return self.read_dataset_slice(
                normalized_path,
                x_axis=None,
                y_axis=None,
                max_points_per_axis=max_points_per_axis,
            ).values
        if ndim == 1:
            if leading_indices:
                raise ValueError("One-dimensional datasets do not accept leading indices")
            return self.read_dataset_slice(
                normalized_path,
                x_axis=0,
                max_points_per_axis=max_points_per_axis,
            ).values

        expected_indices = ndim - 2
        if len(leading_indices) != expected_indices:
            raise ValueError(
                f"Expected {expected_indices} leading indices, received {len(leading_indices)}"
            )
        fixed = {axis: index for axis, index in enumerate(leading_indices)}
        return self.read_dataset_slice(
            normalized_path,
            x_axis=ndim - 1,
            y_axis=ndim - 2,
            fixed_indices=fixed,
            max_points_per_axis=max_points_per_axis,
        ).values
