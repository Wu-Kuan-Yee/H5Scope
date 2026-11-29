"""Read and reconstruct axisymmetric cubic JOREK HDF5 restart fields.

The restart schema is based on JOREK's communication/mod_export_restart.f90.
HDF5's Fortran interface reverses the dimension order seen by h5py, so arrays
are interpreted in their h5py/C-visible order.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np


@dataclass(frozen=True, slots=True)
class JOREKVariable:
    """A variable stored in the JOREK nodal solution array."""

    index: int
    name: str
    description: str


@dataclass(frozen=True, slots=True)
class JOREKMetadata:
    """Restart metadata required to interpret a JOREK solution."""

    restart_version: int
    model: int
    n_dim: int
    n_order: int
    n_tor: int
    n_coord_tor: int
    n_period: int
    n_nodes: int
    n_elements: int
    n_var: int
    n_degrees: int
    n_vertex_max: int
    time: float | None
    variable_layout: str | None
    variables: tuple[JOREKVariable, ...]


@dataclass(frozen=True, slots=True)
class JOREKFieldMesh:
    """A triangulated poloidal mesh with one interpolated physical field."""

    r: np.ndarray
    z: np.ndarray
    values: np.ndarray
    triangles: np.ndarray
    variable: JOREKVariable
    phi: float
    subdivisions: int


_REQUIRED_DATASETS = {"x", "values", "vertex", "size"}
_REQUIRED_SCALARS = {
    "rst_hdf5_version",
    "jorek_model",
    "n_nodes",
    "n_elements",
    "n_dim",
    "n_order",
    "n_tor",
    "n_coord_tor",
    "n_period",
    "n_var",
    "n_degrees",
    "n_vertex_max",
}


def _read_scalar(h5file: h5py.File, name: str, default: int | float | None = None):
    if name not in h5file:
        return default
    value = np.asarray(h5file[name][()])
    if value.size != 1:
        raise ValueError(f"JOREK metadata item {name!r} is not scalar")
    return value.reshape(()).item()


_MODEL600_LAYOUTS: dict[str, dict[int, tuple[str, str]]] = {
    "model600-tite0-vpar1-rho1-neutrals0-impurities1": {
        1: ("Psi", "Poloidal magnetic flux"),
        2: ("u", "Velocity stream function"),
        3: ("zj", "Toroidal plasma current"),
        4: ("w", "Vorticity"),
        5: ("rho", "Particle density"),
        6: ("T", "Temperature"),
        7: ("Vpar", "Parallel velocity"),
        8: ("rhoimp", "Impurity density"),
    }
}


def _variables_for_model(
    model: int,
    n_var: int,
    variable_layout: str | None = None,
) -> tuple[JOREKVariable, ...]:
    """Name variables only when the model layout is known.

    JOREK's restart exporter does not persist the model's compile-time
    feature switches. Model 600 therefore needs an explicit layout
    profile before extension-variable indices can be named unambiguously.
    """

    known: dict[int, tuple[str, str]] = {}
    if model == 600:
        known.update(
            {
                1: ("Psi", "Poloidal magnetic flux"),
                2: ("u", "Velocity stream function"),
                3: ("zj", "Toroidal plasma current"),
                4: ("w", "Vorticity"),
            }
        )

    if variable_layout is not None:
        if variable_layout not in _MODEL600_LAYOUTS:
            raise ValueError(f"Unsupported JOREK variable layout: {variable_layout!r}")
        if model != 600:
            raise ValueError("The selected variable layout is only valid for JOREK model 600.")
        layout = _MODEL600_LAYOUTS[variable_layout]
        if n_var != len(layout):
            raise ValueError(
                f"Variable layout {variable_layout!r} requires {len(layout)} variables; "
                f"the restart contains {n_var}."
            )
        known.update(layout)

    return tuple(
        JOREKVariable(index, *known.get(index, (f"Variable {index}", "Unmapped JOREK variable")))
        for index in range(1, n_var + 1)
    )

def _cubic_hermite_1d(coordinate: np.ndarray) -> np.ndarray:
    """Return value and derivative basis functions at both interval ends."""

    x = np.asarray(coordinate, dtype=np.float64)
    left_value = (1.0 - x) ** 2 * (1.0 + 2.0 * x)
    left_derivative = 3.0 * (1.0 - x) ** 2 * x
    right_value = x**2 * (3.0 - 2.0 * x)
    right_derivative = 3.0 * (1.0 - x) * x**2
    return np.stack(
        (
            np.stack((left_value, left_derivative), axis=-1),
            np.stack((right_value, right_derivative), axis=-1),
        ),
        axis=-2,
    )


def _cubic_basis(s: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Evaluate JOREK's cubic 2-D Hermite basis, shape (point, vertex, degree)."""

    hs = _cubic_hermite_1d(s)
    ht = _cubic_hermite_1d(t)
    sides = ((0, 0), (1, 0), (1, 1), (0, 1))
    basis = np.empty((s.size, 4, 4), dtype=np.float64)
    for vertex, (s_side, t_side) in enumerate(sides):
        basis[:, vertex, 0] = hs[:, s_side, 0] * ht[:, t_side, 0]
        basis[:, vertex, 1] = hs[:, s_side, 1] * ht[:, t_side, 0]
        basis[:, vertex, 2] = hs[:, s_side, 0] * ht[:, t_side, 1]
        basis[:, vertex, 3] = hs[:, s_side, 1] * ht[:, t_side, 1]
    return basis


class JOREKReader:
    """Read JOREK HDF5 restart files without modifying them.

    Field reconstruction currently supports axisymmetric geometry
    (n_coord_tor=1), 2-D cubic elements (n_order=3, n_degrees=4), and
    quadrilateral elements. Other JOREK variants remain browsable through
    the generic HDF5 reader and are rejected explicitly for reconstruction.
    """

    def __init__(self, filename: str | Path, *, variable_layout: str | None = None) -> None:
        self.path = Path(filename).expanduser()
        self.variable_layout = variable_layout

    @classmethod
    def is_jorek_file(cls, filename: str | Path) -> bool:
        """Return whether a file contains the core JOREK restart signature."""

        try:
            with h5py.File(Path(filename).expanduser(), "r") as h5file:
                return _REQUIRED_SCALARS.issubset(h5file.keys()) and _REQUIRED_DATASETS.issubset(
                    h5file.keys()
                )
        except (OSError, ValueError):
            return False

    def get_metadata(self) -> JOREKMetadata:
        """Read scalar restart metadata and create a conservative variable map."""

        with h5py.File(self.path, "r") as h5file:
            missing = (_REQUIRED_SCALARS | _REQUIRED_DATASETS) - set(h5file.keys())
            if missing:
                raise ValueError(
                    "This file does not contain the required JOREK restart items: "
                    + ", ".join(sorted(missing))
                )

            values = {name: int(_read_scalar(h5file, name)) for name in _REQUIRED_SCALARS}
            time_value = _read_scalar(h5file, "t_now")

        if values["n_nodes"] < 1 or values["n_elements"] < 1:
            raise ValueError("JOREK restart contains no nodes or elements")
        if values["n_var"] < 1 or values["n_degrees"] < 1:
            raise ValueError("JOREK restart contains invalid variable or degree counts")

        return JOREKMetadata(
            restart_version=values["rst_hdf5_version"],
            model=values["jorek_model"],
            n_dim=values["n_dim"],
            n_order=values["n_order"],
            n_tor=values["n_tor"],
            n_coord_tor=values["n_coord_tor"],
            n_period=values["n_period"],
            n_nodes=values["n_nodes"],
            n_elements=values["n_elements"],
            n_var=values["n_var"],
            n_degrees=values["n_degrees"],
            n_vertex_max=values["n_vertex_max"],
            time=float(time_value) if time_value is not None else None,
            variable_layout=self.variable_layout,
            variables=_variables_for_model(
                values["jorek_model"],
                values["n_var"],
                self.variable_layout,
            ),
        )

    def read_field_mesh(
        self,
        variable_index: int,
        *,
        phi: float = 0.0,
        subdivisions: int = 8,
        max_points: int = 1_000_000,
    ) -> JOREKFieldMesh:
        """Interpolate a JOREK variable over all elements at toroidal angle phi.

        variable_index uses JOREK's one-based variable numbering. Phi is in
        radians. Each element is sampled on a regular local grid and split
        into triangles for scientific plotting.
        """

        if subdivisions < 2 or subdivisions > 64:
            raise ValueError("subdivisions must be between 2 and 64")
        if max_points < 1:
            raise ValueError("max_points must be a positive integer")
        if not np.isfinite(phi):
            raise ValueError("phi must be finite")

        metadata = self.get_metadata()
        if variable_index < 1 or variable_index > metadata.n_var:
            raise IndexError(f"Variable index {variable_index} is outside 1..{metadata.n_var}")
        if (
            metadata.n_dim != 2
            or metadata.n_order != 3
            or metadata.n_degrees != 4
            or metadata.n_vertex_max != 4
            or metadata.n_coord_tor != 1
        ):
            raise NotImplementedError(
                "Poloidal reconstruction currently requires a 2-D, axisymmetric "
                "JOREK restart with cubic quadrilateral elements "
                "(n_dim=2, n_order=3, n_degrees=4, n_vertex_max=4, n_coord_tor=1)."
            )

        with h5py.File(self.path, "r") as h5file:
            x_dataset = h5file["x"]
            if x_dataset.ndim == 4:
                if x_dataset.shape[:3] != (2, 4, 1):
                    raise ValueError(
                        f"Unexpected JOREK x dataset shape {x_dataset.shape}; "
                        "expected (2, 4, 1, n_nodes)."
                    )
                coordinates = np.asarray(x_dataset[:, :, 0, :], dtype=np.float64)
            elif x_dataset.ndim == 3:
                if x_dataset.shape[:2] != (2, 4):
                    raise ValueError(
                        f"Unexpected JOREK x dataset shape {x_dataset.shape}; "
                        "expected (2, 4, n_nodes)."
                    )
                coordinates = np.asarray(x_dataset[()], dtype=np.float64)
            else:
                raise ValueError(f"Unexpected JOREK x dataset rank: {x_dataset.ndim}")

            vertex = np.asarray(h5file["vertex"][()], dtype=np.int64)
            element_size = np.asarray(h5file["size"][()], dtype=np.float64)
            value_dataset = h5file["values"]

            expected_vertex_shape = (4, metadata.n_elements)
            expected_size_shape = (4, 4, metadata.n_elements)
            expected_values_shape = (
                metadata.n_var,
                metadata.n_degrees,
                metadata.n_tor,
                metadata.n_nodes,
            )
            if vertex.shape != expected_vertex_shape:
                raise ValueError(
                    f"Unexpected JOREK vertex shape {vertex.shape}; "
                    f"expected {expected_vertex_shape}."
                )
            if element_size.shape != expected_size_shape:
                raise ValueError(
                    f"Unexpected JOREK size shape {element_size.shape}; "
                    f"expected {expected_size_shape}."
                )
            if value_dataset.shape != expected_values_shape:
                raise ValueError(
                    f"Unexpected JOREK values shape {value_dataset.shape}; "
                    f"expected {expected_values_shape}."
                )

            coefficients = np.asarray(
                value_dataset[variable_index - 1, :, 0, :],
                dtype=np.float64,
            )
            for mode in range(1, (metadata.n_tor - 1) // 2 + 1):
                cosine_index = 2 * mode - 1
                sine_index = 2 * mode
                phase = mode * metadata.n_period * phi
                coefficients += np.asarray(
                    value_dataset[variable_index - 1, :, cosine_index, :],
                    dtype=np.float64,
                ) * np.cos(phase)
                if sine_index < metadata.n_tor:
                    coefficients += np.asarray(
                        value_dataset[variable_index - 1, :, sine_index, :],
                        dtype=np.float64,
                    ) * np.sin(phase)

        total_points = metadata.n_elements * subdivisions * subdivisions
        if total_points > max_points:
            raise ValueError(
                f"Requested mesh requires {total_points:,} sample points, exceeding "
                f"the configured limit of {max_points:,}. Reduce points per element."
            )

        grid = np.linspace(0.0, 1.0, subdivisions, dtype=np.float64)
        s_grid, t_grid = np.meshgrid(grid, grid, indexing="ij")
        basis = _cubic_basis(s_grid.ravel(), t_grid.ravel())
        points_per_element = subdivisions * subdivisions
        triangles_per_element = 2 * (subdivisions - 1) ** 2

        all_r = np.empty(metadata.n_elements * points_per_element, dtype=np.float64)
        all_z = np.empty_like(all_r)
        all_values = np.empty_like(all_r)
        all_triangles = np.empty(
            (metadata.n_elements * triangles_per_element, 3),
            dtype=np.int64,
        )

        local_triangles = []
        for i in range(subdivisions - 1):
            for j in range(subdivisions - 1):
                lower_left = i * subdivisions + j
                lower_right = lower_left + subdivisions
                upper_right = lower_right + 1
                upper_left = lower_left + 1
                local_triangles.append((lower_left, lower_right, upper_right))
                local_triangles.append((lower_left, upper_right, upper_left))
        local_triangles_array = np.asarray(local_triangles, dtype=np.int64)

        for element in range(metadata.n_elements):
            node_ids = vertex[:, element] - 1
            if np.any(node_ids < 0) or np.any(node_ids >= metadata.n_nodes):
                raise ValueError(
                    f"Element {element + 1} contains a node index outside the JOREK node list."
                )

            size = element_size[:, :, element].T
            r_coefficients = coordinates[0][:, node_ids].T
            z_coefficients = coordinates[1][:, node_ids].T
            field_coefficients = coefficients[:, node_ids].T

            start = element * points_per_element
            stop = start + points_per_element
            all_r[start:stop] = np.einsum(
                "vk,vk,pvk->p", r_coefficients, size, basis, optimize=True
            )
            all_z[start:stop] = np.einsum(
                "vk,vk,pvk->p", z_coefficients, size, basis, optimize=True
            )
            all_values[start:stop] = np.einsum(
                "vk,vk,pvk->p", field_coefficients, size, basis, optimize=True
            )

            triangle_start = element * triangles_per_element
            triangle_stop = triangle_start + triangles_per_element
            all_triangles[triangle_start:triangle_stop] = local_triangles_array + start

        # JOREK meshes may collapse an edge onto the magnetic axis. Such
        # edges create zero-area triangles; remove them before Matplotlib's
        # triangulation routines see the mesh.
        triangle_points = all_triangles
        point_a = triangle_points[:, 0]
        point_b = triangle_points[:, 1]
        point_c = triangle_points[:, 2]
        twice_area = (
            (all_r[point_b] - all_r[point_a]) * (all_z[point_c] - all_z[point_a])
            - (all_z[point_b] - all_z[point_a]) * (all_r[point_c] - all_r[point_a])
        )
        mesh_scale = max(float(np.ptp(all_r)), float(np.ptp(all_z)), np.finfo(float).tiny)
        area_tolerance = 64.0 * np.finfo(float).eps * mesh_scale**2
        all_triangles = all_triangles[np.abs(twice_area) > area_tolerance]

        return JOREKFieldMesh(
            r=all_r,
            z=all_z,
            values=all_values,
            triangles=all_triangles,
            variable=metadata.variables[variable_index - 1],
            phi=float(phi),
            subdivisions=subdivisions,
        )
