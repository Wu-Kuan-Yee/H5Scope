"""Tests for JOREK restart detection and poloidal field reconstruction."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest

from h5scope.hdf5.jorek import JOREKReader


@pytest.fixture
def jorek_file(tmp_path: Path) -> Path:
    filename = tmp_path / "jorek_restart.h5"
    with h5py.File(filename, "w") as h5file:
        scalars = {
            "rst_hdf5_version": 2,
            "jorek_model": 600,
            "n_dim": 2,
            "n_order": 3,
            "n_tor": 1,
            "n_coord_tor": 1,
            "n_period": 1,
            "n_var": 5,
            "n_degrees": 4,
            "n_vertex_max": 4,
            "n_nodes": 4,
            "n_elements": 1,
            "t_now": 0.125,
        }
        for name, value in scalars.items():
            h5file.create_dataset(name, data=value)

        x = np.zeros((2, 4, 4), dtype=np.float64)
        x[0, 0, :] = [1.0, 2.0, 2.0, 1.0]
        x[1, 0, :] = [-1.0, -1.0, 1.0, 1.0]
        h5file.create_dataset("x", data=x)
        h5file.create_dataset("values", data=np.zeros((5, 4, 1, 4)))
        h5file.create_dataset("vertex", data=np.asarray([[1], [2], [3], [4]]))
        h5file.create_dataset("size", data=np.ones((4, 4, 1)))
        h5file["values"][0, 0, 0, :] = [10.0, 20.0, 30.0, 40.0]
    return filename


def test_detects_jorek_restart_and_reads_metadata(jorek_file: Path) -> None:
    reader = JOREKReader(jorek_file)

    assert reader.is_jorek_file(jorek_file)
    metadata = reader.get_metadata()

    assert metadata.restart_version == 2
    assert metadata.model == 600
    assert metadata.n_nodes == 4
    assert metadata.n_elements == 1
    assert metadata.time == pytest.approx(0.125)
    assert metadata.variables[0].name == "Psi"
    assert metadata.variables[4].name == "rho"


def test_reconstructs_cubic_poloidal_field(jorek_file: Path) -> None:
    mesh = JOREKReader(jorek_file).read_field_mesh(1, subdivisions=3)

    assert mesh.r.shape == (9,)
    assert mesh.z.shape == (9,)
    assert mesh.values.shape == (9,)
    assert mesh.triangles.shape == (8, 3)
    assert mesh.variable.name == "Psi"
    np.testing.assert_allclose(mesh.r[[0, 2, 6, 8]], [1.0, 1.0, 2.0, 2.0])
    np.testing.assert_allclose(mesh.z[[0, 2, 6, 8]], [-1.0, 1.0, -1.0, 1.0])
    np.testing.assert_allclose(mesh.values[[0, 2, 6, 8]], [10.0, 40.0, 20.0, 30.0])



def test_rejects_meshes_that_exceed_the_sample_point_budget(jorek_file: Path) -> None:
    with pytest.raises(ValueError, match="exceeding the configured limit"):
        JOREKReader(jorek_file).read_field_mesh(1, subdivisions=3, max_points=8)


def test_fourier_reconstruction_uses_cosine_and_sine_modes(tmp_path: Path) -> None:
    filename = tmp_path / "jorek_3d.h5"
    with h5py.File(filename, "w") as h5file:
        scalars = {
            "rst_hdf5_version": 2,
            "jorek_model": 600,
            "n_dim": 2,
            "n_order": 3,
            "n_tor": 3,
            "n_coord_tor": 1,
            "n_period": 2,
            "n_var": 1,
            "n_degrees": 4,
            "n_vertex_max": 4,
            "n_nodes": 4,
            "n_elements": 1,
            "t_now": 0.0,
        }
        for name, value in scalars.items():
            h5file.create_dataset(name, data=value)
        x = np.zeros((2, 4, 1, 4))
        x[0, 0, 0, :] = [1, 2, 2, 1]
        x[1, 0, 0, :] = [-1, -1, 1, 1]
        h5file.create_dataset("x", data=x)
        values = np.zeros((1, 4, 3, 4))
        values[0, 0, 0, :] = 1.0
        values[0, 0, 1, :] = 2.0
        values[0, 0, 2, :] = 3.0
        h5file.create_dataset("values", data=values)
        h5file.create_dataset("vertex", data=np.asarray([[1], [2], [3], [4]]))
        h5file.create_dataset("size", data=np.ones((4, 4, 1)))

    reader = JOREKReader(filename)
    phi_zero = reader.read_field_mesh(1, phi=0.0, subdivisions=2)
    phi_quarter = reader.read_field_mesh(1, phi=np.pi / 4, subdivisions=2)

    np.testing.assert_allclose(phi_zero.values, 3.0)
    expected = 1.0 + 2.0 * np.cos(np.pi / 2) + 3.0 * np.sin(np.pi / 2)
    np.testing.assert_allclose(phi_quarter.values, expected)


def test_rejects_unsupported_element_orders(jorek_file: Path) -> None:
    with h5py.File(jorek_file, "a") as h5file:
        h5file["n_order"][()] = 5
    with pytest.raises(NotImplementedError, match="cubic quadrilateral"):
        JOREKReader(jorek_file).read_field_mesh(1)


def test_non_jorek_hdf5_is_not_misidentified(tmp_path: Path) -> None:
    filename = tmp_path / "ordinary.h5"
    with h5py.File(filename, "w") as h5file:
        h5file.create_dataset("values", data=np.arange(5))

    assert not JOREKReader.is_jorek_file(filename)
