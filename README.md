# H5Scope

H5Scope is a cross-platform graphical explorer for browsing, inspecting, and visualizing HDF5 files and multidimensional scientific datasets.

The project is under active development. The initial release focuses on reliable inspection of general-purpose HDF5 files, with scientific-computing workflows such as JOREK output analysis as an important use case.

## Features

- Browse HDF5 groups and datasets in a hierarchical file tree.
- Inspect dataset shape, data type, storage details, and attributes.
- Preview scalar, one-dimensional, two-dimensional, and higher-dimensional datasets.
- Select indices along leading dimensions to inspect slices of multidimensional arrays.
- Visualize numeric one-dimensional data as curves and two-dimensional data as heatmaps, contour lines, filled contours, or 3D surfaces.
- Inspect JOREK HDF5 restart metadata and reconstruct axisymmetric poloidal fields on the cubic finite-element mesh.
- Choose the JOREK variable, toroidal angle, and element sampling resolution; render field maps, contours, or 3D surfaces.
- Run dataset metadata and preview reads in cancellable background tasks so large files do not block the interface.
- Cache bounded dataset slices under a configurable byte budget rather than loading entire HDF5 files into memory.
- Open a file from the graphical interface, by drag and drop, or from the command line.

## JOREK support

H5Scope recognizes the root-level restart datasets and scalar metadata written by
JOREK's HDF5 restart exporter. The generic HDF5 browser remains available for
all files, including JOREK files that use unsupported reconstruction layouts.

The first finite-element reconstruction path supports **2-D axisymmetric cubic
quadrilateral elements** with the following metadata:

- `n_dim = 2`
- `n_order = 3` and `n_degrees = 4`
- `n_vertex_max = 4`
- `n_coord_tor = 1`

The reader interprets the Fortran HDF5 dimension ordering used by JOREK, reads
the nodal coordinates, solution coefficients, element connectivity, and
element scaling factors, and evaluates the cubic Hermite basis on each element.
Toroidal Fourier coefficients of the solution are reconstructed at the chosen
toroidal angle. Unsupported element orders or non-axisymmetric coordinate
layouts are reported explicitly rather than silently plotted as if they were
supported.

The JOREK tests currently use synthetic restart files matching the documented
export schema. Validation against a real restart file from a user's JOREK run
is still required before treating the adapter as production-validated.

## Requirements

- Python 3.10 or newer
- Qt 6 desktop components through PySide6 Essentials

H5Scope is designed for Windows, macOS, and Linux. Availability of Qt and scientific Python wheels may vary on other operating systems.

## Installation

Clone the repository and install it in editable mode:

```bash
git clone https://github.com/Wu-Kuan-Yee/H5Scope.git
cd H5Scope

python -m venv .venv
```

Activate the virtual environment:

**Windows (PowerShell):**

```powershell
.venv\Scripts\Activate.ps1
```

**macOS and Linux:**

```bash
source .venv/bin/activate
```

On Debian or Ubuntu, install the Qt runtime libraries if they are not already available:

```bash
sudo apt-get install libegl1 libgl1
```

Install H5Scope:

```bash
python -m pip install --upgrade pip
python -m pip install -e .
```

For development, install the optional tools as well:

```bash
python -m pip install -e ".[dev]"
```

## Usage

Launch the application:

```bash
h5scope
```

Open a file directly:

```bash
h5scope path/to/data.h5
```

The equivalent module invocation is:

```bash
python -m h5scope path/to/data.h5
```

You can also open files from the application's **File → Open** menu or drag an HDF5 file onto the application window.

## Development

Run the test suite:

```bash
python -m pytest
```

Check code style:

```bash
ruff check .
ruff format --check .
```

## Project scope

H5Scope aims to remain independent of any one simulation code or HDF5 schema. Format-specific conveniences may be added as optional features, while the core browser remains useful for arbitrary HDF5 files.

## License

A project license has not yet been selected.
