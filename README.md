# H5Scope

H5Scope is a cross-platform graphical explorer for browsing, inspecting, and visualizing HDF5 files and multidimensional scientific datasets.

The project is under active development. The initial release focuses on reliable inspection of general-purpose HDF5 files, with scientific-computing workflows such as JOREK output analysis as an important use case.

## Features

- Browse HDF5 groups and datasets in a hierarchical file tree.
- Inspect dataset shape, data type, storage details, and attributes.
- Preview scalar, one-dimensional, two-dimensional, and higher-dimensional datasets.
- Select indices along leading dimensions to inspect slices of multidimensional arrays.
- Visualize numeric one-dimensional data as curves and two-dimensional data as heatmaps.
- Open a file from the graphical interface, by drag and drop, or from the command line.
- Read data on demand rather than keeping an entire HDF5 file in memory.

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
