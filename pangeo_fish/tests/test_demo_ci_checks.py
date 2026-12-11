"""Check the saved-states check of the demo CI runner on tiny synthetic stores."""

import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def runner():
    """Load ci/run_demo_notebook.py, with stubs for the notebook-only packages."""
    stubs = {}
    for name in ["nbformat", "papermill", "papermill.iorw"]:
        try:
            importlib.import_module(name)
        except ImportError:
            stubs[name] = types.ModuleType(name)
    if "papermill.iorw" in stubs:
        stubs["papermill.iorw"].LocalHandler = object
        stubs["papermill.iorw"].papermill_io = object()
    sys.modules.update(stubs)
    sys.path.insert(0, str(ROOT / "ci"))
    try:
        spec = importlib.util.spec_from_file_location(
            "run_demo_notebook_under_test", ROOT / "ci" / "run_demo_notebook.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(ROOT / "ci"))
        for name in stubs:
            sys.modules.pop(name, None)
    return module


def write_store(work, initial_land, later_land=0.0):
    """Three time steps on four cells; cells 2 and 3 are land."""
    mask = np.array([True, True, False, False])
    states = np.zeros((3, 4))
    states[:, 0] = 0.5
    states[:, 1] = 0.5
    # the land mass is taken from the sea cell 1 so that each step still sums to 1
    states[0, 1] -= initial_land
    states[0, 2] = initial_land
    states[1:, 1] -= later_land
    states[1:, 2] = later_land
    ds = xr.Dataset(
        {
            "states": (("time", "cells"), states),
            "pdf_combined": (("time", "cells"), np.ones((3, 4))),
            "mask": ("cells", mask),
        },
        coords={"time": np.arange(3)},
        attrs={"dggs": {"name": "healpix"}, "parameters": {"sigma": 1.0}},
    )
    ds.to_zarr(work / "run.zarr", zarr_format=3, consolidated=True)


def test_small_initial_land_tail_passes(runner, tmp_path):
    write_store(tmp_path, initial_land=5.1e-5)
    (result,) = runner.check_saved_states(tmp_path)
    assert result["timesteps"] == 3
    assert result["initial_land_mass"] == pytest.approx(5.1e-5)


def test_no_land_mass_passes(runner, tmp_path):
    write_store(tmp_path, initial_land=0.0)
    (result,) = runner.check_saved_states(tmp_path)
    assert result["initial_land_mass"] == 0.0


def test_land_mass_after_the_first_step_fails(runner, tmp_path):
    write_store(tmp_path, initial_land=0.0, later_land=1e-9)
    with pytest.raises(AssertionError, match="after the first time step"):
        runner.check_saved_states(tmp_path)


def test_large_initial_land_mass_fails(runner, tmp_path):
    write_store(tmp_path, initial_land=0.2)
    with pytest.raises(AssertionError, match="first time step"):
        runner.check_saved_states(tmp_path)
