import cf_xarray  # noqa: F401
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from pangeo_fish.cf import bounds_to_bins, bounds_to_bins_


def test_bounds_to_bins_variable():
    bounds = xr.Variable(("time", "bounds"), np.array([[0.0, 1.0], [1.0, 2.0]]))

    bins = bounds_to_bins_(bounds)

    assert bins.dims == ("time",)
    assert list(bins.values) == [pd.Interval(0.0, 1.0), pd.Interval(1.0, 2.0)]


def test_bounds_to_bins_variable_rejects_two_other_dims():
    # ``pd.IntervalIndex.from_arrays`` only accepts one-dimensional input, so a
    # bounds variable with two non-bounds dimensions is not supported.
    bounds = xr.Variable(("time", "depth", "station", "bounds"), np.zeros((2, 3, 4, 2)))

    with pytest.raises(ValueError, match="Index data must be 1-dimensional"):
        bounds_to_bins_(bounds)


def test_bounds_to_bins_variable_custom_dim():
    bounds = xr.Variable(("time", "bnds"), np.array([[0.0, 1.0]]))

    bins = bounds_to_bins_(bounds, bounds_dim="bnds")

    assert bins.dims == ("time",)
    assert list(bins.values) == [pd.Interval(0.0, 1.0)]


def test_bounds_to_bins_variable_touching_bounds():
    bounds = xr.Variable(("time", "bounds"), np.array([[0.0, 1.0], [1.0, 2.0]]))

    bins = bounds_to_bins_(bounds)

    assert list(bins.values) == [pd.Interval(0.0, 1.0), pd.Interval(1.0, 2.0)]


def test_bounds_to_bins_variable_rejects_reversed_bounds():
    bounds = xr.Variable(("time", "bounds"), np.array([[1.0, 0.0]]))

    with pytest.raises(ValueError, match="left side of interval must be <= right side"):
        bounds_to_bins_(bounds)


def test_bounds_to_bins_dataset():
    ds = xr.Dataset(
        {
            "depth_bounds": (("depth", "bounds"), [[0.0, 10.0], [10.0, 20.0]]),
            "temperature": ("depth", [12.0, 8.0]),
        }
    )

    result = bounds_to_bins(ds)

    assert "depth_bins" in result.coords
    assert list(result["depth_bins"].values) == [
        pd.Interval(0.0, 10.0),
        pd.Interval(10.0, 20.0),
    ]
    assert "temperature" in result
    assert "depth_bounds" in result


def test_bounds_to_bins_dataset_custom_dim():
    ds = xr.Dataset({"depth_bounds": (("depth", "bnds"), [[0.0, 10.0]])})

    result = bounds_to_bins(ds, bounds_dim="bnds")

    assert list(result["depth_bins"].values) == [pd.Interval(0.0, 10.0)]


def test_bounds_to_bins_dataset_ignores_variables_without_bounds():
    ds = xr.Dataset(
        {
            "depth_bounds": (("depth", "bounds"), [[0.0, 10.0]]),
            "temperature": ("time", [12.0, 8.0]),
        }
    )

    result = bounds_to_bins(ds)

    assert set(result.coords) == {"depth_bins"}
    assert "time_bins" not in result.coords


def test_bounds_to_bins_dataset_without_bounds_variables():
    ds = xr.Dataset({"temperature": ("time", [12.0, 8.0])})

    result = bounds_to_bins(ds)

    assert not result.coords


def test_bounds_to_bins_dataset_does_not_modify_input():
    ds = xr.Dataset({"depth_bounds": (("depth", "bounds"), [[0.0, 10.0]])})

    bounds_to_bins(ds)

    assert "depth_bins" not in ds.coords
