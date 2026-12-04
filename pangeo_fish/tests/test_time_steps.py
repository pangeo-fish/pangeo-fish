"""The HMM time steps: one definition of the windows (``pangeo_fish.time_steps``)."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from pangeo_fish import leaf_inputs as li
from pangeo_fish import segments
from pangeo_fish.time_steps import (
    TimeStepError,
    hmm_time_steps,
    product_time_label,
    reshape_by_steps,
    step_bins,
)


def _tag(times, pressure=None):
    times = pd.to_datetime(times)
    pressure = np.arange(len(times), dtype=float) if pressure is None else pressure
    return xr.Dataset(
        {"pressure": ("time", pressure), "temperature": ("time", pressure + 10.0)},
        coords={"time": times},
    )


def test_hourly_centre_labels_are_unchanged_except_on_the_edges():
    from pangeo_fish.cf import bounds_to_bins
    from pangeo_fish.tags import reshape_by_bins

    t = pd.date_range("2024-01-01", periods=6, freq="h")
    tag_t = pd.date_range("2024-01-01 00:05", "2024-01-01 05:25", freq="20min")
    tag = _tag(tag_t)  # no sample on a :30 edge
    old = reshape_by_bins(
        tag,
        dim="time",
        bins=(
            xr.Dataset(coords={"time": t})
            .cf.add_bounds(["time"], output_dim="bounds")
            .pipe(bounds_to_bins, bounds_dim="bounds")
            .get("time_bins")
        ),
        other_dim="obs",
    )
    new = reshape_by_steps(tag, hmm_time_steps(t.values, time_label="center"))
    np.testing.assert_array_equal(
        old["pressure"].max("obs").values, new["pressure"].max("obs").values
    )
    np.testing.assert_array_equal(
        old["pressure"].count("obs").values, new["pressure"].count("obs").values
    )
    # the explicit old behaviour is reachable
    legacy = reshape_by_steps(tag, hmm_time_steps(t.values, time_label="legacy"))
    np.testing.assert_array_equal(
        old["pressure"].count("obs").values, legacy["pressure"].count("obs").values
    )


def test_daily_midnight_labels_cover_the_day_and_the_first_day():
    t = pd.date_range("2020-01-01", periods=3, freq="D")
    steps = hmm_time_steps(t.values, time_label="start")
    assert steps.attrs["hmm_time_step"] == "P1DT0H0M0S"
    assert steps.attrs["time_label"] == "start"
    a, b = steps["time_bnds"].values.T
    np.testing.assert_array_equal(a, t.values)
    np.testing.assert_array_equal(b - a, np.full(3, np.timedelta64(1, "D")))
    tag = _tag(
        ["2020-01-01 00:00", "2020-01-01 11:00", "2020-01-01 13:00", "2020-01-02 23:00"]
    )
    got = reshape_by_steps(tag, steps)["pressure"].count("obs").values
    np.testing.assert_array_equal(got, [3, 1, 0])  # the first day has its records
    # the windows of earlier versions: the first day got no step, half a day off
    old = reshape_by_steps(tag, hmm_time_steps(t.values, time_label="legacy"))
    np.testing.assert_array_equal(old["pressure"].count("obs").values, [2, 1, 1])


def test_time_bnds_are_used_when_present():
    t = pd.date_range("2020-01-01 12:00", periods=2, freq="D")
    bnds = np.array(
        [["2020-01-01", "2020-01-02"], ["2020-01-02", "2020-01-04"]],
        dtype="datetime64[ns]",
    )
    ds = xr.Dataset(
        {"time_bnds": (("time", "bounds"), bnds)},
        coords={"time": t.values},
        attrs={"time_label": "end"},
    )
    steps = hmm_time_steps(ds)  # bounds win over any label
    np.testing.assert_array_equal(steps["time_bnds"].values, bnds)
    assert steps.attrs["time_label_source"] == "time_bnds"
    assert steps.attrs["hmm_time_step"] == "irregular"
    with pytest.raises(TimeStepError, match="overlap"):
        hmm_time_steps(t.values, bnds[[1, 0]][:, ::1])


def test_auto_never_guesses():
    t = pd.date_range("2020-01-01", periods=3, freq="D").values
    with pytest.raises(TimeStepError, match="time_label"):
        hmm_time_steps(t)
    ds = xr.Dataset(coords={"time": t}, attrs={"copernicus_model_name": "x_P1D-m"})
    assert hmm_time_steps(ds).attrs["time_label"] == "start"
    ds.attrs["copernicus_model_name"] = "cmems_mod_x_PT6H-i"
    assert hmm_time_steps(ds).attrs["time_label"] == "center"
    assert product_time_label("whatever") is None
    with pytest.raises(TimeStepError, match="time_label must"):
        hmm_time_steps(t, time_label="middle")


def test_boundary_observation_is_in_the_same_step_for_segments_and_likelihood():
    t = pd.date_range("2020-01-01", periods=4, freq="D")
    steps = hmm_time_steps(t.values, time_label="start")
    edge = pd.Timestamp("2020-01-02")
    tag = _tag([edge - pd.Timedelta("1h"), edge, edge + pd.Timedelta("1h")])
    counts = reshape_by_steps(tag, steps)["pressure"].count("obs").values
    assert counts.tolist() == [1, 2, 0, 0]  # the edge is in the step that starts there
    a, b = segments.step_intervals(t.values, step_label="start")
    in_step = (edge >= a) & (edge < b)
    assert np.flatnonzero(in_step).tolist() == [1]
    # the same windows
    np.testing.assert_array_equal(a, steps["time_bnds"].values[:, 0])
    np.testing.assert_array_equal(b, steps["time_bnds"].values[:, 1])
    bins = step_bins(steps).to_index()
    assert bins.closed == "left"


def test_station_diff_follows_the_daily_convention():
    t = pd.date_range("2020-01-01", periods=2, freq="D")
    field = xr.DataArray(
        np.zeros((2, 2)),
        dims=("time", "cells"),
        coords={"time": t.values},
    )
    tag = _tag(["2020-01-01 00:00", "2020-01-01 18:00", "2020-01-02 06:00"])
    d = li.station_temperature_diff(field, tag, time_label="start")
    np.testing.assert_allclose(d.values[:, 0], [10.5, 12.0])
