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
    ibi = "cmems_mod_ibi_phy-temp_my_0.027deg_P1D-m"
    ds = xr.Dataset(coords={"time": t}, attrs={"copernicus_model_name": ibi})
    assert hmm_time_steps(ds).attrs["time_label"] == "start"
    ds = xr.Dataset(
        coords={"time": pd.date_range("2020-01-01", periods=4, freq="6h").values},
        attrs={
            "copernicus_model_name": "cmems_mod_glo_phy-thetao_anfc_0.083deg_PT6H-i"
        },
    )
    assert hmm_time_steps(ds).attrs["time_label"] == "center"
    # the suffix alone says the averaging period, not where the label sits
    for name in ("cmems_mod_other_P1D-m", "cmems_mod_ibi_phy_anfc_0.027deg-3D_PT1H-m"):
        assert product_time_label(name) is None
        ds.attrs["copernicus_model_name"] = name
        with pytest.raises(TimeStepError, match="time_label"):
            hmm_time_steps(ds)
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


# --- HMM steps finer than the model -----------------------------------------------


def test_hourly_steps_on_a_daily_model():
    t = pd.date_range("2020-01-01", periods=3, freq="D")
    steps = hmm_time_steps(t.values, time_label="start", hmm_time_step="1h")
    assert steps.sizes["time"] == 72
    assert steps.attrs["hmm_time_step"] == "P0DT1H0M0S"
    assert steps.attrs["model_time_step"] == "P1DT0H0M0S"
    assert steps.attrs["time_label"] == "start"
    a, b = steps["time_bnds"].values.T
    np.testing.assert_array_equal(b - a, np.full(72, np.timedelta64(1, "h")))
    np.testing.assert_array_equal(steps["model_index"].values, np.repeat([0, 1, 2], 24))
    np.testing.assert_array_equal(
        steps["model_time_bnds"].values[30],
        [t[1].to_datetime64(), t[2].to_datetime64()],
    )
    assert steps["time"].values[24] == t[1].to_datetime64()
    # the tag is aggregated per hour
    tag = _tag(["2020-01-01 00:10", "2020-01-01 00:50", "2020-01-01 01:00"])
    got = reshape_by_steps(tag, steps)["pressure"]
    assert got.isel(time=0).count("obs").item() == 2
    assert got.isel(time=1).count("obs").item() == 1
    assert got.isel(time=2).count("obs").item() == 0


def test_hmm_time_step_must_divide_and_not_exceed_the_model_step():
    t = pd.date_range("2020-01-01", periods=3, freq="D").values
    with pytest.raises(TimeStepError, match="divide"):
        hmm_time_steps(t, time_label="start", hmm_time_step="5h")
    with pytest.raises(TimeStepError, match="larger"):
        hmm_time_steps(t, time_label="start", hmm_time_step="2D")
    with pytest.raises(TimeStepError, match="legacy"):
        hmm_time_steps(t, time_label="legacy", hmm_time_step="1h")
    # None is unchanged, and the model step itself gives the model windows
    same = hmm_time_steps(t, time_label="start")
    twin = hmm_time_steps(t, time_label="start", hmm_time_step="1D")
    np.testing.assert_array_equal(same["time_bnds"].values, twin["time_bnds"].values)
    assert "model_index" not in same.coords


def test_station_diff_with_hourly_steps_on_a_daily_field():
    t = pd.date_range("2020-01-01", periods=2, freq="D")
    field = xr.DataArray(
        np.array([[1.0], [3.0]]).repeat(2, axis=1),
        dims=("time", "cells"),
        coords={"time": t.values},
    )
    tag = _tag(["2020-01-01 00:30", "2020-01-01 05:10", "2020-01-02 01:00"])
    d = li.station_temperature_diff(field, tag, time_label="start", hmm_time_step="1h")
    assert d.sizes["time"] == 48
    # tag temperature = pressure + 10: 10, 11, 12
    np.testing.assert_allclose(d.values[0, 0], 10.0 - 1.0)
    np.testing.assert_allclose(d.values[5, 0], 11.0 - 1.0)
    np.testing.assert_allclose(d.values[25, 0], 12.0 - 3.0)
    assert np.isnan(d.values[1, 0])


def test_segments_use_the_hmm_windows():
    t = pd.date_range("2020-01-01", periods=2, freq="D").values
    steps = hmm_time_steps(t, time_label="start", hmm_time_step="6h")
    a, b = segments.step_intervals(steps["time"].values, steps["time_bnds"].values)
    np.testing.assert_array_equal(a, steps["time_bnds"].values[:, 0])
    assert (b - a == np.timedelta64(6, "h")).all()


def test_compute_diff_hourly_steps_on_a_daily_model():
    from pangeo_fish import helpers

    t = pd.date_range("2020-01-01", periods=2, freq="D")
    temp = np.zeros((2, 2, 1, 1))
    temp[0], temp[1] = 10.0, 14.0  # the model value of day 0 and day 1
    model = xr.Dataset(
        {
            "TEMP": (("time", "depth", "lat", "lon"), temp, {"units": "degC"}),
            "H0": (("lat", "lon"), np.full((1, 1), 100.0)),
            "XE": (("time", "lat", "lon"), np.zeros((2, 1, 1))),
        },
        coords={"time": t.values, "depth": [0.0, 5.0], "lat": [48.5], "lon": [-2.0]},
    )
    model["dynamic_depth"] = model["depth"] + model["XE"]
    model["time"].attrs["standard_name"] = "time"
    tag = _tag(
        [
            "2020-01-01 00:10",
            "2020-01-01 00:40",
            "2020-01-01 06:00",
            "2020-01-02 03:00",
        ],
        pressure=np.array([1.0, 1.0, 1.0, 1.0]),
    )
    tag["temperature"] = ("time", np.array([12.0, 14.0, 11.0, 20.0]))
    diff, _ = helpers.compute_diff(
        reference_model=model,
        tag_log=tag,
        relative_depth_threshold=0,
        chunk_time=24,
        time_label="start",
        hmm_time_step="1h",
        min_water_depth=None,
    )
    diff = diff.compute()
    # cut to the tag period: hour 0 of day 1 to hour 3 of day 2, no empty tail
    assert diff.sizes["time"] == 28
    assert diff.attrs["hmm_time_step"] == "P0DT1H0M0S"
    assert "model_time_bnds" in diff.coords and "time_bnds" in diff.coords
    d = diff["diff"].isel(lat=0, lon=0).values
    # level nearest 1 dbar is the surface level (0 m); hour 0: mean(12, 14) - 10
    np.testing.assert_allclose(d[0], 3.0)
    np.testing.assert_allclose(d[6], 11.0 - 10.0)
    np.testing.assert_allclose(d[24 + 3], 20.0 - 14.0)
    assert np.isnan(d[1])
    assert np.isnan(d[24])
    assert np.isfinite(d[-1])
    # None: the model windows, as before
    plain, _ = helpers.compute_diff(
        reference_model=model,
        tag_log=tag,
        relative_depth_threshold=0,
        time_label="start",
        min_water_depth=None,
    )
    assert plain.sizes["time"] == 2 and "model_time_bnds" not in plain.coords


def test_midnight_and_noon_labels_of_the_same_days_give_the_same_windows():
    days = pd.date_range("2020-01-01", periods=3, freq="D")
    midnight = hmm_time_steps(days.values, time_label="start")
    noon = hmm_time_steps((days + pd.Timedelta("12h")).values, time_label="center")
    np.testing.assert_array_equal(
        midnight["time_bnds"].values, noon["time_bnds"].values
    )
    # a noon-labelled axis read as "start" would be half a day off: it is never inferred
    wrong = hmm_time_steps((days + pd.Timedelta("12h")).values, time_label="start")
    assert wrong["time_bnds"].values[0, 0] == np.datetime64("2020-01-01T12:00", "ns")
    ds = xr.Dataset(coords={"time": (days + pd.Timedelta("12h")).values})
    with pytest.raises(TimeStepError):
        hmm_time_steps(ds)


def test_station_diff_and_depth_use_explicit_irregular_windows():
    from pangeo_fish.diagnostics import diagnose_depth_vs_bathymetry
    from pangeo_fish.time_steps import steps_from_dataset

    t = pd.date_range("2020-01-01 12:00", periods=3, freq="D")
    bnds = np.array(
        [
            ["2020-01-01 00:00", "2020-01-02 00:00"],
            ["2020-01-02 00:00", "2020-01-02 06:00"],  # shortened
            ["2020-01-03 00:00", "2020-01-04 00:00"],  # after a gap
        ],
        dtype="datetime64[ns]",
    )
    tag = _tag(
        [
            "2020-01-01 01:00",  # step 0
            "2020-01-02 03:00",  # step 1
            "2020-01-02 09:00",  # in the gap: no step
            "2020-01-03 23:00",  # step 2
        ],
        pressure=np.array([5.0, 20.0, 99.0, 7.0]),
    )
    field = xr.DataArray(
        np.zeros((3, 2)), dims=("time", "cells"), coords={"time": t.values}
    )
    d = li.station_temperature_diff(field, tag, time_bnds=bnds)
    np.testing.assert_allclose(d.values[:, 0], [10.0 + 5.0, 10.0 + 20.0, 10.0 + 7.0])
    steps = hmm_time_steps(t.values, bnds)
    d2 = li.station_temperature_diff(field, tag, steps=steps_from_dataset(steps))
    np.testing.assert_array_equal(d.values, d2.values)
    bathy = xr.DataArray(
        np.full((3, 2), 100.0), dims=("time", "cells"), coords={"time": t.values}
    )
    diag = diagnose_depth_vs_bathymetry(
        tag_log=tag, bathymetry=bathy, steps=steps, warn=False
    )
    np.testing.assert_allclose(diag["tag_max_depth"].values, [5.0, 20.0, 7.0])
    # steps of another time axis are refused
    other = hmm_time_steps(t.values[:2], bnds[:2])
    with pytest.raises(ValueError, match="aligned"):
        li.station_temperature_diff(field, tag, steps=other)


def test_clip_and_select_windows():
    from pangeo_fish.time_steps import clip_steps, select_model_windows

    t = pd.date_range("2020-05-01", periods=6, freq="D")
    model = xr.Dataset({"x": ("time", np.arange(6.0))}, coords={"time": t.values})
    # a tag from 05-03 11:07: the window of the 05-03 label contains the start
    kept = select_model_windows(
        model, "2020-05-03T11:07", "2020-05-04T10:00", time_label="start"
    )
    assert kept["time"].values.tolist() == t[[2, 3]].values.tolist()
    kept = select_model_windows(
        model, "2020-05-03T11:07", "2020-05-04", time_label="start"
    )
    assert kept.sizes["time"] == 2  # a date as stop is the whole day
    steps = hmm_time_steps(t.values, time_label="start", hmm_time_step="1h")
    clipped = clip_steps(steps, "2020-05-03T11:07", "2020-05-03T13:20")
    assert clipped.sizes["time"] == 3  # hours 11, 12, 13
    assert clipped["time"].values[0] == np.datetime64("2020-05-03T11:00", "ns")


def test_station_diff_aggregate_median_and_mean():
    t = pd.date_range("2020-01-01", periods=2, freq="D")
    field = xr.DataArray(
        np.zeros((2, 1)), dims=("time", "cells"), coords={"time": t.values}
    )
    tag = _tag(
        ["2020-01-01 01:00", "2020-01-01 02:00", "2020-01-01 03:00"],
        pressure=np.array([0.0, 0.0, 30.0]),
    )  # temperatures 10, 10, 40: an outlier
    kw = dict(time_label="start")
    median = li.station_temperature_diff(field, tag, **kw)
    mean = li.station_temperature_diff(field, tag, aggregate="mean", **kw)
    assert median.attrs["aggregate"] == "median"
    np.testing.assert_allclose(median.values[0, 0], 10.0)
    np.testing.assert_allclose(mean.values[0, 0], 20.0)


def test_known_id_is_used_only_on_the_axis_phase_that_was_checked():
    ibi = "cmems_mod_ibi_phy-temp_my_0.027deg_P1D-m"
    days = pd.date_range("2020-01-01", periods=3, freq="D")
    midnight = xr.Dataset(
        coords={"time": days.values}, attrs={"copernicus_model_name": ibi}
    )
    steps = hmm_time_steps(midnight)
    assert steps.attrs["time_label"] == "start"
    assert steps["time_bnds"].values[0, 0] == np.datetime64("2020-01-01T00:00", "ns")
    noon = xr.Dataset(
        coords={"time": (days + pd.Timedelta("12h")).values},
        attrs={"copernicus_model_name": ibi},
    )
    with pytest.raises(TimeStepError, match="time_label"):
        hmm_time_steps(noon)
    # explicit choices still work on the noon axis
    assert hmm_time_steps(noon, time_label="center").time_bnds.values[
        0, 0
    ] == np.datetime64("2020-01-01T00:00", "ns")
    # another step is refused too
    two = xr.Dataset(
        coords={"time": pd.date_range("2020-01-01", periods=3, freq="2D").values},
        attrs={"copernicus_model_name": ibi},
    )
    with pytest.raises(TimeStepError):
        hmm_time_steps(two)
