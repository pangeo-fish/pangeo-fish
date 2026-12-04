"""The windows of the HMM steps survive the whole uniform-grid path."""

import io
import warnings

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from pangeo_fish import helpers, runstore, segments
from pangeo_fish.tests.test_event_position import (
    _diff_ds,
    _events,
    _grid,
    _latlon,
    _ocean_point,
    tiny,
)
from pangeo_fish.time_steps import hmm_time_steps

CSV = """start,end,kind,evidence
2024-01-01T00:00:00Z,2024-01-02T00:00:00Z,alive,temperature+bathy
2024-01-02T00:00:00Z,2024-01-05T00:00:00Z,alive,temperature
"""


def _noon_model_with_a_gap():
    ds = _grid()
    noon = pd.date_range("2024-01-01 12:00", periods=3, freq="1D")
    day = lambda s: np.datetime64(s, "ns")  # noqa: E731
    bnds = np.array(
        [
            [day("2024-01-01T00:00"), day("2024-01-02T00:00")],
            [day("2024-01-02T00:00"), day("2024-01-02T12:00")],  # shortened
            [day("2024-01-03T00:00"), day("2024-01-04T00:00")],  # after a gap
        ]
    )
    model = xr.Dataset(coords={"time": noon.values}).assign(
        time_bnds=(("time", "bounds"), bnds)
    )
    steps = hmm_time_steps(model)
    diff = _diff_ds(ds).assign_coords(time=noon.values)
    diff = diff.assign_coords(time_bnds=steps["time_bnds"]).assign_attrs(steps.attrs)
    return ds, diff, steps


def test_the_windows_reach_the_segments_through_the_whole_path(tmp_path):
    ds, diff, steps = _noon_model_with_a_gap()
    ocean = _latlon(_ocean_point(ds))
    emission, _ = helpers.compute_emission_pdf(
        diff_ds=diff,
        events_ds=_events(ocean, ocean),
        differences_std=1.0,
        initial_std=tiny(1e-5),
        recapture_std=tiny(1e-5),
        check_positions=False,
        save=True,
        target_root=str(tmp_path / "run"),
    )
    np.testing.assert_array_equal(
        emission["time_bnds"].values, steps["time_bnds"].values
    )
    assert emission.attrs["time_label_source"] == "time_bnds"
    # saved and reopened: the windows are still there
    reopened = runstore.open_step(str(tmp_path / "run"), "emission")
    np.testing.assert_array_equal(
        reopened["time_bnds"].values, steps["time_bnds"].values
    )
    table = segments.read_segments(io.StringIO(CSV))
    emission = reopened.assign(pdf_bathy=reopened["pdf"])
    flagged = segments.apply_segment_evidence(emission, table)
    # [Jan 1 00:00, Jan 2 00:00) lies in the bathy segment; the labels at 12:00 would
    # make a window [12:00, 12:00 + 1 day) that is not
    assert flagged["use_pdf_bathy"].values.tolist() == [1, 0, 0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        combined, _ = helpers.normalize_pdf(ds=flagged, chunks={"time": 1, "cells": -1})
    np.testing.assert_array_equal(
        combined["time_bnds"].values, steps["time_bnds"].values
    )
    stamped = segments.stamp_segments(flagged, table)
    assert stamped["predictor_index"].size == 3
    # without the windows the same call is refused, not wrong
    lost = emission.drop_vars("time_bnds")
    with pytest.raises(segments.SegmentsError, match="windows"):
        segments.apply_segment_evidence(lost, table)


def test_regrid_carries_the_windows():
    lon, lat = np.meshgrid(np.arange(-8.0, -3.0, 0.1), np.arange(47.0, 51.0, 0.1))
    sea = lon < -5.5
    time = pd.date_range("2024-01-01 12:00", periods=2, freq="1D").values
    steps = hmm_time_steps(time, time_label="center")
    source = xr.Dataset(
        {
            "temperature": (
                ("time", "yi", "xi"),
                np.where(sea, 17.0, np.nan)[None].repeat(2, axis=0),
            ),
            "ocean_mask": (("yi", "xi"), sea),
        },
        coords={
            "time": time,
            "longitude": (("yi", "xi"), lon),
            "latitude": (("yi", "xi"), lat),
        },
    ).assign_coords(time_bnds=steps["time_bnds"])
    source = source.assign_attrs(steps.attrs)
    result, _ = helpers.regrid_dataset_hpresample(ds=source, refinement_level=6)
    np.testing.assert_array_equal(result["time_bnds"].values, steps["time_bnds"].values)
    assert result.attrs["hmm_time_step"] == steps.attrs["hmm_time_step"]
    assert result["temperature"].dims == ("time", "cells")
