"""Warnings of the helpers about data problems that are not always errors."""

import warnings

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from healpix_geo import nested
from pint_xarray import unit_registry as ureg

from pangeo_fish import helpers
from pangeo_fish.tests.test_drycells import make_model, make_tag

LEVEL = 8
N_STEPS = 4


def _messages(record, text):
    return [str(w.message) for w in record if text in str(w.message)]


# --------------------------------------------------------------------------
# time steps without temperature difference
# --------------------------------------------------------------------------


def _diff(model, **kwargs):
    return helpers.compute_diff(
        reference_model=model,
        tag_log=make_tag(),
        relative_depth_threshold=0,
        chunk_time=1,
        time_label="center",
        plot=True,
        **kwargs,
    )


def test_compute_diff_warns_about_steps_without_data():
    model = make_model()
    model["TEMP"][1] = np.nan  # the model has nothing at the second step

    with pytest.warns(UserWarning, match="NaN everywhere at 1 of 3") as record:
        _diff(model)

    [message] = _messages(record, "NaN everywhere")
    assert "2025-03-31T01:00" in message
    assert "connection to the data server" in message


def test_compute_diff_is_silent_when_every_step_has_data(recwarn):
    _diff(make_model())

    assert not _messages(recwarn, "NaN everywhere")


@pytest.fixture
def regrid_source():
    lon, lat = np.meshgrid([-8.0, -7.0, -6.0], [48.0, 49.0])
    diff = np.arange(12.0).reshape(2, 2, 3)
    return xr.Dataset(
        {
            "diff": (("time", "yi", "xi"), diff),
            "ocean_mask": (("yi", "xi"), np.ones((2, 3), dtype=bool)),
        },
        coords={
            "time": pd.date_range("2022-06-13", periods=2),
            "longitude": (("yi", "xi"), lon),
            "latitude": (("yi", "xi"), lat),
        },
    )


@pytest.fixture
def fake_resamplers(monkeypatch):
    """Resamplers that keep the first three source points, on three cells."""
    from types import SimpleNamespace

    class Resampler:
        def __init__(self, *, threshold=None, **kwargs):
            self.is_mask = threshold == -1

        def get_cell_ids(self):
            return np.array([1, 2, 3])

        def resample(self, values):
            if self.is_mask:
                return SimpleNamespace(cell_data=np.ones(3))
            return SimpleNamespace(cell_data=np.asarray(values)[..., :3])

    monkeypatch.setattr(helpers, "BilinearResampler", Resampler)
    monkeypatch.setattr(helpers, "CloughTocherResampler", Resampler)


def test_regrid_warns_about_steps_without_data(fake_resamplers, regrid_source):
    regrid_source["diff"][1] = np.nan

    with pytest.warns(UserWarning, match="NaN everywhere at 1 of 2") as record:
        helpers.regrid_dataset_hpresample(ds=regrid_source, refinement_level=0)

    assert "2022-06-14T00:00" in str(record[0].message)


def test_regrid_is_silent_when_every_step_has_data(fake_resamplers, regrid_source):
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        helpers.regrid_dataset_hpresample(ds=regrid_source, refinement_level=0)


# --------------------------------------------------------------------------
# sigma at the upper bound of its search
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def cells():
    centre = nested.lonlat_to_healpix(
        np.array([-5.0]), np.array([48.0]), LEVEL, ellipsoid="WGS84"
    )
    ring = np.asarray(
        nested.kth_neighbourhood(np.asarray(centre, dtype=np.uint64), LEVEL, 12)
    )[0]
    return np.unique(ring[ring >= 0].astype(np.uint64))


@pytest.fixture
def emission(cells):
    """A likelihood peak that drifts east."""
    lon, lat = nested.healpix_to_lonlat(cells, LEVEL, ellipsoid="WGS84")
    lon0, lat0 = np.mean(lon), np.mean(lat)
    pdf = []
    for step in range(N_STEPS):
        d2 = (lon - (lon0 - 1.35 + 0.9 * step)) ** 2 + (lat - lat0) ** 2
        p = np.exp(-d2 / (2 * 0.5**2))
        pdf.append(p / p.sum())
    pdf = np.asarray(pdf)
    ds = xr.Dataset(
        coords={
            "cell_ids": ("cells", cells.astype("int64")),
            "time": ("time", pd.date_range("2022-06-13", periods=N_STEPS)),
        },
        data_vars={
            "pdf": (("time", "cells"), pdf),
            "initial": ("cells", pdf[0]),
            "mask": ("cells", np.ones(cells.size, dtype=bool)),
        },
    )
    ds["cell_ids"].attrs.update(
        {
            "grid_name": "healpix",
            "level": LEVEL,
            "indexing_scheme": "nested",
            "ellipsoid": "WGS84",
        }
    )
    return ds.assign_coords(
        latitude=("cells", lat, {"standard_name": "latitude"}),
        longitude=("cells", lon, {"standard_name": "longitude"}),
    )


def _optimize(ds, speed_km_per_day, adjustment_factor=1, **kwargs):
    return helpers.optimize_pdf(
        ds=ds,
        adjustment_factor=adjustment_factor,
        truncate=4.0,
        maximum_speed=ureg.Quantity(speed_km_per_day, "km / day"),
        tolerance=ureg.Quantity(1.0, "m"),
        # above half a pixel (12.7 km at this level)
        sigma_min=ureg.Quantity(15.0, "km"),
        conv_method="FFTConv",
        **kwargs,
    )


def test_single_sigma_at_its_upper_bound_warns(emission):
    with pytest.warns(UserWarning, match="upper bound") as record:
        params, _ = _optimize(emission, 30.0)

    assert params["sigma"][0] == pytest.approx(30.0, abs=0.05)
    [message] = _messages(record, "upper bound")
    assert "raise the bound" in message
    assert "maximum_speed" in message


@pytest.mark.parametrize("multivariate_xtol", [None, 0.0, 400.0])
def test_single_sigma_inside_its_bounds_is_silent(emission, multivariate_xtol):
    with warnings.catch_warnings(record=True) as record:
        params, _ = _optimize(
            emission, 300.0, multivariate=False, multivariate_xtol=multivariate_xtol
        )

    assert params["sigma"][0] < 299
    assert not _messages(record, "upper bound")


def test_per_behaviour_sigma_at_its_upper_bound_warns(emission):
    ds = emission.assign(
        predictor_index=("time", np.array([0, 0, 1, 1], dtype=np.int32))
    )
    ds.attrs["sigma_bounds"] = {
        "0": {"max_speed_km_per_day": 30.0},
        "1": {"max_speed_km_per_day": 300.0},
    }

    with pytest.warns(UserWarning, match="upper bound") as record:
        params, _ = _optimize(ds, 300.0, single_behav=True, multivariate=False)

    [message] = _messages(record, "upper bound")
    assert "predictor value 0" in message
    assert "predictor value 1" not in message
    assert params["sigma"][1] < 299


def test_per_behaviour_sigmas_inside_their_bounds_are_silent(emission):
    ds = emission.assign(
        predictor_index=("time", np.array([0, 0, 1, 1], dtype=np.int32))
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        _optimize(ds, 300.0, single_behav=True, multivariate=False)
