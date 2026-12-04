import matplotlib
import numpy as np
import pandas as pd
import pytest

from pangeo_fish import track_bounds, visualization
from pangeo_fish.tests.test_track_bounds import RELEASE, synthetic_tag

matplotlib.use("Agg")


def test_plot_track_bounds():
    ds = synthetic_tag()
    start = track_bounds.detect_start_of_track(ds, activity_threshold=0.2)
    end = track_bounds.detect_end_of_track(
        ds, start=start["start"], activity_threshold=0.2
    )
    fig = visualization.plot_track_bounds(
        ds,
        start,
        end,
        events={"release": RELEASE, "recapture": pd.Timestamp("2023-05-09 11:00")},
        activity_threshold=0.2,
    )

    assert len(fig.axes) == 2
    matplotlib.pyplot.close(fig)


def _states(mixed, density):
    import healpix_geo.nested
    import healpix_geo.zuniq
    import xarray as xr

    # a valid leaf set: the four level-3 children of level-2 cell 0, then the
    # level-2 cells 1 to 3 (no leaf contains another)
    ids = np.array([0, 1, 2, 3, 1, 2, 3], dtype="uint64")
    levels = np.array([3, 3, 3, 3, 2, 2, 2])
    zuniq = healpix_geo.nested.to_zuniq(ids, levels)
    order = np.argsort(zuniq)
    zuniq = zuniq[order]
    ds = xr.Dataset({"states": (("time", "cells"), np.full((2, 7), 1 / 7))})
    if mixed:
        ds = ds.assign_coords(zuniq=("cells", zuniq, {"ellipsoid": "WGS84"}))
    if density:
        ds["states_density"] = ds["states"] / 100.0
    return ds


def test_states_to_plot_uniform_draws_states():
    name, da = visualization.states_to_plot(_states(mixed=False, density=True))
    assert name == "states"
    assert da.name == "states"


def test_states_to_plot_mixed_draws_density():
    name, da = visualization.states_to_plot(_states(mixed=True, density=True))
    assert name == "states_density"
    assert da.name == "states_density"


def test_states_to_plot_regridded_mixed_draws_density():
    ds = _states(mixed=False, density=True)
    ds.attrs[visualization.MIXED_GRID_ATTR] = 1
    assert visualization.states_to_plot(ds)[0] == "states_density"
    with pytest.raises(ValueError, match="no states_density"):
        visualization.states_to_plot(ds.drop_vars("states_density"))


def test_states_to_plot_mixed_computes_missing_density():
    ds = _states(mixed=True, density=False)
    name, da = visualization.states_to_plot(ds)
    assert name == "states_density"
    assert da.attrs["units"] == "km-2"
    # same mass: the coarse leaves (level 2) have about a quarter of the density
    # of the fine ones (level 3), the area ratio being close to 4
    levels = np.array([3, 3, 3, 3, 2, 2, 2])
    import healpix_geo.nested

    zuniq = np.sort(
        healpix_geo.nested.to_zuniq(
            np.array([0, 1, 2, 3, 1, 2, 3], dtype="uint64"), levels
        )
    )
    import healpix_geo.zuniq

    _, lev = healpix_geo.zuniq.to_nested(zuniq)
    fine, coarse = np.flatnonzero(lev == 3)[0], np.flatnonzero(lev == 2)[0]
    ratio = da.isel(time=0, cells=fine) / da.isel(time=0, cells=coarse)
    assert 3.5 < float(ratio) < 4.5


def test_states_to_plot_uses_leaf_area_variable():
    ds = _states(mixed=True, density=False)
    ds["leaf_area"] = ("cells", np.full(7, 2.0e6))
    _, da = visualization.states_to_plot(ds)
    np.testing.assert_allclose(da.values, (1 / 7) / 2.0)


def test_mixed_density_through_dataset_to_2d():
    import healpix_geo.zuniq

    from pangeo_fish.helpers import dataset_to_2d

    ds = _states(mixed=True, density=False)
    _, density = visualization.states_to_plot(ds)
    mixed = ds.drop_vars("states").assign(states_density=density)
    lon, lat = healpix_geo.zuniq.healpix_to_lonlat(ds["zuniq"].values, "WGS84")
    lon = np.append(lon, 225.0)  # last column: in no leaf
    lat = np.append(lat, 0.0)
    out = dataset_to_2d(
        mixed, None, (lat.size, lon.size), {"latitude": lat, "longitude": lon}
    )
    assert "states" not in out
    got = out["states_density"].isel(time=0).values
    idx = np.arange(7)
    np.testing.assert_allclose(got[idx, idx], density.isel(time=0).values, rtol=1e-6)
    assert np.isnan(got[-1, -1])


def _frame_dataset(name):
    import xarray as xr

    lon = np.linspace(0.0, 2.0, 4)
    lat = np.linspace(40.0, 42.0, 3)
    data = np.random.default_rng(0).random((3, 4))
    ds = xr.Dataset(
        {
            name: (("y", "x"), data),
            "emission": (("y", "x"), data),
        },
        coords={
            "longitude": (("y", "x"), np.tile(lon, (3, 1))),
            "latitude": (("y", "x"), np.tile(lat[:, None], (1, 4))),
        },
    )
    return ds


@pytest.fixture
def frame_figure(monkeypatch):
    import cartopy.mpl.geoaxes as geoaxes
    import matplotlib.pyplot as plt

    monkeypatch.setattr(geoaxes.GeoAxes, "add_feature", lambda *a, **k: None)
    monkeypatch.setattr(geoaxes.GeoAxes, "gridlines", lambda *a, **k: _Grid())
    fig = plt.figure()
    yield fig
    plt.close(fig)


class _Grid:
    right_labels = top_labels = left_labels = False


def _colorbar_labels(fig):
    return [ax.get_xlabel() for ax in fig.axes if ax.get_xlabel()]


def test_create_single_frame_uniform_unchanged(frame_figure):
    ds = _frame_dataset("states")
    visualization.create_single_frame(ds, frame_figure, vmax={"states": 0.5})
    assert "State Probability" in _colorbar_labels(frame_figure)


def test_create_single_frame_mixed_density(frame_figure):
    ds = _frame_dataset("states_density")
    ds.attrs[visualization.MIXED_GRID_ATTR] = 1
    with pytest.warns(UserWarning, match="ignored"):
        visualization.create_single_frame(ds, frame_figure, vmax={"states": 0.5})
    assert visualization.DENSITY_LABEL in _colorbar_labels(frame_figure)
