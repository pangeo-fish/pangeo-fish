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


_load_map_features = visualization._load_map_features


@pytest.fixture(autouse=True)
def no_map_download(monkeypatch):
    """The tests draw no coastline: do not download the Natural Earth files."""
    monkeypatch.setattr(visualization, "_load_map_features", lambda: None)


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


def _dateline_dataset(convention, n_time=None):
    """A grid from 137 to 191 degrees east, as ``open_distributions`` gives it
    (``"180"``: longitudes in -180..180, not monotonic) or in 0..360."""
    import xarray as xr

    lon = np.linspace(137.0, 191.0, 28)
    lon = (lon + 180.0) % 360.0 - 180.0 if convention == "180" else lon
    lat = np.linspace(40.0, 64.0, 13)
    shape = (13, 28) if n_time is None else (n_time, 13, 28)
    dims = ("y", "x") if n_time is None else ("time", "y", "x")
    data = np.random.default_rng(0).random(shape)
    ds = xr.Dataset(
        {"states": (dims, data), "emission": (dims, data)},
        coords={
            "longitude": (("y", "x"), np.tile(lon, (13, 1))),
            "latitude": (("y", "x"), np.tile(lat[:, None], (1, 28))),
        },
    )
    if n_time is not None:
        ds = ds.assign_coords(
            time=pd.date_range("2002-07-01", periods=n_time),
            time_index=("time", np.arange(n_time)),
        )
    return ds


@pytest.mark.parametrize("convention", ["180", "360"])
@pytest.mark.parametrize("xlim", [(137.0, 191.0), (137.0, -169.0), None])
def test_create_single_frame_across_antimeridian(frame_figure, convention, xlim):
    # issue 452: the map was centred on 0 degrees, so the frame was the whole
    # globe with the grid cut in two (and cartopy failed on the cells at the cut)
    import cartopy.crs as ccrs

    kwargs = {"ylim": (40.0, 64.0)} | ({} if xlim is None else {"xlim": xlim})
    visualization.create_single_frame(
        _dateline_dataset(convention), frame_figure, **kwargs
    )
    frame_figure.canvas.draw()

    for ax in frame_figure.axes[:2]:
        assert ax.projection.proj4_params["lon_0"] == 180.0
        west, east, south, north = ax.get_extent(ccrs.PlateCarree(180.0))
        np.testing.assert_allclose([west + 180.0, east + 180.0], [137, 191], atol=0.1)
        np.testing.assert_allclose([south, north], [40, 64], atol=0.1)
        # every cell is drawn, in one mesh: none is left to cartopy's wrapping
        (mesh,) = ax.collections
        assert not np.ma.getmaskarray(mesh.get_array()).any()
    left, right = (ax.get_position() for ax in frame_figure.axes[:2])
    assert left.x1 <= right.x0  # the right map does not cover the left one


def test_create_single_frame_away_from_antimeridian_unchanged(frame_figure):
    import cartopy.crs as ccrs

    visualization.create_single_frame(_frame_dataset("states"), frame_figure)

    for ax in frame_figure.axes[:2]:
        assert ax.projection.proj4_params["lon_0"] == 0.0
        np.testing.assert_allclose(
            ax.get_extent(ccrs.PlateCarree()), [0, 2, 40, 42], atol=0.01
        )


@pytest.mark.parametrize(
    ["xlim", "expected"],
    [
        ((137.0, 191.0), (180.0, 137.0, 191.0)),
        ((137.0, -169.0), (180.0, 137.0, 191.0)),
        ((137.0, 179.0), (0.0, 137.0, 179.0)),
        ((-5.0, 5.0), (0.0, -5.0, 5.0)),
        ((355.0, 365.0), (0.0, -5.0, 5.0)),
        ((-170.0, 170.0), (0.0, -170.0, 170.0)),
    ],
)
def test_frame_longitudes(xlim, expected):
    assert visualization._frame_longitudes(*xlim) == pytest.approx(expected)


def test_render_frame_writes_frame_across_antimeridian(frame_figure, tmp_path):
    ds = _dateline_dataset("180", n_time=1)
    visualization.render_frame(
        ds, frames_dir=str(tmp_path), xlim=(137.0, 191.0), ylim=(40.0, 64.0)
    )
    assert [path.name for path in tmp_path.iterdir()] == ["frame_00000.png"]


def test_render_frame_failure_is_raised(monkeypatch, tmp_path):
    # issue 452: the exception was printed and the frame left out of the video
    def fail(*args, **kwargs):
        raise ValueError("no map")

    monkeypatch.setattr(visualization, "create_single_frame", fail)
    ds = _dateline_dataset("180", n_time=4).isel(time=[3])
    with pytest.raises(RuntimeError, match="frame 3 .*2002-07-04.*no map"):
        visualization.render_frame(ds, frames_dir=str(tmp_path))
    assert not list(tmp_path.iterdir())


def test_render_frames_failure_is_raised(monkeypatch, tmp_path):
    from pangeo_fish import helpers

    def fail(*args, **kwargs):
        raise ValueError("no map")

    monkeypatch.setattr(visualization, "create_single_frame", fail)
    ds = _dateline_dataset("180", n_time=3).chunk({"time": 1})
    with pytest.raises(RuntimeError, match="could not be rendered"):
        helpers.render_frames(ds=ds, frames_dir=str(tmp_path))


class _Feature:
    """Stand-in for a cartopy feature whose file is read slowly."""

    def __init__(self):
        self.readers = 0
        self.most_readers = 0
        self.reads = 0

    def geometries(self):
        import time

        self.readers += 1
        self.most_readers = max(self.most_readers, self.readers)
        time.sleep(0.02)
        self.reads += 1
        self.readers -= 1
        return iter(())


def test_load_map_features_reads_one_thread_at_a_time(monkeypatch):
    # parallel frames read the coastline file while another thread was still
    # downloading it ("unpack requires a buffer of ... bytes")
    from concurrent.futures import ThreadPoolExecutor

    features = (_Feature(), _Feature())
    monkeypatch.setattr(visualization, "_MAP_FEATURES", features)
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda _: _load_map_features(), range(8)))
    assert [feature.most_readers for feature in features] == [1, 1]
    assert [feature.reads for feature in features] == [8, 8]


def test_render_frame_loads_the_map_features_first(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(
        visualization, "_load_map_features", lambda: calls.append("load")
    )
    monkeypatch.setattr(
        visualization, "create_single_frame", lambda *a, **k: calls.append("draw")
    )
    ds = _dateline_dataset("180", n_time=1)
    visualization.render_frame(ds, frames_dir=str(tmp_path))
    assert calls == ["load", "draw"]


def test_render_frames_loads_the_map_features_before_the_workers(
    monkeypatch, tmp_path
):
    from pangeo_fish import helpers

    calls = []
    monkeypatch.setattr(helpers, "_load_map_features", lambda: calls.append("client"))
    monkeypatch.setattr(
        visualization, "create_single_frame", lambda *a, **k: calls.append("draw")
    )
    ds = _dateline_dataset("180", n_time=3).chunk({"time": 1})
    helpers.render_frames(ds=ds, frames_dir=str(tmp_path))
    assert calls[0] == "client" and calls.count("draw") == 3
