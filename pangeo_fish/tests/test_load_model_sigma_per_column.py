import warnings

import numpy as np
import pytest
import xarray as xr

from pangeo_fish import helpers

BBOX = {"latitude": [48.0, 49.0], "longitude": [-5.0, -4.0], "max_depth": 20}
PERIOD = slice("2021-06-01", "2021-06-03")
SIGMA = np.array([-0.9, -0.5, -0.1, 0.0])  # seabed first, surface last
H0 = np.array([[100.0, np.nan], [40.0, 20.0]])  # one land cell
XE = 0.5
TIME = np.array(["2021-06-01", "2021-06-02", "2021-06-03"], dtype="datetime64[ns]")
# per-column scaling of the sigma levels (the surface stays at 0)
SCALE = np.array([[1.0, 1.0], [0.8, 0.5]])


def _sigma_3d():
    values = SIGMA[:, None, None] * SCALE[None]
    values[:, 0, 1] = np.nan  # land
    return values


def _model(
    sigma_values, sigma_dims, standard_name="ocean_sigma_coordinate", coord=True
):
    temp = np.full((3, 4, 2, 2), 14.0)
    temp[:, :, 0, 1] = np.nan
    sigma = (
        sigma_dims,
        sigma_values,
        {"standard_name": standard_name, "positive": "up"},
    )
    ds = xr.Dataset(
        {
            "TEMP": (("time", "level", "lat", "lon"), temp),
            "XE": (("time", "lat", "lon"), np.full((3, 2, 2), XE)),
            "H0": (("lat", "lon"), H0),
        },
        coords={"time": TIME, "lat": [48.025, 48.05], "lon": [-4.999, -4.971]},
    )
    if coord:
        ds = ds.assign_coords(sigma=sigma)
    else:
        ds["sigma"] = sigma
    return ds


def _load(tmp_path, ds, **kwargs):
    path = str(tmp_path / "model.zarr")
    ds.to_zarr(path, mode="w", zarr_format=3)
    return helpers.load_model(
        uri=path, tag_log=None, time_slice=PERIOD, bbox=BBOX, **kwargs
    )


def _expected_depth():
    column = np.clip(H0 + XE, 0, None)
    sigma = _sigma_3d()[::-1]  # surface first
    return -sigma * column[None]


@pytest.mark.parametrize("coord", [True, False])
@pytest.mark.parametrize("dims", [("level", "lat", "lon"), ("level", "lon", "lat")])
def test_per_column_sigma_depth(tmp_path, coord, dims):
    values = _sigma_3d()
    if dims[1] == "lon":
        values = values.transpose(0, 2, 1)
    ds = _model(values, dims, coord=coord)
    if coord:
        # a coordinate on the dimension ``level`` is not needed
        assert "level" not in ds.variables
    model = _load(tmp_path, ds, vertical_coordinate="sigma")

    assert model.attrs["vertical_coordinate"] == "sigma"
    assert model["sigma"].dims == ("depth", "lat", "lon")
    assert model["dynamic_depth"].attrs["vertical_coordinate"] == "sigma"
    depth = model["dynamic_depth"].transpose("time", "depth", "lat", "lon")
    np.testing.assert_allclose(
        depth.values, np.broadcast_to(_expected_depth(), (3, 4, 2, 2))
    )
    # levels sorted from the surface; ``depth`` is only an ordering (mean fraction)
    assert (np.diff(model["depth"].values) > 0).all()
    np.testing.assert_allclose(
        model["sigma"].isel(lat=1, lon=1).values, SIGMA[::-1] * 0.5
    )
    # the surface level is at 0, the lowest level at -sigma * (H0 + XE) (per column)
    assert float(depth.isel(depth=0).max()) == 0.0
    np.testing.assert_allclose(
        depth.isel(time=0, depth=-1).values[1, :],
        [(40 + XE) * 0.9 * 0.8, (20 + XE) * 0.9 * 0.5],
    )
    np.testing.assert_array_equal(model["mask"].values, [[1, 0], [1, 1]])
    assert depth.isel(lat=0, lon=1).isnull().all().compute().item()
    # lazy
    assert model["sigma"].chunks is not None
    assert model["dynamic_depth"].chunks is not None


def test_per_column_sigma_matches_1d(tmp_path):
    one_d = _model(SIGMA, ("level",))
    # the 1-D coordinate has no dimension coordinate here: put it on ``level``
    one_d = one_d.drop_vars("sigma").assign_coords(
        level=("level", SIGMA, {"standard_name": "ocean_sigma_coordinate"})
    )
    broadcast = np.broadcast_to(SIGMA[:, None, None], (4, 2, 2)).copy()
    three_d = _model(broadcast, ("level", "lat", "lon"))
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    a = _load(tmp_path / "a", one_d, vertical_coordinate="sigma")
    b = _load(tmp_path / "b", three_d, vertical_coordinate="sigma")
    xr.testing.assert_allclose(
        a["dynamic_depth"]
        .transpose("time", "depth", "lat", "lon")
        .reset_coords(drop=True),
        b["dynamic_depth"]
        .transpose("time", "depth", "lat", "lon")
        .reset_coords(drop=True),
    )
    np.testing.assert_array_equal(a["depth"].values, b["depth"].values)
    np.testing.assert_array_equal(a["mask"].values, b["mask"].values)


def test_per_column_s_coordinate_not_implemented(tmp_path):
    ds = _model(
        _sigma_3d(), ("level", "lat", "lon"), standard_name="ocean_s_coordinate"
    )
    with pytest.raises(NotImplementedError, match="per-column"):
        _load(tmp_path, ds, vertical_coordinate="sigma")


def test_per_column_sigma_out_of_range(tmp_path):
    values = _sigma_3d() - 0.5
    with pytest.warns(UserWarning, match="should be in"):
        model = _load(
            tmp_path,
            _model(values, ("level", "lat", "lon")),
            vertical_coordinate="sigma",
        )
    # clipped to [-1, 0]
    assert float(model["dynamic_depth"].max()) <= 1.0 * (100 + XE)


def test_per_column_sigma_auto_detected(tmp_path):
    model = _load(tmp_path, _model(_sigma_3d(), ("level", "lat", "lon")))
    assert model.attrs["vertical_coordinate"] == "sigma"


def _model_in_memory(sigma_values, level_first=True, size=None):
    """A dataset ready for ``_set_dynamic_depth`` after ``_with_per_column_sigma``."""
    n_level = sigma_values.shape[0]
    n_lat, n_lon = sigma_values.shape[1:]
    ds = xr.Dataset(
        {
            "XE": (("time", "lat", "lon"), np.full((1, n_lat, n_lon), XE)),
            "H0": (("lat", "lon"), np.full((n_lat, n_lon), 10.0)),
            "sigma": (
                ("level", "lat", "lon"),
                sigma_values,
                {"standard_name": "ocean_sigma_coordinate"},
            ),
        },
        coords={"time": [0], "lat": np.arange(n_lat), "lon": np.arange(n_lon)},
    )
    ds["dynamic_depth"] = (
        ("time", "level", "lat", "lon"),
        np.zeros((1, n_level, n_lat, n_lon)),
    )
    return ds


def _prepared(ds):
    prepared = helpers._with_per_column_sigma(ds, "sigma")
    return helpers._set_dynamic_depth(prepared, "sigma")


def test_per_column_sigma_surface_first_gives_the_same_depth():
    seabed_first = np.broadcast_to(
        SIGMA[:, None, None] * SCALE.mean(), (4, 3, 3)
    ).copy()
    a = _prepared(_model_in_memory(seabed_first))
    b = _prepared(_model_in_memory(seabed_first[::-1]))
    np.testing.assert_allclose(a["depth"].values, b["depth"].values)
    np.testing.assert_allclose(
        a["dynamic_depth"].transpose("time", "depth", "lat", "lon").values,
        b["dynamic_depth"].transpose("time", "depth", "lat", "lon").values,
    )
    assert (np.diff(b["depth"].values) > 0).all()


@pytest.mark.parametrize("shape", [(1, 1), (2, 3), (7, 5)])
def test_per_column_sigma_small_horizontal_sizes(shape):
    values = np.broadcast_to(SIGMA[:, None, None], (4, *shape)).copy()
    model = _prepared(_model_in_memory(values))
    np.testing.assert_allclose(model["depth"].values, [0.0, 0.1, 0.5, 0.9])
    np.testing.assert_allclose(
        model["dynamic_depth"].isel(time=0, lat=0, lon=0).values,
        np.array([0.0, 0.1, 0.5, 0.9]) * (10.0 + XE),
    )


def test_per_column_sigma_all_nan_subsample_widens_then_falls_back():
    # finite values only in a column the coarse sample does not reach
    values = np.full((4, 400, 400), np.nan)
    values[:, 1, 1] = SIGMA[::-1]
    values[:, 1, 1] = values[:, 1, 1]  # surface first, finite
    ds = _model_in_memory(values)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        prepared = helpers._with_per_column_sigma(ds, "sigma")
    np.testing.assert_allclose(prepared["depth"].values, [0.0, 0.1, 0.5, 0.9])

    # nothing finite anywhere: keep the stored order, with a warning
    ds = _model_in_memory(np.full((4, 3, 3), np.nan))
    with pytest.warns(UserWarning, match="order of the levels"):
        prepared = helpers._with_per_column_sigma(ds, "sigma")
    np.testing.assert_allclose(prepared["depth"].values, np.arange(4) / 3)

    # not monotonic: the stored order is kept
    bad = np.broadcast_to(np.array([0.0, -0.5, -0.5, -1.0])[:, None, None], (4, 3, 3))
    with pytest.warns(UserWarning, match="order of the levels"):
        prepared = helpers._with_per_column_sigma(_model_in_memory(bad.copy()), "sigma")
    np.testing.assert_allclose(
        prepared["sigma"].isel(lat=0, lon=0).values, bad[:, 0, 0]
    )


def test_per_column_sigma_does_not_read_the_whole_array():
    dask_array = pytest.importorskip("dask.array")
    calls = []

    def count(block):
        calls.append(1)
        return block

    n_lat = 100
    values = np.broadcast_to(SIGMA[:, None, None], (4, n_lat, 8)).copy()
    lazy = dask_array.from_array(values, chunks=(4, 1, 8)).map_blocks(
        count, dtype=float
    )
    ds = _model_in_memory(values)
    ds["sigma"] = (("level", "lat", "lon"), lazy, ds["sigma"].attrs)
    prepared = _prepared(ds)
    assert 0 < len(calls) < n_lat  # only the subsample was read
    n_before = len(calls)
    depth = prepared["dynamic_depth"]
    assert depth.chunks is not None  # still lazy
    assert len(calls) == n_before
