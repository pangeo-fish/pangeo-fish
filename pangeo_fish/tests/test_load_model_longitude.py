"""Longitude conventions and axis order of the study area of ``load_model``."""

import dask
import numpy as np
import pytest
import xarray as xr

from pangeo_fish import helpers

PERIOD = slice("2017-10-20T00:00", "2017-10-22T18:00")


def _model(lon, lat=None, chunks=True):
    """Synthetic store whose temperature is the longitude (mod 360) of the cell."""
    lon = np.asarray(lon, dtype="float64")
    lat = np.arange(30.0, 33.0, 0.5) if lat is None else np.asarray(lat, "float64")
    time = np.array(["2017-10-20T12:00", "2017-10-21T12:00"], dtype="datetime64[ns]")
    depth = np.array([0.0, 10.0])
    by_lon = np.broadcast_to(lon % 360.0, (time.size, depth.size, lat.size, lon.size))
    ds = xr.Dataset(
        {
            "thetao": (("time", "depth", "lat", "lon"), by_lon.copy()),
            "zos": (("time", "lat", "lon"), np.zeros((2, lat.size, lon.size))),
            "deptho": (("lat", "lon"), np.full((lat.size, lon.size), 500.0)),
        },
        coords={"time": time, "depth": depth, "lat": lat, "lon": lon},
    )
    ds["lon"].attrs["units"] = "degrees_east"
    return ds.chunk({"time": 1, "lon": 4}) if chunks else ds


def _load(tmp_path, ds, lon, lat=(30.0, 32.0)):
    uri = str(tmp_path / "model.zarr")
    ds.to_zarr(uri, mode="w")
    bbox = {"longitude": lon, "latitude": lat, "max_depth": 100}
    return helpers.load_model(
        uri=uri,
        tag_log=None,
        time_slice=PERIOD,
        bbox=bbox,
        chunk_time=2,
        variable_names={"thetao": "TEMP", "zos": "XE", "deptho": "H0"},
    )


def _lon_and_temperature(model):
    temp = model["TEMP"].isel(time=0, depth=0, lat=0)
    return model["lon"].values, temp.values


def test_0_360_store_bbox_over_greenwich(tmp_path):
    store = _model(np.arange(0.0, 360.0, 1.0))
    model = _load(tmp_path, store, (-5.0, 5.0))

    lon, temp = _lon_and_temperature(model)
    np.testing.assert_array_equal(lon, np.arange(-5.0, 6.0))
    np.testing.assert_array_equal(temp, np.arange(-5.0, 6.0) % 360.0)
    assert model["lon"].attrs["units"] == "degrees_east"


def test_0_360_store_bbox_over_greenwich_is_lazy():
    store = _model(np.arange(0.0, 360.0, 1.0))

    def forbidden(*args, **kwargs):
        raise AssertionError("the data must not be read")

    with dask.config.set(scheduler=forbidden):
        area = {"lat": slice(30.0, 32.0), "lon": slice(-5.0, 5.0)}
        selected = helpers._select_area(store, area)
    assert selected["thetao"].chunks is not None
    assert selected.sizes["lon"] == 11
    np.testing.assert_array_equal(
        selected["thetao"].isel(time=0, depth=0, lat=0).compute().values,
        np.arange(-5.0, 6.0) % 360.0,
    )


@pytest.mark.parametrize("bbox", [(-5.0, 5.0), (355.0, 365.0)])
def test_180_store_bbox_over_greenwich(tmp_path, bbox):
    store = _model(np.arange(-180.0, 180.0, 1.0))
    lon, temp = _lon_and_temperature(_load(tmp_path, store, bbox))

    np.testing.assert_array_equal(lon, np.arange(-5.0, 6.0))
    np.testing.assert_array_equal(temp, np.arange(-5.0, 6.0) % 360.0)


@pytest.mark.parametrize(
    "bbox, first, last",
    [
        ((137.0, 191.0), 137.0, 191.0),
        ((170.0, -170.0), 170.0, 190.0),
        ((-190.0, -170.0), 170.0, 190.0),
        ((170.0, 190.0), 170.0, 190.0),
    ],
)
@pytest.mark.parametrize("convention", ["360", "180"])
def test_antimeridian_bbox_is_one_block(tmp_path, convention, bbox, first, last):
    values = np.arange(0.0, 360.0, 1.0)
    store = _model(values if convention == "360" else (values + 180.0) % 360.0 - 180.0)
    lon, temp = _lon_and_temperature(_load(tmp_path, store, bbox))

    expected = np.arange(first, last + 1.0)
    np.testing.assert_array_equal(lon, expected)
    np.testing.assert_array_equal(temp, expected % 360.0)


@pytest.mark.parametrize("convention", ["360", "180"])
def test_bbox_inside_is_the_old_selection(tmp_path, convention):
    values = (
        np.arange(0.0, 180.0, 0.5) if convention == "360" else np.arange(-90, 90, 0.5)
    )
    store = _model(values, lat=np.arange(30.0, 34.0, 0.25))
    area = {"lat": slice(30.5, 32.0), "lon": slice(values[20] + 0.1, values[40])}

    xr.testing.assert_identical(helpers._select_area(store, area), store.sel(area))
    # and through load_model
    model = _load(
        tmp_path, store, (float(values[20] + 0.1), float(values[40])), (30.5, 32.0)
    )
    np.testing.assert_array_equal(model["lon"].values, store.sel(area)["lon"].values)
    np.testing.assert_array_equal(model["lat"].values, store.sel(area)["lat"].values)


def test_descending_latitude(tmp_path):
    store = _model(np.arange(0.0, 10.0), lat=np.arange(32.5, 29.9, -0.5))
    # the old selection is empty
    assert store.sel(lat=slice(30.0, 32.0)).sizes["lat"] == 0

    model = _load(tmp_path, store, (2.0, 6.0))
    np.testing.assert_array_equal(model["lat"].values, np.arange(30.0, 32.01, 0.5))
    assert model.sizes["lon"] == 5


def test_descending_longitude():
    store = _model(np.arange(9.0, -1.0, -1.0))
    selected = helpers._select_area(
        store, {"lat": slice(30.0, 32.0), "lon": slice(2.0, 4.0)}
    )
    np.testing.assert_array_equal(selected["lon"].values, [2.0, 3.0, 4.0])


@pytest.mark.parametrize(
    "bbox, message",
    [
        ({"longitude": (100.0, 110.0), "latitude": (30.0, 32.0)}, "no lon in"),
        ({"longitude": (0.0, 5.0), "latitude": (50.0, 55.0)}, "no lat in"),
    ],
)
def test_no_intersection_names_the_store(tmp_path, bbox, message):
    store = _model(np.arange(0.0, 20.0, 1.0), lat=np.arange(32.5, 29.9, -0.5))
    with pytest.raises(ValueError, match=message) as info:
        _load(tmp_path, store, bbox["longitude"], bbox["latitude"])
    assert ("from 0 to 19" if "lon" in message else "from 29.5 to 32.5") in str(
        info.value
    ) or "from 30 to 32.5" in str(info.value)


def test_seam_stored_twice_is_kept_once():
    values = np.arange(0.0, 361.0, 1.0)  # 0 and 360 are the same meridian
    store = _model(values)
    selected = helpers._select_area(
        store, {"lat": slice(30.0, 32.0), "lon": slice(-3.0, 3.0)}
    )
    np.testing.assert_array_equal(selected["lon"].values, np.arange(-3.0, 4.0))

    whole = helpers._select_area(
        store, {"lat": slice(30.0, 32.0), "lon": slice(-180.0, 180.0)}
    )
    assert whole["lon"].values.size == np.unique(whole["lon"].values).size == 360
    assert (np.diff(whole["lon"].values) > 0).all()


def test_2d_longitude_is_left_alone():
    ds = xr.Dataset(
        {"v": (("lat", "lon"), np.arange(6.0).reshape(2, 3))},
        coords={"lat": [0.0, 1.0], "lon": [0.0, 1.0, 2.0]},
    )
    ds = ds.assign_coords(
        longitude=(("lat", "lon"), np.tile([0.0, 359.0, 358.0], (2, 1)))
    )
    area = {"lat": slice(0.0, 1.0), "lon": slice(0.0, 1.0)}
    xr.testing.assert_identical(helpers._select_area(ds, area), ds.sel(area))


def test_longitude_window():
    assert helpers._longitude_window(140.0, 141.0) == (140.0, 141.0)
    assert helpers._longitude_window(-5.0, 5.0) == (-5.0, 5.0)
    assert helpers._longitude_window(355.0, 365.0) == (-5.0, 5.0)
    assert helpers._longitude_window(170.0, -170.0) == (170.0, 190.0)
    assert helpers._longitude_window(0.0, 360.0) == (0.0, 360.0)
    assert helpers._longitude_window(-200.0, 200.0) == (160.0, 520.0)


def _with_bounds(store):
    lon = store["lon"].values
    store = store.assign_coords(
        lon_bnds=(("lon", "bnds"), np.stack([lon - 0.5, lon + 0.5], axis=1))
    )
    store["lon"].attrs["bounds"] = "lon_bnds"
    store["lon"].encoding["dtype"] = "float32"
    return store


def test_wrapped_longitude_keeps_bounds_and_encoding():
    store = _with_bounds(_model(np.arange(0.0, 360.0, 1.0)))
    area = {"lat": slice(30.0, 32.0), "lon": slice(-5.0, 5.0)}
    selected = helpers._select_area(store, area)

    lon = selected["lon"].values
    np.testing.assert_allclose(selected["lon_bnds"].values[:, 0], lon - 0.5)
    np.testing.assert_allclose(selected["lon_bnds"].values[:, 1], lon + 0.5)
    assert selected["lon"].attrs["bounds"] == "lon_bnds"
    assert selected["lon"].encoding["dtype"] == "float32"
    assert selected["lon"].attrs["units"] == "degrees_east"
    # not wrapping: same encoding
    inside = helpers._select_area(store, {"lon": slice(3.0, 6.0)})
    assert inside["lon"].encoding["dtype"] == "float32"


def test_wrapped_longitude_values_are_not_rounded():
    store = _model(np.array([359.7, 0.1, 0.5]))
    selected = helpers._select_area(store, {"lon": slice(-5.0, 5.0)})
    np.testing.assert_allclose(selected["lon"].values, [-0.3, 0.1, 0.5], atol=1e-9)


def test_mask_at_cells_antimeridian_window():
    lon = np.arange(170.0, 191.0)
    mask = xr.DataArray(
        np.where(lon < 180.0, 1.0, 0.0)[None, :].repeat(3, axis=0),
        dims=("lat", "lon"),
        coords={"lat": [30.0, 31.0, 32.0], "lon": lon},
    )
    cells_lon = np.array([175.0, -175.0, -170.5, 185.0])
    cells_lat = np.full(4, 31.0)
    # -175 is 185 (no sea), 175 is sea
    got = helpers._mask_at_cells(mask, cells_lon, cells_lat)
    np.testing.assert_array_equal(got, [True, False, False, False])
    # a plain -180..180 mask is unchanged
    plain = xr.DataArray(
        [[1.0, 0.0]], dims=("lat", "lon"), coords={"lat": [31.0], "lon": [-5.0, 5.0]}
    )
    np.testing.assert_array_equal(
        helpers._mask_at_cells(plain, [-4.0, 355.0, 4.0], [31.0] * 3),
        [True, True, False],
    )
