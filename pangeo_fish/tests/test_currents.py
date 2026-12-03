import dask.array as da
import numpy as np
import pytest
import xarray as xr

from pangeo_fish.currents import drift_bounds, max_current_speed


def make(chunked=False):
    time = np.arange(3)
    depth = np.array([0.0, 10.0, 50.0])
    lat = np.array([40.0, 41.0, 42.0, 43.0])
    lon = np.array([-5.0, -4.0, -3.0])
    shape = (3, 3, 4, 3)
    speed = np.full(shape, 0.1)
    speed[1, 0, 2, 1] = 2.0  # max: t=1, depth 0, lat 42, lon -4
    speed[2, 2, 0, 0] = 5.0  # deep spike
    speed[:, :, 3, 2] = np.nan  # land
    uo, vo = 0.6 * speed, 0.8 * speed  # hypot = speed
    dims = ("time", "depth", "latitude", "longitude")
    ds = xr.Dataset(
        {"uo": (dims, uo), "vo": (dims, vo)},
        coords={"time": time, "depth": depth, "latitude": lat, "longitude": lon},
    )
    if chunked:
        ds = ds.chunk({"time": 1, "latitude": 2})
    return ds


@pytest.mark.parametrize("chunked", [False, True])
def test_max_units_where_counts(chunked):
    r = max_current_speed(make(chunked), depth_range=(0, 10))
    assert r["max_km_per_day"] == pytest.approx(2.0 * 86.4)
    assert r["where"]["time"] == 1 and r["where"]["depth"] == 0.0
    assert r["where"]["latitude"] == 42.0 and r["where"]["longitude"] == -4.0
    assert r["depth_range"] == (0.0, 10.0)
    assert r["n_cells"] == 11  # 12 minus the land cell
    assert r["n_times"] == 3
    assert r["n_values"] == 3 * 2 * 11


def test_all_depths_and_nan_ignored():
    r = max_current_speed(make())
    assert r["max_km_per_day"] == pytest.approx(5.0 * 86.4)
    assert r["depth_range"] == (0.0, 50.0)


@pytest.mark.parametrize("chunked", [False, True])
def test_quantile(chunked):
    ds = make(chunked)
    r = max_current_speed(ds, quantile=0.5)
    assert r["quantile_km_per_day"] == pytest.approx(0.1 * 86.4, abs=0.03)
    r = max_current_speed(ds, quantile=0.9)
    sp = np.hypot(make().uo, make().vo).values * 86.4
    assert r["quantile_km_per_day"] == pytest.approx(np.nanquantile(sp, 0.9), abs=0.03)
    assert r["quantile_km_per_day"] <= r["max_km_per_day"]


def test_region_box_mask_polygon():
    ds = make()
    box = (-5.0, 43.0, -3.0, 43.0)  # land row only on lat 43 -> lon -5, -4 valid
    assert max_current_speed(ds, region=box)["max_km_per_day"] == pytest.approx(
        0.1 * 86.4
    )
    box = (-5.0, 40.0, -5.0, 40.0)
    assert max_current_speed(ds, region=box)["max_km_per_day"] == pytest.approx(
        5.0 * 86.4
    )
    mask = (ds.latitude == 42.0) & (ds.longitude == -4.0)
    r = max_current_speed(ds, region=mask)
    assert r["max_km_per_day"] == pytest.approx(2.0 * 86.4) and r["n_cells"] == 1
    shapely = pytest.importorskip("shapely")
    poly = shapely.box(-4.5, 41.5, -3.5, 42.5)
    assert max_current_speed(ds, region=poly)["max_km_per_day"] == pytest.approx(
        2.0 * 86.4
    )


def test_depth_and_time():
    ds = make()
    r = max_current_speed(ds, depth_range=(40, 60))
    assert r["max_km_per_day"] == pytest.approx(5.0 * 86.4)
    r = max_current_speed(ds, time=(0, 1), depth_range=(0, 60))
    assert r["max_km_per_day"] == pytest.approx(2.0 * 86.4) and r["n_times"] == 2


def test_dask_stays_lazy_and_matches():
    ds = make()
    ds = ds.assign(uo=ds.uo.copy(data=da.from_array(ds.uo.values, chunks=(1, 3, 2, 3))))
    ds = ds.assign(vo=ds.vo.copy(data=da.from_array(ds.vo.values, chunks=(1, 3, 2, 3))))
    assert max_current_speed(ds) == max_current_speed(make())


def test_errors():
    with pytest.raises(ValueError):
        max_current_speed(xr.Dataset())
    with pytest.raises(ValueError):
        max_current_speed(make(), quantile=1.5)


def test_drift_bounds():
    b = drift_bounds(120.0, 30.0)
    assert b == {"drift": 120.0, "carcass_drift": 120.0, "weakened": 130.0}
    with pytest.raises(ValueError):
        drift_bounds(0, 30)
