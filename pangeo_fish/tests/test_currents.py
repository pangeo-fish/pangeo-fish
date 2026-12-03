import dask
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


def _ref(ds):
    return np.hypot(ds.uo, ds.vo).values * 86.4


def test_quantile_dask_upper_edge_within_one_bin():
    rng = np.random.default_rng(0)
    sp = rng.random((4, 3, 20, 30)) * 2
    dims = ("time", "depth", "latitude", "longitude")
    ds = xr.Dataset(
        {"uo": (dims, 0.6 * sp), "vo": (dims, 0.8 * sp)},
        coords={"time": np.arange(4), "depth": [0.0, 5.0, 10.0]},
    ).chunk({"time": 1, "latitude": 10})
    vmax = float(_ref(ds).max())
    for q in (0.5, 0.9, 0.99):
        exact = np.quantile(_ref(ds), q, method="inverted_cdf")
        r = max_current_speed(ds, quantile=q)["quantile_km_per_day"]
        assert exact <= r <= exact + vmax / 20000 * (1 + 1e-9)


def test_ties_where_is_a_real_first_maximum():
    ds = make()
    ds["uo"][1, 0, 2, 1] = 0.6 * 9.0  # two separate maxima of equal value
    ds["vo"][1, 0, 2, 1] = 0.8 * 9.0
    ds["uo"][2, 1, 0, 2] = 0.6 * 9.0
    ds["vo"][2, 1, 0, 2] = 0.8 * 9.0
    for d in (ds, ds.chunk({"time": 1, "latitude": 2})):
        w = max_current_speed(d)["where"]
        assert (w["time"], w["depth"], w["latitude"], w["longitude"]) == (
            1,
            0.0,
            42.0,
            -4.0,
        )


def test_datetime64_ns_where_and_single_time():
    ds = make()
    ds = ds.assign_coords(
        time=np.array(
            ["2025-01-01", "2025-01-02", "2025-01-03"], dtype="datetime64[ns]"
        )
    )
    r = max_current_speed(ds, depth_range=(0, 10))
    assert r["where"]["time"] == np.datetime64("2025-01-02", "ns")
    r = max_current_speed(ds, time=np.datetime64("2025-01-03", "ns"))
    assert r["n_times"] == 1 and r["max_km_per_day"] == pytest.approx(5.0 * 86.4)
    r = max_current_speed(ds, time="2025-01-01", depth_range=(0, 10))
    assert r["max_km_per_day"] == pytest.approx(0.1 * 86.4)


def test_antimeridian_box_and_conventions():
    lon = np.array([170.0, 175.0, -175.0, -170.0, 0.0])
    sp = np.array([1.0, 2.0, 3.0, 0.5, 9.0])
    ds = xr.Dataset(
        {
            "uo": (("latitude", "longitude"), (0.6 * sp)[None]),
            "vo": (("latitude", "longitude"), (0.8 * sp)[None]),
        },
        coords={"latitude": [10.0], "longitude": lon},
    )
    r = max_current_speed(ds, region=(172.0, 0.0, -172.0, 20.0))
    assert r["max_km_per_day"] == pytest.approx(3.0 * 86.4) and r["n_cells"] == 2
    ds360 = ds.assign_coords(longitude=lon % 360).sortby("longitude")
    r = max_current_speed(ds360, region=(172.0, 0.0, -172.0, 20.0))
    assert r["max_km_per_day"] == pytest.approx(3.0 * 86.4) and r["n_cells"] == 2
    r = max_current_speed(
        ds360, region=(-10.0, 0.0, 10.0, 20.0)
    )  # 0..360 grid, box around 0
    assert r["max_km_per_day"] == pytest.approx(9.0 * 86.4)


def test_empty_region_warns_and_xy_not_lonlat():
    ds = make()
    with pytest.warns(UserWarning, match="no cell"):
        r = max_current_speed(ds, region=(10.0, 0.0, 20.0, 5.0))
    assert np.isnan(r["max_km_per_day"])
    proj = ds.rename({"longitude": "x", "latitude": "y"})
    with pytest.raises(ValueError, match="coordinate found"):
        max_current_speed(proj, region=(-5.0, 40.0, -3.0, 43.0))


def test_float_mask_nan_is_false():
    ds = make()
    mask = xr.where((ds.latitude == 42.0) & (ds.longitude == -4.0), 1.0, np.nan)
    r = max_current_speed(ds, region=mask)
    assert r["n_cells"] == 1


def test_elevation_refused():
    ds = make()
    with pytest.raises(ValueError, match="positive down"):
        max_current_speed(ds.assign_coords(depth=-ds.depth), depth_range=(0, 10))
    el = ds.rename({"depth": "elevation"})
    with pytest.raises(ValueError, match="depth"):
        max_current_speed(el, depth_range=(0, 10))


def _peak_cache_bytes(ds):
    from dask.callbacks import Callback

    peak = [0]

    class Peak(Callback):
        def _posttask(self, key, result, dsk, state, worker_id):
            size = sum(getattr(v, "nbytes", 0) for v in state["cache"].values())
            peak[0] = max(peak[0], size)

    with Peak(), dask.config.set(scheduler="synchronous"):
        max_current_speed(ds)
    return peak[0]


def test_memory_does_not_hold_all_speeds():
    shape = (16, 4, 100, 100)
    dims = ("time", "depth", "latitude", "longitude")
    ds = xr.Dataset(
        {
            "uo": (dims, da.random.random(shape, chunks=(1, 4, 100, 100))),
            "vo": (dims, da.random.random(shape, chunks=(1, 4, 100, 100))),
        },
        coords={"time": np.arange(16)},
    )
    one_chunk = 4 * 100 * 100 * 8
    assert _peak_cache_bytes(ds) < 6 * one_chunk  # held whole it would be 16 * 2 chunks


def test_depth_all_surface_zero_is_fine():
    ds = make().isel(depth=[0])
    assert max_current_speed(ds)["max_km_per_day"] > 0
