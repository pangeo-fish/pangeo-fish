import numpy as np
import pytest
import xarray as xr

from pangeo_fish import helpers

BBOX = {"latitude": [30.0, 31.0], "longitude": [140.0, 141.0], "max_depth": 40}
PERIOD = slice("2017-10-20T00:00", "2017-10-22T18:00")


def _model(names):
    temp, elev, bathy = names
    time = np.array(
        ["2017-10-20T12:00", "2017-10-21T12:00", "2017-10-22T12:00"],
        dtype="datetime64[ns]",
    )
    depth = np.array([0.0, 10.0, 30.0, 50.0])
    lat = np.array([29.95, 30.05, 30.15, 30.25, 30.95, 31.05])
    lon = np.array([139.95, 140.05, 140.15, 140.95, 141.05])
    shape = (time.size, depth.size, lat.size, lon.size)
    rng = np.random.default_rng(0)
    land = np.zeros((lat.size, lon.size), dtype=bool)
    land[0, 0] = True
    bathymetry = np.full(land.shape, 1000.0)
    bathymetry[land] = 10.0  # land is 10 m in this model
    return xr.Dataset(
        {
            temp: (("time", "depth", "lat", "lon"), rng.normal(15, 1, shape)),
            elev: (("time", "lat", "lon"), rng.normal(0, 0.1, shape[:1] + land.shape)),
            bathy: (("lat", "lon"), bathymetry),
            "land": (("lat", "lon"), land),
        },
        coords={"time": time, "depth": depth, "lat": lat, "lon": lon},
    )


def _load(uri, **kwargs):
    return helpers.load_model(
        uri=uri, tag_log=None, time_slice=PERIOD, bbox=BBOX, chunk_time=2, **kwargs
    )


def test_load_model_zarr_custom_names(tmp_path):
    uri = str(tmp_path / "model.zarr")
    _model(("temp", "elev", "bathymetry")).to_zarr(uri)

    model = _load(
        uri, variable_names={"temp": "TEMP", "elev": "XE", "bathymetry": "H0"}
    )

    assert {"TEMP", "XE", "H0", "dynamic_depth", "dynamic_bathymetry"} <= set(
        model.variables
    )
    assert "land" not in model.variables
    assert model["time"].dtype == np.dtype("datetime64[ns]")
    assert model["TEMP"].dims == ("time", "depth", "lat", "lon")
    # selection: bbox in lat/lon, depth down to ``max_depth``, the three days
    assert model.sizes["time"] == 3
    assert float(model["lat"].min()) >= 30.0 and float(model["lat"].max()) <= 31.0
    assert float(model["depth"].max()) <= BBOX["max_depth"] - float(model["XE"].min())
    assert model["TEMP"].chunksizes["time"] == (2, 1)


def test_load_model_zarr_masks_land(tmp_path):
    uri = str(tmp_path / "model.zarr")
    ds = _model(("temp", "elev", "bathymetry"))
    ds.to_zarr(uri)

    model = _load(
        uri, variable_names={"temp": "TEMP", "elev": "XE", "bathymetry": "H0"}
    )

    # the land cell (lat 29.95, lon 139.95) is outside the bbox: flag one inside
    ds["land"][1, 1] = True
    ds.to_zarr(uri, mode="w")
    model = _load(
        uri, variable_names={"temp": "TEMP", "elev": "XE", "bathymetry": "H0"}
    )
    h0 = model["H0"].sel(lat=30.05, lon=140.05)
    assert bool(np.isnan(h0))
    assert not bool(np.isnan(model["H0"].sel(lat=30.15, lon=140.05)))


@pytest.mark.parametrize("dtype", ["int8", "uint8", "float32"])
def test_load_model_zarr_numeric_land_mask(tmp_path, dtype):
    uri = str(tmp_path / "model.zarr")
    ds = _model(("temp", "elev", "bathymetry"))
    ds["land"] = ds["land"].astype(dtype)  # 0/1 instead of boolean
    ds["land"][1, 1] = 1
    ds.to_zarr(uri)

    model = _load(
        uri, variable_names={"temp": "TEMP", "elev": "XE", "bathymetry": "H0"}
    )

    assert bool(np.isnan(model["H0"].sel(lat=30.05, lon=140.05)))
    # an integer mask must not flag every cell (``~`` of 0 is -1, which is true)
    assert not bool(np.isnan(model["H0"].sel(lat=30.15, lon=140.05)))
    assert "land" not in model.variables


def test_load_model_zarr_without_time(tmp_path):
    uri = str(tmp_path / "model.zarr")
    ds = _model(("thetao", "zos", "deptho")).drop_vars("land")
    ds.isel(time=0, drop=True).to_zarr(uri)

    with pytest.raises(ValueError, match="no ``time`` coordinate"):
        _load(uri)


def test_load_model_zarr_default_copernicus_names(tmp_path):
    uri = str(tmp_path / "model.zarr")
    _model(("thetao", "zos", "deptho")).drop_vars("land").to_zarr(uri)

    model = _load(uri)

    assert {"TEMP", "XE", "H0"} <= set(model.variables)


def test_load_model_zarr_unknown_names(tmp_path):
    uri = str(tmp_path / "model.zarr")
    _model(("temp", "elev", "bathymetry")).to_zarr(uri)

    with pytest.raises(ValueError, match="does not include all the variables"):
        _load(uri)


def test_load_model_zarr_trailing_slash(tmp_path):
    uri = str(tmp_path / "model.zarr")
    _model(("thetao", "zos", "deptho")).drop_vars("land").to_zarr(uri)

    model = _load(uri + "/")

    assert "TEMP" in model.variables


def test_load_model_unsupported_uri():
    with pytest.raises(ValueError, match='".zarr" stores'):
        _load("model.nc")


def test_load_model_zarr_variables(tmp_path):
    uri = str(tmp_path / "model.zarr")
    ds = _model(("thetao", "zos", "deptho")).drop_vars("land")
    shape = ds["thetao"].shape
    ds["uo"] = (ds["thetao"].dims, np.full(shape, 0.5))
    ds["vo"] = (ds["thetao"].dims, np.full(shape, -0.25))
    ds.to_zarr(uri)

    model = _load(uri, variables=["uo", "vo"])

    assert {"uo", "vo", "TEMP", "XE", "H0"} <= set(model.variables)
    assert model["uo"].dims == ("time", "depth", "lat", "lon")
    assert model["uo"].chunks is not None
    assert model["uo"].sizes == model["TEMP"].sizes
    assert float(model["vo"].max()) == -0.25


def test_load_model_zarr_variables_missing(tmp_path):
    uri = str(tmp_path / "model.zarr")
    _model(("thetao", "zos", "deptho")).drop_vars("land").to_zarr(uri)

    with pytest.raises(ValueError, match=r"does not have the requested variables.*uo"):
        _load(uri, variables=["uo"])


def test_load_model_zarr_default_has_no_extra_variables(tmp_path):
    uri = str(tmp_path / "model.zarr")
    _model(("thetao", "zos", "deptho")).drop_vars("land").to_zarr(uri)

    a = _load(uri)
    b = _load(uri, variables=None)
    xr.testing.assert_identical(a, b)


def test_load_model_zarr_variables_reject_renamed_or_dropped(tmp_path):
    uri = str(tmp_path / "model.zarr")
    _model(("temp", "elev", "bathymetry")).to_zarr(uri)
    names = {"temp": "TEMP", "elev": "XE", "bathymetry": "H0"}

    for name in ["land", "temp", "bathymetry"]:
        with pytest.raises(ValueError, match="always loaded"):
            _load(uri, variable_names=names, variables=[name])


def test_load_model_parquet_variables(monkeypatch):
    ref = _model(("thetao", "zos", "deptho")).drop_vars("land")
    ref["uo"] = (ref["thetao"].dims, np.full(ref["thetao"].shape, 0.5))
    monkeypatch.setattr(helpers, "_open_parquet_model", lambda uri, **kw: ref)

    model = _load("model.parq", variables=["uo"])

    assert model["uo"].dims == ("time", "depth", "lat", "lon")
    assert model["uo"].sizes == model["TEMP"].sizes
    with pytest.raises(ValueError, match=r"does not have the requested.*vo"):
        _load("model.parq", variables=["vo"])
