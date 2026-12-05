import numpy as np
import pytest
import xarray as xr

from pangeo_fish import helpers

BBOX = {"latitude": [48.0, 49.0], "longitude": [-5.0, -4.0], "max_depth": 20}
PERIOD = slice("2021-06-01", "2021-06-03")
SIGMA = np.array([-0.9, -0.5, -0.1, 0.0])  # seabed first, surface last
H0 = np.array([[100.0, np.nan], [40.0, 20.0]])  # one land cell
XE = 0.5


def _mars_like():
    """A tiny MARS3D-like dataset: packed TEMP, sigma levels (positive up), XE, H0."""
    time = np.array(["2021-06-01", "2021-06-02", "2021-06-03"], dtype="datetime64[ns]")
    coords = {
        "time": time,
        "level": (
            "level",
            SIGMA,
            {
                "standard_name": "ocean_sigma_coordinate",
                "positive": "up",
            },
        ),
        "lat": [48.025, 48.05],
        "lon": [-4.999, -4.971],
    }
    temp = np.full((3, 4, 2, 2), 14.0)
    temp[:, :, 0, 1] = np.nan  # land
    ds = xr.Dataset(
        {
            "TEMP": (
                ("time", "level", "lat", "lon"),
                temp,
                {"units": "degree_Celsius"},
            ),
            "XE": (("time", "lat", "lon"), np.full((3, 2, 2), XE)),
            "H0": (("lat", "lon"), H0),
        },
        coords=coords,
    )
    ds["TEMP"].encoding = {
        "dtype": "int16",
        "scale_factor": 8.39259e-4,
        "add_offset": 22.5,
        "_FillValue": -32768,
    }
    return ds


def _tag(time):
    return xr.Dataset(
        {
            "temperature": ("time", [13.0, 13.0, 13.0]),
            "pressure": ("time", [5.0, 5.0, 5.0]),
        },
        coords={"time": time},
    )


def _expected_depth():
    column = np.clip(H0 + XE, 0, None)
    return (-SIGMA[::-1])[:, None, None] * column[None]  # surface first


def _check_sigma_model(model, packed=True):
    assert set(model.data_vars) >= {
        "TEMP",
        "XE",
        "H0",
        "mask",
        "dynamic_depth",
        "dynamic_bathymetry",
    }
    assert model.sizes == {"time": 3, "depth": 4, "lat": 2, "lon": 2}
    # surface first
    np.testing.assert_allclose(model["sigma"].values, [0.0, -0.1, -0.5, -0.9])
    dyn = model["dynamic_depth"].isel(time=0).transpose("depth", "lat", "lon")
    np.testing.assert_allclose(dyn.values, _expected_depth())
    assert (dyn.isel(depth=0).fillna(0) == 0).all()  # surface level at 0
    np.testing.assert_allclose(dyn.isel(depth=-1).values[1], 0.9 * (H0[1] + XE))
    assert model["H0"].isnull().values.tolist() == [[False, True], [False, False]]
    np.testing.assert_array_equal(model["mask"].isel(depth=0).values, [[1, 0], [1, 1]])
    assert model.latitude.dims == model.longitude.dims == ("lat", "lon")
    assert model.attrs["vertical_coordinate"] == "sigma"
    np.testing.assert_allclose(model["TEMP"].values[..., 1, 1], 14.0, atol=1e-3)


def test_sigma_rule_in_memory():
    model = xr.Dataset(
        {
            "XE": (("time", "lat"), [[-1.0, 0.0, 0.0]]),
            "H0": (("lat",), [10.0, 10.0, np.nan]),
        },
        coords={
            "time": [0],
            "depth": ("depth", [0.0, 0.5, 1.0]),
            "sigma": ("depth", [0.0, -0.5, -1.0]),
            "lat": [0.0, 1.0, 2.0],
        },
    ).pipe(lambda ds: ds.assign(dynamic_depth=ds.depth + ds.XE))
    dynamic = helpers._set_dynamic_depth(model, "sigma").dynamic_depth.squeeze()
    np.testing.assert_allclose(dynamic.sel(lat=0.0), [0.0, 4.5, 9.0])
    np.testing.assert_allclose(dynamic.sel(lat=1.0), [0.0, 5.0, 10.0])
    assert dynamic.sel(lat=2.0).isnull().all()
    assert dynamic.attrs["vertical_coordinate"] == "sigma"


def test_sigma_rule_rejects_wrong_convention():
    model = xr.Dataset(
        {"XE": (("lat",), [0.0]), "H0": (("lat",), [10.0])},
        coords={"depth": [0, 1], "sigma": ("depth", [0.0, 0.5]), "lat": [0.0]},
    ).pipe(lambda ds: ds.assign(dynamic_depth=ds.depth + ds.XE))
    with pytest.raises(ValueError, match=r"\[-1, 0\]"):
        helpers._set_dynamic_depth(model, "sigma")
    with pytest.raises(ValueError, match="sigma"):
        helpers._set_dynamic_depth(model.drop_vars("sigma"), "sigma")


def test_sigma_from_in_memory_store(tmp_path):
    """The sigma preparation on a plain zarr store, without icechunk."""
    path = str(tmp_path / "mars.zarr")
    _mars_like().to_zarr(path, mode="w", zarr_format=3)
    model = helpers.load_model(
        uri=path,
        tag_log=_tag(_mars_like().time),
        time_slice=PERIOD,
        bbox=BBOX,
        chunk_time=1,
        vertical_coordinate="sigma",
    )
    _check_sigma_model(model)
    # auto-detection from the CF attribute
    auto = helpers.load_model(
        uri=path,
        tag_log=_tag(_mars_like().time),
        time_slice=PERIOD,
        bbox=BBOX,
    )
    assert auto.attrs["vertical_coordinate"] == "sigma"


def test_zarr_uri_unchanged(tmp_path):
    ds = xr.Dataset(
        {
            "thetao": (("time", "depth", "lat", "lon"), np.full((3, 3, 2, 2), 14.0)),
            "zos": (("time", "lat", "lon"), np.full((3, 2, 2), 0.2)),
            "deptho": (("lat", "lon"), [[100.0, np.nan], [100.0, 100.0]]),
        },
        coords={
            "time": np.array(
                ["2021-06-01", "2021-06-02", "2021-06-03"], dtype="datetime64[ns]"
            ),
            "depth": [0.5, 10.0, 30.0],
            "lat": [48.025, 48.05],
            "lon": [-4.999, -4.971],
        },
    )
    ds["thetao"].attrs["units"] = "degree_Celsius"
    path = str(tmp_path / "plain.zarr")
    ds.to_zarr(path, mode="w", zarr_format=3)
    model = helpers.load_model(
        uri=path, tag_log=_tag(ds.time), time_slice=PERIOD, bbox=BBOX
    )
    assert set(model.data_vars) == {
        "TEMP",
        "XE",
        "H0",
        "dynamic_depth",
        "dynamic_bathymetry",
    }
    assert "vertical_coordinate" not in model.attrs
    assert model.sizes["depth"] == 2  # max_depth selection still applies
    np.testing.assert_allclose(
        model.dynamic_depth.isel(time=0, lat=0, lon=0), [0.7, 10.2]
    )
    with pytest.raises(ValueError, match="only for Icechunk"):
        helpers.load_model(
            uri=path, tag_log=_tag(ds.time), time_slice=PERIOD, bbox=BBOX, branch="x"
        )


def test_icechunk_missing_dependency(monkeypatch, tmp_path):
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "icechunk":
            raise ImportError("no icechunk")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(ImportError, match=r"pangeo-fish\[icechunk\]"):
        helpers.load_model(
            uri=str(tmp_path / "x.icechunk"),
            tag_log=_tag(_mars_like().time),
            time_slice=PERIOD,
            bbox=BBOX,
        )


@pytest.fixture
def repo_path(tmp_path):
    icechunk = pytest.importorskip("icechunk")
    path = str(tmp_path / "mars3d-subset")
    repo = icechunk.Repository.create(icechunk.local_filesystem_storage(path))
    session = repo.writable_session("main")
    _mars_like().to_zarr(session.store, mode="w", zarr_format=3, consolidated=False)
    session.commit("synthetic MARS3D-like subset")
    return path, repo


def test_load_model_icechunk_sigma(repo_path):
    path, _ = repo_path
    time = _mars_like().time
    # detected from the repository layout; sigma chosen explicitly
    model = helpers.load_model(
        uri=path,
        tag_log=_tag(time),
        time_slice=PERIOD,
        bbox=BBOX,
        chunk_time=1,
        vertical_coordinate="sigma",
    )
    _check_sigma_model(model)
    assert model.chunks["time"] == (1, 1, 1)
    # explicit format, and the CF attribute alone selects sigma
    auto = helpers.load_model(
        uri=path,
        uri_format="icechunk",
        tag_log=_tag(time),
        time_slice=PERIOD,
        bbox=BBOX,
    )
    xr.testing.assert_allclose(auto.dynamic_depth, model.dynamic_depth)

    diff, _ = helpers.compute_diff(
        reference_model=model,
        tag_log=_tag(time),
        relative_depth_threshold=0,
        chunk_time=1,
        time_label="start",
    )
    assert diff["diff"].dims == ("time", "lat", "lon")
    values = diff["diff"].compute()
    assert values.notnull().any().item()
    assert values.isel(lat=0, lon=1).isnull().all().item()  # land


def test_icechunk_versions(repo_path):
    icechunk = pytest.importorskip("icechunk")
    path, repo = repo_path
    first = repo.lookup_branch("main")
    repo.create_tag("v1", first)
    session = repo.writable_session("main")
    changed = _mars_like().assign(XE=lambda ds: ds.XE + 1.0)
    changed.to_zarr(session.store, mode="w", zarr_format=3, consolidated=False)
    session.commit("raise the sea level")
    repo.create_branch("dev", first)
    time = _mars_like().time

    def surface_xe(**kwargs):
        model = helpers.load_model(
            uri=path,
            uri_format="icechunk",
            tag_log=_tag(time),
            time_slice=PERIOD,
            bbox=BBOX,
            **kwargs,
        )
        return float(model["XE"].isel(time=0, lat=1, lon=1))

    assert surface_xe() == pytest.approx(1.5)
    assert surface_xe(tag="v1") == pytest.approx(0.5)
    assert surface_xe(snapshot_id=first) == pytest.approx(0.5)
    assert surface_xe(branch="dev") == pytest.approx(0.5)
    with pytest.raises(ValueError, match="at most one"):
        surface_xe(tag="v1", branch="dev")
    assert icechunk is not None


def test_icechunk_s3_options():
    icechunk = pytest.importorskip("icechunk")
    storage = helpers._icechunk_storage(
        "s3://bucket/some/prefix",
        {"anon": True, "client_kwargs": {"endpoint_url": "https://s3.example.org"}},
    )
    assert isinstance(storage, icechunk.Storage)
    with pytest.raises(ValueError, match="local path or an s3"):
        helpers._icechunk_storage("ftp://host/x")
