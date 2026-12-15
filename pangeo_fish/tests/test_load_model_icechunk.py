import math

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
    assert model["mask"].dims == ("lat", "lon")
    np.testing.assert_array_equal(model["mask"].values, [[1, 0], [1, 1]])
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
    with pytest.raises(ValueError, match="local path, an s3"):
        helpers._icechunk_storage("ftp://host/x")


def test_icechunk_http_storage():
    icechunk = pytest.importorskip("icechunk")
    if not hasattr(icechunk, "http_storage"):
        pytest.skip("icechunk without http_storage")
    storage = helpers._icechunk_storage(
        "https://data.example.org/models/x.icechunk/", {"headers": {"X-Test": "1"}}
    )
    assert isinstance(storage, icechunk.Storage)
    with pytest.raises(ValueError, match="Only ``headers``"):
        helpers._icechunk_storage("https://data.example.org/x.icechunk", {"anon": True})


@pytest.fixture
def virtual_repo(tmp_path):
    """A repository whose TEMP chunk is a reference to a file (Icechunk >= 2.4).

    The container ``data`` is recorded with an HTTPS prefix that does not resolve;
    the chunk is read from the local copy through ``virtual_chunks``.
    """
    icechunk = pytest.importorskip("icechunk")
    import asyncio

    import zarr
    from zarr.core.buffer import default_buffer_prototype

    try:
        container = icechunk.VirtualChunkContainer(
            "https://data.invalid/models/", icechunk.http_store(), name="data"
        )
    except TypeError:
        pytest.skip("icechunk without named virtual chunk containers")
    config = icechunk.RepositoryConfig.default()
    config.set_virtual_chunk_container(container)
    path = str(tmp_path / "virtual.icechunk")
    repo = icechunk.Repository.create(
        icechunk.local_filesystem_storage(path), config=config
    )
    session = repo.writable_session("main")
    _mars_like().to_zarr(session.store, mode="w", zarr_format=3, consolidated=False)
    store = session.store

    async def chunk_keys():
        return [k async for k in store.list_prefix("TEMP") if "/c/" in k]

    files = tmp_path / "files"
    (files / "2021").mkdir(parents=True)
    keys = asyncio.run(chunk_keys())
    assert keys
    for number, key in enumerate(keys):
        raw = asyncio.run(store.get(key, prototype=default_buffer_prototype()))
        raw = raw.to_bytes()
        name = f"2021/temp_{number}.bin"
        (files / name).write_bytes(b"head" + raw)  # offset 4
        store.set_virtual_ref(
            key,
            f"vcc://data/{name}",
            offset=4,
            length=len(raw),
            validate_container=False,
        )
    session.commit("TEMP as references to files")
    assert zarr is not None
    return path, files


def test_load_model_icechunk_virtual_chunks(virtual_repo, repo_path):
    # replacing the containers at opening needs Icechunk >= 2.4 (see load_model)
    icechunk = pytest.importorskip("icechunk", minversion="2.4")
    path, files = virtual_repo
    time = _mars_like().time
    kwargs = dict(tag_log=_tag(time), time_slice=PERIOD, bbox=BBOX)
    model = helpers.load_model(uri=path, virtual_chunks={"data": str(files)}, **kwargs)
    expected = helpers.load_model(uri=repo_path[0], uri_format="icechunk", **kwargs)
    xr.testing.assert_identical(model.TEMP.compute(), expected.TEMP.compute())
    _check_sigma_model(model)

    # the replacement is not written to the repository
    storage = icechunk.local_filesystem_storage(path)
    stored = icechunk.Repository.fetch_config(storage).virtual_chunk_containers
    assert list(stored) == ["https://data.invalid/models/"]

    # nothing is authorized unless named; None keeps the recorded HTTP(S) prefix
    assert helpers._virtual_chunk_access(icechunk, storage) == (None, {})
    config, auth = helpers._virtual_chunk_access(icechunk, storage, {"data": None})
    assert config is None
    assert list(auth) == ["https://data.invalid/models/"]
    unauthorized = helpers.load_model(uri=path, **kwargs)
    with pytest.raises(Exception, match="authorize"):
        unauthorized.TEMP.compute()
    config, auth = helpers._virtual_chunk_access(
        icechunk, storage, {"data": "https://mirror.example.org/m"}
    )
    assert list(auth) == ["https://mirror.example.org/m/"]
    assert list(config.virtual_chunk_containers) == ["https://mirror.example.org/m/"]

    with pytest.raises(ValueError, match="named containers are \\['data'\\]"):
        helpers.load_model(uri=path, virtual_chunks={"marc": str(files)}, **kwargs)
    with pytest.raises(ValueError, match="None, a local directory or an http"):
        helpers.load_model(uri=path, virtual_chunks={"data": "s3://b/p"}, **kwargs)


@pytest.mark.parametrize("old", ["1.1.0", "2.3.2"])
def test_virtual_chunks_need_icechunk_2_4(monkeypatch, old):
    icechunk = pytest.importorskip("icechunk")
    monkeypatch.setattr(icechunk, "__version__", old)
    storage = icechunk.in_memory_storage()
    with pytest.raises(ImportError, match=f"icechunk >= 2.4.*{old}"):
        helpers._virtual_chunk_access(icechunk, storage, {"data": None})
    # nothing named: no version needed
    assert helpers._virtual_chunk_access(icechunk, storage) == (None, {})


def test_virtual_chunks_only_for_icechunk(tmp_path):
    with pytest.raises(ValueError, match="only for Icechunk"):
        helpers.load_model(
            uri=str(tmp_path / "x.zarr"),
            tag_log=_tag(_mars_like().time),
            time_slice=PERIOD,
            bbox=BBOX,
            virtual_chunks={"data": str(tmp_path)},
        )


# --- native MARS3D layout: ocean_s_coordinate, nj/ni, 2-D separable lat/lon -------

S_MID = np.array([-0.875, -0.625, -0.375, -0.125])  # mid layers, seabed first
THETA = 6.0
HC = np.array([[5.0, 5.0, 5.0], [5.0, 5.0, 5.0]])
H0_NATIVE = np.array([[20.0, 40.0, np.nan], [100.0, 0.5, 60.0]])  # (nj, ni)
ETA = np.array([[1.0, -0.5, 0.0], [2.0, -1.0, 0.3]])  # dry cell: H0 + eta <= 0
FILL = 1.7e38


def _c_hand(s, a, b):
    """CF C(s), written with ``math`` (independent of the library)."""
    return (1 - b) * math.sinh(a * s) / math.sinh(a) + b * (
        math.tanh(a * (s + 0.5)) / (2 * math.tanh(0.5 * a)) - 0.5
    )


def _depth_hand(s, eta, h0, hc, a, b, c=None):
    """Depth below the surface with the CF ocean_s_coordinate formula."""
    c = _c_hand(s, a, b) if c is None else c
    z = eta * (1 + s) + hc * s + (h0 - hc) * c
    return eta - z


def _native(*, b=0.0, csu=True, theta=True, standard_name="ocean_s_coordinate"):
    nj, ni = 2, 3
    lat1 = np.array([51.0, 51.0225])
    lon1 = np.array([2.0, 2.0335, 2.067])
    lat2d = np.repeat(lat1[:, None], ni, axis=1)
    lon2d = np.repeat(lon1[None, :], nj, axis=0)
    lat2d[0, 0] = FILL  # a fill value in the coordinates is ignored
    time = np.array(["2025-06-01T12:00", "2025-06-01T13:00"], dtype="datetime64[ns]")
    terms = "s: level eta: XE depth: H0 a: theta b: b depth_c: hc"
    temp = np.full((2, 4, nj, ni), 12.0)
    temp[:, :, 0, 2] = np.nan  # land
    data_vars = {
        "TEMP": (("time", "level", "nj", "ni"), temp, {"units": "degrees_Celsius"}),
        "XE": (("time", "nj", "ni"), np.stack([ETA, ETA])),
        "H0": (("nj", "ni"), H0_NATIVE),
        "hc": (("nj", "ni"), HC),
        "b": ((), b),
        "latitude": (("nj", "ni"), lat2d, {"_FillValue": FILL}),
        "longitude": (("nj", "ni"), lon2d, {"_FillValue": FILL}),
    }
    if theta:
        data_vars["theta"] = ((), THETA)
    if csu:
        data_vars["Csu_sig"] = (
            "level",
            [_c_hand(s, THETA, b) for s in S_MID],
            {"standard_name": "ocean_s_coordinate_function_at_midlayer"},
        )
    attrs = {"positive": "up", "formula_terms": terms}
    if standard_name:
        attrs["standard_name"] = standard_name
    return xr.Dataset(
        data_vars,
        coords={"time": time, "level": ("level", S_MID.astype("float32"), attrs)},
    )


def _load_native(tmp_path, ds, **kwargs):
    path = str(tmp_path / "native.zarr")
    ds.to_zarr(path, mode="w", zarr_format=3)
    bbox = {"latitude": [50.9, 51.1], "longitude": [1.9, 2.2], "max_depth": 20}
    tag = xr.Dataset({"temperature": ("time", [12.0, 12.0])}, coords={"time": ds.time})
    return helpers.load_model(
        uri=path,
        tag_log=tag,
        time_slice=slice("2025-06-01T12:00", "2025-06-01T13:00"),
        bbox=bbox,
        time_label="start",
        **kwargs,
    )


def _expected_native(c_values=None, b=0.0):
    out = np.full((4, 2, 3), np.nan)
    for k, s in enumerate(S_MID[::-1]):  # surface first
        for j in range(2):
            for i in range(3):
                h0, eta = H0_NATIVE[j, i], ETA[j, i]
                if np.isnan(h0):
                    continue
                if h0 + eta <= 0:
                    out[k, j, i] = 0.0
                    continue
                c = None if c_values is None else c_values[::-1][k]
                out[k, j, i] = _depth_hand(s, eta, h0, HC[j, i], THETA, b, c)
    return out


@pytest.mark.parametrize("csu", [True, False])
@pytest.mark.parametrize("b", [0.0, 0.3])
def test_s_coordinate_cf_formula(tmp_path, csu, b):
    model = _load_native(tmp_path, _native(b=b, csu=csu))
    assert model.attrs["vertical_coordinate"] == "sigma"
    # (depth, time, lat, lon) is the order of the other model paths
    assert model["dynamic_depth"].dims == ("depth", "time", "lat", "lon")
    assert model["mask"].dims == ("lat", "lon")
    dyn = model["dynamic_depth"].isel(time=0).transpose("depth", "lat", "lon")
    np.testing.assert_allclose(dyn.values, _expected_native(b=b), atol=1e-9)
    # levels go down from the surface
    assert bool((dyn.diff("depth").fillna(0) >= 0).all())
    # the CF formula differs from the plain sigma rule (hc and C are not linear)
    plain = (-model["sigma"]) * (model["H0"] + model["XE"]).clip(min=0)
    assert (
        float(abs(plain.isel(time=0) - dyn.transpose(*plain.isel(time=0).dims)).max())
        > 0.01
    )


def test_s_coordinate_uses_the_function_variable(tmp_path):
    ds = _native()
    ds["Csu_sig"] = ds["Csu_sig"] * 0.5  # not the CF law: the variable wins
    model = _load_native(tmp_path, ds)
    dyn = model["dynamic_depth"].isel(time=0).transpose("depth", "lat", "lon")
    c = np.array([_c_hand(s, THETA, 0.0) * 0.5 for s in S_MID])
    np.testing.assert_allclose(dyn.values, _expected_native(c_values=c), atol=1e-9)


def test_s_coordinate_terms_from_formula_terms(tmp_path):
    ds = _native(csu=False).rename(theta="my_a", hc="my_hc")
    ds["level"].attrs[
        "formula_terms"
    ] = "s: level eta: XE depth: H0 a: my_a b: b depth_c: my_hc"
    model = _load_native(tmp_path, ds)
    dyn = model["dynamic_depth"].isel(time=0).transpose("depth", "lat", "lon")
    np.testing.assert_allclose(dyn.values, _expected_native(), atol=1e-9)


def test_s_coordinate_missing_terms_warns(tmp_path):
    with pytest.warns(UserWarning, match="plain sigma rule"):
        model = _load_native(tmp_path, _native(csu=False, theta=False))
    plain = (-model["sigma"]) * (model["H0"] + model["XE"]).clip(min=0)
    np.testing.assert_allclose(
        model["dynamic_depth"].transpose(*plain.dims).values,
        plain.fillna(np.nan).values,
    )


def test_native_layout(tmp_path):
    model = _load_native(tmp_path, _native())
    assert model.sizes == {"time": 2, "depth": 4, "lat": 2, "lon": 3}
    np.testing.assert_allclose(model["lat"].values, [51.0, 51.0225])
    np.testing.assert_allclose(model["lon"].values, [2.0, 2.0335, 2.067])
    assert model.latitude.dims == ("lat", "lon")
    assert float(model["latitude"].isnull().sum()) == 0
    np.testing.assert_array_equal(model["mask"].values, [[1, 1, 0], [1, 1, 1]])
    assert bool(model["H0"].isnull().values[0, 2])
    # levels sorted from the surface; depth holds -sigma
    np.testing.assert_allclose(model["sigma"].values, [-0.125, -0.375, -0.625, -0.875])
    np.testing.assert_allclose(model["depth"].values, [0.125, 0.375, 0.625, 0.875])
    # the function variable follows the sort
    np.testing.assert_allclose(
        model["Csu_sig"].values, [_c_hand(s, THETA, 0.0) for s in S_MID[::-1]]
    )


def test_auto_detection_needs_the_standard_name(tmp_path):
    ds = _native(standard_name=None)
    with pytest.raises(ValueError, match="no ``depth`` dimension"):
        _load_native(tmp_path, ds)
    # asking for sigma explicitly works with values in [-1, 0] (plain rule)
    model = _load_native(tmp_path, ds, vertical_coordinate="sigma")
    assert model.attrs["vertical_coordinate"] == "sigma"


def test_sigma_requested_without_coordinate(tmp_path):
    ds = _native().rename(level="depth")
    ds["depth"].attrs.clear()
    ds = ds.assign_coords(depth=[5.0, 10.0, 20.0, 30.0])
    with pytest.raises(ValueError, match="none was found"):
        _load_native(tmp_path, ds, vertical_coordinate="sigma")


def test_regular_grid_from_2d_lat_lon():
    ds = _native()
    out = helpers.regular_grid_from_2d_lat_lon(ds)
    assert out["lat"].dims == ("lat",) and out["lon"].dims == ("lon",)
    assert out["XE"].dims == ("time", "lat", "lon")
    assert "latitude" not in out.variables
    # unchanged when the coordinates are already 1-D
    assert helpers.regular_grid_from_2d_lat_lon(out) is out
    # decreasing latitude is sorted
    flipped = helpers.regular_grid_from_2d_lat_lon(ds.isel(nj=slice(None, None, -1)))
    np.testing.assert_allclose(flipped["lat"].values, [51.0, 51.0225])
    np.testing.assert_allclose(flipped["H0"].values, H0_NATIVE)


def test_non_separable_grid_is_refused(tmp_path):
    ds = _native().load()
    ds["longitude"] = ds["longitude"] + 0.01 * xr.DataArray(
        np.arange(2.0), dims="nj"
    )  # rotated grid: longitude depends on nj
    with pytest.raises(ValueError, match="not separable"):
        helpers.regular_grid_from_2d_lat_lon(ds)
    ds = _native().load()
    ds["latitude"] = ds["latitude"] + 0.01 * xr.DataArray(np.arange(3.0), dims="ni")
    with pytest.raises(ValueError, match="not separable"):
        helpers.regular_grid_from_2d_lat_lon(ds)


def test_sigma_masks_land_and_keeps_cells_that_wet_after_first_step(tmp_path):
    ds = _mars_like().copy(deep=True)
    ds["H0"].values[0, 1] = 50.0  # finite elevation in a cell with no temperature
    ds["TEMP"].values[0, :, 1, 0] = np.nan  # first time step only
    path = str(tmp_path / "wet-dry.zarr")
    ds.to_zarr(path, mode="w", zarr_format=3)

    model = helpers.load_model(uri=path, tag_log=None, time_slice=PERIOD, bbox=BBOX)

    np.testing.assert_array_equal(model["mask"].values, [[1, 0], [1, 1]])
    assert model["dynamic_depth"].isel(lat=0, lon=1).isnull().all().compute().item()
    assert model["H0"].isel(lat=1, lon=0).compute().item() == 40.0

    first_day = helpers.load_model(
        uri=path,
        tag_log=None,
        time_slice=slice("2021-06-01T00:00", "2021-06-01T23:59"),
        bbox=BBOX,
        time_label="start",
    )
    np.testing.assert_array_equal(first_day["mask"].values, [[1, 0], [0, 1]])


def test_sigma_cannot_be_overridden_by_fixed_depth(tmp_path):
    with pytest.raises(ValueError, match="requires.*sigma"):
        _load_native(tmp_path, _native(), vertical_coordinate="geopotential")


def test_s_coordinate_zero_stretching(tmp_path):
    ds = _native(csu=False, b=0.3).assign(theta=0.0)
    ds["XE"].values[0, 0, 0] = np.nan
    model = _load_native(tmp_path, ds)

    assert (
        model["dynamic_depth"]
        .isel(time=0, lat=0, lon=0)
        .isnull()
        .all()
        .compute()
        .item()
    )
    expected = (-model["sigma"]) * model["dynamic_bathymetry"].clip(min=0)
    xr.testing.assert_allclose(
        model["dynamic_depth"], expected.transpose(*model["dynamic_depth"].dims)
    )


def test_explicit_zarr_format_overrides_reference_suffix(tmp_path):
    path = tmp_path / "model.json"
    _mars_like().to_zarr(path, mode="w", zarr_format=3)

    model = helpers.load_model(
        uri=path,
        uri_format="zarr",
        tag_log=None,
        time_slice=PERIOD,
        bbox=BBOX,
        vertical_coordinate="sigma",
    )

    _check_sigma_model(model)


def test_sigma_detection_uses_temperature_dimension(tmp_path):
    ds = _mars_like().rename(level="depth")
    ds = ds.assign_coords(depth=[0.0, 1.0, 5.0, 30.0])
    ds["unrelated_sigma"] = (
        "other_levels",
        [-1.0, 0.0],
        {
            "standard_name": "ocean_sigma_coordinate",
        },
    )
    path = str(tmp_path / "other-sigma.zarr")
    ds.to_zarr(path, mode="w", zarr_format=3)

    model = helpers.load_model(uri=path, tag_log=None, time_slice=PERIOD, bbox=BBOX)

    assert "vertical_coordinate" not in model.attrs
    np.testing.assert_array_equal(model["depth"].values, [0.0, 1.0, 5.0])


def _hourly_store(tmp_path):
    """An hourly model without time_bnds (a MARS3D-like store)."""
    time = np.array(
        ["2021-06-01T00:00", "2021-06-01T01:00", "2021-06-01T02:00"],
        dtype="datetime64[ns]",
    )
    ds = _mars_like().assign_coords(time=time)
    path = str(tmp_path / "hourly.zarr")
    ds.to_zarr(path, mode="w", zarr_format=3)
    return path, time


def test_explicit_time_label_is_recorded_for_compute_diff(tmp_path):
    """compute_diff calls hmm_time_steps(model, time_label="auto"): the label given to
    load_model must reach it through the attributes, or the run stops there."""
    from pangeo_fish.time_steps import TimeStepError, hmm_time_steps

    path, time = _hourly_store(tmp_path)
    kwargs = dict(
        uri=path,
        tag_log=_tag(time),
        time_slice=slice("2021-06-01T00:00", "2021-06-01T02:00"),
        bbox=BBOX,
    )
    model = helpers.load_model(time_label="center", **kwargs)
    assert model.attrs["time_label"] == "center"
    steps = hmm_time_steps(model, hmm_time_step="1h")  # as compute_diff does
    assert steps.attrs["model_time_label"] == "center"
    np.testing.assert_array_equal(
        steps["time_bnds"].values[0],
        np.array(["2021-05-31T23:30", "2021-06-01T00:30"], dtype="datetime64[ns]"),
    )
    # without a label nothing is recorded and the convention is still unknown
    unknown = helpers.load_model(**kwargs)
    assert "time_label" not in unknown.attrs
    with pytest.raises(TimeStepError, match="cannot be determined"):
        hmm_time_steps(unknown)


def test_time_label_typo_is_refused(tmp_path):
    path, time = _hourly_store(tmp_path)
    with pytest.raises(ValueError, match="time_label must be"):
        helpers.load_model(
            uri=path,
            tag_log=_tag(time),
            time_slice=slice("2021-06-01T00:00", "2021-06-01T02:00"),
            bbox=BBOX,
            time_label="centre",
        )
