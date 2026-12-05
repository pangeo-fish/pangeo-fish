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
    with pytest.raises(ValueError, match="in \\[-1, 0\\]"):
        _load(
            tmp_path,
            _model(values, ("level", "lat", "lon")),
            vertical_coordinate="sigma",
        )


def test_per_column_sigma_auto_detected(tmp_path):
    model = _load(tmp_path, _model(_sigma_3d(), ("level", "lat", "lon")))
    assert model.attrs["vertical_coordinate"] == "sigma"
