"""Time series are one chunk along time, maps keep ``time_chunk`` (one step)."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import zarr

from pangeo_fish import runstore, storage

N_TIME = 30


def _chunks(path, name):
    return zarr.open_array(str(path / name)).metadata.chunk_grid.chunk_shape


def _dataset(n_time=N_TIME, level=2):
    nside = 2**level
    cell_ids = np.arange(12 * nside**2, dtype="uint64")[::3]
    time = pd.date_range("2024-01-01", periods=n_time, freq="1h")
    rng = np.random.default_rng(0)
    ds = xr.Dataset(
        {
            "pdf": (("time", "cells"), rng.random((n_time, cell_ids.size))),
            "filled_leaves": ("time", np.arange(n_time)),
            "model_time": ("time", np.arange(n_time, dtype="float64")),
            "mask": ("cells", rng.random(cell_ids.size)),
        },
        coords={"cell_ids": ("cells", cell_ids), "time": time},
    )
    ds = ds.assign_coords(
        time_bnds=(("time", "bounds"), np.stack([time, time + pd.Timedelta("1h")], 1))
    )
    ds["cell_ids"].attrs.update(
        grid_name="healpix", level=level, indexing_scheme="nested", ellipsoid="WGS84"
    )
    return ds


def test_healpix_writer_series_one_chunk_maps_one_step(tmp_path):
    path = tmp_path / "s.zarr"
    ds = _dataset()
    storage.write_healpix_zarr(ds, path)
    assert _chunks(path, "pdf")[0] == 1
    assert _chunks(path, "filled_leaves") == (N_TIME,)
    assert _chunks(path, "model_time") == (N_TIME,)
    assert _chunks(path, "time_bnds") == (N_TIME, 2)
    back = xr.open_zarr(path, consolidated=True).load()
    np.testing.assert_array_equal(back.filled_leaves, ds.filled_leaves)
    np.testing.assert_array_equal(back.pdf, ds.pdf)


def test_time_chunk_still_applies_to_maps(tmp_path):
    path = tmp_path / "s.zarr"
    storage.write_healpix_zarr(_dataset(), path, time_chunk=4)
    assert _chunks(path, "pdf")[0] == 4
    assert _chunks(path, "filled_leaves") == (N_TIME,)


def test_series_bounded_by_target_chunk_bytes(tmp_path):
    path = tmp_path / "s.zarr"
    ds = _dataset()
    prepared = storage.prepare_dggs_zarr(ds, target_chunk_bytes=80)
    # 30 int64 values are 240 bytes: three equal chunks of 10
    assert prepared["filled_leaves"].chunks == ((10, 10, 10),)
    storage.write_healpix_zarr(ds, path, target_chunk_bytes=80)
    assert _chunks(path, "filled_leaves") == (10,)


def test_plain_writer(tmp_path):
    path = tmp_path / "p.zarr"
    time = pd.date_range("2024-01-01", periods=N_TIME, freq="1h")
    ds = xr.Dataset(
        {
            "diff": (("time", "lat", "lon"), np.ones((N_TIME, 20, 30))),
            "series": ("time", np.arange(N_TIME, dtype="float64")),
            "window": (("time", "bounds"), np.ones((N_TIME, 2))),
        },
        coords={"time": time},
    )
    storage.write_plain_zarr(ds, path)
    assert _chunks(path, "diff") == (1, 20, 30)
    assert _chunks(path, "series") == (N_TIME,)
    assert _chunks(path, "window") == (N_TIME, 2)
    back = xr.open_zarr(path).load()
    np.testing.assert_array_equal(back.series, ds.series)


@pytest.mark.parametrize("step", [1, 4, 7, 30])
def test_time_blocks_series_whole_maps_aligned(tmp_path, step):
    path = tmp_path / "b.zarr"
    ds = storage.with_dggs_metadata(_dataset())
    storage.write_time_blocks(ds, path, step=step)
    assert _chunks(path, "filled_leaves") == (N_TIME,)
    assert _chunks(path, "pdf")[0] == 1
    back = xr.open_zarr(path, consolidated=False).load()
    np.testing.assert_array_equal(back.filled_leaves, ds.filled_leaves)
    np.testing.assert_array_equal(back.pdf, ds.pdf)
    np.testing.assert_array_equal(back.time, ds.time)


def test_append_along_time_to_one_chunk_series(tmp_path):
    path = tmp_path / "s.zarr"
    ds = _dataset().drop_vars("time_bnds")
    storage.write_healpix_zarr(ds, path, consolidated=False)
    assert _chunks(path, "filled_leaves") == (N_TIME,)
    later = pd.date_range(
        ds.time[-1].values + np.timedelta64(1, "h"), periods=5, freq="h"
    )
    for k in range(2):  # re-open and append again
        extra = ds.isel(time=slice(0, 5)).assign_coords(time=later + k * 5 * later.freq)
        extra.drop_vars("mask").to_zarr(
            path, mode="a", append_dim="time", zarr_format=3, consolidated=False
        )
    back = xr.open_zarr(path, consolidated=False).load()
    assert back.sizes["time"] == N_TIME + 10
    expected = np.concatenate([ds.filled_leaves.values, np.tile(np.arange(5), 2)])
    np.testing.assert_array_equal(back.filled_leaves, expected)
    assert back.time.to_index().is_monotonic_increasing


def test_runstore_write_step_and_tracks(tmp_path):
    mpd = pytest.importorskip("movingpandas")
    import geopandas as gpd

    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    ds = _dataset()
    runstore.write_step(ds.rename(pdf="states"), run, "states")
    gdf = gpd.GeoDataFrame(
        {"time": ds.time.to_index()[:20]},
        geometry=gpd.points_from_xy(np.linspace(1, 2, 20), np.linspace(40, 41, 20)),
        crs="EPSG:4326",
    ).set_index("time")
    runstore.write_tracks(mpd.TrajectoryCollection([mpd.Trajectory(gdf, "mean")]), run)
    root = tmp_path / "p.zarr" / "T" / "e"
    assert _chunks(root, "states")[0] == 1
    assert _chunks(root, "filled_leaves") == (N_TIME,)
    for name in ("longitude", "latitude"):
        assert _chunks(root / "tracks" / "mean", name) == (N_TIME,)
    back = runstore.read_tracks(["mean"], run)
    assert len(back.trajectories[0].df) == 20


def test_runstore_model_grid_source(tmp_path):
    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    runstore.write_step(_dataset().drop_vars("time_bnds"), run, "states")
    time = pd.date_range("2024-01-01", periods=N_TIME, freq="1h")
    model = xr.Dataset(
        {"diff": (("time", "lat", "lon"), np.ones((N_TIME, 20, 30)))},
        coords={"time": time, "lat": np.arange(20.0), "lon": np.arange(30.0)},
    )
    runstore.write_source(model, run, "model_grid")
    grid = tmp_path / "p.zarr" / "T" / "e" / "model_grid"
    assert _chunks(grid, "diff")[0] == 1
    assert _chunks(grid, "model_grid_time") == (N_TIME,)


@pytest.mark.parametrize(
    "writer", [storage.write_healpix_zarr, storage.write_plain_zarr]
)
def test_write_empty_time_series(tmp_path, writer):
    path = tmp_path / "empty.zarr"
    ds = _dataset().isel(time=slice(0, 0))
    writer(ds, path)
    with xr.open_zarr(path) as back:
        xr.testing.assert_equal(back["filled_leaves"], ds["filled_leaves"])
        xr.testing.assert_equal(back["time_bnds"], ds["time_bnds"])


def test_time_blocks_evaluate_map_coordinates_once(tmp_path):
    import dask.array as da
    from dask import delayed

    path = tmp_path / "b.zarr"
    ds = storage.with_dggs_metadata(_dataset(n_time=4))
    calls = []

    @delayed
    def read_row(i):
        calls.append(i)
        return np.full((1, ds.sizes["cells"]), i, dtype=float)

    values = da.concatenate(
        [
            da.from_delayed(read_row(i), shape=(1, ds.sizes["cells"]), dtype=float)
            for i in range(ds.sizes["time"])
        ]
    )
    ds = ds.assign_coords(aux_map=(("time", "cells"), values))
    storage.write_time_blocks(ds, path, step=1)
    assert calls == list(range(4))
    with xr.open_zarr(path, consolidated=False) as back:
        assert "aux_map" in back.coords
        np.testing.assert_array_equal(
            back["aux_map"].isel(cells=0).values, np.arange(4)
        )
        np.testing.assert_array_equal(back["time_bnds"], ds["time_bnds"])


def test_rechunk_time_series_of_an_old_store(tmp_path):
    path = tmp_path / "old.zarr"
    ds = _dataset().drop_vars("time_bnds")
    # a store as written before the fix: one chunk per step for everything
    ds.chunk({"time": 1, "cells": -1}).pipe(storage.with_dggs_metadata).to_zarr(
        path, mode="w", zarr_format=3, consolidated=False
    )
    assert _chunks(path, "filled_leaves") == (1,)
    before = xr.open_zarr(path, consolidated=False).load()

    done = storage.rechunk_time_series(path)

    assert sorted(done) == ["filled_leaves", "model_time"]
    assert _chunks(path, "filled_leaves") == (N_TIME,)
    assert _chunks(path, "model_time") == (N_TIME,)
    assert _chunks(path, "pdf")[0] == 1  # maps untouched
    after = xr.open_zarr(path, consolidated=True).load()
    xr.testing.assert_identical(after, before)
    assert storage.rechunk_time_series(path) == []  # nothing left to do


def test_rechunk_time_series_of_a_run(tmp_path):
    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    ds = _dataset().drop_vars("time_bnds")
    runstore.write_step(ds.rename(pdf="states"), run, "states")
    root = tmp_path / "p.zarr" / "T" / "e"
    # make the series old-style
    import shutil

    shutil.rmtree(root / "filled_leaves")
    ds[["filled_leaves"]].chunk({"time": 1}).to_zarr(
        tmp_path / "p.zarr", group="T/e", mode="a", zarr_format=3, consolidated=False
    )
    assert _chunks(root, "filled_leaves") == (1,)
    storage.rechunk_time_series(tmp_path / "p.zarr", group="T/e")
    assert _chunks(root, "filled_leaves") == (N_TIME,)
    back = runstore.open_run(run)
    np.testing.assert_array_equal(back.filled_leaves, ds.filled_leaves)


def test_target_chunk_bytes_reaches_write_time_blocks(tmp_path):
    path = tmp_path / "b.zarr"
    ds = storage.with_dggs_metadata(_dataset())
    storage.write_time_blocks(ds, path, step=5, target_chunk_bytes=80)
    assert _chunks(path, "filled_leaves") == (10,)
