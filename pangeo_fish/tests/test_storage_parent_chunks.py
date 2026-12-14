"""Grid4Earth parent-cell chunks of fixed-level nested HEALPix stores (issue #415)."""

import healpix_geo
import numpy as np
import pandas as pd
import pytest
import xarray as xr
import zarr

from pangeo_fish import runstore, storage

LEVEL = 8
N_TIME = 6
#: Tina's default (2026-12-06): parent cells 9 levels up, 4**9 cells per chunk
REAL_DEPTH = 9
#: the small test grids (8334 cells) get parent cells 3 levels up (64 cells)
SHALLOW = 3


@pytest.fixture(autouse=True)
def _shallow(monkeypatch):
    assert storage.DEFAULT_CHUNK_DEPTH == REAL_DEPTH
    monkeypatch.setattr(storage, "DEFAULT_CHUNK_DEPTH", SHALLOW)


def _chunks(path, name):
    return zarr.open_array(str(path / name)).metadata.chunk_grid.chunk_shape


def _regional(level=LEVEL, n_time=N_TIME, step=3):
    """A sparse regional grid (every ``step``-th cell of a range of nested ids)."""
    cell_ids = np.arange(5000, 30000, step, dtype="uint64")
    n = cell_ids.size
    time = pd.date_range("2024-01-01", periods=n_time, freq="1h")
    rng = np.random.default_rng(0)
    pdf = rng.random((n_time, n))
    pdf[:, ::7] = 0.0  # zero probabilities are data
    ds = xr.Dataset(
        {
            "pdf": (("time", "cells"), pdf),
            "mask": ("cells", rng.random(n) > 0.3),
            "count": ("cells", np.arange(n, dtype="int64")),
            "depth": ("cells", np.where(np.arange(n) % 11 == 0, np.nan, 1.0)),
            "filled_leaves": ("time", np.arange(n_time)),
        },
        coords={
            "cell_ids": ("cells", cell_ids),
            "time": time,
            "latitude": ("cells", np.linspace(40, 50, n)),
        },
    )
    ds["cell_ids"].attrs.update(
        grid_name="healpix", level=level, indexing_scheme="nested", ellipsoid="WGS84"
    )
    return ds


def test_default_chunk_level(monkeypatch):
    monkeypatch.setattr(storage, "DEFAULT_CHUNK_DEPTH", REAL_DEPTH)
    assert storage.default_chunk_level(12) == 3
    assert storage.default_chunk_level(4) == 0


def test_small_grid_is_one_chunk_without_padding(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DEFAULT_CHUNK_DEPTH", REAL_DEPTH)
    ds = _regional()
    n = ds.sizes["cells"]
    path = tmp_path / "s.zarr"
    storage.write_healpix_zarr(ds, path)
    assert _chunks(path, "pdf") == (1, n)
    assert _chunks(path, "cell_ids") == (n,)
    assert "padding" not in xr.open_zarr(path).variables
    xr.testing.assert_equal(storage.open_healpix_zarr(path).load(), ds)
    # an explicit chunk level gives parent cells whatever the size
    explicit = storage.prepare_dggs_zarr(ds, chunk_level=5)
    assert "padding" in explicit.variables
    assert explicit["pdf"].chunks[1][0] == 4 ** (LEVEL - 5)


@pytest.mark.parametrize("extra", [0, 1])
def test_threshold_counts_the_cells_of_the_grid(tmp_path, monkeypatch, extra):
    """At most 4**9 cells: one chunk; one more cell: parent cells of 4**9 cells."""
    monkeypatch.setattr(storage, "DEFAULT_CHUNK_DEPTH", REAL_DEPTH)
    size = 4**REAL_DEPTH
    level = 11
    # a sparse grid: every other cell, over more than one level-2 parent
    cell_ids = np.arange(size + extra, dtype="uint64") * 2 + 1000
    ds = xr.Dataset(
        {"pdf": (("time", "cells"), np.ones((1, cell_ids.size), dtype="float32"))},
        coords={
            "cell_ids": ("cells", cell_ids),
            "time": pd.date_range("2024-01-01", periods=1),
        },
    )
    ds["cell_ids"].attrs.update(
        grid_name="healpix", level=level, indexing_scheme="nested", ellipsoid="WGS84"
    )
    path = tmp_path / "s.zarr"
    storage.write_healpix_zarr(ds, path)
    raw = xr.open_zarr(path)
    if extra == 0:
        assert _chunks(path, "pdf") == (1, size)
        assert "padding" not in raw.variables
        assert raw.sizes["cells"] == size
    else:
        assert _chunks(path, "pdf") == (1, size)  # 1 MiB in float32
        assert raw["padding"].attrs["chunk_level"] == level - REAL_DEPTH
        parents = np.unique(cell_ids.astype("int64") // size)
        assert raw.sizes["cells"] == parents.size * size
    back = storage.open_healpix_zarr(path).load()
    np.testing.assert_array_equal(back["cell_ids"], cell_ids)
    np.testing.assert_array_equal(back["pdf"], ds["pdf"])


def test_chunks_are_dense_parent_cells(tmp_path):
    path = tmp_path / "s.zarr"
    ds = _regional()
    storage.write_healpix_zarr(ds, path)
    size = 4**storage.DEFAULT_CHUNK_DEPTH
    assert _chunks(path, "pdf") == (1, size)
    for name in ("cell_ids", "padding", "mask", "count", "latitude"):
        assert _chunks(path, name) == (size,)
    raw = xr.open_zarr(path)
    ids = raw["cell_ids"].values.astype("int64")
    assert ids.size % size == 0
    for start in range(0, ids.size, size):
        block = ids[start : start + size]
        parent = block[0] // size
        np.testing.assert_array_equal(block, parent * size + np.arange(size))
    # only the parents that hold a cell of the grid
    expected = np.unique(ds["cell_ids"].values.astype("int64") // size)
    np.testing.assert_array_equal(np.unique(ids // size), expected)
    # Grid4Earth / DGGS v1 group attributes
    attrs = storage.get_group_attrs(path)
    assert attrs["dggs"]["refinement_level"] == LEVEL
    assert attrs["dggs"]["indexing_scheme"] == "nested"
    assert attrs["dggs"]["coordinate"] == "cell_ids"
    assert any(c["name"] == "dggs" for c in attrs["zarr_conventions"])
    assert raw["padding"].attrs["chunk_level"] == LEVEL - storage.DEFAULT_CHUNK_DEPTH


def test_padding_fill_values_seen_by_a_plain_reader(tmp_path):
    path = tmp_path / "s.zarr"
    storage.write_healpix_zarr(_regional(), path)
    raw = xr.open_zarr(path).load()
    added = raw["padding"].values
    assert added.any() and not added.all()
    assert np.isnan(raw["pdf"].values[:, added]).all()
    assert np.isnan(raw["latitude"].values[added]).all()
    assert not raw["mask"].values[added].any()
    assert (raw["count"].values[added] == 0).all()
    assert raw["count"].dtype == np.int64 and raw["mask"].dtype == bool


def test_round_trip_gives_the_written_cells(tmp_path):
    path = tmp_path / "s.zarr"
    ds = _regional()
    storage.write_healpix_zarr(ds, path)
    back = storage.open_healpix_zarr(path).load()
    assert "padding" not in back.variables
    xr.testing.assert_equal(back, ds)
    for name in ds.variables:
        if name != "time":  # the time unit is the reader's (ns or us)
            assert back[name].dtype == ds[name].dtype, name
    # writing what was read gives the same store layout again
    again = tmp_path / "again.zarr"
    storage.write_healpix_zarr(back, again)
    xr.testing.assert_equal(storage.open_healpix_zarr(again).load(), ds)


@pytest.mark.parametrize("chunk_level", [3, 5, LEVEL])
def test_explicit_chunk_level(tmp_path, chunk_level):
    path = tmp_path / "s.zarr"
    ds = _regional()
    storage.write_healpix_zarr(ds, path, chunk_level=chunk_level)
    size = 4 ** (LEVEL - chunk_level)
    assert _chunks(path, "pdf") == (1, size)
    xr.testing.assert_equal(storage.open_healpix_zarr(path).load(), ds)


@pytest.mark.parametrize("value", [-1, LEVEL + 1, 2.5, True, "6"])
def test_invalid_chunk_level(value):
    with pytest.raises(ValueError, match="chunk_level"):
        storage.prepare_dggs_zarr(_regional(), chunk_level=value)


def test_time_series_and_time_chunk_unchanged(tmp_path):
    path = tmp_path / "s.zarr"
    storage.write_healpix_zarr(_regional(), path, time_chunk=4)
    assert _chunks(path, "pdf") == (4, 4**storage.DEFAULT_CHUNK_DEPTH)
    assert _chunks(path, "filled_leaves") == (N_TIME,)


def test_size_based_chunks_without_parent_cells(tmp_path):
    ds = _regional()
    n = ds.sizes["cells"]
    off = storage.prepare_dggs_zarr(ds, chunk_level=False)
    assert "padding" not in off.variables and off["pdf"].chunks == ((1,) * N_TIME, (n,))
    forced = storage.prepare_dggs_zarr(ds, cell_chunk_size=100)
    assert "padding" not in forced.variables and forced["pdf"].chunks[1][0] == 100
    # unsorted ids keep their order and the size-based chunks
    shuffled = ds.isel(cells=np.random.default_rng(1).permutation(n))
    prepared = storage.prepare_dggs_zarr(shuffled)
    assert "padding" not in prepared.variables
    np.testing.assert_array_equal(prepared["cell_ids"], shuffled["cell_ids"])


def test_ring_grid_unchanged():
    ds = _regional()
    ds["cell_ids"].attrs["indexing_scheme"] = "ring"
    prepared = storage.prepare_dggs_zarr(ds)
    assert "padding" not in prepared.variables
    assert prepared["pdf"].chunks[1] == (ds.sizes["cells"],)


def test_zuniq_unchanged(tmp_path):
    lon = np.linspace(-5.0, 5.0, 40)
    lat = np.linspace(45.0, 50.0, 40)
    coarse = healpix_geo.zuniq.lonlat_to_healpix(lon[:20], lat[:20], 5, "WGS84")
    fine = healpix_geo.zuniq.lonlat_to_healpix(lon[20:], lat[20:], 7, "WGS84")
    zuniq = np.unique(np.concatenate([coarse, fine]).astype("uint64"))
    n = zuniq.size
    ds = xr.Dataset(
        {"pdf": (("time", "cells"), np.random.default_rng(0).random((3, n)))},
        coords={
            "zuniq": ("cells", zuniq, {"ellipsoid": "WGS84"}),
            "time": pd.date_range("2024-01-01", periods=3, freq="1h"),
        },
    )
    path = tmp_path / "z.zarr"
    storage.write_healpix_zarr(ds, path)
    assert _chunks(path, "pdf") == (1, n)
    raw = xr.open_zarr(path)
    assert "padding" not in raw.variables
    np.testing.assert_array_equal(raw["zuniq"], zuniq)
    small = storage.prepare_dggs_zarr(ds, target_chunk_bytes=8 * 10)
    assert "padding" not in small.variables and max(small["pdf"].chunks[1]) <= 10


def _step(names, base):
    rng = np.random.default_rng(len(names))
    return (
        base[["pdf"]]
        .drop_vars("pdf")
        .assign(
            {
                n: (
                    ("time", "cells"),
                    rng.random((base.sizes["time"], base.sizes["cells"])),
                )
                for n in names
            }
        )
    )


def test_run_store_steps_and_readers(tmp_path):
    project = tmp_path / "p.zarr"
    run = runstore.run_path(project, "T", "e")
    base = _regional()
    first = _step(["pdf"], base).assign(mask=base["mask"])
    runstore.write_step(first, run, "emission")
    runstore.write_step(_step(["states"], base), run, "states")
    size = 4**storage.DEFAULT_CHUNK_DEPTH
    assert _chunks(project / "T" / "e", "states") == (1, size)
    back = runstore.open_run(run).load()
    assert "padding" not in back.variables
    np.testing.assert_array_equal(back["cell_ids"], base["cell_ids"])
    np.testing.assert_array_equal(back["pdf_temperature"], first["pdf"])
    np.testing.assert_array_equal(back["mask"], base["mask"])
    tree = runstore.open_project(project)
    node = tree["T/e"].to_dataset(inherit=False)
    assert "padding" not in node.variables
    np.testing.assert_array_equal(node["cell_ids"], base["cell_ids"])
    # the padding coordinate is complete (not marked by the interrupted-write flag)
    assert (
        runstore.INCOMPLETE_ATTR
        not in xr.open_zarr(project / "T" / "e")["padding"].attrs
    )


def test_run_keeps_the_chunk_level_of_its_first_step(tmp_path, monkeypatch):
    project = tmp_path / "p.zarr"
    run = runstore.run_path(project, "T", "e")
    base = _regional()
    monkeypatch.setattr(storage, "DEFAULT_CHUNK_DEPTH", 2)
    runstore.write_step(_step(["pdf"], base), run, "emission")
    monkeypatch.setattr(storage, "DEFAULT_CHUNK_DEPTH", SHALLOW)
    runstore.write_step(_step(["states"], base), run, "states")
    assert _chunks(project / "T" / "e", "states") == (1, 16)
    np.testing.assert_array_equal(runstore.open_run(run)["cell_ids"], base["cell_ids"])


def test_run_of_an_earlier_version_keeps_size_based_chunks(tmp_path, monkeypatch):
    project = tmp_path / "p.zarr"
    run = runstore.run_path(project, "T", "e")
    base = _regional()
    # an earlier version: no parent-cell chunks
    original = storage._parent_chunk_level
    monkeypatch.setattr(storage, "_parent_chunk_level", lambda ds, level: None)
    runstore.write_step(_step(["pdf"], base), run, "emission")
    monkeypatch.setattr(storage, "_parent_chunk_level", original)
    runstore.write_step(_step(["states"], base), run, "states")
    raw = xr.open_zarr(project / "T" / "e")
    assert "padding" not in raw.variables
    assert _chunks(project / "T" / "e", "states") == (1, base.sizes["cells"])
    np.testing.assert_array_equal(runstore.open_run(run)["cell_ids"], base["cell_ids"])


def test_source_written_by_time_blocks(tmp_path):
    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    base = _regional()
    tide = base[["pdf"]].rename(pdf="tide_pdf")
    runstore.write_source(tide, run, "sources/tide", step=4)
    child = tmp_path / "p.zarr" / "T" / "e" / "sources" / "tide"
    assert _chunks(child, "tide_pdf") == (1, 4**storage.DEFAULT_CHUNK_DEPTH)
    back = runstore.open_source(run, "sources/tide").load()
    assert "padding" not in back.variables
    np.testing.assert_array_equal(back["cell_ids"], base["cell_ids"])
    np.testing.assert_array_equal(back["tide_pdf"], tide["tide_pdf"])


def _zuniq_grid():
    lon = np.linspace(-5.0, 5.0, 40)
    lat = np.linspace(45.0, 50.0, 40)
    coarse = healpix_geo.zuniq.lonlat_to_healpix(lon[:20], lat[:20], 5, "WGS84")
    fine = healpix_geo.zuniq.lonlat_to_healpix(lon[20:], lat[20:], 7, "WGS84")
    zuniq = np.unique(np.concatenate([coarse, fine]).astype("uint64"))
    return xr.Dataset(
        {"pdf": (("time", "cells"), np.ones((3, zuniq.size)))},
        coords={
            "zuniq": ("cells", zuniq, {"ellipsoid": "WGS84"}),
            "time": pd.date_range("2024-01-01", periods=3, freq="1h"),
        },
    )


def _ring():
    ds = _regional()
    ds["cell_ids"].attrs["indexing_scheme"] = "ring"
    return ds


@pytest.mark.parametrize(
    "make, kwargs",
    [
        (_regional, {}),
        (_regional, {"chunk_level": 4}),
        (_regional, {"chunk_level": False}),
        (_regional, {"time_chunk": 4}),
        (_ring, {}),
        (_zuniq_grid, {}),
    ],
)
def test_chunk_summary_matches_the_writer(make, kwargs):
    """The estimate made on the zone alone is what the writer does."""
    ds = make()
    dim = "cells"
    # the zone only: the cell ids, without any data
    coord = "cell_ids" if "cell_ids" in ds.coords else "zuniq"
    zone = ds[coord]
    summary = storage.chunk_summary(zone, **kwargs)
    prepared = storage.prepare_dggs_zarr(ds, **kwargs)
    assert summary["cells"] == ds.sizes[dim]
    assert summary["stored_cells"] == prepared.sizes[dim]
    assert summary["cells_per_chunk"] == prepared["pdf"].chunks[1][0]
    assert summary["chunks_per_map"] == len(prepared["pdf"].chunks[1])
    assert summary["time_chunk"] == prepared["pdf"].chunks[0][0]
    assert summary["chunk_bytes"] == (
        summary["cells_per_chunk"] * 8 * summary["time_chunk"]
    )
    padded = "padding" in prepared.variables
    assert (summary["layout"] == "parent_cells") == padded
    if padded:
        added = int(prepared["padding"].values.sum())
        assert summary["padding_fraction"] == added / ds.sizes[dim]
        assert summary["chunk_level"] == prepared["padding"].attrs["chunk_level"]
    else:
        assert summary["padding_fraction"] == 0 and summary["chunk_level"] is None


def test_chunk_summary_of_a_small_grid_and_of_a_stored_one(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DEFAULT_CHUNK_DEPTH", REAL_DEPTH)
    ds = _regional()
    summary = storage.chunk_summary(ds, itemsize=4)
    assert summary["layout"] == "size" and summary["chunks_per_map"] == 1
    assert summary["chunk_bytes"] == ds.sizes["cells"] * 4
    # a zone read back from a store (with its added cells) gives the same answer
    monkeypatch.setattr(storage, "DEFAULT_CHUNK_DEPTH", SHALLOW)
    path = tmp_path / "zone.zarr"
    storage.write_healpix_zarr(ds, path)
    raw = xr.open_zarr(path)
    assert "padding" in raw.variables
    assert storage.chunk_summary(raw) == storage.chunk_summary(ds)


# --- review findings of round 1 ------------------------------------------------


def _grid(cell_ids, level, extra_coords=None, data=None, dtype="uint64"):
    cell_ids = np.asarray(cell_ids, dtype=dtype)
    ds = xr.Dataset(
        {"pdf": (("time", "cells"), np.ones((1, cell_ids.size), dtype="float32"))},
        coords={
            "cell_ids": ("cells", cell_ids),
            "time": pd.date_range("2024-01-01", periods=1),
            **(extra_coords or {}),
        },
    )
    if data:
        ds = ds.assign(data)
    ds["cell_ids"].attrs.update(
        grid_name="healpix", level=level, indexing_scheme="nested", ellipsoid="WGS84"
    )
    return ds


@pytest.mark.parametrize("chunk_level", [28, 29])
def test_cell_ids_above_the_float64_exact_range(tmp_path, chunk_level):
    """Parent expansion stays in integers: ids above 2**53 are not rounded."""
    ids = [2**54 + 1, 2**54 + 3]
    ds = _grid(ids, 29)
    path = tmp_path / "s.zarr"
    storage.write_healpix_zarr(ds, path, chunk_level=chunk_level)
    back = storage.open_healpix_zarr(path).load()
    assert back["cell_ids"].dtype == np.uint64
    np.testing.assert_array_equal(back["cell_ids"], np.array(ids, dtype="uint64"))
    raw = xr.open_zarr(path)["cell_ids"].values
    size = 4 ** (29 - chunk_level)
    np.testing.assert_array_equal(
        np.unique(raw // np.uint64(size)), np.unique(np.array(ids, "uint64") // size)
    )
    summary = storage.chunk_summary(ds, chunk_level=chunk_level)
    assert summary["stored_cells"] == raw.size


def test_coordinate_named_like_the_cell_dimension_is_kept(tmp_path):
    cells = xr.Variable("cells", np.array([111, 222], dtype="int32"), {"note": "label"})
    ds = _grid([1, 3], LEVEL, extra_coords={"cells": cells})
    path = tmp_path / "s.zarr"
    storage.write_healpix_zarr(ds, path, chunk_level=7)
    assert "padding" in xr.open_zarr(path).variables
    back = storage.open_healpix_zarr(path).load()
    np.testing.assert_array_equal(back["cells"], [111, 222])
    assert back["cells"].dtype == np.int32
    assert back["cells"].attrs == {"note": "label"}
    np.testing.assert_array_equal(back["cell_ids"], [1, 3])


def test_user_variable_named_padding_is_data(tmp_path):
    ds = _grid([1, 3], LEVEL, data={"padding": ("cells", np.array([True, False]))})
    path = tmp_path / "old.zarr"
    storage.write_plain_zarr(ds, path)  # an older store: no parent cells
    back = storage.open_healpix_zarr(path).load()
    np.testing.assert_array_equal(back["padding"], [True, False])
    np.testing.assert_array_equal(back["cell_ids"], [1, 3])
    raw = xr.open_zarr(path)
    assert storage.stored_chunk_level(raw) is False
    assert storage.drop_padding(raw).sizes["cells"] == 2
    # writing it: the name is taken, size-based chunks, nothing lost
    for kwargs in ({}, {"chunk_level": 7}):
        out = tmp_path / f"new{len(kwargs)}.zarr"
        storage.write_healpix_zarr(ds, out, **kwargs)
        again = storage.open_healpix_zarr(out).load()
        np.testing.assert_array_equal(again["padding"], [True, False])
        np.testing.assert_array_equal(again["cell_ids"], [1, 3])
        assert storage.stored_chunk_level(xr.open_zarr(out)) is False
    assert storage.chunk_summary(ds, chunk_level=7)["layout"] == "size"


def test_sparse_grid_falls_back_to_size_based_chunks(monkeypatch):
    """One child per parent: the dense layout would be 262144 times larger."""
    monkeypatch.setattr(storage, "DEFAULT_CHUNK_DEPTH", REAL_DEPTH)
    size = 4**REAL_DEPTH
    ids = np.arange(size + 1, dtype="uint64") * np.uint64(size)
    ds = _grid(ids, 18)
    prepared = storage.prepare_dggs_zarr(ds)  # must not allocate ~550 GB
    assert "padding" not in prepared.variables
    assert prepared.sizes["cells"] == ids.size
    summary = storage.chunk_summary(ds)
    assert summary["layout"] == "size" and summary["stored_cells"] == ids.size
    assert summary["chunk_level"] is None and summary["padding_fraction"] == 0
    # a regional grid within the limit still gets parent cells
    ok = storage.chunk_summary(_regional())
    assert ok["layout"] == "size"  # small: 8334 cells
    monkeypatch.setattr(storage, "DEFAULT_CHUNK_DEPTH", SHALLOW)
    ok = storage.chunk_summary(_regional())
    assert ok["layout"] == "parent_cells"
    assert ok["stored_cells"] <= storage.MAX_PADDING_RATIO * ok["cells"]
