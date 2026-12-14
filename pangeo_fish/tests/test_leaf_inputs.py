"""Inputs of the HMM on a leaf set (``pangeo_fish.leaf_inputs``).

The leaf set is the one of ``test_leaf_grid`` (a sea west of 3.2 E, a 220 m wide river
to the east).  The references are numpy sums over the source cells, never the library
functions.  Nothing needs the network.
"""

import warnings

import healpix_geo.nested
import healpix_geo.zuniq
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from pangeo_fish import leaf_inputs as li
from pangeo_fish import tide_healpix as th
from pangeo_fish.dggs import MissingEllipsoidWarning
from pangeo_fish.leaf_grid import build_leaf_set
from pangeo_fish.mixed import read_leaf_set
from pangeo_fish.tests.test_leaf_grid import (
    BBOX,
    LAKE,
    OPTIONS,
    RELEASE,
    RIVER,
    SEA,
    depth_values,
)
from pangeo_fish.tests.test_tide_healpix import synthetic_astronomy  # noqa: F401

SOURCE_LEVEL = 13
THRESHOLDS = {"deeper_50": 50.0}


def nested_cells(level, bbox=BBOX):
    ids, _, _ = healpix_geo.nested.zone_coverage(bbox, level, ellipsoid="WGS84")
    lon, lat = healpix_geo.nested.healpix_to_lonlat(ids, level, ellipsoid="WGS84")
    return ids.astype("int64"), lon, lat


def field_on(level, values_of, name="cells", bbox=BBOX):
    ids, lon, lat = nested_cells(level, bbox)
    return xr.DataArray(
        values_of(lon, lat),
        dims=name,
        coords={"cell_ids": (name, ids, {"level": level, "ellipsoid": "WGS84"})},
    )


@pytest.fixture(scope="module")
def depth():
    return field_on(SOURCE_LEVEL, depth_values)


@pytest.fixture(scope="module")
def grid(depth):
    return build_leaf_set(
        depth=depth,
        polygons=[SEA, RIVER, LAKE],
        keep_component_at=RELEASE,
        **OPTIONS,
    )


@pytest.fixture(scope="module")
def leaves(grid):
    return read_leaf_set(grid)


def inside(source_ids, source_level, leaf_id, leaf_level):
    """Positions of the source cells inside a leaf (or of the cell that contains it)."""
    shift = 2 * (source_level - leaf_level)
    if shift >= 0:
        return np.flatnonzero((source_ids >> shift) == leaf_id)
    return np.flatnonzero(source_ids == (leaf_id >> -shift))


def picks(leaves, n=6, **where):
    """A few leaf positions of each level present, water only."""
    out = []
    for lev in np.unique(leaves.levels):
        pos = np.flatnonzero((leaves.levels == lev) & ~leaves.blocked)
        out += list(pos[:: max(1, pos.size // 2)][:2])
    return out


# ----------------------------------------------------------------------------
# depth
# ----------------------------------------------------------------------------


def test_depth_matches_brute_force(depth, grid, leaves):
    got = li.depth_on_leaves(depth, grid, thresholds=THRESHOLDS, fill=None)
    ids = depth["cell_ids"].values
    dv = depth.values
    checked = 0
    for k in picks(leaves):
        cells = inside(ids, SOURCE_LEVEL, int(leaves.ids[k]), int(leaves.levels[k]))
        v = dv[cells]
        v = v[np.isfinite(v) & (v > 0)]
        assert got["depth_count"].values[k] == v.size
        if v.size == 0:
            assert np.isnan(got["depth_mean"].values[k])
            continue
        checked += 1
        np.testing.assert_allclose(got["depth_mean"].values[k], v.mean())
        np.testing.assert_allclose(got["depth_std"].values[k], v.std())
        assert got["depth_min"].values[k] == v.min()
        assert got["depth_max"].values[k] == v.max()
        np.testing.assert_allclose(got["depth_deeper_50"].values[k], (v > 50).mean())
    assert checked >= 4
    # the dataset of P3 already holds these descriptors: same numbers
    np.testing.assert_allclose(got["depth_mean"].values, grid["depth_mean"].values)
    assert set(got.data_vars) == set()  # descriptors are coordinates, never terms


def test_depth_from_a_coarser_field_takes_the_containing_cell(grid, leaves):
    coarse = field_on(11, depth_values)
    got = li.depth_on_leaves(coarse, grid, fill=None)
    ids, dv = coarse["cell_ids"].values, coarse.values
    n = 0
    for k in np.flatnonzero((leaves.levels > 11) & ~leaves.blocked)[::7]:
        found = inside(ids, 11, int(leaves.ids[k]), int(leaves.levels[k]))
        if not found.size:
            assert got["depth_count"].values[k] == 0  # outside the source
            continue
        cell = found[0]
        if np.isfinite(dv[cell]):
            assert got["depth_mean"].values[k] == dv[cell]
            assert got["depth_count"].values[k] == 1
            assert got["depth_std"].values[k] == 0
            n += 1
    assert n >= 5


def test_depth_needs_a_level(grid):
    nolevel = xr.DataArray(
        np.ones(3), dims="cells", coords={"cell_ids": ("cells", [1, 2, 3])}
    )
    with pytest.raises(ValueError, match="level"):
        li.depth_on_leaves(nolevel, grid)


def river_leaves(leaves):
    return ~leaves.blocked & (leaves.lon > 3.21)


def test_river_depth_filled_along_water(depth, grid, leaves):
    river = river_leaves(leaves)
    nofill = li.depth_on_leaves(depth, grid, fill=None)
    assert np.isnan(nofill["depth_mean"].values[river]).all()
    assert not nofill["depth_filled"].values.any()
    filled = li.depth_on_leaves(depth, grid, fill="nearest")
    mean = filled["depth_mean"].values
    flag = filled["depth_filled"].values
    assert flag[river].all() and np.isfinite(mean[river]).all()
    assert flag.sum() == (~leaves.blocked & (filled["depth_count"].values == 0)).sum()
    known = ~leaves.blocked & ~flag
    # a harmonic fill never leaves the range of the known depths
    assert mean[flag].min() >= mean[known].min() - 1e-9
    assert mean[flag].max() <= mean[known].max() + 1e-9
    np.testing.assert_array_equal(mean[known], nofill["depth_mean"].values[known])
    # counts and spreads keep describing the pixels
    assert (filled["depth_count"].values[flag] == 0).all()
    assert np.isnan(filled["depth_std"].values[flag]).all()
    # the helper that works on the leaf-set dataset gives the same fill
    again = li.fill_leaf_depth(grid.assign_coords(nofill.coords))
    np.testing.assert_array_equal(again["depth_mean"].values, mean)


def test_depth_fill_does_not_cross_land(depth, grid, leaves):
    """Cut the water contacts at 3.3 E: leaves beyond are not reached by any depth."""
    first, second = leaves.contacts
    cut = (leaves.lon[first] <= 3.3) != (leaves.lon[second] <= 3.3)
    assert cut.any()
    keep = ~cut
    cutgrid = grid.drop_dims("water_contacts").assign(
        water_contact_from=("water_contacts", grid["zuniq"].values[first[keep]]),
        water_contact_to=("water_contacts", grid["zuniq"].values[second[keep]]),
    )
    out = li.depth_on_leaves(depth, cutgrid, fill="nearest")
    mean = out["depth_mean"].values
    west = river_leaves(leaves) & (leaves.lon <= 3.3)
    east = river_leaves(leaves) & (leaves.lon > 3.3)
    assert west.any() and east.any()
    assert np.isfinite(mean[west]).all()
    assert np.isnan(mean[east]).all()  # land-separated: no depth is borrowed
    assert not out["depth_filled"].values[east].any()


def test_depth_fill_needs_contacts(depth, grid):
    bare = grid.drop_vars(["water_contact_from", "water_contact_to"])
    with pytest.raises(ValueError, match="water contacts"):
        li.depth_on_leaves(depth, bare, fill="nearest")
    li.depth_on_leaves(depth, bare, fill=None)  # no fill needs no contacts
    with pytest.raises(ValueError, match="fill must"):
        li.depth_on_leaves(depth, grid, fill="mean")


def test_gebco_tiles_read_only_needed_cells(tmp_path, depth, grid, leaves, monkeypatch):
    """Local tiles with the layout of the HEALPix GEBCO: 2 of 3 are needed."""
    import healpix_analyse

    ids, dv = depth["cell_ids"].values, depth.values
    tile_of = ids >> (2 * (SOURCE_LEVEL - 3))
    needed = healpix_analyse.source_ids_for_leaves(SOURCE_LEVEL, zuniq=leaves.zuniq)
    tiles = li.gebco_tiles(grid, source_level=SOURCE_LEVEL)
    assert sorted(np.concatenate(list(tiles.values()))) == sorted(needed)
    for tile in np.unique(tile_of):
        sel = tile_of == tile
        ds = xr.Dataset(
            {"sea_depth": ("cells", np.nan_to_num(dv[sel]))},
            coords={"cell_ids": ("cells", ids[sel])},
        )
        ds.to_zarr(
            tmp_path / f"gebco-2024_L3_C{tile}.zarr",
            group=f"gebco/{SOURCE_LEVEL}",
            zarr_format=3,
            consolidated=True,
        )
    # like the public store: the group is only readable through its consolidated
    # metadata (without it the real store opens empty)
    real_open = xr.open_zarr

    def consolidated_only(*args, **kwargs):
        ds = real_open(*args, **kwargs)
        return ds if kwargs.get("consolidated") else ds.drop_vars("cell_ids")

    monkeypatch.setattr(xr, "open_zarr", consolidated_only)
    got = li.open_gebco_depth(
        grid, source_level=SOURCE_LEVEL, base_url=str(tmp_path), missing="raise"
    )
    assert got["cell_ids"].attrs["level"] == SOURCE_LEVEL
    assert set(got["cell_ids"].values) == set(needed) & set(ids)
    fromtiles = li.depth_on_leaves(got, grid, fill=None)
    direct = li.depth_on_leaves(
        xr.DataArray(
            np.nan_to_num(dv),
            dims="cells",
            coords={
                "cell_ids": (
                    "cells",
                    ids,
                    {"level": SOURCE_LEVEL, "ellipsoid": "WGS84"},
                )
            },
        ),
        grid,
        fill=None,
    )
    np.testing.assert_array_equal(
        fromtiles["depth_mean"].values, direct["depth_mean"].values
    )
    monkeypatch.setattr(xr, "open_zarr", real_open)
    # a store without consolidated metadata is still read
    plain = tmp_path / "plain"
    ds0 = xr.Dataset(
        {"sea_depth": ("cells", np.arange(4.0))},
        coords={"cell_ids": ("cells", np.arange(4))},
    )
    ds0.to_zarr(plain / "t.zarr", group="g", zarr_format=3, consolidated=False)
    back = li._open_group(str(plain / "t.zarr"), "g", None)
    np.testing.assert_array_equal(back["cell_ids"].values, np.arange(4))
    with pytest.raises(ValueError, match="no GEBCO tile"):
        with pytest.warns(UserWarning, match="not opened"):
            li.open_gebco_depth(
                grid, source_level=SOURCE_LEVEL, base_url=str(tmp_path / "x")
            )


@pytest.mark.parametrize(
    "root",
    ["https://host/a/gebco", "https://host/a/gebco/", "s3://bucket/a/gebco"],
)
def test_gebco_root_uri_and_storage_options_reach_the_reader(grid, monkeypatch, root):
    seen = []

    def fake(url, group, storage_options):
        seen.append((url, group, storage_options))
        raise FileNotFoundError(url)

    monkeypatch.setattr(li, "_open_group", fake)
    options = {"anon": True, "client_kwargs": {"endpoint_url": "https://s3.example"}}
    with pytest.raises(FileNotFoundError):
        li.open_gebco_depth(
            grid,
            source_level=SOURCE_LEVEL,
            base_url=root,
            storage_options=options,
            missing="raise",
        )
    url, group, got = seen[0]
    assert url.startswith(root.rstrip("/") + "/gebco-2024_L3_C")
    assert url.endswith(".zarr") and "//gebco-2024" not in url
    assert group == f"gebco/{SOURCE_LEVEL}" and got is options


# ----------------------------------------------------------------------------
# model temperature difference
# ----------------------------------------------------------------------------

MODEL_LEVEL = 11


def smooth(lon, lat):
    return 10 + 1.5 * np.sin(2 * np.pi * lon / 1.5) + 0.8 * (lat - 51.2)


@pytest.fixture(scope="module")
def model():
    """Time x cells model difference: the model coast is 0.02 degree offshore, dry cells vary."""
    ids, lon, lat = nested_cells(MODEL_LEVEL, (2.9, 51.0, 3.6, 51.5))
    t = np.arange(3)
    vals = smooth(lon, lat)[None] + 0.1 * t[:, None]
    vals = np.where(lon[None] < 3.18, vals, np.nan)
    vals[2, ::5] = np.nan  # a cell that is dry at the third step only
    return xr.DataArray(
        vals,
        dims=("time", "cells"),
        coords={
            "time": pd.date_range("2020-01-01", periods=3),
            "cell_ids": ("cells", ids, {"level": MODEL_LEVEL, "ellipsoid": "WGS84"}),
        },
        attrs={"units": "K", "long_name": "diff"},
        name="diff",
    )


def test_diff_parent_matches_brute_force(model, grid, leaves):
    out = li.diff_on_leaves(model, grid, max_distance_m=30e3)
    assert out.dims == ("time", "cells") and out.name == "diff"
    assert out.attrs["units"] == "K" and out.attrs["leaf_rule"] == "parent+nearest"
    np.testing.assert_array_equal(out["time"].values, model["time"].values)
    np.testing.assert_array_equal(out["zuniq"].values, leaves.zuniq)
    assert "cell_ids" not in out.coords
    ids, mv = model["cell_ids"].values, model.values
    n_fine = n_coarse = 0
    for k in np.flatnonzero(~leaves.blocked):
        cells = inside(ids, MODEL_LEVEL, int(leaves.ids[k]), int(leaves.levels[k]))
        v = mv[:, cells]
        for t in range(3):
            ok = np.isfinite(v[t])
            if ok.any():
                want = v[t][ok].mean()
                assert out.values[t, k] == pytest.approx(want, rel=1e-12)
                n_fine += leaves.levels[k] >= MODEL_LEVEL
                n_coarse += leaves.levels[k] < MODEL_LEVEL
    assert n_fine > 50 and n_coarse > 3
    # land leaves are NaN, every water leaf is within reach of the model
    assert np.isnan(out.values[:, leaves.blocked]).all()
    assert out.attrs["n_water_leaves_without_value"] == 0


def test_diff_nearest_rule_and_distance(model, grid, leaves):
    out, dist = li.diff_on_leaves(
        model, grid, max_distance_m=30e3, rule="nearest", return_distance=True
    )
    ids, mv = model["cell_ids"].values, model.values
    mlon, mlat = healpix_geo.nested.healpix_to_lonlat(
        ids.astype("uint64"), MODEL_LEVEL, ellipsoid="WGS84"
    )

    def unit(lo, la):
        lo, la = np.radians(lo), np.radians(la)
        return np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]

    xyz = unit(mlon, mlat)
    for k in np.flatnonzero(~leaves.blocked)[::9]:
        ok = np.isfinite(mv[0])
        d = np.linalg.norm(xyz[ok] - unit(leaves.lon[k], leaves.lat[k]), axis=1)
        assert out.values[0, k] == mv[0][ok][np.argmin(d)]
        assert 0 <= dist.values[0, k] <= 30e3
    assert out.attrs["leaf_rule"] == "nearest"


def test_diff_unreachable_leaves_stay_nan_and_are_reported(model, grid, leaves):
    with pytest.warns(RuntimeWarning, match="no model value"):
        out = li.diff_on_leaves(model, grid, max_distance_m=2e3)
    far = ~leaves.blocked & (leaves.lon > 3.3)  # the river, > 10 km from the model
    assert far.any() and np.isnan(out.values[:, far]).all()
    assert out.attrs["n_water_leaves_without_value"] >= far.sum()
    # without the fallback a leaf beside the model coast is NaN as well
    nof = li.diff_on_leaves(model, grid, max_distance_m=30e3, fallback=None)
    assert np.isnan(nof.values[:, far]).all()
    assert nof.attrs["leaf_rule"] == "parent"
    with pytest.raises(ValueError, match="rule"):
        li.diff_on_leaves(model, grid, max_distance_m=1e3, rule="linear")


def test_diff_keeps_axis_order_and_extra_dims(model, grid):
    deep = model.expand_dims(depth=[5.0, 10.0]).transpose("cells", "depth", "time")
    out = li.diff_on_leaves(deep, grid, max_distance_m=30e3)
    assert out.dims == (
        "depth",
        "time",
        "cells",
    )  # cells last, other order of the input
    ref = li.diff_on_leaves(model, grid, max_distance_m=30e3)
    np.testing.assert_array_equal(out.values[1], ref.values)


def test_diff_valid_transposed_all_missing_and_time_blocks(model, grid):
    ref = li.diff_on_leaves(model, grid, max_distance_m=30e3)
    # (a) diff as (cells, time) with a valid of the same shape
    ok = np.isfinite(model.values)
    ct = li.diff_on_leaves(
        model.transpose("cells", "time"), grid, max_distance_m=30e3, valid=ok.T
    )
    ref_valid = li.diff_on_leaves(model, grid, max_distance_m=30e3, valid=ok)
    np.testing.assert_array_equal(ct.values, ref_valid.values)
    # (b) a step without any observation (all NaN): NaN, and not counted as a leaf
    #     without value (no warning from it)
    empty = model.copy(deep=True)
    empty[1] = np.nan
    n_evidence = li.diff_on_leaves(
        model.isel(time=[0, 2]), grid, max_distance_m=30e3, rule="nearest"
    )
    for rule in ("nearest", "parent"):
        out = li.diff_on_leaves(empty, grid, max_distance_m=30e3, rule=rule)
        assert np.isnan(out.values[1]).all() and np.isfinite(out.values[0]).any()
        assert out.attrs["n_water_leaves_without_value"] == (
            n_evidence.attrs["n_water_leaves_without_value"] if rule == "nearest" else 0
        )
    all_nan = model * np.nan
    out = li.diff_on_leaves(all_nan, grid, max_distance_m=30e3, rule="nearest")
    assert np.isnan(out.values).all() and out.attrs["n_water_leaves_without_value"] == 0
    # (c) blocks along time, lazy input: same result, same count, with distance
    lazy = model.chunk({"time": 1})
    one, d1 = li.diff_on_leaves(
        empty.chunk({"time": 1}),
        grid,
        max_distance_m=30e3,
        time_chunk=1,
        return_distance=True,
    )
    full, d3 = li.diff_on_leaves(
        empty, grid, max_distance_m=30e3, time_chunk=None, return_distance=True
    )
    np.testing.assert_array_equal(one.values, full.values)
    np.testing.assert_array_equal(d1.values, d3.values)
    assert one.attrs == full.attrs
    blocks = li.diff_on_leaves(lazy, grid, max_distance_m=30e3, time_chunk=2)
    np.testing.assert_array_equal(blocks.values, ref.values)


# ----------------------------------------------------------------------------
# tide
# ----------------------------------------------------------------------------


def phasor(lon, lat):
    return (1.0 + 0.3 * (lon - 3)) * np.exp(1j * (0.8 * (lon - 3) + 0.4 * (lat - 51.2)))


def source_of(covered, field=phasor):
    """A callable source: constants of one constituent where ``covered(lon, lat)``."""

    def source(cell_ids):
        lon, lat = th.cell_centers(cell_ids)
        c = np.where(covered(lon, lat), field(lon, lat), np.nan + 1j * np.nan)
        return th.harmonic_constants_dataset(c[None], ["M2"], cell_ids)

    return source


def test_zuniq_grid_roundtrip(tmp_path, leaves, synthetic_astronomy):  # noqa: F811
    ids = th.make_leaf_ids(leaves.zuniq, "WGS84")
    info = th._grid_info(ids)
    assert info["indexing_scheme"] == "zuniq" and info["level"] is None
    lon, lat = th.cell_centers(ids)
    for lev in np.unique(leaves.levels):
        m = leaves.levels == lev
        elon, elat = healpix_geo.nested.healpix_to_lonlat(
            leaves.ids[m], int(lev), ellipsoid="WGS84"
        )
        np.testing.assert_allclose(lat[m], elat, atol=1e-9)
        np.testing.assert_allclose(lon[m], (elon + 180) % 360 - 180, atol=1e-9)
    rng = np.random.default_rng(1)
    c = rng.uniform(0.1, 1, (2, len(leaves))) * np.exp(
        1j * rng.uniform(0, 6, (2, len(leaves)))
    )
    ds = th.harmonic_constants_dataset(c, ["M2", "K1"], ids)
    assert "zuniq" in ds.coords and "cell_ids" not in ds.coords
    assert ds["zuniq"].attrs["indexing_scheme"] == "zuniq"
    ds.to_zarr(tmp_path / "c.zarr", zarr_format=2, consolidated=True)
    wanted = th.make_leaf_ids(leaves.zuniq[[7, 3]], "WGS84")
    out = th.open_harmonic_constants(tmp_path / "c.zarr", wanted, ["k1"]).load()
    np.testing.assert_array_equal(out["zuniq"].values, wanted.values)
    np.testing.assert_allclose(th.as_complex(out).values[0], c[1, [7, 3]])
    # the writer follows the zuniq coordinate: unsorted write, sorted read, same values
    perm = np.random.default_rng(2).permutation(len(leaves))
    th.write_harmonic_constants(
        ds.isel(cells=perm), tmp_path / "w.zarr", chunk_cells=50
    )
    back = th.open_harmonic_constants(tmp_path / "w.zarr", ids).load()
    assert "zuniq" in back.coords
    np.testing.assert_array_equal(back["zuniq"].values, ids.values)
    np.testing.assert_allclose(
        back["tide_real"].values, ds["tide_real"].values, rtol=1e-6
    )
    # leaf constants and nested constants never mix
    nested = th.make_cell_ids(np.array([1, 2]), 10, "WGS84")
    with pytest.raises(ValueError, match="mismatch"):
        th.open_harmonic_constants(tmp_path / "c.zarr", nested)
    # the prediction and the per-cell inputs follow the zuniq coordinate
    times = pd.date_range("2020-01-01", periods=4, freq="1h")
    eta = th.predict_tide(ds, times)
    assert "zuniq" in eta.coords and eta.dims == ("time", "cells")
    np.testing.assert_array_equal(eta["zuniq"].values, leaves.zuniq)
    assert (
        th._per_cell(
            xr.DataArray(
                np.arange(len(leaves)),
                dims="cells",
                coords={"zuniq": ("cells", leaves.zuniq, ids.attrs)},
            ),
            ds,
            "x",
            float,
        )[5]
        == 5
    )


def test_per_cell_aligns_by_id_and_refuses_another_scheme(leaves):
    ids = th.make_leaf_ids(leaves.zuniq, "WGS84")
    c = np.ones((1, len(leaves))) * (1 + 0j)
    ds = th.harmonic_constants_dataset(c, ["M2"], ids)
    reverse = xr.DataArray(
        np.arange(len(leaves))[::-1].astype(float),
        dims="cells",
        coords={"zuniq": ("cells", leaves.zuniq[::-1], ids.attrs)},
    )
    got = th._per_cell(reverse, ds, "depth", float)
    np.testing.assert_array_equal(got, np.arange(len(leaves)))
    nested = xr.DataArray(
        np.arange(len(leaves), dtype=float),
        dims="cells",
        coords={"cell_ids": ("cells", leaves.ids, {"level": 13})},
    )
    with pytest.raises(ValueError, match="do not mix"):
        th._per_cell(nested, ds, "depth", float)
    # a plain array still goes by position
    plain = th._per_cell(np.arange(len(leaves)), ds, "depth", float)
    assert plain[3] == 3


def test_tide_center_is_the_field_at_the_leaf_centre(grid, leaves):
    cover = lambda lon, lat: lon < 3.25  # noqa: E731
    out = li.tide_constants_on_leaves(source_of(cover), grid, fill=None)
    c = th.as_complex(out).values[0]
    want = phasor(leaves.lon, leaves.lat)
    ok = ~leaves.blocked & (leaves.lon < 3.25)
    np.testing.assert_allclose(c[ok], want[ok], atol=1e-12)
    assert np.isnan(c[leaves.blocked]).all()
    assert np.isnan(c[~leaves.blocked & (leaves.lon >= 3.25)]).all()
    assert out.attrs["leaf_method"] == "center"
    assert not out["tide_filled"].values.any()


def test_tide_mean_is_the_mean_of_the_covered_subcells(grid, leaves):
    water = np.flatnonzero(~leaves.blocked)
    k0 = water[np.argmin(leaves.levels[water])]  # the coarsest water leaf, cut in half
    edge = leaves.lon[k0] - 1e-9
    cover = lambda lon, lat: lon < edge  # noqa: E731
    k_sub = 2
    out = li.tide_constants_on_leaves(
        source_of(cover), grid, method="mean", sub_levels=k_sub, fill=None
    )
    c = th.as_complex(out).values[0]
    ctr = li.tide_constants_on_leaves(source_of(cover), grid, fill=None)
    cc = th.as_complex(ctr).values[0]
    n_partial = 0
    for k in [*np.flatnonzero(~leaves.blocked)[::3], k0]:
        lev = int(leaves.levels[k])
        sub = (int(leaves.ids[k]) << (2 * k_sub)) + np.arange(4**k_sub)
        slon, slat = healpix_geo.nested.healpix_to_lonlat(
            sub.astype("uint64"), lev + k_sub, ellipsoid="WGS84"
        )
        slon = (slon + 180) % 360 - 180
        m = cover(slon, slat)
        if m.any():
            np.testing.assert_allclose(c[k], phasor(slon, slat)[m].mean(), atol=1e-12)
            n_partial += (not m.all()) and not np.isfinite(cc[k])
        else:
            assert np.isnan(c[k])
    # the mean has a value on leaves whose centre the source misses but that it overlaps
    assert n_partial >= 1


def test_tide_river_filled_along_water_with_unwrapped_phase(grid, leaves):
    """Known at both ends of the river, phase +170 deg and -100 deg (the short arc crosses 180)."""
    ph_a, ph_b = np.radians(170.0), np.radians(-100.0)

    def field(lon, lat):
        return np.where(lon < 3.3, np.exp(1j * ph_a), np.exp(1j * ph_b))

    cover = lambda lon, lat: (lon < 3.22) | (lon > 3.38)  # noqa: E731
    out = li.tide_constants_on_leaves(source_of(cover, field), grid, fill="nearest")
    c = th.as_complex(out).values[0]
    flag = out["tide_filled"].values
    river = river_leaves(leaves)
    mid = river & (leaves.lon > 3.23) & (leaves.lon < 3.37)
    assert mid.any() and flag[mid].all() and np.isfinite(c[mid]).all()
    # amplitude stays 1 (a naive real/imaginary mix would drop to 0.7 at mid-way)
    np.testing.assert_allclose(np.abs(c[mid]), 1.0, atol=1e-6)
    phase = np.degrees(np.angle(c[mid])) % 360
    assert ((phase >= 169.99) & (phase <= 260.01)).all()
    # land leaves stay NaN, known leaves are untouched
    assert np.isnan(c[leaves.blocked]).all()
    plain = th.as_complex(
        li.tide_constants_on_leaves(source_of(cover, field), grid, fill=None)
    ).values[0]
    known = np.isfinite(plain)
    np.testing.assert_array_equal(c[known], plain[known])
    assert not flag[known].any()


def test_tide_fill_does_not_cross_land(grid, leaves):
    first, second = leaves.contacts
    cut = (leaves.lon[first] <= 3.3) != (leaves.lon[second] <= 3.3)
    keep = ~cut
    cutgrid = grid.drop_dims("water_contacts").assign(
        water_contact_from=("water_contacts", grid["zuniq"].values[first[keep]]),
        water_contact_to=("water_contacts", grid["zuniq"].values[second[keep]]),
    )
    out = li.tide_constants_on_leaves(source_of(lambda lon, lat: lon < 3.22), cutgrid)
    c = th.as_complex(out).values[0]
    east = river_leaves(leaves) & (leaves.lon > 3.3)
    assert np.isnan(c[east]).all()
    assert np.isfinite(c[river_leaves(leaves) & (leaves.lon <= 3.3)]).all()
    with pytest.raises(ValueError, match="method"):
        li.tide_constants_on_leaves(
            source_of(lambda lon, lat: lon < 3.2), grid, method="x"
        )


def test_diff_time_chunk_and_valid_validation(model, grid):
    with pytest.raises(ValueError, match="time_chunk"):
        li.diff_on_leaves(model, grid, max_distance_m=30e3, time_chunk=-1)
    for tc in (None, 0, 240):
        out = li.diff_on_leaves(
            model.isel(time=slice(0, 0)), grid, max_distance_m=30e3, time_chunk=tc
        )
        assert out.sizes["time"] == 0 and out.dims == ("time", "cells")
    small = model.isel(time=slice(0, 2))
    with pytest.raises(ValueError, match="valid must be"):
        li.diff_on_leaves(
            small,
            grid,
            max_distance_m=30e3,
            valid=np.ones((1, small.sizes["cells"]), bool),
            time_chunk=2,
        )


def test_gebco_network_error_propagates(grid, monkeypatch):
    def timeout(*args, **kwargs):
        raise TimeoutError("read timed out")

    monkeypatch.setattr(li, "_open_group", timeout)
    with pytest.raises(TimeoutError):
        li.open_gebco_depth(grid, source_level=SOURCE_LEVEL, base_url="http://x")

    def absent(*args, **kwargs):
        raise FileNotFoundError("404")

    monkeypatch.setattr(li, "_open_group", absent)
    with pytest.raises(ValueError, match="no GEBCO tile"):
        with pytest.warns(UserWarning, match="not opened"):
            li.open_gebco_depth(grid, source_level=SOURCE_LEVEL, base_url="http://x")


def test_diff_valid_dataarray_goes_through_the_shape_check(model, grid):
    small = model.isel(time=slice(0, 2))
    bad = xr.DataArray(np.ones((3, small.sizes["cells"]), bool), dims=("time", "cells"))
    with pytest.raises(ValueError, match="valid must be"):
        li.diff_on_leaves(small, grid, max_distance_m=30e3, valid=bad, time_chunk=1)


def test_gebco_tile_without_cell_ids_is_an_error_not_a_warning(tmp_path, depth, grid):
    ids = depth["cell_ids"].values
    tile_of = ids >> (2 * (SOURCE_LEVEL - 3))
    tiles = np.unique(tile_of)
    for k, tile in enumerate(tiles):
        sel = tile_of == tile
        data = {"sea_depth": ("cells", np.ones(sel.sum()))}
        coords = {} if k == 0 else {"cell_ids": ("cells", ids[sel])}
        xr.Dataset(data, coords=coords).to_zarr(
            tmp_path / f"gebco-2024_L3_C{tile}.zarr",
            group=f"gebco/{SOURCE_LEVEL}",
            zarr_format=3,
            consolidated=True,
        )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(li.TileSchemaError, match="cell_ids"):
            li.open_gebco_depth(grid, source_level=SOURCE_LEVEL, base_url=str(tmp_path))


def _as_ring(da, level):
    ids = da["cell_ids"].values.astype("uint64")
    ring = healpix_geo.nested.to_ring(ids, level).astype("int64")
    out = da.assign_coords(
        cell_ids=(
            "cells",
            ring,
            {"level": level, "indexing_scheme": "ring", "ellipsoid": "WGS84"},
        )
    )
    return out


def test_ring_ids_give_the_same_leaf_outputs_as_nested(depth, model, grid):
    ring_depth = _as_ring(depth, SOURCE_LEVEL)
    a = li.depth_on_leaves(depth, grid)
    b = li.depth_on_leaves(ring_depth, grid)
    for k in a.coords:
        np.testing.assert_array_equal(a[k].values, b[k].values)
    ring_model = _as_ring(model, MODEL_LEVEL)
    out_n = li.diff_on_leaves(model, grid, max_distance_m=30e3)
    out_r = li.diff_on_leaves(ring_model, grid, max_distance_m=30e3)
    np.testing.assert_array_equal(out_n.values, out_r.values)
    bad = depth.assign_coords(
        cell_ids=(
            "cells",
            depth["cell_ids"].values,
            {"level": 13, "indexing_scheme": "zuniq", "ellipsoid": "WGS84"},
        )
    )
    with pytest.raises(ValueError, match="NESTED or RING"):
        li.depth_on_leaves(bad, grid)


def test_fill_is_linear_along_a_narrow_river_across_a_level_change():
    """A chain of level-11 then level-10 leaves, narrow water: linear in length."""
    from types import SimpleNamespace

    lon = np.linspace(3.0, 3.4, 4000)
    lat = np.full_like(lon, 51.2)
    fine = healpix_geo.nested.lonlat_to_healpix(lon, lat, 11, ellipsoid="WGS84")
    path = fine[np.sort(np.unique(fine, return_index=True)[1])][:16].astype("uint64")
    parents = path >> np.uint64(2)
    k = next(
        i for i in range(3, len(path)) if parents[i] not in set(parents[:i].tolist())
    )
    cells = [(int(c), 11) for c in path[:k]]
    for c in path[k:]:
        item = (int(c) >> 2, 10)
        if item != cells[-1]:
            cells.append(item)
    chain = np.array(
        [
            healpix_geo.nested.to_zuniq(np.array([c], dtype="uint64"), lev)[0]
            for c, lev in cells
        ]
    )
    order = np.argsort(chain)  # position in the chain of each sorted leaf
    zuniq = chain[order]
    rank = np.empty(len(chain), int)
    rank[order] = np.arange(len(chain))
    lo, la = healpix_geo.zuniq.healpix_to_lonlat(zuniq, "WGS84")
    assert len({lev for _, lev in cells}) == 2
    n = len(chain)
    leaves = SimpleNamespace(
        zuniq=zuniq,
        contacts=(rank[:-1], rank[1:]),
        blocked=np.zeros(n, bool),
        # one river width (wet area over leaf side): twice the share in a level-11 leaf
        wet_fraction=np.where(healpix_geo.zuniq.to_nested(zuniq)[1] == 11, 0.1, 0.05),
        ellipsoid="WGS84",
    )
    lo, la = lo[rank], la[rank]  # chain order
    known = np.zeros(n, bool)
    known[[rank[0], rank[-1]]] = True
    values = np.zeros(n)
    values[rank[-1]] = 1.0
    out = li._spread(leaves, values, known)[rank]
    seg = np.hypot(np.diff(lo) * np.cos(np.radians(la[:-1])), np.diff(la))
    x = np.r_[0.0, np.cumsum(seg)] / seg.sum()
    np.testing.assert_allclose(out, x, atol=0.04)


# ----------------------------------------------------------------------------
# review findings: ellipsoid of the inputs, alignment by id
# ----------------------------------------------------------------------------


def _relabel(da, **attrs):
    out = da.copy()
    out["cell_ids"].attrs = {**out["cell_ids"].attrs, **attrs}
    return out


def test_depth_and_diff_on_another_ellipsoid_raise(depth, model, grid):
    with pytest.raises(ValueError, match="ellipsoid"):
        li.depth_on_leaves(_relabel(depth, ellipsoid="sphere"), grid)
    with pytest.raises(ValueError, match="ellipsoid"):
        li.diff_on_leaves(
            _relabel(model, ellipsoid="sphere"), grid, max_distance_m=30e3
        )
    # the same ellipsoid, given as a dict, is fine
    li.depth_on_leaves(_relabel(depth, ellipsoid={"name": "WGS84"}), grid)
    # not recorded: read as WGS84 with the package warning
    bare = depth.copy()
    bare["cell_ids"].attrs = {"level": SOURCE_LEVEL}
    with pytest.warns(MissingEllipsoidWarning, match="not recorded"):
        got = li.depth_on_leaves(bare, grid)
    np.testing.assert_array_equal(
        got["depth_mean"].values, li.depth_on_leaves(depth, grid)["depth_mean"].values
    )


def test_depth_without_cell_ids_is_an_error(depth, grid):
    with pytest.raises(ValueError, match="cell_ids"):
        li.depth_on_leaves(depth.drop_vars("cell_ids"), grid, depth_level=SOURCE_LEVEL)


def _write_tiles(tmp_path, depth, dggs):
    ids, dv = depth["cell_ids"].values, depth.values
    tile_of = ids >> (2 * (SOURCE_LEVEL - 3))
    for tile in np.unique(tile_of):
        sel = tile_of == tile
        ds = xr.Dataset(
            {"sea_depth": ("cells", np.nan_to_num(dv[sel]))},
            coords={"cell_ids": ("cells", ids[sel], {"dggs": dggs})},
        )
        ds.to_zarr(
            tmp_path / f"gebco-2024_L3_C{tile}.zarr",
            group=f"gebco/{SOURCE_LEVEL}",
            zarr_format=3,
            consolidated=True,
        )


def test_gebco_tiles_record_and_check_the_ellipsoid(tmp_path, depth, grid):
    (tmp_path / "wgs").mkdir()
    _write_tiles(tmp_path / "wgs", depth, {"ellipsoid": {"name": "WGS84"}})
    got = li.open_gebco_depth(
        grid, source_level=SOURCE_LEVEL, base_url=str(tmp_path / "wgs"), missing="raise"
    )
    attrs = got["cell_ids"].attrs
    assert attrs["ellipsoid"] == "WGS84" and attrs["indexing_scheme"] == "nested"
    assert attrs["level"] == SOURCE_LEVEL and got.attrs["positive"] == "down"
    li.depth_on_leaves(got, grid)
    (tmp_path / "sph").mkdir()
    _write_tiles(tmp_path / "sph", depth, {"ellipsoid": {"name": "sphere"}})
    with pytest.raises(ValueError, match="ellipsoid"):
        li.open_gebco_depth(
            grid,
            source_level=SOURCE_LEVEL,
            base_url=str(tmp_path / "sph"),
            missing="raise",
        )


def test_callable_tide_source_is_aligned_by_cell_id_and_dims(leaves, grid):
    base = source_of(lambda lon, lat: lon < 3.25)

    def reversed_cells(cell_ids):
        return base(cell_ids).isel(cells=slice(None, None, -1))

    def transposed(cell_ids):
        ds = base(cell_ids)
        return ds.assign(
            tide_real=ds["tide_real"].transpose("cells", "constituent"),
            tide_imag=ds["tide_imag"].transpose("cells", "constituent"),
        )

    ref = li.tide_constants_on_leaves(base, grid)
    for source in (reversed_cells, transposed):
        got = li.tide_constants_on_leaves(source, grid)
        np.testing.assert_array_equal(got["tide_real"].values, ref["tide_real"].values)
        np.testing.assert_array_equal(got["tide_imag"].values, ref["tide_imag"].values)

    def short(cell_ids):
        return base(cell_ids).isel(cells=slice(0, -1))

    with pytest.raises(ValueError, match="no constants|returned"):
        li.tide_constants_on_leaves(short, grid)


def test_valid_dataarray_is_aligned_by_cell_id(model, grid):
    ok = np.isfinite(model.values[0]) & (np.arange(model.sizes["cells"]) % 3 != 0)
    ref = li.diff_on_leaves(model, grid, max_distance_m=30e3, valid=ok)
    by_id = xr.DataArray(
        ok[::-1],
        dims="cells",
        coords={"cell_ids": ("cells", model["cell_ids"].values[::-1])},
    )
    got = li.diff_on_leaves(model, grid, max_distance_m=30e3, valid=by_id)
    np.testing.assert_array_equal(got.values, ref.values)
    short = by_id.isel(cells=slice(0, -2))
    with pytest.raises(ValueError, match="valid has no value"):
        li.diff_on_leaves(model, grid, max_distance_m=30e3, valid=short)
