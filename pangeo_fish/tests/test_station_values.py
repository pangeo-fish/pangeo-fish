"""Values from stations on a leaf set (``pangeo_fish.leaf_inputs``, stations part).

Same synthetic leaf set as ``test_leaf_inputs`` (a sea, a 220 m wide river to the east).
Nothing needs the network.
"""

import numpy as np
import pandas as pd
import pyproj
import pytest
import xarray as xr

from pangeo_fish import leaf_inputs as li
from pangeo_fish import tide_healpix as th
from pangeo_fish.leaf_grid import build_leaf_set
from pangeo_fish.mixed import read_leaf_set
from pangeo_fish.tests.test_leaf_grid import (
    LAKE,
    OPTIONS,
    RELEASE,
    RIVER,
    SEA,
    depth_values,
)
from pangeo_fish.tests.test_leaf_inputs import field_on, river_leaves  # noqa: F401

WGS84 = pyproj.Geod(ellps="WGS84")


@pytest.fixture(scope="module")
def grid():
    depth = field_on(13, depth_values)
    return build_leaf_set(
        depth=depth, polygons=[SEA, RIVER, LAKE], keep_component_at=RELEASE, **OPTIONS
    )


@pytest.fixture(scope="module")
def leaves(grid):
    return read_leaf_set(grid)


@pytest.fixture(scope="module")
def river(leaves):
    """River leaf positions, ordered from west to east."""
    idx = np.flatnonzero(river_leaves(leaves))
    return idx[np.argsort(leaves.lon[idx])]


def stations_at(river, leaves, positions, extra=None):
    rows = [
        (f"s{i}", leaves.lon[river[p]], leaves.lat[river[p]])
        for i, p in enumerate(positions)
    ]
    return pd.DataFrame(rows + list(extra or []), columns=["name", "lon", "lat"])


def along(leaves, path):
    """Cumulative geodesic length (m) along a list of leaf positions."""
    seg = WGS84.inv(
        leaves.lon[path][:-1],
        leaves.lat[path][:-1],
        leaves.lon[path][1:],
        leaves.lat[path][1:],
    )[2]
    return np.concatenate([[0.0], np.cumsum(seg)])


def test_river_is_linear_in_length_between_two_stations(grid, leaves, river):
    a, b = 2, len(river) - 3
    st = stations_at(river, leaves, [a, b])
    vals = xr.DataArray([4.0, 10.0], dims="station", coords={"station": ["s0", "s1"]})
    out = li.station_values_on_leaves(vals, st, grid, max_distance_m=1.0)
    v = out.values
    path = river[a : b + 1]
    x = along(leaves, path)
    # linear in length up to the sampled wet width of the leaves (about 1 % of the range)
    np.testing.assert_allclose(v[path], 4.0 + 6.0 * x / x[-1], atol=0.06)
    # beyond the stations: the value of the nearest station
    np.testing.assert_allclose(v[river[:a]], 4.0, atol=1e-6)
    np.testing.assert_allclose(v[river[b + 1 :]], 10.0, atol=1e-6)
    assert np.isnan(v[leaves.blocked]).all()
    assert out.attrs["stations_used"] == ["s0", "s1"]


def test_station_on_land_moves_to_the_nearest_water_leaf_within_the_distance(
    grid, leaves, river
):
    land = np.flatnonzero(leaves.blocked)
    k = land[np.argmin(np.hypot(leaves.lon[land] - 3.3, leaves.lat[land] - 51.2999))]
    st = pd.DataFrame(
        {"name": ["hill"], "lon": [leaves.lon[k]], "lat": [leaves.lat[k]]}
    )
    got = li.stations_to_leaves(st, grid, max_distance_m=20_000)
    leaf = int(got["leaf"].iloc[0])
    assert not leaves.blocked[leaf]
    water = np.flatnonzero(~leaves.blocked)
    d = WGS84.inv(
        np.full(water.size, leaves.lon[k]),
        np.full(water.size, leaves.lat[k]),
        leaves.lon[water],
        leaves.lat[water],
    )[2]
    assert leaf == water[d.argmin()]
    np.testing.assert_allclose(got["distance_m"].iloc[0], d.min(), rtol=1e-3)
    # a station inside a water leaf: that leaf, distance 0
    st = stations_at(river, leaves, [4])
    got = li.stations_to_leaves(st, grid, max_distance_m=1.0)
    assert got["leaf"].iloc[0] == river[4] and got["distance_m"].iloc[0] == 0.0


def test_a_station_beyond_the_distance_is_dropped_with_a_warning(grid, leaves, river):
    st = stations_at(river, leaves, [2, 6], extra=[("far", 3.30, 51.31)])
    with pytest.warns(RuntimeWarning, match="far"):
        got = li.stations_to_leaves(st, grid, max_distance_m=100.0)
    assert got.loc["far", "leaf"] == -1 and got.loc["far", "distance_m"] > 100.0
    assert (got.drop("far")["leaf"] >= 0).all()
    vals = xr.DataArray(
        [1.0, 3.0, 99.0], dims="station", coords={"station": st["name"]}
    )
    with pytest.warns(RuntimeWarning, match="far"):
        out = li.station_values_on_leaves(vals, st, grid, max_distance_m=100.0)
    assert out.attrs["stations_dropped"] == ["far"]
    assert np.nanmax(out.values) <= 3.0 + 1e-9  # the value 99 is not used


def test_nan_station_value_at_one_step_is_left_out(grid, leaves, river):
    st = stations_at(river, leaves, [1, 5, len(river) - 2])
    t = pd.date_range("2024-01-01", periods=3, freq="h")
    v = np.array([[1.0, 2.0, 3.0], [1.0, np.nan, 3.0], [np.nan, np.nan, np.nan]])
    df = pd.DataFrame(v, index=t, columns=["s0", "s1", "s2"])
    out = li.station_values_on_leaves(df, st, grid, max_distance_m=1.0)
    assert out.dims == ("time", "cells") and list(out["n_stations"].values) == [3, 2, 0]
    full = out.values[0]
    two = out.values[1]
    # without s1 the river between s0 and s2 is one linear ramp 1 -> 3
    path = river[1 : len(river) - 1]
    x = along(leaves, path)
    # (linear up to the sampled wet width of the leaves, about 1 % of the range)
    np.testing.assert_allclose(two[path], 1.0 + 2.0 * x / x[-1], atol=0.02)
    assert np.isfinite(full[river]).all() and not np.allclose(full[path], two[path])
    assert np.isnan(out.values[2]).all()  # no station at that step: NaN, no error


def test_several_stations_on_one_leaf_take_the_mean_and_warn(grid, leaves, river):
    st = stations_at(river, leaves, [3, 3, 8])
    vals = xr.DataArray([2.0, 4.0, 6.0], dims="station", coords={"station": st["name"]})
    with pytest.warns(RuntimeWarning, match="several stations"):
        out = li.station_values_on_leaves(vals, st, grid, max_distance_m=1.0)
    assert out.values[river[3]] == pytest.approx(3.0)
    assert out.values[river[8]] == pytest.approx(6.0)


def test_complex_constants_with_a_phase_wrap_have_no_jump(grid, leaves, river):
    st = stations_at(river, leaves, [2, len(river) - 3])
    c = np.array(
        [
            [1.0 * np.exp(1j * np.radians(170)), 0.5 * np.exp(1j * np.radians(10))],
            [2.0 * np.exp(1j * np.radians(-100)), 1.0 * np.exp(1j * np.radians(-170))],
        ]
    )
    vals = xr.DataArray(
        c,
        dims=("station", "constituent"),
        coords={"station": ["s0", "s1"], "constituent": ["M2", "S2"]},
    )
    out = li.station_values_on_leaves(vals, st, grid, max_distance_m=1.0)
    assert out.dims == ("constituent", "cells")
    path = river[2 : len(river) - 2]
    m2 = out.sel(constituent="M2").values[path]
    # the short arc 170 -> 260 degrees (not through 0): the phase runs 170..260, amplitude 1..2
    ph = np.degrees(np.unwrap(np.angle(m2))) % 360
    assert ph.min() >= 169.99 and ph.max() <= 260.01 and (np.diff(ph) >= -1e-6).all()
    assert (np.diff(np.abs(m2)) >= -1e-9).all() and np.abs(m2).min() >= 1.0 - 1e-9
    assert np.abs(np.diff(np.unwrap(np.angle(m2)))).max() < 0.5  # no jump
    s2 = out.sel(constituent="S2").values[path]  # 10 -> -170: half a turn, still smooth
    assert np.abs(s2).min() > 0.4


def test_region_cuts_the_result(grid, leaves, river):
    st = stations_at(river, leaves, [2, 8])
    vals = xr.DataArray([1.0, 2.0], dims="station", coords={"station": ["s0", "s1"]})
    mask = np.zeros(len(leaves), dtype=bool)
    mask[river[3:7]] = True
    out = li.station_values_on_leaves(vals, st, grid, max_distance_m=1.0, region=mask)
    assert np.isfinite(out.values[mask]).all() and np.isnan(out.values[~mask]).all()


def test_river_mask_from_polygons(grid, leaves):
    m = li.river_leaf_mask(grid, [RIVER], min_fraction=0.0001)
    assert m.dtype == bool and not (m & leaves.blocked).any()
    inner = np.flatnonzero(river_leaves(leaves))
    assert m[inner].all()  # every river leaf is (partly) river water
    lake = (np.abs(leaves.lon - 3.345) < 0.01) & (np.abs(leaves.lat - 51.34) < 0.01)
    assert not (m & lake & ~river_leaves(leaves)).any()  # a lake is not river
    assert not m[leaves.lon < 3.15].any()  # nor is the sea
    strict = li.river_leaf_mask(grid, [SEA], min_fraction=0.99)
    assert strict.sum() > 0 and not (strict & m).any()


def test_station_temperature_diff_follows_the_diff_z_convention(grid, leaves, river):
    t = pd.date_range("2024-01-01", periods=4, freq="h")
    field = xr.DataArray(
        np.full((4, len(leaves)), 12.0), dims=("time", "cells"), coords={"time": t}
    )
    tag_t = pd.to_datetime(
        ["2024-01-01 00:10", "2024-01-01 00:20", "2024-01-01 02:00", "2024-01-01 03:00"]
    )
    tag = xr.Dataset(
        {"temperature": ("time", [14.0, 16.0, 11.0, np.nan])}, coords={"time": tag_t}
    )
    d = li.station_temperature_diff(field, tag, time_label="center")
    # tag minus station: step 0 = mean(14, 16) - 12, step 2 = 11 - 12, no observation -> NaN
    assert d.dims == ("time", "cells")
    np.testing.assert_allclose(d.values[0], 3.0)
    assert np.isnan(d.values[1]).all()
    np.testing.assert_allclose(d.values[2], -1.0)
    assert np.isnan(d.values[3]).all()  # the only observation is NaN


def test_combine_station_and_model_uses_the_mask(grid, leaves, river):
    n = len(leaves)
    st = xr.DataArray(np.full((2, n), 1.0), dims=("time", "cells"))
    mo = xr.DataArray(np.full((2, n), -5.0), dims=("time", "cells"))
    where = river_leaves(leaves)
    out = li.combine_station_and_model(st, mo, where)
    assert (out.values[:, where] == 1.0).all() and (out.values[:, ~where] == -5.0).all()
    np.testing.assert_array_equal(out["diff_source"].values, where.astype("int8"))
    with pytest.raises(ValueError):
        li.combine_station_and_model(st, mo, where.astype(int))
    st_nan = st.copy()
    st_nan[:, 0] = (
        np.nan
    )  # a river leaf without value stays NaN, never falls back silently
    first = np.flatnonzero(where)[0]
    st_nan[:, first] = np.nan
    assert np.isnan(
        li.combine_station_and_model(st_nan, mo, where).values[:, first]
    ).all()


def test_tide_gauges_on_river_fes_at_sea(grid, leaves, river):
    n = len(leaves)
    fes = np.full((1, n), 0.3 * np.exp(1j * 0.2))
    ids = th.make_leaf_ids(leaves.zuniq, "WGS84")
    base = th.harmonic_constants_dataset(fes, ["M2"], ids).assign_coords(
        tide_filled=("cells", np.zeros(n, bool))
    )
    st = stations_at(river, leaves, [2, len(river) - 3])
    g = xr.DataArray(
        np.array([[1.0 * np.exp(1j * 3.0)], [2.0 * np.exp(1j * -3.0)]]),
        dims=("station", "constituent"),
        coords={"station": ["s0", "s1"], "constituent": ["M2"]},
    )
    where = river_leaves(leaves)
    out = li.tide_constants_with_gauges(
        base, g, st, grid, where=where, max_distance_m=1.0
    )
    c = th.as_complex(out).values[0]
    np.testing.assert_allclose(c[~where & ~leaves.blocked], fes[0, 0])
    np.testing.assert_allclose(c[river[2]], g.values[0, 0])
    mid = river[3:-3]
    assert np.isfinite(c[mid]).all() and (np.abs(c[mid]) >= 1.0 - 1e-9).all()
    # 3.0 and -3.0 rad: the short arc crosses pi, the amplitude 1..2 and no value near zero
    assert np.abs(c[mid]).min() > 0.9
    np.testing.assert_array_equal(out["tide_source"].values, where.astype("int8"))
    assert "tide_filled" in out.coords and "zuniq" in out.coords
    with pytest.raises(ValueError, match="constituents"):
        li.tide_constants_with_gauges(
            base,
            g.assign_coords(constituent=["S2"]),
            st,
            grid,
            where=where,
            max_distance_m=1.0,
        )


def _with_zuniq(values, leaves):
    return xr.DataArray(
        values,
        dims=("time", "cells"),
        coords={"zuniq": ("cells", leaves.zuniq)},
    )


def test_combine_aligns_by_zuniq_and_refuses_another_cell_set(leaves):
    n = len(leaves)
    where = river_leaves(leaves)
    idx = np.arange(n, dtype=float)
    st = _with_zuniq(np.tile(idx, (2, 1)), leaves)
    mo = _with_zuniq(np.tile(-idx, (2, 1)), leaves)
    ref = li.combine_station_and_model(st, mo, where)
    rev = li.combine_station_and_model(st.isel(cells=slice(None, None, -1)), mo, where)
    np.testing.assert_array_equal(rev.values, ref.values)
    assert (ref.values[:, where] == idx[where]).all()
    other = st.assign_coords(zuniq=("cells", leaves.zuniq + np.uint64(2**62 // 2**40)))
    with pytest.raises(ValueError, match="different leaf set"):
        li.combine_station_and_model(other, mo, where)


def test_tide_gauges_align_the_fes_array_by_zuniq(grid, leaves, river):
    n = len(leaves)
    fes = (np.arange(n) + 1.0)[None] * np.exp(1j * 0.2)
    ids = th.make_leaf_ids(leaves.zuniq, "WGS84")
    base = th.harmonic_constants_dataset(fes, ["M2"], ids)
    st = stations_at(river, leaves, [2, len(river) - 3])
    g = xr.DataArray(
        np.array([[1.0 + 0j], [2.0 + 0j]]),
        dims=("station", "constituent"),
        coords={"station": ["s0", "s1"], "constituent": ["M2"]},
    )
    none = np.zeros(n, bool)
    ref = li.tide_constants_with_gauges(
        base, g, st, grid, where=none, max_distance_m=1.0
    )
    rev = li.tide_constants_with_gauges(
        base.isel(cells=slice(None, None, -1)),
        g,
        st,
        grid,
        where=none,
        max_distance_m=1.0,
    )
    np.testing.assert_array_equal(rev["zuniq"].values, leaves.zuniq)
    np.testing.assert_array_equal(th.as_complex(rev).values, th.as_complex(ref).values)
    np.testing.assert_allclose(
        th.as_complex(rev).values[0][~leaves.blocked], fes[0][~leaves.blocked]
    )
    bad = base.assign_coords(zuniq=("cells", leaves.zuniq[::-1] + np.uint64(2**40)))
    with pytest.raises(ValueError, match="different leaf set"):
        li.tide_constants_with_gauges(bad, g, st, grid, where=none, max_distance_m=1.0)


def test_all_stations_dropped_gives_nan_not_an_error(grid, leaves, river):
    far = pd.DataFrame([("far", 3.30, 51.31)], columns=["name", "lon", "lat"])
    t = pd.date_range("2024-01-01", periods=3, freq="h")
    with pytest.warns(RuntimeWarning, match="far"):
        out = li.station_values_on_leaves(
            pd.DataFrame(np.ones((3, 1)), index=t, columns=["far"]),
            far,
            grid,
            max_distance_m=100.0,
        )
    assert out.shape == (3, len(leaves)) and np.isnan(out.values).all()
    assert list(out["n_stations"].values) == [0, 0, 0]
    g = xr.DataArray(
        np.array([[1.0 + 0j]]),
        dims=("station", "constituent"),
        coords={"station": ["far"], "constituent": ["M2"]},
    )
    ids = th.make_leaf_ids(leaves.zuniq, "WGS84")
    base = th.harmonic_constants_dataset(np.ones((1, len(leaves))) + 0j, ["M2"], ids)
    where = river_leaves(leaves)
    with pytest.warns(RuntimeWarning):
        tide = li.tide_constants_with_gauges(
            base, g, far, grid, where=where, max_distance_m=100.0
        )
    assert np.isnan(th.as_complex(tide).values[0][where & ~leaves.blocked]).all()


# ----------------------------------------------------------------------------
# review findings
# ----------------------------------------------------------------------------


def test_station_diff_uses_the_windows_of_compute_diff(grid, leaves):
    """Samples on the edges (:30) and on the steps (:00) fall in the same steps as the model's."""
    from pangeo_fish.time_steps import hmm_time_steps, reshape_by_steps

    t = pd.date_range("2024-01-01", periods=4, freq="h")
    field = xr.DataArray(
        np.zeros((4, len(leaves))), dims=("time", "cells"), coords={"time": t}
    )
    tag_t = pd.to_datetime(
        [
            "2024-01-01 00:30",  # on the edge: the step 0 window is [-0:30, 0:30)
            "2024-01-01 01:00",
            "2024-01-01 01:30",  # on the edge: the step 1 window
            "2024-01-01 02:00",
            "2024-01-01 02:30",  # on the edge: the step 2 window
        ]
    )
    tag = xr.Dataset(
        {"temperature": ("time", [1.0, 2.0, 4.0, 8.0, 16.0])}, coords={"time": tag_t}
    )
    got = li.station_temperature_diff(field, tag, time_label="center").values[:, 0]
    steps = hmm_time_steps(t.values, time_label="center")
    ref = reshape_by_steps(tag, steps)["temperature"].mean("obs")
    np.testing.assert_array_equal(got, ref.values)
    # [start, end): an observation on the edge is in the later step
    np.testing.assert_array_equal(got, [np.nan, 1.5, 6.0, 16.0])
    # the windows of earlier versions: (edge_i, edge_i+1]
    old = li.station_temperature_diff(field, tag, time_label="legacy").values[:, 0]
    np.testing.assert_array_equal(old, [1.0, 3.0, 12.0, np.nan])
    # a river (stations) and a sea (model) diff of the same tag use the same steps
    model_like = li.station_temperature_diff(field + 5.0, tag, time_label="center")
    np.testing.assert_array_equal(
        np.isfinite(model_like.values[:, 0]), np.isfinite(got)
    )


def test_station_columns_are_reordered_to_the_station_table(grid, leaves, river):
    st = stations_at(river, leaves, [2, 6, 9])  # s0, s1, s2
    t = pd.date_range("2024-01-01", periods=2, freq="h")
    base = pd.DataFrame(
        [[1.0, 5.0, 9.0], [2.0, 6.0, 10.0]], index=t, columns=["s0", "s1", "s2"]
    )
    ref = li.station_values_on_leaves(base, st, grid, max_distance_m=1.0)
    shuffled = base[["s2", "s0", "s1"]]
    got = li.station_values_on_leaves(shuffled, st, grid, max_distance_m=1.0)
    np.testing.assert_array_equal(got.values, ref.values)
    assert got.attrs["stations_used"] == ["s0", "s1", "s2"]
    arr = xr.DataArray(
        shuffled.to_numpy(),
        dims=("time", "station"),
        coords={"time": t, "station": ["s2", "s0", "s1"]},
    )
    got = li.station_values_on_leaves(arr, st, grid, max_distance_m=1.0)
    np.testing.assert_array_equal(got.values, ref.values)
    # named column indexes work as well
    named = shuffled.copy()
    named.columns.name = "station"
    got = li.station_values_on_leaves(named, st, grid, max_distance_m=1.0)
    np.testing.assert_array_equal(got.values, ref.values)


def test_combined_field_keeps_the_model_attrs_and_states_the_convention(leaves):
    n = len(leaves)
    st = xr.DataArray(
        np.full((2, n), 1.0), dims=("time", "cells"), attrs={"stations_used": ["s0"]}
    )
    mo = xr.DataArray(
        np.full((2, n), -5.0),
        dims=("time", "cells"),
        attrs={
            "units": "K",
            "leaf_rule": "parent+nearest",
            "max_distance_m": 30e3,
            "n_water_leaves_without_value": 3,
        },
    )
    out = li.combine_station_and_model(st, mo, river_leaves(leaves))
    for key, value in mo.attrs.items():
        assert out.attrs[key] == value
    assert "stations_used" not in out.attrs
    assert out.attrs["diff_convention"].startswith("tag minus expected temperature")


def test_weight_cache_is_bounded(grid, leaves, river, monkeypatch):
    monkeypatch.setattr(li, "_WEIGHT_CACHE", 2)
    calls = []
    real = li._weights

    def counting(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(li, "_weights", counting)
    st = stations_at(river, leaves, [2, 6, 9])
    t = pd.date_range("2024-01-01", periods=6, freq="h")
    v = np.ones((6, 3))
    # four different patterns of missing stations, the first one again at the end
    v[1, 0] = v[2, 1] = v[3, 2] = np.nan
    v[4, :2] = np.nan
    df = pd.DataFrame(v, index=t, columns=["s0", "s1", "s2"])
    out = li.station_values_on_leaves(df, st, grid, max_distance_m=1.0)
    assert np.isfinite(out.values[:, river]).all(axis=1).sum() >= 5
    # patterns: all, no s0, no s1, no s2, only s2, all (evicted, recomputed)
    assert len(calls) == 6
