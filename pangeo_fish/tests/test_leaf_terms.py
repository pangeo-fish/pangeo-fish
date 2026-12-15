"""Emission terms on a mixed-level leaf set (``pangeo_fish.leaf_terms``).

The leaf set is built by ``build_leaf_set`` on the sea / river of ``test_leaf_grid``.
References are numpy computations or the uniform-grid functions of the package on a
one-level leaf set (leaves all of one level); nothing needs the network.
"""

import warnings

import healpix_geo.nested
import numpy as np
import pandas as pd
import pytest
import scipy.stats
import xarray as xr
from pint_xarray import unit_registry as ureg

from pangeo_fish import acoustic, bathy, helpers, runstore
from pangeo_fish import leaf_inputs as li
from pangeo_fish import leaf_terms as lt
from pangeo_fish import tide_healpix as th
from pangeo_fish.distributions.healpix import normal_at
from pangeo_fish.leaf_grid import build_leaf_set
from pangeo_fish.mixed import read_leaf_set
from pangeo_fish.pdf import combine_emission_pdf, normal
from pangeo_fish.tests.test_leaf_grid import (
    BBOX,
    RELEASE,
    RIVER,
    SEA,
    depth_values,
)
from pangeo_fish.tests.test_tide_healpix import (  # noqa: F401
    _synthetic_record,
    synthetic_astronomy,
)
from pangeo_fish.tests.test_tide_pedersen import flags

STD = 1.0

# a run with one sigma gets a ``predictor_index`` of zeros, with a warning (as on any grid)
pytestmark = pytest.mark.filterwarnings(
    'ignore:A "predictor_index" entry:RuntimeWarning'
)


def depth_field(level):
    ids, _, _ = healpix_geo.nested.zone_coverage(BBOX, level, ellipsoid="WGS84")
    lon, lat = healpix_geo.nested.healpix_to_lonlat(ids, level, ellipsoid="WGS84")
    return xr.DataArray(
        depth_values(lon, lat),
        dims="cells",
        coords={
            "cell_ids": (
                "cells",
                ids.astype("int64"),
                {"level": level, "ellipsoid": "WGS84"},
            )
        },
    )


THRESHOLDS = {"d50": 50.0, "d150": 150.0}


def with_depth(base, thresholds):
    """The leaf set with the depth coordinates of ``leaf_inputs.depth_on_leaves``."""
    stats = li.depth_on_leaves(depth_field(12), base, thresholds=thresholds)
    drop = [v for v in base.variables if str(v).startswith("depth_")]
    return base.drop_vars(drop).assign_coords(stats.coords)


@pytest.fixture(scope="module")
def grid():
    """Mixed levels 10 to 12, a river, depth statistics and shares."""
    base = build_leaf_set(
        depth=depth_field(12),
        polygons=[SEA, RIVER],
        keep_component_at=RELEASE,
        region=BBOX,
        min_level=10,
        max_level=12,
        penalty=1e3,
        coast_level=12,
    )
    return with_depth(base, THRESHOLDS)


@pytest.fixture(scope="module")
def leaves(grid):
    return read_leaf_set(grid)


@pytest.fixture(scope="module")
def flat():
    """A leaf set whose leaves are all of level 10, depth from level 12 pixels."""
    names = {f"d{v}": float(v) for v in (20, 40, 60, 80, 100, 120)}
    base = build_leaf_set(
        depth=depth_field(12),
        polygons=[SEA],
        region=BBOX,
        min_level=10,
        max_level=10,
        penalty=0.0,
    )
    return with_depth(base, names)


def times(n):
    return pd.date_range("2023-08-01T12:00", periods=n, freq="1D")


def test_the_fixtures_are_mixed(leaves, flat):
    assert len(np.unique(leaves.levels)) == 3
    assert len(np.unique(read_leaf_set(flat).levels)) == 1


# --------------------------------------------------------------------------
# temperature
# --------------------------------------------------------------------------


def test_temperature_is_the_uniform_normal_and_flags_missing_steps(grid, leaves):
    rng = np.random.default_rng(0)
    diff = rng.normal(0, 2, (4, len(leaves)))
    diff[2] = np.nan  # a step without model value
    da = xr.DataArray(
        diff,
        dims=("time", "cells"),
        coords={"time": times(4), "zuniq": ("cells", leaves.zuniq)},
    )
    term = lt.temperature_term(da, grid, differences_std=STD)
    ref = normal(da, mean=0, std=STD, dims=["cells"])
    water = ~leaves.blocked
    np.testing.assert_array_equal(term.values[:, water], ref.values[:, water])
    assert np.isnan(term.values[:, ~water]).all()
    assert term["has_pdf_temperature"].values.tolist() == [1, 1, 0, 1]
    # a term on other leaves is refused
    with pytest.raises(ValueError, match="same order"):
        lt.temperature_term(
            da.isel(cells=slice(None, None, -1)), grid, differences_std=1
        )


def _std_diff(leaves):
    rng = np.random.default_rng(1)
    return xr.DataArray(
        rng.normal(0, 2, (3, len(leaves))),
        dims=("time", "cells"),
        coords={"time": times(3), "zuniq": ("cells", leaves.zuniq)},
    )


def _std_values(leaves):
    std = np.linspace(0.5, 3.0, len(leaves))
    std[leaves.blocked] = np.nan  # land leaves may be NaN
    return std


def test_temperature_float_std_is_unchanged_by_a_constant_std_array(grid, leaves):
    da = _std_diff(leaves)
    as_float = lt.temperature_term(da, grid, differences_std=1.5)
    const = xr.DataArray(np.full(len(leaves), 1.5), dims="cells")
    as_array = lt.temperature_term(da, grid, differences_std=const)
    np.testing.assert_array_equal(as_array.values, as_float.values)


def test_temperature_per_leaf_std(grid, leaves):
    da = _std_diff(leaves)
    std = _std_values(leaves)
    term = lt.temperature_term(
        da, grid, differences_std=xr.DataArray(std, dims="cells")
    )
    water = ~leaves.blocked
    expected = scipy.stats.norm.pdf(da.values[:, water], 0, std[water])
    np.testing.assert_allclose(term.values[:, water], expected)
    # a larger std flattens the pdf: lower likelihood at diff = 0
    zero = da * 0
    flat = lt.temperature_term(
        zero, grid, differences_std=xr.DataArray(std, dims="cells")
    )
    assert (np.diff(flat.values[0, water]) <= 0).all()
    # a std that also depends on time
    std_t = xr.DataArray(
        np.stack([std, 2 * std, 3 * std]),
        dims=("time", "cells"),
        coords={"time": da["time"]},
    )
    term_t = lt.temperature_term(da, grid, differences_std=std_t)
    expected_t = scipy.stats.norm.pdf(da.values[:, water], 0, std_t.values[:, water])
    np.testing.assert_allclose(term_t.values[:, water], expected_t)


def test_temperature_per_leaf_std_is_aligned_by_zuniq(grid, leaves):
    da = _std_diff(leaves)
    std = _std_values(leaves)
    ordered = lt.temperature_term(
        da, grid, differences_std=xr.DataArray(std, dims="cells")
    )
    perm = np.random.default_rng(2).permutation(len(leaves))
    shuffled = xr.DataArray(
        std[perm], dims="cells", coords={"zuniq": ("cells", leaves.zuniq[perm])}
    )
    term = lt.temperature_term(da, grid, differences_std=shuffled)
    np.testing.assert_array_equal(term.values, ordered.values)


def test_temperature_per_leaf_std_errors(grid, leaves):
    da = _std_diff(leaves)
    std = _std_values(leaves)
    n = len(leaves)
    with pytest.raises(ValueError, match="cells"):
        lt.temperature_term(
            da, grid, differences_std=xr.DataArray(std[:-1], dims="cells")
        )
    with pytest.raises(ValueError, match="unknown dimensions"):
        lt.temperature_term(
            da,
            grid,
            differences_std=xr.DataArray(np.ones((n, 2)), dims=("cells", "depth")),
        )
    water = np.flatnonzero(~leaves.blocked)
    for bad in (0.0, -1.0, np.nan, np.inf):
        wrong = std.copy()
        wrong[water[0]] = bad
        with pytest.raises(ValueError, match="positive"):
            lt.temperature_term(
                da, grid, differences_std=xr.DataArray(wrong, dims="cells")
            )
    other = xr.DataArray(
        std, dims="cells", coords={"zuniq": ("cells", leaves.zuniq + 1)}
    )
    with pytest.raises(ValueError, match="different leaf set"):
        lt.temperature_term(da, grid, differences_std=other)


# --------------------------------------------------------------------------
# bathy
# --------------------------------------------------------------------------


def fish(values):
    return xr.DataArray(values, dims="time", coords={"time": times(len(values))})


def test_bathy_filled_leaf_is_finite(grid, leaves):
    filled = np.asarray(grid["depth_filled"].values)
    ds = grid.copy()
    # make a leaf of the fixture a filled one, the way fill_leaf_depth leaves it
    water = np.flatnonzero(~leaves.blocked)
    k = water[3]
    ds["depth_filled"] = ("cells", np.where(np.arange(len(leaves)) == k, True, filled))
    for name in ("std", "min", "max"):
        v = ds[f"depth_{name}"].values.copy()
        v[k] = np.nan
        ds[f"depth_{name}"] = ("cells", v)
    out = lt.bathy_term(fish([30.0, 400.0]), ds, filled_depth_std_m=20.0)
    assert np.isfinite(out.values[:, ~leaves.blocked]).all()
    assert out.values[0, k] > out.values[1, k]  # deeper fish, less likely
    assert (out.values[:, ~leaves.blocked] >= 1e-14).all()
    with pytest.raises(ValueError, match="filled_depth_std_m"):
        lt.bathy_term(fish([30.0]), ds, filled_depth_std_m=0.0)


def test_bathy_uses_the_depth_range_of_the_leaf_not_only_its_mean(grid, leaves):
    mean = grid["depth_mean"].values
    high = grid["depth_max"].values
    low = grid["depth_min"].values
    wide = np.flatnonzero(~leaves.blocked & (high - low > 20))
    assert wide.size
    k = wide[0]
    # a fish deeper than the mean but shallower than the deepest pixel: possible
    z = 0.5 * (mean[k] + high[k])
    out = lt.bathy_term(fish([z, high[k] + 5, low[k] - 1]), grid, filled_depth_std_m=10)
    assert out.values[0, k] > 1e-6
    assert out.values[1, k] == pytest.approx(1e-14)  # below every pixel
    assert out.values[2, k] == pytest.approx(1.0)  # above every pixel
    # the mean alone would put the first fish at "impossible" for a hard rule
    assert z > mean[k]


def test_bathy_accepts_the_tag_reshaped_by_steps(grid, leaves):
    from pangeo_fish.time_steps import hmm_time_steps, reshape_by_steps

    t = times(3)
    steps = hmm_time_steps(t.values, time_label="center")
    tag_t = pd.to_datetime(t[0]) + pd.to_timedelta([0, 1, 2, 24, 25, 48], unit="h")
    tag = xr.Dataset(
        {"pressure": ("time", [10.0, 30.0, 5.0, 80.0, np.nan, 20.0])},
        coords={"time": tag_t},
    )
    reshaped = reshape_by_steps(tag, steps)
    deepest = reshaped["pressure"].max("obs")
    expected = lt.bathy_term(deepest, grid, filled_depth_std_m=10)
    for given in (reshaped, reshaped["pressure"]):
        out = lt.bathy_term(given, grid, filled_depth_std_m=10)
        np.testing.assert_array_equal(out.values, expected.values)
        np.testing.assert_array_equal(
            out["has_pdf_bathy"].values, expected["has_pdf_bathy"].values
        )
    # the plain max-depth input still works; a step without record is neutral
    plain = lt.bathy_term(fish([30.0, 80.0, 20.0]), grid, filled_depth_std_m=10)
    np.testing.assert_array_equal(plain.values, expected.values)


def test_bathy_without_record_is_one_and_land_is_nan(grid, leaves):
    out = lt.bathy_term(fish([np.nan, 50.0]), grid, filled_depth_std_m=10)
    assert out["has_pdf_bathy"].values.tolist() == [0, 1]
    assert (out.values[0, ~leaves.blocked] == 1.0).all()
    assert np.isnan(out.values[:, leaves.blocked]).all()


def test_bathy_margin_and_ssh_shift_the_fish_depth(grid, leaves):
    base = lt.bathy_term(fish([120.0]), grid, filled_depth_std_m=10)
    eta = xr.DataArray(
        np.full((1, len(leaves)), 3.0),
        dims=("time", "cells"),
        coords={"time": times(1), "zuniq": ("cells", leaves.zuniq)},
    )
    shifted = lt.bathy_term(fish([120.0]), grid, filled_depth_std_m=10, ssh=eta)
    by_margin = lt.bathy_term(fish([120.0]), grid, filled_depth_std_m=10, margin_m=3.0)
    same = lt.bathy_term(fish([117.0]), grid, filled_depth_std_m=10)
    water = ~leaves.blocked
    np.testing.assert_allclose(shifted.values[:, water], same.values[:, water])
    np.testing.assert_allclose(by_margin.values[:, water], same.values[:, water])
    assert (base.values[:, water] <= same.values[:, water] + 1e-12).all()
    margin = lt.bathy_term(fish([120.0]), grid, filled_depth_std_m=10, margin_m=15.0)
    assert (margin.values[:, water] >= base.values[:, water] - 1e-12).all()
    assert (margin.values[:, water] > base.values[:, water]).any()


def test_bathy_one_level_matches_the_uniform_histogram_term(flat):
    leaves = read_leaf_set(flat)
    water = ~leaves.blocked
    shares = {float(k[1:]): k for k in ("d20", "d40", "d60", "d80", "d100", "d120")}
    knots = np.array(sorted(shares))
    table = np.stack([flat[f"depth_{shares[k]}"].values for k in knots], 1)
    keep = water & np.isfinite(table).all(1)
    pressure = np.array([[10.0, 35.0, 77.0, 99.0, 150.0]]).T[:, :, None]  # (T, 1, 1)
    deepest = pressure[:, 0, 0]
    xe = np.zeros((deepest.size, int(keep.sum())))
    reference = bathy.compute_pdf_bathy_numba_like_numpy(
        np.ascontiguousarray(table[keep]),
        np.broadcast_to(pressure, (deepest.size, int(keep.sum()), 1)).copy(),
        xe,
        knots,
    )
    out = lt.bathy_term(fish(deepest), flat, filled_depth_std_m=10, shares=shares)
    got = out.values[:, keep]
    # the uniform term does not know the deepest pixel: compare where the fish is not
    # deeper than every pixel of the leaf
    low = flat["depth_min"].values[keep][None, :]
    ok = (deepest[:, None] <= flat["depth_max"].values[keep][None, :]) & (
        deepest[:, None] > low
    )
    np.testing.assert_allclose(got[ok], reference[ok], rtol=1e-12, atol=1e-14)
    assert ok.sum() > 15
    # a fish not deeper than the shallowest pixel is possible (1); the uniform term
    # interpolates the histogram between two thresholds, so it gives a little less
    above = deepest[:, None] <= low
    assert above.sum() > 0
    assert (got[above] == 1.0).all() and (reference[above] <= 1.0 + 1e-12).all()


# --------------------------------------------------------------------------
# tide
# --------------------------------------------------------------------------


def random_constants(leaves, seed=0):
    rng = np.random.default_rng(seed)
    n = len(leaves)
    values = rng.uniform(0.05, 2.0, (4, n)) * np.exp(1j * rng.uniform(0, 6.28, (4, n)))
    return values


@pytest.mark.parametrize("method", ["still", "pedersen"])
def test_tide_one_level_leaf_set_equals_the_uniform_path(
    flat,
    synthetic_astronomy,  # noqa: F811
    method,  # noqa: F811
):
    leaves = read_leaf_set(flat)
    water = ~leaves.blocked
    consts = random_constants(leaves)
    names = ["M2", "S2", "K1", "O1"]
    leaf_const = th.harmonic_constants_dataset(
        consts, names, th.make_leaf_ids(leaves.zuniq, "WGS84")
    )
    nested = th.make_cell_ids(leaves.ids, int(leaves.levels[0]), "WGS84")
    uniform_const = th.harmonic_constants_dataset(consts, names, nested)
    record = _synthetic_record(leaf_const, int(np.flatnonzero(water)[10]), days=3)
    wc = np.asarray(flat["depth_mean"].values, float)
    if method == "still":
        kw, ref_kw = {"sigma": 0.3}, {"sigma": 0.3}
        ref = th.still_tag_tide_likelihood(
            record, uniform_const, water_column=wc, ocean_mask=water, **ref_kw
        )["pdf"]
    else:
        kw = {"tide_found": flags(record)}
        ref = th.pedersen_tide_likelihood(
            record, uniform_const, wc, ocean_mask=water, **kw
        )["pdf"]
    term = lt.tide_term(
        record,
        leaf_const.chunk({"cells": 41}),
        flat,
        method=method,
        cell_chunk=17,
        **kw,
    )
    # one chunk per step: 3 days, plus the step of the last raw sample (00:00, Pedersen)
    assert set(term.chunksizes["time"]) == {1}
    assert term.sizes["time"] == (3 if method == "still" else 4)
    assert len(term.chunksizes["cells"]) > 1 and max(term.chunksizes["cells"]) == 17
    assert term.name == "pdf_tide" and "zuniq" in term.coords
    np.testing.assert_allclose(term.values, ref.values, rtol=1e-12, atol=0)
    assert term["has_pdf_tide"].dims == ("time",)
    assert (term.values[:, ~water] == 0).all() or np.isnan(term.values[:, ~water]).all()


@pytest.mark.parametrize("method", ["still", "pedersen"])
def test_tide_missing_water_leaf_gets_mean(
    grid,
    leaves,
    synthetic_astronomy,  # noqa: F811
    method,
):
    water = np.flatnonzero(~leaves.blocked)
    source, missing, excluded = water[:3]
    values = random_constants(leaves)
    values[:, missing] = np.nan + 1j * np.nan
    const = th.harmonic_constants_dataset(
        values, ["M2", "S2", "K1", "O1"], th.make_leaf_ids(leaves.zuniq, "WGS84")
    )
    record = _synthetic_record(
        const, source, days=3, depth=float(grid.depth_mean[source])
    )
    mask = ~leaves.blocked
    mask[excluded] = False
    options = {"sigma": 0.3} if method == "still" else {"tide_found": flags(record)}
    term = lt.tide_term(
        record, const, grid, method=method, ocean_mask=mask, cell_chunk=17, **options
    ).compute()
    used = term.has_pdf_tide.values.astype(bool)
    assert used.any()
    available = mask & np.isfinite(grid.depth_mean.values)
    available[missing] = False
    area = lt._ha().leaf_area(zuniq=leaves.zuniq, ellipsoid=leaves.ellipsoid)
    weight = (area * leaves.wet_fraction)[available]
    expected = np.average(term.values[used][:, available], axis=1, weights=weight)
    assert (expected > 0).all()
    np.testing.assert_allclose(term.values[used, missing], expected)
    np.testing.assert_array_equal(term.values[:, excluded], 0)
    np.testing.assert_allclose(term.sum("cells"), 1.0)


@pytest.mark.parametrize("method", ["still", "pedersen"])
def test_tide_window_on_the_hourly_hmm_steps(
    flat,
    synthetic_astronomy,  # noqa: F811
    method,
):
    """Hourly HMM steps: a 25 h window gives evidence, on the labels of the steps."""
    from pangeo_fish import time_steps

    leaves = read_leaf_set(flat)
    consts = random_constants(leaves)
    leaf_const = th.harmonic_constants_dataset(
        consts, ["M2", "S2", "K1", "O1"], th.make_leaf_ids(leaves.zuniq, "WGS84")
    )
    cell = int(np.flatnonzero(~leaves.blocked)[10])
    record = _synthetic_record(leaf_const, cell, days=3)
    days = pd.date_range(record.index[0].floor("D"), periods=4, freq="1D")
    steps = time_steps.hmm_time_steps(
        days.values, time_label="start", hmm_time_step="1h"
    )
    options = dict(window="25h", steps=steps, freq="1h")
    if method == "still":
        options["sigma"] = 0.3
    else:
        options["tide_found"] = th.still_tag_tide_likelihood(
            record,
            leaf_const,
            sigma=0.3,
            water_column=np.asarray(flat["depth_mean"].values, float),
            window="25h",
            steps=steps,
        )["tide_found"]
    term = lt.tide_term(
        record, leaf_const.chunk({"cells": 41}), flat, method=method, **options
    )
    np.testing.assert_array_equal(term["time"].values, steps["time"].values)
    assert int(term["has_pdf_tide"].sum()) > 20
    np.testing.assert_allclose(term.sum("cells").values, 1.0)


def test_tide_harmonic_equals_the_cell_likelihood(
    grid,
    leaves,
    synthetic_astronomy,  # noqa: F811
    monkeypatch,
):
    from pangeo_fish.tests.test_tide_healpix import OMEGA_DEG_PER_HOUR

    monkeypatch.setattr(
        th,
        "_frequencies_rad_per_hour",
        lambda names: np.radians([OMEGA_DEG_PER_HOUR[n] for n in names]),
    )
    water = np.flatnonzero(~leaves.blocked)
    source, missing = water[:2]
    values = random_constants(leaves)
    values[:, missing] = np.nan + 1j * np.nan
    const = th.harmonic_constants_dataset(
        values, ["M2", "S2", "K1", "O1"], th.make_leaf_ids(leaves.zuniq, "WGS84")
    )
    record = _synthetic_record(const, source, days=10, noise=0.3)
    options = dict(window="5D", time_step="1D", constituents=("M2", "K1"))
    term = lt.tide_term(
        record, const, grid, method="harmonic", cell_chunk=17, **options
    ).compute()
    ref = th.harmonic_tide_likelihood(
        record, const, ocean_mask=~leaves.blocked, missing_cells="nan", **options
    )
    used = term.has_pdf_tide.values.astype(bool)
    assert used.any()
    np.testing.assert_array_equal(used, ref["tide_found"].values.astype(bool))
    evaluated = np.isfinite(values).all(axis=0) & ~leaves.blocked
    # the leaves with constants keep the cell likelihood up to the fill normalisation
    scale = term.values[used][:, evaluated].sum(1) / ref["pdf"].values[used][
        :, evaluated
    ].sum(1)
    np.testing.assert_allclose(
        term.values[used][:, evaluated],
        ref["pdf"].values[used][:, evaluated] * scale[:, None],
        rtol=1e-10,
    )
    assert (term.values[used, missing] > 0).all()
    np.testing.assert_allclose(term.sum("cells"), 1.0)
    with pytest.raises(ValueError, match="harmonic"):
        lt.tide_term(record, const, grid, method="other")
    with pytest.raises(ValueError, match="water_column"):
        lt.tide_term(
            record, const, grid, method="harmonic", water_column=1.0, **options
        )


def test_tide_refuses_constants_on_other_leaves(grid, leaves):
    ids = th.make_leaf_ids(leaves.zuniq[::-1].copy(), "WGS84")
    const = th.harmonic_constants_dataset(
        random_constants(leaves), ["M2", "S2", "K1", "O1"], ids
    )
    with pytest.raises(ValueError, match="not on the leaves"):
        lt.tide_term(pd.Series([1.0]), const, grid)


# --------------------------------------------------------------------------
# initial and final: mass
# --------------------------------------------------------------------------


def reference_mass(leaves, lon, lat, sigma_km, sub=3):
    """Mass by brute force: every leaf cut into 4**sub children below the finest level,
    the value at the child centre, the distance of the point to the centre (numpy)."""
    fine_level = int(leaves.levels.max()) + sub
    pos = healpix_geo.nested.lonlat_to_healpix(
        np.array([lon]), np.array([lat]), 29, ellipsoid="WGS84"
    )
    total = np.zeros(len(leaves))
    for i in np.flatnonzero(~leaves.blocked):
        k = fine_level - int(leaves.levels[i])
        kids = (np.uint64(leaves.ids[i]) << np.uint64(2 * k)) + np.arange(
            4**k, dtype="uint64"
        )
        c_lon, c_lat = healpix_geo.nested.healpix_to_lonlat(
            kids, fine_level, ellipsoid="WGS84"
        )
        at29 = healpix_geo.nested.lonlat_to_healpix(c_lon, c_lat, 29, ellipsoid="WGS84")
        d = healpix_geo.nested.geodesic_distances(
            pos, at29[None, :], 29, ellipsoid="WGS84"
        )[0]
        total[i] = np.exp(-0.5 * (d / (sigma_km * 1000)) ** 2).mean() * 4.0 ** (
            -int(leaves.levels[i])
        )
    return total / total.sum()


def test_mass_matches_a_fine_integration_on_mixed_levels(grid, leaves):
    pos = {"longitude": 3.05, "latitude": 51.28}
    mass = lt.gaussian_mass_on_leaves(grid, pos, 6.0, wet_fraction=False)
    # the generic entry point is the release mass over the water part
    wet = normal_at(grid, pos, 6.0)
    np.testing.assert_allclose(
        wet.values,
        lt.gaussian_mass_on_leaves(grid, pos, 6.0).values,
    )
    assert mass.dims == ("cells",) and "zuniq" in mass.coords
    assert mass.values.sum() == pytest.approx(1.0)
    assert (mass.values[leaves.blocked] == 0).all()
    ref = reference_mass(leaves, 3.05, 51.28, 6.0, sub=2)
    big = ref > 1e-4
    np.testing.assert_allclose(mass.values[big], ref[big], rtol=0.02)
    assert np.abs(mass.values - ref).sum() < 0.01
    # more than one level carries mass
    assert len(np.unique(leaves.levels[mass.values > 1e-3])) >= 2


def test_mass_of_a_coarse_and_a_fine_leaf_at_the_same_distance_is_proportional_to_area(
    leaves,
):
    # a very wide Gaussian is flat over the leaves: the mass is the area share
    sigma = 4000.0
    free = np.flatnonzero(~leaves.blocked)
    mass = lt.gaussian_mass_on_leaves(
        leaves, {"longitude": 3.1, "latitude": 51.25}, sigma, wet_fraction=False
    )
    area = 4.0 ** (-leaves.levels.astype(float))
    coarse = free[leaves.levels[free] == 10][:5]
    fine = free[leaves.levels[free] == 12][:5]
    ratio = (mass.values[coarse].mean() / mass.values[fine].mean()) / (
        area[coarse].mean() / area[fine].mean()
    )
    assert ratio == pytest.approx(1.0, rel=0.01)  # not 1: the centre value would be


def test_mass_refuses_a_position_far_from_the_water(leaves):
    with pytest.raises(ValueError, match="no water leaf"):
        lt.gaussian_mass_on_leaves(leaves, {"longitude": 10.0, "latitude": 40.0}, 5.0)
    assert lt.gaussian_mass_on_leaves(leaves, {}, 5.0) is None


def test_mass_accepts_a_pint_sigma_and_wet_fraction(grid):
    pos = {"longitude": 3.1, "latitude": 51.25}
    a = lt.gaussian_mass_on_leaves(grid, pos, ureg.Quantity(5.0, "km"))
    b = lt.gaussian_mass_on_leaves(grid, pos, 5.0)
    np.testing.assert_allclose(a.values, b.values)
    c = lt.gaussian_mass_on_leaves(grid, pos, 5.0, wet_fraction=False)
    assert c.values.sum() == pytest.approx(1.0) and not np.allclose(c.values, b.values)


# --------------------------------------------------------------------------
# acoustic
# --------------------------------------------------------------------------


def receiver_tag(lon, lat, hours=4, detect=True, start="2023-08-01"):
    times_ = pd.date_range(start, periods=hours, freq="1D")
    deployment = np.array([7] * 1 if detect else [], dtype=int)
    acoustic_ds = xr.Dataset(
        coords={"time": ("time", times_[: deployment.size])},
        data_vars={"deployment_id": ("time", deployment)},
    )
    stations = xr.Dataset(
        coords={"deployment_id": ("deployment_id", [7])},
        data_vars={
            "deploy_time": ("deployment_id", [pd.Timestamp("2023-07-01")]),
            "recover_time": ("deployment_id", [pd.Timestamp("2023-09-01")]),
            "deploy_longitude": ("deployment_id", [lon]),
            "deploy_latitude": ("deployment_id", [lat]),
        },
    )
    return xr.DataTree.from_dict({"acoustic": acoustic_ds, "stations": stations})


def boundary_receiver(leaves, radius_m=3000.0):
    """A receiver at the centre of a leaf, and a leaf of another level that the disc
    also reaches (some of its area is within the radius): ``(other, centre)``."""
    radius_deg = np.degrees(radius_m / 6378137.0)  # same conversion as the uniform code
    for centre in np.flatnonzero(~leaves.blocked & (leaves.levels == 11)):
        share = acoustic._cone_leaves(
            leaves.zuniq,
            (leaves.lon[centre], leaves.lat[centre]),
            radius_deg,
            "WGS84",
            radius_m=radius_m,
        )
        other = np.flatnonzero(
            (share > 0) & ~leaves.blocked & (leaves.levels != leaves.levels[centre])
        )
        if other.size:
            return other[0], centre
    raise AssertionError("no leaf at the boundary of two levels in the fixture")


def dense_distances(leaves, i, lon, lat, extra=5):
    """Distances (m) from a point to the centres of the descendants of leaf ``i`` taken
    ``extra`` levels down (a sampling much denser than the one of the code)."""
    level = int(leaves.levels[i]) + extra
    kids = (np.uint64(leaves.ids[i]) << np.uint64(2 * extra)) + np.arange(
        4**extra, dtype="uint64"
    )
    c_lon, c_lat = healpix_geo.nested.healpix_to_lonlat(kids, level, ellipsoid="WGS84")
    at29 = healpix_geo.nested.lonlat_to_healpix(c_lon, c_lat, 29, ellipsoid="WGS84")
    pos = healpix_geo.nested.lonlat_to_healpix(
        np.array([lon]), np.array([lat]), 29, ellipsoid="WGS84"
    )
    return healpix_geo.nested.geodesic_distances(
        pos, at29[None, :], 29, ellipsoid="WGS84"
    )[0]


def masks_for(grid, lon, lat, radius_km=3.0):
    stations = receiver_tag(lon, lat)["stations"].to_dataset()
    return acoustic.deployment_reception_masks(
        stations, grid[["zuniq"]], ureg.Quantity(radius_km, "km")
    )


def test_reception_masks_on_leaves_use_the_overlap_with_the_disc(grid, leaves):
    # an INDEPENDENT expectation: dense sampling of every leaf, not the code's
    fine, coarse = boundary_receiver(leaves)
    lon, lat = leaves.lon[coarse], leaves.lat[coarse]
    masks = masks_for(grid, lon, lat)
    assert masks.dims == ("deployment_id", "cells") and "zuniq" not in masks.coords
    share = masks.sel(deployment_id=7).values
    assert ((share >= 0) & (share <= 1)).all()
    assert share[fine] > 0 and share[coarse] > 0
    assert np.unique(leaves.levels[share > 0]).size >= 2
    # every water leaf near the receiver: share = dense fraction within 3 km
    near = np.flatnonzero(~leaves.blocked)
    for i in near:
        d = dense_distances(leaves, i, lon, lat, extra=4)
        if d.min() < 8000:
            ref = float((d <= 3000.0).mean())
            assert share[i] == pytest.approx(ref, abs=0.06), i
    # an out-of-range coarse leaf that touches the disc at its own level (the old
    # selection) is not selected: its nearest point is farther than the radius
    out = None
    for f in np.flatnonzero(~leaves.blocked & (leaves.levels == 12)):
        m = masks_for(grid, leaves.lon[f], leaves.lat[f]).sel(deployment_id=7).values
        deg = np.degrees(3000.0 / 6378137.0)
        for c in np.flatnonzero(~leaves.blocked & (leaves.levels == 10)):
            cells, _, _ = healpix_geo.nested.cone_coverage(
                (leaves.lon[f], leaves.lat[f]),
                deg,
                10,
                delta_depth=0,
                ellipsoid="WGS84",
                flat=True,
            )
            if np.isin(leaves.ids[c], cells) and m[c] == 0:
                d = dense_distances(leaves, c, leaves.lon[f], leaves.lat[f])
                assert d.min() > 3000.0  # truly out of range
                out = c
                break
        if out is not None:
            break
    assert out is not None, "no out-of-range coarse leaf among the old candidates"


def test_a_partly_covered_coarse_leaf_gets_a_share_between_0_and_1(grid, leaves):
    k = int(np.flatnonzero(~leaves.blocked & (leaves.levels == 10))[0])
    lon, lat = leaves.lon[k], leaves.lat[k]
    share = masks_for(grid, lon, lat).sel(deployment_id=7).values
    area = float(
        lt._ha().leaf_area(zuniq=leaves.zuniq[k : k + 1], ellipsoid="WGS84")[0]
    )
    ref = float((dense_distances(leaves, k, lon, lat) <= 3000.0).mean())
    assert 0.0 < share[k] < 1.0
    assert share[k] == pytest.approx(ref, abs=0.03)
    # a disc cannot cover more of the leaf than its own area allows
    assert share[k] <= np.pi * 3000.0**2 / area * 1.02


def test_a_small_disc_on_a_coarse_water_leaf_keeps_detections(grid, leaves):
    k = int(np.flatnonzero(~leaves.blocked & (leaves.levels == 10))[0])
    lon, lat = leaves.lon[k], leaves.lat[k]
    radius_km = 0.020
    share = masks_for(grid, lon, lat, radius_km).sel(deployment_id=7)
    assert 0 < share.values[k] < 0.01
    tag = receiver_tag(lon, lat, hours=3)
    g = grid.assign_coords(time=pd.date_range("2023-08-01", periods=3, freq="1D"))
    term = acoustic.emission_probability(
        tag, g, ureg.Quantity(radius_km, "km"), time_label="center"
    ).acoustic
    assert term.has_pdf_acoustic.values[0] == 1
    assert term.values[0, k] == pytest.approx(1.0)


def test_reception_masks_one_level_equal_the_uniform_masks(flat):
    leaves = read_leaf_set(flat)
    k = int(np.flatnonzero(~leaves.blocked)[10])
    lon, lat = float(leaves.lon[k]), float(leaves.lat[k])
    stations = receiver_tag(lon, lat)["stations"].to_dataset()
    leaf = acoustic.deployment_reception_masks(
        stations, flat[["zuniq"]], ureg.Quantity(3.0, "km")
    )
    nested = th.make_cell_ids(leaves.ids, int(leaves.levels[0]), "WGS84")
    uniform = acoustic.buffer_points_cells(
        nested,
        stations["deploy_longitude"],
        stations["deploy_latitude"],
        buffer_size=3000.0,
        nside=2 ** int(leaves.levels[0]),
        ellipsoid="WGS84",
        intersect=True,
    )
    np.testing.assert_array_equal(leaf.values, uniform.values)
    assert leaf.values.sum() > 1


@pytest.mark.parametrize("nondetections", ["mask", "ignore"])
def test_emission_probability_on_leaves(grid, leaves, nondetections):
    fine, coarse = boundary_receiver(leaves)
    lon, lat = leaves.lon[coarse], leaves.lat[coarse]
    tag = receiver_tag(lon, lat, hours=3)
    g = grid[["mask"]].assign_coords(
        time=("time", pd.date_range("2023-08-01", periods=3, freq="1D"))
    )
    # time bounds: one-day steps (as the grid of the pipeline)
    out = acoustic.emission_probability(
        tag,
        g,
        ureg.Quantity(3.0, "km"),
        nondetections=nondetections,
        time_label="center",
    )["acoustic"]
    assert out.dims == ("time", "cells")
    share = (
        acoustic.deployment_reception_masks(
            tag["stations"].to_dataset(), g[["zuniq"]], ureg.Quantity(3.0, "km")
        )
        .sel(deployment_id=7)
        .values
    )
    inside = (share > 0) & ~leaves.blocked
    p = out.values
    # normalised over all leaves, then masked (as the uniform term): a land leaf in
    # range takes its share away
    assert (np.nansum(p, 1) <= 1.0 + 1e-12).all() and (np.nansum(p, 1) > 0.3).all()
    # the day of the detection: only the leaves in range, proportional to the share
    # of the leaf in range (a partly covered leaf is less likely)
    assert (p[0, ~inside & ~leaves.blocked] == 0).all()
    assert np.allclose(p[0, inside] / share[inside], (p[0, inside] / share[inside])[0])
    assert 0 < share[inside].min() < share[inside].max() <= 1.0 + 1e-12
    if nondetections == "mask":
        # a day without detection excludes the leaves mostly in range (share above
        # overlap_threshold 0.5), the others are equal (NaN: what the uniform term
        # gives to the cells it excludes)
        excluded = inside & (share > 0.5)
        assert excluded.any() and np.isnan(p[1, excluded]).all()
        others = ~excluded & ~leaves.blocked
        assert np.allclose(p[1, others], p[1, others][0])
        assert out["has_pdf_acoustic"].values.tolist() == [1, 1, 1]
    else:
        assert out["has_pdf_acoustic"].values.tolist() == [1, 0, 0]
    assert inside[fine]


# --------------------------------------------------------------------------
# combination and regression against the uniform pipeline
# --------------------------------------------------------------------------


def test_one_level_temperature_and_bathy_match_the_uniform_pipeline(flat):
    """The leaf terms and the uniform ones, on the same cells, give the same numbers."""
    leaves = read_leaf_set(flat)
    water = ~leaves.blocked
    rng = np.random.default_rng(5)
    diff = rng.normal(0, 1.5, (3, len(leaves)))
    diff[:, ~water] = np.nan
    diff_leaf = xr.DataArray(
        diff,
        dims=("time", "cells"),
        coords={"time": times(3), "zuniq": ("cells", leaves.zuniq)},
    )
    shares = {float(k[1:]): k for k in ("d20", "d40", "d60", "d80", "d100", "d120")}
    terms = {
        "pdf": lt.temperature_term(diff_leaf, flat, differences_std=STD),
        "pdf_bathy": lt.bathy_term(
            fish([15.0, 55.0, 90.0]), flat, filled_depth_std_m=5, shares=shares
        ),
    }
    got = lt.emission_on_leaves(flat, terms)

    # the uniform path: the same arrays on the nested cells of the same level
    level = int(leaves.levels[0])
    uni = (
        diff_leaf.rename(cells="cells")
        .drop_vars("zuniq")
        .assign_coords(
            cell_ids=(
                "cells",
                leaves.ids.astype("int64"),
                {"level": level, "ellipsoid": "WGS84"},
            )
        )
    )
    pdf_u = normal(uni, mean=0, std=STD, dims=["cells"])
    bathy_u = (
        terms["pdf_bathy"]
        .drop_vars("zuniq")
        .assign_coords(
            cell_ids=(
                "cells",
                leaves.ids.astype("int64"),
                {"level": level, "ellipsoid": "WGS84"},
            )
        )
    )
    ds_u = xr.Dataset(
        {"pdf": pdf_u, "pdf_bathy": bathy_u, "mask": ("cells", water)},
        coords={
            "has_pdf_temperature": ("time", [1, 1, 1]),
            "longitude": ("cells", leaves.lon, {"standard_name": "longitude"}),
            "latitude": ("cells", leaves.lat, {"standard_name": "latitude"}),
        },
    )
    ref = combine_emission_pdf(ds_u)["pdf_normalized"]
    a = got["pdf_normalized"].values
    b = ref.values
    np.testing.assert_allclose(a[:, water], b[:, water], rtol=1e-12, atol=0)
    # the descriptors of the leaves are not terms
    assert "depth_mean" not in got.data_vars and "wet_fraction" in got
    np.testing.assert_allclose(np.nansum(a, 1), 1.0)


def test_combination_neutralises_the_steps_without_evidence(grid, leaves):
    n = 5
    diff = xr.DataArray(
        np.full((n, len(leaves)), np.nan),
        dims=("time", "cells"),
        coords={"time": times(n), "zuniq": ("cells", leaves.zuniq)},
    )
    diff[:4] = 0.5  # no model value at the last step
    terms = {
        "pdf": lt.temperature_term(diff, grid, differences_std=STD),
        "pdf_bathy": lt.bathy_term(
            fish([60.0, 60.0, 60.0, np.nan, 60.0]), grid, filled_depth_std_m=10
        ),
    }
    with pytest.warns(UserWarning, match="no evidence"):
        out = lt.emission_on_leaves(grid, terms)["pdf_normalized"]
    water = ~leaves.blocked
    bathy_only = terms["pdf_bathy"].values[4, water]
    np.testing.assert_allclose(out.values[4, water], bathy_only / bathy_only.sum())
    # step 3: the temperature alone (bathy neutral)
    temp_only = terms["pdf"].values[3, water]
    np.testing.assert_allclose(out.values[3, water], temp_only / temp_only.sum())


# --------------------------------------------------------------------------
# review fixes: depth lower bound, SSH labels, missing depth, final, missing leaves
# --------------------------------------------------------------------------


def test_a_fish_shallower_than_depth_min_is_possible_on_every_path(grid, leaves):
    ds = grid.copy()
    n = len(leaves)
    for name in ("mean", "min", "max"):
        ds[f"depth_{name}"] = ("cells", np.full(n, 20.0))
    ds["depth_std"] = ("cells", np.zeros(n))
    ds["depth_filled"] = ("cells", np.zeros(n, dtype=bool))
    ds["depth_d50"] = ("cells", np.zeros(n))  # no pixel deeper than 50 m
    ds["depth_d150"] = ("cells", np.zeros(n))
    water = ~leaves.blocked
    for shares in (None, {50.0: "d50", 150.0: "d150"}):
        out = lt.bathy_term(
            fish([10.0, 30.0]), ds, filled_depth_std_m=10, shares=shares
        )
        assert (out.values[0, water] == 1.0).all(), shares
        assert out.values[1, water] == pytest.approx(1e-14), shares


def ssh_series(leaves, values, order=1):
    return xr.DataArray(
        np.asarray(values, float),
        dims="time",
        coords={"time": times(len(values))},
    ).isel(time=slice(None, None, order))


def test_ssh_is_aligned_by_time_label_not_by_position(grid, leaves):
    water = ~leaves.blocked
    eta = ssh_series(leaves, [0.0, 10.0, 25.0])
    f = fish([60.0, 60.0, 60.0])
    spatial_eta = (
        eta.expand_dims(cells=len(leaves))
        .assign_coords(zuniq=("cells", leaves.zuniq))
        .chunk({"time": 2, "cells": 41})
    )
    a = lt.bathy_term(
        f.chunk({"time": 2}),
        grid,
        filled_depth_std_m=10,
        ssh=spatial_eta,
        time_chunk=1,
        cell_chunk=17,
    )
    assert a.chunksizes["time"] == (1, 1, 1)
    assert len(a.chunksizes["cells"]) > 1 and max(a.chunksizes["cells"]) == 17
    # the same series, stored in reverse order with its labels
    b = lt.bathy_term(f, grid, filled_depth_std_m=10, ssh=eta.isel(time=[2, 1, 0]))
    np.testing.assert_array_equal(a.values[:, water], b.values[:, water])
    # and it is the tide of each label: step k equals the fish at 60 - eta_k
    ref = lt.bathy_term(fish([60.0, 50.0, 35.0]), grid, filled_depth_std_m=10)
    np.testing.assert_allclose(a.values[:, water], ref.values[:, water])
    assert a["ssh_missing"].values.sum() == 0
    # labels that match no time step are an error
    far = eta.assign_coords(time=eta["time"] + pd.Timedelta("100D"))
    with pytest.raises(ValueError, match="SSH time label"):
        lt.bathy_term(f, grid, filled_depth_std_m=10, ssh=far)


def test_a_missing_ssh_step_is_the_depth_term_without_tide(grid, leaves):
    water = ~leaves.blocked
    eta = ssh_series(leaves, [0.0, np.nan, 25.0])
    f = fish([60.0, 60.0, 60.0])
    out = lt.bathy_term(f, grid, filled_depth_std_m=10, ssh=eta)
    notide = lt.bathy_term(f, grid, filled_depth_std_m=10)
    np.testing.assert_array_equal(out.values[1, water], notide.values[1, water])
    assert out["ssh_missing"].values.sum() == 1
    # a label only in a gap longer than the tolerance: same fallback
    short = eta.isel(time=[0, 2])
    out2 = lt.bathy_term(f, grid, filled_depth_std_m=10, ssh=short, ssh_tolerance="1h")
    np.testing.assert_array_equal(out2.values[1, water], notide.values[1, water])
    assert out2["ssh_missing"].values.sum() == 1


def test_ssh_with_matching_times_but_no_values_is_neutral(grid, leaves):
    f = fish([35.0, 60.0, 75.0])
    ssh = ssh_series(leaves, [np.nan] * 3)
    actual = lt.bathy_term(f, grid, filled_depth_std_m=10, ssh=ssh)
    expected = lt.bathy_term(f, grid, filled_depth_std_m=10)
    xr.testing.assert_allclose(
        actual.compute().drop_vars("ssh_missing"),
        expected.compute().drop_vars("ssh_missing"),
    )
    assert actual["ssh_missing"].values.sum() == 3


def test_filled_depth_std_must_be_finite_and_positive_depth_must_exist(grid, leaves):
    for bad in (np.nan, np.inf, -1.0, 0.0):
        with pytest.raises(ValueError, match="filled_depth_std_m"):
            lt.bathy_term(fish([30.0]), grid, filled_depth_std_m=bad)
    ds = grid.copy()
    k = int(np.flatnonzero(~leaves.blocked)[5])
    for name in ("mean", "std", "min", "max"):
        v = ds[f"depth_{name}"].values.copy()
        v[k] = np.nan
        ds[f"depth_{name}"] = ("cells", v)
    ds["depth_filled"] = ("cells", np.zeros(len(leaves), dtype=bool))
    with pytest.raises(ValueError, match="fill_leaf_depth"):
        lt.bathy_term(fish([30.0]), ds, filled_depth_std_m=10)
    out = lt.bathy_term(
        fish([30.0, 400.0]), ds, filled_depth_std_m=10, allow_missing_depth=True
    )
    assert (out.values[:, k] == 1.0).all() and out.attrs["missing_depth_leaves"] == 1


def test_final_is_the_within_leaf_mean_not_the_mass(grid, leaves):
    # a nearly flat Gaussian: the likelihood of a level-10 and a level-12 leaf agree
    # (the mass of the level-10 leaf is 16 times that of the level-12 one)
    pos = {"longitude": 3.1, "latitude": 51.25}
    sigma = 4000.0
    like = lt.gaussian_likelihood_on_leaves(leaves, pos, sigma)
    mass = lt.gaussian_mass_on_leaves(leaves, pos, sigma, wet_fraction=False)
    free = np.flatnonzero(~leaves.blocked)
    coarse = free[leaves.levels[free] == 10]
    fine = free[leaves.levels[free] == 12]
    assert like.attrs["kind"] == "likelihood" and mass.attrs["kind"] == "mass"
    assert like.values[coarse].mean() / like.values[fine].mean() == pytest.approx(
        1.0, rel=0.01
    )
    assert mass.values[coarse].mean() / mass.values[fine].mean() > 10
    assert like.values.sum() == pytest.approx(1.0)
    # emission_on_leaves refuses the wrong kind in each slot
    with pytest.raises(ValueError, match="gaussian_likelihood_on_leaves"):
        lt.emission_on_leaves(grid, {}, final=mass)
    with pytest.raises(ValueError, match="gaussian_mass_on_leaves"):
        lt.emission_on_leaves(grid, {}, initial=like)


def test_initial_mass_is_over_the_water_part_by_default(grid, leaves):
    pos = {"longitude": 3.1, "latitude": 51.25}
    wet = leaves.wet_fraction
    assert wet is not None and (wet[~leaves.blocked] < 1).any()
    on = lt.gaussian_mass_on_leaves(grid, pos, 5.0)
    off = lt.gaussian_mass_on_leaves(grid, pos, 5.0, wet_fraction=False)
    water = ~leaves.blocked
    expected = off.values * wet
    np.testing.assert_allclose(on.values, expected / expected.sum())
    assert not np.allclose(on.values[water], off.values[water])


def test_a_split_cap_that_leaves_big_children_warns(leaves):
    pos = {"longitude": 3.1, "latitude": 51.25}
    with pytest.warns(RuntimeWarning, match="split cap.*level") as rec:
        lt.gaussian_mass_on_leaves(leaves, pos, 0.5, max_sub_levels=1)
    assert "child sides" in str(rec[0].message)


def _gap_diff(leaves, gap_leaf, n=2):
    diff = np.full((n, len(leaves)), 0.5)
    diff[0, gap_leaf] = np.nan
    return xr.DataArray(
        diff,
        dims=("time", "cells"),
        coords={"time": times(n), "zuniq": ("cells", leaves.zuniq)},
    )


def test_missing_leaves_modes_of_the_temperature_term(grid, leaves):
    water = np.flatnonzero(~leaves.blocked)
    j = int(water[4])
    rng = np.random.default_rng(1)
    diff = _gap_diff(leaves, j)
    diff.values[:, water] += rng.normal(0, 1, (2, water.size))
    diff.values[0, j] = np.nan
    diff.values[:, leaves.blocked] = np.nan  # land
    ref = normal(diff, mean=0, std=STD, dims=["cells"]).values
    others = np.setdiff1d(water, [j])
    mean = lt.temperature_term(diff, grid, differences_std=STD)  # default "mean"
    area = lt._ha().leaf_area(zuniq=leaves.zuniq, ellipsoid=leaves.ellipsoid)
    wet_area = area * leaves.wet_fraction
    expected = np.average(ref[0, others], weights=wet_area[others])
    assert mean.values[0, j] == pytest.approx(expected)
    np.testing.assert_array_equal(mean.values[1], ref[1])
    assert mean["filled_leaves"].values.tolist() == [1, 0]
    assert mean["has_pdf_temperature"].values.tolist() == [1, 1]
    assert np.isnan(mean.values[:, leaves.blocked]).all()
    keep = lt.temperature_term(diff, grid, differences_std=STD, missing_leaves="nan")
    assert np.isnan(keep.values[0, j]) and keep[
        "has_pdf_temperature"
    ].values.tolist() == [1, 1]
    drop = lt.temperature_term(
        diff, grid, differences_std=STD, missing_leaves="drop_step"
    )
    assert drop["has_pdf_temperature"].values.tolist() == [0, 1]
    with pytest.raises(ValueError, match="missing_leaves"):
        lt.temperature_term(diff, grid, differences_std=STD, missing_leaves="x")


def test_temperature_extra_dimensions_keep_a_time_only_flag(grid, leaves):
    k = np.flatnonzero(~leaves.blocked)[0]
    diff = (
        _gap_diff(leaves, k).expand_dims(segment=["valid", "missing"]).copy(deep=True)
    )
    diff.loc[{"segment": "missing", "time": diff.time.values[0]}] = np.nan
    term = lt.temperature_term(
        diff.chunk({"time": 1, "cells": 41}), grid, differences_std=STD
    )
    assert term.dims == ("segment", "time", "cells")
    assert term.has_pdf_temperature.dims == ("time",)
    np.testing.assert_array_equal(term.has_pdf_temperature, [1, 1])
    assert term["filled_leaves"].values.tolist() == [1, 0]
    np.testing.assert_array_equal(term.values[1, 0, ~leaves.blocked], 1)
    assert np.isnan(term.values[:, :, leaves.blocked]).all()
    combined = lt.emission_on_leaves(grid, {"pdf": term}).pdf_normalized
    np.testing.assert_allclose(combined.sum("cells"), 1.0)


@pytest.mark.parametrize("use_grid_time", [True, False])
def test_combination_keeps_the_tracking_dates_and_recapture(
    grid, leaves, use_grid_time
):
    k = int(np.flatnonzero(~leaves.blocked)[0])
    diff = _gap_diff(leaves, k, n=4)
    term = lt.temperature_term(diff, grid, differences_std=STD)
    tide_time = pd.date_range(diff.time.values[0], periods=7, freq="1D")
    tide = (
        xr.full_like(term.drop_vars(["has_pdf_temperature", "filled_leaves"]), 1.0)
        .reindex(time=tide_time[2:], fill_value=1.0)
        .assign_coords(has_pdf_tide=("time", [1] * 5))
    )
    final = xr.zeros_like(diff.isel(time=0, drop=True))
    final[{"cells": k}] = 1.0
    if use_grid_time:
        grid = grid.assign_coords(time=diff.time)
    out = lt.emission_on_leaves(grid, {"pdf_tide": tide, "pdf": term}, final=final)
    np.testing.assert_array_equal(out.time.values, diff.time.values)
    result = out.pdf_normalized.values
    assert result[-1, k] == pytest.approx(1.0)
    assert (result[:-1, k] < 1).all()


def test_a_nan_leaf_does_not_remove_the_only_leaf_the_receiver_reaches(grid, leaves):
    water = np.flatnonzero(~leaves.blocked)
    j = int(water[4])
    diff = _gap_diff(leaves, j)
    acoustic_term = np.zeros((2, len(leaves)))
    acoustic_term[:, j] = 1.0
    acoustic_term[:, leaves.blocked] = np.nan
    ac = xr.DataArray(
        acoustic_term,
        dims=("time", "cells"),
        coords={
            "time": times(2),
            "zuniq": ("cells", leaves.zuniq),
            "has_pdf_acoustic": ("time", [1, 1]),
        },
    )
    with_mean = lt.temperature_term(diff, grid, differences_std=STD)
    out = lt.emission_on_leaves(grid, {"pdf": with_mean, "acoustic": ac})
    assert out["pdf_normalized"].values[0, j] == pytest.approx(1.0)
    removed = lt.temperature_term(diff, grid, differences_std=STD, missing_leaves="nan")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gone = lt.emission_on_leaves(grid, {"pdf": removed, "acoustic": ac})
    assert not gone["pdf_normalized"].values[0, j] > 0  # NaN or 0: the mass is lost


# --------------------------------------------------------------------------
# end to end
# --------------------------------------------------------------------------


def test_terms_to_track_end_to_end(
    grid,
    leaves,
    tmp_path,
    synthetic_astronomy,  # noqa: F811
):
    n_steps = 4
    water = ~leaves.blocked
    t = times(n_steps)
    centre = np.array([3.05, 51.27])
    # temperature: the tag temperature is the one at the release leaf, the model
    # decreases to the east
    rng = np.random.default_rng(1)
    diff = (leaves.lon - centre[0])[None, :] * 20 + rng.normal(
        0, 0.1, (n_steps, len(leaves))
    )
    diff[:, ~water] = np.nan
    temperature = lt.temperature_term(
        xr.DataArray(
            diff,
            dims=("time", "cells"),
            coords={"time": t, "zuniq": ("cells", leaves.zuniq)},
        ),
        grid,
        differences_std=1.0,
    )
    consts = th.harmonic_constants_dataset(
        random_constants(leaves, 2),
        ["M2", "S2", "K1", "O1"],
        th.make_leaf_ids(leaves.zuniq, "WGS84"),
    )
    eta = th.predict_tide(consts, t.values)
    eta = xr.DataArray(
        np.nan_to_num(eta.values),
        dims=("time", "cells"),
        coords={"time": t, "zuniq": ("cells", leaves.zuniq)},
    )
    bathy_term = lt.bathy_term(
        fish([40.0, 60.0, 80.0, 60.0]),
        grid,
        filled_depth_std_m=10,
        ssh=eta,
        margin_m=5.0,
    )
    pos = {"longitude": centre[0], "latitude": centre[1]}
    initial = normal_at(grid, pos, 8.0)
    final = lt.gaussian_likelihood_on_leaves(
        grid, {"longitude": 3.0, "latitude": 51.3}, 8.0
    )
    # tide of a tag on the seabed over the whole record
    record = _synthetic_record(consts, int(np.flatnonzero(water)[10]), days=n_steps)
    tide = lt.tide_term(record, consts, grid, sigma=0.3)
    # one detection, at 13:00 on the first day, by a receiver at a leaf with tide
    # likelihood: it is in the step [08-01 12:00, 08-02 12:00) and agrees with the other terms
    seabed = int(np.flatnonzero(water)[24])  # where the tide term has its mass
    acoustic_term = acoustic.emission_probability(
        receiver_tag(
            leaves.lon[seabed], leaves.lat[seabed], hours=1, start="2023-08-01T13:00"
        ),
        grid[["mask"]].assign_coords(time=("time", t)),
        ureg.Quantity(5.0, "km"),
        nondetections="ignore",
        time_label="start",
    )["acoustic"]
    # the detection is counted: the first step holds the disc of the receiver, the
    # other steps are uniform
    values = acoustic_term.values[:, water]
    assert np.nanstd(values[0]) > 0
    assert np.allclose(np.nanstd(values[1:], axis=1), 0)
    emission = lt.emission_on_leaves(
        grid,
        {
            "pdf": temperature,
            "pdf_bathy": bathy_term,
            "pdf_tide": tide.assign_coords(time=t),
            "acoustic": acoustic_term,
        },
        initial=initial,
        final=final,
    )
    # NaN only where the acoustic term excludes a leaf (what the uniform term does)
    product = emission["pdf_normalized"].values[:, water]
    assert (np.isfinite(product) | np.isnan(acoustic_term.values[:, water])).all()
    assert np.isfinite(product).any(axis=1).all()
    emission = emission.assign_coords(time=t)
    combined = emission.rename(pdf_normalized="pdf")
    root = str(tmp_path / "run.zarr")
    runstore.write_step(combined, root, "combined")
    helpers.optimize_pdf(
        ds=combined,
        adjustment_factor=1.0,
        truncate=None,
        maximum_speed=ureg.Quantity(150, "km/day"),
        tolerance=5.0,
        conv_method="HealpixAnalyseMixedConv",
        land_handling="none",
        save_parameters=True,
        target_root=root,
    )
    chunks = {"time": 1, "cells": -1}
    states = helpers.compute_states(target_root=root, chunks=chunks)
    tracks = helpers.decode_trajectories(
        target_root=root, chunks=chunks, track_modes=["viterbi_healpix"]
    )
    s = states["states"].fillna(0).transpose("time", "cells")
    assert np.isfinite(s.values).all()
    np.testing.assert_allclose(s.sum("cells").values, 1.0)
    assert (s.values[:, leaves.blocked] == 0).all()
    (track,) = tracks.trajectories
    pos_idx = np.searchsorted(leaves.zuniq, track.df["zuniq"].to_numpy())
    assert not leaves.blocked[pos_idx].any()
    assert len(pos_idx) == n_steps


def test_emission_refuses_terms_whose_time_labels_do_not_match(grid, leaves):
    n = 49
    t = pd.date_range("2023-08-01", periods=n, freq="1h")
    diff = _gap_diff(leaves, 0, n=n).assign_coords(time=t)
    diff.values[0, 0] = 0.5
    temperature = lt.temperature_term(diff, grid, differences_std=STD)

    def bathy_on(labels):
        f = xr.DataArray(np.full(len(labels), 60.0), dims="time")
        return lt.bathy_term(f.assign_coords(time=labels), grid, filled_depth_std_m=10)

    # hourly temperature and a bathymetry labelled 30 min off
    shifted = bathy_on(t + pd.Timedelta("30min"))
    with pytest.raises(ValueError, match="'pdf_bathy'.*HMM time axis"):
        lt.emission_on_leaves(grid, {"pdf": temperature, "pdf_bathy": shifted})
    # a daily term on the hourly axis (its labels are on the axis, its steps are not)
    daily = bathy_on(t[::24]).rename("pdf_tide")
    with pytest.raises(ValueError, match="'pdf_tide'.*HMM time axis"):
        lt.emission_on_leaves(grid, {"pdf": temperature, "pdf_tide": daily})
    out = lt.emission_on_leaves(
        grid, {"pdf": temperature, "pdf_bathy": bathy_on(t)}, combine=False
    )
    assert out["has_pdf_bathy"].values.sum() == n
