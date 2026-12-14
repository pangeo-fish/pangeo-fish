"""Missing water cells on a one-level grid are filled with the weighted mean.

The rule of the mixed-level leaves (``missing_leaves="mean"``) on the uniform grid:
at a step with evidence, a water cell without temperature value, without tide
constants or without depth gets the (wet-fraction weighted) mean likelihood of the
valid water cells and is kept; ``"nan"`` is the former behaviour.
"""

import healpix_geo
import numpy as np
import pandas as pd
import pint_xarray
import pytest
import xarray as xr

from pangeo_fish import helpers
from pangeo_fish import leaf_terms as lt
from pangeo_fish import tide_healpix as th
from pangeo_fish.mixed import read_leaf_set
from pangeo_fish.pdf import fill_missing_water_cells, normal
from pangeo_fish.tests.test_leaf_terms import flat, random_constants  # noqa: F401
from pangeo_fish.tests.test_tide_pedersen import flags as pedersen_flags

ureg = pint_xarray.unit_registry

LEVEL = 10
CONSTITUENTS = ("M2", "S2", "K1", "O1")
OMEGA_DEG_PER_HOUR = {"M2": 28.9841042, "S2": 30.0, "K1": 15.0410686, "O1": 13.9430356}


# --------------------------------------------------------------------------
# temperature
# --------------------------------------------------------------------------


def _grid(n=8):
    """n water cells and 2 land cells of one level, WGS84."""
    ids = np.arange(n + 2, dtype="int64") + 4 * 4**LEVEL
    lon, lat = healpix_geo.nested.healpix_to_lonlat(ids, LEVEL, ellipsoid="WGS84")
    ocean = np.r_[np.ones(n), np.zeros(2)]
    ds = xr.Dataset(
        {"ocean_mask": ("cells", ocean)},
        coords={
            "cell_ids": ("cells", ids),
            "latitude": ("cells", lat),
            "longitude": ("cells", lon),
        },
    )
    ds["cell_ids"].attrs.update(
        grid_name="healpix", level=LEVEL, indexing_scheme="nested", ellipsoid="WGS84"
    )
    return helpers.to_healpix(ds)


def _diff_ds(wet=None):
    ds = _grid()
    time = pd.date_range("2024-01-01", periods=4, freq="1D")
    n = ds.sizes["cells"]
    diff = np.tile(np.linspace(0.0, 1.0, n), (time.size, 1))
    diff[:, -2:] = np.nan  # land
    diff[1, 2] = np.nan  # one water cell missing at step 1
    diff[2, :] = np.nan  # no water cell valid at step 2
    diff[3, 1:4] = np.nan  # several missing at step 3
    out = ds.assign(diff=(("time", "cells"), diff)).assign_coords(time=time)
    if wet is not None:
        out = out.assign(wet_fraction=("cells", wet))
    return out


def _events(ds):
    pos = {
        "release": (float(ds["latitude"][0]), float(ds["longitude"][0])),
        "fish_death": (float(ds["latitude"][0]), float(ds["longitude"][0])),
    }
    return xr.Dataset(
        {
            "latitude": ("event_name", [p[0] for p in pos.values()]),
            "longitude": ("event_name", [p[1] for p in pos.values()]),
        },
        coords={"event_name": list(pos)},
    )


def _emission(ds, **kw):
    out, _ = helpers.compute_emission_pdf(
        diff_ds=ds,
        events_ds=_events(ds),
        differences_std=0.5,
        initial_std=ureg.Quantity(20, "km"),
        recapture_std=ureg.Quantity(20, "km"),
        check_positions=False,
        **kw,
    )
    return out.compute()


def _reference(ds):
    """The pdf of the former code: the normal of the difference, NaN kept."""
    return normal(ds["diff"], mean=0, std=0.5, dims=["cells"]).compute()


def test_all_valid_is_identical_to_before():
    ds = _diff_ds()
    ds["diff"] = ds["diff"].fillna(0.3).where(ds["ocean_mask"] > 0)
    out = _emission(ds)
    np.testing.assert_array_equal(out["pdf"].values, _reference(ds).values)
    assert out["has_pdf_temperature"].values.tolist() == [1, 1, 1, 1]
    assert out["filled_cells"].values.tolist() == [0, 0, 0, 0]


def test_one_missing_water_cell_is_filled_and_kept():
    ds = _diff_ds()
    out = _emission(ds)
    ref = _reference(ds).values
    pdf = out["pdf"].values
    valid = ref[1, :8][~np.isnan(ref[1, :8])]
    assert np.isfinite(pdf[1, 2])
    np.testing.assert_allclose(pdf[1, 2], valid.mean())
    # the other cells and the land are untouched
    keep = np.ones(10, bool)
    keep[2] = False
    np.testing.assert_array_equal(pdf[1, keep], ref[1, keep])
    assert np.isnan(pdf[1, 8:]).all()
    # several gaps at step 3
    ok = np.isfinite(ref[3, :8])
    np.testing.assert_allclose(pdf[3, 1:4], ref[3, :8][ok].mean())
    assert out["filled_cells"].values.tolist() == [0, 1, 0, 3]
    assert out.attrs["missing_cells"] == "mean"


def test_nan_is_the_former_behaviour():
    ds = _diff_ds()
    out = _emission(ds, missing_cells="nan")
    np.testing.assert_array_equal(out["pdf"].values, _reference(ds).values)
    assert out["has_pdf_temperature"].values.tolist() == [1, 1, 0, 1]
    assert "filled_cells" not in out.coords
    assert out.attrs["missing_cells"] == "nan"


def test_drop_step():
    out = _emission(_diff_ds(), missing_cells="drop_step")
    assert out["has_pdf_temperature"].values.tolist() == [1, 0, 0, 0]


def test_wet_fraction_weights_the_mean():
    wet = np.linspace(0.1, 1.0, 10)
    ds = _diff_ds(wet=wet)
    out = _emission(ds)
    ref = _reference(ds).values[1, :8]
    ok = np.isfinite(ref)
    expected = np.average(ref[ok], weights=wet[:8][ok])
    np.testing.assert_allclose(out["pdf"].values[1, 2], expected)
    unweighted = ref[ok].mean()
    assert abs(expected - unweighted) > 1e-4


def test_all_missing_step_has_no_evidence():
    out = _emission(_diff_ds())
    assert np.isnan(out["pdf"].values[2]).all()
    assert out["has_pdf_temperature"].values[2] == 0
    assert out["filled_cells"].values[2] == 0


def test_fill_function_rejects_unknown_policy():
    ds = _diff_ds()
    pdf = _reference(ds)
    with pytest.raises(ValueError, match="missing_cells"):
        fill_missing_water_cells(
            pdf, ds["ocean_mask"] > 0, dims=["cells"], missing_cells="zero"
        )


# --------------------------------------------------------------------------
# tide
# --------------------------------------------------------------------------


@pytest.fixture
def synthetic_astronomy(monkeypatch):
    def fake(times, constituents):
        t = pd.DatetimeIndex(np.atleast_1d(times))
        hours = th._seconds_since(t, pd.Timestamp("2000-01-01")) / 3600.0
        omega = np.radians([OMEGA_DEG_PER_HOUR[c] for c in constituents])
        vu = hours[:, None] * omega[None, :]
        dims = ("time", th.CONSTITUENT_DIM)
        return xr.Dataset(
            {"f": (dims, np.ones_like(vu)), "vu": (dims, vu)},
            coords={"time": t.values, th.CONSTITUENT_DIM: list(constituents)},
        )

    monkeypatch.setattr(th, "nodal_modulations", fake)


def _tide_setup(n_missing=(3,)):
    lons = np.linspace(2.5, 4.0, 40)
    lats = np.linspace(51.2, 52.2, 40)
    ids = np.unique(
        healpix_geo.nested.lonlat_to_healpix(lons, lats, LEVEL, ellipsoid="WGS84")
    )
    cells = th.make_cell_ids(ids, LEVEL, "WGS84")
    n = cells.size
    assert n >= 12
    rng = np.random.default_rng(1)
    amp = rng.uniform(0.3, 1.5, (len(CONSTITUENTS), n))
    pha = rng.uniform(0, 2 * np.pi, (len(CONSTITUENTS), n))
    const = th.harmonic_constants_dataset(
        amp * np.exp(1j * pha), list(CONSTITUENTS), cells
    )
    # cells without constants: water, but no tide data
    real = const["tide_real"].values.copy()
    for i in n_missing:
        real[:, i] = np.nan
    const["tide_real"] = (const["tide_real"].dims, real)
    times = pd.date_range("2023-08-01T00:10", periods=3 * 24 * 6, freq="10min")
    eta = th.predict_tide(const.isel(cells=[0]), times.values).values[:, 0]
    series = pd.Series(
        20.0 + eta + np.random.default_rng(3).normal(0, 0.05, times.size), index=times
    )
    return cells, const, series


def _flags(series, window_hours=25.0):
    half = np.timedelta64(int(round(window_hours * 3600)), "s") / 2
    inside = (series.index >= series.index[0] + half) & (
        series.index <= series.index[-1] - half
    )
    return pd.Series(inside, index=series.index)


def _still(const, series, ocean, **kw):
    return th.still_tag_tide_likelihood(
        series, const, sigma=0.3, ocean_mask=ocean, **kw
    )


def test_still_all_valid_is_identical(synthetic_astronomy):
    cells, const, series = _tide_setup(n_missing=())
    ocean = np.ones(cells.size, bool)
    a = _still(const, series, ocean, missing_cells="mean")
    b = _still(const, series, ocean, missing_cells="nan")
    c = th.still_tag_tide_likelihood(series, const, sigma=0.3, ocean_mask=ocean)
    np.testing.assert_array_equal(a["pdf"].values, b["pdf"].values)
    np.testing.assert_array_equal(a["pdf"].values, c["pdf"].values)
    assert (a["n_filled_cells"].values == 0).all()


def test_still_missing_cell_filled_with_mean_and_kept(synthetic_astronomy):
    cells, const, series = _tide_setup()
    ocean = np.ones(cells.size, bool)
    nan = _still(const, series, ocean, missing_cells="nan")
    out = _still(const, series, ocean)
    assert (nan["pdf"].values[:, 3] == 0).all()  # dropped before
    assert (out["n_filled_cells"].values == 1).all()
    for t in range(out.sizes["time"]):
        old = nan["pdf"].values[t]
        ok = np.ones(cells.size, bool)
        ok[3] = False
        mean = old[ok].mean()
        new = out["pdf"].values[t]
        np.testing.assert_allclose(new.sum(), 1.0)
        # same ratio between filled cell and the mean of the others after renorm
        np.testing.assert_allclose(new[3], mean * new[ok].sum() / old[ok].sum())
        np.testing.assert_allclose(new[ok], old[ok] * new[ok].sum() / old[ok].sum())
    assert bool(out["ocean_mask"].values[3])


def test_still_nan_equals_old_behaviour(synthetic_astronomy):
    cells, const, series = _tide_setup()
    ocean = np.ones(cells.size, bool)
    nan = _still(const, series, ocean, missing_cells="nan")
    assert "n_filled_cells" not in nan
    # without ocean_mask the water is unknown: nothing is filled, same as "nan"
    free = th.still_tag_tide_likelihood(series, const, sigma=0.3)
    np.testing.assert_array_equal(free["pdf"].values, nan["pdf"].values)
    assert nan.attrs["missing_cells"] == "nan"


def test_still_wet_fraction_weighting(synthetic_astronomy):
    cells, const, series = _tide_setup()
    ocean = np.ones(cells.size, bool)
    wet = np.linspace(0.05, 1.0, cells.size)
    nan = _still(const, series, ocean, missing_cells="nan")
    out = _still(const, series, ocean, wet_fraction=wet)
    plain = _still(const, series, ocean)
    old = nan["pdf"].values[0]
    ok = np.ones(cells.size, bool)
    ok[3] = False
    mean = np.average(old[ok], weights=wet[ok])
    new = out["pdf"].values[0]
    np.testing.assert_allclose(new[3], mean * new[ok].sum() / old[ok].sum())
    assert not np.isclose(new[3], plain["pdf"].values[0][3])


def test_still_all_missing_step_is_untouched(synthetic_astronomy):
    cells, const, series = _tide_setup()
    ocean = np.ones(cells.size, bool)
    valid = pd.Series(series.index <= pd.Timestamp("2023-08-02T00:00"), series.index)
    nan = _still(const, series, ocean, valid=valid, missing_cells="nan")
    out = _still(const, series, ocean, valid=valid)
    assert out["tide_found"].values.tolist()[-1] == 0
    np.testing.assert_array_equal(out["pdf"].values[-1], nan["pdf"].values[-1])
    assert out["n_filled_cells"].values.tolist()[1:] == [0] * (out.sizes["time"] - 1)
    assert out["n_filled_cells"].values[0] == 1


def test_still_without_depth_is_filled(synthetic_astronomy):
    cells, const, series = _tide_setup(n_missing=())
    ocean = np.ones(cells.size, bool)
    wc = np.full(cells.size, 20.0)
    wc[5] = np.nan
    nan = _still(const, series, ocean, water_column=wc, missing_cells="nan")
    out = _still(const, series, ocean, water_column=wc)
    assert (nan["pdf"].values[:, 5] == 0).all()
    assert (out["pdf"].values[:, 5] > 0).all()
    assert (out["n_filled_cells"].values == 1).all()


def test_pedersen_fill_and_nan(synthetic_astronomy):
    cells, const, series = _tide_setup()
    ocean = np.ones(cells.size, bool)
    wc = np.full(cells.size, 20.0)
    water = xr.DataArray(wc, dims="cells", coords={"cell_ids": cells})
    found = _flags(series)
    nan = th.pedersen_tide_likelihood(
        series, const, water, tide_found=found, ocean_mask=ocean, missing_cells="nan"
    )
    out = th.pedersen_tide_likelihood(
        series, const, water, tide_found=found, ocean_mask=ocean
    )
    used = out["has_likelihood"].values > 0
    assert used.any()
    old = nan["pdf"].values
    new = out["pdf"].values
    ok = np.ones(cells.size, bool)
    ok[3] = False
    for t in np.flatnonzero(used):
        assert old[t, 3] == 0 and new[t, 3] > 0
        np.testing.assert_allclose(new[t].sum(), 1.0)
        np.testing.assert_allclose(
            new[t, 3], old[t, ok].mean() * new[t, ok].sum() / old[t, ok].sum()
        )
    # steps without evidence are unchanged, and nan has no fill counter
    np.testing.assert_array_equal(new[~used], old[~used])
    assert "n_filled_cells" not in nan
    assert out["n_filled_cells"].values[used].tolist() == [1] * int(used.sum())


def test_pedersen_all_valid_identical(synthetic_astronomy):
    cells, const, series = _tide_setup(n_missing=())
    ocean = np.ones(cells.size, bool)
    water = xr.DataArray(np.full(cells.size, 20.0), dims="cells")
    found = _flags(series)
    a = th.pedersen_tide_likelihood(
        series, const, water, tide_found=found, ocean_mask=ocean, missing_cells="nan"
    )
    b = th.pedersen_tide_likelihood(
        series, const, water, tide_found=found, ocean_mask=ocean
    )
    np.testing.assert_array_equal(a["pdf"].values, b["pdf"].values)


def test_unknown_policy_is_refused(synthetic_astronomy):
    cells, const, series = _tide_setup()
    with pytest.raises(ValueError, match="missing_cells"):
        _still(const, series, np.ones(cells.size, bool), missing_cells="drop_step")


# --------------------------------------------------------------------------
# dry cells, never-valid cells, drop_step, all-zero weights
# --------------------------------------------------------------------------


def _dry_ds():
    ds = _diff_ds()
    n = ds.sizes["cells"]
    h0 = np.where(ds["ocean_mask"].values > 0, 5.0, np.nan)
    xe = np.zeros((ds.sizes["time"], n))
    xe[1, 2] = -6.0  # cell 2 dry at step 1 (diff is NaN there, as compute_diff does)
    xe[3, 1:4] = -6.0  # three dry cells at step 3
    ds = ds.assign(H0=("cells", h0), XE=(("time", "cells"), xe))
    ds["diff"] = ds["diff"].assign_attrs(min_water_depth=0.0)
    return ds


def test_dry_pairs_are_filled_by_default():
    out = _emission(_dry_ds())
    pdf = out["pdf"].values
    assert np.isfinite(pdf[1, 2]) and np.isfinite(pdf[3, 1:4]).all()
    assert out["filled_cells"].values.tolist() == [0, 1, 0, 3]
    assert out.attrs["dry_cells"] == "fill"
    assert out.attrs["n_dry_pairs_filled"] == 4


def test_dry_pairs_are_not_filled_when_excluded():
    ds = _dry_ds()
    out = _emission(ds, dry_cells="exclude")
    pdf = out["pdf"].values
    assert np.isnan(pdf[1, 2]) and np.isnan(pdf[3, 1:4]).all()
    assert out["filled_cells"].values.tolist() == [0, 0, 0, 0]
    assert out.attrs["dry_cells"] == "exclude"
    # a missing value that is not dry is still filled
    ds2 = _dry_ds()
    ds2["XE"] = ds2["XE"] * 0.0
    out2 = _emission(ds2, dry_cells="exclude")
    assert np.isfinite(out2["pdf"].values[1, 2])
    assert out2["filled_cells"].values.tolist() == [0, 1, 0, 3]


def test_dry_cells_option_is_checked():
    with pytest.raises(ValueError, match="dry_cells"):
        _emission(_dry_ds(), dry_cells="drop")
    with pytest.raises(ValueError, match="H0 and XE"):
        _emission(_diff_ds(), dry_cells="exclude")


def test_exclude_without_dry_attribute_means_no_dry_pairs():
    ds = _dry_ds()
    ds["diff"].attrs.pop("min_water_depth")  # compute_diff found no dry cell
    out = _emission(ds, dry_cells="exclude")
    ref = _emission(ds)
    np.testing.assert_array_equal(out["pdf"].values, ref["pdf"].values)
    assert out.attrs["dry_cells"] == "exclude"


def test_the_counts_cost_one_compute():
    dask = pytest.importorskip("dask")
    ds = _dry_ds().chunk({"time": 2})
    ds["H0"] = ds["H0"].chunk()
    calls = []

    def counting(graph, keys, **kwargs):
        calls.append(1)
        return dask.threaded.get(graph, keys, **kwargs)

    def run(**kw):
        calls.clear()
        with dask.config.set(scheduler=counting):
            helpers.compute_emission_pdf(
                diff_ds=ds,
                events_ds=_events(ds),
                differences_std=0.5,
                initial_std=ureg.Quantity(20, "km"),
                recapture_std=ureg.Quantity(20, "km"),
                check_positions=False,
                **kw,
            )
        return len(calls)

    baseline = run(missing_cells="nan")
    assert baseline >= 1  # the chunked input reaches the scheduler
    assert run() <= baseline + 1


def test_dry_pairs_do_not_drop_the_step():
    out = _emission(_dry_ds(), missing_cells="drop_step", dry_cells="exclude")
    assert out["has_pdf_temperature"].values.tolist() == [1, 1, 0, 1]
    out = _emission(_dry_ds(), missing_cells="drop_step")
    assert out["has_pdf_temperature"].values.tolist() == [1, 0, 0, 0]


def test_never_valid_water_cells_are_recorded_and_warned():
    ds = _diff_ds()
    ds["diff"][:, 5] = np.nan
    with pytest.warns(UserWarning, match="no model value at any time step"):
        out = _emission(ds)
    assert out.attrs["n_water_cells_never_valid"] == 1
    assert np.isfinite(out["pdf"].values[0, 5])
    assert (
        _emission(ds, missing_cells="nan").attrs.get("n_water_cells_never_valid")
        is None
    )


def test_all_zero_weights_are_not_counted():
    ds = _diff_ds(wet=np.r_[np.ones(10)])
    ds["wet_fraction"] = ("cells", np.where(np.arange(10) == 2, 1.0, 0.0))
    out = _emission(ds)
    # at step 1 only cell 2 is missing and every other water cell has weight 0
    assert np.isnan(out["pdf"].values[1, 2])
    assert out["filled_cells"].values[1] == 0


# --------------------------------------------------------------------------
# one-level leaf set against the uniform functions
# --------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["still", "pedersen"])
@pytest.mark.parametrize("lazy", [False, True])
def test_one_level_leaf_tide_equals_uniform_with_gaps(
    flat,  # noqa: F811
    synthetic_astronomy,
    method,
    lazy,
):
    leaves = read_leaf_set(flat)
    water = ~leaves.blocked
    names = ["M2", "S2", "K1", "O1"]
    values = random_constants(leaves)
    gaps = np.flatnonzero(water)[[3, 8, 15]]
    values[:, gaps] = np.nan + 1j * np.nan
    leaf_const = th.harmonic_constants_dataset(
        values, names, th.make_leaf_ids(leaves.zuniq, "WGS84")
    )
    nested = th.make_cell_ids(leaves.ids, int(leaves.levels[0]), "WGS84")
    uniform_const = th.harmonic_constants_dataset(values, names, nested)
    if lazy:
        uniform_const = uniform_const.chunk({"cells": 23})
        leaf_const = leaf_const.chunk({"cells": 23})
    source = int(np.flatnonzero(water)[10])
    times_ = pd.date_range("2023-08-01T00:10", periods=3 * 24 * 6, freq="10min")
    eta = th.predict_tide(leaf_const.isel(cells=[source]), times_.values).values[:, 0]
    record = pd.Series(20.0 + eta, index=times_)
    wc = np.asarray(flat["depth_mean"].values, float)
    wet = leaves.wet_fraction
    if method == "still":
        kw = {"sigma": 0.3}
        ref = th.still_tag_tide_likelihood(
            record,
            uniform_const,
            water_column=wc,
            ocean_mask=water,
            wet_fraction=wet,
            **kw,
        )
    else:
        kw = {"tide_found": pedersen_flags(record)}
        ref = th.pedersen_tide_likelihood(
            record, uniform_const, wc, ocean_mask=water, wet_fraction=wet, **kw
        )
    term = lt.tide_term(record, leaf_const, flat, method=method, **kw)
    assert (ref["n_filled_cells"].values > 0).any()
    np.testing.assert_allclose(term.values, ref["pdf"].values, rtol=1e-10, atol=1e-15)


def test_tide_term_refuses_the_uniform_fill_option(flat):  # noqa: F811
    leaves = read_leaf_set(flat)
    const = th.harmonic_constants_dataset(
        random_constants(leaves),
        ["M2", "S2", "K1", "O1"],
        th.make_leaf_ids(leaves.zuniq, "WGS84"),
    )
    with pytest.raises(ValueError, match="missing_cells"):
        lt.tide_term(pd.Series([1.0]), const, flat, missing_cells="mean")
