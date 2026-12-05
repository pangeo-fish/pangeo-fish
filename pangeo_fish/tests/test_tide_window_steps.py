"""Tide likelihoods with a window separate from the step, on the labels of the HMM.

Hourly HMM steps (``hmm_time_step="1h"``) and the window of a tide record (25 h)
are different lengths: the window of ``still_tag_tide_likelihood`` used to be the
step, so an hourly step held one depth mean (below ``min_samples``) and the tide
term had no evidence at any step. The astronomy is replaced by a synthetic one
(no pyfes needed).
"""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from pangeo_fish import tide, time_steps
from pangeo_fish import tide_healpix as th

healpix_geo = pytest.importorskip("healpix_geo")

LEVEL = 10
CONSTITUENTS = ("M2", "S2", "K1", "O1")
OMEGA_DEG_PER_HOUR = {"M2": 28.9841042, "S2": 30.0, "K1": 15.0410686, "O1": 13.9430356}
START = pd.Timestamp("2023-08-01")
DAYS = 4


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


@pytest.fixture
def setup(synthetic_astronomy):
    """Cells: 0 = truth, the others random."""
    lons = np.linspace(2.5, 4.0, 6)
    lats = np.linspace(51.2, 52.2, 6)
    ids = healpix_geo.nested.lonlat_to_healpix(lons, lats, LEVEL, ellipsoid="WGS84")
    cells = th.make_cell_ids(np.unique(ids), LEVEL, "WGS84")
    n = cells.size
    rng = np.random.default_rng(3)
    amp = np.tile(np.array([1.4, 0.5, 0.2, 0.15])[:, None], (1, n))
    amp = amp * rng.uniform(0.6, 1.4, amp.shape)
    pha = rng.uniform(0, 2 * np.pi, amp.shape)
    const = th.harmonic_constants_dataset(
        amp * np.exp(1j * pha), list(CONSTITUENTS), cells
    )
    times = pd.date_range(START, START + np.timedelta64(DAYS, "D"), freq="10min")
    eta = th.predict_tide(const, times.values).values[:, 0]
    noise = 0.05 * np.random.default_rng(0).standard_normal(len(times))
    depth = pd.Series(20.0 + eta + noise, times)
    # a daily model labelled by the start of its day, cut in hourly HMM steps
    days = pd.date_range(START, periods=DAYS + 1, freq="1D")
    steps = time_steps.hmm_time_steps(
        days.values, time_label="start", hmm_time_step="1h"
    )
    water = xr.DataArray(np.full(n, 20.0), dims="cells", coords={"cell_ids": cells})
    return const, depth, steps, water


def still(setup, **kw):
    const, depth, steps, water = setup
    return th.still_tag_tide_likelihood(
        depth, const, sigma=0.3, water_column=water, **kw
    )


def test_hourly_steps_have_no_evidence_without_window(setup):
    old = still(setup, time_step="1h")
    assert int(old["tide_found"].sum()) == 0


def test_hourly_steps_with_a_25h_window_have_evidence(setup):
    const, depth, steps, _ = setup
    lik = still(setup, window="25h", steps=steps)
    centre = steps["time_bnds"].values[:, 0] + np.timedelta64(30, "m")
    inside = (centre >= depth.index[0] + np.timedelta64(750, "m")) & (
        centre <= depth.index[-1] - np.timedelta64(750, "m")
    )
    found = lik["tide_found"].values.astype(bool)
    assert inside.sum() > 40
    assert found[inside].all()
    assert found.sum() >= inside.sum()
    # the true cell is the most likely one at a step with a full window
    mid = np.flatnonzero(inside)[len(np.flatnonzero(inside)) // 2]
    assert int(lik["pdf"].isel(time=mid).argmax("cells")) == 0
    assert lik.attrs["window"] == "25h"
    assert lik.attrs["overlap"] == "temper"


def test_default_steps_are_the_hmm_steps_of_the_time_step(setup):
    """No ``steps``: the steps ``[T, T + time_step)`` of ``hmm_time_steps``, labelled T."""
    const, depth, steps, water = setup
    lik = still(setup)
    days = pd.date_range(START, periods=DAYS, freq="1D")
    hmm = time_steps.hmm_time_steps(days.values, time_label="start")
    np.testing.assert_array_equal(lik["time"].values, hmm["time"].values)
    np.testing.assert_array_equal(lik["time_bnds"].values, hmm["time_bnds"].values)
    assert lik.attrs["window"] == "step"
    # hourly means (bins closed on the right, at the mean time of their samples)
    hourly = th._bin_average(depth, "1h")
    n_expected = [
        int(((hourly.index >= a) & (hourly.index < b)).sum())
        for a, b in hmm["time_bnds"].values
    ]
    np.testing.assert_array_equal(lik["n_samples"].values, n_expected)
    np.testing.assert_array_equal(lik["n_samples"].values, [25, 24, 24, 24])
    np.testing.assert_array_equal(lik["tide_found"].values, [1, 1, 1, 1])

    # independent computation of the likelihood of the first day, cell by cell
    eta = th.predict_tide(const, depth.index.values)
    eta = pd.DataFrame(eta.values, index=depth.index)
    eta_h = eta.resample("1h", closed="right").mean()
    d_h = depth.resample("1h", closed="right").mean()
    mean_time = (
        pd.Series(depth.index, index=depth.index).resample("1h", closed="right").mean()
    )
    day = (mean_time >= START) & (mean_time < START + pd.Timedelta("1D"))
    r = d_h[day].values[:, None] - eta_h[day].values - 20.0
    ll = -0.5 * day.sum() * (r**2).mean(axis=0) / 0.3**2
    np.testing.assert_allclose(lik["log_likelihood"].values[0], ll, rtol=1e-9)
    np.testing.assert_allclose(
        lik["rms"].values[0], np.sqrt((r**2).mean(axis=0)), rtol=1e-9
    )


def test_window_equal_to_step_is_not_tempered(setup):
    _, _, steps, _ = setup
    a = still(setup, window="1h", steps=steps)
    b = still(setup, steps=steps)
    np.testing.assert_array_equal(a["n_samples"].values, b["n_samples"].values)
    np.testing.assert_allclose(a["pdf"].values, b["pdf"].values)


def test_tempering_factor(setup):
    _, _, steps, _ = setup
    none = still(setup, window="25h", steps=steps, overlap="none")
    temper = still(setup, window="25h", steps=steps)
    ll_none = none["log_likelihood"].values
    ll_temper = temper["log_likelihood"].values
    ok = np.isfinite(ll_none).all(axis=1) & (none["tide_found"].values > 0)
    assert ok.sum() > 40
    np.testing.assert_allclose(ll_temper[ok], ll_none[ok] / 25.0, rtol=1e-12)
    np.testing.assert_array_equal(none["n_samples"].values, temper["n_samples"].values)
    # the tempered pdf is flatter
    assert (
        temper["pdf"].values[ok].max(axis=1).mean()
        < none["pdf"].values[ok].max(axis=1).mean()
    )
    with pytest.raises(ValueError, match="overlap"):
        still(setup, window="25h", steps=steps, overlap="mean")


def test_labels_are_the_hmm_steps_and_window_is_centred(setup):
    const, depth, steps, _ = setup
    lik = still(setup, window="25h", steps=steps)
    np.testing.assert_array_equal(lik["time"].values, steps["time"].values)
    np.testing.assert_array_equal(lik["time_bnds"].values, steps["time_bnds"].values)
    # the matching the HMM does: exact labels
    assert set(lik["time"].values) == set(steps["time"].values)
    # window of the step [s, s + 1h) = [s + 30 min - 12.5 h, s + 30 min + 12.5 h)
    hourly = th._bin_average(depth, "1h")
    start = steps["time"].values[48]
    lo = pd.Timestamp(start) + pd.Timedelta("30min") - pd.Timedelta("750min")
    hi = lo + pd.Timedelta("25h")
    expected = int(((hourly.index >= lo) & (hourly.index < hi)).sum())
    assert int(lik["n_samples"].values[48]) == expected
    assert expected in (24, 25)


def test_time_step_alone_labels_are_the_starts_of_the_steps(setup):
    """Without ``steps`` the labels are the starts T of ``[T, T + time_step)``."""
    lik = still(setup, window="25h", time_step="1h")
    t = pd.DatetimeIndex(lik["time"].values)
    assert (t == t.floor("1h")).all()
    bnds = lik["time_bnds"].values
    np.testing.assert_array_equal(bnds[:, 1] - bnds[:, 0], np.timedelta64(1, "h"))
    np.testing.assert_array_equal(bnds[:, 0], lik["time"].values)
    # same labels as the HMM steps of a daily model cut in hours
    _, _, steps, _ = setup
    both = still(setup, window="25h", steps=steps)
    common = np.intersect1d(lik["time"].values, both["time"].values)
    assert common.size > 90
    np.testing.assert_allclose(
        lik["pdf"].sel(time=common).values,
        both["pdf"].sel(time=common).values,
    )
    with pytest.raises(ValueError, match="time_step"):
        still(setup, window="25h", time_step=None)


def test_dask_constants(setup):
    const, depth, steps, water = setup
    eager = still(setup, window="25h", steps=steps)
    lazy = th.still_tag_tide_likelihood(
        depth,
        const.chunk({"cells": 2}),
        sigma=0.3,
        water_column=water,
        window="25h",
        steps=steps,
    )
    np.testing.assert_allclose(
        lazy["pdf"].values, eager["pdf"].values, rtol=1e-10, atol=1e-14
    )
    np.testing.assert_array_equal(lazy["tide_found"].values, eager["tide_found"].values)


def pedersen(setup, found, **kw):
    const, depth, steps, water = setup
    return th.pedersen_tide_likelihood(
        depth, const, water, tide_found=found, freq="1h", min_fraction=0.8, **kw
    )


def test_pedersen_per_step_on_hourly_steps(setup):
    const, depth, steps, _ = setup
    found = still(setup, window="25h", steps=steps)["tide_found"]
    per_step = pedersen(setup, found, window="25h", steps=steps)
    np.testing.assert_array_equal(per_step["time"].values, steps["time"].values)
    np.testing.assert_array_equal(
        per_step["time_bnds"].values, steps["time_bnds"].values
    )
    n_win = per_step["n_windows"].values
    assert (n_win <= 1).all()
    assert int(per_step["has_likelihood"].sum()) > 40
    # partial windows (< min_fraction) at the ends of the record are dropped
    assert int(per_step["has_likelihood"].sum()) <= int(found.sum())
    ok = per_step["has_likelihood"].values > 0
    mid = np.flatnonzero(ok)[ok.sum() // 2]
    assert int(per_step["pdf"].isel(time=mid).argmax("cells")) == 0
    # default mode: one window per day at most
    daily = pedersen(setup, found.to_series(), time_step="1D")
    assert int(daily["n_windows"].sum()) <= DAYS + 1
    # tempering by step / window
    none = pedersen(setup, found, window="25h", steps=steps, overlap="none")
    ll_n, ll_t = none["log_likelihood"].values, per_step["log_likelihood"].values
    np.testing.assert_allclose(ll_t[ok], ll_n[ok] / 25.0, rtol=1e-12)
    assert per_step.attrs["window"] == "25h"


def test_pedersen_default_mode_unchanged_by_the_new_arguments(setup):
    const, depth, steps, _ = setup
    found = pd.Series(
        (depth.index >= depth.index[0] + pd.Timedelta("750min"))
        & (depth.index <= depth.index[-1] - pd.Timedelta("750min")),
        index=depth.index,
    )
    out = pedersen(setup, found, time_step="1D")
    assert out.attrs["window"] == "label"
    assert int(out["has_likelihood"].sum()) >= 2
    assert out["time"].values[0] == np.datetime64(START)


def test_compute_tide_likelihoods_passes_the_window_on(setup):
    const, depth, steps, water = setup
    out = tide.compute_tide_likelihoods(
        depth,
        const,
        ("still", "pedersen"),
        still_kwargs=dict(
            sigma=0.3, water_column=water, window="25h", steps=steps, freq="1h"
        ),
        pedersen_kwargs=dict(min_fraction=0.8),
    )
    for name in ("still", "pedersen"):
        np.testing.assert_array_equal(out[name]["time"].values, steps["time"].values)
        assert out[name].attrs["window"] == "25h"
    assert int(out["pedersen"]["has_likelihood"].sum()) > 40


def test_pedersen_matches_end_labels_to_their_own_step(setup):
    times = pd.date_range(START + pd.Timedelta("1h"), periods=3, freq="1h")
    steps = time_steps.hmm_time_steps(times.values, time_label="end")
    found = pd.Series([1, 0, 0], index=times)
    out = pedersen(setup, found, window="1h", steps=steps)
    np.testing.assert_array_equal(out["tide_found"].values, [1, 0, 0])


def test_pedersen_bathymetry_skips_steps_without_local_samples(setup):
    const, depth, _, water = setup
    times = pd.date_range(START, periods=4, freq="1h")
    steps = time_steps.hmm_time_steps(times.values, time_label="start")
    depth = depth[depth.index < times[2]]
    found = pd.Series(0, index=times)
    out = pedersen(
        (const, depth, steps, water),
        found,
        window="5h",
        steps=steps,
        non_tidal="bathymetry",
    )
    assert out["n_samples"].values[2] > 0
    np.testing.assert_array_equal(out["has_likelihood"].values, [1, 1, 0, 0])


def _record_window_sizes(monkeypatch):
    """Number of bins of each Pedersen window, in the order they are evaluated."""
    sizes = []
    real = th._pedersen_cholesky

    def spy(hours, **kw):
        sizes.append(len(hours))
        return real(hours, **kw)

    monkeypatch.setattr(th, "_pedersen_cholesky", spy)
    return sizes


@pytest.mark.parametrize("hourly", [False, True])
def test_pedersen_uses_the_window_of_the_still_flag(setup, monkeypatch, hourly):
    """The still ``tide_found`` (labelled at the step start) stands for the window
    centred on the step: Pedersen uses the samples of the still window of that step,
    daily (default mode, one window per day) and hourly (per-step mode)."""
    const, depth, steps, water = setup
    sizes = _record_window_sizes(monkeypatch)
    if hourly:
        kw = dict(window="25h", steps=steps, freq="1h")
        p_kw = dict(window="25h", steps=steps)
    else:
        kw = dict(window="25h", time_step="1D", freq="1h")
        p_kw = dict(time_step="1D")
    still_lik = th.still_tag_tide_likelihood(
        depth, const, sigma=0.3, water_column=water, **kw
    )
    ped = th.pedersen_tide_likelihood(
        depth,
        const,
        water,
        tide_found=still_lik["tide_found"],
        freq="1h",
        min_fraction=0.8,
        **p_kw,
    )
    np.testing.assert_array_equal(ped["time"].values, still_lik["time"].values)
    used = ped["n_windows"].values > 0
    if hourly:
        assert used.sum() > 40
    else:
        np.testing.assert_array_equal(ped["n_windows"].values, [1, 1, 1, 1])
        assert ped.sizes["time"] == 4
    # the bins of each Pedersen window = the hourly means of the still window
    np.testing.assert_array_equal(sizes, still_lik["n_samples"].values[used])
    assert ped.attrs["time_step"] == ("steps" if hourly else "1D")


def test_pedersen_flags_of_detect_tide_stay_centres(setup, monkeypatch):
    """Flags labelled at sample times (detect_tide) keep being window centres."""
    const, depth, steps, water = setup
    sizes = _record_window_sizes(monkeypatch)
    found = pd.Series(False, depth.index)
    found[pd.Timestamp("2023-08-02 12:00")] = True  # centre of the day, not a label
    ped = th.pedersen_tide_likelihood(
        depth, const, water, tide_found=found, freq="1h", time_step="1D"
    )
    assert ped["n_windows"].values.tolist() == [0, 1, 0, 0]
    assert sizes == [25]
    with pytest.raises(ValueError, match="tide_found_at"):
        th.pedersen_tide_likelihood(
            depth, const, water, tide_found=found, tide_found_at="start"
        )


def test_still_and_pedersen_have_the_same_steps(setup):
    """Data ending at 00:00: 4 steps in both (the last sample is in the hour before)."""
    const, depth, steps, water = setup
    st = th.still_tag_tide_likelihood(
        depth, const, sigma=0.3, water_column=water, freq="1h"
    )
    ped = th.pedersen_tide_likelihood(
        depth,
        const,
        water,
        tide_found=st["tide_found"],
        freq="1h",
        non_tidal="bathymetry",
    )
    assert st.sizes["time"] == ped.sizes["time"] == DAYS
    np.testing.assert_array_equal(st["time"].values, ped["time"].values)


def test_overlap_attribute_is_the_effective_one(setup):
    _, _, steps, _ = setup
    assert still(setup, window="25h", steps=steps).attrs["overlap"] == "temper"
    assert still(setup, window="1h", steps=steps).attrs["overlap"] == "none"
    assert still(setup, window="25h", steps=steps, overlap="none").attrs["overlap"] == (
        "none"
    )
    assert still(setup, steps=steps).attrs["time_step"] == "steps"
