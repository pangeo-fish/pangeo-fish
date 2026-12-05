"""The tide likelihoods build a small Dask graph and give the same numbers as in memory."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

pytest.importorskip("healpix_geo")
from pangeo_fish import tide_healpix as th  # noqa: E402

OMEGA = {"M2": 28.9841042, "S2": 30.0, "K1": 15.0410686, "O1": 13.9430356}
N_CELLS = 70
CHUNK = 30  # three cell chunks


@pytest.fixture
def synthetic_astronomy(monkeypatch):
    def fake(times, constituents):
        t = pd.DatetimeIndex(np.atleast_1d(times))
        hours = th._seconds_since(t, pd.Timestamp("2000-01-01")) / 3600.0
        vu = hours[:, None] * np.radians([OMEGA[c] for c in constituents])[None, :]
        f = 1 + 0.1 * np.sin(hours[:, None] / 500.0 + np.arange(len(constituents)))
        dims = ("time", th.CONSTITUENT_DIM)
        return xr.Dataset(
            {"f": (dims, f), "vu": (dims, vu)},
            coords={"time": t.values, th.CONSTITUENT_DIM: list(constituents)},
        )

    monkeypatch.setattr(th, "nodal_modulations", fake)


@pytest.fixture
def setup(synthetic_astronomy):
    rng = np.random.default_rng(4)
    cells = th.make_cell_ids(np.arange(N_CELLS) + 500, 12, "WGS84")
    values = rng.uniform(0.05, 2.0, (4, N_CELLS)) * np.exp(
        1j * rng.uniform(0, 6.28, (4, N_CELLS))
    )
    values[:, [3, 40]] = np.nan  # cells without constants
    const = th.harmonic_constants_dataset(values, list(OMEGA), cells)
    index = pd.date_range("2023-08-01 00:30", periods=96, freq="1h")
    eta = th.predict_tide(const.isel(cells=[0]), times=index.values)
    depth = pd.Series(20 + eta.values[:, 0] + rng.normal(0, 0.1, 96), index=index)
    wc = 20 + rng.normal(0, 1, N_CELLS)
    return const, depth, wc


def _same(a, b):
    assert set(a.variables) == set(b.variables)
    for name in a.data_vars:
        if a[name].dtype.kind == "f":
            np.testing.assert_allclose(
                a[name].values, b[name].values, rtol=1e-12, atol=1e-300
            )
        else:
            np.testing.assert_array_equal(a[name].values, b[name].values)


def _tasks_per_block(lik, n_chunks):
    return len(lik["pdf"].__dask_graph__()) / (lik.sizes["time"] * n_chunks)


def test_still_dask_equals_memory_with_a_small_graph(setup):
    const, depth, wc = setup
    kw = dict(
        sigma=0.3,
        water_column=wc,
        time_step="1h",
        window="25h",
        freq="1h",
        min_samples=10,
        n_eff=6.0,
    )
    lazy = th.still_tag_tide_likelihood(
        depth, const.chunk({"cells": CHUNK, th.CONSTITUENT_DIM: -1}), **kw
    )
    assert lazy["pdf"].chunks is not None
    assert set(lazy["pdf"].chunksizes["time"]) == {1}
    assert len(lazy["pdf"].chunksizes["cells"]) == 3
    assert _tasks_per_block(lazy, 3) < 20  # was about 170 per step and chunk
    assert lazy["tide_found"].sum() > 20  # several windows
    _same(lazy.compute(), th.still_tag_tide_likelihood(depth, const, **kw))


@pytest.mark.parametrize("freq", ["1h", None])
def test_pedersen_dask_equals_memory_with_a_small_graph(setup, freq):
    const, depth, wc = setup
    found = pd.Series(
        True, index=pd.date_range("2023-08-01 13:00", periods=60, freq="1h")
    )
    kw = dict(
        tide_found=found,
        time_step="1h",
        window="25h",
        freq=freq,
        tide_found_at="step",
        non_tidal="bathymetry",
    )
    lazy = th.pedersen_tide_likelihood(
        depth, const.chunk({"cells": CHUNK, th.CONSTITUENT_DIM: -1}), wc, **kw
    )
    assert set(lazy["pdf"].chunksizes["time"]) == {1}
    assert _tasks_per_block(lazy, 3) < 20
    assert lazy["n_windows"].sum() > 20
    _same(lazy.compute(), th.pedersen_tide_likelihood(depth, const, wc, **kw))


def test_pedersen_factors_are_lazy_shared_and_culled_by_time_batch(setup, monkeypatch):
    const, depth, wc = setup
    found = pd.Series(
        True, index=pd.date_range("2023-08-01 13:00", periods=60, freq="1h")
    )
    kw = dict(
        tide_found=found,
        time_step="1h",
        window="25h",
        tide_found_at="step",
        non_tidal="bathymetry",
    )
    expected = th.pedersen_tide_likelihood(depth, const, wc, **kw)
    factors = []
    cholesky = th._pedersen_cholesky

    def record(hours, **kwargs):
        factors.append(len(hours))
        return cholesky(hours, **kwargs)

    monkeypatch.setattr(th, "_pedersen_cholesky", record)
    # Windows have 25 samples. Lower the budget so only two factors fit per batch.
    monkeypatch.setattr(
        th, "_PEDERSEN_FACTOR_BATCH_BYTES", 2 * 25**2 * 8, raising=False
    )
    lazy = th.pedersen_tide_likelihood(depth, const.chunk({"cells": CHUNK}), wc, **kw)
    assert factors == []

    step = np.flatnonzero(expected["n_windows"].values)[0]
    actual = lazy.isel(time=[step]).compute(scheduler="synchronous")
    _same(actual, expected.isel(time=[step]))
    assert factors == [25, 25]

    factors.clear()
    _same(lazy.compute(scheduler="synchronous"), expected)
    assert len(factors) == expected["n_windows"].sum().item()

    eager = th.pedersen_tide_likelihood(depth, const, wc, **kw)
    _same(eager, expected)
