"""``missing="neutral"`` is the default of ``combine_emission_pdf`` / ``normalize_pdf``.

A time step without evidence for a term is "no information" for every term (tide
included): the term is 1 on the sea cells before the terms are multiplied.
"""

import warnings

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import xdggs  # noqa: F401
from tlz.functoolz import curry

from pangeo_fish import runstore, tide
from pangeo_fish import tide_healpix as th
from pangeo_fish.helpers import combine_pdfs, normalize_pdf
from pangeo_fish.hmm.estimator import EagerEstimator
from pangeo_fish.hmm.prediction import Gaussian1DHealpix
from pangeo_fish.pdf import combine_emission_pdf

LEVEL = 2
N_TIME = 8
GAP = [3, 4]  # the 2-day gap of the temperature term
GRID = {
    "grid_name": "healpix",
    "level": LEVEL,
    "indexing_scheme": "nested",
    "ellipsoid": "WGS84",
}


def _emission(gap=(), flag=False, seed=0):
    """Temperature + bathymetry terms on a HEALPix patch (sea only)."""
    cell_ids = np.arange(4 * 4**LEVEL, 6 * 4**LEVEL)
    n = cell_ids.size
    rng = np.random.default_rng(seed)
    temp = rng.random((N_TIME, n)) + 0.05
    bathy = rng.random((N_TIME, n)) + 0.05
    mask = np.ones(n, bool)
    temp[list(gap), :] = np.nan
    initial = np.full(n, 1.0 / n)
    final = np.full(n, 1.0 / n)
    ds = xr.Dataset(
        {
            "pdf": (("time", "cells"), temp),
            "pdf_bathy": (("time", "cells"), bathy),
            "initial": ("cells", initial),
            "final": ("cells", final),
            "mask": ("cells", mask),
        },
        coords={
            "cell_ids": ("cells", cell_ids, GRID),
            "latitude": ("cells", np.linspace(-60, 60, n), {"units": "degrees_north"}),
            "longitude": ("cells", np.linspace(0, 350, n), {"units": "degrees_east"}),
            "time": pd.date_range("2024-01-01", periods=N_TIME, freq="1D"),
        },
    )
    if flag:
        has = np.ones(N_TIME, int)
        has[list(gap)] = 0
        ds = ds.assign_coords(has_pdf_temperature=("time", has))
    return ds


def _by_hand(ds, gap):
    """What a notebook does: fill the gap days with a constant on the sea cells."""
    filled = ds.copy(deep=True)
    values = filled["pdf"].values.copy()
    sea = filled["mask"].values
    for t in gap:
        values[t, sea] = 1.0
    filled["pdf"] = (("time", "cells"), values)
    return filled


def _normalize(ds, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return normalize_pdf(ds=ds, chunks={"time": 1, "cells": -1}, **kwargs)[0]


def _states(normalized):
    normalized = normalized.assign(
        predictor_index=("time", np.zeros(N_TIME, dtype=np.int32))
    )
    decoded = normalized.dggs.decode(GRID).dggs.assign_latlon_coords()
    factory = curry(
        Gaussian1DHealpix,
        cell_ids=decoded["cell_ids"].data,
        grid_info=decoded.dggs.grid_info,
        truncate=4.0,
        weights_threshold=1e-8,
        pad_kwargs={"mode": "constant", "constant_value": 0},
        optimize_convolution=True,
        ellipsoid="WGS84",
    )
    estimator = EagerEstimator(predictor_factory=factory, sigma=[500.0])
    return np.asarray(estimator.predict_proba(decoded))


@pytest.mark.parametrize("flag", [False, True])
def test_gap_through_normalize_pdf_equals_filling_by_hand(flag):
    ds = _emission(gap=GAP, flag=flag)

    default = _normalize(ds)  # missing="neutral"
    by_hand_normalized = _normalize(
        _by_hand(ds, GAP).drop_vars("has_pdf_temperature", errors="ignore"),
        missing="keep",
    )
    by_hand = by_hand_normalized

    np.testing.assert_allclose(
        default["pdf"].values, by_hand["pdf"].values, rtol=1e-12, atol=0
    )
    sea = ds["mask"].values
    assert np.isfinite(default["pdf"].values[:, sea]).all()
    # the gap days follow the other term only
    bathy = ds["pdf_bathy"].values[GAP][:, sea]
    np.testing.assert_allclose(
        default["pdf"].values[GAP][:, sea], bathy / bathy.sum(axis=1, keepdims=True)
    )

    states = _states(default)
    assert not np.isnan(states).any()
    np.testing.assert_allclose(states.sum(axis=1), 1.0)
    np.testing.assert_allclose(
        states, _states(by_hand_normalized), rtol=1e-10, atol=1e-14
    )


def test_gap_with_keep_still_gives_nan():
    # the old behaviour stays available
    ds = _emission(gap=GAP)
    kept = _normalize(ds, missing="keep")
    assert np.isnan(kept["pdf"].values[GAP]).all()


def test_no_gap_is_identical_to_keep():
    ds = _emission()
    default = _normalize(ds)
    keep = _normalize(ds, missing="keep")
    xr.testing.assert_identical(default["pdf"], keep["pdf"])
    np.testing.assert_array_equal(_states(default), _states(keep))
    # and the same for the bare combine, in memory
    xr.testing.assert_identical(
        combine_emission_pdf(ds)["pdf_normalized"],
        combine_emission_pdf(ds, missing="keep")["pdf_normalized"],
    )


def test_default_of_combine_emission_pdf_is_neutral():
    ds = _emission(gap=GAP)
    with pytest.warns(UserWarning, match="no evidence"):
        default = combine_emission_pdf(ds)
    with pytest.warns(UserWarning, match="no evidence"):
        explicit = combine_emission_pdf(ds, missing="neutral")
    xr.testing.assert_identical(default, explicit)


def test_normalize_pdf_passes_missing_and_on_contradiction():
    ds = _emission(gap=GAP)
    out = _normalize(ds, missing="neutral", on_contradiction="warn")
    assert np.isfinite(out["pdf"].values[:, ds["mask"].values]).all()

    # two terms with disjoint support: a contradiction at every step
    n = ds.sizes["cells"]
    clash = ds.copy(deep=True)
    clash["pdf"] = (
        ("time", "cells"),
        np.where(np.arange(n) < n // 2, 1.0, 0.0)[None].repeat(N_TIME, 0),
    )
    clash["pdf_bathy"] = (
        ("time", "cells"),
        np.where(np.arange(n) < n // 2, 0.0, 1.0)[None].repeat(N_TIME, 0),
    )
    with pytest.raises(ValueError, match="no mass"):
        normalize_pdf(
            ds=clash, chunks={"time": 1, "cells": -1}, on_contradiction="error"
        )


def test_combine_pdfs_passes_missing():
    # a third term (bathymetry) without evidence on the gap days: the "temporary fix"
    # of combine_pdfs only looks at ``pdf`` and ``acoustic``, so only ``missing`` can
    # handle it
    ds = _emission(gap=[])
    bathy = ds["pdf_bathy"].values.copy()
    bathy[GAP] = np.nan
    emission = ds[["pdf", "initial", "final", "mask"]].assign(
        pdf_bathy=(("time", "cells"), bathy)
    )
    acoustic = xr.Dataset(
        {"acoustic": (("time", "cells"), np.ones((N_TIME, ds.sizes["cells"])))},
        coords=ds.coords,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        keep, _ = combine_pdfs(
            emission_ds=emission, acoustic_ds=acoustic, chunks={}, missing="keep"
        )
        neutral, _ = combine_pdfs(emission_ds=emission, acoustic_ds=acoustic, chunks={})
    assert np.isnan(keep["pdf_normalized"].values[GAP]).all()
    assert np.isfinite(neutral["pdf_normalized"].values).all()
    # the gap days follow the temperature term alone
    temp = ds["pdf"].values[GAP]
    np.testing.assert_allclose(
        neutral["pdf_normalized"].values[GAP], temp / temp.sum(axis=1, keepdims=True)
    )


def test_flags_of_all_terms_through_combine_emission_pdf():
    ds = _emission(gap=[1])
    n = ds.sizes["cells"]
    nan_row = np.full(n, np.nan)
    ds = ds.rename(pdf_bathy="pdf_bathy")
    terms = {
        "acoustic": "has_pdf_acoustic",
        "pdf_light": "has_pdf_light",
        "pdf_tide": "has_pdf_tide",
        "pdf_bathy": "has_pdf_bathy",
    }
    base = ds["pdf_bathy"].values
    for name, flag in terms.items():
        values = np.where(ds["mask"].values, 2.0, np.nan)[None].repeat(N_TIME, 0)
        values[2] = nan_row  # no evidence at step 2 in this term
        ds[name] = (("time", "cells"), values)
        ds = ds.assign_coords(
            {flag: ("time", np.array([1, 1, 0] + [1] * (N_TIME - 3)))}
        )
    del base
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = combine_emission_pdf(ds)
    sea = ds["mask"].values
    got = out["pdf_normalized"].values
    assert np.isfinite(got[:, sea]).all()
    np.testing.assert_allclose(got[:, sea].sum(axis=1), 1.0)
    # the flags describe single terms, not the product
    assert not [c for c in out.coords if str(c).startswith("has_")]
    # without flags the same gaps are inferred from NaN, except the sparse acoustic term
    bare = ds.drop_vars(list(terms.values()))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        inferred = combine_emission_pdf(bare.drop_vars("acoustic"))
    assert np.isfinite(inferred["pdf_normalized"].values[:, sea]).all()


# --- tide: the term writes has_pdf_tide and leaves the days without evidence NaN ----


def _tide_stores(path, tide_flag="has_likelihood", times=None):
    times = pd.date_range("2024-01-01", periods=4) if times is None else times
    cells = th.make_cell_ids([1, 2, 3], 2, "WGS84")
    pdf = np.tile([0.1, 0.3, 0.6], (len(times), 1))
    likelihood = xr.Dataset(
        {
            "pdf": (("time", "cells"), pdf),
            "ocean_mask": ("cells", np.ones(3, bool)),
            "tide_found": ("time", [1.0, 0.0, 1.0, 0.0]),
            "has_likelihood": ("time", [1.0, 0.0, 1.0, 0.0]),
        },
        coords={"time": times, "cell_ids": cells},
    )
    th.write_tide_pdf_healpix(likelihood, path, behav_found=[1] * len(times))
    total = xr.Dataset(
        {
            "pdf": (("time", "cells"), np.full((len(times), 3), 1.0 / 3.0)),
            "initial": ("cells", np.array([1.0, 0, 0])),
            "final": ("cells", np.array([0, 0, 1.0])),
            "mask": ("cells", np.ones(3, bool)),
        },
        coords={"time": times, "cell_ids": cells},
        attrs={"sources": ["temperature"]},
    )
    total.to_zarr(path / "total_pdf.zarr", zarr_format=2, consolidated=True)
    return total


def _with_bathy(terms):
    """The tide term and a bathymetry term, on cells with coordinates, no initial/final."""
    ds = terms[["pdf_tide"]].assign(
        pdf_bathy=(
            ("time", "cells"),
            np.tile([0.5, 0.25, 0.25], (terms.sizes["time"], 1)),
        ),
        mask=("cells", np.ones(3, bool)),
    )
    return ds.assign_coords(
        latitude=("cells", [0.0, 1.0, 2.0], {"units": "degrees_north"}),
        longitude=("cells", [0.0, 1.0, 2.0], {"units": "degrees_east"}),
    )


def test_merge_tide_writes_has_pdf_tide_and_leaves_gaps_nan(tmp_path):
    _tide_stores(tmp_path)
    merged, tide_mask, _ = tide.merge_tide_with_total(tmp_path)
    assert merged["has_pdf_tide"].values.tolist() == [1, 0, 1, 0]
    p = merged["pdf_tide"].values
    np.testing.assert_allclose(p[[0, 2]], [[0.1, 0.3, 0.6]] * 2)
    assert np.isnan(p[[1, 3]]).all()  # not 1/n_cells: the common routine neutralises
    assert "has_likelihood" not in merged
    np.testing.assert_array_equal(tide_mask.isel(cells=0).values, [1, 0, 1, 0])

    # through the common routine: the days without evidence are neutral
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = combine_emission_pdf(_with_bathy(merged))["pdf_normalized"].values
    np.testing.assert_allclose(out[1], [0.5, 0.25, 0.25])
    np.testing.assert_allclose(out[3], [0.5, 0.25, 0.25])
    expected = np.array([0.1 * 0.5, 0.3 * 0.25, 0.6 * 0.25])
    np.testing.assert_allclose(out[0], expected / expected.sum())


def test_tide_run_store_round_trip_with_has_pdf_tide(tmp_path):
    _tide_stores(tmp_path)
    run = tmp_path / "run.zarr" / "T" / "e"
    merged, _, _ = tide.merge_tide_with_total(tmp_path, save=False)
    cells = merged.cell_ids
    ds = xr.Dataset(
        {
            "pdf_tide": merged["pdf_tide"],
            "tide_found": ("time", [1.0, 0.0, 1.0, 0.0]),
            "behav_found": ("time", [1.0, 1.0, 1.0, 1.0]),
        },
        coords={
            "time": merged.time,
            "cell_ids": cells,
            "has_pdf_tide": merged["has_pdf_tide"],
        },
    )
    runstore.write_step(ds, run, "tide")
    stored = runstore.open_run(run)
    assert "tide_has_likelihood" not in stored.variables
    back = runstore.open_step(run, "tide").load()
    assert back["has_pdf_tide"].values.tolist() == [1, 0, 1, 0]
    assert np.isnan(back["pdf_tide"].values[[1, 3]]).all()


def test_old_store_with_tide_has_likelihood_is_read_as_has_pdf_tide(tmp_path):
    run = tmp_path / "run.zarr" / "T" / "e"
    cells = th.make_cell_ids([1, 2, 3], 2, "WGS84")
    times = pd.date_range("2024-01-01", periods=4)
    # what runs of earlier versions stored: a uniform day, and ``has_likelihood``
    ds = xr.Dataset(
        {
            "pdf_tide": (("time", "cells"), [[0.1, 0.3, 0.6], [1 / 3] * 3] * 2),
            "tide_found": ("time", [1.0, 0.0, 1.0, 0.0]),
            "has_likelihood": ("time", [1.0, 0.0, 1.0, 0.0]),
            "behav_found": ("time", [1.0] * 4),
        },
        coords={"time": times, "cell_ids": cells},
    )
    runstore.write_step(ds, run, "tide")
    assert "tide_has_likelihood" in runstore.open_run(run).variables
    for opened in (runstore.open_step(run, "tide"), runstore.open_terms(run)):
        assert opened["has_pdf_tide"].values.tolist() == [1, 0, 1, 0]
    # and the old run still combines: the flag is the one of the producer
    terms = runstore.open_terms(run).load()
    assert terms["has_pdf_tide"].values.tolist() == [1, 0, 1, 0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = combine_emission_pdf(_with_bathy(terms))["pdf_normalized"].values
    np.testing.assert_allclose(out[1], [0.5, 0.25, 0.25])


def test_tide_with_few_evidence_days_is_neutralised_not_refused():
    # a tide term with evidence on 2 of 8 days (a still tag with few tidal windows) is
    # normal: it is a sparse term, not a time axis that does not match
    ds = _emission()
    has = np.zeros(N_TIME, int)
    has[[1, 5]] = 1
    tide_term = np.where(has[:, None] > 0, 2.0, np.nan) * np.ones(
        (N_TIME, ds.sizes["cells"])
    )
    ds = ds.assign(pdf_tide=(("time", "cells"), tide_term)).assign_coords(
        has_pdf_tide=("time", has)
    )
    out = combine_emission_pdf(ds)["pdf_normalized"].values
    assert np.isfinite(out).all()
    # the days without tide evidence are the temperature and bathymetry terms alone
    only = ds["pdf"].values * ds["pdf_bathy"].values
    np.testing.assert_allclose(out[0], only[0] / only[0].sum())


def _term_with_flag(flag, name="pdf_tide"):
    ds = _emission()
    value = np.where(np.asarray(flag)[:, None] > 0, 2.0, np.nan) * np.ones(
        (N_TIME, ds.sizes["cells"])
    )
    return ds.assign({name: (("time", "cells"), value)})


def test_explicit_flag_of_zero_is_never_counted_against_max_missing_fraction():
    n = 20
    cells = np.arange(4 * 4**LEVEL, 6 * 4**LEVEL)
    has = np.zeros(n, int)
    has[[3, 12]] = 1  # 90 % of the steps without evidence
    value = np.where(has[:, None] > 0, 2.0, np.nan) * np.ones((n, cells.size))
    ds = xr.Dataset(
        {
            "pdf_tide": (("time", "cells"), value),
            "pdf_bathy": (("time", "cells"), np.full((n, cells.size), 0.5)),
            "mask": ("cells", np.ones(cells.size, bool)),
        },
        coords={
            "time": np.arange(n),
            "cell_ids": ("cells", cells),
            "latitude": (
                "cells",
                np.linspace(-60, 60, cells.size),
                {"units": "degrees_north"},
            ),
            "longitude": (
                "cells",
                np.linspace(0, 350, cells.size),
                {"units": "degrees_east"},
            ),
            "has_pdf_tide": ("time", has),
        },
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no error, no warning
        out = combine_emission_pdf(ds)
    assert np.isfinite(out["pdf_normalized"].values).all()
    # a non-sparse term with the same explicit flag: no ValueError either
    ds2 = ds.rename(pdf_tide="pdf_wave").rename(has_pdf_tide="has_pdf_wave")
    with pytest.warns(UserWarning, match="no evidence"):
        combine_emission_pdf(ds2)


def test_inferred_term_missing_on_60_percent_still_raises():
    n = 10
    ds = _emission().isel(time=[0] * n).assign_coords(time=np.arange(n))
    ds = ds.assign(
        pdf_wave=(
            ("time", "cells"),
            np.where(np.arange(n)[:, None] < 4, 1.0, np.nan)
            * np.ones((n, ds.sizes["cells"])),
        )
    )
    with pytest.raises(ValueError, match="more than max_missing_fraction"):
        combine_emission_pdf(ds)


def test_explicit_flag_with_nan_still_raises():
    n = 10
    ds = _emission().isel(time=[0] * n).assign_coords(time=np.arange(n))
    flag = np.full(n, np.nan)
    flag[:3] = 1
    ds = ds.assign(
        pdf_wave=(("time", "cells"), np.ones((n, ds.sizes["cells"])))
    ).assign_coords(has_pdf_wave=("time", flag))
    with pytest.raises(ValueError, match="undefined"):
        combine_emission_pdf(ds)
