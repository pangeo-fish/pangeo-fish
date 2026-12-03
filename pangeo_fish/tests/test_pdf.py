import warnings

import numpy as np
import pytest
import scipy.stats
import xarray as xr

from pangeo_fish.pdf import combine_emission_pdf, neutralize_missing_terms, normal


def test_single_emission_with_final():
    """
    One emission variable ("em") with a "final"
    """
    times = np.arange(3)
    latitudes = np.array([10, 20])
    longitudes = np.array([100])

    em = xr.DataArray(
        np.full((3, len(latitudes), len(longitudes)), 2.0),
        dims=("time", "latitude", "longitude"),
        name="normalised_pdf",
    )

    # "Final"
    final = xr.DataArray(
        np.full((len(latitudes), len(longitudes)), 3.0),
        dims=("latitude", "longitude"),
        name="final",
    )

    initial = xr.DataArray(np.array([1]), dims=("dummy",), name="initial")
    mask = xr.DataArray(np.array([0]), dims=("dummy",), name="mask")

    # Create the dataset
    ds = xr.Dataset(
        {"em": em, "final": final, "initial": initial, "mask": mask},
        coords={"latitude": latitudes, "longitude": longitudes, "time": times},
    )

    result = combine_emission_pdf(ds)

    # Time 0 and 1: sum is 4 → pdf = 2/4 = 0.5
    # Time 2: sum is 12 → pdf = 6/12 = 0.5
    expected = ds.assign(pdf_normalized=xr.full_like(em, fill_value=0.5)).drop_vars(
        "em"
    )
    xr.testing.assert_allclose(result, expected, rtol=1e-7, atol=1e-7)


def test_single_emission_without_final():
    """
    emission variable without final
    """
    times = np.arange(2)
    latitudes = np.array([0, 1])
    longitudes = np.array([100])

    em = xr.DataArray(
        np.array([[[3], [1]], [[2], [2]]]),
        dims=("time", "latitude", "longitude"),
        coords={"time": times, "latitude": latitudes, "longitude": longitudes},
        name="em",
    )
    initial = xr.DataArray(np.array([5]), dims=("dummy",), name="initial")

    ds = xr.Dataset({"em": em, "initial": initial})
    result = combine_emission_pdf(ds)

    # Normalized pdf calculation:
    # Time 0: em = [[3], [1]] → sum = 3+1 = 4 → pdf = [[3/4], [1/4]] = [[0.75], [0.25]]
    # Time 1: em = [[2], [2]] → sum = 2+2 = 4 → pdf = [[0.5], [0.5]]
    expected = ds.assign(
        pdf_normalized=em.copy(data=np.array([[[0.75], [0.25]], [[0.5], [0.5]]]))
    ).drop_vars("em")
    xr.testing.assert_allclose(result, expected, rtol=1e-7, atol=1e-7)


def test_normal_with_samples_split_along_cells():
    rng = np.random.default_rng(1)
    values = rng.normal(size=(3, 10)).astype("float32")
    values[1, 2] = np.nan
    samples = xr.DataArray(values, dims=("time", "cells"), attrs={"units": "K"})

    actual = normal(
        samples.chunk({"time": 1, "cells": 4}), mean=0, std=0.5, dims=["cells"]
    )

    assert actual.name == "pdf"
    assert actual.dims == ("time", "cells")
    assert actual.attrs == {}
    assert actual.chunks == ((1, 1, 1), (4, 4, 2))
    computed = actual.compute()
    assert computed.dtype == np.float64
    np.testing.assert_array_equal(computed.values, scipy.stats.norm.pdf(values, 0, 0.5))


def test_normal_moves_dims_last():
    samples = xr.DataArray(np.zeros((2, 3, 4)), dims=("x", "time", "y"))
    actual = normal(samples, mean=0, std=1.0, dims=["y", "x"])
    assert actual.dims == ("time", "y", "x")


def test_normal_with_array_parameters():
    samples = xr.DataArray(np.zeros((2, 3)), dims=("time", "cells"))
    std = xr.DataArray([1.0, 2.0], dims="time")
    actual = normal(samples, mean=0, std=std, dims=["cells"])
    np.testing.assert_allclose(
        actual.values, scipy.stats.norm.pdf(0, 0, std.values)[:, None].repeat(3, 1)
    )


def _without_flags(da):
    return da.drop_vars([c for c in da.coords if str(c).startswith("has_")])


def _terms(temp, bathy, mask=(True, True, True, False), **coords):
    """Two terms on (time, latitude, longitude=1) with a land cell (last latitude)."""
    n_lat = len(mask)
    return xr.Dataset(
        {
            "pdf": (
                ("time", "latitude", "longitude"),
                np.array(temp, float)[..., None],
            ),
            "pdf_bathy": (
                ("time", "latitude", "longitude"),
                np.array(bathy, float)[..., None],
            ),
            "mask": (("latitude", "longitude"), np.array(mask)[:, None]),
        },
        coords={
            "time": np.arange(len(temp)),
            "latitude": np.arange(n_lat),
            "longitude": [0],
        }
        | coords,
    )


def test_neutralize_infers_all_nan_time_step():
    nan = [np.nan] * 4
    ds = _terms(
        temp=[[0.5, 0.3, 0.2, np.nan], nan, [0.1, 0.1, 0.8, np.nan]],
        bathy=[[1.0, 1.0, 2.0, np.nan]] * 3,
    )

    with pytest.warns(UserWarning, match="'pdf' has no evidence at 1 of 3"):
        actual = neutralize_missing_terms(ds)

    # ocean cells get 1.0, land stays NaN, other days and other terms are untouched
    np.testing.assert_array_equal(actual["pdf"].values[1, :, 0], [1, 1, 1, np.nan])
    np.testing.assert_array_equal(actual["pdf"].values[0], ds["pdf"].values[0])
    xr.testing.assert_identical(_without_flags(actual["pdf_bathy"]), ds["pdf_bathy"])
    # a flag inferred from NaN is not returned: it would go stale once saved
    assert not [c for c in actual.coords if str(c).startswith("has_")]
    with pytest.warns(UserWarning, match="no evidence"):
        inferred = neutralize_missing_terms(ds, keep_inferred_flags=True)
    np.testing.assert_array_equal(inferred["has_pdf_temperature"], [1, 0, 1])
    assert "has_pdf_bathy" in inferred.coords
    assert inferred["has_pdf_temperature"].attrs["source"] == "inferred"


def test_neutralize_keeps_partial_nan_day():
    ds = _terms(
        temp=[[0.5, np.nan, np.nan, np.nan], [0.2, 0.3, 0.5, np.nan]],
        bathy=[[1.0, 1.0, 1.0, np.nan]] * 2,
    )

    actual = neutralize_missing_terms(ds, keep_inferred_flags=True)  # nothing to do

    xr.testing.assert_identical(
        _without_flags(actual["pdf"]), _without_flags(ds["pdf"])
    )
    np.testing.assert_array_equal(actual["has_pdf_temperature"], [1, 1])


@pytest.mark.parametrize(
    ("term", "flag", "legacy"),
    [
        ("pdf", "has_pdf_temperature", "has_pdf"),
        ("acoustic", "has_pdf_acoustic", "has_acoustic"),
    ],
)
def test_flag_names(term, flag, legacy):
    # the flag of a term is has_<term>, except pdf -> has_pdf_temperature and
    # acoustic -> has_pdf_acoustic; the names used before (has_pdf, has_acoustic) are
    # not read: they are unknown has_* coordinates, like any other
    values = np.array([[0.5, 0.3, 0.2, np.nan]] * 3)[..., None]
    base = xr.Dataset(
        {
            term: (("time", "latitude", "longitude"), values),
            "other": (("time", "latitude", "longitude"), values),
            "mask": (
                ("latitude", "longitude"),
                np.array([True, True, True, False])[:, None],
            ),
        },
        coords={"time": np.arange(3), "latitude": np.arange(4), "longitude": [0]},
    )

    new_ds = base.assign_coords({flag: ("time", [1, 0, 1])})
    with pytest.warns(UserWarning, match="no evidence at 1 of 3"):
        actual = neutralize_missing_terms(new_ds, sparse_terms=())
    np.testing.assert_array_equal(
        actual[term].isel(longitude=0, latitude=0).values, [0.5, 1.0, 0.5]
    )

    old_ds = base.assign_coords({legacy: ("time", [1, 0, 1])})
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # nothing to say about the old name
        actual = neutralize_missing_terms(old_ds, sparse_terms=())
    # not read as the flag of the term: nothing is neutralised
    xr.testing.assert_equal(actual[term], old_ds[term])
    # and left as it is
    np.testing.assert_array_equal(actual[legacy], [1, 0, 1])


def test_neutralize_uses_the_flag_of_the_producer():
    # all-NaN day but flagged as evidence: a contradiction, not a missing day
    nan = [np.nan] * 4
    ds = _terms(
        temp=[[0.5, 0.3, 0.2, np.nan], nan],
        bathy=[[1.0, 1.0, 1.0, np.nan]] * 2,
        has_pdf_temperature=("time", [1, 1]),
    )
    actual = neutralize_missing_terms(ds)
    xr.testing.assert_identical(
        _without_flags(actual["pdf"]), _without_flags(ds["pdf"])
    )

    # all-valid day but flagged as no evidence: neutralised
    ds = _terms(
        temp=[
            [0.5, 0.3, 0.2, np.nan],
            [0.1, 0.1, 0.8, np.nan],
            [0.2, 0.2, 0.6, np.nan],
        ],
        bathy=[[1.0, 1.0, 1.0, np.nan]] * 3,
        has_pdf_temperature=("time", [1, 0, 1]),
    )
    with pytest.warns(UserWarning, match="1 of 3"):
        actual = neutralize_missing_terms(ds)
    np.testing.assert_array_equal(actual["pdf"].values[1, :, 0], [1, 1, 1, np.nan])


def test_neutralize_never_infers_acoustic():
    nan = [np.nan] * 4
    ds = _terms(
        temp=[[0.5, 0.3, 0.2, np.nan]] * 2, bathy=[[1.0, 1.0, 1.0, np.nan]] * 2
    ).assign(
        acoustic=(("time", "latitude", "longitude"), np.array([nan, nan])[..., None])
    )

    actual = neutralize_missing_terms(ds)

    assert np.isnan(actual["acoustic"]).all()
    assert "has_pdf_acoustic" not in actual.coords


def test_neutralize_raises_when_the_term_is_missing_almost_everywhere():
    nan = [np.nan] * 4
    ds = _terms(
        temp=[nan, nan, [0.5, 0.3, 0.2, np.nan]], bathy=[[1.0] * 3 + [np.nan]] * 3
    )

    with pytest.raises(ValueError, match="max_missing_fraction"):
        neutralize_missing_terms(ds)

    with pytest.warns(UserWarning):
        neutralize_missing_terms(ds, max_missing_fraction=1.0)


def test_neutralize_flag_must_be_daily():
    ds = _terms(temp=[[0.5, 0.3, 0.2, np.nan]], bathy=[[1.0, 1.0, 1.0, np.nan]]).assign(
        has_pdf_temperature=(("time", "latitude"), np.ones((1, 4)))
    )
    with pytest.raises(ValueError, match="only have the time dimension"):
        neutralize_missing_terms(ds)


def test_neutralize_ignores_a_placeholder_mask():
    nan = [np.nan] * 2
    ds = xr.Dataset(
        {
            "pdf": (
                ("time", "latitude", "longitude"),
                np.array([nan, [0.4, 0.6]])[..., None],
            ),
            "mask": (("dummy",), np.array([0])),
        },
        coords={"time": [0, 1], "latitude": [0, 1], "longitude": [0]},
    )
    with pytest.warns(UserWarning, match="1 of 2"):
        actual = neutralize_missing_terms(ds)
    np.testing.assert_array_equal(actual["pdf"].values[0, :, 0], [1, 1])


def test_combine_neutral_keeps_the_other_terms_evidence():
    nan = [np.nan] * 4
    ds = _terms(
        temp=[[0.5, 0.3, 0.2, np.nan], nan],
        bathy=[[1.0, 1.0, 1.0, np.nan], [0.0, 1.0, 3.0, np.nan]],
    )

    # historical behaviour: the NaN temperature wipes out the day
    with np.errstate(all="ignore"):
        keep = combine_emission_pdf(ds, missing="keep")
    assert keep["pdf_normalized"].isnull().sel(time=1).all()

    with pytest.warns(UserWarning, match="no evidence"):
        actual = combine_emission_pdf(ds, missing="neutral")
    # day 1: only the bathymetry counts (0, 1, 3) / 4
    np.testing.assert_allclose(
        actual["pdf_normalized"].values[1, :, 0], [0, 0.25, 0.75, np.nan]
    )
    # day 0 unchanged: 0.5, 0.3, 0.2 normalised
    np.testing.assert_allclose(
        actual["pdf_normalized"].values[0, :, 0], [0.5, 0.3, 0.2, np.nan]
    )
    # inferred from NaN: not returned
    assert "has_pdf_temperature" not in actual.coords
    assert "has_pdf_temperature" not in actual.data_vars


def test_combine_neutral_applies_final_after_the_neutral_factor():
    nan = [np.nan] * 4
    ds = _terms(
        temp=[[0.5, 0.3, 0.2, np.nan], nan],
        bathy=[[1.0, 1.0, 1.0, np.nan]] * 2,
    ).assign(final=(("latitude", "longitude"), np.array([[0.0], [1.0], [0.0], [0.0]])))

    with pytest.warns(UserWarning, match="no evidence"):
        actual = combine_emission_pdf(ds, missing="neutral")

    # last day: neutral temperature, so only ``final`` decides
    np.testing.assert_allclose(
        actual["pdf_normalized"].values[1, :, 0], [0, 1, 0, np.nan]
    )


def test_combine_neutral_reports_contradictions():
    # with evidence in both terms, but on disjoint cells: the product is 0 everywhere
    ds = _terms(
        temp=[[1.0, 0.0, 0.0, np.nan], [1.0, 1.0, 0.0, np.nan]],
        bathy=[[0.0, 1.0, 1.0, np.nan], [0.0, 0.0, 1.0, np.nan]],
    )

    with pytest.warns(UserWarning, match="no mass on the ocean cells at 2 of 2"):
        combine_emission_pdf(ds, missing="neutral")

    with pytest.raises(ValueError, match="no mass"):
        combine_emission_pdf(ds, missing="neutral", on_contradiction="error")


def test_combine_keep_does_not_add_flags_or_check():
    nan = [np.nan] * 4
    ds = _terms(
        temp=[[0.5, 0.3, 0.2, np.nan], nan], bathy=[[1.0, 1.0, 1.0, np.nan]] * 2
    )
    with np.errstate(all="ignore"):
        actual = combine_emission_pdf(ds, missing="keep")
    assert "has_pdf_temperature" not in actual.coords


def test_combine_validates_arguments():
    ds = _terms(temp=[[0.5, 0.3, 0.2, np.nan]], bathy=[[1.0, 1.0, 1.0, np.nan]])
    with pytest.raises(ValueError, match="missing must be"):
        combine_emission_pdf(ds, missing="fill")
    with pytest.raises(ValueError, match="on_contradiction"):
        combine_emission_pdf(ds, on_contradiction="ignore")


def test_neutralize_producer_flag_is_returned_unchanged():
    ds = _terms(
        temp=[[0.5, 0.3, 0.2, np.nan], [0.1, 0.1, 0.8, np.nan]],
        bathy=[[1.0, 1.0, 1.0, np.nan]] * 2,
        has_pdf_temperature=("time", [1, 0]),
    )
    with pytest.warns(UserWarning):
        actual = neutralize_missing_terms(ds)
    np.testing.assert_array_equal(actual["has_pdf_temperature"], [1, 0])
    assert "has_pdf_bathy" not in actual.coords


def test_neutralize_sparse_acoustic_is_exempt_from_the_missing_fraction():
    # acoustic with nondetections="ignore": evidence on 1 day out of 5 is normal
    uniform = [1 / 3, 1 / 3, 1 / 3, np.nan]
    ds = _terms(
        temp=[[0.5, 0.3, 0.2, np.nan]] * 5, bathy=[[1.0, 1.0, 1.0, np.nan]] * 5
    ).assign(
        acoustic=(
            ("time", "latitude", "longitude"),
            np.array([[0.7, 0.2, 0.1, np.nan], uniform, uniform, uniform, uniform])[
                ..., None
            ],
        ),
        has_pdf_acoustic=("time", [1, 0, 0, 0, 0]),
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        actual = neutralize_missing_terms(ds)
        combined = combine_emission_pdf(ds, missing="neutral")

    np.testing.assert_array_equal(actual["has_pdf_acoustic"], [1, 0, 0, 0, 0])
    np.testing.assert_array_equal(actual["acoustic"].values[1, :, 0], [1, 1, 1, np.nan])
    np.testing.assert_allclose(
        combined["pdf_normalized"].values[0, :, 0],
        [0.35 / 0.43, 0.06 / 0.43, 0.02 / 0.43, np.nan],
    )

    # ... but the check still applies to a term whose lack of evidence is inferred
    temp = ds["pdf"].values.copy()
    temp[[1, 2, 3]] = np.nan
    inferred = ds.assign(pdf=(ds["pdf"].dims, temp))
    with pytest.raises(ValueError, match="max_missing_fraction"):
        neutralize_missing_terms(inferred)
    # an explicit flag of 0 is deliberate: never counted, sparse or not
    ds = ds.assign(has_pdf_temperature=("time", [1, 0, 0, 0, 1]))
    with pytest.warns(UserWarning, match="'pdf' has no evidence at 3 of 5"):
        neutralize_missing_terms(ds)
    neutralize_missing_terms(ds.drop_vars("has_pdf_temperature"), sparse_terms=())


def _acoustic_ds(time, flag, n_time):
    values = np.array([[0.7, 0.2, 0.1, np.nan]] * n_time)
    return xr.Dataset(
        {"acoustic": (("time", "latitude", "longitude"), values[..., None])},
        coords={"time": time, "latitude": np.arange(4), "longitude": [0]},
    ).assign_coords(has_pdf_acoustic=("time", flag))


def test_sparse_acoustic_on_another_time_axis_is_not_neutralised_silently():
    # acoustic computed for other times, joined on the emission times: its flag is
    # undefined everywhere. Neutralising it "as sparse" would hide the mistake.
    ds = _terms(temp=[[0.5, 0.3, 0.2, np.nan]] * 6, bathy=[[1.0, 1.0, 1.0, np.nan]] * 6)
    shifted = _acoustic_ds(np.arange(6) + 100, np.ones(6, int), 6)
    raw = ds.merge(shifted, join="left")
    assert raw["has_pdf_acoustic"].isnull().all()

    # no step where the acoustic flag is defined: the terms never meet in time (a
    # warning), and the flag is undefined everywhere (an error)
    for call in (
        lambda: neutralize_missing_terms(raw),
        lambda: combine_emission_pdf(raw, missing="neutral"),
    ):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with pytest.raises(ValueError, match="has_pdf_acoustic' is undefined"):
                call()
        messages = [str(w.message) for w in caught]
        assert any("never have evidence at the same time" in m for m in messages)

    # the flag check itself: the terms overlap on 2 steps, the flag is undefined at 4
    partly = ds.merge(_acoustic_ds(np.arange(2), [1, 1], 2), join="left")
    with pytest.raises(ValueError, match="has_pdf_acoustic' is undefined at 4 of 6"):
        neutralize_missing_terms(partly)


def test_sparse_acoustic_partly_undefined_flag_warns():
    ds = _terms(temp=[[0.5, 0.3, 0.2, np.nan]] * 6, bathy=[[1.0, 1.0, 1.0, np.nan]] * 6)
    # 5 of the 6 emission times are covered; the flag is 1 at 2 of them
    acoustic = _acoustic_ds(np.arange(5), [1, 1, 0, 0, 0], 5)
    raw = ds.merge(acoustic, join="left")

    with pytest.warns(UserWarning, match="has_pdf_acoustic' is undefined at 1 of 6"):
        actual = neutralize_missing_terms(raw)
    # the flag of the producer is returned as it is: the undefined step stays undefined
    np.testing.assert_array_equal(actual["has_pdf_acoustic"], [1, 1, 0, 0, 0, np.nan])

    # so a second call sees the misalignment again
    with pytest.warns(UserWarning, match="has_pdf_acoustic' is undefined at 1 of 6"):
        neutralize_missing_terms(actual)


def test_sparse_acoustic_without_evidence_anywhere_warns():
    # no detection data at all (or the data of another tag): flag 0 on every day
    ds = _terms(temp=[[0.5, 0.3, 0.2, np.nan]] * 4, bathy=[[1.0, 1.0, 1.0, np.nan]] * 4)
    raw = ds.merge(_acoustic_ds(np.arange(4), np.zeros(4, int), 4))

    with pytest.warns(UserWarning, match="'acoustic' has no evidence at any of the 4"):
        actual = neutralize_missing_terms(raw)
    np.testing.assert_array_equal(actual["acoustic"].values[:, :3, 0], np.ones((4, 3)))


def test_sparse_acoustic_with_some_detections_is_silent():
    # the usual case with nondetections="ignore": a detection on 1 day of 8
    flag = [0, 0, 1, 0, 0, 0, 0, 0]
    ds = _terms(temp=[[0.5, 0.3, 0.2, np.nan]] * 8, bathy=[[1.0, 1.0, 1.0, np.nan]] * 8)
    raw = ds.merge(_acoustic_ds(np.arange(8), flag, 8))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        combine_emission_pdf(raw, missing="neutral")


def test_combine_product_carries_no_term_flags():
    """The flags describe single terms: a ``has_pdf_temperature`` of the temperature
    alone must not stay on the product, whatever the flags are called."""
    nan = [np.nan] * 4
    ds = _terms(
        temp=[[0.5, 0.3, 0.2, np.nan], nan, [0.4, 0.4, 0.2, np.nan]],
        bathy=[[1.0, 1.0, 1.0, np.nan]] * 3,
        has_pdf_temperature=("time", [1, 0, 1]),
        has_other_name=("time", [1, 1, 1]),
    )
    for missing in ("keep", "neutral"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            actual = combine_emission_pdf(ds, missing=missing)
        assert not [c for c in actual.coords if str(c).startswith("has_")]
        assert not [v for v in actual.data_vars if str(v).startswith("has_")]


def test_second_combine_does_not_lose_the_evidence_of_the_first():
    # temperature is missing at t=1, where the acoustic detection is the evidence
    nan = [np.nan] * 5
    ds = _terms(
        temp=[[1.0] * 5, nan, [1.0] * 5, [1.0] * 5],
        bathy=[[0.2] * 5, [1.0, 0, 0, 0, 0], [0.2] * 5, [0.2] * 5],
        mask=(True,) * 5,
        has_pdf_temperature=("time", [1, 0, 1, 1]),
        has_pdf_acoustic=("time", [0, 1, 0, 0]),
    ).rename(pdf_bathy="acoustic")
    with pytest.warns(UserWarning, match="'pdf' has no evidence at 1 of 4"):
        first = combine_emission_pdf(ds, missing="neutral")
    np.testing.assert_allclose(first["pdf_normalized"].values[1, :, 0], [1, 0, 0, 0, 0])

    # what normalize_pdf stores, then combined again with a tide term
    total = first.rename({"pdf_normalized": "pdf"})
    total["pdf_tide"] = total["pdf"] * 0 + 0.2
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # nothing is missing: no warning either
        second = combine_emission_pdf(total, missing="neutral")

    np.testing.assert_allclose(
        second["pdf_normalized"].values[1, :, 0], [1, 0, 0, 0, 0]
    )


def test_default_path_does_not_multiply_has_data_variables():
    # e.g. ``has_likelihood`` of a tide store: a flag, not a term. On main it was
    # multiplied in like a term (and gave NaN for the steps where it is NaN)
    temp = [[0.5, 0.3, 0.2, np.nan], [0.2, 0.3, 0.5, np.nan]]
    ds = _terms(temp=temp, bathy=[[1.0, 1.0, 1.0, np.nan]] * 2)
    ds["has_likelihood"] = ("time", [1.0, np.nan])

    actual = combine_emission_pdf(ds)

    np.testing.assert_allclose(
        actual["pdf_normalized"].values[0, :, 0], [0.5, 0.3, 0.2, np.nan]
    )
    np.testing.assert_allclose(
        actual["pdf_normalized"].values[1, :, 0], [0.2, 0.3, 0.5, np.nan]
    )
    assert "has_likelihood" not in actual


_FLAGS = {"pdf": "has_pdf_temperature", "acoustic": "has_pdf_acoustic"}


def _disjoint(name, start, flag=None, seed=0):
    values = np.random.default_rng(seed).random((5, 3, 1))
    ds = xr.Dataset(
        {name: (("time", "latitude", "longitude"), values)},
        coords={
            "time": np.arange(start, start + 5),
            "latitude": np.arange(3),
            "longitude": [0],
        },
    )
    if flag is None:
        return ds
    return ds.assign_coords({_FLAGS.get(name, f"has_{name}"): ("time", flag)})


@pytest.mark.parametrize(
    "other",
    [_disjoint("pdf_bathy", 5, seed=1), _disjoint("acoustic", 5, [1] * 5, seed=1)],
)
def test_terms_on_disjoint_time_axes_warn(other):
    # an outer join of two terms on shifted axes makes each of them missing at
    # exactly half of the steps: not "missing days" but a misalignment. It is a
    # warning, the computation goes on.
    mask = xr.Dataset({"mask": (("latitude", "longitude"), np.ones((3, 1), bool))})
    ds = xr.merge([_disjoint("pdf", 0, [1] * 5), other, mask])

    with pytest.warns(UserWarning, match="never have evidence at the same time"):
        actual = combine_emission_pdf(ds, missing="neutral")

    # where a term has evidence, the product is that term alone, normalised (the
    # other one has the neutral factor there): steps 0-4 are `pdf`, 5-9 the other
    def normalised(values):
        return values / values.sum(axis=(1, 2), keepdims=True)

    first = _disjoint("pdf", 0, seed=0)["pdf"].values
    second = _disjoint("pdf_bathy", 5, seed=1)["pdf_bathy"].values
    result = actual["pdf_normalized"].transpose("time", "latitude", "longitude")
    np.testing.assert_array_equal(result["time"], np.arange(10))
    np.testing.assert_allclose(result.values[:5], normalised(first))
    np.testing.assert_allclose(result.values[5:], normalised(second))


def test_overlapping_terms_do_not_raise():
    mask = xr.Dataset({"mask": (("latitude", "longitude"), np.ones((3, 1), bool))})
    ds = xr.merge([_disjoint("pdf", 0, [1] * 5), _disjoint("pdf_bathy", 2), mask])
    # the terms overlap on 3 of 7 steps, each is missing on 2 of 7
    with pytest.warns(UserWarning, match="no evidence"):
        combine_emission_pdf(ds, missing="neutral")
