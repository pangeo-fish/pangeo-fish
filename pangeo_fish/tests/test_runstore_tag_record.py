import warnings

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from pangeo_fish import pdf, runstore, segments, tide
from pangeo_fish import tide_healpix as th
from pangeo_fish.tests.test_runstore import _healpix


def _tag_log(n=50):
    time = pd.date_range("2024-01-01", periods=n, freq="1min")
    rng = np.random.default_rng(1)
    return xr.Dataset(
        {
            "temperature": ("time", 10 + rng.random(n)),
            "pressure": ("time", 5 + rng.random(n)),
        },
        coords={"time": time},
    )


def _segments():
    return pd.DataFrame(
        {
            "start": ["2024-01-01T00:00", "2024-01-01T00:20"],
            "end": ["2024-01-01T00:20", "2024-01-01T00:49"],
            "kind": ["resident", "migration"],
            "evidence": ["temperature", "none"],
            "reason": ["a", "b"],
            "source": ["manual", "manual"],
        }
    )


def test_tag_record_round_trip_with_segments(tmp_path):
    run = str(tmp_path / "p.zarr" / "T1" / "e1")
    log = _tag_log()
    runstore.write_tag_record(log, run, source="a test log", segments=_segments())
    runstore.write_step(_healpix(["pdf"]), run, "emission")
    back = runstore.open_run(run)
    assert back["tag_temperature"].dims == ("tag_time",)
    np.testing.assert_allclose(back["tag_temperature"], log["temperature"], rtol=1e-6)
    np.testing.assert_allclose(back["tag_depth"], log["pressure"], rtol=1e-6)
    np.testing.assert_array_equal(back["tag_time"].values, log["time"].values)
    assert back["tag_temperature"].attrs["units"] == "degC"
    assert back["tag_temperature"].attrs["source"] == "a test log"
    assert back["tag_depth"].attrs["positive"] == "down"
    assert "time" in back.dims  # the grid steps are unaffected
    record = runstore.read_run_attrs(run)
    assert "tag_record" in runstore._step_record(
        runstore.run_location(run), runstore._group(runstore.run_location(run)), None
    )
    assert runstore.open_step(run, "tag_record") is not None
    table = segments.open_segments(run)
    start = pd.DatetimeIndex(table["start"])
    assert start.dtype == back["tag_time"].dtype
    assert start.tz is None
    assert start[0] == pd.Timestamp(back["tag_time"].values[0])
    assert pd.DatetimeIndex(table["end"])[-1] == pd.Timestamp(
        back["tag_time"].values[-1]
    )
    assert list(table["kind"]) == ["resident", "migration"]
    assert record is not None
    with pytest.raises(runstore.RunExistsError):
        runstore.write_tag_record(log, run)


def test_tag_record_delete(tmp_path):
    run = str(tmp_path / "p.zarr" / "T1" / "e1")
    runstore.write_tag_record(_tag_log(), run)
    runstore.write_step(_healpix(["pdf"]), run, "emission")
    runstore.delete_from_step(run, "tag_record")
    back = runstore.open_run(run)
    assert "tag_temperature" not in back and "tag_time" not in back.variables
    assert "pdf_temperature" in back
    runstore.write_tag_record(_tag_log(), run)  # can be written again
    runstore.delete_run(run)
    assert runstore.open_step(run, "tag_record") is None


def test_tag_record_refuses_unsorted_times(tmp_path):
    log = _tag_log().isel(time=[1, 0, 2])
    with pytest.raises(runstore.RunStoreError):
        runstore.write_tag_record(log, str(tmp_path / "p.zarr" / "T" / "e"))


TIMES = pd.date_range("2024-01-01", periods=4)


def _likelihood(shift):
    cells = th.make_cell_ids([1, 2, 3], 2, "WGS84")
    pdf = np.tile(np.array([0.1, 0.3, 0.6]) ** (1 + shift), (4, 1))
    pdf = pdf / pdf.sum(axis=1, keepdims=True)
    return xr.Dataset(
        {
            "pdf": (("time", "cells"), pdf),
            "ocean_mask": ("cells", np.ones(3, bool)),
            "tide_found": ("time", [1.0, 0.0, 1.0, 0.0]),
            "has_likelihood": ("time", [1.0, 0.0, 1.0, 0.0]),
        },
        coords={"time": TIMES, "cell_ids": cells},
    )


def _emission(run):
    cells = th.make_cell_ids([1, 2, 3], 2, "WGS84")
    emission = xr.Dataset(
        {
            "pdf": (("time", "cells"), np.full((4, 3), 1 / 3.0)),
            "initial": ("cells", np.array([1.0, 0, 0])),
            "final": ("cells", np.array([0, 0, 1.0])),
            "mask": ("cells", np.ones(3, bool)),
        },
        coords={"time": TIMES, "cell_ids": cells},
    )
    runstore.write_step(emission, run, "emission")


def _combined(run):
    terms = runstore.open_terms(run).load()
    terms = terms.assign_coords(
        latitude=("cells", [0.0, 1.0, 2.0], {"units": "degrees_north"}),
        longitude=("cells", [0.0, 1.0, 2.0], {"units": "degrees_east"}),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pdf.combine_emission_pdf(terms)["pdf_normalized"]


@pytest.mark.parametrize("used", ["still", "pedersen"])
def test_tide_terms_store_both_use_one(tmp_path, used):
    likelihoods = {"still": _likelihood(0), "pedersen": _likelihood(1)}
    run = str(tmp_path / "p.zarr" / "T1" / "both")
    only = str(tmp_path / "p.zarr" / "T1" / "only")
    for r in (run, only):
        _emission(r)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        written = tide.write_tide_terms(
            likelihoods,
            run,
            tide_method=used,
            tide_methods=("still", "pedersen"),
            behav_found=[1] * 4,
        )
        tide.write_tide_terms(likelihoods, only, tide_method=used, behav_found=[1] * 4)
    other = "pedersen" if used == "still" else "still"
    assert written == ["pdf_tide", f"pdf_tide_{other}"]
    back = runstore.open_run(run)
    assert back["pdf_tide"].attrs["tide_method"] == used
    assert list(back["pdf_tide"].attrs["tide_methods_stored"]) == [used, other]
    assert back.attrs["tide_method"] == used
    assert back[f"pdf_tide_{other}"].attrs["stored_only"] == 1
    assert f"has_pdf_tide_{other}" in back.variables
    assert f"pdf_tide_{other}" not in runstore.open_terms(run)
    assert runstore.open_terms(run).attrs["sources"] == ["pdf", "pdf_tide"]
    only_back = runstore.open_run(only)
    assert f"pdf_tide_{other}" not in only_back
    # the stored variant is not the used term, and does not change the product
    assert not np.allclose(
        back["pdf_tide"].values, back[f"pdf_tide_{other}"].values, equal_nan=True
    )
    xr.testing.assert_allclose(_combined(run), _combined(only))
    step = runstore.open_step(run, "tide_variants")
    assert f"pdf_tide_{other}" in step and f"has_pdf_tide_{other}" in step
    assert "pdf_tide" not in step
    # the variant alone can be deleted, and is no longer listed
    runstore.delete_from_step(run, "tide_variants")
    assert runstore.open_step(run, "tide_variants") is None
    after = runstore.open_run(run)
    assert list(after.attrs["tide_methods_stored"]) == [used]
    assert list(after["pdf_tide"].attrs["tide_methods_stored"]) == [used]
    assert f"pdf_tide_{other}" not in runstore.open_run(run)
    assert "pdf_tide" in runstore.open_run(run)


@pytest.mark.parametrize("used", ["harmonic", "pedersen"])
def test_harmonic_tide_terms_are_stored_like_the_others(tmp_path, used):
    """The harmonic likelihood has no ``has_likelihood`` (it is its ``tide_found``)."""
    likelihoods = {
        "pedersen": _likelihood(0),
        "harmonic": _likelihood(1).drop_vars("has_likelihood"),
    }
    run = str(tmp_path / "p.zarr" / "T1" / "both")
    _emission(run)
    other = "pedersen" if used == "harmonic" else "harmonic"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        written = tide.write_tide_terms(
            likelihoods,
            run,
            tide_method=used,
            tide_methods=("pedersen", "harmonic"),
            behav_found=[1] * 4,
        )
    assert written == ["pdf_tide", f"pdf_tide_{other}"]
    back = runstore.open_run(run)
    assert back["pdf_tide"].attrs["tide_method"] == used
    assert list(back["pdf_tide"].attrs["tide_methods_stored"]) == [used, other]
    assert f"has_pdf_tide_{other}" in back.variables
    assert f"pdf_tide_{other}" not in runstore.open_terms(run)
    flag = "has_pdf_tide" if used == "harmonic" else "has_pdf_tide_harmonic"
    np.testing.assert_array_equal(back[flag].values, [1.0, 0.0, 1.0, 0.0])


def test_tide_method_must_be_stored(tmp_path):
    run = str(tmp_path / "p.zarr" / "T1" / "e")
    _emission(run)
    with pytest.raises(ValueError, match="must be one of"):
        tide.write_tide_terms(
            {"still": _likelihood(0)},
            run,
            tide_method="pedersen",
            tide_methods=("still",),
            behav_found=[1] * 4,
        )
    with pytest.raises(ValueError):
        tide.write_tide_terms(
            {"still": _likelihood(0)},
            run,
            tide_method="still",
            tide_methods=("still", "pedersen"),
            behav_found=[1] * 4,
        )
    assert "pdf_tide" not in runstore.open_run(run)


def test_pedersen_gets_tide_found_from_still(tmp_path, monkeypatch):
    seen = {}

    def still(depth, constants, **kw):
        return _likelihood(0)

    def pedersen(depth, constants, **kw):
        seen.update(kw)
        return _likelihood(1)

    monkeypatch.setattr(th, "still_tag_tide_likelihood", still)
    monkeypatch.setattr(th, "pedersen_tide_likelihood", pedersen)
    out = tide.compute_tide_likelihoods(
        None, None, ("pedersen",), still_kwargs={"sigma": 1.0, "water_column": 3}
    )
    assert list(out) == ["pedersen"]
    assert seen["tide_found"].values.tolist() == [1.0, 0.0, 1.0, 0.0]


def test_combine_never_multiplies_a_stored_tide_variant():
    ds = _likelihood(0)[["pdf"]]
    ds = ds.assign(pdf_tide=ds["pdf"] * 2, mask=("cells", np.ones(3, bool)))
    ds = ds.assign_coords(
        latitude=("cells", [0.0, 1.0, 2.0]), longitude=("cells", [0.0, 1.0, 2.0])
    )
    with_variant = ds.assign(pdf_tide_pedersen=ds["pdf"] ** 3)
    with_variant["pdf_tide_pedersen"].attrs["stored_only"] = 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = pdf.combine_emission_pdf(with_variant)
        b = pdf.combine_emission_pdf(ds)
    xr.testing.assert_identical(a, b)


def test_a_real_term_is_never_stored_only():
    ds = _likelihood(0)[["pdf"]]
    ds = ds.assign(pdf_tide=ds["pdf"] * 2, mask=("cells", np.ones(3, bool)))
    ds["pdf_tide"].attrs["stored_only"] = 1  # e.g. a variant renamed to pdf_tide
    assert not pdf.is_stored_only("pdf_tide", ds["pdf_tide"])
    assert pdf.is_stored_only("pdf_tide_x", ds["pdf_tide"])


def test_step_tide_drops_stored_only_and_study_terms_stay(tmp_path):
    run = str(tmp_path / "p.zarr" / "T1" / "e")
    _emission(run)
    cells = th.make_cell_ids([1, 2, 3], 2, "WGS84")
    ds = xr.Dataset(
        {
            "pdf_tide": (("time", "cells"), np.full((4, 3), 1 / 3.0)),
            "pdf_tide_gauge": (("time", "cells"), np.full((4, 3), 1 / 3.0)),
        },
        coords={"time": TIMES, "cell_ids": cells},
    )
    ds["pdf_tide"].attrs["stored_only"] = 1
    runstore.write_step(ds, run, "tide")
    assert "stored_only" not in runstore.open_run(run)["pdf_tide"].attrs
    terms = runstore.open_terms(run)
    assert "pdf_tide" in terms and "pdf_tide_gauge" in terms
    assert set(terms.attrs["sources"]) == {"pdf", "pdf_tide", "pdf_tide_gauge"}


def test_tag_record_units_and_attrs(tmp_path):
    log = _tag_log()
    log["pressure"].attrs.update(units="dbar", pressure_offset_m=1.5)
    run = str(tmp_path / "p.zarr" / "T1" / "e")
    runstore.write_tag_record(log, run)
    attrs = runstore.open_run(run)["tag_depth"].attrs
    assert attrs["units"] == "m" and attrs["original_units"] == "dbar"
    assert attrs["pressure_offset_m"] == 1.5
    bad = _tag_log()
    bad["pressure"].attrs["units"] = "Pa"
    with pytest.raises(ValueError):
        runstore.write_tag_record(bad, str(tmp_path / "p.zarr" / "T2" / "e"))
    huge = _tag_log()
    huge["pressure"] = huge["pressure"] * 1e4
    with pytest.raises(ValueError):
        runstore.write_tag_record(huge, str(tmp_path / "p.zarr" / "T3" / "e"))


@pytest.mark.parametrize("unit", ["us", "s"])
def test_tag_time_encoding_is_kept(tmp_path, unit):
    log = _tag_log()
    log = log.assign_coords(time=log["time"].values.astype(f"datetime64[{unit}]"))
    run = str(tmp_path / "p.zarr" / "T1" / "e")
    runstore.write_tag_record(log, run)
    import zarr

    t = zarr.open_group(str(tmp_path / "p.zarr" / "T1" / "e"), mode="r")["tag_time"]
    assert t.dtype == np.int64
    assert t.attrs["units"].startswith("seconds since")
    back = runstore.open_run(run)
    np.testing.assert_array_equal(
        back["tag_time"].values.astype("datetime64[ns]"),
        log["time"].values.astype("datetime64[ns]"),
    )


def test_emission_then_tag_record_and_delete_keeps_conventions(tmp_path):
    run = str(tmp_path / "p.zarr" / "T1" / "e")
    _emission(run)
    runstore.write_tag_record(_tag_log(), run)
    assert "tag_depth" in runstore.open_run(run)
    runstore.delete_from_step(run, "emission")
    back = runstore.open_run(run)
    assert "tag_depth" in back and "pdf_temperature" not in back
    assert back.attrs.get("Conventions")


def test_pedersen_gets_the_time_step_and_water_column_of_still(monkeypatch):
    seen = {}
    monkeypatch.setattr(
        th, "still_tag_tide_likelihood", lambda d, c, **kw: _likelihood(0)
    )

    def pedersen(depth, constants, **kw):
        seen.update(kw)
        return _likelihood(1)

    monkeypatch.setattr(th, "pedersen_tide_likelihood", pedersen)
    tide.compute_tide_likelihoods(
        None,
        None,
        ("still", "pedersen"),
        still_kwargs={"sigma": 1.0, "time_step": "1D", "freq": "1h", "water_column": 5},
    )
    assert seen["time_step"] == "1D" and seen["freq"] == "1h"
    assert seen["water_column"] == 5
    with pytest.raises(ValueError, match="water_column"):
        tide.compute_tide_likelihoods(
            None, None, ("pedersen",), still_kwargs={"sigma": 1.0}
        )


def test_rejected_second_payload_writes_nothing_and_can_be_retried(tmp_path):
    run = str(tmp_path / "p.zarr" / "T1" / "e")
    _emission(run)
    bad = _likelihood(1).drop_vars("ocean_mask")
    likelihoods = {"still": _likelihood(0), "pedersen": bad}
    with pytest.raises(ValueError, match="ocean_mask"):
        tide.write_tide_terms(
            likelihoods,
            run,
            tide_method="still",
            tide_methods=("still", "pedersen"),
            behav_found=[1] * 4,
        )
    back = runstore.open_run(run)
    assert "pdf_tide" not in back and "tide_methods_stored" not in back.attrs
    likelihoods["pedersen"] = _likelihood(1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tide.write_tide_terms(
            likelihoods,
            run,
            tide_method="still",
            tide_methods=("still", "pedersen"),
            behav_found=[1] * 4,
        )
    assert list(runstore.open_run(run).attrs["tide_methods_stored"]) == [
        "still",
        "pedersen",
    ]


def test_a_failed_variant_write_is_taken_back(tmp_path, monkeypatch):
    run = str(tmp_path / "p.zarr" / "T1" / "e")
    _emission(run)
    likelihoods = {"still": _likelihood(0), "pedersen": _likelihood(1)}
    real = runstore.write_tide_variant

    def failing(*args, **kw):
        raise OSError("lost connection")

    monkeypatch.setattr(runstore, "write_tide_variant", failing)
    with pytest.raises(OSError):
        tide.write_tide_terms(
            likelihoods,
            run,
            tide_method="still",
            tide_methods=("still", "pedersen"),
            behav_found=[1] * 4,
        )
    monkeypatch.setattr(runstore, "write_tide_variant", real)
    back = runstore.open_run(run)
    assert "pdf_tide" not in back and "tide_methods_stored" not in back.attrs
    assert not [n for n in back.variables if str(n).startswith("pdf_tide")]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        written = tide.write_tide_terms(
            likelihoods,
            run,
            tide_method="still",
            tide_methods=("still", "pedersen"),
            behav_found=[1] * 4,
        )
    assert written == ["pdf_tide", "pdf_tide_pedersen"]


def test_tide_terms_are_refused_after_the_combined_step(tmp_path):
    run = str(tmp_path / "p.zarr" / "T1" / "e")
    _emission(run)
    combined = _likelihood(0)[["pdf"]]
    runstore.write_step(combined, run, "combined")
    with pytest.raises(runstore.RunExistsError):
        tide.write_tide_terms(
            {"still": _likelihood(0)}, run, tide_method="still", behav_found=[1] * 4
        )
    assert "pdf_combined" in runstore.open_run(run)


def test_a_failed_writer_does_not_delete_a_concurrent_writers_results(
    tmp_path, monkeypatch
):
    run = str(tmp_path / "p.zarr" / "T1" / "e")
    _emission(run)
    likelihoods = {"still": _likelihood(0), "pedersen": _likelihood(1)}
    kw = dict(tide_method="still", tide_methods=("still", "pedersen"))
    real = runstore.check_tide_writable
    done = []

    def preflight_then_other_writer(target_root, **options):
        real(target_root, **options)  # writer A passes its check ...
        if not done:  # ... then writer B completes before A's first write
            done.append(True)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                tide.write_tide_terms(likelihoods, run, behav_found=[1] * 4, **kw)

    monkeypatch.setattr(runstore, "check_tide_writable", preflight_then_other_writer)
    with pytest.raises(runstore.RunExistsError):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tide.write_tide_terms(likelihoods, run, behav_found=[1] * 4, **kw)
    back = runstore.open_run(run)
    assert "pdf_tide" in back and "pdf_tide_pedersen" in back
    assert list(back.attrs["tide_methods_stored"]) == ["still", "pedersen"]
    assert runstore.open_source(run, "sources/tide") is not None
