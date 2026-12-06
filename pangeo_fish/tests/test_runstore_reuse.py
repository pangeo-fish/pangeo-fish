"""Running a notebook again from the top: the same content is reused, other content refused."""

import warnings

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from pangeo_fish import helpers, runstore, tide
from pangeo_fish.tests.test_helpers_device import (  # noqa: F401 (fixture)
    _optimize,
    _write_run,
    emission,
)
from pangeo_fish.tests.test_runstore_redo import _healpix


def _snapshot(run):
    """Modification time of every file of the run folder."""
    root = runstore.run_location(run).path
    import os

    return {
        os.path.join(d, f): os.stat(os.path.join(d, f)).st_mtime_ns
        for d, _, files in os.walk(os.path.dirname(root))
        for f in files
    }


@pytest.fixture
def run(tmp_path):
    return runstore.run_path(tmp_path / "p.zarr", "T", "e")


# --- write_step -------------------------------------------------------------------


def test_same_step_again_writes_nothing(run):
    first = runstore.write_step(_healpix(["diff", "XE"]), run, "diff")
    before = _snapshot(run)
    attrs = runstore.read_run_attrs(run)
    second = runstore.write_step(_healpix(["diff", "XE"]), run, "diff")
    assert _snapshot(run) == before  # no file written or touched
    assert runstore.read_run_attrs(run) == attrs
    assert list(second.data_vars) == ["diff", "XE"]
    xr.testing.assert_equal(second["diff"].compute(), first["diff"].compute())


def test_same_step_with_nan_and_lazy_data_is_reused(run):
    ds = _healpix(["pdf", "initial", "final", "mask"])
    ds["pdf"] = ds["pdf"].where(ds["pdf"] > 0.3)  # NaN where not
    runstore.write_step(ds, run, "emission")
    before = _snapshot(run)
    runstore.write_step(ds.chunk({"time": 1}), run, "emission")
    assert _snapshot(run) == before


def test_step_stored_with_other_values_is_refused_and_named(run):
    runstore.write_step(_healpix(["diff", "XE"]), run, "diff")
    other = _healpix(["diff", "XE"])
    other["diff"] = other["diff"] + 1.0
    with pytest.raises(runstore.RunExistsError) as info:
        runstore.write_step(other, run, "diff")
    text = str(info.value)
    assert "stored with other values" in text
    assert "['diff']" in text.split("stored with other values")[1].split(")")[0]
    assert 'redo_from="diff"' in text


def test_step_stored_with_other_attributes_is_refused(run):
    runstore.write_step(_healpix(["diff", "XE"]), run, "diff")
    other = _healpix(["diff", "XE"])
    other["XE"].attrs["note"] = "another"
    with pytest.raises(runstore.RunExistsError, match="stored with other values"):
        runstore.write_step(other, run, "diff")


def test_reuse_false_is_the_strict_refusal(run):
    runstore.write_step(_healpix(["diff", "XE"]), run, "diff")
    with pytest.raises(runstore.RunExistsError, match="redo_from"):
        runstore.write_step(_healpix(["diff", "XE"]), run, "diff", reuse=False)


def test_part_of_a_step_stored_keeps_the_refusal(run):
    runstore.write_step(_healpix(["diff"]), run, "diff")
    with pytest.raises(runstore.RunExistsError):
        runstore.write_step(_healpix(["diff", "XE"]), run, "diff")
    assert "XE" not in runstore.open_run(run)


def test_a_redo_still_writes_the_new_values(run):
    runstore.write_step(_healpix(["diff", "XE"]), run, "diff")
    runstore.delete_from_step(run, "diff")
    other = _healpix(["diff", "XE"])
    other["diff"] = other["diff"] + 1.0
    runstore.write_step(other, run, "diff")
    np.testing.assert_array_equal(
        runstore.open_run(run)["diff"].values, other["diff"].values
    )


# --- write_source, write_resampling_info -------------------------------------------


def _model():
    return xr.Dataset(
        {"diff": (("time", "lat"), np.ones((5, 2)), {"units": "K"})},
        coords={
            "time": pd.date_range("2024-01-01", periods=5, freq="12h"),
            "lat": [1.0, 2.0],
        },
    )


def test_same_source_again_writes_nothing(run):
    runstore.write_source(_model(), run, "model_grid")
    before = _snapshot(run)
    again = runstore.write_source(_model(), run, "model_grid")
    assert _snapshot(run) == before
    assert float(again["diff"].sum()) == 10.0


def test_source_stored_with_other_content_is_refused(run):
    runstore.write_source(_model(), run, "model_grid")
    other = _model()
    other["diff"] = other["diff"] + 1.0
    with pytest.raises(runstore.RunExistsError, match="stored with other values"):
        runstore.write_source(other, run, "model_grid")
    other = _model()
    other["diff"].attrs["units"] = "degC"
    with pytest.raises(runstore.RunExistsError, match=r"\['diff'\]"):
        runstore.write_source(other, run, "model_grid")
    with pytest.raises(runstore.RunExistsError, match="redo_from"):
        runstore.write_source(_model(), run, "model_grid", reuse=False)


def test_resampling_info(run):
    runstore.write_resampling_info(run, {"refinement_level": 2})
    runstore.write_resampling_info(run, {"refinement_level": 2})
    with pytest.raises(runstore.RunExistsError, match="resampling_info"):
        runstore.write_resampling_info(run, {"refinement_level": 3})
    with pytest.raises(runstore.RunExistsError, match="resampling_info"):
        runstore.write_resampling_info(run, {"refinement_level": 2}, reuse=False)


# --- optimize_pdf ---------------------------------------------------------------------


def _no_fit(monkeypatch):
    def fail(self, *args, **kwargs):
        raise AssertionError("the fit ran")

    monkeypatch.setattr(helpers.EagerBoundsSearch, "fit_single_parameter", fail)


def test_optimize_pdf_reuses_the_stored_fit(emission, tmp_path, monkeypatch):  # noqa: F811
    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    kw = dict(save_parameters=True, target_root=run)
    first, ds_first = _optimize(emission, "FFTConv", "cpu", **kw)
    settings = first["settings"]
    assert settings["conv_method"] == "FFTConv"
    assert settings["maximum_speed"] == {"magnitude": 3.0, "units": "kilometer / hour"}
    assert settings["tolerance_km"] == pytest.approx(0.001)
    assert runstore.read_parameters(run)["settings"] == settings

    _no_fit(monkeypatch)
    second, ds_second = _optimize(emission, "FFTConv", "cpu", **kw)
    assert second == runstore.read_parameters(run)
    assert second["sigma"] == first["sigma"]
    assert ds_second.attrs["sigma"] == ds_first.attrs["sigma"]

    # other settings: refused before the fit
    with pytest.raises(runstore.RunExistsError, match="adjustment_factor") as info:
        helpers.optimize_pdf(
            ds=emission,
            adjustment_factor=2.0,
            truncate=None,
            maximum_speed=_speed(),
            tolerance=_length(),
            save_parameters=True,
            target_root=run,
        )
    assert 'redo_from="parameters"' in str(info.value)


def _speed():
    from pint_xarray import unit_registry as ureg

    return ureg.Quantity(3.0, "km / h")


def _length():
    from pint_xarray import unit_registry as ureg

    return ureg.Quantity(1.0, "m")


def test_optimize_pdf_without_stored_settings_fits_as_before(
    emission,  # noqa: F811
    tmp_path,
    monkeypatch,
):
    run = _write_run(emission, tmp_path, "FFTConv")  # parameters without settings
    assert "settings" not in runstore.read_parameters(run)
    called = []
    real = helpers.EagerBoundsSearch.fit_single_parameter

    def spy(self, *args, **kwargs):
        called.append(True)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(helpers.EagerBoundsSearch, "fit_single_parameter", spy)
    with pytest.raises(runstore.RunExistsError):  # another value than the stored one
        _optimize(emission, "FFTConv", "cpu", save_parameters=True, target_root=run)
    assert called


def test_optimize_pdf_reuse_false_fits(emission, tmp_path, monkeypatch):  # noqa: F811
    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    kw = dict(save_parameters=True, target_root=run)
    _optimize(emission, "FFTConv", "cpu", **kw)
    called = []
    real = helpers.EagerBoundsSearch.fit_single_parameter

    def spy(self, *args, **kwargs):
        called.append(True)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(helpers.EagerBoundsSearch, "fit_single_parameter", spy)
    # the fit runs; the write accepts an identical result and refuses another
    try:
        _optimize(emission, "FFTConv", "cpu", reuse=False, **kw)
    except runstore.RunExistsError:
        pass
    assert called


# --- compute_states ---------------------------------------------------------------------


@pytest.mark.filterwarnings("ignore:A .predictor_index. entry:RuntimeWarning")
def test_compute_states_reuses_the_stored_states(emission, tmp_path, monkeypatch):  # noqa: F811
    run = _write_run(emission, tmp_path, "FFTConv")
    chunks = {"time": -1}
    first = helpers.compute_states(ds=emission, target_root=run, chunks=chunks)
    before = _snapshot(run)
    assert runstore.open_run(run)["states"].attrs["density_requested"] == "default"

    def fail(*args, **kwargs):
        raise AssertionError("the states were computed again")

    monkeypatch.setattr(helpers, "_build_estimator", fail)
    second = helpers.compute_states(ds=emission, target_root=run, chunks=chunks)
    assert _snapshot(run) == before
    np.testing.assert_allclose(second["states"].values, first["states"].values)

    # another density than the stored states: refused, with the redo_from hint
    with pytest.raises(runstore.RunExistsError, match="density") as info:
        helpers.compute_states(
            ds=emission, target_root=run, chunks=chunks, density=True
        )
    assert 'redo_from="states"' in str(info.value)
    # reuse=False computes (and the write then refuses nothing: same values)
    with pytest.raises(AssertionError, match="computed again"):
        helpers.compute_states(
            ds=emission, target_root=run, chunks=chunks, reuse=False
        )


# --- write_tide_terms -------------------------------------------------------------------


def _tide_run(tmp_path):
    from pangeo_fish.tests.test_runstore_tag_record import _emission

    run = str(tmp_path / "p.zarr" / "T1" / "e")
    _emission(run)
    return run


def _tide_call(run, shift=0, **kw):
    from pangeo_fish.tests.test_runstore_tag_record import _likelihood

    likelihoods = {"still": _likelihood(shift), "pedersen": _likelihood(shift + 1)}
    options = dict(
        tide_method="still", tide_methods=("still", "pedersen"), behav_found=[1] * 4
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return tide.write_tide_terms(likelihoods, run, **(options | kw))


def test_same_tide_terms_again_write_nothing(tmp_path):
    run = _tide_run(tmp_path)
    names = _tide_call(run)
    before = _snapshot(run)
    assert _tide_call(run) == names == ["pdf_tide", "pdf_tide_pedersen"]
    assert _snapshot(run) == before


def test_tide_terms_with_other_values_are_refused(tmp_path):
    run = _tide_run(tmp_path)
    _tide_call(run)
    with pytest.raises(runstore.RunExistsError, match="stored with other values"):
        _tide_call(run, shift=2)
    with pytest.raises(runstore.RunExistsError, match="tide_methods_stored"):
        _tide_call(run, tide_methods=("still",))


def test_tide_terms_reuse_false_is_refused(tmp_path):
    run = _tide_run(tmp_path)
    _tide_call(run)
    with pytest.raises(runstore.RunExistsError, match="pdf_tide"):
        _tide_call(run, reuse=False)


def test_demo_tide_cells_twice(tmp_path):
    # the complete demo: write_tide_pdf_healpix, then merge_tide_with_total(save=True)
    from pangeo_fish import tide_healpix
    from pangeo_fish.tests.test_runstore_tag_record import _likelihood

    run = _tide_run(tmp_path)

    def cells():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tide_healpix.write_tide_pdf_healpix(
                _likelihood(0), run, behav_found=[1] * 4
            )
            tide.merge_tide_with_total(run, None, save=True)

    cells()
    before = _snapshot(run)
    cells()
    assert _snapshot(run) == before
