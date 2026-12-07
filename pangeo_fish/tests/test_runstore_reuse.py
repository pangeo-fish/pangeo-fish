"""Running a notebook again from the top: the same content is reused, other content refused."""

import ast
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


def test_step_with_other_group_attributes_is_refused(run):
    # ``sources`` lists the terms of pdf_combined: another list is another step
    ds = _healpix(["pdf", "initial", "final", "mask"])
    ds.attrs["sources"] = ["pdf"]
    runstore.write_step(ds, run, "combined")
    again = ds.copy()
    again.attrs["sources"] = ["pdf", "pdf_tide"]
    with pytest.raises(runstore.RunExistsError, match="sources"):
        runstore.write_step(again, run, "combined")
    assert runstore.read_run_attrs(run)["sources"] == ["pdf_temperature"]
    # the same list is the same step
    runstore.write_step(ds, run, "combined")


def test_step_that_would_add_attributes_is_refused(run):
    ds = _healpix(["pdf", "initial", "final", "mask"])
    runstore.write_step(ds, run, "combined")
    again = ds.copy()
    again.attrs["sources"] = ["pdf"]  # not recorded by the stored step
    with pytest.raises(runstore.RunExistsError, match="sources"):
        runstore.write_step(again, run, "combined")
    assert "sources" not in runstore.read_run_attrs(run)


def test_step_with_another_dtype_is_refused(run):
    ds = _healpix(["diff", "XE"])
    ds = ds.assign(diff=ds["diff"].astype("float32"))
    runstore.write_step(ds, run, "diff")
    runstore.write_step(ds, run, "diff")  # the same dtype: reused
    other = ds.assign(diff=ds["diff"].astype("float64"))
    with pytest.raises(runstore.RunExistsError, match="stored with other values"):
        runstore.write_step(other, run, "diff")
    assert runstore.open_run(run)["diff"].dtype == np.float32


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


def test_source_stored_with_other_group_attributes_is_refused(run):
    ds = _model()
    ds.attrs["source_model"] = "A"
    ds["diff"].attrs["comment"] = "kept"
    runstore.write_source(ds, run, "model_grid")
    other = ds.copy(deep=True)
    other.attrs["source_model"] = "B"
    other["diff"].attrs.pop("comment")
    with pytest.raises(runstore.RunExistsError, match="stored with other"):
        runstore.write_source(other, run, "model_grid")
    # each change alone is refused too
    one = ds.copy(deep=True)
    one.attrs["source_model"] = "B"
    with pytest.raises(runstore.RunExistsError, match="stored with other"):
        runstore.write_source(one, run, "model_grid")
    two = ds.copy(deep=True)
    two["diff"].attrs.pop("comment")
    with pytest.raises(runstore.RunExistsError, match="stored with other"):
        runstore.write_source(two, run, "model_grid")
    assert runstore.open_run(run) is not None
    # the same content (with its attributes) is reused
    runstore.write_source(ds, run, "model_grid")


def test_source_with_another_dtype_or_coordinate_is_refused(run):
    runstore.write_source(_model(), run, "model_grid")
    other = _model()
    other["diff"] = other["diff"].astype("float32")
    with pytest.raises(runstore.RunExistsError, match="stored with other"):
        runstore.write_source(other, run, "model_grid")
    other = _model().assign_coords(extra=("lat", [1, 2]))
    with pytest.raises(runstore.RunExistsError, match="stored with other"):
        runstore.write_source(other, run, "model_grid")


@pytest.mark.filterwarnings("ignore::xarray.coding.common.SerializationWarning")
def test_source_with_a_string_variable_is_reused(run):
    ds = _model()
    ds["station"] = ("lat", np.array(["a", "bb"], dtype=object))
    runstore.write_source(ds, run, "model_grid")
    before = _snapshot(run)
    again = runstore.write_source(ds, run, "model_grid")
    assert _snapshot(run) == before
    assert list(again["station"].values) == ["a", "bb"]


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


def test_optimize_pdf_reuses_the_stored_fit(
    emission, tmp_path, monkeypatch
):  # noqa: F811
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


def test_optimize_pdf_with_another_emission_is_not_reused(
    emission, tmp_path, monkeypatch  # noqa: F811
):
    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    kw = dict(save_parameters=True, target_root=run)
    _optimize(emission, "FFTConv", "cpu", **kw)
    stored = runstore.read_parameters(run)

    # two interior likelihood peaks moved to another cell: same run, same options
    other = emission.copy(deep=True)
    pdf = other["pdf"].values.copy()
    pdf[1:3] = np.roll(pdf[1:3], 5, axis=1)
    other["pdf"] = other["pdf"].copy(data=pdf)
    _no_fit(monkeypatch)
    with pytest.raises(runstore.RunExistsError, match="input data") as info:
        _optimize(other, "FFTConv", "cpu", **kw)
    assert 'redo_from="parameters"' in str(info.value)
    assert runstore.read_parameters(run) == stored

    # the same data on another time axis (another sampling interval)
    slower = emission.assign_coords(
        time=pd.date_range("2022-06-13", periods=emission.sizes["time"], freq="12h")
    )
    with pytest.raises(runstore.RunExistsError, match="input data"):
        _optimize(slower, "FFTConv", "cpu", **kw)


def _in_microseconds(ds):
    """The same emission with datetime64[us] times (pandas 3), as in memory."""
    return ds.assign_coords(time=ds["time"].values.astype("datetime64[us]"))


def test_optimize_pdf_reuses_the_fit_for_the_stored_emission(
    emission, tmp_path, monkeypatch  # noqa: F811
):
    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    kw = dict(save_parameters=True, target_root=run)
    in_memory = _in_microseconds(emission)
    first, _ = _optimize(in_memory, "FFTConv", "cpu", **kw)
    runstore.write_step(in_memory, run, "combined")
    stored = runstore.open_step(run, "combined")  # times in ns, more grid attributes
    _no_fit(monkeypatch)
    second, _ = _optimize(stored, "FFTConv", "cpu", **kw)
    assert second == runstore.read_parameters(run)
    assert second["sigma"] == first["sigma"]


def test_optimize_pdf_final_with_another_time_step_is_refused(
    emission, tmp_path, monkeypatch  # noqa: F811
):
    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    kw = dict(save_parameters=True, target_root=run, final=True)
    first, _ = _optimize(emission, "FFTConv", "cpu", **kw)
    assert first["time_step_seconds"] == 86400
    slower = emission.assign_coords(
        time=pd.date_range("2022-06-13", periods=emission.sizes["time"], freq="12h")
    )
    with pytest.raises(runstore.RunExistsError):
        _optimize(slower, "FFTConv", "cpu", **kw)
    assert runstore.read_parameters(run)["time_step_seconds"] == 86400


def test_optimize_pdf_repeats_a_fit_stored_without_settings(
    emission, tmp_path  # noqa: F811
):
    # a deterministic fit of an earlier version: the parameters have no settings
    fresh = runstore.run_path(tmp_path / "p.zarr", "T", "fresh")
    first, _ = _optimize(
        emission, "FFTConv", "cpu", save_parameters=True, target_root=fresh
    )
    legacy = {
        k: v for k, v in runstore.read_parameters(fresh).items() if k != "settings"
    }

    # xdggs writes the keys of the ellipsoid in a varying order: stored in the reverse one
    def reverse(match):
        found = ast.literal_eval(match.group(0))
        return str(dict(sorted(found.items(), reverse=True)))

    legacy["predictor_factory"]["kwargs"] = {
        k: helpers._DICT_LITERAL.sub(reverse, v)
        for k, v in legacy["predictor_factory"]["kwargs"].items()
    }
    run = runstore.run_path(tmp_path / "p.zarr", "T", "legacy")
    runstore.write_step(emission, run, "combined")
    runstore.write_parameters(run, legacy)
    before = _snapshot(run)

    again, _ = _optimize(
        emission, "FFTConv", "cpu", save_parameters=True, target_root=run
    )
    assert _snapshot(run) == before  # nothing written
    assert runstore.read_parameters(run) == legacy
    assert again["sigma"] == first["sigma"]
    # another result is still refused
    other = {**legacy, "sigma": [s * 2 for s in legacy["sigma"]]}
    run2 = runstore.run_path(tmp_path / "p.zarr", "T", "legacy2")
    runstore.write_step(emission, run2, "combined")
    runstore.write_parameters(run2, other)
    with pytest.raises(runstore.RunExistsError):
        _optimize(emission, "FFTConv", "cpu", save_parameters=True, target_root=run2)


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
def test_compute_states_reuses_the_stored_states(
    emission, tmp_path, monkeypatch
):  # noqa: F811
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
        helpers.compute_states(ds=emission, target_root=run, chunks=chunks, reuse=False)


@pytest.mark.filterwarnings("ignore:A .predictor_index. entry:RuntimeWarning")
def test_compute_states_with_another_emission_is_not_reused(
    emission, tmp_path, monkeypatch  # noqa: F811
):
    run = _write_run(emission, tmp_path, "FFTConv")
    chunks = {"time": -1}
    first = helpers.compute_states(ds=emission, target_root=run, chunks=chunks)
    stored = runstore.open_run(run)["states"].values.copy()

    # the same emission passed again: the stored states, nothing computed
    real = helpers._build_estimator

    def fail(*args, **kwargs):
        raise AssertionError("the states were computed again")

    monkeypatch.setattr(helpers, "_build_estimator", fail)
    again = helpers.compute_states(ds=emission, target_root=run, chunks=chunks)
    np.testing.assert_allclose(again["states"].values, first["states"].values)
    # the ellipsoid of the grid, asked for, is the same computation
    helpers.compute_states(
        ds=emission, target_root=run, chunks=chunks, ellipsoid="WGS84"
    )

    # one time step of the likelihood rolled: other states, never the stored ones
    other = emission.copy(deep=True)
    pdf = other["pdf"].values.copy()
    pdf[2] = np.roll(pdf[2], 7)
    other["pdf"] = other["pdf"].copy(data=pdf)
    with pytest.raises(AssertionError, match="computed again"):
        helpers.compute_states(ds=other, target_root=run, chunks=chunks)
    # with the estimator working, the write refuses the other states
    monkeypatch.setattr(helpers, "_build_estimator", real)
    with pytest.raises(runstore.RunExistsError, match="stored with other values"):
        helpers.compute_states(ds=other, target_root=run, chunks=chunks)
    np.testing.assert_array_equal(runstore.open_run(run)["states"].values, stored)


@pytest.mark.filterwarnings("ignore:A .predictor_index. entry:RuntimeWarning")
@pytest.mark.parametrize("ellipsoid", [None, "WGS84"])
def test_compute_states_reuses_the_states_whichever_emission_representation(
    emission, tmp_path, monkeypatch, ellipsoid  # noqa: F811
):
    run = _write_run(emission, tmp_path, "FFTConv")
    chunks = {"time": -1}
    helpers.compute_states(target_root=run, chunks=chunks)  # the stored emission
    before = _snapshot(run)

    def fail(*args, **kwargs):
        raise AssertionError("the states were computed again")

    monkeypatch.setattr(helpers, "_build_estimator", fail)
    helpers.compute_states(
        ds=_in_microseconds(emission),
        target_root=run,
        chunks=chunks,
        ellipsoid=ellipsoid,
    )
    assert _snapshot(run) == before


@pytest.mark.filterwarnings("ignore:A .predictor_index. entry:RuntimeWarning")
def test_compute_states_with_states_stored_without_a_record_of_their_inputs(
    emission, tmp_path, monkeypatch  # noqa: F811
):
    run = _write_run(emission, tmp_path, "FFTConv")
    chunks = {"time": -1}
    # states of an earlier version: no input_data attribute
    monkeypatch.setattr(helpers, "_states_inputs", lambda *args, **kwargs: None)
    helpers.compute_states(ds=emission, target_root=run, chunks=chunks)
    monkeypatch.undo()
    assert "input_data" not in runstore.open_run(run)["states"].attrs
    before = _snapshot(run)
    # the same emission: the stored states, whatever they lack
    again = helpers.compute_states(ds=emission, target_root=run, chunks=chunks)
    assert _snapshot(run) == before
    assert "input_data" not in again["states"].attrs
    # another emission is still refused
    other = emission.copy(deep=True)
    pdf = other["pdf"].values.copy()
    pdf[2] = np.roll(pdf[2], 7)
    other["pdf"] = other["pdf"].copy(data=pdf)
    with pytest.raises(runstore.RunExistsError):
        helpers.compute_states(ds=other, target_root=run, chunks=chunks)


def _legacy_states(path):
    ds = _healpix(["states"], n_time=3)
    ds["sigma"] = ("time", np.array([1.0, 2.0, 3.0]), {"units": "km"})
    ds.to_zarr(path / "states.zarr", zarr_format=2, mode="w")
    return ds


@pytest.mark.parametrize("parent", ["none", "run group without states"])
def test_compute_states_reuses_the_states_of_a_legacy_layout(tmp_path, parent):
    run = tmp_path / "legacy_run"
    run.mkdir()
    legacy = _legacy_states(run)
    if parent == "run group without states":
        runstore.write_step(_healpix(["diff", "XE"]), str(run), "diff")
    states = helpers.compute_states(target_root=str(run), chunks={"time": -1})
    assert set(states.data_vars) == {"states", "sigma"}
    np.testing.assert_allclose(states["states"].values, legacy["states"].values)
    np.testing.assert_allclose(states["sigma"].values, [1.0, 2.0, 3.0])


def test_compute_states_returns_the_sigma_stored_with_the_states(tmp_path):
    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    ds = _healpix(["states"], n_time=3)
    ds["sigma"] = ("time", np.array([1.0, 2.0, 3.0]), {"units": "km"})
    runstore.write_step(ds, run, "states")
    states = helpers.compute_states(target_root=run, chunks={"time": -1})
    assert set(states.data_vars) == {"states", "sigma"}
    np.testing.assert_allclose(states["sigma"].values, [1.0, 2.0, 3.0])


# --- the out-of-memory HMM (in_memory=False) with reuse ---------------------------------


def test_the_input_hash_of_a_lazy_emission_is_that_of_the_computed_one(
    emission,  # noqa: F811
):
    lazy = emission.chunk({"time": 1})
    # a lazy variable is read one chunk along time at a time, never whole
    loaded = []
    original = xr.Variable.values.fget

    def spy(self):
        loaded.append(self.shape)
        return original(self)

    xr.Variable.values = property(spy)
    try:
        lazy_hash = helpers._data_fingerprint(lazy)
    finally:
        xr.Variable.values = property(original)
    assert helpers._data_fingerprint(emission) == lazy_hash
    assert (emission["pdf"].sizes["time"], *emission["pdf"].shape[1:]) not in loaded
    assert (1, emission["pdf"].shape[1]) in loaded


def test_the_input_hash_leaves_an_unrelated_lazy_map_unread(emission):  # noqa: F811
    import dask
    import dask.array as da

    def fail():
        raise AssertionError("an unrelated map was read")

    shape = (emission.sizes["time"], emission.sizes["cells"])
    extra = da.from_delayed(dask.delayed(fail)(), shape=shape, dtype="f8")
    lazy = emission.chunk({"time": 2}).assign(unrelated=(("time", "cells"), extra))
    assert helpers._data_fingerprint(lazy) == helpers._data_fingerprint(emission)


def test_optimize_pdf_out_of_memory_reuses_the_stored_fit(
    emission, tmp_path, monkeypatch  # noqa: F811
):
    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    kw = dict(save_parameters=True, target_root=run)
    lazy = emission.chunk({"time": 2})
    first, out = _optimize(lazy, "FFTConv", "cpu", in_memory=False, **kw)
    assert out["pdf"].chunks is not None  # still lazy
    _no_fit(monkeypatch)
    # the same data lazy, and in memory: the fit is reused
    second, out = _optimize(lazy, "FFTConv", "cpu", in_memory=False, **kw)
    assert second == runstore.read_parameters(run)
    assert out["pdf"].chunks is not None
    third, _ = _optimize(emission, "FFTConv", "cpu", **kw)
    assert third["sigma"] == first["sigma"]
    # other data are refused before the fit
    other = emission.copy(deep=True)
    pdf = other["pdf"].values.copy()
    pdf[1:3] = np.roll(pdf[1:3], 5, axis=1)
    other["pdf"] = other["pdf"].copy(data=pdf)
    with pytest.raises(runstore.RunExistsError, match="input data"):
        _optimize(other.chunk({"time": 2}), "FFTConv", "cpu", in_memory=False, **kw)


@pytest.mark.filterwarnings("ignore:A .predictor_index. entry:RuntimeWarning")
def test_compute_states_out_of_memory_reuses_the_stored_states(
    emission, tmp_path, monkeypatch  # noqa: F811
):
    run = _write_run(emission, tmp_path, "FFTConv")
    chunks = {"time": 2}
    first = helpers.compute_states(target_root=run, chunks=chunks, in_memory=False)
    before = _snapshot(run)

    def fail(*args, **kwargs):
        raise AssertionError("the states were computed again")

    monkeypatch.setattr(helpers, "_build_estimator", fail)
    # from the run: returned before anything is loaded
    again = helpers.compute_states(target_root=run, chunks=chunks, in_memory=False)
    np.testing.assert_allclose(again["states"].values, first["states"].values)
    # with a lazy ds: the emission is hashed chunk by chunk, then the states reused
    lazy = emission.chunk({"time": 2})
    helpers.compute_states(ds=lazy, target_root=run, chunks=chunks, in_memory=False)
    assert _snapshot(run) == before
    # another emission: computed, and the write refuses it
    other = emission.copy(deep=True)
    pdf = other["pdf"].values.copy()
    pdf[2] = np.roll(pdf[2], 7)
    other["pdf"] = other["pdf"].copy(data=pdf)
    with pytest.raises(AssertionError, match="computed again"):
        helpers.compute_states(
            ds=other.chunk({"time": 2}),
            target_root=run,
            chunks=chunks,
            in_memory=False,
        )


@pytest.mark.filterwarnings("ignore:A .predictor_index. entry:RuntimeWarning")
def test_compute_states_out_of_memory_with_states_stored_without_a_record(
    emission, tmp_path, monkeypatch  # noqa: F811
):
    run = _write_run(emission, tmp_path, "FFTConv")
    chunks = {"time": 2}
    lazy = emission.chunk({"time": 2})
    monkeypatch.setattr(helpers, "_states_inputs", lambda *args, **kwargs: None)
    helpers.compute_states(ds=lazy, target_root=run, chunks=chunks, in_memory=False)
    monkeypatch.undo()
    before = _snapshot(run)
    again = helpers.compute_states(
        ds=lazy, target_root=run, chunks=chunks, in_memory=False
    )
    assert _snapshot(run) == before
    assert "input_data" not in again["states"].attrs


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
