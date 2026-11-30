import json
import os
import warnings

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import zarr

from pangeo_fish import runstore, storage


def _healpix(names, level=2, n_time=3, ellipsoid="WGS84", time=None):
    nside = 2**level
    cell_ids = np.arange(12 * nside**2, dtype="uint64")[::3]
    time = (
        pd.date_range("2024-01-01", periods=n_time, freq="1D") if time is None else time
    )
    rng = np.random.default_rng(0)
    data = {}
    for name in names:
        if name in ("initial", "final", "mask", "ocean_mask", "H0"):
            data[name] = ("cells", rng.random(cell_ids.size))
        else:
            data[name] = (("time", "cells"), rng.random((time.size, cell_ids.size)))
    ds = xr.Dataset(data, coords={"cell_ids": ("cells", cell_ids), "time": time})
    ds["cell_ids"].attrs.update(
        grid_name="healpix", level=level, indexing_scheme="nested", ellipsoid=ellipsoid
    )
    return ds


def _root_json(path):
    return json.loads((path / "zarr.json").read_text())


@pytest.mark.parametrize(
    ["target_root", "store", "group"],
    (
        ("s3://b/shad.zarr/A19845/o15__temp", "s3://b/shad.zarr", "A19845/o15__temp"),
        ("/data/shad.zarr/A1/e1/", "/data/shad.zarr", "A1/e1"),
        ("results/A19845", "results/A19845", None),
        ("results/run.zarr", "results/run.zarr", None),
    ),
)
def test_run_location(target_root, store, group):
    loc = runstore.run_location(target_root)
    assert (loc.store, loc.group) == (store, group)


def test_experiment_id():
    assert runstore.experiment_id("o15_hyb", "temp_depthtide") == "o15_hyb__temp_depthtide"
    assert (
        runstore.experiment_id("level11", "temp_bathy", "sigma_opt")
        == "level11__temp_bathy__sigma_opt"
    )
    for bad in ("a__b", "a/b", ""):
        with pytest.raises(ValueError):
            runstore.experiment_id(bad, "temp")


def test_files_root():
    assert runstore.files_root("s3://b/p.zarr/T/e") == "s3://b/p-files/T/e"
    assert runstore.files_root("results/T") == "results/T"


def test_steps_into_one_group(tmp_path):
    run = runstore.run_path(tmp_path / "proj.zarr", "TAG1", "lvl2__temp")
    diff = _healpix(["diff", "XE", "H0", "ocean_mask"])
    runstore.write_step(diff, run, "diff")
    runstore.write_step(_healpix(["pdf", "initial", "final", "mask"]), run, "emission")
    runstore.write_step(_healpix(["acoustic"]), run, "acoustic")
    combined = _healpix(["pdf", "initial", "final", "mask"])
    runstore.write_step(combined, run, "combined")
    runstore.write_step(_healpix(["states"]), run, "states")

    ds = runstore.open_run(run)
    assert set(ds.data_vars) == {
        "diff",
        "XE",
        "H0",
        "ocean_mask",
        "pdf_temperature",
        "pdf_acoustic",
        "pdf_combined",
        "initial",
        "final",
        "mask",
        "states",
    }
    # working names come back, with the grid
    back = runstore.open_step(run, "combined")
    assert set(back.data_vars) == {"pdf", "initial", "final", "mask"}
    np.testing.assert_allclose(back["pdf"].values, combined["pdf"].values)
    assert back["cell_ids"].attrs["level"] == 2
    assert back["cell_ids"].attrs["ellipsoid"] == "WGS84"
    assert runstore.open_step(run, "bathy") is None

    # Zarr v3, DGGS and CF metadata, own consolidated metadata, one map per chunk
    group = tmp_path / "proj.zarr" / "TAG1" / "lvl2__temp"
    meta = _root_json(group)
    assert meta["zarr_format"] == 3
    attrs = meta["attributes"]
    assert attrs["dggs"]["refinement_level"] == 2
    assert attrs["dggs"]["coordinate"] == "cell_ids"
    assert attrs["dggs"]["ellipsoid"]["name"] == "WGS84"
    assert attrs["zarr_conventions"][0]["name"] == "dggs"
    consolidated = meta["consolidated_metadata"]["metadata"]
    assert {"pdf_combined", "states", "time", "cell_ids"} <= set(consolidated)
    assert consolidated["states"]["chunk_grid"]["configuration"]["chunk_shape"][0] == 1
    assert consolidated["pdf_temperature"]["attributes"]["units"] == "1"


def test_rerun_replaces_and_mismatch_refused(tmp_path):
    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    runstore.write_step(_healpix(["states"]), run, "states")
    new = _healpix(["states"])
    new["states"] = new["states"] * 0 + 0.5
    runstore.write_step(new, run, "states")
    assert float(runstore.open_step(run, "states")["states"].mean()) == 0.5

    other_time = pd.date_range("2025-01-01", periods=3, freq="1D")
    with pytest.raises(ValueError, match="differ from the run"):
        runstore.write_step(_healpix(["pdf_bathy"], time=other_time), run, "bathy")


def test_time_chunk_parameter(tmp_path):
    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    runstore.write_step(_healpix(["states"], n_time=10), run, "states", time_chunk=4)
    meta = zarr.open_array(str(tmp_path / "p.zarr" / "T" / "e" / "states")).metadata
    assert meta.chunk_grid.chunk_shape == (4, 64)


def test_model_grid_source(tmp_path):
    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    runstore.write_step(_healpix(["states"]), run, "states")
    time = pd.date_range("2024-01-01", periods=5, freq="12h")  # another period
    model = xr.Dataset(
        {"diff": (("time", "lat", "lon"), np.ones((5, 2, 3)))},
        coords={"time": time, "lat": [1.0, 2.0], "lon": [3.0, 4.0, 5.0]},
    )
    runstore.write_source(model, run, "model_grid")
    tree = runstore.open_project(tmp_path / "p.zarr")
    assert dict(tree["T/e/model_grid"].to_dataset(inherit=False).sizes) == {
        "model_grid_time": 5,
        "model_grid_lat": 2,
        "model_grid_lon": 3,
    }
    back = runstore.open_source(run, "model_grid")
    assert dict(back.sizes) == {"time": 5, "lat": 2, "lon": 3}
    # the run's consolidated metadata lists the child
    meta = _root_json(tmp_path / "p.zarr" / "T" / "e")["consolidated_metadata"]
    assert "model_grid/diff" in meta["metadata"]


def test_tide_source_on_other_cells(tmp_path):
    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    runstore.write_step(_healpix(["states"]), run, "states")
    tide = _healpix(["pdf", "tide_found"], level=3, n_time=4)  # other cells and days
    runstore.write_source(tide, run, "sources/tide")
    tree = runstore.open_project(tmp_path / "p.zarr")
    child = tree["T/e/sources/tide"].to_dataset(inherit=False)
    assert child.sizes["tide_time"] == 4 and child.sizes["tide_cells"] == 256
    back = runstore.open_source(run, "sources/tide")
    assert back.sizes == {"time": 4, "cells": 256}
    assert back["cell_ids"].attrs["level"] == 3
    np.testing.assert_allclose(back["pdf"].values, tide["pdf"].values)


def test_parameters_and_legacy(tmp_path):
    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    runstore.write_step(_healpix(["states"]), run, "states")
    runstore.write_parameters(run, {"sigma": [0.1, np.float64(0.2)], "n": np.int64(3)})
    assert runstore.read_parameters(run) == {"sigma": [0.1, 0.2], "n": 3}

    legacy = tmp_path / "old_run"
    legacy.mkdir()
    (legacy / "parameters.json").write_text(json.dumps({"sigma": 0.3}))
    _healpix(["pdf", "initial", "mask"]).to_zarr(
        legacy / "combined.zarr", zarr_format=2
    )
    assert runstore.read_parameters(str(legacy)) == {"sigma": 0.3}
    old = runstore.open_step(str(legacy), "combined")
    assert set(old.data_vars) == {"pdf", "initial", "mask"}
    with pytest.raises(FileNotFoundError):
        runstore.read_parameters(str(tmp_path / "none"))


def test_tracks_round_trip(tmp_path):
    mpd = pytest.importorskip("movingpandas")
    import geopandas as gpd

    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    ds = _healpix(["states"])
    runstore.write_step(ds, run, "states")
    times = ds.time.to_index()
    gdf = gpd.GeoDataFrame(
        {"time": times[:2]},
        geometry=gpd.points_from_xy([1.0, 2.0], [40.0, 41.0]),
        crs="EPSG:4326",
    ).set_index("time")
    traj = mpd.Trajectory(gdf, "mean")
    runstore.write_tracks(mpd.TrajectoryCollection([traj]), run)

    tree = runstore.open_project(tmp_path / "p.zarr")
    track = tree["T/e/tracks/mean"].ds
    assert track.sizes["time"] == 3  # on the run's time, NaN where no position
    assert track["longitude"].attrs["units"] == "degrees_east"
    back = runstore.read_tracks(["mean"], run)
    df = back.trajectories[0].df
    assert len(df) == 2


@pytest.mark.parametrize("run_first", [True, False])
def test_track_on_other_times_keeps_the_tree_open(tmp_path, run_first):
    mpd = pytest.importorskip("movingpandas")
    import geopandas as gpd

    project = tmp_path / "p.zarr"
    run = runstore.run_path(project, "T", "e")
    ds = _healpix(["states"])  # daily
    hourly = pd.date_range("2024-01-01", periods=5, freq="h")  # not times of the run
    gdf = gpd.GeoDataFrame(
        {"time": hourly},
        geometry=gpd.points_from_xy(np.arange(5.0), np.full(5, 40.0)),
        crs="EPSG:4326",
    ).set_index("time")
    tracks = mpd.TrajectoryCollection([mpd.Trajectory(gdf, "mean")])
    if run_first:
        runstore.write_step(ds, run, "states")
        runstore.write_tracks(tracks, run)
    else:  # tracks before the run has a time: the run's time comes later
        runstore.write_tracks(tracks, run)
        runstore.write_step(ds, run, "states")
    tree = runstore.open_project(project)
    track = tree["T/e/tracks/mean"].to_dataset(inherit=False)
    assert track.sizes == {runstore.TRACK_TIME: 5}
    assert tree["T/e"].ds.sizes["time"] == 3
    df = runstore.read_tracks(["mean"], run).trajectories[0].df
    assert len(df) == 5


def test_project_tree_and_index(tmp_path):
    project = tmp_path / "p.zarr"
    for tag, n in (("A", 3), ("B", 5)):  # different time axes: sibling groups
        runstore.write_step(
            _healpix(["states"], n_time=n), runstore.run_path(project, tag, "e"), "states"
        )
    tree = runstore.open_project(project)
    assert tree["A/e"].ds.sizes["time"] == 3
    assert tree["B/e"].ds.sizes["time"] == 5
    runstore.index_project(project)
    root = _root_json(project)["consolidated_metadata"]["metadata"]
    assert "A/e/states" in root and "B/e/states" in root
    alone = xr.open_datatree(project / "A" / "e", engine="zarr", consolidated=True)
    assert "states" in alone.ds


def test_zuniq_mixed_levels(tmp_path):
    import healpix_geo.nested as hn

    levels = np.array([10, 10, 12, 12, 12])
    ids = np.array([0, 1, 32, 33, 34], dtype="uint64")
    zuniq = np.concatenate(
        [hn.to_zuniq(ids[levels == lv], int(lv)) for lv in np.unique(levels)]
    )
    order = np.argsort(zuniq)
    ds = xr.Dataset(
        {"states": (("time", "cells"), np.ones((2, 5)) / 5)},
        coords={
            "zuniq": ("cells", zuniq[order], {"ellipsoid": "sphere"}),
            "time": pd.date_range("2024-01-01", periods=2, freq="1h"),
        },
    )
    run = runstore.run_path(tmp_path / "p.zarr", "T", "o15__temp")
    runstore.write_step(ds, run, "states")
    dggs = _root_json(tmp_path / "p.zarr" / "T" / "o15__temp")["attributes"]["dggs"]
    assert dggs["refinement_level"] is None
    assert dggs["indexing_scheme"] == "zuniq"
    assert dggs["coordinate"] == "zuniq"
    assert dggs["ellipsoid"]["name"] == "sphere"


def test_write_healpix_zarr_refuses_bad_grid(tmp_path):
    ds = _healpix(["states"])
    ds["cell_ids"].attrs["level"] = 40
    with pytest.raises(ValueError):
        storage.write_healpix_zarr(ds, tmp_path / "x.zarr")


def test_first_step_keeps_children_and_attrs(tmp_path):
    # the demo order: model_grid source and resampling_info before the first step
    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    model = xr.Dataset(
        {"diff": (("time", "lat"), np.ones((2, 2)))},
        coords={"time": pd.date_range("2024-01-01", periods=2), "lat": [1.0, 2.0]},
    )
    runstore.write_source(model, run, "model_grid")
    runstore.write_resampling_info(run, {"refinement_level": 2})
    runstore.write_step(_healpix(["diff", "XE", "H0", "ocean_mask"]), run, "diff")
    assert runstore.open_source(run, "model_grid") is not None
    assert runstore.read_resampling_info(run) == {"refinement_level": 2}
    # a reset keeps them as well, and accepts other times
    other = pd.date_range("2025-01-01", periods=4, freq="1D")
    runstore.write_step(_healpix(["diff"], time=other), run, "diff", reset=True)
    assert runstore.open_source(run, "model_grid") is not None
    assert runstore.read_resampling_info(run) == {"refinement_level": 2}
    assert runstore.open_run(run).sizes["time"] == 4
    assert "XE" not in runstore.open_run(run)


def test_open_step_needs_its_primary_variable(tmp_path):
    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    runstore.write_step(_healpix(["pdf", "initial", "final", "mask"]), run, "emission")
    # combined shares initial/final/mask with emission but was not written
    assert runstore.open_step(run, "combined") is None
    assert "pdf" in runstore.open_step(run, "emission")


def test_rewritten_variable_takes_the_new_dtype_and_chunks(tmp_path):
    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    emission = _healpix(["pdf", "initial", "final"], n_time=4)
    emission["mask"] = ("cells", np.ones(emission.sizes["cells"], dtype=bool))
    runstore.write_step(emission, run, "emission")
    combined = _healpix(["pdf", "initial", "final", "mask"], n_time=4)
    combined["mask"] = combined["mask"] * 0 + 0.5
    runstore.write_step(combined, run, "combined", time_chunk=2)
    back = runstore.open_step(run, "combined")
    assert back["mask"].dtype == float and float(back["mask"].mean()) == 0.5
    assert back["pdf"].encoding["chunks"] == (2, 64)
    assert "pdf" in runstore.open_step(run, "emission")  # pdf_temperature kept


def test_variants_are_siblings_in_the_tree(tmp_path):
    project = tmp_path / "p.zarr"
    run = runstore.run_path(project, "T", "o15__temp")
    runstore.write_step(_healpix(["states"]), run, "states")
    fit = runstore.variant_path(run, "two_sigma")
    assert fit.endswith("/T/o15__temp__two_sigma")
    runstore.write_step(_healpix(["states"]), fit, "states")
    hand = runstore.variant_path(fit, "/hand_sigma0.1")
    runstore.write_step(_healpix(["states"]), hand, "states")
    tree = runstore.open_project(project)
    assert set(tree["T"].children) == {
        "o15__temp",
        "o15__temp__two_sigma",
        "o15__temp__two_sigma__hand_sigma0.1",
    }
    with pytest.raises(ValueError):
        runstore.variant_path(run, "a/b")


def test_child_groups_have_consolidated_metadata(tmp_path):
    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    runstore.write_step(_healpix(["states"]), run, "states")
    tide = _healpix(["pdf"], level=3, n_time=4)
    runstore.write_source(tide, run, "sources/tide", step=2)
    child = tmp_path / "p.zarr" / "T" / "e" / "sources" / "tide"
    assert "consolidated_metadata" in _root_json(child)
    # write_time_blocks follows the default time chunk (1), not 10
    meta = zarr.open_array(str(child / "pdf")).metadata
    assert meta.chunk_grid.chunk_shape[0] == 1


def test_lazy_combined_from_the_same_run_keeps_its_data(tmp_path):
    # the procedure of docs/output-layout.md: open_terms -> normalize_pdf -> write_step
    from pangeo_fish.helpers import normalize_pdf

    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    n = _healpix([]).sizes["cells"]
    lonlat = {
        "latitude": ("cells", np.linspace(-60, 60, n), {"units": "degrees_north"}),
        "longitude": ("cells", np.linspace(0, 350, n), {"units": "degrees_east"}),
    }
    emission = _healpix(["pdf", "initial", "final"], n_time=4).assign_coords(lonlat)
    emission["mask"] = ("cells", np.ones(n, dtype=bool))
    runstore.write_step(emission, run, "emission")
    bathy = _healpix(["pdf_bathy"], n_time=4).assign_coords(lonlat)
    runstore.write_step(bathy, run, "bathy")
    terms = runstore.open_terms(run, chunks={})
    with pytest.warns(UserWarning, match="normalize the pdf without"):
        combined = normalize_pdf(
            ds=terms, chunks={"time": 1, "cells": -1}, dims=["cells"]
        )[0]
    assert not isinstance(combined["mask"].data, np.ndarray)  # lazy, from the store
    runstore.write_step(combined, run, "combined")
    back = runstore.open_step(run, "combined").load()
    np.testing.assert_array_equal(back["initial"].values, emission["initial"].values)
    np.testing.assert_array_equal(back["final"].values, emission["final"].values)
    assert back["mask"].values.all()
    assert not back["pdf"].isnull().all()
    np.testing.assert_allclose(back["pdf"].sum("cells"), 1.0)
    # the terms combined, by their names in the store
    assert sorted(runstore.read_run_attrs(run)["sources"]) == ["pdf_bathy", "pdf_temperature"]
    # the emission step still opens with its own variables
    np.testing.assert_array_equal(
        runstore.open_step(run, "emission")["pdf"].values, emission["pdf"].values
    )


def test_large_variable_written_back_to_itself(tmp_path):
    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    combined = _healpix(["pdf", "initial", "final", "mask"], n_time=4)
    runstore.write_step(combined, run, "combined")
    lazy = runstore.open_step(run, "combined", chunks={})
    runstore.write_step(lazy.assign(pdf=lazy["pdf"] * 2), run, "combined")
    back = runstore.open_step(run, "combined").load()
    np.testing.assert_allclose(back["pdf"].values, combined["pdf"].values * 2)
    np.testing.assert_allclose(back["mask"].values, combined["mask"].values)


def test_reset_with_lazy_variables_of_the_same_run(tmp_path):
    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    diff = _healpix(["diff", "XE", "H0", "ocean_mask"], n_time=4)
    runstore.write_step(diff, run, "diff")
    lazy = runstore.open_step(run, "diff", chunks={})
    runstore.write_step(lazy.assign(diff=lazy["diff"] + 1), run, "diff", reset=True)
    back = runstore.open_step(run, "diff").load()
    np.testing.assert_allclose(back["diff"].values, diff["diff"].values + 1)
    np.testing.assert_allclose(back["ocean_mask"].values, diff["ocean_mask"].values)
    np.testing.assert_allclose(back["H0"].values, diff["H0"].values)


def test_lazy_reads_of_other_groups_are_not_loaded(tmp_path, monkeypatch):
    # the regridded diff is computed from model_grid/diff: a reset of the run
    # must not load it into memory (only arrays of the run itself matter)
    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    runstore.write_step(_healpix(["diff"], n_time=4), run, "diff")
    runstore.write_source(_healpix(["diff"], n_time=4), run, "model_grid")
    source = runstore.open_source(run, "model_grid", chunks={"time": 1})
    loaded = []
    original = xr.DataArray.load

    def spy(self, *args, **kwargs):
        loaded.append(self.name)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(xr.DataArray, "load", spy)
    runstore.write_step(source[["diff"]] + 1, run, "diff", reset=True)
    assert "diff" not in loaded
    np.testing.assert_allclose(
        runstore.open_step(run, "diff")["diff"].values,
        _healpix(["diff"], n_time=4)["diff"].values + 1,
    )


def test_source_written_back_to_itself(tmp_path):
    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    tide = _healpix(["pdf", "tide_found"], level=3, n_time=4)
    runstore.write_source(tide, run, "sources/tide")
    lazy = runstore.open_source(run, "sources/tide", chunks={"time": 1})
    runstore.write_source(lazy.assign(pdf=lazy["pdf"] * 2), run, "sources/tide")
    back = runstore.open_source(run, "sources/tide").load()
    np.testing.assert_allclose(back["pdf"].values, tide["pdf"].values * 2)
    np.testing.assert_allclose(back["tide_found"].values, tide["tide_found"].values)


def test_reset_removes_the_tracks_of_the_previous_computation(tmp_path):
    mpd = pytest.importorskip("movingpandas")
    import geopandas as gpd

    project = tmp_path / "p.zarr"
    run = runstore.run_path(project, "T", "e")
    ds = _healpix(["diff"])
    runstore.write_step(ds, run, "diff")
    gdf = gpd.GeoDataFrame(
        {"time": ds.time.to_index()},
        geometry=gpd.points_from_xy([1.0, 2.0, 3.0], [40.0, 41.0, 42.0]),
        crs="EPSG:4326",
    ).set_index("time")
    runstore.write_tracks(mpd.TrajectoryCollection([mpd.Trajectory(gdf, "mean")]), run)
    other = pd.date_range("2025-01-01", periods=5, freq="1D")
    runstore.write_step(_healpix(["diff"], time=other), run, "diff", reset=True)
    tree = runstore.open_project(project)  # no stale track on the old time
    assert "tracks" not in tree["T/e"].children
    assert tree["T/e"].ds.sizes["time"] == 5


def _legacy_folder(path):
    """A run folder of an earlier version: JSON, HTML and a Zarr 2 store."""
    path.mkdir(parents=True, exist_ok=True)
    (path / "parameters.json").write_text(json.dumps({"sigma": [0.1]}))
    (path / "trajectories.html").write_text("<html/>")
    combined = _healpix(["pdf", "initial", "final", "mask"])
    combined.to_zarr(path / "combined.zarr", zarr_format=2, mode="w")
    return combined


def test_plain_folder_keeps_its_files(tmp_path):
    # review C-1 (r1): a plain folder with the outputs of an earlier version
    run = tmp_path / "legacy_run"
    combined = _legacy_folder(run)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no "not recognized" warning either
        runstore.write_step(_healpix(["states"]), str(run), "states")
    assert {"parameters.json", "trajectories.html", "combined.zarr"} <= set(
        os.listdir(run)
    )
    assert not (run / "combined.zarr" / "zarr.json").exists()  # left as it was
    assert runstore.read_parameters(str(run)) == {"sigma": [0.1]}
    np.testing.assert_allclose(
        runstore.open_step(str(run), "combined")["pdf"].values, combined["pdf"].values
    )
    assert "states" in runstore.open_step(str(run), "states")


def test_default_target_root_keeps_the_working_directory(tmp_path, monkeypatch):
    # review C-1 (r1c): target_root="." (the default of the helpers)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "analysis.ipynb").write_text("{}")
    (tmp_path / "notebooks").mkdir()
    (tmp_path / "notebooks" / "x.py").write_text("")
    runstore.write_step(_healpix(["pdf"]), ".", "emission")
    assert (tmp_path / "analysis.ipynb").read_text() == "{}"
    assert (tmp_path / "notebooks" / "x.py").exists()
    assert "pdf" in runstore.open_step(".", "emission")


@pytest.mark.parametrize("opener", ["open_dataset", "open_datatree"])
def test_non_dask_lazy_data_written_back(tmp_path, opener):
    # review B-2 (r4): lazy arrays that are not dask (chunks=None)
    project = tmp_path / "p.zarr"
    run = runstore.run_path(project, "T", "e")
    ref = _healpix(["pdf", "mask"])
    runstore.write_step(ref, run, "combined")
    if opener == "open_dataset":
        ds = xr.open_dataset(run, engine="zarr")
    else:
        ds = xr.open_datatree(project, engine="zarr", consolidated=False)
        ds = ds["T/e"].to_dataset()
    ds = ds[["pdf_combined", "mask"]].rename(pdf_combined="pdf")
    ds["pdf"].attrs["note"] = "edited"
    runstore.write_step(ds, run, "combined")
    back = runstore.open_step(run, "combined")
    np.testing.assert_allclose(back["pdf"].values, ref["pdf"].values)
    assert back["pdf"].attrs["note"] == "edited"


def _failing(ds, name):
    import dask.array as da

    def boom(block):
        raise RuntimeError("worker died")

    bad = ds.copy()
    bad[name] = (
        ds[name].dims,
        da.ones(ds[name].shape, chunks=(1, ds.sizes["cells"])).map_blocks(
            boom, dtype=float
        ),
    )
    return bad


def test_failure_midway_keeps_the_old_data(tmp_path):
    # review B-3 (r3b): the old states stay if the new ones cannot be computed
    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    old = _healpix(["states"])
    runstore.write_step(old, run, "states")
    with pytest.raises(RuntimeError, match="worker died"):
        runstore.write_step(_failing(old, "states"), run, "states")
    np.testing.assert_allclose(
        runstore.open_step(run, "states")["states"].values, old["states"].values
    )
    assert runstore.STAGING not in os.listdir(tmp_path / "p.zarr" / "T" / "e")
    # a failing reset leaves the run as it was, too
    with pytest.raises(RuntimeError, match="worker died"):
        runstore.write_step(_failing(old, "states"), run, "states", reset=True)
    np.testing.assert_allclose(
        runstore.open_step(run, "states")["states"].values, old["states"].values
    )


def test_failure_of_a_new_step_leaves_no_empty_array(tmp_path):
    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    runstore.write_step(_healpix(["diff"]), run, "diff")
    with pytest.raises(RuntimeError, match="worker died"):
        runstore.write_step(_failing(_healpix(["states"]), "states"), run, "states")
    assert runstore.open_step(run, "states") is None
    assert "states" not in runstore.open_run(run)


def test_failure_of_a_source_keeps_the_old_one(tmp_path):
    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    tide = _healpix(["pdf"], level=3, n_time=4)
    runstore.write_source(tide, run, "sources/tide")
    with pytest.raises(RuntimeError, match="worker died"):
        runstore.write_source(_failing(tide, "pdf"), run, "sources/tide")
    np.testing.assert_allclose(
        runstore.open_source(run, "sources/tide")["pdf"].values, tide["pdf"].values
    )


@pytest.mark.parametrize(
    "change", [{"ellipsoid": "WGS84"}, {"level": 3}, {"indexing_scheme": "ring"}]
)
def test_steps_on_another_grid_are_refused(tmp_path, change):
    # review A-1 (r11): a run holds one grid and one ellipsoid
    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    runstore.write_step(_healpix(["diff"], ellipsoid="sphere"), run, "diff")
    other = _healpix(["acoustic"], ellipsoid="sphere")
    other["cell_ids"].attrs.update(change)
    with pytest.raises(ValueError, match="grid of the new variables"):
        runstore.write_step(other, run, "acoustic")
    assert "pdf_acoustic" not in runstore.open_run(run)


def test_only_the_own_evidence_flag_of_a_step_is_stored(tmp_path):
    # review A-3 (r5): a flag inferred when combining must not stay in the run
    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    flags = np.array([1, 0, 1])
    emission = _healpix(["pdf", "initial", "final", "mask"]).assign_coords(
        has_pdf=("time", flags)
    )
    runstore.write_step(emission, run, "emission")
    bathy = _healpix(["pdf_bathy"]).assign_coords(has_pdf_bathy=("time", [1, 0, 1]))
    runstore.write_step(bathy, run, "bathy")
    # the combined step carries flags of the terms (here an inferred one)
    combined = _healpix(["pdf", "initial", "final", "mask"]).assign_coords(
        has_pdf=("time", flags), has_pdf_bathy=("time", [0, 0, 0])
    )
    runstore.write_step(combined, run, "combined")
    np.testing.assert_array_equal(runstore.open_run(run)["has_pdf_bathy"], [1, 0, 1])
    # the bathymetry recomputed with its own flag replaces the stored one
    runstore.write_step(
        bathy.assign_coords(has_pdf_bathy=("time", [1, 1, 1])), run, "bathy"
    )
    np.testing.assert_array_equal(runstore.open_terms(run)["has_pdf_bathy"], [1, 1, 1])
    # ... and recomputed without a flag, the stale one goes
    runstore.write_step(bathy.drop_vars("has_pdf_bathy"), run, "bathy")
    terms = runstore.open_terms(run)
    assert "has_pdf_bathy" not in terms.variables
    np.testing.assert_array_equal(terms["has_pdf"], flags)


def test_tracks_have_no_evidence_flags(tmp_path):
    mpd = pytest.importorskip("movingpandas")
    import geopandas as gpd

    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    ds = _healpix(["states"])
    runstore.write_step(ds, run, "states")
    gdf = gpd.GeoDataFrame(
        {"time": ds.time.to_index(), "has_pdf": [1, 0, 1]},
        geometry=gpd.points_from_xy([1.0, 2.0, 3.0], [40.0, 41.0, 42.0]),
        crs="EPSG:4326",
    ).set_index("time")
    runstore.write_tracks(mpd.TrajectoryCollection([mpd.Trajectory(gdf, "mode")]), run)
    tree = runstore.open_project(tmp_path / "p.zarr")
    assert "has_pdf" not in tree["T/e/tracks/mode"].ds.variables


def test_open_terms_includes_the_terms_of_a_study(tmp_path):
    # review E-3: a custom term written to the run is part of the product
    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    runstore.write_step(_healpix(["pdf", "initial", "final", "mask"]), run, "emission")
    runstore.write_step(_healpix(["pdf_wave"]), run, "light")  # any step name
    runstore.write_step(_healpix(["pdf", "initial", "final", "mask"]), run, "combined")
    terms = runstore.open_terms(run)
    assert {"pdf", "pdf_wave"} <= set(terms.data_vars)
    assert "pdf_combined" not in terms.data_vars
    assert sorted(terms.attrs["sources"]) == ["pdf", "pdf_wave"]


def _fail_on_call(monkeypatch, nth):
    """Make the nth call of storage.write_healpix_zarr fail (a lost connection)."""
    original = storage.write_healpix_zarr
    calls = {"n": 0}

    def writer(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == nth:
            raise OSError("network error during copy")
        return original(*args, **kwargs)

    monkeypatch.setattr(storage, "write_healpix_zarr", writer)
    return lambda: monkeypatch.setattr(storage, "write_healpix_zarr", original)


def test_interrupted_copy_is_kept_and_recovered(tmp_path, monkeypatch):
    # re-review N1 (r12a): after a failed copy, the next write must not delete
    # the staged data; recover_run finishes the write
    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    old = _healpix(["states"])
    runstore.write_step(old, run, "states")
    runstore.write_step(_healpix(["pdf_bathy"]), run, "bathy")
    restore = _fail_on_call(monkeypatch, 2)  # 1: staging, 2: the copy
    with pytest.raises(runstore.RunWriteError, match="recover_run"):
        runstore.write_step(old.assign(states=old["states"] * 0 + 2.0), run, "states")
    restore()
    with pytest.raises(runstore.RunBusyError, match="recover_run"):
        runstore.write_step(_healpix(["pdf_bathy"]), run, "bathy")
    with pytest.warns(RuntimeWarning, match="interrupted"):
        runstore.open_run(run)
    assert runstore.open_project(tmp_path / "p.zarr") is not None  # still a tree
    done = runstore.recover_run(run)
    assert len(done["finished"]) == 1 and not done["discarded"]
    assert float(runstore.open_step(run, "states")["states"].mean()) == 2.0
    assert runstore.STAGING not in os.listdir(tmp_path / "p.zarr" / "T" / "e")
    runstore.write_step(_healpix(["pdf_bathy"]), run, "bathy")  # writable again


def test_interrupted_reset_on_other_times_is_recovered(tmp_path, monkeypatch):
    # re-review N1 (r12c): the staged data are on other times
    project = tmp_path / "p.zarr"
    run = runstore.run_path(project, "T", "e")
    runstore.write_step(_healpix(["diff"]), run, "diff")
    other = pd.date_range("2025-01-01", periods=6, freq="1D")
    restore = _fail_on_call(monkeypatch, 2)
    with pytest.raises(runstore.RunWriteError):
        runstore.write_step(_healpix(["diff"], time=other), run, "diff", reset=True)
    restore()
    runstore.open_project(project)  # the staging dims do not break the tree
    runstore.recover_run(run)
    assert runstore.open_run(run).sizes["time"] == 6


def test_killed_write_is_discarded_by_recover(tmp_path):
    # a staging group without its completion mark: the old data were not touched
    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    old = _healpix(["states"])
    runstore.write_step(old, run, "states")
    loc = runstore.run_location(run)
    entry = runstore._begin_write(loc, loc.group, None, {"kind": "step", "target": loc.group})
    assert entry.startswith("T/e/_staging/")
    with pytest.raises(runstore.RunBusyError):
        runstore.write_step(old, run, "states")
    done = runstore.recover_run(run)
    assert done["discarded"] == [entry] and not done["finished"]
    np.testing.assert_allclose(
        runstore.open_step(run, "states")["states"].values, old["states"].values
    )


def test_concurrent_write_to_the_same_run_is_refused(tmp_path, monkeypatch):
    # re-review N2 (r12b): job B writes while job A is between staging and swap
    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    runstore.write_step(_healpix(["states"]), run, "states")
    runstore.write_step(_healpix(["pdf_bathy"]), run, "bathy")
    original = runstore._finish_write
    seen = {}

    def finish(*args, **kwargs):
        with pytest.raises(runstore.RunBusyError) as error:  # job B
            runstore.write_step(_healpix(["pdf_bathy"]) * 0 + 5.0, run, "bathy")
        seen["b"] = error.value
        return original(*args, **kwargs)

    monkeypatch.setattr(runstore, "_finish_write", finish)
    new = _healpix(["states"])
    runstore.write_step(new.assign(states=new["states"] * 0 + 2.0), run, "states")
    assert "b" in seen
    assert float(runstore.open_step(run, "states")["states"].mean()) == 2.0
    assert float(runstore.open_step(run, "bathy")["pdf_bathy"].mean()) != 5.0
    # write_source takes the same lock
    entry = runstore._begin_write(
        runstore.run_location(run), "T/e", None, {"kind": "step", "target": "T/e"}
    )
    with pytest.raises(runstore.RunBusyError):
        runstore.write_source(_healpix(["pdf"], level=3), run, "sources/tide")
    runstore._end_write(runstore.run_location(run), "T/e", entry, None)


@pytest.mark.parametrize(
    "entry", ["states_dir", "time_file", "empty_cell_ids_dir"], ids=str
)
def test_entries_of_the_user_named_like_arrays_are_refused(tmp_path, entry):
    # re-review N4 (r14): a plain folder with a file or folder named like an array
    run = tmp_path / "folder"
    run.mkdir()
    if entry == "states_dir":
        (run / "states").mkdir()
        (run / "states" / "notes.txt").write_text("keep me")
    elif entry == "time_file":
        (run / "time").write_text("keep me")
    else:
        (run / "cell_ids").mkdir()
    before = sorted(os.listdir(run))
    with pytest.raises(ValueError, match="not arrays of the run"):
        runstore.write_step(_healpix(["states"]), str(run), "states")
    assert sorted(os.listdir(run)) == before  # nothing written, nothing deleted
    if entry == "states_dir":
        assert (run / "states" / "notes.txt").read_text() == "keep me"


def test_own_flag_alone_replaces_the_stored_one(tmp_path):
    # re-review N7: only the step's flag is replaced, nothing else
    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    bathy = _healpix(["pdf_bathy"])
    runstore.write_step(bathy.assign_coords(has_pdf_bathy=("time", [1, 0, 1])), run, "bathy")
    runstore.write_step(_healpix(["states"]), run, "states")
    # a step dataset with the flag only (its term unchanged is not in it)
    flag_only = _healpix([]).assign_coords(has_pdf_bathy=("time", [1, 1, 1]))
    runstore.write_step(flag_only, run, "bathy")
    np.testing.assert_array_equal(runstore.open_run(run)["has_pdf_bathy"], [1, 1, 1])
