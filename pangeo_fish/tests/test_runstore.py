import json
import os
import warnings

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import zarr
from pint_xarray import unit_registry as ureg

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
    assert (
        runstore.experiment_id("o15_hyb", "temp_depthtide") == "o15_hyb__temp_depthtide"
    )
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


def test_rerun_is_refused_and_mismatch_refused(tmp_path):
    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    old = _healpix(["states"])
    runstore.write_step(old, run, "states")
    with pytest.raises(runstore.RunExistsError, match=r"\['states'\].*delete_run"):
        runstore.write_step(old.assign(states=old["states"] * 0 + 0.5), run, "states")
    np.testing.assert_allclose(
        runstore.open_step(run, "states")["states"].values, old["states"].values
    )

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
            _healpix(["states"], n_time=n),
            runstore.run_path(project, tag, "e"),
            "states",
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
    assert runstore.RUN_ATTR in runstore.read_run_attrs(run)


def test_open_step_needs_its_primary_variable(tmp_path):
    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    runstore.write_step(_healpix(["pdf", "initial", "final", "mask"]), run, "emission")
    # combined shares initial/final/mask with emission but was not written
    assert runstore.open_step(run, "combined") is None
    assert "pdf" in runstore.open_step(run, "emission")


def test_shared_variables_with_the_same_values_are_not_rewritten(tmp_path):
    # emission and combined both have initial, final and mask
    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    emission = _healpix(["pdf", "initial", "final"], n_time=4)
    emission["mask"] = ("cells", np.ones(emission.sizes["cells"], dtype=bool))
    runstore.write_step(emission, run, "emission")
    mask_file = tmp_path / "p.zarr" / "T" / "e" / "mask" / "zarr.json"
    before = mask_file.read_text()
    combined = emission.assign(pdf=emission["pdf"] * 2)
    runstore.write_step(combined, run, "combined", time_chunk=2)
    assert mask_file.read_text() == before  # not written again
    back = runstore.open_step(run, "combined")
    assert back["pdf"].encoding["chunks"] == (2, 64)
    np.testing.assert_allclose(back["pdf"].values, emission["pdf"].values * 2)
    assert back["mask"].dtype == bool


def test_shared_variables_with_other_values_are_refused(tmp_path):
    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    emission = _healpix(["pdf", "initial", "final", "mask"], n_time=4)
    runstore.write_step(emission, run, "emission")
    combined = emission.assign(mask=emission["mask"] * 0 + 0.5)
    with pytest.raises(runstore.RunExistsError, match=r"\['mask'\]"):
        runstore.write_step(combined, run, "combined")
    assert "pdf_combined" not in runstore.open_run(run)  # nothing written
    np.testing.assert_allclose(
        runstore.open_run(run)["mask"].values, emission["mask"].values
    )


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
    assert sorted(runstore.read_run_attrs(run)["sources"]) == [
        "pdf_bathy",
        "pdf_temperature",
    ]
    # the emission step still opens with its own variables
    np.testing.assert_array_equal(
        runstore.open_step(run, "emission")["pdf"].values, emission["pdf"].values
    )


def test_lazy_variable_written_back_to_itself_is_refused(tmp_path):
    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    combined = _healpix(["pdf", "initial", "final", "mask"], n_time=4)
    runstore.write_step(combined, run, "combined")
    lazy = runstore.open_step(run, "combined", chunks={})
    with pytest.raises(runstore.RunExistsError, match="pdf_combined"):
        runstore.write_step(lazy.assign(pdf=lazy["pdf"] * 2), run, "combined")
    np.testing.assert_allclose(
        runstore.open_step(run, "combined")["pdf"].values, combined["pdf"].values
    )
    # the recomputation goes to a new run, read lazily from the old one
    fit = runstore.variant_path(run, "doubled")
    runstore.write_step(lazy.assign(pdf=lazy["pdf"] * 2), fit, "combined")
    np.testing.assert_allclose(
        runstore.open_step(fit, "combined")["pdf"].values, combined["pdf"].values * 2
    )
    np.testing.assert_allclose(
        runstore.open_step(run, "combined")["pdf"].values, combined["pdf"].values
    )


def test_lazy_reads_of_other_groups_are_not_loaded(tmp_path, monkeypatch):
    # the regridded diff is computed from model_grid/diff: writing it must not
    # load the source into memory
    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    runstore.write_source(_healpix(["diff"], n_time=4), run, "model_grid")
    source = runstore.open_source(run, "model_grid", chunks={"time": 1})
    loaded = []
    original = xr.DataArray.load

    def spy(self, *args, **kwargs):
        loaded.append(self.name)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(xr.DataArray, "load", spy)
    runstore.write_step(source[["diff"]] + 1, run, "diff")
    assert "diff" not in loaded
    np.testing.assert_allclose(
        runstore.open_step(run, "diff")["diff"].values,
        _healpix(["diff"], n_time=4)["diff"].values + 1,
    )


def test_source_written_again_is_refused(tmp_path):
    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    tide = _healpix(["pdf", "tide_found"], level=3, n_time=4)
    runstore.write_source(tide, run, "sources/tide")
    lazy = runstore.open_source(run, "sources/tide", chunks={"time": 1})
    with pytest.raises(runstore.RunExistsError, match="sources/tide"):
        runstore.write_source(lazy.assign(pdf=lazy["pdf"] * 2), run, "sources/tide")
    back = runstore.open_source(run, "sources/tide").load()
    np.testing.assert_allclose(back["pdf"].values, tide["pdf"].values)


def test_delete_run_then_recompute_on_other_times(tmp_path):
    mpd = pytest.importorskip("movingpandas")
    import geopandas as gpd

    project = tmp_path / "p.zarr"
    run = runstore.run_path(project, "T", "e")
    ds = _healpix(["diff"])
    runstore.write_step(ds, run, "diff")
    runstore.write_parameters(run, {"sigma": [0.1]})
    gdf = gpd.GeoDataFrame(
        {"time": ds.time.to_index()},
        geometry=gpd.points_from_xy([1.0, 2.0, 3.0], [40.0, 41.0, 42.0]),
        crs="EPSG:4326",
    ).set_index("time")
    runstore.write_tracks(mpd.TrajectoryCollection([mpd.Trajectory(gdf, "mean")]), run)
    sibling = runstore.variant_path(run, "two_sigma")
    runstore.write_step(_healpix(["states"]), sibling, "states")
    runstore.index_project(project)

    runstore.delete_run(run)
    assert sorted(os.listdir(project / "T")) == ["e__two_sigma", "zarr.json"]
    for consolidated in (False, True):  # the index of the project is updated
        tree = runstore.open_project(project, consolidated=consolidated)
        assert set(tree["T"].children) == {"e__two_sigma"}
    other = pd.date_range("2025-01-01", periods=5, freq="1D")
    runstore.write_step(_healpix(["diff"], time=other), run, "diff")
    tree = runstore.open_project(project)
    assert "tracks" not in tree["T/e"].children
    assert tree["T/e"].ds.sizes["time"] == 5
    with pytest.raises(FileNotFoundError):
        runstore.read_parameters(run)
    assert "states" in runstore.open_run(sibling)  # the sibling is untouched


def test_delete_run_refuses_anything_else(tmp_path):
    project = tmp_path / "p.zarr"
    run = runstore.run_path(project, "T", "e")
    runstore.write_step(_healpix(["states"]), run, "states")
    folder = tmp_path / "folder"
    runstore.write_step(_healpix(["states"]), str(folder), "states")
    zarr.open_group(str(project), path="T/other", mode="a", zarr_format=3)
    nested = f"{run}/inner"  # a run inside a run (target_root of a child path)
    runstore.write_step(_healpix(["states"]), nested, "states")
    for target, error in (
        (str(folder), "not a run of a project store"),  # plain folder
        (str(project), "not a run of a project store"),  # the project root
        (f"{project}/T", "not a run written"),  # a tag group
        (f"{project}/T/other", "not a run written"),  # a group of someone else
        (run, "holds other runs"),
    ):
        with pytest.raises(ValueError, match=error):
            runstore.delete_run(target)
    with pytest.raises(FileNotFoundError):
        runstore.delete_run(f"{project}/T/missing")
    assert "states" in runstore.open_run(run)
    assert "states" in runstore.open_run(str(folder))
    runstore.delete_run(nested)
    runstore.delete_run(run)  # nothing inside any more


def test_prepare_run(tmp_path):
    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    assert runstore.prepare_run(run, overwrite=True) == run  # no run yet: nothing to do
    runstore.write_step(_healpix(["states"]), run, "states")
    runstore.prepare_run(run)  # default: nothing deleted (a notebook resumed)
    assert "states" in runstore.open_run(run)
    runstore.prepare_run(run, overwrite=True)
    assert runstore.open_step(run, "states") is None
    runstore.write_step(_healpix(["states"]), run, "states")  # from the top again
    with pytest.raises(ValueError, match="is a plain folder"):
        runstore.prepare_run(str(tmp_path / "folder"), overwrite=True)


def test_run_attributes_are_added_not_replaced(tmp_path):
    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    runstore.write_parameters(run, {"sigma": [0.1, np.float64(0.2)]})
    runstore.write_parameters(run, {"sigma": [0.1, 0.2]})  # the same value again
    with pytest.raises(runstore.RunExistsError, match="parameters"):
        runstore.write_parameters(run, {"sigma": [0.3]})
    assert runstore.read_parameters(run) == {"sigma": [0.1, 0.2]}
    # the attributes of a step do not replace those of the run
    runstore.write_step(
        _healpix(["states"]).assign_attrs(parameters="from the step"), run, "states"
    )
    assert runstore.read_parameters(run) == {"sigma": [0.1, 0.2]}


def test_tracks_are_added_not_replaced(tmp_path):
    mpd = pytest.importorskip("movingpandas")
    import geopandas as gpd

    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    ds = _healpix(["states"])
    runstore.write_step(ds, run, "states")

    def track(name, lon):
        gdf = gpd.GeoDataFrame(
            {"time": ds.time.to_index()},
            geometry=gpd.points_from_xy([lon] * 3, [40.0, 41.0, 42.0]),
            crs="EPSG:4326",
        ).set_index("time")
        return mpd.Trajectory(gdf, name)

    runstore.write_tracks(mpd.TrajectoryCollection([track("mean", 1.0)]), run)
    with pytest.raises(runstore.RunExistsError, match="'mean'"):
        runstore.write_tracks(
            mpd.TrajectoryCollection([track("mode", 5.0), track("mean", 5.0)]), run
        )
    tree = runstore.open_project(tmp_path / "p.zarr")
    assert set(tree["T/e/tracks"].children) == {"mean"}  # mode not written either
    df = runstore.read_tracks(["mean"], run).trajectories[0].df
    assert (df.geometry.x == 1.0).all()


def _reuse_run(tmp_path):
    mpd = pytest.importorskip("movingpandas")
    import geopandas as gpd

    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    ds = _healpix(["states"])
    runstore.write_step(ds, run, "states")

    def track(name, lon=1.0, source=None):
        gdf = gpd.GeoDataFrame(
            {"time": ds.time.to_index()},
            geometry=gpd.points_from_xy([lon] * 3, [40.0, 41.0, 42.0]),
            crs="EPSG:4326",
        ).set_index("time")
        gdf.attrs["track_mode"] = name
        gdf.attrs["track_input"] = source or "states"
        return mpd.Trajectory(gdf, name)

    def collection(*tracks):
        return mpd.TrajectoryCollection(list(tracks))

    return run, track, collection


def _stored_tracks(tmp_path):
    tree = runstore.open_project(tmp_path / "p.zarr")
    return set(tree["T/e/tracks"].children)


def test_write_tracks_twice_is_a_noop(tmp_path):
    run, track, collection = _reuse_run(tmp_path)
    runstore.write_tracks(collection(track("mean"), track("mode", 2.0)), run)
    before = runstore.read_tracks(["mean", "mode"], run)
    runstore.write_tracks(collection(track("mean"), track("mode", 2.0)), run)
    after = runstore.read_tracks(["mean", "mode"], run)
    assert _stored_tracks(tmp_path) == {"mean", "mode"}
    for a, b in zip(before.trajectories, after.trajectories):
        assert a.df.geometry.equals(b.df.geometry)


def test_write_tracks_twice_on_other_times_is_a_noop(tmp_path):
    mpd = pytest.importorskip("movingpandas")
    import geopandas as gpd

    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    runstore.write_step(_healpix(["states"]), run, "states")
    hourly = pd.date_range("2024-01-01", periods=5, freq="h")  # not times of the run
    gdf = gpd.GeoDataFrame(
        {"time": hourly},
        geometry=gpd.points_from_xy(np.arange(5.0), np.full(5, 40.0)),
        crs="EPSG:4326",
    ).set_index("time")
    tracks = mpd.TrajectoryCollection([mpd.Trajectory(gdf, "mean")])
    runstore.write_tracks(tracks, run)
    runstore.write_tracks(tracks, run)
    assert _stored_tracks(tmp_path) == {"mean"}


def test_write_tracks_with_other_values_is_refused_before_any_write(tmp_path):
    run, track, collection = _reuse_run(tmp_path)
    runstore.write_tracks(collection(track("mean")), run)
    with pytest.raises(runstore.RunExistsError, match="other values or attributes"):
        runstore.write_tracks(collection(track("mode", 5.0), track("mean", 5.0)), run)
    assert _stored_tracks(tmp_path) == {"mean"}  # mode not written either
    df = runstore.read_tracks(["mean"], run).trajectories[0].df
    assert (df.geometry.x == 1.0).all()


def test_write_tracks_with_other_attributes_is_refused(tmp_path):
    run, track, collection = _reuse_run(tmp_path)
    runstore.write_tracks(collection(track("mean")), run)
    other = track("mean", source="emission and movement kernels")  # same values
    with pytest.raises(runstore.RunExistsError, match="'mean'"):
        runstore.write_tracks(collection(other), run)
    assert _stored_tracks(tmp_path) == {"mean"}


def test_write_tracks_without_the_provenance_is_refused(tmp_path):
    run, track, collection = _reuse_run(tmp_path)
    runstore.write_tracks(collection(track("mean")), run)
    other = track("mean")
    del other.df.attrs["track_input"]  # same values, the provenance is gone
    with pytest.raises(runstore.RunExistsError, match="'mean'"):
        runstore.write_tracks(collection(other), run)
    stored = runstore.open_project(tmp_path / "p.zarr")["T/e/tracks/mean"]
    assert stored.attrs["track_input"] == "states"


def test_write_tracks_with_another_dtype_is_refused(tmp_path):
    run, track, collection = _reuse_run(tmp_path)
    narrow = track("mean")
    narrow.df["speed"] = np.array([1.0, 2.0, 3.0], dtype="float32")
    runstore.write_tracks(collection(narrow), run)
    wide = track("mean")
    wide.df["speed"] = np.array([1.0, 2.0, 3.0], dtype="float64")  # equal values
    with pytest.raises(runstore.RunExistsError, match="'mean'"):
        runstore.write_tracks(collection(wide), run)
    runstore.write_tracks(collection(narrow), run)  # the same one is still a no-op


@pytest.mark.filterwarnings("ignore::xarray.coding.common.SerializationWarning")
def test_write_tracks_twice_with_a_string_column_is_a_noop(tmp_path):
    run, track, collection = _reuse_run(tmp_path)
    labelled = track("mean")
    labelled.df["label"] = ["a", "b", "c"]
    runstore.write_tracks(collection(labelled), run)
    runstore.write_tracks(collection(labelled), run)  # same values, same dtype kind
    assert _stored_tracks(tmp_path) == {"mean"}


def test_write_tracks_writes_the_new_one_next_to_an_identical_one(tmp_path):
    run, track, collection = _reuse_run(tmp_path)
    runstore.write_tracks(collection(track("mean")), run)
    runstore.write_tracks(collection(track("mean"), track("mode", 2.0)), run)
    assert _stored_tracks(tmp_path) == {"mean", "mode"}
    df = runstore.read_tracks(["mode"], run).trajectories[0].df
    assert (df.geometry.x == 2.0).all()


def test_write_tracks_without_reuse_refuses_an_identical_track(tmp_path):
    run, track, collection = _reuse_run(tmp_path)
    runstore.write_tracks(collection(track("mean")), run)
    with pytest.raises(runstore.RunExistsError, match="'mean'"):
        runstore.write_tracks(collection(track("mean")), run, reuse=False)
    with pytest.raises(runstore.RunExistsError, match="'mean'"):
        runstore.write_tracks(
            collection(track("mode", 2.0), track("mean")), run, reuse=False
        )
    assert _stored_tracks(tmp_path) == {"mean"}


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
def test_non_dask_lazy_data_written_to_a_new_run(tmp_path, opener):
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
    edited = runstore.variant_path(run, "edited")
    runstore.write_step(ds, edited, "combined")
    back = runstore.open_step(edited, "combined")
    np.testing.assert_allclose(back["pdf"].values, ref["pdf"].values)
    assert back["pdf"].attrs["note"] == "edited"
    assert runstore.INCOMPLETE_ATTR not in back["pdf"].attrs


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


def test_failure_midway_keeps_the_other_data(tmp_path):
    # review B-3 (r3b): a step that cannot be computed leaves the run as it was
    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    old = _healpix(["diff"])
    runstore.write_step(old, run, "diff")
    with pytest.raises(RuntimeError, match="worker died"):
        runstore.write_step(_failing(_healpix(["states"]), "states"), run, "states")
    np.testing.assert_allclose(
        runstore.open_step(run, "diff")["diff"].values, old["diff"].values
    )
    assert sorted(os.listdir(tmp_path / "p.zarr" / "T" / "e")) == [
        "cell_ids",
        "diff",
        "time",
        "zarr.json",
    ]
    runstore.write_step(_healpix(["states"]), run, "states")  # nothing in the way


def test_failure_of_a_first_step_leaves_no_array(tmp_path):
    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    with pytest.raises(RuntimeError, match="worker died"):
        runstore.write_step(_failing(_healpix(["states"]), "states"), run, "states")
    assert sorted(os.listdir(tmp_path / "p.zarr" / "T" / "e")) == ["zarr.json"]
    runstore.write_step(_healpix(["states"]), run, "states")


def test_failure_of_a_source_leaves_no_child(tmp_path):
    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    runstore.write_step(_healpix(["states"]), run, "states")
    tide = _healpix(["pdf"], level=3, n_time=4)
    for step in (None, 2):  # in one write, or by blocks of time steps
        with pytest.raises(RuntimeError, match="worker died"):
            runstore.write_source(_failing(tide, "pdf"), run, "sources/tide", step=step)
        assert runstore.open_source(run, "sources/tide") is None
    runstore.write_source(tide, run, "sources/tide")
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
        has_pdf_temperature=("time", flags)
    )
    runstore.write_step(emission, run, "emission")
    bathy = _healpix(["pdf_bathy"]).assign_coords(has_pdf_bathy=("time", [1, 0, 1]))
    runstore.write_step(bathy, run, "bathy")
    # the combined step carries flags of the terms (here an inferred one)
    combined = _healpix(["pdf", "initial", "final", "mask"]).assign_coords(
        has_pdf_temperature=("time", flags), has_pdf_bathy=("time", [0, 0, 0])
    )
    runstore.write_step(combined, run, "combined")
    terms = runstore.open_terms(run)
    np.testing.assert_array_equal(terms["has_pdf_bathy"], [1, 0, 1])
    np.testing.assert_array_equal(terms["has_pdf_temperature"], flags)
    # a step's flag, like its term, is not replaced
    with pytest.raises(runstore.RunExistsError, match="has_pdf_bathy"):
        runstore.write_step(
            _healpix([]).assign_coords(has_pdf_bathy=("time", [1, 1, 1])), run, "bathy"
        )


def test_tracks_have_no_evidence_flags(tmp_path):
    mpd = pytest.importorskip("movingpandas")
    import geopandas as gpd

    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    ds = _healpix(["states"])
    runstore.write_step(ds, run, "states")
    gdf = gpd.GeoDataFrame(
        {"time": ds.time.to_index(), "has_pdf_temperature": [1, 0, 1]},
        geometry=gpd.points_from_xy([1.0, 2.0, 3.0], [40.0, 41.0, 42.0]),
        crs="EPSG:4326",
    ).set_index("time")
    runstore.write_tracks(mpd.TrajectoryCollection([mpd.Trajectory(gdf, "mode")]), run)
    tree = runstore.open_project(tmp_path / "p.zarr")
    assert "has_pdf_temperature" not in tree["T/e/tracks/mode"].ds.variables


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


class _Killed(BaseException):
    """The process dies: no cleanup, no consolidation."""


def _killed(monkeypatch):
    """Kill the next write after its data are written, before they are marked complete."""

    def die(*args, **kwargs):
        raise _Killed()

    monkeypatch.setattr(runstore, "_mark_complete", die)
    return lambda: monkeypatch.undo()


@pytest.mark.parametrize("first", [True, False], ids=["first step", "later step"])
def test_killed_write_is_left_out_and_replaced(tmp_path, monkeypatch, first):
    project = tmp_path / "p.zarr"
    run = runstore.run_path(project, "T", "e")
    if not first:
        runstore.write_step(_healpix(["diff"]), run, "diff")
    restore = _killed(monkeypatch)
    with pytest.raises(_Killed):
        runstore.write_step(_healpix(["states"]) * 0 + 7.0, run, "states")
    restore()
    # another step is written (and the run consolidated) after the kill
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        runstore.write_step(_healpix(["pdf_bathy"]), run, "bathy")
    with pytest.warns(RuntimeWarning, match="not completely written"):
        assert runstore.open_step(run, "states") is None
    with pytest.warns(RuntimeWarning, match="not completely written"):
        assert "states" not in runstore.open_run(run)
    with pytest.warns(RuntimeWarning, match="interrupted write"):
        tree = runstore.open_project(project)
    assert "states" not in tree["T/e"].ds
    assert "pdf_bathy" in tree["T/e"].ds
    # the next write of the step replaces the rubbish, without "already exists"
    with pytest.warns(RuntimeWarning, match="left by an interrupted write"):
        runstore.write_step(_healpix(["states"]), run, "states")
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        back = runstore.open_step(run, "states")
        runstore.open_project(project)
    np.testing.assert_allclose(
        back["states"].values, _healpix(["states"])["states"].values
    )


def test_killed_source_and_track_are_left_out_and_replaced(tmp_path, monkeypatch):
    mpd = pytest.importorskip("movingpandas")
    import geopandas as gpd

    project = tmp_path / "p.zarr"
    run = runstore.run_path(project, "T", "e")
    ds = _healpix(["states"])
    runstore.write_step(ds, run, "states")
    tide = _healpix(["pdf"], level=3, n_time=4)
    gdf = gpd.GeoDataFrame(
        {"time": ds.time.to_index()},
        geometry=gpd.points_from_xy([1.0, 2.0, 3.0], [40.0, 41.0, 42.0]),
        crs="EPSG:4326",
    ).set_index("time")
    tracks = mpd.TrajectoryCollection([mpd.Trajectory(gdf, "mean")])
    restore = _killed(monkeypatch)
    with pytest.raises(_Killed):
        runstore.write_source(tide, run, "sources/tide", step=2)
    with pytest.raises(_Killed):
        runstore.write_tracks(tracks, run)
    restore()
    runstore.consolidate_run(run)  # e.g. by a later write
    with pytest.warns(RuntimeWarning, match="not completely written"):
        assert runstore.open_source(run, "sources/tide") is None
    with pytest.raises(ValueError, match="not completely written"):
        runstore.read_tracks(["mean"], run)
    with pytest.warns(RuntimeWarning, match="interrupted write"):
        tree = runstore.open_project(project)
    assert set(tree["T/e"].children) == set()
    with pytest.warns(RuntimeWarning, match="interrupted write"):
        runstore.write_source(tide, run, "sources/tide", step=2)
    with pytest.warns(RuntimeWarning, match="interrupted write"):
        runstore.write_tracks(tracks, run)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        tree = runstore.open_project(project)
        assert set(tree["T/e"].children) == {"sources", "tracks"}
        assert len(runstore.read_tracks(["mean"], run).trajectories[0].df) == 3


def test_a_legacy_store_is_not_given_an_ellipsoid_by_reading_it(tmp_path):
    """A store of an earlier version records no ellipsoid (it was computed on a
    sphere). Reading it must not claim one; the default is recorded, with a warning,
    only when the data is written to a run."""
    from pangeo_fish.dggs import MissingEllipsoidWarning

    legacy = _healpix(["pdf", "mask"], ellipsoid=None)
    legacy["cell_ids"].attrs.pop("ellipsoid", None)
    (tmp_path / "legacy").mkdir()
    legacy.to_zarr(tmp_path / "legacy" / "combined.zarr", zarr_format=2, mode="w")

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # reading does not warn nor record anything
        opened = runstore.open_step(tmp_path / "legacy", "combined")
    assert "ellipsoid" not in opened["cell_ids"].attrs

    run = runstore.run_path(tmp_path / "p.zarr", "T", "migrated")
    with pytest.warns(MissingEllipsoidWarning, match="WGS84"):
        runstore.write_step(opened, run, "combined")

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # now it is recorded
        back = runstore.open_step(run, "combined")
    assert back["cell_ids"].attrs["ellipsoid"] == "WGS84"


def _run_child(tmp_path, code):
    """Run ``code`` in another Python process (a process that dies)."""
    import subprocess
    import sys
    import textwrap
    from pathlib import Path

    script = tmp_path / "child.py"
    script.write_text(textwrap.dedent(code))
    env = dict(os.environ)
    root = str(Path(__file__).resolve().parents[2])
    env["PYTHONPATH"] = os.pathsep.join(p for p in (root, env.get("PYTHONPATH")) if p)
    return subprocess.run(
        [sys.executable, str(script)], env=env, cwd=tmp_path
    ).returncode


def test_process_killed_during_the_compute_keeps_every_attribute(tmp_path):
    # review F1: xarray replaces the group attributes before it computes the data
    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    runstore.write_step(_healpix(["diff"]), run, "diff")
    runstore.write_parameters(run, {"sigma": [0.1]})
    runstore.write_run_attrs(
        run, {"experiment": {"evidence": "temp"}, "tide_method": "x"}
    )
    before = runstore.read_run_attrs(run)
    code = f"""
        import os
        import dask.array as da
        import numpy as np, pandas as pd, xarray as xr
        from pangeo_fish import runstore

        cells = np.arange(192, dtype="uint64")[::3]
        def die(block):
            if block.size:
                os._exit(9)
            return block
        ds = xr.Dataset(
            {{"states": (("time", "cells"), da.ones((3, cells.size), chunks=(1, -1)).map_blocks(die, dtype=float))}},
            coords={{"cell_ids": ("cells", cells), "time": pd.date_range("2024-01-01", periods=3)}},
            attrs={{"note": "from the killed step"}},
        )
        ds["cell_ids"].attrs.update(grid_name="healpix", level=2, indexing_scheme="nested", ellipsoid="WGS84")
        runstore.write_step(ds, {run!r}, "states")
    """
    assert _run_child(tmp_path, code) == 9
    assert runstore.read_run_attrs(run) == before  # nothing lost, nothing pending
    assert runstore.read_parameters(run) == {"sigma": [0.1]}
    with pytest.warns(RuntimeWarning, match="interrupted write"):
        tree = runstore.open_project(tmp_path / "p.zarr")
    assert "note" not in tree["T/e"].attrs
    # the step is written again (other attribute value: the killed one was pending)
    with pytest.warns(RuntimeWarning, match="left by an interrupted write"):
        runstore.write_step(
            _healpix(["states"]).assign_attrs(note="again"), run, "states"
        )
    assert runstore.read_run_attrs(run) == before | {"note": "again"}
    record = runstore.storage.get_group_attrs(tmp_path / "p.zarr", group="T/e")[
        runstore.STEP_RECORD_ATTR
    ]  # the step is recorded once written
    assert record["states"] == {"arrays": ["states"], "attributes": ["note"]}
    with pytest.raises(runstore.RunExistsError, match="parameters"):
        runstore.write_parameters(run, {"sigma": [0.5]})
    runstore.delete_run(run)  # still a run


def test_step_attributes_follow_the_rule_of_the_run_attributes(tmp_path):
    # review F3: a step adds attributes, never replaces one
    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    runstore.write_run_attrs(run, {"note": "original"})
    emission = _healpix(["pdf", "initial", "final", "mask"])
    with pytest.raises(runstore.RunExistsError, match=r"\['note'\]"):
        runstore.write_step(emission.assign_attrs(note="other"), run, "emission")
    assert "pdf_temperature" not in runstore.open_run(run)  # nothing written
    runstore.write_step(
        emission.assign_attrs(note="original", extra=1), run, "emission"
    )
    assert runstore.read_run_attrs(run)["extra"] == 1
    # sources: only from the combined step (the terms of pdf_combined)
    bathy = _healpix(["pdf_bathy"]).assign_attrs(sources=["pdf"])
    runstore.write_step(bathy, run, "bathy")
    assert "sources" not in runstore.read_run_attrs(run)
    combined = emission.assign_attrs(sources=["pdf", "pdf_bathy"])
    runstore.write_step(combined, run, "combined")
    assert runstore.read_run_attrs(run)["sources"] == ["pdf_temperature", "pdf_bathy"]
    # a dataset read from another run carries its parameters: not taken
    fit = runstore.variant_path(run, "fit")
    runstore.write_parameters(fit, {"sigma": [0.1]})
    hand = runstore.variant_path(run, "hand")
    runstore.write_step(
        runstore.open_step(fit, "combined")
        or combined.assign_attrs(parameters={"sigma": [0.1]}),
        hand,
        "combined",
    )
    runstore.write_parameters(hand, {"sigma": [0.03]})
    assert runstore.read_parameters(hand) == {"sigma": [0.03]}
    # the same NaN again is the same value
    runstore.write_run_attrs(run, {"bounds": [float("nan"), 1.0]})
    runstore.write_run_attrs(run, {"bounds": [float("nan"), 1.0]})


def test_deletion_killed_part_way_is_never_read_and_is_finished(tmp_path):
    # review F2: the files of a run are deleted in any order
    project = tmp_path / "p.zarr"
    run = runstore.run_path(project, "T", "e")
    ref = _healpix(["diff", "XE"], n_time=4)
    runstore.write_step(ref, run, "diff")
    runstore.write_step(
        _healpix(["states"], n_time=4), runstore.run_path(project, "T", "f"), "states"
    )
    runstore.index_project(project)
    code = f"""
        import os
        from pangeo_fish import runstore
        real, count = os.unlink, [0]
        def unlink(*args, **kwargs):
            count[0] += 1
            if count[0] > 3:
                os._exit(9)
            return real(*args, **kwargs)
        os.unlink = os.remove = unlink
        runstore.prepare_run({run!r}, overwrite=True)
    """
    assert _run_child(tmp_path, code) == 9
    for read in (runstore.open_run, lambda r: runstore.open_step(r, "diff")):
        with pytest.raises(runstore.RunStoreError, match="delete_run"):
            read(run)
    with pytest.raises(runstore.RunStoreError, match="being deleted"):
        runstore.write_step(_healpix(["states"], n_time=4), run, "states")
    for consolidated in (False, True):
        with pytest.warns(RuntimeWarning, match="deletion"):
            tree = runstore.open_project(project, consolidated=consolidated)
        assert set(tree["T"].children) == {"f"}
    runstore.prepare_run(run, overwrite=True)  # finishes the deletion
    assert sorted(os.listdir(project / "T")) == ["f", "zarr.json"]
    runstore.write_step(ref, run, "diff")
    np.testing.assert_allclose(
        runstore.open_step(run, "diff")["diff"].values, ref["diff"].values
    )


def test_delete_run_with_a_double_slash_updates_the_index(tmp_path):
    # review F6
    project = tmp_path / "p.zarr"
    for name in ("e", "f"):
        runstore.write_step(
            _healpix(["diff"]), runstore.run_path(project, "T", name), "diff"
        )
    runstore.index_project(project)
    runstore.delete_run(f"{project}//T/e/")
    tree = runstore.open_project(project, consolidated=True)
    assert set(tree["T"].children) == {"f"}


def test_a_step_must_carry_the_time_and_cells_of_the_run(tmp_path):
    # review F5: no coordinate, no landing on the run's axes
    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    runstore.write_step(_healpix(["diff"]), run, "diff")
    later = _healpix(["states"], time=pd.date_range("2030-01-01", periods=3))
    with pytest.raises(runstore.RunStoreError, match="time"):
        runstore.write_step(later.drop_vars("time"), run, "states")
    reversed_cells = (
        _healpix(["pdf_light"]).drop_vars("cell_ids").isel(cells=slice(None, None, -1))
    )
    with pytest.raises(runstore.RunStoreError, match="cell_ids"):
        runstore.write_step(reversed_cells, run, "light")
    assert set(runstore.open_run(run).data_vars) == {"diff"}


def test_tracks_with_the_same_name_or_a_failure_write_nothing(tmp_path, monkeypatch):
    # review F4, and all or none
    mpd = pytest.importorskip("movingpandas")
    import geopandas as gpd

    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    ds = _healpix(["states"])
    runstore.write_step(ds, run, "states")

    def track(name, lon):
        gdf = gpd.GeoDataFrame(
            {"time": ds.time.to_index()},
            geometry=gpd.points_from_xy([lon] * 3, [40.0, 41.0, 42.0]),
            crs="EPSG:4326",
        ).set_index("time")
        return mpd.Trajectory(gdf, name)

    with pytest.raises(runstore.RunStoreError, match="'mean'"):
        runstore.write_tracks(
            mpd.TrajectoryCollection([track("mean", 1.0), track("mean", 9.0)]), run
        )
    original = runstore._track_dataset
    calls = []

    def failing(traj, time):
        calls.append(traj.id)
        if len(calls) == 2:
            raise OSError("lost connection")
        return original(traj, time)

    monkeypatch.setattr(runstore, "_track_dataset", failing)
    with pytest.raises(OSError):
        runstore.write_tracks(
            mpd.TrajectoryCollection([track("mean", 1.0), track("mode", 2.0)]), run
        )
    monkeypatch.undo()
    assert "tracks" not in runstore.open_project(tmp_path / "p.zarr")["T/e"].children
    runstore.write_tracks(
        mpd.TrajectoryCollection([track("mean", 1.0), track("mode", 2.0)]), run
    )


def test_helpers_stop_on_a_refusal_of_the_run_store(tmp_path):
    # review F8: a refused save must not look like a saved one
    from pangeo_fish import helpers

    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    runstore.write_step(_healpix(["pdf", "initial", "final", "mask"]), run, "combined")
    with pytest.raises(runstore.RunStoreError, match="cell_ids"):
        helpers._save_step(_healpix(["states"], level=3), run, "states")
    with pytest.raises(runstore.RunStoreError, match="time"):
        helpers._save_step(_healpix(["states"]).drop_vars("time"), run, "states")


def test_overwrite_of_a_plain_folder_says_it_is_not_decided(tmp_path):
    # review F7: only the message
    for folder in (tmp_path / "missing", tmp_path):
        with pytest.raises(runstore.RunStoreError, match="not decided"):
            runstore.prepare_run(str(folder), overwrite=True)


def test_steps_with_other_package_versions_are_accepted(tmp_path):
    # the diff regridded by one version, the emission computed after an upgrade
    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    diff = _healpix(["diff", "ocean_mask"]).assign_attrs(
        comment="pangeo-fish == 2026.11.0", history={"model": "IBI"}, tag_name="A1"
    )
    runstore.write_step(diff, run, "diff")
    emission = _healpix(["pdf", "initial", "final", "mask"]).assign_attrs(
        comment="pangeo-fish == 2026.12.0", history={"model": "IBI"}, tag_name="A1"
    )
    runstore.write_step(emission, run, "emission")
    stored = runstore.open_run(run)
    assert stored["diff"].attrs["comment"] == "pangeo-fish == 2026.11.0"
    assert stored["pdf_temperature"].attrs["comment"] == "pangeo-fish == 2026.12.0"
    assert stored["pdf_temperature"].attrs["history"] == {"model": "IBI"}
    attrs = runstore.read_run_attrs(run)
    assert "comment" not in attrs and "history" not in attrs
    assert attrs["tag_name"] == "A1"  # a setting of the run: the rule applies
    with pytest.raises(runstore.RunExistsError, match="tag_name"):
        runstore.write_step(
            _healpix(["states"]).assign_attrs(tag_name="B2"), run, "states"
        )
    # the movement parameters a dataset was computed with are not the run's
    fit = runstore.variant_path(run, "hand")
    runstore.write_step(
        emission.assign_attrs(sigma=[0.1], max_sigma=1.0), fit, "combined"
    )
    runstore.write_step(_healpix(["states"]).assign_attrs(sigma=[0.03]), fit, "states")
    assert runstore.open_run(fit)["states"].attrs["sigma"] == [0.03]


def test_real_workflow_attributes_never_refuse_a_step(tmp_path, monkeypatch):
    # the attribute set of regrid_dataset_hpresample and compute_emission_pdf,
    # with the package versions changed between the two steps
    from pangeo_fish import helpers

    lon, lat = np.meshgrid(np.linspace(-6.0, -4.0, 12), np.linspace(47.0, 48.5, 10))
    time = pd.date_range("2024-01-01", periods=3, freq="1D")
    rng = np.random.default_rng(1)
    source = xr.Dataset(
        {
            "diff": (("time", "yi", "xi"), rng.normal(0, 0.5, (3, 10, 12))),
            "XE": (("time", "yi", "xi"), np.zeros((3, 10, 12))),
            "H0": (("yi", "xi"), np.full((10, 12), 50.0)),
            "ocean_mask": (("yi", "xi"), np.ones((10, 12), dtype=bool)),
        },
        coords={
            "time": time,
            "longitude": (("yi", "xi"), lon),
            "latitude": (("yi", "xi"), lat),
        },
        # as compute_diff sets them
        attrs={
            "tag_name": "A1",
            "relative_depth_threshold": 0,
            "history": {"title": "ocean model"},
        }
        | {"comment": "pangeo-fish == 2026.11.0, xarray == 2026.9.0"},
    )
    run = runstore.run_path(tmp_path / "p.zarr", "A1", "level6__temp")
    monkeypatch.setattr(
        helpers,
        "_get_package_versions",
        lambda: {"comment": "pangeo-fish == 2026.11.0"},
    )
    helpers.regrid_dataset_hpresample(
        ds=source, refinement_level=6, save=True, target_root=run
    )
    monkeypatch.setattr(
        helpers,
        "_get_package_versions",
        lambda: {"comment": "pangeo-fish == 2026.12.0"},
    )
    diff = runstore.open_step(run, "diff")
    events = xr.Dataset(
        {
            "latitude": ("event_name", [47.7, np.nan]),
            "longitude": ("event_name", [-5.0, np.nan]),
        },
        coords={"event_name": ["release", "fish_death"]},
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)  # no failed save
        helpers.compute_emission_pdf(
            diff_ds=diff,
            events_ds=events,
            differences_std=1.0,
            initial_std=ureg.Quantity(0.0637, "km"),
            recapture_std=ureg.Quantity(0.0637, "km"),
            check_positions=False,
            save=True,
            target_root=run,
        )
    stored = runstore.open_run(run)
    assert (
        stored["diff"].attrs["comment"]
        == "pangeo-fish == 2026.11.0, xarray == 2026.9.0"
    )
    assert stored["pdf_temperature"].attrs["comment"] == "pangeo-fish == 2026.12.0"
    attrs = runstore.read_run_attrs(run)
    assert {
        "tag_name",
        "level",
        "nside",
        "grid_type",
        "relative_depth_threshold",
    } <= set(attrs)
    assert "comment" not in attrs and "history" not in attrs


def _two_runs(tmp_path):
    source = tmp_path / "old"
    runs = {}
    for tag in ("T1", "T2"):
        run = runstore.run_path(source / f"{tag}.zarr", tag, "mixed_zone4__nws")
        runstore.write_step(_healpix(["diff"]), run, "diff")
        runstore.write_run_attrs(run, {"provenance": {"commit": "abc"}})
        runs[tag] = run
    return runs


def test_copy_run_renames_and_keeps_everything(tmp_path):
    runs = _two_runs(tmp_path)
    new = runstore.run_path(
        tmp_path / "project.zarr", "T1", "zone_v4__nws__temperature"
    )
    out = runstore.copy_run(
        runs["T1"], new, attrs={"former_experiment_name": "mixed_zone4__nws"}
    )
    assert out["files"] > 1
    copy, original = runstore.open_run(new), runstore.open_run(runs["T1"])
    xr.testing.assert_equal(copy, original)
    attrs = runstore.read_run_attrs(new)
    assert attrs["provenance"] == {"commit": "abc"}
    assert attrs["former_experiment_name"] == "mixed_zone4__nws"
    assert "former_experiment_name" not in runstore.read_run_attrs(runs["T1"])
    with pytest.raises(runstore.RunExistsError):
        runstore.copy_run(runs["T1"], new)


def test_copy_run_resumes_a_copy_that_stopped(tmp_path):
    runs = _two_runs(tmp_path)
    new = runstore.run_path(tmp_path / "project.zarr", "T1", "e")
    runstore.copy_run(runs["T1"], new)
    # the copy stopped: no run metadata yet, one file lost, one cut short
    target = tmp_path / "project.zarr" / "T1" / "e"
    files = sorted(
        p for p in target.rglob("*") if p.is_file() and p.name != "zarr.json"
    )
    files[0].unlink()
    files[-1].write_bytes(b"x")
    (target / "zarr.json").unlink()
    runstore.copy_run(runs["T1"], new)
    xr.testing.assert_identical(runstore.open_run(new), runstore.open_run(runs["T1"]))


def test_copy_run_refuses_what_is_not_a_finished_run(tmp_path):
    (tmp_path / "plain").mkdir()
    with pytest.raises(runstore.RunStoreError):
        runstore.copy_run(
            tmp_path / "plain", runstore.run_path(tmp_path / "p.zarr", "T", "e")
        )
    runs = _two_runs(tmp_path)
    with pytest.raises(runstore.RunStoreError, match="project store"):
        runstore.copy_run(runs["T1"], tmp_path / "just_a_folder")


def test_runs_copied_by_parallel_jobs_into_one_store(tmp_path):
    # different runs (also of one tag) into one store at the same time, then one index
    from concurrent.futures import ThreadPoolExecutor

    runs = _two_runs(tmp_path)
    project = tmp_path / "project.zarr"
    jobs = [
        (runs[t], runstore.run_path(project, t, e)) for t in runs for e in ("a", "b")
    ]
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda j: runstore.copy_run(*j, workers=2), jobs))
    runstore.index_project(project)
    for consolidated in (False, True):
        tree = runstore.open_project(project, consolidated=consolidated)
        assert {t: set(tree[t].children) for t in ("T1", "T2")} == {
            "T1": {"a", "b"},
            "T2": {"a", "b"},
        }


def test_parent_group_created_by_another_job_in_the_meantime(tmp_path, monkeypatch):
    """Two jobs starting an empty project store both find the root missing; the second one must go on, not fail."""
    loc = runstore.run_location(str(tmp_path / "p.zarr"))
    real = zarr.open_group
    state = {"raised": False}

    def racing_open_group(store, *args, **kwargs):
        if not state["raised"] and kwargs.get("path") == "":
            state["raised"] = True
            real(store, *args, **kwargs)  # the other job creates the group first ...
            raise zarr.errors.ContainsGroupError("", "")  # ... and ours finds it there
        return real(store, *args, **kwargs)

    monkeypatch.setattr(zarr, "open_group", racing_open_group)
    runstore._ensure_group(loc, "tag", None)
    assert state["raised"]
    assert runstore._group_exists(loc, "tag", None)
