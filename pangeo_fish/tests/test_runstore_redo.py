"""Deleting a step of a run and what depends on it (``delete_from_step``)."""

import json
import os
import warnings

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import zarr

from pangeo_fish import runstore


def _healpix(names, level=2, n_time=3, time=None):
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
        grid_name="healpix", level=level, indexing_scheme="nested", ellipsoid="WGS84"
    )
    return ds


class _Stopped(BaseException):
    """The deletion stops here: nothing after it runs."""


# --- a small synthetic run with every step ------------------------------------------

ORDER = [
    "model_grid",
    "segments",
    "diff",
    "emission",
    "bathy",
    "acoustic",
    "light",
    "tide_source",
    "tide",
    "combined",
    "parameters",
    "states",
    "tracks",
]

#: written by hand, not derived from the table under test: what each step leaves
#: in the run (variables in the store, attributes, child groups relative to the run)
OWNS = {
    "model_grid": ((), (), ("model_grid",)),
    "segments": ((), (), ("segments",)),
    "diff": (("diff", "XE", "H0", "ocean_mask"), ("resampling_info",), ()),
    "emission": (("pdf_temperature", "has_pdf_temperature"), (), ()),
    "bathy": (("pdf_bathy", "has_pdf_bathy"), (), ()),
    "acoustic": (("pdf_acoustic", "has_pdf_acoustic"), (), ()),
    "light": (("pdf_light", "has_pdf_light"), (), ()),
    "tide_source": ((), (), ("sources/tide",)),
    "tide": (
        (
            "pdf_tide",
            "has_pdf_tide",
            "tide_found",
            "tide_has_likelihood",
            "tide_behav_found",
        ),
        ("tide_method", "tide_model"),
        (),
    ),
    "combined": (
        ("pdf_combined", "predictor_index"),
        ("sources", "sigma_bounds", "predictor_kinds"),
        (),
    ),
    "parameters": ((), ("parameters",), ()),
    "states": (("states", "states_density"), (), ()),
    "tracks": ((), (), ("tracks", "tracks/mean")),  # the group and its one track
}
SHARED = ("initial", "final", "mask")
GRID = ("time", "cell_ids")
#: what no step owns
UNOWNED_ATTRS = ("experiment",)
UNOWNED_GROUPS = ("sources/other",)

#: the steps that go with each step (written by hand)
#: steps of the table the synthetic run never writes (nothing to delete for them)
UNWRITTEN = {"tide_variants"}

GOES = {
    "model_grid": set(ORDER) - {"segments"},
    "segments": {"segments", "combined", "parameters", "states", "tracks"},
    "diff": set(ORDER) - {"model_grid", "segments"},
    "emission": set(ORDER) - {"model_grid", "segments", "diff", "tide_source"},
    "bathy": {"bathy", "combined", "parameters", "states", "tracks"},
    "acoustic": {"acoustic", "combined", "parameters", "states", "tracks"},
    "light": {"light", "combined", "parameters", "states", "tracks"},
    "tide_source": {"tide_source", "tide", "combined", "parameters", "states"}
    | {"tracks"},
    "tide": {"tide", "combined", "parameters", "states", "tracks"},
    "combined": {"combined", "parameters", "states", "tracks"},
    "parameters": {"parameters", "states", "tracks"},
    "states": {"states", "tracks"},
    "tracks": {"tracks"},
}
for _step in ("model_grid", "diff", "emission", "tide_source", "tide"):
    GOES[_step] = GOES[_step] | UNWRITTEN


def _track(times):
    mpd = pytest.importorskip("movingpandas")
    import geopandas as gpd

    gdf = gpd.GeoDataFrame(
        {"time": times[:2]},
        geometry=gpd.points_from_xy([1.0, 2.0], [40.0, 41.0]),
        crs="EPSG:4326",
    ).set_index("time")
    return mpd.TrajectoryCollection([mpd.Trajectory(gdf, "mean")])


def _flag(name):
    return {name: ("time", np.array([1, 0, 1]))}


def _write(run, node):
    """Write one step of the synthetic run."""
    if node == "model_grid":
        model = xr.Dataset(
            {"diff": (("time", "lat"), np.ones((5, 2)))},
            coords={
                "time": pd.date_range("2024-01-01", periods=5, freq="12h"),
                "lat": [1.0, 2.0],
            },
        )
        runstore.write_source(model, run, "model_grid")
    elif node == "diff":
        runstore.write_step(_healpix(["diff", "XE", "H0", "ocean_mask"]), run, "diff")
        runstore.write_resampling_info(run, {"refinement_level": 2})
    elif node == "emission":
        ds = _healpix(["pdf", "initial", "final", "mask"])
        runstore.write_step(ds.assign_coords(_flag("has_pdf_temperature")), run, node)
    elif node in ("bathy", "acoustic", "light"):
        name = {"bathy": "pdf_bathy", "acoustic": "acoustic", "light": "pdf_light"}
        ds = _healpix([name[node]]).assign_coords(_flag(f"has_pdf_{node}"))
        runstore.write_step(ds, run, node)
    elif node == "segments":
        from pangeo_fish import segments

        segments.write_segments(
            run,
            pd.DataFrame(
                {
                    "start": pd.to_datetime(["2024-01-01"]),
                    "end": pd.to_datetime(["2024-01-03"]),
                    "kind": ["alive"],
                }
            ),
        )
    elif node == "tide_source":
        other = pd.date_range("2024-01-01", periods=2, freq="1D")
        runstore.write_source(
            _healpix(["pdf_tide"], level=3, time=other), run, "sources/tide"
        )
    elif node == "tide":
        names = ["pdf_tide", "tide_found", "has_likelihood", "behav_found"]
        ds = _healpix(names).assign_coords(_flag("has_pdf_tide"))
        runstore.write_step(ds, run, "tide")
        runstore.write_run_attrs(run, {"tide_method": "p", "tide_model": "FES"})
    elif node == "combined":
        ds = _healpix(["pdf", "initial", "final", "mask", "predictor_index"])
        ds.attrs["sources"] = ["pdf", "pdf_bathy"]
        ds.attrs["sigma_bounds"] = [1.0, 2.0]
        ds.attrs["predictor_kinds"] = ["alive"]
        runstore.write_step(ds, run, "combined")
    elif node == "parameters":
        runstore.write_parameters(run, {"sigma": [0.1]})
    elif node == "states":
        runstore.write_step(_healpix(["states", "states_density"]), run, "states")
    elif node == "tracks":
        runstore.write_tracks(_track(pd.date_range("2024-01-01", periods=3)), run)


def _full_run(tmp_path, name="p"):
    pytest.importorskip("movingpandas")
    project = tmp_path / f"{name}.zarr"
    run = runstore.run_path(project, "T", "e")
    runstore.write_run_attrs(run, {"experiment": "e"})
    runstore.write_source(_healpix(["pdf_wave"]), run, "sources/other")
    for node in ORDER:
        _write(run, node)
    return project, run


def _content(run):
    """Variables, attributes and groups of the run, as stored."""
    loc = runstore.run_location(run)
    arrays = set(runstore._array_names(loc, loc.group, None))
    groups = {
        g[len(loc.group) + 1 :] for g in runstore._child_groups(loc, loc.group, None)
    }
    return arrays, set(runstore.read_run_attrs(run)), groups


def _expected(remaining):
    variables, attrs, groups = set(), set(UNOWNED_ATTRS), set(UNOWNED_GROUPS)
    groups.add("sources")
    for node in remaining:
        v, a, g = OWNS[node]
        variables |= set(v)
        attrs |= set(a)
        groups |= set(g)
        if node in ("emission", "combined"):
            variables |= set(SHARED)
    return variables, attrs, groups


def _check(run, remaining):
    """The run holds exactly what the steps ``remaining`` and nothing else own."""
    variables, attrs, groups = _expected(remaining)
    arrays, stored_attrs, stored_groups = _content(run)
    # the grid goes with the last array of the run
    assert arrays == (variables | set(GRID) if variables else set())
    assert stored_groups == groups
    assert {runstore.RUN_ATTR, *attrs} <= stored_attrs
    for owned in {a for n in ORDER for a in OWNS[n][1]} - attrs:
        assert owned not in stored_attrs


def _snapshot(run):
    ds = runstore.open_run(run)
    return {name: ds[name].values.copy() for name in ds.variables}


# --- the table -----------------------------------------------------------------------


def test_the_table_agrees_with_the_writers():
    table = runstore.REDO_DEPENDENCIES
    # the steps whose variables are not fixed or have no grid are not in ORDER
    ALL = ["tag_record", *ORDER]
    ALL.insert(ALL.index("tide") + 1, "tide_variants")
    owns = OWNS | {
        # written by write_tide_terms only
        "tide": (
            OWNS["tide"][0],
            (*OWNS["tide"][1], "tide_methods_stored"),
            OWNS["tide"][2],
        ),
        "tag_record": (("tag_time", "tag_temperature", "tag_depth"), (), ()),
        "tide_variants": ((), (), ()),
    }
    assert set(table) == set(ALL)
    for name, node in table.items():
        assert set(node["after"]) <= set(table) - {name}
        assert ALL.index(name) > max([ALL.index(a) for a in node["after"]], default=-1)
        variables, attrs, groups = owns[name]
        # the steps that write the shared variables own those of a leaf set too
        shared = (
            (*SHARED, "wet_fraction", "water_contact_from", "water_contact_to")
            if name in ("emission", "combined")
            else ()
        )
        assert set(node["variables"]) == set(variables) | set(shared), name
        assert set(node["attributes"]) == set(attrs), name
        assert set(node["groups"]) == set(groups) - {"tracks/mean"}, name
    # every variable a step writes is owned by it
    flags = runstore.STEP_FLAGS
    for step, names in runstore.STEPS.items():
        assert set(names.values()) <= set(table[step]["variables"]), step
        if step in flags:
            assert flags[step] in table[step]["variables"]
    for step, primary in runstore.PRIMARY.items():
        assert primary is None or primary in table[step]["variables"]
    assert runstore.PARAMETERS_ATTR in table["parameters"]["attributes"]
    assert runstore.RESAMPLING_ATTR in table["diff"]["attributes"]
    # what the run store keeps for itself is never owned
    owned = {a for node in table.values() for a in node["attributes"]}
    assert not owned & {runstore.RUN_ATTR, runstore.EXPERIMENT_ATTR, "dggs"}
    assert not {v for node in table.values() for v in node["variables"]} & set(
        runstore._GRID_COORDS
    )


# --- redo from each step -------------------------------------------------------------


@pytest.mark.parametrize("step", ORDER)
def test_deleting_from_a_step_leaves_exactly_what_is_upstream(tmp_path, step):
    project, run = _full_run(tmp_path)
    before = _snapshot(run)
    attrs_before = runstore.read_run_attrs(run)
    result = runstore.delete_from_step(run, step)
    assert set(result["steps"]) == GOES[step]
    remaining = set(ORDER) - GOES[step]
    _check(run, remaining)
    # the upstream data are untouched
    if _expected(remaining)[0]:
        kept = runstore.open_run(run)
        for name in kept.variables:
            np.testing.assert_array_equal(kept[name].values, before[name])
    assert runstore.read_run_attrs(run)["experiment"] == "e"
    if "parameters" in remaining:
        assert runstore.read_parameters(run) == {"sigma": [0.1]}
    else:
        with pytest.raises(FileNotFoundError):
            runstore.read_parameters(run)
    if "tracks" not in remaining:
        assert "tracks" not in runstore.open_project(project)["T/e"].children
    if "tide" in remaining:
        assert runstore.read_run_attrs(run)["tide_model"] == "FES"
    assert runstore.open_source(run, "sources/other") is not None
    assert (
        runstore.read_run_attrs(run)[runstore.RUN_ATTR]
        == attrs_before[runstore.RUN_ATTR]
    )
    # no mark is left
    marks = {
        runstore.REDO_ATTR,
        runstore.PENDING_ATTR,
        runstore.INCOMPLETE_ATTR,
        runstore.DELETING_ATTR,
    }
    assert not marks & set(zarr.open_group(str(project), path="T/e", mode="r").attrs)


@pytest.mark.parametrize("step", ORDER)
def test_the_run_is_written_again_from_the_step_and_read_back(tmp_path, step):
    project, run = _full_run(tmp_path)
    before = _snapshot(run)
    attrs = runstore.read_run_attrs(run)
    content = _content(run)
    runstore.delete_from_step(run, step)
    for node in ORDER:
        if node in GOES[step]:
            _write(run, node)
    assert _content(run) == content
    after = _snapshot(run)
    assert set(after) == set(before)
    for name in before:
        np.testing.assert_array_equal(after[name], before[name])
    assert runstore.read_run_attrs(run) == attrs
    assert runstore.read_parameters(run) == {"sigma": [0.1]}
    assert len(runstore.read_tracks(["mean"], run).trajectories) == 1
    assert runstore.open_source(run, "sources/tide") is not None
    tree = runstore.open_project(project)
    assert {"tracks", "model_grid", "sources"} <= set(tree["T/e"].children)
    # and the same step again is refused: a run is only added to
    with pytest.raises(runstore.RunExistsError):
        runstore.write_step(_healpix(["states"]), run, "states", reuse=False)


def test_shared_variables_stay_while_a_remaining_step_owns_them(tmp_path):
    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    for node in ("diff", "emission", "combined"):
        _write(run, node)
    runstore.delete_from_step(run, "combined")
    arrays, _, _ = _content(run)
    assert {"initial", "final", "mask", "pdf_temperature"} <= arrays
    assert not {"pdf_combined", "predictor_index"} & arrays
    runstore.delete_from_step(run, "emission")
    arrays, _, _ = _content(run)
    assert not {"initial", "final", "mask", "pdf_temperature"} & arrays
    assert {"diff", "XE"} <= arrays


def test_shared_variables_go_with_the_only_step_that_wrote_them(tmp_path):
    # a variant run holds the combined step alone
    run = runstore.run_path(tmp_path / "p.zarr", "T", "e__variant")
    _write(run, "combined")
    runstore.delete_from_step(run, "combined")
    arrays, attrs, _ = _content(run)
    assert arrays == set()  # the grid goes with the last array of the run
    assert "sources" not in attrs and "dggs" not in attrs
    # so that the next step may come on another grid and period
    other = pd.date_range("2025-01-01", periods=5, freq="1D")
    runstore.write_step(
        _healpix(["pdf", "initial"], level=3, time=other), run, "combined"
    )
    assert runstore.open_run(run).sizes["time"] == 5


def test_redo_from_diff_allows_another_grid(tmp_path):
    project, run = _full_run(tmp_path)
    runstore.delete_from_step(run, "diff")
    assert "model_grid" in _content(run)[2]  # upstream of the diff
    other = pd.date_range("2025-01-01", periods=4, freq="1D")
    runstore.write_step(_healpix(["diff"], level=3, time=other), run, "diff")
    assert runstore.open_run(run).sizes["time"] == 4


def test_nothing_is_deleted_when_neither_the_step_nor_its_followers_exist(tmp_path):
    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    _write(run, "diff")
    _write(run, "emission")
    meta = tmp_path / "p.zarr" / "T" / "e" / "zarr.json"
    before = meta.read_bytes()
    for step in ("states", "tracks", "parameters", "combined", "tide_source"):
        result = runstore.delete_from_step(run, step)
        assert result == {
            "steps": [],
            "variables": [],
            "attributes": [],
            "groups": [],
            "unrecorded_steps": [],
        }
    assert meta.read_bytes() == before  # not even rewritten


def test_unknown_step_and_missing_run(tmp_path):
    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    _write(run, "diff")
    with pytest.raises(ValueError, match="unknown step"):
        runstore.delete_from_step(run, "pdf")
    with pytest.raises(FileNotFoundError):
        runstore.delete_from_step(
            runstore.run_path(tmp_path / "p.zarr", "T", "x"), "diff"
        )


def test_terms_of_a_study_go_with_the_emission_only(tmp_path):
    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    for node in ("diff", "emission"):
        _write(run, node)
    runstore.write_step(_healpix(["pdf_wave"]), run, "light")  # any step name
    runstore.delete_from_step(run, "combined")
    assert "pdf_wave" in _content(run)[0]
    runstore.delete_from_step(run, "emission")
    assert "pdf_wave" not in _content(run)[0]


def test_sources_folder_is_kept_with_another_source_and_removed_when_empty(tmp_path):
    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    _write(run, "tide_source")
    runstore.delete_from_step(run, "tide_source")
    assert _content(run)[2] == set()  # the empty "sources" is gone too
    _write(run, "tide_source")
    runstore.write_source(_healpix(["pdf_wave"]), run, "sources/other")
    runstore.delete_from_step(run, "tide_source")
    assert _content(run)[2] == {"sources", "sources/other"}


def test_nothing_outside_the_run_is_touched(tmp_path):
    project, run = _full_run(tmp_path)
    sibling = runstore.variant_path(run, "two_sigma")
    for node in ("diff", "emission", "combined", "parameters"):
        _write(sibling, node)
    files = runstore.files_root(run)  # the files folder of the run
    os.makedirs(files, exist_ok=True)
    before = _snapshot(sibling)
    runstore.index_project(project)
    runstore.delete_from_step(run, "diff")
    after = _snapshot(sibling)
    for name in before:
        np.testing.assert_array_equal(after[name], before[name])
    assert runstore.read_parameters(sibling) == {"sigma": [0.1]}
    assert os.path.isdir(files)
    # the index of the project is rewritten
    tree = runstore.open_project(project, consolidated=True)
    assert "XE" not in tree["T/e"].ds
    assert "pdf_combined" in tree["T/e__two_sigma"].ds


# --- guards: the ones of delete_run --------------------------------------------------


def test_guards_refuse_what_delete_run_refuses(tmp_path):
    project = tmp_path / "p.zarr"
    run = runstore.run_path(project, "T", "e")
    runstore.write_step(_healpix(["states"]), run, "states")
    folder = tmp_path / "folder"
    runstore.write_step(_healpix(["states"]), str(folder), "states")
    zarr.open_group(str(project), path="T/other", mode="a", zarr_format=3)
    nested = f"{run}/inner"
    runstore.write_step(_healpix(["states"]), nested, "states")
    for target, error in (
        (str(folder), "not a run of a project store"),  # a plain folder
        (str(project), "not a run of a project store"),  # the root of the store
        (f"{project}/T", "not a run written"),
        (f"{project}/T/other", "not a run written"),
        (run, "holds other runs"),
    ):
        with pytest.raises(ValueError, match=error):
            runstore.delete_from_step(target, "states")
    assert "states" in runstore.open_run(run)
    assert "states" in runstore.open_run(str(folder))  # the plain folder is intact
    assert "states" in runstore.open_run(nested)


def test_a_run_with_symbolic_links_is_refused(tmp_path):
    project = tmp_path / "p.zarr"
    run = runstore.run_path(project, "T", "e")
    runstore.write_step(_healpix(["states"]), run, "states")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep.txt").write_text("keep")
    os.symlink(outside, project / "T" / "e" / "link")
    with pytest.raises(runstore.RunStoreError, match="symbolic links"):
        runstore.delete_from_step(run, "states")
    assert (outside / "keep.txt").read_text() == "keep"
    assert "states" in runstore.open_run(run)


def test_a_run_being_deleted_by_delete_run_is_refused(tmp_path):
    project = tmp_path / "p.zarr"
    run = runstore.run_path(project, "T", "e")
    runstore.write_step(_healpix(["states"]), run, "states")
    runstore.storage.set_group_attrs(
        str(project), {runstore.DELETING_ATTR: True}, group="T/e"
    )
    with pytest.raises(runstore.RunStoreError, match="delete_run"):
        runstore.delete_from_step(run, "states")


def test_a_plain_folder_is_never_deleted_from(tmp_path):
    # as delete_run and overwrite=True: how a plain folder holds a run is not decided
    folder = tmp_path / "folder"
    runstore.write_step(_healpix(["states"]), str(folder), "states")
    before = sorted(os.listdir(folder))
    with pytest.raises(runstore.RunStoreError, match="not a run of a project store"):
        runstore.delete_from_step(str(folder), "states")
    for target in (str(folder), str(tmp_path / "missing")):
        with pytest.raises(runstore.RunStoreError, match="not decided"):
            runstore.prepare_run(target, redo_from="states")
    assert sorted(os.listdir(folder)) == before
    assert "states" in runstore.open_run(str(folder))


# --- an interrupted deletion ----------------------------------------------------------


def _stop_at(monkeypatch, name, skip=0):
    """Stop in ``runstore.<name>`` at its call number ``skip`` (0: the first call)."""
    calls = []
    original = getattr(runstore, name)

    def maybe(*args, **kwargs):
        calls.append(1)
        if len(calls) > skip:
            raise _Stopped()
        return original(*args, **kwargs)

    monkeypatch.setattr(runstore, name, maybe)
    return monkeypatch.undo


@pytest.mark.parametrize(
    "point", ["_delete_arrays", "_delete_group", "_put_group_attrs"]
)
@pytest.mark.parametrize("resume", ["same", "other"])
def test_interrupted_deletion_is_invisible_and_is_finished(
    tmp_path, monkeypatch, point, resume
):
    project, run = _full_run(tmp_path)
    runstore.index_project(project)
    # the first put of attributes is the lock: stop at the one that finishes
    undo = _stop_at(monkeypatch, point, skip=1 if point == "_put_group_attrs" else 0)
    with pytest.raises(_Stopped):
        runstore.delete_from_step(run, "tide_source")
    undo()
    # readers leave out what is being deleted
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        opened = runstore.open_run(run)
    if point == "_delete_arrays":  # everything is still stored, but marked
        assert any("not completely written" in str(w.message) for w in caught)
    assert not {"pdf_combined", "pdf_tide", "states"} & set(opened.variables)
    assert "pdf_temperature" in opened and "pdf_bathy" in opened  # upstream
    with pytest.raises(FileNotFoundError):
        runstore.read_parameters(run)
    assert "tide_method" not in runstore.read_run_attrs(run)
    assert "resampling_info" in runstore.read_run_attrs(run)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert runstore.open_source(run, "sources/tide") is None
        assert runstore.open_source(run, "sources/other") is not None
        with pytest.raises((ValueError, FileNotFoundError, OSError)):
            runstore.read_tracks(["mean"], run)
        for consolidated in (False, True):
            tree = runstore.open_project(project, consolidated=consolidated)
            node = tree["T/e"]
            assert "tracks" not in node.children
            assert "pdf_combined" not in node.ds and "states" not in node.ds
            assert "pdf_bathy" in node.ds
            assert "tide" not in node["sources"].children
    # nothing is written to a run that is being redone
    with pytest.raises(runstore.RunStoreError, match="being redone"):
        runstore.write_step(_healpix(["states"]), run, "states")
    with pytest.raises(runstore.RunStoreError, match="being redone"):
        runstore.write_parameters(run, {"sigma": [1]})
    # the next call finishes it (also with another step: both are deleted)
    step = "tide_source" if resume == "same" else "states"
    result = runstore.delete_from_step(run, step)
    assert set(result["steps"]) == GOES["tide_source"]
    _check(run, set(ORDER) - GOES["tide_source"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        runstore.open_project(project, consolidated=True)
        runstore.open_run(run)
    for node in ORDER:
        if node in GOES["tide_source"]:
            _write(run, node)
    _check(run, set(ORDER))
    assert runstore.read_parameters(run) == {"sigma": [0.1]}
    # and nothing is left to do
    assert runstore.delete_from_step(run, "tracks")["steps"] == ["tracks"]


def test_a_process_killed_during_the_deletion(tmp_path):
    import subprocess
    import sys
    import textwrap
    from pathlib import Path

    project, run = _full_run(tmp_path)
    code = textwrap.dedent(f"""
        import os
        from pangeo_fish import runstore
        def die(*args, **kwargs):
            os._exit(9)
        runstore._delete_arrays = die
        runstore.delete_from_step({run!r}, "parameters")
        """)
    script = tmp_path / "child.py"
    script.write_text(code)
    env = dict(os.environ)
    root = str(Path(__file__).resolve().parents[2])
    env["PYTHONPATH"] = os.pathsep.join(p for p in (root, env.get("PYTHONPATH")) if p)
    assert (
        subprocess.run([sys.executable, str(script)], env=env, cwd=tmp_path).returncode
        == 9
    )
    with pytest.raises(FileNotFoundError):
        runstore.read_parameters(run)
    with pytest.warns(RuntimeWarning):
        assert "states" not in runstore.open_run(run)
    runstore.prepare_run(run, redo_from="parameters")
    _check(run, set(ORDER) - GOES["parameters"])
    _write(run, "parameters")
    _write(run, "states")
    assert runstore.read_parameters(run) == {"sigma": [0.1]}


# --- prepare_run ---------------------------------------------------------------------


def test_prepare_run_redo_from(tmp_path):
    project, run = _full_run(tmp_path)
    assert runstore.prepare_run(run, redo_from="parameters") == run
    _check(run, set(ORDER) - GOES["parameters"])
    # no run yet: nothing to do; the default deletes nothing
    new = runstore.run_path(project, "T", "new")
    assert runstore.prepare_run(new, redo_from="diff") == new
    assert runstore.prepare_run(run) == run
    assert "pdf_combined" in runstore.open_run(run)


def test_prepare_run_refuses_both_options_and_unknown_steps(tmp_path):
    project, run = _full_run(tmp_path)
    with pytest.raises(ValueError, match="give one of them"):
        runstore.prepare_run(run, overwrite=True, redo_from="states")
    with pytest.raises(ValueError, match="unknown step"):
        runstore.prepare_run(run, redo_from="pdf")
    assert "states" in runstore.open_run(run)  # nothing was deleted


def test_exists_message_names_the_new_option(tmp_path):
    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    runstore.write_step(_healpix(["states"]), run, "states")
    with pytest.raises(runstore.RunExistsError, match="redo_from") as info:
        runstore.write_step(_healpix(["states"]), run, "states", reuse=False)
    assert "delete_from_step" in str(info.value)
    assert "overwrite=True" in str(info.value)


# --- what a step wrote that the table does not list ----------------------------------


def test_attributes_a_step_added_are_deleted_with_it(tmp_path):
    # the helpers put e.g. differences_std on the dataset of the emission step
    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    _write(run, "diff")
    emission = _healpix(["pdf", "initial", "final", "mask"])
    runstore.write_step(emission.assign_attrs(differences_std=0.75), run, "emission")
    result = runstore.delete_from_step(run, "emission")
    assert "differences_std" in result["attributes"]
    assert "differences_std" not in runstore.read_run_attrs(run)
    runstore.write_step(emission.assign_attrs(differences_std=1.0), run, "emission")
    assert runstore.read_run_attrs(run)["differences_std"] == 1.0


def test_variables_a_step_wrote_are_deleted_with_it(tmp_path):
    # compute_states adds ``sigma`` to the states of a multi-sigma run
    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    for node in ("diff", "emission", "combined", "parameters"):
        _write(run, node)
    states = _healpix(["states", "sigma"])
    runstore.write_step(states, run, "states")
    result = runstore.delete_from_step(run, "parameters")
    assert "sigma" in result["variables"]
    assert "sigma" not in _content(run)[0]
    runstore.write_step(states, run, "states")  # not refused
    assert "sigma" in runstore.open_run(run)


def test_a_variable_two_steps_share_stays_with_the_remaining_one(tmp_path):
    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    for node in ("diff", "emission", "combined"):
        _write(run, node)
    runstore.delete_from_step(run, "combined")
    assert {"initial", "final", "mask"} <= _content(run)[0]


def test_a_run_without_a_record_deletes_what_the_table_lists(tmp_path):
    # runs written before the record: the listed attributes go, the others stay,
    # and the result says which steps have no record
    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    _write(run, "diff")
    emission = _healpix(["pdf", "initial", "final", "mask"])
    runstore.write_step(emission.assign_attrs(differences_std=0.75), run, "emission")
    runstore.write_parameters(run, {"sigma": [0.1]})
    loc = runstore.run_location(run)
    root = zarr.open_group(loc.store, path=loc.group, mode="a")
    del root.attrs[runstore.STEP_RECORD_ATTR]
    runstore.consolidate_run(run)
    with pytest.warns(RuntimeWarning, match="emission.*without a step record"):
        result = runstore.delete_from_step(run, "emission")
    assert result["unrecorded_steps"] == ["emission"]
    assert "differences_std" in runstore.read_run_attrs(run)  # not listed: kept
    assert "pdf_temperature" not in _content(run)[0]
    with pytest.raises(runstore.RunExistsError, match="differences_std") as info:
        runstore.write_step(emission.assign_attrs(differences_std=1.0), run, "emission")
    assert "earlier version" in str(info.value) and "delete_run" in str(info.value)


# --- the order of the marks; a mark that cannot be read ------------------------------


class _StoreStopped(Exception):
    """Raised inside a store put (an exception, so that the store's event loop survives)."""


def _watch_puts(monkeypatch, key, stop_after_lock=False):
    """Record the attributes of every metadata put of ``key`` (e.g. ``T/e/zarr.json``).

    With ``stop_after_lock`` the first put that carries the redo mark is written
    and then fails, as a process killed right after it.
    """
    from zarr.storage import LocalStore

    original = LocalStore.set
    puts = []

    async def put(self, k, value, *args, **kwargs):
        await original(self, k, value, *args, **kwargs)
        if k == key:
            attrs = json.loads(value.to_bytes())["attributes"]
            puts.append(attrs)
            if stop_after_lock and runstore.REDO_ATTR in attrs:
                raise _StoreStopped()

    monkeypatch.setattr(LocalStore, "set", put)
    return puts


def test_the_lock_is_one_metadata_write(tmp_path, monkeypatch):
    # the redo mark and the list of hidden attributes are in the same put
    project, run = _full_run(tmp_path)
    puts = _watch_puts(monkeypatch, "T/e/zarr.json")
    runstore.delete_from_step(run, "parameters")
    locks = [p for p in puts if runstore.REDO_ATTR in p]
    assert locks, "the redo mark was never written"
    assert runstore.PENDING_ATTR in locks[0]
    assert "parameters" in locks[0][runstore.PENDING_ATTR]


def test_the_run_is_locked_before_anything_is_marked(tmp_path, monkeypatch):
    """A put that stops right after the lock leaves a locked run with nothing marked.

    The stop is at the store (the first metadata write of the run group that
    carries the redo mark), not in a function of the run store, so it holds
    whatever the order of the code is.
    """
    project, run = _full_run(tmp_path)
    _watch_puts(monkeypatch, "T/e/zarr.json", stop_after_lock=True)
    with pytest.raises(_StoreStopped):
        runstore.delete_from_step(run, "parameters")
    monkeypatch.undo()
    attrs = zarr.open_group(str(project), path="T/e", mode="r").attrs
    assert runstore.REDO_ATTR in attrs and "parameters" in attrs[runstore.PENDING_ATTR]
    loc = runstore.run_location(run)
    root = zarr.open_group(loc.store, path=loc.group, mode="r")
    assert not [  # no array is marked yet
        n for n in root.array_keys() if runstore.INCOMPLETE_ATTR in root[n].attrs
    ]
    with pytest.raises(runstore.RunStoreError, match="being redone"):
        runstore.write_step(
            _healpix(["pdf", "initial", "final", "mask"]), run, "combined"
        )
    with pytest.raises(FileNotFoundError):
        runstore.read_parameters(run)
    with pytest.warns(RuntimeWarning, match="being redone"):  # readers say so once
        runstore.open_run(run)
    with pytest.warns(RuntimeWarning, match="being redone"):
        runstore.open_project(project)
    runstore.delete_from_step(run, "parameters")  # finishes it
    _check(run, set(ORDER) - GOES["parameters"])
    for node in ("parameters", "states", "tracks"):
        _write(run, node)


@pytest.mark.parametrize("bad", [["nonsense"], "states", {"a": 1}, 5, [1]])
def test_an_unreadable_redo_mark_points_to_delete_run(tmp_path, bad):
    project = tmp_path / "p.zarr"
    run = runstore.run_path(project, "T", "e")
    _write(run, "diff")
    runstore.storage.set_group_attrs(
        str(project), {runstore.REDO_ATTR: bad}, group="T/e"
    )
    with pytest.raises(runstore.RunStoreError, match="delete_run"):
        runstore.delete_from_step(run, "diff")
    with pytest.raises(runstore.RunStoreError, match="delete_run"):
        runstore.write_step(_healpix(["states"]), run, "states")  # not a TypeError
    runstore.delete_run(run)  # the way out


def test_a_step_the_run_does_not_have_still_deletes_the_steps_after_it(tmp_path):
    # adding a term means combining again: what follows the missing step goes
    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    for node in ("diff", "emission", "combined", "parameters", "states"):
        _write(run, node)
    result = runstore.delete_from_step(run, "bathy")
    assert set(result["steps"]) >= {"bathy", "combined", "parameters", "states"}
    assert {"pdf_combined", "states"} <= set(result["variables"])
    arrays = _content(run)[0]
    assert "pdf_temperature" in arrays and "pdf_combined" not in arrays
    with pytest.raises(FileNotFoundError):
        runstore.read_parameters(run)


# --- messages ---------------------------------------------------------------------------


def test_a_refusal_names_the_step_and_the_call(tmp_path, monkeypatch):
    # the same content again is accepted (reuse); this is about the refusals
    for function in (runstore.write_step, runstore.write_source):
        monkeypatch.setattr(
            function, "__kwdefaults__", function.__kwdefaults__ | {"reuse": False}
        )
    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    for node in ("diff", "emission", "combined", "parameters"):
        _write(run, node)
    runstore.write_step(_healpix(["states", "sigma"]), run, "states")
    _write(run, "tide_source")
    _write(run, "tracks")

    def refused(write, step):
        with pytest.raises(runstore.RunExistsError) as info:
            write()
        text = str(info.value)
        assert f'delete_from_step(target_root, "{step}")' in text
        assert f'redo_from="{step}"' in text

    refused(lambda: _write(run, "emission"), "emission")
    refused(lambda: _write(run, "diff"), "diff")  # diff, then its attribute
    refused(
        lambda: runstore.write_step(_healpix(["sigma"]), run, "states"), "states"
    )  # a variable the table does not list
    refused(lambda: runstore.write_parameters(run, {"sigma": [9]}), "parameters")
    refused(lambda: _write(run, "tide_source"), "tide_source")
    refused(
        lambda: runstore.write_tracks(
            _track(pd.date_range("2024-01-01", periods=3)), run, reuse=False
        ),
        "tracks",
    )


def test_a_refusal_of_a_name_no_step_owns_gives_no_step(tmp_path):
    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    runstore.write_run_attrs(run, {"notes": "a"})
    with pytest.raises(runstore.RunExistsError) as info:
        runstore.write_run_attrs(run, {"notes": "b"})
    assert "This is the step" not in str(info.value)
    assert "delete_from_step" in str(info.value)  # the general advice stays


def test_the_warning_for_marked_arrays_depends_on_the_cause(tmp_path, monkeypatch):
    project, run = _full_run(tmp_path)

    def stop(*args, **kwargs):
        raise _Stopped()

    # an interrupted deletion: writing is refused, the warning says to call it again
    monkeypatch.setattr(runstore, "_delete_arrays", stop)
    with pytest.raises(_Stopped):
        runstore.delete_from_step(run, "combined")
    monkeypatch.undo()
    with pytest.warns(RuntimeWarning, match="delete_from_step") as caught:
        runstore.open_run(run)
    assert "replaces them" not in str(caught[0].message)
    runstore.delete_from_step(run, "combined")
    # an interrupted write: writing the same step again replaces them
    loc = runstore.run_location(run)
    root = zarr.open_group(loc.store, path=loc.group, mode="a")
    root["pdf_bathy"].attrs[runstore.INCOMPLETE_ATTR] = True
    runstore.consolidate_run(run)
    with pytest.warns(RuntimeWarning, match="replaces them"):
        runstore.open_run(run)


# --- the record is written with the data; it is internal; it is not trusted ------------


def test_a_write_stopped_after_its_data_still_has_its_record(tmp_path, monkeypatch):
    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    for node in ("diff", "emission", "combined", "parameters"):
        _write(run, node)
    undo = _stop_at(monkeypatch, "_put_group_attrs")  # after the arrays are complete
    with pytest.raises(_Stopped):
        runstore.write_step(_healpix(["states", "sigma"]), run, "states")
    undo()
    assert {"states", "sigma"} <= _content(run)[0]
    result = runstore.delete_from_step(run, "parameters")
    assert result["unrecorded_steps"] == []
    assert "sigma" in result["variables"]
    runstore.write_step(_healpix(["states", "sigma"]), run, "states")  # not refused


def test_readers_do_not_return_the_step_record_or_marks(tmp_path):
    project, run = _full_run(tmp_path)
    internal = {
        runstore.STEP_RECORD_ATTR,
        runstore.PENDING_ATTR,
        runstore.REDO_ATTR,
        runstore.INCOMPLETE_ATTR,
    }
    raw = runstore.storage.get_group_attrs(str(project), group="T/e")
    assert runstore.STEP_RECORD_ATTR in raw  # it is stored
    assert not internal & set(runstore.read_run_attrs(run))
    assert runstore.RUN_ATTR in raw and runstore.RUN_ATTR in runstore.read_run_attrs(
        run
    )
    assert not internal & set(runstore.open_run(run).attrs)
    assert not internal & set(runstore.open_step(run, "states").attrs)
    assert not internal & set(runstore.open_terms(run).attrs)
    tree = runstore.open_project(project)
    assert not internal & set(tree["T/e"].attrs)


@pytest.mark.parametrize(
    "name",
    [
        runstore.RUN_ATTR,
        runstore.STEP_RECORD_ATTR,
        runstore.PENDING_ATTR,
        runstore.REDO_ATTR,
        runstore.DELETING_ATTR,
        runstore.INCOMPLETE_ATTR,
        "dggs",
    ],
)
def test_reserved_attribute_names_are_refused(tmp_path, name):
    _, run1 = _full_run(tmp_path, "a")
    run2 = runstore.run_path(tmp_path / "b.zarr", "T", "e")
    _write(run2, "diff")
    before = runstore.storage.get_group_attrs(str(tmp_path / "b.zarr"), group="T/e")
    with pytest.raises(runstore.RunStoreError, match="set by the run store itself"):
        runstore.write_run_attrs(run2, {name: {"states": {"arrays": ["diff"]}}})
    assert (
        runstore.storage.get_group_attrs(str(tmp_path / "b.zarr"), group="T/e")
        == before
    )


def test_a_forged_record_cannot_delete_what_must_stay(tmp_path):
    project, run = _full_run(tmp_path)
    forged = {
        "states": {
            "attributes": [
                runstore.RUN_ATTR,
                "resampling_info",
                "experiment",
                "dggs",
                runstore.PENDING_ATTR,
            ],
            "arrays": ["diff", "XE", "pdf_temperature", "time", "cell_ids"],
        }
    }
    runstore.storage.set_group_attrs(
        str(project), {runstore.STEP_RECORD_ATTR: forged}, group="T/e"
    )
    runstore.delete_from_step(run, "states")
    attrs = runstore.storage.get_group_attrs(str(project), group="T/e")
    assert {runstore.RUN_ATTR, "resampling_info", "experiment", "dggs"} <= set(attrs)
    assert {"diff", "XE", "pdf_temperature", "time", "cell_ids"} <= _content(run)[0]
    assert "states" not in _content(run)[0]  # what the table lists goes
    runstore.delete_run(run)  # still a run


@pytest.mark.parametrize("bad", [5, {"states": 5}, {"nonsense": {"arrays": ["diff"]}}])
def test_a_corrupted_record_is_ignored_with_a_warning(tmp_path, bad):
    project, run = _full_run(tmp_path)
    runstore.storage.set_group_attrs(
        str(project), {runstore.STEP_RECORD_ATTR: bad}, group="T/e"
    )
    with pytest.warns(RuntimeWarning, match="cannot be read"):
        runstore.delete_from_step(run, "states")
    assert "states" not in _content(run)[0] and "diff" in _content(run)[0]
