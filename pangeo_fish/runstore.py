"""Layout of the outputs of a run: one group per run in one store per project.

A project (one sharing rule) has one Zarr store, a DataTree::

    <project>.zarr/
    ├── grids/<grid>/                  shared by all tags (cells, bathymetry histogram, ...)
    └── <tag>/
        └── <experiment>/              one run: every term on the same (time, cells)
            ├── diff, XE, H0, ocean_mask, pdf_temperature, pdf_bathy, pdf_acoustic,
            │   pdf_light, pdf_tide, pdf_combined, initial, final, mask, states, ...
            ├── tracks/                the decoded tracks, on the run's ``time``
            ├── model_grid/            diff, XE, H0, ocean_mask on the ocean model grid
            └── sources/<name>/        stores on another grid or period (e.g. the tide
                                       store before it is matched to the run)

The workflow functions take the run as ``target_root``: either a group of a project
store, e.g. ``"s3://bucket/shad.zarr/A19845/o15_hyb__temp"`` (the part up to and
including the first component ending in ``.zarr`` is the store, the rest the group),
or a plain folder, which then is the run's own store.

Inside the workflow the variables keep their working names (``pdf``, ``acoustic``,
...); they are renamed when written (:py:data:`STEPS`) and back when read. Runs
written by earlier versions (one store per step: ``combined.zarr``, ``states.zarr``,
``parameters.json``, ...) are still read.

Child groups other than ``tracks/`` have their own dimension names (prefixed with
the group name, e.g. ``model_grid_time``), so that a child never conflicts with the
dimensions of its run (a DataTree requires equal sizes for equal names).

Every write consolidates the metadata of the run group only, so runs can be written
by parallel jobs. :py:func:`index_project` consolidates the whole store, once, when
all runs are written (needed to open the root over plain HTTPS).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
import xarray as xr

from pangeo_fish import storage

#: Variable names in the run group, per step: ``{working name: name in the store}``.
STEPS = {
    "diff": {"diff": "diff", "XE": "XE", "H0": "H0", "ocean_mask": "ocean_mask"},
    "emission": {
        "pdf": "pdf_temperature",
        "initial": "initial",
        "final": "final",
        "mask": "mask",
    },
    "bathy": {"pdf_bathy": "pdf_bathy"},
    "acoustic": {"acoustic": "pdf_acoustic"},
    "light": {"pdf_light": "pdf_light"},
    "tide": {
        "pdf_tide": "pdf_tide",
        "tide_found": "tide_found",
        "has_likelihood": "tide_has_likelihood",
        "behav_found": "tide_behav_found",
    },
    "combined": {
        "pdf": "pdf_combined",
        "initial": "initial",
        "final": "final",
        "mask": "mask",
        "predictor_index": "predictor_index",
    },
    "states": {"states": "states"},
}

#: Store of each step in the layout of earlier versions (one store per step).
LEGACY_STORES = {
    "diff": "diff-regridded.zarr",
    "emission": "emission.zarr",
    "acoustic": "acoustic.zarr",
    "combined": "combined.zarr",
    "states": "states.zarr",
    "model_grid": "diff.zarr",
    "total": "total_pdf.zarr",
}

#: Group attributes of a run.
PARAMETERS_ATTR = "parameters"
RESAMPLING_ATTR = "resampling_info"
EXPERIMENT_ATTR = "experiment"

_ID_PART = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


@dataclass(frozen=True)
class RunLocation:
    """Where a run is: a Zarr store and a group in it (``None`` = the store root)."""

    store: str
    group: str | None

    @property
    def path(self):
        return self.store if not self.group else f"{self.store}/{self.group}"


def run_location(target_root) -> RunLocation:
    """Split ``target_root`` into the project store and the run group.

    The store ends at the first path component ending in ``.zarr``. Without such
    a component, ``target_root`` is the run's own store.
    """
    path = str(target_root).rstrip("/")
    scheme, sep, rest = path.rpartition("://")
    prefix = f"{scheme}{sep}" if sep else ""
    parts = rest.split("/")
    for i, part in enumerate(parts):
        if part.endswith(".zarr"):
            group = "/".join(parts[i + 1 :]) or None
            return RunLocation(prefix + "/".join(parts[: i + 1]), group)
    return RunLocation(path, None)


def experiment_id(grid, evidence, variant=None):
    """Return the id of an experiment: ``<grid>__<evidence>[__<variant>]``.

    Each part is letters, digits, ``.``, ``_`` or ``-`` (no ``__``, no ``/``). The
    settings themselves go to the ``experiment`` attribute of the run, not the id.
    """
    parts = [grid, evidence] + ([variant] if variant else [])
    for part in parts:
        if not _ID_PART.match(str(part)) or "__" in str(part):
            raise ValueError(f"invalid experiment id part: {part!r}")
    return "__".join(str(part) for part in parts)


def run_path(project_store, tag, experiment):
    """Return ``<project_store>/<tag>/<experiment>``, the ``target_root`` of a run."""
    store = str(project_store).rstrip("/")
    if not store.endswith(".zarr"):
        raise ValueError("the project store must end with '.zarr'")
    for part in (tag, experiment):
        if not part or "/" in str(part):
            raise ValueError(f"invalid path component: {part!r}")
    return f"{store}/{tag}/{experiment}"


def variant_path(target_root, variant):
    """Return the run next to ``target_root`` with ``__<variant>`` added to its id.

    For a refit or a hand-picked sigma of the same run, e.g.
    ``.../A19845/o15_hyb__temp`` -> ``.../A19845/o15_hyb__temp__two_sigma``. The
    variant is a sibling group, not a child of the run, so the runs of a project
    stay flat. A plain folder gets a sibling folder the same way.
    """
    variant = str(variant).strip("/")
    if not _ID_PART.match(variant) or "__" in variant:
        raise ValueError(f"invalid variant: {variant!r}")
    return f"{str(target_root).rstrip('/')}__{variant}"


def files_root(target_root):
    """Folder for the non-Zarr files of a run (HTML, figures, videos).

    ``<project>.zarr/<tag>/<experiment>`` gives ``<project>-files/<tag>/<experiment>``;
    a plain folder is its own files folder.
    """
    loc = run_location(target_root)
    if loc.store.endswith(".zarr") and loc.group:
        return f"{loc.store[: -len('.zarr')]}-files/{loc.group}"
    return loc.path


def _group(loc, child=None):
    parts = [p for p in (loc.group, child) if p]
    return "/".join(parts) or None


def _child_group(name):
    if not name or name.startswith("/") or name in ("tracks",):
        raise ValueError(f"invalid child group name: {name!r}")
    return name


def _group_exists(loc, group, storage_options):
    import zarr

    try:
        with _quiet_zarr():
            zarr.open_group(
                storage.zarr_store(loc.store, storage_options, read_only=True),
                path=group or "",
                mode="r",
            )
    except (FileNotFoundError, zarr.errors.GroupNotFoundError, KeyError):
        return False
    return True


def _open_group_dataset(loc, group, storage_options):
    store, group = storage.group_as_root(loc.store, group)
    with _quiet_zarr():
        return xr.open_dataset(
            store,
            engine="zarr",
            group=group,
            chunks={},
            storage_options=storage_options,
            inline_array=True,
            # internal reads, also of groups being written (not consolidated yet)
            consolidated=False,
        )


def _check_same_coords(existing, ds):
    """The new variables must be on the run's time, cells and grid."""
    for name in ("time", "cell_ids", "zuniq"):
        if name in existing.coords and name in ds.coords:
            a, b = existing[name].values, ds[name].values
            if a.shape != b.shape or not np.array_equal(a, b):
                raise ValueError(
                    f"the {name!r} of the new variables differ from the run's: write"
                    " them to another experiment, or as a source"
                    " (pangeo_fish.runstore.write_source)"
                )
    old, new = _grid_description(existing), _grid_description(ds)
    if old is not None and new is not None and old != new:
        raise ValueError(
            f"the grid of the new variables ({new}) differs from the run's ({old}):"
            " the terms of a run must be computed on the same grid and ellipsoid"
        )


def _grid_description(ds):
    """Level, indexing scheme and canonical ellipsoid of a HEALPix dataset (or ``None``)."""
    from pangeo_fish.dggs import canonical_ellipsoid, grid_attrs

    if "cell_ids" in ds.coords:
        attrs = grid_attrs(ds)
        if attrs is None:
            return None
        return {k: attrs[k] for k in ("level", "indexing_scheme", "ellipsoid")}
    if "zuniq" in ds.coords:
        return {"ellipsoid": canonical_ellipsoid(ds["zuniq"].attrs.get("ellipsoid"))}
    return None


#: The variable that tells whether a step was written (store names).
PRIMARY = {
    "diff": "diff",
    "emission": "pdf_temperature",
    "bathy": "pdf_bathy",
    "acoustic": "pdf_acoustic",
    "light": "pdf_light",
    "tide": "pdf_tide",
    "combined": "pdf_combined",
    "states": "states",
}

#: The evidence flag a step writes for its own term (working names, read by
#: :py:func:`pangeo_fish.pdf.combine_emission_pdf`). Flags of other terms in the
#: dataset of a step (e.g. inferred from NaN when the terms were combined) are
#: not stored: they belong to the step of their term.
STEP_FLAGS = {
    "emission": "has_pdf",
    "acoustic": "has_acoustic",
    "bathy": "has_pdf_bathy",
    "light": "has_pdf_light",
    "tide": "has_pdf_tide",
}

#: Child group where :py:func:`write_step` and :py:func:`write_source` write the
#: new data before the old data are deleted.
STAGING = "_staging"


def _evidence_flags(ds):
    return [n for n in ds.variables if str(n).startswith("has_")]


def _step_flags(ds, step):
    """Keep only the evidence flag of the step's own term."""
    own = STEP_FLAGS.get(step)
    return ds.drop_vars([n for n in _evidence_flags(ds) if n != own])


def _delete_arrays(loc, group, names, storage_options):
    import zarr

    if not names:
        return
    with _quiet_zarr():
        root = zarr.open_group(
            storage.zarr_store(loc.store, storage_options), path=group or "", mode="a"
        )
        existing = set(root.array_keys())
        for name in names:
            if name in existing:
                del root[name]


def _delete_group(loc, group, storage_options):
    import zarr

    parent, _, name = group.rpartition("/")
    if not _group_exists(loc, group, storage_options):
        return
    with _quiet_zarr():
        root = zarr.open_group(
            storage.zarr_store(loc.store, storage_options), path=parent, mode="a"
        )
        del root[name]


def _ensure_group(loc, group, storage_options):
    """Create the group (and its parents) if needed, without deleting anything.

    A plain folder used as ``target_root`` becomes a Zarr group in place: the
    files already in it (e.g. the stores and JSON files of an earlier version)
    stay where they are.
    """
    import zarr

    if _group_exists(loc, group, storage_options):
        return
    with _quiet_zarr():
        store = storage.zarr_store(loc.store, storage_options)
        parts = (group or "").split("/") if group else []
        for i in range(len(parts) + 1):
            zarr.open_group(
                store, path="/".join(parts[:i]), mode="a", zarr_format=storage.ZARR_FORMAT
            )


def _quiet_zarr():
    """See :py:func:`pangeo_fish.storage.quiet_legacy_entries`."""
    return storage.quiet_legacy_entries()


class RunBusyError(RuntimeError):
    """The run has a write in progress, or an interrupted one (see :py:func:`recover_run`)."""


class RunWriteError(RuntimeError):
    """A write failed after the old data were deleted; :py:func:`recover_run` finishes it."""


def _staging_entries(loc, run_group, storage_options):
    import zarr

    parent = _group(RunLocation(loc.store, run_group), STAGING)
    if not _group_exists(loc, parent, storage_options):
        return []
    with _quiet_zarr():
        g = zarr.open_group(
            storage.zarr_store(loc.store, storage_options, read_only=True),
            path=parent,
            mode="r",
            use_consolidated=False,
        )
        return sorted(f"{parent}/{name}" for name in g.group_keys())


def _busy_message(target, entries):
    return (
        f"the run {target} has a write in progress or an interrupted one"
        f" ({', '.join(entries)}): wait for it to end, or call"
        " pangeo_fish.runstore.recover_run() to finish it (if its new data were"
        " complete) or discard it (if not; the old data are then intact)"
    )


def _begin_write(loc, run_group, storage_options, marker):
    """Take the run for this write: a staging group of its own, which is also the lock.

    Refuses (:py:class:`RunBusyError`) if another staging group exists, whether
    another write is running or an earlier one was interrupted: nothing of it is
    deleted.
    """
    import uuid

    target = "/".join(p for p in (loc.store, run_group) if p)
    if entries := _staging_entries(loc, run_group, storage_options):
        raise RunBusyError(_busy_message(target, entries))
    entry = f"{_group(RunLocation(loc.store, run_group), STAGING)}/{uuid.uuid4().hex[:12]}"
    _ensure_group(loc, entry, storage_options)
    storage.set_group_attrs(
        loc.store, marker | {"complete": False}, group=entry, storage_options=storage_options
    )
    others = [e for e in _staging_entries(loc, run_group, storage_options) if e != entry]
    if others:  # another writer started at the same time: both back off
        _end_write(loc, run_group, entry, storage_options)
        raise RunBusyError(_busy_message(target, others))
    return entry


def _end_write(loc, run_group, entry, storage_options):
    _delete_group(loc, entry, storage_options)
    parent = _group(RunLocation(loc.store, run_group), STAGING)
    if not _staging_entries(loc, run_group, storage_options):
        _delete_group(loc, parent, storage_options)


def _stage(loc, entry, data, storage_options, time_chunk):
    """Write the new data of a write to ``<entry>/data``, with ``staging_`` dimensions.

    The own dimension names keep the project openable as a DataTree while a
    staging group exists.
    """
    data = _prefixed(data, "staging")
    writer = (
        storage.write_healpix_zarr
        if storage.grid_kind(data) is not None
        else storage.write_plain_zarr
    )
    writer(
        data,
        loc.store,
        group=f"{entry}/data",
        storage_options=storage_options,
        mode="w",
        time_chunk=time_chunk,
        consolidated=False,
    )


def _finish_write(loc, entry, storage_options):
    """Swap a complete staging group in: delete the old data, copy the new ones.

    Returns the attributes written to the target group.
    """
    marker = storage.get_group_attrs(loc.store, group=entry, storage_options=storage_options)
    target = marker["target"] or None
    kind = marker["kind"]
    kept = (
        storage.get_group_attrs(loc.store, group=target, storage_options=storage_options)
        if kind == "step"
        else {}
    )
    if kind == "step":
        _delete_arrays(loc, target, marker.get("delete", []), storage_options)
        if marker.get("reset"):
            # decoded from the previous computation (and maybe on its time)
            _delete_group(loc, _group(RunLocation(loc.store, target), "tracks"), storage_options)
    else:
        _delete_group(loc, target, storage_options)
    written_attrs = {}
    data_group = f"{entry}/data"
    if _group_exists(loc, data_group, storage_options):
        staged = _unprefixed(
            _open_group_dataset(loc, data_group, storage_options), "staging"
        )
        writer = (
            storage.write_healpix_zarr
            if storage.grid_kind(staged) is not None
            else storage.write_plain_zarr
        )
        written = writer(
            staged,
            loc.store,
            group=target,
            storage_options=storage_options,
            mode="a" if kind == "step" else "w",
            time_chunk=marker.get("time_chunk"),
            consolidated=False,
        )
        written_attrs.update(written.attrs)
        staged.close()
    if kind == "step":
        restore = {k: v for k, v in kept.items() if k not in written_attrs}
        storage.set_group_attrs(
            loc.store, restore, group=target, storage_options=storage_options
        )
    return written_attrs


def recover_run(target_root, *, storage_options=None):
    """Finish or discard the interrupted writes of a run.

    A write first puts its new data in a staging group of the run
    (``_staging/<id>``); if it stops before the swap, the run refuses further
    writes (:py:class:`RunBusyError`). For each staging group: if its new data
    were complete (the old data may already be deleted), the swap is finished;
    otherwise the staging group is discarded (the old data were not touched).
    Run it only when no other write to the run is in progress.

    Returns
    -------
    dict
        ``{"finished": [...], "discarded": [...]}``: the staging groups handled.
    """
    loc = run_location(target_root)
    group = _group(loc)
    done = {"finished": [], "discarded": []}
    for entry in _staging_entries(loc, group, storage_options):
        marker = storage.get_group_attrs(
            loc.store, group=entry, storage_options=storage_options
        )
        if marker.get("complete"):
            _finish_write(loc, entry, storage_options)
            done["finished"].append(entry)
        else:
            done["discarded"].append(entry)
        _end_write(loc, group, entry, storage_options)
    consolidate_run(target_root, storage_options=storage_options)
    return done


def _warn_if_interrupted(loc, group, storage_options):
    import warnings

    if entries := _staging_entries(loc, group, storage_options):
        warnings.warn(
            _busy_message("/".join(p for p in (loc.store, group) if p), entries),
            RuntimeWarning,
            stacklevel=3,
        )


def _check_names_free(loc, group, names, stored, storage_options):
    """Refuse to write an array over an entry that is not an array of the group.

    In a plain folder used as ``target_root``, a file or folder of the user may
    have the name of an array (``states``, ``time``, ...).
    """
    import fsspec

    base = "/".join(p for p in (str(loc.store).rstrip("/"), group) if p)
    fs, root = fsspec.core.url_to_fs(base, **(storage_options or {}))
    taken = [
        name
        for name in names
        if name not in stored and fs.exists(f"{root.rstrip('/')}/{name}")
    ]
    if taken:
        raise ValueError(
            f"{base} already has entries named {taken} that are not arrays of the run:"
            " move them, or use another target_root"
        )


def write_step(
    ds,
    target_root,
    step,
    *,
    storage_options=None,
    time_chunk=None,
    reset=False,
):
    """Write the variables of one workflow step to the run group.

    The variables are renamed as in :py:data:`STEPS` (variables not listed there
    keep their name). The first step creates the group (in a plain folder, in
    place: nothing in the folder is deleted); the next ones add their variables,
    which must be on the same ``time``, cells and grid (level, ellipsoid). Writing a
    step again replaces its variables (a new dtype or chunking is fine). The
    attributes and child groups of the run (``model_grid``, ``sources``,
    ``tracks``) are kept. The run group's metadata is consolidated.

    The dataset may be read lazily from the run itself (e.g. ``open_terms`` ->
    ``normalize_pdf``): the variables that replace stored ones are first written
    to the child group ``_staging``, and the old arrays are deleted only once that
    write has succeeded. If it fails, the run is left as it was.

    Only the evidence flag of the step's own term (:py:data:`STEP_FLAGS`) is
    stored; it replaces the stored one, and a stored flag the new dataset does
    not have is deleted.

    Parameters
    ----------
    ds : xarray.Dataset or xarray.DataArray
        HEALPix dataset with the working names of the step.
    target_root : str
        The run (see :py:func:`run_location`).
    step : str
        One of the keys of :py:data:`STEPS`.
    storage_options : dict, optional
    time_chunk : int, optional
        Time steps per storage chunk; default ``pangeo_fish.storage.DEFAULT_TIME_CHUNK`` (1).
    reset : bool, default: False
        Replace all the variables and coordinates of the run group and delete its
        ``tracks`` (its attributes, ``model_grid`` and ``sources`` stay), e.g. when
        the run is recomputed with other settings that change its ``time`` or cells.

    Returns
    -------
    xarray.Dataset
        The dataset as written (store names, lazy).
    """
    if step not in STEPS:
        raise ValueError(f"unknown step {step!r}; one of {sorted(STEPS)}")
    if isinstance(ds, xr.DataArray):
        ds = ds.to_dataset()
    names = {k: v for k, v in STEPS[step].items() if k in ds.variables and k != v}
    ds = _step_flags(ds.rename(names), step)
    if isinstance(ds.attrs.get("sources"), (list, tuple)):
        # the terms combined, by their names in the store (``pdf`` -> ``pdf_temperature``)
        store_names = {v: k for k, v in TERMS.items()}
        ds = ds.assign_attrs(
            sources=[store_names.get(str(n), str(n)) for n in ds.attrs["sources"]]
        )
    loc = run_location(target_root)
    group = _group(loc)
    exists = _group_exists(loc, group, storage_options)
    stored = _array_names(loc, group, storage_options) if exists else []
    # before anything is created: a plain folder may hold entries of the user
    _check_names_free(loc, group, list(ds.variables), stored, storage_options)
    _ensure_group(loc, group, storage_options)
    # xarray replaces the group attributes: keep those of the run
    kept_attrs = storage.get_group_attrs(
        loc.store, group=group, storage_options=storage_options
    )
    flag = STEP_FLAGS.get(step)
    if reset:
        replaced, delete = list(ds.data_vars), stored
    else:
        coords = set()
        if stored:
            existing = _open_group_dataset(loc, group, storage_options)
            _check_same_coords(existing, ds)
            coords = set(existing.coords)
            existing.close()
        replaced = [n for n in ds.data_vars if n in stored and n not in coords]
        delete = list(replaced)
        if flag is not None and flag in stored:
            delete.append(flag)  # replaced by the new flag, or stale
    new = [n for n in ds.data_vars if n not in replaced]
    # the own flag is written with the staged data when it replaces a stored one
    stage_flag = flag is not None and flag in ds.coords and flag in delete
    entry = _begin_write(
        loc,
        group,
        storage_options,
        {
            "kind": "step",
            "step": step,
            "target": group or "",
            "delete": delete,
            "reset": bool(reset),
            "time_chunk": time_chunk,
        },
    )
    created = []
    written_attrs = {}
    try:
        if replaced or stage_flag:
            # 1. the replacing variables to the staging group: computed while the
            #    old arrays (which lazy variables may read) still exist
            if replaced:
                to_stage = ds[replaced]
            else:
                to_stage = ds[[]].assign_coords(
                    {c: ds[c] for c in ("time", "cell_ids", "zuniq") if c in ds.coords}
                )
            if stage_flag:
                to_stage = to_stage.assign_coords({flag: ds[flag]})
            _stage(loc, entry, to_stage, storage_options, time_chunk)
        if new:
            # 2. the new variables, still before anything is deleted
            new_ds = ds[new]
            if stage_flag and flag in new_ds.coords:
                new_ds = new_ds.drop_vars(flag)
            created = [n for n in new if n not in stored]
            written = storage.write_healpix_zarr(
                new_ds,
                loc.store,
                group=group,
                storage_options=storage_options,
                mode="a",
                time_chunk=time_chunk,
                consolidated=False,
            )
            written_attrs.update(written.attrs)
    except BaseException:
        _delete_arrays(loc, group, created, storage_options)
        _end_write(loc, group, entry, storage_options)
        consolidate_run(target_root, storage_options=storage_options)
        raise
    # 3. the new data are complete: swap them in (resumable by recover_run)
    storage.set_group_attrs(
        loc.store, {"complete": True}, group=entry, storage_options=storage_options
    )
    try:
        written_attrs.update(_finish_write(loc, entry, storage_options))
    except BaseException as error:
        consolidate_run(target_root, storage_options=storage_options)
        raise RunWriteError(
            f"writing the step {step!r} to {target_root} failed after its staging"
            f" was complete; the new data are kept in {loc.store}/{entry}: call"
            " pangeo_fish.runstore.recover_run() to finish the write"
        ) from error
    _end_write(loc, group, entry, storage_options)
    kept = {k: v for k, v in kept_attrs.items() if k not in written_attrs}
    storage.set_group_attrs(loc.store, kept, group=group, storage_options=storage_options)
    consolidate_run(target_root, storage_options=storage_options)
    return open_run(target_root, storage_options=storage_options)[list(ds.data_vars)]


def _array_names(loc, group, storage_options):
    import zarr

    with _quiet_zarr():
        root = zarr.open_group(
            storage.zarr_store(loc.store, storage_options, read_only=True),
            path=group or "",
            mode="r",
            use_consolidated=False,
        )
        return list(root.array_keys())


def _has_arrays(loc, group, storage_options):
    return bool(_array_names(loc, group, storage_options))


def open_step(target_root, step, *, storage_options=None, chunks=None):
    """Open the variables of one step of a run, with their working names.

    Reads the run group; for runs of earlier versions, the store of the step
    (:py:data:`LEGACY_STORES`). Returns ``None`` if the step was not written
    (its variable in :py:data:`PRIMARY` is absent).
    The coordinates and the HEALPix grid attributes come with the variables.
    """
    if step not in STEPS:
        raise ValueError(f"unknown step {step!r}; one of {sorted(STEPS)}")
    loc = run_location(target_root)
    group = _group(loc)
    if _group_exists(loc, group, storage_options):
        _warn_if_interrupted(loc, group, storage_options)
        run = storage.open_healpix_zarr(
            loc.store, group=group, storage_options=storage_options, chunks=chunks
        )
        wanted = {v: k for k, v in STEPS[step].items() if v in run.data_vars}
        if PRIMARY[step] in run.data_vars:
            return run[list(wanted)].rename(
                {v: k for v, k in wanted.items() if v != k}
            )
    legacy = LEGACY_STORES.get(step)
    if legacy is not None and _group_exists(
        RunLocation(f"{loc.path}/{legacy}", None), None, storage_options
    ):
        return storage.open_healpix_zarr(
            f"{loc.path}/{legacy}", storage_options=storage_options, chunks=chunks
        )
    return None


#: Emission terms of a run: ``{name in the store: working name}``.
TERMS = {
    "pdf_temperature": "pdf",
    "pdf_bathy": "pdf_bathy",
    "pdf_acoustic": "acoustic",
    "pdf_light": "pdf_light",
    "pdf_tide": "pdf_tide",
    "initial": "initial",
    "final": "final",
    "mask": "mask",
}


def open_terms(target_root, *, storage_options=None, chunks=None):
    """Open the emission terms of a run side by side, with their working names.

    ``pdf`` (temperature), ``pdf_bathy``, ``acoustic``, ``pdf_light``,
    ``pdf_tide``, any other ``pdf_<name>`` term written to the run (e.g.
    ``pdf_wave``; not ``pdf_combined``), and ``initial``, ``final``, ``mask``:
    the input of :py:func:`pangeo_fish.helpers.normalize_pdf`, which multiplies
    the terms (pass ``excluded_pdf`` to leave some out). The evidence flags
    ``has_<term>`` written by the steps come along as coordinates. For runs of
    earlier versions, ``total_pdf.zarr``.
    """
    loc = run_location(target_root)
    group = _group(loc)
    if _group_exists(loc, group, storage_options):
        _warn_if_interrupted(loc, group, storage_options)
        run = storage.open_healpix_zarr(
            loc.store, group=group, storage_options=storage_options, chunks=chunks
        )
        names = {k: v for k, v in TERMS.items() if k in run.data_vars}
        for name in run.data_vars:  # terms of a study (e.g. pdf_wave)
            if str(name).startswith("pdf_") and name != "pdf_combined":
                names.setdefault(name, name)
        if any(k.startswith("pdf_") for k in names):
            terms = run[list(names)].rename({k: v for k, v in names.items() if k != v})
            terms.attrs["sources"] = [v for k, v in names.items() if k.startswith("pdf_")]
            return terms
    legacy = f"{loc.path}/{LEGACY_STORES['total']}"
    if _group_exists(RunLocation(legacy, None), None, storage_options):
        return storage.open_healpix_zarr(
            legacy, storage_options=storage_options, chunks=chunks
        )
    return None


def open_run(target_root, *, storage_options=None, chunks=None):
    """Open the run group as one dataset (store names), without its child groups."""
    loc = run_location(target_root)
    _warn_if_interrupted(loc, _group(loc), storage_options)
    return storage.open_healpix_zarr(
        loc.store, group=_group(loc), storage_options=storage_options, chunks=chunks
    )


def _dim_prefix(name):
    """``model_grid`` -> ``model_grid``, ``sources/tide`` -> ``tide``."""
    return name.rstrip("/").split("/")[-1]


def _prefixed(ds, name):
    # rename the dimensions and their coordinate variables (e.g. ``time``)
    return ds.rename({dim: f"{name}_{dim}" for dim in ds.dims})


def _unprefixed(ds, name):
    prefix = f"{name}_"
    return ds.rename(
        {dim: dim[len(prefix) :] for dim in ds.dims if dim.startswith(prefix)}
    )


def write_source(
    ds,
    target_root,
    name,
    *,
    storage_options=None,
    time_chunk=None,
    step=None,
):
    """Write a dataset on another grid or period as the child group ``<name>`` of the run.

    Its dimensions are renamed ``<last part of name>_<dim>`` (``model_grid_time``,
    ``tide_cells`` for ``sources/tide``),
    so that the child does not conflict with the run's dimensions. HEALPix
    datasets get the DGGS metadata. Used for ``model_grid`` (the temperature
    difference on the ocean model grid) and ``sources/tide``. With ``step``, a
    HEALPix dataset is written by blocks of ``step`` time steps (to bound memory).
    """
    loc = run_location(target_root)
    group = _group(loc, _child_group(name))
    prefix = _dim_prefix(name)
    if isinstance(ds, xr.DataArray):
        ds = ds.to_dataset()
    ds = _prefixed(ds, prefix)
    _ensure_group(loc, _group(loc), storage_options)

    def write_to(data, path):
        if step is not None and storage.grid_kind(data) is not None:
            # large stores: write by blocks of ``step`` time steps
            prepared = storage.with_dggs_metadata(data)
            cells = prepared.attrs["dggs"]["spatial_dimension"]
            storage.write_time_blocks(
                prepared.chunk({cells: -1}),
                loc.store,
                step=step,
                group=path,
                storage_options=storage_options,
                time_dim=f"{prefix}_time",
                time_chunk=time_chunk,
            )
            storage.set_group_attrs(
                loc.store, prepared.attrs, group=path, storage_options=storage_options
            )
            return prepared
        writer = (
            storage.write_healpix_zarr
            if storage.grid_kind(data) is not None
            else storage.write_plain_zarr
        )
        return writer(
            data,
            loc.store,
            group=path,
            storage_options=storage_options,
            time_chunk=time_chunk,
            consolidated=False,
        )

    run_group = _group(loc)
    entry = _begin_write(
        loc,
        run_group,
        storage_options,
        {"kind": "source", "source": name, "target": group, "time_chunk": time_chunk},
    )
    if not _group_exists(loc, group, storage_options):
        try:
            written = write_to(ds, group)
        except BaseException:
            _delete_group(loc, group, storage_options)  # no partial child left
            _end_write(loc, run_group, entry, storage_options)
            consolidate_run(target_root, storage_options=storage_options)
            raise
    else:
        # the child is replaced: the new data go to the staging group first (they
        # may be read lazily from the child itself), then the child is swapped
        try:
            _stage(loc, entry, ds, storage_options, time_chunk)
        except BaseException:
            _end_write(loc, run_group, entry, storage_options)
            consolidate_run(target_root, storage_options=storage_options)
            raise
        storage.set_group_attrs(
            loc.store, {"complete": True}, group=entry, storage_options=storage_options
        )
        try:
            _finish_write(loc, entry, storage_options)
        except BaseException as error:
            consolidate_run(target_root, storage_options=storage_options)
            raise RunWriteError(
                f"writing {name!r} to {target_root} failed after its staging was"
                f" complete; the new data are kept in {loc.store}/{entry}: call"
                " pangeo_fish.runstore.recover_run() to finish the write"
            ) from error
        written = None
    _end_write(loc, run_group, entry, storage_options)
    consolidate_run(target_root, storage_options=storage_options)
    if written is None:
        written = _prefixed(
            open_source(target_root, name, storage_options=storage_options), prefix
        )
    return written


def open_source(target_root, name, *, storage_options=None, chunks=None, legacy=None):
    """Open the child group ``<name>`` of a run with its original dimension names.

    ``legacy`` names the store of earlier versions to read instead when the
    child group does not exist (e.g. ``"diff.zarr"``). Returns ``None`` if
    neither exists.
    """
    loc = run_location(target_root)
    group = _group(loc, _child_group(name))
    prefix = _dim_prefix(name)
    if _group_exists(loc, group, storage_options):
        ds = storage.open_healpix_zarr(
            loc.store, group=group, storage_options=storage_options
        )
        ds = _unprefixed(ds, prefix)
    elif legacy is not None and _group_exists(
        RunLocation(f"{loc.path}/{legacy}", None), None, storage_options
    ):
        ds = storage.open_healpix_zarr(
            f"{loc.path}/{legacy}", storage_options=storage_options
        )
    else:
        return None
    if chunks:
        ds = ds.chunk({dim: size for dim, size in chunks.items() if dim in ds.dims})
    return ds


def write_run_attrs(target_root, attrs, *, storage_options=None):
    """Add attributes to the run group (e.g. ``parameters``, ``experiment``)."""
    loc = run_location(target_root)
    storage.set_group_attrs(
        loc.store, attrs, group=_group(loc), storage_options=storage_options
    )
    consolidate_run(target_root, storage_options=storage_options)


def read_run_attrs(target_root, *, storage_options=None):
    """Return the attributes of the run group (an empty dict if it does not exist)."""
    loc = run_location(target_root)
    return storage.get_group_attrs(
        loc.store, group=_group(loc), storage_options=storage_options
    )


def _read_legacy_json(target_root, name, storage_options):
    import fsspec

    path = f"{run_location(target_root).path}/{name}"
    try:
        with fsspec.open(path, mode="r", **(storage_options or {})) as f:
            return json.load(f)
    except FileNotFoundError:
        return None


def write_parameters(target_root, parameters, *, storage_options=None):
    """Store the fitted parameters as the ``parameters`` attribute of the run."""
    write_run_attrs(
        target_root, {PARAMETERS_ATTR: parameters}, storage_options=storage_options
    )


def read_parameters(target_root, *, storage_options=None):
    """The fitted parameters of a run (``parameters.json`` for earlier versions)."""
    params = read_run_attrs(target_root, storage_options=storage_options).get(
        PARAMETERS_ATTR
    )
    if params is None:
        params = _read_legacy_json(target_root, "parameters.json", storage_options)
    if params is None:
        raise FileNotFoundError(
            f"{target_root} has no parameters (attribute {PARAMETERS_ATTR!r} or"
            " parameters.json): run optimize_pdf or create_parameters first"
        )
    return params


def write_resampling_info(target_root, info, *, storage_options=None):
    """Store the ``resampling_info`` of :py:func:`pangeo_fish.helpers.regrid_dataset_hpresample`."""
    write_run_attrs(target_root, {RESAMPLING_ATTR: info}, storage_options=storage_options)


def read_resampling_info(target_root, *, storage_options=None):
    """The ``resampling_info`` of a run (``resampling_info.json`` for earlier versions)."""
    info = read_run_attrs(target_root, storage_options=storage_options).get(
        RESAMPLING_ATTR
    )
    if info is None:
        info = _read_legacy_json(target_root, "resampling_info.json", storage_options)
    return info


#: Dimension of a track whose times are not all times of the run.
TRACK_TIME = "track_time"


def _track_dataset(traj, time):
    """The track as a dataset: on the run's ``time`` when it fits, else on ``track_time``.

    A DataTree requires a dimension name to have one size in a group and its
    children, so a track is put on ``time`` only if all its times are times of
    the run (it is then reindexed to the run's times, NaN where no position).
    """
    from pangeo_fish.tracks import to_dataframe

    df = to_dataframe(traj.df)
    df.index.name = "time"
    df.index = df.index.tz_localize(None) if df.index.tz is not None else df.index
    ds = xr.Dataset.from_dataframe(df)
    ds = ds.drop_vars(_evidence_flags(ds))  # flags of the terms, not of a track
    if time is not None and pd.Index(ds["time"].values).isin(time).all():
        ds = ds.reindex(time=time)
    else:
        ds = ds.rename({"time": TRACK_TIME})
    for name, units in (("longitude", "degrees_east"), ("latitude", "degrees_north")):
        if name in ds:
            ds[name].attrs.setdefault("units", units)
    return ds


def _run_time(loc, storage_options):
    """The ``time`` of the run, or ``None`` if the run has no variables on time yet."""
    group = _group(loc)
    if not _group_exists(loc, group, storage_options) or "time" not in _array_names(
        loc, group, storage_options
    ):
        return None
    run = _open_group_dataset(loc, group, storage_options)
    try:
        return run["time"].values
    finally:
        run.close()


def write_tracks(trajectories, target_root, *, storage_options=None):
    """Write decoded tracks to ``tracks/<name>`` of the run.

    Each track (``mean``, ``mode``, ``viterbi_healpix``, ...) is one group with
    ``longitude``, ``latitude`` and the other columns of the track. A track whose
    times are all times of the run is written on the run's ``time`` (NaN where it
    has no position), so a viewer can show it with the maps; otherwise (or if the
    run has no ``time`` yet) on its own dimension ``track_time``, so that the
    project still opens as a DataTree.
    """
    loc = run_location(target_root)
    time = _run_time(loc, storage_options)
    for traj in getattr(trajectories, "trajectories", [trajectories]):
        ds = _track_dataset(traj, time)
        storage.write_plain_zarr(
            ds,
            loc.store,
            group=_group(loc, f"tracks/{traj.id}"),
            storage_options=storage_options,
            consolidated=False,
        )
    consolidate_run(target_root, storage_options=storage_options)


def read_tracks(names, target_root, *, storage_options=None):
    """Read tracks as a ``movingpandas.TrajectoryCollection``.

    Reads ``tracks/<name>`` of the run; for runs of earlier versions, the parquet
    files ``<name>.parquet``.
    """
    import movingpandas as mpd

    from pangeo_fish.io import read_trajectories

    loc = run_location(target_root)
    tracks = []
    for name in names:
        group = _group(loc, f"tracks/{name}")
        if not _group_exists(loc, group, storage_options):
            return read_trajectories(
                names, loc.path, storage_options=storage_options, format="parquet"
            )
        track = _open_group_dataset(loc, group, storage_options)
        if TRACK_TIME in track.dims:
            track = track.rename({TRACK_TIME: "time"})
        df = (
            track.to_dataframe()
            .dropna(subset=["longitude", "latitude"])
        )
        tracks.append(mpd.Trajectory(df, name, x="longitude", y="latitude"))
    return mpd.TrajectoryCollection(tracks)


def _child_groups(loc, group, storage_options):
    """All the groups under ``group``, listed from the store (not from the
    consolidated metadata, which may be stale while groups are rewritten)."""
    import zarr

    store = storage.zarr_store(loc.store, storage_options, read_only=True)
    found = []

    def walk(path):
        g = zarr.open_group(store, path=path, mode="r", use_consolidated=False)
        for name in sorted(g.group_keys()):
            child = f"{path}/{name}" if path else name
            try:
                sub = zarr.open_group(store, path=child, mode="r", use_consolidated=False)
            except Exception:
                continue
            if sub.metadata.zarr_format != storage.ZARR_FORMAT:
                continue  # e.g. a store of an earlier version next to the run
            found.append(child)
            walk(child)

    with _quiet_zarr():
        walk(group or "")
    return found


def consolidate_run(target_root, *, storage_options=None):
    """Consolidate the metadata of the run group and of each of its child groups.

    Each child (``tracks/<name>``, ``model_grid``, ``sources/tide``) gets its own
    consolidated metadata too, so it opens alone without a warning.
    """
    loc = run_location(target_root)
    group = _group(loc)
    for child in sorted(_child_groups(loc, group, storage_options), reverse=True):
        storage.consolidate(loc.store, group=child, storage_options=storage_options)
    storage.consolidate(loc.store, group=group, storage_options=storage_options)


def index_project(project_store, *, storage_options=None):
    """Consolidate the metadata of the whole project store, once all runs are written.

    Needed to open the root over plain HTTPS (no listing) or to open the whole
    tree fast. Rerun it after a run is added or rewritten: until then, a reader of
    the root's consolidated metadata sees the previous state. Readers of one run
    group are not affected (each run group has its own consolidated metadata).
    Do not run it from parallel jobs.
    """
    storage.consolidate(project_store, storage_options=storage_options)


def open_project(project_store, *, storage_options=None, consolidated=False):
    """Open the project store as an :py:class:`xarray.DataTree` (lazy).

    ``consolidated=False`` (default) lists the store; use ``True`` over plain
    HTTPS (needs :py:func:`index_project`). Zarr may still use the consolidated
    metadata of a group that has it, so rerun :py:func:`index_project` after
    runs are added to be sure the tree is complete.
    """
    return xr.open_datatree(
        project_store,
        engine="zarr",
        chunks={},
        storage_options=storage_options,
        consolidated=consolidated,
    )
