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

A run is only added to: a step, child group, track or attribute the run already
has is refused (:py:class:`RunExistsError`), so stored results are never replaced
in place. A recomputation goes to a new run (another experiment id, or
:py:func:`variant_path`), or the run is deleted first with :py:func:`delete_run`
(in a notebook: :py:func:`prepare_run` with ``overwrite=True``). What a write
creates is marked incomplete (:py:data:`INCOMPLETE_ATTR`) until it is written;
readers leave out what an interrupted write left, and the next write of the same
name replaces it.

Every write consolidates the metadata of the run group only, so different runs
can be written by parallel jobs; one run is written by one job at a time.
:py:func:`index_project` consolidates the whole store, once, when all runs are
written (needed to open the root over plain HTTPS).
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

#: Attribute of a run group: the group is a run written by this module
#: (:py:func:`delete_run` deletes nothing else).
RUN_ATTR = "pangeo_fish_run"

#: Attribute of an array, or of a child group, while it is being written. It is
#: removed once the write is complete: an array or group that still has it was
#: left by an interrupted write. Readers leave it out (with a warning) and the
#: next write of the same name deletes it first.
INCOMPLETE_ATTR = "pangeo_fish_incomplete"

#: Variables written by more than one step (``emission`` and ``combined``). A
#: step may write them again with the same values (they are then not
#: rewritten); other values are refused like any stored variable.
SHARED = ("initial", "final", "mask")

#: Coordinates every step of a run shares (checked by :py:func:`_check_same_coords`).
_GRID_COORDS = ("time", "cell_ids", "zuniq")


class RunExistsError(ValueError):
    """The run already has the variables, child group, track or attribute written.

    Runs are only added to: a result is never replaced in place. Write the
    recomputation to a new run (another experiment id, or
    :py:func:`variant_path`), or delete the run first (:py:func:`delete_run`,
    or :py:func:`prepare_run` with ``overwrite=True``).
    """


def _exists_message(what, target_root):
    return (
        f"{target_root} already has {what}: a run is only added to, its results are"
        " never replaced. Write the new results to a new run (another experiment"
        " id, or pangeo_fish.runstore.variant_path), or delete this run first with"
        " pangeo_fish.runstore.delete_run(target_root) (in a notebook:"
        " runstore.prepare_run(target_root, overwrite=True) in the first cells)"
    )


def _evidence_flags(ds):
    return [n for n in ds.variables if str(n).startswith("has_")]


def _step_flags(ds, step):
    """Keep only the evidence flag of the step's own term."""
    own = STEP_FLAGS.get(step)
    return ds.drop_vars([n for n in _evidence_flags(ds) if n != own])


def _open_zarr_group(loc, group, storage_options, mode="r"):
    import zarr

    return zarr.open_group(
        storage.zarr_store(loc.store, storage_options, read_only=mode == "r"),
        path=group or "",
        mode=mode,
        use_consolidated=False,
    )


def _delete_arrays(loc, group, names, storage_options):
    if not names:
        return
    with _quiet_zarr():
        root = _open_zarr_group(loc, group, storage_options, mode="a")
        existing = set(root.array_keys())
        for name in names:
            if name in existing:
                del root[name]


def _delete_group(loc, group, storage_options):
    parent, _, name = group.rpartition("/")
    if not _group_exists(loc, group, storage_options):
        return
    with _quiet_zarr():
        root = _open_zarr_group(loc, parent, storage_options, mode="a")
        del root[name]


def _ensure_group(loc, group, storage_options, *, run=False):
    """Create the group (and its parents) if needed, without deleting anything.

    A plain folder used as ``target_root`` becomes a Zarr group in place: the
    files already in it (e.g. the stores and JSON files of an earlier version)
    stay where they are. With ``run=True`` the group is marked as a run
    (:py:data:`RUN_ATTR`).
    """
    import zarr

    if not _group_exists(loc, group, storage_options):
        with _quiet_zarr():
            store = storage.zarr_store(loc.store, storage_options)
            parts = (group or "").split("/") if group else []
            for i in range(len(parts) + 1):
                zarr.open_group(
                    store,
                    path="/".join(parts[:i]),
                    mode="a",
                    zarr_format=storage.ZARR_FORMAT,
                )
    if run and RUN_ATTR not in storage.get_group_attrs(
        loc.store, group=group, storage_options=storage_options
    ):
        storage.set_group_attrs(
            loc.store, {RUN_ATTR: {"layout": 1}}, group=group, storage_options=storage_options
        )


def _quiet_zarr():
    """See :py:func:`pangeo_fish.storage.quiet_legacy_entries`."""
    return storage.quiet_legacy_entries()


def _incomplete_arrays(loc, group, storage_options):
    """The arrays of the group left by an interrupted write."""
    with _quiet_zarr():
        root = _open_zarr_group(loc, group, storage_options)
        return [
            name
            for name in root.array_keys()
            if INCOMPLETE_ATTR in root[name].attrs
        ]


def _group_incomplete(loc, group, storage_options):
    return INCOMPLETE_ATTR in storage.get_group_attrs(
        loc.store, group=group, storage_options=storage_options
    )


def _mark_complete(loc, group, names, storage_options):
    """Remove :py:data:`INCOMPLETE_ATTR` from the arrays (or, without names, the group)."""
    with _quiet_zarr():
        root = _open_zarr_group(loc, group, storage_options, mode="a")
        targets = [root[name] for name in names] if names is not None else [root]
        for target in targets:
            if INCOMPLETE_ATTR in target.attrs:
                del target.attrs[INCOMPLETE_ATTR]


def _without_incomplete(ds, where):
    """Leave out the variables of ``ds`` left by an interrupted write (warns)."""
    import warnings

    bad = [n for n, v in ds.variables.items() if INCOMPLETE_ATTR in v.attrs]
    if not bad:
        return ds
    warnings.warn(
        f"{where}: {sorted(map(str, bad))} were not completely written (an"
        " interrupted write) and are left out; writing the same step again"
        " replaces them",
        RuntimeWarning,
        stacklevel=3,
    )
    return ds.drop_vars(bad)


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


def _same_values(a, b):
    """Whether two variables hold the same values (NaN equal to NaN; loads them)."""
    return a.dims == b.dims and a.shape == b.shape and a.variable.equals(b.variable)


def write_step(ds, target_root, step, *, storage_options=None, time_chunk=None):
    """Add the variables of one workflow step to the run group.

    The variables are renamed as in :py:data:`STEPS` (variables not listed there
    keep their name). The first step creates the group (in a plain folder, in
    place: nothing in the folder is deleted); the next ones add their variables,
    which must be on the same ``time``, cells and grid (level, indexing scheme,
    ellipsoid). The attributes and child groups of the run are kept, and the
    run group's metadata is consolidated.

    A run is only added to: a variable the run already has is refused
    (:py:class:`RunExistsError`), nothing is written then. Write a recomputation
    to a new run, or delete the run first (:py:func:`delete_run`,
    :py:func:`prepare_run` with ``overwrite=True``). Exceptions: ``initial``,
    ``final`` and ``mask`` (:py:data:`SHARED`, written by ``emission`` and
    ``combined``) and the coordinates may come again with the same values; they
    are then not rewritten. Since nothing stored is changed, the dataset may be
    read lazily from the run itself (e.g. ``open_terms`` -> ``normalize_pdf``).

    Each new array is marked (:py:data:`INCOMPLETE_ATTR`) until the write is
    complete. If the write fails, the arrays it created are deleted; if the
    process is killed, the marked arrays stay, readers leave them out (with a
    warning) and the next write of the same step replaces them.

    Only the evidence flag of the step's own term (:py:data:`STEP_FLAGS`) is
    stored.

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

    Returns
    -------
    xarray.Dataset
        The variables of the step as stored (store names, lazy).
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
    step_vars = list(ds.data_vars)
    loc = run_location(target_root)
    group = _group(loc)
    exists = _group_exists(loc, group, storage_options)
    stored = _array_names(loc, group, storage_options) if exists else []
    leftovers = _incomplete_arrays(loc, group, storage_options) if exists else []
    complete = [n for n in stored if n not in leftovers]
    # before anything is created: a plain folder may hold entries of the user
    _check_names_free(loc, group, list(ds.variables), stored, storage_options)
    same = []  # stored with the same values: not rewritten
    if complete:
        existing = _open_group_dataset(loc, group, storage_options)
        existing = existing.drop_vars([n for n in leftovers if n in existing.variables])
        try:
            _check_same_coords(existing, ds)
            taken = []
            for name in ds.variables:
                if name not in complete:
                    continue
                if name in _GRID_COORDS or (
                    (name in ds.coords or name in SHARED)
                    and name in existing.variables
                    and _same_values(existing[name], ds[name])
                ):
                    same.append(name)
                else:
                    taken.append(name)
        finally:
            existing.close()
        if taken:
            raise RunExistsError(_exists_message(f"the variables {taken}", target_root))
    # the grid coordinates already stored stay in the dataset (to prepare its
    # metadata and chunks) but are not written again
    keep = [n for n in same if n in _GRID_COORDS or n in ds.dims]
    to_write = ds.drop_vars([n for n in same if n not in keep])
    created = [n for n in to_write.variables if n not in keep]
    if not created:
        return open_run(target_root, storage_options=storage_options)[step_vars]
    _ensure_group(loc, group, storage_options, run=True)
    replaced = [n for n in to_write.variables if n in leftovers]
    if replaced:
        import warnings

        warnings.warn(
            f"{target_root}: {sorted(map(str, replaced))} were left by an interrupted"
            " write; they are replaced",
            RuntimeWarning,
            stacklevel=2,
        )
        _delete_arrays(loc, group, replaced, storage_options)
    # xarray replaces the group attributes: keep those of the run
    kept_attrs = storage.get_group_attrs(
        loc.store, group=group, storage_options=storage_options
    )
    try:
        written_attrs = _write_arrays(
            loc, group, to_write, keep, time_chunk, storage_options
        )
    except BaseException:
        _delete_arrays(loc, group, created, storage_options)
        storage.set_group_attrs(
            loc.store, kept_attrs, group=group, storage_options=storage_options
        )
        consolidate_run(target_root, storage_options=storage_options)
        raise
    _mark_complete(loc, group, created, storage_options)
    _restore_run_attrs(loc, group, kept_attrs, written_attrs, storage_options)
    consolidate_run(target_root, storage_options=storage_options)
    return open_run(target_root, storage_options=storage_options)[step_vars]


#: Group attributes of a run that the attributes of a step never replace.
_RUN_LEVEL_ATTRS = (RUN_ATTR, PARAMETERS_ATTR, RESAMPLING_ATTR, EXPERIMENT_ATTR)


def _restore_run_attrs(loc, group, kept, written, storage_options):
    restore = {
        k: v for k, v in kept.items() if k not in written or k in _RUN_LEVEL_ATTRS
    }
    storage.set_group_attrs(loc.store, restore, group=group, storage_options=storage_options)


def _write_arrays(loc, group, ds, skip, time_chunk, storage_options):
    """Write the variables of ``ds`` but ``skip`` as new arrays, each marked incomplete.

    ``skip``: grid coordinates already stored with the same values; a HEALPix
    dataset needs them to prepare its metadata and chunks, so they are dropped
    only when written.
    """
    def marked(data):
        data = data.copy(deep=False)
        for name in data.variables:
            if name not in skip:
                data[name].attrs[INCOMPLETE_ATTR] = True
        return data

    if storage.grid_kind(ds) is None:
        prepared = storage.write_plain_zarr(
            marked(ds).drop_vars(skip),
            loc.store,
            group=group,
            storage_options=storage_options,
            mode="a",
            time_chunk=time_chunk,
            consolidated=False,
        )
        return dict(prepared.attrs)
    # marked after the preparation, which sets the attributes of the grid coordinates
    prepared = marked(storage.prepare_dggs_zarr(ds, time_chunk=time_chunk))
    with _quiet_zarr():
        prepared.drop_vars(skip).to_zarr(
            loc.store,
            group=group,
            mode="a",
            storage_options=storage_options,
            zarr_format=storage.ZARR_FORMAT,
            consolidated=False,
        )
    storage.set_group_attrs(
        loc.store, prepared.attrs, group=group, storage_options=storage_options
    )
    return dict(prepared.attrs)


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
        run = _open_run_group(loc, group, storage_options, chunks, target_root)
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
        run = _open_run_group(loc, group, storage_options, chunks, target_root)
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
    """Open the run group as one dataset (store names), without its child groups.

    Arrays left by an interrupted write (:py:data:`INCOMPLETE_ATTR`) are left
    out, with a warning.
    """
    loc = run_location(target_root)
    return _open_run_group(loc, _group(loc), storage_options, chunks, target_root)


def _open_run_group(loc, group, storage_options, chunks, where):
    run = storage.open_healpix_zarr(
        loc.store, group=group, storage_options=storage_options, chunks=chunks
    )
    return _without_incomplete(run, where)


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

    A child group the run already has is refused (:py:class:`RunExistsError`),
    as in :py:func:`write_step`. The child is marked incomplete until it is
    written; a failed write deletes it, and one left by a killed process is
    replaced by the next write.
    """
    loc = run_location(target_root)
    group = _group(loc, _child_group(name))
    prefix = _dim_prefix(name)
    if isinstance(ds, xr.DataArray):
        ds = ds.to_dataset()
    ds = _prefixed(ds, prefix)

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

    _check_child_free(loc, group, f"the child group {name!r}", target_root, storage_options)
    _ensure_group(loc, _group(loc), storage_options, run=True)
    written = _write_child(loc, group, ds, write_to, target_root, storage_options)
    consolidate_run(target_root, storage_options=storage_options)
    written.attrs.pop(INCOMPLETE_ATTR, None)
    return written


def _check_child_free(loc, group, what, target_root, storage_options):
    """Refuse a child group the run already has (complete), or an entry of the user.

    A child left by an interrupted write is accepted: :py:func:`_write_child`
    replaces it.
    """
    import fsspec

    if _group_exists(loc, group, storage_options):
        if not _group_incomplete(loc, group, storage_options):
            raise RunExistsError(_exists_message(what, target_root))
        return
    # in a plain folder, a file or folder of the user may have the child's name
    fs, root = fsspec.core.url_to_fs(str(loc.store).rstrip("/"), **(storage_options or {}))
    parts = group.split("/")
    for i in range(len(parts)):
        path = "/".join(parts[: i + 1])
        if fs.exists(f"{root.rstrip('/')}/{path}") and not _group_exists(
            loc, path, storage_options
        ):
            raise ValueError(
                f"{loc.store}/{path} exists and is not a group of the run: move it,"
                " or use another target_root"
            )


def _write_child(loc, group, ds, write_to, target_root, storage_options):
    """Write ``ds`` as the new child group ``group``, marked incomplete until written."""
    import warnings

    if _group_exists(loc, group, storage_options):  # left by an interrupted write
        warnings.warn(
            f"{loc.store}/{group} was left by an interrupted write; it is replaced",
            RuntimeWarning,
            stacklevel=3,
        )
        _delete_group(loc, group, storage_options)
    ds = ds.assign_attrs({INCOMPLETE_ATTR: True})
    try:
        written = write_to(ds, group)
    except BaseException:
        _delete_group(loc, group, storage_options)  # no partial child left
        consolidate_run(target_root, storage_options=storage_options)
        raise
    _mark_complete(loc, group, None, storage_options)
    return written


def open_source(target_root, name, *, storage_options=None, chunks=None, legacy=None):
    """Open the child group ``<name>`` of a run with its original dimension names.

    ``legacy`` names the store of earlier versions to read instead when the
    child group does not exist (e.g. ``"diff.zarr"``). Returns ``None`` if
    neither exists, or (with a warning) if the child was left by an interrupted
    write.
    """
    import warnings

    loc = run_location(target_root)
    group = _group(loc, _child_group(name))
    prefix = _dim_prefix(name)
    if _group_exists(loc, group, storage_options):
        if _group_incomplete(loc, group, storage_options):
            warnings.warn(
                f"{target_root}: {name!r} was not completely written (an interrupted"
                " write); writing it again replaces it",
                RuntimeWarning,
                stacklevel=2,
            )
            return None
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
    """Add attributes to the run group (e.g. ``parameters``, ``experiment``).

    An attribute the run already has may be written again with the same value
    (nothing changes); another value is refused (:py:class:`RunExistsError`).
    """
    loc = run_location(target_root)
    group = _group(loc)
    attrs = storage._json_safe(attrs)
    stored = storage.get_group_attrs(loc.store, group=group, storage_options=storage_options)
    taken = [k for k, v in attrs.items() if k in stored and stored[k] != v]
    if taken:
        raise RunExistsError(
            _exists_message(f"the attributes {taken} with other values", target_root)
        )
    new = {k: v for k, v in attrs.items() if k not in stored}
    if not new:
        return
    _ensure_group(loc, group, storage_options, run=True)
    storage.set_group_attrs(loc.store, new, group=group, storage_options=storage_options)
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

    A track the run already has is refused (:py:class:`RunExistsError`), before
    any track is written.
    """
    loc = run_location(target_root)
    tracks = list(getattr(trajectories, "trajectories", [trajectories]))
    groups = [_group(loc, f"tracks/{traj.id}") for traj in tracks]
    for traj, group in zip(tracks, groups):
        _check_child_free(loc, group, f"the track {traj.id!r}", target_root, storage_options)
    _ensure_group(loc, _group(loc), storage_options, run=True)
    time = _run_time(loc, storage_options)

    def write_to(data, path):
        return storage.write_plain_zarr(
            data, loc.store, group=path, storage_options=storage_options, consolidated=False
        )

    for traj, group in zip(tracks, groups):
        _write_child(loc, group, _track_dataset(traj, time), write_to, target_root, storage_options)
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
        if _group_incomplete(loc, group, storage_options):
            raise ValueError(
                f"the track {name!r} of {target_root} was not completely written (an"
                " interrupted write): decode the tracks again"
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
    runs are added to be sure the tree is complete. Arrays and child groups left
    by an interrupted write (:py:data:`INCOMPLETE_ATTR`) are left out, with a
    warning.
    """
    import warnings

    tree = xr.open_datatree(
        project_store,
        engine="zarr",
        chunks={},
        storage_options=storage_options,
        consolidated=consolidated,
    )
    bad_groups = [n.path for n in tree.subtree if INCOMPLETE_ATTR in n.attrs]
    bad_vars = {
        n.path: [k for k, v in n.variables.items() if INCOMPLETE_ATTR in v.attrs]
        for n in tree.subtree
    }
    bad_vars = {p: v for p, v in bad_vars.items() if v}
    if not bad_groups and not bad_vars:
        return tree
    warnings.warn(
        f"{project_store}: left out what an interrupted write left"
        f" (groups {bad_groups}, arrays {bad_vars}); writing it again replaces it",
        RuntimeWarning,
        stacklevel=2,
    )

    def dropped(path):
        return any(path == g or path.startswith(f"{g}/") for g in bad_groups)

    nodes = {}
    for node in tree.subtree:
        if dropped(node.path):
            continue
        ds = node.to_dataset(inherit=False)
        nodes[node.path] = ds.drop_vars(
            [v for v in bad_vars.get(node.path, []) if v in ds.variables]
        )
    # an empty parent of a group left out (e.g. ``tracks``) goes too
    for group in bad_groups:
        parent = group.rpartition("/")[0]
        while parent and parent in nodes and not nodes[parent].variables and not any(
            p.startswith(f"{parent}/") for p in nodes
        ):
            del nodes[parent]
            parent = parent.rpartition("/")[0]
    return xr.DataTree.from_dict(nodes)


def _is_run(loc, group, storage_options):
    return RUN_ATTR in storage.get_group_attrs(
        loc.store, group=group, storage_options=storage_options
    )


def delete_run(target_root, *, storage_options=None):
    """Delete a run of a project store: its group, with its arrays and child groups.

    The only way the results of a run are deleted. Refuses (``ValueError``)
    anything else: the root of a store or a plain folder (``target_root``
    without a group in a ``.zarr`` store), a group that is not a run written by
    :py:mod:`pangeo_fish.runstore`, or a group with other runs inside. The
    sibling runs (e.g. the variants ``<experiment>__<variant>``), the tag group
    and the project root are not touched, and neither is the files folder of the
    run (:py:func:`files_root`). Do not delete a run while it is written.

    Raises ``FileNotFoundError`` if the run does not exist.
    """
    loc = run_location(target_root)
    group = _group(loc)
    if not group:
        raise ValueError(
            f"{target_root} is not a run of a project store"
            " (<project>.zarr/<tag>/<experiment>): delete_run deletes only such"
            " runs, never a store or a folder"
        )
    if not _group_exists(loc, group, storage_options):
        raise FileNotFoundError(f"no run at {target_root}")
    if not _is_run(loc, group, storage_options):
        raise ValueError(
            f"{target_root} is not a run written by pangeo_fish.runstore (no"
            f" {RUN_ATTR!r} attribute): not deleted"
        )
    inner = [
        child
        for child in _child_groups(loc, group, storage_options)
        if _is_run(loc, child, storage_options)
    ]
    if inner:
        raise ValueError(f"{target_root} holds other runs ({inner}): not deleted")
    parent, _, name = group.rpartition("/")
    with _quiet_zarr():
        root = _open_zarr_group(loc, parent, storage_options, mode="a")
        del root[name]
    # the consolidated metadata of the parents (index_project) must not list it
    for ancestor in _ancestors(parent):
        meta = _consolidated_entries(loc, ancestor, storage_options)
        if meta is not None and any(
            k == _relative(group, ancestor) or k.startswith(f"{_relative(group, ancestor)}/")
            for k in meta
        ):
            storage.consolidate(loc.store, group=ancestor or None, storage_options=storage_options)


def _ancestors(group):
    """``"a/b"`` -> ``["a/b", "a", ""]``."""
    parts = group.split("/") if group else []
    return ["/".join(parts[:i]) for i in range(len(parts), -1, -1)]


def _relative(group, ancestor):
    return group[len(ancestor) + 1 :] if ancestor else group


def _consolidated_entries(loc, group, storage_options):
    """The names in the consolidated metadata of a group (``None`` if it has none)."""
    import fsspec

    path = "/".join(p for p in (str(loc.store).rstrip("/"), group) if p) + "/zarr.json"
    try:
        with fsspec.open(path, mode="r", **(storage_options or {})) as f:
            meta = json.load(f)
    except FileNotFoundError:
        return None
    consolidated = meta.get("consolidated_metadata")
    return None if consolidated is None else consolidated.get("metadata", {})


def prepare_run(target_root, *, overwrite=False, storage_options=None):
    """Return ``target_root``; with ``overwrite=True``, delete the run first if it exists.

    For the first cells of a notebook that is run from the top again: a run is
    only added to (:py:func:`write_step` refuses a variable the run already has),
    so a recomputation either goes to a new run or deletes the old one with
    ``overwrite=True`` (:py:func:`delete_run`, with its guards). With
    ``overwrite=False`` (default) nothing is deleted, so a notebook resumed in
    the middle reads what is stored.
    """
    if overwrite:
        loc = run_location(target_root)
        if not loc.group or _group_exists(loc, loc.group, storage_options):
            delete_run(target_root, storage_options=storage_options)
    return target_root
