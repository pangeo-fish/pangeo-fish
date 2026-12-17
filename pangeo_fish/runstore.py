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
(in a notebook: :py:func:`prepare_run` with ``overwrite=True``), or only one step
of it and the steps that depend on it are deleted with :py:func:`delete_from_step`
(in a notebook: ``prepare_run(..., redo_from="<step>")``; the table
:py:data:`REDO_DEPENDENCIES` says what each step owns). What a write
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
import os
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
import xarray as xr

from pangeo_fish import storage
from pangeo_fish.pdf import is_stored_only

#: The variables of a mixed-level leaf set that go with its ``zuniq`` coordinate
#: (:py:func:`pangeo_fish.mixed.read_leaf_set`): the share of each leaf that is
#: water, and the pairs of leaves joined by water (on the dimension
#: ``water_contacts``). A run on a uniform grid has none of them.
_LEAF_SET_VARIABLES = {
    "wet_fraction": "wet_fraction",
    "water_contact_from": "water_contact_from",
    "water_contact_to": "water_contact_to",
}

#: The variables of the tag's own record in a run (:py:func:`write_tag_record`).
TAG_RECORD_VARIABLES = ("tag_time", "tag_temperature", "tag_depth")

#: Steps without a grid: their variables are not on the run's time and cells.
GRIDLESS_STEPS = ("tag_record",)

#: Variable names in the run group, per step: ``{working name: name in the store}``.
STEPS = {
    "diff": {"diff": "diff", "XE": "XE", "H0": "H0", "ocean_mask": "ocean_mask"},
    "emission": {
        "pdf": "pdf_temperature",
        "initial": "initial",
        "final": "final",
        "mask": "mask",
        **_LEAF_SET_VARIABLES,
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
        **_LEAF_SET_VARIABLES,
    },
    "states": {"states": "states", "states_density": "states_density"},
    # the tag's own record, on its own dimension ``tag_time`` (no grid):
    # :py:func:`write_tag_record`
    "tag_record": {name: name for name in TAG_RECORD_VARIABLES},
    # other tide methods stored next to ``pdf_tide``, ``pdf_tide_<method>`` (their
    # names are not fixed): :py:func:`write_tide_variant`
    "tide_variants": {},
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
            # "p.zarr//T/e/" and "p.zarr/T/e" are the same group
            group = "/".join(p for p in parts[i + 1 :] if p) or None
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


def _check_same_coords(existing, ds, target_root=None):
    """The new variables must be on the run's time, cells and grid."""
    for name in ("time", "cell_ids", "zuniq"):
        if name in existing.coords and name in ds.coords:
            a, b = existing[name].values, ds[name].values
            if a.shape != b.shape or not np.array_equal(a, b):
                raise RunStoreError(
                    f"the {name!r} of the new variables differ from the run's: write"
                    " them to another experiment, or as a source"
                    " (pangeo_fish.runstore.write_source)"
                )
    old, new = _grid_description(existing), _grid_description(ds)
    if old is not None and new is not None and old != new:
        raise RunStoreError(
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
    "tag_record": "tag_temperature",
    "tide_variants": None,  # the names of its variables are not fixed
}

#: The evidence flag a step writes for its own term (working names, read by
#: :py:func:`pangeo_fish.pdf.combine_emission_pdf`). Flags of other terms in the
#: dataset of a step (e.g. inferred from NaN when the terms were combined) are
#: not stored: they belong to the step of their term.
STEP_FLAGS = {
    "emission": "has_pdf_temperature",
    "acoustic": "has_pdf_acoustic",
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
SHARED = ("initial", "final", "mask", *_LEAF_SET_VARIABLES)

#: Coordinates every step of a run shares (checked by :py:func:`_check_same_coords`;
#: :py:data:`pangeo_fish.storage.PADDING` goes with ``cell_ids``).
_GRID_COORDS = ("time", "cell_ids", "zuniq", storage.PADDING)


class RunStoreError(ValueError):
    """The run store refused a write (or a deletion); nothing was written or deleted.

    The workflow helpers let it through: a notebook must not go on as if the
    result had been saved.
    """


class RunExistsError(RunStoreError):
    """The run already has the variables, child group, track or attribute written.

    Runs are only added to: a result is never replaced in place. Write the
    recomputation to a new run (another experiment id, or
    :py:func:`variant_path`), or delete the run first (:py:func:`delete_run`,
    or :py:func:`prepare_run` with ``overwrite=True``).
    """


def _exists_message(what, target_root, steps=(), earlier=False):
    """The refusal of a write; ``steps``: the step that owns ``what`` (named in the call to make)."""
    if steps:
        step = steps[0]
        call = (
            f"This is the step {step!r}: to write it again, delete it and the steps"
            f" that depend on it with pangeo_fish.runstore.delete_from_step(target_root,"
            f' "{step}") (in a notebook: runstore.prepare_run(target_root,'
            f' redo_from="{step}") in the first cells). Or '
        )
        return _exists_message(what, target_root).replace(
            "Write the new", call + "write the new", 1
        )
    if earlier:
        return _exists_message(what, target_root) + (
            ". This run was written by an earlier version (it has no step record),"
            " so what a step wrote cannot be found by step: delete the run with"
            " pangeo_fish.runstore.delete_run(target_root) (in a notebook:"
            " prepare_run(target_root, overwrite=True)) and write it again"
        )
    return (
        f"{target_root} already has {what}: a run is only added to, its results are"
        " never replaced. Write the new results to a new run (another experiment"
        " id, or pangeo_fish.runstore.variant_path), or delete this run first with"
        " pangeo_fish.runstore.delete_run(target_root) (in a notebook:"
        " runstore.prepare_run(target_root, overwrite=True) in the first cells),"
        " or delete only this step and what depends on it with"
        " pangeo_fish.runstore.delete_from_step(target_root, step) (in a notebook:"
        " runstore.prepare_run(target_root, redo_from=step))"
    )


def _step_record(loc, group, storage_options):
    """The step record of the run group (``{}`` if it has none)."""
    return _run_attrs(loc, group, storage_options).get(STEP_RECORD_ATTR)


def _owners(kind, names, record, arrays=None):
    """The steps of :py:data:`REDO_DEPENDENCIES` that own ``names`` (``kind``: variables or attributes).

    With ``arrays`` (the arrays of the run), a step counts for variables only if
    it was written. The first one is the step to delete to free the names.
    """
    names = {str(n) for n in names}
    record = record or {}
    found = []
    for node, spec in REDO_DEPENDENCIES.items():
        recorded = _recorded(record, node, "arrays" if kind == "variables" else kind)
        if not names & (set(spec[kind]) | recorded):
            continue
        if kind == "variables" and arrays is not None:
            if PRIMARY.get(node) not in arrays and not recorded:
                continue
        found.append(node)
    return found


def _group_owners(group_name):
    """The steps that own the child group ``group_name`` (relative to the run)."""
    return [
        node
        for node, spec in REDO_DEPENDENCIES.items()
        if any(
            group_name == g or group_name.startswith(f"{g}/") for g in spec["groups"]
        )
    ]


def _evidence_flags(ds):
    return [n for n in ds.variables if str(n).startswith("has_")]


def _step_flags(ds, step):
    """Keep only the evidence flag of the step's own term."""
    own = STEP_FLAGS.get(step)
    if step == "tide_variants":  # the flag of each variant, ``has_pdf_tide_<method>``
        keep = {f"has_{n}" for n in ds.variables}
        return ds.drop_vars([n for n in _evidence_flags(ds) if n not in keep])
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
                try:
                    zarr.open_group(
                        store,
                        path="/".join(parts[:i]),
                        mode="a",
                        zarr_format=storage.ZARR_FORMAT,
                    )
                except zarr.errors.ContainsGroupError:
                    # another job created the same (empty) parent group
                    # between the check and the creation: nothing to do
                    pass
    if run and RUN_ATTR not in storage.get_group_attrs(
        loc.store, group=group, storage_options=storage_options
    ):
        storage.set_group_attrs(
            loc.store,
            {RUN_ATTR: {"layout": 1}},
            group=group,
            storage_options=storage_options,
        )


def _quiet_zarr():
    """See :py:func:`pangeo_fish.storage.quiet_legacy_entries`."""
    return storage.quiet_legacy_entries()


def _incomplete_arrays(loc, group, storage_options):
    """The arrays of the group left by an interrupted write."""
    with _quiet_zarr():
        root = _open_zarr_group(loc, group, storage_options)
        return [
            name for name in root.array_keys() if INCOMPLETE_ATTR in root[name].attrs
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


def _without_incomplete(ds, where, redoing=False):
    """Leave out the variables of ``ds`` left by an interrupted write (warns).

    ``redoing``: the run is being deleted from a step (:py:data:`REDO_ATTR`).
    """
    import warnings

    bad = [n for n, v in ds.variables.items() if INCOMPLETE_ATTR in v.attrs]
    if redoing and not bad:
        warnings.warn(
            f"{where}: this run is being redone: a deletion of steps stopped. Call"
            " pangeo_fish.runstore.delete_from_step(target_root, step) again to"
            " finish it; what it deletes is still shown until then",
            RuntimeWarning,
            stacklevel=3,
        )
    if not bad:
        return ds
    if redoing:
        advice = (
            "they are being deleted (a deletion of steps stopped): call"
            " pangeo_fish.runstore.delete_from_step(target_root, step) again to"
            " finish it; nothing can be written to the run before"
        )
    else:
        advice = "writing the same step again replaces them"
    warnings.warn(
        f"{where}: {sorted(map(str, bad))} were not completely written (an"
        f" interrupted write) and are left out; {advice}",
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
        raise RunStoreError(
            f"{base} already has entries named {taken} that are not arrays of the run:"
            " move them, or use another target_root"
        )


def _same_values(a, b):
    """Whether two variables hold the same values (NaN equal to NaN; loads them)."""
    return a.dims == b.dims and a.shape == b.shape and a.variable.equals(b.variable)


def _same_dtype(a, b):
    """Whether two variables have the same dtype (times: any resolution, the writer stores nanoseconds; strings: any kind)."""
    kind_a, kind_b = a.dtype.kind, b.dtype.kind
    if kind_a in "OUST" and kind_b in "OUST":
        return True  # strings: object, fixed width or StringDType, whichever the reader gives
    return a.dtype == b.dtype or (kind_a == kind_b and kind_a in "mM")


def _attrs_differ(stored, new):
    """Whether two variable attribute dicts differ (JSON values; internal marks left out)."""
    marks = (INCOMPLETE_ATTR, PENDING_ATTR)
    a = storage._json_safe({k: v for k, v in dict(stored).items() if k not in marks})
    b = storage._json_safe({k: v for k, v in dict(new).items() if k not in marks})
    return not _same_json(a, b)


def write_step(
    ds, target_root, step, *, storage_options=None, time_chunk=None, reuse=True
):
    """Add the variables of one workflow step to the run group.

    The variables are renamed as in :py:data:`STEPS` (variables not listed there
    keep their name). The first step creates the group (in a plain folder, in
    place: nothing in the folder is deleted); the next ones add their variables,
    which must be on the same ``time``, cells and grid (level, indexing scheme,
    ellipsoid). The attributes and child groups of the run are kept, and the
    run group's metadata is consolidated.

    A run is only added to: a variable the run already has is refused
    (:py:class:`RunExistsError`), nothing is written then, unless it is the
    same (``reuse=True``, the default): if every variable of the step is stored
    and complete, with the same values, dtype and attributes, and the attributes
    of the run that the step owns (``sources`` of ``combined``, ...) have the
    values the run holds (a reuse never adds one), nothing is written or
    recorded and the stored variables are returned, so that running a notebook
    again with unchanged settings reuses the stored results. Variables or
    attributes stored with other content are refused, and named in the message.
    ``reuse=False`` refuses every variable the run already has. Write a recomputation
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
    reuse : bool, default True
        Accept a step already stored with the same values and attributes (see above).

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
    gridless = step in GRIDLESS_STEPS
    if not gridless:
        _check_step_coords(ds, target_root)
    if step == "tide" and "pdf_tide" in ds:
        # the method of the term the HMM uses, on the variable
        ds = ds.copy(deep=False)
        found = {
            k: ds.attrs[k]
            for k in ("tide_method", "tide_methods_stored")
            if k in ds.attrs
        }
        attrs = found | dict(ds["pdf_tide"].attrs)
        attrs.pop("stored_only", None)  # the term the HMM uses is never stored only
        ds["pdf_tide"].attrs = attrs
    ds = _provenance_on_variables(ds)
    step_vars = list(ds.data_vars)
    loc = run_location(target_root)
    group = _group(loc)
    exists = _group_exists(loc, group, storage_options)
    if exists:
        _refuse_if_deleting(loc, group, target_root, storage_options)
    stored = _array_names(loc, group, storage_options) if exists else []
    leftovers = _incomplete_arrays(loc, group, storage_options) if exists else []
    complete = [n for n in stored if n not in leftovers]
    # before anything is created: a plain folder may hold entries of the user
    _check_names_free(loc, group, list(ds.variables), stored, storage_options)
    same = []  # stored with the same values: not rewritten
    # the chunk layout of the cells is the run's: parent cells at the level of
    # its first step, or (runs of earlier versions) size-based chunks
    chunk_level = None
    if complete:
        existing = _open_group_dataset(loc, group, storage_options)
        existing = existing.drop_vars([n for n in leftovers if n in existing.variables])
        stored_level = storage.stored_chunk_level(existing)
        if stored_level is not None:
            chunk_level = stored_level
        existing = storage.drop_padding(existing)
        try:
            _check_same_coords(existing, ds, target_root)
            taken = []
            candidates = []  # data variables stored with the same values
            different = []  # data variables stored with other values or attributes
            for name in ds.variables:
                if name not in complete:
                    continue
                if name in _GRID_COORDS or (
                    (name in ds.coords or name in SHARED)
                    and name in existing.variables
                    and _same_values(existing[name], ds[name])
                ):
                    same.append(name)
                elif reuse and name in ds.data_vars:
                    if name in existing.variables and _same_values(
                        existing[name], ds[name]
                    ):
                        candidates.append(name)
                    else:
                        different.append(name)
                else:
                    taken.append(name)
            whole = (
                reuse
                and bool(candidates)
                and not taken
                and not different
                and all(n in candidates or n in same for n in ds.data_vars)
            )
            if whole:
                # same values: also the same attributes, as the write would store them
                new_attrs = (
                    _prepare_gridless(ds)
                    if gridless
                    else storage.prepare_dggs_zarr(ds, time_chunk=time_chunk)
                )
                different = [
                    n
                    for n in candidates
                    if not _same_dtype(existing[n], new_attrs[n])
                    or _attrs_differ(existing[n].attrs, new_attrs[n].attrs)
                ]
                whole = not different
                if whole:
                    # the attributes of the run the step owns: refuses another value
                    # (as the write would), and a reuse may not add one
                    stored_attrs = _run_attrs(loc, group, storage_options)
                    added = _step_attrs(
                        new_attrs.attrs,
                        stored_attrs,
                        step,
                        target_root,
                        earlier=STEP_RECORD_ATTR not in stored_attrs,
                    )
                    if added:
                        raise RunExistsError(
                            _exists_message(
                                f"the attributes {sorted(added)} (the variables"
                                f" {candidates} are stored without them)",
                                target_root,
                                _owners(
                                    "attributes",
                                    added,
                                    stored_attrs.get(STEP_RECORD_ATTR),
                                ),
                            )
                        )
        finally:
            existing.close()
        if whole:
            return open_run(target_root, storage_options=storage_options)[step_vars]
        # part of the step stored, or other values: refused as without reuse
        taken = taken + different + [n for n in candidates if n not in different]
        if taken:
            record = _step_record(loc, group, storage_options)
            owners = _owners("variables", taken, record, complete)
            what = f"the variables {taken}"
            if different:
                what += (
                    f" (stored with other values or attributes: {sorted(different)})"
                )
            raise RunExistsError(
                _exists_message(
                    what,
                    target_root,
                    owners,
                    earlier=not owners and record is None,
                )
            )
    # the grid coordinates already stored stay in the dataset (to prepare its
    # metadata and chunks) but are not written again
    keep = [n for n in same if n in _GRID_COORDS or n in ds.dims]
    to_write = ds.drop_vars([n for n in same if n not in keep])
    if gridless:
        prepared = _prepare_gridless(to_write)
    else:
        prepared = storage.prepare_dggs_zarr(
            to_write, time_chunk=time_chunk, chunk_level=chunk_level
        )
        if storage.has_padding(prepared) and storage.PADDING in complete:
            keep.append(storage.PADDING)  # stored with the cells
    created = [n for n in prepared.variables if n not in keep]
    stored_attrs = _run_attrs(loc, group, storage_options) if exists else {}
    added = _step_attrs(
        prepared.attrs,
        stored_attrs,
        step,
        target_root,
        earlier=bool(complete) and STEP_RECORD_ATTR not in stored_attrs,
    )
    if not created:
        return open_run(target_root, storage_options=storage_options)[step_vars]
    _ensure_group(loc, group, storage_options, run=True)
    stored_attrs = _run_attrs(loc, group, storage_options)  # with the run mark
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
    # xarray replaces the group attributes with those of the dataset written:
    # give it all the run's attributes, so that nothing is lost if the process
    # dies during the write; the step's new ones are pending until it is done
    # the record goes with the data, in the same put that marks the arrays
    # incomplete: a record without data is harmless (the deletion skips names that
    # do not exist), data without a record would not be found by step
    record = _record_step(stored_attrs.get(STEP_RECORD_ATTR), step, created, added)
    pending = (
        stored_attrs
        | added
        | {STEP_RECORD_ATTR: record}
        | ({PENDING_ATTR: sorted(added)} if added else {})
    )
    try:
        _write_arrays(loc, group, prepared.assign_attrs(pending), keep, storage_options)
    except BaseException:
        _delete_arrays(loc, group, created, storage_options)
        _put_group_attrs(loc, group, stored_attrs, storage_options)
        consolidate_run(target_root, storage_options=storage_options)
        raise
    _mark_complete(loc, group, created, storage_options)
    _put_group_attrs(
        loc, group, stored_attrs | added | {STEP_RECORD_ATTR: record}, storage_options
    )
    consolidate_run(target_root, storage_options=storage_options)
    return open_run(target_root, storage_options=storage_options)[step_vars]


def write_tag_record(
    tag_log,
    target_root,
    *,
    temperature="temperature",
    depth="pressure",
    source=None,
    segments=None,
    storage_options=None,
):
    """Write the tag's own record (temperature and depth) to the run, as the step ``tag_record``.

    The record is written as it was logged: on its own dimension ``tag_time`` (the
    times of the tag log, not the time steps of the HMM), not resampled and not cut
    to the period of the run. The variables are ``tag_time``, ``tag_temperature``
    (degC) and ``tag_depth`` (m, positive down), with the CF attributes of
    :py:data:`pangeo_fish.dggs.CF_ATTRS`. The step has no grid, so it may be the
    first or the last one of the run, and it does not change the run's ``time`` or
    cells. Like every step it is only added to (a second call is refused with
    :py:class:`RunExistsError`); delete it with
    ``delete_from_step(target_root, "tag_record")``, or with the run.

    **Publication.** pangeo-fish writes where it is told to: the project decides
    whether the tag record of a run is public. A project that may not publish the
    tag record writes it only to a run of its private tree (a store with the same
    paths, see "Where to write" in the output layout), never to the public one.

    Parameters
    ----------
    tag_log : xarray.Dataset
        The tag log with the dimension ``time``, as in ``open_tag(...)["dst"]``.
    target_root : str
        The run (see :py:func:`run_location`).
    temperature : str, default: "temperature"
        Variable of the log with the temperature (degC).
    depth : str, default: "pressure"
        Variable of the log with the depth. The pressure of the log is used as
        metres (as the bathymetry and tide terms do); give the name of a depth
        variable (m, positive down) if the log has one.
    source : str, optional
        Where the record comes from (the file, the archive, the processing), written
        as the attribute ``source`` of the two variables.
    segments : xarray.DataTree, xarray.Dataset or pandas.DataFrame, optional
        The behaviour segments of the tag (``open_tag(...)["segments"]``). They are
        written to the child group ``segments`` of the run with
        :py:func:`pangeo_fish.segments.write_segments`, after the tag record, so a
        viewer finds the segment periods (``start``, ``end``, ``kind``,
        ``evidence``, ``max_speed_km_per_day``, ``fixed_sigma_km_per_day``,
        ``reason``, ``source``; UTC times without zone, like ``tag_time``) next to
        the record. Without it nothing is written for the segments: a run that
        already has a ``segments`` node is refused as always (append-only), so call
        this once with the table, or leave it out when ``write_segments`` was called.
    storage_options : dict, optional

    Returns
    -------
    xarray.Dataset
        The variables as stored (lazy).
    """
    if isinstance(tag_log, xr.DataTree):
        raise TypeError("pass the tag log (open_tag(...)['dst']), not the whole tag")
    for name in (temperature, depth):
        if name not in tag_log.variables:
            raise RunStoreError(
                f"the tag log has no variable {name!r} (it has"
                f" {sorted(map(str, tag_log.data_vars))})"
            )
    if "time" not in tag_log.dims:
        raise RunStoreError("the tag log needs a dimension 'time'")
    times = pd.DatetimeIndex(tag_log["time"].values)
    if times.tz is not None:
        times = times.tz_convert("UTC").tz_localize(None)
    times = pd.DatetimeIndex(times.to_numpy().astype("datetime64[ns]"))
    from pangeo_fish.tide import check_pressure_units

    depth_attrs = dict(tag_log[depth].attrs)
    if depth == "pressure" or "units" in depth_attrs:
        # a record in Pa or hPa would be stored as thousands of metres
        check_pressure_units(
            np.asarray(tag_log[depth].values), depth_attrs.get("units"), name=depth
        )
    if not times.is_monotonic_increasing or not times.is_unique:
        raise RunStoreError(
            "the times of the tag log must increase strictly: sort it and drop"
            " the duplicated times"
        )
    extra = {} if source is None else {"source": str(source)}
    record = xr.Dataset(
        {
            "tag_temperature": (
                "tag_time",
                tag_log[temperature].astype("float32").data,
            ),
            "tag_depth": ("tag_time", tag_log[depth].astype("float32").data),
        },
        coords={"tag_time": times.to_numpy()},
    )
    record["tag_time"].attrs.update(
        standard_name="time", long_name="time of the tag record (UTC)"
    )
    record["tag_temperature"].attrs.update(units="degC", **extra)
    record["tag_depth"].attrs.update(units="m", **extra)
    # what the log says about its depth: the original units and the surface offset
    if "units" in depth_attrs:
        record["tag_depth"].attrs["original_units"] = str(depth_attrs["units"])
    record["tag_depth"].attrs.update(
        {k: v for k, v in depth_attrs.items() if str(k).startswith("pressure_offset")}
    )
    if (times.astype("int64") % 1_000_000_000 == 0).all():  # whole seconds
        record["tag_time"].encoding = {
            "units": "seconds since 1970-01-01 00:00:00",
            "calendar": "proleptic_gregorian",
            "dtype": "int64",
        }
    if segments is not None:  # refuse before anything is written
        from pangeo_fish import segments as _segments

        segments = _segments.read_segments(segments)
        loc = run_location(target_root)
        if _group_exists(loc, _group(loc, "segments"), storage_options):
            raise RunExistsError(
                _exists_message("the child group 'segments'", target_root, ())
            )
    stored = write_step(
        record, target_root, "tag_record", storage_options=storage_options
    )
    if segments is not None:
        _segments.write_segments(target_root, segments, storage_options=storage_options)
    return stored


def tide_differences(
    target_root, tide_method, methods, daily, pdf_by_method, *, storage_options=None
):
    """What the run stores of the tide that differs from what ``write_tide_terms`` would write.

    ``None`` if the run has no complete tide (nothing to reuse). Otherwise the list
    of what differs (empty: the run already holds exactly these tide terms): the
    methods stored, the daily store ``sources/tide`` (compared with ``daily``),
    and ``pdf_tide`` / ``pdf_tide_<method>`` (compared with ``pdf_by_method``,
    ``{method: merged pdf_tide}``).
    """
    loc = run_location(target_root)
    group = _group(loc)
    if not _group_exists(loc, group, storage_options):
        return None
    arrays = set(_array_names(loc, group, storage_options)) - set(
        _incomplete_arrays(loc, group, storage_options)
    )
    child = _group(loc, "sources/tide")
    if "pdf_tide" not in arrays or not _group_exists(loc, child, storage_options):
        return None
    if _group_incomplete(loc, child, storage_options):
        return None
    attrs = _run_attrs(loc, group, storage_options)
    differs = []
    wanted = [tide_method] + [m for m in methods if m != tide_method]
    if attrs.get("tide_method") != tide_method:
        differs.append("tide_method")
    if list(attrs.get("tide_methods_stored") or []) != wanted:
        differs.append("tide_methods_stored")
    if differs:
        return differs
    # the stored variants are exactly the other methods
    stored_variants = sorted(
        n for n in arrays if n.startswith("pdf_tide_") and n != "pdf_tide"
    )
    if stored_variants != sorted(f"pdf_tide_{m}" for m in wanted[1:]):
        return ["tide_methods_stored"]
    ds = daily if isinstance(daily, xr.Dataset) else daily.to_dataset()
    other = _child_differences(
        loc, child, _prefixed(ds, _dim_prefix("sources/tide")), storage_options
    )
    differs += ["sources/tide: " + ", ".join(other)] if other else []
    existing = _open_group_dataset(loc, group, storage_options)
    try:
        for method in wanted:
            name = "pdf_tide" if method == tide_method else f"pdf_tide_{method}"
            if not _same_values(existing[name], pdf_by_method[method]):
                differs.append(name)
    finally:
        existing.close()
    return differs


def check_tide_writable(target_root, *, storage_options=None, differs=None):
    """Refuse to write the tide terms to a run that has a tide or what depends on it.

    The tide terms are written before the combined step: a run with ``pdf_tide``,
    the daily tide store, or ``pdf_combined`` is refused
    (:py:class:`RunExistsError`), so that nothing a failed write takes back is
    something else's. ``differs`` (from :py:func:`tide_differences`) is named in the
    message: the run holds other tide content.
    """
    loc = run_location(target_root)
    group = _group(loc)
    if not _group_exists(loc, group, storage_options):
        return
    arrays = set(_array_names(loc, group, storage_options))
    taken = sorted(arrays & {"pdf_tide", "pdf_combined", "states"})
    if _group_exists(loc, _group(loc, "sources/tide"), storage_options):
        taken.append("sources/tide")
    if taken:
        raise RunExistsError(
            _exists_message(
                f"{taken} (the tide terms are written before the combined step"
                + (f"; stored with other values: {differs}" if differs else "")
                + ")",
                target_root,
                _owners(
                    "variables",
                    taken,
                    _step_record(loc, group, storage_options),
                    arrays,
                ),
            )
        )


def _sync_tide_methods(target_root, storage_options=None):
    """Make ``tide_methods_stored`` list the methods whose arrays are complete.

    The used method (``tide_method``) first, then the stored variants in the order
    they were listed, then new ones. Written to the run and to ``pdf_tide``.
    """
    loc = run_location(target_root)
    group = _group(loc)
    attrs = _run_attrs(loc, group, storage_options)
    used = attrs.get("tide_method")
    if used is None or "tide_methods_stored" not in attrs:
        return
    complete = set(_array_names(loc, group, storage_options)) - set(
        _incomplete_arrays(loc, group, storage_options)
    )
    with _quiet_zarr():
        root = _open_zarr_group(loc, group, storage_options, mode="r")
        variants = [
            n[len("pdf_tide_") :]
            for n in sorted(complete)
            if n.startswith("pdf_tide_") and root[n].attrs.get("stored_only")
        ]
    old = [m for m in attrs["tide_methods_stored"] if m != used]
    methods = [used] + [m for m in old if m in variants]
    methods += [m for m in variants if m not in methods]
    if methods == list(attrs["tide_methods_stored"]):
        return
    _put_group_attrs(
        loc, group, attrs | {"tide_methods_stored": methods}, storage_options
    )
    if "pdf_tide" in complete:
        with _quiet_zarr():
            root = _open_zarr_group(loc, group, storage_options, mode="a")
            root["pdf_tide"].attrs["tide_methods_stored"] = methods
    consolidate_run(target_root, storage_options=storage_options)


def write_tide_variant(
    ds, target_root, method, *, storage_options=None, time_chunk=None
):
    """Store another tide method next to the ``pdf_tide`` the HMM uses.

    A run keeps one tide term that the HMM multiplies (``pdf_tide``, written by the
    step ``tide``, with its method in the attribute ``tide_method``), and may keep
    the result of other methods as ``pdf_tide_<method>`` (e.g.
    ``pdf_tide_pedersen``) with their own flag ``has_pdf_tide_<method>``. Each
    variant is written as the step ``tide_variants`` (it comes after ``tide``:
    ``delete_from_step(target_root, "tide")`` deletes it too, and
    ``delete_from_step(target_root, "tide_variants")`` deletes all the variants
    without touching ``pdf_tide``). Their variable attributes ``tide_method`` and
    ``stored_only`` mark them as stored only: they are never combined
    (:py:func:`pangeo_fish.pdf.combine_emission_pdf` and :py:func:`open_terms`
    leave out every variable with the attribute ``stored_only``),
    and they are not listed under ``sources``. Compute the term the HMM uses first:
    ``pedersen_tide_likelihood`` needs the ``tide_found`` of the still-tag tide.

    Parameters
    ----------
    ds : xarray.Dataset
        The result of the method on the run's time and cells: ``pdf_tide`` and
        optionally ``has_pdf_tide`` (other variables are ignored).
    target_root : str
        The run.
    method : str
        Name of the method (``"pedersen"``, ``"healpix"``, ...); a name the run
        already holds is refused.

    Returns
    -------
    xarray.Dataset
        The variant as stored (store names, lazy).
    """
    if not _ID_PART.match(str(method)):
        raise RunStoreError(f"method {method!r}: use letters, digits, '.', '_' or '-'")
    if "pdf_tide" not in ds.variables:
        raise RunStoreError("the dataset needs the variable 'pdf_tide'")
    name = f"pdf_tide_{method}"
    renames = {"pdf_tide": name}
    if "has_pdf_tide" in ds.variables:
        renames["has_pdf_tide"] = f"has_{name}"
    variant = ds[list(renames)].rename(renames)
    variant.attrs = {}
    variant[name].attrs = dict(variant[name].attrs) | {
        "tide_method": str(method),
        "stored_only": 1,
        "long_name": f"tide emission probability by the {method} method (stored only)",
    }
    stored = write_step(
        variant,
        target_root,
        "tide_variants",
        storage_options=storage_options,
        time_chunk=time_chunk,
    )
    _sync_tide_methods(target_root, storage_options)
    return stored


#: Group attribute of a run: what each step wrote, ``{step: {"arrays": [...],
#: "attributes": [...]}}`` (the arrays it created, but the grid coordinates, and the
#: attributes it added to the run, but the grid attributes), set by
#: :py:func:`write_step` once the step is written. :py:func:`delete_from_step`
#: deletes exactly these (and what :py:data:`REDO_DEPENDENCIES` lists), so that a
#: variable or an attribute the table does not know (``sigma`` of the states,
#: ``differences_std`` of the emission) is not left behind. Runs written before the
#: record have none: only what the table lists is deleted for them.
STEP_RECORD_ATTR = "pangeo_fish_step_record"

#: Group attributes of a run that only :py:func:`write_run_attrs` (and
#: :py:func:`write_parameters`, :py:func:`write_resampling_info`) write: the
#: attributes of a step dataset never set them (a dataset read from another run
#: carries that run's ``parameters``).
_RUN_LEVEL_ATTRS = (
    RUN_ATTR,
    PARAMETERS_ATTR,
    RESAMPLING_ATTR,
    EXPERIMENT_ATTR,
    STEP_RECORD_ATTR,
)

#: Dataset attributes that record how one step was computed, not a setting of
#: the run: ``comment`` (the package versions, :py:func:`pangeo_fish.helpers`),
#: ``history`` (the attributes of the ocean model), and ``sigma``, ``max_sigma``,
#: ``sigma_units``, ``predictor_factory`` (the movement parameters a dataset was
#: computed or fitted with; the run's own are its ``parameters``). They go to the
#: variables the step writes, so each term keeps its own, and never refuse a write.
PROVENANCE_ATTRS = (
    "comment",
    "history",
    "sigma",
    "max_sigma",
    "sigma_units",
    "predictor_factory",
)

#: Group attributes set by the writer from the grid (checked by the grid check).
_GRID_ATTRS = ("dggs", "zarr_conventions", "Conventions")

#: Group attribute listing the attributes a step is adding while it is written;
#: left by a killed write, they are not part of the run (readers drop them, the
#: next write removes them).
PENDING_ATTR = "pangeo_fish_pending_attrs"

#: Group attribute of a run being deleted (:py:func:`delete_run`).
DELETING_ATTR = "pangeo_fish_deleting"

#: Group attribute of a run while :py:func:`delete_from_step` is working: the
#: steps (:py:data:`REDO_DEPENDENCIES`) being deleted. What they own is marked
#: first (arrays and groups :py:data:`INCOMPLETE_ATTR`, attributes listed in
#: :py:data:`PENDING_ATTR`), so readers leave it out; the next call finishes the
#: deletion, and nothing is written to the run before.
REDO_ATTR = "pangeo_fish_redo_from"

_MARKS = (INCOMPLETE_ATTR, PENDING_ATTR, DELETING_ATTR, REDO_ATTR)

#: Attributes that are never taken from a step record, and never written by
#: :py:func:`write_run_attrs` under these names when reserved (see
#: :py:data:`_RESERVED_ATTRS`): the run marker, the run-level attributes, the
#: internal marks and the grid attributes.
_PROTECTED_ATTRS = frozenset((*_RUN_LEVEL_ATTRS, *_MARKS, *_GRID_ATTRS))

#: Names :py:func:`write_run_attrs` refuses: the run marker, the step record, the
#: internal marks and the grid attributes (set by the run store itself).
_RESERVED_ATTRS = frozenset((RUN_ATTR, STEP_RECORD_ATTR, *_MARKS, *_GRID_ATTRS))


def _clean_attrs(attrs):
    """The attributes of a run without those a killed write left pending."""
    pending = set(attrs.get(PENDING_ATTR, []))
    return {
        k: v
        for k, v in attrs.items()
        if k not in pending and k not in (PENDING_ATTR, REDO_ATTR)
    }


def _public_attrs(attrs):
    """The attributes of a run as readers see them: no mark, no step record."""
    return {k: v for k, v in _clean_attrs(attrs).items() if k != STEP_RECORD_ATTR}


def _run_attrs(loc, group, storage_options):
    return _clean_attrs(
        storage.get_group_attrs(loc.store, group=group, storage_options=storage_options)
    )


def _put_group_attrs(loc, group, attrs, storage_options):
    """Set the attributes of a group to exactly ``attrs``."""
    with _quiet_zarr():
        root = _open_zarr_group(loc, group, storage_options, mode="a")
        root.attrs.put(storage._json_safe(attrs))


def _step_attrs(attrs, stored, step, target_root, earlier=False):
    """The attributes a step adds to the run (one rule with :py:func:`write_run_attrs`).

    An attribute the run has may come again with the same value; another value
    is refused. Not taken from a step: the run-level attributes
    (:py:data:`_RUN_LEVEL_ATTRS`), the grid attributes once the run has them, and
    ``sources`` except from the ``combined`` step (it lists the terms of
    ``pdf_combined``; the dataset of another step carries the list of the terms
    it was computed from, which is not an attribute of the run).
    """
    attrs = storage._json_safe(
        {
            k: v
            for k, v in attrs.items()
            if k not in _RUN_LEVEL_ATTRS
            and k not in _MARKS
            and k not in PROVENANCE_ATTRS
            and not (k == "sources" and step != "combined")
        }
    )
    taken = [
        k
        for k, v in attrs.items()
        if k in stored and k not in _GRID_ATTRS and not _same_json(stored[k], v)
    ]
    if taken:
        owners = _owners("attributes", taken, stored.get(STEP_RECORD_ATTR))
        raise RunExistsError(
            _exists_message(
                f"the attributes {taken} with other values",
                target_root,
                owners,
                earlier=earlier and not owners,
            )
        )
    return {k: v for k, v in attrs.items() if k not in stored}


def _provenance_on_variables(ds):
    """Move the :py:data:`PROVENANCE_ATTRS` of the dataset to its data variables.

    A variable that has its own value keeps it.
    """
    found = {k: ds.attrs[k] for k in PROVENANCE_ATTRS if k in ds.attrs}
    if not found:
        return ds
    found = storage._json_safe(found)
    ds = ds.copy(deep=False)
    ds.attrs = {k: v for k, v in ds.attrs.items() if k not in found}
    for name in ds.data_vars:
        ds[name].attrs = found | dict(ds[name].attrs)
    return ds


def _same_json(a, b):
    """Equal JSON values, NaN equal to NaN."""
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def _check_step_coords(ds, target_root):
    """A step carries the coordinates of the axes it uses: ``time`` and its cells."""
    missing = []
    if "time" in ds.dims and "time" not in ds.coords:
        missing.append("time")
    if not any(c in ds.coords for c in ("cell_ids", "zuniq")):
        missing.append("cell_ids (or zuniq)")
    if missing:
        raise RunStoreError(
            f"the step written to {target_root} has no coordinate {missing}: a step"
            " must carry the run's time and cells, so that it cannot land on the"
            " wrong ones"
        )


#: Samples per storage chunk of the tag record.
_TAG_CHUNK = 1_000_000


def _prepare_gridless(ds):
    """CF attributes and one chunk per variable, for a step without a grid."""
    from pangeo_fish.dggs import with_cf_attrs

    ds = with_cf_attrs(ds)
    for name in ds.variables:
        # the time encoding of the tag record (whole seconds) is kept
        keep = ("units", "calendar", "dtype") if name == "tag_time" else ()
        ds[name].encoding = {k: v for k, v in ds[name].encoding.items() if k in keep}
    return ds.chunk({dim: _TAG_CHUNK for dim in ds.dims})


def _write_arrays(loc, group, prepared, skip, storage_options):
    """Write the variables of ``prepared`` but ``skip`` as new arrays, each marked incomplete.

    ``skip``: grid coordinates already stored with the same values; a HEALPix
    dataset needs them to prepare its metadata and chunks, so they are dropped
    only when written. The group attributes become those of ``prepared``.
    """
    prepared = prepared.copy(deep=False)
    for name in prepared.variables:
        if name not in skip:
            prepared[name].attrs[INCOMPLETE_ATTR] = True
    with _quiet_zarr():
        prepared.drop_vars(skip).to_zarr(
            loc.store,
            group=group,
            mode="a",
            storage_options=storage_options,
            zarr_format=storage.ZARR_FORMAT,
            consolidated=False,
        )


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


def _with_time_bounds(selected, run):
    """``selected`` (variables of ``run``) with the windows of the time steps.

    Selecting variables leaves out the coordinates ``time_bnds`` (they have the
    dimension ``bounds``); they describe the time axis of every step.
    """
    from pangeo_fish.time_steps import BOUNDS_COORDS

    wanted = {n: run[n].variable for n in BOUNDS_COORDS if n in run.variables}
    return selected.assign_coords(wanted) if wanted else selected


def open_step(target_root, step, *, storage_options=None, chunks=None):
    """Open the variables of one step of a run, with their working names.

    Reads the run group; for runs of earlier versions, the store of the step
    (:py:data:`LEGACY_STORES`). Returns ``None`` if the step was not written
    (its variable in :py:data:`PRIMARY` is absent).
    The coordinates and the HEALPix grid attributes come with the variables.
    The ``states`` step comes with its ``sigma`` (per time step) when the run has
    one.
    """
    if step not in STEPS:
        raise ValueError(f"unknown step {step!r}; one of {sorted(STEPS)}")
    loc = run_location(target_root)
    group = _group(loc)
    if step == "tide_variants":
        if not _group_exists(loc, group, storage_options):
            return None
        run = _open_run_group(loc, group, storage_options, chunks, target_root)
        names = [
            n
            for n in run.data_vars
            if str(n).startswith("pdf_tide_") and run[n].attrs.get("stored_only")
        ]
        record = _step_record(loc, group, storage_options)
        names = [n for n in names if n in _recorded(record, step, "arrays")]
        if not names:
            return None
        flags = [f"has_{n}" for n in names if f"has_{n}" in run.variables]
        return run[names + flags]
    if _group_exists(loc, group, storage_options):
        run = _open_run_group(loc, group, storage_options, chunks, target_root)
        wanted = {v: k for k, v in STEPS[step].items() if v in run.data_vars}
        if step == "states" and "sigma" in run.data_vars:
            wanted["sigma"] = "sigma"  # the sigma of each time step, with its states
        if PRIMARY[step] in run.data_vars:
            step_ds = run[list(wanted)].rename(
                {v: k for v, k in wanted.items() if v != k}
            )
            return _with_time_bounds(step_ds, run)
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
    written by the steps (:py:data:`STEP_FLAGS`) come along as coordinates. For runs of
    earlier versions, ``total_pdf.zarr``.
    """
    loc = run_location(target_root)
    group = _group(loc)
    if _group_exists(loc, group, storage_options):
        run = _open_run_group(loc, group, storage_options, chunks, target_root)
        names = {k: v for k, v in TERMS.items() if k in run.data_vars}
        for name in run.data_vars:  # terms of a study (e.g. pdf_wave)
            if (
                str(name).startswith("pdf_")
                and name != "pdf_combined"
                and not is_stored_only(name, run[name])  # other tide methods
            ):
                names.setdefault(name, name)
        if any(k.startswith("pdf_") for k in names):
            terms = _with_time_bounds(
                run[list(names)].rename({k: v for k, v in names.items() if k != v}),
                run,
            )
            terms.attrs["sources"] = [
                v for k, v in names.items() if k.startswith("pdf_")
            ]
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
    if DELETING_ATTR in run.attrs:
        raise RunStoreError(_deleting_message(where))
    redoing = REDO_ATTR in run.attrs
    run.attrs = _public_attrs(run.attrs)
    return _with_legacy_flags(_without_incomplete(run, where, redoing))


#: Evidence flags of runs written before the flag of a term was named after it:
#: ``{name in the store: flag read by combine_emission_pdf}``. The mapping is made
#: when the run is read, so that the store of a run (a record of what was computed)
#: is never rewritten and ``pangeo_fish.pdf`` only knows one name per term.
_LEGACY_FLAGS = {"tide_has_likelihood": "has_pdf_tide"}


def _with_legacy_flags(run):
    """Add the flag of a term under its current name, read from the old store name."""
    for old, new in _LEGACY_FLAGS.items():
        if old in run.variables and new not in run.variables:
            run = run.assign_coords({new: run[old]})
    return run


def _deleting_message(target_root):
    return (
        f"{target_root} was being deleted when the deletion stopped: its data are"
        " incomplete. Call pangeo_fish.runstore.delete_run(target_root) again (or"
        " prepare_run(target_root, overwrite=True))"
    )


def _redo_nodes(value):
    """The steps of a ``REDO_ATTR`` (``None`` if it is not a list of known steps)."""
    if isinstance(value, list) and all(
        isinstance(n, str) and n in REDO_DEPENDENCIES for n in value
    ):
        return value
    return None


def _unreadable_redo_message(target_root, value):
    return (
        f"{target_root} has a {REDO_ATTR!r} attribute that this version cannot"
        f" read ({value!r}): a deletion of a step stopped and cannot be"
        " finished. Delete the run with pangeo_fish.runstore.delete_run"
        "(target_root) (or prepare_run(target_root, overwrite=True)) and write"
        " it again"
    )


def _redo_message(target_root, nodes):
    if _redo_nodes(nodes) is None:
        return _unreadable_redo_message(target_root, nodes)
    return (
        f"{target_root} is being redone from {sorted(nodes)}: the deletion stopped"
        " and nothing is written to the run until it is finished. Call"
        " pangeo_fish.runstore.delete_from_step(target_root, step) again (or"
        " prepare_run(target_root, redo_from=step))"
    )


def _refuse_if_deleting(loc, group, target_root, storage_options):
    attrs = storage.get_group_attrs(
        loc.store, group=group, storage_options=storage_options
    )
    if DELETING_ATTR in attrs:
        raise RunStoreError(_deleting_message(target_root))
    if REDO_ATTR in attrs:
        raise RunStoreError(_redo_message(target_root, attrs[REDO_ATTR]))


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
    target_chunk_bytes=storage.DEFAULT_TARGET_CHUNK_BYTES,
    reuse=True,
):
    """Write a dataset on another grid or period as the child group ``<name>`` of the run.

    Its dimensions are renamed ``<last part of name>_<dim>`` (``model_grid_time``,
    ``tide_cells`` for ``sources/tide``),
    so that the child does not conflict with the run's dimensions. HEALPix
    datasets get the DGGS metadata. Used for ``model_grid`` (the temperature
    difference on the ocean model grid) and ``sources/tide``. With ``step``, a
    HEALPix dataset is written by blocks of ``step`` time steps (to bound memory).
    ``target_chunk_bytes`` bounds one storage chunk (cells of a map, or a time
    series).

    A child group the run already has is refused (:py:class:`RunExistsError`),
    as in :py:func:`write_step`, unless it holds the same variables with the
    same values and attributes (``reuse=True``, the default): nothing is written
    then and the stored child is returned. A child stored with other content is
    refused, with the variables that differ in the message; ``reuse=False``
    refuses any child. The comparison is made on what the writer would store, so
    the attributes it adds itself (CF, DGGS) do not count as a difference.
    The child is marked incomplete until it is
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
            prepared, cells_per_chunk = storage.pad_to_parents(prepared)
            storage.write_time_blocks(
                prepared.chunk({cells: cells_per_chunk or -1}),
                loc.store,
                step=step,
                group=path,
                storage_options=storage_options,
                time_dim=f"{prefix}_time",
                time_chunk=time_chunk,
                target_chunk_bytes=target_chunk_bytes,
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
            target_chunk_bytes=target_chunk_bytes,
            consolidated=False,
        )

    _refuse_if_deleting_run(loc, target_root, storage_options)
    if (
        reuse
        and _group_exists(loc, group, storage_options)
        and not _group_incomplete(loc, group, storage_options)
    ):
        differing = _child_differences(loc, group, ds, storage_options)
        if not differing:
            return storage.open_healpix_zarr(
                loc.store, group=group, storage_options=storage_options
            )
        raise RunExistsError(
            _exists_message(
                f"the child group {name!r} (stored with other values or"
                f" attributes: {differing})",
                target_root,
                _child_owners(loc, group),
            )
        )
    _check_child_free(
        loc, group, f"the child group {name!r}", target_root, storage_options
    )
    _ensure_group(loc, _group(loc), storage_options, run=True)
    written = _write_child(loc, group, ds, write_to, target_root, storage_options)
    consolidate_run(target_root, storage_options=storage_options)
    written.attrs.pop(INCOMPLETE_ATTR, None)
    return written


def _child_differences(loc, group, ds, storage_options):
    """What differs between the stored child ``group`` and what :py:func:`write_source` would write for ``ds``.

    ``ds`` is taken as the writer stores it (CF and DGGS attributes, cleared
    encodings), so that only what the writer itself generates is not compared:
    the variables (data and coordinates), their dtype, dims and values, the
    attributes of each variable and the attributes of the group are compared in
    both directions. The list holds the variables that differ and, for the group
    attributes, ``"<group attributes>"``.
    """
    if storage.grid_kind(ds) is not None:
        new = storage.with_dggs_metadata(ds)
    else:
        new = storage._clear_encodings(storage.with_cf_attrs(ds))
    stored = storage.open_healpix_zarr(
        loc.store, group=group, storage_options=storage_options
    )
    try:
        names = sorted(set(new.variables) | set(stored.variables), key=str)
        differing = []
        for name in names:
            if name not in new.variables or name not in stored.variables:
                differing.append(str(name))
            elif (
                not _same_values(stored[name], new[name])
                or not _same_dtype(stored[name], new[name])
                or _attrs_differ(stored[name].attrs, new[name].attrs)
            ):
                differing.append(str(name))
        if _attrs_differ(stored.attrs, new.attrs):
            differing.append("<group attributes>")
        return differing
    finally:
        stored.close()


def _refuse_if_deleting_run(loc, target_root, storage_options):
    run_group = _group(loc)
    if _group_exists(loc, run_group, storage_options):
        _refuse_if_deleting(loc, run_group, target_root, storage_options)


def _child_owners(loc, group):
    run_group = _group(loc)
    return _group_owners(group[len(run_group) + 1 :] if run_group else group)


def _check_child_free(loc, group, what, target_root, storage_options):
    """Refuse a child group the run already has (complete), or an entry of the user.

    A child left by an interrupted write is accepted: :py:func:`_write_child`
    replaces it.
    """
    import fsspec

    if _group_exists(loc, group, storage_options):
        if not _group_incomplete(loc, group, storage_options):
            raise RunExistsError(
                _exists_message(what, target_root, _child_owners(loc, group))
            )
        return
    # in a plain folder, a file or folder of the user may have the child's name
    fs, root = fsspec.core.url_to_fs(
        str(loc.store).rstrip("/"), **(storage_options or {})
    )
    parts = group.split("/")
    for i in range(len(parts)):
        path = "/".join(parts[: i + 1])
        if fs.exists(f"{root.rstrip('/')}/{path}") and not _group_exists(
            loc, path, storage_options
        ):
            raise RunStoreError(
                f"{loc.store}/{path} exists and is not a group of the run: move it,"
                " or use another target_root"
            )


def _write_child(loc, group, ds, write_to, target_root, storage_options):
    """Write ``ds`` as the new child group ``group``, marked incomplete until written."""
    import warnings

    if _group_exists(loc, group, storage_options):
        if not _group_incomplete(loc, group, storage_options):
            raise RunExistsError(
                _exists_message(
                    f"the group {group!r}", target_root, _child_owners(loc, group)
                )
            )
        # left by an interrupted write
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
    reserved = sorted(k for k in attrs if k in _RESERVED_ATTRS)
    if reserved:
        raise RunStoreError(
            f"{target_root}: {reserved} are set by the run store itself (the run"
            " marker, the step record, the internal marks, the grid attributes) and"
            " cannot be written with write_run_attrs; leave them out, e.g. when"
            " copying the attributes of another run"
        )
    loc = run_location(target_root)
    group = _group(loc)
    attrs = storage._json_safe(attrs)
    exists = _group_exists(loc, group, storage_options)
    if exists:
        _refuse_if_deleting(loc, group, target_root, storage_options)
    stored = _run_attrs(loc, group, storage_options) if exists else {}
    taken = [
        k for k, v in attrs.items() if k in stored and not _same_json(stored[k], v)
    ]
    if taken:
        owners = _owners("attributes", taken, stored.get(STEP_RECORD_ATTR))
        earlier = (
            STEP_RECORD_ATTR not in stored
            and bool(_array_names(loc, group, storage_options))
            and not owners
        )
        raise RunExistsError(
            _exists_message(
                f"the attributes {taken} with other values",
                target_root,
                owners,
                earlier=earlier,
            )
        )
    new = {k: v for k, v in attrs.items() if k not in stored}
    if not new:
        return
    _ensure_group(loc, group, storage_options, run=True)
    _put_group_attrs(
        loc, group, _run_attrs(loc, group, storage_options) | new, storage_options
    )
    consolidate_run(target_root, storage_options=storage_options)


def read_run_attrs(target_root, *, storage_options=None):
    """Return the attributes of the run group (an empty dict if it does not exist).

    Without the internal marks and the step record (:py:data:`STEP_RECORD_ATTR`).
    """
    loc = run_location(target_root)
    return _public_attrs(_run_attrs(loc, _group(loc), storage_options))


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


def write_resampling_info(target_root, info, *, storage_options=None, reuse=True):
    """Store the ``resampling_info`` of :py:func:`pangeo_fish.helpers.regrid_dataset_hpresample`.

    Stored again with the same content, it is accepted and nothing changes
    (``reuse=True``, the default); other content is refused
    (:py:class:`RunExistsError`). ``reuse=False`` refuses any stored info.
    """
    if not reuse and RESAMPLING_ATTR in read_run_attrs(
        target_root, storage_options=storage_options
    ):
        loc = run_location(target_root)
        record = _step_record(loc, _group(loc), storage_options)
        raise RunExistsError(
            _exists_message(
                f"the attributes {[RESAMPLING_ATTR]}",
                target_root,
                _owners("attributes", [RESAMPLING_ATTR], record),
            )
        )
    write_run_attrs(
        target_root, {RESAMPLING_ATTR: info}, storage_options=storage_options
    )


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
    # which mode the track is (the name of the group), and what it was decoded from
    ds.attrs["track_mode"] = str(traj.id)
    if "track_input" in traj.df.attrs:
        ds.attrs["track_input"] = str(traj.df.attrs["track_input"])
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


def _same_track(stored, ds):
    """Whether the stored track group holds the dataset ``ds``: same values and
    the same attributes (``track_mode``, ``track_input``, ...).

    The writer adds attributes of its own (``Conventions``): only the attributes
    of ``ds`` are compared. Times are compared as nanoseconds, the unit of a
    stored track, whatever the unit of the new one.
    """
    stored = stored.load()

    def same_value(a, b):
        return bool(np.array_equal(np.asarray(a), np.asarray(b)))

    # attributes both ways (a track written without ``track_input`` is not the one
    # written with it); only ``Conventions``, which the writer adds, is ignored
    stored_attrs = {
        key: value
        for key, value in stored.attrs.items()
        if key != "Conventions" or "Conventions" in ds.attrs
    }
    if stored_attrs.keys() != ds.attrs.keys() or not all(
        same_value(stored_attrs[key], value) for key, value in ds.attrs.items()
    ):
        return False
    if set(stored.variables) != set(ds.variables):
        return False
    for name in ds.variables:
        # the writer adds CF attributes (``standard_name``, ...) to a variable: the
        # attributes of the new variable must be stored as they are
        if not all(
            key in stored[name].attrs and same_value(stored[name].attrs[key], value)
            for key, value in ds[name].attrs.items()
        ):
            return False
        # equal values of another dtype are another track; times are compared by
        # value below (a stored track has nanoseconds whatever the new unit)
        kinds = {stored[name].dtype.kind, ds[name].dtype.kind}
        if kinds <= {"M"} or kinds <= {"m"} or kinds <= set("OUST"):
            continue  # strings come back from the store as another string dtype
        if stored[name].dtype != ds[name].dtype:
            return False

    def plain(data):
        data = data.drop_attrs()
        for name in list(data.variables):
            kind = data[name].dtype.kind
            if kind not in "mM":
                continue
            unit = "datetime64[ns]" if kind == "M" else "timedelta64[ns]"
            cast = data[name].astype(unit)
            if name in data.coords:
                data = data.assign_coords({name: cast})
            else:
                data = data.assign({name: cast})
        return data

    return plain(stored).equals(plain(ds))


def write_tracks(trajectories, target_root, *, storage_options=None, reuse=True):
    """Write decoded tracks to ``tracks/<name>`` of the run.

    Each track (``mean``, ``mode``, ``viterbi_healpix``, ...) is one group with
    ``longitude``, ``latitude`` and the other columns of the track. A track whose
    times are all times of the run is written on the run's ``time`` (NaN where it
    has no position), so a viewer can show it with the maps; otherwise (or if the
    run has no ``time`` yet) on its own dimension ``track_time``, so that the
    project still opens as a DataTree.

    Two tracks with the same name in one call are refused. With ``reuse=True``
    (the default) a track the run already has, with the same values and the same
    attributes (``track_mode``, ``track_input``), is not written again: writing
    the same tracks twice changes nothing. A track the run has with other values
    or attributes is refused (:py:class:`RunExistsError`) before any track is
    written; delete it first (:py:func:`delete_from_step` or ``prepare_run(...,
    redo_from="tracks")``). With ``reuse=False`` any track the run already has is
    refused. The new tracks of one call are written all or none: if one fails,
    those written before it are deleted.
    """
    loc = run_location(target_root)
    tracks = list(getattr(trajectories, "trajectories", [trajectories]))
    ids = [str(traj.id) for traj in tracks]
    if doubles := sorted({i for i in ids if ids.count(i) > 1}):
        raise RunStoreError(
            f"two tracks or more are named {doubles}: each track of a run needs its"
            " own name"
        )
    _refuse_if_deleting_run(loc, target_root, storage_options)
    groups = [_group(loc, f"tracks/{traj.id}") for traj in tracks]
    time = _run_time(loc, storage_options)
    datasets = [_track_dataset(traj, time) for traj in tracks]
    todo, different = [], []
    for traj, group, ds in zip(tracks, groups, datasets):
        stored = None
        if (
            reuse
            and _group_exists(loc, group, storage_options)
            and not _group_incomplete(loc, group, storage_options)
        ):
            stored = _open_group_dataset(loc, group, storage_options)
        if stored is None:
            _check_child_free(
                loc, group, f"the track {traj.id!r}", target_root, storage_options
            )
            todo.append((group, ds))
            continue
        try:
            if not _same_track(stored, ds):
                different.append(str(traj.id))
        finally:
            stored.close()
    if different:
        raise RunExistsError(
            f"{target_root} already has the tracks {different} stored with other"
            " values or attributes: a run is only added to, its results are never"
            " replaced. Delete them first with"
            ' pangeo_fish.runstore.delete_from_step(target_root, "tracks") (in a'
            ' notebook: runstore.prepare_run(target_root, redo_from="tracks") in the'
            " first cells), or write the tracks to a new run (another experiment id,"
            " or pangeo_fish.runstore.variant_path)"
        )
    if not todo:
        return
    _ensure_group(loc, _group(loc), storage_options, run=True)

    def write_to(data, path):
        return storage.write_plain_zarr(
            data,
            loc.store,
            group=path,
            storage_options=storage_options,
            consolidated=False,
        )

    done = []
    try:
        for group, ds in todo:
            _write_child(loc, group, ds, write_to, target_root, storage_options)
            done.append(group)
    except BaseException:
        for group in done:
            _delete_group(loc, group, storage_options)
        parent = _group(loc, "tracks")
        if _group_exists(loc, parent, storage_options) and not _child_groups(
            loc, parent, storage_options
        ):
            _delete_group(loc, parent, storage_options)  # created by this call
        consolidate_run(target_root, storage_options=storage_options)
        raise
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
        df = track.to_dataframe().dropna(subset=["longitude", "latitude"])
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
                sub = zarr.open_group(
                    store, path=child, mode="r", use_consolidated=False
                )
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
    by an interrupted write (:py:data:`INCOMPLETE_ATTR`) and runs whose deletion
    stopped (:py:data:`DELETING_ATTR`) are left out, with a warning.
    """
    import warnings

    tree = xr.open_datatree(
        project_store,
        engine="zarr",
        chunks={},
        storage_options=storage_options,
        consolidated=consolidated,
    )
    redoing = [n.path for n in tree.subtree if REDO_ATTR in n.attrs]
    if redoing:
        warnings.warn(
            f"{project_store}: runs being redone (a deletion of steps stopped):"
            f" {redoing}; call pangeo_fish.runstore.delete_from_step again to finish"
            " it",
            RuntimeWarning,
            stacklevel=2,
        )
    for node in tree.subtree:
        if any(k in node.attrs for k in (PENDING_ATTR, REDO_ATTR, STEP_RECORD_ATTR)):
            # attributes of a killed write or of a step being deleted, the record
            node.attrs = _public_attrs(dict(node.attrs))
    if any(storage.PADDING in n.variables for n in tree.subtree):
        # the cells added to fill the parent-cell chunks are not data
        tree = xr.DataTree.from_dict(
            {
                n.path: storage.drop_padding(n.to_dataset(inherit=False))
                for n in tree.subtree
            }
        )
    bad_groups = [
        n.path
        for n in tree.subtree
        if INCOMPLETE_ATTR in n.attrs or DELETING_ATTR in n.attrs
    ]
    bad_vars = {
        n.path: [k for k, v in n.variables.items() if INCOMPLETE_ATTR in v.attrs]
        for n in tree.subtree
    }
    bad_vars = {p: v for p, v in bad_vars.items() if v}
    if not bad_groups and not bad_vars:
        return tree
    warnings.warn(
        f"{project_store}: left out what an interrupted write or deletion left"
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
        while (
            parent
            and parent in nodes
            and not nodes[parent].variables
            and not any(p.startswith(f"{parent}/") for p in nodes)
        ):
            del nodes[parent]
            parent = parent.rpartition("/")[0]
    return xr.DataTree.from_dict(nodes)


def _is_run(loc, group, storage_options):
    return RUN_ATTR in storage.get_group_attrs(
        loc.store, group=group, storage_options=storage_options
    )


def _checked_run(target_root, what, storage_options):
    """The guards of :py:func:`delete_run` and :py:func:`delete_from_step`.

    Returns ``(location, group, filesystem, path)`` of a run that may be deleted
    (from); raises :py:class:`RunStoreError` for the root of a store or a plain
    folder, a group that is not a run written by this module, a run with
    symbolic links, a group with other runs inside, and
    ``FileNotFoundError`` for a run that does not exist.
    """
    import fsspec

    loc = run_location(target_root)
    group = _group(loc)
    if not group:
        raise RunStoreError(
            f"{target_root} is not a run of a project store"
            f" (<project>.zarr/<tag>/<experiment>): {what} works only on such"
            " runs, never on a store or a folder"
        )
    if not _group_exists(loc, group, storage_options):
        raise FileNotFoundError(f"no run at {target_root}")
    if not _is_run(loc, group, storage_options):
        raise RunStoreError(
            f"{target_root} is not a run written by pangeo_fish.runstore (no"
            f" {RUN_ATTR!r} attribute): {what} refuses it"
        )
    fs, path = fsspec.core.url_to_fs(loc.path, **(storage_options or {}))
    path = path.rstrip("/")
    if _is_local(fs) and (links := _symlinks(path)):
        # a link would make the deletion reach files outside the run
        raise RunStoreError(
            f"{target_root} is or holds symbolic links ({links[:3]}): {what} refuses it"
        )
    inner = [
        child
        for child in _child_groups(loc, group, storage_options)
        if _is_run(loc, child, storage_options)
    ]
    if inner:
        raise RunStoreError(
            f"{target_root} holds other runs ({inner}): {what} refuses it"
        )
    return loc, group, fs, path


def delete_run(target_root, *, storage_options=None):
    """Delete a run of a project store: its group, with its arrays and child groups.

    The only way the results of a run are deleted. Refuses
    (:py:class:`RunStoreError`) anything else: the root of a store or a plain
    folder (``target_root`` without a group in a ``.zarr`` store), a group that
    is not a run written by :py:mod:`pangeo_fish.runstore`, a group with other
    runs inside, and a symbolic link. The sibling runs (e.g. the variants
    ``<experiment>__<variant>``), the tag group and the project root are not
    touched, and neither is the files folder of the run (:py:func:`files_root`).
    Do not delete a run while it is written.

    The run is first marked (:py:data:`DELETING_ATTR`); its own metadata
    (``zarr.json``) is deleted last. If the deletion stops, the run is never read
    as a run (readers refuse it, :py:func:`open_project` leaves it out) and
    ``delete_run`` finishes it.

    Raises ``FileNotFoundError`` if the run does not exist.
    """
    loc, group, fs, path = _checked_run(target_root, "delete_run", storage_options)
    # 1. mark the run, also in the consolidated metadata of the parents
    storage.set_group_attrs(
        loc.store, {DELETING_ATTR: True}, group=group, storage_options=storage_options
    )
    _consolidate_ancestors(loc, group, storage_options)
    # 2. delete its contents, its own metadata last
    own = f"{path}/zarr.json"
    files = [f for f in fs.find(path) if f.rstrip("/") != own]
    if files:
        fs.rm(files)
    fs.rm(own)
    if fs.exists(path):
        fs.rm(path, recursive=True)  # the folders left (a local store)
    # 3. the parents must not list it any more
    _consolidate_ancestors(loc, group, storage_options)


def copy_run(
    source_root,
    target_root,
    *,
    source_storage_options=None,
    storage_options=None,
    attrs=None,
    workers=16,
):
    """Copy a finished run to another group or store, e.g. to publish it.

    ``source_root`` and ``target_root`` are runs of a project store
    (``<project>.zarr/<tag>/<experiment>``) or a plain run folder as the source;
    the target may have another store, another tag and another experiment id (a
    rename), on any fsspec filesystem (local, ``s3://``). The files are copied as
    they are (data, attributes, consolidated metadata, ``provenance``). On one
    object store the copy is made by the server (no data goes through the
    caller); otherwise the files are streamed.

    Runs are append-only: an existing target run raises :py:class:`RunExistsError`.
    The run's own ``zarr.json`` is copied last, so a copy that stopped is not a
    run; call ``copy_run`` again with the same arguments and it sends only the
    files that are missing or of another size. The parent groups of the target
    are created only where missing, so different runs can be copied by parallel
    jobs into one store; run :py:func:`index_project` once when they are done.

    ``attrs`` are added to the target run with :py:func:`write_run_attrs` (e.g.
    ``{"former_experiment_name": "<old id>"}``). Returns ``{"files", "bytes"}``.
    Refuses a source that is not a finished run (no run marker, a deletion or a
    redo that stopped, an interrupted write).
    """
    from concurrent.futures import ThreadPoolExecutor

    import fsspec

    src, dst = run_location(source_root), run_location(target_root)
    sgroup, dgroup = _group(src), _group(dst)
    if not dgroup:
        raise RunStoreError(
            f"{target_root} is not a run of a project store"
            " (<project>.zarr/<tag>/<experiment>)"
        )
    if sgroup and not _group_exists(src, sgroup, source_storage_options):
        raise FileNotFoundError(f"no run at {source_root}")
    sattrs = storage.get_group_attrs(
        src.store, group=sgroup, storage_options=source_storage_options
    )
    if RUN_ATTR not in sattrs:
        raise RunStoreError(
            f"{source_root} is not a run written by pangeo_fish.runstore (no"
            f" {RUN_ATTR!r} attribute): copy_run refuses it"
        )
    marks = (DELETING_ATTR, REDO_ATTR, INCOMPLETE_ATTR, PENDING_ATTR)
    unfinished = [k for k in marks if k in sattrs]
    if unfinished:
        raise RunStoreError(
            f"{source_root} is not finished ({unfinished}): copy_run refuses it"
        )
    sfs, spath = fsspec.core.url_to_fs(src.path, **(source_storage_options or {}))
    dfs, dpath = fsspec.core.url_to_fs(dst.path, **(storage_options or {}))
    spath, dpath = spath.rstrip("/"), dpath.rstrip("/")
    if dfs.exists(f"{dpath}/zarr.json"):
        raise RunExistsError(
            f"{target_root} already exists: runs are append-only, use another"
            " experiment id or delete_run it first"
        )
    parent = dgroup.rpartition("/")[0]
    _ensure_group(dst, parent or None, storage_options)  # only where missing

    found = sfs.find(spath, detail=True)
    sizes = {
        name[len(spath) :].lstrip("/"): info["size"]
        for name, info in found.items()
        if info["type"] == "file"
    }
    own = sizes.pop("zarr.json", None)
    if own is None:
        raise RunStoreError(f"{source_root} has no zarr.json: not a finished run")
    stored = (
        {
            name[len(dpath) :].lstrip("/"): info["size"]
            for name, info in dfs.find(dpath, detail=True).items()
        }
        if dfs.exists(dpath)
        else {}
    )
    same = sfs is dfs

    def send(rel):
        s, d = f"{spath}/{rel}", f"{dpath}/{rel}"
        if _is_local(dfs):
            dfs.makedirs(d.rpartition("/")[0], exist_ok=True)
        if same:
            dfs.cp_file(s, d)
        else:
            with sfs.open(s, "rb") as i, dfs.open(d, "wb") as o:
                while block := i.read(2**24):
                    o.write(block)

    todo = [rel for rel, size in sizes.items() if stored.get(rel) != size]
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(send, todo))
    after = {
        name[len(dpath) :].lstrip("/"): info["size"]
        for name, info in dfs.find(dpath, detail=True).items()
    }
    wrong = [rel for rel, size in sizes.items() if after.get(rel) != size]
    if wrong:
        raise RuntimeError(
            f"{len(wrong)} files missing or of the wrong size in {target_root}"
            f" (first: {wrong[0]}); call copy_run again to retry"
        )
    send("zarr.json")  # the run exists only from here
    if attrs:
        write_run_attrs(target_root, attrs, storage_options=storage_options)
    return {"files": len(sizes) + 1, "bytes": sum(sizes.values()) + own}


def _symlinks(path):
    if os.path.islink(path):
        return [path]
    found = []
    for root, dirs, files in os.walk(path, followlinks=False):
        found += [
            os.path.join(root, n)
            for n in dirs + files
            if os.path.islink(os.path.join(root, n))
        ]
    return found


def _is_local(fs):
    protocol = fs.protocol if isinstance(fs.protocol, str) else fs.protocol[0]
    return protocol in ("file", "local")


def _consolidate_ancestors(loc, group, storage_options):
    """Consolidate again the parents whose consolidated metadata list ``group``."""
    parent = group.rpartition("/")[0]
    for ancestor in _ancestors(parent):
        meta = _consolidated_entries(loc, ancestor, storage_options)
        rel = _relative(group, ancestor)
        if meta is not None and any(k == rel or k.startswith(f"{rel}/") for k in meta):
            storage.consolidate(
                loc.store, group=ancestor or None, storage_options=storage_options
            )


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


#: What each step of a run owns, and what it depends on: the one table behind
#: :py:func:`delete_from_step`. Derived from how the writers work:
#:
#: * ``variables``: the arrays of the run group (store names) that
#:   :py:func:`write_step` writes for the step (:py:data:`STEPS`, plus the evidence
#:   flag of its own term, :py:data:`STEP_FLAGS`);
#: * ``attributes``: the group attributes only this step sets (
#:   :py:func:`write_resampling_info` by the regridding, :py:func:`write_parameters`
#:   by the sigma optimisation, ``sources`` and ``sigma_bounds`` by the combined
#:   step, ``tide_method`` and ``tide_model`` by the tide cells of the notebook);
#: * ``groups``: the child groups written by :py:func:`write_source`
#:   (``model_grid`` and ``sources/tide``) or :py:func:`write_tracks`;
#: * ``after``: the nodes it is computed from. Deleting a node deletes every node
#:   that comes after it, directly or not; nothing upstream is touched.
#:
#: The node ``segments`` is the copy of the tag's segment table the run used
#: (:py:func:`pangeo_fish.segments.write_segments`); ``predictor_kinds`` (the kind
#: of each ``predictor_index`` value) is an attribute of the combined step, next to
#: ``sigma_bounds``, so the two stay together.
#:
#: The nodes ``model_grid``, ``tide_source`` and ``parameters`` are not in
#: :py:data:`STEPS`: they are written by their own functions (``tracks`` too).
#: ``initial``, ``final`` and ``mask`` (:py:data:`SHARED`) are listed by
#: ``emission`` and ``combined``; they stay while a step that remains owns them.
#: Everything else in a run group (an array or a child group no node lists, an
#: attribute no node lists, e.g. ``experiment``) is never deleted by a step; the
#: terms of a study (``pdf_<name>``, see :py:func:`open_terms`) go with
#: ``emission`` (they are computed on its grid), and the grid coordinates and
#: attributes with the last array of the run.
REDO_DEPENDENCIES = {
    "model_grid": {
        "after": (),
        "variables": (),
        "attributes": (),
        "groups": ("model_grid",),
    },
    "diff": {
        "after": ("model_grid",),
        "variables": ("diff", "XE", "H0", "ocean_mask"),
        "attributes": (RESAMPLING_ATTR,),
        "groups": (),
    },
    "emission": {
        "after": ("diff",),
        "variables": ("pdf_temperature", "has_pdf_temperature") + SHARED,
        "attributes": (),
        "groups": (),
    },
    "bathy": {
        "after": ("emission",),
        "variables": ("pdf_bathy", "has_pdf_bathy"),
        "attributes": (),
        "groups": (),
    },
    "acoustic": {
        "after": ("emission",),
        "variables": ("pdf_acoustic", "has_pdf_acoustic"),
        "attributes": (),
        "groups": (),
    },
    "light": {
        "after": ("emission",),
        "variables": ("pdf_light", "has_pdf_light"),
        "attributes": (),
        "groups": (),
    },
    "segments": {
        "after": (),
        "variables": (),
        "attributes": (),
        "groups": ("segments",),
    },
    "tide_source": {
        "after": ("diff",),
        "variables": (),
        "attributes": (),
        "groups": ("sources/tide",),
    },
    "tag_record": {
        "after": (),
        "variables": TAG_RECORD_VARIABLES,
        "attributes": (),
        "groups": (),
    },
    "tide_variants": {
        "after": ("tide",),
        "variables": (),
        "attributes": (),
        "groups": (),
    },
    "tide": {
        "after": ("emission", "tide_source"),
        "variables": (
            "pdf_tide",
            "has_pdf_tide",
            "tide_found",
            "tide_has_likelihood",
            "tide_behav_found",
        ),
        "attributes": ("tide_method", "tide_model", "tide_methods_stored"),
        "groups": (),
    },
    "combined": {
        "after": ("emission", "bathy", "acoustic", "light", "tide", "segments"),
        "variables": ("pdf_combined", "predictor_index") + SHARED,
        "attributes": ("sources", "sigma_bounds", "predictor_kinds"),
        "groups": (),
    },
    "parameters": {
        "after": ("combined",),
        "variables": (),
        "attributes": (PARAMETERS_ATTR,),
        "groups": (),
    },
    "states": {
        "after": ("combined", "parameters"),
        "variables": ("states", "states_density"),
        "attributes": (),
        "groups": (),
    },
    "tracks": {
        "after": ("combined", "parameters", "states"),
        "variables": (),
        "attributes": (),
        "groups": ("tracks",),
    },
}


def _record_step(record, step, created, added):
    """The step record with what ``step`` just wrote added to it."""
    record = {k: dict(v) for k, v in (record or {}).items()}
    entry = record.setdefault(step, {"arrays": [], "attributes": []})
    arrays = {str(n) for n in created if n not in _GRID_COORDS}
    attributes = {k for k in added if k not in _GRID_ATTRS}
    entry["arrays"] = sorted(set(entry.get("arrays", [])) | arrays)
    entry["attributes"] = sorted(set(entry.get("attributes", [])) | attributes)
    return record


def _recorded(record, node, kind):
    """What the record says ``node`` wrote (``kind``: arrays or attributes)."""
    entry = record.get(node) if isinstance(record, dict) else None
    return set(entry.get(kind, [])) if isinstance(entry, dict) else set()


def _redo_closure(nodes):
    """The nodes and every node that comes after them in :py:data:`REDO_DEPENDENCIES`."""
    found = set(nodes)
    changed = True
    while changed:
        changed = False
        for name, node in REDO_DEPENDENCIES.items():
            if name not in found and found & set(node["after"]):
                found.add(name)
                changed = True
    return found


def _is_term_of_a_study(name):
    owned = {v for node in REDO_DEPENDENCIES.values() for v in node["variables"]}
    return str(name).startswith(("pdf_", "has_pdf_")) and name not in owned


def _valid_record(record, target_root=None):
    """The entries of a step record that have the expected shape (others are ignored, with a warning)."""
    import warnings

    if record is None:
        return {}
    good, bad = {}, []
    if not isinstance(record, dict):
        bad = [record]
    else:
        for node, entry in record.items():
            ok = (
                node in REDO_DEPENDENCIES
                and isinstance(entry, dict)
                and all(
                    isinstance(entry.get(k, []), list)
                    and all(isinstance(n, str) for n in entry.get(k, []))
                    for k in ("arrays", "attributes")
                )
            )
            if ok:
                good[node] = entry
            else:
                bad.append(node)
    if bad:
        warnings.warn(
            f"{target_root}: the step record has entries that cannot be read"
            f" ({bad!r}); they are ignored",
            RuntimeWarning,
            stacklevel=3,
        )
    return good


def _redo_plan(nodes, arrays, attrs, groups, record=None):
    """What deleting ``nodes`` removes from a run with these ``arrays``, ``attrs`` and ``groups``.

    ``record``: the step record of the run (:py:data:`STEP_RECORD_ATTR`, already
    validated), which adds what each step wrote to what the table lists. Nothing
    is taken from it that the run store keeps for itself (the run marker, the
    run-level and grid attributes, the internal marks, the grid coordinates) or
    that a step which remains owns. Returns ``(arrays, attributes, groups)`` to
    delete, lists in a fixed order.
    """
    nodes = set(nodes)
    record = record or {}
    kept = [n for n in REDO_DEPENDENCIES if n not in nodes]

    def listed(node, kind):
        return set(REDO_DEPENDENCIES[node][kind])

    def recorded(node, kind):
        found = _recorded(record, node, "arrays" if kind == "variables" else kind)
        protected = _GRID_COORDS if kind == "variables" else _PROTECTED_ATTRS
        return found - set(protected)

    # what a step that remains owns is never taken from the record of another
    mine = {
        kind: {n for k in kept for n in listed(k, kind) | recorded(k, kind)}
        for kind in ("variables", "attributes")
    }

    def owns(node, kind):
        return listed(node, kind) | (recorded(node, kind) - mine[kind])

    # a shared variable stays while a step that remains (and is written) owns it
    still = set()
    for name in kept:
        if PRIMARY.get(name) in arrays:
            still |= listed(name, "variables") | recorded(name, "variables")
    names = {v for n in nodes for v in owns(n, "variables")} - still
    gone = [a for a in arrays if a in names]
    if "emission" in nodes:
        gone += [a for a in arrays if _is_term_of_a_study(a) and a not in gone]
    # the grid goes with the last array of the run
    rest = [
        a
        for a in arrays
        if a not in gone and a not in _GRID_COORDS and a not in TAG_RECORD_VARIABLES
    ]
    drop_grid = bool(gone) and not rest
    if drop_grid:
        gone += [a for a in arrays if a in _GRID_COORDS]
    attributes = [a for n in nodes for a in owns(n, "attributes") if a in attrs]
    if drop_grid:
        tag_remains = any(a in arrays and a not in gone for a in TAG_RECORD_VARIABLES)
        attributes += [
            a
            for a in _GRID_ATTRS
            if a in attrs and not (a == "Conventions" and tag_remains)
        ]
    wanted = [g for n in nodes for g in REDO_DEPENDENCIES[n]["groups"]]
    return gone, sorted(set(attributes)), [g for g in wanted if g in groups]


def _mark_for_deletion(loc, group, arrays, groups, present, storage_options):
    """Mark the arrays and the groups (with every group inside) that are being deleted."""
    with _quiet_zarr():
        root = _open_zarr_group(loc, group, storage_options, mode="a")
        for name in arrays:
            root[name].attrs[INCOMPLETE_ATTR] = True
    for child in sorted(  # a deleted group and every group inside it
        {c for c in present for g in groups if c == g or c.startswith(f"{g}/")}
    ):
        storage.set_group_attrs(
            loc.store,
            {INCOMPLETE_ATTR: True},
            group=f"{group}/{child}",
            storage_options=storage_options,
        )


def delete_from_step(target_root, step, *, storage_options=None):
    """Delete one step of a run and every step that depends on it; keep what is upstream.

    For recomputing a part of a run (another convolution method, another sigma)
    without deleting the whole run: ``delete_from_step(run, "parameters")``
    deletes the parameters, the states and the tracks and keeps the differences,
    the emission terms and the combined pdf. The run is still only added to:
    nothing is replaced, the steps are written again after the deletion.

    ``step`` is a key of :py:data:`REDO_DEPENDENCIES` (the steps of
    :py:data:`STEPS`, plus ``model_grid``, ``tide_source``, ``parameters`` and
    ``tracks``); that table says what each step owns (variables, attributes,
    child groups, tracks) and what comes after it. ``initial``, ``final`` and
    ``mask`` stay while ``emission`` or ``combined`` remains; the grid
    coordinates stay while another array of the run remains; arrays, groups and
    attributes that no step owns are never deleted. The files folder of the run
    (:py:func:`files_root`), the sibling runs and the rest of the store are not
    touched.

    It has the guards of :py:func:`delete_run` (:py:class:`RunStoreError`): only
    a run of a project store written by this module (never a store or a plain
    folder, whose runs are not deleted by pangeo-fish), no symbolic links, no
    other runs inside. Do not call it while the run is written.

    The run is first locked and its attributes are hidden in one write (the steps
    :py:data:`REDO_ATTR`, the attributes :py:data:`PENDING_ATTR`); then what is
    deleted is marked (arrays and child groups :py:data:`INCOMPLETE_ATTR`) and the
    run's metadata is consolidated, so a reader
    leaves it out (with a warning) as soon as the deletion starts; nothing can
    be written to the run until it is finished. Then it is deleted, the marks
    are removed and the metadata is consolidated again. If the deletion
    stops, call it again (with the same step, or another: both are deleted).

    Deleting a step the run does not have still deletes the steps that come after
    it that the run has (adding a term means combining again: ``"bathy"`` on a run
    without bathymetry deletes ``combined``, ``parameters``, ``states`` and
    ``tracks``). It is a no-op, with nothing touched and empty lists returned, only
    when neither the step nor any step after it has anything in the run. An unknown ``step`` raises ``ValueError``; a run
    that does not exist ``FileNotFoundError``; a run whose deletion by
    :py:func:`delete_run` stopped :py:class:`RunStoreError`.

    Returns
    -------
    dict
        ``{"steps", "variables", "attributes", "groups", "unrecorded_steps"}``: the
        steps and what they owned, as deleted by this call (``"steps"`` is empty
        for a no-op). ``unrecorded_steps`` are written steps without a record of
        what they wrote (:py:data:`STEP_RECORD_ATTR`, runs of earlier versions):
        for them only the variables and attributes the table lists were deleted,
        so an attribute or variable that no table entry lists may be left.
    """
    if step not in REDO_DEPENDENCIES:
        raise ValueError(
            f"unknown step {step!r}; one of {sorted(REDO_DEPENDENCIES)}"
            " (see pangeo_fish.runstore.REDO_DEPENDENCIES)"
        )
    loc, group, _, _ = _checked_run(target_root, "delete_from_step", storage_options)
    raw = storage.get_group_attrs(
        loc.store, group=group, storage_options=storage_options
    )
    if DELETING_ATTR in raw:
        raise RunStoreError(_deleting_message(target_root))
    pending_nodes = _redo_nodes(raw.get(REDO_ATTR, []))
    if pending_nodes is None:
        raise RunStoreError(_unreadable_redo_message(target_root, raw[REDO_ATTR]))
    nodes = _redo_closure({step} | set(pending_nodes))
    arrays = _array_names(loc, group, storage_options)
    children = _child_groups(loc, group, storage_options)
    present = {c[len(group) + 1 :] for c in children}
    attributes = _clean_attrs(raw) | {
        a: raw[a] for a in raw.get(PENDING_ATTR, []) if a in raw
    }
    record = _valid_record(raw.get(STEP_RECORD_ATTR), target_root)
    gone, lost, groups = _redo_plan(nodes, arrays, attributes, present, record)
    # steps written without a record (runs of earlier versions): only what the
    # table lists is deleted for them
    unrecorded = sorted(
        n
        for n in nodes
        if PRIMARY.get(n) in arrays and not _recorded(record, n, "arrays")
    )
    if unrecorded and (gone or lost or groups):
        import warnings

        warnings.warn(
            f"{target_root}: the steps {unrecorded} were written without a step"
            " record (an earlier version): only the variables and attributes the"
            " table lists are deleted for them; an attribute or an extra array"
            " they wrote may remain and then refuse the next write (delete_run"
            " is the way out)",
            RuntimeWarning,
            stacklevel=2,
        )
    if not (gone or lost or groups or REDO_ATTR in raw):
        return {
            "steps": [],
            "variables": [],
            "attributes": [],
            "groups": [],
            "unrecorded_steps": [],
        }
    # 1. lock the run and list the attributes first, in one write: whatever stops
    # after this leaves a run that nothing can be written to and that the next
    # call finishes; then mark the arrays and groups, then consolidate
    pending = sorted(set(raw.get(PENDING_ATTR, [])) | set(lost))
    _put_group_attrs(  # one put: one metadata write carries both
        loc,
        group,
        raw | {REDO_ATTR: sorted(nodes)} | ({PENDING_ATTR: pending} if pending else {}),
        storage_options,
    )
    _mark_for_deletion(loc, group, gone, groups, present, storage_options)
    consolidate_run(target_root, storage_options=storage_options)
    _consolidate_ancestors(loc, group, storage_options)
    # 2. delete it
    _delete_arrays(loc, group, gone, storage_options)
    for child in groups:
        _delete_group(loc, f"{group}/{child}", storage_options)
        parent = child.rpartition("/")[0]
        parent = f"{group}/{parent}" if parent else ""
        if parent and _group_exists(loc, parent, storage_options):
            if not _child_groups(loc, parent, storage_options) and not (
                storage.get_group_attrs(
                    loc.store, group=parent, storage_options=storage_options
                )
            ):
                _delete_group(loc, parent, storage_options)  # e.g. an empty sources/
    # the metadata no longer lists what was deleted (the marks are still there)
    consolidate_run(target_root, storage_options=storage_options)
    _consolidate_ancestors(loc, group, storage_options)
    # 3. the marks go, the metadata is rewritten without them
    kept = {k: v for k, v in raw.items() if k not in lost}
    if record:
        kept[STEP_RECORD_ATTR] = {k: v for k, v in record.items() if k not in nodes}
    _put_group_attrs(loc, group, _clean_attrs(kept), storage_options)
    consolidate_run(target_root, storage_options=storage_options)
    _consolidate_ancestors(loc, group, storage_options)
    if "tide_variants" in nodes:  # the methods listed follow the arrays that remain
        _sync_tide_methods(target_root, storage_options)
    return {
        "steps": sorted(nodes),
        "variables": gone,
        "attributes": lost,
        "groups": groups,
        "unrecorded_steps": unrecorded,
    }


def prepare_run(target_root, *, overwrite=False, redo_from=None, storage_options=None):
    """Return ``target_root``; delete the run, or part of it, first if asked to.

    For the first cells of a notebook that is run from the top again: a run is
    only added to (:py:func:`write_step` refuses a variable the run already has),
    so a recomputation either goes to a new run or deletes what was written.
    With ``overwrite=True`` the whole run is deleted first if it exists
    (:py:func:`delete_run`, with its guards). With ``redo_from="<step>"`` only
    that step and the steps that depend on it are deleted
    (:py:func:`delete_from_step`, see :py:data:`REDO_DEPENDENCIES`), so the
    upstream steps are kept; the cells that write them must then be skipped, as
    when a notebook is resumed in the middle. Both together are an error
    (``ValueError``). With the defaults nothing is deleted, so a notebook
    resumed in the middle reads what is stored.
    """
    if overwrite and redo_from is not None:
        raise ValueError(
            "overwrite=True deletes the whole run and redo_from deletes one step"
            " and what depends on it: give one of them"
        )
    if redo_from is not None and redo_from not in REDO_DEPENDENCIES:
        raise ValueError(
            f"unknown step {redo_from!r}; one of {sorted(REDO_DEPENDENCIES)}"
        )
    if overwrite or redo_from is not None:
        loc = run_location(target_root)
        option = "overwrite=True" if overwrite else "redo_from"
        if not loc.group:
            raise RunStoreError(
                f"{option} works only for a run of a project store"
                f" (<project>.zarr/<tag>/<experiment>, see run_path); {target_root}"
                " is a plain folder. How a plain folder holds a run is not decided"
                " yet, so it is never deleted by pangeo-fish: use a run of a project"
                " store, another folder, or delete the folder yourself"
            )
        if _group_exists(loc, loc.group, storage_options):
            if overwrite:
                delete_run(target_root, storage_options=storage_options)
            else:
                delete_from_step(
                    target_root, redo_from, storage_options=storage_options
                )
    return target_root
