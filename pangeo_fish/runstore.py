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
    return xr.open_dataset(
        store,
        engine="zarr",
        group=group,
        chunks={},
        storage_options=storage_options,
        inline_array=True,
    )


def _check_same_coords(existing, ds):
    """The new variables must be on the run's time and cells."""
    for name in ("time", "cell_ids", "zuniq"):
        if name in existing.coords and name in ds.coords:
            a, b = existing[name].values, ds[name].values
            if a.shape != b.shape or not np.array_equal(a, b):
                raise ValueError(
                    f"the {name!r} of the new variables differ from the run's: write"
                    " them to another experiment, or as a source"
                    " (pangeo_fish.runstore.write_source)"
                )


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


def _delete_arrays(loc, group, names, storage_options):
    import zarr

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
    root = zarr.open_group(
        storage.zarr_store(loc.store, storage_options), path=parent, mode="a"
    )
    del root[name]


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
    keep their name). The first step creates the group; the next ones add their
    variables, which must be on the same ``time`` and cells. Writing a step again
    replaces its variables (deleted, then written: a new dtype or chunking is
    fine). The attributes and child groups of the run (``model_grid``,
    ``sources``, ``tracks``) are kept. The run group's metadata is consolidated.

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
        Delete all the variables and coordinates of the run group and its
        ``tracks`` first (its attributes, ``model_grid`` and ``sources`` stay),
        e.g. when the run is recomputed with other settings that change its
        ``time`` or cells.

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
    ds = ds.rename(names)
    if isinstance(ds.attrs.get("sources"), (list, tuple)):
        # the terms combined, by their names in the store (``pdf`` -> ``pdf_temperature``)
        store_names = {v: k for k, v in TERMS.items()}
        ds = ds.assign_attrs(
            sources=[store_names.get(str(n), str(n)) for n in ds.attrs["sources"]]
        )
    loc = run_location(target_root)
    group = _group(loc)
    mode, kept_attrs = "w", {}
    replaced = []
    if _group_exists(loc, group, storage_options):
        # never "w": it would delete the child groups of the run
        mode = "a"
        # xarray replaces the group attributes: keep those of the run
        kept_attrs = storage.get_group_attrs(
            loc.store, group=group, storage_options=storage_options
        )
        stored = _array_names(loc, group, storage_options)
        if reset:
            replaced = stored
        elif stored:
            existing = _open_group_dataset(loc, group, storage_options)
            _check_same_coords(existing, ds)
            coords = set(existing.coords)
            existing.close()
            # the variables of the step are replaced (dtype or chunks may differ)
            replaced = [n for n in ds.data_vars if n in stored and n not in coords]
    if reset:
        # everything stored goes: keep in memory what reads it
        ds, small = _detach_from_replaced(ds, replaced, loc, group, check=replaced)
        _delete_arrays(loc, group, replaced, storage_options)
        # the tracks were decoded from the previous computation (and may be on
        # its time): they go too; model_grid and sources are inputs and stay
        _delete_group(loc, _group(loc, "tracks"), storage_options)
        first, last = list(ds.data_vars), []
    else:
        ds, small = _detach_from_replaced(ds, replaced, loc, group)
        # 1. the large and new variables, while the small replaced arrays
        #    (``mask``, ``initial``, ...) still exist: lazy variables may read them
        first = [n for n in ds.data_vars if not (n in small and n in replaced)]
        last = [n for n in ds.data_vars if n in small and n in replaced]
        _delete_arrays(loc, group, [n for n in first if n in replaced], storage_options)
    written_attrs = {}
    for names, delete in ((first, False), (last, True)):
        if not names:
            continue
        if delete:
            # 2. the small replaced variables, already in memory
            _delete_arrays(loc, group, names, storage_options)
        written = storage.write_healpix_zarr(
            ds[names],
            loc.store,
            group=group,
            storage_options=storage_options,
            mode=mode,
            time_chunk=time_chunk,
            consolidated=False,
        )
        written_attrs.update(written.attrs)
        mode = "a"
    kept = {k: v for k, v in kept_attrs.items() if k not in written_attrs}
    storage.set_group_attrs(loc.store, kept, group=group, storage_options=storage_options)
    consolidate_run(target_root, storage_options=storage_options)
    return open_run(target_root, storage_options=storage_options)[list(ds.data_vars)]


def _zarr_array_in(obj, depth=8):
    """The zarr array behind an xarray lazy array (``None`` if not found)."""
    for _ in range(depth):
        if obj is None:
            return None
        if hasattr(obj, "store_path"):
            return obj
        obj = getattr(obj, "array", None) or getattr(obj, "_array", None)
    return None


def _normalized(location):
    """A location (local path or URL) in one comparable form."""
    import os

    location = str(location)
    if location.startswith("file://"):
        location = location[len("file://") :]
    if "://" in location:
        return location.split("://", 1)[1].strip("/")
    return os.path.realpath(location)


def _array_location(array):
    """The location of a zarr array: its store's root or path, then its path."""
    store, path = array.store_path.store, str(array.store_path.path)
    root = getattr(store, "root", None)  # LocalStore
    if root is None:
        root = getattr(store, "path", None)  # FsspecStore
    if root is None:
        return None
    return _normalized("/".join(p for p in (str(root).rstrip("/"), path) if p))


def _reads_stored(var, loc, group, names):
    """Whether the lazy ``var`` reads one of the arrays ``names`` of ``group``.

    Looks at the dask layers xarray creates when it opens a variable
    (``open_dataset-<name>-<token>``) and at the store and path of the zarr array
    behind them. A layer whose array cannot be found counts by its name.
    """
    data = getattr(var, "variable", var)._data
    if not hasattr(data, "__dask_graph__"):
        return False
    wanted = {
        _normalized("/".join(p for p in (str(loc.store).rstrip("/"), group, name) if p))
        for name in names
    }
    graph = data.__dask_graph__()
    for layer_name, layer in getattr(graph, "layers", {}).items():
        if not str(layer_name).startswith("open_dataset-"):
            continue
        task = next(iter(layer.values()), None)
        arrays = [
            _zarr_array_in(getattr(arg, "value", arg))
            for arg in getattr(task, "args", ())
        ]
        arrays = [a for a in arrays if a is not None]
        if not arrays:
            if any(str(layer_name).startswith(f"open_dataset-{n}-") for n in names):
                return True
            continue
        for array in arrays:
            location = _array_location(array)
            if location is None or location in wanted:  # unknown store: be safe
                return True
    return False


def _detach_from_replaced(ds, replaced, loc, group, check=None):
    """Load what must not be read from arrays that are about to be deleted.

    The variables and coordinates without a time dimension (``initial``,
    ``mask``, ``latitude``, ...) are small: they are always loaded. A variable
    with a time dimension is loaded only if it reads a replaced array of the
    same group (e.g. ``pdf_combined`` opened, modified and written back), since
    deleting that array first would leave the lazy variable without its data.
    ``check`` overrides the arrays looked for in the lazy variables (all the
    replaced ones for a reset). Returns the dataset and the names of the small
    variables.
    """
    ds = ds.copy()
    small = {n for n, v in ds.variables.items() if "time" not in v.dims}
    for name in small:
        ds.variables[name].load()
    looked_for = check if check is not None else [n for n in replaced if n not in small]
    if looked_for:
        for name, var in ds.data_vars.items():
            if name not in small and _reads_stored(var, loc, group, looked_for):
                ds[name] = var.load()
    return ds, small


def _array_names(loc, group, storage_options):
    import zarr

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
    ``pdf_tide`` (those that were written) and ``initial``, ``final``, ``mask``:
    the input of :py:func:`pangeo_fish.helpers.normalize_pdf`, which multiplies
    the terms (pass ``excluded_pdf`` to leave some out). For runs of earlier
    versions, ``total_pdf.zarr``.
    """
    loc = run_location(target_root)
    group = _group(loc)
    if _group_exists(loc, group, storage_options):
        run = storage.open_healpix_zarr(
            loc.store, group=group, storage_options=storage_options, chunks=chunks
        )
        names = {k: v for k, v in TERMS.items() if k in run.data_vars}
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
    if _group_exists(loc, group, storage_options):
        # the child group is written anew: keep in memory what reads it
        stored = _array_names(loc, group, storage_options)
        ds = ds.copy()
        for var_name, var in ds.variables.items():
            if _reads_stored(var, loc, group, stored):
                ds.variables[var_name].load()
    if step is not None and storage.grid_kind(ds) is not None:
        # large stores: write by blocks of ``step`` time steps
        prepared = storage.with_dggs_metadata(ds)
        cells = prepared.attrs["dggs"]["spatial_dimension"]
        storage.write_time_blocks(
            prepared.chunk({cells: -1}),
            loc.store,
            step=step,
            group=group,
            storage_options=storage_options,
            time_dim=f"{prefix}_time",
            time_chunk=time_chunk,
        )
        storage.set_group_attrs(
            loc.store, prepared.attrs, group=group, storage_options=storage_options
        )
        consolidate_run(target_root, storage_options=storage_options)
        return prepared
    if storage.grid_kind(ds) is not None:
        written = storage.write_healpix_zarr(
            ds,
            loc.store,
            group=group,
            storage_options=storage_options,
            time_chunk=time_chunk,
            consolidated=False,
        )
    else:
        written = storage.write_plain_zarr(
            ds,
            loc.store,
            group=group,
            storage_options=storage_options,
            time_chunk=time_chunk,
            consolidated=False,
        )
    consolidate_run(target_root, storage_options=storage_options)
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
    import zarr

    root = zarr.open_group(
        storage.zarr_store(loc.store, storage_options, read_only=True),
        path=group or "",
        mode="r",
        use_consolidated=False,
    )
    found = []

    def walk(g, prefix):
        for name, child in g.groups():
            path = f"{prefix}/{name}" if prefix else name
            found.append(path)
            walk(child, path)

    walk(root, group or "")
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
