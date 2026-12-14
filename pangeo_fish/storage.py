"""HEALPix Zarr stores of the workflow: one metadata path, one writer, one reader.

Every store is written in **Zarr format 3** with consolidated metadata, the CF
attributes of :py:data:`pangeo_fish.dggs.CF_ATTRS` and the
`Zarr DGGS convention v1 <https://github.com/zarr-conventions/dggs/blob/v1/README.md>`_
(``dggs`` and ``zarr_conventions`` group attributes), so that viewers such as
GridLook can open a store, or one group of a store, on its own.

Two kinds of HEALPix grids are supported:

- fixed level: a ``cell_ids`` coordinate whose attributes give ``level``,
  ``indexing_scheme`` (``"nested"`` or ``"ring"``) and ``ellipsoid``;
- mixed levels: a ``zuniq`` coordinate (the level is encoded in the id, see
  ``healpix_geo.zuniq``), written with ``refinement_level = null`` and
  ``indexing_scheme = "zuniq"``.

The storage chunks of the maps hold one time step by default (``time_chunk=1``).
Along the cells:

- fixed-level **nested** grids follow the Grid4Earth standard: one storage chunk
  is one nested parent cell at ``chunk_level``, holding all its
  ``4**(level - chunk_level)`` children (the ``healpix_cell_dense`` layout of
  GRID4EARTH healpix-convert). By default ``chunk_level = level - 9``
  (:py:data:`DEFAULT_CHUNK_DEPTH`; ``4**9 = 262144`` cells per chunk, 1 MiB in
  float32, 2 MiB in float64; at least level 0), and a grid of at most
  ``4**9`` cells is written in one chunk along the cells, without parent cells
  or added cells. Pass ``chunk_level`` to :py:func:`write_healpix_zarr` or
  :py:func:`prepare_dggs_zarr` to use parent cells at that level whatever the
  size of the grid. A regional grid does not fill its parents: the missing
  children of the parents it touches are added
  (NaN for floats, 0 for integers, ``False`` for booleans) and marked by the
  boolean coordinate :py:data:`PADDING` (``True`` on the added cells; its
  ``chunk_level`` attribute, which only this module writes, records the chunk
  level: :py:func:`has_padding`). Parents without any cell
  of the grid are not written. :py:func:`open_healpix_zarr` and the readers of
  :py:mod:`pangeo_fish.runstore` leave the added cells out (:py:func:`drop_padding`),
  so they return the cells that were written; a plain ``xarray.open_zarr`` or a
  viewer sees them as missing values. ``cell_ids`` must be in ascending order
  (the order of nested ids); unsorted ids keep the size-based chunks below. So do
  a dataset that has a variable named ``padding`` of its own (it is data, kept as
  it is) and, without ``chunk_level``, a very sparse grid: when the parent cells
  would hold more than :py:data:`MAX_PADDING_RATIO` (8) stored cells per cell of
  the grid, the dense layout is not used (``chunk_summary`` shows the choice).
- ring and mixed-level (``zuniq``) grids: all the cells of a map stay in one chunk
  unless one map is larger than ``target_chunk_bytes`` (64 MiB), in which case
  the cells are split into nearly equal chunks. This is provisional for
  ``zuniq``: the chunking of zuniq data is not yet decided by Grid4Earth.

``time_chunk`` applies to the *maps* only: the arrays that have the cell
dimension, or (writers without a grid) a non-time dimension larger than
:py:data:`SMALL_DIM` (16). Every other array with a time dimension (``time`` or
``<prefix>_time``) is a time series (``filled_leaves``, ``model_time``, the
columns of a track, ``(time, bounds)`` windows ...): it is stored in one chunk
along time (bounded by ``target_chunk_bytes``), so that a viewer reads it in one
request instead of one request per step. Stores written before this rule keep
one chunk per step for these series (``mode="a"`` keeps the chunks an array
already has): call :py:func:`rechunk_time_series` on such a store, or on each
run of it, to rewrite the series in one chunk (the values do not change).

The layout of the outputs of a run (``<project>.zarr/<tag>/<experiment>``) is in
:py:mod:`pangeo_fish.runstore`.
"""

from math import gcd
from numbers import Integral

import numpy as np

from pangeo_fish.dggs import (
    _GRID_KEYS,
    canonical_ellipsoid,
    with_cf_attrs,
    with_grid_attrs,
)

ZARR_FORMAT = 3

#: Default number of time steps per storage chunk (one map per chunk). Read at call
#: time: set ``pangeo_fish.storage.DEFAULT_TIME_CHUNK`` to change it for a session.
DEFAULT_TIME_CHUNK = 1

#: A non-time dimension up to this size does not make an array a map (``bounds``,
#: ``(time, 2)`` windows): such arrays are stored in one chunk along time.
SMALL_DIM = 16

#: Default upper bound (64 MiB) for one storage chunk of a HEALPix store.
DEFAULT_TARGET_CHUNK_BYTES = 64 * 2**20

#: Levels between a fixed-level nested grid and the parent cells of its storage
#: chunks when no ``chunk_level`` is given: ``chunk_level = level - 9``, one chunk
#: holds ``4**9 = 262144`` cells (1 MiB in float32; ``chunk_level_offset`` of
#: healpix-convert). A grid of at most ``4**DEFAULT_CHUNK_DEPTH`` cells is one
#: chunk along the cells, without parent cells. Read at call time.
DEFAULT_CHUNK_DEPTH = 9

#: Boolean coordinate (on the cells) of a store with parent-cell chunks: ``True``
#: on the cells added to fill the parent cells, which are not part of the data.
PADDING = "padding"

#: In automatic mode (no ``chunk_level``) a grid keeps size-based chunks when its
#: parent cells would hold more than this many stored cells per cell of the grid
#: (a very sparse grid would otherwise be written 100 or 1000 times larger).
MAX_PADDING_RATIO = 8

_DGGS_CONVENTION = {
    "uuid": "7b255807-140c-42ca-97f6-7a1cfecdbc38",
    "name": "dggs",
    "schema_url": "https://raw.githubusercontent.com/zarr-conventions/dggs/refs/tags/v1/schema.json",
    "spec_url": "https://github.com/zarr-conventions/dggs/blob/v1/README.md",
    "description": "Discrete Global Grid Systems convention for zarr",
}

#: zarr lists the stores of earlier versions (Zarr 2) and other files next to a
#: run group as "not recognized as a component of a Zarr hierarchy".
_NOT_RECOGNIZED = ".*not recognized as a component of a Zarr hierarchy.*"


def _quiet(func):
    """Run ``func`` without the warnings of :py:data:`_NOT_RECOGNIZED`."""
    import functools

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        import warnings

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=_NOT_RECOGNIZED)
            return func(*args, **kwargs)

    return wrapper


def zarr_store(store, storage_options=None, *, read_only=False):
    """Return ``store`` as an object that Zarr-Python opens (path, URL or store).

    URLs (``s3://...``, ``https://...``) become an fsspec store with
    ``storage_options``; local paths and store objects are returned as they are.
    """
    if isinstance(store, str) and "://" in store:
        from zarr.storage import FsspecStore

        return FsspecStore.from_url(
            store, storage_options=storage_options or {}, read_only=read_only
        )
    return str(store) if hasattr(store, "__fspath__") else store


def _clear_encodings(ds):
    """Drop inherited storage encodings (chunks, codecs, fill values).

    Keep the CF time encoding, including the on-disk dtype paired with units.
    """
    ds = ds.copy(deep=False)
    for var in ds.variables.values():
        keep = {k: v for k, v in var.encoding.items() if k in ("units", "calendar")}
        if var.dtype.kind in "Mm" and "units" in keep:
            # Xarray requires units and dtype together for chunked time arrays.
            dtype = var.encoding.get("dtype")
            if dtype is None:
                keep.pop("units")
            else:
                keep["dtype"] = dtype
        var.encoding = keep
    return ds


@_quiet
def write_time_blocks(
    ds,
    store,
    *,
    step,
    group=None,
    storage_options=None,
    time_dim="time",
    time_chunk=None,
    target_chunk_bytes=DEFAULT_TARGET_CHUNK_BYTES,
):
    """Write bounded, chunk-aligned time regions and time-independent variables.

    Used by writers that cannot hold all time steps in memory (the tide stores).
    The storage chunks hold ``gcd(time_chunk, step)`` time steps (``time_chunk``
    defaults to :py:data:`DEFAULT_TIME_CHUNK`), so that every region of ``step``
    time steps ends on chunk boundaries (``safe_chunks`` stays enabled). The
    final, partial chunk is allowed.

    As in :py:func:`prepare_dggs_zarr`, the time series (arrays without the cells,
    see the module docstring) are one chunk along time: they cannot be written by
    regions of ``step`` steps, so they are written whole, with the time-independent
    variables, after the regions (``target_chunk_bytes`` bounds one chunk of a
    series). The series are written last: after a crash in the middle of the
    write they are still at their fill values, while the regions already written
    hold data.
    """
    if not isinstance(step, int) or step <= 0:
        raise ValueError("step must be a positive integer")
    chunk = gcd(resolve_time_chunk(time_chunk), step)
    spatial = ds.attrs.get("dggs", {}).get("spatial_dimension")
    ds = _clear_encodings(
        _chunk_variables(
            ds, {time_dim: chunk}, int(target_chunk_bytes), spatial=spatial
        )
    )
    kw = dict(
        group=group,
        storage_options=storage_options,
        zarr_format=ZARR_FORMAT,
        consolidated=False,
    )
    ds.to_zarr(store, mode="w", compute=False, **kw)
    static = [
        name
        for name in ds.variables
        if time_dim not in ds[name].dims
        or (
            name not in ds.xindexes  # the time index is written with the regions
            and not _is_map(ds[name].variable, [time_dim], spatial)
        )
    ]
    temporal = ds.drop_vars(static)
    for start in range(0, ds.sizes[time_dim], step):
        end = min(start + step, ds.sizes[time_dim])
        temporal.isel({time_dim: slice(start, end)}).to_zarr(
            store, mode="r+", region={time_dim: slice(start, end)}, **kw
        )
    if static:
        # Dataset selection also carries coordinates whose dimensions still fit.
        ds.drop_vars(temporal.variables).to_zarr(store, mode="a", **kw)


def _with_dggs_attrs(ds):
    """Return ``ds`` with the DGGS grid attributes written on ``cell_ids``.

    The attributes (``grid_name``, ``level``, ``indexing_scheme`` and, when set,
    ``ellipsoid``) are taken from the xdggs index when the dataset has one, else
    from the existing ``cell_ids`` attributes. Unlike
    :py:func:`pangeo_fish.dggs.with_grid_attrs` (used when a store is written),
    a missing ellipsoid stays missing, so in-memory datasets and the HMM cache
    keep their grid as given.
    """
    if "cell_ids" not in ds.variables:
        return ds

    try:
        grid_attrs = ds.dggs.grid_info.to_dict()
    except Exception:
        attrs = ds["cell_ids"].attrs
        if "level" not in attrs:
            return ds
        grid_attrs = {
            "grid_name": attrs.get("grid_name", "healpix"),
            "level": int(attrs["level"]),
            "indexing_scheme": attrs.get("indexing_scheme", "nested"),
        }
        if attrs.get("ellipsoid") is not None:
            grid_attrs["ellipsoid"] = attrs["ellipsoid"]

    # xdggs 0.7 gives the parameters of the ellipsoid, xdggs 0.6 its name
    if grid_attrs.get("ellipsoid") is not None:
        grid_attrs["ellipsoid"] = canonical_ellipsoid(grid_attrs["ellipsoid"])

    ds = ds.copy()
    ds["cell_ids"].attrs.update(grid_attrs)
    return ds


def _numeric_ellipsoid(ellipsoid):
    """The ellipsoid as the object of the DGGS convention (numeric parameters)."""
    import healpix_geo.ellipsoid

    ellipsoid = canonical_ellipsoid(ellipsoid)
    name = ellipsoid if isinstance(ellipsoid, str) else None
    if name is not None:
        ellipsoid = healpix_geo.ellipsoid.resolve(name)
    ellipsoid = {k: v for k, v in dict(ellipsoid).items() if k != "name"}
    if "semimajor_axis" in ellipsoid:
        ellipsoid["semi_major_axis"] = ellipsoid.pop("semimajor_axis")
    if "semiminor_axis" in ellipsoid:
        ellipsoid["semi_minor_axis"] = ellipsoid.pop("semiminor_axis")
    ellipsoid = {k: float(v) for k, v in ellipsoid.items()}
    ellipsoid["name"] = name or "custom"
    return ellipsoid


def grid_kind(ds):
    """``"fixed"`` (``cell_ids`` with a level), ``"zuniq"`` (mixed levels) or ``None``."""
    if "zuniq" in ds.coords and ds["zuniq"].ndim == 1:
        return "zuniq"
    if "cell_ids" in ds.coords and ds["cell_ids"].ndim == 1:
        return "fixed"
    return None


def _fixed_level_metadata(ds):
    attrs = ds.cell_ids.attrs
    level = attrs.get("level")
    scheme = attrs.get("indexing_scheme")
    if attrs.get("grid_name") != "healpix" or scheme not in {"nested", "ring"}:
        raise ValueError("a fixed-level HEALPix nested or ring grid is required")
    if not isinstance(level, Integral) or not 0 <= level <= 29:
        raise ValueError("HEALPix level must be an integer between 0 and 29")
    ids = ds.cell_ids.values
    if ids.dtype.kind not in "iu" or ids.size == 0:
        raise ValueError("cell_ids must contain nonempty integer HEALPix indices")
    if np.any(ids < 0) or np.any(ids >= 12 * 4 ** int(level)):
        raise ValueError("cell_ids are outside the HEALPix grid")
    if np.unique(ids).size != ids.size:
        raise ValueError("cell_ids must be unique")
    # xdggs passes every attribute of ``cell_ids`` to the grid constructor, so
    # anything else (e.g. the ``lat``/``lon`` rotation keys) would make the store
    # undecodable by plain xdggs. Keep only the grid attributes.
    ds["cell_ids"].attrs = {key: attrs[key] for key in _GRID_KEYS if key in attrs}
    return {
        "name": "healpix",
        "refinement_level": int(level),
        "indexing_scheme": scheme,
        "ellipsoid": _numeric_ellipsoid(attrs.get("ellipsoid")),
        "spatial_dimension": ds.cell_ids.dims[0],
        "coordinate": "cell_ids",
        "compression": "none",
    }


def _zuniq_metadata(ds):
    import healpix_geo.zuniq

    ids = ds.zuniq.values
    if ids.dtype.kind not in "iu" or ids.size == 0:
        raise ValueError("zuniq must contain nonempty integer HEALPix indices")
    if np.unique(ids).size != ids.size:
        raise ValueError("zuniq ids must be unique")
    try:
        healpix_geo.zuniq.to_nested(ids.astype("uint64"))
    except Exception as error:
        raise ValueError(f"zuniq ids cannot be decoded: {error}") from error
    attrs = dict(ds.zuniq.attrs)
    ds["zuniq"].attrs = {"long_name": "HEALPix zuniq cell id (level encoded in the id)"}
    # always recorded (WGS84, with a warning, when the dataset gives none): the
    # leaf centres and the movement kernel depend on it
    ellipsoid = canonical_ellipsoid(attrs.get("ellipsoid"))  # warns once if missing
    ds["zuniq"].attrs["ellipsoid"] = ellipsoid
    return {
        "name": "healpix",
        "refinement_level": None,
        "indexing_scheme": "zuniq",
        "ellipsoid": _numeric_ellipsoid(ellipsoid),
        "spatial_dimension": ds.zuniq.dims[0],
        "coordinate": "zuniq",
        "compression": "none",
    }


def with_dggs_metadata(ds):
    """Return ``ds`` with the full HEALPix metadata, ready to be written to Zarr.

    For a fixed-level grid: the canonical grid attributes on ``cell_ids`` (its
    other attributes, which xdggs would read as grid parameters, are dropped).
    For a mixed-level grid: checks the ``zuniq`` ids. In both cases: the CF
    attributes of the known variables and ``Conventions``, the Zarr DGGS v1 group
    attributes (``dggs`` and ``zarr_conventions``), cleared encodings and the cells
    last. Chunks are not changed. The input dataset is not modified.
    """
    import xarray as xr

    if isinstance(ds, xr.DataArray):
        ds = ds.to_dataset()
    kind = grid_kind(ds)
    if kind is None:
        raise ValueError("a one-dimensional cell_ids or zuniq coordinate is required")
    if kind == "fixed":
        ds = with_grid_attrs(ds)
    ds = with_cf_attrs(ds).copy(deep=False)
    dggs = _fixed_level_metadata(ds) if kind == "fixed" else _zuniq_metadata(ds)
    ds.attrs["dggs"] = dggs
    conventions = [
        dict(item)
        for item in ds.attrs.get("zarr_conventions", [])
        if item.get("name") != "dggs" and item.get("uuid") != _DGGS_CONVENTION["uuid"]
    ]
    ds.attrs["zarr_conventions"] = [*conventions, dict(_DGGS_CONVENTION)]
    ds = _clear_encodings(ds)
    return ds.transpose(..., dggs["spatial_dimension"])


def _time_dims(ds):
    """``time`` and the prefixed time dimensions of child groups (``tide_time``)."""
    return [dim for dim in ds.dims if dim == "time" or dim.endswith("_time")]


def _is_map(var, time_dims, spatial=None):
    """Whether ``time_chunk`` applies to ``var``: it has the cell dimension, or a
    non-time dimension larger than :py:data:`SMALL_DIM`."""
    others = [d for d in var.dims if d not in time_dims]
    return (spatial is not None and spatial in var.dims) or any(
        var.sizes[d] > SMALL_DIM for d in others
    )


def _series_chunk(size, row_bytes, target_chunk_bytes):
    """Chunk length along time: all ``size`` steps, or equal chunks of at most the target."""
    limit = max(1, int(target_chunk_bytes // max(row_bytes, 1)))
    n = max(1, -(-size // limit))
    return max(1, -(-size // n))


def _chunk_variables(ds, chunks, target_chunk_bytes, spatial=None):
    """Chunk each variable on its own (a mixed dataset has no common chunks).

    Maps (:py:func:`_is_map`) get ``chunks`` (cells and time). A time series
    (every dimension is a time dimension, or a small one) is one chunk along
    time, or the fewest equal chunks of at most ``target_chunk_bytes``. Index
    coordinates are not chunked.
    """
    time_dims = _time_dims(ds)
    out = {}
    for name, var in ds.variables.items():
        if name in ds.xindexes or not var.dims:
            continue
        if _is_map(var, time_dims, spatial):
            c = {d: chunks[d] for d in var.dims if d in chunks}
        else:
            c = {}
            for d in var.dims:
                if d not in time_dims:
                    continue
                row = var.dtype.itemsize * int(
                    np.prod([s for k, s in var.sizes.items() if k != d])
                )
                c[d] = _series_chunk(var.sizes[d], row, target_chunk_bytes)
        out[name] = var.chunk(c) if c else var
    new = ds.copy(deep=False)
    for name, var in out.items():
        if name in new.coords:
            new = new.assign_coords({name: var})
        else:
            new[name] = var
    return new


def _storage_chunks(ds, dim, target_chunk_bytes, time_chunk):
    """Storage chunks: ``time_chunk`` time steps, and all cells unless a map is too big."""
    time_dims = _time_dims(ds)
    maps = [
        var.dtype.itemsize
        * int(np.prod([size for d, size in var.sizes.items() if d not in time_dims]))
        for var in ds.variables.values()
        if dim in var.dims
    ]
    map_bytes = max(maps) * (time_chunk if time_dims else 1)
    n_cells = ds.sizes[dim]
    if map_bytes <= target_chunk_bytes:
        chunks = {dim: n_cells}
    else:
        bytes_per_cell = map_bytes / n_cells
        max_cells = max(1, int(target_chunk_bytes // bytes_per_cell))
        n_chunks = -(-n_cells // max_cells)
        chunks = {dim: -(-n_cells // n_chunks)}
    for time_dim in time_dims:
        chunks[time_dim] = min(ds.sizes[time_dim], time_chunk)
    return chunks


def resolve_time_chunk(time_chunk=None):
    """``time_chunk``, or :py:data:`DEFAULT_TIME_CHUNK` (read at call time) if ``None``.

    A notebook can raise the chunk of every store it writes with
    ``pangeo_fish.storage.DEFAULT_TIME_CHUNK = 24``.
    """
    return DEFAULT_TIME_CHUNK if time_chunk is None else time_chunk


def _check_chunk_args(time_chunk, target_chunk_bytes, cell_chunk_size=None):
    if not isinstance(time_chunk, Integral) or time_chunk <= 0:
        raise ValueError("time_chunk must be a positive integer")
    if not isinstance(target_chunk_bytes, Integral) or target_chunk_bytes <= 0:
        raise ValueError("target_chunk_bytes must be a positive integer")
    if cell_chunk_size is not None and (
        not isinstance(cell_chunk_size, Integral) or cell_chunk_size <= 0
    ):
        raise ValueError("cell_chunk_size must be None or a positive integer")


def default_chunk_level(level):
    """The chunk level used when none is given: ``max(0, level - DEFAULT_CHUNK_DEPTH)``."""
    return max(0, int(level) - DEFAULT_CHUNK_DEPTH)


def _fill_value(dtype):
    """Value of the cells added to fill a parent cell (as in healpix-convert)."""
    if dtype.kind in "fc":
        return np.nan
    if dtype.kind == "b":
        return False
    if dtype.kind in "mM":
        return np.array("NaT", dtype=dtype)
    if dtype.kind in "US":
        return dtype.type()
    return 0


def has_padding(ds):
    """Whether ``ds`` has the :py:data:`PADDING` coordinate written by this module.

    It is a boolean variable with the ``chunk_level`` attribute. A variable of the
    same name without it (a user's data, as in stores written before) is not
    padding: it is never dropped.
    """
    var = ds.variables.get(PADDING)
    return var is not None and var.dtype == bool and "chunk_level" in var.attrs


def drop_padding(ds):
    """Leave out the cells added to fill the parent-cell chunks (:py:data:`PADDING`).

    Returns ``ds`` unchanged if it has no :py:data:`PADDING` coordinate written by
    this module (:py:func:`has_padding`: stores written without parent-cell
    chunks, or with a user variable of that name). The cells keep their stored order.
    """
    if not has_padding(ds):
        return ds
    added = np.asarray(ds[PADDING].values, dtype=bool)
    dim = ds[PADDING].dims[0]
    ds = ds.drop_vars(PADDING)
    if added.any():
        ds = ds.isel({dim: np.flatnonzero(~added)})
    return ds


def stored_chunk_level(ds):
    """Chunk level of a stored dataset (opened without :py:func:`drop_padding`).

    The ``chunk_level`` attribute of :py:data:`PADDING`; ``False`` for a dataset
    with ``cell_ids`` but without it (:py:func:`has_padding`; written with
    size-based chunks); ``None`` if it has no ``cell_ids``.
    """
    if has_padding(ds):
        return int(ds[PADDING].attrs["chunk_level"])
    if "cell_ids" in ds.variables:
        return False
    return None


def _parents(ids, size):
    """The nested parent cells (``size`` children each) of ``ids``, in unsigned integers."""
    return np.unique(ids.astype("uint64") // np.uint64(size))


def _parent_chunk_level(ds, chunk_level, *, name_taken=False):
    """The chunk level to use for ``ds`` (with its DGGS metadata), or ``None``.

    ``None``: no parent-cell chunks (ring or zuniq grid, unsorted ``cell_ids``,
    ``chunk_level=False``, a variable of the name :py:data:`PADDING` that is data
    (``name_taken``), or no ``chunk_level`` and a grid of at most
    ``4**DEFAULT_CHUNK_DEPTH`` cells or one that parent cells would fill more than
    :py:data:`MAX_PADDING_RATIO` times).
    """
    if chunk_level is False:
        return None
    dggs = ds.attrs["dggs"]
    if dggs["indexing_scheme"] != "nested":
        return None
    level = dggs["refinement_level"]
    ids = ds["cell_ids"].values
    automatic = chunk_level is None
    if automatic:
        if ids.size <= 4**DEFAULT_CHUNK_DEPTH:
            return None  # a small grid: one chunk along the cells
        chunk_level = default_chunk_level(level)
    elif (
        isinstance(chunk_level, bool)
        or not isinstance(chunk_level, Integral)
        or not 0 <= chunk_level <= level
    ):
        raise ValueError(
            f"chunk_level must be an integer between 0 and the level ({level}),"
            " None (default) or False (no parent-cell chunks)"
        )
    if name_taken or (PADDING in ds.variables and not has_padding(ds)):
        return None  # the name of the mask is a variable of the user's
    if ids.size > 1 and not np.all(ids[1:] > ids[:-1]):
        return None
    if automatic:
        size = 4 ** (level - chunk_level)
        if _parents(ids, size).size * size > MAX_PADDING_RATIO * ids.size:
            return None  # too sparse: the dense parents would be far larger
    return int(chunk_level)


def pad_to_parents(ds, chunk_level=None):
    """Fill the parent cells of a fixed-level nested dataset (Grid4Earth chunks).

    ``ds`` has the DGGS metadata (:py:func:`with_dggs_metadata`). Without
    ``chunk_level``, a grid of at most ``4**DEFAULT_CHUNK_DEPTH`` cells is not
    padded (it is one chunk). Otherwise every nested parent cell at
    ``chunk_level`` (default :py:func:`default_chunk_level`) that
    holds a cell of ``ds`` gets all its ``4**(level - chunk_level)`` children, in
    ascending order: the added cells get the fill value of each variable (NaN,
    0 or ``False``) and are marked ``True`` in the coordinate :py:data:`PADDING`.
    A dataset that already has :py:data:`PADDING` is padded again from its own
    cells. The values of the cells of ``ds`` do not change and nothing is
    loaded but ``cell_ids``.

    Returns
    -------
    (xarray.Dataset, int or None)
        The padded dataset and the number of cells per chunk; the dataset as it
        is and ``None`` when parent-cell chunks do not apply (ring or zuniq grid,
        unsorted ``cell_ids``, ``chunk_level=False``, a small grid without
        ``chunk_level``).
    """
    ds = drop_padding(ds)
    if grid_kind(ds) != "fixed":
        return ds, None
    chunk_level = _parent_chunk_level(ds, chunk_level)
    if chunk_level is None:
        return ds, None
    level = ds.attrs["dggs"]["refinement_level"]
    dim = ds.attrs["dggs"]["spatial_dimension"]
    size = 4 ** (level - chunk_level)
    ids = ds["cell_ids"].values
    # unsigned integers throughout: ids above 2**53 must not go through float64
    target = (
        (
            _parents(ids, size)[:, None] * np.uint64(size)
            + np.arange(size, dtype="uint64")
        )
        .ravel()
        .astype(ids.dtype)
    )
    position = np.searchsorted(target, ids)
    added = np.ones(target.size, dtype=bool)
    added[position] = False
    id_attrs = dict(ds["cell_ids"].attrs)
    id_encoding = dict(ds["cell_ids"].encoding)
    work = ds.drop_vars("cell_ids")
    labels = None
    if dim in work.variables:  # a coordinate named like the dimension: kept as data
        labels = work[dim].variable
        work = work.drop_vars(dim)
    fill = {
        name: _fill_value(var.dtype)
        for name, var in work.variables.items()
        if dim in var.dims
    }
    work = work.assign_coords({dim: position}).reindex(
        {dim: np.arange(target.size)}, fill_value=fill
    )
    work = work.drop_vars(dim)
    if labels is not None:
        values = np.full(target.size, _fill_value(labels.dtype), dtype=labels.dtype)
        values[position] = labels.values
        work = work.assign_coords(
            {dim: _variable(dim, values, labels.attrs, labels.encoding)}
        )
    cell_ids = _variable(dim, target, id_attrs, id_encoding)
    padding = _variable(
        dim,
        added,
        {
            "long_name": "cell added to fill a parent-cell storage chunk",
            "comment": "True: not part of the data (see pangeo_fish.storage)",
            "chunk_level": chunk_level,
        },
    )
    work = work.assign_coords({"cell_ids": cell_ids, PADDING: padding})
    return work.transpose(..., dim), size


def chunk_summary(
    grid,
    *,
    chunk_level=None,
    time_chunk=None,
    itemsize=8,
    target_chunk_bytes=DEFAULT_TARGET_CHUNK_BYTES,
):
    """How the maps of a grid will be chunked along the cells, before anything is computed.

    Call it when the zone is made (the cells of a bbox or a polygon, or a leaf
    set), to see what the stores of the runs on it will hold. It applies the
    rule of :py:func:`prepare_dggs_zarr` (see the module docstring) to the cells
    only: nothing is padded, written or loaded but the cell ids.

    Parameters
    ----------
    grid : xarray.Dataset or xarray.DataArray
        Anything with the ``cell_ids`` (fixed level) or ``zuniq`` (mixed levels)
        coordinate of the zone, with its grid attributes.
    chunk_level : int or False, optional
        As for :py:func:`write_healpix_zarr`.
    time_chunk : int, optional
        Time steps per chunk of the maps; default :py:data:`DEFAULT_TIME_CHUNK`.
    itemsize : int, default: 8
        Bytes per value of a map (8: float64, 4: float32).
    target_chunk_bytes : int, default: 64 MiB
        As for :py:func:`write_healpix_zarr` (grids without parent cells).

    Returns
    -------
    dict
        ``grid`` (``"fixed"`` or ``"zuniq"``), ``layout`` (``"parent_cells"``,
        or ``"size"``: all the cells in one chunk, or nearly equal chunks of at
        most ``target_chunk_bytes``), ``level`` (``None`` for zuniq),
        ``chunk_level`` (``None`` without parent cells), ``cells`` (cells of the
        zone), ``cells_per_chunk``, ``chunks_per_map``, ``stored_cells`` (with the
        added cells), ``padding_fraction`` (added / zone cells), ``time_chunk``
        and ``chunk_bytes`` (one chunk of a map).
    """
    import xarray as xr

    time_chunk = resolve_time_chunk(time_chunk)
    _check_chunk_args(time_chunk, target_chunk_bytes)
    if isinstance(grid, xr.DataArray):
        grid = grid.coords.to_dataset()  # the cell ids are among its coordinates
    kind = grid_kind(grid)
    if kind is None:
        raise ValueError("a one-dimensional cell_ids or zuniq coordinate is required")
    coord = "cell_ids" if kind == "fixed" else "zuniq"
    taken = PADDING in grid.variables and not has_padding(grid)
    ds = drop_padding(grid[[coord]].reset_coords()).set_coords(coord)
    ds = with_dggs_metadata(ds.drop_vars([v for v in ds.data_vars]))
    dggs = ds.attrs["dggs"]
    n = ds.sizes[dggs["spatial_dimension"]]
    level = dggs["refinement_level"] if kind == "fixed" else None
    used = (
        _parent_chunk_level(ds, chunk_level, name_taken=taken)
        if kind == "fixed"
        else None
    )
    if used is not None:
        size = 4 ** (level - used)
        n_chunks = int(_parents(ds["cell_ids"].values, size).size)
        stored = n_chunks * size
        layout = "parent_cells"
    else:
        max_cells = max(1, int(target_chunk_bytes // (itemsize * time_chunk)))
        n_chunks = max(1, -(-n // max_cells))
        size = -(-n // n_chunks)
        stored = n
        layout = "size"
    return {
        "grid": kind,
        "layout": layout,
        "level": level,
        "chunk_level": used,
        "cells": int(n),
        "cells_per_chunk": int(size),
        "chunks_per_map": int(n_chunks),
        "stored_cells": int(stored),
        "padding_fraction": (stored - n) / n,
        "time_chunk": int(time_chunk),
        "chunk_bytes": int(size * itemsize * time_chunk),
    }


def _variable(dim, values, attrs, encoding=None):
    import xarray as xr

    var = xr.Variable(dim, values, attrs)
    var.encoding = dict(encoding or {})
    return var


def prepare_dggs_zarr(
    ds,
    *,
    time_chunk=None,
    cell_chunk_size=None,
    target_chunk_bytes=DEFAULT_TARGET_CHUNK_BYTES,
    chunk_level=None,
):
    """Prepare a HEALPix dataset for a Zarr store: metadata and storage chunks.

    Adds the metadata of :py:func:`with_dggs_metadata` and chooses the chunks:
    ``time_chunk`` time steps per chunk (default 1, one map) for the arrays that
    have the cells. Along the cells, a fixed-level nested grid gets one nested
    parent cell at ``chunk_level`` per chunk, its missing children added
    (:py:func:`pad_to_parents`, see the module docstring); ``chunk_level``
    defaults to ``level - 9`` (:py:data:`DEFAULT_CHUNK_DEPTH`), and without
    ``chunk_level`` a grid of at most ``4**9`` cells gets no parent cells;
    ``False`` turns the parent-cell chunks off. Other grids (ring, zuniq,
    unsorted ``cell_ids``, small grids, very sparse grids (without ``chunk_level``:
    see :py:data:`MAX_PADDING_RATIO`), datasets with their own ``padding`` variable) keep all the cells in one chunk unless
    that is larger than ``target_chunk_bytes``; then the cells are split into the
    fewest nearly equal chunks that fit, in their order. Pass
    ``cell_chunk_size`` to force at most that many cells per chunk (no parent
    cells). Arrays without the cells that vary in time (time series,
    ``(time, bounds)``) are one chunk along time (at most
    ``target_chunk_bytes``), not ``time_chunk``. The input dataset is not
    modified.
    """
    time_chunk = resolve_time_chunk(time_chunk)
    _check_chunk_args(time_chunk, target_chunk_bytes, cell_chunk_size)
    ds = with_dggs_metadata(drop_padding(ds))
    dim = ds.attrs["dggs"]["spatial_dimension"]
    size = None
    if cell_chunk_size is None:
        ds, size = pad_to_parents(ds, chunk_level)
    if size is not None:
        chunks = {dim: size}
        for time_dim in _time_dims(ds):
            chunks[time_dim] = min(ds.sizes[time_dim], int(time_chunk))
    elif cell_chunk_size is None:
        chunks = _storage_chunks(ds, dim, int(target_chunk_bytes), int(time_chunk))
    else:
        chunks = {dim: int(cell_chunk_size)}
        for time_dim in _time_dims(ds):
            chunks[time_dim] = min(ds.sizes[time_dim], int(time_chunk))
    return _chunk_variables(ds, chunks, target_chunk_bytes, spatial=dim)


@_quiet
def write_healpix_zarr(
    ds,
    store,
    *,
    group=None,
    storage_options=None,
    mode="w",
    time_chunk=None,
    target_chunk_bytes=DEFAULT_TARGET_CHUNK_BYTES,
    consolidated=True,
    chunk_level=None,
):
    """Write a HEALPix dataset to a Zarr store, or to one group of a store.

    The single writer of the HEALPix stores. It adds the grid, CF and DGGS v1
    metadata (:py:func:`with_dggs_metadata`), chooses the chunks
    (:py:func:`prepare_dggs_zarr`) and writes Zarr format 3.

    Parameters
    ----------
    ds : xarray.Dataset or xarray.DataArray
        A dataset with a one-dimensional ``cell_ids`` (fixed level) or ``zuniq``
        (mixed levels) coordinate.
    store : str, path or zarr store
        Where to write. A path or URL; ``.zarr`` is not appended.
    group : str, optional
        Group of the store to write to (created with its parents if needed).
    storage_options : dict, optional
        Passed to :py:meth:`xarray.Dataset.to_zarr`.
    mode : {"w", "w-", "a"}, default: "w"
        ``"w"`` replaces the store (or the group), ``"w-"`` refuses to,
        ``"a"`` adds the variables to an existing group (existing variables of the
        same name are replaced; the dimensions must match).
    time_chunk : int, optional
        Time steps per storage chunk of the maps (arrays with the cells); default
        :py:data:`DEFAULT_TIME_CHUNK` (1). Time series are one chunk along time.
    target_chunk_bytes : int, default: 64 MiB
        Upper bound of one storage chunk along the cells of a grid without
        parent-cell chunks (ring, zuniq), and of a time series.
    consolidated : bool, default: True
        Consolidate the metadata of the written group (and of its children).
    chunk_level : int or False, optional
        Fixed-level nested grids: level of the parent cells of the storage
        chunks (one parent per chunk, ``4**(level - chunk_level)`` cells).
        Default: ``level - 9`` (:py:data:`DEFAULT_CHUNK_DEPTH`, at least 0) for
        a grid of more than ``4**9`` cells; a smaller grid is one chunk along the
        cells (no added cells), and so is a grid that the parent cells would fill
        more than :py:data:`MAX_PADDING_RATIO` times (only without ``chunk_level``).
        ``False``: size-based chunks as for the other grids, which a dataset with
        its own ``padding`` variable also gets. With ``mode="a"``,
        give the chunk level of the group (:py:func:`stored_chunk_level`).

    Returns
    -------
    xarray.Dataset
        The prepared dataset that was written (lazy).
    """
    prepared = prepare_dggs_zarr(
        ds,
        time_chunk=time_chunk,
        target_chunk_bytes=target_chunk_bytes,
        chunk_level=chunk_level,
    )
    prepared.to_zarr(
        store,
        group=group,
        mode=mode,
        storage_options=storage_options,
        zarr_format=ZARR_FORMAT,
        consolidated=False,
    )
    # ``mode="a"`` does not replace the group attributes: set them explicitly
    set_group_attrs(store, prepared.attrs, group=group, storage_options=storage_options)
    if consolidated:
        consolidate(store, group=group, storage_options=storage_options)
    return prepared


@_quiet
def write_plain_zarr(
    ds,
    store,
    *,
    group=None,
    storage_options=None,
    mode="w",
    time_chunk=None,
    target_chunk_bytes=DEFAULT_TARGET_CHUNK_BYTES,
    consolidated=True,
):
    """Write a dataset without a HEALPix grid (model grid, tables) in Zarr format 3.

    Inherited encodings are cleared, CF attributes are added where known and the
    time dimension (if any) is chunked by ``time_chunk`` for the arrays that have a
    non-time dimension larger than :py:data:`SMALL_DIM` (a model grid
    ``(time, lat, lon)``); time series and ``(time, bounds)`` arrays are one chunk
    along time (at most ``target_chunk_bytes``, default
    :py:data:`DEFAULT_TARGET_CHUNK_BYTES`).
    """
    import xarray as xr

    if isinstance(ds, xr.DataArray):
        ds = ds.to_dataset()
    time_chunk = resolve_time_chunk(time_chunk)
    ds = _clear_encodings(with_cf_attrs(ds))
    time_dims = _time_dims(ds)
    if time_dims:
        chunks = {dim: min(ds.sizes[dim], time_chunk) for dim in time_dims}
        ds = _chunk_variables(ds, chunks, int(target_chunk_bytes))
    ds.to_zarr(
        store,
        group=group,
        mode=mode,
        storage_options=storage_options,
        zarr_format=ZARR_FORMAT,
        consolidated=False,
    )
    if mode == "a":
        set_group_attrs(store, ds.attrs, group=group, storage_options=storage_options)
    if consolidated:
        consolidate(store, group=group, storage_options=storage_options)
    return ds


@_quiet
def set_group_attrs(store, attrs, *, group=None, storage_options=None):
    """Update (not replace) the attributes of a group of a Zarr store."""
    import zarr

    if not attrs:
        return
    root = zarr.open_group(
        zarr_store(store, storage_options), path=group or "", mode="a"
    )
    root.attrs.update(_json_safe(attrs))


@_quiet
def get_group_attrs(store, *, group=None, storage_options=None):
    """Return the attributes of a group of a Zarr store (an empty dict if absent)."""
    import zarr

    try:
        root = zarr.open_group(
            zarr_store(store, storage_options, read_only=True),
            path=group or "",
            mode="r",
        )
    except (FileNotFoundError, zarr.errors.GroupNotFoundError):
        return {}
    return dict(root.attrs)


def consolidate(store, *, group=None, storage_options=None):
    """Consolidate the metadata of one group (and its children) of a Zarr store.

    Only that group's ``zarr.json`` is rewritten, so groups of a store can be
    written and consolidated by separate jobs.
    """
    import warnings

    import zarr

    with warnings.catch_warnings():
        # "Consolidated metadata is currently not part in the Zarr format 3
        # specification": expected, and read by xarray, zarr-python and GridLook.
        warnings.filterwarnings("ignore", message=".*[Cc]onsolidated metadata.*")
        warnings.filterwarnings("ignore", message=_NOT_RECOGNIZED)
        zarr.consolidate_metadata(
            zarr_store(store, storage_options),
            path=group or None,
            zarr_format=ZARR_FORMAT,
        )


def _is_time_dim(dim):
    return dim == "time" or str(dim).endswith("_time")


_RECHUNK_TMP = "__rechunk_tmp"
_RECHUNK_MARK = "pangeo_fish_rechunk_tmp"  # attribute (the original's name) of a copy
_RECHUNK_VERIFIED = "rechunk_verified"


def _same_values(a, b):
    try:
        return bool(np.array_equal(a, b, equal_nan=True))
    except TypeError:  # dtypes without NaN (integers, strings, bool)
        return bool(np.array_equal(a, b))


@_quiet
def rechunk_time_series(store, group=None, storage_options=None, *, recursive=True):
    """Rewrite the time series of an existing group in one chunk along time.

    For stores written before time series were stored in one chunk (one chunk per
    time step, which makes a viewer send one request per step): every array that
    has a time dimension (``time`` or ``<prefix>_time``) and no other dimension
    larger than :py:data:`SMALL_DIM` or the cell dimension of the group's DGGS
    attributes is rewritten with the chunks :py:func:`prepare_dggs_zarr` would give
    it (one chunk, or equal chunks of at most :py:data:`DEFAULT_TARGET_CHUNK_BYTES`).
    Values, attributes, dtype, fill value, filters, serializer and compressors do
    not change; maps and arrays that already have these chunks are not touched,
    and sharded arrays are skipped with a warning.

    Each series is loaded whole (at most 64 MiB). It is first copied, verified, to
    a temporary array ``<name>__rechunk_tmp``, then the original is replaced from
    it and the copy deleted. If the process is killed, the original is intact (kill
    before the copy was verified) or the verified copy is still there: rerun the
    function, it finishes from the copy. The only window is the replacement of one
    array, while the copy holds the data.

    The consolidated metadata of every group visited is rewritten, the children
    first, then ``group``, then each parent of ``group`` up to the store root that
    already has consolidated metadata (a project store: ``<tag>``, then the root
    that :py:func:`pangeo_fish.runstore.index_project` wrote). That is needed
    because a reader that opens a group below a consolidated root takes the
    chunks from the root's metadata; a parent with no consolidated metadata is
    left without. Re-consolidating the root lists the whole store: for a project
    with many runs, rewrite all the runs first, then call
    :py:func:`pangeo_fish.runstore.index_project` once (the parents are then
    rewritten again, which is harmless).

    Parameters
    ----------
    store : str, path or zarr store
    group : str, optional
        Group to rewrite, e.g. a run (``<tag>/<experiment>``).
    storage_options : dict, optional
    recursive : bool, default: True
        Also rewrite the child groups (``tracks/<name>``, ``model_grid``, ...).

    Returns
    -------
    list of str
        The arrays rewritten (paths relative to ``group``).
    """
    import warnings

    import zarr

    zstore = zarr_store(store, storage_options)

    def open_node(path):  # never through a parent's (possibly stale) metadata
        return zarr.open_group(zstore, path=path, mode="r+", use_consolidated=False)

    root_path = group.strip("/") if group else ""
    done = []
    visited = []  # (depth, path of the group in the store)

    def rewrite(node, name, arr, data, dims, chunks, tmp_name=None):
        options = dict(
            shape=arr.shape,
            chunks=tuple(chunks),
            dtype=arr.dtype,
            fill_value=arr.fill_value,
            dimension_names=dims,
            filters=arr.filters,
            serializer=arr.serializer,
            compressors=arr.compressors,
        )
        if tmp_name is None:
            tmp_name = name + _RECHUNK_TMP
            while tmp_name in node:  # a variable of the user: never touched
                tmp_name += "_"
            tmp = node.create_array(
                tmp_name,
                overwrite=True,
                attributes={_RECHUNK_MARK: name},
                **options,
            )
            tmp[...] = data
            if not _same_values(tmp[...], data):
                del node[tmp_name]
                raise RuntimeError(f"{name}: the rechunked copy differs; not replaced")
            tmp.attrs[_RECHUNK_VERIFIED] = True
        new = node.create_array(
            name, overwrite=True, attributes=dict(arr.attrs), **options
        )
        new[...] = node[tmp_name][...]
        del node[tmp_name]

    def visit(node, path, prefix):
        visited.append((path.count("/") + 1 if path else 0, path))
        spatial = (node.attrs.get("dggs") or {}).get("spatial_dimension")
        names = [n for n, _ in node.arrays()]
        for name in names:
            tmp = node[name]
            original = tmp.attrs.get(_RECHUNK_MARK)
            if original is None:  # only the copies this function made
                continue
            if original in names and tmp.attrs.get(_RECHUNK_VERIFIED):
                arr = node[original]  # finish an interrupted replacement
                dims = tuple(arr.metadata.dimension_names or ())
                rewrite(node, original, arr, tmp[...], dims, tmp.chunks, name)
                done.append(f"{prefix}{original}")
            elif tmp.attrs.get(_RECHUNK_VERIFIED):
                # verified copy, original gone (interrupted while replacing it):
                # keep the copy, it holds the only data
                warnings.warn(
                    f"{prefix}{original} is missing; its verified rechunked copy is"
                    f" kept as {prefix}{name}",
                    RuntimeWarning,
                    stacklevel=2,
                )
            else:  # the copy was not verified: the original is intact
                del node[name]
        for name, arr in list(node.arrays()):
            dims = tuple(arr.metadata.dimension_names or ())
            time_axes = [i for i, d in enumerate(dims) if _is_time_dim(d)]
            if not time_axes or dims == (name,):  # not a series, or an index
                continue
            if any(
                i not in time_axes and (d == spatial or arr.shape[i] > SMALL_DIM)
                for i, d in enumerate(dims)
            ):
                continue  # a map
            chunks = list(arr.chunks)
            for i in time_axes:
                row = arr.dtype.itemsize * int(
                    np.prod([n for k, n in enumerate(arr.shape) if k != i])
                )
                chunks[i] = _series_chunk(arr.shape[i], row, DEFAULT_TARGET_CHUNK_BYTES)
            if tuple(chunks) == tuple(arr.chunks) or 0 in arr.shape:
                continue
            if arr.shards is not None:
                warnings.warn(f"{prefix}{name} is sharded: not rechunked", stacklevel=3)
                continue
            rewrite(node, name, arr, arr[...], dims, chunks)
            done.append(f"{prefix}{name}")
        if recursive:
            for name in sorted(node.group_keys()):
                child = f"{path}/{name}" if path else name
                visit(open_node(child), child, f"{prefix}{name}/")

    visit(open_node(root_path), root_path, "")
    if done:
        parents = [
            "/".join(root_path.split("/")[:n])
            for n in range(root_path.count("/") if root_path else 0, -1, -1)
        ]
        stale = [
            path
            for path in parents
            if zarr.open_group(
                zstore, path=path, mode="r"
            ).metadata.consolidated_metadata
            is not None
        ]
        for path in [p for _, p in sorted(visited, reverse=True)] + stale:
            consolidate(store, group=path or None, storage_options=storage_options)
    return done


def _json_safe(value):
    """Attribute values that JSON (Zarr metadata) can store."""
    import json

    return json.loads(json.dumps(value, default=_json_default))


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


class quiet_legacy_entries:
    """Silence zarr about entries that are not part of the hierarchy.

    The stores of earlier versions (Zarr 2) and other files next to a run group
    are listed by zarr as "not recognized as a component of a Zarr hierarchy".
    """

    def __enter__(self):
        import warnings

        self._catch = warnings.catch_warnings()
        self._catch.__enter__()
        warnings.filterwarnings("ignore", message=_NOT_RECOGNIZED)
        return self

    def __exit__(self, *exc):
        return self._catch.__exit__(*exc)


def group_as_root(store, group):
    """Return ``(store, group)`` with a group given by path opened as the store root.

    xarray looks for the consolidated metadata at the root of the store it opens,
    not in the group; opening ``<store>/<group>`` reads the group's own
    consolidated metadata (written per run). Zarr store objects are kept as they are.
    """
    import os

    if group and isinstance(store, (str, os.PathLike)):
        return f"{str(store).rstrip('/')}/{group.strip('/')}", None
    return store, group


def open_healpix_zarr(
    store, *, group=None, storage_options=None, chunks=None, **kwargs
):
    """Open a HEALPix Zarr store (or one group of it) written by the workflow.

    The store is opened with its storage chunks (each read once) and then
    rechunked to ``chunks`` along the dimensions it has. The cells added to fill
    parent-cell chunks are left out (:py:func:`drop_padding`): the dataset has
    the cells that were written. The grid attributes of
    ``cell_ids`` are put in canonical form, so stores written by earlier versions
    (Zarr format 2, the ellipsoid as a dict of parameters) give the same dataset.

    Parameters
    ----------
    store : str or zarr store
    group : str, optional
    storage_options : dict, optional
    chunks : dict, optional
        Dask chunks to use after opening, e.g. ``{"time": 1, "cells": -1}``.
    **kwargs
        Passed to :py:func:`xarray.open_dataset`.
    """
    import xarray as xr

    store, group = group_as_root(store, group)
    with quiet_legacy_entries():
        ds = xr.open_dataset(
            store,
            engine="zarr",
            group=group,
            chunks={},
            storage_options=storage_options,
            **({"inline_array": True} | kwargs),
        )
    ds = drop_padding(ds)
    if chunks:
        ds = ds.chunk({dim: size for dim, size in chunks.items() if dim in ds.dims})
    # a store that does not record its ellipsoid stays so: the default ellipsoid is
    # recorded when a store is written, not when it is read
    return with_grid_attrs(ds, record_missing=False)
