"""Inputs of the HMM on a mixed-level leaf set.

A leaf set (see :func:`pangeo_fish.leaf_grid.build_leaf_set`) is a dataset on the
dimension ``cells`` identified by ``zuniq``.  The functions here put the inputs of
the model on its leaves.  They call ``healpix_analyse`` for every grid operation
(``aggregate_to_leaves``, ``field_to_leaves``, ``source_ids_for_leaves``,
``interpolate_around_obstacles``); lengths are in metres and the ellipsoid is the one
of the leaf set.

Contents
--------
- depth: :func:`depth_on_leaves`, :func:`fill_leaf_depth`, :func:`open_gebco_depth`;
- model temperature difference: :func:`diff_on_leaves`;
- tide: :func:`tide_constants_on_leaves` (the container is
  :func:`pangeo_fish.tide_healpix.harmonic_constants_dataset` with a ``zuniq``
  coordinate).

Descriptors of the grid (depth statistics, flags) are coordinates of ``cells``,
so that merging them with an emission never makes them likelihood terms.
"""

from __future__ import annotations

import collections
import warnings

import numpy as np
import pandas as pd
import xarray as xr

from pangeo_fish.dggs import canonical_ellipsoid
from pangeo_fish.mixed import LeafSet, read_leaf_set

CELLS = "cells"
GEBCO_URL = "https://data.grid4earth.eu/converted/gebco-2024/p2026-12-01"
_DEPTH_STATS = ("count", "mean", "std", "min", "max")


def _ha():
    import healpix_analyse

    return healpix_analyse


def _as_leaves(grid) -> LeafSet:
    return grid if isinstance(grid, LeafSet) else read_leaf_set(grid)


def _zuniq_coord(leaves, grid):
    attrs = dict(grid["zuniq"].attrs) if isinstance(grid, xr.Dataset) else {}
    attrs.setdefault("ellipsoid", leaves.ellipsoid)
    return (CELLS, leaves.zuniq, attrs)


def _spread(leaves, values, known):
    """Values at ``known`` leaves spread along the water to the other water leaves.

    Real or complex ``values`` over the leaves; only ``values[known]`` is read.
    Leaves no known leaf reaches through water contacts, and blocked leaves, are NaN.
    """
    if leaves.contacts is None:
        raise ValueError(
            "filling along water needs the water contacts of the leaf set (build it with"
            " polygons=, or use fill=None)"
        )
    dtype = complex if np.iscomplexobj(values) else float
    if not known.any():
        return np.full(values.shape, np.nan, dtype=dtype)
    return _ha().interpolate_around_obstacles(
        zuniq=leaves.zuniq,
        passages=leaves.contacts,
        known_leaves=np.flatnonzero(known),
        known_values=values[known],
        open_fraction=leaves.wet_fraction,
        blocked=leaves.blocked,
        ellipsoid=leaves.ellipsoid,
    )


# ----------------------------------------------------------------------------
# depth
# ----------------------------------------------------------------------------


def _fill_mean(leaves, mean, count, fill):
    """Mean depth with the water leaves that have no valid depth filled.

    Returns ``(mean, filled)``; ``filled`` is True where a value was filled.
    """
    if fill not in ("nearest", None):
        raise ValueError(f"fill must be 'nearest' or None, got {fill!r}")
    mean = np.asarray(mean, dtype="float64").copy()
    missing = ~leaves.blocked & ((np.asarray(count) == 0) | ~np.isfinite(mean))
    filled = np.zeros(mean.shape, dtype=bool)
    if fill is None or not missing.any():
        return mean, filled
    known = ~leaves.blocked & ~missing
    spread = _spread(leaves, np.where(known, mean, 0.0), known)
    filled = missing & np.isfinite(spread)
    mean[filled] = spread[filled]
    return mean, filled


def fill_leaf_depth(grid, *, fill="nearest"):
    """Fill the water leaves of a leaf set that have no valid depth.

    A narrow river leaf is water by the polygons and can have ``depth_count == 0``
    (no depth pixel centre inside it).  With ``fill="nearest"`` its ``depth_mean``
    is taken along the water (``healpix_analyse.interpolate_around_obstacles`` on the
    water contacts: on a river, the linear interpolation in length between the
    nearest leaves that have a depth, and the value of the last one beyond), so a
    river leaf never takes the depth of water that land separates from it.

    Parameters
    ----------
    grid : xarray.Dataset or LeafSet
        A leaf set with ``depth_mean`` and ``depth_count`` (as written by
        ``build_leaf_set(depth=...)``), and water contacts for ``fill="nearest"``.
    fill : {"nearest", None}
        ``None`` leaves NaN.

    Returns
    -------
    xarray.Dataset
        Coordinates on ``cells``: ``zuniq``, ``depth_mean`` (filled) and
        ``depth_filled`` (bool, True where the value was filled).  Only
        ``depth_mean`` is filled: ``depth_std``, ``depth_min``, ``depth_max``, the
        thresholds and ``depth_count`` keep describing the pixels the leaf
        contains.  A water leaf no depth reaches through water stays NaN and
        ``depth_filled`` False.  Use ``grid.assign_coords(result.coords)``.
    """
    if not isinstance(grid, xr.Dataset):
        raise TypeError(
            "fill_leaf_depth needs the leaf-set dataset (depth_mean, depth_count)"
        )
    leaves = _as_leaves(grid)
    mean, filled = _fill_mean(
        leaves, grid["depth_mean"].values, grid["depth_count"].values, fill
    )
    return xr.Dataset(
        coords={
            "zuniq": _zuniq_coord(leaves, grid),
            "depth_mean": (CELLS, mean, {"units": "m"}),
            "depth_filled": (
                CELLS,
                filled,
                {"long_name": "depth_mean filled along water"},
            ),
        }
    )


def _nested_ids(ids, level, *attr_sources, name="field"):
    """NESTED ids of cells given in the indexing scheme the attributes declare.

    ``indexing_scheme`` (or ``nest``) is read from the first of ``attr_sources`` that
    has it; none means NESTED.  RING ids are converted (the scheme does not depend
    on the ellipsoid); any other scheme raises ``ValueError``.
    """
    scheme = None
    for attrs in attr_sources:
        if attrs.get("indexing_scheme") is not None:
            scheme = str(attrs["indexing_scheme"]).lower()
            break
        if attrs.get("nest") is not None:
            scheme = "nested" if bool(attrs["nest"]) else "ring"
            break
    if scheme in (None, "nested", "nest"):
        return ids
    if scheme == "ring":
        import healpix_geo.ring

        return healpix_geo.ring.to_nested(
            np.asarray(ids).astype("uint64"), int(level)
        ).astype("int64")
    raise ValueError(
        f"{name} cells must be NESTED or RING indexed, got indexing_scheme={scheme!r}"
    )


def _recorded_ellipsoid(*attr_sources):
    """The ellipsoid the first attribute mapping records (``ellipsoid`` or
    ``dggs.ellipsoid``, as in the GEBCO tiles), or ``None``."""
    for attrs in attr_sources:
        if attrs.get("ellipsoid") is not None:
            return attrs["ellipsoid"]
        dggs = attrs.get("dggs")
        if hasattr(dggs, "get") and dggs.get("ellipsoid") is not None:
            return dggs["ellipsoid"]
    return None


def _check_ellipsoid(leaves, name, *attr_sources, stacklevel=4):
    """Raise ``ValueError`` when the input is on another ellipsoid than the leaf set.

    An input that records no ellipsoid is read as WGS84 (the package rule, with
    :class:`~pangeo_fish.dggs.MissingEllipsoidWarning`).
    """
    from pangeo_fish.dggs import canonical_ellipsoid, resolve_ellipsoid

    got = resolve_ellipsoid(_recorded_ellipsoid(*attr_sources), stacklevel=stacklevel)
    expected = canonical_ellipsoid(leaves.ellipsoid)
    if got != expected:
        raise ValueError(
            f"{name} is on the ellipsoid {got!r} but the leaf set is on {expected!r}: the"
            " same cell id is a different place (about 14 km apart in latitude);"
            " regrid the input on the leaf set ellipsoid"
        )


def _healpix_field(field, level, name, leaves):
    """Values, NESTED ids and level of a one-dimensional HEALPix field."""
    if field.ndim != 1:
        raise ValueError(
            f"{name} must be one-dimensional on HEALPix cells, got {field.dims}"
        )
    if "cell_ids" not in field.coords:
        raise ValueError(f"{name} needs the coordinate 'cell_ids' (HEALPix cell ids)")
    key = "cell_ids"
    if level is None:
        level = field.coords[key].attrs.get("level")
    if level is None:
        raise ValueError(f"{name} needs level= (or a 'level' attribute on cell_ids)")
    _check_ellipsoid(leaves, name, field[key].attrs, field.attrs)
    ids = np.asarray(field[key].values).astype("int64")
    ids = _nested_ids(ids, level, field[key].attrs, field.attrs, name=name)
    return np.asarray(field.values), ids, int(level)


def depth_on_leaves(
    depth,
    grid,
    *,
    depth_level=None,
    land_depth=0.0,
    thresholds=None,
    fill="nearest",
):
    """Depth statistics of the leaves of a leaf set from a HEALPix depth field.

    ``healpix_analyse.aggregate_to_leaves`` gives, for a leaf at or above the level
    of the field, the statistics of the valid cells inside it; a leaf finer than the
    field takes the cell that contains it.  A cell is valid when its depth is finite
    and greater than ``land_depth``.

    Parameters
    ----------
    depth : xarray.DataArray
        Depth in metres, positive down, on HEALPix cells at one level (dimension
        ``cells``, coordinate ``cell_ids`` with the attribute ``level``, or give
        ``depth_level``).  The source may be partial (only the cells the leaves
        need, see :func:`open_gebco_depth`).
    grid : xarray.Dataset or LeafSet
        The leaf set.
    depth_level : int, optional
        NESTED level of ``depth`` when ``cell_ids`` does not say it.
    land_depth : float
        Depths at or below it are land (not counted).
    thresholds : mapping, optional
        ``name -> value`` or ``name -> (op, value)``: the result has a coordinate
        ``depth_<name>``, the share of the counted cells that satisfy it.
    fill : {"nearest", None}
        What to do with the water leaves that have no valid depth: see
        :func:`fill_leaf_depth`.

    Returns
    -------
    xarray.Dataset
        Coordinates on ``cells``: ``zuniq``, ``depth_count``, ``depth_mean``,
        ``depth_std`` (population), ``depth_min``, ``depth_max``,
        ``depth_<name>`` and ``depth_filled``.  Use ``grid.assign_coords(result.coords)``.
    """
    leaves = _as_leaves(grid)
    values, ids, level = _healpix_field(depth, depth_level, "depth", leaves)
    values = values.astype("float64")
    valid = np.isfinite(values) & (values > land_depth)
    stats = _ha().aggregate_to_leaves(
        np.where(valid, values, np.nan),
        level,
        ids,
        zuniq=leaves.zuniq,
        stats=_DEPTH_STATS,
        thresholds=thresholds or None,
        valid=valid,
    )
    mean, filled = _fill_mean(leaves, stats["mean"], stats["count"], fill)
    coords = {
        "zuniq": _zuniq_coord(leaves, grid),
        "depth_count": (CELLS, stats["count"]),
        "depth_mean": (CELLS, mean, {"units": "m"}),
    }
    for key in ("std", "min", "max"):
        coords[f"depth_{key}"] = (CELLS, stats[key], {"units": "m"})
    for name in thresholds or {}:
        coords[f"depth_{name}"] = (CELLS, stats[name])
    coords["depth_filled"] = (
        CELLS,
        filled,
        {"long_name": "depth_mean filled along water"},
    )
    return xr.Dataset(coords=coords)


def gebco_tiles(grid, *, source_level=13, tile_level=3):
    """Level-``tile_level`` cells of the HEALPix GEBCO tiles that cover a leaf set.

    The source cells the leaves read (``source_ids_for_leaves``) grouped by tile:
    returns ``{tile: source ids}`` (NESTED ids at ``source_level``).
    """
    leaves = _as_leaves(grid)
    ids = _ha().source_ids_for_leaves(source_level, zuniq=leaves.zuniq)
    tiles = ids >> (2 * (source_level - tile_level))
    return {int(t): ids[tiles == t] for t in np.unique(tiles)}


_MISSING_TILE = (FileNotFoundError,)
for _name in ("GroupNotFoundError", "NodeNotFoundError"):
    try:
        _MISSING_TILE += (getattr(__import__("zarr.errors", fromlist=[_name]), _name),)
    except (ImportError, AttributeError):  # pragma: no cover
        pass


class TileSchemaError(ValueError):
    """A tile or group exists but does not have the expected layout."""


def _open_group(url, group, storage_options):
    """Open a Zarr group with its consolidated metadata, else without.

    The public HEALPix GEBCO (Zarr v3) is only readable through its consolidated
    metadata: without it the group opens empty.
    """
    kwargs = dict(group=group, chunks={}, storage_options=storage_options)
    # network errors (OSError) propagate: a fallback would hide them behind an
    # empty group
    try:
        ds = xr.open_zarr(url, consolidated=True, **kwargs)
    except (KeyError, ValueError):
        ds = None
    if ds is None or "cell_ids" not in ds.variables:
        ds = xr.open_zarr(url, consolidated=False, **kwargs)
    if "cell_ids" not in ds.variables:
        raise TileSchemaError(
            f"{url} group {group!r} has no 'cell_ids', with or without consolidated metadata"
        )
    return ds


def gebco_tile_url(base_url, tile, tile_level=3):
    """URL of one tile under the root URI ``base_url`` (``https://``, ``s3://``, path)."""
    return f"{str(base_url).rstrip('/')}/gebco-2024_L{tile_level}_C{tile}.zarr"


def open_gebco_depth(
    grid,
    *,
    source_level=13,
    base_url=GEBCO_URL,
    tile_level=3,
    variable="sea_depth",
    storage_options=None,
    missing="warn",
):
    """Open the HEALPix GEBCO depth of the cells a leaf set needs (network).

    Opens lazily only the level-``tile_level`` tiles that cover the leaves
    (``gebco-2024_L3_C<cell>.zarr``, group ``gebco/<source_level>``) and keeps
    only the cells :func:`gebco_tiles` lists.  ``base_url`` is the root URI of the
    tiled HEALPix GEBCO (``https://``, ``s3://`` or a local directory with the same
    layout; default :data:`GEBCO_URL`): a study anywhere sets this one path, and
    ``storage_options`` is passed to fsspec (for S3 ``{"anon": True,
    "client_kwargs": {"endpoint_url": ...}}``; no endpoint is assumed).  Not used
    by the tests with the real server.

    Parameters
    ----------
    grid : xarray.Dataset or LeafSet
    source_level : int
        Level of the GEBCO group (8 to 14).  Use the level of the finest leaf, or
        the level the depth should be read at.
    variable : str
        ``"sea_depth"`` (metres, positive down) or any variable of the group.
    missing : {"warn", "raise"}
        A tile that does not exist (open sea beyond the dataset) is skipped with a
        warning, or raises.

    Returns
    -------
    xarray.DataArray
        ``variable`` on ``cells`` with the coordinate ``cell_ids`` (attributes
        ``level``, ``indexing_scheme`` and ``ellipsoid``), ready for
        :func:`depth_on_leaves`.  The tiles record their ellipsoid (``dggs.ellipsoid``,
        WGS84 for the real ones); one that differs from the leaf set's raises
        ``ValueError``.
    """
    leaves = _as_leaves(grid)
    pieces = []
    for tile, ids in gebco_tiles(
        grid, source_level=source_level, tile_level=tile_level
    ).items():
        url = gebco_tile_url(base_url, tile, tile_level)
        try:
            ds = _open_group(url, f"gebco/{source_level}", storage_options)
        except _MISSING_TILE as err:
            # only a tile that does not exist; timeouts and other connection
            # errors propagate
            if missing == "raise":
                raise
            warnings.warn(
                f"GEBCO tile {tile} not opened ({err!r}); its leaves have no depth",
                stacklevel=2,
            )
            continue
        _check_ellipsoid(
            leaves,
            f"GEBCO tile {tile}",
            ds["cell_ids"].attrs,
            ds[variable].attrs,
            ds.attrs,
        )
        cell_ids = np.asarray(ds["cell_ids"].values).astype("int64")
        pos = pd.Index(cell_ids).get_indexer(ids)
        pos = pos[pos >= 0]
        da = ds[variable].isel({ds[variable].dims[-1]: pos})
        piece = xr.DataArray(
            np.asarray(da.values),
            dims=CELLS,
            coords={"cell_ids": (CELLS, cell_ids[pos], {"level": source_level})},
            name=variable,
            attrs={"positive": "down", "units": "m"} if variable == "sea_depth" else {},
        )
        pieces.append(piece)
    if not pieces:
        raise ValueError("no GEBCO tile opened for these leaves")
    out = xr.concat(pieces, dim=CELLS)
    out["cell_ids"].attrs.update(
        level=source_level,
        indexing_scheme="nested",
        ellipsoid=canonical_ellipsoid(leaves.ellipsoid),
    )
    return out


# ----------------------------------------------------------------------------
# model temperature difference
# ----------------------------------------------------------------------------


def _arrange_valid(valid, diff, arranged):
    """``valid`` as a bool array in the axis order of ``arranged`` (or ``(cells,)``)."""
    if valid is None:
        return None
    if isinstance(valid, xr.DataArray):
        if (
            CELLS in valid.dims
            and "cell_ids" in valid.coords
            and "cell_ids" in arranged.coords
        ):
            pos = pd.Index(
                np.asarray(valid["cell_ids"].values).astype("int64")
            ).get_indexer(np.asarray(arranged["cell_ids"].values).astype("int64"))
            if (pos < 0).any():
                raise ValueError(
                    f"valid has no value for {int((pos < 0).sum())} cells of diff (by cell_ids)"
                )
            valid = valid.isel({CELLS: pos})
        if valid.ndim > 1:
            if set(valid.dims) != set(arranged.dims):
                raise ValueError(
                    "valid must be (cells,) or have the dimensions of diff"
                )
            valid = valid.transpose(*arranged.dims)
        valid = np.asarray(valid.values, dtype=bool)
    else:
        valid = np.asarray(valid, dtype=bool)
        if valid.ndim > 1:
            if valid.ndim != diff.ndim:
                raise ValueError(
                    "valid must be (cells,) or have the dimensions of diff"
                )
            valid = valid.transpose([diff.dims.index(d) for d in arranged.dims])
    if valid.ndim <= 1:
        if valid.shape != (arranged.shape[-1],):
            raise ValueError(
                f"valid must be (cells,) = ({arranged.shape[-1]},) or the shape of"
                f" diff {arranged.shape}, got {valid.shape}"
            )
    elif valid.shape != arranged.shape:
        raise ValueError(
            f"valid must be (cells,) or the shape of diff {arranged.shape}, got {valid.shape}"
        )
    return valid


def diff_on_leaves(
    diff,
    grid,
    *,
    max_distance_m,
    rule="parent",
    fallback="nearest",
    level=None,
    valid=None,
    return_distance=False,
    time_chunk=240,
):
    """Put a single-level HEALPix temperature difference onto the leaves.

    Parameters
    ----------
    diff : xarray.DataArray
        The tag temperature minus the model temperature (``diff_z``) on HEALPix cells at one
        level (as from the uniform ``compute_diff`` path), with the dimension
        ``cells``, the coordinate ``cell_ids`` (attribute ``level``, or give
        ``level``) and any other dimension (``time``, ``depth``...).  NaN marks a
        cell without a model value at that index (land, dry).
    grid : xarray.Dataset or LeafSet
        The leaf set.
    max_distance_m : float
        A value read from a model cell farther than this (metres, from the leaf
        centre) is NaN.  Required: it is the choice of how far a coastal or river
        leaf may borrow from the model.
    rule : {"parent", "nearest"}
        ``"parent"`` (default): a leaf at or finer than the field level takes the
        cell that contains it, a coarser leaf the mean of the valid cells inside it;
        ``fallback`` fills the rest.  ``"nearest"``: the nearest valid cell centre
        to the leaf centre, at every index.
    fallback : {"nearest", None}
        With ``rule="parent"``: a leaf with no usable cell at an index takes the
        nearest usable cell centre at that index, within ``max_distance_m``.
    valid : array of bool, optional
        Usable cells, ``(cells,)`` or the shape of ``diff``.  A DataArray with a
        ``cell_ids`` coordinate is aligned to ``diff`` by cell id (a cell of ``diff``
        it lacks is an error); otherwise it goes by position.
    return_distance : bool
        Also return the distance in metres of the cell each value came from (0 for
        the leaf's own cells), same shape as the result.
    time_chunk : int, optional
        Steps of ``time`` processed at once (default 240), so that a long lazy
        (dask) difference is loaded and converted block by block.  The result does
        not depend on it.  ``None`` or 0: all steps at once; anything else than a positive
        integer raises ``ValueError``.  An index with no
        usable cell at all is NaN (and counted), not an error.

    Returns
    -------
    xarray.DataArray
        ``diff`` on the leaves: dimensions of ``diff`` with ``cells`` last,
        coordinate ``zuniq`` instead of ``cell_ids``, the other coordinates and the
        attributes kept (plus ``leaf_rule`` and ``max_distance_m``).  Land (blocked)
        leaves are NaN.  Water leaves that are NaN at some index are counted in the
        attribute ``n_water_leaves_without_value`` and reported with a
        ``RuntimeWarning``; they are never filled silently.  Steps where ``diff`` is
        NaN everywhere (no observation) are not counted.  The result is allocated
        eagerly, ``time x leaves`` float64 (plus the same for ``return_distance``):
        ``time_chunk`` bounds the working memory, not the size of the result.
    """
    leaves = _as_leaves(grid)
    if time_chunk is not None and (
        isinstance(time_chunk, bool)
        or not isinstance(time_chunk, (int, np.integer))
        or time_chunk < 0
    ):
        raise ValueError(
            f"time_chunk must be None, 0 or a positive integer, got {time_chunk!r}"
        )
    if CELLS not in diff.dims:
        raise ValueError(f"diff needs the dimension {CELLS!r}, got {diff.dims}")
    lead = [d for d in diff.dims if d != CELLS]
    arranged = diff.transpose(*lead, CELLS)
    key = "cell_ids" if "cell_ids" in diff.coords else CELLS
    if key not in diff.coords:
        raise ValueError("diff needs the coordinate 'cell_ids'")
    level = level if level is not None else diff[key].attrs.get("level")
    if level is None:
        raise ValueError("diff needs level= (or a 'level' attribute on cell_ids)")
    if rule not in ("parent", "nearest"):
        raise ValueError(f"rule must be 'parent' or 'nearest', got {rule!r}")
    nearest_used = rule == "nearest" or fallback == "nearest"
    ids = _nested_ids(
        np.asarray(diff[key].values).astype("int64"),
        level,
        diff[key].attrs,
        diff.attrs,
        name="diff",
    )
    _check_ellipsoid(leaves, "diff", diff[key].attrs, diff.attrs)
    valid = _arrange_valid(valid, diff, arranged)
    axis = lead.index("time") if "time" in lead else None
    n_axis = arranged.shape[axis] if axis is not None else 1
    step = max(n_axis, 1) if axis is None or not time_chunk else int(time_chunk)
    shape = (*arranged.shape[:-1], len(leaves))
    values = np.empty(shape, dtype="float64")
    dist = np.empty(shape, dtype="float64") if return_distance else None
    missing = np.zeros(len(leaves), dtype=bool)
    for start in range(0, n_axis, step):
        index = [slice(None)] * arranged.ndim
        if axis is not None:
            index[axis] = slice(start, start + step)
        index = tuple(index)
        part = arranged if axis is None else arranged.isel({"time": index[axis]})
        block = np.asarray(part.values, dtype="float64")
        vblock = None
        if valid is not None:
            vblock = valid if valid.ndim == 1 else valid[index]
            vblock = np.broadcast_to(vblock, block.shape)
        rows = block.reshape(-1, block.shape[-1])
        usable = np.isfinite(rows)
        if vblock is not None:
            usable &= vblock.reshape(rows.shape)
        has = usable.any(axis=1)
        out_v = np.full((rows.shape[0], len(leaves)), np.nan)
        out_d = np.full(out_v.shape, np.nan)
        # a row without any usable cell has no value anywhere (healpix-analyse
        # raises on it): leave it NaN, it is reported below
        if has.any():
            res = _ha().field_to_leaves(
                rows[has],
                int(level),
                ids,
                zuniq=leaves.zuniq,
                rule=rule,
                fallback=fallback if rule == "parent" else None,
                valid=None if vblock is None else vblock.reshape(rows.shape)[has],
                ellipsoid=leaves.ellipsoid,
                max_distance_m=float(max_distance_m) if nearest_used else None,
            )
            out_v[has] = np.asarray(res.values, dtype="float64")
            out_d[has] = np.asarray(res.distance_m, dtype="float64")
        out_v[:, leaves.blocked] = np.nan
        out_d[:, leaves.blocked] = np.nan
        if has.any():  # only the steps the tag has evidence for
            missing |= ~leaves.blocked & np.isnan(out_v[has]).any(axis=0)
        values[index] = out_v.reshape(*block.shape[:-1], len(leaves))
        if dist is not None:
            dist[index] = out_d.reshape(values[index].shape)
    attrs = dict(diff.attrs)
    attrs.update(
        leaf_rule=(
            rule
            if rule == "nearest"
            else f"parent+{fallback}" if fallback else "parent"
        ),
        max_distance_m=float(max_distance_m),
        n_water_leaves_without_value=int(missing.sum()),
    )
    if missing.any():
        warnings.warn(
            f"{int(missing.sum())} water leaves have no model value within"
            f" {max_distance_m} m at some index (NaN)",
            RuntimeWarning,
            stacklevel=2,
        )
    coords = {k: v for k, v in arranged.coords.items() if CELLS not in v.dims}
    coords["zuniq"] = _zuniq_coord(leaves, grid)
    out = xr.DataArray(
        values, dims=(*lead, CELLS), coords=coords, attrs=attrs, name=diff.name
    )
    if return_distance:
        return out, xr.DataArray(dist, dims=out.dims, coords=coords, name="distance_m")
    return out


# ----------------------------------------------------------------------------
# tide
# ----------------------------------------------------------------------------


def _align_constants(da, cell_ids):
    """``da`` as (constituent, cells) in the order of ``cell_ids``, aligned by id."""
    if set(da.dims) != {"constituent", CELLS}:
        raise ValueError(
            f"a tide source must return (constituent, cells) constants, got {da.dims}"
        )
    da = da.transpose("constituent", CELLS)
    key = next((k for k in ("cell_ids", "zuniq") if k in da.coords), None)
    if key is None:
        if da.sizes[CELLS] != len(cell_ids):
            raise ValueError(
                f"a tide source returned {da.sizes[CELLS]} cells for {len(cell_ids)} asked"
            )
        return da
    got = np.asarray(da[key].values).astype("uint64")
    pos = pd.Index(got).get_indexer(np.asarray(cell_ids.values).astype("uint64"))
    if (pos < 0).any():
        raise ValueError(
            f"a tide source returned no constants for {int((pos < 0).sum())} cells"
        )
    return da.isel({CELLS: pos})


def _evaluate(source, cell_ids, constituents):
    """Complex constants (constituent, cells) of ``source`` at nested ``cell_ids``."""
    from pangeo_fish import tide_healpix as th

    if callable(source):
        ds = source(cell_ids)
    elif isinstance(source, xr.Dataset):
        ds = th.constants_to_healpix(source, cell_ids)
    else:
        ds = th.fes2022b_constants_to_healpix(source, cell_ids, constituents)
    da = th.as_complex(ds)
    if callable(source):
        da = _align_constants(da, cell_ids)
    return np.asarray(da.values), [str(c) for c in da["constituent"].values]


def tide_constants_on_leaves(
    source,
    grid,
    *,
    method="center",
    sub_levels=2,
    constituents=None,
    fill="nearest",
):
    """Harmonic constants of the tide on the leaves of a leaf set.

    Parameters
    ----------
    source
        A latitude/longitude constants dataset (``latlon_constants_from_tmd``,
        ``latlon_constants_from_amplitude_phase``: bilinear on the complex values), the
        path of the FES2022b native file, or a callable taking a DataArray of nested
        cell ids with the DGGS attributes and returning a constants dataset on them.
    grid : xarray.Dataset or LeafSet
        The leaf set (WGS84).
    method : {"mean", "center"}
        ``"center"`` (default): the constants at the leaf centre.  ``"mean"``: the
        mean of the constants at the centres of the ``4**sub_levels`` cells of level
        ``level + sub_levels`` inside the leaf, over those that have constants (equal
        areas), so a coastal leaf whose centre is beyond the model but that overlaps
        it still has a value.  On a synthetic coast (model mask 0.12 degree short of the
        grid coast, leaves of level 10 to 13), ``"center"`` has the smaller error after
        the fill (0.050 against 0.054 for ``"mean"``) and ``"mean"`` leaves fewer
        leaves empty (88 against 101 of 143 sea leaves): a mean over the cells that
        happen to be covered is biased toward the covered side.
    sub_levels : int
        Depth of the subdivision for ``"mean"``.
    constituents : sequence of str, optional
        Passed to the FES reader.
    fill : {"nearest", None}
        Water leaves without constants (a river leaf beyond the model mesh) take
        them along the water from the leaves that have some:
        ``healpix_analyse.interpolate_around_obstacles`` on the complex constants
        (amplitude and unwrapped phase).  ``None`` leaves NaN.

    Returns
    -------
    xarray.Dataset
        As ``harmonic_constants_dataset`` with a ``zuniq`` coordinate (so
        ``predict_tide`` and the likelihoods work on it) and the coordinate
        ``tide_filled`` (bool).  A leaf has constants only if all constituents are
        finite; land leaves are NaN.
    """
    from pangeo_fish import tide_healpix as th

    if method not in ("center", "mean"):
        raise ValueError(f"method must be 'center' or 'mean', got {method!r}")
    leaves = _as_leaves(grid)
    levels = leaves.levels
    names = None
    parts = {}
    for lev in np.unique(levels):
        sel = np.flatnonzero(levels == lev)
        k = int(sub_levels) if method == "mean" else 0
        nested = leaves.ids[sel].astype("uint64")
        fine = (nested[:, None] << np.uint64(2 * k)) + np.arange(
            4**k, dtype="uint64"
        )[None]
        da = th.make_cell_ids(fine.ravel(), int(lev) + k, leaves.ellipsoid)
        values, names = _evaluate(source, da, constituents)
        values = values.reshape(values.shape[0], sel.size, 4**k)
        finite = np.isfinite(values.real) & np.isfinite(values.imag)
        count = finite.sum(-1)
        total = np.where(finite, values, 0.0).sum(-1)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = np.where(
                count > 0, total / np.maximum(count, 1), np.nan + 1j * np.nan
            )
        parts[lev] = (sel, mean)
    constants = np.full((len(names), len(leaves)), np.nan + 1j * np.nan)
    for sel, mean in parts.values():
        constants[:, sel] = mean
    constants[:, leaves.blocked] = np.nan + 1j * np.nan
    have = np.isfinite(constants.real).all(0) & np.isfinite(constants.imag).all(0)
    filled = np.zeros(len(leaves), dtype=bool)
    if fill == "nearest" and (~leaves.blocked & ~have).any():
        spread = np.stack(
            [
                _spread(leaves, np.where(have, row, 0.0), have & ~leaves.blocked)
                for row in constants
            ]
        )
        ok = np.isfinite(spread.real).all(0) & np.isfinite(spread.imag).all(0)
        filled = ~leaves.blocked & ~have & ok
        constants[:, filled] = spread[:, filled]
    elif fill not in ("nearest", None):
        raise ValueError(f"fill must be 'nearest' or None, got {fill!r}")
    ids = th.make_leaf_ids(leaves.zuniq, leaves.ellipsoid)
    ds = th.harmonic_constants_dataset(
        constants,
        names,
        ids,
        attrs={
            "leaf_method": method,
            "leaf_sub_levels": int(sub_levels),
            "leaf_fill": str(fill),
        },
    )
    return ds.assign_coords(tide_filled=(CELLS, filled))


# ----------------------------------------------------------------------------
# values measured at stations
# ----------------------------------------------------------------------------

_STATION_DEPTH = (
    29  # HEALPix level of a point (about a centimetre): station-to-leaf distances
)


def _station_table(stations):
    """``(names, lon, lat)`` of a table with ``lon``, ``lat`` and optionally ``name``."""
    if not isinstance(stations, pd.DataFrame):
        stations = pd.DataFrame(stations)
    for key in ("lon", "lat"):
        if key not in stations:
            raise ValueError(f"stations needs the column {key!r}")
    names = (stations["name"] if "name" in stations else stations.index).astype(str)
    if names.duplicated().any():
        raise ValueError("station names must be unique")
    lon = stations["lon"].to_numpy(dtype="float64")
    lat = stations["lat"].to_numpy(dtype="float64")
    if not (np.isfinite(lon).all() and np.isfinite(lat).all()):
        raise ValueError("station lon and lat must be finite")
    return names.to_numpy(), lon, lat


def _point_distances(leaves, lon, lat, targets):
    """Geodesic distance (m, ellipsoid of the leaf set) from each point to ``targets`` leaves."""
    import healpix_geo.nested as nested

    ell = leaves.ellipsoid
    from_ = nested.lonlat_to_healpix(lon, lat, _STATION_DEPTH, ellipsoid=ell)
    to_ = nested.lonlat_to_healpix(
        leaves.lon[targets], leaves.lat[targets], _STATION_DEPTH, ellipsoid=ell
    )
    return nested.geodesic_distances(
        from_,
        np.broadcast_to(to_, (from_.size, to_.size)),
        _STATION_DEPTH,
        ellipsoid=ell,
    )


def stations_to_leaves(stations, grid, *, max_distance_m):
    """The water leaf of each station.

    A station inside a water leaf takes that leaf (distance 0).  A station on a land
    leaf, or outside the leaf set, takes the water leaf whose centre is nearest,
    by geodesic distance on the ellipsoid of the leaf set, if it is within
    ``max_distance_m``; beyond that the station is dropped (``leaf = -1``) with a
    ``RuntimeWarning`` that lists the names and distances.  Several stations may share
    a leaf (see :func:`station_values_on_leaves`).

    Parameters
    ----------
    stations : pandas.DataFrame
        Columns ``lon`` and ``lat`` (degrees) and optionally ``name`` (else the index
        names the stations).  Data fetching is the study's business: this is a plain table.
    grid : xarray.Dataset or LeafSet
        The leaf set.
    max_distance_m : float
        Largest distance (metres) a station may be moved.  Required.

    Returns
    -------
    pandas.DataFrame
        Indexed by station name: ``leaf`` (position in the leaf set, ``-1`` if dropped)
        and ``distance_m`` (to the leaf used, or to the nearest water leaf if dropped).
    """
    if not np.isfinite(max_distance_m) or max_distance_m < 0:
        raise ValueError("max_distance_m must be a non-negative number")
    leaves = _as_leaves(grid)
    names, lon, lat = _station_table(stations)
    water = np.flatnonzero(~leaves.blocked)
    if water.size == 0:
        raise ValueError("the leaf set has no water leaf")
    leaf = np.full(names.size, -1, dtype=np.int64)
    dist = np.zeros(names.size)
    if names.size:
        inside = _ha().leaves_containing(
            lon, lat, zuniq=leaves.zuniq, ellipsoid=leaves.ellipsoid
        )
        wet = (inside >= 0) & ~leaves.blocked[np.maximum(inside, 0)]
        leaf[wet] = inside[wet]
        if (~wet).any():
            d = _point_distances(leaves, lon[~wet], lat[~wet], water)
            pick = d.argmin(axis=1)
            leaf[~wet] = water[pick]
            dist[~wet] = d[np.arange(pick.size), pick]
    far = dist > max_distance_m
    if far.any():
        warnings.warn(
            f"{int(far.sum())} stations are farther than {max_distance_m} m from a water"
            " leaf and are dropped: "
            + ", ".join(f"{n} ({x:.0f} m)" for n, x in zip(names[far], dist[far])),
            RuntimeWarning,
            stacklevel=2,
        )
        leaf[far] = -1
    return pd.DataFrame(
        {"leaf": leaf, "distance_m": dist}, index=pd.Index(names, name="station")
    )


def _station_array(values, names):
    """``values`` as a DataArray with ``station`` first, in the order of ``names``."""
    if isinstance(values, pd.DataFrame):
        values = xr.DataArray(
            values.to_numpy(),
            dims=("time", "station"),
            coords={
                "time": values.index.to_numpy(),
                "station": values.columns.astype(str).to_numpy(),
            },
        )
    if not isinstance(values, xr.DataArray) or "station" not in values.dims:
        raise ValueError(
            "values must be a DataFrame (time x station) or a DataArray with 'station'"
        )
    have = (
        [str(s) for s in values["station"].values]
        if "station" in values.coords
        else None
    )
    if have is None:
        if values.sizes["station"] != len(names):
            raise ValueError("values has a different number of stations than the table")
        have = list(names)
    missing = [n for n in names if n not in have]
    if missing:
        raise ValueError(f"values has no column for the stations {missing}")
    order = [have.index(n) for n in names]
    return values.isel(station=order).assign_coords(station=list(names))


def _weights(leaves, slots, ellipsoid):
    """Interpolation weights (leaves, slots) for real values: one library call per slot.

    The field is linear in the known values, so the unit vectors give its matrix.
    """
    out = np.empty((len(leaves), slots.size))
    for j in range(slots.size):
        e = np.zeros(slots.size)
        e[j] = 1.0
        out[:, j] = _spread_known(leaves, slots, e)
    return out


def _spread_known(leaves, slots, values):
    return _ha().interpolate_around_obstacles(
        zuniq=leaves.zuniq,
        passages=leaves.contacts,
        known_leaves=slots,
        known_values=values,
        open_fraction=leaves.wet_fraction,
        blocked=leaves.blocked,
        ellipsoid=leaves.ellipsoid,
    )


_WEIGHT_CACHE = 32  # station patterns whose weight matrix is kept (LRU)


def station_values_on_leaves(values, stations, grid, *, max_distance_m, region=None):
    """Values measured at stations, interpolated along the water onto the leaves.

    Each station is put on a water leaf (:func:`stations_to_leaves`), and at every step
    ``healpix_analyse.interpolate_around_obstacles`` spreads the station values over the
    water graph of the leaf set (harmonic field, conductance 1 / length: linear in
    the length along a river between two stations, the last value beyond them).
    Complex values (tidal constants) go through amplitude and unwrapped phase.

    Parameters
    ----------
    values : pandas.DataFrame or xarray.DataArray
        ``DataFrame`` (time x station), or a ``DataArray`` with the dimension
        ``station`` (named as in ``stations``) and optionally ``time`` and, for complex
        constants, ``constituent``; real or complex.  A NaN value is a missing
        measurement: that station is left out at that step (not an error).  A step
        with no station gives NaN everywhere.
    stations : pandas.DataFrame
        As in :func:`stations_to_leaves`.
    grid : xarray.Dataset or LeafSet
        The leaf set, with water contacts (built with polygons).
    max_distance_m : float
        As in :func:`stations_to_leaves`.
    region : array of bool over the leaves, optional
        Leaves where the result is kept (for instance the river leaves); NaN outside.
        The stations still shape the field before it is cut.

    Several stations on one leaf: the leaf takes the mean of their finite values at
    that step, and a ``RuntimeWarning`` names them.

    Returns
    -------
    xarray.DataArray
        The dimensions of ``values`` without ``station``, with ``cells`` last and the
        coordinate ``zuniq``.  Land leaves and leaves no station reaches are NaN.  The
        coordinate ``n_stations`` (along ``time`` if any) counts the stations used per
        step, and the attributes list them and the dropped ones.
    """
    leaves = _as_leaves(grid)
    if leaves.contacts is None:
        raise ValueError(
            "interpolation along water needs the water contacts of the leaf set"
        )
    names, _, _ = _station_table(stations)
    where = stations_to_leaves(stations, leaves, max_distance_m=max_distance_m)
    arr = _station_array(values, names)
    complex_ = np.iscomplexobj(arr.values)
    keep = where["leaf"].to_numpy() >= 0
    slots_leaf, slot_of = np.unique(where["leaf"].to_numpy()[keep], return_inverse=True)
    shared = [
        list(names[keep][slot_of == s])
        for s in range(slots_leaf.size)
        if (slot_of == s).sum() > 1
    ]
    if shared:
        warnings.warn(
            "several stations on one leaf, their mean is used: "
            + "; ".join(", ".join(g) for g in shared),
            RuntimeWarning,
            stacklevel=2,
        )
    rest = [d for d in arr.dims if d != "station"]
    data = arr.isel(station=np.flatnonzero(keep)).transpose("station", *rest).values
    n_rows = int(np.prod([arr.sizes[d] for d in rest], dtype=int))
    flat = data.reshape(data.shape[0], n_rows)  # (kept stations, rows)
    out = np.full(
        (flat.shape[1], len(leaves)), np.nan, dtype=complex if complex_ else float
    )
    used = np.zeros(flat.shape[1], dtype=int)
    cache = collections.OrderedDict()  # station patterns -> weights, bounded
    for r in range(flat.shape[1]):
        col = flat[:, r]
        ok = (
            np.isfinite(col.real) & np.isfinite(col.imag)
            if complex_
            else np.isfinite(col)
        )
        if not ok.any():
            continue
        used[r] = int(ok.sum())
        # mean over the finite stations of each leaf
        sums = np.zeros(slots_leaf.size, dtype=col.dtype)
        cnt = np.zeros(slots_leaf.size)
        np.add.at(sums, slot_of[ok], col[ok])
        np.add.at(cnt, slot_of[ok], 1.0)
        has = cnt > 0
        known, vals = slots_leaf[has], sums[has] / cnt[has]
        if complex_:
            out[r] = _spread_known(leaves, known, vals)
        else:
            key = known.tobytes()
            if key in cache:
                cache.move_to_end(key)
            else:
                cache[key] = _weights(leaves, known, leaves.ellipsoid)
                if len(cache) > _WEIGHT_CACHE:
                    cache.popitem(last=False)
            with np.errstate(invalid="ignore"):
                # leaves that no station reaches are NaN in every column of the
                # matrix, hence NaN here
                out[r] = cache[key] @ vals
    out[:, leaves.blocked] = np.nan
    if region is not None:
        region = np.asarray(region)
        if region.shape != (len(leaves),) or region.dtype != bool:
            raise ValueError("region must be a boolean array over the leaves")
        out[:, ~region] = np.nan
    shape = tuple(arr.sizes[d] for d in rest)
    coords = {d: arr.coords[d] for d in rest if d in arr.coords}
    coords["zuniq"] = _zuniq_coord(leaves, grid)
    attrs = {
        "stations_used": [str(n) for n in names[keep]],
        "stations_dropped": [str(n) for n in names[~keep]],
        "max_distance_m": float(max_distance_m),
    }
    if rest == ["time"]:
        coords["n_stations"] = ("time", used)
    else:
        attrs["n_stations_min"] = int(used.min(initial=0)) if used.size else 0
    res = xr.DataArray(
        out.reshape(*shape, len(leaves)),
        dims=(*rest, CELLS),
        coords=coords,
        attrs=attrs,
        name=arr.name,
    )
    return res


def river_leaf_mask(grid, polygons, *, min_fraction=0.5, refine=4):
    """Boolean mask of the water leaves that lie mostly inside ``polygons``.

    ``healpix_analyse.open_fraction_from_polygons`` (area share of each leaf on the
    ellipsoid of the leaf set) at least ``min_fraction``.  Pass the river polygons
    (not the sea ones) as ``polygons``; the result is the ``region`` / ``where`` of the
    functions below.  A river narrower than a leaf has a small share: lower
    ``min_fraction`` accordingly.
    """
    leaves = _as_leaves(grid)
    share = _ha().open_fraction_from_polygons(
        zuniq=leaves.zuniq,
        open_polygons=polygons,
        refine=refine,
        ellipsoid=leaves.ellipsoid,
    )
    return ~leaves.blocked & (np.asarray(share) >= min_fraction)


def station_temperature_diff(
    station_field,
    tag,
    *,
    time_label="auto",
    hmm_time_step=None,
    steps=None,
    time_bnds=None,
    aggregate="median",
):
    """Tag temperature minus the station-based temperature, as the model difference.

    ``compute_diff`` / ``diff_z`` give, per time step, the aggregate (``aggregate``, median by default) over the tag
    observations of that step of ``tag temperature - model temperature`` at the model
    level nearest the tag depth.  This does the same with the station field of
    :func:`station_values_on_leaves` (a temperature on leaves, with ``time``; the
    station field carries no label convention, so pass ``time_label`` (hourly values on
    the hour: ``"center"``), ``time_bnds`` or the ``steps`` of the run): the
    observations are grouped as ``compute_diff`` does (the windows ``[start, end)`` of
    :func:`pangeo_fish.time_steps.hmm_time_steps`), and a step without observation is NaN.  A river gauge measures one
    temperature (near the surface): **the tag depth is ignored**, i.e. the river is
    assumed mixed over the depth a tag can reach there.  The sign is the one of
    ``diff_z`` (tag minus model), so the result can replace the model diff on river leaves.

    Parameters
    ----------
    station_field : xarray.DataArray
        Dimensions ``time`` and ``cells``.
    tag : xarray.Dataset
        The DST log: ``temperature`` on a ``time`` dimension (degrees, as the field).
    time_label : {"auto", "start", "center", "end", "legacy"}
        As :func:`pangeo_fish.helpers.compute_diff`; the ``time_bnds`` or attributes
        of ``station_field`` are used.
    hmm_time_step : str or pandas.Timedelta, optional
        Width of the HMM steps, as for :func:`pangeo_fish.helpers.compute_diff`: the
        station value of the model window that contains a step is used for it, the
        tag records are those of the step.  Default None: the steps are the windows
        of ``station_field``.
    steps : xarray.Dataset, optional
        The HMM steps of the run (:func:`pangeo_fish.time_steps.hmm_time_steps`, or
        the ``time_bnds`` coordinate of ``compute_diff``), used as they are, so that
        the river and the sea use the very same windows, gaps and shortened windows
        included.  Aligned with ``station_field`` (``ValueError`` otherwise).
    time_bnds : array-like (n, 2), optional
        Explicit windows ``[start, end)`` of the steps of ``station_field``.
    aggregate : {"median", "mean"}, default: "median"
        How the tag temperatures of a step are combined, as for
        :func:`pangeo_fish.helpers.compute_diff` (the station value is one per step,
        so this is the aggregate of the tag minus the station).

    Returns
    -------
    xarray.DataArray
        ``diff`` with the dimensions and coordinates of ``station_field``.
    """
    if "time" not in station_field.dims:
        raise ValueError("station_field needs a time dimension")
    step = station_field["time"].values
    if step.size < 2:
        raise ValueError("station_field needs at least two time steps")
    from pangeo_fish.diff import check_aggregate
    from pangeo_fish.time_steps import model_on_steps, reshape_by_steps, resolve_steps

    # the windows of compute_diff: [start, end), from time_bnds or the label convention
    steps = resolve_steps(
        station_field,
        steps=steps,
        time_bnds=time_bnds,
        time_label=time_label,
        hmm_time_step=hmm_time_step,
    )
    station_field = model_on_steps(station_field, steps)
    step = steps["time"].values
    temp = tag["temperature"].astype("float64")
    log = xr.Dataset({"temperature": temp.where(np.isfinite(temp))})
    reshaped = reshape_by_steps(log, steps)
    check_aggregate(aggregate)
    tag_mean = getattr(reshaped["temperature"], aggregate)("obs", skipna=True)
    tag_mean = xr.DataArray(tag_mean.values, dims="time", coords={"time": step})
    out = (tag_mean - station_field.drop_vars("n_stations", errors="ignore")).rename(
        "diff"
    )
    return out.transpose(*station_field.dims).assign_attrs(
        station_field.attrs
        | {"diff_convention": "tag minus station (as diff_z)", "aggregate": aggregate}
    )


def _positions_in(zuniq, other, name):
    """Positions in ``other`` of the leaves ``zuniq``; ``ValueError`` if the sets differ."""
    zuniq = np.asarray(zuniq, dtype="uint64")
    other = np.asarray(other, dtype="uint64")
    order = np.argsort(other)
    pos = np.searchsorted(other[order], zuniq)
    pos[pos == other.size] = 0
    found = order[pos]
    if other.size != zuniq.size or not (other[found] == zuniq).all():
        raise ValueError(f"{name} is on a different leaf set (zuniq ids differ)")
    return found


def _align_cells(reference, field, name):
    """``field`` with its cells in the order of the ``zuniq`` ids ``reference``.

    Without a ``zuniq`` coordinate only the number of cells can be checked.
    """
    if "zuniq" not in field.coords:
        if field.sizes[CELLS] != len(reference):
            raise ValueError(f"{name} is on a different leaf set")
        return field
    pos = _positions_in(reference, field["zuniq"].values, name)
    return field.isel({CELLS: pos})


def combine_station_and_model(station_field, model_diff_field, where):
    """Station-based values where ``where`` is True, model values elsewhere.

    Both fields are on the leaves (``cells``), typically the output of
    :func:`station_temperature_diff` and of :func:`diff_on_leaves` (a temperature
    *difference* each, same sign and time axis; never mix a raw station temperature with a
    model difference).  ``where`` is a boolean over the leaves (:func:`river_leaf_mask`).
    No fallback: a NaN of the chosen source stays NaN (a river leaf no station reaches, a
    step without observation), so that a missing input is seen, not hidden.

    Returns
    -------
    xarray.DataArray
        The combined field, with the coordinate ``diff_source`` on ``cells``
        (0 model, 1 stations).
    """
    where = np.asarray(where)
    if where.dtype != bool or where.shape != (station_field.sizes[CELLS],):
        raise ValueError("where must be a boolean array over the leaves")
    if station_field.sizes[CELLS] != model_diff_field.sizes[CELLS]:
        raise ValueError("the two fields are on different leaf sets")
    if "zuniq" in model_diff_field.coords:
        # the two fields (and ``where``) are in the order of the model field
        station_field = _align_cells(
            model_diff_field["zuniq"].values, station_field, "station_field"
        )
    w = xr.DataArray(where, dims=CELLS)
    model = model_diff_field.drop_vars("n_stations", errors="ignore")
    station = station_field.drop_vars("n_stations", errors="ignore")
    station = (
        station.assign_coords({CELLS: model[CELLS]})
        if CELLS in model.coords
        else station
    )
    if "zuniq" in station.coords and "zuniq" in model.coords:
        station = station.drop_vars("zuniq")
    out = xr.where(w, station.transpose(*model.dims), model, keep_attrs=False)
    out = out.transpose(*model.dims).assign_attrs(
        dict(model_diff_field.attrs)
        | {
            "diff_convention": "tag minus expected temperature (model or station, see diff_source)"
        }
    )
    return out.assign_coords(diff_source=(CELLS, where.astype("int8")))


def tide_constants_with_gauges(
    constants, gauge_constants, stations, grid, *, where, max_distance_m
):
    """Tidal constants of tide gauges on the river leaves, the model's elsewhere.

    Variant B of the Scheldt study: the leaves of ``where`` (the river leaves,
    including a tidal estuary) take the gauge constants interpolated along the water
    (``interpolate_around_obstacles`` on the complex constants: amplitude and unwrapped phase),
    the other leaves keep ``constants`` (FES, from :func:`tide_constants_on_leaves`).
    There is a jump of the constants at the border of ``where``; it is not smoothed.

    Parameters
    ----------
    constants : xarray.Dataset
        As returned by :func:`tide_constants_on_leaves`, on the same leaf set.
    gauge_constants : xarray.DataArray
        Complex ``A exp(iG)`` with dimensions ``station`` and ``constituent``, in the
        convention of ``constants`` (the caller converts amplitude and phase); it needs
        every constituent of ``constants``.
    stations, grid, max_distance_m
        As in :func:`station_values_on_leaves`.
    where : array of bool over the leaves
        Leaves that take the gauges.

    Returns
    -------
    xarray.Dataset
        As ``constants`` plus the coordinate ``tide_source`` on ``cells`` (0 FES, 1 gauges).
        A ``where`` leaf the gauges do not reach is NaN (with a ``RuntimeWarning``).
    """
    from pangeo_fish import tide_healpix as th

    leaves = _as_leaves(grid)
    where = np.asarray(where)
    if where.dtype != bool or where.shape != (len(leaves),):
        raise ValueError("where must be a boolean array over the leaves")
    key = "zuniq" if "zuniq" in constants.coords else None
    if key is not None:
        pos = _positions_in(leaves.zuniq, constants[key].values, "constants")
        constants = constants.isel({CELLS: pos})
    elif constants.sizes[CELLS] != len(leaves):
        raise ValueError("constants are on a different leaf set")
    names = [str(c) for c in constants["constituent"].values]
    have = [str(c) for c in gauge_constants["constituent"].values]
    if not set(names) <= set(have):
        raise ValueError(
            f"gauges lack the constituents {sorted(set(names) - set(have))}"
        )
    gauges = station_values_on_leaves(
        gauge_constants.sel(constituent=names),
        stations,
        leaves,
        max_distance_m=max_distance_m,
    )
    g = gauges.transpose("constituent", CELLS).values
    c = th.as_complex(constants).transpose("constituent", ...).values.copy()
    missing = (
        where & ~leaves.blocked & ~(np.isfinite(g.real) & np.isfinite(g.imag)).all(0)
    )
    if missing.any():
        warnings.warn(
            f"{int(missing.sum())} gauge-tide leaves are not reached by any gauge (NaN)",
            RuntimeWarning,
            stacklevel=2,
        )
    c[:, where] = g[:, where]
    ds = th.harmonic_constants_dataset(
        c,
        names,
        th.make_leaf_ids(leaves.zuniq, leaves.ellipsoid),
        attrs=dict(constants.attrs),
    )
    keep = {
        k: v
        for k, v in constants.coords.items()
        if CELLS in v.dims and k not in ds.coords
    }
    return ds.assign_coords(keep).assign_coords(
        tide_source=(CELLS, where.astype("int8"))
    )
