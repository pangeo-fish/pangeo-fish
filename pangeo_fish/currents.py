"""Maximum current speed of a study area, the bound of passive movement.

A passive behaviour segment (``drift``, ``carcass_drift``: the animal is carried
by the water) cannot move faster than the water: the upper bound of its movement
is the maximum current speed of the study area, from the ocean model. This module
computes it from model currents (``uo`` eastward, ``vo`` northward, in m/s) and
turns it into the ``max_speed_km_per_day`` of the segments table, see
:py:func:`drift_bounds` and ``docs/segments.md``.

The module does not download anything. Open the currents with the same
Copernicus Marine datasets as :py:func:`pangeo_fish.helpers.load_model` (for
example ``cmems_mod_ibi_phy_anfc_0.027deg-3D_PT1H-m``, hourly 3D with tides, which
holds ``uo`` and ``vo`` next to ``thetao``), and pass the lazy dataset.
``load_model(..., variables=["uo", "vo"])`` loads them with the other model
fields when the product has them.
"""

import warnings

import dask
import dask.array as da
import numpy as np
import xarray as xr

M_PER_S_TO_KM_PER_DAY = 86.4
"""1 m/s is 86.4 km per day."""

_DEPTH_NAMES = ("depth", "lev", "z")
_TIME_NAMES = ("time",)
_LON_NAMES = ("longitude", "lon", "nav_lon")
_LAT_NAMES = ("latitude", "lat", "nav_lat")
_HISTOGRAM_BINS = 20000


def _find(ds, names, what):
    for name in names:
        if name in ds.coords or name in ds.dims:
            return name
    raise ValueError(f"no {what} coordinate found; looked for {list(names)}.")


def _scalar(value):
    """Python scalar, except date-times which stay numpy ``datetime64``."""
    value = np.asarray(value)[()]
    if isinstance(value, (np.datetime64, np.timedelta64)):
        return value
    return value.item()


def _range_sel(coord, lo, hi):
    """Slice selecting ``[lo, hi]`` on a monotonic 1-D index, or None."""
    index = coord.to_index()
    if index.is_monotonic_increasing:
        return slice(lo, hi)
    if index.is_monotonic_decreasing:
        return slice(hi, lo)
    return None


def _preselect(ds, name, lo, hi):
    """Cheap ``sel`` on a 1-D dimension coordinate (before any data is read)."""
    if name in ds.dims and ds[name].ndim == 1 and ds[name].size:
        sel = _range_sel(ds[name], lo, hi)
        if sel is not None:
            return ds.sel({name: sel})
    return ds


def _wrap_lon(x, convention):
    """Longitude ``x`` in the grid convention (``"360"``: 0..360, else -180..180)."""
    return x % 360.0 if convention == "360" else ((x + 180.0) % 360.0) - 180.0


def _lon_convention(lon):
    return "360" if lon.size and float(lon.max()) > 180.0 else "180"


def _region_mask(ds, region):
    """Boolean mask (broadcastable against the speed) of the region."""
    if isinstance(region, xr.DataArray):
        if region.dtype.kind == "f":
            region = region.fillna(0)
        return region.astype(bool)
    if isinstance(region, np.ndarray):
        raise TypeError("region as an array must be an xarray.DataArray.")
    lon = ds[_find(ds, _LON_NAMES, "longitude")]
    lat = ds[_find(ds, _LAT_NAMES, "latitude")]
    if isinstance(region, (tuple, list)):
        if len(region) != 4:
            raise ValueError("a box is (lon_min, lat_min, lon_max, lat_max).")
        lon_min, lat_min, lon_max, lat_max = region
        inside_lat = (lat >= lat_min) & (lat <= lat_max)
        if lon_max - lon_min >= 360.0:
            return inside_lat
        convention = _lon_convention(lon)
        lo, hi = _wrap_lon(lon_min, convention), _wrap_lon(lon_max, convention)
        if lo <= hi:
            inside_lon = (lon >= lo) & (lon <= hi)
        else:  # the box crosses the antimeridian (or the 0/360 cut)
            inside_lon = (lon >= lo) | (lon <= hi)
        return inside_lon & inside_lat
    # shapely polygon (optional dependency)
    try:
        import shapely
    except ImportError as e:  # pragma: no cover
        raise ImportError("a polygon region needs shapely.") from e
    lon_b, lat_b = xr.broadcast(lon, lat)
    x = np.asarray(lon_b.values).ravel()
    y = np.asarray(lat_b.values).ravel()
    # the polygon may be in either longitude convention
    inside = np.zeros(x.shape, dtype=bool)
    for shift in (0.0, -360.0, 360.0):
        inside |= shapely.contains_xy(region, x + shift, y)
    return xr.DataArray(
        inside.reshape(lon_b.shape), dims=lon_b.dims, coords=lon_b.coords
    )


def _check_depth(depth):
    values = np.asarray(depth.values, dtype=float)
    if values.size and np.nanmin(values) < 0 and np.nanmax(values) <= 0:
        raise ValueError(
            "the depth coordinate is negative (positive up, like an elevation); "
            "depth must be positive down: pass depth = -elevation."
        )


def max_current_speed(
    currents,
    *,
    region=None,
    depth_range=None,
    quantile=None,
    time=None,
):
    """Maximum current speed of an area, in km per day.

    Parameters
    ----------
    currents : xarray.Dataset
        The eastward ``uo`` and northward ``vo`` currents in m/s, on any grid
        (longitude / latitude model grid, or HEALPix cells), dask-chunked or not.
        The reduction is lazy and computed in a few passes: the maximum first, as
        a number, then everything that is compared with it, so that no pass keeps
        all the speeds in memory.
    region : tuple, shapely polygon or xarray.DataArray, optional
        The study area: a box ``(lon_min, lat_min, lon_max, lat_max)``, a shapely
        polygon (``shapely`` is optional), or a boolean mask on the horizontal
        dimensions (NaN counts as False). Longitudes are taken in the convention
        of the grid (0..360 or -180..180) and a box with ``lon_min > lon_max``
        crosses the antimeridian. Longitude and latitude are looked for under
        the names ``longitude``, ``lon``, ``nav_lon`` and ``latitude``, ``lat``,
        ``nav_lat`` (not the projected ``x`` / ``y``). A warning is given when
        the region contains no cell. By default the whole grid.
    depth_range : tuple of float, optional
        ``(min, max)`` in metres, positive down, both included. A depth
        coordinate that is negative (positive up, an elevation) is refused.
        By default every depth. The fastest currents are in the surface layers,
        so a range that leaves them out lowers the bound.
    quantile : float, optional
        A high quantile in ``(0, 1)`` of the speeds (e.g. ``0.99``), as a
        diagnostic. Exact for in-memory data; for dask data it is the upper
        edge of the bin of a histogram with 20000 bins between 0 and the
        maximum, so it lies in ``[exact, exact + maximum / 20000]``.
    time : slice, pair or single value, optional
        ``(start, stop)`` or a ``slice`` of times, both included; a single
        value selects that time.

    Returns
    -------
    dict
        ``max_km_per_day``: the maximum speed (NaN if no valid cell);
        ``quantile`` and ``quantile_km_per_day`` (only if ``quantile`` is given);
        ``where``: the coordinates (``time``, depth, and the horizontal
        dimensions, with longitude and latitude when they are coordinates) of
        the first maximum in the array order (times stay ``numpy.datetime64``);
        ``depth_range``: the range used (the depths with values if
        ``depth_range`` is not given); ``n_values``, ``n_cells`` and
        ``n_times``: the numbers of valid values, of horizontal cells and of
        times used. Land cells (NaN) are ignored.
    """
    if "uo" not in currents or "vo" not in currents:
        raise ValueError("currents must have the variables 'uo' and 'vo'.")
    ds = currents[["uo", "vo"]]

    if time is not None:
        time_dim = _find(ds, _TIME_NAMES, "time")
        if isinstance(time, (tuple, list)):
            if len(time) != 2:
                raise ValueError(
                    "time is a slice, a (start, stop) pair or a single value."
                )
            time = slice(*time)
        ds = ds.sel({time_dim: time})
        if time_dim not in ds.dims:
            ds = ds.expand_dims(time_dim)

    depth_dim = None
    for name in _DEPTH_NAMES:
        if name in ds.coords or name in ds.dims:
            depth_dim = name
            break
    if depth_range is not None and depth_dim is None:
        raise ValueError(f"no depth coordinate found; looked for {list(_DEPTH_NAMES)}.")
    if depth_dim is not None:
        _check_depth(ds[depth_dim])

    # select before reading: 1-D dimension coordinates only, exact masks follow
    if depth_range is not None:
        lo, hi = depth_range
        if lo > hi:
            raise ValueError("depth_range is (min, max) with min <= max.")
        ds = _preselect(ds, depth_dim, lo, hi)
    mask = None
    empty = False
    if region is not None:
        if isinstance(region, (tuple, list)) and len(region) == 4:
            lon_min, lat_min, lon_max, lat_max = region
            lon_name = _find(ds, _LON_NAMES, "longitude")
            conv = _lon_convention(ds[lon_name])
            ds = _preselect(ds, _find(ds, _LAT_NAMES, "latitude"), lat_min, lat_max)
            if lon_max - lon_min < 360.0:
                lo, hi = _wrap_lon(lon_min, conv), _wrap_lon(lon_max, conv)
                if lo <= hi:
                    ds = _preselect(ds, lon_name, lo, hi)
        elif not isinstance(region, (xr.DataArray, np.ndarray)):
            ds = _preselect(
                ds,
                _find(ds, _LAT_NAMES, "latitude"),
                region.bounds[1],
                region.bounds[3],
            )
        mask = _region_mask(ds, region)
        empty = mask.size == 0 or not bool(mask.any())
        if empty:
            warnings.warn(
                "the region contains no cell of the currents.",
                UserWarning,
                stacklevel=2,
            )

    if empty or any(n == 0 for n in ds["uo"].shape):
        nan = float("nan")
        result = {"max_km_per_day": nan}
        if quantile is not None:
            result.update(quantile=quantile, quantile_km_per_day=nan)
        result.update(
            where={},
            depth_range=(
                None
                if depth_range is None
                else (float(depth_range[0]), float(depth_range[1]))
            ),
            n_values=0,
            n_cells=0,
            n_times=0,
        )
        return result

    speed = np.hypot(ds["uo"], ds["vo"]) * M_PER_S_TO_KM_PER_DAY
    speed.name = "speed"
    if mask is not None:
        speed = speed.where(mask)
    if depth_range is not None:
        depth = ds[depth_dim]
        speed = speed.where((depth >= lo) & (depth <= hi))
    time_dim = next((n for n in _TIME_NAMES if n in speed.dims), None)
    depth_dim = depth_dim if depth_dim in speed.dims else None

    valid = speed.notnull()
    vmax = speed.max(skipna=True)
    n_values = valid.sum()
    n_cells = valid.any([d for d in speed.dims if d in (time_dim, depth_dim)]).sum()
    n_times = (
        valid.any([d for d in speed.dims if d != time_dim]).sum()
        if time_dim
        else xr.DataArray(1)
    )
    depth_used = (
        valid.any([d for d in speed.dims if d != depth_dim]) if depth_dim else None
    )

    if quantile is not None and not 0 < quantile < 1:
        raise ValueError("quantile must be in (0, 1).")
    is_dask = isinstance(speed.data, da.Array)
    # pass 1: the maximum as a number, and the counts
    pending = dict(
        vmax=vmax,
        n_values=n_values,
        n_cells=n_cells,
        n_times=n_times,
        depth_used=depth_used,
    )
    if quantile is not None and not is_dask:
        pending["quantile"] = speed.quantile(quantile, skipna=True)
    out = dask.compute(pending)[0]
    vmax_now = float(out["vmax"])
    finite = bool(np.isfinite(vmax_now))

    # pass 2: everything compared with the number (the speeds are never held whole)
    pending2 = {}
    first_dim = speed.dims[0] if speed.ndim else None
    if finite and first_dim is not None:
        pending2["has"] = (speed == vmax_now).any(
            [d for d in speed.dims if d != first_dim]
        )
    if quantile is not None and is_dask:
        counts, edges = da.histogram(
            speed.data,
            bins=_HISTOGRAM_BINS,
            range=(0.0, vmax_now if finite and vmax_now > 0 else 1.0),
        )
        pending2["counts"] = counts
        pending2["edges"] = edges
    out2 = dask.compute(pending2)[0] if pending2 else {}

    result = {"max_km_per_day": vmax_now}
    if quantile is not None:
        if "quantile" in out:
            quantile_value = float(out["quantile"])
        else:
            counts = np.asarray(out2["counts"], dtype=float)
            total = counts.sum()
            if total == 0:
                quantile_value = float("nan")
            else:
                cdf = np.cumsum(counts) / total
                i = int(np.searchsorted(cdf, quantile))
                quantile_value = float(out2["edges"][min(i + 1, len(counts))])
        result["quantile"] = quantile
        result["quantile_km_per_day"] = quantile_value

    where = {}
    if finite:
        if first_dim is None:
            idx = {}
        else:
            # first maximum in array order: first slab along the first dimension
            # that holds one, then the first hit inside it
            i0 = int(np.argmax(np.asarray(out2["has"])))
            slab = speed.isel({first_dim: i0}).compute()
            rest = np.unravel_index(
                int(np.argmax((slab.values == vmax_now).ravel())), slab.shape
            )
            idx = {
                first_dim: i0,
                **dict(zip(slab.dims, (int(i) for i in rest), strict=True)),
            }
        for d, i in idx.items():
            where[d] = _scalar(speed[d].isel({d: i}).values) if d in speed.coords else i
        point = speed.isel(idx)
        for name in (*_LON_NAMES, *_LAT_NAMES):
            if name in point.coords and name not in where:
                where[name] = _scalar(point[name].values)
    result["where"] = where
    if depth_range is not None:
        result["depth_range"] = (float(depth_range[0]), float(depth_range[1]))
    elif out["depth_used"] is not None:
        d = speed[depth_dim].values[np.asarray(out["depth_used"])]
        result["depth_range"] = (
            (float(d.min()), float(d.max())) if d.size else (float("nan"),) * 2
        )
    else:
        result["depth_range"] = None
    result["n_values"] = int(out["n_values"])
    result["n_cells"] = int(out["n_cells"])
    result["n_times"] = int(out["n_times"])
    return result


def drift_bounds(max_current_km_per_day, alive_max_km_per_day):
    """Upper movement bounds of the passive segments, in km per day.

    Decided by the maintainer (2026-12-03): a passive behaviour is "carried by
    the water", so ``drift`` and ``carcass_drift`` are bounded by the maximum
    current speed of the study area (:py:func:`max_current_speed`); a
    ``weakened`` animal swims a little on top of the current: that bound plus
    one third of the bound of the ``alive`` behaviour.

    Returns
    -------
    dict
        ``{"drift": v, "carcass_drift": v, "weakened": v + alive / 3}``, the
        values for the ``max_speed_km_per_day`` column of the segments table.
    """
    v = float(max_current_km_per_day)
    alive = float(alive_max_km_per_day)
    if not (v > 0 and alive > 0):
        raise ValueError("both speeds must be above 0.")
    return {"drift": v, "carcass_drift": v, "weakened": v + alive / 3.0}
