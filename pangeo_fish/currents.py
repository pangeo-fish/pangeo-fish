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
"""

import dask
import dask.array as da
import numpy as np
import xarray as xr

M_PER_S_TO_KM_PER_DAY = 86.4
"""1 m/s is 86.4 km per day."""

_DEPTH_NAMES = ("depth", "elevation", "lev", "z")
_TIME_NAMES = ("time",)
_LON_NAMES = ("longitude", "lon", "x")
_LAT_NAMES = ("latitude", "lat", "y")
_HISTOGRAM_BINS = 20000


def _find(ds, names, what):
    for name in names:
        if name in ds.coords or name in ds.dims:
            return name
    raise ValueError(f"no {what} coordinate found; looked for {list(names)}.")


def _region_mask(ds, region):
    """Boolean mask (broadcastable against the speed) of the region."""
    if isinstance(region, xr.DataArray):
        return region.astype(bool)
    if isinstance(region, np.ndarray):
        raise TypeError("region as an array must be an xarray.DataArray.")
    lon = ds[_find(ds, _LON_NAMES, "longitude")]
    lat = ds[_find(ds, _LAT_NAMES, "latitude")]
    if isinstance(region, (tuple, list)):
        if len(region) != 4:
            raise ValueError("a box is (lon_min, lat_min, lon_max, lat_max).")
        lon_min, lat_min, lon_max, lat_max = region
        return (lon >= lon_min) & (lon <= lon_max) & (lat >= lat_min) & (lat <= lat_max)
    # shapely polygon (optional dependency)
    try:
        import shapely
    except ImportError as e:  # pragma: no cover
        raise ImportError("a polygon region needs shapely.") from e
    lon_b, lat_b = xr.broadcast(lon, lat)
    inside = shapely.contains_xy(
        region, np.asarray(lon_b.values).ravel(), np.asarray(lat_b.values).ravel()
    ).reshape(lon_b.shape)
    return xr.DataArray(inside, dims=lon_b.dims, coords=lon_b.coords)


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
        The reduction stays lazy until the single final ``dask.compute``.
    region : tuple, shapely polygon or xarray.DataArray, optional
        The study area: a box ``(lon_min, lat_min, lon_max, lat_max)``, a shapely
        polygon (``shapely`` is optional), or a boolean mask on the horizontal
        dimensions. By default the whole grid.
    depth_range : tuple of float, optional
        ``(min, max)`` in metres (positive down), both included. By default every
        depth. The fastest currents are in the surface layers, so a range that
        leaves them out lowers the bound.
    quantile : float, optional
        A high quantile in ``(0, 1)`` of the speeds (e.g. ``0.99``), to avoid
        single-cell spikes. Exact for in-memory data; for dask data it comes from
        a histogram with 20000 bins between 0 and the maximum, so it is within
        ``maximum / 20000`` of the exact value.
    time : slice or tuple, optional
        ``(start, stop)`` or a ``slice`` of times, both included.

    Returns
    -------
    dict
        ``max_km_per_day``: the maximum speed (NaN if no valid cell);
        ``quantile`` and ``quantile_km_per_day`` (only if ``quantile`` is given);
        ``where``: the coordinates (``time``, depth, and the horizontal
        dimensions, with longitude and latitude when they are coordinates) of
        the first cell of the maximum; ``depth_range``: the range used (the
        depths with values if ``depth_range`` is not given);
        ``n_values``, ``n_cells`` and ``n_times``: the numbers of valid values,
        of horizontal cells and of times used. Land cells (NaN) are ignored.
    """
    if "uo" not in currents or "vo" not in currents:
        raise ValueError("currents must have the variables 'uo' and 'vo'.")
    ds = currents[["uo", "vo"]]

    if time is not None:
        time_dim = _find(ds, _TIME_NAMES, "time")
        if not isinstance(time, slice):
            time = slice(*time)
        ds = ds.sel({time_dim: time})

    speed = np.hypot(ds["uo"], ds["vo"]) * M_PER_S_TO_KM_PER_DAY
    speed.name = "speed"

    if region is not None:
        speed = speed.where(_region_mask(ds, region))
    depth_dim = None
    if depth_range is not None:
        depth_dim = _find(ds, _DEPTH_NAMES, "depth")
        lo, hi = depth_range
        if lo > hi:
            raise ValueError("depth_range is (min, max) with min <= max.")
        depth = ds[depth_dim]
        speed = speed.where((depth >= lo) & (depth <= hi))
    else:
        depth_dim = next((n for n in _DEPTH_NAMES if n in speed.dims), None)
    time_dim = next((n for n in _TIME_NAMES if n in speed.dims), None)

    valid = speed.notnull()
    vmax = speed.max(skipna=True)
    hit = speed == vmax
    other = [d for d in speed.dims]
    per_dim = {d: hit.any([o for o in other if o != d]) for d in other}
    n_values = valid.sum()
    horiz = [d for d in speed.dims if d not in (time_dim, depth_dim)]
    n_cells = valid.any([d for d in speed.dims if d in (time_dim, depth_dim)]).sum()
    n_times = (
        valid.any([d for d in speed.dims if d != time_dim]).sum()
        if time_dim
        else xr.DataArray(1)
    )
    depth_used = (
        valid.any([d for d in speed.dims if d != depth_dim]) if depth_dim else None
    )

    pending = dict(
        vmax=vmax,
        per_dim=per_dim,
        n_values=n_values,
        n_cells=n_cells,
        n_times=n_times,
        depth_used=depth_used,
    )
    quantile_value = None
    if quantile is not None:
        if not 0 < quantile < 1:
            raise ValueError("quantile must be in (0, 1).")
        if isinstance(speed.data, da.Array):
            (vmax_now,) = dask.compute(vmax)
            top = float(vmax_now) if np.isfinite(vmax_now) else 1.0
            counts, edges = da.histogram(
                speed.data, bins=_HISTOGRAM_BINS, range=(0.0, top or 1.0)
            )
            pending["counts"] = counts
            pending["edges"] = edges
        else:
            pending["quantile"] = speed.quantile(quantile, skipna=True)
    out = dask.compute(pending)[0]

    result = {"max_km_per_day": float(out["vmax"])}
    if quantile is not None:
        if "quantile" in out:
            quantile_value = float(out["quantile"])
        else:
            counts = np.asarray(out["counts"], dtype=float)
            total = counts.sum()
            if total == 0:
                quantile_value = float("nan")
            else:
                cdf = np.cumsum(counts) / total
                i = int(np.searchsorted(cdf, quantile))
                quantile_value = float(out["edges"][min(i + 1, len(counts))])
        result["quantile"] = quantile
        result["quantile_km_per_day"] = quantile_value

    where = {}
    if np.isfinite(result["max_km_per_day"]):
        idx = {d: int(np.argmax(np.asarray(v))) for d, v in out["per_dim"].items()}
        for d, i in idx.items():
            if d in speed.coords:
                where[d] = speed[d].isel({d: i}).values.item()
            else:
                where[d] = i
        point = speed.isel(idx)
        for name in (*_LON_NAMES, *_LAT_NAMES):
            if name in point.coords and name not in where:
                where[name] = point[name].values.item()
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
    del horiz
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
