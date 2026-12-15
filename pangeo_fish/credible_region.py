"""Credible regions of the daily position and their maps.

The region of a day is the set of highest-density cells (or leaves) that holds a share
``mass`` (default 95 %) of the probability: a highest posterior density (HPD) region.
:py:func:`credible_region` computes it on any grid (one level, or the mixed-level
leaves of a ``zuniq`` grid); :py:func:`plot_credible_track` draws the decoded track
with the regions on one map; :py:func:`plot_credible_sheet` draws one panel per day.

The dataset passed to the functions is one grid, on the dimension ``cells``:

- a mixed-level grid has the coordinate ``zuniq`` (its ``ellipsoid`` attribute is the
  ellipsoid of the leaves);
- a one-level grid has the coordinate ``cell_ids`` with the attributes ``level``,
  ``indexing_scheme`` and ``ellipsoid`` (or a decoded xdggs index).

The cells are drawn with the vertices of ``healpix_geo`` on the ellipsoid of the grid.
A grid that records no ellipsoid is read as WGS84, with the usual
:py:class:`pangeo_fish.dggs.MissingEllipsoidWarning`.

Longitudes on the maps are continuous over the grid. A grid that does not cross the
antimeridian (longitude +-180 degrees) is drawn from -180 to 180 degrees; one that
crosses it, and not the Greenwich meridian, from 0 to 360 degrees; one that crosses
both, in the 360 degrees that start in the widest stretch of longitude without a cell.
The cells, the track, release, recapture and the coastline are all brought to that
range, whatever the convention they come in (-180..180 or 0..360). The table of
:py:func:`credible_region_table` keeps the longitudes of the track as they are given.
A grid that goes all round the globe, or holds a pole, is not supported.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

__all__ = [
    "credible_region",
    "credible_region_table",
    "cell_areas_km2",
    "plot_credible_track",
    "credible_track_layers",
    "plot_credible_sheet",
    "NAVY",
    "PINK",
    "ORANGE",
    "LIGHT_BLUE",
]

#: Colours (navy, pink, orange, light blue): no green.
NAVY, PINK, ORANGE, LIGHT_BLUE = "#1f2d6b", "#e0457b", "#f28e2b", "#6fb1e0"
_PANEL_BLUE = "#9ecae9"


# ---------------------------------------------------------------------------
# grid
# ---------------------------------------------------------------------------


def _lon_centre(lon):
    """Centre of the 360 degrees of longitude that hold ``lon`` in one piece.

    The range is cut in the widest stretch without a value: at +-180 degrees (centre
    0) if that stretch holds the antimeridian, else at 0 degrees (centre 180) if it
    holds the Greenwich meridian, else in its middle.
    """
    lon = np.asarray(lon, dtype="float64")
    lon = np.unique(np.mod(lon[np.isfinite(lon)], 360.0))
    if lon.size == 0:
        return 0.0
    gaps = np.diff(np.append(lon, lon[0] + 360.0))
    k = int(np.argmax(gaps))
    lo, hi = lon[k], lon[k] + gaps[k]  # the widest empty stretch; hi may pass 360
    if lo <= 180.0 <= hi or lo <= 540.0 <= hi:
        return 0.0
    if hi >= 360.0:
        return 180.0
    return float(np.mod((lo + hi) / 2.0, 360.0) - 180.0)


def _wrap(lon, centre):
    """``lon`` moved by whole turns into ``[centre - 180, centre + 180)``."""
    lon = np.asarray(lon, dtype="float64")
    return centre + np.mod(lon - centre + 180.0, 360.0) - 180.0


class _Grid:
    """The cells of a dataset: their areas, vertices, centres and positions."""

    def __init__(self, ds):
        from pangeo_fish import dggs

        self._centres = None
        self._lon_centre = None

        if "zuniq" in ds.coords:
            self.kind = "zuniq"
            self.zuniq = np.asarray(ds["zuniq"].values, dtype="uint64")
            self.ellipsoid = dggs.zuniq_ellipsoid(ds)
            self.size = self.zuniq.size
        elif "cell_ids" in ds.variables:
            info = _grid_info(ds)
            self.kind = info["indexing_scheme"]
            self.level = info["level"]
            self.ids = np.asarray(ds["cell_ids"].values, dtype="uint64")
            self.ellipsoid = dggs.canonical_ellipsoid(info["ellipsoid"])
            self.size = self.ids.size
        else:
            raise ValueError(
                "the dataset has neither a 'zuniq' nor a 'cell_ids' coordinate: it"
                " is not on a HEALPix grid"
            )

    def _module(self):
        import healpix_geo

        return healpix_geo.ring if self.kind == "ring" else healpix_geo.nested

    def levels(self):
        if self.kind == "zuniq":
            import healpix_geo.zuniq

            return np.asarray(healpix_geo.zuniq.to_nested(self.zuniq)[1], dtype="int64")
        return np.full(self.size, self.level, dtype="int64")

    def area_km2(self):
        """Area of each cell in km2 (an array on a mixed grid, a float on a one-level grid)."""
        import healpix_analyse

        if self.kind == "zuniq":
            area = healpix_analyse.leaf_area(self.levels(), ellipsoid=self.ellipsoid)
            return np.asarray(area, dtype="float64") / 1.0e6
        area = healpix_analyse.leaf_area(
            np.array([self.level]), ellipsoid=self.ellipsoid
        )
        return float(np.asarray(area, dtype="float64")[0]) / 1.0e6

    def vertices(self, index):
        """Polygons ``(len(index), 4, 2)`` (lon, lat) of the cells at ``index``."""
        index = np.asarray(index, dtype="int64")
        if self.kind == "zuniq":
            import healpix_geo.zuniq

            lon, lat = healpix_geo.zuniq.vertices(
                self.zuniq[index], ellipsoid=self.ellipsoid
            )
        else:
            lon, lat = self._module().vertices(
                self.ids[index], self.level, ellipsoid=self.ellipsoid
            )
        # each cell in one piece: its corners within 180 degrees of its centre, the
        # centre in the longitude range of the map
        centre = self.wrap(self.centres()[0][index])[:, None]
        lon = _wrap(lon, centre)
        return np.stack([lon, np.asarray(lat, dtype="float64")], axis=-1)

    @property
    def lon_centre(self):
        """Centre of the longitude range of the maps (see :py:func:`_lon_centre`)."""
        if self._lon_centre is None:
            self._lon_centre = _lon_centre(self.centres()[0])
        return self._lon_centre

    def wrap(self, lon):
        """Longitudes in the range of the maps, continuous over the grid."""
        return _wrap(lon, self.lon_centre)

    def centres(self):
        """``(lon, lat)`` of the cell centres, the longitudes as ``healpix_geo`` gives them."""
        if self._centres is None:
            self._centres = self._compute_centres()
        return self._centres

    def _compute_centres(self):
        if self.kind == "zuniq":
            import healpix_geo.zuniq

            lon, lat = healpix_geo.zuniq.healpix_to_lonlat(self.zuniq, self.ellipsoid)
        else:
            lon, lat = self._module().healpix_to_lonlat(
                self.ids, self.level, ellipsoid=self.ellipsoid
            )
        return np.asarray(lon, dtype="float64"), np.asarray(lat, dtype="float64")

    def locate(self, lon, lat):
        """Position of the cell containing each point, -1 where no cell does."""
        import healpix_geo.nested

        lon = np.asarray(lon, dtype="float64")
        lat = np.asarray(lat, dtype="float64")
        out = np.full(lon.shape, -1, dtype="int64")
        ok = np.isfinite(lon) & np.isfinite(lat)
        sub = out[ok]
        if self.kind == "zuniq":
            order = np.argsort(self.zuniq)
            keys = self.zuniq[order]
            for level in np.unique(self.levels()):
                ids = healpix_geo.nested.lonlat_to_healpix(
                    lon[ok], lat[ok], int(level), ellipsoid=self.ellipsoid
                )
                zu = healpix_geo.nested.to_zuniq(
                    np.asarray(ids, dtype="uint64"), int(level)
                )
                pos = np.clip(np.searchsorted(keys, zu), 0, keys.size - 1)
                hit = keys[pos] == zu
                sub[hit] = order[pos[hit]]
        else:
            ids = self._module().lonlat_to_healpix(
                lon[ok], lat[ok], self.level, ellipsoid=self.ellipsoid
            )
            ids = np.asarray(ids, dtype="uint64")
            order = np.argsort(self.ids)
            keys = self.ids[order]
            pos = np.clip(np.searchsorted(keys, ids), 0, keys.size - 1)
            hit = keys[pos] == ids
            sub[hit] = order[pos[hit]]
        out[ok] = sub
        return out


def _grid_info(ds):
    attrs = dict(ds["cell_ids"].attrs)
    info = None
    try:
        info = ds.dggs.grid_info
    except Exception:
        pass
    level = getattr(info, "level", None)
    if level is None:
        level = attrs.get("level")
    if level is None:
        raise ValueError("cell_ids has no 'level' attribute: the grid level is unknown")
    scheme = getattr(info, "indexing_scheme", None) or attrs.get(
        "indexing_scheme", "nested"
    )
    ellipsoid = getattr(info, "ellipsoid", None)
    if ellipsoid is None:
        ellipsoid = attrs.get("ellipsoid")
    return {"level": int(level), "indexing_scheme": scheme, "ellipsoid": ellipsoid}


def cell_areas_km2(ds, *, water=True):
    """Area of the cells of a dataset in km2.

    Parameters
    ----------
    ds : xarray.Dataset
        A grid, see the module documentation.
    water : bool, default: True
        ``True`` (default): the water area, the area of the whole cell multiplied by
        the variable ``wet_fraction`` of the dataset (1 where it is absent), so that
        a leaf that is partly land is not favoured. ``False``: the area of the whole
        cell, from ``healpix_analyse.leaf_area`` on the ellipsoid of the grid (the
        area that ``states_density`` of :py:func:`pangeo_fish.helpers.compute_states`
        uses today).

    Returns
    -------
    numpy.ndarray or float
        One value per cell on a mixed-level grid, one float on a one-level grid
        (unless ``water`` and ``wet_fraction`` make it vary).
    """
    area = _Grid(ds).area_km2()
    if water and "wet_fraction" in ds.variables:
        area = area * np.asarray(ds["wet_fraction"].values, dtype="float64")
    return area


# ---------------------------------------------------------------------------
# computation
# ---------------------------------------------------------------------------


def credible_region(states, *, mass=0.95, area=None, dim="cells"):
    """Highest-posterior-density region reaching probability ``mass`` at each step.

    The cells are ranked by probability **per unit area** (``states / area``) and
    included in that order until their cumulative probability reaches ``mass``.
    The final cell is included whole. With unequal cell areas, minimising total
    area over arbitrary subsets of whole cells is a different optimisation problem.

    Parameters
    ----------
    states : xarray.DataArray or array-like
        Probability of each cell, ``(time, cells)``, summing to one per time step
        (it is normalised by its own sum, so a sum a little off one is harmless).
        NaN counts as zero. A plain array is read as ``(time, cells)``.
    mass : float, default: 0.95
        Probability to reach, in ``(0, 1]``.
    area : array-like or float, optional
        Area of each cell (km2): one value per cell, or one number for equal areas.
        Without it the cells are taken to have equal areas and are ordered by
        probability (the case of a one-level grid). The areas must be positive and
        finite (zero is allowed for a cell without water and without probability).
        Use the **water area**, :py:func:`cell_areas_km2` (default
        ``water=True``): the cells are then ordered by probability per km2 of water.
        ``cell_areas_km2(ds, water=False)`` gives the whole cell area, the area of
        ``states_density`` today.
    dim : str, default: "cells"
        Name of the cell dimension of a DataArray.

    Returns
    -------
    xarray.Dataset
        ``region`` (bool, ``(time, cells)``), the cells of the region;
        ``n_cells`` (time); ``mass`` (time), the probability reached (at least the
        ``mass`` asked, NaN for a step without probability, where the region is
        empty); ``area_km2`` (time), the area of the region, only if ``area`` is
        given and not a single float (with one float the area is
        ``n_cells * area``).

    Notes
    -----
    Cells of equal density are taken in the order of the array; cells without
    probability are never taken.
    """
    if not 0 < mass <= 1:
        raise ValueError(f"mass must be in (0, 1], got {mass}")
    if isinstance(states, xr.DataArray):
        da = states
        if da.ndim != 2 or dim not in da.dims:
            raise ValueError(
                f"states must be two-dimensional with the dimension {dim!r}, got {da.dims}"
            )
        da = da.transpose(..., dim) if da.dims[-1] != dim else da
        tdim = da.dims[0]
        coords = {k: v for k, v in da.coords.items()}
    else:
        values = np.asarray(states)
        if values.ndim != 2:
            raise ValueError(f"states must be (time, cells), got shape {values.shape}")
        tdim = "time"
        da = xr.DataArray(values, dims=(tdim, dim))
        coords = {}
    values = np.nan_to_num(np.asarray(da.values, dtype="float64"), nan=0.0)
    if (values < 0).any():
        raise ValueError("states has negative probabilities")
    nt, nc = values.shape

    area_arr = None
    if area is not None:
        area_arr = np.broadcast_to(np.asarray(area, dtype="float64"), (nc,))
        if not (np.isfinite(area_arr).all() and (area_arr >= 0).all()):
            raise ValueError("area must be non-negative and finite")
        if ((area_arr == 0) & (values > 0).any(axis=0)).any():
            raise ValueError("a cell of zero area has probability")
    if area_arr is None:
        density = values
    else:
        with np.errstate(divide="ignore", invalid="ignore"):
            density = np.where(
                area_arr > 0, values / np.where(area_arr > 0, area_arr, 1.0), 0.0
            )

    region = np.zeros((nt, nc), dtype=bool)
    reached = np.full(nt, np.nan)
    for t in range(nt):
        total = values[t].sum()
        if total <= 0:
            continue
        order = np.argsort(-density[t], kind="stable")
        order = order[values[t, order] > 0]
        cumulative = np.cumsum(values[t, order]) / total
        n = min(int(np.searchsorted(cumulative, mass - 1e-12)) + 1, order.size)
        region[t, order[:n]] = True
        reached[t] = cumulative[n - 1]

    out = xr.Dataset(
        {
            "region": ((tdim, dim), region),
            "n_cells": (tdim, region.sum(axis=1)),
            "mass": (tdim, reached),
        }
    )
    if area_arr is not None and np.ndim(area) > 0:
        out["area_km2"] = (tdim, (region * area_arr).sum(axis=1))
    elif area_arr is not None:
        out["area_km2"] = (tdim, region.sum(axis=1) * float(area_arr[0]))
    out["region"].attrs = {
        "long_name": f"highest-density region holding at least {mass:.0%} of the probability"
    }
    out.attrs["requested_mass"] = float(mass)
    return out.assign_coords(
        {k: v for k, v in coords.items() if set(v.dims) <= {tdim, dim}}
    )


# ---------------------------------------------------------------------------
# track and labels
# ---------------------------------------------------------------------------


def _times(ds):
    if "time" not in ds.coords:
        raise ValueError("the dataset has no 'time' coordinate")
    return pd.DatetimeIndex(ds["time"].values)


def _lonlat_columns(df):
    for lon, lat in (("longitude", "latitude"), ("lon", "lat")):
        if lon in df and lat in df:
            return lon, lat
    raise ValueError("the track needs 'longitude' and 'latitude' (or 'lon' and 'lat')")


def _track_positions(ds, grid, track):
    """``(lon, lat, index)`` of the track at each time of ``ds``.

    ``track`` is one of: a ``(time, cells)`` array with one cell per time step (the
    ``viterbi_track`` of a run: its largest value is the cell); a ``(lon, lat)`` pair of
    arrays, one value per time step; a dataset, data frame or ``movingpandas``
    trajectory with ``longitude`` and ``latitude`` (``lon``, ``lat``) on ``time``.
    ``index`` is the position of the cell that contains the point, -1 where none
    (also for a missing day, whose longitude and latitude are NaN: a time step of a
    cell array without any value, or a time missing from a table).
    """
    times = _times(ds)
    n = len(times)
    if isinstance(track, tuple | list) and len(track) == 2:
        lon, lat = (np.asarray(v, dtype="float64") for v in track)
        if lon.shape != (n,) or lat.shape != (n,):
            raise ValueError(f"the track needs {n} positions, got {lon.shape}")
        return lon, lat, grid.locate(lon, lat)
    if isinstance(track, xr.DataArray | np.ndarray) and np.ndim(track) == 2:
        if (
            isinstance(track, xr.DataArray)
            and "time" in track.dims
            and track.dims[0] != "time"
        ):
            track = track.transpose("time", ...)  # (cells, time) is accepted
        values = np.nan_to_num(np.asarray(track, dtype="float64"))
        if values.shape != (n, grid.size):
            raise ValueError(
                f"a track on cells must have shape {(n, grid.size)}, got {values.shape}"
            )
        has_cell = values.sum(axis=1) > 0  # a missing day (all zero or NaN) has no cell
        index = np.where(has_cell, values.argmax(axis=1), -1)
        clon, clat = grid.centres()
        lon = np.where(has_cell, clon[index], np.nan)
        lat = np.where(has_cell, clat[index], np.nan)
        return lon, lat, index
    if hasattr(track, "df") and not isinstance(track, pd.DataFrame):
        track = track.df  # movingpandas trajectory
    if isinstance(track, xr.Dataset):
        track = track.to_dataframe()
    if isinstance(track, pd.DataFrame):
        df = track
        if "geometry" in df and "longitude" not in df and "lon" not in df:
            df = pd.DataFrame(
                {"longitude": df.geometry.x, "latitude": df.geometry.y}, index=df.index
            )
        cx, cy = _lonlat_columns(df)
        df = df[~df.index.duplicated()]
        if df.index.tz is not None:
            df = df.tz_convert(None)
        df = df.reindex(times)
        lon = df[cx].to_numpy(dtype="float64")
        lat = df[cy].to_numpy(dtype="float64")
        return lon, lat, grid.locate(lon, lat)
    raise TypeError(
        "track must be a (time, cells) array, a (lon, lat) pair, a dataset, a data frame"
        f" or a trajectory, got {type(track).__name__}"
    )


def _label_groups(lon, lat, shown, decimals=2):
    """Group the shown days into runs of consecutive days at the same point.

    Positions must agree to ``decimals`` decimal places on all intervening days,
    including days without a label. Missing positions break a group.
    """
    positions = np.round(np.column_stack([lon, lat]), decimals=decimals)
    groups = []
    for t in shown:
        if not np.isfinite(positions[t]).all():
            continue
        if groups and np.all(positions[groups[-1][-1] : t + 1] == positions[t]):
            groups[-1].append(t)
        else:
            groups.append([t])
    return groups


def _day_label(times, group):
    """``"06/01"`` for one day, ``"06/01-06/09"`` for a group of several."""

    def md(t):
        return f"{times[t]:%m/%d}"

    return md(group[0]) if len(group) < 2 else f"{md(group[0])}-{md(group[-1])}"


def credible_region_table(ds, region, track, *, area=None):
    """One row per time step: the region, the track point and whether it lies in it.

    Parameters
    ----------
    ds : xarray.Dataset
        The grid (see the module documentation), with ``time``.
    region : xarray.Dataset
        The result of :py:func:`credible_region` on the same cells and times.
    track : see :py:func:`plot_credible_track`
    area : array-like or float, optional
        Not used to compute the region; only to fill ``area_km2`` when ``region`` lacks it.

    Returns
    -------
    pandas.DataFrame
        Indexed by ``time``, columns ``n_cells``, ``area_km2`` (if known), ``mass``,
        ``longitude``, ``latitude``, ``track_valid`` (bool: the track has a point that day;
        a missing day is NaN and not in the region) and ``track_in_region`` (bool).
        The longitudes are those of the track as given (-180..180 or 0..360; the cell
        centres of ``healpix_geo`` for a track on cells); ``track_in_region`` does not
        depend on the convention.
    """
    grid = _Grid(ds)
    mask = _region_mask(ds, region, grid)
    lon, lat, index = _track_positions(ds, grid, track)
    inside = np.zeros(len(lon), dtype=bool)
    ok = index >= 0
    inside[ok] = mask[np.arange(len(lon))[ok], index[ok]]
    table = pd.DataFrame({"n_cells": mask.sum(axis=1)}, index=_times(ds))
    if _has_var(region, "area_km2"):
        table["area_km2"] = region["area_km2"].values
    elif area is not None:
        table["area_km2"] = (mask * np.broadcast_to(area, (grid.size,))).sum(axis=1)
    if _has_var(region, "mass"):
        table["mass"] = region["mass"].values
    table["longitude"], table["latitude"] = lon, lat
    table["track_valid"] = np.isfinite(lon) & np.isfinite(lat)
    table["track_in_region"] = inside
    table.index.name = "time"
    return table


def _has_var(region, name):
    """Whether ``region`` is a dataset with the variable ``name`` (not a bare array)."""
    return hasattr(region, "data_vars") and name in region.data_vars


def _region_mask(ds, region, grid):
    mask = np.asarray(
        region["region"].values if hasattr(region, "data_vars") else region
    )
    if mask.shape != (len(_times(ds)), grid.size):
        raise ValueError(
            f"region has shape {mask.shape}, the dataset has"
            f" {(len(_times(ds)), grid.size)} (time, cells)"
        )
    return mask.astype(bool)


# ---------------------------------------------------------------------------
# colours
# ---------------------------------------------------------------------------


def _colours(n, first, colour_from, last, colour_to=None):
    """One colour per time step.

    Navy, pink, orange from ``colour_from`` (default ``first``) to ``last``; light blue to
    navy before ``colour_from``. ``colour_to`` (default ``last``) is the day of the
    last colour (orange).
    """
    from matplotlib.colors import LinearSegmentedColormap

    main = LinearSegmentedColormap.from_list("navy_pink_orange", [NAVY, PINK, ORANGE])
    pre = LinearSegmentedColormap.from_list("light_blue_navy", [LIGHT_BLUE, NAVY])
    start = first if colour_from is None else colour_from
    stop = last if colour_to is None else colour_to
    out = []
    for t in range(n):
        if t < start:
            out.append(pre(t / start if start > 0 else 1.0))
        else:
            out.append(main(max(t - start, 0) / max(stop - start, 1)))
    return out


# ---------------------------------------------------------------------------
# automatic layout
# ---------------------------------------------------------------------------

_NICE_STEPS = (1, 2, 3, 4, 5, 7, 10, 14, 15, 20, 30, 50, 100, 200, 365)


def _auto_every(n_days, target):
    """Smallest round step (days) that gives at most ``target`` labels in ``n_days``."""
    if n_days <= 1:
        return 1
    target = max(int(target), 2)
    need = int(np.ceil((n_days - 1) / (target - 1)))
    for step in _NICE_STEPS:
        if step >= need:
            return step
    return need


def _shown_days(first, last, every):
    """Days that carry a label: every ``every``-th day from ``first`` and ``last``."""
    return sorted(set(range(first, last + 1, every)) | {last})


def _auto_label_target(lon, lat, first, last, extent, width):
    """How many labels the track can carry: one per inch of drawn path, at most 20.

    ``extent`` is ``(x0, x1, y0, y1)`` in degrees, ``width`` the figure width in inches.
    """
    x0, x1, y0, y1 = extent
    k = np.cos(np.deg2rad((y0 + y1) / 2))
    dx = np.diff(lon[first : last + 1]) * k
    dy = np.diff(lat[first : last + 1])
    path = np.nansum(np.hypot(dx, dy))
    span = max((x1 - x0) * k, y1 - y0, 1e-9)
    inches = path / span * width
    return int(np.clip(inches / 1.2, 3, min(20.0, 1.3 * width)))


def _extent(xs, ys, margin):
    """``(x0, x1, y0, y1)`` of the points plus a margin (degrees).

    ``margin=None``: 6 % of the larger side, at least 0.02 degrees.
    """
    xs, ys = np.asarray(xs, dtype="float64"), np.asarray(ys, dtype="float64")
    xs, ys = xs[np.isfinite(xs)], ys[np.isfinite(ys)]
    if xs.size == 0 or ys.size == 0:
        raise ValueError("nothing to draw: no region cell and no track point")
    if margin is None:
        margin = max(0.06 * max(np.ptp(xs), np.ptp(ys)), 0.02)
    return xs.min() - margin, xs.max() + margin, ys.min() - margin, ys.max() + margin


def _date_colourbar(fig, ax, times, start, stop):
    """Colour bar over the dates of the navy-pink-orange colours (3 to 6 date ticks)."""
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import LinearSegmentedColormap, Normalize

    if stop <= start:
        return None
    main = LinearSegmentedColormap.from_list("navy_pink_orange", [NAVY, PINK, ORANGE])
    bar = fig.colorbar(
        ScalarMappable(Normalize(start, stop), main),
        ax=ax,
        fraction=0.025,
        pad=0.02,
        shrink=0.8,
    )
    nticks = int(min(6, max(2, stop - start + 1)))
    ticks = np.unique(np.round(np.linspace(start, stop, nticks)).astype(int))
    bar.set_ticks(ticks)
    bar.set_ticklabels([f"{times[t]:%Y-%m-%d}" for t in ticks])
    bar.ax.tick_params(labelsize=8)
    return bar


# ---------------------------------------------------------------------------
# drawing
# ---------------------------------------------------------------------------


def _time_index(times, value, side):
    if value is None:
        return 0 if side == "left" else len(times) - 1
    if isinstance(value, int | np.integer) and not isinstance(value, bool):
        return int(value)
    stamp = pd.Timestamp(value)
    if side == "left":
        return int(np.searchsorted(times, stamp, side="left"))
    return int(np.searchsorted(times, stamp, side="right")) - 1


def _draw_coast(ax, coastline, grid, ds):
    """Land and coastline: ``coastline`` if given, else the land leaves of the grid.

    ``coastline`` is a shapely geometry (polygons are filled grey with an outline, lines
    drawn), a GeoDataFrame or GeoSeries, or a list of ``(n, 2)`` arrays of ``(lon, lat)``
    drawn as lines. Without it the leaves of the grid that are land (``mask`` False) are
    filled grey; a grid without ``mask`` draws nothing.
    """
    from matplotlib.collections import LineCollection, PolyCollection

    # a coastline in -180..180 or 0..360 is also drawn one turn east and west, so that
    # it is there on a map whose longitudes run across the antimeridian or Greenwich
    turns = (0.0,) if grid.lon_centre == 0.0 else (-360.0, 0.0, 360.0)
    if coastline is None:
        if "mask" in ds.variables:
            land = np.where(~np.asarray(ds["mask"].values, dtype=bool))[0]
            if land.size:
                ax.add_collection(
                    PolyCollection(
                        list(grid.vertices(land)),
                        facecolors="0.85",
                        edgecolors="0.4",
                        linewidths=0.2,
                        zorder=1,
                    )
                )
        return
    if hasattr(coastline, "geometry") and not hasattr(coastline, "geom_type"):
        coastline = list(coastline.geometry)
    if hasattr(coastline, "geom_type"):
        coastline = [coastline]
    lines = []
    for item in coastline:
        if not hasattr(item, "geom_type"):
            line = np.asarray(item, dtype="float64")
            lines.extend(line + [turn, 0.0] for turn in turns)
            continue
        for part in getattr(item, "geoms", [item]):
            if part.geom_type == "Polygon":
                xs, ys = (np.asarray(v, dtype="float64") for v in part.exterior.xy)
                for turn in turns:
                    ax.fill(xs + turn, ys, facecolor="0.85", edgecolor="none", zorder=1)
                    lines.append(np.column_stack([xs + turn, ys]))
            elif part.geom_type in ("LineString", "LinearRing"):
                line = np.column_stack(part.xy)
                lines.extend(line + [turn, 0.0] for turn in turns)
    if lines:
        ax.add_collection(LineCollection(lines, colors="0.4", linewidths=0.5, zorder=1))


def _check_inputs(ds, region, track):
    grid = _Grid(ds)
    mask = _region_mask(ds, region, grid)
    lon, lat, index = _track_positions(ds, grid, track)
    return grid, mask, grid.wrap(lon), lat, index


def _point(grid, point):
    """A ``(lon, lat)`` point with its longitude in the range of the map."""
    if point is None:
        return None
    return float(grid.wrap(point[0])), point[1]


def _markers(ax, release, recapture, size_scale=1.0, edge="black", width=0.8, zorder=6):
    if release is not None:
        ax.plot(
            release[0],
            release[1],
            "^",
            ms=11 * size_scale,
            color=ORANGE,
            mec=edge,
            mew=width,
            zorder=zorder,
            label="release",
        )
    if recapture is not None:
        ax.plot(
            recapture[0],
            recapture[1],
            "*",
            ms=15 * size_scale,
            color=PINK,
            mec=edge,
            mew=width,
            zorder=zorder,
            label="recapture",
        )


def _layout(
    grid,
    mask,
    lon,
    lat,
    times,
    start,
    end,
    every,
    max_labels,
    margin,
    colour_from,
    colour_to,
    figsize_width,
):
    """Period shown, colours and labelled days, as drawn by :py:func:`plot_credible_track`.

    Returns ``(first, last, cfrom, cto, colour, shown, every)``: positions of the first
    and last day shown and of the colour bounds (``None`` when not given), one colour per
    time step, the labelled days and the step between them.
    """
    n = len(times)
    first = _time_index(times, start, "left")
    last = _time_index(times, end, "right")
    if not 0 <= first <= last < n:
        raise ValueError(
            f"the period shown is empty (positions {first} to {last} of {n})"
        )
    cfrom = None if colour_from is None else _time_index(times, colour_from, "left")
    cto = None if colour_to is None else _time_index(times, colour_to, "right")
    colour = _colours(n, first, cfrom, last, cto)
    ndays = last - first + 1
    if every is None:
        keep_all = np.where(mask[first : last + 1].any(axis=0))[0]
        verts = grid.vertices(keep_all).reshape(-1, 2) if keep_all.size else None
        vx = np.array([]) if verts is None else verts[:, 0]
        vy = np.array([]) if verts is None else verts[:, 1]
        ex = _extent(
            np.concatenate([vx, lon[first : last + 1]]),
            np.concatenate([vy, lat[first : last + 1]]),
            margin,
        )
        every = _auto_every(
            ndays, _auto_label_target(lon, lat, first, last, ex, figsize_width)
        )
        if max_labels is not None:
            every = max(every, _auto_every(ndays, max_labels))
        shown = _shown_days(first, last, every)
        if every > 1:  # a regular day next to the last one would collide with it
            shown = [
                t for t in shown if t == first or t == last or last - t >= every / 2
            ]
    else:
        every = max(int(every), 1)
        if max_labels is not None:
            every = max(every, _auto_every(ndays, max_labels))
        shown = _shown_days(first, last, every)

    return first, last, cfrom, cto, colour, shown, every


def _shapes_of(grid, mask, days):
    """The region of each day as one shapely geometry (the union of its cells).

    The edges of a cell and of its smaller neighbours (other levels of a mixed grid)
    do not meet exactly, and their union keeps thin slivers between them; they are
    closed by a buffer of 1 % of the shortest cell edge, out and back in.
    """
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    out = {}
    for t in days:
        idx = np.where(mask[t])[0]
        if idx.size:
            vertices = grid.vertices(idx)
            edge = np.hypot(*np.diff(vertices, axis=1).reshape(-1, 2).T)
            eps = 0.01 * float(edge[edge > 0].min()) if (edge > 0).any() else 0.0
            shape = unary_union([Polygon(p) for p in vertices])
            if eps:
                shape = shape.buffer(eps, join_style="mitre").buffer(
                    -eps, join_style="mitre"
                )
            out[t] = shape
    return out


def _steps_per_day(times):
    """Number of time steps in a day (1 for daily runs, 24 for hourly ones)."""
    if len(times) < 2:
        return 1
    step = pd.Series(times).diff().dropna().median()
    return max(int(round(pd.Timedelta("1D") / step)), 1)


def credible_track_layers(
    ds,
    region,
    track,
    *,
    every=None,
    max_labels=20,
    start=None,
    end=None,
    colour_from=None,
    colour_to=None,
    simplify=None,
    name=None,
):
    """The content of :py:func:`plot_credible_track` as data: the track, the date labels
    and the credible regions, in a GeoJSON ``FeatureCollection`` (a ``dict``).

    The same rules as the map: the period shown, the navy-pink-orange colour of each
    date, a label and a region every ``every`` days and on the last day, and consecutive
    labelled days at the same point grouped (``"06/01-06/09"``). The collection holds
    no grid, so it can be saved (``json.dump``) and drawn later or elsewhere, for
    example by :py:func:`pangeo_fish.credible_view.plot_credible_tracks`.

    Parameters
    ----------
    ds, region, track
        As for :py:func:`plot_credible_track`.
    every : int, optional
        One label and one region every ``every`` days. Unlike :py:func:`plot_credible_track`
        the step is in days also for sub-daily runs (hourly runs: the labelled steps are
        ``every * 24`` steps apart). Default: a round step giving at most ``max_labels``.
    max_labels : int, default: 20
    start, end, colour_from, colour_to
        As for :py:func:`plot_credible_track`.
    simplify : float, optional
        Tolerance (degrees) of ``shapely`` ``simplify`` on the region outlines, to make
        the collection smaller. Default: the outline of the cells, unchanged.
    name : str, optional
        Stored in the collection properties (e.g. the ocean model of the run).

    Returns
    -------
    dict
        A GeoJSON ``FeatureCollection``. Its ``properties``: ``name``, ``every`` (days),
        ``mass`` (if known), ``first`` and ``last`` (dates shown). Its features:

        - one ``Point`` per time step shown with a position, ``kind`` ``"step"``, and the
          properties ``time`` (ISO), ``colour``, ``label`` (the date label on the first
          step of a labelled group, else ``""``), ``area_km2`` (if known) and
          ``in_region`` (the point lies in the region of its step);
        - one ``Polygon`` or ``MultiPolygon`` per labelled step with a region, ``kind``
          ``"region"``, with ``time``, ``label`` and ``colour``.
    """
    import json

    import shapely
    from matplotlib.colors import to_hex

    grid, mask, lon, lat, index = _check_inputs(ds, region, track)
    times = _times(ds)
    per_day = _steps_per_day(times)
    first, last, *_ = _layout(
        grid, mask, lon, lat, times, start, end, 1, None, None, None, None, 15
    )
    ndays = (last - first) // per_day + 1
    if every is None:
        every = _auto_every(ndays, max_labels)
    every = max(int(every), 1)
    first, last, cfrom, cto, colour, shown, _ = _layout(
        grid,
        mask,
        lon,
        lat,
        times,
        start,
        end,
        every * per_day,
        None,
        None,
        colour_from,
        colour_to,
        15,
    )
    colour = [to_hex(c) for c in colour]
    labels = {}
    for group in _label_groups(lon, lat, shown):
        labels[group[0]] = _day_label(times, group)
    inside = np.zeros(len(lon), dtype=bool)
    ok = index >= 0
    inside[ok] = mask[np.arange(len(lon))[ok], index[ok]]
    area = region["area_km2"].values if _has_var(region, "area_km2") else None

    features = []
    for t in range(first, last + 1):
        if not (np.isfinite(lon[t]) and np.isfinite(lat[t])):
            continue
        props = {
            "kind": "step",
            "time": times[t].isoformat(),
            "colour": colour[t],
            "label": labels.get(t, ""),
            "in_region": bool(inside[t]),
        }
        if area is not None:
            props["area_km2"] = float(area[t])
        features.append(
            {
                "type": "Feature",
                "geometry": {
                    "type": "Point",
                    "coordinates": [float(lon[t]), float(lat[t])],
                },
                "properties": props,
            }
        )
    for t, shape in _shapes_of(grid, mask, shown).items():
        if simplify:
            shape = shape.simplify(simplify, preserve_topology=True)
        features.append(
            {
                "type": "Feature",
                "geometry": json.loads(shapely.to_geojson(shape)),
                "properties": {
                    "kind": "region",
                    "time": times[t].isoformat(),
                    "label": labels.get(t, f"{times[t]:%m/%d}"),
                    "colour": colour[t],
                },
            }
        )
    mass = region.attrs.get("requested_mass") if hasattr(region, "attrs") else None
    return {
        "type": "FeatureCollection",
        "properties": {
            "name": name,
            "every": every,
            "mass": None if mass is None else float(mass),
            "first": times[first].isoformat(),
            "last": times[last].isoformat(),
        },
        "features": features,
    }


def plot_credible_track(
    ds,
    region,
    track,
    *,
    every=None,
    start=None,
    end=None,
    colour_from=None,
    colour_to=None,
    release=None,
    recapture=None,
    coastline=None,
    title=None,
    figsize_width=15,
    dpi=130,
    max_labels=None,
    margin=None,
    colourbar=True,
):
    """One map: the decoded track, one dot per day, and the date and region every ``every`` days.

    The track is a line with one dot per day. Every ``every`` days (and on the last day
    shown) the date is written next to the dot and the credible region is drawn as a
    filled outline, under the line. Consecutive days at the same point (a fish that stays
    on one cell) share one label, ``"06/01-06/09"``. Each label is put at the first of
    eight offsets where it overlaps no earlier label. The opacity of the regions is
    ``max(0.08, min(0.22, 4 / number_of_regions))``.

    Colours (always on the date): navy, pink, orange over the period shown (or from
    ``colour_from`` to ``colour_to``, default the last day shown); light blue to navy for
    the days before ``colour_from``. A zoom and an overview give one date the same colour
    when the overview's ``colour_from``/``colour_to`` are the zoom's first and last day. Release is an orange triangle,
    recapture a pink star.

    Parameters
    ----------
    ds : xarray.Dataset
        The grid with ``time`` (see the module documentation); also read: ``mask``
        (land leaves, drawn as land when ``coastline`` is not given).
    region : xarray.Dataset or numpy.ndarray
        The result of :py:func:`credible_region` (or its boolean ``region``), on the cells
        and times of ``ds``.
    track : array, tuple, dataset or data frame
        The decoded track: a ``(time, cells)`` array with one cell per time step (e.g. the
        ``viterbi_track`` of a run), a ``(lon, lat)`` pair of arrays, or a dataset, data
        frame or ``movingpandas`` trajectory with ``longitude`` and ``latitude`` on ``time``
        (the tracks of :py:func:`pangeo_fish.runstore.read_tracks`).
        Dated tracks are aligned to the grid by exact time, with missing positions
        left empty.
    every : int, optional
        One label and one region every ``every`` days of the period shown (and on the
        last day). Default: chosen from the number of days, the figure width and the
        length of the track on the map, a round step (1, 2, 5, 7, 10, 14, 15, 20, 30
        ... days) that gives at most about one label per inch of track and 20 in all.
    max_labels : int, optional
        Upper bound of the number of labelled days: ``every`` is raised to respect it.
    margin : float, optional
        Margin around the regions and the track, in degrees. Default: 6 % of the
        larger side of the map (at least 0.02 degrees).
    colourbar : bool, default: True
        Draw a colour bar with the dates of the navy-pink-orange colours; it has 2 to 6
        ticks, fewer when the period is short.
    start, end : timestamp-like or int, optional
        The period shown (inclusive): dates, or positions in ``time``. Without ``start`` the
        map covers the regions of all days shown; with it, the regions and points shown.
    colour_from : timestamp-like or int, optional
        First day of the navy-pink-orange colours (see above).
    colour_to : timestamp-like or int, optional
        Last day of the navy-pink-orange colours (default: the last day shown). Pass the
        end of the zoom to an overview that must match it.
    release, recapture : (lon, lat), optional
        The release and recapture positions, drawn as markers.
    coastline : geometry, GeoDataFrame or list of (lon, lat) arrays, optional
        Land and coast, see below. Default: the land leaves of the grid (``mask``).
    title : str, optional
    figsize_width : float, default: 15
        Width in inches; the height follows the extent.

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path
    from matplotlib.patheffects import withStroke
    from shapely.geometry.polygon import orient

    grid, mask, lon, lat, _ = _check_inputs(ds, region, track)
    times = _times(ds)
    first, last, cfrom, cto, colour, shown, every = _layout(
        grid,
        mask,
        lon,
        lat,
        times,
        start,
        end,
        every,
        max_labels,
        margin,
        colour_from,
        colour_to,
        figsize_width,
    )
    shapes = _shapes_of(grid, mask, shown)
    if start is None:
        keep = np.where(mask[first : last + 1].any(axis=0))[0]
        pts = grid.vertices(keep).reshape(-1, 2) if keep.size else np.empty((0, 2))
        bounds = [pts[:, 0], pts[:, 1]] if keep.size else [np.array([]), np.array([])]
        xs = np.concatenate([bounds[0], lon[first : last + 1]])
        ys = np.concatenate([bounds[1], lat[first : last + 1]])
    else:
        xs = np.concatenate(
            [[s.bounds[0], s.bounds[2]] for s in shapes.values()]
            + [lon[first : last + 1]]
        )
        ys = np.concatenate(
            [[s.bounds[1], s.bounds[3]] for s in shapes.values()]
            + [lat[first : last + 1]]
        )
    ex0, ex1, ey0, ey1 = _extent(xs, ys, margin)
    aspect = 1 / np.cos(np.deg2rad((ey0 + ey1) / 2))

    fig, ax = plt.subplots(
        figsize=(
            figsize_width,
            figsize_width * (ey1 - ey0) * aspect / (ex1 - ex0) + 1.2,
        ),
        dpi=dpi,
    )
    _draw_coast(ax, coastline, grid, ds)
    alpha = max(0.08, min(0.22, 4 / len(shapes))) if shapes else 0.22
    for t, shape in shapes.items():  # regions first, under the line
        for part in getattr(shape, "geoms", [shape]):
            part = orient(part)
            rings = [part.exterior, *part.interiors]
            path = Path.make_compound_path(
                *(Path(np.asarray(ring.coords), closed=True) for ring in rings)
            )
            ax.add_patch(
                PathPatch(
                    path,
                    facecolor=colour[t],
                    alpha=alpha,
                    edgecolor=colour[t],
                    linewidth=1.2 if alpha > 0.15 else 0.7,
                    zorder=2,
                )
            )
    pts = np.column_stack([lon, lat])
    if last > first:
        ax.add_collection(
            LineCollection(
                np.stack([pts[first:last], pts[first + 1 : last + 1]], axis=1),
                colors=colour[first:last],
                linewidths=1.8,
                zorder=4,
            )
        )
    ax.scatter(
        pts[first : last + 1, 0],
        pts[first : last + 1, 1],
        c=colour[first : last + 1],
        s=14 if start is None else 30,
        edgecolors="white",
        linewidths=0.4,
        zorder=5,
    )
    _markers(ax, _point(grid, release), _point(grid, recapture))
    if colourbar:
        _date_colourbar(
            fig,
            ax,
            times,
            first if cfrom is None else cfrom,
            last if cto is None else cto,
        )

    ax.set_xlim(
        ex0, ex1
    )  # the extent must be final before the label boxes are measured
    ax.set_ylim(ey0, ey1)
    ax.set_aspect(aspect)
    ax.set_xlabel("longitude (°E)")
    ax.set_ylabel("latitude (°N)")
    fig.tight_layout()
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = []
    spots = [  # offsets in points: the first one that overlaps no other label
        (7, 7, "left"),
        (7, -16, "left"),
        (-7, 7, "right"),
        (-7, -16, "right"),
        (7, 22, "left"),
        (7, -31, "left"),
        (-7, 22, "right"),
        (-7, -31, "right"),
    ]
    for group in _label_groups(lon, lat, shown):
        t = group[0]
        for u in group:
            ax.scatter(
                *pts[u],
                s=60,
                facecolors="none",
                edgecolors=colour[u],
                linewidths=1.8,
                zorder=6,
            )
        text = _day_label(times, group)
        for dx, dy, ha in spots:
            ann = ax.annotate(
                text,
                pts[t],
                xytext=(dx, dy),
                textcoords="offset points",
                ha=ha,
                fontsize=10,
                fontweight="bold",
                color=colour[group[len(group) // 2]],
                zorder=7,
                path_effects=[withStroke(linewidth=3, foreground="white")],
            )
            box = ann.get_window_extent(renderer).expanded(1.05, 1.15)
            if not any(box.overlaps(b) for b in boxes):
                break
            if (dx, dy, ha) != spots[-1]:
                ann.remove()
        boxes.append(box)
    ax.set_xlim(ex0, ex1)
    ax.set_ylim(ey0, ey1)
    ax.set_aspect(aspect)
    if release is not None or recapture is not None:
        ax.legend(loc="lower left", fontsize=9, framealpha=0.9)
    mass = region.attrs.get("requested_mass") if hasattr(region, "attrs") else None
    pct = f"{mass:.0%} " if mass else ""
    ax.set_title(
        title
        or f"Track (line; one dot per day), date and {pct}region every {every} days",
        fontsize=10,
    )
    fig.tight_layout()
    return fig


def plot_credible_sheet(
    ds,
    region,
    track,
    *,
    ncol=None,
    start=None,
    end=None,
    release=None,
    recapture=None,
    coastline=None,
    title=None,
    dpi=110,
    margin=None,
):
    """A contact sheet: one small map per day with the credible region and the track point.

    Each panel shows the region of the day in light blue, the point of the track in navy,
    release (orange triangle) and recapture (pink star), and the date and area (km2, if the
    region has ``area_km2``) as title. All panels share one extent, that of the regions
    of all days drawn.

    Parameters
    ----------
    ds, region, track, release, recapture, coastline, title
        As in :py:func:`plot_credible_track`.
    ncol : int, optional
        Panels per row. Default: from the number of days and the shape of the extent
        (about 16:9 sheet, 3 to 8 columns; a tall extent gets more, narrower rows).
    margin : float, optional
        Margin around the union of the regions and the track, in degrees (default: 6 %
        of the larger side, at least 0.02 degrees).
    start, end : timestamp-like or int, optional
        The days drawn.

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection

    grid, mask, lon, lat, _ = _check_inputs(ds, region, track)
    times = _times(ds)
    first = _time_index(times, start, "left")
    last = _time_index(times, end, "right")
    days = list(range(first, last + 1))
    if not days:
        raise ValueError("the period drawn is empty")
    keep = np.where(mask[days].any(axis=0))[0]
    if keep.size == 0:
        raise ValueError("the regions are empty")
    polys = dict(zip(keep, grid.vertices(keep)))
    allv = np.concatenate([polys[i] for i in keep])
    points = np.column_stack([lon[days], lat[days]])
    extent = np.concatenate([allv, points[np.isfinite(points).all(axis=1)]])
    x0, x1, y0, y1 = _extent(extent[:, 0], extent[:, 1], margin)
    aspect = 1 / np.cos(np.deg2rad((y0 + y1) / 2))
    # panel height / width follows the extent, kept between 0.4 and 1.4
    shape = float(np.clip((y1 - y0) * aspect / (x1 - x0), 0.4, 1.4))
    if ncol is None:
        ncol = int(np.clip(round(np.sqrt(len(days) * 16 / 9 / shape)), 3, 8))
        ncol = min(ncol, max(len(days), 1))
    nrow = int(np.ceil(len(days) / ncol))
    fig, axes = plt.subplots(
        nrow,
        ncol,
        figsize=(ncol * 2.9, nrow * (2.9 * shape + 0.3)),
        dpi=dpi,
        squeeze=False,
    )
    areas = region["area_km2"].values if _has_var(region, "area_km2") else None
    for k, ax in enumerate(axes.flat):
        if k >= len(days):
            ax.axis("off")
            continue
        t = days[k]
        _draw_coast(ax, coastline, grid, ds)
        idx = np.where(mask[t])[0]
        ax.add_collection(
            PolyCollection(
                [polys[i] for i in idx],
                facecolors=_PANEL_BLUE,
                edgecolors="none",
                alpha=0.85,
            )
        )
        ax.plot(lon[t], lat[t], "o", ms=3.5, color=NAVY, mec="white", mew=0.4, zorder=5)
        _markers(
            ax,
            _point(grid, release),
            _point(grid, recapture),
            size_scale=0.4,
            edge="white",
            width=0.3,
            zorder=4,
        )
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_aspect(aspect)
        ax.set_xticks([])
        ax.set_yticks([])
        label = f"{times[t]:%m/%d}"
        if areas is not None:
            label += f"  {areas[t]:,.0f} km²"
        ax.set_title(label, fontsize=8, pad=2)
    mass = region.attrs.get("requested_mass") if hasattr(region, "attrs") else None
    pct = f"{mass:.0%} " if mass else ""
    fig.suptitle(
        title
        or f"{pct}region of the daily position (blue), track point (navy), release ▲, recapture ★",
        fontsize=10,
        y=0.995,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.985), h_pad=0.6, w_pad=0.3)
    return fig
