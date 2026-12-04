"""Build the leaf set of a mixed-level HEALPix grid for a study region.

:py:func:`build_leaf_set` turns a region, a depth source and (optionally) water
polygons into the dataset that :py:func:`pangeo_fish.mixed.read_leaf_set` and the
mixed-grid helpers read: the leaves (``zuniq``), the water mask, the share of each
leaf that is water, the pairs of leaves that a river narrower than a leaf joins, and
the depth statistics of every leaf.

This module holds no grid algorithm. The refinement (optimal tree, rules, forced
cells, 2:1 balance), the aggregation of depth onto leaves, the water fractions, the
water contacts and the water component are ``healpix_analyse`` functions; the cells
of a bounding box and the centres come from ``healpix_geo``. What is here is the
choice of the cost, the order of the calls and the layout of the result. The
ellipsoid is passed explicitly to every call and is always ``"WGS84"``.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping

import numpy as np
import xarray as xr

__all__ = ["build_leaf_set", "LEAF_GRID_ATTR"]

#: Attribute of the dataset that records, as JSON, how the grid was made.
LEAF_GRID_ATTR = "leaf_grid"

_ELLIPSOID = "WGS84"
_LON = ("longitude", "lon", "x")
_LAT = ("latitude", "lat", "y")


def _version(name):
    from importlib import metadata

    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _shapely():
    try:
        import shapely  # noqa: F401
    except ImportError as error:
        raise ImportError(
            "water polygons (polygons=) need shapely: pip install shapely"
        ) from error


def _zuniq(levels, ids):
    import healpix_geo.nested

    return healpix_geo.nested.to_zuniq(
        np.asarray(ids, dtype="uint64"), np.asarray(levels, dtype="uint8")
    )


def _region_cells(region, region_cells, min_level, ellipsoid):
    if (region is None) == (region_cells is None):
        raise ValueError("give exactly one of region= (lon/lat box) and region_cells=")
    if region_cells is not None:
        cells = np.asarray(region_cells)
        if cells.ndim != 1 or cells.dtype.kind not in "iu" or cells.size == 0:
            raise ValueError("region_cells must be a nonempty 1-d integer array")
        return np.unique(cells.astype("uint64"))
    import healpix_geo.nested

    try:
        lon_min, lat_min, lon_max, lat_max = (float(v) for v in region)
    except (TypeError, ValueError):
        raise ValueError(
            "region must be (lon_min, lat_min, lon_max, lat_max) in degrees"
        ) from None
    if not (lon_min < lon_max and lat_min < lat_max):
        raise ValueError(f"region is empty or inverted: {tuple(region)}")
    if not (
        -180.0 <= lon_min and lon_max <= 180.0 and -90.0 <= lat_min and lat_max <= 90.0
    ):
        raise ValueError(
            "region must lie within longitude [-180, 180], latitude [-90, 90]"
        )
    ids, _, _ = healpix_geo.nested.zone_coverage(
        (lon_min, lat_min, lon_max, lat_max), min_level, ellipsoid=ellipsoid
    )
    return np.unique(np.asarray(ids, dtype="uint64"))


def _find(da, names, what):
    for name in names:
        if name in da.coords:
            return name
    raise ValueError(f"the depth raster has no {what} coordinate (tried {names})")


class _Depth:
    """The depth source seen through the two ``healpix_analyse`` aggregators."""

    def __init__(self, depth, depth_level, land_depth, ellipsoid):
        import healpix_analyse as ha

        self.ha = ha
        self.ellipsoid = ellipsoid
        values = np.asarray(depth.values, dtype="float64")
        self.valid = np.isfinite(values) & (values > land_depth)
        # for the cost the land is a depth of 0 (the coast is a step), NaN included
        self.filled = np.where(self.valid, values, 0.0)
        self.values = np.where(self.valid, values, np.nan)
        if depth.ndim == 1:
            self.kind = "healpix"
            name = "cell_ids" if "cell_ids" in depth.coords else depth.dims[0]
            level = depth_level
            if level is None and name in depth.coords:
                level = depth.coords[name].attrs.get("level")
            if level is None:
                raise ValueError(
                    "a HEALPix depth needs depth_level= (or a 'level' attribute on cell_ids)"
                )
            self.level = int(level)
            self.ids = np.asarray(depth[name].values).astype("int64")
        elif depth.ndim == 2:
            self.kind = "raster"
            lon_name = _find(depth, _LON, "longitude")
            lat_name = _find(depth, _LAT, "latitude")
            if depth.coords[lon_name].ndim == 1:
                lat_dim, lon_dim = (
                    depth.coords[lat_name].dims[0],
                    depth.coords[lon_name].dims[0],
                )
                values = depth.transpose(lat_dim, lon_dim)
                self.valid = np.isfinite(values.values) & (values.values > land_depth)
                self.filled = np.where(self.valid, values.values, 0.0)
                self.values = np.where(self.valid, values.values, np.nan)
            self.lon = np.asarray(depth.coords[lon_name].values, dtype="float64")
            self.lat = np.asarray(depth.coords[lat_name].values, dtype="float64")
        else:
            raise ValueError(
                "depth must be 1-d (HEALPix cells) or 2-d (lat/lon raster)"
            )

    def _call(self, values, levels, ids, **kwargs):
        if self.kind == "healpix":
            return self.ha.aggregate_to_leaves(
                values, self.level, self.ids, levels, ids, **kwargs
            )
        return self.ha.raster_to_leaves(
            values,
            self.lon,
            self.lat,
            levels,
            ids,
            ellipsoid=self.ellipsoid,
            **kwargs,
        )

    def cost(self, levels, ids):
        """Extensive depth SSE of keeping a cell whole: variance times sub-cells."""
        out = self._call(self.filled, levels, ids, stats=("count", "std"))
        return np.nan_to_num(out["std"]) ** 2 * out["count"]

    def stats(self, levels, ids, thresholds):
        kwargs = {
            "stats": ("count", "mean", "std", "min", "max"),
            "thresholds": thresholds or None,
            "valid": self.valid,
        }
        if self.kind == "raster":
            kwargs["fallback"] = "nearest"
        return self._call(self.values, levels, ids, **kwargs)

    def wet(self, levels, ids):
        kwargs = {"stats": ("count",), "valid": self.valid}
        if self.kind == "raster":
            kwargs["fallback"] = "nearest"
        return self._call(self.values, levels, ids, **kwargs)["valid_fraction"]


def build_leaf_set(
    *,
    region=None,
    region_cells=None,
    min_level: int,
    max_level: int,
    ellipsoid: str = "WGS84",
    depth=None,
    depth_level: int | None = None,
    land_depth: float = 0.0,
    depth_thresholds: Mapping[str, float] | None = None,
    penalty: float | None = None,
    split: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
    force: tuple | None = None,
    coast_level: int | None = None,
    polygons=None,
    water_refine: int = 4,
    keep_component_at: tuple[float, float] | None = None,
    drop_land: bool = False,
) -> xr.Dataset:
    """Build a balanced mixed-level leaf set, with its water and depth description.

    Planned: ``depth`` will also be readable from the global HEALPix GEBCO icechunk
    (``pangeo_fish.leaf_inputs.open_gebco_depth``), so that one GEBCO gives both the
    grid and the depth; for now open it with that function and pass the result.

    Planned: ``depth`` will also be read from the same tiled HEALPix GEBCO
    (``pangeo_fish.leaf_inputs.open_gebco_depth``), so that one GEBCO gives both the
    grid and the depth; for now open it with that function and pass the result.

    Steps (each one a ``healpix_analyse`` call, see the module docstring): the cells
    of ``region`` at ``min_level`` (``healpix_geo`` ``zone_coverage``); the optimal
    quad-tree on the extensive depth cost (``optimal_leaves``) when ``depth`` is
    given; the caller's ``split`` rule and the coast rule (``refine_leaves``); 2:1
    balance (``balance_leaves``); the water share and contacts of the final leaves;
    the water component of ``keep_component_at``; the depth statistics.

    Parameters
    ----------
    region : (lon_min, lat_min, lon_max, lat_max), optional
        Box in degrees. The leaves are the cells of ``min_level`` that cover the box
        (so they extend a little beyond it). Give ``region`` or ``region_cells``.
    region_cells : array of int, optional
        NESTED ids of the starting cells, all of level ``min_level``.
    min_level, max_level : int
        Coarsest and finest level of the leaves.
    ellipsoid : "WGS84"
        Passed to every library call. Only ``"WGS84"`` is accepted.
    depth : xarray.DataArray, optional
        Depth below the surface in metres, positive down. Either 1-d with a
        ``cell_ids`` coordinate (a HEALPix field of one level, ``depth_level``, or
        the ``level`` attribute of ``cell_ids``), or 2-d with 1-d ``longitude`` /
        ``latitude`` (or ``lon``/``lat``, ``x``/``y``) coordinates (a raster, binned
        by pixel centre). NaN and ``depth <= land_depth`` are land. Without
        ``polygons`` the water of a leaf is the share of valid depth cells.
    land_depth : float
        Depths at or below this are land (default 0).
    depth_thresholds : mapping name -> value, optional
        Adds the variable ``depth_<name>``: the share of the leaf's water cells deeper
        than the value (``{"deeper_20": 20.0}`` gives ``depth_deeper_20``).
    penalty : float, finite and >= 0
        With ``depth`` (``0`` is a valid value: no price for a leaf, the finest
        tree that the cost allows): the price of one leaf, in the unit of the cost, the sum of
        squared depth errors in m² times source cells (a leaf where the depth varies
        by about ``s`` m over ``n`` source cells costs ``s**2 * n``). A larger
        penalty gives fewer, coarser leaves.
    split : callable, optional
        ``split(levels, cell_ids) -> bool array`` (all cells of one level per call):
        leaves for which it answers True are split down to ``max_level``.
    force : (cells, cell_level, level), optional
        Leaves that overlap ``cells`` (NESTED ids at ``cell_level``) are at least
        ``level`` fine, for example the cells along a river.
    coast_level : int, optional
        Leaves that are partly water (``0 < wet_fraction < 1``) are split down to
        this level (at most ``max_level``).
    polygons : shapely geometry or iterable (a generator is read once), optional
        Water polygons in lon/lat degrees (``shapely`` is imported only here). Give
        the water share (``water_fraction_from_polygons``) and the contacts
        (``water_contacts_from_polygons``): a river narrower than a leaf joins the
        leaves it crosses, and only those. Needs ``shapely``.
    water_refine : int
        Sub-cell depth of the polygon water share (``4**water_refine`` tests per leaf).
    keep_component_at : (lon, lat), optional
        Keep only the connected water that holds this point (``water_component``);
        other water leaves become land. Raises if the point is not in water.
    drop_land : bool
        ``False`` (default): land leaves stay in the set with ``mask`` False
        (``wet_fraction`` 1 there, as ``read_leaf_set`` asks for a value in (0, 1]
        on every leaf). ``True``: land leaves are removed from the set.

    Returns
    -------
    xarray.Dataset
        On the dimension ``cells``, ``zuniq`` ascending (``ellipsoid="WGS84"``) and
        the coordinates ``longitude`` / ``latitude`` of the leaf centres. The grid
        descriptors are coordinates too, so that merging the grid into an emission
        never makes them likelihood terms: ``level`` (int8), ``leaf_area`` (m², float)
        and, with ``depth``, ``depth_mean``, ``depth_std``, ``depth_min``,
        ``depth_max`` (m, over the water cells of the leaf, NaN without any),
        ``depth_count`` (int) and ``depth_<name>``. Data variables: ``mask`` (bool,
        True is water), ``wet_fraction`` (float, in ``(0, 1]``) and, with polygons,
        ``water_contact_from`` and ``water_contact_to`` (zuniq ids on
        ``water_contacts``). The attribute ``leaf_grid`` holds the parameters as JSON.

    Notes
    -----
    Of these only ``mask``, ``wet_fraction`` and the contacts are read by
    ``read_leaf_set``; ``mask``, ``wet_fraction`` and the contacts are excluded from
    the emission product by :py:func:`pangeo_fish.pdf.combine_emission_pdf`.

    With polygons the contact variables are always written, possibly with length 0:
    zero contacts is information (every water body is separate, nothing joins two
    leaves), not a missing one. Without polygons the variables are absent and the
    library uses the geometric adjacency of the leaves.

    The water mask and the depth are separate. A water leaf can have no valid depth
    (``depth_count == 0``, ``depth_mean`` NaN): a river leaf narrower than a depth
    pixel is water by the polygons and has no depth cell. Nothing here needs a depth
    on a water leaf; a later step fills it.
    """
    import healpix_analyse as ha
    import healpix_geo.zuniq

    if ellipsoid != _ELLIPSOID:
        raise ValueError(
            f"ellipsoid must be {_ELLIPSOID!r} (a sphere grid needs an explicit decision)"
        )
    min_level, max_level = int(min_level), int(max_level)
    if not 0 <= min_level <= max_level <= 29:
        raise ValueError("need 0 <= min_level <= max_level <= 29")
    if depth is None and polygons is None:
        raise ValueError(
            "give depth= and/or polygons=: the water must come from somewhere"
        )
    if depth is not None and penalty is None:
        raise ValueError("penalty= is required with depth= (the price of one leaf)")
    if polygons is not None:
        _shapely()
        if not hasattr(polygons, "geom_type"):
            polygons = list(polygons)  # a generator is read once per step below
    if penalty is not None:
        penalty = float(penalty)
        if not np.isfinite(penalty) or penalty < 0:
            raise ValueError(f"penalty must be finite and >= 0, got {penalty}")
    if coast_level is not None and not min_level <= int(coast_level) <= max_level:
        raise ValueError("coast_level must lie between min_level and max_level")

    start = _region_cells(region, region_cells, min_level, ellipsoid)
    source = (
        None if depth is None else _Depth(depth, depth_level, land_depth, ellipsoid)
    )

    # 1. leaves: optimal tree, rules, balance
    if source is not None:

        def cost(levels, ids):
            return source.cost(levels, ids)

    else:

        def cost(levels, ids):
            return np.zeros(len(ids))

    levels, ids = ha.optimal_leaves(
        cost,
        region=start,
        min_level=min_level,
        max_level=max_level,
        penalty=1.0 if penalty is None else penalty,
        force=force,
        balance=False,
    )

    def wet_of(lv, ci):
        if polygons is not None:
            return ha.water_fraction_from_polygons(
                lv, ci, polygons=polygons, refine=water_refine, ellipsoid=ellipsoid
            )
        return source.wet(lv, ci)

    if split is not None:
        levels, ids = ha.refine_leaves(
            levels, ids, split=split, max_level=max_level, balance=False
        )
    if coast_level is not None:

        def coast(lv, ci):
            wet = wet_of(lv, ci)
            return (wet > 0.0) & (wet < 1.0)

        levels, ids = ha.refine_leaves(
            levels, ids, split=coast, max_level=int(coast_level), balance=False
        )
    levels, ids = ha.balance_leaves(levels, ids)
    ha.validate_leaves(levels, ids)
    zuniq = _zuniq(levels, ids)
    order = np.argsort(zuniq)
    levels, ids, zuniq = levels[order], ids[order], zuniq[order]

    # 2. water
    wet = np.asarray(wet_of(levels, ids), dtype="float64")
    water = wet > 0.0
    contacts = None
    if polygons is not None:
        contacts = ha.water_contacts_from_polygons(
            levels, ids, polygons=polygons, ellipsoid=ellipsoid
        )
    if keep_component_at is not None:
        if contacts is not None:
            links = contacts
        else:
            first, second, edge = ha.leaf_adjacency(levels, ids)
            both = edge & water[first] & water[second]
            links = (first[both], second[both])
        lon0, lat0 = (float(v) for v in keep_component_at)
        keep = ha.water_component(
            levels,
            ids,
            wet_fraction=wet,
            water_contacts=links,
            containing=(lon0, lat0),
            ellipsoid=ellipsoid,
        )
        water = water & keep
    if contacts is not None:
        first, second = contacts
        both = water[first] & water[second]
        contacts = (first[both], second[both])

    # 3. depth statistics, area, centres
    columns = {}
    if source is not None:
        thresholds = dict(depth_thresholds or {})
        stat = source.stats(levels, ids, thresholds)
        for name in ("mean", "std", "min", "max"):
            columns[f"depth_{name}"] = np.asarray(stat[name], dtype="float64")
        columns["depth_count"] = np.asarray(stat["count"], dtype="int64")
        for name in thresholds:
            columns[f"depth_{name}"] = np.asarray(stat[name], dtype="float64")
    area = ha.leaf_area(levels, ellipsoid=ellipsoid)
    lon, lat = healpix_geo.zuniq.healpix_to_lonlat(zuniq, ellipsoid)

    wet_out = np.where(water, wet, 1.0)  # (0, 1] on every leaf, land included
    if drop_land:
        keep_leaf = water
    else:
        keep_leaf = np.ones(len(zuniq), dtype=bool)

    def kept(a):
        return a[keep_leaf]

    ds = xr.Dataset(
        coords={
            "zuniq": ("cells", kept(zuniq), {"ellipsoid": _ELLIPSOID}),
            "longitude": (
                "cells",
                kept(np.asarray(lon, dtype="float64")),
                {"standard_name": "longitude", "units": "degrees_east"},
            ),
            "latitude": (
                "cells",
                kept(np.asarray(lat, dtype="float64")),
                {"standard_name": "latitude", "units": "degrees_north"},
            ),
        }
    )
    # grid descriptors are coordinates: they describe the cells, so the emission
    # (combine_emission_pdf multiplies data variables only) never takes them as terms
    ds = ds.assign_coords(
        level=("cells", kept(levels).astype("int8"), {"long_name": "HEALPix level"})
    )
    ds["mask"] = ("cells", kept(water), {"long_name": "water leaf (True) or land"})
    ds["wet_fraction"] = (
        "cells",
        kept(wet_out),
        {"long_name": "share of the leaf area that is water; 1 on land leaves"},
    )
    ds = ds.assign_coords(
        leaf_area=(
            "cells",
            kept(area),
            {"long_name": "leaf area on the WGS84 ellipsoid", "units": "m2"},
        )
    )
    for name, values in columns.items():
        attrs = (
            {"units": "m"}
            if name.split("_")[1] in ("mean", "std", "min", "max")
            else {}
        )
        ds = ds.assign_coords({name: ("cells", kept(values), attrs)})
    if contacts is not None:  # possibly empty: explicitly no contact between any leaves
        ds["water_contact_from"] = ("water_contacts", zuniq[contacts[0]])
        ds["water_contact_to"] = ("water_contacts", zuniq[contacts[1]])

    params = {
        "function": "pangeo_fish.leaf_grid.build_leaf_set",
        "ellipsoid": ellipsoid,
        "min_level": min_level,
        "max_level": max_level,
        "region": None if region is None else [float(v) for v in region],
        "n_region_cells": int(start.size),
        "depth": (
            None
            if source is None
            else {
                "kind": source.kind,
                "level": getattr(source, "level", None),
                "land_depth": float(land_depth),
                "thresholds": {
                    k: float(v) for k, v in (depth_thresholds or {}).items()
                },
            }
        ),
        "penalty": None if penalty is None else float(penalty),
        "split_rule": split is not None,
        "force": (
            None
            if force is None
            else {
                "n_cells": int(np.size(force[0])),
                "cell_level": int(force[1]),
                "level": int(force[2]),
            }
        ),
        "coast_level": None if coast_level is None else int(coast_level),
        "water": "polygons" if polygons is not None else "depth",
        "water_refine": int(water_refine) if polygons is not None else None,
        "keep_component_at": (
            None if keep_component_at is None else [float(v) for v in keep_component_at]
        ),
        "drop_land": bool(drop_land),
        "n_leaves": int(keep_leaf.sum()),
        "n_water_leaves": int(water.sum()),
        "n_water_contacts": 0 if contacts is None else int(contacts[0].size),
        "healpix_analyse": _version("healpix-analyse"),
    }
    ds.attrs[LEAF_GRID_ATTR] = json.dumps(params)
    return ds
