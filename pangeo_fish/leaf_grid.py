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
import os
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


def _read_geometry(study_area):
    """A shapely (Multi)Polygon from a geometry, a GeoJSON mapping or a GeoJSON file."""
    _shapely()
    import shapely
    from shapely.geometry import shape

    if hasattr(study_area, "geom_type"):
        geometry = study_area
    elif isinstance(study_area, (list, tuple)):
        # several polygons (shapely, GeoJSON mappings or paths): their union
        geometry = shapely.union_all([_read_geometry(part) for part in study_area])
    else:
        if isinstance(study_area, (str, os.PathLike)):
            with open(study_area) as stream:
                study_area = json.load(stream)
        if not isinstance(study_area, Mapping):
            raise ValueError(
                "study_area must be a shapely polygon, a GeoJSON mapping or a GeoJSON path"
            )
        kind = study_area.get("type")
        if kind == "FeatureCollection":
            parts = [shape(f["geometry"]) for f in study_area["features"]]
        elif kind == "Feature":
            parts = [shape(study_area["geometry"])]
        else:
            parts = [shape(study_area)]
        geometry = shapely.union_all(parts)
    if geometry.geom_type not in ("Polygon", "MultiPolygon") or geometry.is_empty:
        raise ValueError(
            f"study_area must be a non-empty Polygon or MultiPolygon, got {geometry.geom_type}"
        )
    if not shapely.is_valid(geometry):
        raise ValueError(
            "study_area is not a valid polygon (self-intersection?): "
            + shapely.is_valid_reason(geometry)
        )
    return geometry


def _merge(lo, hi):
    """Sorted, disjoint half-open intervals that hold the union of ``[lo, hi)``."""
    if lo.size == 0:
        return lo, hi
    order = np.argsort(lo, kind="stable")
    lo, hi = lo[order], hi[order]
    reach = np.maximum.accumulate(hi)
    new = np.concatenate([[True], lo[1:] > reach[:-1]])
    first = np.flatnonzero(new)
    last = np.concatenate([first[1:], [lo.size]]) - 1
    return lo[first], reach[last]


def _inside(lo, hi, points):
    """Which ``points`` lie in the sorted disjoint intervals ``[lo, hi)``."""
    at = np.searchsorted(lo, points, side="right") - 1
    return (at >= 0) & (points < hi[np.maximum(at, 0)])


def _subtract(lo, hi, cut_lo, cut_hi):
    """The intervals ``[lo, hi)`` without the intervals ``[cut_lo, cut_hi)``."""
    if cut_lo.size == 0 or lo.size == 0:
        return lo, hi
    edges = np.unique(np.concatenate([lo, hi, cut_lo, cut_hi]))
    start, stop = edges[:-1], edges[1:]
    keep = _inside(lo, hi, start) & ~_inside(cut_lo, cut_hi, start)
    return _merge(start[keep], stop[keep])


class _Area:
    """The study polygon as sorted NESTED intervals at ``cover_level``.

    ``healpix_geo`` ``polygon_coverage(flat=False)`` gives the cells that touch the
    polygon at mixed levels (coarse inside, fine along the edge): a cell of level
    ``l`` is the interval ``[id, id + 1) * 4**(cover_level - l)`` of cells of
    ``cover_level``, so the cover stays as small as the boundary needs, whatever the
    gap between ``min_level`` and ``cover_level``. A cell of any level touches the
    polygon when its interval meets one of them. Holes: the cells wholly inside a hole
    are subtracted. Candidate for healpix-analyse: restricting a refinement domain to
    the cells of a polygon (a ``touching`` predicate).
    """

    def __init__(self, study_area, cover_level, ellipsoid):
        import healpix_geo.nested
        import shapely

        self.geometry = _read_geometry(study_area)
        self.cover_level = int(cover_level)
        self.ellipsoid = ellipsoid
        polygons = (
            [self.geometry]
            if self.geometry.geom_type == "Polygon"
            else list(self.geometry.geoms)
        )

        def cover(ring):
            vertices = np.asarray(ring.coords, dtype="float64")[:-1]
            ids, depths, full = healpix_geo.nested.polygon_coverage(
                vertices, self.cover_level, ellipsoid=ellipsoid, flat=False
            )
            width = np.int64(1) << (2 * (self.cover_level - depths.astype("int64")))
            lo = np.asarray(ids, dtype="int64") * width
            return lo, lo + width, np.asarray(full, dtype=bool)

        lows, highs = [], []
        for polygon in polygons:
            lo, hi, _ = cover(polygon.exterior)
            lo, hi = _merge(lo, hi)
            for hole in polygon.interiors:
                cut_lo, cut_hi, full = cover(hole)
                lo, hi = _subtract(lo, hi, *_merge(cut_lo[full], cut_hi[full]))
            lows.append(lo)
            highs.append(hi)
        self.lo, self.hi = _merge(np.concatenate(lows), np.concatenate(highs))
        self.wkt = shapely.to_wkt(self.geometry)

    def start_cells(self, level, *, within=None):
        """Expand the cover, optionally within NESTED cells at a coarser level."""
        lo, hi = self.lo, self.hi
        if within is not None and lo.size:
            ids, region_level = within
            region_shift = 2 * (self.cover_level - region_level)
            ids = ids.astype("int64")
            region_lo, region_hi = ids << region_shift, (ids + 1) << region_shift
            edges = np.unique(np.concatenate([lo, hi, region_lo, region_hi]))
            start, stop = edges[:-1], edges[1:]
            keep = _inside(lo, hi, start) & _inside(region_lo, region_hi, start)
            lo, hi = _merge(start[keep], stop[keep])
        shift = 2 * (self.cover_level - level)
        first, last = lo >> shift, (hi - 1) >> shift
        count = last - first + 1
        run = np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)
        return np.unique(np.repeat(first, count) + run).astype("uint64")

    def touching(self, levels, ids):
        """True for the cells that touch the polygon (any levels, one array each)."""
        levels = np.asarray(levels, dtype="int64")
        ids = np.asarray(ids, dtype="int64")
        shift = 2 * (self.cover_level - levels)
        low, high = ids << shift, (ids + 1) << shift
        # the last interval that starts before the cell ends meets it if it ends after
        at = np.searchsorted(self.lo, high, side="left") - 1
        return (at >= 0) & (self.hi[np.maximum(at, 0)] > low)

    def inside_points(self, lon, lat):
        """Points on or inside the polygon (planar, in lon/lat degrees).

        A geometry can contain polygons using different longitude conventions.
        Test the point in both conventions when the coordinates span both.
        """
        import shapely

        lon = np.asarray(lon, dtype="float64")
        west, _, east, _ = self.geometry.bounds
        shapely.prepare(self.geometry)
        if east <= 180.0:
            signed_lon = np.mod(lon + 180.0, 360.0) - 180.0
            return shapely.intersects_xy(self.geometry, signed_lon, lat)
        inside = shapely.intersects_xy(self.geometry, np.mod(lon, 360.0), lat)
        if west < 0.0:
            signed_lon = np.mod(lon + 180.0, 360.0) - 180.0
            inside |= shapely.intersects_xy(self.geometry, signed_lon, lat)
        return inside


def _overlap(levels, ids, level, cells):
    """Which ``cells`` of ``level`` lie within a leaf, and which hold finer leaves."""
    covered = np.zeros(cells.size, dtype=bool)
    partial = np.zeros(cells.size, dtype=bool)
    for leaf_level in np.unique(levels):
        leaves = ids[levels == leaf_level]
        if leaf_level <= level:
            covered |= np.isin(cells >> (2 * (level - leaf_level)), leaves)
        else:
            partial |= np.isin(cells, np.unique(leaves >> (2 * (leaf_level - level))))
    return covered, partial & ~covered


def _wall(levels, ids, min_level, max_level):
    """One ring of leaves around ``levels, ids``: every neighbour (edge or vertex) of
    a leaf that is not already covered, at the level of the leaf it touches.

    A neighbour that holds finer leaves is split until its parts are free or covered.
    Candidate for healpix-analyse (a leaf-set "pad by one ring" function).
    """
    import healpix_geo.nested

    pending = {}
    for level in np.unique(levels):
        around = healpix_geo.nested.neighbours(
            ids[levels == level].astype("uint64"), int(level), connectivity="all"
        ).ravel()
        pending[int(level)] = np.unique(around[around >= 0]).astype("int64")
    wall_levels, wall_ids = [], []
    all_levels, all_ids = levels, ids
    for level in range(min_level, max_level + 1):
        cells = pending.pop(level, np.empty(0, dtype="int64"))
        if cells.size == 0:
            continue
        covered, partial = _overlap(all_levels, all_ids, level, cells)
        free = cells[~covered & ~partial]
        if free.size:
            wall_levels.append(np.full(free.size, level, dtype="int64"))
            wall_ids.append(free)
            all_levels = np.concatenate([all_levels, wall_levels[-1]])
            all_ids = np.concatenate([all_ids, free])
        split = cells[partial]
        if split.size:
            children = (split[:, None] * 4 + np.arange(4)).ravel()
            pending[level + 1] = np.union1d(
                pending.get(level + 1, np.empty(0, dtype="int64")), children
            )
    if not wall_ids:
        return np.empty(0, dtype="int64"), np.empty(0, dtype="int64")
    return np.concatenate(wall_levels), np.concatenate(wall_ids)


def _zuniq(levels, ids):
    import healpix_geo.nested

    return healpix_geo.nested.to_zuniq(
        np.asarray(ids, dtype="uint64"), np.asarray(levels, dtype="uint8")
    )


def _region_cells(region, region_cells, min_level, ellipsoid):
    if (region is None) == (region_cells is None):
        raise ValueError(
            "give exactly one of region= (lon/lat box), region_cells= and study_area="
        )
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

    def restrict(self, area):
        """Keep only the source cells inside the study polygon (centre in the polygon).

        Outside it the depth is neither water nor data for the cost: it cannot
        split a leaf, and no leaf there gets a depth statistic from it.
        """
        if self.kind == "healpix":
            import healpix_geo.nested

            lon, lat = healpix_geo.nested.healpix_to_lonlat(
                self.ids.astype("uint64"), self.level, ellipsoid=self.ellipsoid
            )
        else:
            lon, lat = self.lon, self.lat
            if lon.ndim == 1:
                lon, lat = np.meshgrid(lon, lat)
        self.inside = area.inside_points(lon, lat)
        self.valid = self.valid & self.inside
        self.values = np.where(self.valid, self.values, np.nan)

    inside = None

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
        extra = {} if self.inside is None else {"valid": self.inside}
        out = self._call(self.filled, levels, ids, stats=("count", "std"), **extra)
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


def _open_gebco(start, min_level, max_level, gebco_level, base_url, storage_options):
    """The HEALPix GEBCO depth of the start cells (``open_gebco_depth``)."""
    from pangeo_fish import leaf_inputs

    level = int(max_level if gebco_level is None else gebco_level)
    if gebco_level is None:
        level = min(max(level, 8), 14)
    elif not 8 <= level <= 14:
        raise ValueError("gebco_level must lie between 8 and 14")
    zuniq = np.sort(_zuniq(np.full(start.size, min_level), start.astype("int64")))
    cells = xr.Dataset(coords={"zuniq": ("cells", zuniq, {"ellipsoid": _ELLIPSOID})})
    kwargs = {} if base_url is None else {"base_url": base_url}
    depth = leaf_inputs.open_gebco_depth(
        cells,
        source_level=level,
        storage_options=storage_options,
        missing="raise",
        **kwargs,
    )
    return depth, level


def build_leaf_set(
    *,
    region=None,
    region_cells=None,
    study_area=None,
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
    force_polygons=None,
    force_level: int | None = None,
    coast_level: int | None = None,
    fine_area=None,
    polygons=None,
    water_refine: int = 4,
    keep_component_at: tuple[float, float] | None = None,
    drop_land: bool = False,
    gebco_base_url: str | None = None,
    gebco_level: int | None = None,
    gebco_storage_options: Mapping | None = None,
) -> xr.Dataset:
    """Build a balanced mixed-level leaf set, with its water and depth description.

    Steps (each one a ``healpix_analyse`` call, see the module docstring): the cells
    of ``region`` at ``min_level`` (``healpix_geo`` ``zone_coverage``); the optimal
    quad-tree on the extensive depth cost (``optimal_leaves``) when ``depth`` is
    given; the caller's ``split`` rule and the coast rule (``refine_leaves``); 2:1
    balance (``balance_leaves``); the water share and contacts of the final leaves;
    the water component of ``keep_component_at``; the depth statistics.

    ``depth="gebco"`` reads the depth from the tiled HEALPix GEBCO
    (:py:func:`pangeo_fish.leaf_inputs.open_gebco_depth`), only for the cells of the
    start region (``region``, ``region_cells`` or ``study_area`` at ``min_level``), so
    that one GEBCO gives both the grid and the depth (network, unless
    ``gebco_base_url`` is a local directory).

    Parameters
    ----------
    region : (lon_min, lat_min, lon_max, lat_max), optional
        Box in degrees. The leaves are the cells of ``min_level`` that cover the box
        (so they extend a little beyond it). Give ``region``, ``region_cells`` or
        ``study_area``.
    region_cells : array of int, optional
        NESTED ids of the starting cells, all of level ``min_level``.
    study_area : shapely Polygon / MultiPolygon, GeoJSON mapping or GeoJSON path, optional
        The study area as a polygon in lon/lat degrees (holes are honoured; a
        FeatureCollection is merged). Instead of ``region`` and ``region_cells``
        (give exactly one of the three). The start cells are those of ``min_level``
        that touch the polygon (``healpix_geo`` ``polygon_coverage``, ``max_level``
        cells, WGS84). Leaves are kept only where they touch the polygon, then one
        ring of **blocked** leaves (``mask`` False, ``wet_fraction`` 1) is added
        around them, so that the movement cannot leave the area: the edge and vertex
        neighbours of every kept leaf, at the level of that leaf (2:1 balance may
        split them). Depth outside the polygon (source cell centre outside) is
        neither water nor data: it does not enter the cost, the water share or the
        depth statistics, so it cannot split a leaf. Inside, land leaves are kept
        or dropped by ``drop_land`` as without a polygon (with ``drop_land=True`` the
        wall is dropped too). The polygon is planar in lon/lat (as shapely), the
        cover geodesic on the ellipsoid: leaves that straddle the edge are kept
        whole. Polygons across the antimeridian are not supported. The WKT and the
        number of wall leaves are in the ``leaf_grid`` attribute.
    min_level, max_level : int
        Coarsest and finest level of the leaves.
    ellipsoid : "WGS84"
        Passed to every library call. Only ``"WGS84"`` is accepted.
    depth : xarray.DataArray or "gebco", optional
        ``"gebco"``: read the HEALPix GEBCO (``sea_depth``, metres positive down) for the
        start cells, at ``gebco_level``; see ``gebco_base_url``, ``gebco_level`` and
        ``gebco_storage_options``. Otherwise the depth below the surface in metres, positive down. Either 1-d with a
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
    force_polygons : shapely polygon, GeoJSON mapping or GeoJSON path, optional
        One polygon or several (a ``FeatureCollection`` is merged; holes are honoured,
        cells wholly inside a hole are not forced), read as ``study_area``. With
        ``force_level``: every leaf that touches them is at least ``force_level``
        fine (for example river polygons that the depth cannot see). The cells come
        from ``healpix_geo`` ``polygon_coverage`` at ``force_level`` (WGS84), clipped
        to the start cells. Refinement is from ``healpix_analyse`` and 2:1 balance
        holds afterwards. Cannot be combined with ``force=``. Recorded in the
        ``leaf_grid`` attribute.
    force_level : int, optional
        Level for ``force_polygons``, between ``min_level`` and ``max_level``.
    coast_level : int, optional
        Leaves that are partly water (``0 < wet_fraction < 1``) are split down to
        this level (at most ``max_level``).
    fine_area : shapely Polygon / MultiPolygon, GeoJSON mapping or GeoJSON path, optional
        Read like ``study_area``. The leaves that do not touch it stay at
        ``min_level``: the depth cost and the ``coast_level`` rule only act on leaves
        that touch it (a surrounding of the area of interest that needs no detail).
        ``force_polygons`` / ``force`` and a ``split`` rule are not restricted. 2:1
        balance may still make leaves finer next to the fine area.
    polygons : shapely geometry or iterable (a generator is read once), optional
        Water polygons in lon/lat degrees (``shapely`` is imported only here). Give
        the water share (``open_fraction_from_polygons``) and the contacts
        (``passages_from_polygons``): a river narrower than a leaf joins the
        leaves it crosses, and only those. Needs ``shapely``.
    water_refine : int
        Sub-cell depth of the polygon water share (``4**water_refine`` tests per leaf).
    keep_component_at : (lon, lat), optional
        Keep only the connected water that holds this point (``reachable_leaves``);
        other water leaves become land. Raises if the point is not in water.
    gebco_base_url : str, optional
        With ``depth="gebco"``: root URI of the tiled HEALPix GEBCO (``https://``,
        ``s3://`` or a local directory); default
        :py:data:`pangeo_fish.leaf_inputs.GEBCO_URL`.
    gebco_level : int, optional
        With ``depth="gebco"``: level of the GEBCO group (8 to 14). Default
        ``max_level`` limited to 8..14.
    gebco_storage_options : mapping, optional
        With ``depth="gebco"``: passed to fsspec.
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
    gebco = isinstance(depth, str)
    if gebco and depth != "gebco":
        raise ValueError(f"depth must be a DataArray or 'gebco', got {depth!r}")
    if not gebco and (
        gebco_base_url is not None
        or gebco_level is not None
        or gebco_storage_options is not None
    ):
        raise ValueError("gebco_* arguments need depth='gebco'")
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

    if (force_polygons is None) != (force_level is None):
        raise ValueError("force_polygons= and force_level= go together")
    if force_polygons is not None:
        if force is not None:
            raise ValueError("give force= or force_polygons=, not both")
        if not min_level <= int(force_level) <= max_level:
            raise ValueError("force_level must lie between min_level and max_level")

    study = None
    if study_area is not None:
        if region is not None or region_cells is not None:
            raise ValueError(
                "give exactly one of region= (lon/lat box), region_cells= and study_area="
            )
        study = _Area(study_area, max_level, ellipsoid)
        start = study.start_cells(min_level)
    else:
        start = _region_cells(region, region_cells, min_level, ellipsoid)
    if gebco:
        depth, depth_level = _open_gebco(
            start,
            min_level,
            max_level,
            gebco_level,
            gebco_base_url,
            gebco_storage_options,
        )
    fine = None if fine_area is None else _Area(fine_area, max_level, ellipsoid)
    forced = None
    if force_polygons is not None:
        forced = _Area(force_polygons, int(force_level), ellipsoid)
        force = (
            forced.start_cells(int(force_level), within=(start, min_level)),
            int(force_level),
            int(force_level),
        )
    source = (
        None if depth is None else _Depth(depth, depth_level, land_depth, ellipsoid)
    )
    if source is not None and study is not None:
        source.restrict(study)

    # 1. leaves: optimal tree, rules, balance
    if source is not None:

        def cost(levels, ids):
            values = np.asarray(source.cost(levels, ids), dtype="float64")
            if (
                fine is not None
            ):  # no depth cost beyond the fine area: its leaves stay coarse
                values = np.where(fine.touching(levels, ids), values, 0.0)
            return values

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
            return ha.open_fraction_from_polygons(
                lv, ci, open_polygons=polygons, refine=water_refine, ellipsoid=ellipsoid
            )
        return source.wet(lv, ci)

    if split is not None:
        levels, ids = ha.refine_leaves(
            levels, ids, split=split, max_level=max_level, balance=False
        )
    if coast_level is not None:

        def coast(lv, ci):
            wet = wet_of(lv, ci)
            hit = (wet > 0.0) & (wet < 1.0)
            return hit if fine is None else hit & fine.touching(lv, ci)

        levels, ids = ha.refine_leaves(
            levels, ids, split=coast, max_level=int(coast_level), balance=False
        )
    n_wall = 0
    if study is not None:
        # only leaves that touch the polygon stay (the optimal tree and the rules may
        # have made children beyond it), then one ring of blocked leaves around them
        inner = study.touching(levels, ids)
        levels, ids = levels[inner], ids[inner]
        wall_levels, wall_ids = _wall(levels, ids, min_level, max_level)
        levels = np.concatenate([levels, wall_levels])
        ids = np.concatenate([ids, wall_ids])
    levels, ids = ha.balance_leaves(levels, ids)
    if study is not None:
        # balance may have split a wall leaf into parts that no longer touch the
        # polygon's leaves: only the ring stays (pruning cannot break the 2:1 rule)
        inner = study.touching(levels, ids)
        first, second, _ = ha.leaf_adjacency(levels, ids)
        ring = inner.copy()
        ring[second[inner[first]]] = True
        ring[first[inner[second]]] = True
        levels, ids = levels[ring], ids[ring]
    ha.validate_leaves(levels, ids)
    zuniq = _zuniq(levels, ids)
    order = np.argsort(zuniq)
    levels, ids, zuniq = levels[order], ids[order], zuniq[order]

    # 2. water
    wet = np.asarray(wet_of(levels, ids), dtype="float64")
    outside = np.zeros(len(ids), dtype=bool)
    if study is not None:
        outside = ~study.touching(levels, ids)
        n_wall = int(outside.sum())
        # the wall is blocked, whatever the water layer says
        wet = np.where(outside, 0.0, wet)
    water = wet > 0.0
    contacts = None
    if polygons is not None:
        contacts = ha.passages_from_polygons(
            levels, ids, open_polygons=polygons, ellipsoid=ellipsoid
        )
    if keep_component_at is not None:
        if contacts is not None:
            links = contacts
        else:
            first, second, edge = ha.leaf_adjacency(levels, ids)
            both = edge & water[first] & water[second]
            links = (first[both], second[both])
        lon0, lat0 = (float(v) for v in keep_component_at)
        keep = ha.reachable_leaves(
            levels,
            ids,
            open_fraction=wet,
            passages=links,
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
        "study_area": (
            None
            if study is None
            else {
                "wkt": study.wkt,
                "cover_level": study.cover_level,
                "wall": (
                    "leaves that do not touch the polygon are blocked (mask False); "
                    "they are one ring: the edge and vertex neighbours of the "
                    "leaves that touch it, at the level of the leaf they touch "
                    "(balance may split them); depth outside the polygon is neither "
                    "water nor data and never splits a leaf; no wall with drop_land"
                ),
                "n_wall_leaves": n_wall,
            }
        ),
        "n_region_cells": int(start.size),
        "depth": (
            None
            if source is None
            else {
                "source": "gebco" if gebco else "given",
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
        "fine_area": (
            None if fine is None else {"wkt": fine.wkt, "cover_level": fine.cover_level}
        ),
        "force_polygons": (
            None
            if forced is None
            else {
                "wkt": forced.wkt,
                "level": int(force_level),
                "n_cells": int(force[0].size),
            }
        ),
        "force": (
            None
            if force is None or forced is not None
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
