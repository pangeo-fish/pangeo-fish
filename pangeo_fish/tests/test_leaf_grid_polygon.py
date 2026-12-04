"""``build_leaf_set(study_area=...)``: the study area as a polygon.

The references are numpy, ``shapely`` and ``healpix_geo`` calls on the leaves that the
builder returns (touching, neighbours, overlap), not the builder's own helpers.
"""

import json

import healpix_analyse
import healpix_geo.nested
import healpix_geo.zuniq
import numpy as np
import pytest
import shapely
import xarray as xr

from pangeo_fish.leaf_grid import LEAF_GRID_ATTR, build_leaf_set

BBOX = (3.0, 51.1, 3.8, 51.5)
POLYGON = shapely.box(3.15, 51.2, 3.55, 51.4)
MIN_LEVEL, MAX_LEVEL, DEPTH_LEVEL = 9, 13, 12
OPTIONS = dict(min_level=MIN_LEVEL, max_level=MAX_LEVEL, penalty=1.0)


def field(lon, lat, rough_outside):
    smooth = 20 + 6000 * np.abs(
        lon - 3.35
    )  # a V in the polygon: refinement along 3.35 E
    wild = 20 + 400 * np.abs(np.sin(60 * lon) * np.cos(70 * lat))
    outside = ~shapely.intersects_xy(POLYGON, lon, lat)
    return np.where(outside, wild if rough_outside else 20.0, smooth)


def depth_array(rough_outside):
    ids, _, _ = healpix_geo.nested.zone_coverage(BBOX, DEPTH_LEVEL, ellipsoid="WGS84")
    lon, lat = healpix_geo.nested.healpix_to_lonlat(ids, DEPTH_LEVEL, ellipsoid="WGS84")
    return xr.DataArray(
        field(lon, lat, rough_outside),
        dims="cells",
        coords={"cell_ids": ("cells", ids.astype("int64"), {"level": DEPTH_LEVEL})},
    )


def leaves_of(ds):
    nested, level = healpix_geo.zuniq.to_nested(ds["zuniq"].values)
    return level.astype("int64"), nested.astype("int64")


def touches(level, cell, geometry):
    """A cell touches the polygon: reference by dense sampling of the cell."""
    k = 5
    ids = cell * 4**k + np.arange(4**k)
    lon, lat = healpix_geo.nested.healpix_to_lonlat(
        ids.astype("uint64"), level + k, ellipsoid="WGS84"
    )
    return bool(shapely.intersects_xy(geometry, lon, lat).any())


def overlaps_a_leaf(levels, ids, level, cell):
    for other_level, other in zip(levels, ids):
        if other_level <= level and cell >> 2 * (level - other_level) == other:
            return True
        if other_level > level and other >> 2 * (other_level - level) == cell:
            return True
    return False


@pytest.fixture(scope="module")
def built():
    return build_leaf_set(
        study_area=POLYGON, depth=depth_array(True), drop_land=False, **OPTIONS
    )


def test_no_leaf_beyond_the_wall_ring(built):
    """Fails if a leaf is far from the polygon, a wall leaf is not blocked, or a leaf
    that touches the polygon lacks a leaf on one of its sides (a leak)."""
    levels, ids = leaves_of(built)
    healpix_analyse.validate_leaves(zuniq=built["zuniq"].values)
    inner = np.array([touches(lv, c, POLYGON) for lv, c in zip(levels, ids)])
    assert inner.any() and (~inner).any()
    assert not built["mask"].values[~inner].any()  # the wall is blocked
    assert (built["wet_fraction"].values[~inner] == 1.0).all()
    first, second, _ = healpix_analyse.leaf_adjacency(levels, ids)
    near = np.zeros(len(ids), dtype=bool)
    near[second[inner[first]]] = True
    near[first[inner[second]]] = True
    assert near[~inner].all()  # every wall leaf touches a leaf of the polygon
    # the ring is closed: every neighbour cell of a leaf in the polygon holds a leaf
    # (or part of one), at the level of the leaf
    for position in np.flatnonzero(inner):
        around = healpix_geo.nested.neighbours(
            np.array([ids[position]], dtype="uint64"), int(levels[position])
        )[0]
        for cell in around[around >= 0]:
            assert overlaps_a_leaf(levels, ids, int(levels[position]), int(cell))
    meta = json.loads(built.attrs[LEAF_GRID_ATTR])["study_area"]
    assert meta["n_wall_leaves"] == int((~inner).sum())
    assert shapely.from_wkt(meta["wkt"]).equals_exact(POLYGON, 1e-5)
    assert "wall" in meta and meta["cover_level"] == MAX_LEVEL


def test_the_depth_outside_never_splits_a_leaf(built):
    """Fails if the depth outside the polygon changes the leaves."""
    smooth = build_leaf_set(
        study_area=POLYGON, depth=depth_array(False), drop_land=False, **OPTIONS
    )
    np.testing.assert_array_equal(built["zuniq"].values, smooth["zuniq"].values)
    np.testing.assert_array_equal(built["mask"].values, smooth["mask"].values)
    levels, ids = leaves_of(built)
    assert np.unique(levels).size >= 3  # and the polygon does hold a mixed grid


def test_the_bbox_path_is_unchanged():
    """Fails if the box path no longer gives the optimal tree of the depth cost,
    2:1 balanced, over the cells of the box."""
    depth = depth_array(True)
    got = build_leaf_set(region=BBOX, depth=depth, **OPTIONS)
    assert json.loads(got.attrs[LEAF_GRID_ATTR])["study_area"] is None

    values = np.where(np.isfinite(depth.values) & (depth.values > 0), depth.values, 0)

    def cost(levels, ids):
        out = healpix_analyse.aggregate_to_leaves(
            values,
            DEPTH_LEVEL,
            depth.cell_ids.values,
            levels,
            ids,
            stats=("count", "std"),
        )
        return np.nan_to_num(out["std"]) ** 2 * out["count"]

    start = np.unique(
        healpix_geo.nested.zone_coverage(BBOX, MIN_LEVEL, ellipsoid="WGS84")[0]
    )
    levels, ids = healpix_analyse.optimal_leaves(
        cost,
        region=start,
        min_level=MIN_LEVEL,
        max_level=MAX_LEVEL,
        penalty=1.0,
        balance=False,
    )
    levels, ids = healpix_analyse.balance_leaves(levels, ids)
    expected = np.sort(
        healpix_geo.nested.to_zuniq(ids.astype("uint64"), levels.astype("uint8"))
    )
    np.testing.assert_array_equal(got["zuniq"].values, expected)


def test_multipolygon_keeps_both_parts_and_a_wall_for_each():
    """Fails if one part of a MultiPolygon is lost or has no wall."""
    left, right = shapely.box(3.1, 51.2, 3.25, 51.3), shapely.box(3.5, 51.3, 3.65, 51.4)
    area = shapely.MultiPolygon([left, right])
    ds = build_leaf_set(study_area=area, depth=depth_array(True), **OPTIONS)
    levels, ids = leaves_of(ds)
    inner = np.array([touches(lv, c, area) for lv, c in zip(levels, ids)])
    in_left = np.array([touches(lv, c, left) for lv, c in zip(levels, ids)])
    in_right = np.array([touches(lv, c, right) for lv, c in zip(levels, ids)])
    assert in_left.any() and in_right.any() and not (in_left & in_right).any()
    assert ds["mask"].values[inner].any() and not ds["mask"].values[~inner].any()
    first, second, _ = healpix_analyse.leaf_adjacency(levels, ids)
    near = np.zeros(len(ids), dtype=bool)
    near[second[inner[first]]] = True
    near[first[inner[second]]] = True
    assert near[~inner].all()  # a wall leaf only next to a leaf of the polygon
    healpix_analyse.validate_leaves(zuniq=ds["zuniq"].values)


def test_polygon_across_a_base_cell_edge():
    """Fails if the cover, the ring or the balance break where the polygon crosses an
    edge between two base cells (here at 45 E on the equator)."""
    area = shapely.box(44.8, -0.2, 45.2, 0.2)
    ds = build_leaf_set(
        study_area=area,
        polygons=[area],
        min_level=5,
        max_level=9,
        penalty=0.0,
        coast_level=9,
    )
    levels, ids = leaves_of(ds)
    base = ids >> (2 * (levels - 0))
    assert np.unique(base).size >= 2
    inner = np.array([touches(lv, c, area) for lv, c in zip(levels, ids)])
    assert ds["mask"].values[inner].any() and not ds["mask"].values[~inner].any()
    assert (ds["longitude"].values[inner] > 44.5).all()
    assert (ds["longitude"].values[inner] < 45.5).all()
    healpix_analyse.validate_leaves(zuniq=ds["zuniq"].values)


def test_a_hole_is_not_covered():
    """Fails if cells wholly inside a hole of the polygon become leaves of the polygon."""
    area = shapely.Polygon(
        shapely.box(3.1, 51.2, 3.7, 51.4).exterior.coords,
        [shapely.box(3.3, 51.27, 3.5, 51.33).exterior.coords],
    )
    ds = build_leaf_set(study_area=area, depth=depth_array(True), **OPTIONS)
    levels, ids = leaves_of(ds)
    lon, lat = healpix_geo.zuniq.healpix_to_lonlat(ds["zuniq"].values, "WGS84")
    assert not ((np.abs(lon - 3.4) < 0.02) & (np.abs(lat - 51.30) < 0.01)).any()
    assert ((np.abs(lon - 3.4) < 0.2) & (np.abs(lat - 51.30) < 0.1)).any()


def test_geojson_path_and_mapping_give_the_same_leaves(built, tmp_path):
    """Fails if a GeoJSON file or mapping reads differently from the geometry."""
    feature = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {},
                "geometry": shapely.geometry.mapping(POLYGON),
            }
        ],
    }
    path = tmp_path / "area.geojson"
    path.write_text(json.dumps(feature))
    for source in (str(path), path, feature, shapely.geometry.mapping(POLYGON)):
        ds = build_leaf_set(study_area=source, depth=depth_array(True), **OPTIONS)
        np.testing.assert_array_equal(ds["zuniq"].values, built["zuniq"].values)


def test_inputs_are_checked():
    """Fails if study_area is accepted with a box, or a point is taken as an area."""
    depth = depth_array(True)
    with pytest.raises(ValueError, match="exactly one"):
        build_leaf_set(study_area=POLYGON, region=BBOX, depth=depth, **OPTIONS)
    with pytest.raises(ValueError, match="Polygon or MultiPolygon"):
        build_leaf_set(study_area=shapely.Point(3.3, 51.3), depth=depth, **OPTIONS)
    with pytest.raises(ValueError, match="not a valid polygon"):
        bow = shapely.Polygon([(3.1, 51.2), (3.5, 51.4), (3.5, 51.2), (3.1, 51.4)])
        build_leaf_set(study_area=bow, depth=depth, **OPTIONS)


WEST = shapely.box(-6.5, 50.0, -6.0, 50.5)


def west_depth_values(lon, lat):
    signed = np.where(lon > 180, lon - 360, lon)
    return 20 + 3000 * np.abs(signed + 6.25) + 40 * np.sin(50 * lat)


def test_a_western_polygon_keeps_its_depth_samples():
    """Fails if the polygon test sees longitudes of [0, 360) (healpix_to_lonlat, a
    0-360 raster) against a signed polygon: no depth sample, no water leaf."""
    level = 12
    ids, _, _ = healpix_geo.nested.polygon_coverage(
        np.asarray(WEST.exterior.coords)[:-1], level, ellipsoid="WGS84"
    )
    lon, lat = healpix_geo.nested.healpix_to_lonlat(ids, level, ellipsoid="WGS84")
    assert lon.max() > 180  # the library gives 354 where the polygon says -6
    cells = xr.DataArray(
        west_depth_values(lon, lat),
        dims="cells",
        coords={"cell_ids": ("cells", ids.astype("int64"), {"level": level})},
    )
    options = dict(study_area=WEST, min_level=8, max_level=12, penalty=1.0)
    results = {"healpix": build_leaf_set(depth=cells, **options)}
    axis_lon = np.arange(-6.6, -5.9, 0.004)
    axis_lat = np.arange(49.9, 50.6, 0.004)
    for name, shift in (("signed", 0.0), ("0-360", 360.0)):
        x = axis_lon + shift
        grid_lon, grid_lat = np.meshgrid(x, axis_lat)
        raster = xr.DataArray(
            west_depth_values(grid_lon, grid_lat),
            dims=("latitude", "longitude"),
            coords={"latitude": axis_lat, "longitude": x},
        )
        results[name] = build_leaf_set(depth=raster, **options)
    for ds in results.values():
        assert int(ds["mask"].sum()) > 0
        assert int((ds["depth_count"].values > 0).sum()) > 0
    np.testing.assert_array_equal(
        results["signed"]["zuniq"].values, results["0-360"]["zuniq"].values
    )
    np.testing.assert_array_equal(
        results["signed"]["mask"].values, results["0-360"]["mask"].values
    )
    np.testing.assert_array_equal(
        results["signed"]["depth_count"].values, results["0-360"]["depth_count"].values
    )


def flat_cover(area, level):
    """The flat cover at ``level`` without the cells wholly inside a hole."""
    cells = []
    for polygon in [area] if area.geom_type == "Polygon" else list(area.geoms):
        ids, _, _ = healpix_geo.nested.polygon_coverage(
            np.asarray(polygon.exterior.coords)[:-1], level, ellipsoid="WGS84"
        )
        ids = ids.astype("int64")
        for hole in polygon.interiors:
            hole_ids, _, full = healpix_geo.nested.polygon_coverage(
                np.asarray(hole.coords)[:-1], level, ellipsoid="WGS84"
            )
            ids = np.setdiff1d(ids, hole_ids.astype("int64")[full])
        cells.append(ids)
    return np.unique(np.concatenate(cells))


def test_the_hierarchical_cover_equals_the_flat_one_with_a_hole():
    """Fails if the mixed-level cover answers differently from the flat cover, at any
    level, for cells in, around and in the hole of a polygon."""
    from pangeo_fish.leaf_grid import _Area

    area = shapely.Polygon(
        shapely.box(3.1, 51.2, 3.7, 51.4).exterior.coords,
        [shapely.box(3.3, 51.27, 3.5, 51.33).exterior.coords],
    )
    cover_level = 12
    cover = _Area(area, cover_level, "WGS84")
    flat = flat_cover(area, cover_level)
    assert (cover.hi - cover.lo).max() > 1  # coarse cells are kept coarse
    for level in range(6, cover_level + 1):
        inside = np.unique(flat >> (2 * (cover_level - level)))
        near = np.unique(
            healpix_geo.nested.neighbours(inside.astype("uint64"), level).ravel()
        )
        probe = np.union1d(inside, near[near >= 0]).astype("int64")
        got = cover.touching(np.full(probe.size, level), probe)
        np.testing.assert_array_equal(got, np.isin(probe, inside))
    np.testing.assert_array_equal(
        cover.start_cells(8), np.unique(flat >> (2 * (cover_level - 8)))
    )


def test_a_wide_polygon_with_a_large_level_gap_stays_small():
    """Fails if the cover is expanded to ``max_level`` cells: a 6 x 6 degree polygon
    at level 20 would be about 10**10 ids."""
    from pangeo_fish.leaf_grid import _Area

    wide = shapely.box(0.0, 45.0, 6.0, 51.0)
    cover = _Area(wide, 20, "WGS84")
    assert cover.lo.size < 500_000
    start = cover.start_cells(6)
    reference = flat_cover(wide, 6)
    assert np.setxor1d(start, reference).size <= 0.05 * reference.size
    ds = build_leaf_set(
        study_area=wide, polygons=[wide], min_level=6, max_level=20, penalty=1.0
    )
    levels, _ = leaves_of(ds)
    assert levels.min() == 6 and ds["mask"].values.any()
    healpix_analyse.validate_leaves(zuniq=ds["zuniq"].values)
