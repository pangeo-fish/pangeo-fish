"""``build_leaf_set``: a level forced inside polygons, and the depth from the HEALPix
GEBCO. Offline only (the GEBCO tiles are local files with the layout of the real ones).
"""

import json

import healpix_geo.nested
import numpy as np
import pytest
import shapely
import xarray as xr

from pangeo_fish.leaf_grid import LEAF_GRID_ATTR, build_leaf_set
from pangeo_fish.tests.test_leaf_grid import (
    BBOX,
    DEPTH_LEVEL,
    depth_values,
    leaves_of,
)

pytestmark = pytest.mark.filterwarnings(
    'ignore:A "predictor_index" entry:RuntimeWarning'
)

MIN_LEVEL, MAX_LEVEL, FORCE_LEVEL = 11, 13, 13
# a ring of "river" (outer 3.1-3.3 x 51.2-51.3, hole 3.12-3.28 x 51.21-51.29)
OUTER = shapely.box(3.1, 51.2, 3.3, 51.3)
HOLE = shapely.box(3.12, 51.21, 3.28, 51.29)
RING = OUTER.difference(HOLE)
BASE = dict(
    region=BBOX,
    min_level=MIN_LEVEL,
    max_level=MAX_LEVEL,
    penalty=1e12,  # the depth alone keeps the leaves coarse
)


@pytest.fixture(scope="module")
def depth():
    ids, _, _ = healpix_geo.nested.zone_coverage(BBOX, DEPTH_LEVEL, ellipsoid="WGS84")
    lon, lat = healpix_geo.nested.healpix_to_lonlat(ids, DEPTH_LEVEL, ellipsoid="WGS84")
    return xr.DataArray(
        np.nan_to_num(depth_values(lon, lat), nan=20.0),
        dims="cells",
        coords={"cell_ids": ("cells", ids.astype("int64"), {"level": DEPTH_LEVEL})},
    )


def cells_at(level, polygon):
    ids = healpix_geo.nested.polygon_coverage(
        np.asarray(polygon.exterior.coords, dtype="float64")[:-1],
        level,
        ellipsoid="WGS84",
    )[0]
    return np.asarray(ids, dtype="int64")


def touching(ds, polygon, mask=None):
    """Leaves of ``ds`` whose WGS84 cell touches ``polygon`` (brute force: the cell
    vertices on the ellipsoid, planar polygon test of the cell hull)."""
    levels, ids = leaves_of(ds)
    out = np.zeros(levels.size, dtype=bool)
    for k, (lv, cid) in enumerate(zip(levels, ids)):
        lon, lat = healpix_geo.nested.vertices(
            np.array([cid], dtype="uint64"), int(lv), ellipsoid="WGS84"
        )
        hull = shapely.MultiPoint(np.c_[lon.ravel(), lat.ravel()]).convex_hull
        out[k] = polygon.intersects(hull)
    return out


@pytest.fixture(scope="module")
def plain(depth):
    return build_leaf_set(depth=depth, **BASE)


@pytest.fixture(scope="module")
def forced(depth):
    return build_leaf_set(
        depth=depth, force_polygons=RING, force_level=FORCE_LEVEL, **BASE
    )


def test_leaves_touching_the_polygon_are_forced_and_others_are_not(plain, forced):
    """Fails if a leaf on the ring stays coarse, or the far leaves are refined too."""
    assert plain["level"].values.max() < FORCE_LEVEL
    assert len(forced["zuniq"]) > len(plain["zuniq"])
    levels = forced["level"].values
    on_ring = touching(forced, RING)
    assert on_ring.any() and (levels[on_ring] >= FORCE_LEVEL).all()
    far = ~touching(forced, OUTER.buffer(0.05))
    assert far.any()
    assert (levels[far] < FORCE_LEVEL).all()


def fine_in_hole(ds):
    """Number of leaves at FORCE_LEVEL whose centre is in the hole."""
    levels, ids = leaves_of(ds)
    count = 0
    for lv in np.unique(levels):
        sel = levels == lv
        lon, lat = healpix_geo.nested.healpix_to_lonlat(
            ids[sel].astype("uint64"), int(lv), ellipsoid="WGS84"
        )
        if lv >= FORCE_LEVEL:
            count += int(shapely.intersects_xy(HOLE, lon, lat).sum())
    return count


def test_the_hole_is_not_forced(forced, depth):
    """Fails if the hole is covered like the ring (outer ring only): the hole then
    holds as many fine leaves as the solid polygon. Balance keeps level 12 and 13
    leaves next to the ring, so the test counts the fine leaves."""
    solid = build_leaf_set(
        depth=depth, force_polygons=OUTER, force_level=FORCE_LEVEL, **BASE
    )
    assert fine_in_hole(solid) > 0
    assert fine_in_hole(forced) < fine_in_hole(solid) / 2
    # the middle of the hole is coarser than the forced level
    levels, ids = leaves_of(forced)
    for lv in np.unique(levels):
        sel = levels == lv
        lon, lat = healpix_geo.nested.healpix_to_lonlat(
            ids[sel].astype("uint64"), int(lv), ellipsoid="WGS84"
        )
        centre = shapely.intersects_xy(HOLE.buffer(-0.025), lon, lat)
        assert (lv < FORCE_LEVEL) or not centre.any()


def test_balance_holds_and_polygons_may_be_a_geojson_or_several(
    forced, depth, tmp_path
):
    """Fails if the forced set is not valid 2:1, or a GeoJSON / list gives another set."""
    import healpix_analyse

    levels, ids = leaves_of(forced)
    healpix_analyse.validate_leaves(levels, ids)
    first, second, _ = healpix_analyse.leaf_adjacency(levels, ids)
    assert (np.abs(levels[first] - levels[second]) <= 1).all()
    path = tmp_path / "ring.geojson"
    path.write_text(json.dumps(shapely.geometry.mapping(RING)))
    from_file = build_leaf_set(
        depth=depth, force_polygons=str(path), force_level=FORCE_LEVEL, **BASE
    )
    assert (from_file["zuniq"].values == forced["zuniq"].values).all()
    parts = build_leaf_set(
        depth=depth,
        force_polygons=[
            shapely.box(3.1, 51.2, 3.3, 51.22),
            shapely.box(3.1, 51.28, 3.3, 51.3),
        ],
        force_level=FORCE_LEVEL,
        **BASE,
    )
    assert parts["level"].values.max() == FORCE_LEVEL
    assert len(parts["zuniq"]) < len(
        build_leaf_set(
            depth=depth, force_polygons=OUTER, force_level=FORCE_LEVEL, **BASE
        )["zuniq"]
    )


def test_force_polygon_is_clipped_to_start_cells_before_expansion():
    """Only materialize fine forcing cells under the chosen start cell."""
    start = healpix_geo.nested.lonlat_to_healpix(
        np.array([3.2]), np.array([51.25]), MIN_LEVEL, ellipsoid="WGS84"
    )
    grid = build_leaf_set(
        region_cells=start,
        min_level=MIN_LEVEL,
        max_level=FORCE_LEVEL,
        polygons=OUTER,
        force_polygons=OUTER,
        force_level=FORCE_LEVEL,
    )
    forced_count = 4 ** (FORCE_LEVEL - MIN_LEVEL)
    assert grid.sizes["cells"] == forced_count
    record = json.loads(grid.attrs[LEAF_GRID_ATTR])["force_polygons"]
    assert record["n_cells"] == forced_count


def test_study_area_list_preserves_depth_in_both_longitude_conventions():
    lons, lats = np.array([-0.8, -0.2]), np.array([51.25, 51.25])
    cells = healpix_geo.nested.lonlat_to_healpix(
        lons, lats, DEPTH_LEVEL, ellipsoid="WGS84"
    )
    depth = xr.DataArray(
        [25.0, 40.0],
        dims="cells",
        coords={"cell_ids": ("cells", cells, {"level": DEPTH_LEVEL})},
    )
    grid = build_leaf_set(
        study_area=[
            shapely.box(-0.82, 51.23, -0.78, 51.27),
            shapely.box(359.78, 51.23, 359.82, 51.27),
        ],
        min_level=DEPTH_LEVEL,
        max_level=DEPTH_LEVEL,
        depth=depth,
        penalty=1e12,
        drop_land=True,
    )
    np.testing.assert_array_equal(np.sort(grid["depth_mean"].values), [25.0, 40.0])


def test_the_forcing_is_recorded(forced, plain):
    params = json.loads(forced.attrs[LEAF_GRID_ATTR])
    record = params["force_polygons"]
    assert record["level"] == FORCE_LEVEL and record["n_cells"] > 0
    assert shapely.from_wkt(record["wkt"]).equals(RING)
    assert params["force"] is None
    assert json.loads(plain.attrs[LEAF_GRID_ATTR])["force_polygons"] is None


def test_force_arguments_are_checked(depth):
    with pytest.raises(ValueError, match="go together"):
        build_leaf_set(depth=depth, force_polygons=RING, **BASE)
    with pytest.raises(ValueError, match="go together"):
        build_leaf_set(depth=depth, force_level=FORCE_LEVEL, **BASE)
    with pytest.raises(ValueError, match="between min_level and max_level"):
        build_leaf_set(depth=depth, force_polygons=RING, force_level=20, **BASE)
    with pytest.raises(ValueError, match="not both"):
        build_leaf_set(
            depth=depth,
            force_polygons=RING,
            force_level=FORCE_LEVEL,
            force=(np.array([0]), 9, 10),
            **BASE,
        )


# --- depth from the HEALPix GEBCO ---------------------------------------------------


@pytest.fixture
def gebco_root(tmp_path, depth):
    """Local tiles with the layout of the HEALPix GEBCO (level 3 tiles, group gebco/13)."""
    ids, values = depth["cell_ids"].values, depth.values
    tile_of = ids >> (2 * (DEPTH_LEVEL - 3))
    for tile in np.unique(tile_of):
        sel = tile_of == tile
        xr.Dataset(
            {"sea_depth": ("cells", values[sel])},
            coords={"cell_ids": ("cells", ids[sel], {"ellipsoid": "WGS84"})},
        ).to_zarr(
            tmp_path / f"gebco-2024_L3_C{tile}.zarr",
            group=f"gebco/{DEPTH_LEVEL}",
            zarr_format=3,
            consolidated=True,
        )
    return str(tmp_path)


def test_depth_from_gebco_equals_the_depth_given(gebco_root, depth):
    """Fails if the GEBCO depth differs from passing the same depth explicitly."""
    given = build_leaf_set(depth=depth, **BASE)
    read = build_leaf_set(
        depth="gebco", gebco_base_url=gebco_root, gebco_level=DEPTH_LEVEL, **BASE
    )
    assert (read["zuniq"].values == given["zuniq"].values).all()
    for name in ("depth_mean", "depth_std", "depth_count"):
        np.testing.assert_array_equal(read[name].values, given[name].values)
    np.testing.assert_array_equal(read["mask"].values, given["mask"].values)
    assert json.loads(read.attrs[LEAF_GRID_ATTR])["depth"]["source"] == "gebco"
    assert json.loads(given.attrs[LEAF_GRID_ATTR])["depth"]["source"] == "given"


def test_gebco_reads_only_the_start_region(gebco_root, depth, monkeypatch):
    """Fails if tiles beyond the study area are opened."""
    from pangeo_fish import leaf_inputs

    seen = []
    real = leaf_inputs._open_group

    def spy(url, group, options):
        seen.append(url)
        return real(url, group, options)

    monkeypatch.setattr(leaf_inputs, "_open_group", spy)
    area = shapely.box(3.1, 51.2, 3.2, 51.25)
    build_leaf_set(
        study_area=area,
        min_level=MIN_LEVEL,
        max_level=MAX_LEVEL,
        penalty=1e12,
        depth="gebco",
        gebco_base_url=gebco_root,
        gebco_level=DEPTH_LEVEL,
    )
    assert seen and len(seen) <= len(
        set(depth["cell_ids"].values >> (2 * (DEPTH_LEVEL - 3)))
    )


def test_gebco_arguments_are_checked(depth):
    with pytest.raises(ValueError, match="DataArray or 'gebco'"):
        build_leaf_set(depth="gebko", **BASE)
    with pytest.raises(ValueError, match="need depth='gebco'"):
        build_leaf_set(depth=depth, gebco_level=13, **BASE)
    with pytest.raises(ValueError, match="between 8 and 14"):
        build_leaf_set(depth="gebco", gebco_level=15, **BASE)
