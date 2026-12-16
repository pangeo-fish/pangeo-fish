"""Credible track layers (data) and their interactive map: synthetic grids only."""

import json

import holoviews as hv
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Polygon

from pangeo_fish import credible_region as cr
from pangeo_fish import credible_view as cv
from pangeo_fish.tests.test_credible_region import (
    TIMES,
    mixed_ds,
    track_cells,
    uniform_ds,
)

hv.extension("bokeh")


def kinds(layers, kind):
    return [f for f in layers["features"] if f["properties"]["kind"] == kind]


@pytest.mark.parametrize("grid", ["mixed", "uniform"])
def test_layers_follow_the_static_map(grid):
    ds = mixed_ds()[0] if grid == "mixed" else uniform_ds()
    region = cr.credible_region(ds["states"], mass=0.9, area=cr.cell_areas_km2(ds))
    track = track_cells(ds, np.arange(len(TIMES)) % ds.sizes["cells"])
    layers = cr.credible_track_layers(ds, region, track, every=2, name="model")
    steps, regions = kinds(layers, "step"), kinds(layers, "region")
    assert len(steps) == len(TIMES)
    # every 2 days from the first one, plus the last day
    assert [f["properties"]["time"][:10] for f in regions] == [
        "2020-06-01",
        "2020-06-03",
        "2020-06-05",
        "2020-06-06",
    ]
    assert [f["properties"]["label"] for f in steps if f["properties"]["label"]] == [
        "06/01",
        "06/03",
        "06/05",
        "06/06",
    ]
    assert steps[0]["properties"]["colour"] == cr.NAVY.lower()
    assert steps[-1]["properties"]["colour"] == cr.ORANGE.lower()
    table = cr.credible_region_table(ds, region, track)
    assert [f["properties"]["in_region"] for f in steps] == table[
        "track_in_region"
    ].tolist()
    np.testing.assert_allclose(
        [f["properties"]["area_km2"] for f in steps], table["area_km2"]
    )
    assert layers["properties"]["name"] == "model"
    assert layers["properties"]["mass"] == pytest.approx(0.9)
    assert json.loads(json.dumps(layers)) == layers  # plain JSON


def test_every_counts_days_on_hourly_steps():
    ds = uniform_ds()
    hourly = pd.date_range("2020-06-01", periods=len(TIMES), freq="12h")
    ds = ds.assign_coords(time=hourly)
    region = cr.credible_region(ds["states"])
    track = track_cells(ds, np.zeros(len(TIMES), dtype=int))
    layers = cr.credible_track_layers(ds, region, track, every=1)
    # two steps a day: one region a day, and on the last step
    assert [f["properties"]["time"][:13] for f in kinds(layers, "region")] == [
        "2020-06-01T00",
        "2020-06-02T00",
        "2020-06-03T00",
        "2020-06-03T12",
    ]


def test_period_and_missing_days():
    ds = uniform_ds()
    region = cr.credible_region(ds["states"])
    lon, lat = cr._Grid(ds).centres()
    track = pd.DataFrame({"longitude": lon[:6], "latitude": lat[:6]}, index=TIMES).drop(
        TIMES[3]
    )
    layers = cr.credible_track_layers(ds, region, track, every=1, start=1, end=4)
    times = [f["properties"]["time"][:10] for f in kinds(layers, "step")]
    assert times == ["2020-06-02", "2020-06-03", "2020-06-05"]


def two_collections(tmp_path):
    ds = uniform_ds()
    region = cr.credible_region(ds["states"], mass=0.9)
    track = track_cells(ds, np.arange(len(TIMES)) % ds.sizes["cells"])
    a = cr.credible_track_layers(ds, region, track, every=2, name="A")
    b = cr.credible_track_layers(ds, region, track, every=3, simplify=0.01)
    path = tmp_path / "b.geojson"
    path.write_text(json.dumps(b))
    lon, lat = cr._Grid(ds).centres()
    return a, b, str(path), lon, lat


def test_interactive_map_renders_and_hides_by_collection(tmp_path):
    a, _, path, lon, lat = two_collections(tmp_path)
    one = cv.plot_credible_tracks(a, tiles=None)
    both = cv.plot_credible_tracks(
        {"A": a, "B": path}, release=(lon[0], lat[0]), recapture=(lon[1], lat[1])
    )
    for overlay in (one, both):
        fig = hv.render(overlay, backend="bokeh")
        assert fig.legend[0].click_policy == "hide"
    items = {
        item.label.value: len(item.renderers)
        for item in hv.render(both, backend="bokeh").legend[0].items
    }
    # polygons, line, step dots, labelled dots, date labels
    assert items["A"] == 5 and items["B"] == 5
    assert items["release"] == 1 and items["recapture"] == 1


def glyph_data(fig):
    """The glyph renderers of a figure by glyph type name, with their data."""
    out = {}
    for r in fig.renderers:
        if hasattr(r, "glyph"):
            out.setdefault(type(r.glyph).__name__, []).append(r)
    return out


def test_map_is_projected_to_web_mercator_by_geoviews(tmp_path):
    import cartopy.crs as ccrs

    a, _, _, lon, lat = two_collections(tmp_path)
    steps = pd.DataFrame(
        [f["geometry"]["coordinates"] for f in kinds(a, "step")],
        columns=["lon", "lat"],
    )
    # geoviews does the projection: the elements keep longitude and latitude
    overlay = cv.plot_credible_tracks(a, tiles=None)
    assert all(
        isinstance(e.crs, ccrs.PlateCarree) for e in overlay if hasattr(e, "crs")
    )
    fig = hv.render(overlay, backend="bokeh")
    x0, x1 = fig.x_range.start, fig.x_range.end
    y0, y1 = fig.y_range.start, fig.y_range.end
    xm, ym = ccrs.GOOGLE_MERCATOR.transform_points(
        ccrs.PlateCarree(), steps["lon"].to_numpy(), steps["lat"].to_numpy()
    )[:, :2].T
    # metres, not degrees, and the whole track is inside the view
    assert max(abs(x0), abs(x1), abs(y0), abs(y1)) > 1e5
    assert x0 <= xm.min() and xm.max() <= x1
    assert y0 <= ym.min() and ym.max() <= y1
    # the dots are in Web Mercator metres too
    glyphs = glyph_data(fig)
    dots = max(glyphs["Scatter"], key=lambda r: len(r.data_source.data["lon"]))
    np.testing.assert_allclose(np.sort(dots.data_source.data["lon"]), np.sort(xm))
    np.testing.assert_allclose(np.sort(dots.data_source.data["lat"]), np.sort(ym))
    # date labels sit at their dots, shifted by a few screen pixels
    (labels,) = glyphs["Text"]
    assert labels.glyph.x_offset == cv.LABEL_OFFSET_PIXELS
    assert labels.glyph.y_offset == cv.LABEL_OFFSET_PIXELS
    assert sorted(labels.data_source.data["text"]) == [
        "06/01",
        "06/03",
        "06/05",
        "06/06",
    ]
    # hover fields of the dots
    for field in ("name", "when", "area"):
        assert field in dots.data_source.data
    assert fig.toolbar.active_scroll is not None
    assert not fig.xaxis[0].visible and not fig.yaxis[0].visible


def test_tiles_are_a_browser_side_layer(tmp_path):
    a, *_ = two_collections(tmp_path)
    with_tiles = hv.render(cv.plot_credible_tracks(a), backend="bokeh")
    without = hv.render(cv.plot_credible_tracks(a, tiles=None), backend="bokeh")
    kinds_with = [type(r).__name__ for r in with_tiles.renderers]
    assert kinds_with.count("TileRenderer") == 1
    assert "TileRenderer" not in [type(r).__name__ for r in without.renderers]
    tile = next(r for r in with_tiles.renderers if type(r).__name__ == "TileRenderer")
    assert "{X}" in tile.tile_source.url


def test_regions_keep_their_holes():
    ring = [[0, 50], [4, 50], [4, 54], [0, 54], [0, 50]]
    hole = [[1, 51], [1, 53], [3, 53], [3, 51], [1, 51]]
    layers = {
        "type": "FeatureCollection",
        "properties": {"name": "holes", "mass": 0.9},
        "features": [
            {
                "type": "Feature",
                "properties": {"kind": "region", "label": "06/01", "colour": "#1f2d6b"},
                "geometry": {"type": "Polygon", "coordinates": [ring, hole]},
            },
            {
                "type": "Feature",
                "properties": {
                    "kind": "step",
                    "label": "06/01",
                    "colour": "#1f2d6b",
                    "time": "2020-06-01T00:00:00",
                    "area_km2": 10.0,
                },
                "geometry": {"type": "Point", "coordinates": [2.0, 52.0]},
            },
        ],
    }
    fig = hv.render(cv.plot_credible_tracks(layers, tiles=None), backend="bokeh")
    (poly,) = glyph_data(fig)["MultiPolygons"]
    (polygon,) = poly.data_source.data["xs"][0]
    # one exterior ring and one hole, in metres
    assert len(polygon) == 2
    assert all(np.abs(ring).max() > 1e5 for ring in polygon)


def test_region_of_mixed_levels_has_no_slivers():
    # a level-9 cell split into three level-10 cells and four level-11 cells, with its
    # level-9 neighbours: the edges of the levels do not meet exactly
    import healpix_geo.nested as hn
    import xarray as xr

    p = int(
        hn.lonlat_to_healpix(np.array([3.5]), np.array([51.5]), 9, ellipsoid="WGS84")[0]
    )
    ring = hn.kth_neighbourhood(np.array([p], dtype="uint64"), 9, 1)
    ring = [int(c) for c in np.unique(ring) if c != p]
    ids = [4 * p, 4 * p + 1, 4 * p + 2] + [16 * p + 12 + k for k in range(4)] + ring
    levels = [10] * 3 + [11] * 4 + [9] * len(ring)
    zuniq = np.sort(hn.to_zuniq(np.array(ids, dtype="uint64"), np.array(levels)))
    ds = xr.Dataset(
        coords={
            "time": TIMES[:1],
            "zuniq": ("cells", zuniq, {"ellipsoid": "WGS84"}),
        }
    )
    grid = cr._Grid(ds)
    shape = cr._shapes_of(grid, np.ones((1, grid.size), dtype=bool), [0])[0]
    assert shape.geom_type == "Polygon"
    assert len(shape.interiors) == 0
    cells = sum(Polygon(v).area for v in grid.vertices(np.arange(grid.size)))
    assert shape.area == pytest.approx(cells, rel=1e-3)
