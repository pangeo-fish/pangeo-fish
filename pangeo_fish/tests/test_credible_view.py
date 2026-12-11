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


def test_interactive_map_renders_and_hides_by_collection(tmp_path):
    ds = uniform_ds()
    region = cr.credible_region(ds["states"], mass=0.9)
    track = track_cells(ds, np.arange(len(TIMES)) % ds.sizes["cells"])
    a = cr.credible_track_layers(ds, region, track, every=2, name="A")
    b = cr.credible_track_layers(ds, region, track, every=3, simplify=0.01)
    path = tmp_path / "b.geojson"
    path.write_text(json.dumps(b))
    lon, lat = cr._Grid(ds).centres()
    one = cv.plot_credible_tracks(a, tiles=None)
    both = cv.plot_credible_tracks(
        {"A": a, "B": str(path)}, release=(lon[0], lat[0]), recapture=(lon[1], lat[1])
    )
    for overlay in (one, both):
        fig = hv.render(overlay)
        assert fig.legend[0].click_policy == "hide"
    items = {
        item.label.value: len(item.renderers)
        for item in hv.render(both).legend[0].items
    }
    # polygons, line, step dots, labelled dots, date labels
    assert items["A"] == 5 and items["B"] == 5
    assert items["release"] == 1 and items["recapture"] == 1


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
