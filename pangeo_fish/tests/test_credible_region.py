"""Credible regions: synthetic grids only."""

import healpix_geo.nested
import matplotlib
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from pangeo_fish import credible_region as cr
from pangeo_fish import helpers

matplotlib.use("Agg")

TIMES = pd.date_range("2020-06-01", periods=6, freq="D")


def mixed_ds(states=None):
    # four level-3 leaves (children of level-2 cell 0), then level-2 cells 1 to 3
    ids = np.array([0, 1, 2, 3, 1, 2, 3], dtype="uint64")
    levels = np.array([3, 3, 3, 3, 2, 2, 2])
    zuniq = healpix_geo.nested.to_zuniq(ids, levels)
    order = np.argsort(zuniq)
    rng = np.random.default_rng(0)
    if states is None:
        states = rng.random((len(TIMES), 7))
        states /= states.sum(axis=1, keepdims=True)
    ds = xr.Dataset(
        {"states": (("time", "cells"), states)},
        coords={
            "time": TIMES[: len(states)],
            "zuniq": ("cells", zuniq[order], {"ellipsoid": "WGS84"}),
        },
    )
    return ds, order


def uniform_ds(n=12, level=4):
    ids = np.arange(100, 100 + n, dtype="uint64")
    rng = np.random.default_rng(1)
    states = rng.random((len(TIMES), n))
    states /= states.sum(axis=1, keepdims=True)
    return xr.Dataset(
        {"states": (("time", "cells"), states)},
        coords={
            "time": TIMES,
            "cell_ids": (
                "cells",
                ids,
                {"level": level, "indexing_scheme": "nested", "ellipsoid": "WGS84"},
            ),
        },
    )


def check_density_prefix(states, density, region, mass):
    for t in range(states.shape[0]):
        member = np.where(region[t])[0]
        assert states[t, member].sum() >= mass - 1e-12
        lowest = member[np.argmin(density[t, member])]
        rest = states[t, member].sum() - states[t, lowest]
        assert rest < mass
        # nothing outside has a higher density than something inside
        outside = np.where(~region[t] & (states[t] > 0))[0]
        if outside.size:
            assert density[t, outside].max() <= density[t, member].min() + 1e-15


@pytest.mark.parametrize("mass", [0.5, 0.8, 0.95, 1.0])
def test_mixed_region_reaches_mass_in_density_order(mass):
    ds, _ = mixed_ds()
    area = cr.cell_areas_km2(ds)
    assert area.shape == (7,) and area.max() / area.min() == pytest.approx(4, rel=0.05)
    out = cr.credible_region(ds["states"], mass=mass, area=area)
    s = ds["states"].values
    check_density_prefix(s, s / area, out["region"].values, mass)
    assert (out["mass"].values >= mass - 1e-12).all()
    assert (out["n_cells"].values == out["region"].values.sum(axis=1)).all()
    np.testing.assert_allclose(
        out["area_km2"].values, (out["region"].values * area).sum(axis=1)
    )


def test_order_is_by_density_not_by_mass():
    # in the order of the leaves of the dataset: 4 small, 3 big (about 4 times larger)
    small = np.array([0.15, 0.15, 0.10, 0.10])
    big = np.array([0.30, 0.10, 0.10])
    ds, order = mixed_ds(np.concatenate([small, big])[None, :])
    levels = np.array([3, 3, 3, 3, 2, 2, 2])[order]
    # states of the dataset are in zuniq order: put the values on the right leaves
    values = np.empty(7)
    values[order] = np.concatenate([small, big])
    ds["states"] = (("time", "cells"), values[None, :])
    area = cr.cell_areas_km2(ds)
    out = cr.credible_region(ds["states"], mass=0.44, area=area)
    region = out["region"].values[0]
    assert (levels[region] == 3).all() and region.sum() == 4  # four small leaves
    # the largest mass is the big leaf with 0.30: it is not in the region
    assert not region[np.argmax(ds["states"].values[0])]
    # ordered by mass, two cells would have been enough
    by_mass = cr.credible_region(ds["states"], mass=0.44)
    assert by_mass["n_cells"].item() == 2
    assert "area_km2" not in by_mass


def test_uniform_grid_orders_by_probability():
    ds = uniform_ds()
    out = cr.credible_region(ds["states"], mass=0.7)
    s = ds["states"].values
    check_density_prefix(s, s, out["region"].values, 0.7)
    area = cr.cell_areas_km2(ds)
    assert isinstance(area, float) and area > 0
    same = cr.credible_region(ds["states"], mass=0.7, area=area)
    assert (same["region"].values == out["region"].values).all()
    np.testing.assert_allclose(same["area_km2"], out["n_cells"] * area)


def test_water_area_uses_wet_fraction():
    ds, _ = mixed_ds()
    ds["wet_fraction"] = ("cells", np.linspace(0.2, 1.0, 7))
    full = cr.cell_areas_km2(ds, water=False)
    water = cr.cell_areas_km2(ds)  # default: water area
    np.testing.assert_allclose(water, full * ds["wet_fraction"].values)


def test_zero_water_area():
    area = np.array([0.0, 1.0, 2.0])
    out = cr.credible_region(np.array([[0.0, 0.5, 0.5]]), mass=0.9, area=area)
    assert out["region"].values.tolist() == [[False, True, True]]
    with pytest.raises(ValueError, match="zero area"):
        cr.credible_region(np.array([[0.2, 0.4, 0.4]]), area=area)


def test_nan_ties_and_empty_steps():
    s = np.array(
        [
            [np.nan, 0.5, 0.5, 0.0],
            [0.25, 0.25, 0.25, 0.25],
            [0.0, 0.0, 0.0, 0.0],
        ]
    )
    out = cr.credible_region(s, mass=0.5)
    r = out["region"].values
    assert r[0].tolist() == [False, True, False, False]  # ties: array order, nan = 0
    assert r[1].sum() == 2
    assert not r[2].any() and np.isnan(out["mass"].values[2])
    assert out["mass"].values[0] == pytest.approx(0.5)
    # a sum that is not one is normalised
    assert cr.credible_region(s * 3, mass=0.5)["n_cells"].values.tolist() == [1, 2, 0]


def test_credible_region_errors():
    s = np.full((2, 4), 0.25)
    with pytest.raises(ValueError, match="mass"):
        cr.credible_region(s, mass=0)
    with pytest.raises(ValueError, match="mass"):
        cr.credible_region(s, mass=1.5)
    with pytest.raises(ValueError, match="negative"):
        cr.credible_region(-s)
    with pytest.raises(ValueError, match="area"):
        cr.credible_region(s, area=[1, 1, 0, 1])
    with pytest.raises(ValueError, match="time, cells"):
        cr.credible_region(s[0])


def test_keeps_coordinates():
    ds, _ = mixed_ds()
    out = cr.credible_region(ds["states"])
    assert (out["time"].values == ds["time"].values).all()
    assert (out["zuniq"].values == ds["zuniq"].values).all()


def test_label_groups_merge_consecutive_days_at_one_point():
    lon = np.array([1.0, 1.001, 1.002, 2.0, 2.0, 1.0])
    lat = np.zeros(6)
    shown = [0, 1, 2, 3, 4, 5]
    groups = cr._label_groups(lon, lat, shown)
    assert groups == [[0, 1, 2], [3, 4], [5]]  # day 5 returns to the first point
    assert [cr._day_label(TIMES, g) for g in groups] == [
        "06/01-06/03",
        "06/04-06/05",
        "06/06",
    ]
    # Intervening positions agree in the first case and break the run in the second.
    assert cr._label_groups(lon, lat, [0, 2, 4]) == [[0, 2], [4]]
    assert cr._label_groups(lon, lat, [0, 2, 5]) == [[0, 2], [5]]


def track_cells(ds, cells):
    onehot = np.zeros(ds["states"].shape)
    onehot[np.arange(len(cells)), cells] = 1.0
    return xr.DataArray(onehot, dims=("time", "cells"))


@pytest.mark.parametrize("grid", ["mixed", "uniform"])
def test_table_counts_track_inside_region(grid):
    ds = mixed_ds()[0] if grid == "mixed" else uniform_ds()
    n = ds.sizes["cells"]
    region = cr.credible_region(ds["states"], mass=0.6, area=cr.cell_areas_km2(ds))
    mask = region["region"].values
    # the track is in the region on days 0, 2, 4 and outside on days 1, 3, 5
    cells = []
    for t in range(len(TIMES)):
        inside = np.where(mask[t])[0]
        outside = np.where(~mask[t])[0]
        assert outside.size
        cells.append(inside[0] if t % 2 == 0 else outside[0])
    track = track_cells(ds, cells)
    table = helpers.credible_region_table(ds, region, track)
    assert table["track_in_region"].tolist() == [True, False] * 3
    assert table["track_in_region"].sum() == 3
    assert list(table.index) == list(TIMES)
    assert n == mask.shape[1]
    # the same track given as longitudes and latitudes
    grid_ = cr._Grid(ds)
    clon, clat = grid_.centres()
    cells = np.asarray(cells)
    by_position = helpers.credible_region_table(ds, region, (clon[cells], clat[cells]))
    assert by_position["track_in_region"].tolist() == table["track_in_region"].tolist()
    frame = pd.DataFrame(
        {"longitude": clon[cells], "latitude": clat[cells]}, index=TIMES
    )
    by_frame = cr.credible_region_table(ds, region, frame)
    assert by_frame["track_in_region"].sum() == 3


def test_locate_is_inverse_of_centres():
    for ds in (mixed_ds()[0], uniform_ds()):
        grid = cr._Grid(ds)
        lon, lat = grid.centres()
        assert (grid.locate(lon, lat) == np.arange(grid.size)).all()
        assert grid.locate([np.nan, 0.0], [0.0, -89.9]).tolist()[0] == -1


def test_vertices_follow_the_recorded_ellipsoid():
    ds, _ = mixed_ds()
    wgs = cr._Grid(ds).vertices([0])
    ds["zuniq"].attrs["ellipsoid"] = "sphere"
    sphere = cr._Grid(ds).vertices([0])
    assert wgs.shape == (1, 4, 2) and not np.allclose(wgs, sphere)


@pytest.mark.parametrize("grid", ["mixed", "uniform"])
def test_plots_smoke(grid):
    import matplotlib.pyplot as plt

    ds = mixed_ds()[0] if grid == "mixed" else uniform_ds()
    region = helpers.credible_region(ds["states"], mass=0.9)
    cells = np.arange(len(TIMES)) % ds.sizes["cells"]
    track = track_cells(ds, cells)
    lon, lat = cr._Grid(ds).centres()
    kw = dict(release=(lon[0], lat[0]), recapture=(lon[-1], lat[-1]))
    figs = [
        helpers.plot_credible_track(ds, region, track, every=2, **kw),
        helpers.plot_credible_track(
            ds, region, track, every=1, start="2020-06-03", end=5, **kw
        ),
        helpers.plot_credible_track(
            ds, region, track, every=3, colour_from="2020-06-04"
        ),
        helpers.plot_credible_sheet(ds, region, track, ncol=3, **kw),
    ]
    assert all(len(f.axes) >= 1 for f in figs)
    assert len(figs[3].axes) == 6
    for f in figs:
        plt.close(f)


def test_coastline_argument_and_land_leaves():
    import matplotlib.pyplot as plt
    from shapely.geometry import LineString, box

    ds, _ = mixed_ds()
    ds["mask"] = ("cells", np.array([True] * 5 + [False] * 2))
    region = cr.credible_region(ds["states"])
    track = track_cells(ds, np.zeros(len(TIMES), dtype=int))
    lon, lat = cr._Grid(ds).centres()
    land = box(lon.min(), lat.min(), lon.mean(), lat.mean())
    for coast in (
        None,
        land,
        [land, LineString([(0, 0), (1, 1)])],
        [np.array([[0, 0], [1, 1.0]])],
    ):
        fig = cr.plot_credible_track(ds, region, track, coastline=coast)
        plt.close(fig)


def test_one_hot_track_with_missing_days():
    import matplotlib.pyplot as plt

    ds, _ = mixed_ds()
    region = cr.credible_region(ds["states"])
    track = track_cells(ds, np.zeros(len(TIMES), dtype=int)).copy()
    track[2] = 0.0  # no cell
    track[4] = np.nan
    table = cr.credible_region_table(ds, region, track)
    assert table["track_valid"].tolist() == [True, True, False, True, False, True]
    assert table["longitude"].isna().tolist() == [
        False,
        False,
        True,
        False,
        True,
        False,
    ]
    assert not table["track_in_region"].iloc[[2, 4]].any()
    # (cells, time) is read as (time, cells)
    flipped = cr.credible_region_table(ds, region, track.transpose("cells", "time"))
    assert flipped["track_valid"].tolist() == table["track_valid"].tolist()
    plt.close(cr.plot_credible_track(ds, region, track, every=1))
    plt.close(cr.plot_credible_sheet(ds, region, track, ncol=3))
    # a plain boolean array is a region too
    plt.close(cr.plot_credible_sheet(ds, region["region"].values, track, ncol=3))
    # a list is a (lon, lat) pair
    lon, lat = cr._Grid(ds).centres()
    pair = cr.credible_region_table(ds, region, [[lon[0]] * 6, [lat[0]] * 6])
    assert pair["track_valid"].all()
    with pytest.raises(ValueError, match="neither"):
        cr._Grid(xr.Dataset())


def test_colours_follow_dates():
    n = 10
    zoom = cr._colours(n, 4, None, 9)
    overview = cr._colours(n, 0, 4, 9)
    assert zoom[4:] == overview[4:]  # same date, same colour
    from matplotlib.colors import to_rgba

    assert zoom[4] == pytest.approx(to_rgba(cr.NAVY))
    assert zoom[9] == pytest.approx(to_rgba(cr.ORANGE))
    assert overview[0] == pytest.approx(to_rgba(cr.LIGHT_BLUE))
    # a zoom that ends before the last day: the overview needs colour_to
    zoom = cr._colours(10, 3, None, 6)
    assert cr._colours(10, 0, 3, 9)[5] != zoom[5]
    overview = cr._colours(10, 0, 3, 9, 6)
    assert overview[3:7] == zoom[3:7]
    assert overview[6] == pytest.approx(to_rgba(cr.ORANGE))


def test_plot_colour_to_matches_the_zoom():
    import matplotlib.pyplot as plt

    ds, _ = mixed_ds()
    region = cr.credible_region(ds["states"])
    track = track_cells(ds, np.arange(6) % 7)
    fig = cr.plot_credible_track(
        ds, region, track, every=1, colour_from=2, colour_to="2020-06-05"
    )
    plt.close(fig)


def test_table_keeps_missing_track_dates():
    ds = uniform_ds(n=1)
    region = cr.credible_region(ds["states"])
    lon, lat = cr._Grid(ds).centres()
    frame = pd.DataFrame({"longitude": lon, "latitude": lat}, index=TIMES[1:2])
    table = cr.credible_region_table(ds, region, frame)
    assert table["longitude"].notna().tolist() == [
        False,
        True,
        False,
        False,
        False,
        False,
    ]
    assert table["track_in_region"].tolist() == [
        False,
        True,
        False,
        False,
        False,
        False,
    ]


def test_track_map_keeps_hole_in_credible_region():
    import matplotlib.pyplot as plt
    from shapely.geometry import LinearRing

    level = 8
    cell = healpix_geo.nested.lonlat_to_healpix(3, 50, level, ellipsoid="WGS84")
    neighbours = healpix_geo.nested.neighbours(cell, level)[0].astype("uint64")
    ds = xr.Dataset(
        coords={
            "time": TIMES[:1],
            "cell_ids": (
                "cells",
                np.concatenate([cell, neighbours]),
                {"level": level, "indexing_scheme": "nested", "ellipsoid": "WGS84"},
            ),
        }
    )
    mask = np.array([[False] + [True] * 8])
    track = healpix_geo.nested.healpix_to_lonlat(cell, level, ellipsoid="WGS84")
    fig = cr.plot_credible_track(ds, mask, track)
    try:
        (patch,) = fig.axes[0].patches
        exterior, interior = patch.get_path().to_polygons()
        assert LinearRing(exterior).is_ccw
        assert not LinearRing(interior).is_ccw
    finally:
        plt.close(fig)


def test_credible_sheet_includes_track_outside_region():
    import matplotlib.pyplot as plt

    ds = uniform_ds(n=1)
    region = cr.credible_region(ds["states"])
    lon, lat = cr._Grid(ds).centres()
    track = (np.full(len(TIMES), lon.item() + 10), np.full(len(TIMES), lat.item() + 5))
    fig = cr.plot_credible_sheet(ds, region, track)
    try:
        for index, ax in enumerate(fig.axes[: len(TIMES)]):
            assert ax.get_xlim()[0] < track[0][index] < ax.get_xlim()[1]
            assert ax.get_ylim()[0] < track[1][index] < ax.get_ylim()[1]
    finally:
        plt.close(fig)


def walk_ds(ndays, ncells=12, level=4):
    """A one-level grid with ``ndays`` days; the probability moves along the cells."""
    ids = np.arange(100, 100 + ncells, dtype="uint64")
    times = pd.date_range("2020-01-01", periods=ndays, freq="D")
    centre = np.linspace(0, ncells - 1, ndays)
    states = np.exp(-0.5 * ((np.arange(ncells)[None, :] - centre[:, None]) / 1.5) ** 2)
    states /= states.sum(axis=1, keepdims=True)
    ds = xr.Dataset(
        {"states": (("time", "cells"), states)},
        coords={
            "time": times,
            "cell_ids": (
                "cells",
                ids,
                {"level": level, "indexing_scheme": "nested", "ellipsoid": "WGS84"},
            ),
        },
    )
    return ds, track_cells(ds, states.argmax(axis=1))


def texts_of(fig):
    ax = fig.axes[0]
    return [t.get_text() for t in ax.texts]


@pytest.mark.parametrize("ndays", [3, 200])
def test_automatic_layout_track_and_sheet(ndays):
    import matplotlib.pyplot as plt

    ds, track = walk_ds(ndays)
    region = cr.credible_region(ds["states"])
    fig = cr.plot_credible_track(ds, region, track)
    labels = texts_of(fig)
    assert 1 <= len(labels) <= 21
    assert labels[0].startswith("01/01")  # first and last day are labelled
    if ndays > 3:
        assert any(
            f"{pd.Timestamp('2020-01-01') + pd.Timedelta(days=ndays - 1):%m/%d}" in t
            for t in labels
        )
    # the extent covers all the clouds and the track
    grid = cr._Grid(ds)
    verts = grid.vertices(np.where(region["region"].values.any(axis=0))[0])
    ax = fig.axes[0]
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    assert x0 <= verts[..., 0].min() and verts[..., 0].max() <= x1
    assert y0 <= verts[..., 1].min() and verts[..., 1].max() <= y1
    assert len(fig.axes) == 2  # map and date colour bar
    ticks = fig.axes[1].get_yticks()
    assert 2 <= len(ticks) <= 6
    plt.close(fig)

    sheet = cr.plot_credible_sheet(ds, region, track)
    panels = [a for a in sheet.axes if a.axison]
    assert len(panels) == ndays
    assert len(sheet.axes) < ndays + 8  # no more than one row of spare panels
    sx0, sx1 = panels[0].get_xlim()
    assert sx0 <= verts[..., 0].min() and verts[..., 0].max() <= sx1
    plt.close(sheet)


def test_automatic_every_is_bounded_and_explicit_values_are_kept():
    import matplotlib.pyplot as plt

    assert cr._auto_every(3, 10) == 1
    assert cr._auto_every(200, 10) == 30
    for n in (2, 10, 50, 365, 2000):
        for target in (3, 10, 20):
            every = cr._auto_every(n, target)
            assert len(range(0, n, every)) <= target
    ds, track = walk_ds(40)
    region = cr.credible_region(ds["states"])
    fig = cr.plot_credible_track(ds, region, track, every=4)
    assert len(texts_of(fig)) <= 11  # 10 regular days, the last one is day 39
    plt.close(fig)
    fig = cr.plot_credible_track(ds, region, track, max_labels=3)
    assert len(texts_of(fig)) <= 4
    plt.close(fig)
    fig = cr.plot_credible_track(ds, region, track, colourbar=False)
    assert len(fig.axes) == 1
    plt.close(fig)


def crossing_ds(lon0, level=4):
    """A small one-level grid around the meridian ``lon0`` (20 by 10 degrees)."""
    lon, lat = np.meshgrid(
        np.arange(lon0 - 10.0, lon0 + 10.5, 1.0), np.arange(45.0, 55.5, 1.0)
    )
    ids = np.unique(
        np.asarray(
            healpix_geo.nested.lonlat_to_healpix(
                lon.ravel(), lat.ravel(), level, ellipsoid="WGS84"
            ),
            dtype="uint64",
        )
    )
    rng = np.random.default_rng(2)
    states = rng.random((len(TIMES), ids.size))
    states /= states.sum(axis=1, keepdims=True)
    return xr.Dataset(
        {"states": (("time", "cells"), states)},
        coords={
            "time": TIMES,
            "cell_ids": (
                "cells",
                ids,
                {"level": level, "indexing_scheme": "nested", "ellipsoid": "WGS84"},
            ),
        },
    )


def test_longitude_range_of_the_map():
    assert cr._lon_centre([3.0, 4.0, 5.0]) == 0.0  # -180..180
    assert cr._lon_centre([200.0, 250.0]) == 0.0
    assert cr._lon_centre([-160.0, -110.0]) == 0.0
    assert cr._lon_centre([137.0, 170.0, 191.0]) == 180.0  # 0..360
    assert cr._lon_centre([170.0, -169.0]) == 180.0
    assert cr._lon_centre([355.0, 5.0]) == 0.0
    assert cr._lon_centre([42.0]) == 0.0
    assert cr._lon_centre([]) == 0.0
    # both meridians crossed: cut in the widest stretch without a cell (200 to 330)
    centre = cr._lon_centre([-30.0, 0.0, 100.0, 200.0])
    assert centre == pytest.approx(85.0)
    wrapped = cr._wrap([-30.0, 0.0, 100.0, 200.0, 330.0], centre)
    assert np.allclose(wrapped, [-30.0, 0.0, 100.0, 200.0, -30.0])
    assert np.allclose(cr._wrap([-179.0, 181.0, 170.0], 180.0), [181.0, 181.0, 170.0])


@pytest.mark.parametrize("lon0", [180.0, 0.0])
def test_cells_across_a_meridian_are_drawn_in_one_piece(lon0):
    ds = crossing_ds(lon0)
    grid = cr._Grid(ds)
    assert grid.lon_centre == lon0
    vertices = grid.vertices(np.arange(grid.size))
    # no cell is torn: its corners stay within a few degrees of each other
    assert np.ptp(vertices[..., 0], axis=1).max() < 15.0
    assert vertices[..., 0].min() > lon0 - 25.0
    assert vertices[..., 0].max() < lon0 + 25.0
    assert (grid.locate(*grid.centres()) == np.arange(grid.size)).all()


def test_table_across_the_antimeridian():
    ds = crossing_ds(180.0)
    region = cr.credible_region(ds["states"], mass=0.6)
    mask = region["region"].values
    clon, clat = cr._Grid(ds).centres()
    east = np.mod(clon, 360.0) > 180.0
    cells, expected = [], []
    for t in range(len(TIMES)):  # both sides of the line, inside and outside
        side = east if t % 2 == 0 else ~east
        inside = t % 3 != 0
        cells.append(np.where((mask[t] == inside) & side)[0][0])
        expected.append(inside)
    cells = np.asarray(cells)
    on_cells = cr.credible_region_table(ds, region, track_cells(ds, cells))
    assert on_cells["track_in_region"].tolist() == expected
    lon360 = np.mod(clon[cells], 360.0)
    lon180 = np.mod(clon[cells] + 180.0, 360.0) - 180.0
    assert (lon180 < 0).any() and (lon180 > 0).any()
    for lon in (lon360, lon180):
        table = cr.credible_region_table(ds, region, (lon, clat[cells]))
        assert table["track_in_region"].tolist() == expected
        assert np.allclose(table["longitude"], lon)  # as given
        frame = pd.DataFrame({"longitude": lon, "latitude": clat[cells]}, index=TIMES)
        by_frame = cr.credible_region_table(ds, region, frame)
        assert by_frame["track_in_region"].tolist() == expected


@pytest.mark.parametrize("lon0", [180.0, 0.0])
@pytest.mark.parametrize("convention", ["180", "360"])
def test_maps_across_a_meridian_stay_narrow(lon0, convention):
    import matplotlib.pyplot as plt

    ds = crossing_ds(lon0)
    region = cr.credible_region(ds["states"], mass=0.9)
    clon, clat = cr._Grid(ds).centres()
    order = np.argsort(cr._wrap(clon, lon0))
    # a track from the west end of the grid to its east end, over the meridian
    cells = order[np.linspace(0, order.size - 1, len(TIMES)).astype(int)]
    lon = np.mod(clon[cells], 360.0)
    if convention == "180":
        lon = np.mod(lon + 180.0, 360.0) - 180.0
    if (lon0, convention) in ((180.0, "180"), (0.0, "360")):
        assert np.ptp(lon) > 300.0  # the track jumps in this convention
    track = pd.DataFrame({"longitude": lon, "latitude": clat[cells]}, index=TIMES)
    kw = dict(
        release=(lon[0], clat[cells[0]]),
        recapture=(lon[-1], clat[cells[-1]]),
        coastline=[np.array([[lon0 - 5.0, 46.0], [lon0 + 5.0, 54.0]])],
    )
    figs = [
        cr.plot_credible_track(ds, region, track, every=1, **kw),
        cr.plot_credible_track(ds, region, track, **kw),
        cr.plot_credible_track(ds, region, track, every=2, start=1, end=4, **kw),
        cr.plot_credible_sheet(ds, region, track, **kw),
    ]
    for fig in figs:
        for ax in fig.axes:
            if not ax.has_data() or ax.get_label() == "<colorbar>":
                continue
            x0, x1 = ax.get_xlim()
            assert x1 - x0 < 45.0
            assert lon0 - 30.0 < x0 < x1 < lon0 + 30.0
            for line in ax.lines:  # track point, release and recapture are in view
                xs = np.asarray(line.get_xdata(), dtype="float64")
                assert ((xs > x0) & (xs < x1)).all()
    # the line of the track has no step across the map
    main = figs[0].axes[0]
    segments = [
        seg
        for coll in main.collections
        if hasattr(coll, "get_segments")
        for seg in coll.get_segments()
    ]
    assert segments
    assert max(np.ptp(np.asarray(seg)[:, 0]) for seg in segments) < 15.0
    for fig in figs:
        plt.close(fig)
