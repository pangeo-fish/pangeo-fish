"""``check_boundary_mass``: probability mass at the open edge of the domain.

Synthetic states on a uniform HEALPix patch and on a mixed-level leaf set, both with
a sea in the west and a coast in the middle. The references are numpy and
``healpix_geo`` calls, never the helpers of the module.
"""

import warnings

import healpix_geo.nested
import healpix_geo.zuniq
import numpy as np
import pandas as pd
import pytest
import shapely
import xarray as xr

from pangeo_fish.diagnostics import check_boundary_mass
from pangeo_fish.leaf_grid import build_leaf_set

TIMES = pd.date_range("2022-06-13", periods=4)
LEVEL, PARENT_LEVEL, PARENT = 9, 3, 300


def uniform_grid():
    """Level-9 cells under one level-3 cell; sea in the west half, land east."""
    factor = 4 ** (LEVEL - PARENT_LEVEL)
    ids = np.arange(PARENT * factor, (PARENT + 1) * factor, dtype="int64")
    lon, lat = healpix_geo.nested.healpix_to_lonlat(
        ids.astype("uint64"), LEVEL, ellipsoid="WGS84"
    )
    ds = xr.Dataset(
        {"mask": ("cells", lon < np.median(lon))},
        coords={"cell_ids": ("cells", ids), "longitude": ("cells", lon)},
    )
    ds["cell_ids"].attrs.update(
        grid_name="healpix", level=LEVEL, indexing_scheme="nested", ellipsoid="WGS84"
    )
    return ds


def neighbour_flags(ds):
    """Reference: per cell, a neighbour is missing / a neighbour is land."""
    ids = ds["cell_ids"].values
    around = healpix_geo.nested.neighbours(ids.astype("uint64"), LEVEL).astype("int64")
    position = {int(i): k for k, i in enumerate(ids)}
    mask = ds["mask"].values
    missing = np.array([[int(c) not in position for c in row] for row in around])
    land = np.array(
        [
            [int(c) in position and not mask[position[int(c)]] for c in row]
            for row in around
        ]
    )
    return missing.any(axis=1), land.any(axis=1)


def states_on(weights, dask=False):
    """States with the weights of one time step, repeated (each time sums to 1)."""
    weights = np.asarray(weights, dtype="float64")
    weights = weights / weights.sum()
    data = np.tile(weights, (TIMES.size, 1))
    da = xr.DataArray(data, dims=("time", "cells"), coords={"time": TIMES})
    return da.chunk({"time": 2, "cells": 50}) if dask else da


@pytest.fixture(scope="module")
def uniform():
    ds = uniform_grid()
    edge, coast = neighbour_flags(ds)
    water = ds["mask"].values
    return ds, water & edge, water & coast & ~edge


def test_mass_at_the_open_edge_is_flagged(uniform):
    ds, edge, coast = uniform
    assert edge.sum() > 0 and coast.sum() > 0
    with pytest.warns(UserWarning, match="open edge"):
        report = check_boundary_mass(states_on(edge), ds)
    assert bool(report["flagged"])
    assert float(report["max_edge_mass"]) == pytest.approx(1.0)
    assert int(report["n_edge_cells"]) == edge.sum()
    assert report.attrs["separated"] is True
    assert float(report["edge_area_share"]) == pytest.approx(
        edge.sum() / ds["mask"].values.sum()
    )


def test_mass_at_the_coast_only_is_not_flagged(uniform):
    ds, edge, coast = uniform
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        report = check_boundary_mass(states_on(coast), ds)
    assert not bool(report["flagged"])
    assert float(report["max_edge_mass"]) == 0.0


def test_spread_mass_is_not_flagged(uniform):
    ds, edge, _ = uniform
    water = ds["mask"].values
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        report = check_boundary_mass(states_on(water), ds)
    assert not bool(report["flagged"])
    assert float(report["max_edge_mass"]) == pytest.approx(
        float(report["edge_area_share"])
    )


def test_a_band_that_is_most_of_the_domain_is_not_flagged_by_itself(uniform):
    """Mass spread over the water: a wide band holds its share of the area only."""
    ds, _, _ = uniform
    water = ds["mask"].values
    report = check_boundary_mass(states_on(water), ds, width=40, warn=False)
    assert float(report["edge_area_share"]) > 0.9
    assert not bool(report["flagged"])


def test_width_adds_rings(uniform):
    ds, edge, _ = uniform
    one = check_boundary_mass(states_on(edge), ds, width=1, warn=False)
    three = check_boundary_mass(states_on(edge), ds, width=3, warn=False)
    assert int(three["n_edge_cells"]) > int(one["n_edge_cells"])


def test_time_of_the_maximum(uniform):
    ds, edge, _ = uniform
    water = ds["mask"].values.astype(float)
    data = states_on(water).values.copy()
    data[2] = edge / edge.sum()
    states = xr.DataArray(data, dims=("time", "cells"), coords={"time": TIMES})
    report = check_boundary_mass(states, ds, warn=False)
    assert report["max_edge_mass_time"].values == TIMES[2].to_datetime64()
    assert float(report["edge_mass"].sel(time=TIMES[2])) == pytest.approx(1.0)


def test_dask_chunked_states_give_the_same_result(uniform):
    ds, edge, _ = uniform
    lazy = states_on(edge, dask=True)
    assert lazy.chunks is not None
    a = check_boundary_mass(states_on(edge), ds, warn=False)
    b = check_boundary_mass(lazy, ds, warn=False)
    xr.testing.assert_identical(a, b)


def test_a_dataset_of_states_carries_its_grid(uniform):
    ds, edge, _ = uniform
    run = ds.assign(states=states_on(edge))
    report = check_boundary_mass(run, warn=False)
    assert bool(report["flagged"])


def test_errors(uniform):
    ds, edge, _ = uniform
    with pytest.raises(ValueError, match="width"):
        check_boundary_mass(states_on(edge), ds, width=0)
    with pytest.raises(ValueError, match="cells"):
        check_boundary_mass(states_on(edge[:-1]), ds)
    with pytest.raises(ValueError, match="zuniq"):
        check_boundary_mass(states_on(edge), ds.drop_vars("cell_ids"))


def test_one_hot_integer_states(uniform):
    ds, edge, _ = uniform
    weights = np.zeros(edge.size, dtype="int64")
    weights[np.flatnonzero(edge)[0]] = 1
    states = states_on(weights).astype("int64")
    report = check_boundary_mass(states, ds, warn=False)
    assert float(report["max_edge_mass"]) == 1.0


def test_full_sky_has_no_open_edges():
    level = 1
    ids = np.arange(12 * 4**level, dtype="uint64")
    grid = xr.Dataset(coords={"cell_ids": ("cells", ids, {"level": level})})
    neighbours = healpix_geo.nested.neighbours(ids, level)
    # HEALPix has vertices with only three touching cells, hence seven
    # actual neighbours for some cells. They are still surrounded on this grid.
    weights = (neighbours < 0).any(axis=1)
    report = check_boundary_mass(states_on(weights), grid, warn=False)
    assert int(report["n_edge_cells"]) == 0
    assert float(report["max_edge_mass"]) == 0.0


def test_ring_and_nested_grids_have_the_same_edges(uniform):
    ds, edge, _ = uniform
    nested = ds["cell_ids"]
    ring = ds.assign_coords(
        cell_ids=(
            "cells",
            healpix_geo.nested.to_ring(nested.values.astype("uint64"), LEVEL),
        )
    )
    ring["cell_ids"].attrs = nested.attrs | {"indexing_scheme": "ring"}
    states = states_on(edge)
    expected = check_boundary_mass(states, ds, warn=False)
    actual = check_boundary_mass(states, ring, warn=False)
    xr.testing.assert_identical(actual, expected)


def test_uniform_grid_must_match_states_by_cell_id(uniform):
    ds, edge, _ = uniform
    states = states_on(edge).assign_coords(cell_ids=ds["cell_ids"])
    with pytest.raises(ValueError, match="same|match"):
        check_boundary_mass(states, ds.isel(cells=slice(None, None, -1)))


def test_uniform_grid_without_mask_must_match_states_size(uniform):
    ds, edge, _ = uniform
    with pytest.raises(ValueError, match="cells"):
        check_boundary_mass(states_on(edge[:-1]), ds.drop_vars("mask"))


def test_all_land_has_no_water_area(uniform):
    ds, edge, _ = uniform
    dry = ds.assign(mask=xr.zeros_like(ds["mask"]))
    with pytest.raises(ValueError, match="water"):
        check_boundary_mass(states_on(edge), dry)


# --- mixed-level leaf sets -------------------------------------------------------

BBOX = (2.9, 51.0, 3.5, 51.5)
STUDY = shapely.box(3.0, 51.1, 3.4, 51.4)
COAST_LON = 3.2
MIXED = dict(min_level=10, max_level=12, penalty=1e2)


def depth():
    ids, _, _ = healpix_geo.nested.zone_coverage(BBOX, 12, ellipsoid="WGS84")
    lon, lat = healpix_geo.nested.healpix_to_lonlat(ids, 12, ellipsoid="WGS84")
    values = np.where(lon < COAST_LON, 5 + 300 * (COAST_LON - lon), np.nan)
    return xr.DataArray(
        values,
        dims="cells",
        coords={"cell_ids": ("cells", ids.astype("int64"), {"level": 12})},
    )


@pytest.fixture(scope="module")
def mixed():
    return build_leaf_set(study_area=STUDY, depth=depth(), **MIXED)


def touches_polygon(level, cell):
    """A cell touches the study polygon: its four vertices span a shapely polygon."""
    lon, lat = healpix_geo.nested.vertices(
        np.array([cell], dtype="uint64"), level, ellipsoid="WGS84"
    )
    return bool(shapely.intersects(STUDY, shapely.Polygon(zip(lon[0], lat[0]))))


def sets_of(ds):
    """Reference sets: water, water leaves with a neighbour cell that no leaf covers
    and that is outside the study polygon, or a leaf of the wall (open edge), and water leaves at the coast far from the edge.
    """
    zuniq = ds["zuniq"].values
    nested, level = healpix_geo.zuniq.to_nested(zuniq)
    water = ds["mask"].values
    leaves = set(zip(level.tolist(), nested.tolist()))

    def outside(lvl, cell):
        """The cell is in a leaf that is not in the polygon (the wall), or is in
        no leaf and not in the polygon."""
        for up in range(lvl + 1):
            if (lvl - up, cell >> (2 * up)) in leaves:
                return not touches_polygon(lvl - up, cell >> (2 * up))
        return not touches_polygon(lvl, cell)

    edge = np.zeros(zuniq.size, dtype=bool)
    for k in np.flatnonzero(water):
        around = healpix_geo.nested.neighbours(
            nested[k : k + 1].astype("uint64"), int(level[k])
        )[0]
        edge[k] = any(c >= 0 and outside(int(level[k]), int(c)) for c in around)
    lon, lat = ds["longitude"].values, ds["latitude"].values
    size = np.sqrt(ds["leaf_area"].values) / 111000.0
    coast = water & ~edge & (COAST_LON - lon < 1.5 * size / np.cos(np.radians(lat)))
    return water, edge, coast


def test_mixed_mass_at_the_open_edge_is_flagged(mixed):
    water, edge, coast = sets_of(mixed)
    assert edge.sum() > 0 and coast.sum() > 0
    with pytest.warns(UserWarning, match="open edge"):
        report = check_boundary_mass(states_on(edge), mixed)
    assert bool(report["flagged"])
    assert report.attrs["separated"] is True
    assert int(report["n_edge_cells"]) == edge.sum()  # the reference edge leaves
    assert float(report["max_edge_mass"]) == pytest.approx(1.0)


def test_mixed_mass_at_the_coast_only_is_not_flagged(mixed):
    _, _, coast = sets_of(mixed)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        report = check_boundary_mass(states_on(coast), mixed)
    assert not bool(report["flagged"])
    assert float(report["max_edge_mass"]) < 0.05


def test_mixed_mass_proportional_to_area_is_not_flagged(mixed):
    """States are mass per leaf: mass proportional to the water area is uniform."""
    area = mixed["leaf_area"].values * mixed["wet_fraction"].values
    weights = np.where(mixed["mask"].values, area, 0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        report = check_boundary_mass(states_on(weights), mixed)
    assert not bool(report["flagged"])
    assert float(report["max_edge_mass"]) == pytest.approx(
        float(report["edge_area_share"]), rel=1e-6
    )


def test_mixed_dask_chunked_states_give_the_same_result(mixed):
    _, edge, _ = sets_of(mixed)
    a = check_boundary_mass(states_on(edge), mixed, warn=False)
    b = check_boundary_mass(states_on(edge, dask=True), mixed, warn=False)
    xr.testing.assert_identical(a, b)


def test_mixed_without_polygon_the_rim_is_the_open_edge():
    ds = build_leaf_set(region=BBOX, depth=depth(), **MIXED)
    water = ds["mask"].values
    lon = ds["longitude"].values
    west = water & (lon < BBOX[0] + 0.05)
    report = check_boundary_mass(states_on(west), ds, warn=False)
    assert bool(report["flagged"])
    assert report.attrs["separated"] is True


def test_mixed_drop_land_without_polygon_cannot_separate():
    ds = build_leaf_set(region=BBOX, depth=depth(), drop_land=True, **MIXED)
    with pytest.warns(UserWarning, match="cannot be told apart"):
        report = check_boundary_mass(states_on(np.ones(ds.sizes["cells"])), ds)
    assert report.attrs["separated"] is False
    assert not bool(report["flagged"])


def test_mixed_grid_must_match_states(mixed):
    with pytest.raises(ValueError, match="cells"):
        check_boundary_mass(states_on(np.ones(mixed.sizes["cells"] - 1)), mixed)


@pytest.mark.parametrize(("missing", "expected"), [(11, 1.0), (10, 0.0)])
def test_mixed_coarse_leaf_sees_only_touching_gaps(missing, expected):
    # A full-sky level-1 set with level-1 cell 2 refined to its level-2
    # children. Child 11 touches level-1 cell 3, while 10 lies away from it.
    coarse = np.delete(np.arange(48, dtype="uint64"), 2)
    fine = np.delete(np.arange(8, 12, dtype="uint64"), missing - 8)
    levels = np.repeat([1, 2], [coarse.size, fine.size])
    codes = np.sort(healpix_geo.nested.to_zuniq(np.concatenate([coarse, fine]), levels))
    grid = xr.Dataset(coords={"zuniq": ("cells", codes, {"ellipsoid": "WGS84"})})
    owner = healpix_geo.nested.to_zuniq(np.array([3], dtype="uint64"), 1)[0]
    report = check_boundary_mass(states_on(codes == owner), grid, warn=False)
    assert float(report["max_edge_mass"]) == expected
