"""``build_leaf_set``: the leaf set of a study region, built from a depth field.

The region is a patch of the southern North Sea: a sea west of 3.2 E whose depth
grows offshore, a coast, a river (a polygon far narrower than a leaf) that runs east
from the sea, and a lake on land that the river does not reach. The references are
computed here with numpy, ``shapely`` and ``healpix_geo`` calls, never with the
builder or ``healpix_analyse``.
"""

import json

import healpix_analyse
import healpix_geo.nested
import healpix_geo.zuniq
import numpy as np
import pytest
import shapely
import xarray as xr
from pint_xarray import unit_registry as ureg
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from pangeo_fish import helpers, runstore, storage
from pangeo_fish.hmm.mixed import MixedWaterKernels
from pangeo_fish.leaf_grid import LEAF_GRID_ATTR, build_leaf_set
from pangeo_fish.mixed import read_leaf_set
from pangeo_fish.pdf import combine_emission_pdf
from pangeo_fish.tests.test_decode_mixed import emission_for, random_inputs

# a run with one sigma gets a ``predictor_index`` of zeros, with a warning (as on any grid)
pytestmark = pytest.mark.filterwarnings(
    'ignore:A "predictor_index" entry:RuntimeWarning'
)

BBOX = (3.0, 51.1, 3.4, 51.4)
MIN_LEVEL, MAX_LEVEL, DEPTH_LEVEL = 10, 13, 13
SEA = shapely.box(2.9, 51.0, 3.2, 51.5)
RIVER = shapely.box(3.2, 51.249, 3.5, 51.251)  # 220 m wide, a leaf is ~1 to 6 km
LAKE = shapely.box(3.33, 51.33, 3.36, 51.35)
RELEASE = (3.1, 51.25)
THRESHOLDS = {"deeper_50": 50.0}
PENALTY = 1e3
OPTIONS = dict(
    region=BBOX,
    min_level=MIN_LEVEL,
    max_level=MAX_LEVEL,
    penalty=PENALTY,
    coast_level=MAX_LEVEL,
    depth_thresholds=THRESHOLDS,
)


def depth_values(lon, lat):
    return np.where(lon < 3.2, 5 + 400 * (3.2 - lon) + 30 * np.sin(40 * lat), np.nan)


@pytest.fixture(scope="module")
def depth():
    ids, _, _ = healpix_geo.nested.zone_coverage(BBOX, DEPTH_LEVEL, ellipsoid="WGS84")
    lon, lat = healpix_geo.nested.healpix_to_lonlat(ids, DEPTH_LEVEL, ellipsoid="WGS84")
    return xr.DataArray(
        depth_values(lon, lat),
        dims="cells",
        coords={"cell_ids": ("cells", ids.astype("int64"), {"level": DEPTH_LEVEL})},
    )


@pytest.fixture(scope="module")
def built(depth):
    return build_leaf_set(
        depth=depth,
        polygons=[SEA, RIVER, LAKE],
        keep_component_at=RELEASE,
        **OPTIONS,
    )


def leaves_of(ds):
    zuniq = ds["zuniq"].values
    nested, level = healpix_geo.zuniq.to_nested(zuniq)
    return level.astype("int64"), nested.astype("int64")


def leaf_containing(ds, lon, lat):
    """Position of the leaf of ``ds`` that holds a point, or None."""
    for level in np.unique(leaves_of(ds)[0]):
        cell = healpix_geo.nested.lonlat_to_healpix(
            np.array([lon]), np.array([lat]), int(level), ellipsoid="WGS84"
        )
        code = healpix_geo.nested.to_zuniq(
            np.asarray(cell, dtype="uint64"), np.array([level], dtype="uint8")
        )
        hit = np.flatnonzero(ds["zuniq"].values == code[0])
        if hit.size:
            return int(hit[0])
    return None


def test_valid_balanced_leaves_on_wgs84(built):
    """Fails if the leaves overlap, are not 2:1 balanced, not sorted, not read by
    read_leaf_set, or have centres that are not WGS84 centres."""
    zuniq = built["zuniq"].values
    healpix_analyse.validate_leaves(zuniq=zuniq)
    assert zuniq.dtype == np.uint64 and (np.diff(zuniq) > 0).all()
    levels, _ = leaves_of(built)
    assert levels.min() >= MIN_LEVEL and levels.max() <= MAX_LEVEL
    assert np.unique(levels).size >= 3  # a mixed-level grid
    assert built["zuniq"].attrs["ellipsoid"] == "WGS84"
    leaves = read_leaf_set(built)
    assert leaves.ellipsoid == "WGS84"
    lon, lat = healpix_geo.zuniq.healpix_to_lonlat(zuniq, "WGS84")
    np.testing.assert_array_equal(built["longitude"].values, lon)
    np.testing.assert_array_equal(built["latitude"].values, lat)
    np.testing.assert_array_equal(built["level"].values, levels)
    # the area covered is that of the starting cells: 4**-l of a level-0 area each
    area = built["leaf_area"].values
    assert built["leaf_area"].attrs["units"] == "m2"
    start = healpix_geo.nested.zone_coverage(BBOX, MIN_LEVEL, ellipsoid="WGS84")[0]
    one = area[levels == MIN_LEVEL]
    cell_area = one[0] if one.size else area[0] * 4 ** (levels[0] - MIN_LEVEL)
    np.testing.assert_allclose(area.sum(), cell_area * start.size, rtol=1e-9)


def test_a_larger_penalty_gives_fewer_leaves(depth):
    """Fails if the penalty is not passed to the optimal tree."""
    sizes = [
        build_leaf_set(
            depth=depth,
            polygons=[SEA],
            **{**OPTIONS, "penalty": penalty, "coast_level": None},
        ).sizes["cells"]
        for penalty in (1e2, 1e3, 1e6)
    ]
    assert sizes[0] > sizes[1] > sizes[2]


def brute_wet(ds, position, k=6):
    level = int(ds["level"].values[position])
    cell = int(leaves_of(ds)[1][position])
    ids = cell * 4**k + np.arange(4**k)
    lon, lat = healpix_geo.nested.healpix_to_lonlat(
        ids.astype("uint64"), level + k, ellipsoid="WGS84"
    )
    water = shapely.union_all([SEA, RIVER, LAKE])
    return float(shapely.contains_xy(water, lon, lat).mean())


def test_mask_and_wet_fraction_are_consistent(built):
    """Fails if wet_fraction is outside (0, 1], differs from the polygon share, or
    disagrees with mask (land leaves must carry 1, water leaves their real share)."""
    wet = built["wet_fraction"].values
    mask = built["mask"].values
    assert mask.dtype == bool
    assert ((wet > 0) & (wet <= 1)).all()
    assert (wet[~mask] == 1.0).all()
    assert mask.any() and (~mask).any() and (wet[mask] < 1).any()
    # a polygon share computed by sampling 4096 sub-cells of each of a few leaves
    partly = np.flatnonzero(mask & (wet < 0.9) & (wet > 0.1))
    assert partly.size
    for position in partly[:4]:
        assert abs(brute_wet(built, position) - wet[position]) < 0.08
    # a leaf of land that no polygon touches is not water; the sea is wet
    inland = leaf_containing(built, 3.38, 51.15)
    assert inland is not None and not mask[inland]
    sea = leaf_containing(built, 3.05, 51.15)
    assert sea is not None and mask[sea] and wet[sea] == 1.0


def components(ds, sub):
    """Connected components of the water leaves ``sub`` joined by the contacts."""
    zuniq = ds["zuniq"].values
    first = np.searchsorted(zuniq, ds["water_contact_from"].values)
    second = np.searchsorted(zuniq, ds["water_contact_to"].values)
    n = zuniq.size
    graph = csr_matrix((np.ones(first.size), (first, second)), shape=(n, n))
    count, label = connected_components(graph, directed=False)
    return label


def test_the_river_leaves_are_connected_to_the_sea(built):
    """Fails if a leaf the river crosses is not water, or the river is cut."""
    mask = built["mask"].values
    label = components(built, mask)
    along = np.linspace(3.205, 3.39, 80)
    river = {leaf_containing(built, lon, 51.25) for lon in along}
    assert None not in river
    assert all(mask[position] for position in river)
    sea = leaf_containing(built, 3.05, 51.25)
    assert {int(label[position]) for position in river} == {int(label[sea])}
    # every contact joins two water leaves, and it is the only link between them:
    # the water leaves form one component, the land leaves are isolated
    first = np.searchsorted(built["zuniq"].values, built["water_contact_from"].values)
    second = np.searchsorted(built["zuniq"].values, built["water_contact_to"].values)
    assert mask[first].all() and mask[second].all()
    assert np.unique(label[mask]).size == 1
    # the river leaves are fine ones: narrower than the coarse leaves
    assert built["level"].values[list(river)].max() == MAX_LEVEL


def test_the_component_of_the_release_point_is_kept(depth, built):
    """Fails if the lake is kept or the release point is in a dropped component."""
    lake = leaf_containing(built, 3.345, 51.34)
    assert lake is not None
    assert not built["mask"].values[lake]
    plain = build_leaf_set(depth=depth, polygons=[SEA, RIVER, LAKE], **OPTIONS)
    np.testing.assert_array_equal(plain["zuniq"].values, built["zuniq"].values)
    assert plain["mask"].values[leaf_containing(plain, 3.345, 51.34)]
    assert plain["mask"].values.sum() > built["mask"].values.sum()
    with pytest.raises(ValueError):  # a point on dry land
        build_leaf_set(
            depth=depth,
            polygons=[SEA, RIVER, LAKE],
            keep_component_at=(3.39, 51.15),
            **OPTIONS,
        )


def test_depth_statistics_equal_a_brute_force_computation(built, depth):
    """Fails if a depth statistic is computed on the wrong cells (land counted,
    the wrong leaf, ddof)."""
    ids = depth["cell_ids"].values
    values = depth.values
    levels, nested = leaves_of(built)
    wet = np.flatnonzero(built["depth_count"].values > 0)
    chosen = [wet[0], wet[len(wet) // 2], wet[-1]]
    chosen += [int(np.flatnonzero(levels == levels.max())[0])]
    for position in chosen:
        inside = (ids >> (2 * (DEPTH_LEVEL - levels[position]))) == nested[position]
        v = values[inside]
        v = v[np.isfinite(v) & (v > 0)]
        if v.size == 0:
            assert built["depth_count"].values[position] == 0
            continue
        got = {
            name: built[f"depth_{name}"].values[position]
            for name in ("count", "mean", "std", "min", "max", "deeper_50")
        }
        assert got["count"] == v.size
        np.testing.assert_allclose(got["mean"], v.mean())
        np.testing.assert_allclose(got["std"], v.std())
        assert got["min"] == v.min() and got["max"] == v.max()
        np.testing.assert_allclose(got["deeper_50"], (v > 50).mean())
    assert built["depth_mean"].attrs["units"] == "m"


def test_the_build_is_recorded(built):
    """Fails if the attributes do not say how the grid was made."""
    params = json.loads(built.attrs[LEAF_GRID_ATTR])
    assert params["ellipsoid"] == "WGS84"
    assert (params["min_level"], params["max_level"]) == (MIN_LEVEL, MAX_LEVEL)
    assert params["penalty"] == PENALTY and params["coast_level"] == MAX_LEVEL
    assert params["region"] == list(BBOX)
    assert params["keep_component_at"] == list(RELEASE)
    assert params["water"] == "polygons"
    assert params["n_leaves"] == built.sizes["cells"]
    assert params["n_water_leaves"] == int(built["mask"].values.sum())
    assert params["n_water_contacts"] == built.sizes["water_contacts"]
    assert params["depth"]["level"] == DEPTH_LEVEL


def test_zarr_round_trip_is_exact(built, tmp_path):
    """Fails if the store loses a variable, the water_contacts dimension, the zuniq
    ids, the dtypes or the build record, or read_leaf_set refuses the result."""
    store = str(tmp_path / "grid.zarr")
    storage.write_healpix_zarr(built, store)
    back = storage.open_healpix_zarr(store).compute()
    assert set(back.variables) >= set(built.variables)
    assert back.sizes["water_contacts"] == built.sizes["water_contacts"]
    for name in built.variables:
        assert back[name].dtype == built[name].dtype, name
        np.testing.assert_array_equal(back[name].values, built[name].values, name)
    assert back["zuniq"].attrs["ellipsoid"] == "WGS84"
    assert back.attrs[LEAF_GRID_ATTR] == built.attrs[LEAF_GRID_ATTR]
    a, b = read_leaf_set(built), read_leaf_set(back)
    np.testing.assert_array_equal(a.zuniq, b.zuniq)
    np.testing.assert_array_equal(a.blocked, b.blocked)
    np.testing.assert_array_equal(a.wet_fraction, b.wet_fraction)
    np.testing.assert_array_equal(a.contacts[0], b.contacts[0])
    np.testing.assert_array_equal(a.contacts[1], b.contacts[1])


def test_drop_land_removes_the_land_leaves(depth, built):
    """Fails if land leaves stay, or the contacts name a leaf that was removed."""
    dropped = build_leaf_set(
        depth=depth,
        polygons=[SEA, RIVER, LAKE],
        keep_component_at=RELEASE,
        drop_land=True,
        **OPTIONS,
    )
    water = built["mask"].values
    np.testing.assert_array_equal(dropped["zuniq"].values, built["zuniq"].values[water])
    assert dropped["mask"].values.all()
    leaves = read_leaf_set(dropped)  # contacts must all be known leaves
    assert leaves.contacts[0].size == built.sizes["water_contacts"]
    healpix_analyse.validate_leaves(zuniq=dropped["zuniq"].values, balanced=False)


def test_water_from_the_depth_alone_and_a_raster(depth):
    """Fails if the depth-only water, the raster path or the forced / split rules
    are not honoured."""
    only = build_leaf_set(depth=depth, **{**OPTIONS, "coast_level": None})
    assert "water_contact_from" not in only.variables
    assert json.loads(only.attrs[LEAF_GRID_ATTR])["water"] == "depth"
    read_leaf_set(only)
    mask = only["mask"].values
    assert mask.any() and (~mask).any()
    assert (only["depth_count"].values[mask] > 0).all()
    # a raster of the same field, binned by pixel centre
    lon = np.arange(3.0, 3.4, 0.004)
    lat = np.arange(51.1, 51.4, 0.004)
    grid = depth_values(lon[None, :], lat[:, None])
    raster = xr.DataArray(
        grid, dims=("latitude", "longitude"), coords={"latitude": lat, "longitude": lon}
    )
    rbuilt = build_leaf_set(depth=raster, **OPTIONS)
    healpix_analyse.validate_leaves(zuniq=rbuilt["zuniq"].values)
    assert rbuilt["mask"].values.any()
    assert json.loads(rbuilt.attrs[LEAF_GRID_ATTR])["depth"]["kind"] == "raster"
    # forcing cells and a caller rule split leaves down to max_level
    cells = healpix_geo.nested.lonlat_to_healpix(
        np.array([3.1]), np.array([51.2]), MIN_LEVEL, ellipsoid="WGS84"
    )
    forced = build_leaf_set(
        depth=depth,
        force=(np.asarray(cells), MIN_LEVEL, MAX_LEVEL),
        **{**OPTIONS, "coast_level": None, "penalty": 1e9},
    )
    k = leaf_containing(forced, 3.1, 51.2)
    assert forced["level"].values[k] == MAX_LEVEL
    ruled = build_leaf_set(
        depth=depth,
        split=lambda levels, ids: np.ones(len(ids), dtype=bool),
        **{**OPTIONS, "coast_level": None, "penalty": 1e9, "max_level": 11},
    )
    assert (ruled["level"].values == 11).all()


def test_arguments_are_checked(depth, monkeypatch):
    with pytest.raises(ValueError, match="WGS84"):
        build_leaf_set(depth=depth, **{**OPTIONS, "ellipsoid": "sphere"})
    with pytest.raises(ValueError, match="penalty"):
        build_leaf_set(depth=depth, **{**OPTIONS, "penalty": None})
    with pytest.raises(ValueError, match="water"):
        build_leaf_set(**{k: v for k, v in OPTIONS.items() if k != "penalty"})
    with pytest.raises(ValueError, match="exactly one"):
        build_leaf_set(depth=depth, **{**OPTIONS, "region": None})
    monkeypatch.setitem(__import__("sys").modules, "shapely", None)
    with pytest.raises(ImportError, match="shapely"):
        build_leaf_set(depth=depth, polygons=[SEA], **OPTIONS)


# --- review fixes -------------------------------------------------------------------


def two_ponds():
    """Two adjacent leaves of one level, each holding its own small pond."""
    ids, _, _ = healpix_geo.nested.zone_coverage(
        (3.1, 51.2, 3.3, 51.3), 10, ellipsoid="WGS84"
    )
    ids = np.sort(ids.astype("int64"))
    levels = np.full(ids.size, 10)
    first, second, edge = healpix_analyse.leaf_adjacency(levels, ids)
    k = int(np.flatnonzero(edge)[0])
    cells = np.array([ids[first[k]], ids[second[k]]])
    lon, lat = healpix_geo.nested.healpix_to_lonlat(
        cells.astype("uint64"), 10, ellipsoid="WGS84"
    )
    ponds = [
        shapely.box(x - 0.002, y - 0.002, x + 0.002, y + 0.002)
        for x, y in zip(lon, lat)
    ]
    return cells, ponds


def build_two_ponds(**kwargs):
    cells, ponds = two_ponds()
    return build_leaf_set(
        region_cells=cells, min_level=10, max_level=10, polygons=ponds, **kwargs
    )


def test_two_ponds_in_neighbouring_leaves_are_not_joined(tmp_path):
    """Fails if zero contacts are dropped (the geometric adjacency then joins the
    ponds), or lost by the store, or read as missing information."""
    ds = build_two_ponds()
    assert ds["mask"].values.all()
    assert ds.sizes["water_contacts"] == 0
    store = str(tmp_path / "ponds.zarr")
    storage.write_healpix_zarr(ds, store)
    back = storage.open_healpix_zarr(store).compute()
    assert back.sizes["water_contacts"] == 0
    for source in (ds, back):
        leaves = read_leaf_set(source)
        assert leaves.contacts is not None and leaves.contacts[0].size == 0
        matrix = dense(MixedWaterKernels(leaves).operator(20.0))
        assert matrix[0, 1] == 0.0 and matrix[1, 0] == 0.0
    # the same leaves without contact information are joined geometrically
    plain = ds.drop_vars(["water_contact_from", "water_contact_to"])
    geometric = dense(MixedWaterKernels(read_leaf_set(plain)).operator(20.0))
    assert geometric[0, 1] > 0.0


def dense(operator):
    row_offsets, columns, weights, n_columns = operator
    return csr_matrix(
        (weights, columns, row_offsets), shape=(len(row_offsets) - 1, n_columns)
    ).toarray()


def test_grid_descriptors_are_coordinates_not_emission_terms(built, tmp_path):
    """Fails if a descriptor is a data variable, is lost by the store, or merging the
    grid into an emission changes the normalised pdf (NaN with depth_std 0)."""
    descriptors = {
        "level",
        "leaf_area",
        "depth_mean",
        "depth_std",
        "depth_min",
        "depth_max",
        "depth_count",
        "depth_deeper_50",
    }
    assert descriptors <= set(built.coords)
    assert not descriptors & set(built.data_vars)
    store = str(tmp_path / "g.zarr")
    storage.write_healpix_zarr(built, store)
    back = storage.open_healpix_zarr(store).compute()
    assert descriptors <= set(back.coords)
    read_leaf_set(back)
    n = built.sizes["cells"]
    rng = np.random.default_rng(1)
    emission = xr.Dataset(
        {
            "pdf_a": (("time", "cells"), rng.uniform(0.1, 1, (3, n))),
            "mask": ("cells", built["mask"].values),
        },
        coords={
            "zuniq": ("cells", built["zuniq"].values),
            "longitude": ("cells", built["longitude"].values),
            "latitude": ("cells", built["latitude"].values),
            "time": np.arange(3),
        },
    )
    # uniform likelihood and depth_std = 0 everywhere: the NaN case of the review
    emission["pdf_a"][:] = 1.0
    grid = built.assign_coords(depth_std=("cells", np.zeros(n)))
    merged = combine_emission_pdf(xr.merge([emission, grid]))
    alone = combine_emission_pdf(emission)
    assert np.isfinite(merged["pdf_normalized"].values).all()
    np.testing.assert_allclose(
        merged["pdf_normalized"].values, alone["pdf_normalized"].values
    )
    full = combine_emission_pdf(xr.merge([emission, built]))
    np.testing.assert_allclose(
        full["pdf_normalized"].values, alone["pdf_normalized"].values
    )


def test_penalty_zero_is_zero_and_invalid_penalties_are_refused():
    """Fails if penalty=0 is replaced by 1 (depth 1,1,2,2 under one parent: 4 leaves)."""
    cell = np.array([0], dtype="uint64")
    ids, _, _ = healpix_geo.nested.zone_coverage(
        (3.1, 51.2, 3.3, 51.3), 8, ellipsoid="WGS84"
    )
    parent = int(np.sort(ids)[0])
    children = (parent * 4 + np.arange(4)).astype("int64")
    depth = xr.DataArray(
        [1.0, 1.0, 2.0, 2.0],
        dims="cells",
        coords={"cell_ids": ("cells", children, {"level": 9})},
    )
    kwargs = dict(
        region_cells=np.array([parent]),
        min_level=8,
        max_level=9,
        depth=depth,
        depth_level=9,
    )
    zero = build_leaf_set(penalty=0, **kwargs)
    tiny = build_leaf_set(penalty=1e-6, **kwargs)
    assert zero.sizes["cells"] == 4 and tiny.sizes["cells"] == 4
    assert json.loads(zero.attrs[LEAF_GRID_ATTR])["penalty"] == 0.0
    assert build_leaf_set(penalty=10.0, **kwargs).sizes["cells"] == 1
    for bad in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="penalty"):
            build_leaf_set(penalty=bad, **kwargs)
    del cell


def test_polygons_may_be_a_generator():
    """Fails if a one-shot iterable is consumed by the water-fraction step."""
    cells, ponds = two_ponds()
    options = dict(region_cells=cells, min_level=10, max_level=10, coast_level=10)
    from_list = build_leaf_set(polygons=ponds, **options)
    from_iter = build_leaf_set(polygons=iter(ponds), **options)
    xr.testing.assert_identical(
        from_list.drop_attrs() if hasattr(from_list, "drop_attrs") else from_list,
        from_iter.drop_attrs() if hasattr(from_iter, "drop_attrs") else from_iter,
    )


def test_water_leaves_without_depth_are_kept():
    """Fails if a water leaf with no valid depth cell is dropped or assumed to have one."""
    cells, ponds = two_ponds()
    ids, _, _ = healpix_geo.nested.zone_coverage(
        (3.1, 51.2, 3.3, 51.3), 10, ellipsoid="WGS84"
    )
    depth = xr.DataArray(
        np.full(ids.size, np.nan),
        dims="cells",
        coords={"cell_ids": ("cells", ids.astype("int64"), {"level": 10})},
    )
    ds = build_leaf_set(
        region_cells=cells,
        min_level=10,
        max_level=10,
        polygons=ponds,
        depth=depth,
        penalty=1.0,
    )
    assert ds["mask"].values.all()
    assert (ds["depth_count"].values == 0).all()
    assert np.isnan(ds["depth_mean"].values).all()


# --- the built set in the workflow --------------------------------------------------


def test_combine_emission_pdf_does_not_multiply_the_leaf_set_variables(built):
    """Fails if wet_fraction or the contacts are multiplied into the product."""
    n = built.sizes["cells"]
    rng = np.random.default_rng(0)
    raw = xr.Dataset(
        {
            "pdf_a": (("time", "cells"), rng.uniform(0.1, 1, (3, n))),
            "pdf_b": (("time", "cells"), rng.uniform(0.1, 1, (3, n))),
            "mask": ("cells", np.ones(n, dtype=bool)),
            "wet_fraction": built["wet_fraction"],
            "water_contact_from": built["water_contact_from"],
            "water_contact_to": built["water_contact_to"],
        },
        coords={"zuniq": built["zuniq"], "time": np.arange(3)},
    )
    out = combine_emission_pdf(raw)
    expected = raw["pdf_a"] * raw["pdf_b"]
    expected = expected / expected.sum("cells")
    np.testing.assert_allclose(out["pdf_normalized"].values, expected.values)
    for name in ("wet_fraction", "water_contact_from", "water_contact_to"):
        np.testing.assert_array_equal(out[name].values, raw[name].values)


@pytest.fixture(scope="module")
def small():
    """A coarse set (a few dozen leaves) for the HMM."""
    ids, _, _ = healpix_geo.nested.zone_coverage(BBOX, 12, ellipsoid="WGS84")
    lon, lat = healpix_geo.nested.healpix_to_lonlat(ids, 12, ellipsoid="WGS84")
    depth = xr.DataArray(
        depth_values(lon, lat),
        dims="cells",
        coords={"cell_ids": ("cells", ids.astype("int64"), {"level": 12})},
    )
    return build_leaf_set(
        depth=depth,
        polygons=[SEA, RIVER],
        keep_component_at=RELEASE,
        region=BBOX,
        min_level=10,
        max_level=12,
        penalty=1e3,
        coast_level=12,
    )


def test_the_built_set_runs_through_the_hmm(small, tmp_path):
    """Fails if a set from build_leaf_set cannot go through optimize_pdf,
    compute_states and decode_trajectories on the mixed grid."""
    leaves = read_leaf_set(small)
    assert leaves.contacts is not None and (~leaves.blocked).any()
    pdf, initial = random_inputs(leaves, 4, 1, zeros=False)
    emission = emission_for(
        leaves,
        pdf,
        initial,
        None,
        wet_fraction=("cells", small["wet_fraction"].values),
        water_contact_from=("water_contacts", small["water_contact_from"].values),
        water_contact_to=("water_contacts", small["water_contact_to"].values),
    )
    root = str(tmp_path / "run.zarr")
    runstore.write_step(emission, root, "combined")
    chunks = {"time": 1, "cells": -1}
    helpers.optimize_pdf(
        ds=emission,
        adjustment_factor=1.0,
        truncate=None,
        maximum_speed=ureg.Quantity(150, "km/day"),
        tolerance=5.0,
        conv_method="HealpixAnalyseMixedConv",
        land_handling="none",
        save_parameters=True,
        target_root=root,
    )
    states = helpers.compute_states(target_root=root, chunks=chunks)
    tracks = helpers.decode_trajectories(
        target_root=root, chunks=chunks, track_modes=["viterbi_healpix"]
    )
    s = states["states"].fillna(0).transpose("time", "cells")
    np.testing.assert_allclose(s.sum("cells").values, 1.0)
    assert (s.values[:, leaves.blocked] == 0).all()
    (track,) = tracks.trajectories
    positions = np.searchsorted(leaves.zuniq, track.df["zuniq"].to_numpy())
    assert not leaves.blocked[positions].any()
