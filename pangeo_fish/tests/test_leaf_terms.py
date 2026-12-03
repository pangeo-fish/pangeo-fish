"""Emission terms on a mixed-level leaf set (``pangeo_fish.leaf_terms``).

The leaf set is built by ``build_leaf_set`` on the sea / river of ``test_leaf_grid``.
References are numpy computations or the uniform-grid functions of the package on a
one-level leaf set (leaves all of one level); nothing needs the network.
"""

import healpix_geo.nested
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from pint_xarray import unit_registry as ureg

from pangeo_fish import acoustic, bathy, helpers, runstore
from pangeo_fish import leaf_inputs as li
from pangeo_fish import leaf_terms as lt
from pangeo_fish import tide_healpix as th
from pangeo_fish.distributions.healpix import normal_at
from pangeo_fish.leaf_grid import build_leaf_set
from pangeo_fish.mixed import read_leaf_set
from pangeo_fish.pdf import combine_emission_pdf, normal
from pangeo_fish.tests.test_leaf_grid import (
    BBOX,
    RELEASE,
    RIVER,
    SEA,
    depth_values,
)
from pangeo_fish.tests.test_tide_healpix import (  # noqa: F401
    _synthetic_record,
    synthetic_astronomy,
)
from pangeo_fish.tests.test_tide_pedersen import flags

STD = 1.0

# a run with one sigma gets a ``predictor_index`` of zeros, with a warning (as on any grid)
pytestmark = pytest.mark.filterwarnings(
    'ignore:A "predictor_index" entry:RuntimeWarning'
)


def depth_field(level):
    ids, _, _ = healpix_geo.nested.zone_coverage(BBOX, level, ellipsoid="WGS84")
    lon, lat = healpix_geo.nested.healpix_to_lonlat(ids, level, ellipsoid="WGS84")
    return xr.DataArray(
        depth_values(lon, lat),
        dims="cells",
        coords={"cell_ids": ("cells", ids.astype("int64"), {"level": level})},
    )


THRESHOLDS = {"d50": 50.0, "d150": 150.0}


def with_depth(base, thresholds):
    """The leaf set with the depth coordinates of ``leaf_inputs.depth_on_leaves``."""
    stats = li.depth_on_leaves(depth_field(12), base, thresholds=thresholds)
    drop = [v for v in base.variables if str(v).startswith("depth_")]
    return base.drop_vars(drop).assign_coords(stats.coords)


@pytest.fixture(scope="module")
def grid():
    """Mixed levels 10 to 12, a river, depth statistics and shares."""
    base = build_leaf_set(
        depth=depth_field(12),
        polygons=[SEA, RIVER],
        keep_component_at=RELEASE,
        region=BBOX,
        min_level=10,
        max_level=12,
        penalty=1e3,
        coast_level=12,
    )
    return with_depth(base, THRESHOLDS)


@pytest.fixture(scope="module")
def leaves(grid):
    return read_leaf_set(grid)


@pytest.fixture(scope="module")
def flat():
    """A leaf set whose leaves are all of level 10, depth from level 12 pixels."""
    names = {f"d{v}": float(v) for v in (20, 40, 60, 80, 100, 120)}
    base = build_leaf_set(
        depth=depth_field(12),
        polygons=[SEA],
        region=BBOX,
        min_level=10,
        max_level=10,
        penalty=0.0,
    )
    return with_depth(base, names)


def times(n):
    return pd.date_range("2023-08-01T12:00", periods=n, freq="1D")


def test_the_fixtures_are_mixed(leaves, flat):
    assert len(np.unique(leaves.levels)) == 3
    assert len(np.unique(read_leaf_set(flat).levels)) == 1


# --------------------------------------------------------------------------
# temperature
# --------------------------------------------------------------------------


def test_temperature_is_the_uniform_normal_and_flags_missing_steps(grid, leaves):
    rng = np.random.default_rng(0)
    diff = rng.normal(0, 2, (4, len(leaves)))
    diff[2] = np.nan  # a step without model value
    da = xr.DataArray(
        diff,
        dims=("time", "cells"),
        coords={"time": times(4), "zuniq": ("cells", leaves.zuniq)},
    )
    term = lt.temperature_term(da, grid, differences_std=STD)
    ref = normal(da, mean=0, std=STD, dims=["cells"])
    np.testing.assert_array_equal(term.values, ref.values)
    assert term["has_pdf_temperature"].values.tolist() == [1, 1, 0, 1]
    # a term on other leaves is refused
    with pytest.raises(ValueError, match="same order"):
        lt.temperature_term(
            da.isel(cells=slice(None, None, -1)), grid, differences_std=1
        )


# --------------------------------------------------------------------------
# bathy
# --------------------------------------------------------------------------


def fish(values):
    return xr.DataArray(values, dims="time", coords={"time": times(len(values))})


def test_bathy_filled_leaf_is_finite(grid, leaves):
    filled = np.asarray(grid["depth_filled"].values)
    ds = grid.copy()
    # make a leaf of the fixture a filled one, the way fill_leaf_depth leaves it
    water = np.flatnonzero(~leaves.blocked)
    k = water[3]
    ds["depth_filled"] = ("cells", np.where(np.arange(len(leaves)) == k, True, filled))
    for name in ("std", "min", "max"):
        v = ds[f"depth_{name}"].values.copy()
        v[k] = np.nan
        ds[f"depth_{name}"] = ("cells", v)
    out = lt.bathy_term(fish([30.0, 400.0]), ds, filled_depth_std_m=20.0)
    assert np.isfinite(out.values[:, ~leaves.blocked]).all()
    assert out.values[0, k] > out.values[1, k]  # deeper fish, less likely
    assert (out.values[:, ~leaves.blocked] >= 1e-14).all()
    with pytest.raises(ValueError, match="filled_depth_std_m"):
        lt.bathy_term(fish([30.0]), ds, filled_depth_std_m=0.0)


def test_bathy_uses_the_depth_range_of_the_leaf_not_only_its_mean(grid, leaves):
    mean = grid["depth_mean"].values
    high = grid["depth_max"].values
    low = grid["depth_min"].values
    wide = np.flatnonzero(~leaves.blocked & (high - low > 20))
    assert wide.size
    k = wide[0]
    # a fish deeper than the mean but shallower than the deepest pixel: possible
    z = 0.5 * (mean[k] + high[k])
    out = lt.bathy_term(fish([z, high[k] + 5, low[k] - 1]), grid, filled_depth_std_m=10)
    assert out.values[0, k] > 1e-6
    assert out.values[1, k] == pytest.approx(1e-14)  # below every pixel
    assert out.values[2, k] == pytest.approx(1.0)  # above every pixel
    # the mean alone would put the first fish at "impossible" for a hard rule
    assert z > mean[k]


def test_bathy_without_record_is_one_and_land_is_nan(grid, leaves):
    out = lt.bathy_term(fish([np.nan, 50.0]), grid, filled_depth_std_m=10)
    assert out["has_pdf_bathy"].values.tolist() == [0, 1]
    assert (out.values[0, ~leaves.blocked] == 1.0).all()
    assert np.isnan(out.values[:, leaves.blocked]).all()


def test_bathy_margin_and_ssh_shift_the_fish_depth(grid, leaves):
    base = lt.bathy_term(fish([120.0]), grid, filled_depth_std_m=10)
    eta = xr.DataArray(
        np.full((1, len(leaves)), 3.0),
        dims=("time", "cells"),
        coords={"time": times(1), "zuniq": ("cells", leaves.zuniq)},
    )
    shifted = lt.bathy_term(fish([120.0]), grid, filled_depth_std_m=10, ssh=eta)
    by_margin = lt.bathy_term(fish([120.0]), grid, filled_depth_std_m=10, margin_m=3.0)
    same = lt.bathy_term(fish([117.0]), grid, filled_depth_std_m=10)
    water = ~leaves.blocked
    np.testing.assert_allclose(shifted.values[:, water], same.values[:, water])
    np.testing.assert_allclose(by_margin.values[:, water], same.values[:, water])
    assert (base.values[:, water] <= same.values[:, water] + 1e-12).all()
    margin = lt.bathy_term(fish([120.0]), grid, filled_depth_std_m=10, margin_m=15.0)
    assert (margin.values[:, water] >= base.values[:, water] - 1e-12).all()
    assert (margin.values[:, water] > base.values[:, water]).any()


def test_bathy_one_level_matches_the_uniform_histogram_term(flat):
    leaves = read_leaf_set(flat)
    water = ~leaves.blocked
    shares = {float(k[1:]): k for k in ("d20", "d40", "d60", "d80", "d100", "d120")}
    knots = np.array(sorted(shares))
    table = np.stack([flat[f"depth_{shares[k]}"].values for k in knots], 1)
    keep = water & np.isfinite(table).all(1)
    pressure = np.array([[10.0, 35.0, 77.0, 99.0, 150.0]]).T[:, :, None]  # (T, 1, 1)
    deepest = pressure[:, 0, 0]
    xe = np.zeros((deepest.size, int(keep.sum())))
    reference = bathy.compute_pdf_bathy_numba_like_numpy(
        np.ascontiguousarray(table[keep]),
        np.broadcast_to(pressure, (deepest.size, int(keep.sum()), 1)).copy(),
        xe,
        knots,
    )
    out = lt.bathy_term(fish(deepest), flat, filled_depth_std_m=10, shares=shares)
    got = out.values[:, keep]
    # the uniform term does not know the deepest pixel: compare where the fish is not
    # deeper than every pixel of the leaf
    ok = deepest[:, None] <= flat["depth_max"].values[keep][None, :]
    np.testing.assert_allclose(got[ok], reference[ok], rtol=1e-12, atol=1e-14)
    assert ok.sum() > 30


# --------------------------------------------------------------------------
# tide
# --------------------------------------------------------------------------


def random_constants(leaves, seed=0):
    rng = np.random.default_rng(seed)
    n = len(leaves)
    values = rng.uniform(0.05, 2.0, (4, n)) * np.exp(1j * rng.uniform(0, 6.28, (4, n)))
    return values


@pytest.mark.parametrize("method", ["still", "pedersen"])
def test_tide_one_level_leaf_set_equals_the_uniform_path(
    flat,
    synthetic_astronomy,  # noqa: F811
    method,  # noqa: F811
):
    leaves = read_leaf_set(flat)
    water = ~leaves.blocked
    consts = random_constants(leaves)
    names = ["M2", "S2", "K1", "O1"]
    leaf_const = th.harmonic_constants_dataset(
        consts, names, th.make_leaf_ids(leaves.zuniq, "WGS84")
    )
    nested = th.make_cell_ids(leaves.ids, int(leaves.levels[0]), "WGS84")
    uniform_const = th.harmonic_constants_dataset(consts, names, nested)
    record = _synthetic_record(leaf_const, int(np.flatnonzero(water)[10]), days=3)
    wc = np.asarray(flat["depth_mean"].values, float)
    if method == "still":
        kw, ref_kw = {"sigma": 0.3}, {"sigma": 0.3}
        ref = th.still_tag_tide_likelihood(
            record, uniform_const, water_column=wc, ocean_mask=water, **ref_kw
        )["pdf"]
    else:
        kw = {"tide_found": flags(record)}
        ref = th.pedersen_tide_likelihood(
            record, uniform_const, wc, ocean_mask=water, **kw
        )["pdf"]
    term = lt.tide_term(record, leaf_const, flat, method=method, **kw)
    assert term.name == "pdf_tide" and "zuniq" in term.coords
    np.testing.assert_allclose(term.values, ref.values, rtol=1e-12, atol=0)
    assert term["has_pdf_tide"].dims == ("time",)
    assert (term.values[:, ~water] == 0).all() or np.isnan(term.values[:, ~water]).all()


def test_tide_refuses_constants_on_other_leaves(grid, leaves):
    ids = th.make_leaf_ids(leaves.zuniq[::-1].copy(), "WGS84")
    const = th.harmonic_constants_dataset(
        random_constants(leaves), ["M2", "S2", "K1", "O1"], ids
    )
    with pytest.raises(ValueError, match="not on the leaves"):
        lt.tide_term(pd.Series([1.0]), const, grid)


# --------------------------------------------------------------------------
# initial and final: mass
# --------------------------------------------------------------------------


def reference_mass(leaves, lon, lat, sigma_km, sub=3):
    """Mass by brute force: every leaf cut into 4**sub children below the finest level,
    the value at the child centre, the distance of the point to the centre (numpy)."""
    fine_level = int(leaves.levels.max()) + sub
    pos = healpix_geo.nested.lonlat_to_healpix(
        np.array([lon]), np.array([lat]), 29, ellipsoid="WGS84"
    )
    total = np.zeros(len(leaves))
    for i in np.flatnonzero(~leaves.blocked):
        k = fine_level - int(leaves.levels[i])
        kids = (np.uint64(leaves.ids[i]) << np.uint64(2 * k)) + np.arange(
            4**k, dtype="uint64"
        )
        c_lon, c_lat = healpix_geo.nested.healpix_to_lonlat(
            kids, fine_level, ellipsoid="WGS84"
        )
        at29 = healpix_geo.nested.lonlat_to_healpix(c_lon, c_lat, 29, ellipsoid="WGS84")
        d = healpix_geo.nested.geodesic_distances(
            pos, at29[None, :], 29, ellipsoid="WGS84"
        )[0]
        total[i] = np.exp(-0.5 * (d / (sigma_km * 1000)) ** 2).mean() * 4.0 ** (
            -int(leaves.levels[i])
        )
    return total / total.sum()


def test_mass_matches_a_fine_integration_on_mixed_levels(grid, leaves):
    pos = {"longitude": 3.05, "latitude": 51.28}
    mass = normal_at(grid, pos, 6.0)  # the generic entry point
    assert mass.dims == ("cells",) and "zuniq" in mass.coords
    assert mass.values.sum() == pytest.approx(1.0)
    assert (mass.values[leaves.blocked] == 0).all()
    ref = reference_mass(leaves, 3.05, 51.28, 6.0, sub=2)
    big = ref > 1e-4
    np.testing.assert_allclose(mass.values[big], ref[big], rtol=0.02)
    assert np.abs(mass.values - ref).sum() < 0.01
    # more than one level carries mass
    assert len(np.unique(leaves.levels[mass.values > 1e-3])) >= 2


def test_mass_of_a_coarse_and_a_fine_leaf_at_the_same_distance_is_proportional_to_area(
    leaves,
):
    # a very wide Gaussian is flat over the leaves: the mass is the area share
    sigma = 4000.0
    free = np.flatnonzero(~leaves.blocked)
    mass = lt.gaussian_mass_on_leaves(
        leaves, {"longitude": 3.1, "latitude": 51.25}, sigma
    )
    area = 4.0 ** (-leaves.levels.astype(float))
    coarse = free[leaves.levels[free] == 10][:5]
    fine = free[leaves.levels[free] == 12][:5]
    ratio = (mass.values[coarse].mean() / mass.values[fine].mean()) / (
        area[coarse].mean() / area[fine].mean()
    )
    assert ratio == pytest.approx(1.0, rel=0.01)  # not 1: the centre value would be


def test_mass_refuses_a_position_far_from_the_water(leaves):
    with pytest.raises(ValueError, match="no water leaf"):
        lt.gaussian_mass_on_leaves(leaves, {"longitude": 10.0, "latitude": 40.0}, 5.0)
    assert lt.gaussian_mass_on_leaves(leaves, {}, 5.0) is None


def test_mass_accepts_a_pint_sigma_and_wet_fraction(grid):
    pos = {"longitude": 3.1, "latitude": 51.25}
    a = lt.gaussian_mass_on_leaves(grid, pos, ureg.Quantity(5.0, "km"))
    b = lt.gaussian_mass_on_leaves(grid, pos, 5.0)
    np.testing.assert_allclose(a.values, b.values)
    c = lt.gaussian_mass_on_leaves(grid, pos, 5.0, wet_fraction=True)
    assert c.values.sum() == pytest.approx(1.0) and not np.allclose(c.values, b.values)


# --------------------------------------------------------------------------
# acoustic
# --------------------------------------------------------------------------


def receiver_tag(lon, lat, hours=4, detect=True):
    times_ = pd.date_range("2023-08-01", periods=hours, freq="1D")
    deployment = np.array([7] * 1 if detect else [], dtype=int)
    acoustic_ds = xr.Dataset(
        coords={"time": ("time", times_[: deployment.size])},
        data_vars={"deployment_id": ("time", deployment)},
    )
    stations = xr.Dataset(
        coords={"deployment_id": ("deployment_id", [7])},
        data_vars={
            "deploy_time": ("deployment_id", [pd.Timestamp("2023-07-01")]),
            "recover_time": ("deployment_id", [pd.Timestamp("2023-09-01")]),
            "deploy_longitude": ("deployment_id", [lon]),
            "deploy_latitude": ("deployment_id", [lat]),
        },
    )
    return xr.DataTree.from_dict({"acoustic": acoustic_ds, "stations": stations})


def boundary_receiver(leaves, radius_m=3000.0):
    """A fine leaf and a coarse leaf both reached by the disc around the fine centre."""
    radius_deg = np.degrees(radius_m / 6378137.0)  # same conversion as the uniform code
    for fine in np.flatnonzero(~leaves.blocked & (leaves.levels == 12)):
        sel = acoustic._cone_leaves(
            leaves.zuniq, (leaves.lon[fine], leaves.lat[fine]), radius_deg, "WGS84"
        )
        coarse = np.flatnonzero(sel & ~leaves.blocked & (leaves.levels == 10))
        if coarse.size and sel.sum() > 2:
            return fine, coarse[0]
    raise AssertionError("no leaf at the boundary of two levels in the fixture")


def test_reception_masks_on_leaves_follow_the_level_of_each_leaf(grid, leaves):
    fine, coarse = boundary_receiver(leaves)
    lon, lat = leaves.lon[fine], leaves.lat[fine]
    stations = receiver_tag(lon, lat)["stations"].to_dataset()
    masks = acoustic.deployment_reception_masks(
        stations, grid[["zuniq"]], ureg.Quantity(3.0, "km")
    )
    assert masks.dims == ("deployment_id", "cells") and "zuniq" not in masks.coords
    sel = masks.sel(deployment_id=7).values
    assert sel.sum() >= 2
    # reference: the leaf is selected when its own-level cell intersects the disc
    # (one cone_coverage per level, what the uniform grid does at its level)
    for level in np.unique(leaves.levels):
        cells, _, _ = healpix_geo.nested.cone_coverage(
            (lon, lat),
            3000.0 / 6378137.0 * 180 / np.pi,
            int(level),
            delta_depth=0,
            ellipsoid="WGS84",
            flat=True,
        )
        on = leaves.levels == level
        np.testing.assert_array_equal(sel[on], np.isin(leaves.ids[on], cells))
    # both the coarse and the fine leaf of the boundary are reached
    assert sel[fine] and sel[coarse]
    assert set(leaves.levels[sel]) >= {10, 12}


def test_reception_masks_one_level_equal_the_uniform_masks(flat):
    leaves = read_leaf_set(flat)
    k = int(np.flatnonzero(~leaves.blocked)[10])
    lon, lat = float(leaves.lon[k]), float(leaves.lat[k])
    stations = receiver_tag(lon, lat)["stations"].to_dataset()
    leaf = acoustic.deployment_reception_masks(
        stations, flat[["zuniq"]], ureg.Quantity(3.0, "km")
    )
    nested = th.make_cell_ids(leaves.ids, int(leaves.levels[0]), "WGS84")
    uniform = acoustic.buffer_points_cells(
        nested,
        acoustic.geographic_to_cartesian(
            lon=stations["deploy_longitude"],
            lat=stations["deploy_latitude"],
            rot={"lat": 0, "lon": 0},
            dim="deployment_id",
        ),
        buffer_size=3000.0,
        nside=2 ** int(leaves.levels[0]),
        ellipsoid="WGS84",
        intersect=True,
    )
    np.testing.assert_array_equal(leaf.values, uniform.values)
    assert leaf.values.sum() > 1


@pytest.mark.parametrize("nondetections", ["mask", "ignore"])
def test_emission_probability_on_leaves(grid, leaves, nondetections):
    fine, coarse = boundary_receiver(leaves)
    lon, lat = leaves.lon[fine], leaves.lat[fine]
    tag = receiver_tag(lon, lat, hours=3)
    g = grid[["mask"]].assign_coords(
        time=("time", pd.date_range("2023-08-01", periods=3, freq="1D"))
    )
    # time bounds: one-day steps (as the grid of the pipeline)
    out = acoustic.emission_probability(
        tag, g, ureg.Quantity(2.0, "km"), nondetections=nondetections
    )["acoustic"]
    assert out.dims == ("time", "cells")
    inside = (
        acoustic.deployment_reception_masks(
            tag["stations"].to_dataset(), g[["zuniq"]], ureg.Quantity(2.0, "km")
        )
        .sel(deployment_id=7)
        .values
        & ~leaves.blocked
    )
    p = out.values
    # normalised over all leaves, then masked (as the uniform term): a land leaf in
    # range takes its share away
    assert (np.nansum(p, 1) <= 1.0 + 1e-12).all() and (np.nansum(p, 1) > 0.3).all()
    # the day of the detection: only the leaves in range, all equal (a likelihood)
    assert (p[0, ~inside & ~leaves.blocked] == 0).all()
    assert np.allclose(p[0, inside], p[0, inside][0])
    if nondetections == "mask":
        # a day without detection excludes the leaves in range, the others are equal
        # (NaN: what the uniform term gives to the cells it excludes)
        assert np.isnan(p[1, inside]).all()
        others = ~inside & ~leaves.blocked
        assert np.allclose(p[1, others], p[1, others][0])
        assert out["has_pdf_acoustic"].values.tolist() == [1, 1, 1]
    else:
        assert out["has_pdf_acoustic"].values.tolist() == [1, 0, 0]
    assert inside[fine]


# --------------------------------------------------------------------------
# combination and regression against the uniform pipeline
# --------------------------------------------------------------------------


def test_one_level_temperature_and_bathy_match_the_uniform_pipeline(flat):
    """The leaf terms and the uniform ones, on the same cells, give the same numbers."""
    leaves = read_leaf_set(flat)
    water = ~leaves.blocked
    rng = np.random.default_rng(5)
    diff = rng.normal(0, 1.5, (3, len(leaves)))
    diff[:, ~water] = np.nan
    diff_leaf = xr.DataArray(
        diff,
        dims=("time", "cells"),
        coords={"time": times(3), "zuniq": ("cells", leaves.zuniq)},
    )
    shares = {float(k[1:]): k for k in ("d20", "d40", "d60", "d80", "d100", "d120")}
    terms = {
        "pdf": lt.temperature_term(diff_leaf, flat, differences_std=STD),
        "pdf_bathy": lt.bathy_term(
            fish([15.0, 55.0, 90.0]), flat, filled_depth_std_m=5, shares=shares
        ),
    }
    got = lt.emission_on_leaves(flat, terms)

    # the uniform path: the same arrays on the nested cells of the same level
    level = int(leaves.levels[0])
    uni = (
        diff_leaf.rename(cells="cells")
        .drop_vars("zuniq")
        .assign_coords(cell_ids=("cells", leaves.ids.astype("int64"), {"level": level}))
    )
    pdf_u = normal(uni, mean=0, std=STD, dims=["cells"])
    bathy_u = (
        terms["pdf_bathy"]
        .drop_vars("zuniq")
        .assign_coords(cell_ids=("cells", leaves.ids.astype("int64"), {"level": level}))
    )
    ds_u = xr.Dataset(
        {"pdf": pdf_u, "pdf_bathy": bathy_u, "mask": ("cells", water)},
        coords={
            "has_pdf_temperature": ("time", [1, 1, 1]),
            "longitude": ("cells", leaves.lon, {"standard_name": "longitude"}),
            "latitude": ("cells", leaves.lat, {"standard_name": "latitude"}),
        },
    )
    ref = combine_emission_pdf(ds_u)["pdf_normalized"]
    a = got["pdf_normalized"].values
    b = ref.values
    np.testing.assert_allclose(a[:, water], b[:, water], rtol=1e-12, atol=0)
    # the descriptors of the leaves are not terms
    assert "depth_mean" not in got.data_vars and "wet_fraction" in got
    np.testing.assert_allclose(np.nansum(a, 1), 1.0)


def test_combination_neutralises_the_steps_without_evidence(grid, leaves):
    n = 5
    diff = xr.DataArray(
        np.full((n, len(leaves)), np.nan),
        dims=("time", "cells"),
        coords={"time": times(n), "zuniq": ("cells", leaves.zuniq)},
    )
    diff[:4] = 0.5  # no model value at the last step
    terms = {
        "pdf": lt.temperature_term(diff, grid, differences_std=STD),
        "pdf_bathy": lt.bathy_term(
            fish([60.0, 60.0, 60.0, np.nan, 60.0]), grid, filled_depth_std_m=10
        ),
    }
    with pytest.warns(UserWarning, match="no evidence"):
        out = lt.emission_on_leaves(grid, terms)["pdf_normalized"]
    water = ~leaves.blocked
    bathy_only = terms["pdf_bathy"].values[4, water]
    np.testing.assert_allclose(out.values[4, water], bathy_only / bathy_only.sum())
    # step 3: the temperature alone (bathy neutral)
    temp_only = terms["pdf"].values[3, water]
    np.testing.assert_allclose(out.values[3, water], temp_only / temp_only.sum())


# --------------------------------------------------------------------------
# end to end
# --------------------------------------------------------------------------


def test_terms_to_track_end_to_end(
    grid, leaves, tmp_path, synthetic_astronomy
):  # noqa: F811
    n_steps = 4
    water = ~leaves.blocked
    t = times(n_steps)
    centre = np.array([3.05, 51.27])
    # temperature: the tag temperature is the one at the release leaf, the model
    # decreases to the east
    rng = np.random.default_rng(1)
    diff = (leaves.lon - centre[0])[None, :] * 20 + rng.normal(
        0, 0.1, (n_steps, len(leaves))
    )
    diff[:, ~water] = np.nan
    temperature = lt.temperature_term(
        xr.DataArray(
            diff,
            dims=("time", "cells"),
            coords={"time": t, "zuniq": ("cells", leaves.zuniq)},
        ),
        grid,
        differences_std=1.0,
    )
    consts = th.harmonic_constants_dataset(
        random_constants(leaves, 2),
        ["M2", "S2", "K1", "O1"],
        th.make_leaf_ids(leaves.zuniq, "WGS84"),
    )
    eta = th.predict_tide(consts, t.values)
    eta = xr.DataArray(
        np.nan_to_num(eta.values),
        dims=("time", "cells"),
        coords={"time": t, "zuniq": ("cells", leaves.zuniq)},
    )
    bathy_term = lt.bathy_term(
        fish([40.0, 60.0, 80.0, 60.0]),
        grid,
        filled_depth_std_m=10,
        ssh=eta,
        margin_m=5.0,
    )
    pos = {"longitude": centre[0], "latitude": centre[1]}
    initial = normal_at(grid, pos, 8.0)
    final = normal_at(grid, {"longitude": 3.0, "latitude": 51.3}, 8.0)
    # tide of a tag on the seabed over the whole record
    record = _synthetic_record(consts, int(np.flatnonzero(water)[10]), days=n_steps)
    tide = lt.tide_term(record, consts, grid, sigma=0.3)
    acoustic_term = acoustic.emission_probability(
        receiver_tag(*centre, hours=n_steps),
        grid[["mask"]].assign_coords(time=("time", t)),
        ureg.Quantity(5.0, "km"),
        nondetections="mask",
    )["acoustic"]
    emission = lt.emission_on_leaves(
        grid,
        {
            "pdf": temperature,
            "pdf_bathy": bathy_term,
            "pdf_tide": tide.assign_coords(time=t),
            "acoustic": acoustic_term,
        },
        initial=initial,
        final=final,
    )
    # NaN only where the acoustic term excludes a leaf (what the uniform term does)
    product = emission["pdf_normalized"].values[:, water]
    assert (np.isfinite(product) | np.isnan(acoustic_term.values[:, water])).all()
    assert np.isfinite(product).any(axis=1).all()
    emission = emission.assign_coords(time=t)
    combined = emission.rename(pdf_normalized="pdf")
    root = str(tmp_path / "run.zarr")
    runstore.write_step(combined, root, "combined")
    helpers.optimize_pdf(
        ds=combined,
        adjustment_factor=1.0,
        truncate=None,
        maximum_speed=ureg.Quantity(150, "km/day"),
        tolerance=5.0,
        conv_method="HealpixAnalyseMixedConv",
        land_handling="none",
        save_parameters=True,
        target_root=root,
    )
    chunks = {"time": 1, "cells": -1}
    states = helpers.compute_states(target_root=root, chunks=chunks)
    tracks = helpers.decode_trajectories(
        target_root=root, chunks=chunks, track_modes=["viterbi_healpix"]
    )
    s = states["states"].fillna(0).transpose("time", "cells")
    assert np.isfinite(s.values).all()
    np.testing.assert_allclose(s.sum("cells").values, 1.0)
    assert (s.values[:, leaves.blocked] == 0).all()
    (track,) = tracks.trajectories
    pos_idx = np.searchsorted(leaves.zuniq, track.df["zuniq"].to_numpy())
    assert not leaves.blocked[pos_idx].any()
    assert len(pos_idx) == n_steps
