"""Outputs on a mixed-level grid: density, stuck leaves, the end constraint.

The leaf sets are the ones of ``test_mixed_kernels`` (level 7 with a refined
river). References are computed in the tests from ``healpix_analyse`` public
functions, dense operators and numpy, never from the helpers under test.
"""

import inspect
import json
import warnings

import healpix_analyse
import healpix_geo.nested
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from pint_xarray import unit_registry as ureg

from pangeo_fish import helpers, mixed, runstore
from pangeo_fish.hmm.mixed import MixedWaterKernels
from pangeo_fish.mixed import read_leaf_set
from pangeo_fish.pdf import combine_emission_pdf
from pangeo_fish.sigma import DEFAULT_SIGMA_MIN_KM
from pangeo_fish.tests.test_decode_mixed import emission_for, random_inputs
from pangeo_fish.tests.test_mixed_helpers import (
    CHUNKS,
    STEPS,
    fit,
    make_emission,
)
from pangeo_fish.tests.test_mixed_kernels import (
    SIGMA_KM,
    dense,
    make_ds,
    touching_pairs,
)

pytestmark = [
    pytest.mark.filterwarnings('ignore:A "predictor_index" entry:RuntimeWarning'),
    # the fits below run on toy leaf sets (level 7 leaves, 55 km wide): their
    # sigmas leave leaves stuck, which is what the warning is for. The tests of
    # the warning catch it, and the tests that must not warn turn it into an error.
    pytest.mark.filterwarnings("ignore:Stuck leaves"),
]


def area_km2(levels):
    """Leaf areas from the per-level cell area of the library (one level at a time)."""
    return (
        np.array(
            [
                healpix_analyse.healpix_cell_area(int(level), ellipsoid="WGS84")
                for level in levels
            ]
        )
        / 1e6
    )


def run_with_states(tmp_path, emission, name="run.zarr", **kwargs):
    root = str(tmp_path / name)
    runstore.write_step(emission, root, "combined")
    # random emissions: the fit runs to the upper bound of sigma, and says so
    with pytest.warns(UserWarning, match="upper bound"):
        params, _ = fit(
            emission,
            land_handling="none",
            save_parameters=True,
            target_root=root,
            **kwargs,
        )
    return root, params


# --- 1. mass and density ---------------------------------------------------------


@pytest.fixture(scope="module")
def mixed_run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("outputs")
    emission, leaves = make_emission()
    root, params = run_with_states(tmp, emission)
    states = helpers.compute_states(target_root=root, chunks=CHUNKS)
    return root, emission, leaves, params, states


def test_density_times_area_is_the_mass(mixed_run):
    """Fails if the density is not mass / WGS84 area of each leaf, in km-2."""
    _, _, leaves, _, states = mixed_run
    assert np.unique(leaves.levels).size == 2  # leaves of different sizes
    mass = states["states"].transpose("time", "cells")
    density = states["states_density"].transpose("time", "cells")
    np.testing.assert_allclose(mass.sum("cells").values, 1.0)
    area = area_km2(leaves.levels)
    assert area.min() < area.max()
    np.testing.assert_allclose(
        density.fillna(0).values * area, mass.fillna(0).values, rtol=1e-12
    )
    assert density.attrs["units"] == "km-2"
    assert "per km2" in density.attrs["long_name"]
    assert density.dims == mass.dims
    assert mass.attrs["long_name"] == "probability mass per leaf"


def test_density_is_not_the_mass_on_leaves_of_different_sizes(mixed_run):
    """Fails if the density is the mass: the ratio of two leaves is the ratio of their areas."""
    _, _, leaves, _, states = mixed_run
    mass = states["states"].isel(time=0).values
    density = states["states_density"].isel(time=0).values
    ok = np.isfinite(mass) & (mass > 0)
    ratio = mass[ok] / density[ok]
    np.testing.assert_allclose(ratio, area_km2(leaves.levels)[ok], rtol=1e-12)
    assert ratio.max() == pytest.approx(4 * ratio.min())  # one level = 4 x the area


def test_density_round_trips_through_the_run_store(mixed_run):
    root, _, leaves, _, states = mixed_run
    stored = runstore.open_step(root, "states")
    assert "states_density" in stored
    assert stored["states_density"].attrs["units"] == "km-2"
    assert stored["states_density"].dims == stored["states"].dims
    np.testing.assert_allclose(
        stored["states_density"].transpose("time", "cells").fillna(0).values,
        states["states_density"].transpose("time", "cells").fillna(0).values,
    )
    np.testing.assert_array_equal(stored["zuniq"].values, leaves.zuniq)


def test_open_mixed_distributions_without_resampler(mixed_run, monkeypatch):
    root, _, _, _, _ = mixed_run
    monkeypatch.setattr(
        runstore,
        "read_resampling_info",
        lambda *args, **kwargs: {
            "bbox": {"longitude": [9.5, 10.5], "latitude": [44.5, 45.5]},
            "resolution_2D": [3, 3],
            "ellipsoid": "WGS84",
            "refinement_level": 8,
        },
    )

    def unexpected_resampler(name):
        pytest.fail(f"Mixed distributions requested {name}")

    monkeypatch.setattr(helpers, "_resampler", unexpected_resampler)
    ds = helpers.open_distributions(
        target_root=root, storage_options=None, chunks=CHUNKS
    )
    assert ds["states_density"].dims == ("time", "latitude", "longitude")
    assert ds["states_density"].notnull().any().compute().item()


def test_deleting_the_states_step_deletes_the_density_too(tmp_path):
    emission, _ = make_emission()
    (tmp_path / "p.zarr").mkdir()
    root, _ = run_with_states(tmp_path, emission, name="p.zarr/T/e")
    helpers.compute_states(target_root=root, chunks=CHUNKS)
    assert "states_density" in runstore.open_step(root, "states")
    runstore.delete_from_step(root, "states")
    run = runstore.open_run(root)
    assert "states" not in run and "states_density" not in run


def test_density_can_be_switched_off_on_a_mixed_grid(tmp_path):
    emission, _ = make_emission()
    root, _ = run_with_states(tmp_path, emission)
    states = helpers.compute_states(
        target_root=root, chunks=CHUNKS, density=False, save=False
    )
    assert "states_density" not in states


def uniform_run(tmp_path):
    from pangeo_fish.tests.test_optimize_pdf_multisigma import LEVEL, N_STEPS

    centre = healpix_geo.nested.lonlat_to_healpix(
        np.array([-5.0]), np.array([48.0]), LEVEL, ellipsoid="WGS84"
    )
    ring = np.asarray(
        healpix_geo.nested.kth_neighbourhood(
            np.asarray(centre, dtype=np.uint64), LEVEL, 12
        )
    )[0]
    cells = np.unique(ring[ring >= 0].astype(np.uint64))
    lon, lat = healpix_geo.nested.healpix_to_lonlat(cells, LEVEL, ellipsoid="WGS84")
    pdf = []
    for step in range(N_STEPS):
        d2 = (lon - (lon.mean() - 0.45 + 0.3 * step)) ** 2 + (lat - lat.mean()) ** 2
        p = np.exp(-d2 / (2 * 0.5**2))
        pdf.append(p / p.sum())
    pdf = np.asarray(pdf)
    import pandas as pd

    ds = xr.Dataset(
        coords={
            "cell_ids": ("cells", cells.astype("int64")),
            "time": ("time", pd.date_range("2022-06-13", periods=N_STEPS)),
        },
        data_vars={
            "pdf": (("time", "cells"), pdf),
            "initial": ("cells", pdf[0]),
            "mask": ("cells", np.ones(cells.size, dtype=bool)),
        },
    )
    ds["cell_ids"].attrs.update(
        {
            "grid_name": "healpix",
            "level": LEVEL,
            "indexing_scheme": "nested",
            "ellipsoid": "WGS84",
        }
    )
    ds = ds.assign_coords(
        latitude=("cells", lat, {"standard_name": "latitude"}),
        longitude=("cells", lon, {"standard_name": "longitude"}),
    )
    root = str(tmp_path / "uniform.zarr")
    runstore.write_step(ds, root, "combined")
    helpers.optimize_pdf(
        ds=ds,
        adjustment_factor=5,
        truncate=4.0,
        maximum_speed=ureg.Quantity(60, "km / day"),
        tolerance=0.05,
        conv_method="FFTConv",
        save_parameters=True,
        target_root=root,
    )
    return root, LEVEL, cells.size


@pytest.mark.filterwarnings("ignore:sigma .* is below half a pixel")
def test_uniform_grid_output_is_unchanged_by_default(tmp_path):
    """Fails if the uniform output gains a variable or the floor logic touches it."""
    root, level, n = uniform_run(tmp_path)
    states = helpers.compute_states(
        target_root=root, chunks={"time": 1, "cells": -1}, save=False
    )
    assert list(states.data_vars) == ["states"]
    params = runstore.read_parameters(root)
    assert "sigma_floor" not in params
    assert "stuck_leaves" not in params
    # on request: the same mass divided by the (equal) cell area
    dense_ = helpers.compute_states(
        target_root=root, chunks={"time": 1, "cells": -1}, save=False, density=True
    )
    area = healpix_analyse.healpix_cell_area(level, ellipsoid="WGS84") / 1e6
    np.testing.assert_allclose(
        dense_["states_density"].fillna(0).values * area,
        dense_["states"].fillna(0).values,
        rtol=1e-12,
    )
    assert dense_["states_density"].attrs["units"] == "km-2"
    assert dense_["states"].shape[-1] == n


# --- 2. stuck leaves ----------------------------------------------------------


def with_refined_blocked_leaves(ds, n=2):
    """``ds`` with ``n`` blocked leaves split in four (finer, but land)."""
    leaves = read_leaf_set(ds)
    blocked = np.flatnonzero(leaves.blocked)[:n]
    keep = np.ones(len(leaves), dtype=bool)
    keep[blocked] = False
    levels = list(leaves.levels[keep])
    ids = list(leaves.ids[keep])
    wet = list(~leaves.blocked[keep])
    for k in blocked:
        for child in range(4):
            levels.append(int(leaves.levels[k]) + 1)
            ids.append(4 * int(leaves.ids[k]) + child)
            wet.append(False)
    zuniq = healpix_geo.nested.to_zuniq(
        np.array(ids, dtype="uint64"), np.array(levels, dtype="uint8")
    )
    order = np.argsort(zuniq)
    out = xr.Dataset(coords={"zuniq": ("cells", zuniq[order], {"ellipsoid": "WGS84"})})
    out["mask"] = ("cells", np.array(wet)[order])
    return out


def emission_on(ds, steps=STEPS, seed=3, pdf=None, initial=None):
    leaves = read_leaf_set(ds)
    first, second = touching_pairs(leaves)
    water = ~leaves.blocked[first] & ~leaves.blocked[second]
    rnd_pdf, rnd_initial = random_inputs(leaves, steps, seed, zeros=False)
    return emission_for(
        leaves,
        rnd_pdf if pdf is None else pdf,
        rnd_initial if initial is None else initial,
        None,
        wet_fraction=("cells", np.ones(len(leaves))),
        water_contact_from=("water_contacts", leaves.zuniq[first[water]]),
        water_contact_to=("water_contacts", leaves.zuniq[second[water]]),
    )


@pytest.fixture(scope="module")
def coarse_water_fine_land():
    """Water leaves of level 7 only; the finest leaves are land."""
    ds = with_refined_blocked_leaves(make_ds(river=False))
    emission = emission_on(ds)
    return emission, read_leaf_set(emission)


def spying_search(monkeypatch):
    """Record the bounds the search is given."""
    seen = []
    original = helpers.EagerBoundsSearch.__init__

    def init(self, estimator, param_bounds, **kwargs):
        seen.append(tuple(float(v) for v in param_bounds))
        original(self, estimator, param_bounds, **kwargs)

    monkeypatch.setattr(helpers.EagerBoundsSearch, "__init__", init)
    return seen


def nearest_water_distance_m(leaves, land_handling="lattice"):
    """The shortest distance a water leaf moves through water, from the library.

    Same distances as the kernel (``multiorder_obstacle_distances``, lattice
    corrected), not the centre-to-centre spacing: the nearest leaf may be land.
    """
    distances = healpix_analyse.multiorder_obstacle_distances(
        leaves.levels,
        leaves.ids,
        max_distance_m=1.0e6,
        correction="lattice" if land_handling == "lattice" else "none",
        blocked=leaves.blocked,
        open_fraction=leaves.wet_fraction,
        passages=leaves.contacts,
        ellipsoid="WGS84",
        shortest_path="scipy",
    )
    off = distances.target != distances.source
    nearest = np.full(len(leaves), np.inf)
    np.minimum.at(nearest, distances.source[off], distances.distance[off])
    return nearest[~leaves.blocked].min()


def dense_leaving(operator):
    """Reference: share of the mass that leaves each leaf, from the dense operator."""
    matrix = dense(operator)  # rows are targets, a column is a source
    return 1.0 - np.diag(matrix) / matrix.sum(axis=0)


def stuck_run(emission, **kwargs):
    """A fit whose warnings about stuck leaves are returned with the parameters."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        params, _ = fit(emission, land_handling="none", **kwargs)
    return params, [w for w in caught if "Stuck leaves" in str(w.message)]


def test_leaving_mass_is_one_minus_the_diagonal(coarse_water_fine_land):
    _, leaves = coarse_water_fine_land
    kernels = MixedWaterKernels(leaves)
    for sigma in (10.0, 16.0, 30.0):
        operator = kernels.operator(sigma)
        water = ~leaves.blocked  # a blocked leaf has an empty column (0 / 0 here)
        np.testing.assert_allclose(
            mixed.leaving_mass(operator)[water],
            dense_leaving(operator)[water],
            atol=1e-14,
        )


def test_a_sigma_below_the_real_water_distance_leaves_every_leaf_stuck(
    coarse_water_fine_land,
):
    """Fails if the distance used is the nominal spacing (the nearest leaf is land)."""
    emission, leaves = coarse_water_fine_land
    reach = nearest_water_distance_m(leaves) / 1000.0  # km, through water
    truncate = 4.0
    sigma = 0.9 * reach / truncate  # the kernel radius does not reach any other leaf
    # the nominal centre-to-centre spacing of the finest leaves is much shorter
    nominal = healpix_analyse.leaf_spacing(zuniq=leaves.zuniq, ellipsoid="WGS84")
    assert nominal.min() / 1000.0 < 0.9 * reach
    kernels = MixedWaterKernels(leaves)
    result = mixed.stuck_leaves(kernels, sigma_km=sigma)
    n_water = int((~leaves.blocked).sum())
    assert result["n_water"] == n_water
    assert result["n_stuck"] == n_water
    assert result["stuck_area_share"] == pytest.approx(1.0)
    assert result["max_stuck_level"] == 7
    # the operator is the identity on the water leaves
    water = np.flatnonzero(~leaves.blocked)
    matrix = dense(kernels.operator(sigma))[np.ix_(water, water)]
    np.testing.assert_array_equal(matrix, np.eye(water.size))
    # the fit warns, once, and records it
    with pytest.warns(UserWarning, match="Stuck leaves") as caught:
        params, _ = fit(
            emission, land_handling="none", maximum_speed=ureg.Quantity(sigma, "km/day")
        )
    assert len([w for w in caught if "Stuck leaves" in str(w.message)]) == 1
    entry = params["stuck_leaves"]["0"]
    assert entry["n_stuck"] == n_water
    assert entry["stuck_by_level"] == {"7": n_water}
    assert entry["fixed"] is False
    assert entry["sigma_km"] == pytest.approx(params["sigma"][0])
    json.dumps(params["stuck_leaves"])  # plain numbers, strings and lists


def test_a_sigma_above_it_leaves_none_stuck_and_does_not_warn(coarse_water_fine_land):
    emission, leaves = coarse_water_fine_land
    kernels = MixedWaterKernels(leaves)
    assert mixed.stuck_leaves(kernels, sigma_km=60.0)["n_stuck"] == 0
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*Stuck leaves.*")
        params, _ = fit(
            emission,
            land_handling="none",
            sigma_min=ureg.Quantity(60, "km"),
            maximum_speed=ureg.Quantity(400, "km/day"),
        )
    assert params["sigma"][0] >= 60.0
    entry = params["stuck_leaves"]["0"]
    assert entry["n_stuck"] == 0 and entry["max_stuck_level"] is None
    assert entry["stuck_by_level"] == {}


def test_the_search_range_is_not_touched(coarse_water_fine_land, monkeypatch):
    """The lower bound stays the default 0.6371 km on a mixed grid."""
    emission, _ = coarse_water_fine_land
    seen = spying_search(monkeypatch)
    stuck_run(emission, maximum_speed=ureg.Quantity(400, "km/day"))
    assert seen[0][0] == pytest.approx(DEFAULT_SIGMA_MIN_KM)
    assert inspect.signature(helpers.optimize_pdf).parameters["sigma_min"].default == (
        DEFAULT_SIGMA_MIN_KM
    )


@pytest.mark.parametrize("land_handling", ["lattice", "none"])
def test_only_the_coarse_sea_leaves_are_stuck(land_handling):
    """Level 7 leaves stuck, the finer river leaves (level 8) moving: counts and
    area share per level, from the dense operator and the leaf areas."""
    emission, leaves = make_emission()
    kernels = MixedWaterKernels(leaves, land_handling=land_handling)
    sigma = 9.0
    operator = kernels.operator(sigma)
    water = ~leaves.blocked
    left = dense_leaving(operator)
    expected = water & (left < 1e-2)
    result = mixed.stuck_leaves(kernels, sigma_km=sigma)
    levels = np.asarray(leaves.levels)
    assert set(levels[water]) == {7, 8}
    assert (levels[expected] == 7).all() and (levels[water & ~expected] == 8).all()
    n7, n8 = int(((levels == 7) & water).sum()), int(((levels == 8) & water).sum())
    assert n7 > 0 and n8 > 0
    assert result["stuck_by_level"] == {"7": int(expected.sum())}
    assert result["water_by_level"] == {"7": n7, "8": n8}
    assert result["n_stuck"] == int(expected.sum()) < result["n_water"] == n7 + n8
    area = area_km2(levels) * leaves.wet_fraction  # the water area of a leaf
    assert result["stuck_area_share"] == pytest.approx(
        area[expected].sum() / area[water].sum()
    )
    assert result["stuck_area_km2"] == pytest.approx(area[expected].sum())
    assert result["max_stuck_level"] == 7
    # a larger threshold counts more leaves, a smaller one fewer
    assert (
        mixed.stuck_leaves(kernels, sigma_km=sigma, threshold=0.5)["n_stuck"]
        >= result["n_stuck"]
    )
    assert (
        mixed.stuck_leaves(kernels, sigma_km=sigma, threshold=1e-12)["n_stuck"]
        <= result["n_stuck"]
    )


def test_the_largest_level_with_stuck_leaves():
    """At a smaller sigma some of the finer river leaves are stuck too."""
    _, leaves = make_emission()
    kernels = MixedWaterKernels(leaves)
    sigma = 7.2
    expected = (~leaves.blocked) & (dense_leaving(kernels.operator(sigma)) < 1e-2)
    levels = np.asarray(leaves.levels)
    assert {7, 8} <= set(levels[expected])
    result = mixed.stuck_leaves(kernels, sigma_km=sigma)
    assert result["max_stuck_level"] == 8
    assert result["stuck_by_level"] == {
        "7": int((expected & (levels == 7)).sum()),
        "8": int((expected & (levels == 8)).sum()),
    }


def test_stuck_leaves_takes_an_operator_or_kernels(coarse_water_fine_land):
    _, leaves = coarse_water_fine_land
    kernels = MixedWaterKernels(leaves)
    by_kernels = mixed.stuck_leaves(kernels, sigma_km=20.0)
    by_operator = mixed.stuck_leaves(kernels.operator(20.0), leaves)
    assert by_operator["sigma_km"] is None
    assert {k: v for k, v in by_kernels.items() if k != "sigma_km"} == {
        k: v for k, v in by_operator.items() if k != "sigma_km"
    }
    with pytest.raises(ValueError, match="sigma_km is required"):
        mixed.stuck_leaves(kernels)
    with pytest.raises(ValueError, match="leaves is required"):
        mixed.stuck_leaves(kernels.operator(20.0))


def stamped(emission, index, bounds, kinds, hourly=False):
    ds = emission.assign(predictor_index=("time", np.asarray(index, dtype=np.int32)))
    if hourly:
        ds = ds.assign_coords(
            time=pd.date_range("2025-01-01", periods=len(index), freq="1h")
        )
    return ds.assign_attrs(sigma_bounds=bounds, predictor_kinds=kinds)


def test_a_fixed_sigma_is_checked_at_its_per_step_value(coarse_water_fine_land):
    """Hourly steps: ``fixed_sigma_km_per_day`` is converted with sqrt(step / 1 day).
    The per-day value (45 km) leaves nothing stuck, the per-step one (about 9.2 km)
    leaves every level 7 leaf stuck: a diagnostic that confuses them fails."""
    emission, leaves = coarse_water_fine_land
    per_day = 45.0
    per_step = per_day * np.sqrt(1.0 / 24.0)
    ds = stamped(
        emission,
        [0, 0, 1, 1, 1],
        {
            "0": {"max_speed_km_per_day": 4000.0},
            "1": {"fixed_sigma_km_per_day": per_day},
        },
        ["alive", "carcass"],
        hourly=True,
    )
    params, caught = stuck_run(ds)
    assert params["fixed_sigma"]["1"] == pytest.approx(per_step)
    entry = params["stuck_leaves"]["1"]
    assert entry["fixed"] is True and entry["behaviour"] == "carcass"
    assert entry["sigma_km"] == pytest.approx(per_step)
    n_water = int((~leaves.blocked).sum())
    assert entry["n_stuck"] == n_water
    kernels = MixedWaterKernels(leaves)
    assert mixed.stuck_leaves(kernels, sigma_km=per_day)["n_stuck"] == 0
    assert mixed.stuck_leaves(kernels, sigma_km=per_step)["n_stuck"] == n_water
    assert len(caught) == 1 and "'carcass'" in str(caught[0].message)
    assert "fixed" in str(caught[0].message)


def test_each_behaviour_has_its_own_diagnostic(coarse_water_fine_land):
    """Two behaviours: one searched (fast), one with a small speed bound."""
    emission, leaves = coarse_water_fine_land
    ds = stamped(
        emission,
        [0, 0, 1, 1, 1],
        {"0": {"max_speed_km_per_day": 400.0}, "1": {"max_speed_km_per_day": 8.0}},
        ["alive", "resting"],
    )
    params, caught = stuck_run(ds)
    assert sorted(params["stuck_leaves"]) == ["0", "1"]
    fast, slow = params["stuck_leaves"]["0"], params["stuck_leaves"]["1"]
    assert slow["sigma_km"] == pytest.approx(params["sigma"][1])
    assert slow["sigma_km"] <= 8.0
    assert slow["n_stuck"] == slow["n_water"] and slow["behaviour"] == "resting"
    assert fast["sigma_km"] == pytest.approx(params["sigma"][0])
    assert fast["sigma_km"] > 60.0 and fast["n_stuck"] == 0
    assert fast["fixed"] is False and slow["fixed"] is False
    # one warning for the call, which names the stuck behaviour only
    assert len(caught) == 1
    text = str(caught[0].message)
    assert "predictor value 1" in text and "predictor value 0" not in text


def test_one_warning_lists_every_stuck_behaviour(coarse_water_fine_land):
    emission, _ = coarse_water_fine_land
    ds = stamped(
        emission,
        [0, 0, 1, 1, 1],
        {"0": {"max_speed_km_per_day": 6.0}, "1": {"max_speed_km_per_day": 8.0}},
        ["alive", "resting"],
    )
    params, caught = stuck_run(ds)
    assert all(params["stuck_leaves"][k]["n_stuck"] > 0 for k in ("0", "1"))
    assert len(caught) == 1
    text = str(caught[0].message)
    assert "predictor value 0" in text and "predictor value 1" in text


def test_the_diagnostic_is_recorded_in_the_run_and_reuses_the_kernels(
    coarse_water_fine_land, tmp_path, monkeypatch
):
    emission, _ = coarse_water_fine_land
    builds = []
    original = MixedWaterKernels._build

    def counting(self, sigma_m):
        builds.append(sigma_m)
        return original(self, sigma_m)

    monkeypatch.setattr(MixedWaterKernels, "_build", counting)
    root = str(tmp_path / "stuck.zarr")
    runstore.write_step(emission, root, "combined")
    seen = []
    original_diag = helpers._stuck_leaves_by_sigma

    def spy(*args, **kwargs):
        seen.append(len(builds))
        out = original_diag(*args, **kwargs)
        seen.append(len(builds))
        return out

    monkeypatch.setattr(helpers, "_stuck_leaves_by_sigma", spy)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        params, _ = fit(
            emission,
            land_handling="none",
            save_parameters=True,
            target_root=root,
            maximum_speed=ureg.Quantity(400, "km/day"),
        )
    assert seen[1] == seen[0]  # the operator of the fitted sigma came from the cache
    stored = runstore.read_parameters(root)
    assert stored["stuck_leaves"] == params["stuck_leaves"]


def test_uniform_grids_have_no_diagnostic_and_no_warning(tmp_path):
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*[Ss]tuck.*")
        warnings.filterwarnings("ignore", message="sigma .* is below half a pixel")
        root, _, _ = uniform_run(tmp_path)
    params = runstore.read_parameters(root)
    assert "stuck_leaves" not in params and "sigma_floor" not in params


# --- 3. the end constraint -------------------------------------------------------


@pytest.fixture(scope="module")
def end_run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("final")
    base = make_ds(wet=True, river=True)
    leaves = read_leaf_set(base)
    emission = emission_on(base, steps=STEPS, seed=11)
    emission["pdf"] = emission["pdf"].where(emission["mask"], 0.0)
    free = np.flatnonzero(~leaves.blocked)
    final = np.zeros(len(leaves))
    final[free[[3, 4]]] = [0.7, 0.3]
    raw = (
        emission[["pdf", "initial", "mask"]]
        .assign(final=("cells", final))
        .assign_coords(
            latitude=("cells", leaves.lat, {"standard_name": "latitude"}),
            longitude=("cells", leaves.lon, {"standard_name": "longitude"}),
        )
    )
    before = emission["pdf"].values.copy()
    combined = combine_emission_pdf(raw).rename(pdf_normalized="pdf")
    # the end constraint is multiplied into a copy, not into the term itself
    np.testing.assert_array_equal(emission["pdf"].values, before)
    # the leaf-set variables go with the combined emission (not through the product)
    combined = combined.assign(
        {
            name: emission[name]
            for name in ("wet_fraction", "water_contact_from", "water_contact_to")
        }
    )
    root = str(tmp / "end.zarr")
    runstore.write_step(combined, root, "combined")
    params, _ = fit(
        combined, land_handling="none", save_parameters=True, target_root=root
    )
    return root, emission, combined, leaves, final, params


def test_decoded_track_ends_in_the_support_of_the_final_distribution(end_run):
    """Fails if ``final`` does not reach the Viterbi decoder."""
    root, _, _, leaves, final, _ = end_run
    tracks = helpers.decode_trajectories(
        target_root=root, chunks=CHUNKS, track_modes=["viterbi_healpix"], save=False
    )
    (track,) = tracks.trajectories
    last = np.searchsorted(leaves.zuniq, track.df["zuniq"].to_numpy()[-1])
    assert final[last] > 0
    # the same pdf without ``final`` does not end there (so the test can fail)
    free = ~leaves.blocked
    assert (free & (final == 0)).sum() > 0


def test_last_state_is_the_last_forward_state_times_final(end_run):
    """Fails if the last smoothed state is not proportional to forward * final."""
    root, emission, combined, leaves, final, params = end_run
    (sigma,) = params["sigma"]
    kernels = MixedWaterKernels(read_leaf_set(combined), land_handling="none")
    matrix = dense(kernels.operator(sigma))  # rows are targets
    pdf = emission["pdf"].transpose("time", "cells").values  # no final
    state = emission["initial"].values  # state 0 as given
    for t in range(1, STEPS):
        state = (matrix @ state) * pdf[t]
        state = state / state.sum()
    expected = state * final
    expected = expected / expected.sum()
    states = helpers.compute_states(target_root=root, chunks=CHUNKS, save=False)
    got = states["states"].transpose("time", "cells").fillna(0).values[-1]
    np.testing.assert_allclose(got, expected, atol=1e-10)
    assert (got[final == 0] == 0).all()
    # without the end constraint the last state would put mass elsewhere
    assert state[final == 0].sum() > 0.01


# --- 4. the initial step ---------------------------------------------------------


def test_first_emission_does_not_change_the_posterior_when_non_zero_at_the_release(
    tmp_path,
):
    """The filter takes ``initial`` as state 0. With a single release leaf (a delta),
    a first emission that is non-zero on that leaf (and different elsewhere)
    leaves the posterior as it is. This is not true of a spread ``initial``: see
    ``test_first_emission_is_not_multiplied_into_a_spread_initial``."""
    base = make_ds(wet=True, river=True)
    leaves = read_leaf_set(base)
    n = len(leaves)
    free = np.flatnonzero(~leaves.blocked)
    release = free[2]
    initial = np.zeros(n)
    initial[release] = 1.0
    pdf, _ = random_inputs(leaves, STEPS, 5, zeros=False)
    other = pdf.copy()
    other[0] = np.random.default_rng(1).uniform(0.05, 1.0, n)
    other[0, release] = 0.37  # non-zero at the release leaf, anything elsewhere
    outs = []
    for k, p in enumerate((pdf, other)):
        emission = emission_on(base, pdf=p, initial=initial)
        root = str(tmp_path / f"r{k}.zarr")
        runstore.write_step(emission, root, "combined")
        helpers.create_parameters(
            [SIGMA_KM],
            n_steps=STEPS,
            class_name="GaussianMixedHealpixAnalyse",
            save_parameters=True,
            target_root=root,
        )
        outs.append(
            helpers.compute_states(target_root=root, chunks=CHUNKS, save=False)[
                "states"
            ]
            .transpose("time", "cells")
            .fillna(0)
            .values
        )
    np.testing.assert_allclose(outs[0], outs[1], atol=1e-12)
    np.testing.assert_array_equal(outs[0][0], initial)
    # ... but a first emission that excludes the release leaf is not applied either:
    # the release stays (documented convention)
    zero = other.copy()
    zero[0, release] = 0.0
    emission = emission_on(base, pdf=zero, initial=initial)
    root = str(tmp_path / "r2.zarr")
    runstore.write_step(emission, root, "combined")
    helpers.create_parameters(
        [SIGMA_KM],
        n_steps=STEPS,
        class_name="GaussianMixedHealpixAnalyse",
        save_parameters=True,
        target_root=root,
    )
    states = helpers.compute_states(target_root=root, chunks=CHUNKS, save=False)
    first = states["states"].transpose("time", "cells").fillna(0).values[0]
    assert first[release] == pytest.approx(1.0)


def states_of(tmp_path, name, base, pdf, initial):
    emission = emission_on(base, pdf=pdf, initial=initial)
    root = str(tmp_path / f"{name}.zarr")
    runstore.write_step(emission, root, "combined")
    helpers.create_parameters(
        [SIGMA_KM],
        n_steps=STEPS,
        class_name="GaussianMixedHealpixAnalyse",
        save_parameters=True,
        target_root=root,
    )
    return (
        helpers.compute_states(target_root=root, chunks=CHUNKS, save=False)["states"]
        .transpose("time", "cells")
        .fillna(0)
        .values
    )


def test_first_emission_is_not_multiplied_into_a_spread_initial(tmp_path):
    """State 0 is ``initial`` as given; ``emission[0]`` only enters the score.

    With two release leaves (0.5 / 0.5) and ``emission[0]`` = 0.9 / 0.1 there,
    the posterior is the one of a flat first emission, and is NOT the one of the
    convention ``initial * emission[0]`` (0.9 / 0.1 at the start)."""
    base = make_ds(wet=True, river=True)
    leaves = read_leaf_set(base)
    n = len(leaves)
    first, second = np.flatnonzero(~leaves.blocked)[[2, 3]]
    initial = np.zeros(n)
    initial[[first, second]] = 0.5
    pdf, _ = random_inputs(leaves, STEPS, 5, zeros=False)
    skewed = pdf.copy()
    skewed[0] = 1.0
    skewed[0, [first, second]] = [0.9, 0.1]
    flat = pdf.copy()
    flat[0] = 1.0
    got = states_of(tmp_path, "skewed", base, skewed, initial)
    np.testing.assert_allclose(
        got, states_of(tmp_path, "flat", base, flat, initial), atol=1e-12
    )
    np.testing.assert_allclose(got[0, [first, second]].sum(), 1.0, atol=1e-12)
    # the other convention: release = normalised initial * emission[0]
    product = np.zeros(n)
    product[[first, second]] = [0.9, 0.1]
    other = states_of(tmp_path, "product", base, skewed, product)
    assert abs(got[0, first] - other[0, first]) > 0.05
    assert not np.allclose(got, other, atol=1e-3)


def test_water_area_is_the_wet_part_of_the_leaves():
    """Half-wet leaves count for half their area; the share stays in [0, 1]."""
    base = make_ds(wet=True, river=True)
    leaves = read_leaf_set(base)
    assert leaves.wet_fraction is not None and (leaves.wet_fraction < 1).any()
    kernels = MixedWaterKernels(leaves)
    result = mixed.stuck_leaves(kernels, sigma_km=2.0)
    water = ~leaves.blocked
    full = mixed.leaf_area_km2(leaves)
    assert result["water_area_km2"] == pytest.approx(
        (full * leaves.wet_fraction)[water].sum()
    )
    assert result["water_area_km2"] < full[water].sum()


def test_a_fixed_sigma_below_100_m_runs_to_the_end(coarse_water_fine_land):
    """0.45 km/day at hourly steps is 0.0919 km: the fit and the diagnostic accept it."""
    emission, _ = coarse_water_fine_land
    ds = stamped(
        emission,
        [0, 0, 1, 1, 1],
        {"0": {"max_speed_km_per_day": 4000.0}, "1": {"fixed_sigma_km_per_day": 0.45}},
        ["alive", "carcass"],
        hourly=True,
    )
    params, _ = stuck_run(ds)
    assert params["fixed_sigma"]["1"] == pytest.approx(0.45 * np.sqrt(1 / 24))
    assert params["stuck_leaves"]["1"]["sigma_km"] == pytest.approx(0.0918559, rel=1e-5)


def test_the_record_is_keyed_by_the_real_predictor_value(coarse_water_fine_land):
    """Only predictor value 1 is in the data: the record is under "1", a carcass."""
    emission, _ = coarse_water_fine_land
    ds = stamped(
        emission,
        [1, 1, 1, 1, 1],
        {"0": {"max_speed_km_per_day": 4000.0}, "1": {"fixed_sigma_km_per_day": 45.0}},
        ["alive", "carcass"],
        hourly=True,
    )
    params, _ = stuck_run(ds)
    assert list(params["stuck_leaves"]) == ["1"]
    entry = params["stuck_leaves"]["1"]
    assert entry["behaviour"] == "carcass" and entry["fixed"] is True
