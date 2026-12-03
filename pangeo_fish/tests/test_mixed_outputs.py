"""Outputs on a mixed-level grid: density, the sigma floor, the end constraint.

The leaf sets are the ones of ``test_mixed_kernels`` (level 7 with a refined
river). References are computed in the tests from ``healpix_analyse`` public
functions, dense operators and numpy, never from the helpers under test.
"""

import healpix_analyse
import healpix_geo.nested
import numpy as np
import pytest
import xarray as xr
from pint_xarray import unit_registry as ureg

from pangeo_fish import helpers, mixed, runstore
from pangeo_fish.hmm.mixed import MixedWaterKernels
from pangeo_fish.mixed import read_leaf_set
from pangeo_fish.pdf import combine_emission_pdf
from pangeo_fish.tests.test_decode_mixed import emission_for, random_inputs
from pangeo_fish.tests.test_mixed_helpers import (
    CHUNKS,
    METHOD,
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

pytestmark = pytest.mark.filterwarnings('ignore:A "predictor_index" entry:RuntimeWarning')


def area_km2(levels):
    """Leaf areas from the per-level cell area of the library (one level at a time)."""
    return (
        np.array(
            [healpix_analyse.healpix_cell_area(int(level), ellipsoid="WGS84") for level in levels]
        )
        / 1e6
    )


def run_with_states(tmp_path, emission, name="run.zarr", **kwargs):
    root = str(tmp_path / name)
    runstore.write_step(emission, root, "combined")
    params, _ = fit(
        emission, land_handling="none", save_parameters=True, target_root=root, **kwargs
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
    np.testing.assert_allclose(density.fillna(0).values * area, mass.fillna(0).values, rtol=1e-12)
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
    states = helpers.compute_states(target_root=root, chunks=CHUNKS, density=False, save=False)
    assert "states_density" not in states


def uniform_run(tmp_path):
    from pangeo_fish.tests.test_optimize_pdf_multisigma import LEVEL, N_STEPS

    centre = healpix_geo.nested.lonlat_to_healpix(
        np.array([-5.0]), np.array([48.0]), LEVEL, ellipsoid="WGS84"
    )
    ring = np.asarray(
        healpix_geo.nested.kth_neighbourhood(np.asarray(centre, dtype=np.uint64), LEVEL, 12)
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
    states = helpers.compute_states(target_root=root, chunks={"time": 1, "cells": -1}, save=False)
    assert list(states.data_vars) == ["states"]
    params = runstore.read_parameters(root)
    assert "sigma_floor" not in params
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


# --- 2. the sigma floor ----------------------------------------------------------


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


def test_floor_comes_from_the_water_leaves_only(coarse_water_fine_land):
    """Fails if blocked leaves count in the minimum spacing (the finest leaves are land)."""
    _, leaves = coarse_water_fine_land
    spacing = healpix_analyse.leaf_spacing(zuniq=leaves.zuniq, ellipsoid="WGS84") / 1e3
    assert spacing[leaves.blocked].min() < 0.8 * spacing[~leaves.blocked].min()
    assert mixed.wet_leaf_spacing_km(leaves) == pytest.approx(spacing[~leaves.blocked].min())
    assert mixed.wet_leaf_spacing_km(leaves) > spacing.min()


def test_the_floor_is_the_lower_bound_of_the_search(coarse_water_fine_land, monkeypatch):
    """Fails if the default lower bound is not spacing / truncate (raised above 0.6371 km)."""
    emission, leaves = coarse_water_fine_land
    seen = spying_search(monkeypatch)
    params, _ = fit(emission, land_handling="none", maximum_speed=ureg.Quantity(400, "km/day"))
    expected = mixed.wet_leaf_spacing_km(leaves) / 4.0  # truncate 4 by default
    assert expected > helpers.DEFAULT_SIGMA_MIN_KM
    assert seen[0][0] == pytest.approx(expected)
    floor = params["sigma_floor"]
    assert floor["applied"] is True
    assert floor["sigma_min_km"] == pytest.approx(expected)
    assert floor["spacing_min_km"] == pytest.approx(mixed.wet_leaf_spacing_km(leaves))
    assert floor["truncate"] == 4.0
    assert params["sigma"][0] >= expected - 1e-9


def test_the_truncate_of_the_run_sets_the_floor(coarse_water_fine_land, monkeypatch):
    emission, leaves = coarse_water_fine_land
    seen = spying_search(monkeypatch)
    helpers.optimize_pdf(
        ds=emission,
        adjustment_factor=1.0,
        truncate=2.0,
        maximum_speed=ureg.Quantity(400, "km/day"),
        tolerance=5.0,
        conv_method=METHOD,
        land_handling="none",
    )
    assert seen[0][0] == pytest.approx(mixed.wet_leaf_spacing_km(leaves) / 2.0)


def test_explicit_sigma_min_is_used_as_given_with_a_warning(coarse_water_fine_land, monkeypatch):
    emission, leaves = coarse_water_fine_land
    seen = spying_search(monkeypatch)
    with pytest.warns(UserWarning, match="below the leaf-spacing floor"):
        params, _ = fit(
            emission,
            land_handling="none",
            sigma_min=ureg.Quantity(1, "km"),
            maximum_speed=ureg.Quantity(400, "km/day"),
        )
    assert seen[0][0] == pytest.approx(1.0)
    assert params["sigma_floor"]["applied"] is False
    # above the floor: used as given, no warning
    floor = mixed.wet_leaf_spacing_km(leaves) / 4.0
    seen.clear()
    import warnings

    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*leaf-spacing floor.*")
        fit(
            emission,
            land_handling="none",
            sigma_min=ureg.Quantity(2 * floor, "km"),
            maximum_speed=ureg.Quantity(400, "km/day"),
        )
    assert seen[0][0] == pytest.approx(2 * floor)


def test_a_fit_at_the_floor_warns(coarse_water_fine_land, monkeypatch):
    """Fails if a fish that stays put (sigma at the bottom of the search) is not reported."""
    _, leaves = coarse_water_fine_land
    n = len(leaves)
    free = np.flatnonzero(~leaves.blocked)
    start = free[0]
    pdf = np.full((STEPS, n), 1e-6)
    pdf[:, start] = 1.0
    initial = np.zeros(n)
    initial[start] = 1.0
    emission = emission_on(
        with_refined_blocked_leaves(make_ds(river=False)), pdf=pdf, initial=initial
    )
    # the cost of a still fish is flat in sigma near the floor (the fit lands
    # 20 to 30 % above it): widen the margin that counts as "at the floor"
    monkeypatch.setattr(helpers, "SIGMA_FLOOR_MARGIN", 0.5)
    with pytest.warns(UserWarning, match="sits at the leaf-spacing floor"):
        params, _ = fit(emission, land_handling="none", maximum_speed=ureg.Quantity(400, "km/day"))
    floor = params["sigma_floor"]["sigma_min_km"]
    assert params["sigma"][0] <= floor * 1.5


def test_a_fit_well_above_the_floor_does_not_warn(coarse_water_fine_land):
    import warnings

    emission, _ = coarse_water_fine_land
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*leaf-spacing floor.*")
        params, _ = fit(emission, land_handling="none", maximum_speed=ureg.Quantity(400, "km/day"))
    assert params["sigma"][0] > 1.05 * params["sigma_floor"]["sigma_min_km"]


def test_max_step_km_below_the_spacing_warns(coarse_water_fine_land):
    emission, leaves = coarse_water_fine_land
    spacing = mixed.wet_leaf_spacing_km(leaves)
    with pytest.warns(UserWarning, match="no leaf can move"):
        params, _ = fit(
            emission,
            land_handling="none",
            max_step_km=spacing / 2,
            sigma_min=ureg.Quantity(1, "km"),
            maximum_speed=ureg.Quantity(400, "km/day"),
        )
    assert params["sigma_floor"]["applied"] is False  # the cap fixes the radius


def test_a_fixed_sigma_below_the_floor_warns(coarse_water_fine_land):
    emission, leaves = coarse_water_fine_land
    floor = mixed.wet_leaf_spacing_km(leaves) / 4.0
    index = np.array([0, 0, 1, 1, 1], dtype=np.int32)
    ds = emission.assign(predictor_index=("time", index)).assign_attrs(
        sigma_bounds={
            "0": {"max_speed_km_per_day": 400.0},
            "1": {"fixed_sigma_km_per_day": floor / 3},
        },
        predictor_kinds=["alive", "carcass"],
    )
    with pytest.warns(UserWarning, match=r"The fixed sigma 'carcass'.*floor"):
        params, _ = fit(ds, land_handling="none")
    assert params["fixed_sigma"]["1"] == pytest.approx(floor / 3)
    # a fixed sigma above the floor does not warn
    import warnings

    ds = ds.assign_attrs(
        sigma_bounds={
            "0": {"max_speed_km_per_day": 400.0},
            "1": {"fixed_sigma_km_per_day": 3 * floor},
        }
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*The fixed sigma.*")
        fit(ds, land_handling="none")


def test_the_floor_is_recorded_for_the_run(coarse_water_fine_land, tmp_path):
    emission, _ = coarse_water_fine_land
    root, params = run_with_states(tmp_path, emission, maximum_speed=ureg.Quantity(400, "km/day"))
    stored = runstore.read_parameters(root)
    assert stored["sigma_floor"]["spacing_min_km"] == pytest.approx(
        params["sigma_floor"]["spacing_min_km"]
    )


def test_an_unreachable_floor_is_not_forced_on_the_search(coarse_water_fine_land):
    """The maximum speed allows less than the floor: warn, search from the default."""
    emission, leaves = coarse_water_fine_land
    spacing = mixed.wet_leaf_spacing_km(leaves)
    slow = ureg.Quantity(spacing / 8, "km/day")  # upper bound below floor = spacing / 4
    with pytest.warns(UserWarning, match="not above the sigma floor"):
        params, _ = fit(emission, land_handling="none", maximum_speed=slow)
    assert params["sigma_floor"]["applied"] is False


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
    params, _ = fit(combined, land_handling="none", save_parameters=True, target_root=root)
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
    """The filter takes ``initial`` as state 0: a first emission that is non-zero
    on the release leaf (and different elsewhere) leaves the posterior as it is."""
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
            helpers.compute_states(target_root=root, chunks=CHUNKS, save=False)["states"]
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
