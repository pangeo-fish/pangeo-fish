"""The track modes of ``decode_trajectories`` and the posterior Viterbi.

References are computed here with numpy from the dense operators, from
``healpix_geo`` / ``healpix_analyse`` calls or by enumerating every path, never
from the decoders. ``data/uniform_tracks_51659c8.npz`` holds the tracks that
``decode_trajectories`` gave on a small uniform run at PRE_RELEASE 51659c8, before
the mixed-grid modes existed.
"""

from collections import namedtuple
from dataclasses import replace
from pathlib import Path

import healpix_analyse
import healpix_geo
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from pangeo_fish import helpers, runstore
from pangeo_fish.hmm.decode import (
    mean_track,
    mean_track_mixed,
    mixed_states_density,
    modal_track,
    modal_track_mixed,
    viterbi_posterior_mixed,
)
from pangeo_fish.hmm.mixed import MixedWaterKernels
from pangeo_fish.mixed import read_leaf_set, water_area_km2
from pangeo_fish.tests import test_optimize_pdf_multisigma as uniform_fixtures
from pangeo_fish.tests.test_mixed_helpers import make_emission
from pangeo_fish.tests.test_mixed_kernels import SIGMA_KM, dense, make_ds

pytestmark = pytest.mark.filterwarnings(
    'ignore:A "predictor_index" entry:RuntimeWarning'
)

CHUNKS = {"time": 1, "cells": -1}
GOLDEN = Path(__file__).parent / "data" / "uniform_tracks_51659c8.npz"


# --- helpers ---------------------------------------------------------------------


def make_states(leaves, masses, steps=None):
    """A ``states`` dataset on the leaves, from masses of shape (time, leaves)."""
    masses = np.asarray(masses, dtype=float)
    return xr.Dataset(
        {"states": (("time", "cells"), masses)},
        coords={
            "zuniq": ("cells", leaves.zuniq, {"ellipsoid": "WGS84"}),
            "time": pd.date_range("2025-01-01", periods=masses.shape[0]),
        },
    )


def density_array(leaves, values):
    values = np.asarray(values, dtype=float)
    return xr.DataArray(
        values,
        dims=("time", "cells"),
        coords={
            "zuniq": ("cells", leaves.zuniq, {"ellipsoid": "WGS84"}),
            "time": pd.date_range("2025-01-01", periods=values.shape[0]),
        },
    )


def positions_of(leaves, track):
    return np.searchsorted(leaves.zuniq, track["zuniq"].values)


def brute_force(support, density, blocked):
    """Best path and score by enumerating every path.

    ``support[s][i, j]`` is True when a move from leaf ``j`` to leaf ``i`` is allowed
    for the move ``s -> s + 1``; the score is the sum of the log densities.
    """
    steps, n = density.shape
    with np.errstate(divide="ignore"):
        log_d = np.log(np.where(np.isnan(density), 0.0, density))
    log_d[:, blocked] = -np.inf
    best = [-np.inf, None]

    def walk(path, score):
        t = len(path)
        if t == steps:
            if score > best[0]:
                best[:] = [score, list(path)]
            return
        for i in np.flatnonzero(support[t - 1][:, path[-1]]):
            if np.isfinite(log_d[t, i]):
                walk(path + [i], score + log_d[t, i])

    for i in range(n):
        if np.isfinite(log_d[0, i]):
            walk([i], log_d[0, i])
    return best[1], best[0]


# --- uniform grid: nothing changes -------------------------------------------------


@pytest.fixture(scope="module")
def uniform_run(tmp_path_factory):
    """The uniform run of the golden file: two fixed sigmas, states saved."""
    cells = uniform_fixtures.cells.__wrapped__()
    emission = uniform_fixtures.emission.__wrapped__(cells)
    emission = emission.assign(
        predictor_index=("time", np.array([0, 0, 1, 1], dtype=np.int32))
    )
    root = str(tmp_path_factory.mktemp("uniform") / "run.zarr")
    runstore.write_step(emission, root, "combined")
    helpers.create_parameters(
        [20.0, 45.0],
        predictor_indices=[0, 0, 1, 1],
        n_steps=4,
        save_parameters=True,
        target_root=root,
    )
    states = helpers.compute_states(target_root=root, chunks=CHUNKS, save=True)
    return root, emission, states


def test_uniform_tracks_equal_those_of_pre_release(uniform_run):
    """Fails if "mean", "mode" or "viterbi_healpix" give another track on a uniform
    grid than ``decode_trajectories`` at PRE_RELEASE 51659c8 (golden file)."""
    root, emission, _ = uniform_run
    golden = np.load(GOLDEN)
    tracks = helpers.decode_trajectories(
        target_root=root,
        chunks=CHUNKS,
        track_modes=["mean", "mode", "viterbi_healpix"],
        save=False,
    )
    assert [t.id for t in tracks.trajectories] == ["mean", "mode", "viterbi_healpix"]
    for track in tracks.trajectories:
        np.testing.assert_allclose(
            track.df.geometry.x.to_numpy(), golden[f"{track.id}_lon"], atol=1e-12
        )
        np.testing.assert_allclose(
            track.df.geometry.y.to_numpy(), golden[f"{track.id}_lat"], atol=1e-12
        )


def test_uniform_decode_with_save_twice_works(uniform_run):
    root, _, _ = uniform_run
    for _ in range(2):  # a second "Run All" of the notebook
        helpers.decode_trajectories(
            target_root=root, chunks=CHUNKS, track_modes=["mean", "mode"], save=True
        )
    tracks = runstore.read_tracks(["mean", "mode"], root)
    assert [t.id for t in tracks.trajectories] == ["mean", "mode"]
    with pytest.raises(runstore.RunExistsError):
        helpers.decode_trajectories(
            target_root=root,
            chunks=CHUNKS,
            track_modes=["mean"],
            save=True,
            reuse=False,
        )


def test_uniform_modes_in_any_order_and_alone(uniform_run):
    """Fails if the order of ``track_modes`` is not the order of the tracks, or a
    mode alone differs from the same mode with others."""
    root, _, _ = uniform_run
    golden = np.load(GOLDEN)
    for modes in (["viterbi_healpix", "mean"], ["mode"]):
        tracks = helpers.decode_trajectories(
            target_root=root, chunks=CHUNKS, track_modes=modes, save=False
        )
        assert [t.id for t in tracks.trajectories] == modes
        for track in tracks.trajectories:
            np.testing.assert_allclose(
                track.df.geometry.x.to_numpy(), golden[f"{track.id}_lon"], atol=1e-12
            )


def test_uniform_viterbi_still_goes_to_the_old_decoder(uniform_run, monkeypatch):
    """Fails if "viterbi" is not decoded by ``pangeo_fish.hmm.decode.viterbi``."""
    from pangeo_fish.hmm.estimator import eager

    class Called(Exception):
        pass

    def fake(emission, sigma):
        raise Called

    monkeypatch.setattr(eager, "viterbi", fake)
    root, _, _ = uniform_run
    with pytest.raises(Called):
        helpers.decode_trajectories(
            target_root=root, chunks=CHUNKS, track_modes=["viterbi"], save=False
        )


def test_uniform_posterior_viterbi_is_not_implemented(uniform_run):
    root, _, states = uniform_run
    with pytest.raises(NotImplementedError, match="mixed-level grid"):
        helpers.decode_trajectories(
            target_root=root,
            states=states,
            chunks=CHUNKS,
            track_modes=["viterbi_posterior"],
            save=False,
        )


def test_unknown_mode_and_empty_modes(uniform_run):
    root, _, _ = uniform_run
    with pytest.raises(ValueError, match="unknown mode: 'median'"):
        helpers.decode_trajectories(
            target_root=root, chunks=CHUNKS, track_modes=["median"], save=False
        )
    with pytest.raises(ValueError, match="at least one mode"):
        helpers.decode_trajectories(
            target_root=root, chunks=CHUNKS, track_modes=[], save=False
        )


# --- reading things once -------------------------------------------------------------


class Counter:
    def __init__(self, monkeypatch):
        self.monkeypatch = monkeypatch
        self.calls = {}

    def spy(self, owner, name):
        original = getattr(owner, name)

        def wrapper(*args, **kwargs):
            key = name
            if name == "open_step":  # the emission is opened with it too
                if args[1] != "states":
                    return original(*args, **kwargs)
                key = "open_states"
            self.calls[key] = self.calls.get(key, 0) + 1
            return original(*args, **kwargs)

        self.monkeypatch.setattr(owner, name, wrapper)


@pytest.fixture
def counter(monkeypatch):
    c = Counter(monkeypatch)
    c.spy(helpers, "_load_emission")
    c.spy(helpers, "_build_estimator")
    c.spy(helpers.runstore, "open_step")
    return c


def test_uniform_states_modes_read_only_the_states(uniform_run, counter):
    """Fails if "mean" / "mode" load the emission or build the estimator."""
    root, _, _ = uniform_run
    helpers.decode_trajectories(
        target_root=root, chunks=CHUNKS, track_modes=["mean", "mode"], save=False
    )
    assert counter.calls == {"open_states": 1}


def test_uniform_viterbi_reads_no_states(uniform_run, counter):
    """Fails if "viterbi_healpix" loads the states, or builds the estimator twice."""
    root, _, _ = uniform_run
    helpers.decode_trajectories(
        target_root=root,
        chunks=CHUNKS,
        track_modes=["viterbi_healpix"],
        save=False,
    )
    assert counter.calls == {"_load_emission": 1, "_build_estimator": 1}


# --- mixed grid: mean and mode ---------------------------------------------------------


@pytest.fixture(scope="module")
def river():
    """The river leaf set with a wet fraction of 0.5 on the fine leaves."""
    return read_leaf_set(make_ds(wet=True))


def hand_centres(leaves):
    """Leaf centres from ``healpix_geo.nested`` level by level (not from the leaf set)."""
    lon = np.empty(len(leaves))
    lat = np.empty(len(leaves))
    for level in np.unique(leaves.levels):
        pick = leaves.levels == level
        lo, la = healpix_geo.nested.healpix_to_lonlat(
            leaves.ids[pick], int(level), ellipsoid="WGS84"
        )
        lon[pick], lat[pick] = lo, la
    return lon, lat


def hand_water_area(leaves):
    """Water area from ``healpix_analyse.leaf_area`` and the wet fraction."""
    area = np.empty(len(leaves))
    for level in np.unique(leaves.levels):
        pick = leaves.levels == level
        area[pick] = (
            healpix_analyse.leaf_area(np.array([level]), ellipsoid="WGS84")[0] / 1e6
        )
    return area * leaves.wet_fraction


def test_leaf_set_centres_and_water_area_are_the_hand_values(river):
    lon, lat = hand_centres(river)
    np.testing.assert_allclose(river.lon, lon)
    np.testing.assert_allclose(river.lat, lat)
    np.testing.assert_allclose(water_area_km2(river), hand_water_area(river))


def test_mixed_mean_is_the_weighted_mean_of_the_centres(river):
    """Fails if the mean is not sum(states * centre) / sum(states) of the leaves."""
    rng = np.random.default_rng(1)
    masses = rng.random((4, len(river)))
    masses[:, river.blocked] = 0.0
    masses[1, ::2] = 0.0
    masses /= masses.sum(axis=1, keepdims=True)
    lon, lat = hand_centres(river)
    track = mean_track_mixed(make_states(river, masses), river)
    np.testing.assert_allclose(track["longitude"].values, masses @ lon, rtol=1e-12)
    np.testing.assert_allclose(track["latitude"].values, masses @ lat, rtol=1e-12)


def test_mixed_mean_across_the_zero_meridian(river):
    """Fails if a cloud on both sides of the zero meridian is averaged across the
    globe (the centres are in [0, 360))."""
    lon = np.array([359.0, 1.0])
    assert hand_centres(river)[0].min() >= 0  # the convention of the centres
    leaves = river.__class__(**{**river.__dict__, "lon": np.resize(lon, len(river))})
    masses = np.zeros((1, len(river)))
    masses[0, 0] = masses[0, 1] = 0.5
    track = mean_track_mixed(make_states(leaves, masses), leaves)
    assert abs(((track["longitude"].values[0] + 180) % 360) - 180) < 1e-9


def test_mixed_mean_with_no_mass_raises(river):
    with pytest.raises(ValueError, match="step 1 have no mass on a water leaf"):
        mean_track_mixed(
            make_states(river, np.eye(2, len(river))[[0, 0]] * [[1], [0]]), river
        )


def test_mixed_mean_ignores_the_mass_on_blocked_leaves(river):
    """Fails if blocked (land) leaves count in the mean or choose its longitude anchor."""
    water = np.flatnonzero(~river.blocked)[:2]
    land = np.flatnonzero(river.blocked)
    assert land.size and water.size == 2
    masses = np.zeros((2, len(river)))
    masses[:, land[0]] = 0.9  # most of the mass sits on land
    masses[:, water[0]] = 0.06
    masses[:, water[1]] = 0.04
    track = mean_track_mixed(make_states(river, masses), river)
    lon, lat = hand_centres(river)
    expected = masses[:, water] @ lat[water] / masses[:, water].sum(axis=1)
    np.testing.assert_allclose(track["latitude"].values, expected, rtol=1e-12)
    expected = masses[:, water] @ lon[water] / masses[:, water].sum(axis=1)
    np.testing.assert_allclose(track["longitude"].values, expected, rtol=1e-12)


def test_mixed_mean_with_all_the_mass_on_land_raises(river):
    masses = np.zeros((2, len(river)))
    masses[:, np.flatnonzero(river.blocked)[0]] = 1.0
    with pytest.raises(ValueError, match="no mass on a water leaf"):
        mean_track_mixed(make_states(river, masses), river)


def test_mixed_mode_is_the_leaf_of_the_largest_density(river):
    """Fails if the mode is the largest mass, or the density over the whole leaf
    area instead of the water area."""
    fine = np.flatnonzero((river.levels == river.levels.max()) & ~river.blocked)
    coarse = np.flatnonzero((river.levels == river.levels.min()) & ~river.blocked)
    a, b = coarse[0], fine[0]
    area = hand_water_area(river)
    assert river.wet_fraction[b] == 0.5 and river.wet_fraction[a] == 1.0
    masses = np.zeros((3, len(river)))
    masses[0, [a, b]] = [0.5, 0.3]  # mass: a; density (leaf or water area): b
    masses[1, [a, b]] = [0.6, 0.14]  # mass: a; leaf-area density: a; water area: b
    masses[2, [a, b]] = [0.2, 0.01]  # a on every measure
    expected = np.argmax(masses / area, axis=1)
    assert list(expected) == [b, b, a]
    # the leaf area alone gives another answer at step 1 (this is what is guarded)
    leaf_area = area / river.wet_fraction
    assert list(np.argmax(masses / leaf_area, axis=1)) == [b, a, a]

    track = modal_track_mixed(make_states(river, masses), river)
    np.testing.assert_array_equal(positions_of(river, track), expected)
    lon, lat = hand_centres(river)
    np.testing.assert_allclose(track["longitude"].values, lon[expected])
    np.testing.assert_allclose(track["latitude"].values, lat[expected])


@pytest.mark.parametrize("missing", [0.0, np.nan])
def test_mixed_mode_rejects_steps_without_positive_water_density(river, missing):
    masses = np.full((2, len(river)), missing)
    masses[0, ~river.blocked] = 1.0
    masses[1, river.blocked] = 1.0
    with pytest.raises(ValueError, match="step 1 has no positive finite water density"):
        modal_track_mixed(make_states(river, masses), river)


def test_mixed_mode_never_selects_blocked_or_infinite_density(river):
    water = np.flatnonzero(~river.blocked)
    masses = np.zeros((1, len(river)))
    masses[0, river.blocked] = 100.0
    masses[0, water[0]] = np.inf
    masses[0, water[1]] = 1.0
    track = modal_track_mixed(make_states(river, masses), river)
    np.testing.assert_array_equal(positions_of(river, track), [water[1]])


def test_mixed_mode_rejects_all_blocked_leaves(river):
    leaves = replace(river, blocked=np.ones(len(river), dtype=bool))
    masses = np.ones((1, len(leaves)))
    with pytest.raises(ValueError, match="step 0 has no positive finite water density"):
        modal_track_mixed(make_states(leaves, masses), leaves)


def test_one_level_leaf_set_equals_the_uniform_functions():
    """Fails if on one level the mixed mean / mode differ from ``mean_track`` /
    ``modal_track`` of the uniform grid on the same centres."""
    leaves = read_leaf_set(make_ds(river=False))
    assert np.unique(leaves.levels).size == 1 and leaves.wet_fraction is None
    rng = np.random.default_rng(5)
    masses = rng.random((5, len(leaves)))
    masses[:, leaves.blocked] = 0.0
    masses /= masses.sum(axis=1, keepdims=True)
    states = make_states(leaves, masses)
    uniform = xr.Dataset(
        {"states": (("time", "cells"), masses)},
        coords={
            "time": states["time"].values,
            "cell_ids": ("cells", leaves.ids.astype("int64")),
            "longitude": ("cells", leaves.lon),
            "latitude": ("cells", leaves.lat),
        },
    )
    mean_u = mean_track(uniform).compute()
    mean_m = mean_track_mixed(states, leaves)
    np.testing.assert_allclose(mean_m["longitude"], mean_u["longitude"], rtol=1e-12)
    np.testing.assert_allclose(mean_m["latitude"], mean_u["latitude"], rtol=1e-12)
    mode_u = modal_track(uniform)
    mode_m = modal_track_mixed(states, leaves)
    np.testing.assert_array_equal(mode_m["longitude"], mode_u["longitude"])
    np.testing.assert_array_equal(mode_m["latitude"], mode_u["latitude"])


# --- viterbi_posterior_mixed -------------------------------------------------------------


@pytest.fixture(scope="module")
def leaves():
    return read_leaf_set(make_ds())


@pytest.fixture(scope="module")
def kernels(leaves):
    return MixedWaterKernels(leaves)


def random_density(leaves, steps, seed, zeros=0.15):
    rng = np.random.default_rng(seed)
    values = rng.uniform(0.05, 1.0, (steps, len(leaves)))
    values[rng.random(values.shape) < zeros] = 0.0
    values[1, rng.random(len(leaves)) < 0.05] = np.nan
    return values


def supports(kernels, sigmas, indices):
    """Dense supports per move: leaf ``j`` to leaf ``i`` is allowed if ``A[i, j] > 0``."""
    mats = {s: dense(kernels.csr_arrays(s)) > 0 for s in set(sigmas)}
    return [mats[sigmas[k]] for k in indices[:-1]]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_posterior_viterbi_equals_brute_force(leaves, kernels, seed):
    """Fails if the path is not the best of all paths inside the support."""
    values = random_density(leaves, 4, seed)
    expected, score = brute_force(
        supports(kernels, [SIGMA_KM], [0] * 4), values, leaves.blocked
    )
    track = viterbi_posterior_mixed(density_array(leaves, values), kernels, [SIGMA_KM])
    path = positions_of(leaves, track)
    np.testing.assert_array_equal(path, expected)
    with np.errstate(divide="ignore"):
        got = np.log(values[np.arange(4), path]).sum()
    assert got == pytest.approx(score)
    lon, lat = hand_centres(leaves)
    np.testing.assert_allclose(track["longitude"].values, lon[path])
    np.testing.assert_allclose(track["latitude"].values, lat[path])


def test_posterior_viterbi_with_two_sigmas(leaves, kernels):
    """Fails if a move uses the support of another sigma than the one of the step it
    starts from (``predictor_index[t - 1]``), or the index of the last step is used."""
    sigmas, indices = [12.0, 40.0], np.array([0, 1, 1, 0], dtype=np.int32)
    values = random_density(leaves, 4, 11)
    expected, _ = brute_force(
        supports(kernels, sigmas, indices), values, leaves.blocked
    )
    track = viterbi_posterior_mixed(
        density_array(leaves, values), kernels, sigmas, indices
    )
    np.testing.assert_array_equal(positions_of(leaves, track), expected)
    # the supports differ, so that the test can tell the sigmas apart
    small, large = (dense(kernels.csr_arrays(s)) > 0 for s in sigmas)
    assert (large & ~small).any() and (small <= large).all()


def test_posterior_viterbi_never_leaves_the_support(leaves, kernels):
    """Fails if a move of the path is outside the support, or a leaf is blocked or
    has no density."""
    for seed in range(5):
        values = random_density(leaves, 6, 20 + seed, zeros=0.3)
        try:
            track = viterbi_posterior_mixed(
                density_array(leaves, values), kernels, [SIGMA_KM]
            )
        except ValueError:  # no feasible path with so many zeros
            continue
        path = positions_of(leaves, track)
        matrix = dense(kernels.csr_arrays(SIGMA_KM))
        for before, after in zip(path[:-1], path[1:]):
            assert matrix[after, before] > 0
        assert not leaves.blocked[path].any()
        assert (np.nan_to_num(values)[np.arange(6), path] > 0).all()


def test_posterior_viterbi_without_a_feasible_path_raises(leaves, kernels):
    """Fails if a path that jumps outside the support is returned: the density is
    non-zero only on leaves that are far apart at consecutive steps."""
    matrix = dense(kernels.csr_arrays(SIGMA_KM))
    free = np.flatnonzero(~leaves.blocked)
    first = free[0]
    far = [i for i in free if matrix[i, first] == 0]
    assert far
    values = np.zeros((2, len(leaves)))
    values[0, first] = 1.0
    values[1, far[0]] = 1.0
    with pytest.raises(ValueError, match="no feasible path"):
        viterbi_posterior_mixed(density_array(leaves, values), kernels, [SIGMA_KM])


def test_posterior_viterbi_input_checks(leaves, kernels):
    values = random_density(leaves, 3, 0)
    with pytest.raises(ValueError, match="predictor_index is needed"):
        viterbi_posterior_mixed(density_array(leaves, values), kernels, [10.0, 20.0])
    with pytest.raises(ValueError, match="out of range"):
        viterbi_posterior_mixed(
            density_array(leaves, values), kernels, [10.0], np.array([0, 1, 0])
        )
    reordered = density_array(leaves, values).isel(cells=slice(None, None, -1))
    with pytest.raises(ValueError, match="differs from the kernel leaf set"):
        viterbi_posterior_mixed(reordered, kernels, [SIGMA_KM])
    negative = values.copy()
    negative[2, 5] = -1.0
    with pytest.raises(ValueError, match="negative"):
        viterbi_posterior_mixed(density_array(leaves, negative), kernels, [SIGMA_KM])


def test_posterior_viterbi_validates_empty_window_and_decodes_one_step(leaves, kernels):
    values = np.ones((1, len(leaves)))
    values[:, leaves.blocked] = 100.0
    water = np.flatnonzero(~leaves.blocked)
    values[0, water[-1]] = 2.0
    density = density_array(leaves, values)
    with pytest.raises(ValueError, match="at least one time step"):
        viterbi_posterior_mixed(density.isel(time=slice(0, 0)), kernels, [SIGMA_KM])
    track = viterbi_posterior_mixed(density, kernels, [SIGMA_KM])
    np.testing.assert_array_equal(positions_of(leaves, track), [water[-1]])


def test_posterior_viterbi_on_one_level_equals_brute_force():
    """One-level leaf set: the same decoder, checked against the enumeration."""
    flat = read_leaf_set(make_ds(river=False))
    flat_kernels = MixedWaterKernels(flat)
    values = random_density(flat, 4, 7)
    expected, _ = brute_force(
        supports(flat_kernels, [SIGMA_KM], [0] * 4), values, flat.blocked
    )
    track = viterbi_posterior_mixed(
        density_array(flat, values), flat_kernels, [SIGMA_KM]
    )
    np.testing.assert_array_equal(positions_of(flat, track), expected)


# --- the dead end ---------------------------------------------------------------------


Operator = namedtuple("Operator", "row_offsets column_indices weights n_columns")


class ToyKernels:
    """Open water of ``k`` leaves where a fish moves to any leaf with weight ``1 / k``,
    and one confined leaf (the last) that it can only stay in, with weight 1: the
    mass-conserving kernel of a dead end."""

    def __init__(self, leaf_set):
        self.leaf_set = leaf_set
        n = len(leaf_set)
        k = n - 1
        offsets, columns, weights = [0], [], []
        for _ in range(k):
            columns += list(range(k))
            weights += [1.0 / k] * k
            offsets.append(len(columns))
        columns.append(k)
        weights.append(1.0)
        offsets.append(len(columns))
        self.operator = Operator(
            np.array(offsets), np.array(columns), np.array(weights), n
        )

    def csr_arrays(self, sigma_km):
        return self.operator


def forward_backward(operator, initial, pdf):
    """Smoothed states of the toy (step 0 is ``initial``), by dense matrices."""
    matrix = dense(operator)
    steps = pdf.shape[0]
    alpha = [initial / initial.sum()]
    for t in range(1, steps):
        alpha.append((matrix @ alpha[-1]) * pdf[t])
        alpha[-1] /= alpha[-1].sum()
    beta = [np.ones_like(initial)]
    for t in range(steps - 1, 0, -1):
        beta.insert(0, matrix.T @ (pdf[t] * beta[0]))
        beta[0] /= beta[0].max()
    states = np.array(alpha) * np.array(beta)
    return states / states.sum(axis=1, keepdims=True)


def test_posterior_viterbi_prefers_open_water_with_higher_density():
    """The posterior stays in open water despite the dead end's large self weight."""
    k, steps = 8, 6
    big = read_leaf_set(make_ds(river=False))
    free = np.flatnonzero(~big.blocked)[: k + 1]
    ds = xr.Dataset(
        coords={"zuniq": ("cells", big.zuniq[free], {"ellipsoid": "WGS84"})}
    )
    toy = read_leaf_set(ds)
    toy_kernels = ToyKernels(toy)
    dead = k  # position of the confined leaf
    pdf = np.ones((steps, k + 1))
    pdf[:, dead] = 0.5
    pdf[:, 0] = 1.2  # the best open leaf
    initial = np.ones(k + 1)
    initial[dead] = 0.02
    states = forward_backward(toy_kernels.operator, initial, pdf)
    assert states[:, dead].max() < 1e-2 * states[:, 0].min()  # near zero posterior
    density = mixed_states_density(make_states(toy, states), toy)
    track = viterbi_posterior_mixed(density, toy_kernels, [SIGMA_KM])
    path = positions_of(toy, track)
    assert (path == 0).all()  # the high-posterior leaf, in the open water


def test_posterior_viterbi_does_not_use_the_weights():
    """Fails if the log weights of the operator enter the score: the support is all
    that counts, so that a leaf of a small weight and a high density wins."""
    n = 4
    big = read_leaf_set(make_ds())
    free = np.flatnonzero(~big.blocked)[:n]
    toy = read_leaf_set(
        xr.Dataset(coords={"zuniq": ("cells", big.zuniq[free], {"ellipsoid": "WGS84"})})
    )

    class Kernels:
        leaf_set = toy

        @staticmethod
        def csr_arrays(sigma):
            # leaf 0 -> leaf 0 with weight 0.99, leaf 0 -> leaf 1 with weight 0.01
            # (rows are targets): row 0 = [0], row 1 = [0, 1], row 2 = [2], row 3 = [3]
            return Operator(
                np.array([0, 1, 3, 4, 5]),
                np.array([0, 0, 1, 2, 3]),
                np.array([0.99, 0.01, 1.0, 1.0, 1.0]),
                n,
            )

    values = np.array([[1.0, 0.0, 0, 0], [0.9, 1.0, 0, 0]])
    track = viterbi_posterior_mixed(density_array(toy, values), Kernels, [10.0])
    # leaf 1 has the larger density at step 1 and is in the support of the move
    assert list(positions_of(toy, track)) == [0, 1]


# --- decode_trajectories on a mixed-level run -------------------------------------------


@pytest.fixture(scope="module")
def mixed_run(tmp_path_factory):
    root = str(tmp_path_factory.mktemp("mixed") / "run.zarr")
    emission, leaves_ = make_emission(steps=5, seed=4)
    runstore.write_step(emission, root, "combined")
    helpers.create_parameters(
        [SIGMA_KM],
        n_steps=5,
        class_name="GaussianMixedHealpixAnalyse",
        save_parameters=True,
        target_root=root,
    )
    states = helpers.compute_states(target_root=root, chunks=CHUNKS, save=True)
    return root, emission, leaves_, states


ALL_MODES = ["mean", "mode", "viterbi_healpix", "viterbi_posterior"]


def test_mixed_run_gives_all_the_modes_and_saves_them(mixed_run):
    """Fails if a mode is missing on a mixed-level run, is not what the function
    gives from the stored states, or is not saved with its mode in the attributes."""
    root, emission, leaves_, states = mixed_run
    tracks = helpers.decode_trajectories(
        target_root=root, chunks=CHUNKS, track_modes=ALL_MODES, save=True
    )
    assert [t.id for t in tracks.trajectories] == ALL_MODES
    by_id = {t.id: t for t in tracks.trajectories}
    # references from the functions and the stored states
    stored = runstore.open_step(root, "states").fillna(0)
    lon_ref = mean_track_mixed(stored, leaves_)["longitude"].values
    wrapped = ((lon_ref + 180) % 360) - 180
    np.testing.assert_allclose(by_id["mean"].df.geometry.x.to_numpy(), wrapped)
    modal = modal_track_mixed(stored, leaves_)
    np.testing.assert_array_equal(
        by_id["mode"].df["zuniq"].to_numpy(), modal["zuniq"].values
    )
    # the posterior track stays in the support and in water of non-zero density
    path = np.searchsorted(leaves_.zuniq, by_id["viterbi_posterior"].df["zuniq"])
    matrix = dense(MixedWaterKernels(leaves_).csr_arrays(SIGMA_KM))
    for before, after in zip(path[:-1], path[1:]):
        assert matrix[after, before] > 0
    # the attributes
    loc = runstore.run_location(root)
    group = runstore._group(loc, "tracks/viterbi_posterior")
    attrs = runstore._open_group_dataset(loc, group, None).attrs
    assert attrs["track_mode"] == "viterbi_posterior"
    assert attrs["track_input"] == "states"
    group = runstore._group(loc, "tracks/viterbi_healpix")
    attrs = runstore._open_group_dataset(loc, group, None).attrs
    assert attrs["track_mode"] == "viterbi_healpix"
    assert attrs["track_input"] != "states"
    assert len(runstore.read_tracks(ALL_MODES, root).trajectories) == 4


def test_mixed_states_modes_do_not_build_the_estimator(mixed_run, counter):
    """Fails if "mean" / "mode" build the estimator on a mixed grid, or read the
    emission or the states more than once."""
    root, _, _, _ = mixed_run
    helpers.decode_trajectories(
        target_root=root, chunks=CHUNKS, track_modes=["mean", "mode"], save=False
    )
    assert counter.calls == {"open_states": 1, "_load_emission": 1}


def test_mixed_all_modes_read_once(mixed_run, counter):
    root, _, _, _ = mixed_run
    helpers.decode_trajectories(
        target_root=root, chunks=CHUNKS, track_modes=ALL_MODES, save=False
    )
    assert counter.calls == {
        "open_states": 1,
        "_load_emission": 1,
        "_build_estimator": 1,
    }


def test_mixed_viterbi_modes_given_states_check_the_leaves(mixed_run):
    """Fails if states on the same leaves in another order are combined with the
    kernels of the posterior Viterbi."""
    root, emission, _, states = mixed_run
    reordered = states.isel(cells=slice(None, None, -1))
    for mode in ("viterbi_posterior", "mean"):
        with pytest.raises(ValueError, match="differs from"):
            helpers.decode_trajectories(
                ds=emission,
                target_root=root,
                states=reordered,
                chunks=CHUNKS,
                track_modes=[mode],
                save=False,
            )


def test_states_only_rejects_incompatible_supplied_emission(
    mixed_run, uniform_run, counter
):
    root, emission, _, _ = mixed_run
    _, _, states = uniform_run
    with pytest.raises(ValueError, match="states and emission.*same grid type"):
        helpers.decode_trajectories(
            ds=emission,
            target_root=root,
            states=states,
            chunks=CHUNKS,
            track_modes=["mode"],
            save=False,
        )
    assert counter.calls == {}


@pytest.mark.parametrize("reorder", [False, True])
def test_posterior_viterbi_rejects_different_time_coordinates(
    mixed_run, counter, reorder
):
    root, emission, _, states = mixed_run
    if reorder:
        states = states.isel(time=slice(None, None, -1))
    else:
        states = states.assign_coords(time=states.time + np.timedelta64(1, "D"))
    with pytest.raises(ValueError, match="identical ordered time coordinates"):
        helpers.decode_trajectories(
            ds=emission,
            target_root=root,
            states=states,
            chunks=CHUNKS,
            track_modes=["viterbi_posterior"],
            save=False,
        )
    assert "_build_estimator" not in counter.calls


def test_posterior_viterbi_helper_requires_two_time_steps(mixed_run, counter):
    root, emission, _, states = mixed_run
    window = slice(0, 1)
    with pytest.raises(ValueError, match="at least two time steps"):
        helpers.decode_trajectories(
            ds=emission.isel(time=window),
            target_root=root,
            states=states.isel(time=window),
            chunks=CHUNKS,
            track_modes=["viterbi_posterior"],
            save=False,
        )
    assert "_build_estimator" not in counter.calls


@pytest.mark.parametrize("mode", ["mean", "mode", "viterbi_posterior"])
def test_mixed_states_modes_require_two_time_steps(mixed_run, counter, mode):
    root, emission, _, states = mixed_run
    window = slice(0, 1)
    with pytest.raises(ValueError, match="at least two time steps"):
        helpers.decode_trajectories(
            ds=emission.isel(time=window),
            target_root=root,
            states=states.isel(time=window),
            chunks=CHUNKS,
            track_modes=[mode],
            save=False,
        )
    assert "_build_estimator" not in counter.calls


def test_mixed_viterbi_is_refused(mixed_run):
    root, emission, _, _ = mixed_run
    with pytest.raises(ValueError, match="not available on a mixed-level grid"):
        helpers.decode_trajectories(
            ds=emission,
            target_root=root,
            chunks=CHUNKS,
            track_modes=["viterbi"],
            save=False,
        )


def test_mixed_run_uses_the_water_area_not_the_stored_density(mixed_run):
    """The mode comes from ``states`` over the water area, whatever
    ``states_density`` (over the leaf area) says."""
    root, emission, leaves_, states = mixed_run
    fake = states.assign(states_density=-states["states"])  # would pick the minimum
    tracks = helpers.decode_trajectories(
        ds=emission,
        target_root=root,
        states=fake,
        chunks=CHUNKS,
        track_modes=["mode"],
        save=False,
    )
    expected = np.argmax(
        states["states"].fillna(0).transpose("time", "cells").values
        / hand_water_area(leaves_),
        axis=1,
    )
    got = np.searchsorted(leaves_.zuniq, tracks.trajectories[0].df["zuniq"])
    np.testing.assert_array_equal(got, expected)
