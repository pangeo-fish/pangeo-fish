"""Viterbi decoding on a mixed-level grid.

The leaf set is the one of ``test_mixed_kernels``: a block of level-7 leaves with a
refined river, a wall of blocked leaves and an outer sea. The reference results are
computed here with numpy from the dense operator (``kernels.operator``), never from
the decoder: an enumeration of every path, or a track that the emission pins down.
The decoder works on densities with the shape of the kernel: the reference divides
the initial masses by the water area (``water_area``) and scores a move from ``j`` to
``i`` with ``(A[i, j] / w[i]) / (A[j, j] / w[j])`` (``kernel_scores``).
"""

import healpix_geo.nested
import numpy as np
import pandas as pd
import pytest
import xarray as xr
import xdggs  # noqa: F401
from tlz.functoolz import curry

from pangeo_fish.hmm import decode
from pangeo_fish.hmm.decode import viterbi_healpix, viterbi_mixed_healpix
from pangeo_fish.hmm.estimator import EagerEstimator
from pangeo_fish.hmm.mixed import MixedWaterKernels
from pangeo_fish.hmm.prediction import GaussianMixedHealpixAnalyse
from pangeo_fish.mixed import leaf_area_km2, read_leaf_set
from pangeo_fish.tests.test_mixed_kernels import (
    LEVEL,
    SIGMA_KM,
    Spy,
    dense,
    make_ds,
)

NARROW_KM = 5.0  # well below the leaf spacing: a leaf keeps almost all of its mass


@pytest.fixture(scope="module")
def leaves():
    return read_leaf_set(make_ds())


@pytest.fixture(scope="module")
def kernels(leaves):
    return MixedWaterKernels(leaves)


def emission_for(leaves, pdf, initial, indices=None, **extra):
    """An emission dataset on the leaves, with the same layout as the HMM inputs."""
    steps = pdf.shape[0]
    data = {
        "pdf": (("time", "cells"), pdf),
        "initial": ("cells", initial),
        "mask": ("cells", ~leaves.blocked),
    }
    if indices is not None:
        data["predictor_index"] = ("time", np.asarray(indices, dtype=np.int32))
    data.update(extra)
    return xr.Dataset(
        data,
        coords={
            "zuniq": ("cells", leaves.zuniq, {"ellipsoid": "WGS84"}),
            "time": pd.date_range("2025-01-01", periods=steps),
        },
    )


def random_inputs(leaves, steps, seed, zeros=True):
    rng = np.random.default_rng(seed)
    n = len(leaves)
    pdf = rng.uniform(0.05, 1.0, (steps, n))
    if zeros:
        pdf[rng.random((steps, n)) < 0.15] = 0.0
        pdf[1, rng.random(n) < 0.05] = np.nan
    initial = np.zeros(n)
    free = np.flatnonzero(~leaves.blocked)
    initial[rng.choice(free, 3, replace=False)] = [0.5, 0.3, 0.2]
    return pdf, initial


def water_area(leaves):
    """Leaf area times wet fraction (km2): the area the decoder divides by."""
    area = leaf_area_km2(leaves)
    if leaves.wet_fraction is not None:
        area = area * np.asarray(leaves.wet_fraction, dtype=float)
    return area


def kernel_scores(leaves, matrix):
    """``S[i, j] = (A[i, j] / w[i]) / (A[j, j] / w[j])`` on the water leaves (0 elsewhere).

    With ``A[i, j] = w[i] g(d[i, j]) / Z[j]`` this is ``g(d[i, j]) / g(d[j, j])``:
    the normalisation ``Z`` and the areas cancel.
    """
    w = water_area(leaves)
    free = ~leaves.blocked
    scores = np.zeros_like(matrix)
    sub = matrix[np.ix_(free, free)]
    diagonal = np.diag(sub)
    per_source = diagonal / w[free]
    scores[np.ix_(free, free)] = (sub / w[free][:, None]) / per_source[None, :]
    return scores


def log_chain(leaves, matrix_list, pdf, initial, path, density=True):
    """Log score of a path, from dense operators (rows are targets): the decoder's
    score with ``density=True``, the masses with ``False``."""
    log_w = np.log(water_area(leaves)) if density else np.zeros(len(leaves))
    with np.errstate(divide="ignore"):
        total = np.log(initial[path[0]]) - log_w[path[0]]
        for t in range(1, len(path)):
            m = matrix_list[t - 1]
            m = kernel_scores(leaves, m) if density else m
            total += np.log(m[path[t], path[t - 1]])
            total += np.log(np.nan_to_num(pdf[t, path[t]]))
    return total


def brute_force(leaves, matrix_list, pdf, initial, density=True):
    """Every path over the ocean leaves; returns the best two scores and the best path.

    ``density=True`` (the decoder): initial masses divided by the water area and
    moves scored with ``kernel_scores``; ``False``: the masses as they are.
    """
    ocean = np.flatnonzero(~leaves.blocked)
    log_w = np.log(water_area(leaves))[ocean] if density else np.zeros(len(ocean))
    with np.errstate(divide="ignore"):
        score = np.log(initial[ocean]) - log_w
        paths = ocean[:, None]
        for t in range(1, pdf.shape[0]):
            m = matrix_list[t - 1]
            m = kernel_scores(leaves, m) if density else m
            log_a = np.log(m[np.ix_(ocean, ocean)])  # [target, source]
            last = np.searchsorted(ocean, paths[:, -1])  # the source of each path
            total = score[:, None] + log_a[:, last].T
            total = total + np.log(np.nan_to_num(pdf[t, ocean]))[None, :]
            score = total.ravel()
            paths = np.concatenate(
                [
                    np.repeat(paths, len(ocean), axis=0),
                    np.tile(ocean, len(paths))[:, None],
                ],
                axis=1,
            )
    order = np.argsort(score)[::-1]
    return score[order[:2]], paths[order[0]]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_exact_against_brute_force(leaves, kernels, seed):
    """Fails if the decoder is not the arg-max path of the forward model."""
    steps = 4
    pdf, initial = random_inputs(leaves, steps, seed)
    matrix = dense(kernels.operator(SIGMA_KM))
    (best, second), expected = brute_force(leaves, [matrix] * (steps - 1), pdf, initial)
    assert np.isfinite(best) and best - second > 1e-6  # a unique best path
    # pdf[0] is not used (the first step is the initial distribution) and a NaN in the
    # last step is a zero: neither may change the arg-max path
    pdf[0] = 0.0
    pdf[-1, np.flatnonzero(~leaves.blocked)[:5]] = np.nan
    (best2, _), expected2 = brute_force(leaves, [matrix] * (steps - 1), pdf, initial)
    assert np.isfinite(best2)
    expected, best = expected2, best2
    emission = emission_for(leaves, pdf, initial, np.zeros(steps))
    track = viterbi_mixed_healpix(emission, kernels, [SIGMA_KM])
    actual = np.searchsorted(leaves.zuniq, track["zuniq"].values)
    np.testing.assert_array_equal(actual, expected)
    assert log_chain(
        leaves, [matrix] * (steps - 1), pdf, initial, actual
    ) == pytest.approx(best, abs=1e-9)
    assert track["longitude"].values == pytest.approx(leaves.lon[actual])
    assert track["latitude"].values == pytest.approx(leaves.lat[actual])
    assert list(track.dims) == ["time"]
    xr.testing.assert_identical(track["time"], emission["time"])
    assert track["zuniq"].attrs == {"ellipsoid": "WGS84"}


def test_operator_is_read_with_rows_as_targets(leaves, kernels):
    """Fails if the operator is read the wrong way round (columns as targets).

    The weights are not symmetric between the coarse and the refined leaves. With a
    flat emission only the transitions decide, so a start leaf is taken for which
    the best path of ``A`` and the best path of ``A.T`` differ.
    """
    steps = 3
    matrix = dense(kernels.operator(SIGMA_KM))
    pdf = np.ones((steps, len(leaves)))
    different = []
    for start in np.flatnonzero(~leaves.blocked):
        initial = np.zeros(len(leaves))
        initial[start] = 1.0
        (best, second), right = brute_force(leaves, [matrix] * 2, pdf, initial)
        _, wrong = brute_force(leaves, [matrix.T] * 2, pdf, initial)
        if best - second > 1e-9 and not np.array_equal(right, wrong):
            different.append((initial, right))
    assert different
    initial, right = different[0]
    emission = emission_for(leaves, pdf, initial, np.zeros(steps))
    track = viterbi_mixed_healpix(emission, kernels, [SIGMA_KM])
    actual = np.searchsorted(leaves.zuniq, track["zuniq"].values)
    np.testing.assert_array_equal(actual, right)


def test_decodes_on_densities_not_masses(leaves, kernels):
    """Fails if the decoder maximises masses: a coarse leaf then collects the mass of
    its whole area at every step and beats the fine leaves of the river.

    With a flat emission only the transitions decide; a start is taken for which the
    best path on densities and the best path on masses differ, and the decoder must
    give the first one. The mass path visits more coarse leaves.
    """
    steps = 3
    matrix = dense(kernels.operator(SIGMA_KM))
    pdf = np.ones((steps, len(leaves)))
    found = None
    for start in np.flatnonzero(~leaves.blocked):
        initial = np.zeros(len(leaves))
        initial[start] = 1.0
        (best, second), right = brute_force(leaves, [matrix] * 2, pdf, initial)
        _, by_mass = brute_force(leaves, [matrix] * 2, pdf, initial, density=False)
        if best - second > 1e-9 and not np.array_equal(right, by_mass):
            found = (initial, right, by_mass)
            break
    assert found is not None
    initial, right, by_mass = found
    assert leaves.levels[by_mass].sum() < leaves.levels[right].sum()  # mass: coarser
    emission = emission_for(leaves, pdf, initial, np.zeros(steps))
    track = viterbi_mixed_healpix(emission, kernels, [SIGMA_KM])
    actual = np.searchsorted(leaves.zuniq, track["zuniq"].values)
    np.testing.assert_array_equal(actual, right)


def two_separate_leaves(wet):
    """Two level-7 leaves far apart (no move between them at SIGMA_KM)."""
    ids = np.array([1000, 9000], dtype="uint64")
    zuniq = healpix_geo.nested.to_zuniq(ids, np.full(2, LEVEL, dtype="uint8"))
    order = np.argsort(zuniq)
    ds = xr.Dataset(coords={"zuniq": ("cells", zuniq[order], {"ellipsoid": "WGS84"})})
    ds["mask"] = ("cells", np.ones(2, dtype=bool))
    ds["wet_fraction"] = ("cells", np.asarray(wet, dtype=float)[order])
    return read_leaf_set(ds), order


def test_a_confined_leaf_does_not_attract_the_track():
    """Fails if the decoder scores moves with ``A / w`` (or ``A``): the self-transition
    of a leaf that keeps all its mass is then ``1 / w``, and a leaf with little water
    wins at every step against the evidence.

    Two leaves without a move between them, water areas 1 and 0.1 (times the leaf
    area); the start and every step favour the first one. Staying must score 1 in
    both, so the track stays on the first leaf.
    """
    leaves, order = two_separate_leaves([1.0, 0.1])
    kernels = MixedWaterKernels(leaves)
    matrix = dense(kernels.operator(SIGMA_KM))
    np.testing.assert_allclose(matrix, np.eye(2))  # separate: the identity
    a = int(np.flatnonzero(order == 0)[0])  # position of the leaf with wet 1.0
    b = 1 - a
    steps = 4
    initial = np.zeros(2)
    initial[[a, b]] = [0.99, 0.01]
    pdf = np.zeros((steps, 2))
    pdf[:, a], pdf[:, b] = 1.0, 0.5
    emission = emission_for(leaves, pdf, initial, np.zeros(steps))
    track = viterbi_mixed_healpix(emission, kernels, [SIGMA_KM])
    np.testing.assert_array_equal(
        np.searchsorted(leaves.zuniq, track["zuniq"].values), [a] * steps
    )
    # with A / w the leaf with little water would win (the bug)
    w = water_area(leaves)
    by_a_over_w = np.log(initial / w) + (steps - 1) * (np.log(pdf[1]) - np.log(w))
    assert np.argmax(by_a_over_w) == b


def test_kernel_scores_cancel_the_normalisation(leaves, kernels):
    """Fails if the decoder's move scores depend on the normalisation ``Z``: staying
    scores 1 in every water leaf and no move scores more than staying."""
    matrix = dense(kernels.operator(SIGMA_KM))
    scores = kernel_scores(leaves, matrix)
    free = ~leaves.blocked
    np.testing.assert_allclose(np.diag(scores)[free], 1.0)
    assert scores[np.ix_(free, free)].max() <= 1.0 + 1e-12
    # the columns of the operator are not alike (land reflects), the scores are
    z = matrix[np.ix_(free, free)] / water_area(leaves)[free][:, None]
    assert np.ptp(np.diag(z)) > 0.1 * np.diag(z).mean()


def test_water_area_uses_the_wet_fraction():
    """Fails if the decoder divides by the whole leaf area when the leaf set has a wet
    fraction: the kernel weights a target leaf by its water area, not its area."""
    wet = read_leaf_set(make_ds(wet=True))
    assert wet.wet_fraction is not None and (wet.wet_fraction < 1).any()
    got = decode._log_water_area(wet, wet.blocked)
    free = ~wet.blocked
    np.testing.assert_allclose(got[free], np.log(water_area(wet))[free])
    assert not np.allclose(got[free], np.log(leaf_area_km2(wet))[free])


def test_path_stays_in_water(leaves, kernels):
    """Fails if the path enters a blocked leaf or jumps between leaves the operator
    does not connect (the wall must not be crossed except through the gap)."""
    steps = 12
    pdf, initial = random_inputs(leaves, steps, seed=7, zeros=False)
    # the blocked leaves attract the path: a decoder without the water rules goes there
    pdf[:, leaves.blocked] = 50.0
    emission = emission_for(leaves, pdf, initial, np.zeros(steps))
    track = viterbi_mixed_healpix(emission, kernels, [SIGMA_KM])
    path = np.searchsorted(leaves.zuniq, track["zuniq"].values)
    assert not leaves.blocked[path].any()
    matrix = dense(kernels.operator(SIGMA_KM))
    assert (matrix[path[1:], path[:-1]] > 0).all()


def test_emission_mask_is_respected(leaves, kernels):
    """Fails if the ``mask`` of the emission is ignored (a leaf it marks dry would be
    visited because its probability is huge)."""
    steps = 5
    pdf, initial = random_inputs(leaves, steps, seed=3, zeros=False)
    dry = np.flatnonzero(~leaves.blocked & (initial == 0))[:6]
    pdf[1:, dry] = 1e3
    emission = emission_for(leaves, pdf, initial, np.zeros(steps))
    unmasked = viterbi_mixed_healpix(emission, kernels, [SIGMA_KM])
    assert np.isin(np.searchsorted(leaves.zuniq, unmasked["zuniq"].values), dry).any()
    mask = ~leaves.blocked
    mask[dry] = False
    emission["mask"] = ("cells", mask)
    track = viterbi_mixed_healpix(emission, kernels, [SIGMA_KM])
    assert not np.isin(np.searchsorted(leaves.zuniq, track["zuniq"].values), dry).any()


def test_transition_uses_the_sigma_of_the_step_it_starts_from(leaves, kernels):
    """Fails if the transition t - 1 -> t uses ``predictor_index[t]`` instead of
    ``predictor_index[t - 1]``: the two readings give different paths here."""
    n = len(leaves)
    wide = dense(kernels.operator(SIGMA_KM))
    narrow = dense(kernels.operator(NARROW_KM))
    free = ~leaves.blocked
    start = int(np.flatnonzero(free)[0])
    # reached from `start` by the wide kernel and not by the narrow one
    far = np.flatnonzero(free & (wide[:, start] > 0) & (narrow[:, start] == 0))
    assert far.size > 0
    pdf = np.full((3, n), 0.05)
    pdf[1:, far[0]] = 50.0
    initial = np.zeros(n)
    initial[start] = 1.0
    indices = np.array([1, 0, 0])  # sigmas = [narrow, wide]: wide for step 0 -> 1
    sigmas = [NARROW_KM, SIGMA_KM]
    matrices = {0: narrow, 1: wide}

    def best(transition_indices):
        chain = [matrices[i] for i in transition_indices]
        return brute_force(leaves, chain, pdf, initial)[1]

    right = best(indices[:-1])
    wrong = best(indices[1:])
    assert not np.array_equal(right, wrong)
    emission = emission_for(leaves, pdf, initial, indices)
    track = viterbi_mixed_healpix(emission, kernels, sigmas)
    actual = np.searchsorted(leaves.zuniq, track["zuniq"].values)
    np.testing.assert_array_equal(actual, right)


def test_predictor_index_and_sigma_validation(leaves, kernels):
    """Fails if an out-of-range index is not refused (even the one of the last step,
    which no transition uses), or if two sigmas without an index are accepted."""
    pdf, initial = random_inputs(leaves, 3, seed=1, zeros=False)
    for bad in ([0, 0, 2], [0, -1, 0], [2, 0, 0]):
        emission = emission_for(leaves, pdf, initial, bad)
        with pytest.raises(ValueError, match="predictor_index is out of range"):
            viterbi_mixed_healpix(emission, kernels, [SIGMA_KM, NARROW_KM])
    emission = emission_for(leaves, pdf, initial)
    with pytest.raises(ValueError, match="predictor_index is needed"):
        viterbi_mixed_healpix(emission, kernels, [SIGMA_KM, NARROW_KM])
    # one sigma needs no index
    track = viterbi_mixed_healpix(emission, kernels, SIGMA_KM)
    with_index = viterbi_mixed_healpix(
        emission_for(leaves, pdf, initial, np.zeros(3)), kernels, [SIGMA_KM]
    )
    xr.testing.assert_identical(track, with_index)


def test_sigma_is_used_exactly_so_the_cache_is_shared(leaves, monkeypatch):
    """Fails if the decoder rounds sigma: a fitted sigma would build a second operator
    (the cache keys on the exact value) and the model would not be the filter's."""
    fresh = MixedWaterKernels(leaves)
    sigma = 37.123456789012345
    pdf, initial = random_inputs(leaves, 4, seed=6, zeros=False)
    GaussianMixedHealpixAnalyse(fresh, sigma=sigma).predict(initial)
    spy = Spy(monkeypatch)
    emission = emission_for(leaves, pdf, initial, np.zeros(4))
    viterbi_mixed_healpix(emission, fresh, [sigma])
    assert spy.calls["multiorder_filter_operator"] == 0
    assert fresh.cached_sigmas == [pytest.approx(sigma)]


def test_sigma_equal_to_the_cap_decodes(leaves):
    """Fails if the sigma handed to the kernels differs from the predictor's: with
    ``max_step_km = 200 / 3`` a rounded sigma is wider than the cap and is refused."""
    cap = 200 / 3
    capped = MixedWaterKernels(leaves, max_step_km=cap)
    pdf, initial = random_inputs(leaves, 3, seed=8, zeros=False)
    GaussianMixedHealpixAnalyse(capped, sigma=cap).predict(initial)  # the filter works
    emission = emission_for(leaves, pdf, initial, np.zeros(3))
    track = viterbi_mixed_healpix(emission, capped, [cap])
    assert track.sizes["time"] == 3


def test_first_step_is_not_masked_like_the_forward_filter(leaves, kernels):
    """Fails if the initial step is restricted to the emission mask: the forward
    filter does not mask the initial state, so mass on a leaf the mask marks dry
    (not blocked) is a valid start and the decoder must not say "no feasible path"."""
    pdf, initial = random_inputs(leaves, 3, seed=9, zeros=False)
    dry = int(np.flatnonzero(~leaves.blocked)[0])
    initial = np.zeros(len(leaves))
    initial[dry] = 1.0
    mask = ~leaves.blocked
    mask[dry] = False
    emission = emission_for(leaves, pdf, initial, np.zeros(3))
    emission["mask"] = ("cells", mask)
    track = viterbi_mixed_healpix(emission, kernels, SIGMA_KM)
    path = np.searchsorted(leaves.zuniq, track["zuniq"].values)
    assert path[0] == dry
    assert mask[path[1:]].all()


@pytest.mark.parametrize("land_handling", ["lattice", "none"])
def test_first_step_never_starts_on_a_blocked_leaf(land_handling):
    """Fails if blocked leaves are allowed at the first step. With one time step no
    operator row is read, so only the guard on the blocked leaves keeps the path on
    water (initial: 0.9 on a blocked leaf, 0.1 on water, no mask)."""
    leaves = read_leaf_set(make_ds())
    kernels = MixedWaterKernels(leaves, land_handling=land_handling)
    initial = np.zeros(len(leaves))
    initial[np.flatnonzero(leaves.blocked)[0]] = 0.9
    water = int(np.flatnonzero(~leaves.blocked)[0])
    initial[water] = 0.1
    emission = emission_for(leaves, np.ones((1, len(leaves))), initial)
    del emission["mask"]
    track = viterbi_mixed_healpix(emission, kernels, SIGMA_KM)
    assert np.searchsorted(leaves.zuniq, track["zuniq"].values).tolist() == [water]


def test_negative_probabilities_are_refused(leaves, kernels):
    """Fails if a negative emission or initial value is accepted: its log is NaN and
    the final arg-max could pick that leaf (the forward filter does not clip)."""
    pdf, initial = random_inputs(leaves, 3, seed=10, zeros=False)
    last = np.flatnonzero(~leaves.blocked)[0]
    bad = pdf.copy()
    bad[-1, last] = -1e-12
    with pytest.raises(ValueError, match="pdf has negative values"):
        viterbi_mixed_healpix(emission_for(leaves, bad, initial), kernels, SIGMA_KM)
    neg = initial.copy()
    neg[last] = -0.1
    with pytest.raises(ValueError, match="initial has negative values"):
        viterbi_mixed_healpix(emission_for(leaves, pdf, neg), kernels, SIGMA_KM)


def test_misaligned_emission_raises_before_any_computation(leaves, monkeypatch):
    """Fails if the leaves of the emission are not compared with the kernel leaf set:
    a reordered term would be decoded position by position, silently shifted."""
    fresh = MixedWaterKernels(leaves)
    spy = Spy(monkeypatch)
    pdf, initial = random_inputs(leaves, 3, seed=2, zeros=False)
    emission = emission_for(leaves, pdf, initial, np.zeros(3))
    reordered = emission.isel(cells=np.arange(len(leaves))[::-1])
    with pytest.raises(ValueError, match="the leaves are the same in another order"):
        viterbi_mixed_healpix(reordered, fresh, [SIGMA_KM])
    shorter = emission.isel(cells=slice(0, len(leaves) - 1))
    with pytest.raises(ValueError, match="leaves"):
        viterbi_mixed_healpix(shorter, fresh, [SIGMA_KM])
    assert sum(spy.calls.values()) == 0
    assert fresh.cached_sigmas == []


def test_no_feasible_path(leaves, kernels):
    """Fails if an emission that no path can satisfy returns a path anyway."""
    pdf, initial = random_inputs(leaves, 4, seed=4, zeros=False)
    zero = pdf.copy()
    zero[2] = 0.0
    with pytest.raises(ValueError, match="no feasible path"):
        viterbi_mixed_healpix(emission_for(leaves, zero, initial), kernels, SIGMA_KM)
    # all the initial mass on a blocked leaf
    start = np.zeros(len(leaves))
    start[np.flatnonzero(leaves.blocked)[0]] = 1.0
    with pytest.raises(ValueError, match="no feasible path"):
        viterbi_mixed_healpix(emission_for(leaves, pdf, start), kernels, SIGMA_KM)


def ring_patch(level, rings):
    """Nested ids of a patch of one level: the centre and ``rings`` rings around it."""
    centre = np.asarray(
        healpix_geo.nested.lonlat_to_healpix(
            np.array([10.0]), np.array([45.0]), level, ellipsoid="WGS84"
        ),
        dtype="uint64",
    )
    layers = [np.array(centre, dtype="uint64")]
    seen = {int(centre[0])}
    for _ in range(rings):
        around = np.asarray(
            healpix_geo.nested.neighbours(layers[-1], level), dtype=np.int64
        ).ravel()
        new = sorted({int(v) for v in around if v >= 0} - seen)
        seen |= set(new)
        layers.append(np.array(new, dtype="uint64"))
    return layers


def one_level_leaves(level, rings):
    layers = ring_patch(level, rings)
    ids = np.sort(np.concatenate(layers))
    zuniq = healpix_geo.nested.to_zuniq(ids, np.full(ids.size, level, dtype="uint8"))
    ds = xr.Dataset(
        coords={"zuniq": ("cells", zuniq, {"ellipsoid": "WGS84"})},
        data_vars={"mask": ("cells", np.ones(ids.size, dtype=bool))},
    )
    return read_leaf_set(ds), layers


def outward_track(leaves, layers, level):
    """One leaf per ring, each next to the previous one: a track of 1 ring per step."""
    ids = leaves.ids
    track = [int(layers[0][0])]
    for layer in layers[1:]:
        around = set(
            int(v)
            for v in np.asarray(
                healpix_geo.nested.neighbours(
                    np.array([track[-1]], dtype="uint64"), level
                )
            ).ravel()
            if v >= 0
        )
        track.append(max(around & {int(v) for v in layer}))
    return np.searchsorted(ids, np.array(track, dtype="uint64"))


def sharp_emission(leaves, track):
    n = len(leaves)
    pdf = np.full((len(track), n), 1e-6)
    pdf[np.arange(len(track)), track] = 1.0
    initial = np.zeros(n)
    initial[track[0]] = 1.0
    return pdf, initial


def test_agrees_with_the_uniform_decoder_on_a_pinned_track():
    """Fails if the two decoders disagree on a track that the emission pins down.

    The two are different algorithms (shortest path through water with the leaf
    graph for the mixed one, Gaussian of the centre distances for the uniform one),
    so their weights differ and an unconstrained emission need not give the same
    path. A sharp emission along neighbouring leaves leaves one sensible path.
    """
    leaves, layers = one_level_leaves(LEVEL, 3)
    track = outward_track(leaves, layers, LEVEL)
    pdf, initial = sharp_emission(leaves, track)
    steps = len(track)
    emission = emission_for(leaves, pdf, initial, np.zeros(steps))
    mixed = viterbi_mixed_healpix(emission, MixedWaterKernels(leaves), [SIGMA_KM])
    np.testing.assert_array_equal(
        np.searchsorted(leaves.zuniq, mixed["zuniq"].values), track
    )
    uniform_emission = xr.Dataset(
        {
            "pdf": (("time", "cells"), pdf),
            "initial": ("cells", initial),
            "mask": ("cells", np.ones(len(leaves), dtype=bool)),
            "predictor_index": ("time", np.zeros(steps, dtype=np.int32)),
        },
        coords={"cell_ids": ("cells", leaves.ids), "time": emission["time"].values},
    ).dggs.decode(
        {
            "grid_name": "healpix",
            "level": LEVEL,
            "indexing_scheme": "nested",
            "ellipsoid": "WGS84",
        }
    )
    uniform = viterbi_healpix(uniform_emission, [SIGMA_KM])
    np.testing.assert_array_equal(uniform["cell_ids"].values, leaves.ids[track])
    np.testing.assert_allclose(mixed["longitude"], uniform["longitude"])
    np.testing.assert_allclose(mixed["latitude"], uniform["latitude"])


def test_back_pointers_hold_leaf_positions_beyond_255():
    """Fails if the back-pointer type is too small for the number of leaves: a path
    through a leaf at a position above 255 would be corrupted."""
    leaves, layers = one_level_leaves(8, 12)
    assert len(leaves) > 255
    track = outward_track(leaves, layers, 8)
    assert track.max() > 255
    pdf, initial = sharp_emission(leaves, track)
    emission = emission_for(leaves, pdf, initial, np.zeros(len(track)))
    result = viterbi_mixed_healpix(emission, MixedWaterKernels(leaves), [SIGMA_KM])
    np.testing.assert_array_equal(
        np.searchsorted(leaves.zuniq, result["zuniq"].values), track
    )


def test_csr_step_by_hand():
    """Fails if the step does not take the best source per target, keeps a source for a
    target without a finite score, or does not apply the emission and the ocean mask."""
    # rows are targets: 0 <- {0: w=.5, 1: w=.5}; 1 <- {1: 1}; 2 <- {} ; 3 <- {0, 1}
    row_offsets = np.array([0, 2, 3, 3, 5])
    columns = np.array([0, 1, 1, 0, 1], dtype=np.int32)
    weights = np.array([0.5, 0.5, 1.0, 0.25, 0.75])
    with np.errstate(divide="ignore"):
        log_w = np.log(weights)
        previous = np.log(np.array([0.2, 0.6, 0.0, 0.0]))
        emission = np.log(np.array([1.0, 0.5, 1.0, 1.0]))
    ocean = np.array([True, True, True, False])
    best = np.empty(4)
    sources = np.zeros(4, dtype=np.uint16)
    decode._viterbi_csr_step(
        previous, row_offsets, columns, log_w, emission, ocean, best, sources
    )
    np.testing.assert_allclose(
        best,
        np.log([0.3, 0.3, 0.0, 0.0]),
    )
    assert list(sources[:2]) == [1, 1]
    assert sources[2] == 0
    assert best[2] == -np.inf and best[3] == -np.inf


def mixed_estimator(kernels, sigma=(SIGMA_KM,)):
    return EagerEstimator(
        predictor_factory=curry(GaussianMixedHealpixAnalyse, kernels=kernels),
        sigma=list(sigma),
    )


def test_estimator_refuses_predictors_with_different_kernels(leaves, kernels):
    """Fails if two predictors with their own kernels objects are accepted: the
    decoder would use the operators of only one of them."""
    other = MixedWaterKernels(leaves)
    made = iter([kernels, other])
    estimator = EagerEstimator(
        predictor_factory=lambda sigma: GaussianMixedHealpixAnalyse(
            kernels=next(made), sigma=sigma
        ),
        sigma=[SIGMA_KM, NARROW_KM],
    )
    pdf, initial = random_inputs(leaves, 3, seed=11, zeros=False)
    emission = emission_for(leaves, pdf, initial, np.zeros(3))
    with pytest.raises(ValueError, match="do not share one kernels object"):
        estimator.decode(emission, mode="viterbi_healpix", additional_quantities=None)


def test_estimator_dispatch(leaves, kernels):
    """Fails if "viterbi_healpix" on a zuniq grid does not reach the mixed decoder
    with the kernels of the predictor, or if the legacy "viterbi" is not refused."""
    steps = 5
    pdf, initial = random_inputs(leaves, steps, seed=5, zeros=False)
    emission = emission_for(leaves, pdf, initial, np.zeros(steps))
    estimator = mixed_estimator(kernels)
    trajectory = estimator.decode(
        emission, mode="viterbi_healpix", additional_quantities=None
    )
    expected = viterbi_mixed_healpix(emission, kernels, [SIGMA_KM])
    assert trajectory.df.geometry.x.to_numpy() == pytest.approx(
        expected["longitude"].values
    )
    assert trajectory.df.geometry.y.to_numpy() == pytest.approx(
        expected["latitude"].values
    )
    assert (trajectory.df["zuniq"].to_numpy() == expected["zuniq"].values).all()
    with pytest.raises(ValueError, match='"viterbi" is not available'):
        estimator.decode(emission, mode="viterbi", additional_quantities=None)
    # a zuniq grid with another predictor: a clear error, not a failure deep inside
    other = EagerEstimator(predictor_factory=lambda sigma: object(), sigma=[SIGMA_KM])
    with pytest.raises(ValueError, match="GaussianMixedHealpixAnalyse"):
        other.decode(emission, mode="viterbi_healpix", additional_quantities=None)
