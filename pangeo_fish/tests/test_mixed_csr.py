"""CSR application of the mixed-level movement operators.

The reference is the previous path, ``apply_filter_operator`` (``csr_backend="gather"``).
"""

import gc
import weakref

import healpix_analyse
import numpy as np
import pytest
import xarray as xr

from pangeo_fish import helpers
from pangeo_fish.hmm.decode import viterbi_mixed_healpix
from pangeo_fish.hmm.filter import backward, forward, score
from pangeo_fish.hmm.mixed import MixedWaterKernels
from pangeo_fish.hmm.prediction import GaussianMixedHealpixAnalyse
from pangeo_fish.mixed import read_leaf_set, stuck_leaves
from pangeo_fish.tests.test_decode_mixed import emission_for, random_inputs
from pangeo_fish.tests.test_mixed_kernels import SIGMA_KM, make_ds

BACKENDS = ("torch", "scipy", "gather")
STEPS = 6


@pytest.fixture(scope="module")
def leaves():
    return read_leaf_set(make_ds())


def run(leaves, backend):
    kernels = MixedWaterKernels(leaves, csr_backend=backend)
    predictors = [GaussianMixedHealpixAnalyse(kernels, s) for s in (SIGMA_KM, 25.0)]
    indices = [0, 1, 0, 0, 1]
    pdf, initial = random_inputs(leaves, STEPS, seed=3, zeros=False)
    mask = ~leaves.blocked
    fwd_pred, states = forward(pdf, predictors, indices, initial, mask=mask)
    _, smoothed = backward(states, fwd_pred, predictors, indices, mask=mask)
    logl = score(pdf, predictors, indices, initial, mask=mask)
    return fwd_pred, states, smoothed, logl


@pytest.fixture(scope="module")
def results(leaves):
    return {b: run(leaves, b) for b in BACKENDS}


@pytest.mark.parametrize("backend", ["torch", "scipy"])
def test_forward_backward_and_loglikelihood_equal_the_gather(results, backend):
    ref, got = results["gather"], results[backend]
    for a, b in zip(ref[:3], got[:3]):
        np.testing.assert_allclose(b, a, rtol=0, atol=1e-12)
    np.testing.assert_allclose(np.asarray(got[3]), np.asarray(ref[3]), rtol=1e-12)
    assert np.isfinite(np.asarray(ref[3])).all()


def test_viterbi_on_every_backend_equals_the_gather_and_is_not_the_csr(leaves):
    """Viterbi reads the arrays of the forward CSR: no tuple kept, no transpose built."""
    pdf, initial = random_inputs(leaves, 5, seed=1)
    emission = emission_for(leaves, pdf, initial)
    ref = viterbi_mixed_healpix(
        emission, MixedWaterKernels(leaves, csr_backend="gather"), [SIGMA_KM]
    )
    for backend in ("torch", "scipy"):
        kernels = MixedWaterKernels(leaves, csr_backend=backend)
        got = viterbi_mixed_healpix(emission, kernels, [SIGMA_KM])
        xr.testing.assert_identical(got, ref)
        entry = kernels._entry(SIGMA_KM)
        assert entry.operator is None and entry.csr_transpose is None
        assert entry.csr is not None


@pytest.mark.parametrize("backend", ["torch", "scipy"])
def test_the_csr_object_uses_the_requested_backend(leaves, backend):
    kernels = MixedWaterKernels(leaves, csr_backend=backend)
    for transpose in (False, True):
        matrix = kernels.matrix(SIGMA_KM, transpose=transpose)
        assert matrix.backend == backend
    # the transpose CSR is built without keeping a transpose tuple
    assert kernels._entry(SIGMA_KM).transpose is None


def test_float32_input_adds_no_second_matrix(leaves):
    kernels = MixedWaterKernels(leaves, csr_backend="scipy")
    predictor = GaussianMixedHealpixAnalyse(kernels, SIGMA_KM)
    x = random_inputs(leaves, 2, seed=2, zeros=False)[0][0]
    before = kernels.matrix(SIGMA_KM).nbytes
    out = predictor.predict(x.astype("float32"))
    assert out.dtype == np.float32
    assert kernels.matrix(SIGMA_KM).nbytes == before


def test_optimize_pdf_passes_csr_backend_to_the_kernels(monkeypatch):
    from pangeo_fish.tests.test_mixed_helpers import fit, make_emission

    made = []

    class Spy(MixedWaterKernels):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            made.append(self)

    monkeypatch.setattr(helpers, "MixedWaterKernels", Spy)
    emission, _ = make_emission()
    # random emissions: the fit runs to the upper bound of sigma, and says so
    with pytest.warns(UserWarning, match="upper bound"):
        fit(emission, csr_backend="gather")
    assert made and all(k.csr_backend == "gather" for k in made)
    made.clear()
    with pytest.warns(UserWarning, match="upper bound"):
        params, _ = fit(emission)
    assert made and all(k.settings["csr_backend"] == "scipy" for k in made)
    assert params["predictor_factory"]["kwargs"]["csr_backend"] == "scipy"


def test_the_cache_holds_the_csr_objects_built_once(leaves, monkeypatch):
    calls = []
    original = healpix_analyse.filter_operator_csr

    def spy(*args, **kwargs):
        calls.append(kwargs.get("transpose", False))
        return original(*args, **kwargs)

    monkeypatch.setattr(healpix_analyse, "filter_operator_csr", spy)
    kernels = MixedWaterKernels(leaves, csr_backend="scipy")
    forward_matrix = kernels.matrix(SIGMA_KM)
    backward_matrix = kernels.matrix(SIGMA_KM, transpose=True)
    for _ in range(5):
        assert kernels.matrix(SIGMA_KM) is forward_matrix
        assert kernels.matrix(SIGMA_KM, transpose=True) is backward_matrix
    assert len(calls) == 2  # one per operator, none per step
    predictors = [GaussianMixedHealpixAnalyse(kernels, SIGMA_KM)]
    pdf, initial = random_inputs(leaves, STEPS, seed=3, zeros=False)
    p, s = forward(pdf, predictors, [0] * 5, initial)
    backward(s, p, predictors, [0] * 5)
    assert len(calls) == 2
    # the CSR objects go with their cache entry (maxsize rule)
    small = MixedWaterKernels(leaves, csr_backend="scipy", maxsize=1)
    first = small.matrix(SIGMA_KM)
    small.matrix(25.0)
    assert small.cached_sigmas == [25.0]
    assert small.matrix(SIGMA_KM) is not first


def test_gather_returns_the_operator_tuple_and_none_picks_scipy(leaves):
    assert isinstance(
        MixedWaterKernels(leaves, csr_backend="gather").matrix(SIGMA_KM), tuple
    )
    default = MixedWaterKernels(leaves)
    assert default.resolved_csr_backend == "scipy"
    assert default.matrix(SIGMA_KM).backend == "scipy"
    assert isinstance(default.matrix(SIGMA_KM), healpix_analyse.FilterOperatorCSR)
    with pytest.raises(ValueError, match="csr_backend"):
        MixedWaterKernels(leaves, csr_backend="cuda")


def test_the_backend_is_recorded_in_the_run_parameters():
    factory = helpers._get_predictor_factory(
        make_ds(),
        3.0,
        ["cells"],
        "HealpixAnalyseMixedConv",
        normalization="source",
        csr_backend="scipy",
    )
    kwargs = helpers._update_params_dict(factory, {})["predictor_factory"]["kwargs"]
    assert kwargs["csr_backend"] == "scipy"
    params = helpers.create_parameters(
        [SIGMA_KM],
        n_steps=3,
        class_name="GaussianMixedHealpixAnalyse",
        csr_backend="gather",
    )
    assert params["predictor_factory"]["kwargs"]["csr_backend"] == "gather"
    assert helpers._mixed_settings({"csr_backend": "None"}, 1)["csr_backend"] is None
    assert (
        helpers._mixed_settings({"csr_backend": "scipy"}, 1)["csr_backend"] == "scipy"
    )


@pytest.mark.parametrize("backend", ["torch", "scipy"])
def test_the_operator_tuple_is_not_kept_and_equals_the_gather(leaves, backend):
    """Fails if the tuple stays in the cache, or the arrays read back from the CSR differ."""
    gather = MixedWaterKernels(leaves, csr_backend="gather")
    kernels = MixedWaterKernels(leaves, csr_backend=backend)
    got = kernels.csr_arrays(SIGMA_KM)
    assert kernels._entry(SIGMA_KM).operator is None
    expected = gather.operator(SIGMA_KM)
    np.testing.assert_array_equal(got.row_offsets, expected.row_offsets)
    np.testing.assert_array_equal(got.column_indices, expected.column_indices)
    np.testing.assert_array_equal(got.weights, expected.weights)
    assert got.n_columns == expected.n_columns


@pytest.mark.parametrize("backend", ["torch", "scipy"])
def test_the_built_tuple_is_freed_and_the_views_are_read_only(
    monkeypatch, leaves, backend
):
    """Fails if the tuple of the library stays alive, or a user can edit the filter."""
    kernels = MixedWaterKernels(leaves, csr_backend=backend)
    refs = []
    original = kernels._build

    def spy(sigma_m):
        operator = original(sigma_m)
        refs.extend(weakref.ref(a) for a in operator[:3])
        return operator

    monkeypatch.setattr(kernels, "_build", spy)
    operator = kernels.csr_arrays(SIGMA_KM)
    gc.collect()
    assert len(refs) == 3 and all(r() is None for r in refs)
    for array in operator[:3]:
        assert not array.flags.writeable
        with pytest.raises(ValueError):
            array[...] = 0
    before = kernels.matrix(SIGMA_KM).apply(np.ones((1, len(leaves))))
    with pytest.raises(ValueError):
        kernels.operator(SIGMA_KM).weights[0] = 5.0
    after = kernels.matrix(SIGMA_KM).apply(np.ones((1, len(leaves))))
    np.testing.assert_array_equal(before, after)


@pytest.mark.parametrize("max_step_km", [None, 300.0])
@pytest.mark.parametrize("sigma_km", [2.0, 5.0, SIGMA_KM])
@pytest.mark.parametrize("backend", ["torch", "scipy"])
def test_viterbi_and_stuck_leaves_equal_the_gather(backend, sigma_km, max_step_km):
    """Fails if reading the CSR arrays changes a path or a stuck count (also with zeros)."""
    leaves = read_leaf_set(make_ds(wet=True))
    pdf, initial = random_inputs(leaves, 5, seed=2)
    emission = emission_for(leaves, pdf, initial)
    ref_kernels = MixedWaterKernels(
        leaves, csr_backend="gather", max_step_km=max_step_km
    )
    kernels = MixedWaterKernels(leaves, csr_backend=backend, max_step_km=max_step_km)
    xr.testing.assert_identical(
        viterbi_mixed_healpix(emission, kernels, [sigma_km]),
        viterbi_mixed_healpix(emission, ref_kernels, [sigma_km]),
    )
    assert stuck_leaves(kernels, sigma_km=sigma_km) == stuck_leaves(
        ref_kernels, sigma_km=sigma_km
    )
    assert kernels._entry(sigma_km).operator is None
