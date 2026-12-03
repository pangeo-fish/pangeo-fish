"""CSR application of the mixed-level movement operators.

The reference is the previous path, ``apply_filter_operator`` (``csr_backend="gather"``).
"""

import healpix_analyse
import numpy as np
import pytest
import xarray as xr

from pangeo_fish import helpers
from pangeo_fish.hmm.decode import viterbi_mixed_healpix
from pangeo_fish.hmm.filter import backward, forward, score
from pangeo_fish.hmm.mixed import MixedWaterKernels
from pangeo_fish.hmm.prediction import GaussianMixedHealpixAnalyse
from pangeo_fish.mixed import read_leaf_set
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


@pytest.mark.parametrize("backend", BACKENDS)
def test_viterbi_is_unchanged(leaves, backend):
    pdf, initial = random_inputs(leaves, 5, seed=1)
    emission = emission_for(leaves, pdf, initial)
    got = viterbi_mixed_healpix(
        emission, MixedWaterKernels(leaves, csr_backend=backend), [SIGMA_KM]
    )
    ref = viterbi_mixed_healpix(
        emission, MixedWaterKernels(leaves, csr_backend="gather"), [SIGMA_KM]
    )
    xr.testing.assert_identical(got, ref)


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


def test_gather_returns_the_operator_tuple_and_none_picks_a_csr(leaves):
    assert isinstance(
        MixedWaterKernels(leaves, csr_backend="gather").matrix(SIGMA_KM), tuple
    )
    default = MixedWaterKernels(leaves)
    assert default.resolved_csr_backend in ("torch", "scipy")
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
