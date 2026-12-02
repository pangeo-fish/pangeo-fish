"""The backward pass of the smoother applies the transpose of the movement operator."""

from itertools import product

import numpy as np
import pandas as pd
import pytest
import torch
import xarray as xr

from pangeo_fish.hmm.estimator import CachedEstimator, EagerEstimator
from pangeo_fish.hmm.filter import backward, forward, forward_backward

LEVEL = 10
CELL_RAD = np.sqrt(np.pi / 3) / 2**LEVEL
# sigma is in km per time step: cells on the WGS84 radius
CELL_KM = CELL_RAD * 6371.0071809
N_STEPS = 6


@pytest.fixture(scope="module")
def coast():
    """A coastal patch of 361 cells: a diagonal coast and an island (land is True)."""
    pytest.importorskip("healpix_analyse")
    from healpix_geo import nested

    centre = nested.lonlat_to_healpix(
        np.array([3.5]), np.array([51.4]), LEVEL, ellipsoid="WGS84"
    )
    ring = np.asarray(
        nested.kth_neighbourhood(np.asarray(centre, dtype=np.uint64), LEVEL, 9)
    )[0]
    cells = np.unique(ring[ring >= 0].astype(np.uint64))
    lon, lat = nested.healpix_to_lonlat(cells, LEVEL, ellipsoid="WGS84")
    cell = 0.057  # degrees
    x, y = (lon - np.median(lon)) / cell, (lat - np.median(lat)) / cell
    land = (0.6 * x + y > 2.0) | ((x + 2.0) ** 2 + (y + 1.0) ** 2 < 1.5**2)
    return cells, land


def _grid_info():
    from xdggs.healpix import HealpixInfo

    return HealpixInfo(level=LEVEL, indexing_scheme="nested")


def _hmm_predictor(name, cells, land):
    from pangeo_fish.hmm import prediction

    sigma = 3 * CELL_KM
    float32 = name.endswith("-float32")
    name = name.removesuffix("-float32")
    dtype = {} if float32 else {"dtype": torch.float64}
    if name == "HealpixConv":
        return prediction.Gaussian1DHealpix(
            cell_ids=cells,
            grid_info=_grid_info(),
            sigma=1.5 * CELL_KM,
            truncate=4.0,
            weights_threshold=1e-8,
            ellipsoid="WGS84",
        )
    if name == "LargeHealpixConv":
        return prediction.UpDownGaussian1DHealpix(
            cell_ids=cells,
            grid_info=_grid_info(),
            sigma=sigma,
            ellipsoid="WGS84",
            **dtype,
        )
    if name == "OldUpDownGaussian1DHealpix":
        return prediction.OldUpDownGaussian1DHealpix(
            cell_ids=cells,
            grid_info=_grid_info(),
            sigma=sigma,
            ellipsoid="WGS84",
            dtype=torch.float64,
        )
    if name in ("FFTConv", "FFTConv-average"):
        return prediction.FFTGaussian1DHealpix(
            cell_ids=xr.DataArray(cells, dims="cells", attrs={"ellipsoid": "WGS84"}),
            grid_info=_grid_info(),
            sigma=1.5 * CELL_KM,
            ellipsoid="WGS84",
            max_sigma=10 * sigma,
            projection="average" if name.endswith("average") else "conservative",
        )
    if name in ("HealpixAnalyseConv", "HealpixAnalyseConv-source"):
        return prediction.GaussianHealpixAnalyse(
            cell_ids=cells,
            grid_info=_grid_info(),
            sigma=1.5 * CELL_KM,
            normalization="source" if name.endswith("source") else "full_disc",
        )
    if name == "HealpixAnalyseConv-barrier":
        return prediction.GaussianHealpixAnalyse(
            cell_ids=cells,
            grid_info=_grid_info(),
            sigma=1.5 * CELL_KM,
            land_barrier=True,
            blocked_cells=cells[land],
        )
    if name == "HealpixAnalyseLargeConv":
        return prediction.LargeGaussianHealpixAnalyse(
            cell_ids=cells, grid_info=_grid_info(), sigma=sigma, **dtype
        )
    raise ValueError(name)


PREDICTORS = [
    "HealpixConv",
    "LargeHealpixConv",
    "FFTConv",
    "FFTConv-average",
    "OldUpDownGaussian1DHealpix",
    "HealpixAnalyseConv",
    "HealpixAnalyseConv-source",
    "HealpixAnalyseConv-barrier",
    "HealpixAnalyseLargeConv",
]
FLOAT32_PREDICTORS = ["LargeHealpixConv-float32", "HealpixAnalyseLargeConv-float32"]


def _dense(predict, n):
    matrix = np.zeros((n, n))
    for j in range(n):
        unit = np.zeros(n)
        unit[j] = 1.0
        matrix[:, j] = predict(unit)
    return matrix


def _inputs(land, seed=0):
    """Emission (zero on land) and an initial position in the water."""
    rng = np.random.default_rng(seed)
    n = land.size
    emission = rng.random((N_STEPS, n)) + 0.05
    emission[:, land] = 0.0
    initial = np.zeros(n)
    initial[np.flatnonzero(~land)[10]] = 1.0
    return emission, initial


def _brute_force(emission, initial, A, A_T):
    """Dense forward-backward with the textbook recursions (no shared code)."""
    steps = emission.shape[0] - 1
    return _brute_force_steps(emission, initial, [A] * steps, [A_T] * steps)


def _brute_force_steps(emission, initial, matrices, transposes):
    """The same with one operator (and its transpose) per transition."""
    n_steps = emission.shape[0]
    alpha = [initial]
    for t in range(1, n_steps):
        a = emission[t] * (matrices[t - 1] @ alpha[-1])
        alpha.append(a / a.sum())
    beta = np.ones_like(initial)
    smoothed = [alpha[-1]]
    for t in range(n_steps - 2, -1, -1):
        beta = transposes[t] @ (emission[t + 1] * beta)
        beta = beta / beta.sum()
        g = alpha[t] * beta
        smoothed.append(g / g.sum())
    return np.stack(smoothed[::-1])


def _forward_backward(predictor, emission, initial, **kwargs):
    return forward_backward(
        emission=emission,
        predictors=[predictor],
        predictor_indices=np.zeros(N_STEPS - 1, dtype=int),
        initial_probability=initial,
        **kwargs,
    )


class WithoutBackward:
    """Hides ``predict_backward``: the backward pass applies ``predict``."""

    def __init__(self, predictor):
        self.predict = predictor.predict


def _tolerance(name):
    return 1e-6 if name.endswith("-float32") else 1e-10


@pytest.mark.parametrize("name", PREDICTORS + FLOAT32_PREDICTORS)
def test_predict_backward_is_the_transpose_of_predict(coast, name):
    cells, land = coast
    predictor = _hmm_predictor(name, cells, land)
    forward_matrix = _dense(predictor.predict, cells.size)
    backward_matrix = _dense(predictor.predict_backward, cells.size)
    np.testing.assert_allclose(backward_matrix, forward_matrix.T, atol=_tolerance(name))


@pytest.mark.parametrize("name", PREDICTORS + FLOAT32_PREDICTORS)
def test_smoothed_states_match_dense_forward_backward(coast, name):
    cells, land = coast
    predictor = _hmm_predictor(name, cells, land)
    emission, initial = _inputs(land)

    A = _dense(predictor.predict, cells.size)
    expected = _brute_force(emission, initial, A, A.T)
    actual = _forward_backward(predictor, emission, initial)

    np.testing.assert_allclose(actual, expected, rtol=0, atol=_tolerance(name) * 10)


@pytest.mark.parametrize(
    "name", ["FFTConv", "LargeHealpixConv", "HealpixAnalyseConv-source"]
)
def test_applying_the_forward_operator_backwards_is_detected(coast, name):
    """The brute-force comparison fails on the former recursion (no transpose)."""
    cells, land = coast
    predictor = _hmm_predictor(name, cells, land)
    emission, initial = _inputs(land)

    A = _dense(predictor.predict, cells.size)
    expected = _brute_force(emission, initial, A, A.T)
    former = _forward_backward(WithoutBackward(predictor), emission, initial)

    assert np.abs(former - expected).max() > 1e-4


def test_symmetric_predictors_are_unchanged():
    from pangeo_fish.hmm.prediction import Gaussian2DCartesian

    rng = np.random.default_rng(1)
    emission = rng.random((N_STEPS, 12, 15)) + 0.05
    initial = np.zeros((12, 15))
    initial[4, 5] = 1.0
    predictor = Gaussian2DCartesian(sigma=1.2)

    assert not hasattr(predictor, "predict_backward")
    result = _forward_backward(predictor, emission, initial)

    # the recursions written out with ``predict`` only, as before
    indices = np.zeros(N_STEPS - 1, dtype=int)
    predictions, states = forward(emission, [predictor], indices, initial)
    _, former = backward(states, predictions, [WithoutBackward(predictor)], indices)
    np.testing.assert_array_equal(result, former)

    n = initial.size
    A = _dense(lambda v: predictor.predict(v.reshape(12, 15)).ravel(), n)
    np.testing.assert_allclose(A, A.T, atol=1e-15)


def test_a_predictor_without_predict_backward_is_symmetric_by_default():
    class Smooth:
        def predict(self, X, *, mask=None):
            return np.convolve(X, [0.25, 0.5, 0.25], mode="same")

    rng = np.random.default_rng(2)
    emission = rng.random((N_STEPS, 20)) + 0.05
    initial = np.zeros(20)
    initial[8] = 1.0
    A = _dense(Smooth().predict, 20)
    np.testing.assert_allclose(A, A.T, atol=0)

    result = _forward_backward(Smooth(), emission, initial)
    expected = _brute_force(emission, initial, A, A.T)
    np.testing.assert_allclose(result, expected, atol=1e-12)


def test_healpixconv_backward_keeps_leading_dimensions_and_dask(coast):
    da = pytest.importorskip("dask.array")
    cells, land = coast
    predictor = _hmm_predictor("HealpixConv", cells, land)
    X = np.random.default_rng(3).random((2, 3, cells.size))
    A_T = _dense(predictor.predict, cells.size).T
    result = predictor.predict_backward(X)
    assert result.shape == X.shape
    np.testing.assert_allclose(result, X @ A_T.T, atol=1e-12)
    np.testing.assert_allclose(
        predictor.predict_backward(da.from_array(X[0, 0])), result[0, 0], atol=1e-12
    )


@pytest.mark.parametrize(
    "name", ["FFTConv", "LargeHealpixConv-float32", "HealpixAnalyseLargeConv"]
)
def test_torch_predict_backward_works_in_inference_mode(coast, name):
    cells, land = coast
    predictor = _hmm_predictor(name, cells, land)
    X = np.random.default_rng(4).random(cells.size)
    expected = predictor.predict_backward(X)
    with torch.inference_mode():
        actual = predictor.predict_backward(X)
    np.testing.assert_array_equal(actual, expected)


# --- small matrix predictors: on-disk estimator and several sigmas -------------

T1 = np.array([[0.7, 0.2, 0, 0], [0.3, 0.5, 0.3, 0], [0, 0.3, 0.7, 0], [0, 0, 0, 1]])
T2 = np.array(
    [[0.4, 0.1, 0.2, 0], [0.4, 0.6, 0.1, 0], [0.2, 0.3, 0.7, 0], [0, 0, 0, 1]]
)
MATRICES = {1.0: T1, 2.0: T2}


class MatrixPredictor:
    def __init__(self, sigma):
        self.matrix = MATRICES[float(sigma)]

    def predict(self, values, *, mask=None):
        result = self.matrix @ values
        return result if mask is None else np.where(mask, result, 0)

    def predict_backward(self, values, *, mask=None):
        result = self.matrix.T @ values
        return result if mask is None else np.where(mask, result, 0)


@pytest.fixture
def small_emission():
    ds = xr.Dataset(
        {
            "pdf": (
                ("time", "cells"),
                [
                    [1.0, 0.0, 0.0, np.nan],
                    [0.2, 0.6, 0.2, np.nan],
                    [0.1, 0.2, 0.7, np.nan],
                    [0.5, 0.1, 0.4, np.nan],
                ],
            ),
            "initial": ("cells", [1.0, 0.0, 0.0, 0.0]),
            "mask": ("cells", [True, True, True, False]),
        },
        coords={
            "time": pd.date_range("2025-01-01", periods=4, freq="h"),
            "cell_ids": ("cells", np.arange(4, dtype="uint64")),
            "latitude": ("cells", [0.0, 1.0, 2.0, 3.0]),
        },
    )
    ds.cell_ids.attrs.update(
        grid_name="healpix", level=0, indexing_scheme="nested", ellipsoid="sphere"
    )
    return ds


def _enumerated_marginals(ds, matrix):
    """Exact marginals summing every path (cells 0 to 2), no recursion."""
    n_time = ds.sizes["time"]
    pdf = ds.pdf.fillna(0).values
    joint = np.zeros((n_time, 4))
    total = 0.0
    for path in product(range(3), repeat=n_time):
        weight = float(ds.initial[path[0]])
        for t in range(1, n_time):
            weight *= matrix[path[t], path[t - 1]] * pdf[t, path[t]]
        total += weight
        for t, cell in enumerate(path):
            joint[t, cell] += weight
    return joint / total


@pytest.mark.parametrize("estimator_kind", ["eager", "cached"])
def test_asymmetric_matrix_predictor_through_the_estimators(
    tmp_path, small_emission, estimator_kind
):
    options = dict(spatial_dims=["cells"], temporal_dims=["time"])
    if estimator_kind == "eager":
        estimator = EagerEstimator(MatrixPredictor, sigma=[1.0])
        small_emission = small_emission.assign(
            predictor_index=("time", np.zeros(4, dtype="int32"))
        )
    else:
        estimator = CachedEstimator(
            MatrixPredictor, sigma=1.0, cache=tmp_path / "cache"
        )
    result = estimator.predict_proba(small_emission, **options).compute()
    states = result.states if estimator_kind == "cached" else result
    # the eager estimator leaves NaN where the probability is exactly zero
    states = np.nan_to_num(states.values)
    expected = _enumerated_marginals(small_emission, T1)
    np.testing.assert_allclose(states[:, :3], expected[:, :3], atol=1e-12)


def test_multi_sigma_uses_the_transposes_in_reversed_order():
    rng = np.random.default_rng(5)
    indices = np.array([0, 1, 1, 0, 1])
    emission = rng.random((6, 4)) + 0.05
    initial = np.array([0.0, 1.0, 0.0, 0.0])
    predictors = [MatrixPredictor(1.0), MatrixPredictor(2.0)]

    actual = forward_backward(emission, predictors, indices, initial)

    matrices = [predictors[i].matrix for i in indices]
    expected = _brute_force_steps(emission, initial, matrices, [m.T for m in matrices])
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
    # applying the forward matrices backwards gives another answer
    wrong = forward_backward(
        emission,
        [WithoutBackward(p) for p in predictors],
        indices,
        initial,
    )
    assert np.abs(wrong - expected).max() > 1e-3
