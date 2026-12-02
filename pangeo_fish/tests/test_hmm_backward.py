"""The backward pass of the smoother applies the transpose of the movement operator."""

import numpy as np
import pytest
import torch
import xarray as xr

pytest.importorskip("healpix_analyse")

from healpix_geo import nested  # noqa: E402
from xdggs.healpix import HealpixInfo  # noqa: E402

from pangeo_fish.hmm import prediction  # noqa: E402
from pangeo_fish.hmm.filter import backward, forward, forward_backward  # noqa: E402

LEVEL = 10
CELL_RAD = np.sqrt(np.pi / 3) / 2**LEVEL
N_STEPS = 6


@pytest.fixture(scope="module")
def coast():
    """A coastal patch of 361 cells: a diagonal coast and an island (land is True)."""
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
    return HealpixInfo(level=LEVEL, indexing_scheme="nested")


def _hmm_predictor(name, cells, land):
    sigma = 3 * CELL_RAD
    if name == "HealpixConv":
        return prediction.Gaussian1DHealpix(
            cell_ids=cells,
            grid_info=_grid_info(),
            sigma=1.5 * CELL_RAD,
            truncate=4.0,
            weights_threshold=1e-8,
        )
    if name == "LargeHealpixConv":
        return prediction.UpDownGaussian1DHealpix(
            cell_ids=cells,
            grid_info=_grid_info(),
            sigma=sigma,
            ellipsoid="WGS84",
            dtype=torch.float64,
        )
    if name == "FFTConv":
        return prediction.FFTGaussian1DHealpix(
            cell_ids=xr.DataArray(cells, dims="cells", attrs={"ellipsoid": "WGS84"}),
            grid_info=_grid_info(),
            sigma=1.5 * CELL_RAD,
            ellipsoid="WGS84",
            max_sigma=10 * sigma,
        )
    if name in ("HealpixAnalyseConv", "HealpixAnalyseConv-source"):
        return prediction.GaussianHealpixAnalyse(
            cell_ids=cells,
            grid_info=_grid_info(),
            sigma=1.5 * CELL_RAD,
            normalization="source" if name.endswith("source") else "full_disc",
        )
    if name == "HealpixAnalyseConv-barrier":
        return prediction.GaussianHealpixAnalyse(
            cell_ids=cells,
            grid_info=_grid_info(),
            sigma=1.5 * CELL_RAD,
            land_barrier=True,
            blocked_cells=cells[land],
        )
    if name == "HealpixAnalyseLargeConv":
        return prediction.LargeGaussianHealpixAnalyse(
            cell_ids=cells, grid_info=_grid_info(), sigma=sigma, dtype=torch.float64
        )
    raise ValueError(name)


PREDICTORS = [
    "HealpixConv",
    "LargeHealpixConv",
    "FFTConv",
    "HealpixAnalyseConv",
    "HealpixAnalyseConv-source",
    "HealpixAnalyseConv-barrier",
    "HealpixAnalyseLargeConv",
]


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
    n_steps = emission.shape[0]
    alpha = [initial]
    for t in range(1, n_steps):
        a = emission[t] * (A @ alpha[-1])
        alpha.append(a / a.sum())
    beta = np.ones_like(initial)
    smoothed = [alpha[-1]]
    for t in range(n_steps - 2, -1, -1):
        beta = A_T @ (emission[t + 1] * beta)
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


@pytest.mark.parametrize("name", PREDICTORS)
def test_predict_backward_is_the_transpose_of_predict(coast, name):
    cells, land = coast
    predictor = _hmm_predictor(name, cells, land)
    forward_matrix = _dense(predictor.predict, cells.size)
    backward_matrix = _dense(predictor.predict_backward, cells.size)
    np.testing.assert_allclose(backward_matrix, forward_matrix.T, atol=1e-10)


@pytest.mark.parametrize("name", PREDICTORS)
def test_smoothed_states_match_dense_forward_backward(coast, name):
    cells, land = coast
    predictor = _hmm_predictor(name, cells, land)
    emission, initial = _inputs(land)

    A = _dense(predictor.predict, cells.size)
    expected = _brute_force(emission, initial, A, A.T)
    actual = _forward_backward(predictor, emission, initial)

    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-10)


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
