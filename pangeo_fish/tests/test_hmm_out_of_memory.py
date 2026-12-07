"""The HMM out of memory (#89): the emission is read one chunk along time at a time.

The filters read a dask-backed emission chunk by chunk (``time_blocks``), the
forward-backward pass goes through a Zarr group (``forward_backward_chunked``), and
``optimize_pdf`` / ``compute_states`` take ``in_memory=False``. The results must be
the ones of the in-memory path.
"""

import os
import warnings

import dask
import dask.array as da
import numpy as np
import pandas as pd
import pytest
import xarray as xr
import xdggs  # noqa: F401
import zarr
from healpix_geo import nested
from pint_xarray import unit_registry as ureg

from pangeo_fish import runstore
from pangeo_fish.helpers import (
    compute_states,
    optimize_pdf,
    stamp_parameter_indices_from_mask,
)
from pangeo_fish.hmm.estimator import ChunkedEstimator, EagerEstimator
from pangeo_fish.hmm.filter import (
    forward_backward,
    forward_backward_chunked,
    score,
    score_final_pos,
    time_blocks,
    time_chunk_bytes,
)

pytestmark = pytest.mark.filterwarnings("ignore:sigma .* is below half a pixel")


# --- the filters, with a small non-symmetric movement operator ---------------------

N_CELLS = 30
N_STEPS = 11


class MatrixPredictor:
    """A movement model given by a column-stochastic matrix (not symmetric), so that
    a backward pass that used ``predict`` instead of the transpose would differ."""

    def __init__(self, matrix):
        self.matrix = matrix

    def predict(self, x, mask=None):
        return self.matrix @ x

    def predict_backward(self, x, mask=None):
        return self.matrix.T @ x


def _matrix(rng, spread):
    distance = np.abs(np.arange(N_CELLS)[:, None] - np.arange(N_CELLS)[None, :])
    matrix = np.exp(-(distance**2) / (2 * spread**2)) * rng.uniform(
        0.5, 1.5, (N_CELLS, N_CELLS)
    )
    return matrix / matrix.sum(axis=0, keepdims=True)


@pytest.fixture(scope="module")
def hmm():
    rng = np.random.default_rng(89)
    emission = rng.uniform(0.01, 1.0, (N_STEPS, N_CELLS))
    initial = np.zeros(N_CELLS)
    initial[N_CELLS // 2] = 1.0
    predictors = [
        MatrixPredictor(_matrix(rng, 2.0)),
        MatrixPredictor(_matrix(rng, 5.0)),
    ]
    indices = np.array([0, 0, 1, 1, 1, 0, 0, 1, 0, 0, 0], dtype=np.int32)
    return {
        "emission": emission,
        "initial_probability": initial,
        "predictors": predictors,
        "predictor_indices": indices,
    }


TIME_CHUNKS = [1, 3, 4, N_STEPS, (5, 2, 4)]


def _lazy(emission, chunks):
    return da.from_array(emission, chunks=(chunks, -1))


@pytest.mark.parametrize("chunks", TIME_CHUNKS)
def test_time_blocks_read_each_chunk_once(hmm, chunks):
    lazy = _lazy(hmm["emission"], chunks)
    starts, blocks = zip(*time_blocks(lazy))

    assert [b.shape[0] for b in blocks] == list(lazy.chunks[0])
    assert list(starts) == list(np.cumsum((0,) + lazy.chunks[0][:-1]))
    assert all(isinstance(b, np.ndarray) for b in blocks)
    np.testing.assert_array_equal(np.concatenate(blocks), hmm["emission"])
    assert time_chunk_bytes(lazy) == max(lazy.chunks[0]) * N_CELLS * 8


def test_time_blocks_of_a_numpy_array_is_one_block(hmm):
    [(start, block)] = list(time_blocks(hmm["emission"]))
    assert start == 0
    assert block is hmm["emission"] or np.shares_memory(block, hmm["emission"])


@pytest.mark.parametrize("chunks", TIME_CHUNKS)
def test_score_is_the_same_chunk_by_chunk(hmm, chunks):
    expected = score(**hmm)
    lazy = score(**(hmm | {"emission": _lazy(hmm["emission"], chunks)}))
    np.testing.assert_allclose(lazy, expected, rtol=1e-13)


@pytest.mark.parametrize("chunks", TIME_CHUNKS)
def test_score_final_pos_is_the_same_chunk_by_chunk(hmm, chunks):
    kwargs = hmm | {"mask": None}
    expected = score_final_pos(**kwargs)
    lazy = score_final_pos(**(kwargs | {"emission": _lazy(hmm["emission"], chunks)}))
    np.testing.assert_allclose(lazy, expected, rtol=1e-13)


def test_score_reads_the_emission_once(hmm):
    """One read of each chunk per evaluation: no chunk is computed twice."""
    lazy = _lazy(hmm["emission"], 3)
    reads = []

    class Count(dask.callbacks.Callback):
        def _start(self, dsk):
            reads.append(1)

    with Count():
        score(**(hmm | {"emission": lazy}))
    assert len(reads) == len(lazy.chunks[0])


def test_empty_product_still_returns_the_penalty(hmm):
    emission = hmm["emission"].copy()
    emission[5] = 0
    with pytest.warns(RuntimeWarning, match="Empty product"):
        value = score(**(hmm | {"emission": _lazy(emission, 3)}))
    assert value == 1e6


@pytest.mark.parametrize("chunks", TIME_CHUNKS)
def test_forward_backward_chunked_equals_forward_backward(hmm, chunks, tmp_path):
    expected = forward_backward(**hmm)
    group = zarr.open_group(tmp_path / "scratch.zarr", mode="w")

    smoothed = forward_backward_chunked(
        **(hmm | {"emission": _lazy(hmm["emission"], chunks)}), scratch=group
    )

    assert isinstance(smoothed, da.Array)
    np.testing.assert_allclose(smoothed.compute(), expected, rtol=1e-12, atol=1e-300)
    assert sorted(group.array_keys()) == ["filtered", "predictions", "smoothed"]
    assert group["smoothed"].chunks[0] == _lazy(hmm["emission"], chunks).chunks[0][0]


def test_forward_backward_chunked_of_a_numpy_emission(hmm, tmp_path):
    group = zarr.open_group(tmp_path / "scratch.zarr", mode="w")
    smoothed = forward_backward_chunked(**hmm, scratch=group)
    np.testing.assert_allclose(smoothed.compute(), forward_backward(**hmm), rtol=1e-12)


def _xr_dataset(hmm, chunks=None):
    ds = xr.Dataset(
        {
            "pdf": (("time", "cells"), hmm["emission"]),
            "initial": ("cells", hmm["initial_probability"]),
            "mask": ("cells", np.ones(N_CELLS, dtype=bool)),
            "predictor_index": ("time", hmm["predictor_indices"]),
        }
    )
    return ds if chunks is None else ds.chunk({"time": chunks})


def _matrix_factory(hmm):
    predictors = hmm["predictors"]

    def factory(sigma):
        return predictors[int(sigma) - 1]

    return factory


@pytest.mark.parametrize("scratch", [None, "path"])
def test_chunked_estimator_predict_proba_equals_eager(hmm, scratch, tmp_path):
    eager = EagerEstimator(
        predictor_factory=_matrix_factory(hmm), sigma=[1.0, 2.0], spatial_dims=["cells"]
    )
    chunked = ChunkedEstimator(
        predictor_factory=_matrix_factory(hmm),
        sigma=[1.0, 2.0],
        spatial_dims=["cells"],
        scratch=None if scratch is None else str(tmp_path / "s.zarr"),
    )

    expected = eager.predict_proba(_xr_dataset(hmm))
    states = chunked.predict_proba(_xr_dataset(hmm, chunks=4))

    assert states.chunks is not None
    xr.testing.assert_allclose(states.compute(), expected)
    np.testing.assert_allclose(
        chunked.score(_xr_dataset(hmm, chunks=4)), eager.score(_xr_dataset(hmm))
    )
    if scratch is not None:
        [group] = [
            g for _, g in zarr.open_group(tmp_path / "s.zarr", mode="r").groups()
        ]
        assert "smoothed" in group


# --- the helpers ----------------------------------------------------------------

LEVEL = 8
N_HELPER_STEPS = 12


@pytest.fixture(scope="module")
def emission():
    """Two regimes on 469 cells: a peak that stays put, then one that moves."""
    centre = nested.lonlat_to_healpix(
        np.array([-5.0]), np.array([48.0]), LEVEL, ellipsoid="WGS84"
    )
    ring = np.asarray(
        nested.kth_neighbourhood(np.asarray(centre, dtype=np.uint64), LEVEL, 12)
    )[0]
    cells = np.unique(ring[ring >= 0].astype(np.uint64))
    lon, lat = nested.healpix_to_lonlat(cells, LEVEL, ellipsoid="WGS84")
    lon0, lat0 = np.mean(lon), np.mean(lat)
    half = N_HELPER_STEPS // 2
    pdf = []
    for step in range(N_HELPER_STEPS):
        shift = 0.0 if step < half else 0.3 * (step - half + 1)
        d2 = (lon - (lon0 - 0.8 + shift)) ** 2 + (lat - lat0) ** 2
        p = np.exp(-d2 / (2 * 0.2**2))
        pdf.append(p / p.sum())
    pdf = np.asarray(pdf)
    ds = xr.Dataset(
        coords={
            "cell_ids": ("cells", cells.astype("int64")),
            "time": ("time", pd.date_range("2022-06-13", periods=N_HELPER_STEPS)),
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
    return ds.assign_coords(
        latitude=("cells", lat, {"standard_name": "latitude"}),
        longitude=("cells", lon, {"standard_name": "longitude"}),
    )


def _optimize(ds, **kwargs):
    return optimize_pdf(
        ds=ds,
        adjustment_factor=5,
        truncate=4.0,
        maximum_speed=ureg.Quantity(60, "km / day"),
        tolerance=1e-3,
        conv_method="FFTConv",
        **kwargs,
    )


MASK = (np.arange(N_HELPER_STEPS) >= N_HELPER_STEPS // 2).astype(int)


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"multi": True, "single_behav": True, "multivariate": False},
        {"multi": True, "single_behav": False},
    ],
    ids=["one-sigma", "independent", "per-segment"],
)
def test_optimize_pdf_out_of_memory_finds_the_same_sigma(emission, kwargs):
    kwargs = dict(kwargs)
    ds = emission
    if kwargs.pop("multi", False):
        ds = stamp_parameter_indices_from_mask(pdf=emission, mask=MASK)

    expected, _ = _optimize(ds, **kwargs)
    params, out = _optimize(ds.chunk({"time": 5}), in_memory=False, **kwargs)

    np.testing.assert_allclose(params["sigma"], expected["sigma"], rtol=1e-9)
    assert out["pdf"].chunks is not None  # still lazy
    assert out["mask"].chunks is None  # the small variables are loaded


def test_optimize_pdf_out_of_memory_final_position(emission):
    expected, _ = _optimize(emission, final=True)
    params, _ = _optimize(emission.chunk({"time": 3}), final=True, in_memory=False)
    np.testing.assert_allclose(params["sigma"], expected["sigma"], rtol=1e-9)


def test_out_of_memory_refuses_a_chunk_above_the_limit(emission):
    per_step = emission.sizes["cells"] * 8
    lazy = emission.chunk({"time": -1})
    with pytest.raises(ValueError, match=r"at most 2 steps.*'time': 2"):
        _optimize(lazy, in_memory=False, chunk_memory_limit=2 * per_step + 1)


def test_out_of_memory_on_an_emission_in_memory_runs_as_before(emission):
    expected, _ = _optimize(emission)
    params, _ = _optimize(emission, in_memory=False, chunk_memory_limit=1)
    np.testing.assert_allclose(params["sigma"], expected["sigma"], rtol=1e-12)


@pytest.fixture
def run(emission, tmp_path):
    """A run with the combined emission stored and one fitted sigma."""
    target = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    runstore.prepare_run(target)
    _optimize(emission, save_parameters=True, target_root=target)
    runstore.write_step(emission, target, "combined", time_chunk=3)
    return target


def _states(target_root, **kwargs):
    with warnings.catch_warnings():
        # one sigma: a predictor_index of zeros is added, with a warning
        warnings.simplefilter("ignore", RuntimeWarning)
        return compute_states(target_root=target_root, **kwargs)


def test_compute_states_out_of_memory_from_the_run(run, tmp_path, monkeypatch):
    expected = _states(run, chunks={"time": 1, "cells": -1}, save=False)
    from pangeo_fish.hmm.estimator import chunked as chunked_module

    calls = []
    original = chunked_module.forward_backward_chunked

    def spy(**kwargs):
        calls.append(kwargs["emission"])
        calls.append(kwargs["scratch"].store)
        return original(**kwargs)

    monkeypatch.setattr(chunked_module, "forward_backward_chunked", spy)
    tmp = tmp_path / "tmp"
    tmp.mkdir()
    before = set(os.listdir(tmp))

    import tempfile

    old = tempfile.tempdir
    tempfile.tempdir = str(tmp)
    try:
        states = _states(run, chunks={"time": 3, "cells": -1}, in_memory=False)
    finally:
        tempfile.tempdir = old

    xr.testing.assert_allclose(
        states["states"].compute().drop_vars(states["states"].coords),
        expected["states"].compute().drop_vars(expected["states"].coords),
    )
    # saved in the run, and read back from there; the scratch directory is removed
    stored = runstore.open_step(run, "states")
    np.testing.assert_allclose(stored["states"].values, expected["states"].values)
    assert set(os.listdir(tmp)) == before
    # the chunked pass ran on the lazy emission of the run, in the temporary directory
    emission, store = calls
    assert isinstance(emission, da.Array) and emission.chunks[0] == (3, 3, 3, 3)
    assert str(tmp) in str(store)


def test_compute_states_out_of_memory_with_a_scratch_and_without_saving(run, tmp_path):
    expected = _states(run, chunks={"time": 1, "cells": -1}, save=False)
    scratch = tmp_path / "scratch.zarr"

    states = _states(
        run,
        chunks={"time": 3, "cells": -1},
        in_memory=False,
        scratch=str(scratch),
        save=False,
    )

    np.testing.assert_allclose(
        states["states"].values, expected["states"].values, rtol=1e-12
    )
    assert runstore.open_step(run, "states") is None
    [group] = [g for _, g in zarr.open_group(scratch, mode="r").groups()]
    assert "smoothed" in group


def test_compute_states_out_of_memory_two_sigmas(emission, tmp_path):
    ds = stamp_parameter_indices_from_mask(pdf=emission, mask=MASK)
    target = runstore.run_path(tmp_path / "p.zarr", "T", "two")
    runstore.prepare_run(target)
    _optimize(
        ds,
        save_parameters=True,
        target_root=target,
        single_behav=True,
        multivariate=False,
    )
    expected = compute_states(
        ds=ds, target_root=target, chunks={"time": 1, "cells": -1}, save=False
    )
    states = compute_states(
        ds=ds.chunk({"time": 4}),
        target_root=target,
        chunks={"time": 4, "cells": -1},
        in_memory=False,
        save=False,
    )
    np.testing.assert_allclose(
        states["states"].values, expected["states"].values, rtol=1e-12
    )
    np.testing.assert_array_equal(states["sigma"].values, expected["sigma"].values)


@pytest.mark.filterwarnings('ignore:A "predictor_index" entry:RuntimeWarning')
@pytest.mark.filterwarnings("ignore:The fitted sigma is at the upper bound")
def test_mixed_grid_out_of_memory_equals_in_memory(tmp_path):
    """A mixed-level grid (a zuniq coordinate): the same sigma and states."""
    pytest.importorskip("healpix_analyse")
    from pangeo_fish.tests.test_mixed_helpers import fit, make_emission

    emission, _ = make_emission(steps=6)
    root = str(tmp_path / "run.zarr")
    runstore.write_step(emission, root, "combined", time_chunk=2)
    lazy = runstore.open_step(root, "combined", chunks={})
    assert lazy["pdf"].chunks is not None

    expected, _ = fit(emission, land_handling="none")
    params, _ = fit(
        lazy,
        land_handling="none",
        in_memory=False,
        save_parameters=True,
        target_root=root,
    )
    np.testing.assert_allclose(params["sigma"], expected["sigma"], rtol=1e-9)

    in_memory = compute_states(target_root=root, chunks={"time": 1}, save=False)
    states = compute_states(target_root=root, chunks={"time": 2}, in_memory=False)
    np.testing.assert_allclose(
        states["states"].values, in_memory["states"].values, rtol=1e-10
    )
    np.testing.assert_allclose(
        states["states_density"].values,
        in_memory["states_density"].values,
        rtol=1e-10,
    )


def test_forward_backward_chunked_of_a_float32_emission(hmm, tmp_path):
    """The scratch arrays are float64 whatever the emission (the eps of the
    backward ratio is a float64 denormal)."""
    emission = hmm["emission"].astype(np.float32)
    group = zarr.open_group(tmp_path / "scratch.zarr", mode="w")
    smoothed = forward_backward_chunked(
        **(hmm | {"emission": _lazy(emission, 3)}), scratch=group
    )
    assert group["smoothed"].dtype == np.float64
    np.testing.assert_allclose(
        smoothed.compute(),
        forward_backward(**(hmm | {"emission": emission})),
        rtol=1e-6,
    )


# --- the command line estimator runs on the same code ------------------------------


def test_cached_estimator_writes_the_emission_once(hmm, tmp_path, monkeypatch):
    """``CachedEstimator`` (the command line) uses the same chunk-wise filters: the
    emission is written once for the whole sigma search, not once per sigma, and
    written again only when the data changes."""
    from pangeo_fish.hmm.estimator import CachedEstimator

    one = {"predictors": hmm["predictors"][:1]}
    one["predictor_indices"] = np.zeros(N_STEPS, dtype=np.int32)
    ds = _xr_dataset(hmm | one, chunks=4).drop_vars("predictor_index")
    writes = []
    original = xr.Dataset.to_zarr

    def counting(self, *args, **kwargs):
        writes.append(kwargs.get("group"))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(xr.Dataset, "to_zarr", counting)
    estimator = CachedEstimator(
        lambda sigma: hmm["predictors"][0], sigma=1.0, cache=tmp_path / "c.zarr"
    )
    dims = {"spatial_dims": ["cells"], "temporal_dims": ["time"]}
    scores = [estimator.set_params(sigma=s).score(ds, **dims) for s in (1.0, 2.0, 3.0)]
    states = estimator.predict_proba(ds, **dims).compute()

    assert writes == ["emission"]
    # -log P(emission[1:]): the eager score without the normalization of step 0
    expected = score(**(hmm | one)) + np.log(
        np.sum(hmm["initial_probability"] * hmm["emission"][0])
    )
    np.testing.assert_allclose(scores, expected, rtol=1e-12)
    np.testing.assert_allclose(
        states["states"].values,
        forward_backward(**(hmm | one)),
        rtol=1e-12,
    )

    changed = ds.copy(deep=True)
    changed["pdf"][2, 0] = 0.5
    estimator.score(changed, **dims)
    assert writes == ["emission", "emission"]


# --- review findings of round 1 --------------------------------------------------


def _chunked(hmm, scratch):
    return ChunkedEstimator(
        predictor_factory=_matrix_factory(hmm),
        sigma=[1.0, 2.0],
        spatial_dims=["cells"],
        scratch=scratch,
    )


def test_scratch_directory_of_the_user_is_not_cleared(hmm, tmp_path):
    scratch = tmp_path / "mine"
    scratch.mkdir()
    (scratch / "keep.txt").write_text("data of the user")

    _chunked(hmm, str(scratch)).predict_proba(_xr_dataset(hmm, chunks=4)).compute()

    assert (scratch / "keep.txt").read_text() == "data of the user"


def test_scratch_store_of_the_user_is_not_truncated(hmm, tmp_path):
    path = tmp_path / "mine.zarr"
    group = zarr.open_group(path, mode="w")
    group.create_array("results", shape=(3,), dtype="f8", fill_value=0.0)[:] = [1, 2, 3]

    _chunked(hmm, str(path)).predict_proba(_xr_dataset(hmm, chunks=4)).compute()

    np.testing.assert_array_equal(
        zarr.open_group(path, mode="r")["results"][:], [1, 2, 3]
    )


def test_two_calls_with_one_scratch_do_not_overwrite_each_other(hmm, tmp_path):
    estimator = _chunked(hmm, str(tmp_path / "s.zarr"))
    expected = EagerEstimator(
        predictor_factory=_matrix_factory(hmm), sigma=[1.0, 2.0], spatial_dims=["cells"]
    ).predict_proba(_xr_dataset(hmm))
    first = estimator.predict_proba(_xr_dataset(hmm, chunks=4))
    other = _xr_dataset(hmm, chunks=4)
    other["pdf"] = other["pdf"][::-1].assign_coords(time=other["time"])
    estimator.predict_proba(other)

    xr.testing.assert_allclose(first.compute(), expected)


def test_compute_states_out_of_memory_two_sigmas_saved(emission, tmp_path):
    """The returned dataset keeps ``sigma`` and the requested chunks after the save."""
    ds = stamp_parameter_indices_from_mask(pdf=emission, mask=MASK)
    target = runstore.run_path(tmp_path / "p.zarr", "T", "two")
    runstore.prepare_run(target)
    _optimize(
        ds,
        save_parameters=True,
        target_root=target,
        single_behav=True,
        multivariate=False,
    )
    expected = compute_states(
        ds=ds, target_root=target, chunks={"time": 1, "cells": -1}, save=False
    )
    states = compute_states(
        ds=ds.chunk({"time": 4}),
        target_root=target,
        chunks={"time": 4, "cells": -1},
        in_memory=False,
    )

    np.testing.assert_array_equal(states["sigma"].values, expected["sigma"].values)
    assert states["sigma"].attrs["units"] == "km"
    assert states["states"].chunks[0] == (4, 4, 4)
    np.testing.assert_allclose(
        states["states"].values, expected["states"].values, rtol=1e-12
    )
    assert states.attrs["sigma"] == expected.attrs["sigma"]


def test_cached_estimator_does_not_reuse_a_stale_cache(hmm, tmp_path):
    """The graph of a lazily opened store does not change when its data does."""
    from pangeo_fish.hmm.estimator import CachedEstimator

    ds = _xr_dataset(hmm).drop_vars("predictor_index").chunk({"time": 4})
    source = tmp_path / "source.zarr"
    ds.to_zarr(source, zarr_format=2)
    lazy = xr.open_zarr(source)
    estimator = CachedEstimator(
        lambda sigma: hmm["predictors"][0], sigma=1.0, cache=tmp_path / "c.zarr"
    )
    dims = {"spatial_dims": ["cells"], "temporal_dims": ["time"]}
    before = estimator.score(lazy, **dims)

    pdf = zarr.open_group(source, mode="r+", zarr_format=2)["pdf"]
    pdf[1] = pdf[1] * 0.5  # a likelihood of the second transition, in place
    after = estimator.score(lazy, **dims)

    np.testing.assert_allclose(after - before, np.log(2), rtol=1e-10)


def test_optimize_pdf_leaves_unrelated_lazy_maps_alone(emission):
    def fail():
        raise AssertionError("an unrelated map was read")

    shape = (emission.sizes["time"], emission.sizes["cells"])
    extra = da.from_delayed(dask.delayed(fail)(), shape=shape, dtype="f8")
    ds = emission.chunk({"time": 4}).assign(
        unrelated=(("time", "cells"), extra.rechunk((4, -1)))
    )

    expected, _ = _optimize(emission)
    params, out = _optimize(ds, in_memory=False)

    np.testing.assert_allclose(params["sigma"], expected["sigma"], rtol=1e-9)
    assert out["unrelated"].chunks is not None
    assert out["pdf"].chunks is not None and out["mask"].chunks is None


def test_chunk_size_is_checked_before_anything_is_read(emission):
    def fail():
        raise AssertionError("a variable was read before the check")

    shape = (emission.sizes["time"], emission.sizes["cells"])
    extra = da.from_delayed(dask.delayed(fail)(), shape=shape, dtype="f8")
    ds = emission.chunk({"time": -1}).assign(unrelated=(("time", "cells"), extra))
    with pytest.raises(ValueError, match="chunk_memory_limit"):
        _optimize(ds, in_memory=False, chunk_memory_limit=1000)


def test_cached_estimator_predict_proba_keeps_the_backward_predictions(hmm, tmp_path):
    from pangeo_fish.hmm.estimator import CachedEstimator
    from pangeo_fish.hmm.filter import backward, forward

    one = hmm | {
        "predictors": hmm["predictors"][:1],
        "predictor_indices": np.zeros(N_STEPS, dtype=np.int32),
    }
    ds = _xr_dataset(one, chunks=4).drop_vars("predictor_index")
    estimator = CachedEstimator(
        lambda sigma: hmm["predictors"][0], sigma=1.0, cache=tmp_path / "c.zarr"
    )
    result = estimator.predict_proba(
        ds, spatial_dims=["cells"], temporal_dims=["time"]
    ).compute()

    predictions, states = forward(**{k: v for k, v in one.items()})
    expected, smoothed = backward(
        states, predictions, one["predictors"], one["predictor_indices"]
    )
    np.testing.assert_allclose(result["states"].values, smoothed, rtol=1e-12)
    np.testing.assert_allclose(result["predictions"].values, expected, rtol=1e-12)


def test_forward_backward_chunked_backward_predictions_are_optional(hmm, tmp_path):
    from pangeo_fish.hmm.filter import backward, forward

    group = zarr.open_group(tmp_path / "a.zarr", mode="w")
    forward_backward_chunked(**hmm, scratch=group)
    assert "backward_predictions" not in group

    group = zarr.open_group(tmp_path / "b.zarr", mode="w")
    smoothed, predictions = forward_backward_chunked(
        **(hmm | {"emission": _lazy(hmm["emission"], 4)}),
        scratch=group,
        backward_predictions=True,
    )
    fwd_predictions, states = forward(**hmm)
    expected, _ = backward(
        states, fwd_predictions, hmm["predictors"], hmm["predictor_indices"]
    )
    np.testing.assert_allclose(predictions.compute(), expected, rtol=1e-12)
    np.testing.assert_allclose(smoothed.compute(), forward_backward(**hmm), rtol=1e-12)


class _Identity:
    def predict(self, x, mask=None):
        return x

    predict_backward = predict


def _impossible():
    return {
        "emission": np.array([[1.0, 1.0], [0.0, 1.0]]),
        "initial_probability": np.array([1.0, 0.0]),
        "predictors": [_Identity()],
        "predictor_indices": np.zeros(2, dtype=np.int32),
    }


def test_cached_estimator_scores_an_impossible_sequence_as_infinity(tmp_path):
    from pangeo_fish.hmm.estimator import CachedEstimator

    impossible = _impossible()
    ds = xr.Dataset(
        {
            "pdf": (("time", "cells"), impossible["emission"]),
            "initial": ("cells", impossible["initial_probability"]),
            "mask": ("cells", np.ones(2, dtype=bool)),
        }
    ).chunk({"time": 1})
    estimator = CachedEstimator(
        lambda sigma: _Identity(), sigma=1.0, cache=tmp_path / "c.zarr"
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        value = estimator.score(ds, spatial_dims=["cells"], temporal_dims=["time"])
    assert value == np.inf


def test_the_eager_penalty_is_unchanged():
    with pytest.warns(RuntimeWarning, match="Empty product"):
        assert score(**_impossible()) == 1e6
