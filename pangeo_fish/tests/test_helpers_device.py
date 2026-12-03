"""The ``device`` argument of the helpers that build a predictor."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import xarray as xr
from healpix_geo import nested
from pint_xarray import unit_registry as ureg

from pangeo_fish import helpers, runstore

LEVEL = 8
# sigma is a distance in km; about six cells at this level
SIGMA_KM = 6 * np.sqrt(4 * np.pi / (12 * 4**LEVEL)) * 6371.0
MAX_SIGMA_KM = 600.0

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs a CUDA device"
)
# "cpu" runs everywhere, "cuda" only where PyTorch sees a GPU
DEVICES = ["cpu", pytest.param("cuda", marks=requires_cuda)]
TORCH_CONV_METHODS = ["FFTConv", "LargeHealpixConv", "HealpixAnalyseLargeConv"]


@pytest.fixture(scope="module")
def emission():
    centre = nested.lonlat_to_healpix(
        np.array([10.0]), np.array([45.0]), LEVEL, ellipsoid="WGS84"
    )
    ring = np.asarray(
        nested.kth_neighbourhood(np.asarray(centre, dtype=np.uint64), LEVEL, 20)
    )[0]
    cells = np.unique(ring[ring >= 0]).astype("int64")
    lon, lat = nested.healpix_to_lonlat(
        cells.astype(np.uint64), LEVEL, ellipsoid="WGS84"
    )
    n_steps = 4

    rng = np.random.default_rng(seed=0)
    pdf = rng.random((n_steps, cells.size))
    pdf /= pdf.sum(axis=1, keepdims=True)
    initial = np.zeros(cells.size)
    initial[cells.size // 2] = 1.0
    final = np.zeros(cells.size)
    final[cells.size // 2 + 1] = 1.0

    ds = xr.Dataset(
        coords={
            "cell_ids": ("cells", cells),
            "time": ("time", pd.date_range("2022-06-13", periods=n_steps)),
            "latitude": ("cells", lat, {"standard_name": "latitude"}),
            "longitude": ("cells", lon, {"standard_name": "longitude"}),
        },
        data_vars={
            "pdf": (("time", "cells"), pdf),
            "initial": ("cells", initial),
            "final": ("cells", final),
            "mask": ("cells", np.ones(cells.size, dtype=bool)),
        },
    )
    ds["cell_ids"].attrs.update(
        {"level": LEVEL, "indexing_scheme": "nested", "ellipsoid": "WGS84"}
    )
    return ds


def _optimize(emission, conv_method, device, **kwargs):
    return helpers.optimize_pdf(
        ds=emission,
        adjustment_factor=1.0,
        truncate=None,
        maximum_speed=ureg.Quantity(3.0, "km / h"),
        tolerance=ureg.Quantity(1.0, "m"),
        conv_method=conv_method,
        device=device,
        **kwargs,
    )


class _Stop(Exception):
    pass


def _stop_at(monkeypatch, name):
    """Replace ``helpers.<name>`` by a function that records its kwargs and stops."""
    seen = {}

    def fake(*args, **kwargs):
        seen.update(kwargs)
        raise _Stop

    monkeypatch.setattr(helpers, name, fake)
    return seen


@pytest.mark.parametrize("device", ["cpu", torch.device("cpu")])
@pytest.mark.parametrize(
    "conv_method",
    ["HealpixAnalyseConv", *TORCH_CONV_METHODS, None],
)
def test_cpu_is_accepted_for_every_method(conv_method, device):
    helpers._check_device(device, conv_method)


def test_unknown_device_is_refused():
    with pytest.raises(ValueError, match="Unknown device 'gpu'"):
        helpers._check_device("gpu")


@pytest.mark.parametrize("conv_method", ["HealpixAnalyseConv"])
def test_cpu_only_methods_refuse_another_device(emission, conv_method):
    # refused before the emission is loaded or any CUDA check
    with pytest.raises(ValueError, match="runs on the CPU only"):
        _optimize(emission, conv_method, "cuda")
    with pytest.raises(ValueError, match="runs on the CPU only"):
        helpers._get_predictor_factory(
            helpers.to_healpix(emission),
            truncate=4.0,
            dims=["cells"],
            conv_method=conv_method,
            device="cuda",
        )


@pytest.mark.parametrize("device", ["meta", torch.device("mps")])
def test_other_torch_device_types_are_refused_before_loading(
    monkeypatch, emission, device
):
    def unexpected_compute(*args, **kwargs):
        pytest.fail("the emission was loaded before device validation")

    monkeypatch.setattr(xr.Dataset, "compute", unexpected_compute)
    monkeypatch.setattr(helpers, "_load_emission", unexpected_compute)
    with pytest.raises(ValueError, match="Unsupported device"):
        _optimize(emission, "FFTConv", device)
    with pytest.raises(ValueError, match="Unsupported device"):
        helpers.compute_states(chunks={}, save=False, device=device)


@pytest.mark.skipif(torch.cuda.is_available(), reason="PyTorch sees a CUDA device")
def test_cuda_without_a_cuda_device_is_a_clear_error(emission):
    with pytest.raises(RuntimeError, match="sees no CUDA device"):
        _optimize(emission, "FFTConv", "cuda")
    with pytest.raises(RuntimeError, match="sees no CUDA device"):
        helpers.compute_states(chunks={}, save=False, device="cuda")


@requires_cuda
def test_missing_cuda_index_is_a_clear_error():
    with pytest.raises(RuntimeError, match="CUDA device"):
        helpers._check_device(f"cuda:{torch.cuda.device_count()}", "FFTConv")


def test_optimize_pdf_passes_the_device(monkeypatch, emission):
    device = torch.device("cpu")  # an object, to check that this one arrives
    seen = _stop_at(monkeypatch, "_get_predictor_factory")
    with pytest.raises(_Stop):
        _optimize(emission, "FFTConv", device)
    assert seen["device"] is device


def test_compute_states_passes_the_device(monkeypatch, emission):
    device = torch.device("cpu")
    seen = _stop_at(monkeypatch, "_build_estimator")
    with pytest.raises(_Stop):
        helpers.compute_states(
            ds=emission, target_root="unused", chunks={}, save=False, device=device
        )
    assert seen["device"] is device


def _write_run(emission, tmp_path, conv_method, truncate=None, **recorded):
    """A run with parameters recorded for ``conv_method`` (``recorded`` overrides kwargs)."""
    kwargs = {"max_sigma": MAX_SIGMA_KM} if conv_method == "FFTConv" else {}
    factory = helpers._get_predictor_factory(
        helpers.to_healpix(emission),
        truncate=truncate,
        dims=["cells"],
        conv_method=conv_method,
        **kwargs,
    )
    params = helpers._update_params_dict(
        factory, {"sigma": [SIGMA_KM], "sigma_units": "km"}
    )
    params["predictor_factory"]["kwargs"].update(recorded)
    run = runstore.run_path(tmp_path / "p.zarr", "T", conv_method)
    runstore.write_step(emission, run, "combined")
    runstore.write_parameters(run, params)
    return run


@pytest.mark.filterwarnings("ignore:A .predictor_index. entry:RuntimeWarning")
@pytest.mark.parametrize("conv_method", TORCH_CONV_METHODS)
def test_build_estimator_passes_the_device(emission, tmp_path, conv_method):
    run = _write_run(emission, tmp_path, conv_method)

    device = torch.device("cpu")
    estimator, _, _ = helpers._build_estimator(emission, run, None, device=device)
    assert estimator.predictor_factory.keywords["device"] is device


@pytest.mark.filterwarnings("ignore:A .predictor_index. entry:RuntimeWarning")
@pytest.mark.parametrize("conv_method", TORCH_CONV_METHODS)
def test_the_recorded_device_is_not_used_to_rebuild_the_estimator(
    emission, tmp_path, conv_method
):
    # a run optimized on a GPU machine, read on any machine
    run = _write_run(emission, tmp_path, conv_method, device="cuda")

    estimator, _, _ = helpers._build_estimator(emission, run, None)
    assert estimator.predictor_factory.keywords["device"] == "cpu"

    if conv_method == "HealpixAnalyseLargeConv":
        return  # the full computation is slow and adds nothing here
    states = helpers.compute_states(
        ds=emission, target_root=run, chunks={"time": -1}, save=False
    )
    assert states["states"].compute().shape == emission["pdf"].shape


@pytest.mark.filterwarnings("ignore:A .predictor_index. entry:RuntimeWarning")
@pytest.mark.parametrize("conv_method", ["HealpixAnalyseConv"])
def test_build_estimator_passes_the_device_to_cpu_only_methods(
    emission, tmp_path, conv_method
):
    run = _write_run(emission, tmp_path, conv_method, truncate=4.0)

    with pytest.raises(ValueError, match="runs on the CPU only"):
        helpers._build_estimator(emission, run, None, device="cuda")


def test_none_is_not_a_device():
    with pytest.raises(ValueError, match="must not be None"):
        helpers._check_device(None)


def test_an_unknown_method_is_reported_before_the_device_is_used(emission):
    helpers._check_device("cuda", "no_such_method")
    with pytest.raises(ValueError, match="Unknown helper"):
        _optimize(emission, "no_such_method", "cuda")


@pytest.mark.parametrize("device", ["cuda", "mps", "gpu", None])
def test_decode_trajectories_refuses_another_device(monkeypatch, device):
    def unexpected(*args, **kwargs):
        pytest.fail("the emission was loaded before the device was checked")

    monkeypatch.setattr(helpers, "_load_emission", unexpected)
    with pytest.raises(ValueError, match="decode_trajectories runs on the CPU"):
        helpers.decode_trajectories(chunks={}, save=False, device=device)


@pytest.mark.parametrize("device", ["cpu", torch.device("cpu")])
def test_decode_trajectories_accepts_cpu(monkeypatch, device):
    _stop_at(monkeypatch, "_load_emission")
    with pytest.raises(_Stop):  # the device was accepted: loading is reached
        helpers.decode_trajectories(chunks={}, save=False, device=device)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("conv_method", TORCH_CONV_METHODS)
def test_torch_predictors_run_on_the_device_and_return_numpy(
    emission, conv_method, device
):
    ds = helpers.to_healpix(emission)
    kwargs = {"max_sigma": MAX_SIGMA_KM} if conv_method == "FFTConv" else {}

    def build(**device_kwargs):
        factory = helpers._get_predictor_factory(
            ds,
            truncate=None,
            dims=["cells"],
            conv_method=conv_method,
            **kwargs,
            **device_kwargs,
        )
        return factory(sigma=SIGMA_KM)

    predictor = build(device=device)
    assert predictor.device == device
    tensors = [*predictor.layer.parameters(), *predictor.layer.buffers()]
    assert tensors
    assert {t.device.type for t in tensors} == {torch.device(device).type}

    x = emission["pdf"].values[0]
    out = predictor.predict(x)
    assert isinstance(out, np.ndarray)
    assert out.shape == x.shape

    expected = build().predict(x)  # default device: the CPU
    np.testing.assert_allclose(
        out, expected, rtol=1e-4, atol=1e-6 * np.abs(expected).max()
    )


@pytest.mark.filterwarnings("ignore:A .predictor_index. entry:RuntimeWarning")
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("conv_method", ["FFTConv", "LargeHealpixConv"])
def test_optimize_and_compute_states_on_the_device(
    emission, tmp_path, conv_method, device
):
    def fit(name, device):
        root = runstore.run_path(tmp_path / f"{name}.zarr", "T", conv_method)
        params, _ = _optimize(
            emission,
            conv_method,
            device,
            save_parameters=True,
            target_root=root,
        )
        return root, params

    def states_of(root, device):
        return helpers.compute_states(
            ds=emission,
            target_root=root,
            chunks={"time": -1},
            save=False,
            device=device,
        )

    root, params = fit("device", device)
    assert params["predictor_factory"]["kwargs"]["device"] == device
    saved = runstore.read_parameters(root)
    assert saved["predictor_factory"]["kwargs"]["device"] == device

    states = states_of(root, device)
    values = states["states"].compute().data
    assert isinstance(values, np.ndarray)
    assert values.shape == emission["pdf"].shape

    if torch.device(device).type == "cpu":
        return  # nothing to compare with: the CPU is the reference

    # The fit can stop elsewhere on a flat objective after a rounding difference,
    # so compare the sigmas loosely and the states from the same parameters.
    root_cpu, params_cpu = fit("cpu", "cpu")
    np.testing.assert_allclose(params["sigma"], params_cpu["sigma"], atol=1.0)
    # The estimator encodes exact zeros as NaN. CPU and CUDA rounding can leave
    # a tiny positive probability in the same cell, so compare probability mass.
    expected = states_of(root_cpu, "cpu")["states"].fillna(0).to_numpy()
    actual = states_of(root_cpu, device)["states"].fillna(0).to_numpy()
    np.testing.assert_allclose(
        actual, expected, rtol=1e-3, atol=1e-6 * np.abs(expected).max()
    )


def test_the_geometry_cache_of_healpix_analyse_is_not_used(emission):
    # see conftest.py: a float32 build must leave nothing behind
    root = Path(os.environ["HEALPIXCONV_CACHE"])
    helpers._get_predictor_factory(
        helpers.to_healpix(emission),
        truncate=None,
        dims=["cells"],
        conv_method="LargeHealpixConv",
    )(sigma=SIGMA_KM)
    assert not root.exists()


def test_healpixconv_was_removed(emission):
    with pytest.raises(
        ValueError, match="HealpixConv .healpix-convolution. was removed"
    ):
        helpers._get_predictor_factory(
            helpers.to_healpix(emission),
            truncate=4.0,
            dims=["cells"],
            conv_method="HealpixConv",
        )
