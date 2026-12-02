"""The workflow helpers on a mixed-level grid (a ``zuniq`` coordinate on ``cells``).

The fixture is the river of ``test_mixed_kernels``: refined leaves inside a block
of coarse ones, a wall of blocked leaves and an outer sea. Everything goes through
the public helpers (``optimize_pdf``, ``create_parameters``, ``compute_states``,
``decode_trajectories``); the references are computed with the library or from the
kernels, never from the helpers.
"""

import json
import warnings

import healpix_analyse
import numpy as np
import pytest
import xarray as xr
from pint_xarray import unit_registry as ureg
from tlz.functoolz import curry

from pangeo_fish import helpers, runstore, storage
from pangeo_fish.hmm.estimator import EagerEstimator
from pangeo_fish.hmm.mixed import MixedWaterKernels
from pangeo_fish.hmm.prediction import GaussianMixedHealpixAnalyse
from pangeo_fish.mixed import read_leaf_set
from pangeo_fish.tests.test_decode_mixed import emission_for, random_inputs
from pangeo_fish.tests.test_mixed_kernels import (
    SIGMA_KM,
    dense,
    make_ds,
    touching_pairs,
)

# a run with one sigma gets a ``predictor_index`` of zeros, with a warning (as on any grid)
pytestmark = pytest.mark.filterwarnings(
    'ignore:A "predictor_index" entry:RuntimeWarning'
)

CHUNKS = {"time": 1, "cells": -1}
METHOD = "HealpixAnalyseMixedConv"
STEPS = 5


def make_emission(steps=STEPS, seed=3, river=True, indices=None):
    """An emission on the river leaves, with the leaf-set variables of a run.

    The water contacts are the pairs of touching leaves that are both water.
    """
    base = make_ds(wet=True, river=river)
    bare = read_leaf_set(base)
    first, second = touching_pairs(bare)
    water = ~bare.blocked[first] & ~bare.blocked[second]
    pdf, initial = random_inputs(bare, steps, seed, zeros=False)
    emission = emission_for(
        bare,
        pdf,
        initial,
        indices,
        wet_fraction=("cells", base["wet_fraction"].values),
        water_contact_from=("water_contacts", bare.zuniq[first[water]]),
        water_contact_to=("water_contacts", bare.zuniq[second[water]]),
    )
    return emission, read_leaf_set(emission)


def fit(emission, **kwargs):
    """``optimize_pdf`` with the arguments of the tests (a loose tolerance: fast)."""
    return helpers.optimize_pdf(
        ds=emission,
        adjustment_factor=1.0,
        truncate=None,
        maximum_speed=kwargs.pop("maximum_speed", ureg.Quantity(150, "km/day")),
        tolerance=kwargs.pop("tolerance", 5.0),
        conv_method=METHOD,
        **kwargs,
    )


def kernels_of(estimator):
    return helpers._factory_kernels(estimator.predictor_factory)


@pytest.fixture(scope="module")
def workflow(tmp_path_factory):
    """One run: the combined emission, the fit, the states and the track."""
    root = str(tmp_path_factory.mktemp("mixed") / "run.zarr")
    emission, leaves = make_emission()
    runstore.write_step(emission, root, "combined")
    params, _ = fit(
        emission, land_handling="none", save_parameters=True, target_root=root
    )
    states = helpers.compute_states(target_root=root, chunks=CHUNKS)
    tracks = helpers.decode_trajectories(
        target_root=root, chunks=CHUNKS, track_modes=["viterbi_healpix"]
    )
    return {
        "root": root,
        "emission": emission,
        "leaves": leaves,
        "params": params,
        "states": states,
        "tracks": tracks,
    }


def test_workflow_end_to_end(workflow):
    """Fails if a helper cannot run on a zuniq grid (to_healpix, ds.dggs, the
    estimator's dimension detection) or the states / the track are not on the leaves."""
    leaves, params = workflow["leaves"], workflow["params"]
    (sigma,) = params["sigma"]
    assert helpers.DEFAULT_SIGMA_MIN_KM <= sigma <= 150.0
    # the states: a probability map per time step, on water only
    states = workflow["states"]["states"].fillna(0).transpose("time", "cells")
    np.testing.assert_allclose(states.sum("cells").values, 1.0)
    assert (states.values[:, leaves.blocked] == 0).all()
    np.testing.assert_array_equal(workflow["states"]["zuniq"].values, leaves.zuniq)
    # the track: in water, and each move has weight in the operator of the fit
    (track,) = workflow["tracks"].trajectories
    positions = np.searchsorted(leaves.zuniq, track.df["zuniq"].to_numpy())
    assert not leaves.blocked[positions].any()
    operator = healpix_analyse.multiorder_filter_operator(
        leaves.levels,
        leaves.ids,
        sigma_m=sigma * 1000.0,
        truncate=4.0,
        normalization="source",
        correction="none",
        blocked=leaves.blocked,
        wet_fraction=leaves.wet_fraction,
        water_contacts=leaves.contacts,
        ellipsoid="WGS84",
    )
    matrix = dense(operator)
    for before, after in zip(positions[:-1], positions[1:]):
        assert matrix[after, before] > 0.0
    # saved in the run, with the leaf-set variables kept
    stored = runstore.open_step(workflow["root"], "states")
    assert stored["states"].dims == ("time", "cells")


def test_one_level_agrees_with_the_direct_kernel_path(tmp_path):
    """Fails if the helpers do not run the same kernel as the library calls: the
    states of ``compute_states`` and the track of ``decode_trajectories`` equal the
    ones of an estimator made by hand on the same one-level leaf set."""
    emission, leaves = make_emission(river=False)
    assert np.unique(leaves.levels).size == 1
    root = str(tmp_path / "run.zarr")
    runstore.write_step(emission, root, "combined")
    helpers.create_parameters(
        [SIGMA_KM],
        n_steps=STEPS,
        class_name="GaussianMixedHealpixAnalyse",
        save_parameters=True,
        target_root=root,
    )
    states = helpers.compute_states(target_root=root, chunks=CHUNKS, save=False)
    tracks = helpers.decode_trajectories(
        target_root=root,
        chunks=CHUNKS,
        track_modes=["viterbi_healpix"],
        save=False,
    )
    kernels = MixedWaterKernels(leaves)  # the defaults of the helpers
    estimator = EagerEstimator(
        predictor_factory=curry(GaussianMixedHealpixAnalyse, kernels=kernels),
        sigma=[SIGMA_KM],
    )
    by_hand = emission.assign(predictor_index=("time", np.zeros(STEPS, dtype=np.int32)))
    expected = estimator.predict_proba(by_hand, spatial_dims=["cells"])
    np.testing.assert_allclose(
        states["states"].transpose("time", "cells").values,
        expected.transpose("time", "cells").values,
        rtol=1e-12,
        equal_nan=True,
    )
    expected_track = estimator.decode(
        by_hand, mode="viterbi_healpix", additional_quantities=None
    )
    (track,) = tracks.trajectories
    np.testing.assert_array_equal(
        track.df["zuniq"].to_numpy(), expected_track.df["zuniq"].to_numpy()
    )


NON_DEFAULT = {
    "land_handling": "none",
    "shortest_path": "builtin",
    "max_step_km": 120.0,
    "kernel_cache_size": 5,
}


def check_non_default(kernels):
    assert kernels.land_handling == "none"
    assert kernels.shortest_path == "builtin"
    assert kernels.max_step_km == 120.0
    assert kernels.maxsize == 5


def test_settings_of_create_parameters_survive_the_round_trip(tmp_path):
    """Fails if ``compute_states`` / ``decode_trajectories`` build the kernels with
    today's defaults instead of the settings recorded in the parameters."""
    emission, _ = make_emission()
    root = str(tmp_path / "run.zarr")
    runstore.write_step(emission, root, "combined")
    params = helpers.create_parameters(
        [SIGMA_KM],
        n_steps=STEPS,
        class_name="GaussianMixedHealpixAnalyse",
        save_parameters=True,
        target_root=root,
        **NON_DEFAULT,
    )
    assert params["predictor_factory"]["kwargs"]["land_handling"] == "none"
    loaded = runstore.open_step(root, "combined").compute()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        estimator, _, _ = helpers._build_estimator(loaded, root, None)
    check_non_default(kernels_of(estimator))
    assert estimator.spatial_dims == ["cells"]
    # the same run through the public helpers, with a settings-dependent result:
    # "none" and "lattice" differ on this fixture
    states = helpers.compute_states(target_root=root, chunks=CHUNKS, save=False)
    lattice = MixedWaterKernels(read_leaf_set(emission), land_handling="lattice")
    assert not np.allclose(
        dense(kernels_of(estimator).operator(SIGMA_KM)),
        dense(lattice.operator(SIGMA_KM)),
    )
    assert np.isfinite(states["states"].values).any()


def test_settings_of_optimize_pdf_survive_the_round_trip(tmp_path):
    """The same through ``optimize_pdf``: what is recorded is what is read back."""
    emission, _ = make_emission()
    root = str(tmp_path / "run.zarr")
    runstore.write_step(emission, root, "combined")
    params, _ = fit(
        emission,
        maximum_speed=ureg.Quantity(100, "km/day"),
        save_parameters=True,
        target_root=root,
        **NON_DEFAULT,
    )
    kwargs = params["predictor_factory"]["kwargs"]
    assert (kwargs["land_handling"], kwargs["shortest_path"]) == ("none", "builtin")
    assert kwargs["max_step_km"] == "120.0" and kwargs["kernel_cache_size"] == "5"
    assert kwargs["normalization"] == "source"
    loaded = runstore.open_step(root, "combined").compute()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        estimator, _, _ = helpers._build_estimator(loaded, root, None)
    check_non_default(kernels_of(estimator))


def test_kernels_and_leaf_arrays_are_not_serialised(workflow):
    """Fails if the kernels object or a leaf array reaches the parameters (a
    strict ``json.dumps`` refuses what is not plain)."""
    params = workflow["params"]
    text = json.dumps(params)
    assert "MixedWaterKernels" not in text and "array(" not in text
    stored = json.dumps(runstore.read_parameters(workflow["root"]))
    assert "MixedWaterKernels" not in stored
    assert params["leaf_set"] == {
        "n_leaves": len(workflow["leaves"]),
        "n_blocked": int(workflow["leaves"].blocked.sum()),
    }
    assert set(params["healpix_analyse"]) == {"version", "commit"}


def test_default_kernel_cache_holds_every_sigma():
    """Fails if the cache is left at 3 while the run fits more sigmas."""
    indices = [0, 0, 1, 1, 2, 2, 3, 3]
    emission, leaves = make_emission(steps=len(indices), indices=indices)
    params, _ = fit(emission, single_behav=True, multivariate=False, tolerance=20.0)
    kwargs = params["predictor_factory"]["kwargs"]
    assert len(params["sigma"]) == 4
    assert kwargs["kernel_cache_size"] == "4"
    # one sigma: at least 3
    one, _ = fit(emission.drop_vars("predictor_index"))
    assert one["predictor_factory"]["kwargs"]["kernel_cache_size"] == "3"
    five = helpers.create_parameters(
        [20.0, 30.0, 40.0, 50.0, 60.0],
        n_steps=None,
        predictor_indices=[0, 1, 2, 3, 4],
        class_name="GaussianMixedHealpixAnalyse",
    )
    assert five["predictor_factory"]["kwargs"]["kernel_cache_size"] == 5


def test_max_step_km_caps_the_search():
    """Fails if the upper bound of sigma is not lowered to ``max_step_km``: the
    search would try a sigma above it and the kernels raise."""
    emission, _ = make_emission()
    cap = 60.0
    params, _ = fit(
        emission, maximum_speed=ureg.Quantity(400, "km/day"), max_step_km=cap
    )
    assert params["sigma"][0] <= cap
    assert params["predictor_factory"]["kwargs"]["max_step_km"] == str(cap)
    # per behaviour bounds are capped too
    indices = [0, 0, 0, 1, 1]
    two = emission.assign(predictor_index=("time", np.asarray(indices, dtype=np.int32)))
    two.attrs["sigma_bounds"] = {
        0: (ureg.Quantity(0, "km/day"), ureg.Quantity(400, "km/day")),
        1: (ureg.Quantity(0, "km/day"), ureg.Quantity(300, "km/day")),
    }
    params, _ = fit(two, max_step_km=cap, multivariate=False, single_behav=True)
    assert max(params["sigma"]) <= cap
    # nothing to search below the cap
    with pytest.raises(ValueError, match="no sigma to search"):
        fit(emission, max_step_km=0.5)


def test_a_reordered_emission_raises_through_the_helpers(workflow):
    """Fails if a reversed emission is accepted: the HMM only sees numpy arrays and
    would combine the terms position by position."""
    emission = workflow["emission"].isel(cells=slice(None, None, -1))
    with pytest.raises(ValueError, match="ascending"):
        fit(emission)
    with pytest.raises(ValueError, match="ascending"):
        helpers.compute_states(
            ds=emission, target_root=workflow["root"], chunks=CHUNKS, save=False
        )
    with pytest.raises(ValueError, match="ascending"):
        helpers.decode_trajectories(
            ds=emission,
            target_root=workflow["root"],
            chunks=CHUNKS,
            track_modes=["viterbi_healpix"],
            save=False,
        )


def test_reordered_states_raise_in_decode_trajectories(workflow):
    """Fails if states on the same leaves in another order are accepted next to
    the emission: this is what ``check_same_leaves`` is for."""
    states = workflow["states"].isel(cells=slice(None, None, -1))
    with pytest.raises(ValueError, match="differs from kernel leaf set"):
        helpers.decode_trajectories(
            ds=workflow["emission"],
            target_root=workflow["root"],
            states=states,
            chunks=CHUNKS,
            track_modes=["viterbi_healpix"],
            save=False,
        )


def test_grid_and_method_must_match(workflow):
    emission = workflow["emission"]
    with pytest.raises(ValueError, match='conv_method="HealpixAnalyseMixedConv"'):
        helpers.optimize_pdf(
            ds=emission,
            adjustment_factor=1.0,
            truncate=None,
            maximum_speed=ureg.Quantity(150, "km/day"),
            tolerance=5.0,
            conv_method="FFTConv",
        )
    with pytest.raises(ValueError, match="needs a mixed-level grid"):
        fit(xr.Dataset())
    # the parameters of a uniform-grid fit on a zuniq emission
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        helpers.create_parameters(
            [40.0],
            n_steps=STEPS,
            save_parameters=True,
            target_root=workflow["root"] + "_fft",
        )
    runstore.write_step(emission, workflow["root"] + "_fft", "combined")
    with pytest.raises(ValueError, match="GaussianMixedHealpixAnalyse is the only"):
        helpers.compute_states(
            target_root=workflow["root"] + "_fft", chunks=CHUNKS, save=False
        )


def test_tracks_other_than_viterbi_healpix_are_refused(workflow):
    with pytest.raises(ValueError, match="only track mode"):
        helpers.decode_trajectories(
            ds=workflow["emission"],
            target_root=workflow["root"],
            chunks=CHUNKS,
            track_modes=["mean", "mode"],
            save=False,
        )


# --- the run store ----------------------------------------------------------------


def test_run_store_round_trip_of_a_leaf_set(tmp_path):
    """Fails if ``wet_fraction`` and the contacts are not shared variables: the
    second step would refuse them, or the run would not give the leaf set back."""
    root = str(tmp_path / "run.zarr")
    emission, leaves = make_emission()
    runstore.write_step(emission, root, "emission")
    runstore.write_step(emission, root, "combined")  # the same values: no refusal
    back = runstore.open_step(root, "combined").compute()
    for name in ("wet_fraction", "water_contact_from", "water_contact_to"):
        assert name in back.variables
    again = read_leaf_set(back)
    np.testing.assert_array_equal(again.zuniq, leaves.zuniq)
    np.testing.assert_array_equal(again.wet_fraction, leaves.wet_fraction)
    np.testing.assert_array_equal(again.contacts[0], leaves.contacts[0])
    np.testing.assert_array_equal(again.contacts[1], leaves.contacts[1])
    assert again.ellipsoid == "WGS84"
    assert back["zuniq"].attrs["ellipsoid"] == "WGS84"
    # other values are refused like any stored variable
    second = str(tmp_path / "second.zarr")
    runstore.write_step(emission, second, "emission")
    halved = emission.assign(wet_fraction=emission["wet_fraction"] * 0.5)
    with pytest.raises(runstore.RunExistsError):
        runstore.write_step(halved, second, "combined")


def test_writer_records_the_ellipsoid_of_zuniq(tmp_path):
    """Fails if a dataset without an ellipsoid is written without one."""
    emission, _ = make_emission()
    emission["zuniq"].attrs.pop("ellipsoid")
    root = str(tmp_path / "run.zarr")
    with pytest.warns(Warning, match="ellipsoid"):
        runstore.write_step(emission, root, "combined")
    back = runstore.open_step(root, "combined")
    assert back["zuniq"].attrs["ellipsoid"] == "WGS84"


def test_reading_a_damaged_leaf_set_fails_at_the_read(tmp_path):
    """Fails if the Zarr read does not validate zuniq as ``read_leaf_set`` does."""
    emission, _ = make_emission()
    reversed_store = str(tmp_path / "reversed.zarr")
    emission.isel(cells=slice(None, None, -1)).drop_dims("water_contacts").to_zarr(
        reversed_store, zarr_format=3
    )
    with pytest.raises(ValueError, match="ascending"):
        storage.open_healpix_zarr(reversed_store)
    good = str(tmp_path / "good.zarr")
    emission.drop_dims("water_contacts").to_zarr(good, zarr_format=3)
    assert storage.open_healpix_zarr(good)["zuniq"].size == emission["zuniq"].size


# --- the versions -----------------------------------------------------------------


def test_package_versions_name_healpix_analyse_geo_and_xdggs():
    text = helpers._get_package_versions()["comment"]
    for package in ("healpix-analyse", "healpix-geo", "xdggs"):
        assert f"{package} == " in text


def test_healpix_analyse_commit_comes_from_direct_url(monkeypatch):
    """Fails if the commit is not read from ``direct_url.json`` of the distribution."""
    import importlib.metadata as metadata

    class Dist:
        version = "2026.12.0"

        def __init__(self, direct):
            self.direct = direct

        def read_text(self, name):
            return self.direct if name == "direct_url.json" else None

    git = json.dumps(
        {
            "url": "https://github.com/GRID4EARTH/healpix-analyse",
            "vcs_info": {"vcs": "git", "commit_id": "05c5d95abc"},
        }
    )
    monkeypatch.setattr(metadata, "distribution", lambda name: Dist(git))
    assert helpers._healpix_analyse_source() == {
        "version": "2026.12.0",
        "commit": "05c5d95abc",
    }
    assert "(git 05c5d95abc)" in helpers._get_package_versions()["comment"]
    for none in (None, json.dumps({"url": "file:///x", "dir_info": {}})):
        monkeypatch.setattr(metadata, "distribution", lambda name, d=none: Dist(d))
        assert helpers._healpix_analyse_source()["commit"] is None


def test_helpers_no_longer_refuse_the_mixed_grid():
    assert not hasattr(helpers, "_refuse_mixed_grid")
