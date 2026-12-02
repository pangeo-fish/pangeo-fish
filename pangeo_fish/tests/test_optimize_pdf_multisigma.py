import warnings

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import xdggs  # noqa: F401
from healpix_geo import nested
from pint_xarray import unit_registry as ureg

from pangeo_fish import runstore
from pangeo_fish.helpers import (
    _build_estimator,
    compute_states,
    create_parameters,
    decode_trajectories,
    optimize_pdf,
    stamp_parameter_indices_from_mask,
)
from pangeo_fish.hmm.legacy_radians import legacy_radians_to_km as sigma_rad_to_km
from pangeo_fish.hmm.optimize import OptimizationNotConvergedWarning
from pangeo_fish.sigma import DEFAULT_SIGMA_MIN_KM

# sigma and the tolerances are in km: the radians of the former tests, on the
# authalic radius of WGS84
KM = float(sigma_rad_to_km(1.0, "WGS84"))

# the optimiser may try sigmas smaller than a cell near the lower bound
pytestmark = pytest.mark.filterwarnings("ignore:sigma .* is below half a pixel")

LEVEL = 8
N_STEPS = 4


@pytest.fixture(scope="module")
def cells():
    centre = nested.lonlat_to_healpix(
        np.array([-5.0]), np.array([48.0]), LEVEL, ellipsoid="WGS84"
    )
    ring = np.asarray(
        nested.kth_neighbourhood(np.asarray(centre, dtype=np.uint64), LEVEL, 12)
    )[0]
    return np.unique(ring[ring >= 0].astype(np.uint64))


@pytest.fixture
def emission(cells):
    """A small emission dataset whose likelihood peak drifts east."""
    lon, lat = nested.healpix_to_lonlat(cells, LEVEL, ellipsoid="WGS84")
    lon0, lat0 = np.mean(lon), np.mean(lat)
    pdf = []
    for step in range(N_STEPS):
        d2 = (lon - (lon0 - 0.45 + 0.3 * step)) ** 2 + (lat - lat0) ** 2
        p = np.exp(-d2 / (2 * 0.5**2))
        pdf.append(p / p.sum())
    pdf = np.asarray(pdf)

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
    return ds.assign_coords(
        latitude=("cells", lat, {"standard_name": "latitude"}),
        longitude=("cells", lon, {"standard_name": "longitude"}),
    )


def _optimize(ds, **kwargs):
    kwargs.setdefault("tolerance", 1e-3 * KM)
    return optimize_pdf(
        ds=ds,
        adjustment_factor=5,
        truncate=4.0,
        maximum_speed=ureg.Quantity(60, "km / day"),
        conv_method="FFTConv",
        **kwargs,
    )


MASK = np.array([0, 0, 1, 1])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"single_behav": True},
        {"single_behav": False},
        {"multivariate": True},
    ],
)
def test_multi_sigma_without_sigma_bounds(emission, kwargs):
    """Multi-sigma runs without ``sigma_bounds`` (it used to raise UnboundLocalError)."""
    ds = emission.assign(predictor_index=("time", MASK.astype(np.int32)))
    assert "sigma_bounds" not in ds.attrs

    params, _ = _optimize(ds, **kwargs)

    sigmas = np.atleast_1d(params["sigma"])
    assert sigmas.size >= 2
    assert np.all(np.isfinite(sigmas))
    # 60 km/day over 1 day, times the adjustment factor 5
    upper = 5 * 60.0
    assert np.all(
        (sigmas >= DEFAULT_SIGMA_MIN_KM * (1 - 1e-6)) & (sigmas <= upper * (1 + 1e-6))
    )


class _Stop(Exception):
    pass


@pytest.fixture
def captured_search(monkeypatch):
    """Replace the optimiser: record the bounds it is given, then stop."""
    from pangeo_fish import helpers

    captured = {}

    def fake_search(estimator, param_bounds, optimizer_kwargs=None, sigma_bounds=None):
        captured["param_bounds"] = tuple(float(v) for v in param_bounds)
        captured["sigma_bounds"] = sigma_bounds
        raise _Stop

    monkeypatch.setattr(helpers, "EagerBoundsSearch", fake_search)
    return captured


# speed over 1 day, times the adjustment factor 5: a distance in km
def _upper(speed_km_per_day):
    return 5 * speed_km_per_day


def test_bounds_without_sigma_bounds(emission, captured_search):
    """Without ``sigma_bounds`` the optimiser gets the ``maximum_speed`` bound
    and no per-behaviour bounds."""
    ds = emission.assign(predictor_index=("time", MASK.astype(np.int32)))

    with pytest.raises(_Stop):
        _optimize(ds, single_behav=True)

    assert captured_search["sigma_bounds"] is None
    lower, upper = captured_search["param_bounds"]
    assert lower == DEFAULT_SIGMA_MIN_KM
    np.testing.assert_allclose(upper, _upper(60.0), rtol=1e-6)


def test_bounds_from_sigma_bounds(emission, captured_search):
    """``sigma_bounds`` gives one upper bound per behaviour, keyed by predictor value."""
    bounds = {
        0: (0, ureg.Quantity(60, "km / day")),
        1: (0, ureg.Quantity(2, "km / day")),
    }
    ds = stamp_parameter_indices_from_mask(
        pdf=emission, mask=MASK, sigma_bounds_dict=bounds
    )

    with pytest.raises(_Stop):
        _optimize(ds, single_behav=True)

    sigma_bounds = captured_search["sigma_bounds"]
    assert set(sigma_bounds) == {0, 1}
    for key, speed in [(0, 60.0), (1, 2.0)]:
        lower, upper = sigma_bounds[key]
        assert lower == DEFAULT_SIGMA_MIN_KM
        np.testing.assert_allclose(upper, _upper(speed), rtol=1e-6)


FIT_MODES = [{"single_behav": True}, {"single_behav": False}, {"multivariate": True}]


@pytest.mark.parametrize("kwargs", FIT_MODES)
@pytest.mark.parametrize("keys", [[0], [5, 6]], ids=["missing-behaviour", "wrong-keys"])
def test_sigma_bounds_must_cover_every_behaviour(emission, kwargs, keys):
    ds = stamp_parameter_indices_from_mask(
        pdf=emission,
        mask=MASK,
        sigma_bounds_dict={k: (0, ureg.Quantity(60, "km / day")) for k in keys},
    )
    with pytest.raises(ValueError, match="no entry for the predictor value"):
        _optimize(ds, **kwargs)


@pytest.mark.parametrize("kwargs", FIT_MODES[:2])
def test_extra_sigma_bounds_entry_is_allowed(emission, kwargs):
    """A tag without the second behaviour (all-zero mask, as in the demo when no
    tide is detected) still runs with bounds given for both behaviours."""
    ds = stamp_parameter_indices_from_mask(
        pdf=emission,
        mask=np.zeros(N_STEPS, dtype=int),
        sigma_bounds_dict={
            0: (0, ureg.Quantity(60, "km / day")),
            1: (0, ureg.Quantity(30, "km / day")),
        },
    )
    params, _ = _optimize(ds, **kwargs)
    assert np.all(np.isfinite(np.atleast_1d(params["sigma"])))


def test_stamp_without_sigma_bounds_sets_no_attribute(emission):
    out = stamp_parameter_indices_from_mask(pdf=emission, mask=MASK)
    assert "sigma_bounds" not in out.attrs


def test_stamp_parameter_indices_from_mask_does_not_modify_input(emission):
    before = dict(emission.attrs)
    out = stamp_parameter_indices_from_mask(
        pdf=emission, mask=MASK, sigma_bounds_dict={0: (0, 1), 1: (0, 2)}
    )
    assert emission.attrs == before
    assert out.attrs["sigma_bounds"] == {0: (0, 1), 1: (0, 2)}
    np.testing.assert_array_equal(out["predictor_index"].values, MASK)


N_TWO_REGIMES = 12


@pytest.fixture
def two_regimes(cells):
    """An emission with two regimes: a peak that stays put, then a peak that
    jumps by a large step, so that one sigma cannot describe both halves."""
    lon, lat = nested.healpix_to_lonlat(cells, LEVEL, ellipsoid="WGS84")
    lon0, lat0 = np.mean(lon), np.mean(lat)
    half = N_TWO_REGIMES // 2
    pdf = []
    for step in range(N_TWO_REGIMES):
        shift = 0.0 if step < half else 0.5 * (step - half + 1)
        d2 = (lon - (lon0 - 1.0 + shift)) ** 2 + (lat - lat0) ** 2
        p = np.exp(-d2 / (2 * 0.15**2))
        pdf.append(p / p.sum())
    pdf = np.asarray(pdf)
    ds = xr.Dataset(
        coords={
            "cell_ids": ("cells", cells.astype("int64")),
            "time": ("time", pd.date_range("2022-06-13", periods=N_TWO_REGIMES)),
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


TWO_REGIMES_MASK = (np.arange(N_TWO_REGIMES) >= N_TWO_REGIMES // 2).astype(int)


def _joint_loglik(ds, run):
    """Joint log-likelihood of the whole sequence with the sigmas stored in ``run``."""
    with warnings.catch_warnings():
        # a single sigma gets a ``predictor_index`` of zeros, with a warning
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator, emission, _ = _build_estimator(ds, run, None)
    return -float(estimator.score(emission))


def test_multivariate_options_and_convergence_are_reported(two_regimes):
    """The evaluation budget and the tolerance are arguments of ``optimize_pdf``,
    and the result says whether the optimiser converged."""
    ds = stamp_parameter_indices_from_mask(pdf=two_regimes, mask=TWO_REGIMES_MASK)

    params, _ = _optimize(
        ds, multivariate=True, multivariate_maxfev=300, multivariate_xtol=1e-2 * KM
    )

    assert params["optimizer"]["success"] is True
    assert 0 < params["optimizer"]["nfev"] <= 300


def test_multivariate_warns_when_it_stops_at_the_evaluation_limit(two_regimes):
    ds = stamp_parameter_indices_from_mask(pdf=two_regimes, mask=TWO_REGIMES_MASK)

    with pytest.warns(OptimizationNotConvergedWarning, match="multivariate_maxfev"):
        params, _ = _optimize(
            ds, multivariate=True, multivariate_maxfev=3, multivariate_ftol=1e-12
        )

    assert params["optimizer"]["success"] is False
    assert params["optimizer"]["nfev"] <= 3 + 1


def test_multivariate_starts_every_sigma_from_the_single_sigma_optimum(
    two_regimes, monkeypatch
):
    """The joint search starts at the sigma that one sigma fitted on the whole
    sequence gives, not at the middle of the bounds."""
    from pangeo_fish import helpers
    from pangeo_fish.hmm.optimize import scipy as optimize_scipy

    searches = []
    original = optimize_scipy.EagerBoundsSearch

    def recording_search(*args, **kwargs):
        searches.append(original(*args, **kwargs))
        return searches[-1]

    monkeypatch.setattr(helpers, "EagerBoundsSearch", recording_search)
    ds = stamp_parameter_indices_from_mask(pdf=two_regimes, mask=TWO_REGIMES_MASK)
    single, _ = _optimize(two_regimes)
    with pytest.warns(OptimizationNotConvergedWarning):
        _optimize(ds, multivariate=True, multivariate_maxfev=2)

    first_sigmas, _ = searches[-1].multivariate_history[0]
    np.testing.assert_allclose(first_sigmas, [single["sigma"][0]] * 2, rtol=1e-6)


def test_multivariate_is_not_worse_than_one_sigma_end_to_end(two_regimes, tmp_path):
    """Two segments, ``multivariate=True``, then ``compute_states`` and
    ``decode_trajectories``: the joint likelihood of two sigmas is at least that of
    one sigma and the states are distributions."""
    chunks = {"time": 1, "cells": -1}
    ds = stamp_parameter_indices_from_mask(pdf=two_regimes, mask=TWO_REGIMES_MASK)
    run_single = runstore.run_path(tmp_path / "p.zarr", "T", "single")
    run_two = runstore.run_path(tmp_path / "p.zarr", "T", "two")

    single, _ = _optimize(
        two_regimes, save_parameters=True, target_root=run_single, tolerance=1e-6 * KM
    )
    two, _ = _optimize(
        ds,
        multivariate=True,
        tolerance=1e-6 * KM,
        save_parameters=True,
        target_root=run_two,
    )

    assert two["optimizer"]["success"] is True
    assert len(two["sigma"]) == 2
    single_loglik = _joint_loglik(two_regimes, run_single)
    two_loglik = _joint_loglik(ds, run_two)
    assert two_loglik >= single_loglik - 1e-6

    states = compute_states(ds=ds, target_root=run_two, chunks=chunks, save=False)
    sums = states["states"].sum("cells", skipna=True).values
    np.testing.assert_allclose(sums, 1.0, atol=1e-6)
    assert states["sigma"].sizes["time"] == N_TWO_REGIMES

    tracks = decode_trajectories(
        ds=ds,
        target_root=run_two,
        states=states,
        chunks=chunks,
        track_modes=["mean", "viterbi_healpix"],
        save=False,
    )
    assert len(tracks.trajectories) == 2
    for track in tracks.trajectories:
        assert len(track.df) == N_TWO_REGIMES


@pytest.mark.parametrize("values", [[1, 1, 2, 2], [0, 0, 2, 2], [-1, -1, 0, 0]])
@pytest.mark.parametrize("kwargs", FIT_MODES)
def test_optimize_pdf_refuses_predictor_index_that_is_not_0_to_k_minus_1(
    emission, kwargs, values
):
    """The filter selects the sigma by the value of ``predictor_index``: values
    other than 0..K-1 used to fail with an ``IndexError`` in the filter."""
    ds = emission.assign(predictor_index=("time", np.asarray(values, dtype=np.int32)))

    with pytest.raises(ValueError, match="0..1"):
        _optimize(ds, **kwargs)


def test_optimize_pdf_refuses_predictor_index_with_non_integer_values(emission):
    ds = emission.assign(predictor_index=("time", np.array([0.0, 0.0, 0.5, 0.5])))

    with pytest.raises(ValueError, match="integers"):
        _optimize(ds)


@pytest.fixture
def fitted_run(emission, tmp_path):
    """A run with two fitted sigmas, and the emission it was fitted on."""
    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    ds = emission.assign(predictor_index=("time", MASK.astype(np.int32)))
    _optimize(ds, save_parameters=True, target_root=run)
    return run, ds


@pytest.mark.parametrize("function", [compute_states, decode_trajectories])
def test_states_and_tracks_refuse_predictor_index_that_does_not_match_the_sigmas(
    fitted_run, function
):
    run, ds = fitted_run
    shifted = ds.assign(predictor_index=ds["predictor_index"] + 1)

    with pytest.raises(ValueError, match="0..1"):
        function(
            ds=shifted,
            target_root=run,
            chunks={"time": 1, "cells": -1},
            save=False,
        )


def test_create_parameters_refuses_predictor_index_that_is_not_0_to_k_minus_1():
    with pytest.raises(ValueError, match="0..1"):
        create_parameters(sigma=[1e-3 * KM, 2e-3 * KM], predictor_indices=[1, 1, 2, 2])

    params = create_parameters(
        sigma=[1e-3 * KM, 2e-3 * KM], predictor_indices=[0, 0, 1, 1]
    )
    assert params["sigma_indices"] == [[0, 1], [2, 3]]


@pytest.mark.parametrize("values", [[0, 1, 0, 1], [1, 1, 0, 0], [0, 0, 1, 0]])
def test_single_behav_false_refuses_segments_not_numbered_in_time_order(
    emission, values
):
    """One sigma is fitted per segment but the filter applies the sigma of the
    behaviour value: with more segments than values, or segments out of order,
    the sigmas were misapplied (or ``compute_states`` raised an ``IndexError``)."""
    ds = emission.assign(predictor_index=("time", np.asarray(values, dtype=np.int32)))

    with pytest.raises(ValueError, match="single_behav=False.*numbered 0, 1"):
        _optimize(ds, single_behav=False)


@pytest.mark.parametrize("kwargs", [{"single_behav": True}, {"multivariate": True}])
def test_alternating_behaviours_are_fine_with_one_sigma_per_value(
    emission, tmp_path, kwargs
):
    """The same alternating predictor_index works when the sigma is per value."""
    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    ds = emission.assign(
        predictor_index=("time", np.array([0, 1, 0, 1], dtype=np.int32))
    )

    params, _ = _optimize(ds, save_parameters=True, target_root=run, **kwargs)

    assert len(params["sigma"]) == 2
    states = compute_states(
        ds=ds, target_root=run, chunks={"time": 1, "cells": -1}, save=False
    )
    np.testing.assert_allclose(
        states["states"].sum("cells", skipna=True).values, 1.0, atol=1e-6
    )


def test_single_behav_false_one_sigma_per_segment_numbered_in_order(emission, tmp_path):
    """Segments numbered 0..K-1 in time order: the fitted sigmas are the ones the
    states use."""
    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    ds = emission.assign(predictor_index=("time", MASK.astype(np.int32)))

    params, _ = _optimize(ds, single_behav=False, save_parameters=True, target_root=run)

    assert params["sigma_indices"] == [[0, 1], [2, 3]]
    states = compute_states(
        ds=ds, target_root=run, chunks={"time": 1, "cells": -1}, save=False
    )
    np.testing.assert_allclose(states["sigma"].values, np.repeat(params["sigma"], 2))


def test_create_parameters_per_segment_requires_segments_numbered_in_order():
    with pytest.raises(ValueError, match="single_behav=False.*numbered 0, 1"):
        create_parameters(
            sigma=[1e-3 * KM] * 4, predictor_indices=[0, 1, 0, 1], single_behav=False
        )
    # one sigma per value is fine
    params = create_parameters(
        sigma=[1e-3 * KM, 2e-3 * KM], predictor_indices=[0, 1, 0, 1], single_behav=True
    )
    assert params["sigma_indices"] == [[0, 2], [1, 3]]


def test_decoding_prints_nothing(fitted_run, capsys):
    """The French debug prints of the decoders are gone."""
    run, ds = fitted_run
    capsys.readouterr()

    decode_trajectories(
        ds=ds,
        target_root=run,
        chunks={"time": 1, "cells": -1},
        track_modes=["mean", "viterbi_healpix"],
        save=False,
        states=compute_states(
            ds=ds, target_root=run, chunks={"time": 1, "cells": -1}, save=False
        ),
    )

    assert capsys.readouterr().out == ""


def test_optimize_pdf_with_sigma_bounds_prints_no_debug_dictionaries(emission, capsys):
    bounds = {
        0: (0, ureg.Quantity(60, "km / day")),
        1: (0, ureg.Quantity(30, "km / day")),
    }
    ds = stamp_parameter_indices_from_mask(
        pdf=emission, mask=MASK, sigma_bounds_dict=bounds
    )

    _optimize(ds)

    out = capsys.readouterr().out
    assert "dictionnaire" not in out


@pytest.mark.parametrize("kwargs", FIT_MODES)
@pytest.mark.parametrize("value", [1, 3])
def test_single_valued_predictor_index_is_one_sigma(emission, tmp_path, kwargs, value):
    """A mask that is true on every day gives a predictor_index of all 1: one
    sigma, as before the validation was added."""
    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    ds = emission.assign(
        predictor_index=("time", np.full(N_STEPS, value, dtype=np.int32))
    )

    params, _ = _optimize(ds, save_parameters=True, target_root=run, **kwargs)

    assert len(params["sigma"]) == 1
    with pytest.warns(RuntimeWarning, match="filled with 0"):
        states = compute_states(
            ds=ds, target_root=run, chunks={"time": 1, "cells": -1}, save=False
        )
    np.testing.assert_allclose(
        states["states"].sum("cells", skipna=True).values, 1.0, atol=1e-6
    )


def test_multivariate_options_reach_scipy(two_regimes, monkeypatch):
    """``multivariate_ftol`` (the convergence criterion) and ``multivariate_xtol``
    (the line-search tolerance) are passed to Powell, and the default evaluation
    budget is 200 per sigma."""
    import scipy.optimize

    seen = []
    original = scipy.optimize.minimize

    def recording_minimize(*args, **kwargs):
        seen.append(kwargs["options"])
        return original(*args, **kwargs)

    monkeypatch.setattr(scipy.optimize, "minimize", recording_minimize)
    ds = stamp_parameter_indices_from_mask(pdf=two_regimes, mask=TWO_REGIMES_MASK)

    _optimize(
        ds, multivariate=True, multivariate_ftol=1e-1, multivariate_xtol=5e-3 * KM
    )
    _optimize(ds, multivariate=True, tolerance=1e-3 * KM)

    assert seen[0]["ftol"] == 1e-1
    assert seen[0]["xtol"] == pytest.approx(5e-3 * KM)
    assert seen[0]["maxfev"] == 400
    assert seen[1]["ftol"] == 1e-4
    assert seen[1]["xtol"] == pytest.approx(1e-3 * KM)


def test_multivariate_warning_reports_the_optimiser_message(two_regimes):
    ds = stamp_parameter_indices_from_mask(pdf=two_regimes, mask=TWO_REGIMES_MASK)

    with pytest.warns(OptimizationNotConvergedWarning) as record:
        params, _ = _optimize(ds, multivariate=True, multivariate_maxfev=3)

    message = str(
        next(
            r.message
            for r in record
            if issubclass(r.category, OptimizationNotConvergedWarning)
        )
    )
    assert params["optimizer"]["message"] in message
    assert "multivariate_ftol" in message


def test_multivariate_default_budget_scales_with_the_number_of_sigmas(
    two_regimes, monkeypatch
):
    """Three sigmas converge with the default evaluation budget, without warning
    (the budget is 200 per sigma, not 200 in total)."""
    import scipy.optimize

    seen = []
    original = scipy.optimize.minimize

    def recording_minimize(*args, **kwargs):
        seen.append(kwargs["options"])
        return original(*args, **kwargs)

    monkeypatch.setattr(scipy.optimize, "minimize", recording_minimize)
    mask = np.repeat([0, 1, 2], N_TWO_REGIMES // 3)
    ds = stamp_parameter_indices_from_mask(pdf=two_regimes, mask=mask)

    with warnings.catch_warnings():
        warnings.simplefilter("error", OptimizationNotConvergedWarning)
        params, _ = _optimize(
            ds, multivariate=True, tolerance=1e-6 * KM, multivariate_ftol=1e-8
        )

    assert len(params["sigma"]) == 3
    assert params["optimizer"]["success"] is True
    # The number of evaluations actually used depends on the platform (196 on
    # Linux, more than 200 on macOS), so the budget itself is checked.
    assert seen[0]["maxfev"] == 600
    assert params["optimizer"]["nfev"] <= 600


def test_predictor_index_with_gaps_message_mentions_renumbering_and_bounds(emission):
    ds = emission.assign(predictor_index=("time", np.array([0, 0, 2, 2], np.int32)))

    with pytest.raises(ValueError, match="gaps.*sigma_bounds"):
        _optimize(ds)


def test_sigma_count_mismatch_is_reported_as_such(fitted_run, tmp_path):
    run, ds = fitted_run
    shifted = ds.assign(predictor_index=ds["predictor_index"] + 1)

    with pytest.raises(ValueError, match=r"number of sigmas \(2\)"):
        compute_states(
            ds=shifted, target_root=run, chunks={"time": 1, "cells": -1}, save=False
        )
    with pytest.raises(ValueError, match=r"number of sigmas \(3\)"):
        create_parameters(sigma=[1e-3 * KM] * 3, predictor_indices=[0, 0, 1, 1])


def test_joint_search_logs_each_evaluation_at_debug_level(two_regimes, caplog):
    ds = stamp_parameter_indices_from_mask(pdf=two_regimes, mask=TWO_REGIMES_MASK)

    with caplog.at_level("DEBUG", logger="pangeo_fish.hmm.optimize.scipy"):
        _optimize(ds, multivariate=True, multivariate_ftol=1e-1)

    assert any(r.getMessage().startswith("sigmas = ") for r in caplog.records)


@pytest.mark.parametrize("kwargs", FIT_MODES)
def test_a_sigma_min_below_100_m_given_as_pint_is_not_refused_in_the_search(
    emission, tmp_path, kwargs
):
    """Trial values of the optimiser (plain floats) are trusted: the bounds were
    checked once, and a width below 100 m is allowed as a pint length."""
    run = runstore.run_path(tmp_path / "p.zarr", "T", "small")
    ds = emission.assign(predictor_index=("time", MASK.astype(np.int32)))

    params, _ = optimize_pdf(
        ds=ds,
        adjustment_factor=1,
        truncate=4.0,
        # 0.06 km in one day: every trial value lies between 0.02 and 0.06 km
        maximum_speed=ureg.Quantity(0.06, "km / day"),
        tolerance=ureg.Quantity(1, "m"),
        sigma_min=ureg.Quantity(20, "m"),
        conv_method="FFTConv",
        save_parameters=True,
        target_root=run,
        **kwargs,
    )

    sigmas = np.atleast_1d(params["sigma"])
    assert sigmas.size == 2
    assert np.all((sigmas >= 0.02 * (1 - 1e-6)) & (sigmas <= 0.06 * (1 + 1e-6)))
    assert np.all(sigmas < 0.1)
    # the stored result reads back (km are trusted when stored)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator, _, stored = _build_estimator(ds, run, None)
    assert stored["sigma_units"] == "km"
    np.testing.assert_allclose(estimator.sigma, sigmas)


def test_a_sigma_min_below_100_m_as_a_bare_number_is_refused(emission):
    with pytest.raises(ValueError, match="radians"):
        _optimize(emission, sigma_min=0.02)
