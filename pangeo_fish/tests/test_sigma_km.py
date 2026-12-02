"""``sigma`` is a distance in km per time step."""

import json
import warnings

import healpix_geo.nested as hgn
import numpy as np
import pandas as pd
import pytest
import torch
import xarray as xr
from pint_xarray import unit_registry as ureg
from scipy.special import logsumexp
from xdggs.healpix import HealpixInfo

pytest.importorskip("healpix_analyse")

from pangeo_fish import runstore  # noqa: E402
from pangeo_fish.helpers import (  # noqa: E402
    _build_estimator,
    compute_states,
    create_parameters,
    hand_test_parameter,
)
from pangeo_fish.hmm import decode, prediction  # noqa: E402
from pangeo_fish.hmm.estimator import CachedEstimator, EagerEstimator  # noqa: E402
from pangeo_fish.hmm.legacy_radians import (  # noqa: E402
    legacy_km_to_radians,
    legacy_radians_to_km,
)
from pangeo_fish.sigma import (  # noqa: E402
    SMALL_SIGMA_KM,
    SigmaUnitsWarning,
    length_to_km,
    lengths_to_km,
    parameters_in_km,
    sigma_km_per_day,
    sigma_variable_in_km,
    time_step_to_seconds,
    unit_keys,
)

LEVEL = 8
R_KM = 6371.0071809  # radius of the radians of earlier versions, WGS84
CELL = np.sqrt(4 * np.pi / (12 * 4**LEVEL))


@pytest.fixture(scope="module")
def cells():
    centre = hgn.lonlat_to_healpix(
        np.array([10.0]), np.array([45.0]), LEVEL, ellipsoid="WGS84"
    )
    ring = np.asarray(
        hgn.kth_neighbourhood(np.asarray(centre, dtype=np.uint64), LEVEL, 20)
    )[0]
    return np.unique(ring[ring >= 0].astype(np.uint64))


def _predictor(name, cells, sigma_km):
    info = HealpixInfo(level=LEVEL, indexing_scheme="nested", ellipsoid="WGS84")
    if name == "HealpixConv":
        return prediction.Gaussian1DHealpix(
            cell_ids=cells,
            grid_info=info,
            sigma=sigma_km(1.55 * CELL),
            truncate=4.0,
            weights_threshold=1e-8,
            ellipsoid="WGS84",
        )
    if name == "LargeHealpixConv":
        return prediction.UpDownGaussian1DHealpix(
            cell_ids=cells,
            grid_info=info,
            sigma=sigma_km(6 * CELL),
            ellipsoid="WGS84",
            dtype=torch.float64,
        )
    if name == "OldUpDown":
        return prediction.OldUpDownGaussian1DHealpix(
            cell_ids=cells,
            grid_info=info,
            sigma=sigma_km(6 * CELL),
            ellipsoid="WGS84",
            dtype=torch.float64,
        )
    if name == "FFTConv":
        return prediction.FFTGaussian1DHealpix(
            cell_ids=xr.DataArray(cells, dims="cells", attrs={"ellipsoid": "WGS84"}),
            grid_info=info,
            sigma=sigma_km(3 * CELL),
            ellipsoid="WGS84",
            max_sigma=sigma_km(30 * CELL),
        )
    if name == "HealpixAnalyseConv":
        return prediction.GaussianHealpixAnalyse(
            cell_ids=cells, grid_info=info, sigma=sigma_km(3 * CELL)
        )
    if name == "HealpixAnalyseLargeConv":
        return prediction.LargeGaussianHealpixAnalyse(
            cell_ids=cells, grid_info=info, sigma=sigma_km(6 * CELL)
        )
    raise ValueError(name)


# Prediction of a Dirac at the middle cell: (sum, sum of squares, maximum, argmax),
# measured on 2026-12-02 with the version that took radians (sigma in radians, the
# same widths as below).  With sigma in km (radians x 6371.0071809) the numbers are
# the same to round-off, for every conv_method.
# The values of the three conv methods that go through the Down/Up layers of
# healpix-analyse (LargeHealpixConv, OldUpDown, HealpixAnalyseLargeConv) were computed
# on 2026-12-02 with healpix-analyse b577a88 (branch FISH): since b43360b the WGS84
# stencil is centred on its cell, which moves them by 0.4 to 4 % from the release
# 2026.11.1 (sums 0.904692, 0.934451 and 0.907170 there).  The other three do not
# use these layers and are unchanged.
GOLDEN = {
    "HealpixConv": [1.0000059446440805, 0.040641357492275446, 0.0740549482708988, 840],
    "LargeHealpixConv": [
        0.9215000222140681,
        0.0029945412976852747,
        0.005664569305524356,
        829,
    ],
    "OldUpDown": [0.9535160343449179, 0.0052992475128277785, 0.009495681409150143, 840],
    "FFTConv": [0.9641301680135412, 0.008608650982080019, 0.01691845002022717, 843],
    "HealpixAnalyseConv": [
        0.9517763876564183,
        0.008764232369260756,
        0.017641287303824294,
        840,
    ],
    "HealpixAnalyseLargeConv": [
        0.9247030338291619,
        0.0032712927443884427,
        0.006023544352501631,
        829,
    ],
}


@pytest.mark.parametrize("name", list(GOLDEN))
def test_prediction_with_sigma_in_km_equals_the_one_in_radians(cells, name):
    x = np.zeros(cells.size)
    x[cells.size // 2] = 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        predictor = _predictor(name, cells, lambda rad: rad * R_KM)
        y = np.asarray(predictor.predict(x), dtype=float).ravel()

    actual = [y.sum(), (y**2).sum(), y.max(), int(y.argmax())]
    # the Down/Up layers of healpix-analyse run in float32: their last digits
    # depend on the platform (2e-7 between macOS and Linux)
    rtol = 1e-5 if name == "HealpixAnalyseLargeConv" else 1e-9
    np.testing.assert_allclose(actual[:3], GOLDEN[name][:3], rtol=rtol)
    assert actual[3] == GOLDEN[name][3]


def test_analyse_predictors_hand_metres_to_the_library(cells, monkeypatch):
    """No radius between sigma and healpix_analyse: km times 1000 is the width."""
    import healpix_analyse

    seen = {}
    original = healpix_analyse.gaussian_filter_operator

    def spy(*args, **kwargs):
        seen.update(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(healpix_analyse, "gaussian_filter_operator", spy)
    _predictor("HealpixAnalyseConv", cells, lambda rad: rad * R_KM)

    assert seen["sigma_m"] == pytest.approx(3 * CELL * R_KM * 1000)
    assert seen["ellipsoid"] == "WGS84"


# --- Viterbi: geodesic distances in metres -------------------------------------------


def test_transitions_on_a_sphere_are_those_of_angular_distances():
    """On a sphere a distance is the angle times the radius: the transitions of the
    version that took radians are recovered with sigma in km."""
    level = 3
    cell_ids = np.arange(12 * 4**level, dtype=np.uint64)
    radius_km = 6371.0  # the sphere of healpix_geo
    sigma_rad = 0.12
    truncate = 4.0

    neighbours, log_t = decode.build_transitions(
        cell_ids,
        level,
        [sigma_rad * radius_km],
        truncate=truncate,
        ellipsoid="sphere",
    )

    rings = 8
    disk = np.asarray(hgn.kth_neighbourhood(cell_ids, level, rings), dtype=np.int64)
    angle = np.asarray(hgn.angular_distances(cell_ids, disk, level))
    inside = (disk >= 0) & (angle <= truncate * sigma_rad)
    w = np.where(inside, -(np.nan_to_num(angle) ** 2) / (2 * sigma_rad**2), -np.inf)
    log_z = logsumexp(w, axis=1)
    for i in (0, 7, 100, 300):
        j = neighbours[0][i]
        expected = {}
        for k in np.flatnonzero(inside[i]):
            expected[int(disk[i, k])] = w[i, k]
        # pull convention: row i lists the predecessors j of cell i
        for col, src in enumerate(j):
            if np.isfinite(log_t[0][i, col]):
                pos = np.flatnonzero(disk[src] == i)
                assert pos.size == 1
                np.testing.assert_allclose(
                    log_t[0][i, col], w[src, pos[0]] - log_z[src], atol=2e-5
                )


def test_transitions_use_geodesic_metres_on_the_ellipsoid():
    level = 6
    centre = hgn.lonlat_to_healpix(np.array([-5.0]), np.array([48.5]), level)
    disk = np.asarray(hgn.kth_neighbourhood(centre, level, 3)).ravel()
    cell_ids = np.unique(disk[disk >= 0]).astype(np.uint64)
    sigma_km = 8.0

    neighbours, log_t = decode.build_transitions(
        cell_ids, level, [sigma_km], truncate=4.0, ellipsoid="WGS84"
    )

    full = np.asarray(
        hgn.kth_neighbourhood(cell_ids, level, 10, num_threads=0), dtype=np.int64
    )
    metres = hgn.geodesic_distances(cell_ids, full, level, ellipsoid="WGS84")
    w = np.where(
        (full >= 0) & (metres <= 4000 * sigma_km),
        -(np.nan_to_num(metres) ** 2) / (2 * (1000 * sigma_km) ** 2),
        -np.inf,
    )
    log_z = logsumexp(w, axis=1)
    src = int(neighbours[0][5][np.isfinite(log_t[0][5])][0])
    pos = np.flatnonzero(full[src] == cell_ids[5])
    col = np.flatnonzero(neighbours[0][5] == src)[0]
    np.testing.assert_allclose(log_t[0][5, col], w[src, pos[0]] - log_z[src], atol=2e-5)


# --- inputs -------------------------------------------------------------------------


def test_number_and_length_quantities_are_km():
    assert length_to_km(25) == 25.0
    assert length_to_km(ureg.Quantity(25000, "m")) == pytest.approx(25.0)
    assert length_to_km(ureg.Quantity(5, "km")) == 5.0
    assert lengths_to_km(ureg.Quantity([1000.0, 2000.0], "m")) == pytest.approx(
        [1.0, 2.0]
    )
    assert lengths_to_km([1, ureg.Quantity(2000, "m")]) == pytest.approx([1.0, 2.0])
    assert lengths_to_km(3) == [3.0]


@pytest.mark.parametrize("unit", ["rad", "degree", "dimensionless", "s"])
def test_quantities_that_are_not_lengths_are_refused(unit):
    with pytest.raises(ValueError, match="legacy_radians_to_km"):
        length_to_km(ureg.Quantity(0.0003, unit))
    with pytest.raises(ValueError, match="not a length"):
        create_parameters(
            sigma=[ureg.Quantity(0.0003, unit)], n_steps=3, time_step="1d"
        )


def test_wrong_type_is_refused():
    with pytest.raises(TypeError, match="number"):
        length_to_km("25")


@pytest.mark.parametrize("value", [0.0, -5.0, float("nan"), float("inf")])
def test_values_that_are_not_finite_and_positive_are_refused(value):
    with pytest.raises(ValueError, match="finite positive"):
        length_to_km(value)
    with pytest.raises(ValueError, match="finite positive"):
        length_to_km(ureg.Quantity(value, "km"))


@pytest.mark.parametrize("value", [0.0003, 1e-5, 0.004, 0.03, 0.0999])
def test_a_bare_number_that_looks_like_radians_is_refused(value):
    with pytest.raises(ValueError, match="radians") as err:
        length_to_km(value)
    assert "ureg.Quantity(50, 'm')" in str(err.value)
    assert "legacy_radians_to_km" in str(err.value)
    with pytest.raises(ValueError, match="radians"):
        create_parameters(sigma=[value], n_steps=3)
    with pytest.raises(ValueError, match="radians"):
        hand_test_parameter(emission=xr.Dataset(), sigma_tested=[value])


@pytest.mark.parametrize(
    "value",
    [SMALL_SIGMA_KM, 0.6371, 25.0, ureg.Quantity(1, "m"), ureg.Quantity(1, "mm")],
)
def test_plausible_values_and_any_length_quantity_pass(value):
    assert length_to_km(value) > 0


def _every_entry(emission_cells):
    """Each place where a sigma enters without a helper: name, call(sigma)."""
    info = HealpixInfo(level=LEVEL, indexing_scheme="nested", ellipsoid="WGS84")
    ids = emission_cells
    yield (
        "Gaussian1DHealpix",
        lambda s: prediction.Gaussian1DHealpix(
            cell_ids=ids, grid_info=info, sigma=s, ellipsoid="WGS84"
        ),
    )
    yield (
        "GaussianHealpixAnalyse",
        lambda s: prediction.GaussianHealpixAnalyse(
            cell_ids=ids, grid_info=info, sigma=s
        ),
    )
    yield (
        "LargeGaussianHealpixAnalyse",
        lambda s: prediction.LargeGaussianHealpixAnalyse(
            cell_ids=ids, grid_info=info, sigma=s
        ),
    )
    yield (
        "UpDownGaussian1DHealpix",
        lambda s: prediction.UpDownGaussian1DHealpix(
            cell_ids=ids, grid_info=info, sigma=s, ellipsoid="WGS84"
        ),
    )
    yield (
        "FFTGaussian1DHealpix",
        lambda s: prediction.FFTGaussian1DHealpix(
            cell_ids=xr.DataArray(ids, dims="cells", attrs={"ellipsoid": "WGS84"}),
            grid_info=info,
            sigma=s,
            ellipsoid="WGS84",
        ),
    )
    yield (
        "build_transitions",
        lambda s: decode.build_transitions(
            np.arange(12 * 4**2, dtype=np.uint64), 2, [s]
        ),
    )
    yield (
        "EagerEstimator",
        lambda s: EagerEstimator(predictor_factory=lambda sigma: None, sigma=[s]),
    )
    yield (
        "CachedEstimator",
        lambda s: CachedEstimator(predictor_factory=lambda sigma: None, sigma=s),
    )


@pytest.mark.parametrize("which", range(8))
def test_every_entry_of_sigma_refuses_a_radians_sized_number(cells, which):
    name, build = list(_every_entry(cells))[which]
    with pytest.raises(ValueError, match="radians"):
        build(0.0003)
    with pytest.raises(ValueError, match="finite positive"):
        build(-3.0)


def test_viterbi_refuses_a_radians_sized_sigma():
    level = 2
    n = 12 * 4**level
    emission = xr.Dataset(
        {
            "pdf": (("time", "cells"), np.ones((2, n))),
            "initial": ("cells", np.eye(n)[5]),
            "mask": ("cells", np.ones(n, dtype=bool)),
            "predictor_index": ("time", np.zeros(2, dtype=np.int32)),
        },
        coords={
            "cell_ids": ("cells", np.arange(n, dtype=np.uint64)),
            "time": np.arange(2),
        },
    )
    with pytest.raises(ValueError, match="radians"):
        decode.viterbi_healpix(emission, [0.003], level=level, ellipsoid="WGS84")


def test_pint_lengths_are_accepted_by_the_predictors_and_the_estimators(cells):
    expected = 3 * CELL * R_KM
    for name, build in _every_entry(cells):
        if name in ("LargeGaussianHealpixAnalyse", "UpDownGaussian1DHealpix"):
            continue  # same boundary, slow to build twice
        if name == "build_transitions":
            build(ureg.Quantity(50000, "m"))
        elif name == "EagerEstimator":
            assert build(ureg.Quantity(5000, "m")).sigma == [5.0]
        elif name == "CachedEstimator":
            assert build(ureg.Quantity(5000, "m")).sigma == 5.0
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                predictor = build(ureg.Quantity(expected * 1000, "m"))
            assert predictor.sigma == pytest.approx(expected)
            assert type(predictor.sigma) is not type(ureg.Quantity(1, "km"))


def test_a_small_length_given_as_pint_is_accepted_by_a_predictor(cells):
    info = HealpixInfo(level=LEVEL, indexing_scheme="nested", ellipsoid="WGS84")
    predictor = prediction.GaussianHealpixAnalyse(
        cell_ids=cells, grid_info=info, sigma=ureg.Quantity(50, "m")
    )
    assert predictor.sigma == pytest.approx(0.05)


def test_time_step_forms():
    assert time_step_to_seconds(3600) == 3600.0
    assert time_step_to_seconds(pd.Timedelta("1D")) == 86400.0
    assert time_step_to_seconds(np.timedelta64(6, "h")) == 21600.0
    assert time_step_to_seconds("PT1H") == 3600.0
    assert time_step_to_seconds(ureg.Quantity(2, "h")) == 7200.0
    with pytest.raises(ValueError):
        time_step_to_seconds(0)


def test_sigma_per_day_follows_the_square_root_of_time():
    # a 6-hour step: sigma_day = sigma_step * sqrt(4)
    assert sigma_km_per_day([10.0], 6 * 3600) == pytest.approx([20.0])
    keys = unit_keys([10.0], pd.Timedelta("6h"))
    assert keys == {
        "sigma_units": "km",
        "time_step_seconds": 21600.0,
        "sigma_km_per_day": pytest.approx([20.0]),
    }
    assert unit_keys([10.0]) == {"sigma_units": "km"}


def test_create_parameters_carries_the_unit_and_the_time_step():
    params = create_parameters(
        sigma=[ureg.Quantity(12, "km"), 30],
        n_steps=2,
        single_behav=False,
        sigma_indices=[[0], [1]],
        time_step="1D",
    )
    assert params["sigma"] == [12.0, 30.0]
    assert params["sigma_units"] == "km"
    assert params["time_step_seconds"] == 86400.0
    assert params["sigma_km_per_day"] == pytest.approx([12.0, 30.0])
    assert json.loads(json.dumps(params))["sigma_units"] == "km"


# --- parameters of earlier versions -------------------------------------------------


def _old_parameters(sigma_rad, max_sigma_rad=0.01):
    return {
        "sigma": sigma_rad,
        "sigma_indices": [[0, 1, 2]],
        "predictor_factory": {
            "class": "FFTGaussian1DHealpix",
            "kwargs": {"truncate": "5.0", "max_sigma": str(max_sigma_rad)},
        },
    }


def test_old_parameters_are_converted_with_a_warning():
    with pytest.warns(SigmaUnitsWarning, match="radians") as record:
        params = parameters_in_km(_old_parameters([0.0003, 0.002]), "WGS84")

    assert "no sigma_units" in str(record[0].message)
    np.testing.assert_allclose(
        params["sigma"], np.array([0.0003, 0.002]) * R_KM, rtol=1e-9
    )
    assert float(params["predictor_factory"]["kwargs"]["max_sigma"]) == pytest.approx(
        0.01 * R_KM, rel=1e-9
    )
    assert params["sigma_units"] == "km"
    assert params["sigma_converted_from"] == "rad"
    assert legacy_radians_to_km(0.0003, "WGS84") == pytest.approx(0.0003 * R_KM)
    assert legacy_km_to_radians(0.0003 * R_KM, "WGS84") == pytest.approx(0.0003)


def test_new_parameters_are_not_converted_and_unknown_units_are_refused():
    new = _old_parameters([25.0]) | {"sigma_units": "km"}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        params = parameters_in_km(new, "WGS84", time_step="1D")
    assert params["sigma"] == [25.0]
    assert params["sigma_km_per_day"] == pytest.approx([25.0])
    assert "sigma_converted_from" not in params

    with pytest.raises(ValueError, match="sigma_units='rad'"):
        parameters_in_km(_old_parameters([0.1]) | {"sigma_units": "rad"}, "WGS84")


def test_stored_km_are_trusted_even_when_small():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        params = parameters_in_km(
            _old_parameters([0.0003]) | {"sigma_units": "km"}, "WGS84"
        )
    assert params["sigma"] == [0.0003]
    # and a predictor accepts them (they are marked as checked)
    info = HealpixInfo(level=LEVEL, indexing_scheme="nested", ellipsoid="WGS84")
    centre = hgn.lonlat_to_healpix(
        np.array([10.0]), np.array([45.0]), LEVEL, ellipsoid="WGS84"
    )
    predictor = prediction.GaussianHealpixAnalyse(
        cell_ids=np.asarray(centre, dtype=np.uint64),
        grid_info=info,
        sigma=params["sigma"][0],
    )
    assert predictor.sigma == 0.0003


def test_sigma_km_per_day_is_derived_and_checked_on_reading():
    stored = _old_parameters([25.0]) | {
        "sigma_units": "km",
        "time_step_seconds": 21600.0,
        "sigma_km_per_day": [50.0],
    }
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        params = parameters_in_km(stored, "WGS84")
    assert params["sigma_km_per_day"] == pytest.approx([50.0])

    wrong = stored | {"sigma_km_per_day": [99.0]}
    with pytest.warns(SigmaUnitsWarning, match="derived"):
        params = parameters_in_km(wrong, "WGS84")
    assert params["sigma_km_per_day"] == pytest.approx([50.0])


def test_the_time_step_of_the_emission_wins_over_the_stored_one():
    stored = _old_parameters([25.0]) | {
        "sigma_units": "km",
        "time_step_seconds": 86400.0,
        "sigma_km_per_day": [25.0],
    }
    with pytest.warns(SigmaUnitsWarning, match="time step"):
        params = parameters_in_km(stored, "WGS84", time_step=21600.0)
    assert params["time_step_seconds"] == 21600.0
    assert params["sigma_km_per_day"] == pytest.approx([50.0])


def test_states_sigma_of_an_older_store_is_converted_by_the_readers():
    from pangeo_fish.helpers import _states_sigma_in_km

    old = xr.Dataset({"sigma": ("time", [0.002])})
    with pytest.warns(SigmaUnitsWarning, match="radians"):
        converted = _states_sigma_in_km(old)
    assert converted["sigma"].attrs["units"] == "km"
    assert converted["sigma"].values[0] == pytest.approx(0.002 * R_KM, rel=1e-3)

    new = xr.Dataset({"sigma": ("time", [3.0], {"units": "km"})})
    assert _states_sigma_in_km(new) is new
    assert _states_sigma_in_km(xr.Dataset()).sizes == {}


def test_transition_table_keeps_only_entries_within_the_truncation_radius():
    """Documents the present behaviour of the table. The candidate disk is not
    guaranteed to hold every cell within the radius (near base-face boundaries it
    misses some: issue #342), so nothing here asserts completeness."""
    level = 6
    centre = hgn.lonlat_to_healpix(np.array([-5.0]), np.array([48.5]), level)
    disk = np.asarray(hgn.kth_neighbourhood(centre, level, 4)).ravel()
    cell_ids = np.unique(disk[disk >= 0]).astype(np.uint64)
    sigma_km = 8.0

    neighbours, log_t = decode.build_transitions(
        cell_ids, level, [sigma_km], truncate=4.0, ellipsoid="WGS84"
    )

    for i in range(0, cell_ids.size, 7):
        kept = np.isfinite(log_t[0][i])
        metres = hgn.geodesic_distances(
            np.full(kept.sum(), cell_ids[i]),
            cell_ids[neighbours[0][i][kept]],
            level,
            ellipsoid="WGS84",
        )
        assert np.all(metres <= 4.0 * sigma_km * 1000 * (1 + 1e-9))
        assert kept.any()


@pytest.fixture
def emission(cells):
    n = cells.size
    ds = xr.Dataset(
        coords={
            "cell_ids": ("cells", cells.astype("int64")),
            "time": ("time", pd.date_range("2022-06-13", periods=3, freq="1D")),
        },
        data_vars={
            "pdf": (("time", "cells"), np.full((3, n), 1.0 / n)),
            "initial": ("cells", np.full(n, 1.0 / n)),
            "mask": ("cells", np.ones(n, dtype=bool)),
        },
    )
    ds["cell_ids"].attrs.update(
        {"level": LEVEL, "indexing_scheme": "nested", "ellipsoid": "WGS84"}
    )
    lon, lat = hgn.healpix_to_lonlat(cells, LEVEL, ellipsoid="WGS84")
    return ds.assign_coords(
        latitude=("cells", lat, {"standard_name": "latitude"}),
        longitude=("cells", lon, {"standard_name": "longitude"}),
    )


@pytest.mark.filterwarnings("ignore:A .predictor_index. entry:RuntimeWarning")
def test_parameters_json_of_an_earlier_version_is_read_as_radians(emission, tmp_path):
    (tmp_path / "parameters.json").write_text(
        json.dumps(_old_parameters([3 * CELL]) | {"comment": "old"})
    )

    with pytest.warns(SigmaUnitsWarning, match="radians"):
        estimator, _, params = _build_estimator(emission, str(tmp_path), None)

    assert estimator.sigma == pytest.approx([3 * CELL * R_KM], rel=1e-9)
    assert params["sigma_units"] == "km"
    assert params["time_step_seconds"] == 86400.0
    assert params["sigma_km_per_day"] == pytest.approx([3 * CELL * R_KM], rel=1e-9)


@pytest.mark.filterwarnings("ignore:A .predictor_index. entry:RuntimeWarning")
def test_run_store_run_of_an_earlier_version_is_read_as_radians(emission, tmp_path):
    run = runstore.run_path(tmp_path / "p.zarr", "T", "old")
    runstore.write_step(emission, run, "combined")
    runstore.write_parameters(run, _old_parameters([3 * CELL]))

    with pytest.warns(SigmaUnitsWarning, match="radians"):
        estimator, _, _ = _build_estimator(emission, run, None)

    assert estimator.sigma == pytest.approx([3 * CELL * R_KM], rel=1e-9)
    # the files are not changed
    assert "sigma_units" not in runstore.read_parameters(run)


@pytest.mark.filterwarnings("ignore:A .predictor_index. entry:RuntimeWarning")
def test_states_carry_the_unit(emission, tmp_path):
    run = runstore.run_path(tmp_path / "p.zarr", "T", "new")
    ds = emission.assign(predictor_index=("time", np.array([0, 1, 1], np.int32)))
    runstore.write_step(ds, run, "combined")
    params = create_parameters(
        sigma=[30.0, 40.0],
        predictor_indices=[0, 1, 1],
        time_step="1D",
        class_name="GaussianHealpixAnalyse",
        target_root=run,
        save_parameters=True,
    )
    assert params["sigma_units"] == "km"

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        states = compute_states(
            ds=ds, target_root=run, chunks={"time": 1, "cells": -1}, save=False
        )

    assert states["sigma"].attrs["units"] == "km"
    assert states.attrs["sigma_units"] == "km"
    np.testing.assert_allclose(states["sigma"].values, [30.0, 40.0, 40.0])


def test_sigma_variable_of_an_older_store_is_read_as_radians():
    old = xr.Dataset({"sigma": ("time", [0.002, 0.004])})
    with pytest.warns(SigmaUnitsWarning, match="radians"):
        converted = sigma_variable_in_km(old, "WGS84")
    np.testing.assert_allclose(converted.values, [0.002 * R_KM, 0.004 * R_KM])
    assert converted.attrs["units"] == "km"

    new = xr.Dataset({"sigma": ("time", [3.0], {"units": "km"})})
    assert sigma_variable_in_km(new).equals(new["sigma"])


def test_hand_test_parameter_stores_km_and_the_time_step(emission, tmp_path):
    source = emission.assign(predictor_index=("time", np.zeros(3, np.int32)))
    source.to_zarr(tmp_path / "combined.zarr", mode="w", zarr_format=2)

    params = hand_test_parameter(
        target_root=str(tmp_path),
        saving_root="/manual",
        sigma_tested=[ureg.Quantity(190, "km")],
        default_chunk_dims={"time": 1, "cells": -1},
    )

    assert params["sigma"] == [190.0]
    assert params["sigma_units"] == "km"
    assert params["time_step_seconds"] == 86400.0
    stored = runstore.read_parameters(f"{tmp_path}__manual")
    assert stored["sigma_km_per_day"] == pytest.approx([190.0])


def test_the_recommended_legacy_conversion_can_be_passed_on_whatever_its_size():
    small = legacy_radians_to_km(1e-5, "WGS84")  # 0.0637 km
    assert small < 0.1
    params = create_parameters(sigma=[small], n_steps=3)
    assert params["sigma"] == [pytest.approx(1e-5 * R_KM)]
    assert length_to_km(small) == small
    # arrays stay arrays
    assert np.shape(legacy_radians_to_km(np.array([1e-5, 2e-5]), "WGS84")) == (2,)
