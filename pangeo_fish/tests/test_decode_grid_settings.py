import healpix_geo.nested as hgn
import numpy as np
import pandas as pd
import pytest
import xarray as xr
import xdggs  # noqa: F401
from tlz.functoolz import curry
from xdggs.ellipsoid import Ellipsoid

from pangeo_fish.dggs import MissingEllipsoidWarning
from pangeo_fish.hmm import decode
from pangeo_fish.hmm.estimator.eager import EagerEstimator
from pangeo_fish.hmm.legacy_radians import legacy_radians_to_km as sigma_rad_to_km
from pangeo_fish.hmm.prediction import FFTGaussian1DHealpix, UpDownGaussian1DHealpix

level = 6
# km per time step: 0.02 rad on the WGS84 radius
sigma = float(sigma_rad_to_km(0.02, "WGS84"))


def create_emission(ellipsoid, as_attribute=False):
    """Three time steps on a small patch, with one certain cell per step."""
    centre = hgn.lonlat_to_healpix(np.array([-5.0]), np.array([48.5]), level)
    disk = np.asarray(hgn.kth_neighbourhood(centre, level, 3)).ravel()
    cells = np.unique(disk[disk >= 0]).astype(np.uint64)

    path = np.array([2, 3, 4])
    pdf = np.full((3, cells.size), 1e-6)
    pdf[np.arange(3), path] = 1
    initial = np.zeros(cells.size)
    initial[path[0]] = 1

    grid = {"grid_name": "healpix", "level": level, "indexing_scheme": "nested"}
    if ellipsoid is not None and not as_attribute:
        grid["ellipsoid"] = ellipsoid

    emission = xr.Dataset(
        {
            "pdf": (("time", "cells"), pdf),
            "initial": ("cells", initial),
            "mask": ("cells", np.ones(cells.size, dtype=bool)),
            "predictor_index": ("time", np.zeros(3, dtype=np.int32)),
        },
        coords={
            "cell_ids": ("cells", cells),
            "time": pd.date_range("2025-01-01", periods=3),
        },
    ).dggs.decode(grid)
    if ellipsoid is not None and as_attribute:
        emission["cell_ids"].attrs["ellipsoid"] = ellipsoid

    return emission, cells[path]


@pytest.mark.parametrize(
    ["ellipsoid", "as_attribute", "expected"],
    (
        (None, False, "WGS84"),
        ("sphere", False, "sphere"),
        ("WGS84", False, "WGS84"),
        ("WGS84", True, "WGS84"),
    ),
)
def test_viterbi_healpix_uses_the_ellipsoid_of_the_grid(
    ellipsoid, as_attribute, expected
):
    emission, cell_path = create_emission(ellipsoid, as_attribute)

    if ellipsoid is None:
        with pytest.warns(MissingEllipsoidWarning):
            actual = decode.viterbi_healpix(emission, [sigma])
    else:
        actual = decode.viterbi_healpix(emission, [sigma])

    np.testing.assert_array_equal(actual["cell_ids"], cell_path)
    lon, lat = hgn.healpix_to_lonlat(cell_path, level, ellipsoid=expected)
    np.testing.assert_allclose(actual["longitude"], lon)
    np.testing.assert_allclose(actual["latitude"], lat)


def test_viterbi_healpix_positions_differ_between_ellipsoids():
    # guards the test above: the two conventions are about 0.1 degree apart here
    _, cell_path = create_emission("WGS84")
    _, on_ellipsoid = hgn.healpix_to_lonlat(cell_path, level, ellipsoid="WGS84")
    _, on_sphere = hgn.healpix_to_lonlat(cell_path, level, ellipsoid="sphere")

    assert np.all(np.abs(on_ellipsoid - on_sphere) > 0.05)


@pytest.mark.parametrize("name", [None, "custom"])
def test_viterbi_healpix_uses_custom_ellipsoid_parameters(name):
    ellipsoid = Ellipsoid(
        semimajor_axis=6_378_137, inverse_flattening=298.257223563, name=name
    )
    emission, cell_path = create_emission(ellipsoid.to_dict())

    actual = decode.viterbi_healpix(emission, [sigma])

    np.testing.assert_array_equal(actual["cell_ids"], cell_path)
    lon, lat = hgn.healpix_to_lonlat(cell_path, level, ellipsoid=ellipsoid)
    np.testing.assert_allclose(actual["longitude"], lon)
    np.testing.assert_allclose(actual["latitude"], lat)


def test_viterbi_healpix_explicit_ellipsoid_takes_precedence():
    emission, cell_path = create_emission("WGS84")

    actual = decode.viterbi_healpix(emission, [sigma], ellipsoid="sphere")

    _, lat = hgn.healpix_to_lonlat(cell_path, level, ellipsoid="sphere")
    np.testing.assert_allclose(actual["latitude"], lat)


@pytest.mark.parametrize(
    ["factory", "expected"],
    (
        (curry(FFTGaussian1DHealpix), None),
        (curry(FFTGaussian1DHealpix, ellipsoid="WGS84"), "WGS84"),
        (curry(UpDownGaussian1DHealpix, ellipsoid="WGS84"), "WGS84"),
        (lambda sigma: None, None),
    ),
)
def test_viterbi_ellipsoid_from_predictor_factory(factory, expected):
    estimator = EagerEstimator(predictor_factory=factory, sigma=[sigma])

    assert estimator._viterbi_ellipsoid() == expected


def test_decode_uses_four_sigma_with_an_fft_predictor(monkeypatch):
    emission, cell_path = create_emission("WGS84")
    received = {}
    build_transitions = decode.build_transitions_csr

    def record_transitions(cell_ids, level, sigmas, **kwargs):
        received.update(kwargs)
        return build_transitions(cell_ids, level, sigmas, **kwargs)

    monkeypatch.setattr(decode, "build_transitions_csr", record_transitions)
    estimator = EagerEstimator(
        predictor_factory=curry(FFTGaussian1DHealpix, truncate=5, ellipsoid="WGS84"),
        sigma=[sigma],
    )

    trajectory = estimator.decode(emission, mode="viterbi_healpix")

    assert received == {"truncate": 4.0, "ellipsoid": "WGS84"}
    _, lat = hgn.healpix_to_lonlat(cell_path, level, ellipsoid="WGS84")
    np.testing.assert_allclose(trajectory.df.geometry.y, lat)


def test_build_transitions_on_an_ellipsoid_is_close_to_the_sphere():
    emission, _ = create_emission("WGS84")
    cells = emission["cell_ids"].values

    neighbours, weights = decode.build_transitions(
        cells, level, [sigma], truncate=4.0, ellipsoid="WGS84"
    )
    expected_neighbours, expected_weights = decode.build_transitions(
        cells, level, [sigma], truncate=4.0, ellipsoid="sphere"
    )

    # same disks; the distances differ by the flattening only (below 1 %)
    np.testing.assert_array_equal(neighbours[0], expected_neighbours[0])
    inside = np.isfinite(weights[0]) & np.isfinite(expected_weights[0])
    assert inside.any()
    actual, expected = weights[0][inside], expected_weights[0][inside]
    np.testing.assert_allclose(actual, expected, atol=0.1)
