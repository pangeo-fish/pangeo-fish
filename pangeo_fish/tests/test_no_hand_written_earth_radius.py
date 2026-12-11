"""Distances are geodesic on the ellipsoid of the grid: no hand-written Earth radius."""

import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyproj
import pytest

import pangeo_fish
from pangeo_fish import helpers, utils
from pangeo_fish.tide_healpix import _nearest_within_km

# (lat of the target, azimuth of the sources) where a sphere and an ellipsoid disagree
# by 0.2-0.6 % on the length of a geodesic: along a meridian at the equator the
# ellipsoid is shorter than a sphere of 6371 km, at 60 and 75 degrees it is longer.
CASES = [(0.0, 0.0), (0.0, 90.0), (60.0, 0.0), (60.0, 90.0), (75.0, 45.0)]
FILL_KM = 100.0


def _old_sphere_distance_km(lon1, lat1, lon2, lat2):
    """The removed formula: great circle on a sphere of 6371 km (reference only)."""
    lo1, la1, lo2, la2 = map(np.radians, (lon1, lat1, lon2, lat2))
    a = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * (
        np.sin((lo2 - lo1) / 2) ** 2
    )
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


@pytest.mark.parametrize("ellipsoid", ["WGS84", "sphere"])
@pytest.mark.parametrize("lat0, azimuth", CASES)
def test_fill_threshold_is_geodesic(ellipsoid, lat0, azimuth):
    params = utils.ellipsoid_params(ellipsoid)
    if "radius" in params:
        geod = pyproj.Geod(a=params["radius"], f=0)
    else:
        geod = pyproj.Geod(ellps="WGS84")
    lon0 = 3.0
    # sources at known geodesic distances: just inside and just outside the threshold,
    # the closest one in the opposite direction
    inside = geod.fwd(lon0, lat0, azimuth, 0.997 * FILL_KM * 1000)[:2]
    outside = geod.fwd(lon0, lat0, azimuth + 180, 1.003 * FILL_KM * 1000)[:2]
    far = geod.fwd(lon0, lat0, azimuth + 90, 2.5 * FILL_KM * 1000)[:2]
    lon_s = np.array([outside[0], far[0], inside[0]])
    lat_s = np.array([outside[1], far[1], inside[1]])

    got = _nearest_within_km(lon_s, lat_s, [lon0], [lat0], FILL_KM, ellipsoid)
    assert got.tolist() == [2]
    # nothing within the threshold: not filled
    got = _nearest_within_km(lon_s[:2], lat_s[:2], [lon0], [lat0], FILL_KM, ellipsoid)
    assert got.tolist() == [-1]
    # a closer point is preferred to a farther one inside the threshold
    near = geod.fwd(lon0, lat0, azimuth + 45, 0.5 * FILL_KM * 1000)[:2]
    got = _nearest_within_km(
        np.r_[lon_s, near[0]], np.r_[lat_s, near[1]], [lon0], [lat0], FILL_KM, ellipsoid
    )
    assert got.tolist() == [3]


def test_old_sphere_formula_misclassifies_these_points():
    """Where the old code fell on the wrong side: why the distance must be geodesic."""
    geod = pyproj.Geod(ellps="WGS84")
    wrong = []
    for lat0, azimuth in CASES:
        for factor in (0.997, 1.003):
            lon, lat = geod.fwd(3.0, lat0, azimuth, factor * FILL_KM * 1000)[:2]
            old = _old_sphere_distance_km(3.0, lat0, lon, lat)
            new = utils.geodesic_distance(3.0, lat0, lon, lat, "WGS84") / 1000
            assert new == pytest.approx(factor * FILL_KM, rel=1e-9)
            # the two differ by 0.1-0.6 %
            assert abs(old / new - 1) < 0.007
            wrong.append((old <= FILL_KM) != (new <= FILL_KM))
    assert any(wrong)


def test_fill_many_targets_matches_brute_force():
    rng = np.random.default_rng(0)
    geod = pyproj.Geod(ellps="WGS84")
    for lat_centre in (0.0, 70.0):
        lon_s = 3 + rng.uniform(-1, 1, 200)
        lat_s = lat_centre + rng.uniform(-1, 1, 200)
        lon_t = 3 + rng.uniform(-1, 1, 300)
        lat_t = lat_centre + rng.uniform(-1, 1, 300)
        got = _nearest_within_km(lon_s, lat_s, lon_t, lat_t, 8.0, "WGS84")
        _, _, d = geod.inv(
            np.repeat(lon_t, 200),
            np.repeat(lat_t, 200),
            np.tile(lon_s, 300),
            np.tile(lat_s, 300),
        )
        d = d.reshape(300, 200)
        expected = np.where(d.min(axis=1) <= 8000.0, d.argmin(axis=1), -1)
        np.testing.assert_array_equal(got, expected)
        assert (expected >= 0).any() and (expected < 0).any()


def test_geodesic_distance_matches_pyproj():
    geod = pyproj.Geod(ellps="WGS84")
    lon1, lat1 = np.array([0.0, 3.0, -170.0]), np.array([0.0, 60.0, 10.0])
    lon2, lat2 = np.array([1.0, 3.5, 170.0]), np.array([1.0, 60.5, -10.0])
    got = utils.geodesic_distance(lon1, lat1, lon2, lat2, "WGS84")
    np.testing.assert_allclose(got, geod.inv(lon1, lat1, lon2, lat2)[2], rtol=1e-12)
    assert isinstance(utils.geodesic_distance(0, 0, 1, 1, "WGS84"), float)


def test_haversine_distance_is_a_deprecated_geodesic_wrapper():
    with pytest.warns(DeprecationWarning, match="geodesic_distance"):
        km = utils.haversine_distance(3.0, 3.5, 60.0, 60.5)
    expected = pyproj.Geod(ellps="WGS84").inv(3.0, 60.0, 3.5, 60.5)[2] / 1000
    assert km == pytest.approx(expected, rel=1e-12)
    with pytest.warns(DeprecationWarning, match="radius is ignored"):
        utils.haversine_distance(3.0, 3.5, 60.0, 60.5, radius=1.0)


def test_find_time_intervals_uses_geodesic_distance():
    geod = pyproj.Geod(ellps="WGS84")
    lon1, lat1 = 3.0, 0.0
    lon2, lat2 = geod.fwd(lon1, lat1, 0.0, 10_000.0)[:2]  # 10 km along a meridian
    index = pd.to_datetime(["2020-01-01 00:00", "2020-01-01 00:10"])
    df = pd.DataFrame(
        {"id": 1, "longitude": [lon1, lon2], "latitude": [lat1, lat2]}, index=index
    )
    # the old sphere gave 10.056 km here, hence "far enough" for a 10.03 km limit
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        far = helpers._find_time_intervals(df, pd.Timedelta("1D"), 9.99)
        near = helpers._find_time_intervals(df, pd.Timedelta("1D"), 10.01)
    assert len(far) > len(near)
    assert len(helpers._find_time_intervals(df, pd.Timedelta("1D"), 10.03)) == len(near)


# --- no hand-written Earth radius in the library --------------------------------

PATTERN = re.compile(r"6371|6378|6356|63\.71\b|6\.371")

#: Documented legacy constants (not distance computations): the sigma scale of the
#: movement model is defined for the authalic radius of WGS84, 6371.007 km, so that
#: 1e-4 rad = 0.6371 km (see pangeo_fish/hmm/legacy_radians.py). Keys are
#: (file relative to the package, text of the line, stripped); each entry may only
#: be removed, never grown, without a decision of the maintainer.
ALLOWED = {
    (
        "sigma.py",
        "#: (1e-4 x 6371.007 km = 0.6371 km): below it no movement can be resolved on the",
    ),
    ("sigma.py", "DEFAULT_SIGMA_MIN_KM = 0.6371"),
    (
        "lengths.py",
        "#: time step, below the lower bound of the search (0.6371 km) and below the size of a",
    ),
    (
        "demo.py",
        '"half a cell, at least 0.6371 km (DEFAULT_SIGMA_MIN_KM) and at most half "',
    ),
    ("demo.py", "initial_std_km: float = 0.6371"),
    ("demo.py", "recapture_std_km: float = 0.6371"),
    ("demo.py", "tolerance_km: float = 0.006371"),
    ("helpers.py", "_FINAL_MAX_SIGMA_KM = 63.71"),
    ("helpers.py", "sigma_min : float or pint.Quantity, default: 0.6371"),
    (
        "helpers.py",
        "forward log-likelihood. The upper bound of sigma is then 63.71 km per",
    ),
    (
        "helpers.py",
        "used (the lower bound is the ``sigma_min`` of ``optimize_pdf``, 0.6371 km by",
    ),
    (
        "hmm/legacy_radians.py",
        "area as the ellipsoid of the grid (6371007.18 m for WGS84).  The conversion is exact",
    ),
    ("utils.py", "6371007.18 m."),
}


def test_no_hand_written_earth_radius_literal():
    root = Path(pangeo_fish.__file__).parent
    found = set()
    for path in sorted(root.rglob("*.py")):
        rel = path.relative_to(root)
        if "tests" in rel.parts:
            continue
        for number, line in enumerate(path.read_text().splitlines(), 1):
            if PATTERN.search(line):
                found.add((rel.as_posix(), line.strip(), number))
    unexpected = sorted((f, n, t) for f, t, n in found if (f, t) not in ALLOWED)
    assert not unexpected, (
        "hand-written Earth radius in library code: take distances from the ellipsoid"
        " of the grid (healpix_geo.nested.geodesic_distances or"
        " pangeo_fish.utils.geodesic_distance), not from a literal: "
        f"{unexpected}"
    )
