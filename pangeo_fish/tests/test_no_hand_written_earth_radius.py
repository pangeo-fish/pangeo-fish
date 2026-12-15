"""Distances are geodesic on the ellipsoid of the grid: no hand-written Earth radius."""

import ast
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


def test_haversine_distance_is_a_deprecated_wrapper():
    with pytest.warns(FutureWarning, match="geodesic_distance"):
        km = utils.haversine_distance(3.0, 3.5, 60.0, 60.5)
    expected = pyproj.Geod(ellps="WGS84").inv(3.0, 60.0, 3.5, 60.5)[2] / 1000
    assert km == pytest.approx(expected, rel=1e-12)


def test_haversine_distance_with_radius_is_a_great_circle_on_that_sphere():
    """Callers that pass ``radius`` keep their numbers (closed-form haversine)."""
    lon1, lon2, lat1, lat2 = 3.0, 3.5, 60.0, 60.5
    for radius in (6371.0, 1000.0):
        with pytest.warns(FutureWarning):
            km = utils.haversine_distance(lon1, lon2, lat1, lat2, radius=radius)
        p1, p2, l1, l2 = map(np.radians, (lon1, lon2, lat1, lat2))
        a = (
            np.sin((l2 - l1) / 2) ** 2
            + np.cos(l1) * np.cos(l2) * np.sin((p2 - p1) / 2) ** 2
        )
        assert km == pytest.approx(radius * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a)))


@pytest.mark.parametrize("lat_centre", [0.0, 60.0])
def test_fill_dense_cluster_matches_brute_force(lat_centre):
    """Thousands of candidates within the limit of each target: same nearest source."""
    rng = np.random.default_rng(3)
    geod = pyproj.Geod(ellps="WGS84")
    n_src, n_tgt, limit = 3000, 400, 2.0
    lon_s = 3 + rng.uniform(0, 0.05, n_src)
    lat_s = lat_centre + rng.uniform(0, 0.05, n_src)
    # targets inside the cluster and around it, some beyond the limit
    lon_t = 3 + rng.uniform(-0.05, 0.1, n_tgt)
    lat_t = lat_centre + rng.uniform(-0.05, 0.1, n_tgt)
    got = _nearest_within_km(lon_s, lat_s, lon_t, lat_t, limit, "WGS84")
    _, _, d = geod.inv(
        np.repeat(lon_t, n_src),
        np.repeat(lat_t, n_src),
        np.tile(lon_s, n_tgt),
        np.tile(lat_s, n_tgt),
    )
    d = d.reshape(n_tgt, n_src)
    best = d.min(axis=1)
    np.testing.assert_array_equal(got >= 0, best <= limit * 1000)
    assert (got >= 0).any() and (got < 0).any()
    found = got >= 0
    chosen = d[np.flatnonzero(found), got[found]]
    np.testing.assert_allclose(chosen, best[found], rtol=1e-12)


def test_fill_regular_grid_ties():
    """Equidistant sources (a regular grid) and a source set smaller than k."""
    lon, lat = np.meshgrid(np.arange(0, 0.1, 0.01), np.arange(60, 60.1, 0.01))
    got = _nearest_within_km(
        lon.ravel(), lat.ravel(), lon.ravel() + 0.005, lat.ravel() + 0.005, 5.0, "WGS84"
    )
    assert (got >= 0).all()
    assert _nearest_within_km(
        [3.0], [60.0], [3.0, 4.0], [60.0, 60.0], 5.0, "WGS84"
    ).tolist() == [0, -1]
    assert _nearest_within_km([], [], [3.0], [60.0], 5.0, "WGS84").tolist() == [-1]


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
        # pandas 2.3 with numpy >= 2.5 warns on every pd.Timedelta("1D")
        warnings.filterwarnings(
            "ignore", message="The 'generic' unit for NumPy timedelta"
        )
        far = helpers._find_time_intervals(df, pd.Timedelta("1D"), 9.99)
        near = helpers._find_time_intervals(df, pd.Timedelta("1D"), 10.01)
    assert len(far) > len(near)
    assert len(helpers._find_time_intervals(df, pd.Timedelta("1D"), 10.03)) == len(near)


# --- no hand-written Earth radius in the library --------------------------------

PACKAGE = Path(pangeo_fish.__file__).parent


def _is_earth_number(value):
    """Radius of the Earth (km or m, with the 1e-2/1e-4 forms used as defaults) or a
    kilometres-per-degree constant."""
    value = abs(float(value))
    if not np.isfinite(value) or value == 0:
        return False
    mantissa = value / 10 ** np.floor(np.log10(value))
    if 6.35 <= mantissa < 6.40:  # 6350-6400 km: 6371, 0.6371, 63.71, 6.378e6, ...
        return True
    return 110.5 <= value <= 111.7 or 110_500 <= value <= 111_700  # km or m / degree


def earth_numbers(source):
    """``[(key, value, line)]`` for the numeric literals of ``source`` that look like an
    Earth radius; ``key`` is the enclosing class/function names plus the name the
    value is assigned to, e.g. ``"DemoConfig.initial_std_km"``."""
    found = []

    def visit(node, scope):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            scope = scope + [node.name]
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names = [
                t.id if isinstance(t, ast.Name) else getattr(t, "attr", None)
                for t in targets
            ]
            scope = scope + [n for n in names[:1] if n]
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, (int, float))
            and not isinstance(node.value, bool)
            and _is_earth_number(node.value)
        ):
            found.append((".".join(scope) or "<module>", node.value, node.lineno))
        for child in ast.iter_child_nodes(node):
            visit(child, scope)

    visit(ast.parse(source), [])
    return found


@pytest.mark.parametrize(
    "source",
    [
        "R = 6_371_000",
        "R = 6.378e6",
        "R = 6370.0",
        "def f(radius=6371.0): ...",
        "k = 111.19",
        "x = 111_000.0",
        "sigma = 0.6371",
        "sigma = 63.71",
        "b = 6356752.3",
    ],
)
def test_scanner_catches_earth_numbers(source):
    assert earth_numbers(source)


@pytest.mark.parametrize(
    "source",
    [
        "a = 263710",
        "a = 163.71",
        "a = 64",
        "a = 6400",
        "a = 6.4e6",
        "a = 111.8",
        "a = 0",
    ],
)
def test_scanner_ignores_other_numbers(source):
    assert not earth_numbers(source)


def test_scanner_keys():
    source = "class C:\n    x: float = 0.6371\n\ndef f(r=6371.0):\n    return 1\n\nK = 63.71\n"
    assert [k for k, _, _ in earth_numbers(source)] == ["C.x", "f", "K"]


#: Documented legacy constants, not distance computations: the movement scale sigma
#: is defined for the authalic sphere of WGS84 (6371.007 km), so that 1e-4 rad is
#: 0.6371 km (see pangeo_fish/hmm/legacy_radians.py). Keyed by (file relative to the
#: package, enclosing class/function and name). Entries may only be removed, never
#: added, without a decision of the maintainer; a stale entry fails the test.
ALLOWED = {
    ("sigma.py", "DEFAULT_SIGMA_MIN_KM"),
    ("helpers.py", "_FINAL_MAX_SIGMA_KM"),
    ("demo.py", "DemoConfig.initial_std_km"),
    ("demo.py", "DemoConfig.recapture_std_km"),
    ("demo.py", "DemoConfig.tolerance_km"),
}


def test_no_hand_written_earth_radius_literal():
    hits = {}
    for path in sorted(PACKAGE.rglob("*.py")):
        rel = path.relative_to(PACKAGE)
        if "tests" in rel.parts:
            continue
        for key, value, line in earth_numbers(path.read_text()):
            hits.setdefault((rel.as_posix(), key), []).append((value, line))
    unexpected = {k: v for k, v in hits.items() if k not in ALLOWED}
    assert not unexpected, (
        "hand-written Earth radius in library code: take distances from the ellipsoid"
        " of the grid (healpix_geo.nested.geodesic_distances or"
        " pangeo_fish.utils.geodesic_distance), not from a literal: "
        f"{unexpected}"
    )
    stale = ALLOWED - set(hits)
    assert not stale, f"allow-list entries that no longer match a literal: {stale}"
