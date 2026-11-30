import pytest

from pangeo_fish.dggs import (
    DEFAULT_ELLIPSOID,
    MissingEllipsoidWarning,
    canonical_ellipsoid,
    resolve_ellipsoid,
)

WGS84 = {
    "name": "WGS84",
    "semimajor_axis": 6378137.0,
    "inverse_flattening": 298.257223563,
}


@pytest.mark.parametrize(
    "ellipsoid, expected",
    [
        ("WGS84", "WGS84"),
        ("wgs84", "WGS84"),
        ("sphere", "sphere"),
        (WGS84, "WGS84"),
        ({k: v for k, v in WGS84.items() if k != "name"}, "WGS84"),
        (
            {
                "name": "WGS84",
                "semi_major_axis": 6378137.0,
                "inverse_flattening": 298.257223563,
            },
            "WGS84",
        ),
        ({"name": "sphere", "radius": 6370997.0}, "sphere"),
    ],
)
def test_canonical_ellipsoid_of_known_bodies(ellipsoid, expected):
    assert canonical_ellipsoid(ellipsoid) == expected


def test_canonical_ellipsoid_keeps_the_parameters_of_another_body():
    custom = {"semimajor_axis": 6378000.0, "inverse_flattening": 300.0}

    assert canonical_ellipsoid(custom) == custom


def test_canonical_ellipsoid_accepts_an_object_with_to_dict():
    class Resolved:
        def to_dict(self):
            return dict(WGS84)

    assert canonical_ellipsoid(Resolved()) == "WGS84"


@pytest.mark.parametrize("ellipsoid", ["no-such-ellipsoid", {}, 3])
def test_canonical_ellipsoid_refuses_what_it_cannot_read(ellipsoid):
    with pytest.raises((ValueError, TypeError)):
        canonical_ellipsoid(ellipsoid)


@pytest.mark.parametrize(
    "ellipsoid, expected",
    [
        ("WGS84", True),
        ("wgs84", True),
        (WGS84, True),
        ("sphere", False),
        ({"name": "sphere", "radius": 6370997.0}, False),
        ("no-such-ellipsoid", False),
    ],
)
def test_wgs84_only_predictors_read_the_ellipsoid_of_xdggs_0_7(ellipsoid, expected):
    from pangeo_fish.hmm.prediction import _is_wgs84

    assert _is_wgs84(ellipsoid) is expected


def test_the_default_ellipsoid_is_wgs84():
    assert DEFAULT_ELLIPSOID == "WGS84"


@pytest.mark.parametrize("function", [canonical_ellipsoid, resolve_ellipsoid])
def test_a_missing_ellipsoid_gives_the_default_and_warns(function):
    with pytest.warns(MissingEllipsoidWarning, match="not recorded"):
        assert function(None) == DEFAULT_ELLIPSOID


@pytest.mark.parametrize("ellipsoid", ["sphere", "wgs84", WGS84])
def test_a_recorded_ellipsoid_does_not_warn(ellipsoid, recwarn):
    assert resolve_ellipsoid(ellipsoid) == canonical_ellipsoid(ellipsoid)
    assert not [w for w in recwarn if issubclass(w.category, MissingEllipsoidWarning)]
