import numpy as np
import pytest
import xarray as xr

pytest.importorskip("healpix_analyse")

import healpix_analyse  # noqa: E402
import healpix_geo.nested  # noqa: E402
import healpix_geo.zuniq  # noqa: E402

from pangeo_fish.dggs import MissingEllipsoidWarning  # noqa: E402
from pangeo_fish.mixed import LeafSet, check_same_leaves, read_leaf_set  # noqa: E402


def make_zuniq():
    """Leaves: level-2 cells 0 and 2 and the four level-3 children of level-2 cell 1."""
    levels = np.array([2, 3, 3, 3, 3, 2], dtype="uint8")
    ids = np.array([0, 4, 5, 6, 7, 2], dtype="uint64")
    return np.sort(healpix_geo.nested.to_zuniq(ids, levels))


def make_ds(**kwargs):
    z = make_zuniq()
    ds = xr.Dataset(
        coords={"zuniq": ("cells", z, {"ellipsoid": "WGS84"})},
    )
    ds["mask"] = ("cells", np.ones(z.size, dtype=bool))
    for name, value in kwargs.items():
        ds[name] = value
    return ds


def test_read_leaf_set():
    ds = make_ds()
    leaves = read_leaf_set(ds)
    assert isinstance(leaves, LeafSet) and len(leaves) == 6
    assert leaves.zuniq.dtype == np.uint64
    nested, depth = healpix_geo.zuniq.to_nested(ds.zuniq.values)
    np.testing.assert_array_equal(leaves.levels, depth)
    np.testing.assert_array_equal(leaves.ids, nested)
    lon, lat = healpix_geo.zuniq.healpix_to_lonlat(ds.zuniq.values, "WGS84")
    np.testing.assert_array_equal(leaves.lon, lon)
    np.testing.assert_array_equal(leaves.lat, lat)
    assert leaves.ellipsoid == "WGS84"
    assert not leaves.blocked.any()
    assert leaves.wet_fraction is None and leaves.contacts is None


def test_mask_wet_fraction_and_contacts():
    z = make_zuniq()
    ds = make_ds()
    ds["mask"] = ("cells", np.array([True, False, True, True, True, True]))
    ds["wet_fraction"] = ("cells", np.linspace(0.2, 1.0, 6))
    ds["water_contact_from"] = ("water_contacts", z[[0, 2]])
    ds["water_contact_to"] = ("water_contacts", z[[1, 3]])
    leaves = read_leaf_set(ds)
    np.testing.assert_array_equal(leaves.blocked, [False, True] + [False] * 4)
    np.testing.assert_array_equal(leaves.wet_fraction, np.linspace(0.2, 1.0, 6))
    np.testing.assert_array_equal(leaves.contacts[0], [0, 2])
    np.testing.assert_array_equal(leaves.contacts[1], [1, 3])


def test_leaf_set_is_accepted_by_the_library_operator():
    leaves = read_leaf_set(make_ds())
    op = healpix_analyse.multiorder_filter_operator(
        leaves.levels, leaves.ids, sigma_m=5.0e5, blocked=leaves.blocked
    )
    assert op.row_offsets.size == len(leaves) + 1


def test_descending_names_first_violation_and_hint():
    ds = make_ds().isel(cells=[0, 2, 1, 3, 4, 5])
    with pytest.raises(ValueError, match=r"strictly ascending: position 2.*sortby"):
        read_leaf_set(ds)


def test_duplicate_names_first_violation():
    ds = make_ds().isel(cells=[0, 1, 1, 2, 3, 4, 5])
    with pytest.raises(ValueError, match=r"duplicated leaf.*positions 1 and 2"):
        read_leaf_set(ds)


def test_zuniq_that_cannot_be_decoded():
    z = make_zuniq().copy()
    z[3] = 2**63 + 2**62  # depth above 29
    ds = make_ds()
    ds = ds.assign_coords(zuniq=("cells", z))
    with pytest.raises(ValueError, match=r"cannot be decoded.*position 3"):
        read_leaf_set(ds)


def test_zuniq_not_integer_empty_or_wrong_dimension():
    ds = make_ds()
    with pytest.raises(ValueError, match="integers"):
        read_leaf_set(ds.assign_coords(zuniq=("cells", ds.zuniq.values.astype(float))))
    with pytest.raises(ValueError, match="empty"):
        read_leaf_set(ds.isel(cells=slice(0, 0)))
    with pytest.raises(ValueError, match="no 'zuniq'"):
        read_leaf_set(xr.Dataset({"mask": ("cells", np.ones(2, bool))}))
    other = ds.rename({"cells": "x"})
    with pytest.raises(ValueError, match="dimension 'cells'"):
        read_leaf_set(other)


@pytest.mark.parametrize("name", ["cell_ids", "cell_level"])
def test_fixed_level_coordinates_are_refused(name):
    ds = make_ds().assign_coords({name: ("cells", np.arange(6))})
    with pytest.raises(ValueError, match=f"{name!r} is present"):
        read_leaf_set(ds)


def test_mask_must_be_bool():
    ds = make_ds()
    ds["mask"] = ("cells", np.ones(6, dtype="int8"))
    with pytest.raises(ValueError, match="mask must be a bool"):
        read_leaf_set(ds)


@pytest.mark.parametrize("bad", [0.0, 1.5, np.nan])
def test_wet_fraction_range(bad):
    ds = make_ds()
    values = np.full(6, 0.5)
    values[2] = bad
    ds["wet_fraction"] = ("cells", values)
    with pytest.raises(
        ValueError, match=r"wet_fraction must be in \(0, 1\]: position 2"
    ):
        read_leaf_set(ds)


def test_contacts_unknown_leaf_and_missing_partner():
    z = make_zuniq()
    ds = make_ds()
    ds["water_contact_from"] = ("water_contacts", np.array([z[0], z[1] + 1]))
    ds["water_contact_to"] = ("water_contacts", z[[1, 2]])
    with pytest.raises(
        ValueError, match=r"water_contact_from has an unknown leaf at position 1"
    ):
        read_leaf_set(ds)
    ds = make_ds()
    ds["water_contact_from"] = ("water_contacts", z[[0]])
    with pytest.raises(ValueError, match="go together"):
        read_leaf_set(ds)


def test_ellipsoid_default_recorded_and_mismatch():
    ds = make_ds()
    ds["zuniq"].attrs["ellipsoid"] = "sphere"
    assert read_leaf_set(ds).ellipsoid == "sphere"
    assert read_leaf_set(ds, ellipsoid="sphere").ellipsoid == "sphere"
    with pytest.raises(ValueError, match="differs from the ellipsoid recorded"):
        read_leaf_set(ds, ellipsoid="WGS84")
    ds["zuniq"].attrs = {}
    with pytest.warns(MissingEllipsoidWarning):
        assert read_leaf_set(ds).ellipsoid == "WGS84"
    assert read_leaf_set(ds, ellipsoid="sphere").ellipsoid == "sphere"
    ds["zuniq"].attrs["ellipsoid"] = "GRS80"
    with pytest.raises(ValueError, match="must be one of"):
        read_leaf_set(ds)


def test_sphere_and_wgs84_centres_differ():
    ds = make_ds()
    wgs = read_leaf_set(ds)
    ds["zuniq"].attrs["ellipsoid"] = "sphere"
    assert not np.array_equal(wgs.lat, read_leaf_set(ds).lat)


def test_check_same_leaves_accepts_equal_terms():
    ds = make_ds()
    check_same_leaves(ds, ds.copy(), read_leaf_set(ds), ds["mask"], ds.zuniq.values)


def test_check_same_leaves_reordered_term():
    ds = make_ds()
    swapped = ds.isel(cells=[1, 0, 2, 3, 4, 5])
    with pytest.raises(
        ValueError, match=r"emission differs from kernel at position 0.*another order"
    ):
        check_same_leaves(ds, swapped, names=("kernel", "emission"))


def test_check_same_leaves_other_set_and_size():
    ds = make_ds()
    other = ds.assign_coords(zuniq=("cells", ds.zuniq.values + np.uint64(2**40)))
    with pytest.raises(ValueError, match="not on the same leaf set"):
        check_same_leaves(ds, other)
    with pytest.raises(ValueError, match="has 5 leaves"):
        check_same_leaves(ds, ds.isel(cells=slice(0, 5)))
    with pytest.raises(ValueError, match="no 'zuniq'"):
        check_same_leaves(ds, xr.DataArray(np.ones(6), dims="cells"))
    with pytest.raises(ValueError, match="labels"):
        check_same_leaves(ds, ds, names=("only",))
