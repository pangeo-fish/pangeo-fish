import numpy as np
import pandas as pd
import pint
import pytest
import xarray as xr
import zarr
from pint_xarray import unit_registry as ureg

from pangeo_fish import helpers
from pangeo_fish.dggs import MissingEllipsoidWarning, canonical_ellipsoid


def _healpix_dataset(level=2, ellipsoid="sphere"):
    nside = 2**level
    cell_ids = np.arange(12 * nside**2, dtype="uint64")
    ds = xr.Dataset(
        {"pdf": (("time", "cells"), np.ones((3, cell_ids.size)))},
        coords={
            "cell_ids": ("cells", cell_ids),
            "time": pd.date_range("2024-01-01", periods=3, freq="1h"),
        },
    )
    ds["cell_ids"].attrs.update(
        grid_name="healpix", level=level, indexing_scheme="nested", ellipsoid=ellipsoid
    )
    return ds


@pytest.mark.parametrize(
    ["ellipsoid", "expected_km"],
    (
        ("sphere", 6370.997),
        ("WGS84", 6378.137),
        ({"radius": 6371000.0}, 6371.0),
        ({"semimajor_axis": 6378137.0, "inverse_flattening": 298.257223563}, 6378.137),
    ),
)
def test_earth_radius_from_ellipsoid(ellipsoid, expected_km):
    radius = helpers.earth_radius_from_ellipsoid(ellipsoid)

    assert radius.units == pint.Unit("km")
    assert radius.magnitude == pytest.approx(expected_km)


def test_earth_radius_from_ellipsoid_unknown():
    with pytest.raises(ValueError):
        helpers.earth_radius_from_ellipsoid({"name": "no-size"})


def test_to_healpix_keeps_ellipsoid():
    decoded = helpers.to_healpix(_healpix_dataset(ellipsoid="WGS84"))

    assert decoded.dggs.grid_info.level == 2
    # xdggs 0.6 keeps the name, xdggs 0.7 resolves it to its parameters
    assert canonical_ellipsoid(decoded.dggs.grid_info.ellipsoid) == "WGS84"
    assert decoded["cell_ids"].attrs["ellipsoid"] == "WGS84"


def test_save_zarr_writes_dggs_attrs(tmp_path):
    ds = helpers.to_healpix(_healpix_dataset(ellipsoid="WGS84"))
    path = str(tmp_path / "pdf")

    helpers._save_zarr(ds, path)

    attrs = dict(zarr.open_group(path + ".zarr", mode="r")["cell_ids"].attrs)
    assert attrs["grid_name"] == "healpix"
    assert attrs["level"] == 2
    assert attrs["indexing_scheme"] == "nested"
    assert attrs["ellipsoid"] == "WGS84"

    reopened = xr.open_zarr(path + ".zarr")
    reread = helpers.to_healpix(reopened).dggs.grid_info.ellipsoid
    assert canonical_ellipsoid(reread) == "WGS84"


def test_save_zarr_without_dggs_index(tmp_path):
    ds = _healpix_dataset(ellipsoid="sphere")
    del ds["cell_ids"].attrs["grid_name"]
    path = str(tmp_path / "pdf")

    helpers._save_zarr(ds, path)

    attrs = dict(zarr.open_group(path + ".zarr", mode="r")["cell_ids"].attrs)
    assert attrs["grid_name"] == "healpix"
    assert attrs["ellipsoid"] == "sphere"


def test_get_max_sigma_is_the_distance_covered_in_a_time_step():
    # one hour per time step: no Earth radius is involved, whatever the ellipsoid
    speed = ureg.Quantity(60, "km / h")
    for ellipsoid in ("sphere", "WGS84"):
        ds = helpers.to_healpix(_healpix_dataset(ellipsoid=ellipsoid))
        assert helpers._get_max_sigma(ds, 1.0, speed) == pytest.approx(60)
        assert helpers._get_max_sigma(ds, 0.5, speed) == pytest.approx(30)
        in_days = ureg.Quantity(24 * 60, "km / day")
        assert helpers._get_max_sigma(ds, 1.0, in_days) == pytest.approx(60)


def test_get_speed_is_the_inverse_of_get_max_sigma():
    ds = helpers.to_healpix(_healpix_dataset(ellipsoid="sphere"))
    speed = ureg.Quantity(60, "km / h")

    sigma = helpers._get_max_sigma(ds, 0.5, speed)

    speed_back = helpers._get_speed(ds, sigma, 0.5)
    assert speed_back.pint.magnitude.item() == pytest.approx(60)
    assert str(speed_back.pint.units) == "kilometer / hour"


def test_with_dggs_attrs_from_index_only():
    ds = helpers.to_healpix(_healpix_dataset(ellipsoid="WGS84"))
    ds["cell_ids"].attrs.clear()

    attrs = helpers._with_dggs_attrs(ds)["cell_ids"].attrs

    assert attrs["level"] == 2
    assert attrs["ellipsoid"] == "WGS84"


def test_compute_acoustic_pdf_writes_dggs_attrs():
    from pangeo_fish.tests.test_acoustic import dummy_grid, dummy_tag

    grid = dummy_grid.__wrapped__().drop_indexes("cell_ids")
    grid["cell_ids"].attrs.update(
        grid_name="healpix", level=1, indexing_scheme="nested", ellipsoid="WGS84"
    )

    acoustic_pdf, _ = helpers.compute_acoustic_pdf(
        emission_ds=grid,
        tag=dummy_tag.__wrapped__(),
        receiver_buffer=ureg.Quantity(1000, "m"),
        chunk_time=1,
    )

    attrs = acoustic_pdf["cell_ids"].attrs
    assert attrs["grid_name"] == "healpix"
    assert attrs["level"] == 1
    assert attrs["indexing_scheme"] == "nested"
    assert attrs["ellipsoid"] == "WGS84"


def test_compute_acoustic_pdf_without_ellipsoid_warns_once():
    import warnings

    from pangeo_fish.tests.test_acoustic import dummy_grid, dummy_tag

    grid = dummy_grid.__wrapped__().drop_indexes("cell_ids")
    grid["cell_ids"].attrs.update(
        grid_name="healpix", level=1, indexing_scheme="nested"
    )

    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        acoustic_pdf, _ = helpers.compute_acoustic_pdf(
            emission_ds=grid,
            tag=dummy_tag.__wrapped__(),
            receiver_buffer=ureg.Quantity(1000, "m"),
            chunk_time=1,
        )

    assert [w.category for w in record].count(MissingEllipsoidWarning) == 1
    assert acoustic_pdf["cell_ids"].attrs["ellipsoid"] == "WGS84"


def test_earth_radius_from_a_missing_ellipsoid_is_the_default_one():
    with pytest.warns(MissingEllipsoidWarning):
        radius = helpers.earth_radius_from_ellipsoid(None)

    assert radius.magnitude == pytest.approx(6378.137)


@pytest.mark.parametrize(
    "ellipsoid",
    (
        "wgs84",
        {
            "name": "WGS84",
            "semi_major_axis": 6378137.0,
            "inverse_flattening": 298.257223563,
        },
    ),
)
def test_earth_radius_accepts_every_spelling_of_an_ellipsoid(ellipsoid):
    radius = helpers.earth_radius_from_ellipsoid(ellipsoid)

    assert radius.magnitude == pytest.approx(6378.137)


def test_to_healpix_without_an_ellipsoid_decodes_with_the_default_one():
    ds = _healpix_dataset()
    del ds["cell_ids"].attrs["ellipsoid"]

    with pytest.warns(MissingEllipsoidWarning):
        decoded = helpers.to_healpix(ds)

    # xdggs would read a missing ellipsoid as a sphere
    # a name with xdggs 0.6, the parameters of the ellipsoid with xdggs 0.7
    assert canonical_ellipsoid(decoded.dggs.grid_info.ellipsoid) == "WGS84"
    assert decoded["cell_ids"].attrs["ellipsoid"] == "WGS84"


def test_regrid_dataset_records_the_sphere_of_its_healpy_grid(recwarn):
    # regrid_dataset builds a healpy (spherical) grid: its cell ids carry the sphere,
    # so that the default ellipsoid (WGS84) is not applied to them
    lon, lat = np.meshgrid(np.linspace(-15, 5, 60), np.linspace(40, 60, 60))
    ds = xr.Dataset(
        {
            "diff": (("yi", "xi"), np.random.default_rng(0).random(lon.shape)),
            "ocean_mask": (("yi", "xi"), np.ones(lon.shape, dtype=bool)),
        },
        coords={"longitude": (("yi", "xi"), lon), "latitude": (("yi", "xi"), lat)},
    )

    reshaped, _ = helpers.regrid_dataset(ds=ds, refinement_level=4)

    assert reshaped["cell_ids"].attrs["ellipsoid"] == "sphere"
    decoded = helpers.to_healpix(reshaped)
    assert canonical_ellipsoid(decoded.dggs.grid_info.ellipsoid) == "sphere"
    assert not [w for w in recwarn if issubclass(w.category, MissingEllipsoidWarning)]
