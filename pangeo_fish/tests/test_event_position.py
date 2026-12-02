import warnings

import healpix_geo
import numpy as np
import pandas as pd
import pint_xarray
import pytest
import xarray as xr

from pangeo_fish import helpers
from pangeo_fish.diagnostics import check_event_position

ureg = pint_xarray.unit_registry
KM = 6370.997  # km per radian on the sphere of these grids: radians of the former tests


def tiny(rad):
    """A width below 0.1 km, as a pint length (a bare number would be refused)."""
    return ureg.Quantity(rad * KM, "km")


LEVEL = 8
PARENT_LEVEL = 3


def _grid(parent=300):
    """HEALPix cells (level 8) under one level-3 cell, ocean in the west half."""
    factor = 4 ** (LEVEL - PARENT_LEVEL)
    cell_ids = np.arange(parent * factor, (parent + 1) * factor, dtype="int64")
    lon, lat = healpix_geo.nested.healpix_to_lonlat(cell_ids, LEVEL, ellipsoid="sphere")
    ocean = lon < np.median(lon)
    ds = xr.Dataset(
        {"ocean_mask": ("cells", ocean.astype(float))},
        coords={
            "cell_ids": ("cells", cell_ids),
            "latitude": ("cells", lat),
            "longitude": ("cells", lon),
        },
    )
    ds["cell_ids"].attrs.update(
        grid_name="healpix", level=LEVEL, indexing_scheme="nested", ellipsoid="sphere"
    )
    return helpers.to_healpix(ds)


def _position(lat, lon):
    return xr.Dataset({"latitude": lat, "longitude": lon})


def _land_point(ds):
    """Easternmost cell, as far as possible from the ocean."""
    i = int(np.argmax(ds["longitude"].data))
    return _position(float(ds["latitude"][i]), float(ds["longitude"][i]))


def _ocean_point(ds):
    i = int(np.argmin(ds["longitude"].data))
    return _position(float(ds["latitude"][i]), float(ds["longitude"][i]))


class TestCheckEventPosition:
    def test_on_land_warns(self):
        ds = _grid()
        pos = _land_point(ds)

        with pytest.warns(UserWarning, match="release probability") as record:
            report = check_event_position(
                grid=ds, position=pos, sigma=tiny(1e-5), mask=ds["ocean_mask"]
            )

        assert isinstance(report, xr.Dataset)
        assert not report["ok"]
        assert report["ocean_mass"] < 1e-6
        assert report["distance_to_ocean"] > 0
        assert report["distance_to_ocean"].attrs["units"] == "km"
        assert report["suggested_sigma"].attrs["units"] == "km"
        distance_km = float(report["distance_to_ocean"])
        assert f"{distance_km:.3g} km away" in str(record[0].message)

        # the nearest ocean cell is an ocean cell of the grid
        nearest = (ds["latitude"] == report["nearest_ocean_latitude"]) & (
            ds["longitude"] == report["nearest_ocean_longitude"]
        )
        assert bool(ds["ocean_mask"].where(nearest, drop=True).item())

        # the suggested sigma reaches the target ocean share
        suggested = float(report["suggested_sigma"])
        assert suggested > float(report["distance_to_ocean"]) / 10
        check = check_event_position(
            grid=ds,
            position=pos,
            sigma=suggested,
            mask=ds["ocean_mask"],
            warn=False,
        )
        assert check["ocean_mass"] >= 0.1

    def test_matches_normal_at(self):
        ds = _grid()
        pos = _land_point(ds)
        sigma = 2e-3 * KM
        mask = ds["ocean_mask"] > 0

        report = check_event_position(
            grid=ds, position=pos, sigma=sigma, mask=mask, warn=False
        )
        pdf = helpers.distrib.healpix.normal_at(ds, pos=pos, sigma=sigma)

        expected = float(pdf.where(mask.data).sum() / pdf.sum())
        assert float(report["ocean_mass"]) == pytest.approx(expected, rel=1e-6)

    def test_in_ocean_is_silent(self):
        ds = _grid()

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            report = check_event_position(
                grid=ds,
                position=_ocean_point(ds),
                sigma=tiny(1e-5),
                mask=ds["ocean_mask"],
            )

        assert report["ok"]
        assert float(report["ocean_mass"]) == pytest.approx(1.0)
        assert report["distance_to_ocean"] == 0
        assert float(report["suggested_sigma"]) == pytest.approx(1e-5 * KM)

    def test_without_ocean(self):
        ds = _grid()

        with pytest.warns(UserWarning, match="no ocean cell"):
            report = check_event_position(
                grid=ds,
                position=_land_point(ds),
                sigma=1e-3 * KM,
                mask=xr.zeros_like(ds["ocean_mask"]),
                event_name="recapture",
            )

        assert report["ocean_mass"] == 0
        assert np.isnan(report["distance_to_ocean"])
        assert np.isnan(report["suggested_sigma"])

    @pytest.mark.parametrize("lat, lon", [(np.nan, 1.0), (50.0, np.nan)])
    def test_unknown_position(self, lat, lon):
        ds = _grid()

        with pytest.warns(UserWarning, match="position is unknown"):
            report = check_event_position(
                grid=ds,
                position=_position(lat, lon),
                sigma=1e-3 * KM,
                mask=ds["ocean_mask"],
            )

        assert not report["ok"]
        assert np.isnan(report["ocean_mass"])
        assert np.isnan(report["suggested_sigma"])

    @pytest.mark.parametrize("sigma", [0.0, -1e-3, np.nan])
    def test_sigma_must_be_positive(self, sigma):
        ds = _grid()

        with pytest.raises(ValueError, match="finite positive"):
            check_event_position(
                grid=ds, position=_ocean_point(ds), sigma=sigma, mask=ds["ocean_mask"]
            )

    def test_radians_sized_sigma_is_refused(self):
        ds = _grid()

        with pytest.raises(ValueError, match="radians"):
            check_event_position(
                grid=ds, position=_ocean_point(ds), sigma=2e-3, mask=ds["ocean_mask"]
            )


def _diff_ds(ds):
    time = pd.date_range("2024-01-01", periods=3, freq="1D")
    ocean = ds["ocean_mask"].data > 0
    h0 = np.where(ocean, 20.0, np.nan)
    diff = np.where(ocean, 0.1, np.nan) * np.ones((time.size, 1))
    return ds.assign(
        diff=(("time", "cells"), diff),
        H0=("cells", h0),
    ).assign_coords(time=time)


def _events(release, end, end_name="fish_death", **others):
    """Tagging events: release, the end event and any other named positions."""
    positions = {"release": release, end_name: end} | others
    return xr.Dataset(
        {
            "latitude": ("event_name", [pos[0] for pos in positions.values()]),
            "longitude": ("event_name", [pos[1] for pos in positions.values()]),
        },
        coords={"event_name": list(positions)},
    )


def _latlon(pos):
    return float(pos["latitude"]), float(pos["longitude"])


class TestComputeEmissionPdf:
    kwargs = dict(differences_std=1.0, initial_std=tiny(1e-5), recapture_std=tiny(1e-5))

    def test_warns_for_release_and_recapture(self):
        ds = _grid()
        land = _latlon(_land_point(ds))
        events = _events(land, land)

        with pytest.warns(UserWarning) as record:
            helpers.compute_emission_pdf(
                diff_ds=_diff_ds(ds), events_ds=events, **self.kwargs
            )
        messages = [str(w.message) for w in record]
        assert any("release probability" in m for m in messages)
        assert any("recapture probability" in m for m in messages)

        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            helpers.compute_emission_pdf(
                diff_ds=_diff_ds(ds),
                events_ds=events,
                check_positions=False,
                **self.kwargs,
            )

    def test_the_widths_are_km_and_carry_their_unit(self):
        ds = _grid()
        ocean = _latlon(_ocean_point(ds))
        events = _events(ocean, ocean)

        emission, _ = helpers.compute_emission_pdf(
            diff_ds=_diff_ds(ds),
            events_ds=events,
            differences_std=1.0,
            initial_std=ureg.Quantity(2000, "m"),
            recapture_std=5.0,
        )

        assert emission.attrs["initial_std"] == 2.0
        assert emission.attrs["initial_std_units"] == "km"
        assert emission.attrs["recapture_std"] == 5.0
        assert emission.attrs["recapture_std_units"] == "km"

    @pytest.mark.parametrize("name", ["initial_std", "recapture_std"])
    def test_radians_sized_or_angle_widths_are_refused(self, name):
        ds = _grid()
        ocean = _latlon(_ocean_point(ds))
        events = _events(ocean, ocean)
        kwargs = dict(differences_std=1.0, initial_std=1.0, recapture_std=1.0)

        with pytest.raises(ValueError, match=f"{name}=0.0001.*radians"):
            helpers.compute_emission_pdf(
                diff_ds=_diff_ds(ds), events_ds=events, **(kwargs | {name: 1e-4})
            )
        with pytest.raises(ValueError, match="legacy_radians_to_km"):
            helpers.compute_emission_pdf(
                diff_ds=_diff_ds(ds),
                events_ds=events,
                **(kwargs | {name: ureg.Quantity(1e-4, "rad")}),
            )
        with pytest.raises(ValueError, match="finite positive"):
            helpers.compute_emission_pdf(
                diff_ds=_diff_ds(ds), events_ds=events, **(kwargs | {name: -1.0})
            )

    def test_no_end_event_needs_no_recapture_std(self):
        ds = _grid()
        ocean = _latlon(_ocean_point(ds))
        events = _events(ocean, (np.nan, np.nan))

        emission, _ = helpers.compute_emission_pdf(
            diff_ds=_diff_ds(ds),
            events_ds=events,
            differences_std=1.0,
            initial_std=2.0,
            recapture_std=None,
        )

        assert "final" not in emission
        assert "recapture_std" not in emission.attrs
        assert emission.attrs["initial_std_units"] == "km"

    def test_stored_initial_and_final_are_probabilities(self):
        ds = _grid()
        ocean = _latlon(_ocean_point(ds))
        events = _events(ocean, ocean)

        emission, _ = helpers.compute_emission_pdf(
            diff_ds=_diff_ds(ds),
            events_ds=events,
            differences_std=1.0,
            initial_std=50.0,
            recapture_std=500.0,
        )

        assert float(emission["initial"].sum()) == pytest.approx(1.0)
        assert float(emission["final"].sum()) == pytest.approx(1.0)

    def test_suggested_sigma_below_100_m_can_be_passed_on_as_a_length(self):
        ds = _grid()
        pos = _land_point(ds)
        with pytest.warns(UserWarning):
            report = check_event_position(
                grid=ds, position=pos, sigma=tiny(1e-5), mask=ds["ocean_mask"]
            )
        suggested = ureg.Quantity(float(report["suggested_sigma"]), "km")
        helpers.distrib.healpix.normal_at(ds, pos=pos, sigma=suggested)
        # a small suggestion given as a length is not refused
        helpers.distrib.healpix.normal_at(ds, pos=pos, sigma=ureg.Quantity(0.01, "km"))

    def test_uses_ocean_mask(self):
        # the check uses the same mask as the filter (``ocean_mask``), not H0
        ds = _grid()
        diff_ds = _diff_ds(ds).assign(
            ocean_mask=lambda d: xr.ones_like(d["ocean_mask"])
        )
        land = _latlon(_land_point(ds))
        events = _events(land, (np.nan, np.nan))

        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            emission, _ = helpers.compute_emission_pdf(
                diff_ds=diff_ds, events_ds=events, **self.kwargs
            )
        assert not [w for w in record if "probability" in str(w.message)]
        assert "final" not in emission

    def test_release_in_ocean_is_silent(self):
        ds = _grid()
        ocean = _latlon(_ocean_point(ds))
        events = _events(ocean, (np.nan, np.nan))

        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            helpers.compute_emission_pdf(
                diff_ds=_diff_ds(ds), events_ds=events, **self.kwargs
            )
        assert not [w for w in record if "probability" in str(w.message)]

    def _final(self, ds, events):
        emission, _ = helpers.compute_emission_pdf(
            diff_ds=_diff_ds(ds),
            events_ds=events,
            check_positions=False,
            **self.kwargs,
        )
        return emission.get("final")

    def test_recapture_ends_the_track_without_fish_death(self):
        ds = _grid()
        release = _latlon(_ocean_point(ds))
        end = _latlon(_land_point(ds))

        expected = self._final(ds, _events(release, end))
        actual = self._final(ds, _events(release, end, end_name="recapture"))

        assert expected is not None and float(expected.sum()) > 0
        np.testing.assert_allclose(actual.to_numpy(), expected.to_numpy())

    def test_recapture_with_unknown_position_gives_no_final(self):
        ds = _grid()
        release = _latlon(_ocean_point(ds))
        events = _events(release, (np.nan, np.nan), end_name="recapture")

        assert self._final(ds, events) is None

    def test_fish_death_wins_over_recapture(self):
        ds = _grid()
        release = _latlon(_ocean_point(ds))
        death = _latlon(_ocean_point(ds))
        recapture = _latlon(_land_point(ds))

        expected = self._final(ds, _events(release, death))
        # the order of the rows does not matter
        for events in (
            _events(release, death, recapture=recapture),
            _events(release, recapture, end_name="recapture", fish_death=death),
        ):
            actual = self._final(ds, events)
            np.testing.assert_allclose(actual.to_numpy(), expected.to_numpy())

        # an unknown fish_death position is not replaced by the recapture one
        events = _events(release, (np.nan, np.nan), recapture=recapture)
        assert self._final(ds, events) is None

    def test_recapture_position_is_checked(self):
        ds = _grid()
        ocean = _latlon(_ocean_point(ds))
        land = _latlon(_land_point(ds))

        with pytest.warns(UserWarning, match="recapture probability"):
            helpers.compute_emission_pdf(
                diff_ds=_diff_ds(ds),
                events_ds=_events(ocean, land, end_name="recapture"),
                **self.kwargs,
            )

    def test_missing_end_event_raises(self):
        ds = _grid()
        ocean = _latlon(_ocean_point(ds))
        events = _events(ocean, ocean, end_name="tag_found")

        with pytest.raises(ValueError, match="no end event.*'fish_death'"):
            self._final(ds, events)


class TestTemperatureEvidenceFlag:
    kwargs = dict(differences_std=1.0, initial_std=tiny(1e-5), recapture_std=tiny(1e-5))

    def _emission(self, nan_steps=()):
        ds = _grid()
        diff_ds = _diff_ds(ds)
        diff = diff_ds["diff"].copy()
        for step in nan_steps:
            diff[{"time": step}] = np.nan
        events = _events(_latlon(_ocean_point(ds)), (np.nan, np.nan))
        emission, _ = helpers.compute_emission_pdf(
            diff_ds=diff_ds.assign(diff=diff),
            events_ds=events,
            check_positions=False,
            **self.kwargs,
        )
        return emission.compute()

    def test_flag_marks_steps_without_difference(self):
        emission = self._emission(nan_steps=[1])
        assert emission["has_pdf_temperature"].dims == ("time",)
        assert emission["has_pdf_temperature"].values.tolist() == [1, 0, 1]

    def test_flag_is_one_everywhere_with_complete_data(self):
        assert self._emission()["has_pdf_temperature"].values.tolist() == [1, 1, 1]

    def test_neutral_combine_fills_the_missing_step(self):
        from pangeo_fish.pdf import combine_emission_pdf

        emission = self._emission(nan_steps=[1])
        with pytest.warns(UserWarning, match="no evidence"):
            combined = combine_emission_pdf(emission, missing="neutral")
        step = combined["pdf_normalized"].isel(time=1).where(emission["mask"] > 0)
        values = step.dropna("cells").values
        assert values.size > 0
        np.testing.assert_allclose(values, values[0])
        np.testing.assert_allclose(values.sum(), 1.0)
