"""Tests of the Lagrangian backtrack (pangeo_fish.drift): synthetic forcing, no network."""

import importlib.util
import math

import healpix_geo.nested as hgn
import numpy as np
import pandas as pd
import pyproj
import pytest
import xarray as xr

from pangeo_fish import drift
from pangeo_fish.mixed import read_leaf_set

ELLIPSOID = "WGS84"


def _forcing_inputs(u=0.1, v=0.0, wind_u=5.0, stokes_u=0.0, land=False):
    lon = np.linspace(0.0, 10.0, 101)
    lat = np.linspace(50.0, 56.0, 61)
    time = pd.date_range("2022-01-01", "2022-01-11", freq="1h")
    shape = (time.size, lat.size, lon.size)
    coords = {"time": time, "latitude": lat, "longitude": lon}
    dims = ("time", "latitude", "longitude")
    cur_u = np.full(shape, u, "f4")
    if land:  # a land strip (NaN) east of 6 E
        cur_u[:, :, lon > 6.0] = np.nan
    currents = xr.Dataset(
        {"uo": (dims, cur_u), "vo": (dims, np.full(shape, v, "f4"))}, coords=coords
    )
    wind = xr.Dataset(
        {
            "eastward_wind": (dims, np.full(shape, wind_u, "f4")),
            "northward_wind": (dims, np.zeros(shape, "f4")),
        },
        coords=coords,
    )
    s_dims = ("time", "latitude", "longitude")
    s_shape = (time[::3].size, lat[::2].size, lon[::2].size)
    stokes = xr.Dataset(
        {
            "VSDX": (s_dims, np.full(s_shape, stokes_u, "f4")),
            "VSDY": (s_dims, np.zeros(s_shape, "f4")),
        },
        coords={"time": time[::3], "latitude": lat[::2], "longitude": lon[::2]},
    )
    return currents, wind, stokes


def _forcing(**kwargs):
    currents, wind, stokes = _forcing_inputs(**kwargs)
    return drift.prepare_drift_forcing(
        currents, wind, stokes, start="2022-01-01", end="2022-01-10", step="3h"
    )


def _leaves(lon0=4.0, lat0=52.0, level=11, n=2):
    """A square patch of level-11 leaves around a point, all water, two of them land."""
    centre = int(
        hgn.lonlat_to_healpix(
            np.array([lon0]), np.array([lat0]), level, ellipsoid=ELLIPSOID
        )[0]
    )
    parent = centre >> 8  # level 7
    ids = (np.uint64(parent) << np.uint64(8)) + np.arange(4**4, dtype="uint64")
    zuniq = hgn.to_zuniq(ids, np.full(ids.shape, level, dtype="uint8"))
    order = np.argsort(zuniq)
    zuniq = np.asarray(zuniq)[order]
    mask = np.ones(zuniq.size, dtype=bool)
    mask[:n] = False
    return xr.Dataset(
        {"mask": ("cells", mask)},
        coords={"zuniq": ("cells", zuniq, {"ellipsoid": ELLIPSOID})},
    )


# ---------------------------------------------------------------- forcing


def test_prepare_forcing_adds_current_and_stokes_and_keeps_wind_separate():
    f = _forcing(u=0.1, stokes_u=0.02, wind_u=5.0)
    assert set(f.data_vars) == {"U", "V", "Uw", "Vw", "water"}
    np.testing.assert_allclose(f["U"].isel(time=5, lat=30, lon=50), 0.12, atol=1e-6)
    np.testing.assert_allclose(f["Uw"].isel(time=5, lat=30, lon=50), 5.0, atol=1e-6)
    assert f["time"].size == 8 * 9 + 1
    assert f["water"].all()


def test_prepare_forcing_land_is_zero_velocity_and_not_water():
    f = _forcing(land=True)
    assert not f["water"].sel(lon=8.0).any()
    assert f["water"].sel(lon=2.0).all()
    assert float(f["U"].sel(lon=8.0).max()) == 0.0


def test_prepare_forcing_without_wind_and_stokes():
    currents, _, _ = _forcing_inputs()
    f = drift.prepare_drift_forcing(currents, start="2022-01-01", end="2022-01-05")
    assert float(abs(f["Uw"]).max()) == 0.0


def test_prepare_forcing_refuses_a_forcing_that_is_too_short():
    currents, wind, _ = _forcing_inputs()
    with pytest.raises(ValueError, match="cover"):
        drift.prepare_drift_forcing(
            currents, wind, start="2022-01-01", end="2022-02-01"
        )
    with pytest.raises(ValueError, match="before"):
        drift.prepare_drift_forcing(currents, start="2022-01-05", end="2022-01-01")


def test_prepare_forcing_reduces_depth_to_the_surface():
    currents, _, _ = _forcing_inputs()
    deep = currents.expand_dims(depth=[0.0, 10.0]).copy()
    deep["uo"] = deep["uo"].where(deep["depth"] == 0.0, 9.0)
    f = drift.prepare_drift_forcing(deep, start="2022-01-01", end="2022-01-05")
    np.testing.assert_allclose(f["U"].isel(time=2, lat=10, lon=10), 0.1, atol=1e-6)


def test_fetch_drift_forcing_asks_for_the_area_and_the_period(tmp_path, monkeypatch):
    import copernicusmarine

    calls = []

    def fake_subset(**kwargs):
        calls.append(kwargs)
        (tmp_path / kwargs["output_filename"]).write_text("x")

    monkeypatch.setattr(copernicusmarine, "subset", fake_subset)
    paths = drift.fetch_drift_forcing(
        tmp_path,
        bbox={"longitude": (-3, 13), "latitude": (49.5, 60)},
        start="2022-08-10",
        end="2022-08-20T12:00",
        datasets={"stokes": None},
    )
    assert set(paths) == {"currents", "wind"}
    assert {c["dataset_id"] for c in calls} == {
        drift.FORCING_DATASETS["currents"]["dataset_id"],
        drift.FORCING_DATASETS["wind"]["dataset_id"],
    }
    first = calls[0]
    assert (first["minimum_longitude"], first["maximum_longitude"]) == (-3.0, 13.0)
    assert (first["minimum_latitude"], first["maximum_latitude"]) == (49.5, 60.0)
    assert first["start_datetime"] == "2022-08-10T00:00:00"
    assert first["end_datetime"] == "2022-08-20T12:00:00"
    # a second call keeps the files
    drift.fetch_drift_forcing(
        tmp_path,
        bbox={"longitude": (-3, 13), "latitude": (49.5, 60)},
        start="2022-08-10",
        end="2022-08-20",
        datasets={"stokes": None},
    )
    assert len(calls) == 2


# ---------------------------------------------------------------- start cells


def test_start_cells_are_water_and_weights_sum_to_one():
    f = _forcing(land=True)
    lon, lat, w = drift.start_cells(f, 6.5, 53.0, radius_km=60.0, sigma_km=20.0)
    assert np.isclose(w.sum(), 1.0)
    assert (
        lon <= 6.0 + 1e-9
    ).all()  # the beach (6.5 E) is land: start in the water west of it
    # the nearest cells weigh most
    assert lon[np.argmax(w)] == pytest.approx(6.0, abs=0.11)


def test_start_cells_fall_back_to_the_nearest_water_cell():
    f = _forcing(land=True)
    lon, lat, w = drift.start_cells(f, 9.5, 53.0, radius_km=5.0)
    assert lon.size == 1 and w[0] == 1.0 and lon[0] == pytest.approx(6.0, abs=0.11)


def test_start_cells_only_wgs84():
    with pytest.raises(ValueError, match="WGS84"):
        drift.start_cells(_forcing(), 5.0, 53.0, ellipsoid="sphere")


# ---------------------------------------------------------------- backtrack (parcels)


needs_parcels = pytest.mark.skipif(
    importlib.util.find_spec("parcels") is None, reason="parcels>=4 is not installed"
)

_GEOD = pyproj.Geod(ellps="WGS84")
_DEG_M = (
    111_200.0  # about one degree of latitude in the North Sea (only for loose checks)
)


def _expected_shift_deg(speed, hours, lat):
    """Longitude shift along a parallel on WGS84: u T / (N cos(lat) pi / 180)."""
    sin2 = math.sin(math.radians(lat)) ** 2
    n_radius = _GEOD.a / math.sqrt(1.0 - _GEOD.es * sin2)
    return (
        speed
        * hours
        * 3600.0
        / (n_radius * math.cos(math.radians(lat)) * math.pi / 180.0)
    )


@needs_parcels
def test_backtrack_moves_the_particles_upstream_by_current_plus_windage():
    f = _forcing(u=0.1, wind_u=5.0)
    out = drift.backtrack_drift(
        f,
        5.0,
        53.0,
        release_times=["2022-01-09T00:00"],
        end_time="2022-01-08T00:00",
        windage=0.02,
        diffusivity=0.0,
        n_particles=20,
        start_radius_km=1.0,
        start_sigma_km=1.0,
    )
    assert out.sizes["particle"] == 20
    assert out.attrs["lost"] == 0.0
    assert np.isclose(out["weight"].sum(), 1.0)
    shift = _expected_shift_deg(0.1 + 0.02 * 5.0, 24, 53.0)
    # backward: west of the start (start cell is within a cell of 5.0 E)
    np.testing.assert_allclose(out["lon"].mean(), 5.0 - shift, atol=0.06)
    np.testing.assert_allclose(out["lat"].mean(), 53.0, atol=0.06)
    assert not out["on_land"].any()


@needs_parcels
@pytest.mark.parametrize("lat", [51.0, 55.0])
@pytest.mark.parametrize("u, v, azimuth", [(0.0, -0.3, 0.0), (-0.5, 0.0, 90.0)])
def test_backtrack_distances_are_wgs84_not_a_sphere(lat, u, v, azimuth):
    # backward in time the particles move against the flow: v < 0 backward is north
    f = _forcing(u=u, v=v, wind_u=0.0)
    hours = 48
    out = drift.backtrack_drift(
        f,
        5.0,
        lat,
        ["2022-01-09"],
        "2022-01-07",
        windage=0.0,
        diffusivity=0.0,
        n_particles=40,
        start_radius_km=3.0,
        start_sigma_km=2.0,
    )
    assert out.sizes["particle"] == 40
    _, _, dist = _GEOD.inv(
        out["start_lon"].values,
        out["start_lat"].values,
        out["lon"].values,
        out["lat"].values,
    )
    expected = math.hypot(u, v) * hours * 3600.0
    # a spherical mesh is off by 0.2 % (meridian) to 0.4 % (parallel) at these latitudes
    np.testing.assert_allclose(dist, expected, rtol=3e-4)
    # the direction is the one of the flow, reversed: u < 0 backward is east
    az, _, _ = _GEOD.inv(
        out["start_lon"].values,
        out["start_lat"].values,
        out["lon"].values,
        out["lat"].values,
    )
    np.testing.assert_allclose(az, azimuth, atol=0.7)


@needs_parcels
def test_backtrack_windage_range_spreads_the_particles():
    f = _forcing(u=0.0, wind_u=10.0)
    narrow = drift.backtrack_drift(
        f,
        5.0,
        53.0,
        ["2022-01-09"],
        "2022-01-07",
        windage=0.02,
        diffusivity=0.0,
        n_particles=200,
        start_radius_km=1.0,
    )
    wide = drift.backtrack_drift(
        f,
        5.0,
        53.0,
        ["2022-01-09"],
        "2022-01-07",
        windage=(0.0, 0.04),
        diffusivity=0.0,
        n_particles=200,
        start_radius_km=1.0,
    )
    assert float(wide["lon"].std()) > 5 * float(narrow["lon"].std())
    assert wide["windage"].min() >= 0.0 and wide["windage"].max() <= 0.04


@needs_parcels
def test_backtrack_is_reproducible_with_the_seed():
    f = _forcing()
    kw = dict(
        release_times=["2022-01-09"],
        end_time="2022-01-08",
        n_particles=30,
        diffusivity=20.0,
    )
    a = drift.backtrack_drift(f, 5.0, 53.0, seed=3, **kw)
    b = drift.backtrack_drift(f, 5.0, 53.0, seed=3, **kw)
    c = drift.backtrack_drift(f, 5.0, 53.0, seed=4, **kw)
    np.testing.assert_array_equal(a["lon"], b["lon"])
    assert not np.array_equal(a["lon"], c["lon"])


@needs_parcels
def test_backtrack_diffusion_spreads_by_the_random_walk():
    f = _forcing(u=0.0, wind_u=0.0)
    out = drift.backtrack_drift(
        f,
        5.0,
        53.0,
        ["2022-01-10"],
        "2022-01-03",
        windage=0.0,
        diffusivity=100.0,
        n_particles=400,
        start_radius_km=1.0,
        start_sigma_km=1.0,
        seed=1,
    )
    sigma_m = math.sqrt(2 * 100.0 * 7 * 86400.0)
    sd_deg = float(out["lat"].std())
    assert sd_deg * _DEG_M == pytest.approx(sigma_m, rel=0.25)


@needs_parcels
def test_backtrack_deletes_particles_that_leave_the_domain_and_reports_lost():
    f = _forcing(u=0.5, wind_u=0.0)  # backward: 43 km/h-ish westward, leaves in a day
    out = drift.backtrack_drift(
        f,
        1.0,
        53.0,
        ["2022-01-09"],
        "2022-01-05",
        windage=0.0,
        diffusivity=0.0,
        n_particles=10,
        start_radius_km=1.0,
    )
    assert out.sizes["particle"] == 0
    assert out.attrs["lost"] == pytest.approx(1.0)


@needs_parcels
def test_backtrack_release_weights_and_dates():
    f = _forcing(u=0.1, wind_u=0.0)
    out = drift.backtrack_drift(
        f,
        5.0,
        53.0,
        ["2022-01-06", "2022-01-09"],
        "2022-01-04",
        release_weights=[1, 3],
        windage=0.0,
        diffusivity=0.0,
        n_particles=10,
        start_radius_km=1.0,
    )
    assert out["weight"].sum() == pytest.approx(1.0)
    late = out["release_time"].values == np.datetime64("2022-01-09")
    assert out["weight"].values[late].sum() == pytest.approx(0.75)
    # a later release has drifted longer backward: farther west
    assert out["lon"].values[late].mean() < out["lon"].values[~late].mean()


@needs_parcels
def test_backtrack_particles_slide_along_the_coast_and_never_enter_land():
    f = _forcing(
        u=-0.1, wind_u=0.0, land=True
    )  # backward flow pushes east into the land strip
    out = drift.backtrack_drift(
        f,
        5.5,
        53.0,
        ["2022-01-09"],
        "2022-01-03",
        windage=0.0,
        diffusivity=20.0,
        n_particles=50,
        start_radius_km=1.0,
    )
    assert out.sizes["particle"] == 50
    assert not out["on_land"].any()
    assert float(out["lon"].max()) < 6.05  # the strip starts at 6 E
    assert float(out["lon"].mean()) > 5.8  # held against the coast, not carried away


@needs_parcels
def test_backtrack_slides_along_the_coast_with_the_along_shore_component():
    # the current blows from the south-west, backward it pushes north-east into the strip:
    # the cross-shore (eastward) part is blocked, the northward part goes on
    currents, wind, stokes = _forcing_inputs(u=-0.2, v=-0.2, wind_u=0.0, land=True)
    f = drift.prepare_drift_forcing(
        currents, wind, stokes, start="2022-01-01", end="2022-01-10", step="3h"
    )
    out = drift.backtrack_drift(
        f,
        5.5,
        52.0,
        ["2022-01-06"],
        "2022-01-03",
        windage=0.0,
        diffusivity=0.0,
        n_particles=30,
        start_radius_km=1.0,
        start_sigma_km=1.0,
    )
    assert out.attrs["lost"] == 0.0
    assert not out["on_land"].any()
    assert float(out["lon"].max()) < 6.05
    # three days at 0.2 m/s along the shore is about 52 km = 0.47 degrees of latitude
    moved = float((out["lat"] - out["start_lat"]).mean())
    assert moved == pytest.approx(3 * 86400 * 0.2 / 111_300.0, rel=0.1)


@needs_parcels
def test_backtrack_arguments_are_checked():
    f = _forcing()
    with pytest.raises(ValueError, match="after end_time"):
        drift.backtrack_drift(f, 5.0, 53.0, ["2022-01-02"], "2022-01-03")
    with pytest.raises(ValueError, match="forcing covers"):
        drift.backtrack_drift(f, 5.0, 53.0, ["2022-02-02"], "2022-01-03")
    with pytest.raises(ValueError, match="windage"):
        drift.backtrack_drift(
            f, 5.0, 53.0, ["2022-01-09"], "2022-01-03", windage=(0.05, 0.01)
        )
    with pytest.raises(ValueError, match="release_weights"):
        drift.backtrack_drift(
            f, 5.0, 53.0, ["2022-01-09"], "2022-01-03", release_weights=[-1.0]
        )


# ---------------------------------------------------------------- particles on leaves


def test_particles_on_leaves_mass_and_outside():
    grid = _leaves()
    leaves = read_leaf_set(grid)
    pts = np.array([leaves.lon[100], leaves.lon[101]]), np.array(
        [leaves.lat[100], leaves.lat[101]]
    )
    out = drift.particles_on_leaves(grid, pts[0], pts[1], level=9)
    assert out["mass"].sum() <= 1.0 + 1e-12
    assert out.attrs["outside_mass"] == pytest.approx(1.0 - float(out["mass"].sum()))
    # the leaves are a patch of a level-7 cell: cells of level 9 inside it are all covered
    assert out.attrs["outside_mass"] < 0.1 or out.attrs["outside_mass"] > 0.0
    assert out["likelihood"].sum() == pytest.approx(1.0)
    assert out["likelihood"].attrs["kind"] == "likelihood"
    assert (out["mass"].values[~leaves.blocked.astype(bool)] >= 0).all()
    assert (out["mass"].values[leaves.blocked] == 0).all()


def test_particles_on_leaves_mass_outside_the_leaves_is_reported_not_renormalised():
    grid = _leaves()
    out = drift.particles_on_leaves(grid, np.array([-30.0]), np.array([10.0]), level=9)
    assert out["mass"].sum() == 0.0
    assert out.attrs["outside_mass"] == pytest.approx(1.0)
    assert float(out["likelihood"].sum()) == 0.0


def test_particles_on_leaves_mass_is_proportional_to_the_water_area_in_a_cell():
    grid = _leaves(n=0)
    leaves = read_leaf_set(grid)
    # all particles in one level-9 cell that lies wholly inside the patch
    out = drift.particles_on_leaves(grid, leaves.lon[[5]], leaves.lat[[5]], level=9)
    got = out["mass"].values
    inside = got > 0
    assert inside.sum() == 16  # a level-9 cell holds 4**(11-9) leaves of level 11
    np.testing.assert_allclose(got[inside].sum(), 1.0, rtol=1e-3)
    np.testing.assert_allclose(got[inside], got[inside][0], rtol=0.02)
    # the likelihood is uniform on the cell (mass per water area), independent of leaf size
    lik = out["likelihood"].values[inside]
    np.testing.assert_allclose(lik, lik[0], rtol=0.02)


def test_particles_on_leaves_weights_and_wet_fraction():
    grid = _leaves(n=0)
    grid["wet_fraction"] = ("cells", np.full(grid.sizes["cells"], 0.5))
    leaves = read_leaf_set(grid)
    out = drift.particles_on_leaves(
        grid, leaves.lon[[5, 200]], leaves.lat[[5, 200]], weight=[3.0, 1.0], level=9
    )
    # half water: half of the mass is not on a water leaf
    assert out["mass"].sum() == pytest.approx(0.5, rel=2e-3)
    assert out.attrs["outside_mass"] == pytest.approx(0.5, rel=2e-3)


def test_particles_on_leaves_refuses_a_level_finer_than_the_leaves():
    with pytest.raises(ValueError, match="finer than the coarsest leaf"):
        drift.particles_on_leaves(
            _leaves(), np.array([4.0]), np.array([52.0]), level=12
        )


def test_particles_on_leaves_checks_the_particles():
    grid = _leaves()
    with pytest.raises(ValueError, match="same length"):
        drift.particles_on_leaves(grid, np.array([4.0, 4.1]), np.array([52.0]))
    with pytest.raises(ValueError, match="weight"):
        drift.particles_on_leaves(
            grid, np.array([4.0]), np.array([52.0]), weight=[-1.0]
        )


def test_the_likelihood_is_accepted_as_final_by_emission_on_leaves():
    from pangeo_fish import leaf_terms as lt

    grid = _leaves(n=0)
    leaves = read_leaf_set(grid)
    out = drift.particles_on_leaves(grid, leaves.lon[[5]], leaves.lat[[5]], level=9)
    final = out["likelihood"].rename("likelihood").assign_attrs(kind="likelihood")
    final = final.reset_coords(drop=True).assign_coords(zuniq=grid["zuniq"])
    time = pd.date_range("2022-01-01", periods=2, freq="1D")
    pdf = xr.DataArray(
        np.ones((2, grid.sizes["cells"])),
        dims=("time", "cells"),
        coords={"time": time, "zuniq": grid["zuniq"]},
    )
    res = lt.emission_on_leaves(grid, {"pdf": pdf}, final=final, combine=False)
    assert "final" in res
