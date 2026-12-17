"""Tests of pangeo_fish.tide_healpix.

Tests marked "pyfes" need pyfes (independent reference for the astronomy); the
others replace the astronomy by a synthetic one and run without it.

Old ``tide.py`` logic (main 2cefe3c) that these tests would reject:
- ``test_predict_matches_pyfes``, ``test_nodal_factors_match_pugh``: the old
  likelihood sums the equilibrium amplitude with the 1992 astronomical argument,
  ``omega`` in rad/s times hours since the record start, no nodal corrections and
  no local constants (``hRe``, ``hIm`` are not read), so its tide is the same at
  every cell and not the tide of any cell.
- ``test_prediction_time_reference``, ``test_likelihood_time_reference``: the old
  time axis is hours since the first hour of the record, so dropping or adding
  data before a day changes the tide predicted for that day.
- ``test_amphidrome_complex_resampling``: the old pipeline never resamples
  constants; it regrids the hourly pdf. Interpolating amplitude and phase (the
  natural alternative) fails this test, see ``test_amplitude_phase_interpolation_fails``.
- ``test_sphere_vs_wgs84_cells``: the old regrid used ``ellipsoid="sphere"`` cells
  with geodetic source latitudes (0.125 degrees, ~14 km, offset at 51 N).
"""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from pangeo_fish import tide_healpix as th

healpix_geo = pytest.importorskip("healpix_geo")

LEVEL = 10


def region_cells(level=LEVEL, ellipsoid="WGS84", lon=(2.5, 4.0), lat=(51.2, 52.2)):
    lons, lats = np.meshgrid(np.linspace(*lon, 60), np.linspace(*lat, 60))
    ids = healpix_geo.nested.lonlat_to_healpix(
        lons.ravel(), lats.ravel(), level, ellipsoid=ellipsoid
    )
    return th.make_cell_ids(np.unique(ids), level, ellipsoid)


OMEGA_DEG_PER_HOUR = {"M2": 28.9841042, "S2": 30.0, "K1": 15.0410686, "O1": 13.9430356}


@pytest.fixture
def synthetic_astronomy(monkeypatch):
    """f = 1 and vu = omega (t - 2000-01-01): no pyfes needed."""

    def fake(times, constituents):
        t = pd.DatetimeIndex(np.atleast_1d(times))
        hours = th._seconds_since(t, pd.Timestamp("2000-01-01")) / 3600.0
        omega = np.radians([OMEGA_DEG_PER_HOUR[c] for c in constituents])
        vu = hours[:, None] * omega[None, :]
        dims = ("time", th.CONSTITUENT_DIM)
        return xr.Dataset(
            {"f": (dims, np.ones_like(vu)), "vu": (dims, vu)},
            coords={"time": t.values, th.CONSTITUENT_DIM: list(constituents)},
        )

    monkeypatch.setattr(th, "nodal_modulations", fake)
    return fake


def random_constants(cell_ids, constituents=("M2", "S2", "K1", "O1"), seed=0):
    rng = np.random.default_rng(seed)
    n = cell_ids.size
    amp = rng.uniform(0.05, 2.0, (len(constituents), n))
    pha = rng.uniform(0, 2 * np.pi, (len(constituents), n))
    return th.harmonic_constants_dataset(
        amp * np.exp(1j * pha), list(constituents), cell_ids
    )


# --------------------------------------------------------------------------
# prediction vs independent references (pyfes)
# --------------------------------------------------------------------------


def test_predict_matches_pyfes():
    pyfes = pytest.importorskip("pyfes")
    names = ["M2", "S2", "N2", "K2", "K1", "O1", "P1", "Q1", "2N2", "M4", "MS4", "Mf"]
    cells = region_cells()[:5]
    const = random_constants(cells, names, seed=1)
    times = pd.date_range("2023-08-01", "2023-09-01", freq="37min").values
    eta = th.predict_tide(const, times).values

    table = pyfes.wave_table_factory(pyfes.EngineType.DARWIN, names)
    order = list(table.constituents)
    c = th.as_complex(const).values
    for i in range(cells.size):
        wave = np.array([c[names.index(n), i] for n in order])[:, None]
        ref = table.tide_from_tide_series(times.astype("datetime64[us]"), wave)
        np.testing.assert_allclose(eta[:, i], np.ravel(ref), atol=1e-10)


# Astronomical arguments at 1992-01-01 00:00 (radians) of the OTPS/TMD tables, as
# stored in the variable ``phase`` of TPXO9-atlas v5 (TMD3 netCDF,
# Subset_NS_EC_forTMD30_21_2_2025.nc). Independent implementation of V0.
OTPS_V0_1992 = {
    "2N2": 4.08669963, "K1": 0.17300367, "K2": 3.4876, "M2": 1.73155755,
    "M4": 3.46311509, "Mf": 1.75604246, "Mm": 1.96402161, "MN4": 1.49909348,
    "MS4": 1.73155755, "N2": 6.05072124, "O1": 1.55855387, "P1": 6.11018163,
    "Q1": 5.87771757, "S2": 0.0,
}  # fmt: skip


def test_astronomical_arguments_match_otps():
    pyfes = pytest.importorskip("pyfes")
    names = list(OTPS_V0_1992)
    table = pyfes.wave_table_factory(pyfes.EngineType.DARWIN, names)
    angles = pyfes.AstronomicAngle(pyfes.Formulae.SCHUREMAN_ORDER_1)
    angles.update(pd.Timestamp("1992-01-01").to_pydatetime())
    table.compute_nodal_corrections(angles)
    for name, v0 in OTPS_V0_1992.items():
        diff = np.degrees(np.angle(np.exp(1j * (table[name].v - v0))))
        assert abs(diff) < 0.05, (name, diff)


def _pugh_nodal(name, date):
    """f and u (degrees) from the approximations of Pugh (1987), Table 4.3."""
    jd = pd.Timestamp(date).to_julian_date()
    t = (jd - 2451545.0) / 36525.0
    n = np.radians(125.04452 - 1934.136261 * t)  # Moon's ascending node (Meeus)
    if name == "M2":
        return 1.0004 - 0.0373 * np.cos(n) + 0.0002 * np.cos(2 * n), -2.14 * np.sin(n)
    if name == "K1":
        f = (
            1.0060
            + 0.1150 * np.cos(n)
            - 0.0088 * np.cos(2 * n)
            + 0.0006 * np.cos(3 * n)
        )
        u = -8.86 * np.sin(n) + 0.68 * np.sin(2 * n) - 0.07 * np.sin(3 * n)
        return f, u
    if name == "O1":
        f = (
            1.0089
            + 0.1871 * np.cos(n)
            - 0.0147 * np.cos(2 * n)
            + 0.0014 * np.cos(3 * n)
        )
        u = 10.80 * np.sin(n) - 1.34 * np.sin(2 * n) + 0.19 * np.sin(3 * n)
        return f, u
    raise KeyError(name)


@pytest.mark.parametrize(
    "date", ["1992-01-01", "2006-06-01", "2015-03-15", "2023-08-15"]
)
def test_nodal_factors_match_pugh(date):
    pyfes = pytest.importorskip("pyfes")
    names = ["M2", "K1", "O1"]
    table = pyfes.wave_table_factory(pyfes.EngineType.DARWIN, names)
    angles = pyfes.AstronomicAngle(pyfes.Formulae.SCHUREMAN_ORDER_1)
    angles.update(pd.Timestamp(date).to_pydatetime())
    table.compute_nodal_corrections(angles)
    mod = th.nodal_modulations(np.array([date], dtype="datetime64[ns]"), names)
    for name in names:
        f_ref, u_ref = _pugh_nodal(name, date)
        assert abs(table[name].f - f_ref) < 0.005, name
        assert abs(np.degrees(np.angle(np.exp(1j * table[name].u))) - u_ref) < 0.3
        # nodal_modulations returns f and V + u of the same table
        assert np.isclose(mod["f"].sel(constituent=name).item(), table[name].f)


# --------------------------------------------------------------------------
# prediction logic (no pyfes)
# --------------------------------------------------------------------------


def test_predict_with_modulations_is_harmonic_sum(synthetic_astronomy):
    cells = region_cells()[:7]
    const = random_constants(cells)
    times = pd.date_range("2023-01-01", periods=50, freq="1h")
    mod = synthetic_astronomy(times, ["M2", "S2", "K1", "O1"])
    eta = th.predict_tide(const, modulations=mod).values
    c = th.as_complex(const).values
    expected = (
        np.abs(c)[None] * np.cos(mod["vu"].values[:, :, None] - np.angle(c)[None])
    ).sum(1)
    np.testing.assert_allclose(eta, expected, atol=1e-12)
    # constituents order of the modulations does not matter
    eta2 = th.predict_tide(const, modulations=mod.isel(constituent=[3, 1, 0, 2])).values
    np.testing.assert_allclose(eta2, eta, atol=1e-12)


def test_prediction_time_reference(synthetic_astronomy):
    const = random_constants(region_cells()[:4])
    times = pd.date_range("2023-08-02", periods=72, freq="1h")
    full = th.predict_tide(const, times.values).values
    late = th.predict_tide(const, times[30:].values).values
    np.testing.assert_allclose(late, full[30:], atol=1e-12)


def test_timezone_aware_times(synthetic_astronomy):
    const = random_constants(region_cells()[:3])
    naive = pd.date_range("2023-08-02", periods=5, freq="1h")
    aware = naive.tz_localize("UTC").tz_convert("Europe/Paris")
    np.testing.assert_allclose(
        th.predict_tide(const, th._to_utc_datetime64(aware)).values,
        th.predict_tide(const, naive.values).values,
    )


# --------------------------------------------------------------------------
# likelihood
# --------------------------------------------------------------------------


def _synthetic_record(
    const, cell, start="2023-08-01T00:10", days=4, depth=19.0, noise=0.05
):
    # 00:10 to 00:00: whole days, the HMM steps [T, T + 1 day) (the sample at 00:00
    # is averaged with the hour before it, so it belongs to the previous day)
    times = pd.date_range(start, periods=days * 24 * 6, freq="10min")
    eta = th.predict_tide(const.isel(cells=[cell]), times.values).values[:, 0]
    rng = np.random.default_rng(3)
    return pd.Series(depth + eta + rng.normal(0, noise, times.size), index=times)


def test_likelihood_peaks_at_true_cell(synthetic_astronomy):
    cells = region_cells()
    const = random_constants(cells, seed=5)
    true = 123
    record = _synthetic_record(const, true)
    lik = th.still_tag_tide_likelihood(record, const, sigma=0.3)
    assert lik.sizes["time"] == 4
    np.testing.assert_allclose(lik["pdf"].sum("cells").values, 1.0)
    assert (lik["pdf"].argmax("cells").values == true).all()
    assert (lik["tide_found"].values == 1).all()

    wc = np.full(cells.size, 30.0)
    wc[true] = 19.0
    lik_wc = th.still_tag_tide_likelihood(record, const, sigma=0.3, water_column=wc)
    assert (lik_wc["pdf"].argmax("cells").values == true).all()
    assert lik_wc.attrs["depth_reference"] == "water_column"


def test_likelihood_uniform_without_evidence(synthetic_astronomy):
    cells = region_cells()
    const = random_constants(cells)
    real = const["tide_real"].values.copy()
    real[:, :10] = np.nan  # land cells
    const["tide_real"] = (const["tide_real"].dims, real)
    record = _synthetic_record(const, 50, days=2)
    valid = pd.Series(
        record.index <= pd.Timestamp("2023-08-02T00:00"), index=record.index
    )
    lik = th.still_tag_tide_likelihood(record, const, sigma=0.3, valid=valid)
    assert lik["tide_found"].values.tolist() == [1, 0]
    day2 = lik["pdf"].isel(time=1).values
    assert np.allclose(day2[10:], 1.0 / (cells.size - 10)) and (day2[:10] == 0).all()
    assert (lik["pdf"].isel(time=0).values[:10] == 0).all()


def test_likelihood_time_reference(synthetic_astronomy):
    const = random_constants(region_cells(), seed=7)
    record = _synthetic_record(const, 77, days=5)
    full = th.still_tag_tide_likelihood(record, const, sigma=0.3)
    late = th.still_tag_tide_likelihood(record["2023-08-03T00:10":], const, sigma=0.3)
    xr.testing.assert_allclose(
        full["pdf"].sel(time=late.time), late["pdf"], rtol=1e-10, atol=1e-300
    )


def test_segment_window_and_n_eff(synthetic_astronomy):
    const = random_constants(region_cells(), seed=2)
    record = _synthetic_record(const, 10, days=3, noise=0.2)
    seg = th.still_tag_tide_likelihood(
        record, const, sigma=0.4, time_step=None, n_eff=8
    )
    assert seg.sizes["time"] == 1 and seg.attrs["n_eff"] == 8
    rms = seg["rms"].isel(time=0).values
    np.testing.assert_allclose(
        seg["log_likelihood"].isel(time=0).values, -0.5 * 8 * (rms / 0.4) ** 2
    )


# --------------------------------------------------------------------------
# containers and grid handling
# --------------------------------------------------------------------------


def test_open_roundtrip(tmp_path):
    cells = region_cells()
    const = random_constants(cells)
    const.to_zarr(tmp_path / "c.zarr", zarr_format=2, consolidated=True)
    wanted = th.make_cell_ids(
        np.r_[cells.values[[5, 2]], np.uint64(12)], LEVEL, "WGS84"
    )
    out = th.open_harmonic_constants(tmp_path / "c.zarr", wanted, ["k1", "m2"]).load()
    assert out["constituent"].values.tolist() == ["K1", "M2"]
    np.testing.assert_array_equal(out["cell_ids"].values, wanted.values)
    np.testing.assert_allclose(
        out["tide_real"].values[:, :2],
        const["tide_real"].sel(constituent=["K1", "M2"]).values[:, [5, 2]],
    )
    assert np.isnan(out["tide_real"].values[:, 2]).all()
    assert out["cell_ids"].attrs["ellipsoid"] == "WGS84"
    with pytest.raises(ValueError, match="missing 1 requested HEALPix cell IDs"):
        th.open_harmonic_constants(tmp_path / "c.zarr", wanted, require_all_cells=True)
    wrong_level = th.make_cell_ids(cells.values, LEVEL + 1, "WGS84")
    with pytest.raises(ValueError, match="grid mismatch"):
        th.open_harmonic_constants(
            tmp_path / "c.zarr", wrong_level, require_all_cells=True
        )
    with pytest.raises(ValueError, match="mismatch"):
        th.open_harmonic_constants(tmp_path / "c.zarr", ellipsoid="sphere")


def test_level_required():
    ids = xr.DataArray(np.array([1, 2], "uint64"), dims="cells", attrs={})
    with pytest.raises(ValueError, match="level"):
        th.cell_centers(ids)


def test_missing_ellipsoid_is_wgs84_with_a_warning():
    from pangeo_fish.dggs import MissingEllipsoidWarning

    ids = xr.DataArray(np.array([1, 2], "uint64"), dims="cells", attrs={"level": 10})
    with pytest.warns(MissingEllipsoidWarning, match="not recorded"):
        lon, lat = th.cell_centers(ids)
    expected = th.cell_centers(ids.assign_attrs(ellipsoid="WGS84"))
    np.testing.assert_array_equal(lat, expected[1])
    # a recorded sphere is not the default
    sphere = th.cell_centers(ids.assign_attrs(ellipsoid="sphere"))
    assert not np.array_equal(lat, sphere[1])


def _linear_latlon(field, lat, lon, constituents=("M2",)):
    """Lat/lon constants dataset from a complex field (lat, lon)."""
    values = np.broadcast_to(field, (len(constituents),) + field.shape)
    return th._latlon_constants(
        values, list(constituents), lat, lon, np.ones(field.shape, bool), {}
    )


def test_sphere_vs_wgs84_cells():
    lat = np.arange(50.0, 53.5, 1 / 30)
    lon = np.arange(1.5, 5.0, 1 / 30)
    field = lat[:, None] + 0j * lon[None, :]  # real part = latitude
    src = _linear_latlon(field, lat, lon)
    for ellipsoid in ("WGS84", "sphere"):
        cells = region_cells(ellipsoid=ellipsoid)
        out = th.constants_to_healpix(src, cells)
        _, lat_c = th.cell_centers(cells)
        np.testing.assert_allclose(out["tide_real"].values[0], lat_c, atol=1e-9)
        assert out["cell_ids"].attrs["ellipsoid"] == ellipsoid
    # same ids, different ellipsoid: the centres differ by ~0.125 degrees at 51 N
    ids = region_cells(ellipsoid="WGS84")
    sphere = th.make_cell_ids(ids.values, LEVEL, "sphere")
    dlat = th.cell_centers(ids)[1] - th.cell_centers(sphere)[1]
    assert 0.10 < np.abs(dlat).mean() < 0.14
    const = th.constants_to_healpix(src, ids)
    with pytest.raises(ValueError, match="mismatch"):
        th.select_constants(const, cell_ids=sphere)


# --------------------------------------------------------------------------
# resampling
# --------------------------------------------------------------------------


def _amphidrome_source(lon0=3.2, lat0=51.7):
    lat = np.arange(51.0, 52.5, 1 / 30)
    lon = np.arange(2.0, 4.6, 1 / 30)
    x = (lon[None, :] - lon0) * np.cos(np.radians(lat0))
    y = lat[:, None] - lat0
    return lat, lon, 2.0 * (x + 1j * y)  # amplitude 0 at the amphidrome


def test_amphidrome_complex_resampling():
    lat, lon, field = _amphidrome_source()
    src = _linear_latlon(field, lat, lon)
    cells = region_cells(level=12, lon=(3.0, 3.4), lat=(51.55, 51.85))
    out = th.constants_to_healpix(src, cells)
    lon_c, lat_c = th.cell_centers(cells)
    expected = 2.0 * ((lon_c - 3.2) * np.cos(np.radians(51.7)) + 1j * (lat_c - 51.7))
    np.testing.assert_allclose(th.as_complex(out).values[0], expected, atol=1e-9)


def test_amplitude_phase_interpolation_fails():
    """Why the resampling uses complex values: amplitude/phase breaks at the wrap."""
    from scipy.interpolate import RegularGridInterpolator

    lat, lon, field = _amphidrome_source()
    cells = region_cells(level=12, lon=(3.0, 3.4), lat=(51.55, 51.85))
    lon_c, lat_c = th.cell_centers(cells)
    pts = np.c_[lat_c, lon_c]
    amp = RegularGridInterpolator((lat, lon), np.abs(field))(pts)
    pha = RegularGridInterpolator((lat, lon), np.angle(field))(pts)
    expected = 2.0 * ((lon_c - 3.2) * np.cos(np.radians(51.7)) + 1j * (lat_c - 51.7))
    assert np.abs(amp * np.exp(1j * pha) - expected).max() > 0.05


def test_land_renormalisation_and_fill():
    lat = np.arange(51.0, 52.5, 1 / 30)
    lon = np.arange(2.0, 4.6, 1 / 30)
    field = np.full((lat.size, lon.size), 0.5 + 0.5j)
    src = _linear_latlon(field, lat, lon)
    src["mask"] = (("lat", "lon"), lon[None, :] < 3.0 + 0 * lat[:, None])
    cells = region_cells()
    lon_c, _ = th.cell_centers(cells)
    out = th.constants_to_healpix(src, cells)
    c = th.as_complex(out).values[0]
    ok = np.isfinite(c)
    np.testing.assert_allclose(c[ok], 0.5 + 0.5j)  # no dilution by land zeros
    assert ok[lon_c < 2.95].all() and not ok[lon_c > 3.1].any()
    filled = th.as_complex(
        th.constants_to_healpix(src, cells, fill_distance_km=8)
    ).values[0]
    newly = np.isfinite(filled) & ~ok
    assert newly.any() and np.allclose(filled[newly], 0.5 + 0.5j)
    assert not np.isfinite(filled[lon_c > 3.3]).any()


def test_fes_style_amplitude_phase_input():
    lat = np.arange(51.0, 52.0, 1 / 16)
    lon = np.arange(-2.0, 2.0, 1 / 16) % 360  # FES files use 0..360
    amp_cm = np.full((2, lat.size, lon.size), 150.0)
    phase = np.empty_like(amp_cm)
    phase[0] = 359.0
    phase[1] = 1.0
    phase[:, :, ::2] = np.array([1.0, 359.0])[:, None, None]  # wrap between neighbours
    amp_cm[:, 0, 0] = np.nan  # land
    src = th.latlon_constants_from_amplitude_phase(
        amp_cm, phase, ["M2", "S2"], lat, lon, amplitude_scale=0.01
    )
    assert src["lon"].values.min() < 0 and not src["mask"].values.all()
    cells = region_cells(lon=(-1.5, 1.5), lat=(51.2, 51.8))
    out = th.constants_to_healpix(src, cells)
    c = th.as_complex(out).values
    np.testing.assert_allclose(np.abs(c), 1.5 * np.cos(np.radians(1.0)), rtol=1e-3)
    np.testing.assert_allclose(np.angle(c), 0.0, atol=np.radians(1.01))


def test_tmd_reader_rebases_s1(tmp_path):
    pytest.importorskip("pyfes")
    lat = np.array([51.0, 51.5])
    lon = np.array([2.0, 2.5])
    names = ["m2", "s1"]
    v0 = [OTPS_V0_1992["M2"], 0.0]  # OTPS uses V0(S1) = 0, pyfes 180 degrees
    shape = (2, lat.size, lon.size)
    ds = xr.Dataset(
        {
            "hRe": (("constituents", "lat", "lon"), np.ones(shape)),
            "hIm": (("constituents", "lat", "lon"), np.zeros(shape)),
            "mask": (("lat", "lon"), np.ones(shape[1:])),
            "phase": (("constituents", "lon"), np.repeat(np.array(v0)[:, None], 2, 1)),
        },
        coords={
            "lat": lat,
            "lon": lon,
            "constituents": (
                "constituents",
                [1, 2],
                {"constituent_order": " ".join(names)},
            ),
        },
    )
    out = th.latlon_constants_from_tmd(ds)
    c = (out["tide_real"] + 1j * out["tide_imag"]).values
    assert np.allclose(np.degrees(np.angle(c[0])), 0.0, atol=0.05)
    assert np.allclose(np.abs(np.degrees(np.angle(c[1]))), 180.0, atol=0.05)


# --------------------------------------------------------------------------
# writer compatible with merge_tide_with_total
# --------------------------------------------------------------------------


def test_writer_roundtrip_with_merge(tmp_path, synthetic_astronomy):
    tide = pytest.importorskip("pangeo_fish.tide")
    cells = region_cells()
    const = random_constants(cells)
    record = _synthetic_record(const, 40, days=3)
    lik = th.still_tag_tide_likelihood(record, const, sigma=0.3)
    with pytest.raises(ValueError, match="behav_found"):
        th.write_tide_pdf_healpix(lik, tmp_path, behav_found=[0, 1])
    th.write_tide_pdf_healpix(lik, tmp_path, behav_found=[0, 1, 0])

    total = xr.Dataset(
        {"pdf": (("time", "cells"), np.full((3, cells.size), 1.0 / cells.size))},
        coords={
            "time": lik.time.values,
            "cell_ids": ("cells", cells.values, cells.attrs),
        },
        attrs={"sources": ["temperature"]},
    )
    total.to_zarr(tmp_path / "total_pdf.zarr", zarr_format=2, consolidated=True)
    merged, tide_mask, behav_mask = tide.merge_tide_with_total(tmp_path)
    np.testing.assert_allclose(merged["pdf_tide"].values, lik["pdf"].values)
    assert (tide_mask.values == 1).all()  # merge broadcasts it over cells
    assert (behav_mask.isel(cells=0).values == [0, 1, 0]).all()


@pytest.mark.parametrize(
    ("level", "tide_ellipsoid", "total_ellipsoid", "mismatch"),
    [
        (2, "WGS84", "WGS84", None),
        (3, "WGS84", "WGS84", "level"),
        (2, "WGS84", "sphere", "ellipsoid"),
        # a store that records no ellipsoid (an earlier version, computed on a sphere)
        # is not the same grid as one that records any ellipsoid
        (2, "WGS84", None, "ellipsoid"),
        (2, "sphere", None, "ellipsoid"),
    ],
)
def test_merge_tide_matches_cell_ids_and_grid(
    tmp_path, level, tide_ellipsoid, total_ellipsoid, mismatch
):
    from pangeo_fish.tide import merge_tide_with_total

    times = pd.date_range("2024-01-01", periods=8)
    likelihood = xr.Dataset(
        {
            "pdf": (("time", "cells"), np.tile([[0.1, 0.9], [0.8, 0.2]], (4, 1))),
            "ocean_mask": ("cells", [True, True]),
            "tide_found": ("time", np.ones(len(times))),
        },
        coords={
            "time": times,
            "cell_ids": th.make_cell_ids([1, 2], 2, tide_ellipsoid),
        },
    )
    th.write_tide_pdf_healpix(likelihood, tmp_path, behav_found=[0, 1] * 4)
    total_cells = th.make_cell_ids([2, 1], level, total_ellipsoid or "sphere")
    if total_ellipsoid is None:
        total_cells.attrs.pop("ellipsoid")
    total = xr.Dataset(
        {
            "pdf": (("time", "cells"), np.tile([[0.3, 0.7], [0.4, 0.6]], (4, 1))),
            "pdf_bathy": (("time", "cells"), np.tile([[0.6, 0.4]], (8, 1))),
        },
        coords={"time": times, "cell_ids": total_cells},
    )
    total.to_zarr(
        tmp_path / "total_pdf.zarr",
        zarr_format=2,
        consolidated=True,
        encoding={"pdf_bathy": {"chunks": (2, 2)}},
    )

    if mismatch:
        with pytest.raises(ValueError, match=f"grid mismatch for {mismatch}"):
            merge_tide_with_total(tmp_path)
        return

    merged, _, _ = merge_tide_with_total(tmp_path)
    np.testing.assert_array_equal(merged.cell_ids, total.cell_ids)
    np.testing.assert_array_equal(merged.pdf, total.pdf)
    np.testing.assert_array_equal(merged.pdf_tide, likelihood.pdf[:, ::-1])
    merged.to_zarr(tmp_path / "merged.zarr", zarr_format=2, consolidated=True)
    expected_bathy = total.pdf_bathy.assign_coords(
        cell_ids=total.cell_ids.assign_attrs(ellipsoid=tide_ellipsoid)
    )
    with xr.open_zarr(tmp_path / "merged.zarr") as written:
        xr.testing.assert_identical(
            written.pdf_bathy.drop_vars("has_pdf_tide"), expected_bathy
        )


@pytest.mark.parametrize("use_xarray", [False, True])
def test_writer_aligns_behaviour_dates(tmp_path, use_xarray):
    times = pd.date_range("2024-01-01", periods=3)
    likelihood = xr.Dataset(
        {
            "pdf": (("time", "cells"), [[1.0], [1.0], [1.0]]),
            "ocean_mask": ("cells", [True]),
            "tide_found": ("time", [1, 0, 1]),
        },
        coords={"time": times, "cell_ids": th.make_cell_ids([1], 2, "WGS84")},
    )
    flags = pd.Series([0, 0, 1], index=times[::-1])
    wrong_dates = pd.Series(flags.values, index=flags.index + pd.Timedelta(days=1))
    if use_xarray:
        flags = xr.DataArray(flags, dims="time", coords={"time": flags.index})
        wrong_dates = xr.DataArray(
            wrong_dates, dims="time", coords={"time": wrong_dates.index}
        )
    with pytest.raises(ValueError, match="behav_found.*each likelihood time"):
        th.write_tide_pdf_healpix(likelihood, tmp_path, behav_found=wrong_dates)
    store = th.write_tide_pdf_healpix(likelihood, tmp_path, behav_found=flags)
    with xr.open_zarr(store) as written:
        np.testing.assert_array_equal(written.behav_found.values, [1, 0, 0])


# --------------------------------------------------------------------------
# model-based detection, harmonic analysis, misfit, storage
# --------------------------------------------------------------------------


def test_model_based_detection(synthetic_astronomy):
    cells = region_cells()
    const = random_constants(cells, seed=11)
    record = _synthetic_record(const, 60, days=4, noise=0.03)
    # day 2: flat record (no tide), day 3: noise only (no tide of any cell)
    rng = np.random.default_rng(0)
    day2 = (record.index > "2023-08-02T00:00") & (record.index <= "2023-08-03T00:00")
    day3 = (record.index > "2023-08-03T00:00") & (record.index <= "2023-08-04T00:00")
    record[day2] = 19.0
    record[day3] = 19.0 + rng.normal(0, 0.5, day3.sum())
    lik = th.still_tag_tide_likelihood(record, const, sigma=0.3, detection_ratio=0.5)
    assert lik["tide_found"].values.tolist() == [1, 0, 0, 1]
    allowed = lik["ocean_mask"].values
    for k in (1, 2):
        np.testing.assert_allclose(
            lik["pdf"].isel(time=k).values[allowed], 1 / allowed.sum()
        )
    assert lik["best_rms"].isel(time=0) < 0.1 < lik["no_tide_rms"].isel(time=0)
    # without detection every window with data is used
    plain = th.still_tag_tide_likelihood(record, const, sigma=0.3)
    assert plain["tide_found"].values.tolist() == [1, 1, 1, 1]


def test_harmonic_analysis_recovers_constants():
    pytest.importorskip("pyfes")
    cells = region_cells()[:1]
    names = ["M2", "S2", "K1", "O1"]
    const = random_constants(cells, names, seed=4)
    times = pd.date_range("2023-08-01", periods=30 * 24 * 6, freq="10min")
    eta = th.predict_tide(const, times.values).values[:, 0]
    rng = np.random.default_rng(1)
    record = pd.Series(18.0 + eta + rng.normal(0, 0.02, times.size), index=times)
    ha = th.harmonic_analysis(record, names, freq=None)
    c_true = th.as_complex(const).values[:, 0]
    c_fit = (ha["tide_real"] + 1j * ha["tide_imag"]).values
    np.testing.assert_allclose(c_fit, c_true, atol=0.01)
    # hourly means (default): no phase shift, only the ~1 % box-average attenuation
    hourly = th.harmonic_analysis(record, names)
    c_hour = (hourly["tide_real"] + 1j * hourly["tide_imag"]).values
    np.testing.assert_allclose(np.angle(c_hour / c_true), 0, atol=np.radians(0.5))
    np.testing.assert_allclose(np.abs(c_hour / c_true), 1, atol=0.02)
    assert (
        abs(ha.attrs["mean_depth"] - 18.0) < 0.01 and ha.attrs["residual_rms"] < 0.025
    )
    # the misfit is ~0 at the true cell and larger elsewhere
    other = random_constants(region_cells()[:6], names, seed=9)
    for name in ("tide_real", "tide_imag"):
        other[name][:, 0] = const[name][:, 0]
    mis = th.constants_misfit(ha, other)
    assert mis.dims == ("cells",) and mis.values[0] < 0.01 < mis.values[1:].min()
    with pytest.raises(ValueError, match="Rayleigh"):
        th.harmonic_analysis(record[:"2023-08-10"], ["M2", "N2"])


def test_constants_misfit_latlon():
    lat = np.arange(51.0, 52.0, 0.1)
    lon = np.arange(2.0, 3.0, 0.1)
    field = (lon[None, :] - 2.5) + 1j * (lat[:, None] - 51.5)
    src = _linear_latlon(field, lat, lon)
    obs = xr.Dataset(
        {"tide_real": ("constituent", [0.0]), "tide_imag": ("constituent", [0.0])},
        coords={"constituent": ["m2"]},
    )
    mis = th.constants_misfit(obs, src)
    assert mis.dims == ("lat", "lon")
    i, j = np.unravel_index(int(np.argmin(mis.values)), mis.shape)
    assert abs(lat[i] - 51.5) < 0.06 and abs(lon[j] - 2.5) < 0.06


def test_write_harmonic_constants(tmp_path):
    cells = region_cells()
    const = random_constants(cells).isel(cells=slice(None, None, -1))  # unsorted
    th.write_harmonic_constants(const, tmp_path / "c.zarr", chunk_cells=100)
    out = th.open_harmonic_constants(tmp_path / "c.zarr")
    assert out["tide_real"].dtype == np.float32
    assert (np.diff(out["cell_ids"].values.astype(np.int64)) > 0).all()
    assert out["tide_real"].chunks == (
        (4,),
        tuple([100] * (cells.size // 100))
        + ((cells.size % 100,) if cells.size % 100 else ()),
    )
    back = th.select_constants(out, cell_ids=const["cell_ids"]).load()
    np.testing.assert_allclose(
        back["tide_real"].values, const["tide_real"].values, rtol=1e-6
    )


def test_hourly_means_at_mean_sample_time():
    times = pd.date_range("2023-08-01", periods=24 * 6, freq="10min")
    series = pd.Series(np.arange(times.size, dtype=float), index=times)
    out = th._bin_average(series, "1h")
    # intervals closed on the right, like the days: 00:00 alone, then 00:10..01:00
    assert out.index[0] == pd.Timestamp("2023-08-01 00:00")
    assert out.iloc[0] == 0.0
    assert out.index[1] == pd.Timestamp("2023-08-01 00:35")
    assert out.iloc[1] == 3.5
    tz = series.copy()
    tz.index = tz.index.tz_localize("UTC")
    assert th._bin_average(th._as_series(tz), "1h").index[1] == pd.Timestamp(
        "2023-08-01 00:35"
    )


# --------------------------------------------------------------------------
# review fixes: detection with a bathymetry bias, empty windows, alignment,
# partial windows, constituent names, bbox
# --------------------------------------------------------------------------


def test_detection_not_hidden_by_bathymetry_bias(synthetic_astronomy):
    cells = region_cells()
    const = random_constants(cells, seed=5)
    record = _synthetic_record(const, 123, days=3, noise=0.01)
    wc = np.full(cells.size, 20.0)  # 1 m deeper than the record mean everywhere
    lik = th.still_tag_tide_likelihood(
        record, const, sigma=0.3, water_column=wc, detection_ratio=0.5
    )
    assert (lik["tide_found"].values == 1).all()
    assert (lik["best_rms"] < 0.05).all()
    assert (lik["rms"].isel(cells=123) > 0.9).all()  # rms keeps the offset


def test_no_valid_sample_gives_uniform(synthetic_astronomy):
    cells = region_cells()
    const = random_constants(cells)
    record = _synthetic_record(const, 5, days=2)
    valid = pd.Series(False, index=record.index)
    lik = th.still_tag_tide_likelihood(record, const, sigma=0.3, valid=valid)
    assert (lik["tide_found"].values == 0).all()
    np.testing.assert_allclose(lik["pdf"].values, 1.0 / cells.size)
    with pytest.raises(ValueError, match="no samples"):
        th.still_tag_tide_likelihood(record.iloc[:0], const, sigma=0.3)


@pytest.mark.parametrize("missing", ["real", "imag", "ocean_mask", "water_column"])
def test_likelihood_rejects_no_eligible_cells(missing):
    cells = th.make_cell_ids([1, 2], 2, "WGS84")
    constants = th.harmonic_constants_dataset([[1j, 2j]], ["M2"], cells)
    depth = pd.Series([10.0, 10.0], index=pd.date_range("2024-01-01", periods=2))
    kwargs = {}
    if missing in ("real", "imag"):
        constants[f"tide_{missing}"][:] = np.nan
    elif missing == "ocean_mask":
        kwargs["ocean_mask"] = [False, False]
    else:
        kwargs["water_column"] = [np.nan, np.nan]
    with pytest.raises(ValueError, match="no eligible cells"):
        th.still_tag_tide_likelihood(depth, constants, sigma=0.3, **kwargs)


def test_likelihood_matches_averaged_prediction(synthetic_astronomy):
    cell_ids = th.make_cell_ids([1, 2], 2, "WGS84")
    times = pd.date_range("2024-01-01", periods=3 * 24 * 6, freq="10min")
    omega = np.radians(OMEGA_DEG_PER_HOUR["M2"])
    offsets = (np.arange(24) - 11.5) / 6
    attenuation = np.cos(omega * offsets).mean()
    constants = th.harmonic_constants_dataset(
        [[1 + 0j, attenuation + 0j]], ["M2"], cell_ids
    )
    tide = th.predict_tide(constants, times).isel(cells=0).to_series()
    valid = pd.Series(True, index=times)
    valid.iloc[:48] = False  # empty bins
    valid.iloc[67::29] = False  # irregular sampling within bins
    depth = 10.0 + tide
    depth.iloc[55::51] = np.nan

    lik = th.still_tag_tide_likelihood(
        depth, constants, sigma=0.1, valid=valid, freq="4h", time_step=None
    )
    assert lik.pdf.argmax("cells").item() == 0
    np.testing.assert_allclose(lik.rms.isel(cells=0), 0, atol=1e-12)


def test_harmonic_analysis_matches_averaged_basis(synthetic_astronomy, monkeypatch):
    constituents = ["M2"]
    monkeypatch.setattr(
        th,
        "_frequencies_rad_per_hour",
        lambda _: [np.radians(OMEGA_DEG_PER_HOUR["M2"])],
    )
    constants = th.harmonic_constants_dataset(
        [[0.8 + 0.6j]], constituents, th.make_cell_ids([1], 2, "WGS84")
    )
    times = pd.date_range("2024-01-01", periods=3 * 24 * 6, freq="10min")
    depth = 10 + th.predict_tide(constants, times).isel(cells=0).to_series()
    depth.iloc[:48] = np.nan
    depth.iloc[55::29] = np.nan

    fit = th.harmonic_analysis(depth, constituents, freq="4h")
    np.testing.assert_allclose(fit.tide_real, [0.8], atol=1e-12)
    np.testing.assert_allclose(fit.tide_imag, [0.6], atol=1e-12)
    assert fit.attrs["residual_rms"] < 1e-12


def test_per_cell_inputs_aligned_on_cell_ids(synthetic_astronomy):
    cells = region_cells()
    const = random_constants(cells, seed=5)
    record = _synthetic_record(const, 123, days=2)
    wc = np.full(cells.size, 30.0)
    wc[123] = 19.0
    mask = np.ones(cells.size, dtype=bool)
    mask[:20] = False
    ref = th.still_tag_tide_likelihood(
        record, const, sigma=0.3, water_column=wc, ocean_mask=mask
    )
    order = np.random.default_rng(0).permutation(cells.size)
    coords = {"cell_ids": ("cells", cells.values[order], cells.attrs)}
    shuffled = th.still_tag_tide_likelihood(
        record,
        const,
        sigma=0.3,
        water_column=xr.DataArray(wc[order], dims="cells", coords=coords),
        ocean_mask=xr.DataArray(mask[order], dims="cells", coords=coords),
    )
    np.testing.assert_allclose(shuffled["pdf"].values, ref["pdf"].values)
    with pytest.raises(ValueError, match="water_column"):
        th.still_tag_tide_likelihood(record, const, sigma=0.3, water_column=wc[:-1])
    missing = xr.DataArray(
        wc[:-1], dims="cells", coords={"cell_ids": ("cells", cells.values[:-1])}
    )
    with pytest.raises(ValueError, match="lacks 1 cells"):
        th.still_tag_tide_likelihood(record, const, sigma=0.3, water_column=missing)


def test_n_eff_scaled_by_window_coverage(synthetic_astronomy):
    cells = region_cells()
    const = random_constants(cells, seed=2)
    record = _synthetic_record(const, 10, days=2, noise=0.2)
    record = record[record.index < pd.Timestamp("2023-08-02T12:00")]  # 1.5 days
    lik = th.still_tag_tide_likelihood(record, const, sigma=0.4, n_eff=8)
    n = -2 * 0.4**2 * lik["log_likelihood"] / lik["rms"] ** 2
    np.testing.assert_allclose(n.isel(cells=0).values, [8.0, 4.0])


def test_predict_tide_modulation_names_any_case(synthetic_astronomy):
    const = random_constants(region_cells()[:5])
    times = pd.date_range("2023-08-01", periods=4, freq="1h")
    names = [str(c) for c in const[th.CONSTITUENT_DIM].values]
    mod = th.nodal_modulations(times, names[::-1])
    mod = mod.assign_coords({th.CONSTITUENT_DIM: [n.lower() for n in names[::-1]]})
    np.testing.assert_allclose(
        th.predict_tide(const, modulations=mod).values,
        th.predict_tide(const, times.values).values,
    )


def test_bbox_across_antimeridian_raises():
    bbox = {"latitude": [-10, 10], "longitude": [172, -172]}
    with pytest.raises(ValueError, match="antimeridian"):
        th._bbox_slices(np.arange(-20, 21.0), np.arange(-180, 180.0), bbox, 0.1)


@pytest.mark.parametrize("longitude", [3.97, 179.97])
def test_fes2022b_native_mesh_roundtrip(tmp_path, longitude):
    pytest.importorskip("pyfes")
    latitude = 35.0
    level = 12
    target_lon = (np.array([longitude, longitude + 1.2]) + 180) % 360 - 180
    cells = th.make_cell_ids(
        healpix_geo.nested.lonlat_to_healpix(
            target_lon, [latitude, latitude + 1.2], level, ellipsoid="WGS84"
        ),
        level,
        "WGS84",
    )
    corners = (longitude + np.array([-0.3, 0.3, 0.0]) + 180) % 360 - 180
    ds = xr.Dataset(
        {
            "lon": ("coordinates", corners),
            "lat": ("coordinates", latitude + np.array([-0.3, -0.3, 0.3])),
            "triangle": (("triangles", "three"), [[0, 1, 2]]),
            "lgp2": (("triangles", "six"), [np.arange(6)]),
            "M2_amplitude": ("lgp2_nodes", np.full(6, 150.0), {"units": "cm"}),
            "M2_phase": ("lgp2_nodes", np.full(6, 90.0), {"units": "degrees"}),
            "S2_amplitude": ("lgp2_nodes", np.full(6, 25.0), {"units": "cm"}),
            "S2_phase": ("lgp2_nodes", np.full(6, -90.0), {"units": "degrees"}),
        },
        attrs={"license": "https://example.org/data-license"},
    )
    source = tmp_path / "FES2022b_OceanTide_NSgrid.nc"
    ds.to_netcdf(source)

    result = th.fes2022b_constants_to_healpix(source, cells, ["s2", "m2"])
    np.testing.assert_array_equal(result.constituent.values, ["S2", "M2"])
    np.testing.assert_array_equal(result.cell_ids.values, cells.values)
    np.testing.assert_allclose(th.as_complex(result)[:, 0], [-0.25j, 1.5j], atol=1e-7)
    assert np.isnan(th.as_complex(result)[:, 1]).all().item()
    assert result.attrs["license"] == ds.attrs["license"]

    with pytest.raises(ValueError, match="missing from FES2022b"):
        th.fes2022b_constants_to_healpix(source, cells, ["O1"])
    sphere = th.make_cell_ids(cells.values, level, "sphere")
    with pytest.raises(ValueError, match="requires WGS84"):
        th.fes2022b_constants_to_healpix(source, sphere)


def test_window_is_the_hmm_step(synthetic_astronomy):
    """Label T is the start of the HMM step [T, T + 1 day), like ``hmm_time_steps``."""
    from pangeo_fish.time_steps import hmm_time_steps

    const = random_constants(region_cells()[:5], seed=5)
    record = _synthetic_record(const, 1, start="2023-08-01", days=3)
    lik = th.still_tag_tide_likelihood(record, const, sigma=0.3, freq=None)
    times = pd.DatetimeIndex(lik.time.values)
    assert times[0] == pd.Timestamp("2023-08-01")
    assert times[-1] == pd.Timestamp("2023-08-03")
    # 10 min samples, 144 per day, 00:00 in the day that starts there
    np.testing.assert_array_equal(lik.n_samples.values, [144, 144, 144])
    day = record[(record.index >= "2023-08-02") & (record.index < "2023-08-03")]
    assert len(day) == lik.n_samples.sel(time="2023-08-02").item()
    # the labels and windows are those of the HMM for a daily model labelled by start
    hmm = hmm_time_steps(times.values, time_label="start")
    np.testing.assert_array_equal(lik["time"].values, hmm["time"].values)
    np.testing.assert_array_equal(lik["time_bnds"].values, hmm["time_bnds"].values)


def test_merge_tide_with_stores_that_record_no_ellipsoid(tmp_path):
    """Two stores without an ellipsoid (earlier versions) can be merged, with a
    warning that the default is assumed; the merged data does not invent a record."""
    import shutil

    from pangeo_fish.dggs import MissingEllipsoidWarning
    from pangeo_fish.tide import merge_tide_with_total

    times = pd.date_range("2024-01-01", periods=8)
    likelihood = xr.Dataset(
        {
            "pdf": (("time", "cells"), np.tile([[0.1, 0.9], [0.8, 0.2]], (4, 1))),
            "ocean_mask": ("cells", [True, True]),
            "tide_found": ("time", np.ones(len(times))),
        },
        coords={"time": times, "cell_ids": th.make_cell_ids([1, 2], 2, "sphere")},
    )
    th.write_tide_pdf_healpix(likelihood, tmp_path, behav_found=[0, 1] * 4)
    # an earlier version did not record the ellipsoid, and kept the daily store in
    # ``tide_pdf_healpix.zarr``
    from pangeo_fish import runstore

    with runstore.open_source(tmp_path, "sources/tide") as daily:
        daily = daily.load().drop_encoding()
    daily["cell_ids"].attrs.pop("ellipsoid")
    shutil.rmtree(tmp_path / "sources")
    daily.to_zarr(tmp_path / "tide_pdf_healpix.zarr", zarr_format=2, consolidated=True)
    total_cells = th.make_cell_ids([2, 1], 2, "sphere")
    total_cells.attrs.pop("ellipsoid")
    total = xr.Dataset(
        {
            "pdf": (("time", "cells"), np.tile([[0.3, 0.7], [0.4, 0.6]], (4, 1))),
            "pdf_bathy": (("time", "cells"), np.tile([[0.6, 0.4]], (8, 1))),
        },
        coords={"time": times, "cell_ids": total_cells},
    )
    total.to_zarr(
        tmp_path / "total_pdf.zarr",
        zarr_format=2,
        consolidated=True,
        encoding={"pdf_bathy": {"chunks": (2, 2)}},
    )

    with pytest.warns(MissingEllipsoidWarning):
        merged, _, _ = merge_tide_with_total(tmp_path)

    assert "ellipsoid" not in merged["cell_ids"].attrs


# --------------------------------------------------------------------------
# swimming fish: multi-day harmonic constants (#418)
# --------------------------------------------------------------------------


@pytest.fixture
def synthetic_frequencies(monkeypatch):
    """Frequencies of the synthetic astronomy (no pyfes needed)."""
    monkeypatch.setattr(
        th,
        "_frequencies_rad_per_hour",
        lambda names: np.radians([OMEGA_DEG_PER_HOUR[n] for n in names]),
    )


def _constants_from_phases(phases_deg, amplitudes, s2=None):
    """Cells with given M2 phases/amplitudes (+ optional S2), small K1."""
    n = len(phases_deg)
    m2 = np.asarray(amplitudes) * np.exp(1j * np.radians(phases_deg))
    s2 = np.zeros(n, complex) if s2 is None else np.asarray(s2, complex)
    k1 = np.full(n, 0.1 + 0.05j)
    cells = th.make_cell_ids(np.arange(n, dtype="uint64"), 6, "WGS84")
    return th.harmonic_constants_dataset(
        np.vstack([m2, s2, k1]), ["M2", "S2", "K1"], cells
    )


def _swimming_record(const, cell, gain=0.7, days=12, noise=0.5, seed=1):
    """Depth of a fish at ``cell`` that damps the tide and dives with a 24 h cycle."""
    times = pd.date_range("2023-08-01T00:10", periods=days * 24 * 6, freq="10min")
    eta = th.predict_tide(const.isel(cells=[cell]), times.values).values[:, 0]
    hours = np.arange(times.size) / 6.0
    rng = np.random.default_rng(seed)
    diel = 2.0 * np.sin(2 * np.pi * hours / 24.0)
    return pd.Series(
        10.0 + gain * eta + diel + rng.normal(0, noise, times.size), index=times
    )


def test_harmonic_likelihood_peaks_at_true_cell(
    synthetic_astronomy, synthetic_frequencies
):
    phases = np.arange(0, 360, 15.0)
    const = _constants_from_phases(phases, np.full(phases.size, 1.5))
    true = 5
    record = _swimming_record(const, true)
    lik = th.harmonic_tide_likelihood(
        record, const, window="5D", time_step="1D", constituents=("M2", "K1")
    )
    found = lik["tide_found"].values == 1
    assert found.sum() >= 6
    np.testing.assert_allclose(lik["pdf"].sum("cells").values, 1.0)
    assert (lik["pdf"].argmax("cells").values[found] == true).all()
    np.testing.assert_allclose(lik["tag_phase"].values[found], phases[true], atol=15)
    # steps without a full window are uniform
    assert (lik["pdf"].isel(time=0).values == 1.0 / phases.size).all()


def test_harmonic_likelihood_is_a_daily_tide_store(
    synthetic_astronomy, synthetic_frequencies
):
    # what the Complete demo writes with tide_method="harmonic": the daily store
    # of write_tide_pdf_healpix, with the evidence of the found windows
    phases = np.arange(0, 360, 30.0)
    const = _constants_from_phases(phases, np.full(phases.size, 1.5))
    record = _swimming_record(const, 3)
    lik = th.harmonic_tide_likelihood(
        record, const, time_step="1D", constituents=("M2", "K1")
    )
    behav = xr.DataArray(
        np.zeros(lik.sizes["time"]), dims="time", coords={"time": lik["time"]}
    )
    daily = th.daily_tide_dataset(lik, behav)
    assert {"pdf", "ocean_mask", "tide_found", "has_likelihood"} <= set(daily)
    assert daily["tide_found"].sum() > 0
    np.testing.assert_array_equal(daily["has_likelihood"], daily["tide_found"])


def test_harmonic_likelihood_uniform_without_tide(
    synthetic_astronomy, synthetic_frequencies
):
    const = _constants_from_phases([0.0, 90.0, 180.0], [1.0, 1.0, 1.0])
    record = _swimming_record(const, 0, gain=0.0, noise=0.3)
    lik = th.harmonic_tide_likelihood(
        record, const, window="5D", time_step="1D", constituents=("M2", "K1")
    )
    assert (lik["tide_found"].values == 0).all()
    np.testing.assert_allclose(lik["pdf"].values, 1.0 / 3)


def test_harmonic_likelihood_cells_fitted_like_the_tag(
    synthetic_astronomy, synthetic_frequencies
):
    # same M2, different S2: a 4-day window cannot separate them, so the fitted
    # "M2" of the tag carries the S2 of its cell; the cells are fitted the same way
    s2 = [0.5 * np.exp(1j * np.radians(60)), 0.5 * np.exp(1j * np.radians(240))]
    const = _constants_from_phases([30.0, 30.0], [1.5, 1.5], s2=s2)
    record = _swimming_record(const, 1, gain=1.0, noise=0.2)
    lik = th.harmonic_tide_likelihood(
        record, const, window="4D", time_step="1D", constituents=("M2", "K1")
    )
    found = lik["tide_found"].values == 1
    assert found.sum() >= 5
    assert (lik["pdf"].argmax("cells").values[found] == 1).all()


def test_harmonic_likelihood_gain_bound(synthetic_astronomy, synthetic_frequencies):
    const = _constants_from_phases([30.0, 30.0], [1.5, 0.3])
    record = _swimming_record(const, 0, gain=1.0, noise=0.3)
    kwargs = dict(window="5D", time_step="1D", constituents=("M2", "K1"))
    free = th.harmonic_tide_likelihood(record, const, **kwargs)
    bound = th.harmonic_tide_likelihood(record, const, max_gain=1.0, **kwargs)
    found = free["tide_found"].values == 1
    # free gain: the same phase gives the same evidence; bounded: the weak cell loses
    np.testing.assert_allclose(free["pdf"].values[found], 0.5, atol=1e-9)
    assert (bound["pdf"].values[found, 0] > 0.99).all()


def test_harmonic_likelihood_rayleigh(synthetic_astronomy, synthetic_frequencies):
    const = _constants_from_phases([0.0], [1.0])
    record = _swimming_record(const, 0, days=6)
    with pytest.raises(ValueError, match="Rayleigh"):
        th.harmonic_tide_likelihood(
            record, const, window="4D", constituents=("M2", "S2")
        )


@pytest.mark.parametrize("errors", ["ar1", "bootstrap"])
def test_harmonic_analysis_standard_error(
    synthetic_astronomy, synthetic_frequencies, errors
):
    const = _constants_from_phases([40.0], [1.0])
    times = pd.date_range("2023-08-01T00:10", periods=20 * 24 * 6, freq="10min")
    eta = th.predict_tide(const, times.values).values[:, 0]
    rng = np.random.default_rng(4)
    noise = rng.normal(0, 0.6, times.size // 6).repeat(6)  # independent hourly noise
    fit = th.harmonic_analysis(
        pd.Series(eta + noise, index=times), ["M2", "K1"], errors=errors, n_boot=300
    )
    expected = 0.6 * np.sqrt(2 / (20 * 24))
    se = float(fit["standard_error"].sel(constituent="M2"))
    assert 0.6 * expected < se < 1.6 * expected
    assert fit.attrs["errors"] == errors
    with pytest.raises(ValueError, match="errors"):
        th.harmonic_analysis(pd.Series(eta, index=times), ["M2"], errors="other")


def test_harmonic_likelihood_valid(synthetic_astronomy, synthetic_frequencies):
    phases = np.arange(0, 360, 45.0)
    const = _constants_from_phases(phases, np.full(phases.size, 1.5))
    record = _swimming_record(const, 2)
    kwargs = dict(window="5D", time_step="1D", constituents=("M2", "K1"))
    none = th.harmonic_tide_likelihood(
        record, const, valid=pd.Series(False, index=record.index), **kwargs
    )
    assert (none["tide_found"].values == 0).all()
    np.testing.assert_allclose(none["pdf"].values, 1.0 / phases.size)
    assert none.attrs["constituents"] == "M2,K1"
    # the first half only: windows in the second half have no samples
    half = pd.Series(record.index < record.index[record.size // 2], index=record.index)
    part = th.harmonic_tide_likelihood(record, const, valid=half, **kwargs)
    found = part["tide_found"].values == 1
    assert found.any() and not found[-3:].any()
    assert (part["pdf"].argmax("cells").values[found] == 2).all()


def test_harmonic_likelihood_dask_matches_memory(
    synthetic_astronomy, synthetic_frequencies
):
    phases = np.arange(0, 360, 30.0)
    const = _constants_from_phases(phases, np.full(phases.size, 1.5))
    record = _swimming_record(const, 4)
    kwargs = dict(window="5D", time_step="1D", constituents=("M2", "K1"))
    eager = th.harmonic_tide_likelihood(record, const, **kwargs)
    lazy = th.harmonic_tide_likelihood(record, const.chunk({"cells": 5}), **kwargs)
    assert lazy["pdf"].chunks is not None
    np.testing.assert_allclose(lazy["pdf"].values, eager["pdf"].values, atol=1e-12)


def test_harmonic_errors_checked(synthetic_astronomy, synthetic_frequencies):
    const = _constants_from_phases([0.0], [1.0])
    record = _swimming_record(const, 0)
    with pytest.raises(ValueError, match="n_boot"):
        th.harmonic_tide_likelihood(
            record, const, window="5D", constituents=("M2", "K1"), n_boot=1
        )
    with pytest.raises(ValueError, match="n_boot"):
        th.harmonic_analysis(record, ["M2", "K1"], errors="bootstrap", n_boot=1)


def test_harmonic_analysis_ar1_red_noise(synthetic_astronomy, synthetic_frequencies):
    # AR(1) noise with r = 0.9 is red: its spectrum at M2 is far below that at
    # zero frequency, so the M2 standard error must not be inflated by (1+r)/(1-r)
    const = _constants_from_phases([40.0], [1.0])
    times = pd.date_range("2023-08-01T00:30", periods=30 * 24, freq="1h")
    eta = th.predict_tide(const, times.values).values[:, 0]
    fits, ses = [], []
    for seed in range(30):
        rng = np.random.default_rng(seed)
        noise = np.empty(times.size)
        noise[0] = rng.normal()
        for k in range(1, times.size):
            noise[k] = 0.9 * noise[k - 1] + np.sqrt(1 - 0.81) * rng.normal()
        fit = th.harmonic_analysis(
            pd.Series(eta + 0.5 * noise, index=times), ["M2", "K1"], errors="ar1"
        )
        m2 = fit.sel(constituent="M2")
        fits.append(complex(m2["tide_real"]) + 1j * float(m2["tide_imag"]))
        ses.append(float(m2["standard_error"]))
    fits = np.asarray(fits)
    spread = np.sqrt(0.5 * (np.var(fits.real) + np.var(fits.imag)))
    assert 0.7 * spread < np.mean(ses) < 1.5 * spread


def test_compute_tide_likelihoods_harmonic(synthetic_astronomy, synthetic_frequencies):
    """``"harmonic"`` is stored like the other methods, without a water column."""
    from pangeo_fish import tide

    phases = np.arange(0, 360, 15.0)
    const = _constants_from_phases(phases, np.full(phases.size, 1.5))
    record = _swimming_record(const, 5)
    kwargs = dict(window="5D", time_step="1D", constituents=("M2", "K1"))
    out = tide.compute_tide_likelihoods(
        record, const, "harmonic", harmonic_kwargs=kwargs
    )
    assert list(out) == ["harmonic"]
    direct = th.harmonic_tide_likelihood(record, const, **kwargs)
    xr.testing.assert_equal(out["harmonic"]["pdf"], direct["pdf"])
    found = out["harmonic"]["tide_found"].values == 1
    assert found.sum() >= 6
    assert (out["harmonic"]["pdf"].argmax("cells").values[found] == 5).all()
    # the daily store of the run takes it as it takes the still-tag likelihood
    daily = th.daily_tide_dataset(out["harmonic"], np.zeros(direct.sizes["time"]))
    assert {"pdf", "tide_found", "has_likelihood", "behav_found"} <= set(daily)


def test_compute_tide_likelihoods_harmonic_takes_the_labels_of_still_kwargs(
    synthetic_astronomy, synthetic_frequencies
):
    from pangeo_fish import tide

    phases = np.arange(0, 360, 30.0)
    const = _constants_from_phases(phases, np.full(phases.size, 1.5))
    record = _swimming_record(const, 2)
    base = dict(window="5D", constituents=("M2", "K1"))
    daily = tide.compute_tide_likelihoods(
        record,
        const,
        ["harmonic"],
        still_kwargs=dict(time_step="1D", window="25h"),
        harmonic_kwargs=base,
    )["harmonic"]
    assert daily.attrs["window"] == "5D"  # the window of the still tag is not taken
    assert np.diff(daily["time"].values).max() == np.timedelta64(1, "D")
    own = tide.compute_tide_likelihoods(
        record,
        const,
        ["harmonic"],
        still_kwargs=dict(time_step="1D"),
        harmonic_kwargs=base | dict(time_step="2D"),
    )["harmonic"]
    assert np.diff(own["time"].values).max() == np.timedelta64(2, "D")


def test_tide_method_names_include_harmonic():
    from pangeo_fish import tide

    assert "harmonic" in tide.TIDE_METHODS
    assert "harmonic" in tide.STORABLE_TIDE_METHODS
    with pytest.raises(ValueError, match="harmonic"):
        tide.compute_tide_likelihoods(None, None, "nope")
    with pytest.raises(ValueError, match="distinct"):
        tide.compute_tide_likelihoods(None, None, ("harmonic", "harmonic"))


def test_harmonic_tide_method_checks(recwarn):
    from pangeo_fish import tide

    tide.check_tide_method("harmonic")
    tide.check_tide_sigma("harmonic", 2.0)
    assert not recwarn.list
    with pytest.warns(UserWarning, match="ignored by tide_method='harmonic'"):
        tide.check_tide_sigma("harmonic", 1.0)
