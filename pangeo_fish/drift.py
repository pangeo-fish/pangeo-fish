"""Where was a floating tag at an earlier time? A Lagrangian backtrack from a found position.

A tag that pops off (or is shed by a dead fish) drifts at the surface until it strands.
When the record stops at the pop-off and the tag is found long afterwards, the found
position is not the position of the animal: the tag was carried there by currents, wind
and waves. This module estimates the position at the pop-off by running particles
*backward in time* from the found position (issue #292, "Geolocate the tag, not only
the live fish") and turns the particle cloud into a probability on the leaves of a
mixed-level grid, ready to be used as the final-position term of the HMM (the same
``kind="likelihood"`` as :py:func:`pangeo_fish.leaf_terms.gaussian_likelihood_on_leaves`).

The steps are three independent functions:

1. :py:func:`prepare_drift_forcing` puts the forcing (currents, wind, Stokes drift) on
   the grid of the currents and on one regular time axis.
2. :py:func:`backtrack_drift` runs Parcels (``parcels>=4``, optional dependency,
   ``pip install pangeo-fish[drift]``) backward in time. A particle moves with
   ``current + Stokes drift + windage * wind`` plus a random walk. The windage of each
   particle is drawn from a range, the release dates (the unknown date of the
   stranding) are spread over a window, each with a prior weight.
3. :py:func:`particles_on_leaves` counts the weighted particles in the cells of one
   coarse level and spreads each cell uniformly over the water of the leaves it holds,
   so that the result does not depend on the leaf sizes. The mass that falls outside the
   leaf set (land, outside the zone) is reported, not renormalised away.

Everything is on a stated ellipsoid (``"WGS84"`` by default). Parcels only knows a
spherical mesh (one radius, 6366707 m by default) to turn metres into degrees, so the
displacement of each step is rescaled to the ellipsoid by the factors ``R/N(lat)``
(longitude) and ``R/M(lat)`` (latitude), with ``N`` and ``M`` the prime-vertical and
meridional radii of curvature at the geodetic latitude of the particle: a velocity in
m/s moves the particle by the same number of metres as on the ellipsoid (tested against
``pyproj.Geod``). The radius of the Parcels sphere cancels out. The start cells are
chosen with geodesic distances on the ellipsoid and the cell lookup of the result is
done with ``healpix_geo`` on the ellipsoid of the leaf set.

What the result is *not*: the particle cloud is a model of the drift, not a measured
position. Its width is dominated by the unknown stranding date and by the windage,
which the caller must state and compare.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

from pangeo_fish.mixed import read_leaf_set

CELLS = "cells"

#: Names of the variables of the forcing datasets.
DEFAULT_NAMES = {
    "currents": ("uo", "vo"),
    "wind": ("eastward_wind", "northward_wind"),
    "stokes": ("VSDX", "VSDY"),
}


def _find_coord(ds, names, what):
    for name in names:
        if name in ds.coords or name in ds.dims:
            return name
    raise ValueError(
        f"{what}: none of {names} found in the coordinates {list(ds.coords)}"
    )


def _horizontal(da, depth_index=0):
    """The 3-D array ``(time, lat, lon)`` of a forcing variable, with names ``time/lat/lon``."""
    if "depth" in da.dims:
        da = da.isel(depth=depth_index, drop=True)
    for old, new in (
        (_find_coord(da, ("latitude", "lat"), "latitude"), "lat"),
        (_find_coord(da, ("longitude", "lon"), "longitude"), "lon"),
    ):
        if old != new:
            da = da.rename({old: new})
    extra = set(da.dims) - {"time", "lat", "lon"}
    if extra:
        raise ValueError(f"unexpected dimensions {sorted(extra)} in {da.name!r}")
    return da.transpose("time", "lat", "lon").sortby("lat").sortby("lon")


#: Copernicus Marine datasets of the forcing, with the variables to read (the choices
#: of 2026-12: the North-West Shelf reanalysis, the global wave reanalysis whose
#: Stokes drift is on 0.2 degrees and 3 h, the L4 wind). The 1.5 km NWS wave
#: reanalysis is far too large for a backtrack over many months (about 55 GB for the
#: North Sea and a year, and slow to read in strides).
FORCING_DATASETS = {
    "currents": {
        "dataset_id": "cmems_mod_nws_phy-uv_my_7km-3D_P1D-m",
        "variables": ["uo", "vo"],
        "minimum_depth": 0.0,
        "maximum_depth": 0.5,
    },
    "wind": {
        "dataset_id": "cmems_obs-wind_glo_phy_my_l4_0.125deg_PT1H",
        "variables": ["eastward_wind", "northward_wind"],
    },
    "stokes": {
        "dataset_id": "cmems_mod_glo_wav_my_0.2deg_PT3H-i",
        "variables": ["VSDX", "VSDY"],
    },
}


def fetch_drift_forcing(directory, *, bbox, start, end, datasets=None, overwrite=False):
    """Download the forcing of a backtrack with ``copernicusmarine.subset``.

    Only the area ``bbox`` and the period are fetched (the login of
    ``copernicusmarine`` is used, never asked for). A file that exists is kept unless
    ``overwrite``.

    Parameters
    ----------
    directory : path-like
        Where the NetCDF files are written (``<name>.nc``).
    bbox : mapping
        ``longitude`` and ``latitude``, each ``(minimum, maximum)`` in degrees.
    start, end : datetime-like
        The period (UTC).
    datasets : mapping, optional
        ``{name: kwargs of copernicusmarine.subset}`` replacing
        :py:data:`FORCING_DATASETS` (names ``currents``, ``wind``, ``stokes``; ``None``
        as a value leaves one out).

    Returns
    -------
    dict
        ``{name: path}`` of the files, to open with :py:func:`xarray.open_dataset`.
    """
    from pathlib import Path

    import copernicusmarine

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    chosen = {**FORCING_DATASETS, **(datasets or {})}
    paths = {}
    for name, kwargs in chosen.items():
        if kwargs is None:
            continue
        path = directory / f"{name}.nc"
        if not path.exists() or overwrite:
            copernicusmarine.subset(
                **kwargs,
                minimum_longitude=float(bbox["longitude"][0]),
                maximum_longitude=float(bbox["longitude"][1]),
                minimum_latitude=float(bbox["latitude"][0]),
                maximum_latitude=float(bbox["latitude"][1]),
                start_datetime=pd.Timestamp(start).isoformat(),
                end_datetime=pd.Timestamp(end).isoformat(),
                output_directory=str(directory),
                output_filename=path.name,
                overwrite=True,
                disable_progress_bar=True,
            )
        paths[name] = path
    return paths


def prepare_drift_forcing(
    currents,
    wind=None,
    stokes=None,
    *,
    start,
    end,
    step="3h",
    names=None,
):
    """Put the forcing on the grid of the currents and on one regular time axis.

    The result has the variables ``U``, ``V`` (current plus Stokes drift, m/s: what the
    water surface does) and ``Uw``, ``Vw`` (the 10 m wind, m/s: multiplied by the
    windage of each particle), plus the boolean ``water`` (``lat``, ``lon``: where the
    currents are defined at the first time). Wind and Stokes drift are interpolated to
    the grid of the currents (linearly in space and time); where they are missing
    (outside their domain, near the coast) they are zero. Land of the currents has zero
    velocity, and the particles do not enter it (see :py:func:`backtrack_drift`).

    Parameters
    ----------
    currents, wind, stokes : xarray.Dataset or None
        Datasets of the currents (``uo``, ``vo``, any depth dimension is reduced to its
        first level, i.e. the surface), of the wind at 10 m (``eastward_wind``,
        ``northward_wind``) and of the Stokes drift (``VSDX``, ``VSDY``), with the
        coordinates ``time`` and ``latitude``/``longitude`` (or ``lat``/``lon``).
        ``wind`` and ``stokes`` may be ``None``. Longitudes are in -180..180.
    start, end : datetime-like
        The time span (UTC) the particles will cross, both included.
    step : str
        Time step of the common axis (default ``"3h"``).
    names : mapping, optional
        ``{"currents": (u, v), "wind": (u, v), "stokes": (u, v)}`` variable names,
        :py:data:`DEFAULT_NAMES` where missing.

    Returns
    -------
    xarray.Dataset
        Float32 variables ``U``, ``V``, ``Uw``, ``Vw`` on ``(time, lat, lon)``,
        ``water`` on ``(lat, lon)``.
    """
    names = {**DEFAULT_NAMES, **(names or {})}
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if not start < end:
        raise ValueError(f"start {start} must be before end {end}")
    times = pd.date_range(start, end, freq=step)
    if times[-1] < end:
        times = times.append(pd.DatetimeIndex([times[-1] + pd.Timedelta(step)]))
    uo, vo = (_horizontal(currents[n]) for n in names["currents"])
    for da, what in ((uo, "currents"),):
        if da.time.min() > start or da.time.max() < end:
            raise ValueError(
                f"the {what} cover {da.time.min().values} to {da.time.max().values}, not"
                f" {start} to {end}"
            )
    grid = {"lat": uo["lat"], "lon": uo["lon"]}

    def _on_grid(da, what):
        da = _horizontal(da)
        if da.time.size and (da.time.min() > start or da.time.max() < end):
            raise ValueError(
                f"the {what} cover {da.time.min().values} to {da.time.max().values}, not"
                f" {start} to {end}"
            )
        da = da.interp(time=times, **grid, kwargs={"fill_value": None})
        return da.fillna(0.0)

    water = uo.isel(time=0, drop=True).notnull() & vo.isel(time=0, drop=True).notnull()
    out = {
        "U": uo.interp(time=times).fillna(0.0),
        "V": vo.interp(time=times).fillna(0.0),
    }
    if stokes is not None:
        su, sv = (_on_grid(stokes[n], "Stokes drift") for n in names["stokes"])
        out["U"] = out["U"] + su
        out["V"] = out["V"] + sv
    if wind is not None:
        wu, wv = (_on_grid(wind[n], "wind") for n in names["wind"])
        out["Uw"], out["Vw"] = wu, wv
    else:
        out["Uw"], out["Vw"] = xr.zeros_like(out["U"]), xr.zeros_like(out["V"])
    ds = xr.Dataset({k: v.astype("float32") for k, v in out.items()})
    ds["water"] = water
    ds["U"].attrs = {
        "long_name": "eastward current plus Stokes drift",
        "units": "m s-1",
    }
    ds["V"].attrs = {
        "long_name": "northward current plus Stokes drift",
        "units": "m s-1",
    }
    ds["Uw"].attrs = {"long_name": "eastward wind at 10 m", "units": "m s-1"}
    ds["Vw"].attrs = {"long_name": "northward wind at 10 m", "units": "m s-1"}
    return ds


def _geod(ellipsoid):
    import pyproj

    if ellipsoid != "WGS84":
        raise ValueError(f"only the ellipsoid 'WGS84' is supported, got {ellipsoid!r}")
    return pyproj.Geod(ellps="WGS84")


def start_cells(forcing, lon, lat, *, radius_km=15.0, sigma_km=5.0, ellipsoid="WGS84"):
    """Water cells of the forcing near a (coastal) position, with their weights.

    A tag is found on a beach, which a coarse model grid calls land. The start of the
    backtrack is spread over the water cells of ``forcing["water"]`` within
    ``radius_km`` (geodesic distance on ``ellipsoid``) with a Gaussian weight of
    standard deviation ``sigma_km``. When no water cell is that close, the nearest one
    is used alone.

    Returns
    -------
    tuple of numpy.ndarray
        ``(lon, lat, weight)`` of the cell centres; the weights sum to 1.
    """
    water = forcing["water"]
    glon, glat = np.meshgrid(water["lon"].values, water["lat"].values)
    ok = water.values
    geod = _geod(ellipsoid)
    _, _, dist = geod.inv(
        np.full(glon.shape, lon), np.full(glon.shape, lat), glon, glat
    )
    dist = np.where(ok, dist / 1000.0, np.inf)
    if not np.isfinite(dist).any():
        raise ValueError("the forcing has no water cell")
    near = dist <= radius_km
    if not near.any():
        i = np.unravel_index(np.argmin(dist), dist.shape)
        return np.array([glon[i]]), np.array([glat[i]]), np.array([1.0])
    w = np.where(near, np.exp(-0.5 * (dist / sigma_km) ** 2), 0.0)[near]
    return glon[near], glat[near], w / w.sum()


def _kernels():
    from parcels import StatusCode

    def DeleteOutside(particles, fieldset):  # pragma: no cover
        out = (
            (particles.x < fieldset.x_min)
            | (particles.x > fieldset.x_max)
            | (particles.y < fieldset.y_min)
            | (particles.y > fieldset.y_max)
        )
        particles.state = np.where(out, StatusCode.Delete, particles.state)

    def WindDrift(particles, fieldset):  # pragma: no cover
        uw, vw = fieldset.UVw[
            particles.t, particles.z, particles.y, particles.x, particles
        ]
        particles.dx += particles.windage * uw * particles.dt
        particles.dy += particles.windage * vw * particles.dt

    def EllipsoidScale(particles, fieldset):  # pragma: no cover
        # Parcels turns metres into degrees on a sphere of radius R (u / (R cos(lat))
        # for longitude, v / R for latitude). On the ellipsoid one degree of longitude
        # is N cos(lat) * pi / 180 metres and one degree of latitude is M * pi / 180,
        # with N the prime-vertical and M the meridional radius of curvature at the
        # (geodetic) latitude of the particle. The factors R/N and R/M turn the
        # spherical displacement of the whole step (advection, windage and random
        # walk) into the ellipsoidal one.
        sin2 = np.sin(particles.y * np.pi / 180.0) ** 2
        w = np.sqrt(1.0 - fieldset.ecc2 * sin2)
        n_radius = fieldset.sma / w
        m_radius = fieldset.sma * (1.0 - fieldset.ecc2) / w**3
        particles.dx = particles.dx * (fieldset.sphere_radius / n_radius)
        particles.dy = particles.dy * (fieldset.sphere_radius / m_radius)

    def SlideAlongCoast(particles, fieldset):  # pragma: no cover
        # A tag does not come from the land. If the step ends in a land cell, keep the
        # component of the step that stays in water (the along-shore one, the
        # cross-shore one is blocked); if both components alone are in water keep the
        # larger one; if neither is, the particle does not move.
        x, y, t, z = particles.x, particles.y, particles.t, particles.z
        dx, dy = particles.dx, particles.dy
        wet_both = fieldset.Water[t, z, y + dy, x + dx, particles] >= 0.5
        wet_x = fieldset.Water[t, z, y, x + dx, particles] >= 0.5
        wet_y = fieldset.Water[t, z, y + dy, x, particles] >= 0.5
        x_larger = np.abs(dx) * np.cos(y * np.pi / 180.0) >= np.abs(dy)
        keep_x = wet_x & (~wet_y | x_larger)
        keep_y = wet_y & ~keep_x
        particles.dx = np.where(wet_both | keep_x, dx, 0.0)
        particles.dy = np.where(wet_both | keep_y, dy, 0.0)

    return DeleteOutside, WindDrift, EllipsoidScale, SlideAlongCoast


def backtrack_drift(
    forcing,
    lon,
    lat,
    release_times,
    end_time,
    *,
    release_weights=None,
    windage=(0.0, 0.04),
    diffusivity=10.0,
    n_particles=500,
    dt="1h",
    seed=0,
    start_radius_km=15.0,
    start_sigma_km=5.0,
    margin_cells=2,
    ellipsoid="WGS84",
):
    """Run particles backward in time from a found position (Parcels).

    Each particle is released at one of ``release_times`` (the unknown date of the
    stranding), at a water cell near ``(lon, lat)`` (:py:func:`start_cells`), and moved
    backward to ``end_time`` with ``current + Stokes drift + windage * wind`` (fourth
    order Runge-Kutta, ``dt`` backward) and a random walk of uniform diffusivity; the
    displacement is converted from metres to degrees on the ellipsoid (see the module
    docstring). A step that would end in a land cell of the currents is not taken as it
    is: the particle keeps the component of the step that stays in water (it slides
    along the coast, the cross-shore component is blocked) and does not move if neither
    component does (a tag does not come from the land). A particle that leaves the
    domain of the forcing (less ``margin_cells``) is deleted and counted in ``lost``.

    Parameters
    ----------
    forcing : xarray.Dataset
        From :py:func:`prepare_drift_forcing`; it must cover ``[end_time,
        max(release_times)]``.
    lon, lat : float
        The found position (degrees).
    release_times : array-like of datetime
        Candidate dates of the stranding, all after ``end_time``.
    end_time : datetime-like
        The time at which the position is wanted (the pop-off).
    release_weights : array-like, optional
        Prior weight of each release date (normalised); default equal.
    windage : float or (float, float)
        Fraction of the 10 m wind that moves the tag, a range from which each particle
        draws uniformly (a few percent for a floating object), or a fixed value.
    diffusivity : float
        Horizontal diffusivity (m2/s) of the random walk (sub-grid mixing).
    n_particles : int
        Particles per release date.
    dt : str or timedelta
        Time step (the sign is chosen: backward).
    seed : int
        Seed of the random numbers (start cells, windage, random walk).

    Returns
    -------
    xarray.Dataset
        On the dimension ``particle`` (survivors): ``lon``, ``lat`` at ``end_time``,
        ``start_lon``, ``start_lat`` (the found position, jittered in its cell),
        ``release_time``, ``windage``, ``weight`` (sums to ``1 - lost``),
        ``on_land`` (the end cell is land of the currents). Attributes: ``lost`` (the
        weight of the deleted particles), ``end_time``, ``ellipsoid``.
    """
    try:
        import parcels
        from parcels import FieldSet, Particle, ParticleSet, StatusCode, Variable
        from parcels.convert import copernicusmarine_to_sgrid
        from parcels.kernels import AdvectionRK4, DiffusionUniformKh
    except ImportError as error:  # pragma: no cover
        raise ImportError(
            "backtrack_drift needs parcels>=4: pip install 'pangeo-fish[drift]'"
        ) from error

    release_times = pd.DatetimeIndex(pd.to_datetime(np.atleast_1d(release_times)))
    end_time = pd.Timestamp(end_time)
    if (release_times <= end_time).any():
        raise ValueError(
            "every release time must be after end_time (the backtrack runs backward)"
        )
    ftimes = pd.DatetimeIndex(forcing["time"].values)
    if ftimes[0] > end_time or ftimes[-1] < release_times.max():
        raise ValueError(
            f"the forcing covers {ftimes[0]} to {ftimes[-1]}, the backtrack needs"
            f" {end_time} to {release_times.max()}"
        )
    if release_weights is None:
        release_weights = np.ones(release_times.size)
    release_weights = np.asarray(release_weights, dtype="float64")
    if release_weights.shape != release_times.shape or (release_weights < 0).any():
        raise ValueError("release_weights must be non-negative, one per release time")
    release_weights = release_weights / release_weights.sum()
    lo, hi = (windage, windage) if np.isscalar(windage) else windage
    if not 0 <= lo <= hi:
        raise ValueError(
            f"windage must be a fraction or an ordered range, got {windage}"
        )

    rng = np.random.default_rng(seed)
    np.random.seed(
        int(rng.integers(2**31 - 1))
    )  # parcels draws its random walk from numpy
    c_lon, c_lat, c_w = start_cells(
        forcing,
        lon,
        lat,
        radius_km=start_radius_km,
        sigma_km=start_sigma_km,
        ellipsoid=ellipsoid,
    )
    n_rel = release_times.size
    cell = rng.choice(c_lon.size, size=(n_rel, n_particles), p=c_w)
    dlon = float(np.abs(np.diff(forcing["lon"].values)).mean())
    dlat = float(np.abs(np.diff(forcing["lat"].values)).mean())
    # a particle starts anywhere in its cell, not on its centre
    x0 = c_lon[cell] + rng.uniform(-0.5, 0.5, cell.shape) * dlon
    y0 = c_lat[cell] + rng.uniform(-0.5, 0.5, cell.shape) * dlat
    wind_fraction = rng.uniform(lo, hi, cell.shape)
    t0 = np.broadcast_to(release_times.values[:, None], cell.shape)
    weight = np.broadcast_to((release_weights / n_particles)[:, None], cell.shape)

    ds = forcing[["U", "V", "Uw", "Vw"]].copy()
    ds["Water"] = forcing["water"].astype("float32").expand_dims(time=forcing["time"])
    for v in ds.data_vars:
        ds[v].encoding = {}
    ds["lat"].attrs.update(units="degrees_north", standard_name="latitude", axis="Y")
    ds["lon"].attrs.update(units="degrees_east", standard_name="longitude", axis="X")
    ds["time"].attrs.update(axis="T", standard_name="time")
    sgrid = copernicusmarine_to_sgrid(
        fields={
            "U": ds["U"],
            "V": ds["V"],
            "Uw": ds["Uw"],
            "Vw": ds["Vw"],
            "Water": ds["Water"],
        }
    )
    fieldset = FieldSet.from_sgrid_conventions(
        sgrid, vector_fields={"UV": ("U", "V"), "UVw": ("Uw", "Vw")}
    )
    fieldset.add_constant_field("Kh_zonal", float(diffusivity))
    fieldset.add_constant_field("Kh_meridional", float(diffusivity))
    geod = _geod(ellipsoid)
    fieldset.add_context("sma", float(geod.a))
    fieldset.add_context("ecc2", float(geod.es))
    fieldset.add_context("sphere_radius", float(fieldset.mesh.radius))
    fieldset.add_context("x_min", float(forcing["lon"].min()) + margin_cells * dlon)
    fieldset.add_context("x_max", float(forcing["lon"].max()) - margin_cells * dlon)
    fieldset.add_context("y_min", float(forcing["lat"].min()) + margin_cells * dlat)
    fieldset.add_context("y_max", float(forcing["lat"].max()) - margin_cells * dlat)

    pclass = Particle.add_variable(Variable("windage", dtype=np.float32, initial=0.0))
    pset = ParticleSet(
        fieldset,
        pclass=pclass,
        x=x0.ravel(),
        y=y0.ravel(),
        z=np.zeros(x0.size),
        t=np.asarray(t0.ravel(), dtype="datetime64[ns]"),
        windage=wind_fraction.ravel().astype("float32"),
        particle_ids=np.arange(x0.size),
    )
    DeleteOutside, WindDrift, EllipsoidScale, SlideAlongCoast = _kernels()
    pset.execute(
        [
            DeleteOutside,
            AdvectionRK4,
            WindDrift,
            DiffusionUniformKh,
            EllipsoidScale,
            SlideAlongCoast,
        ],
        dt=-pd.Timedelta(dt).to_timedelta64(),
        endtime=np.datetime64(end_time.to_datetime64(), "ns"),
        verbose_progress=False,
    )
    ids = np.asarray(pset.particle_id)
    x, y = np.asarray(pset.x, dtype="float64"), np.asarray(pset.y, dtype="float64")
    w_all = weight.ravel()
    alive = np.zeros(w_all.size, dtype=bool)
    alive[ids] = True
    lost = float(w_all[~alive].sum())
    ix = np.abs(forcing["lon"].values[None, :] - x[:, None]).argmin(axis=1)
    iy = np.abs(forcing["lat"].values[None, :] - y[:, None]).argmin(axis=1)
    on_land = ~forcing["water"].values[iy, ix]
    out = xr.Dataset(
        {
            "lon": ("particle", x),
            "lat": ("particle", y),
            "start_lon": ("particle", x0.ravel()[ids]),
            "start_lat": ("particle", y0.ravel()[ids]),
            "release_time": ("particle", t0.ravel()[ids]),
            "windage": ("particle", wind_fraction.ravel()[ids]),
            "weight": ("particle", w_all[ids]),
            "on_land": ("particle", on_land),
        },
        attrs={
            "lost": lost,
            "end_time": str(end_time),
            "ellipsoid": ellipsoid,
            "parcels": parcels.__version__ if hasattr(parcels, "__version__") else "",
            "diffusivity_m2_s": float(diffusivity),
            "windage_range": [float(lo), float(hi)],
            "seed": int(seed),
        },
    )
    return out


def _leaf_area(zuniq, ellipsoid):
    import healpix_analyse

    return np.asarray(
        healpix_analyse.leaf_area(zuniq=zuniq, ellipsoid=ellipsoid), dtype="float64"
    )


def particles_on_leaves(grid, lon, lat, weight=None, *, level=9):
    """Probability of the leaves from a cloud of weighted particles.

    The particles are counted in the cells of HEALPix ``level`` (on the ellipsoid of the
    leaf set, with ``healpix_geo``), and the mass of a cell is spread uniformly over
    the *water* of the leaves it contains (leaf area times its water share, none on
    blocked leaves), so that coarse and fine leaves are treated alike and the Monte
    Carlo noise of a few thousand particles is smoothed to the size of a cell (level 9
    is about 13 km). The mass of a cell that the leaves do not cover (outside the zone,
    land leaves, land inside the cell) is lost to the zone and returned as
    ``outside_mass``; it is not renormalised away, because it is information.

    Parameters
    ----------
    grid : xarray.Dataset or pangeo_fish.mixed.LeafSet
        The leaf set. All its leaves must be at ``level`` or finer.
    lon, lat : array-like
        Particle positions (degrees).
    weight : array-like, optional
        Weight of each particle, default equal; normalised to sum 1.
    level : int
        HEALPix level of the counting cells (default 9).

    Returns
    -------
    xarray.Dataset
        ``mass`` (probability of the leaf, summing to ``1 - outside_mass``),
        ``likelihood`` (``kind="likelihood"``: mass per water area, normalised to sum
        1 over the leaves, the within-leaf mean to use as ``final``) and
        ``water_area`` (m2), on ``cells`` with the coordinate ``zuniq`` of the grid.
        Attributes: ``outside_mass``, ``level``, ``ellipsoid``, ``n_particles``.
    """
    import healpix_geo.nested as hgn

    leaves = (
        grid
        if hasattr(grid, "zuniq") and hasattr(grid, "levels")
        else read_leaf_set(grid)
    )
    if int(leaves.levels.min()) < level:
        raise ValueError(
            f"level={level} is finer than the coarsest leaf (level {int(leaves.levels.min())}):"
            " use a level not above the leaves"
        )
    lon, lat = np.asarray(lon, dtype="float64"), np.asarray(lat, dtype="float64")
    if lon.shape != lat.shape or lon.ndim != 1:
        raise ValueError("lon and lat must be 1-D arrays of the same length")
    w = np.ones(lon.size) if weight is None else np.asarray(weight, dtype="float64")
    if w.shape != lon.shape or (w < 0).any() or not w.sum() > 0:
        raise ValueError(
            "weight must be non-negative, one per particle, with a positive sum"
        )
    w = w / w.sum()
    cells = np.asarray(
        hgn.lonlat_to_healpix(lon, lat, level, ellipsoid=leaves.ellipsoid),
        dtype="uint64",
    )
    uniq, inverse = np.unique(cells, return_inverse=True)
    cell_mass = np.bincount(inverse, weights=w)
    shift = (2 * (leaves.levels - level)).astype("uint64")
    parent = leaves.ids.astype("uint64") >> shift
    pos = np.searchsorted(uniq, parent)
    pos_c = np.minimum(pos, uniq.size - 1)
    hit = uniq[pos_c] == parent
    parent_unique, parent_back = np.unique(parent, return_inverse=True)
    parent_zuniq = np.asarray(
        hgn.to_zuniq(parent_unique, np.full(parent_unique.shape, level, dtype="uint8")),
        dtype="uint64",
    )
    parent_area = _leaf_area(parent_zuniq, leaves.ellipsoid)[parent_back]
    area = _leaf_area(leaves.zuniq, leaves.ellipsoid)
    wet = np.ones(len(leaves)) if leaves.wet_fraction is None else leaves.wet_fraction
    water_area = np.where(leaves.blocked, 0.0, area * wet)
    mass = np.where(hit, cell_mass[pos_c], 0.0) * water_area / parent_area
    with np.errstate(divide="ignore", invalid="ignore"):
        density = np.where(water_area > 0, mass / water_area, 0.0)
    total = density.sum()
    likelihood = density / total if total > 0 else density
    coord = ("cells", leaves.zuniq, {"ellipsoid": leaves.ellipsoid})
    out = xr.Dataset(
        {
            "mass": ("cells", mass, {"kind": "mass"}),
            "likelihood": ("cells", likelihood, {"kind": "likelihood"}),
            "water_area": ("cells", water_area, {"units": "m2"}),
        },
        coords={"zuniq": coord},
        attrs={
            "outside_mass": float(max(0.0, 1.0 - mass.sum())),
            "level": int(level),
            "ellipsoid": leaves.ellipsoid,
            "n_particles": int(lon.size),
        },
    )
    return out
