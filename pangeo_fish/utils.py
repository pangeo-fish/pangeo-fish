import warnings

import cf_xarray  # noqa: F401
import more_itertools
import numpy as np
import xarray as xr
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeRemainingColumn,
)

__all__ = [
    "clear_attrs",
    "postprocess_depth",
    "normalize",
    "temporal_resolution",
    "progress_status",
    "geodesic_distance",
    "haversine_distance",
    "ellipsoid_params",
    "ellipsoid_radius",
    "authalic_radius",
    "cell_size_rad",
    "cell_size_km",
    "reindex_ds",
]


def clear_attrs(obj, variables=None):
    # TODO: remove this after figuring out how to port this to upstream xarray
    new_obj = obj.copy()
    new_obj.attrs.clear()

    if variables is None:
        variables = []
    elif variables == "all":
        variables = list(getattr(new_obj, "variables", new_obj.coords))

    for name in more_itertools.always_iterable(variables):
        new_obj[name].attrs.clear()
    return new_obj


def postprocess_depth(ds):
    # TODO: remove this as it is unused
    new_names = {
        detected: standard
        for standard, (detected,) in ds.cf.standard_names.items()
        if detected in ds.coords
    }
    return ds.rename(new_names)


def normalize(obj, dim):
    return obj / obj.sum(dim=dim)


def _detect_dims(ds, guesses):
    for guess in guesses:
        try:
            coords = ds.cf[guess]
        except KeyError:
            continue

        return list(coords.dims)

    return None


def _detect_spatial_dims(
    ds, guesses=[["Y", "X"], ["latitude", "longitude"], ["x", "y"]]
):
    spatial_dims = _detect_dims(ds, guesses)
    if spatial_dims is None:
        raise ValueError(
            "could not determine spatial dimensions. Try"
            " calling `.cf.guess_coord_axis()` on the dataset."
        )

    return spatial_dims


def _detect_temporal_dims(ds, guesses=["T", "time"]):
    temporal_dims = _detect_dims(ds, guesses)
    if temporal_dims is None:
        raise ValueError(
            "could not determine temporal dimensions. Try"
            " calling `.cf.guess_coord_axis()` on the dataset."
        )

    return temporal_dims


def temporal_resolution(time):
    import pandas as pd
    from pandas.tseries.frequencies import to_offset

    freq = xr.infer_freq(time)
    timedelta = pd.Timedelta(to_offset(freq))
    units = timedelta.unit

    return xr.DataArray(
        timedelta.to_numpy().astype("float"), dims=None, attrs={"units": units}
    )


def progress_status(sequence):
    progress = Progress(
        SpinnerColumn(),
        TextColumn("{task.fields[label]}"),
        BarColumn(),
        TimeRemainingColumn(),
        transient=True,
    )

    with progress:
        task_id = progress.add_task(
            "computations", total=len(sequence), label="starting up"
        )
        for item in sequence:
            progress.update(task_id, advance=0, label=item)
            yield item
            progress.update(task_id, advance=1, label=item)


def ellipsoid_params(ellipsoid=None) -> dict:
    """Parameters of a HEALPix ``ellipsoid`` (name, mapping or xdggs object).

    The ellipsoid is read with :py:func:`pangeo_fish.dggs.resolve_ellipsoid`: names
    in any case and the parameter spellings of xdggs 0.7 are accepted, and ``None``
    gives the default ellipsoid.
    """
    import healpix_geo as hg

    from pangeo_fish.dggs import resolve_ellipsoid

    ellipsoid = resolve_ellipsoid(ellipsoid, stacklevel=3)
    if isinstance(ellipsoid, str):
        return hg.ellipsoid.resolve(ellipsoid)
    return dict(ellipsoid)


def ellipsoid_radius(ellipsoid=None) -> float:
    """Return the radius (in meters) implied by a HEALPix ``ellipsoid``.

    Parameters
    ----------
    ellipsoid : str, dict, xdggs.ellipsoid.Sphere or xdggs.ellipsoid.Ellipsoid, optional
        The ellipsoid the grid was built on. ``None`` is taken as ``"WGS84"``, with a
        :py:class:`pangeo_fish.dggs.MissingEllipsoidWarning`.

    Returns
    -------
    radius : float
        The sphere radius, or the semi-major axis for an ellipsoid, in meters.
    """
    params = ellipsoid_params(ellipsoid)

    radius = params.get("radius", params.get("semimajor_axis"))
    if radius is None:
        raise ValueError(f"cannot determine the Earth radius from {ellipsoid!r}")

    return float(radius)


def authalic_radius(ellipsoid=None) -> float:
    """Return the radius (in meters) of the sphere with the same area as ``ellipsoid``.

    HEALPix cells have equal areas on this sphere, so it is the radius that relates
    the angles of the grid to distances (``distance = angle * radius``): the one
    conversion of the movement scale ``sigma`` between km and radians (see
    :py:mod:`pangeo_fish.hmm.legacy_radians`). For a sphere it is the radius, for WGS84
    6371007.18 m.

    Parameters
    ----------
    ellipsoid : str, dict, xdggs.ellipsoid.Sphere or xdggs.ellipsoid.Ellipsoid, optional
        The ellipsoid the grid was built on. ``None`` is taken as ``"WGS84"``, with a
        :py:class:`pangeo_fish.dggs.MissingEllipsoidWarning`.
    """
    params = ellipsoid_params(ellipsoid)

    if "radius" in params:
        return float(params["radius"])

    a = params.get("semimajor_axis")
    if a is None:
        raise ValueError(f"cannot determine the Earth radius from {ellipsoid!r}")
    a = float(a)
    if params.get("inverse_flattening") is not None:
        f = 1 / float(params["inverse_flattening"])
    elif params.get("semiminor_axis") is not None:
        f = 1 - float(params["semiminor_axis"]) / a
    else:
        raise ValueError(f"cannot determine the flattening of {ellipsoid!r}")

    e2 = f * (2 - f)
    if e2 == 0:
        return a
    e = np.sqrt(e2)
    # authalic latitude factor q at the pole (Snyder 1987, eq. 3-12)
    q_p = (1 - e2) * (1 / (1 - e2) + np.log((1 + e) / (1 - e)) / (2 * e))
    return float(a * np.sqrt(q_p / 2))


def cell_size_rad(level: int) -> float:
    """Mean HEALPix cell size at ``level``, in radians of the unit sphere.

    The square root of the cell area, ``sqrt(pi / 3) / 2**level``. Multiply by a
    radius for a length; for the cell size of an ellipsoid in km use
    :py:func:`cell_size_km`.
    """
    return float(np.sqrt(np.pi / 3) / 2 ** int(level))


def cell_size_km(level: int, ellipsoid: str = "WGS84") -> float:
    """Mean HEALPix cell size at ``level``, in km, on ``ellipsoid``.

    The square root of the equal cell area given by
    :py:func:`healpix_analyse.healpix_cell_area` (the surface of the ellipsoid
    divided by ``12 * 4**level``): about 6.37 km at level 10 on WGS84.

    Parameters
    ----------
    level : int
        HEALPix refinement level.
    ellipsoid : str, default: "WGS84"
        Name of the ellipsoid of the grid, as for ``healpix-geo``.
    """
    from healpix_analyse import healpix_cell_area

    return float(np.sqrt(healpix_cell_area(int(level), ellipsoid=ellipsoid)) / 1000)


def _geod(ellipsoid=None):
    """``pyproj.Geod`` of a HEALPix ``ellipsoid`` (the grid's ellipsoid, not a sphere).

    ``None`` is the default ellipsoid (WGS84), see :py:func:`ellipsoid_params`.
    """
    import pyproj

    params = ellipsoid_params(ellipsoid)
    if "radius" in params:
        return pyproj.Geod(a=float(params["radius"]), f=0.0)
    a = float(params["semimajor_axis"])
    if params.get("inverse_flattening") is not None:
        return pyproj.Geod(a=a, rf=float(params["inverse_flattening"]))
    if params.get("semiminor_axis") is not None:
        return pyproj.Geod(a=a, b=float(params["semiminor_axis"]))
    raise ValueError(f"cannot determine the flattening of {ellipsoid!r}")


def geodesic_distance(lon1, lat1, lon2, lat2, ellipsoid=None):
    """Geodesic distance (in meters) between points, on an ellipsoid.

    The distance is measured along the geodesic of the ellipsoid (``pyproj.Geod``),
    like the distances between cell centres of ``healpix_geo.nested.geodesic_distances``
    used by the movement model, and not along a great circle of a sphere.

    Parameters
    ----------
    lon1, lat1, lon2, lat2 : float or array-like
        Longitudes and latitudes in degrees (broadcast against each other).
    ellipsoid : str, dict, xdggs.ellipsoid.Sphere or xdggs.ellipsoid.Ellipsoid, optional
        The ellipsoid of the grid, as for :py:func:`ellipsoid_radius`. ``None`` is
        taken as ``"WGS84"``, with a :py:class:`pangeo_fish.dggs.MissingEllipsoidWarning`.

    Returns
    -------
    float or numpy.ndarray
        The distance in meters.
    """
    geod = _geod(ellipsoid)
    lon1, lat1, lon2, lat2 = np.broadcast_arrays(
        *(np.asarray(v, dtype=float) for v in (lon1, lat1, lon2, lat2))
    )
    _, _, distance = geod.inv(lon1, lat1, lon2, lat2)
    return float(distance) if np.ndim(distance) == 0 else np.asarray(distance)


def haversine_distance(
    lon1: float, lon2: float, lat1: float, lat2: float, radius: float | None = None
):
    """Distance in kilometers between two points (deprecated).

    Deprecated: use :py:func:`geodesic_distance` (meters, on the ellipsoid of the
    grid). This wrapper returns the WGS84 geodesic distance in kilometers; the
    argument order (``lon1, lon2, lat1, lat2``) is kept for compatibility. It no
    longer measures a great circle on a sphere, so ``radius`` is ignored.

    Parameters
    ----------
    lon1, lon2, lat1, lat2 : float
        Longitudes and latitudes in degrees.
    radius : float, optional
        Ignored.

    Returns
    -------
    float
        The geodesic distance on WGS84 in kilometers.
    """
    warnings.warn(
        "haversine_distance is deprecated: use pangeo_fish.utils.geodesic_distance "
        "(meters, on the ellipsoid of the grid, argument order lon1, lat1, lon2, lat2)",
        DeprecationWarning,
        stacklevel=2,
    )
    if radius is not None:
        warnings.warn(
            "haversine_distance: radius is ignored, the distance is geodesic on WGS84",
            DeprecationWarning,
            stacklevel=2,
        )
    return geodesic_distance(lon1, lat1, lon2, lat2, "WGS84") / 1000.0


def reindex_ds(ds: xr.Dataset, key: str):
    """
    Reindex a dataset by using an existing variable or coordinate as a new dimension to index into time.
    Parameters
    ----------
    ds : xarray.Dataset
        A dataset with a "time" dimension and an existing coordinate or variable `key`.
    key : str
        The name of the coordinate or variable in `ds` that contains the mapping. **It must align with time.**
    Returns
    -------
    xarray.Dataset
        `ds` reindexed with `key`.
    Notes
    -----
    Since the reindexing replaces the "time" index (found in the original `ds`), time-based selections won't be possible on the returned dataset.
    """

    if key not in ds:
        raise ValueError(f'"{key}" not found in dataset.')

    data = ds[key]

    if data.dims != ("time",):
        raise ValueError(f"\"{key}\" must be aligned with the 'time' dimension.")

    indexer = xr.DataArray(
        np.arange(ds.sizes["time"]), dims=key, coords={key: (key, data.values)}
    )

    return ds.isel(time=indexer).set_index({key: key})
