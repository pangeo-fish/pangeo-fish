"""
Module for computing probability distributions from acoustic detections.
"""

import flox.xarray
import healpix_geo as hpg
import numpy as np
import pandas as pd
import xarray as xr
from xhealpixify.conversions import geographic_to_cartesian

from pangeo_fish import utils
from pangeo_fish.cf import bounds_to_bins
from pangeo_fish.dggs import resolve_ellipsoid, zuniq_ellipsoid


def _unit_vector_to_lonlat(vector, ellipsoid=None):
    """Station unit vector -> (lon, lat) in degrees, whatever the grid ellipsoid.

    The station vectors are built from the deployment longitude and latitude on the
    unit sphere (``geographic_to_cartesian``), so their spherical longitude and
    latitude *are* the station coordinates. They are read back directly. On an
    ellipsoidal grid the latitude is already the geodetic latitude that
    ``healpix_geo`` expects: converting it a second time moved the station about
    20 km towards the pole at mid-latitudes (0 at the equator).

    ``ellipsoid`` is not used; it may be a name or the dictionary of parameters
    that xdggs 0.7 resolves it to.
    """
    x, y, z = (float(v) for v in vector)
    norm = np.sqrt(x * x + y * y + z * z)
    lon = np.degrees(np.arctan2(y, x))
    lat = np.degrees(np.arcsin(np.clip(z / norm, -1.0, 1.0)))
    return float(lon), float(lat)


def count_detections(detections, by):
    """Count the amount of detections by interval

    Parameters
    ----------
    detections : xarray.Dataset
        The detections for a specific tag
    by
        The values to group by. Can be anything that ``flox`` accepts.

    Returns
    -------
    count : xarray.Dataset
        The counts per interval

    See Also
    --------
    flox.xarray.xarray_reduce
    xarray.Dataset.groupby
    """
    if "bounds" in getattr(by, "dims", []):
        # cf_xarray lists the same bounds variable under every key of its
        # coordinate (e.g. "time" and, with ``standard_name="time"``, "T"), so
        # count the bounds variables, not the keys.
        bounds_vars = sorted(
            {name for names in by.cf.bounds.values() for name in names}
        )
        if len(bounds_vars) != 1:
            raise ValueError("cannot find a valid bounds variable")

        bounds_var = bounds_vars[0]
        bins_var = f"{bounds_var.removesuffix('_bounds')}_bins"
        by = bounds_to_bins(by)[bins_var]

    # flox compares the raw integer values of the times with the bin edges and
    # only bins correctly in datetime64[ns] (with pandas 2, even us detections
    # against us bins fall in no bin). pandas >= 3 reads CSV times as
    # datetime64[us], so bring both the detections and the bins to ns.
    ns = np.dtype("datetime64[ns]")
    if np.issubdtype(detections["time"].dtype, np.datetime64) and (
        detections["time"].dtype != ns
    ):
        detections = detections.assign_coords(time=detections["time"].astype(ns))
    bins_index = by.to_index() if isinstance(by, xr.DataArray) else by
    if (
        isinstance(bins_index, pd.IntervalIndex)
        and np.issubdtype(bins_index.dtype.subtype, np.datetime64)
        and bins_index.dtype.subtype != ns
    ):
        bins_index = pd.IntervalIndex.from_arrays(
            bins_index.left.astype(ns),
            bins_index.right.astype(ns),
            closed=bins_index.closed,
        )
        by = by.copy(data=bins_index) if isinstance(by, xr.DataArray) else bins_index

    count_on = (
        detections[["deployment_id"]]
        .assign(count=lambda ds: xr.ones_like(ds["deployment_id"], dtype=int))
        .set_coords(["deployment_id"])
    )

    isbin = [False, isinstance(by, pd.IntervalIndex)]

    result = flox.xarray.xarray_reduce(
        count_on,
        "deployment_id",
        "time",
        expected_groups=(None, by),
        isbin=isbin,
        func="sum",
        fill_value=0,
    )

    return result.drop_vars(["time"]).assign_coords({"time": by["time"].variable})


def _cells_key(grid):
    """``"zuniq"`` for a mixed-level leaf set, ``"cell_ids"`` for a one-level grid."""
    return "zuniq" if "zuniq" in grid.coords else "cell_ids"


def _grid_ellipsoid(grid):
    """The ellipsoid recorded on the cells of ``grid`` (``None``: not recorded)."""
    if _cells_key(grid) == "zuniq":
        return zuniq_ellipsoid(grid)
    info = getattr(grid.dggs, "grid_info", None)
    return getattr(info, "ellipsoid", None) or grid["cell_ids"].attrs.get("ellipsoid")


def deployment_reception_masks(
    stations,
    grid,
    buffer_size,
    method="keep",
    dims=["cells"],
    ellipsoid=None,
):
    key = _cells_key(grid)
    if ellipsoid is None:
        ellipsoid = _grid_ellipsoid(grid)
    rot = {
        "lat": grid[key].attrs.get("lat", 0),
        "lon": grid[key].attrs.get("lon", 0),
    }
    if method != "keep":
        raise ValueError(
            f"method must be 'keep', got {method!r}: 'recompute' rebuilt the cell ids "
            "from the rotated (x, y) grid of the legacy healpy grids and cannot work "
            "with the HEALPix cells grids"
        )

    cell_ids = grid[key]

    positions = geographic_to_cartesian(
        lon=stations["deploy_longitude"],
        lat=stations["deploy_latitude"],
        rot=rot,
        dim="deployment_id",
    )

    if dims == ["cells"]:
        masks = buffer_points_cells(
            cell_ids,
            positions,
            buffer_size=buffer_size.m_as("m"),
            # a leaf set has one level per leaf: no single nside
            nside=1 if key == "zuniq" else 2**cell_ids.dggs.grid_info.level,
            factor=2**16,
            intersect=True,
            ellipsoid=ellipsoid,
        )
    else:
        raise ValueError("dims should be 'cells'")

    return masks.drop_vars([key])


def buffer_points_cells(
    cell_ids,
    positions,
    *,
    buffer_size,
    nside,
    ellipsoid=None,
    sphere_radius=None,
    factor=4,
    intersect=False,
):
    """Select the cells within a circular buffer around the given positions.

    ``buffer_size`` is in meters. Unless ``sphere_radius`` (meters) is given, it is
    converted to an angle with the radius implied by ``ellipsoid``: the sphere radius,
    or the semi-major axis (see :py:func:`pangeo_fish.utils.ellipsoid_radius`).
    """
    if ellipsoid is None:
        ellipsoid = cell_ids.attrs.get("ellipsoid")
    # the grid does not always record its ellipsoid: use the default one
    ellipsoid = resolve_ellipsoid(ellipsoid)
    if sphere_radius is None:
        sphere_radius = utils.ellipsoid_radius(ellipsoid)

    def _buffer_masks(
        cell_ids, vector, nside, radius, factor=4, intersect=False, ellipsoid=ellipsoid
    ):
        radius_deg = np.degrees(radius)
        depth = int(np.log2(nside))
        vector_ang = _unit_vector_to_lonlat(vector, ellipsoid)
        if leaf_mode:
            return _cone_leaves(cell_ids, vector_ang, radius_deg, ellipsoid)
        selected_cells, _, _ = hpg.nested.cone_coverage(
            vector_ang, radius_deg, depth, delta_depth=0, ellipsoid=ellipsoid, flat=True
        )
        return np.isin(cell_ids, selected_cells, assume_unique=True)

    radius_ = buffer_size / sphere_radius
    leaf_mode = cell_ids.name == "zuniq"

    masks = xr.apply_ufunc(
        _buffer_masks,
        cell_ids,
        positions,
        input_core_dims=[["cells"], ["cartesian"]],
        kwargs={
            "radius": radius_,
            "nside": nside,
            "factor": factor,
            "intersect": intersect,
            "ellipsoid": ellipsoid,
        },
        output_core_dims=[["cells"]],
        vectorize=True,
    )

    return masks.assign_coords({cell_ids.name: cell_ids})


def _cone_leaves(zuniq, lonlat, radius_deg, ellipsoid):
    """Leaves (``zuniq``) that intersect the cone around ``lonlat``.

    One ``cone_coverage`` per level present: a leaf is selected when it is among the
    cells of its own level that intersect the disc (what the one-level grid does).
    """
    import healpix_geo.zuniq

    nested, levels = healpix_geo.zuniq.to_nested(np.asarray(zuniq, dtype="uint64"))
    selected = np.zeros(zuniq.shape, dtype=bool)
    for level in np.unique(levels):
        sel = levels == level
        cells, _, _ = hpg.nested.cone_coverage(
            lonlat,
            radius_deg,
            int(level),
            delta_depth=0,
            ellipsoid=ellipsoid,
            flat=True,
        )
        selected[sel] = np.isin(nested[sel], cells, assume_unique=True)
    return selected


def create_masked_fill_map(tag, grid, maps, chunk_time=24, dims=["cells"]):
    """Create a masked fill map indicating the detection zones.

    The function creates a masked fill map based on the station and grid information provided. It calculates
    the detection zones based on the time intervals specified in the ``recover_time`` and ``deploy_time`` variables
    in the tag station dataset. It then masks the fill map based on the grid``s mask and returns the
    resulting fill map.

    Parameters
    ----------
    tag : xarray.Dataset
        A dataset containing station information, with variables ``recover_time`` and ``deploy_time``.
    grid : xarray.Dataset
        A dataset containing grid information, with a variable ``time``.
    maps : xarray.Dataset
        A dataset containing map information, containing locations of acoustic stations.

    Returns
    -------
    fill_map : xarray.DataArray
        A masked fill map indicating the detection zones.
    """
    # load stations informations
    ds = tag["stations"].to_dataset()[["recover_time", "deploy_time"]]
    grid_time = grid[["time"]].cf.add_bounds(keys="time")

    # Expand dimensions of grid_time to match the number of deployment_ids
    stations = grid_time.expand_dims(deployment_id=ds.deployment_id, axis=0)

    # Create a boolean mask indicating if each time bin falls within
    # deploy_time and recover_time
    time_mask = (stations.time_bounds[:, 0] >= ds.deploy_time) & (
        stations.time_bounds[:, 1] <= ds.recover_time
    )

    # Add a new dimension 'time' to the dataset with the boolean mask
    stations["detecting"] = time_mask
    stations = stations.drop_vars(["time_bounds"])
    stations = stations.where(stations.sum(dim="time") != 0, other=True, drop=True)

    # Expand the maps dataset to match the dimensions of the active stations dataset
    all_detecting_stations = (
        maps.sel(deployment_id=stations.deployment_id)
        .expand_dims({"time": stations.time})
        .chunk({"time": chunk_time})
    )
    a = stations.sel(time=all_detecting_stations.time).chunk({"time": chunk_time})
    b = all_detecting_stations
    # keeps working with bool...
    ds = xr.ufuncs.logical_and(a, b).any(dim="deployment_id")

    all_detecting_stations = xr.where(ds == 0, 1, np.nan)
    # ...even though we still normalize (and thus turn the type to np.float64)
    fill_map = all_detecting_stations.detecting.pipe(utils.normalize, dim=dims)

    return fill_map


def emission_probability(
    tag,
    grid,
    buffer_size,
    nondetections="ignore",
    cell_ids="keep",
    chunk_time=24,
    dims=["cells"],
    ellipsoid=None,
):
    """Construct emission probability maps from acoustic detections

    Parameters
    ----------
    tag : xarray.DataTree
        The tag data.
    grid : xarray.Dataset
        The target grid. Must have the ``cell_ids`` and ``time``
        coordinates and the ``mask`` variable. A mixed-level leaf set (coordinate
        ``zuniq`` instead of ``cell_ids``) is accepted: a receiver reaches the leaves
        that intersect its disc, taken at the level of each leaf, and the map is a
        likelihood per leaf (see ``docs/leaf-grid.md``).
    buffer_size : pint.Quantity
        The size of the buffer around each station. Must be given in
        a length unit.
    nondetections : {"mask", "ignore"}, default: "ignore"
        How to deal with non-detections in time slices without detections:

        - "mask": set the buffer around stations without detections to ``0``.
        - "ignore": all valid pixels are equally probable.
    cell_ids : {"keep"}, default: "keep"
        How to deal with model cell ids for the computation of reception masks:
        the cell ids given by the model are used. ``"recompute"`` (rebuilding the
        cell ids from rotated lat / lon coordinates) is not supported on HEALPix
        cells grids any more and raises a ``ValueError``.

    dims : list of str, default: None
        Dimensions to use: either ["x", "y"] or ["cells"]

    Returns
    -------
    emission : xarray.Dataset
        The resulting emission probability maps.
    """
    key = _cells_key(grid)
    if ellipsoid is None:
        ellipsoid = _grid_ellipsoid(grid)
    if dims != ["cells"]:
        raise ValueError("dims is not filed right: try 'cells' ")

    if "acoustic" not in tag or "stations" not in tag:
        return xr.Dataset()

    # the evidence flags of the other terms (e.g. ``has_pdf_temperature`` of the
    # emission the grid comes from) are not the acoustic ones: this term carries its
    # own only
    grid = grid.drop_vars([c for c in grid.coords if str(c).startswith("has_")])

    weights = (
        count_detections(
            tag["acoustic"].to_dataset(),
            by=grid[["time"]].cf.add_bounds(keys="time"),
        )
        .rename_vars({"count": "weights"})
        .chunk({"time": 1})
        .get("weights")
    )

    maps = (
        deployment_reception_masks(
            tag["stations"].to_dataset(),
            grid[[key, "longitude", "latitude"]],
            buffer_size,
            method=cell_ids,
            dims=dims,
            ellipsoid=ellipsoid,
        ).chunk()
    )  # chunks the map (to prevent autochunk which caused division by zero error)

    maps_index = maps.indexes["deployment_id"]
    weights_index = weights.indexes["deployment_id"]
    if weights_index.difference(maps_index, sort=False).size > 0:
        raise ValueError(
            "Some receiver ids in ``tag.acoustic`` are not included in ``tag.stations``."
        )

    if nondetections == "ignore":
        fill_map = xr.ones_like(grid[key], dtype=float).pipe(utils.normalize, dim=dims)
    elif nondetections == "mask":
        # fill_map = maps.any(dim="deployment_id").pipe(np.logical_not).astype(float)
        fill_map = create_masked_fill_map(tag, grid, maps, chunk_time, dims)
    else:
        raise ValueError("invalid nondetections treatment argument")

    detected = (weights != 0).any(dim="deployment_id")
    # Evidence flag read by ``combine_emission_pdf(missing="neutral")``. With
    # "mask", a time step without detection is evidence too (the excluded cells), so
    # it must not be neutralised. With "ignore" it is the uniform map, i.e. neutral.
    has_evidence = (
        detected if nondetections == "ignore" else xr.ones_like(detected, dtype=bool)
    )

    return (
        maps.weighted(weights)
        .sum(dim="deployment_id")
        .transpose("time", *dims)
        .where(detected, fill_map)
        .pipe(utils.normalize, dim=dims)
        .assign_attrs({"buffer_size": buffer_size.m_as("m")})
        .where(grid["mask"])
        .to_dataset(name="acoustic")
        .assign_coords(has_pdf_acoustic=has_evidence.astype(int))
    )
