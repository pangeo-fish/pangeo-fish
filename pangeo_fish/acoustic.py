"""
Module for computing probability distributions from acoustic detections.
"""

import flox.xarray
import healpix_geo as hpg
import numpy as np
import pandas as pd
import xarray as xr

from pangeo_fish import utils
from pangeo_fish.cf import bounds_to_bins
from pangeo_fish.dggs import resolve_ellipsoid, zuniq_ellipsoid
from pangeo_fish.time_steps import (
    TimeStepError,
    hmm_time_steps,
    reshape_by_steps,
)


def count_detections(detections, by):
    """Count the amount of detections by interval

    Parameters
    ----------
    detections : xarray.Dataset
        The detections for a specific tag
    by
        The values to group by. Can be anything that ``flox`` accepts. For the
        acoustic term of the HMM, the windows of the steps,
        ``pangeo_fish.time_steps.step_bins(steps)`` (half-open ``[start, end)``,
        as every other term uses): :func:`emission_probability` does that. A dataset
        with CF bounds is also accepted; its bins are right-closed.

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


def _acoustic_steps(grid, steps=None, time_bnds=None, time_label="auto"):
    """The HMM steps ``[start, end)`` of the time axis of ``grid``.

    The same precedence as :func:`pangeo_fish.time_steps.hmm_time_steps` (which the
    other terms use), for ``emission_probability``, ``create_masked_fill_map`` and
    ``compute_acoustic_pdf``:

    1. ``steps`` as given (its ``time`` must be the ``time`` of ``grid``);
    2. else ``time_label="legacy"``: the windows of earlier versions (edges halfway
       between the labels, right-closed), whatever ``time_bnds`` says;
    3. else the ``time_bnds`` argument or those of ``grid``: they win over any other
       ``time_label``;
    4. else the label convention of the time axis: ``time_label`` if it is
       ``"start"``, ``"center"`` or ``"end"``, a ``time_label`` recorded in the
       attributes of ``grid`` (``"auto"``; ``"legacy"`` is accepted there too), else
       ``TimeStepError``.
    """
    if steps is None:
        if time_label == "auto" and grid.attrs.get("time_label") == "legacy":
            time_label = "legacy"
        try:
            return hmm_time_steps(grid, time_bnds, time_label=time_label)
        except TimeStepError as err:
            if time_label != "auto" or time_bnds is not None:
                raise
            raise TimeStepError(
                f"{err}. To proceed, give the windows of the HMM steps: steps= (as"
                " made by hmm_time_steps), time_bnds= (or a time_bnds coordinate on the"
                " grid), or time_label='start', 'center' or 'end'; pass"
                " time_label='legacy' to reproduce the results of earlier versions"
                " (bins halfway between the labels, right-closed)."
            ) from err
    if time_bnds is not None:
        raise ValueError("give steps or time_bnds, not both")
    ns = "datetime64[ns]"
    if not np.array_equal(
        np.asarray(steps["time"].values).astype(ns),
        np.asarray(grid["time"].values).astype(ns),
    ):
        raise ValueError(
            "steps is not aligned with the time labels of the grid (it must be the"
            " steps the grid was made on)"
        )
    return steps


def count_detections_in_steps(detections, steps):
    """Count the detections per receiver in each HMM step.

    The detections are put in the steps by
    :func:`pangeo_fish.time_steps.reshape_by_steps`, as the tag records of the
    temperature term, so the windows ``[start, end)`` need not be contiguous: a
    detection in a gap between two steps is in none. Detection times of any
    ``datetime64`` unit are accepted.

    Parameters
    ----------
    detections : xarray.Dataset
        The detections of a tag: variable ``deployment_id`` on ``time``.
    steps : xarray.Dataset
        The HMM steps (:func:`pangeo_fish.time_steps.hmm_time_steps`).

    Returns
    -------
    count : xarray.Dataset
        Variable ``count`` on ``deployment_id`` and ``time`` (the labels of ``steps``).
    """
    detections = detections[["deployment_id"]].reset_coords(drop=True)
    ids = np.unique(detections["deployment_id"].values)
    time = steps["time"].values
    counts = np.zeros((ids.size, time.size), dtype=int)
    if ids.size:
        try:
            member = reshape_by_steps(detections, steps)["deployment_id"].values
        except ValueError as err:
            # xarray refuses data that fall in none of the bins (all detections
            # before, after or between the steps): nothing is counted
            if "None of the data falls within bins" not in str(err):
                raise
        else:
            for i, deployment in enumerate(ids):
                counts[i] = (member == deployment).sum(axis=1)
    return xr.Dataset(
        {"count": (("deployment_id", "time"), counts)},
        coords={"deployment_id": ids, "time": time},
    )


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
    # ``lat`` / ``lon`` attributes were the rotation of the legacy planar grids
    rot = {name: grid[key].attrs.get(name, 0) for name in ("lat", "lon")}
    if any(value != 0 for value in rot.values()):
        raise ValueError(
            f"the cells of the grid carry a rotation {rot}: rotated grids are not "
            "supported, the reception masks need a HEALPix cells grid"
        )
    if method != "keep":
        raise ValueError(
            f"method must be 'keep', got {method!r}: 'recompute' rebuilt the cell ids "
            "from the rotated (x, y) grid of the legacy planar grids and cannot work "
            "with the HEALPix cells grids"
        )

    cell_ids = grid[key]

    if dims == ["cells"]:
        masks = buffer_points_cells(
            cell_ids,
            stations["deploy_longitude"],
            stations["deploy_latitude"],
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
    lon,
    lat,
    *,
    buffer_size,
    nside,
    ellipsoid=None,
    sphere_radius=None,
    factor=4,
    intersect=False,
):
    """Select the cells within a circular buffer around the given positions.

    ``lon`` and ``lat`` are the geodetic longitude and latitude of the positions, in
    degrees. Pass scalars or arrays with shared dimensions (e.g.
    ``deployment_id``). Both coordinates must be finite, and latitude must
    be between -90 and 90 degrees.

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
        cell_ids,
        lon,
        lat,
        nside,
        radius,
        factor=4,
        intersect=False,
        ellipsoid=ellipsoid,
    ):
        radius_deg = np.degrees(radius)
        depth = int(np.log2(nside))
        lon, lat = float(lon), float(lat)
        if not (np.isfinite(lon) and -90 <= lat <= 90):
            raise ValueError(
                "acoustic stations require finite longitude and latitude in degrees,"
                " with latitude between -90 and 90"
            )
        vector_ang = (lon, lat)
        if leaf_mode:
            return _cone_leaves(
                cell_ids, vector_ang, radius_deg, ellipsoid, radius_m=buffer_size
            )
        selected_cells, _, _ = hpg.nested.cone_coverage(
            vector_ang, radius_deg, depth, delta_depth=0, ellipsoid=ellipsoid, flat=True
        )
        return np.isin(cell_ids, selected_cells, assume_unique=True)

    radius_ = buffer_size / sphere_radius
    leaf_mode = cell_ids.name == "zuniq"
    if leaf_mode and (not np.isfinite(buffer_size) or buffer_size <= 0):
        raise ValueError("the acoustic buffer radius must be finite and positive")

    # Give unlabeled arrays dimensions that xarray can carry to the mask.
    dims = getattr(lon, "dims", ()) or getattr(lat, "dims", ()) or None
    if not isinstance(lon, (xr.DataArray, xr.Variable)):
        lon = xr.DataArray(lon, dims=dims if np.ndim(lon) else ())
    if not isinstance(lat, (xr.DataArray, xr.Variable)):
        lat = xr.DataArray(lat, dims=dims if np.ndim(lat) else ())

    masks = xr.apply_ufunc(
        _buffer_masks,
        cell_ids,
        lon,
        lat,
        input_core_dims=[["cells"], [], []],
        kwargs={
            "radius": radius_,
            "nside": nside,
            "factor": factor,
            "intersect": intersect,
            "ellipsoid": ellipsoid,
        },
        output_core_dims=[["cells"]],
        output_dtypes=[float if leaf_mode else bool],
        vectorize=True,
    )

    return masks.assign_coords({cell_ids.name: cell_ids})


def _cone_leaves(zuniq, lonlat, radius_deg, ellipsoid, *, radius_m, max_sub_levels=6):
    """Share of each leaf (``zuniq``) inside the disc around ``lonlat``, in ``[0, 1]``.

    Candidates are the leaves that ``cone_coverage`` finds at their own level (it
    keeps every cell that touches the disc, so a coarse leaf whose nearest point is
    beyond the radius can be a candidate).  The share of a candidate is the fraction
    of its sub-cells whose centre is within ``radius_m`` (geodesic, healpix-geo, in
    metres): the children down to the level whose side is at most ``radius / 8``.
    When that takes more than ``max_sub_levels`` splits, query only the children near
    the disc at that finer level. The share is over the area of the leaf (the leaf
    does not say where its water is). Leaves with share 0 are not in range.

    On a one-level set the result is what the uniform grid does: 1 for the cells
    ``cone_coverage`` returns, 0 for the others.
    """
    import healpix_geo.zuniq

    from pangeo_fish.leaf_terms import _ha, point_distances_m

    nested, levels = healpix_geo.zuniq.to_nested(np.asarray(zuniq, dtype="uint64"))
    share = np.zeros(zuniq.shape, dtype=float)
    levels_present = np.unique(levels)
    one_level = levels_present.size == 1
    # The angular search is a conservative candidate query for the metric disc.
    query_radius = radius_deg * (1.01 if ellipsoid == "WGS84" and not one_level else 1)
    for level in levels_present:
        sel = np.flatnonzero(levels == level)
        cells, _, _ = hpg.nested.cone_coverage(
            lonlat,
            query_radius,
            int(level),
            delta_depth=0,
            ellipsoid=ellipsoid,
            flat=True,
        )
        cand = sel[np.isin(nested[sel], cells, assume_unique=True)]
        if cand.size == 0:
            continue
        if one_level:
            share[cand] = 1.0
            continue
        side = float(
            np.sqrt(_ha().leaf_area(zuniq=zuniq[cand[:1]], ellipsoid=ellipsoid)[0])
        )
        k = int(np.ceil(np.log2(max(side / (radius_m / 8.0), 1.0))))
        if k > 29 - int(level):
            raise ValueError(f"acoustic radius {radius_m:g} m is too small to resolve")
        if k > max_sub_levels:
            # At this resolution the cone covers only O(8**2) fine cells.
            fine_level = int(level) + k
            fine, _, _ = hpg.nested.cone_coverage(
                lonlat, query_radius, fine_level, ellipsoid=ellipsoid, flat=True
            )
            distances = point_distances_m(
                lonlat[0], lonlat[1], fine_level, fine, ellipsoid
            )
            parents, counts = np.unique(
                fine[distances <= radius_m] >> np.uint64(2 * k), return_counts=True
            )
            fractions = dict(zip(parents, counts / 4**k))
            share[cand] = [fractions.get(parent, 0.0) for parent in nested[cand]]
            continue
        children = (
            nested[cand][:, None].astype("uint64") << np.uint64(2 * k)
        ) + np.arange(4**k, dtype="uint64")[None, :]
        d = point_distances_m(
            lonlat[0], lonlat[1], int(level) + k, children.ravel(), ellipsoid
        ).reshape(children.shape)
        share[cand] = (d <= radius_m).mean(axis=1)
    return share


def create_masked_fill_map(
    tag,
    grid,
    maps,
    chunk_time=24,
    dims=["cells"],
    steps=None,
    time_bnds=None,
    time_label="auto",
):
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
    steps : xarray.Dataset, optional
        The HMM steps of ``grid`` (:func:`pangeo_fish.time_steps.hmm_time_steps`); a
        receiver is active in a step when it was deployed at its start and recovered
        at its end. Default: the steps of ``grid`` (its ``time_bnds``, else its
        label convention).
    time_bnds, time_label
        As in :func:`emission_probability` (same precedence); used when ``steps`` is
        not given.

    Returns
    -------
    fill_map : xarray.DataArray
        A masked fill map indicating the detection zones.
    """
    # load stations informations
    ds = tag["stations"].to_dataset()[["recover_time", "deploy_time"]]
    steps = _acoustic_steps(grid, steps, time_bnds, time_label)
    grid_time = grid[["time"]].assign(
        time_bounds=(("time", "bounds"), steps["time_bnds"].values)
    )

    # Expand dimensions of grid_time to match the number of deployment_ids
    stations = grid_time.expand_dims(deployment_id=ds.deployment_id, axis=0)

    # Create a boolean mask indicating if each time bin falls within
    # deploy_time and recover_time
    time_mask = (stations.time_bounds.isel(bounds=0) >= ds.deploy_time) & (
        stations.time_bounds.isel(bounds=1) <= ds.recover_time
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
    overlap_threshold=0.5,
    steps=None,
    time_bnds=None,
    time_label="auto",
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

        - "mask": set the buffer around stations without detections to ``0``.  On a
          leaf set only the leaves with more than ``overlap_threshold`` of their
          area in range are set to 0.
        - "ignore": all valid pixels are equally probable.
    overlap_threshold : float, default: 0.5
        Leaf set only, ``nondetections="mask"``: a leaf is excluded when the share of
        its area within the detection radius is above this.  A leaf mostly out of
        range can still hold the fish that was not detected, and excluding it would
        remove likely positions; a leaf mostly in range is mostly excluded.  On one
        level the share is 0 or 1 and the threshold changes nothing.  The detection
        itself (a leaf set) weights each leaf by its share, so a leaf partly in range
        is proportionally less likely than one fully in range.
    cell_ids : {"keep"}, default: "keep"
        How to deal with model cell ids for the computation of reception masks:
        the cell ids given by the model are used. ``"recompute"`` (rebuilding the
        cell ids from rotated lat / lon coordinates) is not supported on HEALPix
        cells grids any more and raises a ``ValueError``.
    steps : xarray.Dataset, optional
        The HMM steps of ``grid`` (:func:`pangeo_fish.time_steps.hmm_time_steps`, or
        :func:`pangeo_fish.time_steps.steps_from_dataset` of a run), the windows
        ``[start, end)`` in which the detections are counted, as for every other term:
        a detection at the start of a step is in that step, one at its end in the next.
        Detections before the first start or at / after the last end are not counted.
    time_bnds : array-like (n, 2), optional
        Explicit windows of the steps (default: the ``time_bnds`` of ``grid`` when it has
        them).
    time_label : {"auto", "start", "center", "end", "legacy"}, default: "auto"
        Where the label of the time axis sits in its step, as in
        :func:`pangeo_fish.time_steps.hmm_time_steps`. Precedence of the windows
        (the same for ``create_masked_fill_map`` and
        :func:`pangeo_fish.helpers.compute_acoustic_pdf`): ``steps``; else
        ``time_label="legacy"``; else ``time_bnds`` (the argument, or the ones of
        ``grid``), which win over ``"start"``, ``"center"`` and ``"end"`` as for the other
        terms; else the label convention: ``time_label``, or with ``"auto"`` the
        ``time_label`` recorded in the attributes of ``grid``, else a ``TimeStepError``
        that says how to proceed (nothing is guessed). ``"legacy"`` gives the windows
        of earlier versions (edges halfway between the labels, right-closed), which put
        a detection in the step of the next label when the labels are the starts of the
        steps.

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

    steps = _acoustic_steps(grid, steps, time_bnds, time_label)

    weights = (
        count_detections_in_steps(tag["acoustic"].to_dataset(), steps)
        .rename_vars({"count": "weights"})
        .chunk({"time": 1})
        .get("weights")
    )

    maps = deployment_reception_masks(
        tag["stations"].to_dataset(),
        grid[[key, "longitude", "latitude"]],
        buffer_size,
        method=cell_ids,
        dims=dims,
        ellipsoid=ellipsoid,
    ).chunk()  # chunks the map (to prevent autochunk which caused division by zero error)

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
        fill_map = create_masked_fill_map(
            tag, grid, maps > overlap_threshold, chunk_time, dims, steps=steps
        )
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
