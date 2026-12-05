"""Diagnostics that check the inputs of the pangeo-fish pipeline.

Each diagnostic returns an :py:class:`xarray.Dataset` with its findings and,
with ``warn=True`` (the default), emits a :py:class:`UserWarning` when it finds
a problem.
"""

import json
import warnings

import numpy as np
import xarray as xr

from pangeo_fish.distributions.healpix import _geodesic_distances
from pangeo_fish.lengths import length_to_km
from pangeo_fish.time_steps import reshape_by_steps, resolve_steps

__all__ = [
    "check_boundary_mass",
    "check_event_position",
    "diagnose_depth_vs_bathymetry",
]


def _ocean_share(log_weights: np.ndarray, is_ocean: np.ndarray) -> float:
    """Share of ``exp(log_weights)`` located on ``is_ocean`` cells (underflow-safe)."""
    if not is_ocean.any():
        return 0.0
    total = np.logaddexp.reduce(log_weights)
    ocean = np.logaddexp.reduce(log_weights[is_ocean])
    return float(np.exp(ocean - total))


def check_event_position(
    *,
    grid: xr.Dataset,
    position,
    sigma: float,
    mask: xr.DataArray,
    event_name: str = "release",
    min_ocean_mass: float = 0.01,
    target_ocean_mass: float = 0.1,
    warn: bool = True,
) -> xr.Dataset:
    """Check that a tagging event leaves probability mass on the ocean cells.

    The initial (release) and final (recapture) distributions are Gaussians
    centred on the event position (see
    :py:func:`pangeo_fish.distributions.healpix.normal_at`). If the position is
    on land or outside the model domain and ``sigma`` is small, the whole
    distribution falls on cells that the ocean mask removes, and the filter
    starts (or ends) from an empty or degenerate distribution without any error.

    Parameters
    ----------
    grid : xarray.Dataset
        HEALPix grid (decoded with ``xdggs``), e.g. the ``latitude`` and
        ``longitude`` of the regridded diff dataset.
    position : mapping
        Event position with ``latitude`` and ``longitude`` (degrees), e.g.
        ``tag["tagging_events"].ds.sel(event_name="release")``.
    sigma : float or pint.Quantity
        Standard deviation of the Gaussian, in km (``initial_std`` or
        ``recapture_std``): a number, or a ``pint`` length. A bare number below
        0.1 km is refused (radians of earlier versions).
    mask : xarray.DataArray
        Ocean mask along ``cells`` (``True`` / ``1`` on ocean cells), e.g. the
        ``ocean_mask`` of the diff dataset.
    event_name : str, default: "release"
        Name of the event, used in the warning only.
    min_ocean_mass : float, default: 0.01
        The check fails when the share of the Gaussian mass on ocean cells is
        below this value.
    target_ocean_mass : float, default: 0.1
        Ocean share used to compute ``suggested_sigma``.
    warn : bool, default: True
        Whether to emit a :py:class:`UserWarning` when the check fails. The
        warning also gives the distances in km.

    Returns
    -------
    report : xarray.Dataset
        Scalar variables, distances in km: ``ocean_mass`` (share of the
        Gaussian on ocean cells, 0 to 1), ``distance_to_ocean`` (from the cell
        containing the event to the nearest ocean cell),
        ``nearest_ocean_latitude`` / ``nearest_ocean_longitude`` (a possible
        pseudo-event position, in degrees), ``suggested_sigma`` (smallest
        sigma whose ocean share reaches ``target_ocean_mass``, in km) and ``ok``.
        A suggested sigma can be below 0.1 km on fine grids (level 14 and finer),
        where a bare number would be refused as a width: pass it on as a length,
        ``ureg.Quantity(float(report["suggested_sigma"]), "km")``.
        Values that cannot be computed (no ocean cell, no sigma reaching the
        target) are ``NaN``. When the position has a ``NaN`` latitude or
        longitude (unknown position), all values are ``NaN`` and ``ok`` is
        ``False``, with a warning if ``warn``.

    Raises
    ------
    ValueError
        If ``sigma`` is not positive, or the mask does not have one value per
        cell.
    """
    sigma = float(length_to_km(sigma, "sigma"))
    latitude = float(np.asarray(position["latitude"]))
    longitude = float(np.asarray(position["longitude"]))
    if not (np.isfinite(latitude) and np.isfinite(longitude)):
        # the grid lookup cannot handle NaN: report an unknown position
        report = xr.Dataset(
            {
                "ocean_mass": ((), np.nan),
                "distance_to_ocean": ((), np.nan, {"units": "km"}),
                "nearest_ocean_latitude": ((), np.nan, {"units": "degrees_north"}),
                "nearest_ocean_longitude": ((), np.nan, {"units": "degrees_east"}),
                "suggested_sigma": ((), np.nan, {"units": "km"}),
                "ok": ((), False),
            }
        )
        if warn:
            warnings.warn(
                f"The {event_name} position is unknown (NaN latitude or"
                " longitude): the position check was skipped.",
                UserWarning,
                stacklevel=2,
            )
        return report

    distances = _geodesic_distances(grid, position).data / 1000.0  # km
    is_ocean = np.asarray(mask.data, dtype=float)
    is_ocean = np.where(np.isnan(is_ocean), 0.0, is_ocean) > 0
    if is_ocean.shape != distances.shape:
        raise ValueError(
            f"mask has shape {is_ocean.shape}, expected {distances.shape} (one value per cell)"
        )

    def ocean_share(s):
        return _ocean_share(-0.5 * (distances / s) ** 2, is_ocean)

    ocean_mass = ocean_share(sigma)
    distance_to_ocean = np.nan
    nearest_lat = np.nan
    nearest_lon = np.nan
    suggested_sigma = np.nan

    if is_ocean.any():
        nearest = int(np.flatnonzero(is_ocean)[np.argmin(distances[is_ocean])])
        distance_to_ocean = float(distances[nearest])
        if "latitude" in grid.variables and "longitude" in grid.variables:
            nearest_lat = float(np.asarray(grid["latitude"].data).reshape(-1)[nearest])
            nearest_lon = float(np.asarray(grid["longitude"].data).reshape(-1)[nearest])

        if ocean_mass >= target_ocean_mass:
            suggested_sigma = float(sigma)
        else:
            positive = distances[distances > 0]
            lower = float(positive.min()) / 4 if positive.size else float(sigma)
            upper = max(float(distances.max()), lower)
            candidates = np.geomspace(lower, upper, 256)
            shares = np.array([ocean_share(s) for s in candidates])
            reached = np.flatnonzero(shares >= target_ocean_mass)
            if reached.size > 0:
                suggested_sigma = float(candidates[reached[0]])

    ok = ocean_mass >= min_ocean_mass
    report = xr.Dataset(
        {
            "ocean_mass": ((), ocean_mass),
            "distance_to_ocean": ((), distance_to_ocean, {"units": "km"}),
            "nearest_ocean_latitude": ((), nearest_lat, {"units": "degrees_north"}),
            "nearest_ocean_longitude": ((), nearest_lon, {"units": "degrees_east"}),
            "suggested_sigma": ((), suggested_sigma, {"units": "km"}),
            "ok": ((), ok),
        }
    )

    if warn and not ok:
        position_text = f"({latitude:.4f} N, {longitude:.4f} E)"
        message = (
            f"Only {ocean_mass:.3g} of the {event_name} probability "
            f"(sigma = {sigma:.3g} km) lies on ocean "
            f"cells: the {event_name} position {position_text} is on land or "
            "outside the ocean mask of the model."
        )
        if np.isnan(distance_to_ocean):
            message += " The ocean mask has no ocean cell."
        else:
            nearest_text = (
                f" ({nearest_lat:.4f} N, {nearest_lon:.4f} E)"
                if np.isfinite(nearest_lat)
                else ""
            )
            message += (
                f" The nearest ocean cell{nearest_text} is "
                f"{distance_to_ocean:.3g} km away."
                " Consider using that cell as a pseudo-event position"
            )
            if np.isfinite(suggested_sigma):
                message += (
                    f", or a sigma of at least {suggested_sigma:.3g} km, "
                    f"which puts "
                    f"{target_ocean_mass:.0%} of the mass on ocean cells"
                )
            message += "."
        warnings.warn(message, UserWarning, stacklevel=2)

    return report


def _tag_max_depth(tag_log: xr.Dataset, steps: xr.Dataset) -> xr.DataArray:
    """Maximum tag depth within each HMM step (the windows of compute_diff).

    ``steps`` is the output of :func:`pangeo_fish.time_steps.hmm_time_steps`.
    """
    reshaped = reshape_by_steps(tag_log[["pressure"]], steps)
    return reshaped["pressure"].max("obs")


def diagnose_depth_vs_bathymetry(
    *,
    tag_log: xr.Dataset,
    bathymetry: xr.DataArray,
    time=None,
    mask: xr.DataArray = None,
    reference_bathymetry: xr.DataArray = None,
    relative_depth_threshold: float = 1.0,
    warn: bool = True,
    time_label: str = "auto",
    steps: xr.Dataset | None = None,
    time_bnds=None,
) -> xr.Dataset:
    """Compare the depths reached by the tag with the model bathymetry.

    For each model time step, the maximum tag depth is compared with the
    bathymetry of every valid cell. A cell is "too shallow" when its
    bathymetry is lower than ``relative_depth_threshold`` times the maximum tag
    depth. This is a report only: :py:func:`pangeo_fish.helpers.compute_diff`
    does not remove cells because of the tag depth. Where the tag is deeper
    than the model bathymetry, it compares the tag temperature with the deepest
    model level, and the contradiction is not used. If the model bathymetry is
    too shallow almost everywhere while an independent bathymetry (e.g. GEBCO,
    sampled with :py:func:`pangeo_fish.bathy.sample_max_depth`) is deep enough,
    the model grid is too coarse for the area, and the GEBCO bathymetry
    evidence (:py:mod:`pangeo_fish.bathy`) is the way to use the tag depth.

    Parameters
    ----------
    tag_log : xarray.Dataset
        The DST data, with a ``pressure`` variable (depth in m) along ``time``.
        Hint: ``tag["dst"].ds``.
    bathymetry : xarray.DataArray
        Model depth (m, positive downwards), e.g. ``diff["H0"]`` from
        :py:func:`pangeo_fish.helpers.compute_diff` (2D grid or HEALPix
        ``cells``). It may also depend on ``time``: ``diff["H0"] + diff["XE"]``
        is exactly the bathymetry used by ``compute_diff``. The model time
        steps are then taken from its ``time`` coordinate.
    time : array-like, optional
        Model time steps. Required when ``bathymetry`` has no ``time``
        dimension, and not allowed when it has one.
    mask : xarray.DataArray, optional
        Area to consider (``True`` on cells to use), e.g. the ocean mask or an
        area of interest. The valid cells of each bathymetry are the cells of
        ``mask`` where that bathymetry is defined. Defaults to all cells.
    reference_bathymetry : xarray.DataArray, optional
        Independent bathymetry (m, positive downwards) on the same cells as
        ``bathymetry``, e.g. GEBCO from
        :py:func:`pangeo_fish.bathy.sample_max_depth`.
    relative_depth_threshold : float, default: 1.0
        A cell is too shallow when ``bathymetry < relative_depth_threshold *
        tag_max_depth``. Use ``1`` for the physical comparison, or a smaller
        value to count only the cells that are clearly too shallow. It only
        sets what this diagnostic reports: it does not change
        ``compute_diff``.
    warn : bool, default: True
        Whether to emit a :py:class:`UserWarning` when, at some time steps, no
        valid cell of the model is deep enough.
    time_label : {"auto", "start", "center", "end", "legacy"}, default: "auto"
        The HMM steps in which the tag depth is maximised, as for
        :func:`pangeo_fish.helpers.compute_diff` (``time_bnds`` of ``bathymetry``
        when present).
    steps : xarray.Dataset, optional
        The HMM steps of the run (:func:`pangeo_fish.time_steps.hmm_time_steps` or
        :func:`pangeo_fish.time_steps.steps_from_dataset`), used as they are: the
        tag depth is maximised in the very windows of the temperature term. Must be
        aligned with the time labels (``ValueError`` otherwise).
    time_bnds : array-like (n, 2), optional
        Explicit windows ``[start, end)`` of the time steps.

    Returns
    -------
    diagnostic : xarray.Dataset
        Along ``time``: ``tag_max_depth``, ``n_valid_cells``,
        ``model_max_depth`` (deepest valid cell), ``model_too_shallow`` (share
        of valid cells that are too shallow, 0 to 1) and, with
        ``reference_bathymetry``, ``reference_n_valid_cells``,
        ``reference_max_depth``, ``reference_too_shallow`` and
        ``model_only_too_shallow`` (share of the cells valid in both
        bathymetries that are too shallow in the model but not in the
        reference: the cells wrongly counted as too shallow).
    """
    if "time" in bathymetry.dims:
        if time is not None:
            raise ValueError(
                "`bathymetry` has a time dimension: do not pass `time`,"
                " the time steps are taken from `bathymetry`"
            )
        time = bathymetry["time"]
    elif time is None:
        raise ValueError("`time` is required when `bathymetry` has no time dimension")
    else:
        time = xr.DataArray(np.asarray(time), dims="time", name="time")
        time = time.assign_coords(time=time)
    base = (
        bathymetry
        if "time" in bathymetry.dims
        else xr.Dataset(coords={"time": time.values})
    )
    steps = resolve_steps(base, steps=steps, time_bnds=time_bnds, time_label=time_label)
    max_depth = _tag_max_depth(tag_log, steps).compute()
    threshold = relative_depth_threshold * max_depth

    if mask is None:
        mask = True
    else:
        mask = mask.fillna(0).astype(bool)

    def compare(depth, prefix):
        valid = depth.notnull() & mask
        spatial_dims = [d for d in valid.dims if d != "time"]
        too_shallow = (depth < threshold) & valid
        n_valid = valid.sum(spatial_dims)
        variables = {
            f"{prefix}_max_depth": depth.where(valid).max(spatial_dims),
            f"{prefix}_too_shallow": (too_shallow.sum(spatial_dims) / n_valid).where(
                max_depth.notnull()
            ),
        }
        return variables, valid, too_shallow, n_valid, spatial_dims

    variables, model_valid, model_shallow, n_valid, spatial_dims = compare(
        bathymetry, "model"
    )
    variables["n_valid_cells"] = n_valid
    if reference_bathymetry is not None:
        reference_vars, reference_valid, reference_shallow, reference_n, _ = compare(
            reference_bathymetry, "reference"
        )
        variables |= reference_vars
        variables["reference_n_valid_cells"] = reference_n
        # cells too shallow in the model although the reference is deep enough
        both = model_valid & reference_valid
        contradicted = model_shallow & ~reference_shallow & both
        variables["model_only_too_shallow"] = (
            contradicted.sum(spatial_dims) / both.sum(spatial_dims)
        ).where(max_depth.notnull())

    diagnostic = (
        xr.Dataset(
            {"tag_max_depth": max_depth.assign_attrs(units="m")}
            | {name: var.broadcast_like(max_depth) for name, var in variables.items()}
        )
        .reset_coords(drop=True)
        .compute()
        .assign_attrs(relative_depth_threshold=relative_depth_threshold)
    )

    observed = diagnostic["tag_max_depth"].notnull()
    blocked = (diagnostic["model_too_shallow"] == 1) & observed
    n_blocked = int(blocked.sum())
    if warn and n_blocked > 0:
        message = (
            f"At {n_blocked} of {int(observed.sum())} time steps, the tag goes "
            f"deeper than {relative_depth_threshold:g} x the model bathymetry in "
            "every valid cell (deepest tag depth "
            f"{float(diagnostic['tag_max_depth'].where(blocked).max()):.1f} m, "
            "deepest model cell "
            f"{float(diagnostic['model_max_depth'].where(blocked).min()):.1f} m)."
        )
        if "reference_too_shallow" in diagnostic:
            ok = int(((diagnostic["reference_too_shallow"] < 1) & blocked).sum())
            message += (
                f" The reference bathymetry has deep enough cells at {ok} of"
                " these time steps."
            )
        message += (
            " compute_diff does not remove these cells: it compares the tag"
            " with the deepest model level there. If the tag depths are right,"
            " the model bathymetry is too coarse here: consider the GEBCO"
            " bathymetry evidence of pangeo_fish.bathy."
        )
        warnings.warn(message, UserWarning, stacklevel=2)

    return diagnostic


# --- mass at the edge of the domain ---------------------------------------------

#: Default share of the mass in the edge band above which a run is flagged.
EDGE_MASS_THRESHOLD = 0.2
#: The edge share must also be this many times the share of the water area.
EDGE_MASS_AREA_FACTOR = 2.0


def _uniform_edges(cell_ids, water):
    """Positions of the water cells on the open edge, and the neighbour pairs.

    A cell that is not in ``cell_ids`` is outside the domain (a water cell with
    such a neighbour, by edge or vertex, is on the open edge); a neighbour that is
    in the grid but not water is land (the coast).
    """
    import healpix_geo.nested
    import healpix_geo.ring

    level = int(cell_ids.attrs["level"])
    scheme = cell_ids.attrs.get("indexing_scheme") or "nested"
    ids = cell_ids.values.astype("uint64")
    if scheme == "ring":
        ids = healpix_geo.ring.to_nested(ids, level)
    elif scheme != "nested":
        raise ValueError(f"unsupported HEALPix indexing_scheme {scheme!r}")
    order = np.argsort(ids)
    sorted_ids = ids[order].astype("int64")
    around = healpix_geo.nested.neighbours(ids, level, connectivity="all")
    valid = around >= 0
    where = np.searchsorted(sorted_ids, np.maximum(around, 0))
    where = np.minimum(where, ids.size - 1)
    present = valid & (sorted_ids[where] == around)
    open_edge = water & (valid & ~present).any(axis=1)
    first = np.nonzero(present)[0]
    second = order[where[present]]
    return open_edge, first, second, True, "cells absent from the grid are outside"


def _uncovered_neighbours(levels, ids):
    """Yield uncovered cells that touch each leaf of a 2:1 balanced set."""
    import healpix_geo.nested

    from pangeo_fish.leaf_grid import _overlap

    for level in np.unique(levels):
        member = np.flatnonzero(levels == level)
        around = healpix_geo.nested.neighbours(ids[member].astype("uint64"), int(level))
        owner, slot = np.nonzero(around >= 0)
        owner, cells = member[owner], around[owner, slot]
        covered, partial = _overlap(levels, ids, int(level), cells)
        free = ~covered & ~partial
        if free.any():
            yield level, owner[free], cells[free]

        # A partly covered neighbour can leave a gap where it touches this
        # leaf. Under 2:1 balance, one more level resolves the touching part.
        if partial.any():
            parents = owner[partial]
            parent_cells = cells[partial]
            children = 4 * ids[parents, None] + np.arange(4)
            adjacent = healpix_geo.nested.neighbours(
                children.ravel().astype("uint64"), int(level + 1)
            ).reshape(parents.size, -1)
            touching = (adjacent >= 0) & ((adjacent >> 2) == parent_cells[:, None])
            row, slot = np.nonzero(touching)
            fine = adjacent[row, slot]
            covered_fine, partial_fine = _overlap(levels, ids, int(level + 1), fine)
            free = ~covered_fine & ~partial_fine
            if free.any():
                yield level + 1, parents[row[free]], fine[free]


def _leaf_edges(ds, water):
    """Open-edge leaves and adjacent pairs of a mixed-level leaf set (zuniq)."""
    import healpix_analyse as ha
    import shapely

    from pangeo_fish.leaf_grid import LEAF_GRID_ATTR, _Area
    from pangeo_fish.mixed import read_leaf_set

    leaves = read_leaf_set(ds)
    levels, ids = leaves.levels, leaves.ids.astype("int64")
    params = json.loads(ds.attrs[LEAF_GRID_ATTR]) if LEAF_GRID_ATTR in ds.attrs else {}
    study = params.get("study_area")
    area = (
        _Area(shapely.from_wkt(study["wkt"]), study["cover_level"], params["ellipsoid"])
        if study
        else None
    )
    first, second, _ = ha.leaf_adjacency(levels, ids)
    first, second = np.concatenate([first, second]), np.concatenate([second, first])

    # outside the domain: leaves of the wall (they do not touch the study polygon) ...
    outside = (
        np.zeros(levels.size, dtype=bool)
        if area is None
        else ~area.touching(levels, ids)
    )
    open_edge = water & np.bincount(
        first[outside[second]], minlength=levels.size
    ).astype(bool)
    # ... and places that no leaf covers (the rim of the set, or removed land)
    free_any = np.zeros(levels.size, dtype=bool)
    free_outside = np.zeros(levels.size, dtype=bool)
    for level, owner, cells in _uncovered_neighbours(levels, ids):
        free_any[owner] = True
        if area is not None:
            outside_study = ~area.touching(np.full(cells.size, level), cells)
            free_outside[owner[outside_study]] = True
    if area is not None:
        open_edge |= water & free_outside
        separated, note = True, "outside = not touching the study polygon"
    elif params.get("drop_land"):
        # removed land and the outside of the set cannot be told apart
        open_edge = water & free_any
        separated = False
        note = "drop_land without a study polygon: land and outside are not separable"
    else:
        open_edge |= water & free_any
        separated, note = True, "outside = places that no leaf covers"
    return leaves, open_edge, first, second, separated, note


def _within_rings(seed, water, first, second, rings):
    """Water cells within ``rings`` hops (through water) of the ``seed`` cells."""
    band = seed.copy()
    link = water[first] & water[second]
    first, second = first[link], second[link]
    for _ in range(rings - 1):
        band = band | np.bincount(first[band[second]], minlength=band.size).astype(bool)
    return band


def check_boundary_mass(
    states,
    grid=None,
    *,
    width: int = 1,
    threshold: float = EDGE_MASS_THRESHOLD,
    area_factor: float = EDGE_MASS_AREA_FACTOR,
    warn: bool = True,
) -> xr.Dataset:
    """Check that the posterior does not pile up at the open edge of the domain.

    Where the domain edge is only a line that was drawn on the sea (a box, a
    study polygon), the fish may really be beyond it: the edge then acts as a sink
    and the run is wrong near it. Coastline represented by land cells is
    excluded from the edge.
    The check is a report on the final result, after the run.

    The first ring of the edge band contains water cells (leaves) that touch the
    outside of the domain by an edge or vertex. Each additional ring extends the
    band by one neighbouring water cell. Width is counted in cells: on a
    mixed-level grid a ring of coarse leaves covers more distance.
    For each time step the share of the probability mass in the band is compared
    with the share of the water area of the band, so that a band that is a large
    part of a small domain is not flagged by itself.

    Parameters
    ----------
    states : xarray.DataArray or xarray.Dataset
        Probability mass per cell or leaf, with dimensions ``time`` and ``cells``
        (the ``states`` of :py:func:`pangeo_fish.helpers.compute_states`, not
        ``states_density``). May be dask-backed: one pass is made, and the result
        is the only thing computed. A Dataset must hold ``states``.
    grid : xarray.Dataset, optional
        The grid, in the same cell order as the posterior. By default uses
        the grid coordinates and any ``mask`` carried by ``states``. Pass the
        run grid when the posterior does not carry its land mask (``True``
        is water; without a mask every cell is treated as water).

        * Fixed-level HEALPix (coordinate ``cell_ids`` with the ``level``
          attribute): the cells of the grid are the domain. A cell that is not in
          the grid is outside; a cell of the grid with ``mask`` False is land. A
          grid from which the land cells were removed cannot separate coast and
          edge: keep them with ``mask`` False.
        * Mixed levels (coordinate ``zuniq``): read like
          :py:func:`pangeo_fish.mixed.read_leaf_set` (``mask``, ``wet_fraction``
          and ``leaf_area``). With the ``leaf_grid`` attribute of
          :py:func:`pangeo_fish.leaf_grid.build_leaf_set` and a ``study_area``,
          the outside is what does not touch the polygon (the wall leaves and the
          places beyond). Without a polygon the outside is every place that no
          leaf covers. With ``drop_land`` and no polygon the coast and the edge
          cannot be told apart: the result then has ``separated=False`` (the
          band includes the coast) and the run is not flagged.
    width : int, default: 1
        Rings of neighbouring cells in the band, 1 being the cells at the edge.
    threshold : float, default: 0.2
        The run is flagged when the maximum share of mass in the band is above this
        value ...
    area_factor : float, default: 2
        ... and above ``area_factor`` times the share of the water area of the band.
    warn : bool, default: True
        Emit a :py:class:`UserWarning` when the run is flagged or when land and
        the open edge cannot be distinguished.

    Returns
    -------
    report : xarray.Dataset
        ``edge_mass`` along ``time`` (share of the mass in the band, 0 to 1);
        scalars ``max_edge_mass``, ``max_edge_mass_time``, ``edge_area_share``
        (share of the water area in the band), ``n_edge_cells`` (cells in the
        band), ``flagged`` (bool). Attributes: ``separated`` (bool, whether the
        coast could be told from the open edge), ``note``, ``width``,
        ``threshold``, ``area_factor``.
    """
    if isinstance(states, xr.Dataset):
        if grid is None:
            grid = states
        states = states["states"]
    if grid is None:
        grid = states.to_dataset(name="states")
    if set(states.dims) != {"cells", "time"}:
        raise ValueError(
            f"states needs the dimensions time and cells, got {states.dims}"
        )
    if states.sizes["time"] == 0:
        raise ValueError("states has no time steps")
    if width < 1:
        raise ValueError(f"width must be at least 1, got {width}")
    if grid.sizes.get("cells") != states.sizes["cells"]:
        raise ValueError(
            f"the grid has {grid.sizes.get('cells', 0)} cells and states "
            f"{states.sizes['cells']}"
        )
    if "mask" in grid.variables:
        mask = grid["mask"]
        if mask.dims != ("cells",):
            raise ValueError(f"mask must be on 'cells', got {mask.dims}")
        water = np.asarray(mask.values, dtype=bool)
    else:
        water = np.ones(grid.sizes["cells"], dtype=bool)
    if not water.any():
        raise ValueError("the grid has no water cells")

    if "zuniq" in grid.coords:
        if "zuniq" in states.coords and not np.array_equal(
            states["zuniq"].values, grid["zuniq"].values
        ):
            raise ValueError("states and grid do not have the same leaves")
        leaves, seed, first, second, separated, note = _leaf_edges(grid, water)
        if "leaf_area" in grid.coords:
            area = np.asarray(grid["leaf_area"].values, dtype="float64")
        else:
            area = _leaf_area(leaves)
        if leaves.wet_fraction is not None:
            area = area * leaves.wet_fraction
    elif "cell_ids" in grid.coords and "level" in grid["cell_ids"].attrs:
        cell_ids = grid["cell_ids"]
        if cell_ids.dims != ("cells",):
            raise ValueError("cell_ids must be on 'cells'")
        if "cell_ids" in states.coords:
            state_ids = states["cell_ids"]
            if not np.array_equal(state_ids.values, cell_ids.values) or any(
                state_ids.attrs.get(key) is not None and state_ids.attrs[key] != value
                for key, value in (
                    ("level", cell_ids.attrs["level"]),
                    (
                        "indexing_scheme",
                        cell_ids.attrs.get("indexing_scheme") or "nested",
                    ),
                )
            ):
                raise ValueError("states and grid do not have the same HEALPix cells")
        seed, first, second, separated, note = _uniform_edges(cell_ids, water)
        area = np.ones(water.size)  # HEALPix cells have equal areas
    else:
        raise ValueError(
            "the grid needs a `zuniq` coordinate (mixed levels) or a `cell_ids`"
            " coordinate with a `level` attribute (HEALPix)"
        )
    band = _within_rings(seed, water, first, second, int(width))
    area_share = float(area[band & water].sum() / area[water].sum())

    inside = xr.DataArray(band, dims="cells")
    total = states.sum("cells")
    in_band = states.where(inside, 0.0).sum("cells")
    # one compute for both sums (shared graph when the states are dask arrays)
    both = xr.Dataset({"t": total, "b": in_band}).compute()
    total, in_band = both["t"].values, both["b"].values
    share = xr.DataArray(
        np.divide(
            in_band, total, out=np.zeros_like(in_band, dtype=float), where=total > 0
        ),
        dims="time",
        coords={"time": states["time"].values},
        name="edge_mass",
    )
    top = int(np.argmax(share.values))
    maximum = float(share[top])
    flagged = bool(
        separated and maximum > threshold and maximum > area_factor * area_share
    )
    report = xr.Dataset(
        {
            "edge_mass": share,
            "max_edge_mass": maximum,
            "max_edge_mass_time": share["time"].values[top],
            "edge_area_share": area_share,
            "n_edge_cells": int((band & water).sum()),
            "flagged": flagged,
        },
        attrs=dict(
            separated=separated,
            note=note,
            width=int(width),
            threshold=threshold,
            area_factor=area_factor,
        ),
    )
    if warn and flagged:
        warnings.warn(
            f"Up to {maximum:.0%} of the probability mass is in the band at the"
            f" open edge of the domain (at {np.datetime_as_string(report['max_edge_mass_time'].values, unit='m')}), which is"
            f" {maximum / area_share:.1f} times its share of the water area"
            f" ({area_share:.1%}). The edge may act as a sink: if it is only a"
            " drawn line on the sea, the fish may be beyond it. Enlarge the"
            " domain there, or check the tag and the model near the edge.",
            UserWarning,
            stacklevel=2,
        )
    elif warn and not separated:
        warnings.warn(
            f"The coast and the open edge cannot be told apart ({note}): the"
            " edge-mass check was not applied; see `edge_mass` for the band"
            " including the coast.",
            UserWarning,
            stacklevel=2,
        )
    return report


def _leaf_area(leaves):
    from pangeo_fish.mixed import leaf_area_km2

    return leaf_area_km2(leaves)
