"""Emission terms of the HMM on a mixed-level leaf set.

The uniform pipeline has one emission term per source of evidence on a one-level
grid.  Here the same terms are on the leaves of a leaf set (see
:func:`pangeo_fish.leaf_grid.build_leaf_set`), a dataset on ``cells`` identified by
``zuniq``.  Every function reuses the uniform code where it can (``pdf.normal``,
``tide_healpix``, ``acoustic``, ``pdf.combine_emission_pdf``) and calls
``healpix_analyse`` / ``healpix_geo`` for every grid operation; lengths are metres and
the ellipsoid is the one of the leaf set.

Mass or likelihood
------------------
On a mixed grid the ``states`` are probability *mass* per leaf.  The emission terms
are *likelihoods*: the value of the evidence for a fish *at* the leaf, whatever the
leaf size (a coarse leaf is not more likely because it is big; the area enters through
the mass of the state).  Only ``initial`` is a mass (the release: the prior of the
first state).  ``final`` (a recapture) is an observation, so a likelihood: the
within-leaf mean.

- :func:`temperature_term`: likelihood (``pdf.normal`` of the difference at the leaf).
- :func:`bathy_term`: likelihood, the share of the seabed of the leaf deeper than the
  fish.
- :func:`tide_term`: likelihood of the existing tide code, on the leaves.
- :func:`acoustic.emission_probability` (leaf set): likelihood, the receivers' disc.
- :func:`gaussian_mass_on_leaves` (``distributions.healpix.normal_at`` on a leaf set):
  mass, for ``initial`` (the release).
- :func:`gaussian_likelihood_on_leaves`: within-leaf mean likelihood, for ``final``
  (a recapture is an observation multiplied into the last emission).
- :func:`emission_on_leaves`: the terms and the masses in one dataset, then
  ``combine_emission_pdf``.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import scipy.special
import xarray as xr

from pangeo_fish.leaf_inputs import _align_cells
from pangeo_fish.lengths import length_to_km
from pangeo_fish.mixed import LeafSet, read_leaf_set
from pangeo_fish.pdf import combine_emission_pdf, normal

__all__ = [
    "temperature_term",
    "bathy_term",
    "tide_term",
    "gaussian_mass_on_leaves",
    "gaussian_likelihood_on_leaves",
    "emission_on_leaves",
]

CELLS = "cells"
DEFAULT_TIME_CHUNK = 32
DEFAULT_CELL_CHUNK = 4096


def _ha():
    import healpix_analyse

    return healpix_analyse


def _as_leaves(grid) -> LeafSet:
    return grid if isinstance(grid, LeafSet) else read_leaf_set(grid)


def _zuniq_coord(leaves, grid):
    attrs = dict(grid["zuniq"].attrs) if isinstance(grid, xr.Dataset) else {}
    attrs.setdefault("ellipsoid", leaves.ellipsoid)
    return (CELLS, leaves.zuniq, attrs)


def _check_on_leaves(term, leaves, name):
    """The term must be on the leaves of the set, in the same order."""
    if "zuniq" not in term.coords:
        raise ValueError(f"{name} must have the coordinate 'zuniq' (a term on leaves)")
    if not np.array_equal(np.asarray(term["zuniq"].values), leaves.zuniq):
        raise ValueError(f"{name} is not on the leaves of the grid, in the same order")


# --------------------------------------------------------------------------
# temperature
# --------------------------------------------------------------------------


def _leaf_std(std, leaves, water):
    """``differences_std`` as a float or as a DataArray in the order of the leaves."""
    if not isinstance(std, xr.DataArray):
        return std
    unknown = set(std.dims) - {CELLS, "time"}
    if unknown:
        raise ValueError(
            f"differences_std has the unknown dimensions {sorted(unknown, key=str)}; "
            "only 'cells' (and 'time') are allowed"
        )
    if CELLS not in std.dims:
        raise ValueError("differences_std as a DataArray needs the dimension 'cells'")
    if std.sizes[CELLS] != len(leaves.zuniq):
        raise ValueError(
            f"differences_std has {std.sizes[CELLS]} cells, the grid has "
            f"{len(leaves.zuniq)} leaves"
        )
    std = _align_cells(leaves.zuniq, std, "differences_std")
    if "zuniq" in std.coords:
        std = std.drop_vars("zuniq")
    bad = ~(np.isfinite(std) & (std > 0)) & water
    if bool(bad.any()):
        raise ValueError(
            "differences_std must be finite and positive on every water leaf"
        )
    return std


def temperature_term(diff, grid, *, differences_std, missing_leaves="mean"):
    """Temperature likelihood of the leaves, as the uniform ``pdf`` term.

    ``pdf = normal(diff, mean=0, std=differences_std)`` with the same meaning of
    ``differences_std`` (the std of the difference between the model and the tag
    temperature, in the unit of the difference).  The difference is the one of
    :func:`pangeo_fish.leaf_inputs.diff_on_leaves`.  A leaf without model value is
    NaN, as on the uniform grid; a time step without any value on the water leaves has
    no evidence (``has_pdf_temperature`` 0) and is neutralised by
    :func:`pangeo_fish.pdf.combine_emission_pdf`.

    Parameters
    ----------
    diff : xarray.DataArray
        Dimensions ``(time, cells)``, with optional extra dimensions, and coordinate
        ``zuniq``. An entirely missing slice of an extra dimension gets a neutral
        factor if another slice at the same time has evidence.
    grid : xarray.Dataset or LeafSet
        The leaf set; ``diff`` must be on the same leaves in the same order.
    differences_std : float or xarray.DataArray
        Standard deviation of the difference, positive. A DataArray gives one value per
        leaf: dimension ``cells`` (in the order of the leaf set, or with a ``zuniq``
        coordinate, which is aligned to it) and optionally ``time``; land leaves may be
        NaN. A larger std flattens the pdf: at ``diff = 0`` that leaf gets a lower
        likelihood than with the base std, which allows more temperature error where
        every model is biased.
    missing_leaves : {"mean", "nan", "drop_step"}
        What to do with a *water* leaf without model value at a step where other water
        leaves have one (a partial gap; land is always NaN):

        - ``"mean"`` (default): the leaf gets the water-area-weighted mean likelihood
          of the valid water leaves of that step (a leaf
          supported by the other terms, e.g. the only leaf a receiver reaches, keeps
          its mass);
        - ``"drop_step"``: the step has no temperature evidence
          (``has_pdf_temperature`` 0) as soon as one water leaf is missing;
        - ``"nan"``: the leaf stays NaN, which removes it from the product at that
          step (the uniform grid does that).

    Returns
    -------
    xarray.DataArray
        ``pdf``, with the coordinate ``has_pdf_temperature`` (on ``time``) and the
        coordinate ``filled_leaves`` (on ``time``, lazy with Dask input) that counts
        the water leaf values given the water-area-weighted mean likelihood at each
        step, summed over any extra dimensions. The weight of a leaf is its area times
        its wet fraction.
    """
    if missing_leaves not in ("mean", "nan", "drop_step"):
        raise ValueError("missing_leaves must be 'mean', 'nan' or 'drop_step'")
    leaves = _as_leaves(grid)
    _check_on_leaves(diff, leaves, "diff")
    water = xr.DataArray(~leaves.blocked, dims=CELLS)
    std = _leaf_std(differences_std, leaves, water)
    pdf = normal(diff, mean=0, std=std, dims=[CELLS]).where(water)
    valid = pdf.notnull()
    has = valid.any(CELLS)
    extra_dims = [dim for dim in has.dims if dim != "time"]
    gap = water & ~valid
    filled = xr.zeros_like(has.any(extra_dims) if extra_dims else has, dtype=int)
    if missing_leaves == "drop_step":
        has = has & ~gap.any([CELLS, *extra_dims])
    elif missing_leaves == "mean":
        area = _ha().leaf_area(zuniq=leaves.zuniq, ellipsoid=leaves.ellipsoid)
        if leaves.wet_fraction is not None:
            area = area * leaves.wet_fraction
        mean = pdf.weighted(xr.DataArray(area, dims=CELLS)).mean(CELLS)
        partial = gap & has
        pdf = xr.where(partial, mean, pdf)
        filled = partial.sum([CELLS, *extra_dims])
    has_step = has.any(extra_dims) if extra_dims else has
    if extra_dims:
        pdf = pdf.where(~(water & ~has & has_step), 1.0)
    out = pdf.transpose(..., CELLS).assign_coords(
        has_pdf_temperature=has_step.astype(int),
        filled_leaves=filled.astype(int),
    )
    out.attrs.update(missing_leaves=missing_leaves)
    return out


# --------------------------------------------------------------------------
# depth (alive fish)
# --------------------------------------------------------------------------


def _depth_survival(
    depth,
    mean,
    std,
    low,
    high,
    filled,
    *share_table,
    knots,
    filled_depth_std_m,
    min_std_m,
    floor,
):
    """Share of the seabed of each leaf that is deeper than ``depth`` (T, N).

    The same quantity as the uniform ``bathy`` term (the share of the pixels of the
    cell deeper than the fish), read from the statistics of the leaf:

    - ``shares`` given: the shares ``depth_<name>`` at the depths ``value`` are the
      knots of a piecewise linear survival function (clamped outside the knots), what
      the uniform term does with the histogram bins;
    - else a normal distribution of the seabed depth with the mean and std of the
      leaf (std at least ``min_std_m``), truncated to ``[depth_min, depth_max]``;
    - a leaf without any pixel (``depth_filled``: the depth is the value spread along
      the water) has no min and max: a normal distribution around that depth with
      ``filled_depth_std_m``, never NaN;
    - a fish deeper than ``depth_max`` of the leaf gets ``floor``, a fish not deeper
      than ``depth_min`` gets 1, on every path (``shares`` or not).
    """
    std = np.maximum(np.nan_to_num(std, nan=0.0), min_std_m)
    with np.errstate(invalid="ignore", divide="ignore"):
        # truncated normal
        a = scipy.special.ndtr((high - mean) / std)
        b = scipy.special.ndtr((low - mean) / std)
        z = scipy.special.ndtr((depth - mean) / std)
        trunc = np.where(a - b > 0, (a - z) / (a - b), (depth <= low).astype(float))
        trunc = np.where(depth <= low, 1.0, np.where(depth > high, 0.0, trunc))
        # no pixel: a normal around the filled depth
        free = scipy.special.ndtr((mean - depth) / filled_depth_std_m)
        out = np.where(filled | np.isnan(low), free, trunc)
        if knots is not None:
            (table,) = share_table  # (N, K)
            idx = np.clip(
                np.searchsorted(knots, depth, side="right"), 1, len(knots) - 1
            )
            n = depth.shape[1]
            cols = np.arange(n)[None, :]
            lo, hi = table[cols, idx - 1], table[cols, idx]
            x0, x1 = knots[idx - 1], knots[idx]
            frac = np.clip((depth - x0) / (x1 - x0), 0.0, 1.0)
            piece = lo * (1.0 - frac) + hi * frac
            out = np.where(np.isfinite(piece) & ~filled, piece, out)
            beyond = (depth > high) & ~filled & np.isfinite(high)
            out = np.where(beyond, 0.0, out)
        # a fish shallower than the shallowest pixel is possible whatever the path
        out = np.where(~filled & (depth <= low), 1.0, out)
    return np.maximum(np.where(np.isfinite(out), out, floor), floor)


def bathy_term(
    fish_depth,
    grid,
    *,
    filled_depth_std_m,
    ssh=None,
    margin_m=0.0,
    shares=None,
    min_std_m=1.0,
    floor=1e-14,
    ssh_tolerance="1h",
    allow_missing_depth=False,
    time_chunk=DEFAULT_TIME_CHUNK,
    cell_chunk=DEFAULT_CELL_CHUNK,
):
    """Likelihood that the seabed of a leaf is deeper than the fish (alive fish).

    The tag depth cannot exceed the seafloor.  As the uniform ``bathy`` term, the
    likelihood of a leaf is the share of its seabed that is deeper than the deepest
    depth of the fish in the time step (``max(pressure) - ssh``), with a floor so that
    one bad depth never empties the map.  A leaf may contain water deeper than its
    mean depth: the share is read from the statistics of the leaf, not from its mean
    (see below).  Time steps without a fish depth get 1 (no information, flag 0).

    ``ssh`` with ``margin_m`` is the "depth + tide" term of an alive fish: ``ssh`` is
    the water level above the mean sea level (the tide elevation of
    :func:`pangeo_fish.tide_healpix.predict_tide`, or the model sea surface height),
    ``margin_m`` the extra depth the seabed may have beyond what the bathymetry says
    (the error of the chart, the roughness inside the leaf, the fish just above the
    bottom): the fish is allowed down to ``depth_seabed + margin_m``.

    Parameters
    ----------
    fish_depth : xarray.DataArray or xarray.Dataset
        Deepest depth of the fish (m, positive down) per time step, dimension
        ``time``; NaN when the step has no record.  Or the tag grouped in the HMM steps
        (:func:`pangeo_fish.time_steps.reshape_by_steps`, as ``compute_diff`` uses it):
        a Dataset with ``pressure`` or a DataArray with dimensions ``time`` and ``obs``;
        the maximum over ``obs`` (NaN ignored) is taken here, as the uniform path does.
    grid : xarray.Dataset or LeafSet
        The leaf set with the coordinates ``depth_mean/std/min/max`` and
        ``depth_filled`` (or ``depth_count``) (:func:`pangeo_fish.leaf_inputs.depth_on_leaves`).
    filled_depth_std_m : float
        Standard deviation (m) of the seabed of a leaf with no depth pixel
        (``depth_filled``): the uncertainty of a depth that was spread along the
        water.  Required, there is no default for it.
    ssh : xarray.DataArray, optional
        Water level (m) above mean sea level, ``(time, cells)`` or ``(time,)``, with
        its ``time`` labels: it is aligned to the time of ``fish_depth`` by label
        (nearest within ``ssh_tolerance``), never by position.  A step without SSH
        value (no label in range, or NaN) is the depth term without tide; the number
        of such steps is flagged 1 in the coordinate ``ssh_missing`` (on ``time``, lazy).  No label in range for
        any step is an error.
    margin_m : float
        Extra depth (m) allowed below the seabed.
    shares : mapping ``{depth_in_m: name}``, optional
        The leaf has a coordinate ``depth_<name>`` with the share of its pixels deeper
        than ``depth_in_m`` (the ``thresholds`` of ``depth_on_leaves``, depths as given
        there).  The survival function is then the piecewise linear one through these
        shares, as the histogram of the uniform term.  Without it, a normal
        distribution with the mean and std of the leaf, truncated to its min and max.
    min_std_m : float
        Smallest std (m) of the seabed of a leaf with pixels.
    floor : float
        Smallest likelihood.
    ssh_tolerance : str or pandas.Timedelta
        Largest gap between a time of ``fish_depth`` and the SSH label used for it.
    allow_missing_depth : bool
        A water leaf with no depth at all (``depth_mean`` missing and no filled
        depth) raises ``ValueError`` (run
        :func:`pangeo_fish.leaf_inputs.fill_leaf_depth` first).  With ``True`` such a
        leaf gets the neutral likelihood 1, counted in ``missing_depth_leaves``.
    time_chunk, cell_chunk : int
        Positive Dask chunk sizes for the likelihood (32 time steps and 4096 cells by
        default). SSH diagnostics reduce over these chunks before returning.

    Returns
    -------
    xarray.DataArray
        ``pdf_bathy`` on ``(time, cells)`` with the coordinate ``has_pdf_bathy``
        (``time``), NaN on land leaves.
    """
    if not (np.isfinite(filled_depth_std_m) and filled_depth_std_m > 0):
        raise ValueError("filled_depth_std_m must be finite and positive")
    if time_chunk < 1 or cell_chunk < 1:
        raise ValueError("time_chunk and cell_chunk must be positive")
    leaves = _as_leaves(grid)
    ds = grid if isinstance(grid, xr.Dataset) else None
    if ds is None:
        raise ValueError("bathy_term needs the leaf-set dataset (it holds the depths)")
    need = ["depth_mean", "depth_std", "depth_min", "depth_max"]
    missing = [n for n in need if n not in ds.variables]
    if missing:
        raise ValueError(
            f"the leaf set lacks {missing}: add them with leaf_inputs.depth_on_leaves"
        )
    leaf_depth = {
        k: np.asarray(ds[f"depth_{k}"].values, dtype=float)
        for k in ("mean", "std", "min", "max")
    }
    # a leaf without pixel: the flag of depth_on_leaves, else no pixel count / no min
    if "depth_filled" in ds.variables:
        leaf_depth["filled"] = np.asarray(ds["depth_filled"].values, dtype=bool)
    elif "depth_count" in ds.variables:
        leaf_depth["filled"] = np.asarray(ds["depth_count"].values) == 0
    else:
        leaf_depth["filled"] = ~np.isfinite(leaf_depth["min"])
    no_depth = ~leaves.blocked & ~np.isfinite(leaf_depth["mean"])
    if no_depth.any() and not allow_missing_depth:
        raise ValueError(
            f"{int(no_depth.sum())} water leaves have no depth (depth_mean missing, not"
            " filled): run leaf_inputs.fill_leaf_depth first, or pass"
            " allow_missing_depth=True (those leaves then get the neutral likelihood 1)"
        )
    knots = None
    share_table = []
    if shares:
        items = sorted(shares.items())
        knots = np.array([float(k) for k, _ in items])
        if len(knots) < 2 or not np.all(np.diff(knots) > 0):
            raise ValueError("shares needs at least two distinct depths")
        table = np.stack(
            [np.asarray(ds[f"depth_{n}"].values, float) for _, n in items], 1
        )
        share_table.append(xr.DataArray(table, dims=(CELLS, "depth_threshold")))

    if isinstance(fish_depth, xr.Dataset):
        if "pressure" not in fish_depth:
            raise ValueError("a Dataset fish_depth needs the variable 'pressure'")
        fish_depth = fish_depth["pressure"]
    if "obs" in fish_depth.dims:
        # the tag per step (time x obs): all-NaN steps stay NaN, without a warning
        values = np.asarray(fish_depth.transpose("time", "obs").values, dtype=float)
        deepest_values = np.full(values.shape[0], np.nan)
        has_value = np.isfinite(values).any(axis=1)
        deepest_values[has_value] = np.nanmax(values[has_value], axis=1)
        fish_depth = xr.DataArray(
            deepest_values, dims="time", coords={"time": fish_depth["time"].values}
        )
    time = fish_depth["time"]
    deepest = xr.DataArray(fish_depth.data, dims="time", coords={"time": time.values})
    deepest = deepest.astype(float).chunk({"time": time_chunk})
    chunks = {"time": time_chunk, CELLS: cell_chunk}
    observed = np.isfinite(deepest)
    depth = deepest
    ssh_missing = xr.zeros_like(observed, dtype=int)
    if ssh is not None:
        if set(ssh.dims) not in ({"time"}, {"time", CELLS}):
            raise ValueError("ssh must have dimensions 'time' or ('time', 'cells')")
        if ssh.ndim == 2:
            _check_on_leaves(ssh, leaves, "ssh")
        # Strip ancillary coordinates so the spatial dimension stays positional
        # after checking the zuniq IDs.
        ssh = xr.DataArray(
            ssh.data, dims=ssh.dims, coords={"time": ssh["time"].values}
        ).chunk({dim: chunks[dim] for dim in ssh.dims})
        ssh = ssh.sortby("time")
        tolerance = pd.Timedelta(ssh_tolerance)
        indexer = ssh.get_index("time").get_indexer(
            time.values, method="nearest", tolerance=tolerance
        )
        if not (indexer >= 0).any():
            raise ValueError(
                "no SSH time label within ssh_tolerance of the times of fish_depth"
            )
        aligned = ssh.reindex(time=time.values, method="nearest", tolerance=tolerance)
        aligned = aligned.astype(float)
        aligned = aligned.chunk({dim: chunks[dim] for dim in aligned.dims})
        gap = aligned.isnull()
        gap_by_step = gap.any(CELLS) if CELLS in gap.dims else gap
        ssh_missing = gap_by_step.astype(int)
        depth = depth - aligned.fillna(0.0)

    water = xr.DataArray(~leaves.blocked, dims=CELLS).chunk({CELLS: cell_chunk})
    depth, _ = xr.broadcast(depth - margin_m, water)
    stats = [
        xr.DataArray(leaf_depth[key], dims=CELLS).chunk({CELLS: cell_chunk})
        for key in ("mean", "std", "min", "max", "filled")
    ]
    like = xr.apply_ufunc(
        _depth_survival,
        depth.transpose("time", CELLS),
        *stats,
        *(table.chunk({CELLS: cell_chunk}) for table in share_table),
        input_core_dims=[[]] * 6 + [["depth_threshold"]] * len(share_table),
        dask="parallelized",
        output_dtypes=[float],
        kwargs={
            "knots": knots,
            "filled_depth_std_m": float(filled_depth_std_m),
            "min_std_m": float(min_std_m),
            "floor": floor,
        },
    )
    like = (
        like.where(observed, 1.0)
        .where(~xr.DataArray(no_depth, dims=CELLS), 1.0)
        .where(water)
    )
    return (
        like.rename("pdf_bathy")
        .assign_coords(
            zuniq=_zuniq_coord(leaves, grid),
            has_pdf_bathy=observed.astype(int),
            ssh_missing=ssh_missing,
        )
        .assign_attrs(
            margin_m=float(margin_m),
            filled_depth_std_m=filled_depth_std_m,
            missing_depth_leaves=int(no_depth.sum()),
        )
    )


# --------------------------------------------------------------------------
# tide of a tag on the seabed
# --------------------------------------------------------------------------


def tide_term(
    depth,
    constants,
    grid,
    *,
    method="still",
    water_column=None,
    cell_chunk=DEFAULT_CELL_CHUNK,
    **kwargs,
):
    """Tide likelihood of the tag depth, on the leaves.

    A thin call of :func:`pangeo_fish.tide_healpix.still_tag_tide_likelihood`
    (``method="still"``) or :func:`pangeo_fish.tide_healpix.pedersen_tide_likelihood`
    (``"pedersen"``), both for a tag on the seabed, or of
    :func:`pangeo_fish.tide_healpix.harmonic_tide_likelihood` (``"harmonic"``, a
    swimming fish: harmonic constants of the depth over several days; it does not
    use the water column) with the constants of
    :func:`pangeo_fish.leaf_inputs.tide_constants_on_leaves`.  The water column of a
    leaf is its ``depth_mean`` (the depth filled along the water for a leaf without
    pixel) unless ``water_column`` is given, and the allowed cells are the water
    leaves.  The likelihood is that of a fish at the centre of the leaf, so it is
    a likelihood, not a mass; its normalisation over the leaves (sum 1) is a constant
    per time step.

    ``window`` (a pandas offset such as ``"25h"``), ``overlap`` and ``steps`` (the
    HMM steps) are passed on to the methods: with hourly HMM steps,
    ``window="25h"`` gives each step the evidence of a 25 h window centred on it,
    tempered by ``step / window`` (``overlap="temper"``, the default; see
    :func:`pangeo_fish.tide_healpix.still_tag_tide_likelihood`), and ``steps`` makes
    the labels of ``pdf_tide`` those of the HMM (the HMM matches the labels
    exactly).

    Computation uses one task per Dask chunk of ``cell_chunk`` cells (4096 by
    default) for all the observation windows in a batch. Pedersen batches the
    windows by covariance factor size. The result has one chunk per step in time.
    Detection and normalisation reduce over the full cell axis. At the steps
    with evidence, allowed water leaves without usable tide data (no constants or
    no depth) get the water-area-weighted mean likelihood of the evaluated water
    leaves of that step (weight = leaf area times wet fraction), before
    normalisation; the leaf is kept.

    Returns
    -------
    xarray.DataArray
        ``pdf_tide`` on ``(time, cells)`` with ``has_pdf_tide`` (``time``): the
        ``tide_found`` of the still-tag and harmonic versions, the ``has_likelihood``
        of Pedersen's.
    """
    from pangeo_fish import tide_healpix as th

    leaves = _as_leaves(grid)
    if not isinstance(grid, xr.Dataset):
        raise ValueError("tide_term needs the leaf-set dataset (it holds the depths)")
    if not np.array_equal(constants["zuniq"].values, leaves.zuniq):
        raise ValueError("constants are not on the leaves of the grid, in order")
    if cell_chunk < 1:
        raise ValueError("cell_chunk must be positive")
    constants = constants.chunk({CELLS: cell_chunk, th.CONSTITUENT_DIM: -1})
    if method == "harmonic" and water_column is not None:
        raise ValueError("method='harmonic' does not use water_column")
    if water_column is None:
        water_column = xr.DataArray(
            np.asarray(grid["depth_mean"].values, float),
            dims=CELLS,
            coords={"zuniq": constants["zuniq"]},
        )
    mask = xr.DataArray(
        ~leaves.blocked, dims=CELLS, coords={"zuniq": constants["zuniq"]}
    )
    # the fill below weights by leaf area: the uniform fill of tide_healpix must be off
    if kwargs.pop("missing_cells", "nan") != "nan":
        raise ValueError(
            "tide_term fills the missing leaves itself (area-weighted); "
            "missing_cells is not an option here"
        )
    kwargs["missing_cells"] = "nan"
    supplied_mask = kwargs.pop("ocean_mask", None)
    if supplied_mask is not None:
        mask = mask & th._per_cell(supplied_mask, constants, "ocean_mask", bool)
    if method == "still":
        lik = th.still_tag_tide_likelihood(
            depth, constants, water_column=water_column, ocean_mask=mask, **kwargs
        )
        flag = lik["tide_found"]
    elif method == "pedersen":
        lik = th.pedersen_tide_likelihood(
            depth, constants, water_column, ocean_mask=mask, **kwargs
        )
        flag = lik["has_likelihood"]
    elif method == "harmonic":
        lik = th.harmonic_tide_likelihood(depth, constants, ocean_mask=mask, **kwargs)
        flag = lik["tide_found"]
    else:
        raise ValueError(
            f"method must be 'still', 'pedersen' or 'harmonic', got {method!r}"
        )
    out = lik["pdf"].rename("pdf_tide")
    evaluated = lik["ocean_mask"]
    missing = mask & ~evaluated & (flag > 0)
    area = _ha().leaf_area(zuniq=leaves.zuniq, ellipsoid=leaves.ellipsoid)
    if leaves.wet_fraction is not None:
        area = area * leaves.wet_fraction
    weight = xr.DataArray(area, dims=CELLS)
    mean = out.where(evaluated).weighted(weight).mean(CELLS)
    filled = out.where(~missing, mean)
    out = xr.where(missing.any(CELLS), filled / filled.sum(CELLS), out)
    return (
        out.rename("pdf_tide")
        .assign_coords(
            has_pdf_tide=flag.astype(int),
            zuniq=_zuniq_coord(leaves, grid),
        )
        .drop_vars("cell_ids", errors="ignore")
    )


# --------------------------------------------------------------------------
# initial and final: mass
# --------------------------------------------------------------------------


def point_distances_m(lon, lat, level, ids, ellipsoid):
    """Geodesic distance (m) from the point ``(lon, lat)`` to the centres of the cells.

    ``healpix_geo.nested.geodesic_distances`` between cells of level 29 (a centimetre):
    both the point and the cell centres are put there, so that the position is the
    point itself, not the centre of the cell that contains it.
    """
    import healpix_geo.nested as hgn

    point = np.asarray(
        hgn.lonlat_to_healpix(
            np.array([float(lon)]), np.array([float(lat)]), 29, ellipsoid=ellipsoid
        ),
        dtype="uint64",
    )
    ids = np.asarray(ids, dtype="uint64")
    c_lon, c_lat = hgn.healpix_to_lonlat(ids, int(level), ellipsoid=ellipsoid)
    fine = hgn.lonlat_to_healpix(c_lon, c_lat, 29, ellipsoid=ellipsoid)
    return hgn.geodesic_distances(
        point, np.asarray(fine, dtype="uint64")[None, :], 29, ellipsoid=ellipsoid
    )[0]


def _gaussian_leaf_means(
    leaves, pos, sigma, *, points_per_sigma, max_sub_levels, truncate
):
    """Within-leaf mean of ``exp(-d**2 / (2 sigma**2))`` and the leaf area (m2).

    Zero on land leaves and beyond ``truncate`` sigma.  Warns when the split cap
    leaves children larger than ``sigma / points_per_sigma``.
    """
    sigma_m = float(length_to_km(sigma, "sigma")) * 1000.0
    lon, lat = (
        float(np.ravel(getattr(pos[k], "data", pos[k]))[0])
        for k in ("longitude", "latitude")
    )
    ellipsoid = leaves.ellipsoid
    area = _ha().leaf_area(zuniq=leaves.zuniq, ellipsoid=ellipsoid)
    mean = np.zeros(len(leaves))
    step = sigma_m / points_per_sigma

    def distances(level, ids):
        return point_distances_m(lon, lat, level, ids, ellipsoid)

    capped = []  # (cap level, sigma / child side)
    for level in np.unique(leaves.levels):
        sel = np.flatnonzero((leaves.levels == level) & ~leaves.blocked)
        side = np.sqrt(area[sel])
        near = distances(int(level), leaves.ids[sel]) - 1.5 * side <= truncate * sigma_m
        sel, side = sel[near], side[near]
        need = np.ceil(np.log2(np.maximum(side / step, 1.0))).astype(int)
        sub = np.minimum(np.clip(need, 0, max_sub_levels), 29 - int(level))
        if (sub < need).any():
            capped.append(
                (
                    int(level) + int(sub[sub < need].max()),
                    float(
                        np.min(sigma_m / (side[sub < need] / 2.0 ** sub[sub < need]))
                    ),
                )
            )
        for k in np.unique(sub):
            group = sel[sub == k]
            n_child = 4 ** int(k)
            children = (
                leaves.ids[group][:, None].astype("uint64") << np.uint64(2 * k)
            ) + np.arange(n_child, dtype="uint64")[None, :]
            d = distances(int(level) + int(k), children.ravel()).reshape(children.shape)
            mean[group] = np.exp(-0.5 * (d / sigma_m) ** 2).mean(axis=1)
    if capped:
        cap_level = max(c for c, _ in capped)
        ratio = min(r for _, r in capped)
        warnings.warn(
            f"the split cap (max_sub_levels={max_sub_levels}, children down to level"
            f" {cap_level}) leaves children larger than sigma / {points_per_sigma:g}:"
            f" sigma is only {ratio:.1f} child sides at worst; the integral over the"
            " coarse leaves is less accurate, raise max_sub_levels",
            RuntimeWarning,
            stacklevel=3,
        )
    return mean, area, (lon, lat), sigma_m


def gaussian_mass_on_leaves(
    grid,
    pos,
    sigma,
    *,
    points_per_sigma=4.0,
    max_sub_levels=7,
    truncate=8.0,
    wet_fraction=True,
):
    """Probability mass of a Gaussian of the geodesic distance, in each leaf.

    This is the *release* (``initial``) distribution: the probability that the fish
    starts in the leaf.  The mass of a leaf is the integral of
    ``exp(-d**2 / (2 sigma**2))`` over its area, normalised so that the masses of the
    water leaves sum to 1.  The integral
    is a sum over the sub-cells of the leaf: a leaf larger than ``sigma /
    points_per_sigma`` is split into the children of the level that makes them that
    small (at most ``max_sub_levels`` levels down, with a warning when that is not
    enough), and each child counts its
    area times the value at its centre.  The distances are geodesic, in metres, on the
    ellipsoid of the leaf set (``healpix_geo.nested.geodesic_distances`` between the
    point ``pos`` and the centre of the child, both put on level-29 cells so that the
    position is not moved to a cell centre).  Leaves farther than ``truncate`` sigma are zero.

    With the default ``points_per_sigma`` the error of the mid-point rule is below
    about 1 % of the mass of a leaf (it is tested against a finer integration);
    a leaf not larger than ``sigma / points_per_sigma`` is the value at its centre
    times its area.

    For a recapture (``final``), which is an observation multiplied into the last
    emission, use :func:`gaussian_likelihood_on_leaves`: a mass would favour the big
    leaves.

    Parameters
    ----------
    grid : xarray.Dataset or LeafSet
        The leaf set.
    pos : mapping
        ``longitude`` and ``latitude`` of the centre (degrees); empty or ``None``:
        returns ``None``.
    sigma : float or pint.Quantity
        Standard deviation, a length in km as everywhere (``length_to_km``).
    wet_fraction : bool
        Multiply each leaf by its water share, when the leaf set has it (the mass over
        the water part of the leaf, a leaf half land is half as likely to hold the
        release).  Default ``True``; ``False`` counts a water leaf whole.

    Returns
    -------
    xarray.DataArray or None
        Mass per leaf on ``cells`` (coordinate ``zuniq``), zero on land leaves, sums
        to 1 (attribute ``kind="mass"``).

    Raises
    ------
    ValueError
        When no water leaf is within ``truncate`` sigma of ``pos``.
    """
    if not pos:
        return None
    leaves = _as_leaves(grid)
    mean, area, (lon, lat), sigma_m = _gaussian_leaf_means(
        leaves,
        pos,
        sigma,
        points_per_sigma=points_per_sigma,
        max_sub_levels=max_sub_levels,
        truncate=truncate,
    )
    mass = mean * area
    if wet_fraction and leaves.wet_fraction is not None:
        mass = mass * leaves.wet_fraction
    total = mass.sum()
    if not total > 0:
        raise ValueError(
            f"no water leaf within {truncate} sigma ({truncate * sigma_m / 1000:.1f} km)"
            f" of the position ({lon}, {lat})"
        )
    return xr.DataArray(
        mass / total,
        dims=CELLS,
        coords={"zuniq": _zuniq_coord(leaves, grid)},
        name="mass",
        attrs={"kind": "mass"},
    )


def gaussian_likelihood_on_leaves(
    grid,
    pos,
    sigma,
    *,
    points_per_sigma=4.0,
    max_sub_levels=7,
    truncate=8.0,
):
    """Within-leaf mean of a Gaussian of the geodesic distance, per leaf (``final``).

    A recapture position is an observation: the likelihood of a leaf is the mean of
    ``exp(-d**2 / (2 sigma**2))`` over the area of the leaf (the integral divided by
    the integrated area), so a flat Gaussian gives the same value on a coarse and a
    fine leaf; the leaf size enters only through the mass of the state.  Normalised
    to sum 1 over the water leaves (a constant factor).  Integration and warnings as
    :func:`gaussian_mass_on_leaves`.

    Returns
    -------
    xarray.DataArray or None
        Likelihood per leaf (attribute ``kind="likelihood"``), zero on land leaves.
    """
    if not pos:
        return None
    leaves = _as_leaves(grid)
    mean, _, (lon, lat), sigma_m = _gaussian_leaf_means(
        leaves,
        pos,
        sigma,
        points_per_sigma=points_per_sigma,
        max_sub_levels=max_sub_levels,
        truncate=truncate,
    )
    total = mean.sum()
    if not total > 0:
        raise ValueError(
            f"no water leaf within {truncate} sigma ({truncate * sigma_m / 1000:.1f} km)"
            f" of the position ({lon}, {lat})"
        )
    return xr.DataArray(
        mean / total,
        dims=CELLS,
        coords={"zuniq": _zuniq_coord(leaves, grid)},
        name="likelihood",
        attrs={"kind": "likelihood"},
    )


# --------------------------------------------------------------------------
# combination
# --------------------------------------------------------------------------


def emission_on_leaves(
    grid, terms, *, initial=None, final=None, combine=True, **combine_kwargs
):
    """Put the terms on the leaves in one dataset and combine them.

    Parameters
    ----------
    grid : xarray.Dataset
        The leaf set (``mask``, ``wet_fraction``, the water contacts and the
        coordinates are carried through). Its ``time`` axis is authoritative when
        present. Otherwise use the temperature term's axis, then the bathymetry
        term's, then the first supplied time-dependent term.
    terms : mapping name -> DataArray
        The emission terms, e.g. ``{"pdf": temperature_term(...), "pdf_bathy":
        bathy_term(...), "pdf_tide": tide_term(...), "acoustic": ...}``; each on
        ``cells`` with the coordinate ``zuniq`` of ``grid``.  Their ``has_*`` flag
        coordinates (and ``use_*`` for the segments) are what
        :func:`pangeo_fish.pdf.combine_emission_pdf` reads.
    initial, final : xarray.DataArray, optional
        ``initial`` is the release mass (:func:`gaussian_mass_on_leaves`); ``final``
        is an observation multiplied into the last emission, so it must be the
        within-leaf mean likelihood (:func:`gaussian_likelihood_on_leaves`).  A
        ``final`` marked ``kind="mass"`` is refused (it would over-weight the big
        leaves), an ``initial`` marked ``kind="likelihood"`` too.
    combine : bool
        Return ``combine_emission_pdf(missing="neutral")`` of the dataset (default),
        or the dataset of the terms.
    **combine_kwargs
        Passed to :func:`pangeo_fish.pdf.combine_emission_pdf`.
    """
    leaves = _as_leaves(grid)
    data = {}
    for name, term in terms.items():
        _check_on_leaves(term, leaves, name)
        data[name] = term.rename(name)
    time = grid.get("time") if "time" in grid.dims else None
    if time is None:
        candidates = [data.get("pdf"), data.get("pdf_bathy"), *data.values()]
        time = next(
            (
                term["time"]
                for term in candidates
                if term is not None and "time" in term.dims
            ),
            None,
        )
    if time is not None:
        for name, term in data.items():
            if "time" in term.dims:
                no_evidence = {
                    key: 0
                    for key, coord in term.coords.items()
                    if (
                        str(key).startswith("has_")
                        or key in ("filled_leaves", "ssh_missing")
                    )
                    and coord.dims == ("time",)
                }
                axis = time.to_index()
                labels = term.get_index("time")
                # a term may be longer or shorter than the axis (trimmed or without
                # evidence outside), but inside the span they share its labels must
                # be the steps of the axis
                if len(labels) and len(axis):
                    lo, hi = max(labels.min(), axis.min()), min(
                        labels.max(), axis.max()
                    )
                    shared_labels = labels[(labels >= lo) & (labels <= hi)]
                    shared_axis = axis[(axis >= lo) & (axis <= hi)]
                else:
                    shared_labels = shared_axis = axis[:0]
                off_axis = shared_labels.difference(axis, sort=False)
                no_label = shared_axis.difference(labels, sort=False)
                if len(off_axis) or len(no_label):
                    first = off_axis if len(off_axis) else no_label
                    raise ValueError(
                        f"term {name!r}: its time labels do not match the time "
                        f"axis of the emission ({len(off_axis)} labels inside the "
                        f"axis span not on it, {len(no_label)} axis steps inside "
                        f"the term's span without a label; first mismatch: "
                        f"{[str(t) for t in first[:3]]}). Put all terms on the HMM "
                        "time axis first (e.g. resample or interpolate the tide and "
                        "temperature to the same steps)."
                    )
                data[name] = term.reindex(time=axis, fill_value=no_evidence)
    for name, mass in (("initial", initial), ("final", final)):
        if mass is not None:
            _check_on_leaves(mass, leaves, name)
            wrong = {"initial": "likelihood", "final": "mass"}[name]
            if mass.attrs.get("kind") == wrong:
                right = {
                    "initial": "gaussian_mass_on_leaves",
                    "final": "gaussian_likelihood_on_leaves",
                }[name]
                raise ValueError(f"{name} must come from {right}, not a {wrong}")
            data[name] = mass.rename(name)
    keep = [
        v
        for v in ("mask", "wet_fraction", "water_contact_from", "water_contact_to")
        if v in grid.variables
    ]
    ds = xr.Dataset(data).merge(grid[keep], compat="override", join="exact")
    if time is not None:
        ds = ds.assign_coords(time=time.variable)
    ds = ds.assign_coords(
        {
            c: grid[c]
            for c in grid.coords
            if c not in ds.coords and set(grid[c].dims) <= {CELLS}
        }
    )
    # descriptors the combination and the HMM look for (CF latitude / longitude find
    # the spatial dimension); never terms, they are coordinates
    extra = {
        "longitude": (
            CELLS,
            leaves.lon,
            {"standard_name": "longitude", "units": "degrees_east"},
        ),
        "latitude": (
            CELLS,
            leaves.lat,
            {"standard_name": "latitude", "units": "degrees_north"},
        ),
        "level": (CELLS, leaves.levels),
        "leaf_area": (
            CELLS,
            _ha().leaf_area(zuniq=leaves.zuniq, ellipsoid=leaves.ellipsoid),
            {"units": "m2"},
        ),
    }
    ds = ds.assign_coords({k: v for k, v in extra.items() if k not in ds.coords})
    out = combine_emission_pdf(ds, **combine_kwargs) if combine else ds
    # the merges drop the attributes of ``zuniq`` (the ellipsoid among them)
    return out.assign_coords(zuniq=_zuniq_coord(leaves, grid))
