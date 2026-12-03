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
the mass of the state).  Only ``initial`` and ``final`` are masses (they are the prior
and the posterior of the first and the last state).

- :func:`temperature_term`: likelihood (``pdf.normal`` of the difference at the leaf).
- :func:`bathy_term`: likelihood, the share of the seabed of the leaf deeper than the
  fish.
- :func:`tide_term`: likelihood of the existing tide code, on the leaves.
- :func:`acoustic.emission_probability` (leaf set): likelihood, the receivers' disc.
- :func:`gaussian_mass_on_leaves` (``distributions.healpix.normal_at`` on a leaf set):
  mass, for ``initial`` and ``final``.
- :func:`emission_on_leaves`: the terms and the masses in one dataset, then
  ``combine_emission_pdf``.
"""

from __future__ import annotations

import numpy as np
import scipy.special
import xarray as xr

from pangeo_fish.lengths import length_to_km
from pangeo_fish.mixed import LeafSet, read_leaf_set
from pangeo_fish.pdf import combine_emission_pdf, normal

__all__ = [
    "temperature_term",
    "bathy_term",
    "tide_term",
    "gaussian_mass_on_leaves",
    "emission_on_leaves",
]

CELLS = "cells"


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


def temperature_term(diff, grid, *, differences_std):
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
        Dimensions ``(time, cells)`` (more are kept), coordinate ``zuniq``.
    grid : xarray.Dataset or LeafSet
        The leaf set; ``diff`` must be on the same leaves in the same order.
    differences_std : float
        Standard deviation of the difference.

    Returns
    -------
    xarray.DataArray
        ``pdf``, with the coordinate ``has_pdf_temperature`` (on ``time``).
    """
    leaves = _as_leaves(grid)
    _check_on_leaves(diff, leaves, "diff")
    pdf = normal(diff, mean=0, std=differences_std, dims=[CELLS])
    water = xr.DataArray(~leaves.blocked, dims=CELLS)
    has = (diff.notnull() & water).any(dim=CELLS).astype(int)
    return pdf.assign_coords(has_pdf_temperature=has)


# --------------------------------------------------------------------------
# depth (alive fish)
# --------------------------------------------------------------------------


def _depth_survival(
    depth,
    leaves_depth,
    *,
    shares,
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
    - a fish deeper than ``depth_max`` of the leaf gets ``floor``.
    """
    mean = leaves_depth["mean"][None, :]
    filled = leaves_depth["filled"][None, :]
    low = leaves_depth["min"][None, :]
    high = leaves_depth["max"][None, :]
    std = np.maximum(np.nan_to_num(leaves_depth["std"], nan=0.0), min_std_m)[None, :]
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
        if shares is not None:
            knots, table = shares  # (K,), (N, K)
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
    fish_depth : xarray.DataArray
        Deepest depth of the fish (m, positive down) per time step, dimension
        ``time``; NaN when the step has no record.
    grid : xarray.Dataset or LeafSet
        The leaf set with the coordinates ``depth_mean/std/min/max`` and
        ``depth_filled`` (or ``depth_count``) (:func:`pangeo_fish.leaf_inputs.depth_on_leaves`).
    filled_depth_std_m : float
        Standard deviation (m) of the seabed of a leaf with no depth pixel
        (``depth_filled``): the uncertainty of a depth that was spread along the
        water.  Required, there is no default for it.
    ssh : xarray.DataArray, optional
        Water level (m) above mean sea level, ``(time, cells)`` or ``(time,)``.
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

    Returns
    -------
    xarray.DataArray
        ``pdf_bathy`` on ``(time, cells)`` with the coordinate ``has_pdf_bathy``
        (``time``), NaN on land leaves.
    """
    if not filled_depth_std_m > 0:
        raise ValueError("filled_depth_std_m must be positive")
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
    table = None
    if shares:
        items = sorted(shares.items())
        knots = np.array([float(k) for k, _ in items])
        if len(knots) < 2 or not np.all(np.diff(knots) > 0):
            raise ValueError("shares needs at least two distinct depths")
        table = (
            knots,
            np.stack([np.asarray(ds[f"depth_{n}"].values, float) for _, n in items], 1),
        )
    time = fish_depth["time"]
    deepest = np.asarray(fish_depth.values, dtype=float)[:, None]
    if ssh is not None:
        ssh_values = np.asarray(ssh.transpose("time", ...).values, dtype=float)
        if ssh_values.ndim == 1:
            ssh_values = ssh_values[:, None]
        if ssh.ndim == 2:
            _check_on_leaves(ssh, leaves, "ssh")
        deepest = deepest - ssh_values
    depth = np.broadcast_to(deepest, (deepest.shape[0], len(leaves))) - margin_m
    like = _depth_survival(
        depth,
        leaf_depth,
        shares=table,
        filled_depth_std_m=float(filled_depth_std_m),
        min_std_m=float(min_std_m),
        floor=floor,
    )
    observed = np.isfinite(np.asarray(fish_depth.values, dtype=float))
    like = np.where(observed[:, None], like, 1.0)
    like[:, leaves.blocked] = np.nan
    return xr.DataArray(
        like,
        dims=("time", CELLS),
        coords={
            "time": time.values,
            "zuniq": _zuniq_coord(leaves, grid),
            "has_pdf_bathy": ("time", observed.astype(int)),
        },
        name="pdf_bathy",
        attrs={"margin_m": float(margin_m), "filled_depth_std_m": filled_depth_std_m},
    )


# --------------------------------------------------------------------------
# tide of a tag on the seabed
# --------------------------------------------------------------------------


def tide_term(depth, constants, grid, *, method="still", water_column=None, **kwargs):
    """Tide likelihood of a tag on the seabed, on the leaves.

    A thin call of :func:`pangeo_fish.tide_healpix.still_tag_tide_likelihood`
    (``method="still"``) or :func:`pangeo_fish.tide_healpix.pedersen_tide_likelihood`
    (``"pedersen"``) with the constants of
    :func:`pangeo_fish.leaf_inputs.tide_constants_on_leaves`.  The water column of a
    leaf is its ``depth_mean`` (the depth filled along the water for a leaf without
    pixel) unless ``water_column`` is given, and the allowed cells are the water
    leaves.  The likelihood is that of a fish at the centre of the leaf, so it is
    a likelihood, not a mass; its normalisation over the leaves (sum 1) is a constant
    per time step.

    Returns
    -------
    xarray.DataArray
        ``pdf_tide`` on ``(time, cells)`` with ``has_pdf_tide`` (``time``): the
        ``tide_found`` of the still-tag version, the ``has_likelihood`` of Pedersen's.
    """
    from pangeo_fish import tide_healpix as th

    leaves = _as_leaves(grid)
    if not isinstance(grid, xr.Dataset):
        raise ValueError("tide_term needs the leaf-set dataset (it holds the depths)")
    if not np.array_equal(constants["zuniq"].values, leaves.zuniq):
        raise ValueError("constants are not on the leaves of the grid, in order")
    coord = grid["zuniq"].variable
    if water_column is None:
        water_column = xr.DataArray(
            np.asarray(grid["depth_mean"].values, float),
            dims=CELLS,
            coords={"zuniq": constants["zuniq"]},
        )
    mask = xr.DataArray(
        ~leaves.blocked, dims=CELLS, coords={"zuniq": constants["zuniq"]}
    )
    kwargs.setdefault("ocean_mask", mask)
    del coord
    if method == "still":
        lik = th.still_tag_tide_likelihood(
            depth, constants, water_column=water_column, **kwargs
        )
        flag = lik["tide_found"]
    elif method == "pedersen":
        lik = th.pedersen_tide_likelihood(depth, constants, water_column, **kwargs)
        flag = lik["has_likelihood"]
    else:
        raise ValueError(f"method must be 'still' or 'pedersen', got {method!r}")
    out = lik["pdf"].rename("pdf_tide")
    return out.assign_coords(
        has_pdf_tide=("time", np.asarray(flag.values).astype(int)),
        zuniq=_zuniq_coord(leaves, grid),
    ).drop_vars("cell_ids", errors="ignore")


# --------------------------------------------------------------------------
# initial and final: mass
# --------------------------------------------------------------------------


def gaussian_mass_on_leaves(
    grid,
    pos,
    sigma,
    *,
    points_per_sigma=4.0,
    max_sub_levels=7,
    truncate=8.0,
    wet_fraction=False,
):
    """Probability mass of a Gaussian of the geodesic distance, in each leaf.

    The mass of a leaf is the integral of ``exp(-d**2 / (2 sigma**2))`` over its
    area, normalised so that the masses of the water leaves sum to 1.  The integral
    is a sum over the sub-cells of the leaf: a leaf larger than ``sigma /
    points_per_sigma`` is split into the children of the level that makes them that
    small (at most ``max_sub_levels`` levels down), and each child counts its
    area times the value at its centre.  The distances are geodesic, in metres, on the
    ellipsoid of the leaf set (``healpix_geo.nested.geodesic_distances`` between the
    point ``pos`` and the centre of the child, both put on level-29 cells so that the
    position is not moved to a cell centre).  Leaves farther than ``truncate`` sigma are zero.

    With the default ``points_per_sigma`` the error of the mid-point rule is below
    about 1 % of the mass of a leaf (it is tested against a finer integration);
    a leaf not larger than ``sigma / points_per_sigma`` is the value at its centre
    times its area.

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
        Multiply each leaf by its water share (the Gaussian over the water of the leaf
        rather than over the leaf).  Default ``False``: a water leaf counts whole.

    Returns
    -------
    xarray.DataArray or None
        Mass per leaf on ``cells`` (coordinate ``zuniq``), zero on land leaves, sums
        to 1.

    Raises
    ------
    ValueError
        When no water leaf is within ``truncate`` sigma of ``pos``.
    """
    import healpix_geo.nested as hgn

    if not pos:
        return None
    leaves = _as_leaves(grid)
    sigma_m = float(length_to_km(sigma, "sigma")) * 1000.0
    lon, lat = (
        float(np.ravel(getattr(pos[k], "data", pos[k]))[0])
        for k in ("longitude", "latitude")
    )
    ellipsoid = leaves.ellipsoid
    area = _ha().leaf_area(zuniq=leaves.zuniq, ellipsoid=ellipsoid)
    mass = np.zeros(len(leaves))
    step = sigma_m / points_per_sigma

    # Both ends of a distance are taken at level 29 (cells of a centimetre), so that
    # the position is the point itself, not the centre of a cell that contains it.
    pos29 = np.asarray(
        hgn.lonlat_to_healpix(
            np.array([lon]), np.array([lat]), 29, ellipsoid=ellipsoid
        ),
        dtype="uint64",
    )

    def distances(level, ids):
        ids = np.asarray(ids, dtype="uint64")
        c_lon, c_lat = hgn.healpix_to_lonlat(ids, level, ellipsoid=ellipsoid)
        fine = hgn.lonlat_to_healpix(c_lon, c_lat, 29, ellipsoid=ellipsoid)
        return hgn.geodesic_distances(
            pos29, np.asarray(fine, dtype="uint64")[None, :], 29, ellipsoid=ellipsoid
        )[0]

    for level in np.unique(leaves.levels):
        sel = np.flatnonzero((leaves.levels == level) & ~leaves.blocked)
        side = np.sqrt(area[sel])
        near = distances(int(level), leaves.ids[sel]) - 1.5 * side <= truncate * sigma_m
        sel, side = sel[near], side[near]
        sub = np.clip(
            np.ceil(np.log2(np.maximum(side / step, 1.0))), 0, max_sub_levels
        ).astype(int)
        sub = np.minimum(sub, 29 - int(level))
        for k in np.unique(sub):
            group = sel[sub == k]
            n_child = 4 ** int(k)
            children = (
                leaves.ids[group][:, None].astype("uint64") << np.uint64(2 * k)
            ) + np.arange(n_child, dtype="uint64")[None, :]
            d = distances(int(level) + int(k), children.ravel()).reshape(children.shape)
            value = np.exp(-0.5 * (d / sigma_m) ** 2).mean(axis=1)
            mass[group] = value * area[group]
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
        coordinates are carried through; they are never multiplied in).
    terms : mapping name -> DataArray
        The emission terms, e.g. ``{"pdf": temperature_term(...), "pdf_bathy":
        bathy_term(...), "pdf_tide": tide_term(...), "acoustic": ...}``; each on
        ``cells`` with the coordinate ``zuniq`` of ``grid``.  Their ``has_*`` flag
        coordinates (and ``use_*`` for the segments) are what
        :func:`pangeo_fish.pdf.combine_emission_pdf` reads.
    initial, final : xarray.DataArray, optional
        The masses (:func:`gaussian_mass_on_leaves`).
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
    for name, mass in (("initial", initial), ("final", final)):
        if mass is not None:
            _check_on_leaves(mass, leaves, name)
            data[name] = mass.rename(name)
    keep = [
        v
        for v in ("mask", "wet_fraction", "water_contact_from", "water_contact_to")
        if v in grid.variables
    ]
    ds = xr.Dataset(data).merge(grid[keep], compat="override", join="exact")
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
