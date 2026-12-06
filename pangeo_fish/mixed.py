"""The leaf set of a mixed-level HEALPix grid.

A mixed-level grid is a set of non-overlapping HEALPix cells ("leaves") of different
levels. The leaves are identified by the coordinate ``zuniq`` on the dimension
``cells`` (``healpix_geo.zuniq``: the level is encoded in the id). Every term of a
computation (emission, kernel, mask) must be on the same leaves in the same order, so
this module never reorders: input that is not sorted raises an error.

:py:func:`read_leaf_set` checks a dataset and returns a :py:class:`LeafSet`. It does
no computation on the grid: the conversions, the cell centres and the ellipsoid come
from ``healpix_geo`` and :py:mod:`pangeo_fish.dggs`. The overlap and the 2:1 balance
of the leaves are checked by ``healpix_analyse.multiorder_filter_operator``.
"""

from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass

import numpy as np
import xarray as xr

from pangeo_fish.dggs import zuniq_ellipsoid
from pangeo_fish.lengths import length_to_km

__all__ = [
    "LeafSet",
    "read_leaf_set",
    "check_same_leaves",
    "leaf_area_km2",
    "water_area_km2",
    "STUCK_LEAVING_MASS",
    "leaving_mass",
    "stuck_leaves",
]

#: Ellipsoids accepted for a leaf set ("sphere" is for regression tests only).
ELLIPSOIDS = ("WGS84", "sphere")

_CONTACT_NAMES = ("water_contact_from", "water_contact_to")


@dataclass(frozen=True)
class LeafSet:
    """The leaves of a mixed-level grid, as arrays over the leaves.

    Attributes
    ----------
    zuniq : numpy.ndarray of uint64
        The leaf ids, strictly ascending.
    levels : numpy.ndarray of int64
        The HEALPix level of each leaf.
    ids : numpy.ndarray of uint64
        The NESTED id of each leaf at its own level.
    blocked : numpy.ndarray of bool
        ``True`` for a leaf that is land inside the set (``~mask``).
    wet_fraction : numpy.ndarray of float64 or None
        The share of each leaf that is water, in ``(0, 1]``.
    contacts : tuple of numpy.ndarray or None
        Pairs of leaf positions joined by water, as ``(first, second)``. ``None``
        means no contact information (the library uses the geometric adjacency);
        two empty arrays mean explicitly no contact (no water joins any two leaves).
    ellipsoid : str
        ``"WGS84"`` or ``"sphere"``.
    lon, lat : numpy.ndarray of float64
        The leaf centres in degrees, on ``ellipsoid``.
    """

    zuniq: np.ndarray
    levels: np.ndarray
    ids: np.ndarray
    blocked: np.ndarray
    wet_fraction: np.ndarray | None
    contacts: tuple[np.ndarray, np.ndarray] | None
    ellipsoid: str
    lon: np.ndarray
    lat: np.ndarray

    def __len__(self):
        return self.zuniq.size


def _as_uint64(values, what):
    values = np.asarray(values)
    if values.dtype.kind not in "iu":
        raise ValueError(f"{what} must be integers, got dtype {values.dtype}")
    if values.dtype.kind == "i" and values.size and values.min() < 0:
        raise ValueError(f"{what} must not be negative")
    return values.astype("uint64")


def _decode(zuniq):
    """Levels and NESTED ids of ``zuniq``; the error names the first invalid id."""
    import healpix_geo.nested
    import healpix_geo.zuniq

    def roundtrip(ids):
        nested, depth = healpix_geo.zuniq.to_nested(ids)
        back = healpix_geo.nested.to_zuniq(nested, depth)
        if not np.array_equal(back, ids):
            raise ValueError("not a canonical zuniq id")
        return nested, depth

    try:
        nested, depth = roundtrip(zuniq)
    except ValueError as error:
        # Find the first invalid id with the same library call (bisection).
        low, high = 0, zuniq.size
        while high - low > 1:
            middle = (low + high) // 2
            try:
                roundtrip(zuniq[low:middle])
                low = middle
            except ValueError:
                high = middle
        raise ValueError(
            f"zuniq cannot be decoded: the id {int(zuniq[low])} at position {low}"
            f" is not a valid HEALPix zuniq id ({error})"
        ) from error
    return depth.astype("int64"), nested.astype("uint64")


def _check_sorted(zuniq):
    bad = np.flatnonzero(zuniq[1:] <= zuniq[:-1])
    if bad.size == 0:
        return
    i = int(bad[0]) + 1
    if zuniq[i] == zuniq[i - 1]:
        raise ValueError(
            f"zuniq has a duplicated leaf: the id {int(zuniq[i])} is at positions"
            f" {i - 1} and {i}. Remove the repeated leaf from every variable."
        )
    raise ValueError(
        f"zuniq must be strictly ascending: position {i} ({int(zuniq[i])}) is"
        f" smaller than position {i - 1} ({int(zuniq[i - 1])}). Sort the dataset"
        ' with ds.sortby("zuniq"), and every other term with it; the leaves are'
        " never reordered silently."
    )


def _resolve_ellipsoid(zuniq_attrs, ellipsoid):
    recorded = zuniq_attrs.get("ellipsoid")
    if recorded is None and ellipsoid is None:
        name = zuniq_ellipsoid(zuniq_attrs)  # MissingEllipsoidWarning, WGS84 assumed
    elif recorded is None:
        name = zuniq_ellipsoid({"ellipsoid": ellipsoid})
    else:
        name = zuniq_ellipsoid(zuniq_attrs)
        if ellipsoid is not None and zuniq_ellipsoid({"ellipsoid": ellipsoid}) != name:
            raise ValueError(
                f"ellipsoid={ellipsoid!r} differs from the ellipsoid recorded on"
                f" zuniq ({name!r}): recompute the grid, or pass the recorded one"
            )
    if name not in ELLIPSOIDS:
        raise ValueError(f"the ellipsoid must be one of {ELLIPSOIDS}, got {name!r}")
    return name


def _read_contacts(ds, zuniq):
    present = [name in ds.variables for name in _CONTACT_NAMES]
    if not any(present):
        return None
    if not all(present):
        raise ValueError(
            f"{_CONTACT_NAMES[0]} and {_CONTACT_NAMES[1]} go together: only"
            f" {_CONTACT_NAMES[present.index(True)]} is present"
        )
    if ds[_CONTACT_NAMES[0]].size != ds[_CONTACT_NAMES[1]].size:
        raise ValueError(
            f"{_CONTACT_NAMES[0]} and {_CONTACT_NAMES[1]} must have the same length"
        )
    positions = []
    for name in _CONTACT_NAMES:
        var = ds[name]
        if var.dims != ("water_contacts",):
            raise ValueError(
                f"{name} must be on the dimension 'water_contacts', got {var.dims}"
            )
        if var.size == 0:  # explicitly no contact: no edge at all
            positions.append(np.empty(0, dtype="int64"))
            continue
        ids = _as_uint64(var.values, name)
        pos = np.searchsorted(zuniq, ids)
        known = pos < zuniq.size
        known[known] = zuniq[pos[known]] == ids[known]
        if not known.all():
            k = int(np.flatnonzero(~known)[0])
            raise ValueError(
                f"{name} has an unknown leaf at position {k}: the id {int(ids[k])} is not in zuniq"
            )
        positions.append(pos.astype("int64"))
    same = np.flatnonzero(positions[0] == positions[1])
    if same.size:
        k = int(same[0])
        raise ValueError(
            f"{_CONTACT_NAMES[0]} and {_CONTACT_NAMES[1]} name the same leaf at"
            f" position {k} (zuniq {int(zuniq[positions[0][k]])}): a contact joins"
            " two different leaves"
        )
    return positions[0], positions[1]


def read_leaf_set(ds: xr.Dataset, *, ellipsoid: str | None = None) -> LeafSet:
    """Check a dataset on a mixed-level grid and return its leaf set.

    Parameters
    ----------
    ds : xarray.Dataset
        The coordinate ``zuniq`` on the dimension ``cells``. Optional variables:
        ``mask`` (bool on ``cells``, ``False`` is land: the leaf is blocked),
        ``wet_fraction`` (on ``cells``, in ``(0, 1]`` on every leaf, blocked ones
        included: use 1 where the leaf is land), and the pairs of leaves
        joined by water ``water_contact_from`` and ``water_contact_to`` (zuniq ids
        on the dimension ``water_contacts``).
    ellipsoid : {"WGS84", "sphere"}, optional
        Must equal the ``ellipsoid`` attribute of ``zuniq`` when both are given.
        Without either, WGS84 is assumed with a
        :py:class:`pangeo_fish.dggs.MissingEllipsoidWarning`. ``"sphere"`` is for
        regression tests.

    Returns
    -------
    LeafSet

    Raises
    ------
    ValueError
        If ``zuniq`` is not a nonempty one-dimensional integer coordinate on
        ``cells``, has ids that cannot be decoded, is not strictly ascending
        (the message names the first violation), if ``cell_ids`` or ``cell_level``
        are present (a fixed-level grid), or if ``mask``, ``wet_fraction`` or the
        contacts are not as described above (a contact from a leaf to itself is
        refused; two zero-length contact variables are valid and mean no contact).

    Notes
    -----
    The overlap between leaves and the 2:1 balance are NOT checked here. They are
    checked by ``healpix_analyse.multiorder_filter_operator`` when the operator is
    built.
    """
    for name in ("cell_ids", "cell_level"):
        if name in ds.variables:
            raise ValueError(
                f"{name!r} is present: a mixed-level grid is identified by zuniq"
                f" only. Drop {name!r} (a fixed-level grid has no leaf set)."
            )
    if "zuniq" not in ds.coords:
        raise ValueError("the dataset has no 'zuniq' coordinate")
    coord = ds["zuniq"]
    if coord.dims != ("cells",):
        raise ValueError(f"zuniq must be on the dimension 'cells', got {coord.dims}")
    if coord.size == 0:
        raise ValueError("zuniq is empty")
    zuniq = _as_uint64(coord.values, "zuniq")
    levels, ids = _decode(zuniq)
    _check_sorted(zuniq)
    name = _resolve_ellipsoid(coord.attrs, ellipsoid)

    if "mask" in ds.variables:
        mask = ds["mask"]
        if mask.dims != ("cells",) or mask.dtype != bool:
            raise ValueError(
                "mask must be a bool variable on 'cells' (True is water), got"
                f" dtype {mask.dtype} on {mask.dims}"
            )
        blocked = ~mask.values
    else:
        blocked = np.zeros(zuniq.size, dtype=bool)

    wet = None
    if "wet_fraction" in ds.variables:
        var = ds["wet_fraction"]
        if var.dims != ("cells",):
            raise ValueError(f"wet_fraction must be on 'cells', got {var.dims}")
        wet = np.asarray(var.values, dtype="float64")
        bad = ~((wet > 0.0) & (wet <= 1.0))  # also catches NaN
        if bad.any():
            k = int(np.flatnonzero(bad)[0])
            hint = (
                ". This leaf is blocked (land): the library still needs a value in"
                " (0, 1] there, so set it to 1 for blocked leaves"
                if blocked[k]
                else ""
            )
            raise ValueError(
                f"wet_fraction must be in (0, 1]: position {k} (zuniq {int(zuniq[k])}) is {wet[k]}"
                + hint
            )

    contacts = _read_contacts(ds, zuniq)

    import healpix_geo.zuniq

    lon, lat = healpix_geo.zuniq.healpix_to_lonlat(zuniq, name)
    return LeafSet(
        zuniq=zuniq,
        levels=levels,
        ids=ids,
        blocked=blocked,
        wet_fraction=wet,
        contacts=contacts,
        ellipsoid=name,
        lon=np.asarray(lon, dtype="float64"),
        lat=np.asarray(lat, dtype="float64"),
    )


def _term_zuniq(term, label):
    if isinstance(term, LeafSet):
        return term.zuniq
    if isinstance(term, xr.Dataset | xr.DataArray):
        if "zuniq" not in term.coords:
            raise ValueError(f"{label} has no 'zuniq' coordinate")
        if term["zuniq"].dims != ("cells",):
            raise ValueError(
                f"{label}: zuniq must be on the dimension 'cells', got {term['zuniq'].dims}"
            )
        values = term["zuniq"].values
    else:
        values = np.asarray(term)
    if values.ndim != 1:
        raise ValueError(
            f"{label}: zuniq must be one-dimensional, got shape {values.shape}"
        )
    return _as_uint64(values, f"{label}: zuniq")


def check_same_leaves(a, b, *more, names: tuple[Hashable, ...] | None = None) -> None:
    """Check that every term is on the same leaves, in the same order.

    xarray does not align a non-index coordinate: a term whose leaves are reordered
    would be combined position by position, without any error. This function compares
    the ``zuniq`` values of every term with ``numpy.array_equal`` and never reorders.

    Parameters
    ----------
    a, b, *more : LeafSet, xarray.Dataset, xarray.DataArray or array-like
        The terms. The first one is the reference. Datasets and arrays need a
        ``zuniq`` coordinate.
    names : tuple of str, optional
        One label per term, used in the error message.

    Raises
    ------
    ValueError
        At the first term that differs from the reference: different size, same
        leaves in another order, or the first leaf that differs.
    """
    terms = (a, b, *more)
    labels = (
        tuple(names)
        if names is not None
        else tuple(f"term {i}" for i in range(len(terms)))
    )
    if len(labels) != len(terms):
        raise ValueError(f"names has {len(labels)} labels for {len(terms)} terms")
    ref = _term_zuniq(a, labels[0])
    for term, label in zip(terms[1:], labels[1:], strict=True):
        other = _term_zuniq(term, label)
        if other.shape == ref.shape and np.array_equal(other, ref):
            continue
        if other.shape != ref.shape:
            raise ValueError(
                f"{label} has {other.size} leaves, {labels[0]} has {ref.size}:"
                " the terms are not on the same leaf set"
            )
        k = int(np.flatnonzero(other != ref)[0])
        if np.array_equal(np.sort(other), np.sort(ref)):
            hint = (
                "the leaves are the same in another order: sort the term with"
                ' .sortby("zuniq") (nothing is reordered silently)'
            )
        else:
            hint = "the terms are not on the same leaf set"
        raise ValueError(
            f"{label} differs from {labels[0]} at position {k}: zuniq"
            f" {int(other[k])} against {int(ref[k])}; {hint}"
        )


def leaf_area_km2(leaves: LeafSet) -> np.ndarray:
    """Area of each leaf in km2, on the ellipsoid of the leaf set.

    The area comes from ``healpix_analyse.leaf_area`` (square metres).
    """
    import healpix_analyse

    return (
        np.asarray(
            healpix_analyse.leaf_area(leaves.levels, ellipsoid=leaves.ellipsoid),
            dtype="float64",
        )
        / 1.0e6
    )


def water_area_km2(leaves: LeafSet) -> np.ndarray:
    """Water area of each leaf in km2: the leaf area times its ``wet_fraction``.

    This is the area the movement kernel gives a target leaf (``wet_fraction`` goes
    to the library unchanged); without ``wet_fraction`` it is the leaf area.
    """
    area = leaf_area_km2(leaves)
    if leaves.wet_fraction is not None:
        area = area * np.asarray(leaves.wet_fraction, dtype="float64")
    return area


#: A water leaf is "stuck" when the mass that leaves it in one time step is below
#: this share of its mass (1 %): after ten steps the fish has still left it with
#: less than a tenth of its mass at best.
STUCK_LEAVING_MASS = 1.0e-2


def leaving_mass(operator) -> np.ndarray:
    """Share of the mass of each leaf that leaves it in one time step.

    ``operator`` is a ``healpix_analyse.FilterOperator`` (the forward operator
    of the HMM: row ``i``, column ``j`` is the weight of moving from leaf ``j`` to
    leaf ``i``, a column sums to one). The mass that stays is the diagonal, so the
    share that leaves leaf ``j`` is ``1 - A[j, j]``, divided by the column sum (one
    for an operator with ``normalization="source"``; a leaf without any weight
    leaves nothing, share 0). It is one pass over the stored weights.
    """
    offsets = np.asarray(operator.row_offsets)
    columns = np.asarray(operator.column_indices)
    weights = np.asarray(operator.weights, dtype="float64")
    n = offsets.size - 1
    rows = np.repeat(np.arange(n), np.diff(offsets))
    diagonal = np.zeros(n)
    on_diagonal = rows == columns
    diagonal[rows[on_diagonal]] = weights[on_diagonal]
    total = np.bincount(columns, weights=weights, minlength=n)[:n]
    kept = np.divide(diagonal, total, out=np.ones(n), where=total > 0)
    return 1.0 - kept


def stuck_leaves(
    operator, leaves: LeafSet | None = None, *, sigma_km=None, threshold=None
) -> dict:
    """The water leaves that the movement operator leaves (almost) in place.

    A leaf is stuck when less than ``threshold`` of its mass leaves it in one
    time step (see :py:func:`leaving_mass`; default ``STUCK_LEAVING_MASS``, 1 %).
    This reads the operator that the HMM uses, so it counts the distances through
    water, the lattice correction and the weights as they are, not a nominal
    spacing. Only water (non-blocked) leaves are counted.

    Parameters
    ----------
    operator : healpix_analyse.FilterOperator or MixedWaterKernels
        The forward operator, or the kernels, with ``sigma_km`` (the operator of
        that sigma is taken from the cache of the kernels, or built once).
    leaves : pangeo_fish.mixed.LeafSet, optional
        Default: the leaf set of the kernels (needed with an operator).
    sigma_km : float or pint.Quantity, optional
        With kernels: the sigma, in km per time step. Recorded in the result.
    threshold : float, optional
        Share of the mass below which a leaf is stuck.

    Returns
    -------
    dict
        Plain numbers and strings (JSON): ``sigma_km``, ``threshold``,
        ``n_water`` and ``n_stuck`` (leaves), ``stuck_by_level`` and
        ``water_by_level`` (leaf count by level, keys are the levels as strings,
        only levels with a water leaf, resp. a stuck one), ``water_area_km2`` and
        ``stuck_area_km2``, ``stuck_area_share`` (water area = leaf area from
        ``healpix_analyse.leaf_area`` times ``wet_fraction`` (1 if absent); the
        share of the water area that is stuck), ``max_stuck_level`` (the
        largest level with a stuck leaf, ``None`` if none).
    """
    threshold = STUCK_LEAVING_MASS if threshold is None else float(threshold)
    if hasattr(operator, "csr_arrays"):
        if sigma_km is None:
            raise ValueError("sigma_km is required when the kernels are given")
        leaves = operator.leaf_set if leaves is None else leaves
        operator = operator.csr_arrays(sigma_km)
    if leaves is None:
        raise ValueError("leaves is required when an operator is given")
    left = leaving_mass(operator)
    if left.size != len(leaves):
        raise ValueError(
            f"the operator has {left.size} rows and the leaf set {len(leaves)} leaves"
        )
    water = ~leaves.blocked
    stuck = water & (left < threshold)
    area = leaf_area_km2(leaves)
    levels = np.asarray(leaves.levels)

    def by_level(selection):
        values, counts = np.unique(levels[selection], return_counts=True)
        return {str(int(v)): int(c) for v, c in zip(values, counts)}

    # the water area of a leaf is its area times the share that is water
    if leaves.wet_fraction is not None:
        area = area * np.asarray(leaves.wet_fraction, dtype=float)
    water_area = float(area[water].sum())
    stuck_area = float(area[stuck].sum())
    return {
        "sigma_km": (
            None if sigma_km is None else float(length_to_km(sigma_km, "sigma"))
        ),
        "threshold": threshold,
        "n_water": int(water.sum()),
        "n_stuck": int(stuck.sum()),
        "stuck_by_level": by_level(stuck),
        "water_by_level": by_level(water),
        "water_area_km2": water_area,
        "stuck_area_km2": stuck_area,
        "stuck_area_share": stuck_area / water_area if water_area > 0 else 0.0,
        "max_stuck_level": int(levels[stuck].max()) if stuck.any() else None,
    }
