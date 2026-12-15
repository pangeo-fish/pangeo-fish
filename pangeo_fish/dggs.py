"""One description of the HEALPix grid and of the CF metadata, shared by the workflow.

A dataset becomes HEALPix when it is regridded. From then on the grid is described
by the attributes of its ``cell_ids`` coordinate, following the conventions read by
xdggs and the Zarr DGGS convention:

- ``grid_name``: ``"healpix"``
- ``level``: the refinement level (int)
- ``indexing_scheme``: ``"nested"`` or ``"ring"``
- ``ellipsoid``: the reference ellipsoid, in the canonical form returned by
  :py:func:`canonical_ellipsoid`

Decoding with xdggs (0.6 and 0.7) moves the grid into the index and empties the
attributes of ``cell_ids``; :py:func:`pangeo_fish.helpers.to_healpix` puts the
canonical attributes back. xdggs 0.7 also resolves a name into a dict of parameters
(or an ``Ellipsoid`` object), and some libraries only accept a name.
:py:func:`canonical_ellipsoid` maps all of these to one form: the name for a known
ellipsoid (``"WGS84"``, ``"sphere"``, ...), else a dict of numeric parameters. Every
function that needs the ellipsoid reads it through :py:func:`grid_ellipsoid`.

The variables written to Zarr carry the CF attributes of :py:data:`CF_ATTRS`
(added by :py:func:`with_cf_attrs` when missing). The stores are written by
:py:func:`pangeo_fish.storage.write_healpix_zarr` and read by
:py:func:`pangeo_fish.storage.open_healpix_zarr`.
"""

import warnings
from functools import cache
from numbers import Integral

import numpy as np

#: Ellipsoid assumed for a HEALPix grid that does not record one.
DEFAULT_ELLIPSOID = "WGS84"

CF_CONVENTIONS = "CF-1.11"

#: CF attributes of the variables produced by the workflow. Existing attributes are
#: never overwritten, so a more precise value set upstream (e.g. the units of the
#: model temperature on ``diff``) wins.
CF_ATTRS = {
    # names in a run store (see pangeo_fish.runstore)
    "pdf_temperature": {"long_name": "temperature emission probability", "units": "1"},
    "pdf_bathy": {"long_name": "bathymetry emission probability", "units": "1"},
    "pdf_acoustic": {"long_name": "acoustic detection probability", "units": "1"},
    "pdf_light": {"long_name": "light emission probability", "units": "1"},
    "pdf_tide": {"long_name": "tide emission probability", "units": "1"},
    "pdf_combined": {
        "long_name": "combined emission probability (normalised product of the terms)",
        "units": "1",
    },
    "has_pdf_temperature": {"long_name": "temperature evidence present", "units": "1"},
    "has_pdf_bathy": {"long_name": "bathymetry evidence present", "units": "1"},
    "has_pdf_acoustic": {"long_name": "acoustic evidence present", "units": "1"},
    "has_pdf_light": {"long_name": "light evidence present", "units": "1"},
    "has_pdf_tide": {"long_name": "tide evidence present", "units": "1"},
    "filled_cells": {
        "long_name": "number of water cells filled with the mean of the others",
        "units": "1",
    },
    "tide_found": {"long_name": "tide window used as evidence", "units": "1"},
    "tide_has_likelihood": {"long_name": "tide evidence present", "units": "1"},
    "tide_behav_found": {"long_name": "behaviour flag of the tide window"},
    "tide_ocean_mask": {"long_name": "ocean mask of the tide evidence"},
    "XE": {"long_name": "model sea surface elevation", "units": "m"},
    "H0": {"long_name": "model sea floor depth", "units": "m", "positive": "down"},
    "tag_temperature": {"long_name": "temperature recorded by the tag"},
    "tag_depth": {"long_name": "depth recorded by the tag", "positive": "down"},
    # names in memory (the workflow functions and the HMM)
    "pdf": {"long_name": "emission probability", "units": "1"},
    "acoustic": {"long_name": "acoustic detection probability", "units": "1"},
    "states": {"long_name": "state probability", "units": "1"},
    "initial": {"long_name": "probability of the release position", "units": "1"},
    "final": {"long_name": "probability of the recapture position", "units": "1"},
    "mask": {"long_name": "ocean mask"},
    "ocean_mask": {"long_name": "ocean mask"},
    "diff": {"long_name": "tag temperature minus model temperature"},
    "latitude": {
        "standard_name": "latitude",
        "long_name": "latitude of the cell centre",
        "units": "degrees_north",
    },
    "longitude": {
        "standard_name": "longitude",
        "long_name": "longitude of the cell centre",
        "units": "degrees_east",
    },
    "time": {"standard_name": "time"},
    # ``cell_ids`` gets no CF attributes: xdggs reads every attribute of
    # ``cell_ids`` as a grid parameter, so only the grid attributes belong there.
}

_GRID_KEYS = ("grid_name", "level", "indexing_scheme", "ellipsoid")
_PARAMETER_ALIASES = {
    "semi_major_axis": "semimajor_axis",
    "semi_minor_axis": "semiminor_axis",
}

#: Names tried when an ellipsoid is given by its parameters only, or by a name in
#: another case (e.g. ``"wgs84"``). Unknown names are skipped.
_KNOWN_NAMES = ("WGS84", "sphere", "GRS80", "WGS72", "unitsphere")


@cache
def _named_parameters(name):
    import healpix_geo.ellipsoid

    try:
        params = healpix_geo.ellipsoid.resolve(name)
    except Exception:
        return None
    return {k: float(v) for k, v in dict(params).items() if k != "name"}


def _known_name(name):
    """The spelling of ``name`` that healpix-geo knows, or ``None``."""
    if _named_parameters(name) is not None:
        return name
    for known in _KNOWN_NAMES:
        if known.casefold() == name.casefold() and _named_parameters(known):
            return known
    return None


def _same_parameters(a, b):
    keys = set(a) & set(b)
    return bool(keys) and all(np.isclose(a[k], b[k], rtol=1e-12) for k in keys)


class MissingEllipsoidWarning(UserWarning):
    """The ellipsoid of a HEALPix grid is not recorded: the default is assumed."""


def resolve_ellipsoid(ellipsoid=None, *, stacklevel=2):
    """Canonical form of ``ellipsoid``, or the default when none is recorded.

    Parameters
    ----------
    ellipsoid : None, str, dict or xdggs ellipsoid object
        As found in the ``cell_ids`` attributes or in ``ds.dggs.grid_info``.
        ``None`` means that the grid does not record an ellipsoid.
    stacklevel : int, default: 2
        Stack level of the warning.

    Returns
    -------
    str or dict
        The canonical ellipsoid (see :py:func:`canonical_ellipsoid`), or
        :py:data:`DEFAULT_ELLIPSOID` (``"WGS84"``) when ``ellipsoid`` is ``None``.

    Warns
    -----
    MissingEllipsoidWarning
        If ``ellipsoid`` is ``None``. Grids computed before the ellipsoid was
        recorded used a sphere: read as WGS84, their cells move by up to about 20 km
        in latitude. Record the ellipsoid in the ``cell_ids`` attributes, or pass
        ``ellipsoid="sphere"``, to read them back unchanged.
    """
    if ellipsoid is None:
        warnings.warn(
            "the ellipsoid of the HEALPix grid is not recorded: assuming "
            f"{DEFAULT_ELLIPSOID!r}. A grid computed before the ellipsoid was "
            "recorded used a sphere; if this is one, set the 'ellipsoid' attribute "
            "of cell_ids to 'sphere' (or pass ellipsoid='sphere'), otherwise the "
            "cell positions shift by up to about 20 km in latitude.",
            MissingEllipsoidWarning,
            stacklevel=stacklevel,
        )
        return DEFAULT_ELLIPSOID
    return canonical_ellipsoid(ellipsoid)


def canonical_ellipsoid(ellipsoid):
    """Return the canonical form of a HEALPix ``ellipsoid``.

    Parameters
    ----------
    ellipsoid : None, str, dict or xdggs ellipsoid object
        As found in the ``cell_ids`` attributes or in ``ds.dggs.grid_info``.
        ``None`` stands for :py:data:`DEFAULT_ELLIPSOID` (with a
        :py:class:`MissingEllipsoidWarning`, see :py:func:`resolve_ellipsoid`).

    Returns
    -------
    str or dict
        The name (e.g. ``"WGS84"``, ``"sphere"``) when the ellipsoid is a named one
        with its standard parameters, else a dict of its numeric parameters
        (``semimajor_axis`` and ``inverse_flattening``, or ``radius``).
    """
    if ellipsoid is None:
        return resolve_ellipsoid(None, stacklevel=3)
    if isinstance(ellipsoid, str):
        name = _known_name(ellipsoid)
        if name is None:
            raise ValueError(f"unknown ellipsoid name {ellipsoid!r}")
        return name
    if hasattr(ellipsoid, "to_dict"):
        ellipsoid = ellipsoid.to_dict()
    if not hasattr(ellipsoid, "items"):
        raise TypeError(f"cannot interpret {ellipsoid!r} as an ellipsoid")

    params = {
        _PARAMETER_ALIASES.get(key, key): value for key, value in ellipsoid.items()
    }
    name = params.pop("name", None)
    params = {k: float(v) for k, v in params.items() if v is not None}
    if name is not None:
        known = _known_name(str(name))
        named = _named_parameters(known) if known is not None else None
        if named is not None and (not params or _same_parameters(params, named)):
            return known
    if not params:
        raise ValueError(f"cannot interpret {ellipsoid!r} as an ellipsoid")
    if name is None:
        # e.g. xdggs ``Ellipsoid(name=None)``: recognise a known ellipsoid
        for known in _KNOWN_NAMES:
            named = _named_parameters(known)
            if (
                named is not None
                and set(named) == set(params)
                and _same_parameters(params, named)
            ):
                return known
    return params


def grid_ellipsoid(obj, default=None):
    """Return the canonical ellipsoid of a HEALPix Dataset, DataArray or ``cell_ids``.

    The xdggs index wins when the object is decoded; else the ``ellipsoid``
    attribute of ``cell_ids`` is used, else ``default`` (``None``: the default
    of :py:func:`canonical_ellipsoid`, the only place where it is set).
    """
    ellipsoid = None
    try:
        ellipsoid = obj.dggs.grid_info.ellipsoid
    except Exception:
        pass
    if ellipsoid is None:
        try:
            attrs = obj["cell_ids"].attrs
        except Exception:
            attrs = getattr(obj, "attrs", {})
        ellipsoid = attrs.get("ellipsoid", default)
    return canonical_ellipsoid(ellipsoid)


def zuniq_ellipsoid(obj, default=None):
    """Return the canonical ellipsoid recorded on a ``zuniq`` coordinate.

    Parameters
    ----------
    obj : xarray.Dataset, xarray.DataArray, mapping
        A dataset or array with a ``zuniq`` coordinate, or the attributes of that
        coordinate.
    default : optional
        Used when no ellipsoid is recorded (``None``: the default of
        :py:func:`canonical_ellipsoid`, with its warning).

    Returns
    -------
    str or dict
        See :py:func:`canonical_ellipsoid`.
    """
    try:
        attrs = obj["zuniq"].attrs
    except (KeyError, AttributeError, TypeError):
        attrs = obj
    return canonical_ellipsoid(attrs.get("ellipsoid", default))


def grid_attrs(ds, *, record_missing=True):
    """Return the canonical grid attributes of the HEALPix dataset ``ds``.

    Parameters
    ----------
    ds : xarray.Dataset
    record_missing : bool, default: True
        What to do when the grid does not record its ellipsoid. If ``True`` (when a
        store is written), the default ellipsoid is recorded, with a
        :py:class:`MissingEllipsoidWarning`. If ``False`` (when a store is read), the
        ``ellipsoid`` entry is left out: the dataset must not claim an ellipsoid that
        nobody recorded, otherwise a store written by an earlier version (computed on
        a sphere) would look like a WGS84 one for good, and the checks that compare
        the ellipsoid of two stores could not see that it is unknown.

    Returns ``None`` when ``ds`` has no ``cell_ids`` or no known level.
    """
    if "cell_ids" not in ds.variables:
        return None
    attrs = dict(ds["cell_ids"].attrs)
    try:
        info = ds.dggs.grid_info
    except Exception:
        info = None
    if info is not None:
        attrs["level"] = info.level
        attrs["indexing_scheme"] = getattr(info, "indexing_scheme", None) or attrs.get(
            "indexing_scheme"
        )
        if getattr(info, "ellipsoid", None) is not None:
            attrs["ellipsoid"] = info.ellipsoid
    if attrs.get("level") is None:
        return None
    level = attrs["level"]
    if not isinstance(level, Integral):
        level = int(np.asarray(level).item())
    result = {
        "grid_name": "healpix",
        "level": int(level),
        "indexing_scheme": attrs.get("indexing_scheme") or "nested",
    }
    if attrs.get("ellipsoid") is not None or record_missing:
        result["ellipsoid"] = canonical_ellipsoid(attrs.get("ellipsoid"))
    return result


def with_grid_attrs(ds, *, record_missing=True):
    """Return ``ds`` with the canonical grid attributes on ``cell_ids``.

    Other attributes of ``cell_ids`` are kept. ``ds`` is returned unchanged when it
    has no HEALPix grid. See :py:func:`grid_attrs` for ``record_missing``.
    """
    attrs = grid_attrs(ds, record_missing=record_missing)
    if attrs is None:
        return ds
    ds = ds.copy()
    ds["cell_ids"].attrs.update(attrs)
    return ds


def for_explore(obj):
    """Prepare a decoded HEALPix object for ``obj.dggs.explore()``.

    xdggs 0.7 reads ``obj.variables`` for the ``latitude``/``longitude``
    coordinates, which a DataArray does not have. Without them, xdggs computes the
    cell centres from the grid (and its ellipsoid) itself.
    """
    return obj.drop_vars(["latitude", "longitude"], errors="ignore")


def with_cf_attrs(ds):
    """Return ``ds`` with the CF attributes of :py:data:`CF_ATTRS` where missing.

    Also sets the global ``Conventions`` attribute. Existing attributes win.
    """
    ds = ds.copy()
    for name, attrs in CF_ATTRS.items():
        if name in ds.variables:
            current = ds[name].attrs
            ds[name].attrs = {
                k: v for k, v in attrs.items() if k not in current
            } | dict(current)
    if "Conventions" not in ds.attrs:
        ds.attrs["Conventions"] = CF_CONVENTIONS
    return ds
