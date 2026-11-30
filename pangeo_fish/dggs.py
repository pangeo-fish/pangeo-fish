"""Description of the HEALPix grid of a dataset.

xdggs 0.6 keeps the ellipsoid as given (``"WGS84"``), xdggs 0.7 resolves it to a
dictionary of numeric parameters. The ellipsoid is brought to one canonical form
wherever pangeo-fish reads it, so that both versions give the same results.
"""

import warnings
from functools import cache

import numpy as np

#: Ellipsoid assumed for a HEALPix grid that does not record one.
DEFAULT_ELLIPSOID = "WGS84"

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
