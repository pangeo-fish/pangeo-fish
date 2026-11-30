"""Description of the HEALPix grid of a dataset.

xdggs 0.6 keeps the ellipsoid as given (``"WGS84"``), xdggs 0.7 resolves it to a
dictionary of numeric parameters. The ellipsoid is brought to one canonical form
wherever pangeo-fish reads it, so that both versions give the same results.
"""

from functools import cache

import numpy as np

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


def canonical_ellipsoid(ellipsoid):
    """Return the canonical form of a HEALPix ``ellipsoid``.

    Parameters
    ----------
    ellipsoid : None, str, dict or xdggs ellipsoid object
        As found in the ``cell_ids`` attributes or in ``ds.dggs.grid_info``.
        ``None`` stands for the sphere used by default.

    Returns
    -------
    str or dict
        The name (e.g. ``"WGS84"``, ``"sphere"``) when the ellipsoid is a named one
        with its standard parameters, else a dict of its numeric parameters
        (``semimajor_axis`` and ``inverse_flattening``, or ``radius``).
    """
    if ellipsoid is None:
        return "sphere"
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
