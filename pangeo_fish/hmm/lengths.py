"""Reading a sigma given as a number (km) or as a ``pint`` length.

Every entry of ``sigma`` goes through :py:func:`length_to_km`, whether it is a helper
(``create_parameters``, ``optimize_pdf``), an estimator or a predictor, so that the
mistake of giving radians (the unit of earlier versions) as km is refused the same
way everywhere.  Stored values are trusted: :py:class:`KmLength` marks a number
that has been checked or read from stored parameters, and is not checked again.
"""

import numpy as np

__all__ = ["SMALL_SIGMA_KM", "KmLength", "length_to_km", "lengths_to_km"]

#: A bare number below this many km is refused as a sigma: it is probably radians,
#: the unit of earlier versions (0.004 rad is about 25 km).  0.1 km is 100 m per
#: time step, below the lower bound of the search (0.6371 km) and below the size of a
#: cell of every grid level up to 14, so no fit gives it; the radians habit (0.0001
#: to 0.05) is below it.  A ``pint`` length passes whatever its size.
SMALL_SIGMA_KM = 0.1

_NUMBERS = (int, float, np.integer, np.floating)


class KmLength(float):
    """A length in km that has been checked, or read from stored parameters."""


def _is_quantity(value):
    return hasattr(value, "units") and hasattr(value, "magnitude")


def length_to_km(value, name="sigma", *, min_bare_km=SMALL_SIGMA_KM):
    """A length as a :py:class:`KmLength` (a float) in km.

    Parameters
    ----------
    value : float or pint.Quantity
        A bare number is in km. A ``pint`` quantity must be a length
        (``ureg.Quantity(5, "km")``, ``"m"``, ...), of any size.
    name : str, default: "sigma"
        What the value is, for the messages.
    min_bare_km : float, default: 0.1
        A bare number below it is refused (probably radians). 0 accepts any
        positive number (for the tolerances of the search).

    Raises
    ------
    ValueError
        For a quantity that is not a length; for a value that is not finite and
        positive; for a bare number below ``min_bare_km``.
    TypeError
        If ``value`` is not a number or a quantity.
    """
    if isinstance(value, KmLength):
        return value
    if _is_quantity(value):
        try:
            is_length = value.check("[length]")
        except Exception:
            is_length = False
        if not is_length:
            raise ValueError(
                f"{name} is a distance in km per time step, got {value!r}, which is "
                "not a length. Give km, or a pint length (for example "
                f"ureg.Quantity({name}_km, 'km')). To reproduce a radians value of "
                "an earlier version, use "
                "pangeo_fish.hmm.legacy_radians.legacy_radians_to_km(sigma_rad, "
                "ellipsoid) (exact for a sphere, an approximation on an ellipsoid)."
            )
        result = float(np.asarray(value.to("km").magnitude, dtype=float))
        bare = False
    elif isinstance(value, (bool, np.bool_)) or not isinstance(value, _NUMBERS):
        raise TypeError(f"{name} must be a number (km) or a pint length, got {value!r}")
    else:
        result = float(value)
        bare = True

    if not (np.isfinite(result) and result > 0):
        raise ValueError(f"{name} must be a finite positive length, got {value!r}")
    if bare and result < min_bare_km:
        raise ValueError(
            f"{name}={result:g} is read as km ({result * 1000:g} m), which is "
            f"implausibly small: {name} is in km since this version of pangeo-fish, "
            "earlier versions took radians (0.004 rad is about 25 km). Give "
            "the value in km; or a pint length such as ureg.Quantity(50, 'm') if a "
            "width below 100 m is really meant; or, for an old radians value, "
            "pangeo_fish.hmm.legacy_radians.legacy_radians_to_km(sigma_rad, "
            "ellipsoid)."
        )
    return KmLength(result)


def lengths_to_km(values, name="sigma", *, min_bare_km=SMALL_SIGMA_KM):
    """A list of :py:class:`KmLength` (see :py:func:`length_to_km`).

    ``values`` is a number, a sequence of numbers or quantities, or a ``pint``
    quantity holding an array.
    """
    if _is_quantity(values):
        magnitude = np.asarray(values.magnitude)
        if magnitude.ndim > 0:
            items = [values.units * float(v) for v in magnitude.ravel()]
        else:
            items = [values]
    elif isinstance(values, _NUMBERS):
        items = [values]
    else:
        items = list(values)
    return [length_to_km(item, name, min_bare_km=min_bare_km) for item in items]
