"""Input, output and units of the movement scale ``sigma`` (km per time step).

The computation hands sigma in metres to the libraries (see
:py:mod:`pangeo_fish.hmm.legacy_radians` for the only radius left, which serves
radians of earlier versions); this module is about what users and files hold:

* :py:func:`length_to_km` reads a sigma (a number in km, or a ``pint`` length);
* :py:func:`parameters_in_km` reads the parameters of a run, converting the ones
  written before ``sigma`` was in km (in radians, without ``sigma_units``);
* :py:func:`unit_keys` builds the keys that the parameters carry with ``sigma``
  (``sigma_units``, ``time_step_seconds``, ``sigma_km_per_day``).
"""

import copy
import datetime
import warnings

import numpy as np
import pandas as pd

from pangeo_fish.hmm.legacy_radians import legacy_radians_to_km

#: The unit of ``sigma`` everywhere in pangeo-fish.
SIGMA_UNITS = "km"

__all__ = [
    "SIGMA_UNITS",
    "DEFAULT_SIGMA_MIN_KM",
    "SMALL_SIGMA_KM",
    "SigmaUnitsWarning",
    "length_to_km",
    "lengths_to_km",
    "parameters_in_km",
    "sigma_km_per_day",
    "time_step_to_seconds",
    "unit_keys",
    "sigma_variable_in_km",
]

#: Default lower bound of the sigma search, in km. It is 1e-4 radians, the lower
#: bound of the versions that took sigma in radians, on the authalic sphere of WGS84
#: (1e-4 x 6371.007 km = 0.6371 km): below it no movement can be resolved on the
#: grid levels used for tags, and the fit is not a speed.
DEFAULT_SIGMA_MIN_KM = 0.6371

#: A bare number given as a sigma below this many km is probably radians (the unit
#: of earlier versions: 0.004 rad is 25 km): a warning is emitted. 0.1 km is 100 m
#: per time step, below the lower bound of the search (0.6371 km) and below the
#: size of a cell of every grid level up to 14, so no fit gives it; the radians
#: habit (0.0001 to 0.05) is below it.
SMALL_SIGMA_KM = 0.1


class SigmaUnitsWarning(UserWarning):
    """The unit of a sigma is doubtful (radians of earlier versions?) or converted."""


_NUMBERS = (int, float, np.integer, np.floating)


def _is_quantity(value):
    return hasattr(value, "units") and hasattr(value, "magnitude")


def length_to_km(value, name="sigma", *, warn_small=True, stacklevel=2):
    """A length as a float in km.

    Parameters
    ----------
    value : float or pint.Quantity
        A bare number is in km. A ``pint`` quantity must be a length
        (``ureg.Quantity(5, "km")``, ``"m"``, ...).
    name : str, default: "sigma"
        What the value is, for the messages.
    warn_small : bool, default: True
        Warn about a bare number below :py:data:`SMALL_SIGMA_KM` (probably radians).

    Raises
    ------
    ValueError
        For a quantity that is not a length (an angle: convert it with
        ``sigma_km = sigma_rad * R``).
    TypeError
        If ``value`` is not a number or a quantity.
    """
    if _is_quantity(value):
        try:
            is_length = value.check("[length]")
        except Exception:
            is_length = False
        if not is_length:
            raise ValueError(
                f"{name} is a distance in km per time step, got {value!r}, which is "
                f"not a length. An angle in radians converts to km with "
                f"{name}_km = {name}_rad * R, R = the Earth radius of the grid "
                f"(about 6371 km, pangeo_fish.helpers.earth_radius_from_ellipsoid"
                f"(ellipsoid) gives it): give the result, or a pint length "
                f"(for example ureg.Quantity({name}_km, 'km'))."
            )
        return float(np.asarray(value.to("km").magnitude, dtype=float))

    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"{name} must be a number (km) or a pint length, got {value!r}")

    result = float(value)
    if warn_small and 0 < abs(result) < SMALL_SIGMA_KM:
        warnings.warn(
            f"{name}={result:g} is read as km ({result * 1000:g} m per time step), "
            f"which is implausibly small. {name} is in km since this version of "
            "pangeo-fish; earlier versions took radians (multiply by the Earth "
            "radius, 6371 km, to convert: 0.004 rad is about 25 km). Give a "
            "pint length to be explicit, or ignore this warning if the value is "
            "meant.",
            SigmaUnitsWarning,
            stacklevel=stacklevel,
        )
    return result


def lengths_to_km(values, name="sigma", *, warn_small=True, stacklevel=2):
    """A list of lengths as a list of floats in km (see :py:func:`length_to_km`).

    ``values`` is a number, a sequence of numbers or quantities, or a ``pint``
    quantity holding an array. ``stacklevel`` is the one of :py:func:`warnings.warn`
    seen from this function (2: the warning points at its caller).
    """
    if _is_quantity(values):
        magnitude = np.asarray(values.magnitude)
        if magnitude.ndim > 0:
            items = [values.units * float(v) for v in magnitude.ravel()]
        else:
            items = [values]
    elif isinstance(values, (int, float, np.integer, np.floating)):
        items = [values]
    else:
        items = list(values)
    result = []
    for item in items:
        result.append(
            length_to_km(
                item, name, warn_small=warn_small, stacklevel=stacklevel + 1
            )
        )
    return result


def time_step_to_seconds(time_step):
    """The length of a time step in seconds.

    Parameters
    ----------
    time_step : number, timedelta-like, pint.Quantity or str
        A number is in seconds. ``datetime.timedelta``, ``numpy.timedelta64``,
        ``pandas.Timedelta``, an ISO 8601 duration or a pandas offset string
        (``"PT1H"``, ``"1h"``) and a ``pint`` time are accepted.
    """
    if _is_quantity(time_step):
        return float(np.asarray(time_step.to("s").magnitude, dtype=float))
    if isinstance(time_step, (np.timedelta64, datetime.timedelta)):
        seconds = pd.Timedelta(time_step).total_seconds()
    elif isinstance(time_step, _NUMBERS) and not isinstance(time_step, bool):
        seconds = float(time_step)
    else:
        seconds = pd.Timedelta(time_step).total_seconds()
    if not seconds > 0:
        raise ValueError(f"the time step must be positive, got {time_step!r}")
    return seconds


def sigma_km_per_day(sigma_km, time_step_seconds):
    """The sigma as a speed that does not depend on the time step.

    ``sigma_step * sqrt(1 day / step)``: the displacement of a random walk grows
    with the square root of time.
    """
    scale = np.sqrt(86400.0 / float(time_step_seconds))
    return [float(s) * float(scale) for s in sigma_km]


def unit_keys(sigma_km, time_step=None):
    """The keys written with ``sigma`` in the parameters.

    Returns ``{"sigma_units": "km"}`` and, when the time step is known,
    ``time_step_seconds`` and ``sigma_km_per_day`` (the sigma per time step times
    ``sqrt(1 day / time step)``, for reading).
    """
    keys = {"sigma_units": SIGMA_UNITS}
    if time_step is not None:
        seconds = time_step_to_seconds(time_step)
        keys["time_step_seconds"] = seconds
        keys["sigma_km_per_day"] = sigma_km_per_day(sigma_km, seconds)
    return keys


def parameters_in_km(params, ellipsoid=None, *, time_step=None, where="the parameters"):
    """The parameters of a run with ``sigma`` in km.

    Parameters written by this version carry ``sigma_units: "km"`` and are returned
    as they are (the time step and ``sigma_km_per_day`` are added when ``time_step``
    is given and they are missing). Parameters of earlier versions have no
    ``sigma_units`` and hold radians: ``sigma`` (and the ``max_sigma`` of the
    predictor) are converted with the radius of ``ellipsoid`` and a
    :py:class:`SigmaUnitsWarning` says so. Nothing is written back.

    Parameters
    ----------
    params : dict
        As read by :py:func:`pangeo_fish.runstore.read_parameters`.
    ellipsoid : optional
        The ellipsoid of the HEALPix grid, for the radius.
    time_step : optional
        The time step of the emission (see :py:func:`time_step_to_seconds`).
    where : str
        What was read, for the messages.

    Raises
    ------
    ValueError
        If ``sigma_units`` is not ``"km"``.
    """
    params = copy.deepcopy(params)
    units = params.get("sigma_units")

    if units is None:
        sigma = [float(s) for s in np.atleast_1d(np.asarray(params["sigma"], float))]
        converted = [float(legacy_radians_to_km(s, ellipsoid)) for s in sigma]
        warnings.warn(
            f"{where} have no sigma_units: they were written by a version of "
            "pangeo-fish that took sigma in radians. Reading sigma "
            f"{[float(f'{s:.4g}') for s in sigma]} as radians and converting it to "
            f"km with the radius of the grid: {[float(f'{s:.4g}') for s in converted]} "
            "km per time step. The files are not changed: fit again or write the "
            "parameters with create_parameters to store km.",
            SigmaUnitsWarning,
            stacklevel=2,
        )
        params["sigma"] = converted
        kwargs = params.get("predictor_factory", {}).get("kwargs", {})
        raw = kwargs.get("max_sigma")
        if raw not in (None, "None"):
            converted_max = legacy_radians_to_km(float(raw), ellipsoid)
            kwargs["max_sigma"] = str(float(converted_max))
        params["sigma_units"] = SIGMA_UNITS
        params["sigma_converted_from"] = "rad"
    elif units == SIGMA_UNITS:
        params["sigma"] = [float(s) for s in np.atleast_1d(params["sigma"])]
        for s in params["sigma"]:
            length_to_km(s, "sigma", stacklevel=3)
    else:
        raise ValueError(
            f"{where} have sigma_units={units!r}: only 'km' is supported "
            "(files without sigma_units are read as radians)."
        )

    if time_step is not None and "sigma_km_per_day" not in params:
        params.update(unit_keys(params["sigma"], time_step))
    return params


def sigma_variable_in_km(states, ellipsoid=None):
    """The per-time ``sigma`` variable of ``states`` in km.

    States written by this version have ``units: "km"`` on the variable. A
    ``sigma`` without ``units`` comes from an earlier version (radians): it is
    converted with the radius of ``ellipsoid`` and a :py:class:`SigmaUnitsWarning`
    is emitted.
    """
    sigma = states["sigma"]
    units = sigma.attrs.get("units")
    if units == SIGMA_UNITS:
        return sigma
    if units is not None:
        raise ValueError(f"the sigma variable has units {units!r}, expected 'km'")
    warnings.warn(
        "the sigma variable of the states has no units: it was written in radians "
        "by an earlier version of pangeo-fish, converted to km.",
        SigmaUnitsWarning,
        stacklevel=2,
    )
    converted = sigma * float(legacy_radians_to_km(1.0, ellipsoid))
    return converted.assign_attrs(sigma.attrs | {"units": SIGMA_UNITS})
