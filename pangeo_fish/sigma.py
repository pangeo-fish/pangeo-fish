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
from pangeo_fish.hmm.lengths import (
    SMALL_SIGMA_KM,
    KmLength,
    _is_quantity,
    length_to_km,
    lengths_to_km,
)

_NUMBERS = (int, float, np.integer, np.floating)

#: The unit of ``sigma`` everywhere in pangeo-fish.
SIGMA_UNITS = "km"

__all__ = [
    "SIGMA_UNITS",
    "KmLength",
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


class SigmaUnitsWarning(UserWarning):
    """Stored sigma values were converted from radians, or their unit is inconsistent.

    A bare number given as a sigma that is too small for km is refused with a
    ``ValueError``, not a warning.
    """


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
    """The sigma of a time step scaled to one day.

    ``sigma_step * sqrt(1 day / step)``: the displacement of a random walk grows
    with the square root of time.  It is a diffusion scale, not a speed: it cannot
    be compared with ``maximum_speed``.  It is derived: ignored on input and
    recomputed on reading.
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

    Parameters written by this version carry ``sigma_units: "km"``: their values are
    trusted (a small value neither warns nor raises) and returned as
    :py:class:`KmLength`.  Parameters of earlier versions have no ``sigma_units``
    and hold radians: ``sigma`` (and the ``max_sigma`` of the predictor) are
    converted with :py:func:`pangeo_fish.hmm.legacy_radians.legacy_radians_to_km`
    and one :py:class:`SigmaUnitsWarning` says so.  Nothing is written back.

    ``sigma_km_per_day`` is derived: it is recomputed from ``sigma`` and the time
    step, and a stored value that disagrees warns.  A given ``time_step`` (the one of
    the emission) wins over the stored ``time_step_seconds``; a difference warns,
    since sigma is a distance per time step.

    Parameters
    ----------
    params : dict
        As read by :py:func:`pangeo_fish.runstore.read_parameters`.
    ellipsoid : optional
        The ellipsoid of the HEALPix grid, for the legacy conversion.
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
            f"km with pangeo_fish.hmm.legacy_radians (exact for a sphere, an "
            f"approximation on an ellipsoid): {[float(f'{s:.4g}') for s in converted]}"
            " km per time step. The files are not changed: fit again or write the "
            "parameters with create_parameters to store km.",
            SigmaUnitsWarning,
            stacklevel=2,
        )
        params["sigma"] = [KmLength(s) for s in converted]
        kwargs = params.get("predictor_factory", {}).get("kwargs", {})
        raw = kwargs.get("max_sigma")
        if raw not in (None, "None"):
            converted_max = legacy_radians_to_km(float(raw), ellipsoid)
            kwargs["max_sigma"] = str(float(converted_max))
        params["sigma_units"] = SIGMA_UNITS
        params["sigma_converted_from"] = "rad"
        params.pop("sigma_km_per_day", None)
        params.pop("time_step_seconds", None)
    elif units == SIGMA_UNITS:
        # stored km are trusted, whatever their size
        params["sigma"] = [KmLength(s) for s in np.atleast_1d(params["sigma"])]
    else:
        raise ValueError(
            f"{where} have sigma_units={units!r}: only 'km' is supported "
            "(files without sigma_units are read as radians)."
        )

    stored_step = params.get("time_step_seconds")
    if time_step is not None:
        step = time_step_to_seconds(time_step)
        if stored_step is not None and not np.isclose(stored_step, step, rtol=1e-6):
            warnings.warn(
                f"{where} give sigma per time step of {stored_step:g} s but the time "
                f"step of the emission is {step:g} s: sigma is a distance per time "
                "step, fit it again for this time step. The time step of the emission "
                "is used.",
                SigmaUnitsWarning,
                stacklevel=2,
            )
    else:
        step = stored_step
    if step is not None:
        derived = sigma_km_per_day(params["sigma"], step)
        stored_day = params.get("sigma_km_per_day")
        if stored_day is not None and stored_step is not None and time_step is None:
            if not np.allclose(stored_day, derived, rtol=1e-6):
                warnings.warn(
                    f"{where}: the stored sigma_km_per_day {list(stored_day)} "
                    "disagrees with sigma and time_step_seconds; it is derived and "
                    f"recomputed ({derived}).",
                    SigmaUnitsWarning,
                    stacklevel=2,
                )
        params["time_step_seconds"] = step
        params["sigma_km_per_day"] = derived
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
