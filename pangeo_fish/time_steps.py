"""The time steps of the HMM: one definition for every term of the likelihood.

A step is a half-open window ``[start, end)`` (UTC).  The windows come from the
``time_bnds`` of the model when it has them, else from the *label convention* of
its time axis (``time_label``: the label is the ``"start"``, the ``"center"`` or
the ``"end"`` of the window).  The tag temperature (:func:`pangeo_fish.helpers.compute_diff`),
the station values, the tag depth of the bathymetry term and the behaviour
segments all use these windows, so an observation is in the same step everywhere.
See :doc:`time-steps`.
"""

import re

import numpy as np
import pandas as pd
import xarray as xr

LABELS = ("start", "center", "end")

#: label convention of the Copernicus Marine products, by the end of the dataset id
#: (``..._P1D-m``).  ``-i`` products are instants: the step is the window centred on
#: the instant (a choice, not a coverage).  Daily means are labelled 00:00 and cover
#: the day that starts at the label (checked on the labels of the datasets on
#: 2026-12-04: no ``time_bnds``, no time ``cell_methods``).  Hourly means (``PT1H-m``):
#: labels on the hour; the legacy window centred on the label is kept (not confirmed
#: against the product manuals).
_PRODUCT_RULES = (
    (re.compile(r"[_-]P\d+D-m$"), "start", "daily mean labelled at 00:00"),
    (
        re.compile(r"[_-]PT\d+[HM]-m$"),
        "center",
        "sub-daily mean, window centred (legacy)",
    ),
    (re.compile(r"[_-]P(T)?\d+[DHM]-i$"), "center", "instantaneous, window centred"),
)


class TimeStepError(ValueError):
    """The time steps cannot be defined."""


def _utc_ns(values):
    index = pd.DatetimeIndex(np.asarray(values).ravel())
    if index.tz is not None:
        index = index.tz_convert("UTC").tz_localize(None)
    return index.to_numpy().astype("datetime64[ns]")


def product_time_label(name):
    """The label convention documented for a Copernicus Marine dataset id, or None."""
    for pattern, label, _ in _PRODUCT_RULES:
        if pattern.search(str(name)):
            return label
    return None


def step_bounds(time, time_bnds=None, time_label="start", *, allow_irregular=True):
    """The windows ``[a, b)`` of the steps, as two ``datetime64[ns]`` arrays (UTC).

    ``time_bnds`` (shape ``(n, 2)``) wins when given.  Else ``time_label`` says where
    the label sits in its step: ``"start"`` ``[t, t + dt)``, ``"center"``
    ``[t - dt/2, t + dt/2)``, ``"end"`` ``[t - dt, t)``.  On an irregular axis
    (``allow_irregular``) ``"center"`` puts the edges halfway between the labels
    (as ``cf_xarray`` bounds), ``"start"`` and ``"end"`` end at the next label / start
    at the previous one; the outer steps repeat the neighbouring step.
    """
    if time_label not in LABELS:
        raise TimeStepError(f"time_label must be one of {LABELS}, got {time_label!r}")
    t = _utc_ns(time)
    if time_bnds is not None:
        bnds = np.asarray(time_bnds)
        if bnds.shape != (t.size, 2):
            raise TimeStepError(
                f"time_bnds must have shape ({t.size}, 2), got {bnds.shape}"
            )
        a, b = _utc_ns(bnds[:, 0]), _utc_ns(bnds[:, 1])
        if (a >= b).any():
            raise TimeStepError("time_bnds: each step must start before it ends")
        if (a[1:] < b[:-1]).any():
            raise TimeStepError("time_bnds: the steps overlap")
        return a, b
    if t.size < 2:
        raise TimeStepError(
            "the time step cannot be inferred from a single time: give time_bnds"
        )
    steps = np.diff(t)
    regular = bool((steps == steps[0]).all())
    if (steps <= np.timedelta64(0, "ns")).any() or (
        not regular and not allow_irregular
    ):
        raise TimeStepError(
            "the time axis is not regular and increasing: give time_bnds"
            if not allow_irregular
            else "the time axis must be increasing: give time_bnds"
        )
    if regular:
        dt = steps[0]
        if time_label == "start":
            return t, t + dt
        if time_label == "end":
            return t - dt, t
        return t - dt // 2, t + (dt - dt // 2)
    if time_label == "start":
        return t, np.append(t[1:], t[-1] + steps[-1])
    if time_label == "end":
        return np.insert(t[:-1], 0, t[0] - steps[0]), t
    mid = t[:-1] + steps // 2
    lo = np.insert(mid, 0, t[0] - steps[0] // 2)
    hi = np.append(mid, t[-1] + (steps[-1] - steps[-1] // 2))
    return lo, hi


def _find_bounds(ds):
    name = ds["time"].attrs.get("bounds") or ds["time"].encoding.get("bounds")
    for candidate in (name, "time_bnds", "time_bounds"):
        if candidate and candidate in ds.variables:
            return ds[candidate].transpose("time", ...).values
    return None


def _auto_label(attrs, product):
    recorded = attrs.get("time_label")
    if recorded in LABELS:
        return recorded, "run attrs"
    product = product or attrs.get("copernicus_model_name")
    if product is not None:
        label = product_time_label(product)
        if label is not None:
            return label, f"product {product}"
    raise TimeStepError(
        "the label convention of the time axis cannot be determined (no time_bnds,"
        " no recorded time_label, no known product): pass time_label='start',"
        " 'center' or 'end' -- see the docs page 'Time steps'"
    )


def _iso(step):
    return pd.Timedelta(step).isoformat()


def hmm_time_steps(
    model, time_bnds=None, *, time_label="auto", product=None, hmm_time_step=None
):
    """Define the HMM steps from a model (or a time axis).

    Parameters
    ----------
    model : xarray.Dataset or array-like of datetime
        The model (``time``, optionally ``time_bnds``) or just the time axis.
    time_bnds : array-like (n, 2), optional
        Bounds of the steps; default: those of ``model`` when it has them.
    time_label : {"auto", "start", "center", "end", "legacy"}
        Without bounds, where the label sits in its step. ``"auto"``: ``time_bnds``,
        else a ``time_label`` recorded in the attributes, else the documented
        convention of the product (``product`` or ``attrs["copernicus_model_name"]``),
        else :class:`TimeStepError` (nothing is guessed).  ``"legacy"``: the
        windows of earlier versions, edges halfway between the labels, right-closed
        ``(edge_i, edge_i+1]``.
    product : str, optional
        Dataset id, for ``"auto"``.
    hmm_time_step : str or pandas.Timedelta, optional
        Width of the HMM steps, independent of the model (default None: the steps
        are the model windows).  The HMM steps are the regular windows
        ``[t, t + hmm_time_step)`` that cut each model window from its start (00:00
        for a daily model); each takes the value of the model window that contains
        it.  It must divide every model window (``ValueError`` otherwise) and not
        exceed it (finer steps only, for now).  The result then has the extra
        coordinates ``model_time_bnds`` (the model window of each step) and
        ``model_index`` (its position in the model time axis), and the attributes
        ``model_time_step`` and ``time_label`` (the convention of the model).

    Returns
    -------
    xarray.Dataset
        Coordinate ``time`` (the labels) and ``time_bnds`` ``(time, bounds)``,
        ``[start, end)`` in UTC.  The attributes ``hmm_time_step`` (ISO 8601 duration
        or ``"irregular"``), ``time_label`` and ``time_label_source`` record the
        convention; copy them to the run.
    """
    if isinstance(model, (xr.Dataset, xr.DataArray)):
        if isinstance(model, xr.DataArray):
            ds = model.to_dataset(name=model.name or "data")
            ds.attrs = dict(model.attrs)
        else:
            ds = model
        time = ds["time"].values
        attrs = dict(ds.attrs)
        if time_bnds is None:
            time_bnds = _find_bounds(ds)
    else:
        time, attrs = np.asarray(model), {}
    legacy = time_label == "legacy"
    closed = "right" if legacy else "left"
    if time_bnds is not None and not legacy:
        used, source = "bounds", "time_bnds"
        a, b = step_bounds(time, time_bnds)
    else:
        if legacy:
            label, source = "center", "legacy (right-closed windows)"
        elif time_label == "auto":
            label, source = _auto_label(attrs, product)
        else:
            label, source = time_label, "explicit"
        used = label
        a, b = step_bounds(time, None, label)
    t = _utc_ns(time)
    steps = np.unique(b - a)
    step = _iso(steps[0]) if steps.size == 1 else "irregular"
    out = xr.Dataset(
        {"time_bnds": (("time", "bounds"), np.stack([a, b], axis=1))},
        coords={"time": t},
        attrs={
            "hmm_time_step": step,
            "time_label": used,
            "time_label_source": source,
            "time_window": "(start, end]" if legacy else "[start, end)",
        },
    )
    out["time_bnds"].attrs["closed"] = closed
    if hmm_time_step is not None:
        out = _refine(out, hmm_time_step)
    return out


def _refine(model_steps, hmm_time_step):
    """HMM steps of width ``hmm_time_step`` inside the windows of ``model_steps``."""
    if model_steps["time_bnds"].attrs.get("closed") == "right":
        raise TimeStepError("hmm_time_step cannot be used with time_label='legacy'")
    delta = pd.Timedelta(hmm_time_step)
    if delta <= pd.Timedelta(0):
        raise TimeStepError("hmm_time_step must be positive")
    delta = np.timedelta64(delta.value, "ns")
    a, b = model_steps["time_bnds"].values.T
    width = b - a
    if (width < delta).any():
        raise TimeStepError(
            "hmm_time_step is larger than the model step: only finer HMM steps are"
            " supported"
        )
    if (width % delta != np.timedelta64(0, "ns")).any():
        raise TimeStepError(
            f"hmm_time_step ({pd.Timedelta(delta)}) must divide the model window"
            f" ({pd.Timedelta(width[0])})"
        )
    count = width // delta
    index = np.repeat(np.arange(a.size), count)
    offset = np.concatenate([np.arange(n) for n in count]) * delta
    start = a[index] + offset
    attrs = dict(model_steps.attrs)
    out = xr.Dataset(
        {"time_bnds": (("time", "bounds"), np.stack([start, start + delta], axis=1))},
        coords={
            "time": start,
            "model_time_bnds": (
                ("time", "bounds"),
                model_steps["time_bnds"].values[index],
            ),
            "model_index": ("time", index),
        },
        attrs=attrs
        | {
            "hmm_time_step": pd.Timedelta(delta).isoformat(),
            "model_time_step": attrs["hmm_time_step"],
            "model_time_label": attrs["time_label"],
            "time_label": "start",
        },
    )
    out["time_bnds"].attrs["closed"] = "left"
    return out


def model_on_steps(data, steps):
    """``data`` (with a model ``time`` axis) repeated on the HMM steps.

    Each HMM step takes the value of the model window that contains it. A no-op
    when ``steps`` are the model windows.
    """
    if "model_index" not in steps.coords:
        return data
    data = data.drop_vars(["time_bnds", "time_bounds"], errors="ignore")
    return data.isel(time=steps["model_index"].values).assign_coords(
        time=steps["time"].values
    )


def step_bins(steps):
    """The windows of ``steps`` as the ``time_bins`` of :func:`pangeo_fish.tags.reshape_by_bins`."""
    bnds = steps["time_bnds"]
    closed = bnds.attrs.get("closed", "left")
    a, b = bnds.values[:, 0], bnds.values[:, 1]
    bins = pd.IntervalIndex.from_arrays(a, b, closed=closed)
    return xr.DataArray(
        xr.Variable(["time"], bins),
        coords={"time": steps["time"].values},
        name="time_bins",
    )


def reshape_by_steps(ds, steps, *, dim="time", other_dim="obs"):
    """The observations of ``ds`` grouped in the steps (``time`` x ``obs``)."""
    from pangeo_fish.tags import reshape_by_bins

    return reshape_by_bins(ds, dim=dim, bins=step_bins(steps), other_dim=other_dim)
