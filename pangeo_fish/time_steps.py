"""The time steps of the HMM: one definition for every term of the likelihood.

A step is a half-open window ``[start, end)`` (UTC).  The windows come from the
``time_bnds`` of the model when it has them, else from the *label convention* of
its time axis (``time_label``: the label is the ``"start"``, the ``"center"`` or
the ``"end"`` of the window).  The tag temperature (:func:`pangeo_fish.helpers.compute_diff`),
the station values, the tag depth of the bathymetry term, the acoustic detections and
the behaviour segments all use these windows, so an observation is in the same step everywhere.
See :doc:`/time-steps`.
"""

import numpy as np
import pandas as pd
import xarray as xr

LABELS = ("start", "center", "end")

#: Label convention of the Copernicus Marine datasets whose served time labels were
#: checked against the actual coordinates (``copernicusmarine.open_dataset``,
#: 2026-12-04–05), by exact dataset id: ``{id: (time_label, what was checked, step, phase)}``; an entry applies only to
#: an axis with that step and labels at that phase after 00:00 (as checked).
#: The suffix of an id (``P1D-m``) gives the averaging period and type, not where
#: the label sits in it: the product manuals describe midnight-to-midnight daily
#: means, which a service can label at 00:00 or at 12:00. Another dataset, or another
#: access path, needs ``time_label`` (or ``time_bnds``): nothing is inferred from the id.
VERIFIED_PRODUCTS = {
    "cmems_mod_ibi_phy-temp_my_0.027deg_P1D-m": (
        "start",
        "daily mean served at 00:00 (PUM: midnight-to-midnight mean)",
        "1D",
        "0h",
    ),
    "cmems_mod_glo_phy_my_0.083deg_P1D-m": (
        "start",
        "daily mean served at 00:00 (PUM: midnight-to-midnight mean)",
        "1D",
        "0h",
    ),
    "cmems_mod_nws_phy-t_my_7km-3D_P1D-m": (
        "start",
        "daily mean served at 00:00 (PUM: midnight-to-midnight mean)",
        "1D",
        "0h",
    ),
    "cmems_mod_nws_phy-tem_anfc_1.5km-3D_PT1H-i": (
        "center",
        "hourly instants served on the hour (window centred on the instant)",
        "1h",
        "0h",
    ),
    "cmems_mod_glo_phy-thetao_anfc_0.083deg_PT6H-i": (
        "center",
        "6-hourly instants served on the hour (window centred on the instant)",
        "6h",
        "0h",
    ),
}


class TimeStepError(ValueError):
    """The time steps cannot be defined."""


def _utc_ns(values):
    index = pd.DatetimeIndex(np.asarray(values).ravel())
    if index.tz is not None:
        index = index.tz_convert("UTC").tz_localize(None)
    return index.to_numpy().astype("datetime64[ns]")


def product_time_label(name, time=None):
    """The label convention checked for a Copernicus Marine dataset id, or None.

    Each entry of :data:`VERIFIED_PRODUCTS` records the step and the phase of the
    labels that were checked (``(step, phase)``: labels at ``phase`` after each
    multiple of ``step`` counted from 00:00). With ``time`` given, the entry is used
    only if the actual labels have that step and phase; a product served with
    another phase (daily means at 12:00, say) gets None.
    """
    entry = VERIFIED_PRODUCTS.get(str(name))
    if entry is None:
        return None
    if time is not None:
        t = _utc_ns(time)
        step, phase = pd.Timedelta(entry[2]), pd.Timedelta(entry[3])
        steps = np.diff(t)
        if t.size < 2 or not (steps == np.timedelta64(step.value, "ns")).all():
            return None
        day = t - t.astype("datetime64[D]").astype("datetime64[ns]")
        if not (day % np.timedelta64(step.value, "ns") == phase.to_timedelta64()).all():
            return None
    return entry[0]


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


def _auto_label(attrs, product, time):
    recorded = attrs.get("time_label")
    if recorded in LABELS:
        return recorded, "run attrs"
    product = product or attrs.get("copernicus_model_name")
    if product is not None:
        label = product_time_label(product, time)
        if label is not None:
            return label, f"product {product} (labels as verified)"
    raise TimeStepError(
        "the label convention of the time axis cannot be determined (no time_bnds,"
        " no recorded time_label, no dataset id whose verified label phase matches the axis): pass"
        " time_label='start', 'center' or 'end' (or time_bnds) -- see the docs page"
        " 'Time steps'"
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
        else a ``time_label`` recorded in the attributes, else the verified
        convention of the dataset id (``product`` or ``attrs["copernicus_model_name"]``),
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
            label, source = _auto_label(attrs, product, time)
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
            "model_time": ("time", model_steps["time"].values[index]),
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

    Each HMM step takes the value of the model window that contains it, selected by
    the model time label (``ValueError`` if ``data`` lacks one). A no-op when
    ``steps`` are the model windows.
    """
    if "model_time" not in steps.coords:
        return data
    data = data.drop_vars(["time_bnds", "time_bounds"], errors="ignore")
    labels = steps["model_time"].values
    have = np.asarray(data["time"].values)
    if not np.isin(labels, have).all():
        raise ValueError(
            "the time labels of the data do not match the model windows of the HMM"
            " steps"
        )
    return data.sel(time=labels).assign_coords(time=steps["time"].values)


def resolve_steps(data, *, steps=None, time_bnds=None, time_label="auto", **kwargs):
    """The HMM steps of ``data``: ``steps`` as given, else made by ``hmm_time_steps``.

    A given ``steps`` Dataset must be aligned with ``data``: its time labels are
    those of ``data`` (the model windows) or, with ``hmm_time_step``, repeat the
    model windows of ``data`` (``ValueError`` otherwise). ``time_bnds`` (n, 2) are
    explicit windows for ``data``.
    """
    if steps is None:
        return hmm_time_steps(data, time_bnds, time_label=time_label, **kwargs)
    if time_bnds is not None or kwargs.get("hmm_time_step") is not None:
        raise ValueError("give steps, or time_bnds / hmm_time_step, not both")
    have = np.asarray(data["time"].values)
    ref = steps["model_time"].values if "model_time" in steps.coords else None
    ref = np.asarray(steps["time"].values if ref is None else np.unique(ref))
    if ref.size != have.size or not np.array_equal(ref, have):
        raise ValueError(
            "steps is not aligned with the time labels of the data (it must be made"
            " from the same model time axis)"
        )
    return steps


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


BOUNDS_COORDS = ("time_bnds", "model_time_bnds", "model_time", "model_index")
_STEP_ATTRS = (
    "hmm_time_step",
    "model_time_step",
    "model_time_label",
    "time_label",
    "time_label_source",
    "time_window",
)


def carry_time_bounds(src, dst):
    """Copy the windows of the HMM steps (and their record) from ``src`` to ``dst``.

    The windows are coordinates ``time_bnds`` (and, with ``hmm_time_step``,
    ``model_time_bnds``, ``model_time`` and ``model_index``) on ``time``
    and ``bounds``; a function that builds a new dataset from single arrays loses
    them, so every step of the pipeline calls this. ``dst`` must have the same time
    labels as ``src`` (``TimeStepError`` otherwise). Nothing is done when ``src`` has
    no windows.
    """
    out = dst
    for name in BOUNDS_COORDS:
        if name not in src.variables:
            continue
        values = src[name]
        if "time" not in dst.dims or not np.array_equal(
            np.asarray(src["time"].values), np.asarray(dst["time"].values)
        ):
            raise TimeStepError(
                f"cannot carry {name}: the time labels differ between the datasets"
            )
        out = out.assign_coords(
            {name: (values.dims, np.asarray(values.values), dict(values.attrs))}
        )
    carried = {k: src.attrs[k] for k in _STEP_ATTRS if k in src.attrs}
    if carried:
        out = out.assign_attrs(carried | dict(out.attrs))
    return out


def time_bounds_of(ds):
    """The ``(n, 2)`` windows of ``ds`` (coordinate or variable ``time_bnds``), or None."""
    if "time_bnds" in ds.variables:
        return ds["time_bnds"].transpose("time", ...).values
    return None


def steps_from_dataset(ds):
    """The HMM steps recorded in a run dataset (``compute_diff``, emission, ...).

    The inverse of :func:`carry_time_bounds`: a Dataset like the output of
    :func:`hmm_time_steps`, to pass as ``steps`` to the consumers of the windows.
    """
    if "time_bnds" not in ds.variables:
        raise TimeStepError("the dataset has no time_bnds (the windows of its steps)")
    out = xr.Dataset(coords={"time": ds["time"].values})
    for name in BOUNDS_COORDS:
        if name in ds.variables:
            v = ds[name]
            out = out.assign_coords({name: (v.dims, np.asarray(v.values), v.attrs)})
    out["time_bnds"].attrs.setdefault("closed", "left")
    return out.assign_attrs({k: ds.attrs[k] for k in _STEP_ATTRS if k in ds.attrs})


def clip_steps(steps, start, stop):
    """The steps whose window meets the period ``[start, stop]`` (both included).

    A window ``[a, b)`` meets it when ``a <= stop`` and ``b > start``: the step that
    contains ``start`` and the one that contains ``stop`` are kept, the empty steps
    around the period are cut.
    """
    a, b = steps["time_bnds"].values.T
    start, stop = _utc_ns([start])[0], _utc_ns([stop])[0]
    keep = (a <= stop) & (b > start)
    if not keep.any():
        raise TimeStepError("no time step meets the period")
    return steps.isel(time=np.flatnonzero(keep))


def select_model_windows(model, start, stop, *, time_label="auto"):
    """``model`` restricted to the windows that meet ``[start, stop]``.

    Unlike a ``sel`` on the labels, it keeps the window that contains ``start``
    (a daily mean labelled 00:00 for a tag released at 11:07) and the one that
    contains ``stop``. ``start`` and ``stop`` are datetimes; a ``stop`` given as a
    date stands for the end of that day.
    """
    stop = np.datetime64(stop)
    if np.datetime_data(stop.dtype)[0] == "D":
        stop = stop + np.timedelta64(1, "D") - np.timedelta64(1, "ns")
    steps = hmm_time_steps(model, time_label=time_label)
    kept = clip_steps(steps, np.datetime64(start), stop)
    return model.sel(
        time=model["time"].values[np.isin(steps["time"].values, kept["time"].values)]
    )
