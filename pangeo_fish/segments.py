"""Behaviour segments of a tag.

A *segment* is a stretch of time of one tag with one behaviour (``alive``,
``seabed``, ``surface_drift``, ``out_of_water``, ...). The segments are facts
about the tag, like the tagging events: they live in a table ``segments.csv`` in
the tag folder (read by :py:func:`pangeo_fish.io.open_tag` into the group
``segments``), and the run keeps a copy of the table it used
(:py:func:`write_segments`).

The table has one row per segment. Columns:

``start``, ``end`` (required)
    UTC timestamps. A segment covers ``[start, end)``. Times without a time zone
    are taken as UTC.
``kind`` (required)
    The behaviour, a non-empty string (case-sensitive: ``Alive`` and ``alive`` are
    two kinds). Segments of the same kind share one ``predictor_index`` value,
    hence one sigma.
``evidence`` (optional)
    The terms that carry information in the segment: canonical names joined by
    ``+`` (``temperature+bathy+tide``, see :py:data:`TERMS`), or ``none`` (no term
    is used). An empty cell means that every term is used.
``max_speed_km_per_day`` (optional)
    The upper bound of the movement of the behaviour, a speed in km per day (the
    ``maximum_speed`` of :py:func:`pangeo_fish.helpers.optimize_pdf`, which
    multiplies it by its ``adjustment_factor``).
``fixed_sigma_km`` (optional)
    Instead of a bound: the sigma of the behaviour, in km per time step, held
    fixed (not searched) by ``optimize_pdf``. Not together with
    ``max_speed_km_per_day`` in the same row.
``reason``, ``source`` (optional)
    Free text (why, and who or which detector proposed it).

The table is validated by :py:func:`read_segments`.
"""

import numpy as np
import pandas as pd
import xarray as xr

from pangeo_fish.pdf import _flag_name, _usable_mask

#: Canonical names of the emission terms and the variable of each in the emission
#: dataset (:py:func:`pangeo_fish.pdf.combine_emission_pdf`). ``seabed_depth`` is
#: reserved for a future term (the tag lies on the seabed: the depth of the seafloor
#: is the depth of the tag); no term is built for it yet.
TERMS = {
    "temperature": "pdf",
    "bathy": "pdf_bathy",
    "tide": "pdf_tide",
    "acoustic": "acoustic",
    "light": "pdf_light",
    "seabed_depth": "pdf_seabed_depth",
}

#: The ``evidence`` value of a segment that uses no term.
NONE = "none"

REQUIRED_COLUMNS = ("start", "end", "kind")
_FLOAT_COLUMNS = ("max_speed_km_per_day", "fixed_sigma_km")
_TEXT_COLUMNS = ("evidence", "reason", "source")
OPTIONAL_COLUMNS = ("evidence", *_FLOAT_COLUMNS, "reason", "source")
COLUMNS = (*REQUIRED_COLUMNS, *OPTIONAL_COLUMNS)

#: Dimension of the segment table as a dataset (tag group and run group).
DIM = "segment"


class SegmentsError(ValueError):
    """The segment table is not valid."""


def _utc_naive(values, what):
    """UTC timestamps without time zone; times without one are taken as UTC."""
    try:
        out = pd.to_datetime(pd.Series(values), utc=True)
    except (ValueError, TypeError) as err:
        raise SegmentsError(f"{what}: cannot read the times ({err})") from err
    if out.isna().any():
        raise SegmentsError(f"{what}: missing or unreadable time in rows {_rows(out.isna())}")
    return out.dt.tz_convert(None).astype("datetime64[ns]")


def _rows(flag):
    return np.flatnonzero(np.asarray(flag)).tolist()


def _parse_evidence(text):
    """Names of the evidence, ``()`` for an empty cell (all terms), ``("none",)``."""
    if pd.isna(text):
        return ()
    names = []
    for name in str(text).split("+"):
        name = name.strip().lower()
        if name and name not in names:
            names.append(name)
    return tuple(names)


def _used(text):
    """The terms a segment uses: ``None`` for all of them, else a set (maybe empty)."""
    names = _parse_evidence(text)
    if not names:
        return None
    return set() if names == (NONE,) else set(names)


def _as_frame(source):
    if isinstance(source, pd.DataFrame):
        return source.copy()
    if isinstance(source, xr.DataTree):
        source = source.to_dataset(inherit=False)
    if isinstance(source, xr.Dataset):
        df = source.to_dataframe().reset_index(drop=True)
        return df[[c for c in COLUMNS if c in df.columns]]
    return pd.read_csv(source, dtype=str, keep_default_na=False, na_values=[""])


def read_segments(source):
    """Read and validate a segment table.

    Parameters
    ----------
    source : str, path, file-like, pandas.DataFrame, xarray.Dataset or DataTree node
        The ``segments.csv`` of a tag, a table with its columns, or the dataset of
        :py:func:`segments_to_dataset` (e.g. ``tag["segments"]`` of an opened tag).

    Returns
    -------
    pandas.DataFrame
        ``start`` and ``end`` as naive UTC ``datetime64[ns]``, ``kind``, then the
        optional columns that the input has (text columns without missing values,
        ``evidence`` as names joined by ``+`` without blanks).

    Raises
    ------
    SegmentsError
        (a ``ValueError``) The table breaks one of the rules: unknown columns,
        missing required columns, an empty kind, ``start >= end``, rows not sorted
        by ``start``, overlapping segments (touching is allowed), unknown evidence
        names, ``none`` together with other names, a speed or a sigma that is not a
        positive number, both a speed and a sigma in a row, or different limits for
        segments of the same kind.
    """
    df = _as_frame(source)
    unknown = [c for c in df.columns if c not in COLUMNS]
    if unknown:
        raise SegmentsError(f"unknown columns {unknown}; known columns: {list(COLUMNS)}")
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise SegmentsError(f"missing required columns {missing}")
    df = df[[c for c in COLUMNS if c in df.columns]].reset_index(drop=True)

    df["start"] = _utc_naive(df["start"], "start")
    df["end"] = _utc_naive(df["end"], "end")
    bad = (df["kind"].isna()) | (df["kind"].astype(str).str.strip() == "")
    if bad.any():
        raise SegmentsError(f"empty kind in rows {_rows(bad)}")
    df["kind"] = df["kind"].astype(str).str.strip()

    for column in _FLOAT_COLUMNS:
        if column in df:
            try:
                df[column] = pd.to_numeric(df[column]).astype(float)
            except (ValueError, TypeError) as err:
                raise SegmentsError(f"{column} must be numbers ({err})") from err
            values = df[column]
            bad = values.notna() & ~(np.isfinite(values) & (values > 0))
            if bad.any():
                raise SegmentsError(f"{column} must be a finite number above 0, rows {_rows(bad)}")
    if set(_FLOAT_COLUMNS) <= set(df.columns):
        bad = df[_FLOAT_COLUMNS[0]].notna() & df[_FLOAT_COLUMNS[1]].notna()
        if bad.any():
            raise SegmentsError(
                f"give max_speed_km_per_day or fixed_sigma_km, not both, in rows {_rows(bad)}"
            )
    for column in _TEXT_COLUMNS:
        if column in df:
            df[column] = df[column].where(df[column].notna(), "").astype(str)
    if "evidence" in df:
        names = df["evidence"].map(_parse_evidence)
        unknown = sorted({n for ns in names for n in ns if n not in TERMS and n != NONE})
        if unknown:
            raise SegmentsError(
                f"unknown evidence names {unknown}; valid names: {list(TERMS)} "
                f"or {NONE!r} (no term used); empty means every term"
            )
        bad = names.map(lambda ns: NONE in ns and len(ns) > 1)
        if bad.any():
            raise SegmentsError(f"{NONE!r} cannot be combined with other names, rows {_rows(bad)}")
        df["evidence"] = names.map("+".join)

    bad = df["start"] >= df["end"]
    if bad.any():
        raise SegmentsError(f"start must be before end, rows {_rows(bad)}")
    start, end = df["start"].to_numpy(), df["end"].to_numpy()
    bad = start[1:] < start[:-1]
    if bad.any():
        raise SegmentsError(
            f"segments must be sorted by start; row(s) {(np.flatnonzero(bad) + 1).tolist()}"
            " start before the previous one"
        )
    bad = start[1:] < end[:-1]
    if bad.any():
        raise SegmentsError(
            f"segments overlap: row(s) {(np.flatnonzero(bad) + 1).tolist()} start"
            " before the previous segment ends (touching is allowed)"
        )
    _kind_limits(df)  # different limits for one kind
    return df


def segments_to_dataset(segments):
    """The segment table as a dataset on the dimension ``segment``."""
    df = read_segments(segments)
    return xr.Dataset({c: (DIM, df[c].to_numpy()) for c in df.columns})


def segments_from_dataset(ds):
    """The segment table of :py:func:`segments_to_dataset` (validated again)."""
    return read_segments(ds)


def _kind_limits(segments):
    """``{kind: {"max_speed_km_per_day": x} or {"fixed_sigma_km": x}}`` (kinds with a limit).

    One sigma serves all the segments of a kind: its limits must agree.
    """
    out = {}
    for kind, rows in segments.groupby("kind", sort=False):
        found = {}
        for column in _FLOAT_COLUMNS:
            if column in rows:
                values = rows[column].dropna().unique()
                if len(values) > 1:
                    raise SegmentsError(
                        f"kind {kind!r} has different {column} in different segments;"
                        " one sigma serves all the segments of a kind"
                    )
                if len(values):
                    found[column] = float(values[0])
        if len(found) > 1:
            raise SegmentsError(
                f"kind {kind!r} has both max_speed_km_per_day and fixed_sigma_km in"
                " different segments; give one of them"
            )
        if found:
            out[kind] = found
    return out


# --- the time steps are intervals ----------------------------------------------------


def _naive(values):
    index = pd.DatetimeIndex(np.asarray(values).ravel())
    if index.tz is not None:
        index = index.tz_convert(None)
    return index.to_numpy().astype("datetime64[ns]")


def step_intervals(time, time_bnds=None, step_label="start"):
    """The intervals ``[a, b)`` covered by the time steps.

    Parameters
    ----------
    time : array-like of datetime
    time_bnds : array-like of shape (n, 2), optional
        The bounds of each step (the ``time_bnds`` of CF datasets). Used when given.
    step_label : {"start", "center", "end"}, default: "start"
        Without ``time_bnds``, the intervals are inferred from a regular ``time``
        axis of step ``dt``: a label at the ``start`` of the step covers
        ``[t, t + dt)``, at its ``center`` ``[t - dt/2, t + dt/2)`` (daily means
        labelled 12:00), at its ``end`` ``[t - dt, t)``.

    Returns
    -------
    a, b : numpy.ndarray of datetime64[ns]
    """
    if step_label not in ("start", "center", "end"):
        raise SegmentsError("step_label must be 'start', 'center' or 'end'")
    t = _naive(time)
    if time_bnds is not None:
        bnds = np.asarray(time_bnds)
        if bnds.shape != (t.size, 2):
            raise SegmentsError(f"time_bnds must have shape ({t.size}, 2), got {bnds.shape}")
        a, b = _naive(bnds[:, 0]), _naive(bnds[:, 1])
        if (a >= b).any():
            raise SegmentsError("time_bnds: each step must start before it ends")
        return a, b
    if t.size < 2:
        raise SegmentsError("the time step cannot be inferred from a single time: give time_bnds")
    steps = np.diff(t)
    if (steps != steps[0]).any() or steps[0] <= np.timedelta64(0, "ns"):
        raise SegmentsError("the time axis is not regular and increasing: give time_bnds")
    dt = steps[0]
    if step_label == "start":
        return t, t + dt
    if step_label == "end":
        return t - dt, t
    return t - dt // 2, t + (dt - dt // 2)


def _bounds_of(ds, time_bnds):
    if time_bnds is None and ds is not None and "time_bnds" in ds.variables:
        return ds["time_bnds"].transpose("time", ...).values
    return time_bnds


def _rows_per_step(time, segments, time_bnds, step_label, outside, default_max_speed):
    """For each step, the segments that overlap it, as a list of dicts.

    A dict has the ``kind``, the ``used`` terms (``None``: all), the limits
    (``max_speed``, ``fixed``). A step wholly outside every segment is an error
    unless ``outside`` names a kind: the kind's row of the table is used when it
    has one, else every term and ``default_max_speed``.
    """
    a, b = step_intervals(time, time_bnds, step_label)
    start, end = segments["start"].to_numpy(), segments["end"].to_numpy()
    lo = np.searchsorted(end, a, side="right")  # first segment ending after a
    hi = np.searchsorted(start, b, side="left")  # segments starting before b
    limits = _kind_limits(segments)
    used = (
        [_used(e) for e in segments["evidence"]]
        if "evidence" in segments
        else [None] * len(segments)
    )

    def row(i):
        kind = segments["kind"].iat[i]
        lim = limits.get(kind, {})
        return {
            "kind": kind,
            "used": used[i],
            "max_speed": lim.get("max_speed_km_per_day"),
            "fixed": lim.get("fixed_sigma_km"),
        }

    out, empty = [], []
    for step, (first, last) in enumerate(zip(lo, hi)):
        if first < last:
            out.append([row(i) for i in range(first, last)])
            continue
        empty.append(step)
        if outside is None:
            out.append(None)
        elif outside in set(segments["kind"]):
            out.append([row(int(np.flatnonzero(segments["kind"] == outside)[0]))])
        else:
            out.append(
                [
                    {
                        "kind": outside,
                        "used": None,
                        "max_speed": default_max_speed,
                        "fixed": None,
                    }
                ]
            )
    if empty and outside is None:
        raise SegmentsError(
            f"{len(empty)} time step(s) are wholly outside every segment (the first is"
            f" {pd.Timestamp(a[empty[0]])}); extend the segments or pass outside=<kind>"
        )
    return out, (b - a)


def predictor_index_from_segments(
    time,
    segments,
    kinds=None,
    outside=None,
    *,
    time_bnds=None,
    step_label="start",
    default_max_speed_km_per_day=None,
):
    """The ``predictor_index`` of the time steps from the kind of their segments.

    A time step is an interval (see :py:func:`step_intervals`) and may overlap
    several segments: its kind is the one of the overlapping segments with the
    largest upper bound of movement (``max_speed_km_per_day``; a fixed sigma counts
    as its value per day; a kind without limit counts as unbounded), ties going to
    the first segment of the table. A step partly outside every segment is decided
    by the overlapping part; a step wholly outside is an error unless ``outside``
    names a kind.

    Parameters
    ----------
    time : array-like of datetime
    segments : pandas.DataFrame
        See :py:func:`read_segments`.
    kinds : sequence of str, optional
        The kinds in index order: the index of a kind is its position. Default: the
        kinds that occur, in order of first appearance, so that the indices are
        ``0 .. K-1`` without gaps, as :py:func:`pangeo_fish.helpers.optimize_pdf`
        requires.
    outside : str, optional
        Kind of the steps wholly outside every segment. If the table has the kind,
        its evidence and limits apply; otherwise every term and
        ``default_max_speed_km_per_day``. It is appended to the kinds if needed.
    time_bnds, step_label
        See :py:func:`step_intervals`.

    Returns
    -------
    predictor_index : xarray.DataArray
        ``int32`` on ``time``.
    kinds : list of str
        The kind of each index value.
    """
    segments = read_segments(segments)
    per_step, duration = _rows_per_step(
        time, segments, time_bnds, step_label, outside, default_max_speed_km_per_day
    )
    days = duration.astype("timedelta64[s]").astype(float) / 86400.0
    labels = []
    for rows, step_days in zip(per_step, days):
        best, best_value = None, -np.inf
        for r in rows:
            if r["fixed"] is not None:
                value = r["fixed"] / step_days
            elif r["max_speed"] is not None:
                value = r["max_speed"]
            else:
                value = np.inf
            if value > best_value:  # strict: ties go to the first segment
                best, best_value = r["kind"], value
        labels.append(best)
    present = list(dict.fromkeys(labels))
    if kinds is None:
        kinds = present
    else:
        kinds = list(kinds)
        if len(set(kinds)) != len(kinds):
            raise SegmentsError(f"kinds has duplicates: {kinds}")
        absent = [k for k in present if k not in kinds]
        if absent:
            raise SegmentsError(f"kinds {absent} are used by the segments but not in kinds {kinds}")
    index = np.array([kinds.index(k) for k in labels], dtype=np.int32)
    out = xr.DataArray(
        index, dims="time", coords={"time": np.asarray(time)}, name="predictor_index"
    )
    return out, kinds


def evidence_flags(time, segments, terms, outside=None, *, time_bnds=None, step_label="start"):
    """The evidence flags ``has_<term>`` of the time steps, from the segments.

    The flag of a term is 1 at a step only if *every* segment overlapping the step
    uses the term (it is in its ``evidence``, or the cell is empty: every term; a
    segment with ``none`` uses no term), 0 otherwise. The names are those of
    :py:mod:`pangeo_fish.pdf` (``has_pdf_temperature``, ``has_pdf_acoustic``,
    ``has_pdf_bathy``, ...). Use :py:func:`apply_segment_evidence` to combine them
    with the flags of the producers.

    Parameters
    ----------
    time : array-like of datetime
    segments : pandas.DataFrame
    terms : sequence of str
        Canonical names (keys of :py:data:`TERMS`) to make flags for.
    outside : str, optional
        Kind of the steps wholly outside every segment (else an error): its evidence
        from the table if it has the kind, else every term.
    time_bnds, step_label
        See :py:func:`step_intervals`.

    Returns
    -------
    xarray.Dataset
        One ``int8`` variable per term on ``time``.
    """
    segments = read_segments(segments)
    unknown = [t for t in terms if t not in TERMS]
    if unknown:
        raise SegmentsError(f"unknown terms {unknown}; valid names: {list(TERMS)}")
    per_step, _ = _rows_per_step(time, segments, time_bnds, step_label, outside, None)
    flags = {}
    for term in terms:
        value = [all(r["used"] is None or term in r["used"] for r in rows) for rows in per_step]
        flags[_flag_name(TERMS[term])] = ("time", np.array(value, dtype=np.int8))
    return xr.Dataset(flags, coords={"time": np.asarray(time)})


def apply_segment_evidence(
    ds,
    segments,
    terms=None,
    *,
    outside=None,
    step_label="start",
    time_bnds=None,
    mask_var="mask",
    infer_exclude=("acoustic",),
):
    """Make the evidence flags of the terms of ``ds`` the AND of data and segments.

    Call it *before* the terms are multiplied
    (:py:func:`~pangeo_fish.helpers.normalize_pdf`,
    :py:func:`~pangeo_fish.pdf.combine_emission_pdf`); :py:func:`stamp_segments` comes
    after.

    The effective flag of a term at a time step is 1 only if (a) the term has
    evidence there and (b) every segment overlapping the step uses the term
    (:py:func:`evidence_flags`). (a) is the flag of the producer (``has_<term>``
    already in ``ds``, e.g. ``has_pdf_temperature``); a term without one is inferred
    from the data as :py:func:`pangeo_fish.pdf.neutralize_missing_terms` does (the
    term is not NaN on some ocean cell), except the terms in ``infer_exclude``
    (acoustic), whose NaN is a contradiction and not a missing day: for them only (b)
    applies.

    The result is an explicit flag for every term (an explicit flag disables the
    inference of ``neutralize_missing_terms``, so the inference is done here). A flag
    the producer left undefined (NaN) stays undefined. Without an ``evidence``
    column, ``ds`` is returned as it is.

    Parameters
    ----------
    ds : xarray.Dataset
        The emission terms (``pdf``, ``pdf_bathy``, ``pdf_tide``, ``acoustic``,
        ``pdf_light``) with ``time``, and their flags if any. Its ``time_bnds``
        variable, if any, gives the step intervals.
    segments : pandas.DataFrame
    terms : sequence of str, optional
        Canonical names to handle; default: those present in ``ds``.
    outside, step_label, time_bnds
        See :py:func:`evidence_flags`, :py:func:`step_intervals`.

    Returns
    -------
    xarray.Dataset
        ``ds`` with ``has_<term>`` coordinates replaced.
    """
    segments = read_segments(segments)
    if "evidence" not in segments:
        return ds
    if terms is None:
        terms = [t for t, var in TERMS.items() if var in ds.data_vars]
    seg = evidence_flags(
        ds["time"],
        segments,
        terms,
        outside,
        time_bnds=_bounds_of(ds, time_bnds),
        step_label=step_label,
    )
    out = {}
    for term in terms:
        var = TERMS[term]
        flag_name = _flag_name(var)
        flag = seg[flag_name]
        if flag_name in ds.variables:
            flag = flag * ds[flag_name]
        elif term not in infer_exclude and var in ds.data_vars:
            data = ds[var]
            mask = _usable_mask(ds, data, mask_var)
            valid = data.notnull() if mask is None else data.where(mask).notnull()
            spatial = [d for d in data.dims if d != "time"]
            flag = flag * valid.any(dim=spatial).compute().astype(int)
        out[flag_name] = flag.reset_coords(drop=True)
    return ds.drop_vars([n for n in out if n in ds.variables]).assign_coords(out)


def movement_limits_from_segments(segments, kinds, default_max_speed_km_per_day=None):
    """The movement limits per kind, in the form ``optimize_pdf`` stores and reads.

    ``{"<index of the kind>": {"max_speed_km_per_day": x}}`` or
    ``{"<index>": {"fixed_sigma_km": x}}``: plain numbers, with their units in the
    names, so that the dictionary is stored as it is in the run (the attribute
    ``sigma_bounds`` of the combined step). ``optimize_pdf`` turns a maximum speed
    into the upper bound of that sigma in km per time step (``speed * time step *
    adjustment_factor``), and does not search a fixed sigma.

    Returns ``None`` if no kind has a limit (``optimize_pdf`` then derives the bounds
    from its ``maximum_speed``). A kind without a limit while another has one gets
    ``default_max_speed_km_per_day``, or is an error naming the kind.
    """
    segments = read_segments(segments)
    limits = _kind_limits(segments)
    if not limits and default_max_speed_km_per_day is None:
        return None
    out = {}
    for i, kind in enumerate(kinds):
        if kind in limits:
            out[str(i)] = dict(limits[kind])
        elif default_max_speed_km_per_day is not None:
            out[str(i)] = {"max_speed_km_per_day": float(default_max_speed_km_per_day)}
        else:
            raise SegmentsError(
                f"kind {kind!r} has no max_speed_km_per_day or fixed_sigma_km while"
                " other kinds have; give it in the table or pass"
                " default_max_speed_km_per_day"
            )
    return out


def stamp_segments(
    combined,
    segments,
    *,
    kinds=None,
    outside=None,
    step_label="start",
    time_bnds=None,
    default_max_speed_km_per_day=None,
):
    """Add the behaviour of each time step to the combined emission.

    Call it *after* the terms are combined (and after
    :py:func:`apply_segment_evidence`, which comes before): it adds the variable
    ``predictor_index`` and the attributes ``predictor_kinds`` (the kind of each
    index value) and ``sigma_bounds`` (:py:func:`movement_limits_from_segments`,
    left out when the table has no limits), which ``optimize_pdf`` and the run store
    read. The step intervals come from ``time_bnds`` (argument or variable of
    ``combined``) or ``step_label``.
    """
    segments = read_segments(segments)
    index, kinds = predictor_index_from_segments(
        combined["time"],
        segments,
        kinds,
        outside,
        time_bnds=_bounds_of(combined, time_bnds),
        step_label=step_label,
        default_max_speed_km_per_day=default_max_speed_km_per_day,
    )
    out = combined.assign(predictor_index=index)
    attrs = {"predictor_kinds": kinds}
    limits = movement_limits_from_segments(segments, kinds, default_max_speed_km_per_day)
    if limits is not None:
        attrs["sigma_bounds"] = limits
    return out.assign_attrs(attrs)


def km_per_day_to_km_per_step(value, time_step):
    """Convert a distance per day (km/day) to km per time step.

    ``time_step`` is a ``pandas.Timedelta`` (or anything it accepts, e.g. ``"1h"``).
    """
    return value * pd.Timedelta(time_step) / pd.Timedelta("1D")


def write_segments(target_root, segments, *, storage_options=None):
    """Store the table a run used as the child group ``segments`` of the run.

    The run keeps what it used, even if the ``segments.csv`` of the tag changes
    later. A plain table, written with :py:func:`pangeo_fish.runstore.write_source`
    (a child group is never overwritten: append-only runs). Call it once per run,
    next to the write of the combined step.
    """
    from pangeo_fish import runstore

    return runstore.write_source(
        segments_to_dataset(segments),
        target_root,
        "segments",
        storage_options=storage_options,
    )


def open_segments(target_root, *, storage_options=None):
    """The table :py:func:`write_segments` stored, or ``None`` if the run has none."""
    from pangeo_fish import runstore

    ds = runstore.open_source(target_root, "segments", storage_options=storage_options)
    return None if ds is None else segments_from_dataset(ds.load())
