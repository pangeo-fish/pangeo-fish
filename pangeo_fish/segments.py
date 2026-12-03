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
``fixed_sigma_km_per_day`` (optional)
    Instead of a bound: the sigma of the behaviour, held fixed (not searched) by
    ``optimize_pdf``. A diffusion scale with the convention of the
    ``sigma_km_per_day`` of the run parameters (:py:mod:`pangeo_fish.sigma`): the
    sigma of a time step is ``fixed_sigma_km_per_day * sqrt(step / 1 day)``, so the
    table does not depend on the time step of the HMM. Not together with
    ``max_speed_km_per_day`` in the same row.
``reason``, ``source`` (optional)
    Free text (why, and who or which detector proposed it).

The table is validated by :py:func:`read_segments`.
"""

import json

import numpy as np
import pandas as pd
import xarray as xr

from pangeo_fish.pdf import _flag_name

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

_VAR_TO_TERM = {var: term for term, var in TERMS.items()}

#: The ``evidence`` value of a segment that uses no term.
NONE = "none"

REQUIRED_COLUMNS = ("start", "end", "kind")
_TEXT_ATTR = "text_columns"
_FLOAT_COLUMNS = ("max_speed_km_per_day", "fixed_sigma_km_per_day")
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
        values = pd.Series(values)
        # mixed precisions ("2022-06-01" and "2022-06-03T12:00") in one column
        fmt = None if pd.api.types.is_datetime64_any_dtype(values) else "ISO8601"
        out = pd.to_datetime(values, utc=True, format=fmt)
    except (ValueError, TypeError) as err:
        raise SegmentsError(f"{what}: cannot read the times ({err})") from err
    if out.isna().any():
        raise SegmentsError(
            f"{what}: missing or unreadable time in rows {_rows(out.isna())}"
        )
    return out.dt.tz_convert(None).astype("datetime64[ns]")


def _rows(flag):
    return np.flatnonzero(np.asarray(flag)).tolist()


def _parse_evidence(text):
    """Names of the evidence, ``()`` for an empty cell (all terms), ``("none",)``.

    Only an empty cell is empty: ``"+"`` or a blank text is an error.
    """
    if pd.isna(text) or str(text) == "":
        return ()
    names = []
    for name in str(text).split("+"):
        name = name.strip().lower()
        if name and name not in names:
            names.append(name)
    if not names:
        raise SegmentsError(
            f"evidence {str(text)!r} names no term: leave the cell empty (every term)"
            f" or write {NONE!r}"
        )
    return tuple(names)


def _is_term_name(name):
    """A canonical name, or a raw term variable (``pdf_wave``): see :py:data:`TERMS`."""
    return name in TERMS or name.startswith("pdf_")


def _used(text):
    """The terms a segment uses: ``None`` for all of them, else a set (maybe empty)."""
    names = _parse_evidence(text)
    if not names:
        return None
    return set() if names == (NONE,) else {_VAR_TO_TERM.get(n, n) for n in names}


def _as_frame(source):
    if isinstance(source, pd.DataFrame):
        return source.copy()
    if isinstance(source, xr.DataTree):
        source = source.to_dataset(inherit=False)
    if isinstance(source, xr.Dataset):
        df = source.to_dataframe().reset_index(drop=True)
        for column, values in json.loads(source.attrs.get(_TEXT_ATTR, "{}")).items():
            df[column] = values
        return df[[c for c in COLUMNS if c in df.columns]]
    try:
        return pd.read_csv(source, dtype=str, keep_default_na=False, na_values=[""])
    except pd.errors.EmptyDataError:  # a 0-byte file: no segments, like a header only
        return pd.DataFrame(columns=list(REQUIRED_COLUMNS))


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
        raise SegmentsError(
            f"unknown columns {unknown}; known columns: {list(COLUMNS)}"
        )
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
                raise SegmentsError(
                    f"{column} must be a finite number above 0, rows {_rows(bad)}"
                )
    if set(_FLOAT_COLUMNS) <= set(df.columns):
        bad = df[_FLOAT_COLUMNS[0]].notna() & df[_FLOAT_COLUMNS[1]].notna()
        if bad.any():
            raise SegmentsError(
                f"give max_speed_km_per_day or fixed_sigma_km_per_day, not both, in rows {_rows(bad)}"
            )
    for column in _TEXT_COLUMNS:
        if column in df:
            df[column] = df[column].where(df[column].notna(), "").astype(str)
    if "evidence" in df:
        names = df["evidence"].map(_parse_evidence)
        unknown = sorted(
            {n for ns in names for n in ns if not _is_term_name(n) and n != NONE}
        )
        if unknown:
            raise SegmentsError(
                f"unknown evidence names {unknown}; valid names: {list(TERMS)} "
                f"{NONE!r} (no term used), or the name of a term variable of the dataset"
                " (pdf_<name>); an empty cell means every term"
            )
        reserved = names.map(lambda ns: "seabed_depth" in ns)
        if reserved.any():
            raise SegmentsError(
                "the evidence name 'seabed_depth' is reserved, not implemented yet"
                f" (rows {_rows(reserved)}): no term is built for it"
            )
        bad = names.map(lambda ns: NONE in ns and len(ns) > 1)
        if bad.any():
            raise SegmentsError(
                f"{NONE!r} cannot be combined with other names, rows {_rows(bad)}"
            )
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
    """The segment table as a dataset on the dimension ``segment``.

    The text columns are kept as JSON in the attribute ``text_columns``, not as
    string variables: xarray before 2026 decodes stored strings by setting the
    ``shape`` of a NumPy array, which NumPy 2.5 deprecates.
    """
    df = read_segments(segments)
    text = [c for c in df.columns if c == "kind" or c in _TEXT_COLUMNS]
    ds = xr.Dataset({c: (DIM, df[c].to_numpy()) for c in df.columns if c not in text})
    ds.attrs[_TEXT_ATTR] = json.dumps({c: df[c].tolist() for c in text})
    return ds


def segments_from_dataset(ds):
    """The segment table of :py:func:`segments_to_dataset` (validated again)."""
    return read_segments(ds)


def _kind_limits(segments):
    """``{kind: {"max_speed_km_per_day": x} or {"fixed_sigma_km_per_day": x}}`` (kinds with a limit).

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
                f"kind {kind!r} has both max_speed_km_per_day and fixed_sigma_km_per_day in"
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
            raise SegmentsError(
                f"time_bnds must have shape ({t.size}, 2), got {bnds.shape}"
            )
        a, b = _naive(bnds[:, 0]), _naive(bnds[:, 1])
        if (a >= b).any():
            raise SegmentsError("time_bnds: each step must start before it ends")
        return a, b
    if t.size < 2:
        raise SegmentsError(
            "the time step cannot be inferred from a single time: give time_bnds"
        )
    steps = np.diff(t)
    if (steps != steps[0]).any() or steps[0] <= np.timedelta64(0, "ns"):
        raise SegmentsError(
            "the time axis is not regular and increasing: give time_bnds"
        )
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
            "fixed": lim.get("fixed_sigma_km_per_day"),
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
    adjustment_factor=1.0,
):
    """The ``predictor_index`` of the time steps from the kind of their segments.

    A time step is an interval (see :py:func:`step_intervals`) and may overlap
    several segments: its kind is the one of the overlapping segments with the
    largest ceiling of sigma *per time step*, ties going to the first segment of the
    table. The ceiling of a kind with ``max_speed_km_per_day`` is ``max speed * step
    * adjustment_factor`` (as :py:func:`pangeo_fish.helpers.optimize_pdf` computes
    its upper bound); the sigma of a kind with ``fixed_sigma_km_per_day`` is
    ``fixed * sqrt(step / 1 day)``; a kind without limit uses
    ``default_max_speed_km_per_day`` if given and is otherwise unbounded. Pass the
    ``adjustment_factor`` of ``optimize_pdf``. A step partly outside every segment is decided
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
    adjustment_factor : float, default: 1.0
        The ``adjustment_factor`` of ``optimize_pdf``: it multiplies the maximum
        speeds (it matters only for the ranking of kinds in a step that overlaps
        several segments, between a speed bound and a fixed sigma).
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
                value = r["fixed"] * np.sqrt(step_days)
            elif r["max_speed"] is not None:
                value = r["max_speed"] * step_days * adjustment_factor
            elif default_max_speed_km_per_day is not None:
                value = default_max_speed_km_per_day * step_days * adjustment_factor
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
            raise SegmentsError(
                f"kinds {absent} are used by the segments but not in kinds {kinds}"
            )
    index = np.array([kinds.index(k) for k in labels], dtype=np.int32)
    out = xr.DataArray(
        index, dims="time", coords={"time": np.asarray(time)}, name="predictor_index"
    )
    return out, kinds


def _use_name(term):
    """Name of the variable that says whether the segments use ``term``."""
    return "use_" + _flag_name(TERMS.get(term, term))[len("has_") :]


def use_flags(
    time, segments, terms, outside=None, *, time_bnds=None, step_label="start"
):
    """Whether the segments use each term, as ``use_<suffix>`` variables on ``time``.

    ``use_<suffix>`` pairs with the producer's ``has_<suffix>``
    (``has_pdf_temperature`` / ``use_pdf_temperature``, ``has_pdf_tide`` /
    ``use_pdf_tide``, ``has_pdf_acoustic`` / ``use_pdf_acoustic``, ...). It is 1 at a
    step only if *every* segment overlapping the step uses the term (it is in its
    ``evidence``, or the cell is empty: every term; a segment with ``none`` uses no
    term), 0 otherwise. The producers' ``has_*`` flags keep saying whether the
    *data* exist; ``combine_emission_pdf`` uses a term where ``has * use`` is 1.

    Parameters
    ----------
    time : array-like of datetime
    segments : pandas.DataFrame
    terms : sequence of str
        Canonical names (keys of :py:data:`TERMS`) or raw term variable names
        (``pdf_wave``) to make variables for.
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
    terms = [_VAR_TO_TERM.get(t, t) for t in terms]
    unknown = [t for t in terms if not _is_term_name(t)]
    if unknown:
        raise SegmentsError(
            f"unknown terms {unknown}; valid names: {list(TERMS)} or a variable pdf_<name>"
        )
    per_step, _ = _rows_per_step(time, segments, time_bnds, step_label, outside, None)
    use = {}
    for term in terms:
        value = [
            all(r["used"] is None or term in r["used"] for r in rows)
            for rows in per_step
        ]
        use[_use_name(term)] = ("time", np.array(value, dtype=np.int8))
    return xr.Dataset(use, coords={"time": np.asarray(time)})


def apply_segment_evidence(
    ds,
    segments,
    terms=None,
    *,
    outside=None,
    step_label="start",
    time_bnds=None,
):
    """Say which terms of ``ds`` the segments use, as ``use_<suffix>`` coordinates.

    Call it *before* the terms are multiplied
    (:py:func:`~pangeo_fish.helpers.normalize_pdf`,
    :py:func:`~pangeo_fish.pdf.combine_emission_pdf`); :py:func:`stamp_segments` comes
    after.

    A term is used at a step only if (a) it has evidence there, the data flag of
    the producer (``has_<suffix>``, or the NaN inference of
    :py:func:`pangeo_fish.pdf.neutralize_missing_terms`), and (b) the segments use it
    (``use_<suffix>``, :py:func:`use_flags`): the effective evidence is
    ``has * use``. The two stay separate: the producers' flags are not changed (they
    keep describing the data, so a misaligned time axis is still seen) and the
    segment decision is not stored in a flag. ``use_<suffix>`` is not a term;
    ``max_missing_fraction`` counts only the steps where it is 1.

    Parameters
    ----------
    ds : xarray.Dataset
        The emission terms (``pdf``, ``pdf_bathy``, ``pdf_tide``, ``acoustic``,
        ``pdf_light``, or any other term variable) with ``time``. Its ``time_bnds``
        (a variable or a coordinate on ``time`` and ``bnds``), if any, gives the step
        intervals.
    segments : pandas.DataFrame
    terms : sequence of str, optional
        Canonical names or raw variable names to handle; default: every term of
        ``ds``. A term without a canonical name must then be named in some row of the
        ``evidence`` column (the variable name, ``pdf_wave``), else a
        :py:class:`SegmentsError` is raised: the table does not say where to use it.
    outside, step_label, time_bnds
        See :py:func:`use_flags`, :py:func:`step_intervals`.

    Returns
    -------
    xarray.Dataset
        ``ds`` with ``use_<suffix>`` coordinates (replacing earlier ones) and the
        attributes ``segment_step_label``, ``segment_time_bnds`` and
        ``segment_outside`` that record how the intervals were made
        (:py:func:`stamp_segments` refuses other values). Without an ``evidence``
        column, ``ds`` is returned as it is: every term is used.
    """
    segments = read_segments(segments)
    if "evidence" not in segments:
        return ds
    bounds = _bounds_of(ds, time_bnds)
    if terms is None:
        found = _term_variables(ds)
        _check_named(found, segments)
        terms = [_VAR_TO_TERM.get(v, v) for v in found]
    use = use_flags(
        ds["time"],
        segments,
        terms,
        outside,
        time_bnds=bounds,
        step_label=step_label,
    )
    out = {name: v.reset_coords(drop=True) for name, v in use.data_vars.items()}
    ds = ds.drop_vars([n for n in out if n in ds.variables]).assign_coords(out)
    # what the intervals were made with: ``stamp_segments`` must use the same
    return ds.assign_attrs(
        segment_step_label=step_label,
        segment_time_bnds=bounds is not None,
        segment_outside=outside or "",
    )


#: Variables of an emission dataset that are not terms.
_NOT_TERMS = ("initial", "final", "mask", "predictor_index", "time_bnds")


def _term_variables(ds):
    """The terms of ``ds``: data variables on ``time`` that are not flags or bookkeeping."""
    return [
        name
        for name in ds.data_vars
        if "time" in ds[name].dims
        and name not in _NOT_TERMS
        and not str(name).startswith(("has_", "use_"))
    ]


def _check_named(variables, segments):
    """A term without a canonical name must be named in the table (else it is undecided).

    Otherwise it would be multiplied in everywhere, also in a segment of evidence
    ``none``, without anyone having decided so.
    """
    restricted = any(_used(e) is not None for e in segments["evidence"])
    named = {n for e in segments["evidence"] for n in (_used(e) or ())}
    lost = [
        v for v in variables if v not in _VAR_TO_TERM and v not in named and restricted
    ]
    if lost:
        raise SegmentsError(
            f"the term(s) {lost} of the dataset have no canonical name and no segment"
            " names them in its evidence, so the table does not say where to use"
            " them: add the variable name(s) to the evidence column, or pass"
            " terms=[...] to leave them out"
        )


def movement_limits_from_segments(segments, kinds, default_max_speed_km_per_day=None):
    """The movement limits per kind, in the form ``optimize_pdf`` stores and reads.

    ``{"<index of the kind>": {"max_speed_km_per_day": x}}`` or
    ``{"<index>": {"fixed_sigma_km_per_day": x}}``: plain numbers, with their units in the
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
                f"kind {kind!r} has no max_speed_km_per_day or fixed_sigma_km_per_day while"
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
    adjustment_factor=1.0,
):
    """Add the behaviour of each time step to the combined emission.

    Call it *after* the terms are combined (and after
    :py:func:`apply_segment_evidence`, which comes before): it adds the variable
    ``predictor_index`` and the attributes ``predictor_kinds`` (the kind of each
    index value) and ``sigma_bounds`` (:py:func:`movement_limits_from_segments`,
    left out when the table has no limits), which ``optimize_pdf`` and the run store
    read. The step intervals come from ``time_bnds`` (argument or variable of
    ``combined``) or ``step_label``. If ``apply_segment_evidence`` recorded how it
    made the intervals (the attributes ``segment_*``), the same ``step_label``,
    ``time_bnds`` and ``outside`` are required: other values would apply the flags
    and the index to different steps (:py:class:`SegmentsError`). Pass the
    ``adjustment_factor`` of ``optimize_pdf`` (see
    :py:func:`predictor_index_from_segments`).
    """
    segments = read_segments(segments)
    bounds = _bounds_of(combined, time_bnds)
    recorded = {
        "segment_step_label": step_label,
        "segment_time_bnds": bounds is not None,
        "segment_outside": outside or "",
    }
    differs = {
        k: (combined.attrs[k], v)
        for k, v in recorded.items()
        if k in combined.attrs and combined.attrs[k] != v
    }
    if differs:
        raise SegmentsError(
            "stamp_segments was not called like apply_segment_evidence (recorded"
            f" value, value now): {differs}; use the same step_label, time_bnds and"
            " outside"
        )
    index, kinds = predictor_index_from_segments(
        combined["time"],
        segments,
        kinds,
        outside,
        time_bnds=bounds,
        step_label=step_label,
        default_max_speed_km_per_day=default_max_speed_km_per_day,
        adjustment_factor=adjustment_factor,
    )
    out = combined.assign(predictor_index=index)
    attrs = {"predictor_kinds": kinds, **recorded}
    limits = movement_limits_from_segments(
        segments, kinds, default_max_speed_km_per_day
    )
    if limits is not None:
        attrs["sigma_bounds"] = limits
    return out.assign_attrs(attrs)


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
