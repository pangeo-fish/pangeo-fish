"""Behaviour segments of a tag.

A *segment* is a stretch of time of one tag with one behaviour (``alive``,
``seabed``, ``surface_drift``, ``out_of_water``, ...). The segments are facts
about the tag, like the tagging events: they live in a table ``segments.csv`` in
the tag folder (read by :py:func:`pangeo_fish.io.open_tag` into the group
``segments``), and the run keeps a copy of the table it used
(:py:func:`write_segments`).

The table has one row per segment. Columns:

``start``, ``end`` (required)
    UTC timestamps. A segment covers ``[start, end)``: a time step at exactly
    ``end`` belongs to the next segment. Times without a time zone are taken as UTC.
``kind`` (required)
    The behaviour, a non-empty string. Segments of the same kind share one
    ``predictor_index`` value, hence one sigma.
``evidence`` (optional)
    The terms that carry information in the segment, canonical names joined by
    ``+`` (``temperature+bathy+tide``): see :py:data:`TERMS`. An empty cell means
    that every term is used.
``sigma_min_km_per_day``, ``sigma_max_km_per_day`` (optional)
    Bounds of the movement of the behaviour, in km per day.
``reason``, ``source`` (optional)
    Free text (why, and who or which detector proposed it).

The table is validated by :py:func:`read_segments`: ``start < end``, sorted by
``start``, no overlap (touching segments are fine), known columns and kinds that
are not empty, and known evidence names.
"""

import numpy as np
import pandas as pd
import xarray as xr

from pangeo_fish.pdf import _flag_name, _usable_mask

#: Canonical names of the emission terms and the variable of each in the emission
#: dataset (:py:func:`pangeo_fish.pdf.combine_emission_pdf`).
TERMS = {
    "temperature": "pdf",
    "bathy": "pdf_bathy",
    "tide": "pdf_tide",
    "acoustic": "acoustic",
    "light": "pdf_light",
}

REQUIRED_COLUMNS = ("start", "end", "kind")
_FLOAT_COLUMNS = ("sigma_min_km_per_day", "sigma_max_km_per_day")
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
    if pd.isna(text):
        return ()
    names = []
    for name in str(text).split("+"):
        name = name.strip().lower()
        if name and name not in names:
            names.append(name)
    return tuple(names)


def read_segments(source):
    """Read and validate a segment table.

    Parameters
    ----------
    source : str, path, file-like or pandas.DataFrame
        The ``segments.csv`` of a tag, or a table with its columns.

    Returns
    -------
    pandas.DataFrame
        ``start`` and ``end`` as naive UTC ``datetime64[ns]``, ``kind``, then the
        optional columns that the input has (text columns without missing values,
        ``evidence`` as names joined by ``+`` without blanks).

    Raises
    ------
    SegmentsError
        (a ``ValueError``) The table breaks one of the rules above.
    """
    if isinstance(source, pd.DataFrame):
        df = source.copy()
    else:
        df = pd.read_csv(source, dtype=str, keep_default_na=False, na_values=[""])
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
            bad = values.notna() & ~(np.isfinite(values) & (values >= 0))
            if bad.any():
                raise SegmentsError(f"{column} must be finite and not negative, rows {_rows(bad)}")
    if set(_FLOAT_COLUMNS) <= set(df.columns):
        bad = df[_FLOAT_COLUMNS[0]] > df[_FLOAT_COLUMNS[1]]
        if bad.any():
            raise SegmentsError(
                f"sigma_min_km_per_day is larger than sigma_max_km_per_day in rows {_rows(bad)}"
            )
    for column in _TEXT_COLUMNS:
        if column in df:
            df[column] = df[column].where(df[column].notna(), "").astype(str)
    if "evidence" in df:
        names = df["evidence"].map(_parse_evidence)
        valid = list(TERMS)
        unknown = sorted({n for ns in names for n in ns if n not in TERMS})
        if unknown:
            raise SegmentsError(f"unknown evidence names {unknown}; valid names: {valid}")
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
    return df


def segments_to_dataset(segments):
    """The segment table as a dataset on the dimension ``segment``."""
    df = read_segments(segments)
    return xr.Dataset({c: (DIM, df[c].to_numpy()) for c in df.columns})


def segments_from_dataset(ds):
    """The segment table of :py:func:`segments_to_dataset` (validated again)."""
    df = ds.to_dataframe().reset_index(drop=True)
    return read_segments(df[[c for c in COLUMNS if c in df.columns]])


def _locate(time, segments):
    """Position of the segment of each time step (-1 outside), segments ``[start, end)``."""
    time = pd.DatetimeIndex(np.asarray(time))
    if time.tz is not None:
        time = time.tz_convert(None)
    start = segments["start"].to_numpy()
    end = segments["end"].to_numpy()
    pos = np.searchsorted(start, time.to_numpy(), side="right") - 1
    inside = pos >= 0
    inside[inside] = time.to_numpy()[inside] < end[pos[inside]]
    return np.where(inside, pos, -1)


def predictor_index_from_segments(time, segments, kinds=None, outside=None):
    """The ``predictor_index`` of the time steps from the kind of their segment.

    A time step belongs to the segment with ``start <= t < end``: a step at exactly
    the ``end`` of one segment and the ``start`` of the next is in the next one.

    Parameters
    ----------
    time : array-like of datetime
        The time steps (the ``time`` of the emission).
    segments : pandas.DataFrame
        See :py:func:`read_segments`.
    kinds : sequence of str, optional
        The kinds in index order: the index of a kind is its position. Default: the
        kinds that occur in ``time``, in order of first appearance, so that the
        indices are ``0 .. K-1`` without gaps, as :py:func:`pangeo_fish.helpers.optimize_pdf`
        requires. With ``kinds``, a kind of ``kinds`` that does not occur keeps its index.
    outside : str, optional
        Kind of the time steps outside every segment. By default they are an error.
        It is appended to the kinds if it is not in them.

    Returns
    -------
    predictor_index : xarray.DataArray
        ``int32`` on ``time``.
    kinds : list of str
        The kind of each index value.
    """
    segments = read_segments(segments)
    pos = _locate(time, segments)
    labels = np.where(pos >= 0, segments["kind"].to_numpy()[np.maximum(pos, 0)], None)
    if (pos < 0).any():
        if outside is None:
            first = pd.DatetimeIndex(np.asarray(time))[pos < 0][0]
            raise SegmentsError(
                f"{int((pos < 0).sum())} time step(s) are outside every segment (the"
                f" first is {first}); extend the segments or pass outside=<kind>"
            )
        labels[pos < 0] = outside
    present = list(dict.fromkeys(labels.tolist()))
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


def evidence_flags(time, segments, terms, outside_used=False):
    """The evidence flags ``has_<term>`` of the time steps, from the segments.

    The flag of a term is 1 where the segment of the time step uses the term (it is
    in its ``evidence``, or the segment has no evidence: every term is used), and 0
    where it does not. The names are those of :py:mod:`pangeo_fish.pdf`
    (``has_pdf_temperature``, ``has_pdf_acoustic``, ``has_pdf_bathy``, ...), so
    that ``combine_emission_pdf(emission.assign_coords(flags), missing="neutral")``
    treats a term as no information where the segment does not use it.

    Parameters
    ----------
    time : array-like of datetime
    segments : pandas.DataFrame
    terms : sequence of str
        Canonical names (keys of :py:data:`TERMS`) to make flags for.
    outside_used : bool, default: False
        Time steps outside every segment are an error; with True, every term is used.

    Returns
    -------
    xarray.Dataset
        One ``int8`` variable per term on ``time``. Without an ``evidence`` column,
        the flags are all 1 (an empty dataset is not returned, so a caller can merge it
        unconditionally).
    """
    segments = read_segments(segments)
    unknown = [t for t in terms if t not in TERMS]
    if unknown:
        raise SegmentsError(f"unknown terms {unknown}; valid names: {list(TERMS)}")
    pos = _locate(time, segments)
    if (pos < 0).any() and not outside_used:
        raise SegmentsError(
            f"{int((pos < 0).sum())} time step(s) are outside every segment; extend"
            " the segments or pass outside_used=True"
        )
    used = (
        [_parse_evidence(e) for e in segments["evidence"]]
        if "evidence" in segments
        else [()] * len(segments)
    )
    flags = {}
    for term in terms:
        per_segment = np.array([(not names) or term in names for names in used], bool)
        value = np.where(pos >= 0, per_segment[np.maximum(pos, 0)] if len(used) else True, True)
        flags[_flag_name(TERMS[term])] = ("time", value.astype(np.int8))
    return xr.Dataset(flags, coords={"time": np.asarray(time)})


def apply_segment_evidence(
    ds,
    segments,
    terms=None,
    *,
    outside_used=False,
    mask_var="mask",
    infer_exclude=("acoustic",),
):
    """Make the evidence flags of the terms of ``ds`` the AND of data and segments.

    The effective flag of a term at a time step is 1 only if (a) the term has
    evidence there and (b) the segment of the step lists the term in its ``evidence``.
    (a) is the flag of the producer (``has_<term>`` already in ``ds``, e.g.
    ``has_pdf_temperature``); a term without one is inferred from the data as
    :py:func:`pangeo_fish.pdf.neutralize_missing_terms` does (the term is not NaN on
    some ocean cell), except the terms in ``infer_exclude`` (acoustic), whose NaN is
    a contradiction and not a missing day: for them only (b) applies.

    The result is an explicit flag for every term (an explicit flag disables the
    inference of ``neutralize_missing_terms``, so the inference is done here, and
    only where the segment allows the term it matters). A flag the producer left
    undefined (NaN) stays undefined. Without an ``evidence`` column, ``ds`` is
    returned as it is: the inference and the producers' flags are untouched.

    Parameters
    ----------
    ds : xarray.Dataset
        The emission terms (``pdf``, ``pdf_bathy``, ``pdf_tide``, ``acoustic``,
        ``pdf_light``) with ``time``, and their flags if any.
    segments : pandas.DataFrame
    terms : sequence of str, optional
        Canonical names to handle; default: those present in ``ds``.
    outside_used : bool, default: False
        See :py:func:`evidence_flags`.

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
    seg = evidence_flags(ds["time"], segments, terms, outside_used=outside_used)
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


def stamp_segments(emission, segments, *, kinds=None, outside=None, terms=None):
    """Add what the segments say about each time step to an emission dataset.

    ``predictor_index`` (variable) and, as attributes, ``predictor_kinds`` (the kind
    of each index value; the combined step of a run stores it next to
    ``predictor_index``) and ``sigma_bounds`` (if the table has bounds, see
    :py:func:`sigma_bounds_from_segments`). With ``terms`` and an ``evidence`` column,
    the flags are set as coordinates (:py:func:`apply_segment_evidence`).
    """
    segments = read_segments(segments)
    index, kinds = predictor_index_from_segments(emission["time"], segments, kinds, outside)
    out = emission.assign(predictor_index=index)
    attrs = {"predictor_kinds": kinds}
    bounds = sigma_bounds_from_segments(segments, kinds)
    if bounds is not None:
        attrs["sigma_bounds"] = bounds
    out = out.assign_attrs(attrs)
    if terms:
        out = apply_segment_evidence(out, segments, terms, outside_used=outside is not None)
    return out


def km_per_day_to_km_per_step(value, time_step):
    """Convert a distance per day (km/day) to km per time step.

    ``time_step`` is a ``pandas.Timedelta`` (or anything it accepts, e.g. ``"1h"``).
    """
    return value * pd.Timedelta(time_step) / pd.Timedelta("1D")


def _bounds_per_kind(segments, kinds, default_max_km_per_day):
    out = {}
    for i, kind in enumerate(kinds):
        rows = segments[segments["kind"] == kind]
        lows = rows.get("sigma_min_km_per_day", pd.Series(dtype=float)).dropna().unique()
        highs = rows.get("sigma_max_km_per_day", pd.Series(dtype=float)).dropna().unique()
        if len(lows) > 1 or len(highs) > 1:
            raise SegmentsError(
                f"kind {kind!r} has different sigma bounds in different segments;"
                " one sigma serves all the segments of a kind"
            )
        high = highs[0] if len(highs) else default_max_km_per_day
        if high is None:
            raise SegmentsError(
                f"kind {kind!r} has no sigma_max_km_per_day; give it in the table or"
                " pass default_max_km_per_day"
            )
        out[i] = (float(lows[0]) if len(lows) else 0.0, float(high))
    return out


def sigma_bounds_from_segments(segments, kinds, *, time_step=None, default_max_km_per_day=None):
    """Movement bounds per kind in the form of ``optimize_pdf``.

    ``optimize_pdf`` reads ``ds.attrs["sigma_bounds"]`` as
    ``{predictor value: (minimum speed, maximum speed)}`` with ``pint`` speeds, and
    turns the maximum speed into the upper bound of that sigma in km per time step
    itself (``speed * time step * adjustment_factor``); the minimum is not used.
    The table gives km per day, which is that speed: by default this returns
    ``{index of the kind: (min, max)}`` in ``km / day``.

    With ``time_step``, the bounds are converted to km per time step (plain floats),
    the unit of sigma since pangeo-fish #372, for example for the ``sigma`` of
    :py:func:`pangeo_fish.helpers.create_parameters` (no ``adjustment_factor``).

    Returns ``None`` if no kind has a bound (the table has no ``sigma_*`` column or
    all are empty): ``optimize_pdf`` then derives them from ``maximum_speed``. A kind
    without a maximum while another has one is an error, unless
    ``default_max_km_per_day`` is given.
    """
    segments = read_segments(segments)
    if (
        not any(c in segments and segments[c].notna().any() for c in _FLOAT_COLUMNS)
        and default_max_km_per_day is None
    ):
        return None
    bounds = _bounds_per_kind(segments, list(kinds), default_max_km_per_day)
    if time_step is not None:
        return {
            i: (
                km_per_day_to_km_per_step(lo, time_step),
                km_per_day_to_km_per_step(hi, time_step),
            )
            for i, (lo, hi) in bounds.items()
        }
    from pangeo_fish.helpers import ureg

    return {
        i: (ureg.Quantity(lo, "km / day"), ureg.Quantity(hi, "km / day"))
        for i, (lo, hi) in bounds.items()
    }


def write_segments(target_root, segments, *, storage_options=None):
    """Store the table a run used as the child group ``segments`` of the run.

    The run keeps what it used, even if the ``segments.csv`` of the tag changes
    later. A plain table, written with :py:func:`pangeo_fish.runstore.write_source`
    (a child group is never overwritten: append-only runs).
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
