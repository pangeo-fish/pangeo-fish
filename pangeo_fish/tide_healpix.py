"""Tidal evidence from harmonic constants stored on HEALPix cells.

The tide is predicted directly on the cells used by the HMM from tidal harmonic
constants, instead of computing a likelihood on a latitude/longitude grid and
regridding it.

Conventions
-----------
- The constants of constituent ``k`` are stored as one complex number per cell,
  ``C_k = A_k exp(+i G_k)``, with ``A_k`` the amplitude in metres and ``G_k`` the
  Greenwich phase lag. They are stored as two real variables, ``tide_real`` and
  ``tide_imag``, with dimensions ``(constituent, cells)``.
- The elevation is ``eta(t) = sum_k f_k(t) A_k cos(V_k(t) + u_k(t) - G_k)``, where
  ``V_k`` is the Greenwich astronomical argument and ``f_k``, ``u_k`` the nodal
  corrections. ``f`` and ``V + u`` are computed by pyfes (Darwin engine,
  Schureman formulae), which is an optional dependency.
- Minor constituents are not inferred: only the stored constituents are summed.
- ``cell_ids`` carries the DGGS attributes ``grid_name``, ``level``,
  ``indexing_scheme`` and ``ellipsoid``. The cell centres are computed with the
  ellipsoid (``"WGS84"`` gives geodetic latitudes, the latitudes of the tide
  models). Cells that record no ellipsoid are read as WGS84, with a
  :class:`~pangeo_fish.dggs.MissingEllipsoidWarning`.

Contents
--------
- containers: :func:`harmonic_constants_dataset`, :func:`open_harmonic_constants`;
- prediction: :func:`nodal_modulations`, :func:`predict_tide`;
- evidence: :func:`pedersen_tide_likelihood` (port of Pedersen et al. 2008, with
  :func:`tide_windows`, :func:`pedersen_covariance`, :func:`cell_bathymetry`),
  :func:`still_tag_tide_likelihood` (with model-based tide detection),
  :func:`harmonic_tide_likelihood` (swimming fish, multi-day harmonic constants of
  the depth), :func:`write_tide_pdf_healpix`;
- record analysis: :func:`harmonic_analysis`, :func:`constants_misfit`;
- storage: :func:`write_harmonic_constants`;
- interim builders from latitude/longitude sources (until the constants are
  produced by the GRID4EARTH preprocessing): :func:`latlon_constants_from_tmd`,
  :func:`latlon_constants_from_amplitude_phase`, :func:`constants_to_healpix`.
"""

from functools import partial

import dask.array as da
import numpy as np
import pandas as pd
import xarray as xr
from dask import delayed

from pangeo_fish.dggs import resolve_ellipsoid
from pangeo_fish.time_steps import (
    carry_time_bounds,
    hmm_time_steps,
    time_bounds_of,
)

CONSTITUENT_DIM = "constituent"
CELL_DIM = "cells"
GRID_ATTRS = ("grid_name", "level", "indexing_scheme", "ellipsoid")
PHASE_CONVENTION = (
    "C = A exp(+iG), G Greenwich phase lag; eta = sum_k f_k A_k cos(V_k + u_k - G_k)"
)
TMD_EPOCH = pd.Timestamp("1992-01-01T00:00:00")


def _names(constituents):
    """Constituent names as an object array.

    A fixed-width or pandas string index cannot be encoded to Zarr by some
    xarray/pandas combinations (xarray 2025.7 with pandas 3); object arrays always can.
    """
    return np.array([str(c) for c in constituents], dtype=object)


# ----------------------------------------------------------------------------
# grid helpers
# ----------------------------------------------------------------------------


def _id_name(obj):
    """Name of the cell coordinate of ``obj``: ``"zuniq"`` for leaves, else ``"cell_ids"``."""
    return "zuniq" if "zuniq" in getattr(obj, "coords", ()) else "cell_ids"


def _is_leaf_ids(cell_ids):
    """True for the ZUNIQ ids of a mixed-level leaf set (a DataArray named ``zuniq``)."""
    return getattr(cell_ids, "name", None) == "zuniq" or (
        dict(getattr(cell_ids, "attrs", {})).get("indexing_scheme") == "zuniq"
    )


def make_leaf_ids(zuniq, ellipsoid="WGS84"):
    """Return the ZUNIQ ids of a leaf set as a DataArray on ``cells`` named ``zuniq``.

    The leaf sets of :func:`pangeo_fish.leaf_grid.build_leaf_set` identify their
    cells by ``zuniq`` (the level is in the code), so the constants of a leaf
    set carry a ``zuniq`` coordinate instead of ``cell_ids``.
    """
    values = np.asarray(getattr(zuniq, "values", zuniq), dtype="uint64")
    attrs = {"grid_name": "healpix", "indexing_scheme": "zuniq", "ellipsoid": ellipsoid}
    return xr.DataArray(values, dims=CELL_DIM, attrs=attrs, name="zuniq")


def _grid_info(cell_ids):
    """DGGS attributes of ``cell_ids`` (a DataArray).

    The level is required. An ellipsoid that is not recorded is the default one
    (WGS84), with a :class:`~pangeo_fish.dggs.MissingEllipsoidWarning`.
    ZUNIQ leaf ids (a DataArray named ``zuniq``) have no single level: their
    ``level`` is ``None`` and their ``indexing_scheme`` is ``"zuniq"``.
    """
    attrs = dict(getattr(cell_ids, "attrs", {}))
    if _is_leaf_ids(cell_ids):
        ellipsoid = attrs.get("ellipsoid")
        if ellipsoid is None:
            ellipsoid = resolve_ellipsoid(None, stacklevel=3)
        return {
            "grid_name": "healpix",
            "level": None,
            "indexing_scheme": "zuniq",
            "ellipsoid": ellipsoid,
        }
    if attrs.get("level") is None:
        raise ValueError(
            "cell_ids must carry the DGGS attribute 'level': set it explicitly"
        )
    ellipsoid = attrs.get("ellipsoid")
    if ellipsoid is None:
        ellipsoid = resolve_ellipsoid(None, stacklevel=3)
    info = {
        "grid_name": attrs.get("grid_name", "healpix"),
        "level": int(attrs["level"]),
        "indexing_scheme": attrs.get("indexing_scheme", "nested"),
        "ellipsoid": ellipsoid,
    }
    if info["grid_name"] != "healpix" or info["indexing_scheme"] != "nested":
        raise ValueError(f"only nested HEALPix cells are supported, got {info}")
    return info


def make_cell_ids(cell_ids, level, ellipsoid, indexing_scheme="nested"):
    """Return ``cell_ids`` as a DataArray on ``cells`` with the DGGS attributes."""
    values = np.asarray(getattr(cell_ids, "values", cell_ids), dtype="uint64")
    attrs = {
        "grid_name": "healpix",
        "level": int(level),
        "indexing_scheme": indexing_scheme,
        "ellipsoid": ellipsoid,
    }
    return xr.DataArray(values, dims=CELL_DIM, attrs=attrs, name="cell_ids")


def cell_centers(cell_ids):
    """Longitude in [-180, 180) and latitude of the cell centres, on the cell ellipsoid."""
    from healpix_geo.nested import healpix_to_lonlat

    info = _grid_info(cell_ids)
    if info["indexing_scheme"] == "zuniq":
        import healpix_geo.zuniq

        lon, lat = healpix_geo.zuniq.healpix_to_lonlat(
            np.asarray(cell_ids.values, dtype="uint64"), info["ellipsoid"]
        )
        return (np.asarray(lon) + 180.0) % 360.0 - 180.0, np.asarray(lat)
    lon, lat = healpix_to_lonlat(
        np.asarray(cell_ids.values, dtype="uint64"),
        info["level"],
        ellipsoid=info["ellipsoid"],
    )
    return (np.asarray(lon) + 180.0) % 360.0 - 180.0, np.asarray(lat)


def _check_same_grid(expected, actual):
    """Raise when two grid definitions disagree (level, ellipsoid, scheme)."""
    diff = {
        k: (expected[k], actual[k])
        for k in GRID_ATTRS
        if str(expected[k]).lower() != str(actual[k]).lower()
    }
    if diff:
        raise ValueError(f"HEALPix grid mismatch (expected, got): {diff}")


# ----------------------------------------------------------------------------
# containers
# ----------------------------------------------------------------------------


def harmonic_constants_dataset(constants, constituents, cell_ids, attrs=None):
    """Build a harmonic-constants dataset on HEALPix cells.

    Parameters
    ----------
    constants : array-like of complex, shape (constituent, cells)
        ``A exp(+iG)`` in metres. NaN marks cells without constants (land).
    constituents : sequence of str
        Constituent names (pyfes naming, case-insensitive, e.g. ``"M2"``, ``"2N2"``).
    cell_ids : xarray.DataArray
        Cell ids with the DGGS attributes (see :func:`make_cell_ids`).
    attrs : dict, optional
        Dataset attributes (source, version, ...).
    """
    info = _grid_info(cell_ids)
    constants = np.asarray(constants)
    if constants.shape != (len(constituents), cell_ids.size):
        raise ValueError(
            f"constants have shape {constants.shape}, expected {(len(constituents), cell_ids.size)}"
        )
    dims = (CONSTITUENT_DIM, CELL_DIM)
    var_attrs = {"units": "m", "phase_convention": PHASE_CONVENTION}
    id_key = "zuniq" if _is_leaf_ids(cell_ids) else "cell_ids"
    id_attrs = {k: v for k, v in info.items() if v is not None}
    ds = xr.Dataset(
        {
            "tide_real": (dims, constants.real, var_attrs | {"long_name": "A cos G"}),
            "tide_imag": (dims, constants.imag, var_attrs | {"long_name": "A sin G"}),
        },
        coords={
            CONSTITUENT_DIM: (CONSTITUENT_DIM, _names(constituents)),
            id_key: (CELL_DIM, np.asarray(cell_ids.values, "uint64"), id_attrs),
        },
        attrs=dict(attrs or {}),
    )
    return ds


def open_harmonic_constants(
    store,
    cell_ids=None,
    constituents=None,
    storage_options=None,
    ellipsoid=None,
    *,
    require_all_cells=False,
):
    """Open harmonic constants stored on HEALPix (Zarr) and select cells/constituents.

    Parameters
    ----------
    store : str, path or mapping
        Zarr store with ``tide_real``, ``tide_imag`` on ``(constituent, cells)``.
    cell_ids : xarray.DataArray or array-like, optional
        Cells to return, in this order. Cells absent from the store get NaN.
        When a DataArray with DGGS attributes is given, its grid must match the store.
    constituents : sequence of str, optional
        Constituents to keep (case-insensitive). Default: all.
    storage_options : dict, optional
        Passed to ``xarray.open_dataset``.
    ellipsoid : str, optional
        Expected ellipsoid; raises if the store was built on another one.
    require_all_cells : bool, optional
        Raise if any requested cell ID is absent. Stored NaN values are preserved.
    """
    ds = xr.open_dataset(
        store, engine="zarr", chunks={}, storage_options=storage_options
    )
    try:
        selected = select_constants(
            ds, cell_ids, constituents, ellipsoid, require_all_cells=require_all_cells
        )
    except Exception:
        ds.close()
        raise
    if selected is not ds:
        selected.set_close(ds.close)
    return selected


def select_constants(
    ds, cell_ids=None, constituents=None, ellipsoid=None, *, require_all_cells=False
):
    """Validate a constants dataset and select cells and constituents."""
    for name in ("tide_real", "tide_imag"):
        if name not in ds:
            raise ValueError(f"harmonic constants need the variable {name!r}")
    key = _id_name(ds)
    info = _grid_info(ds[key])
    if ellipsoid is not None:
        _check_same_grid(info, info | {"ellipsoid": ellipsoid})
    if constituents is not None:
        names = {str(c).lower(): str(c) for c in ds[CONSTITUENT_DIM].values}
        missing = [c for c in constituents if str(c).lower() not in names]
        if missing:
            raise KeyError(f"constituents not in the dataset: {missing}")
        ds = ds.sel({CONSTITUENT_DIM: [names[str(c).lower()] for c in constituents]})
    if cell_ids is not None:
        if isinstance(cell_ids, xr.DataArray) and (
            "level" in cell_ids.attrs or _is_leaf_ids(cell_ids)
        ):
            _check_same_grid(info, _grid_info(cell_ids))
        wanted = np.asarray(getattr(cell_ids, "values", cell_ids), dtype="uint64")
        pos = pd.Index(np.asarray(ds[key].values)).get_indexer(wanted)
        missing = pos < 0
        if require_all_cells and missing.any():
            raise ValueError(
                f"Harmonic constants are missing {missing.sum()} requested HEALPix "
                f"cell IDs (first: {wanted[missing][0]})"
            )
        found = xr.DataArray(~missing, dims=CELL_DIM)
        ds = ds.isel({CELL_DIM: np.where(pos >= 0, pos, 0)})
        ds = ds.assign(
            {name: ds[name].where(found) for name in ("tide_real", "tide_imag")}
        )
        ds = ds.assign_coords({key: (CELL_DIM, wanted, ds[key].attrs)})
    return ds


def as_complex(constants):
    """Complex constants ``A exp(iG)`` as a DataArray (constituent, cells)."""
    return constants["tide_real"] + 1j * constants["tide_imag"]


# ----------------------------------------------------------------------------
# prediction
# ----------------------------------------------------------------------------


def _require_pyfes():
    try:
        import pyfes
    except ImportError as err:  # pragma: no cover - depends on the environment
        raise ImportError(
            "pangeo_fish.tide_healpix needs pyfes for the astronomical arguments and"
            " nodal corrections: install it from conda-forge or PyPI ('pyfes')"
        ) from err
    return pyfes


def _pyfes_names(constituents):
    """Map names (any case) to pyfes names."""
    pyfes = _require_pyfes()
    known = {}
    for name in pyfes.known_constituents():
        known.setdefault(name.lower(), name)
    out = []
    for c in constituents:
        key = str(c).strip().lower()
        if key not in known:
            raise ValueError(f"constituent {c!r} is unknown to pyfes")
        out.append(known[key])
    return out


def _to_utc_datetime64(times):
    times = pd.DatetimeIndex(np.atleast_1d(times))
    if times.tz is not None:
        times = times.tz_convert("UTC").tz_localize(None)
    return times.values.astype("datetime64[us]")


def nodal_modulations(times, constituents):
    """Nodal factor ``f`` and phase ``V + u`` (radians) of each constituent.

    Parameters
    ----------
    times : array-like of datetime64 or DatetimeIndex
        UTC times (timezone-aware times are converted to UTC).
    constituents : sequence of str

    Returns
    -------
    xarray.Dataset
        ``f`` and ``vu`` with dimensions ``(time, constituent)``, constituents in
        the given order.
    """
    pyfes = _require_pyfes()
    names = _pyfes_names(constituents)
    epoch = _to_utc_datetime64(times)
    table = pyfes.wave_table_factory(pyfes.EngineType.DARWIN, names)
    order = list(table.constituents)  # pyfes sorts the constituents
    f, vu = table.compute_nodal_modulations(epoch)
    rows = [order.index(n) for n in names]
    dims = ("time", CONSTITUENT_DIM)
    coords = {
        "time": epoch.astype("datetime64[ns]"),
        CONSTITUENT_DIM: _names(constituents),
    }
    return xr.Dataset(
        {"f": (dims, f[rows].T), "vu": (dims, vu[rows].T, {"units": "rad"})},
        coords=coords,
    )


def predict_tide(constants, times=None, modulations=None):
    """Tide elevation (m) at the given times on the cells of ``constants``.

    ``eta[t, c] = sum_k f[t, k] (Re C[k, c] cos vu[t, k] + Im C[k, c] sin vu[t, k])``.
    The prediction at a time only depends on that time (no reference to the start
    of the record). Cells with NaN constants give NaN.

    Parameters
    ----------
    constants : xarray.Dataset
        Output of :func:`open_harmonic_constants` or :func:`harmonic_constants_dataset`.
    times : array-like of datetime64, optional
        UTC times. Required unless ``modulations`` is given.
    modulations : xarray.Dataset, optional
        Precomputed output of :func:`nodal_modulations` (then pyfes is not needed).
    """
    if modulations is None:
        if times is None:
            raise ValueError("give times or modulations")
        modulations = nodal_modulations(times, list(constants[CONSTITUENT_DIM].values))
    else:
        modulations = _select_modulations(
            modulations, constants[CONSTITUENT_DIM].values
        )
    return _tide_from_basis(constants, _tidal_basis(modulations))


def _select_modulations(modulations, constituents):
    """Precomputed modulations in the order of ``constituents`` (case-insensitive)."""
    available = {str(c).lower(): c for c in modulations[CONSTITUENT_DIM].values}
    wanted = [str(c) for c in constituents]
    missing = [c for c in wanted if c.lower() not in available]
    if missing:
        raise KeyError(f"constituents missing from the modulations: {missing}")
    return modulations.sel(
        {CONSTITUENT_DIM: [available[c.lower()] for c in wanted]}
    ).assign_coords({CONSTITUENT_DIM: np.asarray(constituents)})


def _tidal_basis(modulations):
    f, vu = modulations["f"], modulations["vu"]
    return xr.Dataset({"fcos": f * np.cos(vu), "fsin": f * np.sin(vu)})


def _tide_from_basis(constants, basis):
    eta = xr.dot(basis["fcos"], constants["tide_real"], dim=CONSTITUENT_DIM) + xr.dot(
        basis["fsin"], constants["tide_imag"], dim=CONSTITUENT_DIM
    )
    eta = eta.transpose("time", CELL_DIM).rename("tide_elevation")
    eta.attrs = {"units": "m", "long_name": "tide elevation"}
    key = _id_name(constants)
    return eta.assign_coords({key: constants[key]})


# ----------------------------------------------------------------------------
# evidence for a still tag on the seabed
# ----------------------------------------------------------------------------


def _as_series(depth):
    if isinstance(depth, xr.DataArray):
        depth = depth.to_series()
    depth = pd.Series(depth).astype(float)
    index = pd.DatetimeIndex(depth.index)
    if index.tz is not None:
        index = index.tz_convert("UTC").tz_localize(None)
    return pd.Series(depth.values, index=index).sort_index()


def _step_ns(freq):
    """Length of ``freq`` (e.g. ``"1D"``, ``"12h"``) as ``numpy.timedelta64[ns]``.

    Built from integer nanoseconds: ``pd.Timedelta("12h")`` emits the NumPy
    generic-unit DeprecationWarning with recent NumPy/pandas (an error in CI).
    """
    t0 = pd.Timestamp("2000-01-01")
    ns = (t0 + pd.tseries.frequencies.to_offset(freq)).value - t0.value
    return np.timedelta64(int(ns), "ns")


def _window_labels(times, time_step):
    """Label ``T`` of the period ``(T - time_step / 2, T + time_step / 2]`` holding each time.

    This is the closure of the temperature emission: its daily bins are the
    ``cf_xarray`` time bounds turned into a ``pandas.IntervalIndex`` (closed on the
    right) by :func:`pangeo_fish.cf.bounds_to_bins`. For daily labels, a sample at
    exactly 12:00 on day D closes the period of label D (not D + 1), for the
    temperature and the tide alike.
    """
    return (times - _step_ns(time_step) / 2).ceil(time_step)


def _hours_ns(hours):
    """``hours`` (float) as ``numpy.timedelta64[ns]`` (see :func:`_step_ns`)."""
    return np.timedelta64(int(round(float(hours) * 3.6e12)), "ns")


def _seconds_since(index, t0):
    """Seconds from ``t0`` as floats (integer nanoseconds, no timedelta division)."""
    ns = pd.DatetimeIndex(index).as_unit("ns").asi8
    return (ns - pd.Timestamp(t0).as_unit("ns").value) / 1e9


OVERLAP_CHOICES = ("temper", "none")


def _check_overlap(overlap):
    if overlap not in OVERLAP_CHOICES:
        raise ValueError(f"overlap must be 'temper' or 'none', got {overlap!r}")


def _output_steps(steps, time_step, record_start, record_end):
    """The output steps: the HMM steps, as ``(steps, labels, a, b)``.

    ``a`` and ``b`` are the half-open windows ``[a, b)`` as ``int64`` ns. With
    ``steps`` (the HMM steps of :func:`pangeo_fish.time_steps.hmm_time_steps`) the
    labels and windows are those of the HMM as they are: the window of a step is its
    ``time_bnds``, its centre ``start + (end - start) / 2``. Without ``steps`` they
    are made as the HMM makes them for ``hmm_time_step=time_step`` (label = start
    of the step, ``time_label="start"``): the regular steps ``[t, t + time_step)``
    from 00:00 (``floor``) that cover the record.
    """
    if steps is None:
        if time_step is None:
            raise ValueError("the output steps need time_step or steps")
        first = pd.Timestamp(record_start).floor(time_step)
        last = pd.Timestamp(record_end).floor(time_step)
        starts = pd.date_range(first, last, freq=time_step)
        if len(starts) < 2:  # hmm_time_steps needs two labels to know the step
            starts = pd.date_range(first, periods=2, freq=time_step)
        steps = hmm_time_steps(starts.values, time_label="start")
        steps = steps.isel(
            time=slice(0, len(pd.date_range(first, last, freq=time_step)))
        )
    bounds = time_bounds_of(steps)
    if bounds is None:
        raise ValueError("steps must have the windows time_bnds (hmm_time_steps)")
    if steps["time_bnds"].attrs.get("closed", "left") != "left":
        raise ValueError("steps with right-closed windows (legacy) are not supported")
    a = pd.DatetimeIndex(np.asarray(bounds[:, 0])).as_unit("ns").asi8
    b = pd.DatetimeIndex(np.asarray(bounds[:, 1])).as_unit("ns").asi8
    labels = pd.DatetimeIndex(np.asarray(steps["time"].values)).as_unit("ns")
    if (b <= a).any():
        raise ValueError("steps: each window must start before it ends")
    return steps, labels, a, b


def _window_ns(window):
    """Length of ``window`` (offset string such as ``"25h"``) in ns, or None."""
    if window is None:
        return None
    out = int(_step_ns(window).astype(np.int64))
    if out <= 0:
        raise ValueError("window must be positive")
    return out


def _window_bounds(a, b, window_ns):
    """Windows ``[lo, hi)`` (ns) of length ``window_ns`` centred on the centres of ``[a, b)``.

    ``window_ns=None``: the step itself.
    """
    if window_ns is None:
        return a, b
    lo = a + (b - a) // 2 - window_ns // 2
    return lo, lo + window_ns


def _tempering(a, b, lo, hi, overlap):
    """Factor ``step / window`` of the log-likelihood of overlapping windows (1 if none)."""
    if overlap == "none":
        return np.ones(len(a))
    return np.minimum(1.0, (b - a) / (hi - lo))


def _bin_average(series, freq):
    """Average over ``freq`` intervals, each mean at the mean time of its samples.

    pandas labels a resampled mean with the start of its interval; predicting the
    tide at that label would shift it by half an interval (15 degrees of M2 for
    hourly means). The mean sample time is exact for any sampling (e.g. 10 min
    samples at :10..:00 average at :35). Tide predictions are averaged separately
    at those sample times. The intervals are closed on the right, so that a mean
    never mixes two HMM steps ``[T, T + time_step)`` when ``freq`` divides the step
    (e.g. ``"1h"``): a sample at exactly 00:00 is averaged with the hour before it.
    ``freq=None`` keeps the samples as they are.
    """
    series = series.dropna()
    if freq is None or series.empty:
        return series
    t0 = series.index[0]
    seconds = pd.Series(_seconds_since(series.index, t0), index=series.index)
    values = series.resample(freq, closed="right").mean()
    keep = values.notna().values
    mean_seconds = seconds.resample(freq, closed="right").mean().values[keep]
    index = pd.DatetimeIndex(t0 + pd.to_timedelta(mean_seconds, unit="s"))
    return pd.Series(values.values[keep], index=index)


def _bin_nodal_basis(series, binned, freq, constituents, modulations=None):
    """Average the harmonic basis at exactly the timestamps used for each depth mean.

    ``modulations`` (precomputed :func:`nodal_modulations` covering the times of
    ``series``) avoids calling pyfes.
    """
    if modulations is None:
        modulations = nodal_modulations(series.index.values, constituents)
    else:
        modulations = _select_modulations(
            modulations.sel(time=series.index.values), constituents
        )
    basis = _tidal_basis(modulations)
    if freq is not None:
        # Use the original timestamps for bin membership, even if pyfes rounded them.
        basis = basis.assign_coords(time=series.index)
        counts = series.resample(freq, closed="right").count()
        basis = basis.resample(time=freq, closed="right").mean()
        basis = basis.sel(time=counts.index[counts > 0])
    return basis.assign_coords(time=binned.index)


def _per_cell(values, constants, name, dtype):
    """Per-cell values in the order of ``constants``: aligned on ``cell_ids`` when given."""
    key = _id_name(constants)
    cell_ids = constants[key].values
    other = None
    if isinstance(values, xr.DataArray):
        other = next((k for k in ("zuniq", "cell_ids") if k in values.coords), None)
    if other is not None and other != key:
        raise ValueError(
            f"{name} is on {other!r} but the constants are on {key!r}: the cell"
            " schemes (leaf ZUNIQ ids and nested ids) do not mix"
        )
    if other is not None:
        if values.dims != (CELL_DIM,):
            raise ValueError(f"{name} must have the single dimension {CELL_DIM!r}")
        if "level" in values[key].attrs or key == "zuniq":
            _check_same_grid(_grid_info(constants[key]), _grid_info(values[key]))
        pos = pd.Index(np.asarray(values[key].values)).get_indexer(cell_ids)
        if (pos < 0).any():
            raise ValueError(f"{name} lacks {int((pos < 0).sum())} cells of constants")
        return np.asarray(values.values[pos], dtype=dtype)
    out = np.asarray(getattr(values, "values", values), dtype=dtype)
    if out.shape != cell_ids.shape:
        raise ValueError(
            f"{name} has shape {out.shape}, constants have {cell_ids.size} cells;"
            " pass a DataArray with cell_ids to align by cell"
        )
    return out


def _cell_blocks(kernel, arrays, lead, cell_chunks, **kwargs):
    """Run ``kernel`` once per cell chunk for the given batch of windows.

    ``arrays`` are ``(array, dims)`` pairs: ``dims`` is ``"kc"`` (constituent, cell)
    or ``"c"`` (cell). ``kernel`` gets the blocks (constituents in one block) and
    returns an array of shape ``(*lead, n_cells_of_block)``. Without chunks
    (``cell_chunks`` None) the kernel runs once on the whole arrays.
    """
    if cell_chunks is None:
        return kernel(*[np.asarray(a) for a, _ in arrays], **kwargs)
    args = []
    for a, dims in arrays:
        if isinstance(a, da.Array):
            a = a.rechunk({a.ndim - 1: cell_chunks, **({0: -1} if a.ndim > 1 else {})})
        else:
            a = da.from_array(
                np.asarray(a),
                chunks=((-1,) if len(dims) > 1 else ()) + (cell_chunks,),
            )
        args += [a, dims]
    lead_idx = "abcdefgh"[: len(lead)]
    return da.blockwise(
        kernel,
        lead_idx + "c",
        *args,
        new_axes=dict(zip(lead_idx, lead)),
        concatenate=True,
        dtype=float,
        meta=np.empty((0,) * (len(lead) + 1), dtype=float),
        **kwargs,
    )


def _cell_chunks_of(constants):
    """Chunk sizes of the cell axis of the constants (None when not Dask-backed)."""
    chunks = constants["tide_real"].chunksizes
    return chunks[CELL_DIM] if chunks else None


def _constants_blocks(constants):
    """Real and imaginary constants as ``(constituent, cell)`` arrays."""
    return tuple(
        constants[name].transpose(CONSTITUENT_DIM, CELL_DIM).data
        for name in ("tide_real", "tide_imag")
    )


def _tide_windows_array(data, starts, constants):
    """Label a ``(time, cell)`` array of windows (NumPy or Dask) like the constants."""
    key = _id_name(constants)
    return xr.DataArray(
        data, dims=("time", CELL_DIM), coords={"time": starts.values}
    ).assign_coords({key: constants[key]})


def _split_steps(ds):
    """One chunk per step (the cell chunks are kept) for the lazy variables.

    The likelihood is computed with multiple steps per cell chunk to keep the graph
    small; the steps stay the unit of the results (and of the HMM),
    and splitting costs one slicing task per output, step and cell chunk, at the end.
    """
    return ds.assign(
        {
            name: var.chunk({"time": 1})
            for name, var in ds.data_vars.items()
            if "time" in var.dims and var.chunks
        }
    )


def _still_kernel(real, imag, *wc, plan):
    """Log-likelihood, rms and detection rms of all windows on one block of cells."""
    wc = wc[0] if wc else None
    n_cells = real.shape[1]
    out = np.full((3, plan["n_win"], n_cells), np.nan)
    sigma = plan["sigma"]
    for w, i0, i1, values, n, temper in plan["windows"]:
        eta = plan["fcos"][i0:i1] @ real + plan["fsin"][i0:i1] @ imag
        r = values[:, None] - eta
        demeaned = r - r.mean(axis=0)
        out[2, w] = np.sqrt((demeaned**2).mean(axis=0))
        r = demeaned if wc is None else r - wc
        ms = (r**2).mean(axis=0)
        out[0, w] = -0.5 * n * ms / sigma**2 * temper
        out[1, w] = np.sqrt(ms)
    return out


def _pedersen_kernel(real, imag, wc, allowed, bathy_sd, *, plan, windows):
    """Log-likelihood of a batch of windows on one block of cells."""
    out = np.full((plan["stop"] - plan["start"], real.shape[1]), np.nan)
    for w, i0, i1, values, chol, temper in windows:
        eta = plan["fcos"][i0:i1] @ real + plan["fsin"][i0:i1] @ imag
        resid = np.where(allowed, values[:, None] - (eta + wc), 0.0)
        ll = np.where(allowed, _log_gaussian_columns(resid.T, chol), np.nan)
        out[w - plan["start"]] = ll * temper
    for w, d_max, fcos, fsin in plan["bathymetry"]:
        eta = fcos @ real + fsin @ imag
        out[w - plan["start"]] = np.where(
            allowed,
            _bathymetry_only_loglik(d_max, eta, wc, bathy_sd, plan["z_off_bottom"]),
            np.nan,
        )
    return out


# Leave room for the covariance work arrays, and always allow at least one factor.
_PEDERSEN_FACTOR_BATCH_BYTES = 64 * 1024**2


def _pedersen_window_batches(windows, n_win):
    """Assign consecutive output steps to batches by the size of their factors."""
    starts, batches = [0], [[]]
    batch_bytes = 0
    for window in windows:
        factor_bytes = np.dtype(float).itemsize * window[4].size ** 2
        if batch_bytes and batch_bytes + factor_bytes > _PEDERSEN_FACTOR_BATCH_BYTES:
            starts.append(window[0])
            batches.append([])
            batch_bytes = 0
        batches[-1].append(window)
        batch_bytes += factor_bytes
    return np.array([*starts, n_win]), batches


def _factor_pedersen_windows(windows, basis_start, covariance):
    """Factor each window once for all cell chunks in its batch."""
    return [
        (
            w,
            i0 - basis_start,
            i1 - basis_start,
            values,
            _pedersen_cholesky(hours, epsilon=epsilon, **covariance),
            temper,
        )
        for w, i0, i1, values, hours, epsilon, temper in windows
    ]


def _pedersen_blocks(arrays, cell_chunks, plan, covariance):
    """Evaluate one batch at a time eagerly, or share its factors through Dask."""
    edges, batches = _pedersen_window_batches(plan["windows"], plan["n_win"])
    bathymetry = [[] for _ in batches]
    for item in plan["bathymetry"]:
        batch_index = np.searchsorted(edges, item[0], side="right") - 1
        bathymetry[batch_index].append(item)

    if cell_chunks is None:
        result = np.empty((plan["n_win"], arrays[0][0].shape[-1]), dtype=float)
        factor = _factor_pedersen_windows
    else:
        result = []
        factor = delayed(_factor_pedersen_windows)
    for start, stop, batch, bathy in zip(edges, edges[1:], batches, bathymetry):
        batch_plan = {
            "start": start,
            "stop": stop,
            "bathymetry": bathy,
            "z_off_bottom": plan["z_off_bottom"],
        }
        if batch:
            i0 = min(item[1] for item in batch)
            i1 = max(item[2] for item in batch)
            batch_plan["fcos"] = plan["fcos"][i0:i1]
            batch_plan["fsin"] = plan["fsin"][i0:i1]
            windows = factor(batch, i0, covariance)
        else:
            windows = []
        values = _cell_blocks(
            _pedersen_kernel,
            arrays,
            (stop - start,),
            cell_chunks,
            plan=batch_plan,
            windows=windows,
        )
        del windows
        if cell_chunks is None:
            result[start:stop] = values
        else:
            result.append(values)
    return result if cell_chunks is None else da.concatenate(result, axis=0)


def _normalize_tide_windows(loglik, allowed, used):
    """Normalize once over all cells, including when the cell axis is chunked."""
    finite = loglik.where(allowed & np.isfinite(loglik))
    peak = finite.max(CELL_DIM)
    weights = np.exp(finite - peak).fillna(0.0)
    total = weights.sum(CELL_DIM)
    uniform = allowed / allowed.sum()
    return (weights / total.where(total > 0)).where(used, uniform)


def _water_weight(constants, wet_fraction):
    """Per-cell weight of the water-area-weighted mean: the wet fraction, else 1.

    HEALPix cells of one level are equal in area (also on WGS84, the mapping is
    equal-area), so the weight of a cell is its wet fraction.
    """
    if wet_fraction is None and "wet_fraction" in constants.variables:
        wet_fraction = constants["wet_fraction"]
    if wet_fraction is None:
        return xr.DataArray(np.ones(constants.sizes[CELL_DIM]), dims=CELL_DIM)
    wet = _per_cell(wet_fraction, constants, "wet_fraction", float)
    return xr.DataArray(np.nan_to_num(wet, nan=0.0), dims=CELL_DIM)


def _check_missing_cells(missing_cells):
    if missing_cells not in ("mean", "nan"):
        raise ValueError("missing_cells must be 'mean' or 'nan'")


def _fill_missing_water(pdf, water, valid, used, weight):
    """Give the water cells without a likelihood the weighted mean of the others.

    At the steps flagged in ``used``, the allowed water cells without usable tide
    data (no constants or no depth) get the water-area-weighted mean of the pdf of
    the evaluated cells, then the pdf is normalised again over the cells.
    The other steps and the cells that are valid are untouched. Returns the pdf and
    the number of cells filled at each step.
    """
    missing = water & ~valid & used
    w = weight.where(valid, 0.0)
    total = w.sum(CELL_DIM)
    mean = (pdf.where(valid, 0.0) * w).sum(CELL_DIM) / total.where(total > 0)
    filled = xr.where(missing, mean, pdf)
    normalised = filled / filled.sum(CELL_DIM)
    out = xr.where(missing.any(CELL_DIM), normalised, pdf)
    return out.transpose(*pdf.dims), missing.sum(CELL_DIM)


def still_tag_tide_likelihood(
    depth,
    constants,
    *,
    sigma,
    water_column=None,
    valid=None,
    freq="1h",
    time_step="1D",
    window=None,
    overlap="temper",
    steps=None,
    n_eff=None,
    ocean_mask=None,
    min_samples=12,
    detection_ratio=None,
    min_tidal_signal=0.05,
    missing_cells="mean",
    wet_fraction=None,
):
    """Tidal likelihood of a tag lying still on the seabed, on HEALPix cells.

    Model for the depth record averaged over ``freq`` (hourly by default)::

        d(t) = D_c + eta_c(t) + e(t),   e ~ N(0, sigma^2)

    with ``eta_c`` the tide predicted at cell ``c`` and ``D_c`` the mean water depth
    at the cell. When ``water_column`` is given it is used as ``D_c`` (depth and tide
    evidence together); otherwise ``D_c`` is estimated in each window by the mean of
    ``d - eta_c`` (profile likelihood: only the shape of the tide is used, combine it
    with a separate bathymetry likelihood).

    ``sigma`` is the model error (tide model, surge, sensor), not the variability of
    the depth within an hour. For each window (by default the HMM step itself,
    ``[T, T + time_step)`` labelled by its start ``T``, as the HMM steps of
    :func:`pangeo_fish.time_steps.hmm_time_steps`; see ``window`` and ``steps``)::

        log L_c = -0.5 * n_eff * mean(r_c^2) / sigma^2

    with ``r_c`` the residuals. ``n_eff`` defaults to the number of samples of the
    window (independent errors). The tide model errors are correlated in time, so a
    smaller ``n_eff`` tempers the evidence. A partly covered window counts
    ``n_eff`` times its coverage (number of samples / samples of a full window).

    Parameters
    ----------
    depth : pandas.Series or xarray.DataArray
        Pressure depth of the tag (m, positive down) indexed by time (UTC).
    constants : xarray.Dataset
        Harmonic constants on the HMM cells. With Dask-backed constants, likelihood
        fields are lazy, with one chunk per output step and per cell chunk.
        Constants that are not Dask-backed are loaded into memory once. All the
        windows of a cell chunk are computed in one task (about one task per cell
        chunk plus one slicing task per step and chunk for the outputs), so hourly
        steps over a long record build a small graph. The task holds the likelihood
        of all steps for its cells in memory: ``n_steps x cell_chunk`` values per
        field, so use smaller cell chunks for very long records.
    sigma : float
        Model error (m) on one ``freq`` sample.
    water_column : array-like or xarray.DataArray, optional
        Mean water depth (m, positive) per cell, same bathymetry as the depth evidence.
        It must be referenced to mean sea level, the level around which the tide is
        predicted: charts referenced to the lowest astronomical tide (e.g. EMODnet
        DTM) are deeper by several metres in macrotidal areas and must be converted
        first. A DataArray with ``cell_ids`` is aligned on the cells of ``constants``;
        an array must follow their order.
    valid : pandas.Series of bool, optional
        True where the tag is still on the seabed. Other samples are ignored.
    freq : str or None, default "1h"
        Averaging period of the depth record and of the predicted tide at the same
        sample times. Each mean is attributed to the mean time of its samples.
        None: use the samples as they are.
    time_step : str or None, default "1D"
        Output steps, made as the HMM makes them for ``hmm_time_step=time_step``
        (``time_label="start"``): the regular steps ``[t, t + time_step)`` from
        00:00, label = start, covering the record. Also the window of the likelihood
        unless ``window`` is given. None: one window for the whole record. Ignored
        when ``steps`` is given.
    window : str, optional
        Length of the window of each step (a pandas offset such as ``"25h"``),
        separate from ``time_step``. Default None: the window is the step,
        ``[start, end)``. With a ``window``
        the likelihood of each output step is computed from the samples in
        ``[c - window/2, c + window/2)``, ``c`` the centre of the step, so hourly steps
        can have a 25 h window (each step then has about 25 depth means instead of
        1, below ``min_samples``). Windows of neighbouring steps overlap. ``n_eff``
        coverage (``full_window``) uses the window length; ``n_samples``,
        ``tide_found``, ``no_tide_rms`` and ``best_rms`` are those of the window of the
        step. Needs ``time_step`` or ``steps``.
    overlap : {"temper", "none"}, default "temper"
        Only with a ``window`` longer than the step. Overlapping windows use each
        sample in about ``window / step`` steps, and the product of the steps over
        counts the evidence. ``"temper"`` multiplies the log-likelihood of each step
        by ``step / window``, so that each sample counts once in total, on average
        (``log_likelihood`` and ``pdf`` are the tempered ones; the default is to be
        confirmed by the maintainer). ``"none"``: no scaling. A window not longer
        than the step is never tempered.
    steps : xarray.Dataset, optional
        The HMM steps (:func:`pangeo_fish.time_steps.hmm_time_steps`, or
        :func:`pangeo_fish.time_steps.steps_from_dataset` of a run). The output
        ``time`` is then exactly the HMM time labels (all the steps, also those
        without samples, which get a uniform pdf) and the window is centred on the
        centre ``start + (end - start) / 2`` of the half-open step ``[start, end)``;
        without ``window``, the window is the step itself, ``[start, end)``. The
        windows ``time_bnds`` are carried on the output. Default None: the steps are
        made from ``time_step`` (see there), which is what the HMM does for
        ``hmm_time_step``. Earlier versions labelled the centre ``T`` of
        ``(T - time_step/2, T + time_step/2]``: their daily results are half a step
        (12 h) off the HMM steps of a model labelled by the start of its day.
    n_eff : float, optional
        Effective number of independent samples per window.
    ocean_mask : array-like of bool, optional
        Cells allowed (in addition to the cells with constants). Aligned like
        ``water_column``.
    min_samples : int, default 12
        Windows with fewer valid samples get a uniform pdf.
    detection_ratio : float, optional
        Model-based tide detection. A window has a tide when the best cell explains
        it: ``min_c rms_c < detection_ratio * no_tide_rms``, with ``no_tide_rms`` the
        RMS of the record around its window mean, ``rms_c`` the RMS of the residuals
        around their window mean (also with ``water_column``, so that a bathymetry
        bias does not hide the tide) and ``no_tide_rms >= min_tidal_signal``. Windows without a tide get a uniform pdf. This works for
        semidiurnal, mixed and diurnal regimes alike (no frequency band or amplitude
        threshold). Default: no detection, every window with enough samples is used.
    min_tidal_signal : float, default 0.05
        Minimum ``no_tide_rms`` (m) for a detection (a flat record has no tide).
    missing_cells : {"mean", "nan"}, default "mean"
        What to do with a water cell (``ocean_mask`` true) that has no usable tide
        data (no constants, or no depth with ``water_column``) at a step that carries
        evidence:

        - ``"mean"``: the cell is kept and gets the water-area-weighted mean pdf of
          the evaluated cells of that step, then the pdf is normalised again (the
          rule of the mixed-level leaves, :func:`pangeo_fish.leaf_terms.tide_term`);
        - ``"nan"``: the cell gets 0, as before (it is dropped from the product).

        Without ``ocean_mask`` the water is not known and nothing is filled.
    wet_fraction : array-like or xarray.DataArray, optional
        Wet fraction of the cells, the weight of the mean (cells of one level have
        the same area). Default: the variable ``wet_fraction`` of ``constants`` if
        any, else 1 per water cell.

    Returns
    -------
    xarray.Dataset
        ``pdf`` (time, cells), normalised over the allowed cells (and the filled
        cells with ``missing_cells="mean"``; ``n_filled_cells`` counts them per
        step), ``log_likelihood``,
        ``rms`` (residual RMS, m, including the depth offset when ``water_column`` is
        given), ``n_samples``, ``no_tide_rms``, ``best_rms`` (smallest RMS of the
        demeaned residuals over the allowed cells, the detection statistic) and
        ``tide_found`` (time, 1 when the window is used as evidence, else 0), with
        ``cell_ids`` and its grid attributes. ``time`` is the start of each step (the
        HMM label; ``time_bnds`` gives the windows). Windows without valid samples
        (e.g. ``valid`` all False) get a uniform pdf.

    Raises
    ------
    ValueError
        If the depth record is empty or no cell has finite constants and passes
        the supplied masks.
    """
    _check_missing_cells(missing_cells)
    series = _as_series(depth).dropna()
    if series.empty:
        raise ValueError("the depth record has no samples")
    # the steps cover the record, valid or not; the last mean sits before the last
    # sample (bins are closed on the right: a sample at 00:00 is in the hour before)
    means = _bin_average(series, freq).index
    record_start, record_end = series.index.min(), means.max()
    if valid is not None:
        valid = _as_series(valid).reindex(series.index).fillna(0).astype(bool)
        series = series[valid]
    hourly = _bin_average(series, freq)

    if constants["tide_real"].chunks is None:
        # not Dask-backed (e.g. lazy Zarr): read once, not once per window
        constants = constants.load()
    allowed = (
        (np.isfinite(constants["tide_real"]) & np.isfinite(constants["tide_imag"]))
        .all(CONSTITUENT_DIM)
        .values
    )
    water = None
    if ocean_mask is not None:
        water = _per_cell(ocean_mask, constants, "ocean_mask", bool)
        allowed &= water
    if water_column is not None:
        wc = _per_cell(water_column, constants, "water_column", float)
        allowed &= np.isfinite(wc)
    if not allowed.any():
        raise ValueError("no eligible cells with finite tide constants")

    _check_overlap(overlap)
    window_ns = _window_ns(window)
    steps_given = steps is not None
    positions = hourly.index.as_unit("ns").asi8
    if time_step is None and steps is None and window is None:
        # one window for the whole record
        starts = pd.DatetimeIndex([record_start.floor("D")])
        first_in, last_in = np.array([0]), np.array([len(hourly)])
        window_len = None
        temper = np.ones(1)
    else:
        steps, starts, step_a, step_b = _output_steps(
            steps, time_step, record_start, record_end
        )
        win_a, win_b = _window_bounds(step_a, step_b, window_ns)
        first_in = np.searchsorted(positions, win_a, side="left")
        last_in = np.searchsorted(positions, win_b, side="left")
        window_len = win_b - win_a
        temper = _tempering(step_a, step_b, win_a, win_b, overlap)
    if window_len is not None and freq is not None:
        # integer nanoseconds: no timedelta division (NumPy generic-unit deprecation)
        full_window = window_len / int(_step_ns(freq).astype(np.int64))
    else:
        full_window = None

    n_win = len(starts)
    allowed = xr.DataArray(allowed, dims=CELL_DIM)
    n_samples = last_in - first_in
    no_tide_rms = np.full(n_win, np.nan)
    eligible_windows = np.flatnonzero(n_samples >= max(min_samples, 1))
    windows = []
    plan = {"n_win": n_win, "sigma": sigma, "windows": windows}
    if eligible_windows.size:
        basis = _bin_nodal_basis(
            series, hourly, freq, constants[CONSTITUENT_DIM].values
        )
        plan["fcos"] = basis["fcos"].transpose("time", CONSTITUENT_DIM).values
        plan["fsin"] = basis["fsin"].transpose("time", CONSTITUENT_DIM).values
    for w in eligible_windows:
        i0, i1 = int(first_in[w]), int(last_in[w])
        sel = hourly.iloc[i0:i1]
        no_tide_rms[w] = float(np.sqrt(((sel - sel.mean()) ** 2).mean()))
        if n_eff is None:
            n = len(sel)
        elif full_window is None:
            n = n_eff
        else:
            fw = full_window if np.ndim(full_window) == 0 else full_window[w]
            n = n_eff * min(1.0, len(sel) / fw)
        windows.append((int(w), i0, i1, sel.values, n, float(temper[w])))

    # one task per cell chunk: all the windows are computed inside the block
    blocks = _constants_blocks(constants)
    if water_column is not None:
        blocks += (wc,)
    stacked = _cell_blocks(
        partial(_still_kernel, plan=plan),
        [(a, "kc") for a in blocks[:2]] + [(a, "c") for a in blocks[2:]],
        (3, n_win),
        _cell_chunks_of(constants),
    )
    loglik = _tide_windows_array(stacked[0], starts, constants)
    rms = _tide_windows_array(stacked[1], starts, constants)
    shape_rms = _tide_windows_array(stacked[2], starts, constants)
    best_rms = shape_rms.where(allowed & np.isfinite(shape_rms)).min(CELL_DIM)
    no_tide_rms = xr.DataArray(no_tide_rms, dims="time", coords={"time": starts.values})
    used = np.isfinite(best_rms)
    if detection_ratio is not None:
        used = (
            used
            & (best_rms < detection_ratio * no_tide_rms)
            & (no_tide_rms >= min_tidal_signal)
        )
    used_pdf = used & (allowed & np.isfinite(loglik)).any(CELL_DIM)

    pdf = _normalize_tide_windows(loglik, allowed, used_pdf)
    fill = missing_cells == "mean" and water is not None
    if fill:
        water = xr.DataArray(water, dims=CELL_DIM)
        pdf, n_filled = _fill_missing_water(
            pdf,
            water,
            allowed & np.isfinite(loglik),
            used_pdf,
            _water_weight(constants, wet_fraction),
        )
    ds = xr.Dataset(
        {
            "pdf": pdf,
            "log_likelihood": loglik,
            "rms": rms.assign_attrs(units="m"),
            "n_samples": ("time", n_samples),
            "no_tide_rms": no_tide_rms,
            "best_rms": best_rms,
            "tide_found": used.astype(int),
            "ocean_mask": water if fill else allowed,
            **({"n_filled_cells": n_filled.astype(int)} if fill else {}),
        },
        coords={
            "time": starts.values,
            _id_name(constants): constants[_id_name(constants)],
        },
        attrs={
            "sigma_m": float(sigma),
            "n_eff": "n_samples" if n_eff is None else float(n_eff),
            "missing_cells": missing_cells,
            "depth_reference": "water_column" if water_column is not None else "mean",
            "freq": freq,
            "time_step": (
                "steps"
                if steps_given
                else "segment" if time_step is None else time_step
            ),
            "window": "step" if window is None else str(window),
            "overlap": (
                "temper" if (temper < 1).any() and overlap == "temper" else "none"
            ),
            "detection_ratio": (
                "none" if detection_ratio is None else float(detection_ratio)
            ),
        },
    )
    ds = _split_steps(ds)
    if steps is not None:
        ds = carry_time_bounds(steps, ds)
    return ds


# ----------------------------------------------------------------------------
# swimming fish: harmonic constants of the depth over several days (#418)
# ----------------------------------------------------------------------------

HARMONIC_ERRORS = ("bootstrap", "ar1")


def _fit_errors(design, values, coef, errors, block, n_boot, seed, omega):
    """Covariance of the least-squares coefficients.

    ``"ar1"``: the least-squares covariance (residual variance with ``n - p``
    degrees of freedom) with each coefficient scaled by the AR(1) noise spectrum at
    its frequency relative to white noise, ``(1 - r^2) / (1 + r^2 - 2 r cos(omega))``
    (``r`` the lag-1 correlation of the residuals, ``omega`` the frequency of the
    column in radians per sample, 0 for the mean). ``"bootstrap"``: moving-block
    bootstrap of the residuals (``block`` samples per block, ``n_boot``
    resamples). Returns ``(cov, r)``.
    """
    resid = values - design @ coef
    n, p = design.shape
    r1 = float(np.corrcoef(resid[:-1], resid[1:])[0, 1]) if n > 2 else 0.0
    r1 = 0.0 if not np.isfinite(r1) else min(max(r1, 0.0), 0.99)
    if errors == "ar1":
        xtx = np.linalg.pinv(design.T @ design)
        s2 = float(resid @ resid) / max(n - p, 1)
        factor = (1 - r1**2) / (1 + r1**2 - 2 * r1 * np.cos(np.asarray(omega)))
        return xtx * s2 * np.sqrt(np.outer(factor, factor)), r1
    rng = np.random.default_rng(seed)
    block = int(min(max(block, 1), n))
    n_blocks = int(np.ceil(n / block))
    fitted = design @ coef
    pinv = np.linalg.pinv(design)
    boots = np.empty((n_boot, len(coef)))
    for i in range(n_boot):
        starts = rng.integers(0, n - block + 1, n_blocks)
        rb = np.concatenate([resid[s : s + block] for s in starts])[:n]
        boots[i] = pinv @ (fitted + rb)
    return np.cov(boots, rowvar=False), r1


def _check_errors(errors, n_boot=None):
    if errors not in HARMONIC_ERRORS:
        raise ValueError(f"errors must be one of {HARMONIC_ERRORS}, got {errors!r}")
    if errors == "bootstrap" and n_boot is not None and n_boot < 2:
        raise ValueError(f"n_boot must be at least 2, got {n_boot}")


def _column_omega(constituents, step_hours):
    """Frequency (radians per sample) of each design column: mean, cosines, sines."""
    omega = _frequencies_rad_per_hour(constituents) * step_hours
    return np.concatenate([[0.0], omega, omega])


def _n_steps(length, freq):
    """Whole number (at least 1) of ``freq`` steps in ``length`` (integer nanoseconds)."""
    ns = int(_step_ns(length).astype(np.int64))
    return max(1, int(round(ns / int(_step_ns(freq).astype(np.int64)))))


def _check_rayleigh(constituents, hours):
    omega = _frequencies_rad_per_hour(constituents)
    for i in range(len(omega)):
        for j in range(i + 1, len(omega)):
            if abs(omega[i] - omega[j]) * hours < 2 * np.pi:
                raise ValueError(
                    f"{constituents[i]} and {constituents[j]} cannot be separated"
                    f" with {hours / 24:.1f} days of data (Rayleigh criterion)"
                )


def _harmonic_kernel(real, imag, *, plan):
    """Log-likelihood of all windows on one block of cells (see harmonic_tide_likelihood)."""
    out = np.full((plan["n_win"], real.shape[1]), np.nan)
    stacked = np.concatenate([real, imag], axis=0)  # (2K, cells)
    for w, op, tag, var, temper in plan["windows"]:
        fitted = op @ stacked  # (2, cells): the cell's tide fitted like the tag
        c = fitted[0] + 1j * fitted[1]
        power = np.abs(c) ** 2
        with np.errstate(invalid="ignore", divide="ignore"):
            gain = np.where(power > 0, (tag * np.conj(c)).real / power, 0.0)
        gain = np.clip(gain, 0.0, plan["max_gain"])
        misfit = np.abs(tag - gain * c) ** 2
        out[w] = -0.5 * misfit / var * temper
    return out


def harmonic_tide_likelihood(
    depth,
    constants,
    *,
    window="5D",
    time_step="1h",
    steps=None,
    overlap="temper",
    constituents=("M2", "K1", "M4"),
    target="M2",
    freq="1h",
    valid=None,
    min_coverage=0.8,
    errors="bootstrap",
    block="24h",
    n_boot=200,
    seed=0,
    min_snr=3.0,
    model_phase_sd=5.0,
    max_gain=None,
    ocean_mask=None,
    missing_cells="mean",
    wet_fraction=None,
):
    """Tidal likelihood of a swimming fish from multi-day harmonic constants of its depth.

    For a fish that moves up and down, the tide is hidden in the depth of one day but
    shows over several days (pangeo-fish#418). In each window (``window`` long,
    centred on each output step) the depth averaged over ``freq`` is fitted with
    ``constituents`` (least squares of :func:`harmonic_analysis`, Greenwich phases).
    The complex constant ``T`` of ``target`` and its standard error ``s`` (``errors``)
    are compared with the tide of each cell **fitted the same way on the same
    window**: the cell's predicted tide (all the constituents of ``constants``) goes
    through the same least squares, a linear map of its constants. Constituents that
    the window cannot separate from ``target`` (S2 from M2 below 14.8 days) are then
    aliased in the tag and in the cells alike, and do not bias the comparison.

    The fish can damp the tide (it does not follow the bottom all the time) or add
    to it (vertical moves locked to the tide), so the cell's constant ``C`` is scaled
    by an unknown gain ``g >= 0`` (``g <= max_gain`` when given), set to its best
    value::

        log L_c = -0.5 * min_g |T - g C_c|^2 / v * tempering,
        v = s^2 + (|T| * model_phase_sd)^2

    With the gain free (``max_gain=None``) this is a likelihood of the phase only:
    any cell with some tide can match the amplitude, and only a cell with no tide at
    all (``C = 0``) gets the full ``|T|^2``. ``max_gain`` is the only amplitude
    constraint; set it where cells with very little tide (near an amphidromic point,
    far up a river) must not match a large tag signal.

    A window is evidence only if ``|T| / s >= min_snr``; other windows, and windows
    with less than ``min_coverage`` of their samples, get a uniform pdf.

    Parameters
    ----------
    depth : pandas.Series or xarray.DataArray
        Pressure depth of the tag (m, positive down) indexed by time (UTC).
    constants : xarray.Dataset
        Harmonic constants on the HMM cells (or leaves); all their constituents are
        used for the prediction. Dask-backed constants give a lazy result, one task
        per cell chunk.
    window : str, default "5D"
        Length of the window of each step, centred on the centre of the step.
    time_step, steps, overlap
        Output steps and tempering, as in :func:`still_tag_tide_likelihood`
        (``time_step`` default ``"1h"``, the hourly HMM). Overlapping windows are
        tempered by ``step / window`` with ``overlap="temper"``.
    constituents : sequence of str, default ("M2", "K1", "M4")
        Constituents fitted in each window. They must be separable over ``window``
        (Rayleigh criterion), else ``ValueError``.
    target : str, default "M2"
        The constituent compared.
    freq : str, default "1h"
        Averaging period of the depth (and of the basis), as in
        :func:`harmonic_analysis`.
    valid : pandas.Series of bool, optional
        True where the fish is alive and swimming; other samples are ignored.
    min_coverage : float, default 0.8
        Minimum share of the ``freq`` means of a full window.
    errors : {"bootstrap", "ar1"}, default "bootstrap"
        Standard error of ``T``: moving-block bootstrap of the residuals (``block``
        long blocks, ``n_boot`` resamples, ``seed``; ``n_boot`` at least 2), or
        least squares with AR(1) noise (its spectrum at each constituent frequency;
        the lag-1 correlation is taken over the ``freq`` means as they come, across
        gaps left by ``valid``).
    min_snr : float, default 3.0
        Detection threshold on ``|T| / s``. Lower thresholds let noise windows
        through with an arbitrary phase.
    model_phase_sd : float, default 5.0
        Error of the tide constants, as a phase (degrees): FES2022b against tide
        gauges of the North Sea coast is within a few degrees.
    max_gain : float, optional
        Upper bound of the gain (1: the fish can only damp the tide). Default: no
        bound (a fish moving with the tide can show more than the tide).
    ocean_mask, missing_cells, wet_fraction
        As in :func:`still_tag_tide_likelihood`.

    Returns
    -------
    xarray.Dataset
        ``pdf`` and ``log_likelihood`` (time, cells), ``tag_amplitude`` (m),
        ``tag_phase`` (degrees), ``phase_standard_error`` (degrees), ``snr``,
        ``n_samples`` and ``tide_found`` (time), with the windows ``time_bnds`` when
        ``steps`` are given.
    """
    _check_missing_cells(missing_cells)
    _check_overlap(overlap)
    _check_errors(errors, n_boot)
    constituents = list(constituents)
    if target not in constituents:
        raise ValueError(f"target {target!r} is not among the constituents")
    series = _as_series(depth).dropna()
    if series.empty:
        raise ValueError("the depth record has no samples")
    means = _bin_average(series, freq).index
    record_start, record_end = series.index.min(), means.max()
    if valid is not None:
        valid = _as_series(valid).reindex(series.index).fillna(0).astype(bool)
        series = series[valid]
    hourly = _bin_average(series, freq)

    if constants["tide_real"].chunks is None:
        constants = constants.load()
    allowed = (
        (np.isfinite(constants["tide_real"]) & np.isfinite(constants["tide_imag"]))
        .all(CONSTITUENT_DIM)
        .values
    )
    water = None
    if ocean_mask is not None:
        water = _per_cell(ocean_mask, constants, "ocean_mask", bool)
        allowed &= water
    if not allowed.any():
        raise ValueError("no eligible cells with finite tide constants")

    window_ns = _window_ns(window)
    _check_rayleigh(constituents, window_ns / 3.6e12)
    steps_given = steps is not None
    steps, starts, step_a, step_b = _output_steps(
        steps, time_step, record_start, record_end
    )
    win_a, win_b = _window_bounds(step_a, step_b, window_ns)
    positions = hourly.index.as_unit("ns").asi8
    first_in = np.searchsorted(positions, win_a, side="left")
    last_in = np.searchsorted(positions, win_b, side="left")
    temper = _tempering(step_a, step_b, win_a, win_b, overlap)
    full = window_ns / int(_step_ns(freq).astype(np.int64))
    block_n = _n_steps(block, freq)
    n_win = len(starts)
    n_samples = last_in - first_in
    n_c = len(constituents)
    eligible = np.flatnonzero(n_samples >= max(min_coverage * full, 2 * n_c + 2))

    model_names = [str(c) for c in constants[CONSTITUENT_DIM].values]
    if eligible.size:  # else no sample is left (valid all False): uniform pdf
        fit_basis = _bin_nodal_basis(series, hourly, freq, constituents)
        fit_cos = fit_basis["fcos"].transpose("time", CONSTITUENT_DIM).values
        fit_sin = fit_basis["fsin"].transpose("time", CONSTITUENT_DIM).values
        cell_basis = _bin_nodal_basis(series, hourly, freq, model_names)
        cell_cos = cell_basis["fcos"].transpose("time", CONSTITUENT_DIM).values
        cell_sin = cell_basis["fsin"].transpose("time", CONSTITUENT_DIM).values
    omega = _column_omega(constituents, int(_step_ns(freq).astype(np.int64)) / 3.6e12)
    j = constituents.index(target)
    amp = np.full(n_win, np.nan)
    pha = np.full(n_win, np.nan)
    pse = np.full(n_win, np.nan)
    snr = np.full(n_win, np.nan)
    used = np.zeros(n_win, bool)
    windows = []
    phase_sd = np.radians(model_phase_sd)
    for w in eligible:
        i0, i1 = int(first_in[w]), int(last_in[w])
        y = hourly.values[i0:i1]
        design = np.column_stack([np.ones(i1 - i0), fit_cos[i0:i1], fit_sin[i0:i1]])
        coef, *_ = np.linalg.lstsq(design, y, rcond=None)
        cov, _ = _fit_errors(
            design, y, coef, errors, block_n, n_boot, seed + int(w), omega
        )
        tag = coef[1 + j] + 1j * coef[1 + n_c + j]
        se = float(np.sqrt(0.5 * (cov[1 + j, 1 + j] + cov[1 + n_c + j, 1 + n_c + j])))
        amp[w], pha[w] = abs(tag), np.degrees(np.angle(tag)) % 360
        pse[w] = np.degrees(np.arctan2(se, abs(tag)))
        snr[w] = abs(tag) / se if se > 0 else np.inf
        if not snr[w] >= min_snr:  # a NaN standard error is not evidence
            continue
        rows = np.linalg.pinv(design)[[1 + j, 1 + n_c + j]]  # (2, samples)
        op = np.concatenate([rows @ cell_cos[i0:i1], rows @ cell_sin[i0:i1]], axis=1)
        var = se**2 + (abs(tag) * phase_sd) ** 2
        windows.append((int(w), op, tag, var, float(temper[w])))
        used[w] = True

    plan = {
        "n_win": n_win,
        "windows": windows,
        "max_gain": np.inf if max_gain is None else float(max_gain),
    }
    loglik = _tide_windows_array(
        _cell_blocks(
            partial(_harmonic_kernel, plan=plan),
            [(a, "kc") for a in _constants_blocks(constants)],
            (n_win,),
            _cell_chunks_of(constants),
        ),
        starts,
        constants,
    )
    allowed = xr.DataArray(allowed, dims=CELL_DIM)
    used = xr.DataArray(used, dims="time", coords={"time": starts.values})
    used_pdf = used & (allowed & np.isfinite(loglik)).any(CELL_DIM)
    pdf = _normalize_tide_windows(loglik, allowed, used_pdf)
    fill = missing_cells == "mean" and water is not None
    if fill:
        water = xr.DataArray(water, dims=CELL_DIM)
        pdf, n_filled = _fill_missing_water(
            pdf,
            water,
            allowed & np.isfinite(loglik),
            used_pdf,
            _water_weight(constants, wet_fraction),
        )
    ds = xr.Dataset(
        {
            "pdf": pdf,
            "log_likelihood": loglik,
            "tag_amplitude": ("time", amp, {"units": "m"}),
            "tag_phase": ("time", pha, {"units": "degree"}),
            "phase_standard_error": ("time", pse, {"units": "degree"}),
            "snr": ("time", snr),
            "n_samples": ("time", n_samples),
            "tide_found": used_pdf.astype(int),
            "ocean_mask": water if fill else allowed,
            **({"n_filled_cells": n_filled.astype(int)} if fill else {}),
        },
        coords={
            "time": starts.values,
            _id_name(constants): constants[_id_name(constants)],
        },
        attrs={
            "method": "harmonic",
            "window": str(window),
            "constituents": ",".join(constituents),
            "target": target,
            "errors": errors,
            "min_snr": float(min_snr),
            "model_phase_sd_deg": float(model_phase_sd),
            "max_gain": "none" if max_gain is None else float(max_gain),
            "missing_cells": missing_cells,
            "freq": freq,
            "time_step": "steps" if steps_given else time_step,
            "overlap": (
                "temper" if (temper < 1).any() and overlap == "temper" else "none"
            ),
            "phase_convention": PHASE_CONVENTION,
        },
    )
    ds = _split_steps(ds)
    if steps is not None:
        ds = carry_time_bounds(steps, ds)
    return ds


# ----------------------------------------------------------------------------
# Pedersen et al. (2008) tide likelihood (port of the DTU / HMM geolocation MATLAB)
# ----------------------------------------------------------------------------

PEDERSEN_REFERENCE = (
    "Pedersen, M. W., Righton, D., Thygesen, U. H., Andersen, K. H. and Madsen, H."
    " (2008). Geolocation of North Sea cod (Gadus morhua) using hidden Markov models"
    " and behavioural switching. Can. J. Fish. Aquat. Sci. 65, 2367-2377,"
    " doi:10.1139/f08-144"
)
PEDERSEN_MATLAB_SOURCE = (
    "https://raw.githubusercontent.com/cliu3/hmm_smast/dev/datalik/datalikelihood.m"
)
M2_PERIOD_HOURS = 12.420601  # tidebehavextr.m: p = 12.420601
_MATLAB_EPS = float(np.finfo(float).eps)  # MATLAB's ``eps``, used in the denominator


def tide_windows(
    times,
    tide_found,
    *,
    rmse=None,
    window_hours=25.0,
    time_step="1D",
    max_overlap_hours=1.0,
    step_windows=None,
):
    """Tidal windows selected from the detection flags, with their daily labels.

    ``tide_found`` is the output of :func:`pangeo_fish.tide.detect_tide`: a flag at
    the CENTRE of every window of ``window_hours`` explained by a tide. A flagged
    centre ``c`` stands for the samples in ``[c - window_hours / 2, c + window_hours / 2)``.
    The window belongs to the HMM step ``[T, T + time_step)`` that contains ``c``,
    labelled by its start ``T`` (the steps of :func:`pangeo_fish.time_steps.hmm_time_steps`
    with ``time_label="start"``); ``step_windows`` is the tuple ``(labels, a, b)``
    of other steps (``int64`` ns, from :func:`_output_steps`).

    The windows of the whole record are taken in increasing ``rmse`` (best sine fit
    first, as ``td.tideBestfit`` in the MATLAB ``tidebehavextr.m``; time order when
    ``rmse`` is None, and for equal ``rmse``). A window is skipped when its label
    already has one, or when it would share more than ``max_overlap_hours`` with a
    window already taken, in any label (centres closer than
    ``window_hours - max_overlap_hours``). The likelihood uses a correlated
    covariance, so samples counted in two days would overstate the evidence. With
    the default 25 h windows, daily labels and 1 h, consecutive days can each have a
    window (centres 24 h apart); longer windows are spread further apart, so that
    they cover several days each, and ``max_overlap_hours=0`` forbids any shared
    sample. A day can be left without a window when the best windows of its
    neighbours are close to it.

    Pass only the flags of windows with enough samples (see
    :func:`pedersen_tide_likelihood`): a selected window that is dropped later
    would leave its day empty although another candidate was usable.

    The MATLAB toolbox takes, per calendar day, the best of the 10 h windows that
    start that day, without checking overlaps with the next day (at most 10 h with
    its windows); with 25 h windows that check is needed.

    Returns
    -------
    pandas.DataFrame
        One row per window, in time order: ``centre`` (Timestamp), ``label``
        (Timestamp), ``rmse`` (NaN when unknown).
    """
    import bisect

    flags = _as_series(tide_found).fillna(0).astype(bool)
    centres = flags.index[flags.values]
    err = np.full(len(centres), np.nan)
    if rmse is not None:
        err = _as_series(rmse).reindex(centres).values
    if step_windows is None:
        labels = centres.floor(time_step) if len(centres) else centres
    else:
        names, edge_a, edge_b = step_windows
        k = np.searchsorted(edge_a, centres.as_unit("ns").asi8, side="right") - 1
        k = np.where(
            (k >= 0) & (centres.as_unit("ns").asi8 < edge_b[np.maximum(k, 0)]), k, -1
        )
        labels = pd.DatetimeIndex([names[i] if i >= 0 else pd.NaT for i in k])
    if max_overlap_hours < 0:
        raise ValueError("max_overlap_hours must be >= 0")
    separation = max(float(window_hours) - float(max_overlap_hours), 0.0)
    separation = int(_hours_ns(separation).astype(np.int64))
    positions = centres.as_unit("ns").asi8
    order = np.lexsort((positions, np.where(np.isnan(err), np.inf, err)))
    taken_positions = []  # sorted
    taken_labels = set()
    taken = []
    for i in order:
        if pd.isna(labels[i]) or labels[i] in taken_labels:
            continue
        k = bisect.bisect_left(taken_positions, positions[i])
        neighbours = taken_positions[max(k - 1, 0) : k + 1]
        if any(abs(positions[i] - q) < separation for q in neighbours):
            continue
        taken_positions.insert(k, positions[i])
        taken_labels.add(labels[i])
        taken.append(i)
    rows = [(centres[i], labels[i], err[i]) for i in sorted(taken)]
    return pd.DataFrame(rows, columns=["centre", "label", "rmse"])


def _step_windows(
    flags,
    rmse,
    step_a,
    step_b,
    labels,
    window_hours,
    expected,
    min_fraction,
    index,
    freq,
):
    """One candidate window per flagged step (per-step mode of Pedersen's likelihood).

    Flags matching a step label are assigned to that step. Other flags are assigned
    to the step whose ``[a, b)`` contains their time. Each window is centred on
    the centre of the step. Steps whose window has fewer than ``max(2, min_fraction * expected)``
    samples (or bins) are dropped. Same columns as :func:`tide_windows`.
    """
    times = flags.index.as_unit("ns").asi8
    k = np.searchsorted(step_a, times, side="right") - 1
    k = np.where((k >= 0) & (times < step_b[np.maximum(k, 0)]), k, -1)
    exact = labels.get_indexer(flags.index)
    k = np.where(exact >= 0, exact, k)
    inside = k >= 0
    err = np.full(len(flags), np.nan)
    if rmse is not None and len(flags):
        err = _as_series(rmse).reindex(flags.index).values
    steps_flagged = np.unique(k[inside])
    centre = step_a + (step_b - step_a) // 2
    counts = _window_counts(
        index,
        pd.DatetimeIndex(centre[steps_flagged].astype("datetime64[ns]")),
        window_hours,
        freq,
    )
    rows = []
    for j, i in enumerate(steps_flagged):
        if counts[j] < max(2, min_fraction * expected):
            continue
        vals = err[inside & (k == i)]
        vals = vals[np.isfinite(vals)]
        rows.append(
            (
                pd.Timestamp(int(centre[i])),
                labels[i],
                float(vals.mean()) if vals.size else np.nan,
            )
        )
    return pd.DataFrame(rows, columns=["centre", "label", "rmse"])


def _window_counts(index, centres, window_hours, freq=None):
    """Samples (or non-empty ``freq`` bins) of ``index`` in each window around ``centres``.

    A window is ``[c - window_hours / 2, c + window_hours / 2)``, as in
    :func:`pedersen_tide_likelihood`; bins are closed on the right, as in
    :func:`_bin_average`.
    """
    positions = index.as_unit("ns").asi8
    half = int(_hours_ns(window_hours).astype(np.int64)) // 2
    c = pd.DatetimeIndex(centres).as_unit("ns").asi8
    lo = np.searchsorted(positions, c - half, side="left")
    hi = np.searchsorted(positions, c + half, side="left")
    if freq is None:
        return hi - lo
    bins = index.ceil(freq).as_unit("ns").asi8
    new = np.r_[0, np.cumsum(bins[1:] != bins[:-1])]  # bin number of each sample
    last = new[np.maximum(hi - 1, 0)]
    return np.where(hi > lo, last - new[np.minimum(lo, len(new) - 1)] + 1, 0)


def pedersen_covariance(
    hours,
    *,
    white_noise_sd=0.2,
    epsilon=0.4,
    ar_decay_hours=40 * 10 / 60,
    ar_level=0.05,
    tidal_roughness_sd=0.0,
    depth_offset_sd=10.0,
    tidal_period_hours=M2_PERIOD_HOURS,
):
    """Covariance (m^2) of the depth record about its prediction, for one window.

    With ``tau = |t_i - t_j|`` (hours) between samples ``i`` and ``j``::

        S_ij = E^2 delta_ij                                  (white noise, sensor)
             + epsilon^2 lambda^(tau / dt_ref)               (AR(1): tide model error)
             + sigma_e^2 cos(2 pi tau / T_M2)                (tidal roughness)
             + sigma_eta^2                                   (constant: offset of the depth)

    The MATLAB ``datalikparam.m`` uses ``E = 0.2`` m, ``lambda = 0.05^(1/40)`` per
    10 min sample (the correlation falls to 0.05 after 40 samples, 6.67 h),
    ``epsilon`` = the rmse of the sine fit of the window (or 0.4 m when constant) and
    ``s_eta_tid = 10^2`` m^2 for the "fast" type, which has no cell-dependent term;
    the cell-dependent tidal roughness ``s_e`` and bathymetric roughness of the
    "full" type are not used here (``tidal_roughness_sd`` is a cell-independent
    optional replacement, 0 by default). The decay is written in hours, so it does
    not depend on the sampling interval.

    Returns
    -------
    numpy.ndarray
        Symmetric positive definite matrix ``(n, n)``.
    """
    hours = np.asarray(hours, dtype=float)
    tau = np.abs(hours[:, None] - hours[None, :])
    lam_rate = np.log(ar_level) / ar_decay_hours  # lambda^(tau) = exp(rate * tau)
    cov = white_noise_sd**2 * np.eye(len(hours))
    cov += epsilon**2 * np.exp(lam_rate * tau)
    if tidal_roughness_sd:
        cov += tidal_roughness_sd**2 * np.cos(2 * np.pi * tau / tidal_period_hours)
    cov += depth_offset_sd**2
    return cov


def _pedersen_cholesky(hours, **kwargs):
    from scipy.linalg import cholesky

    return cholesky(pedersen_covariance(hours, **kwargs), lower=True)


def _log_gaussian_columns(resid, chol):
    """Evaluate cell columns with a common Cholesky factor (sample axis last)."""
    from scipy.linalg import solve_triangular

    z = solve_triangular(chol, resid.T, lower=True)
    n = chol.shape[0]
    logdet = 2.0 * np.log(np.diag(chol)).sum()
    return -0.5 * ((z**2).sum(axis=0) + logdet + n * np.log(2 * np.pi))


def _bathymetry_only_loglik(d_max, eta, water_column, bathy_sd, z_off_bottom):
    """Log of ``normcdf(mindepth; mu, s) / (eps + normcdf(0; mu, s))`` (MATLAB)."""
    from scipy.special import log_ndtr, ndtr

    mu = water_column + eta
    num = log_ndtr((mu - d_max) / bathy_sd)
    den = np.log(_MATLAB_EPS + ndtr(mu / bathy_sd))
    out = num - den
    if z_off_bottom > 0:
        with np.errstate(divide="ignore"):
            tide2 = 1.0 - np.exp(log_ndtr((mu - z_off_bottom - d_max) / bathy_sd) - den)
            out = out + np.log(np.clip(tide2, 0.0, None))
    return out


def pedersen_tide_likelihood(
    depth,
    constants,
    water_column,
    *,
    tide_found,
    rmse=None,
    window_hours=25.0,
    time_step="1D",
    window=None,
    overlap="temper",
    steps=None,
    tide_found_at="auto",
    freq=None,
    white_noise_sd=0.2,
    epsilon=0.4,
    ar_decay_hours=40 * 10 / 60,
    ar_level=0.05,
    tidal_roughness_sd=0.0,
    depth_offset_sd=10.0,
    bathy_variance=20.0,
    z_off_bottom=0.0,
    non_tidal="uniform",
    min_fraction=0.8,
    max_overlap_hours=1.0,
    ocean_mask=None,
    modulations=None,
    missing_cells="mean",
    wet_fraction=None,
):
    r"""Tidal likelihood of Pedersen et al. (2008) for a tag on the seabed, on HEALPix cells.

    Port of the "DTU" tide likelihood of the HMM geolocation toolbox (Pedersen et
    al. 2008, Can. J. Fish. Aquat. Sci. 65:2367, doi:10.1139/f08-144), kept as
    commented-out code in ``datalik/datalikelihood.m`` (ver. 0.52, 21/10/2008) of
    https://github.com/cliu3/hmm_smast, with the variances of ``datalikparam.m``.

    **Tidal window.** For every window of ``window_hours`` flagged in ``tide_found``
    (:func:`tide_windows`), the depth samples ``y`` (m, positive down) are one draw of
    a Gaussian vector around the depth predicted at cell ``c``::

        mu_c(t) = D_c + eta_c(t),   eta_c(t) = sum_k f_k(t) A_k,c cos(V_k(t) + u_k(t) - G_k,c)
        log L_c = log N(y; mu_c, S)

    ``D_c`` is the mean water depth (m, positive down, referenced to mean sea level)
    and ``eta_c`` the tide elevation (positive up) from the harmonic constants of the
    cell with the nodal corrections of pyfes. In the MATLAB (depth negative up) this
    is ``mu = -sum(f A cos(w t + G - phase)) + db.depth``. ``S`` is the covariance of
    :func:`pedersen_covariance` and does not depend on the cell: one Cholesky factor
    per window serves all cells, and everything is computed in log space.
    A daily label ``T`` (the start of the HMM step ``[T, T + 1 day)``) uses at most
    one window, the best fit among those whose centre lies in ``[T, T + 1 day)``
    (see :func:`tide_windows`). With
    ``window`` (per-step mode) every flagged step has its own window instead, see
    below.

    **Days without a tidal window.** By default (``non_tidal="uniform"``) the pdf
    is uniform: the bathymetry is already in the total emission (``pdf_bathy``) and
    must not count twice. ``non_tidal="bathymetry"`` reproduces the MATLAB, where
    the tide likelihood also carries the bathymetry: the bathymetry-only form
    ``normcdf(d_max; mu, s) / (eps + normcdf(0; mu, s))``, in the MATLAB's depth
    convention, i.e. ``P(Y >= d_max) / P(Y >= 0)`` with ``Y ~ N(D_c + eta_c(t*),
    bathy_variance)``, ``d_max`` the deepest sample of the label and ``t*`` its time.
    With ``z_off_bottom > 0`` the likelihood is also multiplied by
    ``1 - P(Y >= d_max + z_off_bottom) / (eps + P(Y >= 0))`` (the fish is at most
    ``z_off_bottom`` m above the seabed). Cells shallower than the fish are almost
    impossible.

    Departures from the MATLAB (all deliberate)
    -------------------------------------------
    - HEALPix cells instead of a latitude/longitude grid; tide constants
      ``A_k exp(iG_k)`` from FES/TPXO on the cells, pyfes (Schureman) nodal
      corrections ``f``, ``V + u`` in place of ``td.f`` and ``td.G`` (the 1992-based
      argument of the original toolbox); constituents are the stored ones, no
      inference of minor constituents.
    - Only the "fast" covariance (no cell-dependent tidal roughness ``db.tidalro``
      nor bathymetric roughness inside the tidal likelihood), so that it is
      independent of the cell. ``tidal_roughness_sd`` (default 0) adds a constant
      replacement for the cosine term, with the period of M2 rather than of the first
      constituent of the database.
    - ``epsilon`` is the rmse of the window's sine fit (``td.rmse``) when ``rmse`` is
      given, else the constant 0.4 m of the comment in ``datalikparam.m``. The rmse
      comes from :func:`pangeo_fish.tide.detect_tide` (trend removed, M2 fit) and
      not from ``lssinfit.m``.
    - The AR(1) term is written with real time lags in hours, so a gap in the record
      or another sampling interval keeps the same 6.67 h memory.
    - The windows come from the sliding-window flags of ``detect_tide`` (centre
      flags; 25 h by default, ``tideFL = 10 h`` in the MATLAB defaults) and a label
      keeps at most one window, the best fit as ``td.tideBestfit``, sharing at most
      ``max_overlap_hours`` with the windows of the other labels, so that the same
      samples are not counted twice (see :func:`tide_windows`). Only windows with
      at least ``min_fraction`` of their expected samples (or hourly bins with
      ``freq``) are candidates, so a sparse window with a low rmse cannot take the
      place of a complete one.
    - The roughness ``s_eta`` of the bathymetry-only likelihood is ``bathy_variance``
      (m^2, scalar or per cell) instead of the database variable ``db.bathro``. The
      default 20 m^2 is the debug value of the MATLAB source (``s_eta = 20*ones``),
      not a calibrated value.
    - Land cells (no depth, no constants) and cells outside ``ocean_mask`` are
      excluded; the pdf is normalised over the allowed cells for every label. The
      recapture position and the behaviour classification of the toolbox are not
      part of this function.
    - No ``mvnpdf``/``gausspdf`` underflow: log-likelihoods are returned and
      normalised with a maximum shift.

    Parameters
    ----------
    depth : pandas.Series or xarray.DataArray
        Pressure depth of the tag (m, positive down), indexed by UTC time.
    constants : xarray.Dataset
        Harmonic constants on the HMM cells. With Dask-backed constants, likelihood
        fields are lazy by output window and cell chunk. The windows are evaluated in
        batches sized by the memory needed for the covariance factors. Each factor
        is computed on demand and shared by the spatial chunks of its batch.
    water_column : array-like or xarray.DataArray
        Mean water depth ``D_c`` (m, positive), same conventions as in
        :func:`still_tag_tide_likelihood` (aligned on ``cell_ids`` when a DataArray;
        referenced to mean sea level).
    tide_found : pandas.Series or xarray.DataArray
        Flags at the centre of the tidal windows (``detect_tide``), or the
        ``tide_found`` of :func:`still_tag_tide_likelihood`, labelled at the start of
        each step (see ``tide_found_at``).
    tide_found_at : {"auto", "centre", "step"}, default "auto"
        What a flag time means. ``"centre"``: the centre of a window of
        ``window_hours`` (``detect_tide``). ``"step"``: the label (start) of an HMM
        step, standing for a window centred on the centre of that step (the
        ``tide_found`` of the still-tag likelihood on the same steps, as
        :func:`pangeo_fish.tide.compute_tide_likelihoods` passes it). ``"auto"``:
        ``"step"`` when every time of ``tide_found`` is a label of the output steps,
        else ``"centre"``.
    rmse : pandas.Series or xarray.DataArray, optional
        Sine-fit rmse at the window centres (``rmse_tide`` of ``detect_tide``).
    window_hours : float, default 25
        Length of the window of one flag (``tideFL`` of ``detect_tide``).
    time_step : str, default "1D"
        Output steps, as in :func:`still_tag_tide_likelihood`: label ``T`` is the
        start of ``[T, T + time_step)``.
    window : str, optional
        **Per-step mode** (default None: off, the behaviour above). A window length
        (pandas offset such as ``"25h"``, replacing ``window_hours``): every output
        step that contains a flag of ``tide_found`` gets its own window,
        ``[c - window/2, c + window/2)`` with ``c`` the centre of the step, if it has
        enough samples (``min_fraction``). Several windows may overlap and every step
        can have one (hourly steps, 25 h windows), so ``max_overlap_hours`` is not
        used. The flag of a step is any ``tide_found`` time inside the step, e.g. the
        ``tide_found`` of :func:`still_tag_tide_likelihood` on the same steps.
        ``n_samples`` counts the samples of the window (not of the step; the
        bathymetry-only days of ``non_tidal`` use the samples of the step itself) and
        ``n_windows`` is 0 or 1.
        ``rmse`` of a step is the mean over the flagged times in it.
    overlap : {"temper", "none"}, default "temper"
        Per-step mode only, with a window longer than the step: the log-likelihood
        of each step is multiplied by ``step / window`` so that each sample counts
        once in total, on average (see :func:`still_tag_tide_likelihood`);
        ``"none"``: no scaling.
    steps : xarray.Dataset, optional
        The HMM steps (:func:`pangeo_fish.time_steps.hmm_time_steps`): the output
        ``time`` is then their labels and the windows are centred on the centre of
        the half-open steps ``[start, end)``; without ``window`` the steps also define the
        label of each tidal window (the step that contains its centre). Default: the
        steps of ``time_step``.
    freq : str or None
        Average the depth record (and the predicted tide at the same times) over
        this period first. None (default, as the MATLAB): use the samples.
    white_noise_sd, epsilon, ar_decay_hours, ar_level, tidal_roughness_sd, depth_offset_sd
        Covariance parameters, see :func:`pedersen_covariance` (``E``, ``epsilon``,
        ``lambda``, ``s_e``, ``sqrt(s_eta_tid)``).
    bathy_variance : float or array-like, default 20
        Variance (m^2) of the seabed depth for days without tide.
    z_off_bottom : float, default 0
        Maximum height of the fish above the seabed (m) for days without tide.
    non_tidal : {"uniform", "bathymetry"}, default "uniform"
        Pdf of days without a tidal window: uniform, or the MATLAB bathymetry-only
        likelihood (counts the bathymetry twice when ``pdf_bathy`` is also used).
    min_fraction : float, default 0.8
        Minimum fraction of the expected samples (bins with ``freq``) of a window
        for it to be a candidate.
    max_overlap_hours : float, default 1.0
        Maximum duration shared by the windows of two labels (see
        :func:`tide_windows`).
    ocean_mask : array-like of bool, optional
        Additional allowed cells.
    modulations : xarray.Dataset, optional
        Precomputed :func:`nodal_modulations` covering all sample times (then pyfes
        is not needed).
    missing_cells : {"mean", "nan"}, default "mean"
        Water cells (``ocean_mask`` true) without tide constants or without depth, at
        a step with evidence: ``"mean"`` keeps them with the water-area-weighted mean
        pdf of the evaluated cells of the step (pdf normalised again; the rule of the
        mixed-level leaves), ``"nan"`` gives them 0 as before. Without ``ocean_mask``
        nothing is filled.
    wet_fraction : array-like or xarray.DataArray, optional
        Weight of the mean, see :func:`still_tag_tide_likelihood`.

    Returns
    -------
    xarray.Dataset
        Same structure as :func:`still_tag_tide_likelihood`: ``pdf`` (time, cells),
        ``log_likelihood``, ``tide_found`` (1 when at least one tidal window is used),
        ``has_likelihood`` (1 when ``pdf`` carries evidence: a tidal window, or the
        bathymetry-only likelihood with ``non_tidal="bathymetry"``), ``ocean_mask``,
        plus ``n_windows`` and ``n_samples``, with ``cell_ids`` and
        its grid attributes. ``time`` is the start ``T`` of each step (the HMM label), with ``time_bnds``.
    """
    if non_tidal not in {"bathymetry", "uniform"}:
        raise ValueError("non_tidal must be 'bathymetry' or 'uniform'")
    _check_missing_cells(missing_cells)
    series = _as_series(depth).dropna()
    if series.empty:
        raise ValueError("the depth record has no samples")
    constituents = constants[CONSTITUENT_DIM].values
    n_cells = constants.sizes[CELL_DIM]

    allowed = (
        (np.isfinite(constants["tide_real"]) & np.isfinite(constants["tide_imag"]))
        .all(CONSTITUENT_DIM)
        .values
    )
    water = None
    if ocean_mask is not None:
        water = _per_cell(ocean_mask, constants, "ocean_mask", bool)
        allowed &= water
    wc = _per_cell(water_column, constants, "water_column", float)
    allowed &= np.isfinite(wc)
    if not allowed.any():
        raise ValueError("no eligible cells with finite tide constants and depth")
    bathy_var = np.broadcast_to(
        np.asarray(
            _per_cell(bathy_variance, constants, "bathy_variance", float)
            if np.ndim(bathy_variance) or isinstance(bathy_variance, xr.DataArray)
            else float(bathy_variance)
        ),
        (n_cells,),
    )
    if (bathy_var[allowed] <= 0).any():
        raise ValueError("bathy_variance must be positive")
    bathy_sd = np.sqrt(bathy_var)
    allowed_np = allowed
    allowed = xr.DataArray(allowed, dims=CELL_DIM)

    def basis_at(index):
        """Basis ``(fcos, fsin)`` (n, constituents) at the exact times of ``index``."""
        if modulations is not None:
            mod = _select_modulations(
                modulations.sel(time=pd.DatetimeIndex(index).values), constituents
            )
        else:
            mod = nodal_modulations(index.values, list(constituents))
        basis = _tidal_basis(mod).transpose("time", CONSTITUENT_DIM)
        return basis["fcos"].values, basis["fsin"].values

    # ---- labels -------------------------------------------------------------
    _check_overlap(overlap)
    per_step = window is not None
    sample_pos = series.index.as_unit("ns").asi8
    # the same steps as still_tag_tide_likelihood: they end at the last mean (a
    # sample at 00:00 is averaged with the hour before it when ``freq`` is set)
    steps_given = steps is not None
    # with ``freq`` the windows hold the means (at their mean time), like the
    # still-tag likelihood: a window never cuts a bin in two
    means = _bin_average(series, freq)
    count_index = means.index
    record_end = count_index.max()
    steps, starts, step_a, step_b = _output_steps(
        steps, time_step, series.index.min(), record_end
    )
    if tide_found_at not in ("auto", "centre", "step"):
        raise ValueError("tide_found_at must be 'auto', 'centre' or 'step'")
    flag_series = _as_series(tide_found).fillna(0).astype(bool)
    rmse_series = None if rmse is None else _as_series(rmse)
    if tide_found_at == "auto":
        tide_found_at = (
            "step"
            if len(flag_series) and starts.get_indexer(flag_series.index).min() >= 0
            else "centre"
        )
    if tide_found_at == "step":
        # a flag at the start of a step stands for the window centred on the step
        at = starts.get_indexer(flag_series.index)
        if (at < 0).any():
            raise ValueError("tide_found_at='step': times that are not step labels")
        centre_ns = (step_a + (step_b - step_a) // 2)[at]
        new_index = pd.DatetimeIndex(centre_ns.astype("datetime64[ns]"))
        if rmse_series is not None:
            rmse_series = pd.Series(
                rmse_series.reindex(flag_series.index).values, index=new_index
            )
        flag_series = pd.Series(flag_series.values, index=new_index)
    if per_step:
        window_ns = _window_ns(window)
        window_hours = window_ns / 3.6e12
        win_a, win_b = _window_bounds(step_a, step_b, window_ns)
        temper = _tempering(step_a, step_b, win_a, win_b, overlap)
    # the step of each sample: [a, b) (steps are sorted and do not overlap)
    k = np.searchsorted(step_a, sample_pos, side="right") - 1
    inside = (k >= 0) & (sample_pos < step_b[np.maximum(k, 0)])
    sample_labels = np.where(inside, k, -1)
    n_win = len(starts)

    dt_hours = float(np.median(np.diff(series.index.as_unit("ns").asi8)) / 3.6e12)
    expected = window_hours / dt_hours
    if freq is not None:
        expected = window_hours * 3600 / (_step_ns(freq) / np.timedelta64(1, "s"))
    # candidates: flagged centres whose window has enough samples (or bins)
    flags = flag_series[flag_series.values]
    rmse = rmse_series
    if not per_step:
        counts = _window_counts(count_index, flags.index, window_hours)
        flags = flags[counts >= max(2, min_fraction * expected)]
    if per_step:
        windows = _step_windows(
            flags,
            rmse,
            step_a,
            step_b,
            starts,
            window_hours,
            expected,
            min_fraction,
            count_index,
            None,
        )
    else:
        windows = tide_windows(
            series.index,
            flags,
            rmse=rmse,
            window_hours=window_hours,
            time_step=time_step,
            max_overlap_hours=max_overlap_hours,
            step_windows=(starts, step_a, step_b),
        )

    n_windows = np.zeros(n_win, dtype=int)
    step_counts = np.bincount(sample_labels[sample_labels >= 0], minlength=n_win)
    if per_step:
        n_samples = np.searchsorted(sample_pos, win_b, side="left") - np.searchsorted(
            sample_pos, win_a, side="left"
        )
    else:
        n_samples = step_counts

    # Select the windows (small, in the main process); the heavy part, the tide of
    # every window at every cell, is one task per cell chunk (see _cell_blocks).
    selected = []
    for row in windows.itertuples(index=False):
        w = starts.get_loc(row.label)
        lo = row.centre - _hours_ns(window_hours) / 2
        hi = row.centre + _hours_ns(window_hours) / 2
        # ``expected`` counts samples, or means when ``freq`` is set
        if freq is None:
            i0 = series.index.searchsorted(lo, side="left")
            i1 = series.index.searchsorted(hi, side="left")
            used = series.iloc[i0:i1]
        else:
            i0 = count_index.searchsorted(lo, side="left")
            i1 = count_index.searchsorted(hi, side="left")
            used = means.iloc[i0:i1]
        if len(used) < max(2, min_fraction * expected):
            continue
        selected.append((w, int(i0), int(i1), row, used))

    plan = {
        "n_win": n_win,
        "windows": [],
        "bathymetry": [],
        "z_off_bottom": z_off_bottom,
    }
    if selected:
        lo_i = min(item[1] for item in selected)
        hi_i = max(item[2] for item in selected)
        if freq is None:
            fcos, fsin = basis_at(series.index[lo_i:hi_i])
        else:
            basis_all = _bin_nodal_basis(
                series, means, freq, constituents, modulations=modulations
            )
            basis_all = basis_all.transpose("time", CONSTITUENT_DIM)
            fcos = basis_all["fcos"].values[lo_i:hi_i]
            fsin = basis_all["fsin"].values[lo_i:hi_i]
        plan["fcos"], plan["fsin"] = fcos, fsin
    covariance = dict(
        white_noise_sd=white_noise_sd,
        ar_decay_hours=ar_decay_hours,
        ar_level=ar_level,
        tidal_roughness_sd=tidal_roughness_sd,
        depth_offset_sd=depth_offset_sd,
    )
    for w, i0, i1, row, used in selected:
        hours = _seconds_since(used.index, used.index[0]) / 3600.0
        eps_w = epsilon if not np.isfinite(row.rmse) else float(row.rmse)
        plan["windows"].append(
            (
                w,
                i0 - lo_i,
                i1 - lo_i,
                used.values,
                hours,
                eps_w,
                float(temper[w]) if per_step else 1.0,
            )
        )
        n_windows[w] += 1

    tidal = n_windows > 0
    if non_tidal == "bathymetry":
        for w in np.flatnonzero(~tidal & (step_counts > 0)):
            sel = series[sample_labels == w]
            t_deep = sel.idxmax()
            fcos, fsin = basis_at(pd.DatetimeIndex([t_deep]))
            plan["bathymetry"].append((int(w), float(sel.max()), fcos[0], fsin[0]))

    blocks = _constants_blocks(constants)
    loglik = _tide_windows_array(
        _pedersen_blocks(
            [(blocks[0], "kc"), (blocks[1], "kc")]
            + [(a, "c") for a in (wc, allowed_np, bathy_sd)],
            _cell_chunks_of(constants),
            plan,
            covariance,
        ),
        starts,
        constants,
    )
    has_likelihood = (allowed & np.isfinite(loglik)).any(CELL_DIM)
    pdf = _normalize_tide_windows(loglik, allowed, has_likelihood)
    fill = missing_cells == "mean" and water is not None
    if fill:
        water = xr.DataArray(water, dims=CELL_DIM)
        pdf, n_filled = _fill_missing_water(
            pdf,
            water,
            allowed & np.isfinite(loglik),
            has_likelihood,
            _water_weight(constants, wet_fraction),
        )
    out = xr.Dataset(
        {
            "pdf": pdf,
            "log_likelihood": loglik.where(has_likelihood),
            "tide_found": ("time", tidal.astype(int)),
            # Tidal windows and bathymetry-only days can both carry evidence.
            "has_likelihood": has_likelihood.astype(int),
            "n_windows": ("time", n_windows),
            "n_samples": ("time", n_samples),
            "ocean_mask": water if fill else allowed,
            **({"n_filled_cells": n_filled.astype(int)} if fill else {}),
        },
        coords={
            "time": starts.values,
            _id_name(constants): constants[_id_name(constants)],
        },
        attrs={
            "method": "pedersen",
            "reference": PEDERSEN_REFERENCE,
            "matlab_source": PEDERSEN_MATLAB_SOURCE,
            "window_hours": float(window_hours),
            "window": "label" if not per_step else str(window),
            "overlap": (
                "temper"
                if per_step and overlap == "temper" and (temper < 1).any()
                else "none"
            ),
            "missing_cells": missing_cells,
            "time_step": "steps" if steps_given else time_step,
            "white_noise_sd_m": float(white_noise_sd),
            "ar_decay_hours": float(ar_decay_hours),
            "depth_offset_sd_m": float(depth_offset_sd),
            "non_tidal": non_tidal,
        },
    )
    out = carry_time_bounds(steps, _split_steps(out))
    return out


def cell_bathymetry(elevation, cell_ids, *, min_variance=1.0):
    """Mean water depth and depth variance on HEALPix cells from a gridded elevation.

    Parameters
    ----------
    elevation : xarray.DataArray
        Elevation (m, negative below sea level, e.g. GEBCO) with dimensions
        ``latitude`` and ``longitude`` (or ``lat``, ``lon``). It must refer to mean
        sea level, the level around which the tide is predicted.
    cell_ids : xarray.DataArray
        HMM cells with their DGGS attributes (``level``, ``ellipsoid``).
    min_variance : float, default 1
        Floor of the variance (m^2).

    Returns
    -------
    xarray.Dataset
        ``water_column`` (m, positive down: mean over the sea points of each cell,
        NaN for cells without sea points) and ``bathy_variance`` (m^2, variance of
        the depths of the points of the cell, the counterpart of the MATLAB
        ``db.bathro``), on ``cell_ids``.
    """
    import healpix_geo

    info = _grid_info(cell_ids)
    names = {"lat": "latitude", "lon": "longitude"}
    elevation = elevation.rename(
        {k: v for k, v in names.items() if k in elevation.dims}
    ).load()
    lon, lat = np.meshgrid(elevation["longitude"].values, elevation["latitude"].values)
    values = elevation.transpose("latitude", "longitude").values
    sea = np.isfinite(values) & (values < 0)
    ids = healpix_geo.nested.lonlat_to_healpix(
        lon[sea], lat[sea], info["level"], ellipsoid=info["ellipsoid"]
    )
    depth = -values[sea]
    frame = pd.DataFrame({"id": ids, "d": depth, "d2": depth**2})
    grouped = frame.groupby("id").agg(n=("d", "size"), s=("d", "sum"), s2=("d2", "sum"))
    mean = grouped["s"] / grouped["n"]
    var = (grouped["s2"] / grouped["n"] - mean**2).clip(lower=min_variance)
    index = pd.Index(cell_ids.values)
    wc = mean.reindex(index).values
    bv = var.reindex(index).values
    out = xr.Dataset(
        {
            "water_column": (CELL_DIM, wc, {"units": "m"}),
            "bathy_variance": (CELL_DIM, bv, {"units": "m2"}),
        },
        coords={"cell_ids": cell_ids},
    )
    return out


def _frequencies_rad_per_hour(constituents):
    pyfes = _require_pyfes()
    names = _pyfes_names(constituents)
    table = pyfes.wave_table_factory(pyfes.EngineType.DARWIN, names)
    return np.array([table[n].frequency(pyfes.RADIAN_PER_HOUR) for n in names])


def harmonic_analysis(
    depth,
    constituents=("M2", "S2", "K1", "O1"),
    freq="1h",
    *,
    errors=None,
    block="24h",
    n_boot=200,
    seed=0,
):
    """Least-squares harmonic constants of a depth record (Greenwich convention).

    Fits ``d(t) = D + sum_k f_k(t) (a_k cos(V_k + u_k) + b_k sin(V_k + u_k))`` with the
    pyfes arguments, so that ``a_k + i b_k = A_k exp(+iG_k)`` is directly comparable
    with the harmonic constants of a tide model.

    Parameters
    ----------
    depth : pandas.Series or xarray.DataArray
        Depth (m, positive down) indexed by UTC time.
    constituents : sequence of str
        Constituents to fit. Pairs that the record cannot separate (Rayleigh
        criterion: frequency difference times record length < one cycle) raise.
    freq : str or None, default "1h"
        Averaging period applied to both depth and the harmonic basis before the fit.
    errors : {"bootstrap", "ar1"}, optional
        Also return standard errors: moving-block bootstrap of the residuals
        (``block`` long blocks, ``n_boot`` resamples, ``seed``; needs ``freq``), or
        least squares with AR(1) noise, its spectrum taken at each constituent
        frequency (attribute ``residual_lag1_correlation``). With ``freq=None`` the
        sample spacing is the median one, an approximation for irregular samples.
        Default: none.

    Returns
    -------
    xarray.Dataset
        ``tide_real``, ``tide_imag`` (constituent), ``amplitude`` (m), ``phase``
        (degrees, Greenwich lag), with attributes ``mean_depth``, ``residual_rms``
        and ``n_samples``. With ``errors``: ``standard_error`` (m, of the real and
        imaginary parts, averaged) and ``phase_standard_error`` (degrees).
    """
    raw = _as_series(depth).dropna()
    series = _bin_average(raw, freq)
    constituents = list(constituents)
    hours = float(np.ptp(_seconds_since(series.index, series.index[0]))) / 3600.0
    _check_rayleigh(constituents, hours)
    basis = _bin_nodal_basis(raw, series, freq, constituents)
    design = np.column_stack(
        [np.ones(len(series)), basis["fcos"].values, basis["fsin"].values]
    )
    coef, *_ = np.linalg.lstsq(design, series.values, rcond=None)
    n = len(constituents)
    c = coef[1 : 1 + n] + 1j * coef[1 + n :]
    residual = series.values - design @ coef
    dims = CONSTITUENT_DIM
    extra, extra_attrs = {}, {}
    if errors is not None:
        _check_errors(errors, n_boot)
        if errors == "bootstrap" and freq is None:
            raise ValueError(
                "errors='bootstrap' needs freq (the block is in freq steps)"
            )
        block_n = 1 if freq is None else _n_steps(block, freq)
        if len(series) < 2:
            raise ValueError("standard errors need at least 2 samples")
        if freq is None:  # irregular samples: the median spacing
            step_h = (
                float(np.median(np.diff(_seconds_since(series.index, series.index[0]))))
                / 3600.0
            )
        else:
            step_h = int(_step_ns(freq).astype(np.int64)) / 3.6e12
        cov, r1 = _fit_errors(
            design,
            series.values,
            coef,
            errors,
            block_n,
            n_boot,
            seed,
            _column_omega(constituents, step_h),
        )
        se = np.sqrt(0.5 * (np.diag(cov)[1 : 1 + n] + np.diag(cov)[1 + n :]))
        extra = {
            "standard_error": (dims, se, {"units": "m"}),
            "phase_standard_error": (
                dims,
                np.degrees(np.arctan2(se, np.abs(c))),
                {"units": "degree"},
            ),
        }
        extra_attrs = {"errors": errors, "residual_lag1_correlation": float(r1)}
    return xr.Dataset(
        {
            "tide_real": (dims, c.real, {"units": "m"}),
            "tide_imag": (dims, c.imag, {"units": "m"}),
            "amplitude": (dims, np.abs(c), {"units": "m"}),
            "phase": (dims, np.degrees(np.angle(c)) % 360, {"units": "degree"}),
            **extra,
        },
        coords={CONSTITUENT_DIM: _names(constituents)},
        attrs={
            "mean_depth": float(coef[0]),
            "residual_rms": float(np.sqrt(np.mean(residual**2))),
            "n_samples": len(series),
            "phase_convention": PHASE_CONVENTION,
            **extra_attrs,
        },
    )


def constants_misfit(observed, constants):
    """Distance (m) between observed constants and the constants of each cell.

    ``sqrt(sum_k |C_obs,k - C_cell,k|^2)`` over the constituents of ``observed``
    (e.g. the output of :func:`harmonic_analysis`). Works on HEALPix constants
    (``cells``) and on latitude/longitude constants alike.
    """
    names = {str(c).lower(): str(c) for c in constants[CONSTITUENT_DIM].values}
    missing = [
        c for c in observed[CONSTITUENT_DIM].values if str(c).lower() not in names
    ]
    if missing:
        raise KeyError(f"constituents not in the model constants: {missing}")
    model = constants.sel(
        {
            CONSTITUENT_DIM: [
                names[str(c).lower()] for c in observed[CONSTITUENT_DIM].values
            ]
        }
    )
    obs_c = (observed["tide_real"] + 1j * observed["tide_imag"]).values
    mod_c = (model["tide_real"] + 1j * model["tide_imag"]).values
    shape = (-1,) + (1,) * (mod_c.ndim - 1)
    dist = np.sqrt((np.abs(mod_c - obs_c.reshape(shape)) ** 2).sum(axis=0))
    other = [d for d in model["tide_real"].dims if d != CONSTITUENT_DIM]
    coords = {k: v for k, v in model.coords.items() if k != CONSTITUENT_DIM}
    return xr.DataArray(dist, dims=other, coords=coords, name="constants_misfit")


def write_harmonic_constants(
    constants, store, chunk_cells=2**16, dtype="float32", *, chunk_constituents=-1
):
    """Write harmonic constants to Zarr with configurable cell and constituent chunks.

    Parameters
    ----------
    constants : xarray.Dataset
        Output of :func:`harmonic_constants_dataset` or :func:`constants_to_healpix`
        (on ``cell_ids``, or on ``zuniq`` for a leaf set).
    store : str or path
    chunk_cells : int
        Cells per chunk (contiguous nested ranges when the cells are sorted).
    dtype : str
        Storage type of ``tide_real`` and ``tide_imag`` (float32: < 1e-7 m error per metre).
    chunk_constituents : int, optional
        Constituents per chunk. The default (-1) groups all constituents together.
    """
    from pangeo_fish.storage import _with_dggs_attrs

    key = _id_name(constants)  # "zuniq" for the constants of a leaf set
    _grid_info(constants[key])
    order = np.argsort(constants[key].values, kind="stable")
    ds = constants.isel({CELL_DIM: order})
    ds = ds.assign(
        {name: ds[name].astype(dtype) for name in ("tide_real", "tide_imag")}
    )
    ds = ds.assign_coords({CONSTITUENT_DIM: _names(ds[CONSTITUENT_DIM].values)})
    ds = _with_dggs_attrs(ds).chunk(
        {CONSTITUENT_DIM: chunk_constituents, CELL_DIM: chunk_cells}
    )
    for var in ds.variables.values():
        for key in (
            "chunks",
            "preferred_chunks",
            "compressors",
            "compressor",
            "shards",
        ):
            var.encoding.pop(key, None)
    ds.to_zarr(store, mode="w", zarr_format=2, consolidated=True)
    return store


def daily_tide_dataset(likelihood, behav_found):
    """The daily tide dataset of :func:`write_tide_pdf_healpix` (what ``sources/tide`` holds).

    ``pdf``, ``ocean_mask``, ``tide_found``, ``has_likelihood`` and ``behav_found``
    with the HEALPix attributes; see :func:`write_tide_pdf_healpix` for the
    arguments.
    """
    from pangeo_fish.storage import _with_dggs_attrs

    absent = [n for n in ("pdf", "ocean_mask", "tide_found") if n not in likelihood]
    if absent:
        raise ValueError(f"the tide likelihood has no variable {absent}")
    ds = likelihood[["pdf", "ocean_mask", "tide_found"]].copy()
    if "has_likelihood" in likelihood:
        ds["has_likelihood"] = likelihood["has_likelihood"].astype(float)
    else:  # still_tag_tide_likelihood: only tidal windows carry evidence
        ds["has_likelihood"] = (ds["tide_found"] > 0).astype(float)
    if isinstance(behav_found, xr.DataArray) and "time" in behav_found.coords:
        if behav_found.dims != ("time",):
            raise ValueError("behav_found must have only the time dimension")
        behav_found = behav_found.to_series()
    if isinstance(behav_found, pd.Series) and isinstance(
        behav_found.index, pd.DatetimeIndex
    ):
        flags_by_time = _as_series(behav_found)
        times = ds.time.to_index()
        if (
            not flags_by_time.index.is_unique
            or not times.isin(flags_by_time.index).all()
        ):
            raise ValueError(
                "behav_found must have a unique flag for each likelihood time"
            )
        behav_found = flags_by_time.reindex(times)
    flags = np.asarray(getattr(behav_found, "values", behav_found), dtype=float)
    if flags.shape != (ds.sizes["time"],):
        raise ValueError(
            f"behav_found has shape {flags.shape}, expected ({ds.sizes['time']},)"
        )
    ds["behav_found"] = ("time", flags)
    ds["tide_found"] = ds["tide_found"].astype(float)
    ds = _with_dggs_attrs(ds)
    return ds


def write_tide_pdf_healpix(
    likelihood, target_root, behav_found, step=200, storage_options=None, reuse=True
):
    """Write the daily tide store ``sources/tide`` of the run, read by ``merge_tide_with_total``.

    Parameters
    ----------
    likelihood : xarray.Dataset
        Output of :func:`still_tag_tide_likelihood` with a daily ``time_step``.
    target_root : str or Path
        The run (see :py:mod:`pangeo_fish.runstore`); the store is written to its
        child group ``sources/tide`` (dimensions ``tide_time``, ``tide_cells``).
    behav_found : array-like, pandas.Series or xarray.DataArray
        Daily behaviour flag on the time steps of ``likelihood`` (read downstream as
        the behaviour mask of the multi-sigma fit, e.g. ``behav_found > 0``). It is
        not derived from the tide likelihood, so it must be given explicitly.
        Time-labelled flags are aligned to the likelihood dates.
    step : int, default: 200
        Days written at once.
    storage_options : dict, optional
        Options of the store of ``target_root`` (e.g. S3 credentials).
    reuse : bool, default True
        A store the run already has with the same content is accepted (nothing is
        written), as in :py:func:`pangeo_fish.runstore.write_source`.

    Returns
    -------
    str
        The path of the child group. Its dimensions are prefixed (``tide_time``,
        ``tide_cells``): open it with
        ``pangeo_fish.runstore.open_source(target_root, "sources/tide")``.

    Notes
    -----
    ``tide_found`` is written as 0/1 per window (a tidal window is or is not used),
    a special case of the daily fraction written by ``tide_to_healpix``.
    ``has_likelihood`` is 1 when ``pdf`` carries evidence on that day: a tidal window,
    or the bathymetry-only likelihood of ``pedersen_tide_likelihood(...,
    non_tidal="bathymetry")`` on a day without one. ``merge_tide_with_total`` copies
    it to the run as ``has_pdf_tide`` and leaves the ``pdf_tide`` of the days with
    ``has_likelihood == 0`` NaN: ``combine_emission_pdf`` (``missing="neutral"``)
    gives them the neutral factor, like for every other term.
    """
    ds = daily_tide_dataset(likelihood, behav_found)
    # the daily tide store keeps its own cells and days: a source of the run
    from pangeo_fish import runstore

    # ``write_tide_terms`` passes reuse=False: it takes the refusal of a second
    # writer as the mark of its own write
    runstore.write_source(
        ds,
        target_root,
        "sources/tide",
        step=step,
        storage_options=storage_options,
        reuse=reuse,
    )
    return runstore.run_location(target_root).path + "/sources/tide"


# ----------------------------------------------------------------------------
# interim builders: latitude/longitude constants -> HEALPix cells
# ----------------------------------------------------------------------------


def _latlon_constants(constants, constituents, lat, lon, mask, attrs):
    """Standard lat/lon constants dataset (constituent, lat, lon), lon in [-180, 180)."""
    lon = (np.asarray(lon, dtype=float) + 180.0) % 360.0 - 180.0
    lat = np.asarray(lat, dtype=float)
    ilon = np.argsort(lon, kind="stable")
    ilat = np.argsort(lat, kind="stable")
    constants = np.asarray(constants)[:, ilat][:, :, ilon]
    mask = np.asarray(mask, dtype=bool)[ilat][:, ilon]
    mask &= np.isfinite(constants).all(axis=0)
    dims = (CONSTITUENT_DIM, "lat", "lon")
    return xr.Dataset(
        {
            "tide_real": (dims, constants.real),
            "tide_imag": (dims, constants.imag),
            "mask": (("lat", "lon"), mask),
        },
        coords={
            CONSTITUENT_DIM: _names(constituents),
            "lat": lat[ilat],
            "lon": lon[ilon],
        },
        attrs=dict(attrs) | {"phase_convention": PHASE_CONVENTION},
    )


def _bbox_slices(lat, lon, bbox, margin):
    if bbox is None:
        return slice(None), slice(None)
    lon = (np.asarray(lon, dtype=float) + 180.0) % 360.0 - 180.0
    lat_min, lat_max = bbox["latitude"]
    lon_min, lon_max = bbox["longitude"]
    if lon_min > lon_max:
        raise ValueError(
            "bbox longitude must be increasing in -180..180; a box across the"
            " antimeridian is not supported"
        )
    ilat = np.flatnonzero((lat >= lat_min - margin) & (lat <= lat_max + margin))
    ilon = np.flatnonzero((lon >= lon_min - margin) & (lon <= lon_max + margin))
    return ilat, ilon


def latlon_constants_from_tmd(source, bbox=None, constituents=None, margin=0.1):
    """Read a TMD3 netCDF file (e.g. TPXO9-atlas, Greene's conversion) as lat/lon constants.

    The file stores ``hRe + i hIm = A exp(+iG')`` with ``G'`` relative to its own
    astronomical arguments ``phase`` (at 1992-01-01) and frequencies ``omega``. The
    phases are re-referenced to the pyfes Greenwich arguments:
    ``C = (hRe + i hIm) exp(i (V_pyfes(1992-01-01) - phase))``. For the TPXO9 file
    this shift is zero except for S1 (180 degrees, a convention difference).

    Parameters
    ----------
    source : str, path or xarray.Dataset
    bbox : dict, optional
        ``{"latitude": [min, max], "longitude": [min, max]}`` (longitude in -180..180).
    constituents : sequence of str, optional
    margin : float
        Extra degrees around the bbox (for the interpolation).
    """
    ds = xr.open_dataset(source) if not isinstance(source, xr.Dataset) else source
    names = ds["constituents"].attrs["constituent_order"].split()
    keep = range(len(names))
    if constituents is not None:
        lower = [n.lower() for n in names]
        missing = [c for c in constituents if str(c).lower() not in lower]
        if missing:
            raise KeyError(f"constituents not in the TMD file {names}: {missing}")
        keep = [lower.index(str(c).lower()) for c in constituents]
    names = [names[k] for k in keep]
    ilat, ilon = _bbox_slices(ds["lat"].values, ds["lon"].values, bbox, margin)
    sub = ds.isel(lat=ilat, lon=ilon, constituents=list(keep))

    phase0 = ds["phase"].values[list(keep), 0].astype(float)
    pyfes = _require_pyfes()
    table = pyfes.wave_table_factory(pyfes.EngineType.DARWIN, _pyfes_names(names))
    angles = pyfes.AstronomicAngle(pyfes.Formulae.SCHUREMAN_ORDER_1)
    angles.update(TMD_EPOCH.to_pydatetime())
    table.compute_nodal_corrections(angles)
    v0 = np.array([table[n].v for n in _pyfes_names(names)])
    shift = np.angle(np.exp(1j * (v0 - phase0)))

    hc = sub["hRe"].values + 1j * sub["hIm"].values  # (k, lat, lon)
    hc = hc * np.exp(1j * shift)[:, None, None]
    attrs = {
        "source": ds.attrs.get("Title", "TMD3 file"),
        "phase_shift_to_pyfes_deg": np.degrees(shift).round(4).tolist(),
    }
    return _latlon_constants(
        hc, names, sub["lat"].values, sub["lon"].values, sub["mask"].values > 0, attrs
    )


def latlon_constants_from_amplitude_phase(
    amplitude, phase, constituents, lat, lon, mask=None, amplitude_scale=1.0, attrs=None
):
    """Lat/lon constants from amplitude and Greenwich phase lag (FES-style inputs).

    Parameters
    ----------
    amplitude, phase : array-like, shape (constituent, lat, lon)
        Amplitude (multiplied by ``amplitude_scale`` to get metres; FES files are in
        cm, use 0.01) and Greenwich phase lag in degrees. Missing values are NaN.
    constituents : sequence of str
    lat, lon : array-like
    mask : array-like of bool, shape (lat, lon), optional
        Ocean mask; default: where all constituents are finite.
    """
    amplitude = np.asarray(amplitude, dtype=float) * amplitude_scale
    phase = np.radians(np.asarray(phase, dtype=float))
    constants = amplitude * np.exp(1j * phase)
    if mask is None:
        mask = np.isfinite(constants).all(axis=0)
    return _latlon_constants(constants, constituents, lat, lon, mask, attrs or {})


def _bilinear_weights(axis, x):
    """Lower index and weight of the upper point for points x on a sorted axis."""
    i0 = np.searchsorted(axis, x, side="right") - 1
    inside = (i0 >= 0) & (i0 < len(axis) - 1)
    inside |= x == axis[-1]
    i0 = np.clip(i0, 0, len(axis) - 2)
    w = (x - axis[i0]) / (axis[i0 + 1] - axis[i0])
    return i0, np.clip(w, 0.0, 1.0), inside


def _nearest_within_km(lon_src, lat_src, lon_tgt, lat_tgt, max_km, ellipsoid):
    """Index of the nearest source point of each target within ``max_km``, else -1.

    The distance is the geodesic distance on ``ellipsoid`` (``pyproj.Geod``). A
    KD-tree of unit vectors (longitude/latitude taken as spherical angles) only
    proposes candidates; the choice is exact because the two metrics are bound to
    each other. For two points at unit-sphere angle ``theta`` the geodesic distance
    ``s`` satisfies ``m * theta <= s <= c * theta``: the local scale of the
    ellipsoid, per unit-sphere radian, is the meridional radius of curvature
    ``M`` or the prime-vertical one ``N``, both between ``m = a (1 - f)**2`` (``M``
    at the equator) and ``c = a / (1 - f)`` (``M`` and ``N`` at the poles); a sphere
    has ``m = c``. If the chord-nearest source is at angle ``theta1``, the
    geodesic-nearest one is at ``s* <= s1 <= c theta1`` and so at angle
    ``theta* <= (c / m) theta1`` (about 1.01). Only the sources within that chord
    of the nearest one are candidates: the number of neighbours queried grows
    (4, 16, 64, ...) until the last one is beyond it, so memory stays
    ``O(targets * k)`` with a small ``k``. Sources farther than ``max_km / m``
    radians cannot be within ``max_km`` and are not queried.
    """
    from scipy.spatial import cKDTree

    from pangeo_fish.utils import _geod

    def unit(lon_deg, lat_deg):
        lo, la = np.radians(lon_deg), np.radians(lat_deg)
        return np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]

    def chord_of(angle):
        return 2 * np.sin(np.minimum(angle, np.pi) / 2)

    geod = _geod(ellipsoid)
    metres = float(max_km) * 1000.0
    m_scale = geod.a * (1.0 - geod.f) ** 2  # metres per unit-sphere radian, at least
    c_scale = geod.a / (1.0 - geod.f)  # ... and at most
    ratio = c_scale / m_scale * (1.0 + 1e-6)
    chord_max = float(chord_of(metres / m_scale * (1.0 + 1e-6)))

    lon_src, lat_src = np.asarray(lon_src, float), np.asarray(lat_src, float)
    lon_tgt, lat_tgt = np.asarray(lon_tgt, float), np.asarray(lat_tgt, float)
    n_src = len(lon_src)
    nearest = np.full(len(lon_tgt), -1, dtype=np.intp)
    if n_src == 0:
        return nearest
    tree = cKDTree(unit(lon_src, lat_src))
    tgt = unit(lon_tgt, lat_tgt)

    step = 20000
    for start in range(0, len(lon_tgt), step):
        stop = min(start + step, len(lon_tgt))
        active = np.arange(start, stop)
        k = min(4, n_src)
        while active.size:
            d, idx = tree.query(tgt[active], k=k, distance_upper_bound=chord_max)
            d, idx = d.reshape(active.size, k), idx.reshape(active.size, k)
            has = np.isfinite(d[:, 0])
            angle1 = 2 * np.arcsin(np.minimum(np.where(has, d[:, 0], 0.0) / 2, 1.0))
            limit = chord_of(angle1 * ratio)
            done = (d[:, -1] > limit) | (k >= n_src)
            ready = done & has
            if ready.any():
                dd, ii = d[ready], idx[ready]
                near = dd <= limit[ready, None]
                row, col = np.nonzero(near)
                rows_global = active[ready][row]
                _, _, dist = geod.inv(
                    lon_tgt[rows_global],
                    lat_tgt[rows_global],
                    lon_src[ii[row, col]],
                    lat_src[ii[row, col]],
                )
                table = np.full(dd.shape, np.inf)
                table[row, col] = dist
                best = table.argmin(axis=1)
                pick = np.arange(len(best))
                inside = table[pick, best] <= metres
                nearest[active[ready][inside]] = ii[pick, best][inside]
            active = active[~done]
            k = min(k * 4, n_src)
    return nearest


def constants_to_healpix(latlon, cell_ids, fill_distance_km=None, attrs=None):
    """Resample lat/lon harmonic constants to HEALPix cell centres (complex values).

    The real and imaginary parts ``A cos G`` and ``A sin G`` are interpolated
    bilinearly (never amplitude and phase, which break at the phase wrap and near
    amphidromes). Land points of the source are left out and the weights are
    renormalised, so coastal cells use the neighbouring ocean points. This is meant
    for cells of about the source resolution or finer (bilinear); coarser cells
    need an area-weighted mean (GRID4EARTH preprocessing).

    Parameters
    ----------
    latlon : xarray.Dataset
        Output of :func:`latlon_constants_from_tmd` or
        :func:`latlon_constants_from_amplitude_phase`.
    cell_ids : xarray.DataArray
        Target cells with DGGS attributes (the ellipsoid decides the latitudes).
    fill_distance_km : float, optional
        Cells without any ocean source point among their 4 neighbours take the value
        of the nearest resampled cell within this distance (coastal gaps between the
        source land mask and the HMM ocean mask). The distance is the geodesic
        distance on the ellipsoid of ``cell_ids``. Default: left NaN.
    """
    lon_c, lat_c = cell_centers(cell_ids)
    lat = latlon["lat"].values
    lon = latlon["lon"].values
    i0, wy, in_lat = _bilinear_weights(lat, lat_c)
    j0, wx, in_lon = _bilinear_weights(lon, lon_c)
    values = (latlon["tide_real"].values + 1j * latlon["tide_imag"].values).astype(
        complex
    )
    mask = latlon["mask"].values.astype(bool)
    values = np.where(mask[None], values, 0.0)

    total = np.zeros((values.shape[0], lat_c.size), dtype=complex)
    weight = np.zeros(lat_c.size)
    for di, wi in ((0, 1.0 - wy), (1, wy)):
        for dj, wj in ((0, 1.0 - wx), (1, wx)):
            w = wi * wj * mask[i0 + di, j0 + dj]
            total += values[:, i0 + di, j0 + dj] * w[None]
            weight += w
    ok = (weight > 1e-12) & in_lat & in_lon
    result = np.full_like(total, np.nan + 1j * np.nan)
    result[:, ok] = total[:, ok] / weight[ok][None]

    if fill_distance_km is not None and ok.any() and (~ok).any():
        ok_idx = np.flatnonzero(ok)
        targets = np.flatnonzero(~ok)
        nearest = _nearest_within_km(
            lon_c[ok],
            lat_c[ok],
            lon_c[targets],
            lat_c[targets],
            fill_distance_km,
            _grid_info(cell_ids)["ellipsoid"],
        )
        found = nearest >= 0
        result[:, targets[found]] = result[:, ok_idx[nearest[found]]]

    out_attrs = dict(latlon.attrs) | dict(attrs or {})
    out_attrs["resampling"] = "bilinear on complex values, land points excluded" + (
        f", nearest fill within {fill_distance_km} km" if fill_distance_km else ""
    )
    return harmonic_constants_dataset(
        result, list(latlon[CONSTITUENT_DIM].values), cell_ids, attrs=out_attrs
    )


def fes2022b_constants_to_healpix(source, cell_ids, constituents=None):
    """Interpolate FES2022b native LGP2 harmonic constants to WGS84 HEALPix cells.

    Parameters
    ----------
    source : str or pathlib.Path
        Local AVISO ``FES2022b_OceanTide_NSgrid.nc`` file.
    cell_ids : xarray.DataArray
        Target nested HEALPix cells with WGS84 grid attributes.
    constituents : sequence of str, optional
        Constituents to interpolate, in the requested order. The default uses
        all constituents in the file.

    Returns
    -------
    xarray.Dataset
        Complex constants in metres, stored as real and imaginary parts.
        Cells outside the native mesh have NaN constants.
    """
    if str(_grid_info(cell_ids)["ellipsoid"]).casefold() != "wgs84":
        raise ValueError("FES2022b interpolation requires WGS84 HEALPix cells")
    lon, lat = cell_centers(cell_ids)
    if not lon.size:
        raise ValueError("FES2022b interpolation requires at least one HEALPix cell")
    pyfes = _require_pyfes()

    with xr.open_dataset(source, decode_cf=False) as ds:
        required = {"lon", "lat", "triangle", "lgp2"}
        if missing := required.difference(ds.variables):
            raise ValueError(f"FES2022b native mesh is missing {sorted(missing)}")
        available = {
            name.removesuffix("_amplitude").casefold(): name.removesuffix("_amplitude")
            for name in ds.data_vars
            if name.endswith("_amplitude")
        }
        wanted = list(available) if constituents is None else list(constituents)
        if not wanted:
            raise ValueError("select at least one FES2022b constituent")
        if missing := [name for name in wanted if name.casefold() not in available]:
            raise ValueError(f"constituents missing from FES2022b: {missing}")
        names = [available[name.casefold()] for name in wanted]
        for name in names:
            if f"{name}_phase" not in ds:
                raise ValueError(f"FES2022b native file is missing {name}_phase")
            if ds[f"{name}_amplitude"].attrs.get("units") != "cm":
                raise ValueError(f"FES2022b amplitude for {name} must be in cm")
        attrs = {
            key: ds.attrs[key]
            for key in (
                "license",
                "credits",
                "doi",
                "product_version",
                "date_created",
                "references",
            )
            if key in ds.attrs
        }

    # Use the shorter longitude interval for regional reads near the antimeridian.
    shifted = lon % 360
    bounds = shifted if np.ptp(shifted) < np.ptp(lon) else lon
    west = (bounds.min() - 0.5 + 180) % 360 - 180
    east = (bounds.max() + 0.5 + 180) % 360 - 180
    bbox = None
    if np.ptp(bounds) < 359:
        bbox = (west, max(-90, lat.min() - 0.5), east, min(90, lat.max() + 0.5))

    model = pyfes.config.LGP(
        path=str(source),
        type="lgp2",
        codes="lgp2",
        tidal_type="tide",
        constituents=names,
        bbox=bbox,
    ).load()
    waves, quality = model.interpolate(lon, lat)
    by_name = {key.casefold(): value for key, value in waves.items()}
    constants = np.stack([by_name[name.casefold()] for name in names]) * 0.01
    constants[:, quality <= 0] = np.nan + 1j * np.nan
    attrs.update(
        source="FES2022b Ocean Tide (native mesh)",
        tide_model="fes2022b",
        source_product="FES2022b_OceanTide_NSgrid.nc",
        source_url="https://www.aviso.altimetry.fr/en/data/products/auxiliary-products/global-tide-fes.html",
        distributor="AVISO+",
        creators="LEGOS, NOVELTIS, CLS",
        licensor="CNES",
        resampling="PyFES LGP2 interpolation of complex harmonic constants",
    )
    return harmonic_constants_dataset(constants, names, cell_ids, attrs=attrs)
