import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sparse
import xarray as xr
from numpy.linalg import lstsq
from tqdm import tqdm

from pangeo_fish.dggs import canonical_ellipsoid, resolve_ellipsoid
from pangeo_fish.helpers import _with_dggs_attrs, regrid_dataset_hpresample
from pangeo_fish.tide_healpix import _step_ns, _window_labels

#####################################################################
#  First part : extraction of a tidal signal
#####################################################################


M2_PERIOD_H = 12.42  # h, principal lunar semi-diurnal tide
DEFAULT_TIDE_WINDOW_H = 25.0  # h, about two M2 cycles
MAX_TIDE_AMPLITUDE_M = 5.0  # m, largest plausible M2 amplitude in pressure

DEPTH_UNITS = {
    "dbar",
    "decibar",
    "decibars",
    "db",
    "m",
    "meter",
    "meters",
    "metre",
    "metres",
}
MAX_PLAUSIBLE_DEPTH = 3000.0  # fish tags: far deeper than any tagged fish dives
MIN_PLAUSIBLE_DEPTH = -50.0


def check_pressure_units(values, units=None, name="pressure"):
    """Check that a pressure/depth record is in dbar or metres of water.

    The tide routines treat the record as a depth in metres (1 dbar is about 1 m).
    A record in Pa, hPa, mbar, ... would otherwise be accepted and silently
    wipe out all the tidal evidence.

    Parameters
    ----------
    values : array-like
        The record. NaN are ignored.
    units : str, optional
        The ``units`` attribute of the record, if any. It must be one of
        ``dbar``, ``db``, ``decibar`` or ``m`` (case-insensitive) when given.
        When it is missing, only the plausibility check below is done.
    name : str, optional
        Name of the record, used in error messages.

    Raises
    ------
    ValueError
        If ``units`` is not dbar or m, or the values are impossible for a depth
        in metres (above 3000 or below -50).
    """
    if units is not None and str(units).strip().lower() not in DEPTH_UNITS:
        raise ValueError(
            f"{name} has units {units!r}, but the tide routines need dbar or m "
            "(depth below the surface). Convert the record first, e.g. divide Pa "
            "by 1e4 for dbar (and subtract the atmospheric pressure), and set "
            "its 'units' attribute accordingly."
        )
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return
    vmin, vmax = float(arr.min()), float(arr.max())
    if vmax > MAX_PLAUSIBLE_DEPTH or vmin < MIN_PLAUSIBLE_DEPTH:
        raise ValueError(
            f"{name} values range from {vmin:g} to {vmax:g}, which is impossible "
            f"for a depth in dbar or m (expected {MIN_PLAUSIBLE_DEPTH:g} to "
            f"{MAX_PLAUSIBLE_DEPTH:g}). The record is probably in another unit "
            "(Pa, hPa, mbar, cm, ...): convert it to dbar or m first."
        )


TIDE_METHODS = ("pedersen", "healpix", "harmonic", "legacy")


def check_tide_method(tide_method):
    """Validate ``tide_method`` and warn when it is the incorrect legacy method.

    ``"legacy"`` is kept only to reproduce old runs: it is a depth likelihood around
    the water-column thickness, not a tidal likelihood (see
    :func:`datalikelihood_tide_only_full_normalized`).
    """
    if tide_method not in TIDE_METHODS:
        raise ValueError(
            f"tide_method must be one of {TIDE_METHODS}, got {tide_method!r}"
        )
    if tide_method == "legacy":
        warnings.warn(
            "tide_method='legacy' is incorrect and kept only to reproduce old runs: it"
            " does not compute a tidal likelihood. Use tide_method='pedersen'"
            " (Pedersen et al. 2008), 'healpix' or 'harmonic'.",
            UserWarning,
            stacklevel=2,
        )


def check_tide_sigma(tide_method, tide_sigma_m, default=2.0):
    """Warn when ``tide_sigma_m`` is set but the chosen tide method ignores it.

    The legacy method (``tide_pdf``) estimates the observation error from the
    data and uses a fixed 2 m fallback; ``tide_method="pedersen"`` takes its
    covariance from the Pedersen et al. parameters; ``tide_method="harmonic"``
    takes the error of the fitted constants from the tag depth (``errors``,
    ``model_phase_sd``); only ``tide_method="healpix"`` reads ``tide_sigma_m``. A
    value equal to the demo default (2.0) is not reported.
    """
    if tide_method in ("legacy", "pedersen", "harmonic") and (
        tide_sigma_m is not None and float(tide_sigma_m) != default
    ):
        what = {
            "legacy": "it uses a fixed fallback of 2.0 m",
            "pedersen": "its covariance has its own parameters",
            "harmonic": "its error comes from the fit of the tag depth",
        }[tide_method]
        warnings.warn(
            f"tide_sigma_m={tide_sigma_m} is ignored by tide_method='{tide_method}' "
            f"({what}). Use tide_method='healpix' to set the model error.",
            UserWarning,
            stacklevel=2,
        )


def lssinfit(time, depth, periods_h=(M2_PERIOD_H,), trend_order=1):
    """Fit a tidal harmonic model on a window of depth measurements.

    A polynomial trend of order ``trend_order`` (in time) is fitted together with a
    sine and a cosine at each period of ``periods_h``. The trend takes care of the
    low-frequency part of the record (ascents, descents, slow drifts), so that only
    what the polynomial cannot explain is attributed to the tide.

    Parameters
    ----------
    time : array-like
        Time in days.
    depth : array-like
        Depth (m) measured at ``time``. Non-finite values are ignored.
    periods_h : sequence of float, optional
        Tidal periods (h). Default: M2 (12.42 h) only. M2 and S2 cannot be separated
        in a window shorter than about 15 days, so S2 is left to the residuals.
    trend_order : int, optional
        Order of the polynomial trend removed before assessing the fit. Default: 1 (linear; a quadratic trend starts to absorb diel migration).

    Returns
    -------
    rmse : float
        Root mean square of the residuals of the full fit (m).
    rsq : float
        R² of the harmonic part, computed on the detrended series: share of the
        variance left by the trend that the harmonics explain.
    amplitude : float
        Amplitude (m) of the first period.
        All values are NaN if the window has too few valid samples.
    """
    time = np.asarray(time, dtype=float)
    depth = np.asarray(depth, dtype=float)
    ok = np.isfinite(time) & np.isfinite(depth)
    n_par = trend_order + 1 + 2 * len(periods_h)
    if ok.sum() <= n_par:
        return np.nan, np.nan, np.nan
    t = time[ok]
    y = depth[ok]
    # centred and scaled time (-1..1) keeps the polynomial well conditioned
    span = np.ptp(t)
    x = (t - t.mean()) / (span / 2) if span > 0 else np.zeros_like(t)
    poly = np.column_stack([x**k for k in range(trend_order + 1)])
    cols = []
    for period in periods_h:
        w = 2 * np.pi / (period / 24)  # rad/day
        cols += [np.sin(w * t), np.cos(w * t)]
    X = np.column_stack([poly, *cols])

    coef, _, _, _ = lstsq(X, y, rcond=None)
    residuals = y - X @ coef
    coef_trend, _, _, _ = lstsq(poly, y, rcond=None)
    detrended = y - poly @ coef_trend

    ss_res = np.sum(residuals**2)
    ss_tot = np.sum(detrended**2)
    rsq = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
    rmse = np.sqrt(np.mean(residuals**2))
    amplitude = np.hypot(coef[trend_order + 1], coef[trend_order + 2])
    return rmse, rsq, amplitude


def _sliding_fit(time, depth, window, min_coverage=0.8, **fit_kwargs):
    """Fit ``lssinfit`` on every window of ``window`` samples.

    The samples must lie on a regular grid (NaN for gaps), so that a window of
    ``window`` samples is a window of fixed duration. Results are stored at the
    sample at the CENTRE of the window (``window // 2`` samples after its start);
    the first and last half windows are NaN, and so are the windows in which fewer
    than ``min_coverage`` of the samples are finite.
    """
    n = len(depth)
    out = np.full((3, n), np.nan)
    half = window // 2
    for i in tqdm(range(0, n - window + 1)):
        idx = slice(i, i + window)
        if np.isfinite(depth[idx]).mean() < min_coverage:
            continue
        out[:, i + half] = lssinfit(time[idx], depth[idx], **fit_kwargs)
    return out


def tide_behav_extr(
    df,
    tagno,
    tideFL=DEFAULT_TIDE_WINDOW_H,
    tideLV=[0.5, 0.7, 0.5],
    behavFL=DEFAULT_TIDE_WINDOW_H,
    behavLV=[0.5, 0.7, 0.5],
    dt=10,
    ampli_max=MAX_TIDE_AMPLITUDE_M,
    trend_order=1,
    periods_h=(M2_PERIOD_H,),
    min_coverage=0.8,
):
    """Sliding-window detection of the tide in a pressure record.

    Python translation of the MATLAB function tidebehavextr.m, corrected so that a
    flag means "the record looks like a fish lying on the bottom under the M2 tide".

    For every window of ``tideFL`` hours, a polynomial trend of order ``trend_order``
    and a harmonic at each of ``periods_h`` are fitted to the raw pressure (see
    :func:`lssinfit`). The window is flagged when

    - the residual RMS is below ``tideLV[0]`` (m),
    - the R² on the detrended series is above ``tideLV[1]``,
    - the amplitude is between ``tideLV[2]`` and ``ampli_max`` (m).

    Each flag and each statistic is stored at the CENTRE of its window. The first and
    last half windows have no value (NaN statistics, flag 0).

    The record is put on a regular grid of ``dt`` minutes (NaN where samples are
    missing), so that a window always spans ``tideFL`` hours whatever the gaps. A
    window with fewer than ``min_coverage`` of valid samples has NaN statistics and
    flag 0.

    ``behav_found`` is the same test with the window ``behavFL`` and the thresholds
    ``behavLV``. It is a relaxed tide fit (the demo uses it as a switch between
    "still" and "moving" days), not an independent behaviour classifier.

    Parameters
    ----------
    df : pandas.DataFrame
        Columns ``time`` and ``pressure`` (m), regularly sampled every ``dt`` minutes.
    tagno : str
        Tag identifier.
    tideFL, behavFL : float, optional
        Windows (h), at least one M2 period (12.42 h). Default: 25 h, two M2 cycles,
        so that the trend and the harmonic are well separated. Windows are made of
        ``round(60 / dt * FL)`` samples.
    tideLV, behavLV : list of float, optional
        ``[max residual RMS (m), min R², min amplitude (m)]``.
    dt : float, optional
        Time step (min).
    ampli_max : float, optional
        Largest plausible tidal amplitude (m). Default: 5.
    trend_order : int, optional
        Order of the trend removed in each window. Default: 1 (linear; a quadratic trend starts to absorb diel migration).
    periods_h : sequence of float, optional
        Tidal periods fitted (h). Default: M2.
    min_coverage : float, optional
        Minimum fraction of valid samples in a window. Default: 0.8.

    Returns
    -------
    xarray.Dataset
        Statistics (``rmse_*``, ``rsq_*``, ``ampli_*``) and flags (``tide_found``,
        ``behav_found``, integer 0/1) along ``time``.
    """
    # --- Reading of the brute datas ---

    if "time" not in df.columns or "pressure" not in df.columns:
        raise ValueError("'time' and 'pressure' shoud be part of the CSV")
    for name, fl in (("tideFL", tideFL), ("behavFL", behavFL)):
        if fl < M2_PERIOD_H:
            raise ValueError(
                f"{name}={fl} h is shorter than one M2 period ({M2_PERIOD_H} h)"
            )
    df = df.copy()
    df["time"] = pd.to_datetime(df["time"])
    df = df.sort_values("time").drop_duplicates("time")
    check_pressure_units(df["pressure"].to_numpy(), df.attrs.get("units"))
    # regular grid with NaN for the gaps (integer nanoseconds, no string timedeltas)
    step = np.timedelta64(int(round(dt * 60e9)), "ns")
    t_ns = df["time"].to_numpy().astype("datetime64[ns]")
    n_grid = int((t_ns[-1] - t_ns[0]) // step) + 1
    grid = pd.DatetimeIndex(t_ns[0] + np.arange(n_grid) * step)
    depth = (
        pd.Series(df["pressure"].to_numpy(dtype=float), index=pd.DatetimeIndex(t_ns))
        .reindex(grid, method="nearest", tolerance=pd.Timedelta(step // 2))
        .to_numpy()
    )
    time = (np.arange(n_grid) * step) / np.timedelta64(1, "D")  # in days
    tide_window = int(round(60 / dt * tideFL))
    behav_window = int(round(60 / dt * behavFL))
    fit_kwargs = dict(
        periods_h=tuple(periods_h),
        trend_order=trend_order,
        min_coverage=min_coverage,
    )

    def found(stats, levels):
        rmse, rsq, ampli = stats
        with np.errstate(invalid="ignore"):
            return (
                (rmse < levels[0])
                & (rsq > levels[1])
                & (ampli > levels[2])
                & (ampli < ampli_max)
            )

    # --- Sliding loops (results at the window centres) ---
    print(f"Tide signal extraction ({tideFL} h)...")
    stats_tide = _sliding_fit(time, depth, tide_window, **fit_kwargs)
    tide_found = found(stats_tide, tideLV)
    print(f"Relaxed behaviour fit ({behavFL} h)...")
    stats_behav = _sliding_fit(time, depth, behav_window, **fit_kwargs)
    behav_found = found(stats_behav, behavLV)
    rmse_tide, rsq_tide, ampli_tide = stats_tide
    rmse_behav, rsq_behav, ampli_behav = stats_behav

    # --- Output dataset ---
    ds = xr.Dataset(
        data_vars=dict(
            depth=("time", depth),
            rmse_tide=("time", rmse_tide),
            rsq_tide=("time", rsq_tide),
            ampli_tide=("time", ampli_tide),
            tide_found=("time", tide_found.astype(int)),
            rmse_behav=("time", rmse_behav),
            rsq_behav=("time", rsq_behav),
            ampli_behav=("time", ampli_behav),
            behav_found=("time", behav_found.astype(int)),
        ),
        coords=dict(
            time=("time", grid),
        ),
        attrs=dict(
            tagno=str(tagno),
            tideFL=tideFL,
            tideLV=tideLV,
            behavFL=behavFL,
            behavLV=behavLV,
            dt=dt,
            ampli_max=ampli_max,
            trend_order=trend_order,
            periods_h=list(periods_h),
            min_coverage=min_coverage,
        ),
    )

    print("\nExtraction done")
    return ds


def convert_lon_360_to_180(ds, bbox=None):
    """
    Convert longitudes from 0-360 to -180-180,
    apply a bbox, and use nearest if the exact born does not match.

    Parameters
    ----------
    ds : xarray.Dataset

    bbox : dict or None
        Exemple :
        bbox = {"latitude": [lat_min, lat_max], "longitude": [lon_min, lon_max]}

    Raises
    ------
    ValueError
        If the requested range does not overlap the file coverage in latitude or
        longitude (e.g. the demo TPXO subset only covers the North Sea and the
        Channel). A range only partly covered is clipped to the file with a
        warning giving the clipped extent.
    """

    ds = ds.copy()

    # --- 1. 0–360 → –180–180 ---
    lon_new = ((ds.lon + 180) % 360) - 180
    ds = ds.assign_coords(lon=lon_new)
    ds = ds.sortby("lon")
    ds = ds.sortby("lat")  # latitudes croissantes

    # --- 2. bbox ---
    if bbox is not None:
        for key, dim in (("latitude", "lat"), ("longitude", "lon")):
            if key not in bbox:
                continue
            vmin, vmax = sorted(float(v) for v in bbox[key])
            cmin, cmax = float(ds[dim].min()), float(ds[dim].max())
            if vmax < cmin or vmin > cmax:
                raise ValueError(
                    f"Requested {key} range [{vmin}, {vmax}] is outside the tide "
                    f"file coverage [{cmin}, {cmax}]. Use a tide file that covers "
                    "the study area (the demo TPXO subset only covers the North "
                    "Sea and the Channel) or change the bbox."
                )
            if vmin < cmin or vmax > cmax:
                warnings.warn(
                    f"Requested {key} range [{vmin}, {vmax}] is only partly covered "
                    f"by the tide file [{cmin}, {cmax}]: clipped to "
                    f"[{max(vmin, cmin)}, {min(vmax, cmax)}]. Cells outside get no "
                    "tide information.",
                    UserWarning,
                    stacklevel=2,
                )
            sel_min = ds[dim].sel({dim: vmin}, method="nearest").item()
            sel_max = ds[dim].sel({dim: vmax}, method="nearest").item()
            ds = ds.sel({dim: slice(sel_min, sel_max)})

    return ds


###_______________________________________________________________________________________________________###
### METHOD TIDE FULL NORMALIZED ###
###_______________________________________________________________________________________________________###


def datalikelihood_tide_only_full_normalized(
    td_depth, td_time, tidal_ds, tide_found, sigma_tid=2.0
):
    """
    INCORRECT METHOD, kept only to reproduce old runs (see ``tide_method="legacy"``).

    It reads the equilibrium-tide amplitude (constant in space) and the 1992
    astronomical argument instead of the harmonic constants ``hRe``/``hIm``, mixes
    omega in 1/s with a time in hours, and uses hourly means with the within-hour
    standard deviation as sigma. It is therefore a depth likelihood around the
    water-column thickness, not a tidal likelihood, and not a faithful port of
    ``datalikelihood.m`` (Pedersen et al. 2008). Use
    :func:`pangeo_fish.tide_healpix.pedersen_tide_likelihood` instead.

    Compute a normalized PDF for each steptime.
    - If tide detected : PDF = likelihood  (gaussian)
    - Else :  uniform PDF on the ocean (sum == 1)
    Output: Dataset with noramlized PDF for each (t,lat,lon).
    """
    eps = 1e-200
    lat = tidal_ds.lat.values
    lon = tidal_ds.lon.values
    mask = tidal_ds.mask.values.astype(bool)  # True = océan
    n_times, n_meas = td_depth.shape
    n_lat, n_lon = len(lat), len(lon)
    # Tide parameters from the database
    amp = tidal_ds.amplitude.values
    phase = tidal_ds.phase.values
    omega = tidal_ds.omega.values
    depth_mean = tidal_ds.wct.values

    # PDF finale
    PDF = np.full((n_times, n_lat, n_lon), np.nan)
    tide_idx = np.where(tide_found == 1)[0]
    notide_idx = np.where(tide_found == 0)[0]

    # --- Case 1 : Tide found → normalized gaussian PDF ---
    for t in tqdm(tide_idx, desc="PDF with Tide found"):
        x = td_depth[t, :]  # shape (n_meas,)
        # Empirical covariance or fallback if n_meas=1
        if n_meas == 1:
            cov = np.array([[sigma_tid**2]])
        else:
            cov = np.cov(x, rowvar=False)
            if cov.shape == ():  # particular case
                cov = np.array([[cov]])
            else:
                cov = np.atleast_2d(cov)
        sigma_vec = np.sqrt(np.diag(cov)).mean()
        if sigma_vec < 1e-6:  # seuil arbitraire
            sigma_vec = sigma_tid

        # --- mu computed only for this steptime t ---
        tidal_pred_t = amp * np.cos(omega * td_time[t] + phase)  # shape (dim0, n_lon)
        tidal_sum_t = tidal_pred_t.sum(axis=0)  # shape (n_lon,)
        mu_ij = -tidal_sum_t[None, :] + depth_mean  # shape (n_lat, n_lon)
        ###

        x_mean = np.nanmean(td_depth[t, :])
        L = np.exp(-0.5 * ((x_mean - mu_ij) / sigma_vec) ** 2) / (
            sigma_vec * np.sqrt(2 * np.pi)
        )
        L = L * mask
        s = np.nansum(L)  # normalization
        if s == 0:
            PDF[t, :, :] = mask / np.sum(mask)  # fallback uniforme
        else:
            PDF[t, :, :] = L / s
        PDF[t, :, :] = np.maximum(PDF[t, :, :], eps)
        PDF[t, :, :] /= np.nansum(PDF[t, :, :])

    # --- Cas 2 : No Tide found → uniform PDF  ---
    ocean_pixels = np.sum(mask)
    uniform_pdf = mask / ocean_pixels
    uniform_pdf = np.maximum(uniform_pdf, eps)
    uniform_pdf /= np.nansum(uniform_pdf)
    for t in notide_idx:
        PDF[t, :, :] = uniform_pdf

    # Outpud dataset
    ds_pdf = xr.Dataset(
        {
            "pdf": (("time", "latitude", "longitude"), PDF),
            "ocean_mask": (("latitude", "longitude"), mask),
            "tide_found": (("time"), tide_found),
        },
        coords={"time": td_time, "latitude": lat, "longitude": lon},
    )
    return ds_pdf


def tide_pdf(tide_behav, data):
    """INCORRECT METHOD, kept only to reproduce old runs: tide-based likelihood map.

    It is not a tidal likelihood (it reads the equilibrium-tide amplitude and the
    1992 astronomical argument instead of the harmonic constants, mixes omega in 1/s
    with hours, and uses the within-hour sd as sigma): see
    :func:`datalikelihood_tide_only_full_normalized`. Use
    ``tide_method="pedersen"`` instead.

    Compute the tide-based likelihood map of a tag from its depth time series.

    The function resamples the depth record into hourly groups, builds a matrix of
    measurements (one row per hour, padded with NaN) and a binary hourly indicator of tide
    detection. These are compared with the tidal model ``data`` through
    ``datalikelihood_tide_only_full_normalized`` (with a fixed ``sigma_tid=2.0`` fallback; the demo's ``tide_sigma_m`` is ignored here,
    see ``check_tide_sigma``) to obtain, for each
    hour and each grid cell, the likelihood of the observations. The output is re-indexed on
    the hourly datetimes of the tag record.

    Parameters
    ----------
    tide_behav : xarray.Dataset
        Output of the tide/behavior detection (see ``detect_tide``), with a ``time``
        dimension and the variables ``depth`` (m) and ``tide_found`` (bool, True when a tide
        is detected at that instant).
    data : xarray.Dataset
        Tidal model dataset on a longitude/latitude grid

    Returns
    -------
    ds_pdf : xarray.Dataset
        Likelihood dataset indexed by an hourly ``time`` coordinate (datetimes of the tag
        record)

    Notes
    -----
    - The hourly indicator ``tide_found`` is True if a tide is detected at least once
      during the hour.
    - Hours are counted from the first hour of the record (``td_time`` in hours); gaps in the
      record are therefore kept in the time axis of the likelihood.
    - ``tide_behav`` is copied and not modified.

    Examples
    --------
    >>> tide_behav = detect_tide(tag_log, "tag_01")
    >>> ds_pdf = tide_pdf(tide_behav, data)
    """
    ds = tide_behav.copy()

    time = pd.to_datetime(ds["time"].values)  # shaping

    # Temporar Dataset to ease the group gestion
    tmp_df = pd.DataFrame(
        {
            "depth": ds["depth"].values,
            "tide_found": ds["tide_found"].values,
            "behav_found": ds["behav_found"].values,
        },
        index=time,
    )
    # Samples without a depth (gaps kept as NaN by detect_tide) carry no evidence:
    # an hour without any observation must not enter the daily mean as a uniform pdf.
    tmp_df = tmp_df[np.isfinite(tmp_df["depth"].to_numpy(dtype=float))]
    if tmp_df.empty:
        raise ValueError("the depth record has no finite samples")
    # Mean column for an hour
    tmp_df["hour"] = tmp_df.index.floor("h")

    # If Tide is found at least once in the column the all the values gain tide
    tmp_df["hour_include"] = tmp_df["hour"]
    for h, group in tmp_df.groupby("hour"):
        if group["tide_found"].any():
            tmp_df.loc[group.index, "hour_include"] = h

    # Group by "hour_include"
    grouped_obs = {
        hour: group[["depth"]].values for hour, group in tmp_df.groupby("hour_include")
    }
    hours_sorted = sorted(grouped_obs.keys())

    # td_time : number of hour since the begining
    td_time = np.array(
        [(h - hours_sorted[0]).total_seconds() / 3600 for h in hours_sorted]
    )

    # td_depth : matrice (n_times, n_meas_max)
    n_times = len(hours_sorted)
    n_meas_max = max(len(grouped_obs[h]) for h in hours_sorted)
    td_depth = np.full((n_times, n_meas_max), np.nan)
    for i, h in enumerate(hours_sorted):
        vals = grouped_obs[h].flatten()
        td_depth[i, : len(vals)] = vals

    tide_found_hourly = np.array(
        [tmp_df[tmp_df["hour_include"] == h]["tide_found"].any() for h in hours_sorted],
        dtype=int,
    )
    behav_found_hourly = np.array(
        [
            tmp_df[tmp_df["hour_include"] == h]["behav_found"].any()
            for h in hours_sorted
        ],
        dtype=int,
    )
    Likelihood = datalikelihood_tide_only_full_normalized(
        td_depth, td_time, data, tide_found_hourly, sigma_tid=2.0
    )
    Likelihood = Likelihood.assign(behav_found=("time", behav_found_hourly))
    ds_pdf = Likelihood.assign_coords(datetime=("time", hours_sorted))
    ds_pdf = ds_pdf.swap_dims({"time": "datetime"})
    ds_pdf = ds_pdf.rename({"time": "instant"})
    ds_pdf = ds_pdf.rename({"datetime": "time"}).set_index(time="time")
    ds_pdf = ds_pdf.rename({"ocean_mask": "mask"})
    return ds_pdf


def plot_tide(tag_test):
    # function that shows where tide have been detected should be implemented here
    # Dataset : ds
    time = tag_test["time"].values
    depth = tag_test["depth"].values
    tide_found = tag_test["tide_found"].values  # 0 or 1
    behav_found = tag_test["behav_found"].values
    # gaps are NaN: take the shading range from the finite depths only
    finite = np.isfinite(depth)
    dmin, dmax = (depth[finite].min(), depth[finite].max()) if finite.any() else (0, 1)
    fig, ax = plt.subplots(figsize=(15, 4))

    ax.fill_between(
        time,
        dmin,
        dmax,
        where=(tide_found == 1),
        color="green",
        alpha=0.3,
        label="Marée détectée",
    )
    ax.fill_between(
        time,
        dmin,
        dmax,
        where=(behav_found == 1),
        color="red",
        alpha=0.3,
        label="Comportement détecté",
    )

    ax.plot(time, depth, color="blue", label="Profondeur")
    ax.set_xlabel("Temps")
    ax.set_ylabel("Profondeur (m)")
    ax.set_title(f'Temporal Depth & Tidal Detection - Tag {tag_test.attrs["tagno"]}')
    ax.legend()
    ax.invert_yaxis()
    plt.tight_layout()
    plt.show()


###_______________________________________________________________________________________________________###
### FACTORIZATION ###
###_______________________________________________________________________________________________________###

from scipy.ndimage import median_filter

DT_TARGET = 10  # min, time step expected by tide_behav_extr

TIDE_PARAMS = dict(
    tideFL=DEFAULT_TIDE_WINDOW_H,  # h, window used for tide detection (>= one M2 period)
    tideLV=[0.42, 0.85, 0.6],  # max RMSE (m), min R², min amplitude (m) (cf. Pedersen)
    behavFL=DEFAULT_TIDE_WINDOW_H,  # h, window of the relaxed fit (behav_found)
    behavLV=[0.42, 0.70, 0.2],
)


def time_step_min(da, dim="time"):
    """Time step (min) of a regular time series."""
    return float(np.median(np.diff(da[dim].values)) / np.timedelta64(1, "m"))


def prepare_pressure(
    tag_log, var="pressure", dt_target=DT_TARGET, smooth=False, alpha=5, threshold=1.0
):
    """Resample to dt_target if needed, optionally smooth, return a DataFrame."""
    da = tag_log[var]
    check_pressure_units(da.values, da.attrs.get("units"), name=var)
    dt = time_step_min(da)

    if dt < dt_target:
        da = da.resample(time=f"{dt_target}min").first()
    elif dt > dt_target:
        raise NotImplementedError(f"Time step {dt} min > {dt_target} min not supported")

    if smooth:  # remove spikes shorter than `alpha` time steps
        med = median_filter(da.values, size=2 * alpha + 1, mode="nearest")
        da = da.where(np.abs(da - med) <= threshold, med)

    # missing rows are put back on the regular grid by tide_behav_extr
    return da.to_dataframe().reset_index().dropna(subset=[var])


def detect_tide(tag_log, tag_name, smooth=False, **kwargs):
    """Detect tidal and behavioral patterns from a tag pressure time series.

    A flag (``tide_found``) is set at the CENTRE of every window long enough to hold the
    M2 tide whose detrended pressure is explained by an M2 harmonic (see
    :func:`tide_behav_extr`: polynomial trend removed, R² on the detrended series,
    residual RMS and amplitude range checked).

    The function extracts the ``pressure`` variable from the tag dataset, resamples it to a
    10 min time step if the data are recorded at a finer resolution, optionally removes short
    spikes with a median filter, and converts the result to a DataFrame. The detection itself
    is performed by ``tide_behav_extr`` using the default parameters stored in ``TIDE_PARAMS``,
    which can be overridden through ``kwargs``.

    Parameters
    ----------
    tag_log : xarray.Dataset
        A dataset containing the tag measurements, with a regular `time` dimension and a
        `pressure` variable (in meters). Time steps larger than 10 min are not supported.
    tag_name : str
        Identifier of the tag
    smooth : bool, optional
        If True, apply a median filter to replace spikes (differences to the median larger than
        1 m, lasting less than 5 time steps) before detection. Default is False.
    **kwargs
        Overrides of the default parameters passed to ``tide_behav_extr``
        (see ``TIDE_PARAMS``).

    Other Parameters
    ----------------
    tideFL : float, optional
        Window (h) used for tide detection, at least 12.42 h (one M2 period).
        Default is 25 (about two cycles).
    ampli_max : float, optional
        Largest plausible tidal amplitude (m). Default is 5.
    trend_order : int, optional
        Order of the polynomial trend removed in each window. Default is 1 (linear).
    tideLV : list of float, optional
        Tide thresholds ``[max RMSE (m), min R², min amplitude (m)]``.
        Default is ``[0.42, 0.85, 0.6]``. A given list replaces the whole default.
    behavFL : float, optional
        Window (h) of the relaxed fit behind ``behav_found``. Default is 25.
    behavLV : list of float, optional
        Thresholds of the relaxed fit, same structure as ``tideLV``.
        Default is ``[0.42, 0.70, 0.2]``.

        Any other keyword accepted by ``tide_behav_extr`` can also be passed, except ``df`` and
        ``tagno`` (set by the function). ``dt`` is fixed to ``DT_TARGET`` (10 min) and should
        not be overridden since the data are resampled accordingly.

    Returns
    -------
    tag_test : pandas.DataFrame
        The output of ``tide_behav_extr``: the detection results for the tag (same type as
        returned by this function).

    Raises
    ------
    NotImplementedError
        If the time step of the data is larger than 10 min.

    Examples
    --------
    >>> detect_tide(tag_log, "tag_01")
    >>> detect_tide(tag_log, "tag_01", smooth=True, tideFL=30, behavLV=[0.5, 0.7, 0.3])
    """
    df = prepare_pressure(tag_log, smooth=smooth)
    return tide_behav_extr(
        df=df, tagno=tag_name, dt=DT_TARGET, **{**TIDE_PARAMS, **kwargs}
    )


VARS_NO_TIME = ["cell_ids", "latitude", "longitude", "resolution", "ocean_mask"]


def _centered_daily_mean(obj, bin_centre=None):
    """Daily mean over (T - 12 h, T + 12 h], labelled T (midnight).

    This is the window of the temperature emission (``cf_xarray`` time bounds of a
    daily axis turned into right-closed intervals by ``pangeo_fish.cf.bounds_to_bins``),
    unlike ``resample(time="1D")`` which covers [T, T + 24 h).

    ``bin_centre`` (a timedelta) is added to the times before they are assigned to a
    day: values labelled by the start of a bin (the hourly pdf of
    :func:`tide_pdf`, ``floor("h")``) then go to the day holding the centre of
    their bin, so the hour 12:00-12:59 belongs to the next day.
    """
    if bin_centre is not None:
        obj = obj.assign_coords(time=obj.time + bin_centre)
    half = _step_ns("12h")
    out = obj.resample(time="1D", offset=half, closed="right").mean(skipna=True)
    return out.assign_coords(time=out.time + half)


# hourly pdf of the legacy method: each value is labelled by the start of its hour
_HOURLY_BIN_CENTRE = _step_ns("30min")


def tide_to_healpix(
    target_root,
    refinement_level,
    ellipsoid,
    chunk_size=2000,
    step=200,
    dataset=None,
    storage_options=None,
):
    """Regrid the tide likelihood to HEALPix, resample daily and save as zarr.

    The daily window is ``(T - 12 h, T + 12 h]`` like the temperature emission, but
    the hourly pdf of :func:`tide_pdf` is binned by ``floor("h")``, so the day of
    each hour is set by the centre of its bin. Known limitation: a sample at
    exactly 12:00 is in the 12:00-12:59 bin and goes to day ``T + 1``, while the
    temperature emission counts it in day ``T``. The ``healpix`` and ``pedersen``
    methods (:mod:`pangeo_fish.tide_healpix`) do not have this offset.

    Parameters
    ----------
    target_root : str or Path
        The run (see :py:mod:`pangeo_fish.runstore`): the hourly likelihood is read
        from ``sources/tide_hourly`` (``tide_pdf.zarr`` for runs of earlier versions)
        unless ``dataset`` is given; the daily store is written to ``sources/tide``.
    refinement_level : int
        HEALPix refinement level.
    ellipsoid : object
        Ellipsoid passed to ``regrid_dataset_hpresample``.
    chunk_size : int, optional
        Time steps regridded at once (limits resampler memory). Default is 2000.
    step : int, optional
        Daily time steps written at once to zarr. Default is 200.
    dataset : xarray dataset, optional
        avoid to use open_dataset by passing directly in argument the dataset
    storage_options : dict, optional
        Options of the store of ``target_root`` (e.g. S3 credentials).

    Returns
    -------
    tide_found_resampled : xarray.DataArray
        Daily mean of ``tide_found``, also written to ``sources/tide``.
    behav_found_resampled : xarray.DataArray
        Daily mean of ``behav_found``, also written to ``sources/tide``.
    ds : xarray.dataset dataset with the pdf from tide and healpix coordinate
    """
    if dataset is None:
        from pangeo_fish import runstore

        lik_full = runstore.open_source(
            target_root,
            "sources/tide_hourly",
            legacy="tide_pdf.zarr",
            storage_options=storage_options,
        )
        if lik_full is None:
            raise FileNotFoundError(
                f"{target_root} has no hourly tide likelihood (sources/tide_hourly)"
            )
    else:
        lik_full = dataset.copy()
    lik_full = lik_full.rename({"mask": "ocean_mask"})
    lik_full["ocean_mask"] = lik_full["ocean_mask"].compute()
    tide_found = lik_full["tide_found"]
    behav_found = lik_full["behav_found"]

    lon2d, lat2d = xr.broadcast(lik_full.longitude, lik_full.latitude)
    lon2d = lon2d.transpose("latitude", "longitude")
    lat2d = lat2d.transpose("latitude", "longitude")

    # Regrid by temporal chunks to limit memory
    times = lik_full.time.to_index()
    n_time = len(times)
    # legacy method (``tide_pdf``): its daily window is the centred
    # (T - 12 h, T + 12 h], so the chunks are cut just after 12:00 to not split it
    # (the healpix / pedersen likelihoods use the HMM steps [T, T + 1 day))
    days = _window_labels(times + _HOURLY_BIN_CENTRE, "1D")

    day_starts = np.flatnonzero(np.r_[True, days[1:] != days[:-1]])

    boundaries = [0]
    for s in day_starts:
        if s - boundaries[-1] >= chunk_size:
            boundaries.append(int(s))
    boundaries.append(n_time)

    chunks = []
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        print(f"Processing time chunk [{start}:{end}] / {n_time}")
        prepped = (
            lik_full.isel(time=slice(start, end))
            .rename({"latitude": "yi", "longitude": "xi"})
            .assign_coords(
                longitude=(("yi", "xi"), lon2d.values),
                latitude=(("yi", "xi"), lat2d.values),
            )
        )
        reshaped, _ = regrid_dataset_hpresample(
            ds=prepped, refinement_level=refinement_level, ellipsoid=ellipsoid
        )
        mask = reshaped["ocean_mask"].compute()
        if isinstance(mask.data, sparse.SparseArray):
            reshaped["ocean_mask"] = mask.copy(data=mask.data.todense())
        chunks.append(_centered_daily_mean(reshaped, _HOURLY_BIN_CENTRE))

    print("Concatenating chunks...")
    ds = xr.concat(chunks, dim="time")
    ds = _with_dggs_attrs(ds)
    tide_found_resampled = _centered_daily_mean(tide_found, _HOURLY_BIN_CENTRE)
    behav_found_resampled = _centered_daily_mean(behav_found, _HOURLY_BIN_CENTRE)
    stored = ds.assign(
        tide_found=tide_found_resampled.sel(time=ds.time),
        behav_found=behav_found_resampled.sel(time=ds.time),
    )
    # the daily tide store keeps its own cells and days: a source of the run
    from pangeo_fish import runstore

    runstore.write_source(
        stored, target_root, "sources/tide", step=step, storage_options=storage_options
    )
    print("DONE")
    return ds, tide_found_resampled, behav_found_resampled


def merge_tide_with_total(
    target_root,
    storage_options=None,
    save=False,
    *,
    daily=None,
    method=None,
    tide_method=None,
    tide_methods_stored=None,
):
    """Merge the daily tide likelihood into the total emission, keeping all its cells and days.

    The result has exactly the cells and days of the emission terms of the run
    (:py:func:`pangeo_fish.runstore.open_terms`); ``initial``, ``final``, ``mask``
    and the other terms are kept untouched.
    A day without tide evidence (``has_pdf_tide`` 0, or outside the period of the
    tide store) is left NaN: like for every other term, the neutral factor is given
    by :py:func:`pangeo_fish.pdf.combine_emission_pdf` (``missing="neutral"``, the
    default), not here.

    Cells missing on a day that has evidence (outside the tide grid, or NaN)
    receive a neutral tide factor, the mean of the tide likelihood over that day's
    available cells (``1 / n_cells`` if no cell is available), so that unknown
    cells are neither favoured nor penalised against the known ones. A warning gives
    the counts.

    The ellipsoid attributes of the two stores must agree. A store without the
    attribute (an older store, computed on a sphere) is not the same as a store
    that records one: record ``"sphere"`` in the ``cell_ids`` attributes of the
    older store. When neither records it, the default ellipsoid (WGS84) is assumed
    for both, with a :class:`~pangeo_fish.dggs.MissingEllipsoidWarning`.

    Parameters
    ----------
    target_root : str or Path
        The run: its emission terms and its daily tide store ``sources/tide``
        (``total_pdf.zarr`` and ``tide_pdf_healpix.zarr`` for runs of earlier
        versions).
    storage_options : dict, optional
        Options passed to ``xarray.open_dataset`` for remote storage.
    save : bool, default: False
        Write ``pdf_tide`` and the daily flags to the run (step ``"tide"``).
    daily : xarray.Dataset, optional
        The daily tide dataset to merge (:func:`pangeo_fish.tide_healpix.daily_tide_dataset`)
        instead of the child group ``sources/tide``.
    method : str, optional
        With ``save``, store the result as ``pdf_tide_<method>`` that the HMM does
        not use (step ``"tide_variants"``,
        :py:func:`pangeo_fish.runstore.write_tide_variant`) instead of ``pdf_tide``.
    tide_method, tide_methods_stored : optional
        Recorded as attributes of the run and of ``pdf_tide`` by the step ``"tide"``
        (the method the HMM uses, and every method stored in the run).

    Returns
    -------
    emission_with_bathy_tide : xarray.Dataset
        Merged dataset on the ``cell_ids`` and ``time`` of the total emission, with the
        tide likelihood stored as ``pdf_tide`` (``tide_found``, ``has_likelihood``
        and ``ocean_mask`` removed). The evidence of each day is the time coordinate
        ``has_pdf_tide`` (1 = the day carries tide evidence); ``pdf_tide`` is NaN on
        the days without evidence.
    tide_mask : xarray.DataArray
        Daily ``tide_found`` (0 on days without a tidal window, including days that
        carry only the bathymetry-only likelihood), broadcast over the cells.
    behav_mask : xarray.DataArray
        Same for ``behav_found``.

    Warns
    -----
    UserWarning
        If some cells or days of the total emission had to be filled.
    """
    from pangeo_fish import runstore

    total = runstore.open_terms(target_root, storage_options=storage_options)
    if total is None:
        raise FileNotFoundError(f"{target_root} has no emission terms")
    total = total.drop_vars(["pdf_tide", "has_pdf_tide"], errors="ignore").load()
    if daily is None:
        daily = runstore.open_source(
            target_root,
            "sources/tide",
            storage_options=storage_options,
            legacy="tide_pdf_healpix.zarr",
        )
    if daily is None:
        raise FileNotFoundError(f"{target_root} has no daily tide store (sources/tide)")
    for name in ("grid_name", "level", "indexing_scheme", "ellipsoid"):
        tide_value = daily.cell_ids.attrs.get(name)
        total_value = total.cell_ids.attrs.get(name)
        if name == "ellipsoid":
            if (tide_value is None) != (total_value is None):
                # an unrecorded ellipsoid is not evidence that two grids agree (a
                # store of an earlier version was computed on a sphere)
                raise ValueError(
                    f"HEALPix grid mismatch for {name}: {tide_value} vs {total_value}"
                    " (None is not recorded: record the ellipsoid in the cell_ids"
                    " attributes of that store, e.g. 'sphere' for a store of an"
                    " earlier version)"
                )
            if tide_value is None:
                # both unrecorded: the default is assumed for both (with the warning)
                resolve_ellipsoid(None)
            else:
                tide_value = canonical_ellipsoid(tide_value)
                total_value = canonical_ellipsoid(total_value)
        if (
            tide_value is not None
            and total_value is not None
            and str(tide_value).casefold() != str(total_value).casefold()
        ):
            raise ValueError(
                f"HEALPix grid mismatch for {name}: {tide_value} vs {total_value}"
            )

    # Keep the HMM cell order and match the tide values by ID and by day.
    daily = daily.groupby("time").mean()
    n_time, n_cells = total.sizes["time"], total.sizes["cells"]
    cell_idx = pd.Index(daily.cell_ids.values).get_indexer(total.cell_ids.values)
    time_idx = daily.time.to_index().get_indexer(total.time.to_index())
    has_cell, has_time = cell_idx >= 0, time_idx >= 0

    values = np.full((n_time, n_cells), np.nan)
    source = daily["pdf"].transpose("time", "cells").values
    values[np.ix_(has_time, has_cell)] = source[
        np.ix_(time_idx[has_time], cell_idx[has_cell])
    ]

    # Cells without harmonic constants carry a finite placeholder in the stored pdf
    # (0 on tidal days, uniform otherwise): they are unknown, not impossible.
    if "ocean_mask" in daily:
        ocean = daily["ocean_mask"].astype(float)
        if "time" in ocean.dims:  # groupby broadcasts a time-independent mask
            ocean = ocean.mean("time")
        covered = np.zeros(n_cells, dtype=bool)
        covered[has_cell] = ocean.values[cell_idx[has_cell]] >= 0.5
        values[:, ~covered] = np.nan
    # Evidence of each day, read from the daily store: ``has_pdf_tide`` (or the
    # ``has_likelihood`` of the stores written before), separate from ``tide_found``:
    # a day without a tidal window can still carry the bathymetry-only likelihood of
    # ``pedersen_tide_likelihood(..., non_tidal="bathymetry")``. Stores without a
    # flag (``tide_to_healpix``) have evidence only on tidal days. The days without
    # evidence stay NaN: the common routine of ``combine_emission_pdf`` gives them
    # the neutral factor, like for every other term.
    evidence = next(
        (n for n in ("has_pdf_tide", "has_likelihood", "tide_found") if n in daily),
        None,
    )
    has_evidence = np.zeros(n_time)
    if evidence is not None:
        has_evidence[has_time] = np.nan_to_num(
            daily[evidence].values[time_idx[has_time]]
        )
    has_evidence = (has_evidence > 0).astype(int)
    if evidence is not None:
        values[has_evidence == 0, :] = np.nan
    else:  # no way to tell: the days of the store are taken as evidence
        has_evidence = has_time.astype(int)

    # Cells missing on a day with evidence: the mean of that day's available cells
    # (a constant over the day, so the unknown cells are neither favoured nor
    # penalised against the known ones).
    missing = ~np.isfinite(values) & (has_evidence[:, None] > 0)
    empty_days = missing.all(axis=1)
    partial_days = missing.any(axis=1) & ~empty_days
    # days outside the period of the tide store: no information either
    no_information = int((~has_time | empty_days | (has_evidence == 0)).sum())
    if missing.any():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN rows
            day_mean = np.nanmean(np.where(missing, np.nan, values), axis=1)
        day_mean[empty_days] = 1.0 / n_cells
        values = np.where(missing, day_mean[:, None], values)
    if missing.any() or (~has_time).any():
        warnings.warn(
            "merge_tide_with_total: the tide likelihood does not cover the whole total "
            f"emission: {int((~has_cell).sum())} of {n_cells} cells absent from the "
            f"tide grid, {no_information} of {n_time} days without tide information, "
            f"{int(partial_days.sum())} days with some cells missing "
            f"({int(missing.sum())} cell-days in total). Missing cells get the "
            "constant of their day; the days without tide evidence stay NaN "
            "(has_pdf_tide = 0) and are made neutral when the terms are combined.",
            UserWarning,
            stacklevel=2,
        )

    def daily_flag(name):
        flag = np.zeros(n_time)
        if name in daily:
            flag[has_time] = np.nan_to_num(daily[name].values[time_idx[has_time]])
        return ("time", flag)

    merged = total.assign(
        pdf_tide=(("time", "cells"), values),
        tide_found=daily_flag("tide_found"),
        behav_found=daily_flag("behav_found"),
    ).assign_coords(has_pdf_tide=("time", has_evidence))
    merged.attrs = total.attrs.copy()
    # the ellipsoid of the total store is kept as it is: recorded, it equals the one of
    # the tide store (checked above); unrecorded in both, it stays unrecorded (nothing
    # invents one)

    tide_mask = merged["tide_found"].broadcast_like(merged["pdf_tide"])
    behav_mask = merged["behav_found"].broadcast_like(merged["pdf_tide"])
    if save and method is not None:
        runstore.write_tide_variant(
            merged[["pdf_tide"]], target_root, method, storage_options=storage_options
        )
    elif save:
        tide_step = merged[["pdf_tide", "tide_found", "behav_found"]].copy()
        if tide_method is not None:
            tide_step.attrs["tide_method"] = str(tide_method)
        if tide_methods_stored is not None:
            tide_step.attrs["tide_methods_stored"] = [
                str(m) for m in tide_methods_stored
            ]
        runstore.write_step(
            tide_step, target_root, "tide", storage_options=storage_options
        )
    merged = merged.drop_vars(
        [
            v
            for v in ("tide_found", "has_likelihood", "ocean_mask", "behav_found")
            if v in merged
        ]
    )

    # Rechunk for Zarr writes and discard the source stores' chunk encodings.
    merged = merged.chunk({"time": 3, "cells": -1})
    for var in merged.variables.values():
        var.encoding.pop("chunks", None)
    merged.attrs["sources"] = list(set(total.attrs.get("sources", [])) | {"pdf_tide"})
    return merged, tide_mask, behav_mask


STORABLE_TIDE_METHODS = ("still", "pedersen", "harmonic")


def compute_tide_likelihoods(
    depth,
    constants,
    tide_methods,
    *,
    still_kwargs=None,
    pedersen_kwargs=None,
    harmonic_kwargs=None,
):
    """Compute the daily tide likelihood of each method in ``tide_methods``.

    ``"still"`` is :func:`pangeo_fish.tide_healpix.still_tag_tide_likelihood`
    (``still_kwargs``, which must give ``sigma``) and ``"pedersen"`` is
    :func:`pangeo_fish.tide_healpix.pedersen_tide_likelihood` (``pedersen_kwargs``);
    ``"harmonic"`` is :func:`pangeo_fish.tide_healpix.harmonic_tide_likelihood`
    (``harmonic_kwargs``), for a fish that swims: it needs neither a water column
    nor the ``tide_found`` of the still-tag computation. The Pedersen likelihood
    needs the ``tide_found`` of the still-tag computation, so the still-tag
    likelihood is computed first, also when ``"still"`` is not
    requested (it is then used for ``tide_found`` and not returned); a
    ``tide_found`` in ``pedersen_kwargs`` is used instead.

    With ``window`` (e.g. ``"25h"``) in ``still_kwargs`` (and ``steps``, the HMM
    steps, for the labels of the HMM) the still-tag and Pedersen methods give one
    likelihood per output step, from a window centred on the step, tempered by
    ``step / window`` (see
    :func:`pangeo_fish.tide_healpix.still_tag_tide_likelihood`): ``window``,
    ``overlap`` and ``steps`` are passed on to the Pedersen likelihood. The harmonic
    likelihood takes the ``time_step`` and ``steps`` of ``still_kwargs`` only when
    they are set there (and not already in ``harmonic_kwargs``), so that the labels
    agree; otherwise it keeps its own ``time_step`` (``"1h"``, the still-tag default
    is ``"1D"``). Its ``window`` (default ``"5D"``, several days are needed to
    separate the constituents) and ``overlap`` are its own, in ``harmonic_kwargs``.

    Returns
    -------
    dict
        ``{method: likelihood dataset}`` for the requested methods, in order.
    """
    from pangeo_fish import tide_healpix

    methods = _check_tide_methods(tide_methods)
    still_kwargs = dict(still_kwargs or {})
    pedersen_kwargs = dict(pedersen_kwargs or {})
    harmonic_kwargs = dict(harmonic_kwargs or {})
    if "harmonic" in methods:
        # the same time labels as the still-tag likelihood (not its window: a 25 h
        # window cannot separate the constituents)
        for key in ("time_step", "steps"):
            if key in still_kwargs and key not in harmonic_kwargs:
                harmonic_kwargs[key] = still_kwargs[key]
    if "pedersen" in methods:
        # the same time labels and water column as the still-tag likelihood, so that
        # the two methods describe the same days (set them in pedersen_kwargs to
        # use others)
        # (with a ``window`` the Pedersen likelihood takes it too: one window per step)
        for key in (
            "time_step",
            "freq",
            "water_column",
            "window",
            "overlap",
            "steps",
        ):
            if key in still_kwargs and key not in pedersen_kwargs:
                pedersen_kwargs[key] = still_kwargs[key]
        if pedersen_kwargs.get("water_column") is None:
            raise ValueError(
                "the Pedersen likelihood needs a water_column (in pedersen_kwargs,"
                " or in still_kwargs)"
            )
    out = {}
    still = None
    needs_still = "still" in methods or (
        "pedersen" in methods and "tide_found" not in pedersen_kwargs
    )
    if needs_still:
        still = tide_healpix.still_tag_tide_likelihood(depth, constants, **still_kwargs)
    if "pedersen" in methods and "tide_found" not in pedersen_kwargs:
        pedersen_kwargs["tide_found"] = still["tide_found"]
    for method in methods:
        if method == "still":
            out[method] = still
        elif method == "harmonic":
            out[method] = tide_healpix.harmonic_tide_likelihood(
                depth, constants, **harmonic_kwargs
            )
        else:
            out[method] = tide_healpix.pedersen_tide_likelihood(
                depth, constants, **pedersen_kwargs
            )
    return out


def _check_tide_methods(tide_methods):
    methods = (tide_methods,) if isinstance(tide_methods, str) else tuple(tide_methods)
    bad = [m for m in methods if m not in STORABLE_TIDE_METHODS]
    if bad or not methods or len(set(methods)) != len(methods):
        raise ValueError(
            f"tide_methods must be distinct names among {STORABLE_TIDE_METHODS},"
            f" got {tide_methods!r}"
        )
    return methods


def write_tide_terms(
    likelihoods,
    target_root,
    *,
    tide_method,
    tide_methods=None,
    behav_found,
    step=200,
    storage_options=None,
    reuse=True,
):
    """Write the tide term of the HMM and the other stored methods to the run.

    ``tide_methods`` (default: only ``tide_method``) are the methods stored;
    ``tide_method`` is the one the HMM uses and must be among them (else
    :class:`ValueError`). All the payloads are checked before anything is written;
    if a write fails, what this call wrote is deleted, so the call can be repeated.
    ``tide_methods_stored`` lists the methods whose arrays are complete in the run
    (it follows writes and deletions). To change the methods of a run, delete
    ``tide_source`` first (``delete_from_step(run, "tide_source")`` also deletes
    ``tide``, ``tide_variants`` and what depends on them). The used one is written as ``pdf_tide`` (step ``tide``,
    with the attributes ``tide_method`` and ``tide_methods_stored`` on the run and
    on the variable) and its daily store ``sources/tide``; each other method is
    stored as ``pdf_tide_<method>`` (step ``tide_variants``): never multiplied by
    :func:`pangeo_fish.pdf.combine_emission_pdf`, not in ``sources``.

    Parameters
    ----------
    likelihoods : mapping
        ``{method: likelihood}`` as returned by :func:`compute_tide_likelihoods`
        (it must have every method of ``tide_methods``).
    target_root : str
        The run, with its emission terms (on the run's time and cells).
    behav_found, step, storage_options
        As in :func:`pangeo_fish.tide_healpix.write_tide_pdf_healpix`.
    reuse : bool, default True
        If the run already holds these tide terms (same methods, same daily store,
        same ``pdf_tide`` and ``pdf_tide_<method>`` values), nothing is written and
        the names are returned (running a notebook again with unchanged settings).
        A run with other tide content is refused, the message naming what differs.
        ``reuse=False`` refuses any run that has a tide.

    Returns
    -------
    list of str
        The names of the tide variables written, the used one first.
    """
    from pangeo_fish import tide_healpix

    methods = _check_tide_methods(tide_methods if tide_methods else (tide_method,))
    if tide_method not in methods:
        raise ValueError(
            f"tide_method {tide_method!r} (the one the HMM uses) must be one of"
            f" tide_methods {methods}"
        )
    missing = [m for m in methods if m not in likelihoods]
    if missing:
        raise ValueError(f"no likelihood given for the tide methods {missing}")
    from pangeo_fish import runstore

    # 1. everything is checked before anything is written: the payloads of all the
    # methods (variables, grid, days) and the state of the run
    dailies = {
        m: tide_healpix.daily_tide_dataset(likelihoods[m], behav_found) for m in methods
    }
    merged = {}
    for m, daily in dailies.items():
        try:
            merged[m] = merge_tide_with_total(
                target_root, storage_options=storage_options, daily=daily
            )[0]
        except FileNotFoundError:
            raise
        except Exception as err:
            raise ValueError(f"the tide method {m!r} cannot be merged: {err}") from err
    differs = []
    if reuse:
        differs = runstore.tide_differences(
            target_root,
            tide_method,
            methods,
            dailies[tide_method],
            {m: merged[m]["pdf_tide"] for m in methods},
            storage_options=storage_options,
        )
        if differs is not None and not differs:
            return ["pdf_tide"] + [f"pdf_tide_{m}" for m in methods if m != tide_method]
    runstore.check_tide_writable(
        target_root, storage_options=storage_options, differs=differs or None
    )
    # 2. written; a failure takes back what this call wrote, so the call can be
    # repeated. The daily store is written first and a run only takes it once (a
    # second writer is refused), so it is the mark of this call: if that write is
    # refused or fails, nothing of this call is there and nothing is deleted (a
    # concurrent writer that finished in between keeps its results).
    owns_run_tide = False
    try:
        tide_healpix.write_tide_pdf_healpix(
            likelihoods[tide_method],
            target_root,
            behav_found,
            step=step,
            storage_options=storage_options,
            reuse=False,  # the refusal of a second writer is the mark of this call
        )
        owns_run_tide = True
        merge_tide_with_total(
            target_root,
            storage_options=storage_options,
            save=True,
            tide_method=tide_method,
            tide_methods_stored=[tide_method],
        )
        written = ["pdf_tide"]
        for method in methods:
            if method == tide_method:
                continue
            merge_tide_with_total(
                target_root,
                storage_options=storage_options,
                save=True,
                daily=dailies[method],
                method=method,
            )
            written.append(f"pdf_tide_{method}")
    except BaseException:
        if owns_run_tide:
            runstore.delete_from_step(
                target_root, "tide_source", storage_options=storage_options
            )
        raise
    return written
