"""Rendering functions."""

import threading
import warnings

import cartopy.crs as ccrs
import cartopy.feature as cf
import cmocean  # noqa: F401
import hvplot.xarray  # noqa: F401
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import xarray as xr
from shapely.errors import ShapelyDeprecationWarning

from pangeo_fish import track_bounds
from pangeo_fish.credible_region import _lon_centre, _wrap


def filter_by_states(ds):
    return ds.where(ds["states"].sum(dim="time", skipna=True).compute() > 0, drop=True)


#: Attribute set by ``open_distributions`` on a dataset regridded to 2D from a
#: mixed-level grid (the ``zuniq`` coordinate does not survive the regridding).
MIXED_GRID_ATTR = "mixed_grid"


#: Label of the density colorbar (one spelling for every plot).
DENSITY_LABEL = "State density (km$^{-2}$)"


def _leaf_area_km2(ds):
    """Leaf areas (km2): ``leaf_area`` (m2) of the dataset, else from ``zuniq``."""
    if "leaf_area" in ds.variables:
        return ds["leaf_area"] / 1.0e6
    from pangeo_fish.mixed import leaf_area_km2, read_leaf_set

    leaves = read_leaf_set(xr.Dataset(coords={"zuniq": ds["zuniq"]}))
    return xr.DataArray(leaf_area_km2(leaves), dims="cells")


def states_to_plot(ds):
    """Choose the ``states`` variable to draw on a map: ``(name, array)``.

    On a mixed-level grid (a ``zuniq`` coordinate, or a 2D dataset regridded from
    one by ``open_distributions``) ``states`` is the probability mass per leaf and
    cannot be compared between leaves of different sizes: the density
    ``states_density`` (km-2) is drawn. On a one-level grid ``states`` is drawn.

    A mixed dataset with ``zuniq`` but without ``states_density`` gets it from the
    mass and the leaf area (``leaf_area`` of the dataset, else
    :py:func:`pangeo_fish.mixed.leaf_area_km2`). A regridded mixed dataset without ``states_density`` cannot be
    corrected: a ``ValueError`` asks for it.
    """
    mixed = "zuniq" in ds.coords or bool(ds.attrs.get(MIXED_GRID_ATTR, False))
    if not mixed:
        return "states", ds["states"]
    if "states_density" in ds:
        return "states_density", ds["states_density"]
    if "zuniq" not in ds.coords:
        raise ValueError(
            "the dataset comes from a mixed-level grid but has no states_density:"
            " the mass per leaf cannot be drawn on a map. Compute the states with"
            " compute_states (it adds states_density on mixed grids)."
        )
    density = (ds["states"] / _leaf_area_km2(ds)).assign_attrs(
        units="km-2", long_name="probability per km2"
    )
    return "states_density", density


def _frame_longitudes(x0, x1):
    """Central longitude and window ``(centre, lo, hi)`` of a frame ``x0`` to ``x1``.

    A window that crosses the antimeridian (``137`` to ``191``, or ``170`` to
    ``-170``) is centred on 180 degrees and one that does not on 0 degrees (see
    :py:func:`pangeo_fish.credible_region._lon_centre`), so that the map is in one
    piece. ``lo`` and ``hi`` are in ``[centre - 180, centre + 180]``.
    """
    x0, x1 = float(x0), float(x1)
    if x1 < x0:
        x1 += 360.0 * np.ceil((x0 - x1) / 360.0)
    centre = _lon_centre(np.linspace(x0, x1, 361))
    lo = float(_wrap(x0, centre))
    return centre, lo, min(lo + (x1 - x0), centre + 180.0)


#: Natural Earth layers drawn on every frame
_MAP_FEATURES = (cf.COASTLINE.with_scale("10m"), cf.BORDERS.with_scale("10m"))
_MAP_FEATURES_LOCK = threading.Lock()


def _load_map_features():
    """Read the coastline and the borders, one thread at a time.

    cartopy downloads the Natural Earth files the first time a layer is drawn.
    When the frames are rendered in parallel, a second thread finds the file
    while the first one is still writing it, and fails on the truncated file
    (``unpack requires a buffer of ... bytes``). Once read, the geometries are
    kept in memory by cartopy, so later calls return at once.
    """
    with _MAP_FEATURES_LOCK:
        for feature in _MAP_FEATURES:
            for _ in feature.geometries():
                pass


def create_single_frame(ds: xr.Dataset, figure, **kwargs):
    """Default function for plotting a snapshot (i.e, **timeless** data) of the ``emission`` and ``states`` distributions.

    Parameters
    ----------
    ds : xarray.Dataset
        A **timeless** dataset, i.e., whose dimensions are ``[x, y]``, that has the ``emission`` and ``states`` variables.
    figure : A matplotlib Figure
        The figure to which add the axes and plots
    xlim : tuple of float, optional
        The longitude interval to plot. It may cross the antimeridian: ``(137, 191)``
        or ``(137, -169)``.
    ylim : tuple of float, optional
        The latitude interval to plot
    vmax : mapping of str to float, optional
        Mapping of the maximum values for coloring the plots, indexed by "emission" and "states"
        ("states_density" instead of "states" on a mixed grid)

    Notes
    -----
    On a mixed-level grid the density ``states_density`` is drawn instead of the
    mass ``states`` (see :py:func:`states_to_plot`).

    The map is centred on 180 degrees of longitude if the interval to plot crosses
    the antimeridian, else on 0 degrees.

    Returns
    -------
    None : None
        Nothing is returned
    """

    if sorted(list(ds.dims)) != ["x", "y"]:
        raise ValueError(
            f"Malformed dataset (dims of {list(ds.dims)} instead of [x, y])."
        )

    warnings.filterwarnings(
        action="ignore",
        category=ShapelyDeprecationWarning,  # in cartopy
    )
    warnings.filterwarnings(
        action="ignore",
        category=UserWarning,
        message=r"No `(vmin|vmax)` provided. Data limits are calculated from input. Depending on the input this can take long. Pass `\1` to avoid this step",
    )

    ds_ = ds.drop_vars(["resolution"], errors="ignore")

    default_ylim = [ds_["latitude"].min(), ds_["latitude"].max()]
    states_name, states_da = states_to_plot(ds_)
    states_label = "State Probability" if states_name == "states" else DENSITY_LABEL
    default_vmax = {
        "states": states_da.max().to_numpy().item(),
        "emission": ds_["emission"].max().to_numpy().item(),
    }

    y0, y1 = kwargs.get("ylim", default_ylim)
    # one map over the antimeridian: the projection is centred on the window and
    # the longitudes (data and window) are counted from its central longitude
    longitude = ds_["longitude"]
    if "xlim" in kwargs:
        centre, x0, x1 = _frame_longitudes(*kwargs["xlim"])
        wrapped = _wrap(longitude.values, centre)
    else:
        centre = _lon_centre(longitude.values)
        wrapped = _wrap(longitude.values, centre)
        x0, x1 = float(np.nanmin(wrapped)), float(np.nanmax(wrapped))
    projection = ccrs.Mercator(central_longitude=centre)
    crs = ccrs.PlateCarree(central_longitude=centre)
    x0, x1 = x0 - centre, x1 - centre
    ds_ = ds_.assign_coords(longitude=(longitude.dims, wrapped - centre))
    states_da = states_da.assign_coords(longitude=ds_["longitude"])
    user_vmax = dict(kwargs.get("vmax", {}))
    if states_name == "states_density":
        if "states" in user_vmax and "states_density" not in user_vmax:
            warnings.warn(
                'vmax["states"] is ignored on a mixed grid, where the density is'
                ' drawn: give vmax["states_density"] (km-2).',
                UserWarning,
            )
        user_vmax.pop("states", None)
        default_vmax["states"] = user_vmax.pop("states_density", default_vmax["states"])
    default_vmax.update(user_vmax)

    formatter = mticker.ScalarFormatter(useMathText=True)
    formatter.set_scientific(True)
    formatter.set_powerlimits((-1, 1))
    cbar_kwargs = {
        "orientation": "horizontal",
        "shrink": 0.65,
        "pad": 0.05,
        "aspect": 50,
        "format": formatter,
        "use_gridspec": True,
        "extend": "max",
    }
    gridlines_kwargs = {
        "crs": ccrs.PlateCarree(),
        "draw_labels": True,
        "linewidth": 0.6,
        "color": "gray",
        "alpha": 0.5,
        "linestyle": "-.",
    }
    if centre != 0.0:
        # cartopy looks for meridians in -180..180 only: give those of the window
        meridians = mticker.MaxNLocator(nbins=6, steps=[1, 2, 5, 10]).tick_values(
            x0 + centre, x1 + centre
        )
        gridlines_kwargs["xlocs"] = _wrap(meridians, 0.0)
    plot_kwargs = {
        "x": "longitude",
        "y": "latitude",
        "transform": crs,
        "cmap": "cool",
        "xlim": [x0, x1],
        "ylim": [y0, y1],
        "vmin": 0,
    }
    gs = figure.add_gridspec(nrows=1, ncols=2, hspace=0, wspace=-0.2, top=0.925)
    ax1, ax2 = gs.subplots(
        subplot_kw={"projection": projection, "frameon": True},
        sharex=True,
        sharey=True,
    )

    states_da.plot(
        **(
            plot_kwargs
            | {
                "ax": ax1,
                "cbar_kwargs": cbar_kwargs | {"label": states_label},
                "vmax": default_vmax["states"],
            }
        )
    )
    ax1.set_title("")
    ax1.add_feature(_MAP_FEATURES[0], lw=0.5)
    ax1.add_feature(_MAP_FEATURES[1], lw=0.3)
    ax1.set_extent([x0, x1, y0, y1], crs=crs)
    gl1 = ax1.gridlines(**gridlines_kwargs)
    gl1.right_labels = False
    gl1.top_labels = False

    ds_["emission"].plot(
        **(
            plot_kwargs
            | {
                "ax": ax2,
                "cbar_kwargs": cbar_kwargs | {"label": "Emission Probability"},
                "vmax": default_vmax["emission"],
            }
        )
    )
    ax2.set_title("")
    ax2.add_feature(_MAP_FEATURES[0], lw=0.5)
    ax2.add_feature(_MAP_FEATURES[1], lw=0.3)
    ax2.set_extent([x0, x1, y0, y1], crs=crs)

    # the panels are drawn close to each other (negative wspace): a wide map would
    # hide the east of the left one
    ax1.apply_aspect()
    ax2.apply_aspect()
    if ax1.get_position().x1 > ax2.get_position().x0:
        gs.update(wspace=0.05)

    gl2 = ax2.gridlines(**gridlines_kwargs)
    gl2.left_labels = False
    gl2.top_labels = False

    return None


def render_frame(ds: xr.Dataset, *args, figsize=(14, 8), frames_dir=".", **kwargs):
    """
    .. warning::
        Designed to be used with ``dask.map_blocks()``.
        As such, ``ds`` must have the following variables:

        - ``time_index``, representing the time index. It is used for naming the image (``.png``)
        - ``emission`` and ``states``, the data to plot

    Used along with ``dask.map_blocks()``, it will call create_single_frame() for each timestep,\
    and save the consequent images under ``{frames_dir}/frame_XXXXX.png``.

    Parameters
    ----------
    frames_dir : str, default: "."
        Name of the folder to save the frame
    figsize : tuple of float, default: (14, 8)
        Name of the folder to save the frame

    Returns
    -------
    ds : xarray.Dataset
        The input dataset (see ``dask.map_blocks()``)

    Raises
    ------
    RuntimeError
        If the frame cannot be drawn or saved. The message names the frame.
    """

    figure = plt.figure(figsize=figsize)  # figsize=(12, 6)
    time_index = ds["time_index"].values[0]

    try:
        if ds.sizes["time"] > 1:
            warnings.warn(
                f"Multiple timesteps detected in `ds` (size: {ds.sizes['time']}): only the first one will be rendered.",
                UserWarning,
            )

        _load_map_features()
        create_single_frame(ds.isel(time=0), figure, **kwargs)  # xr.Dataset.squeeze()?
        time = ds["time"].values[0]
        title = f"Time = {np.datetime_as_string(time, unit='s')}"
        figure.suptitle(title)

        figure.savefig(
            f"{frames_dir}/frame_{time_index:05d}.png"
        )  # , bbox_inches="tight", pad_inches=0.2)
    except Exception as error:
        # a frame that is not written must not go unnoticed: the video would be
        # built from the other frames and reported as complete
        raise RuntimeError(
            f"frame {time_index} (time {ds['time'].values[0]}) could not be"
            f" rendered: {error}"
        ) from error
    finally:
        plt.close(figure)

    return ds


def plot_map(
    arr,
    bbox,
    x="longitude",
    y="latitude",
    rasterize=True,
    geo=True,
    coastline="10m",
    tiles=None,
    cmap="cmo.amp",
    **kwargs,
):
    """Wrapper around ``DataArray.hvplot.quadmesh``, with different defaults"""
    return arr.hvplot.quadmesh(
        x=x,
        y=y,
        xlim=bbox["longitude"],
        ylim=bbox["latitude"],
        rasterize=rasterize,
        geo=geo,
        coastline=coastline,
        tiles=tiles,
        cmap=cmap,
        **kwargs,
    )


def plot_trajectories(trajectories, *, subplots=False, **kwargs):
    import holoviews as hv

    if not subplots:
        return trajectories.hvplot(**kwargs)
    else:
        plots = [traj.hvplot(title=traj.id, **kwargs) for traj in trajectories]
        return hv.Layout(plots).cols(2)


def plot_track_bounds(
    tag_log,
    start=None,
    end=None,
    *,
    events=None,
    window=track_bounds.DEFAULTS["window"],
    activity_threshold=track_bounds.DEFAULTS["activity_threshold"],
    ax=None,
):
    """Plot the tag records with the suggested start and end of the track.

    Static (matplotlib) figure of the pressure and temperature records, with the
    records without vertical activity shaded, the tagging events and the start /
    end suggested by :py:func:`pangeo_fish.track_bounds.detect_start_of_track` and
    :py:func:`pangeo_fish.track_bounds.detect_end_of_track`. The suggested end is
    where the tag leaves the water, not where the fish stops moving: shaded
    records before it are a fish probably dead or resting, or a tag shed.

    Parameters
    ----------
    tag_log : xarray.Dataset or xarray.DataTree
        The tag records. For a tag DataTree, the tagging events are also drawn.
    start, end : datetime-like or dict, optional
        Suggested start / end, or the dicts returned by
        :py:func:`pangeo_fish.track_bounds.detect_start_of_track` /
        :py:func:`pangeo_fish.track_bounds.detect_end_of_track`.
    events : mapping of str to datetime-like, optional
        Other times to draw (e.g. ``{"release": ..., "fish_death": ...}``).
        Defaults to the tagging events of a tag DataTree.
    window, activity_threshold
        See :py:func:`pangeo_fish.track_bounds.flag_records`. Use the values given
        to the detection, so that the shaded records are the ``inactive`` ones it
        used.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on.

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    if events is None:
        events = {}
        if isinstance(tag_log, xr.DataTree) and "tagging_events" in tag_log:
            times = tag_log["tagging_events"].to_dataset()["time"].to_series()
            events = {name: time for name, time in times.items() if pd.notna(time)}

    if isinstance(start, dict):
        start = start.get("start")
    if isinstance(end, dict):
        end = end.get("end")

    df, _ = track_bounds._to_frame(tag_log)
    inactive = track_bounds.flag_records(
        tag_log, window=window, activity_threshold=activity_threshold
    )["inactive"]
    if ax is None:
        fig, ax = plt.subplots(figsize=(14, 4))
    else:
        fig = ax.figure

    ax.plot(df.index, df["pressure"], color="tab:blue", lw=0.6, label="pressure")
    ax.invert_yaxis()
    ax.set_ylabel("pressure (m)")
    ax.fill_between(
        df.index,
        0,
        1,
        where=inactive.to_numpy(),
        transform=ax.get_xaxis_transform(),
        color="0.85",
        label="no vertical activity",
    )
    if "temperature" in df:
        ax_t = ax.twinx()
        ax_t.plot(df.index, df["temperature"], color="tab:red", lw=0.6, alpha=0.7)
        ax_t.set_ylabel("temperature (°C)", color="tab:red")

    for name, time in events.items():
        ax.axvline(pd.Timestamp(time), color="k", ls=":", lw=1)
        ax.annotate(
            name,
            (pd.Timestamp(time), 1.0),
            xycoords=("data", "axes fraction"),
            rotation=90,
            va="top",
            fontsize=8,
        )
    if start is not None:
        ax.axvline(
            track_bounds._timestamp(start),
            color="tab:green",
            ls="--",
            label="suggested start",
        )
    if end is not None:
        ax.axvline(
            track_bounds._timestamp(end),
            color="tab:purple",
            ls="--",
            label="suggested end (tag leaves the water)",
        )
    ax.legend(loc="lower left", fontsize=8)
    return fig
