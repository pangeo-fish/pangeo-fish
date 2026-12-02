import inspect
import json
import os
import re
import sys
import warnings
from importlib.metadata import version
from pathlib import Path

import copernicusmarine
import fsspec
import healpix_geo as hg
import holoviews as hv
import imageio as iio
import intake
import ipywidgets as ipw
import matplotlib.pyplot as plt

# import hvplot.xarray
import movingpandas  # noqa: F401
import numpy as np
import pandas as pd
import pint
import s3fs
import torch
import tqdm
import xarray as xr
import xdggs  # noqa: F401
from healpix_resample import BilinearResampler, CloughTocherResampler
from matplotlib.figure import Figure
from pint_xarray import unit_registry as ureg
from scipy import ndimage
from toolz.dicttoolz import valfilter
from toolz.functoolz import curry  # to change
from xhealpixify import HealpyGridInfo, HealpyRegridder

import pangeo_fish.distributions as distrib
from pangeo_fish.acoustic import emission_probability
from pangeo_fish.cf import bounds_to_bins
from pangeo_fish.dggs import canonical_ellipsoid
from pangeo_fish.diff import diff_z
from pangeo_fish.drycells import _apply_min_water_depth
from pangeo_fish.grid import center_longitude
from pangeo_fish.hmm.estimator import EagerEstimator
from pangeo_fish.hmm.optimize import EagerBoundsSearch
from pangeo_fish.hmm.optimize.scipy import group_sigma_indices
from pangeo_fish.hmm.prediction import (
    FFTGaussian1DHealpix,
    Gaussian1DHealpix,
    GaussianHealpixAnalyse,
    LargeGaussianHealpixAnalyse,
    UpDownGaussian1DHealpix,
)
from pangeo_fish.io import (
    open_copernicus_catalog,
    open_tag,
    prepare_dataset,
    read_stations,
    read_trajectories,
    save_html_hvplot,
    save_trajectories,
)
from pangeo_fish.pdf import combine_emission_pdf, normal
from pangeo_fish.storage import _with_dggs_attrs
from pangeo_fish.tags import (
    adapt_model_time,
    reshape_by_bins,
    select_end_event,
    to_time_slice,
)
from pangeo_fish.utils import ellipsoid_params as _ellipsoid_params
from pangeo_fish.utils import (
    ellipsoid_radius,
    haversine_distance,
    temporal_resolution,
)
from pangeo_fish.visualization import filter_by_states, plot_map, render_frame

__all__ = [
    "to_healpix",
    "earth_radius_from_ellipsoid",
    "reshape_to_2d",
    "load_tag",
    "update_stations",
    "compute_detection_time_intervals",
    "plot_tag",
    "load_model",
    "list_reference_models",
    "compute_diff",
    "open_diff_dataset",
    "regrid_dataset",
    "estimate_refinement_costs",
    "compute_emission_pdf",
    "compute_acoustic_pdf",
    "combine_pdfs",
    "normalize_pdf",
    "stamp_parameter_indices",
    "stamp_parameter_indices_from_mask",
    "hand_test_parameter",
    "create_parameters",
    "optimize_pdf",
    "decode_trajectories",
    "compute_states",
    "plot_trajectories",
    "open_distributions",
    "plot_distributions",
    "render_frames",
    "render_distributions",
]


def _get_package_versions():
    # reference for the chosen key
    # https://cfconventions.org/Data/cf-conventions/cf-conventions-1.12/cf-conventions.html#description-of-file-contents
    return {
        "comment": ", ".join(
            [
                f"{package} == {version(package)}"
                for package in [
                    "pangeo-fish",
                    "healpix-convolution",
                    "xarray",
                    "xhealpixify",
                ]
            ]
        )
    }


def _add_package_versions(ds: xr.Dataset):
    return ds.assign_attrs(ds.attrs | _get_package_versions())


def _plot_in_figure(ds: xr.Dataset, **plot_kwargs) -> Figure:
    """Helper that plots statically ``ds`` in a plt.Figure."""
    fig, ax = plt.subplots()
    ds.plot(**(plot_kwargs | {"ax": ax}))
    return fig


def _rechunk_existing(ds: xr.Dataset, chunks: dict | None) -> xr.Dataset:
    """Rechunk ``ds`` along the dimensions of ``chunks`` that it has."""
    return ds.chunk(
        {dim: size for dim, size in (chunks or {}).items() if dim in ds.dims}
    )


def _save_zarr(ds: xr.Dataset, path: str, storage_options=None):
    """Helper for saving a .zarr array and warning in case of failure."""
    try:
        path_to_zarr = path + ".zarr" if not path.endswith(".zarr") else path
        ds = _with_dggs_attrs(ds)
        ds.to_zarr(
            path_to_zarr, mode="w", storage_options=storage_options, zarr_format=2
        )
    except Exception:
        warnings.warn(
            f'An error occurred when saving a .zarr array to "{path_to_zarr}")',
            RuntimeWarning,
        )


def _inspect_curry_obj(curried_obj):
    """Inspect a curried object and retrieve its args and kwargs."""

    sig = inspect.signature(curried_obj.func)
    # default parameters
    params = {
        k: v.default if v.default is not inspect.Parameter.empty else None
        for k, v in sig.parameters.items()
    }

    # sig.parameters is ordered, so we can add the args of `curried_obj`
    for arg_name, arg_value in zip(sig.parameters.keys(), curried_obj.args):
        params[arg_name] = arg_value

    # finally, updates with the keywords (if any)
    params.update(curried_obj.keywords)
    return params


def _s3_path_to_str(path: Path):
    """Helper function that returns a AWS path with the double slashes (which are removed by Path-like objects)."""
    return re.sub(r"^s3:/([^/])", r"s3://\1", str(path))


def _update_params_dict(factory, params: dict):
    """Inspect ``factory`` (assumed to be a curried object) to get its kw/args, and join ``params`` with the kw/args retreived.

    Note that ``params`` is updated with string representations of the arguments retrieved **except ``cell_ids``**.

    Parameters
    -----------
    factory : Curried object
        It must have the attributes ``func``, ``args``, and ``keywords``
    params : mapping
        The dictionary to update

    Returns
    --------
    params : mapping
        A copy of the updated dictionary `params`
    """

    kwargs = {
        k: str(v)
        for k, v in _inspect_curry_obj(factory).items()
        if k not in ("cell_ids", "blocked_cells")
    }

    return params | {"predictor_factory": {"class": str(factory), "kwargs": kwargs}}


def to_healpix(ds: xr.Dataset) -> xr.Dataset:
    """Helper that loads a Dataset as a HEALPix grid (indexed by ``"cell_ids"``)."""

    attrs_to_keep = ["level", "indexing_scheme", "ellipsoid"]
    cell_ids_attrs = ds["cell_ids"].attrs

    attrs = {
        k: v
        for (k, v) in cell_ids_attrs.items()
        if k in attrs_to_keep and v is not None
    }

    if "ellipsoid" in attrs:
        # a name or, with xdggs 0.7, the parameters of the ellipsoid
        attrs["ellipsoid"] = canonical_ellipsoid(attrs["ellipsoid"])

    if "indexing_scheme" not in attrs.keys():
        attrs["indexing_scheme"] = "nested"
        attrs["grid_name"] = "healpix"
    decoded = ds.dggs.decode({"grid_name": "healpix"} | attrs)
    decoded["cell_ids"].attrs.update(attrs)
    return decoded


def reshape_to_2d(ds: xr.Dataset):
    grid = HealpyGridInfo(level=ds.dggs.grid_info.level)
    return grid.to_2d(ds)


# Replace reshape_to_2d


# --- utilitaires ------------------------------------------------------------
def _np(x):
    return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


def fill_nearest(a, max_dist=None):
    """Fill NaNs with the nearest valid value (distance in pixels)."""
    hole = np.isnan(a)
    if not hole.any() or hole.all():
        return a
    dist, (iy, ix) = ndimage.distance_transform_edt(hole, return_indices=True)
    out = a[iy, ix]
    if max_dist is not None:
        out[dist > max_dist] = np.nan
    return out


# --- conversion HEALPix -> grille 2D ---------------------------------------


def healpix_to_grid(
    da,
    resampler,
    shape,
    coords,
    max_dist=None,
    batch=16,
    min_weight=1e-3,
    fill_inside=True,
):
    """DataArray (..., cells) on HEALPix -> DataArray (..., latitude, longitude).

    The NaN mask is that of the nearest HEALPix cell to each pixel.
    fill_inside=True: fills only the interpolation NaNs *inside* the valid mask.
    """
    # 1) alignement sur les cellules du resampler
    cells = resampler.get_cell_ids().astype("int64")
    cell_dim = "cells"
    if "cell_ids" in da.coords:
        da = da.assign_coords(cell_ids=da["cell_ids"].astype("int64"))
        if "cells" in da.dims:
            da = da.swap_dims({"cells": "cell_ids"})
        cell_dim = "cell_ids"
    da = da.reindex({cell_dim: cells})  # cells not in datas -> NaN (masked)

    da = da.transpose(..., cell_dim)
    batch_dims = [d for d in da.dims if d != cell_dim]

    vals = da.values.reshape(-1, cells.size).astype("float32")
    valid = np.isfinite(vals)
    vals = np.where(valid, vals, 0.0)

    # Nearest cell from each pixel of the grid (N,)
    hi0 = _np(resampler.hi)[:, 0]
    has_cell = hi0 >= 0
    hi0 = np.where(has_cell, hi0, 0)

    out = np.empty((vals.shape[0], *shape), dtype="float32")
    for i in range(0, vals.shape[0], batch):
        v = torch.as_tensor(vals[i : i + batch])
        m = torch.as_tensor(valid[i : i + batch].astype("float32"))
        num = _np(resampler.invert(v))
        den = _np(resampler.invert(m))

        res = np.where(den > min_weight, num / np.maximum(den, min_weight), np.nan)

        # original mask: a pixel is valid if its nearest cell is valid
        pix_valid = valid[i : i + batch][:, hi0] & has_cell[None, :]
        res = res.reshape(-1, *shape)
        pix_valid = pix_valid.reshape(-1, *shape)

        if fill_inside:
            for k in range(res.shape[0]):
                res[k] = fill_nearest(np.where(pix_valid[k], res[k], np.nan), max_dist)
        res[~pix_valid] = np.nan
        out[i : i + batch] = res

    new_shape = [da.sizes[d] for d in batch_dims] + list(shape)
    return xr.DataArray(
        out.reshape(new_shape),
        dims=batch_dims + ["latitude", "longitude"],
        coords={**{d: da[d] for d in batch_dims if d in da.coords}, **coords},
        name=da.name,
    )


def dataset_to_2d(ds, resampler, shape, coords, **kw):
    """Apply the conversio to every variable with cells in coordinate."""
    out = {
        name: healpix_to_grid(da, resampler, shape, coords, **kw)
        for name, da in ds.data_vars.items()
        if "cells" in da.dims or "cell_ids" in da.dims
    }
    return xr.Dataset(out)


def load_tag(*, tag_root: str, tag_name: str, storage_options: dict = None, **kwargs):
    """Load a tag.

    Parameters
    ----------
    tag_root : str
        Path to the folder that contains the tag data under a folder ``tag_name``
    tag_name : str
        Name of the tagged fish (e.g, "A19124"). Notably, It is used to fetch the biologging data from ``{tag_root}/{tag_name}/``
    storage_options : dict, optional
        Dictionary containing storage options for connecting to the S3 bucket

    Returns
    -------
    tag : xarray.DataTree
        The tag
    tag_log : xarray.Dataset
        The DST data (sliced w.r.t released and recapture dates)
    time_slice : slice or like
        Time interval described by the released and recapture dates
    """

    # TODO: should we move the input checking lower (i.e. to open_tag())?
    if not tag_root.startswith("s3://"):
        storage_options = {}
    tag = open_tag(tag_root, tag_name, storage_options)
    tag.attrs.update({"tag_name": tag_name})
    time_slice = to_time_slice(tag["tagging_events/time"])
    tag_log = tag["dst"].ds.sel(time=time_slice).assign_attrs(tag.attrs)
    return tag, tag_log, time_slice


def update_stations(
    *,
    tag: xr.DataTree,
    station_file_uri: str,
    method="merge",
    storage_options={},
    **kwargs,
):
    """Add or replace the acoustic receiver data of a tag.

    Parameters
    ----------
    tag : xarray.DataTree
        The tag to update
    station_file_uri : str
        Path to the ``.csv`` file
    method : str, default: "merge"
        Operation to perform between the current and the new databases:

        - ``merge`` (default): the databases are merged.
        - ``replace``: the current data is replaced by the new one.

    storage_options : mapping, default: {}
        Dictionary containing storage options for connecting to the S3 bucket

    Returns
    -------
    tag : xarray.DataTree
        The updated tag
    """

    if method not in ["merge", "replace"]:
        raise ValueError(f'Unknown method "{method}".')

    if not station_file_uri.endswith(".csv"):
        warnings.warn("`uri` should include the extension `.csv`.", UserWarning)
        station_file_uri += ".csv"

    with fsspec.open(station_file_uri, **storage_options) as file:
        ds = read_stations(file).to_xarray()
    if method == "merge":
        tag["stations"] = tag["stations"].ds.merge(ds)
    else:
        tag["stations"] = ds
    return tag


def plot_tag(
    *,
    tag: xr.DataTree,
    tag_log: xr.Dataset,
    save_html=False,
    target_root=".",
    storage_options: dict = None,
    **kwargs,
):
    """Plot a tag.

    Parameters
    ----------
    tag : xarray.DataTree
        The tag
    tag_log : xarray.Dataset
        The DST data
    save_html : bool, default: False
        Whether to save the plot as a HTML file
    target_root : str, default: "."
        Root of the folder to save ``plot`` as a HMTL file ``tags.html``.
        Only used if ``save_html=True``
    storage_options : mapping, optional
        Dictionary containing storage options for connecting to the S3 bucket.
        Only used if ``save_html=True`` and that the saving is done on a S3 bucket.

    Returns
    -------
    hvplot : holoviews.Overlay
        Interactive plot of the pressure and temperature timeseries of the tag
    """

    width = 1000
    height = 500

    plot = (
        (-tag["dst"].pressure).hvplot().opts(width=width, height=height, color="blue")
        * (-tag_log)
        .pressure.hvplot.scatter(x="time", y="pressure")
        .opts(color="red", size=5, width=width, height=height)
        * (
            (tag["dst"].temperature)
            .hvplot()
            .opts(width=width, height=height, color="blue")
            * (tag_log)
            .temperature.hvplot.scatter(x="time", y="temperature")
            .opts(color="red", size=5, width=width, height=height)
        )
    )  # type: hv.Overlay
    if save_html:
        try:
            path_to_html = Path(target_root) / "tags.html"
            # ensure the path is created (if needed) in case of local saving
            if storage_options is None:
                path_to_html.parent.mkdir(parents=True, exist_ok=True)
                str_path = str(path_to_html)
            else:
                str_path = _s3_path_to_str(path_to_html)
            save_html_hvplot(plot, str_path, storage_options=storage_options)
        except Exception as e:
            warnings.warn(
                "An error occurred when saving the Holoview plot of the tag:\n"
                + str(e),
                category=UserWarning,
            )
    return plot


def _open_intake_catalog(yaml_url: str, chunks: dict = None):
    """Open an intake catalog.

    Parameters
    ----------
    yaml_url : str
    yaml_url : str
        Path to the ``.yaml`` file
    chunks : dict, optional
        How to chunk the data

    Returns
    -------
    model : xarray.Dataset
        A dataset with the (notable) variables ``TEMP``, ``XE`` and ``H0``
    """
    cat = intake.open_catalog(yaml_url)
    model = open_copernicus_catalog(cat, chunks)
    return model


_COPERNICUS_GLOBAL_6H = "cmems_mod_glo_phy-thetao_anfc_0.083deg_PT6H-i"

# Products whose temperature, SSH and static fields live in separate Copernicus
# Marine datasets. Key: temperature ``dataset_id``; value: (SSH ``dataset_id``,
# static ``dataset_id``, static ``dataset_part``). All of them expose
# ``deptho`` and ``mask`` in the ``bathy`` part of the static dataset.
_COPERNICUS_SPLIT_PRODUCTS = {
    # IBI reanalysis, daily
    "cmems_mod_ibi_phy-temp_my_0.027deg_P1D-m": (
        "cmems_mod_ibi_phy-ssh_my_0.027deg_P1D-m",
        "cmems_mod_ibi_phy_my_0.027deg-3D_static",
        "bathy",
    ),
    # IBI analysis/forecast, hourly 3D (``zos`` only in the 2D dataset)
    "cmems_mod_ibi_phy_anfc_0.027deg-3D_PT1H-m": (
        "cmems_mod_ibi_phy_anfc_0.027deg-2D_PT1H-m",
        "cmems_mod_ibi_phy_anfc_0.027deg-3D_static",
        "bathy",
    ),
    # North-West European Shelf analysis/forecast, hourly 3D
    "cmems_mod_nws_phy-tem_anfc_1.5km-3D_PT1H-i": (
        "cmems_mod_nws_phy-ssh_anfc_1.5km-2D_PT1H-i",
        "cmems_mod_nws_phy_anfc_1.5km_static",
        "bathy",
    ),
    # Global analysis/forecast (1/12 deg, from 2022-06-01), daily mean 3D.
    "cmems_mod_glo_phy-thetao_anfc_0.083deg_P1D-m": (
        "cmems_mod_glo_phy_anfc_0.083deg_P1D-m",
        "cmems_mod_glo_phy_anfc_0.083deg_static",
        "bathy",
    ),
    # Global analysis/forecast, 6-hourly instantaneous 3D. There is no 6-hourly
    # ``zos``: SSH comes from the hourly-mean 2D dataset (surface ``thetao``
    # only), stamped on the hour, and is sampled at the temperature times.
    _COPERNICUS_GLOBAL_6H: (
        "cmems_mod_glo_phy_anfc_0.083deg_PT1H-m",
        "cmems_mod_glo_phy_anfc_0.083deg_static",
        "bathy",
    ),
}


def _vertical_coordinate(dataset_id: str) -> str:
    """Vertical coordinate of a Copernicus Marine physics product.

    - ``"zstar"``: IBI (reanalysis and analysis/forecast). The levels stretch
      with the sea surface (IBI QUIDs: z* levels; the IBI PUM says
      "geopotential levels"), so a level never lies above the surface.
    - ``"nws"``: North-West Shelf. The first level (``depth = 0``) is the
      model's surface layer; the deeper levels are interpolated to fixed
      depths below mean sea level (NWS PUM 3.0).
    - ``"geopotential"``: all other products (fixed depths below mean sea level).
    """
    if "_ibi_" in dataset_id:
        return "zstar"
    if "_nws_" in dataset_id:
        return "nws"
    return "geopotential"


def _set_dynamic_depth(model: xr.Dataset, vertical_coordinate: str) -> xr.Dataset:
    """Depth of each model level below the instantaneous surface.

    ``"geopotential"`` keeps ``depth + XE``. ``"zstar"`` uses
    ``depth * (H0 + XE) / H0``. ``"nws"`` keeps ``depth + XE`` except for the
    surface level (``depth == 0``), which stays at 0.
    """
    if vertical_coordinate == "geopotential":
        return model
    depth, XE, H0 = model["depth"], model["XE"], model["H0"]
    if vertical_coordinate == "zstar":
        # stretch factor of the water column; 0 for dry cells, NaN on land
        stretch = ((H0 + XE) / H0.where(H0 > 0)).clip(min=0)
        dynamic = depth * stretch
    elif vertical_coordinate == "nws":
        dynamic = xr.where(depth == 0, 0.0, depth + XE).where(H0.notnull())
    else:
        raise ValueError(f"unknown vertical coordinate: {vertical_coordinate!r}")
    dims = model["dynamic_depth"].dims
    attrs = model["dynamic_depth"].attrs | {"vertical_coordinate": vertical_coordinate}
    return model.assign(
        dynamic_depth=dynamic.transpose(*dims).assign_attrs(attrs)
    ).assign_attrs(vertical_coordinate=vertical_coordinate)


def _resolve_copernicus_datasets(dataset_id: str):
    """Return temperature, SSH, static IDs and the optional static part.

    Products listed in ``_COPERNICUS_SPLIT_PRODUCTS`` have an explicit
    split-product mapping; other products retain the existing
    combined-dataset/static convention.
    """
    if dataset_id in _COPERNICUS_SPLIT_PRODUCTS:
        ssh_id, static_id, static_part = _COPERNICUS_SPLIT_PRODUCTS[dataset_id]
        return dataset_id, ssh_id, static_id, static_part
    return dataset_id, dataset_id, dataset_id.rsplit("_", 1)[0] + "_static", None


def _copernicus_is_subdaily(dataset_id: str) -> bool:
    """Whether ``dataset_id`` has a sub-daily time step (``PT1H``, ``PT6H``, ...).

    Copernicus Marine encodes the step as an ISO 8601 duration followed by
    ``-m`` (mean) or ``-i`` (instantaneous), e.g. ``..._PT6H-i``.
    """
    return re.search(r"[_-]PT\d+[HM]-[mi]$", dataset_id) is not None


def _copernicus_time_bounds(dataset_id, time_slice, tag_log):
    """Return ``start_datetime`` and ``end_datetime`` for ``open_dataset``.

    Daily products are bounded at day resolution. Sub-daily products (hourly,
    6-hourly, ...) are bounded at second resolution; as for ``xarray`` partial
    string indexing, a ``stop``
    given as a date (e.g. ``"2021-06-03"``) includes that whole day.
    """
    subdaily = _copernicus_is_subdaily(dataset_id)
    unit = "s" if subdaily else "D"
    if time_slice is not None and time_slice.start is not None:
        start = np.datetime64(time_slice.start)
        stop = np.datetime64(time_slice.stop)
        if subdaily and np.datetime_data(stop.dtype)[0] == "D":
            stop = stop + np.timedelta64(1, "D") - np.timedelta64(1, "s")
    elif tag_log is not None:
        start, stop = tag_log.time.values[0], tag_log.time.values[-1]
    else:
        raise ValueError("Either `time_slice` or `tag_log` must be provided.")
    return (
        np.datetime_as_string(start, unit=unit),
        np.datetime_as_string(stop, unit=unit),
    )


def _copernicus_requests(dataset_id: str):
    """Datasets, parts and variables that :func:`load_model` opens.

    Returns a list of ``(dataset_id, part, variables)``: the temperature
    dataset first (with ``zos`` when SSH is in the same dataset), then the
    separate SSH dataset if any, and the static dataset last. It follows
    :func:`_resolve_copernicus_datasets`, as :func:`_open_copernicus_model`
    does, and :func:`list_reference_models` uses it to check what
    ``load_model`` needs.
    """
    temperature_id, ssh_id, static_id, static_part = _resolve_copernicus_datasets(
        dataset_id
    )
    if ssh_id == temperature_id:
        requests = [(temperature_id, None, ["thetao", "zos"])]
    else:
        requests = [(temperature_id, None, ["thetao"]), (ssh_id, None, ["zos"])]
    return requests + [(static_id, static_part, ["deptho", "mask"])]


def _align_copernicus_coordinates(reference, other, dataset_id):
    """Accept roundoff only; never interpolate spatial or temporal coordinates."""
    for name in ("latitude", "longitude", "depth", "time"):
        if name not in reference.coords or name not in other.coords:
            if name in ("latitude", "longitude"):
                raise ValueError(
                    f"Copernicus dataset {dataset_id!r} is missing {name!r}."
                )
            continue
        expected, actual = reference[name], other[name]
        if (
            expected.dims != (name,)
            or actual.dims != (name,)
            or expected.shape != actual.shape
            or not expected.size
            or not expected.to_index().is_unique
            or not actual.to_index().is_unique
        ):
            raise ValueError(
                f"Copernicus dataset {dataset_id!r}: incompatible {name} grid."
            )
        if np.array_equal(expected.values, actual.values):
            continue
        # Horizontal tolerance is < 1.2 m, far below these model grid spacings.
        # Depth tolerance accommodates float32/float64 encodings of model levels.
        if name == "time" or not np.allclose(
            expected.values,
            actual.values,
            rtol=1e-6 if name == "depth" else 0,
            atol=1e-6 if name == "depth" else 1e-5,
            equal_nan=False,
        ):
            raise ValueError(
                f"Copernicus dataset {dataset_id!r}: {name} grid differs from "
                "temperature; explicit alignment is required."
            )
        other = other.assign_coords({name: expected})
    return other


def _warn_if_period_clipped(dataset_id, times, start_datetime, end_datetime):
    """Warn when the data returned starts later or ends earlier than requested."""
    if not len(times):
        return
    first, last = times[0], times[-1]
    # one time step of tolerance: a date-only bound need not hit a data time
    step = times[1] - times[0] if len(times) > 1 else np.timedelta64(0, "s")
    if (
        first - np.datetime64(start_datetime) > step
        or np.datetime64(end_datetime) - last > step
    ):
        warnings.warn(
            f"Copernicus dataset {dataset_id!r} only covers "
            f"{np.datetime_as_string(first, unit='s')} to "
            f"{np.datetime_as_string(last, unit='s')}, which is narrower than the "
            f"requested period ({start_datetime} to {end_datetime}); the model "
            "is restricted to the period covered.",
            category=UserWarning,
        )


def _check_temperature_coverage(model, dataset_id):
    """Fail or warn when sea cells of the requested area have no temperature.

    Some 3D products cover a smaller area than their static fields and sea
    surface height (the IBI hourly 3D product stops near 51.5° N, 3.1° E, before
    the Western Scheldt). The bathymetry then marks sea cells whose ``TEMP`` is
    NaN, and every later step would silently get no data there. Coverage does
    not change with time, so the first time step of the top level is checked.
    """
    if "time" not in model["TEMP"].dims or not model.sizes["time"]:
        return
    sea = model["H0"].notnull()
    temp = model["TEMP"].isel(time=0, depth=0).notnull()
    counts = xr.Dataset(
        {
            "sea": sea.sum(),
            "temp": (temp & sea).sum(),
            "missing": (sea & ~temp).sum(),
            "lat_covered": (temp & sea).any("lon"),
            "lon_covered": (temp & sea).any("lat"),
        }
    ).compute()
    n_sea, n_temp, n_missing = (int(counts[k]) for k in ["sea", "temp", "missing"])
    if n_sea == 0 or n_missing == 0:
        return
    if n_temp == 0:
        raise ValueError(
            f"Copernicus dataset {dataset_id!r} has no temperature in the requested"
            f" area ({n_sea} sea cells, all NaN): the 3D product does not cover it."
            " Choose a product that covers the area, see the Copernicus model"
            " documentation (copernicus-models)."
        )
    lat = counts["lat"].values[counts["lat_covered"].values]
    lon = counts["lon"].values[counts["lon_covered"].values]
    extent = f"lat {lat.min():.2f} to {lat.max():.2f}, lon {lon.min():.2f} to {lon.max():.2f}"
    warnings.warn(
        f"Copernicus dataset {dataset_id!r} has no temperature in {n_missing} of"
        f" {n_sea} sea cells of the requested area; the cells with temperature lie"
        f" within {extent}. The 3D product may not cover the whole area.",
        category=UserWarning,
    )


def _sample_ssh_at_times(temperature, ssh, dataset_id):
    """Restrict both fields to their common period and match exact timestamps."""
    index = ssh.get_index("time")
    common = (
        temperature.sel(time=slice(index.min(), index.max()))
        if len(index)
        else temperature.isel(time=slice(0, 0))
    )
    times = common["time"].values
    if not len(times):
        raise ValueError(
            f"Copernicus dataset {dataset_id!r}: no overlapping temperature and SSH times."
        )
    if not index.is_unique or not pd.Index(times).isin(index).all():
        raise ValueError(
            f"Copernicus dataset {dataset_id!r}: SSH times do not include all "
            "temperature times."
        )
    if len(times) < temperature.sizes["time"]:
        warnings.warn(
            f"Copernicus dataset {dataset_id!r}: temperature and SSH only overlap "
            f"from {np.datetime_as_string(times[0], unit='s')} to "
            f"{np.datetime_as_string(times[-1], unit='s')}; the model is "
            "restricted to this period.",
            UserWarning,
        )
    return common, ssh.sel(time=times)


def _mask_land_depth(static):
    """Set ``deptho`` to NaN on land.

    Some products (e.g. the North-West European Shelf analysis/forecast) store
    a depth value on land cells, which are then masked out in ``mask`` only.
    ``mask`` is positive on ocean cells and NaN or zero on land.
    """
    mask = static["mask"]
    ocean = (mask.isel(depth=0, drop=True) if "depth" in mask.dims else mask) > 0
    return static.assign(deptho=static["deptho"].where(ocean))


def _open_copernicus_model(
    copernicus_model_name: str,
    bbox: dict[str, tuple[float, float]],
    time_slice: slice,
    tag_log: xr.Dataset = None,
    Username=None,
    Password=None,
):
    """Open a Copernicus Marine dataset and merge it with its static fields.

    Parameters
    ----------
    copernicus_model_name : str
        Copernicus Marine ``dataset_id`` for the physics product (e.g.
        ``"cmems_mod_glo_phy_my_0.083deg_P1D-m"``). The matching static
        product is opened to retrieve ``deptho`` and ``mask``. The IBI daily
        reanalysis, the hourly (``PT1H``) 3D IBI and North-West European
        Shelf analysis/forecast products and the global analysis/forecast
        daily (``P1D-m``) and 6-hourly (``PT6H-i``) temperature products
        resolve separate temperature/SSH IDs and static ``bathy`` fields
        internally; callers still provide just the temperature ID. Sub-daily
        products are requested at second resolution; when the SSH product has
        a finer step (global: hourly-mean ``zos`` for 6-hourly temperature),
        SSH is sampled at the temperature times.
    bbox : dict
        Spatial boundaries with keys ``longitude`` and ``latitude``.
    time_slice : slice
        Time slice used to bound ``start_datetime`` / ``end_datetime`` (day
        resolution for daily products, second resolution for sub-daily ones). If
        ``None``, the full extent of ``tag_log`` is used.
    tag_log : xarray.Dataset, optional
        DST data; used as fallback when ``time_slice`` is ``None``.

    Returns
    -------
    model : xarray.Dataset
        Dataset with ``TEMP``, ``XE`` and ``H0`` (via :func:`prepare_dataset`).
    """
    temperature_id, ssh_id, static_id, static_part = _resolve_copernicus_datasets(
        copernicus_model_name
    )

    start_datetime, end_datetime = _copernicus_time_bounds(
        temperature_id, time_slice, tag_log
    )

    spatial = dict(
        minimum_longitude=bbox["longitude"][0],
        maximum_longitude=bbox["longitude"][1],
        minimum_latitude=bbox["latitude"][0],
        maximum_latitude=bbox["latitude"][1],
        username=Username,
        password=Password,
    )
    temporal = dict(start_datetime=start_datetime, end_datetime=end_datetime)

    def open_fields(dataset_id, variables, **options):
        ds = copernicusmarine.open_dataset(
            dataset_id=dataset_id, variables=variables, **spatial, **options
        )
        missing = set(variables) - set(ds.data_vars)
        if missing:
            raise ValueError(
                f"Copernicus dataset {dataset_id!r} is missing required variables "
                f"{sorted(missing)}; available variables: {list(ds.data_vars)}."
            )
        return ds[variables]

    split = temperature_id != ssh_id
    temperature = open_fields(
        temperature_id, ["thetao"] if split else ["thetao", "zos"], **temporal
    )
    if split:
        if "time" not in temperature.coords:
            raise ValueError(
                f"Copernicus dataset {temperature_id!r}: missing time coordinate."
            )
        # The temperature product may start later than the SSH one (and than the
        # requested period): request SSH over the temperature time range only.
        temperature_times = temperature["time"].values
        if not len(temperature_times):
            raise ValueError(
                f"Copernicus dataset {temperature_id!r}: no temperature times in the requested period."
            )
        _warn_if_period_clipped(
            temperature_id, temperature_times, start_datetime, end_datetime
        )
        unit = "s" if _copernicus_is_subdaily(temperature_id) else "D"
        ssh_temporal = dict(
            start_datetime=np.datetime_as_string(temperature_times[0], unit=unit),
            end_datetime=np.datetime_as_string(temperature_times[-1], unit=unit),
        )
        ssh = open_fields(ssh_id, ["zos"], **ssh_temporal)
        if "time" not in ssh.coords:
            raise ValueError(f"Copernicus dataset {ssh_id!r}: missing time coordinate.")
        if ssh.sizes.get("depth") == 1:
            # global PT1H-m stores the 2D ``zos`` on its single surface level
            ssh = ssh.isel(depth=0, drop=True)
        if temperature_id == _COPERNICUS_GLOBAL_6H:
            temperature, ssh = _sample_ssh_at_times(temperature, ssh, ssh_id)
        datasets = [
            temperature,
            _align_copernicus_coordinates(temperature, ssh, ssh_id),
        ]
    else:
        datasets = [temperature]

    # IBI 202511 catalogue: bathy contains deptho(latitude, longitude) and
    # mask(depth, latitude, longitude), as well as unused deptho_lev.
    static_options = {"dataset_part": static_part} if static_part else {}
    static = open_fields(static_id, ["deptho", "mask"], **static_options)
    static = _mask_land_depth(static)
    datasets.append(_align_copernicus_coordinates(temperature, static, static_id))
    ds_all = xr.merge(datasets, compat="no_conflicts", join="exact")
    ds_all = ds_all.rename({"latitude": "lat", "longitude": "lon"})
    model = _set_dynamic_depth(
        prepare_dataset(ds_all), _vertical_coordinate(temperature_id)
    )
    _check_temperature_coverage(model, temperature_id)
    return model


def _open_parquet_model(parquet_url: str, remote_options=None):
    """Open a ``.parq`` dataset assembled with ``virtualzarr``.

    Parameters
    ----------
    parquet_url : str
        Path to the ``.parq`` folders

    Returns
    -------
    model : xarray.Dataset
        The dataset found
    """

    if remote_options is None:
        remote_options = {"anon": False}
    reference_ds = xr.open_dataset(
        parquet_url,
        engine="kerchunk",
        chunks={},
        storage_options={"remote_options": remote_options},
    )
    depth = reference_ds.coords["depth"].values.copy()
    depth[0] = 0.0
    reference_ds = reference_ds.assign_coords(depth=depth)
    return reference_ds


def _open_zarr_model(zarr_url: str, remote_options=None, variable_names=None):
    """Open a ``.zarr`` store holding a reference model on a regular lat/lon grid.

    Parameters
    ----------
    zarr_url : str
        Path or URL of the ``.zarr`` store
    remote_options : dict, optional
        Options passed to the filesystem (``storage_options``) for remote stores.
    variable_names : mapping of str to str, optional
        Maps the names used in the store to ``"TEMP"``, ``"XE"`` and ``"H0"``
        (see :func:`pangeo_fish.io.prepare_dataset`). By default, the store must use
        the Copernicus Marine names ``thetao``, ``zos`` and ``deptho``.

    Returns
    -------
    model : xarray.Dataset
        The dataset, with the variables ``TEMP``, ``XE`` and ``H0``.

    Notes
    -----
    If the store has a variable named ``land`` (boolean, or 0/1), the bathymetry is
    set to NaN where it is true (so that land is excluded from the ocean mask), and
    ``land`` is dropped.

    Raises
    ------
    ValueError
        If the store has no ``time`` coordinate.
    """
    ds = xr.open_zarr(zarr_url, storage_options=remote_options or None)
    # the encoding of a zarr v3 store (serializer, ...) can make a later
    # ``to_zarr`` with another ``zarr_format`` fail
    ds = ds.drop_encoding()

    if variable_names is None:
        variable_names = {"thetao": "TEMP", "zos": "XE", "deptho": "H0"}
    h0 = next((k for k, v in variable_names.items() if v == "H0"), None)
    if "land" in ds.variables and h0 in ds.variables:
        # ``~`` on an integer 0/1 mask would give -1/-2 (all true): make it boolean
        land = ds["land"].fillna(0).astype(bool)
        ds[h0] = ds[h0].where(~land)
        ds = ds.drop_vars("land")

    if "time" not in ds.variables:
        raise ValueError(
            f"The zarr store {zarr_url!r} has no ``time`` coordinate, "
            f"found: {list(ds.coords)}."
        )
    # depending on the zarr version, the time may be opened as ``datetime64[us]``
    ds = ds.assign_coords(time=ds["time"].astype("datetime64[ns]"))
    return prepare_dataset(ds, names=variable_names)


def load_model(
    *,
    uri: str = None,
    tag_log: xr.Dataset,
    time_slice: slice,
    bbox: dict[str, tuple[float, float]],
    chunk_time=24,
    remote_options=None,
    copernicus_model_name: str = "cmems_mod_glo_phy_my_0.083deg_P1D-m",
    Username=None,
    Password=None,
    variable_names: dict[str, str] | None = None,
) -> xr.Dataset:
    """Load and prepare a reference model.

    Parameters
    ----------
    uri : str, optional
        Path to the data — an intake catalog (ending with ``.yaml``), a
        parquet array (ending with ``.parq``) or a ``.zarr`` store. If ``None``, the
        model is fetched directly from the Copernicus Marine Service using
        ``copernicus_model_name``.
    tag_log : xarray.Dataset
        The DST data
    time_slice : slice
        Time slice to sample the model from. For sub-daily Copernicus products,
        a date-only stop includes the entire day.
    bbox : dict
        Spatial boundaries indexed by their coordinates (i.e, ``longitude`` and ``latitude``) as well as the maximum depth indexed by ``max_depth``.
    chunk_time : int, default: 24
        Chunk size for the time dimension
    copernicus_model_name : str, default: ``"cmems_mod_glo_phy_my_0.083deg_P1D-m"``
        Copernicus Marine ``dataset_id`` used when ``uri`` is ``None``.
    variable_names : mapping of str to str, optional
        Only for a ``.zarr`` store. Maps the names of the temperature, sea surface
        height and bathymetry variables of the store to ``"TEMP"``, ``"XE"`` and
        ``"H0"``, e.g. ``{"temp": "TEMP", "elev": "XE", "bathymetry": "H0"}``.
        By default, the store must use the Copernicus Marine names (``thetao``,
        ``zos`` and ``deptho``).

    Returns
    -------
    model : xarray.Dataset
        The subset data
    """

    if uri is None:
        model = _open_copernicus_model(
            copernicus_model_name,
            bbox=bbox,
            time_slice=time_slice,
            tag_log=tag_log,
            Username=Username,
            Password=Password,
        )
    elif uri.endswith(".yaml"):
        model = _open_intake_catalog(
            uri, chunks={"time": 8, "lat": -1, "lon": -1, "depth": -1}
        )
    elif uri.rstrip("/").endswith((".parq", ".parquet", ".json")):
        reference_ds = _open_parquet_model(uri, remote_options=remote_options)
        model = prepare_dataset(reference_ds)
    elif uri.rstrip("/").endswith(".zarr"):
        model = _open_zarr_model(
            uri, remote_options=remote_options, variable_names=variable_names
        )
    else:
        raise ValueError(
            'Only intake catalogs, "parquet" data, ".zarr" stores or `uri=None` (Copernicus Marine) can be loaded.'
        )

    # Sub-daily Copernicus data are already bounded by the requested timestamps.
    # Applying adapt_model_time here would cut a date-only stop back to midnight.
    if uri is not None or not _copernicus_is_subdaily(copernicus_model_name):
        model = model.sel(time=adapt_model_time(time_slice))
    reference_model = (
        model.sel(lat=slice(*bbox["latitude"]), lon=slice(*bbox["longitude"])).pipe(
            lambda ds: ds.sel(
                depth=slice(None, (bbox["max_depth"] - ds["XE"].min()).compute())
            )
        )
    ).chunk({"time": chunk_time, "lat": -1, "lon": -1, "depth": -1})
    return reference_model


#: Default candidates for :func:`list_reference_models`: daily-mean 3D
#: potential temperature datasets (``dataset_id`` -> ``product_id``).
_REFERENCE_MODEL_CANDIDATES = {
    "cmems_mod_glo_phy_my_0.083deg_P1D-m": "GLOBAL_MULTIYEAR_PHY_001_030",
    "cmems_mod_ibi_phy-temp_my_0.027deg_P1D-m": "IBI_MULTIYEAR_PHY_005_002",
    "cmems_mod_nws_phy-t_my_7km-3D_P1D-m": "NWSHELF_MULTIYEAR_PHY_004_009",
    "cmems_mod_med_phy-temp_my_4.2km_P1D-m": "MEDSEA_MULTIYEAR_PHY_006_004",
    "cmems_mod_bal_phy_my_P1D-m": "BALTICSEA_MULTIYEAR_PHY_003_011",
    "cmems_mod_glo_phy-thetao_anfc_0.083deg_P1D-m": "GLOBAL_ANALYSISFORECAST_PHY_001_024",
    "cmems_mod_ibi_phy_anfc_0.027deg-3D_P1D-m": "IBI_ANALYSISFORECAST_PHY_005_001",
    "cmems_mod_nws_phy-tem_anfc_1.5km-3D_P1D-m": "NWSHELF_ANALYSISFORECAST_PHY_004_013",
}

_KM_PER_DEGREE = 111.32

_REFERENCE_MODEL_COLUMNS = [
    "dataset_id",
    "product_id",
    "version",
    "lon_step",
    "lat_step",
    "dx_km",
    "dy_km",
    "lon_range",
    "lat_range",
    "time_start",
    "time_end",
    "bbox_share",
    "covers_bbox",
    "covers_period",
    "load_model",
    "note",
]


def _describe_version(dataset):
    """Version that ``copernicusmarine.open_dataset`` opens by default.

    ``copernicusmarine`` sorts the versions of each described dataset so that
    the default one comes first (released before not yet released, not
    retired before retired, then the largest label), and ``open_dataset``
    without ``dataset_version`` takes that first version. During a version
    transition the largest label may not be the default yet, so do not
    compare labels here.
    """
    return dataset.versions[0]


def _describe_part(version, name=None):
    """Part opened like ``copernicusmarine``: ``name``, else the first part.

    As for versions, the toolbox sorts parts so that the default one comes
    first. Returns ``None`` if ``name`` is not a part of ``version``.
    """
    if name is not None:
        return next((part for part in version.parts if part.name == name), None)
    return version.parts[0]


def _describe_variables(part):
    """Variables of the ARCO service of a described part, by short name."""
    for service in part.services:
        if service.service_name in ("arco-geo-series", "static-arco"):
            return {variable.short_name: variable for variable in service.variables}
    return {}


def _coordinate_extent(coordinate):
    """Return ``(minimum, maximum, step)`` of a described coordinate."""
    values = coordinate.values
    if coordinate.minimum_value is not None and coordinate.maximum_value is not None:
        minimum, maximum = coordinate.minimum_value, coordinate.maximum_value
    elif values:
        minimum, maximum = min(values), max(values)
    else:
        return None, None, None
    step = coordinate.step
    if step is None and values and len(values) > 1:
        step = float(np.median(np.abs(np.diff(np.sort(values)))))
    return float(minimum), float(maximum), None if step is None else float(step)


def _describe_time(value, unit):
    """Convert a described time value (e.g. ``milliseconds since 1970...``)."""
    name, _, epoch = (unit or "milliseconds since 1970-01-01").partition(" since ")
    epoch = pd.Timestamp(epoch.split("Z")[0].strip() or "1970-01-01")
    units = {"milliseconds": "ms", "seconds": "s", "minutes": "min", "hours": "h"}
    return epoch + pd.to_timedelta(value, unit=units.get(name.strip(), "ms"))


def _bbox_share(bbox, lon_range, lat_range):
    """Area-weighted share of ``bbox`` inside the model lon/lat extent."""
    (lon0, lon1), (lat0, lat1) = bbox["longitude"], bbox["latitude"]
    if lon_range[1] - lon_range[0] >= 359:  # global grid: any longitude
        lon_overlap = lon1 - lon0
    else:
        lon_overlap = max(0.0, min(lon1, lon_range[1]) - max(lon0, lon_range[0]))
    lat_low, lat_high = max(lat0, lat_range[0]), min(lat1, lat_range[1])
    if lat_high <= lat_low or lon1 <= lon0 or lat1 <= lat0:
        return 0.0

    def band(low, high):
        return np.sin(np.deg2rad(high)) - np.sin(np.deg2rad(low))

    share = lon_overlap / (lon1 - lon0) * band(lat_low, lat_high) / band(lat0, lat1)
    return float(np.clip(share, 0, 1))


def _load_model_support(dataset_id, catalogue):
    """Whether ``load_model`` can open ``dataset_id`` (catalogue check only).

    ``catalogue`` maps ``dataset_id`` to described datasets of the same
    product. Returns ``(supported, note)``.
    """
    requests = _copernicus_requests(dataset_id)
    temperature_id = requests[0][0]
    for required_id, part_name, variables in requests:
        if required_id not in catalogue:
            return False, f"companion dataset {required_id!r} not found"
        part = _describe_part(_describe_version(catalogue[required_id]), part_name)
        if part is None:
            return False, f"{required_id!r} has no part {part_name!r}"
        missing = sorted(set(variables) - set(_describe_variables(part)))
        if missing == ["zos"] and required_id == temperature_id:
            return False, (
                "no zos in this dataset (load_model maps a separate SSH dataset "
                "only for the IBI reanalysis)"
            )
        if missing:
            return False, f"{required_id!r} lacks {', '.join(missing)}"
    return True, ""


def _reference_model_row(dataset_id, catalogue, bbox, start, stop):
    """Coverage of ``bbox`` and ``[start, stop]`` by one described dataset.

    ``catalogue`` maps ``dataset_id`` to described datasets of its product.
    Returns the table columns other than ``dataset_id`` and ``product_id``.
    """
    if dataset_id not in catalogue:
        return {"note": "dataset not found in product"}
    version = _describe_version(catalogue[dataset_id])
    variables = _describe_variables(_describe_part(version))
    if "thetao" not in variables:
        return {"note": "no thetao variable"}
    coords = {c.coordinate_id: c for c in variables["thetao"].coordinates}
    lon_min, lon_max, lon_step = _coordinate_extent(coords["longitude"])
    lat_min, lat_max, lat_step = _coordinate_extent(coords["latitude"])
    time_min, time_max, _ = _coordinate_extent(coords["time"])
    unit = coords["time"].coordinate_unit
    time_start = _describe_time(time_min, unit)
    time_end = _describe_time(time_max, unit)
    share = _bbox_share(bbox, (lon_min, lon_max), (lat_min, lat_max))
    supported, note = _load_model_support(dataset_id, catalogue)
    mid_lat = np.deg2rad(np.mean(bbox["latitude"]))
    return {
        "version": version.label,
        "lon_step": lon_step,
        "lat_step": lat_step,
        "dx_km": lon_step * _KM_PER_DEGREE * np.cos(mid_lat),
        "dy_km": lat_step * _KM_PER_DEGREE,
        "lon_range": (lon_min, lon_max),
        "lat_range": (lat_min, lat_max),
        "time_start": time_start.normalize(),
        "time_end": time_end.normalize(),
        "bbox_share": share,
        "covers_bbox": share >= 0.999,
        "covers_period": bool(time_start <= start and time_end >= stop),
        "load_model": supported,
        "note": note,
    }


def _describe_product(product_id):
    """Described datasets of ``product_id`` by ``dataset_id``, or the error.

    Only a missing product and network failures (``requests`` errors are
    ``OSError``) are reported as a row note; any other error, such as a
    change in the shape of the ``describe`` response, is raised.
    """
    try:
        described = copernicusmarine.describe(
            product_id=product_id, disable_progress_bar=True
        )
    except (copernicusmarine.ProductNotFound, OSError) as error:
        return error
    return {
        dataset.dataset_id: dataset
        for product in described.products
        for dataset in product.datasets
    }


def list_reference_models(
    *,
    bbox: dict[str, tuple[float, float]],
    time_slice: slice,
    candidates: dict[str, str] = None,
) -> pd.DataFrame:
    """List Copernicus Marine reference models covering a bbox and a period.

    Only catalogue metadata is read (:func:`copernicusmarine.describe`), so no
    login is required and no data is downloaded.

    Parameters
    ----------
    bbox : dict
        Spatial boundaries with keys ``longitude`` and ``latitude`` (degrees,
        longitudes in ``[-180, 180]``). Other keys (``max_depth``) are ignored.
    time_slice : slice
        Period of the tag, e.g. ``slice("2023-05-03", "2023-06-08")``.
    candidates : dict, optional
        Mapping of ``dataset_id`` to ``product_id`` to check. Defaults to the
        daily 3D temperature datasets of the GLORYS, IBI, NWS, MED and BAL
        reanalyses and of the GLO, IBI and NWS analysis/forecast products.

    Returns
    -------
    table : pandas.DataFrame
        One row per dataset with the default ``version`` (the one
        ``copernicusmarine.open_dataset`` opens), the grid spacing
        (``lon_step``/``lat_step`` in degrees, ``dx_km``/``dy_km`` at the bbox
        centre latitude), the time coverage, ``bbox_share`` (area-weighted
        share of the bbox inside the model extent), ``covers_bbox``,
        ``covers_period``, ``load_model`` (whether :func:`load_model` can open
        it directly with ``copernicus_model_name``) and a ``note``. Rows are
        sorted with full coverage and finest grids first.

    Notes
    -----
    Coverage uses the rectangular lon/lat extent of the grid cell centres. It
    does not account for land, so a fully "covered" bbox can still contain
    few ocean cells. ``load_model`` support is a catalogue check (companion
    SSH and static datasets and required variables exist), not a test open.
    """
    if candidates is None:
        candidates = _REFERENCE_MODEL_CANDIDATES
    start = pd.Timestamp(time_slice.start).normalize()
    stop = pd.Timestamp(time_slice.stop).normalize()

    catalogues = {}
    rows = []
    for dataset_id, product_id in candidates.items():
        if product_id not in catalogues:
            catalogues[product_id] = _describe_product(product_id)
        catalogue = catalogues[product_id]
        if isinstance(catalogue, Exception):
            details = {"note": f"describe failed: {catalogue}"}
        else:
            details = _reference_model_row(dataset_id, catalogue, bbox, start, stop)
        rows.append({"dataset_id": dataset_id, "product_id": product_id} | details)

    table = pd.DataFrame(rows).reindex(columns=_REFERENCE_MODEL_COLUMNS)
    for name in ("covers_bbox", "covers_period", "load_model"):
        # ``fillna`` on an object column warns about silent downcasting (pandas 2.2)
        table[name] = table[name].eq(True)
    table = table.assign(_area=table["dx_km"] * table["dy_km"])
    table = table.sort_values(
        ["covers_period", "covers_bbox", "bbox_share", "_area"],
        ascending=[False, False, False, True],
        na_position="last",
        kind="stable",
    )
    return table.drop(columns="_area").reset_index(drop=True)


def compute_diff(
    *,
    reference_model: xr.Dataset,
    tag_log: xr.Dataset,
    relative_depth_threshold: float,
    chunk_time=24,
    min_water_depth: float | str | None = "auto",
    plot=False,
    save=False,
    target_root=".",
    storage_options: dict = None,
    **kwargs,
):
    """Compute the difference between the reference model and the DST data of a tag.
    Optionally, the dataset can be saved and plotted.

    Parameters
    ----------
    reference_model : xarray.Dataset
        The reference model
    tag_log : xarray.Dataset
        The DST data. *Hint: given a tag model, it corresponds to ``tag["dst"].ds``*
    relative_depth_threshold : float
        No longer used: the seabed-depth check was removed from the temperature
        difference. The value is only recorded in the attributes; a non-zero value
        raises a ``FutureWarning``.
    chunk_time : int, default: 24
        Chunk size for the time dimension
    min_water_depth : float, "auto" or None, default: "auto"
        Water column (m) at or below which a sea cell is considered dry
        (``H0 + XE <= min_water_depth``, on the native model grid).
        If a number (>= 0), the ``diff`` of the dry (cell, time) pairs is set to NaN,
        except at time steps without any wet sea cell with a valid ``diff``, and
        ``diff.attrs["min_water_depth"]`` is set. ``0.0`` excludes dry cells only;
        a positive value also excludes nearly dry cells.
        If ``"auto"`` (default), dry cells (``H0 + XE <= 0``) are masked as with
        ``0.0`` when there are any (in practice only with the North-West Shelf
        hourly product) and a :class:`~pangeo_fish.drycells.DryCellWarning`
        reports them; without dry cells the dataset is returned unchanged.
        If None, the values are unchanged and a warning reports the dry pairs, if any.
        See :doc:`dry-cells`.
    plot : bool, default: False
        Whether to return a plot of the dataset
    save : bool, default: False
        Whether to save the dataset
    target_root : str, default: "."
        Root of the folder to save the `.zarr` array (under ``{target_root}/diff.zarr``)
        Only used if ``save=True``
    storage_options : dict, optional
        Dictionary containing storage options for connecting to the S3 bucket.
        Only used if ``save=True``

    Returns
    -------
    diff : xarray.Dataset
        The difference between the biologging and field data
    figure : plt.Figure or None
        The plot of `diff`, or None if plot=False
    """

    reshaped_tag = reshape_by_bins(
        tag_log,
        dim="time",
        bins=(
            reference_model.cf.add_bounds(["time"], output_dim="bounds")
            .pipe(bounds_to_bins, bounds_dim="bounds")
            .get("time_bins")
        ),
        other_dim="obs",
    ).chunk({"time": chunk_time})
    if relative_depth_threshold:
        warnings.warn(
            "relative_depth_threshold is no longer used by compute_diff and is"
            " ignored; pass 0 to silence this warning.",
            FutureWarning,
            stacklevel=2,
        )
    attrs = (
        tag_log.attrs
        | _get_package_versions()
        | {
            "relative_depth_threshold": relative_depth_threshold,
            "history": reference_model.attrs,
        }
    )
    diff = (
        diff_z(reference_model, reshaped_tag, depth_threshold=relative_depth_threshold)
        .assign_attrs(attrs)
        .assign(
            {
                "H0": reference_model["H0"],
                "XE": reference_model["XE"],
                "ocean_mask": reference_model["H0"].notnull(),
            }
        )
    )  # type: xr.Dataset
    diff = _apply_min_water_depth(diff, min_water_depth)

    if save:
        _save_zarr(diff, f"{target_root}/diff.zarr", storage_options)

    figure = None
    if plot:
        try:
            diff = diff.compute()
            figure = _plot_in_figure(diff["diff"].count(["lat", "lon"]))
            [ax] = figure.get_axes()
            ax.set_title("Number of none-zero pixels")
        except Exception:
            warnings.warn(
                "An error occurred when plotting diff.",
                RuntimeWarning,
            )
    return diff, figure


def open_diff_dataset(*, target_root: str, storage_options: dict, **kwargs):
    """Open a diff dataset.

    Parameters
    ----------
    target_root : str
        Path root where to find ``diff.zarr``
    storage_options : mapping
        Additional information for ``xarray`` to open the ``.zarr`` array

    Returns
    -------
    ds : xarray.Dataset
        The dataset
    """

    ds = (
        xr.open_dataset(
            f"{target_root}/diff.zarr",
            engine="zarr",
            chunks={},
            storage_options=storage_options,
        )
        .pipe(lambda ds: ds.merge(ds[["latitude", "longitude"]].compute()))
        .swap_dims({"lat": "yi", "lon": "xi"})
        .drop_vars(["lat", "lon"])
    )
    return ds


def _resolution_2d(ds: xr.Dataset) -> list[int]:
    """Number of points ``[nx, ny]`` of the source grid along longitude and latitude.

    `open_distributions` draws the distributions on a regular grid of this
    size, so it must not depend on the other dimensions of ``ds`` (time, depth).
    """
    longitude, latitude = ds["longitude"], ds["latitude"]
    if longitude.ndim == 1 and latitude.ndim == 1:
        return [int(longitude.size), int(latitude.size)]

    return [ds.sizes["xi"], ds.sizes["yi"]]


def regrid_dataset_hpresample(
    *,
    ds: xr.Dataset,
    refinement_level: int,
    min_vertices=1,
    ellipsoid="WGS84",
    dims: list[str] = ["cells"],
    plot=False,
    save=False,
    target_root=".",
    storage_options: dict = None,
    mask_threshold=0.5,
    **kwargs,
):
    """Regrid a model dataset to HEALPix cells with healpix-resample.

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset on the model grid, with ``longitude``, ``latitude`` and
        ``ocean_mask`` (1 or True for sea, 0 or False for land).
    refinement_level : int
        HEALPix refinement level of the output.
    ellipsoid : str, default: "WGS84"
        Ellipsoid for the new grid. Pass ``"sphere"`` to reproduce a spherical grid.
    mask_threshold : float, default: 0.5
        Land/sea separation on the HEALPix grid. The ocean mask is interpolated
        to each HEALPix cell, which gives a value between 0 and 1 near the coast
        (the weight of the sea points around the cell: close to the share of
        sea, but not an exact area). A cell is kept as sea when this value is at
        least ``mask_threshold``; the other cells are land and get no data.
        ``0`` keeps every cell that touches the sea at all, ``0.5`` roughly
        follows the model coastline, ``1`` keeps only the cells surrounded by
        sea points. A cell with no sea around it is always land.

    Returns
    -------
    regridded : xarray.Dataset
        The dataset on the HEALPix cells, with its ``ocean_mask``.
    resampling_info : dict
        Metadata of the regridding.
    """
    nside = 2**refinement_level

    lon = ds.longitude.values.ravel().astype("float64")
    lat = ds.latitude.values.ravel().astype("float64")
    mask_src = ds.ocean_mask.values.ravel().astype("float64")

    # ------------------------------------------------------------------
    # Part 1: HEALPix cell set + ocean mask
    # threshold=-1: keep every cell reached by a source;
    # the land/ocean separation is then done with mask_threshold.
    # ------------------------------------------------------------------
    resampler_mask = BilinearResampler(
        lon_deg=lon,
        lat_deg=lat,
        level=refinement_level,
        threshold=-1,
        ring_search_max=8,
        ellipsoid=ellipsoid,
    )
    mask_regridded = resampler_mask.resample(mask_src)
    cell_ids = resampler_mask.get_cell_ids()

    order = np.argsort(cell_ids)
    ref_cell_ids = cell_ids[order].astype("int64")
    ocean_mask_final = mask_regridded.cell_data[order]
    # A cell with no ocean contribution at all is land whatever the threshold:
    # with ``mask_threshold=0`` the comparison alone would keep every cell.
    # The interpolation leaves rounding errors of about 1e-16: without the small
    # tolerance, ``mask_threshold=1`` would drop some cells of the open sea.
    is_ocean = (ocean_mask_final >= mask_threshold - 1e-9) & (ocean_mask_final > 0)

    # ------------------------------------------------------------------
    # Part 2 : Clough-Tocher construct only on ocean cells
    # (avoid the spread of eath mask NAN in the gradients)
    # ------------------------------------------------------------------
    valid_src = mask_src > 0.5

    resampler_ct = CloughTocherResampler(
        lon_deg=lon[valid_src],
        lat_deg=lat[valid_src],
        level=refinement_level,
        ellipsoid=ellipsoid,
    )

    ct_cell_ids = resampler_ct.get_cell_ids().astype("int64")  # pas de np.sort ici
    idx = pd.Index(ct_cell_ids).get_indexer(ref_cell_ids)
    valid = idx != -1

    n_missing = int((is_ocean & ~valid).sum())
    print(f"ocean cells not covered by Clough-Tocher : {n_missing}")

    # Wrap: bilinear on ocean points only, for the coastal band
    # outside the convex hull (Clough Tocher does not extrapolate).
    resampler_bil = BilinearResampler(
        lon_deg=lon[valid_src],
        lat_deg=lat[valid_src],
        level=refinement_level,
        threshold=0.5,
        ring_search_max=4,
        ellipsoid=ellipsoid,
    )
    idx_b = pd.Index(resampler_bil.get_cell_ids().astype("int64")).get_indexer(
        ref_cell_ids
    )
    valid_b = idx_b != -1
    n_left = int((is_ocean & ~valid & ~valid_b).sum())
    print(f"iocean cells  not covered by CT nor by rewrap : {n_left}")

    def to_full(cell_data, variable):
        """Align CT values, fill ocean gaps with bilinear values, and mask land.

        Values are not clipped: ``diff`` is a signed field. Non-negative
        inputs (e.g. the tide pdf) can get small negative CT overshoots,
        which callers handle (see the complete demo notebook).
        """
        out = np.full(cell_data.shape[:-1] + (ref_cell_ids.size,), np.nan)
        out[..., valid] = cell_data[..., idx[valid]]
        fallback = is_ocean & valid_b
        current = out[..., fallback]
        if not np.isfinite(current).all():
            replacement = resampler_bil.resample(variable).cell_data[
                ..., idx_b[fallback]
            ]
            out[..., fallback] = np.where(np.isfinite(current), current, replacement)
        out[..., ~is_ocean] = np.nan
        return out

    # def to_full_bil(cell_data):
    #     """Test only: place bilinear values using bilinear indices."""
    #     out = np.full(cell_data.shape[:-1] + (ref_cell_ids.size,), np.nan)
    #     out[..., valid_b] = cell_data[..., idx_b[valid_b]]
    #     out[..., ~is_ocean] = np.nan
    #     return out

    # ------------------------------------------------------------------
    # Output Dataset
    # ------------------------------------------------------------------
    lon_out, lat_out = hg.nested.healpix_to_lonlat(
        ref_cell_ids, refinement_level, ellipsoid=ellipsoid
    )

    new_ds = xr.Dataset(
        data_vars={"ocean_mask": ("cells", is_ocean.astype(float))},
        coords={
            "cell_ids": ("cells", ref_cell_ids),
            "latitude": ("cells", lat_out),
            "longitude": ("cells", lon_out),
            "time": ds.time.values,
            "resolution": np.sqrt(4 * np.pi / (12 * nside**2)),
        },
    )

    for name, da in ds.data_vars.items():
        # Keep the target ocean mask and coordinates created above.
        if name in new_ds.variables:
            continue
        print(name, da.dims)

        if len(da.dims) == 3:
            variable = (
                ds[name]
                .transpose("time", "yi", "xi")
                .values.reshape(ds.sizes["time"], -1)[:, valid_src]
            )
            new_ds[name] = (
                ("time", "cells"),
                to_full(resampler_ct.resample(variable).cell_data, variable),
            )

        elif len(da.dims) == 2:
            variable = ds[name].transpose("yi", "xi").values.ravel()[valid_src]
            new_ds[name] = (
                ("cells",),
                to_full(resampler_ct.resample(variable).cell_data, variable),
            )

    new_ds["cell_ids"].attrs.update(
        indexing_scheme="nested",
        grid_name="healpix",
        level=refinement_level,
        ellipsoid=ellipsoid,
    )

    attrs = ds.attrs.copy()
    attrs.update(grid_type="healpix", level=refinement_level, nside=nside)
    new_ds.attrs.update(attrs)

    if plot:
        print("no method implemented to plot")
    if save:
        print("you can save outside of the function")
    return new_ds, {
        "resolution_2D": _resolution_2d(ds),
        "refinement_level": refinement_level,
        "ellipsoid": ellipsoid,
    }


def regrid_dataset(
    *,
    ds: xr.Dataset,
    refinement_level: int,
    min_vertices=1,
    dims: list[str] = ["cells"],
    plot=False,
    save=False,
    target_root=".",
    storage_options: dict = None,
    **kwargs,
):
    """Regrid a dataset as a HEALPix grid, whose primary advantage is that all its cells/pixels cover the same surface area.

    Parameters
    ----------
    ds : xarray.Dataset
        The DST data
    refinement_level : int
        Refinement level, resolution of the HEALPix grid
    min_vertices : int, default: 1
        Minimum number of vertices for a valid transcription
    dims : list of str, default: ["cells"]
        The list of the dimensions. Either ``["x", "y"]`` or ``["cells"]``.
    plot : bool, default: False
        Whether to return a plot of the dataset
    save : bool, default: False
        Whether to save the dataset
    target_root : str, default: "."
        Root of the folder to save the ``.zarr`` array (under ``{target_root}/diff-regridded.zarr``).
        Only used if ``save=True``
    storage_options : mapping, optional
        Dictionary containing storage options for connecting to the S3 bucket.
        Only used if ``save=True``

    Returns
    -------
    reshaped : xarray.Dataset
        HEALPix version of `ds`
    figure : plt.Figure or None
        The plot of `reshaped`, or None if plot=False
    """

    grid = HealpyGridInfo(level=refinement_level)
    target_grid = grid.target_grid(ds).pipe(center_longitude, 0)
    regridder = HealpyRegridder(
        ds[["longitude", "latitude", "ocean_mask"]],
        target_grid,
        method="bilinear",
        interpolation_kwargs={"mask": "ocean_mask", "min_vertices": min_vertices},
    )
    regridded = regridder.regrid_ds(ds)
    if dims == ["x", "y"]:
        raise ValueError("dims can only be ['cells'], ['x','y'] is not used anymore")
    elif dims == ["cells"]:
        reshaped = regridded.assign_coords(
            cell_ids=lambda ds: ds.cell_ids.astype("int64")
        )
    else:
        raise ValueError(f'Unknown dims "{dims}".')

    # adds the attributes found in `ds` as well as `min_vertices`
    attrs = ds.attrs.copy()
    attrs.update(_get_package_versions() | {"min_vertices": min_vertices})
    reshaped = reshaped.assign_attrs(attrs)
    if "indexing_scheme" not in reshaped["cell_ids"].attrs.keys():
        reshaped["cell_ids"].attrs["indexing_scheme"] = "nested"

    if save:
        _save_zarr(reshaped, f"{target_root}/diff-regridded.zarr", storage_options)

    figure = False
    if plot:
        try:
            figure = _plot_in_figure(reshaped["diff"].count(dims))
            [ax] = figure.get_axes()
            ax.set_title("Number of none-zero pixels")
        except Exception:
            warnings.warn(
                "An error occurred when plotting the regridded dataset.",
                RuntimeWarning,
            )
    return reshaped, figure


def _mask_at_cells(ocean_mask: xr.DataArray, lon, lat):
    """Nearest value of a lat/lon ``ocean_mask`` at the given points."""
    names = {
        "lat": next(n for n in ("lat", "latitude") if n in ocean_mask.coords),
        "lon": next(n for n in ("lon", "longitude") if n in ocean_mask.coords),
    }
    points = {
        names["lat"]: xr.DataArray(lat, dims="points"),
        names["lon"]: xr.DataArray(lon, dims="points"),
    }
    values = ocean_mask.sel(points, method="nearest").fillna(0).values
    return values.astype(float) > 0.5


def estimate_refinement_costs(
    *,
    bbox: dict[str, tuple[float, float]],
    n_steps: int,
    refinement_levels=range(8, 14),
    ocean_mask: xr.DataArray = None,
    ellipsoid="WGS84",
    n_arrays: int = 5,
) -> pd.DataFrame:
    """Estimate grid resolution and cost of each HEALPix refinement level.

    Use it before :func:`regrid_dataset` to choose ``refinement_level``
    knowing the number of cells and the memory.

    Parameters
    ----------
    bbox : dict
        Spatial boundaries with keys ``longitude`` and ``latitude`` (degrees).
    n_steps : int
        Number of model time steps of the run (e.g. ``model.sizes["time"]``).
    refinement_levels : iterable of int, default: ``range(8, 14)``
        Levels to tabulate.
    ocean_mask : xarray.DataArray, optional
        Ocean mask on a regular lat/lon grid (coordinates ``lat``/``lon`` or
        ``latitude``/``longitude``), e.g. ``model["H0"].notnull()`` or the
        ``ocean_mask`` of :func:`compute_diff`. If given, the ocean share is
        the fraction of cell centres whose nearest mask point is ocean.
    ellipsoid : str, default: "WGS84"
        Ellipsoid of the HEALPix grid, as passed to :func:`regrid_dataset_hpresample`.
    n_arrays : int, default: 5
        Number of ``(time, cells)`` float64 arrays held at the same time.
        The forward-backward pass keeps the emission, the forward predictions
        and states, and the backward predictions and smoothed states (5);
        stacking briefly adds up to two more.

    Returns
    -------
    table : pandas.DataFrame
        One row per level with ``cell_size_km`` (square root of the cell area
        on the authalic sphere of ``ellipsoid``), ``n_cells`` (cells
        intersecting the bbox, from :func:`healpix_geo.nested.zone_coverage`),
        ``ocean_share`` and ``n_ocean_cells`` (``NaN`` without
        ``ocean_mask``), ``n_steps``, ``array_mb`` (one ``(time, cells)``
        float64 array), ``memory_mb`` (``n_arrays`` of them) and
        ``relative_cost`` (cells × steps relative to the first level of the
        table). Memory and cost use ``n_cells``: the regridding keeps land
        cells (as ``NaN``), so the arrays span every cell, not only ocean
        cells.

    Notes
    -----
    Cell counts and memory are exact for the cells covering the bbox; the
    regridding keeps every cell reached by a model grid point, so the actual
    count can differ by about 1 %.

    ``relative_cost`` is not a run time. For ``"LargeHealpixConv"`` the cost
    of one prediction is roughly proportional to the number of cells; with
    ``"HealpixConv"`` the kernel also grows with the level (about 4× per level
    for a fixed maximum speed). Data download, the number of optimiser
    iterations, plotting and hardware are not modelled.
    """
    n_steps = int(n_steps)
    radius_km = _authalic_radius(ellipsoid).to("km").magnitude
    box = (
        bbox["longitude"][0],
        bbox["latitude"][0],
        bbox["longitude"][1],
        bbox["latitude"][1],
    )

    rows = []
    for level in refinement_levels:
        level = int(level)
        cell_ids, _, _ = hg.nested.zone_coverage(box, level, ellipsoid=ellipsoid)
        n_cells = int(np.unique(cell_ids).size)
        if ocean_mask is not None and n_cells:
            lon, lat = hg.nested.healpix_to_lonlat(
                np.unique(cell_ids), level, ellipsoid=ellipsoid
            )
            ocean_share = float(np.mean(_mask_at_cells(ocean_mask, lon, lat)))
            n_ocean = int(round(ocean_share * n_cells))
        else:
            ocean_share, n_ocean = np.nan, np.nan
        # land cells stay in the regridded grid (as NaN), so arrays span all cells
        array_mb = n_cells * n_steps * 8 / 1e6
        rows.append(
            {
                "refinement_level": level,
                "cell_size_km": radius_km * _healpix_resolution_radians(level),
                "n_cells": n_cells,
                "ocean_share": ocean_share,
                "n_ocean_cells": n_ocean,
                "n_steps": n_steps,
                "array_mb": array_mb,
                "memory_mb": n_arrays * array_mb,
            }
        )
    table = pd.DataFrame(rows)
    if len(table):
        size = table["n_cells"] * table["n_steps"]
        table["relative_cost"] = size / size.iloc[0]
    else:
        table["relative_cost"] = pd.Series(dtype=float)
    return table


def compute_emission_pdf(
    *,
    diff_ds: xr.Dataset,
    events_ds: xr.Dataset,
    differences_std: float,
    initial_std: float,
    recapture_std: float,
    chunk_time: int = 24,
    dims: list[str] = ["cells"],
    plot=False,
    save=False,
    target_root=".",
    storage_options: dict = None,
    check_positions: bool = True,
    **kwargs,
):
    """Compute the temporal emission matrices given a dataset and tagging events.

    Parameters
    ----------
    diff_ds : xarray.Dataset
        A dataset that must have the variables ``diff`` and ``ocean_mask``
    events_ds : xarray.Dataset
        The tagging events. It must have the coordinate ``event_name`` with the value ``release`` and an end event,
        ``fish_death`` or ``recapture``. The end position is read from ``fish_death``; without a ``fish_death`` event
        it is read from ``recapture``. When both are present, ``fish_death`` is used and ``recapture`` is ignored
        (see :py:func:`pangeo_fish.tags.select_end_event`). If latitude and longitude of the end event are both
        missing, no final distribution is computed.
        Hint: given a tag model, it corresponds to ``tag["tagging_events"].ds``
    differences_std : float
        Standard deviation that is applied to the data (passed to ``scipy.stats.norm.pdf``). It'd express the estimated certainty of the field of difference
    initial_std: float
        Covariance for the initial event. It should reflect the certainty of the initial release area
    recapture_std : float
        Covariance for the end event (``fish_death`` or ``recapture``). It should reflect the certainty of the final recapture area
    dims : list of str, default: ["cells"]
        The list of the dimensions. Either ``["x", "y"]`` or ``["cells"]``.
    chunk_time : int, default: 24
        Chunk size for the time dimension
    plot : bool, default: False
        Whether to return a plot of the dataset
    save : bool, default: False
        Whether to save the dataset
    target_root : str, default: "."
        Root of the folder to save the ``.zarr`` array (under ``{target_root}/emission.zarr``).
        Only used if ``save=True``
    storage_options : mapping, optional
        Dictionary containing storage options for connecting to the S3 bucket.
        Only used if ``save=True``
    check_positions : bool, default: True
        Whether to warn when the release (or recapture) distribution has almost
        no mass on the ocean cells, i.e. the cells where ``ocean_mask`` is
        positive (see :py:func:`pangeo_fish.diagnostics.check_event_position`).

    Returns
    -------
    emission_pdf : xarray.Dataset
        The emission pdf
    figure : plt.Figure or None
        The plot of ``emission_pdf``, or None if ``plot=False``
    """

    if dims == ["x", "y"]:
        raise ValueError("dims must be ['cells'], ['x','y'] is not used anymore")
    elif dims == ["cells"]:
        is_2d = False
    else:
        raise ValueError(f'Unknown dims "{dims}".')

    if not is_2d:
        diff_ds = to_healpix(diff_ds)

    grid = diff_ds[["latitude", "longitude"]].compute()
    initial_position = events_ds.sel(event_name="release")
    final_position = select_end_event(events_ds)

    initial_probability = distrib.healpix.normal_at(
        grid, pos=initial_position, sigma=initial_std
    )

    if final_position[["longitude", "latitude"]].to_dataarray().isnull().all():
        final_probability = None
    else:
        final_probability = distrib.healpix.normal_at(
            grid, pos=final_position, sigma=recapture_std
        )

    if check_positions:
        # imported here because pangeo_fish.diagnostics imports this module
        from pangeo_fish.diagnostics import check_event_position

        # same mask as the one stored in the emission dataset. The ocean_mask
        # written by regrid_dataset_hpresample(..., mask_threshold=0.0) can be
        # positive on cells without H0; fixing that mask is a separate follow-up.
        ocean_mask = diff_ds["ocean_mask"].compute()
        check_event_position(
            grid=grid,
            position=initial_position,
            sigma=initial_std,
            mask=ocean_mask,
            event_name="release",
        )
        if final_probability is not None:
            check_event_position(
                grid=grid,
                position=final_position,
                sigma=recapture_std,
                mask=ocean_mask,
                event_name="recapture",
            )

    emission_pdf = (
        normal(diff_ds["diff"], mean=0, std=differences_std, dims=dims)
        .to_dataset(name="pdf")
        .assign(
            valfilter(
                lambda x: x is not None,
                {
                    "initial": initial_probability,
                    "final": final_probability,
                    "mask": diff_ds["ocean_mask"],
                },
            )
        )
    )  # type: xr.Dataset
    attrs = diff_ds.attrs.copy() | _get_package_versions()
    attrs.update(
        {
            "differences_std": differences_std,
            "recapture_std": recapture_std,
            "initial_std": initial_std,
        }
    )
    emission_pdf = emission_pdf.assign_attrs(attrs)
    if "cell_ids" in diff_ds.coords and "cell_ids" in emission_pdf.coords:
        emission_pdf["cell_ids"].attrs.update(diff_ds["cell_ids"].attrs)
    emission_pdf = _with_dggs_attrs(emission_pdf)
    emission_pdf = emission_pdf.chunk({"time": chunk_time} | {d: -1 for d in dims})

    if save:
        _save_zarr(emission_pdf, f"{target_root}/emission.zarr", storage_options)

    figure = False
    if plot:
        try:
            emission_pdf = emission_pdf.persist()
            figure = _plot_in_figure(emission_pdf["pdf"].count(dims))
            [ax] = figure.get_axes()
            ax.set_title("Number of none-zero pixels")
        except Exception:
            warnings.warn(
                "An error occurred when plotting the emission dataset.",
                RuntimeWarning,
            )
    return emission_pdf, figure


def compute_acoustic_pdf(
    *,
    emission_ds: xr.Dataset,
    tag: xr.DataTree,
    receiver_buffer: pint.Quantity,
    chunk_time=24,
    dims: list[str] = ["cells"],
    plot=False,
    save=False,
    target_root=".",
    storage_options: dict = None,
    ellipsoid=None,
    **kwargs,
):
    """Compute a emission probability distribution from (acoustic) detection data.

    Parameters
    ----------
    emission_ds : xarray.Dataset
        A dataset that must have the variables ``time``, ``mask`` and ``cell_ids``
    tag : xarray.DataTree
        The tag data. It must have the datasets ``acoustic`` and ``stations``
    receiver_buffer : pint.Quantity
        Maximum allowed detection distance for acoustic receivers
    chunk_time : int, default: 24
        Chunk size for the time dimension
    dims : list of str, default: ["cells"]
        The list of the dimensions. Either ``["x", "y"]`` or ``["cells"]``.
    plot : bool, default: False
        Whether to return a plot of the dataset
    save : bool, default: False
        Whether to save the dataset
    target_root : str, default: "."
        Root of the folder to save the ``.zarr`` array (under ``{target_root}/acoustic.zarr``).
        Only used if ``save=True``
    storage_options : mapping, optional
        Dictionary containing storage options for connecting to the S3 bucket.
        Only used if ``save=True``

    Returns
    -------
    acoustic_pdf : xarray.Dataset
        The acoustic emission pdf
    figure : plt.Figure or None
        The plot of ``acoustic_pdf``, or None if ``plot=False``

    """
    if ellipsoid is None:
        try:
            ellipsoid = emission_ds.dggs.grid_info.ellipsoid
        except ValueError:
            ellipsoid = emission_ds["cell_ids"].attrs.get("ellipsoid")

    if dims == ["cells"]:
        lat = emission_ds["cell_ids"].attrs.get("lat", 0)
        lon = emission_ds["cell_ids"].attrs.get("lon", 0)
        emission_ds = to_healpix(emission_ds)
        # adds back "lon" and "lat" keys
        emission_ds["cell_ids"].attrs["lon"] = lon
        emission_ds["cell_ids"].attrs["lat"] = lat
    else:
        raise ValueError("dims must be ['cells'], ['x','y'] is not used anymore")
    acoustic_pdf = emission_probability(
        tag,
        emission_ds[["time", "cell_ids", "mask"]].compute(),
        receiver_buffer,
        nondetections="mask",
        cell_ids="keep",
        chunk_time=chunk_time,
        dims=dims,
        ellipsoid=ellipsoid,
    )
    attrs = emission_ds.attrs.copy() | _get_package_versions()
    attrs.update(
        {
            "receiver_buffer": str(receiver_buffer),
        }
    )
    acoustic_pdf = _with_dggs_attrs(acoustic_pdf.assign_attrs(attrs))

    if save:
        _save_zarr(acoustic_pdf, f"{target_root}/acoustic.zarr", storage_options)

    figure = False
    if plot:
        try:
            acoustic_pdf = acoustic_pdf.persist()
            figure = _plot_in_figure((acoustic_pdf["acoustic"] != 0).sum(dims))
            [ax] = figure.get_axes()
            ax.set_title("Sum of none-zero pixels")
        except Exception:
            warnings.warn(
                "An error occurred when plotting the acoustic dataset.",
                RuntimeWarning,
            )
    return acoustic_pdf, figure


############### Useless function normalize do the same better (because we now merge all pdfs before)
def combine_pdfs(
    *,
    emission_ds: xr.Dataset,
    acoustic_ds: xr.Dataset,
    chunks: dict,
    dims=None,
    plot=False,
    **kwargs,
):
    """Combine and normalize 2 probability distributions (pdfs).

    Parameters
    ----------
    emission_ds : xarray.Dataset
        Dataset of emission probabilities
    acoustic_ds : xarray.Dataset
        Dataset of acoustic probabilities
    chunks : mapping
        How to chunk the data
    dims : mapping, optional
        Spatial dimensions to transpose the combined dataset. Relevant in case of a 2D, such as ["x", "y"] or ["y", "x"]
    plot : bool, default: False
        Whether to plot the sum of the distributions along the time dimension.


    Returns
    -------
    combined : xarray.Dataset
        The combined pdf
    figure : plt.Figure, or None if ``plot=False``
    """
    spatial_dims = [dim for dim in acoustic_ds.dims if dim != "time"]
    merged = emission_ds.merge(acoustic_ds)
    time_mask = xr.ufuncs.logical_or(
        (merged["acoustic"] == 0), xr.ufuncs.isnan(merged["pdf"])
    ).all(
        dim=spatial_dims
    )  # type: xr.DataArray

    num_times = time_mask.sum().to_numpy().item()  # type: int
    if num_times != 0:
        warnings.warn(f"The combined pdf sums to 0 for {num_times} times.", UserWarning)
        # temparory fix: replaces by the values from acoustic
        time_mask = time_mask.compute()
        mask = (merged["mask"].notnull()).compute()
        # TODO: is this actually correct? Even though we normalize, isn't the prod of the distributions half of `acoustic_ds["acoustic"]`?
        # careful here: we erase "pdf" by "acoustic" with `acoustic`: using acoustic_ds may erase attributes!
        merged["pdf"][time_mask] = acoustic_ds["acoustic"][time_mask].where(
            mask, drop=False
        )

    combined = merged.pipe(combine_emission_pdf).chunk(chunks)

    # optional spatial transposition
    if (dims is not None) and ("cells" not in dims):
        # TODO: still not enough...
        if not all([d in combined.dims for d in dims]):
            raise ValueError(
                f'Not all the dimensions provided (dims="{dims}") were found in the emission distribution.'
            )
        if "time" in dims:
            warnings.warn(
                '"time" was found in "dims". Spatial dimensions are expected.',
                UserWarning,
            )
            combined = combined.transpose(*dims)
        else:
            combined = combined.transpose("time", *dims)

    # last operation: ensure no attributes are lost during the combination
    for ds in [acoustic_ds, emission_ds]:
        combined.attrs.update(ds.attrs)
        if combined.coords.get("cell_ids", None) is not None:
            combined["cell_ids"].attrs.update(ds["cell_ids"].attrs)
    ds.attrs.update(_get_package_versions())
    combined = _with_dggs_attrs(combined)

    figure = False
    if plot:
        try:
            figure = _plot_in_figure(combined["pdf"].sum(dims), ylim=(0, 2))
            [ax] = figure.get_axes()
            ax.set_title("Sum of the probabilities")
        except Exception:
            warnings.warn(
                "An error occurred when plotting the combined dataset.",
                RuntimeWarning,
            )
    return combined, figure


def normalize_pdf(
    *,
    ds: xr.Dataset,
    chunks: dict,
    dims=None,
    plot=False,
    exclude=("initial", "final", "mask"),
    excluded_pdf=None,
    **kwargs,
):
    """Normalize a probability distributions (pdf).

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset of emission probabilities. It must have a variable ``pdf``.
    chunks : mapping
        How to chunk the data
    dims : mapping, optional
        Spatial dimensions to transpose the combined dataset. Relevant in case of a 2D, such as ["x", "y"] or ["y", "x"]
    plot : bool, default: False
        Whether to plot the sum of the distributions along the time dimension.
    exclude : what you don't want to be considered as a pdf it will be ignored by the merging
    excluded_pdf : tuple of str, pdf contained in ds that you don't want to use for the normalization

    Returns
    -------
    combined : xarray.Dataset
        The combined pdf
    figure : plt.Figure, or None if ``plot=False``
    """
    spatial_dims = [dim for dim in ds.dims if dim != "time"]
    time_mask = ds["pdf"].count(dim=spatial_dims) == 0

    num_times = time_mask.sum().to_numpy().item()  # type: int
    if num_times != 0:
        warnings.warn(
            f'The variable "pdf" in `ds` sums to 0 for {num_times} times.', UserWarning
        )
    total_exclude = exclude + excluded_pdf if excluded_pdf is not None else exclude
    normalized = ds.pipe(combine_emission_pdf, exclude=total_exclude).chunk(chunks)

    # optional spatial transposition
    if (dims is not None) and ("cells" not in dims):
        # TODO: still not enough...
        if not all([d in normalized.dims for d in dims]):
            raise ValueError(
                f'Not all the dimensions provided (dims="{dims}") were found in the emission distribution.'
            )
        if "time" in dims:
            warnings.warn(
                '"time" was found in "dims". Spatial dimensions are expected.',
                UserWarning,
            )
            normalized = normalized.transpose(*dims)
        else:
            normalized = normalized.transpose("time", *dims)

    # metadata preservation
    normalized.attrs.update(ds.attrs)
    if normalized.coords.get("cell_ids", None) is not None:
        normalized["cell_ids"].attrs.update(ds["cell_ids"].attrs)
    normalized.attrs.update(_get_package_versions())

    figure = False
    if plot:
        try:
            figure = _plot_in_figure(normalized["pdf"].sum(dims), ylim=(0, 2))
            [ax] = figure.get_axes()
            ax.set_title("Sum of the probabilities")
        except Exception:
            warnings.warn(
                "An error occurred when plotting the normalized dataset.",
                RuntimeWarning,
            )
    # we get rid of the pdf in excluded-pdf (or they will stay in normalized)
    if excluded_pdf is not None:
        for item in excluded_pdf:
            normalized = normalized.drop_vars(item)

    normalized = _with_dggs_attrs(normalized.rename({"pdf_normalized": "pdf"}))
    warnings.warn(
        f"you decided to normalize the pdf without: {excluded_pdf}, if you want to include them, change excluded_pdf ",
        UserWarning,
    )
    return normalized, figure


def _blocked_cells(ds: xr.Dataset):
    """Ids of the non-ocean cells (``mask`` is True over the ocean)."""
    if "mask" not in ds:
        raise ValueError('land_barrier=True needs a "mask" variable in the dataset.')
    ocean = np.asarray(ds["mask"].values, dtype=bool)
    return np.asarray(ds["cell_ids"].values)[~ocean]


def _get_predictor_factory(
    ds: xr.Dataset,
    truncate: float | None,
    dims: list[str],
    conv_method: str,
    device: str = "cpu",
    ellipsoid=None,
    max_sigma: float | None = None,
    normalization: str = "full_disc",
    land_barrier: bool = False,
    projection: str = "conservative",
):
    if dims == ["x", "y"]:
        raise ValueError("dims must be ['cells'], ['x','y'] is not used anymore")

    elif dims == ["cells"]:
        if ellipsoid is None:
            ellipsoid = ds["cell_ids"].attrs.get("ellipsoid")
        if conv_method == "HealpixConv":
            if truncate is None:
                raise ValueError(
                    "truncate must not be None when using HealpixConv on 'cells'"
                )
            predictor = curry(
                Gaussian1DHealpix,
                cell_ids=ds["cell_ids"].data,
                grid_info=ds.dggs.grid_info,
                truncate=truncate,
                weights_threshold=1e-8,
                pad_kwargs={"mode": "constant", "constant_value": 0},
                optimize_convolution=True,
            )
        elif conv_method == "LargeHealpixConv":
            predictor = curry(
                UpDownGaussian1DHealpix,
                cell_ids=ds["cell_ids"].data,
                grid_info=ds.dggs.grid_info,
                device=device,
                ellipsoid=ellipsoid,
            )
        elif conv_method == "FFTConv":
            predictor = curry(
                FFTGaussian1DHealpix,
                cell_ids=ds["cell_ids"].data,
                grid_info=ds.dggs.grid_info,
                device=device,
                ellipsoid=ellipsoid,
                max_sigma=max_sigma,
                projection=projection,
                **({} if truncate is None else {"truncate": truncate}),
            )
        elif conv_method == "HealpixAnalyseConv":
            predictor = curry(
                GaussianHealpixAnalyse,
                cell_ids=ds["cell_ids"].data,
                grid_info=ds.dggs.grid_info,
                truncate=4.0 if truncate is None else truncate,
                normalization=normalization,
                land_barrier=bool(land_barrier),
                blocked_cells=_blocked_cells(ds) if land_barrier else None,
            )
        elif conv_method == "HealpixAnalyseLargeConv":
            predictor = curry(
                LargeGaussianHealpixAnalyse,
                cell_ids=ds["cell_ids"].data,
                grid_info=ds.dggs.grid_info,
                device=device,
            )

        else:
            hint = (
                " The foscat-based convolution has been removed together with the foscat dependency."
                if "foscat" in str(conv_method).lower()
                else ""
            )
            raise ValueError(
                f'Unknown helper "{conv_method}". Expected "HealpixConv", "LargeHealpixConv", "FFTConv", "HealpixAnalyseConv" or "HealpixAnalyseLargeConv".'
                + hint
            )
    else:
        raise ValueError(f'Unknown dims "{dims}".')

    return predictor


def earth_radius_from_ellipsoid(ellipsoid=None) -> pint.Quantity:
    """Return the Earth radius (in km) implied by a HEALPix ``ellipsoid``.

    Parameters
    ----------
    ellipsoid : str, dict, xdggs.ellipsoid.Sphere or xdggs.ellipsoid.Ellipsoid, optional
        The ellipsoid the grid was built on, as stored in the DGGS grid
        attributes. ``None`` is taken as ``"sphere"``. Named ellipsoids are
        resolved with :py:func:`healpix_geo.ellipsoid.resolve`.

    Returns
    -------
    earth_radius : pint.Quantity
        The sphere radius, or the semi-major axis for an ellipsoid. Dividing a
        distance by the semi-major axis gives the smallest angle that distance
        can span on the ellipsoid, so the result is a conservative bound for
        converting displacements into angular sigma.
    """
    return ureg.Quantity(ellipsoid_radius(ellipsoid), "m").to("km")


def _earth_radius_from_grid(ds: xr.Dataset) -> pint.Quantity:
    """Derive the Earth radius from the DGGS grid info of ``ds``."""
    try:
        ellipsoid = ds.dggs.grid_info.ellipsoid
    except Exception:
        ellipsoid = ds["cell_ids"].attrs.get("ellipsoid")
    return earth_radius_from_ellipsoid(ellipsoid)


def _authalic_radius(ellipsoid=None) -> pint.Quantity:
    """Radius of the sphere with the same area as ``ellipsoid``.

    HEALPix cells have equal areas on this sphere, so it is the radius to use
    for cell sizes (unlike :py:func:`earth_radius_from_ellipsoid`, which gives
    the semi-major axis as a bound for displacements).
    """
    params = _ellipsoid_params(ellipsoid)

    if "radius" in params:
        return ureg.Quantity(float(params["radius"]), "m").to("km")

    a = params.get("semimajor_axis")
    if a is None:
        raise ValueError(f"cannot determine the Earth radius from {ellipsoid!r}")
    a = float(a)
    if params.get("inverse_flattening") is not None:
        f = 1 / float(params["inverse_flattening"])
    elif params.get("semiminor_axis") is not None:
        f = 1 - float(params["semiminor_axis"]) / a
    else:
        raise ValueError(f"cannot determine the flattening of {ellipsoid!r}")

    e2 = f * (2 - f)
    if e2 == 0:
        return ureg.Quantity(a, "m").to("km")
    e = np.sqrt(e2)
    # authalic latitude factor q at the pole (Snyder 1987, eq. 3-12)
    q_p = (1 - e2) * (1 / (1 - e2) + np.log((1 + e) / (1 - e)) / (2 * e))
    return ureg.Quantity(a * np.sqrt(q_p / 2), "m").to("km")


def _healpix_resolution_radians(level: int) -> float:
    """Mean HEALPix cell size in radians at ``level`` (square root of the cell area)."""
    return float(np.sqrt(4 * np.pi / (12 * 4 ** int(level))))


def _grid_resolution_radians(ds: xr.Dataset) -> xr.DataArray:
    """Mean HEALPix cell size in radians (square root of the cell area)."""
    if "resolution" in ds.variables:
        return ds["resolution"].pint.quantify()
    return xr.DataArray(
        ureg.Quantity(_healpix_resolution_radians(ds.dggs.grid_info.level), "radian"),
        dims=None,
    )


def _get_max_sigma(
    ds: xr.Dataset,
    earth_radius: pint.Quantity | None,
    adjustment_factor: float,
    maximum_speed: pint.Quantity,
    as_radians: bool,
) -> float:
    if earth_radius is None:
        earth_radius = _earth_radius_from_grid(ds)
    earth_radius_ = xr.DataArray(earth_radius, dims=None)

    timedelta = temporal_resolution(ds["time"]).pint.quantify().pint.to("h")
    grid_resolution = earth_radius_ * _grid_resolution_radians(ds)

    maximum_speed_ = xr.DataArray(maximum_speed, dims=None).pint.to("km / h")
    if as_radians:
        max_grid_displacement = (
            maximum_speed_ * timedelta * adjustment_factor / earth_radius_
        )
    else:  # in pixels
        max_grid_displacement = (
            maximum_speed_ * timedelta * adjustment_factor / grid_resolution
        )
    max_sigma = max_grid_displacement.pint.to("dimensionless").pint.magnitude

    return max_sigma.item()


def _get_speed(
    ds: xr.Dataset,
    sigma: float,
    earth_radius: pint.Quantity | None,
    adjustment_factor: float,
    as_radians: bool,
) -> pint.Quantity:
    if earth_radius is None:
        earth_radius = _earth_radius_from_grid(ds)
    earth_radius_ = xr.DataArray(earth_radius, dims=None)

    timedelta = temporal_resolution(ds["time"]).pint.quantify().pint.to("h")

    if as_radians:
        # sigma = speed * dt * adj / R
        max_speed = sigma * earth_radius_ / (timedelta * adjustment_factor)
    else:  # sigma en pixels
        # sigma = speed * dt * adj / (R * res)
        grid_resolution = earth_radius_ * _grid_resolution_radians(ds)
        max_speed = sigma * grid_resolution / (timedelta * adjustment_factor)

    return max_speed.pint.to("km / h")


def _check_emission_mass(ds: xr.Dataset, variable: str = "pdf") -> None:
    """Raise if a time step of the emission has no probability mass.

    A time step whose ``pdf`` has no positive mass (NaN, 0 or negative everywhere
    inside ``mask``, when the dataset has one) makes the HMM fail later without a clear error: the states
    become NaN and sigma runs to its bound. Passing this check is necessary, not
    sufficient: the movement model can still leave no reachable cell. Every
    dimension other than ``time`` is summed over.
    """
    if variable not in ds or "time" not in ds[variable].dims:
        return
    pdf = ds[variable]
    if "mask" in ds:
        pdf = pdf.where(ds["mask"].astype(bool), 0)
    spatial = [dim for dim in pdf.dims if dim != "time"]
    mass = pdf.sum(spatial, skipna=True)  # NaN counts as 0
    empty = ~(mass > 0)
    if "time" in empty.dims:
        n_empty = int(empty.sum())
    else:
        n_empty = int(bool(empty))
    if n_empty == 0:
        return
    times = np.asarray(ds["time"].values)[np.asarray(empty.values, dtype=bool)]
    shown = ", ".join(str(t)[:16] for t in times[:5])
    more = ", ..." if len(times) > 5 else ""
    raise ValueError(
        f"The emission probability ({variable!r}) has no positive mass"
        f"{' inside the mask' if 'mask' in ds else ''} (NaN, 0 or negative) at"
        f" {n_empty} time step(s) ({shown}{more}). The HMM cannot run through"
        " them. Check for gaps in the tag data, a mask that removes every cell, or"
        " detections outside the model domain."
    )


def optimize_pdf(
    *,
    ds: xr.Dataset,
    adjustment_factor: float,
    truncate: float | None,
    maximum_speed: pint.Quantity,
    tolerance: float,
    earth_radius: pint.Quantity | None = None,
    dims: list[str] = ["cells"],
    conv_method: str = "FFTConv",
    ellipsoid: str = None,
    final: bool = False,
    single_behav: bool = True,
    multivariate: bool = False,
    save_parameters=False,
    storage_options: dict = None,
    target_root=".",
    normalization: str = "full_disc",
    land_barrier: bool = False,
    projection: str = "conservative",
    **kwargs,
) -> dict:
    """Optimize a temporal probability distribution.

     Parameters
     ----------
     ds : xarray.Dataset
         Dataset of emission probabilities
     adjustment_factor : float
         Factor value for the maximum fish's displacement
     truncate : float
         Truncating factor for convolution process
     maximum_speed : pint.Quantity
         Maximum fish's velocity
     tolerance : float
         Tolerance level for the optimised parameter search computation
     earth_radius : pint.Quantity, optional
         Radius of the Earth used for distance calculations. By default it is
         derived from the ``ellipsoid`` of the HEALPix grid (the DGGS attributes
         of ``cell_ids``), see :py:func:`earth_radius_from_ellipsoid`.
     dims : list of str, default: ["cells"]
         The list of the dimensions. Either ``["x", "y"]`` or ``["cells"]``
    conv_method : str, default "FFTConv"
        Define the convolution used by the predictor. It can be:
         -"LargeHealpixConv"=>"UpDownGaussian1DHealpix": convolution method based on working on upper cell size (Up) before going back to lower (Down),
         -"HealpixConv"=>"Gaussian1DHealpix": Simple convolution, slow,\\
         -"FFTConv"=>"FFTGaussian1DHealpix": Default, very fast, multiplies in fft space then comes back to real space,
         -"HealpixAnalyseConv"=>"GaussianHealpixAnalyse": sparse operator from healpix-analyse (WGS84 only),
         -"HealpixAnalyseLargeConv"=>"LargeGaussianHealpixAnalyse": large sigma, LargeConv.from_gaussian (WGS84 only),

     normalization : {"full_disc", "source"}, default "full_disc"
         Only for conv_method="HealpixAnalyseConv".
     land_barrier : bool, default False
         Only for conv_method="HealpixAnalyseConv": the non-ocean cells of ``mask``
         are passed as blocked cells.
     projection : {"conservative", "average"}, default "conservative"
         Only for conv_method="FFTConv".
     final : bool, default: False
         If True, optimize sigma by matching the predicted final state to the
         observed final position (``score_final_pos``) instead of the standard
         forward log-likelihood. Not currently supported together with
         multi-sigma optimization (``predictor_index`` in ``ds``).
    single_behav : bool, default: True
        Only used in multi-sigma mode when not multivariate. If False, one sigma
        per continuous segment. If True, one sigma per predictor value, optimized
        on the summed score of its segments.
    multivariate : bool, default: False
        Only used in multi-sigma mode. If True, optimize all sigmas jointly with
        scipy.optimize.minimize on the whole sequence (one sigma per predictor
        value), and ignore single_behav. If False, use the per-segment or
        per-value sequential optimization selected by single_behav.
        In multi-sigma mode, ``ds.attrs["sigma_bounds"]`` (set by
        :py:func:`stamp_parameter_indices_from_mask`) gives a maximum speed per
        predictor value; every predictor value in the data needs an entry.
        Without it, every behaviour is searched between ``1e-4`` and the bound
        derived from ``maximum_speed``.
     save_parameters : bool, default: False
         Whether to save the results under ``{target_root}/parameters.json``
     target_root : str, default: "."
         Root of the folder to save the results as a json file ``parameters.json``
         Only used if ``save_parameters=True``
     storage_options : dict, optional
         Dictionary containing storage options for connecting to the S3 bucket.
         Only used if ``save_parameters=True`` and that the saving is done on a S3 bucket.

     Returns
     -------
     params : dict
         A dictionary containing the optimization results (mainly, the sigma value of the Brownian movement model)
    """
    predictor_index = "predictor_index"

    if final and predictor_index in ds:
        raise NotImplementedError(
            f"final=True is not yet supported together with multi-sigma "
            f"optimization (dataset contains '{predictor_index}'). Use one or the other."
        )

    ds = ds.compute()
    _check_emission_mass(ds)

    if "cells" in ds.dims:
        ds = to_healpix(ds)
        as_radians = True
    else:
        raise ValueError("dims must be ['cells'], ['x','y'] is not used anymore")
        as_radians = False
    if ellipsoid is None:
        info = getattr(ds.dggs, "grid_info", None)
        ellipsoid = getattr(info, "ellipsoid", None) or ds["cell_ids"].attrs.get(
            "ellipsoid"
        )

    max_sigma = _get_max_sigma(
        ds, earth_radius, adjustment_factor, maximum_speed, as_radians
    )
    if final:
        max_sigma = 0.01
    sigma_bounds_dict = None
    if "predictor_index" in ds:
        speed_bounds_dict = ds.attrs.get("sigma_bounds", None)
        if speed_bounds_dict is None:
            # no per-behaviour bounds: every behaviour uses (1e-4, max_sigma),
            # derived from ``maximum_speed`` like the single-sigma case
            pass
        else:
            sigma_bounds_dict = {}
            for i in speed_bounds_dict.keys():
                maximum_speed_i = speed_bounds_dict[i][1]
                max_sigma_i = _get_max_sigma(
                    ds, earth_radius, adjustment_factor, maximum_speed_i, as_radians
                )
                sigma_bounds_dict[i] = (1e-4, max_sigma_i)
            print(f"dictionnaire des vitesses:{speed_bounds_dict}")
            print(f"dictionnaire des sigma:{sigma_bounds_dict}")

    # The largest sigma the optimiser can try bounds the convolution kernel.
    largest_sigma = max(
        [max_sigma] + [upper for _, upper in (sigma_bounds_dict or {}).values()]
    )
    predictor_factory = _get_predictor_factory(
        ds=ds,
        truncate=truncate,
        dims=dims,
        conv_method=conv_method,
        ellipsoid=ellipsoid,
        max_sigma=largest_sigma,
        normalization=normalization,
        land_barrier=land_barrier,
        projection=projection,
    )

    estimator = EagerEstimator(sigma=None, predictor_factory=predictor_factory)
    # ds.attrs["max_sigma"] = max_sigma  # limitation of the helper

    optimizer = EagerBoundsSearch(
        estimator,
        (1e-4, max_sigma),
        optimizer_kwargs={"disp": 3, "xtol": tolerance},
        sigma_bounds=sigma_bounds_dict,
    )

    if final:
        optimized = optimizer.fit_final_pos(ds)
    elif multivariate and predictor_index in ds:
        optimized, sigma_indices = optimizer.fit_multivariate_parameter(
            ds, predictor_index
        )
    elif predictor_index in ds:
        optimized, sigma_indices = optimizer.fit_multiple_single_parameters(
            ds, predictor_index, single_behav=single_behav
        )
    else:
        optimized = optimizer.fit_single_parameter(ds)

    params = optimized.to_dict()  # type: dict
    params = _update_params_dict(factory=predictor_factory, params=params)
    params.update(_get_package_versions())

    ds = ds.assign_attrs(
        ds.attrs
        | {
            "max_sigma": max_sigma,
            "sigma": params["sigma"],
            "predictor_factory": params["predictor_factory"],
        }
    )

    # adds sigma time indices in `params` in case of multi-sigma minimization
    if predictor_index in ds:
        params["sigma_indices"] = sigma_indices

    if save_parameters:
        try:
            path_to_json = Path(target_root) / "parameters.json"
            if storage_options is None:
                path_to_json.parent.mkdir(parents=True, exist_ok=True)
                str_path_to_json = str(path_to_json)
            else:
                str_path_to_json = _s3_path_to_str(path_to_json)

            with fsspec.open(
                str_path_to_json,
                "w",
                **{} if not target_root.startswith("s3://") else storage_options,
            ) as file:
                json.dump(params, file)

        except Exception:
            warnings.warn(
                f'An error occurred when attempting to export the results under "{path_to_json}".',
                RuntimeWarning,
            )
    return params, ds


def _load_emission(ds, target_root, storage_options, chunks):
    """Load and compute the emission dataset.

    Parameters
    ----------
    ds : xarray.Dataset or None
        Already-loaded emission dataset. If provided, it is used instead of
        reloading ``{target_root}/combined.zarr``.
    target_root : str or None
        Path to a folder containing ``combined.zarr``. Required if ``ds`` is None.
    storage_options : dict or None
        Additional information for ``xarray`` to open the ``.zarr`` array.
    chunks : dict
        Chunk size used to load the dataset.

    Returns
    -------
    xarray.Dataset
        The computed emission dataset.

    Raises
    ------
    ValueError
        If neither ``ds`` nor ``target_root`` is provided.
    """
    if ds is None:
        if target_root is None:
            raise ValueError(
                "You must provide either `ds` or `target_root` to load the dataset."
            )
        emission = xr.open_dataset(
            f"{target_root}/combined.zarr",
            engine="zarr",
            chunks={},
            inline_array=True,
            storage_options=storage_options,
        ).chunk(chunks)
    else:
        emission = ds

    emission = emission.compute()
    _check_emission_mass(emission)
    return emission


def _compute_predictor_indices(indices: list[list[int]]):
    # TODO: input checking...
    size = sum([len(sub_list) for sub_list in indices])
    acc = [None for _ in range(size)]

    for i in range(len(indices)):
        for index in indices[i]:
            acc[index] = i

    assert all([s is not None for s in acc])
    return np.array(acc).astype(np.int32)


def _build_estimator(emission, target_root, storage_options, ellipsoid=None):
    """Build the ``EagerEstimator`` from ``parameters.json`` and the emission.

    Converts the emission to HEALPix if needed, makes sure the
    ``predictor_index`` entry is present for multi-sigma estimators, and
    creates the predictor factory.

    Parameters
    ----------
    emission : xarray.Dataset
        Computed emission dataset (as returned by ``_load_emission``).
    target_root : str
        Path to a folder containing ``parameters.json``.
    storage_options : dict or None
        Additional information for ``fsspec`` to open ``parameters.json``.
    ellipsoid : optional
        Ellipsoid used by the HEALPix grid. Inferred from the emission if None.

    Returns
    -------
    estimator : EagerEstimator
        The estimator, ready for ``predict_proba`` and ``decode``.
    emission : xarray.Dataset
        The emission dataset, converted to HEALPix and with ``predictor_index``
        ensured when several sigma values are used.
    params : dict
        The content of ``parameters.json``.

    Raises
    ------
    ValueError
        If ``predictor_index`` is missing and cannot be restored from ``params``.
    RuntimeError
        If the predictor class is not recognized.
    """
    predictor_index = "predictor_index"

    with fsspec.open(
        f"{target_root}/parameters.json", mode="r", **(storage_options or {})
    ) as f:
        params = json.load(f)

    if not isinstance(params.get("predictor_factory"), dict):
        raise ValueError(
            f"{target_root}/parameters.json has no predictor_factory entry; write"
            " it with create_parameters."
        )
    factory_class = str(params["predictor_factory"].get("class"))
    if "Foscat1DHealpix" in factory_class:
        raise ValueError(
            'The predictor "Foscat1DHealpix" (found in the parameters file) has been '
            'removed together with the foscat dependency. Use "FFTGaussian1DHealpix" '
            '(conv_method="FFTConv", the default) instead: set conv_method/class_name '
            "accordingly and edit the parameters file. A sigma fitted with the removed "
            "predictor may need to be fitted again."
        )
    if "OldUpDownGaussian1DHealpix" in factory_class:
        raise ValueError(
            'The predictor "OldUpDownGaussian1DHealpix" (found in the parameters file) '
            "is kept as a class for comparison only and cannot be built from a "
            'parameters file. Use "UpDownGaussian1DHealpix" (conv_method="LargeHealpixConv") '
            'or "FFTGaussian1DHealpix" (conv_method="FFTConv") instead.'
        )
    # after the checks above, so that a removed predictor is reported first
    if "cells" in emission.dims:
        emission = to_healpix(emission)
        if ellipsoid is None:
            info = getattr(emission.dggs, "grid_info", None)
            ellipsoid = getattr(info, "ellipsoid", None) or emission[
                "cell_ids"
            ].attrs.get("ellipsoid")

    # one sigma value: every time step uses the same predictor
    if len(params["sigma"]) == 1:
        emission = emission.assign(
            predictor_index=("time", np.zeros(emission["time"].size).astype(np.int32))
        )
        warnings.warn(
            'A "predictor_index" entry (filled with 0) is added to the loaded `emission` dataset. the prediction will be run with a single sigma',
            RuntimeWarning,
        )
    # several sigma values: find or restore the predictor index
    else:
        if predictor_index in emission:
            index_data_type = emission[predictor_index].dtype
            if index_data_type != np.int32:
                emission[predictor_index] = emission[predictor_index].astype(np.int32)
                warnings.warn(
                    f'Entry "predictor_index" in the loaded `emission` dataset is cast to `np.int32` (found "{index_data_type}").',
                    RuntimeWarning,
                )
        elif "sigma_indices" in params:
            try:
                emission = emission.assign(
                    predictor_index=(
                        "time",
                        _compute_predictor_indices(params["sigma_indices"]),
                    )
                )
                warnings.warn(
                    'Entry "predictor_index" not found in the emission dataset: predictors\' indices were restored from the dictionary `params`.',
                    RuntimeWarning,
                )
            except Exception:
                raise ValueError(
                    'Entry "predictor_index" is missing in the emission dataset and predictors\' indices could not be restored from the dictionary `params`.'
                )
        else:
            raise ValueError(
                'The time indices for each sigma value is not defined in the `emission` (entry "predictor_index" is missing) and no indices found in the dictionary `params` (entry "sigma_indices" is missing).'
            )

    predictor_kwargs = params["predictor_factory"].get("kwargs", {})
    truncate_raw = predictor_kwargs.get("truncate")
    truncate = float(truncate_raw) if truncate_raw is not None else None
    max_sigma_raw = predictor_kwargs.get("max_sigma")
    max_sigma = float(max_sigma_raw) if max_sigma_raw not in (None, "None") else None

    def _as_bool(value):
        return str(value).strip().lower() in ("true", "1")

    normalization = predictor_kwargs.get("normalization") or "full_disc"
    land_barrier = _as_bool(predictor_kwargs.get("land_barrier", False))
    # files written before this option existed have no key: they get "conservative"
    projection = predictor_kwargs.get("projection") or "conservative"

    cls_name = params["predictor_factory"]["class"]  # type: str
    if "LargeGaussianHealpixAnalyse" in cls_name:
        predictor_factory = _get_predictor_factory(
            emission,
            truncate=truncate,
            conv_method="HealpixAnalyseLargeConv",
            dims=["cells"],
            ellipsoid=ellipsoid,
        )
    elif "GaussianHealpixAnalyse" in cls_name:
        predictor_factory = _get_predictor_factory(
            emission,
            truncate=truncate,
            conv_method="HealpixAnalyseConv",
            dims=["cells"],
            ellipsoid=ellipsoid,
            normalization=normalization,
            land_barrier=land_barrier,
        )
    elif "Gaussian2DCartesian" in cls_name:
        predictor_factory = _get_predictor_factory(
            emission, truncate=truncate, dims=["x", "y"], ellipsoid=ellipsoid
        )
    elif "UpDownGaussian1DHealpix" in cls_name:
        predictor_factory = _get_predictor_factory(
            emission,
            truncate=truncate,
            conv_method="LargeHealpixConv",
            dims=["cells"],
            ellipsoid=ellipsoid,
        )
    elif "FFTGaussian1DHealpix" in cls_name:
        predictor_factory = _get_predictor_factory(
            emission,
            truncate=truncate,
            conv_method="FFTConv",
            dims=["cells"],
            ellipsoid=ellipsoid,
            max_sigma=max_sigma,
            projection=projection,
        )
    elif "Gaussian1DHealpix" in cls_name:
        predictor_factory = _get_predictor_factory(
            emission,
            truncate=truncate,
            conv_method="HealpixConv",
            dims=["cells"],
            ellipsoid=ellipsoid,
        )
    else:
        raise RuntimeError("Could not infer predictor's class from the `.json` file.")

    estimator = EagerEstimator(
        sigma=params["sigma"], predictor_factory=predictor_factory
    )
    return estimator, emission, params


def compute_states(
    *,
    ds=None,
    target_root=None,
    storage_options=None,
    chunks,
    ellipsoid=None,
    save=True,
    **kwargs,
):
    """Compute the positional temporal probabilities (states) of the fish.

    Loads the emission dataset, builds the estimator, runs ``predict_proba``
    and optionally saves the result under ``states.zarr``.

    .. warning::
        ``target_root`` must not end with "/".

    .. note::
        If the estimator to load has multiple sigma values, their indices are
        expected to be defined in the entry "predictor_index"
        (``emission["predictor_index"]``), or restorable from
        ``params["sigma_indices"]``.

    Parameters
    ----------
    ds : xarray.Dataset, optional
        Already-loaded emission dataset. If provided, it is used instead of
        reloading ``{target_root}/combined.zarr``.
    target_root : str
        Path to a folder that must contain a folder ``combined.zarr`` and the file ``parameters.json``.
    storage_options : dict
        Additional information for ``xarray`` and ``fsspec`` to access the data.
    chunks : dict
        Chunk size to load the xarray.Dataset ``combined.zarr``.
    ellipsoid : optional
        Ellipsoid used by the HEALPix grid. Inferred from the emission if None.
    save : bool, default: True
        Whether to save the ``states`` distribution under ``states.zarr``.

    Returns
    -------
    states : xarray.Dataset
        The positional temporal probabilities. In case of multi-sigma
        optimization, it also adds the variable "sigma".

    See Also
    --------
    decode_trajectories
    pangeo_fish.hmm.estimator.EagerEstimator.predict_proba
    """
    emission = _load_emission(ds, target_root, storage_options, chunks)
    estimator, emission, params = _build_estimator(
        emission, target_root, storage_options, ellipsoid
    )

    states = estimator.predict_proba(emission)  # type: xr.DataArray
    states = (
        states.to_dataset()
        .chunk(chunks)
        .assign_attrs(
            emission.attrs | _get_package_versions() | {"sigma": params["sigma"]}
        )
    )  # type: xr.Dataset

    # adds the variable `sigma` (per time step) to `states`
    if len(params["sigma"]) > 1:
        sigma_indices = [
            list(group_indices)
            for group_indices in emission.groupby("predictor_index").groups.values()
        ]
        sigma_var = _compute_sigma_var(sigma_indices, params["sigma"])
        states = states.assign(sigma=("time", sigma_var))

    states = _with_dggs_attrs(states)

    if save:
        _save_zarr(states, f"{target_root}/states.zarr", storage_options)

    return states


def decode_trajectories(
    *,
    ds=None,
    target_root=None,
    states=None,
    storage_options=None,
    chunks,
    track_modes=["mean", "mode"],
    ellipsoid=None,
    additional_track_quantities=["speed", "distance"],
    save=True,
    **kwargs,
):
    """Decode the trajectories from the states of the fish.

    If ``states`` is not provided, it is loaded from ``{target_root}/states.zarr``.
    The longitudes are wrapped from [0, 360] to [-180, 180], and the
    trajectories are optionally saved as ``trajectories.parq``.

    .. warning::
        ``target_root`` must not end with "/".

    Parameters
    ----------
    ds : xarray.Dataset, optional
        Already-loaded emission dataset. If provided, it is used instead of
        reloading ``{target_root}/combined.zarr``.
    target_root : str
        Path to a folder that must contain ``combined.zarr``, ``parameters.json``
        and, if ``states`` is None, ``states.zarr``.
    states : xarray.Dataset, optional
        The positional temporal probabilities, as returned by ``compute_states``.
        If None, they are loaded from ``{target_root}/states.zarr``.
    storage_options : dict
        Additional information for ``xarray`` and ``fsspec`` to access the data.
    chunks : dict
        Chunk size to load the datasets.
    track_modes : list of str, default: ["mean", "mode"]
        Options for decoding trajectories.
    ellipsoid : optional
        Ellipsoid used by the HEALPix grid. Inferred from the emission if None.
    additional_track_quantities : list of str, default: ["speed", "distance"]
        Additional quantities to compute from the decoded tracks.
    save : bool, default: True
        Whether to save the trajectories under ``trajectories.parq``.

    Returns
    -------
    trajectories : movingpandas.TrajectoryCollection
        The tracks decoded from ``states``.

    Raises
    ------
    ValueError
        If ``states`` is None and ``target_root`` is not provided.

    See Also
    --------
    compute_states
    pangeo_fish.hmm.estimator.EagerEstimator.decode
    """
    import movingpandas as mpd

    from pangeo_fish import tracks

    emission = _load_emission(ds, target_root, storage_options, chunks)
    estimator, emission, _ = _build_estimator(
        emission, target_root, storage_options, ellipsoid
    )
    needs_states = not set(track_modes) <= {"viterbi", "viterbi_healpix"}
    print(needs_states)
    if states is None and needs_states:
        if target_root is None:
            raise ValueError(
                "You must provide either `states` or `target_root` to load the states."
            )
        states = xr.open_zarr(
            f"{target_root}/states.zarr", storage_options=storage_options
        ).chunk(chunks)

    trajectories = estimator.decode(
        emission,
        states.fillna(0) if states is not None else None,
        mode=track_modes,
        progress=False,
        additional_quantities=additional_track_quantities,
    )

    # --- FIX longitude [0, 360] -> [-180, 180] ---
    def _wrap_lon(traj):
        gdf = traj.df.copy()
        gdf = gdf.drop(columns=["speed", "distance"], errors="ignore")
        gdf["geometry"] = gdf.geometry.apply(
            lambda p: type(p)(((p.x + 180) % 360) - 180, p.y)
        )
        t = mpd.Trajectory(gdf, traj.id)
        return tracks.additional_quantities(t, quantities=additional_track_quantities)

    trajectories = mpd.TrajectoryCollection(
        [_wrap_lon(t) for t in trajectories.trajectories]
    )
    # ---------------------------------------------

    if save:
        save_trajectories(trajectories, target_root, storage_options, format="parquet")

    return trajectories


def plot_trajectories(
    *,
    target_root: str,
    track_modes: list[str],
    storage_options: dict,
    save_html=True,
    **kwargs,
):
    """Read decoded trajectories and plots an interactive visualization.
    Optionally, the plot can be saved as a HTML file.

    .. warning::
        ``target_root`` must not end with "/".

    Parameters
    ----------
    target_root : str
        Path to a folder that must contain a trajectory collection ``trajectories.parq``
    track_modes : list of str
        Names of the tracks
    storage_options : dict
        Additional information for ``xarray`` to open the ``.zarr`` array
    save_html : bool, default: True
        Whether to save the plot (under ``{target_root}/trajectories.html``)

    Returns
    -------
    plot : holoviews.Layout
        Interactive plot of the trajectories
    """

    trajectories = read_trajectories(
        track_modes, target_root, storage_options, format="parquet"
    )
    plots = [
        traj.hvplot(
            c="speed",
            tiles="OSM",  # "CartoLight",
            title=traj.id,
            cmap="cmo.speed",
            width=300,
            height=300,
        )
        for traj in trajectories.trajectories
    ]
    plot = hv.Layout(plots).cols(2)

    if save_html:
        path_to_html = Path(target_root) / "trajectories.html"
        if storage_options is None:
            path_to_html.parent.mkdir(parents=True, exist_ok=True)
            str_path = str(path_to_html)
        else:
            str_path = _s3_path_to_str(path_to_html)
        save_html_hvplot(plot, str_path, storage_options)

    return plot


def open_distributions(
    *, target_root: str, storage_options: dict, chunks: dict, chunk_time=24, **kwargs
):
    """Load and merge the ``emission`` and ``states`` probability distributions into a single dataset.

    .. warning::
        Since this function is assumed to be used for visualization and rendering tasks,\
        and that only 2D-indexed data is currently supported by ``pangeo-fish``, **the dataset returned is regridded to 2D.**

    Parameters
    ----------
    target_root : str
        Path to a folder that must contain the ``combined.zarr`` and ``states.zarr`` files.
        **Must not end with "/".**
    storage_options : dict
        Additional information for ``xarray`` to open the ``.zarr`` array
    chunks : dict
        Mapping of the chunk sizes for each dimension of the xarray.Datasets to load: namely, the ``.zarr`` arrays ``combined`` and ``states``
    chunk_time : int, default: 24
        Chunk size of the dimension "time" to use to chunk the result

    Returns
    -------
    data : xarray.Dataset
        The merged and cleaned dataset, 2D-indexed

    See Also
    --------
    pangeo_fish.helpers.plot_distributions and pangeo_fish.helpers.render_distributions.
    """
    with open(f"{target_root}/resampling_info.json") as f:
        resampling_info = json.load(f)
    bbox = resampling_info["bbox"]
    res = resampling_info["resolution_2D"]
    ellipsoid = resampling_info["ellipsoid"]
    refinement_level = resampling_info["refinement_level"]

    # Read whole storage chunks, then rechunk: a storage chunk can hold several
    # time steps, and asking xarray for smaller chunks would read it repeatedly.
    emission = (
        xr.open_dataset(
            f"{target_root}/combined.zarr",
            engine="zarr",
            chunks={},
            inline_array=True,
            storage_options=storage_options,
        )
        .pipe(_rechunk_existing, chunks)
        .rename_vars({"pdf": "emission"})
        .drop_vars(["final", "initial"], errors="ignore")
    )
    states = (
        xr.open_dataset(
            f"{target_root}/states.zarr",
            engine="zarr",
            chunks={},
            inline_array=True,
            storage_options=storage_options,
        )
        .pipe(_rechunk_existing, chunks)
        .where(emission["mask"])
    )

    data_hp = xr.merge([states, emission.drop_vars(["mask"])])

    # if the data is 1D indexed, regrid it to 2D
    # since this function is expected to be used for plotting and rendering tasks
    if "cells" in data_hp.dims:
        # data = to_healpix(data)
        # --- grille cible et resampler -------------------------------------------
        nx = res[0]
        ny = res[1]
        lon_target = np.linspace(bbox["longitude"][0], bbox["longitude"][1], nx)
        lat_target = np.linspace(bbox["latitude"][0], bbox["latitude"][1], ny)
        lon_2d, lat_2d = np.meshgrid(lon_target, lat_target)

        resampler_hp2grid = BilinearResampler(
            lon_deg=lon_2d.ravel(),
            lat_deg=lat_2d.ravel(),
            level=refinement_level,
            ellipsoid=ellipsoid,
        )
        target_coords = {"latitude": lat_target, "longitude": lon_target}

        data = dataset_to_2d(data_hp, resampler_hp2grid, (ny, nx), target_coords)
        # data = reshape_to_2d(data)

    data = data.assign_coords(longitude=center_longitude(data["longitude"], center=0))
    data = data.chunk({d: -1 if d != "time" else chunk_time for d in data.dims})

    return data


def plot_distributions(*, data: xr.Dataset, bbox=None, **kwargs):
    """Plot an interactive visualization of dataset resulting from the merging of ``emission`` and the ``states`` distributions.

    Parameters
    ----------
    data : xarray.Dataset
        A dataset that contains the ``emission`` and ``states`` variables
    bbox : mapping of str to tuple of float, optional
        The spatial boundaries of the area of interest. Must have the keys "longitude" and "latitude".

    Returns
    -------
    plot : holoviews.Layout
        Interactive plot of the ``states`` and ``emission`` distributions

    See Also
    --------
    pangeo_fish.helpers.open_distributions.
    """

    # TODO: adding coastlines reverts the xlim / ylim arguments
    plot1 = plot_map(data["states"], bbox)
    plot2 = plot_map(data["emission"], bbox)
    plot = hv.Layout([plot1, plot2]).cols(2)

    return plot


def render_frames(*, ds: xr.Dataset, time_slice: slice = None, **kwargs):
    """Helper function for rendering images.

    Parameters
    ----------
    ds : xarray.Dataset
        A dataset which the ``emission`` and ``states`` variables
    time_slice : slice, default: None
        Timesteps to render. If not provided, all timesteps are rendered (not recommended)

    Returns
    -------
    None : None
        Nothing is returned

    Other Parameters
    ----------------
    kwargs : dict
        Additional arguments passed to pangeo_fish.visualization.render_frame.
        See its documentation for more information.
    """

    if time_slice is not None:
        ds = ds.isel(time=time_slice)

    ds.map_blocks(
        render_frame, kwargs=kwargs, template=ds
    ).compute()  # to trigger the computation


def _render_video(frames_fp: list[str], video_fn: str, extension="gif", fps=10) -> str:

    def _is_format_available(format_name: str):
        formats = iio.config.known_plugins.keys()
        return format_name in formats

    if extension == "gif":
        kwargs = dict(uri=f"{video_fn}.gif", mode="I", fps=fps)

    elif extension == "mp4":
        if not _is_format_available("FFMPEG"):
            raise ModuleNotFoundError(
                "FFMPEG not found: have you installed imageio[ffmpeg]?"
            )

        kwargs = dict(
            uri=f"{video_fn}.mp4",
            mode="I",
            fps=fps,
            format="FFMPEG",
            codec="libx264",
            pixelformat="yuv420p",
            ffmpeg_params=["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2"],
        )

    else:
        raise ValueError(f'Unknown extension "{extension}".')

    pbar = tqdm.tqdm(sorted(frames_fp), file=sys.stdout)
    pbar.set_description("Rendering the video...")
    with iio.get_writer(**kwargs) as writer:
        for filename in pbar:
            image = iio.v3.imread(filename)
            writer.append_data(image)
    pbar.close()
    return kwargs["uri"]


def render_distributions(
    *,
    data: xr.Dataset,
    time_step=3,
    frames_dir="frames",
    output_path="states",
    extension="gif",
    fps=10,
    remove_frames=True,
    storage_options: dict = None,
    **kwargs,
):
    """Render a video of a dataset resulting from the merging of ``emission`` and the ``states`` distributions.

    Parameters
    ----------
    data : xarray.Dataset
        A dataset that contains the ``emission`` and ``states`` variables
    time_step : int, default: 3
        Time step to sample data from ``data``
    frames_dir : str, default: "frames"
        Name of the folder to save the images to
    output_path : str, default: "states"
        Path to save the video. In case of an AWS S3 uri, the video is first saved locally, and then send to the bucket
    extension : str, default: "gif"
        Name of the file extension of the video
        Either "gif" or "mp4". **In the latter case, make sure to have installed imageio[ffmpeg]**
    fps : int, default: 10
        Number of frames per second.
    remove_frames : bool, default: True
        Whether to delete the frames
    storage_options : dict, optional
        Dictionary containing storage options for connecting to the S3 bucket


    Returns
    -------
    video_fn : str
        Local path to the video

    See Also
    --------
    pangeo_fish.helpers.open_distributions.
    """

    # os.path.split(.) removes the "/"!
    path_root, filename = os.path.split(output_path)
    filename = filename.split(".")[0]
    if path_root:
        Path(path_root).mkdir(parents=True, exist_ok=True)
    # quick input checking
    if not all(var_name in data.variables for var_name in ["emission", "states"]):
        raise ValueError(
            '"emission" and/or "states" variable(s) not found in the dataset.'
        )
    if sorted(list(data.dims)) != ["time", "x", "y"]:
        raise ValueError(
            'The dataset must have its dimensions equal to ["time", "x", "y"].'
        )

    time_slice = slice(0, data["time"].size - 1, time_step)
    sliced_data = (
        data.isel(time=time_slice)
        .chunk({"time": 1, "x": -1, "y": -1})
        .pipe(lambda ds: ds.merge(ds[["longitude", "latitude"]].compute()))
    ).pipe(
        filter_by_states
    )  # type: xr.Dataset
    # add a time index
    sliced_data = sliced_data.assign_coords(
        time_index=("time", np.arange(sliced_data.sizes["time"]))
    )
    sliced_data = sliced_data.chunk({"time": 1, "x": -1, "y": -1})

    path_to_frames = Path(frames_dir)
    path_to_frames.mkdir(parents=True, exist_ok=True)

    # see pangeo-fish.visualization.render_frame()
    render_frames(ds=sliced_data, **(kwargs | {"frames_dir": frames_dir}))
    try:
        video_fp = _render_video(
            frames_fp=[file.resolve() for file in path_to_frames.glob("*.png")],
            video_fn=str(Path(path_root) / filename) if path_root else filename,
            extension=extension,
            fps=fps,
        )
        if path_root.startswith("s3://"):
            if storage_options is None:
                warnings.warn(
                    "Remote video uploading to S3 cancelled: no storage options found.",
                    RuntimeWarning,
                )
            else:
                s3 = s3fs.S3FileSystem(**storage_options)
                s3.put_file(video_fp, f"{path_root}/{video_fp}")
    except Exception as e:
        warnings.warn(
            "An error occurred when rendering the video:\n" + str(e), RuntimeWarning
        )
        video_fp = ""
    finally:
        pbar = tqdm.tqdm(path_to_frames.glob("*.png"), file=sys.stdout)
        pbar.set_description("Removing .png files")
        # we only know that the images are stored in `path_to_frames`
        if remove_frames:
            for filepath in pbar:
                os.remove(filepath)
        pbar.close()
    return video_fp


def multiplot_healpix(
    datasets: list[tuple[xr.Dataset, list[str]]],
    alpha=0.8,
):
    """
    Exemple of list: [(ds1, ["pdf"]), (ds2, ["pdf", "temp"])]
    """
    plots = []
    for ds, variables in datasets:
        ellipsoid = ds["cell_ids"].attrs.get("ellipsoid")
        for var_name in variables:
            plot = (
                ds[var_name]
                .compute()
                .dggs.decode(
                    {
                        "grid_name": "healpix",
                        "level": ds["cell_ids"].attrs.get("level"),
                        "indexing_scheme": "nested",
                        "ellipsoid": ellipsoid,
                    }
                )
                .dggs.explore(alpha=alpha)
            )
            plots.append(plot)
    return plots


def multi_map_with_synced_sliders(maps, width="300px", height="400px"):
    """
    Display several maps side by side with a synchronized 'time' slider.

    Parameters
    ----------
    maps : list
        List of map objects (must have .map, .sliders['time'], .layout)
    width, height : dimensions applied to each map

    Example
    -------
    multi_map_with_synced_sliders([m1, m2, m3])
    """
    if len(maps) < 1:
        raise ValueError("Il faut au moins une map.")

    # 1. Apply the size to each map
    for m in maps:
        m.layout.width = width
        m.layout.height = height

    # 2. Synchronize all 'time' sliders with each other (each one linked to the first)
    ref_slider = maps[0].sliders["time"]
    for m in maps[1:]:
        ipw.jslink((ref_slider, "value"), (m.sliders["time"], "value"))

    # 3. Build each block (map + slider below it)
    def map_with_slider_below(m):
        return ipw.VBox([m.map, m.sliders["time"]])

    blocks = [map_with_slider_below(m) for m in maps]

    return ipw.HBox(blocks)


def _find_time_intervals(df: pd.DataFrame, min_time: pd.Timedelta, min_dist: float):
    def _is_far_enough(
        lon1: float, lat1: float, lon2: float, lat2: float, min_dist: float
    ):
        dist = haversine_distance(lon1, lon2, lat1, lat2)
        return dist > min_dist

    if not all([k in df.columns for k in ["id", "longitude", "latitude"]]):
        raise ValueError(
            'The dataframe must have the columns "id", "longitude" and "latitude".'
        )

    time_delta = pd.Timedelta(np.timedelta64(0, "s"))
    first_row = df.iloc[0]
    last_time = first_row.name  # type: pd.Timestamp
    last_point = (
        first_row.longitude,
        first_row.latitude,
    )  # type: tuple[np.float64, np.float64]

    times = [last_time]

    for curr_time, row in df.iloc[1:].iterrows():
        time_delta += curr_time - last_time

        if _is_far_enough(*last_point, row.longitude, row.latitude, min_dist):
            times.append(last_time)
            times.append(curr_time)
            time_delta = pd.Timedelta(np.timedelta64(0, "s"))

            last_point = (row.longitude, row.latitude)
        if time_delta > min_time:
            times.append(curr_time)
            time_delta = pd.Timedelta(np.timedelta64(0, "s"))

            last_point = (row.longitude, row.latitude)

        last_time = curr_time
    return times


def compute_detection_time_intervals(
    *,
    tag: xr.DataTree,
    min_time: pd.Timedelta = pd.Timedelta(np.timedelta64(4, "D")),
    min_dist: float = 17.0,
    **kwargs,
):
    """
    Compute the time intervals based on the acoustic detections of a fish tag.
    Parameters
    ----------
    tag : xarray.DataTree
        The fish tag, assumed to have an entry "acoustic".
    min_time : pandas.Timedelta, optional
        Minimum time length for the intervals (defaults to ``pd.Timedelta(np.timedelta64(4, "D"))``).
    min_dist : float, default: 17.0
        Minimum distance between the detections to set apart different intervals, in kilometers.
    Returns
    -------
    array of pandas.Timestamps
        The list of timestamps that delimit the detections.
    """

    def _mapper(string: str):
        keys = ["id", "longitude", "latitude"]
        for k in keys:
            if k in string:
                return k
        return string

    # input checking of the acoustic detections
    if "acoustic" not in tag:
        raise ValueError("No acoustic detection found in tag.")
    if tag["acoustic"].ds.to_dataframe().empty:
        raise ValueError("The acoustic detection data found in tag is empty.")

    # input checking of the intervals' minima
    if min_dist <= 0.0:
        raise ValueError(
            f'The minimum distance must be strictly positive (received: "{min_dist}").'
        )
    if min_time <= pd.Timedelta(np.timedelta64(0, "s")):
        raise ValueError(
            f'The minimum interval time must be strictly positive (received: "{min_time}").'
        )

    detection_times_df = (
        tag["acoustic"].ds.to_dataframe().rename(mapper=_mapper, axis=1)
    )
    interval_times = _find_time_intervals(detection_times_df, min_time, min_dist)
    return interval_times


def _time_indices_in_ds(ds: xr.Dataset, times: list[pd.Timestamp]):
    """Return the time indices in ``ds`` that split ``ds`` according to the list of timestamps ``times``."""
    indices = []
    # adds the time indices
    ds = ds.assign_coords(time_index=("time", np.arange(ds.sizes["time"])))

    for time in times:
        index = ds.sel(time=time, method="nearest")["time_index"].to_numpy().item()
        indices.append(index)
    return indices


def stamp_parameter_indices(
    *,
    pdf: xr.Dataset,
    times: list[pd.Timestamp],
    index_key: str = "predictor_index",
    **kwargs,
):
    """
    Add a index-like integer variable to a dataset based on a list of times.
    Parameters
    ----------
    pdf : xarray.Dataset
        The dataset to add the variable to. It must have a time index.
    times : array of pandas.Timestamp
        The list of timestamps to assign the index-like values.
    index_key : str, default: "predictor_index"
        Name of the variable to add.
    Returns
    -------
    xarray.Dataset
        The dataset `pdf` with the new variable whose name is the value of `index_key`.
    Notes
    -----
    The time indices in `pdf` are selected with the method "nearest".
    Examples
    --------
    >>> import pandas as pd
    >>> import xarray as xr
    >>> import numpy as np
    >>> ds = xr.Dataset(
    ...     {"temperature": ("time", np.arange(10))},
    ...     coords={
    ...         "time": xr.date_range("2000-01-01 12:00:00", freq="60 s", periods=10)
    ...     },
    ... )
    >>> print(stamp_parameter_indices(ds, [pd.Timestamp("2000-01-01 12:05:00")]))
    <xarray.Dataset> Size: 200B
    Dimensions:          (time: 10)
    Coordinates:
    * time             (time) datetime64[ns] 80B 2000-01-01T12:00:00 ... 2000-0...
    Data variables:
        temperature      (time) int64 80B 0 1 2 3 4 5 6 7 8 9
        predictor_index  (time) int32 40B 0 0 0 0 0 0 1 1 1 1
    """

    time_indices = _time_indices_in_ds(pdf, times)
    acc = []
    padded_time_indices = time_indices + [pdf.sizes["time"] - 1]

    for i in range(len(padded_time_indices)):
        if i == 0:
            tmp = [i] * (padded_time_indices[i] + 1)
        else:
            tmp = [i] * (padded_time_indices[i] - padded_time_indices[i - 1])
        acc.append(tmp)

    indices = sum(acc, start=[])
    return pdf.assign(**{index_key: ("time", np.array(indices).astype(np.int32))})


def _compute_sigma_var(indices: list[list[int]], values: list[float]):
    """Return a numpy array composed of the values in ``values`` according to the indices in ``indices``."""
    # TODO: input checking...
    var_size = sum([len(sub_list) for sub_list in indices])
    var_list = [None for _ in range(var_size)]
    for i, v in enumerate(values):
        for index in indices[i]:
            var_list[index] = v
    assert all([s is not None for s in var_list])
    return np.array(var_list)


def stamp_parameter_indices_from_mask(
    *, pdf, mask, index_key: str = "predictor_index", sigma_bounds_dict=None
):
    """Add a per-time parameter index (0/1) to a dataset from a temporal binary mask.

    The mask is converted to ``int32`` and attached to ``pdf`` as a new variable along the
    ``time`` dimension. It is matched to ``pdf`` by position, not by label: the i-th mask
    value is assigned to the i-th time step.

    Parameters
    ----------
    pdf : xarray.Dataset
        Dataset with a ``time`` dimension.
    mask : array-like or xarray.DataArray
        Binary values (0/1 or boolean), one per time step of ``pdf``, in the same order.
    index_key : str, optional
        Name of the variable to add. Default is ``"predictor_index"``.
    sigma_bounds_dict : dict, optional
        Speed bounds per behaviour,
        ``{predictor value: (minimum speed, maximum speed)}``, for example
        ``{0: (0, max_speed_0), 1: (0, max_speed_1)}`` with ``pint`` speeds.
        Stored as ``attrs["sigma_bounds"]`` (not set if omitted).
        :py:func:`optimize_pdf` turns each maximum
        speed into the upper bound of that behaviour's sigma; the minimum speed is not
        used (the lower bound is always ``1e-4``). If omitted, every behaviour uses the
        bound derived from ``maximum_speed``.
    Returns
    -------
    xarray.Dataset
        A new dataset (``pdf`` is not modified) identical to ``pdf`` with an additional
        variable ``index_key`` of dtype ``int32`` and dimension ``time``. Its value is 1
        where the mask is 1 (e.g. tide detected, so the tide likelihood applies) and 0
        elsewhere. If ``sigma_bounds_dict`` is given, it is stored as
        ``attrs["sigma_bounds"]``.

    Raises
    ------
    ValueError
        If the length of ``mask`` differs from the size of the ``time`` dimension of ``pdf``.

    Examples
    --------
    >>> pdf = stamp_parameter_indices_from_mask(
    ...     pdf=emission, mask=tide_mask, sigma_bounds_dict={0: (1, 2), 1: (2, 3)}
    ... )
    >>> pdf["predictor_index"]
    """
    mask_arr = np.asarray(mask).astype(np.int32)

    if mask_arr.shape[0] != pdf.sizes["time"]:
        raise ValueError(
            f"The mask (size {mask_arr.shape[0]}) does not match "
            f"the 'time' dimension of pdf (size {pdf.sizes['time']})."
        )
    stamped = pdf.assign(**{index_key: ("time", mask_arr)})
    if sigma_bounds_dict is not None:
        stamped = stamped.assign_attrs(sigma_bounds=sigma_bounds_dict)
    return stamped


def create_parameters(
    sigma,
    sigma_indices=None,
    predictor_indices=None,
    n_steps=None,
    single_behav=True,
    predictor_factory=None,
    predictors=None,
    class_name="FFTGaussian1DHealpix",
    comment="Custom parameters",
    save_parameters=False,
    storage_options=None,
    target_root=".",
):
    """
    Create a parameters dictionary compatible with pangeo-fish and
    optionally save it as parameters.json.

    Parameters
    ----------
    sigma : list[float]
        List of sigma values.
    sigma_indices : list[list[int]], optional
        Time indices associated with each sigma. If None, they are computed
        from ``predictor_indices``. Takes precedence over ``predictor_indices``.
    predictor_indices : array-like of int, optional
        One predictor index per time step, used to build ``sigma_indices``
        when it is not provided.
    class_name : str, default "FFTGaussian1DHealpix"
        Define the convolution used by the predictor. It can be:
        "UpDownGaussian1DHealpix",
        "Gaussian1DHealpix",
        "FFTGaussian1DHealpix",
        "GaussianHealpixAnalyse",
        "LargeGaussianHealpixAnalyse"
    single_behav : bool, default=True
        Only used when ``sigma_indices`` is None. If False, one list of time
        indices per continuous segment. If True, one list per predictor value.
    predictor_factory : dict, optional
        Predictor factory description.
    predictors : optional
        Predictor values.
    comment : str
        Comment stored in the json file.
    save_parameters : bool, default=False
        Save the parameters to {target_root}/parameters.json.
    storage_options : dict, optional
        Storage options for S3.
    target_root : str, default="."
        Output directory.

    Returns
    -------
    dict
        Parameters dictionary.
    """
    if class_name == "Foscat1DHealpix":
        raise ValueError(
            'class_name "Foscat1DHealpix" has been removed together with the foscat '
            'dependency. Use "FFTGaussian1DHealpix" (the default) instead.'
        )
    if class_name == "OldUpDownGaussian1DHealpix":
        raise ValueError(
            'class_name "OldUpDownGaussian1DHealpix" is kept as a class for comparison '
            "only and cannot be built from a parameters file. Use "
            '"UpDownGaussian1DHealpix" or "FFTGaussian1DHealpix" instead.'
        )
    if class_name not in [
        "UpDownGaussian1DHealpix",
        "Gaussian1DHealpix",
        "FFTGaussian1DHealpix",
        "GaussianHealpixAnalyse",
        "LargeGaussianHealpixAnalyse",
    ]:
        raise ValueError(
            f'Unknown class_name "{class_name}". Expected "Gaussian1DHealpix", "FFTGaussian1DHealpix", "UpDownGaussian1DHealpix", "GaussianHealpixAnalyse" or "LargeGaussianHealpixAnalyse".'
        )
    if predictor_factory is None:
        predictor_factory = {
            "class": class_name,
            "kwargs": {
                "grid_info": "HealpixInfo(level=11, ellipsoid=None, indexing_scheme='nested')",
                "sigma": None,
                "truncate": 4.0 if class_name == "Gaussian1DHealpix" else None,
                "kernel_size": None,
                **(
                    {"projection": "conservative"}
                    if class_name == "FFTGaussian1DHealpix"
                    else {}
                ),
            },
        }

    if sigma_indices is None:
        if predictor_indices is not None:
            sigma_indices = group_sigma_indices(
                predictor_indices, single_behav=single_behav
            )
        elif n_steps is not None and len(sigma) == 1:
            sigma_indices = [list(range(n_steps))]
        else:
            raise ValueError(
                "Provide sigma_indices or predictor_indices, or n_steps with a single sigma."
            )
    if len(sigma) != len(sigma_indices):
        raise ValueError(
            f"Got {len(sigma)} sigma value(s) for {len(sigma_indices)} sigma index group(s). "
            "With single_behav=False there must be one sigma per continuous segment; "
            "use single_behav=True for one sigma per predictor value."
        )
    params = {
        "sigma": sigma,
        "sigma_indices": sigma_indices,
        "predictors": predictors,
        "predictor_factory": predictor_factory,
        "comment": comment,
    }
    if save_parameters:
        try:
            path_to_json = Path(target_root) / "parameters.json"

            if storage_options is None:
                path_to_json.parent.mkdir(parents=True, exist_ok=True)
                str_path_to_json = str(path_to_json)
            else:
                str_path_to_json = _s3_path_to_str(path_to_json)

            with fsspec.open(
                str_path_to_json,
                "w",
                **{} if not target_root.startswith("s3://") else storage_options,
            ) as file:
                json.dump(params, file, indent=4)

        except Exception:
            warnings.warn(
                f'An error occurred when attempting to export the results under "{path_to_json}".',
                RuntimeWarning,
            )

    return params


def hand_test_parameter(
    emission: xr.Dataset = None,
    sigma_tested: list = [0.004],
    sigma_indices: list[list[int]] = None,
    single_behav=True,
    Conv_method: str = "FFTGaussian1DHealpix",
    target_root: str = ".",
    saving_root: str = "/hand_sigma",
    default_chunk_dims=None,
    storage_options=None,
):
    """
    Load an emission dataset, save it under a dedicated sub-folder, and
    generate the corresponding parameters.json for a given set of sigma
    values to test.

    This is typically used to prepare a "hand-tuned" sigma test folder:
    the emission distributions are (re)written next to a parameters.json
    describing the sigma(s) to evaluate, so that downstream pangeo-fish
    steps can pick them up from `target_root/saving_root`.

    Parameters
    ----------
    emission : xr.Dataset, optional
        Emission dataset to use. If None (default), it is loaded from
        `{target_root}/combined.zarr`.
    sigma_tested : list[float], default=[0.004]
        List of sigma values to test.
    sigma_indices : list[list[int]], optional
        Time indices associated with each sigma. If None, they are computed
        from ``predictor_indices``. Takes precedence over ``predictor_indices``.
    single_behav : bool, default=True
        Only used when ``sigma_indices`` is None. If False, one list of time
        indices per continuous segment. If True, one list per predictor value.
    Conv_method : str, default="FFTGaussian1DHealpix"
        Convolution class name used to build the predictor factory
        (see `create_parameters` for the accepted names). The default is the
        class behind ``conv_method="FFTConv"``, the default of `optimize_pdf`.
    target_root : str, default=""
        Root directory where the input `combined.zarr` is read from, and
        under which `saving_root` is created for the outputs.
    saving_root : str, default="/hand_sigma"
        Sub-folder (relative to `target_root`) where the emission dataset
        and parameters.json are written.
    default_chunk_dims : dict, optional
        Chunk sizes used when opening the input zarr with dask
        (passed as `chunks=` to `xr.open_dataset`). Ignored if `emission`
        is already provided.
    storage_options : dict, optional
        Storage options for remote stores (e.g. S3), used both when
        opening the input zarr and when writing the output zarr.

    Returns
    -------
    dict
        Parameters dictionary, as returned by `create_parameters`, also
        saved as `{target_root}{saving_root}/parameters.json`.
    Raises
    ------
    ValueError
        If neither ``sigma_indices`` nor ``predictor_indices`` is provided,
        or if ``class_name`` is unknown.
    """
    # Open the distributions
    emission = (
        xr.open_dataset(
            f"{target_root}/combined.zarr",
            engine="zarr",
            chunks={},
            inline_array=True,
            storage_options=storage_options,
        ).chunk(default_chunk_dims or {})
        if emission is None
        else emission
    )
    Path(f"{target_root}{saving_root}").mkdir(parents=True, exist_ok=True)

    n_steps = emission.sizes["time"]
    params = create_parameters(
        sigma=sigma_tested,
        sigma_indices=sigma_indices,
        predictor_indices=(
            emission["predictor_index"].values
            if sigma_indices is None
            and len(sigma_tested) > 1
            and "predictor_index" in emission
            else None
        ),
        n_steps=n_steps,
        single_behav=single_behav,
        class_name=Conv_method,
        target_root=f"{target_root}{saving_root}",  # stayconsistent here
        save_parameters=True,
        storage_options=storage_options,
    )

    # Create a new folder
    # A rechunked read retains the source store's encoding. For this new store,
    # derive safe storage chunks from the current Dask layout instead.
    emission = emission.copy(deep=False)
    for name in emission.variables:
        emission[name].encoding.pop("chunks", None)
    emission.to_zarr(
        f"{target_root}{saving_root}/combined.zarr",
        mode="w",
        consolidated=True,
        storage_options=storage_options,
        zarr_format=2,
    )
    return params
