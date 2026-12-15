from __future__ import annotations

import ast
import atexit
import hashlib
import inspect
import json
import logging
import os
import re
import shutil
import sys
import tempfile
import warnings
from collections.abc import Mapping
from contextlib import ExitStack
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING

import copernicusmarine
import dask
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
import tqdm
import xarray as xr
import xdggs  # noqa: F401
from matplotlib.figure import Figure
from pint_xarray import unit_registry as ureg
from scipy import ndimage
from toolz.dicttoolz import valfilter
from toolz.functoolz import curry  # to change

import pangeo_fish.distributions as distrib
from pangeo_fish import runstore, storage
from pangeo_fish.acoustic import emission_probability
from pangeo_fish.credible_region import (
    cell_areas_km2,
    credible_region,
    credible_region_table,
    plot_credible_sheet,
    plot_credible_track,
)
from pangeo_fish.dggs import (
    canonical_ellipsoid,
    for_explore,
    resolve_ellipsoid,
    zuniq_ellipsoid,
)
from pangeo_fish.diff import check_aggregate, diff_z
from pangeo_fish.drycells import _apply_min_water_depth
from pangeo_fish.grid import center_longitude
from pangeo_fish.hmm.decode import (
    mean_track,
    mean_track_mixed,
    mixed_states_density,
    modal_track,
    modal_track_mixed,
    viterbi_posterior_mixed,
)
from pangeo_fish.hmm.estimator import ChunkedEstimator, EagerEstimator
from pangeo_fish.hmm.filter import time_chunk_bytes
from pangeo_fish.hmm.mixed import LAND_HANDLING, SHORTEST_PATH, MixedWaterKernels
from pangeo_fish.hmm.optimize import EagerBoundsSearch
from pangeo_fish.hmm.optimize.scipy import detect_segments, group_sigma_indices
from pangeo_fish.hmm.prediction import (
    FFTGaussian1DHealpix,
    GaussianHealpixAnalyse,
    GaussianMixedHealpixAnalyse,
    LargeGaussianHealpixAnalyse,
    UpDownGaussian1DHealpix,
)
from pangeo_fish.io import (
    open_copernicus_catalog,
    open_tag,
    prepare_dataset,
    read_stations,
    save_html_hvplot,
)
from pangeo_fish.mixed import (
    STUCK_LEAVING_MASS,
    check_same_leaves,
    leaf_area_km2,
    read_leaf_set,
    stuck_leaves,
)
from pangeo_fish.pdf import (
    DEFAULT_EXCLUDE,
    combine_emission_pdf,
    count_never_valid,
    fill_missing_water_cells,
    normal,
)
from pangeo_fish.sigma import (
    DEFAULT_SIGMA_MIN_KM,
    SIGMA_UNITS,
    length_to_km,
    lengths_to_km,
    parameters_in_km,
    sigma_variable_in_km,
    unit_keys,
)
from pangeo_fish.storage import _with_dggs_attrs
from pangeo_fish.tags import (
    adapt_model_time,
    select_end_event,
    to_time_slice,
)
from pangeo_fish.time_steps import (
    BOUNDS_COORDS,
    LABELS,
    TimeStepError,
    carry_time_bounds,
    clip_steps,
    hmm_time_steps,
    model_on_steps,
    product_time_label,
    reshape_by_steps,
    select_model_windows,
    steps_from_dataset,
)
from pangeo_fish.utils import (
    cell_size_km,
    cell_size_rad,
    ellipsoid_radius,
    geodesic_distance,
    temporal_resolution,
)
from pangeo_fish.visualization import (
    _load_map_features,
    DENSITY_LABEL,
    MIXED_GRID_ATTR,
    filter_by_states,
    plot_map,
    render_frame,
    states_to_plot,
)

if TYPE_CHECKING:
    import torch

logger = logging.getLogger(__name__)

__all__ = [
    "to_healpix",
    "earth_radius_from_ellipsoid",
    "load_tag",
    "update_stations",
    "compute_detection_time_intervals",
    "plot_tag",
    "load_model",
    "list_reference_models",
    "compute_diff",
    "open_diff_dataset",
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
    "credible_region",
    "credible_region_table",
    "cell_areas_km2",
    "plot_credible_track",
    "plot_credible_sheet",
    "create_cluster",
]


def _healpix_analyse_source():
    """Where the ``healpix-analyse`` in use comes from.

    ``version`` and ``commit`` are those of the installed distribution (the commit
    from ``direct_url.json``, i.e. ``pip install git+...``; ``None`` for a release
    from an index, or without that file). ``module_path`` is the file of the module
    actually imported, and ``matches_distribution`` tells whether it lies in the
    distribution's location: a copy put first on ``PYTHONPATH`` does not, and then
    ``version`` and ``commit`` describe another code than the one that ran.
    Without metadata, ``version``, ``commit`` and ``matches_distribution`` are
    ``None``.
    """
    import json
    from importlib.metadata import PackageNotFoundError, distribution

    try:
        import healpix_analyse

        module_path = str(Path(healpix_analyse.__file__).resolve())
    except Exception:
        module_path = None
    try:
        dist = distribution("healpix-analyse")
    except PackageNotFoundError:
        return {
            "version": None,
            "commit": None,
            "module_path": module_path,
            "matches_distribution": None,
        }
    commit = None
    try:
        direct = json.loads(dist.read_text("direct_url.json") or "null")
        commit = ((direct or {}).get("vcs_info") or {}).get("commit_id")
    except (ValueError, AttributeError):
        pass
    matches = None
    if module_path is not None:
        try:
            matches = Path(module_path).is_relative_to(
                Path(str(dist.locate_file(""))).resolve()
            )
        except Exception:
            matches = None
    return {
        "version": dist.version,
        "commit": commit,
        "module_path": module_path,
        "matches_distribution": matches,
    }


_SCHEDULER_ADDRESS_RE = re.compile(r"tcp://\[?[0-9a-f:.]+\]?:[0-9]+")
_CLUSTER_SCHEME_RE = re.compile(r"(?P<type>[^:]+):(?P<data>.+)")
_CLUSTER_SPECS = (
    '"local", a scheduler address "tcp://<ip>:<port>" or "dask-hpcconfig:<name>"'
)


def create_cluster(spec, *, scale=None, additional_kwargs=None, worker_timeout=300):
    """Create a dask cluster from a spec, or connect to one, and return a client.

    Parameters
    ----------
    spec : str
        The method of creating a cluster:

        - ``"local"``: a :py:class:`distributed.LocalCluster`
        - the scheduler address of a running cluster: ``"tcp://<ip>:<port>"``
        - ``"dask-hpcconfig:<name>"``: the configuration ``name`` of ``dask-hpcconfig``
          (imported only then)

    scale : int or mapping, optional
        Scale the cluster after creation (an integer, or the keyword arguments of
        ``cluster.scale``). Not allowed with a scheduler address.
    additional_kwargs : mapping, optional
        Additional keyword arguments passed to the cluster (or to the client, with a
        scheduler address).
    worker_timeout : float or None, default: 300
        Seconds to wait for the first worker on a newly created cluster.
        The helper closes the cluster if the wait fails. Use None for an
        unlimited wait.

    Returns
    -------
    client : distributed.Client
        The client of the cluster. With a ``"local"`` or ``"dask-hpcconfig:"`` spec,
        it has waited for one worker.

    Raises
    ------
    ValueError
        If ``spec`` is not one of the accepted forms, or if ``scale`` is given with
        a scheduler address or requests zero workers.
    TimeoutError
        If no worker starts within ``worker_timeout``.
    """
    additional_kwargs = dict(additional_kwargs or {})

    if not isinstance(spec, str):
        raise ValueError(f"invalid cluster spec {spec!r}: use {_CLUSTER_SPECS}")

    if _SCHEDULER_ADDRESS_RE.fullmatch(spec) is not None:
        if scale is not None:
            raise ValueError(
                "it is impossible to modify the cluster using the scheduler address"
            )
        from distributed import Client

        return Client(spec, **additional_kwargs)

    if isinstance(scale, (int, np.integer)) and scale < 1:
        raise ValueError("scale must request at least one worker")
    if isinstance(scale, Mapping):
        # ``cluster.scale(n=0)`` / ``cluster.scale(jobs=0)`` would leave no worker
        for key in ("n", "jobs"):
            value = scale.get(key)
            if isinstance(value, (int, np.integer)) and value < 1:
                raise ValueError(f"scale[{key!r}] must request at least one worker")
    if spec == "local":
        from distributed import LocalCluster

        if scale is None and additional_kwargs.get("n_workers") == 0:
            raise ValueError("a local cluster must start at least one worker")
        cluster = LocalCluster(**additional_kwargs)
    else:
        match = _CLUSTER_SCHEME_RE.match(spec)
        if match is None or match.group("type") != "dask-hpcconfig":
            raise ValueError(f"invalid cluster spec {spec!r}: use {_CLUSTER_SPECS}")

        import dask_hpcconfig

        cluster = dask_hpcconfig.cluster(match.group("data"), **additional_kwargs)

    with ExitStack() as cleanup:
        cleanup.callback(cluster.close)
        if isinstance(scale, Mapping):
            cluster.scale(**scale)
        elif scale is not None:
            cluster.scale(scale)
        client = cluster.get_client()
        cleanup.callback(client.close)
        client.wait_for_workers(1, timeout=worker_timeout)
        cleanup.pop_all()
    return client


def _get_package_versions():
    from importlib.metadata import PackageNotFoundError

    # reference for the chosen key
    # https://cfconventions.org/Data/cf-conventions/cf-conventions-1.12/cf-conventions.html#description-of-file-contents
    packages = []
    for package in [
        "pangeo-fish",
        "healpix-analyse",
        "healpix-geo",
        "xdggs",
        "xarray",
    ]:
        try:
            text = f"{package} == {version(package)}"
        except PackageNotFoundError:
            text = f"{package} == None"
        if package == "healpix-analyse":
            source = _healpix_analyse_source()
            commit = source["commit"]
            text += f" (git {commit})" if commit else " (no git commit)"
            if source["matches_distribution"] is False:
                text += f" (module imported from {source['module_path']})"
        packages.append(text)
    return {"comment": ", ".join(packages)}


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
    """Save ``ds`` as its own Zarr store (format 3); warn in case of failure.

    HEALPix datasets go through :py:func:`pangeo_fish.storage.write_healpix_zarr`.
    The workflow steps write to the run instead (:py:mod:`pangeo_fish.runstore`).
    """
    path_to_zarr = path + ".zarr" if not path.endswith(".zarr") else path
    try:
        if storage.grid_kind(ds) is not None:
            storage.write_healpix_zarr(
                ds, path_to_zarr, storage_options=storage_options
            )
        else:
            storage.write_plain_zarr(ds, path_to_zarr, storage_options=storage_options)
    except Exception as error:
        warnings.warn(
            f'An error occurred when saving a .zarr array to "{path_to_zarr}": {error}',
            RuntimeWarning,
        )


def _save_step(ds, target_root, step, storage_options=None, time_chunk=None):
    """Add one workflow step to the run ``target_root``.

    A refusal of the run store raises
    (:py:class:`pangeo_fish.runstore.RunStoreError`: the step is already in the
    run (:py:class:`~pangeo_fish.runstore.RunExistsError`), another grid or time,
    a missing coordinate, an entry of the user in the way, a run being deleted).
    Other errors of the storage (a lost connection, no permission, a full disk)
    are turned into a warning, as for the other saves of the helpers.

    Returns the variables of the step as stored (lazy, see
    :py:func:`pangeo_fish.runstore.write_step`), or ``None`` after such a warning.
    """
    try:
        return runstore.write_step(
            ds,
            target_root,
            step,
            storage_options=storage_options,
            time_chunk=time_chunk,
        )
    except runstore.RunStoreError:
        # the next steps must not go on with the results stored earlier
        raise
    except Exception as error:
        warnings.warn(
            f'An error occurred when saving the step "{step}" to "{target_root}": {error}',
            RuntimeWarning,
        )
        return None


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


def _is_mixed_grid(ds) -> bool:
    """A dataset on a mixed-level grid (a ``zuniq`` coordinate)."""
    return "zuniq" in ds.coords


def _check_grid_matches_method(ds, conv_method):
    """A ``zuniq`` grid goes with ``HealpixAnalyseMixedConv`` and nothing else."""
    mixed = _is_mixed_grid(ds)
    if mixed and conv_method != "HealpixAnalyseMixedConv":
        raise ValueError(
            "the dataset is on a mixed-level grid (a zuniq coordinate): use"
            f' conv_method="HealpixAnalyseMixedConv", not "{conv_method}".'
        )
    if not mixed and conv_method == "HealpixAnalyseMixedConv":
        raise ValueError(
            'conv_method="HealpixAnalyseMixedConv" needs a mixed-level grid: a'
            " dataset with a zuniq coordinate on the dimension cells."
        )


def _factory_kernels(factory):
    """The ``MixedWaterKernels`` of a predictor factory, or ``None``."""
    return (getattr(factory, "keywords", None) or {}).get("kernels")


def _check_leaves(emission, factory, states=None):
    """The emission (and ``states``) are on the leaves of the kernels, in order.

    The leaf order is the order of the arrays handed to the HMM, which only sees
    numpy arrays: a reordered term would be combined position by position.
    """
    kernels = _factory_kernels(factory)
    if kernels is None:
        return
    terms, names = [emission], ["emission"]
    if states is not None:
        terms.append(states)
        names.append("states")
    check_same_leaves(kernels.leaf_set, *terms, names=("kernel leaf set", *names))


def _parse_none(value):
    return None if value is None or str(value) == "None" else value


def _mixed_settings(kwargs, n_sigma):
    """The settings of ``MixedWaterKernels`` as recorded in the parameters of a run."""
    max_step = _parse_none(kwargs.get("max_step_km"))
    cache = _parse_none(kwargs.get("kernel_cache_size"))
    truncate = _parse_none(kwargs.get("truncate"))
    return {
        "land_handling": kwargs.get("land_handling") or "lattice",
        "shortest_path": kwargs.get("shortest_path") or "scipy",
        "max_step_km": None if max_step is None else float(max_step),
        "kernel_cache_size": max(3, n_sigma) if cache is None else int(cache),
        "truncate": None if truncate is None else float(truncate),
        "ellipsoid": _parse_none(kwargs.get("ellipsoid")),
        "csr_backend": _parse_none(kwargs.get("csr_backend")),
    }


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
        if k not in ("cell_ids", "blocked_cells", "kernels")
    }
    kernels = _inspect_curry_obj(factory).get("kernels")
    if kernels is not None:  # the settings, not the object with its operators
        kwargs |= {k: str(v) for k, v in kernels.settings.items()}
        kwargs["normalization"] = "source"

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

    # a name or, with xdggs 0.7, the parameters of the ellipsoid. xdggs reads a
    # missing ellipsoid as a sphere: give it the default one explicitly.
    attrs["ellipsoid"] = resolve_ellipsoid(attrs.get("ellipsoid"))

    if "indexing_scheme" not in attrs.keys():
        attrs["indexing_scheme"] = "nested"
        attrs["grid_name"] = "healpix"
    decoded = ds.dggs.decode({"grid_name": "healpix"} | attrs)
    decoded["cell_ids"].attrs.update(attrs)
    return decoded


_RESAMPLERS = ("BilinearResampler", "CloughTocherResampler")


def _resampler(name):
    """``healpix_resample`` imports torch: load it when a resampler is first used.

    A name set on this module (a test double, say) takes precedence.
    """
    if name in globals():
        return globals()[name]
    import healpix_resample

    return getattr(healpix_resample, name)


def __getattr__(name):
    if name in _RESAMPLERS:
        return _resampler(name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# --- utilitaires ------------------------------------------------------------
def _np(x):
    # torch is imported only when something already holds a tensor
    torch = sys.modules.get("torch")
    if torch is not None and torch.is_tensor(x):
        return x.detach().cpu().numpy()
    return np.asarray(x)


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


def _leaves_to_grid(da, shape, coords):
    """DataArray (..., cells) on mixed-level leaves -> (..., latitude, longitude).

    Each grid point takes the value of the leaf that contains it
    (``healpix_analyse.leaves_containing``, on the ellipsoid recorded on ``zuniq``);
    a point in no leaf is NaN. Copying is right for a per-area field such as
    ``states_density``; it is wrong for the probability mass ``states``, whose
    value depends on the leaf size (see ``open_distributions``).
    """
    import healpix_analyse

    lat, lon = (np.asarray(coords[name]) for name in ("latitude", "longitude"))
    lon_2d, lat_2d = np.meshgrid(lon, lat)
    position = healpix_analyse.leaves_containing(
        lon_2d.ravel(),
        lat_2d.ravel(),
        zuniq=np.asarray(da["zuniq"].values, dtype="uint64"),
        ellipsoid=zuniq_ellipsoid(da),
    )
    inside = position >= 0
    da = da.transpose(..., "cells")
    batch_dims = [d for d in da.dims if d != "cells"]
    values = da.values.astype("float32")[..., np.where(inside, position, 0)]
    values = np.where(inside, values, np.nan)
    out = values.reshape(*(da.sizes[d] for d in batch_dims), *shape)
    return xr.DataArray(
        out,
        dims=batch_dims + ["latitude", "longitude"],
        coords={**{d: da[d] for d in batch_dims if d in da.coords}, **coords},
        name=da.name,
        attrs=da.attrs,
    )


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
    if "zuniq" in da.coords:
        return _leaves_to_grid(da, shape, coords)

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

    import torch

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
            path_to_html = Path(runstore.files_root(target_root)) / "tags.html"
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
    # North-West European Shelf reanalysis (7 km), daily mean 3D
    # (NWSHELF_MULTIYEAR_PHY_004_009; static ``bathy`` part: deptho, mask)
    "cmems_mod_nws_phy-t_my_7km-3D_P1D-m": (
        "cmems_mod_nws_phy-ssh_my_7km-2D_P1D-m",
        "cmems_mod_nws_phy_my_7km-3D_static",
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


VERTICAL_COORDINATES = ("geopotential", "zstar", "nws", "sigma")


def _vertical_coordinate(dataset_id: str) -> str:
    """Vertical coordinate of a Copernicus Marine physics product.

    - ``"zstar"``: IBI (reanalysis and analysis/forecast). The levels stretch
      with the sea surface (IBI QUIDs: z* levels; the IBI PUM says
      "geopotential levels"), so a level never lies above the surface.
    - ``"nws"``: North-West Shelf. The first level (``depth = 0``) is the
      model's surface layer; the deeper levels are interpolated to fixed
      depths below mean sea level (NWS analysis/forecast PUM 3.0 and
      reanalysis PUM 1.4, section II.4).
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
    surface level (``depth == 0``), which stays at 0. ``"sigma"`` uses
    ``-sigma * (H0 + XE)`` (see :func:`_set_sigma_dynamic_depth`).
    """
    if vertical_coordinate == "geopotential":
        return model
    if vertical_coordinate == "sigma":
        return _set_sigma_dynamic_depth(model)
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


_SIGMA_STANDARD_NAMES = ("ocean_sigma_coordinate", "ocean_s_coordinate")


def _parse_formula_terms(formula_terms: str) -> dict[str, str]:
    """Parse a CF ``formula_terms`` attribute (``"s: level eta: XE ..."``)."""
    return dict(re.findall(r"(\w+):\s*(\S+)", formula_terms or ""))


def _s_coordinate_function(s, a, b):
    """CF ``ocean_s_coordinate`` stretching function C(s)."""
    # Both terms have the limit s as the stretching parameter a tends to zero.
    a_nonzero = xr.where(a == 0, 1, a)
    stretched = (1 - b) * np.sinh(a_nonzero * s) / np.sinh(a_nonzero) + b * (
        np.tanh(a_nonzero * (s + 0.5)) / (2 * np.tanh(0.5 * a_nonzero)) - 0.5
    )
    return xr.where(a == 0, s, stretched)


def _find_stretching_function(model: xr.Dataset, terms: dict[str, str]):
    """The variable holding C(s) along ``depth``: the term ``C`` or a ``Cs*`` / ``C*`` variable."""
    name = terms.get("C")
    if name is not None:
        return name if name in model.variables else None
    for name, var in model.variables.items():
        if var.dims == ("depth",) and re.fullmatch(r"c(s\w*)?|c_\w+", name.lower()):
            return name
    return None


def _set_sigma_dynamic_depth(model: xr.Dataset) -> xr.Dataset:
    """Depth below the instantaneous surface of terrain-following levels.

    The dataset needs a coordinate ``sigma`` along ``depth`` (CF
    ``ocean_sigma_coordinate`` or ``ocean_s_coordinate``: values in [-1, 0], -1 at the
    seabed and 0 at the surface), ``XE`` (surface elevation ``eta``) and ``H0`` (depth
    of the seabed below the mean sea level, positive down).

    - ``ocean_sigma_coordinate`` (and a coordinate without ``standard_name``): CF
      ``z = eta + s * (depth + eta)``.
    - ``ocean_s_coordinate`` with ``formula_terms`` (``a``, ``b`` and ``depth_c``, and
      ``C`` when the file has the function): CF ``z = eta * (1 + s) + depth_c * s +
      (depth - depth_c) * C(s)``, with ``C`` read from its variable or computed from
      ``a`` and ``b``. The names of the terms come from ``formula_terms``; ``eta`` and
      ``depth`` are ``XE`` and ``H0``. If a term is missing from the dataset, the sigma
      rule is used, with a warning.

    ``dynamic_depth = eta - z``: 0 at the surface, ``H0 + eta`` at the seabed. A
    water column with ``H0 + eta <= 0`` (dry) has all its levels at the surface;
    land (``H0`` NaN) is NaN.
    """
    if "sigma" not in model.coords:
        raise ValueError(
            'The "sigma" vertical coordinate needs a ``sigma`` coordinate along '
            "``depth`` (CF ``ocean_sigma_coordinate`` or ``ocean_s_coordinate``)."
        )
    sigma = model["sigma"]
    if sigma.ndim == 1 and not bool(((sigma <= 1e-6) & (sigma >= -1 - 1e-6)).all()):
        raise ValueError(
            "The sigma values must be in [-1, 0] (-1 at the seabed, 0 at the "
            f"surface), found [{float(sigma.min())}, {float(sigma.max())}]."
        )
    eta, h0 = model["XE"], model["H0"]
    column = h0 + eta
    s = sigma.clip(min=-1, max=0)
    dynamic = None
    if sigma.attrs.get("standard_name") == "ocean_s_coordinate":
        terms = _parse_formula_terms(sigma.attrs.get("formula_terms", ""))
        stretch = _find_stretching_function(model, terms)
        needed = ["depth_c"] + ([] if stretch else ["a", "b"])
        missing = [
            f"{role} ({terms.get(role, 'not in formula_terms')})"
            for role in needed
            if terms.get(role) not in model.variables
        ]
        if missing:
            warnings.warn(
                "ocean_s_coordinate: the terms of the CF formula are missing from "
                f"the dataset: {', '.join(missing)}. The depth of the levels uses the "
                "plain sigma rule -sigma * (H0 + XE) instead.",
                UserWarning,
                stacklevel=2,
            )
        else:
            depth_c = model[terms["depth_c"]]
            if stretch:
                c = model[stretch]
            else:
                c = _s_coordinate_function(s, model[terms["a"]], model[terms["b"]])
            z = eta * (1 + s) + depth_c * s + (h0 - depth_c) * c
            dynamic = (eta - z).where(column > 0, 0).where(column.notnull())
    if dynamic is None:
        dynamic = (-s) * column.clip(min=0)
    dims = model["dynamic_depth"].dims
    attrs = model["dynamic_depth"].attrs | {"vertical_coordinate": "sigma"}
    return model.assign(
        dynamic_depth=dynamic.transpose(*dims).assign_attrs(attrs)
    ).assign_attrs(vertical_coordinate="sigma")


_NON_VERTICAL_DIMS = {
    "time",
    "lat",
    "lon",
    "latitude",
    "longitude",
    "x",
    "y",
    "xi",
    "yi",
    "ni",
    "nj",
}


def _find_sigma_coordinate(ds: xr.Dataset, temperature: str, explicit: bool):
    """Name of the sigma coordinate (CF ``ocean_sigma_coordinate`` or ``ocean_s_coordinate``) of ``ds``.

    The CF attribute ``standard_name`` identifies it on a vertical dimension of
    ``temperature``. A per-column field on the temperature grid takes precedence
    over a nominal 1-D coordinate. If ``explicit`` (the caller asked for ``"sigma"``) and no
    such variable has the attribute, the coordinate along the vertical dimension
    is used when all its values are in [-1, 0]. Returns ``None`` if not found.
    """
    dimensions = ds[temperature].dims
    vertical = [dim for dim in dimensions if dim not in _NON_VERTICAL_DIMS]
    one_dimensional = None
    for name, var in ds.variables.items():
        if not var.dims or var.dims[0] not in vertical:
            continue
        if var.attrs.get("standard_name") not in _SIGMA_STANDARD_NAMES:
            continue
        if (
            var.ndim == 3
            and set(var.dims[1:]) == {"lat", "lon"}
            and set(var.dims).issubset(dimensions)
        ):
            return name
        if var.ndim == 1 and one_dimensional is None:
            one_dimensional = name
    if one_dimensional is not None:
        return one_dimensional
    if not explicit:
        return None
    if len(vertical) != 1 or vertical[0] not in ds.variables:
        return None
    values = ds[vertical[0]]
    if bool(((values <= 1e-6) & (values >= -1 - 1e-6)).all()):
        return vertical[0]
    return None


def _centred_stride(size: int, target: int) -> np.ndarray:
    """About ``target`` indices spread over ``range(size)``, centred (all if small)."""
    stride = max(1, (size + target - 1) // target)
    return np.arange(stride // 2, size, stride)


def _sample_per_column_sigma(sigma: xr.DataArray) -> np.ndarray:
    """Increase sampling density when the sparse sample misses complete columns."""
    for target in (50, 250, 1250):
        sampled = sigma.isel(
            lat=_centred_stride(sigma.sizes["lat"], target),
            lon=_centred_stride(sigma.sizes["lon"], target),
        )
        values = sampled.to_numpy().reshape(sampled.sizes[sigma.dims[0]], -1)
        if np.isfinite(values).all(axis=0).any():
            break
        if (
            sampled.sizes["lat"] == sigma.sizes["lat"]
            and sampled.sizes["lon"] == sigma.sizes["lon"]
        ):
            break
    return values


def _longitude_window(lon_min, lon_max):
    """Longitude window ``[lo, hi]`` of a bbox, with ``lo`` in ``[-180, 180)``.

    A bbox given with ``lon_min > lon_max`` crosses the antimeridian (``170`` to
    ``-170`` is 20 degrees wide, like in ``copernicusmarine``). Whole turns are
    added to both ends until ``lo`` is in ``[-180, 180)``: ``(355, 365)`` is
    ``(-5, 5)``. A bbox of 360 degrees or more is the whole circle,
    ``hi - lo == 360``. A bbox that is already inside ``[-180, 180]`` is
    returned unchanged.
    """
    shift = -360.0 * np.floor((lon_min + 180.0) / 360.0)
    lo = lon_min + shift
    hi = lon_max + shift
    if hi < lo:  # crosses the antimeridian or the seam of a 0-360 store
        hi += 360.0 * np.ceil((lo - hi) / 360.0)
    return float(lo), float(min(hi, lo + 360.0))


def _select_area(ds: xr.Dataset, area: dict[str, slice]) -> xr.Dataset:
    """Select the ``{"lat": slice, "lon": slice}`` area of a model, whatever the
    longitude convention and the order of the axes.

    Same as ``ds.sel(area)``, except that the 1-D ``lat`` and ``lon``
    coordinates are handled by value:

    - the longitudes of the store, in ``0..360`` or ``-180..180``, are moved by
      whole turns into the window of the bbox (see :func:`_longitude_window`),
      so that a bbox over the Greenwich meridian (``-5, 5``) or the antimeridian
      (``170, -170``) is one continuous block of increasing longitudes, in the
      convention of the bbox (``-180..180`` unless it crosses the antimeridian,
      then up to ``lo + 360``). A seam stored twice (``0`` and ``360``) is kept
      once;
    - ``lat`` and ``lon`` are returned increasing, whether the store has them
      increasing or decreasing;
    - the data is not read: only the 1-D coordinates are, the variables are
      indexed lazily;
    - a ``ValueError`` names the range of the store if nothing is selected.

    A bbox inside an increasing axis gives the same dataset as ``ds.sel(area)``.
    Other keys of ``area``, and ``lat`` / ``lon`` that are not 1-D dimension
    coordinates (curvilinear 2-D grids are not wrapped), are passed to
    ``Dataset.sel`` unchanged.
    """

    def is_axis(name):
        return name in area and name in ds.dims and ds[name].ndim == 1

    def pick(name, values, keep, window):
        index = np.flatnonzero(keep)
        if not index.size:
            raise ValueError(
                f"The model has no {name} in {window}: the store has {name} from "
                f"{np.nanmin(values):g} to {np.nanmax(values):g} "
                f"({values.size} values)."
            )
        return index

    rest = {k: v for k, v in area.items() if not (k in ("lat", "lon") and is_axis(k))}
    if is_axis("lat"):
        lat = ds["lat"].values
        start, stop = area["lat"].start, area["lat"].stop
        if start is None or stop is None:
            ds = ds.sel(lat=area["lat"])
        else:
            lo, hi = min(start, stop), max(start, stop)
            index = pick(
                "lat", lat, (lat >= lo) & (lat <= hi), f"[{lo:g}, {hi:g}] degrees"
            )
            index = index[np.argsort(lat[index], kind="stable")]
            ds = ds.isel(lat=_as_slice(index))
    if is_axis("lon"):
        lon = ds["lon"].values
        start, stop = area["lon"].start, area["lon"].stop
        if start is None or stop is None:
            ds = ds.sel(lon=area["lon"])
        else:
            lo, hi = _longitude_window(start, stop)
            turns = np.floor((lon - lo) / 360.0)
            moved = np.where(turns == 0, lon, lon - 360.0 * turns)
            index = pick(
                "lon",
                lon,
                (moved >= lo) & (moved <= hi),
                f"[{lo:g}, {hi:g}] degrees (the bbox {start:g} to {stop:g})",
            )
            index = index[np.argsort(moved[index], kind="stable")]
            kept = moved[index]
            if kept.size > 1:  # the same meridian stored twice (0 and 360)
                index = index[np.r_[True, np.diff(kept) > 1e-6]]
            ds = ds.isel(lon=_as_slice(index))
            if (moved[index] != lon[index]).any():
                ds = _shift_longitudes(ds, moved[index] - lon[index])
    return ds.sel(rest) if rest else ds


def _shift_longitudes(ds: xr.Dataset, shift) -> xr.Dataset:
    """Add ``shift`` (whole turns, one value per ``lon``) to ``lon`` and its bounds.

    The attributes and the encoding of the coordinate are kept. The CF bounds
    variable named by ``lon.attrs["bounds"]`` is shifted by the same turns, lazily;
    if it cannot be (no ``lon`` dimension), it is dropped with the attribute.
    """
    old = ds["lon"]
    values = old.values + shift
    coord = xr.Variable(("lon",), values, old.attrs, old.encoding)
    ds = ds.assign_coords(lon=coord)
    name = old.attrs.get("bounds")
    if name is None or name not in ds.variables:
        return ds
    bounds = ds[name]
    if "lon" not in bounds.dims:
        ds = ds.drop_vars(name)
        ds["lon"].attrs.pop("bounds", None)
        return ds
    moved = bounds + xr.DataArray(shift, dims="lon")
    moved = moved.assign_attrs(bounds.attrs)
    moved.encoding = dict(bounds.encoding)
    return (
        ds.assign_coords({name: moved})
        if name in ds.coords
        else ds.assign({name: moved})
    )


def _as_slice(index):
    """A slice for consecutive increasing positions (a view), else the positions."""
    if index.size and (np.diff(index) == 1).all():
        return slice(int(index[0]), int(index[-1]) + 1)
    return index


def _with_per_column_sigma(
    ds: xr.Dataset, sigma: str, area: dict[str, slice] | None = None
) -> xr.Dataset:
    """Store per-column sigma and place the shallowest level first."""
    if ds[sigma].attrs.get("standard_name") == "ocean_s_coordinate":
        raise NotImplementedError(
            "ocean_s_coordinate with a per-column s is not supported."
        )
    if area is not None:
        ds = _select_area(ds, area)
    vertical_dim = ds[sigma].dims[0]
    sigma_da = ds[sigma].transpose(vertical_dim, "lat", "lon")
    values = _sample_per_column_sigma(sigma_da)
    out_of_range = (values < -1 - 1e-6) | (values > 1e-6)
    if out_of_range.any():
        warnings.warn(
            f"The sigma values of {sigma!r} should be in [-1, 0] (-1 at the seabed, "
            "0 at the surface). Out-of-range values in the sample are clipped for "
            "the depth calculation.",
            UserWarning,
            stacklevel=2,
        )

    fractions = -values.clip(-1, 0)
    # Check columns individually. Comparing only the mean can hide layer crossings.
    # The cumulative min/max carries finite values across missing levels.
    increasing = (fractions[1:] > np.fmin.accumulate(fractions, axis=0)[:-1]).any()
    decreasing = (fractions[1:] < np.fmax.accumulate(fractions, axis=0)[:-1]).any()
    if increasing and decreasing:
        raise ValueError(
            f"Sampled columns of {sigma!r} do not have a common surface-to-seabed level order."
        )
    if decreasing:
        sigma_da = sigma_da.isel({vertical_dim: slice(None, None, -1)})
        ds = ds.isel({vertical_dim: slice(None, None, -1)})
        fractions = fractions[::-1]

    complete = np.isfinite(values).all(axis=0)
    n_level = sigma_da.sizes[vertical_dim]
    depth = fractions[:, complete].mean(axis=1) if complete.any() else None
    depth_name = "fraction of the water column below the surface"
    if depth is None or (np.diff(depth) <= 0).any():
        if not (increasing or decreasing) and n_level > 1:
            warnings.warn(
                f"The order of the levels of {sigma!r} could not be established "
                "from the sampled columns. The stored order is kept and must "
                "run from the surface to the seabed.",
                UserWarning,
                stacklevel=2,
            )
        depth = np.linspace(0.0, 1.0, n_level)
        depth_name = "normalized model level index"
    lazy = sigma_da.chunk({}).variable
    ds = ds.drop_vars([v for v in {sigma, vertical_dim, "depth"} if v in ds.variables])
    if vertical_dim != "depth":
        ds = ds.rename({vertical_dim: "depth"})
    return ds.assign_coords(
        depth=(
            "depth",
            depth,
            {"long_name": depth_name, "units": "1"},
        ),
        sigma=xr.Variable(("depth", "lat", "lon"), lazy.data, sigma_da.attrs),
    )


def regular_grid_from_2d_lat_lon(
    ds: xr.Dataset,
    latitude: str = "latitude",
    longitude: str = "longitude",
    tolerance: float = 1e-6,
) -> xr.Dataset:
    """Turn a regular grid stored with 2-D ``latitude`` / ``longitude`` into 1-D ``lat`` / ``lon``.

    Some models (MARS3D: dimensions ``nj`` and ``ni``) store a regular lat/lon grid
    with 2-D coordinate variables ``latitude(nj, ni)`` and ``longitude(nj, ni)``. If
    the latitude is constant along the second dimension and the longitude along the
    first (the grid is *separable*), the dimensions become ``lat`` and ``lon`` with 1-D
    coordinates, sorted increasingly, and the 2-D variables are dropped. Fill values
    (NaN once decoded) are ignored.

    Parameters
    ----------
    ds : xarray.Dataset
        The dataset. Returned unchanged if ``latitude`` is not 2-D.
    latitude, longitude : str
        Names of the 2-D coordinate variables.
    tolerance : float, default: 1e-6
        Largest tolerated variation, in degrees, of the latitude along the second
        dimension (longitude along the first).

    Raises
    ------
    ValueError
        If the grid is not separable (rotated or curvilinear), or if a row or a column
        has no valid coordinate.
    """
    if latitude not in ds.variables or ds[latitude].ndim != 2:
        return ds
    if longitude not in ds.variables or ds[longitude].dims != ds[latitude].dims:
        raise ValueError(
            f"{latitude!r} and {longitude!r} must have the same two dimensions."
        )
    dim_lat, dim_lon = ds[latitude].dims
    lat2d = ds[latitude].astype("float64")
    lon2d = ds[longitude].astype("float64")
    # a fill value that was not decoded (1e38 in MARS3D) is not a coordinate
    lat2d = lat2d.where(abs(lat2d) <= 90)
    lon2d = lon2d.where(abs(lon2d) <= 360)
    lat1d = lat2d.median(dim_lon, skipna=True)
    lon1d = lon2d.median(dim_lat, skipna=True)
    if bool(lat1d.isnull().any()) or bool(lon1d.isnull().any()):
        raise ValueError(
            f"{latitude!r} / {longitude!r} have a row or a column without valid values."
        )
    dev_lat = float(abs(lat2d - lat1d).max())
    dev_lon = float(abs(lon2d - lon1d).max())
    if dev_lat > tolerance or dev_lon > tolerance:
        raise ValueError(
            "The grid is not separable: the 2-D latitude / longitude vary along the "
            f"other dimension by up to {max(dev_lat, dev_lon):.3g} degrees (rotated or "
            "curvilinear grid). Only regular lat/lon grids are supported; regrid the "
            "model first."
        )
    ds = ds.drop_vars([latitude, longitude])
    ds = ds.rename({dim_lat: "lat", dim_lon: "lon"}).assign_coords(
        lat=(
            "lat",
            lat1d.values,
            {"standard_name": "latitude", "units": "degrees_north"},
        ),
        lon=(
            "lon",
            lon1d.values,
            {"standard_name": "longitude", "units": "degrees_east"},
        ),
    )
    return ds.sortby(["lat", "lon"])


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


_RESERVED_MODEL_NAMES = frozenset(
    {
        "thetao",
        "zos",
        "deptho",
        "mask",
        "TEMP",
        "XE",
        "H0",
        "dynamic_depth",
        "dynamic_bathymetry",
    }
)


def _check_extra_variables(variables, dropped=()) -> list[str]:
    """Validate the ``variables`` argument of :func:`load_model`.

    Returns the list of the additional variable names (without duplicates, in
    the order given); ``None`` gives an empty list. ``dropped`` are further names
    that the loader renames or drops (``land``, the keys of ``variable_names``).
    """
    if variables is None:
        return []
    if isinstance(variables, str):
        variables = [variables]
    try:
        variables = list(variables)
    except TypeError:
        raise TypeError(
            f"``variables`` must be a sequence of variable names, got {variables!r}."
        ) from None
    if not all(isinstance(v, str) and v for v in variables):
        raise TypeError(
            f"``variables`` must contain only (non-empty) strings, got {variables!r}."
        )
    reserved = sorted(set(variables) & (_RESERVED_MODEL_NAMES | set(dropped)))
    if reserved:
        raise ValueError(
            f"The variables {reserved} are always loaded or computed by "
            "``load_model``: ``variables`` only lists the additional ones "
            "(e.g. ``['uo', 'vo']``)."
        )
    return list(dict.fromkeys(variables))


def _require_variables(ds, variables, source) -> None:
    missing = [v for v in variables if v not in ds.data_vars]
    if missing:
        raise ValueError(
            f"{source} does not have the requested variables {missing}; "
            f"available variables: {sorted(map(str, ds.data_vars))}."
        )


def _open_copernicus_model(
    copernicus_model_name: str,
    bbox: dict[str, tuple[float, float]],
    time_slice: slice,
    tag_log: xr.Dataset = None,
    Username=None,
    Password=None,
    variables: list[str] | None = None,
):
    """Open a Copernicus Marine dataset and merge it with its static fields.

    Parameters
    ----------
    copernicus_model_name : str
        Copernicus Marine ``dataset_id`` for the physics product (e.g.
        ``"cmems_mod_glo_phy_my_0.083deg_P1D-m"``). The matching static
        product is opened to retrieve ``deptho`` and ``mask``. The IBI and
        North-West European Shelf daily reanalysis and hourly (``PT1H``) 3D
        analysis/forecast products, and the global analysis/forecast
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
    variables : list of str, optional
        Additional variables (e.g. ``["uo", "vo"]``) requested, with the temperature,
        from the temperature ``dataset_id`` (the one given in ``copernicus_model_name``),
        so the product must hold them: the IBI analysis/forecast hourly 3D
        product does. Products whose currents are in a separate dataset
        (e.g. North-West Shelf, IBI reanalysis) raise a ``ValueError``.
        They keep their names and are selected with the others.

    Returns
    -------
    model : xarray.Dataset
        Dataset with ``TEMP``, ``XE`` and ``H0`` (via :func:`prepare_dataset`),
        and the additional ``variables``.
    """
    extra = _check_extra_variables(variables)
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
        try:
            ds = copernicusmarine.open_dataset(
                dataset_id=dataset_id, variables=variables, **spatial, **options
            )
        except copernicusmarine.VariableDoesNotExistInTheDataset as e:
            if extra and set(extra) & set(variables):
                raise ValueError(
                    f"Copernicus dataset {dataset_id!r} does not have the "
                    f"requested variables {extra}: {e} Products whose currents are "
                    "in a separate dataset must be opened with "
                    "``copernicusmarine.open_dataset`` on that dataset."
                ) from e
            raise
        missing = set(variables) - set(ds.data_vars)
        if missing:
            raise ValueError(
                f"Copernicus dataset {dataset_id!r} is missing required variables "
                f"{sorted(missing)}; available variables: {list(ds.data_vars)}."
            )
        return ds[variables]

    split = temperature_id != ssh_id
    temperature = open_fields(
        temperature_id,
        (["thetao"] if split else ["thetao", "zos"]) + extra,
        **temporal,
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


def _open_zarr_model(
    zarr_url: str,
    remote_options=None,
    variable_names=None,
    variables=None,
    vertical_coordinate=None,
    area: dict[str, slice] | None = None,
):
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
    variables : list of str, optional
        Additional variables (e.g. ``["uo", "vo"]``) that must be in the store;
        a ``ValueError`` lists the available ones otherwise.

    Returns
    -------
    model : xarray.Dataset
        The dataset, with the variables ``TEMP``, ``XE`` and ``H0``. The other
        variables of the store (including the requested ones) are kept as they are.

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
    extra = _check_extra_variables(variables, dropped=["land", *(variable_names or {})])
    ds = xr.open_zarr(zarr_url, storage_options=remote_options or None)
    _require_variables(ds, extra, f"The zarr store {zarr_url!r}")
    return _prepare_store_model(
        ds,
        f"The zarr store {zarr_url!r}",
        variable_names=variable_names,
        vertical_coordinate=vertical_coordinate,
        area=area,
    )


def _prepare_store_model(
    ds: xr.Dataset,
    source: str,
    *,
    variable_names=None,
    vertical_coordinate: str | None = None,
    area: dict[str, slice] | None = None,
):
    """Shared preparation of a model opened from a zarr store or an Icechunk repository.

    ``vertical_coordinate`` is ``None`` (the vertical coordinate is sigma only if
    the CF attribute ``standard_name = "ocean_sigma_coordinate"`` says so,
    otherwise ``depth + XE`` as before), or one of ``"geopotential"``, ``"zstar"``,
    ``"nws"`` and ``"sigma"``.
    """
    if vertical_coordinate not in (None, *VERTICAL_COORDINATES):
        raise ValueError(
            f"vertical_coordinate must be one of {VERTICAL_COORDINATES} or None, "
            f"got {vertical_coordinate!r}."
        )
    # the encoding of a zarr v3 store (serializer, ...) can make a later
    # ``to_zarr`` with another ``zarr_format`` fail
    ds = ds.drop_encoding()

    if variable_names is None:
        if all(name in ds.variables for name in ("TEMP", "XE", "H0")):
            variable_names = {"TEMP": "TEMP", "XE": "XE", "H0": "H0"}
        else:
            variable_names = {"thetao": "TEMP", "zos": "XE", "deptho": "H0"}
    temperature = next((k for k, v in variable_names.items() if v == "TEMP"), None)
    h0 = next((k for k, v in variable_names.items() if v == "H0"), None)
    if "land" in ds.variables and h0 in ds.variables:
        # ``~`` on an integer 0/1 mask would give -1/-2 (all true): make it boolean
        land = ds["land"].fillna(0).astype(bool)
        ds[h0] = ds[h0].where(~land)
        ds = ds.drop_vars("land")

    if "time" not in ds.variables:
        raise ValueError(
            f"{source} has no ``time`` coordinate, found: {list(ds.coords)}."
        )
    # depending on the zarr version, the time may be opened as ``datetime64[us]``
    ds = ds.assign_coords(time=ds["time"].astype("datetime64[ns]"))

    # regular grid stored with 2-D separable latitude / longitude (MARS3D: nj, ni)
    ds = regular_grid_from_2d_lat_lon(ds)

    # dimension names used by the rest of the pipeline
    aliases = {}
    for wanted, other in (("lat", "latitude"), ("lon", "longitude")):
        if wanted not in ds.dims and other in ds.dims:
            aliases[other] = wanted
    if aliases:
        ds = ds.rename(aliases)

    sigma = None
    if temperature in ds.variables:
        sigma = _find_sigma_coordinate(
            ds, temperature, explicit=vertical_coordinate == "sigma"
        )
    if sigma is not None:
        if vertical_coordinate not in (None, "sigma"):
            raise ValueError(
                f"{source}: the terrain-following coordinate {sigma!r} requires "
                f'vertical_coordinate="sigma", got {vertical_coordinate!r}.'
            )
        vertical_coordinate = "sigma"
    if vertical_coordinate == "sigma" and sigma is None:
        raise ValueError(
            f'{source}: vertical_coordinate="sigma" needs a sigma coordinate '
            "(``standard_name`` ``ocean_sigma_coordinate`` or ``ocean_s_coordinate``, or "
            "values in [-1, 0] along the vertical dimension of the temperature), "
            "none was found."
        )

    if (
        sigma is None
        and temperature in ds.variables
        and "depth" not in ds[temperature].dims
    ):
        raise ValueError(
            f"{source}: the temperature {temperature!r} has dimensions "
            f"{ds[temperature].dims} and no ``depth`` dimension, and no sigma "
            "(``standard_name`` ``ocean_sigma_coordinate`` or ``ocean_s_coordinate``) "
            "coordinate was found. Rename the vertical dimension to ``depth`` or give "
            "it the CF ``standard_name`` of a sigma coordinate."
        )

    if sigma is not None and ds[sigma].ndim == 3:
        ds = _with_per_column_sigma(ds, sigma, area)
    elif sigma is not None:
        vertical_dim = ds[sigma].dims[0]
        sigma_values = ds[sigma].values
        sigma_attrs = ds[sigma].attrs
        # ``depth`` holds the fraction of the water column below the surface
        # (0 at the surface, 1 at the seabed), surface first; the sigma values
        # stay in the coordinate ``sigma`` along ``depth``
        ds = ds.drop_vars(
            [v for v in {sigma, vertical_dim, "depth"} if v in ds.variables]
        )
        if vertical_dim != "depth":
            ds = ds.rename({vertical_dim: "depth"})
        ds = ds.assign_coords(
            depth=(
                "depth",
                -sigma_values,
                {
                    "long_name": "fraction of the water column below the surface",
                    "units": "1",
                },
            ),
            sigma=("depth", sigma_values, sigma_attrs),
        ).sortby("depth")
    # Preserve the store chunks so spatial and temporal slicing can happen
    # before the lazy wet/dry reduction and the final output rechunking.
    model = prepare_dataset(
        ds, chunks={} if vertical_coordinate == "sigma" else None, names=variable_names
    )
    if vertical_coordinate not in (None, "geopotential"):
        model = _set_dynamic_depth(model, vertical_coordinate)
    return model


def _add_mask_from_temperature(model: xr.Dataset) -> xr.Dataset:
    """Keep cells with valid bathymetry and temperature during the selected period."""
    valid = model["TEMP"].notnull()
    if model["sigma"].ndim == 3:
        valid = valid & model["sigma"].notnull()
    sea = model["H0"].notnull() & valid.any(("time", "depth"))
    return model.assign(
        mask=sea.astype("int8").transpose("lat", "lon"),
        H0=model["H0"].where(sea),
        dynamic_depth=model["dynamic_depth"].where(sea),
        dynamic_bathymetry=model["dynamic_bathymetry"].where(sea),
    )


def _is_icechunk_repository(uri: str) -> bool:
    """True for a local directory with the layout of an Icechunk repository."""
    path = uri[len("file://") :] if uri.startswith("file://") else uri
    # icechunk 2: ``repo`` file; icechunk 1: ``refs`` folder; both have ``snapshots``
    return os.path.isdir(os.path.join(path, "snapshots")) and (
        os.path.isfile(os.path.join(path, "repo"))
        or os.path.isdir(os.path.join(path, "refs"))
    )


def _icechunk_storage(uri: str, storage_options=None):
    """Icechunk storage for a local path, an ``s3://bucket/prefix`` URL or an
    ``http(s)://`` URL (read-only).

    ``storage_options`` follows the other readers (s3fs names): ``anon``, ``key``,
    ``secret``, ``token``, ``endpoint_url`` and ``region_name`` (also inside
    ``client_kwargs``). Without credentials, they come from the environment. For an
    ``http(s)://`` URL, ``headers`` (a mapping) is sent with every request for the
    repository (not for its virtual chunks).
    """
    import icechunk

    options = dict(storage_options or {})
    client_kwargs = options.pop("client_kwargs", None) or {}
    if "://" not in uri or uri.startswith("file://"):
        path = uri[len("file://") :] if uri.startswith("file://") else uri
        return icechunk.local_filesystem_storage(path)
    scheme, _, rest = uri.partition("://")
    if scheme in ("http", "https"):
        if not hasattr(icechunk, "http_storage"):
            raise ImportError(
                "Opening an Icechunk repository over HTTP(S) needs a newer "
                "``icechunk`` (with ``icechunk.http_storage``)."
            )
        unknown = set(options) - {"headers"}
        if unknown or client_kwargs:
            raise ValueError(
                "Only ``headers`` can be given for an Icechunk repository opened "
                f"over HTTP(S), got {sorted(unknown | set(client_kwargs))}."
            )
        return icechunk.http_storage(uri.rstrip("/"), headers=options.get("headers"))
    if scheme not in ("s3", "s3a"):
        raise ValueError(
            "Icechunk repositories can be opened from a local path, an s3:// URL "
            f"or an http(s):// URL, got {uri!r}."
        )
    bucket, _, prefix = rest.partition("/")
    endpoint = options.get("endpoint_url") or client_kwargs.get("endpoint_url")
    region = options.get("region_name") or client_kwargs.get("region_name")
    key, secret = options.get("key"), options.get("secret")
    anonymous = bool(options.get("anon", False))
    return icechunk.s3_storage(
        bucket=bucket,
        prefix=prefix.strip("/"),
        region=region,
        endpoint_url=endpoint,
        allow_http=bool(endpoint and endpoint.startswith("http://")),
        force_path_style=endpoint is not None,
        access_key_id=key,
        secret_access_key=secret,
        session_token=options.get("token"),
        anonymous=True if anonymous else None,
        from_env=True if not anonymous and key is None else None,
    )


def _virtual_chunk_access(icechunk, storage, virtual_chunks=None):
    """Config and authorizations to read the virtual chunks of a repository.

    Nothing is authorized unless the caller names it: ``virtual_chunks`` maps the
    name of a virtual chunk container recorded in the repository (Icechunk >= 2.4)
    to

    - ``None``: read it at its recorded prefix, which must be an ``http(s)://`` URL
      (anonymous reads);
    - a local directory or an ``http(s)://`` URL: read it there instead, for this
      reading only (nothing is saved), e.g. from disk on the machine that holds the
      files and over HTTPS elsewhere.

    Containers that are not named stay unauthorized: reading their chunks fails
    with the error of Icechunk.

    Returns ``(config, authorizations)`` for :meth:`icechunk.Repository.open`;
    ``config`` is ``None`` when no prefix is replaced.
    """

    def access(cls):
        return cls() if isinstance(cls, type) else cls

    virtual_chunks = dict(virtual_chunks or {})
    if not virtual_chunks:
        return None, {}
    installed = getattr(icechunk, "__version__", None) or version("icechunk")
    if tuple(int(part) for part in re.findall(r"\d+", installed)[:2]) < (2, 4):
        raise ImportError(
            "``virtual_chunks`` needs icechunk >= 2.4 (named virtual chunk "
            f"containers); icechunk {installed} is installed."
        )
    stored = icechunk.Repository.fetch_config(storage)
    containers = (
        list((stored.virtual_chunk_containers or {}).values()) if stored else []
    )
    by_name = {getattr(c, "name", None): c for c in containers}
    by_name.pop(None, None)
    unknown = set(virtual_chunks) - set(by_name)
    if unknown:
        raise ValueError(
            f"No virtual chunk container named {sorted(unknown)} in the repository; "
            f"its named containers are {sorted(by_name)} (named containers need "
            "icechunk >= 2.4)."
        )

    auth = {}
    config = None
    for name, location in virtual_chunks.items():
        if location is None:
            prefix = by_name[name].url_prefix
            if not prefix.startswith(("http://", "https://")):
                raise ValueError(
                    f"The container {name!r} is recorded with the prefix {prefix!r}; "
                    "only http(s):// prefixes can be read as recorded. Give a local "
                    "directory or an http(s):// URL for it instead."
                )
            auth[prefix] = access(icechunk.credentials.HttpAccess)
            continue
        location = os.fspath(location)
        if location.startswith(("http://", "https://")):
            prefix = location.rstrip("/") + "/"
            store = icechunk.http_store()
            auth[prefix] = access(icechunk.credentials.HttpAccess)
        elif "://" not in location or location.startswith("file://"):
            path = (
                location[len("file://") :]
                if location.startswith("file://")
                else location
            )
            path = os.path.abspath(os.path.expanduser(path))
            prefix = "file://" + path.rstrip("/") + "/"
            store = icechunk.local_filesystem_store(path)
            auth[prefix] = access(icechunk.credentials.LocalFileSystemAccess)
        else:
            raise ValueError(
                "virtual_chunks values must be None, a local directory or an "
                f"http(s):// URL, got {location!r} for {name!r}."
            )
        if config is None:
            config = icechunk.RepositoryConfig.default()
        config.set_virtual_chunk_container(
            icechunk.VirtualChunkContainer(prefix, store, name=name)
        )
    return config, auth


def _open_icechunk_model(
    uri: str,
    remote_options=None,
    *,
    virtual_chunks=None,
    branch: str | None = None,
    tag: str | None = None,
    snapshot_id: str | None = None,
    variable_names=None,
    variables=None,
    vertical_coordinate: str | None = None,
    area: dict[str, slice] | None = None,
):
    """Open a model stored in an Icechunk repository (read-only).

    Parameters
    ----------
    uri : str
        Local path, ``s3://bucket/prefix`` URL or ``http(s)://`` URL of the
        repository.
    remote_options : dict, optional
        Storage options for an object store (see :func:`_icechunk_storage`).
    virtual_chunks : mapping of str to str or None, optional
        See :func:`_virtual_chunk_access` and :func:`load_model`.
    branch, tag, snapshot_id : str, optional
        The version to read; at most one. Default: the branch ``"main"``.
    variable_names, variables
        As for ``.zarr`` stores (:func:`_open_zarr_model`). By default the
        variables must be named ``TEMP``, ``XE`` and ``H0``, or ``thetao``, ``zos``
        and ``deptho``.
    vertical_coordinate : str, optional
        See :func:`load_model`.
    """
    if sum(x is not None for x in (branch, tag, snapshot_id)) > 1:
        raise ValueError("Give at most one of ``branch``, ``tag`` and ``snapshot_id``.")
    try:
        import icechunk
    except ImportError as error:
        raise ImportError(
            "Reading an Icechunk repository needs the optional dependency "
            '``icechunk``: install it with ``pip install "pangeo-fish[icechunk]"`` '
            "or ``conda install -c conda-forge icechunk``."
        ) from error
    extra = _check_extra_variables(variables, dropped=["land", *(variable_names or {})])
    storage = _icechunk_storage(uri, remote_options)
    config, auth = _virtual_chunk_access(icechunk, storage, virtual_chunks)
    repo = icechunk.Repository.open(
        storage, config=config, authorize_virtual_chunk_access=auth or None
    )
    if tag is not None:
        session = repo.readonly_session(tag=tag)
    elif snapshot_id is not None:
        session = repo.readonly_session(snapshot_id=snapshot_id)
    else:
        session = repo.readonly_session(branch=branch or "main")
    ds = xr.open_zarr(session.store, consolidated=False)
    source = f"The Icechunk repository {uri!r}"
    _require_variables(ds, extra, source)
    return _prepare_store_model(
        ds,
        source,
        variable_names=variable_names,
        vertical_coordinate=vertical_coordinate,
        area=area,
    )


def load_model(
    *,
    uri: str | os.PathLike[str] | None = None,
    tag_log: xr.Dataset,
    time_slice: slice,
    bbox: dict[str, tuple[float, float]],
    chunk_time=24,
    remote_options=None,
    copernicus_model_name: str = "cmems_mod_glo_phy_my_0.083deg_P1D-m",
    Username=None,
    Password=None,
    variable_names: dict[str, str] | None = None,
    variables: list[str] | None = None,
    time_label: str = "auto",
    uri_format: str | None = None,
    branch: str | None = None,
    tag: str | None = None,
    snapshot_id: str | None = None,
    vertical_coordinate: str | None = None,
    virtual_chunks: dict[str, str] | None = None,
) -> xr.Dataset:
    """Load and prepare a reference model.

    Parameters
    ----------
    uri : str or os.PathLike, optional
        Path or URL to the data — an intake catalog (ending with ``.yaml``), a
        parquet array (ending with ``.parq``), a ``.zarr`` store or an Icechunk
        repository (local path, ``s3://bucket/prefix`` with ``remote_options`` for
        the endpoint and credentials, or ``http(s)://`` URL, read-only). If ``None``, the model is fetched directly from
        the Copernicus Marine Service using ``copernicus_model_name``.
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
    variables : list of str, optional
        Additional variables to load next to ``TEMP``, ``XE`` and ``H0``, by their
        name in the source, e.g. ``["uo", "vo"]`` (ocean currents, in m/s) to feed
        :func:`pangeo_fish.currents.max_current_speed`. They keep their names, are
        lazy, and get the same time, space and depth selection as the other
        variables. By default (``None``) nothing is added and the output is unchanged.
        Supported for Copernicus Marine (``uri=None``; the variables must be in the
        temperature dataset of the product, e.g. the IBI hourly 3D analysis/forecast
        ``cmems_mod_ibi_phy_anfc_0.027deg-3D_PT1H-m``), ``.zarr`` stores and
        ``.parq`` references (the variable must be in the store or reference; these
        already keep every variable of the store, so ``variables`` only validates).
        Intake catalogs only have a fixed set of fields: a ``ValueError`` is raised.
        A variable the source does not have raises a ``ValueError`` too. Products
        whose currents are in a separate dataset (IBI reanalysis ``phy-temp``,
        North-West Shelf ``-tem-``) do not have ``uo`` / ``vo`` here: open that
        currents dataset with ``copernicusmarine.open_dataset`` instead.

    uri_format : {"icechunk", "zarr"}, optional
        Force the kind of store. By default an Icechunk repository is recognised
        when ``uri`` ends with ``.icechunk``, or when it is a local directory with the
        layout of a repository (a ``snapshots`` folder and a ``repo`` file or a ``refs`` folder); a ``.zarr``
        ``uri`` is a zarr store otherwise. Use ``"icechunk"`` for any other name, in
        particular for an ``s3://`` repository whose name does not end with
        ``.icechunk``. Needs the optional dependency ``icechunk``
        (``pip install "pangeo-fish[icechunk]"``).
    branch, tag, snapshot_id : str, optional
        Only for an Icechunk repository: the version to read (at most one; default:
        the branch ``"main"``). The repository is opened read-only.
    virtual_chunks : mapping of str to str or None, optional
        Only for an Icechunk repository whose chunks are references to other files
        (virtual chunks, e.g. NetCDF files written by VirtualiZarr). Maps the name of
        a virtual chunk container recorded in the repository (Icechunk >= 2.4,
        locations ``vcc://<name>/...``) to ``None``, to read it at its recorded
        ``http(s)://`` prefix (anonymous reads), or to a local directory or an
        ``http(s)://`` URL that replaces its prefix for this reading only (nothing
        is written to the repository). For example ``{"marc": None}`` reads the
        files over HTTPS as recorded, and ``{"marc": "/path/to/the/files/"}`` reads
        them from disk on the machine that holds them. Containers that are not named
        are not authorized: reading their chunks fails. ``headers`` of
        ``remote_options`` are used for the repository only, not for the chunks.
        Naming a container trusts the repository to read anything under that
        prefix: name only the containers you need, and give the narrowest
        directory or URL that holds the files, not ``"/"`` or a whole host.
    vertical_coordinate : {"geopotential", "zstar", "nws", "sigma"}, optional
        Only for ``.zarr`` stores and Icechunk repositories: how ``dynamic_depth``
        (depth of each level below the instantaneous surface) is derived. By default
        it is ``depth + XE`` as before, unless the store has a CF sigma coordinate
        (``standard_name`` ``ocean_sigma_coordinate`` or ``ocean_s_coordinate``), in
        which case ``"sigma"`` is used. ``"sigma"``: the levels are terrain-following,
        ``s`` in [-1, 0] (-1 at the seabed, 0 at the surface). For
        ``ocean_sigma_coordinate``, ``dynamic_depth = -s * (H0 + XE)``; for
        ``ocean_s_coordinate`` with ``formula_terms`` (MARS3D) it is ``XE - z`` with
        the CF formula ``z = XE * (1 + s) + depth_c * s + (H0 - depth_c) * C(s)``.
        The vertical dimension is renamed ``depth`` and holds ``-s``, the values of
        ``s`` are in the coordinate ``sigma``, the levels are sorted from the
        surface, ``mask`` has dimensions ``(lat, lon)`` and is built from the NaN of
        the temperature (first time step) and ``H0`` is NaN on land. ``max_depth`` of
        ``bbox`` does not cut sigma levels. A regular grid stored with 2-D separable
        ``latitude`` / ``longitude`` (``nj``, ``ni``) is converted to ``lat`` /
        ``lon`` (see :func:`regular_grid_from_2d_lat_lon`). The other values are
        described in the Copernicus Marine section.

    time_label : {"auto", "start", "center", "end", "legacy"}, default: "auto"
        Where the labels of the model time axis sit in their window (see
        :doc:`/time-steps`). The model keeps every window that meets the period,
        so the window that contains the start of the tag (a daily mean labelled 00:00
        for a tag released at 11:07) is not dropped. When the convention cannot be
        determined (``"auto"`` without bounds or verified dataset id) the labels are
        cut as in earlier versions (within 30 minutes of the period). An explicit
        ``"start"``, ``"center"`` or ``"end"`` is recorded in the attributes of the
        returned model (``time_label``), so that :func:`compute_diff` with its
        default ``time_label="auto"`` uses the same convention (the model's
        ``time_bnds``, when it has them, still win). An explicit label replaces the
        verified convention of a Copernicus Marine dataset id; a different one is
        reported with a ``UserWarning``. ``"legacy"`` selects the windows of earlier
        versions and is not recorded (see :doc:`/time-steps`).

    Returns
    -------
    model : xarray.Dataset
        The subset data
    """
    extra = _check_extra_variables(variables)
    if uri_format not in (None, "icechunk", "zarr"):
        raise ValueError(
            f'uri_format must be "icechunk" or "zarr", got {uri_format!r}.'
        )
    if uri is None and uri_format is not None:
        raise ValueError("An explicit store format requires a URI.")
    if time_label not in ("auto", "legacy", *LABELS):
        raise ValueError(
            "time_label must be 'auto', 'start', 'center', 'end' or 'legacy', "
            f"got {time_label!r}."
        )
    if uri is not None:
        uri = os.fspath(uri)
    is_icechunk = uri is not None and (
        uri_format == "icechunk"
        or (
            uri_format is None
            and (uri.rstrip("/").endswith(".icechunk") or _is_icechunk_repository(uri))
        )
    )
    if not is_icechunk and any(x is not None for x in (branch, tag, snapshot_id)):
        raise ValueError(
            "``branch``, ``tag`` and ``snapshot_id`` are only for Icechunk repositories."
        )
    is_zarr = uri is not None and (
        uri_format == "zarr" or (not is_icechunk and uri.rstrip("/").endswith(".zarr"))
    )
    if virtual_chunks is not None and not is_icechunk:
        raise ValueError("``virtual_chunks`` is only for Icechunk repositories.")
    if vertical_coordinate is not None and not (is_icechunk or is_zarr):
        raise ValueError(
            "``vertical_coordinate`` is only for ``.zarr`` stores and Icechunk "
            "repositories (Copernicus Marine products have their own)."
        )

    area = {"lat": slice(*bbox["latitude"]), "lon": slice(*bbox["longitude"])}
    if uri is None:
        model = _open_copernicus_model(
            copernicus_model_name,
            bbox=bbox,
            time_slice=time_slice,
            tag_log=tag_log,
            Username=Username,
            Password=Password,
            variables=extra,
        )
    elif is_icechunk:
        model = _open_icechunk_model(
            uri,
            remote_options=remote_options,
            virtual_chunks=virtual_chunks,
            branch=branch,
            tag=tag,
            snapshot_id=snapshot_id,
            variable_names=variable_names,
            variables=extra,
            vertical_coordinate=vertical_coordinate,
            area=area,
        )
    elif is_zarr:
        model = _open_zarr_model(
            uri,
            remote_options=remote_options,
            variable_names=variable_names,
            variables=extra,
            vertical_coordinate=vertical_coordinate,
            area=area,
        )
    elif uri.endswith(".yaml"):
        if extra:
            raise ValueError(
                "``variables`` is not supported for intake catalogs (they hold a "
                "fixed set of fields); use Copernicus Marine (``uri=None``), a "
                '".zarr" store or a ".parq" reference.'
            )
        model = _open_intake_catalog(
            uri, chunks={"time": 8, "lat": -1, "lon": -1, "depth": -1}
        )
    elif uri.rstrip("/").endswith((".parq", ".parquet", ".json")):
        reference_ds = _open_parquet_model(uri, remote_options=remote_options)
        _require_variables(reference_ds, extra, f"The reference {uri!r}")
        model = prepare_dataset(reference_ds)
    else:
        raise ValueError(
            'Only intake catalogs, "parquet" data, ".zarr" stores, Icechunk repositories or `uri=None` (Copernicus Marine) can be loaded.'
        )

    # Sub-daily Copernicus data are already bounded by the requested timestamps.
    # Applying adapt_model_time here would cut a date-only stop back to midnight.
    if uri is not None or not _copernicus_is_subdaily(copernicus_model_name):
        try:
            # the windows that meet the period, the one containing the start included
            model = select_model_windows(
                model.assign_attrs(
                    {"copernicus_model_name": copernicus_model_name}
                    if uri is None
                    else {}
                ),
                time_slice.start,
                time_slice.stop,
                time_label=time_label,
            )
        except TimeStepError:
            # the label convention is unknown: the earlier selection on the labels
            model = model.sel(time=adapt_model_time(time_slice))
    reference_model = _select_area(model, area)
    if (is_icechunk or is_zarr) and model["dynamic_depth"].attrs.get(
        "vertical_coordinate"
    ) == "sigma":
        # Sigma levels are fractions of the water column. Keep every level.
        reference_model = _add_mask_from_temperature(reference_model)
    else:
        reference_model = reference_model.sel(
            depth=slice(
                None, (bbox["max_depth"] - reference_model["XE"].min()).compute()
            )
        )
    reference_model = reference_model.chunk(
        {"time": chunk_time, "lat": -1, "lon": -1, "depth": -1}
    )
    if uri is None:
        reference_model = reference_model.assign_attrs(
            copernicus_model_name=copernicus_model_name
        )
    if time_label in LABELS and uri is None:
        verified = product_time_label(
            copernicus_model_name, reference_model["time"].values
        )
        if verified is not None and verified != time_label:
            warnings.warn(
                f"time_label={time_label!r} replaces the label convention verified for "
                f"{copernicus_model_name} ({verified!r}): the windows of the HMM steps "
                "move accordingly",
                UserWarning,
                stacklevel=2,
            )
    if time_label in LABELS:
        # the convention given here is the one of this model: record it, so that
        # compute_diff and the other hmm_time_steps calls (time_label="auto") use it
        reference_model = reference_model.assign_attrs(time_label=time_label)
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


def _bbox_geometry(bbox):
    """Shapely rectangle of a ``{"longitude", "latitude"}`` bbox."""
    from shapely.geometry import box

    (lon0, lon1), (lat0, lat1) = bbox["longitude"], bbox["latitude"]
    return box(lon0, lat0, lon1, lat1)


def _geodesic_area(geometry):
    """Area (m2) of a lon/lat shapely geometry on the WGS84 ellipsoid.

    ``pyproj`` joins vertices by geodesics, whereas the edges of a lon/lat
    rectangle follow parallels and meridians: segments are first densified
    to 0.05 degrees so that the edges keep their lon/lat shape.
    """
    import pyproj
    import shapely
    from shapely.geometry import box
    from shapely.ops import orient

    geod = pyproj.Geod(ellps="WGS84")

    def piece_area(piece):
        # Exterior rings and holes must contribute opposite signed areas.
        piece = orient(shapely.segmentize(piece, 0.05))
        area, _ = geod.geometry_area_perimeter(piece)
        return abs(area)

    west, south, east, north = geometry.bounds
    if east - west <= 90:
        return piece_area(geometry)
    # Geod reports a signed area up to half the globe. Longitude strips
    # keep large areas on the intended side of that limit.
    cuts = [*np.arange(west, east, 90), east]
    return sum(
        piece_area(geometry.intersection(box(left, south, right, north)))
        for left, right in zip(cuts[:-1], cuts[1:], strict=True)
    )


def _model_extent(lon_range, lat_range, bounds):
    """Rectangular model extent in the longitude convention of the study area."""
    import shapely
    from shapely.geometry import box

    west, _, east, _ = bounds
    south, north = lat_range
    lon0, lon1 = lon_range
    if lon1 - lon0 >= 359:  # global grid: any longitude
        return box(west, south, east, north)
    first = int(np.ceil((west - lon1) / 360))
    last = int(np.floor((east - lon0) / 360))
    return shapely.union_all(
        [
            box(lon0 + 360 * shift, south, lon1 + 360 * shift, north)
            for shift in range(first, last + 1)
        ]
    )


def _bbox_share(area, lon_range, lat_range):
    """Share of a bbox rectangle or polygon inside the model's WGS84 extent."""
    geometry = _bbox_geometry(area) if isinstance(area, Mapping) else area
    if not geometry.area > 0:
        return 0.0
    extent = _model_extent(lon_range, lat_range, geometry.bounds)
    if extent.covers(geometry):
        return 1.0
    inside = geometry.intersection(extent)
    if not inside.area > 0:
        return 0.0
    share = _geodesic_area(inside) / _geodesic_area(geometry)
    return float(np.clip(share, 0, 1))


def _grid_spacing_km(lon_step, lat_step, lon, lat):
    """Grid spacing ``(dx_km, dy_km)`` at ``(lon, lat)`` on the WGS84 ellipsoid.

    Geodesic length of one longitude step along the parallel and of one
    latitude step along the meridian, centred on the point.
    """
    import pyproj

    geod = pyproj.Geod(ellps="WGS84")
    *_, dx = geod.inv(lon - lon_step / 2, lat, lon + lon_step / 2, lat)
    *_, dy = geod.inv(lon, lat - lat_step / 2, lon, lat + lat_step / 2)
    return dx / 1000.0, dy / 1000.0


def _load_model_support(dataset_id, catalogue):
    """Whether ``load_model`` can open ``dataset_id`` (catalogue check only).

    ``catalogue`` maps ``dataset_id`` to described datasets of the same
    product. Returns ``(supported, note)``.
    """
    requests = _copernicus_requests(dataset_id)
    for required_id, part_name, variables in requests:
        if required_id not in catalogue:
            return False, f"companion dataset {required_id!r} not found"
        part = _describe_part(_describe_version(catalogue[required_id]), part_name)
        if part is None:
            return False, f"{required_id!r} has no part {part_name!r}"
        missing = sorted(set(variables) - set(_describe_variables(part)))
        if missing:
            return False, f"{required_id!r} lacks {', '.join(missing)}"
    return True, ""


def _reference_model_row(dataset_id, catalogue, area, bbox, start, stop):
    """Coverage of ``area`` (bbox dict or polygon; ``bbox`` is its bounding box) and ``[start, stop]`` by one described dataset.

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
    if not _copernicus_is_subdaily(dataset_id):
        # The model loader requests daily products at calendar-day resolution.
        start, stop = start.normalize(), stop.normalize()
        time_start, time_end = time_start.normalize(), time_end.normalize()
    share = _bbox_share(area, (lon_min, lon_max), (lat_min, lat_max))
    supported, note = _load_model_support(dataset_id, catalogue)
    rectangle = _bbox_geometry(bbox)
    extent = _model_extent((lon_min, lon_max), (lat_min, lat_max), rectangle.bounds)
    dx_km, dy_km = _grid_spacing_km(
        lon_step, lat_step, np.mean(bbox["longitude"]), np.mean(bbox["latitude"])
    )
    return {
        "version": version.label,
        "lon_step": lon_step,
        "lat_step": lat_step,
        "dx_km": dx_km,
        "dy_km": dy_km,
        "lon_range": (lon_min, lon_max),
        "lat_range": (lat_min, lat_max),
        "time_start": time_start,
        "time_end": time_end,
        "bbox_share": share,
        "covers_bbox": bool(extent.covers(rectangle)),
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
    area=None,
    time_slice: slice,
    candidates: dict[str, str] = None,
    bbox: dict[str, tuple[float, float]] = None,
) -> pd.DataFrame:
    """List Copernicus Marine reference models covering a bbox and a period.

    Only catalogue metadata is read (:func:`copernicusmarine.describe`), so no
    login is required and no data is downloaded.

    Parameters
    ----------
    area : dict, shapely.Polygon, mapping or path
        Study area. Either a bbox dict with keys ``longitude`` and
        ``latitude`` (degrees, longitudes in ``[-180, 180]``; other keys such
        as ``max_depth`` are ignored), or a shapely (Multi)Polygon, a GeoJSON
        mapping or the path of a GeoJSON file (read with
        :func:`pangeo_fish.leaf_grid._read_geometry`). Copernicus Marine
        requests and catalogue extents are rectangles, so a polygon is
        reduced to its bounding box for the coverage check; only
        ``bbox_share`` uses the polygon itself.
    bbox : dict, optional
        Alias of ``area`` for a bbox dict, kept for backward compatibility.
        Give ``area`` or ``bbox``, not both.
    time_slice : slice
        Period of the tag, e.g. ``slice("2023-05-03", "2023-06-08")``.
        Provide both endpoints. Timezone-aware timestamps are converted to UTC.
        Daily products are checked by date and subdaily products by timestamp.
    candidates : dict, optional
        Mapping of ``dataset_id`` to ``product_id`` to check. Defaults to the
        daily 3D temperature datasets of the GLORYS, IBI, NWS, MED and BAL
        reanalyses and of the GLO, IBI and NWS analysis/forecast products.

    Returns
    -------
    table : pandas.DataFrame
        One row per dataset with the default ``version`` (the one
        ``copernicusmarine.open_dataset`` opens), the grid spacing
        (``lon_step``/``lat_step`` in degrees, ``dx_km``/``dy_km``: geodesic
        lengths on the WGS84 ellipsoid at the centre of the bounding box), the
        time coverage, ``bbox_share`` (share of the study area, the bbox
        rectangle or the polygon, that lies inside the model extent, from
        WGS84 geodesic areas), ``covers_bbox``,
        ``covers_period``, ``load_model`` (whether :func:`load_model` can open
        it directly with ``copernicus_model_name``) and a ``note``. Rows are
        sorted with full coverage and finest grids first.

    Notes
    -----
    Coverage uses the rectangular lon/lat extent of the grid cell centres. It
    does not account for land, so a fully "covered" bbox can still contain
    few ocean cells. The Copernicus Marine API only takes rectangles: a
    polygon ``area`` is checked through its bounding box, and its exact shape
    only enters ``bbox_share``. ``load_model`` support is a catalogue check (companion
    SSH and static datasets and required variables exist), not a test open.
    """
    if (area is None) == (bbox is None):
        raise ValueError("give exactly one of `area` and `bbox`")
    if area is None:
        area = bbox
    if isinstance(area, Mapping) and {"longitude", "latitude"} <= set(area):
        bbox = {"longitude": area["longitude"], "latitude": area["latitude"]}
        area = bbox
    else:
        from pangeo_fish.leaf_grid import _read_geometry

        area = _read_geometry(area)
        lon0, lat0, lon1, lat1 = area.bounds
        bbox = {"longitude": (lon0, lon1), "latitude": (lat0, lat1)}
    if candidates is None:
        candidates = _REFERENCE_MODEL_CANDIDATES
    start, stop = pd.to_datetime(
        [time_slice.start, time_slice.stop], format="mixed", utc=True
    ).tz_convert(None)
    if pd.isna(start) or pd.isna(stop) or start > stop:
        raise ValueError(
            "`time_slice` must specify both endpoints in chronological order"
        )

    catalogues = {}
    rows = []
    for dataset_id, product_id in candidates.items():
        if product_id not in catalogues:
            catalogues[product_id] = _describe_product(product_id)
        catalogue = catalogues[product_id]
        if isinstance(catalogue, Exception):
            details = {"note": f"describe failed: {catalogue}"}
        else:
            details = _reference_model_row(
                dataset_id, catalogue, area, bbox, start, stop
            )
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
    time_label: str = "auto",
    hmm_time_step=None,
    aggregate: str = "median",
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
        See :doc:`/dry-cells`.
    time_label : {"auto", "start", "center", "end", "legacy"}, default: "auto"
        The HMM steps are the windows ``[start, end)`` of
        :func:`pangeo_fish.time_steps.hmm_time_steps`: the ``time_bnds`` of the model
        when it has them, else the position of its time labels in their step.
        ``"auto"`` uses the convention documented for the product and raises when it
        cannot be determined; ``"legacy"`` gives the windows of earlier versions
        (edges halfway between the labels, right-closed), which put the tag records of
        a daily mean labelled 00:00 half a day off. See :doc:`/time-steps`.
    hmm_time_step : str or pandas.Timedelta, optional
        Width of the HMM steps, independent of the model (for example ``"1h"`` with a
        daily model). Default None: the steps are the model windows. Each step takes
        the model value of the window that contains it and the tag records of its own
        window ``[t, t + hmm_time_step)``; it must divide the model window. The steps are
        cut to the period of the tag (the window of its first record to that of its
        last), so there are no empty steps around it. See :doc:`/time-steps`.
    aggregate : {"median", "mean"}, default: "median"
        How the differences ``tag - model`` of the records of a step are combined.
        The median is robust to the few records that meet the wrong model level (a
        fish crossing the thermocline, a jump of the depth); ``"mean"`` weights every
        record equally and gives the results of earlier versions. Recorded in the
        attributes. See :doc:`/time-steps`.
    plot : bool, default: False
        Whether to return a plot of the dataset
    save : bool, default: False
        Whether to save the dataset
    target_root : str, default: "."
        The run (see :py:mod:`pangeo_fish.runstore`); the difference is written to its ``model_grid`` group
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

    check_aggregate(aggregate)
    steps = hmm_time_steps(
        reference_model, time_label=time_label, hmm_time_step=hmm_time_step
    )
    if hmm_time_step is not None:
        # no empty steps before the first and after the last record of the tag
        steps = clip_steps(
            steps, tag_log["time"].min().values, tag_log["time"].max().values
        )
    reshaped_tag = reshape_by_steps(tag_log, steps).chunk({"time": chunk_time})
    reference_model = model_on_steps(reference_model, steps).chunk({"time": chunk_time})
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
            "aggregate": aggregate,
        }
        | steps.attrs
    )
    diff = (
        diff_z(
            reference_model,
            reshaped_tag,
            depth_threshold=relative_depth_threshold,
            aggregate=aggregate,
        )
        .assign_attrs(attrs)
        .assign(
            {
                "H0": reference_model["H0"],
                "XE": reference_model["XE"],
                "ocean_mask": reference_model["H0"].notnull(),
            }
        )
    )  # type: xr.Dataset
    diff = carry_time_bounds(steps, diff)
    diff = _apply_min_water_depth(diff, min_water_depth)

    if save:
        try:
            runstore.write_source(
                diff, target_root, "model_grid", storage_options=storage_options
            )
        except runstore.RunStoreError:
            raise
        except Exception as error:
            warnings.warn(
                f'An error occurred when saving the model-grid diff to "{target_root}": {error}',
                RuntimeWarning,
            )

    figure = None
    if plot:
        counts = None
        try:
            diff = diff.compute()
            counts = diff["diff"].count(["lat", "lon"])
            figure = _plot_in_figure(counts)
            [ax] = figure.get_axes()
            ax.set_title("Number of none-zero pixels")
        except Exception:
            warnings.warn(
                "An error occurred when plotting diff.",
                RuntimeWarning,
            )
        if counts is not None and "time" in counts.dims:
            # the counts of the plot are reused: no extra pass over the data
            _warn_steps_without_diff(counts["time"].values, (counts > 0).values)
    return diff, figure


def open_diff_dataset(*, target_root: str, storage_options: dict, **kwargs):
    """Open a diff dataset.

    Parameters
    ----------
    target_root : str
        The run: its ``model_grid`` group (``diff.zarr`` for runs of earlier
        versions) holds the difference on the model grid.
    storage_options : mapping
        Additional information for ``xarray`` to open the ``.zarr`` array

    Returns
    -------
    ds : xarray.Dataset
        The dataset
    """
    ds = runstore.open_source(
        target_root, "model_grid", storage_options=storage_options, legacy="diff.zarr"
    )
    if ds is None:
        raise FileNotFoundError(
            f"{target_root} has no model-grid diff: run compute_diff(save=True) first"
        )
    ds = (
        ds.pipe(lambda ds: ds.merge(ds[["latitude", "longitude"]].compute()))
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
    BilinearResampler = _resampler("BilinearResampler")
    CloughTocherResampler = _resampler("CloughTocherResampler")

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
            "resolution": cell_size_rad(refinement_level),
        },
    )

    for name, da in ds.data_vars.items():
        # Keep the target ocean mask and coordinates created above; the windows of
        # the time steps are carried as coordinates (carry_time_bounds).
        if name in new_ds.variables or name in BOUNDS_COORDS:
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

    if "diff" in new_ds and new_ds["diff"].dims == ("time", "cells"):
        # the regridded values are in memory: this is one cheap pass over them
        _warn_steps_without_diff(
            new_ds["time"].values, np.isfinite(new_ds["diff"].values).any(axis=1)
        )

    new_ds = carry_time_bounds(ds, new_ds)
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
    resampling_info = {
        "resolution_2D": _resolution_2d(ds),
        "refinement_level": refinement_level,
        "ellipsoid": ellipsoid,
    }
    if save:
        _save_step(new_ds, target_root, "diff", storage_options)
        try:
            runstore.write_resampling_info(
                target_root, resampling_info, storage_options=storage_options
            )
        except runstore.RunStoreError:
            raise
        except Exception as error:
            warnings.warn(
                f'An error occurred when saving the resampling info to "{target_root}": {error}',
                RuntimeWarning,
            )
    return new_ds, resampling_info


def _mask_at_cells(ocean_mask: xr.DataArray, lon, lat):
    """Nearest value of a lat/lon ``ocean_mask`` at the given points."""
    names = {
        "lat": next(n for n in ("lat", "latitude") if n in ocean_mask.coords),
        "lon": next(n for n in ("lon", "longitude") if n in ocean_mask.coords),
    }
    lon = np.asarray(lon, dtype="float64")
    mask_lon = ocean_mask[names["lon"]].values
    if ocean_mask[names["lon"]].ndim == 1 and mask_lon.size:
        # the cell centres in the 360 degrees around the longitudes of the mask:
        # a mask of 170..190 (bbox over the antimeridian) has no -175
        start = 0.5 * (np.nanmin(mask_lon) + np.nanmax(mask_lon)) - 180.0
        lon = lon - 360.0 * np.floor((lon - start) / 360.0)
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

    Use it before :func:`regrid_dataset_hpresample` to choose ``refinement_level``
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
    ``"HealpixAnalyseConv"`` the kernel also grows with the level (about 4× per
    level for a fixed maximum speed). Data download, the number of optimiser
    iterations, plotting and hardware are not modelled.
    """
    n_steps = int(n_steps)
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
                "cell_size_km": cell_size_km(level, ellipsoid),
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


def _dry_pairs(diff_ds):
    """Dry (cell, time) pairs of ``compute_diff``, or None without ``H0`` and ``XE``.

    ``compute_diff`` sets ``diff`` to NaN where ``H0 + XE <= min_water_depth``
    (``drycells``) and records the threshold in the attribute ``min_water_depth``
    (of the dataset or of ``diff``). Without the attribute (the model has no dry
    cell and nothing was masked) there are no dry pairs. The static ``ocean_mask``
    does not know them.
    """
    if "H0" not in diff_ds or "XE" not in diff_ds:
        return None
    threshold = diff_ds.attrs.get("min_water_depth")
    if threshold is None and "diff" in diff_ds:
        threshold = diff_ds["diff"].attrs.get("min_water_depth")
    if threshold is None:
        return xr.zeros_like(diff_ds["H0"] + diff_ds["XE"], dtype=bool)
    return (diff_ds["H0"] + diff_ds["XE"]) <= float(threshold)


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
    missing_cells: str = "mean",
    dry_cells: str = "fill",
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
        Width of the initial event in km (a number, or a ``pint`` length): the standard
        deviation of the Gaussian of the geodesic distance to the release position, on
        the ellipsoid of the grid. It should reflect the certainty of the initial
        release area. A bare number below 0.1 km is refused (earlier versions took
        radians). Stored as the attribute ``initial_std`` with ``initial_std_units``.
    recapture_std : float
        Width of the end event (``fish_death`` or ``recapture``) in km, as
        ``initial_std``. It should reflect the certainty of the final recapture
        area. Stored as ``recapture_std`` with ``recapture_std_units``.
    dims : list of str, default: ["cells"]
        The list of the dimensions. Either ``["x", "y"]`` or ``["cells"]``.
    chunk_time : int, default: 24
        Chunk size for the time dimension
    plot : bool, default: False
        Whether to return a plot of the dataset
    save : bool, default: False
        Whether to save the dataset
    target_root : str, default: "."
        The run (see :py:mod:`pangeo_fish.runstore`); step ``"emission"`` (``pdf_temperature``).
        Only used if ``save=True``
    storage_options : mapping, optional
        Dictionary containing storage options for connecting to the S3 bucket.
        Only used if ``save=True``
    check_positions : bool, default: True
        Whether to warn when the release (or recapture) distribution has almost
        no mass on the ocean cells, i.e. the cells where ``ocean_mask`` is
        positive (see :py:func:`pangeo_fish.diagnostics.check_event_position`).
    missing_cells : {"mean", "nan", "drop_step"}, default: "mean"
        What to do with a water cell (``ocean_mask`` positive) without model value at
        a step where other water cells have one. The same options as
        ``missing_leaves`` of :py:func:`pangeo_fish.leaf_terms.temperature_term`:

        - ``"mean"``: the cell is kept and gets the water-area-weighted mean pdf of the
          valid water cells of that step (weight: the variable ``wet_fraction`` of
          ``diff_ds`` if any, else 1: the cells of one level have the same area);
          land stays NaN;
        - ``"nan"``: the cell stays NaN, which removes it from the product at that
          step (the behaviour before the fill existed);
        - ``"drop_step"``: the step has no temperature evidence
          (``has_pdf_temperature`` 0) as soon as one water cell is missing. With
          coastal NaN cells most steps can lose their evidence.

        A step with no valid water cell has no evidence in every case. The policy is stored in the attribute
        ``missing_cells``; with ``"mean"`` the coordinate ``filled_cells`` (on
        ``time``) counts the cells given the mean, and the attribute
        ``n_water_cells_never_valid`` counts the water cells without a value at any
        step (a model coverage gap that the fill hides; a warning is given when it
        is not zero).
    dry_cells : {"fill", "exclude"}, default: "fill"
        What ``missing_cells`` does with the dry (cell, time) pairs of
        ``compute_diff`` (``H0 + XE <= min_water_depth``, see ``docs/dry-cells.md``).
        The detection is a model estimate, so by default (``"fill"``) a dry pair is a
        water cell without value like any other: with ``missing_cells="mean"`` it is
        filled, and counted in ``filled_cells``. ``"exclude"``: dry pairs are not
        water at that step, they are never filled and are not a gap for
        ``"drop_step"`` (they stay NaN, the earlier behaviour of the dry-cell
        masking). ``"exclude"`` needs ``H0`` and ``XE`` in ``diff_ds`` (else it
        raises); without the attribute ``min_water_depth`` (set by ``compute_diff``
        when it masked dry cells) there are no dry pairs to exclude.
        The choice is stored in the attribute ``dry_cells``; with ``"fill"`` and
        ``"mean"`` the attribute ``n_dry_pairs_filled`` counts the dry pairs filled
        (they are included in ``filled_cells``). To keep the model temperature on
        dry cells, pass ``min_water_depth=None`` to ``compute_diff``.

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

    # km, or pint lengths; a bare number below 0.1 km (radians?) is refused
    initial_std = length_to_km(initial_std, "initial_std")

    grid = diff_ds[["latitude", "longitude"]].compute()
    initial_position = events_ds.sel(event_name="release")
    final_position = select_end_event(events_ds)

    initial_probability = distrib.healpix.normal_at(
        grid, pos=initial_position, sigma=initial_std
    )

    if final_position[["longitude", "latitude"]].to_dataarray().isnull().all():
        final_probability = None
    else:
        # only validated when there is an end position to use it on
        recapture_std = length_to_km(recapture_std, "recapture_std")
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

    pdf = normal(diff_ds["diff"], mean=0, std=differences_std, dims=dims)
    water = diff_ds["ocean_mask"].fillna(0) > 0
    if dry_cells not in ("fill", "exclude"):
        raise ValueError("dry_cells must be 'fill' or 'exclude'")
    dry_known = _dry_pairs(diff_ds)
    if dry_cells == "exclude" and dry_known is None:
        raise ValueError(
            'dry_cells="exclude" needs H0 and XE in diff_ds (compute_diff keeps them)'
        )
    dry = dry_known if dry_cells == "exclude" else None
    raw_pdf = pdf
    pdf, has_water_value, filled_cells = fill_missing_water_cells(
        pdf,
        water,
        dry=dry,
        weight=diff_ds["wet_fraction"] if "wet_fraction" in diff_ds.variables else None,
        dims=dims,
        missing_cells=missing_cells,
    )
    emission_pdf = (
        pdf.rename("pdf")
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
    # Evidence flag read by ``combine_emission_pdf(missing="neutral")``: a time
    # step carries temperature evidence when the difference is defined on at least
    # one ocean cell (no tag sample or no model level gives NaN everywhere).
    has_evidence = has_water_value.astype(int)
    emission_pdf = emission_pdf.assign_coords(has_pdf_temperature=has_evidence)
    if missing_cells == "mean":
        emission_pdf = emission_pdf.assign_coords(filled_cells=filled_cells)
    never_valid = {"dry_cells": dry_cells}
    if missing_cells == "mean":
        # one pass over the data for the three counts (diff may be lazy, on S3)
        lazy = {"has": has_water_value.any()}
        if dry_cells == "fill" and dry_known is not None:
            lazy["dry"] = (dry_known & water & raw_pdf.isnull() & has_water_value).sum()
        if "time" in raw_pdf.dims:
            lazy["never"] = count_never_valid(raw_pdf, water, dry=dry, dims=dims)
        done = dict(zip(lazy, dask.compute(*lazy.values())))
        if "dry" in done:
            never_valid["n_dry_pairs_filled"] = int(done["dry"])
        if "never" in done and bool(done["has"]):
            n_never = int(done["never"])
            never_valid["n_water_cells_never_valid"] = n_never
            if n_never:
                warnings.warn(
                    f"{n_never} water cells have no model value at any time step: with"
                    ' missing_cells="mean" they carry the mean likelihood of the other'
                    " cells (a gap of the model coverage is hidden by the fill).",
                    UserWarning,
                    stacklevel=2,
                )
    attrs = diff_ds.attrs.copy() | _get_package_versions()
    attrs.update(
        never_valid
        | {
            "missing_cells": missing_cells,
            "differences_std": differences_std,
            "initial_std": float(initial_std),
            "initial_std_units": "km",
        }
        | (
            {"recapture_std": float(recapture_std), "recapture_std_units": "km"}
            if final_probability is not None
            else {}
        )
    )
    emission_pdf = carry_time_bounds(diff_ds, emission_pdf.assign_attrs(attrs))
    if "cell_ids" in diff_ds.coords and "cell_ids" in emission_pdf.coords:
        emission_pdf["cell_ids"].attrs.update(diff_ds["cell_ids"].attrs)
    emission_pdf = _with_dggs_attrs(emission_pdf)
    emission_pdf = emission_pdf.chunk({"time": chunk_time} | {d: -1 for d in dims})

    if save:
        _save_step(emission_pdf, target_root, "emission", storage_options)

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
    steps=None,
    time_label="auto",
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
        The run (see :py:mod:`pangeo_fish.runstore`); step ``"acoustic"`` (``pdf_acoustic``).
        Only used if ``save=True``
    storage_options : mapping, optional
        Dictionary containing storage options for connecting to the S3 bucket.
        Only used if ``save=True``
    steps : xarray.Dataset, optional
        The HMM steps of ``emission_ds`` (:func:`pangeo_fish.time_steps.hmm_time_steps`).
        Default: the windows recorded on ``emission_ds`` (``time_bnds``,
        :func:`pangeo_fish.time_steps.steps_from_dataset`), else the label convention
        ``time_label``. The detections are counted in these windows ``[start, end)``,
        as for the temperature, the depth and the tide: see :doc:`/time-steps`.
    time_label : {"auto", "start", "center", "end", "legacy"}, default: "auto"
        Same precedence as :func:`pangeo_fish.acoustic.emission_probability`: the
        ``time_bnds`` recorded on ``emission_ds`` take precedence over
        ``"start"``, ``"center"``, ``"end"`` and ``"auto"`` (as for the other terms),
        except ``time_label="legacy"``, which gives the windows of earlier versions
        (halfway between the labels, right-closed) and ignores them. Without
        ``time_bnds``, the label convention is ``time_label`` or, with ``"auto"``, the
        one recorded on ``emission_ds``; else ``TimeStepError``.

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
        ellipsoid = resolve_ellipsoid(ellipsoid)

    if (
        steps is None
        and time_label != "legacy"
        and "time_bnds" in emission_ds.variables
    ):
        # the windows of the emission (selecting variables below drops them)
        steps = steps_from_dataset(emission_ds)

    if dims == ["cells"]:
        lat = emission_ds["cell_ids"].attrs.get("lat", 0)
        lon = emission_ds["cell_ids"].attrs.get("lon", 0)
        if emission_ds["cell_ids"].attrs.get("ellipsoid") is None:
            # resolved above (with the warning): do not let to_healpix warn again
            emission_ds = emission_ds.copy()
            emission_ds["cell_ids"].attrs["ellipsoid"] = ellipsoid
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
        steps=steps,
        time_label=time_label,
    )
    attrs = emission_ds.attrs.copy() | _get_package_versions()
    attrs.update(
        {
            "receiver_buffer": str(receiver_buffer),
        }
    )
    acoustic_pdf = _with_dggs_attrs(acoustic_pdf.assign_attrs(attrs))

    if save:
        _save_step(acoustic_pdf, target_root, "acoustic", storage_options)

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
    missing="neutral",
    on_contradiction="warn",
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
    missing : {"neutral", "keep"}, default: "neutral"
        Passed to :func:`pangeo_fish.pdf.combine_emission_pdf`.
    on_contradiction : {"warn", "error"}, default: "warn"
        Passed to :func:`pangeo_fish.pdf.combine_emission_pdf`.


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
        warnings.warn(
            f"The combined pdf has no evidence ('pdf' NaN or acoustic 0 everywhere) at "
            f"{num_times} times. They are replaced by the acoustic values; other "
            "terms without evidence are made neutral (missing='neutral').",
            UserWarning,
        )
        # temparory fix: replaces by the values from acoustic
        time_mask = time_mask.compute()
        mask = (merged["mask"].notnull()).compute()
        # TODO: is this actually correct? Even though we normalize, isn't the prod of the distributions half of `acoustic_ds["acoustic"]`?
        # careful here: we erase "pdf" by "acoustic" with `acoustic`: using acoustic_ds may erase attributes!
        merged["pdf"][time_mask] = acoustic_ds["acoustic"][time_mask].where(
            mask, drop=False
        )

    combined = merged.pipe(
        combine_emission_pdf, missing=missing, on_contradiction=on_contradiction
    ).chunk(chunks)
    combined = carry_time_bounds(emission_ds, combined)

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
    exclude=DEFAULT_EXCLUDE,
    excluded_pdf=None,
    missing="neutral",
    on_contradiction="warn",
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
    missing : {"neutral", "keep"}, default: "neutral"
        A time step without evidence for a term (no tag sample, no tide window, ...)
        is "no information": the term is 1 on the ocean cells there before the terms
        are multiplied. ``"keep"`` is the old behaviour (a NaN term makes the product
        NaN). See :func:`pangeo_fish.pdf.neutralize_missing_terms`.
    on_contradiction : {"warn", "error"}, default: "warn"
        Time steps whose product has no mass although every term had evidence; see
        :func:`pangeo_fish.pdf.combine_emission_pdf`.

    Returns
    -------
    combined : xarray.Dataset
        The combined pdf
    figure : plt.Figure, or None if ``plot=False``
    """
    spatial_dims = [dim for dim in ds["pdf"].dims if dim != "time"]
    time_mask = ds["pdf"].count(dim=spatial_dims) == 0

    num_times = time_mask.sum().to_numpy().item()  # type: int
    if num_times != 0:
        warnings.warn(
            f'The variable "pdf" in `ds` has no value at {num_times} times (no '
            "evidence). With missing='neutral' (the default) the term is neutral "
            "there (the other terms decide); with missing='keep' the product is NaN.",
            UserWarning,
        )
    total_exclude = exclude + excluded_pdf if excluded_pdf is not None else exclude
    normalized = ds.pipe(
        combine_emission_pdf,
        exclude=total_exclude,
        missing=missing,
        on_contradiction=on_contradiction,
    ).chunk(chunks)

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


_HEALPIX_CONV_REMOVED = (
    "HealpixConv (healpix-convolution) was removed; "
    "use conv_method='HealpixAnalyseConv' (healpix-analyse)"
)


def _blocked_cells(ds: xr.Dataset):
    """Ids of the non-ocean cells (``mask`` is True over the ocean)."""
    if "mask" not in ds:
        raise ValueError('land_barrier=True needs a "mask" variable in the dataset.')
    ocean = np.asarray(ds["mask"].values, dtype=bool)
    return np.asarray(ds["cell_ids"].values)[~ocean]


# conv_method values whose predictor uses numpy / scipy instead of PyTorch
_CPU_ONLY_CONV_METHODS = (
    "HealpixAnalyseConv",
    "HealpixAnalyseMixedConv",
)
_TORCH_CONV_METHODS = ("FFTConv", "LargeHealpixConv", "HealpixAnalyseLargeConv")


def _check_device(device: str | torch.device, conv_method: str | None = None) -> None:
    """Validate the CPU or CUDA device before building the predictor."""
    import torch

    if device is None:
        raise ValueError('device must not be None. Use "cpu" or "cuda".')
    try:
        resolved = torch.device(device)
    except (RuntimeError, TypeError) as err:
        raise ValueError(
            f'Unknown device {device!r}. Use "cpu" or "cuda" (or "cuda:<index>").'
        ) from err
    if resolved.type == "cpu":
        return
    if resolved.type != "cuda":
        raise ValueError(
            f'Unsupported device {device!r}. Use "cpu" or "cuda" (or "cuda:<index>").'
        )
    if conv_method is not None and conv_method not in (
        *_CPU_ONLY_CONV_METHODS,
        *_TORCH_CONV_METHODS,
    ):
        return  # the predictor factory reports the unknown method itself
    if conv_method in _CPU_ONLY_CONV_METHODS:
        raise ValueError(
            f'conv_method="{conv_method}" runs on the CPU only (numpy/scipy), so '
            f'device={device!r} cannot be used. Use device="cpu", or one of the '
            'PyTorch methods: "FFTConv", "LargeHealpixConv" or '
            '"HealpixAnalyseLargeConv".'
        )
    if not torch.cuda.is_available():
        raise RuntimeError(
            f"device={device!r} was requested, but PyTorch sees no CUDA device "
            f"(torch {torch.__version__}, built for CUDA: {torch.version.cuda}). "
            "Check the CUDA build of PyTorch and the GPUs visible to this process "
            '(see the installation guide), or use device="cpu".'
        )
    if resolved.index is not None and resolved.index >= torch.cuda.device_count():
        raise RuntimeError(
            f"device={device!r} was requested, but PyTorch sees only "
            f"{torch.cuda.device_count()} CUDA device(s)."
        )


def _get_predictor_factory(
    ds: xr.Dataset,
    truncate: float | None,
    dims: list[str],
    conv_method: str,
    device: str | torch.device = "cpu",
    ellipsoid=None,
    max_sigma: float | None = None,
    normalization: str = "full_disc",
    land_barrier: bool = False,
    projection: str = "conservative",
    land_handling: str = "lattice",
    shortest_path: str = "scipy",
    max_step_km: float | None = None,
    kernel_cache_size: int = 3,
    csr_backend: str | None = None,
):
    """Build the predictor factory (a curried predictor class) for ``conv_method``.

    For ``conv_method="HealpixAnalyseMixedConv"`` (mixed-level grids, CPU only):
    ``land_handling``, ``shortest_path``, ``max_step_km`` and ``truncate`` are the
    settings of :py:class:`pangeo_fish.hmm.mixed.MixedWaterKernels`;
    ``kernel_cache_size`` is its ``maxsize``, the number of sigmas whose operators
    are kept (set it to the number of distinct sigmas of the run). ``max_step_km`` is
    a hard cap: a ``max_sigma`` above it raises a ``ValueError`` before any
    distance is computed. ``csr_backend`` (None, "torch", "scipy" or "gather")
    chooses how the operators are applied. ``land_barrier`` is refused (use ``land_handling``).
    """
    if dims == ["x", "y"]:
        raise ValueError("dims must be ['cells'], ['x','y'] is not used anymore")

    elif dims == ["cells"]:
        _check_device(device, conv_method)
        if ellipsoid is None and "cell_ids" in ds.variables:
            ellipsoid = ds["cell_ids"].attrs.get("ellipsoid")
        if conv_method == "HealpixConv":
            raise ValueError(_HEALPIX_CONV_REMOVED)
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
        elif conv_method == "HealpixAnalyseMixedConv":
            if normalization != "source":
                raise ValueError(
                    'conv_method="HealpixAnalyseMixedConv" conserves the mass of the'
                    f' state and needs normalization="source", got "{normalization}".'
                )
            if land_barrier:
                raise ValueError(
                    'conv_method="HealpixAnalyseMixedConv" has its own land handling:'
                    ' use land_handling ("lattice" or "none"), not land_barrier.'
                )
            if max_step_km is not None and max_sigma is not None:
                cap_km = float(length_to_km(max_step_km, "max_step_km", min_bare_km=0))
                if max_sigma > cap_km:
                    raise ValueError(
                        f"max_sigma={max_sigma:g} km is wider than max_step_km="
                        f"{cap_km:g} km: a sigma may not exceed the kernel radius."
                        " Raise max_step_km, or lower the upper bound of sigma."
                    )
            # One cache of operators, shared by every predictor of the factory.
            kernels = MixedWaterKernels(
                read_leaf_set(ds, ellipsoid=ellipsoid),
                land_handling=land_handling,
                shortest_path=shortest_path,
                max_step_km=max_step_km,
                maxsize=kernel_cache_size,
                csr_backend=csr_backend,
                **({} if truncate is None else {"truncate": truncate}),
            )
            predictor = curry(GaussianMixedHealpixAnalyse, kernels=kernels)

        else:
            hint = (
                " The foscat-based convolution has been removed together with the foscat dependency."
                if "foscat" in str(conv_method).lower()
                else ""
            )
            raise ValueError(
                f'Unknown helper "{conv_method}". Expected "LargeHealpixConv", "FFTConv", "HealpixAnalyseConv", "HealpixAnalyseLargeConv" or "HealpixAnalyseMixedConv".'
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
        attributes. ``None`` is taken as ``"WGS84"`` (with a
        :py:class:`pangeo_fish.dggs.MissingEllipsoidWarning`). Named ellipsoids are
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


def _states_sigma_in_km(states):
    """``states`` with its ``sigma`` variable in km.

    States written by earlier versions have a ``sigma`` variable in radians without
    ``units``: it is converted, with a :py:class:`~pangeo_fish.sigma.SigmaUnitsWarning`.
    """
    if states is None or "sigma" not in states.data_vars:
        return states
    if states["sigma"].attrs.get("units") == SIGMA_UNITS:
        return states
    try:
        ellipsoid = states.dggs.grid_info.ellipsoid
    except Exception:
        ellipsoid = (
            states["cell_ids"].attrs.get("ellipsoid") if "cell_ids" in states else None
        )
    return states.assign(sigma=sigma_variable_in_km(states, ellipsoid))


def _time_step_seconds(ds: xr.Dataset) -> float:
    """The time step of ``ds`` (the interval of its ``time`` coordinate), in seconds."""
    timedelta = temporal_resolution(ds["time"]).pint.quantify().pint.to("s")
    return float(timedelta.pint.magnitude)


def _time_step_seconds_or_none(ds: xr.Dataset) -> float | None:
    """The time step of ``ds`` in seconds, or None when its times are not regular."""
    if "time" not in ds.dims or ds.sizes["time"] < 3:
        return None
    try:
        return _time_step_seconds(ds)
    except Exception:
        return None


def _get_max_sigma(
    ds: xr.Dataset,
    adjustment_factor: float,
    maximum_speed: pint.Quantity,
) -> float:
    """Upper bound of sigma, in km per time step.

    The distance the fish covers in one time step at ``maximum_speed``, times
    ``adjustment_factor``. No radius is involved: sigma is a distance.
    """
    timedelta = temporal_resolution(ds["time"]).pint.quantify().pint.to("h")
    maximum_speed_ = xr.DataArray(maximum_speed, dims=None).pint.to("km / h")
    max_sigma = (maximum_speed_ * timedelta * adjustment_factor).pint.to("km")

    return max_sigma.pint.magnitude.item()


def _get_speed(
    ds: xr.Dataset,
    sigma: float,
    adjustment_factor: float,
) -> pint.Quantity:
    """The speed, in km / h, whose displacement in one time step is ``sigma`` (km)."""
    timedelta = temporal_resolution(ds["time"]).pint.quantify().pint.to("h")
    sigma_ = xr.DataArray(ureg.Quantity(sigma, "km"), dims=None)

    return (sigma_ / (timedelta * adjustment_factor)).pint.to("km / h")


#: Default bound of one chunk along time of the emission when the HMM runs out of
#: memory (``in_memory=False`` in :py:func:`optimize_pdf` and :py:func:`compute_states`).
DEFAULT_CHUNK_MEMORY_LIMIT = "2GiB"


#: Variables the filters read besides the emission: loaded with it, whatever their size.
_FILTER_INPUTS = ("mask", "initial", "final", "predictor_index", "time_bnds")


def _emission_for_memory(
    ds, in_memory, chunk_memory_limit, variable="pdf", inputs=_FILTER_INPUTS
):
    """``ds`` computed, or with ``variable`` left lazy for an out-of-memory run.

    With ``in_memory=False`` the chunk size of ``variable`` is checked first (a
    larger chunk raises a ``ValueError`` before anything is read). Then only the
    small inputs of the filter are computed: the variables named in ``inputs`` (the
    mask, the initial probability, the predictor index: one map or one value per
    time step) and every other variable or coordinate with at most one dimension.
    ``variable`` and any other map (for example one more ``(time, cells)``
    variable) stay as they are. The filters read ``variable`` one chunk along time
    at a time (:py:func:`pangeo_fish.hmm.filter.time_blocks`), so one chunk along
    time, with all the cells, must fit in ``chunk_memory_limit``.
    """
    if in_memory or variable not in ds.variables:
        return ds.compute()
    pdf = ds[variable]
    if pdf.chunks is not None:
        if "time" not in pdf.dims:
            raise ValueError(f"{variable!r} has no time dimension")
        if isinstance(chunk_memory_limit, str):
            limit = dask.utils.parse_bytes(chunk_memory_limit)
        else:
            limit = int(chunk_memory_limit)
        data = pdf.transpose("time", ...).data
        size = time_chunk_bytes(data)
        if size > limit:
            steps = max(data.chunks[0])
            per_step = size // steps
            fitting = max(1, limit // per_step)
            raise ValueError(
                f"One chunk along time of {variable!r} ({steps} time steps of"
                f" {per_step / 2**20:.1f} MiB, all the cells) is {size / 2**20:.1f} MiB,"
                f" above chunk_memory_limit ({limit / 2**20:.1f} MiB): the out-of-memory"
                " HMM holds one such chunk at a time. Use smaller chunks along time, at"
                f" most {fitting} steps, for example ds.chunk({{'time': {fitting}}}) or"
                f" chunks={{'time': {fitting}}} when opening the run (whole storage"
                " chunks read fastest), or raise chunk_memory_limit."
            )
    small = [
        name
        for name in ds.variables
        if name != variable
        and ds[name].chunks is not None
        and (name in inputs or ds[name].ndim <= 1)
    ]
    if not small:
        return ds
    loaded = ds[small].compute()
    coords = {n: loaded[n] for n in small if n in ds.coords}
    data_vars = {n: loaded[n] for n in small if n not in ds.coords}
    return ds.assign_coords(coords).assign(data_vars)


def _format_times(times, limit=5):
    """``"2020-01-01T00:00, ... (and 3 more)"`` for the first ``limit`` times."""
    times = np.asarray(times)
    shown = ", ".join(str(t)[:16] for t in times[:limit])
    return shown + (f", ... ({len(times) - limit} more)" if len(times) > limit else "")


def _warn_steps_without_diff(time, has_data) -> None:
    """Warn about the time steps whose temperature difference is all NaN.

    ``has_data`` says, for each value of ``time``, whether the difference has at
    least one finite value. Already computed counts are enough: nothing is read here.
    This is a warning, not an error: a step without temperature is legitimate
    (a gap of the tag record, a segment, a step that only the tide constrains).
    """
    time = np.asarray(time)
    missing = time[~np.asarray(has_data, dtype=bool)]
    if missing.size == 0:
        return
    warnings.warn(
        f"The temperature difference is NaN everywhere at {missing.size} of"
        f" {time.size} time step(s) ({_format_times(missing)}). The model may be"
        " missing data for these times, or the connection to the data server failed."
        " If the tag has no record there, ignore this warning.",
        UserWarning,
        stacklevel=3,
    )


def _warn_sigma_at_upper_bound(sigmas, upper_bounds, tolerance, labels=None) -> None:
    """Warn about the fitted sigmas that sit at the upper bound of their search.

    ``sigmas`` and ``upper_bounds`` are in km (one bound per sigma), ``tolerance`` is
    the tolerance of the search in km: a sigma within it of the bound counts as at
    the bound, since the optimizer cannot tell it from the bound. ``labels`` name
    the sigmas (default: ``sigma`` alone for one sigma, else ``sigma 0, 1, ...``).
    """
    sigmas = [float(v) for v in np.atleast_1d(sigmas)]
    if labels is None:
        labels = (
            ["sigma"]
            if len(sigmas) == 1
            else [f"sigma {i}" for i in range(len(sigmas))]
        )
    lines = [
        f"{label} = {sigma:.4g} km (upper bound {upper:.4g} km)"
        for label, sigma, upper in zip(labels, sigmas, upper_bounds)
        if upper is not None and sigma >= upper - max(float(tolerance), 1e-12)
    ]
    if not lines:
        return
    warnings.warn(
        "The fitted sigma is at the upper bound of its search: "
        + "; ".join(lines)
        + ". The true optimum may be larger: raise the bound (`maximum_speed`, or"
        " the entries of `sigma_bounds`; `max_step_km` too if it is set).",
        UserWarning,
        stacklevel=3,
    )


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


#: Upper bound of sigma (km) when it is fitted on the final position: 0.01 rad, the
#: bound of the versions that took radians, on the authalic sphere of WGS84.
_FINAL_MAX_SIGMA_KM = 63.71


def _stuck_leaves_by_sigma(kernels, sigmas, *, fixed, kinds, values=None):
    """``stuck_leaves`` of the operator of every sigma of a mixed-grid fit.

    ``sigmas`` is ``params["sigma"]`` (km per time step, one per predictor value);
    ``values`` gives the predictor value of each sigma (default: 0, 1, ...), and
    the entries of ``fixed`` (predictor values) were held fixed. The operators come
    from the kernel cache of the fit (the sigmas of the last evaluations are still
    in it). The sigma is passed as the same explicit km length the fit used.
    Returns the dict recorded in ``params["stuck_leaves"]`` (keys are the
    predictor values as strings) and emits ONE ``UserWarning`` that lists every
    sigma with a stuck water leaf.
    """
    out = {}
    lines = []
    values = list(range(len(sigmas))) if values is None else [int(v) for v in values]
    for k, sigma in zip(values, sigmas):
        entry = stuck_leaves(
            kernels, sigma_km=length_to_km(float(sigma), min_bare_km=0)
        )
        entry["fixed"] = k in fixed
        name = kinds[k] if kinds is not None and 0 <= k < len(kinds) else None
        if name is not None:
            entry["behaviour"] = str(name)
        out[str(k)] = entry
        if entry["n_stuck"]:
            label = f"sigma {entry['sigma_km']:.4g} km"
            if len(sigmas) > 1:
                label += f" (predictor value {k}" + (f", {name!r}" if name else "")
                label += ", fixed)" if entry["fixed"] else ")"
            lines.append(
                f"{label}: {entry['n_stuck']} of {entry['n_water']} water leaves"
                f" ({100 * entry['stuck_area_share']:.3g} % of the water area),"
                f" by level {entry['stuck_by_level']}"
            )
    if lines:
        warnings.warn(
            "Stuck leaves: less than"
            f" {100 * STUCK_LEAVING_MASS:g} % of the mass leaves them in one time"
            " step, so the fish cannot get out of them in one step and, with"
            " Gaussian weights, hardly in several. " + "; ".join(lines) + ". Use a"
            " finer leaf set where the fish moves, or a larger sigma bound"
            " (max_step_km does not help). See pangeo_fish.mixed.stuck_leaves.",
            UserWarning,
            stacklevel=3,
        )
    return out


def _sigma_predictor_values(ds, predictor_index, sigmas, sigma_indices):
    """The predictor value of each fitted sigma (``None``: 0, 1, ... in order)."""
    if predictor_index not in ds or sigma_indices is None:
        return None
    indices = np.asarray(ds[predictor_index].values)
    values = [int(indices[idx[0]]) for idx in sigma_indices if len(idx)]
    return values if len(values) == len(sigmas) else None


def _grid_identity(var):
    """The attributes of a grid coordinate that identify the grid: level, indexing scheme and canonical ellipsoid."""
    attrs = dict(var.attrs)
    out = {k: attrs.get(k) for k in ("level", "indexing_scheme")}
    ellipsoid = attrs.get("ellipsoid")
    if ellipsoid is not None:
        try:
            ellipsoid = canonical_ellipsoid(ellipsoid)
        except (ValueError, TypeError):
            ellipsoid = str(ellipsoid)
    out["ellipsoid"] = ellipsoid
    return out


def _hmm_inputs(ds, variable="pdf"):
    """The names of the variables of ``ds`` that the HMM reads.

    The emission (``variable``), the inputs of the filters (``mask``, ``initial``,
    ``final``, ``predictor_index``) and every variable or coordinate of at most one
    dimension (the time, the cells, their flags): what ``_emission_for_memory``
    loads or reads. Any other map is not used by the fit or the states.
    """
    return [
        name
        for name in ds.variables
        if name == variable
        or (name in _FILTER_INPUTS and name != "time_bnds")
        or ds[name].ndim <= 1
    ]


def _data_fingerprint(ds, **extra):
    """A hash of the content of ``ds`` (and of ``extra``), to tell whether a stored result was computed from it.

    The variables the HMM reads count (see :py:func:`_hmm_inputs`): name, dims, dtype
    and values (floats must be bitwise equal). Another map (a diagnostic
    ``(time, cells)`` variable) is neither read nor hashed, so it stays lazy with
    ``in_memory=False``. A lazy variable is read one chunk along its first
    dimension at a time, never whole; the hash is the same as for the computed
    one. It is made on a canonical form, so that
    the same content hashes the same whether it is in memory or read back from the
    run: times are nanoseconds, and a grid coordinate (``cell_ids``, ``zuniq``)
    counts by its level, indexing scheme and canonical ellipsoid only.
    ``extra``: JSON-safe values.
    """
    digest = hashlib.blake2b(digest_size=20)
    for name in sorted(_hmm_inputs(ds), key=str):
        var = ds[name].variable
        kind = var.dtype.kind
        dtype = np.dtype(f"{kind}8[ns]") if kind in "mM" else var.dtype
        digest.update(repr((str(name), var.dims, var.shape, str(dtype))).encode())
        if kind in "OUST":
            digest.update(repr(var.values.tolist()).encode())
        else:
            # a lazy variable is read one chunk along its first dimension at a
            # time (the bytes are those of the whole array, in C order)
            blocks = var.chunks[0] if var.chunks is not None and var.ndim else (None,)
            start = 0
            for size in blocks:
                part = var
                if size is not None:
                    part = var.isel({var.dims[0]: slice(start, start + size)})
                    start += size
                values = part.values
                if kind in "mM":
                    values = values.astype(dtype)
                digest.update(np.ascontiguousarray(values).tobytes())
        if name in ("cell_ids", "zuniq"):
            digest.update(json.dumps(_grid_identity(var), sort_keys=True).encode())
    digest.update(json.dumps(storage._json_safe(extra), sort_keys=True).encode())
    return digest.hexdigest()


def _fit_settings(*, maximum_speed, sigma_bounds, fixed_sigma, **settings):
    """The settings of an :py:func:`optimize_pdf` call that change the fit, JSON-safe.

    Lengths are floats in km (``maximum_speed`` keeps its own units), the bounds
    are ``{predictor value: [lower, upper]}`` in km per time step.
    """
    if hasattr(maximum_speed, "magnitude"):
        maximum_speed = {
            "magnitude": float(maximum_speed.magnitude),
            "units": str(maximum_speed.units),
        }
    for key, value in settings.items():
        if value is not None and not isinstance(
            value, (bool, int, float, str, list, dict)
        ):
            settings[key] = float(value)  # numpy scalars, lengths in km
    settings["maximum_speed"] = maximum_speed
    settings["sigma_bounds"] = (
        None
        if sigma_bounds is None
        else {str(i): [float(lo), float(hi)] for i, (lo, hi) in sigma_bounds.items()}
    )
    settings["fixed_sigma"] = {str(i): float(v) for i, v in fixed_sigma.items()}
    return storage._json_safe(settings)


def _stored_parameters_for(target_root, storage_options, settings):
    """The parameters stored in the run if they were fitted with ``settings``, else ``None``.

    Raises :py:class:`pangeo_fish.runstore.RunExistsError` if they were fitted
    with other settings. Parameters stored without settings give ``None``.
    """
    stored = runstore.read_run_attrs(target_root, storage_options=storage_options).get(
        runstore.PARAMETERS_ATTR
    )
    if not isinstance(stored, dict) or "settings" not in stored:
        return None
    if "input_data" not in stored["settings"]:
        return None  # fitted from data that cannot be compared: fit (as without reuse)
    if runstore._same_json(stored["settings"], settings):
        return stored
    changed = sorted(
        k
        for k in set(stored["settings"]) | set(settings)
        if not runstore._same_json(stored["settings"].get(k), settings.get(k))
    )
    changed = ["input data" if k == "input_data" else k for k in changed]
    raise runstore.RunExistsError(
        f"{target_root} already has parameters fitted with other settings or"
        f" input data ({changed}): fitting again would give others. To fit again, delete the"
        " parameters and what depends on them with"
        ' pangeo_fish.runstore.delete_from_step(target_root, "parameters") (in a'
        ' notebook: runstore.prepare_run(target_root, redo_from="parameters") in the'
        " first cells); or write to a new run (another experiment id)."
    )


def _stored_without_settings(target_root, storage_options):
    """The parameters of the run if they are stored without ``settings`` (an earlier version), else ``None``."""
    stored = runstore.read_run_attrs(target_root, storage_options=storage_options).get(
        runstore.PARAMETERS_ATTR
    )
    return stored if isinstance(stored, dict) and "settings" not in stored else None


_DICT_LITERAL = re.compile(r"\{[^{}]*\}")


def _sorted_dict_literals(value):
    """``value`` with the dict literals inside its strings written with sorted keys.

    ``str`` of the ellipsoid (a dict that xdggs builds with its keys in a varying
    order) is part of the ``predictor_factory`` entry of the parameters: two fits
    of the same data would not compare equal otherwise.
    """
    if isinstance(value, str):

        def fix(match):
            try:
                found = ast.literal_eval(match.group(0))
            except (ValueError, SyntaxError):
                return match.group(0)
            if not isinstance(found, dict):
                return match.group(0)
            return str(dict(sorted(found.items(), key=lambda item: str(item[0]))))

        return _DICT_LITERAL.sub(fix, value)
    if isinstance(value, dict):
        return {k: _sorted_dict_literals(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sorted_dict_literals(v) for v in value]
    return value


def _same_fit(stored, params):
    """Whether two parameter dictionaries hold the same fit (key order of embedded dicts aside)."""
    return runstore._same_json(
        _sorted_dict_literals(storage._json_safe(stored)),
        _sorted_dict_literals(storage._json_safe(params)),
    )


def optimize_pdf(
    *,
    ds: xr.Dataset,
    adjustment_factor: float,
    truncate: float | None,
    maximum_speed: pint.Quantity,
    tolerance: float,
    earth_radius: pint.Quantity | None = None,
    sigma_min: float | pint.Quantity = DEFAULT_SIGMA_MIN_KM,
    dims: list[str] = ["cells"],
    conv_method: str = "FFTConv",
    ellipsoid: str = None,
    final: bool = False,
    single_behav: bool | None = None,
    multivariate: bool | None = None,
    multivariate_maxfev: int | None = None,
    multivariate_xtol: float | None = None,
    multivariate_ftol: float = 1e-4,
    save_parameters=False,
    storage_options: dict = None,
    target_root=".",
    normalization: str = "full_disc",
    land_barrier: bool = False,
    projection: str = "conservative",
    device: str | torch.device = "cpu",
    land_handling: str = "lattice",
    shortest_path: str = "scipy",
    max_step_km: float | pint.Quantity | None = None,
    kernel_cache_size: int | None = None,
    csr_backend: str | None = None,
    reuse: bool = True,
    in_memory: bool = True,
    chunk_memory_limit: int | str = DEFAULT_CHUNK_MEMORY_LIMIT,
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
    tolerance : float or pint.Quantity
        Tolerance of the search for sigma, in km (a ``pint`` length is accepted).
        The tolerance of the versions that searched sigma in radians
        (``1e-6`` rad) is about 0.0064 km.
    earth_radius : pint.Quantity, optional
        Ignored (a ``FutureWarning`` is emitted): sigma is a distance in km and
        the search needs no radius.
    sigma_min : float or pint.Quantity, default: 0.6371
        Lower bound of the search for sigma, in km (a ``pint`` length is
        accepted). The default is ``1e-4`` rad, the lower bound of the versions
        that searched sigma in radians, on the authalic sphere of WGS84. Below it
        no movement can be resolved at the grid levels used for tags.
    dims : list of str, default: ["cells"]
        The list of the dimensions. Either ``["x", "y"]`` or ``["cells"]``
    conv_method : str, default "FFTConv"
        Define the convolution used by the predictor. It can be:
        -"LargeHealpixConv"=>"UpDownGaussian1DHealpix": convolution method based on working on upper cell size (Up) before going back to lower (Down); legacy conversion of sigma to radians,
        -"FFTConv"=>"FFTGaussian1DHealpix": Default, very fast, multiplies in fft space then comes back to real space; legacy conversion of sigma to radians,
        -"HealpixAnalyseConv"=>"GaussianHealpixAnalyse": sparse operator from healpix-analyse (WGS84 only); sigma goes to the library in metres,
        -"HealpixAnalyseLargeConv"=>"LargeGaussianHealpixAnalyse": large sigma, LargeConv.from_gaussian (WGS84 only); sigma goes to the library in metres,
        -"HealpixAnalyseMixedConv"=>"GaussianMixedHealpixAnalyse": mixed-level grid (a ``zuniq`` coordinate on ``cells``), CPU only, mass conserving; the only method for such a grid; sigma goes to the library in metres,

    normalization : {"full_disc", "source"}, default "full_disc"
        Only for conv_method="HealpixAnalyseConv".
    land_barrier : bool, default False
        Only for conv_method="HealpixAnalyseConv": the non-ocean cells of ``mask``
        are passed as blocked cells.
    projection : {"conservative", "average"}, default "conservative"
        Only for conv_method="FFTConv".
    land_handling : {"lattice", "none"}, default "lattice"
        Only for conv_method="HealpixAnalyseMixedConv" (a dataset with a ``zuniq``
        coordinate): see :py:class:`pangeo_fish.hmm.mixed.MixedWaterKernels`.
    shortest_path : {"scipy", "builtin"}, default "scipy"
        Only for conv_method="HealpixAnalyseMixedConv".
    max_step_km : float or pint.Quantity, optional
        Only for conv_method="HealpixAnalyseMixedConv": hard cap on the kernel
        radius per time step. The upper bound of every sigma is lowered to it.
        It does not keep a small sigma from leaving the coarse water leaves
        stuck (see the diagnostic ``params["stuck_leaves"]`` below).
    kernel_cache_size : int, optional
        Only for conv_method="HealpixAnalyseMixedConv": number of sigmas whose
        operators are kept. Default: the number of distinct sigmas, at least 3.
    csr_backend : {None, "torch", "scipy", "gather"}, optional
        Only for conv_method="HealpixAnalyseMixedConv": how the movement operators
        are applied (CSR matrix built once per operator, or the old gather).
        Default: scipy (one thread, safe everywhere); torch is faster but see
        docs/choosing-conv-method.md for the OpenMP caveat.
    device : str or torch.device, default "cpu"
        Device that runs the convolution, e.g. ``"cuda"`` for a GPU (this needs
        the CUDA build of PyTorch). Only the PyTorch methods can use a GPU:
        ``"FFTConv"``, ``"LargeHealpixConv"`` and ``"HealpixAnalyseLargeConv"``.
        ``"HealpixAnalyseConv"`` runs on the CPU only and
        raises a ValueError for another device. The predictions are returned as
        numpy arrays on the CPU whatever the device.
    final : bool, default: False
        If True, optimize sigma by matching the predicted final state to the
        observed final position (``score_final_pos``) instead of the standard
        forward log-likelihood. The upper bound of sigma is then 63.71 km per
        time step (0.01 rad). Not currently supported together with
        multi-sigma optimization (``predictor_index`` in ``ds``).
    single_behav : bool, optional
        Only used by the independent fit (see ``multivariate``). If True (the
        value when None), one sigma per predictor value, optimized on the summed
        score of its segments. If False, one sigma per continuous segment, which
        requires the segments to be numbered ``0..K-1`` in time order in
        ``predictor_index`` (otherwise a ``ValueError`` is raised). Passing
        ``single_behav`` (True or False) without ``multivariate`` asks for the
        independent fit.
    multivariate : bool, optional
        Used whenever ``predictor_index`` is in ``ds``. If None (default) and
        ``single_behav`` is also None, the sigmas are optimized jointly (when
        several are fitted). If None and ``single_behav`` is given, the
        independent fit is used. If True, optimize all sigmas jointly with
        scipy.optimize.minimize on the whole sequence (one sigma per predictor
        value) and ignore single_behav. If False, use the independent fit
        selected by single_behav.
        The joint search maximizes the likelihood of the whole track. It is never
        worse than one sigma when the single-sigma optimum lies inside the bounds
        of every behaviour (``sigma_bounds``), because it starts from that
        optimum. It costs more evaluations: about 130 for two sigmas, 300 or more
        for three to five.
        The independent fit fits each segment on its own: a segment starts from
        the observed pdf at its first step and is scored up to the first step of
        the next segment. It is exact when the pdf of the first step of each later
        segment is non-zero on one cell only (inside the mask) and that cell can be
        reached, for example a GPS fix on one cell: the likelihood then
        factorizes over the segments, the independent optimum equals the joint
        optimum, and it needs fewer evaluations. It is a good approximation when
        the known position is much narrower than the movement sigma of the
        neighbouring segments. An acoustic detection usually covers several cells,
        so it is not an exact case. Otherwise it is an approximation (each segment
        forgets the track before it) and can be worse than one sigma.
        In multi-sigma mode, ``ds.attrs["sigma_bounds"]`` gives the movement of
        each predictor value; every predictor value in the data needs an entry. Two
        forms are read: the plain one that the run store keeps and
        :py:func:`pangeo_fish.segments.stamp_segments` sets,
        ``{"0": {"max_speed_km_per_day": 60.0}, "1": {"fixed_sigma_km_per_day": 2.0}}``
        (keys may be strings), where the maximum speed is multiplied by
        ``adjustment_factor`` like ``maximum_speed`` and a fixed sigma is not searched:
        it is a diffusion scale like ``sigma_km_per_day`` of the parameters, so the
        sigma of a time step is ``x * sqrt(step / 1 day)`` (km, recorded in
        ``params["fixed_sigma"]``; a fixed sigma above ``max_step_km`` is an error on
        mixed grids); and the
        one of :py:func:`stamp_parameter_indices_from_mask`, a maximum speed per value
        as ``pint`` quantities. A bound below ``sigma_min`` is an error naming the
        behaviour (``ds.attrs["predictor_kinds"]``). The dataset returned has the
        plain form.
        Without it, every behaviour is searched between ``sigma_min`` and the bound
        derived from ``maximum_speed``.
        The sigmas are numbered by ``predictor_index``, whose values must be
        exactly ``0, 1, ..., K-1`` (see :py:func:`stamp_parameter_indices_from_mask`);
        otherwise a ``ValueError`` is raised. With ``single_behav=False`` each
        continuous segment gets its own sigma, so the segments must be numbered
        ``0, 1, ..., K-1`` in time order: the filter, ``compute_states`` and the
        Viterbi decoder select the sigma by the value of ``predictor_index``, not
        by the segment. Any other layout raises a ``ValueError``.
    multivariate_maxfev : int, optional
        Only with ``multivariate=True``. Maximum number of evaluations of the
        joint log-likelihood (each one runs the filter over the whole sequence).
        Defaults to 200 per sigma: starting every sigma from the single-sigma
        optimum, a 36-step track needed about 130 evaluations for two sigmas and
        300 or more for three to five. When the optimiser stops for another reason
        than its tolerance, a
        :py:class:`~pangeo_fish.hmm.optimize.scipy.OptimizationNotConvergedWarning`
        is emitted and ``params["optimizer"]["success"]`` is False.
    multivariate_xtol : float, optional
        Only with ``multivariate=True``. Tolerance of the line searches on the
        sigmas (absolute, in km, or a ``pint`` length). It does not decide when the
        search stops. Defaults to ``tolerance``.
    multivariate_ftol : float, default: 1e-4
        Only with ``multivariate=True``. The search stops when the objective
        changes by less than this relative amount between two iterations: this
        is the convergence criterion (``1e-4`` of a log-likelihood of a few
        hundred is a few hundredths).
    in_memory : bool, default: True
        Whether the emission is loaded in memory (the default). With False, the
        ``pdf`` of ``ds`` stays lazy (open the combined emission of the run with
        :py:func:`pangeo_fish.runstore.open_step`) and every evaluation of the
        sigma search reads it one chunk along time at a time, keeping only the
        previous state and the normalizations; nothing is written. Use it when
        the emission does not fit in memory: one chunk along time, with all the
        cells, has to (see ``chunk_memory_limit``). The score and the sigma are
        the same as in memory; each evaluation reads the emission again, so it is
        slower when the data is remote. The inputs of the filter (``mask``,
        ``initial``, ``predictor_index``, ``final``) and the variables and
        coordinates of at most one dimension are loaded; any other map stays lazy. The dataset returned keeps
        ``pdf`` lazy.
    chunk_memory_limit : int or str, default: "2GiB"
        Only with ``in_memory=False``: the largest chunk along time of ``pdf``
        allowed (bytes, or a string like ``"500MiB"``). A larger chunk raises a
        ``ValueError`` that says how many time steps fit, before the search
        starts.
    save_parameters : bool, default: False
        Whether to store the results as the ``parameters`` attribute of the run
    reuse : bool, default: True
        With ``save_parameters=True``: if the run already has ``parameters``
        recorded with the same call settings and the same input data
        (``params["settings"]``: the bounds, tolerance, speed, convolution and fit
        options, and ``input_data``, a hash of the variables of ``ds`` the fit
        reads: likelihoods, initial and final positions, mask, predictor index,
        time axis and grid; floats must be bitwise equal, another map is not
        hashed),
        the fit is skipped and the stored parameters are returned (running a
        notebook again with unchanged settings and data). Stored with other
        settings or other data, the call raises
        :py:class:`pangeo_fish.runstore.RunExistsError` before fitting (use
        ``runstore.prepare_run(target_root, redo_from="parameters")`` to fit
        again). Parameters stored without settings (an earlier version) are
        neither reused nor refused here: the fit runs, the same result is accepted
        (nothing is written) and another one refused with
        :py:class:`~pangeo_fish.runstore.RunExistsError`.
        ``reuse=False`` always fits.
        With ``in_memory=False`` the hash is made one chunk along time at a time:
        the emission is never loaded whole.
    target_root : str, default: "."
        The run (see :py:mod:`pangeo_fish.runstore`)
        Only used if ``save_parameters=True``
    storage_options : dict, optional
        Dictionary containing storage options for connecting to the S3 bucket.
        Only used if ``save_parameters=True`` and that the saving is done on a S3 bucket.

    Returns
    -------
    params : dict
        A dictionary containing the optimization results (mainly, the sigma value of the Brownian movement model).
        ``sigma`` is a list of distances in km per time step, with
        ``sigma_units`` (``"km"``), ``time_step_seconds`` (the interval of the
        ``time`` coordinate of ``ds``) and ``sigma_km_per_day`` (``sigma *
        sqrt(1 day / time step)``, a speed that does not depend on the time step).
        With ``multivariate=True``, the entry ``"optimizer"`` holds ``success``
        (whether the optimiser reached its tolerance), ``nfev`` and ``message``.
        On a mixed-level grid, ``"stuck_leaves"`` has one entry per sigma
        (predictor value as a string; fitted and fixed sigmas): the water leaves
        that the operator of that sigma leaves in place, i.e. from which less
        than ``pangeo_fish.mixed.STUCK_LEAVING_MASS`` (1 %) of the mass leaves in
        one step: ``n_stuck`` and ``n_water``, ``stuck_by_level``,
        ``stuck_area_share`` (of the water area), ``max_stuck_level``, ``fixed``.
        A warning lists them. A sigma that is small compared to the coarse water
        leaves leaves them stuck; the search range is not changed. The remedy is
        a finer leaf set where the fish moves, or a larger sigma bound;
        ``max_step_km`` does not help (see
        :py:func:`pangeo_fish.mixed.stuck_leaves`, which checks a sigma before
        the fit).
    """
    predictor_index = "predictor_index"

    # before loading the emission: a wrong device should fail at once
    _check_device(device, conv_method)
    _check_grid_matches_method(ds, conv_method)
    mixed = conv_method == "HealpixAnalyseMixedConv"
    if mixed:
        # the other methods have their own default; this one conserves the mass
        normalization = "source"

    if earth_radius is not None:
        warnings.warn(
            "earth_radius is ignored: sigma is in km and needs no radius; the "
            "conversion to angles uses the authalic radius of the grid ellipsoid.",
            FutureWarning,
            stacklevel=2,
        )
    tolerance_km = length_to_km(tolerance, "tolerance", min_bare_km=0)
    sigma_min_km = length_to_km(sigma_min, "sigma_min")

    if final and predictor_index in ds:
        raise NotImplementedError(
            f"final=True is not yet supported together with multi-sigma "
            f"optimization (dataset contains '{predictor_index}'). Use one or the other."
        )

    ds = _emission_for_memory(ds, in_memory, chunk_memory_limit)
    # the bounds of the time steps are not part of the HMM: set aside, put back at the end
    time_bnds = ds["time_bnds"] if "time_bnds" in ds.variables else None
    was_coord = time_bnds is not None and "time_bnds" in ds.coords
    ds = ds.drop_vars("time_bnds", errors="ignore")
    _check_emission_mass(ds)
    # a single value (even one that is not 0) is one sigma, as before
    several_sigmas = (
        predictor_index in ds and np.unique(ds[predictor_index].values).size > 1
    )
    if multivariate is None:
        # the joint search is the default for several sigmas; an explicit
        # single_behav asks for the independent fit
        multivariate = several_sigmas and single_behav is None
    if single_behav is None:
        single_behav = True
    if several_sigmas:
        logger.info(
            "Fitting several sigmas with the %s.",
            (
                "joint search over the whole track"
                if multivariate
                else "independent fit per "
                + ("behaviour" if single_behav else "segment")
            ),
        )
        _check_predictor_index(
            ds[predictor_index].values,
            segments=not multivariate and not single_behav,
        )

    if "cells" not in ds.dims:
        raise ValueError("dims must be ['cells'], ['x','y'] is not used anymore")
    if mixed:
        # no to_healpix, no ds.dggs: the leaves are described by zuniq
        if ellipsoid is None:
            ellipsoid = zuniq_ellipsoid(ds)
    else:
        ds = to_healpix(ds)
        if ellipsoid is None:
            info = getattr(ds.dggs, "grid_info", None)
            ellipsoid = getattr(info, "ellipsoid", None) or ds["cell_ids"].attrs.get(
                "ellipsoid"
            )

    max_sigma = _get_max_sigma(ds, adjustment_factor, maximum_speed)
    if final:
        max_sigma = _FINAL_MAX_SIGMA_KM
    cap_km = None
    if mixed and max_step_km is not None:
        # a sigma wider than the kernel radius is refused by the kernels: the
        # search must not try it (a sigma_min equal to the radius is refused
        # too, unlike the plain upper bound below, where equal bounds are searched)
        cap_km = float(length_to_km(max_step_km, "max_step_km", min_bare_km=0))
        if sigma_min_km >= cap_km:
            raise ValueError(
                f"sigma_min={float(sigma_min_km):g} km is not below max_step_km="
                f"{cap_km:g} km: there is no sigma to search. Raise max_step_km."
            )
        max_sigma = min(max_sigma, cap_km)
    sigma_bounds_dict = None
    fixed_sigma = {}
    if "predictor_index" in ds:
        speed_bounds_dict = ds.attrs.get("sigma_bounds", None)
        if speed_bounds_dict is None:
            # no per-behaviour bounds: every behaviour uses (sigma_min, max_sigma),
            # derived from ``maximum_speed`` like the single-sigma case
            pass
        else:
            sigma_bounds_dict = {}
            kinds = ds.attrs.get("predictor_kinds")
            for i, entry in _read_movement_limits(speed_bounds_dict).items():
                name = f" {kinds[i]!r}" if kinds is not None and i < len(kinds) else ""
                if "fixed_sigma_km_per_day" in entry:
                    # a diffusion scale: the sigma of a step is x * sqrt(step / 1 day)
                    per_step = entry["fixed_sigma_km_per_day"] * float(
                        np.sqrt(_time_step_seconds(ds) / 86400.0)
                    )
                    if cap_km is not None and per_step > cap_km:
                        raise ValueError(
                            f"The behaviour{name} (predictor value {i}) has a fixed"
                            f" sigma of {per_step:g} km per time step, above"
                            f" max_step_km={cap_km:g} km: the kernels would refuse it."
                            " Raise max_step_km or lower the fixed sigma."
                        )
                    fixed_sigma[i] = per_step
                    sigma_bounds_dict[i] = (sigma_min_km, max(per_step, sigma_min_km))
                    continue
                max_sigma_i = _get_max_sigma(ds, adjustment_factor, entry["speed"])
                if cap_km is not None:
                    max_sigma_i = min(max_sigma_i, cap_km)
                if max_sigma_i < sigma_min_km:
                    raise ValueError(
                        f"The behaviour{name} (predictor value {i}) has an upper bound of "
                        f"sigma of {max_sigma_i:g} km (its maximum speed, times the time "
                        f"step and adjustment_factor={adjustment_factor:g}), below the lower "
                        f"bound sigma_min={float(sigma_min_km):g} km: no sigma can be searched. "
                        "Raise its maximum speed or lower sigma_min."
                    )
                sigma_bounds_dict[i] = (sigma_min_km, max_sigma_i)

    if sigma_bounds_dict is None and not final and sigma_min_km > max_sigma:
        raise ValueError(
            f"The upper bound of sigma is {max_sigma:g} km (maximum_speed="
            f"{maximum_speed:~P}, times the time step of {_time_step_seconds(ds):g} s"
            f" and adjustment_factor={adjustment_factor:g}), below the lower "
            f"bound sigma_min={float(sigma_min_km):g} km: no sigma can be searched. "
            "Raise maximum_speed or lower sigma_min."
        )

    settings = _fit_settings(
        input_data=_data_fingerprint(ds),
        adjustment_factor=adjustment_factor,
        truncate=truncate,
        maximum_speed=maximum_speed,
        tolerance_km=tolerance_km,
        sigma_min_km=sigma_min_km,
        dims=dims,
        conv_method=conv_method,
        ellipsoid=None if ellipsoid is None else canonical_ellipsoid(ellipsoid),
        final=final,
        single_behav=single_behav,
        multivariate=multivariate,
        multivariate_maxfev=multivariate_maxfev,
        # only the joint search reads it (a value that is not used is not checked)
        multivariate_xtol=(
            None
            if multivariate_xtol is None
            or final
            or not (multivariate and predictor_index in ds)
            else length_to_km(multivariate_xtol, "multivariate_xtol", min_bare_km=0)
        ),
        multivariate_ftol=multivariate_ftol,
        normalization=normalization,
        land_barrier=land_barrier,
        projection=projection,
        land_handling=land_handling,
        shortest_path=shortest_path,
        max_step_km=cap_km,
        max_sigma=max_sigma,
        sigma_bounds=sigma_bounds_dict,
        fixed_sigma=fixed_sigma,
        several_sigmas=several_sigmas,
    )
    stored_params = None
    if reuse and save_parameters:
        stored_params = _stored_parameters_for(target_root, storage_options, settings)

    if stored_params is None:
        # The largest sigma the optimiser can try bounds the convolution kernel.
        largest_sigma = max(
            [max_sigma]
            + [upper for _, upper in (sigma_bounds_dict or {}).values()]
            + list(fixed_sigma.values())
        )
        if kernel_cache_size is None:
            n_sigmas = (
                np.unique(ds[predictor_index].values).size if several_sigmas else 1
            )
            # the joint search changes one sigma at a time: an evaluation needs the
            # K sigmas in use and the trial one, else the LRU drops one still needed
            kernel_cache_size = max(3, int(n_sigmas) + (1 if multivariate else 0))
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
            device=device,
            land_handling=land_handling,
            shortest_path=shortest_path,
            max_step_km=max_step_km,
            kernel_cache_size=kernel_cache_size,
            csr_backend=csr_backend,
        )
        if mixed:
            if several_sigmas and max_step_km is None:
                logger.info(
                    "Mixed-level grid: every new sigma is a kernel build over the whole"
                    " leaf set (kept in a cache of %d sigma(s)).",
                    kernel_cache_size,
                )

        estimator = EagerEstimator(
            sigma=None,
            predictor_factory=predictor_factory,
            spatial_dims=["cells"] if mixed else None,
        )
        # ds.attrs["max_sigma"] = max_sigma  # limitation of the helper

        optimizer = EagerBoundsSearch(
            estimator,
            (sigma_min_km, max_sigma),
            optimizer_kwargs={"disp": 3, "xtol": tolerance_km},
            sigma_bounds=sigma_bounds_dict,
            **({"fixed_sigma": fixed_sigma} if fixed_sigma else {}),
        )

        sigma_indices = None
        search_tolerance = tolerance_km
        if final:
            optimized = optimizer.fit_final_pos(ds)
        elif multivariate and predictor_index in ds:
            if multivariate_xtol is not None:
                search_tolerance = length_to_km(
                    multivariate_xtol, "multivariate_xtol", min_bare_km=0
                )
            optimized, sigma_indices = optimizer.fit_multivariate_parameter(
                ds,
                predictor_index,
                maxfev=multivariate_maxfev,
                xtol=search_tolerance,
                ftol=multivariate_ftol,
            )
        elif predictor_index in ds:
            optimized, sigma_indices = optimizer.fit_multiple_single_parameters(
                ds, predictor_index, single_behav=single_behav
            )
        else:
            optimized = optimizer.fit_single_parameter(ds)

        params = optimized.to_dict()  # type: dict
        params = _update_params_dict(factory=predictor_factory, params=params)
        params.update(unit_keys(params["sigma"], _time_step_seconds(ds)))
        if multivariate and predictor_index in ds:
            result = optimizer.multivariate_result
            params["optimizer"] = {
                "success": bool(result.success),
                "nfev": int(result.nfev),
                "message": str(result.message),
            }
        params.update(_get_package_versions())
        if mixed:
            leaves = _factory_kernels(predictor_factory).leaf_set
            params["healpix_analyse"] = _healpix_analyse_source()
            params["leaf_set"] = {
                "n_leaves": len(leaves),
                "n_blocked": int(leaves.blocked.sum()),
            }
            params["stuck_leaves"] = _stuck_leaves_by_sigma(
                _factory_kernels(predictor_factory),
                params["sigma"],
                fixed=fixed_sigma,
                kinds=ds.attrs.get("predictor_kinds"),
                values=_sigma_predictor_values(
                    ds, predictor_index, params["sigma"], sigma_indices
                ),
            )
        if not final:
            values = _sigma_predictor_values(
                ds, predictor_index, params["sigma"], sigma_indices
            )
            if values is None:
                values = list(range(len(params["sigma"])))
            free = [k for k, value in enumerate(values) if value not in fixed_sigma]
            bounds = sigma_bounds_dict or {}
            _warn_sigma_at_upper_bound(
                [params["sigma"][k] for k in free],
                [bounds.get(values[k], (None, max_sigma))[1] for k in free],
                search_tolerance,
                labels=(
                    None
                    if len(params["sigma"]) == 1
                    else [f"sigma of predictor value {values[k]}" for k in free]
                ),
            )
    else:
        params = stored_params
        sigma_indices = stored_params.get("sigma_indices")

    ds = _with_plain_limits(ds)
    ds = ds.assign_attrs(
        ds.attrs
        | {
            "max_sigma": max_sigma,
            "sigma": params["sigma"],
            "sigma_units": SIGMA_UNITS,
            "predictor_factory": params["predictor_factory"],
        }
    )

    if time_bnds is not None:
        ds = (
            ds.assign_coords(time_bnds=time_bnds)
            if was_coord
            else ds.assign(time_bnds=time_bnds)
        )

    # adds sigma time indices in `params` in case of multi-sigma minimization
    if stored_params is not None:
        return params, ds  # the stored parameters: nothing to save

    if predictor_index in ds:
        params["sigma_indices"] = sigma_indices
        if fixed_sigma:
            # the sigmas that were held fixed (km per time step, by predictor value)
            params["fixed_sigma"] = {str(i): float(v) for i, v in fixed_sigma.items()}
    if save_parameters:
        stored = _stored_without_settings(target_root, storage_options)
        if stored is not None:
            # parameters fitted by an earlier version (no settings): the same result
            # is accepted as it is (nothing written), another one refused
            if not _same_fit(stored, params):
                _save_parameters(params, target_root, storage_options)  # refuses
            return params, ds
    params["settings"] = settings

    if save_parameters:
        _save_parameters(params, target_root, storage_options)
    return params, ds


def _read_movement_limits(limits):
    """The movement limits of the behaviours, from ``attrs["sigma_bounds"]``.

    Two forms are read. The plain form, which the run store keeps (keys may be
    strings after a round trip, values are numbers with their units in the name)::

        {"0": {"max_speed_km_per_day": 60.0}, "1": {"fixed_sigma_km_per_day": 2.0}}

    and the form of :py:func:`stamp_parameter_indices_from_mask`,
    ``{predictor value: (minimum speed, maximum speed)}`` with ``pint`` speeds.

    Returns ``{int predictor value: entry}`` where the entry is either
    ``{"fixed_sigma_km_per_day": float}`` or ``{"speed": pint speed}`` (the maximum
    speed).
    """
    out = {}
    for key, value in dict(limits).items():
        i = int(key)
        if isinstance(value, Mapping):
            known = {"max_speed_km_per_day", "fixed_sigma_km_per_day"}
            unknown = set(value) - known
            if unknown or not value or len(value) > 1:
                raise ValueError(
                    f"sigma_bounds[{key!r}] must hold exactly one of {sorted(known)},"
                    f" got {dict(value)}."
                )
            if "fixed_sigma_km_per_day" in value:
                fixed = float(value["fixed_sigma_km_per_day"])
                if not fixed > 0:
                    raise ValueError(
                        f"sigma_bounds[{key!r}]: fixed_sigma_km_per_day must be > 0."
                    )
                out[i] = {"fixed_sigma_km_per_day": fixed}
            else:
                speed = float(value["max_speed_km_per_day"])
                if not speed > 0:
                    raise ValueError(
                        f"sigma_bounds[{key!r}]: max_speed_km_per_day must be > 0."
                    )
                out[i] = {"speed": ureg.Quantity(speed, "km / day")}
        else:
            out[i] = {"speed": value[1]}
    return out


def _with_plain_limits(ds):
    """``ds`` with ``attrs["sigma_bounds"]`` in the plain form the run store keeps.

    ``pint`` speeds in the attributes cannot be stored: a step carrying them
    could not be written (the states were silently not saved). Only the per-kind
    shapes read by :py:func:`_read_movement_limits` are converted; any other shape of
    ``sigma_bounds`` is left as it is.
    """
    limits = ds.attrs.get("sigma_bounds")
    if not isinstance(limits, Mapping):
        return ds
    try:
        plain = {}
        for i, entry in _read_movement_limits(limits).items():
            if "fixed_sigma_km_per_day" in entry:
                plain[str(i)] = {
                    "fixed_sigma_km_per_day": entry["fixed_sigma_km_per_day"]
                }
            else:
                speed = entry["speed"].to("km / day").magnitude
                plain[str(i)] = {"max_speed_km_per_day": float(speed)}
    except (
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        AttributeError,
        pint.PintError,
    ):
        return ds
    return ds.assign_attrs(sigma_bounds=plain)


def _check_predictor_index(values, *, n_sigma=None, segments=False):
    """Check that ``predictor_index`` selects the sigmas as the filter expects.

    The filter, ``compute_states`` and the Viterbi decoder pick the sigma of a
    time step by *position*: the value of ``predictor_index`` is the index into
    the list of sigmas.

    Parameters
    ----------
    values : array-like of int
        The ``predictor_index`` of the emission, one value per time step.
    n_sigma : int, optional
        The number of sigmas of the parameters (when they exist already). If
        None (before a fit), the number of sigmas is the number of distinct values.
    segments : bool, default: False
        The sigmas are fitted per continuous segment (``single_behav=False``):
        the segments must then be numbered ``0, 1, ...`` in time order.

    Raises
    ------
    ValueError
        If the values are not exactly ``0, 1, ..., K-1``, or, with ``segments``,
        if the continuous segments are not numbered ``0, 1, ..., K-1`` in time order.
    """
    values = np.asarray(values)
    if values.ndim != 1 or values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError("predictor_index must be a non-empty 1-D array of integers.")
    if not np.all(values == np.round(values)):
        raise ValueError(
            f"predictor_index must hold integers, got {np.unique(values).tolist()}."
        )

    def check_segments():
        found = [int(values[start]) for start, _ in detect_segments(values)]
        if found != list(range(len(found))):
            raise ValueError(
                "With single_behav=False one sigma is fitted per continuous segment, "
                "but the filter, compute_states and the Viterbi decoder select the "
                "sigma by the value of predictor_index. The segments must therefore "
                "be numbered 0, 1, ..., K-1 in time order in predictor_index; the "
                f"{len(found)} segments of this sequence carry the values {found}. "
                "Number the segments 0..K-1 in predictor_index (one value per "
                "segment), or use single_behav=True (one sigma per value) or "
                "multivariate=True."
            )

    if segments and n_sigma is not None:
        check_segments()
    unique = np.unique(values).astype(int).tolist()
    n_expected = len(unique) if n_sigma is None else n_sigma
    if unique != list(range(n_expected)):
        if n_sigma is not None:
            raise ValueError(
                f"The number of sigmas ({n_sigma}) does not match the values of "
                f"predictor_index: it must hold exactly the integers 0..{n_sigma - 1}"
                f" (the value selects the sigma by position), found {unique}."
            )
        gaps = unique != list(range(min(unique), min(unique) + len(unique)))
        hint = (
            " The values have gaps: renumber them 0..K-1 (the keys of `sigma_bounds`"
            " follow the same numbering)."
            if gaps
            else " Renumber them from 0, for example with `predictor_index -"
            " predictor_index.min()` (the keys of `sigma_bounds` follow the same"
            " numbering)."
        )
        raise ValueError(
            f"predictor_index must hold exactly the integers 0..{n_expected - 1}, "
            "each used at least once: the value selects the sigma by position. "
            f"Found {unique}." + hint
        )
    if segments:
        check_segments()


def _save_parameters(params, target_root, storage_options=None):
    """Store ``params`` as the ``parameters`` attribute of the run; warn on failure."""
    try:
        runstore.write_parameters(target_root, params, storage_options=storage_options)
    except runstore.RunStoreError:
        raise
    except Exception as error:
        warnings.warn(
            f'An error occurred when saving the parameters to "{target_root}": {error}',
            RuntimeWarning,
        )


def _load_emission(
    ds,
    target_root,
    storage_options,
    chunks,
    *,
    in_memory=True,
    chunk_memory_limit=DEFAULT_CHUNK_MEMORY_LIMIT,
):
    """Load and compute the emission dataset.

    With ``in_memory=False`` the ``pdf`` stays lazy (see ``_emission_for_memory``).

    Parameters
    ----------
    ds : xarray.Dataset or None
        Already-loaded emission dataset. If provided, it is used instead of
        reloading the combined emission of the run.
    target_root : str or None
        The run (``pdf_combined``; ``combined.zarr`` for runs of earlier versions).
        Required if ``ds`` is None.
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
        emission = runstore.open_step(
            target_root, "combined", storage_options=storage_options, chunks=chunks
        )
        if emission is None:
            raise FileNotFoundError(
                f"{target_root} has no combined emission (pdf_combined)"
            )
    else:
        emission = ds

    # the bounds of the time steps are not part of the HMM (they are datetimes)
    emission = _emission_for_memory(
        emission.drop_vars("time_bnds", errors="ignore"), in_memory, chunk_memory_limit
    )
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


def _build_estimator(
    emission,
    target_root,
    storage_options,
    ellipsoid=None,
    device: str | torch.device = "cpu",
):
    """Build the ``EagerEstimator`` from the parameters of the run and the emission.

    Converts the emission to HEALPix if needed, makes sure the
    ``predictor_index`` entry is present for multi-sigma estimators, and
    creates the predictor factory.

    Parameters
    ----------
    emission : xarray.Dataset
        Computed emission dataset (as returned by ``_load_emission``).
    target_root : str
        The run (its ``parameters`` attribute; ``parameters.json`` for runs of earlier versions).
    storage_options : dict or None
        Additional information to open the run.
    ellipsoid : optional
        Ellipsoid used by the HEALPix grid. Inferred from the emission if None.
    device : str or torch.device, default "cpu"
        Device that runs the convolution. A ``device`` recorded in the parameters
        of the run is not used: it describes the machine of the optimization.

    Returns
    -------
    estimator : EagerEstimator
        The estimator, ready for ``predict_proba`` and ``decode``.
    emission : xarray.Dataset
        The emission dataset, converted to HEALPix and with ``predictor_index``
        ensured when several sigma values are used.
    params : dict
        The parameters of the run.

    Raises
    ------
    ValueError
        If ``predictor_index`` is missing and cannot be restored from ``params``.
    RuntimeError
        If the predictor class is not recognized.
    """
    predictor_index = "predictor_index"
    mixed = _is_mixed_grid(emission)

    params = runstore.read_parameters(target_root, storage_options=storage_options)

    if not isinstance(params.get("predictor_factory"), dict):
        raise ValueError(
            f"the parameters of {target_root} have no predictor_factory entry; write"
            " them with create_parameters."
        )
    factory_class = str(params["predictor_factory"].get("class"))
    saved_mixed = "GaussianMixedHealpixAnalyse" in factory_class
    if mixed != saved_mixed:
        raise ValueError(
            f"the emission is {'' if mixed else 'not '}on a mixed-level grid (a zuniq"
            f" coordinate) but the parameters of {target_root} were fitted with"
            f" {factory_class!r}: a run keeps one grid, and"
            " GaussianMixedHealpixAnalyse is the only predictor of a mixed-level grid."
        )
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
    if mixed:
        # no to_healpix, no ds.dggs: the leaves are described by zuniq
        if ellipsoid is None:
            ellipsoid = zuniq_ellipsoid(emission)
    elif "cells" in emission.dims:
        emission = to_healpix(emission)
        if ellipsoid is None:
            info = getattr(emission.dggs, "grid_info", None)
            ellipsoid = getattr(info, "ellipsoid", None) or emission[
                "cell_ids"
            ].attrs.get("ellipsoid")

    # sigma in km: parameters of earlier versions (radians) are converted here
    params = parameters_in_km(
        params,
        ellipsoid,
        time_step=_time_step_seconds_or_none(emission),
        where=f"the parameters of {target_root}",
    )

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

        _check_predictor_index(
            emission[predictor_index].values, n_sigma=len(params["sigma"])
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
    if mixed:
        # the settings the run was fitted with, not the defaults of today
        settings = _mixed_settings(predictor_kwargs, len(params["sigma"]))
        recorded = settings.pop("ellipsoid")
        if recorded is not None and zuniq_ellipsoid({"ellipsoid": recorded}) != (
            zuniq_ellipsoid({"ellipsoid": ellipsoid})
        ):
            raise ValueError(
                f"the parameters of {target_root} were fitted on the ellipsoid"
                f" {recorded!r} but the emission is on {ellipsoid!r}: the kernel"
                " must use the ellipsoid of the leaves it was fitted on."
            )
        predictor_factory = _get_predictor_factory(
            emission,
            conv_method="HealpixAnalyseMixedConv",
            dims=["cells"],
            ellipsoid=ellipsoid,
            device=device,
            normalization="source",
            **settings,
        )
    elif "LargeGaussianHealpixAnalyse" in cls_name:
        predictor_factory = _get_predictor_factory(
            emission,
            truncate=truncate,
            conv_method="HealpixAnalyseLargeConv",
            dims=["cells"],
            ellipsoid=ellipsoid,
            device=device,
        )
    elif "GaussianHealpixAnalyse" in cls_name:
        predictor_factory = _get_predictor_factory(
            emission,
            truncate=truncate,
            conv_method="HealpixAnalyseConv",
            dims=["cells"],
            ellipsoid=ellipsoid,
            device=device,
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
            device=device,
        )
    elif "FFTGaussian1DHealpix" in cls_name:
        predictor_factory = _get_predictor_factory(
            emission,
            truncate=truncate,
            conv_method="FFTConv",
            dims=["cells"],
            ellipsoid=ellipsoid,
            device=device,
            max_sigma=max_sigma,
            projection=projection,
        )
    elif "Gaussian1DHealpix" in cls_name:
        raise ValueError(_HEALPIX_CONV_REMOVED)
    else:
        raise RuntimeError("Could not infer predictor's class from the `.json` file.")

    estimator = EagerEstimator(
        sigma=params["sigma"],
        predictor_factory=predictor_factory,
        spatial_dims=["cells"] if mixed else None,
    )
    return estimator, emission, params


def _add_states_density(states, emission, estimator, ellipsoid):
    """Add ``states_density`` (km-2): ``states`` over the area of its cell or leaf."""
    if _is_mixed_grid(emission):
        area_km2 = leaf_area_km2(_factory_kernels(estimator.predictor_factory).leaf_set)
    else:
        import healpix_analyse

        info = emission.dggs.grid_info
        name = ellipsoid or getattr(info, "ellipsoid", None)
        area_km2 = (
            healpix_analyse.leaf_area(
                np.array([info.level]), ellipsoid=resolve_ellipsoid(name)
            )[0]
            / 1.0e6
        )
    density = states["states"] / xr.DataArray(
        np.asarray(area_km2), dims="cells" if np.ndim(area_km2) else ()
    )
    density.attrs = {
        "units": "km-2",
        "long_name": "probability per km2 (states divided by the cell or leaf area)",
    }
    return states.assign(states_density=density)


def _stored_states(target_root, storage_options, chunks, density):
    """The ``states`` stored in the run (as opened by the run store), or ``None`` if it has none.

    The dataset has the variables of the stored step, with ``sigma`` (and
    ``states_density``) when the store has them, whichever layout the run has.
    Raises :py:class:`pangeo_fish.runstore.RunExistsError` if they were computed
    with another ``density`` than asked for.
    """
    stored = runstore.open_step(
        target_root, "states", storage_options=storage_options, chunks=chunks
    )
    if stored is None:
        return None
    recorded = stored["states"].attrs.get("density_requested")
    wanted = "default" if density is None else str(bool(density))
    # states of an earlier version did not record it: the variable tells
    if recorded is None:
        recorded = (
            wanted
            if density is None or bool(density) == ("states_density" in stored)
            else "other"
        )
    if recorded != wanted:
        raise runstore.RunExistsError(
            f"{target_root} already has states computed with density={recorded!r},"
            f" not {wanted!r}: to compute them again, delete them with"
            ' pangeo_fish.runstore.delete_from_step(target_root, "states") (in a'
            ' notebook: runstore.prepare_run(target_root, redo_from="states") in the'
            " first cells), or write to a new run (another experiment id)"
        )
    return _states_sigma_in_km(stored)


def _states_inputs(emission, ellipsoid, target_root, storage_options):
    """A hash of what the states are computed from: the emission, the ellipsoid asked for and the parameters of the run."""
    override = None
    if ellipsoid is not None:
        try:
            override = canonical_ellipsoid(ellipsoid)
            recorded = emission[
                "zuniq" if "zuniq" in emission.coords else "cell_ids"
            ].attrs.get("ellipsoid")
            if recorded is not None and canonical_ellipsoid(recorded) == override:
                override = None  # the grid's own ellipsoid
        except (ValueError, TypeError):
            override = str(ellipsoid)
    params = runstore.read_parameters(target_root, storage_options=storage_options)
    return _data_fingerprint(emission, ellipsoid=override, parameters=params)


def compute_states(
    *,
    ds=None,
    target_root=None,
    storage_options=None,
    chunks,
    ellipsoid=None,
    save=True,
    device: str | torch.device = "cpu",
    density: bool | None = None,
    reuse: bool = True,
    in_memory: bool = True,
    chunk_memory_limit: int | str = DEFAULT_CHUNK_MEMORY_LIMIT,
    scratch=None,
    **kwargs,
):
    """Compute the positional temporal probabilities (states) of the fish.

    Loads the emission dataset, builds the estimator, runs ``predict_proba``
    and optionally saves the result as ``states`` in the run.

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
        reloading the combined emission of the run.
    target_root : str
        The run, with its combined emission and its parameters.
    storage_options : dict
        Additional information for ``xarray`` and ``fsspec`` to access the data.
    chunks : dict
        Chunk size to load the combined emission.
    ellipsoid : optional
        Ellipsoid used by the HEALPix grid. Inferred from the emission if None.
    save : bool, default: True
        Whether to save the ``states`` distribution in the run.
    device : str or torch.device, default: "cpu"
        Device that runs the convolution, e.g. ``"cuda"`` for a GPU; see
        `optimize_pdf`. It does not have to be the device used by
        `optimize_pdf`: a ``device`` recorded in the parameters of the run is not
        used. The states are returned on the CPU.
    density : bool, optional
        Whether to add ``states_density``, the probability per km2:
        ``states`` divided by the area of its leaf (``healpix_analyse.leaf_area``
        on the ellipsoid of the grid), with ``units: "km-2"``. The default
        (``None``) adds it on a mixed-level grid only: there ``states`` is the
        probability MASS of each leaf, and leaves of different sizes cannot be
        compared on a map by their mass (a coarse leaf holds more mass than a
        fine one for the same density). On a uniform grid the cells have equal
        areas, mass and density differ by a constant, and the default output is
        unchanged; ``density=True`` adds the variable there too.
    reuse : bool, default: True
        With ``save=True`` and a ``target_root``: if the run already has
        ``states`` (complete), they are returned without computing again (running
        a notebook again with unchanged settings), as the run store opens them
        (with ``sigma`` and ``states_density`` when it has them). Without ``ds``
        and ``ellipsoid`` the emission is the run's own and the states are
        reused as they are: the run store deletes ``states`` whenever
        ``parameters`` or ``combined`` are redone
        (``prepare_run(..., redo_from=...)``). With a ``ds`` or an ``ellipsoid``
        they are reused only if they were computed from the same emission
        (hash of its content, recorded as the attribute ``input_data`` of the
        stored ``states``, with the ellipsoid asked for and the parameters of the
        run; the variables the HMM reads count); else the states are computed and the
        write refuses them if they differ. States stored without that record (an
        earlier version) are returned if the states computed hold the same values. The ``density`` asked
        for is recorded on the stored ``states`` (attribute ``density_requested``);
        a call with another one raises :py:class:`pangeo_fish.runstore.RunExistsError`.
        ``reuse=False`` always computes (and the write refuses states that differ).
        With ``in_memory=False`` the stored states are returned before anything
        heavy is done when there is no ``ds`` and no ``ellipsoid``. With a ``ds``
        or an ``ellipsoid`` the hash of the emission is made one chunk along time
        at a time (the emission stays lazy). The comparison with states stored
        without a record of their inputs also reads one chunk along time of both
        at a time, but needs the states computed first (the forward-backward pass
        runs).
    in_memory : bool, default: True
        Whether the emission is loaded in memory (the default). With False, the
        combined emission is read lazily from the run (or ``ds`` is used as it
        is) and the forward-backward pass runs one chunk along time at a time
        (:py:class:`pangeo_fish.hmm.estimator.ChunkedEstimator`): the forward
        pass writes its predictions and filtered states to ``scratch``, the
        backward pass reads them back and writes the smoothed states, which are
        then written to the run chunk by chunk (and read back from the run, with
        the chunks asked for). One chunk along time of the emission, with all the
        cells, has to fit in memory (several buffers of that size, see
        ``chunk_memory_limit``), not the whole emission. The states are the same
        as in memory. ``chunks`` sets the chunks the emission is read with: whole
        storage chunks along time read fastest (``{"time": k}`` with ``k`` a
        multiple of the time chunk of the run, see
        :py:data:`pangeo_fish.storage.DEFAULT_TIME_CHUNK`).
    chunk_memory_limit : int or str, default: "2GiB"
        Only with ``in_memory=False``: the largest chunk along time of the
        emission allowed; see :py:func:`optimize_pdf`.
    scratch : str or zarr storage, optional
        Only with ``in_memory=False``: where the forward-backward pass writes its
        arrays (``predictions``, ``filtered`` and ``smoothed``, each of the size
        of the emission in float64), for example a scratch disk of a cluster. It
        is never cleared: the call writes a group of its own into it and leaves
        it. Default: a temporary directory, removed once the states are saved in
        the run (or when Python exits, with ``save=False``: the returned states
        are read from it).

    Returns
    -------
    states : xarray.Dataset
        The positional temporal probabilities (``states``, mass per cell or
        leaf, summing to 1 at each time; ``states_density`` where asked, see
        ``density``). In case of multi-sigma
        optimization, it also adds the variable "sigma" (km per time step,
        with the attribute ``units: "km"``; a ``sigma`` variable without
        ``units``, in a store written by an earlier version, is in radians, see
        :py:func:`pangeo_fish.sigma.sigma_variable_in_km`). The attributes
        ``sigma`` and ``sigma_units`` give the sigma values of the run.

    See Also
    --------
    decode_trajectories
    pangeo_fish.hmm.estimator.EagerEstimator.predict_proba
    """
    _check_device(device)  # before loading the emission
    stored = None
    if reuse and save and target_root is not None:
        stored = _stored_states(target_root, storage_options, chunks, density)
        if stored is not None and ds is None and ellipsoid is None:
            # the emission is the run's own: nothing else can have changed it
            # (redoing ``combined`` or ``parameters`` deletes the states)
            return stored
    emission = _load_emission(
        ds,
        target_root,
        storage_options,
        chunks,
        in_memory=in_memory,
        chunk_memory_limit=chunk_memory_limit,
    )
    emission = _with_plain_limits(emission)
    inputs = None
    if save and target_root is not None:
        inputs = _states_inputs(emission, ellipsoid, target_root, storage_options)
        if stored is not None and stored["states"].attrs.get("input_data") == inputs:
            return stored  # computed from this emission, ellipsoid and parameters
    estimator, emission, params = _build_estimator(
        emission, target_root, storage_options, ellipsoid, device=device
    )
    scratch_dir = None
    if not in_memory:
        if scratch is None:
            scratch_dir = tempfile.mkdtemp(prefix="pangeo-fish-states-")
            atexit.register(shutil.rmtree, scratch_dir, ignore_errors=True)
            scratch = scratch_dir
        chunked = ChunkedEstimator(
            predictor_factory=estimator.predictor_factory,
            spatial_dims=estimator.spatial_dims,
            scratch=scratch,
        )
        # the sigma of the run, as it is (already in km)
        chunked.sigma = estimator.sigma
        estimator = chunked

    states = estimator.predict_proba(emission)  # type: xr.DataArray
    states = (
        states.to_dataset()
        .chunk(chunks)
        .assign_attrs(
            emission.attrs
            | _get_package_versions()
            | {"sigma": params["sigma"], "sigma_units": SIGMA_UNITS}
        )
    )  # type: xr.Dataset

    # adds the variable `sigma` (per time step) to `states`
    if len(params["sigma"]) > 1:
        sigma_indices = [
            list(group_indices)
            for group_indices in emission.groupby("predictor_index").groups.values()
        ]
        sigma_var = _compute_sigma_var(sigma_indices, params["sigma"])
        states = states.assign(
            sigma=(
                "time",
                sigma_var,
                {"units": SIGMA_UNITS, "long_name": "movement scale per time step"},
            )
        )

    mixed = _is_mixed_grid(emission)
    density_arg = density
    if density is None:
        density = mixed
    if mixed:
        states["states"].attrs["long_name"] = "probability mass per leaf"
    requested = "default" if density_arg is None else str(bool(density_arg))
    if density:
        states = _add_states_density(states, emission, estimator, ellipsoid)

    states["states"].attrs["density_requested"] = requested
    if inputs is not None:
        states["states"].attrs["input_data"] = inputs
    states = _with_dggs_attrs(states)

    if (
        stored is not None
        and "input_data" not in stored["states"].attrs
        and _same_states(stored, states)
    ):
        if scratch_dir is not None:
            shutil.rmtree(scratch_dir, ignore_errors=True)
        return stored  # stored by an earlier version (no record of its inputs): same values

    if save:
        written = _save_step(states, target_root, "states", storage_options)
        if scratch_dir is not None and written is not None:
            # read the saved arrays from the run, with the chunks asked for; the
            # other variables, the attributes and the coordinates stay as they are
            names = [n for n in ("states", "states_density") if n in states.data_vars]
            if names and all(n in written.data_vars for n in names):
                for name in names:
                    chunked = written[name].transpose(*states[name].dims)
                    chunked = chunked.chunk(
                        {d: c for d, c in chunks.items() if d in chunked.dims}
                    )
                    states[name] = states[name].copy(data=chunked.data)
                # the scratch arrays are no longer needed
                shutil.rmtree(scratch_dir, ignore_errors=True)

    return states


def _same_states(stored, states, rtol=1e-6):
    """Whether the stored states hold the values just computed (the density too, if both have it).

    The two are compared one chunk along the first dimension at a time (the
    chunks of ``states`` if it is lazy), never whole.
    """
    for name in ("states", "states_density"):
        if (name in stored.data_vars) != (name in states.data_vars):
            return False
        if name in stored.data_vars:
            a, b = stored[name], states[name]
            if a.dims != b.dims or a.shape != b.shape:
                return False
            blocks = b.chunks[0] if b.chunks is not None and b.ndim else (a.shape[:1])
            start = 0
            for size in blocks:
                part = {a.dims[0]: slice(start, start + size)} if a.ndim else {}
                start += size
                if not np.allclose(
                    a.isel(part).values,
                    b.isel(part).values,
                    rtol=rtol,
                    atol=0,
                    equal_nan=True,
                ):
                    return False
    return True


#: The track modes of :py:func:`decode_trajectories`.
TRACK_MODES = ("mean", "mode", "viterbi", "viterbi_healpix", "viterbi_posterior")
#: The modes that read ``states``.
_STATES_MODES = frozenset({"mean", "mode", "viterbi_posterior"})
#: The modes that need the emission, the parameters and the estimator (the kernels).
_ESTIMATOR_MODES = frozenset({"viterbi", "viterbi_healpix", "viterbi_posterior"})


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
    reuse=True,
    device: str | torch.device = "cpu",
    **kwargs,
):
    """Decode the trajectories from the states of the fish.

    Each mode of ``track_modes`` gives one track. The same names are available on a
    uniform grid and on a mixed-level grid (a ``zuniq`` coordinate), except
    ``"viterbi"`` and ``"viterbi_posterior"`` (see below). The helper opens the
    states for the modes that use them and loads the emission for the Viterbi modes
    and for the leaf metadata on mixed grids. It builds the estimator only for
    Viterbi modes. See :doc:`/tracks` ("which track to use").

    If ``states`` is not provided and a mode needs it, it is loaded from the run.
    The longitudes are wrapped from [0, 360] to [-180, 180], and the
    trajectories are optionally saved as ``tracks/<mode>`` of the run, with the
    attributes ``track_mode`` and ``track_input``.

    .. warning::
        ``target_root`` must not end with "/".

    Parameters
    ----------
    ds : xarray.Dataset, optional
        Already-loaded emission dataset. If provided, it is used instead of
        reloading the combined emission of the run.
    target_root : str
        The run, with its combined emission, its parameters and, if ``states``
        is None, its states.
    states : xarray.Dataset, optional
        The positional temporal probabilities, as returned by ``compute_states``.
        If None, they are loaded from the run when a mode needs them.
    storage_options : dict
        Additional information for ``xarray`` and ``fsspec`` to access the data.
    chunks : dict
        Chunk size to load the datasets.
    track_modes : list of str, default: ["mean", "mode"]
        The tracks to decode:

        - ``"mean"`` (needs the states): the mean of the centres of the cells or
          leaves, weighted by ``states``.
        - ``"mode"`` (needs the states): per step the cell with the largest
          ``states`` on a uniform grid; on a mixed-level grid the leaf with the
          largest density, ``states`` over the water area of the leaf (leaf area
          times ``wet_fraction``).
        - ``"viterbi"`` (emission and sigma; uniform grid only): the Viterbi
          decoding of :py:func:`pangeo_fish.hmm.decode.viterbi`.
        - ``"viterbi_healpix"`` (emission and sigma): the highest-scoring path
          using emission likelihoods and the HEALPix movement kernels.
        - ``"viterbi_posterior"`` (states and kernels; mixed-level grid only for
          now): the path that maximises the sum of ``log`` of the density of the
          states over the paths whose moves stay inside the support of the movement
          operator, :py:func:`pangeo_fish.hmm.decode.viterbi_posterior_mixed`.
          On a uniform grid it raises ``NotImplementedError``.
    ellipsoid : optional
        Ellipsoid used by the HEALPix grid. Inferred from the emission if None.
    additional_track_quantities : list of str, default: ["speed", "distance"]
        Additional quantities to compute from the decoded tracks.
    save : bool, default: True
        Whether to save the tracks in the run (``tracks/<mode>``).
    reuse : bool, default: True
        Only used with ``save=True``. The tracks are always decoded again; with
        ``reuse=True`` they are compared with the tracks the run already has: the
        same values and attributes are not written again (running the notebook a
        second time changes nothing), other values raise
        :py:class:`~pangeo_fish.runstore.RunExistsError`. ``reuse=False`` refuses
        any track the run already has.
    device : str or torch.device, default: "cpu"
        Decoding runs on the CPU: only ``"cpu"`` is accepted, any other device
        raises a ``ValueError``.

    Returns
    -------
    trajectories : movingpandas.TrajectoryCollection
        The tracks, in the order of ``track_modes``.

    Raises
    ------
    ValueError
        If ``states`` is None and ``target_root`` is not provided, if a mode is
        unknown, if the states and emission use different grid types, or if
        ``"viterbi"`` is asked on a mixed-level grid, or if the states have fewer
        than two time steps on a mixed-level grid (``"mean"``, ``"mode"`` and
        ``"viterbi_posterior"``). For ``"viterbi_posterior"``, the states and
        emission must have identical ordered time coordinates.
    NotImplementedError
        For ``"viterbi_posterior"`` on a uniform grid.

    See Also
    --------
    compute_states
    pangeo_fish.hmm.estimator.EagerEstimator.decode
    """
    import movingpandas as mpd
    import torch

    from pangeo_fish import tracks

    try:
        on_cpu = torch.device(device).type == "cpu"
    except (RuntimeError, TypeError):
        on_cpu = False
    if not on_cpu:
        raise ValueError(
            f"decode_trajectories runs on the CPU, so device={device!r} cannot be "
            'used. Use device="cpu" (the default).'
        )
    modes = [track_modes] if isinstance(track_modes, str) else list(track_modes)
    if not modes:
        raise ValueError("need at least one mode")
    if wrong := [mode for mode in modes if mode not in TRACK_MODES]:
        raise ValueError(
            f"unknown {'mode' if len(wrong) == 1 else 'modes'}: "
            + ", ".join(repr(mode) for mode in wrong)
            + f". Choose one of {sorted(TRACK_MODES)}."
        )
    needs_states = any(mode in _STATES_MODES for mode in modes)
    needs_estimator = any(mode in _ESTIMATOR_MODES for mode in modes)
    if ds is None and target_root is None:
        # nothing to read from: the error of the loader, before anything else
        _load_emission(ds, target_root, storage_options, chunks)

    # the states first (when a mode reads them): they tell the grid
    if needs_states:
        if states is None:
            if target_root is None:
                raise ValueError(
                    "You must provide either `states` or `target_root` to load the"
                    " states."
                )
            states = runstore.open_step(
                target_root, "states", storage_options=storage_options, chunks=chunks
            )
            if states is None:
                raise FileNotFoundError(f"{target_root} has no states")
            states = _states_sigma_in_km(states)
        states_given = states
        states = states.fillna(0)
    else:
        states_given = states
    mixed = _is_mixed_grid(states) if states is not None else None
    grid_source = ds
    emission = estimator = None
    if needs_estimator or mixed is not False:
        # Viterbi needs the emission; mixed mean and mode need its leaf set.
        emission = _load_emission(ds, target_root, storage_options, chunks)
        grid_source = emission
    if grid_source is not None:
        emission_mixed = _is_mixed_grid(grid_source)
        if needs_states and mixed != emission_mixed:
            raise ValueError("states and emission must use the same grid type")
        mixed = emission_mixed
    if mixed and "viterbi" in modes:
        raise ValueError(
            'mode "viterbi" is not available on a mixed-level grid (a zuniq'
            ' coordinate): use mode "viterbi_healpix"'
        )
    if not mixed and "viterbi_posterior" in modes:
        raise NotImplementedError(
            'mode "viterbi_posterior" is only implemented on a mixed-level grid (a'
            " zuniq coordinate) so far: on a uniform grid use"
            ' "viterbi_healpix", "mean" or "mode".'
        )

    if mixed and needs_states and states.sizes["time"] < 2:
        # a trajectory needs two positions: the error here, not MovingPandas'
        raise ValueError(
            f"the track modes {sorted(set(modes) & _STATES_MODES)} on a mixed-level"
            " grid need at least two time steps to return a trajectory"
        )
    if "viterbi_posterior" in modes:
        if not states["time"].variable.equals(emission["time"].variable):
            raise ValueError(
                '"viterbi_posterior" requires identical ordered time coordinates'
                " in states and emission"
            )
        if states.sizes["time"] < 2:
            raise ValueError(
                '"viterbi_posterior" requires at least two time steps to return'
                " a trajectory"
            )
    if needs_estimator:
        estimator, emission, _ = _build_estimator(
            emission, target_root, storage_options, ellipsoid
        )

    kernels = leaf_set = None
    if mixed:
        if estimator is not None:
            kernels = _factory_kernels(estimator.predictor_factory)
            if kernels is None:
                leaf_set = read_leaf_set(emission, ellipsoid=ellipsoid)
            else:
                leaf_set = kernels.leaf_set
            # the decoders read the kernels and the states: states of another leaf
            # set (or the same leaves in another order) are an error
            if states_given is not None:
                _check_leaves(emission, estimator.predictor_factory, states_given)
        else:
            leaf_set = read_leaf_set(emission, ellipsoid=ellipsoid)

    def one_track(mode):
        if mode == "viterbi_posterior":
            if kernels is None:
                raise ValueError(
                    'mode "viterbi_posterior" needs the predictor'
                    " GaussianMixedHealpixAnalyse"
                )
            track = viterbi_posterior_mixed(
                mixed_states_density(states, leaf_set),
                kernels,
                estimator.sigma,
                emission["predictor_index"].values,
            )
        elif mode in _ESTIMATOR_MODES:
            return estimator.decode(
                emission,
                None,
                mode=mode,
                progress=False,
                additional_quantities=additional_track_quantities,
            )
        elif mixed:
            track = (mean_track_mixed if mode == "mean" else modal_track_mixed)(
                states, leaf_set
            )
        else:
            track = (mean_track if mode == "mean" else modal_track)(states).compute()
        return tracks.additional_quantities(
            tracks.to_trajectory(track, name=mode),
            quantities=additional_track_quantities,
        )

    trajectories = [one_track(mode) for mode in modes]
    trajectories = mpd.TrajectoryCollection(trajectories)

    # --- FIX longitude [0, 360] -> [-180, 180] ---
    def _wrap_lon(traj):
        gdf = traj.df.copy()
        gdf = gdf.drop(columns=["speed", "distance"], errors="ignore")
        gdf["geometry"] = gdf.geometry.apply(
            lambda p: type(p)(((p.x + 180) % 360) - 180, p.y)
        )
        t = mpd.Trajectory(gdf, traj.id)
        t = tracks.additional_quantities(t, quantities=additional_track_quantities)
        # what the track is and where it comes from, for the run store
        t.df.attrs["track_mode"] = str(traj.id)
        t.df.attrs["track_input"] = (
            "states" if traj.id in _STATES_MODES else "emission and movement kernels"
        )
        return t

    trajectories = mpd.TrajectoryCollection(
        [_wrap_lon(t) for t in trajectories.trajectories]
    )
    # ---------------------------------------------

    if save:
        try:
            runstore.write_tracks(
                trajectories, target_root, storage_options=storage_options, reuse=reuse
            )
        except runstore.RunStoreError:
            raise
        except Exception as error:
            warnings.warn(
                f'An error occurred when saving the tracks to "{target_root}": {error}',
                RuntimeWarning,
            )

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
        Whether to save the plot as ``trajectories.html`` in the files folder of the run (:py:func:`pangeo_fish.runstore.files_root`)

    Returns
    -------
    plot : holoviews.Layout
        Interactive plot of the trajectories
    """

    trajectories = runstore.read_tracks(
        track_modes, target_root, storage_options=storage_options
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
        path_to_html = Path(runstore.files_root(target_root)) / "trajectories.html"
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

    .. note::
        On a mixed-level grid each grid point takes the value of the leaf that contains it,\
        and the points in no leaf are NaN. This is right for densities, not for masses:\
        the dataset has ``states_density`` (km-2, computed from ``states`` if the run lacks it)\
        and **no** ``states``, and the attribute ``mixed_grid`` is 1.

    Parameters
    ----------
    target_root : str
        The run, with its combined emission, its states and its ``resampling_info``.
        **Must not end with "/".**
    storage_options : dict
        Additional information for ``xarray`` to open the ``.zarr`` array
    chunks : dict
        Mapping of the chunk sizes for each dimension of the xarray.Datasets to load: namely, the combined emission and the states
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
    resampling_info = runstore.read_resampling_info(
        target_root, storage_options=storage_options
    )
    if resampling_info is None:
        raise FileNotFoundError(
            f"{target_root} has no resampling_info: store it with"
            " pangeo_fish.runstore.write_resampling_info"
        )
    bbox = resampling_info["bbox"]
    res = resampling_info["resolution_2D"]
    ellipsoid = resampling_info["ellipsoid"]
    refinement_level = resampling_info["refinement_level"]

    # Read whole storage chunks, then rechunk: a storage chunk can hold several
    # time steps, and asking xarray for smaller chunks would read it repeatedly.
    combined = runstore.open_step(
        target_root, "combined", storage_options=storage_options
    )
    stored_states = _states_sigma_in_km(
        runstore.open_step(target_root, "states", storage_options=storage_options)
    )
    if combined is None or stored_states is None:
        raise FileNotFoundError(
            f"{target_root} has no combined emission or no states: run"
            " compute_states first"
        )
    emission = (
        combined.pipe(_rechunk_existing, chunks)
        .drop_vars(["predictor_index"], errors="ignore")
        .rename_vars({"pdf": "emission"})
        .drop_vars(["final", "initial"], errors="ignore")
    )
    states = stored_states.pipe(_rechunk_existing, chunks).where(emission["mask"])

    data_hp = xr.merge([states, emission.drop_vars(["mask"])])
    mixed_grid = _is_mixed_grid(data_hp)
    if mixed_grid:
        # the mass per leaf cannot be copied onto grid points: regrid the density
        name, density = states_to_plot(data_hp)
        data_hp = data_hp.drop_vars("states").assign(states_density=density)

    # if the data is 1D indexed, regrid it to 2D
    # since this function is expected to be used for plotting and rendering tasks
    if "cells" in data_hp.dims:
        # data = to_healpix(data)
        # --- grille cible et resampler -------------------------------------------
        nx = res[0]
        ny = res[1]
        lon_target = np.linspace(bbox["longitude"][0], bbox["longitude"][1], nx)
        lat_target = np.linspace(bbox["latitude"][0], bbox["latitude"][1], ny)
        resampler_hp2grid = None
        if not mixed_grid:
            lon_2d, lat_2d = np.meshgrid(lon_target, lat_target)
            BilinearResampler = _resampler("BilinearResampler")
            resampler_hp2grid = BilinearResampler(
                lon_deg=lon_2d.ravel(),
                lat_deg=lat_2d.ravel(),
                level=refinement_level,
                ellipsoid=ellipsoid,
            )
        target_coords = {"latitude": lat_target, "longitude": lon_target}

        data = dataset_to_2d(data_hp, resampler_hp2grid, (ny, nx), target_coords)

    data = data.assign_coords(longitude=center_longitude(data["longitude"], center=0))
    data = data.chunk({d: -1 if d != "time" else chunk_time for d in data.dims})
    if mixed_grid:
        # the regridded data no longer has zuniq: plot_distributions and
        # render_frames read this to draw states_density, not the mass
        data.attrs[MIXED_GRID_ATTR] = 1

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
        Interactive plot of the ``states`` and ``emission`` distributions. On a
        mixed-level grid the density ``states_density`` (km-2) is drawn instead of
        the mass ``states``, which cannot be compared between leaves of different
        sizes (see :py:func:`pangeo_fish.visualization.states_to_plot`).

    See Also
    --------
    pangeo_fish.helpers.open_distributions.
    """

    # TODO: adding coastlines reverts the xlim / ylim arguments
    name, states = states_to_plot(data)
    plot1 = plot_map(
        states, bbox, **({"clabel": DENSITY_LABEL} if name == "states_density" else {})
    )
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

    # download the map layers before the workers need them all at once
    _load_map_features()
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
        ellipsoid = resolve_ellipsoid(ds["cell_ids"].attrs.get("ellipsoid"))
        for var_name in variables:
            decoded = (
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
            )
            plot = for_explore(decoded).dggs.explore(alpha=alpha)
            plots.append(plot)
    return plots


def _link_dimension_sliders(sliders_list):
    """Keep the shared dimensions of several xdggs 0.7 dimension sliders in step.

    Each ``DimensionSliders`` holds ``dimension_values``, a dict
    ``{dimension: index}`` for its own map only. Copying the whole dict from
    one map to another would give a map an index it cannot use (different
    length), drop its other dimensions, or add dimensions it does not have. So
    a change of one dimension is propagated one dimension at a time, only to
    the peers that have that dimension, and clipped to the peer's length.
    """

    busy = []  # non-empty while a change is being propagated

    def propagate(source, change):
        if busy:
            return  # change made by this function itself
        old, new = change["old"] or {}, change["new"] or {}
        changed = {k: v for k, v in new.items() if old.get(k) != v}
        busy.append(True)
        try:
            for peer in sliders_list:
                if peer is source:
                    continue
                shared = {d: v for d, v in changed.items() if d in peer.dimensions}
                if not shared:
                    continue  # nothing in common: leave this map alone
                # a peer that is not initialised yet has no values at all
                values = {d: 0 for d in peer.dimensions}
                values.update(peer.dimension_values)
                for dim, value in shared.items():
                    # xdggs stores the largest valid index (size - 1) here
                    last = peer.dimensions[dim]
                    values[dim] = int(min(max(value, 0), last))
                if values != peer.dimension_values:
                    peer.dimension_values = values
        finally:
            busy.pop()

    for sliders in sliders_list:
        sliders.observe(
            lambda change, source=sliders: propagate(source, change),
            names="dimension_values",
        )


def multi_map_with_synced_sliders(maps, width="300px", height="400px"):
    """
    Display several maps side by side with synchronized dimension sliders.

    Parameters
    ----------
    maps : list
        Map widgets returned by ``multiplot_healpix``.
    width, height : dimensions applied to each map

    Notes
    -----
    With xdggs >= 0.7 only the dimensions that a map and its peers have in
    common are synchronized (for example ``time``); each peer receives the
    index clipped to its own length for that dimension, and a map without that
    dimension is left untouched. The synchronization runs through the widget
    state, so the colours of the peers follow, but the xdggs 0.7 front-end has
    no listener for ``dimension_values``: the slider drawn under a peer map
    (and its value label) does NOT move, only the map colours do. Use the
    slider of any one map to drive them all. With earlier xdggs the real
    slider widgets are linked and they do move.

    Example
    -------
    multi_map_with_synced_sliders([m1, m2, m3])
    """
    if len(maps) < 1:
        raise ValueError("At least one map is required.")

    # 1. Apply the size to each map
    for m in maps:
        m.layout.width = width
        m.layout.height = height

    # xdggs 0.7 keeps the dimension indices on the control widget.
    if hasattr(maps[0], "control"):
        _link_dimension_sliders([m.control.dimension_sliders for m in maps])
        return ipw.HBox(maps)

    # Earlier xdggs widgets expose a separate slider for each dimension.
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
        # geodesic distance on WGS84 (km), the datum of the positions
        dist = geodesic_distance(lon1, lat1, lon2, lat2, "WGS84") / 1000.0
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
        used (the lower bound is the ``sigma_min`` of ``optimize_pdf``, 0.6371 km by
        default, also on a mixed-level grid, where a small sigma leaves the coarse
        water leaves stuck: ``params["stuck_leaves"]`` of ``optimize_pdf`` says
        which, per behaviour). If omitted, every behaviour uses the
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
    time_step=None,
    land_handling="lattice",
    shortest_path="scipy",
    max_step_km=None,
    kernel_cache_size=None,
    csr_backend=None,
    truncate=4.0,
    ellipsoid=None,
    emission=None,
):
    """
    Create a parameters dictionary compatible with pangeo-fish and
    optionally store it as the ``parameters`` attribute of the run.

    Parameters
    ----------
    sigma : list[float] or pint.Quantity
        List of sigma values: the distance in km that the fish moves in one time
        step (the standard deviation of the Gaussian step, along one axis). A bare
        number is in km (below 0.1 km a
        ``ValueError`` says that it is probably radians, the unit of earlier
        versions); a ``pint`` length (any size) is converted to km; a ``pint`` angle
        is refused. To reproduce a radians value of an earlier version use
        :py:func:`pangeo_fish.hmm.legacy_radians.legacy_radians_to_km` (exact for a
        sphere, an approximation on an ellipsoid). The parameters carry
        ``sigma_units`` (``"km"``).
    sigma_indices : list[list[int]], optional
        Time indices associated with each sigma. If None, they are computed
        from ``predictor_indices``. Takes precedence over ``predictor_indices``.
    predictor_indices : array-like of int, optional
        One predictor index per time step, used to build ``sigma_indices``
        when it is not provided.
    class_name : str, default "FFTGaussian1DHealpix"
        Define the convolution used by the predictor. It can be:
        "UpDownGaussian1DHealpix",
        "FFTGaussian1DHealpix",
        "GaussianHealpixAnalyse",
        "LargeGaussianHealpixAnalyse",
        "GaussianMixedHealpixAnalyse" (a mixed-level grid, see ``land_handling``)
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
        Store the parameters as the ``parameters`` attribute of the run ``target_root``.
    storage_options : dict, optional
        Storage options for S3.
    target_root : str, default="."
        Output directory.
    time_step : timedelta-like, pint.Quantity or number, optional
        The length of the time step that ``sigma`` is a distance per (a number is
        in seconds). When given, the parameters carry ``time_step_seconds`` and
        ``sigma_km_per_day`` (``sigma * sqrt(1 day / time step)``, a speed that
        does not depend on the time step). ``hand_test_parameter`` takes it from
        the emission.
    land_handling : {"lattice", "none"}, default: "lattice"
        Only for ``class_name="GaussianMixedHealpixAnalyse"``; recorded in the
        predictor factory and read back by ``compute_states`` and
        ``decode_trajectories``.
    shortest_path : {"scipy", "builtin"}, default: "scipy"
        Only for ``GaussianMixedHealpixAnalyse``.
    max_step_km : float or pint.Quantity, optional
        Only for ``GaussianMixedHealpixAnalyse``: the cap on the kernel radius per
        time step, in km. Without it the radius follows sigma.
    kernel_cache_size : int, optional
        Only for ``GaussianMixedHealpixAnalyse``: number of sigmas whose operators
        are kept (at least 1). Default: the number of sigmas, at least 3.
    csr_backend : {None, "torch", "scipy", "gather"}, optional
        Only for ``GaussianMixedHealpixAnalyse``: how the operators are applied;
        default (None): scipy; "torch" is faster, with an OpenMP caveat (see
        docs/choosing-conv-method.md).
    truncate : float, default: 4.0
        Only for ``GaussianMixedHealpixAnalyse`` without ``max_step_km``: the kernel
        radius in units of sigma (ignored, and not recorded, with ``max_step_km``).
    ellipsoid : {"WGS84", "sphere"}, optional
        Only for ``GaussianMixedHealpixAnalyse``. Must equal the ellipsoid of
        ``zuniq`` when ``emission`` is given. Default: that of ``emission``, else
        ``"WGS84"``.
    emission : xarray.Dataset, optional
        Only for ``GaussianMixedHealpixAnalyse``: the dataset with the ``zuniq``
        coordinate, to take the ellipsoid from.

    Returns
    -------
    dict
        Parameters dictionary.
    """
    sigma = lengths_to_km(sigma, "sigma")
    if class_name == "Gaussian1DHealpix":
        raise ValueError(_HEALPIX_CONV_REMOVED)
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
        "FFTGaussian1DHealpix",
        "GaussianHealpixAnalyse",
        "LargeGaussianHealpixAnalyse",
        "GaussianMixedHealpixAnalyse",
    ]:
        raise ValueError(
            f'Unknown class_name "{class_name}". Expected "Gaussian1DHealpix", "FFTGaussian1DHealpix", "UpDownGaussian1DHealpix", "GaussianHealpixAnalyse", "LargeGaussianHealpixAnalyse" or "GaussianMixedHealpixAnalyse".'
        )
    if class_name == "GaussianMixedHealpixAnalyse" and predictor_factory is None:
        if land_handling not in LAND_HANDLING:
            raise ValueError(
                f"land_handling must be one of {LAND_HANDLING}, got {land_handling!r}"
            )
        if shortest_path not in SHORTEST_PATH:
            raise ValueError(
                f"shortest_path must be one of {SHORTEST_PATH}, got {shortest_path!r}"
            )
        if kernel_cache_size is not None and (
            int(kernel_cache_size) != kernel_cache_size or kernel_cache_size < 1
        ):
            raise ValueError(
                f"kernel_cache_size must be a positive integer, got {kernel_cache_size!r}"
            )
        cap_km = (
            None
            if max_step_km is None
            else float(length_to_km(max_step_km, "max_step_km", min_bare_km=0))
        )
        if cap_km is not None and max(sigma) > cap_km:
            raise ValueError(
                f"sigma={float(max(sigma)):g} km is wider than max_step_km={cap_km:g}"
                " km: the kernel would be cut within one sigma and the likelihood"
                " flat in sigma. Raise max_step_km, or lower the upper bound of sigma."
            )
        recorded = zuniq_ellipsoid(emission) if emission is not None else None
        if ellipsoid is not None:
            ellipsoid = zuniq_ellipsoid({"ellipsoid": ellipsoid})
            if recorded is not None and ellipsoid != recorded:
                raise ValueError(
                    f"ellipsoid={ellipsoid!r} differs from the ellipsoid of the"
                    f" emission's zuniq ({recorded!r})"
                )
        ellipsoid = ellipsoid or recorded or zuniq_ellipsoid({"ellipsoid": "WGS84"})
        predictor_factory = {
            "class": class_name,
            "kwargs": {
                "land_handling": land_handling,
                "shortest_path": shortest_path,
                "max_step_km": cap_km,
                "truncate": None if cap_km is not None else float(truncate),
                "kernel_cache_size": (
                    max(3, len(sigma))
                    if kernel_cache_size is None
                    else kernel_cache_size
                ),
                "ellipsoid": ellipsoid,
                "csr_backend": csr_backend or "scipy",  # the resolved value
                "normalization": "source",
            },
        }
    if predictor_factory is None:
        predictor_factory = {
            "class": class_name,
            "kwargs": {
                "grid_info": "HealpixInfo(level=11, ellipsoid=None, indexing_scheme='nested')",
                "sigma": None,
                "truncate": None,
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
            if len(sigma) > 1:
                _check_predictor_index(
                    predictor_indices, n_sigma=len(sigma), segments=not single_behav
                )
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
            f"Got {len(sigma)} sigma value(s) for {len(sigma_indices)} sigma index group(s)"
            " (one group per predictor value, or per continuous segment when the"
            " groups are built with single_behav=False)."
        )
    params = {
        "sigma": sigma,
        **unit_keys(sigma, time_step),
        "sigma_indices": sigma_indices,
        "predictors": predictors,
        "predictor_factory": predictor_factory,
        "comment": comment,
    }
    if save_parameters:
        _save_parameters(params, target_root, storage_options)

    return params


def hand_test_parameter(
    emission: xr.Dataset = None,
    sigma_tested: list = [25.0],
    sigma_indices: list[list[int]] = None,
    single_behav=True,
    Conv_method: str = "FFTGaussian1DHealpix",
    target_root: str = ".",
    saving_root: str = "/hand_sigma",
    default_chunk_dims=None,
    storage_options=None,
    overwrite=False,
):
    """
    Load an emission dataset, save it under a dedicated sub-folder, and
    generate the corresponding parameters for a given set of sigma
    values to test.

    This is typically used to prepare a "hand-tuned" sigma test folder:
    the emission distributions are (re)written with the parameters
    describing the sigma(s) to evaluate, so that downstream pangeo-fish
    steps can pick them up from the run ``<target_root>__<saving_root>``.

    Parameters
    ----------
    emission : xr.Dataset, optional
        Emission dataset to use. If None (default), it is loaded from
        the combined emission of the run ``target_root``.
    sigma_tested : list[float] or pint.Quantity, default=[25.0]
        List of sigma values to test, in km per time step (see
        :py:func:`create_parameters`). The parameters carry the time step of the
        emission.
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
        The run whose combined emission is read.
    saving_root : str, default="/hand_sigma"
        Variant of the run where the emission dataset and the parameters are
        written: the sibling run ``<target_root>__hand_sigma`` (see
        :py:func:`pangeo_fish.runstore.variant_path`; a leading ``/`` is
        ignored), so the runs of a project stay flat.
    default_chunk_dims : dict, optional
        Chunk sizes used when opening the input zarr with dask
        (passed as `chunks=` to `xr.open_dataset`). Ignored if `emission`
        is already provided.
    storage_options : dict, optional
        Storage options for remote stores (e.g. S3), used both when
        opening the input zarr and when writing the output zarr.
    overwrite : bool, default: False
        Delete the run ``<target_root>__<saving_root>`` first if it exists
        (:py:func:`pangeo_fish.runstore.prepare_run`). Without it, a run written
        earlier is refused (:py:class:`pangeo_fish.runstore.RunExistsError`).

    Returns
    -------
    dict
        Parameters dictionary, as returned by `create_parameters`, also
        stored in the run ``<target_root>__<saving_root>``.
    Raises
    ------
    ValueError
        If neither ``sigma_indices`` nor ``predictor_indices`` is provided,
        or if ``class_name`` is unknown.
    """
    # check sigma before anything is written
    sigma_tested = lengths_to_km(sigma_tested, "sigma_tested")
    # Open the distributions
    if emission is None:
        emission = runstore.open_step(
            target_root,
            "combined",
            storage_options=storage_options,
            chunks=default_chunk_dims or None,
        )
        if emission is None:
            raise FileNotFoundError(f"{target_root} has no combined emission")
    saving_run = runstore.prepare_run(
        runstore.variant_path(target_root, saving_root),
        overwrite=overwrite,
        storage_options=storage_options,
    )
    # a new run: the emission first, then the parameters
    runstore.write_step(
        emission, saving_run, "combined", storage_options=storage_options
    )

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
        time_step=_time_step_seconds_or_none(emission),
        class_name=Conv_method,
        target_root=saving_run,
        save_parameters=True,
        storage_options=storage_options,
    )
    return params
