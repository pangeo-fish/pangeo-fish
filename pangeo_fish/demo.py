"""Computational stages for the Base and Complete demonstrations."""

import warnings
from dataclasses import dataclass, field, fields
from importlib.util import find_spec
from pathlib import Path

#: The one dimension of the HEALPix grids of the demos. It is not a choice: the
#: library has no other grid dimension left (``optimize_pdf`` refuses ``["x", "y"]``).
DIMS = ("cells",)

#: Time step of the tide likelihood and of its behaviour flags. It is fixed by the
#: daily store ``sources/tide`` that ``write_tide_pdf_healpix`` writes and
#: ``merge_tide_with_total`` reads, so it is not a choice. Label ``T`` of a step is its
#: start and the step is ``[T, T + step)``, as for the HMM steps of
#: ``pangeo_fish.time_steps.hmm_time_steps`` (``time_label="start"``).
TIDE_TIME_STEP = "1D"

#: The sigma search never starts above this share of its upper limit (see
#: ``DemoRun.sigma_min_km_from_grid``): at a small time step the upper limit
#: is below half a cell. Replaced as a whole by ``sigma_min_km``.
SIGMA_MIN_UPPER_SHARE = 0.5

#: Every setting that is a choice: the allowed values and what each one does.
#: ``DemoConfig.validate`` checks the settings against this table, the YAML files
#: of ``notebooks/`` list the same values in their comments, and
#: ``python notebooks/run_demo.py --list-choices`` prints it.
CHOICES = {
    "variant": {
        "base": "temperature and acoustic evidence, one sigma",
        "complete": "adds bathymetry and tide evidence, and a sigma for each behaviour",
    },
    "copernicus_model_name": {
        "cmems_mod_ibi_phy-temp_my_0.027deg_P1D-m": "IBI reanalysis, ~3 km, daily, 1993 -> (default)",
        "cmems_mod_glo_phy_my_0.083deg_P1D-m": "GLORYS12 reanalysis, global, ~9 km, daily, 1993 ->",
        "cmems_mod_glo_phy-thetao_anfc_0.083deg_P1D-m": "global analysis/forecast, ~9 km, daily, 2022-06 ->",
        "cmems_mod_glo_phy-thetao_anfc_0.083deg_PT6H-i": "global analysis/forecast, ~9 km, 6-hourly, 2022-06 -> (no tides in sea level)",
        "cmems_mod_ibi_phy_anfc_0.027deg-3D_PT1H-m": "IBI analysis/forecast, ~3 km, hourly, last ~2 years only",
        "cmems_mod_nws_phy-t_my_7km-3D_P1D-m": "North-West Shelf reanalysis, ~7 km, daily, 1993 ->",
        "cmems_mod_nws_phy-tem_anfc_1.5km-3D_PT1H-i": "North-West Shelf analysis/forecast, 1.5 km, hourly, last ~2 years only",
    },
    "time_label": {
        "auto": (
            "the time_bnds of the model, else the convention verified for the "
            "Copernicus dataset id, else an error that asks for one of the "
            "following (default)"
        ),
        "start": "the time label of the model is the start of its step",
        "center": "the time label of the model is the centre of its step",
        "end": "the time label of the model is the end of its step",
        "legacy": (
            "the windows of earlier versions: edges halfway between the labels, "
            "right-closed"
        ),
    },
    "conv_method": {
        "FFTConv": (
            "calls HealPixFFTConv of healpix-analyse (domain radius up to 10 degrees, "
            "no land barrier); sigma goes from km to radians with the legacy "
            "conversion of pangeo_fish.hmm.legacy_radians (authalic radius), an "
            "approximation on WGS84; the default of optimize_pdf and the choice of "
            "docs/choosing-conv-method.md (default)"
        ),
        "HealpixAnalyseConv": (
            "healpix-analyse sparse operator, CPU only, kernel grows about 4x per "
            "level; sigma goes to healpix-analyse in metres: WGS84-correct, any sigma; "
            "the only one with land_barrier"
        ),
        "HealpixAnalyseLargeConv": (
            "healpix-analyse LargeConv in PyTorch, for large sigma only (it refuses a "
            "sigma below about 2 to 3 cells, 13 to 19 km at level 10, so the sigma "
            "search of the demos fails); sigma goes to healpix-analyse in metres: "
            "WGS84-correct"
        ),
        "LargeHealpixConv": (
            "calls LargeConv of healpix-analyse (PyTorch, large sigma); sigma goes "
            "from km to radians with the legacy conversion of "
            "pangeo_fish.hmm.legacy_radians (authalic radius), an approximation on WGS84"
        ),
    },
    "score": {
        "forward": "sigma maximises the forward log-likelihood of the whole track (default)",
        "final_position": (
            "sigma matches the predicted final state to the observed final position "
            "(optimize_pdf(final=True)); needs sigma_split: none"
        ),
    },
    "sigma_split": {
        "none": "one sigma for the whole track",
        "tide_behaviour": "one sigma per behaviour; the days of tidal behaviour found in the depth record get the second sigma (needs use_tide)",
    },
    "sigma_search": {
        "joint": "all sigmas searched together on the whole-track score (default)",
        "independent": "one search per behaviour",
    },
    "tide_method": {
        "healpix": "tide shape on each cell, unknown mean depth per day, error tide_sigma_m",
        "pedersen": "Gaussian likelihood of the depth around water depth + predicted tide (Pedersen et al. 2008)",
        "harmonic": "swimming fish: M2 phase of multi-day harmonic constants of the depth (settings in tide_harmonic_kwargs)",
    },
    "tide_model": {
        "tpxo9": "TPXO9 demo dataset from Ifremer",
        "fes2022b": "FES2022b ocean tide elevations from AVISO (needs your own files)",
    },
    "ellipsoid": {
        "WGS84": "Earth shape of the HEALPix grid and of every length (default)",
        "sphere": (
            "regression tests only, with a warning: WGS84 is the default and the "
            "one to use for studies"
        ),
    },
    "land_barrier": {
        "false": "the movement kernel crosses land (default)",
        "true": (
            "no probability crosses land: islands, headlands, narrow channels; "
            "needs conv_method HealpixAnalyseConv"
        ),
    },
    "sigma_min_km": {
        "null": (
            "half a cell, at least 0.6371 km (DEFAULT_SIGMA_MIN_KM) and at most half "
            "of the upper limit of the search: the search does not try movements the "
            "grid cannot resolve (default)"
        ),
        "<km>": "a number, in km: the lower bound of the sigma search, replacing that rule",
    },
    "bathy_margin_deg": {
        "<degrees>": (
            "a number of at least 0: the margin added around bbox when the "
            "bathymetry is cut, so that the cells at the edge of the study area "
            "have seabed data (default 0.1)"
        ),
    },
    "track_modes": {
        "viterbi_healpix": "highest-scoring path with the HEALPix movement kernels",
        "mode": "most probable cell at each time step",
        "mean": "mean position at each time step",
        "viterbi": "Viterbi decoding (uniform grid only)",
        "viterbi_posterior": "posterior Viterbi (mixed-level grids)",
    },
    "additional_track_quantities": {
        "speed": "speed to the previous point (km/h)",
        "distance": "distance to the previous point (km)",
    },
}


def describe_choices():
    """The table of choices as text, for ``run_demo.py --list-choices``."""
    lines = []
    for name, values in CHOICES.items():
        lines.append(f"{name}:")
        lines.extend(f"  {value}: {text}" for value, text in values.items())
    return "\n".join(lines)


def _check_choice(name, value):
    if value not in CHOICES[name]:
        raise ValueError(
            f"{name} must be one of {sorted(CHOICES[name])}, got {value!r}"
        )


@dataclass
class DemoConfig:
    variant: str
    tag_name: str = "A19124"
    tag_root: str = "https://data-taos.ifremer.fr/demo/tag/tag/"
    tag_storage_options: dict | None = None
    scratch_root: str = "./demo-results"
    storage_options: dict | None = None
    project_name: str = "pangeo-fish-demo"
    experiment: str | None = None
    overwrite: bool = False
    redo_from: str | None = None
    chunk_time: int = 1
    in_memory: bool = True
    chunk_memory_limit: int | str = "2GiB"
    copernicus_model_name: str = "cmems_mod_ibi_phy-temp_my_0.027deg_P1D-m"
    ref_url: str | None = None
    virtual_chunks: dict | None = None
    time_label: str = "auto"
    bbox: dict = field(
        default_factory=lambda: {"latitude": [46, 51.5], "longitude": [-7, 0]}
    )
    relative_depth_threshold: float = 0
    refinement_level: int = 10
    ellipsoid: str = "WGS84"
    land_barrier: bool = False
    mask_threshold: float = 0.25
    differences_std: float = 0.75
    initial_std_km: float = 0.6371
    recapture_std_km: float = 0.6371
    receiver_buffer_m: float = 2000
    maximum_speed_km_per_day: float = 60
    adjustment_factor: float = 1
    truncate: float = 5
    tolerance_km: float = 0.006371
    sigma_min_km: float | None = None
    conv_method: str = "FFTConv"
    score: str = "forward"
    sigma_split: str | None = None
    sigma_search: str = "joint"
    multivariate_xtol_km: float = 1.0
    multivariate_ftol: float = 1e-4
    multivariate_maxfev: int | None = None
    slow_speed_fraction: float = 0.5
    use_acoustic: bool = True
    use_bathymetry: bool | None = None
    use_tide: bool | None = None
    track_modes: list[str] = field(
        default_factory=lambda: ["viterbi_healpix", "mode", "mean"]
    )
    additional_track_quantities: list[str] = field(
        default_factory=lambda: ["speed", "distance"]
    )
    min_track_points: int = 2
    report: bool = False
    report_video: bool = True
    video_time_step: int = 1
    bathy_url: str = "https://data-taos.ifremer.fr/demo/database/gebco_2024_new.zarr/"
    bathy_storage_options: dict | None = None
    bathy_margin_deg: float = 0.1
    bathy_max_depth_m: float = 1000
    bathy_depth_bin_size_m: float = 2
    bathy_batch_size: int = 10000
    tide_method: str = "healpix"
    tide_model: str = "tpxo9"
    tide_model_source: str | None = None
    tpxo9_url: str = (
        "https://data-taos.ifremer.fr/demo/database/Subset_NS_EC_forTMD30_21_2_2025.nc"
    )
    tide_constants_store: str | None = None
    tide_s3_endpoint: str | None = None
    tide_constituents: list[str] | None = None
    tide_sigma_m: float = 2.0
    tide_min_samples: int = 6
    tide_harmonic_kwargs: dict | None = None

    def __post_init__(self):
        # None = the default of the variant: Complete uses bathymetry and tide and a
        # sigma per behaviour, Base uses none of them.
        complete = self.variant == "complete"
        if self.use_bathymetry is None:
            self.use_bathymetry = complete
        if self.use_tide is None:
            self.use_tide = complete
        if self.sigma_split is None:
            self.sigma_split = "tide_behaviour" if self.use_tide else "none"

    @classmethod
    def from_notebook(cls, variant, namespace):
        """Use the effective Papermill settings, excluding display-only settings."""
        return cls(
            variant=variant,
            **{
                f.name: namespace[f.name]
                for f in fields(cls)
                if f.name != "variant" and f.name in namespace
            },
        )

    def _check_tide_harmonic_kwargs(self):
        kwargs = self.tide_harmonic_kwargs
        if kwargs is None:
            return
        if not isinstance(kwargs, dict):
            raise ValueError("tide_harmonic_kwargs must be a dict or None")
        fixed = sorted({"time_step", "steps"} & set(kwargs))
        if fixed:
            raise ValueError(
                f"tide_harmonic_kwargs cannot set {fixed}: the tide store of the"
                f" demo has fixed steps of {TIDE_TIME_STEP}"
            )
        if kwargs and self.tide_method != "harmonic":
            warnings.warn(
                f"tide_harmonic_kwargs is ignored by tide_method={self.tide_method!r}",
                UserWarning,
                stacklevel=3,
            )

    def _chunk_memory_limit_bytes(self):
        """``chunk_memory_limit`` in bytes; a ``ValueError`` if it is not a size."""
        from dask.utils import parse_bytes

        limit = self.chunk_memory_limit
        message = (
            "chunk_memory_limit must be a positive number of bytes or a size such "
            f'as "2GiB" or "500MiB", got {limit!r}'
        )
        if isinstance(limit, bool) or not isinstance(limit, (int, str)):
            raise ValueError(message)
        try:
            size = parse_bytes(limit) if isinstance(limit, str) else limit
        except ValueError:
            raise ValueError(message) from None
        if size <= 0:
            raise ValueError(message)
        return size

    def validate(self):
        _check_choice("variant", self.variant)
        if self.overwrite and self.redo_from is not None:
            raise ValueError("Set only one of overwrite and redo_from")
        if self.ref_url is None:
            _check_choice("copernicus_model_name", self.copernicus_model_name)
        if self.virtual_chunks is not None and self.ref_url is None:
            raise ValueError("virtual_chunks needs ref_url (an Icechunk repository)")
        for name in (
            "time_label",
            "conv_method",
            "score",
            "sigma_split",
            "sigma_search",
        ):
            _check_choice(name, getattr(self, name))
        for mode in self.track_modes:
            _check_choice("track_modes", mode)
        for quantity in self.additional_track_quantities:
            _check_choice("additional_track_quantities", quantity)
        if self.chunk_time < 1:
            raise ValueError(
                "chunk_time must be at least 1: it is the number of time steps of a "
                "chunk, in the run store and in the computation"
            )
        if not isinstance(self.in_memory, bool):
            raise ValueError("in_memory must be true or false")
        self._chunk_memory_limit_bytes()
        if not self.multivariate_xtol_km > 0:
            raise ValueError("multivariate_xtol_km must be positive (km)")
        if not self.multivariate_ftol > 0:
            raise ValueError("multivariate_ftol must be positive")
        if self.multivariate_maxfev is not None and self.multivariate_maxfev < 1:
            raise ValueError("multivariate_maxfev must be at least 1, or null")
        if self.min_track_points < 1:
            raise ValueError("min_track_points must be at least 1")
        if self.video_time_step < 1:
            raise ValueError("video_time_step must be at least 1")
        if self.ellipsoid == "sphere":
            warnings.warn(
                'ellipsoid="sphere" is for regression tests: WGS84 is the default '
                "and the one to use for studies",
                UserWarning,
                stacklevel=2,
            )
        if self.land_barrier and self.conv_method != "HealpixAnalyseConv":
            raise ValueError(
                "land_barrier: true needs conv_method: HealpixAnalyseConv "
                f"(the other methods ignore it), got {self.conv_method}"
            )
        if self.sigma_min_km is not None and self.sigma_min_km <= 0:
            raise ValueError("sigma_min_km must be positive (km) or null")
        if not 0 < self.slow_speed_fraction <= 1:
            raise ValueError("slow_speed_fraction must be in ]0, 1]")
        if self.variant == "base" and (self.use_bathymetry or self.use_tide):
            raise ValueError(
                "Base has no bathymetry or tide: use variant complete for them"
            )
        if self.sigma_split == "tide_behaviour" and not self.use_tide:
            raise ValueError("sigma_split: tide_behaviour needs use_tide: true")
        if self.score == "final_position" and self.sigma_split != "none":
            raise ValueError(
                "score: final_position cannot fit several sigmas: set sigma_split: none"
            )
        if self.bathy_margin_deg < 0:
            raise ValueError("bathy_margin_deg must be at least 0 (degrees)")
        if self.use_bathymetry and not self.bathy_url:
            raise ValueError("Set bathy_url to use bathymetry")
        if not self.use_tide:
            return
        _check_choice("tide_method", self.tide_method)
        self._check_tide_harmonic_kwargs()
        _check_choice("tide_model", self.tide_model)
        if self.tide_model == "tpxo9" and not (
            self.tide_model_source or self.tpxo9_url
        ):
            raise ValueError("Set tpxo9_url or tide_model_source for tide_model tpxo9")
        if self.tide_constants_store and (
            self.tide_model != "fes2022b" or self.tide_model_source
        ):
            raise ValueError("Select FES2022b and specify only one tide source")
        if self.tide_constituents is not None and (
            self.tide_model != "fes2022b" or not self.tide_constituents
        ):
            raise ValueError("tide_constituents must be a nonempty list for FES2022b")
        if self.tide_model == "fes2022b":
            if self.ellipsoid != "WGS84":
                raise ValueError('FES2022b requires ellipsoid="WGS84"')
            if not self.tide_constants_store and (
                not self.tide_model_source
                or not Path(self.tide_model_source).expanduser().is_file()
            ):
                raise ValueError(
                    "Set tide_model_source to your FES2022b NetCDF or set tide_constants_store"
                )
        if find_spec("pyfes") is None:
            raise ImportError(
                "The tide evidence needs pyfes: conda install -c conda-forge pyfes"
            )


class DemoRun:
    """One configured demo run, with stages shared by notebooks and batch jobs."""

    #: folder of the figures and the video, set by ``run`` when ``report`` is true
    report_folder = None

    def __init__(self, config):
        from pint_xarray import unit_registry as ureg

        from pangeo_fish import runstore
        from pangeo_fish.sigma import DEFAULT_SIGMA_MIN_KM
        from pangeo_fish.utils import cell_size_km

        config.validate()
        self.config = config
        self.receiver_buffer = ureg.Quantity(config.receiver_buffer_m, "m")
        self.maximum_speed = ureg.Quantity(config.maximum_speed_km_per_day, "km / day")
        # lower bound of the sigma search: half a cell, never below the default
        # lower bound of the library; sigma_min_km replaces both
        half_cell_km = cell_size_km(config.refinement_level, config.ellipsoid) / 2
        self.grid_sigma_min_km = (
            max(DEFAULT_SIGMA_MIN_KM, half_cell_km)
            if config.sigma_min_km is None
            else config.sigma_min_km
        )
        self.dims = list(DIMS)
        self.chunks = {"time": config.chunk_time, "cells": -1}
        evidence = "_".join(
            ["temp"]
            + [
                name
                for name, used in (
                    ("acoustic", config.use_acoustic),
                    ("bathy", config.use_bathymetry),
                    ("tide", config.use_tide),
                )
                if used
            ]
        )
        # a run is only added to: settings that change the fit get their own name
        if config.score == "final_position":
            evidence += "_finalpos"
        if config.use_tide and config.sigma_split == "none":
            evidence += "_onesigma"
        if config.land_barrier:
            evidence += "_landbarrier"
        # the default method adds no suffix
        if config.conv_method != DemoConfig.conv_method:
            evidence += f"_{config.conv_method}"
        self.experiment = config.experiment or runstore.experiment_id(
            f"level{config.refinement_level}", evidence
        )
        self.target_root = runstore.run_path(
            f"{config.scratch_root}/{config.project_name}.zarr",
            config.tag_name,
            self.experiment,
        )

    def prepare(self):
        from pangeo_fish import runstore, storage

        s = self.config
        storage.DEFAULT_TIME_CHUNK = s.chunk_time
        return runstore.prepare_run(
            self.target_root,
            overwrite=s.overwrite,
            redo_from=s.redo_from,
            storage_options=s.storage_options,
        )

    def authenticate(self):
        if self.config.ref_url is None:
            import copernicusmarine

            if not copernicusmarine.login(check_credentials_valid=True):
                raise RuntimeError(
                    "No valid Copernicus Marine credentials. Run `copernicusmarine login` "
                    "in a terminal or configure the job's credentials before running the demo."
                )

    def load_tag(self):
        from pangeo_fish.helpers import load_tag

        s = self.config
        tag, tag_log, time_slice = load_tag(
            tag_root=s.tag_root,
            tag_name=s.tag_name,
            storage_options=s.tag_storage_options,
        )
        if s.variant == "complete" and {"Depth", "Temp"}.issubset(tag["dst"].data_vars):
            names = {"Depth": "pressure", "Temp": "temperature"}
            dst = tag["dst"].to_dataset().rename(names)
            dst["pressure"] = -dst["pressure"]
            tag["dst"] = dst
            tag_log = tag_log.rename(names)
            tag_log["pressure"] = -tag_log["pressure"]
        return tag, tag_log, time_slice

    def load_model(self, tag_log, time_slice):
        from pangeo_fish.helpers import load_model

        s = self.config
        return load_model(
            uri=s.ref_url,
            tag_log=tag_log,
            time_slice=time_slice,
            bbox=s.bbox | {"max_depth": tag_log["pressure"].max()},
            chunk_time=s.chunk_time,
            remote_options={},
            copernicus_model_name=s.copernicus_model_name,
            virtual_chunks=s.virtual_chunks,
            time_label=s.time_label,
        )

    #: text of the library error when the label convention of the model is unknown
    #: (``pangeo_fish.time_steps._auto_label``); the other time step errors are not
    #: about the label and are not rewritten
    _UNKNOWN_LABEL = "label convention of the time axis cannot be determined"

    def _explain_time_step_error(self, error):
        """With ``auto``, the error of an unknown label that asks for ``time_label``.

        None for every other time step error: it is raised as it is.
        """
        from pangeo_fish.time_steps import TimeStepError

        s = self.config
        if s.time_label != "auto" or self._UNKNOWN_LABEL not in str(error):
            return None
        source = s.ref_url or s.copernicus_model_name
        return TimeStepError(
            f"{error}. In the demo configuration set time_label to 'start', "
            "'center' or 'end' (where the time label of the model sits in its "
            f"step; see the docs page 'Time steps'): {source} has no time_bnds "
            "and no verified label convention"
        )

    def temperature_difference(self, model, tag_log):
        from pangeo_fish.helpers import compute_diff
        from pangeo_fish.time_steps import TimeStepError

        s = self.config
        try:
            difference, _ = compute_diff(
                reference_model=model,
                tag_log=tag_log,
                relative_depth_threshold=s.relative_depth_threshold,
                chunk_time=s.chunk_time,
                time_label=s.time_label,
            )
        except TimeStepError as error:
            explained = self._explain_time_step_error(error)
            if explained is None:
                raise
            raise explained from error
        return difference.compute()

    def regrid(self, difference):
        from pangeo_fish.helpers import regrid_dataset_hpresample

        s = self.config
        regridded, info = regrid_dataset_hpresample(
            ds=difference,
            refinement_level=s.refinement_level,
            ellipsoid=s.ellipsoid,
            dims=self.dims,
            mask_threshold=s.mask_threshold,
        )
        return regridded, info | {"bbox": s.bbox}

    def temperature(self, tag, difference):
        from pangeo_fish.helpers import compute_emission_pdf

        s = self.config
        emission, _ = compute_emission_pdf(
            diff_ds=difference,
            events_ds=tag["tagging_events"].ds,
            differences_std=s.differences_std,
            initial_std=s.initial_std_km,
            recapture_std=s.recapture_std_km,
            dims=self.dims,
            chunk_time=s.chunk_time,
        )
        return emission

    def acoustic(self, tag, emission):
        from pangeo_fish.helpers import compute_acoustic_pdf

        s = self.config
        pdf, _ = compute_acoustic_pdf(
            emission_ds=emission,
            tag=tag,
            receiver_buffer=self.receiver_buffer,
            chunk_time=s.chunk_time,
            dims=self.dims,
        )
        return pdf.persist()

    def open_bathymetry(self):
        import xarray as xr

        s = self.config
        bathy = xr.open_dataset(
            s.bathy_url,
            engine="zarr",
            chunks={},
            storage_options=s.bathy_storage_options,
            consolidated=True,
        )
        axes = {"lat": "latitude", "lon": "longitude"}
        return bathy.rename(
            {old: new for old, new in axes.items() if old in bathy.coords}
        )

    def subset_bathymetry(self, bathy):
        margin = self.config.bathy_margin_deg
        return bathy.sel(
            {
                dim: slice(bounds[0] - margin, bounds[1] + margin)
                for dim, bounds in self.config.bbox.items()
            }
        )

    def bathymetry_histogram(self, subset):
        from pangeo_fish.bathy import compute_healpix_histogram_region_bin_size

        s = self.config
        return compute_healpix_histogram_region_bin_size(
            subset,
            nside=2**s.refinement_level,
            max_depth_m=s.bathy_max_depth_m,
            depth_bin_size=s.bathy_depth_bin_size_m,
            ellipsoid=s.ellipsoid,
        )

    def bathymetry(self, histogram, model, tag_log):
        from pangeo_fish.bathy import batch_compute_pdf_bathy
        from pangeo_fish.time_steps import (
            TimeStepError,
            hmm_time_steps,
            reshape_by_steps,
        )

        # the HMM steps of the temperature term (compute_diff makes the same call)
        try:
            steps = hmm_time_steps(model, time_label=self.config.time_label)
        except TimeStepError as error:
            explained = self._explain_time_step_error(error)
            if explained is None:
                raise
            raise explained from error
        observations = reshape_by_steps(tag_log, steps)
        weights = batch_compute_pdf_bathy(
            histogram,
            observations.chunk({"time": self.config.chunk_time}),
            self.target_root,
            batch_size=self.config.bathy_batch_size,
        )
        return weights / weights.sum(dim="cells", skipna=True)

    def detect_tide(self, tag_log):
        from pangeo_fish.tide import detect_tide

        return detect_tide(tag_log, self.config.tag_name)

    def open_tide_file(self):
        import fsspec

        s = self.config
        if s.tide_constants_store:
            return None
        source = s.tide_model_source or s.tpxo9_url
        if s.tide_model == "fes2022b":
            source = str(Path(source).expanduser())
        if source.startswith(("https://", "http://", "s3://")):
            source = f"simplecache::{source}"
        return fsspec.open_local(source)

    def tide_constants(self, path, cell_ids):
        from pangeo_fish.tide_healpix import (
            PHASE_CONVENTION,
            constants_to_healpix,
            fes2022b_constants_to_healpix,
            latlon_constants_from_tmd,
            open_harmonic_constants,
        )

        s = self.config
        if s.tide_constants_store:
            options = None
            if s.tide_constants_store.startswith("s3://"):
                options = {"config_kwargs": {"s3": {"addressing_style": "path"}}}
                if s.tide_s3_endpoint:
                    options["endpoint_url"] = s.tide_s3_endpoint
            with open_harmonic_constants(
                s.tide_constants_store,
                cell_ids=cell_ids,
                constituents=s.tide_constituents,
                storage_options=options,
                ellipsoid="WGS84",
                require_all_cells=True,
            ) as stored:
                if stored.attrs.get("tide_model") != s.tide_model:
                    raise ValueError(f"Expected harmonic constants from {s.tide_model}")
                for name in ("tide_real", "tide_imag"):
                    attrs = stored[name].attrs
                    if (
                        attrs.get("units") != "m"
                        or attrs.get("phase_convention") != PHASE_CONVENTION
                    ):
                        raise ValueError(
                            f"Unexpected units or phase convention for {name}"
                        )
                return stored.load()
        if s.tide_model == "fes2022b":
            return fes2022b_constants_to_healpix(
                path, cell_ids, constituents=s.tide_constituents
            )
        return constants_to_healpix(
            latlon_constants_from_tmd(path, bbox=s.bbox), cell_ids
        )

    def tide(self, tag_test, tide_file, subset_bathy, cell_ids):
        from pangeo_fish.tide import check_tide_method, check_tide_sigma
        from pangeo_fish.tide_healpix import (
            cell_bathymetry,
            harmonic_tide_likelihood,
            pedersen_tide_likelihood,
            still_tag_tide_likelihood,
            write_tide_pdf_healpix,
        )

        s = self.config
        check_tide_method(s.tide_method)
        check_tide_sigma(s.tide_method, s.tide_sigma_m)
        constants = self.tide_constants(tide_file, cell_ids)
        if s.tide_method == "harmonic":
            # A swimming fish: all the depth samples, not only the windows that
            # detect_tide flags for a fish lying still on the bottom. The output
            # steps are the daily HMM steps (the method's own default is hourly);
            # validate() refuses time_step and steps in tide_harmonic_kwargs.
            likelihood = harmonic_tide_likelihood(
                tag_test.depth.to_series(),
                constants,
                time_step=TIDE_TIME_STEP,
                **(s.tide_harmonic_kwargs or {}),
            )
        elif s.tide_method == "pedersen":
            bathy_cells = cell_bathymetry(subset_bathy.elevation, cell_ids)
            likelihood = pedersen_tide_likelihood(
                tag_test.depth.to_series(),
                constants,
                bathy_cells.water_column,
                tide_found=tag_test.tide_found.to_series(),
                rmse=tag_test.rmse_tide.to_series(),
                window_hours=tag_test.attrs["tideFL"],
                bathy_variance=bathy_cells.bathy_variance,
                time_step=TIDE_TIME_STEP,
            )
        else:
            likelihood = still_tag_tide_likelihood(
                tag_test.depth.to_series(),
                constants,
                sigma=s.tide_sigma_m,
                valid=(tag_test.tide_found > 0).to_series(),
                min_samples=s.tide_min_samples,
                time_step=TIDE_TIME_STEP,
            )
        # The flag of the step [T, T + step) is labelled by its start T, as the
        # likelihood and the HMM steps are (the likelihood floors the times of the
        # tag to the step from the epoch, as ``origin="epoch"`` does here).
        behaviour = tag_test.behav_found.resample(
            time=TIDE_TIME_STEP, origin="epoch"
        ).max()
        write_tide_pdf_healpix(
            likelihood,
            self.target_root,
            behav_found=behaviour,
            storage_options=s.storage_options,
        )

    def merge_tide(self):
        from pangeo_fish import runstore
        from pangeo_fish.tide import merge_tide_with_total

        s = self.config
        terms, _, _ = merge_tide_with_total(
            self.target_root, s.storage_options, save=True
        )
        terms["pdf_tide"] = terms["pdf_tide"].clip(min=0)
        attrs = {"tide_method": s.tide_method, "tide_model": s.tide_model}
        terms.attrs.update(attrs)
        runstore.write_run_attrs(
            self.target_root, attrs, storage_options=s.storage_options
        )
        return terms

    def combine(self, terms):
        from pangeo_fish.helpers import normalize_pdf

        combined, _ = normalize_pdf(ds=terms, chunks=self.chunks, dims=self.dims)
        self.write_step(combined, "combined")
        return combined

    def sigma_min_km_from_grid(self, emission, speed_km_per_day):
        """Lower bound of the sigma search, in km: the grid and the time step set it.

        The same bound is used for every ``conv_method``. By default it is half a
        cell, at least ``DEFAULT_SIGMA_MIN_KM``, and at most half of the upper limit
        of the search (so the lower bound stays below it at small time steps);
        ``sigma_min_km`` replaces the whole rule.
        """
        if self.config.sigma_min_km is not None:
            return self.config.sigma_min_km
        from pangeo_fish.utils import temporal_resolution

        step = temporal_resolution(emission["time"]).pint.quantify().pint.to("day")
        upper_km = (
            speed_km_per_day
            * float(step.pint.magnitude)
            * self.config.adjustment_factor
        )
        return min(self.grid_sigma_min_km, SIGMA_MIN_UPPER_SHARE * upper_km)

    def prepare_two_sigma(self):
        import numpy as np

        from pangeo_fish import runstore
        from pangeo_fish.helpers import stamp_parameter_indices_from_mask

        s = self.config
        if s.sigma_split != "tide_behaviour":
            raise ValueError('prepare_two_sigma needs sigma_split: "tide_behaviour"')
        fit_root = runstore.prepare_run(
            runstore.variant_path(self.target_root, "two_sigma"),
            overwrite=s.overwrite or s.redo_from is not None,
            storage_options=s.storage_options,
        )
        emission = self.open_step("combined").chunk(self.chunks)
        tide = runstore.open_source(
            self.target_root, "sources/tide", storage_options=s.storage_options
        )
        mask = tide.behav_found.reindex(time=emission.time, fill_value=0).values
        mask = (mask > 0).astype(np.int8)
        pdf = stamp_parameter_indices_from_mask(
            pdf=emission,
            mask=mask,
            sigma_bounds_dict={
                0: (0, self.maximum_speed),
                1: (0, self.maximum_speed * s.slow_speed_fraction),
            },
        )
        return fit_root, pdf, mask

    def fit(self, emission, *, fit_root=None, resampling_info=None):
        from pangeo_fish import runstore
        from pangeo_fish.helpers import optimize_pdf

        s = self.config
        split = fit_root is not None
        speed = s.maximum_speed_km_per_day * (s.slow_speed_fraction if split else 1)
        result = optimize_pdf(
            ds=emission,
            sigma_min=self.sigma_min_km_from_grid(emission, speed),
            adjustment_factor=s.adjustment_factor,
            truncate=s.truncate,
            maximum_speed=self.maximum_speed,
            tolerance=s.tolerance_km,
            dims=self.dims,
            multivariate=split and s.sigma_search == "joint",
            multivariate_xtol=s.multivariate_xtol_km,
            multivariate_ftol=s.multivariate_ftol,
            multivariate_maxfev=s.multivariate_maxfev,
            final=s.score == "final_position",
            land_barrier=s.land_barrier,
            save_parameters=True,
            storage_options=s.storage_options,
            target_root=fit_root or self.target_root,
            conv_method=s.conv_method,
            in_memory=s.in_memory,
            chunk_memory_limit=s.chunk_memory_limit,
        )
        if split:
            parameters, updated_emission = result
            updated_emission.attrs.pop("sigma_bounds", None)
            runstore.write_step(
                updated_emission,
                fit_root,
                "combined",
                storage_options=s.storage_options,
            )
            runstore.write_resampling_info(
                fit_root, resampling_info, storage_options=s.storage_options
            )
            return parameters
        return result

    def states(self, fit_root=None):
        from pangeo_fish.helpers import compute_states

        s = self.config
        return compute_states(
            target_root=fit_root or self.target_root,
            storage_options=s.storage_options,
            chunks=self.chunks,
            save=True,
            in_memory=s.in_memory,
            chunk_memory_limit=s.chunk_memory_limit,
        )

    def decode(self, fit_root=None):
        from pangeo_fish.helpers import decode_trajectories

        s = self.config
        return decode_trajectories(
            target_root=fit_root or self.target_root,
            storage_options=s.storage_options,
            chunks=self.chunks,
            track_modes=s.track_modes,
            additional_track_quantities=s.additional_track_quantities,
            save=True,
        )

    def open_step(self, name):
        from pangeo_fish import runstore

        return runstore.open_step(
            self.target_root, name, storage_options=self.config.storage_options
        )

    def write_step(self, dataset, name):
        from pangeo_fish import runstore

        return runstore.write_step(
            dataset, self.target_root, name, storage_options=self.config.storage_options
        )

    def write_tag_record(self, tag):
        """Write the tag's own record (``tag_time``, ``tag_temperature``, ``tag_depth``).

        A viewer such as GridLook shows it next to the run. The step is kept when
        the run already has it (``redo_from`` of a later step), as a run is only
        added to.
        """
        from pangeo_fish import runstore

        s = self.config
        stored = runstore.open_step(
            self.target_root, "tag_record", storage_options=s.storage_options
        )
        if stored is not None:
            return None
        return runstore.write_tag_record(
            tag["dst"].to_dataset(),
            self.target_root,
            source=f"{s.tag_name}/dst.csv",
            storage_options=s.storage_options,
        )

    def open_model_difference(self):
        from pangeo_fish.helpers import open_diff_dataset

        return open_diff_dataset(
            target_root=self.target_root, storage_options=self.config.storage_options
        )

    def make_report(self, fit_root, trajectories, tag, tag_log):
        """Write the figures and the video of the decoded run in its files folder.

        It calls the helpers of the notebooks: the tag plot, the track comparison,
        the credible-region maps and the video of the distributions. The folder is
        ``pangeo_fish.runstore.files_root`` of the fitted run; its path is returned.
        """
        import matplotlib.pyplot as plt
        import numpy as np

        from pangeo_fish import runstore
        from pangeo_fish.helpers import (
            cell_areas_km2,
            credible_region,
            credible_region_table,
            open_distributions,
            plot_credible_sheet,
            plot_credible_track,
            plot_tag,
            plot_trajectories,
            render_distributions,
        )

        s = self.config
        root = fit_root or self.target_root
        folder = Path(runstore.files_root(root))
        folder.mkdir(parents=True, exist_ok=True)
        plot_tag(
            tag=tag,
            tag_log=tag_log,
            save_html=True,
            storage_options=s.storage_options,
            target_root=root,
        )
        plot_trajectories(
            target_root=f"{root}",
            track_modes=s.track_modes,
            storage_options=s.storage_options,
            save_html=True,
        )
        states = self.states(fit_root)
        grid = states.assign(mask=self.open_step("combined")["mask"])
        viterbi = trajectories.get_trajectory("viterbi_healpix")
        region = credible_region(states["states"], mass=0.95, area=cell_areas_km2(grid))
        credible_region_table(grid, region, viterbi).to_csv(
            folder / "credible_region.csv"
        )
        figure = plot_credible_track(grid, region, viterbi)
        figure.savefig(folder / "credible_track.png", dpi=130, bbox_inches="tight")
        plt.close(figure)
        t0 = grid["time"].values[0]
        figure = plot_credible_sheet(
            grid, region, viterbi, start=t0, end=t0 + np.timedelta64(13, "D")
        )
        figure.savefig(folder / "credible_sheet.png", dpi=130, bbox_inches="tight")
        plt.close(figure)
        if s.report_video:
            data = open_distributions(
                target_root=root,
                storage_options=s.storage_options,
                chunks=self.chunks,
                chunk_time=s.chunk_time,
            )
            lon_2d, lat_2d = np.meshgrid(
                data["longitude"].values, data["latitude"].values
            )
            data = data.rename({"latitude": "y", "longitude": "x"}).assign_coords(
                longitude=(("y", "x"), lon_2d), latitude=(("y", "x"), lat_2d)
            )
            frames = folder / "frames"
            try:
                render_distributions(
                    data=data,
                    output_path=f"{folder}/states",
                    xlim=s.bbox["longitude"],
                    ylim=s.bbox["latitude"],
                    time_step=s.video_time_step,
                    extension="mp4",
                    frames_dir=f"{folder}/frames",
                    remove_frames=True,
                    storage_options=s.storage_options,
                )
            except ImportError as error:
                warnings.warn(
                    f"The video was not written: {error} (install imageio[ffmpeg])",
                    UserWarning,
                    stacklevel=2,
                )
            if frames.is_dir() and not any(frames.iterdir()):
                frames.rmdir()
        return str(folder)

    def run(self):
        """Execute through trajectory decoding and return the fitted run and tracks."""
        from pangeo_fish import runstore

        s = self.config
        self.authenticate()
        self.prepare()
        tag, tag_log, time_slice = self.load_tag()
        self.write_tag_record(tag)
        model = self.load_model(tag_log, time_slice)
        difference = self.temperature_difference(model, tag_log)
        runstore.write_source(
            difference,
            self.target_root,
            "model_grid",
            storage_options=s.storage_options,
        )
        difference = self.open_model_difference()
        regridded, info = self.regrid(difference)
        runstore.write_resampling_info(
            self.target_root, info, storage_options=s.storage_options
        )
        self.write_step(regridded.chunk(self.chunks), "diff")
        emission = self.temperature(tag, self.open_step("diff"))
        self.write_step(emission.chunk(self.chunks).persist(), "emission")
        if s.use_acoustic:
            self.write_step(self.acoustic(tag, self.open_step("emission")), "acoustic")
        if s.use_bathymetry or s.use_tide:
            subset = self.subset_bathymetry(self.open_bathymetry())
        if s.use_bathymetry:
            histogram = self.bathymetry_histogram(subset)
            self.write_step(
                self.bathymetry(histogram, model, tag_log).compute(), "bathy"
            )
        if s.use_tide:
            terms = runstore.open_terms(
                self.target_root, storage_options=s.storage_options
            )
            self.tide(
                self.detect_tide(tag_log), self.open_tide_file(), subset, terms.cell_ids
            )
            self.merge_tide()
        self.combine(
            runstore.open_terms(self.target_root, storage_options=s.storage_options)
        )
        fit_root = None
        if s.sigma_split == "tide_behaviour":
            fit_root, emission, _ = self.prepare_two_sigma()
        else:
            emission = self.open_step("combined").chunk(self.chunks)
        self.fit(emission, fit_root=fit_root, resampling_info=info)
        self.states(fit_root)
        trajectories = self.decode(fit_root)
        if s.report:
            self.report_folder = self.make_report(fit_root, trajectories, tag, tag_log)
        return fit_root or self.target_root, trajectories
