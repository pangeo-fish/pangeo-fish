import os
from dataclasses import asdict, dataclass, replace

import dask
import movingpandas as mpd
import numpy as np
import xarray as xr
import zarr
from tlz.functoolz import compose_left, curry, pipe
from tlz.itertoolz import first
from zarr.abc.store import Store
from zarr.storage import LocalStore

from pangeo_fish import tracks, utils
from pangeo_fish.hmm.decode import mean_track, modal_track, viterbi, viterbi2
from pangeo_fish.hmm.filter import forward_backward_chunked, score
from pangeo_fish.lengths import length_to_km
from pangeo_fish.storage import _with_dggs_attrs


def _same_values(source, stored):
    """Whether the lazy variables of ``source`` hold the values of ``stored``.

    The comparison reads one chunk along the first dimension of each variable at a
    time, from both sides. Variables in memory are not compared (the dask token
    hashes their data).
    """
    for name, variable in source.data_vars.items():
        if variable.chunks is None:
            continue
        if name not in stored.data_vars or stored[name].dims != variable.dims:
            return False
        if variable.ndim == 0:
            blocks = [{}]
        else:
            dim = variable.dims[0]
            starts = np.cumsum((0,) + variable.chunks[0][:-1]).tolist()
            blocks = [
                {dim: slice(start, start + size)}
                for start, size in zip(starts, variable.chunks[0])
            ]
        for block in blocks:
            a = variable.isel(block).values
            b = stored[name].isel(block).values
            if a.shape != b.shape:
                return False
            equal_nan = a.dtype.kind in "fc" and b.dtype.kind in "fc"
            if not np.array_equal(a, b, equal_nan=equal_nan):
                return False
    return True


def _cache_store(cache):
    if isinstance(cache, (str, os.PathLike)):
        return LocalStore(cache)
    if isinstance(cache, Store):
        return cache
    raise TypeError("cache must be a local path or a Zarr store")


@dataclass
class CachedEstimator:
    """Estimator to train and predict gaussian random walk hidden markov models

    This estimator caches intermediate data to a zarr store, allowing it to compute tracks
    that wouldn't fit into memory otherwise, even on very big machines.

    The emission (``X.fillna(0)``) is written once to the group ``emission`` of the
    cache and reused as long as the data does not change, so the sigma search does
    not write it again for every sigma. A dask token kept in the attributes of the
    cache tells when the dataset changed, but the token of a lazy variable names its
    tasks, not the data behind them (a store changed in place keeps its token): the
    values of the lazy variables are therefore compared with the cached ones, one
    chunk along time at a time (one read of the source per call, no write), before
    the cache is reused. The filters then read the cache one chunk along time at a
    time (the same code as :py:class:`ChunkedEstimator`:
    :py:func:`pangeo_fish.hmm.filter.score` and
    :py:func:`pangeo_fish.hmm.filter.forward_backward_chunked`); the score writes
    nothing, ``predict_proba`` writes its arrays to the group ``forward_backward``.

    Parameters
    ----------
    predictor_factory : callable
        Factory for the predictor class. It expects the parameter ("sigma") as a keyword
        argument and returns the predictor instance.
    sigma : float, optional
        The primary model parameter: the standard deviation of the distance
        per time step traveled by the fish, in km (a number or a pint length).
    cache : str or zarr.Store
        Zarr store to write intermediate results to.
    """

    predictor_factory: callable
    sigma: float | None = None

    cache: str | os.PathLike | Store | None = None
    progress: bool = False

    def __post_init__(self):
        # km, or a pint length; a bare number below 0.1 km (radians?) is refused
        if self.sigma is not None:
            self.sigma = length_to_km(self.sigma)

    def to_dict(self):
        exclude = {"cache", "progress", "predictor_factory"}

        return {k: v for k, v in asdict(self).items() if k not in exclude}

    def set_params(self, **params):
        """Set the parameters on a new instance

        Parameters
        ----------
        params : dict
            Mapping of parameter name to new value.

        """
        return replace(self, **params)

    def _dims(self, X, spatial_dims, temporal_dims):
        if spatial_dims is None:
            spatial_dims = utils._detect_spatial_dims(X)
        if temporal_dims is None:
            temporal_dims = utils._detect_temporal_dims(X)
        return temporal_dims + spatial_dims

    def _cached_emission(self, X, cache_store, dims):
        """The emission written to the group ``emission`` of the cache, read lazily.

        It is written only when the cache holds no emission or another one: another
        token, or other values in the lazy variables (see the class docstring).
        """
        X_ = _with_dggs_attrs(X).transpose(*dims)
        token = dask.base.tokenize(X_)
        root = zarr.open_group(
            cache_store, mode="a", zarr_format=2, use_consolidated=False
        )
        current = root.attrs.get("emission_token") == token and "emission" in root
        if current:
            current = _same_values(
                X_,
                xr.open_zarr(
                    cache_store, group="emission", consolidated=False, chunks={}
                ),
            )
        if not current:
            X_.to_zarr(
                cache_store,
                group="emission",
                mode="w",
                consolidated=False,
                zarr_format=2,
            )
            root = zarr.open_group(
                cache_store, mode="a", zarr_format=2, use_consolidated=False
            )
            root.attrs["emission_token"] = token
        return xr.open_zarr(
            cache_store, group="emission", consolidated=False, chunks={}
        )

    def _predictor_indices(self, emission):
        # one sigma: every transition uses the same predictor
        return np.zeros(emission.sizes[emission["pdf"].dims[0]], dtype=np.int32)

    def _score(self, X, *, cache, spatial_dims=None, temporal_dims=None, progress=None):
        if self.sigma is None:
            raise ValueError("unset sigma, cannot run the filter")

        cache_store = _cache_store(cache)

        if progress is None:
            progress = self.progress

        dims = self._dims(X, spatial_dims, temporal_dims)
        emission = self._cached_emission(X, cache_store, dims)

        # -log P(emission[1:]): the normalization of step 0 does not depend on sigma
        with np.errstate(divide="ignore"):
            value = score(
                emission=emission["pdf"].data,
                mask=emission["mask"].data,
                initial_probability=emission["initial"].data,
                predictor_indices=self._predictor_indices(emission),
                predictors=[self.predictor_factory(sigma=self.sigma)],
                include_first=False,
                empty_value=np.inf,
                progress=progress,
            )
        return value if not np.isnan(value) else np.inf

    def _forward_backward_algorithm(
        self, X, cache, *, spatial_dims=None, temporal_dims=None, progress=None
    ):
        if self.sigma is None:
            raise ValueError("unset sigma, cannot run the filter")

        cache_store = _cache_store(cache)

        if progress is None:
            progress = self.progress

        dims = self._dims(X, spatial_dims, temporal_dims)
        emission = self._cached_emission(X, cache_store, dims)

        root = zarr.open_group(
            cache_store, mode="a", zarr_format=2, use_consolidated=False
        )
        smoothed, predictions = forward_backward_chunked(
            emission=emission["pdf"].data,
            mask=emission["mask"].data,
            initial_probability=emission["initial"].data,
            predictor_indices=self._predictor_indices(emission),
            predictors=[self.predictor_factory(sigma=self.sigma)],
            scratch=root.create_group("forward_backward", overwrite=True),
            backward_predictions=True,
            progress=progress,
        )

        return xr.Dataset(
            {
                "states": emission["pdf"].copy(data=smoothed),
                "predictions": emission["pdf"].copy(data=predictions),
            }
        )

    def predict_proba(
        self, X, *, cache=None, spatial_dims=None, temporal_dims=None, progress=None
    ):
        """Predict the state probabilities

        This is done by applying the forward-backward algorithm to the data.

        Parameters
        ----------
        X : xarray.Dataset
            The emission probability maps. The dataset should contain these variables:

            - ``initial``, the initial probability map
            - ``pdf``, the emission probabilities
            - ``mask``, a mask to select ocean pixels

        cache : str, pathlib.Path or zarr.Store
            Path to the cache store. Used to compute the state probabilities with nearly
            constant memory usage.
        spatial_dims : list of hashable, optional
            The spatial dimensions of the dataset.
        temporal_dims : list of hashable, optional
            The temporal dimensions of the dataset.

        Returns
        -------
        state_probabilities : xarray.Dataset
            The ``states`` (smoothed) and the backward ``predictions``, read lazily
            from the cache.

        Notes
        -----
        The convolution implementation does not allow skipping nan values. Thus, we
        replace these with zeroes, apply the filter, and at the end revert back to nans.
        """
        if cache is None and self.cache is None:
            raise ValueError("need to provide the cache file")
        elif cache is None:
            cache = self.cache

        state = self._forward_backward_algorithm(
            X.fillna(0),
            cache=cache,
            spatial_dims=spatial_dims,
            temporal_dims=temporal_dims,
            progress=progress,
        )
        return state.where(X["mask"])

    def score(
        self, X, *, cache=None, spatial_dims=None, temporal_dims=None, progress=None
    ):
        """Score the fit of the selected model to the data

        Apply the forward-backward algorithm to the given data, then return the
        negative logarithm of the normalization factors.

        Parameters
        ----------
        X : xarray.Dataset
            The emission probability maps. The dataset should contain these variables:

            - ``pdf``, the emission probabilities
            - ``mask``, a mask to select ocean pixels
            - ``initial``, the initial probability map

        spatial_dims : list of hashable, optional
            The spatial dimensions of the dataset.
        temporal_dims : list of hashable, optional
            The temporal dimensions of the dataset.

        Returns
        -------
        score : float
            The score for the fit with the current parameters.
        """
        if cache is None and self.cache is None:
            raise ValueError("need to provide the cache file")
        elif cache is None:
            cache = self.cache

        return self._score(
            X.fillna(0),
            cache=cache,
            spatial_dims=spatial_dims,
            temporal_dims=temporal_dims,
            progress=progress,
        )

    def decode(
        self,
        X,
        states=None,
        *,
        mode="viterbi",
        spatial_dims=None,
        temporal_dims=None,
        progress=False,
        additional_quantities=["distance", "speed"],
    ):
        """Decode the state sequence from the selected model and the data

        Parameters
        ----------
        X : xarray.Dataset
            The emission probability maps. The dataset should contain these variables:

            - ``pdf``, the emission probabilities
            - ``mask``, a mask to select ocean pixels
            - ``initial``, the initial probability map
            - ``final``, the final probability map (optional)

        states : xarray.Dataset, optional
            The precomputed state probability maps. The dataset should contain these variables:

            - ``states``, the state probabilities

        mode : str or list of str, default: "viterbi"
            The decoding method. Can be one of:

            - ``"mean"``: use the centroid of the state probabilities as decoded state
            - ``"mode"``: use the maximum of the state probabilities as decoded state
            - ``"viterbi"``: use the viterbi algorithm to determine the most probable states

            If a list of methods is given, decode using all methods in sequence.
        additional_quantities : None or list of str, default: ["distance", "speed"]
            Additional quantities to compute from the decoded tracks. Use ``None`` or an
            empty list to not compute anything.

            Possible values are:

            - ``"distance"``: distance to the previous track point in ``[km]``
            - ``"speed"``: average speed for the movement from the previous to the current
                track point, in ``[km/h]``

        spatial_dims : list of hashable, optional
            The spatial dimensions of the dataset.
        temporal_dims : list of hashable, optional
            The temporal dimensions of the dataset.
        """

        def maybe_compute_states(data):
            X, states = data

            if states is None:
                return self.predict_proba(
                    X, spatial_dims=spatial_dims, temporal_dims=temporal_dims
                )

            return states

        decoders = {
            "mean": compose_left(maybe_compute_states, mean_track),
            "mode": compose_left(maybe_compute_states, modal_track),
            "viterbi": compose_left(first, curry(viterbi, sigma=self.sigma)),
            "viterbi2": compose_left(first, curry(viterbi2, sigma=self.sigma)),
        }

        if not isinstance(mode, list):
            modes = [mode]
        else:
            modes = mode

        if len(modes) == 0:
            raise ValueError("need at least one mode")

        wrong_modes = [mode for mode in modes if mode not in decoders]
        if wrong_modes:
            raise ValueError(
                f"unknown {'mode' if len(modes) == 1 else 'modes'}: "
                + (mode if len(modes) == 1 else ", ".join(repr(mode) for mode in modes))
                + "."
                + " Choose one of {{{', '.join(sorted(decoders))}}}."
            )

        def maybe_show_progress(modes):
            if not progress:
                return modes

            return utils.progress_status(modes)

        decoded = [
            pipe(
                [X, states],
                decoders.get(mode),
                lambda x: x.compute(),
                curry(tracks.to_trajectory, name=mode),
                curry(tracks.additional_quantities, quantities=additional_quantities),
            )
            for mode in maybe_show_progress(modes)
        ]

        if len(decoded) > 1:
            return mpd.TrajectoryCollection(decoded)

        return decoded[0]
