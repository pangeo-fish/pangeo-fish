import atexit
import shutil
import tempfile
from dataclasses import dataclass

import zarr

from pangeo_fish import utils
from pangeo_fish.hmm.estimator.eager import EagerEstimator
from pangeo_fish.hmm.filter import forward_backward_chunked
from pangeo_fish.hmm.prediction import Predictor


def _remove_at_exit(path):
    atexit.register(shutil.rmtree, path, ignore_errors=True)


@dataclass
class ChunkedEstimator(EagerEstimator):
    """Estimator for emissions that do not fit in memory

    The same model and the same results as :py:class:`EagerEstimator`, for a
    dask-backed emission (for example the ``pdf_combined`` of a run opened lazily
    with :py:func:`pangeo_fish.runstore.open_step`). The emission is read one chunk
    along time at a time, so one chunk along time (all the cells) has to fit in
    memory, not the whole emission.

    - ``score`` and ``score_final_pos`` (the sigma search) write nothing: they keep
      the previous state and the normalizations only.
    - ``predict_proba`` writes the forward predictions, the filtered and the
      smoothed states to a Zarr group (``scratch``), one chunk along time at a
      time, and returns the smoothed states read lazily from there.

    Parameters
    ----------
    predictor_factory, sigma, spatial_dims
        As for :py:class:`EagerEstimator`.
    scratch : str or zarr storage, optional
        Where ``predict_proba`` writes its arrays (a local path, an fsspec URL or a
        Zarr store). They are overwritten by every call. Default: a new temporary
        directory per call, removed when Python exits (the returned states are
        read from it).
    """

    scratch: object | None = None

    def _scratch_group(self):
        if self.scratch is None:
            path = tempfile.mkdtemp(prefix="pangeo-fish-states-")
            _remove_at_exit(path)
            return zarr.open_group(path, mode="w")
        return zarr.open_group(self.scratch, mode="w")

    def _forward_backward_algorithm(self, X, *, spatial_dims=None, temporal_dims=None):
        if self.sigma is None:
            raise ValueError("unset sigma, cannot run the filter")

        if spatial_dims is None:
            spatial_dims = self.spatial_dims or utils._detect_spatial_dims(X)
        if temporal_dims is None:
            temporal_dims = utils._detect_temporal_dims(X)

        dims = temporal_dims + spatial_dims
        X_ = X.transpose(*dims, ...)

        predictors: list[Predictor]
        if self.predictors is None:
            predictors = self._get_predictors()
            self.predictors = predictors
        else:
            predictors = self.predictors

        smoothed = forward_backward_chunked(
            emission=X_["pdf"].data,
            mask=X_["mask"].data,
            initial_probability=X_["initial"].data,
            predictor_indices=X_["predictor_index"].data,
            predictors=predictors,
            scratch=self._scratch_group(),
        )

        return X_["pdf"].copy(data=smoothed).transpose(*X["pdf"].dims)
