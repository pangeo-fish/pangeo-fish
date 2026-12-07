import warnings

import dask
import dask.array as da
import numpy as np
import zarr  # noqa: F401


def track(sequence, *, display=False, **kwargs):
    if not display:
        return sequence

    try:
        from rich.progress import track as rich_track
    except ImportError as e:
        if display:
            raise ValueError("cannot display the progress bar") from e

    return rich_track(sequence, **kwargs)


def time_blocks(emission, *, progress=False, description="filter"):
    """Yield ``(start, block)`` for the chunks of ``emission`` along its first axis.

    A dask array gives one block per chunk along time (all the cells of those time
    steps, read once, as a numpy array); any other array is one block. The filters
    below read the emission this way, so a dask-backed emission (for example the
    ``pdf_combined`` of a run opened lazily) is never held in memory as a whole:
    only one chunk along time is. ``progress`` shows a bar over the chunks.
    """
    if not isinstance(emission, da.Array):
        yield 0, np.asarray(emission)
        return

    sizes = emission.chunks[0]
    starts = np.cumsum((0,) + sizes[:-1])
    for start, size in track(
        list(zip(starts.tolist(), sizes)), description=description, display=progress
    ):
        [block] = dask.compute(emission[start : start + size, ...])
        yield start, block


def time_chunk_bytes(emission):
    """Bytes of the largest chunk along time of ``emission`` (all the other axes).

    This is what :py:func:`time_blocks` holds in memory at once. A numpy array is
    one chunk.
    """
    emission_chunks = getattr(emission, "chunks", None)
    if not isinstance(emission, da.Array) or emission_chunks is None:
        return int(np.asarray(emission).nbytes)
    per_step = (
        int(np.prod(emission.shape[1:], dtype=np.int64)) * emission.dtype.itemsize
    )
    return max(emission_chunks[0]) * per_step


def _computed(array):
    if isinstance(array, da.Array):
        [array] = dask.compute(array)
    return array


def score(
    emission,
    predictors,
    predictor_indices,
    initial_probability,
    mask=None,
    *,
    include_first=True,
    empty_value=1e6,
    progress=False,
):
    """Score of a single pass (forwards) of the spatial HMM filter

    The emission is read one chunk along time at a time (:py:func:`time_blocks`)
    and only the previous state and the normalizations are kept: a dask-backed
    emission larger than the memory can be scored.

    Parameters
    ----------
    emission : array-like
        probability density function of the observations (emission probabilities)
    predictor: Predictor
        Algorithm for predicting the next time step.
    initial_probability : array-like
        The probability of the first hidden state. It is the filtered state at
        step 0 as given: the first emission is multiplied in the score only (the
        normalization of step 0), not in the state that is propagated.
    mask : array-like, optional
        A mask to apply after each step. No shadowing yet.
    include_first : bool, default: True
        Whether the normalization of step 0 (``sum(initial * emission[0])``) is
        part of the score. It does not depend on sigma; ``CachedEstimator``
        leaves it out (its score is ``-log P(emission[1:])``).
    empty_value : float, default: 1e6
        The score of a sequence that is impossible (a time step whose product of
        the prediction with the emission is empty), returned with a warning: a
        finite penalty for the optimizer. ``numpy.inf`` returns infinity, without a
        warning (what ``CachedEstimator`` gave).
    progress : bool, default: False
        Whether to show a progress bar over the chunks along time.

    Returns
    -------
    score : float
        A measure of how well the model parameter fits the data.
    """
    n_max = emission.shape[0]
    initial = _computed(initial_probability)
    mask = _computed(mask)
    predictor_indices = np.asarray(_computed(predictor_indices))

    normalizations = []
    previous = initial
    for start, block in time_blocks(emission, progress=progress):
        for offset in range(block.shape[0]):
            time_index = start + offset
            if time_index == 0:
                first = np.sum(initial * block[0, ...]) if include_first else 1.0
                normalizations.append(first)
                continue
            predictor_index = predictor_indices[time_index - 1]
            prediction = predictors[predictor_index].predict(previous, mask=mask)
            updated = prediction * block[offset, ...]

            normalization_factor = np.sum(updated)
            if normalization_factor == 0:
                if np.isfinite(empty_value):
                    warnings.warn(
                        f"Empty product of the prediction with the true distribution at step {time_index + 1}.",
                        RuntimeWarning,
                    )
                return empty_value
            normalizations.append(normalization_factor)
            previous = updated / normalization_factor

    if len(normalizations) != n_max:
        raise RuntimeError(
            f"the filter read {len(normalizations)} time steps out of {n_max}"
        )
    normalizations_ = np.stack(normalizations, axis=0)

    return -np.sum(np.log(normalizations_))


def score_final_pos(
    emission,
    predictors,
    predictor_indices,
    initial_probability,
    mask,
    *,
    eps=np.finfo(np.float64).tiny,
):
    """Score of a single pass (forwards) of the spatial HMM filter, based on the final position

    Runs the forward filter and returns the negative log of the filtered probability
    of the cell where the last emission is maximal. The lower, the better the model
    reaches the observed final position.

    Parameters
    ----------
    emission : array-like
        probability density function of the observations (emission probabilities)
    predictors : sequence of Predictor
        Algorithms for predicting the next time step.
    predictor_indices : array-like
        Predictor to use for each transition.
    initial_probability : array-like
        The probability of the first hidden state
    mask : array-like
        A mask to apply after each step. No shadowing yet.
    eps : float, default: np.finfo(np.float64).tiny
        Lower bound used to avoid ``log(0)``.

    Returns
    -------
    score : float
        Negative log of the filtered probability at the most likely final cell
        (``-log(states[-1][argmax(emission[-1])])``). Lower is better.
    """
    initial_probability = _computed(initial_probability)
    mask = _computed(mask)
    predictor_indices = np.asarray(_computed(predictor_indices))

    log_total = 0.0
    previous = initial_probability
    last = None
    for start, block in time_blocks(emission):
        for offset in range(block.shape[0]):
            index = start + offset
            if index == 0:
                updated0 = initial_probability * block[0, ...]
                norm0 = float(np.sum(updated0))
                log_total = np.log(norm0) if norm0 > 0 else np.log(eps)
                # renormalised, stays in a sane range
                previous = updated0 / norm0 if norm0 > 0 else initial_probability
                continue
            predictor_index = predictor_indices[index - 1]
            prediction = predictors[predictor_index].predict(previous, mask=mask)
            if hasattr(prediction, "compute"):
                prediction = prediction.compute()

            updated = prediction * block[offset, ...]
            norm_factor = float(np.sum(updated))

            if norm_factor > 0:
                log_total += np.log(norm_factor)
                # renormalised at each step: never an underflow
                previous = updated / norm_factor
            else:
                log_total += np.log(eps)
        last = block[-1, ...]

    final_idx_max = int(np.argmax(last))
    # previous is states[-1] here, normalised (sum = 1)
    state_val = float(previous[final_idx_max])

    loss = -np.log(max(state_val, eps))  # -log_total

    return loss


def forward(emission, predictors, predictor_indices, initial_probability, mask=None):
    """Single pass (forwards) of the spatial HMM filter

    Parameters
    ----------
    emission : array-like
        probability density function of the observations (emission probabilities)
    predictor: Predictor
        Algorithm for predicting the next time step.
    initial_probability : array-like
        The probability of the first hidden state
    mask : array-like, optional
        A mask to apply after each step. No shadowing yet.

    Notes
    -----
    ``initial_probability`` is state 0 as given; it is not multiplied by
    ``emission[0]``.

    Returns
    -------
    forward_predictions : array-like
        Forward predictions
    smoothed : array-like
        Smoothed states
    """
    n_max = emission.shape[0]

    predictions = []
    states = []

    predictions.append(initial_probability)
    states.append(initial_probability)

    for time_index, predictor_index in zip(range(1, n_max), predictor_indices):
        prediction = predictors[predictor_index].predict(
            states[time_index - 1], mask=mask
        )
        predictions.append(prediction)

        updated = prediction * emission[time_index, ...]

        normalized = updated / np.sum(updated)
        states.append(normalized)

    return np.stack(predictions, axis=0), np.stack(states, axis=0)


def backward(states, predictions, predictors, predictor_indices, mask=None):
    """Single pass (backwards) of the spatial HMM smoother

    Parameters
    ----------
    states : array-like
        Filtered states from the forward pass
    predictions : array-like
        Predictions from the forward pass
    predictors : sequence of Predictor
        Movement models. The backward recursion applies the transpose of the forward
        operator: ``predict_backward`` when a predictor defines it, ``predict``
        otherwise (a predictor without ``predict_backward`` must be symmetric).
    predictor_indices : array-like
        Predictor to use for each transition, in forward order (reversed internally)
    mask : array-like, optional
        Currently unused

    Returns
    -------
    backward_predictions : array-like
        Backward predictions
    smoothed : array-like
        Smoothed states
    """
    n_max = states.shape[0]
    eps = 2.204e-16**20

    smoothed = [states[-1, ...]]
    backward_predictions = [states[-1, ...]]
    for time_index, predictor_index in zip(
        range(1, n_max), predictor_indices[: n_max - 1][::-1]
    ):
        ratio = smoothed[time_index - 1] / (predictions[-time_index, ...] + eps)
        predictor = predictors[predictor_index]
        predict_backward = getattr(predictor, "predict_backward", predictor.predict)
        backward_prediction = predict_backward(ratio, mask=None)
        normalized = backward_prediction / np.sum(backward_prediction)
        backward_predictions.append(normalized)

        updated = normalized * states[-time_index - 1, ...]
        updated_normalized = updated / np.sum(updated)

        smoothed.append(updated_normalized)

    return np.stack(backward_predictions[::-1], axis=0), np.stack(
        smoothed[::-1], axis=0
    )


def forward_backward(
    emission, predictors, predictor_indices, initial_probability, mask=None
):
    """Double pass (forwards and backwards) of the spatial HMM filter

    Parameters
    ----------
    emission : array-like
        probability density function of the observations (emission probabilities)
    predictor: Predictor
        Algorithm for predicting the next time step.
    initial_probability : array-like
        The probability of the first hidden state. It is the state at step 0 as
        given: the filter does NOT multiply it by ``emission[0]`` (the release
        position is known). With a fixed sigma the smoothed states do not depend on
        ``emission[0]`` at all, not even for a spread initial probability (a
        normal around the release): ``emission[0]`` only enters the
        normalisation of step 0 in the score, and a cell of the support of the
        initial probability that ``emission[0]`` excludes is kept. The result
        could differ only if ``emission[0]`` were multiplied into the initial
        probability (and renormalised) before the smoothing.
    mask : array-like, optional
        A mask to apply after each step. No shadowing yet.

    Notes
    -----
    There is no end-constraint argument. A known final position enters through
    the emission: ``pangeo_fish.pdf.combine_emission_pdf`` multiplies the
    variable ``final`` into the last time step of the combined ``pdf``, so the
    forward filter, the backward pass and the Viterbi decoder all see it, and
    the last smoothed state equals the last forward state computed from that
    ``pdf``, that is the forward state before ``final`` is applied, times
    ``final``, normalised (``final`` is applied once).

    Returns
    -------
    predictions : array-like
        Forward_Backward predictions
    """

    forward_predictions, forward_states = forward(
        emission=emission,
        predictors=predictors,
        predictor_indices=predictor_indices,
        initial_probability=initial_probability,
        mask=mask,
    )
    _, backwards_states = backward(
        states=forward_states,
        predictions=forward_predictions,
        predictors=predictors,
        predictor_indices=predictor_indices,
        mask=mask,
    )
    return backwards_states


def forward_backward_chunked(
    emission,
    predictors,
    predictor_indices,
    initial_probability,
    scratch,
    mask=None,
    *,
    backward_predictions=False,
    progress=False,
):
    """Forward-backward pass, one chunk along time at a time, through a Zarr group

    The same computation as :py:func:`forward_backward`, for an emission that does
    not fit in memory (a dask array, typically the ``pdf_combined`` of a run opened
    lazily). The forward pass reads the emission chunk by chunk
    (:py:func:`time_blocks`) and writes the predictions and the filtered states to
    ``scratch``; the backward pass reads them back chunk by chunk, from the last
    chunk to the first, and writes the smoothed states. At most three chunks along
    time are in memory at once.

    Parameters
    ----------
    emission : array-like
        Emission probabilities, time first. Its chunks along time are the chunks
        of the arrays written to ``scratch``.
    predictors : sequence of Predictor
        Movement models (see :py:func:`backward` for the transpose).
    predictor_indices : array-like
        Predictor to use for each transition.
    initial_probability : array-like
        The state at step 0, as in :py:func:`forward`.
    scratch : zarr.Group
        Group to write ``predictions``, ``filtered`` and ``smoothed`` (and
        ``backward_predictions`` if asked) to. They are overwritten: give a group
        of its own.
    mask : array-like, optional
        A mask to apply after each step. No shadowing yet.
    backward_predictions : bool, default: False
        Whether to keep the backward predictions too (the first array that
        :py:func:`backward` returns), in ``scratch["backward_predictions"]``. It is
        one more array of the size of the emission, so it is only written on demand.
    progress : bool, default: False
        Whether to show progress bars over the chunks (forwards, then backwards).

    Returns
    -------
    smoothed : dask.array.Array
        The smoothed states, read lazily from ``scratch["smoothed"]``.
    backward_predictions : dask.array.Array
        Only with ``backward_predictions=True``, as a second value: the backward
        predictions, read lazily from ``scratch["backward_predictions"]``.
    """
    eps = 2.204e-16**20

    n_max = emission.shape[0]
    shape = tuple(emission.shape)
    if isinstance(emission, da.Array):
        time_chunk = int(emission.chunks[0][0])
    else:
        time_chunk = n_max
    chunks = (time_chunk,) + shape[1:]
    initial = np.asarray(_computed(initial_probability))
    mask = _computed(mask)
    predictor_indices = np.asarray(_computed(predictor_indices))
    # float64: the eps of the backward ratio (about 7e-314) does not exist in float32
    dtype = np.float64

    def create(name):
        return scratch.create_array(
            name,
            shape=shape,
            chunks=chunks,
            dtype=dtype,
            fill_value=None,
            overwrite=True,
        )

    predictions = create("predictions")
    filtered = create("filtered")
    smoothed = create("smoothed")
    backward_predicted = (
        create("backward_predictions") if backward_predictions else None
    )

    # forwards: chunk by chunk, keeping the last state of the previous chunk
    previous = None
    for start, block in time_blocks(
        emission, progress=progress, description="forwards filter"
    ):
        size = block.shape[0]
        block_predictions = np.empty((size,) + shape[1:], dtype=dtype)
        block_states = np.empty((size,) + shape[1:], dtype=dtype)
        for offset in range(size):
            time_index = start + offset
            if time_index == 0:
                block_predictions[0] = initial
                block_states[0] = initial
            else:
                predictor = predictors[predictor_indices[time_index - 1]]
                prediction = predictor.predict(previous, mask=mask)
                updated = prediction * block[offset, ...]
                block_predictions[offset] = prediction
                block_states[offset] = updated / np.sum(updated)
            previous = block_states[offset]
        predictions[start : start + size] = block_predictions
        filtered[start : start + size] = block_states

    # backwards: from the last chunk to the first; smoothed[t] needs
    # smoothed[t + 1], predictions[t + 1] and filtered[t]
    bounds = []
    start = 0
    while start < n_max:
        stop = min(start + time_chunk, n_max)
        bounds.append((start, stop))
        start = stop

    following = None  # smoothed state of the first step of the next chunk
    for start, stop in track(
        bounds[::-1], description="backwards filter", display=progress
    ):
        states_block = filtered[start:stop]
        predictions_next = predictions[start + 1 : min(stop + 1, n_max)]
        block_smoothed = np.empty_like(states_block)
        block_backward = np.empty_like(states_block) if backward_predictions else None
        for offset in range(stop - start - 1, -1, -1):
            time_index = start + offset
            if time_index == n_max - 1:
                block_smoothed[offset] = states_block[offset]
                if backward_predictions:
                    block_backward[offset] = states_block[offset]
            else:
                ratio = following / (predictions_next[offset] + eps)
                predictor = predictors[predictor_indices[time_index]]
                predict_backward = getattr(
                    predictor, "predict_backward", predictor.predict
                )
                backward_prediction = predict_backward(ratio, mask=None)
                normalized = backward_prediction / np.sum(backward_prediction)
                if backward_predictions:
                    block_backward[offset] = normalized
                updated = normalized * states_block[offset]
                block_smoothed[offset] = updated / np.sum(updated)
            following = block_smoothed[offset]
        smoothed[start:stop] = block_smoothed
        if backward_predictions:
            backward_predicted[start:stop] = block_backward

    if backward_predictions:
        return da.from_zarr(smoothed), da.from_zarr(backward_predicted)
    return da.from_zarr(smoothed)
