# Running the HMM out of memory

By default `optimize_pdf` and `compute_states` load the whole emission (all the
time steps, all the cells) in memory. When it does not fit, pass
`in_memory=False`: the emission is then read one chunk along time at a time, so
that the emission itself is never held whole. `chunk_memory_limit` bounds the size
of one such chunk (all the cells of its time steps) of the emission as it is
stored; it is not the peak memory (see below).

## Memory and disk

- Peak memory: the smoother holds about three buffers of one chunk along time at
  once, in float64 whatever the dtype of the emission (the chunk of the emission
  read, the predictions and the filtered states of the forward pass; the filtered
  states, the next predictions and the smoothed states of the backward pass). Keep
  the chunk well below your memory divided by that, not just below
  `chunk_memory_limit`.
- Scratch disk: `predictions`, `filtered` and `smoothed`, each of the size of the
  emission in float64 (twice the size of a float32 emission).

## How it works

- The filters read a dask-backed emission with
  {py:func}`pangeo_fish.hmm.filter.time_blocks`: one block per chunk along time,
  each read once, and the time steps inside the block are run one after the other.
- The sigma search (`score`, `score_final_pos`) keeps only the previous state and
  the normalizations. Nothing is written during the search.
- The final pass ({py:class}`pangeo_fish.hmm.estimator.ChunkedEstimator`,
  {py:func}`pangeo_fish.hmm.filter.forward_backward_chunked`) writes the forward
  predictions and the filtered states to a scratch Zarr group, chunk by chunk,
  then reads them back from the last chunk to the first and writes the smoothed
  states. `compute_states` writes these into the run (step `states`), reads them
  back from there (with all the variables written, for example `sigma`, and the
  requested chunks) and removes the scratch directory.
- The results are the same as in memory (the tests compare the sigma and the
  states on uniform and mixed-level grids, with one or several sigmas).

## Usage

The combined emission is written to the run first, then read lazily from there:

```python
from pangeo_fish import helpers, runstore

runstore.write_step(combined, target, "combined")
lazy = runstore.open_step(target, "combined", chunks={})  # the storage chunks

params, _ = helpers.optimize_pdf(
    ds=lazy, ..., in_memory=False, save_parameters=True, target_root=target
)
states = helpers.compute_states(
    target_root=target, chunks={"time": 4, "cells": -1}, in_memory=False
)
```

- `chunks={}` (or `{"time": k}` with `k` a multiple of the time chunk of the run,
  {py:data}`pangeo_fish.storage.DEFAULT_TIME_CHUNK`) reads whole storage chunks.
  The cells should be one chunk.
- `chunk_memory_limit` (default `"2GiB"`) is the largest chunk along time
  allowed. A larger chunk, for example the whole time axis in one chunk, raises a
  `ValueError` before the HMM starts, saying how many time steps fit.
- `scratch` (in `compute_states`) chooses where the forward-backward arrays go
  (see "Memory and disk"), for example the scratch disk of a cluster. It is never
  cleared: each call writes a group `pangeo-fish-states-<id>` of its own into it
  and leaves it (with `save=False` the returned states are read from it). The
  default is a temporary directory.

## Costs

- Every evaluation of the sigma search reads the emission again (a few tens of
  evaluations for one sigma, more for the joint search of several sigmas). On a
  local disk this is cheap; from object storage it is the main cost.
- `_check_emission_mass` reads the emission once before the search.
- `decode_trajectories` is not changed: it still loads the emission in memory,
  whatever the track mode (a possible follow-up).
