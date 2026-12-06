# Running the HMM out of memory

By default `optimize_pdf` and `compute_states` load the whole emission (all the
time steps, all the cells) in memory. When it does not fit, pass
`in_memory=False`: the emission is then read one chunk along time at a time, and
only one such chunk (all the cells of its time steps) has to fit in memory.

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
  states. `compute_states` writes these into the run (step `states`) and removes
  the scratch group.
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
  (about three times the size of the emission), for example the scratch disk of a
  cluster. The default is a temporary directory.

## Costs

- Every evaluation of the sigma search reads the emission again (a few tens of
  evaluations for one sigma, more for the joint search of several sigmas). On a
  local disk this is cheap; from object storage it is the main cost.
- `_check_emission_mass` reads the emission once before the search.
- `decode_trajectories` is not changed: it still loads the emission in memory,
  whatever the track mode (a possible follow-up).

## The command line

The command line (`pangeo_fish/cli`) uses `CachedEstimator`, which now runs on the
same filters: `_forward_zarr` and `_backward_zarr` are removed. Its emission is a
lazy combination of the likelihood terms, so `CachedEstimator` writes it once to
the group `emission` of its cache (again only when the data changes, not for every
sigma), reads it from there chunk by chunk, and writes the forward-backward arrays
to the group `forward_backward`. Its score is `-log P(emission[1:])` as before (the
normalization of step 0, which does not depend on sigma, is left out).
