"""Transition tables of ``viterbi_healpix``: built in blocks, stored as CSR."""

import healpix_geo.nested as hgn
import numpy as np
import pytest
import xarray as xr

from pangeo_fish.hmm import decode

LEVEL = 10
SIGMAS = [12.0, 25.0]


@pytest.fixture(scope="module")
def cell_ids():
    """Cells of a 3 x 3 degree box with holes (land), not sorted."""
    rng = np.random.default_rng(0)
    lon, lat = np.meshgrid(np.arange(140, 143, 0.03), np.arange(33, 36, 0.03))
    ids = np.unique(
        hgn.lonlat_to_healpix(lon.ravel(), lat.ravel(), LEVEL, ellipsoid="WGS84")
    )
    ids = ids[rng.random(ids.size) > 0.15]
    return rng.permutation(ids)


@pytest.fixture(scope="module")
def emission(cell_ids):
    rng = np.random.default_rng(1)
    n, n_time = cell_ids.size, 20
    pdf = rng.random((n_time, n)) ** 8
    pdf[:, rng.random(n) < 0.3] = np.nan
    return xr.Dataset(
        {
            "pdf": (("time", "cells"), pdf),
            "initial": ("cells", rng.random(n)),
            "mask": ("cells", (rng.random(n) > 0.1).astype(float)),
            "predictor_index": ("time", rng.integers(0, len(SIGMAS), n_time)),
            "cell_ids": ("cells", cell_ids),
        },
        coords={"time": np.arange(n_time)},
    )


@pytest.mark.parametrize("max_pairs", [1, 700, 50_000])
def test_tables_do_not_depend_on_the_block_size(cell_ids, max_pairs):
    """Fails if a block boundary changes a neighbour, a weight or their order."""
    whole = decode.build_transitions_csr(cell_ids, LEVEL, SIGMAS, max_pairs=2**40)
    blocks = decode.build_transitions_csr(cell_ids, LEVEL, SIGMAS, max_pairs=max_pairs)
    assert len(whole) == len(blocks) == len(SIGMAS)
    for one, other in zip(whole, blocks):
        for a, b in zip(one, other):
            assert a.dtype == b.dtype
            np.testing.assert_array_equal(a, b)


def test_candidate_disks_are_built_block_by_block(cell_ids, monkeypatch):
    """Fails if the disks of more cells than a block are asked for at once: that
    array, ``(2 * rings + 1) ** 2`` candidates per cell, is what does not fit in
    memory on a large grid."""
    asked = []
    original = hgn.kth_neighbourhood

    def recording(ids, level, ring, **kwargs):
        disk = original(ids, level, ring, **kwargs)
        asked.append(np.asarray(disk).shape)
        return disk

    monkeypatch.setattr(decode.hgn, "kth_neighbourhood", recording)
    max_pairs = 20_000
    decode.build_transitions_csr(cell_ids, LEVEL, SIGMAS, max_pairs=max_pairs)

    disks = [shape for shape in asked if shape[1] > 9]  # not the spacing estimate
    assert len(disks) > 2 * len(SIGMAS)
    for rows, candidates in disks:
        assert rows * candidates <= max(max_pairs, candidates)


def test_block_size_must_be_positive(cell_ids):
    with pytest.raises(ValueError, match="max_pairs"):
        decode.build_transitions_csr(cell_ids, LEVEL, SIGMAS, max_pairs=0)


def test_padded_tables_hold_the_csr_rows(cell_ids):
    """Fails if ``build_transitions`` and ``build_transitions_csr`` differ."""
    neighbours, log_t = decode.build_transitions(cell_ids, LEVEL, SIGMAS)
    tables = decode.build_transitions_csr(cell_ids, LEVEL, SIGMAS)
    n = cell_ids.size
    for nbr, lt, (row_offsets, columns, log_weights) in zip(neighbours, log_t, tables):
        assert nbr.dtype == columns.dtype == np.int32
        assert lt.dtype == log_weights.dtype == np.float32
        counts = np.diff(row_offsets)
        assert nbr.shape == lt.shape == (n, counts.max())
        filled = np.arange(nbr.shape[1])[None, :] < counts[:, None]
        np.testing.assert_array_equal(nbr[filled], columns)
        np.testing.assert_array_equal(lt[filled], log_weights)
        # padding: the cell itself, with probability zero
        assert np.all(np.isneginf(lt[~filled]))
        np.testing.assert_array_equal(
            nbr[~filled], np.broadcast_to(np.arange(n)[:, None], nbr.shape)[~filled]
        )


def test_viterbi_is_the_dense_recursion(cell_ids, emission):
    """Fails if the row-by-row step gives another path than the recursion written
    with the padded tables (maximum over the whole row, first one on a tie)."""
    track = decode.viterbi_healpix(emission, SIGMAS, level=LEVEL, ellipsoid="WGS84")

    neighbours, log_t = decode.build_transitions(cell_ids, LEVEL, SIGMAS)
    pdf = np.nan_to_num(emission["pdf"].values)
    ocean = emission["mask"].values > 0
    index = emission["predictor_index"].values
    n_time, n = pdf.shape
    with np.errstate(divide="ignore"):
        score = np.log(emission["initial"].values)
        log_e = np.log(pdf)
    rows = np.arange(n)
    back = np.zeros((n_time, n), dtype=np.int64)
    for t in range(1, n_time):
        nbr, lt = neighbours[index[t - 1]], log_t[index[t - 1]]
        candidates = score[nbr] + lt
        k = candidates.argmax(axis=1)
        back[t] = nbr[rows, k]
        score = np.where(ocean, candidates[rows, k] + log_e[t], -np.inf)
    path = np.empty(n_time, dtype=np.int64)
    path[-1] = score.argmax()
    for t in range(n_time - 1, 0, -1):
        path[t - 1] = back[t, path[t]]

    assert np.isfinite(score).any()
    np.testing.assert_array_equal(track["cell_ids"].values, cell_ids[path])
