"""Step 0 of ``viterbi_healpix`` follows the forward filter; round-off negatives."""

import warnings

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import xdggs  # noqa: F401

from pangeo_fish.hmm.decode import viterbi_healpix
from pangeo_fish.hmm.filter import forward
from pangeo_fish.hmm.legacy_radians import legacy_radians_to_km as sigma_rad_to_km

LEVEL = 2
CELLS = np.arange(12 * 4**LEVEL, dtype=np.uint64)
SIGMA = 0.15 * float(sigma_rad_to_km(1.0, "WGS84"))


def make_emission(pdf, initial, mask):
    return xr.Dataset(
        {
            "pdf": (("time", "cells"), pdf),
            "initial": ("cells", initial),
            "mask": ("cells", mask),
            "predictor_index": ("time", np.zeros(len(pdf), dtype=np.int32)),
        },
        coords={
            "cell_ids": ("cells", CELLS),
            "time": pd.date_range("2025-01-01", periods=len(pdf)),
        },
    ).dggs.decode(
        {
            "grid_name": "healpix",
            "level": LEVEL,
            "indexing_scheme": "nested",
            "ellipsoid": "WGS84",
        }
    )


def test_step_zero_is_the_initial_distribution_as_in_the_filter():
    """Fails if step 0 is masked or multiplied by pdf[0]: the filter does neither."""
    n = len(CELLS)
    mask = np.ones(n, dtype=bool)
    mask[5] = False  # the release cell is outside the mask
    initial = np.zeros(n)
    initial[5] = 1
    pdf = np.ones((3, n))
    pdf[0, 5] = 0  # an emission at step 0 that excludes the release cell
    emission = make_emission(pdf, initial, mask)

    class Identity:
        def predict(self, X, *, mask=None):
            return X

    _, states = forward(pdf, [Identity()], np.zeros(2, dtype=int), initial)
    assert np.flatnonzero(states[0]).tolist() == [5]

    path = viterbi_healpix(emission, [SIGMA])
    assert path.cell_ids.values[0] == CELLS[5]
    assert (path.cell_ids.values[1:] != CELLS[5]).all()  # mask from step 1 on


def test_round_off_negatives_give_neither_nan_nor_warning():
    """Fails if a tiny negative pdf / initial value reaches the log."""
    n = len(CELLS)
    rng = np.random.default_rng(0)
    pdf = rng.uniform(0.1, 1, (4, n))
    initial = np.zeros(n)
    initial[7] = 1
    mask = np.ones(n, dtype=bool)
    reference = viterbi_healpix(make_emission(pdf.copy(), initial, mask), [SIGMA])

    pdf_noisy = pdf.copy()
    pdf_noisy[1:, ::3] = np.where(pdf_noisy[1:, ::3] < 0.15, -1e-17, pdf[1:, ::3])
    pdf_noisy[2, 0] = -1e-17
    initial_noisy = initial.copy()
    initial_noisy[::2] = np.where(initial[::2] == 0, -1e-17, initial[::2])
    pdf_noisy[2, 0] = -1e-17
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        actual = viterbi_healpix(make_emission(pdf_noisy, initial_noisy, mask), [SIGMA])
    assert np.isfinite(actual.longitude).all()
    assert actual.cell_ids.values[0] == CELLS[7]
    # same path wherever the noisy values were not the best ones
    expected = viterbi_healpix(
        make_emission(
            np.clip(pdf_noisy, 0, None), np.clip(initial_noisy, 0, None), mask
        ),
        [SIGMA],
    )
    np.testing.assert_array_equal(actual.cell_ids, expected.cell_ids)
    assert reference.cell_ids.values[0] == CELLS[7]


@pytest.mark.parametrize("name", ["pdf", "initial"])
def test_clearly_negative_values_raise(name):
    """Fails if a real negative probability is silently turned into zero."""
    n = len(CELLS)
    pdf = np.ones((3, n))
    initial = np.zeros(n)
    initial[7] = 1
    if name == "pdf":
        pdf[1, 3] = -0.01
    else:
        initial[3] = -0.01
    emission = make_emission(pdf, initial, np.ones(n, dtype=bool))
    with pytest.raises(ValueError, match=f"{name} has negative values.*-0.01"):
        viterbi_healpix(emission, [SIGMA])
