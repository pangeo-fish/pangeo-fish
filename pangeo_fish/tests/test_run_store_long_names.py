"""Each variable of a run store has the ``long_name`` of its own ``CF_ATTRS`` entry."""

import warnings

import numpy as np
import pytest

from pangeo_fish import helpers, runstore
from pangeo_fish.dggs import CF_ATTRS
from pangeo_fish.pdf import fill_missing_water_cells
from pangeo_fish.tests import test_helpers_device as device
from pangeo_fish.tests.test_helpers_device import emission  # noqa: F401 (fixture)


@pytest.mark.filterwarnings("ignore")
def test_run_store_long_names_are_the_entries_of_the_table(
    emission, tmp_path
):  # noqa: F811
    chunks = {"time": -1, "cells": -1}
    water = emission["mask"].assign_attrs(long_name="ocean mask")
    # the flags as the temperature term computes them: from the ocean mask
    pdf, has, filled = fill_missing_water_cells(
        emission["pdf"], water, dims=["cells"], missing_cells="mean"
    )
    ds = emission.assign(mask=water).assign_coords(
        has_pdf_temperature=has.astype(int), filled_cells=filled
    )
    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    runstore.write_step(ds, run, "emission")
    combined, _ = helpers.normalize_pdf(
        ds=runstore.open_terms(run), chunks=chunks, dims=["cells"]
    )
    runstore.write_step(combined, run, "combined")
    factory = helpers._get_predictor_factory(
        helpers.to_healpix(ds),
        truncate=None,
        dims=["cells"],
        conv_method="FFTConv",
        max_sigma=device.MAX_SIGMA_KM,
    )
    params = helpers._update_params_dict(
        factory, {"sigma": [device.SIGMA_KM], "sigma_units": "km"}
    )
    runstore.write_parameters(run, params)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        helpers.compute_states(target_root=run, chunks=chunks, save=True)

    stored = runstore.open_run(run)
    for name in ("states", "pdf_combined", "filled_cells", "has_pdf_temperature"):
        assert name in stored.variables
    wrong = {
        name: stored[name].attrs.get("long_name")
        for name in stored.variables
        if "long_name" in CF_ATTRS.get(name, {})
        and stored[name].attrs.get("long_name") != CF_ATTRS[name]["long_name"]
    }
    assert wrong == {}
    for flag in ("filled_cells", "has_pdf_temperature"):
        assert stored[flag].attrs.get("long_name") != "ocean mask"
    np.testing.assert_array_equal(stored["filled_cells"].values, filled.values)
