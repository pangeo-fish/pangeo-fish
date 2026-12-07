"""Small scientific/storage regressions run in the actual Notebook image."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import zarr

from pangeo_fish.storage import write_time_blocks


def test_hand_sigma_copy_rechunked_multisigma_data(tmp_path, emissions):
    from pangeo_fish.helpers import hand_test_parameter

    source = emissions.assign(predictor_index=("time", [0, 1, 1]))
    source.to_zarr(tmp_path / "combined.zarr", mode="w", zarr_format=2)
    params = hand_test_parameter(
        target_root=str(tmp_path),
        saving_root="/manual",
        sigma_tested=[190.0],
        default_chunk_dims={"time": 1, "cells": -1},
    )
    assert params["sigma"] == [190.0]
    assert params["sigma_indices"] == [[0, 1, 2]]
    from pangeo_fish import runstore

    manual = f"{tmp_path}__manual"  # a sibling run (runstore.variant_path)
    actual = runstore.open_step(manual, "combined").load()
    assert set(actual.data_vars) == set(source.data_vars)
    for name in source.data_vars:
        np.testing.assert_array_equal(actual[name].values, source[name].values)
    # The run store adds CF attributes (standard_name) to time.
    np.testing.assert_array_equal(actual.time.values, source.time.values)
    assert runstore.read_parameters(manual)["sigma"] == [190.0]
    # the same variant again is refused (a run is only added to)
    with pytest.raises(runstore.RunExistsError):
        hand_test_parameter(
            target_root=str(tmp_path), saving_root="/manual", sigma_tested=[320.0]
        )
    assert runstore.read_parameters(manual)["sigma"] == [190.0]


@pytest.fixture
def emissions():
    ds = xr.Dataset(
        {
            "pdf": (
                ("time", "cells"),
                [
                    [1.0, 0.0, 0.0, np.nan],
                    [0.2, 0.6, 0.2, np.nan],
                    [0.1, 0.2, 0.7, np.nan],
                ],
            ),
            "initial": ("cells", [1.0, 0.0, 0.0, 0.0]),
            "mask": ("cells", [True, True, True, False]),
        },
        coords={
            "time": pd.date_range("2025-01-01", periods=3, freq="h"),
            "cell_ids": ("cells", np.arange(4, dtype="uint64")),
            "latitude": ("cells", [0.0, 1.0, 2.0, 3.0]),
        },
    )
    ds.cell_ids.attrs.update(
        grid_name="healpix", level=0, indexing_scheme="nested", ellipsoid="sphere"
    )
    return ds


@pytest.mark.parametrize("step", [1, 3, 10, 20])
def test_regions_append_and_reopen(tmp_path, emissions, step):
    ds = emissions.reindex(time=pd.date_range("2025-01-01", periods=23, freq="h"))
    ds["pdf"][4, 0] = 0.0
    path = tmp_path / "regions.zarr"
    write_time_blocks(ds, path, step=step)
    xr.testing.assert_identical(xr.open_zarr(path, consolidated=False).load(), ds)
    # Exercise true append_dim as well as the tide writer's mode='a' variables.
    extra = ds.isel(time=slice(-2, None)).assign_coords(
        time=pd.date_range("2025-01-02", periods=2, freq="h")
    )
    extra.to_zarr(path, mode="a", append_dim="time", zarr_format=3, consolidated=False)
    flags = xr.DataArray(np.arange(25), dims="time", name="tide_found")
    flags.to_zarr(path, mode="a", zarr_format=3, consolidated=False)
    zarr.consolidate_metadata(path, zarr_format=3)
    actual = xr.open_zarr(path).load()
    expected = xr.concat([ds, extra], dim="time", data_vars="minimal", coords="minimal")
    xr.testing.assert_identical(actual.drop_vars("tide_found"), expected)
    np.testing.assert_array_equal(actual.tide_found, flags)
    assert zarr.open_group(path).metadata.zarr_format == 3


@pytest.mark.parametrize("step", [1, 3])
def test_tide_writer(tmp_path, monkeypatch, step):
    from pangeo_fish import tide

    times = pd.date_range("2025-01-01", periods=72, freq="h")
    values = np.arange(72 * 4, dtype=float).reshape(72, 2, 2)
    values[:, 1, 1] = np.nan
    source = xr.Dataset(
        {
            "pdf": (("time", "latitude", "longitude"), values),
            "mask": (("latitude", "longitude"), [[True, True], [True, False]]),
            "tide_found": ("time", np.arange(72) % 2),
            "behav_found": ("time", np.arange(72) % 3),
        },
        coords={"time": times, "latitude": [0.0, 1.0], "longitude": [0.0, 1.0]},
    )

    def regrid(*, ds, **kwargs):
        # Isolate the real tide writer from geographical interpolation; the exact
        # daily mean and the missing land cell can then be checked independently.
        out = xr.Dataset(
            {
                "pdf": (("time", "cells"), ds.pdf.values.reshape(-1, 4)),
                "ocean_mask": ("cells", ds.ocean_mask.values.reshape(4)),
            },
            coords={"time": ds.time, "cell_ids": ("cells", np.arange(4))},
        )
        # like the real regridding, record the ellipsoid it was given
        out.cell_ids.attrs.update(
            grid_name="healpix",
            level=0,
            indexing_scheme="nested",
            ellipsoid=kwargs["ellipsoid"],
        )
        return out, None

    monkeypatch.setattr(tide, "regrid_dataset_hpresample", regrid)
    ds, found, behavior = tide.tide_to_healpix(
        tmp_path, 0, "sphere", chunk_size=20, step=step, dataset=source
    )
    from pangeo_fish import runstore

    actual = runstore.open_source(str(tmp_path), "sources/tide").load()
    xr.testing.assert_allclose(actual.drop_vars(["tide_found", "behav_found"]), ds)
    np.testing.assert_allclose(
        actual.pdf.values,
        source.pdf.resample(time="1D", offset="12h").mean().values.reshape(-1, 4),
    )
    xr.testing.assert_allclose(actual.tide_found, found)
    xr.testing.assert_allclose(actual.behav_found, behavior)
    assert actual.cell_ids.attrs["grid_name"] == "healpix"
    assert actual.cell_ids.attrs["level"] == 0


def test_complete_demo_behaviour_mask_tolerates_days_missing_from_tide_store():
    import json
    from pathlib import Path

    path = Path(__file__).parents[2] / "notebooks" / "pangeo-fish-complete-demo.ipynb"
    sources = [
        "".join(cell["source"])
        for cell in json.loads(path.read_text())["cells"]
        if cell["cell_type"] == "code"
    ]
    cell = next(s for s in sources if "tide_daily.behav_found" in s)
    assert "tide_daily.behav_found.sel(time=emission.time)" not in cell
    assert "reindex(" in cell and "fill_value=0" in cell

    flags = xr.DataArray(
        [1, 1], dims="time", coords={"time": pd.date_range("2024-01-01", periods=2)}
    )
    target = pd.date_range("2024-01-01", periods=3)
    with pytest.raises(KeyError):
        flags.sel(time=target)
    np.testing.assert_array_equal(
        flags.reindex(time=target, fill_value=0).values, [1, 1, 0]
    )
