import matplotlib
import numpy as np
import pandas as pd
import pytest

from pangeo_fish import track_bounds, visualization
from pangeo_fish.tests.test_track_bounds import RELEASE, synthetic_tag

matplotlib.use("Agg")


def test_plot_track_bounds():
    ds = synthetic_tag()
    start = track_bounds.detect_start_of_track(ds, activity_threshold=0.2)
    end = track_bounds.detect_end_of_track(
        ds, start=start["start"], activity_threshold=0.2
    )
    fig = visualization.plot_track_bounds(
        ds,
        start,
        end,
        events={"release": RELEASE, "recapture": pd.Timestamp("2023-05-09 11:00")},
        activity_threshold=0.2,
    )

    assert len(fig.axes) == 2
    matplotlib.pyplot.close(fig)


def _states(mixed, density):
    import healpix_geo.nested
    import xarray as xr

    ds = xr.Dataset({"states": (("time", "cells"), np.full((2, 4), 0.25))})
    if mixed:
        zuniq = healpix_geo.nested.to_zuniq(
            np.array([0, 1, 2, 3], dtype="uint64"), np.array([3, 3, 2, 2])
        )
        ds = ds.assign_coords(zuniq=("cells", zuniq, {"ellipsoid": "WGS84"}))
    if density:
        ds["states_density"] = ds["states"] / 100.0
    return ds


def test_states_to_plot_uniform_draws_states():
    name, da = visualization.states_to_plot(_states(mixed=False, density=True))
    assert name == "states"
    assert da.name == "states"


def test_states_to_plot_mixed_draws_density():
    name, da = visualization.states_to_plot(_states(mixed=True, density=True))
    assert name == "states_density"
    assert da.name == "states_density"


def test_states_to_plot_regridded_mixed_draws_density():
    ds = _states(mixed=False, density=True)
    ds.attrs[visualization.MIXED_GRID_ATTR] = True
    assert visualization.states_to_plot(ds)[0] == "states_density"
    with pytest.raises(ValueError, match="no states_density"):
        visualization.states_to_plot(ds.drop_vars("states_density"))


def test_states_to_plot_mixed_computes_missing_density():
    ds = _states(mixed=True, density=False)
    name, da = visualization.states_to_plot(ds)
    assert name == "states_density"
    assert da.attrs["units"] == "km-2"
    # same mass: the coarse leaf (level 2) has about a quarter of the fine one's
    # density (level 3), the area ratio being close to 4
    ratio = da.isel(time=0, cells=0) / da.isel(time=0, cells=2)
    assert 3.5 < float(ratio) < 4.5
