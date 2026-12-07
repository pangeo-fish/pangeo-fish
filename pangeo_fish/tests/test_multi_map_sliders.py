import numpy as np
import pytest
import traitlets
import xarray as xr
import xdggs  # noqa: F401  (registers the ``dggs`` accessor)
from packaging.version import Version

from pangeo_fish.dggs import for_explore
from pangeo_fish.helpers import _link_dimension_sliders, multi_map_with_synced_sliders

pytest.importorskip("lonboard")
pytest.importorskip("healpix_geo")

if Version(xdggs.__version__) < Version("0.7"):
    pytest.skip("needs the xdggs >= 0.7 control widget", allow_module_level=True)

LEVEL = 3
CELLS = np.arange(12 * 4**LEVEL, dtype="uint64")[:200]


def make_map(dims):
    shape = [*dims.values(), CELLS.size]
    attrs = {
        "grid_name": "healpix",
        "level": LEVEL,
        "indexing_scheme": "nested",
        "ellipsoid": "WGS84",
    }
    da = xr.DataArray(
        np.random.default_rng(0).random(shape) + 0.1,
        dims=[*dims, "cells"],
        coords={"cell_ids": ("cells", CELLS, attrs)},
        name="pdf",
    ).dggs.decode(attrs)
    return for_explore(da).dggs.explore()


def sliders_of(m):
    return m.control.dimension_sliders


def test_different_time_lengths_are_clipped():
    long, short = make_map({"time": 50}), make_map({"time": 10})
    multi_map_with_synced_sliders([long, short])

    sliders_of(long).dimension_values = {"time": 40}
    assert sliders_of(short).dimension_values == {"time": 9}

    sliders_of(short).dimension_values = {"time": 3}
    assert sliders_of(long).dimension_values == {"time": 3}


def test_extra_dimension_is_kept():
    plain, extra = make_map({"time": 10}), make_map({"time": 10, "depth": 3})
    multi_map_with_synced_sliders([plain, extra])

    sliders_of(extra).dimension_values = {"time": 1, "depth": 2}
    sliders_of(plain).dimension_values = {"time": 4}

    assert sliders_of(extra).dimension_values == {"time": 4, "depth": 2}
    assert sliders_of(plain).dimension_values == {"time": 4}


def test_map_without_time_is_left_alone():
    timed, untimed = make_map({"time": 10}), make_map({"depth": 3})
    multi_map_with_synced_sliders([timed, untimed])

    before = dict(sliders_of(untimed).dimension_values)
    sliders_of(timed).dimension_values = {"time": 5}
    assert sliders_of(untimed).dimension_values == before

    sliders_of(untimed).dimension_values = {"depth": 2}
    assert sliders_of(timed).dimension_values == {"time": 5}


class FakeSliders(traitlets.HasTraits):
    """A dimension-sliders stand-in; ``dimension_values`` may start empty."""

    dimension_values = traitlets.Dict()

    def __init__(self, dimensions, values=None):
        super().__init__()
        self.dimensions = dimensions
        self.dimension_values = values or {}


def test_a_peer_that_is_not_initialised_gets_all_its_dimensions():
    source = FakeSliders({"time": 9}, {"time": 0})
    peer = FakeSliders({"time": 4, "depth": 2})  # dimension_values == {}
    _link_dimension_sliders([source, peer])

    source.dimension_values = {"time": 7}

    assert peer.dimension_values == {"time": 4, "depth": 0}


def test_requires_at_least_one_map():
    with pytest.raises(ValueError, match="At least one map"):
        multi_map_with_synced_sliders([])
