"""``build_leaf_set(fine_area=)``: detail (depth cost, coast rule) only where the leaves touch the fine area.
Offline only."""

import pytest
import shapely

from pangeo_fish.leaf_grid import LEAF_GRID_ATTR, build_leaf_set
from pangeo_fish.tests.test_leaf_grid import (
    LAKE,
    MIN_LEVEL,
    OPTIONS,
    RIVER,
    SEA,
    depth,  # noqa: F401  (fixture)
    leaves_of,
)
from pangeo_fish.tests.test_leaf_grid_force import touching

FINE = shapely.box(3.0, 51.1, 3.15, 51.4)  # the west strip of the box (the sea)
POLYGONS = [SEA, RIVER, LAKE]


@pytest.fixture(scope="module")
def everywhere(depth):  # noqa: F811
    return build_leaf_set(depth=depth, polygons=POLYGONS, **OPTIONS)


@pytest.fixture(scope="module")
def restricted(depth):  # noqa: F811
    return build_leaf_set(depth=depth, polygons=POLYGONS, fine_area=FINE, **OPTIONS)


def test_far_leaves_stay_at_min_level_and_near_leaves_are_not_coarsened(
    everywhere, restricted
):
    """Fails if detail is made far from the fine area, or lost inside it."""
    far = ~touching(restricted, FINE.buffer(0.15))
    assert far.any()
    assert (restricted["level"].values[far] == MIN_LEVEL).all()
    # without fine_area the river and lake edges east of the strip are refined
    far_all = ~touching(everywhere, FINE.buffer(0.15))
    assert (everywhere["level"].values[far_all] > MIN_LEVEL).any()
    assert len(restricted["zuniq"]) < len(everywhere["zuniq"])
    # inside the fine area the leaf sizes are those of the unrestricted build
    near_r = touching(restricted, FINE)
    near_e = touching(everywhere, FINE)
    assert (
        restricted["level"].values[near_r].max()
        == everywhere["level"].values[near_e].max()
    )


def test_the_fine_area_is_recorded(restricted):
    import json

    assert json.loads(restricted.attrs[LEAF_GRID_ATTR])["fine_area"]["wkt"].startswith(
        "POLYGON"
    )
