# Building a mixed-level grid for a study

A mixed-level grid covers the region with HEALPix cells ("leaves") of different levels: coarse in the open sea, fine along the coast and in rivers. `pangeo_fish.leaf_grid.build_leaf_set` builds it, so a study does not have to.

It holds no grid algorithm. The optimal tree, the rules, the 2:1 balance, the aggregation of depth, the water shares, the water contacts and the water component are `healpix-analyse` functions (branch `FISH`); the cells of a box and the centres come from `healpix-geo`. The ellipsoid is always `"WGS84"` and is passed to every call. The movement on the grid is chosen with `conv_method="HealpixAnalyseMixedConv"` (see {doc}`choosing-conv-method`).

## Example

```python
import numpy as np
import shapely
import xarray as xr

from pangeo_fish import storage
from pangeo_fish.leaf_grid import build_leaf_set
from pangeo_fish.mixed import read_leaf_set

# depth in metres, positive down, on HEALPix level 13 (cell_ids carry the level)
depth = xr.DataArray(
    values, dims="cells", coords={"cell_ids": ("cells", ids, {"level": 13})}
)
# water polygons in lon/lat degrees: the estuary and the river
water = [estuary, river]  # shapely geometries

grid = build_leaf_set(
    region=(3.0, 51.1, 3.4, 51.4),  # lon_min, lat_min, lon_max, lat_max
    min_level=10,
    max_level=13,
    depth=depth,
    penalty=1e3,  # price of one leaf, see below
    coast_level=13,  # leaves that are partly water go down to level 13
    polygons=water,
    keep_component_at=(3.1, 51.25),  # keep the water connected to the release point
    depth_thresholds={"deeper_50": 50.0},
)
storage.write_healpix_zarr(grid, "grid.zarr")
leaves = read_leaf_set(storage.open_healpix_zarr("grid.zarr"))
```

`depth` can also be a latitude/longitude raster (2-d, with 1-d `longitude` and `latitude`). Without `polygons`, the water of a leaf is the share of cells with a depth above `land_depth`.

## How the leaves are chosen

1. The cells of `region` at `min_level` are the start (or give `region_cells`, NESTED ids).
2. With `depth`, the optimal tree minimises `sum(cost) + penalty * n_leaves`, where the cost of a cell is the squared error of the depth in it (variance times the number of source cells, so that it adds up over area). `penalty` is in that unit: a leaf where the depth varies by about `s` m over `n` source cells costs `s**2 * n`. A larger `penalty` gives fewer, coarser leaves.
3. `force=(cells, cell_level, level)`, `split=rule` and `coast_level` refine further (for example along a river).
4. The set is balanced 2:1, so that it is valid for the movement operator.

## The result

A dataset on `cells`, with `zuniq` ascending (`ellipsoid="WGS84"`) and:

| Variable                                                                                         | Content                                                                                                                                                                                                                                                                                                                                                                                    |
| ------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `longitude`, `latitude` (coordinates)                                                            | leaf centres on WGS84                                                                                                                                                                                                                                                                                                                                                                      |
| `level` (coordinate)                                                                             | HEALPix level of the leaf                                                                                                                                                                                                                                                                                                                                                                  |
| `mask`                                                                                           | `True` for a water leaf; land leaves stay in the set as blocked (`drop_land=True` removes them)                                                                                                                                                                                                                                                                                            |
| `wet_fraction`                                                                                   | share of the leaf that is water, in `(0, 1]`; 1 on land leaves, as `read_leaf_set` asks                                                                                                                                                                                                                                                                                                    |
| `leaf_area` (coordinate)                                                                         | area on WGS84, in m²                                                                                                                                                                                                                                                                                                                                                                       |
| `water_contact_from`, `water_contact_to`                                                         | with `polygons` (always written, possibly of length 0): pairs of leaves (zuniq ids, dimension `water_contacts`) that water joins, so a river narrower than a leaf links only the leaves it crosses. Length 0 means that no water joins two leaves (two ponds in neighbouring leaves stay apart); without `polygons` the variables are absent and the movement uses the geometric adjacency |
| `depth_mean`, `depth_std`, `depth_min`, `depth_max`, `depth_count`, `depth_<name>` (coordinates) | statistics of the water cells of each leaf, and the share deeper than each threshold                                                                                                                                                                                                                                                                                                       |

The attribute `leaf_grid` holds the parameters (JSON), so a run says how its grid was made. Only `mask`, `wet_fraction` and the contacts are read by `read_leaf_set`. `wet_fraction` and the contacts describe the grid: `combine_emission_pdf` never multiplies them into the emission. The depth statistics, `level` and `leaf_area` are coordinates of `cells`, so `xr.merge([emission, grid])` never turns them into likelihood terms, whatever their names.

The water mask and the depth availability are separate. A water leaf can have `depth_count == 0` (`depth_mean` NaN): a river leaf narrower than a depth pixel is water by the polygons and has no valid depth cell (on the Scheldt with OSM water and GEBCO 2024, 2,173 of 4,043 water leaves). This is expected; the depth of such leaves is filled by a later step, and nothing in `build_leaf_set` needs a depth on every water leaf.

`penalty=0` is valid (the finest tree the cost allows); `penalty` must be finite and >= 0. `polygons` may be a generator: it is read once.

`shapely` is needed for `polygons` only. A sphere grid is not accepted.

## Inputs on leaves

`pangeo_fish.leaf_inputs` puts the inputs of the HMM on the leaves. Every grid operation is a `healpix_analyse` call (`aggregate_to_leaves`, `field_to_leaves`, `source_ids_for_leaves`, `interpolate_along_water`), on the ellipsoid of the leaf set, with lengths in metres.

```python
from pangeo_fish import leaf_inputs as li

src = li.open_gebco_depth(
    grid, source_level=13
)  # network: only the tiles and cells the leaves need
depth = li.depth_on_leaves(src, grid, thresholds={"deeper_50": 50.0}, fill="nearest")
grid = grid.assign_coords(depth.coords)

diff_leaves = li.diff_on_leaves(
    diff, grid, max_distance_m=20_000
)  # diff: (time, cells) at one level
tide = li.tide_constants_on_leaves(
    "FES2022b_OceanTide_NSgrid.nc", grid
)  # zuniq-indexed constants
```

- **Depth.** A leaf at or above the level of the field takes the statistics of the valid cells inside it, a finer leaf the cell that contains it. A water leaf with no valid depth (a river narrower than a pixel) gets `depth_mean` along the water from the leaves that have one (`fill="nearest"`; the linear interpolation in length on a river), never from water that land separates from it. `depth_filled` says which leaves were filled; `fill=None` leaves NaN. Filled leaves get only `depth_mean` (`count=0`; std, min and max stay NaN as markers), so P5 must give `depth_filled` leaves an explicit variance. `fill_leaf_depth` fills the `depth_mean` of a leaf set that was built with a depth already.
- **Model difference.** `rule="parent"` (default) with `fallback="nearest"`: the cell that contains the leaf, the mean of the valid cells inside a coarser leaf, else the nearest usable cell within `max_distance_m` (required). On a synthetic smooth field with a model coast 0.02 degree offshore, the error against the leaf mean was 0.022 K (parent) and 0.024 K (nearest) for a level 12 model, and 0.035 K and 0.033 K for level 11 (143 sea leaves, 5 coarser than the model): no rule wins everywhere, `parent` keeps the sub-leaf mean. Land leaves are NaN; water leaves with no value are counted in `n_water_leaves_without_value` and warned about, never filled silently. On real data check, per channel (main river, tributaries), where the borrowed value came from (`return_distance=True`) and the share of leaves without value: a nearest fallback can pick the opposite bank. The time axis is processed in blocks (`time_chunk`, default 240 steps), so a long lazy difference is never loaded whole; the result does not depend on the block size.
- **Tide.** `harmonic_constants_dataset` takes the ids of a leaf set (`make_leaf_ids`, a coordinate `zuniq` instead of `cell_ids`); `predict_tide` and the likelihoods carry it. `method="center"` (default) evaluates the source at the leaf centre, `"mean"` averages the covered cells of level `+ sub_levels`. River leaves beyond the model take the constants along the water (`interpolate_along_water` on the complex values: amplitude and unwrapped phase); `tide_filled` marks them.

The outputs keep descriptors as coordinates of `cells`, so `combine_emission_pdf` never multiplies them.

## Values from stations (rivers)

Rivers are too narrow and too close to land for the models: river water temperature comes from gauges, and the tide in an estuary from tide-gauge constants. `pangeo_fish.leaf_inputs` puts station values on the leaves; fetching them (KiWIS, Rijkswaterstaat...) stays in the study, which hands over plain tables (`lon`, `lat`, optional `name`; values as a `DataFrame` time x station or a `DataArray` with `station`).

```python
rivers = li.river_leaf_mask(grid, river_polygons, min_fraction=0.05)
temp = li.station_values_on_leaves(
    values, stations, grid, max_distance_m=1_000, region=rivers
)  # (time, cells)
diff_river = li.station_temperature_diff(temp, tag_log)
diff_all = li.combine_station_and_model(diff_river, diff_leaves, rivers)

gauges = li.tide_constants_with_gauges(
    tide, gauge_constants, stations, grid, where=rivers, max_distance_m=1_000
)  # tide_source: 0 FES, 1 gauges
```

- **Station to leaf.** `stations_to_leaves` takes the water leaf that contains the station; a station on a land leaf takes the water leaf with the nearest centre (geodesic distance on the WGS84 leaf set, in metres) within `max_distance_m` (required); farther stations are dropped with a warning that names them and their distances.
- **Interpolation.** `station_values_on_leaves` calls `healpix_analyse.interpolate_along_water` at every step: a harmonic field on the water graph, linear in the length along a river between two stations and constant beyond them. Complex constants use amplitude and unwrapped phase, so a phase near +-180 degrees has no jump. A NaN measurement leaves that station out at that step (the field is solved with the others; no station gives NaN everywhere); `region` sets the result to NaN outside the river leaves. Two stations on one leaf are averaged (finite values only) with a warning.
- **Temperature.** The station field is a temperature, not a difference. `station_temperature_diff` gives the tag temperature minus the station temperature, as `diff_z` does for the model (tag minus model), over the same time windows (mean of the observations of a step; NaN without). A gauge has one temperature: the tag depth is ignored, which assumes a river mixed over the depth a tag can reach. `combine_station_and_model` takes the station value on the river leaves and the model value elsewhere (`diff_source` 0 model, 1 stations); a NaN stays NaN, with no silent fallback.
- **Tide.** `tide_constants_with_gauges` is variant B of the Scheldt study: the river leaves (the `where` mask, estuary included) take the gauge constants interpolated along the water, the others keep FES. The constants jump at the edge of the mask (0.23 m at the mouth of the Scheldt study); this is not smoothed. The gauge constants must use the phase convention of the FES constants.
