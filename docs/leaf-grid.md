# Building a mixed-level grid for a study

A mixed-level grid covers the region with HEALPix cells ("leaves") of different levels: coarse in the open sea, fine along the coast and in rivers. `pangeo_fish.leaf_grid.build_leaf_set` builds it, so a study does not have to.

It holds no grid algorithm. The optimal tree, the rules, the 2:1 balance, the aggregation of depth, the water shares (`open_fraction_from_polygons`), the water contacts (`passages_from_polygons`) and the water component (`reachable_leaves`) are `healpix-analyse` functions (water is the open area, land the obstacle); the cells of a box and the centres come from `healpix-geo`. The ellipsoid is always `"WGS84"` and is passed to every call. The movement on the grid is chosen with `conv_method="HealpixAnalyseMixedConv"` (see {doc}`choosing-conv-method`).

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
3. `force=(cells, cell_level, level)`, `force_polygons=` with `force_level=`, `split=rule` and `coast_level` refine further (for example along a river).
4. The set is balanced 2:1, so that it is valid for the movement operator.

## A polygon as the study area

`study_area=` takes the study area as a polygon instead of a box: a shapely `Polygon` or `MultiPolygon` (holes are honoured), a GeoJSON mapping or the path of a GeoJSON file (a `FeatureCollection` is merged). Give exactly one of `region`, `region_cells` and `study_area`; the box path is unchanged.

```python
grid = build_leaf_set(
    study_area="shad_domain.geojson",
    min_level=11,
    max_level=15,
    depth=depth,
    penalty=15.0,
    polygons=water,
)
```

- **Start.** The cells of `min_level` that touch the polygon (`healpix_geo.nested.polygon_coverage`, at `max_level`, WGS84; the cells wholly inside a hole are taken out).
- **Inside only.** The depth cost, the water share and the depth statistics use the source cells whose centre is inside the polygon: depth outside never splits a leaf and is neither water nor data. Leaves that do not touch the polygon are dropped (the optimal tree may have made them as children).
- **Wall.** One ring of blocked leaves (`mask` False, `wet_fraction` 1) is added around the leaves that touch the polygon: every edge or vertex neighbour of such a leaf that no leaf covers yet, at the level of that leaf; a neighbour that holds finer leaves is split until its parts are free. The 2:1 balance is then applied, and balance parts of the wall that no longer touch a leaf of the polygon are removed, so the wall stays one leaf thick. The movement operator reads the wall as land: it cannot leak out of the area. Land leaves inside the polygon stay as blocked leaves between rivers (`drop_land` as before; with `drop_land=True` the wall goes with the other land leaves).
- **Edge.** The polygon is planar in lon/lat (shapely tests the source cells), the cover geodesic on the ellipsoid. A leaf that straddles the edge is kept whole, so a leaf may extend past the polygon by up to its size: choose `min_level` accordingly, or add `polygons=` for the true water edge. Polygons across the antimeridian are not supported.
- **Record.** The attribute `leaf_grid` holds `study_area` with the polygon as WKT, the cover level, the wall rule and `n_wall_leaves`.

On the Scheldt shad domain (levels 11 to 15, `penalty=15`, GEBCO 2024, `drop_land=False`) the box gives 43,212 leaves and the polygon 24,350 (of which 553 are wall leaves); the water area is the same to 0.1 km² (the Scheldt and North Sea polygons, `keep_component_at` the release).

## Forcing a level inside polygons (rivers)

The depth cost cannot see narrow water that the depth source does not resolve (a river). `force_polygons=` takes one polygon or several (shapely geometries, GeoJSON mappings or GeoJSON paths, or a list of them; holes are honoured) and `force_level=` the level: every leaf that touches the polygons is at least `force_level` fine.

```python
grid = build_leaf_set(
    study_area="domain.geojson",
    min_level=11,
    max_level=15,
    depth=depth,
    penalty=15.0,
    polygons=water,
    force_polygons="river.geojson",
    force_level=15,
)
```

- **Cells.** The cells of `force_level` that touch the polygons come from `healpix_geo.nested.polygon_coverage` (WGS84), with the same code as `study_area` (the cells wholly inside a hole are taken out, so a hole is not forced). Only cells within the selected start region are forced. The refinement itself is `healpix_analyse` (the `force` of `optimal_leaves`), and the 2:1 balance is applied after it, so leaves next to the forced ones are at most one level coarser.
- **Not with `force=`.** Give `force=` or `force_polygons=`, not both. `force_level` must lie between `min_level` and `max_level`.
- **Record.** The attribute `leaf_grid` holds `force_polygons`: the WKT, the level and the number of forced cells.

## Depth from the HEALPix GEBCO

`depth="gebco"` reads the depth from the tiled HEALPix GEBCO (`pangeo_fish.leaf_inputs.open_gebco_depth`), so that one GEBCO gives both the grid and the depth. Only the tiles and cells of the start region are read (`region`, `region_cells` or `study_area`, at `min_level`).

```python
grid = build_leaf_set(
    study_area="domain.geojson",
    min_level=11,
    max_level=15,
    depth="gebco",
    penalty=15.0,
)
```

- `gebco_level`: level of the GEBCO group (8 to 14); default `max_level`, limited to 8..14.
- `gebco_base_url`: root URI of the tiles (`https://`, `s3://` or a local directory); default `leaf_inputs.GEBCO_URL`. `gebco_storage_options` goes to fsspec.
- A tile that does not exist raises (no silent hole in the depth). A depth given as a `DataArray` works as before; the `gebco_*` arguments need `depth="gebco"`.
- The record in `leaf_grid` says `depth.source` is `"gebco"` or `"given"`.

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

`pangeo_fish.leaf_inputs` puts the inputs of the HMM on the leaves. Every grid operation is a `healpix_analyse` call (`aggregate_to_leaves`, `field_to_leaves`, `source_ids_for_leaves`, `interpolate_around_obstacles`), on the ellipsoid of the leaf set, with lengths in metres.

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

- **One GEBCO path.** `open_gebco_depth(grid, source_level=13, base_url=<root URI>, storage_options=...)` reads the tiles that cover the leaves under the root URI of the tiled HEALPix GEBCO, on `https://`, `s3://` or a local directory (default: the public Grid4Earth copy). A study outside Europe sets this one URI in its config; `storage_options` goes to fsspec (S3: `{"anon": True, "client_kwargs": {"endpoint_url": "<endpoint>"}}`, no endpoint is assumed). Planned: `build_leaf_set` will take its `depth` from the same store, so that one GEBCO gives both the grid and the depth; today open the depth with `open_gebco_depth` and pass it as `depth=`.
- **Depth.** A leaf at or above the level of the field takes the statistics of the valid cells inside it, a finer leaf the cell that contains it. A water leaf with no valid depth (a river narrower than a pixel) gets `depth_mean` along the water from the leaves that have one (`fill="nearest"`; the linear interpolation in length on a river), never from water that land separates from it. `depth_filled` says which leaves were filled; `fill=None` leaves NaN. Filled leaves get only `depth_mean` (`count=0`; std, min and max stay NaN as markers), so P5 must give `depth_filled` leaves an explicit variance. `fill_leaf_depth` fills the `depth_mean` of a leaf set that was built with a depth already.
- **Model difference.** `rule="parent"` (default) with `fallback="nearest"`: the cell that contains the leaf, the mean of the valid cells inside a coarser leaf, else the nearest usable cell within `max_distance_m` (required). On a synthetic smooth field with a model coast 0.02 degree offshore, the error against the leaf mean was 0.022 K (parent) and 0.024 K (nearest) for a level 12 model, and 0.035 K and 0.033 K for level 11 (143 sea leaves, 5 coarser than the model): no rule wins everywhere, `parent` keeps the sub-leaf mean. Land leaves are NaN; water leaves with no value are counted in `n_water_leaves_without_value` and warned about, never filled silently. On real data check, per channel (main river, tributaries), where the borrowed value came from (`return_distance=True`) and the share of leaves without value: a nearest fallback can pick the opposite bank. The time axis is processed in blocks (`time_chunk`, default 240 steps), so a long lazy difference is never loaded whole; the result does not depend on the block size.
- **Tide.** `harmonic_constants_dataset` takes the ids of a leaf set (`make_leaf_ids`, a coordinate `zuniq` instead of `cell_ids`); `predict_tide` and the likelihoods carry it. `method="center"` (default) evaluates the source at the leaf centre, `"mean"` averages the covered cells of level `+ sub_levels`. River leaves beyond the model take the constants along the water (`interpolate_around_obstacles` on the complex values: amplitude and unwrapped phase); `tide_filled` marks them.

The outputs keep descriptors as coordinates of `cells`, so `combine_emission_pdf` never multiplies them.

## Terms on leaves

`pangeo_fish.leaf_terms` puts the emission terms on the leaves; the uniform functions are reused (`pdf.normal`, `tide_healpix`, `acoustic`, `combine_emission_pdf`), the grid operations are `healpix_analyse` and `healpix_geo` calls, lengths are in metres, and the ellipsoid is the one of the leaf set.

**Mass or likelihood.** On a mixed grid the `states` are probability _mass_ per leaf (they sum to 1). The emission terms are _likelihoods_: how well the evidence fits a fish _at_ the leaf, whatever its size. A coarse leaf is not more likely because it is large: its area enters the mass of the state, not the emission. The release prior `initial` is a mass. The recapture term `final` is a within-leaf mean likelihood.

| term                   | function                                                          | on a leaf                                                                                                                                                                                                                                                                                                                            |
| ---------------------- | ----------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| temperature `pdf`      | `temperature_term(diff, grid, differences_std=)`                  | `normal(diff, 0, std)` of the difference at the leaf (`diff_on_leaves`); same `differences_std` (a float, or a DataArray over `cells`, and optionally `time`, for a larger error on some leaves; aligned by `zuniq` when present), same `has_pdf_temperature` flag; missing model values use the water-area-weighted mean by default |
| depth `pdf_bathy`      | `bathy_term(fish_depth, grid, filled_depth_std_m=)`               | the share of the seabed of the leaf deeper than the fish (the quantity of the uniform histogram term), floor 1e-14; time steps without a record are 1                                                                                                                                                                                |
| depth + tide           | `bathy_term(..., ssh=eta, margin_m=)`                             | the fish depth is `max(pressure) - ssh - margin_m`; `margin_m` is the extra depth the seabed may have beyond the chart                                                                                                                                                                                                               |
| seabed tide `pdf_tide` | `tide_term(depth, constants, grid, method="still" or "pedersen")` | `still_tag_tide_likelihood` / `pedersen_tide_likelihood` with the constants of `tide_constants_on_leaves`, `D_c` = `depth_mean` of the leaf, allowed cells = water leaves                                                                                                                                                            |
| acoustic `acoustic`    | `acoustic.emission_probability(tag, grid, buffer_size, steps=)`   | a receiver reaches the leaves that intersect its disc, taken at the level of each leaf (`cone_coverage` per level); detections, `nondetections="mask"` and the flag are the uniform ones                                                                                                                                             |
| initial                | `normal_at(grid, pos, sigma)` (`gaussian_mass_on_leaves`)         | the mass of the Gaussian in the leaf, over its water part (`wet_fraction`, on by default)                                                                                                                                                                                                                                            |
| final (recapture)      | `gaussian_likelihood_on_leaves(grid, pos, sigma)`                 | the within-leaf mean of the Gaussian (integral over the integrated area): an observation multiplied into the last emission, so a flat Gaussian is equal on a level-10 and a level-12 leaf; `emission_on_leaves` refuses a mass as `final`                                                                                            |

- **Acoustic windows.** The detections are counted in the HMM steps `[start, end)`, as the temperature and depth terms do. A leaf grid without `time_bnds` has no windows: pass `steps=steps_from_dataset(diff)` (the steps of the run), or `time_bnds=`, or `time_label="start"`, `"center"` or `"end"` (as `time_label="center"` for the station field below); `time_label="legacy"` reproduces the bins of earlier versions. Without any of these `emission_probability` raises a `TimeStepError`.
- **Depth within a leaf.** A leaf may hold water deeper than its mean. The survival function of the seabed depth is built from the statistics of the leaf: with `shares={depth_m: name}` (the `depth_<name>` shares of `depth_on_leaves(thresholds=)`) it is the piecewise linear function through the shares, as the uniform histogram bins; without, a normal distribution with the mean and std of the leaf (at least `min_std_m`) truncated to `[depth_min, depth_max]`. A fish deeper than `depth_max` of the leaf gets the floor, a fish shallower than `depth_min` gets 1. A leaf without any depth pixel (`depth_filled`, or `depth_count` 0) is a normal around its filled depth with the explicit `filled_depth_std_m`, never NaN.
- **Mass of a Gaussian.** The mass of a leaf is the integral over its area, not the centre value times the area (that is wrong where a leaf is larger than `sigma`). Each leaf near the position is split into children small enough (`sigma / points_per_sigma`) and the values at the children are summed with their areas; distances are geodesic (`geodesic_distances` between the point and each child centre, both on level-29 cells, so the position is not moved to a cell centre). The masses of the water leaves sum to 1; a position more than `truncate` sigma from all water raises. `wet_fraction=True` multiplies by the water share of the leaf.
- **Review rules of the terms.** A fish shallower than `depth_min` of a leaf gets 1 on every path (`shares` or not; the uniform histogram term gives slightly less between two thresholds, the leaf knows the shallowest pixel). `ssh=` is aligned to the fish times by label (nearest within `ssh_tolerance`), a step without SSH is the depth term without tide (flagged in the coordinate `ssh_missing`). `filled_depth_std_m` must be finite and positive; a water leaf with no depth at all raises (run `fill_leaf_depth`, or `allow_missing_depth=True` for the neutral 1, counted). Missing values on water leaves follow one rule for the temperature and the tide terms: they are filled with the water-area-weighted mean (weight = leaf area x wet fraction) of the valid water leaves at that step, and the leaf is kept. For the tide this concerns water leaves without constants or depth; the uniform pipeline follows the same rule (`compute_emission_pdf(missing_cells=)`, `still_tag_tide_likelihood(missing_cells=)`, `pedersen_tide_likelihood(missing_cells=)`, default `"mean"`, with the wet fraction as weight on a one-level grid), so a one-level leaf set and the uniform grid agree when the uniform tide functions get `ocean_mask` and `wet_fraction` (tested); the demo calls them without `ocean_mask`, where they fill nothing, and `merge_tide_with_total` fills the uncovered cells with an unweighted day mean as before; `missing_cells="nan"` recovers the earlier uniform results. Dry (cell, time) pairs of `compute_diff` are filled like other missing values, on the uniform term by default (`dry_cells="fill"`) and on leaves; `dry_cells="exclude"` of the uniform term is not available on leaves yet (the leaf term cannot tell dry from missing values). `temperature_term(missing_leaves=)`: `"mean"` (default) applies that rule, `"drop_step"` drops the step's temperature evidence, `"nan"` removes the leaf from the product (the filled count is the coordinate `filled_leaves`). All terms must be on the HMM time axis already: `emission_on_leaves` raises when the time labels of a term do not match it. A split cap that leaves children larger than `sigma / points_per_sigma` warns with the cap level and the achieved ratio.
- **Acoustic overlap.** After `cone_coverage` (which keeps every cell touching the disc) a coarse leaf gets the share of its area within the radius (sub-cells down to a side of `radius / 8`, geodesic metres); the share is the detection weight. For a small radius requiring more than six splits, the fine cone search samples only the sub-cells near the receiver. With `nondetections="mask"` a leaf is excluded when its share is above `overlap_threshold` (0.5): a leaf mostly out of range can still hold an undetected fish. A one-level set keeps the uniform 0/1 masks.
- **Open item: seabed tide on coarse estuary leaves.** `tide_term` uses `depth_mean` as the water column; on coarse estuary leaves compare it, on real data, with the likelihood averaged over the within-leaf depth distribution.
- **Tide on leaves.** The likelihoods read the `zuniq` constants as they read nested ones; on a leaf set whose leaves all have one level the result equals the uniform path (tested), including the fill of the missing water cells. On days with tide evidence, allowed water leaves without usable constants or depth get the mean likelihood of the evaluated leaves before normalisation.
- **River values.** The terms read values at leaves only through the inputs of the previous section (`diff_on_leaves`, `tide_constants_on_leaves`, where `interpolate_around_obstacles` fills the river). No term needs another value known only at gauges.
- **Combination.** `emission_on_leaves(grid, {"pdf": ..., "pdf_bathy": ..., "pdf_tide": ..., "acoustic": ...}, initial=, final=)` aligns the terms to the time axis of the grid when available, otherwise to the temperature, bathymetry or first time-dependent term, then calls `combine_emission_pdf(missing="neutral")`; `has_pdf_*` flags and the segments' `use_*` work as on the uniform grid. The product is normalised over the leaves, a constant per time step for a likelihood. The `acoustic` term with `nondetections="mask"` is NaN on the leaves it excludes, as on the uniform grid.

## Values from stations (rivers)

Rivers are too narrow and too close to land for the models: river water temperature comes from gauges, and the tide in an estuary from tide-gauge constants. `pangeo_fish.leaf_inputs` puts station values on the leaves; fetching them (KiWIS, Rijkswaterstaat...) stays in the study, which hands over plain tables (`lon`, `lat`, optional `name`; values as a `DataFrame` time x station or a `DataArray` with `station`).

```python
rivers = li.river_leaf_mask(grid, river_polygons, min_fraction=0.05)
temp = li.station_values_on_leaves(
    values, stations, grid, max_distance_m=1_000, region=rivers
)  # (time, cells)
# the station field has no label convention: say where the hourly labels sit
# ("center"), or pass the steps of the run: steps=steps_from_dataset(diff)
diff_river = li.station_temperature_diff(temp, tag_log, time_label="center")
diff_all = li.combine_station_and_model(diff_river, diff_leaves, rivers)

gauges = li.tide_constants_with_gauges(
    tide, gauge_constants, stations, grid, where=rivers, max_distance_m=1_000
)  # tide_source: 0 FES, 1 gauges
```

- **Station to leaf.** `stations_to_leaves` takes the water leaf that contains the station; a station on a land leaf takes the water leaf with the nearest centre (geodesic distance on the WGS84 leaf set, in metres) within `max_distance_m` (required); farther stations are dropped with a warning that names them and their distances.
- **Interpolation.** `station_values_on_leaves` calls `healpix_analyse.interpolate_around_obstacles` at every step: a harmonic field on the water graph, linear in the length along a river between two stations and constant beyond them. Complex constants use amplitude and unwrapped phase, so a phase near +-180 degrees has no jump. A NaN measurement leaves that station out at that step (the field is solved with the others; no station gives NaN everywhere); `region` sets the result to NaN outside the river leaves. Two stations on one leaf are averaged (finite values only) with a warning.
- **Temperature.** The station field is a temperature, not a difference. `station_temperature_diff` gives the tag temperature minus the station temperature, as `diff_z` does for the model (tag minus model), over the same time windows (mean of the observations of a step; NaN without). A gauge has one temperature: the tag depth is ignored, which assumes a river mixed over the depth a tag can reach. `combine_station_and_model` takes the station value on the river leaves and the model value elsewhere (`diff_source` 0 model, 1 stations); a NaN stays NaN, with no silent fallback.
- **Tide.** `tide_constants_with_gauges` is variant B of the Scheldt study: the river leaves (the `where` mask, estuary included) take the gauge constants interpolated along the water, the others keep FES. The constants jump at the edge of the mask (0.23 m at the mouth of the Scheldt study); this is not smoothed. The gauge constants must use the phase convention of the FES constants.
