# Credible region of the daily position

`credible_region` gives, for each time step, the smallest area that holds 95 % of the probability of the position (a highest posterior density region). Two maps show it with the decoded track.

## Which cells

The cells (leaves) are taken in decreasing order of probability **per unit area** and their probability is added until it reaches `mass` (default 0.95). The result is the region of least area with that probability. It is not the set of cells with the largest probability: on a mixed-level grid a large leaf holds more probability than a small one only because it is large. On a one-level grid all cells have the same area and the order is the order of the probabilities.

The area is the **whole area of the cell** (`healpix_analyse.leaf_area` on the ellipsoid of the grid, `cell_areas_km2(ds)`). This is the area that `states_density` uses (`compute_states`), so the order of the cells is the order of `states_density`. To count the area of the region as water only, pass `area=cell_areas_km2(ds, water=True)` (multiplied by `wet_fraction`); the cells are then ordered by probability per km2 of water.

```python
from pangeo_fish import helpers

ds = ...  # one grid on "cells" (coordinate zuniq, or cell_ids with level/indexing_scheme/ellipsoid), with "states" and "time"
area = helpers.cell_areas_km2(ds)
region = helpers.credible_region(ds["states"], mass=0.95, area=area)
region["n_cells"], region["area_km2"], region["mass"]   # per time step
```

`region["region"]` is a boolean `(time, cells)` array. `region["mass"]` is the probability reached, at least `mass`.

## Maps

```python
track = ds["viterbi_track"]  # one cell per time step; or (lon, lat), or a table / trajectory with longitude and latitude on time
kw = dict(release=(lon0, lat0), recapture=(lon1, lat1))

fig = helpers.plot_credible_track(ds, region, track, every=10, **kw)                    # overview
fig = helpers.plot_credible_track(ds, region, track, every=2, start="2020-06-20",       # zoom
                                  **kw)
fig = helpers.plot_credible_sheet(ds, region, track, **kw)                              # one panel per day
table = helpers.credible_region_table(ds, region, track)  # n_cells, area, mass, track point, track_in_region
```

- Navy, pink, orange run over the period of the zoom. For an overview that uses the same colour for the same date, pass `colour_from=` the first day of the zoom: the earlier days go from light blue to navy.
- Release is an orange triangle, recapture a pink star (`release=`, `recapture=`, `(lon, lat)`).
- Consecutive days at the same point share one label (`"06/01-06/09"`); each label takes the first of eight offsets where it overlaps no other label.
- The cells are drawn with the vertices of `healpix_geo` on the ellipsoid recorded in the grid (WGS84 when none is recorded, with a warning).
- Land: `coastline=` takes a shapely geometry (polygons are filled grey), a GeoDataFrame, or a list of `(lon, lat)` arrays. Without it the leaves of the grid that are land (`mask` False) are filled grey, and a grid without `mask` has no coast drawn. The functions use no coastline data of their own.
