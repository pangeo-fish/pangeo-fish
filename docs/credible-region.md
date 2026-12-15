# Credible region of the daily position

`credible_region` gives, for each time step, a highest posterior density (HPD) region that holds at least 95 % of the probability of the position. Two maps show it with the decoded track.

## Which cells

The cells (leaves) are taken in decreasing order of probability **per unit area** and their probability is added until it reaches `mass` (default 0.95). The final cell is included whole. With unequal cell areas, an arbitrary subset of whole cells can sometimes reach the same probability with a smaller total area. When all cell areas are equal, the density order is the order of the probabilities.

The area is the **water area of the cell** (`cell_areas_km2(ds)`: `healpix_analyse.leaf_area` on the ellipsoid of the grid, multiplied by `wet_fraction` when the dataset has it), so the cells are ordered by probability per km2 of water and a leaf that is partly land is not favoured (maintainer's choice, 2026-12-04). `states_density` (`compute_states`) divides by the whole leaf area today, so on partly-land leaves the order can differ from that of `states_density`; `cell_areas_km2(ds, water=False)` gives the whole area.

```python
from pangeo_fish import helpers

ds = (
    ...
)  # one grid on "cells" (coordinate zuniq, or cell_ids with level/indexing_scheme/ellipsoid), with "states" and "time"
area = helpers.cell_areas_km2(ds)
region = helpers.credible_region(ds["states"], mass=0.95, area=area)
region["n_cells"], region["area_km2"], region["mass"]  # per time step
```

`region["region"]` is a boolean `(time, cells)` array. `region["mass"]` is the probability reached, at least `mass`.

## Maps

```python
track = ds[
    "viterbi_track"
]  # one cell per time step; or (lon, lat), or a table / trajectory with longitude and latitude on time
kw = dict(release=(lon0, lat0), recapture=(lon1, lat1))

fig = helpers.plot_credible_track(
    ds, region, track, **kw
)  # overview: labels, extent, colour bar chosen automatically
fig = helpers.plot_credible_track(
    ds, region, track, every=2, start="2020-06-20", **kw  # zoom
)
fig = helpers.plot_credible_sheet(ds, region, track, **kw)  # one panel per day
table = helpers.credible_region_table(
    ds, region, track
)  # n_cells, area, mass, track point, track_in_region
```

- Navy, pink, orange run over the period of the zoom. For an overview that uses the same colour for the same date, pass `colour_from=` and `colour_to=` the first and last day of the zoom: the earlier days go from light blue to navy.
- Release is an orange triangle, recapture a pink star (`release=`, `recapture=`, `(lon, lat)`).
- Consecutive days at the same point share one label (`"06/01-06/09"`); each label takes the first of eight offsets where it overlaps no other label.
- The cells are drawn with the vertices of `healpix_geo` on the ellipsoid recorded in the grid (WGS84 when none is recorded, with a warning).
- Land: `coastline=` takes a shapely geometry (polygons are filled grey), a GeoDataFrame, or a list of `(lon, lat)` arrays. Without it the leaves of the grid that are land (`mask` False) are filled grey, and a grid without `mask` has no coast drawn. The functions use no coastline data of their own.

- A track may miss days (a `(time, cells)` array with an empty row, or a table without that time): the point is NaN, not drawn, and `track_valid` is False in the table.
- Longitudes on the maps are continuous over the grid: −180° to 180° for a grid that does not cross the antimeridian, 0° to 360° for one that crosses it (and not Greenwich). The cells, the track, release, recapture and the coastline may come in either convention. The table keeps the longitudes of the track as given. A grid that goes all round the globe, or holds a pole, is not supported.
