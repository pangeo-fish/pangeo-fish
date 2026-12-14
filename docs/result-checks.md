# Checks on the result

The checks of `pangeo_fish.diagnostics` that read the final posterior (`states`),
after the run. They report; they do not change the result.

## Mass at the open edge of the domain

If the edge of the study domain is only a line drawn on the sea (a box, a study
polygon), the fish may really be beyond it. The edge then acts as a sink: the
posterior piles up against it and the track is wrong near it. Mass at the coast
is normal; mass at the open edge is the warning.

`check_boundary_mass` finds the water cells (leaves) at the open edge, takes the
share of the probability mass in that band at each time step, and compares it with
the share of the water area of the band, so that a band that is a large part of a
small domain is not flagged by itself.

```python
from pangeo_fish.diagnostics import check_boundary_mass

report = check_boundary_mass(
    states, grid
)  # grid: the dataset with mask / zuniq / cell_ids
report[["max_edge_mass", "max_edge_mass_time", "edge_area_share", "flagged"]]
```

`states` is the probability **mass** per cell or leaf (`states`, not
`states_density`; on a mixed grid the leaves have different areas). It may be dask
backed: the sums over the cells are made in one pass and only the series over time
is held in memory. Pass the original grid in the same cell order when the
posterior does not carry its land mask.

### The edge band

- The first ring of the band contains water cells that touch the outside of the
  domain by an edge or a vertex (`width=1`, the default). Each additional ring
  extends the band by one neighbouring water cell. On a mixed grid a ring of
  coarse leaves covers more distance than a ring of fine ones.
- **Uniform HEALPix grid** (`cell_ids` with the `level` attribute): the cells of the
  grid are the domain. A cell that is not in the grid is outside; a cell of the grid
  with `mask` False is land. Keep the land cells in the grid (with `mask` False):
  with land cells removed, the coast and the edge look the same.
- **Mixed-level leaf set** (`zuniq`): with the `leaf_grid` attribute of
  `build_leaf_set` and a `study_area`, the outside is what does not touch the
  polygon: the wall leaves and the places beyond. Without a polygon the outside is
  every place that no leaf covers. With `drop_land=True` and no polygon, removed
  land and the outside cannot be told apart: the result says so
  (`separated=False`), the band then includes the coast, and the run is **not**
  flagged (a warning says that the check was not applied).
- With a study polygon, water touching its outside is counted as being at the
  edge. Where the polygon follows the shoreline, inspect the flagged leaves
  against the shoreline to distinguish coast from a boundary across water.

### The result

A dataset with `edge_mass` along `time` (0 to 1), and the scalars
`max_edge_mass`, `max_edge_mass_time`, `edge_area_share` (share of the water area
in the band, using `wet_fraction` on mixed grids), `n_edge_cells` and `flagged`.
The attributes give `separated`, a `note` on how the outside was found, `width`,
`threshold` and `area_factor`.

The run is flagged, with a `UserWarning`, when `max_edge_mass > threshold` and
`max_edge_mass > area_factor * edge_area_share`. The defaults (`threshold=0.2`,
`area_factor=2`) are a first choice, not a calibrated value: a fish that really is
at the edge of its range for a few days also shows a peak, so read the time series
and the place before enlarging the domain.
