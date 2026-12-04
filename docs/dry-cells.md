# Dry cells in hourly shelf models

In tidal shelf models, the water column of a sea cell is `H0 + XE`: the static
depth plus the sea surface height. pangeo-fish calls a sea cell **dry** at time
`t` when `H0 + XE <= min_water_depth` (an argument of `compute_diff`; `0.0` means
strictly dry).

## Where it happens

Only the Copernicus Marine NWSHELF hourly product (`cmems_mod_nws_phy-tem_anfc_1.5km-3D_PT1H-i`)
shows dry cells in practice. The NWS model has no wetting and drying: it runs with a
10 m minimum depth and the fields are interpolated back to the real depths
(NWS Product User Manual 3.0, §2b). The distributed static depth `H0` is the real
bathymetry, so on tidal flats `H0 + XE` falls below zero at low tide while the
temperature stays finite. Dry cells can therefore not be detected from `TEMP`.

| Area (NWS hourly)     | Day                      | Dry (cell, time) pairs | Max dry share of sea cells |
| --------------------- | ------------------------ | ---------------------- | -------------------------- |
| Mont-Saint-Michel bay | 2025-03-31 (spring tide) | 179                    | 24 / 356                   |
| Mont-Saint-Michel bay | 2025-04-06 (neap tide)   | 4                      | 1 / 356                    |
| Western Scheldt       | 2025-03-31               | 351                    | 38 / 163                   |
| Western Scheldt       | 2025-04-06               | 427                    | 37 / 163                   |

IBI (hourly and daily) and GLORYS have a minimum static depth of 5 m and 7 m and
show no dry cells.

## What `compute_diff` does

- `min_water_depth="auto"` (default): if the model has dry cells (`H0 + XE <= 0`),
  their `diff` becomes NaN, which removes them from the combined probability
  later on (the likelihood is NaN there, see {doc}`how-likelihoods-are-built`), and a
  `DryCellWarning` (a `UserWarning`) reports how many. **In practice this happens
  only with the North-West Shelf hourly product, so with NWS the dry cells are
  excluded automatically.** IBI (hourly and daily) and the global products have no
  dry cells: their result is returned unchanged.
- `min_water_depth=0.0` or a positive number: the same masking, always applied.
  A positive value also excludes nearly dry cells.
  `diff.attrs["min_water_depth"]` records the value used.
- `min_water_depth=None`: the dry cells are kept (the behaviour before this option
  existed); a warning still reports them.
- A time step without any wet sea cell with a valid `diff` is never masked (the
  warning lists the time steps where every sea cell is dry).
- `H0`, `XE` and `ocean_mask` are not modified.

```python
diff, _ = compute_diff(
    reference_model=model,
    tag_log=tag["dst"].ds,
    relative_depth_threshold=0,
    # min_water_depth="auto" is the default; pass None to keep dry cells
)
```

Older pangeo-fish versions ignore the argument silently; the warning and the
`min_water_depth` attribute show that the masking ran.

With daily products and IBI this is a no-op (no dry cells).

## Dry cells in the likelihood

`compute_diff` turns the `diff` of a dry pair into NaN. The emission step
(`compute_emission_pdf`) then sees a water cell without a value. With the default
`missing_cells="mean"` it gives that cell the water-area-weighted mean likelihood of
the valid water cells of the step, like any other water cell without a value
(see {doc}`how-likelihoods-are-built`), and counts it in `filled_cells`; the
attribute `n_dry_pairs_filled` counts the dry pairs among them.

**Why the default fills them.** The dry-cell detection is an estimate, not an
observation:

- the NWS model has no wetting and drying (10 m minimum depth), so `H0 + XE` is
  computed from a depth the model does not use;
- `H0` is the mean depth of a 1.5 km cell, which says little about a tidal flat
  inside it;
- the vertical datum of `H0` against `XE` is not checked;
- the regridding spreads NaN by about one ring of cells around the dry area.

Excluding such a cell removes it from the product at that step, which can remove
the real position of the fish; filling it keeps it supported by the other terms.

**Options.**

- `compute_emission_pdf(..., dry_cells="exclude")`: dry pairs are not water at
  that step, they are never filled and stay NaN (this needs `H0` and `XE` in `diff_ds`, it raises without them; without the
  `min_water_depth` attribute, e.g. IBI, daily products or GLORYS, there is no dry pair
  and nothing is excluded).
  `attrs["dry_cells"]` records `"fill"` or `"exclude"`.
- `compute_diff(..., min_water_depth=None)`: the model temperature is kept on
  dry cells, so nothing is missing (the warning still reports them).
- `missing_cells="nan"` keeps every missing cell NaN, dry or not.

On leaf sets the leaf temperature term fills dry pairs like other missing values;
`dry_cells="exclude"` is not available there yet.

## Things to know

- The check reads `H0` and `XE` for the whole period once inside `compute_diff`
  (2D fields, much smaller than the 3D temperature); `diff` itself stays lazy.

- The check runs on the native model grid, before regridding. Regridding spreads
  NaN by about one ring, so wet neighbours of dry cells are also lost (in the
  Western Scheldt at low spring tide, the wet HEALPix cells drop by about 20 % at
  level 12 and more at levels 11 and 13). Level 12 (about 1.5 km) is closest to
  the native NWS grid.
- `count_dry_cells` on a regridded dataset does not detect dry cells. Run it on
  the native model grid.
- If another likelihood (for example an acoustic detection buffer) only covers dry
  cells at some time step, the product of the probabilities is `NaN` in every cell
  there. Check `combined["pdf"].sum(spatial_dims)` before running the HMM.
- Wet cells shallower than 10 m are also interpolated from the model's 10 m water
  column, and the NWS manual advises against using them directly where they are
  widespread. Use a positive `min_water_depth` to be stricter.
- Levels above the instantaneous surface (`depth + XE < 0`) are not removed: their
  depth is set to 0 (see {doc}`how-likelihoods-are-built`).

`pangeo_fish.drycells.count_dry_cells(model)` gives the number of dry cells per
time step for a loaded model.
