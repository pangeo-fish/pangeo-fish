# Behaviour segments

A _segment_ is a stretch of time of one tag with one behaviour (`alive`, `seabed`, `surface_drift`, `out_of_water`, ...).
Segments are facts about the tag, like the tagging events: they are written in `segments.csv` in the tag folder, `open_tag` reads them into the group `segments` of the tag, and a run stores a copy of the table it used (`write_segments`), so that the run keeps what it used even if the tag file changes later.
Detectors that suggest segments are separate from this table: it only holds the decision.

## The table

One row per segment.

| column                   | required | content                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| ------------------------ | -------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `start`, `end`           | yes      | UTC timestamps. A segment covers `[start, end)`. Times without a time zone are read as UTC.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| `kind`                   | yes      | The behaviour, a non-empty string. Kinds are case-sensitive (`Alive` and `alive` are two kinds). All the segments of a kind share one `predictor_index` value, hence one sigma (the index is per kind, as with `single_behav=True` of `optimize_pdf`).                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| `evidence`               | no       | The emission terms that carry information in the segment, canonical names joined by `+`: `temperature`, `bathy`, `tide`, `acoustic`, `light`; or the name of any term variable of the dataset (`pdf_wave`). `none`: no term is used. An empty cell (and only an empty cell): every term is used. `seabed_depth` is reserved for a future term (the tag lies on the seabed, so the depth of the seafloor is the depth of the tag): naming it is an error ("reserved, not implemented yet").                                                                                                                                                                                                     |
| `max_speed_km_per_day`   | no       | The upper bound of the movement of the behaviour, a speed in km per day. It is the `maximum_speed` of `optimize_pdf`: the upper bound of sigma of the behaviour is this speed times the time step times `adjustment_factor`. It must be above 0, and the resulting bound must not be below `sigma_min` (the error names the kind).                                                                                                                                                                                                                                                                                                                                                             |
| `fixed_sigma_km_per_day` | no       | Instead of a bound: the sigma of the behaviour, held fixed. A _diffusion scale_ with the convention of `sigma_km_per_day` of the run parameters: the sigma of a time step is `fixed_sigma_km_per_day * sqrt(step / 1 day)`, so the tag file does not depend on the time step of the HMM (0.64 km per daily step is `0.64`). `optimize_pdf` does not search it (joint and independent fits) and records the sigma per step in `params["fixed_sigma"]`; on mixed grids it must not exceed `max_step_km`, and a fixed sigma that is small compared to the coarse water leaves is reported in `params["stuck_leaves"]` (with a warning). Not together with `max_speed_km_per_day` in the same row. |
| `reason`, `source`       | no       | Free text: why, and who or which detector (with its parameters) proposed it.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |

Times may mix precisions in one column (`2022-06-01` and `2022-06-03T12:00`). `read_segments` accepts a path, a file, a `DataFrame`, a `Dataset` or a node of a tag (`read_segments(tag["segments"])`), and refuses a table that is not valid: unknown columns, empty kinds, `start >= end`, rows not sorted by `start`, overlapping segments (a segment may start exactly where the previous one ends), unknown evidence names (the error lists the valid ones), `none` together with other names, a speed or sigma that is not above 0, and different limits for segments of the same kind.
A `segments.csv` with a header only, or an empty file, gives no `segments` group.

## Time steps are intervals

A step of the HMM is an interval, not an instant. The steps are the intervals `time_bnds` when the dataset has them; otherwise they are inferred from a regular time axis with `step_label`:

- `"start"` (default): the label is the start of the step, `[t, t + dt)`;
- `"center"`: `[t - dt/2, t + dt/2)`: daily means labelled 12:00 are `"center"`, so that the step labelled 2022-06-02 12:00 is the whole day of the 2nd;
- `"end"`: `[t - dt, t)`.

A step may overlap several segments. Then

- a term is used in the step only if every overlapping segment uses it;
- the `predictor_index` of the step is the kind of the overlapping segment with the largest ceiling of sigma _per time step_: `max_speed_km_per_day * step * adjustment_factor` (as `optimize_pdf` computes its upper bound; pass the same `adjustment_factor` to `stamp_segments`) against the per-step fixed sigma `fixed_sigma_km_per_day * sqrt(step / 1 day)`; a kind without limit uses `default_max_speed_km_per_day` if given and is otherwise unbounded; ties go to the first segment of the table;
- a step partly outside every segment is decided by the part that overlaps; a step wholly outside is an error, unless `outside="<kind>"` is given: the evidence and limits of that kind of the table are used if it appears there, otherwise every term and `default_max_speed_km_per_day`.

## The order of the operations

The flags come **before** the terms are multiplied; `predictor_index`, the kinds and the limits come **after**. `predictor_index` is never multiplied in (it is in the default `exclude` of `combine_emission_pdf` and `normalize_pdf`).

```python
from pangeo_fish import segments
from pangeo_fish.helpers import (
    normalize_pdf,
    optimize_pdf,
    compute_states,
    decode_trajectories,
)
from pangeo_fish import runstore

table = segments.read_segments(tag["segments"])

# 1. before combining: use_<term> = does the segment use the term? (the producers'
#    has_<term> flags are left alone; the combination uses has * use)
terms = segments.apply_segment_evidence(terms, table, step_label="center")

# 2. combine and normalise (missing="neutral" is the default)
combined, _ = normalize_pdf(ds=terms, chunks=chunks)

# 3. after combining: predictor_index, predictor_kinds, sigma_bounds
combined = segments.stamp_segments(combined, table, step_label="center")

# 4. fit, then the usual steps; write the combined step and the copy of the table
params, combined = optimize_pdf(ds=combined, target_root=run, save_parameters=True, ...)
runstore.write_step(combined, run, "combined")
segments.write_segments(run, table)
states = compute_states(target_root=run, chunks=chunks)
tracks = decode_trajectories(target_root=run, chunks=chunks)
```

- `apply_segment_evidence(ds, segments)`: adds one variable `use_<suffix>` on `time` for each term whose producer flag is `has_<suffix>` (`use_pdf_temperature`, `use_pdf_bathy`, `use_pdf_tide`, `use_pdf_acoustic`, ...): 1 where every segment overlapping the step lists the term in `evidence`, 0 where not. The producers' `has_*` flags are not touched: they stay pure data flags (they still show a misaligned time axis, and a stored flag never carries a segment decision). The combination uses a term where `has * use` is 1: a step with data outside the segment's evidence is neutral; a step inside the evidence without data is neutral; both: the term is used. `use_*` variables are never terms, are not carried on in the combined product, and `max_missing_fraction` counts only the steps where `use` is 1, so a tide used in a short seabed segment is not refused. Without an `evidence` column the dataset is returned unchanged (every term is used). `use_flags` makes the same variables from a time axis alone. A term without a canonical name (`pdf_wave`) must be named in some row of the `evidence` column when the table restricts terms, else `apply_segment_evidence` raises (the table does not say where to use it; or pass `terms=[...]` to leave it out): it is never multiplied in silently, in a `none` segment for example. The step intervals used are recorded in the attributes `segment_step_label`, `segment_time_bnds` and `segment_outside`, and `stamp_segments` refuses other values. With `missing="keep"` the `use_*` variables are ignored, with a warning. An acoustic term without its `has_pdf_acoustic` still honours `use_pdf_acoustic`.
- `time_bnds` (a variable or a coordinate on `time` and `bnds`) is never multiplied in and is carried through `combine_emission_pdf` and `normalize_pdf`; `optimize_pdf`, `compute_states` and `decode_trajectories` set it aside for the HMM.
- `stamp_segments(combined, segments)`: adds the variable `predictor_index` and the attributes `predictor_kinds` (the kind of each index value, order of first appearance unless `kinds=` is given) and `sigma_bounds` (`movement_limits_from_segments`).

## In a run

The limits are plain JSON numbers with their units in the names, so the combined step stores them and reads them back:

```python
{"0": {"max_speed_km_per_day": 60.0}, "1": {"fixed_sigma_km_per_day": 1.5}}
```

`optimize_pdf` reads this form (keys may be strings after a round trip) as well as the form of `stamp_parameter_indices_from_mask` (`{index: (min speed, max speed)}` with `pint` speeds), and returns the plain form. The kind of each `predictor_index` value is the attribute `predictor_kinds` of the combined step, next to `sigma_bounds` (also keyed by the index): the combined step owns both, so redoing it replaces both.

The `use_*` variables are not stored in the run: they are a function of the table, the time axis and `step_label`, so they are recomputed from the copy of the table (`apply_segment_evidence(terms, open_segments(run), ...)`); storing them next to the terms would leave a stale decision behind when the table or the terms change.

`write_segments(run, table)` stores the table as the child group `segments` of the run (a plain table on the dimension `segments_segment`, written with `write_source`) and `open_segments(run)` reads it back as the same table. As with every part of a run, it is never overwritten. Deleting from the node `segments` also deletes the steps computed from it. Call `write_segments` once per run, next to the write of the combined step.

## Bounds of the passive segments from the ocean-model currents

A passive behaviour (`drift`, `carcass_drift`: carried by the water) cannot move faster than the water. `pangeo_fish.currents.max_current_speed` gives the maximum current speed of the study area in km per day (1 m/s is 86.4 km per day), and `drift_bounds` turns it into the values of `max_speed_km_per_day`. Decided by the maintainer on 2026-12-03: `drift` and `carcass_drift` get the maximum current speed; `weakened` gets this plus one third of the bound of `alive`.

The currents are the `uo` and `vo` of the same Copernicus Marine datasets as `load_model`, which loads them lazily next to the temperature when asked: `load_model(..., variables=["uo", "vo"])` (they keep their names and get the same time, space and depth selection; without `variables` the output is unchanged). The variables must be in the temperature dataset of the product, and a source that does not have them raises an error. The source is chosen by the caller: the IBI hourly 3D analysis/forecast `cmems_mod_ibi_phy_anfc_0.027deg-3D_PT1H-m` contains the tides, but the Copernicus hourly 3D products are deleted on a rolling window of about two years, so an older period needs the reanalysis (multi-year) product of the region instead (hourly where it exists; a daily mean lacks the tidal currents and gives a lower bound). `.zarr` stores and `.parq` references work too when they hold `uo` and `vo`.

Products whose currents are in a separate dataset (the IBI reanalysis `phy-temp`, the North-West Shelf `-tem-` product) have no `uo` / `vo` in the dataset `load_model` opens, and `load_model(..., variables=["uo", "vo"])` raises an error. For them, open the currents dataset lazily yourself and pass it to `max_current_speed`:

```python
import copernicusmarine as cm

currents = cm.open_dataset(
    dataset_id="<currents dataset id of the product>",
    variables=["uo", "vo"],
    minimum_longitude=-10,
    maximum_longitude=2,
    minimum_latitude=44,
    maximum_latitude=52,
    start_datetime="2015-06-01",
    end_datetime="2015-06-30",
)
r = max_current_speed(currents, depth_range=(0, 100))
```

Warning: hourly 3D `uo` / `vo` over months are tens of GB, read remotely several times by `max_current_speed` (the maximum first, then the comparisons): keep the box and the period as small as the study needs.

```python
from pangeo_fish.helpers import load_model
from pangeo_fish.currents import max_current_speed, drift_bounds

model = load_model(
    tag_log=tag_log,
    time_slice=slice("2025-06-01", "2025-06-30"),
    bbox={"longitude": (-10, 2), "latitude": (44, 52), "max_depth": 150},
    copernicus_model_name="cmems_mod_ibi_phy_anfc_0.027deg-3D_PT1H-m",
    variables=["uo", "vo"],
)
r = max_current_speed(model[["uo", "vo"]], depth_range=(0, 100))
bounds = drift_bounds(r["max_km_per_day"], alive_max_km_per_day=60.0)
# {"drift": v, "carcass_drift": v, "weakened": v + 20.0}
```

`load_model` cuts the depth at `bbox["max_depth"]` minus the lowest sea surface height, for the currents as for the other variables: `max_depth` must be above the bottom of `depth_range` (here 150 m for 100 m), otherwise the deepest levels of the range are missing.

The result also gives where and when the maximum occurs (`where`), the depth range used, and the numbers of values, cells and times. The surface layers carry the fastest currents, so `depth_range` matters; the bound is the maximum (`r["max_km_per_day"]`): a bound below the true maximum would make the fastest currents infeasible. `quantile=0.99` is only an optional diagnostic (it shows whether the maximum is a single-cell spike, at a river mouth or a strait for example), not the bound. `depth_range` is positive down and a negative (elevation) depth coordinate is refused; a box that crosses the antimeridian has `lon_min > lon_max`. `region` is a box, a shapely polygon or a boolean mask. The reduction is dask friendly: the maximum is computed first as a number, then compared chunk by chunk, so the speeds are never held whole in memory.
