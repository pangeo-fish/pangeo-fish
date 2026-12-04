# Time steps

The HMM has one step per time label of the reference model.
A step is a **window `[start, end)` in UTC**: the start is included, the end is not.
One function defines the windows, {py:func}`pangeo_fish.time_steps.hmm_time_steps`, and every part of the likelihood uses its result, so an observation is in the same step for the temperature, the depth, the station values and the behaviour segments.

## The rule

1. If the model has bounds (`time_bnds`, or the variable named by `time:bounds`), the windows are those bounds.
2. Else the windows come from the convention of the time labels, `time_label`:

   | `time_label` | the label is...       | window of the label `t` (step `dt`) |
   | ------------ | --------------------- | ----------------------------------- |
   | `"start"`    | the start of the step | `[t, t + dt)`                       |
   | `"center"`   | the middle            | `[t - dt/2, t + dt/2)`              |
   | `"end"`      | the end of the step   | `[t - dt, t)`                       |

3. `time_label="auto"` (the default of `compute_diff`) takes the first that applies: the bounds; a `time_label` recorded in the dataset attributes; the convention documented for the product (`copernicus_model_name`, set by `load_model`). If none applies it **raises**: nothing is guessed. Pass `time_label` explicitly.
4. `time_label="legacy"` gives the windows of versions before this change (see below).

The run records `hmm_time_step` (ISO 8601 duration, or `"irregular"`), `time_label` and `time_label_source` in the attributes of the difference, and the windows as the coordinate `time_bnds`.

## Conventions of the Copernicus Marine products

| Product (end of the dataset id) | `time_label` | Source                                                                                                                                                                                                                                   |
| ------------------------------- | ------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `P1D-m` (daily mean)            | `start`      | labels read on 2026-12-04 with `copernicusmarine.open_dataset`: 00:00, no `time_bnds`, no time `cell_methods`; `field_type: mean` for IBI. The day that starts at the label is assumed. **To be confirmed against the product manuals.** |
| `PT1H-m`, `PT6H-m`              | `center`     | labels on the hour; the window centred on the label as before. **Not confirmed against the manuals.**                                                                                                                                    |
| `-i` (instantaneous)            | `center`     | an instant has no coverage: the tag records around it are used.                                                                                                                                                                          |

The datasets do not carry the information themselves, which is why the convention is a table of the library and recorded in the run.

## The half-day error of earlier versions

Before this change the windows were centred on the labels whatever the product: the edges were halfway between the labels and the intervals were right-closed, `(edge_i, edge_i+1]`.

- A **daily mean labelled 00:00** (IBI reanalysis `cmems_mod_ibi_phy-temp_my_0.027deg_P1D-m`, GLORYS12 `cmems_mod_glo_phy_my_0.083deg_P1D-m`, the global analysis `P1D-m`) got the tag records of the previous 12:00 to 12:00. If the mean covers 00:00 to 24:00 the records are **half a day off**, and the first day of the track got no step.
- Runs affected: those made with a `P1D-m` model, through `compute_diff`, `station_temperature_diff` or a bathymetry maximum built with `reshape_by_bins` on that axis (temperature, depth and river terms). Recompute them.
- **Hourly and 6-hourly models whose labels are the centre of the window: the same steps** as before. Only an observation exactly on an edge (for instance at 00:30 for hourly labels) moves, to the later step, because the windows are now `[start, end)`.
- To reproduce an old run, pass `time_label="legacy"`.

## HMM steps finer than the model

`hmm_time_step` sets the width of the HMM steps independently of the model (`hmm_time_steps`, `compute_diff` and `station_temperature_diff`; default `None`: the steps are the model windows). It is meant for a daily model used with an hourly HMM:

```python
diff, _ = compute_diff(
    reference_model=model,
    tag_log=tag_log,
    relative_depth_threshold=0,
    time_label="start",
    hmm_time_step="1h",
)
```

- The HMM steps are the regular windows `[t, t + hmm_time_step)` that cut each model window from its start (00:00 for a daily model): 24 steps per day for `"1h"`.
- Each step takes the model value of the model window that **contains** it, `[D, D+1)` for a daily model, so the daily value is applied to every hour of its day. The model is not interpolated.
- Tag records and station values are aggregated over the HMM window, not over the model window; `segments.step_intervals` (with the `time_bnds` of the run) and `bathy_term` (with `reshape_by_steps(tag, steps)`) use the same windows.
- `hmm_time_step` must divide every model window (else `ValueError`) and not exceed it: only finer steps are supported for now. It cannot be combined with `time_label="legacy"`.
- The run records `hmm_time_step`, `model_time_step`, `model_time_label` and `time_label` in the attributes, the HMM windows in the coordinate `time_bnds` and the model window of each step in `model_time_bnds`.

## How each step is aggregated

- Temperature: the tag records of the step are compared with the model at their depth, and the differences are averaged over the records of the step (`compute_diff`, `diff_z`).
- Station values (river gauges): the mean of the tag temperature over the records of the step, minus the station value of the step (`station_temperature_diff`); the tag depth is ignored.
- Depth: the **maximum** pressure of the step. `leaf_terms.bathy_term` takes either the maximum per step (a `DataArray` on `time`) or the tag cut into the steps (a `Dataset` with `pressure`, or a `DataArray` on `time` and `obs`, as `reshape_by_steps` returns) and takes the maximum itself, as the uniform path (`bathy.batch_compute_pdf_bathy`) does.
- A step without record is NaN (no information).
- Behaviour segments (`segments.step_intervals`) use the same windows, from the `time_bnds` of the dataset; a segment that starts exactly at the end of a window is not in it.

## Use

```python
from pangeo_fish.time_steps import hmm_time_steps, reshape_by_steps

steps = hmm_time_steps(reference_model, time_label="auto")
per_step_tag = reshape_by_steps(tag_log, steps)  # time x obs
deepest = per_step_tag["pressure"].max("obs")
```
