# Time steps

The HMM has one step per time label of the reference model.
A step is a **window `[start, end)` in UTC**: the start is included, the end is not.
One function defines the windows, {py:func}`pangeo_fish.time_steps.hmm_time_steps`, and every part of the likelihood uses its result, so an observation is in the same step for the temperature, the depth, the station values, the acoustic detections and the behaviour segments.

## The rule

1. If the model has bounds (`time_bnds`, or the variable named by `time:bounds`), the windows are those bounds.
2. Else the windows come from the convention of the time labels, `time_label`:

   | `time_label` | the label is...       | window of the label `t` (step `dt`) |
   | ------------ | --------------------- | ----------------------------------- |
   | `"start"`    | the start of the step | `[t, t + dt)`                       |
   | `"center"`   | the middle            | `[t - dt/2, t + dt/2)`              |
   | `"end"`      | the end of the step   | `[t - dt, t)`                       |

3. `time_label="auto"` (the default of `compute_diff`) takes the first that applies: the bounds; a `time_label` recorded in the dataset attributes; the convention **verified** for the exact dataset id (`copernicus_model_name`, set by `load_model`; table below). If none applies it **raises**: nothing is inferred from the name of a product. Pass `time_label` (or `time_bnds`). An explicit `load_model(time_label=...)` (`"start"`, `"center"` or `"end"`) is recorded in the attributes of the model, so `compute_diff` uses it without being told again. An explicit label replaces the verified convention of a Copernicus Marine dataset id; `load_model` warns (`UserWarning`) when the two differ. A store can carry its convention itself: a `time_bnds` variable, or a dataset attribute `time_label`.
4. `time_label="legacy"` gives the windows of versions before this change (see below).

The run records `hmm_time_step` (ISO 8601 duration, or `"irregular"`), `time_label` and `time_label_source` in the attributes of the difference, and the windows as the coordinate `time_bnds`.

## Conventions of the Copernicus Marine products

The suffix of a dataset id (`P1D-m`) gives the averaging period and type, not where the label sits in it. The product manuals (GLORYS12, IBI and North-West Shelf reanalysis PUMs) describe midnight-to-midnight daily means centred at noon: a service can serve them labelled 00:00 or 12:00. So `auto` only knows the datasets whose served labels were **checked against the actual coordinates**, and uses an entry only when the axis it is given has the checked step and phase (daily means at 00:00; a noon axis of the same id raises and asks for `time_label` or `time_bnds`) (`copernicusmarine.open_dataset`, 2026-12-04–05; the datasets carry no `time_bnds` and no time `cell_methods`):

| Dataset id                                      | `time_label` | Checked                                                       |
| ----------------------------------------------- | ------------ | ------------------------------------------------------------- |
| `cmems_mod_ibi_phy-temp_my_0.027deg_P1D-m`      | `start`      | daily mean served at 00:00                                    |
| `cmems_mod_glo_phy_my_0.083deg_P1D-m`           | `start`      | daily mean served at 00:00                                    |
| `cmems_mod_nws_phy-t_my_7km-3D_P1D-m`           | `start`      | daily mean served at 00:00                                    |
| `cmems_mod_nws_phy-tem_anfc_1.5km-3D_PT1H-i`    | `center`     | hourly instants on the hour (window centred on the instant)   |
| `cmems_mod_glo_phy-thetao_anfc_0.083deg_PT6H-i` | `center`     | 6-hourly instants on the hour (window centred on the instant) |

Any other dataset (the IBI analysis/forecast hourly means, whose PUM describes half-hour-centred hourly means and 25-hour daily fields; the global analysis daily means; another access path) needs an explicit `time_label`. A noon-labelled daily mean needs `time_label="center"`: it gives the same windows `[D, D+1)` as the midnight-labelled one with `"start"`.

## The half-day error of earlier versions

Before this change the windows were centred on the labels whatever the product: the edges were halfway between the labels and the intervals were right-closed, `(edge_i, edge_i+1]`.

- A **daily mean labelled 00:00** (IBI reanalysis `cmems_mod_ibi_phy-temp_my_0.027deg_P1D-m`, GLORYS12 `cmems_mod_glo_phy_my_0.083deg_P1D-m`; the global analysis daily means were not checked) got the tag records of the previous 12:00 to 12:00. If the mean covers 00:00 to 24:00 the records are **half a day off**, and the first day of the track got no step.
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
- The HMM steps are cut to the tag period (the step of the first record to that of the last), so there are no empty steps around it.
- Tag records and station values are aggregated over the HMM window, not over the model window; `segments.step_intervals` (with the `time_bnds` of the run) and `bathy_term` (with `reshape_by_steps(tag, steps)`) use the same windows.
- `hmm_time_step` must divide every model window (else `ValueError`) and not exceed it: only finer steps are supported for now. It cannot be combined with `time_label="legacy"`.
- The run records `hmm_time_step`, `model_time_step`, `model_time_label` and `time_label` in the attributes, the HMM windows in the coordinate `time_bnds` and the model window of each step in `model_time_bnds`.

## Why the median is the default

Within a window the fish may cross the thermocline or its depth may jump, so a few records meet the wrong model level and give large differences. The median is robust to these outliers; the mean weights every record equally. On shad A19845 with hourly steps, the median of the earlier study code and of the new path agreed within 0.015 °C, while the mean differed by up to 0.9 °C. **This default changes the results of every run**: pass `aggregate="mean"` to `compute_diff` (and `station_temperature_diff`) to reproduce the old ones.

## The windows travel with the run

The windows are the coordinate `time_bnds` (with `model_time_bnds`, `model_time` and `model_index` for `hmm_time_step`) on `time` and `bounds`. `compute_diff` writes them; `regrid_dataset_hpresample`, `compute_emission_pdf`, `combine_pdfs`, `normalize_pdf`, the run store (`open_step`, `open_terms`) and the segments (`apply_segment_evidence`, `stamp_segments`) carry them (`carry_time_bounds`), so the behaviour segments are applied to the very windows of the likelihood, shortened windows and gaps included. A dataset that records `hmm_time_step` but has lost `time_bnds` is refused by the segments instead of guessing windows from the labels.

`station_temperature_diff` and `diagnose_depth_vs_bathymetry` take the same windows with `steps=steps_from_dataset(diff)` (or `time_bnds=` for explicit windows); they refuse steps of another time axis. A station field has no label convention, so without them pass `time_label` (hourly values on the hour: `"center"`).

`load_model` keeps every model window that meets the period of the tag, including the window that contains its start (a daily mean labelled 00:00 for a tag released at 11:07).

## How each step is aggregated

- Temperature: the tag records of the step are compared with the model at their depth (the nearest model level), and the differences are combined over the records of the step with `aggregate` (`compute_diff`, `diff_z`): the **median** by default, or the `"mean"` (the results of earlier versions). The choice is recorded in the attribute `aggregate` of the difference.
- Station values (river gauges): the mean of the tag temperature over the records of the step, minus the station value of the step (`station_temperature_diff`); the tag depth is ignored.
- Depth: the **maximum** pressure of the step. `leaf_terms.bathy_term` takes either the maximum per step (a `DataArray` on `time`) or the tag cut into the steps (a `Dataset` with `pressure`, or a `DataArray` on `time` and `obs`, as `reshape_by_steps` returns) and takes the maximum itself, as the uniform path (`bathy.batch_compute_pdf_bathy`) does.
- A step without record is NaN (no information).
- Behaviour segments (`segments.step_intervals`) use the same windows, from the `time_bnds` of the dataset; a segment that starts exactly at the end of a window is not in it.

## The acoustic term on the HMM steps

`acoustic.emission_probability` (and `compute_acoustic_pdf`, which passes the windows recorded on the emission dataset) counts the detections of a receiver in the HMM steps `[start, end)`, from `time_bnds` when the grid has them, else from the label convention (`time_label`, as `hmm_time_steps`; `steps=` and `time_bnds=` can also be given). A detection exactly at the start of a step is in that step; one before the first start or at / after the last end is not counted. A receiver is active in a step when the whole window `[start, end)` lies between its `deploy_time` and `recover_time`. A grid without `time_bnds` and without a recorded `time_label` raises `TimeStepError`, like the other terms.

**Results of earlier runs with acoustic detections change.** Earlier versions counted the detections in bins whose edges were halfway between the time labels, right-closed (`cf_xarray` bounds), whatever the convention of the labels. With daily steps labelled at 00:00 a detection at 20:00 on 1 June went to the step of 2 June, half a day off the temperature, the depth and the tide; with `hmm_time_step="1h"` it was 30 minutes off. A detection moves by up to half a step. Recompute the runs that use acoustic detections.

## The tide term on the HMM steps

The tide likelihoods (`still_tag_tide_likelihood`, `pedersen_tide_likelihood`, `leaf_terms.tide_term`, `tide.compute_tide_likelihoods`) take `steps=` (the HMM steps, `hmm_time_steps` or `steps_from_dataset` of a run). The output `time` is then exactly the labels of the HMM steps (a step without samples gets a uniform pdf; the term is matched to the HMM time by exact label), and the windows `time_bnds` are carried on the result. The window of a step is centred on the **centre** of the step `[start, end)`, `start + (end - start) / 2`.

**By default (without `steps`) the tide term uses the HMM steps too.** From `time_step` it makes the steps as `hmm_time_steps` does for `hmm_time_step=time_step` with `time_label="start"` (the regular steps `[t, t + time_step)` from 00:00): the label is the start of the step, the window of a step is the step itself `[start, end)`, and the window of `window=` is centred on `start + time_step/2`. `time_step=None` (one window for the whole record) is unchanged. So an hourly step `[s, s + 1 h)` is labelled `s` and holds the depth means in `[s, s + 1 h)`, and a day `[D, D + 1 day)` is labelled `D` (midnight), the label of a daily model with `time_label="start"`.

**Results of earlier daily runs shift by half a step.** Earlier versions labelled the centre `T` of the right-closed window `(T - time_step/2, T + time_step/2]` (12 h for a day, 30 min for an hour), which is half a step off the HMM windows of a model labelled by the start of its step: the depth means of `[D + 12 h, D + 24 h)` went to the day `D + 1`. Daily tide terms made before this change (`still` and `pedersen`, also the one-window-per-day Pedersen selection, which now takes the flagged windows whose centre is in `[D, D + 1 day)`) do not reproduce and should be recomputed. The legacy hourly-pdf method (`tide_pdf`, `tide_to_healpix`) keeps its `(T - 12 h, T + 12 h]` day.

`window=` (`"25h"`) separates the window of the tide evidence from the step. An hourly step has one depth mean, below `min_samples` (12), so with `window=None` the tide term has no evidence at any hourly step; with `window="25h"` each step is evaluated on the 25 depth means centred on it. Neighbouring windows overlap, so every depth mean enters about 25 steps and the product over the steps would count the tide 25 times: `overlap="temper"` (default) multiplies each log-likelihood by `step / window` (1/25 here), so a sample counts once in total on average; `overlap="none"` does not. A window not longer than the step is never tempered.

## Use

```python
from pangeo_fish.time_steps import hmm_time_steps, reshape_by_steps

steps = hmm_time_steps(reference_model, time_label="auto")
per_step_tag = reshape_by_steps(tag_log, steps)  # time x obs
deepest = per_step_tag["pressure"].max("obs")
```
