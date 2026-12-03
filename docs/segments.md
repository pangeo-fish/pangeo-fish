# Behaviour segments

A *segment* is a stretch of time of one tag with one behaviour (`alive`, `seabed`, `surface_drift`, `out_of_water`, ...).
Segments are facts about the tag, like the tagging events: they are written in `segments.csv` in the tag folder, `open_tag` reads them into the group `segments` of the tag, and a run stores a copy of the table it used (`write_segments`), so that the run keeps what it used even if the tag file changes later.
Detectors that suggest segments are separate from this table: it only holds the decision.

## The table

One row per segment.

| column | required | content |
| --- | --- | --- |
| `start`, `end` | yes | UTC timestamps. A segment covers `[start, end)`. Times without a time zone are read as UTC. |
| `kind` | yes | The behaviour, a non-empty string. Kinds are case-sensitive (`Alive` and `alive` are two kinds). All the segments of a kind share one `predictor_index` value, hence one sigma (the index is per kind, as with `single_behav=True` of `optimize_pdf`). |
| `evidence` | no | The emission terms that carry information in the segment, canonical names joined by `+`: `temperature`, `bathy`, `tide`, `acoustic`, `light`. `none`: no term is used. An empty cell: every term is used. `seabed_depth` is reserved for a future term (the tag lies on the seabed, so the depth of the seafloor is the depth of the tag); no term is built for it yet. |
| `max_speed_km_per_day` | no | The upper bound of the movement of the behaviour, a speed in km per day. It is the `maximum_speed` of `optimize_pdf`: the upper bound of sigma of the behaviour is this speed times the time step times `adjustment_factor`. It must be above 0, and the resulting bound must not be below `sigma_min` (the error names the kind). |
| `fixed_sigma_km` | no | Instead of a bound: the sigma of the behaviour, in km per time step, held fixed. `optimize_pdf` does not search it (joint and independent fits) and records it in `params["fixed_sigma"]`. Not together with `max_speed_km_per_day` in the same row. |
| `reason`, `source` | no | Free text: why, and who or which detector (with its parameters) proposed it. |

`read_segments` accepts a path, a file, a `DataFrame`, a `Dataset` or a node of a tag (`read_segments(tag["segments"])`), and refuses a table that is not valid: unknown columns, empty kinds, `start >= end`, rows not sorted by `start`, overlapping segments (a segment may start exactly where the previous one ends), unknown evidence names (the error lists the valid ones), `none` together with other names, a speed or sigma that is not above 0, and different limits for segments of the same kind.
A `segments.csv` with a header only gives no `segments` group.

## Time steps are intervals

A step of the HMM is an interval, not an instant. The steps are the intervals `time_bnds` when the dataset has them; otherwise they are inferred from a regular time axis with `step_label`:

* `"start"` (default): the label is the start of the step, `[t, t + dt)`;
* `"center"`: `[t - dt/2, t + dt/2)`: daily means labelled 12:00 are `"center"`, so that the step labelled 2022-06-02 12:00 is the whole day of the 2nd;
* `"end"`: `[t - dt, t)`.

A step may overlap several segments. Then

* a term is used in the step only if every overlapping segment uses it;
* the `predictor_index` of the step is the kind of the overlapping segment with the largest upper bound of movement (a fixed sigma counts as its value per day, a kind without limit as unbounded); ties go to the first segment of the table;
* a step partly outside every segment is decided by the part that overlaps; a step wholly outside is an error, unless `outside="<kind>"` is given: the evidence and limits of that kind of the table are used if it appears there, otherwise every term and `default_max_speed_km_per_day`.

## The order of the operations

The flags come **before** the terms are multiplied; `predictor_index`, the kinds and the limits come **after**. `predictor_index` is never multiplied in (it is in the default `exclude` of `combine_emission_pdf` and `normalize_pdf`).

```python
from pangeo_fish import segments
from pangeo_fish.helpers import normalize_pdf, optimize_pdf, compute_states, decode_trajectories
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

* `apply_segment_evidence(ds, segments)`: adds one variable `use_<suffix>` on `time` for each term whose producer flag is `has_<suffix>` (`use_pdf_temperature`, `use_pdf_bathy`, `use_pdf_tide`, `use_pdf_acoustic`, ...): 1 where every segment overlapping the step lists the term in `evidence`, 0 where not. The producers' `has_*` flags are not touched: they stay pure data flags (they still show a misaligned time axis, and a stored flag never carries a segment decision). The combination uses a term where `has * use` is 1: a step with data outside the segment's evidence is neutral; a step inside the evidence without data is neutral; both: the term is used. `use_*` variables are never terms, and `max_missing_fraction` counts only the steps where `use` is 1, so a tide used in a short seabed segment is not refused. Without an `evidence` column the dataset is returned unchanged (every term is used). `use_flags` makes the same variables from a time axis alone.
* `stamp_segments(combined, segments)`: adds the variable `predictor_index` and the attributes `predictor_kinds` (the kind of each index value, order of first appearance unless `kinds=` is given) and `sigma_bounds` (`movement_limits_from_segments`).

## In a run

The limits are plain JSON numbers with their units in the names, so the combined step stores them and reads them back:

```python
{"0": {"max_speed_km_per_day": 60.0}, "1": {"fixed_sigma_km": 1.5}}
```

`optimize_pdf` reads this form (keys may be strings after a round trip) as well as the form of `stamp_parameter_indices_from_mask` (`{index: (min speed, max speed)}` with `pint` speeds), and returns the plain form. The kind of each `predictor_index` value is the attribute `predictor_kinds` of the combined step, next to `sigma_bounds` (also keyed by the index): the combined step owns both, so redoing it replaces both.

The `use_*` variables are not stored in the run: they are a function of the table, the time axis and `step_label`, so they are recomputed from the copy of the table (`apply_segment_evidence(terms, open_segments(run), ...)`); storing them next to the terms would leave a stale decision behind when the table or the terms change.

`write_segments(run, table)` stores the table as the child group `segments` of the run (a plain table on the dimension `segments_segment`, written with `write_source`) and `open_segments(run)` reads it back as the same table. As with every part of a run, it is never overwritten. Deleting from the node `segments` also deletes the steps computed from it. Call `write_segments` once per run, next to the write of the combined step.
