# Behaviour segments

A *segment* is a stretch of time of one tag with one behaviour (`alive`, `seabed`, `surface_drift`, `out_of_water`, ...).
Segments are facts about the tag, like the tagging events: they are written in `segments.csv` in the tag folder, `open_tag` reads them into the group `segments` of the tag, and a run stores a copy of the table it used (`write_segments`), so that the run keeps what it used even if the tag file changes later.
Detectors that suggest segments are separate from this table: it only holds the decision.

## The table

One row per segment.

| column | required | content |
| --- | --- | --- |
| `start`, `end` | yes | UTC timestamps. A segment covers `[start, end)`. Times without a time zone are read as UTC. |
| `kind` | yes | The behaviour, a non-empty string. All the segments of a kind share one `predictor_index` value, hence one sigma. |
| `evidence` | no | The emission terms that carry information in the segment, canonical names joined by `+`: `temperature`, `bathy`, `tide`, `acoustic`, `light`. Empty: every term is used. |
| `sigma_min_km_per_day`, `sigma_max_km_per_day` | no | Bounds of the movement of the behaviour, in km per day. |
| `reason`, `source` | no | Free text: why, and who or which detector (with its parameters) proposed it. |

`read_segments` refuses a table that is not valid: unknown columns, empty kinds, `start >= end`, rows not sorted by `start`, overlapping segments (a segment may start exactly where the previous one ends), unknown evidence names (the error lists the valid ones), negative bounds or a minimum above the maximum.

## What is derived for each time step

* `predictor_index_from_segments(time, segments)`: the index of the kind of the segment that contains the time step, and the list of kinds in index order (order of first appearance among the time steps, or the `kinds` you give). A step at exactly the `end` of one segment and the `start` of the next belongs to the next one. A step outside every segment is an error, unless `outside="<kind>"` assigns a kind.
* `evidence_flags(time, segments, terms)`: the flags `has_<term>` (0/1 on `time`), with the names of `pangeo_fish.pdf` (`has_pdf_temperature`, `has_pdf_acoustic`, `has_pdf_bathy`, `has_pdf_tide`, `has_pdf_light`). Add them as coordinates of the emission terms: `combine_emission_pdf(missing="neutral")` then treats a term as no information where the segment does not use it, for example the tide outside the `seabed` segments. Without an `evidence` column every flag is 1. `neutralize_missing_terms` warns when a term is neutral on some time steps, and refuses a term that is neutral on more than half of them (`max_missing_fraction`).
* `apply_segment_evidence(ds, segments)`: the effective flag of a term at a time step is the AND of (a) the term has evidence there (the producer's own `has_<term>`, or, without one, inferred from the data as `neutralize_missing_terms` does; the acoustic term is never inferred) and (b) the segment of the step lists the term in `evidence`. A step with data outside the segment's evidence is neutral; a step inside the evidence without data is neutral; both: the term is used. The result is an explicit flag for every term, so the inference happens in this function, and only where the segment allows the term. Without an `evidence` column the dataset is returned unchanged.
* `sigma_bounds_from_segments(segments, kinds)`: `{index: (min, max)}` as `optimize_pdf` reads `ds.attrs["sigma_bounds"]`, in `km / day` (`optimize_pdf` converts the maximum speed to km per time step itself). With `time_step=`, the bounds are given in km per time step, the unit of sigma (`km_per_day_to_km_per_step`).
* `stamp_segments(emission, segments)` does the three together: it adds `predictor_index`, the attributes `predictor_kinds` and `sigma_bounds`, and optionally the flags.

## In a run

`write_segments(run, segments)` stores the table as the child group `segments` of the run (a plain table on the dimension `segments_segment`, written with `write_source`) and `open_segments(run)` reads it back as the same table. As with every part of a run, it is never overwritten. The kind of each `predictor_index` value is the attribute `predictor_kinds` of the combined step, next to `sigma_bounds` (which is also keyed by the index): the combined step owns both, so redoing it replaces both. Deleting from the node `segments` also deletes the steps computed from it.
