# How the likelihoods are built

This page describes what the code does, step by step, for each term that enters the HMM.
It is written from the functions in `pangeo_fish`, not from the papers.
For the tide terms, see {doc}`tide`.
For the movement model, see {doc}`choosing-conv-method`.
For the input files, see {doc}`format`.

All grids are HEALPix grids on the WGS84 ellipsoid (the default `ellipsoid="WGS84"`).
A grid that records no ellipsoid is read as WGS84, with a warning: see {doc}`ellipsoid`.

## 1. Temperature (emission) likelihood

The temperature term is built in three steps: `compute_diff`, then `regrid_dataset_hpresample`, then `compute_emission_pdf`.

### `compute_diff`

1. The tag log is cut into the time steps of the reference model, the windows `[start, end)` of `hmm_time_steps` (see [Time steps](time-steps.md)): the `time_bnds` of the model, else the convention of its time labels (`time_label`).
   Every tag record that falls in a bin belongs to that bin.
2. In each bin and each model cell, levels with a missing temperature or depth are dropped.
3. The depth of a level is `dynamic_depth`, the depth below the instantaneous sea surface.
   A level above the surface (negative `dynamic_depth`, for example at low tide) is moved to depth 0.
4. For each tag record with a valid `pressure`, the model level with the closest depth is chosen (`diff_z`).
   There is no vertical interpolation.
   A record with a missing temperature gives no residual.
5. The residual of a record is `tag temperature - model temperature` at that level.
6. `diff` is the mean of the residuals of the bin.
   It is signed. A bin without any valid record gives `NaN`.
7. Dry cells are masked as described in {doc}`dry-cells` (`min_water_depth`).

The tag `pressure` column is used as a depth in metres, as it is.
There is no dbar to metre conversion.
Convert the column yourself if your sensor does not record metres of water.

`relative_depth_threshold` is no longer used.
`compute_diff` stores it in the attributes and raises a `FutureWarning` if it is not 0.

### Regridding

`regrid_dataset_hpresample` moves the signed mean residual `diff` to the HEALPix cells.
The likelihood is computed afterwards, so what is regridded is the residual, not a probability.
The values are not clipped, so `diff` can stay negative.
Sea cells are chosen with `mask_threshold` (default `0.5`), and land cells get `NaN`.

### `compute_emission_pdf`

- `pdf` is the normal density of `diff` with mean 0 and standard deviation `differences_std` (`scipy.stats.norm.pdf`).
  `differences_std` has the unit of `diff`, the model temperature unit.
- A water cell (`ocean_mask` positive) without model value at a step where other water cells have one is filled, `missing_cells="mean"` (default): it gets the water-area-weighted mean of `pdf` over the valid water cells of that step and is kept.
  The cells of one HEALPix level have the same area (also on WGS84), so the weight is the variable `wet_fraction` of `diff_ds` when it exists, else 1.
  Land stays NaN.
  A dry (cell, time) pair of `compute_diff` ({doc}`dry-cells`) is a water cell without value like the others and is filled too (`dry_cells="fill"`, default; the detection is a model estimate).
  `dry_cells="exclude"` keeps the dry pairs NaN and out of the gaps; it needs `H0` and `XE` in `diff_ds` (it raises without them); without the attribute `min_water_depth` (set by `compute_diff` when it masked dry cells) there are no dry pairs and nothing is excluded.
  The attribute `dry_cells` records the choice and `n_dry_pairs_filled` counts the dry pairs filled (they are in `filled_cells`).
  A step with no valid water cell is left as it is: `has_pdf_temperature` is 0 and `combine_emission_pdf(missing="neutral")` gives it the neutral factor.
  It is the rule of the mixed-level leaves (`temperature_term(missing_leaves=)`, same option values).
  `missing_cells="nan"` keeps the cell NaN, which removes it from the product at that step (the behaviour before the fill, bit for bit); `"drop_step"` sets `has_pdf_temperature` to 0 as soon as one water cell is missing (with coastal NaN cells most steps can lose their evidence, and the 50 % check of the run then raises).
  The policy is stored in the attribute `missing_cells`; with `"mean"` the coordinate `filled_cells` (on `time`) counts the filled cells.
  A water cell without value at every step is a gap of the model coverage that the fill hides: the attribute `n_water_cells_never_valid` counts them and a warning is given.
- `initial` is a Gaussian around the `release` position.
  Its width is `initial_std`, in km (a number, or a `pint` length; a bare number below 0.1 km is refused, as for `sigma`).
  It is a function of the geodesic distance, on the ellipsoid of the grid and in metres (`healpix_geo.nested.geodesic_distances`), between each cell centre and the centre of the cell that holds the position; no Earth radius is involved.
  The emission step stores `initial_std` and `initial_std_units: "km"` (and the same for `recapture_std`).
  A run or file written by an earlier version has these attributes in radians and no `*_units` attribute; they are not converted when read.
  To reuse such a value, convert it with `pangeo_fish.hmm.legacy_radians.legacy_radians_to_km(value, ellipsoid)` (1e-4 rad is about 0.64 km).
  Studies that keep `initial_std` / `recapture_std` in radians in their own settings files must convert them when they move to this version.
- `final` is the same for the end position, with width `recapture_std`.
  The end position is the `fish_death` row of the tagging events, or the `recapture` row when there is no `fish_death` row (`fish_death` wins when both are present).
  It is left out when the latitude and longitude of that row are both `NA`.
- `mask` is the ocean mask.
- With `check_positions=True`, a warning is raised when `initial` or `final` has almost no mass on ocean cells.

`pdf` itself is not normalised.
`initial` is the starting distribution of the HMM.
`final` is multiplied into the last time step when the terms are combined (see section 4).

## 2. Acoustic likelihood

`compute_acoustic_pdf` calls `emission_probability` with `nondetections="mask"`.
If the tag has no `acoustic` or no `stations`, `emission_probability` returns an empty dataset.

1. Detections are counted per receiver (`deployment_id`) in each time step of the emission grid (`count_detections`), with the windows `[start, end)` of the HMM steps that every other term uses (`time_bnds` of the grid, else its `time_label`; see {doc}`time-steps`).
   A detection at the start of a step is in that step; one before the first start or at / after the last end is not counted.
   A `deployment_id` that is missing from `stations` raises a `ValueError`.
   The detection times and the bins are first converted to `datetime64[ns]` (pandas 3 reads the CSV times as `datetime64[us]`).
2. The centre of a receiver is `deploy_longitude`, `deploy_latitude`.
   The recover position is not used.
3. The buffer of a receiver is the set of cells covered by a disc of radius `receiver_buffer` around that centre.
   It is a 0/1 mask per receiver.
   The radius in metres is turned into an angle with the radius of the grid ellipsoid (`buffer_points_cells`): the sphere radius, or the semi-major axis for an ellipsoid such as WGS84.
4. In a time bin with detections, the weight of a cell is the sum over receivers of `mask * number of detections`.
   Cells in the buffer of several detecting receivers add up.
   The buffers are not intersected.
5. The result is normalised over the cells of each time step, and land cells are set to `NaN`.

In a time bin without any detection, `nondetections` decides:

| Value      | Weight in a time bin without detection                                                                                                                                                                                     |
| ---------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `"mask"`   | Cells inside the buffer of a receiver that was active during the whole bin get `NaN`, so they are removed when the terms are combined (section 4). Other cells share the weight equally. `compute_acoustic_pdf` uses this. |
| `"ignore"` | All cells have the same weight.                                                                                                                                                                                            |

A receiver is active in a bin when the whole step window lies between its `deploy_time` and `recover_time`.
A bin where the receiver was deployed or recovered only part of the time does not count, so its buffer is not removed there.
A receiver that never covers a whole bin is left out of the mask (`create_masked_fill_map`), so its buffer is never removed.
This includes a receiver whose `recover_time` is missing (`NaT`), for example one still in the water at the end of the study.

## 3. Bathymetry likelihood

The term has two parts.
The first, `compute_healpix_histogram_region_bin_size`, runs once per grid.
The second, `batch_compute_pdf_bathy`, runs per tag.

### Per cell: exceedance probability

For each HEALPix cell, the function collects the GEBCO points with `elevation < 0`.
Land points and `NaN` are left out.
Each point gives a depth `-elevation - depth_offset`, spread as a normal distribution with its `stdev`.
The depths are added into bins.
The result `bathy_pixel_hist` is the probability that the seabed is at least `d` metres deep, for every bin edge `d`.
It is 1 at the shallowest edge and decreases with depth.
The edges start 10 bins above the surface.
With `max_depth_m`, the last edge is `max_depth_m` and holds the share of all deeper seabed.

| Parameter         | Default   | Meaning                                                                                |
| ----------------- | --------- | -------------------------------------------------------------------------------------- |
| `depth_bin_size`  | `1` m     | Bin width. The likelihood is linear inside a bin.                                      |
| `max_depth_m`     | `None`    | Depth of the last edge. Give this or `nb_depth_bins`.                                  |
| `depth_offset`    | `0` m     | Clearance of the fish above the seabed. A negative value lets the fish go below GEBCO. |
| `default_stdev_m` | `1` m     | Uncertainty used where `stdev` is missing or not finite. The minimum used is 0.001 m.  |
| `ellipsoid`       | `"WGS84"` | Ellipsoid of the HEALPix grid. It must match the one of `diff-regridded.zarr`.         |

### Per time step

`batch_compute_pdf_bathy` reads `XE` from `diff-regridded.zarr`.
For each time bin and each cell:

1. The deepest `pressure` of the bin is taken, as dbar read as metres.
2. The depth below mean sea level is `deepest - XE`.
3. The likelihood is `bathy_pixel_hist` at that depth, with linear interpolation between edges.
   A depth above the first edge gives the first value.
   A depth below the last edge gives the last value.
4. The value is never lower than `1e-14`.

Fallbacks and guards:

- A bin without any valid pressure gives 1 in every sea cell.
- Land cells (`XE` is `NaN`) give `NaN`.
- A sea cell without a GEBCO water point uses the histogram of the nearest histogram cell, and a `UserWarning` reports how many cells and how far.
- A pressure above 12000 raises a `ValueError` (likely Pa instead of dbar).
- A histogram from another grid, or from an older version, raises a `ValueError`.
- Every tag time step must exist in `diff-regridded.zarr`.

## 4. Combining the terms

`normalize_pdf` calls `combine_emission_pdf`.
The demos use it.

1. Every data variable except `initial`, `final` and `mask` (and except those in `excluded_pdf`) is a term.
   Typical terms are `pdf`, `acoustic`, `pdf_bathy` and `pdf_tide`.
   A data variable whose name starts with `has_` (for example `has_pdf_tide`) is a flag, not a term: it is never multiplied in.
   A tide method stored next to the one the HMM uses (`pdf_tide_pedersen`: a variable with the attribute `stored_only`; a term the study names `pdf_tide_gauge` is a normal term) is never a term either.
2. Time steps without evidence for a term are made neutral first (see below; the default).
   Then the terms are multiplied with `skipna=False`: a `NaN` that is left in one term (for example on land) makes the product `NaN` in that cell and time step.
3. `final` is multiplied into the last time step.
4. The product is divided by its sum over the cells, for each time step.
   `NaN` cells are skipped in that sum.
5. The result is stored as `pdf`.

`normalize_pdf` warns when the input `pdf` (the temperature term) has no value at some time steps.
This check runs before the product, so an empty product caused by another term is not reported there.
It does not stop there.
`optimize_pdf` calls an emission check first.
That check raises a `ValueError` when a time step has no positive mass (`NaN`, 0 or negative everywhere), inside `mask` if the dataset has one.

### Time steps without evidence: `missing="neutral"`

The default is `missing="neutral"`, for `combine_emission_pdf`, `normalize_pdf` and `combine_pdfs` (it was `"keep"` before).
A time step _without evidence_ for a term is "no information": the term gets the constant 1.0 on the ocean cells before the product.
After the normalisation that term then neither favours nor penalises any cell, and the other terms decide.
Land (outside `mask`) is not touched.
All terms use this one routine, the tide term too: `merge_tide_with_total` no longer fills the days without tide evidence with `1 / n_cells`, it leaves them `NaN` and writes `has_pdf_tide`.
A tag with no gaps gives the same result as before up to rounding (the evidence-free steps of the acoustic and tide terms carry a finite constant that becomes 1.0, which the normalisation removes; values differ at the 1e-16 level); a tag with gaps no longer gives a `NaN` product on them, and it is the same as filling those steps with a constant by hand.
`missing="keep"` (a term that is `NaN` on a time step makes the whole product `NaN` there) is still available for the old behaviour of every term except the tide: the tide merge no longer fills its days without evidence with `1 / n_cells`, so with `"keep"` they are `NaN`.
On such a day the land cells stay `NaN` too (the old merge put `1 / n_cells` there); `"neutral"` fills only the cells of `mask`, and the standard pipeline sets land to `NaN` when regridding, so it is unaffected.
`normalize_pdf` takes `missing` and `on_contradiction` and passes them on.

- **What counts as evidence.**
  A term can come with a time coordinate `has_<term>` written by its producer (1 = evidence, 0 = none): `compute_emission_pdf` writes `has_pdf_temperature` for the temperature term `pdf` (the difference is defined on at least one ocean cell), and `acoustic.emission_probability` writes `has_pdf_acoustic` for the acoustic term (with `nondetections="mask"` every time step is evidence, with `"ignore"` only a time step with a detection is).
  The tide term writes `has_pdf_tide` (1 = the day carries tide evidence: a tidal window, or the bathymetry-only likelihood), stored in the run as a time coordinate.
  Runs written before store the flag as `tide_has_likelihood`; `runstore` reads it as `has_pdf_tide`.
  The other terms use `has_<term>`, for example `has_pdf_bathy` (nothing writes it yet: the bathymetry term is inferred from `NaN`; there is no light term in this version).
  Without a flag, a term has no evidence where it is `NaN` on every ocean cell.
  Flags inferred from `NaN` are not stored in the result, because saved next to the terms they would be read later as if the producer had written them.
- **Sparse terms.**
  The acoustic and tide terms are expected to have evidence on a few time steps only.
  Its flag is trusted: no warning, and no limit on the missing fraction.
  Its evidence is never inferred from `NaN` either, since an all-`NaN` acoustic step with a detection is a contradiction (a receiver without a grid cell in range), not a missing day.
- **Checks.**
  `neutralize_missing_terms` raises a `ValueError` when a term that is not sparse has no evidence (flag 0, or NaN on every ocean cell when there is no flag) at more than `max_missing_fraction` (0.5) of the time steps, which looks like a time axis that does not match (a shift, another year), not like missing days.
  This matters for the temperature term, whose flag is derived from the NaN pattern of the difference: a tag that covers 10 to 40 % of the time axis raises.
  The acoustic and tide terms are sparse (`sparse_terms`, which you can change or empty): they are exempt, and their flag is trusted.
  A flag that is undefined (`NaN`, after a join with another time axis) of a sparse term at more than that fraction raises the `ValueError` too, and fewer undefined steps warn and count as without evidence.
  A sparse term without evidence anywhere warns (for the tide: no tidal day at all).
  When the terms never have evidence at the same time step (their time axes do not overlap) it warns.
- **Segments that do not use a term: `use_<X>`.**
  "The segment does not use this term" is not "no data".
  For a term whose flag is `has_X`, an optional time coordinate `use_X` (`use_pdf_temperature`, `use_pdf_tide`, `use_pdf_acoustic`, ...; 0 = not used, missing = 1) switches the term off: the effective evidence is `has * use`, so the term is neutral there, and the steps with `use` 0 are never counted by `max_missing_fraction`.
  Like `has_*`, variables starting with `use_` are never terms.
  Each neutralised term that is not sparse gets a `UserWarning` with the number of time steps (also with an explicit flag; sparse terms, and so the tide term, are silent).
  With `missing="neutral"`, `combine_emission_pdf` also reports the time steps whose product has no mass although every term had evidence (the terms contradict each other); `on_contradiction="error"` makes that an error.
- **The product carries no flags.**
  `pdf_normalized` (stored as `pdf` by `normalize_pdf`) has no `has_*` coordinate: the flags describe single terms, not their product.
  Combining the product again with another term (for example the tide) infers the evidence of the product itself.

`combine_pdfs` is an older helper.
It combines the terms with `combine_emission_pdf`.
When, in every cell of a time step, the acoustic value is 0 or the temperature `pdf` is `NaN`, it replaces `pdf` by the acoustic values and warns.

### How the terms are aligned

- The acoustic term is built on the cells of the temperature dataset.
  The demo notebooks drop the `cell_ids` index and merge, so cells are matched by position, and time by label.
  Build all terms on the same grid.
- The bathymetry term is selected with `sel(cell_ids=..., time=...)` before the merge, so it is matched by `cell_ids` and by time.
- The tide term is matched by `cell_ids` and by the day label in `merge_tide_with_total`.
  The grid attributes (`grid_name`, `level`, `indexing_scheme`, `ellipsoid`) must agree, or a `ValueError` is raised.
  A store that records no ellipsoid does not match one that records it (see {doc}`ellipsoid`).
  Days that the tide store does not cover, or without tide evidence, stay `NaN` (`has_pdf_tide` is 0) and are made neutral when the terms are combined.
  Cells that a day with evidence does not cover get a constant factor (the mean of that day) and a `UserWarning`.
  In that case the tide term has no effect there.
  The complete demo then clips `pdf_tide` at 0 (`clip(min=0)`) before combining.
  Interpolation can give small negative values, and a time step where every value is 0 or negative counts as having no mass.

## 5. Options and defaults

### `optimize_pdf`

| Option         | Default         | Effect                                                                                                                                                                                                 |
| -------------- | --------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `single_behav` | `None` (`True`) | Used by the independent fit only. `True`: one sigma per predictor value. `False`: one sigma per segment (see below). Passing it without `multivariate` asks for the independent fit.                   |
| `multivariate` | `None`          | `None`: the joint search when several sigmas are fitted, unless `single_behav` is given (then the independent fit). `True`: the joint search; `single_behav` is ignored. `False`: the independent fit. |
| `final`        | `False`         | `True`: sigma is fitted on the final position instead of the forward likelihood. The upper bound is then 63.71 km. Not allowed with multi-sigma (`NotImplementedError`).                               |
| `conv_method`  | `"FFTConv"`     | See {doc}`choosing-conv-method`.                                                                                                                                                                       |

When several sigmas are fitted, the default is the joint search (`multivariate=None` and `single_behav=None`, or `multivariate=True`).
It maximises the likelihood of the whole sequence.
It is never worse than one sigma when the single-sigma optimum lies inside the bounds of every behaviour (`sigma_bounds`), because it starts from that optimum.
`optimize_pdf` logs at info level which method it uses.
The joint search needs more evaluations: about 130 for two sigmas and 300 or more for three to five.
The independent fit (`multivariate=False`, or `single_behav` given alone) fits one sigma per behaviour on the sum of the scores of that behaviour's segments (`single_behav=True`), or one sigma per segment (`single_behav=False`).
Each segment starts from the observed `pdf` at its first step, and is scored up to the first step of the next segment.
The independent fit is exact when the `pdf` of the first step of each later segment is non-zero on one cell only (inside the mask) and that cell can be reached, for example a GPS fix on one cell.
The likelihood then factorises over the segments, the independent optimum equals the joint optimum, and it needs fewer evaluations.
It is a good approximation when the known position is much narrower than the movement sigma of the neighbouring segments.
An acoustic detection is a disc of `buffer_size` that usually covers several cells, so it is not an exact case.
Otherwise it is an approximation, because each segment forgets the track before it, and it can be worse than one sigma.
In the joint search every sigma starts from the optimum of one sigma fitted on the whole sequence (one extra bounded search).
The search is controlled by three arguments of `optimize_pdf`:
`multivariate_maxfev` (default: 200 evaluations per sigma; two sigmas needed about 130 and three to five needed 300 or more on a 36-step track),
`multivariate_ftol` (default `1e-4`, the relative change of the objective between two iterations: this is what decides convergence),
and `multivariate_xtol` (default `tolerance`, the tolerance of the line searches on the sigmas, which does not decide when the search stops).
`params["optimizer"]` holds `success`, `nfev` and `message`, and an `OptimizationNotConvergedWarning` is emitted when the optimiser stops without reaching its tolerance.
Each evaluation of the joint search runs the filter over the whole sequence: with two sigmas on a 36-step track at HEALPix level 11 it took about 130 evaluations (40 s with `LargeHealpixConv`), against about 45 short evaluations (5 s) for the independent fit.
A fitted sigma at or near the lower bound (`sigma_min`, 0.6371 km) means that no movement could be resolved at this grid level; it must not be reported as a fitted speed.
Measured on shad A19845 at HEALPix level 11 with `LargeHealpixConv`: the kernel is the identity for sigma up to 0.64 km, and it delivers only 0.32 and 0.77 of the requested width at 0.96 km and 1.27 km.
Below about one cell the value of sigma therefore follows the lower bound, not the data.
FFTConv: the demos pass half a cell as `sigma_min`, lowered when the hourly step's upper bound is smaller.

Multi-sigma mode starts when the dataset has a `predictor_index` variable, one integer per time step.
The values must be exactly `0, 1, ..., K-1`, because the filter, `compute_states` and the Viterbi decoder pick the sigma by the value: any other numbering raises a `ValueError`.
With `single_behav=False` the sigmas are fitted per continuous segment, so the segments themselves must carry the values `0, 1, ..., K-1` in time order (one value per segment, for example `[0, 0, 1, 1, 2, 2]`); a sequence that revisits a behaviour (`[0, 1, 0, 1]`) needs `single_behav=True` (with `multivariate=False`) or the joint search.
`stamp_parameter_indices` builds it from a list of times (nearest time step).
`stamp_parameter_indices_from_mask` builds it from a 0/1 mask, matched by position.
A `predictor_index` with a single value, whatever it is, is one sigma.
In multi-sigma mode, `ds.attrs["sigma_bounds"]` can give one speed range per behaviour, as a dictionary `{predictor value: (minimum speed, maximum speed)}`.
`stamp_parameter_indices_from_mask(..., sigma_bounds_dict=...)` sets it.
Every predictor value present in the data needs an entry, or `optimize_pdf` raises a `ValueError`; entries for values absent from the data are ignored.
Only the maximum speed is used.
Without `sigma_bounds`, every behaviour uses the upper bound derived from `maximum_speed`.
Sigma is searched in km per time step, from `sigma_min` (default 0.6371 km) to `maximum_speed * time step * adjustment_factor`.
No Earth radius is involved: the upper bound is the distance covered in one time step, exactly speed times time step.
Earlier versions divided it by the semi-major axis of the ellipsoid and converted the result with the authalic radius, so on WGS84 the upper bound is now 0.11 % larger.
`sigma_min` and `tolerance` are lengths in km, as numbers or as `pint` lengths.
If `sigma_min` is above the upper bound (single sigma, or several sigmas without `sigma_bounds`), `optimize_pdf` raises a `ValueError` that names `sigma_min`, `maximum_speed` and the time step; with `sigma_bounds`, the same holds for each behaviour.
The default `sigma_min` is the `1e-4` rad lower bound of the versions that searched sigma in radians (1e-4 x 6371 km), so that the lower bound, and the fits that end on it, do not change; the former `tolerance` of `1e-6` rad is about 0.006371 km.
The `earth_radius` argument is ignored (a `FutureWarning` says so).
In multi-sigma mode with `sigma_bounds`, each behaviour has its own upper bound, and the lower bound stays `sigma_min`.
On a mixed-level grid the search range is the same.
A sigma that is small compared to the coarse water leaves leaves those leaves stuck (the fish cannot leave them in one step); `optimize_pdf` reports the stuck leaves of every sigma, fitted or fixed, per behaviour (`params["stuck_leaves"]` and a warning): see "Outputs on a mixed grid" in `choosing-conv-method.md`.

### Sigma is a length in km

`sigma` is the distance in km that the fish moves in one time step (the standard deviation of the Gaussian step along one axis).
It is the same number in `create_parameters(sigma=[...])`, `hand_test_parameter(sigma_tested=[...])`, the result of `optimize_pdf`, the parameters of a run and the `sigma` variable of the states.
A `pint` length (`ureg.Quantity(5, "km")`, `"m"`, ...) is accepted wherever a number is; a `pint` angle (radians, degrees) is refused with the way to convert it.
A bare number below 0.1 km (100 m per time step) raises a `ValueError`: earlier versions took radians (0.004 rad is about 25 km), and this is the usual mistake.
The check is made wherever sigma enters: the helpers, `EagerEstimator`, every predictor and the Viterbi decoder.
A `pint` length passes whatever its size (`ureg.Quantity(50, "m")`), and so do values stored in parameters with `sigma_units: "km"`.
Negative values, zero and NaN are refused.
To reproduce a radians value of an earlier version, use `pangeo_fish.hmm.legacy_radians.legacy_radians_to_km(sigma_rad, ellipsoid)` (exact for a sphere, an approximation on an ellipsoid).

The parameters carry their unit and the time step:

| Key                 | Content                                                                                                 |
| ------------------- | ------------------------------------------------------------------------------------------------------- |
| `sigma`             | List of distances in km per time step                                                                   |
| `sigma_units`       | `"km"`                                                                                                  |
| `time_step_seconds` | Length of the time step (the interval of the `time` coordinate, or `time_step=` of `create_parameters`) |
| `sigma_km_per_day`  | Derived: `sigma * sqrt(1 day / time step)`, a diffusion scale for reading (not a speed)                 |

`sigma_km_per_day` is derived: it is ignored on input and recomputed from `sigma` and `time_step_seconds` when parameters are read (a stored value that disagrees warns).
It scales with the square root of time, as the displacement of a random walk does, so it is a diffusion scale: it is not a speed and cannot be compared with `maximum_speed`.
When the time step of the emission differs from the stored one, the emission's wins and a warning says so, since sigma is a distance per time step.

Which library receives the width, by `conv_method`:

| `conv_method`               | Predictor                     | Width of sigma                                                        |
| --------------------------- | ----------------------------- | --------------------------------------------------------------------- |
| `HealpixAnalyseConv`        | `GaussianHealpixAnalyse`      | metres: `gaussian_filter_operator(sigma_m=...)`                       |
| `HealpixAnalyseLargeConv`   | `LargeGaussianHealpixAnalyse` | metres: `LargeConv.from_gaussian(sigma_m=...)`                        |
| `FFTConv` (default)         | `FFTGaussian1DHealpix`        | legacy conversion to radians, then pixels                             |
| `LargeHealpixConv`          | `UpDownGaussian1DHealpix`     | legacy conversion to radians                                          |
| Viterbi (`viterbi_healpix`) | `build_transitions_csr`       | metres: `healpix_geo.nested.geodesic_distances` on the grid ellipsoid |

The legacy conversion (`pangeo_fish.hmm.legacy_radians`) divides by the radius of the sphere that has the area of the grid ellipsoid (6371.007 km for WGS84): exact on a sphere, an approximation on WGS84.
Those three predictors are to be replaced by `healpix-analyse` (issues #258, #259 and #270).
Inside `healpix-analyse`, `LargeConv.from_gaussian(sigma_m=...)` converts metres with the library's own cell size.

Viterbi transition tables: the candidate cells of each source are the disk of a number of rings chosen from the smallest spacing between neighbouring centres.
The disk is not guaranteed to hold every cell within 4 sigma, near base-face boundaries in particular.
Measured on the shad A19845 grid (level 11, 6467 cells) against brute-force geodesic distances, at sigma = 5 cells it misses 3.5 % of the entries of the 4 sigma ball (12.6 % with the nominal cell size of earlier versions).
A table built from the rows of `healpix_analyse.gaussian_filter_operator` is planned (issue #342).

Parameters written by earlier versions have no `sigma_units` and hold radians.
They are still read, not refused: `sigma` (and the `max_sigma` of the predictor) are converted with the legacy conversion, a `SigmaUnitsWarning` says so, and the files are not changed.
This covers `parameters.json` files and the runs of the run store.
Runs written after this change must not be opened with earlier versions: they would read km as radians.
The `sigma` variable that earlier versions wrote with the states has no `units` attribute: `decode_trajectories` and `open_distributions` read it as radians (`pangeo_fish.sigma.sigma_variable_in_km`) and convert it, with a warning.
New states have `units: "km"` on `sigma` and `sigma_units` in their attributes.

### Tide likelihood

`still_tag_tide_likelihood` and `pedersen_tide_likelihood` take `missing_cells="mean"` (default) and `wet_fraction=`.
With `ocean_mask`, a water cell without tide constants, without depth (`water_column`), or without a finite likelihood, at a step that carries evidence, gets the water-area-weighted mean `pdf` of the evaluated cells (weight: `wet_fraction`, else the variable `wet_fraction` of `constants`, else 1), and the `pdf` is normalised again; the cell is kept.
`"nan"` gives such a cell 0, as before.
Without `ocean_mask` the water is not known and nothing is filled.
Steps without evidence stay as they were.
The result has the attribute `missing_cells`, and `n_filled_cells` (per step) with `"mean"`.

The demo calls these functions without `ocean_mask`, so the water is not known there and nothing is filled by them.
In the run pipeline, `merge_tide_with_total` already filled the cells of the daily tide store that are not covered (`ocean_mask` below 0.5) with the unweighted mean of the day's available cells.
With `ocean_mask` given, the stored `ocean_mask` now marks the filled water cells as covered, so they keep the weighted fill of the likelihood function; cells outside `ocean_mask` still go through the unweighted mean of `merge_tide_with_total`.

| Name               | Default                                   | Where                                                                    |
| ------------------ | ----------------------------------------- | ------------------------------------------------------------------------ |
| `tide_sigma_m`     | `2.0` (demo)                              | Model error of `still_tag_tide_likelihood` (no default in the function). |
| `tide_min_samples` | `6` (demo), `12` (function `min_samples`) | Minimum number of valid hourly means for a day to count.                 |
| `tideFL`           | `25` h                                    | `detect_tide`: window of the tide detection (at least 12.42 h).          |
| `tideLV`           | `[0.42, 0.85, 0.6]`                       | `detect_tide`: maximum RMSE (m), minimum R², minimum amplitude (m).      |
| `behavFL`          | `25` h                                    | `detect_tide`: window of the relaxed fit behind `behav_found`.           |
| `behavLV`          | `[0.42, 0.70, 0.2]`                       | `detect_tide`: thresholds of the relaxed fit.                            |

`detect_tide` resamples the pressure to 10 minutes; a coarser time step raises a `NotImplementedError`.
`tide_sigma_m` is read only by `tide_method = "healpix"`.
See {doc}`tide` for what the two tide methods assume.
