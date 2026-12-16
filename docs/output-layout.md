# Outputs of a run

All the results of a geolocation run (the intermediate fields, every emission term,
the combined emission, the fitted parameters, the state probabilities and the
tracks) are written to **one group of a Zarr store**. The runs of one project are
groups of the same store, which opens as one {py:class}`xarray.DataTree`.

## Layout

```
<project>.zarr/                       one store = one project = one sharing rule
├── grids/<grid>/                     shared by all tags (optional)
└── <tag>/
    └── <experiment>/                 one run (target_root)
        ├── diff, XE, H0, ocean_mask            regridded difference (time, cells)
        ├── pdf_temperature                     temperature term
        ├── pdf_bathy                           bathymetry term
        ├── pdf_acoustic                        acoustic term
        ├── pdf_light                           light term
        ├── pdf_tide, has_pdf_tide, tide_found, tide_behav_found   the tide term the HMM uses
        ├── pdf_tide_<method>, has_pdf_tide_<method>   other tide methods, stored only (never combined)
        ├── pdf_combined                        normalised product of the terms used
        ├── initial, final, mask                release, end event, ocean mask (cells)
        ├── states, states_density              state probabilities (time, cells); the density in km-2 (mixed grids)
        ├── tracks/<track mode>/                longitude, latitude (time)
        ├── tag_time, tag_temperature, tag_depth   the tag's own record, on its own dimension (tag_time)
        ├── segments/                           behaviour segments on the dimension `segment`: start, end, kind,
        │                                       evidence, max_speed_km_per_day, fixed_sigma_km_per_day, reason, source
        ├── model_grid/                         diff, XE, H0, ocean_mask on the model grid
        └── sources/tide/                       daily tide store on its own cells and days
<project>-files/<tag>/<experiment>/   tags.html, trajectories.html, videos
```

- **Tag record** (`tag_time`, `tag_temperature` in degC, `tag_depth` in m positive down):
  {py:func}`~pangeo_fish.runstore.write_tag_record` writes the log of the tag as
  it was recorded (`open_tag(...)["dst"]`, not resampled, not cut to the run), step
  `tag_record` (no grid; `delete_from_step(run, "tag_record")` removes it). With
  `segments=open_tag(...)["segments"]` the same call also writes the child group
  `segments` ({py:func}`pangeo_fish.segments.write_segments`), so that a viewer can
  draw the segment periods over the tag series: `start`/`end` are UTC times without
  time zone, like `tag_time` (`kind`, `evidence`, `reason`, `source` and the sigma
  limits are the other columns). **Publication:** the project decides where a run
  goes. A project that may not publish the tag record writes it only to the run of
  its private tree (a store with the same paths), never to the public one;
  pangeo-fish has no public/private switch.
- **Tide methods.** `pdf_tide` is the term the HMM uses; its method is in the
  attributes `tide_method` and `tide_methods_stored` (of the run and of the
  variable). Other methods are stored as `pdf_tide_<method>` (with
  `has_pdf_tide_<method>`, attribute `stored_only`) by
  {py:func}`pangeo_fish.tide.write_tide_terms` (`tide_methods` = the methods
  stored, `tide_method` = the one used, which must be among them). They are never
  multiplied by `combine_emission_pdf` or listed by `open_terms` / under
  `sources`; step `tide_variants` (after `tide`).
- `final` is written only when the end event of the tag (`fish_death` or
  `recapture`) has a position.
- `tracks/` has one group per decoded track, named by its mode
  (`mean`, `mode`, `viterbi_healpix`, ...). A track whose times are all times of
  the run is on the run's `time` (NaN where it has no position); otherwise it is
  on its own dimension `track_time`, so the project still opens as a DataTree.
- The run's attributes hold `parameters` (the fitted parameters, formerly
  `parameters.json`), `resampling_info`, `sources` (the terms in
  `pdf_combined`, by their names in the store, e.g.
  `["pdf_temperature", "pdf_bathy"]`) and, if the study sets it, `experiment`
  (the settings of the run).
- Every group with HEALPix variables carries the CF attributes and the
  [Zarr DGGS convention](https://github.com/zarr-conventions/dggs/blob/v1/README.md)
  (`dggs` and `zarr_conventions` attributes), for fixed-level (`cell_ids`) and
  mixed-level (`zuniq`) grids. The stores are **Zarr format 3**.
- Each run group has its own coordinates and its own consolidated metadata, so a
  viewer such as GridLook can open it alone, e.g.
  `https://grid4earth.eu/gridlook-preview/#https://<endpoint>/<bucket>/shad.zarr/A19845/o15_hyb__temp`.
- Child groups other than `tracks/` have their own dimension names
  (`model_grid_time`, `tide_cells`, ...): a DataTree requires a dimension name to
  have one size in a group and its children.
- The storage chunks hold **one time step** by default, so a viewer reads one map
  per request. Set `pangeo_fish.storage.DEFAULT_TIME_CHUNK` (e.g. in the parameter
  cell of a notebook) to group more time steps.
- Along the cells, a fixed-level **nested** grid follows the Grid4Earth standard:
  one storage chunk is one nested parent cell at `chunk_level`, with all its
  `4**(level - chunk_level)` children (the `healpix_cell_dense` layout of
  GRID4EARTH healpix-convert).
  - Default: `chunk_level = level - 9`, at least level 0
    (`pangeo_fish.storage.DEFAULT_CHUNK_DEPTH`). One chunk then holds
    `4**9 = 262144` cells: 1 MiB in float32, 2 MiB in float64, with one time step
    per chunk for the maps.
  - A grid of at most `4**9` cells (counting only its own cells) is written as
    one chunk along the cells, with no parent cells and no added cells.
  - A very sparse grid is not expanded without `chunk_level=`: if its parent cells
    would hold more than `pangeo_fish.storage.MAX_PADDING_RATIO` (8) stored cells per
    cell of the grid, it keeps size-based chunks. The same holds for a dataset that
    has a variable named `padding` of its own, which is kept as data.
  - Pass `chunk_level=` to {py:func}`pangeo_fish.storage.write_healpix_zarr` (or
    {py:func}`~pangeo_fish.storage.prepare_dggs_zarr`) to use parent cells at
    that level whatever the size of the grid. Or set `DEFAULT_CHUNK_DEPTH` for a
    session.
  - A run keeps the chunk layout of its first step. Runs written before keep
    their size-based chunks.
  - To see the layout when the zone is made (before any computation), call
    {py:func}`pangeo_fish.storage.chunk_summary` on the zone (anything with its
    `cell_ids` or `zuniq`). It gives the chunk level, the cells per chunk, the
    chunks per map, the added cells (`padding_fraction`) and the bytes of one
    chunk, exactly as the writer will do it.
  - A regional grid does not fill its parents. The missing children of the
    parents it touches are added (NaN for floats, 0 for integers, `False` for
    booleans), and the boolean coordinate `padding` marks them (`True`; its
    `chunk_level` attribute, written only by pangeo-fish, records the chunk level). Parents with no cell of the
    grid are not written.
  - {py:func}`~pangeo_fish.storage.open_healpix_zarr` and the readers of
    {py:mod}`pangeo_fish.runstore` leave the added cells out, so they return the
    cells that were written. A plain `xarray.open_zarr` or a viewer sees them as
    missing values ({py:func}`~pangeo_fish.storage.drop_padding` removes them).
  - Ring grids, unsorted `cell_ids` and mixed-level (`zuniq`) grids keep all the
    cells of a map in one chunk, or nearly equal chunks of at most 64 MiB. For
    `zuniq` this is provisional until Grid4Earth decides how to chunk zuniq data.

Inside the workflow the variables keep their working names (`pdf`, `acoustic`,
`states`, ...): {py:mod}`pangeo_fish.runstore` renames them when a step is written
and back when it is read.

## The run as `target_root`

The workflow functions take the run as `target_root`:

```python
from pangeo_fish import runstore

experiment = runstore.experiment_id(
    "level12", "temp_acoustic"
)  # "level12__temp_acoustic"
target_root = runstore.run_path("s3://bucket/project.zarr", "A19124", experiment)
```

`target_root` may also be a plain folder (e.g. `results/A19124`): that folder is
then the run's own store, and the HTML files are written next to it. The folder
becomes a Zarr group in place: the files already in it (e.g. the stores and JSON
files of an earlier version) are not deleted, and the stores of an earlier
version are still read.

The id of an experiment is `<grid>__<evidence>[__<variant>]`. The settings of the
run go to its attributes, not to the id.

A run is **only added to**: a step, child group, track or attribute the run
already has is refused with {py:class}`~pangeo_fish.runstore.RunExistsError`
(nothing is written then), so stored results are never replaced in place.

**The same content is not a conflict.** Running a notebook again from the top
(Run All) with unchanged settings reuses the stored results: a step
({py:func}`~pangeo_fish.runstore.write_step`), a source
({py:func}`~pangeo_fish.runstore.write_source`) or the resampling info that comes
again with the same values and attributes (also the attributes of the run the
step owns, the dtype, and for a source the attributes of the group) is accepted,
nothing is written or recorded, and the stored data are returned. The earlier
cells still compute the values that are compared with the stored ones, and the
decode cells still refuse tracks that are already stored (reuse of the tracks is
not part of this). `optimize_pdf` records the settings of the fit and a hash of
its input data in `params["settings"]` and, with `save_parameters=True`, returns
the stored parameters without fitting when settings and data are the same (other
data are refused before the fit). `compute_states` returns the stored `states`
(it records the `density` asked for); with an explicit `ds` or `ellipsoid` it
reuses them only if they were computed from the same emission (hash recorded on
the stored `states`). Content that differs (other values, attributes or
settings) is refused, and the message names the variables or settings that
differ. `reuse=False` (a keyword of these functions) restores the strict
refusal. So `overwrite` and `redo_from` are only needed when a setting changes.
A
recomputation goes to a new run (another id, or a variant, below), or the old run
is deleted first with {py:func}`~pangeo_fish.runstore.delete_run`, or only a part
of it with {py:func}`~pangeo_fish.runstore.delete_from_step` (see "Redoing a part
of a run", below). To run a
notebook from the top again for the same run, set `overwrite = True` in its
parameter cell; its first cells then call

```python
target_root = runstore.prepare_run(
    runstore.run_path("s3://bucket/project.zarr", "A19124", experiment),
    overwrite=overwrite,  # True: delete the run first if it exists
    storage_options=storage_options,
)
```

and the variant runs the notebook writes are prepared the same way
(`hand_test_parameter(..., overwrite=overwrite)`). With `overwrite = False` (the
default) nothing is deleted, so a notebook resumed in the middle reads what is
stored.

{py:func}`~pangeo_fish.runstore.delete_run` deletes one run of a project store
(the group `<tag>/<experiment>` with its arrays and child groups) and refuses
anything else: the root of a store or a plain folder, a group without the
`pangeo_fish_run` attribute that the run store sets on its runs, a group with
other runs inside, or symbolic links. The run is first marked as being deleted
(`pangeo_fish_deleting`, also in the consolidated metadata of its parents) and
its own `zarr.json` is deleted last: if the deletion stops, readers refuse the
run, {py:func}`~pangeo_fish.runstore.open_project` leaves it out, and
`delete_run` (or `prepare_run(..., overwrite=True)`) finishes it. Sibling runs, the tag group and the project root are not
touched (the consolidated metadata of the parents that list the run is
rewritten); the files folder of the run is kept.

### Copying a run (publish, rename)

{py:func}`~pangeo_fish.runstore.copy_run` copies a finished run to another group or store: from a
local folder to `s3://<bucket>/<project>.zarr/<tag>/<experiment>` (publishing), or to another experiment id (a
rename, with `attrs={"former_experiment_name": "<old id>"}`). The files are copied as they are, so the data, the
attributes, the consolidated metadata and `provenance` stay. On one object store the server makes the copy. An
existing target run is refused; the run's own `zarr.json` is copied last, so a copy that stopped is not a run and the
same call finishes it, sending only the files missing. The parent groups are created only where missing: runs of
different tags or experiments can be copied by parallel jobs into one store; call
{py:func}`~pangeo_fish.runstore.index_project` once at the end.

### Redoing a part of a run

`overwrite` deletes the whole run. To recompute only a part (another sigma, another
convolution method), delete one step and the steps that depend on it, and keep what
is upstream:

```python
runstore.delete_from_step(target_root, "parameters")  # also deletes states and tracks
# in a notebook, in its first cells (redo_from = "parameters" in the parameter cell):
target_root = runstore.prepare_run(
    runstore.run_path("s3://bucket/project.zarr", "A19124", experiment),
    redo_from=redo_from,  # None: nothing is deleted
    storage_options=storage_options,
)
```

`overwrite=True` and `redo_from` together are an error. The steps are
`model_grid`, `diff`, `emission`, `bathy`, `acoustic`, `light`, `tide_source`
(the child group `sources/tide`), `tide`, `tide_variants`, `tag_record`, `combined`, `parameters`, `states` and
`tracks`. Each owns variables, attributes, child groups or tracks of the run, and
comes after the steps it is computed from:

| step            | owns                                                                                                                                                     | comes after                                      |
| --------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------ |
| `model_grid`    | child group `model_grid`                                                                                                                                 |                                                  |
| `diff`          | `diff`, `XE`, `H0`, `ocean_mask`, attribute `resampling_info`                                                                                            | `model_grid`                                     |
| `emission`      | `pdf_temperature`, `has_pdf_temperature`, `initial`, `final`, `mask`                                                                                     | `diff`                                           |
| `bathy`         | `pdf_bathy`, `has_pdf_bathy`                                                                                                                             | `emission`                                       |
| `acoustic`      | `pdf_acoustic`, `has_pdf_acoustic`                                                                                                                       | `emission`                                       |
| `light`         | `pdf_light`, `has_pdf_light`                                                                                                                             | `emission`                                       |
| `tide_source`   | child group `sources/tide`                                                                                                                               | `diff`                                           |
| `tide`          | `pdf_tide`, `has_pdf_tide` (`tide_has_likelihood` in runs of earlier versions), `tide_found`, `tide_behav_found`, attributes `tide_method`, `tide_model` | `emission`, `tide_source`                        |
| `tide_variants` | `pdf_tide_<method>`, `has_pdf_tide_<method>` (from the step record)                                                                                      | `tide`                                           |
| `tag_record`    | `tag_time`, `tag_temperature`, `tag_depth`                                                                                                               |                                                  |
| `combined`      | `pdf_combined`, `predictor_index`, `initial`, `final`, `mask`, attributes `sources`, `sigma_bounds`                                                      | `emission`, `bathy`, `acoustic`, `light`, `tide` |
| `parameters`    | attribute `parameters`                                                                                                                                   | `combined`                                       |
| `states`        | `states`, `states_density`                                                                                                                               | `combined`, `parameters`                         |
| `tracks`        | the group `tracks` and every track                                                                                                                       | `combined`, `parameters`, `states`               |

(`runstore.REDO_DEPENDENCIES` is this table.) Deleting a step deletes the steps
that come after it, directly or not: `"parameters"` leaves the differences, the
emission terms and the combined pdf; `"bathy"` also deletes `combined`,
`parameters`, `states` and `tracks`, but keeps `acoustic` and `tide`. `initial`,
`final` and `mask` stay as long as `emission` or `combined` remains. Nothing else
is deleted: the attributes and groups no step owns (e.g. `experiment`, another
`sources/<name>`), the files folder and the other runs. The grid coordinates and
attributes go only with the last array of the run, so that a redo from `diff` may
use another grid. The terms of a study (`pdf_<name>`, see `open_terms`) are
deleted with `emission`, since they are computed on its grid.

`delete_from_step` has the guards of `delete_run` (a run of a project store written
by the run store, no other runs inside, no symbolic links; a plain folder is
refused, as for `overwrite=True`). What it deletes is marked first (arrays and
groups `pangeo_fish_incomplete`, attributes `pangeo_fish_pending_attrs`, the steps
in `pangeo_fish_redo_from`) and the metadata of the run is consolidated, so that
readers leave it out as soon as the deletion starts. Then it is deleted, the marks
are removed, and the metadata is consolidated again. If the deletion stops, the
run cannot be written until it is finished: call `delete_from_step` again (also
with another step: both are deleted). A step the run does not have still deletes
the steps after it that the run has (`"bathy"` on a run without bathymetry deletes
`combined`, `parameters`, `states` and `tracks`: adding a term means combining
again); only when neither the step nor any step after it has anything in the run
is it a no-op returning empty lists. An unknown step is a `ValueError`.

An attribute (or a coordinate) that two sibling steps both carry belongs to the step
that wrote it first, so redoing that step removes it for both. Besides the table,
`write_step` records in the run attribute `pangeo_fish_step_record`
which arrays each step created and which attributes it added (e.g. `sigma` of the
states, `differences_std` of the emission), and `delete_from_step` deletes exactly
these as well, so that nothing a step wrote is left to refuse the next write. The record is internal: readers
(`read_run_attrs`, `open_run`, `open_project`, ...) do not return it, `write_run_attrs`
refuses it and the other names the run store sets itself, and a record entry is never
taken for what the run store keeps for itself (the run marker, the run-level and grid
attributes, the grid coordinates) or for what a remaining step owns. It is stored
in the `zarr.json` of the run group, so a viewer that reads that file sees it. A run
written before this record has none: only what the table lists is deleted for it
(other attributes and variables are kept), and the returned `unrecorded_steps`
names the steps concerned.

The run is still only added to: after the deletion, the steps are written again
as usual. In a notebook the cells of the steps that were kept must be skipped, as
when a notebook is resumed in the middle (they would be refused as already
written), and `redo_from` must be set back to `None` afterwards, since it deletes
each time the first cells run. The variant runs a notebook writes
(`<experiment>__hand_sigma...`, `<experiment>__two_sigma`) are copies of the combined
pdf: the notebooks delete and rewrite them when `overwrite` or `redo_from` is set
(`overwrite=overwrite or redo_from is not None`), so preparing a variant with
`redo_from` rewrites the whole variant run. A redo does not touch the files
folder of the run (HTML, figures: {py:func}`~pangeo_fish.runstore.files_root`); they are
overwritten by the cells that write them again. Do not redo while another process
writes the run.

A refit or a hand-picked sigma of a run is a sibling run, not a child group:
`runstore.variant_path(target_root, "two_sigma")` gives
`<tag>/<experiment>__two_sigma`, so the runs of a project stay flat.

## Writing and reading

The workflow functions write their step when `save=True`
({py:func}`~pangeo_fish.helpers.compute_emission_pdf`,
{py:func}`~pangeo_fish.helpers.compute_states`, ...). The steps computed in a
notebook are written with {py:func}`pangeo_fish.runstore.write_step`:

```python
runstore.write_step(pdf_bathy, target_root, "bathy")
terms = runstore.open_terms(target_root)  # pdf, pdf_bathy, acoustic, ... side by side
combined = normalize_pdf(ds=terms, chunks=chunks)[0]
runstore.write_step(combined, target_root, "combined")
```

| step         | written as                                                                                                                                              |
| ------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `"diff"`     | `diff`, `XE`, `H0`, `ocean_mask`                                                                                                                        |
| `"emission"` | `pdf_temperature`, `initial`, `final`, `mask`                                                                                                           |
| `"bathy"`    | `pdf_bathy`                                                                                                                                             |
| `"acoustic"` | `pdf_acoustic`                                                                                                                                          |
| `"light"`    | `pdf_light`                                                                                                                                             |
| `"tide"`     | `pdf_tide`, `tide_found`, `tide_behav_found` (and the flag `has_pdf_tide`; runs of earlier versions have `tide_has_likelihood`, read as `has_pdf_tide`) |
| `"combined"` | `pdf_combined`, `initial`, `final`, `mask`, `predictor_index`                                                                                           |
| `"states"`   | `states`, `states_density` (mixed grids: the mass divided by the leaf area, km-2)                                                                       |

The variables of a step must be on the run's `time`, cells and grid (level,
indexing scheme and ellipsoid: a step on another ellipsoid is refused); a dataset
on another grid or period is written as a child group with
{py:func}`~pangeo_fish.runstore.write_source`.

A step must carry the coordinates of the axes it uses (`time`, and `cell_ids`
or `zuniq`); a step without them is refused, so it cannot land on the run's
axes by position.

The attributes of a step dataset follow the rule of the run attributes: a new
attribute is added, the same value again changes nothing, another value is
refused. The run-level attributes (`parameters`, `resampling_info`,
`experiment`, `pangeo_fish_run`) are written only by
{py:func}`~pangeo_fish.runstore.write_parameters`,
{py:func}`~pangeo_fish.runstore.write_resampling_info` and
{py:func}`~pangeo_fish.runstore.write_run_attrs`, never by a step (a dataset
read from another run carries that run's `parameters`). `sources` is taken only
from the `combined` step: it lists the terms of `pdf_combined`. The attributes
that record how one step was computed (`comment`, the package versions;
`history`, the attributes of the ocean model; `sigma`, `max_sigma`,
`sigma_units`, `predictor_factory`, the movement parameters a dataset was computed
with; sigma is in km per time step, in radians in runs of earlier versions) are
not settings of the run: they go to the variables the step writes, so each term
keeps its own (a diff regridded by one version and an emission computed after an
upgrade), and they never refuse a write.

`initial`, `final` and `mask` are written by `emission` and by `combined`: the
second step may write them again with the same values (they are not rewritten);
other values are refused. Coordinates come again the same way.

Since nothing stored is changed, the dataset written may be read lazily from the
same run, as in the example above; no `.compute()` is needed.

Every array a write creates is marked with the attribute `pangeo_fish_incomplete`
until the write is complete. If the computation fails, the arrays it created are
deleted, and the run is left as it was. If the process is killed, the marked
arrays stay: {py:func}`~pangeo_fish.runstore.open_run`,
{py:func}`~pangeo_fish.runstore.open_step`,
{py:func}`~pangeo_fish.runstore.open_terms` and
{py:func}`~pangeo_fish.runstore.open_project` leave them out (with a warning),
and the next write of the same step replaces them. A child group or track is
marked the same way, as a whole. The group attributes are written with the
arrays (xarray replaces them before it computes the data), so a killed write
loses none; the attributes the step adds are listed as pending
(`pangeo_fish_pending_attrs`) until it is complete, and are not part of the
run if it is killed. The tracks of one call are written all or none.

Writing the same tracks again is a no-op: `write_tracks` (and
`decode_trajectories(..., save=True)`, which decodes the tracks again and compares
them with the stored ones) leaves a track with the same values and attributes
alone, and refuses a track with other values. `reuse=False` gives the strict
behaviour: any track the run already has is refused.

Every refusal raises {py:class}`~pangeo_fish.runstore.RunStoreError` (a
`ValueError`; {py:class}`~pangeo_fish.runstore.RunExistsError` is one of them).
The workflow helpers let it through. Other storage errors (a lost connection,
no permission, a full disk) are still turned into a warning by the helpers, as
before. In a plain folder, a file or folder of the user
named like an array of the step (`states`, `time`, ...) is refused, not
overwritten.

A step stores only the evidence flag of its own term (`has_pdf_temperature`,
`has_pdf_acoustic`, `has_pdf_bathy`, `has_pdf_light`, `has_pdf_tide`);
flags of other terms carried by a dataset (e.g.
inferred from NaN when the terms were combined) are not stored. Terms of a study
(`pdf_<name>`, e.g. `pdf_wave`) written to the run are returned by
{py:func}`~pangeo_fish.runstore.open_terms` with the others.

Open a run, or the whole project:

```python
run = runstore.open_run(target_root)  # one dataset, store names
tree = runstore.open_project(
    "s3://bucket/project.zarr", storage_options=storage_options
)
```

Each write consolidates the metadata of its run only, so different runs can be
computed by parallel jobs. One run is written by one job at a time: nothing
prevents two jobs from writing the same run, and their writes may then mix. When all runs are written, {py:func}`~pangeo_fish.runstore.index_project`
consolidates the whole store (needed to open the root over plain HTTPS).

## Runs of earlier versions

Runs written by earlier versions (one store per step: `diff.zarr`,
`diff-regridded.zarr`, `emission.zarr`, `acoustic.zarr`, `total_pdf.zarr`,
`combined.zarr`, `states.zarr`, `tide_pdf_healpix.zarr`, `parameters.json`,
`resampling_info.json`, `<track>.parquet`) are still read by the same functions.
They are not converted.

## Where to write

pangeo-fish only receives the URL of the store and `storage_options`. Where a
project writes (a public or private bucket, an HPC file system) and what is
published is decided by the study, not by the library. A store holds one sharing
rule: data that must not be public go to a separate store with the same paths.
