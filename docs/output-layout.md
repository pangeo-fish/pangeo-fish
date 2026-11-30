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
        ├── pdf_tide, tide_found, tide_has_likelihood, tide_behav_found
        ├── pdf_combined                        normalised product of the terms used
        ├── initial, final, mask                release, end event, ocean mask (cells)
        ├── states                              state probabilities (time, cells)
        ├── tracks/<track mode>/                longitude, latitude (time)
        ├── model_grid/                         diff, XE, H0, ocean_mask on the model grid
        └── sources/tide/                       daily tide store on its own cells and days
<project>-files/<tag>/<experiment>/   tags.html, trajectories.html, videos
```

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

Inside the workflow the variables keep their working names (`pdf`, `acoustic`,
`states`, ...): {py:mod}`pangeo_fish.runstore` renames them when a step is written
and back when it is read.

## The run as `target_root`

The workflow functions take the run as `target_root`:

```python
from pangeo_fish import runstore

experiment = runstore.experiment_id("level12", "temp_acoustic")  # "level12__temp_acoustic"
target_root = runstore.run_path("s3://bucket/project.zarr", "A19124", experiment)
```

`target_root` may also be a plain folder (e.g. `results/A19124`): that folder is
then the run's own store, and the HTML files are written next to it. The folder
becomes a Zarr group in place: the files already in it (e.g. the stores and JSON
files of an earlier version) are not deleted, and the stores of an earlier
version are still read.

The id of an experiment is `<grid>__<evidence>[__<variant>]`. The settings of the
run go to its attributes, not to the id. A rerun writes over the same group: the
regridded `diff`, the first step of a run, deletes the variables of the earlier
computation and its `tracks` (`write_step(..., reset=True)`); the attributes,
`model_grid` and `sources` stay. A run with other settings that should be kept gets a new id.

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

| step         | written as                                                       |
| ------------ | ---------------------------------------------------------------- |
| `"diff"`     | `diff`, `XE`, `H0`, `ocean_mask`                                 |
| `"emission"` | `pdf_temperature`, `initial`, `final`, `mask`                    |
| `"bathy"`    | `pdf_bathy`                                                      |
| `"acoustic"` | `pdf_acoustic`                                                   |
| `"light"`    | `pdf_light`                                                      |
| `"tide"`     | `pdf_tide`, `tide_found`, `tide_has_likelihood`, `tide_behav_found` |
| `"combined"` | `pdf_combined`, `initial`, `final`, `mask`, `predictor_index`    |
| `"states"`   | `states`                                                         |

The variables of a step must be on the run's `time`, cells and grid (level,
indexing scheme and ellipsoid: a step on another ellipsoid is refused); a dataset
on another grid or period is written as a child group with
{py:func}`~pangeo_fish.runstore.write_source`.

The dataset written may be read lazily from the same run, as in the example
above, however it was opened: the variables that replace stored ones are first
written to a staging group of the write (`_staging/<id>`), and the old arrays are
deleted only once that write is complete. If the computation fails, the run is
left as it was (no empty array is left behind). No `.compute()` is needed.

The staging group is also a lock: **one write at a time per run**. A write to a
run that has another write in progress, or an interrupted one, is refused with
{py:class}`~pangeo_fish.runstore.RunBusyError`; nothing of the other write is
deleted. If a write stops after its new data were complete (e.g. the connection
was lost while they were copied in place), it raises
{py:class}`~pangeo_fish.runstore.RunWriteError` and keeps them;
{py:func}`~pangeo_fish.runstore.recover_run` finishes such a write, or discards
an incomplete one (whose old data were not touched). Opening a run in this state
warns. In a plain folder, a file or folder of the user named like an array of
the step (`states`, `time`, ...) is refused, not overwritten.

A step stores only the evidence flag of its own term (`has_pdf` for the
temperature, `has_acoustic`, `has_pdf_bathy`, `has_pdf_light`, `has_pdf_tide`),
which replaces the stored one; flags of other terms carried by a dataset (e.g.
inferred from NaN when the terms were combined) are not stored. Terms of a study
(`pdf_<name>`, e.g. `pdf_wave`) written to the run are returned by
{py:func}`~pangeo_fish.runstore.open_terms` with the others.

Open a run, or the whole project:

```python
run = runstore.open_run(target_root)  # one dataset, store names
tree = runstore.open_project("s3://bucket/project.zarr", storage_options=storage_options)
```

Each write consolidates the metadata of its run only, so different runs can be
computed by parallel jobs (the steps of one run are written one after the other). When all runs are written, {py:func}`~pangeo_fish.runstore.index_project`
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
