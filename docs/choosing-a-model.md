# Choosing the reference ocean model

`pangeo-fish` compares the temperatures recorded by a tag with the temperatures of
a reference ocean model. The model is not tied to one provider: it can come from
Copernicus Marine, from a file store, or from an Icechunk repository, including
repositories of virtual references such as MARC. This page lists every source and
says where to set it, in {py:func}`pangeo_fish.helpers.load_model` and in the
demo configuration. The details are in the pages linked from each row.

Whatever the source, the result has the same variables (`TEMP`, `XE`, `H0`), so the
rest of the workflow does not change.

## The sources

| Source                                                    | `load_model`                                                         | Demo setting (`DemoConfig`, YAML)             | Details                                 |
| --------------------------------------------------------- | -------------------------------------------------------------------- | --------------------------------------------- | --------------------------------------- |
| Copernicus Marine product (login needed, no download)     | `uri=None`, `copernicus_model_name=<dataset_id>`                     | `copernicus_model_name`, with `ref_url: null` | {doc}`copernicus-models`                |
| Zarr store, local or remote                               | `uri="....zarr"`, `remote_options`, `variable_names`                 | `ref_url`                                     | {doc}`copernicus-models` (last section) |
| Intake catalogue (`.yaml`) or parquet reference (`.parq`) | `uri=...`                                                            | `ref_url`                                     | `load_model` docstring                  |
| Icechunk repository (local path, `s3://`, `http(s)://`)   | `uri=...`, `uri_format`, `branch` / `tag` / `snapshot_id`            | `ref_url`                                     | {doc}`other-models`                     |
| Icechunk repository of virtual references (MARC)          | `uri=...`, `virtual_chunks={"marc": None}`                           | `ref_url` and `virtual_chunks`                | {doc}`other-models`                     |
| Terrain-following levels (MARS3D, JCOPE-T)                | `vertical_coordinate="sigma"` (also detected from the CF attributes) | detected from the store                       | {doc}`other-models`                     |

With `ref_url` set, the demo reads the stored model and does not log in to
Copernicus Marine; `copernicus_model_name` is then ignored.

## Copernicus Marine models

The `copernicus_model_name` values the demo accepts are listed by
`python notebooks/run_demo.py --list-choices` and in the comments of
`notebooks/complete.yaml`: IBI reanalysis (default) and analysis/forecast,
North-West Shelf 7 km reanalysis and 1.5 km analysis/forecast, GLORYS12 reanalysis,
and the global analysis/forecast (daily and 6-hourly). Their coverage, vertical
coordinate and caveats are in {doc}`copernicus-models`, and
{py:func}`pangeo_fish.helpers.list_reference_models` tells which of them cover a
study area and a period.

## Stored models in the demo

```yaml
# a repository read over HTTPS, with its NetCDF files read over HTTPS too
ref_url: https://data-taos.ifremer.fr/pangeo-fish/marc/ICECHUNK/f1_e2500.icechunk
virtual_chunks:
  marc: null
```

```yaml
# on Datarmor: repository and files from disk
ref_url: /scale/project/taos-s/public/pangeo-fish/marc/ICECHUNK/f1_e2500.icechunk
virtual_chunks:
  marc: /scale/reference/ref3/public/modeles_marc/
```

- `virtual_chunks` maps the name of each virtual chunk container recorded in the
  repository to `null` (the `http(s)://` prefix recorded in it) or to a local
  directory or URL that replaces the prefix. It needs `ref_url`, and Icechunk 2.4 or
  later.
- Naming a container trusts the repository to read anything under that prefix: name
  only the containers you need, with the narrowest directory or URL
  (see {doc}`other-models`).
- The demo passes only `ref_url`, `virtual_chunks`, `bbox` and `chunk_time` to
  `load_model`. `uri_format`, `branch`, `tag`, `snapshot_id`, `variable_names`,
  `time_label`, `vertical_coordinate` and `remote_options` keep their defaults: an
  Icechunk repository is recognised by its `.icechunk` name or its local layout, the
  branch is `main`, the variables must be called `TEMP`, `XE`, `H0` (or `thetao`,
  `zos`, `deptho`), and the vertical coordinate is detected from the CF attributes.
  For anything else, call `load_model` in a notebook or a study script.

## Things to check whatever the source

- **Time labels.** Say whether the labels are a daily mean, an hourly mean or an
  instantaneous value ({doc}`time-steps`); a store without `time_bnds` needs
  `time_label` in `load_model`.
- **Temperature difference.** Models differ by a few tenths of a degree from each
  other, and from the tag: keep it in mind for `differences_std`.
- **Tide in the sea surface height.** A model without tide in `zos` gives a depth
  correction without tide (see {doc}`copernicus-models`).
- **Coverage.** The model must cover the study area and the tag period; the loader
  warns when it cuts the period or when the area has no temperature.
