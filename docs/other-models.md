# Models from an Icechunk repository

`load_model(uri=...)` reads a model from an [Icechunk](https://icechunk.io) repository,
for example a region and period copied from NetCDF files on an HPC. Icechunk is an
optional dependency:

```shell
pip install "pangeo-fish[icechunk]"   # or: conda install -c conda-forge icechunk
```

## Opening a repository

`uri` is a local path or an `s3://bucket/prefix` URL. `remote_options` gives the object
store options with the names of the other readers (`anon`, `key`, `secret`, `token`,
`endpoint_url`, `region_name`, also inside `client_kwargs`); without credentials they
come from the environment.

```python
reference_model = load_model(
    uri="s3://my-bucket/mars3d-subset",
    uri_format="icechunk",
    remote_options={"anon": True, "endpoint_url": "https://s3.example.org"},
    tag_log=tag_log,
    time_slice=time_slice,
    bbox=bbox,
    time_label="start",
)
```

- The repository is opened read-only, on the branch `main`. Choose another version with
  `branch=`, `tag=` or `snapshot_id=` (at most one).
- A repository is recognised when `uri` ends with `.icechunk` or when it is a local
  directory with the layout of a repository (a `snapshots` folder and a `repo` file or
  a `refs` folder). For any other name (typically an `s3://` URL) pass
  `uri_format="icechunk"`. `.zarr` paths are still zarr stores.
- The variables must be called `TEMP`, `XE` and `H0` (or `thetao`, `zos`, `deptho`), or
  be mapped with `variable_names` as for `.zarr` stores. The dimensions are `time`,
  the vertical dimension, `lat` and `lon` (`latitude` and `longitude` are renamed).
- The `time` labels are used as they are: pass `time_label` (see
  {doc}`time-steps`) when the store has no `time_bnds`.

## Terrain-following (sigma) levels, MARS3D

The Ifremer MARC MARS3D model uses sigma levels. `load_model(..., vertical_coordinate="sigma")`
(or automatically, when a variable has the CF attribute
`standard_name = "ocean_sigma_coordinate"`) prepares such a model:

- `sigma` is read from the dataset: the coordinate with the CF attribute, or, when
  `"sigma"` is requested explicitly without it, the coordinate of the vertical dimension
  if all its values are in [-1, 0]. Other values raise an error.
- `dynamic_depth = -sigma * (H0 + XE)`: the depth of each level below the
  instantaneous surface, 0 at the surface (`sigma = 0`) and `H0 + XE` at the seabed
  (`sigma = -1`). A dry column (`H0 + XE <= 0`) has all its levels at the surface.
- The vertical dimension becomes `depth` and holds `-sigma` (the fraction of the water
  column, not metres); the sigma values are in the coordinate `sigma`; levels are
  sorted from the surface. The `max_depth` of `bbox` does not cut sigma levels.
- `mask` (1 sea, 0 land) comes from the NaN of the temperature at the first time step,
  and `H0` is NaN on land.

For MARS3D, the variables of the copy are `TEMP` (stored as packed `int16`, with
`scale_factor` and `add_offset`, which xarray decodes), `XE` (surface elevation) and `H0`
(bathymetry), on a regular lat/lon grid with 40 sigma levels, hourly. These facts come
from an OPeNDAP inspection of the dataset `MARC-MANGAE2500-MARS3D_F1-FOR_FULL_TIME_SERIE`
(2026-11-20). The sign convention of the sigma values (-1 at the seabed, 0 at the
surface, positive up) was **not** verified on the data itself: check the attributes of
your copy, and the label convention of the time axis (instantaneous or mean).

Licence and access to MARS3D data stay with the study: the library only reads the
repository you give it.
