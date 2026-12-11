# Models from an Icechunk repository

`load_model(uri=...)` reads a model from an [Icechunk](https://icechunk.io) repository,
for example a region and period copied from NetCDF files on an HPC. Icechunk is an
optional dependency:

```shell
pip install "pangeo-fish[icechunk]"   # or: conda install -c conda-forge icechunk
```

## Opening a repository

`uri` is a local path, an `s3://bucket/prefix` URL or an `http(s)://` URL (see
below). `remote_options` gives the object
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
  the vertical dimension, `lat` and `lon` (`latitude` and `longitude` are renamed), or
  a regular grid stored with 2-D coordinates (see below).
- The `time` labels are used as they are: pass `time_label` (see
  {doc}`time-steps`) when the store has no `time_bnds`.

## Repositories over HTTPS and virtual chunks

`uri` can also be an `http(s)://` URL (read-only). A repository can hold _virtual
chunks_: references to chunks of other files, typically NetCDF files indexed with
VirtualiZarr, so that the files are not copied. Icechunk reads such chunks only from
the _virtual chunk containers_ that the reader authorizes, and pangeo-fish authorizes
only the containers named in `virtual_chunks` (Icechunk >= 2.4, chunk locations
`vcc://<name>/...`):

- `{"name": None}`: read the container at the `http(s)://` prefix recorded in the
  repository, without credentials;
- `{"name": "/a/local/directory/"}` or `{"name": "https://another.host/prefix/"}`:
  read it there instead, for this call only (nothing is written to the repository).

The MARC F1-E2500 repository of the shad study, for example, records the container
`marc` at `https://data-dataref.ifremer.fr/marc/`; with a copy of those files on a
local or HPC disk, point it at that directory instead (here `/path/to/modeles_marc/`):

```python
# anywhere: repository and NetCDF files over HTTPS
reference_model = load_model(
    uri="https://data-taos.ifremer.fr/pangeo-fish/marc/ICECHUNK/f1_e2500.icechunk",
    virtual_chunks={"marc": None},
    tag_log=tag_log,
    time_slice=time_slice,
    bbox=bbox,
)
# repository and NetCDF files from a local disk (a copy of the files)
reference_model = load_model(
    uri="/path/to/marc/ICECHUNK/f1_e2500.icechunk",
    virtual_chunks={"marc": "/path/to/modeles_marc/"},
    tag_log=tag_log,
    time_slice=time_slice,
    bbox=bbox,
)
```

Without `virtual_chunks`, reading a virtual chunk fails with an Icechunk error that
asks to authorize its container. `remote_options={"headers": {...}}` is sent with the
requests for the repository only, not for the virtual chunks.

Naming a container is a grant of trust: the repository may then make pangeo-fish read
any file or URL under that prefix. Name only the containers you need, and give the
narrowest directory or URL that holds the files (as above), never `"/"`, a home
directory or a whole host such as `"https://"`. `virtual_chunks` needs Icechunk 2.4 or
later; with an older Icechunk it raises an `ImportError`.

## Regular grids stored with 2-D latitude and longitude

Some files store a regular lat/lon grid with 2-D coordinate variables `latitude(nj, ni)`
and `longitude(nj, ni)`, MARS3D for example. `load_model` converts such a dataset to 1-D
`lat` and `lon` when the grid is _separable_ (the latitude is constant along the second
dimension and the longitude along the first, to 1e-6 degrees): the fill values of the
coordinates are ignored and the axes are sorted increasingly. The same conversion is
available as `pangeo_fish.helpers.regular_grid_from_2d_lat_lon(ds)`. A rotated or
curvilinear grid raises an error: regrid the model first.

## Longitudes of the study area

`bbox["longitude"]` can be given in either convention, whatever the longitudes of the
model are (`0..360` or `-180..180`). `load_model` moves the longitudes of the model by
whole turns into the window of the bbox, so that the study area is one continuous block
of increasing longitudes: `(-5, 5)` on a `0..360` store gives `-5..5`, not `0..5`, and
`(355, 365)` is the same as `(-5, 5)`. A bbox with `lon_min > lon_max` (or beyond 180)
crosses the antimeridian: `(170, -170)` and `(137, 191)` give `170..190` and `137..191`.
A meridian stored twice (`0` and `360`) is kept once. Latitude and longitude are
selected by value, so a store with a decreasing latitude works too, and the result is
always increasing. The shifted longitudes are the stored ones plus whole turns of 360
degrees and are not rounded (`359.7` becomes `-0.30000000000001137`); the CF bounds
variable named by the `bounds` attribute of `lon` is shifted with them, and the encoding
of `lon` is kept. The data is not read for this: the variables stay lazy. If the bbox
does not meet the store, a `ValueError` gives the range of the store. Copernicus Marine
products are cut by `copernicusmarine` itself, which handles `lon_min > lon_max` in the
same way, and the same rule is then applied to what it returned. 2-D (curvilinear)
longitudes are selected as before, without wrapping.

## Terrain-following levels, MARS3D

`load_model(..., vertical_coordinate="sigma")` (or automatically, when a variable has the CF
attribute `standard_name = "ocean_sigma_coordinate"` or `"ocean_s_coordinate"`) prepares
a model with terrain-following levels:

- The coordinate is read from the dataset: the variable with one of the two CF
  `standard_name`, or, when `"sigma"` is requested explicitly without it, the
  coordinate of the vertical dimension if all its values are in [-1, 0]. Other values
  raise an error. If `"sigma"` is requested and no such coordinate exists, or if the
  temperature has no `depth` dimension and no sigma coordinate, the error says so.
- `ocean_sigma_coordinate` (or a coordinate without `standard_name`): the CF rule
  `z = eta + s * (depth + eta)`, i.e. a depth below the instantaneous surface of
  `-s * (H0 + XE)`.
- Per-column sigma: some models (for example the POM generalized-sigma models, with
  hybrid z-sigma layers such as JCOPE-T) give each water column its own sigma,
  `sigma(level, lat, lon)` (`sigma = ZZ / H` with `ZZ <= 0` the layer depth and `H > 0`
  the water depth: -1 at the seabed, 0 at the surface). A coordinate or a data variable
  with the `ocean_sigma_coordinate` `standard_name` and dimensions `level`, `lat`, `lon`
  (`lat` and `lon` in any order) is read lazily, and the depth is
  `-sigma(level, lat, lon) * (H0 + XE)`, the same rule as the 1-D case. NaN values of
  `sigma` are allowed. Loading samples the study area to check the range
  [-1, 0] and determine the order from the surface to the seabed. Out-of-range
  values in the sample raise a warning. The depth calculation clips sigma to
  [-1, 0]. If the sampled columns disagree on level order, loading raises an
  error. The `sigma` coordinate of the result keeps the dimensions
  `(depth, lat, lon)`. The `depth` labels use mean fractions from the sampled
  complete columns, or evenly spaced level fractions when the means are
  unavailable or tied. If the level order can't be determined, loading keeps
  the stored order and issues a warning. A per-column `ocean_s_coordinate`
  raises `NotImplementedError`.
- `ocean_s_coordinate` with a `formula_terms` attribute: the CF formula
  `z = eta * (1 + s) + depth_c * s + (depth - depth_c) * C(s)` and a depth below the
  surface of `eta - z`. The names of `a`, `b` and `depth_c` come from `formula_terms`;
  `eta` and `depth` are `XE` and `H0`. `C(s)` is read from a variable along the
  vertical dimension when the file has one (a `C` term, or a name such as `Csu_sig`),
  otherwise computed from `a` and `b` with the CF stretching function. When a term
  is missing from the dataset (for example a copy that kept only `TEMP`, `XE` and
  `H0`), a warning says so and the plain rule `-s * (H0 + XE)` is used.
- A dry column (`H0 + XE <= 0`) has all its levels at the surface; land (`H0` NaN) is NaN.
- The vertical dimension becomes `depth` and holds `-s` (the fraction of the water
  column, not metres); the values of `s` are in the coordinate `sigma`; levels are
  sorted from the surface. The `max_depth` of `bbox` does not cut these levels.
- `mask` (1 sea, 0 land) has dimensions `(lat, lon)`. A cell is sea if it has valid
  bathymetry and valid temperature at any level and time in the selected period.
  This preserves cells that are dry at first and wet later. Bathymetry and depth are
  NaN on land. For Copernicus products, `mask` keeps its `depth` dimension.

What a MARS3D file (`MARC_F1-MARS3D-MANGAE2500`) looks like, checked on one file
(2025-06-01):

- Dimensions `time`, `level` (40), `nj` (624) and `ni` (822); `latitude(nj, ni)` and
  `longitude(nj, ni)` are 2-D with a fill value, and separable.
- The vertical coordinate is `level`, with `standard_name = "ocean_s_coordinate"`.
  Its values are the middle of the layers, from -0.9875 at the seabed to -0.0125 near the
  surface (seabed first, `positive = "up"`); there is no value 0 at the surface. The
  attribute `formula_terms` is `s: level eta: XE depth: H0 a: theta b: b depth_c: hc`
  and `Csu_sig(level)` holds `C(s)`; `theta` and `b` are scalars and `hc` is 2-D.
- `TEMP` is stored as packed `int16` (`scale_factor`, `add_offset`, which xarray decodes),
  with the land set to the fill value. `XE` is the surface elevation (`time, nj, ni`, in
  metres, positive up) and `H0` the bathymetry below the mean sea level (positive
  down, a few cells are 0 or negative). Time steps are hourly.
- To copy a region of a file into a repository, keep `TEMP`, `XE`, `H0`, `hc`, `Csu_sig`,
  `theta`, `b`, `latitude` and `longitude` (and `level` with its attributes): without the
  terms of the formula the plain rule is used. In the Scheldt area, the two rules
  differ by up to about 4 cm, and more where the water is deeper.
- The files do not say whether a time label is the instantaneous value or the mean
  over the hour (no `time_bnds`, no `cell_methods`). Choose the convention with
  `time_label` (see {doc}`time-steps`) once it is known.
