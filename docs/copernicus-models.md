# Choosing a Copernicus Marine ocean model

`pangeo-fish` compares the temperatures recorded by a tag with the temperatures
of an ocean model. When no local model is given, the model is read directly from
the [Copernicus Marine Service](https://marine.copernicus.eu/) (a free account is
needed; run `copernicusmarine login` once).

## How to select a model

The model is chosen with the `copernicus_model_name` argument of
{py:func}`pangeo_fish.helpers.load_model`, together with `uri=None`. Pass the
**temperature** `dataset_id`; the matching sea surface height (`zos`) and
bathymetry (`deptho`, `mask`) datasets are found automatically.

```python
from pangeo_fish.helpers import load_model

reference_model = load_model(
    uri=None,  # read from Copernicus Marine
    copernicus_model_name="cmems_mod_ibi_phy-temp_my_0.027deg_P1D-m",
    tag_log=tag_log,
    time_slice=time_slice,
    bbox=bbox | {"max_depth": tag_log["pressure"].max()},
)
```

To switch to another model, change only the `copernicus_model_name` string,
for example to `"cmems_mod_glo_phy-thetao_anfc_0.083deg_PT6H-i"` for the global
6-hourly model. In the demo notebooks this string is set in the configuration
cell (Section 2), where the alternatives are listed as commented-out lines.

The result always has the same variables (`TEMP`, `XE`, `H0`), so the rest of
the workflow does not change. For sub-daily models, the time step of the
analysis follows the model (hourly or 6-hourly instead of daily), which
increases the cost of the later steps.

## Supported models

Time coverage was checked with `copernicusmarine describe` on **2026-11-19**.
Analysis/forecast products are extended every day; the regional hourly 3D
datasets are a **rolling window of about two years**: old data are deleted, so
their start date moves forward over time.

| Product                                                                                                                                 | `copernicus_model_name` (temperature)           | Grid                                                            | Time step                         | 3D  | Coverage (2026-11-19)                           | Sea surface height from                                                    | Tides in `zos`       |
| --------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------- | --------------------------------------------------------------- | --------------------------------- | --- | ----------------------------------------------- | -------------------------------------------------------------------------- | -------------------- |
| [IBI reanalysis](https://data.marine.copernicus.eu/product/IBI_MULTIYEAR_PHY_005_002/description) (base demo default)                   | `cmems_mod_ibi_phy-temp_my_0.027deg_P1D-m`      | 1/36° (~3 km), Iberia–Biscay–Ireland                            | daily mean (`P1D-m`)              | yes | 1993-01-01 → 2026-08-25                         | `cmems_mod_ibi_phy-ssh_my_0.027deg_P1D-m`                                  | averaged out (daily) |
| [IBI analysis/forecast](https://data.marine.copernicus.eu/product/IBI_ANALYSISFORECAST_PHY_005_001/description)                         | `cmems_mod_ibi_phy_anfc_0.027deg-3D_PT1H-m`     | 1/36° (~3 km), Iberia–Biscay–Ireland                            | hourly mean (`PT1H-m`)            | yes | 2024-11-25 → 2026-11-28 (rolling)               | `cmems_mod_ibi_phy_anfc_0.027deg-2D_PT1H-m`                                | yes                  |
| [North-West Shelf reanalysis](https://data.marine.copernicus.eu/product/NWSHELF_MULTIYEAR_PHY_004_009/description)                      | `cmems_mod_nws_phy-t_my_7km-3D_P1D-m`           | 7 km, North-West European Shelf (19.9° W–13.0° E, 40.1–65.0° N) | daily mean (`P1D-m`)              | yes | 1993-01-01 → 2026-09-30 (catalogue, 2026-12-05) | `cmems_mod_nws_phy-ssh_my_7km-2D_P1D-m`                                    | averaged out (daily) |
| [North-West Shelf analysis/forecast](https://data.marine.copernicus.eu/product/NWSHELF_ANALYSISFORECAST_PHY_004_013/description)        | `cmems_mod_nws_phy-tem_anfc_1.5km-3D_PT1H-i`    | 1.5 km, North-West European Shelf                               | hourly instantaneous (`PT1H-i`)   | yes | 2024-11-15 → 2026-11-26 (rolling)               | `cmems_mod_nws_phy-ssh_anfc_1.5km-2D_PT1H-i`                               | yes                  |
| [GLORYS12 global reanalysis](https://data.marine.copernicus.eu/product/GLOBAL_MULTIYEAR_PHY_001_030/description) (`load_model` default) | `cmems_mod_glo_phy_my_0.083deg_P1D-m`           | 1/12° (~9 km), global                                           | daily mean (`P1D-m`)              | yes | 1993-01-01 → 2026-10-06                         | same dataset                                                               | averaged out (daily) |
| [Global analysis/forecast](https://data.marine.copernicus.eu/product/GLOBAL_ANALYSISFORECAST_PHY_001_024/description)                   | `cmems_mod_glo_phy-thetao_anfc_0.083deg_P1D-m`  | 1/12° (~9 km), global                                           | daily mean (`P1D-m`)              | yes | 2022-06-01 → 2026-11-28                         | `cmems_mod_glo_phy_anfc_0.083deg_P1D-m`                                    | averaged out (daily) |
| [Global analysis/forecast](https://data.marine.copernicus.eu/product/GLOBAL_ANALYSISFORECAST_PHY_001_024/description)                   | `cmems_mod_glo_phy-thetao_anfc_0.083deg_PT6H-i` | 1/12° (~9 km), global                                           | 6-hourly instantaneous (`PT6H-i`) | yes | 2022-06-01 → 2026-11-29                         | `cmems_mod_glo_phy_anfc_0.083deg_PT1H-m`, sampled at the temperature times | no                   |

**Dry cells with the North-West Shelf hourly model.** On tidal flats the water
column `H0 + XE` drops to zero or below at low tide (the model itself runs with a
10 m minimum depth). `compute_diff` excludes these cells automatically
(`min_water_depth="auto"`, the default) and warns how many there are. IBI and the
global products have no dry cells, so nothing changes for them. See
[Dry cells](dry-cells.md).

**Depth of the model levels.** A tag measures its depth below the instantaneous
sea surface, so pangeo-fish converts the model levels to that reference
(`dynamic_depth`) before comparing temperatures. How it does so depends on the
model's vertical coordinate, and is chosen automatically from
`copernicus_model_name`:

| Model                                    | Vertical coordinate                                                                  | `dynamic_depth`                           |
| ---------------------------------------- | ------------------------------------------------------------------------------------ | ----------------------------------------- |
| IBI (reanalysis and hourly)              | z\* levels that stretch with the sea surface                                         | `depth * (H0 + XE) / H0`                  |
| North-West Shelf (hourly and reanalysis) | first level is the surface layer, deeper levels at fixed depths below mean sea level | 0 for the first level, `depth + XE` below |
| Global (GLORYS12 and analysis/forecast)  | fixed depths below mean sea level                                                    | `depth + XE`                              |

Levels that would still lie above the surface are treated as being at the
surface. This applies when the model is loaded with `copernicus_model_name`;
models opened from an intake catalogue, a parquet file or a `.zarr` store (`uri`)
keep `depth + XE`. The chosen coordinate is stored in `model.attrs["vertical_coordinate"]`.
Sources: IBI QUIDs (CMEMS-IBI-QUID-005-001 and 005-002) describe z\* levels,
while the IBI PUM speaks of geopotential levels; NWS PUM 3.0 describes the
surface layer and the interpolation to fixed depths for the hourly product.
The [7 km reanalysis manual, §II.4](https://documentation.marine.copernicus.eu/PUM/CMEMS-NWS-PUM-004-009-011.pdf#page=15)
describes the same convention. The global products' vertical coordinate has not
been checked against their documentation.

### Which model to use

- **First run with the base demo:** IBI reanalysis. Long record, regional resolution.
- **Outside the IBI area:** GLORYS12 (before mid-2022) or the global analysis/forecast.
- **Sub-daily analysis:**
  - use the IBI or North-West Shelf hourly models when their rolling coverage
    includes the tag dates and study area.
  - use the global 6-hourly model for tags from 2022-06-01 outside those windows.

### Notes and caveats

- **Requested period not fully covered:** if the model does not cover the whole
  requested period (for example a rolling hourly dataset that no longer goes back
  far enough), the model is cut to the period it covers and a `UserWarning` is
  issued.
- **Area not covered by the 3D temperature:** a 3D product can cover a smaller
  area than its bathymetry and sea surface height. The IBI hourly 3D product, for
  example, stops near 51.5° N, 3.1° E and does not cover the Western Scheldt
  (checked 2026-11-23); the IBI reanalysis and the North-West Shelf model do.
  If no sea cell of the requested area has a temperature, the loader raises a
  `ValueError`; if only some have none, it issues a `UserWarning` with the
  extent that has data.
- **North-West Shelf 7 km reanalysis in shallow water:** the model imposes a
  minimum depth of 10 m during simulation and does not model exposed seabed.
  The [product manual, §II.4](https://documentation.marine.copernicus.eu/PUM/CMEMS-NWS-PUM-004-009-011.pdf#page=13)
  identifies the Wadden Sea as particularly affected and advises against
  direct use in areas with extensive depths below 10 m.
- **Global 6-hourly model:**
  - There is no 6-hourly sea surface height. `zos` is read from the hourly-mean
    2D dataset (stamped on the hour) and sampled at 00, 06, 12 and 18 UTC.
    At the end of the forecast, use the period covered by both temperature and
    `zos`. If this clips the data, the loader issues a `UserWarning`.
  - The hourly-mean dataset `cmems_mod_glo_phy_anfc_0.083deg_PT1H-m` also has
    `thetao`, but at the surface only (one level at 0.49 m). It is therefore not
    a 3D temperature and is not offered as a `copernicus_model_name`.
- **Global `zos` has no tides:**
  - Near the Scheldt mouth (3.0° E, 51.6° N), the hourly `zos` varies by only
    0.1–0.4 m over two days, against about 2.9 m in the IBI and North-West Shelf
    hourly `zos`.
  - The depth correction (`XE`) is therefore not tidal with the global models.
- **Sea surface height datum:**
  - `zos` is not on the same reference level in all products. In the southern
    North Sea, the global analysis/forecast was about 15 cm lower on average than
    the IBI reanalysis (May–June 2023).
  - At one point in May 2025, the two-day means were −0.26 m (global), −0.25 m
    (IBI hourly) and −0.20 m (North-West Shelf hourly).
  - This does not matter within one analysis (a single model is used), but do
    not mix `zos` from different products.
- **Bathymetry on land:** the North-West Shelf static dataset stores a depth
  value (`deptho`) on land cells as well. `pangeo-fish` sets `deptho` to NaN
  wherever `mask` marks land, for every product.
- **Model differences:** in the same area, the daily-mean surface temperatures
  of the models differ by a few tenths of a degree:
  - global 6-hourly (averaged per day) vs global daily: within 0.05 °C (2023);
  - global vs IBI reanalysis: +0.14 °C on average (2023);
  - global vs North-West Shelf daily: −0.38 °C on average (2025).

  Keep this in mind when choosing the temperature tolerance (`differences_std`).

## Which models cover my study area and period?

{py:func}`pangeo_fish.helpers.list_reference_models` reads only the catalogue
(`copernicusmarine.describe`, no login, no download) and tells which candidate
models cover a study area and a period, so the choice of `copernicus_model_name`
does not have to be guessed.

```python
from pangeo_fish.helpers import list_reference_models

table = list_reference_models(
    area={"longitude": (2.0, 4.0), "latitude": (51.0, 52.0)},
    time_slice=slice("2023-05-03", "2023-06-08"),
)
```

`area` is a bbox dict (as above), or a shapely (Multi)Polygon, a GeoJSON mapping
or the path of a GeoJSON file (read like the `study_area` of the leaf grid,
{py:func}`pangeo_fish.leaf_grid._read_geometry`). The older keyword `bbox=` is
still accepted for a bbox dict.

The Copernicus Marine requests and the extents of the catalogue are
**rectangles**, so a polygon is checked through its bounding box (`covers_bbox`,
the grid spacing). The polygon itself only enters `bbox_share`, the share of the
study area, not of its bounding box, that lies inside the model extent.

Everything geometric is computed on the WGS84 ellipsoid: `dx_km` and `dy_km` are
the geodesic lengths of one longitude and one latitude step at the centre of the
bounding box, and `bbox_share` is a ratio of geodesic areas. There is no
kilometres-per-degree constant.

The table has one row per candidate (default version, grid spacing, time
coverage, `covers_bbox`, `covers_period`, `load_model`, `note`), with models that
cover the area and the period and have the finest grid first. A model that
covers the bounding box can still have few ocean cells in a polygon or near the
coast: the check does not look at land. `load_model` says whether
`copernicus_model_name` can open the dataset directly.

## Using a model from a `.zarr` store

A model that is not on Copernicus Marine (for example a regional model run by a
partner institute) can be read from a `.zarr` store, local or remote, by passing
its path as `uri`. The store must hold a temperature `(time, depth, lat, lon)`,
a sea surface height `(time, lat, lon)` and a bathymetry `(lat, lon)` on a regular
lat/lon grid. The names default to the Copernicus ones (`thetao`, `zos`,
`deptho`); use `variable_names` for others:

```python
reference_model = load_model(
    uri="s3://my-bucket/model.zarr",
    remote_options={"anon": False},  # passed to the filesystem
    variable_names={"temp": "TEMP", "elev": "XE", "bathymetry": "H0"},
    tag_log=tag_log,
    time_slice=time_slice,
    bbox=bbox | {"max_depth": tag_log["pressure"].max()},
)
```

If the store has a variable `land` (boolean, or 0/1), the bathymetry is set to NaN
where it is true. The `time` labels are used as they are, so for a daily mean, label it
with the middle of the day (12:00).
