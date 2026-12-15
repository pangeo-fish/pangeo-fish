# River and tide gauges

`pangeo_fish.gauges` lists and downloads in-situ series from public river and tide gauges, in the format that {func}`pangeo_fish.leaf_inputs.station_values_on_leaves` takes. A study does not need a download script of its own:

```python
from pangeo_fish.gauges import fetch_gauges_in_area
from pangeo_fish.leaf_inputs import station_values_on_leaves

area = (
    3.0,
    51.0,
    4.6,
    51.5,
)  # lon_min, lat_min, lon_max, lat_max; or a polygon, GeoJSON mapping or path
found = fetch_gauges_in_area(
    area, "2023-05-01", "2023-06-10", variables=["temperature"], resample="1h"
)  # prints the table of gauges found and asks y/n; confirm=False downloads directly
gauges = found["temperature"]
field = station_values_on_leaves(
    gauges.values, gauges.stations, grid, max_distance_m=2000.0
)
```

The same in two steps, to choose the stations yourself:

```python
from pangeo_fish.gauges import list_gauges, fetch_gauges

table = list_gauges(area, "water_level", period=("2023-05-01", "2023-06-10"))
table = table[~table["station_name"].str.contains("Sluis")]  # the study's choice
gauges = fetch_gauges(table, "2023-05-01", "2023-06-10")
```

## Sources

| key     | service                                                                                                  | temperature         | water level                            |
| ------- | -------------------------------------------------------------------------------------------------------- | ------------------- | -------------------------------------- |
| `"hic"` | Flanders Hydrological Information Centre (waterinfo.be), KiWIS `https://hicws.vlaanderen.be/KiWIS/KiWIS` | parameter type `WT` | parameter type `W` (tidal water level) |
| `"rws"` | Rijkswaterstaat Waterdata (DDL) `https://ddapi20-waterwebservices.rijkswaterstaat.nl`                    | `Grootheid` `T`     | `Grootheid` `WATHTE`                   |

No login is needed. For HIC the processed values (series name `Pv`) are used. For RWS only the measured series (`ProcesType` `meting`) are kept: the service also delivers the astronomical prediction of the water height, and derived series such as daily means, which are skipped. Missing-value codes are dropped. Requests are made one calendar month at a time, spaced by `pause` seconds, and retried with back-off after HTTP 429, 502-504 and network errors. An RWS request whose answer fails in transfer at every attempt (a cut answer, `IncompleteRead`: the service sometimes cuts long answers; also a timeout or a connection error) is asked again as two halves, down to one day; with the network down this repeats the back-off at each level before the error is raised.

`list_gauges` returns the stations inside the area (a polygon with a hole excludes the gauges in the hole; a gauge on the boundary is inside) with `source`, `station_id`, `station_name`, `name` (the unique key `"<source>:<station_id>"`), `lon`, `lat`, `variable`, `series_id`, `unit`, `datum` and the first and last time when the service gives them. HIC gives the coverage of each series; the RWS catalogue does not (`NaT`), so an RWS station may return no data for a period.

`fetch_gauges` returns a `GaugeSeries` whose `values` (time x station name, UTC) and `stations` (`name`, `lon`, `lat`, ...) are the two arguments of `station_values_on_leaves`. Temperatures are in degC and water levels in metres (centimetres and millimetres are converted; an unknown unit is an error). Time stamps are naive UTC. `resample="1h"` averages onto hourly windows labelled by their start.

## Caveats

- **Vertical datum of the water level.** RWS gives it with each series (`Hoedanigheid`, for instance `NAP`), and it is kept in `attrs["datum"]` and in the `datum` column. The HIC service does not state it in the answers that are used (the column says "not stated by the API"): it has to be taken from the HIC documentation by the study. Nothing is converted between datums, and a result that mixes two datums raises a warning. `datum="NAP"` (default) keeps the RWS series given in that datum; `datum=None` keeps all of them.
- **Reference systems of the positions.** RWS positions are ETRS89 longitude and latitude, used as WGS84 (the two differ at the metre level). HIC gives longitude and latitude without naming the system (its native one is Belgian Lambert 72): they are taken as WGS84, which is not confirmed by the service.
- **Several sensors at one station** (RWS temperature at different heights) give one series each, labelled `rws:<code>@<height>` (the reference level is added when it differs too). The `stations` table gives `sensor_height` and `sensor_reference` for every RWS series, single sensors included, as RWS delivers them (`Bemonsteringshoogte`, `Referentievlak`, e.g. `-200` and `WATSGL`; the service states no unit). HIC gives no sensor height (`None`). They fall on the same leaf, where `station_values_on_leaves` takes their mean: select one in the table or the columns if that is not wanted.
- The quality codes are not used, and a gauge in a canal or beside a lock is a gauge like any other.
- **Licences and the choice of stations stay with the study.** The listing shows what the services offer inside the area; check the licence of each source before sharing data, and decide which gauges represent the water the fish can reach.
- Station-to-leaf matching, the interpolation along the water and the maximum distance are those of `station_values_on_leaves`; nothing here computes distances.

## Any other in-situ series

`station_values_on_leaves` knows nothing about where a series comes from. A temperature series from elsewhere, for example the outlet of a power plant if a study has one, goes in the same way: one column of `values` (a `DataFrame` indexed by naive UTC time, columns named like the stations) and one row of `stations` with `name`, `lon` and `lat`:

```python
import pandas as pd

values = pd.concat([gauges.values, plant_temperature.rename("plant_outlet")], axis=1)
stations = pd.concat(
    [
        gauges.stations[["name", "lon", "lat"]],
        pd.DataFrame([{"name": "plant_outlet", "lon": plant_lon, "lat": plant_lat}]),
    ],
    ignore_index=True,
)
field = station_values_on_leaves(values, stations, grid, max_distance_m=2000.0)
```

The position and the series are then the study's to provide and to check. The field is an interpolation along the water of the values at the stations, not a plume model.
