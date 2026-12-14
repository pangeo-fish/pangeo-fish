"""River and tide gauges (in-situ temperature and water level) for the HMM inputs.

Two public sources, no login, listed and downloaded here so that a study does not need its own
download script:

``"hic"``
    Flanders Hydrological Information Centre (HIC, waterinfo.be), KiWIS web service
    ``https://hicws.vlaanderen.be/KiWIS/KiWIS``: water temperature (parameter type ``WT``) and
    tidal water level (``W``), processed values (series name ``Pv``).
``"rws"``
    Rijkswaterstaat Waterdata (DDL, new API) ``https://ddapi20-waterwebservices.rijkswaterstaat.nl``:
    surface-water temperature (``Grootheid`` ``T``) and water height (``WATHTE``), measured series
    only (``ProcesType`` ``meting``).

The chain is :func:`list_gauges` (stations inside a study area) → :func:`fetch_gauges` (values and
stations in the format of :func:`pangeo_fish.leaf_inputs.station_values_on_leaves`) → that
function; :func:`fetch_gauges_in_area` does the first two in one call for a notebook.

What stays with the study: the choice of the stations (filter the table), the period, the
licence check of each source, and whether a station is representative (see the notes of
:func:`fetch_gauges`).

Time stamps are UTC, as naive ``datetime64[ns]`` (the convention of the tag logs).
"""

from __future__ import annotations

import collections
import http.client
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import NamedTuple

import numpy as np
import pandas as pd

HIC_URL = "https://hicws.vlaanderen.be/KiWIS/KiWIS"
RWS_URL = "https://ddapi20-waterwebservices.rijkswaterstaat.nl"
USER_AGENT = "pangeo-fish-gauges/1.0"

SOURCES = ("hic", "rws")
VARIABLES = ("temperature", "water_level")
_CANONICAL_UNIT = {"temperature": "degC", "water_level": "m"}
_HIC_PARAMETER = {"temperature": "WT", "water_level": "W"}
_RWS_QUANTITY = {"temperature": "T", "water_level": "WATHTE"}
_RWS_PROCESS = (
    "meting"  # measured; the water height also comes as "astronomisch" (prediction)
)
_RWS_MISSING = 1e8  # 999999999 is the missing-value code
_HIC_DATUM = "not stated by the API"
_NOT_APPLICABLE = "not applicable"

#: unit symbols of the sources → factor to the canonical unit (degC offsets handled apart)
_TEMPERATURE_UNITS = {"°C": 0.0, "oC": 0.0, "degC": 0.0, "C": 0.0, "K": -273.15}
_LEVEL_UNITS = {"m": 1.0, "cm": 0.01, "mm": 0.001}

COLUMNS = [
    "source",
    "station_id",
    "station_name",
    "name",
    "lon",
    "lat",
    "variable",
    "series_id",
    "unit",
    "datum",
    "first_time",
    "last_time",
]


class GaugeError(RuntimeError):
    """A gauge service failed, or answered something that is not understood."""


class _TransferError(GaugeError):
    """Every attempt of a request failed in transfer (cut answer, connection, timeout)."""


class GaugeDownloadDeclined(GaugeError):
    """The user answered no to the question of :func:`fetch_gauges_in_area`."""


class GaugeSeries(NamedTuple):
    """Result of :func:`fetch_gauges`: ``values`` and ``stations`` go to the leaf inputs.

    ``values`` is a ``DataFrame`` (``time`` x station name) and ``stations`` a ``DataFrame``
    with ``name`` (the columns of ``values``), ``lon`` and ``lat``: exactly the arguments
    ``values`` and ``stations`` of :func:`pangeo_fish.leaf_inputs.station_values_on_leaves`.
    """

    values: pd.DataFrame
    stations: pd.DataFrame


# ------------------------------------------------------------------------------- HTTP layer
def _urlopen(request, timeout):
    """``(status, body bytes)``; an HTTP error status is returned, not raised."""
    try:
        with urllib.request.urlopen(request, timeout=timeout) as answer:
            return answer.status, answer.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


_sleep = time.sleep
_RETRY_STATUS = (429, 502, 503, 504)


class _Client:
    """JSON over HTTP with a pause between requests and retries with back-off.

    HTTP 429 (HIC answers it after bursts), 502-504 and network errors are retried
    ``retries`` times, waiting ``backoff * 2**attempt`` seconds; any other error status is an
    error at once (a KiWIS answer ``{"type": "error"}`` is HTTP 500 and will not change).
    """

    def __init__(self, retries=5, backoff=2.0, pause=0.7, timeout=180):
        self.retries = int(retries)
        self.backoff = float(backoff)
        self.pause = float(pause)
        self.timeout = timeout

    def _send(self, request):
        last, transfer = None, False
        for attempt in range(self.retries + 1):
            _sleep(self.pause)
            try:
                status, body = _urlopen(request, self.timeout)
            except (
                urllib.error.URLError,
                TimeoutError,
                ConnectionError,
                http.client.IncompleteRead,
            ) as error:
                last, transfer = f"{type(error).__name__}: {error}", True
            else:
                if status == 204:
                    return None
                if status == 200:
                    try:
                        return json.loads(body)
                    except ValueError as error:
                        raise GaugeError(
                            f"{request.full_url}: the answer is not JSON"
                        ) from error
                if status not in _RETRY_STATUS:
                    raise GaugeError(
                        f"{request.full_url}: HTTP {status}: "
                        + body[:300].decode("utf-8", "replace")
                    )
                last, transfer = f"HTTP {status}", False
            if attempt < self.retries:
                _sleep(min(self.backoff * 2**attempt, 300.0))
        error = _TransferError if transfer else GaugeError
        raise error(
            f"{request.full_url}: failed after {self.retries + 1} attempts ({last})"
        )

    def get(self, url, params):
        query = urllib.parse.urlencode(params)
        request = urllib.request.Request(
            f"{url}?{query}", headers={"User-Agent": USER_AGENT}
        )
        return self._send(request)

    def post(self, url, body):
        request = urllib.request.Request(
            url,
            data=json.dumps(body).encode(),
            headers={"User-Agent": USER_AGENT, "Content-Type": "application/json"},
            method="POST",
        )
        return self._send(request)


# ----------------------------------------------------------------------------------- helpers
def _utc(time_like):
    """A UTC ``Timestamp``; a naive time is taken as UTC."""
    stamp = pd.Timestamp(time_like)
    return stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")


def _month_chunks(start, end):
    """``[start, end)`` cut at the first day of each month (UTC): ``(chunk_start, chunk_end)``."""
    first, last = _utc(start), _utc(end)
    chunks = []
    while first < last:
        following = min((first + pd.offsets.MonthBegin(1)).normalize(), last)
        chunks.append((first, following))
        first = following
    return chunks


def _area_geometry(area):
    """A shapely geometry from a bbox, a geometry, a GeoJSON mapping or path.

    Bounding boxes are ``(lon_min, lat_min, lon_max, lat_max)``; everything else goes
    through the study-area reader of :mod:`pangeo_fish.leaf_grid`.
    """
    from pangeo_fish.leaf_grid import _read_geometry

    if (
        isinstance(area, (tuple, list, np.ndarray))
        and len(area) == 4
        and all(np.isscalar(x) for x in area)
    ):
        import shapely

        lon_min, lat_min, lon_max, lat_max = (float(x) for x in area)
        if not (lon_min < lon_max and lat_min < lat_max):
            raise ValueError("a bbox is (lon_min, lat_min, lon_max, lat_max)")
        return shapely.box(lon_min, lat_min, lon_max, lat_max)
    return _read_geometry(area)


def _inside(geometry, lon, lat):
    """Points on or inside the geometry (lon/lat degrees, the polygon's longitude convention)."""
    import shapely

    lon = np.asarray(lon, dtype="float64")
    lower = 0.0 if geometry.bounds[2] > 180.0 else -180.0
    # Keep in-range coordinates exact for stations on a polygon boundary.
    wrap = (lon < lower) | (lon > lower + 360.0)
    lon = np.where(wrap, np.mod(lon - lower, 360.0) + lower, lon)
    return shapely.intersects_xy(geometry, lon, np.asarray(lat, dtype="float64"))


def _check_variable(variable):
    if variable not in VARIABLES:
        raise ValueError(f"variable must be one of {VARIABLES}, got {variable!r}")


def _variables(variable):
    names = [variable] if isinstance(variable, str) else list(variable)
    for name in names:
        _check_variable(name)
    return names


def _sources(sources):
    names = [sources] if isinstance(sources, str) else list(sources)
    for name in names:
        if name not in SOURCES:
            raise ValueError(f"sources must be among {SOURCES}, got {name!r}")
    return names


def _to_canonical(values, unit, variable):
    """Values in the canonical unit (degC, m); an unknown unit is an error, never a guess."""
    values = np.asarray(values, dtype="float64")
    if variable == "temperature":
        if unit not in _TEMPERATURE_UNITS:
            raise GaugeError(f"unknown temperature unit {unit!r}")
        return values + _TEMPERATURE_UNITS[unit]
    if unit not in _LEVEL_UNITS:
        raise GaugeError(f"unknown water level unit {unit!r}")
    return values * _LEVEL_UNITS[unit]


def _empty_table():
    return pd.DataFrame({c: pd.Series(dtype=object) for c in COLUMNS})


def _time_or_nat(text):
    return _utc(text) if text else pd.NaT


# --------------------------------------------------------------------------------- listing
def _list_hic(client, variable):
    params = dict(
        service="kisters",
        type="queryServices",
        datasource=0,
        format="json",
        request="getTimeseriesList",
        ts_name="Pv",
        parametertype_name=_HIC_PARAMETER[variable],
        returnfields="station_name,station_no,station_latitude,station_longitude,"
        "ts_id,ts_name,parametertype_name,ts_unitsymbol,coverage",
    )
    answer = client.get(HIC_URL, params)
    if isinstance(answer, dict):
        raise GaugeError(f"HIC station list: {answer}")
    if not answer:
        return []
    header = answer[0]
    rows = []
    for record in answer[1:]:
        row = dict(zip(header, record))
        if row.get("parametertype_name") != _HIC_PARAMETER[variable]:
            continue
        try:
            lon, lat = float(row["station_longitude"]), float(row["station_latitude"])
        except (TypeError, ValueError):
            continue  # no position: cannot be placed on a grid
        if not (np.isfinite(lon) and np.isfinite(lat)):
            continue
        rows.append(
            dict(
                source="hic",
                station_id=row["station_no"],
                station_name=row["station_name"],
                lon=lon,
                lat=lat,
                variable=variable,
                series_id=str(row["ts_id"]),
                unit=row.get("ts_unitsymbol") or "",
                datum=_HIC_DATUM if variable == "water_level" else _NOT_APPLICABLE,
                first_time=_time_or_nat(row.get("from")),
                last_time=_time_or_nat(row.get("to")),
            )
        )
    return rows


def _rws_catalogue(client):
    return client.post(
        RWS_URL + "/METADATASERVICES/OphalenCatalogus",
        {
            "CatalogusFilter": {
                "Compartimenten": True,
                "Grootheden": True,
                "Parameters": False,
            }
        },
    )


def _list_rws(catalogue, variable):
    quantity = _RWS_QUANTITY[variable]
    wanted = {
        a["AquoMetadata_MessageID"]
        for a in catalogue["AquoMetadataLijst"]
        if a["Compartiment"]["Code"] == "OW" and a["Grootheid"]["Code"] == quantity
    }
    linked = {
        link["Locatie_MessageID"]
        for link in catalogue["AquoMetadataLocatieLijst"]
        if link["AquoMetaData_MessageID"] in wanted  # sic: the API spells it so
    }
    rows = []
    for location in catalogue["LocatieLijst"]:
        if location["Locatie_MessageID"] not in linked:
            continue
        if location.get("Lon") is None or location.get("Lat") is None:
            continue
        rows.append(
            dict(
                source="rws",
                station_id=location["Code"],
                station_name=location.get("Naam") or location["Code"],
                lon=float(location["Lon"]),
                lat=float(location["Lat"]),
                variable=variable,
                series_id=quantity,
                unit="",  # given with the data (cm for WATHTE, oC for T)
                datum=(
                    "per series, given with the data (Hoedanigheid)"
                    if variable == "water_level"
                    else _NOT_APPLICABLE
                ),
                first_time=pd.NaT,  # the catalogue gives no coverage
                last_time=pd.NaT,
            )
        )
    return rows


def list_gauges(
    area,
    variable,
    *,
    sources=SOURCES,
    period=None,
    retries=5,
    backoff=2.0,
    pause=0.7,
    timeout=180,
):
    """The gauges inside a study area that measure a variable.

    Parameters
    ----------
    area : tuple, shapely geometry, mapping or path
        ``(lon_min, lat_min, lon_max, lat_max)``, a (Multi)Polygon (holes count: a gauge in a
        hole is outside), a GeoJSON mapping or a GeoJSON file, as the ``study_area`` of
        :func:`pangeo_fish.leaf_grid.build_leaf_set`.  A gauge on the boundary is inside.
    variable : {"temperature", "water_level"} or a list of them
    sources : {"hic", "rws"} or a list of them
        Default: both.
    period : (start, end), optional
        Drop the HIC series whose coverage does not meet ``[start, end)``.  The RWS catalogue
        gives no coverage: those stations stay, and may return no data for the period.

    Returns
    -------
    pandas.DataFrame
        One row per station and variable: ``source``, ``station_id``, ``station_name``, ``name``
        (``"<source>:<station_id>"``, the unique key used by :func:`fetch_gauges`), ``lon``,
        ``lat`` (degrees; see the docs page for the reference systems), ``variable``,
        ``series_id`` (HIC ``ts_id``; RWS ``Grootheid`` code), ``unit`` (as listed by the source;
        empty for RWS, whose unit comes with the data), ``datum`` (vertical datum of a water level,
        as far as the source states it), ``first_time`` and ``last_time`` (UTC, ``NaT`` when the
        source does not say).  Network access is needed.
    """
    geometry = _area_geometry(area)
    names = _variables(variable)
    chosen = _sources(sources)
    client = _Client(retries, backoff, pause, timeout)
    rows = []
    catalogue = None
    for name in names:
        if "hic" in chosen:
            rows += _list_hic(client, name)
        if "rws" in chosen:
            if catalogue is None:
                catalogue = _rws_catalogue(client)
            rows += _list_rws(catalogue, name)
    if not rows:
        return _empty_table()
    table = pd.DataFrame(rows)
    table["name"] = table["source"] + ":" + table["station_id"].astype(str)
    table["first_time"] = pd.to_datetime(table["first_time"], utc=True)
    table["last_time"] = pd.to_datetime(table["last_time"], utc=True)
    table = table[_inside(geometry, table["lon"], table["lat"])]
    if period is not None:
        begin, end = _utc(period[0]), _utc(period[1])
        outside = (table["last_time"] < begin) | (table["first_time"] >= end)
        table = table[~outside]
    table = table.drop_duplicates(["name", "variable"], keep="last")
    return (
        table[COLUMNS]
        .sort_values(["variable", "source", "name"])
        .reset_index(drop=True)
    )


# -------------------------------------------------------------------------------- fetching
def _hic_series(client, row, start, end):
    """``(times UTC, values, unit)`` of one HIC series."""
    times, values = [], []
    for first, last in _month_chunks(start, end):
        answer = client.get(
            HIC_URL,
            dict(
                service="kisters",
                type="queryServices",
                datasource=0,
                format="json",
                request="getTimeseriesValues",
                ts_id=row["series_id"],
                returnfields="Timestamp,Value,Quality Code",
                **{
                    "from": first.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "to": last.strftime("%Y-%m-%dT%H:%M:%SZ"),
                },
            ),
        )
        if isinstance(answer, dict):
            raise GaugeError(f"HIC series {row['series_id']}: {answer}")
        for block in answer or []:
            for stamp, value, *_ in block.get("data", []):
                if value is None:
                    continue
                times.append(stamp)
                values.append(float(value))
    return times, values, row["unit"]


_RWS_SHORTEST_REQUEST = pd.Timedelta("1D")

# Columns of the stations table of fetch_gauges, the same whether a station has data or not.
_FETCHED_COLUMNS = [
    "name",
    "station_name",
    "source",
    "station_id",
    "series_id",
    "lon",
    "lat",
    "variable",
    "unit",
    "source_unit",
    "datum",
    "sensor_height",
    "sensor_reference",
    "first_time",
    "last_time",
    "n",
]


def _rws_answers(client, body_for, start, end):
    """The answers of ``[start, end)`` asked one month at a time.

    A request whose every attempt fails in transfer (the service sometimes cuts long answers,
    ``IncompleteRead``; also a timeout or a connection error) is asked again as two halves,
    down to one day; a shorter one that still fails is an error. With the network down the
    back-off is repeated at each level before the error is raised.
    """
    pending = list(reversed(_month_chunks(start, end)))
    while pending:
        first, last = pending.pop()
        try:
            answer = client.post(
                RWS_URL + "/ONLINEWAARNEMINGENSERVICES/OphalenWaarnemingen",
                body_for(first, last),
            )
        except _TransferError:
            if last - first <= _RWS_SHORTEST_REQUEST:
                raise
            middle = (first + (last - first) / 2).floor("h")
            pending += [(middle, last), (first, middle)]
            continue
        yield answer


def _rws_series(client, row, start, end, process=_RWS_PROCESS):
    """``{key: (times, values)}``; the key holds what tells several series of a station apart.

    The key is ``(datum, unit, sampling height, reference level)`` as RWS gives them.
    """
    found = collections.defaultdict(lambda: ([], []))

    def body_for(first, last):
        return {
            "Locatie": {"Code": row["station_id"]},
            "AquoPlusWaarnemingMetadata": {
                "AquoMetadata": {
                    "Compartiment": {"Code": "OW"},
                    "Grootheid": {"Code": row["series_id"]},
                }
            },
            "Periode": {
                "Begindatumtijd": first.strftime("%Y-%m-%dT%H:%M:%S.000+00:00"),
                "Einddatumtijd": last.strftime("%Y-%m-%dT%H:%M:%S.000+00:00"),
            },
        }

    for answer in _rws_answers(client, body_for, start, end):
        if answer is None:  # HTTP 204: no observations in this interval
            continue
        if not answer.get("Succesvol"):
            raise GaugeError(
                f"RWS station {row['station_id']}: {answer.get('Foutmelding', answer)}"
            )
        for block in answer["WaarnemingenLijst"]:
            meta = block["AquoMetadata"]
            if meta.get("ProcesType") != process:
                continue  # predictions (astronomisch) and the like
            if meta.get("WaardeBewerkingsMethode", {}).get("Code") not in (None, "NVT"):
                continue  # derived series such as daily means
            unit = meta.get("Eenheid", {}).get("Code")
            datum = meta.get("Hoedanigheid", {}).get("Code") or ""
            for measurement in block["MetingenLijst"]:
                value = measurement["Meetwaarde"].get("Waarde_Numeriek")
                if value is None or abs(value) > _RWS_MISSING:
                    continue
                info = measurement.get("WaarnemingMetadata", {})
                key = (
                    datum,
                    unit,
                    info.get("Bemonsteringshoogte"),
                    info.get("Referentievlak"),
                )
                found[key][0].append(measurement["Tijdstip"])
                found[key][1].append(float(value))
    return found


def _suffixes(keys):
    """A label per key made of the key parts that differ between the keys (none if one key)."""
    keys = list(keys)
    if len(keys) < 2:
        return {k: "" for k in keys}
    varying = [i for i in range(len(keys[0])) if len({k[i] for k in keys}) > 1]
    return {k: "@" + "/".join(str(k[i]) for i in varying) for k in keys}


def _as_series(times, values, unit, variable, start, end):
    index = pd.DatetimeIndex(pd.to_datetime(times, utc=True))
    series = pd.Series(_to_canonical(values, unit, variable), index=index)
    series = series[~series.index.duplicated(keep="first")].sort_index()
    series = series[(series.index >= _utc(start)) & (series.index < _utc(end))]
    series.index = (
        series.index.tz_convert("UTC").tz_localize(None).astype("datetime64[ns]")
    )
    return series.rename_axis("time")


def fetch_gauges(
    table,
    start,
    end,
    *,
    datum="NAP",
    resample=None,
    retries=5,
    backoff=2.0,
    pause=0.7,
    timeout=180,
):
    """Download the series of the gauges of a :func:`list_gauges` table.

    The period ``[start, end)`` (naive times are UTC) is requested one calendar month at a
    time; requests are spaced by ``pause`` seconds, and a failed request is retried with
    back-off (HTTP 429, 502-504, network errors).  Missing-value codes and series without a value
    in the period are dropped.  Each series is converted to degC (temperature) or metres
    (water level); an unknown unit is an error.

    Parameters
    ----------
    table : pandas.DataFrame
        From :func:`list_gauges` (or a filtered copy: the choice of stations is the study's), of
        ONE variable.  Needs ``source``, ``station_id``, ``station_name``, ``name``, ``lon``,
        ``lat``, ``variable``, ``series_id``, ``unit``.
    start, end : time-like
    datum : str or None, default: "NAP"
        RWS water level only: keep the series that RWS gives relative to this vertical datum
        (its ``Hoedanigheid`` code); ``None`` keeps all of them, named ``rws:<code>@<datum>``.
    resample : str, optional
        A pandas frequency (``"1h"``): the values are averaged on windows ``[t, t + freq)``
        labelled by their start.  Default: the times of the sources, joined (NaN where a station
        has no value).
    retries, backoff, pause, timeout
        Politeness and robustness of the requests (seconds).

    Returns
    -------
    GaugeSeries
        ``values`` (``time`` x ``name``) and ``stations`` (``name``, ``station_name``, ``source``,
        ``station_id``, ``series_id``, ``lon``, ``lat``, ``variable``, ``unit`` (canonical),
        ``source_unit``, ``datum``, ``sensor_height`` and ``sensor_reference``, ``first_time``,
        ``last_time`` and ``n`` of the values obtained): ``station_values_on_leaves(g.values, g.stations, grid, max_distance_m=...)``
        takes them as they are.  Stations without any value are left out and named in
        ``values.attrs["no_data"]``.  ``attrs`` of both give ``variable``, ``unit`` and
        ``datum`` (name → vertical datum, water level).  Two different datums in one result
        (HIC does not state its datum, RWS gives NAP) raise a ``UserWarning``: the sources are not
        brought to a common datum here.

    Notes
    -----
    * Quality codes are not used; a station may be a canal or a lock side: the study decides.
    * An RWS station with several sensors gives one series per sensor (sampling height and
      reference level are part of the label when they differ).  ``sensor_height`` and
      ``sensor_reference`` give them for every RWS series, single sensors included, as RWS
      delivers them (``Bemonsteringshoogte``, ``Referentievlak``; the service states no unit);
      ``None`` for HIC, which gives no sensor height.
    * A month request whose answer is cut in transfer every time (or that times out, or fails
      to connect) is asked again as two halves, down to one day (RWS); with the network down
      the back-off is repeated at each level before the error is raised.
    * Several series at one place share a leaf and are averaged by
      ``station_values_on_leaves``: filter the table or the columns first.
    * Licences of the sources are the study's to check.
    """
    table = pd.DataFrame(table)
    needed = {
        "source",
        "station_id",
        "name",
        "lon",
        "lat",
        "variable",
        "series_id",
        "unit",
    }
    missing = needed - set(table.columns)
    if missing:
        raise ValueError(f"the station table lacks the columns {sorted(missing)}")
    variables = list(table["variable"].unique())
    if len(variables) != 1:
        raise ValueError(
            f"fetch_gauges takes the stations of one variable; filter the table, got {variables}"
        )
    variable = variables[0]
    _check_variable(variable)
    if _utc(start) >= _utc(end):
        raise ValueError("start must be before end")
    if table["name"].duplicated().any():
        raise ValueError("the station names (column 'name') must be unique")
    client = _Client(retries, backoff, pause, timeout)
    series, rows, absent = {}, [], []
    for row in table.to_dict("records"):
        # items: (label, Series, source_unit, datum, sensor height, sensor reference)
        found = []
        if row["source"] == "hic":
            times, values, unit = _hic_series(client, row, start, end)
            if values:
                found.append(
                    (
                        row["name"],
                        _as_series(times, values, unit, variable, start, end),
                        unit,
                        (
                            row.get("datum", _HIC_DATUM)
                            if variable == "water_level"
                            else _NOT_APPLICABLE
                        ),
                        None,  # KiWIS gives no sensor height
                        None,
                    )
                )
        elif row["source"] == "rws":
            groups = _rws_series(client, row, start, end)
            if variable == "water_level" and datum is not None:
                groups = {k: v for k, v in groups.items() if k[0] == datum}
            suffix = _suffixes(groups)
            for key, (times, values) in groups.items():
                found.append(
                    (
                        row["name"] + suffix[key],
                        _as_series(times, values, key[1], variable, start, end),
                        key[1],
                        (
                            key[0] or "not stated"
                            if variable == "water_level"
                            else _NOT_APPLICABLE
                        ),
                        key[2],
                        key[3],
                    )
                )
        else:
            raise ValueError(f"unknown source {row['source']!r}")
        found = [f for f in found if len(f[1])]
        if not found:
            absent.append(row["name"])
        for label, one, source_unit, level_datum, height, reference in found:
            series[label] = one
            rows.append(
                {
                    "name": label,
                    "station_name": row.get("station_name", row["station_id"]),
                    "source": row["source"],
                    "station_id": row["station_id"],
                    "series_id": row["series_id"],
                    "lon": float(row["lon"]),
                    "lat": float(row["lat"]),
                    "variable": variable,
                    "unit": _CANONICAL_UNIT[variable],
                    "source_unit": source_unit,
                    "datum": level_datum,
                    "sensor_height": height,
                    "sensor_reference": reference,
                    "first_time": one.index.min(),
                    "last_time": one.index.max(),
                    "n": len(one),
                }
            )
    stations = pd.DataFrame(rows, columns=_FETCHED_COLUMNS)
    if rows:
        values = pd.concat(series, axis=1).sort_index()
        values.columns.name = None
        if resample is not None:
            values = values.resample(resample, label="left", closed="left").mean()
        values.index.name = "time"
    else:
        values = pd.DataFrame(index=pd.DatetimeIndex([], name="time"))
        stations = pd.DataFrame(columns=_FETCHED_COLUMNS)
    datums = dict(zip(stations["name"], stations["datum"])) if rows else {}
    if variable == "water_level" and len(set(datums.values())) > 1:
        import warnings

        warnings.warn(
            "water levels in different vertical datums, not brought to a common one: "
            + ", ".join(
                f"{d}: {n}" for d, n in sorted((v, k) for k, v in datums.items())
            ),
            UserWarning,
            stacklevel=2,
        )
    attrs = {
        "variable": variable,
        "unit": _CANONICAL_UNIT[variable],
        "datum": datums,
        "no_data": absent,
        "start": str(_utc(start)),
        "end": str(_utc(end)),
    }
    values.attrs.update(attrs)
    stations.attrs.update(attrs)
    return GaugeSeries(values, stations)


# ------------------------------------------------------------------------------- notebooks
def fetch_gauges_in_area(
    area,
    start,
    end,
    *,
    variables=("temperature",),
    sources=SOURCES,
    confirm=True,
    resample=None,
    **options,
):
    """All the gauges inside a study area, listed and downloaded: "use the river data".

    With ``confirm=True`` the table of what was found is printed and ``y`` / ``n`` is asked
    before anything is downloaded (``n`` raises :class:`GaugeDownloadDeclined`);
    ``confirm=False`` downloads directly.  The licence of the sources and whether every gauge
    fits the study remain the study's to judge: look at the table.

    Returns
    -------
    dict
        ``{variable: GaugeSeries}``; ``options`` (``datum``, ``retries``, ``pause``...) go to
        :func:`fetch_gauges`.
    """
    names = _variables(variables)
    net = {
        k: options[k]
        for k in ("retries", "backoff", "pause", "timeout")
        if k in options
    }
    table = list_gauges(area, names, sources=sources, period=(start, end), **net)
    if confirm:
        shown = ["variable", "source", "name", "station_name", "lon", "lat"]
        shown += ["first_time", "last_time"]
        print(f"{len(table)} gauges inside the area, {_utc(start)} to {_utc(end)}:")
        print(table[shown].to_string(index=False))
        if input("Download these series? [y/n] ").strip().lower() not in ("y", "yes"):
            raise GaugeDownloadDeclined("download declined")
    return {
        name: fetch_gauges(
            table[table["variable"] == name], start, end, resample=resample, **options
        )
        for name in names
        if (table["variable"] == name).any()
    }


__all__ = [
    "GaugeDownloadDeclined",
    "GaugeError",
    "GaugeSeries",
    "fetch_gauges",
    "fetch_gauges_in_area",
    "list_gauges",
]
