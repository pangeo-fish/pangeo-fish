"""River and tide gauges (``pangeo_fish.gauges``).

No network: the HTTP layer (``gauges._urlopen``) is replaced by a small server that answers
with handwritten payloads of the shapes the two services return (HIC KiWIS and the
Rijkswaterstaat DDL), and ``gauges._sleep`` does not wait.
"""

import http.client
import json
import urllib.error
import urllib.parse

import numpy as np
import pandas as pd
import pytest
import shapely

from pangeo_fish import gauges
from pangeo_fish import leaf_inputs as li
from pangeo_fish.leaf_grid import build_leaf_set
from pangeo_fish.mixed import read_leaf_set
from pangeo_fish.tests.test_leaf_grid import (
    LAKE,
    OPTIONS,
    RELEASE,
    RIVER,
    SEA,
    depth_values,
)
from pangeo_fish.tests.test_leaf_inputs import field_on, river_leaves

HIC_HEADER = [
    "station_name",
    "station_no",
    "station_id",
    "station_latitude",
    "station_longitude",
    "ts_id",
    "ts_name",
    "parametertype_name",
    "ts_unitsymbol",
    "ts_spacing",
    "from",
    "to",
]


def hic_row(name, no, lat, lon, ts_id, kind="WT", unit="°C", start=None, stop=None):
    return [
        name,
        no,
        "0",
        str(lat),
        str(lon),
        ts_id,
        "Pv",
        kind,
        unit,
        "",
        start or "2010-03-23T13:55:00.000+01:00",
        stop or "2026-12-05T05:00:00.000+01:00",
    ]


def rws_catalogue(stations):
    """``stations``: (id, code, name, lon, lat, {"T", "WATHTE"} offered)."""
    return {
        "Succesvol": True,
        "AquoMetadataLijst": [
            {
                "AquoMetadata_MessageID": 128,
                "Compartiment": {"Code": "LT"},
                "Grootheid": {"Code": "T"},
            },
            {
                "AquoMetadata_MessageID": 129,
                "Compartiment": {"Code": "OW"},
                "Grootheid": {"Code": "T"},
            },
            {
                "AquoMetadata_MessageID": 153,
                "Compartiment": {"Code": "OW"},
                "Grootheid": {"Code": "WATHTE"},
            },
        ],
        "AquoMetadataLocatieLijst": [
            {
                "AquoMetaData_MessageID": {"T": 129, "WATHTE": 153}[g],
                "Locatie_MessageID": i,
            }
            for i, _, _, _, _, offered in stations
            for g in offered
        ],
        "LocatieLijst": [
            {
                "Locatie_MessageID": i,
                "Code": code,
                "Coordinatenstelsel": "ETRS89",
                "Lat": lat,
                "Lon": lon,
                "Naam": name,
                "Omschrijving": name,
            }
            for i, code, name, lon, lat, _ in stations
        ],
    }


def rws_block(process, unit, datum, points, method="NVT"):
    """One ``WaarnemingenLijst`` entry; points: (Tijdstip, value, height, reference)."""
    return {
        "AquoMetadata": {
            "Eenheid": {"Code": unit},
            "Hoedanigheid": {"Code": datum},
            "ProcesType": process,
            "WaardeBewerkingsMethode": {"Code": method},
        },
        "MetingenLijst": [
            {
                "Meetwaarde": {"Waarde_Numeriek": value},
                "Tijdstip": stamp,
                "WaarnemingMetadata": {
                    "Bemonsteringshoogte": height,
                    "Referentievlak": ref,
                },
            }
            for stamp, value, height, ref in points
        ],
    }


class Server:
    """Stands in for ``gauges._urlopen``; records what was asked."""

    def __init__(self, hic_list=(), hic_values=None, catalogue=None, rws_blocks=None):
        self.hic_list = [HIC_HEADER, *hic_list]
        self.hic_values = hic_values or {}  # ts_id -> [(iso time, value)]
        self.catalogue = catalogue
        self.rws_blocks = rws_blocks or {}  # (code, grootheid) -> [block]
        self.hic_requests = []
        self.rws_requests = []
        self.catalogue_requests = 0

    def __call__(self, request, timeout):
        url = request.full_url
        if url.startswith(gauges.HIC_URL):
            q = {
                k: v[0] for k, v in urllib.parse.parse_qs(url.split("?", 1)[1]).items()
            }
            if q["request"] == "getTimeseriesList":
                return 200, json.dumps(self.hic_list).encode()
            self.hic_requests.append(q)
            if q["ts_id"] not in self.hic_values:
                err = {"type": "error", "code": "InvalidParameterValue"}
                return 500, json.dumps(err).encode()
            lo = pd.Timestamp(q["from"])
            hi = pd.Timestamp(q["to"])
            data = [
                [t, v, 100]
                for t, v in self.hic_values[q["ts_id"]]
                if lo <= pd.Timestamp(t) <= hi  # KiWIS bounds are inclusive
            ]
            body = [{"ts_id": q["ts_id"], "rows": str(len(data)), "data": data}]
            return 200, json.dumps(body).encode()
        body = json.loads(request.data)
        if url.endswith("OphalenCatalogus"):
            self.catalogue_requests += 1
            return 200, json.dumps(self.catalogue).encode()
        self.rws_requests.append(body)
        key = (
            body["Locatie"]["Code"],
            body["AquoPlusWaarnemingMetadata"]["AquoMetadata"]["Grootheid"]["Code"],
        )
        lo = pd.Timestamp(body["Periode"]["Begindatumtijd"])
        hi = pd.Timestamp(body["Periode"]["Einddatumtijd"])
        blocks = []
        for block in self.rws_blocks.get(key, []):
            kept = [
                m
                for m in block["MetingenLijst"]
                if lo <= pd.Timestamp(m["Tijdstip"]) < hi
            ]
            if kept:
                blocks.append({**block, "MetingenLijst": kept})
        if not blocks:
            return 204, b""
        return (
            200,
            json.dumps({"Succesvol": True, "WaarnemingenLijst": blocks}).encode(),
        )


@pytest.fixture
def sleeps(monkeypatch):
    waited = []
    monkeypatch.setattr(gauges, "_sleep", waited.append)
    return waited


def serve(monkeypatch, server):
    monkeypatch.setattr(gauges, "_urlopen", server)
    return server


def hourly(first, count, value, tz="+01:00"):
    times = pd.date_range(first, periods=count, freq="1h")
    return [
        (t.strftime("%Y-%m-%dT%H:%M:%S.000") + tz, value(i))
        for i, t in enumerate(times)
    ]


# ------------------------------------------------------------------------ chunks and units
def test_month_chunks_edges():
    f = gauges._month_chunks
    cut = lambda start, end: [(str(a), str(b)) for a, b in f(start, end)]  # noqa: E731
    # inside one month: one chunk
    assert cut("2023-05-03", "2023-05-09") == [
        ("2023-05-03 00:00:00+00:00", "2023-05-09 00:00:00+00:00")
    ]
    # cut at the first of the month, the end is exclusive: no empty chunk
    assert cut("2023-05-31 12:00", "2023-07-01") == [
        ("2023-05-31 12:00:00+00:00", "2023-06-01 00:00:00+00:00"),
        ("2023-06-01 00:00:00+00:00", "2023-07-01 00:00:00+00:00"),
    ]
    # starting exactly on a first of the month, across a year boundary and a leap February
    got = f("2023-12-01", "2024-03-01")
    assert [str(a)[:10] for a, _ in got] == ["2023-12-01", "2024-01-01", "2024-02-01"]
    assert (got[-1][1] - got[-1][0]).days == 29
    assert f("2023-05-03", "2023-05-03") == []
    # a time with an offset is taken in UTC
    assert (
        str(f("2023-05-01T01:00:00+02:00", "2023-05-02")[0][0])
        == "2023-04-30 23:00:00+00:00"
    )


def test_unit_conversion():
    np.testing.assert_allclose(
        gauges._to_canonical([57, -10], "cm", "water_level"), [0.57, -0.1]
    )
    np.testing.assert_allclose(gauges._to_canonical([1500], "mm", "water_level"), [1.5])
    np.testing.assert_allclose(gauges._to_canonical([3.0], "m", "water_level"), [3.0])
    np.testing.assert_allclose(
        gauges._to_canonical([11.5], "oC", "temperature"), [11.5]
    )
    np.testing.assert_allclose(
        gauges._to_canonical([283.15], "K", "temperature"), [10.0]
    )
    with pytest.raises(gauges.GaugeError, match="unit"):
        gauges._to_canonical([1.0], "ft", "water_level")


# ------------------------------------------------------------------------------- listing
STATIONS = [
    hic_row("In/River", "h-in", 51.25, 3.4, "1"),
    hic_row("Out/River", "h-out", 51.25, 3.9, "2"),
    hic_row("Hole/Lake", "h-hole", 51.34, 3.345, "3"),
    hic_row(
        "Old/River", "h-old", 51.25, 3.3, "4", stop="2015-01-01T00:00:00.000+01:00"
    ),
    hic_row("Level/River", "h-w", 51.25, 3.4, "5", kind="W", unit="m"),
    hic_row("NoPos/River", "h-nopos", "", "", "6"),
]
CATALOGUE = rws_catalogue(
    [
        (1, "rin", "RWS in", 3.3, 51.251, {"T", "WATHTE"}),
        (2, "rout", "RWS out", 5.0, 52.0, {"T", "WATHTE"}),
        (3, "rlevel", "RWS level only", 3.31, 51.25, {"WATHTE"}),
    ]
)
BOX = (3.2, 51.2, 3.5, 51.4)


def test_list_bbox_variable_and_source(monkeypatch, sleeps):
    server = serve(monkeypatch, Server(STATIONS, catalogue=CATALOGUE))
    both = gauges.list_gauges(BOX, "temperature")
    assert list(both.columns) == gauges.COLUMNS
    assert set(both["name"]) == {"hic:h-in", "hic:h-hole", "hic:h-old", "rws:rin"}
    hic = both[both["source"] == "hic"].set_index("name")
    assert hic.loc["hic:h-in", ["lon", "lat", "series_id", "unit"]].tolist() == [
        3.4,
        51.25,
        "1",
        "°C",
    ]
    assert hic.loc["hic:h-in", "first_time"] == pd.Timestamp("2010-03-23T12:55:00Z")
    rws = both[both["source"] == "rws"].iloc[0]
    assert rws["series_id"] == "T" and pd.isna(rws["first_time"])
    # one variable, one source
    level = gauges.list_gauges(BOX, "water_level", sources="rws")
    assert set(level["name"]) == {"rws:rin", "rws:rlevel"}
    assert (level["datum"] == "per series, given with the data (Hoedanigheid)").all()
    hic_level = gauges.list_gauges(BOX, "water_level", sources=["hic"])
    assert list(hic_level["name"]) == ["hic:h-w"]
    assert hic_level["datum"].iloc[0] == "not stated by the API"
    assert (
        server.catalogue_requests == 2
    )  # one per call with rws, none for the HIC-only call
    # a list of variables downloads the RWS catalogue once
    server.catalogue_requests = 0
    many = gauges.list_gauges(BOX, ["temperature", "water_level"])
    assert server.catalogue_requests == 1
    assert set(many["variable"]) == {"temperature", "water_level"}


def test_list_polygon_with_a_hole_and_geojson(monkeypatch, sleeps, tmp_path):
    serve(monkeypatch, Server(STATIONS, catalogue=CATALOGUE))
    outer = shapely.box(3.2, 51.2, 3.5, 51.4)
    hole = shapely.box(3.33, 51.33, 3.36, 51.35)
    donut = outer.difference(hole)
    got = gauges.list_gauges(donut, "temperature", sources="hic")
    assert set(got["name"]) == {"hic:h-in", "hic:h-old"}  # h-hole is in the hole
    filled = gauges.list_gauges(outer, "temperature", sources="hic")
    assert "hic:h-hole" in set(filled["name"])
    mapping = shapely.geometry.mapping(donut)
    assert set(
        gauges.list_gauges(mapping, "temperature", sources="hic")["name"]
    ) == set(got["name"])
    path = tmp_path / "area.geojson"
    path.write_text(
        json.dumps({"type": "Feature", "geometry": mapping, "properties": {}})
    )
    assert set(
        gauges.list_gauges(str(path), "temperature", sources="hic")["name"]
    ) == set(got["name"])
    # a station on the boundary is inside
    edge = gauges.list_gauges((3.4, 51.2, 3.5, 51.3), "temperature", sources="hic")
    assert "hic:h-in" in set(edge["name"])
    east_edge = gauges.list_gauges((3.2, 51.2, 3.4, 51.3), "temperature", sources="hic")
    assert "hic:h-in" in set(east_edge["name"])
    with pytest.raises(ValueError, match="bbox"):
        gauges.list_gauges((3.5, 51.2, 3.2, 51.3), "temperature")
    with pytest.raises(ValueError, match="variable"):
        gauges.list_gauges(BOX, "salinity")
    with pytest.raises(ValueError, match="sources"):
        gauges.list_gauges(BOX, "temperature", sources="noaa")


def test_list_period_and_empty(monkeypatch, sleeps):
    serve(monkeypatch, Server(STATIONS, catalogue=CATALOGUE))
    got = gauges.list_gauges(BOX, "temperature", period=("2023-05-01", "2023-06-01"))
    assert "hic:h-old" not in set(got["name"])  # ended in 2015
    assert "rws:rin" in set(got["name"])  # no coverage known: kept
    rws_only = gauges.list_gauges(
        BOX, "temperature", sources="rws", period=("2023-05-01", "2023-06-01")
    )
    assert list(rws_only["name"]) == ["rws:rin"]
    assert pd.isna(rws_only.loc[0, "last_time"])
    none = gauges.list_gauges((10, 10, 11, 11), "temperature")
    assert none.empty and list(none.columns) == gauges.COLUMNS


# ------------------------------------------------------------------------------- fetching
def test_hic_chunks_dedupe_units_and_period(monkeypatch, sleeps):
    # hourly values in centimetres (the unit in the listing), 2023-05-30 to 2023-06-02 UTC
    rows = [hic_row("In/River", "h-in", 51.25, 3.4, "5", kind="W", unit="cm")]
    values = hourly("2023-05-30 00:00", 72, lambda i: 100.0 + i, tz="+00:00")
    values[13] = (values[13][0], None)  # a missing value
    server = serve(monkeypatch, Server(rows, hic_values={"5": values}))
    table = gauges.list_gauges(BOX, "water_level", sources="hic")
    got = gauges.fetch_gauges(table, "2023-05-30T12:00", "2023-06-02")
    series = got.values["hic:h-in"]
    # one request per calendar month, the end is exclusive, no duplicate at the cut
    assert [(q["from"], q["to"]) for q in server.hic_requests] == [
        ("2023-05-30T12:00:00Z", "2023-06-01T00:00:00Z"),
        ("2023-06-01T00:00:00Z", "2023-06-02T00:00:00Z"),
    ]
    assert series.index.is_unique and series.index.is_monotonic_increasing
    assert series.index[0] == pd.Timestamp("2023-05-30 12:00")
    assert series.index[-1] == pd.Timestamp("2023-06-01 23:00")
    assert series.index.dtype == np.dtype("datetime64[ns]")
    assert series.index.name == "time"
    # centimetres became metres, offsets became UTC
    np.testing.assert_allclose(series.iloc[0], 1.12)
    assert len(series) == 59
    st = got.stations.iloc[0]
    assert (st["unit"], st["source_unit"], st["n"]) == ("m", "cm", 59)
    assert got.values.attrs["unit"] == "m"
    assert got.values.attrs["datum"] == {"hic:h-in": "not stated by the API"}
    assert got.stations.attrs["variable"] == "water_level"


def test_hic_local_time_offset_and_resample(monkeypatch, sleeps):
    rows = [hic_row("In/River", "h-in", 51.25, 3.4, "1")]
    # 10 min values with a summer-time offset: 02:00+02:00 is 00:00 UTC
    stamps = pd.date_range("2023-05-01 02:00", periods=12, freq="10min")
    values = [
        (t.strftime("%Y-%m-%dT%H:%M:%S.000+02:00"), 10.0 + i)
        for i, t in enumerate(stamps)
    ]
    serve(monkeypatch, Server(rows, hic_values={"1": values}))
    table = gauges.list_gauges(BOX, "temperature", sources="hic")
    raw = gauges.fetch_gauges(table, "2023-05-01", "2023-05-02").values
    assert raw.index[0] == pd.Timestamp("2023-05-01 00:00")
    hourly_ = gauges.fetch_gauges(
        table, "2023-05-01", "2023-05-02", resample="1h"
    ).values
    assert list(hourly_.index) == [
        pd.Timestamp("2023-05-01 00:00"),
        pd.Timestamp("2023-05-01 01:00"),
    ]
    np.testing.assert_allclose(hourly_["hic:h-in"], [12.5, 18.5])


def test_rws_keeps_measured_series_and_the_datum(monkeypatch, sleeps):
    water = {
        ("rin", "WATHTE"): [
            # prediction, not a measurement: never used
            rws_block(
                "astronomisch",
                "cm",
                "NAP",
                [("2023-05-01T01:00:00.000+01:00", 57.0, "-999999999", "NVT")],
            ),
            rws_block(
                "meting",
                "cm",
                "NAP",
                [
                    ("2023-05-01T01:00:00.000+01:00", 120.0, "-999999999", "NVT"),
                    ("2023-05-01T01:10:00.000+01:00", 999999999.0, "-999999999", "NVT"),
                    ("2023-05-01T01:20:00.000+01:00", 140.0, "-999999999", "NVT"),
                ],
            ),
            # a daily mean: derived, skipped
            rws_block(
                "meting",
                "cm",
                "NAP",
                [("2023-05-01T01:00:00.000+01:00", 1.0, "-1", "NVT")],
                method="DAGGEM",
            ),
            rws_block(
                "meting",
                "cm",
                "MSL",
                [("2023-05-01T01:00:00.000+01:00", 200.0, "-999999999", "NVT")],
            ),
        ]
    }
    server = serve(monkeypatch, Server(catalogue=CATALOGUE, rws_blocks=water))
    table = gauges.list_gauges(BOX, "water_level", sources="rws")
    table = table[table["name"] == "rws:rin"]
    got = gauges.fetch_gauges(table, "2023-05-01", "2023-05-02")
    col = got.values["rws:rin"].dropna()
    assert list(col.index) == [
        pd.Timestamp("2023-05-01 00:00"),
        pd.Timestamp("2023-05-01 00:20"),
    ]
    np.testing.assert_allclose(col.to_numpy(), [1.2, 1.4])  # cm -> m, sentinel dropped
    assert got.values.attrs["datum"] == {"rws:rin": "NAP"}
    assert got.stations["source_unit"].iloc[0] == "cm"
    body = server.rws_requests[0]
    assert body["Periode"]["Begindatumtijd"] == "2023-05-01T00:00:00.000+00:00"
    assert (
        body["AquoPlusWaarnemingMetadata"]["AquoMetadata"]["Grootheid"]["Code"]
        == "WATHTE"
    )
    # every datum, labelled; mixing datums warns
    with pytest.warns(UserWarning, match="datum"):
        both = gauges.fetch_gauges(table, "2023-05-01", "2023-05-02", datum=None)
    assert set(both.values.columns) == {"rws:rin@NAP", "rws:rin@MSL"}
    assert both.values.attrs["datum"] == {"rws:rin@NAP": "NAP", "rws:rin@MSL": "MSL"}
    # a datum nobody has: the station is reported, not invented
    none = gauges.fetch_gauges(table, "2023-05-01", "2023-05-02", datum="TAW")
    assert none.values.empty and none.values.attrs["no_data"] == ["rws:rin"]


def test_rws_temperature_sensors_204_and_month_requests(monkeypatch, sleeps):
    pts = lambda h, v: [  # noqa: E731
        ("2023-05-31T23:00:00.000+01:00", v, h, "NAP"),
        ("2023-06-01T05:00:00.000+01:00", v + 1, h, "NAP"),
    ]
    blocks = {
        ("rin", "T"): [
            rws_block("meting", "oC", "NVT", pts("-330", 11.0) + pts("-100", 12.0))
        ]
    }
    server = serve(monkeypatch, Server(catalogue=CATALOGUE, rws_blocks=blocks))
    table = gauges.list_gauges(BOX, "temperature", sources="rws")
    got = gauges.fetch_gauges(table, "2023-05-31", "2023-06-02")
    # two sensors at the station: both kept, the height tells them apart
    assert set(got.values.columns) == {"rws:rin@-330", "rws:rin@-100"}
    assert got.values["rws:rin@-330"].dropna().tolist() == [11.0, 12.0]
    assert got.values.attrs["datum"] == {k: "not applicable" for k in got.values}
    # a month without data is an HTTP 204, not an error
    assert len(server.rws_requests) == 2
    empty = gauges.fetch_gauges(table, "2024-01-01", "2024-01-05")
    assert (
        empty.values.empty
        and empty.stations.empty
        and empty.values.attrs["no_data"] == ["rws:rin"]
    )
    # the empty table has the columns of a filled one
    assert list(empty.stations.columns) == list(got.stations.columns)


def test_rws_unsuccessful_response_is_not_empty_data(monkeypatch, sleeps):
    serve(monkeypatch, Server(catalogue=CATALOGUE))
    table = gauges.list_gauges(BOX, "temperature", sources="rws")

    def fail(request, timeout):
        return 200, b'{"Succesvol": false, "Foutmelding": "server error"}'

    monkeypatch.setattr(gauges, "_urlopen", fail)
    with pytest.raises(gauges.GaugeError, match="rin.*server error"):
        gauges.fetch_gauges(table, "2023-05-01", "2023-05-02")


def test_fetch_validates_its_input(monkeypatch, sleeps):
    serve(monkeypatch, Server(STATIONS, catalogue=CATALOGUE))
    both = gauges.list_gauges(BOX, ["temperature", "water_level"])
    with pytest.raises(ValueError, match="one variable"):
        gauges.fetch_gauges(both, "2023-05-01", "2023-05-02")
    one = both[both["variable"] == "temperature"]
    with pytest.raises(ValueError, match="before"):
        gauges.fetch_gauges(one, "2023-05-02", "2023-05-01")
    with pytest.raises(ValueError, match="columns"):
        gauges.fetch_gauges(one[["name", "lon", "lat"]], "2023-05-01", "2023-05-02")
    with pytest.raises(ValueError, match="unique"):
        gauges.fetch_gauges(pd.concat([one, one]), "2023-05-01", "2023-05-02")


def test_unknown_unit_is_an_error(monkeypatch, sleeps):
    rows = [hic_row("In/River", "h-in", 51.25, 3.4, "1", unit="degF")]
    serve(
        monkeypatch,
        Server(rows, hic_values={"1": hourly("2023-05-01", 3, lambda i: 50.0)}),
    )
    table = gauges.list_gauges(BOX, "temperature", sources="hic")
    with pytest.raises(gauges.GaugeError, match="unit"):
        gauges.fetch_gauges(table, "2023-05-01", "2023-05-02")


# --------------------------------------------------------------------------------- retries
def flaky(monkeypatch, answers):
    calls = []

    def fake(request, timeout):
        calls.append(request.full_url)
        answer = answers[min(len(calls), len(answers)) - 1]
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(gauges, "_urlopen", fake)
    return calls


OK = (200, b'[["a"]]')


def test_retries_back_off_then_succeed(monkeypatch):
    waited = []
    monkeypatch.setattr(gauges, "_sleep", waited.append)
    calls = flaky(
        monkeypatch,
        [(429, b"slow down"), urllib.error.URLError("reset"), (503, b""), OK],
    )
    client = gauges._Client(retries=5, backoff=2.0, pause=0.5)
    assert client.get(gauges.HIC_URL, {"a": 1}) == [["a"]]
    assert len(calls) == 4
    assert [w for w in waited if w != 0.5] == [2.0, 4.0, 8.0]  # doubling back-off
    assert waited.count(0.5) == 4  # a pause before every request


def test_retries_incomplete_download(monkeypatch, sleeps):
    attempts = iter([http.client.IncompleteRead(b'{"partial":'), b"[]"])

    def urlopen(request, timeout):
        result = next(attempts)
        if isinstance(result, http.client.IncompleteRead):
            raise result
        return 200, result

    monkeypatch.setattr(gauges, "_urlopen", urlopen)
    assert gauges._Client(retries=1).get(gauges.HIC_URL, {}) == []


def test_retries_give_up_and_errors_are_not_retried(monkeypatch, sleeps):
    calls = flaky(monkeypatch, [(429, b"")])
    with pytest.raises(gauges.GaugeError, match="3 attempts"):
        gauges._Client(retries=2, backoff=1.0, pause=0).get(gauges.HIC_URL, {})
    assert len(calls) == 3
    calls = flaky(
        monkeypatch, [(500, b'{"type": "error", "code": "InvalidParameterValue"}')]
    )
    with pytest.raises(gauges.GaugeError, match="InvalidParameterValue"):
        gauges._Client(retries=5, backoff=1.0, pause=0).get(gauges.HIC_URL, {})
    assert len(calls) == 1
    flaky(monkeypatch, [TimeoutError("slow")])
    with pytest.raises(gauges.GaugeError, match="TimeoutError"):
        gauges._Client(retries=1, backoff=0.1, pause=0).post(gauges.RWS_URL, {})
    flaky(monkeypatch, [(200, b"<html>")])
    with pytest.raises(gauges.GaugeError, match="not JSON"):
        gauges._Client(retries=0, pause=0).get(gauges.HIC_URL, {})


def test_a_kiwis_error_answer_stops_the_fetch(monkeypatch, sleeps):
    rows = [hic_row("In/River", "h-in", 51.25, 3.4, "1")]
    serve(
        monkeypatch, Server(rows, hic_values={})
    )  # unknown ts_id: HTTP 500 error JSON
    table = gauges.list_gauges(BOX, "temperature", sources="hic")
    with pytest.raises(gauges.GaugeError, match="HTTP 500"):
        gauges.fetch_gauges(table, "2023-05-01", "2023-05-02")


# ------------------------------------------------------------------ into the leaf inputs
@pytest.fixture(scope="module")
def grid():
    depth = field_on(13, depth_values)
    return build_leaf_set(
        depth=depth, polygons=[SEA, RIVER, LAKE], keep_component_at=RELEASE, **OPTIONS
    )


@pytest.fixture(scope="module")
def leaves(grid):
    return read_leaf_set(grid)


def test_fetched_gauges_go_into_station_values_on_leaves(
    monkeypatch, sleeps, grid, leaves
):
    idx = np.flatnonzero(river_leaves(leaves))
    river = idx[np.argsort(leaves.lon[idx])]
    at = [river[2], river[len(river) // 2], river[-3]]
    lon, lat = leaves.lon[at], leaves.lat[at]
    rows = [
        hic_row("West/River", "h-w", lat[0], lon[0], "1"),
        hic_row("East/River", "h-e", lat[2], lon[2], "2"),
    ]
    stamps = [
        t.strftime("%Y-%m-%dT%H:%M:%S.000+00:00")
        for t in pd.date_range("2023-05-01", periods=4, freq="1h")
    ]
    hic_values = {
        "1": [(t, 4.0 + i) for i, t in enumerate(stamps)],
        "2": [(t, 10.0 + i) for i, t in enumerate(stamps)],
    }
    catalogue = rws_catalogue([(1, "mid", "Middle", lon[1], lat[1], {"T"})])
    mid = rws_block(
        "meting",
        "oC",
        "NVT",
        [(t, 7.0 + i, "-100", "NAP") for i, t in enumerate(stamps)],
    )
    serve(
        monkeypatch,
        Server(
            rows,
            hic_values=hic_values,
            catalogue=catalogue,
            rws_blocks={("mid", "T"): [mid]},
        ),
    )
    area = (
        float(lon.min()) - 0.01,
        float(lat.min()) - 0.01,
        float(lon.max()) + 0.01,
        float(lat.max()) + 0.01,
    )
    got = gauges.fetch_gauges_in_area(
        area, "2023-05-01", "2023-05-01T04:00", confirm=False, pause=0
    )["temperature"]
    assert list(got.stations["name"]) == list(got.values.columns)
    out = li.station_values_on_leaves(
        got.values, got.stations, grid, max_distance_m=1.0
    )
    assert out.dims == ("time", "cells") and out.sizes["time"] == 4
    assert sorted(out.attrs["stations_used"]) == sorted(got.values.columns)
    assert out.attrs["stations_dropped"] == []
    for step in range(4):
        np.testing.assert_allclose(out.values[step, at[0]], 4.0 + step, atol=1e-6)
        np.testing.assert_allclose(out.values[step, at[1]], 7.0 + step, atol=1e-6)
        np.testing.assert_allclose(out.values[step, at[2]], 10.0 + step, atol=1e-6)
    assert np.isnan(out.values[:, leaves.blocked]).all()
    # a filtered copy of the table and the matching columns go in as well
    sub = got.stations[got.stations["source"] == "hic"]
    only = li.station_values_on_leaves(
        got.values[list(sub["name"])], sub, grid, max_distance_m=1.0
    )
    assert only.attrs["stations_used"] == list(sub["name"])


# ----------------------------------------------------------------------------- the helper
def helper_server(monkeypatch):
    rows = [hic_row("In/River", "h-in", 51.25, 3.4, "1")]
    values = hourly("2023-05-01", 3, lambda i: 10.0 + i, tz="+00:00")
    return serve(
        monkeypatch, Server(rows, hic_values={"1": values}, catalogue=CATALOGUE)
    )


def test_helper_confirm_prints_the_table_and_asks(monkeypatch, sleeps, capsys):
    server = helper_server(monkeypatch)
    asked = []
    monkeypatch.setattr("builtins.input", lambda prompt="": asked.append(prompt) or "y")
    out = gauges.fetch_gauges_in_area(BOX, "2023-05-01", "2023-05-02", sources="hic")
    shown = capsys.readouterr().out
    assert "hic:h-in" in shown and "In/River" in shown and "1 gauges" in shown
    assert len(asked) == 1 and "[y/n]" in asked[0]
    assert list(out) == ["temperature"] and out["temperature"].values.shape == (3, 1)
    assert server.hic_requests  # downloaded after the answer


@pytest.mark.parametrize("answer", ["n", "", "no", "maybe"])
def test_helper_declined_downloads_nothing(monkeypatch, sleeps, answer):
    server = helper_server(monkeypatch)
    monkeypatch.setattr("builtins.input", lambda prompt="": answer)
    with pytest.raises(gauges.GaugeDownloadDeclined):
        gauges.fetch_gauges_in_area(BOX, "2023-05-01", "2023-05-02", sources="hic")
    assert server.hic_requests == []


def test_helper_without_confirm_never_asks(monkeypatch, sleeps):
    helper_server(monkeypatch)

    def no_input(prompt=""):
        raise AssertionError("input() must not be called")

    monkeypatch.setattr("builtins.input", no_input)
    out = gauges.fetch_gauges_in_area(
        BOX,
        "2023-05-01",
        "2023-05-02",
        variables=["temperature", "water_level"],
        sources=["hic", "rws"],
        confirm=False,
    )
    # the level stations have no value in the period: an empty result, not an error
    assert set(out) == {"temperature", "water_level"}
    assert out["water_level"].values.empty
    assert out["temperature"].values.shape == (3, 1)


# ------------------------------------------------------------------- sensor heights, cut answers
def test_rws_sensor_height_for_every_series(monkeypatch, sleeps):
    one = [("2023-06-01T05:00:00.000+01:00", 11.0, "-330", "NAP")]
    blocks = {("rin", "T"): [rws_block("meting", "oC", "NVT", one)]}
    serve(monkeypatch, Server(catalogue=CATALOGUE, rws_blocks=blocks))
    table = gauges.list_gauges(BOX, "temperature", sources="rws")
    got = gauges.fetch_gauges(table, "2023-05-31", "2023-06-02")
    # a single sensor: no suffix in the name, but its height and reference are in the table
    assert list(got.values.columns) == ["rws:rin"]
    row = got.stations.set_index("name").loc["rws:rin"]
    assert (row["sensor_height"], row["sensor_reference"]) == ("-330", "NAP")


def test_hic_has_no_sensor_height(monkeypatch, sleeps):
    rows = [hic_row("In/River", "h-in", 51.25, 3.4, "5")]
    values = hourly("2023-05-01 00:00", 3, lambda i: 10.0 + i, tz="+00:00")
    serve(monkeypatch, Server(rows, hic_values={"5": values}))
    table = gauges.list_gauges(BOX, "temperature", sources="hic")
    got = gauges.fetch_gauges(table, "2023-05-01", "2023-05-02")
    assert got.stations["sensor_height"].isna().all()
    assert got.stations["sensor_reference"].isna().all()


class CuttingServer(Server):
    """An RWS service that cuts every answer longer than ``longest``."""

    def __init__(self, longest, **kwargs):
        super().__init__(**kwargs)
        self.longest = pd.Timedelta(longest)
        self.cut = 0

    def __call__(self, request, timeout):
        if request.full_url.endswith("OphalenWaarnemingen"):
            period = json.loads(request.data)["Periode"]
            asked = pd.Timestamp(period["Einddatumtijd"]) - pd.Timestamp(
                period["Begindatumtijd"]
            )
            if asked > self.longest:
                self.cut += 1
                raise http.client.IncompleteRead(b'{"Succesvol": true, "Waarn')
        return super().__call__(request, timeout)


def test_rws_cut_answers_are_asked_again_in_halves(monkeypatch, sleeps):
    times = pd.date_range("2023-05-01", "2023-05-31 23:00", freq="6h")
    points = [
        (t.strftime("%Y-%m-%dT%H:%M:%S.000+00:00"), float(i), "-200", "WATSGL")
        for i, t in enumerate(times)
    ]
    blocks = {("rin", "T"): [rws_block("meting", "oC", "NVT", points)]}
    server = serve(
        monkeypatch, CuttingServer("8D", catalogue=CATALOGUE, rws_blocks=blocks)
    )
    table = gauges.list_gauges(BOX, "temperature", sources="rws")
    got = gauges.fetch_gauges(table, "2023-05-01", "2023-06-01", retries=1)
    # every value of the month is there, once, in order
    assert got.values["rws:rin"].tolist() == [p[1] for p in points]
    assert server.cut > 0
    spans = [
        pd.Timestamp(r["Periode"]["Einddatumtijd"])
        - pd.Timestamp(r["Periode"]["Begindatumtijd"])
        for r in server.rws_requests
    ]
    assert max(spans) <= pd.Timedelta("8D")
    assert sum(spans, pd.Timedelta(0)) == pd.Timedelta("31D")


def test_rws_cut_answer_of_one_day_is_an_error(monkeypatch, sleeps):
    blocks = {("rin", "T"): [rws_block("meting", "oC", "NVT", [])]}
    serve(monkeypatch, CuttingServer("1h", catalogue=CATALOGUE, rws_blocks=blocks))
    table = gauges.list_gauges(BOX, "temperature", sources="rws")
    with pytest.raises(gauges.GaugeError, match="IncompleteRead"):
        gauges.fetch_gauges(table, "2023-05-01", "2023-05-03", retries=0)


def test_rws_http_errors_are_not_split(monkeypatch, sleeps):
    calls = flaky(monkeypatch, [(503, b"")])
    table = pd.DataFrame(
        [
            {
                "source": "rws",
                "station_id": "rin",
                "station_name": "Rin",
                "name": "rws:rin",
                "lon": 4.0,
                "lat": 51.0,
                "variable": "temperature",
                "series_id": "T",
                "unit": "",
            }
        ]
    )
    with pytest.raises(gauges.GaugeError, match="HTTP 503"):
        gauges.fetch_gauges(table, "2023-05-01", "2023-06-01", retries=1)
    assert len(calls) == 2  # one month, two attempts, no halves
