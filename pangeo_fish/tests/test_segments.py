import io
import json
import warnings
from pathlib import Path

import fsspec
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from pangeo_fish import runstore, segments
from pangeo_fish.io import open_tag, write_tag
from pangeo_fish.pdf import combine_emission_pdf
from pangeo_fish.segments import SegmentsError

EXAMPLE = Path(__file__).parent / "data" / "segments_example.csv"

CSV = """start,end,kind,evidence,sigma_min_km_per_day,sigma_max_km_per_day,reason,source
2022-06-01T00:00:00Z,2022-06-03T00:00:00Z,alive,temperature+bathy,,30,diving,manual
2022-06-03T00:00:00Z,2022-06-05T00:00:00Z,seabed,temperature + Tide,0.5,2,constant depth,rule
2022-06-05T00:00:00Z,2022-06-06T00:00:00Z,alive,,,30,,
"""


def _table(**changes):
    df = pd.read_csv(io.StringIO(CSV))
    for key, value in changes.items():
        df[key] = value
    return df


def test_read_normalises():
    df = segments.read_segments(io.StringIO(CSV))
    assert list(df["evidence"]) == ["temperature+bathy", "temperature+tide", ""]
    assert df["start"].dtype == "datetime64[ns]" and df["start"].dt.tz is None
    assert df["sigma_max_km_per_day"].tolist() == [30, 2, 30]
    assert np.isnan(df["sigma_min_km_per_day"][0])
    assert df["reason"][2] == ""


def test_naive_times_are_utc():
    aware = _table(start=["2022-06-01T00:00:00Z", "2022-06-03T00:00:00Z", "2022-06-05T00:00:00Z"])
    naive = aware.assign(
        start=["2022-06-01 00:00", "2022-06-03 00:00", "2022-06-05 00:00"],
        end=["2022-06-03 00:00", "2022-06-05 00:00", "2022-06-06 00:00"],
    )
    pd.testing.assert_frame_equal(segments.read_segments(aware), segments.read_segments(naive))
    offset = aware.assign(end=["2022-06-03T02:00:00+02:00"] + list(aware["end"][1:]))
    pd.testing.assert_frame_equal(segments.read_segments(aware), segments.read_segments(offset))


@pytest.mark.parametrize(
    ["change", "message"],
    [
        (lambda d: d.assign(extra=1), "unknown columns"),
        (lambda d: d.drop(columns="kind"), "missing required columns"),
        (lambda d: d.assign(kind=["alive", "", "alive"]), "empty kind in rows \\[1\\]"),
        (lambda d: d.assign(kind=["alive", None, "alive"]), "empty kind"),
        (lambda d: d.assign(end=d["start"]), "start must be before end"),
        (lambda d: d.assign(start=["2022-06-01", "nonsense", "2022-06-05"]), "start"),
        (lambda d: d.iloc[[1, 0, 2]], "sorted by start"),
        (
            lambda d: d.assign(
                end=["2022-06-04T00:00:00Z", "2022-06-05T00:00:00Z", "2022-06-06T00:00:00Z"]
            ),
            "overlap",
        ),
        (
            lambda d: d.assign(evidence=["temperature", "sonar", "tide+x"]),
            "unknown evidence names \\['sonar', 'x'\\].*valid names: \\['temperature', 'bathy', 'tide', 'acoustic', 'light'\\]",
        ),
        (lambda d: d.assign(sigma_max_km_per_day=[30, -1, 30]), "not negative"),
        (lambda d: d.assign(sigma_max_km_per_day=["a", 1, 2]), "must be numbers"),
        (lambda d: d.assign(sigma_min_km_per_day=[50.0, 0.5, 1.0]), "larger than"),
    ],
)
def test_validation_errors(change, message):
    with pytest.raises(SegmentsError, match=message):
        segments.read_segments(change(_table()))


def test_touching_is_allowed_and_zero_rows():
    segments.read_segments(_table())  # end == next start
    empty = segments.read_segments(_table().iloc[:0])
    assert len(empty) == 0


def test_dataset_round_trip():
    df = segments.read_segments(io.StringIO(CSV))
    ds = segments.segments_to_dataset(df)
    assert ds["start"].dims == (segments.DIM,)
    pd.testing.assert_frame_equal(segments.segments_from_dataset(ds), df)


TIME = pd.date_range("2022-06-01", "2022-06-06", freq="12h")


def test_predictor_index_boundaries():
    df = segments.read_segments(io.StringIO(CSV))
    index, kinds = segments.predictor_index_from_segments(
        TIME[:-1], df
    )  # last step (06-06 00:00) is exactly the end of the last segment
    assert kinds == ["alive", "seabed"]
    assert index.dtype == np.int32 and index.dims == ("time",)
    # 06-03 00:00 is the end of "alive" and the start of "seabed": it is seabed
    assert index.sel(time="2022-06-02T12:00").item() == 0
    assert index.sel(time="2022-06-03T00:00").item() == 1
    assert index.sel(time="2022-06-04T12:00").item() == 1
    assert index.sel(time="2022-06-05T00:00").item() == 0  # alive again, same index
    assert index.values.tolist() == [0, 0, 0, 0, 1, 1, 1, 1, 0, 0]


def test_predictor_index_outside_and_kinds():
    df = segments.read_segments(io.StringIO(CSV))
    with pytest.raises(SegmentsError, match="outside every segment.*2022-06-06"):
        segments.predictor_index_from_segments(TIME, df)
    index, kinds = segments.predictor_index_from_segments(TIME, df, outside="out_of_water")
    assert kinds == ["alive", "seabed", "out_of_water"] and index.values[-1] == 2
    index, kinds = segments.predictor_index_from_segments(TIME[:-1], df, kinds=["seabed", "alive"])
    assert index.values.tolist() == [1, 1, 1, 1, 0, 0, 0, 0, 1, 1]
    with pytest.raises(SegmentsError, match="not in kinds"):
        segments.predictor_index_from_segments(TIME[:-1], df, kinds=["alive"])
    with pytest.raises(SegmentsError, match="duplicates"):
        segments.predictor_index_from_segments(TIME[:-1], df, kinds=["alive", "alive", "seabed"])
    # kinds absent from the time steps are dropped by default (indices without gaps)
    index, kinds = segments.predictor_index_from_segments(TIME[:4], df)
    assert kinds == ["alive"] and set(index.values) == {0}


def test_evidence_flags_names_and_values():
    df = segments.read_segments(io.StringIO(CSV))
    flags = segments.evidence_flags(
        TIME[:-1], df, ["temperature", "bathy", "tide", "acoustic", "light"]
    )
    assert set(flags) == {
        "has_pdf_temperature",
        "has_pdf_bathy",
        "has_pdf_tide",
        "has_pdf_acoustic",
        "has_pdf_light",
    }
    # alive: temperature+bathy; seabed: temperature+tide; last segment: no evidence = all
    assert flags["has_pdf_tide"].values.tolist() == [0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
    assert flags["has_pdf_bathy"].values.tolist() == [1, 1, 1, 1, 0, 0, 0, 0, 1, 1]
    assert flags["has_pdf_acoustic"].values.tolist() == [0] * 8 + [1, 1]
    assert flags["has_pdf_temperature"].values.tolist() == [1] * 10
    with pytest.raises(SegmentsError, match="outside every segment"):
        segments.evidence_flags(TIME, df, ["tide"])
    assert (
        segments.evidence_flags(TIME, df, ["tide"], outside_used=True)["has_pdf_tide"].values[-1]
        == 1
    )
    with pytest.raises(SegmentsError, match="unknown terms"):
        segments.evidence_flags(TIME, df, ["sonar"])


def test_no_evidence_column_means_all_terms_used():
    df = segments.read_segments(_table().drop(columns="evidence"))
    flags = segments.evidence_flags(TIME[:-1], df, ["tide", "bathy"])
    assert (flags["has_pdf_tide"] == 1).all() and (flags["has_pdf_bathy"] == 1).all()


def _emission(time):
    """Two cells (latitude); the temperature term prefers cell 0, the tide term cell 1."""
    n = time.size
    dims = ("time", "latitude", "longitude")
    return xr.Dataset(
        {
            "pdf": (dims, np.tile([[0.75, 0.25]], (n, 1))[..., None]),
            "pdf_tide": (dims, np.tile([[0.1, 0.9]], (n, 1))[..., None]),
            "mask": (("latitude", "longitude"), np.array([[True], [True]])),
        },
        coords={"time": time, "latitude": [0, 1], "longitude": [0]},
    )


def test_flags_with_combine_emission_pdf_neutral():
    df = segments.read_segments(io.StringIO(CSV))
    time = TIME[:-1]
    emission = _emission(time)
    flags = segments.evidence_flags(time, df, ["temperature", "tide"])
    with pytest.warns(UserWarning, match="pdf_tide.*no evidence at 4 of 10"):
        combined = combine_emission_pdf(emission.assign_coords(flags.data_vars), missing="neutral")
    out = combined["pdf_normalized"]
    # outside the seabed segment the tide is no information: the product is the temperature
    np.testing.assert_allclose(out.isel(time=0).values[:, 0], [0.75, 0.25])
    # inside, the two terms multiply: [0.075, 0.225] / 0.3
    np.testing.assert_allclose(out.isel(time=5).values[:, 0], [0.25, 0.75])
    # without flags the tide would apply everywhere
    plain = combine_emission_pdf(emission, missing="neutral")["pdf_normalized"]
    np.testing.assert_allclose(plain.isel(time=0).values[:, 0], [0.25, 0.75])


def test_stamp_segments():
    df = segments.read_segments(io.StringIO(CSV))
    out = segments.stamp_segments(_emission(TIME[:-1]), df, terms=["tide"])
    assert out.attrs["predictor_kinds"] == ["alive", "seabed"]
    assert set(out.attrs["sigma_bounds"]) == {0, 1}
    assert "has_pdf_tide" in out.coords and "predictor_index" in out


def test_km_per_day_to_km_per_step():
    assert segments.km_per_day_to_km_per_step(24.0, "1h") == pytest.approx(1.0)
    assert segments.km_per_day_to_km_per_step(30, pd.Timedelta("12h")) == pytest.approx(15)
    df = segments.read_segments(io.StringIO(CSV))
    bounds = segments.sigma_bounds_from_segments(df, ["alive", "seabed"], time_step="6h")
    assert bounds == {0: (0.0, 7.5), 1: (0.125, 0.5)}
    speeds = segments.sigma_bounds_from_segments(df, ["seabed", "alive"])
    assert speeds[0][1].to("km/h").magnitude == pytest.approx(2 / 24)
    assert speeds[1][1].units == speeds[0][1].units


def test_sigma_bounds_missing_or_conflicting():
    df = segments.read_segments(io.StringIO(CSV))
    no_bounds = df.drop(columns=["sigma_min_km_per_day", "sigma_max_km_per_day"])
    assert segments.sigma_bounds_from_segments(no_bounds, ["alive"]) is None
    partial = df.assign(sigma_max_km_per_day=[30.0, np.nan, np.nan])
    with pytest.raises(SegmentsError, match="no sigma_max_km_per_day"):
        segments.sigma_bounds_from_segments(partial, ["alive", "seabed"])
    got = segments.sigma_bounds_from_segments(
        partial, ["alive", "seabed"], time_step="24h", default_max_km_per_day=5
    )
    assert got == {0: (0.0, 30.0), 1: (0.5, 5.0)}
    conflict = df.assign(sigma_max_km_per_day=[30.0, 2.0, 10.0])
    with pytest.raises(SegmentsError, match="different sigma bounds"):
        segments.sigma_bounds_from_segments(conflict, ["alive", "seabed"])


def test_example_file_after_conversion():
    """The shape of a study file (free text columns) after converting its columns."""
    raw = pd.read_csv(EXAMPLE)
    assert list(raw.columns) == ["start", "end", "kind", "sigma", "evidence", "reason", "source"]
    names = {"temperature": "temperature", "seabed depth": "bathy", "tide": "tide"}
    converted = raw.drop(columns="sigma").assign(
        evidence=raw["evidence"].map(
            lambda text: "+".join(names[p.strip()] for p in text.split("+"))
        ),
        sigma_max_km_per_day=[30.0, 0.64, np.nan],
    )
    df = segments.read_segments(converted)
    assert df["kind"].tolist() == ["alive", "seabed", "surface_drift"]
    assert df["evidence"].tolist() == ["temperature", "temperature+bathy+tide", "temperature"]
    # the free-text columns of the original are refused as they are
    with pytest.raises(SegmentsError, match="unknown columns \\['sigma'\\]"):
        segments.read_segments(raw)


# --- tag folder and run store ---------------------------------------------------------


def _tag_mapper(with_segments=True):
    files = {
        "tag/dst.csv": b"time,temperature,pressure\n2022-06-01T00:00:00+00:00,20.0,1.5\n",
        "tag/tagging_events.csv": b"event_name,time,longitude,latitude\nrelease,2022-06-01T00:00:00+00:00,-5.0,48.4\n",
        "tag/metadata.json": json.dumps({"k": "v"}).encode(),
    }
    if with_segments:
        files["tag/segments.csv"] = CSV.encode()
    mapper = fsspec.filesystem("memory").get_mapper()
    mapper.clear()
    mapper.update(files)
    return mapper


def test_open_tag_without_segments_has_no_group():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        tag = open_tag(_tag_mapper(False), "tag")
    assert "segments" not in tag.children


def test_open_tag_validates_segments():
    mapper = _tag_mapper()
    mapper["tag/segments.csv"] = CSV.replace("alive,temperature+bathy", "alive,sonar", 1).encode()
    with pytest.raises(SegmentsError, match="unknown evidence names"):
        open_tag(mapper, "tag")


def test_round_trip_csv_tag_run_store(tmp_path):
    expected = segments.read_segments(io.StringIO(CSV))
    tag = open_tag(_tag_mapper(), "tag")
    from_tag = segments.segments_from_dataset(tag["segments"].to_dataset())
    pd.testing.assert_frame_equal(from_tag, expected)

    # write_tag writes the group back as the same file
    mapper = fsspec.filesystem("memory").get_mapper("/out")
    write_tag(tag, mapper, "tag")
    pd.testing.assert_frame_equal(
        segments.read_segments(mapper.dirfs.open("tag/segments.csv")), expected
    )

    run = str(tmp_path / "project.zarr" / "tag" / "exp")
    assert segments.open_segments(run) is None
    segments.write_segments(run, from_tag)
    pd.testing.assert_frame_equal(segments.open_segments(run), expected)
    # append-only: the run keeps what it used
    with pytest.raises(runstore.RunExistsError):
        segments.write_segments(run, from_tag.iloc[:1])
    pd.testing.assert_frame_equal(segments.open_segments(run), expected)


def test_run_store_keeps_kinds_next_to_predictor_index(tmp_path):
    from pangeo_fish.tests.test_runstore import _healpix

    df = segments.read_segments(io.StringIO(CSV))
    time = TIME[:-1]
    combined = _healpix(["pdf", "initial", "final", "mask"], time=time)
    combined = combined.assign(
        predictor_index=segments.predictor_index_from_segments(time, df)[0]
    ).assign_attrs(predictor_kinds=["alive", "seabed"])
    run = str(tmp_path / "p.zarr" / "T" / "e")
    runstore.write_step(combined, run, "combined")
    segments.write_segments(run, df)
    back = runstore.open_step(run, "combined")
    assert list(back.attrs["predictor_kinds"]) == ["alive", "seabed"]
    np.testing.assert_array_equal(back["predictor_index"], combined["predictor_index"])
    pd.testing.assert_frame_equal(segments.open_segments(run), df)
    # redoing the combined step takes its inputs' copy of the segments with it
    runstore.delete_from_step(run, "segments")
    assert segments.open_segments(run) is None
    assert runstore.open_step(run, "combined") is None


def test_apply_segment_evidence_is_the_and_of_data_and_segments():
    df = segments.read_segments(io.StringIO(CSV))
    time = TIME[:-1]  # steps 0-3 alive (temperature+bathy), 4-7 seabed (temperature+tide)
    emission = _emission(time)
    # no data for the tide at step 5 (seabed: the segment allows it) and at step 1
    # (alive: the segment does not allow it, but there is data)
    emission["pdf_tide"][{"time": 5}] = np.nan
    out = segments.apply_segment_evidence(emission, df)
    assert out["has_pdf_tide"].values.tolist() == [0, 0, 0, 0, 1, 0, 1, 1, 1, 1]
    # the temperature has data and the segments always list it
    assert (out["has_pdf_temperature"] == 1).all()
    # the producer's own flag is multiplied, and kept where the segment says 1
    produced = emission.assign_coords(
        has_pdf_tide=("time", np.array([1, 1, 1, 1, 0, 1, 1, 1, 1, 1]))
    )
    out = segments.apply_segment_evidence(produced, df, terms=["tide"])
    assert out["has_pdf_tide"].values.tolist() == [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
    # acoustic is never inferred from NaN: only the segment decides
    ac = emission.assign(acoustic=emission["pdf_tide"] * np.nan)
    out = segments.apply_segment_evidence(ac, df, terms=["acoustic"])
    assert out["has_pdf_acoustic"].values.tolist() == [0] * 8 + [1, 1]
    # without an evidence column the dataset is returned as it is
    plain = segments.apply_segment_evidence(emission, df.drop(columns="evidence"))
    assert plain is emission


def test_apply_segment_evidence_with_combine():
    df = segments.read_segments(io.StringIO(CSV))
    time = TIME[:-1]
    emission = _emission(time)
    emission["pdf_tide"][{"time": 5}] = np.nan
    with pytest.warns(UserWarning, match="pdf_tide"):
        out = combine_emission_pdf(
            segments.apply_segment_evidence(emission, df), missing="neutral"
        )["pdf_normalized"].values[..., 0]
    np.testing.assert_allclose(out[0], [0.75, 0.25])  # data, segment excludes tide
    np.testing.assert_allclose(out[5], [0.75, 0.25])  # segment allows tide, no data
    np.testing.assert_allclose(out[4], [0.25, 0.75])  # both: tide used
