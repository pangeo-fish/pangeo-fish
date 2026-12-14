import io
import json
import warnings
from pathlib import Path

import fsspec
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from pint_xarray import unit_registry as ureg

from pangeo_fish import runstore, segments
from pangeo_fish.helpers import (
    compute_states,
    decode_trajectories,
    normalize_pdf,
    optimize_pdf,
)
from pangeo_fish.io import open_tag, write_tag
from pangeo_fish.pdf import combine_emission_pdf
from pangeo_fish.segments import SegmentsError
from pangeo_fish.sigma import DEFAULT_SIGMA_MIN_KM
from pangeo_fish.tests.test_runstore import _healpix

LEVEL = 8


@pytest.fixture(scope="module")
def cells():
    from healpix_geo import nested

    centre = nested.lonlat_to_healpix(
        np.array([-5.0]), np.array([48.0]), LEVEL, ellipsoid="WGS84"
    )
    ring = np.asarray(
        nested.kth_neighbourhood(np.asarray(centre, dtype=np.uint64), LEVEL, 12)
    )[0]
    return np.unique(ring[ring >= 0].astype(np.uint64))


EXAMPLE = Path(__file__).parent / "data" / "segments_example.csv"

CSV = """start,end,kind,evidence,max_speed_km_per_day,fixed_sigma_km_per_day,reason,source
2022-06-01T00:00:00Z,2022-06-03T00:00:00Z,alive,temperature+bathy,30,,diving,manual
2022-06-03T00:00:00Z,2022-06-05T00:00:00Z,seabed,temperature + Tide,,1.5,constant depth,rule
2022-06-05T00:00:00Z,2022-06-06T00:00:00Z,alive,,,,,
"""


def _table(**changes):
    df = pd.read_csv(io.StringIO(CSV))
    for key, value in changes.items():
        df[key] = value
    return df


@pytest.fixture
def table():
    return segments.read_segments(io.StringIO(CSV))


# --- the table ------------------------------------------------------------------------


def test_read_normalises(table):
    assert list(table["evidence"]) == ["temperature+bathy", "temperature+tide", ""]
    assert table["start"].dtype == "datetime64[ns]" and table["start"].dt.tz is None
    assert table["max_speed_km_per_day"].tolist()[:2] == [
        30.0,
        pytest.approx(np.nan, nan_ok=True),
    ]
    assert table["fixed_sigma_km_per_day"][1] == 1.5
    assert table["reason"][2] == ""


def test_naive_times_are_utc():
    aware = _table()
    naive = aware.assign(
        start=["2022-06-01 00:00", "2022-06-03 00:00", "2022-06-05 00:00"],
        end=["2022-06-03 00:00", "2022-06-05 00:00", "2022-06-06 00:00"],
    )
    pd.testing.assert_frame_equal(
        segments.read_segments(aware), segments.read_segments(naive)
    )
    offset = aware.assign(end=["2022-06-03T02:00:00+02:00"] + list(aware["end"][1:]))
    pd.testing.assert_frame_equal(
        segments.read_segments(aware), segments.read_segments(offset)
    )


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
                end=[
                    "2022-06-04T00:00:00Z",
                    "2022-06-05T00:00:00Z",
                    "2022-06-06T00:00:00Z",
                ]
            ),
            "overlap",
        ),
        (
            lambda d: d.assign(evidence=["temperature", "sonar", "tide+x"]),
            "unknown evidence names \\['sonar', 'x'\\].*valid names: \\['temperature', "
            "'bathy', 'tide', 'acoustic', 'light', 'seabed_depth'\\]",
        ),
        (lambda d: d.assign(evidence=["none+tide", "", ""]), "cannot be combined"),
        (lambda d: d.assign(max_speed_km_per_day=[30, -1, 30]), "above 0"),
        (lambda d: d.assign(max_speed_km_per_day=[0.0, np.nan, np.nan]), "above 0"),
        (lambda d: d.assign(fixed_sigma_km_per_day=[np.nan, 0.0, np.nan]), "above 0"),
        (lambda d: d.assign(max_speed_km_per_day=["a", 1, 2]), "must be numbers"),
        (
            lambda d: d.assign(max_speed_km_per_day=[30.0, 2.0, np.nan]),
            "not both, in rows \\[1\\]",
        ),
        (
            lambda d: d.assign(max_speed_km_per_day=[30.0, np.nan, 10.0]),
            "kind 'alive' has different max_speed_km_per_day",
        ),
        (
            lambda d: d.assign(
                max_speed_km_per_day=[30.0, np.nan, np.nan],
                fixed_sigma_km_per_day=[np.nan, 1.5, 2.0],
            ),
            "kind 'alive' has both",
        ),
    ],
)
def test_validation_errors(change, message):
    with pytest.raises(SegmentsError, match=message):
        segments.read_segments(change(_table()))


def test_old_columns_are_refused():
    with pytest.raises(SegmentsError, match="unknown columns .*sigma_max_km_per_day"):
        segments.read_segments(_table().assign(sigma_max_km_per_day=3.0))


def test_touching_is_allowed_and_zero_rows():
    segments.read_segments(_table())  # end == next start
    assert len(segments.read_segments(_table().iloc[:0])) == 0


def test_none_and_case():
    df = segments.read_segments(
        _table(evidence=["none", "Temperature+bathy", ""], kind=["a", "A", "a"])
    )
    assert df["evidence"].tolist() == ["none", "temperature+bathy", ""]
    assert df["kind"].tolist() == ["a", "A", "a"]  # kinds are case-sensitive


def test_read_from_dataset_and_datatree(table):
    ds = segments.segments_to_dataset(table)
    assert ds["start"].dims == (segments.DIM,)
    pd.testing.assert_frame_equal(segments.segments_from_dataset(ds), table)
    pd.testing.assert_frame_equal(segments.read_segments(ds), table)
    tree = xr.DataTree.from_dict({"/": xr.Dataset(), "segments": ds})
    pd.testing.assert_frame_equal(segments.read_segments(tree["segments"]), table)


def test_mixed_time_precisions():
    df = segments.read_segments(
        pd.DataFrame(
            {
                "start": ["2022-06-01", "2022-06-03T12:00"],
                "end": ["2022-06-03T12:00", "2022-06-05"],
                "kind": ["a", "b"],
            }
        )
    )
    assert df["start"][1] == pd.Timestamp("2022-06-03 12:00")
    text = "start,end,kind\n2022-06-01,2022-06-03T12:00,a\n2022-06-03T12:00:00Z,2022-06-05,b\n"
    pd.testing.assert_frame_equal(segments.read_segments(io.StringIO(text)), df)


def test_empty_file_blank_evidence_and_reserved_name():
    assert len(segments.read_segments(io.StringIO(""))) == 0
    for text in ["+", "  ", " + "]:
        with pytest.raises(SegmentsError, match="names no term"):
            segments.read_segments(_table(evidence=[text, "", ""]))
    with pytest.raises(SegmentsError, match="seabed_depth.*reserved, not implemented"):
        segments.read_segments(_table(evidence=["temperature+seabed_depth", "", ""]))


# --- time steps are intervals ---------------------------------------------------------

TIME = pd.date_range("2022-06-01", "2022-06-06", freq="12h")


def test_step_intervals():
    t = pd.date_range("2022-06-01 12:00", periods=3, freq="1D")
    for label, first in [
        ("start", ("2022-06-01 12:00", "2022-06-02 12:00")),
        ("center", ("2022-06-01 00:00", "2022-06-02 00:00")),
        ("end", ("2022-05-31 12:00", "2022-06-01 12:00")),
    ]:
        a, b = segments.step_intervals(t, step_label=label)
        assert (a[0], b[0]) == tuple(np.datetime64(x, "ns") for x in first)
    bnds = np.array([[0, 1], [1, 3]], dtype="datetime64[D]").astype("datetime64[ns]")
    a, b = segments.step_intervals(t[:2], time_bnds=bnds)
    assert (b - a).astype("timedelta64[D]").astype(int).tolist() == [1, 2]
    with pytest.raises(SegmentsError, match="not regular"):
        segments.step_intervals(t[[0, 1, 1]].append(t[[2]]))
    with pytest.raises(SegmentsError, match="start before it ends"):
        segments.step_intervals(t[:2], time_bnds=bnds[:, ::-1])
    with pytest.raises(SegmentsError, match="single time"):
        segments.step_intervals(t[:1])
    with pytest.raises(SegmentsError, match="step_label"):
        segments.step_intervals(t, step_label="middle")


def test_predictor_index_boundaries(table):
    index, kinds = segments.predictor_index_from_segments(TIME[:-1], table)
    assert kinds == ["alive", "seabed"]
    assert index.dtype == np.int32 and index.dims == ("time",)
    # 06-03 00:00 is the end of "alive" and the start of "seabed": the step
    # [06-03 00:00, 06-03 12:00) is seabed
    assert index.values.tolist() == [0, 0, 0, 0, 1, 1, 1, 1, 0, 0]


def test_predictor_index_daily_means_labelled_at_noon():
    """The 12:00 example: a daily mean is the whole day, not the second half of it."""
    df = segments.read_segments(
        _table(
            start=["2022-06-01", "2022-06-03", "2022-06-05"],
            end=["2022-06-03", "2022-06-05", "2022-06-06"],
        )
    )
    noon = pd.date_range("2022-06-01 12:00", periods=5, freq="1D")
    center, _ = segments.predictor_index_from_segments(noon, df, step_label="center")
    assert center.values.tolist() == [0, 0, 1, 1, 0]
    # read as the start of the step, the step 06-02 12:00 would reach into the seabed
    start, _ = segments.predictor_index_from_segments(
        noon, df, step_label="start", outside="alive"
    )
    assert start.values.tolist() == [0, 0, 1, 0, 0]


def test_step_overlapping_two_segments_takes_the_largest_bound():
    df = segments.read_segments(
        pd.DataFrame(
            {
                "start": ["2022-06-01", "2022-06-02", "2022-06-03"],
                "end": ["2022-06-02", "2022-06-03", "2022-06-04"],
                "kind": ["slow", "fast", "fixed"],
                "max_speed_km_per_day": [10.0, 40.0, np.nan],
                "fixed_sigma_km_per_day": [np.nan, np.nan, 100.0],
            }
        )
    )
    day = pd.date_range("2022-06-01 12:00", periods=3, freq="1D")
    index, kinds = segments.predictor_index_from_segments(day, df, step_label="center")
    assert kinds == ["slow", "fast", "fixed"]
    assert index.values.tolist() == [0, 1, 2]
    # the day [06-01 12:00, 06-02 12:00) overlaps "slow" and "fast": fast wins;
    # a fixed sigma of 100 km per daily step counts as 100 km/day
    index, kinds = segments.predictor_index_from_segments(day, df)
    assert kinds[index.values[0]] == "fast"
    assert kinds[index.values[1]] == "fixed"
    # a step over the fast and the fixed segments, with a smaller fixed sigma
    small = df.assign(fixed_sigma_km_per_day=[np.nan, np.nan, 5.0])
    index, kinds = segments.predictor_index_from_segments(day, small)
    assert kinds[index.values[1]] == "fast"


def test_fixed_sigma_is_compared_per_step():
    """12 h steps: a speed bound of 8 km/day is 4 km per step; a fixed sigma of
    x km/day is x * sqrt(1/2) km per step."""
    df = segments.read_segments(
        pd.DataFrame(
            {
                "start": ["2022-06-01 00:00", "2022-06-01 12:00"],
                "end": ["2022-06-01 12:00", "2022-06-02 00:00"],
                "kind": ["slow", "fixed"],
                "max_speed_km_per_day": [8.0, np.nan],
                "fixed_sigma_km_per_day": [np.nan, 6.0],
            }
        )
    )
    # 12 h steps labelled at their centre: [06:00, 18:00) overlaps both segments
    time = pd.DatetimeIndex(["2022-06-01 12:00", "2022-06-02 00:00"])

    def winner(table, **kwargs):
        index, kinds = segments.predictor_index_from_segments(
            time, table, step_label="center", **kwargs
        )
        return kinds[index.values[0]]

    assert winner(df) == "fixed"  # 6 * sqrt(0.5) = 4.24 km > 4 km
    assert winner(df.assign(fixed_sigma_km_per_day=[np.nan, 5.5])) == "slow"  # 3.89 km
    # the ceiling of a speed bound is multiplied by adjustment_factor (as optimize_pdf)
    assert winner(df, adjustment_factor=2.0) == "slow"  # 8 km > 4.24 km


def test_kind_without_limit_uses_the_default_speed_in_the_ranking():
    df = segments.read_segments(
        pd.DataFrame(
            {
                "start": ["2022-06-01", "2022-06-02"],
                "end": ["2022-06-02", "2022-06-03"],
                "kind": ["free", "bound"],
                "max_speed_km_per_day": [np.nan, 10.0],
            }
        )
    )
    day = pd.DatetimeIndex(["2022-06-01 12:00", "2022-06-02 12:00"])
    index, kinds = segments.predictor_index_from_segments(day, df)
    assert kinds[index.values[0]] == "free"  # unbounded, wins
    index, kinds = segments.predictor_index_from_segments(
        day, df, default_max_speed_km_per_day=5
    )
    assert kinds[index.values[0]] == "bound"  # the default of 5 km/day is below 10
    index, kinds = segments.predictor_index_from_segments(
        day, df, default_max_speed_km_per_day=50
    )
    assert kinds[index.values[0]] == "free"


def test_tie_goes_to_the_first_segment():
    df = segments.read_segments(
        pd.DataFrame(
            {
                "start": ["2022-06-01", "2022-06-02"],
                "end": ["2022-06-02", "2022-06-03"],
                "kind": ["b", "a"],
                "max_speed_km_per_day": [10.0, 10.0],
            }
        )
    )
    day = pd.date_range("2022-06-01 12:00", periods=1, freq="1D").append(
        pd.date_range("2022-06-02 12:00", periods=1, freq="1D")
    )
    index, kinds = segments.predictor_index_from_segments(day, df)
    assert kinds[index.values[0]] == "b"


def test_predictor_index_outside_and_kinds(table):
    with pytest.raises(SegmentsError, match="wholly outside every segment.*2022-06-06"):
        segments.predictor_index_from_segments(TIME, table)
    index, kinds = segments.predictor_index_from_segments(
        TIME, table, outside="out_of_water"
    )
    assert kinds == ["alive", "seabed", "out_of_water"] and index.values[-1] == 2
    index, kinds = segments.predictor_index_from_segments(
        TIME[:-1], table, kinds=["seabed", "alive"]
    )
    assert index.values.tolist() == [1, 1, 1, 1, 0, 0, 0, 0, 1, 1]
    with pytest.raises(SegmentsError, match="not in kinds"):
        segments.predictor_index_from_segments(TIME[:-1], table, kinds=["alive"])
    with pytest.raises(SegmentsError, match="duplicates"):
        segments.predictor_index_from_segments(
            TIME[:-1], table, kinds=["alive", "alive", "seabed"]
        )
    # kinds absent from the time steps are dropped by default (indices without gaps)
    index, kinds = segments.predictor_index_from_segments(TIME[:4], table)
    assert kinds == ["alive"] and set(index.values) == {0}


def test_partly_outside_is_decided_by_the_overlap(table):
    # [06-05 18:00, 06-06 06:00) overlaps the last segment (to 06-06 00:00) only
    time = pd.DatetimeIndex(["2022-06-05 06:00", "2022-06-05 18:00"])
    index, kinds = segments.predictor_index_from_segments(
        time, table, step_label="start"
    )
    assert [kinds[i] for i in index.values] == ["alive", "alive"]
    # the step [06-06 00:00, 06-06 12:00) is wholly outside
    with pytest.raises(SegmentsError, match="wholly outside"):
        segments.predictor_index_from_segments(
            pd.DatetimeIndex(["2022-06-05 18:00", "2022-06-06 06:00"]), table
        )


def test_outside_uses_the_table_kind_or_every_term(table):
    time = TIME  # the last step [06-06 00:00, 06-06 12:00) is outside
    flags = segments.use_flags(time, table, ["tide", "bathy"], outside="seabed")
    assert flags["use_pdf_tide"].values[-1] == 1  # the seabed evidence has tide
    assert flags["use_pdf_bathy"].values[-1] == 0  # but not bathy
    flags = segments.use_flags(time, table, ["tide", "bathy"], outside="elsewhere")
    assert flags["use_pdf_tide"].values[-1] == 1  # unknown kind: every term
    assert flags["use_pdf_bathy"].values[-1] == 1
    with pytest.raises(SegmentsError, match="wholly outside"):
        segments.use_flags(time, table, ["tide"])
    # the limits of a kind of the table apply; else the default
    out = segments.stamp_segments(
        xr.Dataset(coords={"time": time}), table, outside="seabed"
    )
    assert out.attrs["predictor_kinds"] == ["alive", "seabed"]
    out = segments.stamp_segments(
        xr.Dataset(coords={"time": time}),
        table,
        outside="elsewhere",
        default_max_speed_km_per_day=7,
    )
    assert out.attrs["sigma_bounds"]["2"] == {"max_speed_km_per_day": 7.0}


# --- evidence ------------------------------------------------------------------------


def test_use_flags_names_and_values(table):
    flags = segments.use_flags(
        TIME[:-1], table, ["temperature", "bathy", "tide", "acoustic", "light"]
    )
    assert set(flags) == {
        "use_pdf_temperature",
        "use_pdf_bathy",
        "use_pdf_tide",
        "use_pdf_acoustic",
        "use_pdf_light",
    }
    # alive: temperature+bathy; seabed: temperature+tide; last segment: no evidence = all
    assert flags["use_pdf_tide"].values.tolist() == [0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
    assert flags["use_pdf_bathy"].values.tolist() == [1, 1, 1, 1, 0, 0, 0, 0, 1, 1]
    assert flags["use_pdf_acoustic"].values.tolist() == [0] * 8 + [1, 1]
    assert flags["use_pdf_temperature"].values.tolist() == [1] * 10
    with pytest.raises(SegmentsError, match="unknown terms"):
        segments.use_flags(TIME, table, ["sonar"], outside="x")


def test_none_means_no_term(table):
    df = table.assign(evidence=["none", "temperature", ""])
    flags = segments.use_flags(TIME[:-1], df, ["temperature", "tide"])
    assert flags["use_pdf_temperature"].values.tolist() == [0] * 4 + [1] * 6
    assert flags["use_pdf_tide"].values.tolist() == [0] * 8 + [1, 1]


def test_a_term_needs_every_overlapping_segment():
    df = segments.read_segments(
        _table(
            start=["2022-06-01", "2022-06-03", "2022-06-05"],
            end=["2022-06-03", "2022-06-05", "2022-06-06"],
            evidence=["temperature+bathy", "temperature+tide", ""],
        )
    )
    noon = pd.date_range("2022-06-01 12:00", periods=5, freq="1D")
    flags = segments.use_flags(noon, df, ["bathy", "tide"], step_label="start")
    # the step [06-02 12:00, 06-03 12:00) overlaps alive (bathy) and seabed (tide)
    assert flags["use_pdf_bathy"].values.tolist() == [1, 0, 0, 0, 1]
    assert flags["use_pdf_tide"].values.tolist() == [0, 0, 1, 1, 1]
    flags = segments.use_flags(noon, df, ["bathy", "tide"], step_label="center")
    assert flags["use_pdf_bathy"].values.tolist() == [1, 1, 0, 0, 1]
    assert flags["use_pdf_tide"].values.tolist() == [0, 0, 1, 1, 1]


def test_no_evidence_column_means_all_terms_used(table):
    df = table.drop(columns="evidence")
    flags = segments.use_flags(TIME[:-1], df, ["tide", "bathy"])
    assert (flags["use_pdf_tide"] == 1).all() and (flags["use_pdf_bathy"] == 1).all()


def test_raw_term_names_in_evidence_and_unnamed_terms():
    time = TIME[:-1]
    emission = _emission(time)
    emission["pdf_wave"] = emission["pdf"]
    emission["pdf_bathy"] = emission["pdf"]
    named = segments.read_segments(
        _table(evidence=["temperature+pdf_wave", "temperature+pdf_bathy", "pdf_wave"])
    )
    out = segments.apply_segment_evidence(emission, named)
    assert out["use_pdf_wave"].values.tolist() == [1] * 4 + [0] * 4 + [1, 1]
    assert out["use_pdf_bathy"].values.tolist() == [0] * 4 + [1] * 4 + [0, 0]  # = bathy
    # a term without a canonical name that no row names: the table does not say
    unnamed = segments.read_segments(
        _table(evidence=["temperature", "temperature", ""])
    )
    with pytest.raises(SegmentsError, match=r"\['pdf_wave'\].*no segment names"):
        segments.apply_segment_evidence(emission, unnamed)
    out = segments.apply_segment_evidence(emission, unnamed, terms=["temperature"])
    assert "use_pdf_wave" not in out
    # every row an empty cell: nothing restricts, nothing to decide
    segments.apply_segment_evidence(
        emission, segments.read_segments(_table(evidence=""))
    )


def test_acoustic_without_its_flag_honours_the_segments(table):
    time = TIME[:-1]
    emission = _emission(time, tide=False)
    emission["acoustic"] = emission["pdf"] * 0 + np.array([0.05, 0.95])[None, :, None]
    flagged = segments.apply_segment_evidence(
        emission, table
    )  # acoustic: last rows only
    out = combine_emission_pdf(flagged)["pdf_normalized"].values[..., 0]
    np.testing.assert_allclose(
        out[0], [0.75, 0.25]
    )  # not used, neutral (no NaN either)
    np.testing.assert_allclose(out[8], [0.0375, 0.2375] / np.float64(0.275))


def test_keep_ignores_use_variables_and_says_so_once(table):
    flagged = segments.apply_segment_evidence(_emission(TIME[:-1]), table)
    with pytest.warns(UserWarning, match="ignored with missing='keep'") as caught:
        combine_emission_pdf(flagged, missing="keep")
    assert sum("missing='keep'" in str(w.message) for w in caught) == 1


def _emission(time, tide=True):
    """Two cells (latitude); the temperature term prefers cell 0, the tide term cell 1."""
    n = time.size
    dims = ("time", "latitude", "longitude")
    data = {
        "pdf": (dims, np.tile([[0.75, 0.25]], (n, 1))[..., None]),
        "mask": (("latitude", "longitude"), np.array([[True], [True]])),
    }
    if tide:
        data["pdf_tide"] = (dims, np.tile([[0.1, 0.9]], (n, 1))[..., None])
    return xr.Dataset(data, coords={"time": time, "latitude": [0, 1], "longitude": [0]})


def test_apply_segment_evidence_writes_use_variables_and_keeps_the_has_flags(table):
    time = TIME[
        :-1
    ]  # steps 0-3 alive (temperature+bathy), 4-7 seabed (temperature+tide)
    producer = np.array([1, 1, 1, 1, 0, 1, 1, 1, 1, 1])
    emission = _emission(time).assign_coords(has_pdf_tide=("time", producer))
    out = segments.apply_segment_evidence(emission, table)
    # separate variables: the data flag of the producer is left exactly as it was
    np.testing.assert_array_equal(out["has_pdf_tide"], producer)
    assert out["use_pdf_tide"].values.tolist() == [0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
    assert out["use_pdf_temperature"].values.tolist() == [1] * 10
    assert out["use_pdf_tide"].dtype == np.int8
    # only the terms of the dataset, unless asked
    assert "use_pdf_bathy" not in out and "use_pdf_acoustic" not in out
    out = segments.apply_segment_evidence(emission, table, terms=["acoustic", "bathy"])
    assert out["use_pdf_acoustic"].values.tolist() == [0] * 8 + [1, 1]
    assert out["use_pdf_bathy"].values.tolist() == [1] * 4 + [0] * 4 + [1, 1]
    # applying it again replaces the variables
    again = segments.apply_segment_evidence(
        out, table.assign(evidence="tide"), terms=["bathy", "tide"]
    )
    assert (again["use_pdf_bathy"] == 0).all()
    # without an evidence column the dataset is returned as it is
    plain = segments.apply_segment_evidence(emission, table.drop(columns="evidence"))
    assert plain is emission


def test_data_and_segments_are_ANDed_by_the_combination(table):
    """Three cases: data but the segment does not use the term; the segment uses
    it but there are no data; both."""
    time = TIME[:-1]
    emission = _emission(time)
    emission["pdf_tide"][{"time": 5}] = np.nan  # no tide data at step 5
    flagged = segments.apply_segment_evidence(emission, table)
    out = combine_emission_pdf(flagged)["pdf_normalized"].values[..., 0]
    np.testing.assert_allclose(out[1], [0.75, 0.25])  # data, not used: neutral
    np.testing.assert_allclose(out[5], [0.75, 0.25])  # used, no data: neutral
    np.testing.assert_allclose(out[4], [0.25, 0.75])  # both: used
    assert "use_pdf_tide" not in combine_emission_pdf(flagged)  # not carried on


def test_apply_segment_evidence_reads_time_bnds_of_the_dataset(table):
    time = pd.date_range("2022-06-01 12:00", periods=5, freq="1D")
    emission = _emission(time)
    bnds = np.stack([time - pd.Timedelta("12h"), time + pd.Timedelta("12h")], axis=1)
    with_bnds = emission.assign(time_bnds=(("time", "bnds"), bnds))
    by_center = segments.apply_segment_evidence(
        emission, table, step_label="center", outside="alive"
    )
    by_bnds = segments.apply_segment_evidence(with_bnds, table, outside="alive")
    np.testing.assert_array_equal(by_center["use_pdf_tide"], by_bnds["use_pdf_tide"])


def test_segment_evidence_with_combine_and_normalize(table):
    """Where a segment does not use the tide, it does not change the product; and a
    tide that is allowed on 20 % of the steps only is not refused (N1)."""
    time = pd.date_range("2022-06-01", periods=10, freq="1D")
    df = segments.read_segments(
        pd.DataFrame(
            {
                "start": ["2022-06-01", "2022-06-09"],
                "end": ["2022-06-09", "2022-06-11"],
                "kind": ["alive", "seabed"],
                "evidence": ["temperature", "temperature+tide"],
            }
        )
    )
    emission = segments.apply_segment_evidence(_emission(time), df)
    assert emission["use_pdf_tide"].values.sum() == 2
    for out in (
        combine_emission_pdf(emission)["pdf_normalized"],
        normalize_pdf(ds=emission, chunks={"time": 1})[0]["pdf"],
    ):
        out = out.values[..., 0]
        np.testing.assert_allclose(out[0], [0.75, 0.25])  # tide not used
        np.testing.assert_allclose(out[9], [0.25, 0.75])  # both terms: 0.075 / 0.225


def test_predictor_index_is_never_multiplied_in(table):
    time = TIME[:-1]
    emission = _emission(time).assign(predictor_index=("time", np.arange(10)))
    out = combine_emission_pdf(emission)
    assert "predictor_index" in out
    np.testing.assert_array_equal(out["predictor_index"], np.arange(10))
    plain = combine_emission_pdf(_emission(time))["pdf_normalized"]
    np.testing.assert_allclose(out["pdf_normalized"], plain)
    normalized, _ = normalize_pdf(ds=emission, chunks={"time": 1})
    assert "predictor_index" in normalized


@pytest.mark.parametrize("form", ["variable", "coordinate"])
def test_time_bnds_is_never_multiplied_and_is_carried(table, form):
    time = pd.date_range("2022-06-01 12:00", periods=5, freq="1D")
    bnds = np.stack([time - pd.Timedelta("12h"), time + pd.Timedelta("12h")], axis=1)
    plain = _emission(time)
    holder = (("time", "bnds"), bnds)
    ds = (
        plain.assign(time_bnds=holder)
        if form == "variable"
        else plain.assign_coords(time_bnds=holder)
    )
    flagged = segments.apply_segment_evidence(ds, table)  # the intervals are time_bnds
    assert flagged.attrs["segment_time_bnds"] is True
    combined = combine_emission_pdf(flagged)
    np.testing.assert_array_equal(combined["time_bnds"].values, bnds)
    reference = combine_emission_pdf(
        segments.apply_segment_evidence(plain, table, step_label="center")
    )
    np.testing.assert_allclose(combined["pdf_normalized"], reference["pdf_normalized"])
    normalized, _ = normalize_pdf(ds=flagged, chunks={"time": 1})
    np.testing.assert_array_equal(normalized["time_bnds"].values, bnds)
    stamped = segments.stamp_segments(normalized, table)  # bounds from the dataset
    by_label = segments.stamp_segments(plain, table, step_label="center")
    np.testing.assert_array_equal(
        stamped["predictor_index"], by_label["predictor_index"]
    )


def test_stamp_refuses_intervals_that_differ_from_apply(table):
    time = pd.date_range("2022-06-01 12:00", periods=5, freq="1D")
    flagged = segments.apply_segment_evidence(
        _emission(time), table, step_label="center"
    )
    assert flagged.attrs["segment_step_label"] == "center"
    with pytest.raises(SegmentsError, match="segment_step_label"):
        segments.stamp_segments(flagged, table)  # step_label="start"
    with pytest.raises(SegmentsError, match="segment_outside"):
        segments.stamp_segments(flagged, table, step_label="center", outside="x")
    with pytest.raises(SegmentsError, match="segment_time_bnds"):
        bnds = np.stack([time, time + pd.Timedelta("1D")], axis=1)
        segments.stamp_segments(flagged, table, step_label="center", time_bnds=bnds)
    out = segments.stamp_segments(flagged, table, step_label="center")
    assert out.attrs["segment_step_label"] == "center"


def test_other_shapes_of_sigma_bounds_are_left_alone():
    from pangeo_fish.helpers import _with_plain_limits

    for shape in ([1.0, 2.0], {"a": 1}, {0: (1, 2)}, {"0": "x"}):
        ds = xr.Dataset(attrs={"sigma_bounds": shape})
        assert _with_plain_limits(ds).attrs["sigma_bounds"] == shape


# --- movement limits ------------------------------------------------------------------


def test_movement_limits(table):
    got = segments.movement_limits_from_segments(table, ["seabed", "alive"])
    assert got == {
        "0": {"fixed_sigma_km_per_day": 1.5},
        "1": {"max_speed_km_per_day": 30.0},
    }
    json.dumps(got)  # plain numbers: stored as they are
    no_limits = table.drop(columns=["max_speed_km_per_day", "fixed_sigma_km_per_day"])
    assert segments.movement_limits_from_segments(no_limits, ["alive"]) is None
    partial = table.assign(fixed_sigma_km_per_day=[np.nan] * 3)
    with pytest.raises(SegmentsError, match="kind 'seabed' has no"):
        segments.movement_limits_from_segments(partial, ["alive", "seabed"])
    got = segments.movement_limits_from_segments(
        partial, ["alive", "seabed"], default_max_speed_km_per_day=5
    )
    assert got["1"] == {"max_speed_km_per_day": 5.0}


def test_stamp_segments(table):
    out = segments.stamp_segments(_emission(TIME[:-1]), table)
    assert out.attrs["predictor_kinds"] == ["alive", "seabed"]
    assert out.attrs["sigma_bounds"] == {
        "0": {"max_speed_km_per_day": 30.0},
        "1": {"fixed_sigma_km_per_day": 1.5},
    }
    assert out["predictor_index"].values.tolist() == [0, 0, 0, 0, 1, 1, 1, 1, 0, 0]
    assert "use_pdf_tide" not in out.coords  # applied before combining, not here


def test_example_file_after_conversion():
    """The shape of a study file (free text columns) after converting its columns."""
    raw = pd.read_csv(EXAMPLE)
    assert list(raw.columns) == [
        "start",
        "end",
        "kind",
        "sigma",
        "evidence",
        "reason",
        "source",
    ]
    names = {"temperature": "temperature", "seabed depth": "bathy", "tide": "tide"}
    converted = raw.drop(columns="sigma").assign(
        evidence=raw["evidence"].map(
            lambda text: "+".join(names[p.strip()] for p in text.split("+"))
        ),
        max_speed_km_per_day=[30.0, 0.64, np.nan],
    )
    df = segments.read_segments(converted)
    assert df["kind"].tolist() == ["alive", "seabed", "surface_drift"]
    assert df["evidence"].tolist() == [
        "temperature",
        "temperature+bathy+tide",
        "temperature",
    ]
    with pytest.raises(SegmentsError, match="unknown columns \\['sigma'\\]"):
        segments.read_segments(raw)


# --- tag folder and run store ---------------------------------------------------------


def _tag_mapper(segments_csv=CSV):
    files = {
        "tag/dst.csv": b"time,temperature,pressure\n2022-06-01T00:00:00+00:00,20.0,1.5\n",
        "tag/tagging_events.csv": b"event_name,time,longitude,latitude\nrelease,2022-06-01T00:00:00+00:00,-5.0,48.4\n",
        "tag/metadata.json": json.dumps({"k": "v"}).encode(),
    }
    if segments_csv is not None:
        files["tag/segments.csv"] = segments_csv.encode()
    mapper = fsspec.filesystem("memory").get_mapper()
    mapper.clear()
    mapper.update(files)
    return mapper


@pytest.mark.parametrize("content", [None, "", CSV.splitlines()[0] + "\n"])
def test_open_tag_without_segments_has_no_group(content):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        tag = open_tag(_tag_mapper(content), "tag")
    assert "segments" not in tag.children


def test_open_tag_validates_segments():
    mapper = _tag_mapper(CSV.replace("temperature+bathy", "sonar", 1))
    with pytest.raises(SegmentsError, match="unknown evidence names"):
        open_tag(mapper, "tag")


def test_round_trip_csv_tag_run_store(tmp_path, table):
    tag = open_tag(_tag_mapper(), "tag")
    pd.testing.assert_frame_equal(segments.read_segments(tag["segments"]), table)

    # write_tag writes the group back as the same file
    mapper = fsspec.filesystem("memory").get_mapper("/out")
    write_tag(tag, mapper, "tag")
    pd.testing.assert_frame_equal(
        segments.read_segments(mapper.dirfs.open("tag/segments.csv")), table
    )

    run = str(tmp_path / "project.zarr" / "tag" / "exp")
    assert segments.open_segments(run) is None
    segments.write_segments(run, tag["segments"])
    pd.testing.assert_frame_equal(segments.open_segments(run), table)
    # append-only: the run keeps what it used
    with pytest.raises(runstore.RunExistsError):
        segments.write_segments(run, table.iloc[:1])
    pd.testing.assert_frame_equal(segments.open_segments(run), table)


def test_segments_group_has_no_string_variable(tmp_path, table):
    """Old xarray decodes stored strings with a deprecated NumPy call (NumPy 2.5)."""
    ds = segments.segments_to_dataset(table)
    assert not [v for v in ds.variables.values() if v.dtype.kind in "OUS"]
    run = str(tmp_path / "project.zarr" / "tag" / "exp")
    segments.write_segments(run, table)
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        back = segments.open_segments(run)
    pd.testing.assert_frame_equal(back, table)


def test_run_store_keeps_limits_and_kinds_and_optimize_reads_them(tmp_path, table):
    time = TIME[:-1]
    combined = _healpix(["pdf", "initial", "final", "mask"], time=time)
    combined = segments.stamp_segments(combined, table)
    run = str(tmp_path / "p.zarr" / "T" / "e")
    runstore.write_step(combined, run, "combined")
    segments.write_segments(run, table)
    back = runstore.open_step(run, "combined")
    assert list(back.attrs["predictor_kinds"]) == ["alive", "seabed"]
    assert back.attrs["sigma_bounds"] == combined.attrs["sigma_bounds"]
    np.testing.assert_array_equal(back["predictor_index"], combined["predictor_index"])
    pd.testing.assert_frame_equal(segments.open_segments(run), table)
    # redoing the combined step takes the steps computed from the segments with it
    runstore.delete_from_step(run, "segments")
    assert segments.open_segments(run) is None
    assert runstore.open_step(run, "combined") is None


# --- optimize_pdf with limits ----------------------------------------------------------


def _terms(cells, n):
    """Three terms on a drifting peak, the tide only in the middle steps."""
    from healpix_geo import nested

    lon, lat = nested.healpix_to_lonlat(cells, LEVEL, ellipsoid="WGS84")
    lon0, lat0 = lon.mean(), lat.mean()

    def peak(width):
        out = []
        for k in range(n):
            d2 = (lon - (lon0 - 0.6 + 0.15 * k)) ** 2 + (lat - lat0) ** 2
            p = np.exp(-d2 / (2 * width**2))
            out.append(p / p.sum())
        return np.array(out)

    pdf, bathy, tide = peak(0.5), peak(0.7), peak(0.6)
    tide[:3] = np.nan
    tide[6:] = np.nan
    ds = xr.Dataset(
        coords={
            "cell_ids": ("cells", cells.astype("int64")),
            "time": pd.date_range("2022-06-01", periods=n, freq="1D"),
        },
        data_vars={
            "pdf": (("time", "cells"), pdf),
            "pdf_bathy": (("time", "cells"), bathy),
            "pdf_tide": (("time", "cells"), tide),
            "initial": ("cells", pdf[0]),
            "mask": ("cells", np.ones(cells.size, dtype=bool)),
        },
    )
    ds["cell_ids"].attrs.update(
        grid_name="healpix", level=LEVEL, indexing_scheme="nested", ellipsoid="WGS84"
    )
    return ds.assign_coords(
        latitude=("cells", lat, {"standard_name": "latitude"}),
        longitude=("cells", lon, {"standard_name": "longitude"}),
    )


THREE_KINDS = """start,end,kind,evidence,max_speed_km_per_day,fixed_sigma_km_per_day
2022-06-01,2022-06-04,alive,temperature+bathy,60,
2022-06-04,2022-06-07,seabed,temperature+bathy+tide,,1.5
2022-06-07,2022-06-10,drift,temperature,30,
"""

FIT = dict(
    adjustment_factor=5,
    truncate=4.0,
    maximum_speed=ureg.Quantity(60, "km / day"),
    conv_method="FFTConv",
)

pytestmark = pytest.mark.filterwarnings(
    "ignore:sigma .* is below half a pixel",
    "ignore:you decided to normalize",
    "ignore:neutralize_missing_terms",
)


@pytest.fixture
def combined(cells):
    table = segments.read_segments(io.StringIO(THREE_KINDS))
    terms = _terms(cells, 9)
    # the steps are the days [t, t + 1 d): time_bnds goes through the whole workflow
    time = terms["time"].values
    bnds = np.stack([time, time + np.timedelta64(1, "D")], axis=1)
    terms = terms.assign(time_bnds=(("time", "bnds"), bnds))
    terms = segments.apply_segment_evidence(terms, table)
    normalized, _ = normalize_pdf(ds=terms, chunks={"time": 1, "cells": -1})
    return segments.stamp_segments(normalized, table), table


@pytest.mark.parametrize(
    "kwargs",
    [{}, {"single_behav": True, "multivariate": False}, {"single_behav": False}],
)
def test_a_fixed_sigma_is_not_searched(combined, kwargs):
    ds, _ = combined
    if kwargs.get("single_behav") is False:
        ds = ds.assign(
            predictor_index=("time", np.repeat([0, 1, 2], 3).astype("int32"))
        )
    params, fitted = optimize_pdf(ds=ds, tolerance=0.05, **FIT, **kwargs)
    assert params["sigma"][1] == pytest.approx(1.5)
    assert params["fixed_sigma"] == {"1": 1.5}
    free = [params["sigma"][0], params["sigma"][2]]
    assert all(DEFAULT_SIGMA_MIN_KM <= s <= 5 * 60 for s in free)
    assert fitted.attrs["sigma_bounds"]["1"] == {
        "fixed_sigma_km_per_day": 1.5
    }  # plain form


def test_only_fixed_sigmas_need_no_search(cells):
    ds = _terms(cells, 4).drop_vars(["pdf_bathy", "pdf_tide"])
    ds = ds.assign(predictor_index=("time", np.array([0, 0, 1, 1], dtype="int32")))
    ds.attrs["sigma_bounds"] = {
        "0": {"fixed_sigma_km_per_day": 2.0},
        "1": {"fixed_sigma_km_per_day": 4.0},
    }
    params, _ = optimize_pdf(ds=ds, tolerance=0.05, **FIT)
    assert params["sigma"] == pytest.approx([2.0, 4.0])
    assert params["optimizer"]["nfev"] == 0


def test_upper_bound_below_sigma_min_names_the_kind(combined):
    ds, _ = combined
    low = ds.assign_attrs(
        sigma_bounds={**ds.attrs["sigma_bounds"], "0": {"max_speed_km_per_day": 0.01}}
    )
    with pytest.raises(ValueError, match="behaviour 'alive'.*below the lower bound"):
        optimize_pdf(ds=low, tolerance=0.05, **FIT)


def test_optimize_accepts_the_stored_and_the_pint_forms(cells):
    ds = _terms(cells, 4).drop_vars(["pdf_bathy", "pdf_tide"])
    ds = ds.assign(predictor_index=("time", np.array([0, 0, 1, 1], dtype="int32")))
    stored = {"0": {"max_speed_km_per_day": 60.0}, "1": {"max_speed_km_per_day": 30.0}}
    pint_form = {
        0: (ureg.Quantity(0, "km / day"), ureg.Quantity(60, "km / day")),
        1: (ureg.Quantity(0, "km / day"), ureg.Quantity(30, "km / day")),
    }
    a, fitted_a = optimize_pdf(
        ds=ds.assign_attrs(sigma_bounds=stored), tolerance=0.05, **FIT
    )
    b, fitted_b = optimize_pdf(
        ds=ds.assign_attrs(sigma_bounds=pint_form), tolerance=0.05, **FIT
    )
    assert a["sigma"] == pytest.approx(b["sigma"])
    # the returned dataset holds the plain form in both cases
    assert fitted_a.attrs["sigma_bounds"] == fitted_b.attrs["sigma_bounds"] == stored
    with pytest.raises(ValueError, match="exactly one of"):
        optimize_pdf(
            ds=ds.assign_attrs(
                sigma_bounds={"0": {"typo": 1.0}, "1": {"fixed_sigma_km_per_day": 1}}
            ),
            tolerance=0.05,
            **FIT,
        )


def test_end_to_end_through_the_public_helpers(combined, tmp_path):
    """segments -> apply_segment_evidence -> normalize_pdf -> stamp_segments ->
    optimize_pdf (joint, 3 kinds) -> compute_states -> decode_trajectories, in a run."""
    ds, table = combined
    chunks = {"time": 1, "cells": -1}
    assert ds["predictor_index"].values.tolist() == [0, 0, 0, 1, 1, 1, 2, 2, 2]
    assert ds.attrs["predictor_kinds"] == ["alive", "seabed", "drift"]

    run = runstore.run_path(tmp_path / "p.zarr", "T", "e")
    params, fitted = optimize_pdf(
        ds=ds, tolerance=0.05, save_parameters=True, target_root=run, **FIT
    )
    assert len(params["sigma"]) == 3 and params["sigma"][1] == pytest.approx(1.5)
    runstore.write_step(fitted, run, "combined")
    segments.write_segments(run, table)

    assert "time_bnds" in fitted.variables  # carried through the fit
    # an in-memory emission with time_bnds goes through the HMM too
    compute_states(ds=fitted, target_root=run, chunks=chunks, save=False)
    states = compute_states(target_root=run, chunks=chunks, save=True)
    np.testing.assert_allclose(states["states"].sum("cells").values, 1.0, atol=1e-6)
    assert runstore.open_step(run, "states") is not None  # saved, not silently dropped
    assert states["sigma"].values[3:6].tolist() == pytest.approx([1.5] * 3)

    tracks = decode_trajectories(
        target_root=run, chunks=chunks, track_modes=["mean", "mode"], save=True
    )
    assert len(tracks.trajectories) == 2
    assert len(runstore.read_tracks(["mean", "mode"], run).trajectories) == 2

    stored = runstore.open_step(run, "combined")
    assert list(stored.attrs["predictor_kinds"]) == ["alive", "seabed", "drift"]
    # the segment decisions are not stored: they are recomputed from the copy of the table
    assert not [v for v in stored.variables if str(v).startswith("use_")]
    assert stored.attrs["sigma_bounds"] == ds.attrs["sigma_bounds"]
    pd.testing.assert_frame_equal(segments.open_segments(run), table)
    # a reopened combined step is fitted again with the stored limits
    again, _ = optimize_pdf(ds=stored, tolerance=0.05, **FIT)
    assert again["sigma"][1] == pytest.approx(1.5)


def _six_hourly(cells):
    ds = _terms(cells, 4).drop_vars(["pdf_bathy", "pdf_tide"])
    return ds.assign_coords(time=pd.date_range("2022-06-01", periods=4, freq="6h"))


def test_fixed_sigma_is_a_diffusion_scale(cells):
    """x km/day is x * sqrt(step / 1 day) km per step: 4 and 8 km/day are 2 and 4 km
    per 6 h step."""
    ds = _six_hourly(cells).assign(
        predictor_index=("time", np.array([0, 0, 1, 1], dtype="int32"))
    )
    ds.attrs["sigma_bounds"] = {
        "0": {"fixed_sigma_km_per_day": 4.0},
        "1": {"fixed_sigma_km_per_day": 8.0},
    }
    params, _ = optimize_pdf(ds=ds, tolerance=0.05, **FIT)
    assert params["sigma"] == pytest.approx([2.0, 4.0])
    assert params["sigma_km_per_day"] == pytest.approx([4.0, 8.0])
    assert params["fixed_sigma"] == {"0": pytest.approx(2.0), "1": pytest.approx(4.0)}


def test_fixed_sigma_below_sigma_min_in_the_segment_fit(combined):
    ds, _ = combined
    ds = ds.assign_attrs(
        sigma_bounds={**ds.attrs["sigma_bounds"], "1": {"fixed_sigma_km_per_day": 0.05}}
    )
    ds = ds.assign(predictor_index=("time", np.repeat([0, 1, 2], 3).astype("int32")))
    params, _ = optimize_pdf(ds=ds, tolerance=0.05, single_behav=False, **FIT)
    assert params["sigma"][1] == pytest.approx(0.05)  # not read as radians


def test_fixed_sigma_above_max_step_km_raises_early(cells, monkeypatch):
    from pangeo_fish import helpers

    monkeypatch.setattr(helpers, "_check_grid_matches_method", lambda *a, **k: None)
    ds = _terms(cells, 4).drop_vars(["pdf_bathy", "pdf_tide"])
    ds = ds.assign(predictor_index=("time", np.array([0, 0, 1, 1], dtype="int32")))
    ds.attrs["sigma_bounds"] = {
        "0": {"max_speed_km_per_day": 60.0},
        "1": {"fixed_sigma_km_per_day": 50.0},
    }
    ds.attrs["predictor_kinds"] = ["alive", "seabed"]
    with pytest.raises(ValueError, match="'seabed'.*above max_step_km=10"):
        optimize_pdf(
            ds=ds,
            tolerance=0.05,
            ellipsoid="WGS84",
            max_step_km=10,
            **{**FIT, "conv_method": "HealpixAnalyseMixedConv"},
        )
